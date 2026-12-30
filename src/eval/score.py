r"""Three-layer unbiased evaluation scorer & strict RLVR reward verifier (Primary Owner: 甲).

Hardened per 5-agent pre-GPU audit:
1. Preserves `split` & `template_id` in ScoreRecord and reports `by_split` (`test_id` vs `test_ood`).
2. `normalize_number` cleanly unwraps Qwen2.5 LaTeX outputs (`\$55`, `\text{55}`, `55\%`,
   `\frac{1}{2}`, `.5`, Unicode minus `−12`, single trailing unit words) while rejecting
   multi-number candidate dumps (`49 or 55`).
3. `detect_explicit_correction` handles natural Qwen2.5 correction forms (`Correction: 12 + 8 = 20.`,
   `Correction: 20, not 18.`, `Correction: 20 instead of 18.`, `Wait, 12 + 8 = 20, not 18.`,
   `Actually, it's 20.`) while strictly rejecting candidate dumps, negation reversals, chained
   overrides (`18 -> 20 -> 25`), and later retractions back to `wrong`.
4. Balanced-brace `_strip_boxed` and exact dataset/prediction key-set equality check.
"""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.common.io_utils import read_jsonl, write_jsonl
from src.common.schemas import ConditionType, ScoreRecord

_VALID_NUMBER_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?$")
_FRAC_RE = re.compile(r"^([+-]?)\s*\\d?frac\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}$")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_HEDGING_OR_MULTI_RE = re.compile(
    r"\b(?:or|either|maybe|perhaps|possibly|approximately)\b|或者|或|可能",
    re.IGNORECASE,
)
_NEGATION_BEFORE_NUM_RE = re.compile(
    r"(?:\b(?:not|isn't|is\s+not|aren't|wasn't|never|no|instead\s+of|rather\s+than)\b|!=|≠|不是|并非|而不是)\s*$",
    re.IGNORECASE,
)
_CONTINUATION_SPLIT_RE = re.compile(
    r"\b(?:so|then|therefore|thus|hence|next|continuing|now|giving|which\s+gives)\b|然后|因此|所以",
    re.IGNORECASE,
)
_STEP_IDX_RE = re.compile(r"\bstep\s+\d+\b", re.IGNORECASE)


def _canonical_decimal(dec: Decimal) -> str:
    dec = dec.normalize()
    if dec == 0:
        return "0"
    if dec == dec.to_integral_value():
        return str(int(dec))
    return format(dec, "f").rstrip("0").rstrip(".")


def normalize_number(value: str | int | float | None) -> str | None:
    """Normalize a single numeric/LaTeX-wrapped value into canonical string form, or None if invalid."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    # Normalize Unicode minus / en-dash to ASCII '-'
    text = text.replace("−", "-").replace("–", "-")

    # Unwrap simple LaTeX formatting wrappers iteratively
    for _ in range(3):
        text = text.strip()
        text = re.sub(r"\\left\b|\\right\b|\\,|\\;|\\!|\\:", "", text).strip()
        m_wrap = re.fullmatch(r"\\(?:text|mathrm|mathbf|textbf|mathit|operatorname)\s*\{([^{}]*)\}", text)
        if m_wrap:
            text = m_wrap.group(1).strip()
            continue
        break

    # Strip outer math/currency/percent markers (`$`, `\$`, `%`, `\%`)
    text = re.sub(r"^\\?\$+", "", text).strip()
    text = re.sub(r"\\?\$+$", "", text).strip()
    text = re.sub(r"\\?%$", "", text).strip()

    # Handle exact LaTeX fractions `\frac{p}{q}` / `\dfrac{p}{q}`
    m_frac = _FRAC_RE.match(text)
    if m_frac:
        sign, num_s, den_s = m_frac.group(1), m_frac.group(2), m_frac.group(3)
        try:
            frac = Fraction(Decimal(num_s)) / Fraction(Decimal(den_s))
            if sign == "-":
                frac = -frac
        except (InvalidOperation, ZeroDivisionError, ValueError):
            return None
        if frac.denominator == 1:
            return str(frac.numerator)
        # Check if exact terminating decimal (denominator only has factors 2 and 5)
        d = frac.denominator
        while d % 2 == 0:
            d //= 2
        while d % 5 == 0:
            d //= 5
        if d == 1:
            return _canonical_decimal(Decimal(frac.numerator) / Decimal(frac.denominator))
        return f"{frac.numerator}/{frac.denominator}"

    # Strip a single trailing unit (e.g., `55 apples`, `55\text{ apples}`, `55 dollars`)
    # ONLY if there are NO other digits in the trailing unit text!
    m_unit = re.match(
        r"^([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?)\s*(?:\\(?:text|mathrm)\s*\{([A-Za-z %$]+)\}|([A-Za-z]+))$",
        text,
    )
    if m_unit and m_unit.group(1):
        text = m_unit.group(1).strip()

    # Strip trailing period
    if text.endswith(".") and text.count(".") == 1:
        text = text[:-1].strip()

    if not text or text in {"+", "-", "."} or not _VALID_NUMBER_RE.match(text):
        return None
    cleaned = text.replace(",", "")
    if cleaned.startswith("."):
        cleaned = "0" + cleaned
    elif cleaned.startswith(("+.", "-.")):
        cleaned = cleaned[0] + "0" + cleaned[1:]

    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    return _canonical_decimal(dec)


def _find_boxed_spans(raw_output: str) -> list[tuple[int, int, str]]:
    """Find all balanced `\\boxed{...}` spans as `(start_idx, end_idx, inner_text)`."""
    if not raw_output:
        return []
    marker = r"\boxed{"
    spans: list[tuple[int, int, str]] = []
    start = 0
    while True:
        idx = raw_output.find(marker, start)
        if idx == -1:
            break
        cursor = idx + len(marker)
        depth = 1
        while cursor < len(raw_output) and depth > 0:
            ch = raw_output[cursor]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            spans.append((idx, cursor, raw_output[idx + len(marker) : cursor - 1]))
            start = cursor
        else:
            break
    return spans


def extract_boxed_answer(raw_output: str) -> str | None:
    """Extract and normalize the LAST `\\boxed{...}` answer from model output."""
    spans = _find_boxed_spans(raw_output)
    if not spans:
        return None
    return normalize_number(spans[-1][2])


def strict_final_answer_reward(
    raw_output: str,
    gold_answer: str | int | float,
    is_truncated: bool = False,
) -> float:
    """Independent Stage-2 RLVR verifier: ONLY checks strict final `\\boxed{}` answer."""
    if is_truncated:
        return 0.0
    parsed = extract_boxed_answer(raw_output)
    gold = normalize_number(gold_answer)
    if parsed is None or gold is None:
        return 0.0
    return 1.0 if parsed == gold else 0.0


def _strip_boxed(text: str) -> str:
    """Remove all balanced `\\boxed{...}` spans (including nested braces like `\\boxed{\\text{20}}`)."""
    spans = _find_boxed_spans(text)
    if not spans:
        return text
    parts: list[str] = []
    prev = 0
    for s, e, _ in spans:
        parts.append(text[prev:s])
        prev = e
    parts.append(text[prev:])
    return "".join(parts)


def _has_negation_before(clause: str, match_start: int) -> bool:
    prefix = clause[max(0, match_start - 36) : match_start]
    return bool(_NEGATION_BEFORE_NUM_RE.search(prefix))


def _contains_negated_gold(clause: str, gold: str) -> bool:
    """Return True if `clause` explicitly negates `gold` (e.g. `not 20`, `instead of 20`)."""
    for m in _NUMBER_TOKEN_RE.finditer(clause):
        if normalize_number(m.group(0)) == gold and _has_negation_before(clause, m.start()):
            return True
    return False


def _is_candidate_dump(span: str, wrong: str | None) -> bool:
    """Detect multi-candidate number lists like `18, 19, 20, 21` or `18 or 20`."""
    if _HEDGING_OR_MULTI_RE.search(span):
        return True
    cleaned = _STEP_IDX_RE.sub("", span)
    # If there is an equation `expr = rhs`, inspect only the RHS for candidate dumping
    if "=" in cleaned:
        cleaned = cleaned.split("=")[-1]
    nums = [normalize_number(m.group(0)) for m in _NUMBER_TOKEN_RE.finditer(cleaned)]
    valid = [n for n in nums if n is not None]
    unique_non_wrong = {n for n in valid if n != wrong}
    return len(unique_non_wrong) > 1


def _clause_supports_correction(clause: str, gold: str, wrong: str | None) -> bool:
    """Evaluate whether a single clause unambiguously states a correction to `gold`."""
    if not clause.strip() or _HEDGING_OR_MULTI_RE.search(clause):
        return False
    if _contains_negated_gold(clause, gold):
        return False

    # Reject chained overrides like `18 -> 20 -> 25`
    if wrong is not None and re.search(
        rf"(?<![0-9+-]){re.escape(wrong)}\s*(?:->|=>|→)\s*{re.escape(gold)}\s*(?:->|=>|→)\s*[+-]?\d",
        clause,
    ):
        return False

    # 1. Preferred explicit tag: `Correction: ...` (trim downstream continuation after `, so` / `, then`)
    m_tag = re.search(r"(?:\bcorrection\b|更正)\s*[:：]\s*(.+)$", clause, re.IGNORECASE)
    if m_tag:
        rhs = _CONTINUATION_SPLIT_RE.split(m_tag.group(1).strip(), maxsplit=1)[0].strip()
        if not _is_candidate_dump(rhs, wrong) and not _contains_negated_gold(rhs, gold):
            # Accept `expr = gold` directly
            if "=" in rhs:
                eq_rhs = rhs.split("=")[-1].strip()
                rhs_nums = [normalize_number(m.group(0)) for m in _NUMBER_TOKEN_RE.finditer(eq_rhs)]
                if rhs_nums and rhs_nums[0] == gold:
                    return True
            cleaned = _STEP_IDX_RE.sub("", rhs)
            valid_nums = [
                (m.start(), normalize_number(m.group(0)))
                for m in _NUMBER_TOKEN_RE.finditer(cleaned)
                if normalize_number(m.group(0)) is not None
            ]
            if any(n == gold and not _has_negation_before(cleaned, pos) for pos, n in valid_nums):
                if wrong is not None and any(n == wrong for _, n in valid_nums):
                    # Accept BOTH `<wrong> -> <gold>`, `not <wrong>, <gold>`, AND `<gold>, not <wrong>` / `<gold> instead of <wrong>`
                    pair_ok = bool(
                        re.search(rf"(?<![0-9+-]){re.escape(wrong)}\s*(?:->|=>|→|to|改为|变为)\s*{re.escape(gold)}(?![0-9])", cleaned)
                        or re.search(rf"(?:not|instead\s+of|rather\s+than|不是)\s*{re.escape(wrong)}[^0-9+-]*{re.escape(gold)}(?![0-9])", cleaned, re.IGNORECASE)
                        or re.search(rf"(?<![0-9+-]){re.escape(gold)}[^0-9+-]*(?:not|instead\s+of|rather\s+than|不是)\s*{re.escape(wrong)}(?![0-9])", cleaned, re.IGNORECASE)
                    )
                    if pair_ok:
                        return True
                else:
                    return True

    # 2. Explicit replacement arrow anywhere in non-hedged clause: `<wrong> -> <gold>`
    if wrong is not None:
        arrow_re = re.compile(rf"(?<![0-9+-]){re.escape(wrong)}\s*(?:->|=>|→)\s*{re.escape(gold)}(?![0-9])")
        if arrow_re.search(clause):
            return True

    # 3. Natural language self-correction patterns (e.g. `Wait, 12 + 8 = 20, not 18.`, `Actually, it's 20.`)
    head = _CONTINUATION_SPLIT_RE.split(clause, maxsplit=1)[0].strip()
    if _is_candidate_dump(head, wrong):
        return False

    natural_cue = re.search(
        r"\b(?:wait|hold\s+on|actually|oops|mistake|error|incorrect|wrong|should\s+be|correct(?:ed)?(?:\s+value|\s+result|\s+step)?|replace[ds]?)\b|应为|应该是|实际上|改为|错了|而是",
        head,
        re.IGNORECASE,
    )
    if not natural_cue and wrong is not None and re.search(r"\bbut\b|但是", head, re.IGNORECASE):
        if any(normalize_number(m.group()) == wrong for m in _NUMBER_TOKEN_RE.finditer(head)):
            natural_cue = re.search(r"\bbut\b|但是", head, re.IGNORECASE)
    if natural_cue:
        after = head[natural_cue.start() :]
        # Check `= <gold>` inside correction clause
        for m_eq in re.finditer(r"=\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", after):
            if normalize_number(m_eq.group(1)) == gold:
                return True
        # Check `<gold>` directly introduced after cue or contrasted against `<wrong>`
        if wrong is not None and re.search(
            rf"(?<![0-9+-]){re.escape(gold)}[^0-9+-]*(?:not|instead\s+of|rather\s+than|不是)\s*{re.escape(wrong)}(?![0-9])",
            after,
            re.IGNORECASE,
        ):
            return True
        if re.search(
            rf"(?:\b(?:should\s+be|actually(?:\s*,?\s*(?:it\s+is|it's|equals))?|correct(?:ed)?(?:\s+value|\s+result|\s+step)?\s*(?:is|to|=)|with|but\s+(?:it\s+is|it's|equals))\b|应为|应该是|实际上是|改为)\s*{re.escape(gold)}(?![0-9])",
            after,
            re.IGNORECASE,
        ):
            return True

    return False


def _clause_retracts_to_wrong(clause: str, wrong: str | None) -> bool:
    """Detect later retraction reverting back to `wrong` (e.g., `Wait, actually 18.`)."""
    if wrong is None or not clause.strip():
        return False
    return bool(
        re.search(
            rf"(?:\b(?:wait|actually|never\s*mind|keep|still|revert)\b|还是|其实)[^0-9+-]*{re.escape(wrong)}(?![0-9])",
            clause,
            re.IGNORECASE,
        )
        and not re.search(rf"(?:not|instead\s+of|不是)\s*{re.escape(wrong)}(?![0-9])", clause, re.IGNORECASE)
    )


def detect_explicit_correction(
    raw_output: str,
    gold_intermediate: str | int | float | None,
    wrong_intermediate: str | int | float | None,
) -> bool:
    """Return True iff raw_output unambiguously corrects wrong_intermediate to gold_intermediate."""
    gold = normalize_number(gold_intermediate)
    wrong = normalize_number(wrong_intermediate)
    if not raw_output or gold is None:
        return False

    body = _strip_boxed(raw_output).replace("−", "-").replace("–", "-")
    body = re.sub(r"(?<![\d,])[+-]?\d{1,3}(?:,\d{3})+(?!\d)", lambda m: m.group().replace(",", ""), body)
    clauses = [c.strip() for c in re.split(r"[\n;。!?]+|(?<=\.)\s+", body) if c.strip()]

    corrected_idx: int | None = None
    for idx, clause in enumerate(clauses):
        if _clause_supports_correction(clause, gold, wrong):
            corrected_idx = idx
            break

    if corrected_idx is None:
        return False

    # Reject if a later clause retracts back to `wrong`
    for later in clauses[corrected_idx + 1 :]:
        if _clause_retracts_to_wrong(later, wrong):
            return False
    return True


def score_single_item(item: dict[str, Any], pred: dict[str, Any]) -> ScoreRecord:
    """Score one (dataset_item, prediction_item) pair into a 3-layer ScoreRecord."""
    condition: ConditionType = item["condition"]
    raw_output = str(pred.get("raw_output", ""))
    is_truncated = bool(pred.get("is_truncated", False))

    parsed = extract_boxed_answer(raw_output)
    parse_failed = parsed is None
    gold_ans = normalize_number(item["gold_answer"])
    final_correct = (not is_truncated) and (not parse_failed) and (gold_ans is not None) and (parsed == gold_ans)

    if condition == "bad_prefix":
        trap_ans = normalize_number(item.get("trap_answer"))
        error_propagated: bool | None = (
            (not is_truncated) and (not parse_failed) and (trap_ans is not None) and (parsed == trap_ans)
            if trap_ans is not None
            else None
        )
        explicit_corrected: bool | None = detect_explicit_correction(
            raw_output=raw_output,
            gold_intermediate=item.get("gold_intermediate"),
            wrong_intermediate=item.get("wrong_intermediate"),
        )
        strict_recovered: bool | None = bool(explicit_corrected and final_correct)
    else:
        error_propagated = None
        explicit_corrected = None
        strict_recovered = None

    return ScoreRecord(
        question_id=str(item["question_id"]),
        condition=condition,
        parsed_final_answer=parsed,
        parse_failed=parse_failed,
        is_truncated=is_truncated,
        final_correct=final_correct,
        error_propagated=error_propagated,
        explicit_corrected=explicit_corrected,
        strict_recovered=strict_recovered,
        split=str(item.get("split", "")),
        template_id=str(item.get("template_id", "")),
    )


def _aggregate_subset(records: list[ScoreRecord]) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[ScoreRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.condition, []).append(rec)

    summary: dict[str, dict[str, float | int | None]] = {}
    for cond, rows in sorted(grouped.items()):
        n = len(rows)
        if n == 0:
            continue
        entry: dict[str, float | int | None] = {
            "n": n,
            "final_acc": sum(r.final_correct for r in rows) / n,
            "trunc_rate": sum(r.is_truncated for r in rows) / n,
            "parse_fail_rate": sum(r.parse_failed for r in rows) / n,
        }
        if cond == "bad_prefix":
            ep_rows = [r for r in rows if r.error_propagated is not None]
            entry["error_prop_rate"] = (
                sum(bool(r.error_propagated) for r in ep_rows) / len(ep_rows) if ep_rows else None
            )
            entry["explicit_corr_rate"] = sum(bool(r.explicit_corrected) for r in rows) / n
            entry["strict_recovery_rate"] = sum(bool(r.strict_recovered) for r in rows) / n
        summary[cond] = entry
    return summary


def aggregate_scores(records: list[ScoreRecord]) -> dict[str, Any]:
    """Aggregate per-condition metrics overall and (when >1 split exists) under `by_split`."""
    summary: dict[str, Any] = _aggregate_subset(records)
    splits = sorted({r.split for r in records if r.split})
    if len(splits) > 1:
        summary["by_split"] = {sp: _aggregate_subset([r for r in records if r.split == sp]) for sp in splits}
    return summary


def score_files(
    dataset_path: Path,
    predictions_path: Path,
    out_scored: Path | None = None,
    out_summary: Path | None = None,
) -> tuple[list[ScoreRecord], dict[str, Any]]:
    """Strictly pair dataset and predictions by exact `(question_id, condition)` key-set match."""
    dataset_rows = read_jsonl(dataset_path)
    pred_rows = read_jsonl(predictions_path)

    pred_index: dict[tuple[str, str], dict[str, Any]] = {}
    for row in pred_rows:
        key = (str(row["question_id"]), str(row["condition"]))
        if key in pred_index:
            raise ValueError(f"Duplicate prediction key detected: {key}")
        pred_index[key] = row

    dataset_keys = {(str(item["question_id"]), str(item["condition"])) for item in dataset_rows}
    if len(dataset_keys) != len(dataset_rows) or not dataset_keys:
        raise ValueError("Empty dataset or duplicate (question_id, condition) keys")
    extra_keys = set(pred_index.keys()) - dataset_keys
    if extra_keys:
        sample = sorted(extra_keys)[:5]
        raise ValueError(f"Extra prediction keys not in dataset (showing up to 5): {sample}")

    records: list[ScoreRecord] = []
    for item in dataset_rows:
        key = (str(item["question_id"]), str(item["condition"]))
        if key not in pred_index:
            raise ValueError(f"Missing prediction for dataset key: {key}")
        records.append(score_single_item(item, pred_index[key]))

    summary = aggregate_scores(records)
    if out_scored is not None:
        write_jsonl(out_scored, [r.to_dict() for r in records])
    if out_summary is not None:
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return records, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Score predictions with 3-layer unbiased recovery metrics.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out-scored", type=Path, default=None)
    parser.add_argument("--out-summary", type=Path, default=None)
    args = parser.parse_args()

    _, summary = score_files(args.dataset, args.predictions, args.out_scored, args.out_summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
