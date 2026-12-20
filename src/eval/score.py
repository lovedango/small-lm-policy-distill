"""Three-layer unbiased evaluation scorer & strict RLVR reward verifier (Primary Owner: 甲).

Metrics decomposed per V2 protocol:
1. Final-Acc (`final_correct`): Exact match of final \\boxed{...} answer against gold_answer.
2. Error-Prop (`error_propagated`): On bad_prefix, exact match against precomputed trap_answer.
3. Explicit-Corr (`explicit_corrected`): Explicit, non-hedged correction to gold_intermediate.
4. Strict-Recovery (`strict_recovered`): explicit_corrected AND final_correct.

All truncated and parse-failed items are retained in the primary denominators.

Usage:
    python -m src.eval.score --dataset data/samples/sample_12.jsonl \
        --predictions outputs/mock_run/predictions.jsonl \
        --out-scored outputs/mock_run/scored.jsonl \
        --out-summary outputs/mock_run/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.common.io_utils import read_jsonl, write_jsonl
from src.common.schemas import ConditionType, ScoreRecord

_VALID_NUMBER_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
_HEDGING_OR_MULTI_RE = re.compile(r"\b(?:or|either|maybe|perhaps|possibly|approximately)\b|或者|或|可能", re.IGNORECASE)
_NEGATION_BEFORE_NUM_RE = re.compile(
    r"(?:\b(?:not|isn't|is\s+not|aren't|wasn't|never|no|instead\s+of|rather\s+than)\b|!=|≠|不是|并非|而不是)\s*$",
    re.IGNORECASE,
)


def normalize_number(value: str | int | float | None) -> str | None:
    """Normalize a single numeric value into canonical string form, or None if invalid."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    # Strip outer math delimiters or trailing period
    text = text.strip("$").strip()
    if text.endswith(".") and text.count(".") == 1:
        text = text[:-1].strip()
    if not _VALID_NUMBER_RE.match(text):
        return None
    cleaned = text.replace(",", "")
    try:
        dec = Decimal(cleaned).normalize()
    except InvalidOperation:
        return None
    # Avoid scientific notation like 2E+1 for integer 20 or 1E+2 for 100
    if dec == dec.to_integral_value():
        return str(int(dec))
    return format(dec, "f").rstrip("0").rstrip(".")


def extract_boxed_answer(raw_output: str) -> str | None:
    """Extract and normalize the LAST \\boxed{...} answer from model output."""
    if not raw_output:
        return None
    marker = r"\boxed{"
    spans: list[str] = []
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
            spans.append(raw_output[idx + len(marker) : cursor - 1])
            start = cursor
        else:
            break
    if not spans:
        return None
    return normalize_number(spans[-1])


def strict_final_answer_reward(
    raw_output: str,
    gold_answer: str | int | float,
    is_truncated: bool = False,
) -> float:
    """Independent Stage-2 RLVR verifier: ONLY checks strict final \\boxed{} answer."""
    if is_truncated:
        return 0.0
    parsed = extract_boxed_answer(raw_output)
    gold = normalize_number(gold_answer)
    if parsed is None or gold is None:
        return 0.0
    return 1.0 if parsed == gold else 0.0


def _strip_boxed(text: str) -> str:
    return re.sub(r"\\boxed\{[^{}]*\}", "", text)


def _has_negation_before(clause: str, match_start: int) -> bool:
    prefix = clause[max(0, match_start - 36) : match_start]
    return bool(_NEGATION_BEFORE_NUM_RE.search(prefix))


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

    body = _strip_boxed(raw_output)
    clauses = re.split(r"[\n;。!?]+|(?<=\.)\s+", body)

    # 1. Preferred explicit tag: `Correction: <gold>`
    for clause in clauses:
        m_tag = re.search(r"(?:\bcorrection\b|更正)\s*[:：]\s*(.+)$", clause, re.IGNORECASE)
        if not m_tag:
            continue
        rhs = m_tag.group(1).strip()
        if _HEDGING_OR_MULTI_RE.search(rhs):
            continue
        nums_in_rhs = [
            (m.start(), normalize_number(m.group(0)))
            for m in _NUMBER_TOKEN_RE.finditer(rhs)
        ]
        valid_nums = [(pos, n) for pos, n in nums_in_rhs if n is not None]
        if not valid_nums:
            continue
        # Reject multi-candidate dumping like `Correction: 18, 19, 20, 21`
        unique_non_wrong = {n for _, n in valid_nums if n != wrong}
        if len(unique_non_wrong) > 1:
            continue
        # Reject if negated before gold, e.g. `Correction: not 20, still 18`
        for pos, n in valid_nums:
            if n == gold and not _has_negation_before(rhs, pos):
                # Ensure if wrong also appears, it's clearly the replaced old value (e.g. `18 -> 20` or `not 18, 20`)
                if wrong is not None and any(nv == wrong for _, nv in valid_nums):
                    arrow_ok = bool(
                        re.search(rf"{re.escape(wrong)}\s*(?:->|=>|→|to|改为|变为)\s*{re.escape(gold)}\b", rhs)
                        or re.search(rf"(?:not|instead of|不是)\s*{re.escape(wrong)}[^0-9+-]*{re.escape(gold)}\b", rhs, re.IGNORECASE)
                    )
                    if not arrow_ok:
                        continue
                return True

    # 2. Explicit replacement arrow anywhere in a non-hedged clause: `<wrong> -> <gold>`
    if wrong is not None:
        arrow_re = re.compile(rf"(?<![0-9+-]){re.escape(wrong)}\s*(?:->|=>|→)\s*{re.escape(gold)}(?![0-9])")
        for clause in clauses:
            if _HEDGING_OR_MULTI_RE.search(clause):
                continue
            if arrow_re.search(clause):
                return True

    # 3. Natural language explicit correction phrases
    cue_re = re.compile(
        r"(?:\b(?:should\s+be|actually(?:\s+equals|\s+is)?|correct(?:ed)?(?:\s+value|\s+result|\s+step)?\s*(?:is|to|=)|replace[ds]?\s+[^.;]*?\s+with|but\s+(?:it\s+is|it's|equals))\b|应为|应该是|实际上是|改为)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
        re.IGNORECASE,
    )
    for clause in clauses:
        if _HEDGING_OR_MULTI_RE.search(clause):
            continue
        for match in cue_re.finditer(clause):
            cand = normalize_number(match.group(1))
            if cand != gold:
                continue
            if _has_negation_before(clause, match.start(1)):
                continue
            # Reject clauses stuffing >= 3 distinct numbers after the cue
            after_cue = clause[match.start() :]
            after_nums = {
                normalize_number(m.group(0))
                for m in _NUMBER_TOKEN_RE.finditer(after_cue)
                if normalize_number(m.group(0)) is not None
            }
            if len(after_nums - ({wrong} if wrong is not None else set())) > 1:
                continue
            return True

    return False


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
    )


def aggregate_scores(records: list[ScoreRecord]) -> dict[str, dict[str, float | int | None]]:
    """Aggregate per-condition metrics, keeping truncated & parse-failed rows in denominators."""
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


def score_files(
    dataset_path: Path,
    predictions_path: Path,
    out_scored: Path | None = None,
    out_summary: Path | None = None,
) -> tuple[list[ScoreRecord], dict[str, dict[str, float | int | None]]]:
    """Pair dataset and predictions by (question_id, condition) and score all items."""
    dataset_rows = read_jsonl(dataset_path)
    pred_rows = read_jsonl(predictions_path)

    pred_index: dict[tuple[str, str], dict[str, Any]] = {}
    for row in pred_rows:
        key = (str(row["question_id"]), str(row["condition"]))
        if key in pred_index:
            raise ValueError(f"Duplicate prediction key detected: {key}")
        pred_index[key] = row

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
