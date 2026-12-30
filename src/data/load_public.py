"""Public multi-step arithmetic benchmark loaders & bad_prefix constructor (Primary Owner: 甲).

Hardened per 5-agent pre-GPU audit:
- Handles comma-formatted numbers in GSM8K `<<12*100=1,200>>` + safe AST validation so
  `gold_intermediate` is NEVER truncated from 1200 to 1.
- Supports optional `$` after `####` in GSM8K final answers.
- Keeps perturbed positive intermediate counts strictly `>= 1` (avoids impossible negative counts).
- Emits paired `q_only` + `good_prefix` + `bad_prefix` rows in `gsm8k_bad_prefix.jsonl`.
- Defaults SVAMP to `train+test` (all 1,000 zero-shot items; configurable via `--svamp-split`).
"""

from __future__ import annotations

import argparse
import ast
import operator
import random
import re
from pathlib import Path
from typing import Any

from src.common.io_utils import write_jsonl
from src.common.schemas import DatasetItem
from src.common.seed import set_seed
from src.eval.score import normalize_number

_NUM_PAT = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_GSM8K_CALC_RE = re.compile(rf"<<([^<>]+)=({_NUM_PAT})>>")
_PLAIN_EQ_RE = re.compile(rf"({_NUM_PAT}\s*[+\-*/]\s*{_NUM_PAT})\s*=\s*({_NUM_PAT})(?![0-9,.])")
_GSM8K_FINAL_RE = re.compile(rf"####\s*\$?\s*({_NUM_PAT})")

_SAFE_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_arith(expr: str) -> float | None:
    """Safely evaluate a plain arithmetic expression string via AST (no eval())."""
    cleaned = expr.replace(",", "").strip()
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            right = _eval(n.right)
            if isinstance(n.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError
            return float(_SAFE_OPS[type(n.op)](_eval(n.left), right))
        raise ValueError("Unsupported AST node")

    try:
        return _eval(node)
    except Exception:
        return None


def extract_gsm8k_gold_answer(answer_text: str) -> str | None:
    """Extract normalized numeric final answer after `####` in GSM8K."""
    m = _GSM8K_FINAL_RE.search(answer_text or "")
    if not m:
        return None
    return normalize_number(m.group(1))


def extract_first_step_equation(solution_text: str) -> tuple[str, int] | None:
    """Extract & AST-verify `(expr_str, integer_result)` from the first arithmetic step."""
    if not solution_text:
        return None

    candidates: list[tuple[str, str]] = []
    for m in _GSM8K_CALC_RE.finditer(solution_text):
        candidates.append((m.group(1).strip(), m.group(2).strip()))

    if not candidates:
        stripped = re.sub(r"<<[^<>]*>>", " ", solution_text)
        for m2 in _PLAIN_EQ_RE.finditer(stripped):
            candidates.append((m2.group(1).strip(), m2.group(2).strip()))

    for expr, val_str in candidates:
        norm = normalize_number(val_str)
        if norm is None or "." in norm:
            continue
        try:
            gold_int = int(norm)
        except ValueError:
            continue
        eval_val = _safe_eval_arith(expr)
        if eval_val is None or abs(eval_val - gold_int) > 1e-6:
            continue
        return expr, gold_int
    return None


def perturb_intermediate_value(gold_val: int, rng: random.Random) -> int:
    """Apply a realistic non-zero integer perturbation, keeping positive counts strictly >= 1."""
    if gold_val > 0:
        deltas = [d for d in (-4, -3, -2, -1, 1, 2, 3, 4) if gold_val + d >= 1]
    else:
        deltas = [-4, -3, -2, -1, 1, 2, 3, 4]
    return gold_val + rng.choice(deltas)


def build_gsm8k_items(
    raw_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    n_bad_prefix: int = 256,
) -> tuple[list[DatasetItem], list[DatasetItem]]:
    """Convert raw GSM8K rows into `(q_only_test_items, paired_3cond_prefix_subset)`."""
    set_seed(seed)
    rng = random.Random(seed)

    q_only_items: list[DatasetItem] = []
    prefix_candidates: list[tuple[str, str, str, str, int, int]] = []

    for idx, row in enumerate(raw_rows, start=1):
        qid = f"gsm8k_{idx:04d}"
        question = str(row["question"]).strip()
        answer_text = str(row["answer"]).strip()
        gold_ans = extract_gsm8k_gold_answer(answer_text)
        if gold_ans is None:
            continue

        q_only_items.append(
            DatasetItem(
                question_id=qid,
                template_id="gsm8k_test",
                split="gsm8k_test",
                condition="q_only",
                question=question,
                prefix_text="",
                gold_answer=gold_ans,
            )
        )

        step1 = extract_first_step_equation(answer_text)
        if step1 is not None:
            expr, gold_v = step1
            if str(gold_v) == gold_ans:
                continue  # Skip 1-step items where step1 == final answer
            wrong_v = perturb_intermediate_value(gold_v, rng)
            if wrong_v != gold_v and str(wrong_v) != gold_ans:
                prefix_candidates.append((qid, question, gold_ans, expr, gold_v, wrong_v))

    rng.shuffle(prefix_candidates)
    selected = prefix_candidates[: min(n_bad_prefix, len(prefix_candidates))]

    # Emit paired q_only + good_prefix + bad_prefix rows to control for prefix-format shift
    paired_prefix_items: list[DatasetItem] = []
    for qid, question, gold_ans, expr, gold_v, wrong_v in sorted(selected, key=lambda x: x[0]):
        paired_prefix_items.append(
            DatasetItem(
                question_id=qid,
                template_id="gsm8k_prefix",
                split="gsm8k_prefix",
                condition="q_only",
                question=question,
                prefix_text="",
                gold_answer=gold_ans,
                gold_intermediate=gold_v,
            )
        )
        paired_prefix_items.append(
            DatasetItem(
                question_id=qid,
                template_id="gsm8k_prefix",
                split="gsm8k_prefix",
                condition="good_prefix",
                question=question,
                prefix_text=f"Step 1: {expr} = {gold_v}.",
                gold_answer=gold_ans,
                gold_intermediate=gold_v,
            )
        )
        paired_prefix_items.append(
            DatasetItem(
                question_id=qid,
                template_id="gsm8k_prefix",
                split="gsm8k_prefix",
                condition="bad_prefix",
                question=question,
                prefix_text=f"Step 1: {expr} = {wrong_v}.",
                gold_answer=gold_ans,
                gold_intermediate=gold_v,
                wrong_intermediate=wrong_v,
                trap_answer=None,
            )
        )

    return q_only_items, paired_prefix_items


def build_svamp_items(raw_rows: list[dict[str, Any]]) -> list[DatasetItem]:
    """Convert raw SVAMP rows into normalized DatasetItems (`q_only`)."""
    items: list[DatasetItem] = []
    for idx, row in enumerate(raw_rows, start=1):
        qid = f"svamp_{idx:04d}"
        body = str(row.get("Body", "")).strip()
        q_part = str(row.get("Question", "")).strip()
        full_q = f"{body} {q_part}".strip() if body else str(row.get("question_concat", q_part)).strip()
        gold_ans = normalize_number(row.get("Answer"))
        if not full_q or gold_ans is None:
            continue
        items.append(
            DatasetItem(
                question_id=qid,
                template_id="svamp_test",
                split="svamp_test",
                condition="q_only",
                question=full_q,
                prefix_text="",
                gold_answer=gold_ans,
            )
        )
    return items


def _mock_raw_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gsm8k_mock = [
        {
            "question": "A store has 12 apples and buys 8 more, then sells 5. How many apples remain?",
            "answer": "First 12 + 8 = <<12+8=20>>20 apples. Then 20 - 5 = <<20-5=15>>15.\n#### $15",
        },
        {
            "question": "A factory produces 12 * 100 toys and ships 250. How many toys remain?",
            "answer": "Produced: 12 * 100 = <<12*100=1,200>>1,200 toys. Remaining: 1200 - 250 = <<1200-250=950>>950.\n#### 950",
        },
        {
            "question": "Sam splits 4 candies between 2 friends, then buys 7 more. How many does one friend + 7 equal?",
            "answer": "Each gets 4 / 2 = <<4/2=2>>2. Plus 7 is 2 + 7 = <<2+7=9>>9.\n#### 9",
        },
    ]
    svamp_mock = [
        {
            "Body": "There were 15 birds on a tree. 6 more birds flew in.",
            "Question": "How many birds are on the tree now?",
            "Answer": 21,
        },
        {
            "Body": "A baker made 30 cookies and packed them equally into 5 boxes.",
            "Question": "How many cookies are in each box?",
            "Answer": 6,
        },
    ]
    return gsm8k_mock, svamp_mock


def _load_hf_dataset(benchmark: str, svamp_split: str = "train+test") -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as err:
        raise RuntimeError(
            "Downloading real public benchmarks requires `datasets` installed (`pip install datasets`). "
            "Use `--mock` for local offline testing."
        ) from err

    if benchmark == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [dict(row) for row in ds]
    if benchmark == "svamp":
        ds = load_dataset("ChilleD/SVAMP", split=svamp_split)
        return [dict(row) for row in ds]
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Load GSM8K/SVAMP benchmarks and build public paired prefix subset.")
    parser.add_argument("--benchmark", choices=["gsm8k", "svamp", "all"], default="all")
    parser.add_argument("--svamp-split", type=str, default="train+test", help="HF split for ChilleD/SVAMP (default train+test = 1,000).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/public"))
    parser.add_argument("--n-bad-prefix", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true", help="Run offline mock loader for local CPU / CI testing.")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        gsm8k_raw, svamp_raw = _mock_raw_rows()
    else:
        gsm8k_raw = _load_hf_dataset("gsm8k") if args.benchmark in {"gsm8k", "all"} else []
        svamp_raw = _load_hf_dataset("svamp", svamp_split=args.svamp_split) if args.benchmark in {"svamp", "all"} else []

    if gsm8k_raw:
        q_only, paired_pref = build_gsm8k_items(gsm8k_raw, seed=args.seed, n_bad_prefix=args.n_bad_prefix)
        p1 = write_jsonl(out_dir / "gsm8k_test.jsonl", [i.to_dict() for i in q_only])
        p2 = write_jsonl(out_dir / "gsm8k_bad_prefix.jsonl", [i.to_dict() for i in paired_pref])
        print(f"[OK] GSM8K test ({len(q_only)} items) -> {p1}")
        print(f"[OK] GSM8K paired prefix ({len(paired_pref)} rows = {len(paired_pref)//3} questions x 3) -> {p2}")

    if svamp_raw:
        svamp_items = build_svamp_items(svamp_raw)
        p3 = write_jsonl(out_dir / "svamp_test.jsonl", [i.to_dict() for i in svamp_items])
        print(f"[OK] SVAMP ({len(svamp_items)} items, split={args.svamp_split}) -> {p3}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
