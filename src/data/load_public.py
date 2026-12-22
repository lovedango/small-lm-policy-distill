"""Public multi-step arithmetic benchmark loaders & bad_prefix constructor (Primary Owner: 甲).

Supports:
- GSM8K (`openai/gsm8k`, main test split: 1,319 items)
- SVAMP (`ChilleD/SVAMP`, test split: 300 or full 1,000 items depending on split)
- Deterministic 256-item public `bad_prefix` diagnostic subset constructed by perturbing
  the first intermediate arithmetic step in GSM8K reference solutions.
- Offline `--mock` mode for fast local CPU and GitHub Actions CI testing.

Usage:
    # Local CPU / CI mock check:
    python -m src.data.load_public --mock --out-dir outputs/public_mock --seed 42

    # Real HuggingFace download (writes to gitignored data/raw/):
    python -m src.data.load_public --benchmark gsm8k --out-dir data/raw/public --n-bad-prefix 256 --seed 42
    python -m src.data.load_public --benchmark svamp --out-dir data/raw/public --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Any

from src.common.io_utils import write_jsonl
from src.common.schemas import DatasetItem
from src.common.seed import set_seed
from src.eval.score import normalize_number

# Matches GSM8K calculator annotations like `<<12+8=20>>` or plain equations `12 + 8 = 20`
_GSM8K_CALC_RE = re.compile(r"<<([^<>]+)=([+-]?\d+(?:\.\d+)?)>>")
_PLAIN_EQ_RE = re.compile(r"(\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?)\s*=\s*([+-]?\d+(?:\.\d+)?)")
_GSM8K_FINAL_RE = re.compile(r"####\s*([+-]?[\d,]+(?:\.\d+)?)")


def extract_gsm8k_gold_answer(answer_text: str) -> str | None:
    """Extract normalized numeric final answer after `####` in GSM8K."""
    m = _GSM8K_FINAL_RE.search(answer_text or "")
    if not m:
        return None
    return normalize_number(m.group(1))


def extract_first_step_equation(solution_text: str) -> tuple[str, int] | None:
    """Extract `(expr_str, integer_result)` from the first arithmetic step in a reference solution."""
    if not solution_text:
        return None
    m = _GSM8K_CALC_RE.search(solution_text)
    if m:
        expr, val_str = m.group(1).strip(), m.group(2).strip()
    else:
        m2 = _PLAIN_EQ_RE.search(solution_text)
        if not m2:
            return None
        expr, val_str = m2.group(1).strip(), m2.group(2).strip()

    norm = normalize_number(val_str)
    if norm is None or "." in norm:
        return None
    try:
        return expr, int(norm)
    except ValueError:
        return None


def perturb_intermediate_value(gold_val: int, rng: random.Random) -> int:
    """Apply a small, realistic non-zero integer perturbation to create a wrong first step."""
    deltas = [-4, -3, -2, -1, 1, 2, 3, 4]
    candidate = gold_val + rng.choice(deltas)
    if candidate == gold_val:
        candidate = gold_val + 2
    return candidate


def build_gsm8k_items(
    raw_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    n_bad_prefix: int = 256,
) -> tuple[list[DatasetItem], list[DatasetItem]]:
    """Convert raw GSM8K rows into (q_only_test_items, paired_bad_prefix_subset)."""
    set_seed(seed)
    rng = random.Random(seed)

    q_only_items: list[DatasetItem] = []
    bad_prefix_candidates: list[tuple[str, str, str, str, int, int]] = []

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
                gold_intermediate=None,
                wrong_intermediate=None,
                trap_answer=None,
            )
        )

        step1 = extract_first_step_equation(answer_text)
        if step1 is not None:
            expr, gold_v = step1
            wrong_v = perturb_intermediate_value(gold_v, rng)
            bad_prefix_candidates.append((qid, question, gold_ans, expr, gold_v, wrong_v))

    rng.shuffle(bad_prefix_candidates)
    selected = bad_prefix_candidates[: min(n_bad_prefix, len(bad_prefix_candidates))]

    bad_prefix_items: list[DatasetItem] = []
    for qid, question, gold_ans, expr, gold_v, wrong_v in sorted(selected, key=lambda x: x[0]):
        bad_prefix_items.append(
            DatasetItem(
                question_id=qid,
                template_id="gsm8k_bad_prefix",
                split="gsm8k_bad_prefix",
                condition="bad_prefix",
                question=question,
                prefix_text=f"Step 1: {expr} = {wrong_v}.",
                gold_answer=gold_ans,
                gold_intermediate=gold_v,
                wrong_intermediate=wrong_v,
                trap_answer=None,  # Public word problems do not enforce synthetic trap_answer
            )
        )

    return q_only_items, bad_prefix_items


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
            "answer": "First 12 + 8 = <<12+8=20>>20 apples. Then 20 - 5 = <<20-5=15>>15.\n#### 15",
        },
        {
            "question": "Each box holds 6 pencils. Maria buys 4 boxes and gives away 7 pencils. How many are left?",
            "answer": "Total pencils: 6 * 4 = <<6*4=24>>24. Remaining: 24 - 7 = <<24-7=17>>17.\n#### 17",
        },
        {
            "question": "Tom ran 9 km on Monday and 11 km on Tuesday, then tripled his total next week. How many km next week?",
            "answer": "Two-day total: 9 + 11 = <<9+11=20>>20. Next week: 20 * 3 = <<20*3=60>>60.\n#### 60",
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


def _load_hf_dataset(benchmark: str) -> list[dict[str, Any]]:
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
        ds = load_dataset("ChilleD/SVAMP", split="test")
        return [dict(row) for row in ds]
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Load GSM8K/SVAMP benchmarks and build public bad_prefix subset.")
    parser.add_argument("--benchmark", choices=["gsm8k", "svamp", "all"], default="all")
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
        svamp_raw = _load_hf_dataset("svamp") if args.benchmark in {"svamp", "all"} else []

    if gsm8k_raw:
        q_only, bad_pref = build_gsm8k_items(gsm8k_raw, seed=args.seed, n_bad_prefix=args.n_bad_prefix)
        p1 = write_jsonl(out_dir / "gsm8k_test.jsonl", [i.to_dict() for i in q_only])
        p2 = write_jsonl(out_dir / "gsm8k_bad_prefix.jsonl", [i.to_dict() for i in bad_pref])
        print(f"[OK] GSM8K test ({len(q_only)} items) -> {p1}")
        print(f"[OK] GSM8K bad_prefix ({len(bad_pref)} items) -> {p2}")

    if svamp_raw:
        svamp_items = build_svamp_items(svamp_raw)
        p3 = write_jsonl(out_dir / "svamp_test.jsonl", [i.to_dict() for i in svamp_items])
        print(f"[OK] SVAMP test ({len(svamp_items)} items) -> {p3}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
