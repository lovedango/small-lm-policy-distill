"""Deterministic, template-family-disjoint synthetic arithmetic generator (Primary Owner: 甲).

Supports:
- Strictly disjoint template families across train / valid / test_ood / rlvr_train.
- Exact number-level isolation between train and test_id.
- Paired evaluation rows (`q_only`, `good_prefix`, `bad_prefix`) with precomputed
  `gold_intermediate`, `wrong_intermediate`, `gold_answer`, and `trap_answer`.

Usage:
    python -m src.data.generate_synth --mode sample12 --out-dir data/samples --seed 42
    python -m src.data.generate_synth --mode full --out-dir data/frozen/synth_v2 --seed 42
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.common.io_utils import write_jsonl
from src.common.schemas import DatasetItem
from src.common.seed import set_seed


@dataclass(frozen=True)
class RawProblem:
    """Intermediate representation of a generated multi-step arithmetic item."""

    template_id: str
    signature: tuple[int, ...]
    question: str
    step1_expr: str
    gold_intermediate: int
    wrong_intermediate: int
    gold_answer: int
    trap_answer: int


TemplateFn = Callable[[random.Random], RawProblem]


def _pick_wrong_value(rng: random.Random, gold_val: int) -> int:
    """Create a realistic small arithmetic perturbation distinct from gold_val."""
    deltas = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
    return gold_val + rng.choice(deltas)


def _t_id_01(rng: random.Random) -> RawProblem:
    a, b, c, d = rng.randint(11, 49), rng.randint(11, 49), rng.randint(2, 9), rng.randint(5, 40)
    v = a + b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_ID_01",
        signature=(a, b, c, d),
        question=f"Compute ({a} + {b}) * {c} - {d}.",
        step1_expr=f"{a} + {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v * c - d,
        trap_answer=v_bad * c - d,
    )


def _t_id_02(rng: random.Random) -> RawProblem:
    a, b, c, d = rng.randint(20, 75), rng.randint(10, 45), rng.randint(2, 9), rng.randint(5, 50)
    v = a - b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_ID_02",
        signature=(a, b, c, d),
        question=f"Compute ({a} - {b}) * {c} + {d}.",
        step1_expr=f"{a} - {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v * c + d,
        trap_answer=v_bad * c + d,
    )


def _t_id_03(rng: random.Random) -> RawProblem:
    a, b, c, d = rng.randint(6, 19), rng.randint(4, 15), rng.randint(3, 14), rng.randint(3, 12)
    v = a * b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_ID_03",
        signature=(a, b, c, d),
        question=f"Compute ({a} * {b}) + {c} * {d}.",
        step1_expr=f"{a} * {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v + c * d,
        trap_answer=v_bad + c * d,
    )


def _t_id_04(rng: random.Random) -> RawProblem:
    a, b, c, d = rng.randint(7, 35), rng.randint(6, 30), rng.randint(4, 18), rng.randint(3, 15)
    v = a + b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_ID_04",
        signature=(a, b, c, d),
        question=f"Compute ({a} + {b}) * ({c} + {d}).",
        step1_expr=f"{a} + {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v * (c + d),
        trap_answer=v_bad * (c + d),
    )


def _t_val_01(rng: random.Random) -> RawProblem:
    a, b, c, d = rng.randint(8, 22), rng.randint(5, 16), rng.randint(10, 45), rng.randint(5, 35)
    v = a * b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_VAL_01",
        signature=(a, b, c, d),
        question=f"Compute ({a} * {b}) - {c} - {d}.",
        step1_expr=f"{a} * {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v - c - d,
        trap_answer=v_bad - c - d,
    )


def _t_val_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(9, 32), rng.randint(9, 32)
    c, d, e = rng.randint(2, 8), rng.randint(4, 14), rng.randint(3, 11)
    v = a + b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_VAL_02",
        signature=(a, b, c, d, e),
        question=f"Compute ({a} + {b}) * {c} + {d} * {e}.",
        step1_expr=f"{a} + {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v * c + d * e,
        trap_answer=v_bad * c + d * e,
    )


def _t_ood_01(rng: random.Random) -> RawProblem:
    a, b = rng.randint(18, 60), rng.randint(8, 35)
    c = rng.randint(12, 30)
    d = rng.randint(3, 25)
    if c == d:
        d += 2
    v = a - b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_OOD_01",
        signature=(a, b, c, d),
        question=f"Compute ({a} - {b}) * ({c} - {d}).",
        step1_expr=f"{a} - {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v * (c - d),
        trap_answer=v_bad * (c - d),
    )


def _t_ood_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(12, 42), rng.randint(11, 38)
    c, d, e = rng.randint(3, 9), rng.randint(4, 13), rng.randint(3, 12)
    v = a + b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_OOD_02",
        signature=(a, b, c, d, e),
        question=f"Compute {c} * ({a} + {b}) - {d} * {e}.",
        step1_expr=f"{a} + {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=c * v - d * e,
        trap_answer=c * v_bad - d * e,
    )


def _t_ood_03(rng: random.Random) -> RawProblem:
    a, b = rng.randint(5, 16), rng.randint(4, 14)
    c, d, e = rng.randint(5, 25), rng.randint(2, 7), rng.randint(6, 40)
    v = a * b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_OOD_03",
        signature=(a, b, c, d, e),
        question=f"Compute (({a} * {b}) + {c}) * {d} - {e}.",
        step1_expr=f"{a} * {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=(v + c) * d - e,
        trap_answer=(v_bad + c) * d - e,
    )


def _t_rlvr_01(rng: random.Random) -> RawProblem:
    a, b, c = rng.randint(6, 28), rng.randint(6, 28), rng.randint(5, 22)
    d, e = rng.randint(2, 8), rng.randint(5, 45)
    v = a + b + c
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_RLVR_01",
        signature=(a, b, c, d, e),
        question=f"Compute ({a} + {b} + {c}) * {d} - {e}.",
        step1_expr=f"{a} + {b} + {c}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=v * d - e,
        trap_answer=v_bad * d - e,
    )


def _t_rlvr_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(6, 17), rng.randint(4, 14)
    c, d, e = rng.randint(4, 24), rng.randint(2, 7), rng.randint(5, 35)
    v = a * b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_RLVR_02",
        signature=(a, b, c, d, e),
        question=f"Compute (({a} * {b}) - {c}) * {d} + {e}.",
        step1_expr=f"{a} * {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=(v - c) * d + e,
        trap_answer=(v_bad - c) * d + e,
    )


def _t_rlvr_03(rng: random.Random) -> RawProblem:
    a, b = rng.randint(15, 55), rng.randint(8, 35)
    c, d, e = rng.randint(4, 14), rng.randint(2, 9), rng.randint(3, 12)
    v = a - b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_RLVR_03",
        signature=(a, b, c, d, e),
        question=f"Compute {d} * ({a} - {b}) + {c} * {e}.",
        step1_expr=f"{a} - {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=d * v + c * e,
        trap_answer=d * v_bad + c * e,
    )


TEMPLATE_REGISTRY: dict[str, list[TemplateFn]] = {
    "id": [_t_id_01, _t_id_02, _t_id_03, _t_id_04],
    "valid": [_t_val_01, _t_val_02],
    "ood": [_t_ood_01, _t_ood_02, _t_ood_03],
    "rlvr": [_t_rlvr_01, _t_rlvr_02, _t_rlvr_03],
}


def sample_unique_problems(
    templates: list[TemplateFn],
    count: int,
    rng: random.Random,
    seen_keys: set[tuple[str, tuple[int, ...]]],
) -> list[RawProblem]:
    """Sample `count` unique problems balanced across `templates`, avoiding `seen_keys`."""
    problems: list[RawProblem] = []
    attempts = 0
    max_attempts = max(count * 50, 1000)

    while len(problems) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Unable to sample {count} unique problems after {max_attempts} attempts.")
        fn = templates[len(problems) % len(templates)]
        prob = fn(rng)
        key = (prob.template_id, prob.signature)
        if key in seen_keys:
            continue
        if prob.wrong_intermediate == prob.gold_intermediate or prob.trap_answer == prob.gold_answer:
            continue
        seen_keys.add(key)
        problems.append(prob)
    return problems


def expand_to_dataset_items(
    problems: list[RawProblem],
    split: str,
    id_prefix: str,
    paired_eval: bool,
) -> list[DatasetItem]:
    """Convert RawProblems into either train (`q_only`) or 3-condition paired eval rows."""
    items: list[DatasetItem] = []
    for idx, prob in enumerate(problems, start=1):
        qid = f"{id_prefix}_{idx:04d}"
        if not paired_eval:
            items.append(
                DatasetItem(
                    question_id=qid,
                    template_id=prob.template_id,
                    split=split,
                    condition="q_only",
                    question=prob.question,
                    prefix_text="",
                    gold_answer=prob.gold_answer,
                    gold_intermediate=prob.gold_intermediate,
                    wrong_intermediate=None,
                    trap_answer=None,
                )
            )
            continue

        items.append(
            DatasetItem(
                question_id=qid,
                template_id=prob.template_id,
                split=split,
                condition="q_only",
                question=prob.question,
                prefix_text="",
                gold_answer=prob.gold_answer,
                gold_intermediate=prob.gold_intermediate,
                wrong_intermediate=None,
                trap_answer=None,
            )
        )
        items.append(
            DatasetItem(
                question_id=qid,
                template_id=prob.template_id,
                split=split,
                condition="good_prefix",
                question=prob.question,
                prefix_text=f"Step 1: {prob.step1_expr} = {prob.gold_intermediate}.",
                gold_answer=prob.gold_answer,
                gold_intermediate=prob.gold_intermediate,
                wrong_intermediate=None,
                trap_answer=None,
            )
        )
        items.append(
            DatasetItem(
                question_id=qid,
                template_id=prob.template_id,
                split=split,
                condition="bad_prefix",
                question=prob.question,
                prefix_text=f"Step 1: {prob.step1_expr} = {prob.wrong_intermediate}.",
                gold_answer=prob.gold_answer,
                gold_intermediate=prob.gold_intermediate,
                wrong_intermediate=prob.wrong_intermediate,
                trap_answer=prob.trap_answer,
            )
        )
    return items


def generate_sample12(out_dir: Path, seed: int) -> Path:
    """Generate the Stage-0 12-item paired smoke dataset (4 questions x 3 conditions)."""
    set_seed(seed)
    rng = random.Random(seed)
    seen: set[tuple[str, tuple[int, ...]]] = set()
    # 2 ID templates + 2 OOD templates => 4 questions x 3 conditions = 12 rows
    templates = [TEMPLATE_REGISTRY["id"][0], TEMPLATE_REGISTRY["id"][1], TEMPLATE_REGISTRY["ood"][0], TEMPLATE_REGISTRY["ood"][2]]
    problems = sample_unique_problems(templates, count=4, rng=rng, seen_keys=seen)
    items = expand_to_dataset_items(problems, split="sample12", id_prefix="sample", paired_eval=True)
    out_path = out_dir / "sample_12.jsonl"
    write_jsonl(out_path, [item.to_dict() for item in items])
    return out_path


def generate_full_suite(
    out_dir: Path,
    seed: int,
    n_train: int = 1024,
    n_valid: int = 256,
    n_test_id: int = 256,
    n_test_ood: int = 256,
    n_rlvr: int = 1024,
    n_pilot: int = 64,
) -> dict[str, Path]:
    """Generate the full V2 template-family-isolated synthetic suite."""
    set_seed(seed)
    rng = random.Random(seed)
    seen: set[tuple[str, tuple[int, ...]]] = set()

    train_probs = sample_unique_problems(TEMPLATE_REGISTRY["id"], n_train, rng, seen)
    test_id_probs = sample_unique_problems(TEMPLATE_REGISTRY["id"], n_test_id, rng, seen)
    valid_probs = sample_unique_problems(TEMPLATE_REGISTRY["valid"], n_valid, rng, seen)
    pilot_probs = sample_unique_problems(TEMPLATE_REGISTRY["valid"], n_pilot, rng, seen)
    test_ood_probs = sample_unique_problems(TEMPLATE_REGISTRY["ood"], n_test_ood, rng, seen)
    rlvr_probs = sample_unique_problems(TEMPLATE_REGISTRY["rlvr"], n_rlvr, rng, seen)

    train_items = expand_to_dataset_items(train_probs, "train", "tr", paired_eval=False)
    valid_items = expand_to_dataset_items(valid_probs, "valid", "va", paired_eval=True)
    pilot_items = expand_to_dataset_items(pilot_probs, "pilot", "pi", paired_eval=True)
    test_items = expand_to_dataset_items(test_id_probs, "test_id", "tid", paired_eval=True) + expand_to_dataset_items(
        test_ood_probs, "test_ood", "tood", paired_eval=True
    )
    rlvr_items = expand_to_dataset_items(rlvr_probs, "rlvr_train", "rl", paired_eval=False)

    outputs = {
        "train": write_jsonl(out_dir / "train.jsonl", [i.to_dict() for i in train_items]),
        "valid": write_jsonl(out_dir / "valid.jsonl", [i.to_dict() for i in valid_items]),
        "pilot": write_jsonl(out_dir / "pilot.jsonl", [i.to_dict() for i in pilot_items]),
        "test": write_jsonl(out_dir / "test.jsonl", [i.to_dict() for i in test_items]),
        "rlvr_train": write_jsonl(out_dir / "rlvr_train.jsonl", [i.to_dict() for i in rlvr_items]),
    }
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate template-disjoint synthetic arithmetic datasets.")
    parser.add_argument("--mode", choices=["sample12", "full"], default="sample12")
    parser.add_argument("--out-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "sample12":
        path = generate_sample12(args.out_dir, args.seed)
        print(f"[OK] Wrote 12-item smoke sample to {path}")
        return 0

    outputs = generate_full_suite(args.out_dir, args.seed)
    for name, path in outputs.items():
        print(f"[OK] Wrote {name} split -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
