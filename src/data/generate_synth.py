"""Deterministic, template-family-disjoint synthetic arithmetic generator (Primary Owner: 甲).

Supports two difficulty tiers:
- `standard` (synth_v2): 2–3 step parenthesized arithmetic (preserved for backward compatibility).
- `hard` (synth_v3): 4–6 step multi-variable dependent state chains designed to land
  `Qwen2.5-1.5B-Instruct` squarely inside the 35%–60% pilot discrimination window while
  keeping `Qwen2.5-7B-Instruct` >= 85%.

Upgrades per 5-agent audit:
- Canonicalizes commutative operands in `seen_keys` (zero mathematical train/test_id overlap).
- Rejects degenerate problems where `gold_intermediate == gold_answer` or `wrong_intermediate == trap_answer`.

Usage:
    python -m src.data.generate_synth --mode sample12 --out-dir data/samples --seed 42
    python -m src.data.generate_synth --mode full --difficulty hard --out-dir data/frozen/synth_v3 --seed 42
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from src.common.io_utils import write_jsonl
from src.common.schemas import DatasetItem
from src.common.seed import set_seed

DifficultyType = Literal["standard", "hard"]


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


def _pick_wrong_value(rng: random.Random, gold_val: int, *, hard: bool = False) -> int:
    """Create a realistic arithmetic perturbation distinct from gold_val."""
    deltas = [-20, -10, -7, -4, -3, -2, -1, 1, 2, 3, 4, 7, 10, 20] if hard else [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
    return gold_val + rng.choice(deltas)


def _pair(x: int, y: int) -> tuple[int, int]:
    """Canonicalize commutative operand pair (x, y)."""
    return (x, y) if x <= y else (y, x)


# =====================================================================
# Standard Difficulty Templates (synth_v2, kept for backward compatibility)
# =====================================================================


def _t_id_01(rng: random.Random) -> RawProblem:
    a, b, c, d = rng.randint(11, 49), rng.randint(11, 49), rng.randint(2, 9), rng.randint(5, 40)
    v = a + b
    v_bad = _pick_wrong_value(rng, v)
    return RawProblem(
        template_id="T_ID_01",
        signature=(*_pair(a, b), c, d),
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
    p1, p2 = _pair(a, b), _pair(c, d)
    sig = (*p1, *p2) if p1 <= p2 else (*p2, *p1)
    return RawProblem(
        template_id="T_ID_03",
        signature=sig,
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
    p1, p2 = _pair(a, b), _pair(c, d)
    sig = (*p1, *p2) if p1 <= p2 else (*p2, *p1)
    return RawProblem(
        template_id="T_ID_04",
        signature=sig,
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
        signature=(*_pair(a, b), *_pair(c, d)),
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
        signature=(*_pair(a, b), c, *_pair(d, e)),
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
        signature=(*_pair(a, b), c, *_pair(d, e)),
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
        signature=(*_pair(a, b), c, d, e),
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
        signature=(*sorted((a, b, c)), d, e),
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
        signature=(*_pair(a, b), c, d, e),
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
        signature=(a, b, d, *_pair(c, e)),
        question=f"Compute {d} * ({a} - {b}) + {c} * {e}.",
        step1_expr=f"{a} - {b}",
        gold_intermediate=v,
        wrong_intermediate=v_bad,
        gold_answer=d * v + c * e,
        trap_answer=d * v_bad + c * e,
    )


# =====================================================================
# Hard Difficulty Templates (synth_v3: 4–6 step multi-variable state chains)
# Designed to avoid Qwen2.5-1.5B-Instruct ceiling effects (~35%–60% baseline)
# =====================================================================


def _h_id_01(rng: random.Random) -> RawProblem:
    a, b = rng.randint(17, 69), rng.randint(13, 49)
    c, d, e = rng.randint(23, 89), rng.randint(7, 19), rng.randint(11, 37)
    f, g = rng.randint(13, 29), rng.randint(14, 38)
    s1 = a * b - c
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * d - e * f
        x3 = x2 + g * (d - 3) - 2 * x1
        return x3

    return RawProblem(
        template_id="H_ID_01",
        signature=(*_pair(a, b), c, d, *_pair(e, f), g),
        question=(
            f"Given the state chain: s1 = {a} * {b} - {c}; "
            f"s2 = s1 * {d} - {e} * {f}; "
            f"s3 = s2 + {g} * ({d} - 3) - 2 * s1. Compute s3."
        ),
        step1_expr=f"s1 = {a} * {b} - {c}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_id_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(21, 79), rng.randint(14, 53)
    c, d = rng.randint(12, 39), rng.randint(8, 23)
    e, f = rng.randint(15, 44), rng.randint(6, 17)
    s1 = a * b + c * d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = (x1 - e * f) * 3
        x3 = x2 - x1 + (c - d) * e
        return x3

    return RawProblem(
        template_id="H_ID_02",
        signature=(*_pair(a, b), c, d, *_pair(e, f)),
        question=(
            f"Given the state chain: s1 = {a} * {b} + {c} * {d}; "
            f"s2 = (s1 - {e} * {f}) * 3; "
            f"s3 = s2 - s1 + ({c} - {d}) * {e}. Compute s3."
        ),
        step1_expr=f"s1 = {a} * {b} + {c} * {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_id_03(rng: random.Random) -> RawProblem:
    a, b = rng.randint(31, 95), rng.randint(17, 58)
    c, d = rng.randint(13, 34), rng.randint(9, 27)
    e, f = rng.randint(11, 29), rng.randint(12, 33)
    s1 = (a - b) * c + d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * e - f * c
        x3 = (x2 + x1) * 2 - d * f
        return x3

    return RawProblem(
        template_id="H_ID_03",
        signature=(a, b, c, d, e, f),
        question=(
            f"Given the state chain: s1 = ({a} - {b}) * {c} + {d}; "
            f"s2 = s1 * {e} - {f} * {c}; "
            f"s3 = (s2 + s1) * 2 - {d} * {f}. Compute s3."
        ),
        step1_expr=f"s1 = ({a} - {b}) * {c} + {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_id_04(rng: random.Random) -> RawProblem:
    a, b = rng.randint(19, 64), rng.randint(16, 47)
    c, d = rng.randint(15, 42), rng.randint(11, 29)
    e, f = rng.randint(7, 19), rng.randint(25, 85)
    s1 = a * b - c * d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * e + f
        x3 = x2 * 2 - x1 * (e - 2) - c * e
        return x3

    return RawProblem(
        template_id="H_ID_04",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the state chain: s1 = {a} * {b} - {c} * {d}; "
            f"s2 = s1 * {e} + {f}; "
            f"s3 = s2 * 2 - s1 * ({e} - 2) - {c} * {e}. Compute s3."
        ),
        step1_expr=f"s1 = {a} * {b} - {c} * {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_val_01(rng: random.Random) -> RawProblem:
    a, b = rng.randint(23, 74), rng.randint(15, 46)
    c, d = rng.randint(18, 55), rng.randint(8, 21)
    e, f = rng.randint(14, 36), rng.randint(9, 25)
    s1 = a * b - c
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = (x1 + e * f) * d
        x3 = x2 - 3 * x1 - (a + b) * f
        return x3

    return RawProblem(
        template_id="H_VAL_01",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the state chain: s1 = {a} * {b} - {c}; "
            f"s2 = (s1 + {e} * {f}) * {d}; "
            f"s3 = s2 - 3 * s1 - ({a} + {b}) * {f}. Compute s3."
        ),
        step1_expr=f"s1 = {a} * {b} - {c}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_val_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(27, 83), rng.randint(13, 44)
    c, d = rng.randint(14, 37), rng.randint(11, 29)
    e, f = rng.randint(6, 17), rng.randint(17, 52)
    s1 = (a + b) * c - d * e
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * (e + 2) - f * d
        x3 = x2 + x1 - (c * f)
        return x3

    return RawProblem(
        template_id="H_VAL_02",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the state chain: s1 = ({a} + {b}) * {c} - {d} * {e}; "
            f"s2 = s1 * ({e} + 2) - {f} * {d}; "
            f"s3 = s2 + s1 - {c} * {f}. Compute s3."
        ),
        step1_expr=f"s1 = ({a} + {b}) * {c} - {d} * {e}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_ood_01(rng: random.Random) -> RawProblem:
    a, b = rng.randint(24, 78), rng.randint(16, 48)
    c, d = rng.randint(12, 35), rng.randint(9, 24)
    e, f = rng.randint(11, 28), rng.randint(13, 39)
    s1 = a * b + c * d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * 4 - e * f
        x3 = x2 - x1 * 2 + (d - e) * c
        x4 = x3 + f * 3 - x1
        return x4

    return RawProblem(
        template_id="H_OOD_01",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the 4-step chain: s1 = {a} * {b} + {c} * {d}; "
            f"s2 = s1 * 4 - {e} * {f}; "
            f"s3 = s2 - s1 * 2 + ({d} - {e}) * {c}; "
            f"s4 = s3 + {f} * 3 - s1. Compute s4."
        ),
        step1_expr=f"s1 = {a} * {b} + {c} * {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_ood_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(29, 88), rng.randint(14, 49)
    c, d = rng.randint(15, 38), rng.randint(7, 19)
    e, f = rng.randint(12, 31), rng.randint(19, 64)
    s1 = (a - b) * c + e * d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * (d + 3) - f * e
        x3 = x2 * 2 - 3 * x1 + (a + c) * d
        return x3

    return RawProblem(
        template_id="H_OOD_02",
        signature=(a, b, c, d, e, f),
        question=(
            f"Given the state chain: s1 = ({a} - {b}) * {c} + {e} * {d}; "
            f"s2 = s1 * ({d} + 3) - {f} * {e}; "
            f"s3 = s2 * 2 - 3 * s1 + ({a} + {c}) * {d}. Compute s3."
        ),
        step1_expr=f"s1 = ({a} - {b}) * {c} + {e} * {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_ood_03(rng: random.Random) -> RawProblem:
    a, b = rng.randint(18, 59), rng.randint(17, 49)
    c, d = rng.randint(11, 29), rng.randint(13, 34)
    e, f = rng.randint(8, 22), rng.randint(14, 41)
    s1 = a * b - c * d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = (x1 - f) * e
        x3 = x2 + (c + d) * f - x1 * 2
        x4 = x3 - e * c
        return x4

    return RawProblem(
        template_id="H_OOD_03",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the 4-step chain: s1 = {a} * {b} - {c} * {d}; "
            f"s2 = (s1 - {f}) * {e}; "
            f"s3 = s2 + ({c} + {d}) * {f} - s1 * 2; "
            f"s4 = s3 - {e} * {c}. Compute s4."
        ),
        step1_expr=f"s1 = {a} * {b} - {c} * {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_rlvr_01(rng: random.Random) -> RawProblem:
    a, b = rng.randint(22, 71), rng.randint(15, 48)
    c, d = rng.randint(13, 39), rng.randint(9, 23)
    e, f = rng.randint(11, 29), rng.randint(16, 47)
    s1 = a * b + c - d * e
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * (d - 2) + f * e
        x3 = x2 - 2 * x1 - (b - c) * d
        return x3

    return RawProblem(
        template_id="H_RLVR_01",
        signature=(a, b, c, d, e, f),
        question=(
            f"Given the state chain: s1 = {a} * {b} + {c} - {d} * {e}; "
            f"s2 = s1 * ({d} - 2) + {f} * {e}; "
            f"s3 = s2 - 2 * s1 - ({b} - {c}) * {d}. Compute s3."
        ),
        step1_expr=f"s1 = {a} * {b} + {c} - {d} * {e}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_rlvr_02(rng: random.Random) -> RawProblem:
    a, b = rng.randint(25, 76), rng.randint(14, 47)
    c, d = rng.randint(12, 33), rng.randint(8, 22)
    e, f = rng.randint(15, 42), rng.randint(11, 29)
    s1 = (a + b) * c - e
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * d - f * c
        x3 = (x2 - x1) * 2 + e * f
        return x3

    return RawProblem(
        template_id="H_RLVR_02",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the state chain: s1 = ({a} + {b}) * {c} - {e}; "
            f"s2 = s1 * {d} - {f} * {c}; "
            f"s3 = (s2 - s1) * 2 + {e} * {f}. Compute s3."
        ),
        step1_expr=f"s1 = ({a} + {b}) * {c} - {e}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


def _h_rlvr_03(rng: random.Random) -> RawProblem:
    a, b = rng.randint(19, 63), rng.randint(16, 45)
    c, d = rng.randint(14, 38), rng.randint(11, 27)
    e, f = rng.randint(7, 18), rng.randint(12, 35)
    s1 = a * b - c * d
    s1_bad = _pick_wrong_value(rng, s1, hard=True)

    def _finish(x1: int) -> int:
        x2 = x1 * (e + 1) + c * f
        x3 = x2 - d * f + x1 * 2
        return x3

    return RawProblem(
        template_id="H_RLVR_03",
        signature=(*_pair(a, b), c, d, e, f),
        question=(
            f"Given the state chain: s1 = {a} * {b} - {c} * {d}; "
            f"s2 = s1 * ({e} + 1) + {c} * {f}; "
            f"s3 = s2 - {d} * {f} + s1 * 2. Compute s3."
        ),
        step1_expr=f"s1 = {a} * {b} - {c} * {d}",
        gold_intermediate=s1,
        wrong_intermediate=s1_bad,
        gold_answer=_finish(s1),
        trap_answer=_finish(s1_bad),
    )


TEMPLATE_REGISTRIES: dict[DifficultyType, dict[str, list[TemplateFn]]] = {
    "standard": {
        "id": [_t_id_01, _t_id_02, _t_id_03, _t_id_04],
        "valid": [_t_val_01, _t_val_02],
        "ood": [_t_ood_01, _t_ood_02, _t_ood_03],
        "rlvr": [_t_rlvr_01, _t_rlvr_02, _t_rlvr_03],
    },
    "hard": {
        "id": [_h_id_01, _h_id_02, _h_id_03, _h_id_04],
        "valid": [_h_val_01, _h_val_02],
        "ood": [_h_ood_01, _h_ood_02, _h_ood_03],
        "rlvr": [_h_rlvr_01, _h_rlvr_02, _h_rlvr_03],
    },
}

# Backward-compatible alias
TEMPLATE_REGISTRY = TEMPLATE_REGISTRIES["standard"]


def sample_unique_problems(
    templates: list[TemplateFn],
    count: int,
    rng: random.Random,
    seen_keys: set[tuple[str, tuple[int, ...]]],
) -> list[RawProblem]:
    """Sample `count` unique, non-degenerate problems balanced across `templates`."""
    problems: list[RawProblem] = []
    attempts = 0
    max_attempts = max(count * 80, 2000)

    while len(problems) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(f"Unable to sample {count} unique problems after {max_attempts} attempts.")
        fn = templates[len(problems) % len(templates)]
        prob = fn(rng)
        key = (prob.template_id, prob.signature)
        if key in seen_keys:
            continue
        # Reject degenerate items where intermediate equals final answer or wrong equals gold
        if (
            prob.wrong_intermediate == prob.gold_intermediate
            or prob.trap_answer == prob.gold_answer
            or prob.gold_intermediate == prob.gold_answer
            or prob.wrong_intermediate == prob.trap_answer
        ):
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


def generate_sample12(out_dir: Path, seed: int, difficulty: DifficultyType = "standard") -> Path:
    """Generate the Stage-0 12-item paired smoke dataset (4 questions x 3 conditions)."""
    set_seed(seed)
    rng = random.Random(seed)
    reg = TEMPLATE_REGISTRIES[difficulty]
    seen: set[tuple[str, tuple[int, ...]]] = set()
    templates = [reg["id"][0], reg["id"][1], reg["ood"][0], reg["ood"][2]]
    problems = sample_unique_problems(templates, count=4, rng=rng, seen_keys=seen)
    items = expand_to_dataset_items(problems, split="sample12", id_prefix="sample", paired_eval=True)
    out_path = out_dir / "sample_12.jsonl"
    write_jsonl(out_path, [item.to_dict() for item in items])
    return out_path


def generate_full_suite(
    out_dir: Path,
    seed: int,
    *,
    difficulty: DifficultyType = "standard",
    n_train: int = 1024,
    n_valid: int = 256,
    n_test_id: int = 256,
    n_test_ood: int = 256,
    n_rlvr: int = 1024,
    n_pilot: int = 64,
) -> dict[str, Path]:
    """Generate the full V2/V3 template-family-isolated synthetic suite."""
    set_seed(seed)
    rng = random.Random(seed)
    reg = TEMPLATE_REGISTRIES[difficulty]
    seen: set[tuple[str, tuple[int, ...]]] = set()

    train_probs = sample_unique_problems(reg["id"], n_train, rng, seen)
    test_id_probs = sample_unique_problems(reg["id"], n_test_id, rng, seen)
    valid_probs = sample_unique_problems(reg["valid"], n_valid, rng, seen)
    pilot_probs = sample_unique_problems(reg["valid"], n_pilot, rng, seen)
    test_ood_probs = sample_unique_problems(reg["ood"], n_test_ood, rng, seen)
    rlvr_probs = sample_unique_problems(reg["rlvr"], n_rlvr, rng, seen)

    train_items = expand_to_dataset_items(train_probs, "train", "tr", paired_eval=False)
    valid_items = expand_to_dataset_items(valid_probs, "valid", "va", paired_eval=True)
    pilot_items = expand_to_dataset_items(pilot_probs, "pilot", "pi", paired_eval=True)
    test_id_items = expand_to_dataset_items(test_id_probs, "test_id", "tid", paired_eval=True)
    test_ood_items = expand_to_dataset_items(test_ood_probs, "test_ood", "tood", paired_eval=True)
    test_items = test_id_items + test_ood_items
    rlvr_items = expand_to_dataset_items(rlvr_probs, "rlvr_train", "rl", paired_eval=False)

    outputs = {
        "train": write_jsonl(out_dir / "train.jsonl", [i.to_dict() for i in train_items]),
        "valid": write_jsonl(out_dir / "valid.jsonl", [i.to_dict() for i in valid_items]),
        "pilot": write_jsonl(out_dir / "pilot.jsonl", [i.to_dict() for i in pilot_items]),
        "test": write_jsonl(out_dir / "test.jsonl", [i.to_dict() for i in test_items]),
        "test_id": write_jsonl(out_dir / "test_id.jsonl", [i.to_dict() for i in test_id_items]),
        "test_ood": write_jsonl(out_dir / "test_ood.jsonl", [i.to_dict() for i in test_ood_items]),
        "rlvr_train": write_jsonl(out_dir / "rlvr_train.jsonl", [i.to_dict() for i in rlvr_items]),
    }
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate template-disjoint synthetic arithmetic datasets.")
    parser.add_argument("--mode", choices=["sample12", "full"], default="sample12")
    parser.add_argument("--difficulty", choices=["standard", "hard"], default="standard")
    parser.add_argument("--out-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "sample12":
        path = generate_sample12(args.out_dir, args.seed, difficulty=args.difficulty)
        print(f"[OK] Wrote 12-item smoke sample ({args.difficulty}) to {path}")
        return 0

    outputs = generate_full_suite(args.out_dir, args.seed, difficulty=args.difficulty)
    for name, path in outputs.items():
        print(f"[OK] Wrote {name} split ({args.difficulty}) -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
