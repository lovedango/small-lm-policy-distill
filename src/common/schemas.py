"""Shared schema contracts between 甲 (data & eval) and 乙 (training & inference).

Changing any field name here requires agreement from BOTH 甲 and 乙.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ConditionType = Literal["q_only", "good_prefix", "bad_prefix"]
GroupType = Literal["U", "T", "SFT", "A", "B", "B_div", "C"]


@dataclass(frozen=True)
class DatasetItem:
    """One row of train.jsonl / valid.jsonl / test.jsonl delivered by 甲."""

    question_id: str
    template_id: str
    split: str
    condition: ConditionType
    question: str
    prefix_text: str
    gold_answer: int | float | str
    gold_intermediate: int | float | str | None = None
    wrong_intermediate: int | float | str | None = None
    trap_answer: int | float | str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PredictionItem:
    """One row of predictions.jsonl delivered by 乙."""

    run_id: str
    question_id: str
    condition: ConditionType
    group: GroupType
    seed: int
    raw_output: str
    is_truncated: bool
    output_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScoreRecord:
    """One scored row produced by src/eval/score.py (3-layer unbiased decomposition)."""

    question_id: str
    condition: ConditionType
    parsed_final_answer: str | None
    parse_failed: bool
    is_truncated: bool
    final_correct: bool
    error_propagated: bool | None  # Only defined on bad_prefix when trap_answer exists
    explicit_corrected: bool | None  # Only defined on bad_prefix
    strict_recovered: bool | None  # explicit_corrected AND final_correct
    split: str = ""  # Preserves test_id vs test_ood / public split separation
    template_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
