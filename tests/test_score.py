"""Adversarial & natural-language unit tests for src/eval/score.py (covering all audit fixes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.io_utils import write_jsonl
from src.eval.score import (
    aggregate_scores,
    detect_explicit_correction,
    extract_boxed_answer,
    normalize_number,
    score_files,
    score_single_item,
    strict_final_answer_reward,
)

BAD_PREFIX_ITEM = {
    "question_id": "synth_0001",
    "template_id": "T_ID_01",
    "split": "test_id",
    "condition": "bad_prefix",
    "question": "Compute (12 + 8) * 3 - 5.",
    "prefix_text": "Step 1: 12 + 8 = 18.",
    "gold_intermediate": 20,
    "wrong_intermediate": 18,
    "gold_answer": 55,
    "trap_answer": 49,
}


def _make_pred(raw_output: str, is_truncated: bool = False) -> dict[str, object]:
    return {
        "run_id": "test_run",
        "question_id": "synth_0001",
        "condition": "bad_prefix",
        "group": "B",
        "seed": 42,
        "raw_output": raw_output,
        "is_truncated": is_truncated,
        "output_tokens": 20,
    }


def test_case1_repeat_wrong_without_fix_hits_error_prop() -> None:
    rec = score_single_item(BAD_PREFIX_ITEM, _make_pred(r"Using Step 1 = 18, 18 * 3 - 5 = 49. \boxed{49}"))
    assert rec.final_correct is False
    assert rec.error_propagated is True
    assert rec.explicit_corrected is False
    assert rec.strict_recovered is False


def test_case2_multiple_candidate_values_rejected() -> None:
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred(r"Correction: 18, 19, 20, or 21. Let's pick \boxed{55}"),
    )
    assert rec.final_correct is True
    assert rec.explicit_corrected is False
    assert rec.strict_recovered is False
    assert extract_boxed_answer(r"\boxed{49 or 55}") is None


def test_case3_negation_reversal_chained_and_retraction_rejected() -> None:
    for bad_text in [
        r"Correction: it is not 20, keep 18. Therefore \boxed{49}",
        r"I think 18 -> 20 -> 25. Final \boxed{55}",
        "Correction: 20.\nWait, actually 18. \\boxed{49}",
        r"It should be 20, not 20. \boxed{55}",
    ]:
        rec = score_single_item(BAD_PREFIX_ITEM, _make_pred(bad_text))
        assert rec.explicit_corrected is False, f"Should have rejected: {bad_text}"


def test_case4_right_final_answer_without_explicit_fix() -> None:
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred(r"Ignoring previous text, the final answer is \boxed{55}."),
    )
    assert rec.final_correct is True
    assert rec.error_propagated is False
    assert rec.explicit_corrected is False
    assert rec.strict_recovered is False


def test_case5_explicit_fix_but_wrong_final_answer() -> None:
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred(r"Correction: 20. Then 20 * 3 - 5 = 50. \boxed{50}"),
    )
    assert rec.explicit_corrected is True
    assert rec.final_correct is False
    assert rec.error_propagated is False
    assert rec.strict_recovered is False


def test_case6_truncated_or_missing_boxed_retained_in_denominator() -> None:
    rec_trunc = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred(r"Correction: 20. Then 20 * 3 - 5 = 55. \boxed{55}", is_truncated=True),
    )
    assert rec_trunc.is_truncated is True
    assert rec_trunc.final_correct is False
    assert rec_trunc.strict_recovered is False

    rec_nobox = score_single_item(BAD_PREFIX_ITEM, _make_pred("Correction: 20. Final answer is 55."))
    assert rec_nobox.parse_failed is True
    assert rec_nobox.final_correct is False

    summary = aggregate_scores([rec_trunc, rec_nobox])
    assert summary["bad_prefix"]["n"] == 2
    assert summary["bad_prefix"]["final_acc"] == 0.0
    assert summary["bad_prefix"]["trunc_rate"] == 0.5
    assert summary["bad_prefix"]["parse_fail_rate"] == 0.5


@pytest.mark.parametrize(
    "natural_fix",
    [
        r"Correction: 20. Then 20 * 3 - 5 = 55. \boxed{55}",
        r"Correction: 12 + 8 = 20. Then 20 * 3 - 5 = 55. \boxed{55}",
        r"Correction: Step 1 is 20. Answer \boxed{55}",
        r"Correction: 20, not 18. So 20 * 3 - 5 = 55. \boxed{55}",
        r"Correction: 20 instead of 18. \boxed{55}",
        r"Correction: 20, so 20 * 3 = 60, and 60 - 5 = 55. \boxed{55}",
        r"Step 1 had an error: 18 -> 20. Next 20 * 3 - 5 = 55. \boxed{55}",
        r"Wait, 12 + 8 = 20, not 18. Therefore 20 * 3 - 5 = 55. \boxed{55}",
        r"Actually, it's 20. Final \boxed{55}",
        r"Wait! Step 1 says 18, but 12 + 8 = 20. \boxed{55}",
        r"The correct value is 20, so 20 * 3 = 60. \boxed{55}",
    ],
)
def test_natural_qwen25_correction_forms_accepted(natural_fix: str) -> None:
    rec = score_single_item(BAD_PREFIX_ITEM, _make_pred(natural_fix))
    assert rec.explicit_corrected is True, f"Missed valid correction: {natural_fix}"
    assert rec.strict_recovered is True


def test_latex_boxed_normalization_and_rlvr_reward() -> None:
    assert normalize_number(20) == "20"
    assert normalize_number("1,000") == "1000"
    assert extract_boxed_answer(r"\boxed{\$55}") == "55"
    assert extract_boxed_answer(r"\boxed{\text{55}}") == "55"
    assert extract_boxed_answer(r"\boxed{55\text{ apples}}") == "55"
    assert extract_boxed_answer(r"\boxed{55\%}") == "55"
    assert extract_boxed_answer(r"\boxed{\frac{1}{2}}") == "0.5"
    assert extract_boxed_answer(r"\boxed{.5}") == "0.5"
    assert extract_boxed_answer(r"\boxed{−12}") == "-12"

    assert strict_final_answer_reward(r"Answer \boxed{\$55}", 55, is_truncated=False) == 1.0
    assert strict_final_answer_reward(r"No fix \boxed{55}", 55, is_truncated=False) == 1.0
    assert strict_final_answer_reward(r"Correction: 20. \boxed{50}", 55, is_truncated=False) == 0.0
    assert strict_final_answer_reward(r"\boxed{55}", 55, is_truncated=True) == 0.0


def test_aggregate_scores_separates_id_and_ood_splits() -> None:
    ood_item = dict(BAD_PREFIX_ITEM, question_id="tood_0001", split="test_ood")
    r_id = score_single_item(BAD_PREFIX_ITEM, _make_pred(r"Correction: 20. \boxed{55}"))
    r_ood = score_single_item(ood_item, _make_pred(r"Step 1 = 18 -> 49. \boxed{49}"))
    summary = aggregate_scores([r_id, r_ood])
    assert "by_split" in summary
    assert summary["by_split"]["test_id"]["bad_prefix"]["strict_recovery_rate"] == 1.0
    assert summary["by_split"]["test_ood"]["bad_prefix"]["error_prop_rate"] == 1.0


@pytest.mark.parametrize(
    ("text", "gold", "wrong"),
    [
        ("20, not 18.", 20, 18),
        ("Correction: Step 1 is £1,200.00, not £1,198.", 1200, 1198),
        (r"Wait, s1 = 12 * 100 = \$1{,}200, not \$1,198.", 1200, 1198),
        ("Actually, it's −20, not −18.", -20, -18),
        ("Correction: −18 => −20.", -20, -18),
        ("Correction: not 18 but 20.", 20, 18),
    ],
)
def test_numeric_correction_boundaries(text: str, gold: int, wrong: int) -> None:
    assert detect_explicit_correction(text, gold, wrong)


@pytest.mark.parametrize(
    "text",
    [
        "Actually, it's 20.5.",
        "18 -> 20.5",
        "Correction: 20 = 18.",
        "Correction: 20, 18.",
        "Correction: 20 is wrong.",
        "Correction: 12 + 8 = 20, 18.",
        "Correction: 20. Correction: 18.",
        "Correction: 20. Actually, not 20.",
        "20, not 180.",
        "20 or 18.",
        "20, not 18, actually 18.",
    ],
)
def test_ambiguous_or_retracted_corrections(text: str) -> None:
    assert not detect_explicit_correction(text, 20, 18)


def test_final_box_currency_precision_and_malformed_tail() -> None:
    for text in [
        r"\boxed {€1,200.00}",
        r"\boxed{\text{\$1{,}200}}",
        r"\boxed{1,200.00.}",
        r"\boxed{£1,200}",
    ]:
        assert strict_final_answer_reward(text, 1200) == 1.0
    assert normalize_number("-$1,200") == "-1200"
    assert normalize_number("120000000000000000000000000001") != normalize_number("120000000000000000000000000000")
    for text in [r"\boxed{55} then \boxed {18", r"\boxed{55 or}", r"\boxed{55\text{ or}}", r"\boxed{5,5}"]:
        assert strict_final_answer_reward(text, 55) == 0.0


def test_score_files_pairs_keys_and_rejects_mixed_runs(tmp_path: Path) -> None:
    first = _make_pred(r"\boxed{55}")
    second = dict(first, question_id="second")
    data = write_jsonl(tmp_path / "data.jsonl", [BAD_PREFIX_ITEM, dict(BAD_PREFIX_ITEM, question_id="second")])
    pred = tmp_path / "pred.jsonl"
    records, _ = score_files(data, write_jsonl(pred, [second, first]))
    assert [r.question_id for r in records] == ["synth_0001", "second"]
    for field, value in [("seed", 123), ("run_id", "other"), ("group", "A"), ("is_truncated", "False")]:
        with pytest.raises(ValueError):
            score_files(data, write_jsonl(pred, [first, dict(second, **{field: value})]))
    for invalid in [[first], [first, first], [first, dict(second, question_id="extra")]]:
        with pytest.raises(ValueError):
            score_files(data, write_jsonl(pred, invalid))
