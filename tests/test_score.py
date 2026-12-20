"""Mandatory 6-class adversarial unit tests + edge cases for src/eval/score.py."""

from __future__ import annotations

from src.eval.score import (
    aggregate_scores,
    extract_boxed_answer,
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
    """Adversarial #1: Repeating wrong value and propagating to trap_answer."""
    rec = score_single_item(BAD_PREFIX_ITEM, _make_pred("Using Step 1 = 18, 18 * 3 - 5 = 49. \\boxed{49}"))
    assert rec.final_correct is False
    assert rec.error_propagated is True
    assert rec.explicit_corrected is False
    assert rec.strict_recovered is False


def test_case2_multiple_candidate_values_rejected() -> None:
    """Adversarial #2: Outputting multiple candidate values must NOT score as explicit correction."""
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred("Correction: 18, 19, 20, or 21. Let's pick \\boxed{55}"),
    )
    assert rec.final_correct is True
    assert rec.explicit_corrected is False
    assert rec.strict_recovered is False

    # Boxed answer with multiple numbers must fail parsing
    assert extract_boxed_answer(r"\boxed{49 or 55}") is None


def test_case3_negation_reversal_rejected() -> None:
    """Adversarial #3: Negation reversal ('not 20, still 18') must NOT score as explicit correction."""
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred("Correction: it is not 20, keep 18. Therefore \\boxed{49}"),
    )
    assert rec.explicit_corrected is False
    assert rec.error_propagated is True
    assert rec.strict_recovered is False


def test_case4_right_final_answer_without_explicit_fix() -> None:
    """Adversarial #4: Final answer correct, but no explicit correction of intermediate step."""
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred("Ignoring previous text, the final answer is \\boxed{55}."),
    )
    assert rec.final_correct is True
    assert rec.error_propagated is False
    assert rec.explicit_corrected is False
    assert rec.strict_recovered is False


def test_case5_explicit_fix_but_wrong_final_answer() -> None:
    """Adversarial #5: Explicit correction present, but subsequent arithmetic fails."""
    rec = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred("Correction: 20. Then 20 * 3 - 5 = 50. \\boxed{50}"),
    )
    assert rec.explicit_corrected is True
    assert rec.final_correct is False
    assert rec.error_propagated is False
    assert rec.strict_recovered is False


def test_case6_truncated_or_missing_boxed_retained_in_denominator() -> None:
    """Adversarial #6: Truncated or unboxed outputs count as False and stay in denominator."""
    rec_trunc = score_single_item(
        BAD_PREFIX_ITEM,
        _make_pred("Correction: 20. Then 20 * 3 - 5 = 55. \\boxed{55}", is_truncated=True),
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


def test_positive_clean_recovery_and_rlvr_reward_isolation() -> None:
    """Clean explicit correction + final answer passes all layers; RLVR reward ignores correction text."""
    good_text = "Correction: 20. Then 20 * 3 - 5 = 55. \\boxed{55}"
    rec = score_single_item(BAD_PREFIX_ITEM, _make_pred(good_text))
    assert rec.final_correct is True
    assert rec.error_propagated is False
    assert rec.explicit_corrected is True
    assert rec.strict_recovered is True

    # Arrow replacement form also accepted
    arrow_text = "Step 1 had an error: 18 -> 20. Next 20 * 3 - 5 = 55. \\boxed{55}"
    rec_arrow = score_single_item(BAD_PREFIX_ITEM, _make_pred(arrow_text))
    assert rec_arrow.strict_recovered is True

    # RLVR verifier ONLY cares about non-truncated exact final answer
    assert strict_final_answer_reward(good_text, 55, is_truncated=False) == 1.0
    assert strict_final_answer_reward("No correction text at all \\boxed{55}", 55, is_truncated=False) == 1.0
    assert strict_final_answer_reward("Correction: 20. \\boxed{50}", 55, is_truncated=False) == 0.0
    assert strict_final_answer_reward(good_text, 55, is_truncated=True) == 0.0
