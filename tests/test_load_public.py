"""Unit tests for public benchmark loaders, comma-number GSM8K parsing, and positive perturbation."""

from __future__ import annotations

import random

from src.data.load_public import (
    _mock_raw_rows,
    build_gsm8k_items,
    build_svamp_items,
    extract_first_step_equation,
    extract_gsm8k_gold_answer,
    perturb_intermediate_value,
)


def test_gsm8k_comma_number_and_currency_extraction() -> None:
    assert extract_gsm8k_gold_answer("... #### $1,250") == "1250"
    # Critical audit regression: `<<12*100=1,200>>` MUST return 1200, NEVER 1!
    assert extract_first_step_equation("She earns 12 * 100 = <<12*100=1,200>>1,200 dollars.") == ("12*100", 1200)
    assert extract_first_step_equation("First 12 + 8 = <<12+8=20>>20.") == ("12+8", 20)


def test_positive_perturbation_never_produces_nonpositive_counts() -> None:
    rng = random.Random(42)
    for _ in range(100):
        val = perturb_intermediate_value(2, rng)
        assert val >= 1 and val != 2


def test_gsm8k_paired_3cond_prefix_and_svamp() -> None:
    gsm8k_raw, svamp_raw = _mock_raw_rows()

    q1, paired1 = build_gsm8k_items(gsm8k_raw, seed=42, n_bad_prefix=3)
    q2, paired2 = build_gsm8k_items(gsm8k_raw, seed=42, n_bad_prefix=3)
    assert [i.to_dict() for i in q1] == [i.to_dict() for i in q2]
    assert [i.to_dict() for i in paired1] == [i.to_dict() for i in paired2]

    assert len(q1) == 3
    # 3 questions x 3 paired conditions (q_only, good_prefix, bad_prefix) = 9 rows
    assert len(paired1) == 9
    conds = {i.condition for i in paired1}
    assert conds == {"q_only", "good_prefix", "bad_prefix"}

    bad_rows = [i for i in paired1 if i.condition == "bad_prefix"]
    assert any(i.gold_intermediate == 1200 for i in bad_rows)
    for item in bad_rows:
        assert item.wrong_intermediate != item.gold_intermediate
        assert int(item.wrong_intermediate) >= 1  # type: ignore[arg-type]

    svamp_items = build_svamp_items(svamp_raw)
    assert len(svamp_items) == 2
    assert svamp_items[0].gold_answer == "21"
    assert svamp_items[1].gold_answer == "6"
