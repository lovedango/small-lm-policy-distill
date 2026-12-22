"""Unit tests for public benchmark loaders and deterministic GSM8K bad_prefix builder."""

from __future__ import annotations

from src.data.load_public import (
    _mock_raw_rows,
    build_gsm8k_items,
    build_svamp_items,
    extract_first_step_equation,
    extract_gsm8k_gold_answer,
)


def test_gsm8k_extraction_and_bad_prefix_determinism() -> None:
    gsm8k_raw, svamp_raw = _mock_raw_rows()

    assert extract_gsm8k_gold_answer("... #### 1,250") == "1250"
    assert extract_first_step_equation("First 12 + 8 = <<12+8=20>>20.") == ("12+8", 20)

    q1, bad1 = build_gsm8k_items(gsm8k_raw, seed=42, n_bad_prefix=2)
    q2, bad2 = build_gsm8k_items(gsm8k_raw, seed=42, n_bad_prefix=2)
    assert [i.to_dict() for i in q1] == [i.to_dict() for i in q2]
    assert [i.to_dict() for i in bad1] == [i.to_dict() for i in bad2]

    assert len(q1) == 3
    assert len(bad1) == 2
    for item in bad1:
        assert item.condition == "bad_prefix"
        assert item.wrong_intermediate != item.gold_intermediate
        assert item.trap_answer is None
        assert "Step 1:" in item.prefix_text

    svamp_items = build_svamp_items(svamp_raw)
    assert len(svamp_items) == 2
    assert svamp_items[0].gold_answer == "21"
    assert svamp_items[1].gold_answer == "6"
