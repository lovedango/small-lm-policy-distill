"""Unit tests for public benchmark loaders, comma-number GSM8K parsing, and positive perturbation."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.data.load_public import (
    _load_hf_dataset,
    _mock_raw_rows,
    build_gsm8k_items,
    build_svamp_items,
    extract_first_step_equation,
    extract_gsm8k_gold_answer,
    main,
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


def test_gsm8k_complete_numeric_fields_and_first_step_only() -> None:
    assert extract_gsm8k_gold_answer(r"#### \$1,200.50") == "1200.5"
    for answer in ["1,20", "12,34,567", "20 or 18", "1.2.3", "1/3", "1200e2"]:
        assert extract_gsm8k_gold_answer("#### " + answer) is None
    assert extract_first_step_equation("First 1,000 + 200 = 1,200.") == ("1,000 + 200", 1200)
    assert extract_first_step_equation("<< 1,000 + 200 = 1,200 >>") == ("1,000 + 200", 1200)
    assert extract_first_step_equation("<<0.1*10=1>>") == ("0.1*10", 1)
    for first in ["1,0*2=20", "1+1=3", "3/2=1.5", "1/0=1", "20=20", "2**4=16", "12*100=1,20"]:
        assert extract_first_step_equation(f"<<{first}>> followed by <<40+2=42>>") is None
    with pytest.raises(ValueError, match="gsm8k_0001"):
        build_gsm8k_items([{"question": "Test", "answer": "#### 1,20"}])
    with pytest.raises(ValueError, match="svamp_0001"):
        build_svamp_items([{"Body": "No question", "Question": None, "Answer": 0}])


def test_mock_benchmark_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["load_public", "--mock", "--benchmark", "svamp", "--out-dir", str(tmp_path)])
    assert main() == 0
    assert sorted(p.name for p in tmp_path.glob("*.jsonl")) == ["svamp_test.jsonl"]


def test_public_revisions_and_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    def load_dataset(repository, *args, split, revision):
        return [dict(repo=repository, config=args, split=split, revision=revision)]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    assert _load_hf_dataset("gsm8k") == [
        dict(repo="openai/gsm8k", config=("main",), split="test",
             revision="740312add88f781978c0658806c59bc2815b9866")
    ]
    assert _load_hf_dataset("svamp") == [
        dict(repo="ChilleD/SVAMP", config=(), split="train+test",
             revision="5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef")
    ]
