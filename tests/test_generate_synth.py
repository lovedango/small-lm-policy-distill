"""Unit tests for template-family isolation, hard state chains (synth_v3), and non-degeneracy."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.io_utils import read_jsonl
from src.data.generate_synth import DifficultyType, generate_full_suite, generate_sample12


@pytest.mark.parametrize("difficulty", ["standard", "hard"])
def test_sample12_structure_and_determinism(tmp_path: Path, difficulty: DifficultyType) -> None:
    p1 = generate_sample12(tmp_path / "run1", seed=42, difficulty=difficulty)
    p2 = generate_sample12(tmp_path / "run2", seed=42, difficulty=difficulty)

    rows1 = read_jsonl(p1)
    rows2 = read_jsonl(p2)
    assert rows1 == rows2
    assert len(rows1) == 12

    by_qid: dict[str, set[str]] = {}
    for row in rows1:
        by_qid.setdefault(row["question_id"], set()).add(row["condition"])
        if row["condition"] == "bad_prefix":
            assert row["wrong_intermediate"] != row["gold_intermediate"]
            assert row["trap_answer"] != row["gold_answer"]
            assert row["gold_intermediate"] != row["gold_answer"]
            assert row["wrong_intermediate"] != row["trap_answer"]
    assert len(by_qid) == 4
    assert all(conds == {"q_only", "good_prefix", "bad_prefix"} for conds in by_qid.values())


@pytest.mark.parametrize("difficulty", ["standard", "hard"])
def test_full_suite_template_and_question_isolation(tmp_path: Path, difficulty: DifficultyType) -> None:
    outputs = generate_full_suite(
        tmp_path / f"synth_{difficulty}",
        seed=42,
        difficulty=difficulty,
        n_train=32,
        n_valid=12,
        n_test_id=16,
        n_test_ood=16,
        n_rlvr=24,
        n_pilot=8,
    )

    train_rows = read_jsonl(outputs["train"])
    valid_rows = read_jsonl(outputs["valid"])
    test_rows = read_jsonl(outputs["test"])
    test_id_file = read_jsonl(outputs["test_id"])
    test_ood_file = read_jsonl(outputs["test_ood"])
    rlvr_rows = read_jsonl(outputs["rlvr_train"])

    assert len(test_rows) == len(test_id_file) + len(test_ood_file)

    train_tpls = {r["template_id"] for r in train_rows}
    valid_tpls = {r["template_id"] for r in valid_rows}
    test_id_tpls = {r["template_id"] for r in test_id_file}
    test_ood_tpls = {r["template_id"] for r in test_ood_file}
    rlvr_tpls = {r["template_id"] for r in rlvr_rows}

    assert train_tpls == test_id_tpls
    assert train_tpls.isdisjoint(valid_tpls)
    assert train_tpls.isdisjoint(test_ood_tpls)
    assert train_tpls.isdisjoint(rlvr_tpls)
    assert valid_tpls.isdisjoint(test_ood_tpls)
    assert valid_tpls.isdisjoint(rlvr_tpls)
    assert test_ood_tpls.isdisjoint(rlvr_tpls)

    train_questions = {r["question"] for r in train_rows}
    test_id_questions = {r["question"] for r in test_id_file}
    assert train_questions.isdisjoint(test_id_questions)
