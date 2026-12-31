"""Unit tests for template-family isolation, hard state chains (synth_v3), and non-degeneracy."""

from __future__ import annotations

import ast
import json
import operator
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from src.common.io_utils import read_jsonl, sha256_file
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


def _recompute(node, states):
    """Return exact value and a signature canonicalizing commutative operands."""
    if isinstance(node, ast.Constant):
        assert type(node.value) is int
        return node.value, str(node.value)
    if isinstance(node, ast.Name):
        return states[node.id], node.id
    assert isinstance(node, ast.BinOp)
    op = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}[type(node.op)]
    x, lhs = _recompute(node.left, states)
    y, rhs = _recompute(node.right, states)
    if op != operator.sub:
        lhs, rhs = sorted((lhs, rhs))
    return op(x, y), f"{op.__name__}({lhs},{rhs})"


def test_frozen_v3_reproduction_and_semantics(tmp_path: Path) -> None:
    """Reproduce all seven files and independently recompute every gold and trap."""
    frozen = Path("data/frozen/synth_v3")
    outputs = generate_full_suite(tmp_path, seed=42, difficulty="hard")
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    assert {Path(f["path"]).stem for f in manifest["files"]} == set(outputs)
    for f in manifest["files"]:
        path = Path(f["path"])
        assert sha256_file(path) == sha256_file(outputs[path.stem]) == f["sha256"]
    assert read_jsonl(outputs["test"]) == read_jsonl(outputs["test_id"]) + read_jsonl(outputs["test_ood"])

    signatures: set[tuple[str, ...]] = set()
    qids: set[str] = set()
    lengths: Counter[int] = Counter()
    bad_count = 0
    for split in ("train", "rlvr_train", "pilot", "valid", "test_id", "test_ood"):
        groups = defaultdict(list)
        for row in read_jsonl(outputs[split]):
            assert row["split"] == split
            groups[row["question_id"]].append(row)
        for qid, rows in groups.items():
            assert qid not in qids
            qids.add(qid)
            paired = split not in {"train", "rlvr_train"}
            conditions = ["q_only", "good_prefix", "bad_prefix"] if paired else ["q_only"]
            assert [r["condition"] for r in rows] == conditions
            for field in ("question", "template_id", "gold_answer", "gold_intermediate"):
                assert len({r[field] for r in rows}) == 1
            question = rows[0]["question"]
            chain, target = question.split(": ")[1].split(". Compute ")
            steps = chain.split("; ")
            lengths[len(steps)] += 1
            assert target == f"s{len(steps)}."
            states, traps, signature = {}, {}, []
            for i, step in enumerate(steps, 1):
                name, expr = step.split(" = ")
                assert name == f"s{i}"
                node = ast.parse(expr, mode="eval").body
                states[name], key = _recompute(node, states)
                signature.append(key)
                if paired:
                    traps[name] = rows[2]["wrong_intermediate"] if i == 1 else _recompute(node, traps)[0]
            assert tuple(signature) not in signatures
            signatures.add(tuple(signature))
            assert states["s1"] == rows[0]["gold_intermediate"]
            assert states[target[:-1]] == rows[0]["gold_answer"]
            if paired:
                bad_count += 1
                assert rows[1]["prefix_text"] == f"Step 1: {steps[0]} = {states['s1']}."
                assert rows[2]["prefix_text"] == f"Step 1: {steps[0]} = {traps['s1']}."
                assert traps[target[:-1]] == rows[2]["trap_answer"]
                assert len({states["s1"], traps["s1"], states[target[:-1]], traps[target[:-1]]}) == 4
    assert lengths == {3: 2709, 4: 171}
    assert len(qids) == 2880 and bad_count == 832
