"""Starter unit tests verifying shared schemas, UTF-8 JSONL I/O, and deterministic seeding."""

from __future__ import annotations

import random
from pathlib import Path

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.common.schemas import DatasetItem, PredictionItem
from src.common.seed import set_seed


def test_sample_schema_file_loads_cleanly() -> None:
    sample_path = Path("data/samples/sample_12_schema.jsonl")
    rows = read_jsonl(sample_path)
    assert len(rows) == 3

    items = [DatasetItem(**row) for row in rows]
    conditions = {item.condition for item in items}
    assert conditions == {"q_only", "good_prefix", "bad_prefix"}

    bad_item = next(item for item in items if item.condition == "bad_prefix")
    assert bad_item.gold_answer == 55
    assert bad_item.trap_answer == 49
    assert bad_item.gold_intermediate == 20
    assert bad_item.wrong_intermediate == 18


def test_jsonl_roundtrip_and_sha256(tmp_path: Path) -> None:
    pred = PredictionItem(
        run_id="s1_A_fkl_synth_s42_20261221",
        question_id="synth_0001",
        condition="bad_prefix",
        group="A",
        seed=42,
        raw_output="Correction: 20. Then 20 * 3 - 5 = 55. \\boxed{55}",
        is_truncated=False,
        output_tokens=18,
    )
    out = tmp_path / "predictions.jsonl"
    write_jsonl(out, [pred.to_dict()])

    loaded = read_jsonl(out)
    assert loaded == [pred.to_dict()]
    assert len(sha256_file(out)) == 64


def test_set_seed_is_deterministic() -> None:
    set_seed(42)
    first_draw = [random.randint(0, 10000) for _ in range(5)]
    set_seed(42)
    second_draw = [random.randint(0, 10000) for _ in range(5)]
    assert first_draw == second_draw
