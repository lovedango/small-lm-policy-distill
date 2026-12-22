"""Unit tests for Stage-1 offline trajectory generator and unified distillation trainer."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.io_utils import read_jsonl
from src.data.generate_synth import generate_sample12
from src.eval.score import score_files
from src.train.generate_trajectories import generate_mock_trajectories
from src.train.run_distill import TrainGroup, run_mock_distill


def test_offline_trajectory_generator_b_vs_bdiv_diversity(tmp_path: Path) -> None:
    sample_path = generate_sample12(tmp_path / "data", seed=42)

    meta_b = generate_mock_trajectories(sample_path, tmp_path / "traj_B.jsonl", group="B", num_samples=1, seed=42)
    meta_bdiv = generate_mock_trajectories(sample_path, tmp_path / "traj_Bdiv.jsonl", group="B_div", num_samples=4, seed=42)

    assert meta_b["num_trajectories"] == 4  # 4 q_only questions x 1
    assert meta_bdiv["num_trajectories"] == 16  # 4 q_only questions x 4
    assert (tmp_path / "traj_Bdiv.meta.json").is_file()
    assert len(meta_bdiv["trajectory_file_sha256"]) == 64


@pytest.mark.parametrize("group", ["SFT", "A", "B", "B_div", "C"])
def test_unified_distill_all_five_routes_under_equal_token_budget(tmp_path: Path, group: TrainGroup) -> None:
    sample_path = generate_sample12(tmp_path / "data", seed=42)
    out_dir = tmp_path / f"run_{group}"

    res = run_mock_distill(
        group=group,
        loss_type="forward_kl",
        train_dataset=sample_path,
        eval_dataset=sample_path,
        out_dir=out_dir,
        seed=42,
        target_sup_tokens=256,
        refresh_interval_steps=2,
    )

    assert res["sup_tokens"] == 256
    assert res["loss_last"] < res["loss_first"]
    assert Path(res["run_yaml_path"]).is_file()
    assert Path(res["cost_path"]).is_file()

    if group == "C":
        audit_rows = read_jsonl(out_dir / "trajectory_audit.jsonl")
        assert len(audit_rows) >= 2
        assert audit_rows[1]["opt_step"] > audit_rows[0]["opt_step"]

    records, summary = score_files(sample_path, Path(res["predictions_path"]))
    assert len(records) == 12
    assert summary["bad_prefix"]["strict_recovery_rate"] == 1.0
