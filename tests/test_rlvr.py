"""Unit tests for Stage-2 critic-free RLVR (Dr. GRPO / REINFORCE++) and plasticity buckets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.generate_synth import generate_sample12
from src.rlvr.run_rlvr import (
    RLVRAlgo,
    compute_advantages,
    compute_plasticity_buckets,
    run_mock_rlvr,
)
from src.train.run_distill import run_mock_distill


def test_dr_grpo_and_reinforce_pp_advantages() -> None:
    rewards = np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])

    adv_dr = compute_advantages(rewards, algorithm="dr_grpo")
    # Group 0 mean = 0.5 => [0.5, -0.5, -0.5, 0.5]; Group 1 all equal => all 0.0
    assert np.allclose(adv_dr[0], [0.5, -0.5, -0.5, 0.5])
    assert np.allclose(adv_dr[1], [0.0, 0.0, 0.0, 0.0])

    adv_rpp = compute_advantages(rewards, algorithm="reinforce_pp")
    assert np.isclose(adv_rpp.mean(), 0.0, atol=1e-6)
    assert np.isclose(adv_rpp.std(), 1.0, atol=1e-6)


def test_plasticity_buckets_separate_flip_and_forgetting() -> None:
    pre = [False, False, False, False, True, True, True, True]
    post = [True, True, True, False, True, True, True, False]
    metrics = compute_plasticity_buckets(pre, post)
    assert metrics["pre_acc"] == 0.5
    assert metrics["post_acc"] == 0.75
    assert metrics["net_gain_pp"] == 25.0
    assert metrics["flip_to_right_rate"] == 0.75  # 3 / 4 wrong flipped right
    assert metrics["forgetting_rate"] == 0.25  # 1 / 4 right forgotten


@pytest.mark.parametrize("algo", ["dr_grpo", "reinforce_pp"])
def test_mock_rlvr_end_to_end_with_stage1_handoff(tmp_path: Path, algo: RLVRAlgo) -> None:
    sample_path = generate_sample12(tmp_path / "data", seed=42)
    s1 = run_mock_distill(
        group="B_div",
        loss_type="forward_kl",
        train_dataset=sample_path,
        eval_dataset=sample_path,
        out_dir=tmp_path / "s1",
        seed=42,
        target_sup_tokens=128,
    )

    s2 = run_mock_rlvr(
        algorithm=algo,
        init_group="B_div",
        rlvr_dataset=sample_path,
        eval_dataset=sample_path,
        out_dir=tmp_path / f"s2_{algo}",
        pre_predictions=Path(s1["predictions_path"]),
        seed=42,
        total_rollout_budget=64,
    )

    assert s2["total_rollouts"] == 64
    assert Path(s2["predictions_path"]).is_file()
    assert Path(s2["cost_path"]).is_file()
    assert Path(s2["run_yaml_path"]).is_file()
    assert s2["plasticity"] is not None
    assert "bad_prefix" in s2["plasticity"]
