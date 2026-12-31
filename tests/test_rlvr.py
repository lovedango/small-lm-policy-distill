"""Unit tests for Stage-2 critic-free RLVR (Dr. GRPO / REINFORCE++) and plasticity buckets."""

from __future__ import annotations

import weakref
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.data.generate_synth import generate_sample12
from src.eval.score import score_single_item
from src.rlvr import run_rlvr
from src.rlvr.run_rlvr import (
    RLVRAlgo,
    _load_rlvr_rows,
    _paired_input,
    _policy_backward,
    _sampled_kl,
    _validate_budget,
    compute_advantages,
    compute_paired_plasticity_report,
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


@pytest.mark.parametrize("size,budget", [(1, 8), (8, 0), (8, 7), (8, 15), (0, 1)])
def test_rollout_budget_never_rounds_up(size, budget):
    with pytest.raises(ValueError, match="whole groups"):
        _validate_budget(size, budget)


def test_rlvr_sampler_rejects_duplicate_ids_and_held_out_splits(tmp_path):
    path = tmp_path / "rlvr.jsonl"
    row = dict(question_id="1", condition="q_only", split="rlvr_train")
    write_jsonl(path, [row, row])
    with pytest.raises(ValueError, match="unique"):
        _load_rlvr_rows(path)
    write_jsonl(path, [dict(row, split="test_ood")])
    with pytest.raises(ValueError, match="Evaluation splits"):
        _load_rlvr_rows(path)


def test_plasticity_rejects_duplicates_and_split_drift():
    item = dict(question_id="q", condition="q_only", gold_answer=42, split="test_id")
    a = score_single_item(item, {})
    b = replace(a, question_id="r", split="test_ood", final_correct=True)
    with pytest.raises(ValueError, match="duplicate"):
        compute_paired_plasticity_report([a, a], [a])
    with pytest.raises(ValueError, match="split"):
        compute_paired_plasticity_report([a], [replace(a, split="test_ood")])
    with pytest.raises(ValueError, match="identical"):
        compute_paired_plasticity_report([a], [b])
    report = compute_paired_plasticity_report([b, a], [a, b])
    assert report["by_split"]["test_id"]["q_only"]["forgetting_rate"] is None
    assert report["by_split"]["test_ood"]["q_only"]["flip_to_right_rate"] is None
    assert report["q_only"]["flip_to_right_rate"] == 0.0


def test_stage1_endpoint_is_bound_to_predictions_seed_and_data(tmp_path):
    data = write_jsonl(tmp_path / "d.jsonl", [
        dict(question_id=i, condition="q_only", gold_answer=2) for i in ("a", "b")
    ])
    preds = write_jsonl(tmp_path / "p.jsonl", [
        dict(question_id=i, condition="q_only", run_id="pre", group="B", seed=123,
             raw_output="", is_truncated=False, output_tokens=0)
        for i in ("b", "a")
    ])
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    model_file = adapter / "adapter_model.safetensors"
    model_file.write_bytes(b"test")
    config_file = adapter / "adapter_config.json"
    config_file.write_text("{}", encoding="utf-8")
    source = dict(
        run_id="pre", stage="stage1_distill", group="B", seed=123,
        student_base_model_id="tiny", prefix_mode="user_draft", training={"max_new_tokens": 5},
        eval_dataset_sha256=sha256_file(data), base_config_sha256="base",
        artifacts=dict(
            predictions_sha256=sha256_file(preds),
            adapter_model_sha256=sha256_file(model_file),
            adapter_config_sha256=sha256_file(config_file),
        ),
    )
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(source), encoding="utf-8")
    kwargs = dict(student_id="tiny", adapter=adapter, prefix_mode="user_draft",
                  max_new_tokens=5, base_config_sha256="base")
    rows, provenance = _paired_input(preds, data, "B", 123, **kwargs)
    assert [r.question_id for r in rows] == ["a", "b"]
    assert provenance["seed"] == 123
    for group, seed in (("A", 123), ("B", 42)):
        with pytest.raises(ValueError, match="group or seed"):
            _paired_input(preds, data, group, seed, **kwargs)
    with pytest.raises(ValueError, match="mismatch"):
        _paired_input(preds, data, "B", 123, **dict(kwargs, base_config_sha256="edited"))
    model_file.write_bytes(b"different")
    with pytest.raises(ValueError, match="adapter_model"):
        _paired_input(preds, data, "B", 123, **kwargs)
    pred_rows = read_jsonl(preds)
    pred_rows[1]["raw_output"] = "modified"
    write_jsonl(preds, pred_rows)
    with pytest.raises(ValueError, match="mismatch with run.yaml"):
        _paired_input(preds, data, "B", 123, **kwargs)
    pred_rows[0]["run_id"] = "other"
    write_jsonl(preds, pred_rows)
    with pytest.raises(ValueError, match="run_id"):
        _paired_input(preds, data, "B", 123, **kwargs)


def test_kl_clamp_is_finite_in_mixed_precision():
    torch = pytest.importorskip("torch")
    ref = torch.tensor([-60000, -2, -3, -4], dtype=torch.float16)
    policy = torch.tensor([-2, -60000, -3, -3], dtype=torch.float16, requires_grad=True)
    kl = _sampled_kl(ref, policy, 10)
    assert kl.dtype == torch.float32
    assert torch.isfinite(kl).all() and (kl >= 0).all()
    assert kl[2] == 0
    kl.sum().backward()
    assert torch.isfinite(policy.grad).all()
    with pytest.raises(ValueError, match="clamp"):
        _sampled_kl(ref, policy, 1e4)


@pytest.mark.parametrize("algorithm", ["dr_grpo", "reinforce_pp"])
def test_response_chunk_gradients_and_graph_release(algorithm, monkeypatch):
    """Irregular masks, uneven micro-batches, hardware padding and an in-vocab pad."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(9)
    head = torch.nn.Linear(5, 13).requires_grad_(False)
    head.bias[1] = 1e5
    head.bias[9:] = 1e5
    hidden = torch.randn(3, 5, 5, requires_grad=True)
    targets = torch.tensor([[1, 2, 3, 4, 1], [1, 4, 8, 1, 1], [5, 2, 8, 7, 6]])
    mask = targets != 1
    ref_logp = -torch.rand(3, 5)
    advantages = torch.tensor([0.2, -0.5, 0.3])
    saved = []

    def pack(tensor):
        value = tensor.detach()
        if value.ndim == 2 and value.size(1) == 9 and value.size(0) != 5:
            assert value.size(0) <= 2
            saved.append(weakref.ref(value))
        return value

    project = run_rlvr._response_logp

    def assert_released(*args):
        assert all(ref() is None for ref in saved)
        return project(*args)

    monkeypatch.setattr(run_rlvr, "_response_logp", assert_released)
    total_kl = 0.0
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        for sl in (slice(0, 2), slice(2, 3)):
            total_kl += _policy_backward(
                hidden[sl], head, targets[sl], mask[sl], ref_logp[sl][mask[sl]], advantages[sl],
                algorithm=algorithm, total_seqs=3, max_new_tokens=5, kl_beta=0.04,
                kl_clamp=10, chunk_size=2, vocab=9, pad=1,
            )
    assert saved and all(ref() is None for ref in saved)

    dense = hidden.detach().clone().requires_grad_(True)
    logits = head(dense)[mask][:, :9]
    logits[:, 1] = -float("inf")
    logp = logits.log_softmax(-1).gather(1, targets[mask][:, None]).squeeze(-1)
    ratio = (ref_logp[mask] - logp).clamp(-10, 10)
    kl = ratio.exp() - ratio - 1
    assert total_kl == pytest.approx(kl.sum().item(), rel=1e-6)
    lengths = torch.full((3,), 5) if algorithm == "dr_grpo" else mask.sum(dim=1)
    idx = mask.nonzero()[:, 0]
    loss = ((0.04 * kl - advantages[idx] * logp) / lengths[idx]).sum() / 3
    loss.backward()
    torch.testing.assert_close(hidden.grad, dense.grad, rtol=1e-5, atol=1e-6)
