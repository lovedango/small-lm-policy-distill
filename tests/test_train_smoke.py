"""Unit tests for Stage-0 training modules: vocab verifier, chunked losses, and mock E2E smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.generate_synth import generate_sample12
from src.eval.score import score_files
from src.train.losses import LossType, chunked_distillation_loss_numpy
from src.train.smoke_distill import run_mock_smoke
from src.train.verify_vocab import MockTokenizer, audit_tokenizers


def test_vocab_audit_detects_match_and_mismatch() -> None:
    t_ok = MockTokenizer()
    s_ok = MockTokenizer()
    rep_ok = audit_tokenizers(t_ok, s_ok, "teacher", "student")
    assert rep_ok.passed is True
    assert rep_ok.vocab_dict_exact_match is True
    assert rep_ok.chat_boundary_match is True

    s_bad = MockTokenizer(extra_token="<extra_special>")
    rep_bad = audit_tokenizers(t_ok, s_bad, "teacher", "student_bad")
    assert rep_bad.passed is False
    assert rep_bad.vocab_size_match is False
    assert len(rep_bad.mismatched_tokens_sample) >= 1


@pytest.mark.parametrize("loss_type", ["sft", "forward_kl", "reverse_kl", "jsd"])
def test_chunked_loss_matches_unchunked_exactly(loss_type: LossType) -> None:
    rng = np.random.default_rng(7)
    s_logits = rng.normal(0.0, 1.0, size=(2, 12, 16))
    t_logits = rng.normal(0.0, 1.0, size=(2, 12, 16))
    targets = rng.integers(0, 16, size=(2, 12))
    mask = np.zeros((2, 12), dtype=np.int32)
    mask[:, 4:] = 1

    loss_full, grad_full, n_full = chunked_distillation_loss_numpy(
        s_logits, t_logits, targets, mask, loss_type=loss_type, temperature=1.5, kl_weight_lambda=0.7, chunk_size=999
    )
    loss_chunked, grad_chunked, n_chunked = chunked_distillation_loss_numpy(
        s_logits, t_logits, targets, mask, loss_type=loss_type, temperature=1.5, kl_weight_lambda=0.7, chunk_size=3
    )

    assert n_full == n_chunked == 16
    assert np.isclose(loss_full, loss_chunked, atol=1e-9)
    assert np.allclose(grad_full, grad_chunked, atol=1e-9)
    # Prompt tokens (mask == 0) MUST receive strictly zero gradient
    assert np.all(grad_chunked[:, :4, :] == 0.0)


def test_mock_end_to_end_distill_and_score_handoff(tmp_path: Path) -> None:
    sample_path = generate_sample12(tmp_path / "data", seed=42)
    out_dir = tmp_path / "smoke_out"

    result = run_mock_smoke(sample_path, out_dir, group="C", loss_type="forward_kl", seed=42, steps=6)
    assert result["loss_last"] < result["loss_first"]

    pred_path = Path(result["predictions_path"])
    cost_path = Path(result["cost_path"])
    run_yaml = Path(result["run_yaml_path"])
    assert pred_path.is_file()
    assert cost_path.is_file()
    assert run_yaml.is_file()

    # Hand off 乙's predictions.jsonl directly to 甲's score.py
    records, summary = score_files(sample_path, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json")
    assert len(records) == 12
    assert summary["q_only"]["final_acc"] == 1.0
    assert summary["good_prefix"]["final_acc"] == 1.0
    assert summary["bad_prefix"]["strict_recovery_rate"] == 1.0
    assert summary["bad_prefix"]["error_prop_rate"] == 0.0
