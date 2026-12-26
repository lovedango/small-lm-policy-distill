"""Unit tests for vocab lm_head asymmetry audit, active_vocab slicing, dual-EOS trimming & smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.common.prompting import trim_generated_ids
from src.data.generate_synth import generate_sample12
from src.eval.score import score_files
from src.train.losses import LossType, chunked_distillation_loss_numpy
from src.train.smoke_distill import run_mock_smoke
from src.train.verify_vocab import MockTokenizer, audit_tokenizers


def test_vocab_audit_handles_qwen25_padded_lm_head_asymmetry() -> None:
    t_tok = MockTokenizer(model_vocab_size=128)  # Simulates Qwen2.5-7B (152064)
    s_tok = MockTokenizer(model_vocab_size=120)  # Simulates Qwen2.5-1.5B (151936)
    rep = audit_tokenizers(t_tok, s_tok, "teacher", "student")
    assert rep.passed is True
    assert rep.lm_head_vocab_mismatch is True
    assert rep.requires_logit_slicing is True
    assert rep.shared_active_vocab_size == 116

    s_bad = MockTokenizer(extra_token="<extra_special>")
    rep_bad = audit_tokenizers(t_tok, s_bad, "teacher", "student_bad")
    assert rep_bad.passed is False


@pytest.mark.parametrize("loss_type", ["sft", "forward_kl", "reverse_kl", "jsd"])
def test_chunked_loss_with_asymmetric_lm_head_vocab_slicing(loss_type: LossType) -> None:
    rng = np.random.default_rng(7)
    # Student has V=18, Teacher has V=22, shared active vocab = 16
    s_logits = rng.normal(0.0, 1.0, size=(2, 12, 18))
    t_logits = rng.normal(0.0, 1.0, size=(2, 12, 22))
    targets = rng.integers(0, 16, size=(2, 12))
    mask = np.zeros((2, 12), dtype=np.int32)
    mask[:, 4:] = 1

    loss_full, grad_full, n_full = chunked_distillation_loss_numpy(
        s_logits, t_logits, targets, mask, loss_type=loss_type, temperature=1.5, kl_weight_lambda=0.7,
        chunk_size=999, active_vocab_size=16,
    )
    loss_chunked, grad_chunked, n_chunked = chunked_distillation_loss_numpy(
        s_logits, t_logits, targets, mask, loss_type=loss_type, temperature=1.5, kl_weight_lambda=0.7,
        chunk_size=3, active_vocab_size=16,
    )

    assert n_full == n_chunked == 16
    assert np.isclose(loss_full, loss_chunked, atol=1e-9)
    assert np.allclose(grad_full, grad_chunked, atol=1e-9)
    assert np.all(grad_chunked[:, :4, :] == 0.0)
    assert np.all(grad_chunked[:, :, 16:] == 0.0)  # Padding vocab rows get strictly 0 grad


def test_dual_eos_trimming_preserves_eos_even_when_pad_equals_eos() -> None:
    # Qwen2.5 dual EOS: 151645 (<|im_end|>) and 151643 (<|endoftext|> == pad)
    trimmed, is_trunc = trim_generated_ids(
        [10, 20, 30, 151643, 151643],
        eos_ids={151645, 151643},
        pad_token_id=151643,
        max_new_tokens=5,
    )
    assert trimmed == [10, 20, 30, 151643]
    assert is_trunc is False

    trimmed_cut, is_trunc_cut = trim_generated_ids(
        [10, 20, 30, 40, 50],
        eos_ids={151645, 151643},
        pad_token_id=151643,
        max_new_tokens=5,
    )
    assert trimmed_cut == [10, 20, 30, 40, 50]
    assert is_trunc_cut is True


def test_mock_end_to_end_distill_and_score_handoff(tmp_path: Path) -> None:
    sample_path = generate_sample12(tmp_path / "data", seed=42)
    out_dir = tmp_path / "smoke_out"

    result = run_mock_smoke(sample_path, out_dir, group="C", loss_type="jsd", seed=42, steps=6)
    assert result["loss_last"] < result["loss_first"]

    pred_path = Path(result["predictions_path"])
    assert pred_path.is_file()
    assert Path(result["cost_path"]).is_file()
    assert Path(result["run_yaml_path"]).is_file()

    records, summary = score_files(sample_path, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json")
    assert len(records) == 12
    assert summary["bad_prefix"]["strict_recovery_rate"] == 1.0
