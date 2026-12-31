"""Regression cases for real padded heads, saved tensors and offline trajectory provenance."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.common.io_utils import read_jsonl, write_jsonl
from src.data.generate_synth import generate_sample12
from src.train.generate_trajectories import (
    filter_trajectories_cpu,
    generate_mock_trajectories,
    generation_protocol,
)
from src.train.losses import (
    chunked_distillation_loss_numpy,
    chunked_distillation_loss_torch,
    hidden_chunked_distillation_backward_torch,
)
from src.train.run_distill import (
    _EpochSampler,
    _maybe_export_run_yaml,
    _pack_right_padded_batch,
    _validate_offline_rows,
    run_mock_distill,
)
from src.train.verify_vocab import MockTokenizer, audit_tokenizers, configure_generation_vocab


def test_sampling_protocol_locks_repetition_penalty():
    knobs = dict(
        prefix_mode="user_draft",
        system_prompt="test",
        sampling_temperature=0.5,
        sampling_top_p=0.8,
        repetition_penalty=1.0,
    )
    protocol = generation_protocol({"prompting": knobs}, "mock", 42)
    assert protocol["prefix_mode"] == "user_draft"
    assert protocol["top_p"] == 0.8 and protocol["temperature"] == 0.5
    assert protocol["max_new_tokens"] == 42
    knobs["repetition_penalty"] = 1.05
    with pytest.raises(ValueError, match="repetition_penalty"):
        generation_protocol({"prompting": knobs}, "mock", 42)


def test_generation_checks_real_heads_sparse_ids_and_pad():
    tok = MockTokenizer()
    head = SimpleNamespace(weight=SimpleNamespace(size=lambda axis: 119))
    model = SimpleNamespace(
        get_output_embeddings=lambda: head,
        get_input_embeddings=lambda: head,
        config=SimpleNamespace(vocab_size=119, eos_token_id=2),
        generation_config=SimpleNamespace(eos_token_id=2),
    )
    assert configure_generation_vocab(model, tok) == 116
    assert model.generation_config.suppress_tokens == [0, 116, 117, 118]
    model.generation_config.eos_token_id = [0, 2]
    configure_generation_vocab(model, tok)
    assert model.generation_config.suppress_tokens == [116, 117, 118]
    model.config.vocab_size = 118
    with pytest.raises(ValueError, match="lm_head"):
        configure_generation_vocab(model, tok)
    tok._vocab["Step"] = 119
    assert not audit_tokenizers(tok, tok, "T", "S").passed
    with pytest.raises(ValueError, match="Tokenizer IDs"):
        configure_generation_vocab(model, tok)


@pytest.mark.parametrize("loss_type", ["sft", "forward_kl", "reverse_kl", "jsd"])
def test_full_qwen_widths_no_pad_gradient(loss_type):
    """Real width, small token count. Poison unused columns to catch leakage into reductions."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(73)
    student = rng.normal(size=(1, 4, 151936)).astype(np.float32)
    teacher = rng.normal(size=(1, 4, 152064)).astype(np.float32)
    for logits in (student, teacher):
        logits[..., 151665:] = np.nan
        logits[..., 1] = np.nan  # Simulate a dedicated pad separate from the two Qwen EOS.
    ids = np.array([[1, 151643, 151645, 1]], dtype=np.int64)
    mask = np.array([[0, 1, 1, 0]], dtype=bool)
    kwargs = dict(
        loss_type=loss_type,
        active_vocab_size=151665,
        excluded_pad_id=1,
        kl_weight_lambda=0.7,
        temperature=1.3,
        chunk_size=1,
    )
    value, grad, n = chunked_distillation_loss_numpy(student, teacher, ids, mask, **kwargs)
    s = torch.tensor(student, requires_grad=True)
    t = torch.tensor(teacher, requires_grad=True)
    loss, count = chunked_distillation_loss_torch(
        s, t, torch.tensor(ids), torch.tensor(mask), **kwargs
    )
    loss.backward()
    assert n == count == 2 and value == pytest.approx(loss.item(), rel=1e-5)
    assert t.grad is None
    assert torch.isfinite(s.grad).all()
    assert not s.grad[..., 151665:].any() and not s.grad[..., 1].any()
    assert not s.grad[:, [0, 3]].any()
    np.testing.assert_allclose(s.grad.numpy(), grad, atol=1e-6, rtol=1e-5)


def test_hidden_jsd_releases_saved_tensors_per_chunk():
    import weakref

    torch = pytest.importorskip("torch")
    torch.manual_seed(99)
    student = torch.nn.Linear(5, 15, bias=False).requires_grad_(False)
    teacher = torch.nn.Linear(7, 18, bias=False).requires_grad_(False)

    def run(length):
        live = peak = 0

        def release():
            nonlocal live
            live -= 1

        def pack(tensor):
            nonlocal live, peak
            saved = tensor.detach()
            if (
                tensor.ndim == 2
                and tensor.size(-1) == 13
                and tensor.data_ptr() != student.weight.data_ptr()
            ):
                assert tensor.size(0) <= 2
                live += 1
                peak = max(peak, live)
                # Count destruction of the saved object, not just reads by backward.
                weakref.finalize(saved, release)
            return saved

        h = torch.randn(1, length, 5, requires_grad=True)
        t = torch.randn(1, length, 7)
        y = torch.ones(1, length, dtype=torch.long)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved):
            hidden_chunked_distillation_backward_torch(
                h,
                student,
                t,
                teacher,
                y,
                y,
                loss_type="jsd",
                chunk_size=2,
                active_vocab_size=13,
            )
        assert live == 0 and peak > 0
        return peak

    assert run(2) == run(16)


def test_hidden_validates_before_any_backward():
    torch = pytest.importorskip("torch")
    student = torch.nn.Linear(5, 9)
    teacher = torch.nn.Linear(5, 11)
    h = torch.randn(1, 3, 5, requires_grad=True)
    ids = torch.tensor([[-100, 4, 7]])
    mask = torch.tensor([[0, 1, 1]])
    for kwargs in (
        {},  # Implicit mismatch
        dict(active_vocab_size=12, loss_type="sft"),
        dict(active_vocab_size=7),  # Active out-of-range label even in pure KL
        dict(active_vocab_size=9, excluded_pad_id=7),
        dict(active_vocab_size=9, temperature=float("nan")),
    ):
        with pytest.raises(ValueError):
            hidden_chunked_distillation_backward_torch(
                h, student, h, teacher, ids, mask, chunk_size=1, **kwargs
            )
        assert h.grad is None and student.weight.grad is None
    with pytest.raises(ValueError, match="shape"):
        hidden_chunked_distillation_backward_torch(
            h, student, h.transpose(0, 1), teacher, ids, mask, active_vocab_size=8
        )


def test_right_padding_masks_and_epoch_boundaries():
    pytest.importorskip("torch")
    full, attn, response = _pack_right_padded_batch([([3], [4, 2]), ([8], [2])], 2)
    assert full.tolist() == [[3, 4, 2], [8, 2, 2]]
    assert attn.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert response[:, 1:].tolist() == [[1, 1], [1, 0]]
    with pytest.raises(ValueError, match="oversized"):
        _pack_right_padded_batch([([1, 2], [3])], 0, max_length=2)
    sampler = _EpochSampler(5, seed=42)
    draws = sampler.next_batch(7) + sampler.next_batch(3)
    assert sorted(draws[:5]) == sorted(draws[5:]) == list(range(5))
    assert draws == _EpochSampler(5, seed=42).next_batch(10)


def test_offline_ids_eos_and_sample_identity():
    tok = MockTokenizer()
    tok.decode = lambda ids, skip_special_tokens: "ok"
    question = dict(question_id="q0", question="x", template_id="t", gold_answer=1)
    row = dict(
        question,
        traj_idx=0,
        source_group="B",
        source_model_id="s",
        training_step=0,
        response_text="ok",
        response_token_ids=[3, 2],
        is_truncated=False,
    )
    meta = dict(
        group="B",
        num_samples_per_question=1,
        attempted_trajectories=1,
        filter_correct=False,
        source_model_id="s",
        generation={"max_new_tokens": 2},
    )
    _validate_offline_rows([row], meta, [question], tok, {2})
    _validate_offline_rows(
        [dict(row, response_token_ids=[3, 4], is_truncated=True)], meta, [question], tok, {2}
    )
    for edit in (
        dict(response_token_ids=[0, 2]),
        dict(response_token_ids=[3, 116]),
        dict(response_token_ids=[2, 2]),
        dict(response_token_ids=[3]),
        dict(is_truncated=True),
        dict(response_text="stale"),
        dict(question_id="other"),
        dict(gold_answer=2),
        dict(source_group="A"),
        dict(traj_idx=1),
    ):
        with pytest.raises(ValueError):
            _validate_offline_rows([dict(row, **edit)], meta, [question], tok, {2})
    with pytest.raises(ValueError, match="Duplicate"):
        _validate_offline_rows(
            [row, row],
            dict(meta, num_samples_per_question=2, attempted_trajectories=2),
            [question],
            tok,
            {2},
        )


def test_sft_inherits_cost_and_checks_source(tmp_path):
    data = generate_sample12(tmp_path / "samples", seed=42)
    source = tmp_path / "A.jsonl"
    meta = generate_mock_trajectories(data, source, group="A", seed=123)
    sft = tmp_path / "SFT.jsonl"
    with pytest.raises(ValueError, match="seed"):
        filter_trajectories_cpu(source, sft, seed=42)
    filtered = filter_trajectories_cpu(source, sft, seed=123)
    assert filtered["gpu_seconds"] == meta["gpu_seconds"]
    assert filtered["cpu_filter_seconds"] >= 0
    with pytest.raises(FileExistsError):
        filter_trajectories_cpu(source, sft)
    write_jsonl(source, read_jsonl(source)[1:])
    with pytest.raises(ValueError, match="hash"):
        filter_trajectories_cpu(source, tmp_path / "another.jsonl")


def test_export_refuses_collision_and_non_multiple_budget(tmp_path):
    data = generate_sample12(tmp_path / "data", seed=42)
    args = dict(
        group="C",
        loss_type="jsd",
        train_dataset=data,
        eval_dataset=data,
        out_dir=tmp_path / "run",
        export_config_dir=tmp_path / "configs",
        target_sup_tokens=67,
    )
    result = run_mock_distill(**args)
    assert result["sup_tokens"] == 67
    with pytest.raises(FileExistsError):
        run_mock_distill(**args)
    changed = tmp_path / "changed.yaml"
    changed.write_text("other: value", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _maybe_export_run_yaml(changed, result["run_id"], args["export_config_dir"])
    assert (
        next(args["export_config_dir"].glob("*.yaml")).read_bytes()
        == (tmp_path / "run" / "run.yaml").read_bytes()
    )
