"""Optional CPU integration test: real Transformers/PEFT APIs, no remote weights."""

import json
from pathlib import Path

import pytest
import yaml

from src.common.io_utils import read_jsonl
from src.eval.run_eval import run_hf_eval
from src.rlvr.run_rlvr import _disable_lora_dropout, run_hf_rlvr
from src.train.generate_trajectories import filter_trajectories_cpu, generate_hf_trajectories
from src.train.run_distill import run_hf_distill
from src.train.smoke_distill import run_hf_smoke


def test_tiny_hf_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _roundtrip(
            tmp_path,
            torch,
            Tokenizer,
            models,
            pre_tokenizers,
            PreTrainedTokenizerFast,
            Qwen2Config,
            Qwen2ForCausalLM,
        )
    finally:
        torch.set_num_threads(original)


def _roundtrip(d, torch, tokenizer_cls, models, pre_tokenizers, fast, config, causal_lm):
    torch.manual_seed(42)
    layer = torch.nn.Module()
    layer.lora_dropout = torch.nn.ModuleDict({"default": torch.nn.Dropout(0.05)})
    _disable_lora_dropout(layer)
    assert layer.lora_dropout["default"].p == 0.0
    words = ["<unk>", "<pad>", "<eos>", "What", "is", "2", "+", "4", "?", r"\boxed{4}"]
    backend = tokenizer_cls(
        models.WordLevel(dict(zip(words, range(len(words)), strict=True)), unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = fast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = "{{ messages[1]['content'] }} "
    base = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))
    for role, size in [("teacher", 13), ("student", 11)]:
        path = d / role
        tok.save_pretrained(path)
        model = causal_lm(
            config(
                vocab_size=size,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                bos_token_id=0,
                eos_token_id=2,
                pad_token_id=1,
                tie_word_embeddings=True,
            )
        )
        if role == "teacher":
            # Force a deterministic tiny teacher completion for SFT rejection sampling.
            model.generation_config.sequence_bias = [[[8, 9], 100.0], [[9, 2], 100.0]]
        model.save_pretrained(path)
        base["models"][role + "_id"] = str(path)
    base["prompting"]["max_new_tokens_synth"] = 4
    base["distillation"]["chunk_size_tokens"] = 2
    base["lora"]["r"] = 2
    base_path = d / "base.yaml"
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    rl = yaml.safe_load(Path("configs/rlvr_drgrpo_template.yaml").read_text(encoding="utf-8"))
    rl["rollout"].update(group_size_G=2, max_new_tokens=4)
    rl["optimization"].update(micro_batch_size=1, logp_chunk_size=2)
    rl_path = d / "rl.yaml"
    rl_path.write_text(yaml.safe_dump(rl), encoding="utf-8")
    data = d / "tiny.jsonl"
    data.write_text(
        json.dumps(
            dict(
                question_id="q1",
                condition="q_only",
                question="What is 2 + 2?",
                gold_answer=4,
                template_id="tiny",
                split="tiny",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    result = run_hf_smoke(base_path, data, d / "smoke", steps=10, batch_size=4)
    assert result["steps"] == 10 and result["sup_tokens"] > 0
    traj = d / "A.jsonl"
    generate_hf_trajectories(base_path, data, traj, group="A", num_samples=2, seed=42)
    assert read_jsonl(traj)[0]["response_token_ids"] == [9, 2]
    filter_trajectories_cpu(traj, d / "SFT.jsonl")
    for group, n in [("B", 1), ("B_div", 4)]:
        generate_hf_trajectories(
            base_path, data, d / f"{group}.jsonl", group=group, num_samples=n, seed=42
        )
    for group, loss in [
        ("SFT", "sft"),
        ("A", "forward_kl"),
        ("B", "forward_kl"),
        ("B_div", "jsd"),
        ("C", "reverse_kl"),
    ]:
        out = d / group
        run_hf_distill(
            config_path=base_path,
            group=group,
            loss_type=loss,
            train_dataset=data,
            eval_dataset=data,
            out_dir=out,
            trajectories_path=d / f"{group}.jsonl" if group != "C" else None,
            export_config_dir=None,
            seed=42,
            target_sup_tokens=17 if group == "C" else 5,
            batch_size=2,
            refresh_interval_steps=2,
        )
        record = yaml.safe_load((out / "run.yaml").read_text(encoding="utf-8"))
        assert record["training"]["actual_supervised_tokens"] == (17 if group == "C" else 5)
        if group == "C":
            audits = read_jsonl(out / "trajectory_audit.jsonl")
            assert len(audits) >= 2
            assert [a["opt_step"] for a in audits] == list(
                range(0, record["training"]["optimizer_steps"], 2)
            )
            assert all(a["num_trajectories"] == 4 for a in audits)
    run_hf_eval(
        config_path=base_path,
        dataset_path=data,
        out_dir=d / "eval",
        role="student",
        group="C",
        adapter_dir=d / "C/adapter",
    )
    with pytest.raises(ValueError, match="group/seed"):
        run_hf_eval(
            config_path=base_path,
            dataset_path=data,
            out_dir=d / "mismatch",
            role="student",
            group="B",
            adapter_dir=d / "C/adapter",
        )
    run_hf_eval(
        config_path=base_path, dataset_path=data, out_dir=d / "U", role="student", group="U"
    )
    for group, seed in (("C", 42), ("U", 123)):
        out = d / f"rl_{group}"
        run_hf_rlvr(
            config_path=rl_path,
            base_config_path=base_path,
            algorithm="dr_grpo",
            init_group=group,
            init_adapter_dir=d / "C/adapter" if group == "C" else None,
            pre_predictions=d / group / "predictions.jsonl",
            export_config_dir=None,
            rlvr_dataset=data,
            eval_dataset=data,
            out_dir=out,
            seed=seed,
            total_rollouts_override=4,
        )
        assert (out / "plasticity.json").is_file()
        record = yaml.safe_load((out / "run.yaml").read_text(encoding="utf-8"))
        assert record["rlvr"]["mean_kl_first"] == pytest.approx(0.0, abs=1e-5)
        assert json.loads((out / "adapter/adapter_config.json").read_text())["lora_dropout"] == 0.0
        reload_dir = d / f"reloaded_{group}"
        run_hf_eval(
            config_path=base_path,
            dataset_path=data,
            out_dir=reload_dir,
            role="student",
            group=group,
            seed=seed,
            adapter_dir=out / "adapter",
        )
        for key in ("raw_output", "output_tokens", "is_truncated"):
            assert (
                read_jsonl(reload_dir / "predictions.jsonl")[0][key]
                == read_jsonl(out / "predictions.jsonl")[0][key]
            )


@pytest.mark.parametrize("loss_type", ["sft", "forward_kl", "reverse_kl", "jsd"])
def test_chunked_hidden_gradients_match_dense_reference(loss_type):
    torch = pytest.importorskip("torch")
    from src.train.losses import hidden_chunked_distillation_backward_torch

    torch.manual_seed(72)
    student = torch.nn.Linear(5, 11, bias=False).requires_grad_(False)
    teacher = torch.nn.Linear(7, 13, bias=False).requires_grad_(False)
    h = torch.randn(2, 4, 5, requires_grad=True)
    t = torch.randn(2, 4, 7)
    targets = torch.randint(0, 9, (2, 4))
    mask = torch.tensor([[0, 1, 1, 0], [0, 1, 1, 1]], dtype=torch.bool)
    value, count = hidden_chunked_distillation_backward_torch(
        h,
        student,
        t,
        teacher,
        targets,
        mask,
        loss_type=loss_type,
        temperature=1.3,
        kl_weight_lambda=0.8,
        chunk_size=2,
        active_vocab_size=9,
    )
    ref = h.detach().clone().requires_grad_(True)
    logits = student(ref[mask])[:, :9]
    ce = torch.nn.functional.cross_entropy(logits, targets[mask])
    p = torch.softmax(teacher(t[mask])[:, :9] / 1.3, dim=-1)
    q = torch.softmax(logits / 1.3, dim=-1)
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * (a / b).log()).sum(-1).mean()

    div = {"forward_kl": kl(p, q), "reverse_kl": kl(q, p), "jsd": 0.5 * (kl(p, m) + kl(q, m))}
    loss = ce if loss_type == "sft" else 0.2 * ce + 0.8 * 1.3**2 * div[loss_type]
    loss.backward()
    assert count == 5
    assert value == pytest.approx(loss.item(), abs=1e-6)
    torch.testing.assert_close(h.grad, ref.grad, rtol=1e-5, atol=1e-6)
