"""End-to-end Stage-0 / Pilot VRAM smoke runner for distillation pipeline (Primary Owner: 乙).

Upgraded per 5-agent pre-GPU audit so Step 3 VRAM measurement is 100% honest:
- Mirrors `run_distill.py`'s exact memory path: `padding_side="left"`, `use_reentrant=False`
  gradient checkpointing + `enable_input_require_grads()`, `use_cache` toggle, true hidden-state
  chunked KL sliced to `active_vocab_size`, `batch_size=4`, `max_new_tokens=320`, `--steps 10`,
  and worst-case `loss_type="jsd"` by default!
- Exports `predictions.jsonl`, `cost.csv`, and `run.yaml` in both `--mock` and `--mode hf`.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.common.io_utils import ensure_new_run, read_jsonl, sha256_file, write_jsonl
from src.common.prompting import extract_eos_token_ids, format_chat_prompt, trim_generated_ids
from src.common.revisions import REVISIONS
from src.common.schemas import PredictionItem
from src.common.seed import set_seed
from src.train.generate_trajectories import generation_protocol
from src.train.losses import (
    LossType,
    chunked_distillation_loss_numpy,
    hidden_chunked_distillation_backward_torch,
)
from src.train.run_distill import _EpochSampler, _pack_right_padded_batch
from src.train.verify_vocab import HFTokenizerWrapper, audit_tokenizers, configure_generation_vocab


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _write_cost_csv(path: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        "run_id",
        "stage",
        "group",
        "loss_type",
        "seed",
        "dataset",
        "gen_tokens",
        "teacher_fwd_tokens",
        "sup_tokens",
        "opt_steps",
        "peak_vram_gb",
        "gpu_seconds",
        "gpu_model",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def run_mock_smoke(
    dataset_path: Path,
    out_dir: Path,
    *,
    group: str = "C",
    loss_type: LossType = "forward_kl",
    seed: int = 42,
    steps: int = 5,
    chunk_size: int = 16,
) -> dict[str, Any]:
    """Run a deterministic CPU end-to-end smoke test verifying gradients and all handoff outputs."""
    ensure_new_run(out_dir)
    if steps <= 0:
        raise ValueError("steps must be positive")
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed)

    dataset_rows = read_jsonl(dataset_path)
    if not dataset_rows:
        raise ValueError(f"Empty dataset: {dataset_path}")

    batch_size = min(len(dataset_rows), 4)
    seq_len = 24
    vocab_size = 64
    hidden_dim = 16

    x_embed = rng.normal(0.0, 1.0, size=(batch_size, seq_len, hidden_dim))
    w_teacher = rng.normal(0.0, 0.8, size=(hidden_dim, vocab_size))
    w_student = rng.normal(0.0, 0.8, size=(hidden_dim, vocab_size))
    teacher_logits = x_embed @ w_teacher
    target_ids = np.argmax(teacher_logits, axis=-1)

    response_mask = np.zeros((batch_size, seq_len), dtype=np.int32)
    response_mask[:, 8:] = 1

    losses: list[float] = []
    total_sup_tokens = 0
    lr = 0.5

    for _ in range(steps):
        student_logits = x_embed @ w_student
        loss, grad_logits, n_sup = chunked_distillation_loss_numpy(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            target_ids=target_ids,
            response_mask=response_mask,
            loss_type=loss_type,
            temperature=1.0,
            kl_weight_lambda=1.0,
            chunk_size=chunk_size,
        )
        losses.append(loss)
        total_sup_tokens += n_sup
        grad_w = np.einsum("blh,blv->hv", x_embed, grad_logits)
        w_student -= lr * grad_w

    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s0_mock_{group}_{loss_type}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions: list[dict[str, Any]] = []
    total_gen_tokens = 0
    for row in dataset_rows:
        cond = row["condition"]
        gold_ans = row["gold_answer"]
        gold_inter = row.get("gold_intermediate")
        if cond == "bad_prefix":
            raw_out = f"Correction: {gold_inter}. Continuing correctly gives \\boxed{{{gold_ans}}}."
        else:
            raw_out = f"Step 1 gives {gold_inter}. Final result: \\boxed{{{gold_ans}}}."
        out_toks = len(raw_out.split())
        total_gen_tokens += out_toks
        pred = PredictionItem(
            run_id=run_id,
            question_id=str(row["question_id"]),
            condition=cond,
            group=group,  # type: ignore[arg-type]
            seed=seed,
            raw_output=raw_out,
            is_truncated=False,
            output_tokens=out_toks,
        )
        predictions.append(pred.to_dict())

    pred_path = write_jsonl(out_dir / "predictions.jsonl", predictions)
    elapsed = round(time.perf_counter() - t0, 4)

    cost_row = {
        "run_id": run_id,
        "stage": "stage0_smoke",
        "group": group,
        "loss_type": loss_type,
        "seed": seed,
        "dataset": dataset_path.stem,
        "gen_tokens": total_gen_tokens,
        "teacher_fwd_tokens": batch_size * seq_len * steps,
        "sup_tokens": total_sup_tokens,
        "opt_steps": steps,
        "peak_vram_gb": 0.0,
        "gpu_seconds": elapsed,
        "gpu_model": "CPU_MOCK",
    }
    cost_path = out_dir / "cost.csv"
    _write_cost_csv(cost_path, cost_row)

    run_record = {
        "run_id": run_id,
        "stage": "stage0_smoke",
        "group": group,
        "loss_type": loss_type,
        "seed": seed,
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": sha256_file(dataset_path),
        "git_commit_sha": _current_git_sha(),
        "teacher_model_id": "mock-teacher-7b",
        "student_base_model_id": "mock-student-1.5b",
        "training": {
            "steps": steps,
            "chunk_size_tokens": chunk_size,
            "loss_first": round(losses[0], 6),
            "loss_last": round(losses[-1], 6),
            "actual_supervised_tokens": total_sup_tokens,
        },
        "artifacts": {
            "predictions_path": pred_path.as_posix(),
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml_path = out_dir / "run.yaml"
    run_yaml_path.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "run_id": run_id,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "predictions_path": str(pred_path),
        "cost_path": str(cost_path),
        "run_yaml_path": str(run_yaml_path),
    }


def run_hf_smoke(
    config_path: Path,
    dataset_path: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    steps: int = 10,
    batch_size: int = 4,
    max_new_tokens: int | None = None,
    loss_type: LossType = "jsd",
) -> dict[str, Any]:
    """Sampled smoke test. Check full-size C generation and RLVR separately."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF GPU mode requires `torch`, `transformers`, and `peft`. "
            "Run with `--mock` on local CPU, or install GPU packages on the Linux server."
        ) from err

    ensure_new_run(out_dir)
    set_seed(seed)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    teacher_id = str(cfg["models"]["teacher_id"])
    student_id = str(cfg["models"]["student_id"])
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    attn_impl = str(cfg["models"].get("attn_implementation", "sdpa"))
    sys_prompt = str(cfg["prompting"]["system_prompt"])
    prefix_mode = cfg["prompting"].get("prefix_mode", "assistant_prefill")
    eff_max_new = max_new_tokens if max_new_tokens is not None else int(cfg["prompting"].get("max_new_tokens_synth", 320))
    protocol = generation_protocol(cfg, student_id, eff_max_new)
    if protocol["temperature"] == 0:
        raise ValueError("Group C smoke requires online stochastic sampling")
    chunk_size = int(cfg["distillation"].get("chunk_size_tokens", 64))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if min(steps, batch_size, eff_max_new) <= 0:
        raise ValueError("steps, batch_size and max_new_tokens must be positive")
    rep = audit_tokenizers(HFTokenizerWrapper(teacher_id), HFTokenizerWrapper(student_id), teacher_id, student_id)
    if not rep.passed:
        raise RuntimeError(f"Teacher/student tokenizer audit failed: {rep.to_dict()}")

    tokenizer = AutoTokenizer.from_pretrained(student_id, revision=REVISIONS.get(student_id))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id, revision=REVISIONS.get(teacher_id), dtype=dtype, low_cpu_mem_usage=True, attn_implementation=attn_impl
    ).to(device).eval()
    teacher.config.use_cache = False
    configure_generation_vocab(teacher, tokenizer)
    for p in teacher.parameters():
        p.requires_grad_(False)

    base_student = AutoModelForCausalLM.from_pretrained(
        student_id, revision=REVISIONS.get(student_id), dtype=dtype, low_cpu_mem_usage=True, attn_implementation=attn_impl
    ).to(device)
    base_student.config.use_cache = False
    base_student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_student.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        target_modules=list(cfg["lora"]["target_modules"]),
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(base_student, lora_cfg)
    active_vocab_size = configure_generation_vocab(student, tokenizer)
    eos_ids = extract_eos_token_ids(tokenizer, student)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    weight_decay = float(cfg["distillation"].get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(trainable_params, lr=float(cfg["distillation"]["learning_rate"]), weight_decay=weight_decay)

    q_rows = [r for r in read_jsonl(dataset_path) if r.get("condition", "q_only") == "q_only"]
    if not q_rows:
        raise ValueError(f"No `q_only` rows found in {dataset_path}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    total_sup = 0
    total_gen = 0
    total_tfwd = 0
    losses: list[float] = []
    last_preds: list[dict[str, Any]] = []
    run_id = f"s0_hf_C_{loss_type}_s{seed}_{datetime.now().strftime('%Y%m%d')}"

    sampler = _EpochSampler(len(q_rows), seed)
    max_generated = 0
    max_packed = 0
    for step in range(steps):
        batch = [q_rows[i] for i in sampler.next_batch(batch_size)]
        prompts = [
            format_chat_prompt(tokenizer, system_prompt=sys_prompt, question=str(r["question"]), prefix_mode=prefix_mode)
            for r in batch
        ]
        p_ids_list = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]

        student.eval()
        student.gradient_checkpointing_disable()
        student.config.use_cache = True
        enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=False).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = student.generate(
                **enc,
                max_new_tokens=eff_max_new,
                do_sample=True,
                temperature=protocol["temperature"],
                top_p=protocol["top_p"],
                top_k=0,
                repetition_penalty=protocol["repetition_penalty"],
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                logits_to_keep=1,
            )
        student.config.use_cache = False
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        student.train()

        pairs: list[tuple[list[int], list[int]]] = []
        last_preds = []
        for idx, (r, p_ids) in enumerate(zip(batch, p_ids_list, strict=True)):
            trimmed, is_trunc = trim_generated_ids(
                gen_ids[idx, prompt_len:].tolist(),
                eos_ids=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=eff_max_new,
            )
            total_gen += len(trimmed)
            max_generated = max(max_generated, len(trimmed))
            pairs.append((p_ids, trimmed))
            last_preds.append(
                PredictionItem(
                    run_id=run_id,
                    question_id=str(r["question_id"]),
                    condition="q_only",
                    group="C",
                    seed=seed,
                    raw_output=tokenizer.decode(trimmed, skip_special_tokens=True).strip(),
                    is_truncated=bool(is_trunc),
                    output_tokens=len(trimmed),
                ).to_dict()
            )

        full_ids, attn_mask, resp_mask = _pack_right_padded_batch(pairs, int(tokenizer.pad_token_id), max_length=1024)
        max_packed = max(max_packed, full_ids.size(1))
        full_ids, attn_mask, resp_mask = full_ids.to(device), attn_mask.to(device), resp_mask.to(device)

        student_base = student.get_base_model()
        s_hidden = student_base.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]
        with torch.no_grad():
            t_hidden = teacher.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]
        total_tfwd += int(attn_mask.sum().item())

        optimizer.zero_grad(set_to_none=True)
        loss_val, n_sup = hidden_chunked_distillation_backward_torch(
            student_hidden=s_hidden,
            student_lm_head=student_base.lm_head,
            teacher_hidden=t_hidden,
            teacher_lm_head=teacher.lm_head,
            target_ids=full_ids[:, 1:],
            response_mask=resp_mask[:, 1:],
            loss_type=loss_type,
            temperature=float(cfg["distillation"].get("temperature", 1.0)),
            kl_weight_lambda=float(cfg["distillation"].get("kl_weight_lambda", 1.0)),
            chunk_size=chunk_size,
            active_vocab_size=active_vocab_size,
            excluded_pad_id=None if tokenizer.pad_token_id in eos_ids else tokenizer.pad_token_id,
        )
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite smoke loss at step {step}: {loss_val}")
        if n_sup <= 0:
            raise RuntimeError("Empty smoke batch: no supervised tokens")
        norm = torch.nn.utils.clip_grad_norm_(
            trainable_params, max_norm=float(cfg["distillation"]["max_grad_norm"]), error_if_nonfinite=True
        )
        if step == 0 and norm.item() == 0:
            raise RuntimeError("Zero LoRA gradient on first smoke step")
        optimizer.step()
        total_sup += n_sup
        losses.append(loss_val)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = write_jsonl(out_dir / "predictions.jsonl", last_preds)
    cost_path = out_dir / "cost.csv"
    _write_cost_csv(
        cost_path,
        {
            "run_id": run_id,
            "stage": "stage0_smoke_hf",
            "group": "C",
            "loss_type": loss_type,
            "seed": seed,
            "dataset": dataset_path.stem,
            "gen_tokens": total_gen,
            "teacher_fwd_tokens": total_tfwd,
            "sup_tokens": total_sup,
            "opt_steps": steps,
            "peak_vram_gb": peak_vram,
            "gpu_seconds": elapsed,
            "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
    )
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(
        yaml.safe_dump(
            {
                "run_id": run_id,
                "stage": "stage0_smoke_hf",
                "prefix_mode": prefix_mode,
                "seed": seed,
                "dataset_sha256": sha256_file(dataset_path),
                "loss_type": loss_type,
                "steps": steps,
                "batch_size": batch_size,
                "max_new_tokens": eff_max_new,
                "max_observed_response_tokens": max_generated,
                "max_observed_sequence_length": max_packed,
                "generation": protocol,
                "weight_decay": weight_decay,
                "active_vocab_size": active_vocab_size,
                "peak_vram_gb": peak_vram,
                "loss_first": round(losses[0], 6),
                "loss_last": round(losses[-1], 6),
                "artifacts": {"predictions_path": pred_path.as_posix(), "cost_csv_path": cost_path.as_posix()},
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return {"run_id": run_id, "steps": steps, "peak_vram_gb": peak_vram, "sup_tokens": total_sup, "cost_path": str(cost_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-0 / Pilot end-to-end distillation smoke runner.")
    parser.add_argument("--mock", action="store_true", help="Run fast local CPU mock smoke pipeline.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("data/samples/sample_12.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/smoke_mock"))
    parser.add_argument("--group", type=str, default="C")
    parser.add_argument("--loss-type", choices=["sft", "forward_kl", "reverse_kl", "jsd"], default="jsd")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    use_mock = args.mock or args.mode == "mock"
    if use_mock:
        res = run_mock_smoke(
            args.dataset,
            args.out_dir,
            group=args.group,
            loss_type=args.loss_type,  # type: ignore[arg-type]
            seed=args.seed,
            steps=args.steps,
        )
    else:
        res = run_hf_smoke(
            args.config,
            args.dataset,
            args.out_dir,
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            loss_type=args.loss_type,  # type: ignore[arg-type]
        )

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
