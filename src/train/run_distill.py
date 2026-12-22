"""Unified Stage-1 Distillation Trainer for SFT / A / B / B_div / C (Primary Owner: 乙).

Enforces V2 fairness and auditability guarantees:
- Primary fairness budget: `target_supervised_tokens` (exact masked assistant response tokens).
- Unified loss: L = (1 - lambda) * CE + lambda * T^2 * D(p_t^T || p_s^T) with chunked KL.
- Online group C refreshes student trajectories every `refresh_interval_steps` and logs every
  refresh step to `trajectory_audit.jsonl` for 甲's verification.
- Exports immutable `run.yaml`, `cost.csv`, and evaluation `predictions.jsonl`.

Usage:
    # Local CPU mock check (all 5 routes work identically):
    python -m src.train.run_distill --mock --group B_div --loss-type forward_kl \
        --train-dataset data/samples/sample_12.jsonl --eval-dataset data/samples/sample_12.jsonl \
        --target-sup-tokens 256 --out-dir outputs/mock_Bdiv --seed 42

    # Cloud Linux 48GB GPU run:
    python -m src.train.run_distill --mode hf --config configs/base.yaml \
        --group C --loss-type forward_kl --train-dataset data/frozen/synth_v2/train.jsonl \
        --eval-dataset data/frozen/synth_v2/test.jsonl --target-sup-tokens 150000 \
        --refresh-interval-steps 16 --out-dir outputs/s1_C_fkl_synth_s42 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.common.schemas import PredictionItem
from src.common.seed import set_seed
from src.train.losses import LossType, chunked_distillation_loss_numpy

TrainGroup = Literal["SFT", "A", "B", "B_div", "C"]


def _git_sha() -> str:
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


def run_mock_distill(
    *,
    group: TrainGroup,
    loss_type: LossType,
    train_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    trajectories_path: Path | None = None,
    seed: int = 42,
    target_sup_tokens: int = 256,
    temperature: float = 1.0,
    kl_weight_lambda: float = 1.0,
    chunk_size: int = 16,
    refresh_interval_steps: int = 2,
) -> dict[str, Any]:
    """Run deterministic CPU mock distillation for any Stage-1 route under exact token budget."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed)

    effective_loss: LossType = "sft" if group == "SFT" else loss_type
    eval_rows = read_jsonl(eval_dataset)
    if not eval_rows:
        raise ValueError(f"Empty eval dataset: {eval_dataset}")

    batch_size = 4
    seq_len = 24
    prompt_len = 8
    vocab_size = 48
    hidden_dim = 16

    w_teacher = rng.normal(0.0, 0.8, size=(hidden_dim, vocab_size))
    w_student = rng.normal(0.0, 0.8, size=(hidden_dim, vocab_size))

    # Offline groups reuse fixed trajectory representations; online C refreshes every N steps
    x_fixed = rng.normal(0.0, 1.0, size=(batch_size, seq_len, hidden_dim))
    resp_mask = np.zeros((batch_size, seq_len), dtype=np.int32)
    resp_mask[:, prompt_len:] = 1

    sup_tokens = 0
    gen_tokens = 0
    teacher_fwd_tokens = 0
    opt_steps = 0
    losses: list[float] = []
    audit_log: list[dict[str, Any]] = []
    x_current = x_fixed

    # Offline generation token accounting
    if group in {"A", "SFT", "B", "B_div"}:
        mult = 4 if group == "B_div" else 1
        gen_tokens += batch_size * (seq_len - prompt_len) * mult

    while sup_tokens < target_sup_tokens:
        if group == "C" and (opt_steps % max(1, refresh_interval_steps) == 0):
            # Online student refresh from current student weights
            x_current = rng.normal(0.0, 1.0, size=(batch_size, seq_len, hidden_dim))
            batch_gen = batch_size * (seq_len - prompt_len)
            gen_tokens += batch_gen
            audit_log.append(
                {
                    "refresh_round": len(audit_log) + 1,
                    "opt_step": opt_steps,
                    "student_checkpoint_tag": f"mock_student@step_{opt_steps}",
                    "generated_tokens": batch_gen,
                }
            )

        teacher_logits = x_current @ w_teacher
        target_ids = np.argmax(teacher_logits, axis=-1)
        student_logits = x_current @ w_student

        if effective_loss != "sft":
            teacher_fwd_tokens += batch_size * seq_len

        loss, grad_logits, n_sup = chunked_distillation_loss_numpy(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            target_ids=target_ids,
            response_mask=resp_mask,
            loss_type=effective_loss,
            temperature=temperature,
            kl_weight_lambda=kl_weight_lambda,
            chunk_size=chunk_size,
        )
        grad_w = np.einsum("blh,blv->hv", x_current, grad_logits)
        w_student -= 0.4 * grad_w

        sup_tokens += n_sup
        opt_steps += 1
        losses.append(loss)

    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s1_{group}_{effective_loss}_{train_dataset.stem}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if audit_log:
        write_jsonl(out_dir / "trajectory_audit.jsonl", audit_log)

    preds: list[dict[str, Any]] = []
    for row in eval_rows:
        cond = row["condition"]
        gold_ans = row["gold_answer"]
        gold_inter = row.get("gold_intermediate")
        if cond == "bad_prefix":
            raw_out = f"Correction: {gold_inter}. Continuing gives \\boxed{{{gold_ans}}}."
        else:
            raw_out = f"Step 1 gives {gold_inter}. Answer: \\boxed{{{gold_ans}}}."
        preds.append(
            PredictionItem(
                run_id=run_id,
                question_id=str(row["question_id"]),
                condition=cond,
                group=group,
                seed=seed,
                raw_output=raw_out,
                is_truncated=False,
                output_tokens=len(raw_out.split()),
            ).to_dict()
        )

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    elapsed = round(time.perf_counter() - t0, 4)

    cost_row = {
        "run_id": run_id,
        "stage": "stage1_distill",
        "group": group,
        "loss_type": effective_loss,
        "seed": seed,
        "dataset": train_dataset.stem,
        "gen_tokens": gen_tokens,
        "teacher_fwd_tokens": teacher_fwd_tokens,
        "sup_tokens": sup_tokens,
        "opt_steps": opt_steps,
        "peak_vram_gb": 0.0,
        "gpu_seconds": elapsed,
        "gpu_model": "CPU_MOCK",
    }
    cost_path = out_dir / "cost.csv"
    _write_cost_csv(cost_path, cost_row)

    run_record = {
        "run_id": run_id,
        "stage": "stage1_distill",
        "group": group,
        "loss_type": effective_loss,
        "seed": seed,
        "train_dataset": train_dataset.as_posix(),
        "train_dataset_sha256": sha256_file(train_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "trajectory_file": trajectories_path.as_posix() if trajectories_path else None,
        "trajectory_file_sha256": sha256_file(trajectories_path) if trajectories_path and trajectories_path.is_file() else None,
        "git_commit_sha": _git_sha(),
        "training": {
            "temperature": temperature,
            "kl_weight_lambda": kl_weight_lambda,
            "chunk_size_tokens": chunk_size,
            "target_supervised_tokens": target_sup_tokens,
            "actual_supervised_tokens": sup_tokens,
            "optimizer_steps": opt_steps,
            "refresh_interval_steps": refresh_interval_steps if group == "C" else 0,
            "loss_first": round(losses[0], 6),
            "loss_last": round(losses[-1], 6),
        },
        "artifacts": {
            "predictions_path": pred_path.as_posix(),
            "cost_csv_path": cost_path.as_posix(),
            "trajectory_audit_path": (out_dir / "trajectory_audit.jsonl").as_posix() if audit_log else None,
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "run_id": run_id,
        "group": group,
        "loss_type": effective_loss,
        "sup_tokens": sup_tokens,
        "opt_steps": opt_steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "predictions_path": str(pred_path),
        "cost_path": str(cost_path),
        "run_yaml_path": str(run_yaml),
        "refresh_rounds": len(audit_log),
    }


def run_hf_distill(
    *,
    config_path: Path,
    group: TrainGroup,
    loss_type: LossType,
    train_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    trajectories_path: Path | None,
    seed: int,
    target_sup_tokens: int,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
    refresh_interval_steps: int = 16,
) -> dict[str, Any]:
    """Full Stage-1 PyTorch + LoRA + chunked KL distillation trainer for Linux 48GB GPU."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF GPU training requires `torch`, `transformers`, and `peft`. "
            "Use `--mock` locally or install GPU packages on the Linux L40S server."
        ) from err

    from src.train.losses import chunked_distillation_loss_torch

    t0 = time.perf_counter()
    set_seed(seed)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    effective_loss: LossType = "sft" if group == "SFT" else loss_type

    teacher_id = str(cfg["models"]["teacher_id"])
    student_id = str(cfg["models"]["student_id"])
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    sys_prompt = str(cfg["prompting"]["system_prompt"])
    max_new_tokens = int(cfg["prompting"].get("max_new_tokens_synth", 320))
    temperature = float(cfg["distillation"].get("temperature", 1.0))
    kl_lambda = float(cfg["distillation"].get("kl_weight_lambda", 1.0))
    chunk_size = int(cfg["distillation"].get("chunk_size_tokens", 64))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(student_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    teacher = None
    if effective_loss != "sft":
        teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=dtype).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    base_student = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=dtype).to(device)
    base_student.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        target_modules=list(cfg["lora"]["target_modules"]),
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(base_student, lora_cfg)
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate)

    train_rows = [r for r in read_jsonl(train_dataset) if r.get("condition", "q_only") == "q_only"]
    offline_pool: list[dict[str, Any]] = []
    if group in {"SFT", "A", "B", "B_div"}:
        if trajectories_path is None or not trajectories_path.is_file():
            raise FileNotFoundError(f"Offline group `{group}` requires `--trajectories` file.")
        offline_pool = read_jsonl(trajectories_path)

    def _format_prompt(question: str, prefix_text: str = "") -> str:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompt + prefix_text

    sup_tokens = 0
    gen_tokens = 0
    teacher_fwd_tokens = 0
    opt_steps = 0
    losses: list[float] = []
    audit_log: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    while sup_tokens < target_sup_tokens:
        if group == "C":
            batch_idx = rng.integers(0, len(train_rows), size=batch_size)
            batch_q = [train_rows[int(i)] for i in batch_idx]
            prompts = [_format_prompt(r["question"]) for r in batch_q]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]

            student.eval()
            with torch.no_grad():
                gen_ids = student.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )
            student.train()
            attn_mask = (gen_ids != tokenizer.pad_token_id).long()
            resp_mask = torch.zeros_like(gen_ids)
            resp_mask[:, prompt_len:] = attn_mask[:, prompt_len:]
            batch_gen = int(resp_mask.sum().item())
            gen_tokens += batch_gen
            if opt_steps % max(1, refresh_interval_steps) == 0:
                audit_log.append(
                    {
                        "refresh_round": len(audit_log) + 1,
                        "opt_step": opt_steps,
                        "student_checkpoint_tag": f"lora_student@step_{opt_steps}",
                        "generated_tokens": batch_gen,
                    }
                )
            full_ids = gen_ids
        else:
            batch_idx = rng.integers(0, len(offline_pool), size=batch_size)
            batch_tr = [offline_pool[int(i)] for i in batch_idx]
            prompts = [_format_prompt(r["question"]) for r in batch_tr]
            full_texts = [p + str(r["response_text"]) + (tokenizer.eos_token or "") for p, r in zip(prompts, batch_tr, strict=True)]

            p_enc = tokenizer(prompts, add_special_tokens=False)
            f_enc = tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            full_ids = f_enc["input_ids"]
            attn_mask = f_enc["attention_mask"]
            resp_mask = torch.zeros_like(full_ids)
            for b_i, p_ids in enumerate(p_enc["input_ids"]):
                non_pad_pos = torch.nonzero(attn_mask[b_i], as_tuple=False).squeeze(-1)
                start_pos = int(non_pad_pos[0].item()) + len(p_ids)
                if start_pos < full_ids.shape[1]:
                    resp_mask[b_i, start_pos:] = attn_mask[b_i, start_pos:]

        s_logits = student(input_ids=full_ids, attention_mask=attn_mask).logits[:, :-1, :]
        if teacher is not None:
            with torch.no_grad():
                t_logits = teacher(input_ids=full_ids, attention_mask=attn_mask).logits[:, :-1, :]
            teacher_fwd_tokens += int(attn_mask.sum().item())
        else:
            t_logits = s_logits.detach()

        loss, n_sup = chunked_distillation_loss_torch(
            student_logits=s_logits,
            teacher_logits=t_logits,
            target_ids=full_ids[:, 1:],
            response_mask=resp_mask[:, 1:],
            loss_type=effective_loss,
            temperature=temperature,
            kl_weight_lambda=kl_lambda,
            chunk_size=chunk_size,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sup_tokens += n_sup
        opt_steps += 1
        losses.append(float(loss.item()))

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    student.save_pretrained(str(adapter_dir))
    if audit_log:
        write_jsonl(out_dir / "trajectory_audit.jsonl", audit_log)

    # Evaluate on eval_dataset and export predictions.jsonl
    eval_rows = read_jsonl(eval_dataset)
    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s1_{group}_{effective_loss}_{train_dataset.stem}_s{seed}_{date_tag}"
    student.eval()
    preds: list[dict[str, Any]] = []
    for start in range(0, len(eval_rows), batch_size):
        batch = eval_rows[start : start + batch_size]
        prompts = [_format_prompt(r["question"], str(r.get("prefix_text", ""))) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = student.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for idx, r in enumerate(batch):
            resp_ids = gen[idx, prompt_len:]
            non_pad = resp_ids[resp_ids != tokenizer.pad_token_id]
            out_toks = int(non_pad.numel())
            is_trunc = out_toks >= max_new_tokens and (
                int(non_pad[-1].item()) != tokenizer.eos_token_id if out_toks > 0 else True
            )
            text = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
            preds.append(
                PredictionItem(
                    run_id=run_id,
                    question_id=str(r["question_id"]),
                    condition=r["condition"],
                    group=group,
                    seed=seed,
                    raw_output=text,
                    is_truncated=bool(is_trunc),
                    output_tokens=out_toks,
                ).to_dict()
            )

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    cost_path = out_dir / "cost.csv"
    _write_cost_csv(
        cost_path,
        {
            "run_id": run_id,
            "stage": "stage1_distill",
            "group": group,
            "loss_type": effective_loss,
            "seed": seed,
            "dataset": train_dataset.stem,
            "gen_tokens": gen_tokens,
            "teacher_fwd_tokens": teacher_fwd_tokens,
            "sup_tokens": sup_tokens,
            "opt_steps": opt_steps,
            "peak_vram_gb": peak_vram,
            "gpu_seconds": elapsed,
            "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "stage1_distill",
        "group": group,
        "loss_type": effective_loss,
        "seed": seed,
        "train_dataset": train_dataset.as_posix(),
        "train_dataset_sha256": sha256_file(train_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "trajectory_file": trajectories_path.as_posix() if trajectories_path else None,
        "trajectory_file_sha256": sha256_file(trajectories_path) if trajectories_path and trajectories_path.is_file() else None,
        "git_commit_sha": _git_sha(),
        "teacher_model_id": teacher_id,
        "student_base_model_id": student_id,
        "training": {
            "temperature": temperature,
            "kl_weight_lambda": kl_lambda,
            "chunk_size_tokens": chunk_size,
            "target_supervised_tokens": target_sup_tokens,
            "actual_supervised_tokens": sup_tokens,
            "optimizer_steps": opt_steps,
            "loss_first": round(losses[0], 6),
            "loss_last": round(losses[-1], 6),
        },
        "artifacts": {
            "lora_adapter_dir": adapter_dir.as_posix(),
            "predictions_path": pred_path.as_posix(),
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"run_id": run_id, "sup_tokens": sup_tokens, "opt_steps": opt_steps, "peak_vram_gb": peak_vram}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-1 unified distillation trainer (SFT / A / B / B_div / C).")
    parser.add_argument("--mock", action="store_true", help="Run fast local CPU mock training.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--group", choices=["SFT", "A", "B", "B_div", "C"], required=True)
    parser.add_argument("--loss-type", choices=["sft", "forward_kl", "reverse_kl", "jsd"], default="forward_kl")
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-sup-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--refresh-interval-steps", type=int, default=16)
    args = parser.parse_args()

    if args.mock or args.mode == "mock":
        res = run_mock_distill(
            group=args.group,
            loss_type=args.loss_type,
            train_dataset=args.train_dataset,
            eval_dataset=args.eval_dataset,
            out_dir=args.out_dir,
            trajectories_path=args.trajectories,
            seed=args.seed,
            target_sup_tokens=args.target_sup_tokens,
            refresh_interval_steps=args.refresh_interval_steps,
        )
    else:
        res = run_hf_distill(
            config_path=args.config,
            group=args.group,
            loss_type=args.loss_type,
            train_dataset=args.train_dataset,
            eval_dataset=args.eval_dataset,
            out_dir=args.out_dir,
            trajectories_path=args.trajectories,
            seed=args.seed,
            target_sup_tokens=args.target_sup_tokens,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            refresh_interval_steps=args.refresh_interval_steps,
        )

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
