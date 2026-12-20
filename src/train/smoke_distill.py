"""End-to-end Stage-0 smoke runner for distillation pipeline (Primary Owner: 乙).

Executes all 4 mandatory Stage-0 handoff steps:
    1. Generate batch of trajectories
    2. Score with frozen teacher next-token distribution
    3. Update student via masked chunked KL loss
    4. Export schema-valid `predictions.jsonl`, `cost.csv`, and `run.yaml`

Usage:
    # Local CPU 2-second verification (no GPU required):
    python -m src.train.smoke_distill --mock --dataset data/samples/sample_12.jsonl --out-dir outputs/smoke_mock

    # Cloud Linux GPU run (requires torch + transformers + peft):
    python -m src.train.smoke_distill --mode hf --config configs/base.yaml --dataset data/samples/sample_12.jsonl --out-dir outputs/smoke_hf
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.common.schemas import PredictionItem
from src.common.seed import set_seed
from src.train.losses import LossType, chunked_distillation_loss_numpy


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
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed)

    dataset_rows = read_jsonl(dataset_path)
    if not dataset_rows:
        raise ValueError(f"Empty dataset: {dataset_path}")

    # Step 1-3: Tiny trainable linear student policy matching a frozen teacher distribution
    batch_size = min(len(dataset_rows), 4)
    seq_len = 24
    vocab_size = 64
    hidden_dim = 16

    x_embed = rng.normal(0.0, 1.0, size=(batch_size, seq_len, hidden_dim))
    w_teacher = rng.normal(0.0, 0.8, size=(hidden_dim, vocab_size))
    w_student = rng.normal(0.0, 0.8, size=(hidden_dim, vocab_size))
    teacher_logits = x_embed @ w_teacher
    target_ids = np.argmax(teacher_logits, axis=-1)

    # Mask: first 8 tokens are prompt/prefix (mask=0), remaining 16 tokens are assistant response (mask=1)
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
        # Exact matrix gradient dL/dW = X^T @ dL/dLogits
        grad_w = np.einsum("blh,blv->hv", x_embed, grad_logits)
        w_student -= lr * grad_w

    # Step 4: Export schema-valid predictions.jsonl, cost.csv, and run.yaml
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


def run_hf_smoke(config_path: Path, dataset_path: Path, out_dir: Path, seed: int) -> dict[str, Any]:
    """Real GPU single-batch smoke test on HuggingFace Qwen2.5 + PEFT LoRA (Linux 48GB GPU)."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF GPU mode requires `torch`, `transformers`, and `peft`. "
            "Run with `--mock` on local CPU, or install GPU packages on the Linux server."
        ) from err

    from src.train.losses import chunked_distillation_loss_torch

    t0 = time.perf_counter()
    set_seed(seed)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    teacher_id = cfg["models"]["teacher_id"]
    student_id = cfg["models"]["student_id"]
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(student_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=dtype).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    base_student = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=dtype).to(device)
    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        target_modules=list(cfg["lora"]["target_modules"]),
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(base_student, lora_cfg)
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-5)

    rows = read_jsonl(dataset_path)[:2]
    sys_prompt = cfg["prompting"]["system_prompt"]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["question"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        + str(r.get("prefix_text", ""))
        for r in rows
    ]

    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    prompt_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        gen_ids = student.generate(
            **enc,
            max_new_tokens=64,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.pad_token_id,
        )

    attn_mask = (gen_ids != tokenizer.pad_token_id).long()
    resp_mask = torch.zeros_like(gen_ids)
    resp_mask[:, prompt_len:] = attn_mask[:, prompt_len:]

    with torch.no_grad():
        t_logits = teacher(input_ids=gen_ids, attention_mask=attn_mask).logits[:, :-1, :]
    s_logits = student(input_ids=gen_ids, attention_mask=attn_mask).logits[:, :-1, :]

    loss, n_sup = chunked_distillation_loss_torch(
        student_logits=s_logits,
        teacher_logits=t_logits,
        target_ids=gen_ids[:, 1:],
        response_mask=resp_mask[:, 1:],
        loss_type=cfg["distillation"]["loss_type"],
        temperature=float(cfg["distillation"]["temperature"]),
        kl_weight_lambda=float(cfg["distillation"]["kl_weight_lambda"]),
        chunk_size=int(cfg["distillation"]["chunk_size_tokens"]),
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    elapsed = round(time.perf_counter() - t0, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"s0_hf_C_{cfg['distillation']['loss_type']}_s{seed}_{datetime.now().strftime('%Y%m%d')}"
    _write_cost_csv(
        out_dir / "cost.csv",
        {
            "run_id": run_id,
            "stage": "stage0_smoke_hf",
            "group": "C",
            "loss_type": cfg["distillation"]["loss_type"],
            "seed": seed,
            "dataset": dataset_path.stem,
            "gen_tokens": int(resp_mask.sum().item()),
            "teacher_fwd_tokens": int(attn_mask.sum().item()),
            "sup_tokens": n_sup,
            "opt_steps": 1,
            "peak_vram_gb": peak_vram,
            "gpu_seconds": elapsed,
            "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
    )
    return {"run_id": run_id, "loss": float(loss.item()), "peak_vram_gb": peak_vram, "sup_tokens": n_sup}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-0 end-to-end distillation smoke runner.")
    parser.add_argument("--mock", action="store_true", help="Run fast local CPU mock smoke pipeline.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--dataset", type=Path, default=Path("data/samples/sample_12.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/smoke_mock"))
    parser.add_argument("--group", type=str, default="C")
    parser.add_argument("--loss-type", choices=["sft", "forward_kl", "reverse_kl", "jsd"], default="forward_kl")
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
        )
    else:
        res = run_hf_smoke(args.config, args.dataset, args.out_dir, seed=args.seed)

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
