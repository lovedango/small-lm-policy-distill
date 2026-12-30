"""Offline trajectory generator for Routes A (teacher), SFT, B (student k=1), and B_div (k=K).

Upgrades from 5-agent pre-GPU audit:
- Supports `--filter-from <traj_A.jsonl>` to derive SFT trajectories on CPU in 0.1s (saves 2-3 GPU-h).
- Saves exact `response_token_ids` (no `.strip()` BPE boundary drift, dual-EOS aware truncation).
- Records `attempted_gen_tokens`, `kept_gen_tokens`, `gpu_seconds`, and `peak_vram_gb` in both
  `.meta.json` and companion `.cost.csv` so offline generation cost enters the Pareto frontier.
- Explicitly locks `repetition_penalty=1.0`, `top_k=0`, `use_cache=True`, `attn_implementation="sdpa"`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.common.prompting import extract_eos_token_ids, format_chat_prompt, trim_generated_ids
from src.common.revisions import REVISIONS
from src.common.seed import set_seed
from src.eval.score import strict_final_answer_reward


def _write_traj_cost_csv(path: Path, row: dict[str, Any]) -> None:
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


def filter_trajectories_cpu(
    source_path: Path,
    out_path: Path,
    *,
    group: str = "SFT",
) -> dict[str, Any]:
    """Derive rejection-filtered SFT trajectories on CPU from existing Route A file (0 GPU cost)."""
    t0 = time.perf_counter()
    source_rows = read_jsonl(source_path)
    source_meta_path = source_path.with_suffix(".meta.json")
    source_meta = json.loads(source_meta_path.read_text(encoding="utf-8")) if source_meta_path.is_file() else {}

    kept: list[dict[str, Any]] = []
    attempted_tokens = 0
    kept_tokens = 0
    for row in source_rows:
        out_toks = int(row.get("output_tokens", 0))
        attempted_tokens += out_toks
        is_trunc = bool(row.get("is_truncated", False))
        if strict_final_answer_reward(str(row["response_text"]), row["gold_answer"], is_truncated=is_trunc) >= 1.0:
            copied = dict(row)
            copied["source_group"] = group
            kept.append(copied)
            kept_tokens += out_toks

    written = write_jsonl(out_path, kept)
    # Carry forward original teacher generation GPU time so SFT Pareto cost stays honest
    inherited_gpu_s = float(source_meta.get("gpu_seconds", 0.0))
    elapsed = round(inherited_gpu_s + (time.perf_counter() - t0), 4)
    meta = {
        "group": group,
        "derived_from": source_path.as_posix(),
        "dataset_sha256": source_meta.get("dataset_sha256"),
        "derived_from_sha256": sha256_file(source_path),
        "source_model_id": source_meta.get("source_model_id", "teacher"),
        "source_checkpoint_tag": source_meta.get("source_checkpoint_tag", "teacher@step0_frozen"),
        "num_samples_per_question": source_meta.get("num_samples_per_question", 1),
        "filter_correct": True,
        "seed": source_meta.get("seed", 42),
        "attempted_trajectories": len(source_rows),
        "num_trajectories": len(kept),
        "attempted_gen_tokens": int(source_meta.get("attempted_gen_tokens", attempted_tokens)),
        "kept_gen_tokens": kept_tokens,
        "peak_vram_gb": float(source_meta.get("peak_vram_gb", 0.0)),
        "gpu_seconds": elapsed,
        "trajectory_file_sha256": sha256_file(written),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    written.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_traj_cost_csv(
        written.with_suffix(".cost.csv"),
        {
            "run_id": f"gen_{group}_{written.stem}",
            "stage": "stage1_offline_gen",
            "group": group,
            "loss_type": "offline_gen",
            "seed": meta["seed"],
            "dataset": source_path.stem,
            "gen_tokens": meta["attempted_gen_tokens"],
            "teacher_fwd_tokens": 0,
            "sup_tokens": 0,
            "opt_steps": 0,
            "peak_vram_gb": meta["peak_vram_gb"],
            "gpu_seconds": elapsed,
            "gpu_model": source_meta.get("gpu_model", "CPU_FILTER_INHERITED"),
        },
    )
    return meta


def generate_mock_trajectories(
    dataset_path: Path,
    out_path: Path,
    *,
    group: str = "B_div",
    num_samples: int = 4,
    seed: int = 42,
    filter_correct: bool = False,
) -> dict[str, Any]:
    """Generate deterministic mock offline trajectories for local CPU testing."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = random.Random(seed)
    rows = read_jsonl(dataset_path)
    source_model = "mock-teacher-7b" if group in {"A", "SFT"} else "mock-student-1.5b"

    trajectories: list[dict[str, Any]] = []
    attempted_trajs = 0
    attempted_tokens = 0
    kept_tokens = 0

    for row in rows:
        if row.get("condition", "q_only") != "q_only":
            continue
        qid = str(row["question_id"])
        gold_ans = row["gold_answer"]
        gold_inter = row.get("gold_intermediate", 0)
        for k in range(num_samples):
            attempted_trajs += 1
            is_right = (group in {"A", "SFT"}) or (rng.random() < 0.6)
            if is_right:
                resp = f"Step 1: intermediate = {gold_inter} (sample {k}). Final answer: \\boxed{{{gold_ans}}}."
            else:
                wrong_val = int(gold_inter) + rng.choice([-2, -1, 1, 2]) if isinstance(gold_inter, int) else 0
                wrong_ans = int(gold_ans) + rng.choice([-3, 3]) if isinstance(gold_ans, int) else 0
                resp = f"Step 1: intermediate = {wrong_val} (sample {k}). Final answer: \\boxed{{{wrong_ans}}}."

            tok_ids = [10 + (idx % 40) for idx in range(len(resp.split()))] + [2]  # ends with mock EOS=2
            out_toks = len(tok_ids)
            attempted_tokens += out_toks

            if filter_correct and strict_final_answer_reward(resp, gold_ans, is_truncated=False) < 1.0:
                continue

            kept_tokens += out_toks
            trajectories.append(
                {
                    "question_id": qid,
                    "template_id": row["template_id"],
                    "question": row["question"],
                    "gold_answer": gold_ans,
                    "traj_idx": k,
                    "source_group": group,
                    "source_model_id": source_model,
                    "source_checkpoint_tag": f"{source_model}@step0_frozen",
                    "training_step": 0,
                    "response_text": resp,
                    "response_token_ids": tok_ids,
                    "output_tokens": out_toks,
                    "is_truncated": False,
                }
            )

    written = write_jsonl(out_path, trajectories)
    elapsed = round(time.perf_counter() - t0, 4)
    meta = {
        "group": group,
        "source_model_id": source_model,
        "source_checkpoint_tag": f"{source_model}@step0_frozen",
        "num_samples_per_question": num_samples,
        "filter_correct": filter_correct,
        "seed": seed,
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": sha256_file(dataset_path),
        "attempted_trajectories": attempted_trajs,
        "num_trajectories": len(trajectories),
        "attempted_gen_tokens": attempted_tokens,
        "kept_gen_tokens": kept_tokens,
        "peak_vram_gb": 0.0,
        "gpu_seconds": elapsed,
        "gpu_model": "CPU_MOCK",
        "trajectory_file_sha256": sha256_file(written),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    written.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_traj_cost_csv(
        written.with_suffix(".cost.csv"),
        {
            "run_id": f"gen_{group}_{written.stem}",
            "stage": "stage1_offline_gen",
            "group": group,
            "loss_type": "offline_gen",
            "seed": seed,
            "dataset": dataset_path.stem,
            "gen_tokens": attempted_tokens,
            "teacher_fwd_tokens": 0,
            "sup_tokens": 0,
            "opt_steps": 0,
            "peak_vram_gb": 0.0,
            "gpu_seconds": elapsed,
            "gpu_model": "CPU_MOCK",
        },
    )
    return meta


def generate_hf_trajectories(
    config_path: Path,
    dataset_path: Path,
    out_path: Path,
    *,
    group: str,
    num_samples: int,
    seed: int,
    batch_size: int | None = None,
    temperature: float | None = None,
    max_new_tokens: int | None = None,
    filter_correct: bool = False,
) -> dict[str, Any]:
    """Generate offline trajectories using HuggingFace CausalLM on Linux 48GB GPU."""
    try:
        import torch
        from tqdm import tqdm
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF trajectory generation requires `torch`, `transformers`, and `tqdm`. "
            "Use `--mock` on local CPU, or run on the Linux GPU server."
        ) from err

    set_seed(seed)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    is_teacher = group in {"A", "SFT"}
    model_id = str(cfg["models"]["teacher_id"] if is_teacher else cfg["models"]["student_id"])
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    attn_impl = str(cfg["models"].get("attn_implementation", "sdpa"))
    sys_prompt = str(cfg["prompting"]["system_prompt"])
    prefix_mode = cfg["prompting"].get("prefix_mode", "assistant_prefill")
    eff_max_new = max_new_tokens or int(cfg["prompting"].get("max_new_tokens_synth", 320))
    eff_temp = temperature if temperature is not None else float(cfg["prompting"].get("sampling_temperature", 0.7))
    top_p = float(cfg["prompting"].get("sampling_top_p", 0.95))
    rep_pen = float(cfg["prompting"].get("repetition_penalty", 1.0))
    eff_bs = batch_size or int(
        cfg["distillation"].get("teacher_eval_batch_size", 32) if is_teacher else cfg["distillation"].get("eval_batch_size", 64)
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=REVISIONS.get(model_id))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=REVISIONS.get(model_id),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
    ).to(device).eval()
    model.config.use_cache = True
    eos_ids = extract_eos_token_ids(tokenizer, model)
    model.generation_config.suppress_tokens = list(range(len(tokenizer), model.config.vocab_size)) or None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    rows = [r for r in read_jsonl(dataset_path) if r.get("condition", "q_only") == "q_only"]
    if not rows:
        raise ValueError(f"No `q_only` rows found in {dataset_path}")

    trajectories: list[dict[str, Any]] = []
    attempted_trajs = 0
    attempted_tokens = 0
    kept_tokens = 0

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": eff_max_new,
        "repetition_penalty": rep_pen,
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": True,
    }
    if eff_temp > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": eff_temp, "top_p": top_p, "top_k": 0})
    else:
        gen_kwargs.update({"do_sample": False, "temperature": None, "top_p": None, "top_k": None})

    total_batches = num_samples * ((len(rows) + eff_bs - 1) // eff_bs)
    pbar = tqdm(total=total_batches, desc=f"Gen {group} ({Path(model_id).name})")

    for k in range(num_samples):
        for start in range(0, len(rows), eff_bs):
            batch = rows[start : start + eff_bs]
            prompts = [
                format_chat_prompt(
                    tokenizer,
                    system_prompt=sys_prompt,
                    question=str(r["question"]),
                    prefix_text="",
                    prefix_mode=prefix_mode,
                )
                for r in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=False).to(device)
            prompt_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                gen = model.generate(**enc, **gen_kwargs)

            for idx, r in enumerate(batch):
                attempted_trajs += 1
                raw_resp_ids = gen[idx, prompt_len:].tolist()
                trimmed_ids, is_trunc = trim_generated_ids(
                    raw_resp_ids,
                    eos_ids=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=eff_max_new,
                )
                out_toks = len(trimmed_ids)
                attempted_tokens += out_toks
                resp_text = tokenizer.decode(trimmed_ids, skip_special_tokens=True)

                if filter_correct and strict_final_answer_reward(resp_text, r["gold_answer"], is_truncated=is_trunc) < 1.0:
                    continue

                kept_tokens += out_toks
                trajectories.append(
                    {
                        "question_id": str(r["question_id"]),
                        "template_id": r["template_id"],
                        "question": r["question"],
                        "gold_answer": r["gold_answer"],
                        "traj_idx": k,
                        "source_group": group,
                        "source_model_id": model_id,
                        "source_checkpoint_tag": f"{model_id}@step0_frozen",
                        "training_step": 0,
                        "response_text": resp_text,
                        "response_token_ids": trimmed_ids,
                        "output_tokens": out_toks,
                        "is_truncated": bool(is_trunc),
                    }
                )
            pbar.update(1)
    pbar.close()

    written = write_jsonl(out_path, trajectories)
    elapsed = round(time.perf_counter() - t0, 3)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    meta = {
        "group": group,
        "source_model_id": model_id,
        "source_checkpoint_tag": f"{model_id}@step0_frozen",
        "num_samples_per_question": num_samples,
        "filter_correct": filter_correct,
        "seed": seed,
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": sha256_file(dataset_path),
        "attempted_trajectories": attempted_trajs,
        "num_trajectories": len(trajectories),
        "attempted_gen_tokens": attempted_tokens,
        "kept_gen_tokens": kept_tokens,
        "peak_vram_gb": peak_vram,
        "gpu_seconds": elapsed,
        "gpu_model": gpu_model,
        "trajectory_file_sha256": sha256_file(written),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    written.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_traj_cost_csv(
        written.with_suffix(".cost.csv"),
        {
            "run_id": f"gen_{group}_{written.stem}",
            "stage": "stage1_offline_gen",
            "group": group,
            "loss_type": "offline_gen",
            "seed": seed,
            "dataset": dataset_path.stem,
            "gen_tokens": attempted_tokens,
            "teacher_fwd_tokens": 0,
            "sup_tokens": 0,
            "opt_steps": 0,
            "peak_vram_gb": peak_vram,
            "gpu_seconds": elapsed,
            "gpu_model": gpu_model,
        },
    )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate offline trajectories for A, SFT, B, or B_div.")
    parser.add_argument("--mock", action="store_true", help="Run offline mock generator on CPU.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--group", choices=["SFT", "A", "B", "B_div"], required=True)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--filter-from", type=Path, default=None, help="CPU-filter SFT directly from an existing traj_A.jsonl.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--filter-correct", action="store_true", help="Keep only exact-answer trajectories (for SFT).")
    args = parser.parse_args()

    if args.filter_from is not None:
        meta = filter_trajectories_cpu(args.filter_from, args.out, group=args.group)
    elif args.mock or args.mode == "mock":
        if args.dataset is None:
            raise ValueError("--dataset is required unless --filter-from is provided.")
        meta = generate_mock_trajectories(
            args.dataset,
            args.out,
            group=args.group,
            num_samples=args.num_samples,
            seed=args.seed,
            filter_correct=args.filter_correct,
        )
    else:
        if args.dataset is None:
            raise ValueError("--dataset is required unless --filter-from is provided.")
        meta = generate_hf_trajectories(
            args.config,
            args.dataset,
            args.out,
            group=args.group,
            num_samples=args.num_samples,
            seed=args.seed,
            batch_size=args.batch_size,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            filter_correct=args.filter_correct,
        )

    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
