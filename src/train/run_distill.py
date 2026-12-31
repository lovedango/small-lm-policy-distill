"""Unified Stage-1 Distillation Trainer for SFT / A / B / B_div / C (Primary Owner: 乙).

Hardened per 5-agent pre-GPU audit:
- True hidden-state chunked KL over `active_vocab_size` (handles Qwen2.5 152,064 vs 151,936).
- PEFT + gradient_checkpointing (`use_reentrant=False`, `enable_input_require_grads`, `use_cache` toggle).
- Exact token-ID concatenation & right-padding (zero BPE boundary drift; never appends EOS to truncated rows).
- True periodic rollout buffer for Group C (`refresh_interval_steps` refreshes `refresh_interval_steps * bs`).
- Epoch-shuffled sampling without replacement, gradient clipping, cosine warmup schedule.
- Merges offline generation cost from `.meta.json`, frees teacher before `eval_batch_size=64` eval,
  auto-scores (`scored.jsonl`, `summary.json`), and exports unique `<run_id>.yaml`.
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from src.common.io_utils import ensure_new_run, read_jsonl, sha256_file, training_rows, write_jsonl
from src.common.prompting import extract_eos_token_ids, format_chat_prompt, trim_generated_ids
from src.common.revisions import REVISIONS
from src.common.schemas import PredictionItem
from src.common.seed import set_seed
from src.eval.score import score_files, strict_final_answer_reward
from src.train.generate_trajectories import generation_protocol, load_trajectory_metadata
from src.train.losses import (
    LossType,
    chunked_distillation_loss_numpy,
    hidden_chunked_distillation_backward_torch,
)
from src.train.verify_vocab import HFTokenizerWrapper, audit_tokenizers, configure_generation_vocab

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


class _EpochSampler:
    """Deterministic shuffled sampler without replacement across epochs."""

    def __init__(self, n_items: int, seed: int) -> None:
        if n_items <= 0:
            raise ValueError("Cannot create EpochSampler with 0 items.")
        self._n = n_items
        self._rng = np.random.default_rng(seed)
        self._order: list[int] = []

    def next_batch(self, batch_size: int) -> list[int]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        out: list[int] = []
        while len(out) < batch_size:
            if not self._order:
                self._order = self._rng.permutation(self._n).tolist()
            need = batch_size - len(out)
            out.extend(self._order[:need])
            del self._order[:need]
        return out


def _pack_right_padded_batch(
    pairs: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    max_length: int = 1024,
) -> tuple[Any, Any, Any]:
    """Concatenate (prompt_ids, resp_ids) with exact response mask and clean right-padding."""
    import torch

    seqs: list[list[int]] = []
    masks: list[list[int]] = []
    for p_ids, r_ids in pairs:
        if not p_ids or not r_ids or len(p_ids) + len(r_ids) > max_length:
            raise ValueError(f"Empty or oversized prompt/response: {len(p_ids)}+{len(r_ids)}, limit {max_length}")
        seqs.append(p_ids + r_ids)
        masks.append([0] * len(p_ids) + [1] * len(r_ids))

    max_len = max(len(s) for s in seqs)
    bs = len(seqs)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    resp_mask_t = torch.zeros((bs, max_len), dtype=torch.long)

    for i, (seq, rmask) in enumerate(zip(seqs, masks, strict=True)):
        seq_len = len(seq)
        input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :seq_len] = 1
        resp_mask_t[i, :seq_len] = torch.tensor(rmask, dtype=torch.long)

    return input_ids, attn_mask, resp_mask_t


def _load_offline_gen_cost(trajectories_path: Path | None, offline_pool: list[dict[str, Any]]) -> tuple[int, float, dict[str, Any]]:
    if trajectories_path is None:
        return 0, 0.0, {}
    meta = load_trajectory_metadata(trajectories_path, offline_pool)
    return int(meta["attempted_gen_tokens"]), float(meta["gpu_seconds"]), meta


def _validate_offline_rows(
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
    train_rows: list[dict[str, Any]],
    tokenizer: Any,
    eos_ids: set[int],
) -> None:
    """Do not retokenize partial responses or silently train on artificial pad tokens."""
    questions = {str(r["question_id"]): r for r in train_rows}
    k = meta["num_samples_per_question"]
    n_attempts = len(questions) * k
    if len(questions) != len(train_rows) or k <= 0 or n_attempts != meta["attempted_trajectories"]:
        raise ValueError("Duplicate training questions or incomplete trajectory coverage")
    if meta["group"] == "B_div" and k < 2:
        raise ValueError("B_div requires at least two samples per question")
    is_sft = meta["group"] == "SFT"
    if meta["filter_correct"] != is_sft:
        raise ValueError("Only SFT trajectories must be filtered")
    seen: set[tuple[str, int]] = set()
    active = len(tokenizer)
    limit = meta["generation"]["max_new_tokens"]
    for row in rows:
        key = (str(row["question_id"]), row["traj_idx"])
        question = questions.get(key[0])
        if (
            key in seen or not 0 <= key[1] < k or question is None
            or any(row[name] != question[name] for name in ("question", "gold_answer", "template_id"))
            or row["source_group"] != meta["group"] or row["source_model_id"] != meta["source_model_id"]
            or row["training_step"] != 0
        ):
            raise ValueError(f"Duplicate or mismatched offline trajectory: {key}")
        seen.add(key)
        ids = row["response_token_ids"]
        if not isinstance(ids, list) or not 0 < len(ids) <= limit or any(
            type(tok) is not int or not 0 <= tok < active for tok in ids
        ):
            raise ValueError(f"Invalid offline token IDs: {key}")
        trimmed, truncated = trim_generated_ids(
            ids, eos_ids=eos_ids, pad_token_id=tokenizer.pad_token_id, max_new_tokens=limit
        )
        if (
            trimmed != ids or truncated != row["is_truncated"] or (not truncated and ids[-1] not in eos_ids)
            or tokenizer.decode(ids, skip_special_tokens=True) != row["response_text"]
        ):
            raise ValueError(f"Offline EOS, padding, truncation or decoded text mismatch: {key}")
        if is_sft and not strict_final_answer_reward(row["response_text"], question["gold_answer"], is_truncated=truncated):
            raise ValueError(f"Incorrect or truncated response in SFT trajectories: {key}")


def _maybe_export_run_yaml(run_yaml_path: Path, run_id: str, export_dir: Path | None) -> None:
    if export_dir is None:
        return
    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / f"{run_id}.yaml"
    if target.parent != export_dir or target.name != f"{run_id}.yaml":
        raise ValueError("run_id must be a single filename component")
    contents = run_yaml_path.read_bytes()
    try:
        with target.open("xb") as f:
            f.write(contents)
    except FileExistsError:
        if target.read_bytes() != contents:
            raise


def run_mock_distill(
    *,
    group: TrainGroup,
    loss_type: LossType,
    train_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    trajectories_path: Path | None = None,
    export_config_dir: Path | None = None,
    seed: int = 42,
    target_sup_tokens: int = 256,
    temperature: float = 1.0,
    kl_weight_lambda: float = 1.0,
    chunk_size: int = 16,
    refresh_interval_steps: int = 2,
) -> dict[str, Any]:
    """Run deterministic CPU mock distillation for any Stage-1 route under exact token budget."""
    ensure_new_run(out_dir)
    if target_sup_tokens <= 0 or refresh_interval_steps <= 0:
        raise ValueError("target_sup_tokens and refresh_interval_steps must be > 0")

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

    x_fixed = rng.normal(0.0, 1.0, size=(batch_size, seq_len, hidden_dim))
    resp_mask = np.zeros((batch_size, seq_len), dtype=np.int32)
    resp_mask[:, prompt_len:] = 1

    sup_tokens = 0
    gen_tokens = 0
    offline_gen_seconds = 0.0
    teacher_fwd_tokens = 0
    opt_steps = 0
    losses: list[float] = []
    audit_log: list[dict[str, Any]] = []
    x_current = x_fixed

    if group in {"A", "SFT", "B", "B_div"}:
        if trajectories_path is not None and trajectories_path.is_file():
            pool = read_jsonl(trajectories_path)
            gen_tokens, offline_gen_seconds, _ = _load_offline_gen_cost(trajectories_path, pool)
        else:
            mult = 4 if group == "B_div" else 1
            gen_tokens += batch_size * (seq_len - prompt_len) * mult

    while sup_tokens < target_sup_tokens:
        if group == "C" and (opt_steps % max(1, refresh_interval_steps) == 0):
            x_current = rng.normal(0.0, 1.0, size=(batch_size, seq_len, hidden_dim))
            batch_gen = batch_size * (seq_len - prompt_len) * max(1, refresh_interval_steps)
            gen_tokens += batch_gen
            audit_log.append(
                {
                    "refresh_round": len(audit_log) + 1,
                    "opt_step": opt_steps,
                    "student_checkpoint_tag": f"mock_student@step_{opt_steps}",
                    "num_trajectories": batch_size * max(1, refresh_interval_steps),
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
            response_mask=resp_mask * (resp_mask.cumsum().reshape(resp_mask.shape) <= target_sup_tokens - sup_tokens),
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

    train_elapsed = round(time.perf_counter() - t0, 4)
    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s1_{group}_{effective_loss}_{train_dataset.stem}_{eval_dataset.stem}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if audit_log:
        write_jsonl(out_dir / "trajectory_audit.jsonl", audit_log)

    t_eval = time.perf_counter()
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
    _, summary = score_files(eval_dataset, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json")
    eval_elapsed = round(time.perf_counter() - t_eval, 4)

    total_train_gpu_s = round(train_elapsed + offline_gen_seconds, 4)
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
            "peak_vram_gb": 0.0,
            "gpu_seconds": total_train_gpu_s,
            "gpu_model": "CPU_MOCK",
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "stage1_distill",
        "group": group,
        "loss_type": effective_loss,
        "seed": seed,
        "dataset_version": train_dataset.parent.name,
        "train_dataset": train_dataset.as_posix(),
        "train_dataset_sha256": sha256_file(train_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "eval_dataset_sha256": sha256_file(eval_dataset),
        "git_commit_sha": _git_sha(),
        "teacher_model_id": "mock-teacher-7b",
        "student_base_model_id": "mock-student-1.5b",
        "init_checkpoint_path": "mock-student-1.5b",
        "prefix_mode": "assistant_prefill",
        "trajectory_protocol": {
            "source": "online_student" if group == "C" else ("teacher_offline" if group in {"A", "SFT"} else "initial_student_offline"),
            "refresh_interval_steps": refresh_interval_steps if group == "C" else 0,
            "trajectory_file": trajectories_path.as_posix() if trajectories_path else None,
            "trajectory_file_sha256": sha256_file(trajectories_path) if trajectories_path and trajectories_path.is_file() else None,
        },
        "training": {
            "temperature": temperature,
            "kl_weight_lambda": kl_weight_lambda,
            "chunk_size_tokens": chunk_size,
            "target_supervised_tokens": target_sup_tokens,
            "actual_supervised_tokens": sup_tokens,
            "optimizer_steps": opt_steps,
            "loss_first": round(losses[0], 6),
            "loss_last": round(losses[-1], 6),
            "train_gpu_seconds": train_elapsed,
            "offline_gen_gpu_seconds": offline_gen_seconds,
            "eval_gpu_seconds": eval_elapsed,
        },
        "eval_summary": summary,
        "artifacts": {
            "predictions_path": pred_path.as_posix(),
            "scored_path": (out_dir / "scored.jsonl").as_posix(),
            "summary_path": (out_dir / "summary.json").as_posix(),
            "cost_csv_path": cost_path.as_posix(),
            "trajectory_audit_path": (out_dir / "trajectory_audit.jsonl").as_posix() if audit_log else None,
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _maybe_export_run_yaml(run_yaml, run_id, export_config_dir)

    return {
        "run_id": run_id,
        "group": group,
        "loss_type": effective_loss,
        "sup_tokens": sup_tokens,
        "opt_steps": opt_steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "predictions_path": str(pred_path),
        "scored_path": str(out_dir / "scored.jsonl"),
        "cost_path": str(cost_path),
        "run_yaml_path": str(run_yaml),
        "refresh_rounds": len(audit_log),
    }


def _token_lr_scale(progress: float, warmup: float) -> float:
    """Cosine decay synchronized to supervised tokens, independent of response length."""
    if not 0 <= warmup < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if progress < warmup:
        return progress / warmup
    return 0.5 * (1 + math.cos(math.pi * (min(progress, 1.0) - warmup) / (1.0 - warmup)))


def run_hf_distill(
    *,
    config_path: Path,
    group: TrainGroup,
    loss_type: LossType,
    train_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    trajectories_path: Path | None,
    export_config_dir: Path | None,
    seed: int,
    target_sup_tokens: int | None,
    batch_size: int | None = None,
    eval_batch_size: int | None = None,
    gen_batch_size: int | None = None,
    learning_rate: float | None = None,
    temperature: float | None = None,
    kl_weight_lambda: float | None = None,
    refresh_interval_steps: int = 16,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Full Stage-1 PyTorch + LoRA + hidden-state chunked KL trainer for 48GB L40S GPU."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from tqdm import tqdm
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as err:
        raise RuntimeError(
            "HF GPU training requires `torch`, `transformers`, `peft`, and `tqdm`. "
            "Use `--mock` locally or install GPU packages on the Linux L40S server."
        ) from err

    ensure_new_run(out_dir)
    train_rows = training_rows(train_dataset, stage="train")
    set_seed(seed)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    effective_loss: LossType = "sft" if group == "SFT" else loss_type

    eff_target_tokens = int(target_sup_tokens if target_sup_tokens is not None else cfg["distillation"].get("target_supervised_tokens", 0))
    if eff_target_tokens <= 0:
        raise ValueError("target_supervised_tokens must be > 0 (pass --target-sup-tokens or set in configs/base.yaml).")

    teacher_id = str(cfg["models"]["teacher_id"])
    student_id = str(cfg["models"]["student_id"])
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    attn_impl = str(cfg["models"].get("attn_implementation", "sdpa"))
    eff_max_new = max_new_tokens if max_new_tokens is not None else int(cfg["prompting"].get("max_new_tokens_synth", 320))
    source_id = teacher_id if group in {"A", "SFT"} else student_id
    protocol = generation_protocol(cfg, source_id, eff_max_new)
    prefix_mode = protocol["prefix_mode"]
    rep_pen = protocol["repetition_penalty"]

    eff_temp = temperature if temperature is not None else float(cfg["distillation"].get("temperature", 1.0))
    eff_lambda = kl_weight_lambda if kl_weight_lambda is not None else float(cfg["distillation"].get("kl_weight_lambda", 1.0))
    chunk_size = int(cfg["distillation"].get("chunk_size_tokens", 64))
    eff_lr = learning_rate if learning_rate is not None else float(cfg["distillation"].get("learning_rate", 2e-5))
    warmup_ratio = float(cfg["distillation"].get("warmup_ratio", 0.05))
    max_grad_norm = float(cfg["distillation"].get("max_grad_norm", 1.0))
    weight_decay = float(cfg["distillation"].get("weight_decay", 0.01))
    eff_bs = batch_size if batch_size is not None else int(cfg["distillation"].get("batch_size", 4))
    eff_eval_bs = eval_batch_size if eval_batch_size is not None else int(cfg["distillation"].get("eval_batch_size", 64))
    eff_gen_bs = gen_batch_size if gen_batch_size is not None else int(cfg["distillation"].get("gen_batch_size", 32))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if min(eff_bs, eff_gen_bs, eff_eval_bs, eff_max_new, refresh_interval_steps, chunk_size) <= 0:
        raise ValueError("Batch sizes, token limits, refresh interval and chunk size must be positive")
    if not all(math.isfinite(v) and v > 0 for v in (eff_lr, max_grad_norm, eff_temp)):
        raise ValueError("Learning rate, max_grad_norm and loss temperature must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0 or not 0 <= warmup_ratio < 1 or not 0 <= eff_lambda <= 1:
        raise ValueError("Invalid weight_decay, warmup_ratio or kl_weight_lambda")
    if group == "C" and (trajectories_path is not None or protocol["temperature"] == 0):
        raise ValueError("Group C requires online stochastic sampling")
    if group != "SFT" and effective_loss == "sft":
        raise ValueError("Use --group SFT for the SFT objective")
    if not cfg["models"].get("verify_vocab_match", True):
        raise ValueError("Training requires teacher/student tokenizer verification, including SFT")
    rep = audit_tokenizers(HFTokenizerWrapper(teacher_id), HFTokenizerWrapper(student_id), teacher_id, student_id)
    if not rep.passed:
        raise RuntimeError(f"Teacher/student tokenizer audit failed: {rep.to_dict()}")

    tokenizer = AutoTokenizer.from_pretrained(student_id, revision=REVISIONS.get(student_id))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    teacher = None
    if effective_loss != "sft":
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_id, revision=REVISIONS.get(teacher_id),
            dtype=dtype,
            low_cpu_mem_usage=True,
            attn_implementation=attn_impl,
        ).to(device).eval()
        teacher.config.use_cache = False
        configure_generation_vocab(teacher, tokenizer)
        for p in teacher.parameters():
            p.requires_grad_(False)

    base_student = AutoModelForCausalLM.from_pretrained(
        student_id, revision=REVISIONS.get(student_id),
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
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
    student.train()
    active_vocab_size = configure_generation_vocab(student, tokenizer)
    eos_ids = extract_eos_token_ids(tokenizer, student)
    if active_vocab_size != rep.shared_active_vocab_size:
        raise ValueError("Loaded tokenizer does not match the audited active vocabulary")

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=eff_lr, weight_decay=weight_decay)


    offline_pool: list[dict[str, Any]] = []
    offline_gen_tokens = 0
    offline_gen_seconds = 0.0
    offline_meta: dict[str, Any] = {}
    if group in {"SFT", "A", "B", "B_div"}:
        if trajectories_path is None or not trajectories_path.is_file():
            raise FileNotFoundError(f"Offline group `{group}` requires existing `--trajectories` file.")
        offline_pool = read_jsonl(trajectories_path)
        if not offline_pool:
            raise ValueError(f"Empty trajectory file: {trajectories_path}")
        offline_gen_tokens, offline_gen_seconds, offline_meta = _load_offline_gen_cost(trajectories_path, offline_pool)

        expected = {
            "group": group,
            "seed": seed,
            "dataset_sha256": sha256_file(train_dataset),
            "source_model_id": source_id,
            "active_vocab_size": active_vocab_size,
            "generation": protocol,
        }
        for key, value in expected.items():
            if offline_meta.get(key) != value:
                raise ValueError(f"Wrong trajectory metadata {key}: {trajectories_path}")
        _validate_offline_rows(offline_pool, offline_meta, train_rows, tokenizer, eos_ids)

    sampler = _EpochSampler(len(train_rows) if group == "C" else len(offline_pool), seed=seed)

    def _build_prompt(question: str, prefix_text: str | None = "") -> str:
        return format_chat_prompt(
            tokenizer,
            system_prompt=protocol["system_prompt"],
            question=question,
            prefix_text=prefix_text,
            prefix_mode=prefix_mode,
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()

    sup_tokens = 0
    gen_tokens = offline_gen_tokens
    teacher_fwd_tokens = 0
    opt_steps = 0
    losses: list[float] = []
    audit_log: list[dict[str, Any]] = []
    online_buffer: list[tuple[list[int], list[int]]] = []

    pbar = tqdm(total=eff_target_tokens, unit="tok", desc=f"Distill {group}/{effective_loss}")

    while sup_tokens < eff_target_tokens:
        if group == "C":
            if not online_buffer:
                # Periodic refresh of `refresh_interval_steps * eff_bs` trajectories in large batches
                n_refresh = refresh_interval_steps * eff_bs
                q_idxs = sampler.next_batch(n_refresh)
                refresh_qs = [train_rows[i] for i in q_idxs]

                student.eval()
                student.gradient_checkpointing_disable()
                student.config.use_cache = True
                round_gen_tokens = 0

                for g_start in range(0, len(refresh_qs), eff_gen_bs):
                    g_batch = refresh_qs[g_start : g_start + eff_gen_bs]
                    prompts = [_build_prompt(str(r["question"])) for r in g_batch]
                    p_ids_list = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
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
                            repetition_penalty=rep_pen,
                            pad_token_id=tokenizer.pad_token_id,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    for idx, p_ids in enumerate(p_ids_list):
                        raw_resp = gen_ids[idx, prompt_len:].tolist()
                        trimmed, _ = trim_generated_ids(
                            raw_resp,
                            eos_ids=eos_ids,
                            pad_token_id=tokenizer.pad_token_id,
                            max_new_tokens=eff_max_new,
                        )
                        round_gen_tokens += len(trimmed)
                        online_buffer.append((p_ids, trimmed))

                student.config.use_cache = False
                student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                student.train()

                gen_tokens += round_gen_tokens
                audit_log.append(
                    {
                        "refresh_round": len(audit_log) + 1,
                        "opt_step": opt_steps,
                        "student_checkpoint_tag": f"lora_student@step_{opt_steps}",
                        "num_trajectories": len(refresh_qs),
                        "question_ids": [str(r["question_id"]) for r in refresh_qs],
                        "generated_tokens": round_gen_tokens,
                    }
                )

            batch_pairs = online_buffer[:eff_bs]
            del online_buffer[:eff_bs]
        else:
            b_idxs = sampler.next_batch(eff_bs)
            batch_tr = [offline_pool[i] for i in b_idxs]
            batch_pairs = []
            for r in batch_tr:
                p_text = _build_prompt(str(r["question"]))
                p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
                batch_pairs.append((p_ids, r["response_token_ids"]))

        full_ids, attn_mask, resp_mask = _pack_right_padded_batch(
            batch_pairs, pad_token_id=int(tokenizer.pad_token_id), max_length=1024
        )
        full_ids = full_ids.to(device)
        attn_mask = attn_mask.to(device)
        remaining = eff_target_tokens - sup_tokens
        resp_mask.masked_fill_(resp_mask.flatten().cumsum(0).view_as(resp_mask) > remaining, 0)
        resp_mask = resp_mask.to(device)

        # Forward only through transformer backbones (skipping full [B, L, 152064] logit allocation)
        student_base = student.get_base_model()
        s_hidden = student_base.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]

        t_hidden = None
        t_lm_head = None
        if teacher is not None:
            with torch.no_grad():
                t_hidden = teacher.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state[:, :-1, :]
            t_lm_head = teacher.lm_head
            teacher_fwd_tokens += int(attn_mask.sum().item())

        optimizer.zero_grad(set_to_none=True)
        loss_val, n_sup = hidden_chunked_distillation_backward_torch(
            student_hidden=s_hidden,
            student_lm_head=student_base.lm_head,
            teacher_hidden=t_hidden,
            teacher_lm_head=t_lm_head,
            target_ids=full_ids[:, 1:],
            response_mask=resp_mask[:, 1:],
            loss_type=effective_loss,
            temperature=eff_temp,
            kl_weight_lambda=eff_lambda,
            chunk_size=chunk_size,
            active_vocab_size=active_vocab_size,
            excluded_pad_id=None if tokenizer.pad_token_id in eos_ids else tokenizer.pad_token_id,
        )

        if n_sup == 0:
            raise RuntimeError("No supervised response tokens")

        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite distillation loss detected at step {opt_steps}: {loss_val}")

        progress = (sup_tokens + 0.5 * n_sup) / eff_target_tokens
        for param_group in optimizer.param_groups:
            param_group["lr"] = eff_lr * _token_lr_scale(progress, warmup_ratio)
        norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm, error_if_nonfinite=True)
        if opt_steps == 0 and norm.item() == 0:
            raise RuntimeError("Zero LoRA gradient on first distillation step")
        optimizer.step()

        sup_tokens += n_sup
        opt_steps += 1
        losses.append(loss_val)
        pbar.update(min(n_sup, max(0, eff_target_tokens - (sup_tokens - n_sup))))
    pbar.close()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_elapsed = round(time.perf_counter() - t_train_start, 3)
    train_peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    student.save_pretrained(str(adapter_dir))
    if audit_log:
        write_jsonl(out_dir / "trajectory_audit.jsonl", audit_log)

    # Free teacher (15GB) & optimizer before high-throughput evaluation
    if teacher is not None:
        del teacher
    optimizer.zero_grad(set_to_none=True)
    del optimizer, t_lm_head, t_hidden, s_hidden
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_eval_start = time.perf_counter()
    eval_rows = read_jsonl(eval_dataset)
    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s1_{group}_{effective_loss}_{train_dataset.stem}_{eval_dataset.stem}_s{seed}_{date_tag}"

    student.eval()
    student.gradient_checkpointing_disable()
    student.config.use_cache = True
    preds: list[dict[str, Any]] = []

    for start in tqdm(range(0, len(eval_rows), eff_eval_bs), desc=f"Eval {run_id}"):
        batch = eval_rows[start : start + eff_eval_bs]
        prompts = [_build_prompt(str(r["question"]), r.get("prefix_text")) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=False).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = student.generate(
                **enc,
                max_new_tokens=eff_max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=rep_pen,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                logits_to_keep=1,
            )
        for idx, r in enumerate(batch):
            raw_resp = gen[idx, prompt_len:].tolist()
            trimmed, is_trunc = trim_generated_ids(
                raw_resp,
                eos_ids=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=eff_max_new,
            )
            text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            preds.append(
                PredictionItem(
                    run_id=run_id,
                    question_id=str(r["question_id"]),
                    condition=r["condition"],
                    group=group,
                    seed=seed,
                    raw_output=text,
                    is_truncated=bool(is_trunc),
                    output_tokens=len(trimmed),
                ).to_dict()
            )

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    _, summary = score_files(eval_dataset, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json")
    eval_elapsed = round(time.perf_counter() - t_eval_start, 3)

    total_train_gpu_s = round(train_elapsed + offline_gen_seconds, 3)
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
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
            "gpu_seconds": total_train_gpu_s,
            "gpu_model": gpu_model,
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "stage1_distill",
        "group": group,
        "loss_type": effective_loss,
        "seed": seed,
        "dataset_version": train_dataset.parent.name,
        "train_dataset": train_dataset.as_posix(),
        "train_dataset_sha256": sha256_file(train_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "eval_dataset_sha256": sha256_file(eval_dataset),
        "git_commit_sha": _git_sha(),
        "teacher_model_id": teacher_id,
        "base_config_sha256": sha256_file(config_path),
        "student_base_model_id": student_id,
        "init_checkpoint_path": student_id,
        "prefix_mode": prefix_mode,
        "active_vocab_size": active_vocab_size,
        "eval_batch_size": eff_eval_bs,
        "trajectory_protocol": {
            "source": "online_student" if group == "C" else ("teacher_offline" if group in {"A", "SFT"} else "initial_student_offline"),
            "unique_trajectories_per_question": int(offline_meta.get("num_samples_per_question", 1)) if group != "C" else None,
            "generation": protocol,
            "generation_batch_size": offline_meta.get("generation_batch_size", eff_gen_bs),
            "refresh_interval_steps": refresh_interval_steps if group == "C" else 0,
            "trajectory_file": trajectories_path.as_posix() if trajectories_path else None,
            "trajectory_file_sha256": sha256_file(trajectories_path) if trajectories_path and trajectories_path.is_file() else None,
        },
        "training": {
            "temperature": eff_temp,
            "kl_weight_lambda": eff_lambda,
            "learning_rate": eff_lr,
            "optimizer": "AdamW",
            "weight_decay": weight_decay,
            "batch_size": eff_bs,
            "max_grad_norm": max_grad_norm,
            "lr_schedule": "cosine_by_supervised_tokens",
            "warmup_ratio": warmup_ratio,
            "max_new_tokens": eff_max_new,
            "chunk_size_tokens": chunk_size,
            "target_supervised_tokens": eff_target_tokens,
            "actual_supervised_tokens": sup_tokens,
            "optimizer_steps": opt_steps,
            "loss_first": round(losses[0], 6),
            "loss_last": round(losses[-1], 6),
            "train_gpu_seconds": train_elapsed,
            "offline_gen_gpu_seconds": offline_gen_seconds,
            "eval_gpu_seconds": eval_elapsed,
            "train_peak_vram_gb": train_peak_vram,
        },
        "eval_summary": summary,
        "artifacts": {
            "lora_adapter_dir": adapter_dir.as_posix(),
            "adapter_model_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": sha256_file(adapter_dir / "adapter_config.json"),
            "predictions_path": pred_path.as_posix(),
            "predictions_sha256": sha256_file(pred_path),
            "scored_path": (out_dir / "scored.jsonl").as_posix(),
            "summary_path": (out_dir / "summary.json").as_posix(),
            "cost_csv_path": cost_path.as_posix(),
            "trajectory_audit_path": (out_dir / "trajectory_audit.jsonl").as_posix() if audit_log else None,
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _maybe_export_run_yaml(run_yaml, run_id, export_config_dir)
    return {
        "run_id": run_id,
        "sup_tokens": sup_tokens,
        "opt_steps": opt_steps,
        "train_peak_vram_gb": train_peak_vram,
        "total_train_gpu_seconds": total_train_gpu_s,
        "scored_path": str(out_dir / "scored.jsonl"),
    }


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
    parser.add_argument("--export-config-dir", type=Path, default=None, help="Optionally copy unique <run_id>.yaml here.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-sup-tokens", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--gen-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--kl-lambda", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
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
            export_config_dir=args.export_config_dir,
            seed=args.seed,
            target_sup_tokens=256 if args.target_sup_tokens is None else args.target_sup_tokens,
            temperature=1.0 if args.temperature is None else args.temperature,
            kl_weight_lambda=1.0 if args.kl_lambda is None else args.kl_lambda,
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
            export_config_dir=args.export_config_dir,
            seed=args.seed,
            target_sup_tokens=args.target_sup_tokens,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            gen_batch_size=args.gen_batch_size,
            learning_rate=args.lr,
            temperature=args.temperature,
            kl_weight_lambda=args.kl_lambda,
            refresh_interval_steps=args.refresh_interval_steps,
            max_new_tokens=args.max_new_tokens,
        )

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
