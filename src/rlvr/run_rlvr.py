"""Stage-2 Short-Horizon RLVR Runner (Critic-Free Dr. GRPO / REINFORCE++, Primary Owner: 乙).

Hardened per 5-agent pre-GPU audit:
- Micro-batched forward/backward with a frozen output head. Project only response tokens in
  chunks and immediately differentiate each chunk. Measure actual peak on the target GPU.
- PEFT + gradient checkpointing (`use_reentrant=False`, `enable_input_require_grads()`, `use_cache` toggle).
- Continues Stage-1 LoRA directly (`is_trainable=True`, `lora_dropout=0.0`) so saved `adapter/` is
  self-contained on top of `Qwen2.5-1.5B-Instruct`! Strict error if non-`U` `--init-adapter` is missing.
- Clamped Schulman KL `(r_logp - s_logp).clamp(-10, 10)` + `clip_grad_norm_(1.0)` + `isfinite` guard.
- Full artifact parity in HF mode: writes `adapter/`, `predictions.jsonl`, `scored.jsonl`,
  `summary.json`, split-aware `plasticity.json`, `cost.csv`, and `run.yaml`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
from src.common.schemas import GroupType, PredictionItem, ScoreRecord
from src.common.seed import set_seed
from src.eval.score import score_files, strict_final_answer_reward
from src.train.run_distill import _EpochSampler, _maybe_export_run_yaml, _pack_right_padded_batch
from src.train.verify_vocab import configure_generation_vocab

RLVRAlgo = Literal["dr_grpo", "reinforce_pp"]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def compute_advantages(
    rewards: np.ndarray,
    *,
    algorithm: RLVRAlgo = "dr_grpo",
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute critic-free sequence-level advantages from grouped rewards [B_prompts, G]."""
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"Expected 2D rewards [B_prompts, G], got shape {arr.shape}")
    if algorithm == "dr_grpo":
        return arr - arr.mean(axis=1, keepdims=True)
    if algorithm == "reinforce_pp":
        mean = float(arr.mean())
        std = float(arr.std())
        return (arr - mean) / (std + eps)
    raise ValueError(f"Unsupported RLVR algorithm: {algorithm}")


def compute_plasticity_buckets(
    pre_correct: list[bool],
    post_correct: list[bool],
) -> dict[str, float | int | None]:
    """Compute ceiling-aware plasticity metrics from paired pre-RLVR and post-RLVR outcomes."""
    if len(pre_correct) != len(post_correct):
        raise ValueError("Pre and post outcome lists must have identical lengths.")
    n = len(pre_correct)
    if n == 0:
        return {
            "n": 0,
            "pre_acc": None,
            "post_acc": None,
            "net_gain_pp": None,
            "n_pre_wrong": 0,
            "flip_to_right_rate": None,
            "n_pre_right": 0,
            "forgetting_rate": None,
        }

    pre_wrong_idx = [i for i, ok in enumerate(pre_correct) if not ok]
    pre_right_idx = [i for i, ok in enumerate(pre_correct) if ok]
    flips = sum(post_correct[i] for i in pre_wrong_idx)
    forgets = sum(not post_correct[i] for i in pre_right_idx)

    pre_acc = sum(pre_correct) / n
    post_acc = sum(post_correct) / n

    return {
        "n": n,
        "pre_acc": round(pre_acc, 6),
        "post_acc": round(post_acc, 6),
        "net_gain_pp": round((post_acc - pre_acc) * 100.0, 3),
        "n_pre_wrong": len(pre_wrong_idx),
        "flip_to_right_rate": round(flips / len(pre_wrong_idx), 6) if pre_wrong_idx else None,
        "n_pre_right": len(pre_right_idx),
        "forgetting_rate": round(forgets / len(pre_right_idx), 6) if pre_right_idx else None,
    }


def compute_paired_plasticity_report(
    pre_records: list[ScoreRecord],
    post_records: list[ScoreRecord],
) -> dict[str, Any]:
    """Strictly align pre and post ScoreRecords by `(question_id, condition)` and compute overall + by_split buckets."""
    pre_map = {(r.question_id, r.condition): r for r in pre_records}
    post_map = {(r.question_id, r.condition): r for r in post_records}
    if not pre_map or len(pre_map) != len(pre_records) or len(post_map) != len(post_records):
        raise ValueError("Empty or duplicate (question_id, condition) keys in pre/post outcomes")
    if set(pre_map.keys()) != set(post_map.keys()):
        raise ValueError("Pre-RLVR and Post-RLVR predictions do not share identical (question_id, condition) keys.")
    for key, pre in pre_map.items():
        post = post_map[key]
        if (pre.split, pre.template_id) != (post.split, post.template_id):
            raise ValueError(f"Pre/post split or template mismatch for {key}")

    report: dict[str, Any] = {}
    conditions = sorted({r.condition for r in post_records})
    for cond in conditions:
        keys = sorted(k for k in post_map if k[1] == cond)
        report[cond] = compute_plasticity_buckets(
            [pre_map[k].final_correct for k in keys],
            [post_map[k].final_correct for k in keys],
        )

    splits = sorted({r.split for r in post_records if r.split})
    if len(splits) > 1:
        by_split: dict[str, dict[str, Any]] = {}
        for sp in splits:
            by_split[sp] = {}
            for cond in conditions:
                keys = sorted(k for k in post_map if k[1] == cond and post_map[k].split == sp)
                if keys:
                    by_split[sp][cond] = compute_plasticity_buckets(
                        [pre_map[k].final_correct for k in keys],
                        [post_map[k].final_correct for k in keys],
                    )
        report["by_split"] = by_split

    return report


def _validate_budget(group_size: int, total: int) -> None:
    if group_size < 2 or total <= 0 or total % group_size:
        raise ValueError("Rollout budget must contain whole groups of at least two samples")


def _load_rlvr_rows(path: Path) -> list[dict[str, Any]]:
    return training_rows(path, stage="rlvr_train")


def _paired_input(
    pre_predictions: Path,
    eval_dataset: Path,
    group: GroupType,
    seed: int,
    *,
    student_id: str | None = None,
    adapter: Path | None = None,
    prefix_mode: str | None = None,
    max_new_tokens: int | None = None,
    base_config_sha256: str | None = None,
    baseline_seed: int = 42,
) -> tuple[list[ScoreRecord], dict[str, Any]]:
    """Validate the endpoint and paired prediction keys before paying for any rollouts."""
    rows = read_jsonl(pre_predictions)
    expected_seed = baseline_seed if group == "U" else seed
    run_id = rows[0].get("run_id") if rows else None
    if not run_id or any(
        (r.get("run_id"), r.get("group"), r.get("seed")) != (run_id, group, expected_seed)
        for r in rows
    ):
        raise ValueError("Wrong or mixed pre-RLVR run_id, group or seed")

    provenance = {
        "run_id": run_id,
        "seed": expected_seed,
        "predictions_sha256": sha256_file(pre_predictions),
    }
    if student_id is not None:
        # A single deterministic U baseline is reused across the three training seeds.
        meta = yaml.safe_load(pre_predictions.with_name("run.yaml").read_text(encoding="utf-8"))
        artifacts = meta["artifacts"]
        if (
            meta["run_id"] != run_id
            or meta["seed"] != expected_seed
            or meta["group"] != group
            or meta["eval_dataset_sha256"] != sha256_file(eval_dataset)
            or meta["base_config_sha256"] != base_config_sha256
            or meta["prefix_mode"] != prefix_mode
            or artifacts.get("predictions_sha256") != provenance["predictions_sha256"]
        ):
            raise ValueError("Pre-RLVR predictions, evaluation data or prompt mismatch with run.yaml")
        if group == "U":
            if (
                meta["stage"] != "eval" or meta["role"] != "student"
                or meta.get("adapter_dir") is not None or meta["model_id"] != student_id
                or meta["max_new_tokens"] != max_new_tokens
            ):
                raise ValueError("Expected a matching, unadapted U evaluation")
        else:
            if (
                adapter is None or meta["stage"] != "stage1_distill"
                or meta["student_base_model_id"] != student_id
                or meta["training"]["max_new_tokens"] != max_new_tokens
            ):
                raise ValueError("Expected a matching Stage-1 checkpoint and evaluation")
            for filename in ("adapter_model.safetensors", "adapter_config.json"):
                key = Path(filename).stem + "_sha256"
                provenance[key] = sha256_file(adapter / filename)
                if provenance[key] != artifacts.get(key):
                    raise ValueError(f"Stage-1 {filename} mismatch with pre-RLVR predictions")
    records, _ = score_files(eval_dataset, pre_predictions)
    return records, provenance


def _response_logp(hidden: Any, head: Any, targets: Any, vocab: int, pad: int | None) -> Any:
    """Project one chunk onto the same token support as generation, keeping EOS even if tied to pad."""
    import torch.nn.functional as F

    if not 0 < vocab <= head.weight.size(0) or any(p.requires_grad for p in head.parameters()):
        raise ValueError("RLVR requires a frozen lm_head covering the active vocabulary")
    bias = head.bias[:vocab] if head.bias is not None else None
    logits = F.linear(hidden, head.weight[:vocab], bias).float()
    if pad is not None:
        logits[:, pad] = -float("inf")
    return -F.cross_entropy(logits, targets, reduction="none")


def _sampled_kl(ref_logp: Any, policy_logp: Any, clamp: float) -> Any:
    """Compute exp(z)-1-z in fp32, including for tiny log-ratios."""
    import torch

    if not 0 < clamp <= 10:
        raise ValueError("kl_log_ratio_clamp must be in (0, 10]")
    ratio = (ref_logp.float() - policy_logp.float()).clamp(-clamp, clamp)
    return torch.expm1(ratio) - ratio


def _policy_backward(
    hidden: Any, head: Any, targets: Any, mask: Any, reference: Any, advantages: Any,
    *, algorithm: RLVRAlgo, total_seqs: int, max_new_tokens: int, kl_beta: float,
    kl_clamp: float, chunk_size: int, vocab: int, pad: int | None,
) -> float:
    """Accumulate only dL/dh, then traverse the checkpointed backbone once per micro-batch."""
    import torch

    active = hidden[mask]
    if not active.requires_grad:
        raise RuntimeError("No policy gradient path through the backbone")
    labels = targets[mask]
    adv = advantages[:, None].expand_as(mask)[mask]
    # Dr. GRPO uses a fixed length denominator. REINFORCE++ averages per response.
    norm = mask.sum(dim=1, dtype=torch.float32)
    if algorithm == "dr_grpo":
        norm.fill_(max_new_tokens)
    norm = (norm * total_seqs)[:, None].expand_as(mask)[mask]
    grad = torch.empty_like(active)
    stats = torch.zeros(2, device=active.device)
    for start in range(0, len(labels), chunk_size):
        sl = slice(start, start + chunk_size)
        leaf = active[sl].detach().requires_grad_(True)
        logp = _response_logp(leaf, head, labels[sl], vocab, pad)
        kl = _sampled_kl(reference[sl], logp, kl_clamp)
        loss = ((kl_beta * kl - adv[sl] * logp) / norm[sl]).sum()
        grad[sl] = torch.autograd.grad(loss, leaf)[0]
        stats += torch.stack((loss.detach(), kl.detach().sum()))
    if not torch.isfinite(stats).all():
        raise RuntimeError("Non-finite RLVR loss or KL")
    active.backward(grad)
    return float(stats[1].item())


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


def run_mock_rlvr(
    *,
    algorithm: RLVRAlgo,
    init_group: GroupType,
    rlvr_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    pre_predictions: Path | None = None,
    export_config_dir: Path | None = None,
    seed: int = 42,
    group_size: int = 8,
    total_rollout_budget: int = 64,
    kl_beta: float = 0.04,
) -> dict[str, Any]:
    """Deterministic local CPU mock RLVR run verifying advantage math, strict reward & exports."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed)

    _validate_budget(group_size, total_rollout_budget)
    rlvr_rows = _load_rlvr_rows(rlvr_dataset)
    eval_rows = read_jsonl(eval_dataset)
    if not rlvr_rows or not eval_rows:
        raise ValueError("Both rlvr_dataset and eval_dataset must be non-empty.")
    source = None
    if pre_predictions is not None:
        pre_records, source = _paired_input(pre_predictions, eval_dataset, init_group, seed)
    ensure_new_run(out_dir)

    theta_ref = 0.0
    theta = theta_ref
    prompts_per_step = 4
    rollouts_done = 0
    opt_steps = 0
    gen_tokens = 0
    mean_rewards: list[float] = []
    sampler = _EpochSampler(len(rlvr_rows), seed=seed)
    prompt_ids = hashlib.sha256()

    while rollouts_done < total_rollout_budget:
        rem_prompts = max(1, (total_rollout_budget - rollouts_done) // group_size)
        cur_b = min(prompts_per_step, rem_prompts)
        idxs = sampler.next_batch(cur_b)
        prompt_ids.update(json.dumps([rlvr_rows[i]["question_id"] for i in idxs]).encode("utf-8"))
        p_correct = 1.0 / (1.0 + np.exp(-theta))
        rewards = np.zeros((cur_b, group_size), dtype=np.float64)

        for b_i, row_idx in enumerate(idxs):
            row = rlvr_rows[row_idx]
            gold = row["gold_answer"]
            for g_i in range(group_size):
                is_hit = bool(rng.random() < p_correct)
                raw = f"Result: \\boxed{{{gold}}}" if is_hit else r"Result: \boxed{invalid}"
                rewards[b_i, g_i] = strict_final_answer_reward(raw, gold, is_truncated=False)
                gen_tokens += len(raw.split())

        adv = compute_advantages(rewards, algorithm=algorithm)
        pg_grad = float(np.mean(adv * (rewards - p_correct)))
        kl_grad = kl_beta * (theta - theta_ref)
        theta += 0.8 * (pg_grad - kl_grad)

        rollouts_done += cur_b * group_size
        opt_steps += 1
        mean_rewards.append(float(rewards.mean()))

    train_elapsed = round(time.perf_counter() - t0, 4)
    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s2_{init_group}_{algorithm}_{rlvr_dataset.stem}_{eval_dataset.stem}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds: list[dict[str, Any]] = []
    for row in eval_rows:
        cond = row["condition"]
        gold_ans = row["gold_answer"]
        gold_inter = row.get("gold_intermediate")
        if cond == "bad_prefix":
            raw_out = f"Correction: {gold_inter}. After RLVR, answer is \\boxed{{{gold_ans}}}."
        else:
            raw_out = f"After RLVR, answer is \\boxed{{{gold_ans}}}."
        preds.append(
            PredictionItem(
                run_id=run_id,
                question_id=str(row["question_id"]),
                condition=cond,
                group=init_group,
                seed=seed,
                raw_output=raw_out,
                is_truncated=False,
                output_tokens=len(raw_out.split()),
            ).to_dict()
        )

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    post_records, post_summary = score_files(
        eval_dataset, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json"
    )

    plasticity: dict[str, Any] | None = None
    if pre_predictions is not None:
        plasticity = compute_paired_plasticity_report(pre_records, post_records)
        (out_dir / "plasticity.json").write_text(
            json.dumps(plasticity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    cost_path = out_dir / "cost.csv"
    _write_cost_csv(
        cost_path,
        {
            "run_id": run_id,
            "stage": "stage2_rlvr",
            "group": init_group,
            "loss_type": algorithm,
            "seed": seed,
            "dataset": rlvr_dataset.stem,
            "gen_tokens": gen_tokens,
            "teacher_fwd_tokens": 0,
            "sup_tokens": gen_tokens,
            "opt_steps": opt_steps,
            "peak_vram_gb": 0.0,
            "gpu_seconds": train_elapsed,
            "gpu_model": "CPU_MOCK",
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "stage2_rlvr",
        "init_group": init_group,
        "pre_rlvr": source,
        "algorithm": algorithm,
        "seed": seed,
        "rlvr_dataset": rlvr_dataset.as_posix(),
        "rlvr_dataset_sha256": sha256_file(rlvr_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "eval_dataset_sha256": sha256_file(eval_dataset),
        "git_commit_sha": _git_sha(),
        "rlvr": {
            "group_size_G": group_size,
            "kl_beta": kl_beta,
            "sampled_question_ids_sha256": prompt_ids.hexdigest(),
            "total_rollouts": rollouts_done,
            "opt_steps": opt_steps,
            "mean_reward_first": round(mean_rewards[0], 4),
            "mean_reward_last": round(mean_rewards[-1], 4),
            "reward_verifier": "strict_final_answer_only",
        },
        "post_summary": post_summary,
        "plasticity": plasticity,
        "artifacts": {
            "predictions_path": pred_path.as_posix(),
            "predictions_sha256": sha256_file(pred_path),
            "scored_path": (out_dir / "scored.jsonl").as_posix(),
            "summary_path": (out_dir / "summary.json").as_posix(),
            "plasticity_path": (out_dir / "plasticity.json").as_posix() if plasticity is not None else None,
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _maybe_export_run_yaml(run_yaml, run_id, export_config_dir)

    return {
        "run_id": run_id,
        "algorithm": algorithm,
        "init_group": init_group,
        "total_rollouts": rollouts_done,
        "opt_steps": opt_steps,
        "predictions_path": str(pred_path),
        "scored_path": str(out_dir / "scored.jsonl"),
        "cost_path": str(cost_path),
        "run_yaml_path": str(run_yaml),
        "plasticity": plasticity,
    }


def _disable_lora_dropout(model: Any) -> None:
    """Force all LoRA dropout modules to p=0.0 so eval rollouts and train log-probs match at step 0."""
    # save_pretrained serializes PEFT config, not the in-memory dropout probabilities.
    for cfg in getattr(model, "peft_config", {}).values():
        cfg.lora_dropout = 0.0
    for module in model.modules():
        if hasattr(module, "lora_dropout"):
            drop_dict = getattr(module, "lora_dropout", None)
            if hasattr(drop_dict, "values"):
                for sub in drop_dict.values():
                    if hasattr(sub, "p"):
                        sub.p = 0.0
            elif hasattr(drop_dict, "p"):
                drop_dict.p = 0.0


def run_hf_rlvr(
    *,
    config_path: Path,
    base_config_path: Path,
    algorithm: RLVRAlgo | None,
    init_group: GroupType,
    init_adapter_dir: Path | None,
    pre_predictions: Path | None,
    export_config_dir: Path | None,
    rlvr_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    seed: int,
    total_rollouts_override: int | None = None,
    eval_batch_size: int | None = None,
    eval_max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Memory-safe single-GPU 48GB critic-free Dr. GRPO / REINFORCE++ loop (measure peak on the target card)."""
    # Strict pre-flight checks BEFORE loading any model onto GPU
    if init_group != "U" and init_adapter_dir is None:
        raise ValueError(f"init_group={init_group!r} MUST specify --init-adapter pointing to its Stage-1 LoRA checkpoint.")
    if init_group == "U" and init_adapter_dir is not None:
        raise ValueError("init_group='U' (untrained baseline) must NOT receive --init-adapter.")
    if init_adapter_dir is not None and not init_adapter_dir.is_dir():
        raise FileNotFoundError(f"Stage-1 init adapter directory not found: {init_adapter_dir}")
    if pre_predictions is None:
        raise ValueError("HF RLVR requires --pre-predictions from a matching baseline or Stage-1 run")
    if not pre_predictions.is_file():
        raise FileNotFoundError(f"--pre-predictions file not found: {pre_predictions}")
    ensure_new_run(out_dir)

    rl_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))

    eff_algo: RLVRAlgo = algorithm or rl_cfg.get("algorithm", "dr_grpo")
    student_id = str(base_cfg["models"]["student_id"])
    attn_impl = str(base_cfg["models"].get("attn_implementation", "sdpa"))
    sys_prompt = str(base_cfg["prompting"]["system_prompt"])
    prefix_mode = base_cfg["prompting"].get("prefix_mode", "assistant_prefill")

    group_size = int(rl_cfg["rollout"]["group_size_G"])
    temp = float(rl_cfg["rollout"]["temperature"])
    top_p = float(rl_cfg["rollout"]["top_p"])
    rep_pen = float(rl_cfg["rollout"].get("repetition_penalty", 1.0))
    max_new_tokens = int(rl_cfg["rollout"]["max_new_tokens"])
    rollout_gen_bs = int(rl_cfg["rollout"].get("rollout_gen_batch_size", 64))
    total_rollout_budget = int(
        rl_cfg["rollout"]["total_rollout_budget"] if total_rollouts_override is None else total_rollouts_override
    )

    kl_beta = float(rl_cfg["optimization"]["kl_beta"])
    kl_clamp = float(rl_cfg["optimization"].get("kl_log_ratio_clamp", 10.0))
    max_grad_norm = float(rl_cfg["optimization"].get("max_grad_norm", 1.0))
    lr = float(rl_cfg["optimization"]["learning_rate"])
    batch_prompts = int(rl_cfg["optimization"].get("batch_size_prompts", 16))
    micro_batch_size = int(rl_cfg["optimization"].get("micro_batch_size", 4))
    logp_chunk_size = int(rl_cfg["optimization"].get("logp_chunk_size", 64))
    eff_eval_bs = eval_batch_size if eval_batch_size is not None else int(base_cfg["distillation"].get("eval_batch_size", 64))
    eff_eval_max_new = eval_max_new_tokens if eval_max_new_tokens is not None else int(base_cfg["prompting"].get("max_new_tokens_synth", 320))

    _validate_budget(group_size, total_rollout_budget)
    if eff_algo not in ("dr_grpo", "reinforce_pp"):
        raise ValueError(f"Unknown algorithm: {eff_algo}")
    if min(batch_prompts, micro_batch_size, logp_chunk_size, rollout_gen_bs,
           max_new_tokens, eff_eval_bs, eff_eval_max_new) <= 0:
        raise ValueError("RLVR batch, chunk and generation sizes must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (lr, temp, max_grad_norm)) or not 0 < top_p <= 1:
        raise ValueError("Invalid RLVR sampling or optimizer settings")
    if not 0 < kl_clamp <= 10 or not math.isfinite(kl_beta) or kl_beta < 0:
        raise ValueError("Invalid RLVR KL settings")
    if rep_pen != 1 or float(rl_cfg["optimization"].get("lora_dropout", 0)) != 0:
        raise ValueError("RLVR requires repetition_penalty=1 and lora_dropout=0")
    if rl_cfg["reward"] != {
        "verifier": "strict_final_answer_only", "correct_reward": 1.0,
        "wrong_or_invalid_reward": 0.0, "truncated_reward": 0.0,
    }:
        raise ValueError("Unsupported RLVR reward settings")
    base_config_sha256 = sha256_file(base_config_path)
    rlvr_rows = _load_rlvr_rows(rlvr_dataset)
    pre_records, source = _paired_input(
        pre_predictions, eval_dataset, init_group, seed,
        student_id=student_id, adapter=init_adapter_dir,
        prefix_mode=prefix_mode, max_new_tokens=eff_eval_max_new,
        base_config_sha256=base_config_sha256,
        baseline_seed=base_cfg["seeds"]["pilot_seed"],
    )
    # The frozen RLVR partition is held out by both question and template family.
    eval_ids = {r.question_id for r in pre_records}
    eval_templates = {r.template_id for r in pre_records if r.template_id}
    for row in rlvr_rows:
        if row.get("split") == "rlvr_train" and (
            str(row["question_id"]) in eval_ids or row.get("template_id") in eval_templates
        ):
            raise ValueError("RLVR and evaluation question or template overlap")

    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from tqdm import tqdm
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF GPU RLVR requires `torch`, `transformers`, `peft`, and `tqdm`. "
            "Use `--mock` locally or run on the Linux 48GB GPU server."
        ) from err

    set_seed(seed)
    dtype = torch.bfloat16 if base_cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(student_id, revision=REVISIONS.get(student_id))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Frozen reference policy = each route's exact Stage-1 endpoint (3.1 GB bf16)
    ref_base = AutoModelForCausalLM.from_pretrained(
        student_id, revision=REVISIONS.get(student_id), dtype=dtype, low_cpu_mem_usage=True, attn_implementation=attn_impl
    ).to(device)
    if init_adapter_dir is not None:
        ref_model = PeftModel.from_pretrained(ref_base, str(init_adapter_dir)).eval()
    else:
        ref_model = ref_base.eval()
    ref_model.config.use_cache = False
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Trainable policy: continue Stage-1 LoRA directly (self-contained single adapter on base student!)
    pol_base = AutoModelForCausalLM.from_pretrained(
        student_id, revision=REVISIONS.get(student_id), dtype=dtype, low_cpu_mem_usage=True, attn_implementation=attn_impl
    ).to(device)
    pol_base.config.use_cache = False
    pol_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pol_base.enable_input_require_grads()

    if init_adapter_dir is not None:
        policy = PeftModel.from_pretrained(pol_base, str(init_adapter_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=int(base_cfg["lora"]["r"]),
            lora_alpha=int(base_cfg["lora"]["alpha"]),
            lora_dropout=float(rl_cfg["optimization"].get("lora_dropout", 0.0)),
            target_modules=list(base_cfg["lora"]["target_modules"]),
            task_type="CAUSAL_LM",
        )
        policy = get_peft_model(pol_base, lora_cfg)

    _disable_lora_dropout(policy)
    if any(isinstance(m, torch.nn.Dropout) and m.p != 0 for m in policy.modules()):
        raise RuntimeError("Unexpected active dropout in the RLVR policy")
    vocab = configure_generation_vocab(policy, tokenizer)
    if configure_generation_vocab(ref_model, tokenizer) != vocab:
        raise ValueError("RLVR policy and reference support different vocabularies")
    eos_ids = extract_eos_token_ids(tokenizer, policy)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id not in eos_ids else None
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    if not trainable_params or any(p.requires_grad for p in pol_base.lm_head.parameters()):
        raise ValueError("Expected trainable LoRA adapters and a frozen lm_head")
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)

    # U creates fresh LoRA matrices, other groups load them. Reset after initialization.
    set_seed(seed)
    sampler = _EpochSampler(len(rlvr_rows), seed=seed)

    def _build_prompt(question: str, prefix_text: str | None = "") -> str:
        return format_chat_prompt(
            tokenizer,
            system_prompt=sys_prompt,
            question=question,
            prefix_text=prefix_text,
            prefix_mode=prefix_mode,
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()

    rollouts_done = 0
    opt_steps = 0
    gen_tokens = 0
    mean_rewards: list[float] = []
    mean_kls: list[float] = []
    prompt_ids = hashlib.sha256()
    zero_advantage_steps = 0

    pbar = tqdm(total=total_rollout_budget, unit="rollout", desc=f"RLVR {init_group}/{eff_algo}")

    while rollouts_done < total_rollout_budget:
        rem_prompts = max(1, (total_rollout_budget - rollouts_done) // group_size)
        cur_b = min(batch_prompts, rem_prompts)
        idxs = sampler.next_batch(cur_b)
        batch_q = [rlvr_rows[i] for i in idxs]
        prompt_ids.update(json.dumps([r["question_id"] for r in batch_q]).encode("utf-8"))
        prompts = [_build_prompt(str(r["question"])) for r in batch_q]
        p_ids_each = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
        if any(not ids or len(ids) + max_new_tokens > 1024 for ids in p_ids_each):
            raise ValueError("RLVR requires nonempty prompts and prompt+rollout length <= 1024")

        rep_prompts = [p for p in prompts for _ in range(group_size)]
        rep_p_ids = [pid for pid in p_ids_each for _ in range(group_size)]
        rep_golds = [r["gold_answer"] for r in batch_q for _ in range(group_size)]
        total_seqs = len(rep_prompts)

        # Phase A: Batched rollout generation with KV-cache enabled
        policy.eval()
        policy.gradient_checkpointing_disable()
        policy.config.use_cache = True

        seq_pairs: list[tuple[list[int], list[int]]] = []
        rewards_flat = np.zeros(total_seqs, dtype=np.float64)

        for g_start in range(0, total_seqs, rollout_gen_bs):
            g_end = min(g_start + rollout_gen_bs, total_seqs)
            enc = tokenizer(rep_prompts[g_start:g_end], return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=False).to(device)
            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = policy.generate(
                    **enc,
                    logits_to_keep=1,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p,
                    top_k=0,
                    repetition_penalty=rep_pen,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            for offset in range(g_end - g_start):
                global_i = g_start + offset
                trimmed, is_trunc = trim_generated_ids(
                    gen_ids[offset, prompt_len:].tolist(),
                    eos_ids=eos_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    max_new_tokens=max_new_tokens,
                )
                if not trimmed or any(t == pad or not 0 <= t < vocab for t in trimmed):
                    raise ValueError("Invalid response token in RLVR rollout")
                gen_tokens += len(trimmed)
                text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                rewards_flat[global_i] = strict_final_answer_reward(text, rep_golds[global_i], is_truncated=is_trunc)
                seq_pairs.append((rep_p_ids[global_i], trimmed))

        policy.config.use_cache = False
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy.train()

        adv_np = compute_advantages(rewards_flat.reshape(cur_b, group_size), algorithm=eff_algo).reshape(-1)
        zero_advantage_steps += int(not np.any(adv_np))
        full_ids_all, attn_all, resp_all = _pack_right_padded_batch(seq_pairs, int(tokenizer.pad_token_id), max_length=1024)

        # One optimizer step for the entire group batch, including uneven last micro-batches.
        optimizer.zero_grad(set_to_none=True)
        step_kl_sum = 0.0
        step_tok_sum = 0

        for mb_s in range(0, total_seqs, micro_batch_size):
            mb_e = min(mb_s + micro_batch_size, total_seqs)
            mb_ids = full_ids_all[mb_s:mb_e].to(device)
            mb_attn = attn_all[mb_s:mb_e].to(device)
            mb_mask = resp_all[mb_s:mb_e, 1:].bool().to(device)
            mb_adv = torch.tensor(adv_np[mb_s:mb_e], dtype=torch.float32, device=device)
            targets = mb_ids[:, 1:]

            # Phase B: PEFT injects LoRA into the underlying Qwen backbone in place.
            # Retain only a scalar per response token from the frozen reference.
            with torch.no_grad():
                rh = ref_base.model(input_ids=mb_ids, attention_mask=mb_attn, use_cache=False)
                active = rh.last_hidden_state[:, :-1][mb_mask]
                labels = targets[mb_mask]
                reference = torch.cat([
                    _response_logp(h, ref_base.lm_head, y, vocab, pad)
                    for h, y in zip(active.split(logp_chunk_size), labels.split(logp_chunk_size), strict=True)
                ])
                if not torch.isfinite(reference).all():
                    raise RuntimeError("Non-finite reference log-probability")
                del rh, active

            # Phase C: differentiate each lm_head chunk before projecting the next.
            sh = pol_base.model(input_ids=mb_ids, attention_mask=mb_attn, use_cache=False)
            step_kl_sum += _policy_backward(
                sh.last_hidden_state[:, :-1], pol_base.lm_head, targets, mb_mask, reference, mb_adv,
                algorithm=eff_algo, total_seqs=total_seqs, max_new_tokens=max_new_tokens,
                kl_beta=kl_beta, kl_clamp=kl_clamp, chunk_size=logp_chunk_size, vocab=vocab, pad=pad,
            )
            step_tok_sum += len(labels)
            del sh, reference

        if any(p.grad is None for p in trainable_params):
            raise RuntimeError("Disconnected RLVR adapter gradients")
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        rollouts_done += total_seqs
        opt_steps += 1
        mean_rewards.append(float(rewards_flat.mean()))
        mean_kls.append(step_kl_sum / max(1.0, step_tok_sum))
        pbar.update(total_seqs)
    pbar.close()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_elapsed = round(time.perf_counter() - t_train_start, 3)
    train_peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    policy.save_pretrained(str(adapter_dir))

    del ref_model, ref_base, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Phase D: High-throughput greedy evaluation + automatic scoring + plasticity
    t_eval_start = time.perf_counter()
    eval_rows = read_jsonl(eval_dataset)
    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s2_{init_group}_{eff_algo}_{rlvr_dataset.stem}_{eval_dataset.stem}_s{seed}_{date_tag}"

    policy.eval()
    policy.gradient_checkpointing_disable()
    policy.config.use_cache = True
    preds: list[dict[str, Any]] = []

    for start in tqdm(range(0, len(eval_rows), eff_eval_bs), desc=f"Eval {run_id}"):
        batch = eval_rows[start : start + eff_eval_bs]
        prompts = [_build_prompt(str(r["question"]), r.get("prefix_text")) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=False).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = policy.generate(
                **enc,
                logits_to_keep=1,
                max_new_tokens=eff_eval_max_new,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=rep_pen,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        for idx, r in enumerate(batch):
            trimmed, is_trunc = trim_generated_ids(
                gen[idx, prompt_len:].tolist(),
                eos_ids=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
                max_new_tokens=eff_eval_max_new,
            )
            text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            preds.append(
                PredictionItem(
                    run_id=run_id,
                    question_id=str(r["question_id"]),
                    condition=r["condition"],
                    group=init_group,
                    seed=seed,
                    raw_output=text,
                    is_truncated=bool(is_trunc),
                    output_tokens=len(trimmed),
                ).to_dict()
            )

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    post_records, post_summary = score_files(
        eval_dataset, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json"
    )

    plasticity = compute_paired_plasticity_report(pre_records, post_records)
    (out_dir / "plasticity.json").write_text(
        json.dumps(plasticity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    eval_elapsed = round(time.perf_counter() - t_eval_start, 3)

    cost_path = out_dir / "cost.csv"
    _write_cost_csv(
        cost_path,
        {
            "run_id": run_id,
            "stage": "stage2_rlvr",
            "group": init_group,
            "loss_type": eff_algo,
            "seed": seed,
            "dataset": rlvr_dataset.stem,
            "gen_tokens": gen_tokens,
            "teacher_fwd_tokens": 0,
            "sup_tokens": gen_tokens,
            "opt_steps": opt_steps,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
            "gpu_seconds": train_elapsed,
            "gpu_model": gpu_model,
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "stage2_rlvr",
        "init_group": init_group,
        "init_adapter_dir": init_adapter_dir.as_posix() if init_adapter_dir else None,
        "pre_rlvr": source,
        "student_base_model_id": student_id,
        "active_vocab_size": vocab,
        "eval_batch_size": eff_eval_bs,
        "base_config_sha256": base_config_sha256,
        "rlvr_config_sha256": sha256_file(config_path),
        "algorithm": eff_algo,
        "seed": seed,
        "rlvr_dataset": rlvr_dataset.as_posix(),
        "rlvr_dataset_sha256": sha256_file(rlvr_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "eval_dataset_sha256": sha256_file(eval_dataset),
        "prefix_mode": prefix_mode,
        "git_commit_sha": _git_sha(),
        "rlvr": {
            "group_size_G": group_size,
            "kl_beta": kl_beta,
            "kl_log_ratio_clamp": kl_clamp,
            "sampling_temperature": temp,
            "sampling_top_p": top_p,
            "sampling_top_k": 0,
            "sampling_policy_match": temp == top_p == 1,
            "logprob_policy": "unwarped_model",
            "max_new_tokens": max_new_tokens,
            "eval_max_new_tokens": eff_eval_max_new,
            "rollout_gen_batch_size": rollout_gen_bs,
            "batch_size_prompts": batch_prompts,
            "logp_chunk_size": logp_chunk_size,
            "micro_batch_size": micro_batch_size,
            "learning_rate": lr,
            "weight_decay": 0.0,
            "max_grad_norm": max_grad_norm,
            "lora_dropout": 0.0,
            "sampled_question_ids_sha256": prompt_ids.hexdigest(),
            "total_rollouts": rollouts_done,
            "opt_steps": opt_steps,
            "zero_advantage_steps": zero_advantage_steps,
            "mean_reward_first": round(mean_rewards[0], 4),
            "mean_reward_last": round(mean_rewards[-1], 4),
            "mean_kl_first": round(mean_kls[0], 6),
            "mean_kl_last": round(mean_kls[-1], 6),
            "train_gpu_seconds": train_elapsed,
            "eval_gpu_seconds": eval_elapsed,
            "train_peak_vram_gb": train_peak_vram,
            "reward_verifier": "strict_final_answer_only",
        },
        "post_summary": post_summary,
        "plasticity": plasticity,
        "artifacts": {
            "lora_adapter_dir": adapter_dir.as_posix(),
            "adapter_model_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": sha256_file(adapter_dir / "adapter_config.json"),
            "predictions_sha256": sha256_file(pred_path),
            "predictions_path": pred_path.as_posix(),
            "scored_path": (out_dir / "scored.jsonl").as_posix(),
            "summary_path": (out_dir / "summary.json").as_posix(),
            "plasticity_path": (out_dir / "plasticity.json").as_posix(),
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _maybe_export_run_yaml(run_yaml, run_id, export_config_dir)

    return {
        "run_id": run_id,
        "total_rollouts": rollouts_done,
        "opt_steps": opt_steps,
        "train_peak_vram_gb": train_peak_vram,
        "predictions_path": str(pred_path),
        "scored_path": str(out_dir / "scored.jsonl"),
        "plasticity_path": str(out_dir / "plasticity.json"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-2 critic-free short-horizon RLVR (Dr. GRPO / REINFORCE++).")
    parser.add_argument("--mock", action="store_true", help="Run fast local CPU mock RLVR.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/rlvr_drgrpo_template.yaml"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--algorithm", choices=["dr_grpo", "reinforce_pp"], default=None)
    parser.add_argument("--init-group", choices=["U", "SFT", "A", "B", "B_div", "C"], required=True)
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--pre-predictions", type=Path, default=None, help="Required for HF. Matching Stage-1 or unadapted U predictions beside run.yaml.")
    parser.add_argument("--export-config-dir", type=Path, default=None, help="Optionally copy unique <run_id>.yaml here.")
    parser.add_argument("--rlvr-dataset", type=Path, required=True)
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-rollouts", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--eval-max-new-tokens", type=int, default=None)
    args = parser.parse_args()

    if args.mock or args.mode == "mock":
        res = run_mock_rlvr(
            algorithm=args.algorithm or "dr_grpo",
            init_group=args.init_group,
            rlvr_dataset=args.rlvr_dataset,
            eval_dataset=args.eval_dataset,
            out_dir=args.out_dir,
            pre_predictions=args.pre_predictions,
            export_config_dir=args.export_config_dir,
            seed=args.seed,
            total_rollout_budget=64 if args.total_rollouts is None else args.total_rollouts,
        )
    else:
        res = run_hf_rlvr(
            config_path=args.config,
            base_config_path=args.base_config,
            algorithm=args.algorithm,
            init_group=args.init_group,
            init_adapter_dir=args.init_adapter,
            pre_predictions=args.pre_predictions,
            export_config_dir=args.export_config_dir,
            rlvr_dataset=args.rlvr_dataset,
            eval_dataset=args.eval_dataset,
            out_dir=args.out_dir,
            seed=args.seed,
            total_rollouts_override=args.total_rollouts,
            eval_batch_size=args.eval_batch_size,
            eval_max_new_tokens=args.eval_max_new_tokens,
        )

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
