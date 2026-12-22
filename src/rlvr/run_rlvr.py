"""Stage-2 Short-Horizon RLVR Runner (Critic-Free Dr. GRPO / REINFORCE++, Primary Owner: 乙).

Key V2 safeguards:
- Starts from each Stage-1 route's own frozen final checkpoint (`U`, `SFT`, `A`, `B`, `B_div`, `C`),
  using that starting checkpoint as the KL reference policy (kl_beta = 0.04).
- Trains on the template-family-disjoint `rlvr_train.jsonl` split under equal rollout budget.
- Reward function ONLY uses `strict_final_answer_reward` (exact final \\boxed{} match; 0 for
  wrong, truncated, or unformatted outputs). NEVER reuses intermediate correction heuristics.
- Reports bucketed plasticity diagnostics (`flip_to_right_rate` and `forgetting_rate`) to prevent
  ceiling/floor misinterpretation across routes with different starting accuracies.

Usage:
    # Local CPU mock verification:
    python -m src.rlvr.run_rlvr --mock --algorithm dr_grpo --init-group B_div \
        --rlvr-dataset data/frozen/synth_v2/rlvr_train.jsonl \
        --eval-dataset data/samples/sample_12.jsonl \
        --out-dir outputs/s2_mock_Bdiv --seed 42

    # Cloud Linux 48GB GPU run:
    python -m src.rlvr.run_rlvr --mode hf --config configs/rlvr_drgrpo_template.yaml \
        --init-group B_div --init-adapter outputs/s1_B_div_fkl_s42/adapter \
        --rlvr-dataset data/frozen/synth_v2/rlvr_train.jsonl \
        --eval-dataset data/frozen/synth_v2/test.jsonl \
        --out-dir outputs/s2_B_div_drgrpo_s42 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.common.schemas import GroupType, PredictionItem
from src.common.seed import set_seed
from src.eval.score import score_files, strict_final_answer_reward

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
    """Compute critic-free sequence-level advantages from grouped rewards [B_prompts, G].

    - `dr_grpo`: Group-mean baseline WITHOUT std division (avoids difficulty/length bias).
    - `reinforce_pp`: Global batch mean/std normalization.
    """
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D rewards [B_prompts, G], got shape {arr.shape}")
    if algorithm == "dr_grpo":
        group_mean = arr.mean(axis=1, keepdims=True)
        return arr - group_mean
    if algorithm == "reinforce_pp":
        mean = float(arr.mean())
        std = float(arr.std())
        return (arr - mean) / (std + eps)
    raise ValueError(f"Unsupported RLVR algorithm: {algorithm}")


def compute_plasticity_buckets(
    pre_correct: list[bool],
    post_correct: list[bool],
) -> dict[str, float | int]:
    """Compute ceiling-aware plasticity metrics from paired pre-RLVR and post-RLVR outcomes."""
    if len(pre_correct) != len(post_correct):
        raise ValueError("Pre and post outcome lists must have identical lengths.")
    n = len(pre_correct)
    if n == 0:
        return {
            "n": 0,
            "pre_acc": 0.0,
            "post_acc": 0.0,
            "net_gain_pp": 0.0,
            "n_pre_wrong": 0,
            "flip_to_right_rate": 0.0,
            "n_pre_right": 0,
            "forgetting_rate": 0.0,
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
        "flip_to_right_rate": round(flips / len(pre_wrong_idx), 6) if pre_wrong_idx else 0.0,
        "n_pre_right": len(pre_right_idx),
        "forgetting_rate": round(forgets / len(pre_right_idx), 6) if pre_right_idx else 0.0,
    }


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
    seed: int = 42,
    group_size: int = 8,
    total_rollout_budget: int = 64,
    kl_beta: float = 0.04,
) -> dict[str, Any]:
    """Deterministic local CPU mock RLVR run verifying advantage math, strict reward & exports."""
    t0 = time.perf_counter()
    set_seed(seed)
    rng = np.random.default_rng(seed)

    rlvr_rows = read_jsonl(rlvr_dataset)
    eval_rows = read_jsonl(eval_dataset)
    if not rlvr_rows or not eval_rows:
        raise ValueError("Both rlvr_dataset and eval_dataset must be non-empty.")

    # Simulate a binary Bernoulli policy parameter logit theta_p updated via policy gradient + KL penalty
    theta_ref = 0.0
    theta = theta_ref
    prompts_per_step = 4
    rollouts_done = 0
    opt_steps = 0
    gen_tokens = 0
    mean_rewards: list[float] = []

    while rollouts_done < total_rollout_budget:
        p_correct = 1.0 / (1.0 + np.exp(-theta))
        rewards = np.zeros((prompts_per_step, group_size), dtype=np.float64)

        for b_i in range(prompts_per_step):
            row = rlvr_rows[(opt_steps * prompts_per_step + b_i) % len(rlvr_rows)]
            gold = row["gold_answer"]
            for g_i in range(group_size):
                is_hit = bool(rng.random() < p_correct)
                raw = f"Result: \\boxed{{{gold}}}" if is_hit else f"Result: \\boxed{{{int(gold) + 1}}}"
                # Strict final-answer-only verifier
                rewards[b_i, g_i] = strict_final_answer_reward(raw, gold, is_truncated=False)
                gen_tokens += len(raw.split())

        adv = compute_advantages(rewards, algorithm=algorithm)
        # Policy gradient on Bernoulli logit + KL penalty against theta_ref
        pg_grad = float(np.mean(adv * (rewards - p_correct)))
        kl_grad = kl_beta * (theta - theta_ref)
        theta += 0.8 * (pg_grad - kl_grad)

        rollouts_done += prompts_per_step * group_size
        opt_steps += 1
        mean_rewards.append(float(rewards.mean()))

    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s2_{init_group}_{algorithm}_{rlvr_dataset.stem}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export post-RLVR predictions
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
    if pre_predictions is not None and pre_predictions.is_file():
        pre_records, _ = score_files(eval_dataset, pre_predictions)
        plasticity = {}
        for cond in sorted({r.condition for r in post_records}):
            pre_c = [r.final_correct for r in pre_records if r.condition == cond]
            post_c = [r.final_correct for r in post_records if r.condition == cond]
            if len(pre_c) == len(post_c):
                plasticity[cond] = compute_plasticity_buckets(pre_c, post_c)
        (out_dir / "plasticity.json").write_text(
            json.dumps(plasticity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    elapsed = round(time.perf_counter() - t0, 4)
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
            "gpu_seconds": elapsed,
            "gpu_model": "CPU_MOCK",
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "stage2_rlvr",
        "init_group": init_group,
        "algorithm": algorithm,
        "seed": seed,
        "rlvr_dataset": rlvr_dataset.as_posix(),
        "rlvr_dataset_sha256": sha256_file(rlvr_dataset),
        "eval_dataset": eval_dataset.as_posix(),
        "git_commit_sha": _git_sha(),
        "rlvr": {
            "group_size_G": group_size,
            "kl_beta": kl_beta,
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
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")

    return {
        "run_id": run_id,
        "algorithm": algorithm,
        "init_group": init_group,
        "total_rollouts": rollouts_done,
        "opt_steps": opt_steps,
        "predictions_path": str(pred_path),
        "cost_path": str(cost_path),
        "run_yaml_path": str(run_yaml),
        "plasticity": plasticity,
    }


def run_hf_rlvr(
    *,
    config_path: Path,
    base_config_path: Path,
    algorithm: RLVRAlgo,
    init_group: GroupType,
    init_adapter_dir: Path | None,
    rlvr_dataset: Path,
    eval_dataset: Path,
    out_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Single-GPU 48GB critic-free Dr. GRPO / REINFORCE++ loop using PyTorch + PEFT LoRA."""
    try:
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF GPU RLVR requires `torch`, `transformers`, and `peft`. "
            "Use `--mock` locally or run on the Linux 48GB GPU server."
        ) from err

    t0 = time.perf_counter()
    set_seed(seed)
    rl_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))

    student_id = str(base_cfg["models"]["student_id"])
    dtype = torch.bfloat16 if base_cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    sys_prompt = str(base_cfg["prompting"]["system_prompt"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    group_size = int(rl_cfg["rollout"]["group_size_G"])
    temp = float(rl_cfg["rollout"]["temperature"])
    top_p = float(rl_cfg["rollout"]["top_p"])
    max_new_tokens = int(rl_cfg["rollout"]["max_new_tokens"])
    total_rollout_budget = int(rl_cfg["rollout"]["total_rollout_budget"])
    kl_beta = float(rl_cfg["optimization"]["kl_beta"])
    lr = float(rl_cfg["optimization"]["learning_rate"])
    batch_prompts = int(rl_cfg["optimization"].get("batch_size_prompts", 4))

    tokenizer = AutoTokenizer.from_pretrained(student_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load frozen reference policy (each route's own Stage-1 endpoint) & trainable policy
    ref_base = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=dtype).to(device)
    if init_adapter_dir is not None and init_adapter_dir.is_dir():
        ref_model = PeftModel.from_pretrained(ref_base, str(init_adapter_dir)).merge_and_unload().eval()
    else:
        ref_model = ref_base.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    pol_base = AutoModelForCausalLM.from_pretrained(student_id, torch_dtype=dtype).to(device)
    if init_adapter_dir is not None and init_adapter_dir.is_dir():
        pol_base = PeftModel.from_pretrained(pol_base, str(init_adapter_dir)).merge_and_unload()
    pol_base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=int(base_cfg["lora"]["r"]),
        lora_alpha=int(base_cfg["lora"]["alpha"]),
        lora_dropout=float(base_cfg["lora"]["dropout"]),
        target_modules=list(base_cfg["lora"]["target_modules"]),
        task_type="CAUSAL_LM",
    )
    policy = get_peft_model(pol_base, lora_cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)

    rlvr_rows = [r for r in read_jsonl(rlvr_dataset) if r.get("condition", "q_only") == "q_only"]
    rng = np.random.default_rng(seed)

    def _format_prompt(question: str, prefix_text: str = "") -> str:
        return (
            tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + prefix_text
        )

    rollouts_done = 0
    opt_steps = 0
    gen_tokens = 0
    mean_rewards: list[float] = []

    while rollouts_done < total_rollout_budget:
        idxs = rng.integers(0, len(rlvr_rows), size=batch_prompts)
        batch_q = [rlvr_rows[int(i)] for i in idxs]
        prompts = [_format_prompt(r["question"]) for r in batch_q]
        rep_prompts = [p for p in prompts for _ in range(group_size)]
        rep_golds = [r["gold_answer"] for r in batch_q for _ in range(group_size)]

        enc = tokenizer(rep_prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        policy.eval()
        with torch.no_grad():
            gen_ids = policy.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temp,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
            )
        policy.train()

        attn_mask = (gen_ids != tokenizer.pad_token_id).long()
        resp_mask = torch.zeros_like(gen_ids)
        resp_mask[:, prompt_len:] = attn_mask[:, prompt_len:]

        rewards_flat = np.zeros(len(rep_golds), dtype=np.float64)
        for i, gold in enumerate(rep_golds):
            resp_ids = gen_ids[i, prompt_len:]
            non_pad = resp_ids[resp_ids != tokenizer.pad_token_id]
            out_toks = int(non_pad.numel())
            gen_tokens += out_toks
            is_trunc = out_toks >= max_new_tokens and (
                int(non_pad[-1].item()) != tokenizer.eos_token_id if out_toks > 0 else True
            )
            text = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
            rewards_flat[i] = strict_final_answer_reward(text, gold, is_truncated=is_trunc)

        adv_np = compute_advantages(rewards_flat.reshape(batch_prompts, group_size), algorithm=algorithm).reshape(-1)
        adv_t = torch.tensor(adv_np, dtype=torch.float32, device=device)

        # Compute sequence-level log-probs for policy and frozen ref_model
        s_logits = policy(input_ids=gen_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
        with torch.no_grad():
            r_logits = ref_model(input_ids=gen_ids, attention_mask=attn_mask).logits[:, :-1, :].float()

        targets = gen_ids[:, 1:]
        mask_shift = resp_mask[:, 1:].float()
        s_logp = F.log_softmax(s_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        r_logp = F.log_softmax(r_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        # Per-token Schulman KL estimator: exp(r - s) - (r - s) - 1
        kl_tok = torch.exp(r_logp - s_logp) - (r_logp - s_logp) - 1.0
        # Dr. GRPO divides by fixed max_new_tokens (removes length bias); REINFORCE++ by active mask sum
        denom = float(max_new_tokens) if algorithm == "dr_grpo" else mask_shift.sum(dim=-1).clamp_min(1.0)
        pg_loss = -((adv_t.unsqueeze(-1) * s_logp - kl_beta * kl_tok) * mask_shift).sum(dim=-1) / denom
        loss = pg_loss.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        rollouts_done += len(rep_golds)
        opt_steps += 1
        mean_rewards.append(float(rewards_flat.mean()))

    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    policy.save_pretrained(str(adapter_dir))

    # Evaluate on eval_dataset
    eval_rows = read_jsonl(eval_dataset)
    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"s2_{init_group}_{algorithm}_{rlvr_dataset.stem}_s{seed}_{date_tag}"
    policy.eval()
    preds: list[dict[str, Any]] = []
    for start in range(0, len(eval_rows), batch_prompts):
        batch = eval_rows[start : start + batch_prompts]
        prompts = [_format_prompt(r["question"], str(r.get("prefix_text", ""))) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = policy.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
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
                    group=init_group,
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
            "stage": "stage2_rlvr",
            "group": init_group,
            "loss_type": algorithm,
            "seed": seed,
            "dataset": rlvr_dataset.stem,
            "gen_tokens": gen_tokens,
            "teacher_fwd_tokens": 0,
            "sup_tokens": gen_tokens,
            "opt_steps": opt_steps,
            "peak_vram_gb": peak_vram,
            "gpu_seconds": elapsed,
            "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        },
    )
    return {"run_id": run_id, "total_rollouts": rollouts_done, "opt_steps": opt_steps, "peak_vram_gb": peak_vram, "predictions_path": str(pred_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-2 critic-free short-horizon RLVR (Dr. GRPO / REINFORCE++).")
    parser.add_argument("--mock", action="store_true", help="Run fast local CPU mock RLVR.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/rlvr_drgrpo_template.yaml"))
    parser.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--algorithm", choices=["dr_grpo", "reinforce_pp"], default="dr_grpo")
    parser.add_argument("--init-group", choices=["U", "SFT", "A", "B", "B_div", "C"], required=True)
    parser.add_argument("--init-adapter", type=Path, default=None)
    parser.add_argument("--pre-predictions", type=Path, default=None, help="Optional Stage-1 predictions for plasticity buckets.")
    parser.add_argument("--rlvr-dataset", type=Path, required=True)
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-rollouts", type=int, default=64)
    args = parser.parse_args()

    if args.mock or args.mode == "mock":
        res = run_mock_rlvr(
            algorithm=args.algorithm,
            init_group=args.init_group,
            rlvr_dataset=args.rlvr_dataset,
            eval_dataset=args.eval_dataset,
            out_dir=args.out_dir,
            pre_predictions=args.pre_predictions,
            seed=args.seed,
            total_rollout_budget=args.total_rollouts,
        )
    else:
        res = run_hf_rlvr(
            config_path=args.config,
            base_config_path=args.base_config,
            algorithm=args.algorithm,
            init_group=args.init_group,
            init_adapter_dir=args.init_adapter,
            rlvr_dataset=args.rlvr_dataset,
            eval_dataset=args.eval_dataset,
            out_dir=args.out_dir,
            seed=args.seed,
        )

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
