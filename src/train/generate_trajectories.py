"""Offline trajectory generator for Routes A (teacher), B (student k=1), and B_div (student k=K).

Records exact source model/checkpoint identity and writes a SHA-256 sidecar `.meta.json`
so 甲 can audit that B / B_div trajectories strictly originate from the frozen initial student.

Usage:
    # Local CPU mock check:
    python -m src.train.generate_trajectories --mock --group B_div --num-samples 4 \
        --dataset data/samples/sample_12.jsonl --out outputs/traj_Bdiv_mock.jsonl

    # Cloud Linux 48GB GPU run:
    python -m src.train.generate_trajectories --mode hf --config configs/base.yaml \
        --group A --num-samples 1 --dataset data/frozen/synth_v2/train.jsonl \
        --out outputs/trajectories/traj_A_s42.jsonl --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.common.io_utils import read_jsonl, sha256_file, write_jsonl
from src.common.seed import set_seed
from src.eval.score import strict_final_answer_reward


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
    set_seed(seed)
    rng = random.Random(seed)
    rows = read_jsonl(dataset_path)
    source_model = "mock-teacher-7b" if group in {"A", "SFT"} else "mock-student-1.5b"

    trajectories: list[dict[str, Any]] = []
    for row in rows:
        if row.get("condition", "q_only") != "q_only":
            continue
        qid = str(row["question_id"])
        gold_ans = row["gold_answer"]
        gold_inter = row.get("gold_intermediate", 0)
        for k in range(num_samples):
            # Simulate diverse student/teacher trajectories
            is_right = (group in {"A", "SFT"}) or (rng.random() < 0.6)
            if is_right:
                resp = f"Step 1: intermediate = {gold_inter} (sample {k}). Final answer: \\boxed{{{gold_ans}}}."
            else:
                wrong_val = int(gold_inter) + rng.choice([-2, -1, 1, 2]) if isinstance(gold_inter, int) else 0
                wrong_ans = int(gold_ans) + rng.choice([-3, 3]) if isinstance(gold_ans, int) else 0
                resp = f"Step 1: intermediate = {wrong_val} (sample {k}). Final answer: \\boxed{{{wrong_ans}}}."

            if filter_correct and strict_final_answer_reward(resp, gold_ans, is_truncated=False) < 1.0:
                continue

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
                    "output_tokens": len(resp.split()),
                    "is_truncated": False,
                }
            )

    written = write_jsonl(out_path, trajectories)
    meta = {
        "group": group,
        "source_model_id": source_model,
        "source_checkpoint_tag": f"{source_model}@step0_frozen",
        "num_samples_per_question": num_samples,
        "filter_correct": filter_correct,
        "seed": seed,
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": sha256_file(dataset_path),
        "num_trajectories": len(trajectories),
        "trajectory_file_sha256": sha256_file(written),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta_path = written.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def generate_hf_trajectories(
    config_path: Path,
    dataset_path: Path,
    out_path: Path,
    *,
    group: str,
    num_samples: int,
    seed: int,
    batch_size: int = 8,
    temperature: float = 0.7,
    filter_correct: bool = False,
) -> dict[str, Any]:
    """Generate offline trajectories using HuggingFace CausalLM on Linux GPU."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF trajectory generation requires `torch` and `transformers`. "
            "Use `--mock` on local CPU, or run on the Linux GPU server."
        ) from err

    set_seed(seed)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_id = cfg["models"]["teacher_id"] if group in {"A", "SFT"} else cfg["models"]["student_id"]
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    max_new_tokens = int(cfg["prompting"].get("max_new_tokens_synth", 320))
    sys_prompt = str(cfg["prompting"]["system_prompt"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    rows = [r for r in read_jsonl(dataset_path) if r.get("condition", "q_only") == "q_only"]

    trajectories: list[dict[str, Any]] = []
    for k in range(num_samples):
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["question"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=max(temperature, 1e-5),
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )

            for idx, r in enumerate(batch):
                resp_ids = gen[idx, prompt_len:]
                # Strip trailing pad tokens
                non_pad = resp_ids[resp_ids != tokenizer.pad_token_id]
                out_toks = int(non_pad.numel())
                is_trunc = out_toks >= max_new_tokens and (
                    int(non_pad[-1].item()) != tokenizer.eos_token_id if out_toks > 0 else True
                )
                resp_text = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
                if filter_correct and strict_final_answer_reward(resp_text, r["gold_answer"], is_truncated=is_trunc) < 1.0:
                    continue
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
                        "output_tokens": out_toks,
                        "is_truncated": bool(is_trunc),
                    }
                )

    written = write_jsonl(out_path, trajectories)
    meta = {
        "group": group,
        "source_model_id": model_id,
        "source_checkpoint_tag": f"{model_id}@step0_frozen",
        "num_samples_per_question": num_samples,
        "filter_correct": filter_correct,
        "seed": seed,
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": sha256_file(dataset_path),
        "num_trajectories": len(trajectories),
        "trajectory_file_sha256": sha256_file(written),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    written.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate offline trajectories for A, SFT, B, or B_div.")
    parser.add_argument("--mock", action="store_true", help="Run offline mock generator on CPU.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--group", choices=["SFT", "A", "B", "B_div"], required=True)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--filter-correct", action="store_true", help="Keep only exact-answer trajectories (for SFT).")
    args = parser.parse_args()

    if args.mock or args.mode == "mock":
        meta = generate_mock_trajectories(
            args.dataset,
            args.out,
            group=args.group,
            num_samples=args.num_samples,
            seed=args.seed,
            filter_correct=args.filter_correct,
        )
    else:
        meta = generate_hf_trajectories(
            args.config,
            args.dataset,
            args.out,
            group=args.group,
            num_samples=args.num_samples,
            seed=args.seed,
            batch_size=args.batch_size,
            temperature=args.temperature,
            filter_correct=args.filter_correct,
        )

    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
