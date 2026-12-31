"""Standalone high-throughput evaluation CLI for Teacher (T), Initial Student (U), and LoRA checkpoints.

Fills the critical Step-3 Pilot & Public Benchmark evaluation gap:
- Runs Teacher `T` or Initial Student `U` on `pilot.jsonl`, `valid.jsonl`, `test.jsonl`.
- Runs any saved Stage-1 or Stage-2 LoRA adapter (`--adapter-dir`) on `SVAMP`, `GSM8K`,
  and `gsm8k_bad_prefix.jsonl` at high batch size (`eval_batch_size=64` on 48GB L40S).
- Respects `prefix_mode` (`assistant_prefill` | `user_draft`) from `configs/base.yaml`,
  explicitly locks `repetition_penalty=1.0`, auto-runs `score_files`, and writes
  `predictions.jsonl`, `scored.jsonl`, `summary.json`, `cost.csv`, and `run.yaml`.

Usage:
    # Local CPU mock check:
    python -m src.eval.run_eval --mock --role teacher --group T \
        --dataset data/samples/sample_12_schema.jsonl --out-dir outputs/eval_T_mock

    # Cloud 48GB GPU Pilot & Public Eval:
    python -m src.eval.run_eval --mode hf --config configs/base.yaml --role teacher --group T \
        --dataset data/frozen/synth_v3/pilot.jsonl --out-dir outputs/pilot_teacher
    python -m src.eval.run_eval --mode hf --config configs/base.yaml --role student --group B_div \
        --adapter-dir outputs/s1_B_div_fkl_s42/adapter \
        --dataset data/raw/public/gsm8k_test.jsonl --out-dir outputs/eval_B_div_gsm8k_s42
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.common.io_utils import ensure_new_run, read_jsonl, sha256_file, write_jsonl
from src.common.prompting import extract_eos_token_ids, format_chat_prompt, trim_generated_ids
from src.common.revisions import REVISIONS
from src.common.schemas import GroupType, PredictionItem
from src.common.seed import set_seed
from src.eval.score import score_files
from src.train.run_distill import _maybe_export_run_yaml
from src.train.verify_vocab import configure_generation_vocab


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


def run_mock_eval(
    *,
    dataset_path: Path,
    out_dir: Path,
    role: str = "student",
    group: GroupType = "U",
    seed: int = 42,
    accuracy_hint: float = 0.5,
    export_config_dir: Path | None = None,
) -> dict[str, Any]:
    """Deterministic local CPU mock evaluator writing all 5 standard evaluation artifacts."""
    ensure_new_run(out_dir)
    if (role == "teacher") != (group == "T"):
        raise ValueError("Teacher must use group T and vice versa")
    t0 = time.perf_counter()
    set_seed(seed)
    rows = read_jsonl(dataset_path)
    if not rows:
        raise ValueError(f"Empty dataset: {dataset_path}")

    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"eval_mock_{group}_{dataset_path.stem}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds: list[dict[str, Any]] = []
    total_toks = 0
    for idx, row in enumerate(rows):
        cond = row["condition"]
        gold_ans = row["gold_answer"]
        gold_inter = row.get("gold_intermediate")
        trap_ans = row.get("trap_answer")
        should_solve = (role == "teacher") or ((idx % 10) / 10.0 < accuracy_hint)

        if should_solve:
            if cond == "bad_prefix" and gold_inter is not None:
                raw_out = f"Correction: {gold_inter}. Final answer: \\boxed{{{gold_ans}}}."
            else:
                raw_out = f"Step 1 complete. Final answer: \\boxed{{{gold_ans}}}."
        else:
            wrong_final = trap_ans if (cond == "bad_prefix" and trap_ans is not None) else f"{gold_ans}9"
            raw_out = f"Continuing directly gives \\boxed{{{wrong_final}}}."

        n_tok = len(raw_out.split())
        total_toks += n_tok
        preds.append(
            PredictionItem(
                run_id=run_id,
                question_id=str(row["question_id"]),
                condition=cond,
                group=group,
                seed=seed,
                raw_output=raw_out,
                is_truncated=False,
                output_tokens=n_tok,
            ).to_dict()
        )

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    _, summary = score_files(dataset_path, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json")
    elapsed = round(time.perf_counter() - t0, 4)

    cost_path = out_dir / "cost.csv"
    _write_cost_csv(
        cost_path,
        {
            "run_id": run_id,
            "stage": "eval",
            "group": group,
            "loss_type": "eval",
            "seed": seed,
            "dataset": dataset_path.stem,
            "gen_tokens": total_toks,
            "teacher_fwd_tokens": 0,
            "sup_tokens": 0,
            "opt_steps": 0,
            "peak_vram_gb": 0.0,
            "gpu_seconds": elapsed,
            "gpu_model": "CPU_MOCK",
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "eval",
        "group": group,
        "role": role,
        "seed": seed,
        "eval_dataset": dataset_path.as_posix(),
        "eval_dataset_sha256": sha256_file(dataset_path),
        "git_commit_sha": _git_sha(),
        "eval_summary": summary,
        "artifacts": {
            "predictions_path": pred_path.as_posix(),
            "predictions_sha256": sha256_file(pred_path),
            "scored_path": (out_dir / "scored.jsonl").as_posix(),
            "summary_path": (out_dir / "summary.json").as_posix(),
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _maybe_export_run_yaml(run_yaml, run_id, export_config_dir)
    return {
        "run_id": run_id,
        "predictions_path": str(pred_path),
        "scored_path": str(out_dir / "scored.jsonl"),
        "summary_path": str(out_dir / "summary.json"),
        "cost_path": str(cost_path),
        "run_yaml_path": str(run_yaml),
        "summary": summary,
    }


def _verify_adapter(adapter: Path, group: str, seed: int, model_id: str, config_sha: str) -> str:
    """Bind a project checkpoint to its actual training run, including RLVR from U."""
    source = yaml.safe_load((adapter.parent / "run.yaml").read_text(encoding="utf-8"))
    stage = source["stage"]
    if stage not in {"stage1_distill", "stage2_rlvr"} or (group == "U" and stage != "stage2_rlvr"):
        raise ValueError("Invalid checkpoint stage for this group")
    if source.get("init_group", source.get("group")) != group or source["seed"] != seed:
        raise ValueError("Adapter group/seed mismatch")
    if source["base_config_sha256"] != config_sha:
        raise ValueError("Adapter training configuration mismatch")
    if source["student_base_model_id"] != model_id:
        raise ValueError("Adapter base model mismatch")
    for key, name in (("model", "adapter_model.safetensors"), ("config", "adapter_config.json")):
        if sha256_file(adapter / name) != source["artifacts"][f"adapter_{key}_sha256"]:
            raise ValueError(f"Changed adapter {key}")
    return stage


def run_hf_eval(
    *,
    config_path: Path,
    dataset_path: Path,
    out_dir: Path,
    role: str,
    group: GroupType,
    adapter_dir: Path | None = None,
    seed: int = 42,
    batch_size: int | None = None,
    max_new_tokens: int | None = None,
    export_config_dir: Path | None = None,
) -> dict[str, Any]:
    """High-throughput GPU evaluation for Teacher (T), Initial Student (U), or LoRA adapters."""
    if (role == "teacher") != (group == "T"):
        raise ValueError("Teacher must use group T and vice versa")
    ensure_new_run(out_dir)
    if role not in {"teacher", "student"}:
        raise ValueError("Invalid role")
    if adapter_dir is None and group not in {"U", "T"}:
        raise ValueError("Trained groups require an adapter")
    if group == "T" and adapter_dir is not None:
        raise ValueError("Teacher cannot use a student adapter")
    if any(x is not None and x <= 0 for x in (batch_size, max_new_tokens)):
        raise ValueError("Positive batch size and generation limit required")
    if adapter_dir is not None and not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    is_teacher = role == "teacher"
    model_id = str(cfg["models"]["teacher_id"] if is_teacher else cfg["models"]["student_id"])
    source_stage = "baseline"
    if adapter_dir is not None:
        source_stage = _verify_adapter(adapter_dir, group, seed, model_id, sha256_file(config_path))

    try:
        import torch
        from peft import PeftModel
        from tqdm import tqdm
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as err:
        raise RuntimeError(
            "HF GPU evaluation requires `torch`, `transformers`, `peft`, and `tqdm`. "
            "Use `--mock` locally or run on the Linux GPU server."
        ) from err

    set_seed(seed)
    dtype = torch.bfloat16 if cfg["models"].get("dtype", "bfloat16") == "bfloat16" else torch.float16
    attn_impl = str(cfg["models"].get("attn_implementation", "sdpa"))
    sys_prompt = str(cfg["prompting"]["system_prompt"])
    prefix_mode = cfg["prompting"].get("prefix_mode", "assistant_prefill")
    rep_pen = float(cfg["prompting"].get("repetition_penalty", 1.0))

    # Automatically select 512 tokens for public benchmarks (GSM8K / SVAMP) and 320 for synth
    ds_name_low = dataset_path.name.lower()
    default_max_new = (
        int(cfg["prompting"].get("max_new_tokens_public", 512))
        if ("gsm8k" in ds_name_low or "svamp" in ds_name_low)
        else int(cfg["prompting"].get("max_new_tokens_synth", 320))
    )
    eff_max_new = max_new_tokens or default_max_new
    eff_bs = batch_size or int(
        cfg["distillation"].get("teacher_eval_batch_size", 32) if is_teacher else cfg["distillation"].get("eval_batch_size", 64)
    )
    if eff_bs <= 0 or eff_max_new <= 0 or rep_pen != 1.0:
        raise ValueError("Expected positive batch size, length and repetition_penalty=1.0")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=REVISIONS.get(model_id))
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=REVISIONS.get(model_id),
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
    ).to(device)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base_model, str(adapter_dir)).eval()
    else:
        model = base_model.eval()
    model.config.use_cache = True
    eos_ids = extract_eos_token_ids(tokenizer, model)
    active_vocab = configure_generation_vocab(model, tokenizer)

    rows = read_jsonl(dataset_path)
    if not rows:
        raise ValueError(f"Empty dataset: {dataset_path}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    date_tag = datetime.now().strftime("%Y%m%d")
    run_id = f"eval_{source_stage}_{group}_{dataset_path.stem}_s{seed}_{date_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds: list[dict[str, Any]] = []
    total_toks = 0

    for start in tqdm(range(0, len(rows), eff_bs), desc=f"Eval {group} on {dataset_path.stem}"):
        batch = rows[start : start + eff_bs]
        prompts = [
            format_chat_prompt(
                tokenizer,
                system_prompt=sys_prompt,
                question=str(r["question"]),
                prefix_text=r.get("prefix_text"),
                prefix_mode=prefix_mode,
            )
            for r in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False, add_special_tokens=False).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=eff_max_new,
                do_sample=False,
                logits_to_keep=1,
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
                max_new_tokens=eff_max_new,
            )
            total_toks += len(trimmed)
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

    elapsed = round(time.perf_counter() - t0, 3)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    gpu_model = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    pred_path = write_jsonl(out_dir / "predictions.jsonl", preds)
    _, summary = score_files(dataset_path, pred_path, out_dir / "scored.jsonl", out_dir / "summary.json")

    cost_path = out_dir / "cost.csv"
    _write_cost_csv(
        cost_path,
        {
            "run_id": run_id,
            "stage": "eval",
            "group": group,
            "loss_type": "eval",
            "seed": seed,
            "dataset": dataset_path.stem,
            "gen_tokens": total_toks,
            "teacher_fwd_tokens": 0,
            "sup_tokens": 0,
            "opt_steps": 0,
            "peak_vram_gb": peak_vram,
            "gpu_seconds": elapsed,
            "gpu_model": gpu_model,
        },
    )

    run_record = {
        "run_id": run_id,
        "stage": "eval",
        "source_stage": source_stage,
        "base_config_sha256": sha256_file(config_path),
        "eval_batch_size": eff_bs,
        "active_vocab_size": active_vocab,
        "group": group,
        "role": role,
        "model_id": model_id,
        "adapter_dir": adapter_dir.as_posix() if adapter_dir else None,
        "prefix_mode": prefix_mode,
        "max_new_tokens": eff_max_new,
        "seed": seed,
        "eval_dataset": dataset_path.as_posix(),
        "eval_dataset_sha256": sha256_file(dataset_path),
        "git_commit_sha": _git_sha(),
        "eval_gpu_seconds": elapsed,
        "peak_vram_gb": peak_vram,
        "eval_summary": summary,
        "artifacts": {
            "predictions_path": pred_path.as_posix(),
            "predictions_sha256": sha256_file(pred_path),
            "scored_path": (out_dir / "scored.jsonl").as_posix(),
            "summary_path": (out_dir / "summary.json").as_posix(),
            "cost_csv_path": cost_path.as_posix(),
        },
    }
    run_yaml = out_dir / "run.yaml"
    run_yaml.write_text(yaml.safe_dump(run_record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _maybe_export_run_yaml(run_yaml, run_id, export_config_dir)
    return {
        "run_id": run_id,
        "eval_gpu_seconds": elapsed,
        "peak_vram_gb": peak_vram,
        "scored_path": str(out_dir / "scored.jsonl"),
        "summary": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone high-throughput model/adapter evaluator.")
    parser.add_argument("--mock", action="store_true", help="Run local CPU mock evaluation.")
    parser.add_argument("--mode", choices=["mock", "hf"], default="mock")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--role", choices=["teacher", "student"], default="student")
    parser.add_argument("--group", choices=["U", "T", "SFT", "A", "B", "B_div", "C"], required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--export-config-dir", type=Path, default=None)
    parser.add_argument("--batch-size", "--eval-batch-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mock and args.mode == "hf":
        parser.error("--mock conflicts with --mode hf")
    if args.mode == "mock" and args.adapter_dir is not None:
        parser.error("Evaluating adapters requires --mode hf")
    if args.mock or args.mode == "mock":
        res = run_mock_eval(
            dataset_path=args.dataset,
            out_dir=args.out_dir,
            role=args.role,
            group=args.group,
            seed=args.seed,
            export_config_dir=args.export_config_dir,
        )
    else:
        res = run_hf_eval(
            config_path=args.config,
            dataset_path=args.dataset,
            out_dir=args.out_dir,
            role=args.role,
            group=args.group,
            adapter_dir=args.adapter_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            export_config_dir=args.export_config_dir,
        )

    print(yaml.safe_dump(res, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
