"""Aggregate all per-run `cost.csv` and offline trajectory `*.cost.csv` files into `results/tables/cost_ledger.csv`.

Usage:
    python scripts/aggregate_cost_ledger.py --outputs-dir outputs --out results/tables/cost_ledger.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import yaml

FIELDNAMES = [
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
    "eval_gpu_seconds",
    "unique_compute_seconds",
    "accounting",
    "scope",
]


def aggregate_costs(outputs_dir: Path, out_csv: Path) -> int:
    """Scan `outputs/**/*cost.csv`, deduplicate by `run_id`, and write unified CSV ledger."""
    by_run_id: dict[str, dict[str, str]] = {}
    for csv_path in sorted(outputs_dir.rglob("*cost.csv")):
        if not csv_path.is_file() or "interrupted" in csv_path.relative_to(outputs_dir).parts:
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
            if len(rows) != 1:
                raise ValueError(f"Expected one cost row: {csv_path}")
            row = rows[0]
            rid = str(row.get("run_id", "")).strip()
            if not rid:
                raise ValueError(f"Missing run ID in {csv_path}")
            if rid in by_run_id:
                raise ValueError(f"Duplicate run_id {rid} in {csv_path}")
            by_run_id[rid] = {k: str(row.get(k, "")) for k in FIELDNAMES}
            seconds = float(row["gpu_seconds"])
            unique = seconds
            evaluation = 0.0
            if row["stage"] in {"stage1_distill", "stage2_rlvr"}:
                metadata = yaml.safe_load(
                    csv_path.with_name("run.yaml").read_text(encoding="utf-8")
                )
                if metadata["run_id"] != rid:
                    raise ValueError(f"Wrong run.yaml: {csv_path}")
                training = metadata["training" if row["stage"] == "stage1_distill" else "rlvr"]
                evaluation = float(training.get("eval_gpu_seconds", 0))
                unique = float(training.get("train_gpu_seconds", seconds)) + evaluation
            elif row["stage"] == "eval":
                evaluation = seconds
            elif row["stage"] == "stage1_offline_gen":
                meta = json.loads(
                    csv_path.with_name(
                        csv_path.name.removesuffix(".cost.csv") + ".meta.json"
                    ).read_text(encoding="utf-8")
                )
                if meta.get("derived_from_sha256"):
                    unique = 0.0  # CPU-filtered SFT shares A generation.
            if any(not math.isfinite(v) or v < 0 for v in (seconds, evaluation, unique)):
                raise ValueError(f"Invalid cost: {csv_path}")
            by_run_id[rid]["unique_compute_seconds"] = str(round(unique, 6))
            by_run_id[rid]["eval_gpu_seconds"] = str(evaluation)
            parent = csv_path.parent.name
            by_run_id[rid]["scope"] = (
                "preflight"
                if parent.startswith(("stress_", "pilot_"))
                else "ablation"
                if parent.startswith("ablation_")
                else "public"
                if parent.startswith("pub_")
                else "main"
            )
            by_run_id[rid]["accounting"] = {
                "stage1_offline_gen": "detail_included_in_stage1",
                "stage1_distill": "route_cost_including_shared_generation_excluding_eval",
                "stage2_rlvr": "training_only_excluding_eval",
            }.get(row.get("stage"), "standalone")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for rid in sorted(by_run_id):
            writer.writerow(by_run_id[rid])
    return len(by_run_id)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate all outputs/**/*cost.csv into results/tables/cost_ledger.csv."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/cost_ledger.csv"))
    args = parser.parse_args()

    n_rows = aggregate_costs(args.outputs_dir, args.out)
    print(f"[OK] Aggregated {n_rows} unique run cost rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
