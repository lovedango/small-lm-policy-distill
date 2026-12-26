"""Aggregate all per-run `cost.csv` and offline trajectory `*.cost.csv` files into `results/tables/cost_ledger.csv`.

Usage:
    python scripts/aggregate_cost_ledger.py --outputs-dir outputs --out results/tables/cost_ledger.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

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
]


def aggregate_costs(outputs_dir: Path, out_csv: Path) -> int:
    """Scan `outputs/**/*cost.csv`, deduplicate by `run_id`, and write unified CSV ledger."""
    by_run_id: dict[str, dict[str, str]] = {}
    for csv_path in sorted(outputs_dir.rglob("*cost.csv")):
        if not csv_path.is_file():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rid = str(row.get("run_id", "")).strip()
                if not rid:
                    continue
                by_run_id[rid] = {k: str(row.get(k, "")) for k in FIELDNAMES}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for rid in sorted(by_run_id):
            writer.writerow(by_run_id[rid])
    return len(by_run_id)


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate all outputs/**/*cost.csv into results/tables/cost_ledger.csv.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/cost_ledger.csv"))
    args = parser.parse_args()

    n_rows = aggregate_costs(args.outputs_dir, args.out)
    print(f"[OK] Aggregated {n_rows} unique run cost rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
