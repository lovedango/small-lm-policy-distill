"""Auto-discover run folders under `outputs/` and build `results/tables/runs_manifest.json`.

Eliminates error-prone manual authoring of 90+ paths for `src.eval.build_paper_tables`.

Usage:
    python scripts/build_runs_manifest.py --outputs-dir outputs --eval-stem test --out results/tables/runs_manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def build_manifest(outputs_dir: Path, *, eval_stem: str = "test") -> dict[str, Any]:
    """Scan `outputs/**/run.yaml` matching `eval_stem` and group artifacts by route."""
    routes: dict[str, dict[str, list[str]]] = {}

    def _ensure(route: str) -> dict[str, list[str]]:
        return routes.setdefault(
            route,
            {
                "stage1_scored": [],
                "stage1_cost": [],
                "stage2_scored": [],
                "stage2_cost": [],
                "stage2_plasticity": [],
            },
        )

    for run_yaml in sorted(outputs_dir.rglob("run.yaml")):
        rec = yaml.safe_load(run_yaml.read_text(encoding="utf-8")) or {}
        stage = str(rec.get("stage", ""))
        eval_ds = str(rec.get("eval_dataset", ""))
        if eval_stem and Path(eval_ds).stem != eval_stem:
            continue

        run_dir = run_yaml.parent
        scored = run_dir / "scored.jsonl"
        cost = run_dir / "cost.csv"
        plast = run_dir / "plasticity.json"
        if not scored.is_file():
            continue

        if stage in {"stage1_distill", "eval"}:
            group = str(rec.get("group", ""))
            if stage == "eval" and group not in {"U", "T"}:
                continue
            bucket = _ensure(group)
            bucket["stage1_scored"].append(scored.as_posix())
            if cost.is_file() and stage == "stage1_distill":
                bucket["stage1_cost"].append(cost.as_posix())
        elif stage == "stage2_rlvr":
            group = str(rec.get("init_group", rec.get("group", "")))
            bucket = _ensure(group)
            bucket["stage2_scored"].append(scored.as_posix())
            if cost.is_file():
                bucket["stage2_cost"].append(cost.as_posix())
            if plast.is_file():
                bucket["stage2_plasticity"].append(plast.as_posix())

    # Remove empty optional stage2 keys for cleanliness
    cleaned: dict[str, dict[str, list[str]]] = {}
    for route, bucket in routes.items():
        cleaned[route] = {k: sorted(v) for k, v in bucket.items() if v}

    return {"eval_stem": eval_stem, "routes": cleaned}


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-build runs_manifest.json from outputs/**/run.yaml.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--eval-stem", type=str, default="test", help="Filter runs evaluated on `<eval_stem>.jsonl`.")
    parser.add_argument("--out", type=Path, default=Path("results/tables/runs_manifest.json"))
    args = parser.parse_args()

    manifest = build_manifest(args.outputs_dir, eval_stem=args.eval_stem)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote runs manifest ({len(manifest['routes'])} routes) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
