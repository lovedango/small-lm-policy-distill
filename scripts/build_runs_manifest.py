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

    runs = {}
    rollouts = {}
    seen: set[tuple[str, str, int]] = set()
    datasets: set[tuple[str, str]] = set()
    seed_by_dir: dict[Path, int] = {}
    for run_yaml in sorted(outputs_dir.rglob("run.yaml")):
        if "interrupted" in run_yaml.relative_to(outputs_dir).parts:
            continue
        rec = yaml.safe_load(run_yaml.read_text(encoding="utf-8")) or {}
        stage = str(rec.get("stage", ""))
        eval_ds = str(rec.get("eval_dataset", ""))
        if eval_stem and Path(eval_ds).stem != eval_stem:
            continue

        if stage not in {"stage1_distill", "stage2_rlvr", "eval"}:
            continue
        route = str(rec.get("init_group", rec.get("group", "")))
        if stage == "eval" and (route not in {"U", "T"} or rec.get("adapter_dir")):
            continue
        if stage == "stage1_distill" and rec.get("loss_type") != (
            "sft" if route == "SFT" else "forward_kl"
        ):
            continue  # Ablations have a separate analysis.
        if stage == "stage2_rlvr" and rec.get("algorithm") != "dr_grpo":
            continue
        datasets.add((eval_ds, rec.get("eval_dataset_sha256", "")))
        seed_by_dir[run_yaml.parent] = int(rec["seed"])
        key = (stage, route, int(rec["seed"]))
        if len(datasets) != 1 or key in seen:
            raise ValueError(f"Mixed datasets or duplicate stage/route/seed: {run_yaml}")
        seen.add(key)
        runs[key] = rec
        if stage == "stage2_rlvr":
            digest = rec["rlvr"].get("sampled_question_ids_sha256")
            if "student_base_model_id" in rec and not digest:
                raise ValueError("Missing RLVR prompt fingerprint")
            protocol = (rec["rlvr_dataset_sha256"], digest, rec["rlvr"]["total_rollouts"])
            if rollouts.setdefault(key[-1], protocol) != protocol:
                raise ValueError(f"Unpaired RLVR prompts or budget: {run_yaml}")
        run_dir = run_yaml.parent
        scored = run_dir / "scored.jsonl"
        cost = run_dir / "cost.csv"
        plast = run_dir / "plasticity.json"
        if not scored.is_file() or not cost.is_file():
            raise ValueError(f"Incomplete run: {run_dir}")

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
            if not plast.is_file():
                raise ValueError(f"Missing paired plasticity: {run_dir}")
            bucket["stage2_plasticity"].append(plast.as_posix())

    for stage in ("stage1_distill", "stage2_rlvr"):
        seed_sets = {
            frozenset(s for st, r, s in seen if st == stage and r == group)
            for kind, group, _ in seen
            if kind == stage
        }
        if len(seed_sets) > 1:
            raise ValueError(f"Unpaired seeds in {stage}")
    for kind, group, seed in seen:
        if kind == "stage2_rlvr" and group != "U" and ("stage1_distill", group, seed) not in seen:
            raise ValueError(f"Missing paired Stage-1 for {group}, seed {seed}")
    for (stage, route, seed), rec in runs.items():
        if stage != "stage2_rlvr":
            continue
        source = rec.get("pre_rlvr") or {}
        key = ("eval", "U", 42) if route == "U" else ("stage1_distill", route, seed)
        first_run = runs.get(key, {})
        if (
            not source.get("run_id")
            or first_run.get("run_id") != source["run_id"]
            or source.get("seed") != key[-1]
        ):
            raise ValueError(f"Unpaired RLVR source for {route}, seed {seed}")
        for field in ("predictions_sha256", "adapter_config_sha256", "adapter_model_sha256"):
            expected = first_run.get("artifacts", {}).get(field)
            if expected and source.get(field) != expected:
                raise ValueError(f"Mismatched RLVR {field} for {route}, seed {seed}")
    for route in routes:
        first = {s for st, r, s in seen if r == route and st != "stage2_rlvr"}
        second = {s for st, r, s in seen if r == route and st == "stage2_rlvr"}
        if route in ("U", "T") and len(first) != 1:
            raise ValueError(f"Expected exactly one deterministic baseline: {route}")
        if second and route != "U" and first != second:
            raise ValueError(f"Unpaired pre/post seeds for {route}")
    # Remove empty optional stage2 keys for cleanliness
    cleaned: dict[str, dict[str, list[str]]] = {}
    for route, bucket in routes.items():
        cleaned[route] = {
            k: sorted(v, key=lambda p: seed_by_dir[Path(p).parent]) for k, v in bucket.items() if v
        }

    return {"eval_stem": eval_stem, "routes": cleaned}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-build runs_manifest.json from outputs/**/run.yaml."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--eval-stem",
        type=str,
        default="test",
        help="Filter runs evaluated on `<eval_stem>.jsonl`.",
    )
    parser.add_argument("--out", type=Path, default=Path("results/tables/runs_manifest.json"))
    args = parser.parse_args()

    manifest = build_manifest(args.outputs_dir, eval_stem=args.eval_stem)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote runs manifest ({len(manifest['routes'])} routes) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
