"""One-click IEEE Conference paper table & paired-stats builder (Primary Owner: 甲).

Hardened per 5-agent pre-GPU audit:
- Never converts missing/None metrics (`error_propagated` on GSM8K) into `0.0%` — emits `—`.
- Strictly asserts identical `(question_id, condition)` order before paired bootstrap; supports
  broadcasting 1-seed deterministic baselines (`U`/`T`) against K-seed trained routes.
- Reports separate `test_id` vs `test_ood` breakdowns (`table2_by_split.md`) when >1 split exists.
- Applies Holm-Bonferroni multiple-comparison adjustment across paired tests (including
  `q_only Final-Acc`, `bad_prefix Final-Acc`, `bad_prefix Error-Prop`, and `bad_prefix Strict-Rec`).
- Sums optional separate `stage1_gen_cost` with `stage1_cost` so offline Pareto costs stay honest.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.common.io_utils import read_jsonl
from src.eval.stats import clustered_paired_bootstrap, holm_bonferroni_adjust

PREREGISTERED_PAIRS = [
    ("U", "B"),
    ("A", "B"),
    ("B", "B_div"),
    ("B_div", "C"),
    ("B", "C"),
    ("SFT", "B"),
]


def _load_cost_totals(cost_paths: list[Path], extra_gen_cost_paths: list[Path] | None = None) -> tuple[float, float]:
    """Return average (gpu_hours, sup_tokens) across seeds, including optional offline gen cost."""
    def read_costs(paths):
        hours, tokens = [], []
        for path in paths:
            with path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 1:
                raise ValueError(f"Expected one cost row: {path}")
            row = rows[0]
            seconds = float(row["gpu_seconds"])
            count = int(row.get("sup_tokens") or 0)
            if not np.isfinite(seconds) or seconds < 0 or count < 0:
                raise ValueError(f"Invalid cost: {path}")
            hours.append(seconds / 3600)
            tokens.append(count)
        return (float(np.mean(hours)), float(np.mean(tokens))) if paths else (0.0, 0.0)

    mean_h, mean_tok = read_costs(cost_paths)
    if extra_gen_cost_paths:
        if len(extra_gen_cost_paths) != len(cost_paths):
            raise ValueError("Incomplete generation costs")
        mean_h += read_costs(extra_gen_cost_paths)[0]
    return mean_h, mean_tok


def _validate_manifest(routes: dict[str, Any]) -> list[int]:
    """Check complete question/stratum identity and seed order, even outside planned pairs."""
    expected = None
    seeds = None
    for route, spec in routes.items():
        for stage in ("stage1", "stage2"):
            paths = list(map(Path, spec.get(stage + "_scored", [])))
            costs = list(map(Path, spec.get(stage + "_cost", [])))
            if not paths and stage == "stage2" and not costs:
                continue
            baseline = stage == "stage1" and route in {"U", "T"}
            if not paths or (baseline and len(paths) != 1) or len(set(paths)) != len(paths):
                raise ValueError(f"Invalid scored paths for {route} {stage}")
            if (not baseline and len(paths) != len(costs)) or len(set(costs)) != len(costs):
                raise ValueError(f"Missing or duplicate costs for {route} {stage}")
            plast = list(map(Path, spec.get("stage2_plasticity", [])))
            if stage == "stage2" and (len(plast) != len(paths) or len(set(plast)) != len(paths)):
                raise ValueError(f"Missing or duplicate plasticity for {route}")
            ordered = []
            for i, path in enumerate(paths):
                rows = read_jsonl(path)
                keys = {}
                for row in rows:
                    key = (str(row["question_id"]), row["condition"])
                    if key in keys or not key[0]:
                        raise ValueError(f"Duplicate or empty key in {path}")
                    for metric in ("final_correct", "is_truncated", "strict_recovered", "error_propagated", "explicit_corrected"):
                        if row.get(metric) is None and metric not in {"final_correct", "is_truncated"}:
                            continue
                        if not isinstance(row[metric], bool):
                            raise ValueError(f"Invalid {metric} in {path}")
                    keys[key] = (row.get("split"), row.get("template_id"),
                                 row.get("error_propagated") is not None, row.get("strict_recovered") is not None)
                if not rows or (expected is not None and keys != expected):
                    raise ValueError(f"Misaligned question_ids, conditions or strata: {path}")
                expected = keys
                meta_file = path.with_name("run.yaml")
                if not meta_file.exists():
                    if len(paths) > 1:
                        raise ValueError("Multi-seed tables require adjacent run.yaml metadata")
                    continue
                meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
                expected_stage = "eval" if baseline else ("stage1_distill" if stage == "stage1" else "stage2_rlvr")
                if meta["stage"] != expected_stage or meta.get("init_group", meta.get("group")) != route:
                    raise ValueError(f"Route mismatch: {path}")
                ordered.append(int(meta["seed"]))
                if not baseline:
                    if costs[i].parent != path.parent or (stage == "stage2" and plast[i].parent != path.parent):
                        raise ValueError(f"Mismatched artifact directories: {path}")
                    with costs[i].open(encoding="utf-8", newline="") as f:
                        cost = next(csv.DictReader(f), {})
                    if cost.get("run_id") != meta["run_id"] or cost.get("seed") != str(meta["seed"]):
                        raise ValueError(f"Mismatched cost metadata: {path}")
                    if spec.get("stage1_gen_cost") and "offline_gen_gpu_seconds" in meta.get("training", {}):
                        raise ValueError("Generation cost already included in route cost")
            if not baseline:
                if len(set(ordered)) != len(ordered) or (seeds is not None and ordered != seeds):
                    raise ValueError(f"Unpaired or duplicate seeds for {route}")
                seeds = ordered
    return seeds or []


def _rate_non_null(rows: list[dict[str, Any]], key: str) -> float | None:
    valid = [r[key] for r in rows if r.get(key) is not None]
    if not valid:
        return None
    return 100.0 * sum(bool(v) for v in valid) / len(valid)


def _extract_seed_metrics(scored_path: Path, split_filter: str | None = None) -> dict[str, Any]:
    rows = read_jsonl(scored_path)
    if split_filter is not None:
        rows = [r for r in rows if str(r.get("split", "")) == split_filter]

    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    q_rows = sorted(by_cond.get("q_only", []), key=lambda x: str(x["question_id"]))
    g_rows = sorted(by_cond.get("good_prefix", []), key=lambda x: str(x["question_id"]))
    b_rows = sorted(by_cond.get("bad_prefix", []), key=lambda x: str(x["question_id"]))

    b_sr_rows = [r for r in b_rows if r.get("strict_recovered") is not None]
    b_ep_rows = [r for r in b_rows if r.get("error_propagated") is not None]

    return {
        "q_final_acc": _rate_non_null(q_rows, "final_correct"),
        "good_final_acc": _rate_non_null(g_rows, "final_correct"),
        "bad_final_acc": _rate_non_null(b_rows, "final_correct"),
        "bad_error_prop": _rate_non_null(b_rows, "error_propagated"),
        "bad_explicit_corr": _rate_non_null(b_rows, "explicit_corrected"),
        "bad_strict_rec": _rate_non_null(b_rows, "strict_recovered"),
        "trunc_rate": _rate_non_null(rows, "is_truncated"),
        "q_ids": [str(r["question_id"]) for r in q_rows],
        "q_outcomes": [bool(r.get("final_correct")) for r in q_rows],
        "bad_ids": [str(r["question_id"]) for r in b_rows],
        "bad_final_outcomes": [bool(r.get("final_correct")) for r in b_rows],
        "bad_sr_ids": [str(r["question_id"]) for r in b_sr_rows],
        "bad_strict_outcomes": [r["strict_recovered"] for r in b_sr_rows],
        "bad_ep_ids": [str(r["question_id"]) for r in b_ep_rows],
        "bad_ep_outcomes": [bool(r.get("error_propagated")) for r in b_ep_rows],
    }


def _mean_sd_nullable(values: list[float | None]) -> list[float] | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    mean = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return [round(mean, 2), round(sd, 2)]


def _fmt_pm(pair: list[float] | None, *, latex: bool = False) -> str:
    if pair is None:
        return "—"
    sep = r" $\pm$ " if latex else " ± "
    return f"{pair[0]:.1f}{sep}{pair[1]:.1f}"


def _align_seed_matrices(
    ids_a: list[list[str]],
    mat_a: list[list[bool]],
    ids_b: list[list[str]],
    mat_b: list[list[bool]],
    pair_label: str,
) -> tuple[list[list[bool]], list[list[bool]]] | None:
    if not mat_a or not mat_b or not mat_a[0] or not mat_b[0]:
        return None
    # Verify exact question_id list identity across every seed of both routes
    ref_ids = ids_a[0]
    for s_ids in ids_a[1:] + ids_b:
        if s_ids != ref_ids:
            raise ValueError(f"Misaligned question_ids in paired comparison {pair_label}: cannot pair non-identical items.")
    # Broadcast 1-seed deterministic baseline (e.g., U or T) against K-seed trained route
    if len(mat_a) == 1 and len(mat_b) > 1:
        mat_a = mat_a * len(mat_b)
    elif len(mat_b) == 1 and len(mat_a) > 1:
        mat_b = mat_b * len(mat_a)
    elif len(mat_a) != len(mat_b):
        return None
    return mat_a, mat_b


def build_tables_from_manifest(
    manifest: dict[str, Any],
    out_dir: Path,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate all routes in `manifest` and emit Markdown, IEEE LaTeX, split tables, and plot_data.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    routes_cfg: dict[str, Any] = manifest.get("routes", {})
    training_seeds = _validate_manifest(routes_cfg)
    route_order = [r for r in ["U", "SFT", "A", "B", "B_div", "C", "T"] if r in routes_cfg]
    for r in routes_cfg:
        if r not in route_order:
            route_order.append(r)

    # Detect available splits across scored files (e.g., test_id, test_ood)
    detected_splits: set[str] = set()
    for route in route_order:
        for p in routes_cfg[route].get("stage1_scored", []):
            for row in read_jsonl(Path(p)):
                sp = str(row.get("split", "")).strip()
                if sp:
                    detected_splits.add(sp)
    sorted_splits = sorted(detected_splits)

    stage2_tests = []
    summary_rows: list[dict[str, Any]] = []
    outcomes_by_route = {}
    split_outcomes = {sp: {} for sp in sorted_splits}
    split_stage2 = {sp: {} for sp in sorted_splits}
    split_tables: dict[str, list[dict[str, Any]]] = {sp: [] for sp in sorted_splits}

    for route in route_order:
        rcfg = routes_cfg[route]
        scored_paths = [Path(p) for p in rcfg.get("stage1_scored", [])]
        cost_paths = [Path(p) for p in rcfg.get("stage1_cost", [])]
        gen_cost_paths = [Path(p) for p in rcfg.get("stage1_gen_cost", [])]
        seed_data = [_extract_seed_metrics(p) for p in scored_paths]

        gpu_h, sup_toks = _load_cost_totals(cost_paths, gen_cost_paths)

        outcomes_by_route[route] = seed_data
        q_pair = _mean_sd_nullable([d["q_final_acc"] for d in seed_data])
        row_entry: dict[str, Any] = {
            "route": route,
            "n_seeds": len(seed_data),
            "q_final_acc": q_pair,
            "good_final_acc": _mean_sd_nullable([d["good_final_acc"] for d in seed_data]),
            "bad_final_acc": _mean_sd_nullable([d["bad_final_acc"] for d in seed_data]),
            "bad_error_prop": _mean_sd_nullable([d["bad_error_prop"] for d in seed_data]),
            "bad_explicit_corr": _mean_sd_nullable([d["bad_explicit_corr"] for d in seed_data]),
            "bad_strict_rec": _mean_sd_nullable([d["bad_strict_rec"] for d in seed_data]),
            "trunc_rate": (_mean_sd_nullable([d["trunc_rate"] for d in seed_data]) or [0.0, 0.0])[0],
            "gpu_hours": round(gpu_h, 4),
            "sup_tokens": int(round(sup_toks)),
        }

        for sp in sorted_splits:
            sp_data = [_extract_seed_metrics(p, split_filter=sp) for p in scored_paths]
            split_outcomes[sp][route] = sp_data
            split_tables[sp].append(
                {
                    "route": route,
                    "q_final_acc": _mean_sd_nullable([d["q_final_acc"] for d in sp_data]),
                    "bad_final_acc": _mean_sd_nullable([d["bad_final_acc"] for d in sp_data]),
                    "bad_error_prop": _mean_sd_nullable([d["bad_error_prop"] for d in sp_data]),
                    "bad_strict_rec": _mean_sd_nullable([d["bad_strict_rec"] for d in sp_data]),
                }
            )

        # Optional Stage-2 RLVR metrics
        s2_scored = [Path(p) for p in rcfg.get("stage2_scored", [])]
        s2_cost = [Path(p) for p in rcfg.get("stage2_cost", [])]
        s2_plast = [Path(p) for p in rcfg.get("stage2_plasticity", [])]
        if s2_scored:
            s2_data = [_extract_seed_metrics(p) for p in s2_scored]
            for sp in sorted_splits:
                split_stage2[sp][route] = [_extract_seed_metrics(p, sp) for p in s2_scored]
            s2_q = _mean_sd_nullable([d["q_final_acc"] for d in s2_data])
            s2_sr = _mean_sd_nullable([d["bad_strict_rec"] for d in s2_data])
            s2_h, _ = _load_cost_totals(s2_cost)
            flips, forgets, bad_forgets = [], [], []
            aligned = _align_seed_matrices(
                [d["q_ids"] for d in seed_data], [d["q_outcomes"] for d in seed_data],
                [d["q_ids"] for d in s2_data], [d["q_outcomes"] for d in s2_data],
                pair_label=f"{route}: pre/post",
            )
            if aligned is None or (route != "U" and len(seed_data) != len(s2_data)):
                raise ValueError(f"Unpaired pre/post data: {route}")
            comparison = clustered_paired_bootstrap(
                *aligned, label_a=route, label_b=f"{route}+RLVR", n_resamples=n_resamples, seed=seed
            ).to_dict()
            comparison["seeds"] = training_seeds
            stage2_tests.append(comparison)
            for pp in s2_plast:
                pl = json.loads(pp.read_text(encoding="utf-8"))
                for cond, metric, dest in (
                    ("bad_prefix", "forgetting_rate", bad_forgets),
                    ("q_only", "flip_to_right_rate", flips),
                    ("q_only", "forgetting_rate", forgets),
                ):
                    value = pl.get(cond, {}).get(metric)
                    if value is not None:
                        dest.append(100.0 * float(value))
            row_entry["stage2"] = {
                "q_final_acc": s2_q,
                "bad_strict_rec": s2_sr,
                "delta_q_pp": comparison["delta_pp"],
                "delta_stats": _mean_sd_nullable(comparison["seed_deltas_pp"]),
                "bad_forgetting": _mean_sd_nullable(bad_forgets),
                "flips": _mean_sd_nullable(flips),
                "forgets": _mean_sd_nullable(forgets),
                "flip_to_right_pct": round(float(np.mean(flips)), 2) if flips else None,
                "forgetting_pct": round(float(np.mean(forgets)), 2) if forgets else None,
                "rlvr_gpu_hours": round(s2_h, 4),
                "total_gpu_hours": round(gpu_h + s2_h, 4),
            }

        summary_rows.append(row_entry)

    # Pre-registered paired statistical tests with Holm-Bonferroni adjustment
    metric_specs = [
        ("q_ids", "q_outcomes", "q_only Final-Acc"),
        ("bad_ids", "bad_final_outcomes", "bad_prefix Final-Acc"),
        ("bad_ep_ids", "bad_ep_outcomes", "bad_prefix Error-Prop"),
        ("bad_sr_ids", "bad_strict_outcomes", "bad_prefix Strict-Rec"),
    ]
    def compare(a, b, base_r, cand_r, metrics):
        for id_k, out_k, label in metrics:
            aligned = _align_seed_matrices(
                [d[id_k] for d in a], [d[out_k] for d in a],
                [d[id_k] for d in b], [d[out_k] for d in b],
                pair_label=f"{cand_r}-{base_r} ({label})",
            )
            if aligned is None:
                continue
            res = clustered_paired_bootstrap(
                *aligned, label_a=base_r, label_b=cand_r, n_resamples=n_resamples, seed=seed
            )
            yield dict(res.to_dict(), seeds=training_seeds, metric=label)

    def stage1_pairs(by_route):
        for base_r, cand_r in PREREGISTERED_PAIRS:
            if base_r in by_route and cand_r in by_route:
                yield from compare(by_route[base_r], by_route[cand_r], base_r, cand_r, metric_specs)

    paired_results = list(stage1_pairs(outcomes_by_route))
    if len(sorted_splits) > 1:
        # These exploratory tests form one separate family, across both stages and all strata.
        strata = []
        for sp in sorted_splits:
            by_route = split_outcomes[sp]
            strata.extend(dict(rec, split=sp, stage=1) for rec in stage1_pairs(by_route))
            for route, post in split_stage2[sp].items():
                pairs = compare(by_route[route], post, route, f"{route}+RLVR", metric_specs[:1])
                strata.extend(dict(rec, split=sp, stage=2) for rec in pairs)
        adjusted = holm_bonferroni_adjust([r["bootstrap_p_value"] for r in strata])
        for rec, adj in zip(strata, adjusted, strict=True):
            rec["holm_adjusted_p"] = adj
            rec.pop("verdict")
        (out_dir / "exploratory_by_split.json").write_text(
            json.dumps(strata, indent=2) + "\n", encoding="utf-8"
        )

    if paired_results:
        adj_ps = holm_bonferroni_adjust([float(r["bootstrap_p_value"]) for r in paired_results])
        for rec, p_adj in zip(paired_results, adj_ps, strict=True):
            rec["holm_adjusted_p"] = p_adj
            rec["raw_verdict"] = rec["verdict"]
            if rec["verdict"].startswith("SIGNIFICANT_"):
                if p_adj >= 0.05:
                    rec["verdict"] = "NOT_SIGNIFICANT_AFTER_HOLM"
                elif rec["metric"] == "bad_prefix Error-Prop":
                    rec["verdict"] = "SIGNIFICANT_WORSENING" if rec["delta_pp"] > 0 else "SIGNIFICANT_IMPROVEMENT"

    # Render Table II (Markdown & IEEE LaTeX)
    md_t2 = [
        "# Table II: Stage-1 Policy Distillation Main Results (Mean ± SD across seeds)",
        "",
        "| Route | Seeds | Q-only Acc (%) | Good-Pref Acc (%) | Bad-Pref Acc (%) | Error-Prop (%) ↓ | Explicit-Corr (%) | Strict-Rec (%) | GPU-h |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_t2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Stage-1 Policy Distillation Results Across Trajectory Sources (Mean $\pm$ SD Across Seeds).}",
        r"\label{tab:main_distill}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Route & Q-only Acc & Good-Pref & Bad-Pref Acc & Error-Prop ($\downarrow$) & Explicit-Corr & Strict-Rec & GPU-h \\",
        r"\midrule",
    ]
    for r in summary_rows:
        md_t2.append(
            f"| {r['route']} | {r['n_seeds']} | {_fmt_pm(r['q_final_acc'])} | {_fmt_pm(r['good_final_acc'])} | "
            f"{_fmt_pm(r['bad_final_acc'])} | {_fmt_pm(r['bad_error_prop'])} | {_fmt_pm(r['bad_explicit_corr'])} | "
            f"{_fmt_pm(r['bad_strict_rec'])} | {r['gpu_hours']:.2f} |"
        )
        route_tex = r["route"].replace("_", r"\_")
        tex_t2.append(
            f"{route_tex} & {_fmt_pm(r['q_final_acc'], latex=True)} & {_fmt_pm(r['good_final_acc'], latex=True)} & "
            f"{_fmt_pm(r['bad_final_acc'], latex=True)} & {_fmt_pm(r['bad_error_prop'], latex=True)} & "
            f"{_fmt_pm(r['bad_explicit_corr'], latex=True)} & {_fmt_pm(r['bad_strict_rec'], latex=True)} & "
            f"{r['gpu_hours']:.2f} \\\\"
        )
    tex_t2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    (out_dir / "table2_main_distill.md").write_text("\n".join(md_t2) + "\n", encoding="utf-8")
    (out_dir / "table2_main_distill.tex").write_text("\n".join(tex_t2) + "\n", encoding="utf-8")

    # Render ID vs OOD split breakdown table when >1 split is present
    if len(sorted_splits) > 1:
        md_sp = ["# Table II-B: Split-Stratified Breakdown (`test_id` vs `test_ood`)", ""]
        for sp in sorted_splits:
            md_sp.extend(
                [
                    f"## Split: `{sp}`",
                    "",
                    "| Route | Q-only Acc (%) | Bad-Pref Acc (%) | Error-Prop (%) ↓ | Strict-Rec (%) |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ]
            )
            for row in split_tables[sp]:
                md_sp.append(
                    f"| {row['route']} | {_fmt_pm(row['q_final_acc'])} | {_fmt_pm(row['bad_final_acc'])} | "
                    f"{_fmt_pm(row['bad_error_prop'])} | {_fmt_pm(row['bad_strict_rec'])} |"
                )
            md_sp.append("")
        (out_dir / "table2_by_split.md").write_text("\n".join(md_sp), encoding="utf-8")

    # Render Paired Stats table
    md_ps = [
        "# Pre-Registered Paired Comparisons (Crossed seed/question bootstrap, 95% CI + Holm-Bonferroni)",
        "",
        f"Seed order {training_seeds or 'single run'}. McNemar p-values are descriptive, one exact test per seed.",
        "",
        "| Comparison | Metric | Δ (pp) | Per-Seed Δ | 95% CI (pp) | Raw p | Holm p | Verdict | McNemar p |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for pr in paired_results:
        p_raw_s = "<0.0001" if pr["bootstrap_p_value"] < 0.0001 else f"{pr['bootstrap_p_value']:.4f}"
        p_adj_s = "<0.0001" if pr.get("holm_adjusted_p", 1.0) < 0.0001 else f"{pr.get('holm_adjusted_p', 1.0):.4f}"
        sd_str = ", ".join(f"{d:+.1f}" for d in pr["seed_deltas_pp"])
        exact_ps = ", ".join(f"{p:.4g}" for p in pr["mcnemar_p_values_by_seed"])
        md_ps.append(
            f"| {pr['label_b']} − {pr['label_a']} | {pr['metric']} | {pr['delta_pp']:+.2f} | [{sd_str}] | "
            f"[{pr['ci95_low_pp']:+.2f}, {pr['ci95_high_pp']:+.2f}] | {p_raw_s} | {p_adj_s} | **{pr['verdict']}** | {exact_ps} |"
        )
    (out_dir / "table2_paired_stats.md").write_text("\n".join(md_ps) + "\n", encoding="utf-8")
    (out_dir / "table2_paired_stats.json").write_text(json.dumps(paired_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Render Table III (RLVR Plasticity & Compute Ledger)
    s2_rows = [r for r in summary_rows if "stage2" in r]
    if s2_rows:
        adjusted = holm_bonferroni_adjust([r["bootstrap_p_value"] for r in stage2_tests])
        for rec, adj in zip(stage2_tests, adjusted, strict=True):
            rec["holm_adjusted_p"] = adj
            rec["raw_verdict"] = rec.pop("verdict")
        (out_dir / "table3_exploratory_paired.json").write_text(
            json.dumps(stage2_tests, indent=2) + "\n", encoding="utf-8")
        md_t3 = [
            "# Table III. RLVR by starting route (mean ± sample SD)",
            "",
            "| Init | Pre Q (%) | Post Q (%) | Δ (pp) | Flip (%) | Forget (%) | Post bad strict (%) | Bad final forget (%) | GPU-h | Exploratory Holm p |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        tex_t3 = [
            r"\begin{table*}[t]", r"\centering", r"\scriptsize",
            r"\caption{RLVR results by starting route. Rates are percentages. Paired Q tests are exploratory.}",
            r"\label{tab:rlvr_plasticity}", r"\begin{tabular}{lccccccccc}", r"\toprule",
            r"Init & Pre & Post & $\Delta$ (pp) & Flip & Forget & Bad SR & Bad forget & GPU-h & Holm $p$ \\",
            r"\midrule",
        ]
        for r, adj in zip(s2_rows, adjusted, strict=True):
            s2 = r["stage2"]
            pairs = [r["q_final_acc"], s2["q_final_acc"], s2["delta_stats"], s2["flips"],
                     s2["forgets"], s2["bad_strict_rec"], s2["bad_forgetting"]]
            tail = [f"{s2['total_gpu_hours']:.2f}", f"{adj:.6f}"]
            md_t3.append("| " + " | ".join([r["route"], *map(_fmt_pm, pairs), *tail]) + " |")
            tex_t3.append(" & ".join([r["route"].replace("_", r"\_"),
                                      *[_fmt_pm(x, latex=True) for x in pairs], *tail]) + r" \\")
        tex_t3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        (out_dir / "table3_rlvr_and_cost.md").write_text("\n".join(md_t3) + "\n", encoding="utf-8")
        (out_dir / "table3_rlvr_and_cost.tex").write_text("\n".join(tex_t3) + "\n", encoding="utf-8")

    plot_payload = {"routes": summary_rows, "by_split": split_tables, "paired_stats": paired_results}
    (out_dir / "plot_data.json").write_text(json.dumps(plot_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plot_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build IEEE Markdown & LaTeX tables from scored runs.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON manifest mapping routes to scored/cost files.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    payload = build_tables_from_manifest(manifest, args.out_dir, n_resamples=args.resamples, seed=args.seed)
    print(f"[OK] Built IEEE tables for {len(payload['routes'])} routes -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
