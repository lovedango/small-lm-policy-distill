"""One-click IEEE Conference paper table & paired-stats builder (Primary Owner: 甲).

Reads per-seed `scored.jsonl` and `cost.csv` files declared in a JSON manifest and exports:
- Table II (`table2_main_distill.md` & `.tex`): Mean ± SD across seeds for all routes.
- Paired comparisons (`table2_paired_stats.md` & `.json`): B-A, B_div-B, C-B_div, C-B, B-SFT.
- Table III (`table3_rlvr_and_cost.md` & `.tex`): Stage-2 RLVR plasticity & GPU-hours ledger.
- `plot_data.json`: Clean structured summary directly consumed by `plot_paper_figures.py`.

Usage:
    python -m src.eval.build_paper_tables --manifest results/tables/runs_manifest.json --out-dir results/tables
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.common.io_utils import read_jsonl
from src.eval.stats import clustered_paired_bootstrap

PREREGISTERED_PAIRS = [
    ("A", "B"),
    ("B", "B_div"),
    ("B_div", "C"),
    ("B", "C"),
    ("SFT", "B"),
]


def _load_cost_totals(cost_paths: list[Path]) -> tuple[float, float]:
    """Return average (gpu_hours, sup_tokens) across seeds from cost.csv files."""
    gpu_hours_list: list[float] = []
    sup_toks_list: list[float] = []
    for path in cost_paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        gpu_hours_list.append(sum(float(r.get("gpu_seconds", 0.0)) for r in rows) / 3600.0)
        sup_toks_list.append(sum(float(r.get("sup_tokens", 0.0)) for r in rows))
    mean_h = float(np.mean(gpu_hours_list)) if gpu_hours_list else 0.0
    mean_tok = float(np.mean(sup_toks_list)) if sup_toks_list else 0.0
    return mean_h, mean_tok


def _extract_seed_metrics(scored_path: Path) -> dict[str, Any]:
    rows = read_jsonl(scored_path)
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    def _rate(cond_rows: list[dict[str, Any]], key: str) -> float:
        if not cond_rows:
            return 0.0
        return 100.0 * sum(bool(r.get(key)) for r in cond_rows) / len(cond_rows)

    q_rows = sorted(by_cond.get("q_only", []), key=lambda x: str(x["question_id"]))
    g_rows = sorted(by_cond.get("good_prefix", []), key=lambda x: str(x["question_id"]))
    b_rows = sorted(by_cond.get("bad_prefix", []), key=lambda x: str(x["question_id"]))

    return {
        "q_final_acc": _rate(q_rows, "final_correct"),
        "good_final_acc": _rate(g_rows, "final_correct"),
        "bad_final_acc": _rate(b_rows, "final_correct"),
        "bad_error_prop": _rate(b_rows, "error_propagated"),
        "bad_explicit_corr": _rate(b_rows, "explicit_corrected"),
        "bad_strict_rec": _rate(b_rows, "strict_recovered"),
        "trunc_rate": _rate(rows, "is_truncated"),
        "q_outcomes": [bool(r.get("final_correct")) for r in q_rows],
        "bad_final_outcomes": [bool(r.get("final_correct")) for r in b_rows],
        "bad_strict_outcomes": [bool(r.get("strict_recovered")) for r in b_rows],
    }


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean, sd


def _fmt_pm(mean: float, sd: float, *, latex: bool = False) -> str:
    sep = r" $\pm$ " if latex else " ± "
    return f"{mean:.1f}{sep}{sd:.1f}"


def build_tables_from_manifest(
    manifest: dict[str, Any],
    out_dir: Path,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate all routes in `manifest` and emit Markdown, IEEE LaTeX, and plot_data.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    routes_cfg: dict[str, Any] = manifest.get("routes", {})
    route_order = [r for r in ["U", "SFT", "A", "B", "B_div", "C", "T"] if r in routes_cfg]
    for r in routes_cfg:
        if r not in route_order:
            route_order.append(r)

    summary_rows: list[dict[str, Any]] = []
    outcomes_by_route: dict[str, dict[str, list[list[bool]]]] = {}

    for route in route_order:
        rcfg = routes_cfg[route]
        scored_paths = [Path(p) for p in rcfg.get("stage1_scored", [])]
        cost_paths = [Path(p) for p in rcfg.get("stage1_cost", [])]
        seed_data = [_extract_seed_metrics(p) for p in scored_paths]

        q_m, q_s = _mean_sd([d["q_final_acc"] for d in seed_data])
        g_m, g_s = _mean_sd([d["good_final_acc"] for d in seed_data])
        bf_m, bf_s = _mean_sd([d["bad_final_acc"] for d in seed_data])
        ep_m, ep_s = _mean_sd([d["bad_error_prop"] for d in seed_data])
        ec_m, ec_s = _mean_sd([d["bad_explicit_corr"] for d in seed_data])
        sr_m, sr_s = _mean_sd([d["bad_strict_rec"] for d in seed_data])
        tr_m, _ = _mean_sd([d["trunc_rate"] for d in seed_data])
        gpu_h, sup_toks = _load_cost_totals(cost_paths)

        outcomes_by_route[route] = {
            "q_outcomes": [d["q_outcomes"] for d in seed_data if d["q_outcomes"]],
            "bad_strict_outcomes": [d["bad_strict_outcomes"] for d in seed_data if d["bad_strict_outcomes"]],
        }

        row_entry: dict[str, Any] = {
            "route": route,
            "n_seeds": len(seed_data),
            "q_final_acc": [round(q_m, 2), round(q_s, 2)],
            "good_final_acc": [round(g_m, 2), round(g_s, 2)],
            "bad_final_acc": [round(bf_m, 2), round(bf_s, 2)],
            "bad_error_prop": [round(ep_m, 2), round(ep_s, 2)],
            "bad_explicit_corr": [round(ec_m, 2), round(ec_s, 2)],
            "bad_strict_rec": [round(sr_m, 2), round(sr_s, 2)],
            "trunc_rate": round(tr_m, 2),
            "gpu_hours": round(gpu_h, 4),
            "sup_tokens": int(round(sup_toks)),
        }

        # Optional Stage-2 RLVR metrics
        s2_scored = [Path(p) for p in rcfg.get("stage2_scored", [])]
        s2_cost = [Path(p) for p in rcfg.get("stage2_cost", [])]
        s2_plast = [Path(p) for p in rcfg.get("stage2_plasticity", [])]
        if s2_scored:
            s2_data = [_extract_seed_metrics(p) for p in s2_scored]
            s2_q_m, s2_q_s = _mean_sd([d["q_final_acc"] for d in s2_data])
            s2_sr_m, s2_sr_s = _mean_sd([d["bad_strict_rec"] for d in s2_data])
            s2_h, _ = _load_cost_totals(s2_cost)
            flips, forgets = [], []
            for pp in s2_plast:
                if pp.is_file():
                    pl = json.loads(pp.read_text(encoding="utf-8"))
                    cond_key = "q_only" if "q_only" in pl else next(iter(pl), None)
                    if cond_key:
                        flips.append(100.0 * float(pl[cond_key].get("flip_to_right_rate", 0.0)))
                        forgets.append(100.0 * float(pl[cond_key].get("forgetting_rate", 0.0)))
            row_entry["stage2"] = {
                "q_final_acc": [round(s2_q_m, 2), round(s2_q_s, 2)],
                "bad_strict_rec": [round(s2_sr_m, 2), round(s2_sr_s, 2)],
                "delta_q_pp": round(s2_q_m - q_m, 2),
                "flip_to_right_pct": round(float(np.mean(flips)), 2) if flips else None,
                "forgetting_pct": round(float(np.mean(forgets)), 2) if forgets else None,
                "rlvr_gpu_hours": round(s2_h, 4),
                "total_gpu_hours": round(gpu_h + s2_h, 4),
            }

        summary_rows.append(row_entry)

    # Compute pre-registered paired statistical tests
    paired_results: list[dict[str, Any]] = []
    for base_r, cand_r in PREREGISTERED_PAIRS:
        if base_r not in outcomes_by_route or cand_r not in outcomes_by_route:
            continue
        for metric_key, metric_label in [("q_outcomes", "q_only Final-Acc"), ("bad_strict_outcomes", "bad_prefix Strict-Rec")]:
            a_mat = outcomes_by_route[base_r][metric_key]
            b_mat = outcomes_by_route[cand_r][metric_key]
            if a_mat and b_mat and len(a_mat) == len(b_mat) and len(a_mat[0]) == len(b_mat[0]):
                res = clustered_paired_bootstrap(
                    a_mat, b_mat, label_a=base_r, label_b=cand_r, n_resamples=n_resamples, seed=seed
                )
                entry = res.to_dict()
                entry["metric"] = metric_label
                paired_results.append(entry)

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
            f"| {r['route']} | {r['n_seeds']} | {_fmt_pm(*r['q_final_acc'])} | {_fmt_pm(*r['good_final_acc'])} | "
            f"{_fmt_pm(*r['bad_final_acc'])} | {_fmt_pm(*r['bad_error_prop'])} | {_fmt_pm(*r['bad_explicit_corr'])} | "
            f"{_fmt_pm(*r['bad_strict_rec'])} | {r['gpu_hours']:.2f} |"
        )
        route_tex = r["route"].replace("_", r"\_")
        tex_t2.append(
            f"{route_tex} & {_fmt_pm(*r['q_final_acc'], latex=True)} & {_fmt_pm(*r['good_final_acc'], latex=True)} & "
            f"{_fmt_pm(*r['bad_final_acc'], latex=True)} & {_fmt_pm(*r['bad_error_prop'], latex=True)} & "
            f"{_fmt_pm(*r['bad_explicit_corr'], latex=True)} & {_fmt_pm(*r['bad_strict_rec'], latex=True)} & "
            f"{r['gpu_hours']:.2f} \\\\"
        )
    tex_t2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    (out_dir / "table2_main_distill.md").write_text("\n".join(md_t2) + "\n", encoding="utf-8")
    (out_dir / "table2_main_distill.tex").write_text("\n".join(tex_t2) + "\n", encoding="utf-8")

    # Render Paired Stats table
    md_ps = [
        "# Pre-Registered Paired Comparisons (Clustered Paired Bootstrap, 95% CI)",
        "",
        "| Comparison | Metric | Δ (pp) | 95% CI (pp) | Bootstrap p | Verdict |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for pr in paired_results:
        md_ps.append(
            f"| {pr['label_b']} − {pr['label_a']} | {pr['metric']} | {pr['delta_pp']:+.2f} | "
            f"[{pr['ci95_low_pp']:+.2f}, {pr['ci95_high_pp']:+.2f}] | {pr['bootstrap_p_value']:.4f} | **{pr['verdict']}** |"
        )
    (out_dir / "table2_paired_stats.md").write_text("\n".join(md_ps) + "\n", encoding="utf-8")
    (out_dir / "table2_paired_stats.json").write_text(json.dumps(paired_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Render Table III (RLVR Plasticity & Compute Ledger)
    s2_rows = [r for r in summary_rows if "stage2" in r]
    if s2_rows:
        md_t3 = [
            "# Table III: Stage-2 Short-Horizon RLVR Plasticity & Compute Ledger",
            "",
            "| Init Route | Pre Q-Acc (%) | Post Q-Acc (%) | Δ Q-Acc (pp) | Flip-to-Right (%) | Forgetting (%) ↓ | Total GPU-h |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        tex_t3 = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Stage-2 Short-Horizon RLVR Plasticity and Total Single-GPU Cost.}",
            r"\label{tab:rlvr_plasticity}",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"Init & Pre & Post & $\Delta$ (pp) & Flip$\uparrow$ & Forget$\downarrow$ & GPU-h \\",
            r"\midrule",
        ]
        for r in s2_rows:
            s2 = r["stage2"]
            flip_s = f"{s2['flip_to_right_pct']:.1f}" if s2["flip_to_right_pct"] is not None else "—"
            forg_s = f"{s2['forgetting_pct']:.1f}" if s2["forgetting_pct"] is not None else "—"
            md_t3.append(
                f"| {r['route']} | {r['q_final_acc'][0]:.1f} | {s2['q_final_acc'][0]:.1f} | {s2['delta_q_pp']:+.1f} | "
                f"{flip_s} | {forg_s} | {s2['total_gpu_hours']:.2f} |"
            )
            route_tex = r["route"].replace("_", r"\_")
            tex_t3.append(
                f"{route_tex} & {r['q_final_acc'][0]:.1f} & {s2['q_final_acc'][0]:.1f} & {s2['delta_q_pp']:+.1f} & "
                f"{flip_s} & {forg_s} & {s2['total_gpu_hours']:.2f} \\\\"
            )
        tex_t3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        (out_dir / "table3_rlvr_and_cost.md").write_text("\n".join(md_t3) + "\n", encoding="utf-8")
        (out_dir / "table3_rlvr_and_cost.tex").write_text("\n".join(tex_t3) + "\n", encoding="utf-8")

    plot_payload = {"routes": summary_rows, "paired_stats": paired_results}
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
