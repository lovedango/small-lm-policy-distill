"""IEEE publication-grade figure plotter (300 DPI PNG + vector PDF, Primary Owner: 甲).

Polished per 5-agent audit:
- Excludes Teacher `T` from the student Pareto curve and plots `T` as a horizontal dashed upper-bound
  reference line (prevents `T=(0h, 90%)` from dominating all student routes).
- Adds SD error bars (`yerr`) to Fig. 3(a) Pre/Post-RLVR bars.
- Lifts Fig. 2 title (`pad=22`) so legend never overlaps title, and staggers Fig. 3(b) annotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Okabe-Ito colorblind-safe academic palette
PALETTE = {
    "navy": "#1F4E79",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "slate": "#475569",
}


def compute_pareto_frontier(points: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """Return Pareto-optimal subset minimizing x (GPU-hours) and maximizing y (performance %)."""
    sorted_pts = sorted(points, key=lambda p: (p[1], -p[2]))
    frontier: list[tuple[str, float, float]] = []
    best_y = float("-inf")
    for label, x_cost, y_perf in sorted_pts:
        if y_perf > best_y:
            frontier.append((label, x_cost, y_perf))
            best_y = y_perf
    return frontier


def _pair_val(entry: dict[str, Any], key: str) -> tuple[float, float]:
    val = entry.get(key)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return float(val[0]), float(val[1])
    return float("nan"), 0.0


def render_figures(plot_data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render Fig. 2 and Fig. 3 as 300 DPI PNG and vector PDF using Matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as err:
        raise RuntimeError("Rendering figures requires `matplotlib` (`pip install matplotlib`).") from err

    out_dir.mkdir(parents=True, exist_ok=True)
    routes = plot_data.get("routes", [])
    if not routes:
        raise ValueError("plot_data['routes'] is empty.")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    saved: list[Path] = []
    labels = [r["route"] for r in routes]
    x = np.arange(len(labels))

    # --- Fig. 2: Error-Prefix 3-Layer Decomposition (IEEE double-column 7.16 in) ---
    fig, ax = plt.subplots(figsize=(7.16, 2.95), dpi=300)
    width = 0.20
    metrics = [
        ("bad_final_acc", "E2E Final-Acc", PALETTE["navy"]),
        ("bad_error_prop", "Error-Prop (↓)", PALETTE["vermilion"]),
        ("bad_explicit_corr", "Explicit-Corr", PALETTE["sky"]),
        ("bad_strict_rec", "Strict-Recovery", PALETTE["teal"]),
    ]
    for i, (key, title, color) in enumerate(metrics):
        pairs = [_pair_val(r, key) for r in routes]
        means = [p[0] for p in pairs]
        sds = [p[1] for p in pairs]
        offset = (i - 1.5) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=sds,
            capsize=2.5,
            label=title,
            color=color,
            edgecolor="#1A202C",
            linewidth=0.4,
            error_kw={"elinewidth": 0.8, "ecolor": "#1A202C"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Bad-Prefix Error-Recovery Mechanism Decomposition (Mean ± SD)", pad=22)
    ax.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.5)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()

    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig2_error_prefix_decomposition.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)

    # --- Fig. 3: Dual-Panel (a) Stage-2 RLVR Transition & (b) Single-GPU Pareto Frontier ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95), dpi=300)

    s2_routes = [r for r in routes if "stage2" in r]
    if s2_routes:
        s2_labels = [r["route"] for r in s2_routes]
        x2 = np.arange(len(s2_labels))
        pre_pairs = [_pair_val(r, "q_final_acc") for r in s2_routes]
        post_pairs = [_pair_val(r["stage2"], "q_final_acc") for r in s2_routes]
        w2 = 0.34
        ax1.bar(
            x2 - w2 / 2,
            [p[0] for p in pre_pairs],
            yerr=[p[1] for p in pre_pairs],
            capsize=2.5,
            width=w2,
            label="Pre-RLVR (Stage 1)",
            color=PALETTE["slate"],
            error_kw={"elinewidth": 0.8, "ecolor": "#1A202C"},
        )
        ax1.bar(
            x2 + w2 / 2,
            [p[0] for p in post_pairs],
            yerr=[p[1] for p in post_pairs],
            capsize=2.5,
            width=w2,
            label="Post-RLVR (Dr. GRPO)",
            color=PALETTE["teal"],
            error_kw={"elinewidth": 0.8, "ecolor": "#1A202C"},
        )
        ax1.set_xticks(x2)
        ax1.set_xticklabels(s2_labels)
        ax1.set_ylabel("Q-only Accuracy (%)")
        ax1.set_ylim(0, 110)
        ax1.set_title("(a) Stage-2 Short-Horizon RLVR Plasticity")
        ax1.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.5)
        ax1.legend(frameon=False, loc="upper left")
    else:
        ax1.text(0.5, 0.5, "No Stage-2 RLVR data in manifest", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("(a) Stage-2 RLVR Plasticity")

    # Panel (b): Student Compute-Performance Pareto Frontier (Teacher T drawn as dashed upper bound)
    teacher_row = next((r for r in routes if r["route"] == "T"), None)
    student_routes = [r for r in routes if r["route"] != "T" and r.get("bad_strict_rec") is not None]
    pts = [(r["route"], float(r["gpu_hours"]), _pair_val(r, "bad_strict_rec")[0]) for r in student_routes]
    frontier = compute_pareto_frontier(pts)
    frontier_names = {p[0] for p in frontier}

    offsets = [(6, 5), (6, -10), (-18, 6), (6, 4), (-20, -10), (6, -8)]
    for idx_pt, (label, cost_h, perf) in enumerate(sorted(pts, key=lambda p: p[1])):
        is_opt = label in frontier_names
        ax2.scatter(
            cost_h,
            perf,
            s=48 if is_opt else 34,
            color=PALETTE["navy"] if is_opt else PALETTE["slate"],
            marker="o" if is_opt else "^",
            zorder=4,
        )
        dx, dy = offsets[idx_pt % len(offsets)]
        ax2.annotate(label, (cost_h, perf), textcoords="offset points", xytext=(dx, dy), fontsize=7.5)

    if len(frontier) >= 2:
        ax2.plot(
            [p[1] for p in frontier],
            [p[2] for p in frontier],
            linestyle="--",
            color=PALETTE["vermilion"],
            linewidth=1.2,
            label="Student Pareto Frontier",
            zorder=3,
        )
    if teacher_row is not None and teacher_row.get("bad_strict_rec") is not None:
        t_perf = _pair_val(teacher_row, "bad_strict_rec")[0]
        ax2.axhline(t_perf, linestyle=":", color=PALETTE["amber"], linewidth=1.2, label=f"Teacher 7B ({t_perf:.1f}%)")

    if len(frontier) >= 2 or teacher_row is not None:
        ax2.legend(frameon=False, loc="lower right")

    ax2.set_xlabel("Single-GPU Compute (GPU-hours)")
    ax2.set_ylabel("Bad-Prefix Strict-Recovery (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Single-GPU Cost–Recovery Pareto Frontier")
    ax2.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig3_rlvr_and_pareto.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Render IEEE 300-DPI PNG and vector PDF figures from plot_data.json.")
    parser.add_argument("--plot-data", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    payload = json.loads(args.plot_data.read_text(encoding="utf-8"))
    saved = render_figures(payload, args.out_dir)
    for path in saved:
        print(f"[OK] Saved figure -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
