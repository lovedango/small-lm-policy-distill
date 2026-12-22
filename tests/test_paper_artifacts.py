"""Unit tests for IEEE paper table generation, paired stats aggregation, and Pareto plotting."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

from src.common.io_utils import write_jsonl
from src.eval.build_paper_tables import build_tables_from_manifest
from src.eval.plot_paper_figures import compute_pareto_frontier, render_figures


def _write_mock_scored(path: Path, q_flags: list[bool], bad_rec_flags: list[bool]) -> None:
    rows = []
    for idx, (q_ok, b_ok) in enumerate(zip(q_flags, bad_rec_flags, strict=True), start=1):
        qid = f"q_{idx:03d}"
        rows.append(
            {
                "question_id": qid,
                "condition": "q_only",
                "final_correct": q_ok,
                "is_truncated": False,
                "parse_failed": False,
            }
        )
        rows.append(
            {
                "question_id": qid,
                "condition": "good_prefix",
                "final_correct": True,
                "is_truncated": False,
                "parse_failed": False,
            }
        )
        rows.append(
            {
                "question_id": qid,
                "condition": "bad_prefix",
                "final_correct": b_ok,
                "error_propagated": not b_ok,
                "explicit_corrected": b_ok,
                "strict_recovered": b_ok,
                "is_truncated": False,
                "parse_failed": False,
            }
        )
    write_jsonl(path, rows)


def _write_mock_cost(path: Path, gpu_seconds: float, sup_tokens: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "gpu_seconds", "sup_tokens"])
        w.writeheader()
        w.writerow({"run_id": path.stem, "gpu_seconds": gpu_seconds, "sup_tokens": sup_tokens})


def test_pareto_frontier_computation() -> None:
    pts = [("U", 0.0, 20.0), ("A", 2.0, 50.0), ("B", 2.5, 65.0), ("B_div", 3.0, 78.0), ("C", 9.0, 75.0)]
    frontier = compute_pareto_frontier(pts)
    assert [p[0] for p in frontier] == ["U", "A", "B", "B_div"]  # C is dominated by B_div


def test_build_tables_and_optional_figure_rendering(tmp_path: Path) -> None:
    manifest: dict[str, object] = {"routes": {}}
    configs = {
        "A": ([True] * 5 + [False] * 5, [True] * 4 + [False] * 6, 7200.0),
        "B": ([True] * 7 + [False] * 3, [True] * 6 + [False] * 4, 8100.0),
        "B_div": ([True] * 8 + [False] * 2, [True] * 8 + [False] * 2, 10800.0),
        "C": ([True] * 8 + [False] * 2, [True] * 8 + [False] * 2, 25200.0),
    }

    routes_dict: dict[str, object] = {}
    for route, (q_f, b_f, secs) in configs.items():
        s1_sc = tmp_path / f"{route}_s1_scored.jsonl"
        s1_c = tmp_path / f"{route}_s1_cost.csv"
        s2_sc = tmp_path / f"{route}_s2_scored.jsonl"
        s2_c = tmp_path / f"{route}_s2_cost.csv"
        s2_pl = tmp_path / f"{route}_s2_plast.json"

        _write_mock_scored(s1_sc, q_f, b_f)
        _write_mock_cost(s1_c, secs, 100000)
        _write_mock_scored(s2_sc, [True] * 9 + [False], [True] * 9 + [False])
        _write_mock_cost(s2_c, 3600.0, 50000)
        s2_pl.write_text(json.dumps({"q_only": {"flip_to_right_rate": 0.5, "forgetting_rate": 0.0}}), encoding="utf-8")

        routes_dict[route] = {
            "stage1_scored": [str(s1_sc)],
            "stage1_cost": [str(s1_c)],
            "stage2_scored": [str(s2_sc)],
            "stage2_cost": [str(s2_c)],
            "stage2_plasticity": [str(s2_pl)],
        }
    manifest["routes"] = routes_dict

    out_tables = tmp_path / "tables"
    payload = build_tables_from_manifest(manifest, out_tables, n_resamples=500, seed=42)

    assert len(payload["routes"]) == 4
    t2_tex = (out_tables / "table2_main_distill.tex").read_text(encoding="utf-8")
    assert r"\begin{table*}[t]" in t2_tex
    assert r"B\_div" in t2_tex
    assert (out_tables / "table3_rlvr_and_cost.tex").is_file()
    assert (out_tables / "table2_paired_stats.md").is_file()

    if importlib.util.find_spec("matplotlib") is not None:
        saved = render_figures(payload, tmp_path / "figures")
        assert len(saved) == 4
        assert all(p.is_file() and p.stat().st_size > 1000 for p in saved)
