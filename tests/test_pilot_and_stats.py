"""Unit tests for pilot Go/No-Go auditor and paired statistical tests."""

from __future__ import annotations

from src.common.schemas import ScoreRecord
from src.eval.pilot_audit import evaluate_pilot_gates, render_pilot_markdown
from src.eval.stats import clustered_paired_bootstrap, mcnemar_exact_pvalue


def _dummy_bad_records(n_recovered: int, n_propagated: int, n_other: int, n_trunc: int) -> list[ScoreRecord]:
    out: list[ScoreRecord] = []
    idx = 0
    for _ in range(n_recovered):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "55", False, False, True, False, True, True))
    for _ in range(n_propagated):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "49", False, False, False, True, False, False))
    for _ in range(n_other):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "55", False, False, True, False, False, False))
    for _ in range(n_trunc):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", None, True, True, False, False, False, False))
    return out


def test_pilot_audit_go_and_nogo_gates() -> None:
    recs_go = _dummy_bad_records(n_recovered=8, n_propagated=1, n_other=1, n_trunc=0)
    t_sum_go = {
        "q_only": {"n": 10, "final_acc": 0.90, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
        "bad_prefix": {"n": 10, "final_acc": 0.90, "error_prop_rate": 0.10, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
    }
    s_sum_go = {
        "q_only": {"n": 10, "final_acc": 0.45, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
    }
    report_go = evaluate_pilot_gates(recs_go, t_sum_go, s_sum_go, peak_vram_gb=30.5)
    assert report_go["decision"] == "GO"
    assert "GO" in render_pilot_markdown(report_go)

    # Trigger NO-GO when teacher propagates too many errors (30% > 20%) & VRAM exceeds 42GB
    t_sum_bad = {
        "q_only": {"n": 10, "final_acc": 0.90, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
        "bad_prefix": {"n": 10, "final_acc": 0.60, "error_prop_rate": 0.30, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
    }
    report_nogo = evaluate_pilot_gates(recs_go, t_sum_bad, s_sum_go, peak_vram_gb=45.0)
    assert report_nogo["decision"] == "NO-GO"
    failed_names = {g["name"] for g in report_nogo["gates"] if not g["passed"]}
    assert "Teacher bad_prefix recovery & anti-propagation" in failed_names
    assert "Single-GPU 48GB VRAM headroom" in failed_names


def test_mcnemar_and_clustered_paired_bootstrap() -> None:
    # 20 discordant pairs all favoring B => highly significant p < 0.001
    a = [False] * 20 + [True] * 20
    b = [True] * 20 + [True] * 20
    p_mc = mcnemar_exact_pvalue(a, b)
    assert p_mc < 1e-4

    res_sig = clustered_paired_bootstrap([a, a, a], [b, b, b], label_a="A", label_b="B", n_resamples=2000, seed=42)
    assert res_sig.verdict == "SIGNIFICANT_GAIN"
    assert res_sig.delta_pp == 50.0
    assert res_sig.ci95_low_pp > 0.0

    # Identical outcomes => indistinguishable
    res_tie = clustered_paired_bootstrap([a, a], [a, a], label_a="B", label_b="C", n_resamples=1000, seed=42)
    assert res_tie.verdict == "INDISTINGUISHABLE"
    assert res_tie.delta_pp == 0.0
