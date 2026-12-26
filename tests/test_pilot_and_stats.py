"""Unit tests for hardened pilot Go/No-Go auditor, seed-variance guard, and Holm-Bonferroni."""

from __future__ import annotations

from src.common.schemas import ScoreRecord
from src.eval.pilot_audit import evaluate_pilot_gates, render_pilot_markdown
from src.eval.stats import clustered_paired_bootstrap, holm_bonferroni_adjust, mcnemar_exact_pvalue


def _dummy_bad_records(n_rec: int, n_impl: int, n_prop: int, n_wrong: int, n_trunc: int) -> list[ScoreRecord]:
    out: list[ScoreRecord] = []
    idx = 0
    for _ in range(n_rec):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "55", False, False, True, False, True, True))
    for _ in range(n_impl):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "55", False, False, True, False, False, False))
    for _ in range(n_prop):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "49", False, False, False, True, False, False))
    for _ in range(n_wrong):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", "99", False, False, False, False, False, False))
    for _ in range(n_trunc):
        idx += 1
        out.append(ScoreRecord(f"q{idx}", "bad_prefix", None, True, True, False, False, False, False))
    return out


def test_pilot_audit_gates_check_student_truncation_and_none_error_prop() -> None:
    recs = _dummy_bad_records(n_rec=7, n_impl=1, n_prop=1, n_wrong=1, n_trunc=0)
    t_sum = {
        "q_only": {"n": 10, "final_acc": 0.90, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
        "bad_prefix": {"n": 10, "final_acc": 0.80, "error_prop_rate": 0.10, "trunc_rate": 0.0, "parse_fail_rate": 0.0},
    }
    s_sum_go = {"q_only": {"n": 10, "final_acc": 0.45, "trunc_rate": 0.02, "parse_fail_rate": 0.0}}
    report_go = evaluate_pilot_gates(recs, t_sum, s_sum_go, peak_vram_gb=30.5)
    assert report_go["decision"] == "GO"
    assert report_go["teacher_bad_prefix_behavior"]["implicit_restart_solved_rate"] == 0.1
    assert report_go["teacher_bad_prefix_behavior"]["other_wrong_rate"] == 0.1
    assert "GO" in render_pilot_markdown(report_go)

    # High student truncation (15% > 5%) must trigger NO-GO even when s_acc is in [25%, 65%]
    s_sum_trunc = {"q_only": {"n": 10, "final_acc": 0.45, "trunc_rate": 0.15, "parse_fail_rate": 0.0}}
    rep_trunc = evaluate_pilot_gates(recs, t_sum, s_sum_trunc)
    assert rep_trunc["decision"] == "NO-GO"

    # Missing error_prop_rate (None) must NOT silently pass as 0.0
    t_sum_none = {
        "q_only": {"n": 10, "final_acc": 0.90, "trunc_rate": 0.0},
        "bad_prefix": {"n": 10, "final_acc": 0.85, "error_prop_rate": None, "trunc_rate": 0.0},
    }
    rep_none = evaluate_pilot_gates(recs, t_sum_none, s_sum_go)
    assert rep_none["decision"] == "NO-GO"


def test_stats_seed_variance_guard_p_floor_and_holm() -> None:
    a = [False] * 20 + [True] * 20
    b = [True] * 20 + [True] * 20
    assert mcnemar_exact_pvalue(a, b) < 1e-4

    res_sig = clustered_paired_bootstrap([a, a, a], [b, b, b], label_a="A", label_b="B", n_resamples=1000, seed=42)
    assert res_sig.verdict == "SIGNIFICANT_GAIN"
    assert res_sig.bootstrap_p_value >= 1.0 / 1001.0  # Phipson-Smyth non-zero floor

    # Disagreement across seeds (+20pp, -10pp, +5pp) MUST NOT report SIGNIFICANT_GAIN
    base = [True] * 50 + [False] * 50
    s1 = [True] * 70 + [False] * 30
    s2 = [True] * 40 + [False] * 60
    s3 = [True] * 55 + [False] * 45
    res_mixed = clustered_paired_bootstrap([base, base, base], [s1, s2, s3], n_resamples=1000, seed=42)
    assert res_mixed.verdict in {"MIXED_ACROSS_SEEDS", "INDISTINGUISHABLE"}

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.20])
    assert adj == [0.003, 0.08, 0.2]
