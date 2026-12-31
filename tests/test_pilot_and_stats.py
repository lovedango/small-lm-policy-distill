"""Unit tests for hardened pilot Go/No-Go auditor, seed-variance guard, and Holm-Bonferroni."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.common.schemas import ScoreRecord
from src.eval import pilot_audit
from src.eval.pilot_audit import evaluate_pilot_gates, render_pilot_markdown
from src.eval.stats import clustered_paired_bootstrap, holm_bonferroni_adjust, mcnemar_exact_pvalue


def _dummy_bad_records(
    n_rec: int, n_impl: int, n_prop: int, n_wrong: int, n_trunc: int
) -> list[ScoreRecord]:
    out: list[ScoreRecord] = []
    idx = 0
    for _ in range(n_rec):
        idx += 1
        out.append(
            ScoreRecord(f"q{idx}", "bad_prefix", "55", False, False, True, False, True, True)
        )
    for _ in range(n_impl):
        idx += 1
        out.append(
            ScoreRecord(f"q{idx}", "bad_prefix", "55", False, False, True, False, False, False)
        )
    for _ in range(n_prop):
        idx += 1
        out.append(
            ScoreRecord(f"q{idx}", "bad_prefix", "49", False, False, False, True, False, False)
        )
    for _ in range(n_wrong):
        idx += 1
        out.append(
            ScoreRecord(f"q{idx}", "bad_prefix", "99", False, False, False, False, False, False)
        )
    for _ in range(n_trunc):
        idx += 1
        out.append(
            ScoreRecord(f"q{idx}", "bad_prefix", None, True, True, False, False, False, False)
        )
    return out


def _pilot_case() -> dict:
    def predictions() -> list[dict]:
        return [
            {"condition": condition, "output_tokens": 120}
            for condition in ("q_only", "good_prefix", "bad_prefix")
            for _ in range(20)
        ]

    return dict(
        teacher_records=_dummy_bad_records(14, 2, 2, 2, 0),
        teacher_summary={
            "q_only": {"n": 20, "final_acc": 0.90, "trunc_rate": 0.0},
            "good_prefix": {"n": 20},
            "bad_prefix": {"n": 20, "final_acc": 0.80, "error_prop_rate": 0.10, "trunc_rate": 0.0},
        },
        student_summary={
            "q_only": {"n": 20, "final_acc": 0.45, "trunc_rate": 0.0},
            "good_prefix": {"n": 20},
            "bad_prefix": {"n": 20},
        },
        teacher_predictions=predictions(),
        student_predictions=predictions(),
        peak_vram_gb=30.5,
    )


def test_pilot_audit_gates_check_student_truncation_and_none_error_prop() -> None:
    case = _pilot_case()
    report = evaluate_pilot_gates(**case)
    assert report["decision"] == "GO"
    assert len(report["gates"]) == 4
    assert report["teacher_bad_prefix_behavior"]["implicit_restart_solved_rate"] == 0.1
    assert report["teacher_bad_prefix_behavior"]["other_wrong_rate"] == 0.1

    case["student_summary"]["q_only"]["trunc_rate"] = 0.15
    assert [g["passed"] for g in evaluate_pilot_gates(**case)["gates"]] == [True, False, True, True]
    case = _pilot_case()
    case["teacher_summary"]["bad_prefix"]["error_prop_rate"] = None
    assert [g["passed"] for g in evaluate_pilot_gates(**case)["gates"]] == [True, True, False, True]


@pytest.mark.parametrize(
    "explicit,implicit,passed", [(4, 12, False), (9, 7, False), (10, 6, True), (10, 10, True)]
)
def test_explicit_correction_gate(explicit, implicit, passed):
    case = _pilot_case()
    remaining = 20 - explicit - implicit
    case["teacher_records"] = _dummy_bad_records(explicit, implicit, 0, remaining, 0)
    case["teacher_summary"]["bad_prefix"].update(
        final_acc=(explicit + implicit) / 20, error_prop_rate=0
    )
    report = evaluate_pilot_gates(**case)
    assert report["gates"][2]["passed"] is passed
    assert report["decision"] == ("GO" if passed else "NO-GO")


@pytest.mark.parametrize("role,gate", [("teacher", 0), ("student", 1)])
def test_nearest_rank_and_p95_boundaries(role, gate):
    case = _pilot_case()
    preds = case[f"{role}_predictions"]
    preds[0]["output_tokens"] = 290
    report = evaluate_pilot_gates(**case)
    assert report["ood_length_headroom"][role]["q_only"] == {
        "n": 20,
        "p50": 120,
        "p95": 120,
        "max": 290,
    }
    assert "P95=`120`, Max=`290`" in render_pilot_markdown(report)
    preds[1]["output_tokens"] = 240
    assert evaluate_pilot_gates(**case)["decision"] == "GO"
    # Two long q_only outputs are invisible in the pooled P95.
    preds[1]["output_tokens"] = 241
    report = evaluate_pilot_gates(**case)
    assert report["decision"] == "NO-GO"
    assert not report["gates"][gate]["passed"]
    assert report["ood_length_headroom"][role]["p95"] == 120
    assert "P95=`241`" in render_pilot_markdown(report)
    # Conversely, long prefix completions must still fail the pooled check.
    preds[1]["output_tokens"] = 120
    for row in preds[20:23]:
        row["output_tokens"] = 241
    report = evaluate_pilot_gates(**case)
    assert not report["gates"][gate]["passed"]
    assert report["ood_length_headroom"][role]["p95"] == 241
    assert report["ood_length_headroom"][role]["q_only"]["p95"] == 120


@pytest.mark.parametrize("bad", [None, -1, True, 1.5, "120"])
def test_invalid_output_token_count_is_not_silently_discarded(bad):
    case = _pilot_case()
    case["teacher_predictions"][-1]["output_tokens"] = bad
    report = evaluate_pilot_gates(**case)
    assert report["decision"] == "NO-GO"
    assert report["ood_length_headroom"]["teacher"] is None
    assert "P95 unavailable" in render_pilot_markdown(report)


def test_missing_or_partial_measurements_fail_closed():
    case = _pilot_case()
    case["teacher_predictions"].pop()
    case["student_predictions"] = None
    report = evaluate_pilot_gates(**case)
    assert [g["passed"] for g in report["gates"]] == [False, False, True, True]


def test_pilot_cli_uses_full_frozen_pilot_and_rejects_missing_telemetry(tmp_path, monkeypatch):
    pilot = Path(__file__).resolve().parents[1] / "data/frozen/synth_v3/pilot.jsonl"
    rows = [json.loads(line) for line in pilot.read_text(encoding="utf-8").splitlines()]
    paths = {g: tmp_path / f"{g}.jsonl" for g in ("T", "U")}
    for group, path in paths.items():
        predictions = []
        for i, item in enumerate(rows):
            correct = group == "T" or i % 2 == 0
            answer = item["gold_answer"] if correct else -1
            fix = ""
            if item["condition"] == "bad_prefix":
                fix = f"Correction: {item['gold_intermediate']}, not {item['wrong_intermediate']}. "
            predictions.append(
                dict(
                    question_id=item["question_id"],
                    condition=item["condition"],
                    run_id=f"pilot_{group}",
                    group=group,
                    seed=42,
                    raw_output=fix + f"\\boxed{{{answer}}}",
                    is_truncated=False,
                    output_tokens=240,
                )
            )
        path.write_text("".join(json.dumps(r) + "\n" for r in predictions), encoding="utf-8")
    out, md = tmp_path / "report.json", tmp_path / "report.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pilot_audit",
            "--dataset",
            str(pilot),
            "--teacher-preds",
            str(paths["T"]),
            "--student-preds",
            str(paths["U"]),
            "--peak-vram-gb",
            "42",
            "--out-json",
            str(out),
            "--out-md",
            str(md),
        ],
    )
    assert pilot_audit.main() == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["decision"] == "GO"
    assert result["ood_length_headroom"]["teacher"]["n"] == 192
    assert result["ood_length_headroom"]["student"]["q_only"]["n"] == 64
    assert result["teacher_bad_prefix_behavior"]["explicit_correct_and_solved_rate"] == 1
    del predictions[-1]["output_tokens"]
    paths["U"].write_text("".join(json.dumps(r) + "\n" for r in predictions), encoding="utf-8")
    assert pilot_audit.main() == 2
    assert json.loads(out.read_text(encoding="utf-8"))["decision"] == "NO-GO"
    assert "P95 unavailable" in md.read_text(encoding="utf-8")


def test_stats_seed_variance_guard_p_floor_and_holm() -> None:
    a = [False] * 20 + [True] * 20
    b = [True] * 20 + [True] * 20
    assert mcnemar_exact_pvalue(a, b) < 1e-4

    res_sig = clustered_paired_bootstrap(
        [a, a, a], [b, b, b], label_a="A", label_b="B", n_resamples=1000, seed=42
    )
    assert res_sig.verdict == "SIGNIFICANT_GAIN"
    assert res_sig.bootstrap_p_value >= 1.0 / 1001.0  # Phipson-Smyth non-zero floor

    # Disagreement across seeds (+20pp, -10pp, +5pp) MUST NOT report SIGNIFICANT_GAIN
    base = [True] * 50 + [False] * 50
    s1 = [True] * 70 + [False] * 30
    s2 = [True] * 40 + [False] * 60
    s3 = [True] * 55 + [False] * 45
    res_mixed = clustered_paired_bootstrap(
        [base, base, base], [s1, s2, s3], n_resamples=1000, seed=42
    )
    assert res_mixed.verdict in {"MIXED_ACROSS_SEEDS", "INDISTINGUISHABLE"}

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.20])
    assert adj == [0.003, 0.08, 0.2]


def test_crossed_bootstrap_keeps_seed_variation_and_within_seed_pairs() -> None:
    # Every question has the same average effect. A question-only CI hides seed noise.
    a = [[False] * 100] * 3
    b = [[True] * 100, [True] * 100, [False] * 100]
    result = clustered_paired_bootstrap(a, b, n_resamples=3000)
    assert result.question_only_ci95_pp == [66.667, 66.667]
    assert (result.ci95_low_pp, result.ci95_high_pp) == (0.0, 100.0)
    assert result.verdict == "INDISTINGUISHABLE"
    assert result.mcnemar_p_value is None
    assert result.mcnemar_p_values_by_seed == [2**-99, 2**-99, 1.0]
    same = clustered_paired_bootstrap(b, b, n_resamples=400)
    assert same.ci95_low_pp == same.ci95_high_pp == 0
    assert same.bootstrap_p_value == 1.0


def test_mcnemar_exact_small_tail_and_single_seed_ci() -> None:
    a, b = [False] * 30, [True] * 30
    result = clustered_paired_bootstrap([a], [b], n_resamples=500)
    assert result.mcnemar_p_value == 2**-29
    assert result.question_only_ci95_pp == [result.ci95_low_pp, result.ci95_high_pp]
    assert mcnemar_exact_pvalue([True] + a[:4], [False] + b[:4]) == 12 / 32
    assert mcnemar_exact_pvalue([False] * 1319, [True] * 1319) > 0
    assert holm_bonferroni_adjust([2**-29, 0.50]) == [2**-28, 0.50]


def test_stats_rejects_invalid_outcomes_or_probabilities() -> None:
    with pytest.raises(ValueError, match="binary"):
        clustered_paired_bootstrap([[None]], [[True]])
    with pytest.raises(ValueError):
        clustered_paired_bootstrap([[True]], [[True]], n_resamples=0)
    with pytest.raises(ValueError, match="binary"):
        mcnemar_exact_pvalue([False], [2])
    with pytest.raises(ValueError):
        holm_bonferroni_adjust([float("nan")])
