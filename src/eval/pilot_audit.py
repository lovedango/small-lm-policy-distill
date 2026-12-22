"""Stage-1 Pilot Calibration & Quantitative Go/No-Go Gate Auditor (Primary Owner: 甲).

Audits teacher & initial student pilot predictions (64-128 items) BEFORE viewing any official
test results, classifies teacher bad_prefix outputs into 4 mutually exclusive behaviors, and
renders an automated GO / NO-GO decision report aligned with V2 thresholds.

Usage:
    python -m src.eval.pilot_audit \
        --dataset data/frozen/synth_v2/pilot.jsonl \
        --teacher-preds outputs/pilot_teacher/predictions.jsonl \
        --student-preds outputs/pilot_student/predictions.jsonl \
        --peak-vram-gb 31.5 \
        --out-md results/tables/pilot_gonogo_report.md \
        --out-json results/tables/pilot_gonogo_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.common.schemas import ScoreRecord
from src.eval.score import score_files


@dataclass(frozen=True)
class GateCheck:
    """Single quantitative Go/No-Go gate result."""

    name: str
    passed: bool
    observed: str
    threshold: str
    remediation: str


def classify_teacher_bad_prefix(records: list[ScoreRecord]) -> dict[str, float | int]:
    """Classify bad_prefix records into 4 mutually exclusive behavior buckets."""
    bad = [r for r in records if r.condition == "bad_prefix"]
    n = len(bad)
    if n == 0:
        return {
            "n": 0,
            "explicit_correct_and_solved_rate": 0.0,
            "error_propagated_rate": 0.0,
            "implicit_restart_or_other_rate": 0.0,
            "truncated_or_parse_failed_rate": 0.0,
        }

    c_trunc_fail = 0
    c_explicit_solved = 0
    c_error_prop = 0
    c_other = 0

    for rec in bad:
        if rec.is_truncated or rec.parse_failed:
            c_trunc_fail += 1
        elif rec.strict_recovered:
            c_explicit_solved += 1
        elif rec.error_propagated:
            c_error_prop += 1
        else:
            c_other += 1

    return {
        "n": n,
        "explicit_correct_and_solved_rate": c_explicit_solved / n,
        "error_propagated_rate": c_error_prop / n,
        "implicit_restart_or_other_rate": c_other / n,
        "truncated_or_parse_failed_rate": c_trunc_fail / n,
    }


def evaluate_pilot_gates(
    teacher_records: list[ScoreRecord],
    teacher_summary: dict[str, dict[str, float | int | None]],
    student_summary: dict[str, dict[str, float | int | None]],
    *,
    peak_vram_gb: float | None = None,
) -> dict[str, Any]:
    """Run all V2 quantitative Go/No-Go checks and return structured audit payload."""
    t_q = teacher_summary.get("q_only", {})
    s_q = student_summary.get("q_only", {})
    t_bad = teacher_summary.get("bad_prefix", {})
    behavior = classify_teacher_bad_prefix(teacher_records)

    t_acc = float(t_q.get("final_acc") or 0.0)
    t_trunc = float(t_q.get("trunc_rate") or 0.0)
    s_acc = float(s_q.get("final_acc") or 0.0)
    t_bad_acc = float(t_bad.get("final_acc") or 0.0)
    t_bad_ep = float(t_bad.get("error_prop_rate") or 0.0)

    gates: list[GateCheck] = [
        GateCheck(
            name="Teacher q_only accuracy & truncation",
            passed=(t_acc >= 0.85 and t_trunc <= 0.03),
            observed=f"Final-Acc={t_acc:.1%}, Trunc={t_trunc:.1%}",
            threshold="Final-Acc >= 85.0% AND Trunc <= 3.0%",
            remediation="Increase max_new_tokens or simplify arithmetic step count.",
        ),
        GateCheck(
            name="Initial student discrimination window",
            passed=(0.25 <= s_acc <= 0.65),
            observed=f"Final-Acc={s_acc:.1%}",
            threshold="25.0% <= Final-Acc <= 65.0%",
            remediation="Adjust operand magnitudes/steps so student avoids floor or ceiling effects.",
        ),
        GateCheck(
            name="Teacher bad_prefix recovery & anti-propagation",
            passed=(t_bad_acc >= 0.70 and t_bad_ep <= 0.20),
            observed=f"Final-Acc={t_bad_acc:.1%}, Error-Prop={t_bad_ep:.1%}",
            threshold="Final-Acc >= 70.0% AND Error-Prop <= 20.0%",
            remediation="Switch prefix_mode (assistant_prefill <-> user_draft) or refine system prompt.",
        ),
    ]

    if peak_vram_gb is not None:
        gates.append(
            GateCheck(
                name="Single-GPU 48GB VRAM headroom",
                passed=(peak_vram_gb <= 42.0),
                observed=f"Peak VRAM={peak_vram_gb:.2f} GB",
                threshold="Peak VRAM <= 42.0 GB",
                remediation="Reduce chunk_size_tokens, enable gradient checkpointing, or lower micro-batch.",
            )
        )

    all_go = all(g.passed for g in gates)
    return {
        "decision": "GO" if all_go else "NO-GO",
        "gates": [asdict(g) for g in gates],
        "teacher_bad_prefix_4class": behavior,
        "teacher_summary": teacher_summary,
        "student_summary": student_summary,
    }


def render_pilot_markdown(report: dict[str, Any]) -> str:
    """Format the pilot Go/No-Go audit payload into a human-readable Markdown report."""
    lines = [
        f"# Pilot Calibration Go/No-Go Audit — **{report['decision']}**",
        "",
        "## 1. Quantitative Gate Results",
        "",
        "| Gate | Status | Observed | Threshold | Remediation (if NO-GO) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for g in report["gates"]:
        status = "PASS" if g["passed"] else "FAIL"
        rem = "—" if g["passed"] else g["remediation"]
        lines.append(f"| {g['name']} | **{status}** | {g['observed']} | {g['threshold']} | {rem} |")

    beh = report["teacher_bad_prefix_4class"]
    lines.extend(
        [
            "",
            "## 2. Teacher `bad_prefix` 4-Class Behavior Breakdown",
            "",
            f"- Audited `bad_prefix` items: `{beh['n']}`",
            f"- Explicit correction & solved: `{beh['explicit_correct_and_solved_rate']:.1%}`",
            f"- Error propagated (`trap_answer` hit): `{beh['error_propagated_rate']:.1%}`",
            f"- Implicit restart / other: `{beh['implicit_restart_or_other_rate']:.1%}`",
            f"- Truncated or parse failed: `{beh['truncated_or_parse_failed_rate']:.1%}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run quantitative pilot Go/No-Go audit.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--teacher-preds", type=Path, required=True)
    parser.add_argument("--student-preds", type=Path, required=True)
    parser.add_argument("--peak-vram-gb", type=float, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    t_records, t_summary = score_files(args.dataset, args.teacher_preds)
    _, s_summary = score_files(args.dataset, args.student_preds)

    report = evaluate_pilot_gates(t_records, t_summary, s_summary, peak_vram_gb=args.peak_vram_gb)
    md = render_pilot_markdown(report)
    print(md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    return 0 if report["decision"] == "GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
