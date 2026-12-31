"""Stage-1 Pilot Calibration & Quantitative Go/No-Go Gate Auditor (Primary Owner: 甲).

Pilot checks:
- Reads measured `peak_vram_gb` directly from `--smoke-cost-csv` (or `--peak-vram-gb`).
- Gates student truncation (`s_trunc <= 5%`), teacher `bad_prefix` truncation (`<= 5%`),
  and 3-state pilot P95 output length (<= 240 tokens, pooled and q_only separately).
- Never turns `None` `error_prop_rate` into `0.0` (fails Gate 3 if `trap_answer` missing).
- Gates teacher explicit correction rate (`>= 50%` and `>= implicit_restart_solved_rate`).
- Separates 5 mutually exclusive teacher `bad_prefix` behaviors (`explicit_correct_and_solved`,
  `implicit_restart_solved`, `error_propagated`, `other_wrong`, `truncated_or_parse_failed`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.common.io_utils import read_jsonl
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


def _read_peak_vram_from_cost_csv(path: Path) -> float:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != 1
        or rows[0].get("stage") != "stage0_smoke_hf"
        or rows[0].get("loss_type") != "jsd"
        or rows[0].get("opt_steps") != "10"
    ):
        raise ValueError(f"Expected exactly one HF 10-step JSD smoke row: {path}")
    return float(rows[0]["peak_vram_gb"])


def classify_teacher_bad_prefix(records: list[ScoreRecord]) -> dict[str, float | int]:
    """Classify bad_prefix records into 5 mutually exclusive behavior buckets."""
    bad = [r for r in records if r.condition == "bad_prefix"]
    n = len(bad)
    if n == 0:
        return {
            "n": 0,
            "explicit_correct_and_solved_rate": 0.0,
            "implicit_restart_solved_rate": 0.0,
            "error_propagated_rate": 0.0,
            "other_wrong_rate": 0.0,
            "truncated_or_parse_failed_rate": 0.0,
        }

    c_trunc_fail = 0
    c_explicit_solved = 0
    c_implicit_solved = 0
    c_error_prop = 0
    c_other_wrong = 0

    for rec in bad:
        if rec.is_truncated or rec.parse_failed:
            c_trunc_fail += 1
        elif rec.strict_recovered:
            c_explicit_solved += 1
        elif rec.final_correct:
            c_implicit_solved += 1
        elif rec.error_propagated:
            c_error_prop += 1
        else:
            c_other_wrong += 1

    return {
        "n": n,
        "explicit_correct_and_solved_rate": c_explicit_solved / n,
        "implicit_restart_solved_rate": c_implicit_solved / n,
        "error_propagated_rate": c_error_prop / n,
        "other_wrong_rate": c_other_wrong / n,
        "truncated_or_parse_failed_rate": c_trunc_fail / n,
    }


PILOT_P95_TOKEN_LIMIT = 240


def _token_stats(tokens: list[int]) -> dict[str, int]:
    """Nearest-rank percentiles: the 19th observation of 20 is the P95."""
    ordered = sorted(tokens)
    n = len(ordered)
    return {
        "n": n,
        "p50": ordered[math.ceil(0.50 * n) - 1],
        "p95": ordered[math.ceil(0.95 * n) - 1],
        "max": ordered[-1],
    }


def _pilot_lengths(
    predictions: list[dict[str, Any]] | None, summary: dict[str, Any]
) -> dict[str, Any] | None:
    """Require actual counts for every scored prediction, including immediate EOS (0 tokens)."""
    if not predictions:
        return None
    conditions = ("q_only", "good_prefix", "bad_prefix")
    lengths: dict[str, list[int]] = {c: [] for c in conditions}
    for row in predictions:
        count = row.get("output_tokens")
        condition = row.get("condition")
        if condition not in lengths or type(count) is not int or count < 0:
            return None
        lengths[condition].append(count)
    if not lengths["q_only"] or any(
        len(lengths[c]) != summary.get(c, {}).get("n", 0) for c in conditions
    ):
        return None
    # Prefix completions may be shorter and hide a long tail on unassisted questions.
    pooled = _token_stats([n for counts in lengths.values() for n in counts])
    return {**pooled, "q_only": _token_stats(lengths["q_only"])}


def _length_gate(stats: dict[str, Any] | None) -> tuple[bool, str]:
    if stats is None:
        return False, "P95 unavailable (missing, invalid or incomplete output_tokens)"
    pooled, unassisted = stats["p95"], stats["q_only"]["p95"]
    return (
        max(pooled, unassisted) <= PILOT_P95_TOKEN_LIMIT,
        f"P95 all={pooled}tok, q_only={unassisted}tok",
    )


def evaluate_pilot_gates(
    teacher_records: list[ScoreRecord],
    teacher_summary: dict[str, Any],
    student_summary: dict[str, Any],
    *,
    peak_vram_gb: float | None = None,
    teacher_predictions: list[dict[str, Any]] | None = None,
    student_predictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all V2 quantitative Go/No-Go checks and return structured audit payload."""
    t_q = teacher_summary.get("q_only", {})
    s_q = student_summary.get("q_only", {})
    t_bad = teacher_summary.get("bad_prefix", {})
    behavior = classify_teacher_bad_prefix(teacher_records)
    t_len = _pilot_lengths(teacher_predictions, teacher_summary)
    s_len = _pilot_lengths(student_predictions, student_summary)

    t_acc = float(t_q["final_acc"]) if t_q.get("final_acc") is not None else 0.0
    t_trunc = float(t_q["trunc_rate"]) if t_q.get("trunc_rate") is not None else 1.0
    s_acc = float(s_q["final_acc"]) if s_q.get("final_acc") is not None else 0.0
    s_trunc = float(s_q["trunc_rate"]) if s_q.get("trunc_rate") is not None else 1.0
    t_bad_acc = float(t_bad["final_acc"]) if t_bad.get("final_acc") is not None else 0.0
    t_bad_trunc = float(t_bad["trunc_rate"]) if t_bad.get("trunc_rate") is not None else 1.0
    t_bad_ep_raw = t_bad.get("error_prop_rate")
    t_bad_ep = float(t_bad_ep_raw) if t_bad_ep_raw is not None else None
    t_bad_explicit = float(behavior["explicit_correct_and_solved_rate"])
    t_bad_implicit = float(behavior["implicit_restart_solved_rate"])

    t_p95_ok, t_len_obs = _length_gate(t_len)
    s_p95_ok, s_len_obs = _length_gate(s_len)
    p95_thresh = f" AND P95 (all and q_only) <= {PILOT_P95_TOKEN_LIMIT}tok"

    ep_obs = f"{t_bad_ep:.1%}" if t_bad_ep is not None else "N/A (missing trap_answer)"
    all_traps = (
        bool(behavior["n"])
        and behavior["n"] == t_bad.get("n")
        and all(
            r.error_propagated is not None for r in teacher_records if r.condition == "bad_prefix"
        )
    )
    gate3_pass = (
        all_traps
        and (t_bad_acc >= 0.70)
        and (t_bad_explicit >= 0.50)
        and (t_bad_explicit >= t_bad_implicit)
        and (t_bad_ep is not None and t_bad_ep <= 0.20)
        and (t_bad_trunc <= 0.05)
    )

    gates: list[GateCheck] = [
        GateCheck(
            name="Teacher q_only accuracy, truncation & OOD length headroom",
            passed=(t_acc >= 0.85 and t_trunc <= 0.03 and t_p95_ok),
            observed=f"Final-Acc={t_acc:.1%}, Trunc={t_trunc:.1%}, {t_len_obs}",
            threshold=f"Final-Acc >= 85.0% AND Trunc <= 3.0%{p95_thresh}",
            remediation="Check output_tokens and truncation. Recalibrate on pilot/valid before viewing test sets.",
        ),
        GateCheck(
            name="Initial student discrimination, truncation & OOD length headroom",
            passed=(0.25 <= s_acc <= 0.65 and s_trunc <= 0.05 and s_p95_ok),
            observed=f"Final-Acc={s_acc:.1%}, Trunc={s_trunc:.1%}, {s_len_obs}",
            threshold=f"25.0% <= Final-Acc <= 65.0% AND Trunc <= 5.0%{p95_thresh}",
            remediation="Check output_tokens and difficulty. Recalibrate on pilot/valid only.",
        ),
        GateCheck(
            name="Teacher bad_prefix recovery, explicit correction & anti-propagation",
            passed=gate3_pass,
            observed=(
                f"Final-Acc={t_bad_acc:.1%}, Explicit-Rec={t_bad_explicit:.1%} "
                f"(Implicit={t_bad_implicit:.1%}), Error-Prop={ep_obs}, Trunc={t_bad_trunc:.1%}"
            ),
            threshold="Final-Acc >= 70.0% AND Explicit-Rec >= 50.0% (>= Implicit) AND Error-Prop <= 20.0% AND Trunc <= 5.0%",
            remediation="Audit raw outputs for scorer misses or switch prefix_mode (assistant_prefill <-> user_draft) and re-run pilot.",
        ),
    ]

    if peak_vram_gb is None:
        gates.append(
            GateCheck(
                "Single-GPU VRAM", False, "missing", "0 < peak <= 42 GiB", "Run HF smoke on GPU."
            )
        )
    else:
        gates.append(
            GateCheck(
                name="Single-GPU 48GB VRAM headroom",
                passed=(0.0 < peak_vram_gb <= 42.0),
                observed=f"Peak VRAM={peak_vram_gb:.2f} GiB",
                threshold="0 < Peak VRAM <= 42.0 GiB",
                remediation="Reduce chunk_size_tokens or batch_size and re-run 10-step smoke_distill.",
            )
        )

    all_go = all(g.passed for g in gates)
    return {
        "decision": "GO" if all_go else "NO-GO",
        "gates": [asdict(g) for g in gates],
        "teacher_bad_prefix_behavior": behavior,
        "ood_length_headroom": {
            "p95_token_limit": PILOT_P95_TOKEN_LIMIT,
            "method": "nearest_rank",
            "teacher": t_len,
            "student": s_len,
        },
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

    beh = report["teacher_bad_prefix_behavior"]
    lines.extend(
        [
            "",
            "## 2. Teacher `bad_prefix` 5-Class Behavior Breakdown",
            "",
            f"- Audited `bad_prefix` items: `{beh['n']}`",
            f"- Explicit correction & solved: `{beh['explicit_correct_and_solved_rate']:.1%}`",
            f"- Implicit restart & solved (no explicit fix): `{beh['implicit_restart_solved_rate']:.1%}`",
            f"- Error propagated (`trap_answer` hit): `{beh['error_propagated_rate']:.1%}`",
            f"- Other wrong answer: `{beh['other_wrong_rate']:.1%}`",
            f"- Truncated or parse failed: `{beh['truncated_or_parse_failed_rate']:.1%}`",
            "",
        ]
    )
    headroom = report.get("ood_length_headroom") or {}
    limit = headroom.get("p95_token_limit", PILOT_P95_TOKEN_LIMIT)
    lines.extend(
        [
            f"## 3. Pilot output length (nearest-rank P95 <= {limit} tokens)",
            "",
            "Check both all conditions and q_only. This is a proxy, not a 4-state OOD measurement.",
            "",
        ]
    )
    for name, key in (("Teacher", "teacher"), ("Student", "student")):
        stats = headroom.get(key)
        if stats is None:
            lines.append(f"- {name}: unavailable (missing, invalid or incomplete output_tokens).")
            continue
        for scope, values in (("all", stats), ("q_only", stats["q_only"])):
            lines.append(
                f"- {name} ({scope}, n={values['n']}): P50=`{values['p50']}`, "
                f"P95=`{values['p95']}`, Max=`{values['max']}`"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run quantitative pilot Go/No-Go audit.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--teacher-preds", type=Path, required=True)
    parser.add_argument("--student-preds", type=Path, required=True)
    peak_group = parser.add_mutually_exclusive_group()
    peak_group.add_argument(
        "--smoke-cost-csv",
        type=Path,
        default=None,
        help="Read measured peak_vram_gb from smoke_distill cost.csv.",
    )
    peak_group.add_argument("--peak-vram-gb", type=float, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    t_preds = read_jsonl(args.teacher_preds)
    s_preds = read_jsonl(args.student_preds)
    for preds, group in ((t_preds, "T"), (s_preds, "U")):
        if any(p.get("group") != group or p.get("seed") != 42 for p in preds):
            parser.error(f"Expected pilot group {group}, seed 42")
    t_records, t_summary = score_files(args.dataset, args.teacher_preds)
    _, s_summary = score_files(args.dataset, args.student_preds)

    peak_vram = args.peak_vram_gb
    if peak_vram is None and args.smoke_cost_csv is not None:
        peak_vram = _read_peak_vram_from_cost_csv(args.smoke_cost_csv)

    report = evaluate_pilot_gates(
        t_records,
        t_summary,
        s_summary,
        peak_vram_gb=peak_vram,
        teacher_predictions=t_preds,
        student_predictions=s_preds,
    )
    md = render_pilot_markdown(report)
    print(md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    return 0 if report["decision"] == "GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
