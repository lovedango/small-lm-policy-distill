"""Paired statistical testing for IEEE-grade empirical reporting (Primary Owner: 甲).

Hardened per 5-agent pre-GPU audit:
1. Exact two-sided McNemar binomial test on per-question paired binary outcomes.
2. Question-clustered paired bootstrap with Phipson-Smyth Monte Carlo floor `(1 + count) / (B + 1)`
   (never prints invalid `p = 0.0000`).
3. Between-seed consistency guard: reports per-seed deltas (`seed_deltas_pp`) and refuses to label
   an effect `SIGNIFICANT_GAIN`/`SIGNIFICANT_DROP` when seeds disagree in sign (`MIXED_ACROSS_SEEDS`),
   preventing large `N_questions` from masking high training-seed variance.
4. Holm-Bonferroni multiple-comparison p-value adjustment (`holm_bonferroni_adjust`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PairedComparisonResult:
    """Structured paired statistical comparison between Route B (candidate) and Route A (baseline)."""

    label_a: str
    label_b: str
    n_questions: int
    n_seeds: int
    mean_a_pct: float
    sd_a_pct: float
    mean_b_pct: float
    sd_b_pct: float
    delta_pp: float
    seed_deltas_pp: list[float]
    ci95_low_pp: float
    ci95_high_pp: float
    bootstrap_p_value: float
    mcnemar_p_value: float | None
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mcnemar_exact_pvalue(outcomes_a: list[bool], outcomes_b: list[bool]) -> float:
    """Exact two-sided McNemar binomial p-value for paired binary outcomes."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired outcome lists must have identical lengths.")
    b_only = sum((not a) and b for a, b in zip(outcomes_a, outcomes_b, strict=True))
    a_only = sum(a and (not b) for a, b in zip(outcomes_a, outcomes_b, strict=True))
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down family-wise adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def clustered_paired_bootstrap(
    outcomes_a_by_seed: list[list[bool]],
    outcomes_b_by_seed: list[list[bool]],
    *,
    label_a: str = "A",
    label_b: str = "B",
    n_resamples: int = 10000,
    seed: int = 42,
) -> PairedComparisonResult:
    """Question-clustered paired bootstrap across K seeds with between-seed consistency guard."""
    arr_a = np.asarray(outcomes_a_by_seed, dtype=np.float64)
    arr_b = np.asarray(outcomes_b_by_seed, dtype=np.float64)
    if arr_a.ndim != 2 or arr_a.shape != arr_b.shape:
        raise ValueError(f"Expected identical 2D shapes [K, N], got {arr_a.shape} vs {arr_b.shape}")

    n_seeds, n_questions = arr_a.shape
    if n_questions == 0:
        raise ValueError("Cannot run bootstrap on 0 questions.")

    seed_means_a = arr_a.mean(axis=1) * 100.0
    seed_means_b = arr_b.mean(axis=1) * 100.0
    seed_deltas = [round(float(b - a), 3) for a, b in zip(seed_means_a, seed_means_b, strict=True)]

    mean_a = float(seed_means_a.mean())
    mean_b = float(seed_means_b.mean())
    sd_a = float(seed_means_a.std(ddof=1)) if n_seeds > 1 else 0.0
    sd_b = float(seed_means_b.std(ddof=1)) if n_seeds > 1 else 0.0

    per_q_diff = (arr_b.mean(axis=0) - arr_a.mean(axis=0)) * 100.0
    obs_delta = float(per_q_diff.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_questions, size=(n_resamples, n_questions))
    boot_deltas = per_q_diff[idx].mean(axis=1)

    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    # Phipson-Smyth Monte Carlo floor: never returns invalid literal 0.0
    c_le = int(np.sum(boot_deltas <= 0.0))
    c_ge = int(np.sum(boot_deltas >= 0.0))
    p_le = (1 + c_le) / (n_resamples + 1)
    p_ge = (1 + c_ge) / (n_resamples + 1)
    boot_p = min(1.0, 2.0 * min(p_le, p_ge))

    mcnemar_p = mcnemar_exact_pvalue(outcomes_a_by_seed[0], outcomes_b_by_seed[0]) if n_seeds == 1 else None

    all_pos = all(d > 0.0 for d in seed_deltas)
    all_neg = all(d < 0.0 for d in seed_deltas)
    if ci_low > 0.0:
        verdict = "SIGNIFICANT_GAIN" if (n_seeds == 1 or all_pos) else "MIXED_ACROSS_SEEDS"
    elif ci_high < 0.0:
        verdict = "SIGNIFICANT_DROP" if (n_seeds == 1 or all_neg) else "MIXED_ACROSS_SEEDS"
    else:
        verdict = "INDISTINGUISHABLE"

    return PairedComparisonResult(
        label_a=label_a,
        label_b=label_b,
        n_questions=int(n_questions),
        n_seeds=int(n_seeds),
        mean_a_pct=round(mean_a, 3),
        sd_a_pct=round(sd_a, 3),
        mean_b_pct=round(mean_b, 3),
        sd_b_pct=round(sd_b, 3),
        delta_pp=round(obs_delta, 3),
        seed_deltas_pp=seed_deltas,
        ci95_low_pp=round(float(ci_low), 3),
        ci95_high_pp=round(float(ci_high), 3),
        bootstrap_p_value=round(boot_p, 6),
        mcnemar_p_value=round(mcnemar_p, 6) if mcnemar_p is not None else None,
        verdict=verdict,
    )
