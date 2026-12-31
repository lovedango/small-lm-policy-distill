"""Paired statistical testing for IEEE-grade empirical reporting (Primary Owner: 甲).

Hardened per 5-agent pre-GPU audit:
1. Exact two-sided descriptive McNemar binomial tests within individual seeds.
2. Crossed paired bootstrap over both seeds and questions, with Monte Carlo floor
   `(1 + count) / (B + 1)` per tail and a conditional question-only sensitivity interval.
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
    mcnemar_p_values_by_seed: list[float]
    question_only_ci95_pp: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mcnemar_exact_pvalue(outcomes_a: list[bool], outcomes_b: list[bool]) -> float:
    """Exact two-sided McNemar binomial p-value for paired binary outcomes."""
    if not len(outcomes_a) or len(outcomes_a) != len(outcomes_b):
        raise ValueError("Paired outcome lists must have identical nonzero lengths.")
    pair = np.asarray([outcomes_a, outcomes_b])
    if pair.ndim != 2 or not np.isin(pair, (0, 1)).all():
        raise ValueError("McNemar requires paired binary outcomes.")
    b_only = int(np.sum(pair[1] > pair[0]))
    a_only = int(np.sum(pair[0] > pair[1]))
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    numerator = 2 * sum(math.comb(n, i) for i in range(k + 1))
    # The exact rational can be smaller than the smallest positive float.
    return max(math.ulp(0.0), min(1.0, numerator / (2 ** n)))


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down family-wise adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Expected finite p-values in [0, 1].")
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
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
    """Resample the crossed [seed, question] design, sharing draws between paired routes.

    The caller must align seeds and questions first. The percentile interval and two-sided
    bootstrap tail estimate are approximate, particularly with very few training seeds.
    """
    arr_a = np.asarray(outcomes_a_by_seed)
    arr_b = np.asarray(outcomes_b_by_seed)
    if arr_a.ndim != 2 or arr_a.shape != arr_b.shape:
        raise ValueError(f"Expected identical 2D shapes [K, N], got {arr_a.shape} vs {arr_b.shape}")

    n_seeds, n_questions = arr_a.shape
    if n_questions == 0 or n_seeds == 0 or n_resamples <= 0:
        raise ValueError("Expected positive numbers of seeds, questions and resamples.")
    if not np.isin(arr_a, (0, 1)).all() or not np.isin(arr_b, (0, 1)).all():
        raise ValueError("Bootstrap requires paired binary outcomes.")

    seed_means_a = arr_a.mean(axis=1) * 100.0
    seed_means_b = arr_b.mean(axis=1) * 100.0
    seed_deltas = [round(float(b - a), 3) for a, b in zip(seed_means_a, seed_means_b, strict=True)]

    mean_a = float(seed_means_a.mean())
    mean_b = float(seed_means_b.mean())
    sd_a = float(seed_means_a.std(ddof=1)) if n_seeds > 1 else 0.0
    sd_b = float(seed_means_b.std(ddof=1)) if n_seeds > 1 else 0.0

    diff = arr_b.astype(np.int8) - arr_a.astype(np.int8)
    obs_delta = float(diff.mean()) * 100.0

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_resamples)
    conditional = np.empty(n_resamples)
    for start in range(0, n_resamples, 256):
        size = min(256, n_resamples - start)
        # Same sampled question IDs for every seed, preserving within-question dependence.
        q_idx = rng.integers(n_questions, size=(size, n_questions))
        totals = np.stack([row[q_idx].sum(axis=1) for row in diff], axis=1)
        s_idx = rng.integers(n_seeds, size=(size, n_seeds))
        conditional[start : start + size] = totals.mean(axis=1) * (100.0 / n_questions)
        boot_deltas[start : start + size] = (
            np.take_along_axis(totals, s_idx, axis=1).mean(axis=1) * (100.0 / n_questions)
        )

    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    # Phipson-Smyth Monte Carlo floor: never returns invalid literal 0.0
    c_le = int(np.sum(boot_deltas <= 0.0))
    c_ge = int(np.sum(boot_deltas >= 0.0))
    p_le = (1 + c_le) / (n_resamples + 1)
    p_ge = (1 + c_ge) / (n_resamples + 1)
    boot_p = min(1.0, 2.0 * min(p_le, p_ge))

    mcnemar_ps = [
        mcnemar_exact_pvalue(a, b)
        for a, b in zip(outcomes_a_by_seed, outcomes_b_by_seed, strict=True)
    ]

    all_pos = all(d > 0.0 for d in seed_deltas)
    all_neg = all(d < 0.0 for d in seed_deltas)
    if boot_p >= 0.05:
        verdict = "INDISTINGUISHABLE"
    elif ci_low > 0.0:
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
        bootstrap_p_value=boot_p,
        mcnemar_p_value=mcnemar_ps[0] if n_seeds == 1 else None,
        mcnemar_p_values_by_seed=mcnemar_ps,
        question_only_ci95_pp=np.percentile(conditional, [2.5, 97.5]).round(3).tolist(),
        verdict=verdict,
    )
