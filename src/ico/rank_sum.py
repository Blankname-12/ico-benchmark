"""Rank-sum comparisons for paired benchmark runs."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy import stats

from .analysis import holm_adjust


def paired_rank_sum(a: np.ndarray, b: np.ndarray) -> float:
    """Return the exact two-sided p-value from within-pair label swaps."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("rank-sum inputs must be nonempty paired 1-D samples")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("rank-sum inputs must be finite")
    a_ranks, b_ranks = np.split((2 * stats.rankdata(np.r_[a, b])).astype(int), 2)
    differences = a_ranks - b_ranks
    observed = abs(int(differences.sum()))
    counts = Counter({0: 1})
    for difference in differences.tolist():
        swapped = Counter()
        for total, multiplicity in counts.items():
            swapped[total + difference] += multiplicity
            swapped[total - difference] += multiplicity
        counts = swapped
    return sum(n for total, n in counts.items() if abs(total) >= observed) / (2 ** len(a))


def rank_sum_comparisons(samples: dict[str, np.ndarray]) -> list[dict]:
    """Compare algorithms for one function; samples must share seed order."""
    results = []
    for a, b in combinations(samples, 2):
        x, y = samples[a], samples[b]
        p_pair = paired_rank_sum(x, y)
        u, p_u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
        results.append({
            "a": a, "b": b, "u": float(u), "p_u": float(p_u), "p_pair": p_pair,
            "delta": 1 - 2 * float(u) / (len(x) * len(y)),
        })
    for method in ("u", "pair"):
        adjusted = holm_adjust([row[f"p_{method}"] for row in results])
        for row, p in zip(results, adjusted):
            row[f"holm_{method}"] = float(p)
    return results
