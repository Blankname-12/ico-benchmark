from itertools import product

import numpy as np
from scipy.stats import mannwhitneyu

from ico.rank_sum import paired_rank_sum, rank_sum_comparisons


def test_paired_rank_sum_counts_tied_permutations():
    a = np.array([0, 0, 1, 4, 5])
    b = np.array([1, 2, 1, 2, 6])
    center = len(a) * len(b) / 2
    observed = abs(mannwhitneyu(a, b).statistic - center)
    extreme = 0
    for swap in product((False, True), repeat=len(a)):
        x, y = np.where(swap, b, a), np.where(swap, a, b)
        extreme += abs(mannwhitneyu(x, y).statistic - center) >= observed
    assert paired_rank_sum(a, b) == extreme / 2 ** len(a)


def test_rank_sum_preserves_tiny_ordered_differences():
    a, b = np.zeros(10), np.full(10, 1e-40)
    comparison, = rank_sum_comparisons({"A": a, "B": b})
    assert comparison["delta"] == 1
    assert comparison["holm_pair"] == 2 / 2 ** 10
    assert comparison["holm_u"] < .05
