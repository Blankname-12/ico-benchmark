"""统计分析函数测试。"""

import numpy as np
import pytest

from ico.analysis import (
    average_ranks,
    cliffs_delta,
    friedman_test,
    group_finals,
    holm_adjust,
    pairwise_wilcoxon,
    summarize,
)


def test_holm_adjust_known_example():
    p = np.array([0.01, 0.02, 0.03])
    adjusted = holm_adjust(p)
    np.testing.assert_allclose(adjusted, [0.03, 0.04, 0.04], atol=1e-12)


def test_holm_adjust_never_exceeds_one():
    adjusted = holm_adjust(np.array([0.4, 0.5, 0.9]))
    assert np.all(adjusted <= 1.0)
    assert np.all(adjusted >= np.array([0.4, 0.5, 0.9]))


def test_cliffs_delta_extremes():
    assert cliffs_delta(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == pytest.approx(1.0)
    assert cliffs_delta(np.array([5.0, 6.0]), np.array([1.0, 2.0])) == pytest.approx(-1.0)
    assert cliffs_delta(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.0)


def _synthetic_rows():
    rng = np.random.default_rng(0)
    rows = []
    for fn in ("sphere", "rastrigin"):
        for algo, loc, scale in (("A", 10.0, 1.0), ("B", 1.0, 1.0), ("C", 0.1, 0.1)):
            for run in range(1, 11):
                rows.append(
                    {
                        "function": fn,
                        "category": "单峰" if fn == "sphere" else "多峰",
                        "algorithm": algo,
                        "run": run,
                        "seed": run,
                        "dim": 10,
                        "pop_size": 20,
                        "max_iter": 50,
                        "best_f": float(rng.normal(loc=loc, scale=scale)),
                        "runtime_s": 0.01,
                        "nfes": 20 * 51,
                    }
                )
    return rows


def test_group_and_summarize():
    grouped = group_finals(_synthetic_rows())
    assert set(grouped) == {"sphere", "rastrigin"}
    assert grouped["sphere"]["A"].size == 10

    summary = summarize(_synthetic_rows())
    assert len(summary) == 6
    assert {"best", "mean", "std", "median", "worst"} <= set(summary[0])


def test_average_ranks_orders_by_quality():
    rows = _synthetic_rows()
    ranks = average_ranks(summarize(rows))
    assert ranks["C"] < ranks["B"] < ranks["A"]


def test_pairwise_wilcoxon_detects_clear_difference():
    rows = _synthetic_rows()
    results = pairwise_wilcoxon(rows)
    assert results, "应产生检验结果"
    for item in results:
        assert 0.0 <= item["p_value"] <= 1.0
        assert 0.0 <= item["p_holm"] <= 1.0
    # A 与 C 差距极大，校正后仍应显著
    ac = [r for r in results if {r["algorithm_a"], r["algorithm_b"]} == {"A", "C"}]
    assert ac and all(r["significant"] for r in ac)


def test_friedman_test_runs():
    result = friedman_test(_synthetic_rows())
    assert result["n_functions"] == 2
    assert 0.0 <= result["p_value"] <= 1.0
    assert set(result["mean_rank"]) == {"A", "B", "C"}
