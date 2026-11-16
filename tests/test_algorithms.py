"""算法主流程测试：收敛性、确定性、边界与评价次数。"""

import numpy as np
import pytest

from ico.algorithms import ALGORITHM_KEYS, ALGORITHMS
from ico.problems import make_benchmark


@pytest.mark.parametrize("name", ALGORITHM_KEYS)
def test_history_monotone_and_budget(name):
    problem = make_benchmark("rastrigin", dim=8)
    algo = ALGORITHMS[name](pop_size=20, max_iter=50, seed=7)
    result = algo.run(problem)

    assert result.history.size >= 2
    assert np.all(np.diff(result.history) <= 1e-12), "历史最优值必须单调不增"
    # 评价预算对齐：每代评价次数不同的算法，代数不同但总评价次数相同
    assert result.nfes == 20 * 51
    assert result.fe.shape == result.history.shape
    assert result.fe[-1] == pytest.approx(result.nfes)
    assert np.all(np.diff(result.fe) > 0)
    assert np.isfinite(result.best_f)


@pytest.mark.parametrize("name", ALGORITHM_KEYS)
def test_identical_seed_is_reproducible(name):
    problem = make_benchmark("ackley", dim=6)
    first = ALGORITHMS[name](pop_size=15, max_iter=30, seed=123).run(problem)
    second = ALGORITHMS[name](pop_size=15, max_iter=30, seed=123).run(problem)

    assert first.best_f == pytest.approx(second.best_f, rel=0, abs=0)
    np.testing.assert_array_equal(first.history, second.history)
    np.testing.assert_array_equal(first.best_x, second.best_x)


@pytest.mark.parametrize("name", ALGORITHM_KEYS)
def test_solution_within_bounds(name):
    problem = make_benchmark("rosenbrock", dim=5)
    result = ALGORITHMS[name](pop_size=12, max_iter=25, seed=3).run(problem)
    assert np.all(result.best_x >= problem.lb - 1e-12)
    assert np.all(result.best_x <= problem.ub + 1e-12)


@pytest.mark.parametrize("name", ALGORITHM_KEYS)
def test_converges_on_sphere(name):
    """在简单单峰函数上，算法应把初始种群的最优值降低两个数量级以上。

    初始种群在 [-100, 100]^10 上的随机解适应度约为 1e4，这个门槛只验证
    "算法在正常工作"，不比较算法强弱（强弱由基准实验判断）。
    """
    problem = make_benchmark("sphere", dim=10)
    result = ALGORITHMS[name](pop_size=30, max_iter=150, seed=1).run(problem)
    initial = float(result.history[0])
    assert result.best_f < initial * 1e-2, (
        f"{name} 未在预算内收敛：初始 {initial:.3e} → 最终 {result.best_f:.3e}"
    )


def test_different_seeds_give_different_runs():
    problem = make_benchmark("sphere", dim=5)
    a = ALGORITHMS["SSA"](pop_size=10, max_iter=20, seed=1).run(problem)
    b = ALGORITHMS["SSA"](pop_size=10, max_iter=20, seed=2).run(problem)
    assert a.best_f != b.best_f


def test_all_registered_algorithms_have_results():
    """注册表里的每个算法都能在同一个函数上跑完，且评价次数一致。"""
    problem = make_benchmark("sphere", dim=6)
    nfes = set()
    for name in ALGORITHM_KEYS:
        result = ALGORITHMS[name](pop_size=15, max_iter=20, seed=5).run(problem)
        assert result.algorithm == name
        assert result.history.size >= 2
        assert result.best_f == pytest.approx(result.history[-1])
        nfes.add(result.nfes)
    assert nfes == {15 * 21}, f"不同算法的评价次数不一致：{nfes}"
