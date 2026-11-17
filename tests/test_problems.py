"""基准函数的正确性与可复现性测试。"""

import numpy as np
import pytest

from ico.problems import FUNCTION_KEYS, make_benchmark


@pytest.mark.parametrize("key", FUNCTION_KEYS)
def test_optimum_value_matches(key):
    """在最优点处应取到已知全局最优值。"""
    problem = make_benchmark(key, dim=10)
    value = problem.evaluate(problem.optimum_x)
    assert value == pytest.approx(problem.optimum_value, abs=1e-8)


@pytest.mark.parametrize("key", FUNCTION_KEYS)
def test_vectorized_equals_loop(key):
    """种群整体评估与逐个评估结果一致。"""
    problem = make_benchmark(key, dim=6)
    rng = np.random.default_rng(42)
    X = rng.uniform(problem.lb, problem.ub, size=(9, 6))

    batch = problem.evaluate(X)
    loop = np.array([problem.evaluate(x) for x in X])

    assert batch.shape == (9,)
    np.testing.assert_allclose(batch, loop, rtol=1e-12, atol=1e-12)
    assert isinstance(problem.evaluate(X[0]), float)


def test_invalid_shape_raises():
    problem = make_benchmark("sphere", dim=5)
    with pytest.raises(ValueError):
        problem.evaluate(np.zeros((3, 4)))


def test_unknown_function_raises():
    with pytest.raises(ValueError):
        make_benchmark("not_a_function", dim=5)


def test_rotation_and_shift_are_deterministic():
    """相同 key + dim 构造出的旋转矩阵/偏移向量必须完全一致（可复现的前提）。"""
    a = make_benchmark("rotated_rastrigin", dim=8)
    b = make_benchmark("rotated_rastrigin", dim=8)
    np.testing.assert_array_equal(a.rotation, b.rotation)
    assert np.allclose(a.rotation @ a.rotation.T, np.eye(8), atol=1e-10)

    c = make_benchmark("shifted_griewank", dim=8)
    d = make_benchmark("shifted_griewank", dim=8)
    np.testing.assert_array_equal(c.shift, d.shift)
    # 最优解应位于搜索空间内部
    assert np.all(c.optimum_x >= c.lb) and np.all(c.optimum_x <= c.ub)


def test_rotation_breaks_separability():
    """旋转后的 Rastrigin 在单维扰动下与原函数表现不同，说明旋转确实生效。"""
    plain = make_benchmark("rastrigin", dim=5)
    rotated = make_benchmark("rotated_rastrigin", dim=5)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 5))
    assert not np.allclose(plain.evaluate(X), rotated.evaluate(X))
