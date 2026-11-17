"""CEC2017 官方测试集的适配层（可选依赖 opfunu-core）。

CEC2017 的函数带官方旋转与偏移数据，最优值为 100×i（i 为函数编号）。
opfunu 的 evaluate 只接受一维向量，这里包一层，使其与项目内算法接口一致。
"""

from __future__ import annotations

import numpy as np

__all__ = ["CecProblem", "CEC2017_SUBSET", "make_cec_problem"]

# 选取覆盖四类函数的 6 个代表：单峰 F1、多峰 F4/F5、混合 F11/F15、组合 F22
CEC2017_SUBSET = {
    "cec2017_f1": ("F12017", "CEC2017 F1（Bent Cigar，单峰）", "单峰", 100.0),
    "cec2017_f4": ("F42017", "CEC2017 F4（Rosenbrock，多峰）", "多峰", 400.0),
    "cec2017_f5": ("F52017", "CEC2017 F5（Rastrigin，多峰）", "多峰", 500.0),
    "cec2017_f11": ("F112017", "CEC2017 F11（Hybrid 1，混合）", "混合", 1100.0),
    "cec2017_f15": ("F152017", "CEC2017 F15（Hybrid 5，混合）", "混合", 1500.0),
    "cec2017_f22": ("F222017", "CEC2017 F22（Composition 2，组合）", "组合", 2200.0),
}


class CecProblem:
    """把 opfunu 的 CEC 函数包装成与 Benchmark 相同的接口。"""

    def __init__(self, key: str, dim: int = 10):
        from opfunu.cec_based import cec2017

        class_name, label, category, optimum = CEC2017_SUBSET[key]
        self._fn = getattr(cec2017, class_name)(ndim=dim)
        self.key = key
        self.label = label
        self.category = category
        self.optimum_value = optimum
        self.dim = dim
        self.lb = float(np.min(self._fn.lb))
        self.ub = float(np.max(self._fn.ub))

    @property
    def span(self) -> float:
        return self.ub - self.lb

    def evaluate(self, X):
        arr = np.asarray(X, dtype=float)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        values = np.array([float(self._fn.evaluate(x)) for x in arr])
        return float(values[0]) if single else values


def make_cec_problem(key: str, dim: int = 10) -> CecProblem:
    return CecProblem(key, dim)
