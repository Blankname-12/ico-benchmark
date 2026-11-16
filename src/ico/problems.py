"""基准测试函数库。

约定
----
* 全部为**最小化**问题；
* 搜索空间为轴对齐的超立方体 ``[lb, ub]^dim``；
* ``evaluate`` 既接受形状 ``(dim,)`` 的单个解，也接受形状 ``(n, dim)`` 的种群，
  后者返回 ``(n,)`` 的适应度数组，便于向量化评估；
* 旋转矩阵、偏移向量在构造时由**固定种子**生成，因此同一 ``key + dim``
  在不同进程、不同算法之间完全一致，保证实验可复现。
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Benchmark",
    "FUNCTIONS",
    "FUNCTION_KEYS",
    "make_benchmark",
    "function_table",
]


def _stable_seed(*parts: object) -> int:
    """由字符串片段生成稳定的整数种子（跨进程一致，不受 PYTHONHASHSEED 影响）。"""
    text = "|".join(str(p) for p in parts)
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def _rotation_matrix(dim: int, seed: int) -> np.ndarray:
    """生成 ``dim × dim`` 的正交旋转矩阵（det = +1）。

    对标准高斯矩阵做 QR 分解并修正对角线符号，得到均匀分布于正交群的矩阵。
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if np.linalg.det(q) < 0:  # 排除镜像，只保留纯旋转
        q[:, 0] *= -1.0
    return q


@dataclass(frozen=True)
class Benchmark:
    """基准函数基类。

    Attributes
    ----------
    key         : 注册名，如 ``"sphere"``
    label       : 展示名，图表标题与统计表里用的中文名，如 ``"球函数（Sphere）"``
    category    : 函数类型：单峰 / 多峰 / 旋转 / 偏移
    dim         : 决策变量维数
    lb, ub      : 搜索空间上下界（各维相同）
    optimum_value : 全局最优值
    rotation    : 旋转矩阵（``y = R x``），非旋转函数为 ``None``
    shift       : 偏移向量（``z = x - o``），非偏移函数为 ``None``
    """

    key: str
    label: str
    category: str
    dim: int
    lb: float
    ub: float
    optimum_value: float = 0.0
    rotation: np.ndarray | None = field(default=None, repr=False, compare=False)
    shift: np.ndarray | None = field(default=None, repr=False, compare=False)

    # ---- 基本属性 -------------------------------------------------------
    @property
    def bounds(self) -> tuple[float, float]:
        return self.lb, self.ub

    @property
    def span(self) -> float:
        """搜索空间边长，用于速度上限、初始化尺度等。"""
        return float(self.ub - self.lb)

    @property
    def optimum_x(self) -> np.ndarray:
        """已知全局最优解。"""
        if self.shift is None:
            return np.zeros(self.dim)
        return self.shift.copy()

    # ---- 评估 -----------------------------------------------------------
    def evaluate(self, X: np.ndarray) -> np.ndarray | float:
        """评估单个解 ``(dim,)`` 或整个种群 ``(n, dim)``。"""
        arr = np.asarray(X, dtype=float)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"{self.key}: 期望形状 (dim,) 或 (n, dim)，得到 {arr.shape}")
        values = np.asarray(self._evaluate(arr), dtype=float).reshape(-1)
        if single:
            return float(values[0])
        return values

    def _evaluate(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - 抽象
        raise NotImplementedError

    def __repr__(self) -> str:  # 便于日志阅读
        return f"<{self.label} dim={self.dim} dom=[{self.lb:g}, {self.ub:g}]>"


# ---------------------------------------------------------------------------
# 具体函数
# ---------------------------------------------------------------------------
class Sphere(Benchmark):
    """球函数（Sphere）：单峰、可分，最优点处地形平缓，用于考察开发（exploitation）能力。"""

    KEY = "sphere"
    NAME = "球函数"
    LABEL = "球函数（Sphere）"
    CATEGORY = "单峰"
    DEFAULT_LB = -100.0
    DEFAULT_UB = 100.0

    def __init__(self, dim: int = 30):
        super().__init__(
            key=self.KEY,
            label=self.LABEL,
            category=self.CATEGORY,
            dim=dim,
            lb=self.DEFAULT_LB,
            ub=self.DEFAULT_UB,
        )

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        return np.sum(X**2, axis=1)


class Rosenbrock(Benchmark):
    """罗森布罗克函数（Rosenbrock）：单峰，但存在狭长弯曲低谷，考察算法沿谷底推进的能力。"""

    KEY = "rosenbrock"
    NAME = "罗森布罗克函数"
    LABEL = "罗森布罗克函数（Rosenbrock）"
    CATEGORY = "单峰"
    DEFAULT_LB = -30.0
    DEFAULT_UB = 30.0

    def __init__(self, dim: int = 30):
        super().__init__(
            key=self.KEY,
            label=self.LABEL,
            category=self.CATEGORY,
            dim=dim,
            lb=self.DEFAULT_LB,
            ub=self.DEFAULT_UB,
        )

    @property
    def optimum_x(self) -> np.ndarray:
        """Rosenbrock 的全局最优解为全 1 向量。"""
        return np.ones(self.dim)

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        x, xn = X[:, :-1], X[:, 1:]
        return np.sum(100.0 * (xn - x**2) ** 2 + (1.0 - x) ** 2, axis=1)


class Rastrigin(Benchmark):
    """多峰余弦函数（Rastrigin）：多峰、可分，在球函数基础上叠加大量局部极值。"""

    KEY = "rastrigin"
    NAME = "多峰余弦函数"
    LABEL = "多峰余弦函数（Rastrigin）"
    CATEGORY = "多峰"
    DEFAULT_LB = -5.12
    DEFAULT_UB = 5.12

    def __init__(self, dim: int = 30):
        super().__init__(
            key=self.KEY,
            label=self.LABEL,
            category=self.CATEGORY,
            dim=dim,
            lb=self.DEFAULT_LB,
            ub=self.DEFAULT_UB,
        )

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        return 10.0 * self.dim + np.sum(X**2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


class Ackley(Benchmark):
    """阿克利函数（Ackley）：多峰、强耦合，存在大片平坦区域与中心尖峰。"""

    KEY = "ackley"
    NAME = "阿克利函数"
    LABEL = "阿克利函数（Ackley）"
    CATEGORY = "多峰"
    DEFAULT_LB = -32.0
    DEFAULT_UB = 32.0

    def __init__(self, dim: int = 30):
        super().__init__(
            key=self.KEY,
            label=self.LABEL,
            category=self.CATEGORY,
            dim=dim,
            lb=self.DEFAULT_LB,
            ub=self.DEFAULT_UB,
        )

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[1]
        sq = np.sum(X**2, axis=1) / n
        cs = np.sum(np.cos(2.0 * np.pi * X), axis=1) / n
        return -20.0 * np.exp(-0.2 * np.sqrt(sq)) - np.exp(cs) + 20.0 + np.e


class RotatedRastrigin(Benchmark):
    """旋转多峰余弦函数（Rotated Rastrigin）：局部极值沿随机方向分布，破坏可分离性。

    旋转不改变最优值（``x* = 0``），但使逐维独立更新的算法明显吃亏，
    因此常用来检验算法的**旋转不变性**。
    """

    KEY = "rotated_rastrigin"
    NAME = "旋转多峰余弦函数"
    LABEL = "旋转多峰余弦函数（Rotated Rastrigin）"
    CATEGORY = "旋转"
    DEFAULT_LB = -5.12
    DEFAULT_UB = 5.12

    def __init__(self, dim: int = 30):
        rotation = _rotation_matrix(dim, _stable_seed(self.KEY, dim))
        super().__init__(
            key=self.KEY,
            label=self.LABEL,
            category=self.CATEGORY,
            dim=dim,
            lb=self.DEFAULT_LB,
            ub=self.DEFAULT_UB,
            rotation=rotation,
        )

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        Y = X @ self.rotation.T  # y = R x
        return 10.0 * self.dim + np.sum(Y**2 - 10.0 * np.cos(2.0 * np.pi * Y), axis=1)


class ShiftedGriewank(Benchmark):
    """偏移格里万克函数（Shifted Griewank）：最优解从原点移到随机点 ``o``，检验能否收敛到非零位置。"""

    KEY = "shifted_griewank"
    NAME = "偏移格里万克函数"
    LABEL = "偏移格里万克函数（Shifted Griewank）"
    CATEGORY = "偏移"
    DEFAULT_LB = -600.0
    DEFAULT_UB = 600.0

    def __init__(self, dim: int = 30):
        rng = np.random.default_rng(_stable_seed(self.KEY, dim))
        # 令最优解落在搜索空间内部、偏离原点约 20% 的区域
        shift = rng.uniform(-0.2, 0.2, size=dim) * (self.DEFAULT_UB - self.DEFAULT_LB)
        super().__init__(
            key=self.KEY,
            label=self.LABEL,
            category=self.CATEGORY,
            dim=dim,
            lb=self.DEFAULT_LB,
            ub=self.DEFAULT_UB,
            shift=shift,
        )

    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        z = X - self.shift
        idx = np.arange(1, self.dim + 1, dtype=float)
        s = np.sum(z**2, axis=1) / 4000.0
        p = np.prod(np.cos(z / np.sqrt(idx)), axis=1)
        return 1.0 + s - p


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
FUNCTIONS: dict[str, type[Benchmark]] = {
    "sphere": Sphere,
    "rosenbrock": Rosenbrock,
    "rastrigin": Rastrigin,
    "ackley": Ackley,
    "rotated_rastrigin": RotatedRastrigin,
    "shifted_griewank": ShiftedGriewank,
}

FUNCTION_KEYS: tuple[str, ...] = tuple(FUNCTIONS)


def make_benchmark(key: str, dim: int = 30) -> Benchmark:
    """按注册名构造基准函数实例。"""
    try:
        cls = FUNCTIONS[key]
    except KeyError:
        raise ValueError(f"未知的测试函数 {key!r}，可选：{', '.join(FUNCTION_KEYS)}") from None
    if dim < 2:
        raise ValueError("dim 至少为 2")
    return cls(dim)


def function_table() -> list[dict[str, object]]:
    """返回函数清单，便于生成文档表格或打印实验配置。"""
    return [
        {
            "key": key,
            "label": cls.LABEL,
            "category": cls.CATEGORY,
            "domain": (cls.DEFAULT_LB, cls.DEFAULT_UB),
        }
        for key, cls in FUNCTIONS.items()
    ]
