"""算法基类与统一的运行结果结构。"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..problems import Benchmark

__all__ = ["Algorithm", "RunResult"]


@dataclass
class RunResult:
    """一次独立运行的结果。

    history 记录**每次迭代结束时的历史最优值**，fe 是与 history 等长的累计评价次数，
    二者一起画出"按评价次数"的收敛曲线。不同算法每代消耗的评价次数可能不同
    （例如 SBOA 每代要评估探索、开发两组解），用 fe 作横轴才能公平比较。
    """

    algorithm: str
    problem: str
    seed: int
    best_f: float
    best_x: np.ndarray = field(repr=False)
    history: np.ndarray = field(repr=False)
    fe: np.ndarray = field(repr=False)
    nfes: int
    runtime_s: float


class Algorithm(ABC):
    """所有算法的公共父类。

    子类只需实现 ``_optimize``，公共的计时、评价次数统计、随机数生成器管理在此完成。
    每个算法实例持有独立的 ``numpy.random.Generator``，因此给定相同的 ``seed``
    即可完全复现一次运行。
    """

    name: str = "base"
    # 每代消耗的评价次数（种群规模 × 该值）；SBOA 每代评估探索、开发两组解，取 2
    evals_per_iter: int = 1

    def __init__(self, pop_size: int = 50, max_iter: int = 500, seed: int = 0) -> None:
        if pop_size < 2:
            raise ValueError("pop_size 至少为 2")
        if max_iter < 1:
            raise ValueError("max_iter 至少为 1")
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self._nfes = 0

    # ---- 供子类调用的小工具 -------------------------------------------
    def _init_population(self, problem: Benchmark) -> np.ndarray:
        """在搜索空间内均匀随机初始化种群。"""
        return self.rng.uniform(
            problem.lb, problem.ub, size=(self.pop_size, problem.dim)
        )

    @staticmethod
    def _clip(problem: Benchmark, X: np.ndarray) -> np.ndarray:
        """越界个体拉回边界（工程上最常用的边界处理方式）。"""
        return np.clip(X, problem.lb, problem.ub)

    def _evaluate(self, problem: Benchmark, X: np.ndarray) -> np.ndarray:
        """评估种群并累计评价次数（nfes）。"""
        values = np.asarray(problem.evaluate(X), dtype=float)
        self._nfes += X.shape[0]
        return values

    # ---- 统一入口 -------------------------------------------------------
    def run(self, problem: Benchmark) -> RunResult:
        """执行一次完整优化，返回运行结果。

        评价次数预算统一为 ``pop_size × (max_iter + 1)``，各算法在预算内自行决定迭代多少代：
        每代评估一次种群的算法跑 ``max_iter`` 代，SBOA 每代评估两次（探索 + 开发），只跑一半。
        这样比较的是"同等评价次数下的解质量"，而不是"同等代数"。
        """
        self.rng = np.random.default_rng(self.seed)
        self._nfes = 0
        self.max_nfes = self.pop_size * (self.max_iter + 1)
        start = time.perf_counter()
        best_x, best_f, history = self._optimize(problem)
        runtime = time.perf_counter() - start

        history = np.asarray(history, dtype=float)
        step = self.evals_per_iter * self.pop_size
        fe = self.pop_size + step * np.arange(history.size, dtype=float)
        return RunResult(
            algorithm=self.name,
            problem=problem.key,
            seed=self.seed,
            best_f=float(best_f),
            best_x=np.asarray(best_x, dtype=float),
            history=history,
            fe=fe,
            nfes=self._nfes,
            runtime_s=float(runtime),
        )

    @abstractmethod
    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        """返回 (最优解, 最优值, 历史最优序列)。"""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.name} pop={self.pop_size} iter={self.max_iter} seed={self.seed}>"
