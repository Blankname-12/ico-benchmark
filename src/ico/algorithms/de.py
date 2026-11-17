"""差分进化（Differential Evolution, DE）。

Storn R, Price K. Differential evolution: a simple and efficient heuristic for global
optimization over continuous spaces[J]. Journal of Global Optimization, 1997, 11(4): 341-359.

采用最常用的 DE/rand/1/bin 策略：

    v_i = x_{r1} + F · (x_{r2} − x_{r3})
    u_{i,j} = v_{i,j}  若 rand < CR 或 j == jrand，否则 x_{i,j}

三种个体下标互不相同且不等于 i。父代与试验向量做一对一贪婪选择（"适者生存"），
因此种群不会退化。DE 是连续优化中最强的经典基线之一。
"""

from __future__ import annotations

import numpy as np

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["DifferentialEvolution"]


class DifferentialEvolution(Algorithm):
    name = "DE"

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
        *,
        F: float = 0.5,
        CR: float = 0.9,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.F = float(F)
        self.CR = float(CR)

    def _indices(self, n: int) -> np.ndarray:
        """为每个个体抽取 r1、r2、r3：三者互不相同，且都不等于个体自身。"""
        idx = self.rng.integers(0, n, size=(n, 3))
        rows = np.arange(n)
        bad = (
            (idx == rows[:, None]).any(axis=1)
            | (idx[:, 0] == idx[:, 1])
            | (idx[:, 0] == idx[:, 2])
            | (idx[:, 1] == idx[:, 2])
        )
        while bad.any():
            count = int(bad.sum())
            idx[bad] = self.rng.integers(0, n, size=(count, 3))
            bad = (
                (idx == rows[:, None]).any(axis=1)
                | (idx[:, 0] == idx[:, 1])
                | (idx[:, 0] == idx[:, 2])
                | (idx[:, 1] == idx[:, 2])
            )
        return idx

    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        n, dim = self.pop_size, problem.dim
        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)

        best_index = int(np.argmin(fit))
        best_x, best_f = pop[best_index].copy(), float(fit[best_index])
        history = [best_f]
        rows = np.arange(n)

        for _ in range(self.max_iter):
            idx = self._indices(n)
            mutant = pop[idx[:, 0]] + self.F * (pop[idx[:, 1]] - pop[idx[:, 2]])
            mutant = self._clip(problem, mutant)

            # 二项式交叉：至少有一个分量来自变异向量，保证试验向量与父代不同
            cross = self.rng.random((n, dim)) < self.CR
            jrand = self.rng.integers(0, dim, size=n)
            cross[rows, jrand] = True
            trial = np.where(cross, mutant, pop)

            trial_fit = self._evaluate(problem, trial)
            improved = trial_fit < fit
            pop[improved] = trial[improved]
            fit[improved] = trial_fit[improved]

            index = int(np.argmin(fit))
            if fit[index] < best_f:
                best_f = float(fit[index])
                best_x = pop[index].copy()
            history.append(best_f)

        return best_x, best_f, np.asarray(history)
