"""秘书鸟优化算法（Secretary Bird Optimization Algorithm, SBOA）。

Fu Y, Liu D, Chen J, He L. Secretary bird optimization algorithm: a new metaheuristic for
solving global optimization problems[J]. Artificial Intelligence Review, 2024, 57(5): 123.

2024 年提出的群体智能算法，是本文算法集中最新的一种。算法把秘书鸟的捕猎与逃生行为
分成两个阶段：

* **探索阶段（捕猎）**：按迭代进度分三段。前 1/3 随机搜索猎物位置；
  中段围绕当前最优解做指数收缩；后段用莱维飞行在最优解附近做长步跳跃。
* **开发阶段（逃生）**：两种策略二选一。要么飞跑（以最优解为中心、步长按迭代衰减），
  要么伪装（向随机个体的方向小幅移动）。

每代评估两次（探索、开发各一次），因此同等评价预算下只迭代一半的代数。
"""

from __future__ import annotations

import numpy as np
from scipy.special import gamma

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["SecretaryBird"]


class SecretaryBird(Algorithm):
    name = "SBOA"
    evals_per_iter = 2

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
        *,
        q: float = 0.5,
        eta: float = 1.5,
        use_exploitation: bool = True,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.q = float(q)
        self.eta = float(eta)
        self.use_exploitation = bool(use_exploitation)
        if not self.use_exploitation:
            self.evals_per_iter = 1  # 消融：去掉逃生阶段后每代只评估一次

    def _levy(self, dim: int) -> np.ndarray:
        """莱维飞行步长：0.01 × u·σ / |v|^(1/η)，σ 由 Γ 函数给出，η = 1.5。"""
        eta = self.eta
        sigma = (
            gamma(1.0 + eta) * np.sin(np.pi * eta / 2.0)
            / (gamma((1.0 + eta) / 2.0) * eta * 2.0 ** ((eta - 1.0) / 2.0))
        ) ** (1.0 / eta)
        u = self.rng.standard_normal(dim) * sigma
        v = self.rng.standard_normal(dim)
        return 0.01 * u / np.abs(v) ** (1.0 / eta)

    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        n, dim = self.pop_size, problem.dim
        # 评价预算决定实际迭代代数：每代 2 次评估
        iterations = max(1, (self.max_nfes - self.pop_size) // (self.evals_per_iter * self.pop_size))

        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)
        index = int(np.argmin(fit))
        best_x, best_f = pop[index].copy(), float(fit[index])
        history = [best_f]
        rows = np.arange(n)

        for t in range(1, iterations + 1):
            progress = t / iterations

            # ---------- 探索：捕猎 ----------
            if t < iterations / 3.0:
                r2 = self.rng.random((1, dim))
                r_idx1 = self.rng.integers(0, n, n)
                r_idx2 = self.rng.integers(0, n, n)
                candidate = pop + r2 * (pop[r_idx1] - pop[r_idx2])
            elif t < 2.0 * iterations / 3.0:
                RB = self.rng.standard_normal((n, dim))
                candidate = best_x + np.exp(progress**4) * (RB - 0.5) * (best_x - pop)
            else:
                RL = 0.5 * self._levy(dim)
                candidate = best_x + (1.0 - progress) ** (2.0 * progress) * pop * RL

            candidate = self._clip(problem, candidate)
            candidate_fit = self._evaluate(problem, candidate)
            improved = candidate_fit < fit
            pop[improved] = candidate[improved]
            fit[improved] = candidate_fit[improved]

            if not self.use_exploitation:
                index = int(np.argmin(fit))
                if fit[index] < best_f:
                    best_f = float(fit[index])
                    best_x = pop[index].copy()
                history.append(best_f)
                continue

            # ---------- 开发：逃生 ----------
            r3 = self.rng.random((n, 1))
            RB = self.rng.standard_normal((n, dim))
            r4 = self.rng.standard_normal((n, dim))
            random_idx = self.rng.integers(0, n, n)
            scale = self.rng.integers(1, 3, size=n).astype(float)[:, None]  # l ∈ {1, 2}
            escape = np.where(
                self.q < r3,
                best_x + (2.0 * RB - 1.0) * (1.0 - progress) ** 2 * pop,
                pop + r4 * (pop[random_idx] - scale * pop),
            )
            escape = self._clip(problem, escape)
            escape_fit = self._evaluate(problem, escape)
            improved = escape_fit < fit
            pop[improved] = escape[improved]
            fit[improved] = escape_fit[improved]

            index = int(np.argmin(fit))
            if fit[index] < best_f:
                best_f = float(fit[index])
                best_x = pop[index].copy()
            history.append(best_f)

        return best_x, best_f, np.asarray(history)
