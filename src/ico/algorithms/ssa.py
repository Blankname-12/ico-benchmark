"""麻雀搜索算法（Sparrow Search Algorithm, SSA）。

Xue J, Shen B. A novel swarm intelligence optimization approach: sparrow search
algorithm[J]. Systems Science & Control Engineering, 2020, 8(1): 22-34.

种群按比例分为三类角色：
* **发现者（producer）**：约 20%，负责大范围搜索；
* **加入者（scrounger）**：其余个体，跟随发现者；
* **警戒者（scout）**：随机选取约 20%，遇到危险时逃离。

当预警值 ``R2 < ST`` 时发现者按指数规律收缩，否则随机游走；
加入者中排名靠后的一半向当前最差位置附近"逃离"，其余向最优个体靠拢；
警戒者中适应度较差的向最优个体跳跃，较好的则留在原地附近。
"""

from __future__ import annotations

import numpy as np

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["SparrowSearch"]


class SparrowSearch(Algorithm):
    name = "SSA"

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
        *,
        producer_ratio: float = 0.2,
        scout_ratio: float = 0.2,
        safety_threshold: float = 0.8,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.producer_ratio = float(producer_ratio)
        self.scout_ratio = float(scout_ratio)
        self.safety_threshold = float(safety_threshold)

    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        n, dim = self.pop_size, problem.dim
        n_producer = max(1, int(round(n * self.producer_ratio)))
        n_scout = max(1, int(round(n * self.scout_ratio)))

        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)

        order = np.argsort(fit)
        pop, fit = pop[order], fit[order]
        best_x, best_f = pop[0].copy(), float(fit[0])
        history = [best_f]

        for t in range(1, self.max_iter + 1):
            # ---- 1. 发现者：比例决定"收缩"还是"随机游走" ----
            r2 = self.rng.random()
            producers = pop[:n_producer]
            if r2 < self.safety_threshold:
                alpha = self.rng.uniform(0.05, 1.0)  # α ∈ (0, 1]，控制指数收缩速度
                scale = np.exp(-np.arange(1, n_producer + 1) / (alpha * self.max_iter))
                pop[:n_producer] = producers * scale[:, None]
            else:
                pop[:n_producer] = producers + self.rng.standard_normal((n_producer, dim))

            # ---- 2. 加入者：向最优个体靠拢，或向最差个体附近逃离 ----
            worst_x, worst_f = pop[-1].copy(), float(fit[-1])
            rest_idx = np.arange(n_producer, n)
            if rest_idx.size:
                leave = rest_idx > n / 2
                if leave.any():
                    rows = rest_idx[leave]
                    noise = self.rng.standard_normal((rows.size, dim))
                    pop[rows] = noise * np.exp(
                        (worst_x - pop[rows]) / np.square(rows[:, None] + 1.0)
                    )
                follow = rest_idx[~leave]
                if follow.size:
                    a = self.rng.choice([-1.0, 1.0], size=(1, dim))
                    a_plus = a.T / dim  # (d, 1)，等价于 A^T (A A^T)^{-1}
                    pop[follow] = best_x + np.abs(pop[follow] - best_x) * a_plus.T

            # ---- 3. 警戒者：随机个体感知到危险后的逃逸行为 ----
            scouts = self.rng.choice(n, size=n_scout, replace=False)
            for i in scouts:
                if fit[i] > best_f:
                    pop[i] = best_x + self.rng.standard_normal(dim) * np.abs(pop[i] - best_x)
                else:
                    k = self.rng.uniform(-1.0, 1.0)
                    denom = (fit[i] - worst_f) + 1e-10
                    pop[i] = pop[i] + k * np.abs(pop[i] - worst_x) / denom

            pop = self._clip(problem, pop)
            fit = self._evaluate(problem, pop)

            order = np.argsort(fit)
            pop, fit = pop[order], fit[order]
            if fit[0] < best_f:
                best_f = float(fit[0])
                best_x = pop[0].copy()
            history.append(best_f)

        return best_x, best_f, np.asarray(history)
