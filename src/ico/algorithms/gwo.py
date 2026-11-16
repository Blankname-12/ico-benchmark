"""灰狼优化（Grey Wolf Optimizer, GWO）。

Mirjalili S, Mirjalili S M, Lewis A. Grey wolf optimizer[J]. Advances in Engineering
Software, 2014, 69: 46-61.

把种群按适应度分为 α、β、δ 三只头狼和普通狼。普通狼向三只头狼共同围猎，
位置更新为

    D_α = |C_1 · X_α − X|,  X_1 = X_α − A_1 · D_α
    X(t+1) = (X_1 + X_2 + X_3) / 3

其中 A = 2a·r_1 − a，C = 2·r_2，a 从 2 线性降到 0，控制"包围"到"攻击"的过渡。
"""

from __future__ import annotations

import numpy as np

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["GreyWolf"]


class GreyWolf(Algorithm):
    name = "GWO"

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)

    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)

        order = np.argsort(fit)
        alpha_x, alpha_f = pop[order[0]].copy(), float(fit[order[0]])
        beta_x, beta_f = pop[order[1]].copy(), float(fit[order[1]])
        delta_x, delta_f = pop[order[2]].copy(), float(fit[order[2]])
        history = [alpha_f]

        for t in range(1, self.max_iter + 1):
            a = 2.0 * (1.0 - t / self.max_iter)  # 2 -> 0
            candidates = []
            for leader in (alpha_x, beta_x, delta_x):
                A = 2.0 * a * self.rng.random(pop.shape) - a
                C = 2.0 * self.rng.random(pop.shape)
                D = np.abs(C * leader - pop)
                candidates.append(leader - A * D)
            new_pop = (candidates[0] + candidates[1] + candidates[2]) / 3.0
            pop = self._clip(problem, new_pop)
            fit = self._evaluate(problem, pop)

            order = np.argsort(fit)
            if fit[order[0]] < alpha_f:
                delta_x, delta_f = beta_x, beta_f
                beta_x, beta_f = alpha_x, alpha_f
                alpha_x, alpha_f = pop[order[0]].copy(), float(fit[order[0]])
            elif fit[order[0]] < beta_f:
                delta_x, delta_f = beta_x, beta_f
                beta_x, beta_f = pop[order[0]].copy(), float(fit[order[0]])
            elif fit[order[0]] < delta_f:
                delta_x, delta_f = pop[order[0]].copy(), float(fit[order[0]])

            history.append(alpha_f)

        return alpha_x, alpha_f, np.asarray(history)
