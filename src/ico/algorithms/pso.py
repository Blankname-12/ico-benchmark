"""粒子群优化（Particle Swarm Optimization, PSO）。

采用全局最优拓扑（gbest）与线性递减惯性权重：
``w = w_max - (w_max - w_min) * t / T``，
这是工程上最常见的 PSO 配置，也是"经典 PSO"的基线设置。
"""

from __future__ import annotations

import numpy as np

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["ParticleSwarm"]


class ParticleSwarm(Algorithm):
    name = "PSO"

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
        *,
        w_max: float = 0.9,
        w_min: float = 0.4,
        c1: float = 2.0,
        c2: float = 2.0,
        v_max_factor: float = 0.2,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.v_max_factor = float(v_max_factor)

    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)

        pbest = pop.copy()
        pbest_f = fit.copy()
        gbest_idx = int(np.argmin(pbest_f))
        gbest = pbest[gbest_idx].copy()
        gbest_f = float(pbest_f[gbest_idx])

        v_max = self.v_max_factor * problem.span
        velocity = self.rng.uniform(-1.0, 1.0, size=pop.shape) * v_max

        history = [gbest_f]

        for t in range(1, self.max_iter + 1):
            w = self.w_max - (self.w_max - self.w_min) * t / self.max_iter
            r1 = self.rng.random(pop.shape)
            r2 = self.rng.random(pop.shape)

            velocity = (
                w * velocity
                + self.c1 * r1 * (pbest - pop)
                + self.c2 * r2 * (gbest - pop)
            )
            velocity = np.clip(velocity, -v_max, v_max)
            pop = self._clip(problem, pop + velocity)
            fit = self._evaluate(problem, pop)

            improved = fit < pbest_f
            pbest[improved] = pop[improved]
            pbest_f[improved] = fit[improved]

            idx = int(np.argmin(pbest_f))
            if pbest_f[idx] < gbest_f:
                gbest_f = float(pbest_f[idx])
                gbest = pbest[idx].copy()

            history.append(gbest_f)

        return gbest, gbest_f, np.asarray(history)
