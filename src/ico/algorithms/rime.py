"""霜冰优化算法（RIME）。

Su H, Zhao D, Heidari A A, et al. RIME: A physics-based optimization[J].
Neurocomputing, 2023, 532: 183-214.

算法模拟软霜与硬霜两种结冰过程，2023 年提出，属于"前沿"一类：

* **软霜搜索（soft-rime）**：以当前最优解为凝结中心，加一个随迭代变化、与搜索范围同尺度的
  随机偏移。触发概率 ``ee = sqrt((t+1)/T)`` 随迭代升高，前期探索、后期收缩。
* **硬霜穿刺（hard-rime）**：适应度越好的个体，越可能直接复制最优解在当前维上的取值，
  起到局部精化的作用，触发概率为该个体归一化后的适应度。
* 两个阶段都采用贪心选择：新解更优才替换。

实现按论文伪代码（与公开的 MATLAB 参考实现一致），参数 ``sr`` 控制软霜系数。
"""

from __future__ import annotations

import numpy as np

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["Rime"]


class Rime(Algorithm):
    name = "RIME"

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
        *,
        sr: float = 5.0,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.sr = float(sr)

    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        n, dim = self.pop_size, problem.dim
        lb, ub = problem.lb, problem.ub

        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)
        index = int(np.argmin(fit))
        best_x, best_f = pop[index].copy(), float(fit[index])
        history = [best_f]

        for t in range(1, self.max_iter + 1):
            # 软霜系数：随迭代周期性摆动，并在后段逐步衰减到 0
            rime_factor = (
                (self.rng.random() - 0.5)
                * 2.0
                * np.cos(np.pi * t / (self.max_iter / 10.0))
                * (1.0 - round(t * self.sr / self.max_iter) / self.sr)
            )
            ee = np.sqrt((t + 1.0) / self.max_iter)

            norm = np.linalg.norm(fit)
            fit_norm = fit / norm if norm > 0 else np.zeros_like(fit)

            # 软霜：从最优解出发，叠加与搜索范围同尺度的随机偏移
            soft = self.rng.random((n, dim)) < ee
            offset = best_x + rime_factor * (lb + self.rng.random((n, dim)) * (ub - lb))
            new_pop = np.where(soft, offset, pop)

            # 硬霜：适应度好的个体按概率直接吸取最优解的分量
            hard = self.rng.random((n, dim)) < fit_norm[:, None]
            new_pop = np.where(hard, best_x, new_pop)
            new_pop = self._clip(problem, new_pop)

            new_fit = self._evaluate(problem, new_pop)
            improved = new_fit < fit
            pop[improved] = new_pop[improved]
            fit[improved] = new_fit[improved]

            index = int(np.argmin(fit))
            if fit[index] < best_f:
                best_f = float(fit[index])
                best_x = pop[index].copy()
            history.append(best_f)

        return best_x, best_f, np.asarray(history)
