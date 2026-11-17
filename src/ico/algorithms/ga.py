"""遗传算法（Genetic Algorithm, GA）。

实数编码实现，采用连续优化中常用的经典配置：

* 二元锦标赛选择（tournament size = 3）
* BLX-α 交叉（α = 0.5，子代在父代张成的区间两侧各扩展 α 倍）
* 高斯变异（每个基因以 1/dim 的概率扰动，步长随代数线性衰减至 0）
* (μ + λ) 精英保留：父代与子代合并后取适应度最好的 pop_size 个

步长衰减是实数编码 GA 能在有限评价次数内收敛到高精度的关键：
若变异步长恒为搜索空间的一小部分，种群会在最优点附近"抖动"而无法进一步精化。
"""

from __future__ import annotations

import numpy as np

from ..problems import Benchmark
from .base import Algorithm

__all__ = ["GeneticAlgorithm"]


class GeneticAlgorithm(Algorithm):
    name = "GA"

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 500,
        seed: int = 0,
        *,
        pc: float = 0.9,
        pm: float | None = None,
        alpha: float = 0.5,
        sigma0: float = 0.05,
        tournament_size: int = 3,
        plus_selection: bool = True,
    ) -> None:
        super().__init__(pop_size=pop_size, max_iter=max_iter, seed=seed)
        self.pc = float(pc)
        self.pm = pm  # None 表示使用 1/dim
        self.alpha = float(alpha)
        self.sigma0 = float(sigma0)
        self.tournament_size = int(tournament_size)
        self.plus_selection = bool(plus_selection)

    # ---- 算子 -----------------------------------------------------------
    def _tournament(self, pop: np.ndarray, fit: np.ndarray, n: int) -> np.ndarray:
        """锦标赛选择：每次抽取 k 个个体，取其中最优者的下标。"""
        idx = self.rng.integers(0, pop.shape[0], size=(n, self.tournament_size))
        winners = np.argmin(fit[idx], axis=1)
        return idx[np.arange(n), winners]

    def _blx_alpha(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """BLX-α 交叉：子代各维在 [min-α·d, max+α·d] 内均匀采样。"""
        lower = np.minimum(p1, p2)
        upper = np.maximum(p1, p2)
        width = upper - lower
        c1 = self.rng.uniform(lower - self.alpha * width, upper + self.alpha * width)
        c2 = self.rng.uniform(lower - self.alpha * width, upper + self.alpha * width)

        do_cross = self.rng.random((p1.shape[0], 1)) < self.pc
        c1 = np.where(do_cross, c1, p1)
        c2 = np.where(do_cross, c2, p2)
        return c1, c2

    def _gaussian_mutation(
        self, pop: np.ndarray, problem: Benchmark, pm: float, generation: int
    ) -> np.ndarray:
        """线性衰减的高斯变异，最后一代步长为 0，只保留交叉带来的精化。"""
        sigma = self.sigma0 * problem.span * max(0.0, 1.0 - generation / self.max_iter)
        if sigma == 0.0:
            return self._clip(problem, pop)
        mask = self.rng.random(pop.shape) < pm
        noise = self.rng.standard_normal(pop.shape) * sigma
        return self._clip(problem, pop + noise * mask)

    # ---- 主循环 ---------------------------------------------------------
    def _optimize(self, problem: Benchmark) -> tuple[np.ndarray, float, np.ndarray]:
        dim = problem.dim
        pm = self.pm if self.pm is not None else 1.0 / dim

        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)
        order = np.argsort(fit)
        best_x = pop[order[0]].copy()
        best_f = float(fit[order[0]])
        history = [best_f]

        n_children = self.pop_size
        n_pairs = (n_children + 1) // 2

        for generation in range(1, self.max_iter + 1):
            # 1) 选择 + 交叉
            i1 = self._tournament(pop, fit, n_pairs)
            i2 = self._tournament(pop, fit, n_pairs)
            c1, c2 = self._blx_alpha(pop[i1], pop[i2])
            children = np.vstack([c1, c2])[:n_children]

            # 2) 变异
            children = self._gaussian_mutation(children, problem, pm, generation)
            child_fit = self._evaluate(problem, children)

            # 3) (μ + λ) 精英保留：父代适应度已知，无需重复评价
            if self.plus_selection:
                merged = np.vstack([pop, children])
                merged_fit = np.concatenate([fit, child_fit])
                keep = np.argsort(merged_fit)[: self.pop_size]
                pop, fit = merged[keep], merged_fit[keep]
            else:
                elite_idx = np.argsort(fit)[:2]
                pop = np.vstack([pop[elite_idx], children])
                fit = np.concatenate([fit[elite_idx], child_fit])

            if fit[0] < best_f:
                best_f = float(fit[0])
                best_x = pop[0].copy()
            history.append(best_f)

        return best_x, best_f, np.asarray(history)
