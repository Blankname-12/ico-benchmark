"""算法注册表：实验运行器按名称实例化算法。"""

from __future__ import annotations

from .base import Algorithm, RunResult
from .de import DifferentialEvolution
from .ga import GeneticAlgorithm
from .gwo import GreyWolf
from .pso import ParticleSwarm
from .rime import Rime
from .sboa import SecretaryBird
from .ssa import SparrowSearch

__all__ = [
    "Algorithm",
    "RunResult",
    "ALGORITHMS",
    "ALGORITHM_KEYS",
    "GeneticAlgorithm",
    "ParticleSwarm",
    "DifferentialEvolution",
    "GreyWolf",
    "SparrowSearch",
    "Rime",
    "SecretaryBird",
]

ALGORITHMS: dict[str, type[Algorithm]] = {
    "GA": GeneticAlgorithm,
    "PSO": ParticleSwarm,
    "DE": DifferentialEvolution,
    "GWO": GreyWolf,
    "SSA": SparrowSearch,
    "RIME": Rime,
    "SBOA": SecretaryBird,
}

ALGORITHM_KEYS: tuple[str, ...] = tuple(ALGORITHMS)
