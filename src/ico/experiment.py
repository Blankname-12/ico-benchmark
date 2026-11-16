"""实验运行器：批量执行"函数 × 算法 × 独立重复"并落盘。

产出（默认写入 ``docs/结果``）：

* ``raw_runs.csv``    —— 逐次运行的明细（函数、算法、种子、最优值、耗时、评价次数）
* ``histories.npz``   —— 各（函数, 算法）每次运行的收敛历史 ``hist__*``，
  以及与之一一对应的累计评价次数 ``fe__*``（不同算法每代消耗的评价次数可能不同，
  画图时用评价次数作横轴才能公平比较）
* ``meta.json``       —— 实验配置、运行环境、总耗时，用于报告"实验环境"一节
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .algorithms import ALGORITHMS
from .problems import FUNCTIONS, make_benchmark

__all__ = [
    "ExperimentConfig",
    "run_single",
    "run_benchmark",
    "load_rows",
]

DEFAULT_FUNCTIONS: tuple[str, ...] = tuple(FUNCTIONS)
DEFAULT_ALGORITHMS: tuple[str, ...] = ("GA", "PSO", "DE", "GWO", "SSA", "RIME", "SBOA")
DEFAULT_RUNS: int = 30
DEFAULT_MAX_ITER: int = 1000
DEFAULT_POP_SIZE: int = 50
DEFAULT_DIM: int = 30
DEFAULT_BASE_SEED: int = 20261116

RUN_FIELDS = [
    "function",
    "category",
    "algorithm",
    "run",
    "seed",
    "dim",
    "pop_size",
    "max_iter",
    "best_f",
    "runtime_s",
    "nfes",
]


class ExperimentConfig:
    """一次实验的完整配置（直接写成 JSON，便于报告引用）。"""

    def __init__(
        self,
        functions: tuple[str, ...] = DEFAULT_FUNCTIONS,
        algorithms: tuple[str, ...] = DEFAULT_ALGORITHMS,
        runs: int = DEFAULT_RUNS,
        max_iter: int = DEFAULT_MAX_ITER,
        pop_size: int = DEFAULT_POP_SIZE,
        dim: int = DEFAULT_DIM,
        base_seed: int = DEFAULT_BASE_SEED,
    ) -> None:
        unknown_f = [f for f in functions if f not in FUNCTIONS]
        unknown_a = [a for a in algorithms if a not in ALGORITHMS]
        if unknown_f:
            raise ValueError(f"未知测试函数：{unknown_f}")
        if unknown_a:
            raise ValueError(f"未知算法：{unknown_a}")
        if runs < 2:
            raise ValueError("runs 至少为 2（统计检验需要样本）")
        self.functions = tuple(functions)
        self.algorithms = tuple(algorithms)
        self.runs = int(runs)
        self.max_iter = int(max_iter)
        self.pop_size = int(pop_size)
        self.dim = int(dim)
        self.base_seed = int(base_seed)

    def run_seed(self, run_index: int) -> int:
        """第 ``run_index`` 次重复（从 0 开始）使用的随机种子。

        所有算法在同一轮重复中共享种子，属于配对设计，可降低算法间比较的方差。
        """
        return self.base_seed + run_index

    def to_dict(self) -> dict:
        return {
            "functions": list(self.functions),
            "algorithms": list(self.algorithms),
            "runs": self.runs,
            "max_iter": self.max_iter,
            "pop_size": self.pop_size,
            "dim": self.dim,
            "base_seed": self.base_seed,
            "nfes_per_run": self.pop_size * (self.max_iter + 1),
        }

    def __repr__(self) -> str:
        return (
            f"ExperimentConfig(dim={self.dim}, pop={self.pop_size}, iter={self.max_iter}, "
            f"runs={self.runs}, funcs={len(self.functions)}, algos={len(self.algorithms)})"
        )


def run_single(
    function_key: str,
    algorithm_key: str,
    seed: int,
    *,
    dim: int = DEFAULT_DIM,
    pop_size: int = DEFAULT_POP_SIZE,
    max_iter: int = DEFAULT_MAX_ITER,
):
    """运行一次"函数 + 算法"，返回 ``RunResult``。"""
    problem = make_benchmark(function_key, dim)
    algorithm = ALGORITHMS[algorithm_key](
        pop_size=pop_size, max_iter=max_iter, seed=seed
    )
    return algorithm.run(problem)


def run_benchmark(
    config: ExperimentConfig | None = None,
    out_dir: str | Path = "docs/结果",
    *,
    log=print,
) -> dict:
    """执行完整实验，落盘结果并返回内存中的结果字典。"""
    cfg = config or ExperimentConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    histories: dict[str, np.ndarray] = {}
    fe_axes: dict[str, np.ndarray] = {}
    started = time.perf_counter()

    total = len(cfg.functions) * len(cfg.algorithms) * cfg.runs
    done = 0
    log(f"[实验] {cfg!r}，共 {total} 次独立运行")

    for function_key in cfg.functions:
        problem = make_benchmark(function_key, cfg.dim)
        for algorithm_key in cfg.algorithms:
            run_histories: list[np.ndarray] = []
            fe_axis: np.ndarray | None = None
            for r in range(cfg.runs):
                seed = cfg.run_seed(r)
                result = ALGORITHMS[algorithm_key](
                    pop_size=cfg.pop_size, max_iter=cfg.max_iter, seed=seed
                ).run(problem)
                run_histories.append(result.history)
                fe_axis = result.fe
                rows.append(
                    {
                        "function": function_key,
                        "category": problem.category,
                        "algorithm": algorithm_key,
                        "run": r + 1,
                        "seed": seed,
                        "dim": cfg.dim,
                        "pop_size": cfg.pop_size,
                        "max_iter": cfg.max_iter,
                        "best_f": result.best_f,
                        "runtime_s": result.runtime_s,
                        "nfes": result.nfes,
                    }
                )
                done += 1
            history = np.vstack(run_histories)  # (runs, 代数)，不同算法代数可能不同
            histories[f"{function_key}__{algorithm_key}"] = history
            fe_axes[f"{function_key}__{algorithm_key}"] = np.asarray(fe_axis, dtype=float)
            finals = history[:, -1]
            log(
                f"  [{done:>3}/{total}] {problem.label:<22} {algorithm_key:<4} "
                f"best={finals.min():.3e} mean={finals.mean():.3e} "
                f"std={finals.std(ddof=1):.3e}"
            )

    elapsed = time.perf_counter() - started

    csv_path = out / "raw_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format_value(k, row[k]) for k in RUN_FIELDS})

    np.savez_compressed(
        out / "histories.npz",
        **{f"hist__{k}": v for k, v in histories.items()},
        **{f"fe__{k}": v for k, v in fe_axes.items()},
    )

    meta = {
        "config": cfg.to_dict(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
        },
        "elapsed_seconds": round(elapsed, 3),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"[实验] 完成，用时 {elapsed:.1f}s，结果写入 {out}")

    return {
        "rows": rows,
        "histories": histories,
        "fe_axes": fe_axes,
        "config": cfg,
        "meta": meta,
    }


def _format_value(field: str, value):
    """CSV 单元格格式：浮点保留有效数字，避免默认 repr 的科学计数法过长。"""
    if field == "best_f":
        return f"{float(value):.10g}"
    if field == "runtime_s":
        return f"{float(value):.4f}"
    return value


def load_rows(path: str | Path) -> list[dict]:
    """读入 ``raw_runs.csv``，并把数值列转回 ``float`` / ``int``。"""
    rows: list[dict] = []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as fh:
        for raw in csv.DictReader(fh):
            rows.append(
                {
                    "function": raw["function"],
                    "category": raw["category"],
                    "algorithm": raw["algorithm"],
                    "run": int(raw["run"]),
                    "seed": int(raw["seed"]),
                    "dim": int(raw["dim"]),
                    "pop_size": int(raw["pop_size"]),
                    "max_iter": int(raw["max_iter"]),
                    "best_f": float(raw["best_f"]),
                    "runtime_s": float(raw["runtime_s"]),
                    "nfes": int(raw["nfes"]),
                }
            )
    return rows
