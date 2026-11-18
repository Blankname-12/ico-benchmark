"""在 CEC2022 官方测试集上复跑七种算法（需要 opfunu-core）。

取 6 个代表函数（F1、F3、F5、F7、F9、F11），10 维、10 次独立运行。
CEC2022 的全局最优值由函数对象的 f_global 给出（各函数为 300 或 200 等）。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ico.algorithms import ALGORITHM_KEYS, ALGORITHMS  # noqa: E402

CASES = {
    "cec2022_f1": ("F12022", "CEC2022 F1（单峰）"),
    "cec2022_f3": ("F32022", "CEC2022 F3（单峰）"),
    "cec2022_f5": ("F52022", "CEC2022 F5（多峰）"),
    "cec2022_f7": ("F72022", "CEC2022 F7（多峰）"),
    "cec2022_f9": ("F92022", "CEC2022 F9（混合）"),
    "cec2022_f11": ("F112022", "CEC2022 F11（组合）"),
}

import argparse

_parser = argparse.ArgumentParser()
_parser.add_argument("--dim", type=int, default=10)
_parser.add_argument("--runs", type=int, default=10)
_parser.add_argument("--out", default="docs/结果/CEC2022")
_args = _parser.parse_args()

DIM = _args.dim
RUNS = _args.runs
OUT = ROOT / _args.out
OUT.mkdir(parents=True, exist_ok=True)
BASE_SEED = 20261116


class Wrapped:
    def __init__(self, key, class_name, label, dim=10):
        from opfunu.cec_based import cec2022

        self.key = key
        self.label = label
        self.category = ""
        self.dim = dim
        self._fn = getattr(cec2022, class_name)(ndim=dim)
        self.optimum_value = float(getattr(self._fn, "f_global", 300.0))
        self.lb = float(np.min(self._fn.lb))
        self.ub = float(np.max(self._fn.ub))

    @property
    def span(self):
        return self.ub - self.lb

    def evaluate(self, X):
        arr = np.asarray(X, dtype=float)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)
        values = np.array([float(self._fn.evaluate(x)) for x in arr])
        return float(values[0]) if single else values


rows = []
for key, (class_name, label) in CASES.items():
    problem = Wrapped(key, class_name, label, DIM)
    for algo in ALGORITHM_KEYS:
        for r in range(RUNS):
            result = ALGORITHMS[algo](
                pop_size=50, max_iter=1000, seed=BASE_SEED + r
            ).run(problem)
            rows.append(
                {
                    "function": key,
                    "label": label,
                    "algorithm": algo,
                    "run": r + 1,
                    "best_f": result.best_f,
                    "gap": result.best_f - problem.optimum_value,
                }
            )
    print(f"{key} done", flush=True)

with (OUT / "cec2022_runs.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(
        fh, fieldnames=["function", "label", "algorithm", "run", "best_f", "gap"]
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "function": row["function"],
                "label": row["label"],
                "algorithm": row["algorithm"],
                "run": row["run"],
                "best_f": f"{row['best_f']:.10g}",
                "gap": f"{row['gap']:.10g}",
            }
        )

summary = {}
for row in rows:
    summary.setdefault((row["function"], row["algorithm"]), []).append(row["gap"])

lines = ["function,algorithm,mean_gap,std_gap"]
rank_total = {a: 0.0 for a in ALGORITHM_KEYS}
for fn in CASES:
    means = sorted(
        ((a, float(np.mean(summary[(fn, a)]))) for a in ALGORITHM_KEYS),
        key=lambda kv: kv[1],
    )
    for position, (algo, _value) in enumerate(means, start=1):
        rank_total[algo] += position
    for algo in ALGORITHM_KEYS:
        values = np.asarray(summary[(fn, algo)])
        lines.append(f"{fn},{algo},{values.mean():.6e},{values.std(ddof=1):.6e}")
(OUT / "cec2022_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\nCEC2022 平均排名（1 = 最好）")
for algo, total in sorted(rank_total.items(), key=lambda kv: kv[1]):
    print(f"  {algo:5} {total / len(CASES):.2f}")
