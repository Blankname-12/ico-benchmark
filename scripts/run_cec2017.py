"""在 CEC2017 官方测试集上复跑七种算法（需要 opfunu-core）。

默认取 6 个代表函数、10 维、15 次独立运行；结果写入 docs/结果/CEC2017/。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ico.algorithms import ALGORITHM_KEYS, ALGORITHMS  # noqa: E402
from ico.cec import CEC2017_SUBSET, make_cec_problem  # noqa: E402

import argparse

_parser = argparse.ArgumentParser()
_parser.add_argument("--dim", type=int, default=10)
_parser.add_argument("--runs", type=int, default=15)
_parser.add_argument("--out", default="docs/结果/CEC2017")
_args = _parser.parse_args()

DIM = _args.dim
RUNS = _args.runs
OUT = ROOT / _args.out
OUT.mkdir(parents=True, exist_ok=True)
BASE_SEED = 20261116

rows = []
for key in CEC2017_SUBSET:
    problem = make_cec_problem(key, DIM)
    for algo in ALGORITHM_KEYS:
        for r in range(RUNS):
            result = ALGORITHMS[algo](
                pop_size=50, max_iter=1000, seed=BASE_SEED + r
            ).run(problem)
            rows.append(
                {
                    "function": key,
                    "label": problem.label,
                    "category": problem.category,
                    "algorithm": algo,
                    "run": r + 1,
                    "best_f": result.best_f,
                    "gap": result.best_f - problem.optimum_value,
                }
            )
    print(f"{key} done", flush=True)

with (OUT / "cec2017_runs.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(
        fh, fieldnames=["function", "label", "category", "algorithm", "run", "best_f", "gap"]
    )
    writer.writeheader()
    for row in rows:
        row = dict(row)
        row["best_f"] = f"{row['best_f']:.10g}"
        row["gap"] = f"{row['gap']:.10g}"
        writer.writerow(row)

# 汇总：均值偏差与族内排名
summary = {}
for row in rows:
    summary.setdefault((row["function"], row["algorithm"]), []).append(row["gap"])

lines = ["function,algorithm,mean_gap,std_gap"]
rank_total = {a: 0.0 for a in ALGORITHM_KEYS}
functions = list(CEC2017_SUBSET)
for fn in functions:
    means = sorted(
        ((a, float(np.mean(summary[(fn, a)]))) for a in ALGORITHM_KEYS),
        key=lambda kv: kv[1],
    )
    for position, (algo, mean_gap) in enumerate(means, start=1):
        rank_total[algo] += position
    for algo in ALGORITHM_KEYS:
        values = np.asarray(summary[(fn, algo)])
        lines.append(f"{fn},{algo},{values.mean():.6e},{values.std(ddof=1):.6e}")

(OUT / "cec2017_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

print("\nCEC2017 平均排名（1 = 最好）")
for algo, total in sorted(rank_total.items(), key=lambda kv: kv[1]):
    print(f"  {algo:5} {total / len(functions):.2f}")
