"""参数敏感性实验：固定其余设置，只改变一种算法的关键参数，观察精度变化。

每个变体在 6 个函数上各运行 10 次，结果写入 docs/结果/参数敏感性/。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ico.algorithms import ALGORITHMS  # noqa: E402
from ico.problems import FUNCTION_KEYS, make_benchmark  # noqa: E402

OUT = ROOT / "docs" / "结果" / "参数敏感性"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = 10
BASE_SEED = 20261116

CASES = [
    ("GA", "sigma0=0.02", {"sigma0": 0.02}),
    ("GA", "sigma0=0.05", {}),
    ("GA", "sigma0=0.10", {"sigma0": 0.10}),
    ("PSO", "w=0.9->0.4", {}),
    ("PSO", "w=0.729 固定", {"w_max": 0.729, "w_min": 0.729}),
    ("PSO", "w=0.4->0.9", {"w_max": 0.4, "w_min": 0.9}),
    ("DE", "F=0.5,CR=0.9", {}),
    ("DE", "F=0.8,CR=0.9", {"F": 0.8}),
    ("DE", "F=0.5,CR=0.5", {"CR": 0.5}),
    ("SSA", "ST=0.6", {"safety_threshold": 0.6}),
    ("SSA", "ST=0.8", {}),
    ("RIME", "sr=2", {"sr": 2.0}),
    ("RIME", "sr=5", {}),
    ("RIME", "sr=10", {"sr": 10.0}),
    ("SBOA", "q=0.3", {"q": 0.3}),
    ("SBOA", "q=0.5", {}),
    ("SBOA", "q=0.7", {"q": 0.7}),
]

rows: list[dict] = []
for algo, label, kwargs in CASES:
    for fn in FUNCTION_KEYS:
        problem = make_benchmark(fn, 30)
        for r in range(RUNS):
            algorithm = ALGORITHMS[algo](
                pop_size=50, max_iter=1000, seed=BASE_SEED + r, **kwargs
            )
            result = algorithm.run(problem)
            rows.append(
                {
                    "algorithm": algo,
                    "variant": label,
                    "function": fn,
                    "run": r + 1,
                    "best_f": result.best_f,
                }
            )
    print(f"{algo:5} {label:14} done", flush=True)

path = OUT / "sensitivity_runs.csv"
with path.open("w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=["algorithm", "variant", "function", "run", "best_f"])
    writer.writeheader()
    for row in rows:
        row = dict(row)
        row["best_f"] = f"{row['best_f']:.10g}"
        writer.writerow(row)

# 汇总：每个变体在每个函数上的均值，以及族内平均排名
summary: dict[tuple[str, str], dict[str, float]] = {}
for row in rows:
    key = (row["algorithm"], row["variant"])
    summary.setdefault(key, {}).setdefault(row["function"], []).append(row["best_f"])

lines = ["algorithm,variant,function,mean"]
ranks: dict[tuple[str, str], list[float]] = {}
for (algo, variant), per_func in summary.items():
    means = {fn: float(np.mean(v)) for fn, v in per_func.items()}
    for fn, value in means.items():
        lines.append(f"{algo},{variant},{fn},{value:.6e}")
    # 族内排名：同一函数下各变体按均值排序
    ranks[(algo, variant)] = []

families: dict[str, list[str]] = {}
for algo, variant, _ in CASES:
    families.setdefault(algo, []).append(variant)

ranked_rows = []
for algo, variants in families.items():
    total = {v: 0.0 for v in variants}
    for fn in FUNCTION_KEYS:
        means = sorted(
            ((v, float(np.mean(summary[(algo, v)][fn]))) for v in variants),
            key=lambda kv: kv[1],
        )
        for position, (variant, _value) in enumerate(means, start=1):
            total[variant] += position
    for variant in variants:
        ranked_rows.append((algo, variant, total[variant] / len(FUNCTION_KEYS)))

(OUT / "sensitivity_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
rank_lines = ["algorithm,variant,mean_rank"]
for algo, variant, rank in ranked_rows:
    rank_lines.append(f"{algo},{variant},{rank:.3f}")
(OUT / "sensitivity_rank.csv").write_text("\n".join(rank_lines) + "\n", encoding="utf-8")

print("\n族内平均排名（1 = 最好）")
for algo, variant, rank in ranked_rows:
    print(f"  {algo:5} {variant:14} {rank:.2f}")
