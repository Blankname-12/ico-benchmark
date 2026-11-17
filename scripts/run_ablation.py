"""消融实验：GA 的 (μ+λ) 与 (μ,λ) 对照、SBOA 去掉逃生阶段前后对照。

结果写入 docs/结果/消融/。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ico.algorithms import ALGORITHMS  # noqa: E402
from ico.algorithms.ga import GeneticAlgorithm  # noqa: E402
from ico.algorithms.sboa import SecretaryBird  # noqa: E402
from ico.problems import FUNCTION_KEYS, make_benchmark  # noqa: E402

OUT = ROOT / "docs" / "结果" / "消融"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = 10
BASE_SEED = 20261116

CASES = [
    ("GA", "GA-默认", {"plus_selection": True}),
    ("GA", "GA-无精英融合", {"plus_selection": False}),
    ("SBOA", "SBOA-默认", {"use_exploitation": True}),
    ("SBOA", "SBOA-去逃生", {"use_exploitation": False}),
]

rows = []
for algo, label, kwargs in CASES:
    for fn in FUNCTION_KEYS:
        problem = make_benchmark(fn, 30)
        for r in range(RUNS):
            result = ALGORITHMS[algo](
                pop_size=50, max_iter=1000, seed=BASE_SEED + r, **kwargs
            ).run(problem)
            rows.append(
                {"algorithm": algo, "variant": label, "function": fn, "run": r + 1, "best_f": result.best_f}
            )
    print(f"{algo} {label} done", flush=True)

with (OUT / "ablation_runs.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=["algorithm", "variant", "function", "run", "best_f"])
    writer.writeheader()
    for row in rows:
        row = dict(row)
        row["best_f"] = f"{row['best_f']:.10g}"
        writer.writerow(row)

summary = {}
for row in rows:
    summary.setdefault((row["algorithm"], row["variant"]), {}).setdefault(row["function"], []).append(row["best_f"])

lines = ["algorithm,variant,function,mean"]
ranked: dict[tuple[str, str], float] = {}
families = {"GA": ["GA-默认", "GA-无精英融合"], "SBOA": ["SBOA-默认", "SBOA-去逃生"]}
for algo, variants in families.items():
    totals = {v: 0.0 for v in variants}
    for fn in FUNCTION_KEYS:
        means = sorted(((v, float(np.mean(summary[(algo, v)][fn]))) for v in variants), key=lambda kv: kv[1])
        for position, (variant, value) in enumerate(means, start=1):
            totals[variant] += position
            lines.append(f"{algo},{variant},{fn},{value:.6e}")
    for variant in variants:
        ranked[(algo, variant)] = totals[variant] / len(FUNCTION_KEYS)

(OUT / "ablation_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
(ROOT.parent / "report" / "_ablation.json").write_text(
    json.dumps({f"{k[0]}|{k[1]}": v for k, v in ranked.items()}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print("\n消融平均排名（1 = 更好）")
for (algo, variant), rank in ranked.items():
    print(f"  {algo:5} {variant:16} {rank:.2f}")
