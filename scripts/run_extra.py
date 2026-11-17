"""多维度评估：维度扩展（10/50）与种群规模（20/100）两组补充实验。

结果写入 docs/结果/扩展/，供报告 3.4 节使用。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ico.analysis import write_analysis  # noqa: E402
from ico.experiment import ExperimentConfig, run_benchmark  # noqa: E402

OUT = ROOT / "docs" / "结果" / "扩展"

CASES = [
    ("dim10", ExperimentConfig(dim=10, runs=10, max_iter=1000)),
    ("dim50", ExperimentConfig(dim=50, runs=10, max_iter=1000)),
    ("pop20", ExperimentConfig(pop_size=20, runs=10, max_iter=1000)),
    ("pop100", ExperimentConfig(pop_size=100, runs=10, max_iter=1000)),
]

for name, cfg in CASES:
    out_dir = OUT / name
    print(f"\n=== {name}: {cfg!r} ===", flush=True)
    result = run_benchmark(cfg, out_dir)
    write_analysis(result["rows"], out_dir)
    print(f"=== {name} done ===", flush=True)
