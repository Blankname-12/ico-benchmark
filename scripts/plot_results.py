#!/usr/bin/env python
"""仅根据已保存的结果重绘图表，不重新运行实验。

用法::

    python scripts/plot_results.py                    # 读 docs/结果，写 docs/图
    python scripts/plot_results.py --out build/quick/结果 --figures build/quick/图
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ico.experiment import load_rows  # noqa: E402
from ico.plots import plot_boxplots, plot_convergence  # noqa: E402
from ico.problems import FUNCTION_KEYS  # noqa: E402


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="根据已保存结果重绘图表")
    parser.add_argument("--out", default="docs/结果", help="结果目录")
    parser.add_argument("--figures", default="docs/图", help="图片输出目录")
    args = parser.parse_args(argv)

    out_dir = _resolve(args.out)
    fig_dir = _resolve(args.figures)

    rows = load_rows(out_dir / "raw_runs.csv")
    histories: dict[str, np.ndarray] = {}
    fe_axes: dict[str, np.ndarray] = {}
    with np.load(out_dir / "histories.npz") as data:
        for key in data.files:
            if key.startswith("hist__"):
                histories[key[len("hist__") :]] = data[key]
            elif key.startswith("fe__"):
                fe_axes[key[len("fe__") :]] = data[key]

    functions = [fn for fn in FUNCTION_KEYS if any(r["function"] == fn for r in rows)]
    algorithms: list[str] = []
    for row in rows:
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])

    plot_convergence(histories, functions, algorithms, fig_dir, fe_axes=fe_axes)
    plot_boxplots(rows, functions, algorithms, fig_dir)
    print(f"[绘图] 已生成 {len(functions)} 组图，输出目录 {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
