#!/usr/bin/env python
"""只绘制 6 个基准函数的二维示意图，不运行实验。

用法::

    python scripts/plot_functions.py                    # 输出到 docs/图
    python scripts/plot_functions.py --functions sphere rastrigin
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ico.plots import plot_landscapes  # noqa: E402
from ico.problems import FUNCTION_KEYS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="绘制基准函数的二维示意图")
    parser.add_argument("--functions", nargs="+", default=list(FUNCTION_KEYS))
    parser.add_argument("--figures", default="docs/图", help="图片输出目录")
    parser.add_argument("--grid", type=int, default=220, help="网格分辨率")
    args = parser.parse_args(argv)

    fig_dir = Path(args.figures)
    if not fig_dir.is_absolute():
        fig_dir = ROOT / fig_dir

    paths = plot_landscapes(list(args.functions), fig_dir, grid=args.grid)
    print(f"[绘图] 生成 {len(paths)} 张函数示意图，输出目录 {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
