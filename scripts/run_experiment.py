#!/usr/bin/env python
"""一键复现：运行实验 → 统计分析 → 绘制图表。

用法::

    python scripts/run_experiment.py                 # 完整实验（30 次 × 6 函数 × 7 算法）
    python scripts/run_experiment.py --quick         # 冒烟测试（几十秒，输出到 build/quick）
    python scripts/run_experiment.py --runs 10       # 临时减少重复次数

默认输出：
    docs/结果/raw_runs.csv, histories.npz, meta.json, summary.csv, wilcoxon.csv, 分析汇总.md
    docs/图/收敛曲线_*.png, 箱线图_*.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ico.algorithms import ALGORITHM_KEYS  # noqa: E402
from ico.analysis import write_analysis  # noqa: E402
from ico.experiment import ExperimentConfig, run_benchmark  # noqa: E402
from ico.plots import plot_boxplots, plot_convergence, plot_landscapes  # noqa: E402
from ico.problems import FUNCTION_KEYS  # noqa: E402


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="七种智能优化算法的基准对比实验",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--functions", nargs="+", default=list(FUNCTION_KEYS), help="测试函数 key")
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(ALGORITHM_KEYS),
        help="算法 key",
    )
    parser.add_argument("--runs", type=int, default=30, help="每个组合的独立重复次数")
    parser.add_argument("--max-iter", dest="max_iter", type=int, default=1000, help="最大迭代次数")
    parser.add_argument("--pop-size", dest="pop_size", type=int, default=50, help="种群规模")
    parser.add_argument("--dim", type=int, default=30, help="问题维数")
    parser.add_argument("--seed", type=int, default=20261116, help="基础随机种子")
    parser.add_argument("--out", default="docs/结果", help="结果输出目录（相对项目根目录）")
    parser.add_argument("--figures", default="docs/图", help="图片输出目录（相对项目根目录）")
    parser.add_argument("--no-plots", action="store_true", help="不绘制图表")
    parser.add_argument("--no-analysis", action="store_true", help="不做统计检验")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="冒烟测试：2 个函数、3 次重复、60 次迭代，输出到 build/quick",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.quick:
        args.functions = ["sphere", "rastrigin"]
        args.runs = 3
        args.max_iter = 60
        args.pop_size = 20
        args.out = "build/quick/结果"
        args.figures = "build/quick/图"
        print("[快速模式] 仅做流程验证，结果不作为实验结论")

    config = ExperimentConfig(
        functions=tuple(args.functions),
        algorithms=tuple(args.algorithms),
        runs=args.runs,
        max_iter=args.max_iter,
        pop_size=args.pop_size,
        dim=args.dim,
        base_seed=args.seed,
    )
    out_dir = _resolve(args.out)
    fig_dir = _resolve(args.figures)

    result = run_benchmark(config, out_dir)

    if not args.no_analysis:
        stats = write_analysis(result["rows"], out_dir)
        print("\n[统计] 平均排名（1 = 最好）")
        for algo, rank in sorted(stats["ranks"].items(), key=lambda kv: kv[1]):
            print(f"        {algo:<4} {rank:.2f}")
        friedman = stats["friedman"]
        if friedman.get("p_value") == friedman.get("p_value"):  # 非 NaN
            print(
                f"[统计] Friedman χ² = {friedman['statistic']:.3f}, "
                f"p = {friedman['p_value']:.4g}"
            )

    if not args.no_plots:
        plot_convergence(
            result["histories"],
            list(config.functions),
            list(config.algorithms),
            fig_dir,
            fe_axes=result["fe_axes"],
        )
        plot_boxplots(
            result["rows"], list(config.functions), list(config.algorithms), fig_dir
        )
        plot_landscapes(list(config.functions), fig_dir)
        print(f"[绘图] 图片写入 {fig_dir}")

    print(f"\n[完成] 结果目录：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
