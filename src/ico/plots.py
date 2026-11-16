"""绘图：收敛曲线（中位数 + 四分位区间）、最终精度箱线图、基准函数二维示意图。

所有图保存为 PNG（200 dpi），文件名与测试函数一一对应（如 ``收敛曲线_F1_Sphere.png``），
便于报告直接引用。纵轴为对数坐标；某次运行恰好取到 0（如 Rastrigin 的全局最优）时用该面板的
显示下限代替，下限取面板内最小正值的一个数量级以下，避免 log(0)。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面环境下也能出图

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib import font_manager, ticker

from .problems import FUNCTIONS, make_benchmark

__all__ = [
    "setup_style",
    "plot_convergence",
    "plot_boxplots",
    "plot_landscapes",
    "COLORS",
]

COLORS = {
    "GA": "#4C72B0",
    "PSO": "#DD8452",
    "DE": "#55A868",
    "GWO": "#C44E52",
    "SSA": "#8172B3",
    "RIME": "#937860",
    "SBOA": "#DA8BC3",
}

_FALLBACK = "#8C8C8C"
_TINY = 1e-300  # 对数坐标的硬下限

_CJK_FONTS = (
    "SimSun",             # 宋体
    "STSong",
    "NSimSun",
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
)


def setup_style() -> str:
    """配置字体与统一风格。

    字体按"西文 Times New Roman + 中文宋体"组合：matplotlib 3.6 起支持字体回退列表，
    ``font.family`` 里的第一个字体缺某个字形时会自动用下一个，所以拉丁字母、数字、
    单位走新罗马，汉字回落到宋体。
    """
    available = {f.name for f in font_manager.fontManager.ttflist}
    latin = next((n for n in ("Times New Roman", "STIXGeneral", "DejaVu Serif") if n in available), "DejaVu Sans")
    cjk = next((n for n in _CJK_FONTS if n in available), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": [latin, cjk],
            "mathtext.fontset": "stix",  # 数学符号也用 Times 风格
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return f"{latin} + {cjk}"


def _color(algorithm: str) -> str:
    return COLORS.get(algorithm, _FALLBACK)


def _log_axis(ax) -> None:
    """统一对数坐标样式：只显示 10^k 主刻度，隐藏次刻度标签。"""
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def _label(function_key: str) -> str:
    return FUNCTIONS[function_key].LABEL if function_key in FUNCTIONS else function_key


def _slug(function_key: str) -> str:
    """文件名用中文函数名，和图标题一致。"""
    if function_key in FUNCTIONS:
        return getattr(FUNCTIONS[function_key], "NAME", function_key)
    return function_key


def _floor_for(arrays) -> float:
    """面板显示下限：最小正值的十分之一，保证 0 也能在对数轴上落位。"""
    values = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    positive = values[values > 0]
    if positive.size == 0:
        return 1e-16
    return max(float(positive.min()) * 0.1, _TINY)


def _convergence_band(history: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """跨重复取中位数与四分位区间。

    多峰函数上不同运行的收敛轨迹可能相差数个数量级，用均值 ± 标准差会把阴影带
    拉得很宽；中位数 + 25%~75% 分位区间更能反映典型运行的位置和波动范围。
    """
    median = np.median(history, axis=0)
    if history.shape[0] > 1:
        q25 = np.percentile(history, 25, axis=0)
        q75 = np.percentile(history, 75, axis=0)
    else:
        q25 = q75 = median.copy()
    return median, q25, q75


def _x_axis(
    function_key: str, algorithm: str, size: int, fe_axes: dict[str, np.ndarray] | None
) -> np.ndarray:
    """横轴：优先用累计评价次数（千次），没有 fe 数据时退回迭代次数。"""
    key = f"{function_key}__{algorithm}"
    if fe_axes and key in fe_axes and np.asarray(fe_axes[key]).size == size:
        return np.asarray(fe_axes[key], dtype=float) / 1000.0
    return np.arange(size, dtype=float)


def plot_convergence(
    histories: dict[str, np.ndarray],
    functions: list[str],
    algorithms: list[str],
    out_dir: str | Path,
    *,
    fe_axes: dict[str, np.ndarray] | None = None,
    suffix: str = "",
) -> list[Path]:
    """每个函数一张收敛曲线图，另加一张组合图。

    ``fe_axes`` 给出每个组合的累计评价次数；不同算法每代消耗的评价次数可能不同
    （SBOA 每代评估两次），用评价次数作横轴才是同一把尺子。
    """
    setup_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    xlabel = "评价次数（×10³）" if fe_axes else "迭代次数"

    def _draw(ax, fn: str, linewidth: float, fontsize: int) -> None:
        bands = {
            algo: _convergence_band(histories[f"{fn}__{algo}"])
            for algo in algorithms
            if f"{fn}__{algo}" in histories
        }
        if not bands:
            return
        floor = _floor_for([band[0] for band in bands.values()])
        for algo, (median, q25, q75) in bands.items():
            x = _x_axis(fn, algo, median.size, fe_axes)
            ax.plot(
                x,
                np.maximum(median, floor),
                color=_color(algo),
                label=algo,
                linewidth=linewidth,
            )
            ax.fill_between(
                x,
                np.maximum(q25, floor),
                np.maximum(q75, floor),
                color=_color(algo),
                alpha=0.12,
                linewidth=0,
            )
        _log_axis(ax)
        ax.set_ylim(bottom=floor * 0.5)
        ax.set_title(_label(fn), fontsize=fontsize)
        ax.set_xlabel(xlabel, fontsize=fontsize - 1)
        ax.set_ylabel("历史最优值（对数刻度）", fontsize=fontsize - 1)

    for fn in functions:
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        n_runs = next(
            (
                histories[f"{fn}__{algo}"].shape[0]
                for algo in algorithms
                if f"{fn}__{algo}" in histories
            ),
            0,
        )
        _draw(ax, fn, linewidth=1.8, fontsize=11)
        ax.set_title(f"{_label(fn)}收敛曲线（{n_runs} 次运行的中位数）")
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        path = out / f"收敛曲线_{_slug(fn)}{suffix}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    # 组合图：每行 3 个函数
    ncols = min(3, len(functions))
    nrows = int(np.ceil(len(functions) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 3.3 * nrows), squeeze=False
    )
    for ax, fn in zip(axes.ravel(), functions):
        _draw(ax, fn, linewidth=1.3, fontsize=10)
    for ax in axes.ravel()[len(functions) :]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = out / f"收敛曲线_组合{suffix}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    return paths


def plot_boxplots(
    rows: list[dict],
    functions: list[str],
    algorithms: list[str],
    out_dir: str | Path,
    *,
    suffix: str = "",
) -> list[Path]:
    """每个函数一张箱线图，另加一张组合图。"""
    setup_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        grouped.setdefault(row["function"], {}).setdefault(row["algorithm"], []).append(
            float(row["best_f"])
        )

    def _draw(ax, fn: str, *, small: bool = False) -> None:
        raw = [np.asarray(grouped.get(fn, {}).get(algo, [np.nan])) for algo in algorithms]
        floor = _floor_for(raw)
        data = [np.maximum(values, floor) for values in raw]
        box = ax.boxplot(
            data,
            tick_labels=algorithms,
            patch_artist=True,
            widths=0.6,
            medianprops={"color": "black", "linewidth": 1.2},
            showfliers=True,
            flierprops={"markersize": 3, "alpha": 0.6},
        )
        for patch, algo in zip(box["boxes"], algorithms):
            patch.set_facecolor(_color(algo))
            patch.set_alpha(0.55)
        _log_axis(ax)
        ax.set_ylim(bottom=floor * 0.5)
        ax.set_title(_label(fn), fontsize=10 if small else 11)
        ax.set_ylabel("最终最优值（对数刻度）", fontsize=9 if small else 10)
        ax.tick_params(axis="x", labelsize=9 if small else 10)

    paths: list[Path] = []
    for fn in functions:
        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        _draw(ax, fn)
        fig.tight_layout()
        path = out / f"箱线图_{_slug(fn)}{suffix}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    ncols = min(3, len(functions))
    nrows = int(np.ceil(len(functions) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False
    )
    for ax, fn in zip(axes.ravel(), functions):
        _draw(ax, fn, small=True)
    for ax in axes.ravel()[len(functions) :]:
        ax.axis("off")
    fig.tight_layout()
    path = out / f"箱线图_组合{suffix}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    return paths


def plot_landscapes(
    functions: list[str],
    out_dir: str | Path,
    *,
    grid: int = 220,
    suffix: str = "",
) -> list[Path]:
    """基准函数的二维填色等高线图，用来解释每个函数"长什么样"。

    把 30 维函数降为 2 维画出来只是为了示意地形（单峰碗状、狭长谷、多峰、旋转、
    偏移后的最优点位置），与 30 维实验的数值没有对应关系。
    """
    setup_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def _draw(ax, fn: str, *, small: bool = False):
        problem = make_benchmark(fn, 2)
        lower, upper = problem.bounds
        axis = np.linspace(lower, upper, grid)
        X, Y = np.meshgrid(axis, axis)
        Z = problem.evaluate(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        Z = np.maximum(Z, 1e-12)
        levels = np.logspace(np.log10(Z.min()), np.log10(Z.max()), 25)
        ax.contourf(X, Y, Z, levels=levels, norm=mcolors.LogNorm(), cmap="viridis")
        ax.contour(X, Y, Z, levels=levels[::4], colors="white", linewidths=0.25, alpha=0.5)
        ax.plot(
            problem.optimum_x[0],
            problem.optimum_x[1],
            marker="*",
            color="#D62728",
            markersize=9 if small else 12,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linestyle="none",
            zorder=5,
            label="全局最优",
        )
        ax.set_title(_label(fn), fontsize=10 if small else 12)
        ax.set_xlabel("$x_1$", fontsize=9)
        ax.set_ylabel("$x_2$", fontsize=9)
        ax.grid(False)
        return Z

    for fn in functions:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        _draw(ax, fn)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
        fig.tight_layout()
        path = out / f"函数示意图_{_slug(fn)}{suffix}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    ncols = min(3, len(functions))
    nrows = int(np.ceil(len(functions) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.7 * nrows), squeeze=False
    )
    for ax, fn in zip(axes.ravel(), functions):
        _draw(ax, fn, small=True)
    for ax in axes.ravel()[len(functions) :]:
        ax.axis("off")
    fig.tight_layout()
    path = out / f"函数示意图_组合{suffix}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    return paths
