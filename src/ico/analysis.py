"""统计分析与显著性检验。

包含
----
* 描述统计：best / mean / std / median / worst
* 排名：每个函数内按平均最优值排名，再跨函数取平均排名（越小越好）
* Wilcoxon 秩和检验（Mann-Whitney U，双侧）＋ Holm 多重比较校正 ＋ Cliff's delta 效应量
* Friedman 检验：判断三种算法在 6 个函数上的整体差异是否显著
* 输出 CSV 与 Markdown 表格，供报告直接引用
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats

from .problems import FUNCTIONS

__all__ = [
    "group_finals",
    "summarize",
    "average_ranks",
    "friedman_test",
    "pairwise_wilcoxon",
    "holm_adjust",
    "cliffs_delta",
    "write_analysis",
]

ALPHA = 0.05


# ---------------------------------------------------------------------------
# 数据整理
# ---------------------------------------------------------------------------
def group_finals(rows: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """把逐次运行明细整理成 ``function -> algorithm -> 最终最优值数组``。"""
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        grouped.setdefault(row["function"], {}).setdefault(row["algorithm"], []).append(
            float(row["best_f"])
        )
    return {
        fn: {algo: np.asarray(vals, dtype=float) for algo, vals in per_algo.items()}
        for fn, per_algo in grouped.items()
    }


def _ordered(items) -> list:
    """按首次出现顺序去重，保持配置给出的函数/算法顺序。"""
    seen: list = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def summarize(rows: list[dict]) -> list[dict]:
    """逐（函数, 算法）统计描述指标。"""
    grouped = group_finals(rows)
    runtimes: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        runtimes.setdefault((row["function"], row["algorithm"]), []).append(
            float(row["runtime_s"])
        )

    summary: list[dict] = []
    for fn, per_algo in grouped.items():
        for algo, values in per_algo.items():
            summary.append(
                {
                    "function": fn,
                    "label": FUNCTIONS[fn].LABEL if fn in FUNCTIONS else fn,
                    "category": FUNCTIONS[fn].CATEGORY if fn in FUNCTIONS else "",
                    "algorithm": algo,
                    "runs": int(values.size),
                    "best": float(np.min(values)),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "median": float(np.median(values)),
                    "worst": float(np.max(values)),
                    "mean_runtime_s": float(np.mean(runtimes[(fn, algo)])),
                }
            )
    return summary


def average_ranks(summary: list[dict]) -> dict[str, float]:
    """每个函数内按平均最优值升序排名（1 = 最好），再跨函数取平均。"""
    per_function: dict[str, list[dict]] = {}
    for item in summary:
        per_function.setdefault(item["function"], []).append(item)

    rank_lists: dict[str, list[float]] = {}
    for items in per_function.values():
        ordered = sorted(items, key=lambda d: d["mean"])
        for rank, item in enumerate(ordered, start=1):
            rank_lists.setdefault(item["algorithm"], []).append(float(rank))

    return {algo: float(np.mean(ranks)) for algo, ranks in rank_lists.items()}


# ---------------------------------------------------------------------------
# 统计检验
# ---------------------------------------------------------------------------
def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni 校正：控制族错误率（FWER）。"""
    p = np.asarray(p_values, dtype=float).ravel()
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for position, index in enumerate(order):
        value = (m - position) * p[index]
        running = max(running, value)
        adjusted[index] = min(1.0, running)
    return adjusted


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta 效应量，取值 [-1, 1]；为正值表示 a 的取值整体更小（即更优）。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    greater = np.sum(a[:, None] < b[None, :])
    less = np.sum(a[:, None] > b[None, :])
    return float((greater - less) / (a.size * b.size))


def pairwise_wilcoxon(
    rows: list[dict], reference: str | None = None, paired: bool = True
) -> list[dict]:
    """逐函数做两两 Wilcoxon 检验，默认使用配对符号秩检验。

    七种算法共享同一轮随机种子，第 r 次运行的最终值构成一对，因此用 Wilcoxon
    符号秩检验（signed-rank）比秩和检验（rank-sum）更合适：配对检验消去运行间的
    随机波动，功效更高。``paired=False`` 时退回 Mann-Whitney U 秩和检验。

    ``reference`` 非空时只与给定算法比较（例如只和基线 GA 比），减少检验次数。
    同一函数内的 p 值做 Holm 校正。
    """
    grouped = group_finals(rows)
    results: list[dict] = []

    for fn, per_algo in grouped.items():
        algos = _ordered(per_algo.keys())
        if reference is not None:
            if reference not in per_algo:
                continue
            pairs = [(reference, a) for a in algos if a != reference]
        else:
            pairs = [(a, b) for i, a in enumerate(algos) for b in algos[i + 1 :]]

        p_values: list[float] = []
        for algo_a, algo_b in pairs:
            a, b = per_algo[algo_a], per_algo[algo_b]
            if np.allclose(a.mean(), b.mean()):
                stat, p = 0.0, 1.0  # 完全并列，无法拒绝原假设
            elif paired and a.size == b.size and not np.allclose(a, b):
                try:
                    stat, p = stats.wilcoxon(a, b, zero_method="wilcox")
                except ValueError:  # 差值全为零
                    stat, p = 0.0, 1.0
            else:
                stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            p_values.append(float(p))
            results.append(
                {
                    "function": fn,
                    "algorithm_a": algo_a,
                    "algorithm_b": algo_b,
                    "mean_a": float(a.mean()),
                    "mean_b": float(b.mean()),
                    "u_stat": float(stat),
                    "p_value": float(p),
                    "cliff_delta": cliffs_delta(a, b),
                }
            )

        adjusted = holm_adjust(np.asarray(p_values, dtype=float)) if p_values else []
        for item, p_adj in zip(results[-len(p_values) :], adjusted):
            item["p_holm"] = float(p_adj)
            item["significant"] = bool(p_adj < ALPHA)

    return results


def friedman_test(rows: list[dict]) -> dict:
    """Friedman 检验：以函数为"区组"，比较各算法平均最优值的整体差异。"""
    grouped = group_finals(rows)
    functions = _ordered(grouped.keys())
    algos = _ordered(algo for per_algo in grouped.values() for algo in per_algo)

    if len(algos) < 3 or len(functions) < 2:
        return {"statistic": float("nan"), "p_value": float("nan"), "algorithms": algos}

    matrix = np.asarray(
        [[float(np.mean(grouped[fn][algo])) for algo in algos] for fn in functions]
    )
    stat, p = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])

    # 平均秩（Friedman 排名，1 = 最好）
    ranks = np.apply_along_axis(stats.rankdata, 1, matrix)
    mean_rank = {algo: float(ranks[:, j].mean()) for j, algo in enumerate(algos)}

    return {
        "statistic": float(stat),
        "p_value": float(p),
        "algorithms": algos,
        "mean_rank": mean_rank,
        "n_functions": len(functions),
    }


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------
def write_analysis(
    rows: list[dict], out_dir: str | Path, reference: str | None = None, paired: bool = True
) -> dict:
    """生成 summary.csv / wilcoxon.csv / friedman.csv 与 Markdown 汇总表。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = summarize(rows)
    ranks = average_ranks(summary)
    pairwise = pairwise_wilcoxon(rows, reference=reference, paired=paired)
    friedman = friedman_test(rows)

    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        for item in summary:
            writer.writerow(
                {
                    k: (f"{v:.6e}" if isinstance(v, float) else v)
                    for k, v in item.items()
                }
            )

    if pairwise:
        with (out / "wilcoxon.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pairwise[0].keys()))
            writer.writeheader()
            for item in pairwise:
                writer.writerow(
                    {
                        k: (f"{v:.6e}" if isinstance(v, float) else v)
                        for k, v in item.items()
                    }
                )

    markdown = _markdown_tables(summary, ranks, pairwise, friedman)
    (out / "分析汇总.md").write_text(markdown, encoding="utf-8")

    return {
        "summary": summary,
        "ranks": ranks,
        "pairwise": pairwise,
        "friedman": friedman,
    }


def _fmt(value: float) -> str:
    """科学计数法，自适应保留 3 位有效数字；0 单独处理。"""
    if value == 0:
        return "0"
    return f"{value:.3e}"


def _markdown_tables(summary, ranks, pairwise, friedman) -> str:
    functions = _ordered(item["function"] for item in summary)
    algos = _ordered(item["algorithm"] for item in summary)
    lines: list[str] = ["# 实验结果汇总（自动生成）", ""]

    lines += ["## 1. 最终精度统计", "", "| 函数 | 类型 | 算法 | best | mean | std | median | worst |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for fn in functions:
        for item in (s for s in summary if s["function"] == fn):
            lines.append(
                f"| {item['label']} | {item['category']} | {item['algorithm']} "
                f"| {_fmt(item['best'])} | {_fmt(item['mean'])} | {_fmt(item['std'])} "
                f"| {_fmt(item['median'])} | {_fmt(item['worst'])} |"
            )

    lines += ["", "## 2. 平均排名（1 = 最好）", "", "| 算法 | 平均排名 |", "| --- | ---: |"]
    for algo, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        lines.append(f"| {algo} | {rank:.2f} |")

    if pairwise:
        lines += [
            "",
            f"## 3. Wilcoxon 秩和检验（α = {ALPHA}，Holm 校正）",
            "",
            "| 函数 | A | B | mean(A) | mean(B) | U | p | p(Holm) | Cliff's δ | 显著 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for item in pairwise:
            label = FUNCTIONS[item["function"]].NAME if item["function"] in FUNCTIONS else item["function"]
            lines.append(
                f"| {label} | {item['algorithm_a']} | {item['algorithm_b']} "
                f"| {_fmt(item['mean_a'])} | {_fmt(item['mean_b'])} "
                f"| {item['u_stat']:.1f} | {_fmt(item['p_value'])} "
                f"| {_fmt(item['p_holm'])} | {item['cliff_delta']:+.3f} "
                f"| {'是' if item['significant'] else '否'} |"
            )

    if friedman and not np.isnan(friedman.get("p_value", float("nan"))):
        lines += [
            "",
            "## 4. Friedman 检验",
            "",
            f"统计量 χ² = {friedman['statistic']:.3f}，p = {_fmt(friedman['p_value'])}，"
            f"函数个数 = {friedman['n_functions']}。",
            "",
            "| 算法 | Friedman 平均秩 |",
            "| --- | ---: |",
        ]
        for algo, rank in sorted(
            friedman["mean_rank"].items(), key=lambda kv: kv[1]
        ):
            lines.append(f"| {algo} | {rank:.3f} |")

    lines += ["", f"> 生成时间见 meta.json；显著性水平 α = {ALPHA}。", ""]
    return "\n".join(lines)
