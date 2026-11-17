# 《智能计算导论》课程设计：七种智能优化算法的 Benchmark 对比研究

课程设计题目 B（经典与前沿智能计算算法的 Benchmark 对比研究）。提交截止时间
2026 年 12 月 6 日。

本项目在 6 个基准函数上比较 7 种算法：GA、PSO、DE 三种经典算法，GWO、SSA 两种广泛使用的
群体智能算法，以及 RIME（2023）、SBOA（2024）两种近三年提出的新算法。每个“函数 × 算法”
组合独立运行 30 次，在相同评价次数下统计最优值、平均值与标准差，给出收敛曲线和箱线图，
并用 Wilcoxon 秩和检验判断差异是否显著。

## 1. 研究问题

| 编号 | 问题 | 对应产物 |
| --- | --- | --- |
| RQ1 | 六种算法在不同类型函数上的最终精度差多少 | 精度统计表 |
| RQ2 | 同一算法多次运行的波动有多大 | 标准差、箱线图 |
| RQ3 | 收敛速度与收敛形态有何差异 | 收敛曲线 |
| RQ4 | 观察到的差异在统计上是否成立 | Wilcoxon 秩和检验、Friedman 检验 |

## 2. 算法与测试函数

选 7 种而不是 3 种（任务书下限）的原因：单一的函数族往往只能区分“会不会困在局部极值”，
难以同时看出发散、停滞和平稳收敛的差别；7 种算法覆盖进化算法、群体智能、物理启发三类机制，
时间跨度从 1975 年到 2024 年，横向对比才有讨论空间。

| 算法 | 年份 | 类型 | 主要参数 |
| --- | --- | --- | --- |
| GA | 1975 | 进化算法 | 种群 50，锦标赛 3，BLX-α（α=0.5），高斯变异步长线性衰减，(μ+λ) 保留 |
| PSO | 1995 | 群体智能 | 种群 50，w 从 0.9 线性降到 0.4，c1=c2=2，速度上限 0.2×搜索范围 |
| DE | 1997 | 进化算法 | 种群 50，DE/rand/1/bin，F=0.5，CR=0.9 |
| GWO | 2014 | 群体智能 | 种群 50，a 从 2 线性降到 0，按 α/β/δ 三头狼更新 |
| SSA | 2020 | 群体智能 | 种群 50，发现者 20%，警戒者 20%，预警阈值 0.8 |
| RIME | 2023 | 物理启发 | 种群 50，软霜系数 sr=5，软霜/硬霜双阶段 + 贪心选择 |
| SBOA | 2024 | 群体智能 | 种群 50，按迭代进度切换捕猎三阶段，逃生两策略二选一 |

| 函数 | 类型 | 定义域 | 全局最优 |
| --- | --- | --- | --- |
| 球函数（Sphere） | 单峰 | [-100, 100] | 0 |
| 罗森布罗克函数（Rosenbrock） | 单峰（狭长低谷） | [-30, 30] | 0 |
| 多峰余弦函数（Rastrigin） | 多峰 | [-5.12, 5.12] | 0 |
| 阿克利函数（Ackley） | 多峰 | [-32, 32] | 0 |
| 旋转多峰余弦函数（Rotated Rastrigin） | 旋转 | [-5.12, 5.12] | 0 |
| 偏移格里万克函数（Shifted Griewank） | 偏移 | [-600, 600] | 0 |

旋转矩阵与偏移向量由固定种子生成，不同进程、不同算法之间完全一致。

## 3. 实验设置

- 维数 30，种群 50，评价次数预算统一为 50 050 次（种群 50 ×(1000+1)）。每代评估一次种群的算法跑 1000 代；
  SBOA 每代评估探索、开发两组解，因此只跑 500 代，评价次数与其他算法一致。
- 每个“函数 × 算法”组合独立运行 30 次，第 r 次运行的种子为 `20261116 + r`，各算法共享同一轮种子。
- 记录每次迭代结束时的历史最优值，横轴按**累计评价次数**对齐，得到收敛曲线；最终最优值用于精度统计与显著性检验。
- 统计方法：Wilcoxon 秩和检验（Mann-Whitney U，双侧，α=0.05，Holm 校正），并用 Cliff's δ 报告效应量；整体差异用 Friedman 检验。

## 4. 运行环境

| 项目 | 值 |
| --- | --- |
| 操作系统 | Windows 11 |
| CPU | Intel Core i7-13620H |
| Python | 3.14.7 |
| numpy / scipy / matplotlib | 2.5.5 / 1.18.1 / 3.11.2 |

## 5. 快速开始

```powershell
cd project
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# 需要跑 CEC 子集时：pip install -r requirements-cec.txt

python scripts\run_experiment.py      # 完整实验：6 函数 × 6 算法 × 30 次，本机约 110 秒
python -m pytest                      # 单元测试，49 个用例
```

Linux / macOS 下把 `.venv\Scripts\activate.ps1` 换成 `source .venv/bin/activate` 即可。

只想确认代码能跑通时用快速模式，几十秒内完成，结果写到 `build/quick`，不进入 `docs/`：

```powershell
python scripts\run_experiment.py --quick
```

常用参数：

```text
--functions sphere rastrigin     只跑指定函数
--algorithms GA PSO DE GWO SSA RIME   只跑指定算法
--runs 10                        减少独立重复次数（正式结果必须是 30）
--max-iter 500                   调整迭代次数
--out / --figures                指定结果与图片目录
```

## 6. 目录结构

```text
project/
├─ readme.md
├─ requirements.txt
├─ pyproject.toml
├─ src/ico/
│  ├─ problems.py        6 个基准函数，含旋转与偏移变体
│  ├─ algorithms/        base.py（公共框架）、ga.py、pso.py、de.py、gwo.py、ssa.py、rime.py、sboa.py
│  ├─ experiment.py      批量运行、结果落盘
│  ├─ analysis.py        描述统计、Wilcoxon、Friedman、Markdown 表格
│  └─ plots.py           收敛曲线、箱线图
├─ scripts/
│  ├─ run_experiment.py  一键复现：实验 → 统计 → 绘图
│  ├─ plot_results.py    只根据已有结果重绘图表
│  ├─ plot_functions.py  只画基准函数的二维示意图
│  ├─ run_extra.py       维度（10/50）与种群规模（20/100）扩展实验
│  ├─ run_sensitivity.py 参数敏感性实验（17 个变体）
│  ├─ run_cec2017.py     CEC2017 子集复跑（需可选依赖 opfunu-core）
│  ├─ run_cec2022.py     CEC2022 子集复跑（同上）
│  ├─ run_ablation.py    消融实验（GA 的 μ+λ、SBOA 的逃生阶段）
│  └─ run_all.py         一键复现全部实验
├─ tests/                49 个单元测试
├─ docs/
│  ├─ 计划.md
│  ├─ 实验方案.md
│  ├─ 参考文献.md
│  ├─ 结果/              实验数据（CSV、NPZ、meta.json），含扩展、参数敏感性、CEC2017 子目录
│  └─ 图/                收敛曲线与箱线图（PNG）
└─ build/                临时输出，已加入 .gitignore
```

## 7. 输出文件说明

| 文件 | 内容 |
| --- | --- |
| `docs/结果/raw_runs.csv` | 每次运行的明细：函数、算法、种子、最终最优值、耗时、评价次数 |
| `docs/结果/histories.npz` | 各组合每次运行的收敛历史 `hist__*`，以及对应的累计评价次数 `fe__*` |
| `docs/结果/meta.json` | 实验配置与运行环境 |
| `docs/结果/summary.csv` | 逐组合的描述统计 |
| `docs/结果/wilcoxon.csv` | 逐函数两两检验的 U 值、p 值、Holm 校正 p 值、Cliff's δ |
| `docs/结果/分析汇总.md` | 上述结果的 Markdown 表格，可直接粘进报告 |
| `docs/图/收敛曲线_球函数.png` 等 6 张 | 每个函数一张收敛曲线，另有 `收敛曲线_组合.png` |
| `docs/图/箱线图_球函数.png` 等 6 张 | 每个函数一张箱线图，另有 `箱线图_组合.png` |
| `docs/图/函数示意图_球函数.png` 等 6 张 | 每个函数的二维填色等高线，标注全局最优，用于报告 2.2 节说明地形 |

## 8. 可复现性

`raw_runs.csv` 中的种子列可以直接复现任意一次运行：

```python
from ico.experiment import run_single
result = run_single("rastrigin", "RIME", seed=20261116, dim=30, pop_size=50, max_iter=1000)
```

`meta.json` 记录了 Python、numpy 版本和实验参数，换机器复现时先核对这一项。

DE、GWO、RIME 三个新实现与公开库 mealpy 的参考实现做过对照：同一函数（Sphere 30 维、
5 万次评价）上结果同量级（DE 2.4e-12 对 3.9e-15，GWO 1.2e-44 对 1.2e-77，RIME 0.33 对 0.40）。
SBOA 没有可直接对照的公开实现，按 Fu 等（2024）论文中的公式实现，并逐条核对三个捕猎阶段与
两个逃生策略的表达式。

## 9. 进度

| 提交 | 内容 | 状态 |
| --- | --- | --- |
| PR #1 | 工程骨架、6 个基准函数、7 种算法、统计与绘图模块、单元测试、文档 | 本次提交 |
| PR #2 | 正式 30 次实验数据入库、图表、报告初稿 | 待开始 |
| PR #3 | 参数敏感性分析（种群规模、F/CR、惯性权重、sr） | 待开始 |

## 10. 提交要求

报告为 PDF，文件名格式 `学号-姓名-题目类型-题目名称.pdf`，例如
`2023xxxxxx-姓名-B-七种智能优化算法基准对比.pdf`。
