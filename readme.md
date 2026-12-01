# 七种智能优化算法的基准对比

用统一目标函数评价预算比较 GA、PSO、DE、GWO、SSA、RIME 和 SBOA。自建基准包含 Sphere、Rosenbrock、Rastrigin、Ackley、旋转 Rastrigin 与偏移 Griewank，覆盖可分离、变量耦合、多峰和非零最优点。主实验采用 30 维、种群 50、每组合 30 次运行和每次 50 050 次评价，共 1 260 次运行。

## 快速开始

从仓库根目录运行。使用 Python 3.10 或更新版本，并在所选环境中安装依赖。

```powershell
python -m pip install -r requirements.txt
python -m pytest
python scripts/run_experiment.py --quick
```

冒烟模式写入 `build/quick/`。完整主实验可写入与存档分开的目录：

```powershell
python scripts/run_experiment.py --out build/main/results --figures build/main/figures
```

`--functions`、`--algorithms`、`--runs`、`--dim`、`--seed` 与 `--pop-size` 可以指定实验子集。使用 SBOA 时，可指定偶数 `--max-iter` 使两批评价的更新轮数正好覆盖目标预算。评价次数包含初始化，SBOA 每代评价 2 批候选，其余算法每代 1 批。各算法在同一个函数、同一轮次共享初始种子。

## 重算论文统计与补充实验

```powershell
# 从存档的双精度轨迹末列重算秩和检验
python scripts/analyze_rank_sum.py

# 从存档重算固定预算排名与 GA 策略对照
python scripts/run_controlled.py build/controlled --from-csv docs/结果/固定预算/controlled_runs.csv

# 重跑 1 320 次固定预算实验并生成汇总
python scripts/run_controlled.py build/controlled-rerun
```

`analyze_rank_sum.py` 核对逐次 CSV 的种子次序和历史终值，分别输出普通 Mann–Whitney U 近似检验与共享种子下的精确配对置换秩和检验。两套 p 值均在每个函数的 21 对比较内作 Holm 校正。存档报告中，普通秩和有 106 对、配对置换有 107 对达到 0.05。原实验入口生成的 `wilcoxon.csv` 沿用旧版配对符号秩流程，复核报告时请使用 `build/rank_sum.csv`。

固定预算实验比较种群 30、50 和 90，预算统一为 49 950 次评价。GA 策略对照使用种群 50 的父子合并配置，并补做同种子、同预算的固定双精英配置。`controlled_environment.json` 记录种子与软件版本。`controlled_summary.json` 输出各函数均值、平均名次、逐种子胜负和校正 p 值。

## 代码和数据

| 路径 | 内容 |
| --- | --- |
| [`src/ico/algorithms/`](src/ico/algorithms/) | 七种算法的实现、种群评价与边界处理 |
| [`src/ico/problems.py`](src/ico/problems.py) | 基准函数、固定旋转矩阵与偏移向量 |
| [`src/ico/experiment.py`](src/ico/experiment.py) | 批量运行、种子和轨迹归档 |
| [`src/ico/rank_sum.py`](src/ico/rank_sum.py) | 精确配对置换秩和及多重校正 |
| [`scripts/run_controlled.py`](scripts/run_controlled.py) | 固定预算重复实验与汇总 |
| [`docs/结果/`](docs/结果/) | 主实验原始 CSV、NPZ 收敛历史、扩展与 CEC 数据 |
| [`docs/图/`](docs/图/) | 基准函数示意图、收敛曲线与箱线图 |
| [`tests/`](tests/) | 算法、函数和分析检查 |

`docs/结果/meta.json` 保留主实验环境。`histories.npz` 中的 `hist__*` 保存逐次历史最优，`fe__*` 保存累计评价轴。`docs/计划.md`、`docs/实验方案.md` 和原始输出属于过程记录，报告使用的重算口径以上述命令为准。

CEC 子集脚本另需 `requirements-cec.txt` 中的可选依赖。可向 `scripts/run_cec2017.py` 或 `scripts/run_cec2022.py` 传入 `--dim`、`--runs` 与 `--out` 指定配置和独立输出目录。CEC 子集排名适用于所选函数与重复次数。
