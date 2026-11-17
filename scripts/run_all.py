#!/usr/bin/env python
"""一键复现：主实验 → 扩展实验 → 参数敏感性 →（可选）CEC 子集。

用法::

    python scripts/run_all.py                 # 主实验 + 扩展 + 参数敏感性（约 6 分钟）
    python scripts/run_all.py --with-cec      # 追加 CEC2017 与 CEC2022（约 50 分钟）
    python scripts/run_all.py --quick         # 只冒烟，几十秒
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, *extra: str) -> None:
    print(f"\n>>> {script} {' '.join(extra)}", flush=True)
    subprocess.run([PY, str(ROOT / "scripts" / script), *extra], check=True, cwd=ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="一键复现全部实验")
    parser.add_argument("--with-cec", action="store_true", help="追加 CEC2017/CEC2022 子集")
    parser.add_argument("--quick", action="store_true", help="只跑冒烟测试")
    parser.add_argument("--skip-extra", action="store_true", help="跳过扩展与敏感性实验")
    args = parser.parse_args()

    if args.quick:
        run("run_experiment.py", "--quick")
        return 0

    run("run_experiment.py")
    if not args.skip_extra:
        run("run_extra.py")
        run("run_sensitivity.py")
        run("run_ablation.py")
    if args.with_cec:
        run("run_cec2017.py")
        run("run_cec2022.py")
    print("\n全部完成。结果见 docs/结果，图见 docs/图。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
