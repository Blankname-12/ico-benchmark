"""Recompute the report's 126 comparisons from benchmark histories."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ico.rank_sum import rank_sum_comparisons


def compare(input_dir):
    config = json.loads((input_dir / "meta.json").read_text(encoding="utf-8"))["config"]
    seed_start, runs = config["base_seed"], config["runs"]
    expected_seeds = list(range(seed_start, seed_start + runs))
    with (input_dir / "raw_runs.csv").open(encoding="utf-8-sig", newline="") as handle:
        runs_by_group = {}
        for row in csv.DictReader(handle):
            runs_by_group.setdefault((row["function"], row["algorithm"]), []).append(row)
    output = []
    with np.load(input_dir / "histories.npz") as archive:
        for fn in config["functions"]:
            samples = {}
            for a in config["algorithms"]:
                rows = runs_by_group[fn, a]
                if [int(row["seed"]) for row in rows] != expected_seeds:
                    raise ValueError(f"inconsistent run order for {fn}/{a}")
                final = archive[f"hist__{fn}__{a}"][:, -1]
                if not np.allclose(final, [float(row["best_f"]) for row in rows], atol=0, rtol=1e-9):
                    raise ValueError(f"history and CSV diverge for {fn}/{a}")
                samples[a] = final
            output.extend({"function": fn, **row} for row in rank_sum_comparisons(samples))
    if not output:
        raise ValueError("rank-sum comparison requires at least two algorithms")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "docs/结果")
    parser.add_argument("--output", type=Path, default=ROOT / "build/rank_sum.csv")
    args = parser.parse_args()
    pairs = compare(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    print(f"{len(pairs)} comparisons. Holm p < 0.05: "
          f"{sum(row['holm_u'] < .05 for row in pairs)} independent rank-sum, "
          f"{sum(row['holm_pair'] < .05 for row in pairs)} paired permutation.")


if __name__ == "__main__":
    main()
