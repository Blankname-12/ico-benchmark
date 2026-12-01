"""Reproduce the fixed-budget population and two-elite GA experiments."""
import argparse
import csv
import json
import platform
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ico.algorithms import ALGORITHMS
from ico.algorithms.ga import GeneticAlgorithm
from ico.analysis import holm_adjust
from ico.problems import FUNCTIONS, make_benchmark
from ico.rank_sum import paired_rank_sum

BUDGET = 49950
POPULATIONS = (30, 50, 90)
SEEDS = tuple(range(20261201, 20261211))


class TwoEliteGA(GeneticAlgorithm):
    """Keep two parents and the best N-2 children, with all N children evaluated."""

    def _optimize(self, problem):
        n = self.pop_size
        pm = 1 / problem.dim if self.pm is None else self.pm
        pop = self._init_population(problem)
        fit = self._evaluate(problem, pop)
        best_index = fit.argmin()
        best_x, best_f = pop[best_index].copy(), float(fit[best_index])
        history = [best_f]

        for generation in range(1, self.max_iter + 1):
            p1 = self._tournament(pop, fit, (n + 1) // 2)
            p2 = self._tournament(pop, fit, (n + 1) // 2)
            children = np.vstack(self._blx_alpha(pop[p1], pop[p2]))[:n]
            children = self._gaussian_mutation(children, problem, pm, generation)
            child_fit = self._evaluate(problem, children)

            parents = np.argsort(fit)[:2]
            selected = np.argsort(child_fit)[:n - 2]
            next_pop = np.vstack((pop[parents], children[selected]))
            next_fit = np.concatenate((fit[parents], child_fit[selected]))
            order = np.argsort(next_fit)
            pop, fit = next_pop[order], next_fit[order]
            if fit[0] < best_f:
                best_x, best_f = pop[0].copy(), float(fit[0])
            history.append(best_f)

        return best_x, best_f, np.asarray(history)


def verify(problem, result):
    assert result.nfes == BUDGET == result.fe[-1]
    assert np.all(np.diff(result.history) <= 0)
    assert result.best_f == min(result.history)
    assert np.all((problem.lb <= result.best_x) & (result.best_x <= problem.ub))
    assert np.isclose(problem.evaluate(result.best_x), result.best_f, rtol=1e-8, atol=1e-12)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    fields = ("function", "algorithm", "pop_size", "seed", "nfes", "updates", "initial_f", "best_f")
    rows = []
    for fn, pop in product(FUNCTIONS, POPULATIONS):
        problem = make_benchmark(fn, 30)
        assert BUDGET % pop == 0
        iterations = BUDGET // pop - 1
        assert iterations % 2 == 0
        algorithms = dict(ALGORITHMS)
        if pop == 50:
            algorithms["GA_two_elites"] = TwoEliteGA
        for (label, kind), seed in product(algorithms.items(), SEEDS):
            result = kind(pop_size=pop, max_iter=iterations, seed=seed).run(problem)
            verify(problem, result)
            rows.append(dict(function=fn, algorithm=label, pop_size=pop, seed=seed,
                             nfes=result.nfes, updates=len(result.history) - 1,
                             initial_f=result.history[0], best_f=result.best_f))
        print(fn, pop, len(rows), flush=True)
    with (output / "controlled_runs.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "controlled_environment.json").write_text(json.dumps({
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
        "budget": BUDGET, "populations": POPULATIONS, "seeds": SEEDS, "dimensions": 30,
    }, indent=2), encoding="utf-8")


def summarize(source):
    groups = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["function"], row["algorithm"], int(row["pop_size"])
            seed = int(row["seed"])
            if int(row["nfes"]) != BUDGET or seed in groups[key]:
                raise ValueError(f"invalid budget or duplicate seed for {key}: {seed}")
            groups[key][seed] = float(row["best_f"])

    def values(fn, algorithm, size):
        group = groups[fn, algorithm, size]
        if sorted(group) != list(SEEDS):
            raise ValueError(f"inconsistent seeds for {fn}/{algorithm}/{size}")
        return np.array([group[seed] for seed in SEEDS])

    ranks, means = {}, {}
    for size in POPULATIONS:
        matrix = [[values(fn, a, size).mean() for a in ALGORITHMS] for fn in FUNCTIONS]
        means[size] = {fn: dict(zip(ALGORITHMS, row)) for fn, row in zip(FUNCTIONS, matrix)}
        ranks[size] = dict(zip(ALGORITHMS, rankdata(matrix, axis=1).mean(axis=0)))
    ablation = []
    for fn in FUNCTIONS:
        merge = values(fn, "GA", 50)
        elite = values(fn, "GA_two_elites", 50)
        ablation.append({
            "fn": fn, "mean_merge": float(merge.mean()), "mean_elite": float(elite.mean()),
            "wins": [int((merge < elite).sum()), int((merge > elite).sum()), int((merge == elite).sum())],
            "p": paired_rank_sum(merge, elite),
        })
    for row, p in zip(ablation, holm_adjust([row["p"] for row in ablation])):
        row["p_holm"] = float(p)
    return {"ranks": ranks, "means": means, "ablation": ablation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-csv", type=Path, help="Summarize saved runs without rerunning optimization.")
    args = parser.parse_args()
    if args.from_csv is None:
        run(args.output)
    source = args.from_csv or args.output / "controlled_runs.csv"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "controlled_summary.json").write_text(
        json.dumps(summarize(source), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
