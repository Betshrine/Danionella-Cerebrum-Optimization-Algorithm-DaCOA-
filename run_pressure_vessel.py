"""Run the shared R2 DCOA on the continuous Table 17 formulation."""

import argparse
import csv
from pathlib import Path

import numpy as np

from dcoa import DCOA


LOWER = np.array([0.0, 0.0, 10.0, 10.0])
UPPER = np.array([99.0, 99.0, 200.0, 200.0])
PENALTY = 1e10
TOLERANCE = 1e-4


def objective(x):
    ts, th, radius, length = x
    return float(
        0.6224 * ts * radius * length
        + 1.7781 * th * radius**2
        + 3.1661 * ts**2 * length
        + 19.84 * ts**2 * radius
    )


def constraints(x):
    ts, th, radius, length = x
    return np.array([
        0.0193 * radius - ts,
        0.00954 * radius - th,
        1_296_000.0 - np.pi * radius**2 * length - (4 / 3) * np.pi * radius**3,
        length - 240.0,
    ])


def penalized_fitness(x):
    return objective(x) + PENALTY * float(np.maximum(constraints(x), 0.0).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--max-fes", type=int, default=15_000)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("pressure_vessel_runs.csv"))
    args = parser.parse_args()
    if args.runs < 1 or not 3 <= args.population <= args.max_fes:
        parser.error("Use runs >= 1 and 3 <= population <= max-fes.")
    if not 0 <= args.base_seed <= 2**32 - args.runs:
        parser.error("The seeds must fit in the uint32 range.")

    rows = []
    for seed in range(args.base_seed, args.base_seed + args.runs):
        calls = 0

        def counted_fitness(x):
            nonlocal calls
            if calls >= args.max_fes:
                raise RuntimeError("DCOA exceeded the objective evaluation budget.")
            calls += 1
            return penalized_fitness(x)

        run = DCOA(counted_fitness, LOWER, UPPER, 4, args.max_fes,
                   N=args.population, seed=seed)
        if run["nfe"] != calls or calls != args.max_fes:
            raise RuntimeError(f"Unexpected evaluation count for seed {seed}.")
        x = run["x_best"]
        if x.shape != (4,) or not np.all(np.isfinite(x)):
            raise RuntimeError(f"Invalid design returned for seed {seed}.")
        if not np.isclose(penalized_fitness(x), run["best"], rtol=1e-10, atol=1e-8):
            raise RuntimeError(f"Reported fitness disagrees with the design for seed {seed}.")
        residuals = constraints(x)
        feasible = bool(
            np.all(x >= LOWER - TOLERANCE)
            and np.all(x <= UPPER + TOLERANCE)
            and np.all(residuals <= TOLERANCE)
        )
        rows.append({
            "algorithm": "DCOA", "seed": seed, "population": args.population,
            "max_fes": args.max_fes, "nfe": calls,
            **dict(zip(("Ts", "Th", "R", "L"), x)),
            "objective_cost": objective(x), "penalized_fitness": run["best"],
            **dict(zip(("g1", "g2", "g3", "g4"), residuals)),
            "feasible": feasible,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    costs = [row["objective_cost"] for row in rows if row["feasible"]]
    print(f"Feasible runs: {len(costs)}/{args.runs}")
    if costs:
        print(f"Best feasible cost: {min(costs):.6f}")


if __name__ == "__main__":
    main()
