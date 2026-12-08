"""Summarize saved benchmark runs or rank an existing Mean/Std CSV."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


NEMENYI_Q05 = {2:1.960, 3:2.343, 4:2.569, 5:2.728, 6:2.850,
               7:2.949, 8:3.031, 9:3.102, 10:3.164, 11:3.219, 12:3.268,
               13:3.313, 14:3.354, 15:3.391, 16:3.426, 17:3.458,
               18:3.489, 19:3.517, 20:3.544, 21:3.569, 22:3.593,
               23:3.616, 24:3.637, 25:3.658, 26:3.678, 27:3.696,
               28:3.714, 29:3.731, 30:3.747}

def nemenyi_cd(k, n_functions):
    q = NEMENYI_Q05.get(k, 3.7)
    return q * math.sqrt(k*(k+1) / (6.0*n_functions))

def cliffs_delta(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    n_a, n_b = len(a), len(b); cnt = 0.0
    for x in a:
        cnt += np.sum(x < b) - np.sum(x > b)
    return float(cnt / (n_a * n_b))

def holm(pvals):
    p = np.asarray(pvals, dtype=float); m = len(p)
    order = np.argsort(p); ph = np.empty(m); running = 0.0
    for ri, idx in enumerate(order):
        val = min(1.0, (m - ri) * p[idx])
        running = max(running, val); ph[idx] = running
    return ph

def interp_curve(curves, grid):
    allv = []
    for c in curves:
        nfes = np.array([pt[0] for pt in c], dtype=float)
        vals = np.array([pt[1] for pt in c], dtype=float)
        uniq, idx = np.unique(nfes, return_index=True); vv = vals[idx]
        if len(uniq) < 2:
            allv.append(np.full_like(grid, vv[0], dtype=float))
        else:
            allv.append(np.interp(grid, uniq, vv, left=vv[0], right=vv[-1]))
    return np.mean(np.array(allv), axis=0)


def plot_single_subplot(results, fn, alg_names, nfe_grid, out_path, colors, figsize=(6.5, 4.2), dpi=180):
    """Render a single benchmark function's convergence curve as its own PNG."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    curves_for_scale = []
    for an in alg_names:
        mc = interp_curve(results[fn][an]["curves"], nfe_grid)
        curves_for_scale.append(mc)
        lw  = 1.8 if an == "DCOA" else 0.8
        zo  = 10 if an == "DCOA" else 2
        ax.plot(nfe_grid, mc, color=colors[an], linewidth=lw, zorder=zo, label=an)

    finite_vals = np.concatenate([c[np.isfinite(c)] for c in curves_for_scale])
    if finite_vals.size > 0 and finite_vals.min() <= 0:
        ax.set_yscale("symlog", linthresh=1e-3)
    else:
        ax.set_yscale("log")

    ax.set_title(f"{fn}", fontsize=11, fontweight="bold")
    ax.set_xlabel("NFE", fontsize=9)
    ax.set_ylabel("Best Fitness", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(True, which="both", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.legend(fontsize=6, ncol=2, loc="best", framealpha=0.85)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[written] {out_path}")

def summarize_runs(raw):
    summary = {}
    for function, methods in raw.items():
        summary[function] = {}
        for method, records in methods.items():
            bests = np.array([row["best"] for row in records])
            summary[function][method] = {
                "bests": bests, "mean_best": float(bests.mean()),
                "std_best": float(bests.std(ddof=1)) if len(bests) > 1 else None,
                "curves": [row["curve"] for row in records],
            }
    return summary


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def rank_report(path, matrix, algorithms):
    ranks = stats.rankdata(matrix, axis=1).mean(axis=0)
    order = np.argsort(ranks, kind="stable")
    with path.open("w", encoding="utf-8") as file:
        file.write(f"Function blocks: {len(matrix)}; algorithms: {len(algorithms)}\n")
        for i in order:
            file.write(f"{algorithms[i]}: {ranks[i]:.6f}\n")
        if len(algorithms) >= 3 and len(matrix) >= 2:
            stat, p = stats.friedmanchisquare(*matrix.T)
            file.write(f"Friedman chi-square={stat:.8g}, df={len(algorithms)-1}, p={p:.8g}\n")
            if np.isfinite(stat) and p < 0.05:
                cd = nemenyi_cd(len(algorithms), len(matrix))
                file.write(f"Asymptotic Nemenyi critical difference (0.05): {cd:.6f}\n")
                for left, i in enumerate(order):
                    for j in order[left + 1:]:
                        if ranks[j] - ranks[i] > cd:
                            file.write(f"{algorithms[i]} vs {algorithms[j]}\n")


def report_runs(data, output):
    groups = {
        "all": data,
        "F1_F7": {f: data[f] for i in range(1, 8) if (f := f"F{i}") in data},
        "F8_F13": {f: data[f] for i in range(8, 14) if (f := f"F{i}") in data},
        "F14_F23": {f: data[f] for i in range(14, 24) if (f := f"F{i}") in data},
    }
    for name, group in groups.items():
        if not group:
            continue
        methods = list(next(iter(group.values())))
        matrix = np.array([[row[m]["mean_best"] for m in methods] for row in group.values()])
        rank_report(output / f"friedman_{name}.txt", matrix, methods)
    write_csv(output / "summary.csv", ["function", "algorithm", "mean", "sample_std"],
              ((fn, method, row["mean_best"], row["std_best"])
               for fn, methods in data.items() for method, row in methods.items()))


def paired_report(data, reference, output, assume_seed_pairing):
    rows = []
    for fn, methods in data.items():
        if reference not in methods:
            continue
        a = methods[reference]["bests"]
        for method, row in methods.items():
            if method == reference:
                continue
            b = row["bests"]
            p = None
            if assume_seed_pairing and len(a) == len(b) and len(a) >= 2:
                p = 1.0 if np.all(a == b) else float(stats.wilcoxon(a, b).pvalue)
            rows.append([fn, reference, method, cliffs_delta(a, b), p, None])
    tested = [row for row in rows if row[4] is not None]
    if tested:
        for row, adjusted in zip(tested, holm([row[4] for row in tested])):
            row[5] = adjusted
    write_csv(output, ["function", "reference", "competitor", "cliffs_delta",
                       "paired_p", "holm_p_all_tested_comparisons"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis"))
    parser.add_argument("--paired-by-seed", action="store_true",
                        help="Enable paired tests when the experiment justifies seed pairing.")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8-sig", newline="") as file:
        if args.input.suffix.lower() == ".csv":
            reader = csv.DictReader(file)
            columns = [col for col in reader.fieldnames if col.endswith("_Mean")]
            matrix = np.array([[float(row[col]) for col in columns] for row in reader])
            rank_report(output / "friedman_all.txt", matrix, [c[:-5] for c in columns])
            return
        bundle = json.load(file)

    data = summarize_runs(bundle["runs"])
    report_runs(data, output)
    paired_report(data, "DCOA", output / "pairwise.csv", args.paired_by_seed)
    methods = list(next(iter(data.values())))
    palette = plt.get_cmap("tab20")
    colors = {name: palette(i % 20) for i, name in enumerate(methods)}
    grid = np.linspace(0, bundle["max_fes"], 200)
    for fn in data:
        plot_single_subplot(data, fn, methods, grid, output / f"convergence_{fn}.png", colors)

    if "ablation" in bundle:
        folder = output / "ablation"
        folder.mkdir(exist_ok=True)
        ablation = summarize_runs(bundle["ablation"])
        report_runs(ablation, folder)
        paired_report(ablation, "DCOA_full", folder / "pairwise.csv", args.paired_by_seed)
    if "sensitivity" in bundle:
        sensitivity = summarize_runs(bundle["sensitivity"])
        write_csv(output / "sensitivity.csv", ["function", "setting", "mean", "sample_std"],
                  ((fn, setting, row["mean_best"], row["std_best"])
                   for fn, variants in sensitivity.items() for setting, row in variants.items()))


if __name__ == "__main__":
    main()
