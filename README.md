# Danionella cerebrum Optimization Algorithm (DaCOA)

This repository contains the Python implementation of DaCOA and scripts for numerical benchmarking, statistical analysis, and the pressure-vessel design experiment.

## Maintainer

- Betshrine Rachel Jibinsingh

## Contributor

- Promince PM

## Repository files

| File | Purpose |
|---|---|
| `dacoa.py` | Core DaCOA optimizer |
| `run_benchmarks.py` | Runs numerical benchmark experiments and saves run-level results as JSON |
| `analyze_results.py` | Reads benchmark results and produces summary tables, statistical comparisons, and convergence plots |
| `run_pressure_vessel.py` | Runs the pressure-vessel design experiment and saves run-level results as CSV |

## Installation

Download or clone this repository, open a terminal in the repository folder, and install the Python dependencies.

```bash
python -m pip install numpy scipy matplotlib
```

## Run the classical benchmarks

```bash
python run_benchmarks.py --suite classical --dimension 30 --runs 30 --max-fes 15000 --population 30 --output benchmark_30d.json
```

The dimension setting applies to the scalable functions. Fixed-dimensional functions use their defined dimensions. The function-evaluation budget includes population initialization.

## Analyze the benchmark results

```bash
python analyze_results.py benchmark_30d.json --output-dir analysis
```

The analysis script saves its outputs in the `analysis/` directory.

## Run the pressure-vessel experiment

```bash
python run_pressure_vessel.py --runs 30 --max-fes 15000 --population 30 --base-seed 0 --output pressure_vessel_runs.csv
```
