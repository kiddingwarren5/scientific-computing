"""RUNME.py -- regenerate every figure and every number of the report.

Final project "Stochastic Gradient Methods in Theory and Practice" (Menglin Wu,
MATH-GA.2043 / CSCI-GA.2112 Scientific Computing, Fall 2026).

Usage (from the top level of the repository):

    python RUNME.py

Output
------
figures/fig1_fixed_stepsize.pdf         Figure 1
figures/fig2_diminishing_stepsize.pdf   Figure 2 (plot)
results/fig2_table.csv                  Figure 2 (table next to the plot)
figures/fig3_warm_start.pdf             Figure 3
figures/fig4_conditioning.pdf           Figure 4
results/table1_minibatch.csv            Table 1
results/exp5_conditioning.csv           factors quoted in the text of Experiment 5
results/table2_cost.csv                 Table 2
results/numbers.json                    all numbers, including those quoted in the text

All random number generators are seeded.  Only the running times (Tables 1 and 2)
change from run to run.
"""

import os

# One BLAS thread, so that the timings are comparable.  Must be set before NumPy is imported.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import csv
import json
import platform
import time
import warnings

import matplotlib
import numpy as np

# NumPy 2 on Apple silicon (Accelerate BLAS) emits spurious "encountered in matmul"
# warnings for valid products.  Only these messages are silenced.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

from src import experiments, plotstyle

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")


def to_builtin(obj):
    """Convert NumPy arrays and scalars to Python objects (for ``json.dump``)."""
    return obj.tolist()


def write_table(name, rows):
    """Print a table and write it to ``results/<name>.csv``.

    Parameters
    ----------
    name : str
        File name without extension.
    rows : list of dict
        Rows of the table; all rows have the same keys, which become the header.
    """
    with open(os.path.join(RES_DIR, name + ".csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = [list(rows[0])] + [[f"{v:.6g}" if isinstance(v, float) else str(v)
                                for v in row.values()] for row in rows]
    widths = [max(len(line[j]) for line in cells) for j in range(len(cells[0]))]
    print(f"  {name}:")
    for line in cells:
        print("    " + "  ".join(cell.rjust(width) for cell, width in zip(line, widths)))


def main():
    """Run the six experiments in order and write the figures, tables and numbers."""
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    plotstyle.apply_style()
    t_start = time.time()

    problem, w1 = experiments.setup_problem()
    numbers = {
        "environment": {"platform": platform.platform(), "processor": platform.processor(),
                        "python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__, "blas_threads": 1},
        "problem": experiments.describe_problem(problem, w1),
    }

    steps = [  # name, title, function and its arguments, name of the table file
        ("experiment1", "fixed stepsize", experiments.run_experiment_1,
         (problem, w1, FIG_DIR), None),
        ("experiment2", "diminishing stepsizes", experiments.run_experiment_2,
         (problem, w1, FIG_DIR), "fig2_table"),
        ("experiment3", "warm start", experiments.run_experiment_3,
         (problem, w1, FIG_DIR), None),
        ("experiment4", "mini-batching", experiments.run_experiment_4,
         (problem, w1), "table1_minibatch"),
        ("experiment5", "conditioning", experiments.run_experiment_5,
         (problem, w1, FIG_DIR), "exp5_conditioning"),
        ("experiment6", "sample size and running time", experiments.run_experiment_6,
         (w1,), "table2_cost"),
    ]
    for name, title, func, args, table in steps:
        print(f"[{name}] {title} ...", flush=True)
        t0 = time.time()
        numbers[name] = func(*args)
        if table is not None:
            write_table(table, numbers[name]["table"])
        print(f"[{name}] done in {time.time() - t0:.1f} s", flush=True)

    with open(os.path.join(RES_DIR, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=2, allow_nan=False, default=to_builtin)
    print(f"Figures written to {FIG_DIR}")
    print(f"Tables and numbers written to {RES_DIR}")
    print(f"Total run time: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
