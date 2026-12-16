"""RUNME.py -- regenerate every figure and every number of the report.

Final project "Stochastic gradient methods in theory and practice" (Menglin Wu, MATH-GA.2043 /
CSCI-GA.2112 Scientific Computing, Fall 2026).

Usage (from the top level of the repository):

    python3 RUNME.py

Output
------
figures/fig1_fixed_stepsize.pdf          Figure 1 of the report
figures/fig2_diminishing_stepsize.pdf    Figure 2
figures/fig3_initial_point.pdf           Figure 3
figures/fig4_minibatch.pdf               Figure 4
figures/fig5_cost.pdf                    Figure 5
figures/fig6_conditioning.pdf            Figure 6
results/numbers.json                     every number quoted in the text

All random number generators are seeded, so repeated runs on the same machine
give identical figures and numbers.  The run takes a few minutes (see README).
"""

import json
import os
import sys
import time
import warnings

import numpy as np

# NumPy 2.0 on Apple silicon (Accelerate BLAS) emits spurious "divide by zero /
# overflow / invalid value encountered in matmul" warnings for well-defined
# products; the results are correct.  Only these messages are silenced.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src import experiments, plotstyle  # noqa: E402  (import after the path is set)

FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")


def sanitize_numbers(obj):
    """Make a nested structure of results serializable as strict JSON.

    Parameters
    ----------
    obj : dict, list, number, str, bool or None
        Results returned by the experiments (may contain NumPy scalars and
        non-finite floats).

    Returns
    -------
    The same structure with NumPy scalars converted to Python numbers and
    non-finite floats replaced by None.
    """
    if isinstance(obj, dict):
        return {str(k): sanitize_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_numbers(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def main():
    """Run the experiments in order and write the figures and numbers."""
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    plotstyle.apply_style()
    numbers = {}
    t_start = time.time()

    def run(name, title, func, *args):
        """Run one experiment, report its run time, and store its numbers."""
        print(f"[{name}] {title} ...", flush=True)
        t0 = time.time()
        numbers[name] = func(*args)
        print(f"[{name}] done in {time.time() - t0:.1f} s", flush=True)

    print("Setting up the logistic regression problem (Newton's method) ...", flush=True)
    problem, w1 = experiments.setup_problem()
    for k, g in enumerate(problem.solve()):
        print(f"    Newton iteration {k}: ||grad F|| = {g:.3e}")

    run("experiment1", "fixed step size", experiments.run_experiment_1, problem, w1, FIG_DIR)
    run("experiment2", "diminishing step sizes", experiments.run_experiment_2, problem, w1, FIG_DIR)
    run("experiment3", "role of the initial point", experiments.run_experiment_3, problem, w1, FIG_DIR)
    run("experiment4", "mini-batching", experiments.run_experiment_4, problem, w1, FIG_DIR)
    run("experiment5", "cost of SG and of the batch gradient method", experiments.run_experiment_5, w1, FIG_DIR)
    run("experiment6", "dependence on the conditioning", experiments.run_experiment_6, problem, w1, FIG_DIR)

    with open(os.path.join(RES_DIR, "numbers.json"), "w") as fh:
        json.dump(sanitize_numbers(numbers), fh, indent=2)
    print(f"All figures written to {FIG_DIR}")
    print(f"All numbers written to {RES_DIR}")
    print(f"Total run time: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
