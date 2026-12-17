# Stochastic Gradient Methods in Theory and Practice

**Author:** Menglin Wu

Final project for MATH-GA.2043 / CSCI-GA.2112 *Scientific Computing*, New York University, Fall 2026.

The code tests the convergence theory of the stochastic gradient (SG) method in Section 4 of
Bottou, Curtis and Nocedal, *Optimization methods for large-scale machine learning*, SIAM Review 60
(2018), 223-311. The test problem is ridge-regularized logistic regression. All constants in the
theorems can be computed for it, and Newton's method gives the minimum to machine precision, so
measured optimality gaps can be compared with the bounds.

## How to reproduce the results

You need Python 3.13 and Git. Run these commands from a terminal.

```bash
# 1. Get the code
git clone https://github.com/kiddingwarren5/scientific-computing.git
cd scientific-computing

# 2. Create a clean environment and activate it
python -m venv .venv
source .venv/bin/activate          # Linux, macOS
# .venv\Scripts\activate           # Windows

# 3. Install the required packages
pip install -r requirements.txt

# 4. Regenerate all figures, tables and numbers
python RUNME.py
```

Run `RUNME.py` from the top level of the repository. It takes no arguments, prints its progress and
the tables, and overwrites the files in `figures/` and `results/`. **It takes about 2 minutes** on the
computer described below. Experiments 5 and 6 take most of that time.

## Output files

| File written by `RUNME.py` | In the report |
|---|---|
| `figures/fig1_fixed_stepsize.pdf` | Figure 1 |
| `figures/fig2_diminishing_stepsize.pdf` | Figure 2, plot |
| `results/fig2_table.csv` | Figure 2, table next to the plot |
| `figures/fig3_warm_start.pdf` | Figure 3 |
| `figures/fig4_conditioning.pdf` | Figure 4 |
| `results/table1_minibatch.csv` | Table 1 |
| `results/exp5_conditioning.csv` | Factors quoted in the text of Experiment 5 |
| `results/table2_cost.csv` | Table 2 |
| `results/numbers.json` | All numbers above and those quoted in the text, grouped by experiment |

## What should match

* **Gaps, slopes, constants and gradient counts** use fixed random seeds. They should agree with the
  report to the digits shown there. The last digits in the files may differ on another machine because
  of floating-point rounding.
* **Running times** (the `time_ms` columns of Tables 1 and 2) are measurements. They change from run to
  run and from computer to computer, so they will not match the report exactly. Each one is the median
  of three repetitions with one BLAS thread. It excludes evaluating the risk.

## Software and computing environment

* Python 3.13.5
* NumPy 2.5.3
* Matplotlib 3.11.2

The included figures and results were computed on a Windows 11 desktop (x86-64, AMD processor) with
these versions. `results/numbers.json` records the environment of the last run. `requirements.txt`
lists the two packages, and pip installs their dependencies.

## Repository contents

| Path | Content |
|---|---|
| `RUNME.py` | Runs everything |
| `src/experiments.py` | The six experiments, numbered as in the report |
| `src/logreg.py` | Logistic regression problem, its constants, and Newton's method |
| `src/sgd.py` | SG (single sample and mini-batch) and full gradient descent |
| `src/plotstyle.py` | Shared Matplotlib style |
| `figures/`, `results/` | Output of `RUNME.py` |
| `requirements.txt` | Python packages with version numbers |

| Experiment | Question | Output |
|---|---|---|
| 1 | Is the noise floor of a fixed stepsize proportional to the stepsize? | Figure 1 |
| 2 | Do diminishing stepsizes give the rate 1/k, and what if `beta` is too small? | Figure 2 |
| 3 | When does a warm start with fixed steps help? | Figure 3 |
| 4 | Does a larger batch save gradients or time? | Table 1 |
| 5 | How do `c` and `L` change the convergence, and what if `c = 0`? | Figure 4 |
| 6 | When is SG faster than full gradient descent? | Table 2 |

## Data

There are no external data. `src/logreg.py` generates synthetic data with fixed seeds. The baseline
problem has 2,000 samples, 20 features and ridge parameter 0.01. Experiment 6 generates 200,000
samples and also uses the first 2,000 of them.
