# Stochastic gradient methods in theory and practice

**Author:** Menglin Wu

Final project for MATH-GA.2043 / CSCI-GA.2112 *Scientific Computing* (New York University, Fall 2026).
The report is `report/project_MenglinWu.pdf`.

## Presentation experiments

Run `python -B RUN_PRESENTATION.py` from this directory with the report's
`results/numbers.json` present. The command writes separate presentation results
and five vector plots in `figures/talk_*.pdf`. Optional arguments `cost`, `sweeps`,
`curves` and `plots` rerun one stage. The report keeps its original figure numbers.
The talk covers the beta sweep in Experiment 2, conditioning in 5 and cost in 6.

- `results/presentation_sweeps.json` contains paired starts and stepsizes, the
  fixed-work batch comparison, local noise diagnostics and the conditioning tests.
  Both warm-start stages count toward total updates. The feature sweep increases
  the top eigenvalue of X'X/n while rescaling the other directions to hold its
  trace M constant. Labels and ridge strength stay fixed. At zero penalty the SG
  control reuses the entire schedule from 0.001.
- `results/presentation_conditioning.json` contains the full SG curves of the
  conditioning slide (stage `curves`, 300,000 updates, 20 runs). One group changes
  the ridge penalty c alone and the other the top eigenvalue (L) alone, with the
  same starting point and sample draws. Slopes and the measured constant, the
  mean of (gamma + k) e_k, use the recorded iterations from 30,000 on. The
  `plots` stage draws `figures/talk_conditioning.pdf` from this file.
- `results/presentation_cost.csv` gives the first recorded update count T with mean
  gap at most epsilon, the preceding checkpoint, gradient count and median ms.
  Check GD after each update. For both SG methods use the same logarithmic grid
  (about 4.7 percent spacing) and average 20 independent trajectories. Each
  sample size uses a prefix of the same 200,000-row dataset. Recompute the
  reference optimum and L at each size. Full GD uses 1/L. Both stochastic
  methods use beta = 2/c and gamma = beta L - 1 and sample with replacement.
- `results/presentation_cost.json` also contains individual timings and environment
  information. Replay each T-update budget on one trajectory three times with
  single-thread BLAS after warm-up. Include stochastic sampling and schedule
  creation. Exclude full loss checks, Newton solves, data generation and plotting.
  Timings measure the cost of a fixed budget, not individual stopping times.
  Expect timings to vary. After repeating the measurements update any quoted
  times in the slides and notes before presenting.


## What this package does

The code tests the convergence theory of the stochastic gradient (SG) method of Bottou, Curtis and
Nocedal, *Optimization methods for large-scale machine learning*, SIAM Review 60 (2018), Section 4.
Everything is implemented from scratch in NumPy; no machine learning library is used.

All experiments run on an l2-regularized logistic regression problem whose constants (Lipschitz
constant `L`, strong convexity constant `c`, gradient noise level `M`) and exact minimizer (computed
with Newton's method) are known, so that the measured behaviour can be compared with the bounds of
Theorems 4.6 and 4.7 and with the remarks that follow them.

| Experiment | Question | Varied quantity |
|---|---|---|
| 1 | Fixed step size: is the noise floor proportional to the step size? | step size |
| 2 | Diminishing step sizes: is the rate O(1/k), and what happens if `beta` is too small? | `beta` |
| 3 | Role of the initial point: how long is a far starting point remembered? | starting point, initial step size |
| 4 | Mini-batching: does a larger batch save work? | batch size |
| 5 | Cost of SG and of the batch gradient method | number of samples `n` |
| 6 | Dependence on the conditioning | `beta`, condition number `L/c` |

Costs are counted in evaluations of the gradient of a single sample loss.

## Repository contents

| Path | Content |
|---|---|
| `RUNME.py` | Single script that regenerates every figure and number of the report |
| `src/logreg.py` | Logistic regression problem, its constants, and Newton's method |
| `src/sgd.py` | Stochastic gradient descent (single sample and mini-batch), the batch gradient method, and the cost of reaching a given accuracy |
| `src/experiments.py` | The six experiments (figures and numbers) |
| `src/plotstyle.py` | Shared Matplotlib style |
| `figures/`, `results/` | Output of `RUNME.py` (included so the report can be compiled without running the code) |
| `report/` | LaTeX source and PDF of the report |
| `proposal.md` | Project proposal (Homework 5) |
| `requirements.txt` | Python packages with version numbers |

## Dependencies

* Python 3.13.18
* NumPy 2.5.3
* Matplotlib 3.11.2

No other packages are needed (`requirements.txt` lists exactly these two). Compiling the report
additionally needs a LaTeX distribution (the PDF is included, so this is optional).

**Computing environment used for the included figures and numbers:** Linux virtual machine
(x86-64, kernel 6.18, 2 CPU cores), Python 3.13.18 with the package versions above.

## How to reproduce the results

```bash
# 1. get the code
git clone https://github.com/<username>/<repository>.git
cd <repository>

# 2. (recommended) create a clean environment and install the dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. regenerate all figures and numbers
python3 RUNME.py

# 4. (optional) recompile the report
cd report && latexmk -pdf project_MenglinWu.tex
```

`RUNME.py` must be run from the top level of the repository. It prints its progress and the run time
of each experiment. **Expected run time: about 2 to 3 minutes** in the environment described above
(132 s in the last run). About half of the time is spent in Experiment 5, which runs SG for one
million iterations on each of four problems, and about a fifth in Experiment 6.

All random number generators are seeded (`numpy.random.default_rng`), so two runs on the same
machine produce identical figures and numbers. On a different machine or BLAS library the last
digits of the stochastic results may differ because of floating-point rounding.

On Apple silicon, NumPy 2.0 prints spurious `RuntimeWarning: ... encountered in matmul` messages for
valid matrix products; `RUNME.py` silences exactly these messages.

## Output files and where they appear in the report

| File written by `RUNME.py` | In the report |
|---|---|
| `figures/fig1_fixed_stepsize.pdf` | Figure 1 (Experiment 1: fixed step size) |
| `figures/fig2_diminishing_stepsize.pdf` | Figure 2 (Experiment 2: diminishing step sizes) |
| `figures/fig3_initial_point.pdf` | Figure 3 (Experiment 3: role of the initial point) |
| `figures/fig4_minibatch.pdf` | Figure 4 (Experiment 4: mini-batching) |
| `figures/fig5_cost.pdf` | Figure 5 (Experiment 5: cost of SG and of the batch gradient method) |
| `figures/fig6_conditioning.pdf` | Figure 6 (Experiment 6: dependence on the conditioning) |
| `results/numbers.json` | Every number quoted in the text of the report, grouped by experiment |

## Data

No external data is needed. All data are synthetic and are generated by the code with fixed random
seeds. The default problem has n = 2000 samples in d = 20 dimensions with regularization parameter
0.01. Experiment 5 generates one data set of 200000 samples from the same distribution and uses its
first n samples for n = 200, 2000, 20000 and 200000. Experiment 6 reuses the data of the default
problem with the regularization parameters 1, 0.1, 0.01 and 0.001.
