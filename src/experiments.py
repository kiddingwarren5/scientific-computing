"""The six numerical experiments of the report, numbered as in the report.

Every function ``run_experiment_k`` runs one experiment, writes its figure (if it
has one) into the given output directory, and returns a dictionary with the
numbers that are quoted in the report.  ``RUNME.py`` calls the functions in order.

Experiments
-----------
1. Fixed stepsize and the noise floor (Theorem 1)          -> Figure 1
2. Diminishing stepsizes and the choice of beta (Theorem 2) -> Figure 2
3. Warm start from a distant and from a close start         -> Figure 3
4. Mini-batching at an equal number of sample gradients     -> Table 1
5. Conditioning: changing c alone and L alone, no penalty   -> Figure 4
6. Sample size, gradient counts and running time            -> Table 2

Unless stated otherwise, gaps are means over 20 independent runs.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np

from . import plotstyle
from .logreg import LogisticRegression, make_problem, sigmoid
from .plotstyle import COLORS, INK_MUTED, TEXT_WIDTH, get_series_style, set_panel_title
from .sgd import average_stationary_gap, make_record_schedule, run_gd, run_sgd

N_RUNS = 20          # independent SG runs behind every reported mean gap
TIMING_REPEATS = 3   # repetitions of every timing; the median is reported

# Larger sans-serif fonts, used by Figures 2 to 4.
SANS_STYLE = {"font.family": "sans-serif", "mathtext.fontset": "dejavusans", "font.size": 9,
              "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
              "legend.fontsize": 8, "lines.markersize": 5}


# ----------------------------------------------------------------- utilities
def pick_log_marks(x, n=7):
    """Indices of about ``n`` points of ``x`` that are evenly spaced on a log axis.

    Parameters
    ----------
    x : numpy.ndarray
        Increasing positive abscissae of a curve.
    n : int
        Desired number of markers.

    Returns
    -------
    list of int
        Indices into ``x`` at which markers are drawn.
    """
    targets = np.logspace(np.log10(x[0] * 1.5), np.log10(x[-1]), n)
    return sorted(set(int(i) for i in np.clip(np.searchsorted(x, targets), 0, len(x) - 1)))


def make_log_grid(k_max, n_points):
    """Sorted unique integers between 1 and ``k_max``, evenly spaced on a log axis."""
    return np.unique(np.rint(np.geomspace(1, k_max, n_points)).astype(int))


def fit_loglog_slope(k, gaps):
    """Slope of the least-squares line through (log k, log gap)."""
    return float(np.polyfit(np.log(k), np.log(gaps), 1)[0])


def make_schedule(problem, beta):
    """Diminishing stepsize alpha_k = beta / (gamma + k) with alpha_1 = 1/L.

    Parameters
    ----------
    problem : LogisticRegression
    beta : float

    Returns
    -------
    stepsize : callable
        The function k -> beta / (gamma + k).
    gamma : float
        The value beta * L - 1, which makes the first step equal to 1/L.
    """
    gamma = beta * problem.L - 1.0
    return (lambda k: beta / (gamma + k)), float(gamma)


def compute_mean_gap(problem, w1, stepsize, record, seed, batch=1):
    """Mean gap E[F(w_k) - F*] over ``N_RUNS`` runs at the iterations in ``record``."""
    _, gaps = run_sgd(problem, w1, stepsize, int(record[-1]), batch=batch,
                      n_runs=N_RUNS, seed=seed, record=record)
    return gaps.mean(axis=1)


def time_updates(problem, w1, stepsize, n_updates, batch=None):
    """Median running time of one trajectory with a given number of updates.

    The time includes drawing the samples and creating the stepsizes.  It
    excludes evaluating the risk, data generation and the reference solution.

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Starting point.
    stepsize : float or callable
        See ``run_sgd``; must be a float for full gradient descent.
    n_updates : int
        Number of updates of the trajectory.
    batch : int or None
        Batch size, or None for full gradient descent.

    Returns
    -------
    float
        Median over ``TIMING_REPEATS`` repetitions, in milliseconds.
    """
    def run_once(count, seed):
        w = w1.copy()
        start = time.perf_counter_ns()
        if batch is None:
            for _ in range(count):
                w -= stepsize * problem.grad(w)
        else:
            run_sgd(problem, w, stepsize, count + 1, batch=batch, n_runs=1, seed=seed, record=[])
        return (time.perf_counter_ns() - start) / 1e6

    run_once(min(n_updates, 5 if batch is None else 100), 42)            # warm-up
    return float(np.median([run_once(n_updates, 1000 + r) for r in range(TIMING_REPEATS)]))


def setup_problem():
    """Create the baseline problem and the baseline starting point.

    Returns
    -------
    problem : LogisticRegression
        The synthetic problem (n = 2000, d = 20, lam = 0.01), already solved.
    w1 : numpy.ndarray, shape (d,)
        Starting point: a random vector of norm 3.
    """
    problem = make_problem(n=2000, d=20, lam=0.01, seed=0)
    rng = np.random.default_rng(1)
    w1 = rng.standard_normal(problem.d)
    w1 *= 3.0 / np.linalg.norm(w1)
    return problem, w1


def describe_problem(problem, w1):
    """Constants of the baseline problem (Section 3 of the report)."""
    newton_history = problem.solve()
    return {
        "n": problem.n, "d": problem.d, "lambda": problem.lam,
        "L": problem.L, "c": problem.c, "L_over_c": problem.L / problem.c,
        "M": problem.M_global, "F_star": problem.F_star,
        "newton_steps": len(newton_history) - 1,
        "norm_w1": np.linalg.norm(w1), "e1": problem.loss(w1) - problem.F_star,
    }


def compute_local_model(problem, beta, alpha):
    """Local quadratic model at the minimizer (Experiments 1 and 2).

    h_j are the eigenvalues of the Hessian at w*, and v_j are the variances of
    the sample gradients at w* along the eigenvectors.

    Parameters
    ----------
    problem : LogisticRegression
    beta : float
        Constant of the diminishing stepsize beta / (gamma + k).
    alpha : float
        Fixed stepsize.

    Returns
    -------
    dict
        ``V_star`` (total variance), ``floor`` (alpha V_* / 4) and ``nu_local``.
    """
    h, U = np.linalg.eigh(problem.hessian(problem.w_star))
    X, y, w = problem.X, problem.y, problem.w_star
    sample_grads = (-y * sigmoid(-y * (X @ w)))[:, None] * X + problem.lam * w
    v = np.var(sample_grads @ U, axis=0)
    return {"V_star": v.sum(), "floor": alpha * v.sum() / 4.0,
            "nu_local": np.sum(beta ** 2 * h * v / (2.0 * (2.0 * beta * h - 1.0)))}


# ---------------------------------------------------------------- experiment 1
def run_experiment_1(problem, w1, fig_dir):
    """Fixed stepsize: measured noise floor versus the floor of Theorem 1.

    The stepsizes are 1/(4L), 1/(8L), ..., 1/(256L), with 120,000 iterations
    each.  Writes ``fig1_fixed_stepsize.pdf``.

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Starting point.
    fig_dir : str
        Output directory of the figure.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    L, c, M = problem.L, problem.c, problem.M_global
    n_iter = 120_000
    factors = [4 * 2 ** j for j in range(7)]                 # alpha = 1 / (factor * L)
    alphas = np.array([1.0 / (f * L) for f in factors])
    curves, floors = {}, []
    for j, alpha in enumerate(alphas):
        iters, gaps = run_sgd(problem, w1, alpha, n_iter, n_runs=N_RUNS, seed=100 + j)
        curves[factors[j]] = (iters, gaps.mean(axis=1))
        floors.append(average_stationary_gap(iters, gaps))   # mean over the second half
    floors = np.array(floors)
    bound = alphas * L * M / (2.0 * c)                       # floor of Theorem 1
    local = compute_local_model(problem, 2.0 / c, alphas[-1])

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
    ax = axes[0]
    for i, f in enumerate([4, 16, 64, 256]):
        iters, mean_gap = curves[f]
        ax.loglog(iters, mean_gap, markevery=pick_log_marks(iters), label=rf"$\alpha = 1/({f}L)$",
                  **get_series_style(i))
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(a)", "Fixed stepsize, progress and then a floor")
    ax.set_xlim(1, n_iter)
    ax.legend(loc="lower left")

    ax = axes[1]
    ax.loglog(alphas, bound, color=INK_MUTED, linestyle="--", marker="",
              label=r"bound $\alpha L M/(2c)$ (Thm. 1)")
    ax.loglog(alphas, floors, linestyle="", marker="o", color=COLORS[0], markersize=5.5,
              label="measured noise floor")
    ax.set_xlabel(r"stepsize $\alpha$")
    ax.set_ylabel(r"stationary $\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(b)", "Floor is proportional to the stepsize")
    ax.set_ylim(5e-4, 2e4)
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=2.0)
    plotstyle.save_figure(fig, os.path.join(fig_dir, "fig1_fixed_stepsize.pdf"))

    return {
        "alpha_times_L": [1.0 / f for f in factors],
        "floor_measured": floors, "floor_theorem_1": bound,
        "theorem_over_measured": bound / floors,
        "slope_four_smallest_steps": fit_loglog_slope(alphas[3:], floors[3:]),
        "V_star": local["V_star"], "M_over_V_star": M / local["V_star"],
        "floor_local_model_smallest_step": local["floor"],
        "theorem_over_local_model": bound[-1] / local["floor"],
    }


# ---------------------------------------------------------------- experiment 2
def run_experiment_2(problem, w1, fig_dir):
    """Diminishing stepsizes beta/(gamma+k) with alpha_1 = 1/L (Theorem 2).

    Compares beta c = 20, 2, 0.2 and 0.02 over 300,000 iterations.  Writes
    ``fig2_diminishing_stepsize.pdf``; the returned ``table`` is the table next
    to the plot.  Parameters and return value as in ``run_experiment_1``.
    """
    L, c, M = problem.L, problem.c, problem.M_global
    n_iter = 300_000
    plot_k = make_log_grid(n_iter, 200)
    schedule = make_record_schedule(n_iter)
    fit_k = schedule[schedule >= n_iter // 10]               # last decade, for the fits
    record = np.union1d(plot_k, fit_k)

    curves, table = {}, []
    for bc, seed in [(20.0, 200), (2.0, 200), (0.2, 201), (0.02, 202)]:
        stepsize, gamma = make_schedule(problem, bc / c)
        mean_gap = compute_mean_gap(problem, w1, stepsize, record, seed)
        curves[bc] = mean_gap[np.searchsorted(record, plot_k)]
        tail = mean_gap[np.searchsorted(record, fit_k)]
        table.append({"beta_c": bc, "gamma": gamma, "late_slope": fit_loglog_slope(fit_k, tail),
                      "final_gap": mean_gap[-1]})
        if bc == 2.0:                                        # constant of the 1/k law
            nu_measured = np.mean((gamma + fit_k) * tail)
            gamma_2 = gamma

    # ------------------------------------------------------------------ figure
    with plt.rc_context(SANS_STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 2.14))
        fig.subplots_adjust(left=0.188, right=0.988, bottom=0.20, top=0.90)
        ax.plot(plot_k, curves[20.0], color="#863DA1", lw=1.35, marker="D", markersize=4.2,
                markevery=18, label=r"$\beta c=20$")
        for i, bc in enumerate([2.0, 0.2, 0.02]):
            ax.plot(plot_k, curves[bc], label=rf"$\beta c={bc:g}$", markevery=18,
                    **get_series_style(i))
        ax.set(xscale="log", yscale="log", xlabel="Iteration $k$", ylabel="Mean gap",
               title="Gap under diminishing stepsizes")
        ax.tick_params(which="minor", length=1.4)
        ax.legend(loc="lower left", fontsize=7.5, labelspacing=0.27, borderpad=0.25)
        plotstyle.save_figure(fig, os.path.join(fig_dir, "fig2_diminishing_stepsize.pdf"))

    beta = 2.0 / c
    return {
        "table": table,
        "nu_noise_term": beta ** 2 * L * M / (2.0 * (beta * c - 1.0)),
        "nu_initial_term": (gamma_2 + 1.0) * (problem.loss(w1) - problem.F_star),
        "nu_measured": nu_measured,
        "nu_local_model": compute_local_model(problem, beta, 1.0 / L)["nu_local"],
    }


# ---------------------------------------------------------------- experiment 3
def find_scale_for_gap(problem, w, target):
    """Scale s with F(s w) - F* = target, found by bisection along the ray through w."""
    def gap(scale):
        return float(problem.loss(scale * w) - problem.F_star)

    lo, hi = 0.0, 1.0
    while gap(hi) < target:                                  # bracket the target
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def run_experiment_3(problem, w1, fig_dir):
    """Warm start: 1,000 fixed steps 1/L, then the diminishing schedule.

    The warm start is compared with the diminishing schedule used from the start
    and with fixed steps throughout, from a distant start (gap 45,000) and from
    the baseline start.  All plans share the same sample draws.  Writes
    ``fig3_warm_start.pdf``.  Parameters and return value as in
    ``run_experiment_1``.
    """
    n_fixed = 1000
    updates = np.unique(np.r_[np.arange(0, 5001, 20), 10000, make_log_grid(10000, 150)])
    diminishing, gamma = make_schedule(problem, 2.0 / problem.c)
    plans = {"fixed": 1.0 / problem.L, "direct": diminishing,
             "warm": lambda k: diminishing(np.maximum(1, k - n_fixed))}
    starts = {"far": find_scale_for_gap(problem, w1, 45000.0) * w1, "near": w1}

    curves, out = {}, {}
    for name, start in starts.items():
        curves[name] = {plan: compute_mean_gap(problem, start, stepsize, updates + 1, 301)
                        for plan, stepsize in plans.items()}
        e1 = problem.loss(start) - problem.F_star
        late_fixed = (updates >= 500) & (updates <= n_fixed)
        out[name] = {
            "e1": e1, "nu_initial_term": (gamma + 1.0) * e1,
            "gap_at_3000_updates": {p: g[updates == 3000][0] for p, g in curves[name].items()},
            "mean_gap_updates_500_to_1000_fixed": curves[name]["fixed"][late_fixed].mean(),
        }

    # ------------------------------------------------------------------ figure
    labels = {"fixed": "Fixed throughout", "direct": "Diminishing from the start",
              "warm": "Warm start (1,000 fixed steps)"}
    with plt.rc_context(SANS_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.55, 2.56))
        fig.subplots_adjust(left=0.087, right=0.979, top=0.775, bottom=0.18, wspace=0.28)
        shown = (updates <= 5000) & (updates % 20 == 0)
        titles = {"far": r"Distant start, $e_1=45{,}000$",
                  "near": r"Baseline start, $e_1\approx0.887$"}
        for ax, name, ylim in zip(axes, ("far", "near"), ((0.009, 1.1e5), (0.009, 2.2))):
            ax.set_title(titles[name])
            ax.axvline(n_fixed, color=INK_MUTED, ls=":", lw=1)
            for i, (plan, label) in enumerate(labels.items()):
                # Up to update 1,000 the warm start is identical to the fixed steps.
                keep = shown & (updates >= n_fixed) if plan == "warm" else shown
                ax.plot(updates[keep], curves[name][plan][keep], label=label, color=COLORS[i],
                        lw=[1, 1.25, 1.3][i], ls=["-", "--", "-"][i], marker=["o", "s", "^"][i],
                        markevery=25, markersize=4.2)
            ax.set(xlim=(0, 5000), ylim=ylim, yscale="log", xlabel="Total updates",
                   ylabel="Mean gap")
            ax.set_xticks(np.arange(0, 5001, 1000))
            ax.tick_params(axis="both", which="major", pad=2)
        axes[0].set_yticks([1e-2, 1, 100, 10000])
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                   frameon=False, fontsize=8.5, handlelength=2.25, columnspacing=1.7)
        plotstyle.save_figure(fig, os.path.join(fig_dir, "fig3_warm_start.pdf"))
    return out


# ---------------------------------------------------------------- experiment 4
def run_experiment_4(problem, w1):
    """Mini-batching with 120,000 sample gradients per run and step b/(64L).

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Starting point.

    Returns
    -------
    dict
        ``table`` holds the rows of Table 1.  The mean gap is the average over
        the second half of each run.
    """
    n_gradients = 120_000
    table = []
    for i, b in enumerate([1, 8, 64]):
        stepsize, n_updates = b / (64.0 * problem.L), n_gradients // b
        iters, gaps = run_sgd(problem, w1, stepsize, n_updates + 1, batch=b, n_runs=N_RUNS,
                              seed=410 + i)
        table.append({"batch": b, "updates": n_updates,
                      "mean_gap": average_stationary_gap(iters, gaps),
                      "time_ms": time_updates(problem, w1, stepsize, n_updates, b)})
    return {"table": table}


# ---------------------------------------------------------------- experiment 5
def stretch_top_direction(X, factor):
    """Multiply the largest eigenvalue of X^T X by ``factor`` at constant trace.

    The other directions are rescaled so that the trace, and with it the
    variance bound M, does not change.
    """
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    share = s[0] ** 2 / (s @ s)                              # top eigenvalue / trace
    top = np.outer(X @ Vt[0], Vt[0])
    return np.sqrt(factor) * top + np.sqrt((1 - factor * share) / (1 - share)) * (X - top)


def run_experiment_5(problem, w1, fig_dir):
    """Conditioning: change c alone, then L alone, then remove the penalty.

    All runs use beta = 2/c, alpha_1 = 1/L, the same w_1 and the same sample
    draws.  Writes ``fig4_conditioning.pdf``; ``table`` holds the factors
    quoted in the text.  Parameters and return value as in ``run_experiment_1``.
    """
    n_iter = 300_000
    record = make_log_grid(n_iter, 220) + 1
    late = record >= n_iter // 10
    cases = [("c", lam, problem.X) for lam in (1.0, 0.1, 0.01, 0.001)]
    cases += [("L", 0.01, stretch_top_direction(problem.X, f)) for f in (1.0, 1.5, 2.0, 2.5)]
    curves = []
    for changed, lam, X in cases:
        prob = LogisticRegression(X, problem.y, lam)
        prob.solve()
        stepsize, gamma = make_schedule(prob, 2.0 / prob.c)
        gaps = compute_mean_gap(prob, w1, stepsize, record, 653)
        noise_term = 2.0 * prob.L * prob.M_global / prob.c ** 2
        initial_term = (gamma + 1.0) * (prob.loss(w1) - prob.F_star)
        curves.append({"changed": changed, "c": prob.c, "L": prob.L, "gaps": gaps,
                       "nu_theorem_2": max(noise_term, initial_term),
                       "nu_measured": np.mean((gamma + record[late]) * gaps[late]),
                       "slope": fit_loglog_slope(record[late], gaps[late])})
    vary_c, vary_L = curves[:4], curves[4:]

    def ratios(rows, key):
        """Factors by which ``key`` grows from one row to the next."""
        return [b[key] / a[key] for a, b in zip(rows[:-1], rows[1:])]

    slopes = [r["slope"] for r in curves]
    table = [
        {"quantity": "slope", "theorem_2": "-1",
         "measured": f"{max(slopes):.2f} to {min(slopes):.2f}"},
        {"quantity": "constant, baseline", "theorem_2": f"{vary_c[2]['nu_theorem_2']:.0f}",
         "measured": f"{vary_c[2]['nu_measured']:.1f}"},
    ]
    for label, factors in (
            ("factor when c is divided by 10",
             (ratios(vary_c, "nu_theorem_2"), ratios(vary_c, "nu_measured"))),
            ("factor when L is multiplied by 2.5",
             [[vary_L[-1][key] / vary_L[0][key]] for key in ("nu_theorem_2", "nu_measured")])):
        text = [f"{min(f):.2f}" + (f" to {max(f):.2f}" if len(f) > 1 else "") for f in factors]
        table.append({"quantity": label, "theorem_2": text[0], "measured": text[1]})

    # Without the penalty there is no global c: keep the schedule of lam = 0.001.
    n_long = 1_000_000
    prob = LogisticRegression(problem.X, problem.y, 0.001)
    stepsize, _ = make_schedule(prob, 2.0 / prob.c)
    no_penalty = []
    for lam in (0.001, 0.0):
        prob = LogisticRegression(problem.X, problem.y, lam)
        prob.solve()
        h = np.linalg.eigvalsh(prob.hessian(prob.w_star))
        gaps = compute_mean_gap(prob, w1, stepsize, np.append(record, n_long + 1), 653)
        no_penalty.append({"lambda": lam, "local_condition_number": h[-1] / h[0],
                           "gap_after_1e6_updates": gaps[-1]})
    gaps_no_penalty = gaps[:-1]                              # lam = 0, drawn in Figure 4

    # ------------------------------------------------------------------ figure
    with plt.rc_context(SANS_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.3, 1.98), sharey=True)
        fig.subplots_adjust(wspace=0.07, left=0.09, right=0.985, bottom=0.215, top=0.895)
        axes[0].set_title(r"Varying $c=\lambda$ on fixed data")
        axes[1].set_title("Varying $L$ at fixed $c$ and $M$")
        for ax, rows in zip(axes, (vary_c, vary_L)):
            for i, r in enumerate(rows):
                label = f"$c={r['c']:g}$" if r["changed"] == "c" else f"$L={r['L']:.2f}$"
                ax.plot(record, r["gaps"], label=label, markevery=22, **get_series_style(i))
            if rows is vary_c:
                ax.plot(record, gaps_no_penalty, label="$c=0$", markevery=(11, 22),
                        **get_series_style(4))
            ax.set(xscale="log", yscale="log", xlabel="Iteration $k$", xlim=(1, 4e5),
                   ylim=(2e-6, 6))
            ax.set_yticks([1e-5, 1e-3, 1e-1])
            ax.legend(loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.6,
                      labelspacing=0.2, borderpad=0.3)
        axes[0].set_ylabel("Measured mean gap")
        plotstyle.save_figure(fig, os.path.join(fig_dir, "fig4_conditioning.pdf"))

    return {"table": table,
            "curves": [{k: v for k, v in r.items() if k != "gaps"} for r in curves],
            "no_penalty": no_penalty}


# ---------------------------------------------------------------- experiment 6
def run_experiment_6(w1):
    """Sample gradients and running time to reach a mean gap of 1e-3.

    Full GD with step 1/L, simple SG and mini-batch SG (b = 64), both with
    beta = 2/c and alpha_1 = 1/L, on 2,000 and on 200,000 samples.  The smaller
    data set is the first 2,000 rows of the larger one.  GD is checked after
    every update, SG on a logarithmic grid with a spacing of about 4.7 percent.

    Parameters
    ----------
    w1 : numpy.ndarray
        Starting point.

    Returns
    -------
    dict
        ``table`` holds the rows of Table 2.
    """
    eps = 1e-3
    data = make_problem(n=200_000)
    grid = make_log_grid(1_000_000, 300)                     # checkpoints (update counts)
    table = []
    for n, seed in [(2000, 501), (200_000, 503)]:
        prob = LogisticRegression(data.X[:n], data.y[:n], 0.01)
        prob.solve()
        diminishing, _ = make_schedule(prob, 2.0 / prob.c)
        for method, batch, stepsize, max_updates in [
                ("Full GD", None, 1.0 / prob.L, None),
                ("Simple SG", 1, diminishing, 200_000),
                ("Mini-batch SG (b=64)", 64, diminishing, 10_000)]:
            if batch is None:
                gaps = run_gd(prob, w1, stepsize, 5000, tol=eps)
                updates = np.arange(len(gaps))
            else:
                updates = np.r_[0, grid[grid <= max_updates]]
                gaps = compute_mean_gap(prob, w1, stepsize, updates + 1, seed, batch)
            reached = np.flatnonzero(gaps <= eps)
            if not len(reached):
                raise RuntimeError(f"{method} did not reach the gap {eps} for n = {n}")
            n_updates = int(updates[reached[0]])
            table.append({"n": n, "method": method, "updates": n_updates,
                          "sample_gradients": n_updates * (batch or n),
                          "mean_gap": gaps[reached[0]],
                          "time_ms": time_updates(prob, w1, stepsize, n_updates, batch)})
    return {"target_gap": eps, "table": table}
