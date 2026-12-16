"""The numerical experiments of the report.

Every function ``run_experiment_k`` runs one experiment, writes its figure into
the given output directory, and returns a dictionary of the numbers that are
quoted in the text of the report.  ``RUNME.py`` calls the functions in order
and stores the numbers in ``results/numbers.json``.

Experiments
-----------
1. Fixed step size: linear convergence to a noise floor (Theorem 4.6).
2. Diminishing step sizes: the O(1/k) rate and the role of beta (Theorem 4.7).
3. Role of the initial point: far starting point, warm start, initial step size.
4. Mini-batching: noise floor versus batch size, and work versus step size.
5. Cost of SG and of the batch gradient method for growing sample size n.
6. Dependence on the conditioning: choice of beta, and the constant of the 1/k law.

All costs are counted in evaluations of the gradient of a single sample loss.
"""

import math
import os

import numpy as np
import matplotlib.pyplot as plt

from . import plotstyle
from .logreg import LogisticRegression, make_problem
from .plotstyle import COLORS, INK, INK_MUTED, TEXT_WIDTH, get_series_style, set_panel_title
from .sgd import average_stationary_gap, find_cost, run_gd, run_sgd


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


def make_log_record(n_iter, n_points=200):
    """Logarithmically spaced iteration numbers 1 <= k <= n_iter at which a run is recorded.

    Parameters
    ----------
    n_iter : int
        Index of the last iterate.
    n_points : int
        Number of points before duplicates are removed.

    Returns
    -------
    numpy.ndarray of int
        Sorted unique iteration numbers; the last one is ``n_iter``.
    """
    return np.unique(np.round(np.logspace(0, np.log10(n_iter), n_points)).astype(int))


def setup_problem():
    """Create the default logistic regression problem and the default starting point.

    Returns
    -------
    problem : LogisticRegression
        The synthetic problem (n = 2000, d = 20, lam = 0.01), already solved.
    w1 : numpy.ndarray, shape (d,)
        Common starting point of the runs: a random vector of norm 3.
    """
    problem = make_problem(n=2000, d=20, lam=0.01, seed=0)
    rng = np.random.default_rng(1)
    w1 = rng.standard_normal(problem.d)
    w1 *= 3.0 / np.linalg.norm(w1)
    return problem, w1


def compute_nu(problem, beta, gamma, gap1):
    """Constant nu of Theorem 4.7 for an unbiased stochastic gradient (mu = 1).

    Parameters
    ----------
    problem : LogisticRegression
    beta, gamma : float
        Parameters of the step sizes alpha_k = beta / (gamma + k); beta c > 1.
    gap1 : float
        Initial optimality gap F(w_1) - F*.

    Returns
    -------
    noise_term, initial_term : float
        The two terms whose maximum is nu:  beta^2 L M / (2 (beta c - 1))  and
        (gamma + 1) (F(w_1) - F*).
    """
    noise_term = beta ** 2 * problem.L * problem.M_global / (2.0 * (beta * problem.c - 1.0))
    return float(noise_term), float((gamma + 1.0) * gap1)


# ---------------------------------------------------------------- experiment 1
def run_experiment_1(problem, w1, fig_dir):
    """Fixed step size (Theorem 4.6 of Bottou, Curtis and Nocedal).

    SGD is run with the step sizes alpha = 1/(4L) * 2^(-j), j = 0..6.  The
    measured stationary optimality gap ("noise floor") is compared with the
    bound alpha L M / (2 c) of the theorem.

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Starting point.
    fig_dir : str
        Directory for ``fig1_fixed_stepsize.pdf``.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    L, c = problem.L, problem.c
    newton_history = problem.solve()
    h_eigs = np.linalg.eigvalsh(problem.hessian(problem.w_star))
    gap1 = float(problem.loss(w1) - problem.F_star)

    n_iter, n_runs = 120_000, 20
    factors = [4 * 2 ** j for j in range(7)]                 # alpha = 1 / (factor * L)
    alphas = np.array([1.0 / (f * L) for f in factors])
    curves, floors = {}, []
    for j, alpha in enumerate(alphas):
        iters, gaps = run_sgd(problem, w1, alpha, n_iter, n_runs=n_runs, seed=100 + j)
        curves[factors[j]] = (iters, gaps.mean(axis=1))
        floors.append(average_stationary_gap(iters, gaps))
    floors = np.array(floors)
    bound = alphas * L * problem.M_global / (2.0 * c)        # Theorem 4.6 with mu = 1
    slope = float(np.polyfit(np.log(alphas[3:]), np.log(floors[3:]), 1)[0])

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
        "n": problem.n, "d": problem.d, "lam": problem.lam,
        "feature_covariance_eig_max": 4.0, "feature_covariance_eig_min": 4e-3,
        "w1_norm": float(np.linalg.norm(w1)),
        "L": float(L), "c": float(c), "kappa": float(L / c),
        "hess_eig_min": float(h_eigs[0]), "hess_eig_max": float(h_eigs[-1]),
        "newton_iterations": len(newton_history) - 1,
        "newton_grad_norms": [float(g) for g in newton_history],
        "F_star": float(problem.F_star),
        "initial_gap": gap1,
        "M_global": float(problem.M_global),
        "n_iter": n_iter, "n_runs": n_runs,
        "alpha_times_L": [1.0 / f for f in factors],
        "alphas": [float(a) for a in alphas],
        "floors": [float(f) for f in floors],
        "bound": [float(b) for b in bound],
        "bound_over_floor": [float(r) for r in bound / floors],
        "floor_slope_small_alpha": slope,
    }


# ---------------------------------------------------------------- experiment 2
def iterate_nemirovski_example(theta, n_steps):
    """Iterates of the one-dimensional example of Nemirovski et al. (2009).

    Deterministic gradient descent for f(x) = x^2 / 10 on [-1, 1] with step size
    theta / j at iteration j, started at x_1 = 1:
        x_{j+1} = x_j - (theta / j) f'(x_j) = (1 - theta / (5 j)) x_j .

    Parameters
    ----------
    theta : float
        Step size constant; theta = 1/c = 5 is the optimal choice (c = 1/5 is
        the strong convexity constant), theta = 1 corresponds to overestimating
        c by a factor of 5.
    n_steps : int
        Number of iterates to compute.

    Returns
    -------
    numpy.ndarray, shape (n_steps,)
        The iterates x_1, ..., x_{n_steps}.
    """
    j = np.arange(1, n_steps)
    return np.concatenate([[1.0], np.cumprod(1.0 - theta / (5.0 * j))])


def run_experiment_2(problem, w1, fig_dir):
    """Diminishing step sizes alpha_k = beta / (gamma + k) (Theorem 4.7).

    Panel (a): SGD on the logistic regression problem with beta = 2/c (allowed
    by the theorem, which needs beta > 1/c), beta = 0.2/c and beta = 0.02/c.
    Panel (b): the deterministic example of Nemirovski et al.

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Starting point.
    fig_dir : str
        Directory for ``fig2_diminishing_stepsize.pdf``.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    L, c = problem.L, problem.c
    n_iter, n_runs = 300_000, 20
    gap1 = float(problem.loss(w1) - problem.F_star)

    multiples = [2.0, 0.2, 0.02]                                 # beta = multiple / c
    curves, slopes, final = {}, {}, {}
    for i, mult in enumerate(multiples):
        beta = mult / c
        gamma = max(beta * L - 1.0, 0.0)                         # makes alpha_1 = 1/L
        iters, gaps = run_sgd(problem, w1, lambda k, b=beta, g=gamma: b / (g + k),
                              n_iter, n_runs=n_runs, seed=200 + i)
        mean_gap = gaps.mean(axis=1)
        curves[mult] = (iters, mean_gap, gamma)
        last_decade = iters >= n_iter / 10
        slopes[mult] = float(np.polyfit(np.log(iters[last_decade]),
                                        np.log(mean_gap[last_decade]), 1)[0])
        final[mult] = float(mean_gap[-1])
        if mult == 2.0:   # measured constant of the O(1/k) law: mean of gap * (gamma + k)
            nu_measured = float(np.mean(mean_gap[last_decade] * (gamma + iters[last_decade])))

    # Theorem 4.7 for beta = 2/c:  E[F(w_k) - F*] <= nu / (gamma + k)
    beta, gamma = 2.0 / c, 2.0 * L / c - 1.0
    nu = max(compute_nu(problem, beta, gamma, gap1))

    # Nemirovski example: iterate up to 10^7, closed form at 10^9
    n_nem = 10_000_000
    thetas = [1.0, 2.5, 4.0]
    nem = {theta: iterate_nemirovski_example(theta, n_nem) for theta in thetas}
    # Closed form x_j = Gamma(j - a) / (Gamma(1 - a) Gamma(j)) with a = theta/5 = 1/5, evaluated
    # with Gamma(j - a) / Gamma(j) = j^(-a) (1 + a (a + 1) / (2 j) + O(j^-2)); checked at j = 10^7.
    closed_form = lambda j: j ** (-0.2) * (1.0 + 0.2 * 1.2 / (2.0 * j)) / math.gamma(0.8)
    j_big = 1e9
    x_at_1e9 = closed_form(j_big)
    closed_form_check = abs(closed_form(float(n_nem)) / nem[1.0][-1] - 1.0)
    x_theta5 = iterate_nemirovski_example(5.0, 3)                # converges in one step

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
    ax = axes[0]
    k_line = np.logspace(0, np.log10(n_iter), 100)
    ax.loglog(k_line, nu / (gamma + k_line), color=INK_MUTED, linestyle="--")
    ax.text(2.5e3, 5e2, "bound of Thm. 2", fontsize=7, color=INK)
    labels = {2.0: r"$\beta = 2/c$", 0.2: r"$\beta = 0.2/c$", 0.02: r"$\beta = 0.02/c$"}
    for i, mult in enumerate(multiples):
        iters, mean_gap, _ = curves[mult]
        ax.loglog(iters, mean_gap, markevery=pick_log_marks(iters), label=labels[mult],
                  **get_series_style(i))
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(a)", r"Stepsize $\alpha_k = \beta/(\gamma+k)$")
    ax.set_xlim(1, n_iter)
    ax.set_ylim(1e-5, 3e3)
    ax.legend(loc="lower left")

    ax = axes[1]
    j = np.arange(1, n_nem + 1)
    pick = np.unique(np.round(np.logspace(0, 7, 400)).astype(int)) - 1   # thin out for plotting
    ax.loglog(j[pick], 0.8 * j[pick] ** (-0.2), color=INK_MUTED, linestyle="--",
              label=r"lower bound $0.8\,j^{-1/5}$")
    for i, theta in enumerate(thetas):
        ax.loglog(j[pick], nem[theta][pick], markevery=pick_log_marks(j[pick]),
                  label=rf"$\theta = {theta:g}$", **get_series_style(i))
    ax.text(0.04, 0.06, r"$\theta = 5 = 1/c$ gives $x_2 = 0$ in one step", transform=ax.transAxes,
            fontsize=7, color=INK)
    ax.set_xlabel("iteration $j$")
    ax.set_ylabel(r"distance to the solution $|x_j|$")
    set_panel_title(ax, "(b)", r"$f(x)=x^2/10$, stepsize $\theta/j$, no noise")
    ax.set_xlim(1, n_nem)
    ax.set_ylim(1e-6, 2)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42))
    fig.tight_layout(w_pad=2.0)
    plotstyle.save_figure(fig, os.path.join(fig_dir, "fig2_diminishing_stepsize.pdf"))

    return {
        "n_iter": n_iter, "n_runs": n_runs,
        "beta_times_c": multiples,
        "gamma": [float(curves[m][2]) for m in multiples],
        "slope_last_decade": [slopes[m] for m in multiples],
        "final_gap": [final[m] for m in multiples],
        "nu": float(nu),
        "nu_measured": nu_measured,
        "nu_over_nu_measured": float(nu / nu_measured),
        "nemirovski_x_at_1e7_theta1": float(nem[1.0][-1]),
        "nemirovski_x_at_1e9_theta1": float(x_at_1e9),
        "nemirovski_bound_at_1e9": float(0.8 * j_big ** (-0.2)),
        "nemirovski_closed_form_relative_error_at_1e7": float(closed_form_check),
        "nemirovski_slopes": [float(np.polyfit(np.log(j[pick][j[pick] >= 10 ** 4]),
                                               np.log(nem[t][pick][j[pick] >= 10 ** 4]), 1)[0])
                              for t in thetas],
        "nemirovski_theta5_x2": float(x_theta5[1]),
    }


# ---------------------------------------------------------------- experiment 3
def run_experiment_3(problem, w1, fig_dir):
    """Role of the initial point (remark after Theorem 4.7).

    All runs use beta = 2/c.  The reference run starts at the default point
    (norm 3).  Three runs start 1000 times farther away:
    "direct" uses the largest allowed initial step size alpha_1 = 1/L,
    "warm start" keeps the fixed step size 1/L for 1000 iterations and then
    starts the same diminishing step sizes, and "small initial step" uses
    alpha_1 = 1/(100 L).  Panel (a) shows the gaps, panel (b) the step sizes.

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Default starting point.
    fig_dir : str
        Directory for ``fig3_initial_point.pdf``.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    L, c = problem.L, problem.c
    beta = 2.0 / c
    gamma = beta * L - 1.0                      # alpha_1 = 1/L
    gamma_small = 100.0 * beta * L - 1.0        # alpha_1 = 1/(100 L)
    scale, k_warm = 1000.0, 1000
    w_far = scale * w1
    n_iter, n_runs = 300_000, 20
    record = make_log_record(n_iter)

    steps = {
        "direct": lambda k: beta / (gamma + k),
        "warm": lambda k: np.where(k <= k_warm, 1.0 / L,
                                   beta / (gamma + np.maximum(k - k_warm, 1))),
        "small": lambda k: beta / (gamma_small + k),
    }
    runs = [("near", w1, steps["direct"]), ("direct", w_far, steps["direct"]),
            ("warm", w_far, steps["warm"]), ("small", w_far, steps["small"])]
    curves = {}
    for i, (name, start, step) in enumerate(runs):
        iters, gaps = run_sgd(problem, start, step, n_iter, n_runs=n_runs, seed=300 + i,
                              record=record)
        curves[name] = gaps.mean(axis=1)

    gap_near = float(problem.loss(w1) - problem.F_star)
    gap_far = float(problem.loss(w_far) - problem.F_star)
    noise_term, initial_near = compute_nu(problem, beta, gamma, gap_near)
    _, initial_far = compute_nu(problem, beta, gamma, gap_far)

    def find_merge(name):
        """First recorded k after which the curve stays within a factor 2 of the reference."""
        ratio = curves[name] / curves["near"]
        bad = np.nonzero(ratio > 2.0)[0]
        if len(bad) == 0:
            return int(iters[0])
        return int(iters[bad[-1] + 1]) if bad[-1] + 1 < len(iters) else None

    checkpoints = [1_000, 10_000, 100_000, 300_000]
    at = {name: [float(curve[np.searchsorted(iters, k)]) for k in checkpoints]
          for name, curve in curves.items()}

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
    labels = {"near": r"near start, $\alpha_1 = 1/L$",
              "direct": r"far start, $\alpha_1 = 1/L$",
              "warm": "far start, warm start",
              "small": r"far start, $\alpha_1 = 1/(100L)$"}
    ax = axes[0]
    for i, name in enumerate(["near", "direct", "warm", "small"]):
        ax.loglog(iters, curves[name], markevery=pick_log_marks(iters), label=labels[name],
                  **get_series_style(i))
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(a)", "A far starting point is forgotten")
    ax.set_xlim(1, n_iter)
    ax.set_ylim(1e-8, 3e5)
    ax.legend(loc="lower left")

    ax = axes[1]
    k_line = np.unique(np.round(np.logspace(0, np.log10(n_iter), 400)).astype(int))
    for i, name in enumerate(["direct", "warm", "small"], start=1):
        ax.loglog(k_line, steps[name](k_line) * L, markevery=pick_log_marks(k_line),
                  label=labels[name].replace("far start, ", ""), **get_series_style(i))
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"stepsize $\alpha_k L$")
    set_panel_title(ax, "(b)", "Stepsizes of the three far runs")
    ax.set_xlim(1, n_iter)
    ax.legend(loc="lower left")
    fig.tight_layout(w_pad=2.0)
    plotstyle.save_figure(fig, os.path.join(fig_dir, "fig3_initial_point.pdf"))

    return {
        "n_iter": n_iter, "n_runs": n_runs, "beta_times_c": 2.0,
        "gamma": float(gamma), "gamma_small_initial_step": float(gamma_small),
        "far_start_scale": scale, "warm_start_iterations": k_warm,
        "initial_gap_near": gap_near, "initial_gap_far": gap_far,
        "nu_noise_term": noise_term,
        "nu_initial_term_near": initial_near, "nu_initial_term_far": initial_far,
        "checkpoints": checkpoints,
        "gap_at_checkpoints": at,
        "merge_iteration": {name: find_merge(name) for name in ["direct", "warm", "small"]},
    }


# ---------------------------------------------------------------- experiment 4
def run_experiment_4(problem, w1, fig_dir):
    """Mini-batching (Section 4.2 of Bottou, Curtis and Nocedal).

    Panel (a): fixed step size, batch sizes 1, 4, 16, 64; the noise floor is
    inversely proportional to the batch size.  Panel (b): the step size is scaled
    in proportion to the batch size and the gap is plotted against the number
    of sample gradient evaluations; the curves coincide until the scaled step
    size becomes too large.

    Parameters
    ----------
    problem : LogisticRegression
    w1 : numpy.ndarray
        Starting point.
    fig_dir : str
        Directory for ``fig4_minibatch.pdf``.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    L = problem.L
    h_max = float(np.linalg.eigvalsh(problem.hessian(problem.w_star))[-1])
    n_runs = 20

    # (a) fixed step size, varying batch size
    alpha_a, n_iter_a = 1.0 / (16.0 * L), 20_000
    batches_a = [1, 4, 16, 64]
    curves_a, floors_a = {}, []
    for i, b in enumerate(batches_a):
        iters, gaps = run_sgd(problem, w1, alpha_a, n_iter_a, batch=b, n_runs=n_runs, seed=400 + i)
        curves_a[b] = (iters, gaps.mean(axis=1))
        floors_a.append(average_stationary_gap(iters, gaps))

    # (b) step size proportional to batch size, same number of gradient evaluations
    alpha_1, n_evals = 1.0 / (64.0 * L), 120_000
    batches_b = [1, 8, 64, 512]
    curves_b, final_b = {}, []
    for i, b in enumerate(batches_b):
        n_iter = n_evals // b + 1
        iters, gaps = run_sgd(problem, w1, alpha_1 * b, n_iter, batch=b, n_runs=n_runs, seed=410 + i)
        mean_gap = np.where(np.isfinite(gaps), gaps, np.nan).mean(axis=1)
        curves_b[b] = ((iters - 1) * b, mean_gap)                 # gradient evaluations so far
        final_b.append(average_stationary_gap(iters, gaps))

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
    ax = axes[0]
    for i, b in enumerate(batches_a):
        iters, mean_gap = curves_a[b]
        ax.loglog(iters, mean_gap, markevery=pick_log_marks(iters), label=rf"batch size {b}",
                  **get_series_style(i))
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(a)", r"Same stepsize $\alpha = 1/(16L)$")
    ax.set_xlim(1, n_iter_a)
    ax.legend(loc="lower left")

    ax = axes[1]
    alpha_labels = {1: "1/64", 8: "1/8", 64: "1", 512: "8"}
    for i, b in enumerate(batches_b):
        evals, mean_gap = curves_b[b]
        keep = evals > 0
        ax.loglog(evals[keep], mean_gap[keep], markevery=pick_log_marks(evals[keep], 6),
                  label=rf"batch {b}, $\alpha L = {alpha_labels[b]}$", **get_series_style(i))
    ax.set_xlabel("sample gradients")
    ax.set_ylabel(r"$\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(b)", "Stepsize proportional to batch size")
    ax.set_xlim(1, n_evals)
    ax.legend(loc="lower left")
    fig.tight_layout(w_pad=2.0)
    plotstyle.save_figure(fig, os.path.join(fig_dir, "fig4_minibatch.pdf"))

    return {
        "alpha_a_times_L": 1.0 / 16.0, "n_iter_a": n_iter_a, "batches_a": batches_a,
        "floors_a": [float(f) for f in floors_a],
        "floor_times_batch_a": [float(f * b) for f, b in zip(floors_a, batches_a)],
        "alpha_1_times_L": 1.0 / 64.0, "n_evals": n_evals, "batches_b": batches_b,
        "alpha_b_times_L": [b / 64.0 for b in batches_b],
        "final_b": [float(f) for f in final_b],
        "gd_stability_limit_alpha_times_L": float(2.0 / h_max * L),
    }


# ---------------------------------------------------------------- experiment 5
def run_experiment_5(w1, fig_dir):
    """Cost of SG and of the batch gradient method for growing sample size n.

    A data set of 200000 samples is generated once, and the first n samples
    form the problem of size n, for n = 200, 2000, 20000, 200000, so that all
    problems come from the same distribution.  The batch gradient method uses
    the step size 1/L, and SG uses beta = 2/c with alpha_1 = 1/L.  Panel (a)
    shows the gap against the number of sample gradient evaluations, panel (b)
    the cost of reaching a given accuracy as a function of n.

    Parameters
    ----------
    w1 : numpy.ndarray
        Starting point.
    fig_dir : str
        Directory for ``fig5_cost.pdf``.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    lam = 0.01
    sizes = [200, 2_000, 20_000, 200_000]
    targets = [1e-2, 1e-3, 1e-4]
    n_iter, n_runs = 1_000_000, 20
    record = make_log_record(n_iter, 300)
    big = make_problem(n=sizes[-1], d=len(w1), lam=lam, seed=0)

    out = {"n": sizes, "targets": targets, "L": [], "M_global": [], "F_star": [],
           "initial_gap": [], "gd_iterations": [], "gd_cost": [], "sg_cost": []}
    gd_curves, sg_curves = {}, {}
    for i, n in enumerate(sizes):
        problem = LogisticRegression(big.X[:n], big.y[:n], lam)
        problem.solve()
        L, c = problem.L, problem.c
        gd_gaps = run_gd(problem, w1, 1.0 / L, 5_000, tol=1e-7)
        gd_costs = np.arange(len(gd_gaps)) * float(n)             # w_k has cost (k - 1) n
        beta, gamma = 2.0 / c, 2.0 * L / c - 1.0
        iters, gaps = run_sgd(problem, w1, lambda k, b=beta, g=gamma: b / (g + k), n_iter,
                              n_runs=n_runs, seed=500 + i, record=record)
        sg_gaps, sg_costs = gaps.mean(axis=1), iters - 1.0        # w_k has cost k - 1
        gd_curves[n], sg_curves[n] = (gd_costs, gd_gaps), (sg_costs, sg_gaps)
        out["L"].append(float(L))
        out["M_global"].append(float(problem.M_global))
        out["F_star"].append(float(problem.F_star))
        out["initial_gap"].append(float(gd_gaps[0]))
        out["gd_iterations"].append([int(np.argmax(gd_gaps <= eps)) for eps in targets])
        out["gd_cost"].append([find_cost(gd_costs, gd_gaps, eps) for eps in targets])
        out["sg_cost"].append([find_cost(sg_costs, sg_gaps, eps) for eps in targets])
    gd_cost, sg_cost = np.array(out["gd_cost"]), np.array(out["sg_cost"])
    # sample size at which the two costs are equal, from log-log interpolation in n
    crossover = []
    for j in range(len(targets)):
        diff = np.log(gd_cost[:, j]) - np.log(sg_cost[:, j])
        change = np.nonzero((diff[:-1] < 0) & (diff[1:] >= 0))[0]
        if len(change) == 0:
            crossover.append(None)
            continue
        a = int(change[0])
        t = -diff[a] / (diff[a + 1] - diff[a])
        crossover.append(float(np.exp(np.log(sizes[a]) + t * (np.log(sizes[a + 1]) - np.log(sizes[a])))))
    out["crossover_n"] = crossover
    out["n_iter_sg"], out["n_runs"] = n_iter, n_runs

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3))
    ax = axes[0]
    for i, n in enumerate(sizes):
        costs, gaps = gd_curves[n]
        keep = (costs > 0) & (gaps > 1e-7)
        ax.loglog(costs[keep], gaps[keep], markevery=pick_log_marks(costs[keep], 5),
                  label=rf"full gradient, $n = {n}$", **get_series_style(i))
    for i, n in enumerate(sizes):
        costs, gaps = sg_curves[n]
        keep = costs > 0
        ax.loglog(costs[keep], gaps[keep], color=INK, linestyle="-", linewidth=0.8, marker="",
                  label="SG, all four $n$" if i == 0 else None)
    ax.set_xlabel("sample gradients")
    ax.set_ylabel(r"$\mathbf{E}[F(w_k) - F_*]$")
    set_panel_title(ax, "(a)", "Full gradient moves right with $n$, SG does not")
    ax.set_xlim(1, 3e8)
    ax.set_ylim(3e-6, 3e3)
    ax.legend(loc="upper right", ncol=2, columnspacing=1.0, fontsize=6.5)

    ax = axes[1]
    handles = [plt.Line2D([], [], color=INK, linestyle="-", marker="o", label="full gradient"),
               plt.Line2D([], [], color=INK, linestyle=":", marker="o", markerfacecolor="white",
                          markeredgecolor=INK, label="SG")]
    for j, eps in enumerate(targets):
        exponent = int(round(np.log10(eps)))
        style = get_series_style(j)
        ax.loglog(sizes, gd_cost[:, j], color=style["color"], marker=style["marker"], linestyle="-")
        ax.loglog(sizes, sg_cost[:, j], color=style["color"], marker=style["marker"], linestyle=":",
                  markerfacecolor="white", markeredgecolor=style["color"])
        handles.append(plt.Line2D([], [], color=style["color"], linestyle="", marker=style["marker"],
                                  label=rf"$\epsilon = 10^{{{exponent}}}$"))
    ax.set_xlabel("number of samples $n$")
    ax.set_ylabel(r"sample gradients to reach $\epsilon$")
    set_panel_title(ax, "(b)", "Cost of reaching the accuracy $\\epsilon$")
    ax.legend(handles=handles, loc="upper left", ncol=2, columnspacing=1.0)
    ax.set_ylim(1e3, 3e9)
    fig.tight_layout(w_pad=2.0)
    plotstyle.save_figure(fig, os.path.join(fig_dir, "fig5_cost.pdf"))
    return out


# ---------------------------------------------------------------- experiment 6
def run_experiment_6(problem, w1, fig_dir):
    """Dependence on the conditioning (remarks after Theorem 4.7).

    Panel (a): the gap after 10^5 iterations for beta c between 0.05 and 50 on
    the default problem; the theorem needs beta c > 1.  Panels (b) and (c):
    the regularization parameter lam = c is varied on the same data, which
    changes the condition number L/c.  Panel (b) compares the measured constant
    of the 1/k law with the constant nu = 2 (L/c) (M/c) of the theorem for
    beta = 2/c, and panel (c) compares the costs of SG and of the batch
    gradient method.

    Parameters
    ----------
    problem : LogisticRegression
        Default problem; its data are reused with other values of lam.
    w1 : numpy.ndarray
        Starting point.
    fig_dir : str
        Directory for ``fig6_conditioning.pdf``.

    Returns
    -------
    dict
        Numbers quoted in the report.
    """
    n_runs = 20
    # (a) choice of beta on the default problem
    L, c = problem.L, problem.c
    gap1 = float(problem.loss(w1) - problem.F_star)
    n_sweep = 100_000
    record = make_log_record(n_sweep, 150)
    multiples = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]   # beta = multiple / c
    sweep_gap, sweep_slope, sweep_bound = [], [], []
    for i, mult in enumerate(multiples):
        beta = mult / c
        gamma = max(beta * L - 1.0, 0.0)
        iters, gaps = run_sgd(problem, w1, lambda k, b=beta, g=gamma: b / (g + k), n_sweep,
                              n_runs=n_runs, seed=600 + i, record=record)
        mean_gap = gaps.mean(axis=1)
        last = iters >= n_sweep / 10
        sweep_gap.append(float(mean_gap[iters >= 0.8 * n_sweep].mean()))
        sweep_slope.append(float(np.polyfit(np.log(iters[last]), np.log(mean_gap[last]), 1)[0]))
        sweep_bound.append(max(compute_nu(problem, beta, gamma, gap1)) / (gamma + n_sweep)
                           if mult > 1.0 else float("nan"))

    # (b), (c) condition number
    lams = [1.0, 0.1, 0.01, 0.001]
    target = 1e-3
    cond = {"lam": lams, "target": target, "L": [], "kappa": [], "hess_eig_min": [],
            "initial_gap": [], "nu": [], "nu_measured": [], "slope_last_decade": [],
            "n_iter_sg": [], "sg_cost": [], "gd_cost": [], "gd_iterations": []}
    for i, lam in enumerate(lams):
        prob = LogisticRegression(problem.X, problem.y, lam)
        prob.solve()
        Lq, cq = prob.L, prob.c
        beta, gamma = 2.0 / cq, 2.0 * Lq / cq - 1.0
        n_iter = 1_000_000 if lam < 0.005 else 300_000           # the last problem needs more
        rec = make_log_record(n_iter, 250)
        iters, gaps = run_sgd(prob, w1, lambda k, b=beta, g=gamma: b / (g + k), n_iter,
                              n_runs=n_runs, seed=650 + i, record=rec)
        mean_gap = gaps.mean(axis=1)
        last = iters >= n_iter / 10
        gd_gaps = run_gd(prob, w1, 1.0 / Lq, 60_000, tol=1e-7)
        gd_costs = np.arange(len(gd_gaps)) * float(prob.n)
        g1 = float(prob.loss(w1) - prob.F_star)
        cond["L"].append(float(Lq))
        cond["kappa"].append(float(Lq / cq))
        cond["hess_eig_min"].append(float(np.linalg.eigvalsh(prob.hessian(prob.w_star))[0]))
        cond["initial_gap"].append(g1)
        cond["nu"].append(max(compute_nu(prob, beta, gamma, g1)))
        cond["nu_measured"].append(float(np.mean(mean_gap[last] * (gamma + iters[last]))))
        cond["slope_last_decade"].append(float(np.polyfit(np.log(iters[last]),
                                                          np.log(mean_gap[last]), 1)[0]))
        cond["n_iter_sg"].append(n_iter)
        cond["sg_cost"].append(find_cost(iters - 1.0, mean_gap, target))
        cond["gd_cost"].append(find_cost(gd_costs, gd_gaps, target))
        cond["gd_iterations"].append(int(np.argmax(gd_gaps <= target)))
    kappa = np.array(cond["kappa"])
    fit = lambda values: float(np.polyfit(np.log(kappa), np.log(values), 1)[0])
    cond["exponent_nu"] = fit(cond["nu"])
    cond["exponent_nu_measured"] = fit(cond["nu_measured"])
    cond["exponent_sg_cost"] = fit(cond["sg_cost"])
    cond["exponent_gd_cost"] = fit(cond["gd_cost"])
    cond["nu_over_nu_measured"] = [float(a / b) for a, b in zip(cond["nu"], cond["nu_measured"])]
    cond["sg_cost_over_gd_cost"] = [float(a / b) for a, b in zip(cond["sg_cost"], cond["gd_cost"])]

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.15))
    ax = axes[0]
    ax.axvline(1.0, color=INK_MUTED, linestyle="--", linewidth=0.8)
    ax.text(1.25, 1.25e-4, r"theorem needs $\beta c > 1$", fontsize=6.5, color=INK, va="bottom")
    ax.loglog(multiples, sweep_gap, **get_series_style(0))
    ax.set_ylim(1e-4, 4e-2)
    ax.set_xlabel(r"$\beta c$")
    ax.set_ylabel(rf"gap after $10^{int(np.log10(n_sweep))}$ iterations")
    set_panel_title(ax, "(a)", r"Choice of $\beta$")

    ax = axes[1]
    ax.loglog(kappa, cond["nu"], color=INK_MUTED, linestyle="--", marker="s",
              markerfacecolor="white", markeredgecolor=INK_MUTED,
              label=r"bound $\nu = 2\frac{L}{c}\frac{M}{c}$")
    ax.loglog(kappa, cond["nu_measured"], label="measured", **get_series_style(0))
    ax.set_xlabel("condition number $L/c$")
    ax.set_ylabel(r"constant of the $1/k$ law")
    set_panel_title(ax, "(b)", "Constant")
    ax.legend(loc="upper left")

    ax = axes[2]
    ax.loglog(kappa, cond["gd_cost"], label="full gradient", **get_series_style(1))
    ax.loglog(kappa, cond["sg_cost"], label="SG", **get_series_style(0))
    ax.set_xlabel("condition number $L/c$")
    ax.set_ylabel(r"sample gradients")
    set_panel_title(ax, "(c)", rf"Cost of $\epsilon = 10^{{{int(round(np.log10(target)))}}}$")
    ax.legend(loc="lower right")
    fig.tight_layout(w_pad=1.2)
    plotstyle.save_figure(fig, os.path.join(fig_dir, "fig6_conditioning.pdf"))

    return {
        "beta_sweep": {"n_iter": n_sweep, "n_runs": n_runs, "beta_times_c": multiples,
                       "gap": sweep_gap, "slope_last_decade": sweep_slope,
                       "bound": sweep_bound,
                       "best_beta_times_c": float(multiples[int(np.argmin(sweep_gap))])},
        "conditioning": cond,
    }
