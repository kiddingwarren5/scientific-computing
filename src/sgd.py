"""Stochastic gradient descent (SGD) and gradient descent on the logistic regression problem.

The SGD iteration is  w_{k+1} = w_k - alpha_k * g(w_k, xi_k),  where g is the average
of the gradients of ``batch`` single-sample losses whose indices are drawn
uniformly at random with replacement, so that g is an unbiased estimate of the
full gradient (mu = mu_G = 1 in the notation of Bottou, Curtis and Nocedal).

Many independent runs are advanced at the same time: the iterates of R runs are
stored as the rows of an (R, d) array, which removes the Python overhead of
running them one after another.

The batch gradient method ``run_gd`` uses the full gradient, that is, every
sample exactly once per iteration, and has no randomness.
"""

import numpy as np

from .logreg import sigmoid


def make_record_schedule(n_iter, n_log=60, n_lin=200):
    """Iteration numbers at which the optimality gap is recorded.

    The schedule combines logarithmically spaced iterations (to resolve the
    early phase on a logarithmic axis) with linearly spaced ones (to average the
    stationary phase).

    Parameters
    ----------
    n_iter : int
        Total number of iterations.
    n_log, n_lin : int
        Number of logarithmically and linearly spaced record points.

    Returns
    -------
    numpy.ndarray of int
        Sorted unique iteration numbers in [1, n_iter]; iteration k refers to
        the iterate w_k, and w_1 is the starting point.
    """
    logpts = np.unique(np.round(np.logspace(0, np.log10(n_iter), n_log)).astype(int))
    linpts = np.unique(np.round(np.linspace(1, n_iter, n_lin)).astype(int))
    return np.unique(np.concatenate([logpts, linpts]))


def run_sgd(problem, w1, stepsize, n_iter, batch=1, n_runs=20, seed=0, record=None):
    """Run several independent copies of (mini-batch) SGD and record F(w_k) - F*.

    Parameters
    ----------
    problem : LogisticRegression
        The objective; ``problem.w_star`` and ``problem.F_star`` must be set.
    w1 : numpy.ndarray, shape (d,)
        Starting point, shared by all runs.
    stepsize : float or callable
        A fixed step size alpha, or a function k -> alpha_k (k = 1, 2, ...).
        A callable must accept a NumPy array of iteration numbers.
    n_iter : int
        Index of the last iterate; the runs compute w_2, ..., w_{n_iter}.
    batch : int
        Mini-batch size (number of sample gradients averaged per iteration).
    n_runs : int
        Number of independent runs.
    seed : int
        Seed of the random number generator that draws the sample indices.
    record : numpy.ndarray of int, optional
        Iterations at which the gap is recorded (default: ``make_record_schedule``).

    Returns
    -------
    iters : numpy.ndarray of int, shape (m,)
        Recorded iteration numbers k.
    gaps : numpy.ndarray, shape (m, n_runs)
        Optimality gaps F(w_k) - F* of every run at the recorded iterations.
        Entries are ``inf`` once a run has overflowed.
    """
    rng = np.random.default_rng(seed)
    X, y, lam, n = problem.X, problem.y, problem.lam, problem.n
    if record is None:
        record = make_record_schedule(n_iter)
    record = np.asarray(record)
    ks = np.arange(1, n_iter + 1)
    alphas = stepsize(ks) if callable(stepsize) else np.full(n_iter, float(stepsize))

    W = np.tile(np.asarray(w1, dtype=float), (n_runs, 1))      # one row per run
    gaps = np.empty((len(record), n_runs))
    rec_pos = 0
    chunk = 4096                                                # indices are drawn in chunks
    idx_chunk, pos_in_chunk = None, chunk
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, n_iter + 1):
            if rec_pos < len(record) and record[rec_pos] == k:  # record the gap at w_k
                g = problem.loss(W) - problem.F_star
                gaps[rec_pos] = np.where(np.isfinite(g), g, np.inf)
                rec_pos += 1
            if k == n_iter:
                break
            if pos_in_chunk == chunk:                           # refill the index buffer
                idx_chunk = rng.integers(0, n, size=(chunk, n_runs, batch))
                pos_in_chunk = 0
            idx = idx_chunk[pos_in_chunk]                       # shape (n_runs, batch)
            pos_in_chunk += 1
            if batch == 1:
                Xb = X[idx[:, 0]]                               # (n_runs, d)
                yb = y[idx[:, 0]]
                margins = yb * np.einsum("rd,rd->r", Xb, W)
                coeff = -yb * sigmoid(-margins)
                G = coeff[:, None] * Xb + lam * W
            else:
                Xb = X[idx]                                     # (n_runs, batch, d)
                yb = y[idx]
                margins = yb * np.einsum("rbd,rd->rb", Xb, W)
                coeff = -yb * sigmoid(-margins)
                G = np.einsum("rb,rbd->rd", coeff, Xb) / batch + lam * W
            W -= alphas[k - 1] * G                              # w_{k+1} = w_k - alpha_k g_k
    return record, gaps


def average_stationary_gap(iters, gaps, fraction=0.5):
    """Average optimality gap over the last part of the iterations and over runs.

    Parameters
    ----------
    iters : numpy.ndarray of int, shape (m,)
        Recorded iteration numbers.
    gaps : numpy.ndarray, shape (m, n_runs)
        Recorded optimality gaps.
    fraction : float
        The average uses the records with k > (1 - fraction) * max(iters).

    Returns
    -------
    float
        Estimate of the stationary value ("noise floor") of E[F(w_k) - F*].
    """
    mask = iters > (1.0 - fraction) * iters[-1]
    return float(np.mean(gaps[mask]))


def run_gd(problem, w1, alpha, n_iter, tol=0.0):
    """Run the batch gradient method w_{k+1} = w_k - alpha * grad F(w_k).

    Parameters
    ----------
    problem : LogisticRegression
        The objective; ``problem.F_star`` must be set.
    w1 : numpy.ndarray, shape (d,)
        Starting point.
    alpha : float
        Fixed step size.
    n_iter : int
        Index of the last iterate that may be computed.
    tol : float
        The iteration stops as soon as F(w_k) - F* <= tol.

    Returns
    -------
    numpy.ndarray, shape (m,)
        Optimality gaps F(w_k) - F* for k = 1, ..., m with m <= n_iter.  One
        iteration costs ``problem.n`` sample gradients.
    """
    w = np.asarray(w1, dtype=float).copy()
    gaps = []
    for k in range(1, n_iter + 1):
        gap = float(problem.loss(w) - problem.F_star)
        gaps.append(gap)
        if gap <= tol or k == n_iter:
            break
        w = w - alpha * problem.grad(w)
    return np.array(gaps)


def find_cost(costs, gaps, eps):
    """Find the cost at which a convergence curve first reaches the accuracy ``eps``.

    Parameters
    ----------
    costs : numpy.ndarray, shape (m,)
        Increasing cost (number of sample gradients) at the recorded iterates.
    gaps : numpy.ndarray, shape (m,)
        Optimality gaps at the recorded iterates.
    eps : float
        Target accuracy.

    Returns
    -------
    float
        Cost at which the gap first falls to ``eps``, interpolated linearly in
        log-log scale between the two neighboring records, or ``nan`` if the
        curve never reaches ``eps``.
    """
    below = np.nonzero(np.asarray(gaps) <= eps)[0]
    if len(below) == 0:
        return float("nan")
    i = int(below[0])
    if i == 0 or costs[i - 1] <= 0:
        return float(costs[i])
    x0, x1 = np.log(costs[i - 1]), np.log(costs[i])
    y0, y1 = np.log(gaps[i - 1]), np.log(gaps[i])
    return float(np.exp(x0 + (np.log(eps) - y0) * (x1 - x0) / (y1 - y0)))
