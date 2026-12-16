"""l2-regularized logistic regression: a strongly convex test problem for SGD.

The objective is the empirical risk

    F(w) = (1/n) * sum_i log(1 + exp(-y_i * x_i^T w)) + (lam/2) * ||w||^2 ,

with samples x_i in R^d and labels y_i in {-1, +1}.  With the labels
t_i = (y_i + 1)/2 in {0, 1} this is the negative average log likelihood of the
logistic regression model p(t = 1 | x) = 1/(1 + exp(-x^T w)),

    -(1/n) * sum_i [t_i * x_i^T w - log(1 + exp(x_i^T w))] ,

plus the ridge penalty (lam/2) * ||w||^2.  F is strongly convex with
constant c = lam and its gradient is Lipschitz continuous with constant
L = lam + lambda_max(X^T X) / (4 n), so that every constant that appears in the
convergence theorems of Bottou, Curtis and Nocedal (2018, Section 4) can be
computed.  The exact minimizer is obtained with Newton's method.
"""

import numpy as np


def sigmoid(z):
    """Logistic function 1 / (1 + exp(-z)), evaluated without overflow.

    Parameters
    ----------
    z : array_like
        Input values.

    Returns
    -------
    numpy.ndarray
        The values 1 / (1 + exp(-z)), computed as 0.5 * (1 + tanh(z / 2)).
    """
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z)))


class LogisticRegression:
    """l2-regularized logistic regression problem with all its constants.

    Parameters
    ----------
    X : numpy.ndarray, shape (n, d)
        Feature matrix; row i is the sample x_i.
    y : numpy.ndarray, shape (n,)
        Labels in {-1, +1}.
    lam : float
        Regularization parameter (lam >= 0); equal to the strong convexity
        constant c of the objective if it is positive.

    Attributes
    ----------
    n, d : int
        Number of samples and number of features.
    L : float
        Lipschitz constant of the gradient, lam + lambda_max(X^T X)/(4 n).
    c : float
        Strong convexity constant, equal to lam.
    M_global : float
        Bound on the variance of a single-sample stochastic gradient that holds
        for every w:  (1/n) * sum_i ||x_i||^2.
    w_star, F_star : numpy.ndarray, float
        Minimizer and minimum value (available after calling ``solve``).
    """

    def __init__(self, X, y, lam):
        """Store the data and compute the constants L, c and M_global (see class docstring)."""
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.lam = float(lam)
        self.n, self.d = self.X.shape
        # The Hessian is (1/n) X^T D X + lam I with 0 < D_ii <= 1/4, which gives L.
        self.L = self.lam + np.linalg.eigvalsh(self.X.T @ self.X)[-1] / (4.0 * self.n)
        self.c = self.lam
        # |d/dz log(1+exp(-z))| <= 1, so the data part of a sample gradient has
        # norm at most ||x_i||; its variance is at most the mean of ||x_i||^2.
        self.M_global = np.sum(self.X ** 2) / self.n
        self.w_star = None
        self.F_star = None

    # ----------------------------------------------------------------- objective
    def loss(self, W):
        """Objective value F(w) for one or several parameter vectors.

        Parameters
        ----------
        W : numpy.ndarray, shape (d,) or (R, d)
            One parameter vector, or R parameter vectors stored as rows.

        Returns
        -------
        float or numpy.ndarray of shape (R,)
            F(w) for every given parameter vector.
        """
        W2 = np.atleast_2d(W)
        margins = (self.X @ W2.T) * self.y[:, None]            # shape (n, R)
        # log(1 + exp(-m)) evaluated stably with logaddexp
        data = np.mean(np.logaddexp(0.0, -margins), axis=0)
        val = data + 0.5 * self.lam * np.sum(W2 ** 2, axis=1)
        return val[0] if np.ndim(W) == 1 else val

    def grad(self, w):
        """Full gradient of F at a single point w.

        Parameters
        ----------
        w : numpy.ndarray, shape (d,)

        Returns
        -------
        numpy.ndarray, shape (d,)
        """
        margins = self.y * (self.X @ w)
        coeff = -self.y * sigmoid(-margins)                    # d/dz of the loss, times y_i
        return self.X.T @ coeff / self.n + self.lam * w

    def hessian(self, w):
        """Hessian matrix of F at w.

        Parameters
        ----------
        w : numpy.ndarray, shape (d,)

        Returns
        -------
        numpy.ndarray, shape (d, d)
        """
        s = sigmoid(self.y * (self.X @ w))
        weights = s * (1.0 - s)                                # in (0, 1/4]
        return (self.X.T * weights) @ self.X / self.n + self.lam * np.eye(self.d)

    # ------------------------------------------------------------ Newton's method
    def solve(self, tol=1e-13, max_iter=50, verbose=False):
        """Compute the minimizer of F with Newton's method and backtracking.

        Each iteration solves H(w) p = -grad F(w) and sets w <- w + t p, where
        t = 1, 1/2, 1/4, ... is the first step length that satisfies the Armijo
        sufficient decrease condition.  Near the solution t = 1 is accepted and
        the convergence is quadratic.

        Parameters
        ----------
        tol : float
            Stop when the Euclidean norm of the gradient is at most ``tol``.
        max_iter : int
            Maximum number of Newton iterations.
        verbose : bool
            If True, print the gradient norm at every iteration.

        Returns
        -------
        history : list of float
            Gradient norms ||grad F(w_k)|| at the iterates k = 0, 1, ...
            The minimizer and minimum are stored in ``w_star`` and ``F_star``.
        """
        w = np.zeros(self.d)
        history = []
        for k in range(max_iter + 1):
            g = self.grad(w)
            gnorm = np.linalg.norm(g)
            history.append(gnorm)
            if verbose:
                print(f"    Newton iteration {k:2d}: ||grad F|| = {gnorm:.3e}")
            if gnorm <= tol:
                break
            p = np.linalg.solve(self.hessian(w), -g)            # Newton direction
            t, f0, slope = 1.0, self.loss(w), g @ p
            # Armijo test; ``slack`` (a few rounding errors of F) keeps the test from
            # rejecting the full step once the decrease is below rounding level.
            slack = 8.0 * np.finfo(float).eps * abs(f0)
            while self.loss(w + t * p) > f0 + 1e-4 * t * slope + slack and t > 1e-10:
                t *= 0.5                                         # backtracking
            w = w + t * p
        self.w_star = w
        self.F_star = self.loss(w)
        return history


def make_problem(n=2000, d=20, lam=0.01, eig_max=4.0, eig_min=4e-3, seed=0):
    """Generate a synthetic logistic regression problem with correlated features.

    The features are Gaussian with a covariance matrix whose eigenvalues decay
    geometrically from ``eig_max`` to ``eig_min`` in a random orthonormal basis,
    so that the Hessian of the objective is moderately ill-conditioned.  The
    labels are drawn from a logistic model with a random ground-truth vector,
    so they are noisy (the two classes overlap).

    Parameters
    ----------
    n, d : int
        Number of samples and number of features.
    lam : float
        Regularization parameter.
    eig_max, eig_min : float
        Largest and smallest eigenvalue of the feature covariance matrix.
    seed : int
        Seed of the random number generator.

    Returns
    -------
    LogisticRegression
        The problem, already solved with Newton's method (``w_star`` and
        ``F_star`` are set).
    """
    rng = np.random.default_rng(seed)
    eigs = eig_max * (eig_min / eig_max) ** (np.arange(d) / (d - 1.0))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))           # random orthonormal basis
    X = (rng.standard_normal((n, d)) * np.sqrt(eigs)) @ Q.T    # covariance Q diag(eigs) Q^T
    w_true = rng.standard_normal(d)
    prob_plus = sigmoid(X @ w_true)
    y = np.where(rng.random(n) < prob_plus, 1.0, -1.0)
    problem = LogisticRegression(X, y, lam)
    problem.solve()
    return problem
