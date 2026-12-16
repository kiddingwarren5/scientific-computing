"""Reproduce the presentation extensions without replacing the report experiments."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
from src.experiments import setup_problem
from src.logreg import LogisticRegression, make_problem, sigmoid
from src.sgd import run_sgd, run_gd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
RUNS = 20
REPS = 3
BATCH = 64
METHODS = ("Full GD", "Simple SG", "Mini-batch SG")


def save(name, records):
    with (OUT / (name + ".json")).open("w", encoding="utf8") as f:
        json.dump(records, f, indent=2, allow_nan=False,
                  default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


def timing(p, w, updates, batch, step):
    """Time one trajectory. Exclude monitoring, data generation and reference solution."""
    def one(count, seed):
        z = w.copy()
        start = time.perf_counter_ns()
        if batch is None:
            for _ in range(count):
                z -= step * p.grad(z)
        else:
            run_sgd(p, z, step, count+1, batch=batch, n_runs=1, seed=seed, record=[])
        return (time.perf_counter_ns()-start)/1e6

    one(min(updates, 5 if batch is None else 100), 42)
    samples = [one(updates, 1000+r) for r in range(REPS)]
    return dict(ms=float(np.median(samples)), repeats_ms=samples)


def costs(w):
    targets = [1e-2, 1e-3, 1e-4]
    data = make_problem(n=200000)
    rows = []
    for i, n in enumerate([200, 2000, 20000, 200000]):
        p = LogisticRegression(data.X[:n], data.y[:n], 0.01)
        p.solve()
        beta = 2/p.c
        gamma = beta*p.L-1
        def decay(k):
            return beta/(gamma+k)
        for j, batch in enumerate([None, 1, BATCH]):
            step = 1/p.L if batch is None else decay
            if batch is None:
                gaps = run_gd(p, w, step, 5000, tol=min(targets))
                counts = np.arange(len(gaps))
            else:
                # Equal relative spacing in update count for both stochastic methods.
                limit = 1_000_000 if batch == 1 else 32_000
                counts = np.unique(np.rint(np.geomspace(1, 1_000_000, 300)).astype(int))
                counts = np.r_[0, counts[counts < limit], limit]
                _, draws = run_sgd(p, w, step, limit+1, batch=batch, n_runs=RUNS,
                                   seed=500+i, record=counts+1)
                gaps = draws.mean(axis=1)
            for eps in targets:
                idx = np.flatnonzero(gaps <= eps)
                if not idx.size:
                    raise ValueError((n, batch, eps, gaps[-1]))
                k = idx[0]
                T = int(counts[k])
                row = dict(n=n, epsilon=eps, method=METHODS[j], batch=batch or n,
                           updates=T, gradients=T*(batch or n), mean_gap=gaps[k],
                           preceding_updates=counts[k-1], preceding_gap=gaps[k-1],
                           **timing(p, w, T, batch, step))
                rows.append(row)
                print(n, METHODS[j], eps, T, row["gradients"], round(row["ms"], 3), flush=True)
        save("presentation_cost", dict(platform=platform.platform(), cpu=platform.processor(),
             python=platform.python_version(), numpy=np.__version__, blas_threads=1,
             trajectories=RUNS, timing_repeats=REPS, rows=rows))
        with (OUT/"presentation_cost.csv").open("w", newline="", encoding="utf8") as f:
            table = csv.DictWriter(f, fieldnames=[x for x in rows[0] if x != "repeats_ms"],
                                   extrasaction="ignore")
            table.writeheader()
            table.writerows(rows)


def mean_series(p, w, steps, counts, seed, batch=1):
    _, draws = run_sgd(p, w, steps, int(counts[-1])+1, batch=batch,
                       n_runs=RUNS, seed=seed, record=counts+1)
    return draws.mean(axis=1)


def local_noise(p, beta):
    """Local quadratic diagnostic for the two conservative global bounds."""
    h, U = np.linalg.eigh(p.hessian(p.w_star))
    G = (-p.y*sigmoid(-p.y*(p.X @ p.w_star)))[:, None]*p.X + p.lam*p.w_star
    v = np.var(G @ U, axis=0)
    return dict(variance=v.sum(), local_floor=v.sum()/(4*256*p.L),
                local_nu=np.sum(beta**2*h*v/(2*(2*beta*h-1))))


def scale_for_gap(p, w, target):
    """Locate F(scale*w) - F_* = target on the original ray by bisection."""
    def gap(scale):
        return float(p.loss(scale*w) - p.F_star)
    lo, hi = 0.0, 1.0
    if gap(lo) >= target or not np.linalg.norm(w):
        raise ValueError("Need a nonzero direction and a target above the gap at zero.")
    while gap(hi) < target:
        hi *= 2
    for _ in range(70):
        mid = (lo + hi)/2
        if gap(mid) < target:
            lo = mid
        else:
            hi = mid
    scale = (lo + hi)/2
    assert np.isclose(gap(scale), target, rtol=1e-12)
    return scale


def starting_points(p, w):
    counts = np.unique(np.r_[np.arange(0, 5001, 20), 10000,
                              np.rint(np.geomspace(1, 10000, 150)).astype(int)])
    beta = 2/p.c
    g = beta*p.L-1
    plans = {"fixed": 1/p.L, "direct": lambda k: beta/(g+k),
             "warm": lambda k: beta/(g+np.maximum(1,k-1000)),
             "small": lambda k: beta/(100*beta*p.L-1+k)}
    trials = {"updates": counts, "initialization": {}}
    # Reuse the baseline vector exactly. Only the distant start is rescaled.
    baseline = float(p.loss(w) - p.F_star)
    for tag, target in (("near", baseline), ("far", 45000.0)):
        scale = 1.0 if tag == "near" else scale_for_gap(p, w, target)
        trials["initialization"][tag] = dict(target=target, scale=scale,
                                              norm=np.linalg.norm(scale*w))
        trials[tag] = {key: mean_series(p, scale*w, step, counts, 301)
                       for key, step in plans.items()}
        assert all(np.isclose(z[0], target, rtol=1e-12) for z in trials[tag].values())
        assert np.allclose(trials[tag]["fixed"][counts <= 1000],
                           trials[tag]["warm"][counts <= 1000])
    return trials


def early_steps(p, w):
    """Enumerate every first draw and check the early curves with paired runs."""
    coeff = -p.y * sigmoid(-p.y * (p.X @ w))
    gradients = coeff[:, None]*p.X + p.lam*w
    full = p.grad(w)
    assert np.allclose(gradients.mean(axis=0), full)
    out = dict(initial_gap=p.loss(w)-p.F_star, first_step=[])
    for factor in (1., .5, .25):
        alpha = factor/p.L
        gaps = p.loss(w-alpha*gradients)-p.F_star
        out["first_step"].append(dict(alpha_L=factor, gd=p.loss(w-alpha*full)-p.F_star,
                                      sg_mean=gaps.mean(), fraction_up=np.mean(gaps > out["initial_gap"])))
    # Same sample indices for every schedule. Keep the talk's original 20-run plot.
    ks = np.array([1, 2, 3, 5, 10, 15, 20, 30, 50, 100, 200])
    paired = dict(k=ks, runs=2000, seed=723)
    for bc in (2, .2, .02):
        b = bc/p.c
        _, gaps = run_sgd(p, w, lambda k: b/(b*p.L-1+k), int(ks[-1]),
                          n_runs=paired["runs"], seed=paired["seed"], record=ks)
        paired[str(bc)] = dict(mean=gaps.mean(axis=1),
                               se=gaps.std(axis=1, ddof=1)/np.sqrt(paired["runs"]))
    out["paired"] = paired
    return out


def diminishing_comparison(p, w):
    """Use the original fit checkpoints and pair beta*c=20 with beta*c=2."""
    from src.sgd import make_record_schedule
    plot_k = np.unique(np.rint(np.geomspace(1, 300000, 200)).astype(int))
    record = make_record_schedule(300000)
    fit_k = record[record >= 30000]
    iters = np.union1d(plot_k, fit_k)
    plot_idx = np.searchsorted(iters, plot_k)
    fit_idx = np.searchsorted(iters, fit_k)
    series = {"k": plot_k}
    fits = {"k": fit_k, "cases": {}}
    for bc, seed in ((20, 200), (2, 200), (0.2, 201), (0.02, 202)):
        b = bc/p.c
        gaps = mean_series(p, w, lambda k: b/(b*p.L-1+k), iters-1, seed)
        series[str(bc)] = gaps[plot_idx]
        tail = gaps[fit_idx]
        slope = np.polyfit(np.log(fit_k), np.log(tail), 1)[0]
        fits["cases"][str(bc)] = dict(seed=seed, slope=slope, mean_gap=tail,
                                      tail_mean=tail.mean(), final_gap=gaps[-1])
    return series, fits


def schedules(p, w):
    trials = starting_points(p, w)
    trials["early_steps"] = early_steps(p, w)
    trials["beta"], trials["beta_fits"] = diminishing_comparison(p, w)
    return trials


def batch_tradeoff(p, w):
    """Same sample budget and steps proportional to batch size."""
    data = []
    for j, b in enumerate((1, 8, 64, 512)):
        T = 120000//b
        step = b/(64*p.L)
        counts = np.unique(np.rint(np.geomspace(1, T, 140)).astype(int))
        gaps = mean_series(p, w, step, counts, 410+j, batch=b)
        data.append(dict(batch=b, alpha_L=b/64, gradients=T*b, updates=T,
                         contraction=1-p.c*step if step*p.L <= 1 else None,
                         work=b*counts, gaps=gaps, **timing(p, w, T, b, step)))
    return data


def conditioning(p, w):
    """Two controlled changes to curvature and one unregularized comparison."""
    rows = []
    # Change the largest eigenvalue of X'X/n at constant trace. Keep y and w1.
    _, s, Vt = np.linalg.svd(p.X, full_matrices=False)
    share = s[0]**2/(s @ s)
    dominant = np.outer(p.X @ Vt[0], Vt[0])
    cases = [("ridge", x, p.X) for x in (1.0, .1, .01, .001, 0.)]
    for factor in (1.5, 2., 2.5):
        X = np.sqrt(factor)*dominant + np.sqrt((1-factor*share)/(1-share))*(p.X-dominant)
        cases.append(("features", .01, X))
    for source, lam, X in cases:
        q = LogisticRegression(X, p.y, lam)
        q.solve()
        assert np.linalg.norm(q.grad(q.w_star)) < 1e-10
        assert np.isclose(q.M_global, p.M_global)
        h = np.linalg.eigvalsh(q.hessian(q.w_star))
        # Use exactly the .001 schedule for the no-penalty control.
        design_c = lam if lam else .001
        design_L = q.L if lam else q.L+.001
        beta = 2/design_c
        gamma = beta*design_L-1
        counts = np.array([10000, 100000, 300000, 600000, 1000000] if lam <= .001
                          else [10000, 100000])
        gaps = mean_series(q, w, lambda k: beta/(gamma+k), counts, 653)
        gd = run_gd(q, w, 1/q.L, 60000, tol=1e-3)
        assert gd[-1] <= 1e-3
        row = dict(source=source, lam=lam, L=q.L, c=q.c, M=q.M_global,
                   kappa=q.L/lam if lam else None, local_condition=h[-1]/h[0],
                   hmin=h[0], hmax=h[-1], beta=beta, gamma=gamma, F_star=q.F_star,
                   initial_gap=q.loss(w)-q.F_star, gd_updates=len(gd)-1,
                   gd_gradients=(len(gd)-1)*q.n, sg_updates=counts, sg_gaps=gaps,
                   actual_variance=local_noise(q, beta)["variance"])
        rows.append(row)
        print(source, lam, q.L, row["gd_updates"], gaps, flush=True)
    return rows


def trace_conditioning_curves(p, w):
    """Record full SG curves when c or L is changed alone. Same w1 and sample draws."""
    K = 300000
    counts = np.unique(np.rint(np.geomspace(1, K, 220)).astype(int))
    # Same feature construction as in conditioning(): constant trace, larger top eigenvalue.
    _, s, Vt = np.linalg.svd(p.X, full_matrices=False)
    share = s[0]**2/(s @ s)
    dominant = np.outer(p.X @ Vt[0], Vt[0])
    cases = [("c", lam, p.X) for lam in (1.0, .1, .01, .001)]
    for factor in (1., 1.5, 2., 2.5):
        X = np.sqrt(factor)*dominant + np.sqrt((1-factor*share)/(1-share))*(p.X-dominant)
        cases.append(("L", .01, X))
    rows = []
    for knob, lam, X in cases:
        q = LogisticRegression(X, p.y, lam)
        q.solve()
        beta = 2/q.c
        gamma = beta*q.L-1
        gaps = mean_series(q, w, lambda k: beta/(gamma+k), counts, 653)
        k = counts+1
        late = k >= 30000
        initial_gap = q.loss(w)-q.F_star
        rows.append(dict(knob=knob, c=q.c, L=q.L, M=q.M_global, beta=beta, gamma=gamma,
                         initial_gap=initial_gap,
                         nu=max(2*q.L*q.M_global/q.c**2, (gamma+1)*initial_gap),
                         nu_hat=np.mean((gamma+k[late])*gaps[late]),
                         slope=np.polyfit(np.log(k[late]), np.log(gaps[late]), 1)[0],
                         k=k, gaps=gaps))
        print(knob, q.c, round(q.L, 4), rows[-1]["slope"], rows[-1]["nu_hat"], rows[-1]["nu"], flush=True)
    save("presentation_conditioning", dict(runs=RUNS, fit_from=30000, rows=rows))


def sweeps(p, w):
    results = dict(local=local_noise(p, 2/p.c), runs=RUNS,
                   schedules=schedules(p, w), batches=batch_tradeoff(p, w),
                   conditioning=conditioning(p, w))
    save("presentation_sweeps", results)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "cost", "sweeps", "curves", "plots"])
    args = parser.parse_args()
    p, w = setup_problem()
    if args.stage in ("cost", "all"):
        costs(w)
    if args.stage in ("sweeps", "all"):
        sweeps(p, w)
    if args.stage in ("curves", "all"):
        trace_conditioning_curves(p, w)
    if args.stage in ("plots", "all"):
        from src.presentation_figures import draw
        draw(ROOT)


if __name__ == "__main__":
    main()
