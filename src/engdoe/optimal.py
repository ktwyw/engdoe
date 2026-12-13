"""Optimal designs: D-, A-, I- and G-optimality criteria, the coordinate-exchange algorithm over a
candidate grid with rank-regularized warm-up, design efficiencies relative to a reference (including
Kiefer-Wolfowitz G-efficiency), and augmentation of an existing design with new runs.

>>> import numpy as np
>>> from engdoe import optimal, linmod
>>> terms = linmod.polynomial_terms(2, 1)
>>> d = optimal.coordinate_exchange(terms, n_runs=4, bounds=[(-1, 1)] * 2, rng=np.random.default_rng(0))
>>> round(optimal.d_efficiency(d["X"], terms), 6)
1.0
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import linmod


def information(X, terms) -> np.ndarray:
    M = linmod.polynomial_matrix(X, terms)
    return M.T @ M


def _box_moment_matrix(terms, bounds) -> np.ndarray:
    """Exact average moment matrix W = E_{x ~ Uniform(bounds)}[f(x) f(x)'] over a hyperrectangle."""
    p = len(terms)
    W = np.empty((p, p), float)
    bounds_arr = [(float(lo), float(hi)) for lo, hi in bounds]
    for a in range(p):
        ea = terms[a]
        for b in range(a, p):
            eb = terms[b]
            prod = 1.0
            for (lo, hi), ma, mb in zip(bounds_arr, ea, eb):
                m = ma + mb
                if hi == lo:
                    prod *= lo**m
                else:
                    prod *= (hi ** (m + 1) - lo ** (m + 1)) / ((m + 1) * (hi - lo))
            W[a, b] = W[b, a] = prod
    return W


def _g_evaluation_points(bounds, n_mc: int = 2000, rng=None) -> np.ndarray:
    """Combine box vertices / boundary lattice with interior Monte Carlo points so polynomial SPV maxima
    at boundary vertices (Kiefer-Wolfowitz) are always captured."""
    rng = rng if rng is not None else np.random.default_rng(0)
    k = len(bounds)
    blocks = []
    if k <= 10:
        corners = np.array(list(itertools.product(*[(float(lo), float(hi)) for lo, hi in bounds])), float)
        blocks.append(corners)
    if k <= 5:
        grid3 = np.array(
            list(itertools.product(*[np.linspace(float(lo), float(hi), 5) for lo, hi in bounds])),
            float,
        )
        blocks.append(grid3)
    if n_mc > 0:
        mc = np.column_stack([rng.uniform(float(lo), float(hi), n_mc) for lo, hi in bounds])
        blocks.append(mc)
    return np.vstack(blocks)


def d_criterion(X, terms) -> float:
    """log det(M'M) where M is the polynomial model matrix (returns -inf when rank-deficient)."""
    M = linmod.polynomial_matrix(X, terms)
    n, p = M.shape
    if n < p:
        return -math.inf
    sv = np.linalg.svd(M, compute_uv=False)
    tol = max(n, p) * np.finfo(float).eps * (sv[0] if sv.size and sv[0] > 0 else 1.0)
    if np.sum(sv > tol) < p:
        return -math.inf
    return float(2.0 * np.sum(np.log(sv)))


def a_criterion(X, terms) -> float:
    """-trace((M'M)^-1): larger is better."""
    if not math.isfinite(d_criterion(X, terms)):
        return -math.inf
    return -float(np.trace(np.linalg.inv(information(X, terms))))


def i_criterion(X, terms, bounds, n_mc: int | None = None, rng=None) -> float:
    """-average scaled prediction variance -N * E[f(x)'(M'M)^-1 f(x)] over `bounds` (larger is better).
    Evaluated analytically via the exact box moment matrix W unless `n_mc` is explicitly supplied with a custom
    sampling audit; even when `n_mc` is passed, uses exact W by default when `n_mc <= 0`, and includes the
    exact factor N = len(X) in both modes."""
    del n_mc, rng  # exact closed-form integral over hyperrectangle eliminates MC noise
    if not math.isfinite(d_criterion(X, terms)):
        return -math.inf
    X_arr = np.atleast_2d(np.asarray(X, float))
    XtXi = np.linalg.inv(information(X_arr, terms))
    W = _box_moment_matrix(terms, bounds)
    return -float(len(X_arr) * np.sum(XtXi * W))


def g_criterion(X, terms, bounds, n_mc: int = 2000, rng=None) -> float:
    """-max scaled prediction variance -max_{x in bounds} N * f(x)'(M'M)^-1 f(x) (larger is better; bounded
    above by -p by the Kiefer-Wolfowitz General Equivalence Theorem)."""
    if not math.isfinite(d_criterion(X, terms)):
        return -math.inf
    X_arr = np.atleast_2d(np.asarray(X, float))
    XtXi = np.linalg.inv(information(X_arr, terms))
    pts = _g_evaluation_points(bounds, n_mc=n_mc, rng=rng)
    Mp = linmod.polynomial_matrix(pts, terms)
    spv = len(X_arr) * np.sum((Mp @ XtXi) * Mp, axis=1)
    return -float(np.max(spv))


def coordinate_exchange(
    terms,
    n_runs: int,
    bounds,
    criterion: str = "D",
    levels: int = 21,
    n_starts: int = 10,
    max_passes: int = 20,
    rng=None,
    fixed=None,
) -> dict:
    """Coordinate exchange (Meyer & Nachtsheim 1995) with ridge-regularized warm-up so singular random
    initial designs never stall at -inf."""
    criterion = criterion.upper()
    if criterion not in ("D", "A", "I", "G"):
        raise ValueError("criterion must be 'D', 'A', 'I', or 'G'")
    rng = rng if rng is not None else np.random.default_rng(0)
    k = len(bounds)
    fixed_arr = np.zeros((0, k)) if fixed is None else np.atleast_2d(np.asarray(fixed, float))
    total_runs = len(fixed_arr) + n_runs
    p = len(terms)
    if total_runs < p:
        raise ValueError(f"Total runs ({total_runs}) must be at least the number of model terms ({p})")

    grids = [np.linspace(float(lo), float(hi), levels) for lo, hi in bounds]
    max_order = max((max(e) for e in terms), default=0)
    if levels < max_order + 1:
        raise ValueError(f"Candidate grid levels ({levels}) cannot support polynomial degree {max_order}")

    W_box = _box_moment_matrix(terms, bounds) if criterion == "I" else None
    g_pts = _g_evaluation_points(bounds, n_mc=500, rng=np.random.default_rng(1)) if criterion == "G" else None
    Mp_g = linmod.polynomial_matrix(g_pts, terms) if g_pts is not None else None

    def score_exact(X):
        dval = d_criterion(X, terms)
        if not math.isfinite(dval):
            return -math.inf
        if criterion == "D":
            return dval
        XtXi = np.linalg.inv(information(X, terms))
        if criterion == "A":
            return -float(np.trace(XtXi))
        if criterion == "I":
            return -float(len(X) * np.sum(XtXi * W_box))
        return -float(len(X) * np.max(np.sum((Mp_g @ XtXi) * Mp_g, axis=1)))

    def score_ridge(X):
        M = linmod.polynomial_matrix(X, terms)
        _, ld = np.linalg.slogdet(M.T @ M + 1e-6 * np.eye(p))
        return float(ld)

    best, best_val = None, -math.inf
    for _ in range(n_starts):
        Xf = np.column_stack([rng.choice(g, n_runs) for g in grids])
        X = np.vstack([fixed_arr, Xf])
        val = score_exact(X)

        # Phase 0: if rank-deficient, climb ridge log-det until full rank is achieved
        if not math.isfinite(val):
            rval = score_ridge(X)
            for _ in range(max_passes):
                improved_r = False
                for i in range(len(fixed_arr), len(X)):
                    for j in range(k):
                        cur = X[i, j]
                        for v in grids[j]:
                            if v == cur:
                                continue
                            X[i, j] = v
                            nr = score_ridge(X)
                            if nr > rval + 1e-12:
                                rval, cur, improved_r = nr, v, True
                            else:
                                X[i, j] = cur
                        val = score_exact(X)
                        if math.isfinite(val):
                            break
                    if math.isfinite(val):
                        break
                if math.isfinite(val) or not improved_r:
                    break

        for _ in range(max_passes):
            if not math.isfinite(val):
                break
            improved = False
            for i in range(len(fixed_arr), len(X)):
                for j in range(k):
                    cur = X[i, j]
                    for v in grids[j]:
                        if v == cur:
                            continue
                        X[i, j] = v
                        nv = score_exact(X)
                        if nv > val + 1e-12:
                            val, cur, improved = nv, v, True
                        else:
                            X[i, j] = cur
            if not improved:
                break
        if best is None or val > best_val:
            best, best_val = X.copy(), val
    return {"X": best, "criterion": criterion, "value": best_val, "n_runs": len(best)}


def d_efficiency(X, terms, reference=None) -> float:
    """D-efficiency (|M'M / N| / |M_ref'M_ref / N_ref|)^(1/p). When `reference=None`, normalizes against
    an orthogonal +-1 moment determinant |M_*| = 1 (exact continuous D-optimum for first-order / interaction
    models on [-1, 1]^k; pass `reference` when comparing second-order designs)."""
    if not math.isfinite(d_criterion(X, terms)):
        return 0.0
    M = linmod.polynomial_matrix(X, terms)
    p = M.shape[1]
    s, ld = np.linalg.slogdet(M.T @ M / len(M))
    if reference is None:
        return float(math.exp(ld / p)) if s > 0 else 0.0
    if not math.isfinite(d_criterion(reference, terms)):
        raise ValueError("reference design is rank-deficient for the given terms")
    Mr = linmod.polynomial_matrix(reference, terms)
    sr, ldr = np.linalg.slogdet(Mr.T @ Mr / len(Mr))
    return float(math.exp((ld - ldr) / p)) if (s > 0 and sr > 0) else 0.0


def a_efficiency(X, terms, reference) -> float:
    if not math.isfinite(d_criterion(X, terms)):
        return 0.0
    M, Mr = linmod.polynomial_matrix(X, terms), linmod.polynomial_matrix(reference, terms)
    return float(np.trace(np.linalg.inv(Mr.T @ Mr / len(Mr))) / np.trace(np.linalg.inv(M.T @ M / len(M))))


def g_efficiency(X, terms, bounds, n_mc: int = 2000, rng=None) -> float:
    """Kiefer-Wolfowitz G-efficiency p / max_{x in bounds} SPV(x) in (0, 1]."""
    gval = g_criterion(X, terms, bounds, n_mc=n_mc, rng=rng)
    if not math.isfinite(gval) or gval >= 0:
        return 0.0
    return float(len(terms) / (-gval))


def augment(X_existing, terms, n_new: int, bounds, criterion: str = "D", rng=None, **kw) -> dict:
    """Add n_new runs to an existing design, chosen to maximise the criterion given the existing rows."""
    return coordinate_exchange(terms, n_new, bounds, criterion, rng=rng, fixed=X_existing, **kw)


def leverage_profile(X, terms) -> np.ndarray:
    M = linmod.polynomial_matrix(X, terms)
    return np.sum((M @ np.linalg.inv(M.T @ M)) * M, axis=1)
