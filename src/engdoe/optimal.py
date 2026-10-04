"""Optimal designs: D-, A-, I- and G-optimality criteria, the coordinate-exchange algorithm over a
candidate grid or continuous ranges, design efficiencies relative to a reference, and augmentation of an
existing design with new runs.

>>> import numpy as np
>>> from engdoe import optimal, linmod
>>> terms = linmod.polynomial_terms(2, 1)
>>> d = optimal.coordinate_exchange(terms, n_runs=4, bounds=[(-1, 1)] * 2, rng=np.random.default_rng(0))
>>> round(optimal.d_efficiency(d["X"], terms), 6)
1.0
"""

from __future__ import annotations

import math

import numpy as np

from . import linmod


def information(X, terms) -> np.ndarray:
    M = linmod.polynomial_matrix(X, terms)
    return M.T @ M


def d_criterion(X, terms) -> float:
    """log det(X'X)."""
    s, ld = np.linalg.slogdet(information(X, terms))
    return float(ld) if s > 0 else -math.inf


def a_criterion(X, terms) -> float:
    """-trace((X'X)^-1): larger is better."""
    try:
        return -float(np.trace(np.linalg.inv(information(X, terms))))
    except np.linalg.LinAlgError:
        return -math.inf


def i_criterion(X, terms, bounds, n_mc: int = 2000, rng=None) -> float:
    """-average scaled prediction variance over the region (larger is better), by Monte Carlo."""
    rng = rng if rng is not None else np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(lo, hi, n_mc) for lo, hi in bounds])
    try:
        XtXi = np.linalg.inv(information(X, terms))
    except np.linalg.LinAlgError:
        return -math.inf
    Mp = linmod.polynomial_matrix(pts, terms)
    return -float(np.mean(np.sum((Mp @ XtXi) * Mp, axis=1)))


def g_criterion(X, terms, bounds, n_mc: int = 2000, rng=None) -> float:
    """-max scaled prediction variance over the region."""
    rng = rng if rng is not None else np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(lo, hi, n_mc) for lo, hi in bounds])
    try:
        XtXi = np.linalg.inv(information(X, terms))
    except np.linalg.LinAlgError:
        return -math.inf
    Mp = linmod.polynomial_matrix(pts, terms)
    return -float(np.max(np.sum((Mp @ XtXi) * Mp, axis=1)))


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
    """Coordinate exchange (Meyer and Nachtsheim 1995): start from random designs, and repeatedly move each
    coordinate of each run to the grid value that most improves the criterion. `fixed`: rows that must stay
    in the design (augmentation)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    k = len(bounds)
    grids = [np.linspace(lo, hi, levels) for lo, hi in bounds]
    fixed = np.zeros((0, k)) if fixed is None else np.asarray(fixed, float)

    def score(X):
        if criterion == "D":
            return d_criterion(X, terms)
        if criterion == "A":
            return a_criterion(X, terms)
        if criterion == "I":
            return i_criterion(X, terms, bounds, 500, np.random.default_rng(1))
        return g_criterion(X, terms, bounds, 500, np.random.default_rng(1))

    best, best_val = None, -math.inf
    for _ in range(n_starts):
        Xf = np.column_stack([rng.choice(g, n_runs) for g in grids])
        X = np.vstack([fixed, Xf])
        val = score(X)
        for _ in range(max_passes):
            improved = False
            for i in range(len(fixed), len(X)):
                for j in range(k):
                    cur = X[i, j]
                    for v in grids[j]:
                        if v == cur:
                            continue
                        X[i, j] = v
                        nv = score(X)
                        if nv > val + 1e-12:
                            val, cur, improved = nv, v, True
                        else:
                            X[i, j] = cur
            if not improved:
                break
        if val > best_val:
            best, best_val = X.copy(), val
    return {"X": best, "criterion": criterion, "value": best_val, "n_runs": len(best)}


def d_efficiency(X, terms, reference=None) -> float:
    """D-efficiency relative to a reference design (default: the continuous optimum bound using |X'X/N|^(1/p)
    of the reference, or 1 if none): (|M_X|/|M_ref|)^(1/p) with M = X'X/N."""
    M = linmod.polynomial_matrix(X, terms)
    p = M.shape[1]
    s, ld = np.linalg.slogdet(M.T @ M / len(M))
    if reference is None:
        return float(math.exp(ld / p)) if s > 0 else 0.0
    Mr = linmod.polynomial_matrix(reference, terms)
    sr, ldr = np.linalg.slogdet(Mr.T @ Mr / len(Mr))
    return float(math.exp((ld - ldr) / p)) if s > 0 else 0.0


def a_efficiency(X, terms, reference) -> float:
    M, Mr = linmod.polynomial_matrix(X, terms), linmod.polynomial_matrix(reference, terms)
    return float(np.trace(np.linalg.inv(Mr.T @ Mr / len(Mr))) / np.trace(np.linalg.inv(M.T @ M / len(M))))


def augment(X_existing, terms, n_new: int, bounds, criterion: str = "D", rng=None, **kw) -> dict:
    """Add n_new runs to an existing design, chosen to maximise the criterion given the existing rows."""
    return coordinate_exchange(terms, n_new, bounds, criterion, rng=rng, fixed=X_existing, **kw)


def leverage_profile(X, terms) -> np.ndarray:
    M = linmod.polynomial_matrix(X, terms)
    return np.sum((M @ np.linalg.inv(M.T @ M)) * M, axis=1)
