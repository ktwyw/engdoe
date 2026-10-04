"""Response-surface methodology: central composite and Box-Behnken designs, the second-order model, its
canonical analysis (stationary point, eigenvalues, nature of the surface), ridge analysis, the path of
steepest ascent from a first-order model, and prediction-variance profiles for comparing designs.

>>> from engdoe import rsm
>>> rsm.central_composite(2)["X"].shape
(13, 2)
"""

from __future__ import annotations

import math

import numpy as np

from . import linmod
from .factorial import full_factorial


def central_composite(k: int, alpha: str | float = "rotatable", n_center: int = 5, fraction=None) -> dict:
    """CCD: 2^k factorial (or a given fractional matrix), 2k axial points at +-alpha, n_center centre runs.
    alpha: 'rotatable' = (nF)^(1/4), 'face' = 1, 'orthogonal' = chosen so that the pure quadratic terms are
    orthogonal to the intercept and each other, or a number."""
    F = full_factorial(k) if fraction is None else np.asarray(fraction, int)
    nF = len(F)
    if alpha == "rotatable":
        a = nF**0.25
    elif alpha == "face":
        a = 1.0
    elif alpha == "orthogonal":
        N = nF + 2 * k + n_center
        a = math.sqrt((math.sqrt(N * nF) - nF) / 2)
    else:
        a = float(alpha)
    axial = np.zeros((2 * k, k))
    for j in range(k):
        axial[2 * j, j], axial[2 * j + 1, j] = -a, a
    X = np.vstack([F, axial, np.zeros((n_center, k))])
    return {"X": X, "alpha": a, "n_factorial": nF, "n_axial": 2 * k, "n_center": n_center, "kind": "ccd"}


def box_behnken(k: int, n_center: int = 3) -> dict:
    """Box-Behnken design: for every pair of factors a 2^2 factorial with the others at 0, plus centre runs
    (k = 3..7). Three levels per factor, no corner points."""
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            for a in (-1, 1):
                for b in (-1, 1):
                    r = np.zeros(k)
                    r[i], r[j] = a, b
                    rows.append(r)
    X = np.vstack(rows + [np.zeros((n_center, k))])
    return {"X": X, "n_center": n_center, "kind": "box-behnken"}


def second_order_fit(X, y, letters=None) -> dict:
    """Fit the full second-order model y = b0 + sum b_i x_i + sum b_ij x_i x_j + sum b_ii x_i^2."""
    X = np.asarray(X, float)
    k = X.shape[1]
    terms = linmod.polynomial_terms(k, 2)
    M = linmod.polynomial_matrix(X, terms)
    names = [linmod.term_name(e, letters) for e in terms]
    r = linmod.fit(M, y, names)
    r["terms"] = terms
    r["k"] = k
    r["anova"] = linmod.anova(r, linmod.group_labels(X))
    return r


def coefficient_matrices(r: dict) -> tuple[float, np.ndarray, np.ndarray]:
    """b0, the linear vector b and the symmetric matrix B (diagonal b_ii, off-diagonal b_ij/2) of the fitted
    second-order model."""
    k = r["k"]
    b0 = r["coef"][0]
    b = np.zeros(k)
    B = np.zeros((k, k))
    for e, c in zip(r["terms"], r["coef"]):
        nz = [j for j, p in enumerate(e) if p]
        if sum(e) == 1:
            b[nz[0]] = c
        elif sum(e) == 2 and len(nz) == 1:
            B[nz[0], nz[0]] = c
        elif sum(e) == 2:
            B[nz[0], nz[1]] = B[nz[1], nz[0]] = c / 2
    return b0, b, B


def canonical_analysis(r: dict) -> dict:
    """Stationary point x_s = -B^-1 b / 2, predicted response there, eigenvalues and eigenvectors of B; the
    surface is a maximum if all eigenvalues are negative, a minimum if all positive, a saddle otherwise."""
    b0, b, B = coefficient_matrices(r)
    xs = -0.5 * np.linalg.solve(B, b)
    ys = b0 + 0.5 * b @ xs
    vals, vecs = np.linalg.eigh(B)
    kind = "maximum" if np.all(vals < 0) else "minimum" if np.all(vals > 0) else "saddle"
    return {
        "stationary_point": xs,
        "predicted": float(ys),
        "eigenvalues": vals,
        "eigenvectors": vecs,
        "nature": kind,
        "b": b,
        "B": B,
        "distance": float(np.linalg.norm(xs)),
    }


def ridge_analysis(r: dict, radii, maximize: bool = True, n_grid: int = 4000, rng=None) -> dict:
    """For each radius R, the best predicted response on the sphere |x| = R (random search on the sphere
    with local refinement by the Lagrange condition); the locus of constrained optima."""
    b0, b, B = coefficient_matrices(r)
    k = len(b)
    rng = rng if rng is not None else np.random.default_rng(0)
    out = []
    for R in radii:
        U = rng.standard_normal((n_grid, k))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        P = U * R
        yv = b0 + P @ b + np.sum((P @ B) * P, axis=1)
        i = int(np.argmax(yv) if maximize else np.argmin(yv))
        x = P[i]
        for _ in range(100):  # refine: x = -(B - mu I)^-1 b / 2 with mu chosen to keep |x| = R
            mu_lo, mu_hi = (vals := np.linalg.eigvalsh(B))[-1] + 1e-9, vals[-1] + 1e3
            if not maximize:
                mu_lo, mu_hi = vals[0] - 1e3, vals[0] - 1e-9
            for _ in range(60):
                mu = 0.5 * (mu_lo + mu_hi)
                xm = -0.5 * np.linalg.solve(B - mu * np.eye(k), b)
                if (np.linalg.norm(xm) > R) == maximize:
                    mu_lo = mu
                else:
                    mu_hi = mu
            x = xm
            break
        out.append((R, x, float(b0 + x @ b + x @ B @ x)))
    return {
        "radius": np.array([o[0] for o in out]),
        "x": np.array([o[1] for o in out]),
        "predicted": np.array([o[2] for o in out]),
    }


def steepest_ascent(
    first_order_coef, step_factor_index: int = 0, step: float = 1.0, n_steps: int = 10, base=None
) -> np.ndarray:
    """Points along the path of steepest ascent of a first-order model: direction proportional to the
    coefficients, with the step chosen so that factor `step_factor_index` moves by `step` coded units."""
    b = np.asarray(first_order_coef, float)
    d = b / abs(b[step_factor_index]) * step
    base = np.zeros(len(b)) if base is None else np.asarray(base, float)
    return np.array([base + i * d for i in range(n_steps + 1)])


def prediction_variance(X, terms, points) -> np.ndarray:
    """Scaled prediction variance N x'(X'X)^-1 x of a design for a model at given points."""
    M = linmod.polynomial_matrix(X, terms)
    Mp = linmod.polynomial_matrix(points, terms)
    XtXi = np.linalg.inv(M.T @ M)
    return len(M) * np.sum((Mp @ XtXi) * Mp, axis=1)


def variance_dispersion(X, terms, radii, n_dir: int = 2000, rng=None) -> dict:
    """Variance dispersion graph data: min, mean and max scaled prediction variance on spheres of each radius."""
    X = np.asarray(X, float)
    k = X.shape[1]
    rng = rng if rng is not None else np.random.default_rng(0)
    U = rng.standard_normal((n_dir, k))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    rows = []
    for R in radii:
        v = prediction_variance(X, terms, U * R)
        rows.append((R, v.min(), v.mean(), v.max()))
    return {
        "radius": np.array([r[0] for r in rows]),
        "min": np.array([r[1] for r in rows]),
        "mean": np.array([r[2] for r in rows]),
        "max": np.array([r[3] for r in rows]),
    }


def is_rotatable(X, terms, rng=None, tol: float = 1e-8) -> bool:
    v = variance_dispersion(X, terms, [0.5, 1.0], 500, rng)
    return bool(np.all(v["max"] - v["min"] < tol * (1 + v["max"])))
