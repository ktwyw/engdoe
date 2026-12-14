"""Response-surface methodology: central composite and Box-Behnken designs, the second-order model, its
canonical analysis (stationary point, eigenvalues, nature of the surface), exact spectral ridge analysis
(Hoerl 1959; Draper 1963), the path of steepest ascent from a first-order model, and prediction-variance
profiles for comparing designs.

>>> from engdoe import rsm
>>> rsm.central_composite(2)["X"].shape
(13, 2)
"""

from __future__ import annotations

import math

import numpy as np

from . import linmod
from .factorial import full_factorial

# Box & Behnken (1960), Technometrics 2(4), 455-475: incomplete-block triples for k = 6 (Table 5, 48 + nc runs)
# and k = 7 (Table 6, Fano-plane BIBD(7, 3, 1), 56 + nc rotatable runs).
_BB_TRIPLES_6 = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (0, 3, 4), (1, 4, 5), (0, 2, 5))
_BB_TRIPLES_7 = ((0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (0, 4, 5), (1, 5, 6), (0, 2, 6))


def central_composite(k: int, alpha: str | float = "rotatable", n_center: int = 5, fraction=None) -> dict:
    """CCD: 2^k factorial (or a given fractional matrix), 2k axial points at +-alpha, n_center centre runs.
    alpha: 'rotatable' = (nF)^(1/4), 'face' = 1, 'orthogonal' = chosen so that the mean-centered pure
    quadratic columns (x_i^2 - mean(x_i^2)) are mutually orthogonal, or a positive number."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if n_center < 0:
        raise ValueError("n_center must be non-negative")
    F = full_factorial(k) if fraction is None else np.asarray(fraction, int)
    nF = len(F)
    if alpha == "rotatable":
        a = nF**0.25
    elif alpha == "face":
        a = 1.0
    elif alpha == "orthogonal":
        N = nF + 2 * k + n_center
        val = (math.sqrt(N * nF) - nF) / 2.0
        if val <= 0:
            raise ValueError("Orthogonal CCD requires n_center >= 1 (or 2*k > 0) so sqrt(N*nF) > nF")
        a = math.sqrt(val)
    else:
        a = float(alpha)
        if a <= 0:
            raise ValueError("alpha must be positive")
    axial = np.zeros((2 * k, k))
    for j in range(k):
        axial[2 * j, j], axial[2 * j + 1, j] = -a, a
    X = np.vstack([F, axial, np.zeros((n_center, k))])
    return {"X": X, "alpha": a, "n_factorial": nF, "n_axial": 2 * k, "n_center": n_center, "kind": "ccd"}


def box_behnken(k: int, n_center: int = 3) -> dict:
    """Box-Behnken (1960) three-level second-order design for 3 <= k <= 7 (no extreme corner runs):
    for k in {3, 4, 5}, 2^2 factorials on every pair of factors; for k = 6, 6 incomplete blocks of 2^3
    factorials (48 + n_center runs); for k = 7, 7 BIBD(7, 3, 1) blocks of 2^3 factorials (56 + n_center
    rotatable runs)."""
    if not (3 <= k <= 7):
        raise ValueError("box_behnken is defined for 3 <= k <= 7")
    if n_center < 1:
        raise ValueError("box_behnken requires n_center >= 1 to prevent pure-quadratic singularity")
    rows = []
    if k <= 5:
        for i in range(k):
            for j in range(i + 1, k):
                for a in (-1.0, 1.0):
                    for b in (-1.0, 1.0):
                        r = np.zeros(k)
                        r[i], r[j] = a, b
                        rows.append(r)
    else:
        triples = _BB_TRIPLES_6 if k == 6 else _BB_TRIPLES_7
        cube3 = full_factorial(3).astype(float)
        for idx_triple in triples:
            for corner in cube3:
                r = np.zeros(k)
                r[list(idx_triple)] = corner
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
    b0 = float(r["coef"][0])
    b = np.zeros(k)
    B = np.zeros((k, k))
    for e, c in zip(r["terms"], r["coef"]):
        nz = [j for j, p in enumerate(e) if p]
        if sum(e) == 1:
            b[nz[0]] = c
        elif sum(e) == 2 and len(nz) == 1:
            B[nz[0], nz[0]] = c
        elif sum(e) == 2:
            B[nz[0], nz[1]] = B[nz[1], nz[0]] = c / 2.0
    return b0, b, B


def canonical_analysis(r: dict) -> dict:
    """Stationary point x_s = -B^-1 b / 2, predicted response there, eigenvalues and eigenvectors of B; the
    surface is a maximum if all eigenvalues are negative, a minimum if all positive, a saddle otherwise."""
    b0, b, B = coefficient_matrices(r)
    vals, vecs = np.linalg.eigh(B)
    if vals.size and np.min(np.abs(vals)) <= 1e-13 * (1.0 + float(np.max(np.abs(vals)))):
        raise np.linalg.LinAlgError(
            "Quadratic matrix B is singular (planar or stationary-ridge surface); use ridge_analysis"
        )
    xs = -0.5 * np.linalg.solve(B, b)
    ys = b0 + 0.5 * float(b @ xs)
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


def _solve_sphere_quadratic_max(b0: float, b: np.ndarray, B: np.ndarray, R: float) -> tuple[np.ndarray, float]:
    """Exact global maximum of b0 + b'x + x'Bx on ||x|| = R via spectral secular solver (Hoerl 1959; Draper 1963)."""
    k = len(b)
    if R < 0:
        raise ValueError("Radius R must be non-negative")
    if R == 0.0:
        return np.zeros(k), float(b0)

    vals, vecs = np.linalg.eigh(B)
    bt = vecs.T @ b
    lam_max = float(vals[-1])
    tol_eig = 1e-13 * (1.0 + abs(lam_max))
    top_mask = np.abs(vals - lam_max) <= tol_eig
    rest_mask = ~top_mask
    bt_top_norm = float(np.linalg.norm(bt[top_mask]))
    b_norm = float(np.linalg.norm(bt))

    if bt_top_norm <= 1e-14 * (1.0 + b_norm):
        # Degenerate secular regime: projection of b onto top eigenspace is zero.
        if np.any(rest_mask):
            w_rest = -0.5 * bt[rest_mask] / (vals[rest_mask] - lam_max)
            norm_rest = float(np.linalg.norm(w_rest))
        else:
            w_rest = np.zeros(0)
            norm_rest = 0.0
        if norm_rest <= R + 1e-14 * R:
            w = np.zeros(k)
            w[rest_mask] = w_rest
            top_indices = np.flatnonzero(top_mask)
            w[top_indices[0]] = math.sqrt(max(0.0, R * R - norm_rest * norm_rest))
            x = vecs @ w
            return x, float(b0 + x @ b + x @ B @ x)
        # Otherwise norm_rest > R, so a unique root exists strictly above lam_max
        d_lo = 1e-15 * max(1.0, abs(lam_max), b_norm / R)
        d_hi = max(b_norm / (2.0 * R), d_lo * 10.0)
    else:
        # Exact tight analytical bracket for delta = mu - lam_max > 0:
        # bt_top_norm / (2 R) <= delta <= ||b|| / (2 R)
        d_lo = 0.999 * bt_top_norm / (2.0 * R)
        d_hi = 1.001 * b_norm / (2.0 * R)

    shifts = vals - lam_max  # <= 0, and exact 0.0 on top eigenspace (avoids lam_max + delta cancellation)

    def norm_at_delta(delta: float) -> float:
        denom = shifts - delta
        w = -0.5 * bt / denom
        return float(np.linalg.norm(w))

    while norm_at_delta(d_lo) < R and d_lo > 1e-300:
        d_hi = d_lo
        d_lo *= 0.5
    while norm_at_delta(d_hi) > R:
        d_lo = d_hi
        d_hi *= 2.0

    delta = 0.5 * (d_lo + d_hi)
    for _ in range(100):
        denom = shifts - delta
        w = -0.5 * bt / denom
        f_val = float(np.linalg.norm(w)) - R
        if abs(f_val) <= 1e-14 * R or (d_hi - d_lo) <= 1e-15 * max(delta, 1e-300):
            break
        if f_val > 0.0:
            d_lo = delta
        else:
            d_hi = delta
        nrm = f_val + R
        deriv = float(np.sum((w * w) / denom)) / nrm if nrm > 0 else 0.0
        step = delta - f_val / deriv if deriv < 0.0 else 0.5 * (d_lo + d_hi)
        delta = step if d_lo < step < d_hi else 0.5 * (d_lo + d_hi)

    w = -0.5 * bt / (shifts - delta)
    x = vecs @ w
    return x, float(b0 + x @ b + x @ B @ x)


def ridge_analysis(r: dict, radii, maximize: bool = True, n_grid: int = 4000, rng=None) -> dict:
    """Exact spectral ridge analysis (Hoerl 1959; Draper 1963): for each radius R >= 0, solve the global
    constrained quadratic optimum on the sphere ||x|| = R including boundary-eigenspace degeneracies."""
    del n_grid, rng  # retained for backward signature compatibility
    b0, b, B = coefficient_matrices(r)
    out = []
    for R in radii:
        Rf = float(R)
        if maximize:
            x, y_opt = _solve_sphere_quadratic_max(b0, b, B, Rf)
        else:
            x, neg_y = _solve_sphere_quadratic_max(-b0, -b, -B, Rf)
            y_opt = -neg_y
        out.append((Rf, x, y_opt))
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
    base_pt = np.zeros(len(b)) if base is None else np.asarray(base, float)
    denom = abs(float(b[step_factor_index]))
    if denom == 0.0:
        if np.all(b == 0.0):
            return np.tile(base_pt, (n_steps + 1, 1))
        raise ValueError(f"Reference factor index {step_factor_index} has zero slope; choose a non-zero factor")
    d = b / denom * step
    return np.array([base_pt + i * d for i in range(n_steps + 1)])


def prediction_variance(X, terms, points) -> np.ndarray:
    """Scaled prediction variance N f(x)'(M'M)^-1 f(x) of a design for a model at given points."""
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
    return bool(np.all(v["max"] - v["min"] < tol * (1.0 + v["max"])))
