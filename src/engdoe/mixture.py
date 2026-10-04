"""Mixture experiments: simplex-lattice and simplex-centroid designs, Scheffé canonical polynomials
(linear, quadratic, special cubic), fitting, extreme vertices of a region with lower and upper bounds,
pseudo-components, Cox-direction trace plots, and prediction over the simplex for contour plots.

>>> from engdoe import mixture as mx
>>> mx.simplex_lattice(3, 2).shape
(6, 3)
"""

from __future__ import annotations

import itertools

import numpy as np

from . import linmod


def simplex_lattice(q: int, m: int) -> np.ndarray:
    """{q, m} simplex-lattice: all points with proportions in {0, 1/m, ..., 1} summing to 1."""
    pts = []
    for combo in itertools.product(range(m + 1), repeat=q):
        if sum(combo) == m:
            pts.append([c / m for c in combo])
    return np.array(sorted(pts, reverse=True))


def simplex_centroid(q: int) -> np.ndarray:
    """Simplex-centroid: the centroids of every face - 2^q - 1 points."""
    pts = []
    for r in range(1, q + 1):
        for combo in itertools.combinations(range(q), r):
            x = np.zeros(q)
            x[list(combo)] = 1 / r
            pts.append(x)
    return np.array(pts)


def augmented(q: int, m: int = 2) -> np.ndarray:
    """Simplex lattice plus the overall centroid and the axial points halfway between the centroid and
    each vertex (Cornell's augmented design)."""
    L = simplex_lattice(q, m)
    c = np.full((1, q), 1 / q)
    axial = np.array([(np.eye(q)[j] + c[0]) / 2 for j in range(q)])
    return np.vstack([L, c, axial])


def scheffe_terms(q: int, order: str = "quadratic") -> list[tuple]:
    """Exponent tuples of the Scheffé model: linear (x_i), quadratic (+ x_i x_j), special cubic (+ x_i x_j x_k)."""
    terms = [tuple(1 if j == i else 0 for j in range(q)) for i in range(q)]
    if order in ("quadratic", "special_cubic"):
        for i, j in itertools.combinations(range(q), 2):
            e = [0] * q
            e[i] = e[j] = 1
            terms.append(tuple(e))
    if order == "special_cubic":
        for combo in itertools.combinations(range(q), 3):
            e = [0] * q
            for c in combo:
                e[c] = 1
            terms.append(tuple(e))
    return terms


def fit(X, y, order: str = "quadratic", letters=None) -> dict:
    """Fit a Scheffé polynomial (no intercept: the linear terms play that role)."""
    X = np.asarray(X, float)
    q = X.shape[1]
    terms = scheffe_terms(q, order)
    M = linmod.polynomial_matrix(X, terms)
    letters = letters or [chr(65 + j) for j in range(q)]
    names = ["".join(L for L, p in zip(letters, e) if p) for e in terms]
    r = linmod.fit(M, y, names)
    r["terms"] = terms
    r["q"] = q
    r["anova"] = linmod.anova(r, linmod.group_labels(X))
    return r


def predict(r: dict, X_new) -> dict:
    return linmod.predict(r, linmod.polynomial_matrix(np.asarray(X_new, float), r["terms"]))


def extreme_vertices(lower, upper, tol: float = 1e-9) -> np.ndarray:
    """Vertices of the region {x : sum x = 1, lower <= x <= upper} by enumerating bound combinations with one
    free component (McLean and Anderson's XVERT idea)."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    q = len(lower)
    verts = []
    for free in range(q):
        others = [j for j in range(q) if j != free]
        for signs in itertools.product([0, 1], repeat=q - 1):
            x = np.zeros(q)
            for j, s in zip(others, signs):
                x[j] = upper[j] if s else lower[j]
            x[free] = 1 - x[others].sum()
            if lower[free] - tol <= x[free] <= upper[free] + tol:
                verts.append(np.round(x, 10))
    return np.unique(np.array(verts), axis=0) if verts else np.zeros((0, q))


def face_centroids(vertices, max_dim: int | None = None) -> np.ndarray:
    """Centroids of the design region: overall centroid plus centroids of pairs of vertices (edges) and so on."""
    V = np.asarray(vertices, float)
    out = [V.mean(axis=0)]
    for r in range(2, (max_dim or 2) + 1):
        for combo in itertools.combinations(range(len(V)), r):
            out.append(V[list(combo)].mean(axis=0))
    return np.unique(np.round(np.array(out), 10), axis=0)


def pseudo_components(X, lower) -> np.ndarray:
    """x'_i = (x_i - L_i) / (1 - sum L) maps a lower-bounded region onto the full simplex."""
    lower = np.asarray(lower, float)
    return (np.asarray(X, float) - lower) / (1 - lower.sum())


def from_pseudo(Xp, lower) -> np.ndarray:
    lower = np.asarray(lower, float)
    return np.asarray(Xp, float) * (1 - lower.sum()) + lower


def cox_trace(r: dict, reference=None, n: int = 41) -> dict:
    """Effect of changing each component along the Cox direction (towards its vertex, others in constant
    proportion) from a reference blend; returns deviations and predicted responses per component."""
    q = r["q"]
    ref = np.full(q, 1 / q) if reference is None else np.asarray(reference, float)
    out = {}
    for i in range(q):
        lo, hi = -ref[i], 1 - ref[i]
        d = np.union1d(np.linspace(lo, hi, n), [0.0])  # always include the reference blend itself
        pts = []
        for dv in d:
            x = ref.copy()
            x[i] = ref[i] + dv
            others = [j for j in range(q) if j != i]
            x[others] = ref[others] * (1 - x[i]) / (1 - ref[i])
            pts.append(x)
        out[i] = {"deviation": d, "predicted": predict(r, np.array(pts))["mean"]}
    return out


def simplex_grid(n: int = 40) -> np.ndarray:
    """Points of a triangular grid on the 3-component simplex (for contour plots)."""
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            pts.append([i / n, j / n, 1 - (i + j) / n])
    return np.array(pts)


def ternary_xy(X) -> np.ndarray:
    """Map 3-component proportions to 2-D plotting coordinates of an equilateral triangle."""
    X = np.asarray(X, float)
    return np.column_stack([X[:, 1] + 0.5 * X[:, 2], X[:, 2] * np.sqrt(3) / 2])
