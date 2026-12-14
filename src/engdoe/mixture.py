"""Mixture experiments: simplex-lattice and simplex-centroid designs, Scheffe canonical polynomials
(linear, quadratic, special cubic, full cubic), fitting, extreme vertices of a constrained simplex region,
exact Piepel convex-polytope face centroids, pseudo-components, Cox-direction trace plots, and ternary
simplex plotting coordinates.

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
    if q < 2 or m < 1:
        raise ValueError("Require q >= 2 components and degree m >= 1")
    pts = []
    for combo in itertools.product(range(m + 1), repeat=q):
        if sum(combo) == m:
            pts.append([c / m for c in combo])
    return np.array(sorted(pts, reverse=True))


def simplex_centroid(q: int) -> np.ndarray:
    """Simplex-centroid: the centroids of every face - 2^q - 1 points."""
    if q < 2:
        raise ValueError("Require q >= 2 components")
    pts = []
    for r in range(1, q + 1):
        for combo in itertools.combinations(range(q), r):
            x = np.zeros(q)
            x[list(combo)] = 1.0 / r
            pts.append(x)
    return np.array(pts)


def augmented(q: int, m: int = 2) -> np.ndarray:
    """Simplex lattice plus the overall centroid and the axial points halfway between the centroid and
    each vertex (Cornell's simplex-axial check design)."""
    L = simplex_lattice(q, m)
    c = np.full((1, q), 1.0 / q)
    axial = np.array([(np.eye(q)[j] + c[0]) / 2.0 for j in range(q)])
    return np.vstack([L, c, axial])


def scheffe_terms(q: int, order: str = "quadratic") -> list[tuple]:
    """Exponent tuples spanning the Scheffe canonical mixture model of given order:
    'linear' (q terms), 'quadratic' (+ C(q,2) pairs), 'special_cubic' (+ C(q,3) triples),
    or 'full_cubic' (+ C(q,2) asymmetric cubic terms x_i^2 x_j + C(q,3) triples, total C(q+2, 3))."""
    if q < 2:
        raise ValueError("Require q >= 2 components")
    if order not in ("linear", "quadratic", "special_cubic", "full_cubic"):
        raise ValueError("order must be 'linear', 'quadratic', 'special_cubic', or 'full_cubic'")
    terms = [tuple(1 if j == i else 0 for j in range(q)) for i in range(q)]
    if order in ("quadratic", "special_cubic", "full_cubic"):
        for i, j in itertools.combinations(range(q), 2):
            e = [0] * q
            e[i] = e[j] = 1
            terms.append(tuple(e))
    if order == "full_cubic":
        for i, j in itertools.combinations(range(q), 2):
            e = [0] * q
            e[i], e[j] = 2, 1
            terms.append(tuple(e))
    if order in ("special_cubic", "full_cubic"):
        for combo in itertools.combinations(range(q), 3):
            e = [0] * q
            for c in combo:
                e[c] = 1
            terms.append(tuple(e))
    return terms


def _scheffe_term_name(e: tuple, letters: list[str]) -> str:
    return "".join(f"{L}{'^' + str(p) if p > 1 else ''}" for L, p in zip(letters, e) if p)


def fit(X, y, order: str = "quadratic", letters=None, normalize: bool = False) -> dict:
    """Fit a Scheffe canonical polynomial (no separate intercept column: sum_i x_i = 1).
    When `normalize=False` (default), row sums must close to 1 within ~1e-9 for the constant vector 1 to lie
    in col(M) and yield centered TSS/R^2; pass `normalize=True` to renormalize rounded or unclosed proportions."""
    X = np.asarray(X, float)
    if normalize:
        row_sums = X.sum(axis=1, keepdims=True)
        if np.any(row_sums <= 0):
            raise ValueError("Mixture row sums must be strictly positive to normalize")
        X = X / row_sums
    q = X.shape[1]
    max_dev = float(np.max(np.abs(X.sum(axis=1) - 1.0)))
    terms = scheffe_terms(q, order)
    M = linmod.polynomial_matrix(X, terms)
    letters = letters or [chr(65 + j) for j in range(q)]
    names = [_scheffe_term_name(e, letters) for e in terms]
    r = linmod.fit(M, y, names)
    r["terms"] = terms
    r["q"] = q
    r["order"] = order
    r["simplex_max_deviation"] = max_dev
    r["anova"] = linmod.anova(r, linmod.group_labels(X))
    return r


def predict(r: dict, X_new) -> dict:
    return linmod.predict(r, linmod.polynomial_matrix(np.asarray(X_new, float), r["terms"]))


def extreme_vertices(lower, upper, tol: float = 1e-9) -> np.ndarray:
    """Extreme vertices of {x : sum x = 1, lower <= x <= upper} (McLean & Anderson 1966)."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.ndim != 1 or upper.ndim != 1 or len(lower) != len(upper):
        raise ValueError("lower and upper must be 1-D arrays of equal length")
    q = len(lower)
    if np.any(lower > upper + tol) or lower.sum() > 1.0 + tol or upper.sum() < 1.0 - tol:
        return np.zeros((0, q))
    verts = []
    for free in range(q):
        others = [j for j in range(q) if j != free]
        for signs in itertools.product([0, 1], repeat=q - 1):
            x = np.zeros(q)
            for j, s in zip(others, signs):
                x[j] = upper[j] if s else lower[j]
            x[free] = 1.0 - x[others].sum()
            if np.all(x >= lower - tol) and np.all(x <= upper + tol):
                x_clamped = np.clip(x, lower, upper)
                x_clamped /= x_clamped.sum()
                verts.append(np.round(x_clamped, 10))
    return np.unique(np.array(verts), axis=0) if verts else np.zeros((0, q))


def _affine_dim(pts: np.ndarray, tol: float = 1e-8) -> int:
    if len(pts) <= 1:
        return 0
    sv = np.linalg.svd(pts[1:] - pts[0], compute_uv=False)
    return int(np.sum(sv > tol))


def face_centroids(
    vertices,
    max_dim: int | None = None,
    lower=None,
    upper=None,
    tol: float = 1e-8,
) -> np.ndarray:
    """Centroids of the constrained mixture polytope (Piepel 1988): overall centroid plus true boundary
    face centroids (1-D edges for `max_dim=2` or default, 2-D faces for `max_dim=3`, etc.) without
    averaging interior chords between opposite non-adjacent vertices."""
    V = np.asarray(vertices, float)
    if len(V) == 0:
        return V.copy()
    D = _affine_dim(V, tol=tol)
    out = [V.mean(axis=0)]
    if D <= 1:
        return np.round(np.array(out), 10)

    # max_dim historically specified vertex-subset order r >= 2 (r=2 -> 1-D edges, r=3 -> up to 2-D faces)
    max_face_d = min(D - 1, (max_dim - 1) if max_dim is not None else 1)
    if max_face_d < 1:
        return np.round(np.array(out), 10)

    q = V.shape[1]
    lo = np.asarray(lower, float) if lower is not None else V.min(axis=0)
    hi = np.asarray(upper, float) if upper is not None else V.max(axis=0)

    # Candidate facets ((D - 1)-faces) lie on active coordinate bound hyperplanes x_j = lo_j or x_j = hi_j
    facets: list[frozenset[int]] = []
    seen_facets: set[frozenset[int]] = set()
    for j in range(q):
        for bound_val in (lo[j], hi[j]):
            idx = frozenset(np.flatnonzero(np.abs(V[:, j] - bound_val) <= tol).tolist())
            if len(idx) >= D and idx not in seen_facets:
                if _affine_dim(V[sorted(idx)], tol=tol) == D - 1:
                    seen_facets.add(idx)
                    facets.append(idx)

    # Build lower-dimensional faces by intersecting facets from d = D - 1 down to 1
    faces_by_dim: dict[int, set[frozenset[int]]] = {D - 1: set(facets)}
    for d in range(D - 2, 0, -1):
        faces_d: set[frozenset[int]] = set()
        higher = list(faces_by_dim[d + 1])
        for f_above in higher:
            for fac in facets:
                inter = f_above & fac
                if len(inter) >= d + 1 and inter not in faces_d:
                    if _affine_dim(V[sorted(inter)], tol=tol) == d:
                        faces_d.add(inter)
        faces_by_dim[d] = faces_d

    for d in range(1, max_face_d + 1):
        for face_idx in sorted(faces_by_dim.get(d, set()), key=sorted):
            out.append(V[sorted(face_idx)].mean(axis=0))

    return np.unique(np.round(np.array(out), 10), axis=0)


def pseudo_components(X, lower) -> np.ndarray:
    """L-pseudocomponents x'_i = (x_i - L_i) / (1 - sum L) mapping a lower-bounded region into the simplex."""
    lower = np.asarray(lower, float)
    denom = 1.0 - float(lower.sum())
    if denom <= 0:
        raise ValueError("sum(lower) must be strictly less than 1")
    return (np.asarray(X, float) - lower) / denom


def from_pseudo(Xp, lower) -> np.ndarray:
    lower = np.asarray(lower, float)
    return np.asarray(Xp, float) * (1.0 - float(lower.sum())) + lower


def cox_trace(r: dict, reference=None, n: int = 41) -> dict:
    """Effect of changing each component along the Cox (1971) direction (towards its pure vertex, holding
    other components in constant proportion) from an interior or boundary reference blend."""
    q = r["q"]
    ref = np.full(q, 1.0 / q) if reference is None else np.asarray(reference, float)
    if len(ref) != q or np.any(ref < -1e-12) or abs(float(ref.sum()) - 1.0) > 1e-6:
        raise ValueError("reference blend must have q non-negative proportions summing to 1")
    out = {}
    for i in range(q):
        others = [j for j in range(q) if j != i]
        rem = 1.0 - float(ref[i])
        if rem <= 1e-12:
            # At pure vertex x_i = 1, other proportions are zero; use equal proportions along ray to centroid
            weights = np.full(q - 1, 1.0 / (q - 1))
        else:
            weights = ref[others] / rem
        lo, hi = -float(ref[i]), 1.0 - float(ref[i])
        d = np.union1d(np.linspace(lo, hi, n), [0.0])
        pts = []
        for dv in d:
            x = np.empty(q, float)
            x[i] = ref[i] + dv
            x[others] = weights * (1.0 - x[i])
            pts.append(x)
        out[i] = {"deviation": d, "predicted": predict(r, np.array(pts))["mean"], "points": np.array(pts)}
    return out


def simplex_grid(n: int = 40) -> np.ndarray:
    """Points of a triangular grid on the 3-component simplex (for contour plots)."""
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            pts.append([i / n, j / n, 1.0 - (i + j) / n])
    return np.array(pts)


def ternary_xy(X) -> np.ndarray:
    """Map 3-component proportions (x1, x2, x3) to 2-D equilateral-triangle coordinates:
    pure x1 -> (0, 0) bottom-left, pure x2 -> (1, 0) bottom-right, pure x3 -> (0.5, sqrt(3)/2) apex."""
    X = np.atleast_2d(np.asarray(X, float))
    return np.column_stack([X[:, 1] + 0.5 * X[:, 2], X[:, 2] * (np.sqrt(3.0) / 2.0)])
