"""Screening designs: Plackett-Burman (Hadamard-based, 12, 20, 24 runs), definitive screening designs
(Jones & Nachtsheim 2011; Xiao, Lin & Bai 2012 conference-matrix construction for 3 <= k <= 24),
Morris (1991) randomized one-at-a-time elementary effects for high-dimensional models, and correlation /
alias-matrix diagnostics.

>>> from engdoe import screening as sc
>>> sc.plackett_burman(11).shape
(12, 11)
"""

from __future__ import annotations

import numpy as np

_PB_ROWS = {
    12: "++-+++---+-",
    20: "++--++++-+-+----++-",
    24: "+++++-+-++--++--+-+----",
}

_CONF_ORDERS = (4, 6, 8, 10, 12, 14, 18, 20, 24)


def plackett_burman(k: int) -> np.ndarray:
    """Plackett-Burman design for k factors in N = 4, 8, 12, 16, 20 or 24 runs (the smallest multiple of 4
    above k; the published generating rows for 12, 20, 24 and the Sylvester Hadamard matrix for powers of 2);
    extra columns are dropped."""
    if k < 1:
        raise ValueError("k must be at least 1")
    N = 4 * ((k + 1 + 3) // 4)
    if N & (N - 1) == 0:
        return hadamard_design(k)
    if N not in _PB_ROWS:
        raise ValueError("this implementation covers 12, 20 and 24 runs (k <= 23) besides the powers of two")
    row = np.array([1 if ch == "+" else -1 for ch in _PB_ROWS[N]])
    rows = [np.roll(row, i) for i in range(N - 1)] + [-np.ones(N - 1, int)]
    return np.array(rows)[:, :k].astype(int)


def hadamard_design(k: int) -> np.ndarray:
    """Sylvester Hadamard matrix of order 2^m (a regular fraction) for comparison, k columns."""
    if k < 1:
        raise ValueError("k must be at least 1")
    H = np.array([[1]])
    while H.shape[0] < k + 1:
        H = np.block([[H, H], [H, -H]])
    return H[:, 1 : k + 1].astype(int)


def _gf_elements(q: int):
    """Elements and quadratic-residue character of GF(q) for q prime, or q = 9 (GF(3^2) with i^2 = -1)."""
    if q == 9:
        els = [(a, b) for a in range(3) for b in range(3)]
        mul = lambda x, y: ((x[0] * y[0] - x[1] * y[1]) % 3, (x[0] * y[1] + x[1] * y[0]) % 3)  # noqa: E731
        sub = lambda x, y: ((x[0] - y[0]) % 3, (x[1] - y[1]) % 3)  # noqa: E731
        squares = {mul(x, x) for x in els if x != (0, 0)}
        chi = lambda x: 0 if x == (0, 0) else (1 if x in squares else -1)  # noqa: E731
        return els, sub, chi
    els = list(range(q))
    squares = {(i * i) % q for i in range(1, q)}
    return els, (lambda x, y: (x - y) % q), (lambda x: 0 if x == 0 else (1 if x in squares else -1))


def conference_matrix(n: int) -> np.ndarray:
    """Conference matrix of order n (zero diagonal, +-1 elsewhere, C'C = (n - 1) I) by the Paley
    construction from GF(n - 1) for n - 1 a prime or 9: n = 4, 6, 8, 10, 12, 14, 18, 20, 24."""
    q = n - 1
    if q not in (3, 5, 7, 9, 11, 13, 17, 19, 23):
        raise ValueError("conference matrix not available for this order")
    els, sub, chi = _gf_elements(q)
    Q = np.array([[chi(sub(b, a)) for b in els] for a in els])
    C = np.zeros((n, n), int)
    C[0, 1:] = 1
    C[1:, 1:] = Q
    C[1:, 0] = 1 if q % 4 == 1 else -1
    return C


def definitive_screening(k: int) -> np.ndarray:
    """Definitive screening design for k factors (3 <= k <= 24): fold-over of the smallest available
    Paley conference matrix of even order >= k plus a centre run (Jones & Nachtsheim 2011; Xiao, Lin & Bai 2012).
    Main effects are mutually orthogonal and completely orthogonal to all quadratic and two-factor interactions."""
    if not (3 <= k <= 24):
        raise ValueError("definitive_screening supports 3 <= k <= 24")
    target = k + 1 if (k % 2 == 1) else k
    k_use = next(n for n in _CONF_ORDERS if n >= target)
    C = conference_matrix(k_use)
    D = np.vstack([C, -C, np.zeros((1, k_use), int)])
    return D[:, :k]


def column_correlations(X) -> np.ndarray:
    """Correlation matrix of the design columns (main effects); zero off-diagonal means orthogonal."""
    X = np.asarray(X, float)
    Xc = X - X.mean(axis=0)
    return np.corrcoef(Xc.T)


def alias_matrix(X_or_model, model_cols=None, alias_cols=None) -> np.ndarray:
    """Alias matrix A = (X1'X1)^+ X1'X2 giving the bias E[beta_hat_1] - beta_1 = A beta_2 caused by omitted
    columns X2. Accepts either `alias_matrix(X, X1, X2)` or `alias_matrix(X1, X2)`."""
    if alias_cols is None:
        if model_cols is None:
            raise ValueError("Provide (X1, X2) or (X, X1, X2)")
        X1, X2 = np.asarray(X_or_model, float), np.asarray(model_cols, float)
    else:
        X1, X2 = np.asarray(model_cols, float), np.asarray(alias_cols, float)
    A, _, _, _ = np.linalg.lstsq(X1, X2, rcond=None)
    return A


def two_factor_interaction_columns(X) -> tuple[np.ndarray, list[str]]:
    X = np.asarray(X, float)
    k = X.shape[1]
    cols, names = [], []
    for i in range(k):
        for j in range(i + 1, k):
            cols.append(X[:, i] * X[:, j])
            names.append(f"{chr(65 + i)}{chr(65 + j)}")
    return (np.column_stack(cols) if cols else np.zeros((len(X), 0))), names


def morris(
    f,
    k: int,
    bounds=None,
    r: int = 12,
    levels: int = 4,
    rng=None,
) -> dict:
    """Morris (1991) randomized one-at-a-time elementary-effects global sensitivity screening.

    Generates `r` trajectories of `k + 1` points each (`r * (k + 1)` total evaluations) on a `levels`-point
    grid in [0, 1]^k (mapped to `bounds` if supplied) using the symmetric grid step
    delta = levels / (2 * (levels - 1)). Returns `mu`, `mu_star` (Campolongo, Cariboni & Saltelli 2007),
    `sigma`, and the `(r, k)` matrix of elementary effects.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if r < 2:
        raise ValueError("r must be at least 2 trajectories")
    if levels < 4 or (levels % 2 != 0):
        raise ValueError("levels must be an even integer >= 4")
    rng = rng if rng is not None else np.random.default_rng(0)
    delta = levels / (2.0 * (levels - 1))
    base_grid = np.arange(0, levels // 2) / (levels - 1.0)  # ensures x0 + delta <= 1

    if bounds is not None:
        lo = np.array([b[0] for b in bounds], float)
        hi = np.array([b[1] for b in bounds], float)
    else:
        lo = np.zeros(k)
        hi = np.ones(k)

    ee = np.empty((r, k), float)
    n_eval = 0
    for traj in range(r):
        x = rng.choice(base_grid, size=k)
        perm = rng.permutation(k)
        signs = rng.choice([-1.0, 1.0], size=k)
        # Adjust starting point for negative steps so x - delta >= 0
        x = np.where(signs < 0, x + delta, x)
        y_curr = float(f(lo + x * (hi - lo)))
        n_eval += 1
        for idx in perm:
            x_next = x.copy()
            x_next[idx] += signs[idx] * delta
            y_next = float(f(lo + x_next * (hi - lo)))
            n_eval += 1
            ee[traj, idx] = (y_next - y_curr) / (signs[idx] * delta)
            x, y_curr = x_next, y_next

    return {
        "mu": ee.mean(axis=0),
        "mu_star": np.abs(ee).mean(axis=0),
        "sigma": ee.std(axis=0, ddof=1),
        "elementary_effects": ee,
        "delta": delta,
        "n_evals": n_eval,
    }
