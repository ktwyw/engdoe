"""Screening designs: Plackett-Burman (Hadamard-based, 12, 20, 24 runs), definitive screening designs
(Jones and Nachtsheim 2011, conference-matrix construction for small k), and the correlation and alias
diagnostics that tell these designs apart from regular fractions.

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


def plackett_burman(k: int) -> np.ndarray:
    """Plackett-Burman design for k factors in N = 4, 8, 12, 16, 20 or 24 runs (the smallest multiple of 4
    above k; the published generating rows for 12, 20, 24 and the Sylvester Hadamard matrix for powers of 2);
    extra columns are dropped."""
    N = 4 * ((k + 1 + 3) // 4)
    if N & (N - 1) == 0:  # 4, 8, 16: the Plackett-Burman design is the Sylvester Hadamard (a regular fraction)
        return hadamard_design(k)
    if N not in _PB_ROWS:
        raise ValueError("this implementation covers 12, 20 and 24 runs (k <= 23) besides the powers of two")
    row = np.array([1 if ch == "+" else -1 for ch in _PB_ROWS[N]])
    rows = [np.roll(row, i) for i in range(N - 1)] + [-np.ones(N - 1, int)]
    return np.array(rows)[:, :k].astype(int)


def hadamard_design(k: int) -> np.ndarray:
    """Sylvester Hadamard matrix of order 2^m (a regular fraction) for comparison, k columns."""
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
    construction from GF(n - 1) for n - 1 a prime or 9: n = 6, 8, 10, 12, 14, 18, 20, 24."""
    q = n - 1
    if q not in (5, 7, 9, 11, 13, 17, 19, 23):
        raise ValueError("conference matrix not available for this order")
    els, sub, chi = _gf_elements(q)
    Q = np.array([[chi(sub(b, a)) for b in els] for a in els])
    C = np.zeros((n, n), int)
    C[0, 1:] = 1
    C[1:, 1:] = Q
    C[1:, 0] = 1 if q % 4 == 1 else -1  # symmetric for q = 1 mod 4, skew for q = 3 mod 4
    return C


def definitive_screening(k: int) -> np.ndarray:
    """Definitive screening design for k factors (k <= 24): fold-over of a conference matrix of order k
    (k + 1 if k is odd, dropping a column) plus a centre run - 2k + 1 (or 2k + 3) runs with three levels
    per factor, main effects orthogonal to each other and to all two-factor interactions."""
    if k % 2:
        k_use = k + 1
    else:
        k_use = k
    C = conference_matrix(k_use)
    D = np.vstack([C, -C, np.zeros((1, k_use), int)])
    return D[:, :k]


def column_correlations(X) -> np.ndarray:
    """Correlation matrix of the design columns (main effects); zero off-diagonal means orthogonal."""
    X = np.asarray(X, float)
    Xc = X - X.mean(axis=0)
    return np.corrcoef(Xc.T)


def alias_matrix(X, model_cols, alias_cols) -> np.ndarray:
    """Alias matrix A = (X1'X1)^-1 X1'X2: the bias of the fitted model terms (X1) caused by omitted terms
    (X2). Zero rows mean the omitted terms do not bias that estimate."""
    X1, X2 = np.asarray(model_cols, float), np.asarray(alias_cols, float)
    return np.linalg.solve(X1.T @ X1, X1.T @ X2)


def two_factor_interaction_columns(X) -> tuple[np.ndarray, list[str]]:
    X = np.asarray(X, float)
    k = X.shape[1]
    cols, names = [], []
    for i in range(k):
        for j in range(i + 1, k):
            cols.append(X[:, i] * X[:, j])
            names.append(f"{chr(65 + i)}{chr(65 + j)}")
    return np.column_stack(cols), names
