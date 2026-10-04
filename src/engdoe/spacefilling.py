"""Space-filling designs for computer experiments: Latin hypercubes (random, maximin-optimised by
exchange), Sobol and Halton sequences (own implementations), uniform random, and the measures used to
compare them: minimum pairwise distance, L2-star discrepancy, and the correlation between columns.

>>> import numpy as np
>>> from engdoe import spacefilling as sf
>>> sf.latin_hypercube(5, 2, np.random.default_rng(0)).shape
(5, 2)
"""

from __future__ import annotations

import itertools
import math

import numpy as np


def latin_hypercube(n: int, k: int, rng, centered: bool = False) -> np.ndarray:
    """LHS in [0, 1]^k: each column a random permutation of the n strata, with a random (or central) point in each."""
    X = np.empty((n, k))
    for j in range(k):
        perm = rng.permutation(n)
        u = 0.5 * np.ones(n) if centered else rng.random(n)
        X[:, j] = (perm + u) / n
    return X


def min_distance(X) -> float:
    X = np.asarray(X, float)
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    return float(d[np.triu_indices(len(X), 1)].min())


def maximin_lhs(n: int, k: int, rng, n_iter: int = 2000) -> np.ndarray:
    """Improve a centred LHS by swapping pairs of values within a column when the minimum distance grows."""
    X = latin_hypercube(n, k, rng, centered=True)
    best = min_distance(X)
    for _ in range(n_iter):
        j = rng.integers(k)
        a, b = rng.choice(n, 2, replace=False)
        X[a, j], X[b, j] = X[b, j], X[a, j]
        d = min_distance(X)
        if d >= best:
            best = d
        else:
            X[a, j], X[b, j] = X[b, j], X[a, j]
    return X


def van_der_corput(n: int, base: int = 2) -> np.ndarray:
    out = np.empty(n)
    for i in range(n):
        x, f, m = 0.0, 1.0 / base, i
        while m > 0:
            x += f * (m % base)
            m //= base
            f /= base
        out[i] = x
    return out


def halton(n: int, k: int) -> np.ndarray:
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47][:k]
    return np.column_stack([van_der_corput(n, p) for p in primes])


_SOBOL_DIRS = {  # (s, a, m) for the first few dimensions (Joe & Kuo new-joe-kuo-6.21201)
    2: (1, 0, [1]),
    3: (2, 1, [1, 3]),
    4: (3, 1, [1, 3, 1]),
    5: (3, 2, [1, 1, 1]),
    6: (4, 1, [1, 1, 3, 3]),
    7: (4, 4, [1, 3, 5, 13]),
    8: (5, 2, [1, 1, 5, 5, 17]),
}


def sobol(n: int, k: int, bits: int = 30) -> np.ndarray:
    """Sobol points (Bratley-Fox/Joe-Kuo construction) for k <= 8 dimensions."""
    if k > 8:
        raise ValueError("this implementation supports up to 8 dimensions")
    V = np.zeros((k, bits), dtype=np.int64)
    V[0] = 1 << (bits - np.arange(1, bits + 1))
    for j in range(1, k):
        s, a, m = _SOBOL_DIRS[j + 1]
        m = list(m)
        for i in range(s):
            V[j, i] = m[i] << (bits - i - 1)
        for i in range(s, bits):
            V[j, i] = V[j, i - s] ^ (V[j, i - s] >> s)
            for t in range(1, s):
                V[j, i] ^= ((a >> (s - 1 - t)) & 1) * V[j, i - t]
    X = np.zeros((n, k))
    x = np.zeros(k, dtype=np.int64)
    for i in range(1, n):
        c = 0
        v = i - 1
        while v & 1:
            v >>= 1
            c += 1
        x ^= V[:, c]
        X[i] = x / 2**bits
    return X


def l2_star_discrepancy(X) -> float:
    """Warnock's formula for the L2-star discrepancy."""
    X = np.asarray(X, float)
    n, k = X.shape
    t1 = 3.0**-k
    t2 = np.prod(1 - X**2, axis=1).sum() * 2 ** (1 - k) / n
    M = np.ones((n, n))
    for j in range(k):
        M *= 1 - np.maximum(X[:, None, j], X[None, :, j])
    t3 = M.sum() / n**2
    return float(math.sqrt(t1 - t2 + t3))


def max_correlation(X) -> float:
    C = np.corrcoef(np.asarray(X, float).T)
    return float(np.max(np.abs(C - np.eye(len(C)))))


def scale(X01, bounds) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    return lo + np.asarray(X01, float) * (hi - lo)


def grid(k: int, levels: int) -> np.ndarray:
    return np.array(list(itertools.product(np.linspace(0, 1, levels), repeat=k)))
