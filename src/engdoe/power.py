"""Power and sample size for designed experiments: the power of a t test of a factorial effect, the number
of replicates needed to detect an effect of given size, the power of the one-way ANOVA F test (noncentral F),
and the operating-characteristic curves used in the textbooks.

>>> from engdoe import power
>>> round(power.effect_power(delta=2.0, sigma=1.0, n_runs=8, replicates=2), 3)
0.937
"""

from __future__ import annotations

import math

import numpy as np

from .special import f_ppf, ncf_cdf, nct_cdf, t_ppf


def effect_power(
    delta: float, sigma: float, n_runs: int, replicates: int = 1, df: int | None = None, alpha: float = 0.05
) -> float:
    """Power to detect a two-level effect of size delta (difference between the two means) in a design with
    n_runs x replicates observations, where the effect estimate has variance 4 sigma^2 / N. df defaults to
    the pure-error df n_runs (replicates - 1), or N - n_runs - ... for an unreplicated design give df explicitly."""
    N = n_runs * replicates
    se = 2 * sigma / math.sqrt(N)
    ncp = delta / se
    nu = df if df is not None else n_runs * (replicates - 1)
    if nu <= 0:
        raise ValueError("no degrees of freedom for error: give df or replicate")
    tc = t_ppf(1 - alpha / 2, nu)
    return float(1 - nct_cdf(tc, nu, ncp) + nct_cdf(-tc, nu, ncp))


def replicates_for_power(
    delta: float, sigma: float, n_runs: int, target: float = 0.9, alpha: float = 0.05, max_reps: int = 50
) -> int:
    for r in range(2, max_reps + 1):
        if effect_power(delta, sigma, n_runs, r, alpha=alpha) >= target:
            return r
    return max_reps


def anova_power(a: int, n: int, effect_ss: float, sigma: float, alpha: float = 0.05) -> float:
    """Power of the one-way F test with a groups and n per group when sum(tau_i^2) = effect_ss:
    noncentrality lambda = n sum(tau^2) / sigma^2."""
    lam = n * effect_ss / sigma**2
    fc = f_ppf(1 - alpha, a - 1, a * (n - 1))
    return float(1 - ncf_cdf(fc, a - 1, a * (n - 1), lam))


def anova_sample_size(
    a: int, effect_ss: float, sigma: float, target: float = 0.9, alpha: float = 0.05, max_n: int = 200
) -> int:
    for n in range(2, max_n + 1):
        if anova_power(a, n, effect_ss, sigma, alpha) >= target:
            return n
    return max_n


def oc_curve(a: int, n: int, phi_values, alpha: float = 0.05) -> np.ndarray:
    """Operating characteristic: beta = P(accept H0) against Phi = sqrt(n sum tau^2 / (a sigma^2))."""
    out = []
    for phi in phi_values:
        lam = a * phi**2
        fc = f_ppf(1 - alpha, a - 1, a * (n - 1))
        out.append(ncf_cdf(fc, a - 1, a * (n - 1), lam))
    return np.array(out)


def detectable_effect(sigma: float, n_runs: int, replicates: int, target: float = 0.9, alpha: float = 0.05) -> float:
    """Smallest effect size detectable with the target power, by bisection."""
    lo, hi = 0.0, 20 * sigma
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if effect_power(mid, sigma, n_runs, replicates, alpha=alpha) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
