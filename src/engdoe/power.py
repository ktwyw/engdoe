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
    n_runs x replicates observations, where the effect estimate has variance 4 sigma^2 / N."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    N = n_runs * replicates
    se = 2.0 * sigma / math.sqrt(N)
    ncp = abs(delta) / se
    nu = df if df is not None else n_runs * (replicates - 1)
    if nu <= 0:
        raise ValueError("no degrees of freedom for error: give df or replicate")
    tc = float(t_ppf(1.0 - alpha / 2.0, nu))
    return float(min(1.0, max(0.0, 1.0 - float(nct_cdf(tc, nu, ncp)) + float(nct_cdf(-tc, nu, ncp)))))


def replicates_for_power(
    delta: float, sigma: float, n_runs: int, target: float = 0.9, alpha: float = 0.05, max_reps: int = 50
) -> int:
    if abs(delta) == 0.0:
        raise ValueError("Cannot reach power > alpha for zero effect size delta == 0")
    for r in range(2, max_reps + 1):
        if effect_power(delta, sigma, n_runs, r, alpha=alpha) >= target:
            return r
    raise ValueError(f"Target power {target} not reached within max_reps={max_reps}; increase max_reps")


def anova_power(a: int, n: int, effect_ss: float, sigma: float, alpha: float = 0.05) -> float:
    """Power of the one-way F test with a groups and n per group when sum(tau_i^2) = effect_ss:
    noncentrality lambda = n sum(tau^2) / sigma^2."""
    if a < 2 or n < 2:
        raise ValueError("Require a >= 2 groups and n >= 2 observations per group")
    if sigma <= 0 or effect_ss < 0:
        raise ValueError("Require sigma > 0 and effect_ss >= 0")
    lam = n * effect_ss / (sigma * sigma)
    fc = float(f_ppf(1.0 - alpha, a - 1, a * (n - 1)))
    return float(min(1.0, max(0.0, 1.0 - float(ncf_cdf(fc, a - 1, a * (n - 1), lam)))))


def anova_sample_size(
    a: int, effect_ss: float, sigma: float, target: float = 0.9, alpha: float = 0.05, max_n: int = 200
) -> int:
    if effect_ss <= 0:
        raise ValueError("effect_ss must be strictly positive to reach power > alpha")
    for n in range(2, max_n + 1):
        if anova_power(a, n, effect_ss, sigma, alpha) >= target:
            return n
    raise ValueError(f"Target power {target} not reached within max_n={max_n}; increase max_n")


def oc_curve(a: int, n: int, phi_values, alpha: float = 0.05) -> np.ndarray:
    """Operating characteristic: beta = P(fail to reject H0) against Phi = sqrt(n sum tau^2 / (a sigma^2))."""
    fc = float(f_ppf(1.0 - alpha, a - 1, a * (n - 1)))
    out = []
    for phi in phi_values:
        lam = a * float(phi) ** 2
        out.append(float(ncf_cdf(fc, a - 1, a * (n - 1), lam)))
    return np.array(out)


def detectable_effect(
    sigma: float, n_runs: int, replicates: int, target: float = 0.9, alpha: float = 0.05, df: int | None = None
) -> float:
    """Smallest effect size detectable with the target power, by dynamically bracketed bisection."""
    if not (alpha < target < 1.0):
        raise ValueError("Require alpha < target < 1.0")
    lo, hi = 0.0, 4.0 * sigma
    while effect_power(hi, sigma, n_runs, replicates, df=df, alpha=alpha) < target:
        lo = hi
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if effect_power(mid, sigma, n_runs, replicates, df=df, alpha=alpha) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)
