"""Robust parameter design: inner/outer (crossed) arrays, Taguchi's signal-to-noise ratios, the
response-model alternative (a combined array with control x noise interactions), transmitted variance,
and the propagation-of-error view of robustness.

>>> import numpy as np
>>> from engdoe import robustdesign as rd
>>> round(rd.sn_ratio([10, 11, 9, 10.], "nominal"), 3)
21.761
"""

from __future__ import annotations

import math

import numpy as np

from . import linmod
from .factorial import full_factorial


def crossed_array(inner, outer) -> dict:
    """Every inner-array (control) run combined with every outer-array (noise) run."""
    inner, outer = np.asarray(inner, float), np.asarray(outer, float)
    rows = [np.r_[i, o] for i in inner for o in outer]
    return {
        "X": np.array(rows),
        "n_inner": len(inner),
        "n_outer": len(outer),
        "k_control": inner.shape[1],
        "k_noise": outer.shape[1],
    }


def sn_ratio(y, kind: str = "nominal") -> float:
    """Taguchi SN ratios in dB: 'larger' -10 log(mean 1/y^2), 'smaller' -10 log(mean y^2),
    'nominal' 10 log(ybar^2 / s^2)."""
    y = np.asarray(y, float)
    if kind == "larger":
        return float(-10 * math.log10(np.mean(1 / y**2)))
    if kind == "smaller":
        return float(-10 * math.log10(np.mean(y**2)))
    return float(10 * math.log10(y.mean() ** 2 / y.var(ddof=1)))


def inner_outer_analysis(inner, Y, kind: str = "nominal") -> dict:
    """For each inner run (row of Y holds its outer-array responses): mean, SD, log SD and SN ratio; then
    effects of the control factors on each summary."""
    Y = np.asarray(Y, float)
    inner = np.asarray(inner, float)
    summary = {
        "mean": Y.mean(axis=1),
        "sd": Y.std(axis=1, ddof=1),
        "log_sd": np.log(Y.std(axis=1, ddof=1)),
        "sn": np.array([sn_ratio(r, kind) for r in Y]),
    }
    M = np.column_stack([np.ones(len(inner)), inner])
    eff = {k: 2 * np.linalg.lstsq(M, v, rcond=None)[0][1:] for k, v in summary.items()}
    return {"summary": summary, "effects": eff}


def response_model(X_control, X_noise, y, letters=None) -> dict:
    """Combined-array response model: y = b0 + control effects + noise effects + control x noise interactions
    (plus control x control). The noise-interaction coefficients are what make a control factor useful for
    reducing variability."""
    Xc, Xn = np.asarray(X_control, float), np.asarray(X_noise, float)
    kc, kn = Xc.shape[1], Xn.shape[1]
    cols, names = [np.ones(len(y))], ["I"]
    for i in range(kc):
        cols.append(Xc[:, i])
        names.append(f"x{i + 1}")
    for i in range(kc):
        for j in range(i + 1, kc):
            cols.append(Xc[:, i] * Xc[:, j])
            names.append(f"x{i + 1}x{j + 1}")
    for j in range(kn):
        cols.append(Xn[:, j])
        names.append(f"z{j + 1}")
    for i in range(kc):
        for j in range(kn):
            cols.append(Xc[:, i] * Xn[:, j])
            names.append(f"x{i + 1}z{j + 1}")
    r = linmod.fit(np.column_stack(cols), y, names)
    r["kc"], r["kn"] = kc, kn
    return r


def transmitted_variance(r: dict, x_control, sigma_noise=1.0) -> dict:
    """Mean and variance of the response at control setting x when the noise variables have mean 0 and
    the given SDs: Var = sum_j (dy/dz_j)^2 sigma_j^2 + sigma^2, with dy/dz_j = c_j + sum_i c_ij x_i."""
    x = np.asarray(x_control, float)
    kc, kn = r["kc"], r["kn"]
    sig = np.broadcast_to(np.asarray(sigma_noise, float), (kn,))
    coef = dict(zip(r["names"], r["coef"]))
    mean = (
        coef["I"]
        + sum(coef[f"x{i + 1}"] * x[i] for i in range(kc))
        + sum(coef[f"x{i + 1}x{j + 1}"] * x[i] * x[j] for i in range(kc) for j in range(i + 1, kc))
    )
    slopes = np.array([coef[f"z{j + 1}"] + sum(coef[f"x{i + 1}z{j + 1}"] * x[i] for i in range(kc)) for j in range(kn)])
    var = float(np.sum((slopes * sig) ** 2)) + (r["s2"] if r["df_resid"] > 0 else 0.0)
    return {"mean": float(mean), "variance": var, "noise_slopes": slopes}


def propagation_of_error(f, x, sigma_x, eps: float = 1e-6) -> dict:
    """Variance of f transmitted from independent input variations by the delta method."""
    x = np.asarray(x, float)
    sigma_x = np.broadcast_to(np.asarray(sigma_x, float), x.shape)
    grad = np.empty(len(x))
    for j in range(len(x)):
        h = eps * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        grad[j] = (f(xp) - f(xm)) / (2 * h)
    return {"mean": float(f(x)), "variance": float(np.sum((grad * sigma_x) ** 2)), "gradient": grad}


def orthogonal_array_l8() -> np.ndarray:
    """Taguchi's L8 (a 2^(7-4) saturated design) in +-1 coding."""
    X = full_factorial(3)
    A, B, C = X.T
    return np.column_stack([A, B, A * B, C, A * C, B * C, A * B * C])
