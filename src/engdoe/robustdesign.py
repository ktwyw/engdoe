"""Robust parameter design: Taguchi orthogonal arrays (L4, L8, L9, L12, L16, L18, L27), inner/outer
(crossed) arrays, Taguchi's signal-to-noise ratios, the combined-array response-model alternative
(Welch et al. 1990; Shoemaker, Tsui & Wu 1991), transmitted variance, and propagation-of-error robustness.

>>> import numpy as np
>>> from engdoe import robustdesign as rd
>>> round(rd.sn_ratio([10, 11, 9, 10.], "nominal"), 3)
21.761
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import linmod
from .factorial import full_factorial
from .screening import plackett_burman

# Standard Taguchi L18 (2^1 x 3^7) orthogonal array (levels 0/1 in col 0, levels 0/1/2 in cols 1..7)
_L18_RAW = (
    (0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 1, 1, 1, 1, 1, 1),
    (0, 0, 2, 2, 2, 2, 2, 2),
    (0, 1, 0, 0, 1, 1, 2, 2),
    (0, 1, 1, 1, 2, 2, 0, 0),
    (0, 1, 2, 2, 0, 0, 1, 1),
    (0, 2, 0, 1, 0, 2, 1, 2),
    (0, 2, 1, 2, 1, 0, 2, 0),
    (0, 2, 2, 0, 2, 1, 0, 1),
    (1, 0, 0, 2, 2, 1, 1, 0),
    (1, 0, 1, 0, 0, 2, 2, 1),
    (1, 0, 2, 1, 1, 0, 0, 2),
    (1, 1, 0, 1, 2, 0, 2, 1),
    (1, 1, 1, 2, 0, 1, 0, 2),
    (1, 1, 2, 0, 1, 2, 1, 0),
    (1, 2, 0, 2, 1, 2, 0, 1),
    (1, 2, 1, 0, 2, 0, 1, 2),
    (1, 2, 2, 1, 0, 1, 2, 0),
)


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
    """Taguchi SN ratios in dB:
    - 'larger': -10 log10(mean(1 / y^2)) (requires all y > 0)
    - 'smaller': -10 log10(mean(y^2))
    - 'nominal': 10 log10(ybar^2 / s^2)
    - 'nominal_corrected': 10 log10(max((ybar^2 - s^2 / n) / s^2, 1e-30))."""
    if kind not in ("larger", "smaller", "nominal", "nominal_corrected"):
        raise ValueError("kind must be 'larger', 'smaller', 'nominal', or 'nominal_corrected'")
    y = np.asarray(y, float)
    if kind == "larger":
        if np.any(y <= 0):
            raise ValueError("larger-the-better SN ratio requires strictly positive responses y > 0")
        return float(-10.0 * math.log10(float(np.mean(1.0 / (y * y)))))
    if kind == "smaller":
        msq = float(np.mean(y * y))
        return math.inf if msq == 0.0 else float(-10.0 * math.log10(msq))
    if len(y) < 2:
        raise ValueError("nominal-the-best SN ratio requires at least 2 outer-array observations")
    ybar2 = float(y.mean()) ** 2
    s2 = float(y.var(ddof=1))
    if s2 == 0.0:
        return math.inf if ybar2 > 0.0 else 0.0
    if kind == "nominal_corrected":
        ratio = max((ybar2 - s2 / len(y)) / s2, 1e-30)
        return float(10.0 * math.log10(ratio))
    if ybar2 == 0.0:
        return -math.inf
    return float(10.0 * math.log10(ybar2 / s2))


def inner_outer_analysis(inner, Y, kind: str = "nominal") -> dict:
    """For each inner run (row of Y holds its outer-array responses): mean, SD, log SD and SN ratio; then
    effects of the control factors on each summary."""
    Y = np.asarray(Y, float)
    inner = np.asarray(inner, float)
    sd = Y.std(axis=1, ddof=1)
    summary = {
        "mean": Y.mean(axis=1),
        "sd": sd,
        "log_sd": np.log(np.maximum(sd, 1e-15)),
        "sn": np.array([sn_ratio(r, kind) for r in Y]),
    }
    M = np.column_stack([np.ones(len(inner)), inner])
    eff = {}
    for k, v in summary.items():
        if np.all(np.isfinite(v)):
            eff[k] = 2.0 * np.linalg.lstsq(M, v, rcond=None)[0][1:]
        else:
            eff[k] = np.full(inner.shape[1], math.nan)
    return {"summary": summary, "effects": eff}


def response_model(
    X_control,
    X_noise,
    y,
    letters=None,
    control_interactions: bool | None = None,
) -> dict:
    """Combined-array response model: y = b0 + control effects + (optional control x control) + noise effects
    + control x noise interactions. When `control_interactions=None`, includes control x control interactions
    automatically whenever the inner-array columns leave the combined design matrix full-rank."""
    Xc, Xn = np.asarray(X_control, float), np.asarray(X_noise, float)
    y_arr = np.asarray(y, float)
    kc, kn = Xc.shape[1], Xn.shape[1]
    c_names = list(letters[:kc]) if letters is not None else [f"x{i + 1}" for i in range(kc)]
    z_names = (
        list(letters[kc : kc + kn])
        if (letters is not None and len(letters) >= kc + kn)
        else [f"z{j + 1}" for j in range(kn)]
    )

    def build_matrix(with_cc: bool):
        cols, names = [np.ones(len(y_arr))], ["I"]
        for i in range(kc):
            cols.append(Xc[:, i])
            names.append(c_names[i])
        if with_cc:
            for i in range(kc):
                for j in range(i + 1, kc):
                    cols.append(Xc[:, i] * Xc[:, j])
                    names.append(f"{c_names[i]}{c_names[j]}")
        for j in range(kn):
            cols.append(Xn[:, j])
            names.append(z_names[j])
        for i in range(kc):
            for j in range(kn):
                cols.append(Xc[:, i] * Xn[:, j])
                names.append(f"{c_names[i]}{z_names[j]}")
        return np.column_stack(cols), names

    if control_interactions is None:
        M_cc, names_cc = build_matrix(True)
        use_cc = M_cc.shape[0] >= M_cc.shape[1] and np.linalg.matrix_rank(M_cc) == M_cc.shape[1]
        M, names = (M_cc, names_cc) if use_cc else build_matrix(False)
    else:
        use_cc = bool(control_interactions)
        M, names = build_matrix(use_cc)

    r = linmod.fit(M, y_arr, names)
    r["kc"], r["kn"] = kc, kn
    r["control_names"], r["noise_names"] = c_names, z_names
    r["control_interactions"] = use_cc
    idx = 0
    r["b0"] = float(r["coef"][idx])
    idx += 1
    r["b_control"] = r["coef"][idx : idx + kc].copy()
    idx += kc
    B_cc = np.zeros((kc, kc), dtype=float)
    if use_cc:
        for i in range(kc):
            for j in range(i + 1, kc):
                B_cc[i, j] = B_cc[j, i] = 0.5 * float(r["coef"][idx])
                idx += 1
    r["B_control"] = B_cc
    r["gamma_noise"] = r["coef"][idx : idx + kn].copy()
    idx += kn
    r["Delta_cn"] = r["coef"][idx : idx + kc * kn].reshape(kc, kn).copy()
    return r


def transmitted_variance(r: dict, x_control, sigma_noise=1.0) -> dict:
    """Mean and variance of the response at control setting x when the noise variables have mean 0 and
    standard deviations `sigma_noise`: Var(y | x) = sum_j (dy/dz_j)^2 sigma_{z_j}^2 + sigma_eps^2."""
    x = np.asarray(x_control, float)
    kc, kn = r["kc"], r["kn"]
    sig = np.broadcast_to(np.asarray(sigma_noise, float), (kn,))
    if "Delta_cn" in r:
        mean = r["b0"] + float(r["b_control"] @ x) + float(x @ r["B_control"] @ x)
        slopes = r["gamma_noise"] + r["Delta_cn"].T @ x
    else:
        c_names = r.get("control_names", [f"x{i + 1}" for i in range(kc)])
        z_names = r.get("noise_names", [f"z{j + 1}" for j in range(kn)])
        coef = dict(zip(r["names"], r["coef"]))
        mean = coef["I"] + sum(coef[c_names[i]] * x[i] for i in range(kc))
        if r.get("control_interactions", True):
            mean += sum(
                coef.get(f"{c_names[i]}{c_names[j]}", 0.0) * x[i] * x[j]
                for i in range(kc)
                for j in range(i + 1, kc)
            )
        slopes = np.array(
            [coef[z_names[j]] + sum(coef[f"{c_names[i]}{z_names[j]}"] * x[i] for i in range(kc)) for j in range(kn)]
        )
    var = float(np.sum((slopes * sig) ** 2)) + (r["s2"] if r["df_resid"] > 0 else 0.0)
    return {"mean": float(mean), "variance": var, "noise_slopes": slopes}


def propagation_of_error(f, x, sigma_x, eps: float = 1e-6) -> dict:
    """Variance of f transmitted from independent input variations by the first-order delta method."""
    x = np.asarray(x, float)
    sigma_x = np.broadcast_to(np.asarray(sigma_x, float), x.shape)
    grad = np.empty(len(x))
    for j in range(len(x)):
        h = eps * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        grad[j] = (f(xp) - f(xm)) / (2.0 * h)
    return {"mean": float(f(x)), "variance": float(np.sum((grad * sigma_x) ** 2)), "gradient": grad}


def orthogonal_array_l8() -> np.ndarray:
    """Taguchi's L8 (a 2^(7-4) saturated design) in +-1 coding."""
    X = full_factorial(3)
    A, B, C = X.T
    return np.column_stack([A, B, A * B, C, A * C, B * C, A * B * C])


def orthogonal_array(name: str) -> np.ndarray:
    """Standard Taguchi orthogonal arrays in centered symmetric coding (-1/+1 for 2-level columns,
    -1/0/+1 for 3-level columns): 'L4' (4x3), 'L8' (8x7), 'L9' (9x4), 'L12' (12x11), 'L16' (16x15),
    'L18' (18x8 mixed 2^1 x 3^7), and 'L27' (27x13)."""
    key = name.strip().upper()
    if key == "L4":
        X = full_factorial(2)
        return np.column_stack([X[:, 0], X[:, 1], X[:, 0] * X[:, 1]]).astype(int)
    if key == "L8":
        return orthogonal_array_l8().astype(int)
    if key == "L12":
        return plackett_burman(11).astype(int)
    if key == "L16":
        X = full_factorial(4)
        cols = []
        for r in range(1, 5):
            for combo in itertools.combinations(range(4), r):
                cols.append(np.prod(X[:, list(combo)], axis=1))
        return np.column_stack(cols).astype(int)
    if key == "L9":
        # GF(3)^2 projective lines: columns a, b, (a+b) mod 3, (a+2b) mod 3 mapped to {-1, 0, +1}
        grid = np.array([(a, b) for a in range(3) for b in range(3)], int)
        a, b = grid[:, 0], grid[:, 1]
        raw = np.column_stack([a, b, (a + b) % 3, (a + 2 * b) % 3])
        return (raw - 1).astype(int)
    if key == "L18":
        arr = np.array(_L18_RAW, int)
        col0 = 2 * arr[:, :1] - 1  # {-1, +1}
        cols3 = arr[:, 1:] - 1  # {-1, 0, +1}
        return np.hstack([col0, cols3]).astype(int)
    if key == "L27":
        # 13 projective lines in PG(2, 3): nonzero vectors (c0, c1, c2) in GF(3)^3 with first nonzero entry == 1
        grid = np.array(list(itertools.product(range(3), repeat=3)), int)
        vecs = []
        for c in itertools.product(range(3), repeat=3):
            if c == (0, 0, 0):
                continue
            first_nz = next(v for v in c if v != 0)
            if first_nz == 1:
                vecs.append(c)
        raw = np.column_stack([(grid @ np.array(v)) % 3 for v in vecs])
        return (raw - 1).astype(int)
    raise ValueError(f"Unknown orthogonal array {name!r}; choose from L4, L8, L9, L12, L16, L18, L27")
