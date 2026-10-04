"""Two-level factorial designs: construction, effect estimation, Yates' algorithm, half-normal and normal
probability plots, Lenth's method for unreplicated designs, replication and centre points, and
confounding with blocks.

Design matrices use coded levels -1/+1 in standard (Yates) order: the first factor alternates fastest.

>>> from engdoe import factorial as fa
>>> fa.full_factorial(2).tolist()
[[-1, -1], [1, -1], [-1, 1], [1, 1]]
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from .special import norm_ppf, t_ppf, t_sf


def full_factorial(k: int, levels=None) -> np.ndarray:
    """2^k design in standard order (first column alternates fastest), or a general factorial if
    `levels` gives the number of levels of each factor (coded 0..L-1)."""
    if levels is None:
        cols = [np.tile(np.repeat([-1, 1], 2**j), 2 ** (k - j - 1)) for j in range(k)]
        return np.column_stack(cols).astype(int)
    grids = [np.arange(L) for L in levels]
    pts = np.array(list(itertools.product(*grids[::-1])))[:, ::-1]
    return pts


def factor_names(k: int) -> list[str]:
    return [chr(65 + j) for j in range(k)]


def effect_names(k: int, max_order: int | None = None) -> list[str]:
    """Names of all effects (A, B, AB, ...) up to max_order, in standard order."""
    names = []
    for order in range(1, (max_order or k) + 1):
        for combo in itertools.combinations(range(k), order):
            names.append("".join(chr(65 + j) for j in combo))
    return names


def model_matrix(X, max_order: int | None = None, intercept: bool = True) -> tuple[np.ndarray, list[str]]:
    """Columns for every interaction up to max_order from a +-1 design matrix (products of columns)."""
    X = np.asarray(X, float)
    k = X.shape[1]
    cols, names = [], []
    if intercept:
        cols.append(np.ones(len(X)))
        names.append("I")
    for order in range(1, (max_order or k) + 1):
        for combo in itertools.combinations(range(k), order):
            cols.append(np.prod(X[:, list(combo)], axis=1))
            names.append("".join(chr(65 + j) for j in combo))
    return np.column_stack(cols), names


def effects(X, y, max_order: int | None = None) -> dict:
    """Effect estimates for a 2^k (or orthogonal 2^(k-p)) design: effect = 2 x regression coefficient =
    (sum of y at +) / n+ - (sum of y at -) / n-. Returns effects, coefficients, names, and the contrasts."""
    M, names = model_matrix(X, max_order)
    y = np.asarray(y, float)
    n = len(y)
    contrasts = M.T @ y
    coef = contrasts / n
    eff = 2 * coef
    eff[0] = coef[0]  # the intercept is the mean
    return {"names": names, "effects": eff, "coef": coef, "contrasts": contrasts, "mean": coef[0], "M": M}


def yates(y) -> np.ndarray:
    """Yates' algorithm: for responses in standard order, k passes of (sums, differences) give the
    contrasts for I, A, B, AB, C, AC, BC, ABC, ... Divide by 2^(k-1) for effects."""
    y = np.asarray(y, float).copy()
    n = len(y)
    k = int(round(math.log2(n)))
    for _ in range(k):
        half = n // 2
        y = np.r_[y[0::2] + y[1::2], y[1::2] - y[0::2]]
        del half
    return y


def yates_names(k: int) -> list[str]:
    """Names in Yates order (the order of the contrasts returned by `yates`)."""
    out = ["I"]
    for j in range(k):
        out = out + [(nm + chr(65 + j)).replace("I", "") for nm in out]
    return out


def replicated_effects(X, y_reps, max_order: int | None = None, level: float = 0.95) -> dict:
    """Effects from a replicated 2^k design with their standard errors from the pooled within-run variance.
    y_reps: array (runs x replicates)."""
    Y = np.asarray(y_reps, float)
    n_runs, r = Y.shape
    ybar = Y.mean(axis=1)
    s2 = float(np.mean(Y.var(axis=1, ddof=1)))  # pooled pure-error variance
    df = n_runs * (r - 1)
    e = effects(X, ybar, max_order)
    se_effect = 2 * math.sqrt(s2 / (n_runs * r))
    t = e["effects"] / se_effect
    t[0] = e["mean"] / math.sqrt(s2 / (n_runs * r))
    q = t_ppf(0.5 + level / 2, df)
    return {
        **e,
        "s2": s2,
        "df": df,
        "se_effect": se_effect,
        "t": t,
        "p": 2 * t_sf(np.abs(t), df),
        "ci": np.column_stack([e["effects"] - q * se_effect, e["effects"] + q * se_effect]),
    }


def lenth(effects_, names=None) -> dict:
    """Lenth's method for unreplicated designs: s0 = 1.5 median|c|, PSE = 1.5 median{|c| : |c| < 2.5 s0},
    margin of error ME = t(0.975, m/3) PSE and simultaneous margin SME = t(gamma, m/3) PSE with
    gamma = (1 + 0.95^(1/m))/2."""
    c = np.asarray(effects_, float)
    m = len(c)
    s0 = 1.5 * np.median(np.abs(c))
    pse = 1.5 * np.median(np.abs(c)[np.abs(c) < 2.5 * s0])
    d = m / 3
    me = t_ppf(0.975, d) * pse
    gamma = (1 + 0.95 ** (1 / m)) / 2
    sme = t_ppf(gamma, d) * pse
    t = c / pse
    return {"pse": pse, "s0": s0, "me": me, "sme": sme, "t": t, "active": np.abs(c) > me, "names": names}


def half_normal(effects_, names=None) -> dict:
    """Half-normal plot data: sorted |effects| against half-normal quantiles Phi^-1(0.5 + 0.5 (i - 0.5)/m)."""
    c = np.abs(np.asarray(effects_, float))
    order = np.argsort(c)
    m = len(c)
    q = norm_ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m)
    return {"quantiles": q, "abs_effects": c[order], "names": [names[i] for i in order] if names else None}


def normal_plot(effects_, names=None) -> dict:
    c = np.asarray(effects_, float)
    order = np.argsort(c)
    m = len(c)
    q = norm_ppf((np.arange(1, m + 1) - 0.5) / m)
    return {"quantiles": q, "effects": c[order], "names": [names[i] for i in order] if names else None}


def curvature_test(X, y_factorial, y_center, level: float = 0.95) -> dict:
    """Centre-point test for curvature: SS_curv = nF nC (yF - yC)^2 / (nF + nC) on 1 df against the
    pure-error variance of the centre points."""
    yf, yc = np.asarray(y_factorial, float), np.asarray(y_center, float)
    nf, nc = len(yf), len(yc)
    ss = nf * nc * (yf.mean() - yc.mean()) ** 2 / (nf + nc)
    s2 = yc.var(ddof=1)
    f = ss / s2
    from .special import f_sf

    return {
        "ss_curvature": ss,
        "s2_pure": s2,
        "df_pure": nc - 1,
        "F": f,
        "p": float(f_sf(f, 1, nc - 1)),
        "difference": float(yf.mean() - yc.mean()),
    }


def block_by_confounding(k: int, generators: list[str]) -> np.ndarray:
    """Assign the 2^k runs to 2^q blocks by confounding the interactions in `generators` (e.g. ['ABC'] or
    ['AB', 'CD']) with blocks; returns the block index of each run in standard order."""
    X = full_factorial(k)
    signs = []
    for g in generators:
        cols = [ord(ch) - 65 for ch in g]
        signs.append(np.prod(X[:, cols], axis=1) > 0)
    signs = np.array(signs, int)
    return (signs * (2 ** np.arange(len(generators)))[:, None]).sum(axis=0)


def effects_table(result: dict, sort: bool = False) -> str:
    names, eff = result["names"], result["effects"]
    rows = list(zip(names, eff, result.get("t", [math.nan] * len(eff)), result.get("p", [math.nan] * len(eff))))
    if sort:
        rows = [rows[0]] + sorted(rows[1:], key=lambda r: -abs(r[1]))
    lines = [f"{'effect':<8}{'estimate':>12}{'t':>10}{'p':>10}"]
    for nm, e, t, p in rows:
        tt = f"{t:>10.3f}" if not math.isnan(t) else f"{'':>10}"
        pp = f"{p:>10.4f}" if not math.isnan(p) else f"{'':>10}"
        lines.append(f"{nm:<8}{e:>12.4f}{tt}{pp}")
    return "\n".join(lines)
