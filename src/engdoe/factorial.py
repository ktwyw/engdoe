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

from .special import f_sf, norm_ppf, t_ppf, t_sf


def full_factorial(k: int, levels=None) -> np.ndarray:
    """2^k design in standard order (first column alternates fastest), or a general factorial if
    `levels` gives the number of levels of each factor (coded 0..L-1)."""
    if k < 1:
        raise ValueError("k must be at least 1")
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
    eff = 2.0 * coef
    eff[0] = coef[0]  # the intercept is the grand mean
    return {"names": names, "effects": eff, "coef": coef, "contrasts": contrasts, "mean": coef[0], "M": M}


def yates(y) -> np.ndarray:
    """Yates' algorithm: for responses in standard order, k passes of (sums, differences) give the
    contrasts for I, A, B, AB, C, AC, BC, ABC, ... Divide by 2^(k-1) for effects."""
    y = np.asarray(y, float).copy()
    n = len(y)
    if n < 2 or (n & (n - 1)) != 0:
        raise ValueError("Yates' algorithm requires a power-of-two run count")
    k = int(round(math.log2(n)))
    for _ in range(k):
        y = np.r_[y[0::2] + y[1::2], y[1::2] - y[0::2]]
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
    if Y.ndim != 2 or Y.shape[1] < 2:
        raise ValueError("y_reps must be a 2-D array (n_runs, r) with r >= 2 replicates")
    n_runs, r = Y.shape
    ybar = Y.mean(axis=1)
    s2 = float(np.mean(Y.var(axis=1, ddof=1)))
    df = n_runs * (r - 1)
    e = effects(X, ybar, max_order)
    se_mean = math.sqrt(s2 / (n_runs * r))
    se_effect = 2.0 * se_mean
    se_vec = np.full(len(e["effects"]), se_effect)
    se_vec[0] = se_mean
    t = np.zeros(len(e["effects"]), float)
    pos_se = se_vec > 0.0
    t[pos_se] = e["effects"][pos_se] / se_vec[pos_se]
    zero_se_nz = (~pos_se) & (e["effects"] != 0.0)
    t[zero_se_nz] = np.sign(e["effects"][zero_se_nz]) * math.inf
    q = t_ppf(0.5 + level / 2.0, df)
    return {
        **e,
        "s2": s2,
        "df": df,
        "se_effect": se_effect,
        "se": se_vec,
        "t": t,
        "p": 2.0 * t_sf(np.abs(t), df),
        "ci": np.column_stack([e["effects"] - q * se_vec, e["effects"] + q * se_vec]),
    }


def lenth(effects_, names=None, alpha: float = 0.05) -> dict:
    """Lenth's (1989) method for unreplicated orthogonal contrasts:
    s0 = 1.5 median|c|, PSE = 1.5 median{|c| : |c| < 2.5 s0}, margin of error ME = t(1 - alpha/2, m/3) PSE,
    and simultaneous margin SME = t(gamma, m/3) PSE with gamma = (1 + (1 - alpha)^(1/m))/2."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    c = np.asarray(effects_, float)
    m = len(c)
    if m < 1:
        raise ValueError("effects_ must be non-empty")
    abs_c = np.abs(c)
    s0 = 1.5 * float(np.median(abs_c))
    if s0 == 0.0:
        pse = 0.0
    else:
        trimmed = abs_c[abs_c < 2.5 * s0]
        pse = 1.5 * float(np.median(trimmed)) if len(trimmed) > 0 else s0
    d = m / 3.0
    me = float(t_ppf(1.0 - alpha / 2.0, d)) * pse
    gamma = 0.5 * (1.0 + (1.0 - alpha) ** (1.0 / m))
    sme = float(t_ppf(gamma, d)) * pse
    if pse > 0.0:
        t = c / pse
        active = abs_c > me
        active_sme = abs_c > sme
    else:
        t = np.zeros_like(c)
        nz = abs_c > 0.0
        t[nz] = np.sign(c[nz]) * math.inf
        active = nz
        active_sme = nz
    return {
        "pse": pse,
        "s0": s0,
        "me": me,
        "sme": sme,
        "t": t,
        "active": active,
        "active_sme": active_sme,
        "names": names,
        "df": d,
        "alpha": alpha,
    }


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
    """Centre-point single-df test for pure quadratic curvature against centre-point pure error."""
    yf, yc = np.asarray(y_factorial, float), np.asarray(y_center, float)
    nf, nc = len(yf), len(yc)
    if nc < 2:
        raise ValueError("Need at least 2 centre runs to estimate pure-error variance")
    ss = nf * nc * (yf.mean() - yc.mean()) ** 2 / (nf + nc)
    s2 = float(yc.var(ddof=1))
    f = ss / s2 if s2 > 0 else (math.inf if ss > 0 else 0.0)
    p = float(f_sf(f, 1, nc - 1)) if math.isfinite(f) else 0.0
    return {
        "ss_curvature": float(ss),
        "s2_pure": s2,
        "df_pure": nc - 1,
        "F": float(f),
        "p": p,
        "difference": float(yf.mean() - yc.mean()),
    }


def confounded_block_effects(generators: list[str]) -> list[str]:
    """Return all 2^q - 1 interaction words confounded with 2^q blocks from q independent block generators."""
    words = ["".join(sorted(set(g.strip().upper()))) for g in generators]
    if any(len(w) == 0 for w in words):
        raise ValueError("Block generators must be non-empty factor strings")
    group = set()
    for r in range(1, len(words) + 1):
        for combo in itertools.combinations(words, r):
            s: set[str] = set()
            for w in combo:
                s ^= set(w)
            if not s:
                raise ValueError("Block generators are algebraically dependent (generalized interaction equals I)")
            group.add("".join(sorted(s)))
    if len(group) != (2 ** len(words) - 1):
        raise ValueError("Block generators are algebraically dependent")
    return sorted(group, key=lambda t: (len(t), t))


def block_by_confounding(k: int, generators: list[str]) -> np.ndarray:
    """Assign the 2^k runs to 2^q blocks by confounding independent interactions in `generators` with blocks."""
    _ = confounded_block_effects(generators)
    X = full_factorial(k)
    signs = []
    for g in generators:
        cols = [ord(ch) - 65 for ch in g.strip().upper()]
        if any(c < 0 or c >= k for c in cols):
            raise ValueError(f"Generator {g!r} references factors outside A..{chr(64 + k)}")
        signs.append(np.prod(X[:, cols], axis=1) > 0)
    signs_arr = np.array(signs, int)
    blocks = (signs_arr * (2 ** np.arange(len(generators)))[:, None]).sum(axis=0)
    return blocks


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
