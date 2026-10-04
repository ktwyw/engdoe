"""A compact least-squares fitter used throughout engdoe: QR solve, standard errors, t tests, ANOVA with
lack of fit and pure error, prediction variance, and the model matrix of a general polynomial.

>>> import numpy as np
>>> from engdoe import linmod
>>> r = linmod.fit(np.column_stack([np.ones(4), [0, 1, 2, 3.]]), [1, 3, 5, 7.])
>>> r["coef"].round(8).tolist()
[1.0, 2.0]
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from .special import f_sf, t_ppf, t_sf


def fit(X, y, names=None, level: float = 0.95) -> dict:
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    Q, R = np.linalg.qr(X)
    coef = np.linalg.solve(R, Q.T @ y)
    Rinv = np.linalg.solve(R, np.eye(p))
    XtXi = Rinv @ Rinv.T
    fitted = X @ coef
    resid = y - fitted
    df = n - p
    rss = float(resid @ resid)
    s2 = rss / df if df > 0 else math.nan
    se = np.sqrt(np.maximum(s2 * np.diag(XtXi), 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = coef / se
    pv = 2 * t_sf(np.abs(t), df) if df > 0 else np.full(p, math.nan)
    q = t_ppf(0.5 + level / 2, df) if df > 0 else math.nan
    tss = float(np.sum((y - y.mean()) ** 2))
    return {
        "coef": coef,
        "se": se,
        "t": t,
        "p": pv,
        "ci": np.column_stack([coef - q * se, coef + q * se]),
        "XtX_inv": XtXi,
        "fitted": fitted,
        "resid": resid,
        "rss": rss,
        "tss": tss,
        "s2": s2,
        "sigma": math.sqrt(s2) if df > 0 else math.nan,
        "df_resid": df,
        "r2": 1 - rss / tss if tss > 0 else math.nan,
        "adj_r2": 1 - (rss / tss) * (n - 1) / df if df > 0 and tss > 0 else math.nan,
        "n": n,
        "n_params": p,
        "hat": np.sum(Q**2, axis=1),
        "names": list(names) if names else [f"b{j}" for j in range(p)],
        "X": X,
        "y": y,
    }


def predict(r: dict, X_new, level: float = 0.95) -> dict:
    Xn = np.atleast_2d(np.asarray(X_new, float))
    mean = Xn @ r["coef"]
    var = np.sum((Xn @ r["XtX_inv"]) * Xn, axis=1)
    q = t_ppf(0.5 + level / 2, r["df_resid"])
    se_m, se_p = np.sqrt(r["s2"] * var), np.sqrt(r["s2"] * (var + 1))
    return {
        "mean": mean,
        "se_mean": se_m,
        "ci": np.column_stack([mean - q * se_m, mean + q * se_m]),
        "pi": np.column_stack([mean - q * se_p, mean + q * se_p]),
        "scaled_variance": var,
    }


def anova(r: dict, groups=None) -> dict:
    """ANOVA with the regression split into lack of fit and pure error when there are replicated design
    points (`groups`: an integer label per observation identifying identical settings)."""
    y = r["y"]
    n, p = r["n"], r["n_params"]
    ss_reg = r["tss"] - r["rss"]
    rows = [("regression", p - 1, ss_reg), ("residual", n - p, r["rss"])]
    out = {"rows": rows}
    if groups is not None:
        g = np.asarray(groups)
        pe = 0.0
        df_pe = 0
        for lv in np.unique(g):
            yy = y[g == lv]
            if len(yy) > 1:
                pe += float(np.sum((yy - yy.mean()) ** 2))
                df_pe += len(yy) - 1
        lof, df_lof = r["rss"] - pe, n - p - df_pe
        rows.append(("lack of fit", df_lof, lof))
        rows.append(("pure error", df_pe, pe))
        if df_pe > 0 and df_lof > 0 and pe > 0:
            f = (lof / df_lof) / (pe / df_pe)
            out["lack_of_fit"] = {"F": f, "df1": df_lof, "df2": df_pe, "p": float(f_sf(f, df_lof, df_pe))}
    f = (ss_reg / (p - 1)) / (r["rss"] / (n - p)) if n > p and p > 1 else math.nan
    out["F"] = f
    out["p"] = float(f_sf(f, p - 1, n - p)) if not math.isnan(f) else math.nan
    rows.append(("total", n - 1, r["tss"]))
    return out


def anova_table(a: dict) -> str:
    lines = [f"{'source':<14}{'df':>5}{'SS':>14}{'MS':>14}"]
    for nm, df, ss in a["rows"]:
        ms = f"{ss / df:>14.5g}" if df > 0 and nm != "total" else f"{'':>14}"
        lines.append(f"{nm:<14}{df:>5}{ss:>14.5g}{ms}")
    lines.append(
        f"regression F = {a['F']:.4g}, p = {a['p']:.3g}"
        + (
            f";  lack of fit F = {a['lack_of_fit']['F']:.4g}, p = {a['lack_of_fit']['p']:.3g}"
            if "lack_of_fit" in a
            else ""
        )
    )
    return "\n".join(lines)


def polynomial_terms(k: int, order: int = 2, interactions: bool = True) -> list[tuple]:
    """Exponent tuples of a full polynomial of the given order in k variables (order <= 2 is the usual
    second-order response-surface model)."""
    terms = [tuple([0] * k)]
    for j in range(k):
        e = [0] * k
        e[j] = 1
        terms.append(tuple(e))
    if order >= 2:
        if interactions:
            for i, j in itertools.combinations(range(k), 2):
                e = [0] * k
                e[i] = e[j] = 1
                terms.append(tuple(e))
        for j in range(k):
            e = [0] * k
            e[j] = 2
            terms.append(tuple(e))
    return terms


def term_name(e: tuple, letters=None) -> str:
    letters = letters or [chr(65 + j) for j in range(len(e))]
    if sum(e) == 0:
        return "I"
    return "".join(f"{L}{'^' + str(p) if p > 1 else ''}" for L, p in zip(letters, e) if p)


def polynomial_matrix(X, terms) -> np.ndarray:
    X = np.asarray(X, float)
    return np.column_stack([np.prod(X ** np.array(e), axis=1) for e in terms])


def group_labels(X) -> np.ndarray:
    """Integer label for each distinct row of X (replicated design points share a label)."""
    X = np.asarray(X, float)
    _, inv = np.unique(np.round(X, 10), axis=0, return_inverse=True)
    return inv.ravel()
