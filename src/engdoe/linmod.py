"""A rank-checked least-squares fitter used throughout engdoe: SVD/QR conditioning check, standard errors,
t tests, PRESS and R2_pred, AIC/AICc/BIC, ANOVA with lack of fit and pure error, prediction variance, and
the model matrix of a general polynomial.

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
    """Ordinary least squares with explicit SVD rank verification and exact constant-subspace detection."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D design/model matrix")
    n, p = X.shape
    if len(y) != n:
        raise ValueError(f"Length of y ({len(y)}) must match rows of X ({n})")
    if n < p or p == 0:
        raise np.linalg.LinAlgError(
            f"Design matrix has fewer runs ({n}) than model parameters ({p}); model is underdetermined."
        )

    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tol = max(n, p) * np.finfo(float).eps * (s[0] if s.size and s[0] > 0 else 1.0)
    rank = int(np.sum(s > tol))
    if rank < p:
        raise np.linalg.LinAlgError(
            f"Design matrix is rank-deficient (rank {rank} < {p} columns); reduce aliased terms first."
        )

    coef = Vt.T @ ((U.T @ y) / s)
    XtXi = (Vt.T / (s * s)) @ Vt
    fitted = X @ coef
    resid = y - fitted
    df = n - p
    rss = float(resid @ resid)
    s2 = rss / df if df > 0 else math.nan
    se = np.sqrt(np.maximum(s2 * np.diag(XtXi), 0.0)) if df > 0 else np.full(p, math.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = coef / se
    pv = 2.0 * t_sf(np.abs(t), df) if df > 0 else np.full(p, math.nan)
    q = t_ppf(0.5 + level / 2.0, df) if df > 0 else math.nan
    hat = np.sum(U * U, axis=1)

    # Check whether the constant vector 1 lies in col(X) (true for intercept models AND exact Scheffe mixtures)
    ones = np.ones(n)
    ones_resid = float(np.linalg.norm(ones - U @ (U.T @ ones)))
    has_const = ones_resid <= 1e-9 * math.sqrt(n)
    tss = float(np.sum((y - y.mean()) ** 2)) if has_const else float(y @ y)
    df_tot = n - 1 if has_const else n

    r2 = 1.0 - rss / tss if tss > 0 else (1.0 if rss == 0.0 else math.nan)
    adj_r2 = 1.0 - (rss / tss) * df_tot / df if df > 0 and tss > 0 else math.nan

    # Leave-one-out PRESS and predictive R^2 (defined when every leverage h_ii < 1)
    one_minus_h = 1.0 - hat
    if np.all(one_minus_h > 1e-12):
        loo_resid = resid / one_minus_h
        press = float(loo_resid @ loo_resid)
        r2_pred = 1.0 - press / tss if tss > 0 else math.nan
    else:
        press = math.nan
        r2_pred = math.nan

    if rss > 0 and df > 0:
        ll = -0.5 * n * (math.log(2.0 * math.pi * rss / n) + 1.0)
        k_ic = p + 1  # p regression parameters + error variance
        aic = -2.0 * ll + 2.0 * k_ic
        aicc = aic + (2.0 * k_ic * (k_ic + 1.0)) / (n - k_ic - 1.0) if n > k_ic + 1 else math.inf
        bic = -2.0 * ll + math.log(n) * k_ic
    else:
        aic = aicc = bic = math.nan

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
        "has_intercept_subspace": has_const,
        "s2": s2,
        "sigma": math.sqrt(s2) if df > 0 else math.nan,
        "df_resid": df,
        "df_total": df_tot,
        "rank": rank,
        "r2": r2,
        "adj_r2": adj_r2,
        "press": press,
        "r2_pred": r2_pred,
        "aic": aic,
        "aicc": aicc,
        "bic": bic,
        "n": n,
        "n_params": p,
        "hat": hat,
        "names": list(names) if names else [f"b{j}" for j in range(p)],
        "X": X,
        "y": y,
    }


def predict(r: dict, X_new, level: float = 0.95) -> dict:
    Xn = np.atleast_2d(np.asarray(X_new, float))
    mean = Xn @ r["coef"]
    var = np.sum((Xn @ r["XtX_inv"]) * Xn, axis=1)
    q = t_ppf(0.5 + level / 2.0, r["df_resid"]) if r["df_resid"] > 0 else math.nan
    se_m = np.sqrt(np.maximum(r["s2"] * var, 0.0)) if r["df_resid"] > 0 else np.full(len(Xn), math.nan)
    se_p = np.sqrt(np.maximum(r["s2"] * (var + 1.0), 0.0)) if r["df_resid"] > 0 else np.full(len(Xn), math.nan)
    return {
        "mean": mean,
        "se_mean": se_m,
        "ci": np.column_stack([mean - q * se_m, mean + q * se_m]),
        "pi": np.column_stack([mean - q * se_p, mean + q * se_p]),
        "scaled_variance": var,
    }


def anova(r: dict, groups=None) -> dict:
    """ANOVA with the residual split into lack of fit and pure error when there are replicated design
    points (`groups`: an integer label per observation identifying identical settings)."""
    y = r["y"]
    n, p = r["n"], r["n_params"]
    has_const = r.get("has_intercept_subspace", True)
    df_tot = n - 1 if has_const else n
    df_reg = p - 1 if has_const else p
    ss_reg = max(0.0, r["tss"] - r["rss"])
    rows = [("regression", df_reg, ss_reg), ("residual", n - p, r["rss"])]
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
        lof, df_lof = max(0.0, r["rss"] - pe), n - p - df_pe
        rows.append(("lack of fit", df_lof, lof))
        rows.append(("pure error", df_pe, pe))
        if df_pe > 0 and df_lof > 0 and pe > 0:
            f = (lof / df_lof) / (pe / df_pe)
            out["lack_of_fit"] = {"F": f, "df1": df_lof, "df2": df_pe, "p": float(f_sf(f, df_lof, df_pe))}
    if n > p and df_reg > 0:
        f = (ss_reg / df_reg) / (r["rss"] / (n - p)) if r["rss"] > 0 else math.inf
        p_val = float(f_sf(f, df_reg, n - p)) if math.isfinite(f) else 0.0
    else:
        f, p_val = math.nan, math.nan
    out["F"] = f
    out["p"] = p_val
    rows.append(("total", df_tot, r["tss"]))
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
    if k < 1:
        raise ValueError("k must be at least 1")
    terms = [tuple([0] * k)]
    if order >= 1:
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
    X = np.atleast_2d(np.asarray(X, float))
    return np.column_stack([np.prod(X ** np.array(e), axis=1) for e in terms])


def group_labels(X) -> np.ndarray:
    """Integer label for each distinct row of X (replicated design points share a label)."""
    X = np.atleast_2d(np.asarray(X, float))
    _, inv = np.unique(np.round(X, 10), axis=0, return_inverse=True)
    return inv.ravel()
