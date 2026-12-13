"""Analysis helpers for designed experiments: effect sparsity, hierarchy and heredity in model selection,
stepwise selection respecting heredity, Box-Meyer Bayesian active-effect posterior probabilities, residual
and influence diagnostics (internally/externally studentized residuals, Cook's distance, raw-residual
Durbin-Watson), and the effect of a miscoded run.

>>> from engdoe import analysis
>>> analysis.respects_heredity(["A", "B", "AB"])
True
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import linmod
from .factorial import model_matrix
from .special import norm_ppf


def respects_heredity(terms: list[str], strong: bool = False) -> bool:
    """Weak heredity: every interaction has at least one parent main effect in the model; strong: all parents."""
    s = set(terms)
    for t in terms:
        if len(t) > 1:
            parents = [ch for ch in t]
            if strong and not all(p in s for p in parents):
                return False
            if not strong and not any(p in s for p in parents):
                return False
    return True


def fit_terms(X, y, terms: list[str]) -> dict:
    """Fit a model with the named effects (e.g. ['A', 'C', 'AC']) from a +-1 design."""
    M, names = model_matrix(X)
    idx = [names.index(t) for t in ["I"] + list(terms)]
    r = linmod.fit(M[:, idx], y, ["I"] + list(terms))
    r["terms"] = list(terms)
    return r


def select_heredity(
    X,
    y,
    candidates: list[str],
    criterion: str = "cp",
    sigma2: float | None = None,
    min_df: int = 2,
    min_improvement: float = 1.0,
) -> dict:
    """Forward selection over candidate effects, adding an interaction only when weak heredity holds."""
    from .factorial import effects, lenth

    if criterion not in ("cp", "aic", "aicc", "bic"):
        raise ValueError("criterion must be 'cp', 'aic', 'aicc', or 'bic'")

    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    if sigma2 is None:
        e = effects(X, y)
        pse = lenth(e["effects"][1:])["pse"]
        sigma2 = max(pse**2 * n / 4.0, 1e-15)

    def score(terms):
        r = fit_terms(X, y, terms)
        k = len(terms) + 1
        if criterion == "cp":
            return r["rss"] / sigma2 - n + 2 * k
        if r["df_resid"] < min_df or r["rss"] <= 0:
            return math.inf
        ll = -0.5 * n * (math.log(2.0 * math.pi * r["rss"] / n) + 1.0)
        if criterion == "aic":
            return -2.0 * ll + 2.0 * k
        if criterion == "aicc":
            return (-2.0 * ll + 2.0 * k + (2.0 * k * (k + 1.0)) / (n - k - 1.0)) if n > k + 1 else math.inf
        return -2.0 * ll + math.log(n) * k

    current, best = [], score([])
    path = [([], best)]
    while True:
        options = [t for t in candidates if t not in current and respects_heredity(current + [t])]
        if not options:
            break
        scored = [(score(current + [t]), t) for t in options]
        s, t = min(scored)
        if s < best - min_improvement:
            current, best = current + [t], s
            path.append((list(current), best))
        else:
            break
    return {"terms": current, criterion: best, "path": path, "fit": fit_terms(X, y, current), "sigma2": sigma2}


def residual_diagnostics(r: dict, run_order=None) -> dict:
    """Standardized, externally studentized, and Cook's distance diagnostics, plus raw-residual Durbin-Watson."""
    e = np.asarray(r["resid"], float)
    h = np.asarray(r["hat"], float)
    n, p = r["n"], r["n_params"]
    df = r["df_resid"]
    s = math.sqrt(r["s2"]) if (df > 0 and r["s2"] > 0) else 1.0

    one_minus_h = np.maximum(1.0 - h, 0.0)
    denom = s * np.sqrt(one_minus_h)
    valid = (df > 0) & (one_minus_h > 1e-10) & (denom > 1e-12)
    std = np.full(n, math.nan)
    std[valid] = e[valid] / denom[valid]

    # Externally studentized (deleted-residual R-student) and Cook's distance
    ext = np.full(n, math.nan)
    cooks = np.full(n, math.nan)
    if df > 0 and r["s2"] > 0:
        cooks[valid] = (std[valid] ** 2 / p) * (h[valid] / one_minus_h[valid])
    if df > 1 and r["s2"] > 0:
        r2_i = std[valid] ** 2
        ext[valid] = std[valid] * np.sqrt(np.maximum((df - 1.0) / np.maximum(df - r2_i, 1e-12), 0.0))

    finite_vals = std[np.isfinite(std)]
    if len(finite_vals) > 0:
        o = np.argsort(finite_vals)
        m = len(finite_vals)
        q = norm_ppf((np.arange(1, m + 1) - 0.5) / m)
        qq_sample = finite_vals[o]
    else:
        q = np.array([], float)
        qq_sample = np.array([], float)

    out = {
        "standardized": std,
        "studentized_external": ext,
        "cooks_distance": cooks,
        "qq_theoretical": q,
        "qq_sample": qq_sample,
        "fitted": r["fitted"],
    }
    if run_order is not None:
        ro = np.asarray(run_order)
        idx = np.argsort(ro)
        e_ord = e[idx]
        out["by_run_order"] = std[idx]
        out["raw_by_run_order"] = e_ord
        ss_e = float(np.sum(e_ord * e_ord))
        out["durbin_watson"] = float(np.sum(np.diff(e_ord) ** 2) / ss_e) if ss_e > 0 else math.nan
    return out


def miscoded_run_effect(X, y, run: int, factor: int) -> dict:
    """What happens to the effect estimates if run `run` was actually executed with factor `factor` at the
    opposite level: refit with the corrected design (losing orthogonality) and compare."""
    X = np.asarray(X, float)
    Xc = X.copy()
    Xc[run, factor] *= -1
    M, names = model_matrix(X, 2)
    Mc, _ = model_matrix(Xc, 2)
    r0, r1 = linmod.fit(M, y, names), linmod.fit(Mc, y, names)
    return {
        "names": names,
        "effects_assumed": 2 * r0["coef"],
        "effects_corrected": 2 * r1["coef"],
        "max_correlation": float(np.max(np.abs(np.corrcoef(Mc[:, 1:].T) - np.eye(M.shape[1] - 1)))),
    }


def sparsity_summary(effects, names) -> dict:
    """Fraction of total variation carried by the largest effects (Pareto view of effect sparsity)."""
    e = np.abs(np.asarray(effects, float))
    o = np.argsort(-e)
    tot = float(np.sum(e**2))
    cum = np.cumsum(e[o] ** 2) / tot if tot > 0 else np.zeros_like(e)
    return {"names": [names[i] for i in o], "abs_effects": e[o], "cumulative_fraction": cum}


def all_subsets_heredity(X, y, candidates: list[str], max_size: int = 4) -> list[dict]:
    """Every heredity-respecting subset up to max_size, scored by BIC (small problems)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    out = []
    for size in range(0, max_size + 1):
        for combo in itertools.combinations(candidates, size):
            if not respects_heredity(list(combo)):
                continue
            r = fit_terms(X, y, list(combo))
            if r["df_resid"] <= 0 or r["rss"] <= 0:
                continue
            ll = -0.5 * n * (math.log(2 * math.pi * r["rss"] / n) + 1)
            out.append({"terms": list(combo), "bic": -2 * ll + math.log(n) * (size + 1), "rss": r["rss"]})
    return sorted(out, key=lambda d: d["bic"])


def box_meyer_posteriors(
    effects_,
    names=None,
    prior_active: float = 0.2,
    inflation: float = 10.0,
    n_grid: int = 200,
) -> dict:
    """Box and Meyer (1986) Bayesian posterior marginal probabilities that each orthogonal contrast is active.

    Under a scale-contaminated normal model, inactive contrasts have variance tau^2 and active contrasts have
    variance k^2 tau^2 (`inflation` = k, default 10) independently with prior probability `prior_active` (default 0.2).
    Integrating out log(tau) under Jeffreys' non-informative prior p(tau) propto 1/tau yields exact marginal
    posterior active probabilities for unreplicated orthogonal two-level designs.
    """
    if not (0.0 < prior_active < 1.0):
        raise ValueError("prior_active must lie strictly in (0, 1)")
    if inflation <= 1.0:
        raise ValueError("inflation factor k must exceed 1")
    c = np.asarray(effects_, float)
    m = len(c)
    if m < 2:
        raise ValueError("Need at least two contrasts for Box-Meyer marginalization")
    abs_c = np.abs(c)
    scale_ref = float(np.median(abs_c[abs_c > 0])) if np.any(abs_c > 0) else 1.0
    log_tau = np.linspace(math.log(scale_ref * 1e-3), math.log(scale_ref * 1e2), n_grid)
    tau2 = np.exp(2.0 * log_tau)  # shape (G,)

    # For each grid value tau, likelihood factor for contrast j:
    # L_0j = N(c_j | 0, tau^2), L_1j = N(c_j | 0, k^2 tau^2)
    c2 = c[:, None] ** 2  # (m, 1)
    k2 = inflation * inflation
    log_l0 = -0.5 * np.log(2.0 * math.pi * tau2[None, :]) - 0.5 * c2 / tau2[None, :]
    log_l1 = -0.5 * np.log(2.0 * math.pi * k2 * tau2[None, :]) - 0.5 * c2 / (k2 * tau2[None, :])

    # Log mixture density per contrast and grid node
    a0 = math.log(1.0 - prior_active) + log_l0
    a1 = math.log(prior_active) + log_l1
    amax = np.maximum(a0, a1)
    log_mix = amax + np.log(np.exp(a0 - amax) + np.exp(a1 - amax))  # (m, G)

    # Conditional active probability given tau: P(active_j | c, tau) = exp(a1 - log_mix)
    p_cond = np.exp(a1 - log_mix)

    # Posterior weight over log_tau (uniform d(log_tau) corresponds to p(tau) propto 1/tau)
    log_post_tau = np.sum(log_mix, axis=0)
    log_post_tau -= np.max(log_post_tau)
    w = np.exp(log_post_tau)
    w /= np.sum(w)

    post = p_cond @ w
    return {
        "posterior": post,
        "names": list(names) if names is not None else [f"c{j + 1}" for j in range(m)],
        "prior_active": prior_active,
        "inflation": inflation,
    }
