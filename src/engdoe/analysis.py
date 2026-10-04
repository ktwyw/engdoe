"""Analysis helpers for designed experiments: effect sparsity, hierarchy and heredity in model selection,
a stepwise selection that respects heredity, residual diagnostics for designs (normal plot, residuals vs
run order and vs fitted), the effect of a miscoded run, and reporting.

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
    """Forward selection over the candidate effects, adding an interaction only when weak heredity holds
    after the addition. criterion 'cp' uses Mallows' Cp with sigma^2 from Lenth's PSE of the full set of
    effects (the right choice for unreplicated two-level designs, where RSS -> 0 makes AIC/BIC useless);
    'aic'/'bic' use the Gaussian likelihood and stop when the residual df would fall below min_df. A term is
    added only if it improves the criterion by at least min_improvement (a null term changes Cp by about +1
    on average, so chance improvements are small)."""
    from .factorial import effects, lenth

    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    if sigma2 is None:
        e = effects(X, y)
        pse = lenth(e["effects"][1:])["pse"]
        sigma2 = pse**2 * n / 4  # var(effect) = 4 sigma^2 / N

    def score(terms):
        r = fit_terms(X, y, terms)
        k = len(terms) + 1
        if criterion == "cp":
            return r["rss"] / sigma2 - n + 2 * k
        if r["df_resid"] < min_df:
            return math.inf
        ll = -0.5 * n * (math.log(2 * math.pi * r["rss"] / n) + 1)
        return -2 * ll + (2 * k if criterion == "aic" else math.log(n) * k)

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
    e = r["resid"]
    s = np.sqrt(r["s2"]) if r["df_resid"] > 0 else 1.0
    std = e / (s * np.sqrt(1 - r["hat"]))
    o = np.argsort(std)
    q = norm_ppf((np.arange(1, len(e) + 1) - 0.5) / len(e))
    out = {"standardized": std, "qq_theoretical": q, "qq_sample": std[o], "fitted": r["fitted"]}
    if run_order is not None:
        ro = np.asarray(run_order)
        out["by_run_order"] = std[np.argsort(ro)]
        d = out["by_run_order"]
        out["durbin_watson"] = float(np.sum(np.diff(d) ** 2) / np.sum(d**2))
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
    cum = np.cumsum(e[o] ** 2) / np.sum(e**2)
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
            if r["df_resid"] <= 0:
                continue
            ll = -0.5 * n * (math.log(2 * math.pi * r["rss"] / n) + 1)
            out.append({"terms": list(combo), "bic": -2 * ll + math.log(n) * (size + 1), "rss": r["rss"]})
    return sorted(out, key=lambda d: d["bic"])
