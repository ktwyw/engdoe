"""Analysis of variance for designed experiments: one-way and two-way layouts with fixed, random and
mixed effects, expected mean squares, Satterthwaite synthesized degrees of freedom, variance components,
nested designs, multiple comparisons (Tukey HSD, Dunnett, Fisher LSD, Bonferroni, Holm, Scheffe), and
linear contrasts.

>>> import numpy as np
>>> from engdoe import anova
>>> a = anova.one_way([[1, 2, 3], [4, 5, 6], [7, 8, 9.]])
>>> round(float(a["F"]), 4)
27.0
"""

from __future__ import annotations

import math

import numpy as np

from .special import f_ppf, f_sf, studentized_range_ppf, t_ppf, t_sf


def f_test(ms_num: float, ms_den: float, df1: float, df2: float) -> dict:
    f = ms_num / ms_den if ms_den > 0 else (math.inf if ms_num > 0 else 0.0)
    return {"F": f, "df1": df1, "df2": df2, "p": float(f_sf(f, df1, df2)) if math.isfinite(f) else 0.0}


def satterthwaite(ms_values, df_values, weights=None) -> dict:
    """Satterthwaite (1946) approximate degrees of freedom for a linear combination M = sum_i c_i MS_i
    of independent mean squares."""
    ms = np.asarray(ms_values, float)
    df = np.asarray(df_values, float)
    c = np.ones_like(ms) if weights is None else np.asarray(weights, float)
    if len(ms) != len(df) or len(ms) != len(c):
        raise ValueError("ms_values, df_values, and weights must have equal length")
    if np.any(df <= 0):
        raise ValueError("All degrees of freedom in Satterthwaite approximation must be positive")
    m_comb = float(np.sum(c * ms))
    if m_comb <= 0:
        raise ValueError(f"Synthesized mean square ({m_comb:.4g}) is non-positive; Satterthwaite F test invalid")
    denom = float(np.sum(((c * ms) ** 2) / df))
    nu_hat = (m_comb * m_comb) / denom if denom > 0 else math.inf
    return {"ms": m_comb, "df": nu_hat}


def one_way(groups, random_effects: bool = False) -> dict:
    """One-way ANOVA from a list of arrays (unequal sizes allowed). With random_effects=True the variance
    components sigma_tau^2 = max((MS_A - MS_E)/n0, 0) are returned."""
    groups = [np.asarray(g, float) for g in groups]
    if len(groups) < 2:
        raise ValueError("one_way requires at least 2 groups")
    ni = np.array([len(g) for g in groups])
    if np.any(ni < 1) or int(ni.sum()) <= len(groups):
        raise ValueError("Need at least one group with >= 2 observations for error degrees of freedom")
    N = int(ni.sum())
    gm = float(np.concatenate(groups).mean())
    ss_a = float(sum(n * (g.mean() - gm) ** 2 for n, g in zip(ni, groups)))
    ss_e = float(sum(np.sum((g - g.mean()) ** 2) for g in groups))
    a = len(groups)
    ms_a, ms_e = ss_a / (a - 1), ss_e / (N - a)
    out = {
        "ss_treatment": ss_a,
        "ss_error": ss_e,
        "ss_total": ss_a + ss_e,
        "df_treatment": a - 1,
        "df_error": N - a,
        "df_total": N - 1,
        "ms_treatment": ms_a,
        "ms_error": ms_e,
        "means": np.array([g.mean() for g in groups]),
        "n": ni,
        **f_test(ms_a, ms_e, a - 1, N - a),
    }
    if random_effects:
        n0 = float((N - np.sum(ni**2) / N) / (a - 1))
        out["n0"] = n0
        out["sigma2_error"] = ms_e
        out["sigma2_treatment"] = max((ms_a - ms_e) / n0, 0.0)
        denom = out["sigma2_treatment"] + ms_e
        out["icc"] = out["sigma2_treatment"] / denom if denom > 0 else 0.0
        out["expected_ms"] = {"treatment": f"sigma^2 + {n0:.3g} sigma_tau^2", "error": "sigma^2"}
    return out


def two_way(y, a_levels, b_levels, model: str = "fixed") -> dict:
    """Balanced two-way ANOVA with interaction from vectors y, A, B. model: 'fixed', 'random' (both random),
    or 'mixed' (A fixed, B random; restricted mixed model)."""
    if model not in ("fixed", "random", "mixed"):
        raise ValueError("model must be 'fixed', 'random', or 'mixed'")
    y, A, B = np.asarray(y, float), np.asarray(a_levels), np.asarray(b_levels)
    if len(y) != len(A) or len(y) != len(B):
        raise ValueError("y, a_levels, and b_levels must have equal length")
    al, bl = np.unique(A), np.unique(B)
    a, b = len(al), len(bl)
    if a < 2 or b < 2:
        raise ValueError("two_way requires at least 2 levels for each factor")

    counts = np.array([[int(np.sum((A == i) & (B == j))) for j in bl] for i in al])
    n = int(counts[0, 0])
    if n < 1 or not np.all(counts == n) or len(y) != a * b * n:
        raise ValueError(
            "two_way requires a balanced layout (equal observations per cell); "
            "use linmod.fit with indicator columns for unbalanced data"
        )

    gm = float(y.mean())
    ya = np.array([y[A == i].mean() for i in al])
    yb = np.array([y[B == j].mean() for j in bl])
    yab = np.array([[y[(A == i) & (B == j)].mean() for j in bl] for i in al])
    ss_a = b * n * float(np.sum((ya - gm) ** 2))
    ss_b = a * n * float(np.sum((yb - gm) ** 2))
    ss_ab = n * float(np.sum((yab - ya[:, None] - yb[None, :] + gm) ** 2))
    ss_t = float(np.sum((y - gm) ** 2))
    ss_e = max(0.0, ss_t - ss_a - ss_b - ss_ab)
    df = {"A": a - 1, "B": b - 1, "AB": (a - 1) * (b - 1), "error": a * b * (n - 1), "total": a * b * n - 1}
    ss = {"A": ss_a, "B": ss_b, "AB": ss_ab, "error": ss_e, "total": ss_t}
    ms = {k: ss[k] / df[k] for k in ("A", "B", "AB", "error") if df[k] > 0}
    if model == "fixed":
        den = {"A": "error", "B": "error", "AB": "error"}
        ems = {
            "A": "sigma^2 + bn sum(tau_i^2)/(a-1)",
            "B": "sigma^2 + an sum(beta_j^2)/(b-1)",
            "AB": "sigma^2 + n sum((tau beta)_ij^2)/((a-1)(b-1))",
            "error": "sigma^2",
        }
    elif model == "random":
        den = {"A": "AB", "B": "AB", "AB": "error"}
        ems = {
            "A": "sigma^2 + n sigma_ab^2 + bn sigma_a^2",
            "B": "sigma^2 + n sigma_ab^2 + an sigma_b^2",
            "AB": "sigma^2 + n sigma_ab^2",
            "error": "sigma^2",
        }
    else:
        den = {"A": "AB", "B": "error", "AB": "error"}
        ems = {
            "A": "sigma^2 + n sigma_ab^2 + bn sum(tau_i^2)/(a-1)",
            "B": "sigma^2 + an sigma_b^2",
            "AB": "sigma^2 + n sigma_ab^2",
            "error": "sigma^2",
        }
    tests = {
        k: f_test(ms[k], ms[den[k]], df[k], df[den[k]])
        for k in ("A", "B", "AB")
        if df["error"] > 0 or den[k] != "error"
    }
    out = {
        "ss": ss,
        "df": df,
        "ms": ms,
        "tests": tests,
        "expected_ms": ems,
        "model": model,
        "cell_means": yab,
        "a": a,
        "b": b,
        "n": n,
    }
    if model in ("random", "mixed") and df["error"] > 0:
        vc = {"error": ms["error"], "AB": max((ms["AB"] - ms["error"]) / n, 0.0)}
        if model == "random":
            vc["A"] = max((ms["A"] - ms["AB"]) / (b * n), 0.0)
            vc["B"] = max((ms["B"] - ms["AB"]) / (a * n), 0.0)
        else:
            vc["B"] = max((ms["B"] - ms["error"]) / (a * n), 0.0)
        out["variance_components"] = vc
    return out


def nested(y, a_levels, b_levels, a_random: bool = False) -> dict:
    """Balanced two-stage nested design B within A: B(A) is random; A may be fixed (`a_random=False`)
    or random (`a_random=True`). In both cases A is tested against MS_{B(A)} and B(A) against MS_E."""
    y, A, B = np.asarray(y, float), np.asarray(a_levels), np.asarray(b_levels)
    if len(y) != len(A) or len(y) != len(B):
        raise ValueError("y, a_levels, and b_levels must have equal length")
    al = np.unique(A)
    a = len(al)
    if a < 2:
        raise ValueError("nested requires at least 2 levels of outer factor A")
    b_per_a = [np.unique(B[A == ai]) for ai in al]
    b = len(b_per_a[0])
    if b < 2 or not all(len(blv) == b for blv in b_per_a):
        raise ValueError("nested requires an equal number of nested levels b >= 2 within every level of A")

    cell_counts = [int(np.sum((A == ai) & (B == bj))) for ai, blv in zip(al, b_per_a) for bj in blv]
    n = cell_counts[0]
    if n < 2 or not all(c == n for c in cell_counts) or len(y) != a * b * n:
        raise ValueError("nested requires a balanced layout with n >= 2 replicates per B(A) cell")

    gm = float(y.mean())
    ya = np.array([y[A == ai].mean() for ai in al])
    ss_a = b * n * float(np.sum((ya - gm) ** 2))
    ss_ba = 0.0
    for i, (ai, blv) in enumerate(zip(al, b_per_a)):
        for bj in blv:
            ss_ba += n * float((y[(A == ai) & (B == bj)].mean() - ya[i]) ** 2)
    ss_t = float(np.sum((y - gm) ** 2))
    ss_e = max(0.0, ss_t - ss_a - ss_ba)
    df = {"A": a - 1, "B(A)": a * (b - 1), "error": a * b * (n - 1), "total": a * b * n - 1}
    ms = {"A": ss_a / df["A"], "B(A)": ss_ba / df["B(A)"], "error": ss_e / df["error"]}
    tests = {
        "A": f_test(ms["A"], ms["B(A)"], df["A"], df["B(A)"]),
        "B(A)": f_test(ms["B(A)"], ms["error"], df["B(A)"], df["error"]),
    }
    vc = {
        "error": ms["error"],
        "B(A)": max((ms["B(A)"] - ms["error"]) / n, 0.0),
    }
    if a_random:
        vc["A"] = max((ms["A"] - ms["B(A)"]) / (b * n), 0.0)
        ems_a = "sigma^2 + n sigma_B(A)^2 + bn sigma_A^2"
    else:
        ems_a = "sigma^2 + n sigma_B(A)^2 + bn sum(tau_i^2)/(a-1)"
    ems = {"A": ems_a, "B(A)": "sigma^2 + n sigma_B(A)^2", "error": "sigma^2"}
    return {
        "ss": {"A": ss_a, "B(A)": ss_ba, "error": ss_e, "total": ss_t},
        "df": df,
        "ms": ms,
        "tests": tests,
        "expected_ms": ems,
        "variance_components": vc,
        "a_random": a_random,
    }


def tukey_hsd(groups, level: float = 0.95) -> dict:
    """Tukey's honest significant difference (Tukey-Kramer for unequal sizes) for all pairwise comparisons."""
    a = one_way(groups)
    k = len(groups)
    q = float(studentized_range_ppf(level, k, a["df_error"]))
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = float(a["means"][i] - a["means"][j])
            se = math.sqrt(a["ms_error"] / 2.0 * (1.0 / a["n"][i] + 1.0 / a["n"][j]))
            rows.append((i, j, d, d - q * se, d + q * se, abs(d) > q * se))
    return {
        "q": q,
        "comparisons": rows,
        "hsd_equal_n": q * math.sqrt(a["ms_error"] / a["n"][0]) if np.all(a["n"] == a["n"][0]) else None,
    }


def fisher_lsd(groups, level: float = 0.95) -> dict:
    a = one_way(groups)
    k = len(groups)
    t = float(t_ppf(0.5 + level / 2.0, a["df_error"]))
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = float(a["means"][i] - a["means"][j])
            se = math.sqrt(a["ms_error"] * (1.0 / a["n"][i] + 1.0 / a["n"][j]))
            rows.append((i, j, d, d - t * se, d + t * se, abs(d) > t * se))
    return {"t": t, "comparisons": rows}


def bonferroni(groups, level: float = 0.95) -> dict:
    a = one_way(groups)
    k = len(groups)
    m = k * (k - 1) // 2
    t = float(t_ppf(1.0 - (1.0 - level) / (2.0 * m), a["df_error"]))
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = float(a["means"][i] - a["means"][j])
            se = math.sqrt(a["ms_error"] * (1.0 / a["n"][i] + 1.0 / a["n"][j]))
            rows.append((i, j, d, d - t * se, d + t * se, abs(d) > t * se))
    return {"t": t, "comparisons": rows}


def holm(groups, level: float = 0.95) -> dict:
    """Holm-Bonferroni step-down familywise multiple comparisons across all C(k, 2) pairs."""
    a = one_way(groups)
    k = len(groups)
    alpha = 1.0 - level
    raw = []
    for i in range(k):
        for j in range(i + 1, k):
            d = float(a["means"][i] - a["means"][j])
            se = math.sqrt(a["ms_error"] * (1.0 / a["n"][i] + 1.0 / a["n"][j]))
            p_raw = float(2.0 * t_sf(abs(d) / se, a["df_error"])) if se > 0 else 0.0
            raw.append((i, j, d, se, p_raw))
    m = len(raw)
    order = np.argsort([r[4] for r in raw])
    p_adj = np.empty(m, float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * raw[idx][4]))
        p_adj[idx] = running_max
    rows = [
        (raw[idx][0], raw[idx][1], raw[idx][2], raw[idx][4], float(p_adj[idx]), bool(p_adj[idx] < alpha))
        for idx in range(m)
    ]
    return {"alpha": alpha, "comparisons": rows}


def scheffe(groups, level: float = 0.95) -> dict:
    """Scheffe simultaneous intervals valid across ALL linear contrasts (critical multiplier sqrt((k-1) F))."""
    a = one_way(groups)
    k = len(groups)
    mult = math.sqrt((k - 1) * float(f_ppf(level, k - 1, a["df_error"])))
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = float(a["means"][i] - a["means"][j])
            se = math.sqrt(a["ms_error"] * (1.0 / a["n"][i] + 1.0 / a["n"][j]))
            rows.append((i, j, d, d - mult * se, d + mult * se, abs(d) > mult * se))
    return {"multiplier": mult, "comparisons": rows}


def dunnett(groups, control: int = 0, level: float = 0.95, n_mc: int = 200_000, rng=None) -> dict:
    """Dunnett's (1955) comparisons of each treatment with a control via correlated multivariate-t draws."""
    a = one_way(groups)
    k = len(groups)
    if not (0 <= control < k):
        raise ValueError("control index out of range")
    rng = rng if rng is not None else np.random.default_rng(0)
    nu = a["df_error"]
    other_idx = [i for i in range(k) if i != control]
    corr = np.array(
        [
            [
                1.0
                if ii == jj
                else math.sqrt(
                    (a["n"][ii] * a["n"][jj]) / ((a["n"][control] + a["n"][ii]) * (a["n"][control] + a["n"][jj]))
                )
                for jj in other_idx
            ]
            for ii in other_idx
        ]
    )
    L = np.linalg.cholesky(corr)
    Z = rng.standard_normal((n_mc, k - 1)) @ L.T
    S = np.sqrt(rng.chisquare(nu, n_mc) / nu)
    crit = float(np.quantile(np.max(np.abs(Z), axis=1) / S, level))
    rows = []
    for i in other_idx:
        d = float(a["means"][i] - a["means"][control])
        se = math.sqrt(a["ms_error"] * (1.0 / a["n"][i] + 1.0 / a["n"][control]))
        rows.append((i, control, d, d - crit * se, d + crit * se, abs(d) > crit * se))
    return {"critical": crit, "comparisons": rows}


def contrast(groups, c, level: float = 0.95) -> dict:
    a = one_way(groups)
    c = np.asarray(c, float)
    if len(c) != len(groups):
        raise ValueError("Contrast vector length must match number of groups")
    est = float(c @ a["means"])
    se = math.sqrt(a["ms_error"] * float(np.sum(c**2 / a["n"])))
    t = est / se if se > 0 else (math.inf if est != 0 else 0.0)
    q = float(t_ppf(0.5 + level / 2.0, a["df_error"]))
    return {
        "estimate": est,
        "se": se,
        "t": t,
        "p": float(2.0 * t_sf(abs(t), a["df_error"])) if math.isfinite(t) else 0.0,
        "ci": (est - q * se, est + q * se),
    }


def table(a: dict) -> str:
    if "ss_treatment" in a:
        df_tot = a.get("df_total", a["df_treatment"] + a["df_error"])
        ss_tot = a.get("ss_total", a["ss_treatment"] + a["ss_error"])
        return (
            f"{'source':<12}{'df':>5}{'SS':>14}{'MS':>14}{'F':>10}{'p':>10}\n"
            f"{'treatment':<12}{a['df_treatment']:>5}{a['ss_treatment']:>14.5g}"
            f"{a['ms_treatment']:>14.5g}{a['F']:>10.3f}{a['p']:>10.4f}\n"
            f"{'error':<12}{a['df_error']:>5}{a['ss_error']:>14.5g}{a['ms_error']:>14.5g}\n"
            f"{'total':<12}{df_tot:>5}{ss_tot:>14.5g}"
        )
    lines = [f"{'source':<10}{'df':>5}{'SS':>14}{'MS':>14}{'F':>10}{'p':>10}   expected MS"]
    for k in a["ss"]:
        if k == "total":
            continue
        t = a["tests"].get(k)
        ft = f"{t['F']:>10.3f}{t['p']:>10.4f}" if t else " " * 20
        ems = a["expected_ms"].get(k, "") if "expected_ms" in a else ""
        ms_val = a["ms"].get(k, float("nan"))
        ms_str = f"{ms_val:>14.5g}" if math.isfinite(ms_val) else " " * 14
        lines.append(f"{k:<10}{a['df'][k]:>5}{a['ss'][k]:>14.5g}{ms_str}{ft}   {ems}")
    if "total" in a["ss"]:
        lines.append(f"{'total':<10}{a['df']['total']:>5}{a['ss']['total']:>14.5g}")
    return "\n".join(lines)
