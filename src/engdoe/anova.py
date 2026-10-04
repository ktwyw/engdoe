"""Analysis of variance for designed experiments: one-way and two-way layouts with fixed, random and
mixed effects, expected mean squares and variance components, nested designs, multiple comparisons
(Tukey HSD, Dunnett, Fisher LSD, Bonferroni), and contrasts.

>>> import numpy as np
>>> from engdoe import anova
>>> a = anova.one_way([[1, 2, 3], [4, 5, 6], [7, 8, 9.]])
>>> round(float(a["F"]), 4)
27.0
"""

from __future__ import annotations

import math

import numpy as np

from .special import f_sf, studentized_range_ppf, t_ppf, t_sf


def f_test(ms_num: float, ms_den: float, df1: int, df2: int) -> dict:
    f = ms_num / ms_den if ms_den > 0 else math.inf
    return {"F": f, "df1": df1, "df2": df2, "p": float(f_sf(f, df1, df2)) if math.isfinite(f) else 0.0}


def one_way(groups, random_effects: bool = False) -> dict:
    """One-way ANOVA from a list of arrays (unequal sizes allowed). With random_effects=True the variance
    components sigma_tau^2 = (MS_A - MS_E)/n0 (n0 = the harmonic-like mean group size) are returned."""
    groups = [np.asarray(g, float) for g in groups]
    ni = np.array([len(g) for g in groups])
    N = ni.sum()
    gm = np.concatenate(groups).mean()
    ss_a = float(sum(n * (g.mean() - gm) ** 2 for n, g in zip(ni, groups)))
    ss_e = float(sum(np.sum((g - g.mean()) ** 2) for g in groups))
    a = len(groups)
    ms_a, ms_e = ss_a / (a - 1), ss_e / (N - a)
    out = {
        "ss_treatment": ss_a,
        "ss_error": ss_e,
        "df_treatment": a - 1,
        "df_error": N - a,
        "ms_treatment": ms_a,
        "ms_error": ms_e,
        "means": np.array([g.mean() for g in groups]),
        "n": ni,
        **f_test(ms_a, ms_e, a - 1, N - a),
    }
    if random_effects:
        n0 = (N - np.sum(ni**2) / N) / (a - 1)
        out["sigma2_error"] = ms_e
        out["sigma2_treatment"] = max((ms_a - ms_e) / n0, 0.0)
        out["icc"] = out["sigma2_treatment"] / (out["sigma2_treatment"] + ms_e)
        out["expected_ms"] = {"treatment": f"sigma^2 + {n0:.3g} sigma_tau^2", "error": "sigma^2"}
    return out


def two_way(y, a_levels, b_levels, model: str = "fixed") -> dict:
    """Balanced two-way ANOVA with interaction from vectors y, A, B. model: 'fixed', 'random' (both random),
    'mixed' (A fixed, B random; the restricted model). Tests follow the expected mean squares:
    fixed: everything against error; random: A and B against AB; mixed: A against AB, B and AB against error."""
    y, A, B = np.asarray(y, float), np.asarray(a_levels), np.asarray(b_levels)
    al, bl = np.unique(A), np.unique(B)
    a, b = len(al), len(bl)
    n = len(y) // (a * b)
    gm = y.mean()
    ya = np.array([y[A == i].mean() for i in al])
    yb = np.array([y[B == j].mean() for j in bl])
    yab = np.array([[y[(A == i) & (B == j)].mean() for j in bl] for i in al])
    ss_a = b * n * float(np.sum((ya - gm) ** 2))
    ss_b = a * n * float(np.sum((yb - gm) ** 2))
    ss_ab = n * float(np.sum((yab - ya[:, None] - yb[None, :] + gm) ** 2))
    ss_t = float(np.sum((y - gm) ** 2))
    ss_e = ss_t - ss_a - ss_b - ss_ab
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
    """Two-stage nested design B within A (balanced): A tested against B(A) when B is random, B(A) against error."""
    y, A, B = np.asarray(y, float), np.asarray(a_levels), np.asarray(b_levels)
    al = np.unique(A)
    a = len(al)
    b = len(np.unique(B[A == al[0]]))
    n = len(y) // (a * b)
    gm = y.mean()
    ya = np.array([y[A == i].mean() for i in al])
    ss_a = b * n * float(np.sum((ya - gm) ** 2))
    ss_ba = 0.0
    for i, ai in enumerate(al):
        for bj in np.unique(B[A == ai]):
            ss_ba += n * (y[(A == ai) & (B == bj)].mean() - ya[i]) ** 2
    ss_t = float(np.sum((y - gm) ** 2))
    ss_e = ss_t - ss_a - ss_ba
    df = {"A": a - 1, "B(A)": a * (b - 1), "error": a * b * (n - 1)}
    ms = {"A": ss_a / df["A"], "B(A)": ss_ba / df["B(A)"], "error": ss_e / df["error"]}
    tests = {
        "A": f_test(ms["A"], ms["B(A)"], df["A"], df["B(A)"]),
        "B(A)": f_test(ms["B(A)"], ms["error"], df["B(A)"], df["error"]),
    }
    vc = {
        "error": ms["error"],
        "B(A)": max((ms["B(A)"] - ms["error"]) / n, 0.0),
        "A": max((ms["A"] - ms["B(A)"]) / (b * n), 0.0),
    }
    return {
        "ss": {"A": ss_a, "B(A)": ss_ba, "error": ss_e},
        "df": df,
        "ms": ms,
        "tests": tests,
        "variance_components": vc,
    }


def tukey_hsd(groups, level: float = 0.95) -> dict:
    """Tukey's honest significant difference for all pairwise comparisons of group means."""
    a = one_way(groups)
    k = len(groups)
    q = studentized_range_ppf(level, k, a["df_error"])
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = a["means"][i] - a["means"][j]
            se = math.sqrt(a["ms_error"] / 2 * (1 / a["n"][i] + 1 / a["n"][j]))
            rows.append((i, j, d, d - q * se, d + q * se, abs(d) > q * se))
    return {
        "q": q,
        "comparisons": rows,
        "hsd_equal_n": q * math.sqrt(a["ms_error"] / a["n"][0]) if np.all(a["n"] == a["n"][0]) else None,
    }


def fisher_lsd(groups, level: float = 0.95) -> dict:
    a = one_way(groups)
    k = len(groups)
    t = t_ppf(0.5 + level / 2, a["df_error"])
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = a["means"][i] - a["means"][j]
            se = math.sqrt(a["ms_error"] * (1 / a["n"][i] + 1 / a["n"][j]))
            rows.append((i, j, d, d - t * se, d + t * se, abs(d) > t * se))
    return {"t": t, "comparisons": rows}


def bonferroni(groups, level: float = 0.95) -> dict:
    a = one_way(groups)
    k = len(groups)
    m = k * (k - 1) // 2
    t = t_ppf(1 - (1 - level) / (2 * m), a["df_error"])
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            d = a["means"][i] - a["means"][j]
            se = math.sqrt(a["ms_error"] * (1 / a["n"][i] + 1 / a["n"][j]))
            rows.append((i, j, d, d - t * se, d + t * se, abs(d) > t * se))
    return {"t": t, "comparisons": rows}


def dunnett(groups, control: int = 0, level: float = 0.95, n_mc: int = 200_000, rng=None) -> dict:
    """Dunnett's comparisons of each treatment with a control; the critical value is obtained by Monte Carlo
    from the joint distribution of the k - 1 correlated t statistics (correlation 1/2 for equal n)."""
    a = one_way(groups)
    k = len(groups)
    rng = rng if rng is not None else np.random.default_rng(0)
    nu = a["df_error"]
    corr = np.array(
        [
            [
                1.0
                if i == j
                else math.sqrt(
                    a["n"][i + (i >= control)]
                    * a["n"][j + (j >= control)]
                    / ((a["n"][control] + a["n"][i + (i >= control)]) * (a["n"][control] + a["n"][j + (j >= control)]))
                )
                for j in range(k - 1)
            ]
            for i in range(k - 1)
        ]
    )
    L = np.linalg.cholesky(corr)
    Z = rng.standard_normal((n_mc, k - 1)) @ L.T
    S = np.sqrt(rng.chisquare(nu, n_mc) / nu)
    crit = float(np.quantile(np.max(np.abs(Z), axis=1) / S, level))
    rows = []
    for i in range(k):
        if i == control:
            continue
        d = a["means"][i] - a["means"][control]
        se = math.sqrt(a["ms_error"] * (1 / a["n"][i] + 1 / a["n"][control]))
        rows.append((i, control, d, d - crit * se, d + crit * se, abs(d) > crit * se))
    return {"critical": crit, "comparisons": rows}


def contrast(groups, c, level: float = 0.95) -> dict:
    a = one_way(groups)
    c = np.asarray(c, float)
    est = float(c @ a["means"])
    se = math.sqrt(a["ms_error"] * np.sum(c**2 / a["n"]))
    t = est / se
    q = t_ppf(0.5 + level / 2, a["df_error"])
    return {
        "estimate": est,
        "se": se,
        "t": t,
        "p": float(2 * t_sf(abs(t), a["df_error"])),
        "ci": (est - q * se, est + q * se),
    }


def table(a: dict) -> str:
    if "ss_treatment" in a:
        return (
            f"{'source':<12}{'df':>5}{'SS':>14}{'MS':>14}{'F':>10}{'p':>10}\n"
            f"{'treatment':<12}{a['df_treatment']:>5}{a['ss_treatment']:>14.5g}{a['ms_treatment']:>14.5g}{a['F']:>10.3f}{a['p']:>10.4f}\n"
            f"{'error':<12}{a['df_error']:>5}{a['ss_error']:>14.5g}{a['ms_error']:>14.5g}"
        )
    lines = [f"{'source':<10}{'df':>5}{'SS':>14}{'MS':>14}{'F':>10}{'p':>10}   expected MS"]
    for k in a["ss"]:
        if k == "total":
            continue
        t = a["tests"].get(k)
        ft = f"{t['F']:>10.3f}{t['p']:>10.4f}" if t else " " * 20
        ems = a["expected_ms"].get(k, "") if "expected_ms" in a else ""
        lines.append(f"{k:<10}{a['df'][k]:>5}{a['ss'][k]:>14.5g}{a['ms'].get(k, float('nan')):>14.5g}{ft}   {ems}")
    return "\n".join(lines)
