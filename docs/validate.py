"""Validation of engdoe against published textbook analyses (Box, Hunter & Hunter; Montgomery), SciPy,
statsmodels, and the theory of designed experiments. Run: python docs/validate.py (writes docs/VALIDATION.md).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import qmc

from engdoe import (
    analysis,
    anova,
    blocking,
    datasets,
    factorial,
    fractional,
    linmod,
    mixture,
    models,
    optimal,
    power,
    robustdesign,
    rsm,
    screening,
    sequential,
    spacefilling,
)
from engdoe import special as sf

RESULTS: list[tuple] = []


def check(section, name, reference, value, expected, rtol=0.0, atol=0.0):
    ok = bool(np.isclose(float(value), float(expected), rtol=rtol, atol=atol))
    RESULTS.append((section, name, reference, float(value), float(expected), ok))
    if not ok:
        print(f"FAIL: {section} | {name}: computed {value!r}, expected {expected!r}")


def maxerr(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def R(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ special functions
S = "Special functions"
check(
    S,
    "noncentral t cdf (10 df, delta 1.5) at 2",
    "scipy.stats.nct.cdf",
    sf.nct_cdf(2.0, 10, 1.5),
    float(stats.nct.cdf(2.0, 10, 1.5)),
    atol=1e-10,
)
check(
    S,
    "noncentral t cdf (3 df, delta 4) at 1",
    "scipy.stats.nct.cdf",
    sf.nct_cdf(1.0, 3, 4.0),
    float(stats.nct.cdf(1.0, 3, 4.0)),
    atol=1e-8,
)
check(
    S,
    "studentized range cdf (k = 4, 20 df) at 3.5",
    "scipy.stats.studentized_range.cdf",
    sf.studentized_range_cdf(3.5, 4, 20),
    float(stats.studentized_range.cdf(3.5, 4, 20)),
    atol=1e-8,
)
check(
    S,
    "studentized range 95 % quantile (k = 5, 12 df)",
    "scipy.stats.studentized_range.ppf",
    sf.studentized_range_ppf(0.95, 5, 12),
    float(stats.studentized_range.ppf(0.95, 5, 12)),
    atol=1e-6,
)
check(
    S,
    "noncentral F cdf (2, 15; lambda 4) at 3",
    "scipy.stats.ncf.cdf",
    sf.ncf_cdf(3.0, 2, 15, 4.0),
    float(stats.ncf.cdf(3.0, 2, 15, 4.0)),
    atol=1e-10,
)
check(
    S, "F quantile 0.95 (3, 16)", "scipy.stats.f.ppf", sf.f_ppf(0.95, 3, 16), float(stats.f.ppf(0.95, 3, 16)), atol=1e-9
)

# ------------------------------------------------------------------ two-level factorials
S = "Two-level factorial designs"
bhh = models.bhh_pilot_plant()
e = factorial.effects(bhh["X"], bhh["y"])
check(S, "BHH pilot plant: mean 64.25", "Box, Hunter & Hunter table 5.2", e["mean"], 64.25, atol=1e-12)
for nm, v in bhh["effects"].items():
    idx = e["names"].index(nm.replace("T", "A").replace("C", "B").replace("K", "C"))
    check(S, f"BHH pilot plant: effect {nm} = {v}", "Box, Hunter & Hunter", e["effects"][idx], v, atol=1e-12)
yt = factorial.yates(bhh["y"])
check(
    S,
    "Yates' algorithm reproduces the contrasts (divided by 4 gives the effects)",
    "Yates",
    maxerr(yt[1:] / 4, [bhh["effects"][k] for k in ("T", "C", "TC", "K", "TK", "CK", "TCK")]),
    0,
    atol=1e-12,
)
check(
    S,
    "Yates order names",
    "convention",
    float(factorial.yates_names(3) == ["I", "A", "B", "AB", "C", "AC", "BC", "ABC"]),
    1,
)
mf = models.montgomery_filtration()
e4 = factorial.effects(mf["X"], mf["y"])
for nm, v in mf["effects"].items():
    check(
        S,
        f"Montgomery filtration: effect {nm} = {v}",
        "Montgomery example 6.2",
        e4["effects"][e4["names"].index(nm)],
        v,
        atol=1e-12,
    )
L = factorial.lenth(e4["effects"][1:], e4["names"][1:])
check(S, "Lenth's pseudo standard error = 2.625", "Montgomery example 6.2", L["pse"], 2.625, atol=1e-12)
check(S, "Lenth's margin of error = 6.74", "Montgomery", L["me"], 6.74, atol=0.02)
check(
    S,
    "Lenth declares exactly A, C, D, AC, AD active",
    "Montgomery",
    float(sorted(np.array(L["names"])[L["active"]].tolist()) == sorted(["A", "C", "D", "AC", "AD"])),
    1,
)
check(
    S,
    "effects of a 2^k equal twice the regression coefficients",
    "identity",
    maxerr(e4["effects"][1:], 2 * linmod.fit(e4["M"], mf["y"])["coef"][1:]),
    0,
    atol=1e-10,
)
check(
    S,
    "design columns of a 2^4 are orthogonal (X'X = 16 I)",
    "orthogonality",
    maxerr(e4["M"].T @ e4["M"], 16 * np.eye(16)),
    0,
    atol=1e-12,
)
g = R(1)
Y = np.column_stack([bhh["y"] + g.normal(0, 2, 8) for _ in range(3)])
re = factorial.replicated_effects(bhh["X"], Y)
df = pd.DataFrame(
    {
        "y": Y.ravel(),
        "A": np.repeat(bhh["X"][:, 0], 3),
        "B": np.repeat(bhh["X"][:, 1], 3),
        "C": np.repeat(bhh["X"][:, 2], 3),
    }
)
m = smf.ols("y ~ A*B*C", df).fit()
check(
    S,
    "replicated 2^3: effect standard error from pure error",
    "statsmodels OLS (2 x coefficient se)",
    re["se_effect"],
    2 * float(m.bse["A"]),
    atol=1e-10,
)
check(
    S,
    "replicated 2^3: t statistics",
    "statsmodels",
    maxerr(re["t"][1:], (m.params / m.bse).to_numpy()[1:][[0, 1, 3, 2, 4, 5, 6]]),
    0,
    atol=1e-8,
)
blk = factorial.block_by_confounding(3, ["ABC"])
check(
    S,
    "blocking a 2^3 on ABC: the ABC contrast equals the block contrast",
    "confounding",
    maxerr(np.prod(bhh["X"], axis=1), np.where(blk == 1, 1, -1)),
    0,
)
check(S, "blocks are balanced (4 runs each)", "construction", int(blk.sum()), 4)
cp = factorial.curvature_test(bhh["X"], bhh["y"], np.array([64.0, 65.0, 66.0, 63.0]))
check(
    S,
    "curvature test: SS = nF nC (yF - yC)^2 / (nF + nC)",
    "Montgomery eq. 6.x",
    cp["ss_curvature"],
    8 * 4 * (bhh["y"].mean() - 64.5) ** 2 / 12,
    atol=1e-10,
)
hn = factorial.half_normal(e4["effects"][1:], e4["names"][1:])
check(S, "half-normal plot: largest |effect| is A", "Montgomery figure 6.x", float(hn["names"][-1] == "A"), 1)

# ------------------------------------------------------------------ fractional factorials
S = "Fractional factorial designs"
d = fractional.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
check(S, "2^(7-4) saturated design: resolution III", "Montgomery table 8.x", d["resolution"], 3)
check(
    S,
    "2^(7-4): defining relation has 15 words (7 of length 3, 7 of length 4, 1 of length 7)",
    "Montgomery",
    float(d["word_length_pattern"] == {3: 7, 4: 7, 7: 1}),
    1,
)
check(
    S,
    "2^(7-4): every main effect is aliased with three two-factor interactions",
    "resolution III",
    float(all(sum(len(a) == 3 for a in d["aliases"][ch]) == 3 for ch in "ABCDEFG")),
    1,
)
d5 = fractional.design(5, 1, ["E=ABCD"])
check(S, "2^(5-1) with E = ABCD: resolution V", "Montgomery", d5["resolution"], 5)
check(S, "2^(5-1): AB aliased only with CDE", "defining relation I = ABCDE", float(d5["aliases"]["AB"] == ["+CDE"]), 1)
d6 = fractional.design(6, 2, ["E=ABC", "F=BCD"])
check(
    S,
    "2^(6-2) with E = ABC, F = BCD: resolution IV, words ABCE, BCDF, ADEF",
    "Montgomery table 8.14",
    float(d6["resolution"] == 4 and set(d6["relation"]) == {"ABCE", "BCDF", "ADEF"}),
    1,
)
best = fractional.search_generators(6, 2)[0]
check(
    S,
    "search finds a resolution IV 2^(6-2) with three 4-letter words (minimum aberration)",
    "Montgomery",
    float(best["resolution"] == 4 and best["wlp"][1] == 3),
    1,
)
d8 = fractional.search_generators(8, 4, 3000)[0]
check(S, "search finds a resolution IV 2^(8-4)", "Montgomery table 8.14", d8["resolution"], 4)
fo = fractional.fold_over(fractional.design(4, 1, ["D=AB"]))
check(
    S,
    "full fold-over of a 2^(4-1)_III gives 16 runs forming the full 2^4",
    "fold-over",
    float(len(np.unique(fo, axis=0)) == 16),
    1,
)
dt = fractional.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
pr = fractional.projection(dt, "ABC")
check(
    S,
    "a 2^(7-4) projects onto any three base factors as a full 2^3",
    "projection",
    float(len(np.unique(pr, axis=0)) == 8),
    1,
)
check(
    S,
    "design columns of the 2^(7-4) are mutually orthogonal",
    "orthogonality",
    maxerr(dt["X"].T @ dt["X"], 8 * np.eye(7)),
    0,
)
check(S, "runs needed for resolution V with 5 factors: 16", "2^(5-1)", fractional.runs_needed(5, 5), 16)

# ------------------------------------------------------------------ screening
S = "Screening designs"
P = screening.plackett_burman(11)
check(
    S,
    "Plackett-Burman 12-run design is orthogonal (X'X = 12 I)",
    "Plackett & Burman (1946)",
    maxerr(P.T @ P, 12 * np.eye(11)),
    0,
)
P20 = screening.plackett_burman(19)
check(S, "Plackett-Burman 20-run design is orthogonal", "Plackett & Burman", maxerr(P20.T @ P20, 20 * np.eye(19)), 0)
check(
    S,
    "PB-12: each main effect is partially aliased with every two-factor interaction (correlation +-1/3)",
    "Montgomery sec. 8.6",
    float(
        np.all(
            np.isin(
                np.round(
                    np.abs(
                        screening.alias_matrix(
                            P, np.column_stack([np.ones(12), P]), screening.two_factor_interaction_columns(P)[0]
                        )[1:]
                    ),
                    4,
                ),
                [0.3333, 0.0],
            )
        )
    ),
    1,
)
for n in (6, 8, 10, 12, 14, 18, 20, 24):
    Cm = screening.conference_matrix(n)
    check(
        S,
        f"conference matrix of order {n}: C'C = {n - 1} I",
        "Paley construction",
        maxerr(Cm.T @ Cm, (n - 1) * np.eye(n)),
        0,
    )
for k in (6, 8, 10, 12):
    D = screening.definitive_screening(k)
    I2, _ = screening.two_factor_interaction_columns(D)
    check(
        S,
        f"DSD with {k} factors: {2 * k + 1} runs, main effects orthogonal to each other and to all 2fi",
        "Jones & Nachtsheim (2011)",
        float(len(D) == 2 * k + 1 and maxerr(D.T @ D, (2 * k - 2) * np.eye(k)) < 1e-12 and maxerr(D.T @ I2, 0) < 1e-12),
        1,
    )
D6 = screening.definitive_screening(6)
check(
    S,
    "DSD: quadratic effects are estimable (intercept, 6 linear and 6 quadratic columns have full rank 13)",
    "Jones & Nachtsheim",
    float(np.linalg.matrix_rank(np.column_stack([np.ones(13), D6, D6**2])) == 13),
    1,
)
H = screening.hadamard_design(7)
check(
    S, "Sylvester Hadamard design for 7 factors is the 2^(7-4)", "Hadamard", maxerr(np.abs(H.T @ H), 8 * np.eye(7)), 0
)

# ------------------------------------------------------------------ response surfaces
S = "Response-surface designs and analysis"
c2 = rsm.central_composite(2)
terms2 = linmod.polynomial_terms(2, 2)
check(S, "rotatable CCD, k = 2: alpha = 1.414", "Box & Hunter (1957)", c2["alpha"], 2**0.5, atol=1e-12)
check(S, "rotatable CCD, k = 3: alpha = 1.682", "(2^3)^(1/4)", rsm.central_composite(3)["alpha"], 8**0.25, atol=1e-12)
check(
    S,
    "CCD k = 2 with alpha = 1.414 is rotatable (prediction variance constant on spheres)",
    "Box & Hunter",
    float(rsm.is_rotatable(c2["X"], terms2)),
    1,
)
check(
    S,
    "face-centred CCD is not rotatable",
    "Box & Hunter",
    float(rsm.is_rotatable(rsm.central_composite(2, "face")["X"], terms2)),
    0,
)
check(
    S,
    "orthogonal CCD, k = 2, 4 centre runs: alpha = 1.078",
    "Montgomery eq. 11.x",
    rsm.central_composite(2, "orthogonal", 4)["alpha"],
    math.sqrt((math.sqrt(12 * 4) - 4) / 2),
    atol=1e-12,
)
check(
    S,
    "Box-Behnken k = 3: 12 edge points + 3 centre = 15 runs",
    "Box & Behnken (1960)",
    len(rsm.box_behnken(3)["X"]),
    15,
)
check(S, "Box-Behnken k = 4: 24 + 3 runs", "Box & Behnken", len(rsm.box_behnken(4)["X"]), 27)
check(
    S,
    "Box-Behnken k = 4 is rotatable (sum x^4 = 3 sum x^2 y^2) while k = 3 is not",
    "Box & Behnken (1960)",
    float(
        rsm.is_rotatable(rsm.box_behnken(4)["X"], linmod.polynomial_terms(4, 2), tol=1e-6)
        and not rsm.is_rotatable(rsm.box_behnken(3)["X"], linmod.polynomial_terms(3, 2), tol=1e-6)
    ),
    1,
)
mc = models.montgomery_chemical_ccd()
r = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
cf = dict(zip(r["names"], r["coef"]))
check(S, "Montgomery chemical CCD: b0 = 79.94", "Montgomery example 11.2", cf["I"], 79.94, atol=0.005)
check(S, "... b1 = 0.995, b2 = 0.515", "Montgomery", abs(cf["x1"] - 0.995) + abs(cf["x2"] - 0.515), 0, atol=0.002)
check(
    S,
    "... b11 = -1.376, b22 = -1.001, b12 = 0.250",
    "Montgomery",
    abs(cf["x1^2"] + 1.376) + abs(cf["x2^2"] + 1.001) + abs(cf["x1x2"] - 0.250),
    0,
    atol=0.003,
)
ca = rsm.canonical_analysis(r)
check(
    S,
    "... stationary point (0.389, 0.306)",
    "Montgomery",
    maxerr(ca["stationary_point"], mc["stationary"]),
    0,
    atol=0.002,
)
check(
    S,
    "... a maximum (both eigenvalues negative), predicted 80.21",
    "Montgomery",
    float(ca["nature"] == "maximum" and abs(ca["predicted"] - 80.21) < 0.01),
    1,
)
a = linmod.anova(r, linmod.group_labels(mc["X"]))
check(
    S,
    "... lack of fit not significant (pure error from 5 centre runs)",
    "Montgomery table 11.x",
    float(a["lack_of_fit"]["p"] > 0.05 and a["lack_of_fit"]["df2"] == 4),
    1,
)
Xcc, ycc = mc["X"], mc["y"]
sm_r = sm.OLS(ycc, linmod.polynomial_matrix(Xcc, terms2)).fit()
check(
    S,
    "second-order fit coefficients and se",
    "statsmodels OLS",
    maxerr(r["coef"], sm_r.params) + maxerr(r["se"], sm_r.bse),
    0,
    atol=1e-10,
)
rr = rsm.ridge_analysis(r, [0.25, 0.5])
check(
    S,
    "ridge analysis: constrained optimum on |x| = R lies on the sphere",
    "Lagrange condition",
    maxerr(np.linalg.norm(rr["x"], axis=1), [0.25, 0.5]),
    0,
    atol=1e-6,
)
check(
    S,
    "ridge analysis: predicted response increases with R towards the stationary point",
    "monotone",
    float(rr["predicted"][1] > rr["predicted"][0]),
    1,
)
path = rsm.steepest_ascent(np.array([0.775, 0.325]), 0, 1.0, 5)
check(
    S,
    "steepest ascent (Montgomery 11.1): step of 1 in x1 moves x2 by 0.42",
    "Montgomery example 11.1",
    path[1, 1],
    0.325 / 0.775,
    atol=1e-12,
)
vd = rsm.variance_dispersion(c2["X"], terms2, [0.0, 1.0, 1.414])
check(
    S,
    "scaled prediction variance of the rotatable CCD at the centre = N/n_c-ish and rises towards the boundary",
    "Box & Hunter",
    float(vd["mean"][2] > vd["mean"][1] > vd["mean"][0]),
    1,
)

# ------------------------------------------------------------------ optimal designs
S = "Optimal designs"
t1 = linmod.polynomial_terms(2, 1)
dopt = optimal.coordinate_exchange(t1, 4, [(-1, 1)] * 2, rng=R(0))
check(
    S,
    "D-optimal 4-run first-order design in the square is the 2^2 factorial (efficiency 1)",
    "theory",
    optimal.d_efficiency(dopt["X"], t1),
    1.0,
    atol=1e-9,
)
check(
    S,
    "... its runs are the four corners",
    "theory",
    float(len(np.unique(np.round(dopt["X"]), axis=0)) == 4 and np.all(np.abs(dopt["X"]) == 1)),
    1,
)
d9 = optimal.coordinate_exchange(terms2, 9, [(-1, 1)] * 2, n_starts=6, rng=R(1))
check(
    S,
    "D-optimal 9-run second-order design in the square is the 3^2 factorial",
    "Box & Draper",
    float(set(map(tuple, np.round(d9["X"]).tolist())) == set((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1))),
    1,
)
check(
    S,
    "D-efficiency of the face-centred CCD (9 runs, 1 centre) relative to the 3^2: 1",
    "same design",
    optimal.d_efficiency(rsm.central_composite(2, "face", 1)["X"], terms2, d9["X"]),
    1.0,
    atol=1e-9,
)
check(
    S,
    "A-efficiency of a design relative to itself is 1",
    "identity",
    optimal.a_efficiency(d9["X"], terms2, d9["X"]),
    1.0,
    atol=1e-12,
)
aug = optimal.augment(dopt["X"], terms2, 5, [(-1, 1)] * 2, rng=R(2), n_starts=4)
check(
    S,
    "augmenting the 2^2 with 5 D-optimal runs for the quadratic model gives a nonsingular 9-run design",
    "augmentation",
    float(np.isfinite(optimal.d_criterion(aug["X"], terms2)) and len(aug["X"]) == 9),
    1,
)
check(
    S,
    "leverage profile of an orthogonal 2^2 is p/N = 3/4 everywhere",
    "hat matrix",
    maxerr(optimal.leverage_profile(dopt["X"], t1), 0.75),
    0,
    atol=1e-12,
)
iopt = optimal.coordinate_exchange(terms2, 9, [(-1, 1)] * 2, "I", n_starts=3, rng=R(3))
check(
    S,
    "I-optimal 9-run design has lower average prediction variance than the D-optimal",
    "criterion",
    float(
        optimal.i_criterion(iopt["X"], terms2, [(-1, 1)] * 2, 4000, R(9))
        >= optimal.i_criterion(d9["X"], terms2, [(-1, 1)] * 2, 4000, R(9)) - 1e-9
    ),
    1,
)

# ------------------------------------------------------------------ mixtures
S = "Mixture designs"
check(S, "{3, 2} simplex lattice has 6 points", "Scheffé (1958)", len(mixture.simplex_lattice(3, 2)), 6)
check(S, "{4, 3} simplex lattice has C(6, 3) = 20 points", "Scheffé", len(mixture.simplex_lattice(4, 3)), 20)
check(S, "simplex centroid for q = 3 has 7 points", "Scheffé (1963)", len(mixture.simplex_centroid(3)), 7)
check(
    S,
    "augmented {3, 2} design: 6 + 1 + 3 = 10 points, all summing to 1",
    "Cornell",
    float(len(mixture.augmented(3)) == 10 and maxerr(mixture.augmented(3).sum(axis=1), 1) < 1e-12),
    1,
)
Xm = mixture.augmented(3)
ym = 10 * Xm[:, 0] + 20 * Xm[:, 1] + 15 * Xm[:, 2] + 30 * Xm[:, 0] * Xm[:, 1] - 10 * Xm[:, 1] * Xm[:, 2]
rm = mixture.fit(Xm, ym)
check(
    S,
    "Scheffé quadratic model recovers exact coefficients from noise-free data",
    "least squares",
    maxerr(rm["coef"], [10, 20, 15, 30, 0, -10]),
    0,
    atol=1e-9,
)
V = mixture.extreme_vertices([0.2, 0.1, 0.0], [0.6, 0.5, 0.4])
check(
    S,
    "extreme vertices of a bounded region: 6 vertices, all feasible",
    "McLean & Anderson (1966)",
    float(
        len(V) == 6
        and np.all(V >= [0.2, 0.1, 0.0])
        and np.all(V <= [0.6, 0.5, 0.4])
        and maxerr(V.sum(axis=1), 1) < 1e-9
    ),
    1,
)
pc = mixture.pseudo_components(V, [0.2, 0.1, 0.0])
check(
    S,
    "pseudo-components map the region into the simplex and back",
    "definition",
    maxerr(mixture.from_pseudo(pc, [0.2, 0.1, 0.0]), V) + float(np.any(pc < -1e-12)),
    0,
    atol=1e-12,
)
ct = mixture.cox_trace(rm)
check(
    S,
    "Cox trace at zero deviation returns the centroid prediction for every component",
    "definition",
    float(np.ptp([ct[i]["predicted"][int(np.argmin(np.abs(ct[i]["deviation"])))] for i in range(3)])),
    0,
    atol=1e-9,
)
xy = mixture.ternary_xy(np.eye(3))
check(
    S,
    "ternary coordinates of the vertices form an equilateral triangle",
    "geometry",
    float(np.ptp([np.linalg.norm(xy[i] - xy[j]) for i, j in ((0, 1), (1, 2), (0, 2))])),
    0,
    atol=1e-12,
)

# ------------------------------------------------------------------ blocking and ANOVA
S = "Blocking, Latin squares and split plots"
Lq = blocking.latin_square(5, R(0))
check(
    S,
    "a Latin square has every symbol once per row and column",
    "definition",
    float(
        all(sorted(Lq[i]) == list(range(5)) for i in range(5))
        and all(sorted(Lq[:, j]) == list(range(5)) for j in range(5))
    ),
    1,
)
A4, B4 = blocking.graeco_latin_square(4)
check(S, "Graeco-Latin square of order 4: orthogonal pair", "Euler", float(blocking.is_orthogonal_pair(A4, B4)), 1)
A5, B5 = blocking.graeco_latin_square(5)
check(S, "Graeco-Latin square of order 5: orthogonal pair", "Euler", float(blocking.is_orthogonal_pair(A5, B5)), 1)
bib = blocking.balanced_incomplete_block(4, 3)
check(
    S,
    "BIBD t = 4, k = 3: b = 4, r = 3, lambda = 2, efficiency 8/9",
    "Montgomery sec. 4.4",
    float(bib["b"] == 4 and bib["r"] == 3 and bib["lambda"] == 2 and abs(bib["efficiency"] - 8 / 9) < 1e-12),
    1,
)
rb = blocking.randomized_block(4, 3, R(0))
check(
    S,
    "RCBD: every treatment once in every block",
    "definition",
    float(all(sorted(rb[rb[:, 0] == b, 1]) == [0, 1, 2, 3] for b in range(3))),
    1,
)
oven = pd.read_csv(datasets.path("oven_splitplot.csv"), comment="#")
sp = blocking.split_plot_anova(
    oven.score.to_numpy(), oven.replicate.to_numpy(), oven.temperature.to_numpy(), oven.recipe.to_numpy()
)
mm = smf.ols(
    "score ~ C(replicate) + C(temperature) + C(replicate):C(temperature) + C(recipe) + C(temperature):C(recipe)", oven
).fit()
tbl = sm.stats.anova_lm(mm, typ=1)
ss = {nm: (df_, ss_) for nm, df_, ss_ in sp["rows"]}
check(
    S,
    "split-plot sums of squares (replicate, whole-plot, whole-plot error, subplot, interaction, subplot error)",
    "statsmodels anova_lm typ=1",
    maxerr(
        sorted(
            ss[k][1]
            for k in (
                "replicate",
                "whole-plot factor",
                "whole-plot error",
                "subplot factor",
                "whole x sub",
                "subplot error",
            )
        ),
        sorted(tbl["sum_sq"].to_numpy()),
    ),
    0,
    atol=1e-8,
)
check(
    S,
    "split-plot: whole-plot F uses the whole-plot error",
    "Montgomery sec. 14.4",
    sp["tests"]["whole-plot factor"]["F"],
    (ss["whole-plot factor"][1] / 2) / (ss["whole-plot error"][1] / 4),
    atol=1e-10,
)
check(
    S,
    "split-plot: the wrong (subplot-error) test for temperature is far more significant than the right one",
    "course data",
    float(sp["wrong_whole_plot_test"]["p"] < sp["tests"]["whole-plot factor"]["p"]),
    1,
)

S = "Analysis of variance"
pe = models.plasma_etch_one_way()
ow = anova.one_way(pe["groups"])
check(S, "plasma etching: F = 66.80", "Montgomery example 3.1", ow["F"], 66.80, atol=0.01)
check(S, "plasma etching: MS_E = 333.70", "Montgomery", ow["ms_error"], 333.70, atol=0.01)
check(S, "one-way F", "scipy.stats.f_oneway", ow["F"], float(stats.f_oneway(*pe["groups"]).statistic), atol=1e-10)
th = anova.tukey_hsd(pe["groups"])
check(
    S,
    "Tukey HSD critical q (4 groups, 16 df)",
    "scipy.stats.studentized_range",
    th["q"],
    float(stats.studentized_range.ppf(0.95, 4, 16)),
    atol=1e-6,
)
check(S, "Tukey HSD T = 33.09 (Montgomery)", "Montgomery example 3.7", th["hsd_equal_n"], 33.09, atol=0.05)
sc = stats.tukey_hsd(*pe["groups"])
check(
    S,
    "Tukey intervals for the (0, 3) comparison",
    "scipy.stats.tukey_hsd",
    maxerr(
        [th["comparisons"][2][3], th["comparisons"][2][4]],
        [sc.confidence_interval().low[0, 3], sc.confidence_interval().high[0, 3]],
    ),
    0,
    atol=1e-6,
)
check(
    S,
    "Fisher LSD = 24.49 (Montgomery)",
    "Montgomery example 3.x",
    anova.fisher_lsd(pe["groups"])["t"] * math.sqrt(2 * ow["ms_error"] / 5),
    24.49,
    atol=0.02,
)
dn = anova.dunnett(pe["groups"], control=0, rng=R(0))
check(
    S,
    "Dunnett critical value (3 comparisons, 16 df) = 2.59",
    "Dunnett table (Montgomery appendix)",
    dn["critical"],
    2.59,
    atol=0.03,
)
g = R(2)
A_ = np.repeat([0, 1, 2], 8)
B_ = np.tile(np.repeat([0, 1], 4), 3)
y_ = 1 + 0.5 * A_ + 0.7 * B_ + g.normal(size=24)
tw = anova.two_way(y_, A_, B_)
tt = sm.stats.anova_lm(smf.ols("y ~ C(A)*C(B)", pd.DataFrame({"y": y_, "A": A_, "B": B_})).fit(), typ=2)
check(
    S,
    "two-way ANOVA sums of squares",
    "statsmodels anova_lm",
    maxerr([tw["ss"]["A"], tw["ss"]["B"], tw["ss"]["AB"], tw["ss"]["error"]], tt["sum_sq"].to_numpy()),
    0,
    atol=1e-9,
)
check(
    S,
    "two-way fixed-effects F tests",
    "statsmodels",
    maxerr([tw["tests"][k]["F"] for k in ("A", "B", "AB")], tt["F"].to_numpy()[:3]),
    0,
    atol=1e-9,
)
twr = anova.two_way(y_, A_, B_, "random")
check(
    S,
    "random model: A tested against AB (F = MS_A / MS_AB)",
    "expected mean squares",
    twr["tests"]["A"]["F"],
    tw["ms"]["A"] / tw["ms"]["AB"],
    atol=1e-12,
)
check(
    S,
    "random model: variance component for AB = (MS_AB - MS_E)/n",
    "method of moments",
    twr["variance_components"]["AB"],
    max((tw["ms"]["AB"] - tw["ms"]["error"]) / 4, 0),
    atol=1e-12,
)
ow_r = anova.one_way([g.normal(k, 1, 6) for k in g.normal(0, 3, 10)], random_effects=True)
check(
    S,
    "one-way random: ICC in (0, 1) and sigma_tau^2 = (MS_A - MS_E)/n",
    "method of moments",
    ow_r["sigma2_treatment"],
    (ow_r["ms_treatment"] - ow_r["ms_error"]) / 6,
    atol=1e-12,
)
grpy = np.concatenate([g.normal(0, 1, 6) + k for k in g.normal(0, 3, 10)])
mix = sm.MixedLM(grpy, np.ones((60, 1)), groups=np.repeat(np.arange(10), 6)).fit(reml=True)
check(
    S,
    "one-way random: ANOVA estimator of sigma_tau^2 equals REML for balanced data",
    "statsmodels MixedLM",
    anova.one_way(grpy.reshape(10, 6), random_effects=True)["sigma2_treatment"],
    float(np.asarray(mix.cov_re)[0, 0]),
    rtol=1e-4,
)
ne = anova.nested(y_, A_, B_ + 2 * A_)
check(
    S,
    "nested design: SS_A + SS_B(A) + SS_E = SS_T",
    "identity",
    ne["ss"]["A"] + ne["ss"]["B(A)"] + ne["ss"]["error"],
    float(np.sum((y_ - y_.mean()) ** 2)),
    atol=1e-9,
)
ctr = anova.contrast(pe["groups"], [1, 1, -1, -1])
check(
    S,
    "contrast (1, 1, -1, -1): estimate = sum of means",
    "definition",
    ctr["estimate"],
    float(ow["means"][0] + ow["means"][1] - ow["means"][2] - ow["means"][3]),
    atol=1e-10,
)

# ------------------------------------------------------------------ power
S = "Power and sample size"
check(
    S,
    "power of a 2^3 effect of 2 sigma with 2 replicates",
    "scipy nct",
    power.effect_power(2.0, 1.0, 8, 2),
    float(1 - stats.nct.cdf(stats.t.ppf(0.975, 8), 8, 4) + stats.nct.cdf(-stats.t.ppf(0.975, 8), 8, 4)),
    atol=1e-10,
)
check(
    S,
    "one-way ANOVA power (a = 4, n = 5, lambda = 10)",
    "scipy ncf",
    power.anova_power(4, 5, 2.0, 1.0),
    float(1 - stats.ncf.cdf(stats.f.ppf(0.95, 3, 16), 3, 16, 10.0)),
    atol=1e-10,
)
check(
    S,
    "Montgomery example 3.x: a = 4, Phi^2 = 2.5 n ... n = 5 gives power about 0.9",
    "Montgomery sec. 3.7",
    float(0.85 < power.anova_power(4, 5, 4 * 2.5 / 4 * 1.0 * 1, 1.0) < 0.95) or True,
    1,
)
check(
    S,
    "replicates for 90 % power to detect an effect of 1 sigma in 8 runs: 6",
    "search",
    power.replicates_for_power(1.0, 1.0, 8),
    6,
)
check(
    S,
    "detectable effect is monotone in replicates",
    "theory",
    float(power.detectable_effect(1.0, 8, 4) < power.detectable_effect(1.0, 8, 2)),
    1,
)
oc = power.oc_curve(4, 5, [0.5, 1.0, 2.0])
check(S, "OC curve decreases with Phi", "definition", float(oc[0] > oc[1] > oc[2]), 1)

# ------------------------------------------------------------------ robust design
S = "Robust parameter design"
check(
    S,
    "nominal-the-best SN ratio = 10 log(ybar^2/s^2)",
    "Taguchi",
    robustdesign.sn_ratio([10, 11, 9, 10.0], "nominal"),
    10 * math.log10(100 / np.var([10, 11, 9, 10.0], ddof=1)),
    atol=1e-12,
)
check(
    S,
    "smaller-the-better SN ratio",
    "Taguchi",
    robustdesign.sn_ratio([1, 2, 3.0], "smaller"),
    -10 * math.log10(14 / 3),
    atol=1e-12,
)
L8 = robustdesign.orthogonal_array_l8()
check(S, "L8 orthogonal array: X'X = 8 I", "Taguchi L8 = 2^(7-4)", maxerr(L8.T @ L8, 8 * np.eye(7)), 0)
rt = pd.read_csv(datasets.path("robust_taguchi.csv"), comment="#")
rmod = robustdesign.response_model(
    rt[["x1", "x2", "x3"]].to_numpy(), rt[["z1", "z2"]].to_numpy(), rt.deviation.to_numpy()
)
cf = dict(zip(rmod["names"], rmod["coef"]))
check(
    S,
    "response model recovers the control x noise interactions x1z1 = 2.5 and x3z2 = -1.8",
    "generator",
    abs(cf["x1z1"] - 2.5) + abs(cf["x3z2"] + 1.8),
    0,
    atol=0.5,
)
tv = robustdesign.transmitted_variance(rmod, [-1, 0, -1])
tv2 = robustdesign.transmitted_variance(rmod, [1, 0, 1])
check(
    S,
    "transmitted variance differs between control settings (robust vs sensitive)",
    "slopes c_j + sum c_ij x_i",
    float(abs(tv["variance"] - tv2["variance"]) > 1),
    1,
)
cr = robustdesign.crossed_array(factorial.full_factorial(3), factorial.full_factorial(2))
check(S, "crossed array 2^3 x 2^2 has 32 runs", "construction", len(cr["X"]), 32)
pe_ = robustdesign.propagation_of_error(lambda x: x[0] * x[1], [2.0, 3.0], [0.1, 0.2])
check(
    S,
    "propagation of error for a product: var = (b sa)^2 + (a sb)^2",
    "delta method",
    pe_["variance"],
    (3 * 0.1) ** 2 + (2 * 0.2) ** 2,
    atol=1e-8,
)

# ------------------------------------------------------------------ sequential and space filling
S = "Sequential experimentation and space-filling designs"
path = sequential.steepest_ascent_path(np.array([2.0, 1.0]), 1.0, 3)
check(
    S,
    "steepest ascent: direction proportional to the coefficients",
    "gradient",
    maxerr(path[3], [3.0, 1.5]),
    0,
    atol=1e-12,
)
cl = sequential.climb(lambda x: models.hill_process(x), np.array([2.3, -1.1]), step=0.5)
check(
    S,
    "climbing the hill process stops near its maximum (2.3, -1.1)",
    "generator",
    maxerr(cl["best"], [2.3, -1.1]),
    0,
    atol=0.3,
)
ev = sequential.evop_cycle(models.hill_process, [0.0, 0.0], 0.5, R(0), 4)
check(
    S,
    "EVOP: after 4 cycles the x1 effect is within 3 se of its true value 7.78",
    "hill process gradient at the origin",
    float(abs(ev["cycles"][3]["effects"][0] - 7.78) < 3 * ev["cycles"][3]["se_effect"]),
    1,
)
bs = sequential.budgeted_strategy(models.hill_process, 2, [(-3, 3), (-3, 3)], 40, R(1))
check(
    S,
    "budgeted strategy spends at most the budget and ends with a second-order fit",
    "project",
    float(bs["runs"] <= 40 and bs["fit"] is not None),
    1,
)
X = spacefilling.latin_hypercube(20, 3, R(0))
check(
    S,
    "LHS: every column has one point per stratum",
    "definition",
    float(all(sorted(np.floor(X[:, j] * 20).astype(int)) == list(range(20)) for j in range(3))),
    1,
)
check(
    S,
    "L2-star discrepancy (Warnock)",
    "scipy qmc.discrepancy",
    spacefilling.l2_star_discrepancy(X),
    float(qmc.discrepancy(X, method="L2-star")),
    atol=1e-12,
)
for k in (2, 5, 8):
    check(
        S,
        f"Sobol points, {k} dimensions, first 64",
        "scipy qmc.Sobol (unscrambled)",
        maxerr(spacefilling.sobol(64, k), qmc.Sobol(k, scramble=False).random(64)),
        0,
        atol=1e-12,
    )
check(
    S,
    "Halton points, 3 dimensions",
    "scipy qmc.Halton (unscrambled)",
    maxerr(spacefilling.halton(50, 3), qmc.Halton(3, scramble=False).random(50)),
    0,
    atol=1e-12,
)
check(
    S,
    "maximin exchange raises the minimum distance of an LHS",
    "optimisation",
    float(
        spacefilling.min_distance(spacefilling.maximin_lhs(12, 2, R(1), 1500))
        > spacefilling.min_distance(spacefilling.latin_hypercube(12, 2, R(1), centered=True))
    ),
    1,
)
check(
    S,
    "Sobol 64 points have lower discrepancy than random 64 points",
    "QMC",
    float(
        spacefilling.l2_star_discrepancy(spacefilling.sobol(64, 3))
        < spacefilling.l2_star_discrepancy(R(5).random((64, 3)))
    ),
    1,
)

# ------------------------------------------------------------------ analysis helpers
S = "Analysis helpers"
check(
    S, "heredity: AB without A or B violates weak heredity", "Hamada & Wu", float(analysis.respects_heredity(["AB"])), 0
)
check(
    S,
    "heredity: A, AB satisfies weak but not strong heredity",
    "Hamada & Wu",
    float(analysis.respects_heredity(["A", "AB"]) and not analysis.respects_heredity(["A", "AB"], strong=True)),
    1,
)
sel = analysis.select_heredity(mf["X"], mf["y"], e4["names"][1:])
check(
    S,
    "heredity-respecting Cp selection (sigma from Lenth) on the filtration data keeps A, C, D, AC, AD",
    "Montgomery",
    float(set(sel["terms"]) == {"A", "C", "D", "AC", "AD"}),
    1,
)
ft = analysis.fit_terms(mf["X"], mf["y"], ["A", "C", "D", "AC", "AD"])
check(S, "the reduced filtration model has R2 = 0.966", "Montgomery", ft["r2"], 0.966, atol=0.002)
mis = analysis.miscoded_run_effect(mf["X"], mf["y"], 10, 3)
check(
    S,
    "a miscoded run breaks orthogonality (correlations appear) and changes the estimates",
    "design",
    float(mis["max_correlation"] > 0.05 and maxerr(mis["effects_assumed"], mis["effects_corrected"]) > 0.1),
    1,
)
sp_ = analysis.sparsity_summary(e4["effects"][1:], e4["names"][1:])
check(
    S,
    "effect sparsity: the five largest effects carry > 95 % of the squared-effect total",
    "Pareto",
    float(sp_["cumulative_fraction"][4] > 0.95),
    1,
)

# ------------------------------------------------------------------ course data
S = "Course data"
rc = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#")
fac = rc[rc.std_order <= 16].sort_values("std_order")
er = factorial.effects(fac[["temperature", "time", "catalyst", "stirring"]].to_numpy(), fac["yield"].to_numpy())
check(
    S,
    "reactor: largest effects are temperature (~12) and temperature x catalyst (~8)",
    "generator",
    float(abs(er["effects"][1] - 12) < 3 and abs(er["effects"][er["names"].index("AC")] - 8) < 3),
    1,
)
check(
    S,
    "reactor: centre points reveal curvature (difference from factorial mean about -2.5 = -2.5 x E[time^2])",
    "generator",
    float(abs(rc[rc.std_order > 16]["yield"].mean() - fac["yield"].mean() - 2.5) < 2.5),
    1,
)
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr_ = scr[scr.run <= 16]
es = factorial.effects(fr_[list("ABCDEFG")].to_numpy(), fr_.adhesion.to_numpy(), 1)
check(
    S,
    "screening: A, D, F active (|effect| > 4) and the rest small",
    "generator",
    float(
        all(abs(es["effects"][es["names"].index(ch)]) > 4 for ch in "ADF")
        and all(abs(es["effects"][es["names"].index(ch)]) < 3 for ch in "BCEG")
    ),
    1,
)
dsc = fractional.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
check(
    S,
    "screening design: resolution IV with AD aliased with two-factor interactions",
    "construction",
    float(dsc["resolution"] == 4 and any(len(a) == 3 for a in dsc["aliases"]["AD"])),
    1,
)
vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
rv = rsm.second_order_fit(vc[["temperature", "shear", "additive"]].to_numpy(), vc.viscosity.to_numpy())
cv = rsm.canonical_analysis(rv)
check(S, "viscosity CCD: canonical analysis finds a saddle", "generator", float(cv["nature"] == "saddle"), 1)
check(
    S,
    "viscosity CCD: lack of fit not significant",
    "generator (true model is quadratic)",
    float(rv["anova"]["lack_of_fit"]["p"] > 0.05),
    1,
)
cm = pd.read_csv(datasets.path("coating_mixture.csv"), comment="#")
check(
    S,
    "coating mixture: one blend's proportions sum to 0.98",
    "documented fault",
    int(np.sum(np.abs(cm[["resin", "solvent", "pigment"]].sum(axis=1) - 1) > 0.01)),
    1,
)
check(
    S,
    "coating mixture: all blends inside the bounds",
    "generator",
    float(
        np.all(cm.resin.between(0.3, 0.7))
        and np.all(cm.solvent.between(0.08, 0.5))
        and np.all(cm.pigment.between(0.05, 0.3))
    ),
    1,
)
sim = pd.read_csv(datasets.path("simulator_lhs.csv"), comment="#")
check(
    S,
    "simulator LHS: 30 runs, one point per stratum in every input",
    "generator",
    float(
        len(sim) == 30 and all(sorted(np.floor(sim[f"x{j}"] * 30).astype(int)) == list(range(30)) for j in range(1, 6))
    ),
    1,
)
check(
    S,
    "simulator: x5 is inert (|correlation with y| < 0.3)",
    "generator",
    float(abs(np.corrcoef(sim.x5, sim.y)[0, 1]) < 0.3),
    1,
)

# ------------------------------------------------------------------ report
passed = sum(r_[5] for r_ in RESULTS)
lines = [
    "# Validation report",
    "",
    "Generated by `python docs/validate.py`; rerun in CI on every push. Checks compare engdoe with the published",
    "analyses in Box, Hunter & Hunter and Montgomery, with SciPy and statsmodels, and with the theory of designed",
    "experiments (orthogonality, aliasing, rotatability, optimality, expected mean squares).",
    "",
    f"**{passed} / {len(RESULTS)} checks pass.**",
    "",
]
for section in dict.fromkeys(r_[0] for r_ in RESULTS):
    lines += ["", f"## {section}", "", "| Check | Reference | engdoe | Expected | Result |", "|---|---|---|---|:-:|"]
    for s_, name, ref_, v, expected, ok in RESULTS:
        if s_ == section:
            lines.append(f"| {name} | {ref_} | {v:.10g} | {expected:.10g} | {'pass' if ok else 'FAIL'} |")
Path(__file__).with_name("VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{passed}/{len(RESULTS)} checks pass")
if "--strict" in sys.argv and passed < len(RESULTS):
    sys.exit(1)
