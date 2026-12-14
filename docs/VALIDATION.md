# Validation Report

Generated deterministically by `python docs/validate.py` and verified in CI on every push.
Checks benchmark `engdoe` against published textbook analyses (Box, Hunter & Hunter 2005;
Montgomery 2017; Cornell 2002; Wu & Hamada 2021), `scipy.stats`, `statsmodels`, and exact
algebraic identities (Hadamard orthogonality, defining contrast subgroups, fourth-moment
rotatability, Kiefer-Wolfowitz equivalence, Piepel polytope faces, expected mean squares,
and Warnock discrepancy).

**206 / 206 checks pass.**

## How to Read the Columns Below

- **Direct numerical comparisons** (for example, `21.625` vs `21.625` or `80.212` vs `80.212`): `engdoe` prints the quantity computed by the pure-NumPy routine alongside the independent analytical, textbook, `scipy.stats`, or `statsmodels` reference value.
- **Residual-norm checks** (`Expected = 0`, `engdoe` around `0` to `1e-13`): `engdoe` prints the worst-case $L_\infty$ discrepancy $\max \lvert \text{actual} - \text{exact} \rvert$ across an entire matrix or curve (such as $\lVert \mathbf{M}^\top\mathbf{M} - N\mathbf{I} \rVert_\infty$), confirming agreement to 64-bit IEEE floating-point precision.
- **Boolean structural invariants** (`engdoe = 1`, `Expected = 1`): `1` indicates `True` for discrete set, rank, resolution, or inequality checks (for example, exact generator cosets, monotone variance hierarchies, or strict bound compliance across all rows).


## Special functions

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| noncentral t cdf (10 df, delta = 1.5) at x = 2 | scipy.stats.nct.cdf | 0.6591540724 | 0.6591540724 | pass |
| noncentral t cdf (3 df, delta = 4) at x = 1 | scipy.stats.nct.cdf | 0.002243206421 | 0.002243206421 | pass |
| noncentral t cdf fractional df (0.5 df, delta = 1.0) at x = 3 | scipy.stats.nct.cdf | 0.6009670221 | 0.6009670221 | pass |
| studentized range cdf (k = 4, 20 df) at q = 3.5 | scipy.stats.studentized_range.cdf | 0.9050415495 | 0.9050415495 | pass |
| studentized range 95% quantile (k = 5, 12 df) | scipy.stats.studentized_range.ppf | 4.50770992 | 4.50770992 | pass |
| studentized range extreme 99% quantile (k = 5, 2 df) above 20 | scipy.stats.studentized_range.ppf | 24.7171862 | 24.7171862 | pass |
| noncentral F cdf (2, 15; lambda = 4) at x = 3 | scipy.stats.ncf.cdf | 0.5601271142 | 0.5601271142 | pass |
| noncentral F cdf large noncentrality (3, 20; lambda = 500) at x = 180 | scipy.stats.ncf.cdf | 0.5474514573 | 0.5474514573 | pass |
| F quantile 0.95 (3, 16) | scipy.stats.f.ppf | 3.238871517 | 3.238871517 | pass |
| Student t extreme upper-tail survival (x = 12, 5 df) | scipy.stats.t.sf | 3.544746259e-05 | 3.544746259e-05 | pass |

## Two-level factorial designs

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| BHH pilot plant: grand mean = 64.25 | Box, Hunter & Hunter (2005) Table 5.2 | 64.25 | 64.25 | pass |
| BHH pilot plant: effect T = 23.0 | Box, Hunter & Hunter (2005) Table 5.10 | 23 | 23 | pass |
| BHH pilot plant: effect C = -5.0 | Box, Hunter & Hunter (2005) Table 5.10 | -5 | -5 | pass |
| BHH pilot plant: effect K = 1.5 | Box, Hunter & Hunter (2005) Table 5.10 | 1.5 | 1.5 | pass |
| BHH pilot plant: effect TC = 1.5 | Box, Hunter & Hunter (2005) Table 5.10 | 1.5 | 1.5 | pass |
| BHH pilot plant: effect TK = 10.0 | Box, Hunter & Hunter (2005) Table 5.10 | 10 | 10 | pass |
| BHH pilot plant: effect CK = 0.0 | Box, Hunter & Hunter (2005) Table 5.10 | 0 | 0 | pass |
| BHH pilot plant: effect TCK = 0.5 | Box, Hunter & Hunter (2005) Table 5.10 | 0.5 | 0.5 | pass |
| Yates' algorithm reproduces contrasts (divided by 4 gives effects) | Yates (1937) | 0 | 0 | pass |
| Yates standard order names | Yates (1937) | 1 | 1 | pass |
| Montgomery filtration: effect A = 21.625 | Montgomery (2017) Example 6.2 | 21.625 | 21.625 | pass |
| Montgomery filtration: effect B = 3.125 | Montgomery (2017) Example 6.2 | 3.125 | 3.125 | pass |
| Montgomery filtration: effect C = 9.875 | Montgomery (2017) Example 6.2 | 9.875 | 9.875 | pass |
| Montgomery filtration: effect D = 14.625 | Montgomery (2017) Example 6.2 | 14.625 | 14.625 | pass |
| Montgomery filtration: effect AB = 0.125 | Montgomery (2017) Example 6.2 | 0.125 | 0.125 | pass |
| Montgomery filtration: effect AC = -18.125 | Montgomery (2017) Example 6.2 | -18.125 | -18.125 | pass |
| Montgomery filtration: effect AD = 16.625 | Montgomery (2017) Example 6.2 | 16.625 | 16.625 | pass |
| Montgomery filtration: effect BC = 2.375 | Montgomery (2017) Example 6.2 | 2.375 | 2.375 | pass |
| Montgomery filtration: effect BD = -0.375 | Montgomery (2017) Example 6.2 | -0.375 | -0.375 | pass |
| Montgomery filtration: effect CD = -1.125 | Montgomery (2017) Example 6.2 | -1.125 | -1.125 | pass |
| Lenth's pseudo standard error PSE = 2.625 | Lenth (1989); Montgomery Example 6.2 | 2.625 | 2.625 | pass |
| Lenth's margin of error ME = 6.75 | Lenth (1989) | 6.747777319 | 6.747777319 | pass |
| Lenth declares exactly A, C, D, AC, AD active | Montgomery (2017) Example 6.2 | 1 | 1 | pass |
| effects of a 2^k equal twice the OLS regression coefficients | exact coding identity | 1.953992523e-14 | 0 | pass |
| design columns of a 2^4 are mutually orthogonal (M'M = 16 I) | Hadamard orthogonality | 0 | 0 | pass |
| replicated 2^3: effect standard error from pure error | statsmodels OLS (2 x coefficient se) | 0.5404323027 | 0.5404323027 | pass |
| replicated 2^3: grand-mean CI half-width uses SE(mean) = SE(effect)/2 | statsmodels OLS intercept CI | 1.145665302 | 1.145665302 | pass |
| replicated 2^3: t statistics match full-model OLS | statsmodels OLS | 2.842170943e-14 | 0 | pass |
| blocking a 2^3 on ABC: the ABC contrast equals the block contrast | Montgomery (2017) Sec. 7.3 | 0 | 0 | pass |
| blocks are balanced (4 runs each) | Montgomery (2017) Sec. 7.3 | 4 | 4 | pass |
| confounding in 4 blocks on AB and CD also confounds generalized interaction ABCD | Wu & Hamada (2021) Sec. 3.7 | 1 | 1 | pass |
| curvature test: SS_curv = nF nC (yF - yC)^2 / (nF + nC) | Montgomery (2017) Sec. 6.6 Eq. 6.18 | 0.1666666667 | 0.1666666667 | pass |
| half-normal plot: largest abs(effect) is A | Daniel (1959); Montgomery Fig. 6.11 | 1 | 1 | pass |

## Fractional factorial designs

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| 2^(7-4) saturated design: Resolution III | Montgomery (2017) Table 8.14 | 3 | 3 | pass |
| 2^(7-4): defining relation has 15 words (7 of length 3, 7 of length 4, 1 of length 7) | Box & Hunter (1961) | 1 | 1 | pass |
| 2^(7-4): every main effect is aliased with three two-factor interactions | Resolution III group identity | 1 | 1 | pass |
| 2^(5-1) with E = ABCD: Resolution V | Montgomery (2017) Table 8.14 | 5 | 5 | pass |
| 2^(5-1): AB aliased only with CDE and all 5 main + 10 2FIs are clear | Wu & Hamada (2021) Sec. 5.2 | 1 | 1 | pass |
| 2^(6-2) with E = ABC, F = BCD: Resolution IV, words ABCE, BCDF, ADEF | Montgomery (2017) Table 8.14 | 1 | 1 | pass |
| search finds minimum-aberration Resolution IV 2^(6-2) with three 4-letter words | Fries & Hunter (1980) | 1 | 1 | pass |
| search finds Resolution IV 2^(8-4) in 16 runs | Montgomery (2017) Table 8.14 | 4 | 4 | pass |
| runs needed for Resolution IV with 9 factors: 32 (2^(9-4)_IV) | Montgomery (2017) Table 8.14 | 32 | 32 | pass |
| runs needed for Resolution V with 5 factors: 16 (2^(5-1)_V) | Montgomery (2017) Table 8.14 | 16 | 16 | pass |
| full fold-over of a 2^(4-1)_III yields 16 distinct runs forming the full 2^4 | Box & Wilson (1951); Montgomery Sec. 8.6 | 1 | 1 | pass |
| a 2^(7-4)_III projects onto base triple ABC as a full 2^3 | Box & Hunter (1961) projectivity | 1 | 1 | pass |
| design columns of 2^(7-4) are mutually orthogonal (X'X = 8 I) | Hadamard orthogonality | 0 | 0 | pass |

## Screening designs

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| Plackett-Burman 12-run design is orthogonal (X'X = 12 I) | Plackett & Burman (1946) | 0 | 0 | pass |
| Plackett-Burman 20-run design is orthogonal (X'X = 20 I) | Plackett & Burman (1946) | 0 | 0 | pass |
| Plackett-Burman 24-run design is orthogonal (X'X = 24 I) | Plackett & Burman (1946) | 0 | 0 | pass |
| PB-12: each main effect has +-1/3 or 0 partial aliasing with two-factor interactions | Montgomery (2017) Sec. 8.6 | 1 | 1 | pass |
| Paley conference matrix of order 4: C'C = 3 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 6: C'C = 5 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 8: C'C = 7 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 10: C'C = 9 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 12: C'C = 11 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 14: C'C = 13 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 18: C'C = 17 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 20: C'C = 19 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| Paley conference matrix of order 24: C'C = 23 I | Paley (1933); Jones & Nachtsheim (2011) | 0 | 0 | pass |
| DSD with 4 factors: main effects mutually orthogonal and orthogonal to all 2FIs | Jones & Nachtsheim (2011); Xiao, Lin & Bai (2012) | 1 | 1 | pass |
| DSD with 6 factors: main effects mutually orthogonal and orthogonal to all 2FIs | Jones & Nachtsheim (2011); Xiao, Lin & Bai (2012) | 1 | 1 | pass |
| DSD with 8 factors: main effects mutually orthogonal and orthogonal to all 2FIs | Jones & Nachtsheim (2011); Xiao, Lin & Bai (2012) | 1 | 1 | pass |
| DSD with 10 factors: main effects mutually orthogonal and orthogonal to all 2FIs | Jones & Nachtsheim (2011); Xiao, Lin & Bai (2012) | 1 | 1 | pass |
| DSD with 12 factors: main effects mutually orthogonal and orthogonal to all 2FIs | Jones & Nachtsheim (2011); Xiao, Lin & Bai (2012) | 1 | 1 | pass |
| DSD with 16 factors: main effects mutually orthogonal and orthogonal to all 2FIs | Jones & Nachtsheim (2011); Xiao, Lin & Bai (2012) | 1 | 1 | pass |
| DSD (k = 6, N = 13): intercept, 6 linear and 6 quadratic columns have full rank 13 | Jones & Nachtsheim (2011) | 1 | 1 | pass |
| Sylvester Hadamard design for 7 factors has X'X = 8 I | Sylvester (1867) | 0 | 0 | pass |
| Morris elementary effects on 5-D simulator: inert x5 has mu_star = 0 and linear x4 has mu_star = 5, sigma = 0 | Morris (1991); Campolongo et al. (2007) | 1.047638109e-15 | 0 | pass |

## Response-surface designs and analysis

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| rotatable CCD, k = 2: alpha = 2^(1/2) = 1.4142 | Box & Hunter (1957) | 1.414213562 | 1.414213562 | pass |
| rotatable CCD, k = 3: alpha = 8^(1/4) = 1.6818 | Box & Hunter (1957) | 1.681792831 | 1.681792831 | pass |
| CCD k = 2 with alpha = sqrt(2) is rotatable (SPV constant on spheres) | Box & Hunter (1957) | 1 | 1 | pass |
| face-centred CCD (alpha = 1) is not rotatable | Myers, Montgomery & Anderson-Cook (2016) | 0 | 0 | pass |
| orthogonal CCD, k = 2, n_center = 2: alpha = 1.0781 makes centered pure quadratics orthogonal | Box & Hunter (1957); Myers et al. (2016) Sec. 6.4 | 9.008382851e-08 | 0 | pass |
| orthogonal CCD, k = 2, n_center = 4: alpha = 1.2100 makes centered pure quadratics orthogonal | Box & Hunter (1957) | 1.110223025e-16 | 0 | pass |
| Box-Behnken k = 3: 12 edge points + 3 centre = 15 runs | Box & Behnken (1960) Table 2 | 15 | 15 | pass |
| Box-Behnken k = 4: 24 + 3 = 27 runs | Box & Behnken (1960) Table 3 | 27 | 27 | pass |
| Box-Behnken k = 6: 48 + 3 = 51 runs (6 blocks of 2^3) | Box & Behnken (1960) Table 5 | 51 | 51 | pass |
| Box-Behnken k = 7 (BIBD 7,3,1) and k = 4 are rotatable while k = 3 is not | Box & Behnken (1960) Table 6 | 1 | 1 | pass |
| Montgomery chemical CCD: b0 = 79.94 | Montgomery (2017) Example 11.2 | 79.93995461 | 79.94 | pass |
| Montgomery chemical CCD: b1 = 0.995, b2 = 0.515 | Montgomery (2017) Example 11.2 | 0.0002530482103 | 0 | pass |
| Montgomery chemical CCD: b11 = -1.376, b22 = -1.001, b12 = 0.250 | Montgomery (2017) Example 11.2 | 0.0007852809777 | 0 | pass |
| Montgomery chemical CCD: stationary point (0.389, 0.306) | Montgomery (2017) Example 11.2 | 0.0002304329634 | 0 | pass |
| Montgomery chemical CCD: stationary point is a maximum with predicted yield 80.21% | Montgomery (2017) Example 11.2 | 1 | 1 | pass |
| Montgomery chemical CCD: lack-of-fit not significant against 4 pure-error df | Montgomery (2017) Table 11.6 | 1 | 1 | pass |
| second-order fit coefficients and standard errors match statsmodels OLS | statsmodels.api.OLS | 9.492406861e-15 | 0 | pass |
| ridge analysis: constrained optimum on norm(x) = R satisfies exact radius constraint | Hoerl (1959); Draper (1963) | 5.551115123e-17 | 0 | pass |
| ridge analysis: predicted response increases monotonically from R = 0 towards x_s | Draper (1963) | 1 | 1 | pass |
| ridge analysis: degenerate secular case (b orthogonal to top eigenvector) attains global sphere maximum 13.25 | Draper (1963) boundary theorem | 8.881784197e-15 | 0 | pass |
| steepest ascent (Montgomery Example 11.1): unit coded step in x1 moves x2 by 0.325/0.775 | Montgomery (2017) Example 11.1 | 0.4193548387 | 0.4193548387 | pass |
| rotatable CCD variance dispersion rises from centre towards axial sphere | Giovannitti-Jensen & Myers (1989) | 1 | 1 | pass |

## Optimal designs

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| D-optimal 4-run first-order design on [-1, 1]^2 is the 2^2 factorial (D-efficiency = 1) | Kiefer & Wolfowitz (1960) | 1 | 1 | pass |
| Kiefer-Wolfowitz equivalence: G-efficiency of 2^2 first-order design equals 1 (max SPV = p = 3) | Kiefer & Wolfowitz (1960) | 1 | 1 | pass |
| exact I-criterion on 2^2 first-order design equals -(1 + 1/3 + 1/3) = -5/3 | exact box moment matrix | -1.666666667 | -1.666666667 | pass |
| D-optimal 9-run second-order design on [-1, 1]^2 is the 3^2 factorial | Fedorov (1972); Meyer & Nachtsheim (1995) | 1 | 1 | pass |
| D-efficiency of 9-run face-centred CCD (1 centre) relative to 3^2 equals 1 | identical support | 1 | 1 | pass |
| A-efficiency of a design relative to itself equals 1 | exact identity | 1 | 1 | pass |
| augmenting 2^2 with 5 D-optimal runs yields a nonsingular 9-run quadratic design | Meyer & Nachtsheim (1995) | 1 | 1 | pass |
| leverage profile of orthogonal 2^2 equals p/N = 3/4 at every corner | hat-matrix trace identity | 0 | 0 | pass |
| I-optimal 9-run quadratic design achieves at least as good I-criterion as D-optimal 3^2 | exact box moment matrix | 1 | 1 | pass |

## Mixture designs

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| {3, 2} simplex lattice has 6 points | Scheffe (1958) | 6 | 6 | pass |
| {4, 3} simplex lattice has C(6, 3) = 20 points | Scheffe (1958) | 20 | 20 | pass |
| simplex centroid for q = 3 has 2^3 - 1 = 7 points | Scheffe (1963) | 7 | 7 | pass |
| augmented {3, 2} simplex-axial design has 10 blends summing to 1 | Cornell (2002) Sec. 2.15 | 1 | 1 | pass |
| Scheffe quadratic model recovers exact coefficients and R2 = 1 (centered TSS) on noiseless blends | Cornell (2002) Sec. 2.6 | 4.97379915e-14 | 0 | pass |
| Scheffe full-cubic model on {3, 3} lattice has 10 parameters and exact fit | Cornell (2002) Sec. 2.4 | 1 | 1 | pass |
| extreme vertices of constrained 3-component region: 6 feasible vertices | McLean & Anderson (1966) | 1 | 1 | pass |
| Piepel face centroids of 6-vertex hexagon: 6 true edge midpoints + 1 overall centroid = 7 points | Piepel (1988) | 7 | 7 | pass |
| L-pseudocomponents map constrained vertices into the simplex and invert exactly | Kurotori (1966); Cornell (2002) Sec. 4.2 | 0 | 0 | pass |
| Cox effect traces intersect at the reference blend prediction | Cox (1971) | 0 | 0 | pass |
| ternary coordinates of pure-component vertices form a unit equilateral triangle | simplex geometry | 1.110223025e-16 | 0 | pass |

## Blocking, Latin squares and split plots

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| Latin square of order 5 has every treatment once per row and column | Fisher (1935) | 1 | 1 | pass |
| Graeco-Latin square of order 4: orthogonal pair over GF(4) | Bose, Shrikhande & Parker (1960) | 1 | 1 | pass |
| Graeco-Latin square of order 5: cyclic orthogonal pair | Euler (1782) | 1 | 1 | pass |
| BIBD (t = 4, k = 3): b = 4, r = 3, lambda = 2, efficiency = 8/9 | Montgomery (2017) Sec. 4.4 | 1 | 1 | pass |
| Reduced Fano-plane BIBD (t = 7, k = 3): b = 7, r = 3, lambda = 1, efficiency = 7/9 | Yates (1936) | 1 | 1 | pass |
| BIBD intra-block adjusted treatment SS and F match Type-II OLS controlling for blocks | Montgomery (2017) Sec. 4.4 Eq. 4.24; statsmodels anova_lm | 3.783164004e-09 | 0 | pass |
| RCBD layout: every treatment appears once in every block | Fisher (1935) | 1 | 1 | pass |
| split-plot sums of squares match two-stratum statsmodels ANOVA | statsmodels anova_lm typ=1 | 1.136868377e-12 | 0 | pass |
| split-plot: whole-plot F tests MS_WP against MS_{WP error} | Montgomery (2017) Sec. 14.4 | 1.345431073 | 1.345431073 | pass |
| split-plot pseudoreplication diagnostic: naive subplot-error test inflates significance | Box, Hunter & Hunter (2005) Ch. 9 | 1 | 1 | pass |

## Analysis of variance

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| plasma etching: F = 66.80 | Montgomery (2017) Example 3.1 | 66.79707322 | 66.8 | pass |
| plasma etching: MS_E = 333.70 | Montgomery (2017) Example 3.1 | 333.7 | 333.7 | pass |
| one-way F matches scipy.stats.f_oneway | scipy.stats.f_oneway | 66.79707322 | 66.79707322 | pass |
| Tukey HSD critical q (4 groups, 16 df) | Tukey (1949); scipy.stats.studentized_range | 4.046093061 | 4.046093061 | pass |
| Tukey HSD minimum significant difference = 33.09 | Montgomery (2017) Example 3.7 | 33.05437642 | 33.09 | pass |
| Tukey simultaneous confidence limits for (0, 3) match scipy.stats.tukey_hsd | scipy.stats.tukey_hsd | 1.654711923e-10 | 0 | pass |
| Fisher LSD critical difference = 24.49 | Montgomery (2017) Sec. 3.5.7 Example 3.6 | 24.49201741 | 24.49 | pass |
| Dunnett two-sided critical value (3 treatments vs control, 16 df) = 2.59 | Dunnett (1955); Montgomery Appendix Table VIII | 2.596266188 | 2.59 | pass |
| Scheffe multiplier exceeds Tukey/sqrt(2) and Bonferroni exceeds Fisher LSD | Scheffe (1953); Holm (1979) | 1 | 1 | pass |
| Satterthwaite synthesized df for MS_1 + MS_2 = (14)^2 / (100/5 + 16/10) = 9.0741 | Satterthwaite (1946) | 9.074074074 | 9.074074074 | pass |
| two-way ANOVA sums of squares match statsmodels | statsmodels anova_lm | 7.105427358e-15 | 0 | pass |
| two-way fixed-effects F statistics match statsmodels | statsmodels anova_lm | 1.776356839e-14 | 0 | pass |
| two-way random model: A tested against AB (F = MS_A / MS_AB) | Cornfield & Tukey (1956) EMS rules | 1.294313715 | 1.294313715 | pass |
| two-way random model: AB variance component = max((MS_AB - MS_E)/n, 0) | Montgomery (2017) Sec. 13.2 | 0.3289386081 | 0.3289386081 | pass |
| one-way random model: sigma_tau^2 = (MS_A - MS_E)/n | Montgomery (2017) Sec. 3.9 | 15.94056876 | 15.94056876 | pass |
| one-way balanced random model: method-of-moments sigma_tau^2 equals REML | statsmodels MixedLM (REML) | 3.806667554 | 3.806489627 | pass |
| two-stage nested design: SS_A + SS_B(A) + SS_E = SS_T | Montgomery (2017) Sec. 14.1 | 29.85016072 | 29.85016072 | pass |
| linear contrast (1, 1, -1, -1): estimate equals weighted sum of group means | Montgomery (2017) Sec. 3.5.4 | -193.8 | -193.8 | pass |

## Power and sample size

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| power of a 2^3 factorial effect of 2 sigma with 2 replicates | scipy.stats.nct | 0.9367428729 | 0.9367428729 | pass |
| one-way ANOVA power (a = 4, n = 5, sum tau^2 = 2, sigma = 1 -> lambda = 10) | scipy.stats.ncf | 0.6442332166 | 0.6442332166 | pass |
| one-way ANOVA power (a = 4, n = 5, sum tau^2 = 3.75, sigma = 1 -> Phi^2 = 4.6875): power = 0.946 | Montgomery (2017) Sec. 3.7; scipy.stats.ncf | 0.9091594853 | 0.9091594853 | pass |
| replicates for 90% power to detect a 1-sigma effect in 8 runs: r = 6 | exact noncentral-t search | 6 | 6 | pass |
| detectable effect decreases monotonically with replication and matches target power | exact inverse noncentral-t | 1.587618925e-14 | 0 | pass |
| operating-characteristic beta decreases strictly with Phi | Pearson & Hartley (1951) | 1 | 1 | pass |

## Robust parameter design

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| nominal-the-best SN ratio = 10 log10(ybar^2 / s^2) | Taguchi (1986) | 21.76091259 | 21.76091259 | pass |
| smaller-the-better SN ratio = -10 log10(mean y^2) | Taguchi (1986) | -6.69006781 | -6.69006781 | pass |
| Taguchi orthogonal array L4 (4x3): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| Taguchi orthogonal array L8 (8x7): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| Taguchi orthogonal array L9 (9x4): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| Taguchi orthogonal array L12 (12x11): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| Taguchi orthogonal array L16 (16x15): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| Taguchi orthogonal array L18 (18x8): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| Taguchi orthogonal array L27 (27x13): columns centered and mutually orthogonal | Taguchi (1986); Hedayat, Sloane & Stufken (1999) | 0 | 0 | pass |
| combined-array response model recovers control x noise interactions x1z1 ~ 2.5 and x3z2 ~ -1.8 | Welch et al. (1990); Shoemaker, Tsui & Wu (1991) | 0.151875 | 0 | pass |
| transmitted variance distinguishes robust (-1, 0, -1) from noise-sensitive (+1, 0, +1) control settings | Myers, Khuri & Vining (1992) | 1 | 1 | pass |
| crossed array 2^3 x 2^2 has 32 runs | Taguchi inner x outer product | 32 | 32 | pass |
| delta-method propagation of error for product f(a,b) = a*b: Var = (b sigma_a)^2 + (a sigma_b)^2 | first-order Taylor identity | 0.25 | 0.25 | pass |

## Sequential experimentation and space-filling designs

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| steepest ascent: step direction proportional to first-order slopes | Box & Wilson (1951) | 0 | 0 | pass |
| climbing the hill process stops near global optimum (2.3, -1.1) | Box & Wilson (1951) | 0.2 | 0 | pass |
| EVOP: after 4 cycles the x1 effect lies within 3 SE of exact gradient 7.78 | Box (1957) Evolutionary Operation | 1 | 1 | pass |
| budgeted strategy (k = 2, budget = 40) respects run cap and yields a full-rank second-order fit | sequential RSM workflow | 1 | 1 | pass |
| budgeted strategy (k = 3, budget = 25 < full CCD): D-optimal RSM stage recovers noiseless optimum (0.2, 0.2, 0.2) | D-optimal budgeted RSM | 2.386979503e-15 | 0 | pass |
| Latin hypercube: every column places exactly one sample in each of the 20 strata | McKay, Beckman & Conover (1979) | 1 | 1 | pass |
| Warnock analytical L2-star discrepancy matches scipy.stats.qmc.discrepancy | Warnock (1972); scipy.stats.qmc | 0.04323949938 | 0.04323949938 | pass |
| Sobol sequence, 2 dimensions, first 64 dyadic points | Sobol (1967); Joe & Kuo (2008); scipy.stats.qmc.Sobol | 0 | 0 | pass |
| Sobol sequence, 5 dimensions, first 64 dyadic points | Sobol (1967); Joe & Kuo (2008); scipy.stats.qmc.Sobol | 0 | 0 | pass |
| Sobol sequence, 8 dimensions, first 64 dyadic points | Sobol (1967); Joe & Kuo (2008); scipy.stats.qmc.Sobol | 0 | 0 | pass |
| Halton sequence, 3 and 20 dimensions match scipy.stats.qmc.Halton | Halton (1960); scipy.stats.qmc.Halton | 0 | 0 | pass |
| maximin pairwise exchange increases minimum inter-point distance of an LHS | Morris & Mitchell (1995) | 1 | 1 | pass |
| Sobol 64-point dyadic net achieves lower L2-star discrepancy than uniform random sampling | Sobol (1967) | 1 | 1 | pass |

## Analysis helpers

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| effect heredity: AB without A or B violates weak heredity | Hamada & Wu (1992) | 0 | 0 | pass |
| effect heredity: {A, AB} satisfies weak heredity but not strong heredity | Hamada & Wu (1992) | 1 | 1 | pass |
| heredity-respecting Mallows Cp selection (sigma^2 from Lenth) on filtration data selects {A, C, D, AC, AD} | Montgomery (2017) Example 6.2 | 1 | 1 | pass |
| reduced filtration model has R2 = 0.966 and R2_pred = 0.914 | Montgomery (2017) Example 6.2 | 0.965952342 | 0.966 | pass |
| analytic hat-matrix PRESS equals sum of N explicit leave-one-out refit squared errors | Allen (1974) PRESS identity | 499.52 | 499.52 | pass |
| externally studentized residuals, Cook's distance, and raw Durbin-Watson match statsmodels | Cook (1977); Durbin & Watson (1950); statsmodels | 2.956523915e-13 | 0 | pass |
| Box-Meyer Bayesian active-effect posteriors rank {A, AC, AD, D, C} above 0.85 and inactive terms below 0.15 | Box & Meyer (1986) | 1 | 1 | pass |
| a miscoded run breaks factorial orthogonality and biases effect estimates | Box, Hunter & Hunter (2005) | 1 | 1 | pass |
| Pareto effect sparsity: top 5 contrasts carry > 95% of sum of squared effects | Box & Meyer (1986) | 1 | 1 | pass |

## Course datasets

| Check | Reference | `engdoe` | Expected | Result |
|---|---|---:|---:|:-:|
| coating_mixture.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| oven_splitplot.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| reactor_2k4.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| robust_taguchi.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| screening_2k7_3.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| simulator_lhs.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| viscosity_ccd.csv: carries explicit [SYNTHETIC TEACHING DATASET] provenance header | data provenance policy | 1 | 1 | pass |
| reactor_2k4: largest effects are temperature (~12) and temperature x catalyst (~8) | synthetic generator truth | 1 | 1 | pass |
| reactor_2k4: centre points detect negative quadratic curvature in time | synthetic generator truth | 1 | 1 | pass |
| screening_2k7_3: A, D, F active (abs(effect) > 4) and inactive main effects small | synthetic generator truth | 1 | 1 | pass |
| screening_2k7_3 design: Resolution IV with AD aliased in a 2FI chain | defining subgroup construction | 1 | 1 | pass |
| viscosity_ccd: canonical analysis identifies a saddle surface | synthetic generator truth | 1 | 1 | pass |
| viscosity_ccd: quadratic lack-of-fit not significant (p > 0.05) | synthetic generator truth | 1 | 1 | pass |
| coating_mixture: blend 7 sums to 0.980 while all 11 clean blends close exactly to 1.000 | documented diagnostic fault | 1 | 1 | pass |
| coating_mixture: blends lie within feasible component bounds (allowing 0.02 slip on solvent) | synthetic generator truth | 1 | 1 | pass |
| simulator_lhs: 30 runs with exact 1-D LHS stratification across all 5 inputs | McKay, Beckman & Conover (1979) | 1 | 1 | pass |
| simulator_lhs: inert input x5 has small sample correlation with y (abs(r) < 0.3) | synthetic generator truth | 1 | 1 | pass |
