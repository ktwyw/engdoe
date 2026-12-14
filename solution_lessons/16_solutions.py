# %% [markdown]
# # 16 · Worked Solutions — Robust Parameter Design
#
# Companion self-study worked solutions to the exercises in [Chapter 16](../notebooks/16_robust_parameter_design.ipynb). Each solution walks step by step from the engineering objective and dual-response derivation through self-verifying NumPy/`engdoe.robustdesign` code, detailed interpretation of every printed row, and a visual guide to the two-panel verification figure.

# %% [markdown]
# ## Exercise 1 — [Verify] Constrained robust setting over discrete and continuous domains ( $\mu_y \ge 52.0\text{ }\mu\text{m}$ )
#
# ### Problem Goal and Engineering Strategy
#
# Suppose mating-spool assembly tolerances are revised upward so that the expected CNC bore offset must satisfy an inequality floor $\hat{\mu}_y(\mathbf{x}) \ge 52.0\text{ }\mu\text{m}$ while minimizing field-transmitted variance across shop-floor humidity ( $z_1$ ) and alloy-lot hardness ( $z_2$ ). In classical Taguchi workflow, engineers frequently pick "the best tested level" ( $\pm 1$ ) of each control factor from a main-effects plot, confining their recommendation to the 8 discrete corners of $[-1, 1]^3$. Our strategy is to fit the combined-array response surface $y(\mathbf{x}, \mathbf{z})$ on `robust_taguchi.csv` and compare the best discrete $\pm 1$ corner satisfying $\hat{\mu}_y \ge 52.0\text{ }\mu\text{m}$ against continuous box-constrained dual-response optimization over $[-1, 1]^3$.
#
# ### Step-by-Step Mathematical Derivation
#
# Under the fitted combined-array model $\hat{y}(\mathbf{x}, \mathbf{z}) = \hat{\beta}_0 + \hat{\mathbf{b}}^{\top}\mathbf{x} + \mathbf{x}^{\top}\hat{\mathbf{B}}\mathbf{x} + \hat{\boldsymbol{\gamma}}^{\top}\mathbf{z} + \mathbf{x}^{\top}\hat{\boldsymbol{\Delta}}\mathbf{z}$ with independent unit-variance field noises ( $\sigma_{z_1} = \sigma_{z_2} = 1$ ) and residual repeatability variance $\hat{\sigma}_\varepsilon^2 = s^2 = 0.7775\text{ }\mu\text{m}^2$, the constrained dual-response problem is
#
# $$
# \min_{\mathbf{x} \in \mathcal{D}} \widehat{\operatorname{Var}}(y \mid \mathbf{x}) = s^2 + \sum_{j=1}^2 \left( \hat{\gamma}_j + \sum_{i=1}^3 \hat{\delta}_{ij} x_i \right)^2 \qquad \text{subject to} \qquad \hat{\mu}_y(\mathbf{x}) \ge 52.0\text{ }\mu\text{m},
# $$
#
# evaluated first over the discrete corner set $\mathcal{D}_{\text{disc}} = \{-1, +1\}^3$ and then over the continuous lathe-controller cube $\mathcal{D}_{\text{cont}} = [-1, +1]^3$.
#
# Look at why restricting $\mathcal{D}$ to $\{-1, +1\}^3$ pays such a heavy variance penalty:
#
# 1. Because $\hat{\beta}_0 = 50.242\text{ }\mu\text{m}$, $\hat{b}_1 = +3.108\text{ }\mu\text{m}$, and $\hat{b}_2 = +1.190\text{ }\mu\text{m}$, setting $x_1 = -1$ caps $\hat{\mu}_y$ near $50.24 - 3.11 + 1.19 \approx 48.3\text{ }\mu\text{m} < 52.0\text{ }\mu\text{m}$. Every discrete corner with $x_1 = -1$ is infeasible, forcing a discrete corner pick to jump all the way to $x_1 = +1$, where the humidity slope explodes to $\hat{\gamma} _1 + \hat{\delta} _{11}(+1) = 2.117 + 2.385 = +4.502\text{ }\mu\text{m}$ per unit $z_1$ ( $\approx 20.3\text{ }\mu\text{m}^2$ of humidity variance alone).
# 2. Over the continuous box $[-1, +1]^3$, pushing the pure adjustment factor $x_2$ to its upper bound $+1.0$ contributes $+1.19\text{ }\mu\text{m}$ toward the $52.0\text{ }\mu\text{m}$ target and setting dispersion factor $x_3 \approx -0.70$ zeroes out the alloy-lot slope $\hat{\gamma} _2 + \hat{\delta} _{32} x_3 \approx 0$. Then $x_1$ needs to rise only slightly above zero ( $x_1 \approx +0.22$ ) to reach $\hat{\mu}_y = 52.00\text{ }\mu\text{m}$, cutting the humidity slope from $+4.50\text{ }\mu\text{m}$ down to $2.117 + 2.385(0.22) = +2.64\text{ }\mu\text{m}$ and slashing transmitted variance by nearly two-thirds.

# %%
from engdoe import datasets, factorial as fa, robustdesign as rd

rt = pd.read_csv(datasets.path("robust_taguchi.csv"), comment="#")
Xc = rt[["x1", "x2", "x3"]].to_numpy(float)
Xn = rt[["z1", "z2"]].to_numpy(float)
y = rt["deviation"].to_numpy(float)
rm = rd.response_model(Xc, Xn, y)

# (a) Exhaustive evaluation across all 8 discrete 2^3 factorial corners
corner_rows = []
for xc in fa.full_factorial(3).astype(float):
    tv = rd.transmitted_variance(rm, xc, sigma_noise=1.0)
    corner_rows.append((*xc, tv["mean"], tv["variance"], np.sqrt(tv["variance"])))
df_corners = pd.DataFrame(corner_rows, columns=["x1", "x2", "x3", "mean (um)", "variance (um^2)", "SD (um)"])
feas_corners = df_corners[df_corners["mean (um)"] >= 52.0].sort_values("variance (um^2)")
best_corner = feas_corners.iloc[0]

# (b) Fine continuous [-1, 1]^3 grid search over (x1, x2, x3)
grid = np.linspace(-1.0, 1.0, 101)
best_cont = {"variance": np.inf}
for x1 in grid:
    for x2 in (-1.0, 0.0, 0.5, 1.0):
        for x3 in grid:
            tv = rd.transmitted_variance(rm, [x1, x2, x3], sigma_noise=1.0)
            if tv["mean"] >= 52.0 and tv["variance"] < best_cont["variance"]:
                best_cont = {"x": np.array([x1, x2, x3]), **tv}

pct_reduction = 100.0 * (1.0 - best_cont["variance"] / float(best_corner["variance (um^2)"]))
assert best_corner["variance (um^2)"] > 20.0, "All feasible discrete corners must suffer > 20 um^2 transmitted variance"
assert best_cont["variance"] < 9.0 and pct_reduction > 60.0, "Continuous setting must cut transmitted variance by > 60% below 9.0 um^2"

print("Feasible discrete 2^3 corners (mean >= 52.0 um), sorted by transmitted variance:")
print(feas_corners.round(3).to_string(index=False))
print(
    f"\nBest continuous setting in [-1, 1]^3: x* = {best_cont['x'].round(3).tolist()} -> "
    f"mean = {best_cont['mean']:.2f} um, transmitted variance = {best_cont['variance']:.3f} um^2 "
    f"(SD = {np.sqrt(best_cont['variance']):.2f} um, {pct_reduction:.1f}% variance reduction)"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Inspecting the 4-row feasible corner table and continuous solution line shows the exact cost of pick-a-corner optimization:
#
# - Discrete corners: All four feasible corners require $x_1 = +1.0$. Among them, `(+1.0, -1.0, -1.0)` achieves the lowest variance at `21.822 um^2` (`21.82 um^2`, `SD = 4.671 um`) with $\hat{\mu}_y = 52.758\text{ }\mu\text{m}$, slightly ahead of `(+1.0, +1.0, -1.0)` at `22.282 um^2` (`SD = 4.720 um`), while the two high-coolant corners ( $x_3 = +1.0$ ) jump to $29.181$ and $30.464\text{ }\mu\text{m}^2$.
# - Continuous dual-response optimum: Allowing intermediate spindle speed and coolant flow pins the inequality constraint cleanly at $\hat{\mu}_y = 52.00\text{ }\mu\text{m}$ via $\mathbf{x}^{\ast} = (+0.220, +1.000, -0.700)$, lowering transmitted variance by *`62.4%`* from *`21.82 um^2` down to `8.214 um^2` (`8.21 um^2`, `SD = 2.87 um`)* at zero hardware cost.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Rank discordance between Taguchi's signal-to-noise ratio and true transmitted variance
#
# ### Problem Goal and Engineering Strategy
#
# Taguchi's nominal-the-best ratio $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y} _i^2 / s_i^2)$ treats the ratio $\lvert\bar{y} _i\rvert / s_i$ as an intrinsic quality measure. On dimensional gauges where an engineer is free to report either deviation from a reference mandrel ( $y \approx 50\text{ }\mu\text{m}$ ) or shifted gauge coordinates ( $y + C$ ), any physically valid dispersion metric must be strictly invariant to an additive origin translation $y \leftarrow y + C$. We rank all 8 inner-array runs under $\mathrm{SN}_{\text{nom}}$ versus `rd.transmitted_variance` to catch every mean-driven rank reversal, and then apply $C = +50\text{ }\mu\text{m}$ (plus a sweep $C \in [0, 60]\text{ }\mu\text{m}$ ) to prove shift invariance of Eq. (16.6) and shift distortion of $\mathrm{SN}_{\text{nom}}$.
#
# ### Step-by-Step Mathematical Derivation
#
# Let every observation in the 32-run dataset be shifted by a constant offset $C$: $y_u^{(C)} = y_u + C$.
#
# 1. Exact shift invariance of `rd.transmitted_variance`: In the OLS regression matrix $\mathbf{M} = [\mathbf{1}, \mathbf{X} _c, \mathbf{X} _{cc}, \mathbf{X} _n, \mathbf{X} _{cn}]$, adding $C \mathbf{1}$ to $\mathbf{y}$ shifts the fitted parameter vector by $(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{M}^{\top}(C\mathbf{1}) = (C, 0, \dots, 0)^{\top}$ because $(C, 0, \dots, 0)^{\top}$ reconstructs $C\mathbf{1}$ with zero residual. Consequently, only the intercept shifts ( $\hat{\beta} _0^{(C)} = \hat{\beta} _0 + C$ ), while residuals $\mathbf{e}^{(C)} = \mathbf{e}$, $s^2$, $\hat{\boldsymbol{\gamma}}$, and $\hat{\boldsymbol{\Delta}}$ remain *identical to machine precision*, leaving $\widehat{\operatorname{Var}}(y^{(C)} \mid \mathbf{x}) \equiv \widehat{\operatorname{Var}}(y \mid \mathbf{x})$.
# 2. Origin-shift sensitivity of $\mathrm{SN}_{\text{nom}}$: Within outer row $i$, the row sample variance $s_i^2$ is shift-invariant, whereas $\bar{y} _i^{(C)} = \bar{y} _i + C$. Therefore,
#
# $$
# \mathrm{SN}_{\text{nom}}(y_i + C) - \mathrm{SN}_{\text{nom}}(y_i) = 10\log_{10}\left(\frac{(\bar{y}_i + C)^2}{s_i^2}\right) - 10\log_{10}\left(\frac{\bar{y}_i^2}{s_i^2}\right) = 20\log_{10}\left\lvert 1 + \frac{C}{\bar{y}_i} \right\rvert.
# $$
#
# Because $1 + C / \bar{y}_i$ depends on each run's baseline mean $\bar{y}_i$, shifting the gauge zero stretches low-mean runs by more decibels than high-mean runs and scrambles run rankings whenever $\bar{y}_i$ varies across control settings.

# %%
Y_mat = rt.pivot(index="inner_run", columns="outer_run", values="deviation").to_numpy(float)
inner_X = rt.groupby("inner_run")[["x1", "x2", "x3"]].first().to_numpy(float)

sn_orig = np.array([rd.sn_ratio(row, "nominal") for row in Y_mat])
sn_corr = np.array([rd.sn_ratio(row, "nominal_corrected") for row in Y_mat])
tv_orig = np.array([rd.transmitted_variance(rm, row)["variance"] for row in inner_X])

rank_sn = (-sn_orig).argsort().argsort() + 1
rank_tv = tv_orig.argsort().argsort() + 1

# Gauge origin-shift test: y_shifted = y + 50.0 um
rm_shift = rd.response_model(Xc, Xn, y + 50.0)
tv_shift = np.array([rd.transmitted_variance(rm_shift, row)["variance"] for row in inner_X])
sn_shift = np.array([rd.sn_ratio(row + 50.0, "nominal") for row in Y_mat])

assert not np.array_equal(rank_sn, rank_tv), "SN_nom and transmitted variance rankings must disagree"
assert np.allclose(tv_orig, tv_shift, atol=1e-12), "Transmitted variance must be strictly invariant to gauge zero-shift"
assert float(np.max(np.abs(sn_shift - sn_orig))) > 4.0, "SN_nom must shift by > 4 dB under +50 um origin translation"

table(
    [
        (i + 1, Y_mat[i].mean(), Y_mat[i].std(ddof=1), sn_orig[i], sn_corr[i], tv_orig[i], int(rank_sn[i]), int(rank_tv[i]))
        for i in range(8)
    ],
    ["inner", "y_bar (um)", "s_outer (um)", "SN_nom (dB)", "SN_corr (dB)", "Var_trans (um^2)", "rank(SN)", "rank(Var)"],
    "%.2f",
)
print(
    f"Under +50 um origin shift: max |Delta Var_trans| = {np.max(np.abs(tv_shift - tv_orig)):.2e} um^2; "
    f"Delta SN_nom range = [{np.min(sn_shift - sn_orig):.2f}, {np.max(sn_shift - sn_orig):.2f}] dB"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Compare the last two columns (`rank(SN)` vs. `rank(Var)`) across the 8 inner runs — three separate pairs of runs invert rank (`(1, 3)`, `(5, 7)`, and `(2, 4)`), plus `(6, 8)`:
#
# 1. **Runs 1 vs. 3 (top two quiet settings):** Model-based transmitted variance ranks *Inner Run 3* (`Var_trans = 0.83 um^2`, rank `1`) slightly ahead of *Inner Run 1* (`Var_trans = 0.91 um^2`, rank `2`), whereas noisy 3-df sample `s_outer` (`0.63` vs. `0.55 um`) puts Run 1 at `SN_nom = 38.36 dB` (rank `1`) and Run 3 at `37.74 dB` (rank `2`).
# 2. Runs 5 vs. 7 and Runs 2 vs. 4 (pure adjustment-factor confounding): Between *Inner Run 5* ( $x_2 = -1, \bar{y} = 46.06\text{ }\mu\text{m}$ ) and *Inner Run 7* ( $x_2 = +1, \bar{y} = 48.83\text{ }\mu\text{m}$ ), Run 7 has worse sample spread (`4.15 > 3.92 um`) *and* worse model-transmitted variance (`13.16 > 12.42 um^2`, `rank(Var) = 4` vs. `3`), yet `SN_nom` ranks Run 7 *ahead* (`21.42` vs. `21.41 dB`, `rank(SN) = 3` vs. `4`) solely because $+2.77\text{ }\mu\text{m}$ higher mean boosts $20\log_{10}\bar{y}$. Exactly the same inversion strikes *Inner Runs 2 and 4*: Run 4 (`54.28 um`) has higher transmitted variance than Run 2 (`22.28` vs. `21.82 um^2`, `rank(Var) = 6` vs. `5`), yet `SN_nom` ranks Run 4 better (`21.22` vs. `20.74 dB`, `rank(SN) = 5` vs. `6`).
# 3. Gauge zero-shift audit: Translating $y$ by $+50\text{ }\mu\text{m}$ leaves `Var_trans` unchanged to `< 10^-13 um^2` while shifting `SN_nom` by $+5.67\text{ to }+6.45\text{ dB}$ (and up to $+6.46\text{ to }+7.32\text{ dB}$ at $C = +60\text{ }\mu\text{m}$ ).

# %% [markdown]
# ## Exercise 3 — [Extend] Analytic delta-method error propagation (`propagation_of_error`) vs. Monte Carlo
#
# ### Problem Goal and Engineering Strategy
#
# When variability originates from internal manufacturing tolerances $\sigma_{x_j}$ on the design dimensions themselves rather than external environmental chambers, robustness is achieved by sliding along an *iso-performance contour* $Q(\mathbf{x}) = Q_{\text{target}}$ to a region where the physical transfer function has a smaller gradient norm $\lVert \nabla Q(\mathbf{x}) \rVert$. For the orifice flowmeter law $Q(x_1, x_2, x_3) = x_1 x_2^2 (1 + x_3)^{-1/2}$ ( $\text{L}\cdot\text{min}^{-1}$ ) with independent tolerances $\sigma_{x_1} = \sigma_{x_2} = \sigma_{x_3} = 0.04$, we derive $\nabla Q$ analytically, construct an equal-flow robust design $\mathbf{x}_B$ matching $Q(\mathbf{x}_A)$ at $\mathbf{x}_A = (1.0, 2.0, 0.5)$, verify `rd.propagation_of_error`, and test the first-order Taylor variance approximation against $50{,}000$ draw Monte Carlo simulations.
#
# ### Step-by-Step Mathematical Derivation
#
# Differentiating $Q(x_1, x_2, x_3) = x_1 x_2^2 (1 + x_3)^{-1/2}$ partially with respect to each coordinate gives the exact gradient vector:
#
# $$
# \nabla Q(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial Q}{\partial x_1} \\[8pt] \dfrac{\partial Q}{\partial x_2} \\[8pt] \dfrac{\partial Q}{\partial x_3} \end{bmatrix} = \begin{bmatrix} \dfrac{x_2^2}{\sqrt{1 + x_3}} \\[8pt] \dfrac{2 x_1 x_2}{\sqrt{1 + x_3}} \\[8pt] -\dfrac{x_1 x_2^2}{2 (1 + x_3)^{3/2}} \end{bmatrix} = Q(\mathbf{x}) \begin{bmatrix} \dfrac{1}{x_1} \\[6pt] \dfrac{2}{x_2} \\[6pt] -\dfrac{1}{2(1 + x_3)} \end{bmatrix}.
# $$
#
# Notice the factored logarithmic-sensitivity form on the right. Under independent zero-mean perturbations $\tilde{x} _j = x_j + \eta_j$ with $\operatorname{Var}(\eta_j) = \sigma_x^2 = 0.04^2$, the first-order delta-method variance along *any* candidate design on the iso-flow manifold $Q(\mathbf{x}) = Q_A$ is
#
# $$
# \operatorname{Var}_{\delta}(Q) = \sum_{j=1}^3 \left(\frac{\partial Q}{\partial x_j}\right)^2 \sigma_x^2 = Q_A^2 \sigma_x^2 \left[ \frac{1}{x_1^2} + \frac{4}{x_2^2} + \frac{1}{4(1 + x_3)^2} \right].
# $$
#
# Because $Q_A^2 \sigma_x^2$ is fixed by the target flow specification $Q_A = \frac{1.0 \times 2.0^2}{\sqrt{1 + 0.5}} = \frac{4}{\sqrt{1.5}} \approx 3.26599\text{ L}\cdot\text{min}^{-1}$, we can slash the bracketed sum simply by enlarging $x_1$ and $x_2$ while increasing back-pressure parameter $x_3$ to keep $Q(\mathbf{x} _B) = Q_A$:
#
# - At Design A $\mathbf{x}_A = (1.0000, 2.0000, 0.5000)$: the bracket equals $1.0^{-2} + 4(2.0^{-2}) + \frac{1}{4}(1.5^{-2}) = 1 + 1 + \frac{1}{9} = 2.1111$, giving $\operatorname{SD} _{\delta}(Q_A) = 3.26599 \times 0.04 \times \sqrt{2.1111} = 0.1898\text{ L}\cdot\text{min}^{-1}$.
# - At Design B choosing $x_{1B} = 1.5000$ and $x_{2B} = 2.5000$: solving $Q(\mathbf{x} _B) = Q_A$ requires $1 + x_{3B} = (x_{1B} x_{2B}^2 / Q_A)^2 = (9.375)^2 \times 1.5 / 16 = 8.23975 \implies x_{3B} = 7.23975$ (`7.240`). The bracket drops nearly in half to $1.5^{-2} + 4(2.5^{-2}) + \frac{1}{4}(8.23975^{-2}) = 0.4444 + 0.6400 + 0.0037 = 1.0881$, cutting $\operatorname{SD} _{\delta}(Q_B)$ down to $0.1363\text{ L}\cdot\text{min}^{-1}$ ( $48.5\%$ variance reduction).

# %%
def flow_fn(x):
    return x[0] * (x[1] ** 2) / np.sqrt(1.0 + x[2])


def flow_grad_analytic(x):
    s = np.sqrt(1.0 + x[2])
    return np.array([x[1] ** 2 / s, 2.0 * x[0] * x[1] / s, -0.5 * x[0] * (x[1] ** 2) / (s**3)])


x_A = np.array([1.0, 2.0, 0.5])
Q_target = flow_fn(x_A)
# Construct equal-flow robust design x_B with larger x1, x2 and compensating x3 = 7.23975
x1_B, x2_B = 1.5, 2.5
x3_B = ((x1_B * (x2_B**2)) / Q_target) ** 2 - 1.0
x_B = np.array([x1_B, x2_B, x3_B])
sig_x = np.full(3, 0.04)

pe_A = rd.propagation_of_error(flow_fn, x_A, sig_x)
pe_B = rd.propagation_of_error(flow_fn, x_B, sig_x)

assert np.isclose(pe_A["mean"], pe_B["mean"], atol=1e-12), "Nominal flow Q(x_A) and Q(x_B) must match exactly"
assert np.allclose(pe_A["gradient"], flow_grad_analytic(x_A), atol=1e-9), "Central-difference gradient must match analytic"
assert np.allclose(pe_B["gradient"], flow_grad_analytic(x_B), atol=1e-9), "Central-difference gradient at x_B must match"
assert pe_B["variance"] < 0.55 * pe_A["variance"], "Design x_B must cut transmitted flow variance by > 45%"

rng_mc = R(2026)
draws_A = np.array([flow_fn(x_A + rng_mc.normal(0.0, sig_x)) for _ in range(50_000)])
draws_B = np.array([flow_fn(x_B + rng_mc.normal(0.0, sig_x)) for _ in range(50_000)])

assert np.isclose(draws_A.var(ddof=1), pe_A["variance"], rtol=0.03), "Delta-method variance at x_A must match MC within 3%"
assert np.isclose(draws_B.var(ddof=1), pe_B["variance"], rtol=0.03), "Delta-method variance at x_B must match MC within 3%"

table(
    [
        ("Design A (steep)", *x_A, pe_A["mean"], np.sqrt(pe_A["variance"]), draws_A.std(ddof=1)),
        ("Design B (robust)", *x_B, pe_B["mean"], np.sqrt(pe_B["variance"]), draws_B.std(ddof=1)),
    ],
    ["design", "x1", "x2", "x3", "nominal Q (L/min)", "delta SD (L/min)", "MC SD (L/min)"],
    "%.4f",
)

# 2-panel publication figure: (a) Gauge zero-shift effect on SN_nom vs transmitted SD; (b) Nonlinear error propagation MC histograms
fig, axes = figure(1, 2, width=8.4, height=3.7)

shifts = np.linspace(0.0, 60.0, 40)
for r_idx, col, lbl in (
    (0, COLORS["cobalt"], "Inner 1 $(-1,-1,-1)$"),
    (1, COLORS["crimson"], "Inner 2 $(+1,-1,-1)$"),
    (3, COLORS["coral"], "Inner 4 $(+1,+1,-1)$"),
):
    sn_curve = [rd.sn_ratio(Y_mat[r_idx] + c_sh, "nominal") - sn_orig[r_idx] for c_sh in shifts]
    axes[0].plot(shifts, sn_curve, "-", color=col, lw=1.7, label=f"$\\Delta\\mathrm{{SN}}$: {lbl}")

axes[0].axhline(0.0, color=COLORS["ink"], ls="--", lw=1.4, label="$\\Delta\\hat{\\sigma}_y$ (all runs = 0)")
axes[0].set_xlabel("Gauge reference translation $C$ ($\\mu$m)")
axes[0].set_ylabel("Metric change from $C = 0$ (dB or $\\mu$m)")
axes[0].legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[0], "(a)", "Origin-shift sensitivity of SN ratio")

bins = np.linspace(2.65, 3.90, 48)
axes[1].hist(draws_A, bins=bins, density=True, color=COLORS["coral"], alpha=0.55, label=f"Design A ($\\sigma_Q = {draws_A.std():.3f}$)")
axes[1].hist(draws_B, bins=bins, density=True, color=COLORS["cobalt"], alpha=0.60, label=f"Design B ($\\sigma_Q = {draws_B.std():.3f}$)")
axes[1].axvline(Q_target, color=COLORS["ink"], ls="--", lw=1.2, label=f"Target $Q = {Q_target:.2f}$ L/min")
axes[1].set_xlabel("Delivered flow rate $Q$ (L$\\cdot$min$^{-1}$)")
axes[1].set_ylabel("Probability density (min$\\cdot$L$^{-1}$)")
axes[1].legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[1], "(b)", "Nonlinear tolerance propagation")

show_figure(fig, "sol16_sn_shift_and_error_propagation")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Reading the comparison table confirms both the hand calculus and the physical payoff of nonlinear parameter design:
#
# - Exact nominal flow match: Both $\mathbf{x}_A = (1.0000, 2.0000, 0.5000)$ and $\mathbf{x}_B = (1.5000, 2.5000, 7.2398)$ deliver $Q = 3.2660\text{ L}\cdot\text{min}^{-1}$.
# - Delta-method accuracy and $48.5\%$ variance reduction: At $\sigma_x = 0.04$ ( $1.6\text{--}4\%$ relative tolerance), first-order Taylor propagation matches the $50{,}000$ trial Monte Carlo standard deviation to three decimal places (`0.1898` vs. `0.1899 L/min` at Design A; `0.1363` vs. `0.1363 L/min` at Design B). Moving to the gentler-slope geometry $\mathbf{x}_B$ narrows flow-rate spread from $0.190$ down to $0.136\text{ L}\cdot\text{min}^{-1}$ without tightening machining tolerances on a single orifice component.
#
# ### Two-Panel Verification Figure Guide
#
# - Panel (a) (Tier 1 algebraic origin-shift diagnostic): Plots the decibel drift $\Delta \mathrm{SN} _{\text{nom}}(C) = \mathrm{SN} _{\text{nom}}(y + C) - \mathrm{SN} _{\text{nom}}(y)$ across gauge zero translations $C \in [0, 60]\text{ }\mu\text{m}$. At $C = 60\text{ }\mu\text{m}$, $\mathrm{SN}_{\text{nom}}$ climbs by $+6.5\text{ to }+7.3\text{ dB}$ (`+6.47 dB` on high-mean Inner Run 4, `+6.58 dB` on Inner Run 2, and `+7.32 dB` on low-mean Inner Run 1), proving that $\mathrm{SN}_{\text{nom}}$ depends arbitrarily on where the metrologist zeroes the laser gauge. Model-based transmitted standard deviation $\hat{\sigma}_y(\mathbf{x})$ (black dashed horizontal line at $0$ ) is strictly invariant across all translations.
# - Panel (b) (Tier 1 Monte Carlo verification of nonlinear tolerance damping): Overlays the $50{,}000$ draw delivered flow-rate histograms for Design A (wide coral distribution, $\sigma_Q = 0.190\text{ L}\cdot\text{min}^{-1}$ ) and Design B (tall narrow cobalt distribution, $\sigma_Q = 0.136\text{ L}\cdot\text{min}^{-1}$ ), both centered squarely on the dashed target line $Q = 3.27\text{ L}\cdot\text{min}^{-1}$.
