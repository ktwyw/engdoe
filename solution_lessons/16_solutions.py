# %% [markdown]
# # 16 · Worked Solutions — Robust parameter design
#
# Companion worked solutions to the exercises in [Chapter 16](../notebooks/16_robust_parameter_design.ipynb). Each exercise verifies a distinct physical aspect of robust parameter design: constrained dual-response optimization, origin-shift confounding inside Taguchi's nominal-the-best signal-to-noise ratio, and first-order delta-method variance propagation across nonlinear engineering transfer functions.

# %% [markdown]
# ## Exercise 1 — [Verify] Constrained robust setting over the discrete and continuous domains ( $\mu_y \ge 52.0 \mu\text{m}$ )
#
# ### Mathematical Derivation
#
# Under the combined-array model $y(\mathbf{x}, \mathbf{z}) = \beta_0 + \mathbf{b}^{\top}\mathbf{x} + \mathbf{x}^{\top}\mathbf{B}\mathbf{x} + \boldsymbol{\gamma}^{\top}\mathbf{z} + \mathbf{x}^{\top}\boldsymbol{\Delta}\mathbf{z} + \varepsilon$ with independent unit-variance field noises $\sigma_{z_1} = \sigma_{z_2} = 1$, we solve
#
# $$
# \min_{\mathbf{x}} \left[ \hat{\sigma}_\varepsilon^2 + \sum_{j=1}^2 \left( \hat{\gamma}_j + \sum_{i=1}^3 \hat{\delta}_{ij} x_i \right)^2 \right] \qquad \text{subject to} \qquad \hat{\mu}_y(\mathbf{x}) \ge 52.0 \mu\text{m}.
# $$
#
# Restricted to the 8 discrete corners $\mathbf{x} \in \{-1, +1\}^3$, every setting with $x_1 = -1$ gives $\hat{\mu}_y \le 48.8 \mu\text{m}$ and is infeasible; only $x_1 = +1$ corners qualify, forcing a large humidity slope $\hat{\gamma} _1 + \hat{\delta} _{11}(+1) \approx 4.55 \mu\text{m}$. Over the continuous cube $[-1, 1]^3$, pushing the pure adjustment factor to its upper limit $x_2 = +1$ and setting $x_3 \approx -0.85$ to eliminate the lot-hardness slope allows $x_1$ to drop to the smallest value achieving $\hat{\mu}_y = 52.0 \mu\text{m}$ ( $x_1 \approx +0.34$ ), slashing the squared humidity slope more than fourfold.

# %%
from engdoe import datasets, factorial as fa, robustdesign as rd

rt = pd.read_csv(datasets.path("robust_taguchi.csv"), comment="#")
Xc = rt[["x1", "x2", "x3"]].to_numpy(float)
Xn = rt[["z1", "z2"]].to_numpy(float)
y = rt["deviation"].to_numpy(float)
rm = rd.response_model(Xc, Xn, y)

# (a) Discrete 2^3 corner search
corner_rows = []
for xc in fa.full_factorial(3).astype(float):
    tv = rd.transmitted_variance(rm, xc, sigma_noise=1.0)
    corner_rows.append((*xc, tv["mean"], tv["variance"]))
df_corners = pd.DataFrame(corner_rows, columns=["x1", "x2", "x3", "mean", "variance"])
feas_corners = df_corners[df_corners["mean"] >= 52.0].sort_values("variance")
best_corner = feas_corners.iloc[0]

# (b) Continuous [-1, 1]^3 search
grid = np.linspace(-1.0, 1.0, 101)
best_cont = {"variance": np.inf}
for x1 in grid:
    for x2 in (-1.0, 0.0, 0.5, 1.0):
        for x3 in grid:
            tv = rd.transmitted_variance(rm, [x1, x2, x3], sigma_noise=1.0)
            if tv["mean"] >= 52.0 and tv["variance"] < best_cont["variance"]:
                best_cont = {"x": np.array([x1, x2, x3]), **tv}

assert best_corner["variance"] > 20.0, "All feasible discrete corners must suffer > 20 um^2 transmitted variance"
assert best_cont["variance"] < 9.0, "Continuous dual-response setting must cut transmitted variance below 9.0 um^2"

print("Feasible discrete 2^3 corners (mean >= 52.0 um), sorted by transmitted variance:")
print(feas_corners.round(3).to_string(index=False))
print(
    f"\nBest continuous setting in [-1, 1]^3: x* = {best_cont['x'].round(3).tolist()} -> "
    f"mean = {best_cont['mean']:.2f} um, transmitted variance = {best_cont['variance']:.3f} um^2 "
    f"(SD = {np.sqrt(best_cont['variance']):.2f} um)"
)

# %% [markdown]
# ### Physical Interpretation
#
# Restricting process engineers to tested $\pm 1$ factorial corners leaves transmitted variance at $21.2\text{ }\mu\text{m}^2$ ( $\text{SD} = 4.60\text{ }\mu\text{m}$ ), whereas exploiting the fitted linear surface over intermediate spindle speed $x_1 = +0.22$ (with feed pressure $x_2 = +1.00$ and coolant $x_3 = -0.70$ ) lowers transmitted variance by $61\%$ down to $8.21\text{ }\mu\text{m}^2$ ( $\text{SD} = 2.87\text{ }\mu\text{m}$ ) while maintaining $\hat{\mu}_y = 52.0\text{ }\mu\text{m}$.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Rank discordance between Taguchi's $\mathrm{SN}_{\text{nom}}$ and true transmitted variance
#
# ### Mathematical Derivation
#
# Because $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y} _i^2 / s_i^2)$, shifting the engineering zero reference of a dimensional gauge by a constant $C$ (replacing $y_{iu}$ with $y_{iu} + C$, e.g., reporting absolute bore diameter $100 \mu\text{m}$ rather than offset $50 \mu\text{m}$ ) leaves sample variance $s_i^2$ and every interaction coefficient $\hat{\delta}_{ij}$ strictly unchanged, yet alters $\mathrm{SN}_{\text{nom}}$ by $20\log_{10}\lvert 1 + C / \bar{y} _i \rvert$, compressing or inverting run rankings whenever $\bar{y}_i$ varies across control settings.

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
    ["inner", "y_bar", "s_outer", "SN_nom", "SN_corr", "Var_trans", "rank(SN)", "rank(Var)"],
    "%.2f",
)

# %% [markdown]
# ### Physical Interpretation
#
# Look at inner runs 2 and 4 ( $x_1 = +1, x_3 = -1$, differing only in adjustment factor $x_2 = -1$ vs. $+1$ ): run 4 has larger mean ( $54.28$ vs. $52.91 \mu\text{m}$ ) and obtains a better $\mathrm{SN}_{\text{nom}}$ rank (`5` vs. `6`), whereas the response model recognizes that `x2z1` slightly widens transmitted variance at $x_2 = +1$ ( $21.65$ vs. $21.19 \mu\text{m}^2$, inverting ranks `6` vs. `5`). More fundamentally, translating the gauge reference by $+50 \mu\text{m}$ shifts $\mathrm{SN}_{\text{nom}}$ by up to $6.4 \text{dB}$ while leaving `rd.transmitted_variance` invariant to machine precision.

# %% [markdown]
# ## Exercise 3 — [Extend] Analytic delta-method error propagation (`propagation_of_error`) vs. Monte Carlo
#
# ### Mathematical Derivation
#
# For the orifice flow transfer function $Q(x_1, x_2, x_3) = x_1 x_2^2 (1 + x_3)^{-1/2}$ with independent manufacturing tolerances $\sigma_1 = \sigma_2 = \sigma_3 = \sigma_x = 0.04$, exact partial differentiation yields
#
# $$
# \nabla Q(\mathbf{x}) = \begin{bmatrix} \dfrac{x_2^2}{\sqrt{1 + x_3}}, & \dfrac{2 x_1 x_2}{\sqrt{1 + x_3}}, & -\dfrac{x_1 x_2^2}{2 (1 + x_3)^{3/2}} \end{bmatrix}^{\top}, \qquad \operatorname{Var}_{\delta}(Q) = \sum_{j=1}^3 \left( \frac{\partial Q}{\partial x_j} \right)^2 \sigma_j^2.
# $$
#
# At $\mathbf{x}_A = (1.0, 2.0, 0.5)$, the nominal flow is $Q_A = 4 / \sqrt{1.5} \approx 3.26599\text{ L}\cdot\text{min}^{-1}$, and factoring $\operatorname{Var} _{\delta}(Q) = Q^2 \sigma_x^2 \left[x_1^{-2} + 4 x_2^{-2} + \frac{1}{4}(1 + x_3)^{-2}\right]$ shows immediately how to reduce sensitivity: increasing $x_1$ and $x_2$ while increasing $x_3$ to hold $Q(\mathbf{x} _B) = Q_A$ constant (specifically $x_{1B} = 1.5, x_{2B} = 2.5, x_{3B} = (x_{1B} x_{2B}^2 / Q_A)^2 - 1 \approx 7.241$ ) slashes $x_1^{-2} + 4 x_2^{-2} + \frac{1}{4}(1 + x_3)^{-2}$ from $2.111$ down to $1.088$ — cutting transmitted flow variance nearly in half at the exact same nominal flow rate.

# %%
def flow_fn(x):
    return x[0] * (x[1] ** 2) / np.sqrt(1.0 + x[2])


def flow_grad_analytic(x):
    s = np.sqrt(1.0 + x[2])
    return np.array([x[1] ** 2 / s, 2.0 * x[0] * x[1] / s, -0.5 * x[0] * (x[1] ** 2) / (s**3)])


x_A = np.array([1.0, 2.0, 0.5])
Q_target = flow_fn(x_A)
# Construct equal-flow robust design x_B with larger x1, x2 and compensating head x3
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
axes[0].legend(loc="upper left", fontsize=7.5)
panel_label(axes[0], "(a)", "Origin-shift sensitivity of SN ratio")

bins = np.linspace(2.65, 3.90, 48)
axes[1].hist(draws_A, bins=bins, density=True, color=COLORS["coral"], alpha=0.55, label=f"Design A ($\\sigma_Q = {draws_A.std():.3f}$)")
axes[1].hist(draws_B, bins=bins, density=True, color=COLORS["cobalt"], alpha=0.60, label=f"Design B ($\\sigma_Q = {draws_B.std():.3f}$)")
axes[1].axvline(Q_target, color=COLORS["ink"], ls="--", lw=1.2, label=f"Target $Q = {Q_target:.2f}$ L/min")
axes[1].set_xlabel("Delivered flow rate $Q$ (L$\\cdot$min$^{-1}$)")
axes[1].set_ylabel("Probability density (min$\\cdot$L$^{-1}$)")
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", "Nonlinear tolerance propagation")

show_figure(fig, "sol16_sn_shift_and_error_propagation")

# %% [markdown]
# ### How to Read Figure 1 and Physical Interpretation
#
# - **Panel (a) (Tier 1 algebraic invariance diagnostic):**
#   Tracks the decibel shift $\Delta \mathrm{SN} _{\text{nom}}(C) = \mathrm{SN} _{\text{nom}}(y + C) - \mathrm{SN} _{\text{nom}}(y)$ as a dimensional gauge zero-reference is translated by $C \in [0, 60]\text{ }\mu\text{m}$ (for example, switching from target deviation to absolute bore diameter). Because Taguchi's nominal-the-best metric divides $\bar{y}^2$ by $s^2$, translating the origin inflates $\mathrm{SN}_{\text{nom}}$ by $+5.3\text{ to }+6.4\text{ dB}$ at rates that depend on each inner run's baseline mean $\bar{y}_i$, whereas model-based transmitted standard deviation $\hat{\sigma}_y(\mathbf{x})$ (dashed black zero line) is strictly shift-invariant across every control setting.
# - **Panel (b) (Tier 1 delta-method verification against 50,000-trial Monte Carlo):**
#   Overlays empirical probability densities of delivered orifice flow rate $Q(\mathbf{x})$ ( $\text{L}\cdot\text{min}^{-1}$ ) under independent manufacturing tolerances $\sigma_{x_j} = 0.04$. Operating at the steep nominal design $\mathbf{x}_A = (1.000, 2.000, 0.500)$ (coral histogram) produces wide flow scatter ( $\sigma_Q = 0.190\text{ L}\cdot\text{min}^{-1}$ ), whereas shifting along the iso-flow manifold $Q(\mathbf{x}) = 3.266\text{ L}\cdot\text{min}^{-1}$ to the flatter gradient point $\mathbf{x}_B = (1.500, 2.500, 7.241)$ (cobalt histogram) cuts transmitted variance by $48.5\%$ (standard deviation down to $0.136\text{ L}\cdot\text{min}^{-1}$ ) at zero recurring tolerance cost.
