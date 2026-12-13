# %% [markdown]
# # 07 · Worked Solutions: Central Composite Designs and the Second-Order Model
#
# Companion worked solutions for [Chapter 07 — Central Composite Designs and the Second-Order Response-Surface Model](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb). Each solution derives the underlying linear-model identity, verifies numerical accuracy via explicit `assert` statements, and interprets the process-engineering implications.

# %% [markdown]
# ## Exercise 1 — [Verify] Equiradial Near-Singularity When Center Runs Are Omitted
#
# ### Mathematical Derivation
#
# On an exact $k = 2$ rotatable CCD without center runs ( $N = 8$, $\alpha = \sqrt{2}$ ), every factorial row $(\pm 1, \pm 1)$ and every axial row $(\pm\sqrt{2}, 0)$ or $(0, \pm\sqrt{2})$ satisfies $x_{u1}^2 + x_{u2}^2 = 2$, creating the exact linear dependence $\mathbf{x} _1^2 + \mathbf{x} _2^2 - 2\mathbf{1} _8 = \mathbf{0}$. In `models.montgomery_chemical_ccd()`, the printed axial coordinate is rounded to $a = 1.414$, so $a^2 = 1.999396 = 2 - \delta$ with $\delta = 6.04 \times 10^{-4}$. Writing the first column, fifth column, and sixth column combination $\mathbf{v} = \mathbf{x} _1^2 + \mathbf{x} _2^2 - 2\mathbf{1} _8$ gives zeros on the 4 corner runs and $-\delta$ on the 4 axial runs, with Euclidean norm $\lVert \mathbf{v} \rVert_2 = 2\delta \approx 1.21 \times 10^{-3}$.
#
# Because $\mathbf{v}$ is nearly zero, $(\mathbf{M}^\top \mathbf{M})^{-1}$ acquires an eigenvalue proportional to $\delta^{-2} \approx 2.7 \times 10^6$ aligned with $( -2, 0, 0, 0, +1, +1 )^\top$. Consequently, $\mathrm{SE}(\hat{\beta} _0)$ and $\mathrm{SE}(\hat{\beta} _{jj})$ blow up proportionally to $\sigma / \delta$, while dropping all 5 center runs eliminates every replicated setting ( $G = N = 8$ ), leaving $df_{\mathrm{PE}} = 0$ and making Lack of Fit untestable.

# %%
from engdoe import datasets, linmod, models, rsm, special as sf

mc = models.montgomery_chemical_ccd()
fit_full = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
fit_no_ctr = rsm.second_order_fit(mc["X"][:8], mc["y"][:8], ["x1", "x2"])

cond_full = np.linalg.cond(fit_full["X"])
cond_no_ctr = np.linalg.cond(fit_no_ctr["X"])

assert fit_no_ctr["se"][0] > 70.0, f"Expected intercept SE > 70 wt% without center runs, got {fit_no_ctr['se'][0]:.2f}"
assert fit_no_ctr["se"][0] > 600.0 * fit_full["se"][0], "Intercept SE must inflate by > 600x without center runs"
assert fit_full["se"][0] < 0.15, f"Expected 13-run intercept SE < 0.15 wt%, got {fit_full['se'][0]:.4f}"
assert "lack_of_fit" not in fit_no_ctr["anova"], "Without replicated points, lack_of_fit F test cannot exist"

table(
    [
        (nm, c13, se13, c8, se8)
        for nm, c13, se13, c8, se8 in zip(
            fit_full["names"], fit_full["coef"], fit_full["se"], fit_no_ctr["coef"], fit_no_ctr["se"]
        )
    ],
    ["Term", "13-run coef", "13-run SE [wt%]", "8-run coef (n_C=0)", "8-run SE [wt%]"],
    fmt="%.3f",
)
print(f"Model-matrix condition number: 13-run CCD = {cond_full:.2f}, 8-run (n_C = 0) = {cond_no_ctr:.1f}")

# %% [markdown]
# ### Physical Interpretation
#
# Without center points, the 8 perimeter runs pin down the difference $\hat{\beta} _{11} - \hat{\beta} _{22}$ and linear/interaction slopes accurately ( notice `x1`, `x2`, and `x1x2` keep $\mathrm{SE} < 0.05\ \mathrm{wt\%}$ ), but they have virtually zero leverage to distinguish how high the dome rises at the center ( $\hat{\beta} _0$ swings wildly to $-1164.0\ \mathrm{wt\%} \pm 74.9\ \mathrm{wt\%}$, over $600\times$ the 13-run $\mathrm{SE}$ of $0.119\ \mathrm{wt\%}$ ) versus how fast both pure quadratics bend together. Three to five center replicates cure this ill-conditioning completely.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Rotatable vs. Face-Centered Prediction Variance in Three Factors
#
# ### Mathematical Derivation
#
# For $k = 3$ with $n_C = 6$ ( $N = 20, p = 10$ ), the scaled prediction variance at location $\mathbf{x}$ is:
#
# $$
# \operatorname{SPV}(\mathbf{x}) = N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x}) = \frac{N}{\sigma^2}\operatorname{Var}[\hat{y}(\mathbf{x})]. \tag{S7.1}
# $$
#
# The rotatable CCD places its 6 axial runs outside the cube at $\alpha_{\mathrm{rot}} = 8^{1/4} \approx 1.6818$ ( radius $1.6818$, close to the corner radius $\sqrt{3} \approx 1.7321$ ), making $\operatorname{SPV}(\mathbf{x})$ depend strictly on $\rho = \lVert \mathbf{x} \rVert_2$. The face-centered CCD pulls its axial runs back onto the cube faces at $\alpha_{\mathrm{face}} = 1.0$, concentrating support inside $[-1, +1]^3$: it holds SPV well-bounded at the cube corners $(1, 1, 1)$ ( $\operatorname{SPV} = 15.86$, nearly $4\times$ smaller than at the slightly closer axial radius $1.6818$ ) because $8$ factorial runs anchor the corners, while suffering severe quartic variance growth ( $\operatorname{SPV} = 61.06$ ) if extrapolated outside the cube along a coordinate axis to $(1.6818, 0, 0)$.

# %%
terms3 = linmod.polynomial_terms(3, 2)
X_rot3 = rsm.central_composite(3, "rotatable", 6)["X"]
X_face3 = rsm.central_composite(3, "face", 6)["X"]

probe_pts = np.array([[1.0, 0.0, 0.0], [8.0**0.25, 0.0, 0.0], [1.0, 1.0, 1.0]])
spv_rot = rsm.prediction_variance(X_rot3, terms3, probe_pts)
spv_face = rsm.prediction_variance(X_face3, terms3, probe_pts)

assert spv_face[1] > 3.5 * spv_face[2], "Face-centered CCD must have >3.5x lower SPV at corner (1,1,1) than at (1.682,0,0)"
assert spv_face[1] > 5.0 * spv_rot[1], "Face-centered SPV at axial radius 1.6818 must exceed 5x rotatable SPV"

table(
    [
        ("Cube face (1, 0, 0)", 1.000, spv_rot[0], spv_face[0]),
        ("Star radius (1.682, 0, 0)", float(8.0**0.25), spv_rot[1], spv_face[1]),
        ("Cube corner (1, 1, 1)", float(np.sqrt(3.0)), spv_rot[2], spv_face[2]),
    ],
    ["Evaluation point", "Radius rho [-]", "Rotatable CCD SPV [-]", "Face-centered CCD SPV [-]"],
    fmt="%.3f",
)

# %% [markdown]
# ### Physical Interpretation
#
# When $[-1, +1]^3$ represents hard safety or equipment walls that can never be exceeded, predictions outside $[-1, +1]^3$ are physically irrelevant and the face-centered CCD provides competitive precision across faces and corners using only three factor levels per variable. When $[-1, +1]^3$ is merely an exploratory sub-region inside a larger vessel envelope, the rotatable CCD keeps prediction precision isotropic across all search directions out to $\rho \approx 1.7$.

# %% [markdown]
# ## Exercise 3 — [Extend] General Lack-of-Fit Partitioning and Cubic Misspecification Detection
#
# ### Mathematical Derivation
#
# Grouping the $N$ rows of $\mathbf{X}$ into $G$ unique coordinate sites with replicate counts $n_g$ partitions the OLS residual sum of squares $SS_E = \lVert \mathbf{y} - \mathbf{M}\hat{\boldsymbol{\beta}} \rVert_2^2$ into within-site pure error $SS_{\mathrm{PE}} = \sum_{g=1}^G \sum_{m=1}^{n_g} (y_{gm} - \bar{y} _g)^2$ on $df_{\mathrm{PE}} = N - G$ degrees of freedom and between-site model discrepancy $SS_{\mathrm{LOF}} = SS_E - SS_{\mathrm{PE}}$ on $df_{\mathrm{LOF}} = G - p$ degrees of freedom. Because any omitted cubic term $+c_1 x_1^3$ takes identical values at replicated center runs ( $\mathbf{x} = \mathbf{0}$ ), $SS_{\mathrm{PE}}$ remains an unbiased estimator of $(N - G)\sigma^2$, while $x_1^3$ is not spanned by the 10-term quadratic basis across $x_1 \in \{-1.682, -1, 0, +1, +1.682\}$, driving $SS_{\mathrm{LOF}}$ and $F_{\mathrm{LOF}}$ upward.

# %%
def lack_of_fit_from_scratch(X: np.ndarray, y: np.ndarray, order: int = 2) -> dict:
    X_arr = np.atleast_2d(np.asarray(X, dtype=float))
    y_arr = np.asarray(y, dtype=float)
    terms = linmod.polynomial_terms(X_arr.shape[1], order)
    M = linmod.polynomial_matrix(X_arr, terms)
    coef, _, _, _ = np.linalg.lstsq(M, y_arr, rcond=None)
    rss = float(np.sum((y_arr - M @ coef) ** 2))

    _, inv = np.unique(np.round(X_arr, 10), axis=0, return_inverse=True)
    ss_pe, df_pe = 0.0, 0
    for grp in np.unique(inv):
        yg = y_arr[inv == grp]
        if len(yg) > 1:
            ss_pe += float(np.sum((yg - yg.mean()) ** 2))
            df_pe += len(yg) - 1
    df_resid = len(y_arr) - M.shape[1]
    df_lof = df_resid - df_pe
    ss_lof = max(0.0, rss - ss_pe)
    f_val = (ss_lof / df_lof) / (ss_pe / df_pe)
    return {
        "ss_pe": ss_pe,
        "df_pe": df_pe,
        "ss_lof": ss_lof,
        "df_lof": df_lof,
        "F": f_val,
        "p": float(sf.f_sf(f_val, df_lof, df_pe)),
    }


vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
Xv = vc[["temperature", "shear", "additive"]].to_numpy(dtype=float)
yv = vc["viscosity"].to_numpy(dtype=float)
fit_v = rsm.second_order_fit(Xv, yv)

lof_mc = lack_of_fit_from_scratch(mc["X"], mc["y"])
lof_vc = lack_of_fit_from_scratch(Xv, yv)
assert np.isclose(lof_mc["F"], fit_full["anova"]["lack_of_fit"]["F"], rtol=1e-12)
assert np.isclose(lof_vc["F"], fit_v["anova"]["lack_of_fit"]["F"], rtol=1e-12)

# Inject strong cubic asymmetry +6.5 * x1^3 into viscosity_surface realizations
g_cub = R(77)
y_quad_true = np.array([models.viscosity_surface(x, g_cub) for x in Xv])
y_cubic = y_quad_true + 6.5 * (Xv[:, 0] ** 3)
lof_quad = lack_of_fit_from_scratch(Xv, y_quad_true)
lof_cubic = lack_of_fit_from_scratch(Xv, y_cubic)
assert lof_cubic["p"] < 0.01, f"Cubic misspecification must trigger Lack of Fit p < 0.01, got {lof_cubic['p']:.4f}"

print(
    f"Quadratic truth LOF: F = {lof_quad['F']:.3f} (p = {lof_quad['p']:.3f}); "
    f"with +6.5 x1^3 cubic term: F = {lof_cubic['F']:.2f} (p = {lof_cubic['p']:.4e})"
)

# Publication 2-panel figure: (a) Directional SPV profiles for rotatable vs face-centered k=3 CCD; (b) LOF residuals vs T
r_line = np.linspace(0.0, 1.75, 70)
axis_pts = np.column_stack([r_line, np.zeros_like(r_line), np.zeros_like(r_line)])
diag_pts = np.column_stack([r_line / np.sqrt(3.0)] * 3)

fig, axes = figure(1, 2, width=7.6, height=3.3)

ax0 = axes[0]
ax0.plot(r_line, rsm.prediction_variance(X_rot3, terms3, axis_pts), "-", color=COLORS["cobalt"], lw=1.8, label="Rotatable (any direction)")
ax0.plot(r_line, rsm.prediction_variance(X_face3, terms3, axis_pts), "--", color=COLORS["crimson"], lw=1.7, label="Face-centered (along axis)")
ax0.plot(r_line, rsm.prediction_variance(X_face3, terms3, diag_pts), "-.", color=COLORS["plum"], lw=1.6, label="Face-centered (cube diagonal)")
ax0.set_ylim(0.0, 42.0)
ax0.set_xlabel("Radial distance rho = ||x||_2 [-]")
ax0.set_ylabel("Scaled prediction variance SPV [-]")
ax0.legend(loc="upper left", fontsize=7.4)
panel_label(ax0, "(a)", "Directional SPV: rotatable vs face CCD")

ax1 = axes[1]
res_quad = rsm.second_order_fit(Xv, y_quad_true)["resid"]
res_cub = rsm.second_order_fit(Xv, y_cubic)["resid"]
ax1.axhline(0.0, ls="--", color=COLORS["muted"], lw=1.1)
ax1.scatter(Xv[:, 0], res_quad, marker="o", s=28, color=COLORS["cobalt"], alpha=0.8, label=f"Quadratic truth (p_LOF = {lof_quad['p']:.2f})")
ax1.scatter(Xv[:, 0], res_cub, marker="s", s=30, color=COLORS["crimson"], alpha=0.85, label=f"+6.5 T^3 cubic (p_LOF = {lof_cubic['p']:.1e})")
ax1.set_xlabel("Coded melt temperature T [-]")
ax1.set_ylabel("Quadratic-fit residual [mPa s]")
ax1.legend(loc="upper left", fontsize=7.4)
panel_label(ax1, "(b)", "S-shaped cubic Lack-of-Fit signature")

show_figure(fig, "sol07_ccd_variance_and_lof")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (a) confirms that the rotatable CCD yields identical scaled prediction variance along coordinate axes and space diagonals, whereas the face-centered CCD diverges strongly by direction—predicting accurately out to $\rho = \sqrt{3}$ along the cube diagonal where corner points reside, yet exploding past $\rho > 1$ along coordinate axes beyond its face points. Panel (b) visualizes how an omitted cubic nonlinearity leaves a characteristic S-shaped residual pattern across the five temperature levels $\{-1.682, -1, 0, +1, +1.682\}$ while leaving the center-point pure-error spread untouched, enabling $F_{\mathrm{LOF}}$ to flag model inadequacy cleanly.
