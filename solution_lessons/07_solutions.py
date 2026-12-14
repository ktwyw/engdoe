# %% [markdown]
# # 07 · Worked Solutions — Central Composite Designs and the Second-Order Model
#
# Companion self-study worked solutions for [Chapter 07 — Central Composite Designs and the Second-Order Response-Surface Model](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb). Every exercise guides you from the practical process-engineering goal and linear-algebra derivation through annotated NumPy verification (`assert` checks) to a complete walkthrough of the printed output tables and diagnostic plots.

# %% [markdown]
# ## Exercise 1 — [Verify] Equiradial Near-Singularity When Center Runs Are Omitted
#
# ### Problem Goal and Engineering Strategy
#
# Newcomers to Central Composite Designs often ask why $3$ to $6$ runs are spent repeating the exact same center point $(0, 0)$ instead of saving budget by running only the $4$ factorial corners and $4$ axial stars (`N = 8` for `p = 6` parameters). Our goal is to fit the second-order model to the 8 perimeter runs of `models.montgomery_chemical_ccd()` (`n_C = 0`), explain algebraically why textbook rounding of $\sqrt{2} \approx 1.414$ masks an exact rank-5 singularity behind a huge condition number, verify the $>600\times$ explosion in intercept standard error $\mathrm{SE}(\hat{\beta} _0)$, and diagnose a subtle overfitting trap in the remaining slope standard errors.
#
# ### Step-by-Step Mathematical Derivation
#
# On an **exact** $k = 2$ rotatable CCD without center runs ( $N = 8$, $\alpha = \sqrt{2}$ ), every corner $(\pm 1, \pm 1)$ has $x_{u1}^2 + x_{u2}^2 = 1 + 1 = 2$, and every axial star $(\pm\sqrt{2}, 0)$ or $(0, \pm\sqrt{2})$ also has $x_{u1}^2 + x_{u2}^2 = 2 + 0 = 2$. Thus the linear combination of columns $\mathbf{v} = \mathbf{x} _1^2 + \mathbf{x} _2^2 - 2\mathbf{1} _8$ is identically $\mathbf{0} _8$, dropping $\operatorname{rank}(\mathbf{M})$ from $6$ to $5$.
#
# Why does `mc["X"][:8]` not throw a zero-pivot error? Because Montgomery's printed table rounds $\alpha$ to three decimal places, $a = 1.414$, so on the 4 axial rows $a^2 = 1.999396 = 2 - \delta$ with tiny discrepancy $\delta = 6.04 \times 10^{-4}$:
#
# $$
# \mathbf{v} = \mathbf{x}_1^2 + \mathbf{x}_2^2 - 2\mathbf{1}_8 = (0, 0, 0, 0, -\delta, -\delta, -\delta, -\delta)^\top, \qquad \lVert \mathbf{v} \rVert_2 = \sqrt{4\delta^2} = 2\delta = 1.208 \times 10^{-3}. \tag{S7.1}
# $$
#
# Look closely at what Equation (S7.1) forces OLS to do on the 8-run fit:
# 1. Because $\lVert \mathbf{v} \rVert_2 \approx 1.2 \times 10^{-3}$ is nonzero by floating-point rounding, $\mathbf{M}$ technically has rank $6$, but $(\mathbf{M}^\top \mathbf{M})^{-1}$ acquires a gigantic eigenvalue proportional to $\delta^{-2} \approx 2.74 \times 10^6$ along direction $(-2, 0, 0, 0, +1, +1)^\top$, blowing up $\mathrm{SE}(\hat{\beta} _0)$ and $\mathrm{SE}(\hat{\beta} _{jj})$ proportionally to $\hat{\sigma} / \delta$.
# 2. Worse yet, notice from Equation (S7.1) that $-\mathbf{v} / \delta = (0, 0, 0, 0, 1, 1, 1, 1)^\top$ is **an exact indicator variable for the 4 axial star runs versus the 4 corner runs**. With $p = 6$ parameters fitted to $N = 8$ points ( leaving only $df_{\mathrm{resid}} = 2$ ), OLS uses huge cancelling values of $\hat{\beta} _0 \approx -1164$ and $\hat{\beta} _{11}, \hat{\beta} _{22} \approx +621$ to fit out the random noise difference between the corner mean and axial mean, artificially collapsing the 2-df residual standard deviation $\hat{\sigma}$ and making orthogonal linear slope standard errors look deceptively tiny. Whenever a regression output pairs giant intercept/quadratic standard errors with implausibly tiny linear standard errors, check `np.linalg.cond(M)` and `df_resid` immediately.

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
print(
    f"Condition number: 13-run CCD = {cond_full:.2f}, 8-run (n_C = 0) = {cond_no_ctr:.1f}; "
    f"residual sigma_hat: 13-run = {fit_full['sigma']:.3f} wt% (7 df) vs 8-run = {fit_no_ctr['sigma']:.3f} wt% (2 df)"
)

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Inspect every row of that comparison table—it contains two classic lessons for self-study:
# - **Catastrophic intercept & pure-quadratic blow-up:** Dropping the 5 center runs spikes the model-matrix condition number from a healthy `2.90` to `14045.7`. Because the 8 perimeter runs all sit near radius $\sqrt{2}$, OLS hallucinates an unphysical negative yield at the reactor center (`-1163.972 ± 74.865 wt%` vs. true `+79.940 ± 0.119 wt%`, a $629\times$ inflation in standard error) balanced by absurd positive pure quadratics (`+620.673` and `+621.048 wt%` instead of `-1.376` and `-1.001 wt%`), while `df_PE` drops to `0` so Lack of Fit cannot even be tested.
# - **Why did `8-run SE` on `x1` and `x2` drop from `0.094` to `0.011 wt%`? ( Overfitting illusion ):** Notice that the linear and interaction estimates themselves (`+0.995`, `+0.515`, `+0.250`) stayed unchanged because odd columns are orthogonal to center runs and quadratics, yet their reported standard errors shrank by more than eightfold (`0.094 -> 0.011`). Did deleting data somehow make linear slopes $8\times$ more accurate? Not at all: as shown in Equation (S7.1), the collinear quadratic combination soaked up 1 degree of freedom of random corner-vs-star noise, leaving only $df_{\mathrm{resid}} = 8 - 6 = 2$ residual degrees of freedom that happened to have tiny residual spread (`sigma_hat = 0.032 wt%` vs. true `0.266 wt%`). Appending $n_C = 5$ center runs restores well-conditioned curvatures (`cond = 2.90`) and honest `7`-df error estimation.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Rotatable vs. Face-Centered Prediction Variance in Three Factors
#
# ### Problem Goal and Engineering Strategy
#
# When $k = 3$ equipment bounds restrict every factor to $[-1, +1]^3$, engineers replace the 5-level rotatable CCD ( $\alpha_{\mathrm{rot}} = 8^{1/4} \approx 1.6818$ ) with a 3-level face-centered CCD ( $\alpha_{\mathrm{face}} = 1.0$ ). Both use $N = 8 + 6 + 6 = 20$ runs ( with $n_C = 6$ ) to estimate $p = 10$ parameters. Our goal is to evaluate Scaled Prediction Variance $\operatorname{SPV}(\mathbf{x})$ at three diagnostic points—cube face $(1, 0, 0)$, star radius $(1.6818, 0, 0)$, and cube corner $(1, 1, 1)$ —to prove that prediction precision on a non-rotatable cuboidal design depends strongly on **compass direction**, not merely distance from the center.
#
# ### Step-by-Step Mathematical Derivation
#
# Recall $\operatorname{SPV}(\mathbf{x}) = N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ from Equation (7.3)/(8.3):
#
# $$
# \rho_{\mathrm{face}} = \lVert(1,0,0)\rVert_2 = 1.000, \qquad \rho_{\mathrm{star}} = \lVert(1.6818,0,0)\rVert_2 = 1.682, \qquad \rho_{\mathrm{corner}} = \lVert(1,1,1)\rVert_2 = \sqrt{3} \approx 1.732. \tag{S7.2}
# $$
#
# - On the **rotatable CCD**, fourth moments satisfy $\sum x_{ui}^4 = 3\sum x_{ui}^2 x_{uj}^2 = 24$, so $\operatorname{SPV}(\mathbf{x})$ is a pure quartic polynomial in $\rho = \lVert \mathbf{x} \rVert_2$: because $1.682 < 1.732$, its SPV at the star radius must be slightly *smaller* than at the cube corner.
# - On the **face-centered CCD**, $\sum x_{ui}^4 = 8 + 2(1^4) = 10 \neq 24$: all $8$ factorial corners anchor the space diagonals out to $\rho = 1.732$, whereas along a coordinate axis $(x_1, 0, 0)$ no data exist beyond the face point $x_1 = \pm 1.0$. Stepping out along the axis to $x_1 = 1.6818$ multiplies $x_1^2 = 2.828$ without corner co-support, causing quartic extrapolation variance $\operatorname{Var}(\hat{\beta} _{11}) x_1^4$ to surge past $60$ even though $(1.6818, 0, 0)$ is *closer to the origin* than the well-supported corner $(1, 1, 1)$.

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
# ### Walkthrough of Printed Results
#
# Compare the two SPV columns across radii `1.000`, `1.682`, and `1.732`:
# - **Rotatable CCD:** SPV climbs smoothly and monotonically with radius $\rho$ regardless of direction (`3.907 -> 12.146 -> 13.395`).
# - **Face-centered CCD:** At the cube corner $(1, 1, 1)$ ( $\rho = 1.732$, inside its cuboidal design boundary ), SPV remains well controlled at `15.864` ( equivalent to $20 / 15.86 = 1.26$ direct replicates ). Yet at the slightly *smaller* radius $\rho = 1.682$ along the coordinate axis $(1.682, 0, 0)$ ( outside its $[-1, +1]^3$ face boundary ), SPV explodes by a *factor of 3.85* to `61.060` ( over $5\times$ higher than the rotatable CCD's `12.146` ). Lesson: face-centered CCDs are purpose-built for strict cuboidal boxes $[-1, +1]^k$ where axial excursions beyond $\pm 1$ never occur, whereas rotatable CCDs are superior whenever the search region is spherical and all directions out to $\rho = \alpha_{\mathrm{rot}}$ are physically accessible.

# %% [markdown]
# ## Exercise 3 — [Extend] General Lack-of-Fit Partitioning and Cubic Misspecification Detection
#
# ### Problem Goal and Engineering Strategy
#
# A fitted quadratic polynomial is trustworthy only when its systematic residual discrepancy across distinct design sites is comparable to pure experimental repeatability. Our goal is to write a general, order-independent `lack_of_fit_from_scratch(X, y, order=2)` routine that groups arbitrarily ordered replicate rows of $\mathbf{X}$, verifies machine-precision agreement with `rsm.second_order_fit` on both `montgomery_chemical_ccd` and `viscosity_ccd.csv`, and demonstrates how $F_{\mathrm{LOF}}$ catches an omitted cubic nonlinearity $+6.5 T^3$ injected into the polymer viscosity surface.
#
# ### Step-by-Step Mathematical Derivation
#
# Given $N$ runs visiting $G$ unique rounded coordinate rows $\{\mathbf{z} _1, \dots, \mathbf{z} _G\}$ with group counts $n_g \ge 1$ ( $\sum_{g=1}^G n_g = N$ ) and a polynomial basis of $p < G$ columns:
#
# $$
# SS_{\mathrm{PE}} = \sum_{g : n_g > 1} \sum_{m=1}^{n_g} (y_{gm} - \bar{y}_g)^2 \quad (df_{\mathrm{PE}} = N - G), \qquad SS_{\mathrm{LOF}} = SS_E - SS_{\mathrm{PE}} \quad (df_{\mathrm{LOF}} = G - p). \tag{S7.3}
# $$
#
# Why does an omitted odd cubic term $+6.5 T^3$ trigger $F_{\mathrm{LOF}} = (SS_{\mathrm{LOF}} / df_{\mathrm{LOF}}) / (SS_{\mathrm{PE}} / df_{\mathrm{PE}})$ so cleanly on a rotatable CCD? First, at all $6$ replicated center runs, $T = 0 \implies 6.5 T^3 = 0$, so $SS_{\mathrm{PE}}$ remains a completely **uncontaminated** estimate of pure measurement variance $\sigma^2$. Second, across the five distinct temperature levels $T \in \{-1.682, -1, 0, +1, +1.682\}$, $T^3$ is orthogonal to even columns $(1, T^2, S^2, A^2)$ and cannot be matched simultaneously at $\pm 1$ ( where $T^3 = T$ ) and $\pm 1.682$ ( where $T^3 = 2.828 T$ ) by any linear slope $\beta_T T$: the linear compromise leaves an alternating S-shaped cubic discrepancy across $(-1.682, -1, 0, +1, +1.682)$ that pours directly into $SS_{\mathrm{LOF}}$.

# %%
def lack_of_fit_from_scratch(X: np.ndarray, y: np.ndarray, order: int = 2) -> dict:
    """Partition OLS residual SS into Pure Error (within-site) and Lack of Fit (between-site)."""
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

# Inject strong cubic asymmetry +6.5 * T^3 into synthetic viscosity_surface realizations
g_cub = R(77)
y_quad_true = np.array([models.viscosity_surface(x, g_cub) for x in Xv])
y_cubic = y_quad_true + 6.5 * (Xv[:, 0] ** 3)
lof_quad = lack_of_fit_from_scratch(Xv, y_quad_true)
lof_cubic = lack_of_fit_from_scratch(Xv, y_cubic)
assert lof_cubic["p"] < 0.01, f"Cubic misspecification must trigger Lack of Fit p < 0.01, got {lof_cubic['p']:.4f}"

print(
    f"Quadratic truth LOF: F = {lof_quad['F']:.3f} (p = {lof_quad['p']:.3f}); "
    f"with +6.5 T^3 cubic term: F = {lof_cubic['F']:.2f} (p = {lof_cubic['p']:.4e})"
)

r_line = np.linspace(0.0, 1.75, 70)
axis_pts = np.column_stack([r_line, np.zeros_like(r_line), np.zeros_like(r_line)])
diag_pts = np.column_stack([r_line / np.sqrt(3.0)] * 3)

fig, axes = figure(1, 2, width=7.8, height=3.4)

ax0 = axes[0]
ax0.plot(r_line, rsm.prediction_variance(X_rot3, terms3, axis_pts), "-", color=COLORS["cobalt"], lw=1.8, label="Rotatable (any direction)")
ax0.plot(r_line, rsm.prediction_variance(X_face3, terms3, axis_pts), "--", color=COLORS["crimson"], lw=1.7, label="Face-centered (coordinate axis)")
ax0.plot(r_line, rsm.prediction_variance(X_face3, terms3, diag_pts), "-.", color=COLORS["plum"], lw=1.6, label="Face-centered (cube diagonal)")
ax0.set_ylim(0.0, 44.0)
ax0.set_xlabel(r"Radial distance $\rho = \|\mathbf{x}\|_2$")
ax0.set_ylabel("Scaled prediction variance SPV")
ax0.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax0, "(a)", "Directional SPV: rotatable vs face CCD")

ax1 = axes[1]
res_quad = rsm.second_order_fit(Xv, y_quad_true)["resid"]
res_cub = rsm.second_order_fit(Xv, y_cubic)["resid"]
ax1.axhline(0.0, ls="--", color=COLORS["muted"], lw=1.1)
ax1.scatter(
    Xv[:, 0],
    res_quad,
    marker="o",
    s=28,
    color=COLORS["cobalt"],
    alpha=0.8,
    label=rf"Quadratic truth ($p_{{\mathrm{{LOF}}}} = {lof_quad['p']:.2f}$)",
)
ax1.scatter(
    Xv[:, 0],
    res_cub,
    marker="s",
    s=30,
    color=COLORS["crimson"],
    alpha=0.85,
    label=rf"$+6.5\,T^3$ cubic ($p_{{\mathrm{{LOF}}}} = {lof_cubic['p']:.1e}$)",
)
ax1.set_ylim(-14.0, 17.5)
ax1.set_xlabel(r"Coded melt temperature $T$")
ax1.set_ylabel(r"Quadratic-fit residual ($\mathrm{mPa\cdot s}$)")
ax1.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax1, "(b)", "S-shaped cubic Lack-of-Fit signature")

show_figure(fig, "sol07_ccd_variance_and_lof")

# %% [markdown]
# ### Walkthrough of Printed Results and Two-Panel Figure Guide
#
# - **Lack-of-Fit test sensitivity:** On the true quadratic viscosity surface, $F_{\mathrm{LOF}}$ yields a large, comfortable `p`-value ( $p > 0.30$ ), confirming model adequacy. Adding $+6.5 T^3$ leaves pure error $SS_{\mathrm{PE}}$ untouched while multiplying $F_{\mathrm{LOF}}$ past $20$ ( $p < 10^{-3}$ ), immediately alerting the analyst to transform viscosity ( e.g. $\ln \eta$ ) or narrow the temperature window.
# - **Figure Panel (a) (`sol07_ccd_variance_and_lof`, left):** Visualizes Exercise 2 continuously across $\rho \in [0, 1.75]$. The rotatable CCD ( solid cobalt ) gives identical SPV in every direction; the face-centered CCD stays well-behaved out to $\rho = \sqrt{3}$ along the corner-supported cube diagonal ( dash-dot plum ), yet shoots past $\operatorname{SPV} = 40$ along the coordinate axis ( dashed crimson ) once $\rho$ exceeds the face boundary $1.0$.
# - **Figure Panel (b) (`sol07_ccd_variance_and_lof`, right):** Contrasts the unstructured random scatter of residuals under quadratic truth ( cobalt circles ) against the unmistakable S-shaped residual wave across $T \in \{-1.682, -1, 0, +1, +1.682\}$ when $+6.5 T^3$ is omitted ( crimson squares: negative at $-1.682$, positive at $-1.0$, clustered near zero at $0$, negative at $+1.0$, positive at $+1.682$ ). Whenever you encounter a significant Lack-of-Fit F-test in practice, plot ordinary residuals against each individual coded factor $x_j$ just like Panel (b) to diagnose which physical variable carries the unmodeled higher-order nonlinearity.
