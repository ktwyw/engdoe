# %% [markdown]
# # 07 · Central Composite Designs and the Second-Order Response-Surface Model
#
# Once sequential climbing brings a process into the neighborhood of an optimum, linear slopes flatten and the center-point test of Chapter 06 flags significant quadratic curvature. No two-level design—even with center runs—can separate the individual pure-quadratic curvatures $\beta_{11}, \dots, \beta_{kk}$, because every two-level column squares to the same vector $(1, \dots, 1, 0, \dots, 0)^\top$. Fitting a full second-order Taylor surface requires at least three distinct levels per factor, yet jumping immediately to a full $3^k$ factorial escalates run counts from $9$ ( $k = 2$ ) to $27$ ( $k = 3$ ), $81$ ( $k = 4$ ), and $243$ ( $k = 5$ ).
#
# Box & Wilson (1951) solved this scaling bottleneck by inventing the **Central Composite Design (CCD)**: instead of discarding the existing $2^k$ ( or Resolution V $2^{k-q} _{\mathrm{V}}$ ) factorial and its center runs, one simply appends $2k$ axial ( "star" ) runs placed along the coordinate axes at distance $\pm\alpha$ from the center. Choosing $\alpha$ lets the engineer tailor the geometry of prediction variance—making variance strictly isotropic on spheres ( rotatability ), making centered quadratic columns mutually orthogonal, or keeping every experimental run inside rigid equipment bounds ( face-centered ).
#
# **Prerequisites:** [Chapter 01](../notebooks/01_two_level_factorials.ipynb) (two-level factorials) and [Chapter 06](../notebooks/06_centre_points_and_steepest_ascent.ipynb) (center points, pure error, and curvature detection).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** the full $p = (k+1)(k+2)/2$ second-order polynomial model in scalar and matrix-quadratic forms, keeping exact track of the off-diagonal half-factor $B_{ij} = \beta_{ij} / 2$.
# 2. **Derive** Box & Hunter's fourth-moment rotatability condition $\alpha_{\mathrm{rot}} = n_F^{1/4}$, the orthogonal-quadratic condition $\alpha_{\mathrm{orth}}$, and the algebraic singularity or ill-conditioning caused when center runs are omitted ( $n_C = 0$ ).
# 3. **Implement** polynomial model-matrix construction, exact Lack-of-Fit versus Pure-Error ANOVA partitioning, and hat-matrix leave-one-out $\mathrm{PRESS}$ and $R_{\mathrm{pred}}^2$ diagnostics from scratch in NumPy.
# 4. **Analyze** both a concave yield maximum on Montgomery's chemical reactor benchmark (`models.montgomery_chemical_ccd`) and a three-factor polymer melt viscosity saddle (`viscosity_ccd.csv`).
#
# ### Engineering Context
#
# Two contrasting second-order datasets illustrate how quadratic surfaces behave near stationary regions:
#
# - **Batch chemical conversion yield (`models.montgomery_chemical_ccd`, Tier 3 published textbook benchmark, Montgomery 2017 Example 11.2):** After climbing into the high-yield zone of a batch chemical reaction, engineers run a 13-run rotatable CCD ( $n_F = 4$, $2k = 4$ axial runs at $\alpha = 1.414$, $n_C = 5$ center runs ) varying reaction time $u_1$ around $u_{1,0} = 85.0\ \mathrm{min}$ ( $\Delta u_1 = 5.0\ \mathrm{min}$ ) and reaction temperature $u_2$ around $u_{2,0} = 175.0\ \mathrm{^\circ C}$ ( $\Delta u_2 = 5.0\ \mathrm{^\circ C}$ ), measuring isolated product yield $y$ in $\mathrm{wt\%}$.
# - **Polymer melt viscosity (`viscosity_ccd.csv`, Tier 2 synthetic recovery dataset):** A 20-run three-factor rotatable CCD ( $n_F = 8$, $2k = 6$ axial runs at $\alpha = 1.682$, $n_C = 6$ center runs ) varies melt temperature $x_1$, extruder shear rate $x_2$, and rheology-modifier additive loading $x_3$ while measuring dynamic melt viscosity $y$ in $\mathrm{mPa \cdot s}$. Unlike the concave reactor peak, competing thermal thinning and shear-induced structuring generate an indefinite Hessian ( a saddle surface ).

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Taylor Second-Order Surface and the Symmetric Hessian Convention
#
# In coded coordinates $x_j = (u_j - u_{j,0}) / \Delta u_j$ around the local operating center $\mathbf{u} _0$, expanding a smooth physical response $g(\mathbf{x})$ to second order yields a linear regression model in $p = 1 + k + \binom{k}{2} + k = (k + 1)(k + 2)/2$ parameters:
#
# $$
# y(\mathbf{x}) = \beta_0 + \sum_{j=1}^k \beta_j x_j + \sum_{1 \le i < j \le k} \beta_{ij} x_i x_j + \sum_{j=1}^k \beta_{jj} x_j^2 + \varepsilon = \beta_0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x} + \varepsilon, \tag{7.1}
# $$
#
# where $\varepsilon \sim \mathcal{N}(0, \sigma^2)$, $\mathbf{b} = (\beta_1, \dots, \beta_k)^\top$, and $\mathbf{B} \in \mathbb{R}^{k \times k}$ is symmetric. Expanding the quadratic form $\mathbf{x}^\top \mathbf{B}\mathbf{x} = \sum_{j=1}^k B_{jj}x_j^2 + 2\sum_{i < j} B_{ij}x_i x_j$ and matching term-by-term against Equation (7.1) establishes the **mandatory factor-of-one-half convention** on off-diagonal entries:
#
# $$
# B_{jj} = \beta_{jj} \quad (j = 1, \dots, k), \qquad B_{ij} = B_{ji} = \frac{1}{2}\beta_{ij} \quad (1 \le i < j \le k), \qquad \nabla_{\mathbf{x}}\mathbb{E}[y(\mathbf{x})] = \mathbf{b} + 2\mathbf{B}\mathbf{x}. \tag{7.2}
# $$
#
# Forgetting to halve $\beta_{ij}$ when assembling $\mathbf{B}$ doubles every off-diagonal Hessian term and misplaces the stationary point in Chapter 09.
#
# ### CCD Moment Structure, Rotatability, Orthogonality, and Center-Run Necessity
#
# A Central Composite Design stacks three point sets into an $N \times k$ matrix $\mathbf{X}$ with $N = n_F + 2k + n_C$:
#
# 1. $n_F$ two-level factorial corners ( full $2^k$ or a Resolution V fraction $2^{k-q} _{\mathrm{V}}$ so no main effect or two-factor interaction is aliased with another ) at radius $\sqrt{k}$;
# 2. $2k$ axial points $( \pm\alpha, 0, \dots, 0 )$, $\dots$, $( 0, \dots, 0, \pm\alpha )$ at radius $\alpha > 0$; and
# 3. $n_C$ replicated center runs at $(0, \dots, 0)$ at radius $0$.
#
# By sign symmetry of the factorial ( Resolution $\ge \mathrm{V}$ ) and axial blocks, all odd design moments up to fourth order vanish ( $\sum_u x_{ui} = \sum_u x_{ui}^3 = \sum_u x_{ui}^2 x_{uj} = \sum_u x_{ui}x_{uj}x_{ul}x_{um} = 0$ ). The non-vanishing even moments are $\sum_{u=1}^N x_{ui}^2 = n_F + 2\alpha^2$, $\sum_{u=1}^N x_{ui}^4 = n_F + 2\alpha^4$, and $\sum_{u=1}^N x_{ui}^2 x_{uj}^2 = n_F$ ( $i \neq j$ ).
#
# - **Rotatability (Box & Hunter 1957):** A design is *rotatable* when the prediction variance $\operatorname{Var}[\hat{y}(\mathbf{x})] = \sigma^2 \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ depends only on Euclidean distance $\rho = \lVert \mathbf{x} \rVert_2$ and is invariant under orthogonal rotations $\mathbf{x} \mapsto \mathbf{Q}\mathbf{x}$. Matching the moment matrix of $\mathbf{f}(\mathbf{Q}\mathbf{x})$ to that of a spherical distribution requires the pure fourth moment to equal three times the mixed fourth moment:
#
# $$
# \sum_{u=1}^N x_{ui}^4 = 3\sum_{u=1}^N x_{ui}^2 x_{uj}^2 \iff n_F + 2\alpha^4 = 3 n_F \iff \alpha_{\mathrm{rot}} = n_F^{1/4}. \tag{7.3}
# $$
#
# - **Orthogonal quadratic coding and face-centered bounds:** Mean-centered pure-quadratic columns $\tilde{q} _{ui} = x_{ui}^2 - (n_F + 2\alpha^2)/N$ become mutually orthogonal when $\sum_{u=1}^N \tilde{q} _{ui}\tilde{q} _{uj} = n_F - (n_F + 2\alpha^2)^2 / N = 0$. When physical limits prevent exceeding $x_j \in [-1, +1]$, setting $\alpha_{\mathrm{face}} = 1$ places axial points on the cube faces:
#
# $$
# \alpha_{\mathrm{orth}} = \sqrt{\frac{\sqrt{N n_F} - n_F}{2}}, \qquad \alpha_{\mathrm{face}} = 1.0. \tag{7.4}
# $$
#
# - **Why zero center runs break pure-quadratic identifiability:** Evaluate the squared radial column $\sum_{j=1}^k x_{uj}^2$ on every run of a $k = 2$ rotatable CCD ( $n_F = 4$, $\alpha = 4^{1/4} = \sqrt{2}$ ). Every corner $(\pm 1, \pm 1)$ has $x_{u1}^2 + x_{u2}^2 = 2$, and every axial run $(\pm\sqrt{2}, 0)$ or $(0, \pm\sqrt{2})$ also has $x_{u1}^2 + x_{u2}^2 = 2$. When $n_C = 0$, every row lies on the circle $\rho = \sqrt{2}$, so $\mathbf{x} _1^2 + \mathbf{x} _2^2 = 2\mathbf{1} _8$ identically: the $8 \times 6$ polynomial matrix $\mathbf{M}$ drops to rank $5$ and $(\mathbf{M}^\top \mathbf{M})$ is *strictly singular*. Even for $k \ge 3$ where $k \neq \sqrt{2^k}$ ( e.g. $k = 3$: corners at $\rho^2 = 3$, axials at $\rho^2 = \sqrt{8} \approx 2.828$ ), omitting center runs leaves $\sum_j \mathbf{x} _j^2$ nearly collinear with $\mathbf{1} _N$, inflating $\operatorname{Var}(\hat{\beta} _0)$ at the origin by orders of magnitude. Appending $n_C = 3$ to $6$ center runs at $\rho^2 = 0$ anchors the intercept, flattens prediction variance across $\rho \le 1$ ( uniform precision ), and supplies pure error.
#
# ### Lack-of-Fit Partitioning and Leave-One-Out PRESS
#
# When $N$ runs cover $G < N$ distinct factor settings with group sizes $n_g$ ( $\sum_{g=1}^G n_g = N$ ), the residual sum of squares $SS_E = \lVert \mathbf{y} - \hat{\mathbf{y}} \rVert_2^2$ on $N - p$ degrees of freedom splits orthogonally into model-free *Pure Error* $SS_{\mathrm{PE}}$ ( $N - G$ df ) and *Lack of Fit* $SS_{\mathrm{LOF}} = SS_E - SS_{\mathrm{PE}}$ ( $G - p$ df ):
#
# $$
# SS_{\mathrm{PE}} = \sum_{g=1}^G \sum_{m=1}^{n_g} (y_{gm} - \bar{y}_g)^2, \quad F_{\mathrm{LOF}} = \frac{SS_{\mathrm{LOF}} / (G - p)}{SS_{\mathrm{PE}} / (N - G)} \sim F_{G - p, N - G}. \tag{7.5}
# $$
#
# To guard against overfitting when $p$ approaches $N$, the Sherman-Morrison-Woodbury identity gives the exact leave-one-out prediction error $y_u - \hat{y} _{u,(-u)} = e_u / (1 - h_{uu})$ from a single OLS fit using hat-matrix leverages $h_{uu} = [\mathbf{M}(\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{M}^\top] _{uu}$, defining Allen's (1974) Prediction Error Sum of Squares ( PRESS ) and predictive $R_{\mathrm{pred}}^2$:
#
# $$
# \mathrm{PRESS} = \sum_{u=1}^N \left(\frac{e_u}{1 - h_{uu}}\right)^2, \qquad R_{\mathrm{pred}}^2 = 1 - \frac{\mathrm{PRESS}}{\sum_{u=1}^N (y_u - \bar{y})^2}. \tag{7.6}
# $$
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $x_j, \alpha$ | Coded factor coordinate and axial star distance | Dimensionless; $\alpha \in \{1, n_F^{1/4}, \alpha_{\mathrm{orth}}\}$ |
# | $p$ | Second-order parameter count $(k+1)(k+2)/2$ | Positive integer ( $6$ for $k=2$; $10$ for $k=3$ ) |
# | $\beta_0, \mathbf{b}, \mathbf{B}$ | Intercept, linear slope vector, and symmetric quadratic matrix | Response units; $B_{ij} = \beta_{ij}/2$ for $i \neq j$ |
# | $\mathbf{M}, \mathbf{f}(\mathbf{x})$ | Design model matrix ( $N \times p$ ) and polynomial basis vector | Dimensionless monomials |
# | $G, SS_{\mathrm{PE}}, SS_{\mathrm{LOF}}$ | Distinct design sites, pure-error SS, and lack-of-fit SS | Integer; squared response units |
# | $h_{uu}, \mathrm{PRESS}, R_{\mathrm{pred}}^2$ | Leverage of run $u$, LOO error sum of squares, and predictive $R^2$ | $h_{uu} \in (0, 1)$; squared units; $(-\infty, 1]$ |
#
# ### Worked Arithmetic Example: Axial Distances and Pure-Error SS for k = 2
#
# For Montgomery's $k = 2$ reactor CCD with $n_F = 4$, $2k = 4$ axial runs, and $n_C = 5$ center runs ( $N = 13$, $G = 9$ distinct sites, $p = 6$ parameters ):
#
# - **Axial distances:** Equation (7.3) gives $\alpha_{\mathrm{rot}} = 4^{1/4} = \sqrt{2} \approx 1.4142$, checking fourth moments $\sum x_1^4 = 4(1)^4 + 2(\sqrt{2})^4 + 0 = 4 + 8 = 12 = 3(4) = 3\sum x_1^2 x_2^2$. Equation (7.4) gives $\alpha_{\mathrm{orth}} = \sqrt{(\sqrt{13 \times 4} - 4)/2} = \sqrt{(7.2111 - 4)/2} = 1.2671$.
# - **Pure-error variance:** The five center replicates record $\{79.9, 80.3, 80.0, 79.7, 79.8\}\ \mathrm{wt\%}$ with mean $\bar{y} _C = 79.94\ \mathrm{wt\%}$. Summing squared deviations gives $SS_{\mathrm{PE}} = (-0.04)^2 + (0.36)^2 + (0.06)^2 + (-0.24)^2 + (-0.14)^2 = 0.0016 + 0.1296 + 0.0036 + 0.0576 + 0.0196 = 0.2120\ \mathrm{wt\%^2}$ on $N - G = 4$ df, or $MS_{\mathrm{PE}} = 0.2120 / 4 = 0.0530\ \mathrm{wt\%^2}$ ( $\hat{\sigma} _{\mathrm{pure}} = 0.230\ \mathrm{wt\%}$ ), leaving $G - p = 9 - 6 = 3$ degrees of freedom to test quadratic Lack of Fit.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before calling `rsm.second_order_fit`, we construct the six-column $k = 2$ polynomial matrix, SVD OLS solver, leverage-based $\mathrm{PRESS}$ formula, and Lack-of-Fit decomposition from scratch in NumPy, verifying exact agreement with `engdoe` on Montgomery's reactor dataset and demonstrating the exact rank-5 singularity of the $n_C = 0$ equiradial CCD.

# %%
from engdoe import datasets, factorial as fa, linmod, models, rsm, special as sf


def fit_second_order_2d_scratch(X: np.ndarray, y: np.ndarray) -> dict:
    """Transparent k = 2 second-order OLS, PRESS, and Lack-of-Fit decomposition."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    M = np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] * X[:, 1], X[:, 0] ** 2, X[:, 1] ** 2])
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    coef = Vt.T @ ((U.T @ y) / s)
    resid = y - M @ coef
    hat = np.sum(U * U, axis=1)
    rss = float(resid @ resid)
    tss = float(np.sum((y - y.mean()) ** 2))
    press = float(np.sum((resid / (1.0 - hat)) ** 2))

    _, inv = np.unique(np.round(X, 8), axis=0, return_inverse=True)
    ss_pe, df_pe = 0.0, 0
    for grp in np.unique(inv):
        yg = y[inv == grp]
        if len(yg) > 1:
            ss_pe += float(np.sum((yg - yg.mean()) ** 2))
            df_pe += len(yg) - 1
    df_resid = len(y) - M.shape[1]
    df_lof = df_resid - df_pe
    ss_lof = rss - ss_pe
    f_lof = (ss_lof / df_lof) / (ss_pe / df_pe)
    return {
        "coef": coef,
        "rss": rss,
        "press": press,
        "r2_pred": 1.0 - press / tss,
        "ss_pe": ss_pe,
        "ss_lof": ss_lof,
        "F_lof": f_lof,
        "p_lof": float(sf.f_sf(f_lof, df_lof, df_pe)),
    }


mc = models.montgomery_chemical_ccd()
s_fit = fit_second_order_2d_scratch(mc["X"], mc["y"])
p_fit = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])

assert np.allclose(s_fit["coef"], p_fit["coef"], atol=1e-13)
assert np.isclose(s_fit["ss_pe"], 0.2120, atol=1e-12), "Pure-error SS must match hand-computed 0.2120 wt%^2"
assert np.isclose(s_fit["press"], p_fit["press"], rtol=1e-13)
assert np.isclose(s_fit["F_lof"], p_fit["anova"]["lack_of_fit"]["F"], rtol=1e-13)

# Verify orthogonal alpha formula and exact rank drop (5 < 6) when n_C = 0 on exact rotatable k = 2 CCD
ccd_orth = rsm.central_composite(2, "orthogonal", n_center=5)
assert np.isclose(ccd_orth["alpha"], np.sqrt((np.sqrt(13.0 * 4.0) - 4.0) / 2.0), atol=1e-14)
X_nc0 = rsm.central_composite(2, "rotatable", n_center=0)["X"]
M_nc0 = linmod.polynomial_matrix(X_nc0, linmod.polynomial_terms(2, 2))
assert np.linalg.matrix_rank(M_nc0) == 5, "Equiradial k=2 rotatable CCD with n_C=0 must have rank 5 < 6"

# Verify off-diagonal B_12 = beta_12 / 2 convention
b0_mc, b_mc, B_mc = rsm.coefficient_matrices(p_fit)
assert np.isclose(B_mc[0, 1], 0.5 * p_fit["coef"][3], atol=1e-15)

table(
    [(nm, c, se, t_v, pv) for nm, c, se, t_v, pv in zip(p_fit["names"], p_fit["coef"], p_fit["se"], p_fit["t"], p_fit["p"])],
    ["Model term", "Coefficient [wt%]", "SE [wt%]", "t-ratio [-]", "p-value [-]"],
    fmt="%.4f",
)
print(
    f"R^2 = {p_fit['r2']:.4f}, R^2_adj = {p_fit['adj_r2']:.4f}, R^2_pred = {p_fit['r2_pred']:.4f}, "
    f"PRESS = {p_fit['press']:.4f} wt%^2; Lack-of-Fit F = {s_fit['F_lof']:.3f} (p = {s_fit['p_lof']:.3f})"
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > 1. **Rounded axial coordinates vs. exact equiradial singularity:** In `models.montgomery_chemical_ccd()`, the published textbook coordinates round $\sqrt{2}$ to `1.414`, so on axial runs $x_{u1}^2 + x_{u2}^2 = 1.414^2 = 1.999396$ rather than $2.000000$. Dropping center runs on rounded data hides an exact mathematical singularity behind a condition number exceeding $10^4$, inflating $\mathrm{SE}(\hat{\beta} _0)$ by more than a thousand-fold. Never run an equiradial CCD without center points.
# > 2. **Off-diagonal Hessian half-factor:** Regression tables report $\hat{\beta} _{12} = +0.2500\ \mathrm{wt\%}$, whereas the symmetric Hessian representation $\mathbf{x}^\top \mathbf{B}\mathbf{x}$ splits that cross-term into $B_{12} = B_{21} = +0.1250\ \mathrm{wt\%}$. Always extract $(\hat{\beta} _0, \hat{\mathbf{b}}, \hat{\mathbf{B}})$ via `rsm.coefficient_matrices` rather than placing raw regression coefficients directly off the diagonal.
# > 3. **High-leverage axial points and cross-validated fit:** In a $k = 3$ rotatable CCD ( $N = 20, p = 10$ ), each axial and corner run carries leverage $h_{uu} \approx 0.60$ to $0.67$, meaning $(1 - h_{uu})^{-2} \approx 6$ to $9$ in Equation (7.6). Ordinary $R^2$ can exceed $0.90$ while $R_{\mathrm{pred}}^2$ drops precipitously if a single outer point suffers an execution error—always inspect $R_{\mathrm{pred}}^2$ alongside $F_{\mathrm{LOF}}$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Concave Reactor Yield Surface and Isotropic Prediction Error (`montgomery_chemical_ccd`)
#
# Let us print the complete Lack-of-Fit ANOVA table for Montgomery's reactor CCD, map the fitted yield contours and standard error of the fitted mean $\mathrm{SE}[\hat{y}(\mathbf{u})]$ back into natural physical coordinates ( $u_1 = 85 + 5x_1\ \mathrm{min}$, $u_2 = 175 + 5x_2\ \mathrm{^\circ C}$ ), and overlay the stationary maximum computed via `rsm.canonical_analysis`.

# %%
print(linmod.anova_table(p_fit["anova"]))
ca_mc = rsm.canonical_analysis(p_fit)
u_stat = np.array([85.0, 175.0]) + 5.0 * ca_mc["stationary_point"]
assert ca_mc["nature"] == "maximum"
assert np.allclose(ca_mc["stationary_point"], [0.389, 0.306], atol=2e-3)

x1_lin = np.linspace(-1.65, 1.65, 80)
x2_lin = np.linspace(-1.65, 1.65, 80)
X1g, X2g = np.meshgrid(x1_lin, x2_lin)
U1g, U2g = 85.0 + 5.0 * X1g, 175.0 + 5.0 * X2g
grid_coded = np.column_stack([X1g.ravel(), X2g.ravel()])
pred_mc = linmod.predict(p_fit, linmod.polynomial_matrix(grid_coded, p_fit["terms"]))

U_pts = np.array([85.0, 175.0]) + 5.0 * mc["X"]
theta = np.linspace(0.0, 2.0 * np.pi, 180)
r_star = 5.0 * np.sqrt(2.0)

fig, axes = figure(1, 2, width=7.6, height=3.4)

ax0 = axes[0]
cf0 = ax0.contourf(U1g, U2g, pred_mc["mean"].reshape(X1g.shape), levels=15, cmap=JOSEY_CMAP)
cs0 = ax0.contour(U1g, U2g, pred_mc["mean"].reshape(X1g.shape), levels=8, colors=COLORS["ink"], linewidths=0.55, alpha=0.6)
ax0.clabel(cs0, fmt="%.1f", fontsize=7.3)
ax0.plot(85.0 + r_star * np.cos(theta), 175.0 + r_star * np.sin(theta), ":", color=COLORS["ink"], lw=1.1)
ax0.scatter(U_pts[:4, 0], U_pts[:4, 1], marker="s", s=34, color=COLORS["cobalt"], zorder=5, label="2^2 corners")
ax0.scatter(U_pts[4:8, 0], U_pts[4:8, 1], marker="D", s=34, color=COLORS["plum"], zorder=5, label="Axial (+-1.414)")
ax0.scatter([85.0], [175.0], marker="o", s=44, color=COLORS["ink"], zorder=5, label="Center (n_C = 5)")
ax0.scatter([u_stat[0]], [u_stat[1]], marker="*", s=115, color=COLORS["carmine"], edgecolor="white", linewidth=0.7, zorder=6, label="Optimum")
ax0.set_aspect("equal")
panel_label(ax0, "(a)", "Fitted reactor yield surface")
ax0.set_xlabel("Reaction time u1 [min]")
ax0.set_ylabel("Reaction temperature u2 [deg C]")
ax0.legend(loc="lower left", fontsize=7.1)
cb0 = fig.colorbar(cf0, ax=ax0, shrink=0.86, pad=0.02)
cb0.set_label("Predicted yield [wt%]")

ax1 = axes[1]
se_map = pred_mc["se_mean"].reshape(X1g.shape)
cf1 = ax1.contourf(U1g, U2g, se_map, levels=15, cmap=JOSEY_CMAP)
cs1 = ax1.contour(U1g, U2g, se_map, levels=[0.11, 0.13, 0.16, 0.22, 0.30], colors=COLORS["ink"], linewidths=0.55, alpha=0.65)
ax1.clabel(cs1, fmt="%.2f", fontsize=7.3)
ax1.plot(85.0 + r_star * np.cos(theta), 175.0 + r_star * np.sin(theta), ":", color=COLORS["ink"], lw=1.1, label="Design radius alpha")
ax1.scatter(U_pts[:, 0], U_pts[:, 1], s=18, color=COLORS["ink"], zorder=5)
ax1.set_aspect("equal")
panel_label(ax1, "(b)", "Rotatable SE[y_hat] map")
ax1.set_xlabel("Reaction time u1 [min]")
ax1.set_ylabel("Reaction temperature u2 [deg C]")
ax1.legend(loc="lower left", fontsize=7.3)
cb1 = fig.colorbar(cf1, ax=ax1, shrink=0.86, pad=0.02)
cb1.set_label("SE of fitted mean [wt%]")

show_figure(fig, "ch07_montgomery_ccd_surface")

# %% [markdown]
# ### Three-Factor Polymer Melt Viscosity CCD: Saddle Geometry and PRESS Cross-Validation
#
# Not every second-order fit encloses an interior peak. Next we fit the 10-parameter quadratic surface to the 20-run rotatable CCD in `viscosity_ccd.csv` ( $k = 3$, $\alpha = 8^{1/4} \approx 1.682$, $n_C = 6$ ) and inspect both its ANOVA lack-of-fit test and leave-one-out predictions $\hat{y} _{u,(-u)} = y_u - e_u / (1 - h_{uu})$ across factorial, axial, and center points.

# %%
vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
Xv = vc[["temperature", "shear", "additive"]].to_numpy(dtype=float)
yv = vc["viscosity"].to_numpy(dtype=float)
fit_v = rsm.second_order_fit(Xv, yv, ["T", "S", "A"])
ca_v = rsm.canonical_analysis(fit_v)

assert ca_v["nature"] == "saddle", "Polymer viscosity CCD must classify as an indefinite saddle surface"
assert fit_v["anova"]["lack_of_fit"]["p"] > 0.10, "Quadratic model should show adequate lack-of-fit p > 0.10"
assert fit_v["r2_pred"] > 0.75, f"Expected predictive R^2 > 0.75 on viscosity CCD, got {fit_v['r2_pred']:.3f}"

table(
    [(nm, c, se, pv) for nm, c, se, pv in zip(fit_v["names"], fit_v["coef"], fit_v["se"], fit_v["p"])],
    ["Viscosity term", "Coefficient [mPa s]", "SE [mPa s]", "p-value [-]"],
    fmt="%.3f",
)
print(linmod.anova_table(fit_v["anova"]))
print(
    f"Viscosity R^2 = {fit_v['r2']:.4f}, R^2_pred = {fit_v['r2_pred']:.4f}; "
    f"canonical eigenvalues = {ca_v['eigenvalues'].round(3)} -> {ca_v['nature']}"
)

# Slice at additive x3 = 0 and LOO cross-validation parity
t_lin = np.linspace(-1.75, 1.75, 80)
Tg, Sg = np.meshgrid(t_lin, t_lin)
grid_v = np.column_stack([Tg.ravel(), Sg.ravel(), np.zeros(Tg.size)])
z_visc = (linmod.polynomial_matrix(grid_v, fit_v["terms"]) @ fit_v["coef"]).reshape(Tg.shape)
y_loo = yv - fit_v["resid"] / (1.0 - fit_v["hat"])

fig, axes = figure(1, 2, width=7.6, height=3.4)

ax0 = axes[0]
cfv = ax0.contourf(Tg, Sg, z_visc, levels=16, cmap=JOSEY_CMAP)
csv = ax0.contour(Tg, Sg, z_visc, levels=9, colors=COLORS["ink"], linewidths=0.55, alpha=0.6)
ax0.clabel(csv, fmt="%.0f", fontsize=7.3)
in_plane = np.isclose(Xv[:, 2], 0.0)
ax0.scatter(Xv[in_plane, 0], Xv[in_plane, 1], color=COLORS["ink"], s=26, zorder=5, label="Runs in A = 0 plane")
ax0.scatter(Xv[~in_plane, 0], Xv[~in_plane, 1], marker="s", facecolors="none", edgecolors=COLORS["cobalt"], s=32, zorder=5, label="Projected A = +-1")
ax0.set_aspect("equal")
panel_label(ax0, "(a)", "Viscosity saddle slice (additive = 0)")
ax0.set_xlabel("Coded melt temperature T [-]")
ax0.set_ylabel("Coded shear rate S [-]")
ax0.legend(loc="lower right", fontsize=7.2)
cbv = fig.colorbar(cfv, ax=ax0, shrink=0.86, pad=0.02)
cbv.set_label("Predicted viscosity [mPa s]")

ax1 = axes[1]
lims = [float(min(yv.min(), y_loo.min())) - 4.0, float(max(yv.max(), y_loo.max())) + 4.0]
ax1.plot(lims, lims, "--", color=COLORS["muted"], lw=1.2, label="1:1 parity")
ax1.scatter(yv[:8], y_loo[:8], marker="s", s=32, color=COLORS["cobalt"], zorder=4, label="Factorial LOO (h = 0.67)")
ax1.scatter(yv[8:14], y_loo[8:14], marker="D", s=32, color=COLORS["crimson"], zorder=5, label="Axial LOO (h = 0.61)")
ax1.scatter(yv[14:], y_loo[14:], marker="o", s=32, color=COLORS["cerulean"], zorder=4, label="Center LOO (h = 0.17)")
panel_label(ax1, "(b)", f"LOO parity (R2_pred = {fit_v['r2_pred']:.3f})")
ax1.set_xlim(lims)
ax1.set_ylim(lims)
ax1.set_aspect("equal")
ax1.set_xlabel("Measured viscosity [mPa s]")
ax1.set_ylabel("Leave-one-out predicted [mPa s]")
ax1.legend(loc="upper left", fontsize=7.2)

show_figure(fig, "ch07_viscosity_saddle_and_diagnostics")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch07_montgomery_ccd_surface`, left, Tier 3 textbook benchmark on `montgomery_chemical_ccd`):**
#   Elliptical yield contours enclose a clean interior maximum ( carmine star ) at $u_1^{\ast} = 86.95\ \mathrm{min}$ and $u_2^{\ast} = 176.53\ \mathrm{^\circ C}$ ( coded $(0.389, 0.306)$ ) with predicted yield $80.21\ \mathrm{wt\%}$, well inside the dotted circle of radius $\alpha = \sqrt{2}$ ( $7.07\ \mathrm{min}$ and $7.07\ \mathrm{^\circ C}$ ) carrying all eight non-center runs.
# - **Figure 1b (`ch07_montgomery_ccd_surface`, right):**
#   Contours of $\mathrm{SE}[\hat{y}(\mathbf{u})]$ form exact concentric circles centered at $(85\ \mathrm{min}, 175\ \mathrm{^\circ C})$, visualizing Box & Hunter rotatability. Notice how the five center runs hold $\mathrm{SE}[\hat{y}]$ essentially flat near $0.11\ \mathrm{wt\%}$ from the center out to radius $\rho = 1.0$, before standard error climbs steeply beyond the $\alpha = \sqrt{2}$ star perimeter—illustrating why second-order polynomials must never be extrapolated far outside their design sphere.
# - **Figure 2a (`ch07_viscosity_saddle_and_diagnostics`, left, Tier 2 synthetic recovery on `viscosity_ccd.csv`):**
#   Because temperature has negative pure-quadratic curvature ( $\hat{\beta} _{TT} = -6.09\ \mathrm{mPa \cdot s}$ ) while shear rate has positive pure-quadratic curvature ( $\hat{\beta} _{SS} = +4.49\ \mathrm{mPa \cdot s}$ ), the $(T, S)$ contours form hyperbolic saddle branches: viscosity drops when moving east or west to extreme temperatures, yet climbs when moving north or south to extreme shear settings.
# - **Figure 2b (`ch07_viscosity_saddle_and_diagnostics`, right):**
#   Leave-one-out predictions $\hat{y} _{u,(-u)}$ track the $1:1$ parity line across the full $88$ to $144\ \mathrm{mPa \cdot s}$ dynamic range ( $R^2 = 0.958$, $R_{\mathrm{pred}}^2 = 0.779$, Lack-of-Fit $F = 1.64, p = 0.301$ ), confirming that the saddle is genuine physical behavior rather than cubic model misspecification. Notice that factorial corners ( $h_{uu} = 0.67$ ) and axial stars ( $h_{uu} = 0.61$ ) experience nearly four times higher leverage than center replicates ( $h_{uu} = 0.17$ ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Axial excursion trips safety limit** | Rotatable $\alpha = n_F^{1/4}$ reaches $\pm 1.682$ ( $k=3$ ) or $\pm 2.0$ ( $k=4$ ), exceeding catalyst coking or vessel pressure limits | Compare $u_{j,0} \pm \alpha \Delta u_j$ against equipment trip setpoints prior to execution | Switch to a face-centered CCD ( $\alpha = 1.0$ ) or Box-Behnken design ( Chapter 08 ), or shrink $\Delta u_j$ by $1/\alpha$ |
# | **Omitted center runs** | Equiradial star and corner points make $\sum x_j^2$ constant ( $k=2$ ) or nearly constant ( $k \ge 3$ ) | Singular or huge $\operatorname{Var}(\hat{\beta} _0)$; missing pure-error df for Lack-of-Fit testing | Always include $n_C = 3$ to $6$ genuine center replicates in every CCD |
# | **Significant Lack-of-Fit test** | Operating box is too wide, exposing asymmetric cubic saturation or Arrhenius exponential tails | $p_{\mathrm{LOF}} < 0.05$ accompanied by a wide gap $R^2 - R_{\mathrm{pred}}^2 > 0.20$ | Transform the response ( e.g. $\ln y$ for viscosity or rate constants ) or shrink the box around the region of interest |
# | **Block shift between factorial and star stages** | Factorial runs ran last week; axial runs ran this week on a new raw-material lot without a block indicator | Axial residuals share a common nonzero mean offset relative to factorial residuals | Include Center runs in *both* blocks and fit an explicit block indicator ( orthogonal blocking ) |
#
# ### Key Takeaways
#
# - The second-order Taylor model has $p = (k+1)(k+2)/2$ parameters and symmetric Hessian matrix $\mathbf{B}$ with diagonal $B_{jj} = \beta_{jj}$ and off-diagonal $B_{ij} = \beta_{ij} / 2$.
# - Setting $\alpha = n_F^{1/4}$ equates $\sum x_{ui}^4 = 3\sum x_{ui}^2 x_{uj}^2$, making prediction variance strictly a function of radial distance $\rho = \lVert \mathbf{x} \rVert_2$; setting $\alpha = 1$ sacrifices rotatability to stay inside $[-1, +1]^k$.
# - Replicated center points ( $n_C \in \{3, \dots, 6\}$ ) serve three indispensable roles simultaneously: preventing pure-quadratic collinearity with the intercept, flattening prediction variance near $\mathbf{x} = \mathbf{0}$, and providing pure error for $F_{\mathrm{LOF}}$.
# - Validate every fitted quadratic surface with both $F_{\mathrm{LOF}}$ and leave-one-out $R_{\mathrm{pred}}^2$ before trusting its stationary point or contours.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: For k = 5 factors, a full 2^5 factorial CCD requires 32 + 10 + 6 = 48 runs. How can a half-fraction CCD cut the run count while keeping every second-order parameter unaliased, and how does alpha_rot change?</strong></summary>
#
# Replace the $2^5$ cube with the 16-run Resolution V half-fraction $2^{5-1} _{\mathrm{V}}$ ( generator $E = ABCD$, defining relation $I = ABCDE$ ), reducing total runs from $48$ to $16 + 10 + 6 = 32$ for $p = 21$ parameters. Because Resolution V keeps all main effects and two-factor interactions mutually clear, the full quadratic model remains estimable, and because $n_F$ drops from $32$ to $16$, the rotatable axial distance shrinks from $32^{1/4} = 2.378$ to $16^{1/4} = 2.000$.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Why is the rotatable CCD in k = 4 factors (n_F = 16, alpha = 2.0) practically convenient in plant trials when process limits permit?</strong></summary>
#
# Because $\alpha_{\mathrm{rot}} = 16^{1/4} = 2.0$ is an exact integer, the five coded levels $\{-2, -1, 0, +1, +2\}$ are equally spaced in natural units. If the engineer codes the extreme allowable physical limits at $\pm 2$ ( setting $\Delta u_j = (u_{j,\max} - u_{j,\min})/4$ ), every factorial corner at $\pm 1$ and every axial run at $\pm 2$ sits on round, evenly spaced physical setpoints strictly within equipment bounds.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: What does it mean physically if R^2 = 0.94 on a 15-run second-order fit (p = 10), yet R^2_pred = 0.18?</strong></summary>
#
# With $p = 10$ parameters fitted to $N = 15$ runs, only $5$ residual degrees of freedom remain, and individual boundary points carry high leverage $h_{uu} > 0.75$. High $R^2$ paired with near-zero $R_{\mathrm{pred}}^2$ means the 10-term polynomial is interpolating noise or an isolated high-leverage outlier: removing one boundary point causes its predicted value to swing wildly by $e_u / (1 - h_{uu}) > 4 e_u$. Prune insignificant cross-terms or verify high-leverage runs before using the surface.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Fit the second-order model to the first 8 non-center runs of `models.montgomery_chemical_ccd()` ( omitting the 5 center runs ) and compare against the full 13-run fit. Explain why `mc["X"][:8]` does not throw an exact SVD zero-pivot ( hint: compare $1.414^2$ with $2.0$ ), assert that the intercept standard error $\mathrm{SE}(\hat{\beta} _0)$ inflates above $70\ \mathrm{wt\%}$ ( more than $600\times$ larger than the 13-run value $0.119\ \mathrm{wt\%}$ ), and confirm that pure-error degrees of freedom drop to zero.
# 2. **[Diagnose]** Construct $k = 3$ rotatable ( $\alpha = 8^{1/4}$ ) and face-centered ( $\alpha = 1.0$ ) CCDs with $n_C = 6$ center runs (`N = 20`), and evaluate their scaled prediction variance $\operatorname{SPV}(\mathbf{x}) = N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ via `rsm.prediction_variance` at three diagnostic locations: a cube face $(1, 0, 0)$, the rotatable star radius $(1.6818, 0, 0)$, and a cube corner $(1, 1, 1)$. Assert directional anisotropy on the face-centered CCD: even though $(1, 1, 1)$ sits at larger radius ( $\rho = 1.732$ ) than $(1.6818, 0, 0)$, the face-centered CCD achieves more than $3.5\times$ lower SPV at the supported corner $(1, 1, 1)$ than along the unsupported coordinate axis at $(1.6818, 0, 0)$, where the rotatable CCD achieves more than $5\times$ lower SPV.
# 3. **[Extend]** Write a general Lack-of-Fit decomposition function `lack_of_fit_from_scratch(X, y, order=2)` that groups arbitrarily ordered replicated rows of $\mathbf{X}$, computes $SS_{\mathrm{PE}}$, $df_{\mathrm{PE}}$, $SS_{\mathrm{LOF}}$, $df_{\mathrm{LOF}}$, $F_{\mathrm{LOF}}$, and $p_{\mathrm{LOF}}$ via `engdoe.special.f_sf`, and assert machine-precision agreement ( `rtol=1e-12` ) with `rsm.second_order_fit(...)["anova"]["lack_of_fit"]` on both `models.montgomery_chemical_ccd()` and `viscosity_ccd.csv`. Then add a strong cubic term $+6.5 x_1^3$ to synthetic `viscosity_surface` realizations and assert that $F_{\mathrm{LOF}}$ detects the misspecification ( $p_{\mathrm{LOF}} < 0.01$ ).
#
# Full derivations, verification asserts, and comparative figures appear in the [Worked Solutions](../solutions/07_solutions.ipynb).
#
# ### References
#
# - Allen, D. M. (1974). The relationship between variable selection and data augmentation and a method for prediction. *Technometrics*, 16(1), 125–127.
# - Box, G. E. P., & Hunter, J. S. (1957). Multi-factor experimental designs for exploring response surfaces. *The Annals of Mathematical Statistics*, 28(1), 195–241.
# - Box, G. E. P., & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. *Journal of the Royal Statistical Society: Series B*, 13(1), 1–45.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chapter 11, Example 11.2). Wiley.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapters 6–7). Wiley.
