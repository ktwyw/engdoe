# %% [markdown]
# # 09 · Canonical Analysis, Ridge Analysis, and Stationary-Point Uncertainty
#
# Fitting a ten-parameter or twenty-one-parameter quadratic polynomial is only half of response-surface methodology. Looking at a raw table of mixed positive and negative linear, cross-product, and squared coefficients in three or five factors rarely reveals whether the operating region encloses a true peak, straddles a hyperbolic saddle, or slopes along an elongated ridge whose formal stationary point sits three coded radii outside the data. Even when a clean maximum lies inside the experimental sphere, reporting its coordinates to three decimal places without an uncertainty region misleads plant engineers about how tightly each process loop must be controlled.
#
# This chapter develops the complete spectral toolkit for interpreting fitted second-order surfaces. *Canonical analysis* translates the origin to the stationary point $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ and rotates the axes along the eigenvectors of $\mathbf{B}$, diagonalizing the surface into decoupled pure-quadratic parabolas whose eigenvalue signs classify maxima, minima, saddles, and ridges. When $\mathbf{x} _s$ is a saddle or lies outside the trusted design radius, *Hoerl-Draper ridge analysis* solves the constrained Lagrangian optimum on every sphere $\lVert \mathbf{x} \rVert_2 = R$, charting the best achievable recipe as a continuous function of allowable step radius. Finally, *parametric and residual bootstrap resampling* propagates regression noise through the nonlinear matrix inversion $-\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ to map realistic confidence clouds around $\mathbf{x} _s$.
#
# **Prerequisites:** [Chapter 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) ( second-order Taylor models and the symmetric Hessian matrix $\mathbf{B}$ ) and [Chapter 08](../notebooks/08_box_behnken_and_design_comparison.ipynb) ( prediction variance over spherical domains ).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** the stationary point $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$, stationary response $\hat{y} _s = \hat{\beta} _0 + \frac{1}{2}\mathbf{b}^\top \mathbf{x} _s$, and canonical coordinate transformation $\mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x} _s)$ to classify maxima, minima, saddles, and stationary or rising ridges.
# 2. **Formulate** the Hoerl-Draper Lagrangian secular equation $(\mathbf{B} - \mu\mathbf{I} _k)\mathbf{x} = -\frac{1}{2}\mathbf{b}$ on spheres $\lVert \mathbf{x} \rVert_2 = R$, proving why global maximization requires $\mu \ge \lambda_{\max}(\mathbf{B})$ and resolving the boundary-eigenspace degeneracy when $\mathbf{v} _{\max}^\top \mathbf{b} = 0$.
# 3. **Implement** both canonical decomposition and spectral secular ridge root-finding from scratch in NumPy, verifying machine-precision agreement with `rsm.canonical_analysis` and `rsm.ridge_analysis`.
# 4. **Quantify** stationary-point uncertainty via parametric Gaussian and studentized-residual bootstrap clouds on Montgomery's chemical reactor yield maximum (`models.montgomery_chemical_ccd`) and the three-factor polymer melt viscosity saddle (`viscosity_ccd.csv`).
#
# ### Engineering Context
#
# We contrast two common industrial optimization outcomes introduced in Chapter 07:
#
# - **Interior concave yield dome (`models.montgomery_chemical_ccd`, Tier 3 textbook benchmark):** Reaction time $u_1$ ( $85 \pm 5\ \mathrm{min}$ ) and temperature $u_2$ ( $175 \pm 5\ \mathrm{^\circ C}$ ) exhibit negative eigenvalues in every direction. Canonical eigenvectors reveal which combined time-temperature drift direction degrades yield fastest and which direction offers wide operating tolerance, while bootstrap clouds test whether the optimum is pinned inside the $\alpha = \sqrt{2}$ circle.
# - **Three-factor polymer rheology saddle (`viscosity_ccd.csv`, Tier 2 synthetic recovery dataset):** Melt temperature $T$, extruder shear rate $S$, and modifier additive $A$ govern melt viscosity in $\mathrm{mPa \cdot s}$. Because opposing thermal thinning and shear structuring produce eigenvalues of opposite signs, no unconstrained interior maximum or minimum exists; a resin compounder seeking either high melt strength ( blow molding ) or low injection viscosity ( thin-wall molding ) within safe extruder limits $\lVert \mathbf{x} \rVert_2 \le 1.682$ relies directly on maximum and minimum ridge loci.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Stationary Point and Canonical Eigendecomposition
#
# Write the fitted second-order surface in coded coordinates $\mathbf{x} \in \mathbb{R}^k$ as $\hat{y}(\mathbf{x}) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x}$, where $\mathbf{b} = (\hat{\beta} _1, \dots, \hat{\beta} _k)^\top$ and symmetric $\mathbf{B} \in \mathbb{R}^{k \times k}$ has diagonal $B_{jj} = \hat{\beta} _{jj}$ and off-diagonal $B_{ij} = \hat{\beta} _{ij} / 2$. Provided $\mathbf{B}$ is nonsingular, setting the gradient $\nabla_{\mathbf{x}}\hat{y}(\mathbf{x}) = \mathbf{b} + 2\mathbf{B}\mathbf{x}$ to zero locates the unique **stationary point** $\mathbf{x} _s$:
#
# $$
# \mathbf{b} + 2\mathbf{B}\mathbf{x}_s = \mathbf{0} \implies \mathbf{x}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}. \tag{9.1}
# $$
#
# Substituting $\mathbf{B}\mathbf{x} _s = -\frac{1}{2}\mathbf{b}$ into $\hat{y}(\mathbf{x} _s) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} _s + \mathbf{x} _s^\top (\mathbf{B}\mathbf{x} _s)$ simplifies the predicted response at the stationary point to a bilinear inner product:
#
# $$
# \hat{y}_s = \hat{\beta}_0 + \mathbf{b}^\top \mathbf{x}_s - \frac{1}{2}\mathbf{x}_s^\top \mathbf{b} = \hat{\beta}_0 + \frac{1}{2}\mathbf{b}^\top \mathbf{x}_s. \tag{9.2}
# $$
#
# Next, expand $\hat{y}(\mathbf{x})$ around $\mathbf{x} _s$ by writing $\mathbf{x} = \mathbf{x} _s + (\mathbf{x} - \mathbf{x} _s)$; because the linear gradient $\mathbf{b} + 2\mathbf{B}\mathbf{x} _s$ vanishes, all first-order terms cancel identically, leaving $\hat{y}(\mathbf{x}) = \hat{y} _s + (\mathbf{x} - \mathbf{x} _s)^\top \mathbf{B}(\mathbf{x} - \mathbf{x} _s)$. Because $\mathbf{B}$ is real and symmetric, spectral decomposition gives $\mathbf{B} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ with orthonormal eigenvector columns $\mathbf{V} = [\mathbf{v} _1, \dots, \mathbf{v} _k]$ ( $\mathbf{V}^\top \mathbf{V} = \mathbf{I} _k$ ) and ordered real eigenvalues $\lambda_1 \le \lambda_2 \le \dots \le \lambda_k$. Defining rotated **canonical coordinates** $\mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x} _s)$ decouples every cross-product term:
#
# $$
# \hat{y}(\mathbf{x}) = \hat{y}_s + \sum_{j=1}^k \lambda_j w_j^2, \qquad \mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x}_s), \qquad \mathbf{x} = \mathbf{x}_s + \sum_{j=1}^k w_j \mathbf{v}_j. \tag{9.3}
# $$
#
# Equation (9.3) classifies the geometry and process engineering strategy immediately:
#
# - **Strictly negative eigenvalues (Maximum):** When all $\lambda_j < 0$, moving along any principal axis $w_j$ reduces $\hat{y}$ by $\lvert \lambda_j \rvert w_j^2$. Directions with large $\lvert \lambda_j \rvert$ require tight closed-loop control; directions with small $\lvert \lambda_j \rvert$ form *tolerance valleys* along which settings can be shifted to save energy or raw materials at minimal yield penalty.
# - **Strictly positive eigenvalues (Minimum):** When all $\lambda_j > 0$, moving away from $\mathbf{x} _s$ increases $\hat{y}$ everywhere.
# - **Mixed eigenvalue signs (Saddle / Minimax):** When $\lambda_1 < 0 < \lambda_k$, $\hat{y}$ rises parabolically along positive-eigenvalue axes ( $\lambda_j > 0$ ) and falls along negative-eigenvalue axes ( $\lambda_j < 0$ ); optimization must be constrained to the trust sphere via ridge analysis.
# - **Near-zero eigenvalue (Ridge system):** When $\lvert \lambda_j \rvert \approx 0$ and $\tilde{b} _j = \mathbf{v} _j^\top \mathbf{b} \approx 0$, $\mathbf{x} _s$ lies inside the region and the $w_j$ axis is a *stationary ridge* ( a line of nearly equal optima ). If $\lvert \tilde{b} _j \rvert > 0$, dividing by tiny $\lambda_j$ pushes $\mathbf{x} _s$ far outside the design sphere, indicating a *rising or falling ridge* climbing steadily across the domain.
#
# ### Hoerl-Draper Constrained Ridge Analysis and Boundary Degeneracy
#
# Whenever $\lVert \mathbf{x} _s \rVert_2$ exceeds the design perimeter or $\mathbf{B}$ is indefinite, Hoerl (1959) and Draper (1963) ask: *on the sphere of fixed coded radius $\mathbf{x}^\top \mathbf{x} = R^2$, which point $\mathbf{x}^{\ast}(R)$ globally maximizes ( or minimizes ) $\hat{y}(\mathbf{x})$?* Introducing Lagrange multiplier $\mu$, stationary points of $\mathcal{L}(\mathbf{x}, \mu) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x} - \mu(\mathbf{x}^\top \mathbf{x} - R^2)$ satisfy:
#
# $$
# (\mathbf{B} - \mu\mathbf{I}_k)\mathbf{x}(\mu) = -\frac{1}{2}\mathbf{b}. \tag{9.4}
# $$
#
# Up to $2k$ real roots $\mu$ satisfy $\lVert \mathbf{x}(\mu) \rVert_2 = R$ across the real axis, corresponding to local maxima, local minima, and constrained saddle points on the sphere. Draper (1963) proved that the *global maximum* on $\lVert \mathbf{x} \rVert_2 = R$ uniquely corresponds to $\mathbf{B} - \mu\mathbf{I} _k \preceq \mathbf{0}$ ( i.e. $\mu \ge \lambda_k = \lambda_{\max}(\mathbf{B})$ ), whereas the *global minimum* uniquely corresponds to $\mathbf{B} - \mu\mathbf{I} _k \succeq \mathbf{0}$ ( i.e. $\mu \le \lambda_1 = \lambda_{\min}(\mathbf{B})$ ). Projecting Equation (9.4) onto the eigenbasis $\tilde{\mathbf{b}} = \mathbf{V}^\top \mathbf{b}$ and $\tilde{\mathbf{x}} = \mathbf{V}^\top \mathbf{x}$ yields the scalar *secular equation*:
#
# $$
# \tilde{x}_j(\mu) = -\frac{\tilde{b}_j}{2(\lambda_j - \mu)}, \qquad g(\mu) = \lVert \mathbf{x}(\mu) \rVert_2^2 = \frac{1}{4}\sum_{j=1}^k \frac{\tilde{b}_j^2}{(\lambda_j - \mu)^2} = R^2. \tag{9.5}
# $$
#
# For maximization, whenever the projection onto the top eigenspace $\mathcal{E} _{\max} = \{j : \lambda_j = \lambda_{\max}\}$ is nonzero ( $\sum_{j \in \mathcal{E} _{\max}} \tilde{b} _j^2 > 0$ ), $g(\mu)$ decreases strictly and smoothly from $+\infty$ as $\mu \to \lambda_{\max}^+$ to $0$ as $\mu \to +\infty$, guaranteeing a unique bracketed root $\mu^{\ast}(R) > \lambda_{\max}$:
#
# - **Small-radius limit:** As $R \to 0^+$ ( $\mu \to +\infty$ ), $(\mathbf{B} - \mu\mathbf{I} _k)^{-1} \approx -\mu^{-1}\mathbf{I} _k$, so $\mathbf{x}^{\ast}(R) \approx R \mathbf{b} / \lVert \mathbf{b} \rVert_2$ initially follows steepest ascent.
# - **Large-radius limit:** As $R \to \infty$ ( $\mu \to \lambda_{\max}^+$ ), $(\lambda_{\max} - \mu)^{-1}$ dominates Equation (9.5), steering $\mathbf{x}^{\ast}(R)$ asymptotically parallel to the most positive ( or least negative ) eigenvector $\mathbf{v} _k$.
# - **Boundary eigenmode degeneracy ("hard case"):** If $\tilde{b} _j = 0$ for every $j \in \mathcal{E} _{\max}$ ( the linear gradient happens to be orthogonal to the highest-curvature eigenvector ), the pole at $\lambda_{\max}$ disappears and $g(\lambda_{\max}^+) = R_{\mathrm{crit}}^2 = \frac{1}{4}\sum_{\lambda_j < \lambda_{\max}} \tilde{b} _j^2 / (\lambda_j - \lambda_{\max})^2$ is finite. For any $R \ge R_{\mathrm{crit}}$, $\mu^{\ast}$ pins at the boundary $\lambda_{\max}$ while adding $\pm\sqrt{R^2 - R_{\mathrm{crit}}^2}\mathbf{v} _k$ in the nullspace of $\mathbf{B} - \lambda_{\max}\mathbf{I} _k$ ( handled analytically in `rsm.ridge_analysis` ).
#
# ### Stationary-Point Uncertainty Propagation
#
# Under Gaussian errors $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I} _N)$, $(\hat{\mathbf{b}}, \hat{\mathbf{B}})$ is unbiased and multivariate normal, yet $\hat{\mathbf{x}} _s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ is a ratio of correlated random variables ( whose exact confidence region is given by Box & Hunter's 1954 Fieller quadratic surface, which can even become unbounded or disconnected when $\hat{\mathbf{B}}$ approaches singularity ). Generating resampled response vectors ( either parametrically via $\mathbf{y}^{(b)} = \hat{\mathbf{y}} + \mathcal{N}(\mathbf{0}, \hat{\sigma}^2 \mathbf{I} _N)$ or nonparametrically from leverage-adjusted residuals $\tilde{e} _u = e_u / \sqrt{1 - h_{uu}}$ ) and refitting $\hat{\mathbf{x}} _s^{(b)}$ directly visualizes both positional dispersion and eigenvalue sign stability.
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{b}, \mathbf{B}$ | Linear slope vector and symmetric quadratic matrix ( $B_{ij} = \beta_{ij}/2$ ) | Response units per coded unit / squared unit |
# | $\mathbf{x} _s, \hat{y} _s$ | Stationary point $-\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ and predicted stationary value | Coded units; physical response units |
# | $\lambda_j, \mathbf{v} _j, w_j$ | Eigenvalues of $\mathbf{B}$, orthonormal eigenvectors, and canonical coordinates | Response units; dimensionless unit vectors; coded units |
# | $R, \mu$ | Spherical trust radius $\lVert \mathbf{x} \rVert_2$ and Lagrangian ridge multiplier | Coded units ( $R \ge 0$ ); response units |
# | $\tilde{\mathbf{b}}, g(\mu)$ | Eigen-projected gradient $\mathbf{V}^\top \mathbf{b}$ and secular squared-norm function | Response units; squared coded units |
#
# ### Worked Arithmetic Example: Stationary Point and Eigenvalues of Montgomery's Reactor
#
# From Chapter 07, Montgomery's reactor fit has $\hat{\beta} _0 = 79.940$, $\mathbf{b} = (0.995, 0.515)^\top$, and $\mathbf{B} = \begin{bmatrix} -1.376 & 0.125 \\ 0.125 & -1.001 \end{bmatrix}$ ( halving $\hat{\beta} _{12} = 0.250$ ):
#
# - **Determinant and stationary point:** $\det(\mathbf{B}) = (-1.376)(-1.001) - (0.125)^2 = 1.3774 - 0.0156 = 1.3618$. Applying Equation (9.1) gives $\mathbf{x} _s = -\frac{1}{2(1.3618)}\begin{bmatrix} -1.001 & -0.125 \\ -0.125 & -1.376 \end{bmatrix}\begin{bmatrix} 0.995 \\ 0.515 \end{bmatrix} = -\frac{1}{2.7235}\begin{bmatrix} -1.0604 \\ -0.8330 \end{bmatrix} = \begin{bmatrix} 0.389 \\ 0.306 \end{bmatrix}$ ( natural settings $86.95\ \mathrm{min}$ and $176.53\ \mathrm{^\circ C}$, inside radius $\lVert \mathbf{x} _s \rVert_2 = 0.495 < 1.414$ ).
# - **Predicted summit and canonical eigenvalues:** Equation (9.2) gives $\hat{y} _s = 79.940 + \frac{1}{2}(0.995 \times 0.389 + 0.515 \times 0.306) = 80.212\ \mathrm{wt\%}$. Solving $\lambda^2 - \operatorname{tr}(\mathbf{B})\lambda + \det(\mathbf{B}) = \lambda^2 + 2.377\lambda + 1.3618 = 0$ gives $\lambda = (-2.377 \pm \sqrt{5.6501 - 5.4470})/2 = (-2.377 \pm 0.4507)/2$, yielding $\lambda_1 = -1.414\ \mathrm{wt\%}$ and $\lambda_2 = -0.963\ \mathrm{wt\%}$: both strictly negative, confirming a concave yield maximum.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We implement canonical analysis and exact spectral secular ridge root-finding ( including the $\tilde{b} _{\max} = 0$ boundary-eigenspace degeneracy ) in pure NumPy, verifying machine-precision agreement with `rsm.canonical_analysis` and `rsm.ridge_analysis` on both regular and degenerate test surfaces.

# %%
from engdoe import datasets, linmod, models, rsm


def canonical_scratch(fit_dict: dict) -> dict:
    """Compute stationary point, predicted value, and sorted eigenpairs of B from scratch."""
    b0, b, B = rsm.coefficient_matrices(fit_dict)
    xs = -0.5 * np.linalg.solve(B, b)
    ys = float(b0 + 0.5 * (b @ xs))
    vals, vecs = np.linalg.eigh(B)
    nature = "maximum" if np.all(vals < 0) else ("minimum" if np.all(vals > 0) else "saddle")
    return {"stationary_point": xs, "predicted": ys, "eigenvalues": vals, "eigenvectors": vecs, "nature": nature}


def ridge_max_sphere_scratch(b0: float, b: np.ndarray, B: np.ndarray, R_val: float) -> tuple[np.ndarray, float]:
    """Global maximum of b0 + b^T x + x^T B x on ||x||_2 = R via spectral secular bisection."""
    if R_val == 0.0:
        return np.zeros_like(b), float(b0)
    vals, vecs = np.linalg.eigh(B)
    bt = vecs.T @ b
    lam_max = float(vals[-1])
    top = np.abs(vals - lam_max) <= 1e-13 * (1.0 + abs(lam_max))
    if np.linalg.norm(bt[top]) <= 1e-14 * (1.0 + np.linalg.norm(bt)):
        w_rest = -0.5 * bt[~top] / (vals[~top] - lam_max)
        if np.linalg.norm(w_rest) <= R_val:
            w = np.zeros_like(b)
            w[~top] = w_rest
            w[np.flatnonzero(top)[0]] = np.sqrt(max(0.0, R_val**2 - float(w_rest @ w_rest)))
            x_opt = vecs @ w
            return x_opt, float(b0 + b @ x_opt + x_opt @ B @ x_opt)
    shifts = vals - lam_max
    d_lo, d_hi = 1e-12, max(1.0, float(np.linalg.norm(bt)) / (2.0 * R_val) * 2.0)
    while np.linalg.norm(-0.5 * bt / (shifts - d_lo)) < R_val:
        d_lo *= 0.5
    for _ in range(90):
        d_mid = 0.5 * (d_lo + d_hi)
        if np.linalg.norm(-0.5 * bt / (shifts - d_mid)) > R_val:
            d_lo = d_mid
        else:
            d_hi = d_mid
    w = -0.5 * bt / (shifts - 0.5 * (d_lo + d_hi))
    x_opt = vecs @ w
    return x_opt, float(b0 + b @ x_opt + x_opt @ B @ x_opt)


# 1. Verify canonical decomposition and zero gradient at x_s on Montgomery's chemical reactor CCD
mc = models.montgomery_chemical_ccd()
fit_mc = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
ca_s = canonical_scratch(fit_mc)
ca_p = rsm.canonical_analysis(fit_mc)
b0_m, b_m, B_m = rsm.coefficient_matrices(fit_mc)

assert np.allclose(ca_s["stationary_point"], ca_p["stationary_point"], atol=1e-13)
assert np.allclose(b_m + 2.0 * (B_m @ ca_s["stationary_point"]), 0.0, atol=1e-14)
assert np.allclose(ca_s["eigenvalues"], ca_p["eigenvalues"], atol=1e-13)

# 2. Verify spectral secular ridge solver against rsm.ridge_analysis across radii on viscosity saddle
vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
Xv = vc[["temperature", "shear", "additive"]].to_numpy(dtype=float)
yv = vc["viscosity"].to_numpy(dtype=float)
fit_v = rsm.second_order_fit(Xv, yv, ["T", "S", "A"])
b0_v, b_v, B_v = rsm.coefficient_matrices(fit_v)

test_radii = [0.4, 1.0, 1.682]
rr_pkg = rsm.ridge_analysis(fit_v, test_radii, maximize=True)
for idx, rv_rad in enumerate(test_radii):
    x_sc, y_sc = ridge_max_sphere_scratch(b0_v, b_v, B_v, rv_rad)
    assert np.allclose(x_sc, rr_pkg["x"][idx], atol=1e-10)
    assert np.isclose(y_sc, rr_pkg["predicted"][idx], atol=1e-10)

# 3. Verify boundary-eigenspace degeneracy ("hard case"): b = (2, 0), B = diag(-3, +1), R = 1.0 > R_crit = 0.25
x_hard, y_hard = ridge_max_sphere_scratch(10.0, np.array([2.0, 0.0]), np.diag([-3.0, 1.0]), R_val=1.0)
assert np.isclose(np.linalg.norm(x_hard), 1.0, atol=1e-14)
assert np.isclose(x_hard[0], 0.25, atol=1e-13) and np.isclose(abs(x_hard[1]), np.sqrt(15.0) / 4.0, atol=1e-13)
assert np.isclose(y_hard, 11.25, atol=1e-13)

table(
    [
        ("Montgomery chemical yield [wt%]", ca_p["nature"], *np.pad(ca_p["eigenvalues"], (0, 1), constant_values=np.nan), ca_p["distance"]),
        ("Polymer melt viscosity [mPa s]", rsm.canonical_analysis(fit_v)["nature"], *rsm.canonical_analysis(fit_v)["eigenvalues"], rsm.canonical_analysis(fit_v)["distance"]),
    ],
    ["Dataset", "Classification", "lambda_1", "lambda_2", "lambda_3", "||x_s||_2 [coded]"],
    fmt="%.3f",
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > 1. **Wrong branch of the secular equation:** Solving $\lVert \mathbf{x}(\mu) \rVert_2 = R$ in $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ with a generic nonlinear root-finder initialized between $\lambda_1$ and $\lambda_k$ converges to a *constrained saddle point* on the sphere rather than the global maximum. Always bracket $\delta = \mu - \lambda_{\max} > 0$ ( shifting $\lambda_j - \lambda_{\max} \le 0$ first so tiny $\delta$ never suffers floating-point cancellation against $\lambda_{\max}$ ) for maximization, and negate $(\beta_0, \mathbf{b}, \mathbf{B}) \mapsto (-\beta_0, -\mathbf{b}, -\mathbf{B})$ for minimization.
# > 2. **Eigenvector sign convention:** If $\mathbf{v} _j$ is a unit eigenvector of $\mathbf{B}$, so is $-\mathbf{v} _j$, flipping the sign of canonical coordinate $w_j$ in Equation (9.3) while leaving $\lambda_j w_j^2$ unchanged. Always interpret $+\mathbf{v} _j$ and $-\mathbf{v} _j$ together as a bidirectional physical axis through $\mathbf{x} _s$.
# > 3. **Heavy-tailed stationary-point ratios:** When any bootstrap replicate yields $\hat{\lambda} _j^{(b)}$ near zero, $\hat{\mathbf{x}} _s^{(b)} = -\frac{1}{2}(\hat{\mathbf{B}}^{(b)})^{-1}\hat{\mathbf{b}}^{(b)}$ exhibits Cauchy-like tails, making sample mean and standard deviation unstable; report median and $2.5\%$ to $97.5\%$ empirical quantiles ( or Fieller regions ) rather than Gaussian $\pm 1.96\ \mathrm{SD}$ intervals when eigenvalues approach zero.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Canonical Principal Axes, Parametric Bootstrap Clouds, and 3D Saddle Cross-Sections
#
# First we map Montgomery's reactor optimum in natural process units alongside its orthogonal canonical principal axes $\mathbf{v} _1, \mathbf{v} _2$ and 400 parametric Gaussian bootstrap realizations $\mathbf{y}^{(b)} \sim \mathcal{N}(\hat{\mathbf{y}}, s^2 \mathbf{I} _{13})$. In Panel (b), we slice the three-factor polymer viscosity surface (`viscosity_ccd.csv`) along each of its three orthonormal eigenvectors $\mathbf{x}(w) = \mathbf{x} _s + w\mathbf{v} _j$ to visualize how mixed eigenvalues create a saddle.

# %%
g_boot = R(2026)
n_boot = 400
boot_xs_mc = []
boot_nature_mc = []
for _ in range(n_boot):
    yb = fit_mc["fitted"] + g_boot.normal(0.0, fit_mc["sigma"], len(mc["y"]))
    cb = rsm.canonical_analysis(rsm.second_order_fit(mc["X"], yb))
    boot_xs_mc.append(cb["stationary_point"])
    boot_nature_mc.append(cb["nature"])
boot_xs_mc = np.array(boot_xs_mc)
boot_u_mc = np.array([85.0, 175.0]) + 5.0 * boot_xs_mc

assert all(k_nat == "maximum" for k_nat in boot_nature_mc), "All 400 reactor bootstrap surfaces must remain strict maxima"
q_u1 = np.quantile(boot_u_mc[:, 0], [0.025, 0.975])
q_u2 = np.quantile(boot_u_mc[:, 1], [0.025, 0.975])
print(
    f"Montgomery optimum: ({85 + 5*ca_p['stationary_point'][0]:.2f} min, {175 + 5*ca_p['stationary_point'][1]:.2f} C); "
    f"95% parametric bootstrap: u1 in [{q_u1[0]:.2f}, {q_u1[1]:.2f}] min, u2 in [{q_u2[0]:.2f}, {q_u2[1]:.2f}] C"
)

ca_v = rsm.canonical_analysis(fit_v)
assert ca_v["eigenvalues"][0] < 0.0 and ca_v["eigenvalues"][-1] > 0.0

fig, axes = figure(1, 2, width=7.6, height=3.4)

# Panel (a): Montgomery canonical axes and parametric bootstrap cloud in natural coordinates
ax0 = axes[0]
x_lin = np.linspace(-1.55, 1.55, 75)
X1g, X2g = np.meshgrid(x_lin, x_lin)
U1g, U2g = 85.0 + 5.0 * X1g, 175.0 + 5.0 * X2g
z_mc = (linmod.polynomial_matrix(np.column_stack([X1g.ravel(), X2g.ravel()]), fit_mc["terms"]) @ fit_mc["coef"]).reshape(X1g.shape)

cs0 = ax0.contour(U1g, U2g, z_mc, levels=10, cmap=JOSEY_CMAP, linewidths=1.2)
ax0.clabel(cs0, fmt="%.1f", fontsize=7.2)
th = np.linspace(0.0, 2.0 * np.pi, 180)
ax0.plot(85.0 + 5.0 * np.sqrt(2.0) * np.cos(th), 175.0 + 5.0 * np.sqrt(2.0) * np.sin(th), ":", color=COLORS["muted"], lw=1.1, label="Design circle (alpha)")
ax0.scatter(boot_u_mc[:, 0], boot_u_mc[:, 1], s=11, color=COLORS["cerulean"], alpha=0.45, zorder=3, label="Bootstrap cloud (n=400)")

u_s = np.array([85.0, 175.0]) + 5.0 * ca_p["stationary_point"]
span_w = np.linspace(-1.45, 1.45, 2)
v1_axis, v2_axis = ca_p["eigenvectors"][:, 0], ca_p["eigenvectors"][:, 1]
ax0.plot(*(u_s[:, None] + 5.0 * np.outer(v1_axis, span_w)), "--", color=COLORS["crimson"], lw=1.5, zorder=4, label=f"w1 (lam1 = {ca_p['eigenvalues'][0]:.2f})")
ax0.plot(*(u_s[:, None] + 5.0 * np.outer(v2_axis, span_w)), "-.", color=COLORS["cobalt"], lw=1.5, zorder=4, label=f"w2 (lam2 = {ca_p['eigenvalues'][1]:.2f})")
ax0.scatter([u_s[0]], [u_s[1]], marker="*", s=115, color=COLORS["carmine"], edgecolor="white", linewidth=0.7, zorder=6)
ax0.set_xlim(77.2, 92.8)
ax0.set_ylim(167.2, 182.8)
ax0.set_aspect("equal")
panel_label(ax0, "(a)", "Canonical axes & optimum uncertainty")
ax0.set_xlabel("Reaction time u1 [min]")
ax0.set_ylabel("Reaction temperature u2 [deg C]")
ax0.legend(loc="lower left", fontsize=6.9)

# Panel (b): 1D canonical cross-sections y_hat = y_s + lam_j * w_j^2 of the 3D viscosity saddle
ax1 = axes[1]
w_grid = np.linspace(-1.68, 1.68, 81)
eig_cols = [COLORS["crimson"], COLORS["cobalt"], COLORS["plum"]]
for j_idx in range(3):
    vj = ca_v["eigenvectors"][:, j_idx]
    lam_j = ca_v["eigenvalues"][j_idx]
    pts_w = ca_v["stationary_point"] + np.outer(w_grid, vj)
    yw = b0_v + pts_w @ b_v + np.sum((pts_w @ B_v) * pts_w, axis=1)
    assert np.allclose(yw, ca_v["predicted"] + lam_j * (w_grid**2), atol=1e-11)
    role = "rising" if lam_j > 0 else "falling"
    ax1.plot(w_grid, yw, lw=1.75, color=eig_cols[j_idx], label=f"w_{j_idx+1}: lam = {lam_j:+.2f} ({role})")

ax1.axhline(ca_v["predicted"], ls=":", color=COLORS["muted"], lw=1.0)
ax1.axvline(0.0, ls=":", color=COLORS["muted"], lw=1.0)
panel_label(ax1, "(b)", "Viscosity canonical saddle sections")
ax1.set_xlabel("Canonical displacement w_j from x_s [coded]")
ax1.set_ylabel("Predicted melt viscosity [mPa s]")
ax1.legend(loc="upper center", fontsize=7.3)

show_figure(fig, "ch09_canonical_axes_and_bootstrap")

# %% [markdown]
# ### Constrained Ridge Analysis on the Three-Factor Polymer Viscosity Saddle
#
# For `viscosity_ccd.csv`, `ca_v["stationary_point"]` is a saddle point at coded radius $\lVert \mathbf{x} _s \rVert_2 = 0.87$: sitting at $\mathbf{x} _s$ neither maximizes melt strength nor minimizes molding resistance. Running `rsm.ridge_analysis` across $R \in [0.0, 1.682]$ ( from the nominal center out to the rotatable CCD star sphere ) maps both the constrained maximum-viscosity locus and constrained minimum-viscosity locus, together with pointwise $95\%$ confidence bands from `linmod.predict` and the evolving factor recipe $(T^{\ast}(R), S^{\ast}(R), A^{\ast}(R))$.

# %%
r_locus = np.linspace(0.0, 1.682, 35)
ridge_hi = rsm.ridge_analysis(fit_v, r_locus, maximize=True)
ridge_lo = rsm.ridge_analysis(fit_v, r_locus, maximize=False)

pred_hi = linmod.predict(fit_v, linmod.polynomial_matrix(ridge_hi["x"], fit_v["terms"]))
pred_lo = linmod.predict(fit_v, linmod.polynomial_matrix(ridge_lo["x"], fit_v["terms"]))

assert ridge_hi["predicted"][-1] > ridge_hi["predicted"][0] + 20.0
assert ridge_lo["predicted"][-1] < ridge_lo["predicted"][0] - 20.0
assert np.allclose(np.linalg.norm(ridge_hi["x"][1:], axis=1), r_locus[1:], atol=1e-10)

idx_tab = [0, 8, 17, 26, 34]
table(
    [
        (r_locus[i], *ridge_hi["x"][i], ridge_hi["predicted"][i], ridge_lo["predicted"][i])
        for i in idx_tab
    ],
    ["Radius R", "T* (max)", "S* (max)", "A* (max)", "Max visc [mPa s]", "Min visc [mPa s]"],
    fmt="%.3f",
)

fig, axes = figure(1, 2, width=7.6, height=3.4)

ax0 = axes[0]
ax0.fill_between(r_locus, pred_hi["ci"][:, 0], pred_hi["ci"][:, 1], color=COLORS["peach"], alpha=0.75)
ax0.fill_between(r_locus, pred_lo["ci"][:, 0], pred_lo["ci"][:, 1], color=COLORS["ice"], alpha=0.80)
ax0.plot(r_locus, ridge_hi["predicted"], "-", color=COLORS["crimson"], lw=1.8, label="Maximum ridge (+/-95% CI)")
ax0.plot(r_locus, ridge_lo["predicted"], "--", color=COLORS["cobalt"], lw=1.8, label="Minimum ridge (+/-95% CI)")
ax0.axvline(8.0**0.25, ls=":", color=COLORS["muted"], lw=1.1, label="Star perimeter (R = 1.682)")
ax0.set_xlim(0.0, 1.72)
panel_label(ax0, "(a)", "Constrained viscosity ridge bounds")
ax0.set_xlabel("Allowable coded radius R = ||x||_2 [-]")
ax0.set_ylabel("Predicted viscosity [mPa s]")
ax0.legend(loc="upper left", fontsize=7.3)

ax1 = axes[1]
coord_specs = [
    (0, "Temperature T*(R)", COLORS["crimson"], "-"),
    (1, "Shear rate S*(R)", COLORS["cobalt"], "--"),
    (2, "Additive A*(R)", COLORS["plum"], "-."),
]
for c_idx, lbl_c, col_c, ls_c in coord_specs:
    ax1.plot(r_locus, ridge_hi["x"][:, c_idx], ls=ls_c, color=col_c, lw=1.75, label=lbl_c)
ax1.axhline(0.0, ls=":", color=COLORS["muted"], lw=0.9)
ax1.set_xlim(0.0, 1.72)
ax1.set_ylim(-1.75, 1.45)
panel_label(ax1, "(b)", "Optimal factor settings (max ridge)")
ax1.set_xlabel("Allowable coded radius R = ||x||_2 [-]")
ax1.set_ylabel("Optimal coded setting x_j*(R) [-]")
ax1.legend(loc="lower left", fontsize=7.4)

show_figure(fig, "ch09_ridge_analysis_viscosity")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch09_canonical_axes_and_bootstrap`, left, Tier 3 benchmark on `montgomery_chemical_ccd`):**
#   The rotated canonical axes $w_1$ ( dashed crimson, steeper drop $\lambda_1 = -1.414\ \mathrm{wt\%}$ ) and $w_2$ ( dash-dot cobalt, flatter tolerance axis $\lambda_2 = -0.963\ \mathrm{wt\%}$ ) align with the minor and major axes of the elliptical yield contours. Notice how the 400-point parametric bootstrap cloud of $\hat{\mathbf{u}} _s$ elongates along the flatter $w_2$ axis ( because shallower curvature makes the zero-slope summit harder to localize along $w_2$ ) while remaining $100\%$ inside the dotted $\alpha = \sqrt{2}$ design boundary.
# - **Figure 1b (`ch09_canonical_axes_and_bootstrap`, right, Tier 2 recovery on `viscosity_ccd.csv`):**
#   Along principal axes $w_1$ ( $\lambda_1 = -5.23\ \mathrm{mPa \cdot s}$ ) and $w_2$ ( $\lambda_2 = -1.88\ \mathrm{mPa \cdot s}$ ), viscosity bends downward in concave parabolas, whereas along $w_3$ ( $\lambda_3 = +5.98\ \mathrm{mPa \cdot s}$, aligned primarily with shear rate ) viscosity bends upward in a convex parabola, proving visually why $\mathbf{x} _s$ is a minimax saddle rather than an operating target.
# - **Figure 2a (`ch09_ridge_analysis_viscosity`, left, constrained Hoerl-Draper optima):**
#   Starting from the center prediction $118.8\ \mathrm{mPa \cdot s}$ at $R = 0$, the maximum-viscosity ridge climbs past $145.6\ \mathrm{mPa \cdot s}$ at the star perimeter $R = 1.682$, while the minimum-viscosity ridge descends to $87.3\ \mathrm{mPa \cdot s}$. Because the CCD is rotatable, the $95\%$ confidence band width depends strictly on $R$.
# - **Figure 2b (`ch09_ridge_analysis_viscosity`, right, recipe trajectory along the maximum ridge):**
#   At small radii ( $R \le 0.3$ ), the optimal move follows linear gradient slopes ( raising temperature $T^{\ast} > 0$, lowering shear $S^{\ast} < 0$, slightly raising additive $A^{\ast} > 0$ ). As $R$ increases past $0.6$, negative temperature curvature $\hat{\beta} _{TT} < 0$ bends $T^{\ast}(R)$ gently back from $+0.21$ toward $+0.08$ while positive shear curvature $\hat{\beta} _{SS} > 0$ drives $S^{\ast}(R)$ strongly negative toward $-1.68$, demonstrating how second-order ridge analysis curves smoothly away from naive first-order steepest ascent.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Recommending an extrapolated stationary point** | Near-zero eigenvalue $\lambda_j \approx 0$ shoots $-\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ to $\lVert \mathbf{x} _s \rVert_2 = 4.5 \gg \alpha$ | Compare `ca["distance"]` against design radius $\alpha$ | Never extrapolate $\mathbf{x} _s$; use `rsm.ridge_analysis` up to $R = \alpha$ and run a follow-up experiment centered near $\mathbf{x}^{\ast}(\alpha)$ |
# | **Mistaking a saddle vertex for an optimum** | Engineer solves $\nabla\hat{y} = \mathbf{0}$ without checking eigenvalue signs of $\mathbf{B}$ | `ca["eigenvalues"]` contains mixed signs (`ca["nature"] == "saddle"`) | Report maximum or minimum ridge curves $\mathbf{x}^{\ast}(R)$ rather than $\mathbf{x} _s$ |
# | **Forgetting one-half on off-diagonal Hessian entries** | Placing raw $\hat{\beta} _{ij}$ instead of $\hat{\beta} _{ij}/2$ into $\mathbf{B}$ doubles cross-curvature | Compare gradient $\mathbf{b} + 2\mathbf{B}\mathbf{x} _s$ against finite differences of `linmod.predict` | Assemble $\mathbf{B}$ exclusively via Equation (7.2) / `rsm.coefficient_matrices` |
# | **Over-tightening all control loops equally** | Treating an anisotropic ridge ( $\lvert \lambda_1 \rvert \gg \lvert \lambda_2 \rvert$ ) as an isotropic target | Ratio $\lvert \lambda_1 / \lambda_2 \rvert > 5$ in canonical form | Tighten control along steep eigenvector $\mathbf{v} _1$ and exploit flat eigenvector $\mathbf{v} _2$ to minimize cost or energy |
#
# ### Key Takeaways
#
# - Stationary location $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ and canonical form $\hat{y}(\mathbf{x}) = \hat{y} _s + \sum_{j=1}^k \lambda_j w_j^2$ eliminate cross-product terms, turning quadratic interpretation in $p$ parameters into $k$ decoupled 1D parabolas.
# - Hoerl-Draper ridge analysis solves $(\mathbf{B} - \mu\mathbf{I} _k)\mathbf{x} = -\frac{1}{2}\mathbf{b}$ with $\mu \ge \lambda_{\max}(\mathbf{B})$ for global maximization ( and $\mu \le \lambda_{\min}(\mathbf{B})$ for global minimization ), bridging linear steepest ascent at $R \to 0$ with leading-eigenvector alignment at large $R$.
# - Always accompany any reported interior optimum $\mathbf{x} _s$ with a bootstrap uncertainty cloud ( or Fieller region ) and confine ridge recommendations to the experimentally supported radius $R \le \alpha$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Suppose a two-factor yield surface has eigenvalues lambda_1 = -4.2 wt% and lambda_2 = -0.04 wt%, with x_s inside the design region. What does this geometry mean for plant operation?</strong></summary>
#
# Because $\lvert \lambda_2 \rvert$ is over a hundred times smaller than $\lvert \lambda_1 \rvert$, the surface is an almost flat *stationary ridge* ( a long crest ) aligned with eigenvector $\mathbf{v} _2$. Drifting by $1.0$ coded unit along $\mathbf{v} _1$ loses $4.2\ \mathrm{wt\%}$ yield, whereas moving a full $1.0$ coded unit along $\mathbf{v} _2$ loses only $0.04\ \mathrm{wt\%}$. Process engineers can slide along $\mathbf{v} _2$ to lower reactor temperature or shorten cycle time without sacrificing yield.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Why must the Lagrange multiplier mu satisfy mu > lambda_max(B) to guarantee a global maximum on the sphere ||x||_2 = R (assuming nonzero projection onto the top eigenspace)?</strong></summary>
#
# On the tangent space of the sphere at a stationary pair $(\mathbf{x}, \mu)$, the projected second-order sufficiency condition for a maximum requires the shifted Hessian $\mathbf{B} - \mu\mathbf{I} _k$ to be negative semidefinite, meaning $\lambda_j - \mu \le 0$ for every eigenvalue $\lambda_j$ of $\mathbf{B}$. In fact, Draper (1963) showed something stronger: if $(\mathbf{x} _1, \mu_1)$ and $(\mathbf{x} _2, \mu_2)$ are any two points satisfying $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ on the same sphere $\lVert \mathbf{x} \rVert_2 = R$ with $\mu_1 > \mu_2$, then $\hat{y}(\mathbf{x} _1) - \hat{y}(\mathbf{x} _2) = \frac{1}{2}(\mu_1 - \mu_2)\lVert \mathbf{x} _1 - \mathbf{x} _2 \rVert_2^2 > 0$, proving that the largest root $\mu > \lambda_{\max}$ is the *global* maximum over the entire sphere.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: Why did the bootstrap cloud of x_s in Figure 1a stretch widest along the w_2 eigenvector rather than isotropically, even though Montgomery's CCD is rotatable?</strong></summary>
#
# Design rotatability makes prediction variance $\operatorname{Var}[\hat{y}(\mathbf{x})]$ and gradient slope variance isotropic across directions, but in canonical coordinates the stationary offset error obeys $\delta w_j \approx -\delta \tilde{b} _j / (2\lambda_j)$. Dividing isotropic slope noise $\delta \tilde{b} _j$ by a smaller curvature magnitude $\lvert \lambda_2 \rvert = 0.963 < \lvert \lambda_1 \rvert = 1.414$ amplifies positional uncertainty along the flatter $w_2$ crest.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Evaluate the predicted viscosity surface (`viscosity_ccd.csv`) along the rising eigenvector $\mathbf{v} _3$ ( $\lambda_3 > 0$ ) and most-negative falling eigenvector $\mathbf{v} _1$ ( $\lambda_1 < 0$ ) across $t \in [-1.5, +1.5]$ via $\mathbf{x}(t) = \mathbf{x} _s + t\mathbf{v} _j$. Assert to machine precision ( `atol=1e-11` ) that `linmod.predict` along both rays equals the exact canonical parabola $\hat{y} _s + \lambda_j t^2$ and that the finite-difference second derivative $d^2\hat{y}/dt^2$ equals $2\lambda_j$.
# 2. **[Diagnose]** Run a 300-replicate studentized-residual bootstrap ( $\tilde{e} _u = e_u / \sqrt{1 - h_{uu}}$, centered to mean zero ) on `viscosity_ccd.csv`, refitting `rsm.second_order_fit` and `rsm.canonical_analysis` on each replicate. Assert that the surface is classified as a `"saddle"` in more than $98\%$ of bootstrap replicates, compare the coordinate standard deviations of $\hat{\mathbf{x}} _s^{(b)}$ against those of the constrained maximum-ridge point $\hat{\mathbf{x}}^{\ast,(b)}(R = 1.2)$ at fixed radius $R = 1.2$, and explain why the ridge recommendation is more stable than $\hat{\mathbf{x}} _s$.
# 3. **[Extend]** Implement constrained minimum-and-maximum ridge analysis from scratch via bisection on $\mu > \lambda_{\max}(\mathbf{B})$ ( for maximization ) and $\mu < \lambda_{\min}(\mathbf{B})$ ( for minimization ) using $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$, and assert agreement within `atol=1e-6` against `rsm.ridge_analysis` on `models.montgomery_chemical_ccd()` across $R \in \{0.20, 0.35, 0.495, 0.80, 1.20\}$. Verify numerically that as $R \to \lVert \mathbf{x} _s \rVert_2^- \approx 0.495$, $\mu^{\ast}(R) \to 0^+$ so the constrained maximum ridge seamlessly meets the unconstrained interior maximum $\mathbf{x} _s$.
#
# Full derivations, verification asserts, and diagnostic figures appear in the [Worked Solutions](../solutions/09_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., & Draper, N. R. (2007). *Response Surfaces, Mixtures, and Ridge Analyses* (2nd ed., Chapters 6 & 10). Wiley.
# - Box, G. E. P., & Hunter, J. S. (1954). A confidence region for the solution of a set of simultaneous equations with an application to experimental design. *Biometrika*, 41(1/2), 190–199.
# - Draper, N. R. (1963). "Ridge analysis" of response surfaces. *Technometrics*, 5(4), 469–479.
# - Hoerl, A. E. (1959). Optimum solution of many variables equations. *Chemical Engineering Progress*, 55(11), 69–78.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapter 6). Wiley.
