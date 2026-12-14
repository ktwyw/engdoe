# %% [markdown]
# # 09 · Canonical Analysis, Ridge Analysis, and Stationary-Point Uncertainty
#
# Fitting and validating a second-order response-surface polynomial ( Chapters 07–08 ) gives you an adequate equation, yet staring at ten or twenty-one mixed positive and negative regression coefficients in three to five variables rarely tells a plant engineer how to run the process. In two variables you can draw a single contour plot; in four or five variables, trying to guess from raw numbers whether the surface encloses a genuine peak, straddles a hyperbolic saddle pass, or climbs steadily along a diagonal crest whose formal zero-slope point sits four coded radii outside your data is nearly impossible—and solving $\nabla\hat{y}(\mathbf{x}) = \mathbf{0}$ blindly can send an operator straight to a saddle point or an unsafe extrapolation. Even when a true concave maximum sits cleanly inside the experimental circle, reporting its coordinates to two decimal places without an uncertainty region hides which control combinations must be regulated tightly and which combinations form forgiving tolerance valleys.
#
# This chapter builds the three-part geometric and statistical toolkit that turns any fitted quadratic polynomial into actionable engineering decisions:
#
# 1. **Canonical analysis ( coordinate shift + compass rotation ):** First we shift the origin to the zero-slope *stationary point* $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ to eliminate all $k$ linear slope terms; second, we rotate the axes along the mutually perpendicular eigenvectors of $\mathbf{B}$ to eliminate all $\binom{k}{2}$ cross-product twist terms $x_i x_j$. Even a 21-parameter five-factor quadratic collapses into five simple, independent 1-D parabolas $\hat{y} = \hat{y} _s + \lambda_1 w_1^2 + \dots + \lambda_5 w_5^2$ whose eigenvalue signs $\lambda_j$ classify maxima, minima, saddles, and ridges at a glance.
# 2. **Hoerl-Draper constrained ridge analysis:** Whenever $\mathbf{x} _s$ is a saddle point or lies outside the experimentally trusted radius, we draw expanding concentric spheres of allowable radius $R = 0.2, 0.5, 1.0, \alpha$ around the current center $\mathbf{0}$ and find the single best recipe $\mathbf{x}^{\ast}(R)$ on each sphere—giving the engineer a safe, continuous optimal recipe path strictly inside the tested operating domain.
# 3. **Bootstrap uncertainty clouds:** Because $\hat{\mathbf{x}} _s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ divides noisy slope estimates by noisy curvature estimates, we propagate experimental variance through the nonlinear matrix inversion via parametric and studentized-residual bootstrap resampling to visualize realistic confidence regions around $\mathbf{x} _s$.
#
# **Prerequisites:** [Chapter 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) ( second-order Taylor models and the symmetric quadratic matrix $\mathbf{B}$ ) and [Chapter 08](../notebooks/08_box_behnken_and_design_comparison.ipynb) ( spherical operating domains and prediction precision ).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** the stationary point $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$, stationary response $\hat{y} _s = \hat{\beta} _0 + \frac{1}{2}\mathbf{b}^\top \mathbf{x} _s$, and two-step canonical coordinate transformation $\mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x} _s)$ to classify maxima, minima, saddles, and stationary or rising ridges.
# 2. **Formulate** Hoerl-Draper constrained ridge optimization on spheres $\lVert \mathbf{x} \rVert_2 = R$ via the 1-D secular equation $(\mathbf{B} - \mu\mathbf{I} _k)\mathbf{x} = -\frac{1}{2}\mathbf{b}$, understanding why $\mu > \lambda_{\max}(\mathbf{B})$ guarantees the global maximum on each sphere ( and how boundary-eigenspace degeneracy is resolved ).
# 3. **Implement** both canonical eigendecomposition and spectral secular ridge bisection from scratch in NumPy, verifying machine-precision agreement with `rsm.canonical_analysis` and `rsm.ridge_analysis`.
# 4. **Quantify** stationary-point and ridge uncertainty via parametric Gaussian and studentized-residual bootstrap clouds on Montgomery's chemical reactor yield maximum (`models.montgomery_chemical_ccd`) and the three-factor polymer melt viscosity saddle (`viscosity_ccd.csv`).
#
# ### Engineering Context
#
# The two second-order fits from Chapter 07 showcase why engineers need both unconstrained canonical analysis and sphere-constrained ridge analysis:
#
# - **Interior concave yield dome (`models.montgomery_chemical_ccd`, Tier 3 textbook benchmark):** Reaction time $u_1$ ( $85 \pm 5\ \mathrm{min}$ ) and temperature $u_2$ ( $175 \pm 5\ \mathrm{^\circ C}$ ) exhibit strictly negative eigenvalues along both principal axes. Canonical eigenvectors identify which coupled time-temperature drift direction loses yield fastest and which direction forms a gentler operating tolerance valley, while a 400-sample bootstrap cloud tests whether the summit stays pinned inside the $\alpha = \sqrt{2}$ star circle.
# - **Three-factor polymer rheology saddle (`viscosity_ccd.csv`, Tier 2 synthetic recovery dataset):** Melt temperature $T$, extruder shear rate $S$, and modifier additive $A$ govern melt viscosity in $\mathrm{mPa \cdot s}$. Because opposing thermal thinning and shear structuring produce two negative eigenvalues and one strong positive eigenvalue, the zero-gradient stationary point $\mathbf{x} _s$ is a *minimax saddle pass* sitting near the outer perimeter ( $\lVert \mathbf{x} _s \rVert_2 = 1.19$ ). A resin compounder seeking either maximum melt strength for blow molding or minimum flow resistance for thin-wall injection molding inside the rotatable design sphere $\lVert \mathbf{x} \rVert_2 \le 1.682$ relies directly on maximum and minimum ridge traces.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Canonical Analysis in Two Geometric Steps: Shift, Then Rotate
#
# Recall from Equation (7.1)–(7.2) that any fitted second-order polynomial in $k$ coded variables writes compactly in matrix form as $\hat{y}(\mathbf{x}) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x}$, where $\mathbf{b} = (\hat{\beta} _1, \dots, \hat{\beta} _k)^\top$ and symmetric $\mathbf{B} \in \mathbb{R}^{k \times k}$ has diagonal $B_{jj} = \hat{\beta} _{jj}$ and halved off-diagonal entries $B_{ij} = \hat{\beta} _{ij} / 2$. Why is $\hat{y}(\mathbf{x})$ hard to read directly? Because linear slopes $\mathbf{b}^\top \mathbf{x}$ shift the center of symmetry away from $(0, \dots, 0)$, while off-diagonal interactions $B_{ij}$ tilt the contour ellipses at oblique angles to the coordinate axes. Canonical analysis removes both complications in two transparent geometric moves:
#
# **Step 1 — Translate the origin to the zero-slope stationary point ( eliminates all linear slopes ):**
# Differentiating $\hat{y}(\mathbf{x})$ gives the local gradient vector $\nabla_{\mathbf{x}}\hat{y}(\mathbf{x}) = \mathbf{b} + 2\mathbf{B}\mathbf{x}$. Provided $\mathbf{B}$ is nonsingular, setting this gradient to $\mathbf{0}$ locates the unique **stationary point** $\mathbf{x} _s$ where the tangent plane is horizontal:
#
# $$
# \mathbf{b} + 2\mathbf{B}\mathbf{x}_s = \mathbf{0} \implies \mathbf{x}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}. \tag{9.1}
# $$
#
# What is the predicted response height $\hat{y} _s = \hat{y}(\mathbf{x} _s)$ right at that flat spot? Substitute $\mathbf{B}\mathbf{x} _s = -\frac{1}{2}\mathbf{b}$ into $\hat{y}(\mathbf{x} _s) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} _s + \mathbf{x} _s^\top (\mathbf{B}\mathbf{x} _s)$ so the quadratic term collapses to $-\frac{1}{2}\mathbf{x} _s^\top \mathbf{b}$:
#
# $$
# \hat{y}_s = \hat{\beta}_0 + \mathbf{b}^\top \mathbf{x}_s - \frac{1}{2}\mathbf{x}_s^\top \mathbf{b} = \hat{\beta}_0 + \frac{1}{2}\mathbf{b}^\top \mathbf{x}_s. \tag{9.2}
# $$
#
# Now measure displacements relative to $\mathbf{x} _s$ by defining shifted coordinates $\mathbf{z} = \mathbf{x} - \mathbf{x} _s$ ( so $\mathbf{x} = \mathbf{x} _s + \mathbf{z}$ ). Expanding $\hat{y}(\mathbf{x} _s + \mathbf{z}) = \hat{y} _s + (\mathbf{b} + 2\mathbf{B}\mathbf{x} _s)^\top \mathbf{z} + \mathbf{z}^\top \mathbf{B}\mathbf{z}$, the linear term $(\mathbf{b} + 2\mathbf{B}\mathbf{x} _s)^\top \mathbf{z}$ vanishes identically by Equation (9.1), leaving a pure centered quadratic form $\hat{y} = \hat{y} _s + \mathbf{z}^\top \mathbf{B}\mathbf{z}$.
#
# **Step 2 — Rotate the compass axes along the eigenvectors of the quadratic matrix ( eliminates all cross-product twists ):**
# Because $\mathbf{B}$ is a real symmetric $k \times k$ matrix, the spectral theorem guarantees $k$ real eigenvalues $\lambda_1 \le \lambda_2 \le \dots \le \lambda_k$ and $k$ mutually perpendicular unit eigenvectors $\mathbf{V} = [\mathbf{v} _1, \dots, \mathbf{v} _k]$ satisfying $\mathbf{V}^\top \mathbf{V} = \mathbf{I} _k$ and $\mathbf{V}^\top \mathbf{B}\mathbf{V} = \boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_k)$. Projecting the shifted displacement $\mathbf{z} = \mathbf{x} - \mathbf{x} _s$ onto those principal axes defines the **canonical coordinates** $\mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x} _s)$ ( which preserves exact Euclidean coded distances: $\lVert \mathbf{w} \rVert_2 = \lVert \mathbf{x} - \mathbf{x} _s \rVert_2$ ):
#
# $$
# \hat{y}(\mathbf{x}) = \hat{y}_s + \sum_{j=1}^k \lambda_j w_j^2, \qquad \mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x}_s), \qquad \mathbf{x} = \mathbf{x}_s + \sum_{j=1}^k w_j \mathbf{v}_j. \tag{9.3}
# $$
#
# Every single cross-term $w_i w_j$ is gone. Reading Equation (9.3) tells you the complete 3D or 5D surface geometry from the signs and magnitudes of $\lambda_1, \dots, \lambda_k$:
#
# - **All eigenvalues negative, Concave Maximum** ( $\lambda_j < 0$ ): Stepping away from $\mathbf{x} _s$ along any principal axis $w_j$ lowers $\hat{y}$ by $\lvert \lambda_j \rvert w_j^2$. Axes with large $\lvert \lambda_j \rvert$ drop steeply and demand tight process control; axes with small $\lvert \lambda_j \rvert$ form forgiving *tolerance valleys* along which operators can shift settings to save energy or cycle time at negligible yield loss.
# - **All eigenvalues positive, Convex Minimum** ( $\lambda_j > 0$ ): Stepping away from $\mathbf{x} _s$ raises $\hat{y}$ in every direction ( ideal when minimizing impurity or cost ).
# - **Mixed eigenvalue signs, Hyperbolic Saddle / Minimax** ( $\lambda_1 < 0 < \lambda_k$ ): Like a mountain pass, $\hat{y}$ bends upward along positive-eigenvalue eigenvectors ( $\lambda_j > 0$ ) and downward along negative-eigenvalue eigenvectors ( $\lambda_j < 0$ ). Sitting at $\mathbf{x} _s$ achieves neither a maximum nor a minimum; you must optimize on a bounded trust sphere using ridge analysis.
# - **At least one near-zero eigenvalue, Ridge System** ( $\lvert \lambda_j \rvert \approx 0$ ): If the slope along that flat direction is also near zero ( $\tilde{b} _j = \mathbf{v} _j^\top \mathbf{b} \approx 0$ ), $\mathbf{x} _s$ lies inside the box and the $w_j$ axis is a *stationary ridge* ( an elongated line of virtually identical optima ). If $\lvert \tilde{b} _j \rvert > 0$, dividing by tiny $\lambda_j$ in $-\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ shoots $\mathbf{x} _s$ far outside the experimental region, diagnosing a *rising ridge* that climbs steadily across your window.
#
# ### Hoerl-Draper Constrained Ridge Analysis: Expanding Concentric Circles
#
# Suppose $\mathbf{x} _s$ is a saddle point ( as in `viscosity_ccd.csv` ) or sits far outside the tested star radius $\alpha$ ( say at $\lVert \mathbf{x} _s \rVert_2 = 4.2$ ). You cannot run the plant at $\mathbf{x} _s$. Instead, Hoerl (1959) and Draper (1963) reframe optimization geometrically around the experimental origin $\mathbf{0}$:
#
# *Imagine drawing expanding concentric circles ( or spheres in $k$ dimensions ) of radius $R = 0.2, 0.5, 1.0, \dots, \alpha$ around your nominal center $\mathbf{x} = \mathbf{0}$. On each sphere of fixed coded radius $\lVert \mathbf{x} \rVert_2 = R$, which single compass point $\mathbf{x}^{\ast}(R)$ achieves the highest ( or lowest ) predicted response $\hat{y}(\mathbf{x})$?*
#
# Introducing a Lagrange multiplier $\mu$ for the sphere constraint $\mathbf{x}^\top \mathbf{x} = R^2$, we differentiate $\mathcal{L}(\mathbf{x}, \mu) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x} - \mu(\mathbf{x}^\top \mathbf{x} - R^2)$ with respect to $\mathbf{x}$ and set the gradient to zero:
#
# $$
# (\mathbf{B} - \mu\mathbf{I}_k)\mathbf{x}(\mu) = -\frac{1}{2}\mathbf{b}. \tag{9.4}
# $$
#
# Why is Equation (9.4) so easy to solve numerically—and which value of $\mu$ picks out the **global maximum** on the sphere rather than a local minimum or side-saddle? Project Equation (9.4) onto the orthonormal eigenvectors of $\mathbf{B}$ by writing $\tilde{\mathbf{b}} = \mathbf{V}^\top \mathbf{b}$ and $\tilde{\mathbf{x}} = \mathbf{V}^\top \mathbf{x}$, turning the $k \times k$ matrix system into $k$ scalar fractions and a single 1-D squared-radius curve $g(\mu) = \lVert \mathbf{x}(\mu) \rVert_2^2$:
#
# $$
# \tilde{x}_j(\mu) = -\frac{\tilde{b}_j}{2(\lambda_j - \mu)}, \qquad g(\mu) = \lVert \mathbf{x}(\mu) \rVert_2^2 = \frac{1}{4}\sum_{j=1}^k \frac{\tilde{b}_j^2}{(\lambda_j - \mu)^2} = R^2. \tag{9.5}
# $$
#
# Trace $g(\mu)$ on the real line to see why finding $\mu$ is a straightforward 1-D root-finding problem:
#
# - Draper (1963) proved that the **global maximum** on the sphere $\lVert \mathbf{x} \rVert_2 = R$ always lives on the rightmost branch $\mu > \lambda_{\max}(\mathbf{B})$ ( where $\mathbf{B} - \mu\mathbf{I} _k$ is negative definite ), whereas the *global minimum* on the sphere always lives on the leftmost branch $\mu < \lambda_{\min}(\mathbf{B})$ ( where $\mathbf{B} - \mu\mathbf{I} _k$ is positive definite ).
# - Assuming the gradient has a nonzero component along the top eigenvector ( $\tilde{b} _k \neq 0$ ), watch what happens as $\mu$ sweeps rightward from just above $\lambda_{\max}$ out to $+\infty$: near $\mu \to \lambda_{\max}^+$, dividing by $(\lambda_{\max} - \mu)^2 \to 0$ sends $g(\mu) \to +\infty$; as $\mu \to +\infty$, every denominator grows huge and $g(\mu)$ decreases smoothly and strictly monotonically down to $0$. Therefore, $g(\mu) = R^2$ has **one unique root** $\mu^{\ast}(R) > \lambda_{\max}$ for every target radius $R > 0$, found to machine precision in a few dozen bisection steps.
# - **Physical bridge from steepest ascent to principal curvature:** At tiny radii $R \to 0^+$ ( huge $\mu \to +\infty$ ), $(\mathbf{B} - \mu\mathbf{I} _k)^{-1} \approx -\mu^{-1}\mathbf{I} _k$, so $\mathbf{x}^{\ast}(R) \approx R \mathbf{b} / \lVert \mathbf{b} \rVert_2$ initially follows *Chapter 06 linear steepest ascent*. As $R$ grows larger ( $\mu$ moves down toward $\lambda_{\max}^+$ ), the $(\lambda_{\max} - \mu)^{-1}$ denominator dominates Equation (9.5) and smoothly bends the recipe trajectory onto the most favorable curvature eigenvector $\mathbf{v} _k$.
#
# > **Advanced Corner Case — Boundary-Eigenspace Degeneracy ( the "Hard Case" ):**
# > What if the linear slope vector $\mathbf{b}$ happens to be strictly perpendicular to the top eigenvector $\mathbf{v} _k$, so $\tilde{b} _k = \mathbf{v} _k^\top \mathbf{b} = 0$? Then the $1 / (\lambda_{\max} - \mu)^2$ pole vanishes from Equation (9.5), so $g(\lambda_{\max}^+)$ reaches a finite ceiling $R_{\mathrm{crit}}^2 = \frac{1}{4}\sum_{\lambda_j < \lambda_{\max}} \tilde{b} _j^2 / (\lambda_j - \lambda_{\max})^2$ instead of $+\infty$. For any target radius $R \ge R_{\mathrm{crit}}$, $\mu^{\ast}$ pins right at the boundary $\mu^{\ast} = \lambda_{\max}$ while adding $\pm\sqrt{R^2 - R_{\mathrm{crit}}^2} \mathbf{v} _k$ along the nullspace of $(\mathbf{B} - \lambda_{\max}\mathbf{I} _k)$. Both `rsm.ridge_analysis` and our from-scratch solver below handle this exact corner case automatically.
#
# ### Stationary-Point Uncertainty Propagation via Bootstrap Clouds
#
# Under Gaussian experimental noise $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I} _N)$, OLS estimates $(\hat{\mathbf{b}}, \hat{\mathbf{B}})$ are unbiased and jointly normal, yet $\hat{\mathbf{x}} _s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ is a **nonlinear ratio** of correlated random variables. ( Box & Hunter 1954 derived an exact Fieller confidence region for $\mathbf{x} _s$, which opens into an unbounded hyperbola whenever $\hat{\mathbf{B}}$ is not significantly nonsingular. ) Resampling $B = 300$ to $500$ synthetic response vectors—either parametrically via $\mathbf{y}^{(b)} = \hat{\mathbf{y}} + \mathcal{N}(\mathbf{0}, s^2 \mathbf{I} _N)$ or nonparametrically from leverage-studentized residuals $\tilde{e} _u = e_u / \sqrt{1 - h_{uu}}$ —and recomputing $\hat{\mathbf{x}} _s^{(b)}$ directly visualizes how tightly the data localize the optimum along each principal axis.
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{b}, \mathbf{B}$ | Linear slope vector and symmetric quadratic matrix ( $B_{ij} = \beta_{ij}/2$ ) | Response units per coded unit / squared unit |
# | $\mathbf{x} _s, \hat{y} _s$ | Stationary point $-\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ and predicted stationary value | Coded units; physical response units |
# | $\lambda_j, \mathbf{v} _j, w_j$ | Eigenvalues of $\mathbf{B}$, orthonormal eigenvectors, and canonical coordinates | Response units; dimensionless unit vectors; coded units |
# | $R, \mu$ | Spherical trust radius $\lVert \mathbf{x} \rVert_2$ and Lagrangian ridge multiplier | Coded units ( $R \ge 0$ ); response units |
# | $\tilde{\mathbf{b}}, g(\mu)$ | Eigen-projected gradient $\mathbf{V}^\top \mathbf{b}$ and secular squared-norm curve | Response units; squared coded units |
#
# ### Complete Worked Arithmetic Example: Canonical Equation of Montgomery's Reactor
#
# Let us carry Montgomery's $k = 2$ reactor fit from Chapter 07 all the way to its explicit canonical form: $\hat{\beta} _0 = 79.940$, $\mathbf{b} = (0.995, 0.515)^\top$, and $\mathbf{B} = \begin{bmatrix} -1.376 & 0.125 \\ 0.125 & -1.001 \end{bmatrix}$ ( halving $\hat{\beta} _{12} = 0.250$ ):
#
# 1. **Stationary point and summit yield:** $\det(\mathbf{B}) = (-1.376)(-1.001) - (0.125)^2 = 1.3774 - 0.0156 = 1.3618$. Equation (9.1) gives:
#    $$\mathbf{x}_s = -\frac{1}{2(1.3618)}\begin{bmatrix} -1.001 & -0.125 \\ -0.125 & -1.376 \end{bmatrix}\begin{bmatrix} 0.995 \\ 0.515 \end{bmatrix} = -\frac{1}{2.7235}\begin{bmatrix} -1.0604 \\ -0.8330 \end{bmatrix} = \begin{bmatrix} 0.389 \\ 0.306 \end{bmatrix},$$
#    which decodes to $(85 + 5(0.389), 175 + 5(0.306)) = (86.95\ \mathrm{min}, 176.53\ \mathrm{^\circ C})$ at coded radius $\lVert \mathbf{x} _s \rVert_2 = \sqrt{0.389^2 + 0.306^2} = 0.495 < 1.414$, with summit height $\hat{y} _s = 79.940 + \frac{1}{2}(0.995 \times 0.389 + 0.515 \times 0.306) = 80.212\ \mathrm{wt\%}$ by Equation (9.2).
# 2. **Eigenvalues and unit eigenvectors:** Solving $\lambda^2 - \operatorname{tr}(\mathbf{B})\lambda + \det(\mathbf{B}) = \lambda^2 + 2.377\lambda + 1.3618 = 0$ gives $\lambda_1 = -1.414\ \mathrm{wt\%}$ and $\lambda_2 = -0.963\ \mathrm{wt\%}$. For $\lambda_1 = -1.414$, $(\mathbf{B} - \lambda_1\mathbf{I})\mathbf{v} _1 = \mathbf{0}$ requires $(-1.376 + 1.414)v_{11} + 0.125 v_{12} = 0.038 v_{11} + 0.125 v_{12} = 0 \implies v_{11} = -3.30 v_{12}$; normalizing to unit length gives $\mathbf{v} _1 = (-0.957, +0.290)^\top$, and perpendicularity gives $\mathbf{v} _2 = (-0.290, -0.957)^\top$.
# 3. **Complete canonical surface equation:** Defining $w_1 = -0.957(x_1 - 0.389) + 0.290(x_2 - 0.306)$ and $w_2 = -0.290(x_1 - 0.389) - 0.957(x_2 - 0.306)$ yields the diagonalized dome:
#
# $$
# \hat{y}(w_1, w_2) = 80.212 - 1.414 w_1^2 - 0.963 w_2^2\ \mathrm{wt\%}.
# $$
#
# Notice the physical insight encoded in $(\mathbf{v} _1, \mathbf{v} _2)$: $w_1$ loads $95.7\%$ on reaction time $x_1$ ( steeper curvature $-1.414\ \mathrm{wt\%}$ ), whereas $w_2$ loads $95.7\%$ on reaction temperature $x_2$ with positive time-temperature co-movement ( gentler curvature $-0.963\ \mathrm{wt\%}$, losing $32\%$ less yield per coded unit of drift ).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Let us implement both `canonical_scratch` and `ridge_max_sphere_scratch` ( using shift $\delta = \mu - \lambda_{\max} > 0$ so small differences near $\lambda_{\max}$ never suffer floating-point cancellation ) in pure NumPy, asserting machine-precision agreement with `rsm.canonical_analysis` and `rsm.ridge_analysis` on Montgomery's reactor, the 3D polymer viscosity saddle, and our analytical degenerate "hard case".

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

ca_v_summary = rsm.canonical_analysis(fit_v)
table(
    [
        ("Montgomery chemical yield [wt%]", ca_p["nature"], *np.pad(ca_p["eigenvalues"], (0, 1), constant_values=np.nan), ca_p["distance"]),
        ("Polymer melt viscosity [mPa s]", ca_v_summary["nature"], *ca_v_summary["eigenvalues"], ca_v_summary["distance"]),
    ],
    ["Dataset", "Classification", "lambda_1", "lambda_2", "lambda_3", "||x_s||_2 [coded]"],
    fmt="%.3f",
)

# %% [markdown]
# **Walkthrough of the two-dataset canonical summary table above:**
# - **Row 1 (`Montgomery chemical yield`):** Both eigenvalues are strictly negative ( $\lambda_1 = -1.414\ \mathrm{wt\%}$, $\lambda_2 = -0.963\ \mathrm{wt\%}$, `lambda_3 = nan` since $k = 2$ ), classifying the surface as a true concave `maximum`, and its stationary point sits comfortably near the middle of the design at $\lVert \mathbf{x} _s \rVert_2 = 0.495$ ( about one-third of the way out to the $\alpha = 1.414$ star perimeter ).
# - **Row 2 (`Polymer melt viscosity`):** Eigenvalues span both signs—two negative downward-curving directions ( $\lambda_1 = -5.234\ \mathrm{mPa \cdot s}$, $\lambda_2 = -1.880\ \mathrm{mPa \cdot s}$ ) and one strong positive upward-curving direction ( $\lambda_3 = +5.976\ \mathrm{mPa \cdot s}$ )—classifying the surface as a hyperbolic `saddle` whose zero-slope pass sits out at $\lVert \mathbf{x} _s \rVert_2 = 1.188$ ( coordinates $\mathbf{x} _s = (1.018, 0.174, 0.587)^\top$, predicted value $122.87\ \mathrm{mPa \cdot s}$ ).
#
# > **Numerical Watch-Outs:**
# > 1. **Never use an unbracketed root-finder on the secular equation:** Up to $2k$ real roots $\mu$ satisfy $\lVert \mathbf{x}(\mu) \rVert_2 = R$ in $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ across the eigenvalues of $\mathbf{B}$, corresponding to local minima and constrained saddle points on the sphere. Always bracket $\delta = \mu - \lambda_{\max} > 0$ strictly to the right of $\lambda_{\max}(\mathbf{B})$ for global maximization, and negate $(\beta_0, \mathbf{b}, \mathbf{B}) \mapsto (-\beta_0, -\mathbf{b}, -\mathbf{B})$ for global minimization.
# > 2. **Bidirectional eigenvector sign invariance:** If $\mathbf{v} _j$ is a unit eigenvector of $\mathbf{B}$, so is $-\mathbf{v} _j$, flipping the sign of $w_j$ while leaving $\lambda_j w_j^2$ unchanged. Always interpret $\pm\mathbf{v} _j$ together as an undirected line through $\mathbf{x} _s$.
# > 3. **Heavy Cauchy tails when a bootstrap eigenvalue crosses zero:** Whenever an intermediate eigenvalue $\lambda_j$ is modest relative to experimental noise, occasional bootstrap draws produce $\hat{\lambda} _j^{(b)} \approx 0$, causing $-\frac{1}{2}(\hat{\mathbf{B}}^{(b)})^{-1}\hat{\mathbf{b}}^{(b)}$ to exhibit heavy Cauchy-like outliers that inflate raw sample standard deviations ( Exercise 2 ). Report empirical $2.5\%$ to $97.5\%$ quantiles or interquartile ranges rather than $\pm 1.96 \mathrm{SD}$ intervals whenever any eigenvalue approaches zero.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Canonical Principal Axes, Parametric Bootstrap Clouds, and 3D Saddle Cross-Sections
#
# Let us visualize Montgomery's reactor optimum in natural process units alongside its orthogonal canonical axes $(w_1, w_2)$ and $400$ parametric Gaussian bootstrap realizations $\mathbf{y}^{(b)} \sim \mathcal{N}(\hat{\mathbf{y}}, s^2 \mathbf{I} _{13})$. In Panel (b), we slice the 3D polymer viscosity surface (`viscosity_ccd.csv`) directly along each of its three orthonormal eigenvectors $\mathbf{x}(w) = \mathbf{x} _s + w\mathbf{v} _j$ to watch Equation (9.3) reduce a 10-term 3D polynomial into three clean parabolas intersecting at $\hat{y} _s = 122.87\ \mathrm{mPa \cdot s}$.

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

fig, axes = figure(1, 2, width=7.8, height=3.6)

# Panel (a): Montgomery canonical axes and parametric bootstrap cloud in natural coordinates
ax0 = axes[0]
x_lin = np.linspace(-1.76, 1.76, 80)
X1g, X2g = np.meshgrid(x_lin, x_lin)
U1g, U2g = 85.0 + 5.0 * X1g, 175.0 + 5.0 * X2g
z_mc = (linmod.polynomial_matrix(np.column_stack([X1g.ravel(), X2g.ravel()]), fit_mc["terms"]) @ fit_mc["coef"]).reshape(X1g.shape)

cs0 = ax0.contour(U1g, U2g, z_mc, levels=10, cmap=JOSEY_CMAP, linewidths=1.2)
ax0.clabel(cs0, fmt="%.1f", fontsize=7.1)
th = np.linspace(0.0, 2.0 * np.pi, 180)
ax0.plot(85.0 + 5.0 * np.sqrt(2.0) * np.cos(th), 175.0 + 5.0 * np.sin(th) * np.sqrt(2.0), ":", color=COLORS["muted"], lw=1.1, label=r"Star circle ($\rho = \alpha$)")
ax0.scatter(boot_u_mc[:, 0], boot_u_mc[:, 1], s=11, color=COLORS["cerulean"], alpha=0.45, zorder=3, label=r"Bootstrap $\hat{\mathbf{u}}_s$ ($n = 400$)")

u_s = np.array([85.0, 175.0]) + 5.0 * ca_p["stationary_point"]
span_w = np.linspace(-1.45, 1.45, 2)
v1_axis, v2_axis = ca_p["eigenvectors"][:, 0], ca_p["eigenvectors"][:, 1]
ax0.plot(
    *(u_s[:, None] + 5.0 * np.outer(v1_axis, span_w)),
    "--",
    color=COLORS["crimson"],
    lw=1.5,
    zorder=4,
    label=rf"$w_1$ ($\lambda_1 = {ca_p['eigenvalues'][0]:.2f}$)",
)
ax0.plot(
    *(u_s[:, None] + 5.0 * np.outer(v2_axis, span_w)),
    "-.",
    color=COLORS["cobalt"],
    lw=1.5,
    zorder=4,
    label=rf"$w_2$ ($\lambda_2 = {ca_p['eigenvalues'][1]:.2f}$)",
)
ax0.scatter([u_s[0]], [u_s[1]], marker="*", s=115, color=COLORS["carmine"], edgecolor="white", linewidth=0.7, zorder=6)
ax0.set_xlim(76.2, 93.8)
ax0.set_ylim(166.2, 183.8)
ax0.set_aspect("equal")
panel_label(ax0, "(a)", "Canonical axes & optimum uncertainty")
ax0.set_xlabel(r"Reaction time $u_1$ (min)")
ax0.set_ylabel(r"Reaction temperature $u_2$ ($^{\circ}\mathrm{C}$)")
ax0.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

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
    ax1.plot(w_grid, yw, lw=1.75, color=eig_cols[j_idx], label=rf"$w_{j_idx+1}$: $\lambda_{j_idx+1} = {lam_j:+.2f}$ ({role})")

ax1.axhline(ca_v["predicted"], ls=":", color=COLORS["muted"], lw=1.0)
ax1.axvline(0.0, ls=":", color=COLORS["muted"], lw=1.0)
ax1.set_ylim(105.0, 155.0)
panel_label(ax1, "(b)", "Viscosity canonical saddle sections")
ax1.set_xlabel(r"Canonical displacement $w_j$ from $\mathbf{x}_s$ (coded)")
ax1.set_ylabel(r"Predicted melt viscosity ($\mathrm{mPa\cdot s}$)")
ax1.legend(loc="upper center", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch09_canonical_axes_and_bootstrap")

# %% [markdown]
# ### Constrained Ridge Analysis on the Three-Factor Polymer Viscosity Saddle
#
# For `viscosity_ccd.csv`, the unconstrained stationary point `ca_v["stationary_point"]` is a saddle pass located at coded radius $\lVert \mathbf{x} _s \rVert_2 = 1.19$ ( $1.188$ ): setting the extruder to $\mathbf{x} _s$ achieves neither peak melt strength for blow molding nor low viscosity for thin-wall injection molding. Calling `rsm.ridge_analysis` across $R \in [0.0, 1.682]$ —sweeping concentric spheres from the nominal operating center $\mathbf{0}$ out to the rotatable CCD star perimeter $\alpha = 8^{1/4} \approx 1.682$ —traces both the global maximum-viscosity ridge and global minimum-viscosity ridge, complete with pointwise $95\%$ confidence bands from `linmod.predict` and the optimal factor recipe $(T^{\ast}(R), S^{\ast}(R), A^{\ast}(R))$.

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

fig, axes = figure(1, 2, width=7.8, height=3.5)

ax0 = axes[0]
ax0.fill_between(r_locus, pred_hi["ci"][:, 0], pred_hi["ci"][:, 1], color=COLORS["peach"], alpha=0.75)
ax0.fill_between(r_locus, pred_lo["ci"][:, 0], pred_lo["ci"][:, 1], color=COLORS["ice"], alpha=0.80)
ax0.plot(r_locus, ridge_hi["predicted"], "-", color=COLORS["crimson"], lw=1.8, label=r"Maximum ridge ($\pm 95\%$ CI)")
ax0.plot(r_locus, ridge_lo["predicted"], "--", color=COLORS["cobalt"], lw=1.8, label=r"Minimum ridge ($\pm 95\%$ CI)")
ax0.axvline(8.0**0.25, ls=":", color=COLORS["muted"], lw=1.1, label=r"Star perimeter ($R = 1.682$)")
ax0.set_xlim(0.0, 1.73)
panel_label(ax0, "(a)", "Constrained viscosity ridge bounds")
ax0.set_xlabel(r"Allowable coded radius $R = \|\mathbf{x}\|_2$")
ax0.set_ylabel(r"Predicted viscosity ($\mathrm{mPa\cdot s}$)")
ax0.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

ax1 = axes[1]
coord_specs = [
    (0, r"Temperature $T^{\ast}(R)$", COLORS["crimson"], "-"),
    (1, r"Shear rate $S^{\ast}(R)$", COLORS["cobalt"], "--"),
    (2, r"Additive $A^{\ast}(R)$", COLORS["plum"], "-."),
]
for c_idx, lbl_c, col_c, ls_c in coord_specs:
    ax1.plot(r_locus, ridge_hi["x"][:, c_idx], ls=ls_c, color=col_c, lw=1.75, label=lbl_c)
ax1.axhline(0.0, ls=":", color=COLORS["muted"], lw=0.9)
ax1.set_xlim(0.0, 1.73)
ax1.set_ylim(-1.78, 1.45)
panel_label(ax1, "(b)", "Optimal factor settings (max ridge)")
ax1.set_xlabel(r"Allowable coded radius $R = \|\mathbf{x}\|_2$")
ax1.set_ylabel(r"Optimal coded setting $x_j^{\ast}(R)$")
ax1.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch09_ridge_analysis_viscosity")

# %% [markdown]
# ### Column-by-Column Walkthrough of the Viscosity Ridge Trace Table Above
#
# Read across the five sampled spheres `Radius R = 0.000, 0.396, 0.841, 1.286, 1.682` to see how ridge analysis guides an extruder operator far more intelligently than naive linear steepest ascent:
#
# - **At `R = 0.000`** ( nominal center $(0, 0, 0)$ ): Both `Max visc` and `Min visc` start at the fitted intercept $118.707\ \mathrm{mPa \cdot s}$.
# - **At small step `R = 0.396`:** The optimal maximum-viscosity recipe `(T*, S*, A*) = (+0.194, -0.344, +0.032)` steps roughly proportionally to the linear gradient $\hat{\mathbf{b}} = (+8.625, -6.572, +1.173)$ ( raising temperature $T$ and lowering shear rate $S$ ), lifting viscosity to $122.876\ \mathrm{mPa \cdot s}$.
# - **Curvature takeover from `R = 0.841` to `R = 1.682`:** Inspect column `T* (max)` closely. A naive linear steepest-ascent ray would keep pushing temperature $T$ higher and higher as $R$ grows. Instead, `T* (max)` *peaks near `+0.194` and bends backward down to `+0.076` at `R = 1.682`*, while `S* (max)` plunges all the way to `-1.680` and `A* (max)` stays near zero (`-0.017`). Why? Because temperature has *negative* pure-quadratic curvature ( $\hat{\beta} _{TT} = -4.825$ ) and a positive `TS` cross-product ( $+4.019$, which penalizes positive $T$ when $S$ is negative ), whereas shear rate has strong *positive* pure-quadratic curvature ( $\hat{\beta} _{SS} = +5.565$, aligned with the rising eigenvector $\mathbf{v} _3 = (-0.185, -0.980, -0.068)^\top$ ). At the star boundary $R = 1.682$, the ridge solver unlocks $145.578\ \mathrm{mPa \cdot s}$ on the maximum branch ( and $87.279\ \mathrm{mPa \cdot s}$ on the minimum branch ) without ever stepping outside the experimentally validated sphere.
#
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch09_canonical_axes_and_bootstrap`, left, Tier 3 benchmark on `montgomery_chemical_ccd`):**
#   The rotated canonical axes $w_1$ ( dashed crimson, steeper drop $\lambda_1 = -1.41\ \mathrm{wt\%}$ ) and $w_2$ ( dash-dot cobalt, gentler tolerance crest $\lambda_2 = -0.96\ \mathrm{wt\%}$ ) align orthogonally with the minor and major principal axes of the elliptical yield contours. Notice how the 400-point parametric bootstrap cloud of $\hat{\mathbf{u}} _s$ stretches wider along the flatter $w_2$ axis ( $95\%$ intervals $u_1 \in [86.56, 87.38]\ \mathrm{min}$, $u_2 \in [175.95, 177.20]\ \mathrm{^\circ C}$ ) while remaining $100\%$ enclosed inside the dotted $\alpha = \sqrt{2}$ star circle.
# - **Figure 1b (`ch09_canonical_axes_and_bootstrap`, right, Tier 2 recovery on `viscosity_ccd.csv`):**
#   Slicing the 3D viscosity polynomial through $\mathbf{x} _s$ along eigenvectors $\mathbf{v} _1$ ( $\lambda_1 = -5.23\ \mathrm{mPa \cdot s}$ ) and $\mathbf{v} _2$ ( $\lambda_2 = -1.88\ \mathrm{mPa \cdot s}$ ) produces two downward-opening parabolas, whereas slicing along $\mathbf{v} _3$ ( $\lambda_3 = +5.98\ \mathrm{mPa \cdot s}$, dominated $98\%$ by shear rate $S$ ) produces an upward-opening parabola rising toward $140\ \mathrm{mPa \cdot s}$ —making the 3D saddle structure visually unmistakable.
# - **Figure 2a (`ch09_ridge_analysis_viscosity`, left, constrained Hoerl-Draper optima):**
#   Starting from $118.7\ \mathrm{mPa \cdot s}$ at $R = 0$, the maximum-viscosity ridge climbs to $145.6\ \mathrm{mPa \cdot s}$ at the star perimeter $R = 1.682$, while the minimum-viscosity ridge descends to $87.3\ \mathrm{mPa \cdot s}$. Because the underlying CCD is rotatable, the width of the shaded $95\%$ confidence band depends strictly on radius $R$.
# - **Figure 2b (`ch09_ridge_analysis_viscosity`, right, recipe coordinates along the maximum ridge):**
#   Plots the three coded factor coordinates $(T^{\ast}(R), S^{\ast}(R), A^{\ast}(R))$ from our ridge table across $R \in [0, 1.682]$, showing visually how $T^{\ast}(R)$ rises initially with linear slope and then bends back toward zero as quadratic shear structuring $S^{\ast}(R) \to -1.68$ takes command.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Recommending an extrapolated stationary point** | Near-zero eigenvalue $\lambda_j \approx 0$ shoots $-\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ out to $\lVert \mathbf{x} _s \rVert_2 = 4.5 \gg \alpha$ | Compare `ca["distance"]` against experimental design radius $\alpha$ | Never extrapolate $\mathbf{x} _s$; follow `rsm.ridge_analysis` out to $R = \alpha$ and center a follow-up block near $\mathbf{x}^{\ast}(\alpha)$ |
# | **Mistaking a saddle pass for a target optimum** | Solving $\nabla\hat{y} = \mathbf{0}$ without auditing eigenvalue signs of $\mathbf{B}$ | `ca["eigenvalues"]` contains mixed signs (`ca["nature"] == "saddle"`) | Optimize on bounded spheres $R \le \alpha$ via `rsm.ridge_analysis(fit, radii, maximize=...)` |
# | **Omitting the one-half factor on off-diagonal Hessian entries** | Placing raw $\hat{\beta} _{ij}$ instead of $\hat{\beta} _{ij}/2$ into $\mathbf{B}$ doubles cross-twist | Check that $\mathbf{b} + 2\mathbf{B}\mathbf{x} _s = \mathbf{0}$ matches finite-difference slopes of `linmod.predict` | Always extract $(\hat{\beta} _0, \mathbf{b}, \mathbf{B})$ via `rsm.coefficient_matrices` |
# | **Over-tightening every control loop equally** | Treating an elongated ridge crest ( $\lvert \lambda_1 \rvert \gg \lvert \lambda_2 \rvert$ ) as an isotropic target | Eigenvalue ratio $\lvert \lambda_1 / \lambda_2 \rvert > 5$ in canonical form | Tighten feedback control along steep eigenvector $\mathbf{v} _1$ and exploit flat valley $\mathbf{v} _2$ to cut cost or energy |
#
# ### Key Takeaways
#
# - Canonical analysis shifts the origin to $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ ( eliminating linear slopes ) and rotates onto the eigenvectors of $\mathbf{B}$ ( eliminating interaction cross-terms ), turning a `p`-term polynomial into $k$ decoupled 1-D parabolas $\hat{y} = \hat{y} _s + \sum_{j=1}^k \lambda_j w_j^2$.
# - Hoerl-Draper ridge analysis solves $(\mathbf{B} - \mu\mathbf{I} _k)\mathbf{x} = -\frac{1}{2}\mathbf{b}$ on the monotone secular branch $\mu > \lambda_{\max}(\mathbf{B})$ for global maximization ( and $\mu < \lambda_{\min}(\mathbf{B})$ for global minimization ), connecting linear steepest ascent at small $R$ smoothly to dominant-eigenvector curvature at large $R$.
# - Always pair any reported interior stationary point $\mathbf{x} _s$ with a bootstrap uncertainty cloud and restrict operational recipe recommendations to the experimentally supported sphere $R \le \alpha$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Suppose a two-factor yield surface has eigenvalues lambda_1 = -4.2 wt% and lambda_2 = -0.04 wt%, with x_s inside the design region. What does this geometry mean for plant operation?</strong></summary>
#
# Because $\lvert \lambda_2 \rvert$ is over a hundred times smaller than $\lvert \lambda_1 \rvert$, the surface forms an almost flat *stationary ridge* crest aligned with eigenvector $\mathbf{v} _2$. Drifting by $1.0$ coded unit along $\mathbf{v} _1$ sacrifices $4.2\ \mathrm{wt\%}$ yield, whereas sliding a full $1.0$ coded unit along $\mathbf{v} _2$ loses only $0.04\ \mathrm{wt\%}$. Plant engineers should regulate the $\mathbf{v} _1$ combination tightly while sliding along $\mathbf{v} _2$ toward lower temperature or shorter batch time to minimize operating cost at full yield.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why must the Lagrange multiplier mu satisfy mu > lambda_max(B) to guarantee a global maximum on the sphere ||x||_2 = R (assuming nonzero gradient projection onto the top eigenspace)?</strong></summary>
#
# Projected onto the tangent space of the sphere at a stationary pair $(\mathbf{x}, \mu)$, second-order sufficiency for a maximum requires the shifted Hessian $\mathbf{B} - \mu\mathbf{I} _k$ to be negative semidefinite, so $\lambda_j - \mu \le 0$ for every eigenvalue $\lambda_j$ of $\mathbf{B}$. Draper (1963) proved an even stronger global identity: for any two solutions $(\mathbf{x} _1, \mu_1)$ and $(\mathbf{x} _2, \mu_2)$ of $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ lying on the exact same sphere $\lVert \mathbf{x} \rVert_2 = R$, $\hat{y}(\mathbf{x} _1) - \hat{y}(\mathbf{x} _2) = \frac{1}{2}(\mu_1 - \mu_2)\lVert \mathbf{x} _1 - \mathbf{x} _2 \rVert_2^2$, proving that the unique root with largest $\mu > \lambda_{\max}$ strictly beats every other stationary point on the sphere.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why did the bootstrap cloud of x_s in Figure 1a stretch widest along the w_2 eigenvector rather than isotropically, even though Montgomery's CCD is rotatable?</strong></summary>
#
# Rotatability makes prediction variance $\operatorname{Var}[\hat{y}(\mathbf{x})]$ and linear gradient uncertainty isotropic across compass directions, but in canonical coordinates the stationary-point offset error obeys $\delta w_j \approx -\delta \tilde{b} _j / (2\lambda_j)$. Dividing isotropic slope noise $\delta \tilde{b} _j$ by a shallower curvature magnitude $\lvert \lambda_2 \rvert = 0.963 < \lvert \lambda_1 \rvert = 1.414$ stretches positional uncertainty widest along the flatter $w_2$ crest.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Evaluate the predicted viscosity surface (`viscosity_ccd.csv`) along the rising eigenvector $\mathbf{v} _3$ ( $\lambda_3 > 0$ ) and most-negative falling eigenvector $\mathbf{v} _1$ ( $\lambda_1 < 0$ ) across $t \in [-1.5, +1.5]$ via $\mathbf{x}(t) = \mathbf{x} _s + t\mathbf{v} _j$. Assert to machine precision ( `atol=1e-11` ) that `linmod.predict` along both rays equals the exact canonical parabola $\hat{y} _s + \lambda_j t^2$ and that the finite-difference second derivative $d^2\hat{y}/dt^2$ equals $2\lambda_j$.
# 2. **[Diagnose]** Run a 300-replicate studentized-residual bootstrap ( $\tilde{e} _u = e_u / \sqrt{1 - h_{uu}}$, centered to mean zero ) on `viscosity_ccd.csv`, refitting `rsm.second_order_fit` and `rsm.canonical_analysis` on each replicate. Assert that the surface is classified as a `"saddle"` in more than $98\%$ of bootstrap replicates, compare the coordinate standard deviations ( and interquartile ranges ) of $\hat{\mathbf{x}} _s^{(b)}$ against those of the constrained maximum-ridge point $\hat{\mathbf{x}}^{\ast,(b)}(R = 1.2)$ at fixed radius $R = 1.2$, and explain why the ridge recommendation is orders of magnitude stabler than $\hat{\mathbf{x}} _s$.
# 3. **[Extend]** Implement constrained minimum-and-maximum ridge analysis from scratch via bisection on $\mu > \lambda_{\max}(\mathbf{B})$ ( for maximization ) and $\mu < \lambda_{\min}(\mathbf{B})$ ( for minimization ) using $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$, and assert agreement within `atol=1e-6` against `rsm.ridge_analysis` on `models.montgomery_chemical_ccd()` across $R \in \{0.20, 0.35, 0.495, 0.80, 1.20\}$. Verify numerically that as $R \to \lVert \mathbf{x} _s \rVert_2 \approx 0.495$, $\mu^{\ast}(R) \to 0$ so the constrained maximum ridge passes seamlessly through the unconstrained interior maximum $\mathbf{x} _s$.
#
# Complete step-by-step derivations, annotated verification code, and result walkthroughs appear in the [Worked Solutions](../solutions/09_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., & Draper, N. R. (2007). *Response Surfaces, Mixtures, and Ridge Analyses* (2nd ed., Chapters 6 & 10). Wiley.
# - Box, G. E. P., & Hunter, J. S. (1954). A confidence region for the solution of a set of simultaneous equations with an application to experimental design. *Biometrika*, 41(1/2), 190–199.
# - Draper, N. R. (1963). "Ridge analysis" of response surfaces. *Technometrics*, 5(4), 469–479.
# - Hoerl, A. E. (1959). Optimum solution of many variables equations. *Chemical Engineering Progress*, 55(11), 69–78.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapter 6). Wiley.
