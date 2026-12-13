# %% [markdown]
# # 06 · Centre Points, Curvature Testing, and the Path of Steepest Ascent
#
# Screening narrows a long list of candidate controls down to two to four active drivers, yet the current plant operating window almost always sits on a sloping flank far from the economic optimum. Fitting an expensive twenty-run quadratic design on a remote hillside wastes experimental budget mapping local slope rather than locating the summit. Sequential response-surface methodology—introduced by Box & Wilson (1951)—divides optimization into two distinct phases: an inexpensive first-order exploration that climbs rapidly up the local gradient, followed by a second-order design deployed only after the slope flattens and surface curvature becomes statistically significant.
#
# Replicated center points provide the bridge between these two phases. Adding three to five runs at the center of a two-level factorial leaves every orthogonal main-effect and interaction estimate algebraically unchanged, supplies an independent model-free estimate of pure experimental error variance without replicating all $2^k$ corners, and isolates the sum of pure-quadratic curvatures in a single-degree-of-freedom F-test. When curvature is negligible, the fitted first-order plane defines the path of steepest ascent—subject to a critical scaling caveat every process engineer must master: changing the physical half-ranges used to code the factors rotates the search trajectory in physical operating space.
#
# **Prerequisites:** [Chapter 01](../notebooks/01_two_level_factorials.ipynb) (orthogonal two-level factorials) and [Chapter 05](../notebooks/05_screening_designs.ipynb) (screening designs and omitted-variable bias).
# **Estimated time:** 70 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Prove** that appending $n_C$ center runs at $\mathbf{x} = \mathbf{0}$ preserves orthogonality and leaves all $2^k$ main-effect and interaction slopes unchanged while estimating $\sum_{j=1}^k \beta_{jj}$ via $\bar{y} _F - \bar{y} _C$.
# 2. **Derive** the single-degree-of-freedom curvature sum of squares $SS_{\mathrm{curv}}$ and pure-error F-test on $(1, n_C - 1)$ degrees of freedom to decide between planar climbing and second-order augmentation.
# 3. **Formulate** the Box-Wilson Lagrangian steepest-ascent direction $\Delta \mathbf{x} \propto \hat{\mathbf{b}}$ and demonstrate algebraically and numerically how rescaling natural half-ranges $\Delta u_j$ rotates the physical ascent path by $(\Delta u_j)^2$.
# 4. **Design** noise-resilient sequential climbs (`sq.steepest_ascent_path`, `sq.climb`) comparing step sizes and stopping rules on a catalytic reactor yield surface (`models.hill_process`) and diagnosing planarity on the coating screen (`screening_2k7_3.csv`).
#
# ### Engineering Context
#
# Two process examples anchor our sequential optimization workflow:
#
# - **Catalytic reactor yield climb (`models.hill_process`, Tier 2 synthetic response-surface simulator):** A continuous stirred catalytic reactor converts feed into product yield $y$ in $\mathrm{wt\%}$ as a function of two dominant controls identified during screening: mean residence time $u_1$ in $\mathrm{min}$ ( initial center $u_{1,0} = 22.5\ \mathrm{min}$, half-range $\Delta u_1 = 5.0\ \mathrm{min}$ ) and jacket temperature $u_2$ in $\mathrm{^\circ C}$ ( initial center $u_{2,0} = 165.0\ \mathrm{^\circ C}$, half-range $\Delta u_2 = 10.0\ \mathrm{^\circ C}$ ). In global benchmark coordinates $\mathbf{z} = ((u_1 - 30)/10, (u_2 - 150)/10)^\top$, the initial window centers at $\mathbf{z} _0 = (-1.5, +1.5)$ under reference half-width $0.5$, well away from the true yield peak of $85.0\ \mathrm{wt\%}$ at $\mathbf{z} _{\mathrm{opt}} = (+2.3, -1.1)$, with run-to-run measurement noise $\sigma = 0.8\ \mathrm{wt\%}$.
# - **Roll-to-roll coating screen follow-up (`screening_2k7_3.csv`, Tier 2 synthetic recovery dataset):** Before moving oven temperature $A$, plasma power $D$, and curing airflow $F$ after Chapter 05's 16-run $2^{7-3} _{\mathrm{IV}}$ screen, the three center coils ( runs 17–19, adhesion in $\mathrm{N/cm}$ ) test whether the operating region is already curved or ready for a first-order move.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Orthogonality Preservation and Pure-Quadratic Isolation via Center Runs
#
# Map natural process variables $u_j$ around the current local operating center $u_{j,0}$ with half-range $\Delta u_j > 0$ into local coded coordinates $x_j \in [-1, +1]$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \quad j = 1, \dots, k. \tag{6.1}
# $$
#
# Consider an orthogonal two-level factorial ( or fractional factorial of Resolution $\ge \mathrm{III}$ ) comprising $n_F$ corner runs $\mathbf{x} _u \in \{-1, +1\}^k$ ( $u = 1, \dots, n_F$ ) augmented with $n_C \ge 2$ replicated runs at the center $\mathbf{x} _u = \mathbf{0}$ ( $u = n_F + 1, \dots, N$, where $N = n_F + n_C$ ). Suppose the true local response follows a second-order Taylor expansion:
#
# $$
# y(\mathbf{x}) = \beta_0 + \sum_{j=1}^k \beta_j x_j + \sum_{1 \le j < l \le k} \beta_{jl} x_j x_l + \sum_{j=1}^k \beta_{jj} x_j^2 + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma^2). \tag{6.2}
# $$
#
# Appending $n_C$ rows of zeros to the factorial columns $x_{uj}$ and $x_{uj}x_{ul}$ adds zero to every column sum $\sum_{u=1}^N x_{uj} = 0$, zero to every sum of squares $\sum_{u=1}^N x_{uj}^2 = n_F$, and zero to every inner product with the response $\sum_{u=1}^N x_{uj} y_u = \sum_{u=1}^{n_F} x_{uj} y_u$. Consequently, ordinary least-squares estimates of all main effects $\hat{\beta} _j$ and two-factor interactions $\hat{\beta} _{jl}$ are **completely invariant to the addition of center runs**.
#
# Meanwhile, evaluate the expected sample averages of the $n_F$ factorial runs ( $\bar{y} _F = n_F^{-1}\sum_{u=1}^{n_F} y_u$ ) and the $n_C$ center runs ( $\bar{y} _C = n_C^{-1}\sum_{m=1}^{n_C} y_{C,m}$ ). At the center $\mathbf{x} = \mathbf{0}$, every linear, interaction, and quadratic term vanishes, giving $\mathbb{E}[\bar{y} _C] = \beta_0$. Across the $n_F$ corner runs, $x_{uj}^2 = (\pm 1)^2 = 1$ for every $u$ and $j$, while $\sum_{u=1}^{n_F} x_{uj} = 0$ and ( provided no defining word has length $2$, i.e., Resolution $\ge \mathrm{III}$ ) $\sum_{u=1}^{n_F} x_{uj}x_{ul} = 0$. Averaging Equation (6.2) over the corners therefore gives $\mathbb{E}[\bar{y} _F] = \beta_0 + \sum_{j=1}^k \beta_{jj}$. Subtracting the two sample means isolates the exact trace of the pure-quadratic Hessian diagonal:
#
# $$
# \mathbb{E}[\bar{y}_F - \bar{y}_C] = \sum_{j=1}^k \beta_{jj}, \quad \operatorname{Var}(\bar{y}_F - \bar{y}_C) = \sigma^2\left(\frac{1}{n_F} + \frac{1}{n_C}\right) = \sigma^2 \frac{n_F + n_C}{n_F n_C}. \tag{6.3}
# $$
#
# Standardizing $(\bar{y} _F - \bar{y} _C)$ by its variance factor yields the single-degree-of-freedom curvature sum of squares $SS_{\mathrm{curv}}$, which is tested against the model-free pure-error sample variance $s_{\mathrm{pure}}^2$ computed strictly from the $n_C$ true replicates at $\mathbf{x} = \mathbf{0}$:
#
# $$
# SS_{\mathrm{curv}} = \frac{n_F n_C (\bar{y}_F - \bar{y}_C)^2}{n_F + n_C}, \quad s_{\mathrm{pure}}^2 = \frac{1}{n_C - 1}\sum_{m=1}^{n_C} (y_{C,m} - \bar{y}_C)^2, \quad F_{\mathrm{curv}} = \frac{SS_{\mathrm{curv}}}{s_{\mathrm{pure}}^2} \sim F_{1, n_C - 1}. \tag{6.4}
# $$
#
# Notice a structural subtlety of Equation (6.3): center runs test only the *sum* $\sum_{j=1}^k \beta_{jj}$. On a symmetric saddle where $\beta_{11} = +4.0$ and $\beta_{22} = -4.0$, $\mathbb{E}[\bar{y} _F - \bar{y} _C] = 0$ even though individual directions curve strongly.
#
# ### Box-Wilson Steepest Ascent and the Natural-Scale Rotation Watch-Out
#
# When $F_{\mathrm{curv}}$ does not reject planarity and at least one linear slope $\hat{b} _j$ is large relative to its standard error $\sqrt{s_{\mathrm{pure}}^2 / n_F}$, we approximate the response locally by the fitted plane $\hat{y}(\mathbf{x}) = \hat{\beta} _0 + \hat{\mathbf{b}}^\top \mathbf{x}$. Seeking the point $\mathbf{x}$ on a coded sphere of radius $\rho > 0$ ( $\mathbf{x}^\top \mathbf{x} = \rho^2$ ) that maximizes $\hat{y}(\mathbf{x})$, we form the Lagrangian $\mathcal{L}(\mathbf{x}, \lambda) = \hat{\beta} _0 + \hat{\mathbf{b}}^\top \mathbf{x} - \lambda(\mathbf{x}^\top \mathbf{x} - \rho^2)$. Setting $\nabla_{\mathbf{x}}\mathcal{L} = \hat{\mathbf{b}} - 2\lambda \mathbf{x} = \mathbf{0}$ with $\lambda > 0$ yields the **path of steepest ascent** in coded units:
#
# $$
# \Delta \mathbf{x} = \frac{\rho}{\lVert \hat{\mathbf{b}} \rVert_2}\hat{\mathbf{b}} \propto \hat{\mathbf{b}}, \quad \text{or normalized to reference factor } j^{\ast} = \arg\max_j \lvert \hat{b}_j \rvert: \quad \Delta x_j = s \frac{\hat{b}_j}{\lvert \hat{b}_{j^{\ast}} \rvert}, \tag{6.5}
# $$
#
# where $s > 0$ is the coded step size in the dominant factor $j^{\ast}$ ( typically $s = 0.5$ to $1.0$ coded units per step ).
#
# Why is steepest ascent **scale-dependent**? Suppose the physical plane in natural process variables is $y(\mathbf{u}) = \gamma_0 + \sum_{j=1}^k \gamma_j (u_j - u_{j,0})$, where $\gamma_j = \partial y / \partial u_j$ has invariant physical dimensions ( e.g. $\mathrm{wt\% / min}$ or $\mathrm{wt\% / ^\circ C}$ ). Substituting $u_j - u_{j,0} = \Delta u_j x_j$ shows that the coded slope equals $b_j = \gamma_j \Delta u_j$. Stepping proportionally to $b_j$ in coded space ( $\Delta x_j = \alpha b_j = \alpha \gamma_j \Delta u_j$ ) translates into natural physical increments $\Delta u_j = \Delta u_j \Delta x_j$:
#
# $$
# \Delta u_j = \Delta u_j (\alpha b_j) = \alpha \gamma_j (\Delta u_j)^2 \implies \frac{\Delta u_1}{\Delta u_2} = \frac{\gamma_1}{\gamma_2}\left(\frac{\Delta u_1}{\Delta u_2}\right)^2. \tag{6.6}
# $$
#
# Equation (6.6) reveals that the physical step ratio scales with the **square** of the analyst's chosen half-ranges $(\Delta u_1 / \Delta u_2)^2$. Doubling $\Delta u_1$ while holding $\Delta u_2$ fixed multiplies $\Delta u_1 / \Delta u_2$ by four, rotating the physical search vector toward $u_1$. Choosing sensible half-ranges $\Delta u_j$ that reflect roughly comparable engineering effort or expected process sensitivity is therefore part of defining the Euclidean metric of steepest ascent.
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u_j, u_{j,0}, \Delta u_j$ | Natural factor setting, local center, and half-range | Process units ( $\mathrm{min}$, $\mathrm{^\circ C}$, $\mathrm{kW}$ ) |
# | $x_j$ | Local coded coordinate $(u_j - u_{j,0}) / \Delta u_j$ | Dimensionless, $[-1, +1]$ on initial cube |
# | $n_F, n_C$ | Number of factorial corner runs and replicated center runs | Positive integers ( $n_C \ge 2$ ) |
# | $\bar{y} _F, \bar{y} _C$ | Mean response over factorial corners and over center replicates | Response units ( $\mathrm{wt\%}$ or $\mathrm{N/cm}$ ) |
# | $SS_{\mathrm{curv}}, s_{\mathrm{pure}}^2$ | Curvature sum of squares ( 1 df ) and center pure-error variance | Squared response units ( $\mathrm{wt\%^2}$ ) |
# | $\gamma_j, b_j$ | Physical gradient $\partial y / \partial u_j$ and coded slope $\gamma_j \Delta u_j$ | Response per natural unit; response per coded unit |
# | $s, \Delta \mathbf{x}, \Delta \mathbf{u}$ | Dominant-factor coded step and step vectors in coded and natural space | Coded units; natural process units |
#
# ### Worked Arithmetic Example: Curvature Test and Scale-Induced Path Rotation
#
# Suppose a $2^2$ reactor design ( $n_F = 4$ ) near a summit records factorial average $\bar{y} _F = 80.50\ \mathrm{wt\%}$, while $n_C = 4$ center replicates give $\{84.10, 84.90, 84.30, 84.70\}\ \mathrm{wt\%}$ with mean $\bar{y} _C = 84.50\ \mathrm{wt\%}$. The pure-error sample variance on $n_C - 1 = 3$ degrees of freedom is:
#
# - $s_{\mathrm{pure}}^2 = [(-0.4)^2 + (0.4)^2 + (-0.2)^2 + (0.2)^2] / 3 = 0.40 / 3 = 0.1333\ \mathrm{wt\%^2}$.
# - From Equation (6.4), $SS_{\mathrm{curv}} = \frac{4 \times 4 \times (80.50 - 84.50)^2}{4 + 4} = 2.0 \times 16.0 = 32.0\ \mathrm{wt\%^2}$, giving $F_{\mathrm{curv}} = 32.0 / 0.1333 = 240.0$ ( critical $F_{0.05; 1, 3} = 10.13$ ), decisively diagnosing concave summit curvature ( $\hat{\beta} _{11} + \hat{\beta} _{22} = -4.0\ \mathrm{wt\%}$ ).
#
# Conversely, on a planar flank with physical slopes $\gamma_1 = +0.60\ \mathrm{wt\% / min}$ and $\gamma_2 = -0.40\ \mathrm{wt\% / ^\circ C}$:
#
# - Under Baseline Coding A ( $\Delta u_1 = 5\ \mathrm{min}$, $\Delta u_2 = 10\ \mathrm{^\circ C}$ ), coded slopes are $b_1 = 0.60 \times 5 = +3.0\ \mathrm{wt\%}$ and $b_2 = -0.40 \times 10 = -4.0\ \mathrm{wt\%}$. Moving $s = 1.0$ coded unit in dominant factor $x_2$ gives $\Delta x_2 = -1.0$, $\Delta x_1 = +3.0 / 4.0 = +0.75$, or physical step $(\Delta u_1, \Delta u_2) = (+3.75\ \mathrm{min}, -10.0\ \mathrm{^\circ C})$, a ratio $\Delta u_1 / \Delta u_2 = -0.375\ \mathrm{min / ^\circ C}$.
# - Under Rescaled Coding B ( $\Delta u_1' = 10\ \mathrm{min}$, $\Delta u_2 = 10\ \mathrm{^\circ C}$ ), $b_1' = 0.60 \times 10 = +6.0\ \mathrm{wt\%}$ while $b_2' = -4.0\ \mathrm{wt\%}$. Now $x_1$ dominates: $\Delta x_1' = +1.0$, $\Delta x_2' = -4.0 / 6.0 = -2/3$, giving physical step $(\Delta u_1', \Delta u_2') = (+10.0\ \mathrm{min}, -6.667\ \mathrm{^\circ C})$, which yields a ratio $\Delta u_1' / \Delta u_2' = -1.50\ \mathrm{min / ^\circ C}$, or $4 \times (-0.375)$ as predicted by Equation (6.6).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We implement both the single-degree-of-freedom center-point curvature test and the dominant-factor steepest-ascent generator in pure NumPy, verifying machine-precision agreement with `fa.curvature_test`, `sq.steepest_ascent_path`, slope invariance under center-point augmentation, and our worked arithmetic identities.

# %%
from engdoe import datasets, factorial as fa, linmod, models, rsm, sequential as sq, special as sf


def curvature_test_scratch(y_fact: np.ndarray, y_cent: np.ndarray) -> dict:
    """Single-df center-point curvature test against pure error from center replicates."""
    yf = np.asarray(y_fact, dtype=float)
    yc = np.asarray(y_cent, dtype=float)
    nf, nc = len(yf), len(yc)
    diff = float(yf.mean() - yc.mean())
    ss_curv = nf * nc * (diff**2) / (nf + nc)
    s2_pure = float(yc.var(ddof=1))
    f_stat = ss_curv / s2_pure
    p_val = float(sf.f_sf(f_stat, 1, nc - 1))
    return {"ss_curvature": ss_curv, "s2_pure": s2_pure, "F": f_stat, "p": p_val, "difference": diff}


def steepest_ascent_scratch(coef: np.ndarray, step: float = 1.0, n_steps: int = 10) -> np.ndarray:
    """Normalized coded steepest-ascent coordinates stepping `step` units in argmax |b_j|."""
    b = np.asarray(coef, dtype=float)
    j_dom = int(np.argmax(np.abs(b)))
    delta_x = (b / abs(b[j_dom])) * float(step)
    return np.array([m * delta_x for m in range(n_steps + 1)])


# 1. Verify worked arithmetic curvature test and package agreement
yf_hand = np.array([79.0, 81.0, 80.0, 82.0])  # mean 80.50 wt%
yc_hand = np.array([84.10, 84.90, 84.30, 84.70])  # mean 84.50 wt%
c_scratch = curvature_test_scratch(yf_hand, yc_hand)
c_pkg = fa.curvature_test(fa.full_factorial(2), yf_hand, yc_hand)

assert np.isclose(c_scratch["ss_curvature"], 32.0, atol=1e-12)
assert np.isclose(c_scratch["F"], 240.0, atol=1e-10)
assert np.isclose(c_scratch["F"], c_pkg["F"], rtol=1e-13) and np.isclose(c_scratch["p"], c_pkg["p"], rtol=1e-13)

# 2. Verify main-effect and interaction invariance when center points are appended to a 2^2 design
X_corners = fa.full_factorial(2).astype(float)
X_with_ctr = np.vstack([X_corners, np.zeros((4, 2))])
M_c = np.column_stack([np.ones(4), X_corners, X_corners[:, 0] * X_corners[:, 1]])
M_aug = np.column_stack([np.ones(8), X_with_ctr, X_with_ctr[:, 0] * X_with_ctr[:, 1]])
b_corners = linmod.fit(M_c, yf_hand)["coef"]
b_aug = linmod.fit(M_aug, np.r_[yf_hand, yc_hand])["coef"]
assert np.allclose(b_corners[1:], b_aug[1:], atol=1e-12), "Center runs must leave factorial slopes identical"

# 3. Verify worked natural-scale rotation factor of (10 / 5)^2 = 4.0 and match sq.steepest_ascent_path
gamma_phys = np.array([0.60, -0.40])
du_A, du_B = np.array([5.0, 10.0]), np.array([10.0, 10.0])
path_A = steepest_ascent_scratch(gamma_phys * du_A, step=1.0, n_steps=5)
path_B = steepest_ascent_scratch(gamma_phys * du_B, step=1.0, n_steps=5)
assert np.allclose(path_A, sq.steepest_ascent_path(gamma_phys * du_A, step=1.0, n_steps=5), atol=1e-14)
du_step_A = du_A * path_A[1]
du_step_B = du_B * path_B[1]
assert np.isclose((du_step_B[0] / du_step_B[1]) / (du_step_A[0] / du_step_A[1]), 4.0, rtol=1e-13)

table(
    [
        ("Coding A (du = 5 min, 10 deg C)", *(gamma_phys * du_A), *du_step_A, du_step_A[0] / du_step_A[1]),
        ("Coding B (du = 10 min, 10 deg C)", *(gamma_phys * du_B), *du_step_B, du_step_B[0] / du_step_B[1]),
    ],
    ["Factor scaling choice", "b1 [wt%]", "b2 [wt%]", "du1 [min]", "du2 [deg C]", "Ratio du1/du2 [min/deg C]"],
    fmt="%.4f",
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > 1. **Quadratic scale rotation in physical units:** As Equation (6.6) and the assertion above demonstrate, multiplying $\Delta u_1$ by $c$ rotates the natural physical step slope $\Delta u_1 / \Delta u_2$ by $c^2$, not $c$. Never switch units ( e.g. hours to minutes without adjusting $\Delta u_1$ ) and assume coded steepest ascent stays invariant.
# > 2. **Pooled OLS residual vs. pure-error denominator:** Fitting `linmod.fit([1, X], y)` across corners plus center runs pools any active interaction or quadratic curvature into the residual mean square $s^2$, inflating the denominator and masking curvature. Always test $SS_{\mathrm{curv}}$ strictly against the pure-error variance $s_{\mathrm{pure}}^2$ of the $n_C$ replicated center runs (`fa.curvature_test`), which requires $n_C \ge 2$ ( and practically $n_C \in \{3, 4, 5\}$ so $F_{1, n_C - 1}$ has reasonable power ).
# > 3. **Saddle cancellation in the pure-quadratic trace:** A non-significant $F_{\mathrm{curv}}$ confirms only that $\sum_{j=1}^k \beta_{jj} \approx 0$. Also inspect two-factor interaction contrasts before climbing: if a cross-product $\beta_{12}$ dominates the linear slopes $\beta_1, \beta_2$, the surface twists strongly ( a hyperbolic paraboloid ) and a straight steepest-ascent ray rapidly diverges from the ridge.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Sequential Reactor Climb and Natural-Scale Trajectory Rotation
#
# Let us execute the first-order reactor exploration on `models.hill_process`. Map natural residence time $u_1 \in [10, 70]\ \mathrm{min}$ and jacket temperature $u_2 \in [120, 180]\ \mathrm{^\circ C}$ to the simulator coordinate $\mathbf{z} = ((u_1 - 30)/10, (u_2 - 150)/10)^\top$, whose global maximum of $85.0\ \mathrm{wt\%}$ lies at $(u_1^{\ast}, u_2^{\ast}) = (53.0\ \mathrm{min}, 139.0\ \mathrm{^\circ C})$ ( i.e. $\mathbf{z} _{\mathrm{opt}} = (2.3, -1.1)$ ).
#
# Starting from an initial window centered at $\mathbf{u} _0 = (15.0\ \mathrm{min}, 165.0\ \mathrm{^\circ C})$ ( $\mathbf{z} _0 = (-1.5, +1.5)$ ) with baseline half-ranges $\Delta \mathbf{u} = (5.0\ \mathrm{min}, 5.0\ \mathrm{^\circ C})$ ( $\Delta \mathbf{z} = (0.5, 0.5)$ ), we run a $2^2$ factorial plus $n_C = 4$ center replicates, test curvature, climb 8 steps along `sq.steepest_ascent_path` ( $s = 1.0$ coded unit per step ), and compare the physical trajectory against an anisotropic coding $\Delta \mathbf{u} _{\mathrm{wide}} = (10.0\ \mathrm{min}, 5.0\ \mathrm{^\circ C})$ evaluated on the exact same physical surface.

# %%
g0 = R(0)
u0 = np.array([15.0, 165.0])
du_iso = np.array([5.0, 5.0])  # maps to dz = (0.5, 0.5) around z0 = (-1.5, +1.5)


def reactor_natural(u_vec, rng=None) -> float:
    z = np.array([(u_vec[0] - 30.0) / 10.0, (u_vec[1] - 150.0) / 10.0])
    return models.hill_process(z, rng)


X2 = fa.full_factorial(2).astype(float)
yf_1 = np.array([reactor_natural(u0 + du_iso * x, g0) for x in X2])
yc_1 = np.array([reactor_natural(u0, g0) for _ in range(4)])
cv_1 = fa.curvature_test(X2, yf_1, yc_1)
fit_1 = linmod.fit(np.column_stack([np.ones(4), X2]), yf_1, ["I", "x1", "x2"])

assert cv_1["p"] > 0.05, "Initial remote reactor window should pass planar adequacy test at alpha = 0.05"

path_iso = sq.steepest_ascent_path(fit_1["coef"][1:], step=1.0, n_steps=8)
u_path_iso = u0 + du_iso * path_iso
y_true_iso = np.array([reactor_natural(u, None) for u in u_path_iso])
g_climb = R(12)
y_obs_iso = np.array([reactor_natural(u, g_climb) for u in u_path_iso])

# Compare physical trajectory when residence-time half-range is doubled (du1 = 10 min, du2 = 5 deg C)
du_aniso = np.array([10.0, 5.0])
yf_aniso_noiseless = np.array([reactor_natural(u0 + du_aniso * x, None) for x in X2])
b_aniso = linmod.fit(np.column_stack([np.ones(4), X2]), yf_aniso_noiseless)["coef"][1:]
u_path_aniso = u0 + du_aniso * sq.steepest_ascent_path(b_aniso, step=0.6, n_steps=7)

# Deploy a second 2^2 + 4 center design at the observed peak of the baseline climb
best_step = int(np.argmax(y_obs_iso))
u_stop = u_path_iso[best_step]
du_stage2 = np.array([10.0, 10.0])  # wider local box around stopping point (dz = 1.0)
yf_2 = np.array([reactor_natural(u_stop + du_stage2 * x, R(20 + i)) for i, x in enumerate(X2)])
yc_2 = np.array([reactor_natural(u_stop, R(30 + i)) for i in range(4)])
cv_2 = fa.curvature_test(X2, yf_2, yc_2)
fit_2 = linmod.fit(np.column_stack([np.ones(4), X2]), yf_2)

assert cv_2["p"] < 0.01, f"Second-stage design near peak must detect strong curvature, got p = {cv_2['p']:.4f}"
assert y_true_iso[best_step] > 83.0, "Baseline climb must reach within 2 wt% of the 85 wt% summit"

table(
    [(m, u[0], u[1], yt, yo) for m, (u, yt, yo) in enumerate(zip(u_path_iso, y_true_iso, y_obs_iso))],
    ["Step m", "Time u1 [min]", "Temp u2 [deg C]", "True yield [wt%]", "Observed yield [wt%]"],
    fmt="%.2f",
)
print(
    f"Stage 1 @ ({u0[0]:.1f} min, {u0[1]:.1f} C): slopes = {fit_1['coef'][1:].round(2)}, "
    f"curvature F = {cv_1['F']:.2f} (p = {cv_1['p']:.3f})\n"
    f"Stage 2 @ ({u_stop[0]:.1f} min, {u_stop[1]:.1f} C): slopes = {fit_2['coef'][1:].round(2)}, "
    f"curvature F = {cv_2['F']:.2f} (p = {cv_2['p']:.4f}) -> switch to CCD"
)

u1_grid = np.linspace(8.0, 68.0, 90)
u2_grid = np.linspace(125.0, 175.0, 90)
U1, U2 = np.meshgrid(u1_grid, u2_grid)
Z_yield = 85.0 - 1.5 * ((U1 - 30.0) / 10.0 - 2.3) ** 2 - 2.0 * ((U2 - 150.0) / 10.0 + 1.1) ** 2 + 0.8 * (
    (U1 - 30.0) / 10.0 - 2.3
) * ((U2 - 150.0) / 10.0 + 1.1)

fig, axes = figure(1, 2, width=7.6, height=3.4)

ax0 = axes[0]
cf = ax0.contourf(U1, U2, Z_yield, levels=16, cmap=JOSEY_CMAP)
ax0.contour(U1, U2, Z_yield, levels=10, colors=COLORS["ink"], linewidths=0.45, alpha=0.45)
corners_u = u0 + du_iso * X2
ax0.scatter(corners_u[:, 0], corners_u[:, 1], marker="s", s=34, color=COLORS["ink"], zorder=5, label="Stage 1 2^2 box")
ax0.plot(u_path_iso[:, 0], u_path_iso[:, 1], "o-", color=COLORS["cobalt"], lw=1.8, ms=4.5, zorder=6, label="du = (5 min, 5 C)")
ax0.plot(
    u_path_aniso[:, 0],
    u_path_aniso[:, 1],
    "^--",
    color=COLORS["carmine"],
    lw=1.6,
    ms=4.5,
    zorder=6,
    label="du = (10 min, 5 C)",
)
ax0.scatter([53.0], [139.0], marker="*", s=110, color=COLORS["ink"], edgecolor="white", linewidth=0.7, zorder=7, label="True peak (85 wt%)")
panel_label(ax0, "(a)", "Physical path rotation under rescaling")
ax0.set_xlabel("Residence time u1 [min]")
ax0.set_ylabel("Jacket temperature u2 [deg C]")
ax0.legend(loc="lower left", fontsize=7.3)
cbar = fig.colorbar(cf, ax=ax0, shrink=0.88, pad=0.025)
cbar.set_label("True reactor yield [wt%]")

ax1 = axes[1]
steps_m = np.arange(len(u_path_iso))
ax1.plot(steps_m, y_true_iso, "-", color=COLORS["cobalt"], lw=1.8, label="Noise-free yield along path")
ax1.plot(steps_m, y_obs_iso, "o--", color=COLORS["crimson"], lw=1.3, ms=5, label="Observed single-run yield")
ax1.axvline(best_step, ls=":", color=COLORS["plum"], lw=1.3, label=f"Deploy Stage 2 (m = {best_step})")
ax1.axhline(85.0, ls="-.", color=COLORS["muted"], lw=1.0, label="Global maximum (85 wt%)")
panel_label(ax1, "(b)", "Yield along steepest ascent")
ax1.set_xlabel("Ascent step index m [-]")
ax1.set_ylabel("Reactor yield [wt%]")
ax1.set_xticks(steps_m)
ax1.set_ylim(38.0, 88.5)
ax1.legend(loc="lower right", fontsize=7.5)

show_figure(fig, "ch06_steepest_ascent_and_scaling")

# %% [markdown]
# ### Noisy Stopping-Rule Trade-Offs and Three-Station Curvature Diagnostics
#
# In industrial operation, `sq.climb` stops after the first observed decrease ( $y_m < y_{m-1}$ for $m \ge 2$ ). When step size $s$ is tiny, single-step deterministic gain $\Delta \mu$ falls below $\sqrt{2}\sigma$ and random measurement dips halt the climb prematurely; when $s$ is overly aggressive, the trajectory vaults past the ridge. Requiring **two consecutive decreases** ( $y_m < y_{m-1} < y_{m-2}$ ) filters isolated negative noise spikes at the cost of one extra exploratory run. Below we benchmark both stopping rules across 250 Monte Carlo climbs per step size $s \in \{0.25, 0.50, 0.75, 1.00, 1.50, 2.00\}$, and juxtapose the center-point curvature test across three experimental stations: the 19-run coating screen (`screening_2k7_3.csv`), Reactor Stage 1 ( planar flank ), and Reactor Stage 2 ( curved summit ).

# %%
def climb_two_decreases(objective, coef, step: float, max_steps: int, rng) -> dict:
    path = sq.steepest_ascent_path(coef, step=step, n_steps=max_steps)
    ys = []
    for i, x in enumerate(path):
        ys.append(float(objective(x, rng)))
        if i >= 2 and ys[-1] < ys[-2] < ys[-3]:
            break
    best_i = int(np.argmax(ys))
    return {"best": path[best_i], "n_runs": len(ys)}


step_grid = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
mean_one, sd_one, runs_one = [], [], []
mean_two, sd_two, runs_two = [], [], []
b_ref = fit_1["coef"][1:]

for s_val in step_grid:
    y1_end, r1_cnt, y2_end, r2_cnt = [], [], [], []
    for trial in range(250):
        c1 = sq.climb(lambda x, rng: reactor_natural(u0 + du_iso * x, rng), b_ref, step=s_val, max_steps=22, rng=R(300 + trial))
        y1_end.append(reactor_natural(u0 + du_iso * c1["best"], None))
        r1_cnt.append(len(c1["responses"]))
        c2 = climb_two_decreases(
            lambda x, rng: reactor_natural(u0 + du_iso * x, rng), b_ref, step=s_val, max_steps=22, rng=R(300 + trial)
        )
        y2_end.append(reactor_natural(u0 + du_iso * c2["best"], None))
        r2_cnt.append(c2["n_runs"])
    mean_one.append(float(np.mean(y1_end)))
    sd_one.append(float(np.std(y1_end)))
    runs_one.append(float(np.mean(r1_cnt)))
    mean_two.append(float(np.mean(y2_end)))
    sd_two.append(float(np.std(y2_end)))
    runs_two.append(float(np.mean(r2_cnt)))

assert mean_two[0] > mean_one[0] + 2.0, "Two-decrease rule must mitigate premature stopping at small step s = 0.25"

table(
    list(zip(step_grid, mean_one, runs_one, mean_two, runs_two)),
    ["Step s [coded]", "1-decrease yield [wt%]", "1-dec runs", "2-decrease yield [wt%]", "2-dec runs"],
    fmt="%.2f",
)

# Coating-line center-point curvature check from screening_2k7_3.csv
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
yf_coat = scr[scr.run <= 16]["adhesion"].to_numpy(dtype=float)
yc_coat = scr[scr.run > 16]["adhesion"].to_numpy(dtype=float)
cv_coat = fa.curvature_test(scr[scr.run <= 16][list("ABCDEFG")].to_numpy(float), yf_coat, yc_coat)
assert cv_coat["F"] < 1.0 and cv_coat["p"] > 0.50

fig, axes = figure(1, 2, width=7.6, height=3.4)

ax0 = axes[0]
s_arr = np.array(step_grid)
m1_arr, sd1_arr = np.array(mean_one), np.array(sd_one)
m2_arr, sd2_arr = np.array(mean_two), np.array(sd_two)
ax0.fill_between(s_arr, m1_arr - sd1_arr, m1_arr + sd1_arr, color=COLORS["peach"], alpha=0.75)
ax0.fill_between(s_arr, m2_arr - sd2_arr, m2_arr + sd2_arr, color=COLORS["ice"], alpha=0.75)
ax0.plot(s_arr, m1_arr, "o-", color=COLORS["crimson"], label="Stop after 1 decrease")
ax0.plot(s_arr, m2_arr, "s-", color=COLORS["cobalt"], label="Stop after 2 decreases")
ax0.axhline(85.0, ls="--", color=COLORS["muted"], lw=1.1, label="True summit (85 wt%)")
panel_label(ax0, "(a)", "Step size & stopping-rule performance")
ax0.set_xlabel("Step size s [coded units]")
ax0.set_ylabel("True yield at stopped point [wt%]")
ax0.set_ylim(66.0, 87.5)
ax0.legend(loc="lower right", fontsize=7.6)

ax1 = axes[1]
stations = [
    ("Coating\nscreen", yc_coat - yf_coat.mean(), cv_coat["p"], COLORS["cerulean"]),
    ("Reactor\nStage 1", yc_1 - yf_1.mean(), cv_1["p"], COLORS["cobalt"]),
    ("Reactor\nStage 2", yc_2 - yf_2.mean(), cv_2["p"], COLORS["crimson"]),
]
ax1.axhline(0.0, ls="--", color=COLORS["muted"], lw=1.1, label="Planar null (y_C - y_F_bar = 0)")
for idx, (st_name, diffs, pv, col) in enumerate(stations):
    jitter = np.linspace(-0.10, 0.10, len(diffs))
    ax1.scatter(np.full(len(diffs), idx) + jitter, diffs, color=col, s=34, zorder=4)
    ax1.plot([idx - 0.22, idx + 0.22], [diffs.mean(), diffs.mean()], "-", color=COLORS["ink"], lw=2.0, zorder=5)
    ax1.annotate(
        f"p = {pv:.3f}" if pv >= 0.001 else f"p = {pv:.1e}",
        xy=(idx, float(diffs.max())),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        fontsize=7.9,
        color=COLORS["ink"],
    )
ax1.set_xticks([0, 1, 2])
ax1.set_xticklabels([s[0] for s in stations])
ax1.minorticks_off()
ax1.set_xlim(-0.55, 2.55)
ax1.set_ylim(-2.8, 6.2)
ax1.set_xlabel("Experimental campaign stage [-]")
ax1.set_ylabel("Center shift y_C - mean(y_F) [N/cm or wt%]")
ax1.legend(loc="lower left", fontsize=7.6)
panel_label(ax1, "(b)", "Center-point curvature emergence")

show_figure(fig, "ch06_stopping_and_curvature")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch06_steepest_ascent_and_scaling`, left, Tier 2 synthetic response-surface climb):**
#   Filled contours display the noise-free `models.hill_process` yield surface in natural operating coordinates $(u_1\ [\mathrm{min}], u_2\ [\mathrm{^\circ C}])$. From the initial $2^2$ box at $(15\ \mathrm{min}, 165\ \mathrm{^\circ C})$, the cobalt circle trajectory ( equal natural half-ranges $\Delta u_1 = 5\ \mathrm{min}, \Delta u_2 = 5\ \mathrm{^\circ C}$ ) climbs directly across the contours to within $0.4\ \mathrm{wt\%}$ of the $85.0\ \mathrm{wt\%}$ global maximum star. Doubling only the residence-time coding half-range to $\Delta u_1 = 10\ \mathrm{min}$ ( carmine dashed triangles ) rotates the physical path sharply eastward by Equation (6.6), missing the summit south of the ridge.
# - **Figure 1b (`ch06_steepest_ascent_and_scaling`, right):**
#   Along the baseline trajectory, the true response rises monotonically from $41.4\ \mathrm{wt\%}$ at $m = 0$ to $84.0\ \mathrm{wt\%}$ at $m = 6$ before descending on the far flank. The noisy single-run observations peak at $m = 6$ ( vertical plum dotted line ), marking the center for Stage 2.
# - **Figure 2a (`ch06_stopping_and_curvature`, left, Monte Carlo stopping study):**
#   Shaded bands indicate $\pm 1\ \mathrm{SD}$ around mean achieved true yield across 250 noisy climbs. At small step $s = 0.25$, stopping after a single decrease ( crimson ) stalls near $76.5\ \mathrm{wt\%}$ with wide scatter because random noise dips trigger early termination; requiring two consecutive decreases ( cobalt ) lifts mean achieved yield above $82.5\ \mathrm{wt\%}$ across $s \in [0.25, 1.0]$.
# - **Figure 2b (`ch06_stopping_and_curvature`, right, curvature diagnostics):**
#   Individual center replicates minus the factorial mean ( $y_{C,m} - \bar{y} _F$ ) do not reject planarity at $\alpha = 0.05$ for either the coating screen (`screening_2k7_3.csv`, $p = 0.662$ ) or Reactor Stage 1 ( $p = 0.087$ ), permitting a first-order ascent. At Reactor Stage 2 near the summit, all four center runs jump $+3.2$ to $+4.5\ \mathrm{wt\%}$ above the corner average ( $p < 0.005$ ), confirming concave summit curvature ( $\sum \beta_{jj} < 0$ ) and triggering axial augmentation into a Central Composite Design ( Chapter 07 ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Premature climb termination** | Step size $s$ produces single-step gain smaller than $\sqrt{2}\sigma$, so noise triggers `y[m] < y[m-1]` early | Compare expected gain $\lVert \hat{\mathbf{b}} \rVert \Delta x$ against $s_{\mathrm{pure}}$ from center runs | Use $s \approx 0.75$ to $1.0$ coded units, replicate path points, or require two consecutive decreases |
# | **Skewed physical climb direction** | Arbitrary coding ranges ( e.g. wide $\Delta u_1$, narrow $\Delta u_2$ ) weight physical movement by $(\Delta u_j)^2$ | Inspect natural step vector $\Delta \mathbf{u}$ before running plant trials | Choose half-ranges $\Delta u_j$ commensurate with physical sensitivity and process operating margins |
# | **Twisted ridge missed by straight ray** | Large interaction $\hat{\beta} _{12}$ rotates the true gradient $\nabla y(\mathbf{x}) = \mathbf{b} + 2\mathbf{B}\mathbf{x}$ away from $\hat{\mathbf{b}}$ as $\lVert \mathbf{x} \rVert$ grows | Test 2FI contrasts in Stage 1 before climbing | Take only $3$ to $5$ steps before running a new local factorial to re-orient the gradient |
# | **Pseudo-replicated center runs** | Operator takes 4 aliquots from a single center batch instead of resetting the reactor 4 independent times | $s_{\mathrm{pure}}^2$ appears unrealistically tiny; $F_{\mathrm{curv}}$ rejects everywhere | Interperse genuine reset center runs randomly throughout the factorial run schedule |
#
# ### Key Takeaways
#
# - Appending $n_C$ center runs at $\mathbf{x} = \mathbf{0}$ preserves all orthogonal $2^k$ main-effect and interaction estimates while supplying $n_C - 1$ pure-error degrees of freedom and a 1-df test for $\sum_{j=1}^k \beta_{jj}$ via $SS_{\mathrm{curv}}$.
# - Box-Wilson steepest ascent steps proportionally to coded slopes $\hat{\mathbf{b}}$, which corresponds to $\Delta u_j \propto \gamma_j (\Delta u_j)^2$ in physical units—making natural half-range selection an explicit metric choice.
# - Steepest ascent is a coarse transit tool, not a precision optimizer: once a re-centered factorial exhibits flat slopes and significant $F_{\mathrm{curv}}$, stop climbing and augment with axial runs ( Chapter 07 ).
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why must the four center runs in a 2^2 + 4 design be interspersed randomly among the corner runs rather than executed back-to-back at the end?</strong></summary>
#
# Executing four center runs back-to-back without resetting temperature, pressure, and feed flow measures only short-term analytical or sensor repeatability, underestimating true run-to-run process variance $\sigma^2$. Because $s_{\mathrm{pure}}^2$ sits in the denominator of $F_{\mathrm{curv}} = SS_{\mathrm{curv}} / s_{\mathrm{pure}}^2$, an artificially small denominator causes false-positive curvature alarms and hides chronological drift across the run sequence.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Suppose a 2^3 + 4 center design yields y_F_bar = 62.1 and y_C_bar = 62.0 (F_curv = 0.04), yet one two-factor interaction estimate b_12 = +6.5 is five times larger than any main effect. Is the surface planar?</strong></summary>
#
# No. Center runs detect only the sum of pure-quadratic terms $\beta_{11} + \beta_{22} + \beta_{33}$. A pure bilinear saddle $y = \beta_0 + \beta_{12}x_1 x_2$ has $\beta_{jj} = 0$ everywhere, so $\mathbb{E}[\bar{y} _F - \bar{y} _C] = 0$, yet curves sharply along the diagonals $x_1 = \pm x_2$. With negligible main effects and huge $\hat{\beta} _{12}$, steepest ascent from $\mathbf{0}$ has near-zero gradient; one must move along the rising interaction diagonal or fit a second-order surface.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: If an engineer converts residence-time units from minutes to seconds without changing the physical experimental corners, does the physical steepest-ascent path rotate?</strong></summary>
#
# No, *provided the physical corners remain unchanged*. Converting $5\ \mathrm{min}$ to $300\ \mathrm{s}$ multiplies $\Delta u_1$ by $60$ and divides $\gamma_1 = \partial y / \partial u_1$ by $60$, leaving the coded slope $b_1 = \gamma_1 \Delta u_1$ and coded step $\Delta x_1$ unchanged, while $\Delta u_1 = 300 \Delta x_1\ \mathrm{s} = 5 \Delta x_1\ \mathrm{min}$ lands at the exact same physical time. Rotation occurs when the engineer changes the *physical half-range* $\Delta u_1$ relative to $\Delta u_2$.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Implement `steepest_ascent_mine(coef, step, n_steps)` from Equation (6.5) and assert exact agreement with `sq.steepest_ascent_path` on $\hat{\mathbf{b}} = (2.4, -1.6, 0.8)^\top$. Next, simulate 200 noisy climbs on `models.hill_process` from $\mathbf{z} _0 = (-1.5, +1.5)$ with half-width $0.5$ at step $s = 0.5$ coded units comparing $r \in \{1, 2, 3\}$ replicate runs averaged at each path step under the single-decrease stopping rule; assert that $r = 2$ raises mean achieved true yield by at least $0.5\ \mathrm{wt\%}$ and reduces trial-to-trial yield SD by more than $30\%$ relative to $r = 1$ while quantifying total run cost.
# 2. **[Diagnose]** Start far down the flank of `models.hill_process` at $\mathbf{z} _0 = (-2.5, +2.5)$ ( half-width $0.5$ ) and run 150 simulated experiments ( re-estimating the initial $2^2$ slopes under noise each trial ) for step sizes $s \in \{0.25, 0.50, 1.00, 2.00\}$ coded units using `sq.climb` (`max_steps=30`). Assert that $s = 1.00$ achieves higher mean final true yield than both $s = 0.25$ ( premature noise stopping ) and $s = 2.00$ ( coarse discretization overshoot ), and explain the bias-variance trade-off.
# 3. **[Extend]** Demonstrate silent center-point failure on a symmetric saddle: evaluate `models.viscosity_surface` ( which has pure-quadratic curvatures $\beta_{11} = -6$, $\beta_{22} = +4$, $\beta_{33} = -2$, sum $-4$, vs a balanced saddle $y_{\mathrm{bal}}(\mathbf{x}) = 100 + 4x_1 - 3x_2 + 5x_1^2 - 5x_2^2 + \varepsilon$ with $\sigma = 0.8$ ) on a $2^2 + 5$ center-point design across 200 Monte Carlo trials. Assert that on $y_{\mathrm{bal}}$ the empirical rejection rate of `fa.curvature_test` at $\alpha = 0.05$ stays below $0.09$ despite strong $\pm 5$ quadratic curvature, whereas adding 4 axial runs at $\alpha = \sqrt{2}$ detects $\beta_{11}$ and $\beta_{22}$ with power exceeding $0.99$.
#
# Full derivations, verification asserts, and diagnostic plots appear in the [Worked Solutions](../solutions/06_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters* (2nd ed., Chapters 11–12). Wiley.
# - Box, G. E. P., & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. *Journal of the Royal Statistical Society: Series B*, 13(1), 1–45.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapter 5). Wiley.
