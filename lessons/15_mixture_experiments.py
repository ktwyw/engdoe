# %% [markdown]
# # 15 · Mixture experiments
#
# In formulation engineering — architectural coatings, polymer blends, lithium-ion electrolyte solvents, cementitious mortars, and pharmaceutical excipients — product performance is governed by the relative proportions of the ingredients rather than by their absolute batch mass. Increasing the mass fraction of resin in a three-component protective coating necessarily displaces solvent, pigment, or both, because the proportions must sum to unity across every valid batch. That single conservation constraint collapses the experimental region from a $q$ dimensional hypercube onto a $(q - 1)$ dimensional regular simplex, makes an ordinary polynomial regression matrix with an intercept and pure quadratic terms strictly singular, and renders the conventional factorial definition of a main effect physically undefined. This chapter develops the geometry, canonical polynomial algebra, constrained polytope construction, and diagnostic workflow required to design and analyse industrial mixture experiments reliably.
#
# **Prerequisites:** Chapters 07 (second-order response surfaces and lack-of-fit ANOVA) and 10 (optimal design by point and coordinate exchange).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Derive** Scheffé's canonical linear, quadratic, special-cubic, and full-cubic mixture polynomials from the simplex conservation constraint $\sum_{i=1}^q x_i = 1$, and explain why ordinary least-squares software must evaluate centered total sums of squares even though the explicit intercept column is omitted.
# 2. **Construct** unconstrained simplex-lattice, simplex-centroid, and Cornell axial-check designs alongside constrained McLean–Anderson extreme-vertex designs, Piepel boundary face centroids, and $L$ pseudocomponent coordinates.
# 3. **Implement** extreme-vertex enumeration, canonical Scheffé least-squares estimation, and Cox-direction component traces from scratch in NumPy, verifying every routine against `engdoe.mixture` to machine precision.
# 4. **Diagnose** composition-sum execution faults (weighing slips vs. unrecorded volatile loss), variance inflation of extrapolated pure-component coefficients on tightly bounded subregions, and nonlinear blending synergies on a three-component industrial coating dataset.
#
# ### Engineering Context
#
# Consider an industrial coil-coating laboratory formulating a high-solids polyurethane topcoat from three functional streams: a polymeric binder (`resin`, mass fraction $x_1$ ), a coalescing carrier (`solvent`, mass fraction $x_2$ ), and a titanium-dioxide dispersion (`pigment`, mass fraction $x_3$ ). End-use durability requires a cured film Shore-D hardness of at least $40 \text{Shore D}$, yet spray-gun atomization, film coalescence, and hiding-power specifications forbid testing pure components. Acceptable wet coatings exist only inside the doubly bounded composition window $0.30 \le x_1 \le 0.70$, $0.10 \le x_2 \le 0.50$, and $0.05 \le x_3 \le 0.30$.
#
# Two pitfalls routinely compromise industrial formulation studies of this type. First, engineers often drop one ingredient (say solvent, setting $x_2 = 1 - x_1 - x_3$ ) and run a standard factorial box in $(x_1, x_3)$, producing combinations that violate $x_2 \in [0.10, 0.50]$ and hiding binary blending synergies inside asymmetric cross-terms. Second, technicians weigh finite masses $m_1, m_2, m_3$ on a bench balance; a transient tare error or solvent evaporation slip leaves the recorded mass fractions summing to $0.98$ rather than $1.00$, silently breaking the algebraic identities on which canonical mixture models rely. A rigorous mixture workflow treats all $q$ ingredients symmetrically on the constrained polytope and audits mass closure before fitting a single parameter.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### The Simplex Constraint and Rank Deficiency of Standard Polynomials
#
# Let a formulation contain $q \ge 2$ ingredients with mass (or volume or mole) fractions $x_1, x_2, \dots, x_q$. Mass conservation requires every feasible composition vector $\mathbf{x} = (x_1, \dots, x_q)^{\top}$ to lie on the $(q - 1)$ dimensional probability simplex
#
# $$
# \mathcal{S}_{q-1} = \left\{ \mathbf{x} \in \mathbb{R}^q : x_i \ge 0 \text{ for } i = 1, \dots, q, \quad \sum_{i=1}^q x_i = 1 \right\}. \tag{15.1}
# $$
#
# Suppose we attempt to fit the standard $q$ variable second-order response-surface polynomial
#
# $$
# \eta(\mathbf{x}) = \beta_0 + \sum_{i=1}^q \beta_i x_i + \sum_{1 \le i < j \le q} \beta_{ij} x_i x_j + \sum_{i=1}^q \beta_{ii} x_i^2. \tag{15.2}
# $$
#
# On $\mathcal{S}_{q-1}$, Eq. (15.2) has $1 + q + \binom{q}{2} + q$ columns, but $1 + q$ of them are exact linear combinations of the remaining columns. Multiplying $\beta_0$ by $\sum_{i=1}^q x_i = 1$ eliminates the constant column, and substituting $x_i = 1 - \sum_{j \ne i} x_j$ into each pure square yields
#
# $$
# x_i^2 = x_i \left( 1 - \sum_{j \ne i} x_j \right) = x_i - \sum_{j \ne i} x_i x_j. \tag{15.3}
# $$
#
# Substituting $\beta_0 = \beta_0 \sum_{i=1}^q x_i$ and Eq. (15.3) into Eq. (15.2) and collecting like monomials produces **Scheffé's (1958) canonical quadratic mixture polynomial**:
#
# $$
# \eta(\mathbf{x}) = \sum_{i=1}^q \beta_i^{\ast} x_i + \sum_{1 \le i < j \le q} \beta_{ij}^{\ast} x_i x_j, \qquad \beta_i^{\ast} = \beta_0 + \beta_i + \beta_{ii}, \quad \beta_{ij}^{\ast} = \beta_{ij} - \beta_{ii} - \beta_{jj}. \tag{15.4}
# $$
#
# Every parameter in Eq. (15.4) carries a direct physical meaning on the full simplex:
#
# - Evaluating Eq. (15.4) at pure vertex $\mathbf{e}_i$ ( $x_i = 1$, $x_j = 0$ for $j \ne i$ ) gives $\eta(\mathbf{e} _i) = \beta_i^{\ast}$. Thus $\beta_i^{\ast}$ is the **expected pure-component response** of ingredient $i$, and the linear part $\sum_{i=1}^q \beta_i^{\ast} x_i$ represents ideal additive (linear) blending.
# - Evaluating Eq. (15.4) at the 50:50 binary blend $\mathbf{x} = \frac{1}{2}\mathbf{e} _i + \frac{1}{2}\mathbf{e} _j$ gives $\eta = \frac{1}{2}(\beta_i^{\ast} + \beta_j^{\ast}) + \frac{1}{4}\beta_{ij}^{\ast}$. Consequently $\beta_{ij}^{\ast} = 4\eta\left(\frac{1}{2}\mathbf{e} _i + \frac{1}{2}\mathbf{e} _j\right) - 2(\beta_i^{\ast} + \beta_j^{\ast})$ quantifies **binary nonlinear blending**: $\beta_{ij}^{\ast} > 0$ denotes
#   **synergism** (the blend outperforms the rule of mixtures) and $\beta_{ij}^{\ast} < 0$ denotes
#   **antagonism**.
#
# Higher-order ternary and asymmetric blending effects are captured by Scheffé's **special cubic** model (adding $\sum_{i<j<k} \beta_{ijk}^{\ast} x_i x_j x_k$, with $\binom{q}{1} + \binom{q}{2} + \binom{q}{3}$ parameters) and
# **full cubic** model, which uses the identity $x_i x_j (x_i - x_j)$ (or equivalently $x_i^2 x_j$ in monomial basis, totalling $\binom{q+2}{3}$ linearly independent terms):
#
# $$
# \eta_{\text{cubic}}(\mathbf{x}) = \sum_{i=1}^q \beta_i^{\ast} x_i + \sum_{i < j} \beta_{ij}^{\ast} x_i x_j + \sum_{i < j} \delta_{ij} x_i x_j (x_i - x_j) + \sum_{i < j < k} \beta_{ijk}^{\ast} x_i x_j x_k. \tag{15.5}
# $$
#
# ### Why Centered $TSS$ Remains Mandatory Without an Explicit Intercept Column
#
# Because Eq. (15.4) omits a leading column of ones, general-purpose regression routines invoked with `fit_intercept=False` often switch from the centered total sum of squares $TSS_{\text{c}} = \sum_{u=1}^n (y_u - \bar{y})^2$ on $n - 1$ degrees of freedom to the uncentered quantity $TSS_{\text{u}} = \sum_{u=1}^n y_u^2$ on $n$ degrees of freedom. That switch is mathematically wrong for mixture models whenever $\sum_{i=1}^q x_{ui} = 1$: summing the first $q$ columns of the Scheffé design matrix $\mathbf{M}$ yields $\sum_{i=1}^q \mathbf{M} _{:,i} = \mathbf{1} _n$, so the constant vector $\mathbf{1}_n$ lies strictly inside $\operatorname{col}(\mathbf{M})$. Comparing residual variance against the origin $y = 0$ instead of the grand mean $\bar{y}$ attributes $\bar{y}^2 n$ to regression and inflates $R^2$ above $0.99$ even when no ingredient alters the response. In `engdoe.linmod.fit`, an explicit SVD projection check tests $\lVert \mathbf{1} _n - \mathbf{U}\mathbf{U}^{\top}\mathbf{1} _n \rVert_2 \le 10^{-9}\sqrt{n}$ and automatically enforces centered $TSS_{\text{c}}$ and $df_{\text{reg}} = p - 1$.
#
# ### Unconstrained Lattices, Constrained Polytopes, Pseudocomponents, and Cox Traces
#
# Standard designs on the unconstrained simplex $\mathcal{S}_{q-1}$ match canonical polynomial orders directly:
#
# - A $\{q, m\}$ **simplex-lattice design** places blends at all $\binom{q + m - 1}{m}$ compositions whose coordinates take values in $\{0, 1/m, 2/m, \dots, 1\}$ and sum to $1$.
# - A **simplex-centroid design** contains the $2^q - 1$ equal-proportion centroids of every non-empty face of $\mathcal{S}_{q-1}$ (the $q$ vertices, $\binom{q}{2}$ binary midpoints, $\dots$, up to the overall centroid $(1/q, \dots, 1/q)$ ).
# - **Cornell's augmented simplex-axial design** appends the overall centroid and $q$ interior axial check blends $\mathbf{x} _{\text{ax}, i} = \frac{1}{2}\mathbf{e} _i + \frac{1}{2}(1/q)\mathbf{1} _q$ to a $\{q, 2\}$ lattice so interior lack of fit can be tested.
#
# When physical feasibility imposes component bounds $0 \le L_i \le x_i \le U_i \le 1$, the experimental region becomes the convex polytope $\mathcal{P} = \{ \mathbf{x} \in \mathcal{S}_{q-1} : \mathbf{L} \le \mathbf{x} \le \mathbf{U} \}$. If only lower bounds are active ( $\sum_{i=1}^q L_i < 1$ and $U_i \ge 1 - \sum_{j \ne i} L_j$ ), $\mathcal{P}$ remains a scaled simplex and maps onto $\mathcal{S}_{q-1}$ via **L pseudocomponents**:
#
# $$
# x_i' = \frac{x_i - L_i}{1 - \sum_{k=1}^q L_k}, \qquad x_i = L_i + \left(1 - \sum_{k=1}^q L_k\right) x_i', \qquad \sum_{i=1}^q x_i' = 1. \tag{15.6}
# $$
#
# When both lower and upper bounds truncate the simplex into an irregular polygon or polyhedron, **McLean and Anderson (1966)** enumerate the extreme vertices by holding $q - 1$ components at combinations of $\{L_j, U_j\}$ and setting the remaining free component $x_f = 1 - \sum_{j \ne f} x_j$, retaining vectors that satisfy $L_f \le x_f \le U_f$.
# **Piepel (1988)** showed that true $d$ dimensional boundary faces are found by intersecting the active bound hyperplanes $x_j = L_j$ or $x_j = U_j$ and verifying affine rank $d$, rather than naively averaging all vertex pairs (which generates interior diagonal chords across the polygon).
#
# Finally, to visualize single-ingredient sensitivity around a reference formulation $\mathbf{s} = (s_1, \dots, s_q)^{\top} \in \mathcal{S} _{q-1}$ with $s_i < 1$, **Cox (1971)** varies component $i$ by $\Delta_i \in [-s_i, 1 - s_i]$ while holding all other $q - 1$ components in their exact baseline relative proportions $s_j / (1 - s_i)$:
#
# $$
# x_i(\Delta_i) = s_i + \Delta_i, \qquad x_j(\Delta_i) = s_j \frac{1 - (s_i + \Delta_i)}{1 - s_i} = s_j \left( 1 - \frac{\Delta_i}{1 - s_i} \right) \quad (j \ne i). \tag{15.7}
# $$
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $q$ | Number of mixture components in the formulation | Dimensionless integer, $q \ge 2$ |
# | $x_i$ | Mass (or volume/mole) fraction of component $i$ | $\text{kg}\cdot\text{kg}^{-1}$, $x_i \in [0, 1]$, $\sum_{i=1}^q x_i = 1$ |
# | $L_i, U_i$ | Lower and upper feasible bounds on component $i$ | $\text{kg}\cdot\text{kg}^{-1}$, $0 \le L_i < U_i \le 1$ |
# | $x_i'$ | Lower-bound $L$ pseudocomponent coordinate | Dimensionless, $x_i' \ge 0$, $\sum_{i=1}^q x_i' = 1$ |
# | $\beta_i^{\ast}$ | Canonical pure-component expected response at $x_i = 1$ | Response units (here $\text{Shore D}$ ) |
# | $\beta_{ij}^{\ast}$ | Canonical binary blending synergy ( $> 0$ ) or antagonism ( $< 0$ ) | Response units (here $\text{Shore D}$ ) |
# | $\mathbf{s}$ | Reference blend for Cox component-effect traces | $\mathbf{s} \in \mathcal{S}_{q-1}$, $\sum_{i=1}^q s_i = 1$ |
# | $\Delta_i$ | Change in component $i$ from reference $s_i$ along Cox ray | $\text{kg}\cdot\text{kg}^{-1}$, $\Delta_i \in [-s_i, 1 - s_i]$ |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Before running any code, let us verify three core mixture calculations by hand for our three-component coating system with generating response surface $\eta(\mathbf{x}) = 40 x_1 + 15 x_2 + 55 x_3 + 30 x_1 x_2 - 20 x_2 x_3 \text{Shore D}$ and bounds $\mathbf{L} = (0.30, 0.10, 0.05)$, $\mathbf{U} = (0.70, 0.50, 0.30)$:
#
# 1. **Scheffé synergy arithmetic at a constrained vertex:** Consider blend $\mathbf{x} = (0.60, 0.10, 0.30)$ (`blend 10`). Its sum is $0.60 + 0.10 + 0.30 = 1.00$. Ideal linear blending predicts $40(0.60) + 15(0.10) + 55(0.30) = 24.0 + 1.5 + 16.5 = 42.0 \text{Shore D}$. Adding binary blending terms $+30(0.60)(0.10) - 20(0.10)(0.30) = +1.8 - 0.6 = +1.2 \text{Shore D}$ yields $\eta = 43.2 \text{Shore D}$ (resin–solvent synergy outweighs solvent–pigment antagonism).
# 2. **Pseudocomponent transformation:** The lower-bound sum is $\sum_{k=1}^3 L_k = 0.30 + 0.10 + 0.05 = 0.45$, leaving slack $1 - 0.45 = 0.55$. By Eq. (15.6), $\mathbf{x} = (0.60, 0.10, 0.30)$ maps to $\mathbf{x}' = ((0.60 - 0.30)/0.55, (0.10 - 0.10)/0.55, (0.30 - 0.05)/0.55) = (6/11, 0, 5/11) \approx (0.5455, 0.0000, 0.4545)$, whose entries sum to $11/11 = 1$.
# 3. **Cox-direction step:** Starting from the simplex centroid $\mathbf{s} = (1/3, 1/3, 1/3)$ and increasing resin by $\Delta_1 = +0.20$ gives $x_1 = 1/3 + 0.20 = 0.5333$. The remaining $1 - x_1 = 0.4667$ is split between solvent and pigment in their baseline $1:1$ ratio: $x_2 = x_3 = \frac{1/3}{2/3}(0.4667) = 0.2333$, preserving $x_1 + x_2 + x_3 = 1.0000$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# To ensure there are no black boxes in constrained mixture design or canonical fitting, we implement three foundational routines directly in pure NumPy:
#
# 1. `extreme_vertices_scratch(lower, upper)`: McLean–Anderson enumeration over each free coordinate $f \in \{0, \dots, q-1\}$ and the $2^{q-1}$ bound combinations of the remaining coordinates.
# 2. `scheffe_quadratic_ols(X, y)`: builds the $\binom{q+1}{2}$ canonical columns $[x_1, \dots, x_q, x_1 x_2, \dots]$, solves least squares via thin SVD, verifies $\mathbf{1}_n \in \operatorname{col}(\mathbf{M})$, and computes centered $R^2$.
# 3. `cox_ray_scratch(ref, comp_idx, deltas)`: evaluates Eq. (15.7) along a chosen component direction.
#
# > **Numerical Watch-Outs:**
# > - Uncentered $R^2$ trap in generic OLS: Never trust the default $R^2$ returned by `statsmodels.OLS(y, M).fit()` without an explicit constant column on a Scheffé matrix; it uses uncentered $\sum y_u^2$ and reports spurious $R^2 > 0.99$. Always check $\mathbf{1}_n \in \operatorname{col}(\mathbf{M})$ and center $TSS$ around $\bar{y}$.
# > - **Interior chords vs. Piepel boundary edges:** Averaging all $\binom{6}{2} = 15$ pairs of a 6-vertex irregular hexagon produces 9 interior chords in addition to the 6 true perimeter midpoints. True edge centroids lie on active bound hyperplanes $x_j = L_j$ or $x_j = U_j$ of affine dimension $1$ (`mx.face_centroids`).
# > - **Pure-component extrapolation inflation:** On a tightly constrained subregion, pure vertices $\mathbf{e}_i$ lie far outside the data hull, inflating $\operatorname{SE}(\hat{\beta}_i^{\ast})$ by an order of magnitude via covariance off-diagonals even when interior surface predictions $\hat{\eta}(\mathbf{x})$ have sub-unit standard errors. Fit in $L$ pseudocomponents or interpret predictions inside $\mathcal{P}$ rather than isolated $\hat{\beta}_i^{\ast}$ p-values.

# %%
from engdoe import datasets, linmod, mixture as mx, optimal, special as sf


def extreme_vertices_scratch(lower, upper, tol=1e-9):
    """McLean-Anderson (1966) extreme vertices of {x : sum(x) = 1, lower <= x <= upper}."""
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    q = len(lo)
    verts = []
    for free in range(q):
        others = [j for j in range(q) if j != free]
        for mask in range(1 << (q - 1)):
            x = np.zeros(q)
            for bit, j in enumerate(others):
                x[j] = hi[j] if (mask >> bit) & 1 else lo[j]
            x[free] = 1.0 - x[others].sum()
            if np.all(x >= lo - tol) and np.all(x <= hi + tol):
                verts.append(np.round(np.clip(x, lo, hi), 10))
    return np.unique(np.array(verts), axis=0)


def scheffe_quadratic_ols(X, y):
    """Canonical quadratic Scheffe fit via thin SVD with centered TSS verification."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, q = X.shape
    pair_cols = [X[:, i] * X[:, j] for i in range(q) for j in range(i + 1, q)]
    M = np.column_stack([X, *pair_cols])
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    coef = Vt.T @ ((U.T @ y) / s)
    rss = float(np.sum((y - M @ coef) ** 2))
    ones = np.ones(n)
    const_resid = float(np.linalg.norm(ones - U @ (U.T @ ones)))
    tss_centered = float(np.sum((y - y.mean()) ** 2))
    r2_centered = 1.0 - rss / tss_centered
    r2_uncentered_wrong = 1.0 - rss / float(y @ y)
    return coef, r2_centered, r2_uncentered_wrong, const_resid


def cox_ray_scratch(ref, comp_idx, deltas):
    """Points along the Cox (1971) direction from interior reference blend `ref`."""
    ref = np.asarray(ref, float)
    others = [j for j in range(len(ref)) if j != comp_idx]
    weights = ref[others] / (1.0 - ref[comp_idx])
    pts = np.empty((len(deltas), len(ref)))
    pts[:, comp_idx] = ref[comp_idx] + deltas
    pts[:, others] = (1.0 - pts[:, comp_idx : comp_idx + 1]) * weights
    return pts


lower_coat, upper_coat = [0.30, 0.10, 0.05], [0.70, 0.50, 0.30]
V_scratch = extreme_vertices_scratch(lower_coat, upper_coat)
V_lib = mx.extreme_vertices(lower_coat, upper_coat)
assert np.allclose(V_scratch, V_lib, atol=1e-10), "Scratch extreme vertices must match engdoe.mixture"
assert V_lib.shape == (6, 3), "Coating bounds define a 6-vertex irregular hexagon"

X_aug = mx.augmented(3)
rng_demo = R(2026)
y_aug = (
    40.0 * X_aug[:, 0]
    + 15.0 * X_aug[:, 1]
    + 55.0 * X_aug[:, 2]
    + 30.0 * X_aug[:, 0] * X_aug[:, 1]
    - 20.0 * X_aug[:, 1] * X_aug[:, 2]
    + rng_demo.normal(0.0, 0.8, len(X_aug))
)
coef_sc, r2_c, r2_u_wrong, c_res = scheffe_quadratic_ols(X_aug, y_aug)
fit_lib = mx.fit(X_aug, y_aug, "quadratic", ["resin", "solvent", "pigment"])

assert c_res < 1e-14, "Constant vector 1 must lie exactly in the Scheffe column space"
assert np.allclose(coef_sc, fit_lib["coef"], atol=1e-12), "SVD Scheffe coefficients must match mx.fit"
assert np.isclose(r2_c, fit_lib["r2"], atol=1e-12), "mx.fit must report centered R^2"

ct_lib = mx.cox_trace(fit_lib, reference=[1 / 3, 1 / 3, 1 / 3], n=21)
pts_sc = cox_ray_scratch([1 / 3, 1 / 3, 1 / 3], 0, ct_lib[0]["deviation"])
assert np.allclose(pts_sc, ct_lib[0]["points"], atol=1e-12), "Cox trace geometry must match mx.cox_trace"

print(f"Verified 6 extreme vertices; constant-subspace residual ||1 - UU^T 1|| = {c_res:.2e}")
print(f"Centered R^2 = {r2_c:.4f} (matches mx.fit = {fit_lib['r2']:.4f}) vs spurious uncentered R^2 = {r2_u_wrong:.4f}")

# %% [markdown]
# Notice the numerical trap confirmed in the last line above: even when noise is present, an uncentered regression metric reports $R^2 = 0.9997$ because it credits the mean hardness level ( $\bar{y} \approx 36 \text{Shore D}$ ) to the model, whereas the true centered coefficient of determination is $R^2 = 0.9943$. On flat industrial formulations where no ingredient changes hardness at all, the uncentered formula still reports $R^2 > 0.99$ while the centered $R^2$ properly collapses toward zero.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Auditing and Fitting the Constrained Coating Dataset (`coating_mixture.csv`)
#
# Let us load the laboratory dataset `coating_mixture.csv`, which records 12 experimental polyurethane coating formulations sampled from the 6 McLean–Anderson extreme vertices, 5 of the 6 Piepel boundary edge midpoints, and the overall polytope centroid for $0.30 \le x_1 \le 0.70$ (resin), $0.10 \le x_2 \le 0.50$ (solvent), and $0.05 \le x_3 \le 0.30$ (pigment). Before fitting any model, we audit mass closure $\sum_{i=1}^3 x_{ui}$ across all 12 blends and compare Piepel's true boundary face centroids (`mx.face_centroids`) against naive pairwise vertex midpoints.

# %%
cm = pd.read_csv(datasets.path("coating_mixture.csv"), comment="#")
X_raw = cm[["resin", "solvent", "pigment"]].to_numpy(float)
y_hard = cm["hardness"].to_numpy(float)
row_sums = X_raw.sum(axis=1)

bad_idx = np.flatnonzero(np.abs(row_sums - 1.0) > 0.005)
assert bad_idx.tolist() == [6], "Blend 7 (0-based index 6) must be flagged for its 0.98 row sum"

# Piepel boundary centroids: row 0 is overall centroid, rows 1..6 are the 6 true perimeter edge midpoints
fc_all = mx.face_centroids(V_lib, max_dim=2, lower=lower_coat, upper=upper_coat)
assert len(fc_all) == 7, "6-vertex constrained polygon must yield 1 overall centroid + 6 true edge centroids"

print("Recorded mass-fraction sums across the 12 blends:")
print(np.round(row_sums, 3).tolist())
print(
    f"Flagged blend #{int(cm.loc[bad_idx[0], 'blend'])}: recorded = {X_raw[bad_idx[0]].tolist()} "
    f"(sum = {row_sums[bad_idx[0]]:.3f} -> documented 0.020 solvent under-weighing)"
)

# Compare naive fit on unnormalized X_raw vs mass-renormalized fit vs L-pseudocomponent fit
fit_unnorm = mx.fit(X_raw, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)
fit_renorm = mx.fit(X_raw, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=True)
X_norm = X_raw / row_sums[:, None]
X_pseudo = mx.pseudo_components(X_norm, lower_coat)
fit_pseudo = mx.fit(X_pseudo, y_hard, "quadratic", ["R'", "S'", "P'"])

assert fit_renorm["simplex_max_deviation"] < 1e-15
assert np.allclose(
    mx.predict(fit_renorm, X_norm)["mean"],
    mx.predict(fit_pseudo, X_pseudo)["mean"],
    atol=1e-11,
), "Raw-proportion and L-pseudocomponent Scheffe models span the exact same polynomial subspace"

print("\nRenormalized Scheffe quadratic model (raw component proportions):")
table(
    [(n, b, se, p) for n, b, se, p in zip(fit_renorm["names"], fit_renorm["coef"], fit_renorm["se"], fit_renorm["p"])],
    ["term", "coef (Shore D)", "SE", "p-value"],
    "%.3f",
)
print(f"Residual SD = {fit_renorm['sigma']:.3f} Shore D, R^2 = {fit_renorm['r2']:.4f}, R^2_pred = {fit_renorm['r2_pred']:.4f}")
print(f"Unnormalized fit (without fixing blend 7) inflates residual SD to {fit_unnorm['sigma']:.3f} Shore D")

print("\nEquivalent Scheffe quadratic model in L-pseudocomponents x' = (x - L) / 0.55:")
table(
    [(n, b, se) for n, b, se in zip(fit_pseudo["names"], fit_pseudo["coef"], fit_pseudo["se"])],
    ["pseudo-term", "coef (Shore D)", "SE"],
    "%.3f",
)

# %% [markdown]
# Two physical insights emerge immediately from the two tables above:
#
# 1. **Fixing the weighing slip restores constant-subspace closure:** Leaving blend 7 at its recorded sum of $0.980$ violates $\sum x_i = 1$ and breaks $\mathbf{1}_{12} \in \operatorname{col}(\mathbf{M})$, causing unnormalized OLS to report a spurious uncentered $R^2 = 0.9997$ (versus true centered $R^2 = 0.9614$ after mass renormalization) while shifting extrapolated pure-component estimates by over $4\text{ Shore D}$. Note carefully the physical distinction between two shop-floor faults: if the operator recorded $0.230$ instead of $0.250$ after actually charging $0.230$ parts of solvent into $0.980$ total parts of wet paint,
#   **mass renormalization** $\tilde{\mathbf{x}} = \mathbf{x}/\sum x_i = (0.4592, 0.2347, 0.3061)$ recovers the true composition cured in the oven. Conversely, if $0.250$ parts were charged and $0.020$ was merely mis-transcribed in the notebook, the true oven composition was $(0.450, 0.250, 0.300)$. Documenting which fault occurred is an essential laboratory audit step.
# 2. **Conditioning in raw vs. pseudocomponent coordinates:** In raw proportions, pure pigment $\hat{\beta}_3^{\ast} = 41.88\text{ Shore D}$ carries a huge standard error ( $\text{SE} = 30.29\text{ Shore D}$ ) and binary terms have $\text{SE}$ up to $50.5\text{ Shore D}$ because pure pigment ( $x_3 = 1$ ) lies $0.70$ mass-fraction units outside the upper bound $U_3 = 0.30$. Transforming to $L$ pseudocomponents reduces linear parameter standard errors to $1.97\text{--}7.53\text{ Shore D}$ while producing
#   **identical** fitted values, residuals, and surface predictions everywhere on the simplex.
#
# ### Visualising Simplex Designs, Constrained Polytopes, Contours, and Cox Traces
#
# We now construct two paired two-panel figures: Figure 1 contrasts classical unconstrained simplex designs against the constrained coating polytope and its weighing-slip audit; Figure 2 maps the fitted Shore-D hardness surface across the constrained ternary region alongside Cox-direction sensitivity traces from the polytope centroid.

# %%
def draw_ternary_frame(ax, vertex_labels=("Resin\n($x_1 = 1$)", "Solvent\n($x_2 = 1$)", "Pigment\n($x_3 = 1$)")):
    """Draw equilateral ternary boundary, 20%-interval grid ticks, and padded vertex labels."""
    tri = mx.ternary_xy(np.eye(3))
    ax.plot(tri[[0, 1, 2, 0], 0], tri[[0, 1, 2, 0], 1], "-", color=COLORS["ink"], lw=1.15, zorder=3)
    for frac in (0.2, 0.4, 0.6, 0.8):
        p12 = mx.ternary_xy([[1 - frac, frac, 0], [0, frac, 1 - frac]])
        p13 = mx.ternary_xy([[1 - frac, 0, frac], [0, 1 - frac, frac]])
        p23 = mx.ternary_xy([[frac, 1 - frac, 0], [frac, 0, 1 - frac]])
        for seg in (p12, p13, p23):
            ax.plot(seg[:, 0], seg[:, 1], ":", color=COLORS["muted"], lw=0.55, alpha=0.45, zorder=1)
    ax.text(-0.01, -0.032, vertex_labels[0], ha="center", va="top", fontsize=8.3, color=COLORS["ink"])
    ax.text(1.01, -0.032, vertex_labels[1], ha="center", va="top", fontsize=8.3, color=COLORS["ink"])
    ax.text(0.50, np.sqrt(3) / 2 + 0.03, vertex_labels[2], ha="center", va="bottom", fontsize=8.3, color=COLORS["ink"])
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.14, 0.99)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


fig, axes = figure(1, 2, width=8.2, height=3.8)

# Panel (a): Classical unconstrained designs overlaid cleanly by point hierarchy
draw_ternary_frame(axes[0])
lat_pts = mx.ternary_xy(mx.simplex_lattice(3, 2))
cent_only = mx.ternary_xy([[1 / 3, 1 / 3, 1 / 3]])
aug_all = mx.augmented(3)
axial_only = mx.ternary_xy(aug_all[7:])
axes[0].scatter(
    lat_pts[:, 0], lat_pts[:, 1], s=46, color=COLORS["cobalt"], zorder=5, label="{3, 2} lattice (6)"
)
axes[0].scatter(
    cent_only[:, 0], cent_only[:, 1], s=58, marker="s", color=COLORS["crimson"], zorder=6, label="Centroid (+1)"
)
axes[0].scatter(
    axial_only[:, 0], axial_only[:, 1], s=50, marker="^", color=COLORS["cerulean"], zorder=5, label="Cornell axial (+3)"
)
axes[0].legend(loc="upper left", fontsize=7.8)
panel_label(axes[0], "(a)", "Unconstrained simplex-axial hierarchy")

# Panel (b): Constrained coating polytope (McLean-Anderson vertices + Piepel edge centroids + Blend 7 slip)
draw_ternary_frame(axes[1])
V_xy = mx.ternary_xy(V_lib)
order_hull = np.argsort(np.arctan2(V_xy[:, 1] - V_xy[:, 1].mean(), V_xy[:, 0] - V_xy[:, 0].mean()))
hull_closed = np.append(order_hull, order_hull[0])
axes[1].fill(V_xy[hull_closed, 0], V_xy[hull_closed, 1], color=COLORS["ice"], alpha=0.80, zorder=2)
axes[1].plot(V_xy[hull_closed, 0], V_xy[hull_closed, 1], "-", color=COLORS["indigo"], lw=1.4, zorder=3)

# Separate overall centroid from the 6 Piepel edge midpoints
overall_c = V_lib.mean(axis=0, keepdims=True)
edge_c = np.array([row for row in fc_all if not np.allclose(row, overall_c[0], atol=1e-7)])
axes[1].scatter(*mx.ternary_xy(V_lib).T, s=46, color=COLORS["indigo"], zorder=5, label="Extreme vertices (6)")
axes[1].scatter(*mx.ternary_xy(edge_c).T, s=42, marker="D", color=COLORS["coral"], zorder=5, label="Piepel edge centroids (6)")
axes[1].scatter(*mx.ternary_xy(overall_c).T, s=58, marker="s", color=COLORS["carmine"], zorder=6, label="Polytope centroid (1)")

# Highlight Blend 7 raw vs renormalized position
b7_raw_xy = mx.ternary_xy(X_raw[6:7])[0]
b7_ren_xy = mx.ternary_xy(X_norm[6:7])[0]
axes[1].scatter([b7_raw_xy[0]], [b7_raw_xy[1]], s=64, facecolors="none", edgecolors=COLORS["crimson"], lw=1.6, zorder=7)
axes[1].annotate(
    "Blend 7\n($\\Sigma x_i = 0.98$)",
    xy=b7_ren_xy,
    xytext=(0.76, 0.62),
    fontsize=7.8,
    color=COLORS["carmine"],
    ha="center",
    arrowprops=dict(arrowstyle="->", color=COLORS["carmine"], lw=1.0),
)
axes[1].legend(loc="upper left", fontsize=7.5)
panel_label(axes[1], "(b)", "Constrained coating polytope")

show_figure(fig, "ch15_simplex_designs_and_polytope")

# %%
# Figure 2: Fitted Shore-D hardness contour map inside the feasible polytope & Cox traces with 95% CI
grid_full = mx.simplex_grid(90)
in_bounds = np.all((grid_full >= np.array(lower_coat) - 1e-9) & (grid_full <= np.array(upper_coat) + 1e-9), axis=1)
grid_feas = grid_full[in_bounds]
pred_feas = mx.predict(fit_renorm, grid_feas)["mean"]
xy_feas = mx.ternary_xy(grid_feas)

fig, axes = figure(1, 2, width=8.4, height=3.8)

# Panel (a): Ternary contour map over feasible region inside full simplex frame
draw_ternary_frame(axes[0])
axes[0].plot(V_xy[hull_closed, 0], V_xy[hull_closed, 1], "-", color=COLORS["ink"], lw=1.3, zorder=5)
cf_plot = axes[0].tricontourf(xy_feas[:, 0], xy_feas[:, 1], pred_feas, levels=14, cmap=JOSEY_CMAP, zorder=3)
cs_lines = axes[0].tricontour(xy_feas[:, 0], xy_feas[:, 1], pred_feas, levels=[34, 36, 38, 40, 42], colors="white", linewidths=0.75, zorder=4)
axes[0].clabel(cs_lines, fmt="%d", fontsize=7.5)
obs_xy = mx.ternary_xy(X_norm)
axes[0].scatter(obs_xy[:, 0], obs_xy[:, 1], s=26, color="white", edgecolors=COLORS["ink"], lw=0.9, zorder=6, label="12 cured blends")

opt_idx = int(np.argmax(pred_feas))
opt_blend = grid_feas[opt_idx]
opt_xy = xy_feas[opt_idx]
axes[0].scatter([opt_xy[0]], [opt_xy[1]], s=80, marker="*", color=COLORS["carmine"], edgecolors="white", lw=0.8, zorder=7, label="Max hardness")
cbar = fig.colorbar(cf_plot, ax=axes[0], shrink=0.80, pad=0.02)
cbar.set_label("Predicted hardness (Shore D)", fontsize=8.8)
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Feasible hardness surface")

# Panel (b): Cox component traces through the polytope centroid with feasible span highlighted & 95% CI
ref_blend = overall_c[0]
traces = mx.cox_trace(fit_renorm, reference=ref_blend, n=121)
comp_names = ["Resin ($x_1$)", "Solvent ($x_2$)", "Pigment ($x_3$)"]
cols3 = palette(3)

for i, (nm, col) in enumerate(zip(comp_names, cols3)):
    pts_i = traces[i]["points"]
    dev_i = traces[i]["deviation"]
    feas_mask = np.all((pts_i >= np.array(lower_coat) - 1e-9) & (pts_i <= np.array(upper_coat) + 1e-9), axis=1)
    pr_i = mx.predict(fit_renorm, pts_i)
    # Dashed thin extrapolation outside bounds, bold curve + 95% CI ribbon inside feasible bounds
    axes[1].plot(dev_i, pr_i["mean"], "--", color=col, lw=0.9, alpha=0.40)
    axes[1].plot(dev_i[feas_mask], pr_i["mean"][feas_mask], "-", color=col, lw=2.0, label=nm)
    axes[1].fill_between(
        dev_i[feas_mask],
        pr_i["ci"][feas_mask, 0],
        pr_i["ci"][feas_mask, 1],
        color=col,
        alpha=0.16,
    )

axes[1].axvline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].axhline(40.0, color=COLORS["ink"], ls="--", lw=0.85, label="Spec (40 Shore D)")
axes[1].set_xlim(-0.30, 0.30)
axes[1].set_ylim(28.0, 46.5)
axes[1].set_xlabel("Cox deviation $\\Delta_i = x_i - s_i$ (mass fraction)")
axes[1].set_ylabel("Predicted hardness (Shore D)")
axes[1].legend(loc="lower left", fontsize=7.8)
panel_label(axes[1], "(b)", "Cox traces from polytope centroid")

show_figure(fig, "ch15_coating_surface_and_cox_traces")

pred_opt = mx.predict(fit_renorm, opt_blend[None, :])
assert pred_opt["mean"][0] > 42.5, "Maximum predicted hardness must exceed the 40 Shore D specification"
print(
    f"Feasible optimum blend: resin = {opt_blend[0]:.3f}, solvent = {opt_blend[1]:.3f}, pigment = {opt_blend[2]:.3f} -> "
    f"predicted hardness = {pred_opt['mean'][0]:.2f} Shore D (95% CI [{pred_opt['ci'][0, 0]:.2f}, {pred_opt['ci'][0, 1]:.2f}])"
)

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) (Tier 1 exact design geometry):** Shows how classical unconstrained designs populate $\mathcal{S}_2$: the 6-point $\{3, 2\}$ simplex lattice samples only pure vertices and binary edges (zero interior check points), the 7-point simplex centroid adds the grand centroid $(1/3, 1/3, 1/3)$, and Cornell's 10-point augmented design adds three interior axial check blends halfway to each vertex.
# - **Figure 1(b) (Tier 1 polytope geometry + Tier 2 synthetic audit):** The six component bounds carve out an irregular hexagon inside $\mathcal{S}_2$ containing zero pure vertices. McLean–Anderson enumeration identifies the 6 extreme corners, `mx.face_centroids` places 6 true perimeter midpoints plus the overall centroid $\mathbf{s} = (0.5083, 0.3083, 0.1833)$, and the red annotation flags blend 7 whose recorded mass sum of $0.980$ requires audit and renormalization before fitting.
# - **Figure 2(a) (Tier 2 synthetic recovery surface):** Contours of the renormalized quadratic Scheffé fit clipped strictly to the feasible coating polygon. Hardness climbs toward the low-solvent boundary $x_2 = 0.10$, reaching its constrained maximum of $42.85\text{ Shore D}$ (95% CI $[40.96, 44.74]\text{ Shore D}$ ) at vertex $(x_1, x_2, x_3) = (0.60, 0.10, 0.30)$, comfortably clearing the $40\text{ Shore D}$ durability specification.
# - **Figure 2(b) (Tier 2 model sensitivity + uncertainty):** Solid lines and shaded 95% confidence ribbons trace each component along its Cox ray through the polytope centroid $\mathbf{s}$ inside the feasible window; faint dashed extensions show how rapidly prediction uncertainty widens once a formulation is extrapolated outside the data hull. Increasing solvent ( $\Delta_2 > 0$ ) strongly plasticizes and softens the film, pigment ( $\Delta_3 > 0$ ) stiffens it linearly, and resin ( $\Delta_1$ ) exhibits curvature driven by the $+55.8\text{ Shore D}$ resin–solvent synergy ( $\hat{\beta}_{12}^{\ast}$ ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | Spurious $R^2 > 0.99$ on flat formulations | Generic OLS software switches to uncentered $\sum y_u^2$ when the explicit intercept column is dropped | Verify $\mathbf{1}_n \in \operatorname{col}(\mathbf{M})$ and compute $R^2 = 1 - RSS / \sum (y_u - \bar{y})^2$ (`mx.fit` enforces this automatically) |
# | Row sums $\sum x_{ui} \ne 1.000$ | Bench-scale weighing slip, volatile solvent flash-off, or rounding to two decimals | Audit `np.abs(X.sum(axis=1) - 1.0)` before fitting; distinguish actual composition shift (renormalize) from transcription typo or hidden $(q+1)$ th component |
# | Huge pure-component SEs ( $\text{SE}(\hat{\beta}_i^{\ast}) \gg \hat{\sigma}$ ) | Tightly bounded subregion keeps all blends far from pure vertices $\mathbf{e}_i$ | Transform to $L$ pseudocomponents (`mx.pseudo_components`) or judge model adequacy via interior prediction intervals and $R_{\text{pred}}^2$, never individual $\hat{\beta}_i^{\ast}$ t-tests |
# | **Zero pure-error degrees of freedom** | Saturated lattice or unreplicated extreme-vertex candidate set | Replicate the polytope centroid and 2–3 vertices (via D-optimal point exchange on candidates with repeats allowed) to separate lack of fit from batch-to-batch weighing noise |
#
# ### Key Takeaways
#
# - Mixture proportions live on the $(q - 1)$ dimensional simplex $\sum_{i=1}^q x_i = 1$; removing the collinear intercept and pure squares yields Scheffé's canonical polynomials, whose linear parameters measure pure-component responses and whose cross-products measure binary/ternary blending synergies.
# - Even without an explicit intercept column, the constant vector equals $\sum_{i=1}^q \mathbf{x} _i$, so ANOVA degrees of freedom ( $p - 1$ for regression, $n - 1$ total) and $R^2$ must remain mean-centered.
# - Upper and lower ingredient bounds transform the simplex into a convex polytope mapped by McLean–Anderson extreme vertices and Piepel true boundary face centroids; Cox traces provide physically realizable one-component sensitivity curves that preserve constant ratios among the remaining ingredients.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why can we not interpret the raw coefficient difference $\hat{\beta} _1^{\ast} - \hat{\beta} _2^{\ast}$ as "the main effect of increasing component 1" at an interior blend?</strong></summary>
#
# At pure vertices, $\beta_1^{\ast} - \beta_2^{\ast}$ compares $100\%$ component 1 against $100\%$ component 2. At an interior formulation $\mathbf{s}$, increasing $x_1$ by $\Delta_1$ requires decreasing some combination of $x_2, \dots, x_q$ by $\Delta_1$, and when binary synergy terms $\beta_{ij}^{\ast} x_i x_j$ are non-zero the local slope depends on *which* other ingredients absorb the displacement and on the current blend ratios. Cox's direction resolves this ambiguity by holding all $j \ne 1$ in constant proportion $s_j / (1 - s_1)$.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Under what condition on the bounds $(L_i, U_i)$ do $L$ pseudocomponents map the feasible region onto the entire standard simplex $\mathcal{S}_{q-1}$?</strong></summary>
#
# The $L$ pseudocomponent region equals the full unit simplex if and only if $\sum_{k=1}^q L_k < 1$ and no upper bound truncates any pseudocomponent vertex — that is, $U_i \ge L_i + \left(1 - \sum_{k=1}^q L_k\right) = 1 - \sum_{j \ne i} L_j$ for every $i = 1, \dots, q$. In our coating dataset, $1 - (L_2 + L_3) = 0.85 > U_1 = 0.70$, $1 - (L_1 + L_3) = 0.65 > U_2 = 0.50$, and $1 - (L_1 + L_2) = 0.60 > U_3 = 0.30$, so all three upper bounds truncate the corners and create a 6-vertex hexagon rather than a triangle.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: A chemist fits a quadratic Scheffé model in 4 components ( $p = 10$ terms) to a 10-blend $\{4, 2\}$ simplex-lattice design. What goes wrong if they ask for an internal lack-of-fit test?</strong></summary>
#
# A $\{4, 2\}$ simplex lattice has $\binom{4 + 2 - 1}{2} = 10$ distinct runs for $p = 10$ quadratic parameters, leaving $n - p = 0$ residual degrees of freedom (an exact interpolation of the 10 data points with $RSS = 0$ ). Neither experimental error variance $\sigma^2$ nor ternary cubic lack of fit can be estimated without adding interior check points (such as the overall centroid and 4 Cornell axial blends) plus at least 3–4 replicate batches for pure error.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Complete the three exercises below to consolidate both the algebra and algorithmic design of mixture experiments. Full derivations, self-verifying code, and diagnostic plots are provided in the [Worked Solutions](../solutions/15_solutions.ipynb).
#
# 1. **[Verify] Testing ternary synergy with the special-cubic Scheffé model:** Fit both the quadratic ( $p = 6$ ) and special-cubic ( $p = 7$, adding $\beta_{123}^{\ast} x_1 x_2 x_3$ ) Scheffé models to the mass-renormalized `coating_mixture.csv` dataset. Compute the extra-sum-of-squares partial F statistic $F = \frac{(RSS_{\text{quad}} - RSS_{\text{sc}}) / 1}{RSS_{\text{sc}} / df_{\text{sc}}}$ and its p-value via `engdoe.special.f_sf`, verify that $F$ equals the squared t-statistic of $\hat{\beta}_{123}^{\ast}$ to within $10^{-10}$, and confirm quantitatively that $p > 0.25$ (no ternary synergy is supported).
# 2. **[Diagnose] Weighing-slip transcription vs. actual charge error:** Suppose laboratory logbooks reveal two competing hypotheses for blend 7 (`[0.450, 0.230, 0.300]`, hardness $40.32\text{ Shore D}$ ): Hypothesis A (actual solvent under-charge, cured blend was `[0.450, 0.230, 0.300] / 0.98`) vs. Hypothesis B (notebook typo where solvent was actually charged at `0.250`, so cured blend was `[0.450, 0.250, 0.300]`). Refit the quadratic Scheffé model under both hypotheses and compare with the naive unnormalized fit: verify that the unclosed fit breaks constant-subspace closure (`has_intercept_subspace == False`), triggering an uncentered $TSS > 16{,}000\text{ Shore D}^2$ and spurious $R^2 > 0.999$, whereas both mass-closed hypotheses restore `has_intercept_subspace == True`, centered $TSS \approx 138.8\text{ Shore D}^2$, and agree within $0.30\text{ Shore D}$ across the entire feasible polytope.
# 3. **[Extend] D-optimal 10-blend constrained mixture design via point exchange:** Using the 13 candidate points formed by uniting the 6 McLean–Anderson extreme vertices and `mx.face_centroids(V, max_dim=2, lower=lower, upper=upper)` for `lower = [0.30, 0.10, 0.05]`, `upper = [0.70, 0.50, 0.30]`, implement a multi-start Fedorov/point-exchange optimizer (allowing candidate repeats for pure-error replication) that selects $N = 10$ blends maximising $\log\det(\mathbf{M}^{\top}\mathbf{M})$ for the 6-term quadratic Scheffé model. Verify that your design achieves full rank $6$, strictly higher $\log\det(\mathbf{M}^{\top}\mathbf{M})$ than the mean over 200 random full-rank 10-blend draws from the candidate set, and includes replicated vertices that supply $df_{\text{PE}} \ge 2$ pure-error degrees of freedom.
#
# ### References
#
# - Scheffé, H. (1958). Experiments with mixtures. *Journal of the Royal Statistical Society: Series B*, 20(2), 344–360.
# - McLean, R. A., & Anderson, V. L. (1966). Extreme vertices design of mixture experiments. *Technometrics*, 8(3), 447–454.
# - Cox, D. R. (1971). A note on polynomial response functions for mixtures. *Biometrika*, 58(1), 155–159.
# - Piepel, G. F. (1988). Programs for generating extreme vertices and centroids of linearly constrained experimental regions. *Journal of Quality Technology*, 20(2), 125–139.
# - Cornell, J. A. (2002). *Experiments with Mixtures: Designs, Models, and the Analysis of Mixture Data* (3rd ed.). John Wiley & Sons.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Section 11.6). John Wiley & Sons.
