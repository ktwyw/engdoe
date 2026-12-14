# %% [markdown]
# # 15 · Mixture Experiments
#
# In formulation engineering — architectural coatings, polymer blends, lithium-ion electrolyte solvents, cementitious mortars, and pharmaceutical excipients — end-use performance is governed by the *relative proportions* of the ingredients rather than by the total mass of the batch. Doubling a $1\text{ kg}$ paint recipe to $2\text{ kg}$ at identical mass fractions produces the exact same cured film hardness, viscosity, and gloss. Conversely, increasing the mass fraction of resin in a three-component protective coating from $0.40$ to $0.50$ *cannot* be executed while holding solvent and pigment fixed: at least one other ingredient must drop by $0.10$ because the proportions across every valid batch sum to unity.
#
# For a self-study reader coming from factorial and response-surface design, that single conservation law changes three rules at once:
#
# 1. **Geometry:** The experimental region collapses from a $q$ dimensional cube onto a $(q - 1)$ dimensional triangle or tetrahedron (a *regular simplex*).
# 2. **Linear algebra:** A standard polynomial regression matrix containing an intercept $\beta_0$ and pure quadratic squares $\beta_{ii} x_i^2$ becomes strictly rank-deficient on the simplex, requiring *Scheffé's canonical mixture polynomials*.
# 3. **Physical interpretation:** Because no single ingredient can vary in isolation, the factorial definition of a "main effect" (holding all other factors constant) does not exist physically and must be replaced by pure-component responses, binary/ternary blending synergies, and **Cox** or **Piepel** component-effect traces.
#
# This chapter builds all three ideas step by step from concrete $2$- and $3$ component numerical tables up to constrained industrial polytopes and laboratory mass-closure diagnostics.
#
# **Prerequisites:** [Chapter 07](./07_central_composite_designs_and_the_second_order_model.ipynb) (second-order response surfaces and lack-of-fit ANOVA) and [Chapter 10](./10_optimal_designs_by_exchange.ipynb) (optimal design by point and coordinate exchange).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Derive** Scheffé's canonical linear, quadratic, special-cubic, and full-cubic mixture polynomials from the simplex conservation constraint $\sum_{i=1}^q x_i = 1$, verify column-space collinearity on explicit numeric matrices, and explain why regression software must evaluate centered total sums of squares even though the explicit column of ones is omitted.
# 2. **Construct** unconstrained simplex-lattice, simplex-centroid, and Cornell axial-check designs alongside constrained McLean–Anderson extreme-vertex designs, Piepel boundary face centroids, and $L$ pseudocomponent coordinates.
# 3. **Implement** extreme-vertex enumeration, canonical Scheffé least-squares estimation, and Cox-direction component traces from scratch in NumPy, verifying every routine against `engdoe.mixture` to machine precision.
# 4. **Diagnose** composition-sum execution faults (bench weighing slips vs. transcription typos), variance inflation of extrapolated pure-component coefficients on tightly bounded subregions, and nonlinear blending synergies on a three-component industrial coating dataset.
#
# ### Engineering Context: Why You Cannot Just Run a Factorial Box or Drop One Ingredient
#
# Consider an industrial coil-coating laboratory formulating a high-solids polyurethane topcoat from three functional streams: a polymeric binder (`resin`, mass fraction $x_1$ ), a coalescing carrier (`solvent`, mass fraction $x_2$ ), and a titanium-dioxide dispersion (`pigment`, mass fraction $x_3$ ). End-use durability requires a cured film Shore-D hardness of at least $40\text{ Shore D}$, yet spray-gun atomization, film coalescence, and hiding-power specifications forbid testing pure components. Acceptable wet coatings exist only inside the doubly bounded composition window
#
# $$
# 0.30 \le x_1 \le 0.70, \qquad 0.10 \le x_2 \le 0.50, \qquad 0.05 \le x_3 \le 0.30, \qquad x_1 + x_2 + x_3 = 1.
# $$
#
# When engineers encounter a three-ingredient recipe for the first time, three pitfalls routinely compromise the study:
#
# - **Pitfall 1 — Trying a factorial box:** Setting $(x_1, x_2, x_3)$ independently to $(0.30, 0.10, 0.05)$ sums to $0.45 \ne 1.00$, while $(0.70, 0.50, 0.30)$ sums to $1.50 \ne 1.00$. Factorial corners violate mass conservation.
# - **Pitfall 2 — Dropping one slack ingredient:** Treating $(x_1, x_3)$ as independent and setting $x_2 = 1 - x_1 - x_3$ forces $x_2 = 0.65 > 0.50$ at $(0.30, 0.05)$ (sagging wet film) and $x_2 = 0.00 < 0.10$ at $(0.70, 0.30)$ (spray clogging), while hiding binary synergies inside asymmetric quadratic terms.
# - **Pitfall 3 — Shop-floor weighing slips:** Technicians weigh finite masses $m_1, m_2, m_3$ (say $45.0\text{ g}$, $25.0\text{ g}$, and $30.0\text{ g}$ ). If an under-pour delivers $23.0\text{ g}$ of solvent and the operator divides by the nominal $100\text{ g}$ target instead of actual $98.0\text{ g}$ total mass, the recorded row $(0.450, 0.230, 0.300)$ sums to $0.980$, breaking canonical column-space identities and producing a counterfeit $R^2 = 0.9997$.
#
# A rigorous mixture workflow treats all $q$ ingredients symmetrically on the constrained simplex polytope and audits mass closure before fitting a single parameter.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### The Simplex Constraint and a Concrete 4-Row Numeric Matrix Showing Rank Collapse
#
# Let a formulation contain $q \ge 2$ ingredients with mass (or volume or mole) fractions $x_1, x_2, \dots, x_q$. Mass conservation restricts every valid composition vector $\mathbf{x} = (x_1, \dots, x_q)^{\top}$ to the $(q - 1)$ dimensional regular probability simplex
#
# $$
# \mathcal{S}_{q-1} = \left\{ \mathbf{x} \in \mathbb{R}^q : x_i \ge 0 \text{ for } i = 1, \dots, q, \quad \sum_{i=1}^q x_i = 1 \right\}. \tag{15.1}
# $$
#
# For $q = 2$ binary blends, $\mathcal{S}_1$ is the line segment connecting $(1, 0)$ and $(0, 1)$; for $q = 3$ ternary blends, $\mathcal{S}_2$ is an equilateral triangle in $\mathbb{R}^3$; for $q = 4$ quaternary blends, $\mathcal{S}_3$ is a regular tetrahedron.
#
# Why can we not simply fit the familiar Chapter 07 second-order response-surface polynomial
#
# $$
# \eta(\mathbf{x}) = \beta_0 + \sum_{i=1}^q \beta_i x_i + \sum_{1 \le i < j \le q} \beta_{ij} x_i x_j + \sum_{i=1}^q \beta_{ii} x_i^2 \tag{15.2}
# $$
#
# directly to mixture data? Before writing general summation algebra, look at a concrete $q = 2$ numerical example. Suppose we test four binary resin–solvent blends at $x_1 \in \{0.0, 0.3, 0.7, 1.0\}$, so $x_2 = 1 - x_1 \in \{1.0, 0.7, 0.3, 0.0\}$. Evaluating all six columns $[1, x_1, x_2, x_1^2, x_1 x_2, x_2^2]$ of Eq. (15.2) produces the $4 \times 6$ design matrix
#
# $$
# \mathbf{M}_{\text{full}} =
# \begin{array}{c|cccccc}
# \text{Blend} & 1 & x_1 & x_2 & x_1^2 & x_1 x_2 & x_2^2 \\ \hline
# 1 & 1.00 & 0.00 & 1.00 & 0.00 & 0.00 & 1.00 \\
# 2 & 1.00 & 0.30 & 0.70 & 0.09 & 0.21 & 0.49 \\
# 3 & 1.00 & 0.70 & 0.30 & 0.49 & 0.21 & 0.09 \\
# 4 & 1.00 & 1.00 & 0.00 & 1.00 & 0.00 & 0.00
# \end{array}
# $$
#
# Check three arithmetic relationships across every row of $\mathbf{M}_{\text{full}}$:
#
# 1. **The intercept column is redundant:** Adding column $x_1$ and column $x_2$ gives $(0.00 + 1.00,   0.30 + 0.70,   0.70 + 0.30,   1.00 + 0.00)^{\top} = (1, 1, 1, 1)^{\top} = \operatorname{col}(1)$.
# 2. The $x_1^2$ column is redundant: Subtracting column $x_1 x_2$ from column $x_1$ gives $(0.00 - 0.00,   0.30 - 0.21,   0.70 - 0.21,   1.00 - 0.00)^{\top} = (0.00, 0.09, 0.49, 1.00)^{\top} = \operatorname{col}(x_1^2)$.
# 3. The $x_2^2$ column is redundant: Subtracting column $x_1 x_2$ from column $x_2$ gives $(1.00 - 0.00,   0.70 - 0.21,   0.30 - 0.21,   0.00 - 0.00)^{\top} = (1.00, 0.49, 0.09, 0.00)^{\top} = \operatorname{col}(x_2^2)$.
#
# Because three of the six columns are exact linear combinations of $[x_1, x_2, x_1 x_2]$, $\mathbf{M} _{\text{full}}^{\top}\mathbf{M} _{\text{full}}$ has rank $3$ rather than $6$ and is strictly non-invertible, no matter how many extra blends we run on $x_1 + x_2 = 1$.
#
# Now generalize those exact row identities to any number of ingredients $q \ge 2$. On $\mathcal{S}_{q-1}$, Eq. (15.2) contains $1 + q + \binom{q}{2} + q$ columns, of which $1 + q$ are redundant: multiplying $\beta_0$ by $\sum_{i=1}^q x_i = 1$ absorbs the constant column into the linear terms, and substituting $x_i = 1 - \sum_{j \ne i} x_j$ into each pure square yields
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
# Notice that nothing was approximated or thrown away in passing from Eq. (15.2) to Eq. (15.4): the $p = q + \binom{q}{2} = \binom{q+1}{2}$ remaining columns $[x_1, \dots, x_q, x_1 x_2, \dots, x_{q-1} x_q]$ span the *exact same* quadratic function space on $\mathcal{S}_{q-1}$, now with full column rank. Moreover, every parameter in Eq. (15.4) has an immediate physical meaning:
#
# - Linear terms $\beta_i^{\ast}$ are pure-component heights, not slopes: Evaluating Eq. (15.4) at pure vertex $\mathbf{e}_i$ (where $x_i = 1$ and $x_j = 0$ for all $j \ne i$ ) makes every cross-product $x_i x_j$ vanish and leaves $\eta(\mathbf{e} _i) = \beta_i^{\ast}$. Thus $\beta_i^{\ast}$ is the expected response of pure ingredient $i$, and the first sum $\sum_{i=1}^q \beta_i^{\ast} x_i$ is the **linear rule of mixtures** (ideal additive blending, a flat tilted plane over the simplex).
# - Cross-products $\beta_{ij}^{\ast}$ measure binary synergy or antagonism: Evaluating Eq. (15.4) at the 50:50 binary blend $\mathbf{x} = \frac{1}{2}\mathbf{e} _i + \frac{1}{2}\mathbf{e} _j$ gives $\eta = \frac{1}{2}(\beta_i^{\ast} + \beta_j^{\ast}) + \frac{1}{4}\beta_{ij}^{\ast}$. Rearranging gives $\beta_{ij}^{\ast} = 4\left[\eta\left(\frac{1}{2}\mathbf{e} _i + \frac{1}{2}\mathbf{e} _j\right) - \frac{1}{2}(\beta_i^{\ast} + \beta_j^{\ast})\right]$, four times the departure of the 50:50 blend from the rule-of-mixtures midpoint. A positive value ( $\beta_{ij}^{\ast} > 0$ ) signifies **binary synergism** (the two ingredients reinforce each other above their linear average, such as coalescing solvent aiding resin crosslinking), whereas $\beta_{ij}^{\ast} < 0$ signifies *binary antagonism* (plasticization or flocculation pulling performance below the linear average).
#
# When three ingredients interact simultaneously or a binary curve is skewed toward one vertex, we step up to Scheffé's **special-cubic** model (adding $\sum_{i<j<k} \beta_{ijk}^{\ast} x_i x_j x_k$, with $\binom{q}{1} + \binom{q}{2} + \binom{q}{3}$ terms) or *full-cubic* model (adding skew terms $\delta_{ij} x_i x_j (x_i - x_j)$, totalling $\binom{q+2}{3}$ linearly independent terms):
#
# $$
# \eta_{\text{cubic}}(\mathbf{x}) = \sum_{i=1}^q \beta_i^{\ast} x_i + \sum_{i < j} \beta_{ij}^{\ast} x_i x_j + \sum_{i < j} \delta_{ij} x_i x_j (x_i - x_j) + \sum_{i < j < k} \beta_{ijk}^{\ast} x_i x_j x_k. \tag{15.5}
# $$
#
# ### Why Centered $TSS$ Remains Mandatory Without an Explicit Intercept Column
#
# Equation (15.4) has no leading column of ones. When a data analyst passes a Scheffé matrix $\mathbf{M}$ into general-purpose regression software (`statsmodels.OLS(y, M)` or `sklearn.linear_model.LinearRegression(fit_intercept=False)`), the software typically sees `fit_intercept=False` and switches its total sum of squares from the mean-centered baseline $TSS_{\text{c}} = \sum_{u=1}^n (y_u - \bar{y})^2$ (with $n - 1$ total degrees of freedom) to the uncentered origin baseline $TSS_{\text{u}} = \sum_{u=1}^n y_u^2$ (with $n$ degrees of freedom).
#
# For a mixture model, that switch is a severe statistical bug. Even though `1` is not written as an individual column of $\mathbf{M}$, summing the first $q$ columns of $\mathbf{M}$ gives
#
# $$
# \sum_{i=1}^q \mathbf{M}_{:, i} = \begin{bmatrix} \sum_{i=1}^q x_{1i} \\ \vdots \\ \sum_{i=1}^q x_{ni} \end{bmatrix} = \begin{bmatrix} 1 \\ \vdots \\ 1 \end{bmatrix} = \mathbf{1}_n.
# $$
#
# Because $\mathbf{1}_n$ lies strictly inside the column space $\operatorname{col}(\mathbf{M})$, setting $\beta_1^{\ast} = \dots = \beta_q^{\ast} = \bar{y}$ and all $\beta_{ij}^{\ast} = 0$ reproduces the flat null model $\hat{y}_u = \bar{y}$ identically. Measuring improvement against $y = 0$ instead of $y = \bar{y}$ adds $n \bar{y}^2$ to both numerator and denominator of $R^2$: if average film hardness is $\bar{y} = 38\text{ Shore D}$ and random measurement noise is $\sigma = 1\text{ Shore D}$ on a completely inert recipe where no ingredient changes hardness at all, $RSS \approx n(1^2)$ while $TSS_{\text{u}} \approx n(38^2)$, producing a counterfeit $R_{\text{u}}^2 \approx 1 - 1/1444 = 0.9993$. In `engdoe.linmod.fit` (called under the hood by `engdoe.mixture.fit`), a thin-SVD projection test checks $\lVert \mathbf{1} _n - \mathbf{U}\mathbf{U}^{\top}\mathbf{1} _n \rVert_2 \le 10^{-9}\sqrt{n}$ (`has_intercept_subspace`) and enforces centered $TSS_{\text{c}}$, $df_{\text{reg}} = p - 1$, and $df_{\text{tot}} = n - 1$ automatically whenever mass closure holds.
#
# > **How to Read a Ternary Composition Diagram:**
# > Every three-component blend ( $x_1 + x_2 + x_3 = 1$ ) maps into a 2-D equilateral triangle via $X = x_2 + \frac{1}{2} x_3$ and $Y = \frac{\sqrt{3}}{2} x_3$ (`mx.ternary_xy`):
# > - **Corners & opposite edges:** Bottom-left $(0, 0)$ is pure Resin ( $x_1 = 1$ ), bottom-right $(1, 0)$ is pure Solvent ( $x_2 = 1$ ), and top $(1/2, \sqrt{3}/2)$ is pure Pigment ( $x_3 = 1$ ). Each edge *opposite* corner $i$ is the zero-ingredient boundary $x_i = 0$.
# > - **Parallel gridlines:** Dotted lines of constant $x_i = 0.2, 0.4, 0.6, 0.8$ run *parallel to the edge opposite vertex $i$* (horizontal lines hold Pigment $x_3$ constant).
# > - **Effect of bounds:** Lower bounds $x_i \ge L_i$ push all three walls inward into a smaller upright triangle, whereas upper bounds $x_i \le U_i$ slice off the three corners into a *6-sided irregular hexagon* (Figure 1b).
#
# ### Unconstrained Lattices, Constrained Polytopes, Pseudocomponents, and Component Traces
#
# Standard designs on the unconstrained simplex $\mathcal{S}_{q-1}$ match canonical polynomial orders directly:
#
# - A $\{q, m\}$ **simplex-lattice design** (Scheffé 1958) places blends at all $\binom{q + m - 1}{m}$ compositions whose coordinates take equally spaced values in $\{0, 1/m, 2/m, \dots, 1\}$ summing to $1$. For $q = 3, m = 2$, $\binom{4}{2} = 6$ runs sit at the 3 pure vertices and 3 binary midpoints — just enough to saturate the 6-term quadratic model with zero interior check points.
# - A **simplex-centroid design** (Scheffé 1963) contains the $2^q - 1$ equal-proportion centroids of every non-empty face of $\mathcal{S}_{q-1}$ ( $q$ pure vertices, $\binom{q}{2}$ binary midpoints, $\dots$, up to the grand centroid $(1/q, \dots, 1/q)$ ).
# - **Cornell's augmented simplex-axial design** appends the grand centroid and $q$ interior axial check blends $\mathbf{x} _{\text{ax}, i} = \frac{1}{2}\mathbf{e} _i + \frac{1}{2}(1/q)\mathbf{1} _q$ (halfway from the centroid to each vertex) to a $\{q, 2\}$ lattice, giving $10$ runs for $q = 3$ so interior cubic lack of fit can be tested against quadratic predictions.
#
# When manufacturing specifications impose bounds $0 \le L_i \le x_i \le U_i \le 1$, the experimental region becomes the convex polytope $\mathcal{P} = \{ \mathbf{x} \in \mathcal{S}_{q-1} : \mathbf{L} \le \mathbf{x} \le \mathbf{U} \}$. If only lower bounds are active ( $\sum_{k=1}^q L_k < 1$ and $U_i \ge 1 - \sum_{j \ne i} L_j$ for every $i$ ), $\mathcal{P}$ is an upright sub-simplex that maps onto the full unit simplex $\mathcal{S}_{q-1}$ via $L$ pseudocomponents:
#
# $$
# x_i' = \frac{x_i - L_i}{1 - \sum_{k=1}^q L_k}, \qquad x_i = L_i + \left(1 - \sum_{k=1}^q L_k\right) x_i', \qquad \sum_{i=1}^q x_i' = 1. \tag{15.6}
# $$
#
# Physically, $L_i$ is the mandatory minimum charge of ingredient $i$ committed to every batch, $1 - \sum_k L_k$ is the *adjustable formulation slack*, and $x_i'$ is the fraction of adjustable slack allocated to ingredient $i$. Even when upper bounds $U_i$ also truncate the corners, fitting Eq. (15.4) in $L$ pseudocomponents dramatically improves numerical conditioning because the pseudocomponent corners $x_i' = 1$ sit much closer to the data hull than the raw pure vertices $x_i = 1$.
#
# When both lower and upper bounds are active, **McLean and Anderson (1966)** enumerate the extreme corners of $\mathcal{P}$ by choosing one free ingredient $f \in \{1, \dots, q\}$, holding the remaining $q - 1$ ingredients at each of their $2^{q-1}$ combinations of $\{L_j, U_j\}$, setting $x_f = 1 - \sum_{j \ne f} x_j$, and retaining vectors satisfying $L_f \le x_f \le U_f$. To place check blends on the edges and faces of $\mathcal{P}$, *Piepel (1988)* showed that one must group vertices lying on each active bound hyperplane $x_j = L_j$ or $x_j = U_j$ and verify affine dimension $d$ (`mx.face_centroids`), rather than naively averaging all $\binom{V}{2}$ vertex pairs (which scatters diagonal chords across the interior of the polygon).
#
# Finally, how should an engineer plot a "one-ingredient sensitivity curve" around a baseline recipe $\mathbf{s} = (s_1, \dots, s_q)^{\top} \in \mathcal{S} _{q-1}$? Two complementary rays are standard in industrial formulation work:
#
# - **Cox's (1971) component-effect trace (`mx.cox_trace`):** Varies ingredient $i$ by $\Delta_i = x_i - s_i \in [-s_i, 1 - s_i]$ along the straight line passing from pure vertex $\mathbf{e}_i$ through $\mathbf{s}$ to the opposite simplex face $x_i = 0$, holding all other $q - 1$ ingredients in their *constant raw baseline ratios* $x_j / x_m = s_j / s_m$:
#
# $$
# x_i(\Delta_i) = s_i + \Delta_i, \qquad x_j(\Delta_i) = s_j \frac{1 - (s_i + \Delta_i)}{1 - s_i} = s_j \left( 1 - \frac{\Delta_i}{1 - s_i} \right) \quad (j \ne i). \tag{15.7}
# $$
#
# - **Piepel's (1982) pseudocomponent-direction trace:** Applies Eq. (15.7) in $L$ pseudocomponent coordinates $\mathbf{s}'$, marching from $\mathbf{s}$ toward the $L$ pseudocomponent vertex $\mathbf{e} _i^{(L)} = \mathbf{L} + (1 - \sum_k L_k)\mathbf{e} _i$ rather than the raw vertex $\mathbf{e}_i$. Along a Piepel ray, the other ingredients maintain constant ratios of their *above-minimum slacks* $(x_j - L_j) / (s_j - L_j)$. When one ingredient in $\mathbf{s}$ sits very close to a strict lower bound $L_j$, a Cox ray moving away from vertex $i$ ( $\Delta_i > 0$ ) shrinks all $x_j$ proportionally toward $0$ and can hit $x_j = L_j$ prematurely, whereas Piepel's ray aims directly toward the feasible corner region. Inside well-centered windows such as our coating centroid $\mathbf{s} = (0.5083, 0.3083, 0.1833)$, both rays traverse the heart of the feasible hexagon, and Cox's ray directly preserves the physical ratio of solvent-to-pigment dispersion mass as resin is added.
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
# | $\mathbf{s}$ | Reference blend for component-effect sensitivity traces | $\mathbf{s} \in \mathcal{S}_{q-1}$, $\sum_{i=1}^q s_i = 1$ |
# | $\Delta_i$ | Change in component $i$ from reference $s_i$ along Cox ray | $\text{kg}\cdot\text{kg}^{-1}$, $\Delta_i \in [-s_i, 1 - s_i]$ |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Before running any code, let us verify three core mixture calculations by hand for our three-component coating system with generating response surface $\eta(\mathbf{x}) = 40 x_1 + 15 x_2 + 55 x_3 + 30 x_1 x_2 - 20 x_2 x_3\text{ Shore D}$ and bounds $\mathbf{L} = (0.30, 0.10, 0.05)$, $\mathbf{U} = (0.70, 0.50, 0.30)$:
#
# 1. **Scheffé synergy arithmetic at a constrained vertex:** Consider blend $\mathbf{x} = (0.60, 0.10, 0.30)$ (`blend 10`). Its mass sum is $0.60 + 0.10 + 0.30 = 1.00$. Ideal linear blending predicts $40(0.60) + 15(0.10) + 55(0.30) = 24.0 + 1.5 + 16.5 = 42.0\text{ Shore D}$. Adding binary blending terms $+30(0.60)(0.10) - 20(0.10)(0.30) = +1.8 - 0.6 = +1.2\text{ Shore D}$ yields $\eta = 43.2\text{ Shore D}$ (resin–solvent coalescing synergy outweighs solvent–pigment softening antagonism).
# 2. **Pseudocomponent transformation:** The lower-bound sum is $\sum_{k=1}^3 L_k = 0.30 + 0.10 + 0.05 = 0.45$, leaving adjustable slack $1 - 0.45 = 0.55$. By Eq. (15.6), $\mathbf{x} = (0.60, 0.10, 0.30)$ maps to $\mathbf{x}' = ((0.60 - 0.30)/0.55,   (0.10 - 0.10)/0.55,   (0.30 - 0.05)/0.55) = (6/11, 0, 5/11) \approx (0.5455, 0.0000, 0.4545)$, whose entries sum to $11/11 = 1$.
# 3. **Cox-direction step:** Starting from the simplex centroid $\mathbf{s} = (1/3, 1/3, 1/3)$ and increasing resin by $\Delta_1 = +0.20$ gives $x_1 = 1/3 + 0.20 = 0.5333$. The remaining $1 - x_1 = 0.4667$ is divided between solvent and pigment in their baseline $1 : 1$ ratio: $x_2 = x_3 = \frac{1/3}{2/3}(0.4667) = 0.2333$, preserving $x_1 + x_2 + x_3 = 1.0000$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# To ensure there are no black boxes in constrained mixture design or canonical fitting, we implement three foundational routines directly in pure NumPy:
#
# 1. `extreme_vertices_scratch(lower, upper)`: McLean–Anderson enumeration over each free coordinate $f \in \{0, \dots, q-1\}$ and the $2^{q-1}$ bound combinations of the remaining coordinates.
# 2. `scheffe_quadratic_ols(X, y)`: builds the $\binom{q+1}{2}$ canonical columns $[x_1, \dots, x_q, x_1 x_2, \dots]$, solves least squares via thin SVD $\mathbf{M} = \mathbf{U}\operatorname{diag}(\mathbf{s})\mathbf{V}^{\top}$, explicitly checks $\lVert \mathbf{1} _n - \mathbf{U}\mathbf{U}^{\top}\mathbf{1} _n \rVert_2$, and contrasts centered $R^2$ against the erroneous uncentered formula.
# 3. `cox_ray_scratch(ref, comp_idx, deltas)`: evaluates Eq. (15.7) along a chosen component direction.
#
# > **Numerical Watch-Outs:**
# > - Uncentered $R^2$ trap in generic OLS: Never trust the default $R^2$ returned by `statsmodels.OLS(y, M).fit()` without an explicit constant column on a Scheffé matrix; it divides $RSS$ by uncentered $\sum y_u^2$ and reports spurious $R^2 > 0.99$. Always check $\mathbf{1}_n \in \operatorname{col}(\mathbf{M})$ and center $TSS$ around $\bar{y}$.
# > - **Interior chords vs. Piepel boundary edges:** Averaging all $\binom{6}{2} = 15$ vertex pairs of a 6-vertex irregular hexagon produces 9 interior chords in addition to the 6 true perimeter midpoints. True edge centroids lie on active bound hyperplanes $x_j = L_j$ or $x_j = U_j$ of affine dimension $1$ (`mx.face_centroids`).
# > - **Pure-component extrapolation inflation:** On a tightly constrained subregion, pure vertices $\mathbf{e}_i$ lie far outside the data hull, inflating $\operatorname{SE}(\hat{\beta}_i^{\ast})$ by an order of magnitude via $(\mathbf{M}^{\top}\mathbf{M})^{-1}$ covariance off-diagonals even when interior surface predictions $\hat{\eta}(\mathbf{x})$ have sub-unit standard errors. Fit in $L$ pseudocomponents or interpret predictions inside $\mathcal{P}$ rather than isolated $\hat{\beta}_i^{\ast}$ p-values.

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
# Look closely at the two $R^2$ values printed on the second line above for Cornell's 10-run unconstrained simplex-axial design ( $\bar{y} = 37.18\text{ Shore D}$ ): `mx.fit` and our centered SVD formula agree to four decimals at $R^2 = 0.9988$, whereas the uncentered formula `1 - RSS / (y @ y)` reports $R^2 = 0.9999$ — masking nine-tenths of the true residual variance fraction $1 - R^2$ ( $0.0001$ instead of $0.0012$ ) simply by crediting the $37.18\text{ Shore D}$ grand mean to the model. On narrow constrained industrial datasets where total hardness variation across the feasible polygon is only $6\text{--}10\text{ Shore D}$ rather than $40\text{ Shore D}$ (as in `coating_mixture.csv` next), this uncentered distortion becomes far worse, inflating a modest $R^2 = 0.96$ into a misleading $0.9997$ or turning pure white noise into $R^2 > 0.99$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Auditing and Fitting the Constrained Coating Dataset (`coating_mixture.csv`)
#
# Let us load the laboratory dataset `coating_mixture.csv`, which records 12 experimental polyurethane coating formulations sampled from the 6 McLean–Anderson extreme vertices, 5 of the 6 Piepel boundary edge midpoints, and the overall polytope centroid for $0.30 \le x_1 \le 0.70$ (resin), $0.10 \le x_2 \le 0.50$ (solvent), and $0.05 \le x_3 \le 0.30$ (pigment). First, we audit mass closure $\sum_{i=1}^3 x_{ui}$ across all 12 rows and verify Piepel's true boundary face centroids (`mx.face_centroids`). Then we fit the 6-term quadratic Scheffé model in three ways — unnormalized raw rows (`normalize=False`), mass-renormalized raw proportions (`normalize=True`), and $L$ pseudocomponents — and walk through every printed coefficient.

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

assert not fit_unnorm["has_intercept_subspace"], "Unclosed Blend 7 breaks 1_n in col(M)"
assert fit_renorm["has_intercept_subspace"] and fit_renorm["simplex_max_deviation"] < 1e-15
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
print(
    f"Renormalized fit: sigma = {fit_renorm['sigma']:.3f} Shore D, centered TSS = {fit_renorm['tss']:.2f} Shore D^2, "
    f"R^2 = {fit_renorm['r2']:.4f}, R^2_pred = {fit_renorm['r2_pred']:.4f}"
)
print(
    f"Unnormalized fit (unclosed Blend 7): sigma = {fit_unnorm['sigma']:.3f} Shore D, "
    f"uncentered TSS = {fit_unnorm['tss']:.2f} Shore D^2, spurious R^2 = {fit_unnorm['r2']:.4f}"
)

print("\nEquivalent Scheffe quadratic model in L-pseudocomponents x' = (x - L) / 0.55:")
table(
    [(n, b, se) for n, b, se in zip(fit_pseudo["names"], fit_pseudo["coef"], fit_pseudo["se"])],
    ["pseudo-term", "coef (Shore D)", "SE"],
    "%.3f",
)

# %% [markdown]
# ### Step-by-Step Walkthrough of the Fitted Scheffé Tables
#
# For self-study, take two minutes to read every number in the two tables above against the physical meaning of Eq. (15.4) — because mixture regression output looks superficially like an ordinary factorial table while meaning something completely different:
#
# 1. Why unnormalized fitting (`normalize=False`) barely moves $\hat{\sigma}$ yet catastrophically corrupts $TSS$, $R^2$, and extrapolations:
#    Compare the two summary lines directly below the first table. Leaving Blend 7 at its unclosed sum $0.450 + 0.230 + 0.300 = 0.980$ leaves the residual standard deviation almost unchanged ( $0.951\text{ Shore D}$ vs. $0.950\text{ Shore D}$ ). Why? Because breaking $\sum_{i=1}^3 x_{7,i} = 1$ in a single row frees the vector $\sum_{i=1}^3 \mathbf{M} _{:,i} = (1, \dots, 0.98, \dots, 1)^{\top}$ from $\mathbf{1}_{12}$, giving least squares an extra directional tilt to absorb Blend 7's $0.020$ mass deficit with almost no increase in $RSS$. Simultaneously, however, $\mathbf{1}_{12} \notin \operatorname{col}(\mathbf{M})$ trips `has_intercept_subspace = False`, jumping $TSS$ more than 120-fold from centered $140.28\text{ Shore D}^2$ to uncentered $\sum y_u^2 = 17{,}372.65\text{ Shore D}^2$, inflating $R^2$ from $0.9614$ to a spurious $0.9997$, and shifting the extrapolated pure-pigment coefficient $\hat{\beta}_3^{\ast}$ by nearly $6\text{ Shore D}$ (from $41.95$ to $47.89\text{ Shore D}$ ). Note also the shop-floor audit distinction: if the technician actually poured $23.0\text{ g}$ of solvent into a $98.0\text{ g}$ batch, **mass renormalization** $\tilde{\mathbf{x}}_7 = (0.450, 0.230, 0.300) / 0.980 = (0.4592, 0.2347, 0.3061)$ recovers the true cured composition; if $25.0\text{ g}$ was poured and `0.230` was a notebook transcription typo, the true composition was $(0.450, 0.250, 0.300)$ (tested head-to-head in Exercise 2).
# 2. **How to read the three linear terms (`resin = 35.989`, `solvent = 7.975`, `pigment = 41.952 Shore D`):**
#    These are **extrapolated pure-component hardnesses** at $(1, 0, 0)$, $(0, 1, 0)$, and $(0, 0, 1)$ — *not* slopes. Beginners often look at `solvent: p = 0.429` and `pigment: p = 0.216` and mistakenly propose dropping `solvent` and `pigment` from the model. Never drop a linear Scheffé term $x_i$ on the basis of its p-value: $t_i = \hat{\beta} _i^{\ast} / \operatorname{SE}(\hat{\beta} _i^{\ast})$ merely tests the physically meaningless null hypothesis $H_0: \eta(\mathbf{e} _i) = 0\text{ Shore D}$ (whether pure pigment has zero hardness), and dropping $x_i$ forces the predicted surface through $0\text{ Shore D}$ at corner $i$ while destroying constant-subspace closure $\sum x_i = 1$.
# 3. **How to read the three binary blending terms (`resin*solvent = +55.693`, `resin*pigment = +25.880`, `solvent*pigment = -4.250 Shore D`):**
#    Unlike linear terms, $H_0: \beta_{ij}^{\ast} = 0$ genuinely tests whether pair $(i, j)$ blends linearly (ideal rule of mixtures) or nonlinearly. The large positive estimate $\hat{\beta}_{12}^{\ast} = +55.693\text{ Shore D}$ ( $p = 0.059$, capturing the generating $+30\text{ Shore D}$ synergy under tight subregion collinearity) indicates **positive resin–solvent synergy**: moderate coalescing solvent helps polyurethane chains interdiffuse before curing, bowing the hardness surface *above* the straight line connecting pure resin and pure solvent. By contrast, `resin*pigment` ( $p = 0.627$ ) and `solvent*pigment` ( $p = 0.935$ ) carry standard errors of $\approx 50\text{ Shore D}$ because $x_3$ spans only $0.05\text{--}0.30$, meaning our 12 blends constrain interior predictions tightly ( $R_{\text{pred}}^2 = 0.8601$ ) while leaving distant pure-pigment curvature weakly resolved.
# 4. Why $L$ pseudocomponents shrink standard errors up to fourfold without changing a single prediction:
#    In the second table, `R' = 39.298`, `S' = 29.188`, and `P' = 42.840 Shore D` represent predicted hardness at the three **pseudocomponent corners** $(0.85, 0.10, 0.05)$, $(0.30, 0.65, 0.05)$, and $(0.30, 0.10, 0.60)$, which sit just outside the feasible hexagon instead of all the way at $x_i = 1$. Consequently, $\operatorname{SE}$ on the pigment corner drops fourfold from $30.308$ to $7.531\text{ Shore D}$, and every binary term scales by the exact squared slack factor $(1 - \sum L_k)^2 = 0.55^2 = 0.3025$ (check: $0.3025 \times 55.693 = 16.847\text{ Shore D}$ and $0.3025 \times 23.978 = 7.253\text{ Shore D}$, preserving the exact same t-ratio $2.323$ and $p = 0.059$ ).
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
# - **Figure 1(a) (Tier 1 exact design geometry):** Shows how classical unconstrained designs populate $\mathcal{S}_2$. The 6-point $\{3, 2\}$ simplex lattice (cobalt circles) samples only pure corners and binary edges, leaving the interior unprobed; the 7-point simplex centroid adds the grand centroid $(1/3, 1/3, 1/3)$ (crimson square); and Cornell's 10-point augmented design adds three interior axial check blends $(2/3, 1/6, 1/6)$ and permutations (cerulean triangles) so ternary curvature can be checked against a quadratic fit.
# - **Figure 1(b) (Tier 1 polytope geometry + Tier 2 synthetic audit):** The six component bounds carve out an irregular 6-sided hexagon inside $\mathcal{S}_2$ containing zero pure corners: its horizontal bottom and top edges sit on $x_3 = 0.05$ and $x_3 = 0.30$, its left and right slant edges sit on $x_2 = 0.10$, $x_2 = 0.50$, $x_1 = 0.30$, and $x_1 = 0.70$. McLean–Anderson enumeration identifies the 6 extreme vertices (indigo circles), `mx.face_centroids` places 6 true perimeter midpoints (coral diamonds) plus the overall centroid $\mathbf{s} = (0.5083, 0.3083, 0.1833)$ (carmine square), and the red ring flags Blend 7 whose unclosed recorded sum of $0.980$ shifts it off the upper-pigment edge $x_3 = 0.30$.
# - **Figure 2(a) (Tier 2 synthetic recovery surface):** Contours of the renormalized quadratic Scheffé fit clipped strictly to the feasible coating polygon. Moving leftward and upward (displacing solvent $x_2$ down to its $0.10$ atomization floor while raising resin $x_1$ and pigment $x_3$ ) climbs steadily across the $40\text{ Shore D}$ contour, reaching its constrained maximum of $42.85\text{ Shore D}$ (95% CI $[40.96, 44.74]\text{ Shore D}$ ) at the upper-left extreme vertex $(x_1, x_2, x_3) = (0.600, 0.100, 0.300)$.
# - **Figure 2(b) (Tier 2 model sensitivity + uncertainty):** Solid curves and shaded 95% confidence ribbons trace each ingredient along its Cox ray Eq. (15.7) through the centroid $\mathbf{s}$ inside the feasible polygon, while faint dashed tails show extrapolation outside the bounds. All three curves cross at $(\Delta_i = 0, \hat{\eta} = 39.30\text{ Shore D})$. Increasing solvent ( $\Delta_2 > 0$, blue curve) plasticizes and softens the film sharply; increasing pigment ( $\Delta_3 > 0$, red curve) stiffens it almost linearly; and increasing resin ( $\Delta_1 > 0$, purple curve) bows upward across the $40\text{ Shore D}$ specification line thanks to the $+55.69\text{ Shore D}$ resin–solvent coalescing synergy ( $\hat{\beta}_{12}^{\ast}$ ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | Spurious $R^2 > 0.99$ on flat formulations | Generic OLS software switches to uncentered $\sum y_u^2$ when the explicit intercept column is dropped | Verify $\mathbf{1}_n \in \operatorname{col}(\mathbf{M})$ and compute $R^2 = 1 - RSS / \sum (y_u - \bar{y})^2$ (`mx.fit` enforces this automatically) |
# | Row sums $\sum x_{ui} \ne 1.000$ | Bench-scale weighing slip, volatile solvent flash-off, or rounding to two decimals | Audit `np.abs(X.sum(axis=1) - 1.0)` before fitting; distinguish actual composition shift (renormalize) from transcription typo or hidden $(q+1)$ th component |
# | Huge pure-component SEs ( $\operatorname{SE}(\hat{\beta}_i^{\ast}) \gg \hat{\sigma}$ ) | Tightly bounded subregion keeps all blends far from pure vertices $\mathbf{e}_i$ | Transform to $L$ pseudocomponents (`mx.pseudo_components`) or judge model adequacy via interior prediction intervals and $R_{\text{pred}}^2$, never individual $\hat{\beta}_i^{\ast}$ t-tests |
# | **Zero pure-error degrees of freedom** | Saturated lattice or unreplicated extreme-vertex candidate set | Replicate the polytope centroid and 2–3 vertices (via D-optimal point exchange on candidates with repeats allowed) to separate lack of fit from batch-to-batch weighing noise |
#
# ### Key Takeaways
#
# - Mixture proportions live on the $(q - 1)$ dimensional simplex $\sum_{i=1}^q x_i = 1$; removing the collinear intercept and pure squares yields Scheffé's canonical polynomials, whose linear parameters measure extrapolated pure-component responses and whose cross-products measure binary and ternary blending synergies.
# - Even without an explicit intercept column, the constant vector equals $\sum_{i=1}^q \mathbf{x} _i$, so ANOVA degrees of freedom ( $p - 1$ for regression, $n - 1$ total) and $R^2$ must remain mean-centered; a single unclosed row breaks $\mathbf{1}_n \in \operatorname{col}(\mathbf{M})$ and corrupts $TSS$ and $R^2$.
# - Upper and lower ingredient bounds truncate the simplex into a convex polytope mapped by McLean–Anderson extreme vertices and Piepel true boundary face centroids; $L$ pseudocomponents stabilize parameter standard errors without altering fitted predictions, while Cox and Piepel traces provide physically realizable one-component sensitivity curves.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why can we not interpret the raw coefficient difference beta_1* - beta_2* as "the main effect of increasing component 1" at an interior blend?</strong></summary>
#
# At pure vertices, $\beta_1^{\ast} - \beta_2^{\ast}$ compares $100\%$ component 1 against $100\%$ component 2. At an interior formulation $\mathbf{s}$, increasing $x_1$ by $\Delta_1$ requires decreasing some combination of $x_2, \dots, x_q$ by $\Delta_1$, and when binary synergy terms $\beta_{ij}^{\ast} x_i x_j$ are non-zero the local slope depends on *which* other ingredients absorb the displacement and on the current blend ratios. Cox's direction resolves this ambiguity by holding all $j \ne 1$ in constant baseline proportion $s_j / (1 - s_1)$, while Piepel's direction holds above-minimum slack proportions $(s_j - L_j) / \sum_{m \ne 1}(s_m - L_m)$ constant.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Under what condition on the bounds (L_i, U_i) do L-pseudocomponents map the feasible region onto the entire standard simplex S_(q-1)?</strong></summary>
#
# The $L$ pseudocomponent region equals the full unit simplex $\mathcal{S}_{q-1}$ if and only if $\sum_{k=1}^q L_k < 1$ and no upper bound truncates any pseudocomponent vertex — that is, $U_i \ge L_i + \left(1 - \sum_{k=1}^q L_k\right) = 1 - \sum_{j \ne i} L_j$ for every $i = 1, \dots, q$. In our coating dataset, $1 - (L_2 + L_3) = 0.85 > U_1 = 0.70$, $1 - (L_1 + L_3) = 0.65 > U_2 = 0.50$, and $1 - (L_1 + L_2) = 0.60 > U_3 = 0.30$, so all three upper bounds truncate the corners and create a 6-vertex hexagon rather than a triangle.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: A chemist fits a quadratic Scheffe model in 4 components (p = 10 terms) to a 10-blend {4, 2} simplex-lattice design. What goes wrong if they ask for an internal lack-of-fit test?</strong></summary>
#
# A $\{4, 2\}$ simplex lattice has $\binom{4 + 2 - 1}{2} = 10$ distinct runs for $p = 10$ quadratic parameters, leaving $n - p = 0$ residual degrees of freedom (an exact interpolation of the 10 data points with $RSS = 0$ ). Neither experimental error variance $\sigma^2$ nor ternary cubic lack of fit can be estimated without adding interior check points (such as the overall centroid and 4 Cornell axial blends) plus at least 3–4 replicate batches for pure error.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Complete the three exercises below to consolidate both the algebra and algorithmic design of mixture experiments. Full derivations, self-verifying code, and diagnostic plots are provided in the [Worked Solutions](../solutions/15_solutions.ipynb).
#
# 1. **[Verify] Testing ternary synergy with the special-cubic Scheffé model:** Fit both the quadratic ( $p = 6$ ) and special-cubic ( $p = 7$, adding $\beta_{123}^{\ast} x_1 x_2 x_3$ ) Scheffé models to the mass-renormalized `coating_mixture.csv` dataset. Compute the extra-sum-of-squares partial $F$ statistic $F = \frac{(RSS_{\text{quad}} - RSS_{\text{sc}}) / 1}{RSS_{\text{sc}} / df_{\text{sc}}}$ and its p-value via `engdoe.special.f_sf`, verify that $F$ equals the squared t-statistic of $\hat{\beta}_{123}^{\ast}$ to within $10^{-10}$, and confirm quantitatively that $p > 0.25$ (no ternary synergy is supported).
# 2. **[Diagnose] Weighing-slip transcription vs. actual charge error:** Suppose laboratory logbooks reveal two competing hypotheses for Blend 7 (`[0.450, 0.230, 0.300]`, hardness $40.32\text{ Shore D}$ ): Hypothesis A (actual solvent under-charge, cured blend was `[0.450, 0.230, 0.300] / 0.98`) vs. Hypothesis B (notebook typo where solvent was actually charged at `0.250`, so cured blend was `[0.450, 0.250, 0.300]`). Refit the quadratic Scheffé model under both hypotheses and compare with the naive unnormalized fit: verify that the unclosed fit breaks constant-subspace closure (`has_intercept_subspace == False`), triggering an uncentered $TSS > 17{,}000\text{ Shore D}^2$ and spurious $R^2 > 0.999$, whereas both mass-closed hypotheses restore `has_intercept_subspace == True`, centered $TSS \approx 140.3\text{ Shore D}^2$, and agree within $0.30\text{ Shore D}$ across the entire feasible polytope.
# 3. **[Extend] D-optimal 10-blend constrained mixture design via point exchange:** Using the 13 candidate points formed by uniting the 6 McLean–Anderson extreme vertices and `mx.face_centroids(V, max_dim=2, lower=lower, upper=upper)` for `lower = [0.30, 0.10, 0.05]`, `upper = [0.70, 0.50, 0.30]`, implement a multi-start Fedorov/point-exchange optimizer (allowing candidate repeats for pure-error replication) that selects $N = 10$ blends maximising $\log\det(\mathbf{M}^{\top}\mathbf{M})$ for the 6-term quadratic Scheffé model. Verify that your design achieves full rank $6$, strictly higher $\log\det(\mathbf{M}^{\top}\mathbf{M})$ than the mean over 200 random full-rank 10-blend draws from the candidate set, and includes replicated vertices that supply $df_{\text{PE}} \ge 2$ pure-error degrees of freedom.
#
# ### References
#
# - Scheffé, H. (1958). Experiments with mixtures. *Journal of the Royal Statistical Society: Series B*, 20(2), 344–360.
# - McLean, R. A., & Anderson, V. L. (1966). Extreme vertices design of mixture experiments. *Technometrics*, 8(3), 447–454.
# - Cox, D. R. (1971). A note on polynomial response functions for mixtures. *Biometrika*, 58(1), 155–159.
# - Piepel, G. F. (1982). Measuring component effects in constrained mixture experiments. *Technometrics*, 24(1), 29–39.
# - Piepel, G. F. (1988). Programs for generating extreme vertices and centroids of linearly constrained experimental regions. *Journal of Quality Technology*, 20(2), 125–139.
# - Cornell, J. A. (2002). *Experiments with Mixtures: Designs, Models, and the Analysis of Mixture Data* (3rd ed.). John Wiley & Sons.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Section 11.6). John Wiley & Sons.
