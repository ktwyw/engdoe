# %% [markdown]
# # 10 · Optimal Designs by Coordinate Exchange
#
# Classical response-surface designs such as full factorials, central composite designs, and Box-Behnken layouts assume a regular hypercube or hypersphere, a full second-order polynomial, and an experimental budget dictated by the geometry of the table. Industrial reactor and materials campaigns frequently violate at least one of those premises: a thermal-runaway interlock may cut off a high-temperature, high-concentration corner, an equipment schedule may cap a pilot campaign at exactly $N = 11$ charges, or mechanistic kinetics may drop specific cross-terms while retaining others. Optimal experimental design replaces catalog lookup with numerical optimization of the model information matrix over whatever candidate region and run budget the process permits.
#
# **Prerequisites:** Chapters 07 ([07_central_composite_designs_and_the_second_order_model.ipynb](./07_central_composite_designs_and_the_second_order_model.ipynb)) and 08 ([08_box_behnken_and_design_comparison.ipynb](./08_box_behnken_and_design_comparison.ipynb)).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Formulate** the normalized information matrix $\mathbf{M}(\xi) = N^{-1}\mathbf{X}^{\top}\mathbf{X}$ and compute the alphabetical optimality criteria (D, A, I, and G) together with relative D-efficiency and Kiefer-Wolfowitz G-efficiency.
# 2. **Apply** the Kiefer-Wolfowitz (1960) General Equivalence Theorem to test whether a candidate design minimizes maximum scaled prediction variance across a bounded operating window.
# 3. **Implement** the Meyer-Nachtsheim (1995) coordinate-exchange algorithm with rank-1 Sherman-Morrison determinant updates and ridge-regularized warm-up from scratch in NumPy.
# 4. **Construct** custom D-optimal and I-optimal response-surface designs on irregular, safety-constrained process domains where classical tabulated designs cannot be executed.
#
# ### Engineering Context
#
# Consider a jacketed batch polymerization reactor in which jacket temperature $T \in [160, 200]\text{ }^\circ\text{C}$ and initial monomer feed concentration $C \in [1.0, 3.0]\text{ mol L}^{-1}$ govern polymer conversion and molecular-weight uniformity. In coded coordinates
#
# $$
# x_1 = \frac{T - 180}{20} \in [-1, 1], \qquad x_2 = \frac{C - 2.0}{1.0} \in [-1, 1],
# $$
#
# a standard second-order model requires $p = 6$ parameters: an intercept, two linear slopes, one interaction, and two pure quadratics. On an unconstrained square, a $3^2$ factorial uses $N = 9$ runs and a rotatable central composite design uses $N = 13$ runs. However, adiabatic calorimetry shows that simultaneous high temperature and high monomer loading exceed the cooling-jacket heat-removal capacity whenever
#
# $$
# x_1 + x_2 > 1.2 \quad \Longleftrightarrow \quad \frac{T - 180}{20} + (C - 2.0) > 1.2.
# $$
#
# Running at the upper-right corner $(x_1, x_2) = (+1, +1)$, corresponding to $T = 200\text{ }^\circ\text{C}$ and $C = 3.0\text{ mol L}^{-1}$, trips the emergency quench interlock. Neither a $3^2$ factorial nor a face-centered CCD can be executed unmodified, yet shifting the entire box inward sacrifices operating range and inflates parameter variances. By expressing experimental quality directly through the expanded model matrix $\mathbf{X}$, coordinate exchange places runs along the feasible safety boundary $x_1 + x_2 = 1.2$ and recovers nearly full parameter precision.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# Suppose an experiment executes $N$ runs at factor settings $\mathbf{z} _1, \dots, \mathbf{z} _N \in \mathcal{X} \subset \mathbb{R}^k$. A linear-in-parameters response model specifies a $p$ dimensional basis map $\mathbf{f} : \mathcal{X} \to \mathbb{R}^p$, producing observations
#
# $$
# \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}, \qquad \mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}, \qquad \operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \mathbf{I}_N, \tag{10.1}
# $$
#
# where row $i$ of the expanded model matrix $\mathbf{X} \in \mathbb{R}^{N \times p}$ is $\mathbf{f}(\mathbf{z}_i)^{\top}$. When $\operatorname{rank}(\mathbf{X}) = p$, ordinary least squares gives $\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}$ with covariance matrix $\operatorname{Cov}(\hat{\boldsymbol{\beta}}) = \sigma^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}$. Separating run count $N$ from per-run geometric placement defines the normalized information matrix of the empirical design measure $\xi = \{(\mathbf{z} _i, 1/N)\} _{i=1}^N$:
#
# $$
# \mathbf{M}(\xi) = \frac{1}{N}\mathbf{X}^{\top}\mathbf{X} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{f}(\mathbf{z}_i)\mathbf{f}(\mathbf{z}_i)^{\top}. \tag{10.2}
# $$
#
# At any query location $\mathbf{z} \in \mathcal{X}$, the predicted mean response $\hat{y}(\mathbf{z}) = \mathbf{f}(\mathbf{z})^{\top}\hat{\boldsymbol{\beta}}$ has variance $\operatorname{Var}[\hat{y}(\mathbf{z})] = \sigma^2 \mathbf{f}(\mathbf{z})^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{f}(\mathbf{z})$. Multiplying by $N / \sigma^2$ removes both process noise $\sigma^2$ and total run count $N$ to yield the dimensionless scaled prediction variance (SPV):
#
# $$
# \operatorname{SPV}(\mathbf{z}; \xi) = \frac{N \operatorname{Var}[\hat{y}(\mathbf{z})]}{\sigma^2} = N \mathbf{f}(\mathbf{z})^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{f}(\mathbf{z}) = \mathbf{f}(\mathbf{z})^{\top}\mathbf{M}(\xi)^{-1}\mathbf{f}(\mathbf{z}). \tag{10.3}
# $$
#
# **How to interpret per-run SPV scaling (a common self-study pitfall):** Notice the explicit factor of $N$ in Equation (10.3). Actual prediction uncertainty in physical units is $\operatorname{Var}[\hat{y}(\mathbf{z})] = (\sigma^2 / N)\operatorname{SPV}(\mathbf{z}; \xi)$. Multiplying by $N$ puts unequal-budget designs on an equal *per-run* footing: if you execute an exact duplicate of an $N$ run experiment (so total runs double to $2N$ ), actual prediction variance $\operatorname{Var}[\hat{y}(\mathbf{z})]$ drops by half, while $\mathbf{M}(\xi)$ and $\operatorname{SPV}(\mathbf{z}; \xi)$ remain unchanged. Conversely, if you add two extra runs at locations that barely reduce $\operatorname{Var}[\hat{y}(\mathbf{z})]$ at some point $\mathbf{z}_0$ (for example, adding corner runs when querying the center $\mathbf{z}_0 = \mathbf{0}$ ), then $\operatorname{Var}[\hat{y}(\mathbf{0})]$ shrinks only slightly while the multiplier $N$ increases from $9$ to $11$, causing $\operatorname{SPV}(\mathbf{0}; \xi)$ to *rise* even though actual prediction error went down. Always divide $\operatorname{SPV}$ by $N$ when comparing absolute prediction precision across different run budgets.
#
# ### Alphabetical Optimality Criteria and Decision Guide
#
# Because $\mathbf{M}(\xi)$ is a $p \times p$ symmetric positive-semidefinite matrix, no single scalar ordering dominates every application. The four classical alphabetical criteria summarize $\mathbf{M}(\xi)^{-1}$ according to whether the engineer cares most about model coefficients or response-surface predictions:
#
# | Criterion | Primary Engineering Goal | Objective Maximized by Optimizer | Coding / Scale Invariant? | Where Runs Typically Cluster |
# | :--- | :--- | :--- | :--- | :--- |
# | **D-optimal** | Pinpoint all $p$ model parameters jointly (screening, kinetic discrimination) | $\Phi_D = \log\det(\mathbf{X}^{\top}\mathbf{X})$ | Yes (invariant to nonsingular linear reparameterization) | Extreme corners and boundary vertices for maximum lever arm |
# | **A-optimal** | Minimize sum of individual parameter variances in coded units | $\Phi_A = -\operatorname{tr}\left[(\mathbf{X}^{\top}\mathbf{X})^{-1}\right]$ | No (depends on factor units and centering) | Balanced across boundaries with moderate interior support |
# | **I-optimal** | Map a smooth response surface accurately across the whole operating region | $\Phi_I = -N\operatorname{tr}\left[(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{W}\right]$ | Yes (integrates coordinate-free $\operatorname{SPV}$ over $\mathcal{X}$ ) | Shifts replicates toward the center and face midpoints where domain volume concentrates |
# | **G-optimal** | Guard against worst-case prediction spikes anywhere in $\mathcal{X}$ | $\Phi_G = -\max_{\mathbf{z}\in\mathcal{X}}\operatorname{SPV}(\mathbf{z}; \xi)$ | Yes (minimax over coordinate-free $\operatorname{SPV}$ ) | Spreads support across corners, edges, and center to cap boundary peaks at $\approx p$ |
#
# Let us examine the algebraic structure of each criterion in detail:
#
# 1. **D-optimality (determinant / parameter estimation):** Under Gaussian errors, the $(1-\alpha)$ joint confidence ellipsoid for $\boldsymbol{\beta}$,
#    $\{\boldsymbol{\beta} : (\boldsymbol{\beta} - \hat{\boldsymbol{\beta}})^{\top}(\mathbf{X}^{\top}\mathbf{X})(\boldsymbol{\beta} - \hat{\boldsymbol{\beta}}) \le p s^2 F_{1-\alpha, p, N-p}\}$, has volume proportional to $\det(\mathbf{X}^{\top}\mathbf{X})^{-1/2}$. Maximizing
#
#    $$
#    \Phi_D(\mathbf{X}) = \log\det(\mathbf{X}^{\top}\mathbf{X}) = p\log N + \log\det\mathbf{M}(\xi), \qquad D_{\text{eff}}(\xi, \xi_{\text{ref}}) = \left(\frac{\det\mathbf{M}(\xi)}{\det\mathbf{M}(\xi_{\text{ref}})}\right)^{1/p}, \tag{10.4}
#    $$
#
#    minimizes confidence-ellipsoid volume and remains invariant under nonsingular linear reparameterizations of $\mathbf{f}(\mathbf{z})$. Raising the determinant ratio to the $1/p$ power puts $D_{\text{eff}}$ on a per-run scale: a design with $D_{\text{eff}} = 0.90$ requires $1/0.90 \approx 1.11$ times as many runs to match the ellipsoid volume of $\xi_{\text{ref}}$.
#
# 2. **A-optimality (average coefficient variance):** Maximizing $\Phi_A(\mathbf{X}) = -\operatorname{tr}\left((\mathbf{X}^{\top}\mathbf{X})^{-1}\right)$ minimizes the sum of the individual parameter variances $\sigma^2 \sum_{j=1}^{p} [(\mathbf{X}^{\top}\mathbf{X})^{-1}] _{jj}$. Unlike $\Phi_D$, $\Phi_A$ depends on factor scaling and coding, so factors must always be scaled to $[-1, +1]$ before applying A-optimality.
#
# 3. **I-optimality (integrated prediction variance) and the cyclic trace trick:** When the goal is accurate surface prediction across the entire operating window $\mathcal{X}$, one minimizes the domain-averaged SPV. At first glance, evaluating $\int_{\mathcal{X}} \mathbf{f}(\mathbf{z})^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{f}(\mathbf{z}) d\mathbf{z}$ inside an optimizer looks prohibitively expensive because $(\mathbf{X}^{\top}\mathbf{X})^{-1}$ changes at every candidate coordinate move. However, because $\mathbf{f}(\mathbf{z})^{\top}\mathbf{A}\mathbf{f}(\mathbf{z})$ is a $1 \times 1$ scalar, it equals its own matrix trace, and the cyclic trace property $\operatorname{tr}(\mathbf{B}\mathbf{C}) = \operatorname{tr}(\mathbf{C}\mathbf{B})$ factors the design matrix out of the integral completely:
#
#    $$
#    \mathbf{f}(\mathbf{z})^{\top}\mathbf{A}\mathbf{f}(\mathbf{z}) = \operatorname{tr}\left(\mathbf{f}(\mathbf{z})^{\top}\mathbf{A}\mathbf{f}(\mathbf{z})\right) = \operatorname{tr}\left(\mathbf{A}\mathbf{f}(\mathbf{z})\mathbf{f}(\mathbf{z})^{\top}\right),
#    $$
#
#    where $\mathbf{A} = (\mathbf{X}^{\top}\mathbf{X})^{-1}$ is constant with respect to the integration variable $\mathbf{z}$. Moving the constant matrix $\mathbf{A}$ outside the integral yields
#
#    $$
#    \Phi_I(\mathbf{X}) = -\frac{1}{\lvert\mathcal{X}\rvert}\int_{\mathcal{X}} \operatorname{SPV}(\mathbf{z}; \xi)   d\mathbf{z}\Big|_{\text{exact}} = -N \operatorname{tr}\left((\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{W}\right), \qquad \mathbf{W} = \frac{1}{\lvert\mathcal{X}\rvert}\int_{\mathcal{X}} \mathbf{f}(\mathbf{z})\mathbf{f}(\mathbf{z})^{\top} d\mathbf{z}. \tag{10.5}
#    $$
#
#    Because $\mathbf{W}$ depends only on the domain geometry $\mathcal{X}$ and polynomial basis $\mathbf{f}$, we integrate $\mathbf{W}$ *once* before optimization starts; every candidate design evaluation during coordinate exchange reduces to a fast $p \times p$ matrix inner product $\sum_{a,b} [(\mathbf{X}^{\top}\mathbf{X})^{-1}] _{ab} W_{ab}$. Moreover, on a hyperrectangle $\mathcal{X} = \prod_{l=1}^k [a_l, b_l]$, every monomial entry of $\mathbf{W}$ factors into closed-form 1-D integrals $\frac{b_l^{m+1} - a_l^{m+1}}{(m+1)(b_l - a_l)}$, eliminating Monte Carlo integration noise completely.
#
# 4. **G-optimality and the Kiefer-Wolfowitz General Equivalence Theorem:** G-optimality guards against worst-case prediction error by maximizing $\Phi_G(\mathbf{X}) = -\max_{\mathbf{z}\in\mathcal{X}} \operatorname{SPV}(\mathbf{z}; \xi)$. Averaging $\operatorname{SPV}$ over the $N$ executed design points themselves always equals $p$:
#
#    $$
#    \frac{1}{N}\sum_{i=1}^{N} \operatorname{SPV}(\mathbf{z}_i; \xi) = \operatorname{tr}\left(\mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\right) = \operatorname{tr}(\mathbf{I}_p) = p.
#    $$
#
#    To see why this identity gives a universal lower bound on worst-case prediction error, picture $\operatorname{SPV}(\mathbf{z}; \xi)$ as a flexible canopy stretched over $\mathcal{X}$ whose average height at the $N$ support poles $\{\mathbf{z} _1, \dots, \mathbf{z} _N\}$ is locked at $p$. Because the maximum height over the entire region $\mathcal{X}$ can never be smaller than the average height across a subset of points inside $\mathcal{X}$, every full-rank design satisfies $\max_{\mathbf{z}\in\mathcal{X}} \operatorname{SPV}(\mathbf{z}; \xi) \ge p$. The best conceivable minimax canopy is completely level across all its support poles at height $p$, with no unvisited spot anywhere in $\mathcal{X}$ bulging above $p$. Kiefer and Wolfowitz (1960) proved that for continuous probability measures $\xi$ on compact $\mathcal{X}$, D-optimality and G-optimality achieve this exact ceiling together:
#
#    $$
#    \xi^{\ast} \text{ maximizes } \log\det\mathbf{M}(\xi) \quad \Longleftrightarrow \quad \max_{\mathbf{z}\in\mathcal{X}} \operatorname{SPV}(\mathbf{z}; \xi^{\ast}) = p \quad \Longleftrightarrow \quad G_{\text{eff}}(\xi^{\ast}) = \frac{p}{\max_{\mathbf{z}\in\mathcal{X}} \operatorname{SPV}(\mathbf{z}; \xi^{\ast})} = 1. \tag{10.6}
#    $$
#
#    Furthermore, $\operatorname{SPV}(\mathbf{z}; \xi^{\ast}) = p$ at every support point of $\xi^{\ast}$. For an exact $N$ run design where continuous optimal weights cannot be divided into integer counts, $G_{\text{eff}}(\xi) \in (0, 1]$ provides an absolute certificate of how close the discrete design is to the theoretical continuous optimum without knowing $\xi^{\ast}$ in advance.
#
# ### Coordinate Exchange and Chained Rank-1 Matrix Updates
#
# Exhaustive subset selection over a $q^k$ candidate grid scales as $\binom{q^k + N - 1}{N}$, which becomes intractable even for $k = 5$. Meyer and Nachtsheim (1995) avoided storing a $q^k$ candidate table altogether by cycling through each run $i \in \{1, \dots, N\}$ and each coordinate $l \in \{1, \dots, k\}$, scanning a 1-D grid of $q$ levels while holding all other entries fixed.
#
# Replacing row $i$ changes $\mathbf{f}(\mathbf{z}_i^{\text{old}}) = \mathbf{u}$ to $\mathbf{f}(\mathbf{z}_i^{\text{new}}) = \mathbf{v}$, which modifies $\mathbf{A} = \mathbf{X}^{\top}\mathbf{X}$ by a rank-2 update $\mathbf{A}_{\text{new}} = \mathbf{A} - \mathbf{u}\mathbf{u}^{\top} + \mathbf{v}\mathbf{v}^{\top}$. Rather than refactoring $\mathbf{A}_{\text{new}}$ from scratch in $\mathcal{O}(Np^2 + p^3)$ time for every grid candidate, we decompose the swap into a rank-1 downdate followed by a rank-1 update:
#
# 1. **Downdate step (remove old row):** Let $\mathbf{A}_{-} = \mathbf{A} - \mathbf{u}\mathbf{u}^{\top}$ remove old row $\mathbf{u}$. By the matrix determinant lemma and Sherman-Morrison formula,
#    $\det(\mathbf{A}_{-}) = \det(\mathbf{A})\left(1 - \mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{u}\right)$ and $\mathbf{A}_{-}^{-1} = \mathbf{A}^{-1} + \dfrac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^{\top}\mathbf{A}^{-1}}{1 - \mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{u}}$.
# 2. **Update step (insert candidate row):** Applying the determinant lemma a second time to $\mathbf{A} _{\text{new}} = \mathbf{A} _{-} + \mathbf{v}\mathbf{v}^{\top}$ for candidate row $\mathbf{v}$ gives $\det(\mathbf{A} _{\text{new}}) = \det(\mathbf{A} _{-})\left(1 + \mathbf{v}^{\top}\mathbf{A} _{-}^{-1}\mathbf{v}\right)$. Substituting $\mathbf{A}_{-}^{-1}$ cancels the scalar denominator $(1 - \mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{u})$ identically, yielding the exact determinant ratio in $\mathcal{O}(p^2)$ operations using only $\mathbf{A}^{-1}$:
#
# $$
# \frac{\det(\mathbf{A} - \mathbf{u}\mathbf{u}^{\top} + \mathbf{v}\mathbf{v}^{\top})}{\det(\mathbf{A})} = \left(1 - \mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{u}\right)\left(1 + \mathbf{v}^{\top}\mathbf{A}^{-1}\mathbf{v}\right) + \left(\mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{v}\right)^2. \tag{10.7}
# $$
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $T, C$ | Reactor jacket temperature and monomer concentration | $^\circ\text{C}$ ( $[160, 200]$ ), $\text{mol L}^{-1}$ ( $[1.0, 3.0]$ ) |
# | $\mathbf{z} = (x_1, \dots, x_k)^{\top}$ | Coded process factor vector | Dimensionless, $\mathcal{X} \subseteq [-1, 1]^k$ |
# | $N, p$ | Total experimental run budget and number of model parameters | Dimensionless integers ( $N \ge p$ ) |
# | $\mathbf{X}$ | Expanded polynomial model matrix with rows $\mathbf{f}(\mathbf{z}_i)^{\top}$ | Dimensionless, $\mathbb{R}^{N \times p}$ |
# | $\mathbf{M}(\xi)$ | Normalized information matrix $N^{-1}\mathbf{X}^{\top}\mathbf{X}$ | Dimensionless, $\mathbb{R}^{p \times p}$ |
# | $\mathbf{W}$ | Exact domain moment matrix $\lvert\mathcal{X}\rvert^{-1}\int_{\mathcal{X}}\mathbf{f}(\mathbf{z})\mathbf{f}(\mathbf{z})^{\top} d\mathbf{z}$ | Dimensionless, $\mathbb{R}^{p \times p}$ |
# | $\operatorname{SPV}(\mathbf{z}; \xi)$ | Scaled prediction variance $N\mathbf{f}(\mathbf{z})^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{f}(\mathbf{z})$ | Dimensionless ( $\ge 0$, max $\ge p$ ) |
# | $D_{\text{eff}}, G_{\text{eff}}$ | Per-run D-efficiency and Kiefer-Wolfowitz G-efficiency | Dimensionless ratios in $[0, 1]$ |
#
# ### Worked Arithmetic Example (Hand Check)
#
# Consider a $N = 4$ run first-order model in $k = 2$ coded factors on $\mathcal{X} = [-1, 1]^2$, so $\mathbf{f}(x_1, x_2) = [1, x_1, x_2]^{\top}$ and $p = 3$. Compare the full $2^2$ corner design $\mathbf{Z}_{\text{corner}} = \{(-1,-1), (+1,-1), (-1,+1), (+1,+1)\}$ against an overly cautious half-range design $\mathbf{Z}_{\text{half}} = \{(-0.5,-0.5), (+0.5,-0.5), (-0.5,+0.5), (+0.5,+0.5)\}$:
#
# - **Information and D-criterion:** For $\mathbf{Z}_{\text{corner}}$, columns are mutually orthogonal with squared norms $4$, giving $\mathbf{X}^{\top}\mathbf{X} = \operatorname{diag}(4, 4, 4)$, $\det(\mathbf{X}^{\top}\mathbf{X}) = 64$, $\Phi_D = \ln 64 \approx 4.1589$, and $\mathbf{M}(\xi_{\text{corner}}) = \mathbf{I} _3$. For $\mathbf{Z}_{\text{half}}$, $\sum x_{i1}^2 = \sum x_{i2}^2 = 4(0.25) = 1$, so $\mathbf{X}^{\top}\mathbf{X} = \operatorname{diag}(4, 1, 1)$, $\det(\mathbf{X}^{\top}\mathbf{X}) = 4$, $\Phi_D = \ln 4 \approx 1.3863$, and $D_{\text{eff}} = (1 / 16)^{1/3} = 4^{-2/3} \approx 0.3969$. Shrinking factor spans by half costs $60.3\%$ of per-run D-efficiency.
# - **I-criterion via exact moment matrix:** On $[-1, 1]^2$, $\mathbb{E}[1] = 1$, $\mathbb{E}[x_l] = 0$, and $\mathbb{E}[x_l^2] = \frac{1^3 - (-1)^3}{3(2)} = \frac{1}{3}$, so $\mathbf{W} = \operatorname{diag}(1, 1/3, 1/3)$. Thus $-\Phi_I(\mathbf{Z} _{\text{corner}}) = 4\operatorname{tr}(\operatorname{diag}(1/4, 1/4, 1/4)\operatorname{diag}(1, 1/3, 1/3)) = 1 + 1/3 + 1/3 = 5/3 \approx 1.6667$, whereas $-\Phi_I(\mathbf{Z} _{\text{half}}) = 4(1/4 + 1/3 + 1/3) = 11/3 \approx 3.6667$.
# - **G-efficiency certificate:** For $\mathbf{Z}_{\text{corner}}$, $\operatorname{SPV}(x_1, x_2) = 1 + x_1^2 + x_2^2$, whose maximum on $[-1, 1]^2$ occurs at the four corners $(\pm 1, \pm 1)$ and equals $1 + 1 + 1 = 3 = p$. Hence $G_{\text{eff}} = 3 / 3 = 1.000$, proving by Equation (10.6) that the $2^2$ factorial is globally D-optimal and G-optimal on $[-1, 1]^2$. For $\mathbf{Z}_{\text{half}}$, $\operatorname{SPV}(x_1, x_2) = 1 + 4x_1^2 + 4x_2^2$ peaks at $9$, yielding $G_{\text{eff}} = 3/9 = 1/3$.
# - **Rank-1 swap check:** Moving run 1 of $\mathbf{Z}_{\text{corner}}$ from $\mathbf{u} = [1, -1, -1]^{\top}$ to center $\mathbf{v} = [1, 0, 0]^{\top}$ with $\mathbf{A}^{-1} = \frac{1}{4}\mathbf{I}_3$ gives $\mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{u} = 3/4$, $\mathbf{v}^{\top}\mathbf{A}^{-1}\mathbf{v} = 1/4$, and $\mathbf{u}^{\top}\mathbf{A}^{-1}\mathbf{v} = 1/4$. Equation (10.7) predicts a determinant ratio $(1 - 3/4)(1 + 1/4) + (1/4)^2 = 5/16 + 1/16 = 3/8$, so $\det_{\text{new}} = 64 \times 3/8 = 24$, matching direct evaluation seamlessly.

# %%
from engdoe import factorial as fa, linmod, optimal, rsm

# Verify the hand-calculated arithmetic example right away
t1_2d = linmod.polynomial_terms(2, 1)
Z_corner = fa.full_factorial(2).astype(float)
Z_half = 0.5 * Z_corner
Z_swap = Z_corner.copy()
Z_swap[0] = [0.0, 0.0]

assert np.isclose(optimal.d_criterion(Z_corner, t1_2d), np.log(64.0), atol=1e-12)
assert np.isclose(optimal.d_efficiency(Z_half, t1_2d, Z_corner), 4.0 ** (-2.0 / 3.0), atol=1e-12)
assert np.isclose(-optimal.i_criterion(Z_corner, t1_2d, [(-1, 1)] * 2), 5.0 / 3.0, atol=1e-12)
assert np.isclose(optimal.g_efficiency(Z_corner, t1_2d, [(-1, 1)] * 2), 1.0, atol=1e-12)
assert np.isclose(np.exp(optimal.d_criterion(Z_swap, t1_2d)), 24.0, atol=1e-11)

table(
    [
        ("2^2 corner design", np.exp(optimal.d_criterion(Z_corner, t1_2d)), -optimal.a_criterion(Z_corner, t1_2d), -optimal.i_criterion(Z_corner, t1_2d, [(-1, 1)] * 2), optimal.g_efficiency(Z_corner, t1_2d, [(-1, 1)] * 2)),
        ("Half-range (+-0.5)", np.exp(optimal.d_criterion(Z_half, t1_2d)), -optimal.a_criterion(Z_half, t1_2d), -optimal.i_criterion(Z_half, t1_2d, [(-1, 1)] * 2), optimal.g_efficiency(Z_half, t1_2d, [(-1, 1)] * 2)),
        ("1 corner moved to (0,0)", np.exp(optimal.d_criterion(Z_swap, t1_2d)), -optimal.a_criterion(Z_swap, t1_2d), -optimal.i_criterion(Z_swap, t1_2d, [(-1, 1)] * 2), optimal.g_efficiency(Z_swap, t1_2d, [(-1, 1)] * 2)),
    ],
    ["Design", "det(X'X)", "tr((X'X)^-1)", "Mean SPV", "G-efficiency"],
    fmt="%.4f",
)

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before invoking `optimal.coordinate_exchange`, we build its three numerical building blocks in pure NumPy:
# 1. Analytical assembly of the hyperrectangle moment matrix $\mathbf{W}$ in Equation (10.5).
# 2. The rank-1 row-replacement determinant ratio in Equation (10.7).
# 3. A multi-start Meyer-Nachtsheim coordinate-exchange loop with a ridge-regularized Phase 0 warm-up $\log\det(\mathbf{X}^{\top}\mathbf{X} + \varepsilon \mathbf{I}_p)$ so singular random initializations climb smoothly into full column rank.

# %%
def scratch_box_moments(terms: list[tuple[int, ...]], bounds: list[tuple[float, float]]) -> np.ndarray:
    """Exact uniform moment matrix W_ab = E[f_a(z) f_b(z)] over a hyperrectangle."""
    p = len(terms)
    W = np.ones((p, p), dtype=float)
    for a in range(p):
        for b in range(a, p):
            val = 1.0
            for (lo, hi), ea, eb in zip(bounds, terms[a], terms[b]):
                m = ea + eb
                val *= (hi ** (m + 1) - lo ** (m + 1)) / ((m + 1) * (hi - lo))
            W[a, b] = W[b, a] = val
    return W


def scratch_d_exchange(terms: list[tuple[int, ...]], n_runs: int, bounds: list[tuple[float, float]], levels: int = 11, n_starts: int = 8, seed: int = 0) -> tuple[np.ndarray, float]:
    """From-scratch D-optimal coordinate exchange using ridge warm-up and Eq. (10.7) rank-1 ratios."""
    rng = R(seed)
    k, p = len(bounds), len(terms)
    grids = [np.linspace(lo, hi, levels) for lo, hi in bounds]
    best_Z, best_ld = None, -np.inf
    for _ in range(n_starts):
        Z = np.column_stack([rng.choice(g, n_runs) for g in grids])
        # Phase 0: ridge-regularized climb until X has full column rank p
        for _ in range(15):
            X = linmod.polynomial_matrix(Z, terms)
            if np.linalg.matrix_rank(X) == p:
                break
            _, r_ld = np.linalg.slogdet(X.T @ X + 1e-6 * np.eye(p))
            for i in range(n_runs):
                for j in range(k):
                    cur = Z[i, j]
                    for cand in grids[j]:
                        Z[i, j] = cand
                        Xm = linmod.polynomial_matrix(Z, terms)
                        _, cand_r = np.linalg.slogdet(Xm.T @ Xm + 1e-6 * np.eye(p))
                        if cand_r > r_ld + 1e-12:
                            r_ld, cur = cand_r, cand
                        else:
                            Z[i, j] = cur
        # Phase 1: exact coordinate exchange via rank-1 Sherman-Morrison determinant ratio
        X = linmod.polynomial_matrix(Z, terms)
        sign, ld = np.linalg.slogdet(X.T @ X)
        if sign <= 0:
            continue
        A_inv = np.linalg.inv(X.T @ X)
        for _ in range(20):
            improved = False
            for i in range(n_runs):
                for j in range(k):
                    u = linmod.polynomial_matrix(Z[i : i + 1], terms)[0]
                    best_ratio, best_coord = 1.0, Z[i, j]
                    Au = A_inv @ u
                    uAu = float(u @ Au)
                    for cand in grids[j]:
                        if cand == Z[i, j]:
                            continue
                        z_try = Z[i].copy()
                        z_try[j] = cand
                        v = linmod.polynomial_matrix(z_try[None, :], terms)[0]
                        vAv = float(v @ (A_inv @ v))
                        uAv = float(v @ Au)
                        ratio = (1.0 - uAu) * (1.0 + vAv) + uAv * uAv
                        if ratio > best_ratio + 1e-12:
                            best_ratio, best_coord = ratio, cand
                    if best_coord != Z[i, j]:
                        Z[i, j] = best_coord
                        X = linmod.polynomial_matrix(Z, terms)
                        _, ld = np.linalg.slogdet(X.T @ X)
                        A_inv = np.linalg.inv(X.T @ X)
                        improved = True
            if not improved:
                break
        if ld > best_ld:
            best_Z, best_ld = Z.copy(), float(ld)
    return best_Z, best_ld


t2_2d = linmod.polynomial_terms(2, 2)
box_2d = [(-1.0, 1.0), (-1.0, 1.0)]
Z_scratch9, ld_scratch9 = scratch_d_exchange(t2_2d, n_runs=9, bounds=box_2d, levels=11, n_starts=8, seed=4)
lib_d9 = optimal.coordinate_exchange(t2_2d, n_runs=9, bounds=box_2d, criterion="D", levels=21, n_starts=8, rng=R(0))
X_3x3 = fa.full_factorial(2, [3, 3]).astype(float) - 1.0

W_scratch = scratch_box_moments(t2_2d, box_2d)
XtXi_9 = np.linalg.inv(optimal.information(X_3x3, t2_2d))
i_from_W = -9.0 * float(np.sum(XtXi_9 * W_scratch))

assert np.isclose(ld_scratch9, lib_d9["value"], atol=1e-10)
assert np.isclose(ld_scratch9, optimal.d_criterion(X_3x3, t2_2d), atol=1e-10)
assert np.isclose(i_from_W, optimal.i_criterion(X_3x3, t2_2d, box_2d), atol=1e-12)
assert np.isclose(optimal.g_efficiency(Z_scratch9, t2_2d, box_2d), 24.0 / 29.0, atol=1e-10)

print(f"Scratch 9-run log det(X'X): {ld_scratch9:.6f} | engdoe: {lib_d9['value']:.6f} | exact 3^2: {optimal.d_criterion(X_3x3, t2_2d):.6f}")
print(f"Exact W-trace I-criterion : {i_from_W:.6f} | engdoe: {optimal.i_criterion(X_3x3, t2_2d, box_2d):.6f}")
print(f"Exact 9-run 3^2 G-eff     : {optimal.g_efficiency(Z_scratch9, t2_2d, box_2d):.6f} (= 24/29; max SPV = 7.25 vs p = 6)")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Singular random starts stall exact log-determinant:** For saturated or near-saturated second-order models ( $N \approx p$ ), a random sample from a coarse discrete grid often duplicates rows or places points on a conic section, yielding $\operatorname{rank}(\mathbf{X}) < p$ and $\log\det(\mathbf{X}^{\top}\mathbf{X}) = -\infty$. Without the ridge warm-up $\log\det(\mathbf{X}^{\top}\mathbf{X} + 10^{-6}\mathbf{I}_p)$, single-coordinate moves that remain rank-deficient all tie at $-\infty$ and the optimizer never escapes.
# > - **Accumulated floating-point drift in rank-1 inverse updates:** While Equation (10.7) evaluates candidate moves rapidly using $\mathbf{A}^{-1}$, chaining hundreds of Sherman-Morrison inverse updates on nearly singular intermediate matrices can lose symmetry. Recomputing $\mathbf{A}^{-1}$ cleanly after accepting a move (or via QR/SVD as in `engdoe.optimal`) preserves machine precision.
# > - **Local optima and candidate grid coarseness:** Coordinate exchange is a greedy ascent method on a nonconvex objective over discrete levels. Always use `n_starts >= 8` independent random initializations and ensure `levels >= degree + 1` (e.g., `levels = 21` for quadratic surfaces so interior optimal coordinates near $\pm 0.1$ or boundary cuts at $0.2$ are representable).
# > - **Exact-N vs. continuous Kiefer-Wolfowitz optimality:** For $k = 2$ quadratic models on $[-1, 1]^2$, the continuous D-optimal measure $\xi^{\ast}$ is supported on the nine points of the $3^2$ lattice with unequal weights: $w_{\text{corner}} \approx 0.1458$, $w_{\text{edge}} \approx 0.0802$, and $w_{\text{center}} \approx 0.0962$, where $\max \operatorname{SPV} = 6 = p$ and $G_{\text{eff}}(\xi^{\ast}) = 1$. At an exact budget of $N = 9$ runs, integer granularity forces uniform weights $1/9 \approx 0.1111$ across the nine lattice points, leaving corners slightly underweighted ( $\operatorname{SPV}(\pm 1, \pm 1) = 29/4 = 7.25$, $G_{\text{eff}} = 24/29 \approx 0.8276$ ). Increasing the budget to $N = 14$ allows coordinate exchange to replicate all four corners ( $2/14 \approx 0.1429$ ) and the center ( $2/14 \approx 0.1429$ ), raising discrete $G_{\text{eff}}$ above $0.96$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# Let us examine what `optimal.coordinate_exchange` discovers across criteria and run budgets for our jacketed polymerization reactor ( $T \in [160, 200]\text{ }^\circ\text{C}$, $C \in [1.0, 3.0]\text{ mol L}^{-1}$ ), first on the full square $[-1, 1]^2$ and then under the thermal-runaway safety constraint $x_1 + x_2 \le 1.2$.
#
# ### Workflow A: D-Optimality versus I-Optimality on the Reactor Square
#
# At $N = 9$ runs for the $p = 6$ quadratic model, D-optimality recovers the classical $3^2$ factorial (four corners, four edge midpoints, one center run) with $\det(\mathbf{X}^{\top}\mathbf{X}) = 5184$. By contrast, I-optimality reallocates runs toward the interior to minimize domain-averaged prediction variance. Adding two extra runs ( $N = 11$ ) amplifies this divergence: D-optimality spends extra runs replicating extreme corners, whereas I-optimality reinforces the center and edge midpoints.

# %%
d9_D = optimal.coordinate_exchange(t2_2d, 9, box_2d, criterion="D", levels=21, n_starts=10, rng=R(10))
d9_I = optimal.coordinate_exchange(t2_2d, 9, box_2d, criterion="I", levels=21, n_starts=30, rng=R(11))
d11_D = optimal.coordinate_exchange(t2_2d, 11, box_2d, criterion="D", levels=21, n_starts=10, rng=R(12))
d11_I = optimal.coordinate_exchange(t2_2d, 11, box_2d, criterion="I", levels=21, n_starts=30, rng=R(13))

probe_pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
summary_rows = []
for label, des in [("D-optimal (N=9)", d9_D), ("I-optimal (N=9)", d9_I), ("D-optimal (N=11)", d11_D), ("I-optimal (N=11)", d11_I)]:
    Z = des["X"]
    spv_probe = rsm.prediction_variance(Z, t2_2d, probe_pts)
    summary_rows.append(
        (
            label,
            optimal.d_efficiency(Z, t2_2d, X_3x3),
            -optimal.i_criterion(Z, t2_2d, box_2d),
            -optimal.g_criterion(Z, t2_2d, box_2d),
            optimal.g_efficiency(Z, t2_2d, box_2d),
            spv_probe[0],
            spv_probe[2],
        )
    )

table(
    summary_rows,
    ["Design", "D-eff vs 3^2", "Mean SPV", "Max SPV", "G-eff", "SPV(center)", "SPV(corner)"],
    fmt="%.4f",
)

# Map coded coordinates to physical reactor units: T = 180 + 20*x1 [deg C], C = 2.0 + 1.0*x2 [mol/L]
g1 = np.linspace(-1.0, 1.0, 81)
GX1, GX2 = np.meshgrid(g1, g1)
grid_pts = np.column_stack([GX1.ravel(), GX2.ravel()])
spv_grid_I9 = rsm.prediction_variance(d9_I["X"], t2_2d, grid_pts).reshape(GX1.shape)

T_grid = 180.0 + 20.0 * GX1
C_grid = 2.0 + 1.0 * GX2

radii = np.linspace(0.0, 1.0, 35)
# Radial sweep along box-scaled rays (Chebyshev/Euclidean rays inside [-1, 1]^2 up to R = 1)
vd_D9 = rsm.variance_dispersion(d9_D["X"], t2_2d, radii, n_dir=1500, rng=R(20))
vd_I9 = rsm.variance_dispersion(d9_I["X"], t2_2d, radii, n_dir=1500, rng=R(20))
vd_D11 = rsm.variance_dispersion(d11_D["X"], t2_2d, radii, n_dir=1500, rng=R(20))
vd_I11 = rsm.variance_dispersion(d11_I["X"], t2_2d, radii, n_dir=1500, rng=R(20))

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

# Panel (a): I-optimal 9-run SPV map in physical units with run multiplicities
cf = axes[0].contourf(T_grid, C_grid, spv_grid_I9, levels=np.linspace(2.5, 10.5, 17), cmap=JOSEY_CMAP)
cbar = fig.colorbar(cf, ax=axes[0], pad=0.02)
cbar.set_label(r"Scaled prediction variance $\mathrm{SPV}$ (-)")

# Count replicated points for the symmetric 9-run I-optimal design (2x exact center run at (0, 0))
uniq_I, cnt_I = np.unique(np.round(d9_I["X"], 3), axis=0, return_counts=True)
assert int(cnt_I[(uniq_I[:, 0] == 0.0) & (uniq_I[:, 1] == 0.0)][0]) == 2
T_I = 180.0 + 20.0 * uniq_I[:, 0]
C_I = 2.0 + 1.0 * uniq_I[:, 1]
axes[0].scatter(T_I, C_I, s=48 * cnt_I, facecolor="white", edgecolor=COLORS["ink"], lw=1.4, zorder=5, clip_on=False, label=r"$I$-opt runs (size $\propto$ reps)")
for tx, cy, ct in zip(T_I, C_I, cnt_I):
    if ct > 1:
        axes[0].annotate(f"{ct}x", xy=(tx, cy), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold", color=COLORS["ink"])
axes[0].set_xlim(160.0, 200.0)
axes[0].set_ylim(1.0, 3.0)
axes[0].set_xlabel(r"Jacket temperature $T$ ($^\circ$C)")
axes[0].set_ylabel(r"Monomer concentration $C$ (mol L$^{-1}$)")
axes[0].legend(loc="upper left", bbox_to_anchor=(0.03, 0.95), **leg_kw)
panel_label(axes[0], "(a)", "I-optimal SPV field (N = 9)")

# Panel (b): Mean radial SPV dispersion comparing D-opt vs I-opt
axes[1].plot(radii, vd_D9["mean"], color=COLORS["cobalt"], lw=1.8, label=r"$D$-optimal ($N = 9$)")
axes[1].plot(radii, vd_I9["mean"], color=COLORS["crimson"], lw=1.8, label=r"$I$-optimal ($N = 9$)")
axes[1].plot(radii, vd_D11["mean"], color=COLORS["cerulean"], lw=1.6, ls="--", label=r"$D$-optimal ($N = 11$)")
axes[1].plot(radii, vd_I11["mean"], color=COLORS["coral"], lw=1.6, ls="--", label=r"$I$-optimal ($N = 11$)")
axes[1].axhline(len(t2_2d), color=COLORS["muted"], lw=1.0, ls=":", label=r"Kiefer-Wolfowitz $p = 6$")
axes[1].set_xlabel(r"Coded radial distance $r$ from center (-)")
axes[1].set_ylabel(r"Spherical-mean $\mathrm{SPV}$ (-)")
axes[1].set_ylim(2.4, 8.6)
axes[1].legend(loc="upper left", ncol=1, **leg_kw)
panel_label(axes[1], "(b)", "Interior vs boundary precision")

show_figure(fig, "ch10_d_vs_i_spv")

# %% [markdown]
# The summary table and Figure 1 reveal both the trade-off between parameter-oriented and prediction-oriented designs and an instructive lesson in per-run $\operatorname{SPV}$ scaling:
# - **Comparing 9-run versus 11-run I-optimality:** At $N = 9$, the D-optimal $3^2$ design attains $\operatorname{SPV}(0, 0) = 5.0000$ at the center and $\operatorname{SPV}(\pm 1, \pm 1) = 7.2500$ at the corners ( $G_{\text{eff}} = 6 / 7.25 = 0.8276$ ). By contrast, the $N = 9$ I-optimal design places two exact center replicates at $(0, 0)$ ( $180\text{ }^\circ\text{C}, 2.0\text{ mol L}^{-1}$ ) and pulls two opposite boundary points slightly inward to $(1.0, \pm 0.8)$, lowering center scaled prediction variance from $5.0000$ down to $3.6096$ and reducing domain-mean $\operatorname{SPV}$ from $4.0500$ to $3.8400$, at the expense of higher corner $\operatorname{SPV}$ ( $10.1382$ at $(+1, \pm 1)$ ). Expanding to $N = 11$ allows I-optimality to cover all four corners and four edge midpoints while placing *three* runs at $(0, 0)$, dropping $\operatorname{SPV}(0, 0)$ further to $2.8947$ and domain-mean $\operatorname{SPV}$ to $3.5863$.
# - **Why the 11-run D-optimal curve sits above the 9-run D-optimal curve in Figure 1(b):** A self-study reader glancing at `SPV(center) = 6.0143` for `D-optimal (N=11)` versus `5.0000` for `D-optimal (N=9)` might worry that running two extra reactor charges somehow made center predictions noisier. Recall Equation (10.3): $\operatorname{Var}[\hat{y}(0, 0)] / \sigma^2 = \operatorname{SPV}(0, 0) / N$. At $N = 9$, actual normalized center prediction variance is $5.0000 / 9 = 0.5556$. When D-optimality adds two extra runs at $N = 11$, it spends both runs replicating outer corners to sharpen linear and interaction slopes; those two corner replicates still reduce actual center variance modestly to $6.0143 / 11 = 0.5468$. However, multiplying $0.5468$ by the larger run count $N = 11$ yields $\operatorname{SPV}(0, 0) = 6.0143 > 5.0000$, signaling that the *per-run* efficiency of corner-heavy D-optimal allocation for predicting the center declined, whereas I-optimality lowered actual center variance sharply from $3.6096 / 9 = 0.4011$ down to $2.8947 / 11 = 0.2632$.
#
# ### Workflow B: Constrained Coordinate Exchange on the Corner-Cut Reactor Domain
#
# Now enforce the exothermic runaway interlock $x_1 + x_2 \le 1.2$, which forbids $(x_1, x_2) = (+1, +1)$. No classical catalog offers a 9-run quadratic design on this pentagon. We implement constrained coordinate exchange over a fine $21 \times 21$ grid by rejecting any coordinate trial outside $x_1 + x_2 \le 1.2$, and compare its D-efficiency and feasible-domain G-efficiency across run budgets $N \in \{6, 7, \dots, 14\}$.

# %%
def constrained_d_exchange(terms: list[tuple[int, ...]], n_runs: int, cut_sum: float = 1.2, levels: int = 21, n_starts: int = 12, seed: int = 100) -> np.ndarray:
    """D-optimal coordinate exchange on [-1, 1]^2 subject to x1 + x2 <= cut_sum."""
    rng = R(seed)
    grid_1d = np.linspace(-1.0, 1.0, levels)
    feas_pool = np.array([(x1, x2) for x1 in grid_1d for x2 in grid_1d if x1 + x2 <= cut_sum + 1e-12])
    p = len(terms)
    best_Z, best_val = None, -np.inf

    for _ in range(n_starts):
        Z = feas_pool[rng.choice(len(feas_pool), size=n_runs, replace=True)].copy()
        # Ridge warm-up over feasible coordinate moves
        for _ in range(15):
            X = linmod.polynomial_matrix(Z, terms)
            if np.linalg.matrix_rank(X) == p:
                break
            _, rval = np.linalg.slogdet(X.T @ X + 1e-6 * np.eye(p))
            for i in range(n_runs):
                for j in range(2):
                    other = Z[i, 1 - j]
                    cur = Z[i, j]
                    for v in grid_1d:
                        if v + other > cut_sum + 1e-12:
                            continue
                        Z[i, j] = v
                        _, nr = np.linalg.slogdet(linmod.polynomial_matrix(Z, terms).T @ linmod.polynomial_matrix(Z, terms) + 1e-6 * np.eye(p))
                        if nr > rval + 1e-12:
                            rval, cur = nr, v
                        else:
                            Z[i, j] = cur
        val = optimal.d_criterion(Z, terms)
        for _ in range(20):
            if not np.isfinite(val):
                break
            improved = False
            for i in range(n_runs):
                for j in range(2):
                    other = Z[i, 1 - j]
                    cur = Z[i, j]
                    for v in grid_1d:
                        if v == cur or v + other > cut_sum + 1e-12:
                            continue
                        Z[i, j] = v
                        nv = optimal.d_criterion(Z, terms)
                        if nv > val + 1e-12:
                            val, cur, improved = nv, v, True
                        else:
                            Z[i, j] = cur
            if not improved:
                break
        if val > best_val:
            best_Z, best_val = Z.copy(), val
    return best_Z


Z_cut9 = constrained_d_exchange(t2_2d, n_runs=9, cut_sum=1.2, levels=21, n_starts=12, seed=42)
assert np.all(Z_cut9.sum(axis=1) <= 1.2 + 1e-12)
d_eff_cut9 = optimal.d_efficiency(Z_cut9, t2_2d, X_3x3)
assert 0.80 < d_eff_cut9 < 0.96

# Evaluate feasible G-efficiency across run budgets N = 6..14
feas_eval_pts = grid_pts[grid_pts.sum(axis=1) <= 1.2 + 1e-12]
budgets = list(range(6, 15))
deff_sq, deff_cut, geff_cut = [], [], []
for idx_n, n_b in enumerate(budgets):
    d_sq = optimal.coordinate_exchange(t2_2d, n_b, box_2d, "D", levels=21, n_starts=8, rng=R(300 + idx_n))["X"]
    d_ct = constrained_d_exchange(t2_2d, n_b, cut_sum=1.2, levels=21, n_starts=10, seed=400 + idx_n)
    deff_sq.append(optimal.d_efficiency(d_sq, t2_2d, X_3x3))
    deff_cut.append(optimal.d_efficiency(d_ct, t2_2d, X_3x3))
    max_spv_ct = float(np.max(rsm.prediction_variance(d_ct, t2_2d, feas_eval_pts)))
    geff_cut.append(len(t2_2d) / max_spv_ct)

print("Constrained 9-run D-optimal coded coordinates (sorted):")
print(np.round(Z_cut9[np.lexsort((Z_cut9[:, 1], Z_cut9[:, 0]))], 3))
print(f"D-efficiency vs unconstrained 3^2: {d_eff_cut9:.4f} | Feasible-pentagon G-efficiency: {geff_cut[budgets.index(9)]:.4f}")

# Build Figure 2: Constrained reactor window + budget sweep
spv_cut_grid = rsm.prediction_variance(Z_cut9, t2_2d, grid_pts).reshape(GX1.shape)
spv_cut_masked = np.ma.masked_where((GX1 + GX2) > 1.201, spv_cut_grid)

fig, axes = figure(1, 2)

cf2 = axes[0].contourf(T_grid, C_grid, spv_cut_masked, levels=np.linspace(2.5, 7.5, 11), cmap=JOSEY_CMAP)
cbar2 = fig.colorbar(cf2, ax=axes[0], pad=0.02, ticks=[2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
cbar2.set_label(r"Feasible $\mathrm{SPV}$ (-)")

# Shade infeasible thermal-runaway triangle T in [184, 200], C > 2 + (1.2 - (T-180)/20)
t_cut = np.array([184.0, 200.0, 200.0])
c_cut = np.array([3.0, 2.2, 3.0])
axes[0].fill(t_cut, c_cut, color=COLORS["peach"], alpha=0.85, zorder=2, label="Runaway zone")
axes[0].plot([184.0, 200.0], [3.0, 2.2], ls="--", lw=1.6, color=COLORS["carmine"], zorder=3, label=r"Safety limit ($x_1 + x_2 = 1.2$)")

T_c9 = 180.0 + 20.0 * Z_cut9[:, 0]
C_c9 = 2.0 + 1.0 * Z_cut9[:, 1]
axes[0].scatter(T_c9, C_c9, s=46, facecolor="white", edgecolor=COLORS["ink"], lw=1.4, zorder=5, clip_on=False, label=r"$D$-opt runs")
axes[0].set_xlim(160.0, 200.0)
axes[0].set_ylim(1.0, 3.0)
axes[0].set_xlabel(r"Jacket temperature $T$ ($^\circ$C)")
axes[0].set_ylabel(r"Monomer concentration $C$ (mol L$^{-1}$)")
axes[0].legend(loc="lower left", bbox_to_anchor=(0.03, 0.04), **leg_kw)
panel_label(axes[0], "(a)", "Corner-cut reactor D-optimal design")

axes[1].plot(budgets, deff_sq, "o-", color=COLORS["cobalt"], label=r"Unconstrained $D_{\mathrm{eff}}$ (vs $3^2$)")
axes[1].plot(budgets, deff_cut, "s-", color=COLORS["crimson"], label=r"Corner-cut $D_{\mathrm{eff}}$ (vs $3^2$)")
axes[1].plot(budgets, geff_cut, "^--", color=COLORS["plum"], label=r"Corner-cut feasible $G_{\mathrm{eff}}$")
axes[1].set_xlabel(r"Experimental budget $N$ (runs)")
axes[1].set_ylabel("Design efficiency (-)")
axes[1].set_xticks(budgets)
axes[1].set_ylim(0.56, 1.06)
axes[1].legend(loc="lower right", **leg_kw)
panel_label(axes[1], "(b)", "Efficiency vs run budget N")

show_figure(fig, "ch10_constrained_reactor_design")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)** maps the exact scaled prediction variance $\operatorname{SPV}(T, C)$ of the 9-run I-optimal quadratic design across jacket temperature ( $^\circ\text{C}$ ) and monomer concentration ( $\text{mol L}^{-1}$ ). White markers indicate executed reactor charges, scaled by replication count (`2x` at the exact coded origin $(0, 0)$, corresponding to $180\text{ }^\circ\text{C}$ and $2.0\text{ mol L}^{-1}$ ). Cool violet-blue tones across the central operating zone confirm $\operatorname{SPV}(0, 0) = 3.61$ at the center (dipping to $\approx 2.8$ across the upper and lower interior lobes) and $\operatorname{SPV} < 4.0$ throughout the process interior, whereas the two unreplicated high-temperature corners $(200\text{ }^\circ\text{C}, 1.0\text{ or }3.0\text{ mol L}^{-1})$ climb to $10.14$.
# - **Figure 1(b)** plots spherical-mean $\operatorname{SPV}$ from `rsm.variance_dispersion` against dimensionless radius $r = \sqrt{x_1^2 + x_2^2} \in [0, 1]$ for $N = 9$ (solid) and $N = 11$ (dashed). The dotted horizontal line at $p = 6$ marks the Kiefer-Wolfowitz minimax ceiling. Both I-optimal curves sit well below the D-optimal curves across the central operating core ( $r < 0.75$, starting at $3.61$ for $N = 9$ and $2.89$ for $N = 11$ ) and cross upward only near the outer perimeter ( $r \to 1$ ). As derived below Equation (10.3), the dashed $N = 11$ D-optimal curve starts at $6.01$ above the solid $N = 9$ curve ( $5.00$ ) because $\operatorname{SPV}$ multiplies actual normalized variance ( $0.547$ vs. $0.556$ ) by the total run count $N$.
# - **Figure 2(a)** displays the feasible reactor pentagon under $x_1 + x_2 \le 1.2$. The carmine dashed line separates normal operation from the shaded peach thermal-runaway triangle. Rather than retreating to an inscribed sub-square, constrained coordinate exchange splits the lost $(200\text{ }^\circ\text{C}, 3.0\text{ mol L}^{-1})$ corner into two boundary vertices at $(184\text{ }^\circ\text{C}, 3.0\text{ mol L}^{-1})$ and $(200\text{ }^\circ\text{C}, 2.2\text{ mol L}^{-1})$, shifting the adjacent edge midpoints slightly to restore torque balance.
# - **Figure 2(b)** tracks per-run D-efficiency (normalized to the unconstrained $3^2$ design) and feasible-domain G-efficiency from saturated $N = 6$ up to $N = 14$. Cutting off the upper-right corner costs roughly $11\%$ in per-run D-efficiency relative to the unattainable full square, while feasible-pentagon G-efficiency fluctuates non-monotonically with integer run divisibility—reaching $0.817$ at $N = 9$, dipping to $0.753$ at $N = 13$ when integer replication leaves one pentagon vertex relatively lighter, and climbing to $0.901$ at $N = 14$ as replicated vertices balance worst-case boundary variance across the safe operating window.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# 1. **Zero error degrees of freedom in saturated optimal designs:** When $N = p$, coordinate exchange willingly generates a 6-run saturated design for a 6-parameter quadratic surface with high per-run D-efficiency. However, $N - p = 0$ leaves zero degrees of freedom to estimate $\sigma^2$, zero pure-error replicates, and zero protection against cubic lack of fit (every run has leverage $h_{ii} = 1$ ). Always budget at least $3$ to $5$ additional runs beyond $p$, including $2$ to $3$ replicated points for pure-error verification.
# 2. **Model-dependence fragility:** Every optimal design is optimal *only for the basis $\mathbf{f}(\mathbf{z})$ supplied to the optimizer*. A D-optimal design built for a first-order model places all runs exclusively at extreme vertices ( $\pm 1$ ), leaving pure quadratic terms $x_l^2$ completely aliased with the intercept ( $x_l^2 \equiv 1$ ). If curvature might exist, include quadratic terms in $\mathbf{f}(\mathbf{z})$ or add center points explicitly.
# 3. **Extrapolation into unvisited cut corners:** In Figure 2(a), $\operatorname{SPV}$ stays below $7.0$ inside the feasible pentagon $x_1 + x_2 \le 1.2$, but explodes past $18$ if evaluated at the forbidden corner $(+1, +1)$. Never use a constrained response surface to extrapolate predictions across a safety boundary where no runs were placed.
#
# ### Key Takeaways
#
# - Normalized information $\mathbf{M}(\xi) = N^{-1}\mathbf{X}^{\top}\mathbf{X}$ decouples run count from geometric design quality.
# - Use **D-optimality** when screening or discriminating parameter values (minimizing joint confidence-ellipsoid volume), and **I-optimality** when mapping or optimizing a smooth response surface (minimizing domain-integrated prediction variance via the exact moment matrix $\mathbf{W}$ ).
# - The **Kiefer-Wolfowitz General Equivalence Theorem** establishes $\max_{\mathbf{z}\in\mathcal{X}} \operatorname{SPV}(\mathbf{z}) \ge p$, turning $G_{\text{eff}} = p / \max \operatorname{SPV} \in (0, 1]$ into an absolute, reference-free benchmark.
# - **Coordinate exchange** with ridge warm-up and rank-1 updates constructs tailored designs for irregular boundaries, nonstandard run counts, and mixed continuous-categorical factor spaces without storing huge candidate tables.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does I-optimality place more center runs than D-optimality for a quadratic surface?</strong></summary>
#
# In a second-order polynomial, the pure quadratic columns $x_l^2$ vanish at the origin and equal $+1$ on faces and corners, so predicting $\hat{y}(\mathbf{0}) = \hat{\beta}_0$ relies heavily on interior support. D-optimality weights all six parameters equally through $\det(\mathbf{X}^{\top}\mathbf{X})$, favoring boundary points with large lever arms for linear and interaction slopes. I-optimality weights $(\mathbf{X}^{\top}\mathbf{X})^{-1}$ by the domain moment matrix $\mathbf{W}$, where the intercept entry $W_{00} = 1$ exceeds $W_{ll} = 1/3$ and $W_{ll,ll} = 1/5$, pulling replicates toward the center where most of the domain volume resides.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Suppose an exact 10-run design on a constrained polygon achieves G-efficiency equal to 0.94. Can any other 10-run design improve maximum SPV by 25 percent?</strong></summary>
#
# No. By Equation (10.6), *no* design—not even an infinite-run continuous probability measure—can achieve $\max_{\mathbf{z}\in\mathcal{X}} \operatorname{SPV}(\mathbf{z}) < p$, meaning $G_{\text{eff}}$ can never exceed $1.00$. Starting from $G_{\text{eff}} = 0.94$ (where $\max \operatorname{SPV} = p / 0.94 \approx 1.064 p$ ), the maximum theoretically conceivable reduction in worst-case scaled prediction variance is at most $6\%$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Is A-optimality invariant when reactor temperature is re-expressed in Kelvin instead of coded [-1, +1] units?</strong></summary>
#
# No. Changing units multiplies $\mathbf{X}$ on the right by a nonsingular scaling matrix $\mathbf{C}$, transforming $(\mathbf{X}^{\top}\mathbf{X})^{-1} \mapsto \mathbf{C}^{-1}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{C}^{-\top}$. Because $\det(\mathbf{C}\mathbf{A}\mathbf{C}^{\top}) = (\det\mathbf{C})^2 \det\mathbf{A}$, the constant $2\log\lvert\det\mathbf{C}\rvert$ cancels out when comparing two designs under D-optimality, and $\mathbf{f}(\mathbf{z})^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{f}(\mathbf{z})$ cancels $\mathbf{C}$ identically under I- and G-optimality. By contrast, $\operatorname{tr}(\mathbf{C}^{-1}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{C}^{-\top})$ changes the relative weights of intercept, linear, and quadratic variances, so A-optimality must always be evaluated in standardized coded coordinates.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** For the two-factor quadratic model ( $p = 6$ ) on $[-1, 1]^2$, construct the 7-run D-optimal design via `optimal.coordinate_exchange(..., n_runs=7, rng=R(0))` and compare it against a 7-run heuristic formed by appending one center point $(0, 0)$ to the 6-run saturated D-optimal design (`n_runs=6, rng=R(1)`). Verify that (a) the direct 7-run exchange design achieves $\Phi_D \ge \Phi_D(\text{6-run + center})$, (b) its relative D-efficiency against the heuristic is $\ge 1.000$, and (c) both designs leave only $N - p = 1$ residual degree of freedom.
# 2. **[Diagnose]** A pilot reactor screen tests $k_c = 3$ continuous factors ( $x_1, x_2, x_3 \in [-1, 1]$ ) alongside one 3-level categorical catalyst vendor ( $z \in \{0, 1, 2\}$ ) in $N = 12$ runs under an additive first-order model. Explain why coding vendor as a single numeric column $\{-1, 0, +1\}$ misspecifies nonlinear vendor shifts; instead build the $p = 6$ model matrix $[1, x_1, x_2, x_3, \mathbb{I}(z=1), \mathbb{I}(z=2)]$, run coordinate exchange, and verify that the D-optimal design allocates exactly $4$ runs per vendor level and places all continuous factors at $\pm 1$ corners, achieving the exact upper bound $\det(\mathbf{X}^{\top}\mathbf{X}) = 12^3 \times 4^3 = 110592$ ( $\Phi_D = \ln 110592 \approx 11.6136$ ).
# 3. **[Extend]** Write a pure-NumPy function `weighted_spv_max(Z, weights, terms, grid_n=51)` that evaluates $\max_{\mathbf{z}\in [-1,1]^2} \mathbf{f}(\mathbf{z})^{\top}\mathbf{M}(\xi)^{-1}\mathbf{f}(\mathbf{z})$ over a $51 \times 51$ Cartesian grid for any weighted design measure $\xi = \{(\mathbf{z} _i, w_i)\}$. Verify the Kiefer-Wolfowitz Equivalence Theorem on the $3^2$ support by comparing equal weights $w_i = 1/9$ ( $\max \operatorname{SPV} = 7.2500$, $G_{\text{eff}} = 24/29$ ) against the exact continuous D-optimal weights ( $w_{\text{corner}} = 0.1458$, $w_{\text{edge}} = 0.0802$, $w_{\text{center}} = 0.0962$, where $\max \operatorname{SPV} = 6.000$ to within $10^{-3}$ ), and track discrete $G_{\text{eff}}$ across exact D-optimal designs for $N \in \{6, 7, \dots, 14\}$.
#
# Full worked solutions with verification plots are available in [Worked Solutions](../solutions/10_solutions.ipynb).
#
# ### References
#
# - Atkinson, A. C., Donev, A. N., & Tobias, R. D. (2007). *Optimum Experimental Designs, with SAS*. Oxford University Press.
# - Goos, P., & Jones, B. (2011). *Optimal Design of Experiments: A Case Study Approach*. Wiley.
# - Kiefer, J., & Wolfowitz, J. (1960). The equivalence of two extremum problems. *Canadian Journal of Mathematics*, 12, 363-366.
# - Meyer, R. K., & Nachtsheim, C. J. (1995). The coordinate-exchange algorithm for constructing exact optimal experimental designs. *Technometrics*, 37(1), 60-69.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed.). Wiley, Chapter 8.
