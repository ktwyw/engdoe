# %% [markdown]
# # 16 · Robust Parameter Design
#
# An industrial process that meets target specifications inside a climate-controlled pilot bay often fails in full-scale production because operating environments refuse to stay constant: ambient shop-floor humidity swings across seasons, incoming raw-material lots drift in hardness or viscosity, and downstream customers operate equipment across wide duty cycles. Tightening tolerances on incoming steel stock or air-conditioning an entire foundry attacks variability at its source, which is frequently cost-prohibitive.
#
# Genichi Taguchi's enduring engineering insight was to flip that mindset: instead of holding environmental disturbances constant during R&D and hoping they stay small later, **vary hard-to-control noise factors deliberately inside the laboratory experiment** while searching for *control-factor* settings at which the underlying physics becomes locally insensitive to that noise. While Taguchi's physical goal transformed quality engineering, his statistical tools — crossed inner-by-outer orthogonal arrays and composite decibel signal-to-noise ( $\mathrm{SN}$ ) ratios — often spend twice as many runs as necessary and can mislead engineers by mixing mean shifts with dispersion changes. This chapter builds both Taguchi's classical method and the modern *combined-array response-model* framework (Welch et al. 1990; Vining & Myers 1990; Shoemaker, Tsui, & Wu 1991) from first principles so a self-study reader can see *why* robustness requires an active interaction or curvature and how to optimize mean and variance simultaneously.
#
# **Prerequisites:** [Chapter 01](./01_two_level_factorials.ipynb) (two-level factorials), [Chapter 04](./04_regular_fractions_and_aliasing.ipynb) (regular fractional factorials and resolution), and [Chapter 07](./07_central_composite_designs_and_the_second_order_model.ipynb) (response-surface models).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Contrast** Taguchi's crossed inner-by-outer orthogonal arrays (`L8`, `L9`, `L18`, `L27`) and nominal/smaller/larger-the-better signal-to-noise ( $\mathrm{SN}$ ) ratios against combined-array response models containing explicit control-by-noise ( $\mathbf{x} \times \mathbf{z}$ ) interaction terms.
# 2. **Prove** mathematically why Taguchi's nominal-the-best ratio $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y}^2 / s^2)$ confounds location ( $\mu_y$ ) and dispersion ( $\sigma_y$ ) whenever the process standard deviation is not strictly proportional to the mean, and derive exact *transmitted variance* in three elementary expectation steps.
# 3. **Implement** combinatorial strength-2 orthogonal-array balance checks, combined-array least-squares estimation, and constrained dual-response optimization from scratch in NumPy, verifying every quantity against `engdoe.robustdesign`.
# 4. **Optimize** a precision CNC machining operation (`robust_taguchi.csv`, $\mu\text{m}$ dimensional offset) to hit a specified target mean while minimizing field-transmitted variance, and demonstrate how a 16-run $2^{5-1}_{\mathrm{V}}$ combined array recovers the same interaction physics as a 32-run crossed array.
#
# ### Engineering Context: Control Factors vs. Noise Factors on the Shop Floor
#
# Beginners often ask a practical question: *"If a noise factor cannot be controlled in production, how can we set its levels in a designed experiment?"* That distinction — uncontrollable in routine manufacturing versus controllable in a short test — defines robust parameter design:
#
# - Control factors ( $\mathbf{x}$ ): Process dial settings that engineers lock into the standard operating procedure at negligible recurring unit cost. In precision CNC turning of hydraulic valve spools (`robust_taguchi.csv`), an in-line laser gauge measures bore offset $y$ in micrometres ( $\mu\text{m}$ ), targeting $T = 50.0\text{ }\mu\text{m}$ with minimal spool-to-spool scatter. Three control factors can be dialled in freely on the lathe controller: spindle cutting speed ( $x_1 \in [-1, +1]$ ), tool feed pressure ( $x_2 \in [-1, +1]$ ), and flood-coolant flow rate ( $x_3 \in [-1, +1]$ ).
# - Noise factors ( $\mathbf{z}$ ): Environmental, material, or customer-duty variables that drift randomly across production lots and seasons because controlling them every day is impossible or too expensive. Here, shop-floor relative humidity ( $z_1$, standardized in field service to mean $0$ and variance $\sigma_{z_1}^2 = 1$ ) and incoming bar-stock alloy lot hardness ( $z_2$, mean $0$ and variance $\sigma_{z_2}^2 = 1$ ) vary uncontrolled once the lathe enters production. During a two-day development study, however, we *can* place the test lathe inside low/high humidity chambers ( $z_1 = \pm 1$ ) and pull certified soft and hard alloy heats ( $z_2 = \pm 1$ ) from warehouse inventory.
#
# Our engineering mission is **two-step target-and-variance tuning**: first discover which control knobs damp sensitivity to humidity and alloy-lot swings, and then use any remaining pure-location ("adjustment") knob to steer the mean bore offset onto $T = 50.0\text{ }\mu\text{m}$.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Taguchi's Crossed Orthogonal Arrays and Signal-to-Noise Ratios
#
# Let $\mathbf{x} = (x_1, \dots, x_{k_x})^{\top}$ denote $k_x$ coded control factors and $\mathbf{z} = (z_1, \dots, z_{k_z})^{\top}$ denote $k_z$ coded noise factors. Taguchi's classical **crossed array** places the control factors in an $n_c$ run *inner orthogonal array* $\mathbf{D}_x$ and crosses *every* inner row with all $n_z$ rows of an *outer noise array* $\mathbf{D}_z$, consuming $N = n_c \times n_z$ total experimental runs. Before looking at equations, it helps to know what Taguchi's catalog labels (`L8`, `L9`, `L18`, `L27`) mean in classical factorial language and where their hidden aliasing traps lie:
#
# | Taguchi Array | Shape ( $n \times k_{\max}$ ) | Classical Equivalent | Residual & Interaction Aliasing Warning |
# | :--- | :--- | :--- | :--- |
# | `L8` ( $2^7$ ) | $8$ runs, up to $7$ two-level cols | Saturated $2_{\mathrm{III}}^{7-4}$ (or full $2^3$ if only $3$ cols used) | Saturated at $7$ factors (`df_resid = 0`); every 2FI aliases directly with a main-effect column unless columns are left empty using linear graphs |
# | `L9` ( $3^4$ ) | $9$ runs, up to $4$ three-level cols | Saturated $3_{\mathrm{III}}^{4-2}$ Graeco-Latin square | Each 3-level factor uses $2$ df (linear + quadratic), so $1 + 4(2) = 9$ df leaves **`df_resid = 0`**; all $4 \times \binom{4}{2}/...$ two-factor interactions alias heavily onto main-effect columns |
# | `L18` ( $2^1 \times 3^7$ ) | $18$ runs, $1$ two-level + $7$ three-level | Non-regular mixed-level strength-2 OA | $1 + 1 + 7(2) = 16$ main-effect parameters (`df_resid = 2`); partial non-complete aliasing spreads 2FIs across multiple columns rather than clean $+1$ pairs |
# | `L27` ( $3^{13}$ ) | $27$ runs, up to $13$ three-level cols | Saturated $3_{\mathrm{III}}^{13-10}$ projective-geometry OA | Saturated at $13$ factors ( $1 + 13 \times 2 = 27$ ); used cleanly for $3$ or $4$ three-level factors when specific interaction columns are reserved |
#
# Across the $n_z$ outer-array observations $y_{i1}, \dots, y_{i, n_z}$ collected at inner row $i$ (with row sample mean $\bar{y} _i = \frac{1}{n_z}\sum_{u=1}^{n_z} y_{iu}$ and sample variance $s_i^2 = \frac{1}{n_z - 1}\sum_{u=1}^{n_z}(y_{iu} - \bar{y} _i)^2$ ), Taguchi compresses performance into a single decibel **signal-to-noise ratio** designed so that larger $\mathrm{SN}$ is always preferred:
#
# $$
# \mathrm{SN}_{\text{small}} = -10\log_{10}\left(\frac{1}{n_z}\sum_{u=1}^{n_z} y_{iu}^2\right), \qquad \mathrm{SN}_{\text{large}} = -10\log_{10}\left(\frac{1}{n_z}\sum_{u=1}^{n_z} \frac{1}{y_{iu}^2}\right) \quad (y_{iu} > 0), \tag{16.1}
# $$
#
# $$
# \mathrm{SN}_{\text{nom}} = 10\log_{10}\left(\frac{\bar{y}_i^2}{s_i^2}\right), \qquad \mathrm{SN}_{\text{nom,corr}} = 10\log_{10}\left(\frac{\max(\bar{y}_i^2 - s_i^2 / n_z,   10^{-30})}{s_i^2}\right), \tag{16.2}
# $$
#
# where $\mathrm{SN}_{\text{nom,corr}}$ subtracts the finite-sample bias $s_i^2 / n_z$ from $\bar{y}_i^2$ because $\mathbb{E}[\bar{y} _i^2] = \mu_i^2 + \sigma_i^2 / n_z$.
#
# ### Why $\mathrm{SN}_{\text{nom}}$ Confounds Location and Dispersion
#
# Why do statisticians and process engineers caution against blindly maximizing $\mathrm{SN}_{\text{nom}}$? Expand $\log_{10}(\bar{y} _i^2 / s_i^2) = 2\log_{10}\lvert\bar{y} _i\rvert - 2\log_{10} s_i$, or equivalently apply a first-order Taylor expansion to $\ln y \approx \ln \mu_y + (y - \mu_y)/\mu_y$ around $\mu_y > 0$ so $\operatorname{Var}(\ln y) \approx \sigma_y^2 / \mu_y^2$:
#
# $$
# \mathrm{SN}_{\text{nom}} = 20\log_{10}\lvert\bar{y}_i\rvert - 20\log_{10} s_i \approx \frac{20}{\ln 10}\ln \mu_y - \frac{20}{\ln 10}\ln \sigma_y. \tag{16.3}
# $$
#
# Look at the two separate terms on the right-hand side of Eq. (16.3) (Box 1988; Nair et al. 1992):
#
# - When $\mathrm{SN}_{\text{nom}}$ works (multiplicative / proportional noise): If the physical measurement has a constant coefficient of variation $\sigma_y(\mathbf{x}) = \kappa(\mathbf{x})\mu_y(\mathbf{x})$ (for example, an electronic amplifier gain where doubling the output voltage also doubles the noise voltage), then $\mu_y / \sigma_y = 1 / \kappa(\mathbf{x})$ cancels the mean scale cleanly. Even in that regime, analysing $\ln y$ directly by linear regression is simpler and statistically more efficient.
# - When $\mathrm{SN}_{\text{nom}}$ fails (additive dimensional tolerances): On a CNC lathe, tool vibration and thermal expansion add $\pm \sigma_y$ micrometres of scatter regardless of whether the nominal bore offset is $45\text{ }\mu\text{m}$ or $50\text{ }\mu\text{m}$. Under Eq. (16.3), any control knob that merely increases $\bar{y}_i$ while leaving $s_i$ untouched automatically increases $+20\log_{10}\bar{y} _i$, fooling $\mathrm{SN}_{\text{nom}}$ into ranking higher-mean settings as "more robust". Even worse, $\mathrm{SN}_{\text{nom}}$ is not invariant to gauge zeroing: changing from bore offset ( $50\text{ }\mu\text{m}$ ) to absolute bore radius ( $10{,}050\text{ }\mu\text{m}$ ) completely alters $\mathrm{SN}_{\text{nom}}$ rankings (Exercise 2). Separating location ( $\bar{y}_i$ ) from log-dispersion ( $\ln s_i$ ), or modelling $y(\mathbf{x}, \mathbf{z})$ directly, eliminates this confounding altogether.
#
# ### Combined-Array Response Model and Step-by-Step Derivation of Transmitted Variance
#
# Rather than collapsing $n_z = 4$ outer runs into noisy 3-degree-of-freedom sample variances $s_i^2$ and throwing away the noise coordinates $\mathbf{z}$, Welch et al. (1990) and Shoemaker, Tsui, and Wu (1991) fit a single response surface $y(\mathbf{x}, \mathbf{z})$ jointly across control and noise variables:
#
# $$
# y(\mathbf{x}, \mathbf{z}) = \beta_0 + \mathbf{b}^{\top}\mathbf{x} + \mathbf{x}^{\top}\mathbf{B}\mathbf{x} + \boldsymbol{\gamma}^{\top}\mathbf{z} + \mathbf{x}^{\top}\boldsymbol{\Delta}\mathbf{z} + \varepsilon, \qquad \varepsilon \sim (0, \sigma_\varepsilon^2), \tag{16.4}
# $$
#
# where $\mathbf{b} \in \mathbb{R}^{k_x}$ and symmetric $\mathbf{B} \in \mathbb{R}^{k_x \times k_x}$ capture control main effects, control-by-control interactions, and control curvature; $\boldsymbol{\gamma} \in \mathbb{R}^{k_z}$ captures baseline noise slopes at $\mathbf{x} = \mathbf{0}$; and $\boldsymbol{\Delta} = [\delta_{ij}] \in \mathbb{R}^{k_x \times k_z}$ is the **control-by-noise interaction matrix** ( $\mathbf{x}^{\top}\boldsymbol{\Delta}\mathbf{z} = \sum_{i=1}^{k_x}\sum_{j=1}^{k_z} \delta_{ij} x_i z_j$ ).
#
# Once the engineer locks $\mathbf{x}$ in the factory, $\mathbf{x}$ is a fixed constant vector while field noise $\mathbf{z}$ fluctuates randomly from part to part with $\mathbb{E}[\mathbf{z}] = \mathbf{0}$ and diagonal covariance $\operatorname{Cov}(\mathbf{z}) = \boldsymbol{\Sigma} _z = \operatorname{diag}(\sigma_{z_1}^2, \dots, \sigma_{z_{k_z}}^2)$, independent of intrinsic repeatability error $\varepsilon$. Group the terms of Eq. (16.4) at fixed $\mathbf{x}$ into a deterministic mean part $c(\mathbf{x}) = \beta_0 + \mathbf{b}^{\top}\mathbf{x} + \mathbf{x}^{\top}\mathbf{B}\mathbf{x}$ and a random zero-mean part $\mathbf{a}(\mathbf{x})^{\top}\mathbf{z} + \varepsilon$, where $a_j(\mathbf{x}) = \frac{\partial y}{\partial z_j} = \gamma_j + \sum_{i=1}^{k_x} \delta_{ij} x_i$ is the local sensitivity slope to noise $z_j$. Taking the expectation over $(\mathbf{z}, \varepsilon)$ immediately drops the zero-mean terms:
#
# $$
# \mu_y(\mathbf{x}) = \mathbb{E}_{\mathbf{z}, \varepsilon}[y \mid \mathbf{x}] = c(\mathbf{x}) + \mathbf{a}(\mathbf{x})^{\top}\underbrace{\mathbb{E}[\mathbf{z}]}_{\mathbf{0}} + \underbrace{\mathbb{E}[\varepsilon]}_{0} = \beta_0 + \mathbf{b}^{\top}\mathbf{x} + \mathbf{x}^{\top}\mathbf{B}\mathbf{x}. \tag{16.5}
# $$
#
# Now derive the **field-transmitted variance** in three elementary lines using $\operatorname{Var}(c + W) = \operatorname{Var}(W)$ and independence of $z_1, \dots, z_{k_z}, \varepsilon$:
#
# $$
# \begin{aligned}
# \operatorname{Var}_{\mathbf{z}, \varepsilon}(y \mid \mathbf{x})
# &= \operatorname{Var}_{\mathbf{z}, \varepsilon}\left(c(\mathbf{x}) + \mathbf{a}(\mathbf{x})^{\top}\mathbf{z} + \varepsilon\right) = \operatorname{Var}_{\mathbf{z}}\left(\mathbf{a}(\mathbf{x})^{\top}\mathbf{z}\right) + \operatorname{Var}(\varepsilon) \\
# &= \mathbf{a}(\mathbf{x})^{\top}\boldsymbol{\Sigma}_z \mathbf{a}(\mathbf{x}) + \sigma_\varepsilon^2 = \sum_{j=1}^{k_z} a_j(\mathbf{x})^2 \sigma_{z_j}^2 + \sigma_\varepsilon^2 \\
# &= \sigma_\varepsilon^2 + \sum_{j=1}^{k_z} \left( \gamma_j + \sum_{i=1}^{k_x} \delta_{ij} x_i \right)^2 \sigma_{z_j}^2.
# \end{aligned} \tag{16.6}
# $$
#
# Equation (16.6) makes the physical mechanism of robust parameter design completely transparent, and distinguishes the **two distinct physical routes to variance damping** in engineering design:
#
# 1. External environmental noise damping via $\mathbf{x} \times \mathbf{z}$ interactions (Eq. 16.6): When disturbance $\mathbf{z}$ comes from outside the control knobs (humidity, alloy lot, ambient temperature), variance reduction requires non-zero control-by-noise interactions $\delta_{ij} \ne 0$ so that choosing $x_i$ tilts the slope $a_j(\mathbf{x}) = \gamma_j + \sum_i \delta_{ij} x_i$ toward zero. If $\boldsymbol{\Delta} = \mathbf{0}$, Eq. (16.6) collapses to $\sigma_\varepsilon^2 + \sum_j \gamma_j^2 \sigma_{z_j}^2$, a constant independent of $\mathbf{x}$ — no control adjustment can reduce external noise transmission.
# 2. Internal setpoint-tolerance damping via quadratic curvature $\mathbf{B}$ (`rd.propagation_of_error`): What if there are no external variables $\mathbf{z}$, and variability instead arises because the manufactured components $\tilde{\mathbf{x}} = \mathbf{x} + \boldsymbol{\eta}_x$ jitter around their nominal design $\mathbf{x}$ with manufacturing tolerance covariance $\boldsymbol{\Sigma} _x = \operatorname{diag}(\sigma_{x_1}^2, \dots, \sigma_{x_k}^2)$? By a first-order Taylor expansion $f(\mathbf{x} + \boldsymbol{\eta} _x) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^{\top}\boldsymbol{\eta} _x$, transmitted variance is $\operatorname{Var}(f(\tilde{\mathbf{x}})) \approx \sum_i (\partial f / \partial x_i)^2 \sigma_{x_i}^2$. Here a *flat planar* surface $f(\mathbf{x}) = \beta_0 + \mathbf{b}^{\top}\mathbf{x}$ has constant gradient $\mathbf{b}$ everywhere, so **nonlinear curvature** ( $\mathbf{B} \ne \mathbf{0}$ or a nonlinear physical transfer law, as in Taguchi's famous wheatstone-bridge / transistor circuit problem and Exercise 3) is required to move onto a flat plateau where $\partial f / \partial x_i \approx 0$.
#
# Once $\hat{\mu}_y(\mathbf{x})$ and $\widehat{\operatorname{Var}}(y \mid \mathbf{x})$ are estimated, Vining and Myers (1990) cast target-mean robust design as constrained nonlinear optimization over the operating box:
#
# $$
# \min_{\mathbf{x} \in [-1, 1]^{k_x}} \widehat{\operatorname{Var}}(y \mid \mathbf{x}) \qquad \text{subject to} \qquad \hat{\mu}_y(\mathbf{x}) = T. \tag{16.7}
# $$
#
# Finally, notice the run-budget dividend of Eq. (16.4). Crossing an 8-run $2^3$ inner array with a 4-run $2^2$ outer array consumes $8 \times 4 = 32$ runs, spending half its degrees of freedom on three-, four-, and five-factor terms like $x_1 x_2 z_1$ and $x_1 x_2 x_3 z_1 z_2$. Treating all five variables $(\mathbf{x}, \mathbf{z}) = (x_1, x_2, x_3, z_1, z_2)$ symmetrically in a single 16-run $2_{\mathrm{V}}^{5-1}$ combined array ( $I = x_1 x_2 x_3 z_1 z_2$ ) keeps all $5$ main effects and all $\binom{5}{2} = 10$ two-factor interactions ( $\mathbf{x}\times\mathbf{x}$, $\mathbf{x}\times\mathbf{z}$, and $\mathbf{z}\times\mathbf{z}$ ) completely unaliased with one another at **half the experimental cost**.
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{x} = (x_1, \dots, x_{k_x})^{\top}$ | Coded control-factor vector set by the engineer | Dimensionless, $x_i \in [-1, +1]$ |
# | $\mathbf{z} = (z_1, \dots, z_{k_z})^{\top}$ | Coded environmental / material noise-factor vector | Dimensionless, $\mathbb{E}[z_j] = 0$, $\operatorname{Var}(z_j) = \sigma_{z_j}^2$ |
# | $y$ | Measured quality characteristic (bore offset) | $\mu\text{m}$ |
# | $T$ | Engineering target value for mean response | $\mu\text{m}$ (here $50.0\text{ }\mu\text{m}$ ) |
# | $\mathrm{SN}_{\text{nom}}$ | Taguchi nominal-the-best signal-to-noise ratio | $\text{dB}$, $10\log_{10}(\bar{y}^2 / s^2)$ |
# | $\gamma_j$ | Baseline sensitivity slope to noise factor $z_j$ at $\mathbf{x} = \mathbf{0}$ | $\mu\text{m}$ per unit $z_j$ |
# | $\delta_{ij}$ | Control-by-noise interaction between $x_i$ and $z_j$ | $\mu\text{m}$ per unit $x_i z_j$ |
# | $\sigma_\varepsilon^2$ | Intrinsic repeatability variance at fixed $(\mathbf{x}, \mathbf{z})$ | $\mu\text{m}^2$ |
# | $\operatorname{Var}(y \mid \mathbf{x})$ | Total field-transmitted variance across random $\mathbf{z}$ and $\varepsilon$ | $\mu\text{m}^2$ |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Suppose the true CNC turning transfer function is $y = 50 + 3 x_1 + 1 x_2 + 2 z_1 - 1.5 z_2 + 2.5 x_1 z_1 - 1.8 x_3 z_2 + \varepsilon$ with $\sigma_{z_1} = \sigma_{z_2} = 1$ and $\sigma_\varepsilon^2 = 0.50\text{ }\mu\text{m}^2$:
#
# 1. **Factor classification:** Noise slopes are $a_1(x_1) = \partial y / \partial z_1 = 2 + 2.5 x_1$ and $a_2(x_3) = \partial y / \partial z_2 = -1.5 - 1.8 x_3$. Thus $x_3$ is a *pure dispersion factor* (absent from $\mu_y = 50 + 3 x_1 + x_2$, active in $\partial y / \partial z_2$ ); $x_2$ is a *pure adjustment factor* (shifts $\mu_y$ by $+1\text{ }\mu\text{m}$ per unit without touching either noise slope); and $x_1$ is a *compromise factor* (shifts both $\mu_y$ and $\partial y / \partial z_1$ ).
# 2. **Corner comparison:** At high speed and high coolant $\mathbf{x} = (+1, 0, +1)$, the interactions amplify baseline sensitivities: $a_1 = 4.5$ and $a_2 = -3.3$, producing transmitted variance $\operatorname{Var}(y) = 0.50 + 4.5^2(1) + (-3.3)^2(1) = 0.50 + 20.25 + 10.89 = 31.64\text{ }\mu\text{m}^2$ ( $\text{SD} = 5.62\text{ }\mu\text{m}$ ). Flipping to $\mathbf{x} = (-1, 0, -1)$ cancels almost all of both slopes: $a_1 = -0.5$ and $a_2 = +0.3$, cutting transmitted variance 37-fold to $0.50 + (-0.5)^2 + 0.3^2 = 0.84\text{ }\mu\text{m}^2$ ( $\text{SD} = 0.92\text{ }\mu\text{m}$ ).
# 3. Continuous dual-response optimum for $T = 50.0\text{ }\mu\text{m}$: Exact slope cancellation occurs at $x_1^{\ast} = -2 / 2.5 = -0.80$ and $x_3^{\ast} = -1.5 / 1.8 = -5/6 \approx -0.8333$, both inside $[-1, +1]$, eliminating $100\%$ of transmitted noise variance so $\operatorname{Var}(y \mid \mathbf{x}^{\ast}) = \sigma_\varepsilon^2 = 0.50\text{ }\mu\text{m}^2$. However, $x_1^{\ast} = -0.80$ pulls the mean down to $50 + 3(-0.80) + x_2 = 47.6 + x_2$. Even at maximum feed pressure $x_2 = +1.0$, $\mu_y$ reaches only $48.6\text{ }\mu\text{m}$; hitting $T = 50.0\text{ }\mu\text{m}$ with $x_2 \le +1$ therefore enforces $3 x_1 + x_2 = 0 \implies x_1 \ge -1/3$, binding at $(x_1, x_2, x_3) = (-1/3, +1, -5/6)$ where $\operatorname{Var}(y) = 0.50 + (2 - 2.5/3)^2 + 0 = 0.50 + (7/6)^2 = 1.861\text{ }\mu\text{m}^2$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before invoking `engdoe.robustdesign`, we verify three core building blocks from scratch in pure NumPy:
#
# 1. **Combinatorial orthogonality of Taguchi arrays:** An orthogonal array of strength $2$ requires every ordered pair of levels $(a, b)$ to appear an equal number of times across every pair of columns (combinatorial balance, which is strictly stronger than zero linear dot product on three-level columns).
# 2. **Combined-array OLS and transmitted-variance algebra:** Explicitly assembling $[ \mathbf{1}, \mathbf{X} _c, \mathbf{X} _{cc}, \mathbf{X} _n, \mathbf{X} _{cn} ]$ and evaluating Eq. (16.6).
# 3. **Box-constrained dual-response optimization** of Eq. (16.7) on `robust_taguchi.csv`.
#
# > **Numerical Watch-Outs:**
# > - Zero dot product $\ne$ orthogonal array for 3-level columns: Two columns in $\{-1, 0, +1\}^n$ can satisfy $\mathbf{c} _1^{\top}\mathbf{c} _2 = 0$ while omitting level pairs and confounding pure quadratic contrasts $3 c_i^2 - 2$. True Taguchi `L9`, `L18`, and `L27` arrays enforce exact uniform frequency over all $s_1 \times s_2$ ordered level pairs.
# > - **Log-of-zero and zero-variance outer rows:** With low-resolution gauges or deterministic sub-models, an outer row can yield $s_i = 0$, causing $\mathrm{SN}_{\text{nom}} = +\infty$ and $\ln s_i = -\infty$. The response-model variance formula Eq. (16.6) never divides by row-wise $s_i^2$ and remains smooth even when noise slopes pass directly through zero.
# > - **Lab noise steps vs. field noise variance:** Coding laboratory noise chambers at $z_j = \pm 1$ corresponds to $\sigma_{z_j} = 1$ *only* if one field standard deviation equals the half-span of the lab chambers. If the lab tests $\pm 2\sigma_{\text{field}}$ extremes ( $z_j = \pm 1$ represents two field standard deviations), you must pass `sigma_noise=0.5` into Eq. (16.6) so transmitted field variance is not overstated fourfold.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, robustdesign as rd


def verify_oa_strength2(A):
    """Verify exact combinatorial strength-2 pair balance across all column pairs of an array."""
    n, k = A.shape
    for c1 in range(k):
        u1 = np.unique(A[:, c1])
        for c2 in range(c1 + 1, k):
            u2 = np.unique(A[:, c2])
            counts = [int(np.sum((A[:, c1] == v1) & (A[:, c2] == v2))) for v1 in u1 for v2 in u2]
            if len(set(counts)) != 1 or sum(counts) != n:
                return False
    return True


def transmitted_var_scratch(Xc, Xn, y, x_eval, sigma_z=(1.0, 1.0)):
    """From-scratch combined-array OLS fit (including control x control 2FIs) and Eq. (16.6) evaluator."""
    n, kc = Xc.shape
    kn = Xn.shape[1]
    cc_cols = [Xc[:, i] * Xc[:, j] for i in range(kc) for j in range(i + 1, kc)]
    cn_cols = [Xc[:, i] * Xn[:, j] for i in range(kc) for j in range(kn)]
    M = np.column_stack([np.ones(n), Xc, *cc_cols, Xn, *cn_cols])
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    s2 = float(np.sum((y - M @ beta) ** 2) / (n - M.shape[1]))

    b0 = beta[0]
    b = beta[1 : 1 + kc]
    n_cc = kc * (kc - 1) // 2
    b_cc = beta[1 + kc : 1 + kc + n_cc]
    gamma = beta[1 + kc + n_cc : 1 + kc + n_cc + kn]
    Delta = beta[1 + kc + n_cc + kn :].reshape(kc, kn)

    x = np.asarray(x_eval, float)
    cc_val = sum(b_cc[m] * x[i] * x[j] for m, (i, j) in enumerate((i, j) for i in range(kc) for j in range(i + 1, kc)))
    mu = float(b0 + b @ x + cc_val)
    slopes = gamma + Delta.T @ x
    var_y = float(s2 + np.sum((slopes * np.asarray(sigma_z, float)) ** 2))
    return mu, var_y, slopes, s2


for oa_name, expected_shape in (("L8", (8, 7)), ("L9", (9, 4)), ("L18", (18, 8)), ("L27", (27, 13))):
    arr = rd.orthogonal_array(oa_name)
    assert arr.shape == expected_shape, f"{oa_name} shape mismatch"
    assert verify_oa_strength2(arr), f"{oa_name} must satisfy exact combinatorial strength-2 balance"

rt = pd.read_csv(datasets.path("robust_taguchi.csv"), comment="#")
Xc_rt = rt[["x1", "x2", "x3"]].to_numpy(float)
Xn_rt = rt[["z1", "z2"]].to_numpy(float)
y_rt = rt["deviation"].to_numpy(float)

rm_lib = rd.response_model(Xc_rt, Xn_rt, y_rt)
for probe in ([-1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-0.33, 1.0, -0.82]):
    mu_s, var_s, sl_s, s2_s = transmitted_var_scratch(Xc_rt, Xn_rt, y_rt, probe)
    tv_l = rd.transmitted_variance(rm_lib, probe, sigma_noise=1.0)
    assert np.isclose(mu_s, tv_l["mean"], atol=1e-12), "Scratch mean response must match rd.transmitted_variance"
    assert np.isclose(var_s, tv_l["variance"], atol=1e-12), "Scratch transmitted variance must match library"
    assert np.allclose(sl_s, tv_l["noise_slopes"], atol=1e-12), "Scratch noise slopes must match library"

Y_outer = rt.pivot(index="inner_run", columns="outer_run", values="deviation").to_numpy(float)
sn_s0 = 10.0 * np.log10((Y_outer[0].mean() ** 2) / Y_outer[0].var(ddof=1))
assert np.isclose(sn_s0, rd.sn_ratio(Y_outer[0], "nominal"), atol=1e-12)

print("Verified exact combinatorial strength-2 orthogonality on L8 (8x7), L9 (9x4), L18 (18x8), and L27 (27x13).")
print(f"Combined-array residual variance s^2 = {rm_lib['s2']:.4f} um^2 (df = {rm_lib['df_resid']}).")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Crossed-Array Summaries vs. Combined-Array Response Modelling on `robust_taguchi.csv`
#
# We first run Taguchi's classical inner-by-outer summary (`rd.inner_outer_analysis`) across the 8 inner control settings of `robust_taguchi.csv` and print both the 8-run row table and the control-factor main-effects table comparing Box's separated $(\bar{y}, \ln s)$ summaries against $\mathrm{SN}_{\text{nom}}$. We then print the active terms of the 15-parameter combined-array model (`rm_lib`), solve the continuous dual-response target-mean optimization Eq. (16.7) for $T = 50.0\text{ }\mu\text{m}$, and verify how a 16-run $2_{\mathrm{V}}^{5-1}$ combined array recovers the same interaction mechanics in half the runs.

# %%
inner_X = rt.groupby("inner_run")[["x1", "x2", "x3"]].first().to_numpy(float)
ia = rd.inner_outer_analysis(inner_X, Y_outer, kind="nominal")

print("Inner x outer crossed-array summary across the 4 noise-chamber conditions:")
table(
    [
        (idx + 1, *inner_X[idx], m, s, sn)
        for idx, (m, s, sn) in enumerate(zip(ia["summary"]["mean"], ia["summary"]["sd"], ia["summary"]["sn"]))
    ],
    ["inner", "x1", "x2", "x3", "mean (um)", "SD (um)", "SN_nom (dB)"],
    "%.2f",
)

print("\nMain effects of control factors on separate summaries (2 x half-effect):")
table(
    [
        (f"x{j + 1}", ia["effects"]["mean"][j], ia["effects"]["sd"][j], ia["effects"]["log_sd"][j], ia["effects"]["sn"][j])
        for j in range(3)
    ],
    ["factor", "Delta mean (um)", "Delta SD (um)", "Delta ln(SD)", "Delta SN (dB)"],
    "%.3f",
)

print("\nCombined-array response model (32 runs, active terms with p < 0.05):")
table(
    [(nm, c, se, p) for nm, c, se, p in zip(rm_lib["names"], rm_lib["coef"], rm_lib["se"], rm_lib["p"]) if p < 0.05 or nm == "I"],
    ["term", "coef (um)", "SE (um)", "p-value"],
    "%.3f",
)

# Continuous dual-response optimization: minimize transmitted variance on [-1, 1]^3 subject to mean == 50.0 um
grid_1d = np.linspace(-1.0, 1.0, 81)
best_dual = {"variance": np.inf}
cf_map = dict(zip(rm_lib["names"], rm_lib["coef"]))

for x1_v in grid_1d:
    for x3_v in grid_1d:
        # Solve mean(x1, x2, x3) == 50.0 linearly for adjustment factor x2 (including small c x c terms)
        num = 50.0 - (cf_map["I"] + cf_map["x1"] * x1_v + cf_map["x3"] * x3_v + cf_map["x1x3"] * x1_v * x3_v)
        den = cf_map["x2"] + cf_map["x1x2"] * x1_v + cf_map["x2x3"] * x3_v
        x2_v = num / den
        if -1.0 <= x2_v <= 1.0:
            cand_x = np.array([x1_v, x2_v, x3_v])
            tv_c = rd.transmitted_variance(rm_lib, cand_x, sigma_noise=1.0)
            if tv_c["variance"] < best_dual["variance"]:
                best_dual = {"x": cand_x, **tv_c}

assert abs(best_dual["mean"] - 50.0) < 1e-10, "Dual-response solution must satisfy exact target mean T = 50.0 um"
assert best_dual["variance"] < 3.0, "Dual-response optimum must reduce transmitted variance below 3.0 um^2"

# Compare against 16-run 2^(5-1)_V combined array (subset of the 32 runs satisfying x1*x2*x3*z1*z2 == +1)
mask_half = (np.prod(Xc_rt, axis=1) * np.prod(Xn_rt, axis=1)) > 0
assert int(mask_half.sum()) == 16, "Defining relation I = +x1 x2 x3 z1 z2 selects an exact 16-run Resolution V half-fraction"
rm_16 = rd.response_model(Xc_rt[mask_half], Xn_rt[mask_half], y_rt[mask_half])

print(
    f"\nDual-response target optimum (T = 50.0 um): x* = {best_dual['x'].round(3).tolist()} -> "
    f"mean = {best_dual['mean']:.2f} um, transmitted SD = {np.sqrt(best_dual['variance']):.2f} um "
    f"(slopes dy/dz = {best_dual['noise_slopes'].round(2).tolist()})"
)
print(
    f"16-run Resolution V combined array recovers x1z1 = {dict(zip(rm_16['names'], rm_16['coef']))['x1z1']:.2f} "
    f"(32-run: {cf_map['x1z1']:.2f}) and x3z2 = {dict(zip(rm_16['names'], rm_16['coef']))['x3z2']:.2f} (32-run: {cf_map['x3z2']:.2f})"
)

# %% [markdown]
# ### Step-by-Step Walkthrough of the Three Printed Tables
#
# Reading the three tables above in sequence reveals exactly what Taguchi's row summary sees, where $\mathrm{SN}_{\text{nom}}$ gets tricked, and how the combined-array model unifies everything:
#
# 1. Table 1 (8-row Inner $\times$ Outer Summary) — catching $\mathrm{SN}_{\text{nom}}$ rewarding larger spread:
#    Compare **Inner Run 5** ( $\mathbf{x} = (-1, -1, +1)$, $\bar{y} = 46.06\text{ }\mu\text{m}$, $s = 3.92\text{ }\mu\text{m}$, $\mathrm{SN}_{\text{nom}} = 21.41\text{ dB}$ ) against *Inner Run 7* ( $\mathbf{x} = (-1, +1, +1)$, $\bar{y} = 48.83\text{ }\mu\text{m}$, $s = 4.15\text{ }\mu\text{m}$, $\mathrm{SN}_{\text{nom}} = 21.42\text{ dB}$ ). Run 7 has *larger* physical spool-to-spool standard deviation ( $4.15 > 3.92\text{ }\mu\text{m}$ ), yet $\mathrm{SN}_{\text{nom}}$ scores Run 7 slightly *higher* ( $21.42 > 21.41\text{ dB}$ ). Check Eq. (16.3) by hand: raising feed pressure $x_2$ from $-1$ to $+1$ lifted the mean by $+2.77\text{ }\mu\text{m}$, adding $20\log_{10}(48.83 / 46.06) = +0.51\text{ dB}$, which completely masked and reversed the $-20\log_{10}(4.15 / 3.92) = -0.50\text{ dB}$ increase in standard deviation. Notice too that none of the 8 discrete corners solves our engineering problem: the two genuinely quiet corners — Inner Run 1 ( $s = 0.55\text{ }\mu\text{m}$ ) and Inner Run 3 ( $s = 0.63\text{ }\mu\text{m}$ ) — sit too low in mean ( $45.36$ and $48.28\text{ }\mu\text{m}$ ), whereas every $x_1 = +1$ corner overshoots $51.8\text{ }\mu\text{m}$ with $s = 4.71\text{--}7.08\text{ }\mu\text{m}$.
# 2. **Table 2 (Separated Control-Factor Main Effects) — clean three-way factor classification:**
#    Compare Box's separated location column (`Delta mean`) and log-dispersion column (`Delta ln(SD)`) against `Delta SN`:
#    - Spindle speed $x_1$ (compromise factor): Strongly shifts location ( $\Delta\text{mean} = +6.216\text{ }\mu\text{m}$ ) and strongly amplifies noise dispersion ( $\Delta\text{SD} = +3.464\text{ }\mu\text{m}$, $\Delta\ln(\text{SD}) = +1.309$, $\Delta\mathrm{SN} = -10.289\text{ dB}$ ).
#    - Feed pressure $x_2$ (pure location / adjustment factor): Shifts location by $\Delta\text{mean} = +2.381\text{ }\mu\text{m}$ while log-dispersion is virtually zero ( $\Delta\ln(\text{SD}) = +0.016$ ), yet `Delta SN` still credits $x_2$ with $+0.280\text{ dB}$ solely because higher $\bar{y}$ inflates $\log_{10}(\bar{y}^2 / s^2)$.
#    - Coolant flow $x_3$ (pure dispersion factor): Leaves the mean essentially untouched ( $\Delta\text{mean} = +0.066\text{ }\mu\text{m}$ ) while sharply inflating spread ( $\Delta\text{SD} = +2.707\text{ }\mu\text{m}$, $\Delta\ln(\text{SD}) = +1.136$, $\Delta\mathrm{SN} = -9.852\text{ dB}$ ). We can dial $x_3$ purely to kill variance without upsetting the mean bore offset.
# 3. **Table 3 (Combined-Array Response Model) — revealing the physical noise mechanism and continuous optimum:**
#    Because the 32-run $2^3 \times 2^2$ array is orthogonal, every half-effect carries an identical standard error Combined-array residual variance $s^2 = 0.7775\text{ }\mu\text{m}^2$ ( $17$ residual df). Notice the exact bridge to Table 2: $2 \hat{\beta} _{x_1} = 2(3.108) = 6.216\text{ }\mu\text{m}$ and $2 \hat{\beta} _{x_2} = 2(1.190) = 2.381\text{ }\mu\text{m}$. Even better, Table 3 pinpoints *which* environmental disturbance each control knob cancels: `x1z1 = +2.385` pairs with `z1 = +2.117` (lowering spindle speed $x_1$ cancels humidity drift), while `x3z2 = -1.837` pairs with `z2 = -1.420` (lowering coolant flow $x_3$ cancels alloy-lot hardness drift). Solving Eq. (16.7) continuously over $[-1, 1]^3$ selects $\mathbf{x}^{\ast} = (-0.425, +0.995, -0.750)$, holding exact target mean $50.00\text{ }\mu\text{m}$ while cutting transmitted $\text{SD}$ to $1.49\text{ }\mu\text{m}$ — and the 16-run $2_{\mathrm{V}}^{5-1}$ combined array recovering `x1z1 = 2.44` and `x3z2 = -2.01` at half the run budget.
#
# ### Publication Visuals: Interaction Mechanism, Pareto Trade-Off, and Combined-Array Efficiency

# %%
from matplotlib.lines import Line2D

fig, axes = figure(1, 2, width=8.4, height=3.7)

# Panel (a): Control x noise interaction plots showing physical slope cancellation in z1 and z2
z_grid = np.array([-1.0, 1.0])
for level, col, mk, lbl in (
    (-1.0, COLORS["cobalt"], "o", "$x_1 = -1$ (low speed, robust)"),
    (1.0, COLORS["crimson"], "s", "$x_1 = +1$ (high speed, sensitive)"),
):
    means_z1 = [y_rt[(Xc_rt[:, 0] == level) & (Xn_rt[:, 0] == zv)].mean() for zv in (-1.0, 1.0)]
    sds_z1 = [y_rt[(Xc_rt[:, 0] == level) & (Xn_rt[:, 0] == zv)].std(ddof=1) / np.sqrt(8) for zv in (-1.0, 1.0)]
    axes[0].errorbar(z_grid, means_z1, yerr=sds_z1, fmt=f"{mk}-", color=col, lw=1.8, capsize=3, label=lbl)

for level, col, mk, lbl in (
    (-1.0, COLORS["cerulean"], "^", "$x_3 = -1$ (low coolant, robust)"),
    (1.0, COLORS["coral"], "D", "$x_3 = +1$ (high coolant, sensitive)"),
):
    means_z2 = [y_rt[(Xc_rt[:, 2] == level) & (Xn_rt[:, 1] == zv)].mean() for zv in (-1.0, 1.0)]
    axes[0].plot(z_grid, means_z2, f"{mk}--", color=col, lw=1.6, label=lbl)

axes[0].axhline(50.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[0].set_xlim(-1.25, 1.25)
axes[0].set_xticks([-1.0, 0.0, 1.0])
axes[0].set_ylim(43.0, 60.5)
axes[0].set_xlabel("Coded noise level $z_1$ (solid) or $z_2$ (dashed)")
axes[0].set_ylabel("Mean bore offset $y$ ($\\mu$m)")
axes[0].legend(loc="upper left", fontsize=7.3)
panel_label(axes[0], "(a)", "Control x noise slope cancellation")

# Panel (b): Location-dispersion feasible cloud & minimum-variance Pareto curve vs 8 crossed-array corners
rng_cloud = R(16)
X_cloud = rng_cloud.uniform(-1.0, 1.0, size=(2500, 3))
mu_cloud = np.empty(len(X_cloud))
sd_cloud = np.empty(len(X_cloud))
for k_i, xc in enumerate(X_cloud):
    tv_i = rd.transmitted_variance(rm_lib, xc)
    mu_cloud[k_i] = tv_i["mean"]
    sd_cloud[k_i] = np.sqrt(tv_i["variance"])

axes[1].scatter(mu_cloud, sd_cloud, s=7, color=COLORS["ice"], alpha=0.85, zorder=1, label="Feasible $[-1, 1]^3$ settings")

# Trace exact minimum-variance frontier across target means T in [46.0, 54.0]
targets = np.linspace(45.8, 54.5, 45)
pareto_mu, pareto_sd = [], []
for T_val in targets:
    best_v = np.inf
    for x1_v in np.linspace(-1.0, 1.0, 51):
        for x3_v in (-0.82, -1.0, -0.65):
            num = T_val - (cf_map["I"] + cf_map["x1"] * x1_v + cf_map["x3"] * x3_v + cf_map["x1x3"] * x1_v * x3_v)
            den = cf_map["x2"] + cf_map["x1x2"] * x1_v + cf_map["x2x3"] * x3_v
            x2_v = num / den
            if -1.0 <= x2_v <= 1.0:
                v_c = rd.transmitted_variance(rm_lib, [x1_v, x2_v, x3_v])["variance"]
                if v_c < best_v:
                    best_v = v_c
    if np.isfinite(best_v):
        pareto_mu.append(T_val)
        pareto_sd.append(np.sqrt(best_v))

axes[1].plot(pareto_mu, pareto_sd, "-", color=COLORS["indigo"], lw=2.0, zorder=4, label="Dual-response frontier")
corner_tv = [rd.transmitted_variance(rm_lib, row) for row in inner_X]
axes[1].scatter(
    [c["mean"] for c in corner_tv],
    [np.sqrt(c["variance"]) for c in corner_tv],
    s=44,
    color=COLORS["coral"],
    edgecolors=COLORS["ink"],
    lw=0.9,
    zorder=5,
    label="8 inner-array corners",
)
axes[1].scatter(
    [best_dual["mean"]],
    [np.sqrt(best_dual["variance"])],
    s=95,
    marker="*",
    color=COLORS["carmine"],
    edgecolors="white",
    lw=0.7,
    zorder=6,
    label="Target opt ($T = 50\\,\\mu$m)",
)
axes[1].axvline(50.0, color=COLORS["ink"], ls="--", lw=0.9)
axes[1].set_xlabel("Expected bore offset $\\hat{\\mu}_y(\\mathbf{x})$ ($\\mu$m)")
axes[1].set_ylabel("Transmitted SD $\\hat{\\sigma}_y(\\mathbf{x})$ ($\\mu$m)")
axes[1].set_ylim(0.4, 6.4)
axes[1].legend(loc="upper left", fontsize=7.5)
panel_label(axes[1], "(b)", "Dual-response location-dispersion frontier")

show_figure(fig, "ch16_noise_interactions_and_pareto")

# %%
# Figure 2: (a) 2-D transmitted SD surface over (x1, x3) with target-mean reachability band; (b) 32-run vs 16-run estimates
fig, axes = figure(1, 2, width=8.4, height=3.7)

g_x1 = np.linspace(-1.0, 1.0, 101)
g_x3 = np.linspace(-1.0, 1.0, 101)
X1g, X3g = np.meshgrid(g_x1, g_x3)
SD_grid = np.empty_like(X1g)
MU_lo = np.empty_like(X1g)
MU_hi = np.empty_like(X1g)

for r_i in range(len(g_x3)):
    for c_i in range(len(g_x1)):
        tv_0 = rd.transmitted_variance(rm_lib, [X1g[r_i, c_i], 0.0, X3g[r_i, c_i]])
        SD_grid[r_i, c_i] = np.sqrt(tv_0["variance"])
        MU_lo[r_i, c_i] = rd.transmitted_variance(rm_lib, [X1g[r_i, c_i], -1.0, X3g[r_i, c_i]])["mean"]
        MU_hi[r_i, c_i] = rd.transmitted_variance(rm_lib, [X1g[r_i, c_i], 1.0, X3g[r_i, c_i]])["mean"]

cf_sd = axes[0].contourf(X1g, X3g, SD_grid, levels=14, cmap=JOSEY_CMAP)
cs_sd = axes[0].contour(X1g, X3g, SD_grid, levels=[1.0, 2.0, 3.0, 4.5], colors="white", linewidths=0.75)
axes[0].clabel(cs_sd, fmt="%.1f", fontsize=7.5)

# Overlay the band of (x1, x3) where adjustment factor x2 in [-1, 1] can achieve target T = 50.0 um
axes[0].contour(X1g, X3g, MU_hi, levels=[50.0], colors=[COLORS["ink"]], linestyles="--", linewidths=1.3)
axes[0].contour(X1g, X3g, MU_lo, levels=[50.0], colors=[COLORS["ink"]], linestyles=":", linewidths=1.3)
h_opt = axes[0].scatter(
    [best_dual["x"][0]],
    [best_dual["x"][2]],
    s=95,
    marker="*",
    color=COLORS["carmine"],
    edgecolors="white",
    lw=0.8,
    zorder=6,
    label="Constrained opt ($x_2 = +1$)",
)
h_unc = axes[0].scatter(
    [-cf_map["z1"] / cf_map["x1z1"]],
    [-cf_map["z2"] / cf_map["x3z2"]],
    s=52,
    marker="o",
    color="white",
    edgecolors=COLORS["ink"],
    lw=1.1,
    zorder=6,
    label="Unconstrained min SD",
)
h_hi = Line2D([0], [0], color=COLORS["ink"], lw=1.3, ls="--", label="$T = 50\\,\\mu$m ($x_2 = +1$)")
h_lo = Line2D([0], [0], color=COLORS["ink"], lw=1.3, ls=":", label="$T = 50\\,\\mu$m ($x_2 = -1$)")
cbar = fig.colorbar(cf_sd, ax=axes[0], shrink=0.84, pad=0.02)
cbar.set_label("Transmitted SD $\\hat{\\sigma}_y$ ($\\mu$m)", fontsize=8.8)
axes[0].set_xlabel("Coded spindle speed $x_1$")
axes[0].set_ylabel("Coded coolant flow $x_3$")
axes[0].legend(
    handles=[h_opt, h_unc, h_hi, h_lo],
    loc="upper left",
    fontsize=7.0,
    frameon=True,
    facecolor="white",
    framealpha=0.92,
    edgecolor=COLORS["muted"],
)
panel_label(axes[0], "(a)", "Transmitted SD & target band ($T = 50\\,\\mu$m)")

# Panel (b): 32-run crossed array vs 16-run Resolution V combined array parameter comparison with 95% CIs
key_terms = ["x1", "x2", "x3", "z1", "z2", "x1z1", "x2z1", "x3z2"]
idx_32 = [rm_lib["names"].index(t) for t in key_terms]
idx_16 = [rm_16["names"].index(t) for t in key_terms]
y_pos = np.arange(len(key_terms))

c32, ci32 = rm_lib["coef"][idx_32], rm_lib["ci"][idx_32]
c16, ci16 = rm_16["coef"][idx_16], rm_16["ci"][idx_16]

axes[1].axvline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].errorbar(
    c32,
    y_pos + 0.14,
    xerr=[c32 - ci32[:, 0], ci32[:, 1] - c32],
    fmt="o",
    color=COLORS["cobalt"],
    capsize=2.8,
    label="32-run crossed ($2^3 \\times 2^2$)",
)
axes[1].errorbar(
    c16,
    y_pos - 0.14,
    xerr=[c16 - ci16[:, 0], ci16[:, 1] - c16],
    fmt="s",
    color=COLORS["crimson"],
    capsize=2.8,
    label="16-run combined ($2^{5-1}_{\\mathrm{V}}$)",
)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(key_terms)
axes[1].set_xlabel("Estimated regression coefficient ($\\mu$m)")
axes[1].set_ylabel("Model term")
axes[1].legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
panel_label(axes[1], "(b)", "Crossed vs combined efficiency")

show_figure(fig, "ch16_transmitted_sd_surface_and_combined_array")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) (Tier 2 synthetic data + interaction physics):** Plots mean bore offset against coded noise levels $z_1$ (solid curves with $\pm 1\text{ SE}$ bars) and $z_2$ (dashed curves). Non-parallel lines visualize the active $\mathbf{x} \times \mathbf{z}$ interactions directly: switching spindle speed from $x_1 = +1$ (crimson squares) to $x_1 = -1$ (cobalt circles) flattens the humidity sensitivity slope $\partial y / \partial z_1$ from $+4.50\text{ }\mu\text{m}$ down to $-0.27\text{ }\mu\text{m}$, while switching coolant flow from $x_3 = +1$ (coral diamonds) to $x_3 = -1$ (cerulean triangles) flattens the alloy-lot slope $\partial y / \partial z_2$ from $-3.26\text{ }\mu\text{m}$ to $+0.42\text{ }\mu\text{m}$.
# - **Figure 1(b) (Tier 2 dual-response Pareto frontier):** Every pale blue dot represents a feasible lathe setting in $[-1, 1]^3$ evaluated through Eqs. (16.5)–(16.6). All 8 discrete inner-array corners (coral circles) miss the $T = 50.0\text{ }\mu\text{m}$ dashed specification line; the indigo curve traces the continuous constrained minimum-variance frontier Eq. (16.7), pinning the crimson star at $(\hat{\mu} _y = 50.00\text{ }\mu\text{m},   \hat{\sigma} _y = 1.49\text{ }\mu\text{m})$.
# - **Figure 2(a) (Tier 2 transmitted-dispersion contour map):** Maps $\hat{\sigma} _y(x_1, x_3)$ across spindle speed and coolant flow. The white circle at $(-0.888, -0.773)$ marks complete slope cancellation ( $\hat{\sigma} _y = \hat{\sigma} _\varepsilon = 0.88\text{ }\mu\text{m}$ ). The black dashed curve ( $x_2 = +1$ ) and black dotted curve ( $x_2 = -1$ ) bound the strip of $(x_1, x_3)$ settings for which adjustment factor $x_2 \in [-1, +1]$ can steer the mean onto $T = 50.0\text{ }\mu\text{m}$. Because the white circle lies left of the dashed $x_2 = +1$ boundary, limited adjustment authority forces $x_1$ rightward onto the dashed boundary at $(-0.425, -0.750)$ (crimson star, $x_2 = +0.995$ ).
# - **Figure 2(b) (Tier 2 experimental efficiency benchmark):** Compares parameter estimates and 95% confidence intervals between the 32-run crossed array and its 16-run $2_{\mathrm{V}}^{5-1}$ combined-array half-fraction ( $I = x_1 x_2 x_3 z_1 z_2$ ). Every main effect and active control-by-noise interaction (`x1z1`, `x3z2`) agrees within uncertainty at half the run budget (the 15-term model on 16 runs leaves $16 - 15 = 1$ unpooled df — or $2$ when $z_1 z_2$ is omitted in `rd.response_model` — hence wider t-intervals until negligible $\mathbf{x} \times \mathbf{x}$ terms are pooled).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | Selecting an adjustment factor to "improve robustness" via $\mathrm{SN}_{\text{nom}}$ | Additive noise structure ( $\sigma_y$ independent of $\mu_y$ ) causes $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y}^2/s^2)$ to reward higher $\bar{y}$ | Always plot and model $\bar{y}$ and $\ln s$ separately (Box 1988), or fit the combined-array response model and compute $\operatorname{Var}(y \mid \mathbf{x})$ directly |
# | **No control setting reduces field variance** | All control-by-noise interactions $\delta_{ij} \approx 0$ and surface gradient $\nabla_{\mathbf{x}} y$ is constant | Check t-statistics on all $x_i z_j$ columns; if none are active, parameter design is exhausted and tolerance tightening ( $\sigma_{z_j} \downarrow$ ) is required |
# | Aliasing $\mathbf{x} \times \mathbf{z}$ with $\mathbf{x} \times \mathbf{x}$ in small arrays | Using a saturated `L9` or Resolution III combined fraction where $x_1 z_1 = x_2 x_3$ | Choose combined arrays of Resolution V (or mixed-resolution designs prioritizing clear $\mathbf{x} \times \mathbf{z}$ interactions; Shoemaker et al. 1991) |
# | Extrapolating adjustment factor $x_{\text{adj}}$ outside safe operating bounds | Target $T$ requires larger mean shift than $x_{\text{adj}} \in [-1, +1]$ provides at the zero-slope point | Solve constrained dual-response problem Eq. (16.7) inside $[-1, 1]^{k_x}$ (as in Figure 2a) or widen physical bounds on $x_{\text{adj}}$ followed by confirmation runs |
#
# ### Key Takeaways
#
# - Robust parameter design purposely excites uncontrollable field noise variables $\mathbf{z}$ inside a controlled experiment to discover control settings $\mathbf{x}$ that flatten local sensitivity slopes $\partial y / \partial z_j$.
# - Taguchi's $\mathrm{SN}_{\text{nom}}$ ratio implicitly assumes $\sigma_y \propto \mu_y$; when tolerances are additive, it confounds location shifts with variance reduction and changes rankings under simple gauge zero shifts.
# - The combined-array response model $y(\mathbf{x}, \mathbf{z})$ unifies Taguchi's physical objective with classical factorial algebra: control-by-noise interactions $\boldsymbol{\Delta}$ damp external disturbances via $\sigma_\varepsilon^2 + \sum_j (\gamma_j + \sum_i \delta_{ij} x_i)^2 \sigma_{z_j}^2$, quadratic curvature $\mathbf{B}$ damps internal setpoint tolerances via $\nabla_{\mathbf{x}} y$, and Resolution V combined arrays cut run counts in half relative to crossed arrays.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Suppose a combined-array fit yields significant main effects for x_1, x_2, z_1, z_2, a large x_1*x_2 control interaction, and zero x_i*z_j interactions. Can you make the product more robust to external noise z_1 and z_2 by changing (x_1, x_2)?</strong></summary>
#
# No. Under Eq. (16.6), the transmitted variance from external noise $\mathbf{z}$ depends only on the slopes $a_j(\mathbf{x}) = \gamma_j + \sum_i \delta_{ij} x_i$. A control-by-control interaction $x_1 x_2$ curves the mean surface $\mu_y(\mathbf{x})$ (which only alters variance transmitted from *internal tolerances on $x_1$ and $x_2$ themselves* via $\nabla_{\mathbf{x}} \mu_y$ ), leaving sensitivity to external $z_1$ and $z_2$ stuck at $\gamma_1^2 \sigma_{z_1}^2 + \gamma_2^2 \sigma_{z_2}^2$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: In what physical measurement regime is maximizing SN_nom = 10 log10(y_bar^2 / s^2) genuinely equivalent to minimizing dispersion independently of the mean?</strong></summary>
#
# When the response is strictly positive and variability scales multiplicatively with the signal mean, $y = \mu(\mathbf{x}) \cdot \eta(\mathbf{x}, \mathbf{z})$ with $\operatorname{SD}(y \mid \mathbf{x}) = \kappa(\mathbf{x}) \mu(\mathbf{x})$ (for example, gain-scaled electronic amplifiers or concentration-proportional analytical assays). Then $\bar{y}^2 / s^2$ estimates $1 / \kappa(\mathbf{x})^2$, and an adjustment factor that scales $\mu$ leaves $\kappa(\mathbf{x})$ invariant. Even then, fitting a linear model directly to $\ln y$ achieves the same decoupling with exact normal-theory inference.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why does a 16-run 2^(5-1)_V combined array outperform a 16-run crossed array built from a 2^(3-1)_III inner array (4 runs) crossed with a 2^2 outer array (4 runs)?</strong></summary>
#
# In the $4 \times 4 = 16$ run crossed array, the inner $2_{\mathrm{III}}^{3-1}$ array aliases control main effects directly with control two-factor interactions ( $x_1 = x_2 x_3$ ), while spending outer degrees of freedom on three-factor terms like $x_1 z_1 z_2$. By contrast, the 16-run $2_{\mathrm{V}}^{5-1}$ combined array ( $I = x_1 x_2 x_3 z_1 z_2$ ) aliases main effects only with 4-factor interactions and keeps all $\binom{5}{2} = 10$ two-factor interactions ( $\mathbf{x}\times\mathbf{x}$, $\mathbf{x}\times\mathbf{z}$, and $\mathbf{z}\times\mathbf{z}$ ) completely unaliased with main effects and with each other.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Work through the three exercises below and check your derivations and assertions against the [Worked Solutions](../solutions/16_solutions.ipynb).
#
# 1. **[Verify] Constrained robust setting over discrete and continuous domains** ( $\mu_y \ge 52.0\text{ }\mu\text{m}$ ): Using the combined-array fit on `robust_taguchi.csv` with $\sigma_{z_1} = \sigma_{z_2} = 1$, find (a) the best corner among the 8 discrete `fa.full_factorial(3)` control settings satisfying $\hat{\mu}_y(\mathbf{x}) \ge 52.0\text{ }\mu\text{m}$, and (b) the continuous optimum over $\mathbf{x} \in [-1, 1]^3$ satisfying $\hat{\mu}_y(\mathbf{x}) \ge 52.0\text{ }\mu\text{m}$. Verify that the best discrete corner is $(+1, -1, -1)$ with transmitted variance $> 20\text{ }\mu\text{m}^2$, whereas allowing continuous spindle speed $x_1 \in [-1, 1]$ with $x_2 = +1$ lowers transmitted variance by more than $60\%$ below $9.0\text{ }\mu\text{m}^2$ at $\hat{\mu}_y = 52.0\text{ }\mu\text{m}$.
# 2. **[Diagnose] Rank discordance between Taguchi's signal-to-noise ratio and true transmitted variance:** Compute both $\mathrm{SN}_{\text{nom}}$ (and $\mathrm{SN}_{\text{nom,corr}}$ ) across the 8 inner-array rows of `robust_taguchi.csv` and the model-based transmitted variance $\widehat{\operatorname{Var}}(y \mid \mathbf{x})$ at those 8 corners. Rank the 8 runs from best (`1`) to worst (`8`) under each metric, verify that multiple pairs of runs invert rank because higher $\bar{y}$ inflates $\mathrm{SN}_{\text{nom}}$, and prove by synthetic origin translation ( $y \leftarrow y + C$ for shift $C = +50\text{ }\mu\text{m}$ ) that $\widehat{\operatorname{Var}}(y \mid \mathbf{x})$ is strictly shift-invariant to $10^{-12}$ while $\mathrm{SN}_{\text{nom}}$ changes by more than $4\text{ dB}$.
# 3. **[Extend] Analytic delta-method error propagation (`propagation_of_error`) vs. Monte Carlo:** Consider an orifice flowmeter with nonlinear transfer function $Q(\mathbf{x}) = \frac{x_1 x_2^2}{\sqrt{1 + x_3}}$ ( $\text{L}\cdot\text{min}^{-1}$ ) where manufacturing tolerances induce independent fluctuations $\sigma_{x_1} = \sigma_{x_2} = \sigma_{x_3} = 0.04$ around candidate nominal designs. Derive the analytic gradient $\nabla Q(\mathbf{x})$ by hand, verify it against `rd.propagation_of_error` to within $10^{-9}$ at $\mathbf{x}_A = (1.0, 2.0, 0.5)$ and an alternative equal-flow design $\mathbf{x}_B$ achieving the exact same nominal flow $Q(\mathbf{x} _B) = Q(\mathbf{x} _A)$ with lower transmitted variance, and check both delta-method variance predictions against $50{,}000$ draw Monte Carlo simulations.
#
# ### References
#
# - Taguchi, G. (1986). *Introduction to Quality Engineering: Designing Quality into Products and Processes*. Asian Productivity Organization.
# - Box, G. E. P. (1988). Signal-to-noise ratios, performance criteria, and transformations (with discussion). *Technometrics*, 30(1), 1–40.
# - Welch, W. J., Yu, T.-K., Kang, S. M., & Sacks, J. (1990). Computer experiments for quality control by parameter design. *Journal of Quality Technology*, 22(1), 15–22.
# - Vining, G. G., & Myers, R. H. (1990). Combining Taguchi and response surface philosophies: A dual response approach. *Journal of Quality Technology*, 22(1), 38–45.
# - Shoemaker, A. C., Tsui, K.-L., & Wu, C. F. J. (1991). Economical experimentation methods for robust design. *Technometrics*, 33(4), 415–427.
# - Nair, V. N., et al. (1992). Taguchi's parameter design: A panel discussion. *Technometrics*, 34(2), 127–161.
# - Wu, C. F. J., & Hamada, M. S. (2021). *Experiments: Planning, Analysis, and Optimization* (3rd ed., Chapter 11). John Wiley & Sons.
