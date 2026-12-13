# %% [markdown]
# # 16 · Robust parameter design
#
# An industrial process that meets target specifications inside a climate-controlled pilot bay often fails in full-scale production because operating environments refuse to stay constant: ambient shop-floor humidity swings across seasons, incoming raw-material lots drift in hardness or viscosity, and downstream customers operate equipment across wide duty cycles. Tightening tolerances on raw materials or air-conditioning an entire foundry attacks the variance at its source, which is frequently cost-prohibitive. Genichi Taguchi's enduring engineering insight was instead to vary hard-to-control **noise factors** deliberately *during* the laboratory experiment while searching for **control-factor** settings at which the physics becomes locally insensitive to that noise. This chapter contrasts Taguchi's classical orthogonal-array and signal-to-noise methodology against the unified **combined-array response-model** framework of Welch, Shoemaker, Tsui, Wu, and Vining–Myers, showing how explicit control-by-noise interactions reveal the physical mechanism of robustness at half the experimental run budget.
#
# **Prerequisites:** Chapters 01 (two-level factorials), 04 (regular fractional factorials and resolution), and 07 (response-surface models).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Contrast** Taguchi's crossed inner-by-outer orthogonal arrays (`L8`, `L9`, `L18`, `L27`) and nominal/smaller/larger-the-better signal-to-noise ( $\mathrm{SN}$ ) ratios against combined-array response models containing explicit control-by-noise ( $\mathbf{x} \times \mathbf{z}$ ) interaction terms.
# 2. **Prove** mathematically why Taguchi's nominal-the-best ratio $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y}^2 / s^2)$ confounds location ( $\mu_y$ ) and dispersion ( $\sigma_y$ ) whenever the process standard deviation is not strictly proportional to the mean, and derive exact
#   **transmitted variance** from first principles.
# 3. **Implement** orthogonal-array balance checks, combined-array least-squares estimation, and analytical dual-response optimization from scratch in NumPy, verifying every quantity against `engdoe.robustdesign`.
# 4. **Optimize** a precision CNC machining operation (`robust_taguchi.csv`, $\mu\text{m}$ dimensional offset) to hit a specified target mean while minimizing field-transmitted variance, and demonstrate how a 16-run $2^{5-1}_{\text{V}}$ combined array recovers the same interaction physics as a 32-run crossed array.
#
# ### Engineering Context
#
# In precision CNC turning of hydraulic valve spools, an in-line laser gauge records a reference bore offset $y$ in micrometres ( $\mu\text{m}$ ), where the mating assembly specification targets $T = 50.0 \mu\text{m}$ with minimal spool-to-spool scatter. Manufacturing engineers can dial in three **control factors** on the lathe controller at zero recurring unit cost: spindle cutting speed ( $x_1 \in [-1, +1]$ ), tool feed pressure ( $x_2 \in [-1, +1]$ ), and flood-coolant flow rate ( $x_3 \in [-1, +1]$ ). Once the lathe is released to production, however, two
# **noise factors** fluctuate continually without operator intervention: shop-floor relative humidity ( $z_1$, standardized in service to mean $0$ and variance $\sigma_{z_1}^2 = 1$ ) and bar-stock alloy lot hardness ( $z_2$, mean $0$ and variance $\sigma_{z_2}^2 = 1$ ).
#
# In the production bay, $z_1$ and $z_2$ cannot be controlled economically, yet inside a 32-run development trial (`robust_taguchi.csv`) both noise factors can be forced systematically between low ( $-1$ ) and high ( $+1$ ) test chambers and certified extreme alloy heats. Our engineering task is twofold: identify *which* control factors quench sensitivity to humidity and alloy-lot variation, and use any remaining pure location ("adjustment") factor to steer the mean bore dimension onto the $50.0 \mu\text{m}$ specification target.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Taguchi's Crossed Arrays and Signal-to-Noise Ratios
#
# Let $\mathbf{x} = (x_1, \dots, x_{k_x})^{\top}$ denote $k_x$ coded control factors and $\mathbf{z} = (z_1, \dots, z_{k_z})^{\top}$ denote $k_z$ coded noise factors. Taguchi's classical **crossed array** chooses an $n_c$ run orthogonal inner array $\mathbf{D}_x$ for $\mathbf{x}$ (selected from two-level arrays `L4`, `L8`, `L12`, `L16`, three-level projective-geometry arrays `L9`, `L27`, or the mixed $2^1 \times 3^7$ array `L18`) and crosses every inner row with all $n_z$ rows of an outer noise array $\mathbf{D}_z$, consuming $N = n_c \times n_z$ total runs.
#
# Across the $n_z$ outer-array observations $y_{i1}, \dots, y_{i, n_z}$ at inner row $i$ (with sample mean $\bar{y}_i$ and sample variance $s_i^2 = \frac{1}{n_z - 1}\sum_{u=1}^{n_z}(y_{iu} - \bar{y} _i)^2$ ), Taguchi collapses location and spread into a single decibel **signal-to-noise ratio** to be *maximized*:
#
# $$
# \mathrm{SN}_{\text{small}} = -10\log_{10}\left(\frac{1}{n_z}\sum_{u=1}^{n_z} y_{iu}^2\right), \qquad \mathrm{SN}_{\text{large}} = -10\log_{10}\left(\frac{1}{n_z}\sum_{u=1}^{n_z} \frac{1}{y_{iu}^2}\right) \quad (y_{iu} > 0), \tag{16.1}
# $$
#
# $$
# \mathrm{SN}_{\text{nom}} = 10\log_{10}\left(\frac{\bar{y}_i^2}{s_i^2}\right), \qquad \mathrm{SN}_{\text{nom,corr}} = 10\log_{10}\left(\frac{\max(\bar{y}_i^2 - s_i^2 / n_z, 10^{-30})}{s_i^2}\right), \tag{16.2}
# $$
#
# where $\mathrm{SN}_{\text{nom,corr}}$ subtracts $s_i^2 / n_z$ from $\bar{y}_i^2$ because $\mathbb{E}[\bar{y} _i^2] = \mu_i^2 + \sigma_i^2 / n_z$.
#
# ### Why $\mathrm{SN}_{\text{nom}}$ Confounds Location and Dispersion
#
# Applying a first-order Taylor expansion to $\ln y$ around $\mu_y > 0$ gives $\ln y \approx \ln \mu_y + (y - \mu_y)/\mu_y$, so $\operatorname{Var}(\ln y) \approx \sigma_y^2 / \mu_y^2$ and
#
# $$
# \mathrm{SN}_{\text{nom}} \approx 10\log_{10}\left(\frac{\mu_y^2}{\sigma_y^2}\right) = \frac{20}{\ln 10}\ln \mu_y - \frac{20}{\ln 10}\ln \sigma_y. \tag{16.3}
# $$
#
# Equation (16.3) exposes a fundamental statistical flaw noted by Box (1988) and Nair et al. (1992):
#
# - **Proportional-error validity condition:** Maximizing $\mathrm{SN}_{\text{nom}}$ isolates dispersion *only* when the physical error structure obeys a constant coefficient of variation $\sigma_y(\mathbf{x}) = \kappa(\mathbf{x})\mu_y(\mathbf{x})$, so that an adjustment factor shifting $\mu_y$ automatically scales $\sigma_y$ in lockstep (or equivalently when data are analysed via a linear model on $\ln y$ ).
# - **Additive-error confounding:** In dimensional machining, additive tolerances yield $\sigma_y(\mathbf{x})$ independent of $\mu_y(\mathbf{x})$. Under Eq. (16.3), any pure location factor that merely increases $\mu_y$ without altering $\sigma_y$ increases $\mathrm{SN}_{\text{nom}}$, tricking the analyst into declaring high-mean settings "more robust". Separating the location summary $\bar{y}_i$ from the log-dispersion summary $\ln s_i$ avoids this confounding completely.
#
# ### Combined-Array Response Model and Exact Transmitted Variance
#
# Rather than collapsing $n_z$ outer runs into noisy 3-df sample variances $s_i^2$ and discarding the individual noise coordinates $\mathbf{z}$, Welch et al. (1990) and Shoemaker, Tsui, and Wu (1991) model the joint response surface $y(\mathbf{x}, \mathbf{z})$ directly across all runs:
#
# $$
# y(\mathbf{x}, \mathbf{z}) = \beta_0 + \mathbf{b}^{\top}\mathbf{x} + \mathbf{x}^{\top}\mathbf{B}\mathbf{x} + \boldsymbol{\gamma}^{\top}\mathbf{z} + \mathbf{x}^{\top}\boldsymbol{\Delta}\mathbf{z} + \varepsilon, \qquad \varepsilon \sim (0, \sigma_\varepsilon^2), \tag{16.4}
# $$
#
# where $\mathbf{b} \in \mathbb{R}^{k_x}$ and symmetric $\mathbf{B} \in \mathbb{R}^{k_x \times k_x}$ capture control main effects, interactions, and curvature; $\boldsymbol{\gamma} \in \mathbb{R}^{k_z}$ captures noise main effects; and $\boldsymbol{\Delta} = [\delta_{ij}] \in \mathbb{R}^{k_x \times k_z}$ is the **control-by-noise interaction matrix**.
#
# During field service, $\mathbf{x}$ is held fixed by the process spec while $\mathbf{z}$ varies randomly from part to part with $\mathbb{E}[\mathbf{z}] = \mathbf{0}$ and $\operatorname{Cov}(\mathbf{z}) = \boldsymbol{\Sigma} _z = \operatorname{diag}(\sigma_{z_1}^2, \dots, \sigma_{z_{k_z}}^2)$, independent of intrinsic repeatability noise $\varepsilon$. Taking expectation and variance of Eq. (16.4) with respect to $(\mathbf{z}, \varepsilon)$ yields the **dual-response mean and transmitted-variance surfaces**:
#
# $$
# \mu_y(\mathbf{x}) = \mathbb{E}_{\mathbf{z}, \varepsilon}[y \mid \mathbf{x}] = \beta_0 + \mathbf{b}^{\top}\mathbf{x} + \mathbf{x}^{\top}\mathbf{B}\mathbf{x}, \tag{16.5}
# $$
#
# $$
# \operatorname{Var}_{\mathbf{z}, \varepsilon}(y \mid \mathbf{x}) = \sigma_\varepsilon^2 + (\boldsymbol{\gamma} + \boldsymbol{\Delta}^{\top}\mathbf{x})^{\top}\boldsymbol{\Sigma}_z (\boldsymbol{\gamma} + \boldsymbol{\Delta}^{\top}\mathbf{x}) = \sigma_\varepsilon^2 + \sum_{j=1}^{k_z} \left( \gamma_j + \sum_{i=1}^{k_x} \delta_{ij} x_i \right)^2 \sigma_{z_j}^2. \tag{16.6}
# $$
#
# Equation (16.6) explains the exact physical mechanism of robust design:
#
# 1. The partial derivative $\partial y / \partial z_j = \gamma_j + \sum_{i=1}^{k_x} \delta_{ij} x_i$ is the **local noise sensitivity slope** to environmental variable $z_j$.
# 2. If $\boldsymbol{\Delta} = \mathbf{0}$ (zero control-by-noise interactions), $\operatorname{Var}(y \mid \mathbf{x}) = \sigma_\varepsilon^2 + \sum_j \gamma_j^2 \sigma_{z_j}^2$ is strictly constant across all $\mathbf{x}$ — parameter design cannot reduce transmitted variance without an active $\mathbf{x} \times \mathbf{z}$ interaction (or curvature $\mathbf{B} \ne \mathbf{0}$ when $\mathbf{x}$ itself is subject to manufacturing tolerances, the nonlinear delta-method error-propagation regime $\operatorname{Var}(f(\mathbf{x})) \approx \nabla f(\mathbf{x})^{\top}\boldsymbol{\Sigma}_x \nabla f(\mathbf{x})$ ).
# 3. Once $\boldsymbol{\Delta}$ and $\mathbf{b}$ are estimated, Vining and Myers (1990) formulate robust design as constrained nonlinear programming:
#
# $$
# \min_{\mathbf{x} \in [-1, 1]^{k_x}} \widehat{\operatorname{Var}}(y \mid \mathbf{x}) \qquad \text{subject to} \qquad \hat{\mu}_y(\mathbf{x}) = T. \tag{16.7}
# $$
#
# Crucially, estimating Eq. (16.4) does *not* require a 32-run $2^3 \times 2^2$ crossed array (which wastes degrees of freedom estimating three- and four-factor interactions like $x_1 x_2 z_1 z_2$ ). Treating $(\mathbf{x}, \mathbf{z})$ jointly in a single 16-run $2^{5-1}_{\text{V}}$ **combined array** ( $I = x_1 x_2 x_3 z_1 z_2$ ) keeps every main effect and every two-factor interaction ( $\mathbf{x} \times \mathbf{x}$, $\mathbf{x} \times \mathbf{z}$, and $\mathbf{z} \times \mathbf{z}$ ) clear of one another at half the experimental cost.
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\mathbf{x} = (x_1, \dots, x_{k_x})^{\top}$ | Coded control-factor vector set by the engineer | Dimensionless, $x_i \in [-1, +1]$ |
# | $\mathbf{z} = (z_1, \dots, z_{k_z})^{\top}$ | Coded environmental / material noise-factor vector | Dimensionless, $\mathbb{E}[z_j] = 0$, $\operatorname{Var}(z_j) = \sigma_{z_j}^2$ |
# | $y$ | Measured quality characteristic (bore offset) | $\mu\text{m}$ |
# | $T$ | Engineering target value for mean response | $\mu\text{m}$ (here $50.0 \mu\text{m}$ ) |
# | $\mathrm{SN}_{\text{nom}}$ | Taguchi nominal-the-best signal-to-noise ratio | $\text{dB}$, $10\log_{10}(\bar{y}^2 / s^2)$ |
# | $\gamma_j$ | Baseline sensitivity slope to noise factor $z_j$ at $\mathbf{x} = \mathbf{0}$ | $\mu\text{m}$ per unit $z_j$ |
# | $\delta_{ij}$ | Control-by-noise interaction between $x_i$ and $z_j$ | $\mu\text{m}$ per unit $x_i z_j$ |
# | $\sigma_\varepsilon^2$ | Intrinsic repeatability variance at fixed $(\mathbf{x}, \mathbf{z})$ | $\mu\text{m}^2$ |
# | $\operatorname{Var}(y \mid \mathbf{x})$ | Total field-transmitted variance across random $\mathbf{z}$ and $\varepsilon$ | $\mu\text{m}^2$ |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Suppose the true CNC turning transfer function is $y = 50 + 3 x_1 + 1 x_2 + 2 z_1 - 1.5 z_2 + 2.5 x_1 z_1 - 1.8 x_3 z_2 + \varepsilon$ with $\sigma_{z_1} = \sigma_{z_2} = 1$ and $\sigma_\varepsilon^2 = 0.50 \mu\text{m}^2$:
#
# 1. **Factor classification:** Noise slopes are $\partial y / \partial z_1 = 2 + 2.5 x_1$ and $\partial y / \partial z_2 = -1.5 - 1.8 x_3$. Thus $x_3$ is a
#   **pure dispersion factor** (absent from $\mu_y = 50 + 3 x_1 + x_2$, active in $\partial y / \partial z_2$ ); $x_2$ is a
#   **pure adjustment factor** (shifts $\mu_y$ by $+1 \mu\text{m}$ per unit without touching either noise slope); and $x_1$ is a
#   **compromise factor** (shifts both $\mu_y$ and $\partial y / \partial z_1$ ).
# 2. **Corner comparison:** At aggressive speed and high coolant $\mathbf{x} = (+1, 0, +1)$, the noise slopes reinforce baseline sensitivities: $\partial y / \partial z_1 = 4.5$ and $\partial y / \partial z_2 = -3.3$, producing huge transmitted variance $\operatorname{Var}(y) = 0.50 + 4.5^2(1) + (-3.3)^2(1) = 0.50 + 20.25 + 10.89 = 31.64 \mu\text{m}^2$ ( $\text{SD} = 5.62 \mu\text{m}$ ). Flipping to $\mathbf{x} = (-1, 0, -1)$ cancels most of both slopes: $\partial y / \partial z_1 = -0.5$ and $\partial y / \partial z_2 = +0.3$, cutting transmitted variance 37-fold to $0.50 + (-0.5)^2 + 0.3^2 = 0.84 \mu\text{m}^2$ ( $\text{SD} = 0.92 \mu\text{m}$ ).
# 3. Continuous dual-response optimum for $T = 50.0 \mu\text{m}$: Exact slope cancellation occurs at $x_1^{\ast} = -2 / 2.5 = -0.80$ and $x_3^{\ast} = -1.5 / 1.8 = -5/6 \approx -0.8333$, both strictly inside $[-1, +1]$, eliminating $100\%$ of transmitted noise variance so $\operatorname{Var}(y \mid \mathbf{x}^{\ast}) = \sigma_\varepsilon^2 = 0.50 \mu\text{m}^2$. However, $x_1^{\ast} = -0.80$ pulls the mean down to $50 + 3(-0.80) + x_2 = 47.6 + x_2$. Even at maximum feed pressure $x_2 = +1.0$, $\mu_y$ reaches only $48.6 \mu\text{m}$; hitting $T = 50.0 \mu\text{m}$ with $x_2 \le +1$ therefore enforces $3 x_1 + x_2 = 0 \implies x_1 \ge -1/3$, binding at $(x_1, x_2, x_3) = (-1/3, +1, -5/6)$ where $\operatorname{Var}(y) = 0.50 + (2 - 2.5/3)^2 + 0 = 0.50 + (7/6)^2 = 1.861 \mu\text{m}^2$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before invoking `engdoe.robustdesign`, we verify three core building blocks from scratch in pure NumPy:
#
# 1. **Combinatorial orthogonality of Taguchi arrays:** An orthogonal array of strength $2$ requires every ordered pair of levels $(a, b)$ to occur an equal number of times across every pair of columns (combinatorial balance, which goes strictly beyond zero linear dot product on three-level columns).
# 2. **Combined-array OLS and transmitted-variance algebra:** Explicitly assembling $[ \mathbf{1}, \mathbf{X} _c, \mathbf{X} _{cc}, \mathbf{X} _n, \mathbf{X} _{cn} ]$ and evaluating Eq. (16.6).
# 3. **Analytical KKT / box-constrained dual-response optimization** of Eq. (16.7) on `robust_taguchi.csv`.
#
# > **Numerical Watch-Outs:**
# > - Zero dot product $\ne$ orthogonal array for 3-level columns: Two columns in $\{-1, 0, +1\}^n$ can satisfy $\mathbf{c} _1^{\top}\mathbf{c} _2 = 0$ while omitting level pairs and confounding pure quadratic effects $x_i^2$. True Taguchi `L9`, `L18`, and `L27` arrays enforce exact uniform frequency over all $s_1 \times s_2$ level pairs.
# > - **Log-of-zero and zero-variance outer rows:** In low-resolution gauges or deterministic sub-models, an outer row can yield $s_i = 0$, causing $\mathrm{SN}_{\text{nom}} = +\infty$ and $\ln s_i = -\infty$. The response-model variance formula Eq. (16.6) never divides by row-wise $s_i^2$ and remains smooth even when noise slopes cross zero.
# > - **Lab noise steps vs. field noise variance:** Coding laboratory noise chambers at $z_j = \pm 1$ corresponds to $\sigma_{z_j} = 1$ *only* if field standard deviation equals the half-span of the lab chambers. If the lab tests $\pm 2\sigma_{\text{field}}$ extremes ( $z_j = \pm 1$ represents two field standard deviations), you must pass `sigma_noise=0.5` into Eq. (16.6) so transmitted variance is not overstated fourfold.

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
# We first run Taguchi's classical inner-by-outer summary (`rd.inner_outer_analysis`) across the 8 inner control settings of `robust_taguchi.csv` and compare Box's separated $(\bar{y}, \ln s)$ effects against $\mathrm{SN}_{\text{nom}}$. We then inspect the 13-term combined-array model (`rm_lib`), solve the continuous dual-response target-mean optimization Eq. (16.7) for $T = 50.0 \mu\text{m}$, and verify how a 16-run $2^{5-1}_{\text{V}}$ combined array recovers the same interaction mechanics in half the runs.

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
# Examine how clearly the separated summaries and response model resolve what $\mathrm{SN}_{\text{nom}}$ obscures:
#
# - Why $\mathrm{SN}_{\text{nom}}$ misranks adjustment factor $x_2$: In the crossed-array table, inner run 3 ( $\mathbf{x} = (-1, +1, -1)$, $s = 0.63 \mu\text{m}$, $\bar{y} = 48.28 \mu\text{m}$ ) attains $\mathrm{SN}_{\text{nom}} = 37.67 \text{dB}$, beating inner run 1 ( $\mathbf{x} = (-1, -1, -1)$, $s = 0.56 \mu\text{m}$, $\bar{y} = 45.36 \mu\text{m}$, $\mathrm{SN}_{\text{nom}} = 38.18 \text{dB}$ is close, while overall $\Delta\mathrm{SN}(x_2) = +0.587 \text{dB}$ despite $\Delta\text{SD}(x_2) = +0.025 \mu\text{m}$ ). Because $x_2$ raises $\bar{y}$ by $+2.38 \mu\text{m}$ without shrinking $s$, Eq. (16.3) awards $x_2 = +1$ a positive $\mathrm{SN}$ bonus purely from $\ln \bar{y}$.
# - **Continuous compromise vs. discrete corners:** None of the 8 inner corners sits on the target $T = 50.0\text{ }\mu\text{m}$ with minimum variance: corners with $x_1 = -1$ have low variance ( $\text{SD} < 1.0\text{ }\mu\text{m}$ ) but under-shoot the target ( $\bar{y} \le 48.3\text{ }\mu\text{m}$ ), whereas corners with $x_1 = +1$ exceed $51.9\text{ }\mu\text{m}$ with massive noise scatter ( $\text{SD} = 4.7\text{--}7.1\text{ }\mu\text{m}$ ). Solving Eq. (16.7) over the continuous lathe controller dials $(x_1, x_2, x_3) = (-0.425, +0.995, -0.750)$, holding exact target mean $50.00\text{ }\mu\text{m}$ while cutting transmitted $\text{SD}$ to $1.49\text{ }\mu\text{m}$.
#
# ### Publication Visuals: Interaction Mechanism, Pareto Trade-Off, and Combined-Array Efficiency

# %%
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
axes[0].scatter(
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
axes[0].scatter([-cf_map["z1"] / cf_map["x1z1"]], [-cf_map["z2"] / cf_map["x3z2"]], s=52, marker="o", color="white", edgecolors=COLORS["ink"], lw=1.1, zorder=6, label="Unconstrained min SD")
cbar = fig.colorbar(cf_sd, ax=axes[0], shrink=0.84, pad=0.02)
cbar.set_label("Transmitted SD $\\hat{\\sigma}_y$ ($\\mu$m)", fontsize=8.8)
axes[0].set_xlabel("Coded spindle speed $x_1$")
axes[0].set_ylabel("Coded coolant flow $x_3$")
axes[0].legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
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
# - **Figure 1(a) (Tier 2 synthetic data + interaction physics):** Plots mean bore offset against coded noise levels $z_1$ (solid curves with $\pm 1 \text{SE}$ bars) and $z_2$ (dashed curves). Non-parallel lines prove the active $\mathbf{x} \times \mathbf{z}$ interactions: switching spindle speed from $x_1 = +1$ to $x_1 = -1$ flattens the humidity sensitivity slope from $+4.55 \mu\text{m}$ to $-0.41 \mu\text{m}$, while switching coolant flow from $x_3 = +1$ to $x_3 = -1$ flattens the alloy-lot slope from $-3.39 \mu\text{m}$ to $+0.28 \mu\text{m}$.
# - **Figure 1(b) (Tier 2 dual-response Pareto frontier):** Every pale blue point represents a feasible control setting in $[-1, 1]^3$ evaluated through Eqs. (16.5)–(16.6). All 8 discrete inner-array corners (coral circles) miss the $T = 50.0\text{ }\mu\text{m}$ dashed specification line; the indigo curve traces the continuous constrained optimum Eq. (16.7), pinning the crimson star at $(50.00\text{ }\mu\text{m}, 1.49\text{ }\mu\text{m})$.
# - **Figure 2(a) (Tier 2 transmitted-dispersion contour map):** Maps $\hat{\sigma} _y(x_1, x_3)$ across spindle speed and coolant flow. The white circle at $(-0.888, -0.773)$ marks complete slope cancellation ( $\hat{\sigma} _y = \hat{\sigma} _\varepsilon = 0.88\text{ }\mu\text{m}$ ), but lies left of the dashed $x_2 = +1$ reachability boundary for $\hat{\mu}_y = 50.0\text{ }\mu\text{m}$. The constrained star sits directly on that dashed boundary at $x_1 = -0.425, x_3 = -0.750$, proving why adjustment authority ( $x_2 \in [-1, +1]$ ) limits how close the process can get to zero transmitted noise.
# - **Figure 2(b) (Tier 2 experimental efficiency benchmark):** Compares parameter estimates and 95% confidence intervals between the full 32-run crossed array and its 16-run $2^{5-1}_{\text{V}}$ combined-array half-fraction ( $I = x_1 x_2 x_3 z_1 z_2$ ). Every main effect and active control-by-noise interaction (`x1z1`, `x3z2`) agrees within uncertainty at half the run budget (the 16-run design has $16 - 13 = 3$ residual degrees of freedom, hence wider $t_{0.975, 3} = 3.18$ intervals until negligible $\mathbf{x} \times \mathbf{x}$ terms are pooled).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | Selecting an adjustment factor to "improve robustness" via $\mathrm{SN}_{\text{nom}}$ | Additive noise structure ( $\sigma_y$ independent of $\mu_y$ ) causes $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y}^2/s^2)$ to reward higher $\bar{y}$ | Always plot and model $\bar{y}$ and $\ln s$ separately (Box 1988), or fit the combined-array response model and compute $\operatorname{Var}(y \mid \mathbf{x})$ directly |
# | **No control setting reduces field variance** | All control-by-noise interactions $\delta_{ij} \approx 0$ and surface gradient $\nabla_{\mathbf{x}} y$ is constant | Check t-statistics on all $x_i z_j$ columns; if none are active, parameter design is exhausted and tolerance tightening ( $\sigma_{z_j} \downarrow$ ) is required |
# | Aliasing $\mathbf{x} \times \mathbf{z}$ with $\mathbf{x} \times \mathbf{x}$ in small arrays | Using a Resolution III or low-resolution combined fraction where $x_1 z_1 = x_2 x_3$ | Choose combined arrays of Resolution V (or mixed-resolution designs prioritizing clear $\mathbf{x} \times \mathbf{z}$ interactions; Shoemaker et al. 1991) |
# | Extrapolating adjustment factor $x_{\text{adj}}$ outside safe operating bounds | Target $T$ requires larger mean shift than $x_{\text{adj}} \in [-1, +1]$ provides at the zero-slope point | Solve constrained dual-response problem Eq. (16.7) inside $[-1, 1]^{k_x}$ (as in Figure 2a) or widen physical bounds on $x_{\text{adj}}$ followed by confirmation runs |
#
# ### Key Takeaways
#
# - Robust parameter design purposely excites uncontrollable field noise variables $\mathbf{z}$ inside a controlled experiment to discover control settings $\mathbf{x}$ that flatten $\partial y / \partial \mathbf{z}$.
# - Taguchi's $\mathrm{SN}_{\text{nom}}$ ratio implicitly assumes $\sigma_y \propto \mu_y$; when error is additive, it confounds location shifts with variance reduction.
# - The combined-array response model $y(\mathbf{x}, \mathbf{z})$ unifies Taguchi's objective with classical factorial algebra: control-by-noise interactions $\boldsymbol{\Delta}$ govern transmitted variance $\sigma_\varepsilon^2 + \sum_j (\gamma_j + \sum_i \delta_{ij} x_i)^2 \sigma_{z_j}^2$, often requiring half as many runs as a crossed array.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Suppose a combined-array fit yields significant main effects for $x_1, x_2, z_1, z_2$, a large $x_1 x_2$ control interaction, and zero $x_i z_j$ interactions. Can you make the product more robust to $z_1$ and $z_2$ by changing $(x_1, x_2)$?</strong></summary>
#
# No. Under Eq. (16.6), the transmitted variance from external noise $\mathbf{z}$ depends only on $\gamma_j + \sum_i \delta_{ij} x_i$. A control-by-control interaction $x_1 x_2$ curves the mean surface $\mu_y(\mathbf{x})$ (which only affects variance transmitted from *internal tolerances on $x_1, x_2$ themselves* via $\nabla_{\mathbf{x}} \mu_y$ ), leaving sensitivity to external $z_1, z_2$ unchanged at $\gamma_1^2 \sigma_{z_1}^2 + \gamma_2^2 \sigma_{z_2}^2$.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: In what physical measurement regime is maximizing $\mathrm{SN} _{\text{nom}} = 10\log_{10}(\bar{y}^2 / s^2)$ genuinely equivalent to minimizing dispersion independently of the mean?</strong></summary>
#
# When the response is strictly positive and variability scales multiplicatively with the signal mean, $y = \mu(\mathbf{x}) \cdot \eta(\mathbf{x}, \mathbf{z})$ with $\operatorname{SD}(y \mid \mathbf{x}) = \kappa(\mathbf{x}) \mu(\mathbf{x})$ (for example, gain-scaled electronic amplifiers or concentration-proportional analytical assays). Then $\bar{y}^2 / s^2$ estimates $1 / \kappa(\mathbf{x})^2$, and an adjustment factor that scales $\mu$ leaves $\kappa(\mathbf{x})$ invariant. Even then, fitting a linear model directly to $\ln y$ achieves the same decoupling with exact normal-theory inference.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: Why does a 16-run $2^{5-1}_{\text{V}}$ combined array outperform a 16-run crossed array built from a $2^{3-1}_{\text{III}}$ inner array (4 runs) crossed with a $2^2$ outer array (4 runs)?</strong></summary>
#
# In the $4 \times 4 = 16$ run crossed array, the inner $2^{3-1}_{\text{III}}$ array aliases control main effects with control two-factor interactions ( $x_1 = x_2 x_3$ ), while spending degrees of freedom on three-factor terms like $x_1 z_1 z_2$. By contrast, the 16-run $2^{5-1}_{\text{V}}$ combined array ( $I = x_1 x_2 x_3 z_1 z_2$ ) aliases main effects only with 4-factor interactions and keeps all $\binom{5}{2} = 10$ two-factor interactions ( $\mathbf{x}\times\mathbf{x}$, $\mathbf{x}\times\mathbf{z}$, and $\mathbf{z}\times\mathbf{z}$ ) completely unaliased with main effects and with each other.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Work through the three exercises below and check your derivations and assertions against the [Worked Solutions](../solutions/16_solutions.ipynb).
#
# 1. [Verify] Constrained robust setting over the discrete and continuous domains ( $\mu_y \ge 52.0\text{ }\mu\text{m}$ ): Using the combined-array fit on `robust_taguchi.csv` with $\sigma_{z_1} = \sigma_{z_2} = 1$, find (a) the best corner among the 8 discrete `fa.full_factorial(3)` control settings satisfying $\hat{\mu}_y(\mathbf{x}) \ge 52.0\text{ }\mu\text{m}$, and (b) the continuous optimum over $\mathbf{x} \in [-1, 1]^3$ satisfying $\hat{\mu}_y(\mathbf{x}) \ge 52.0\text{ }\mu\text{m}$. Verify that the best discrete corner is $(+1, -1, -1)$ (or $(+1, +1, -1)$ ) with transmitted variance $> 20\text{ }\mu\text{m}^2$, whereas allowing continuous spindle speed $x_1 \in [-1, 1]$ with $x_2 = +1$ lowers transmitted variance by more than $60\%$ below $9.0\text{ }\mu\text{m}^2$ at $\hat{\mu}_y = 52.0\text{ }\mu\text{m}$.
# 2. [Diagnose] Rank discordance between Taguchi's $\mathrm{SN}_{\text{nom}}$ and true transmitted variance: Compute both $\mathrm{SN}_{\text{nom}}$ (and $\mathrm{SN}_{\text{nom,corr}}$ ) across the 8 inner-array rows of `robust_taguchi.csv` and the model-based transmitted variance $\widehat{\operatorname{Var}}(y \mid \mathbf{x})$ at those 8 corners. Rank the 8 runs from best (`1`) to worst (`8`) under each metric, verify that at least two pairs of runs invert rank because higher $\bar{y}$ inflates $\mathrm{SN}_{\text{nom}}$, and prove by synthetic scaling ( $y \leftarrow y + C$ for shift $C = +50 \mu\text{m}$ ) that $\widehat{\operatorname{Var}}(y \mid \mathbf{x})$ is strictly shift-invariant to $10^{-12}$ while $\mathrm{SN}_{\text{nom}}$ changes by more than $4 \text{dB}$.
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
