# %% [markdown]
# # 00 · Why Design? Randomisation, Replication, and the One-Factor-at-a-Time Trap
#
# Every industrial experiment asks a quantitative question of a physical process under noise,
# drift, and finite experimental budget. Before an engineer selects factor setpoints, the
# design matrix fixes whether effects can be separated from ambient trends, whether uncertainty
# can be measured honestly, and whether synergistic interactions will be detected or missed.
# This opening chapter establishes the three foundational pillars of statistical experimental
# design — randomisation, genuine replication, and orthogonal factorial arrangement — and
# contrasts them mathematically and computationally against sequential execution and
# one-factor-at-a-time experimentation.
#
# **Prerequisites:** Elementary probability and linear algebra (sample means, variances,
# Student $t$ statistics, and matrix inner products).
#
# **Estimated time:** 75 min.

# %%
from engdoe import factorial as fa, models

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive and verify by simulation** why randomising run execution order removes
#    systematic bias $\mathbb{E}[\hat{\Delta}_{\text{seq}}]$ induced by unobserved temporal
#    process drift while converting deterministic drift into bounded sampling variance.
# 2. **Distinguish genuine process replication from repeat measurement** and compute
#    model-independent pure-error variance $s_{\text{pe}}^2$ on
#    $\nu_{\text{pe}} = \sum_{i=1}^{m}(r_i - 1)$ degrees of freedom to form valid Student $t$
#    tests on factorial contrasts.
# 3. **Prove the multi-factor hidden-replication efficiency gain** of orthogonal $2^k$
#    factorial designs ( $k$ fold lower variance ) over equal-budget one-factor-at-a-time
#    (OFAT) campaigns, and explain algebraically why OFAT cannot detect two-factor
#    interactions and conflates conditional slopes with global main effects.
# 4. **Represent an experimental design as a pre-data model matrix**
#    $\mathbf{M} \in \{-1, +1\}^{N \times p}$ whose Gram matrix
#    $\mathbf{M}^{\mathsf{T}}\mathbf{M} = N\mathbf{I}_p$ determines estimator variance and
#    statistical independence before any physical measurements are collected.
#
# ### Engineering Context
#
# Consider a pilot-scale batch catalytic reactor producing a specialty ester. Three practical
# realities govern every experimental campaign on such a unit:
#
# - **Unobserved temporal drift:** Cooling-water temperature, feed moisture, and detector
#   baseline drift continuously over a shift. Running Catalyst A in the morning and Catalyst B
#   in the afternoon aliases diurnal drift directly with the catalyst comparison.
# - **Costly physical setups:** Charging, purging, ramping, and assaying an autoclave consumes
#   hours of labour and feedstock. An unreplicated $2^3$ factorial of 8 runs estimates 1 mean
#   and 7 effects, leaving zero error degrees of freedom unless runs are genuinely replicated.
# - **Coupled reaction kinetics and transport:** Activation energy changes when switching
#   catalyst formulations, and mass-transfer limitations depend simultaneously on temperature
#   and agitation rate. Varying one variable while holding all others at a nominal baseline
#   probes orthogonal coordinate axes through a single point and leaves off-axis interaction
#   quadrants completely unexplored.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Coded and Natural Process Variables
#
# Engineering factors carry disparate physical units and orders of magnitude — such as reactor
# temperature $u_1 \in [160, 200]~^\circ\text{C}$, residence time $u_2 \in [30, 90]\text{ min}$,
# and catalyst concentration $u_3 \in [1.0, 3.0]\text{ wt\%}$. To place all variables on a
# dimensionless, scale-invariant footing, each continuous natural variable $u_j$ is mapped
# linearly to a coded variable $x_j \in [-1, +1]$ via its centre value $u_{j,0}$ and half-span
# $\Delta u_j$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \qquad u_{j,0} = \frac{u_{j,\text{high}} + u_{j,\text{low}}}{2}, \qquad \Delta u_j = \frac{u_{j,\text{high}} - u_{j,\text{low}}}{2} \tag{0.1}
# $$
#
# For a two-level qualitative factor such as Catalyst Type A versus Type B, we assign
# $x_j = -1$ and $x_j = +1$ directly. Under coding (0.1), every design column has zero mean
# and unit magnitude at the corners, eliminating artificial numerical ill-conditioning caused
# by arbitrary unit choices such as Pascals versus megapascals.
#
# ### Response Model, Half-Effects, and Full Factorial Effects
#
# When $N$ experimental runs are executed at chronological time slots $\pi(1), \dots, \pi(N)$
# in the presence of an unknown deterministic temporal drift $g(t)$ and independent random
# experimental error $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, the observed response
# $y_i$ for a two-level system with main effects and two-factor interactions obeys
#
# $$
# y_i = \mu + \sum_{j=1}^{k} \beta_j x_{ij} + \sum_{1 \le j < \ell \le k} \beta_{j\ell} x_{ij} x_{i\ell} + g(t_{\pi(i)}) + \varepsilon_i, \qquad i = 1, \dots, N \tag{0.2}
# $$
#
# Here $\beta_j$ is the regression coefficient, also termed the **half-effect**, representing
# the response change per unit coded step $\Delta x_j = 1$ from the centre $x_j = 0$ to the
# high corner $x_j = +1$.
# In Design of Experiments convention, the **full factorial effect**
# $\tau_j$ is defined as the average response change across the entire operating span from
# $x_j = -1$ to $x_j = +1$, a coded span of $\Delta x_j = 2$, so $\tau_j = 2\beta_j$ and
# similarly $\tau_{j\ell} = 2\beta_{j\ell}$ for every interaction term.
#
# ### Sequential Bias versus Randomisation Unbiasedness
#
# Suppose we compare two treatments A and B using $n$ runs each across $2n$ chronological
# slots $t_1 < t_2 < \dots < t_{2n}$. Let $\hat{\Delta} = \bar{y} _B - \bar{y} _A$ estimate the
# true treatment difference $\tau_B - \tau_A$. Under a sequential schedule where all $n$ runs
# of A occupy morning slots $1, \dots, n$ and all $n$ runs of B occupy afternoon slots
# $n+1, \dots, 2n$, taking the expectation over random measurement error $\varepsilon$ yields
# a deterministic bias equal to the afternoon-minus-morning drift difference. Conversely, if
# run order $\pi$ is drawn uniformly at random from all permutations of $\{1, \dots, 2n\}$,
# every run is equally likely to visit every time slot, so
# $\mathbb{E} _{\pi}[g(t_{\pi(i)})] = \bar{g} = \frac{1}{2n}\sum_{s=1}^{2n} g(t_s)$
# identically for both treatments:
#
# $$
# \mathbb{E}_{\varepsilon}[\hat{\Delta}_{\text{seq}}] = (\tau_B - \tau_A) + \frac{1}{n}\sum_{s=n+1}^{2n} g(t_s) - \frac{1}{n}\sum_{s=1}^{n} g(t_s), \qquad \mathbb{E}_{\pi,\varepsilon}[\hat{\Delta}_{\text{rand}}] = \tau_B - \tau_A \tag{0.3}
# $$
#
# To see equation (0.3) work without abstract summation indices, trace a concrete four-slot
# reactor warmup where the unobserved background drift rises linearly across chronological
# slots $s \in \{1, 2, 3, 4\}$ as $\mathbf{g} = [0, 1, 2, 3]\text{ \%}$, while Catalysts A and B
# are truly identical ( $\tau_B - \tau_A = 0$ ) and random assay noise is absent
# ( $\varepsilon_s = 0$ ):
#
# - **Sequential convenience order (`A, A, B, B`):** Catalyst A always occupies the cool early
#   slots $\{1, 2\}$ with mean $\bar{y} _A = (0 + 1)/2 = 0.5\text{ \%}$, whereas Catalyst B
#   always occupies the warm late slots $\{3, 4\}$ with mean $\bar{y} _B = (2 + 3)/2 = 2.5\text{ \%}$.
#   The apparent catalyst effect locks in a permanent deterministic bias of
#   $\hat{\Delta} _{\text{seq}} = 2.5 - 0.5 = +2.0\text{ \%}$.
# - **Complete randomisation:** Drawing the run sequence uniformly across all $\binom{4}{2} = 6$
#   balanced schedules assigns equal probability $1/6$ to every arrangement of two A runs and two B runs:
#
# | Randomised Run Order | Slots Assigned to A | Slots Assigned to B | $\bar{y} _A$ (%) | $\bar{y} _B$ (%) | Apparent Difference $\hat{\Delta} = \bar{y} _B - \bar{y} _A$ (%) |
# | :---: | :---: | :---: | :---: | :---: | :---: |
# | `A, A, B, B` | $1, 2$ | $3, 4$ | $0.5$ | $2.5$ | $+2.0$ |
# | `A, B, A, B` | $1, 3$ | $2, 4$ | $1.0$ | $2.0$ | $+1.0$ |
# | `A, B, B, A` | $1, 4$ | $2, 3$ | $1.5$ | $1.5$ | $0.0$ |
# | `B, A, A, B` | $2, 3$ | $1, 4$ | $1.5$ | $1.5$ | $0.0$ |
# | `B, A, B, A` | $2, 4$ | $1, 3$ | $2.0$ | $1.0$ | $-1.0$ |
# | `B, B, A, A` | $3, 4$ | $1, 2$ | $2.5$ | $0.5$ | $-2.0$ |
#
# Averaging across all six equiprobable schedules cancels the drift identically:
# $\mathbb{E} _{\pi}[\hat{\Delta} _{\text{rand}}] = (+2.0 + 1.0 + 0.0 + 0.0 - 1.0 - 2.0) / 6 = 0.0\text{ \%}$.
# Randomisation acts as physical insurance against nuisance trends that were neither anticipated
# nor measured: it guarantees exact unbiasedness regardless of whether $g(t)$ is linear,
# periodic, or step-like, converting deterministic drift bias into symmetric, quantifiable
# sampling scatter around zero.
#
# ### Factorial Contrast Variance versus One-Factor-at-a-Time Efficiency
#
# Why do two-level factorial designs decouple multiple process variables without losing precision?
# Before stating the general matrix identity, write out the expanded $4 \times 4$ model matrix
# $\mathbf{M} = [\mathbf{1}, \mathbf{x} _A, \mathbf{x} _C, \mathbf{x} _A \mathbf{x} _C]$ for a
# four-run $2^2$ experiment in standard corner order
# $(x_A, x_C) \in \{(-1,-1), (+1,-1), (-1,+1), (+1,+1)\}$:
#
# $$
# \mathbf{M} = \begin{bmatrix} +1 & -1 & -1 & +1 \\ +1 & +1 & -1 & -1 \\ +1 & -1 & +1 & -1 \\ +1 & +1 & +1 & +1 \end{bmatrix}, \qquad \mathbf{M}^{\mathsf{T}}\mathbf{M} = \begin{bmatrix} 4 & 0 & 0 & 0 \\ 0 & 4 & 0 & 0 \\ 0 & 0 & 4 & 0 \\ 0 & 0 & 0 & 4 \end{bmatrix} = 4\mathbf{I}_4
# $$
#
# Inspect any pair of distinct columns in $\mathbf{M}$ by eye — for instance, temperature
# $\mathbf{x} _A = [-1, +1, -1, +1]^{\mathsf{T}}$ against catalyst
# $\mathbf{x} _C = [-1, -1, +1, +1]^{\mathsf{T}}$, or $\mathbf{x} _A$ against the interaction
# product $\mathbf{x} _A \mathbf{x} _C = [+1, -1, -1, +1]^{\mathsf{T}}$. Every pair has
# **two rows with matching signs** (contributing $(+1) + (+1) = +2$ to their inner product) and
# **two rows with opposite signs** (contributing $(-1) + (-1) = -2$ ), so every off-diagonal dot
# product cancels to $0$. Physically, this balance means that when we compare the two high $A$
# runs against the two low $A$ runs, Catalyst $C$ appears once at $-1$ and once at $+1$ inside
# *both* averages, so $C$'s main effect cancels out of $A$'s contrast automatically.
#
# More generally, let $\mathbf{M} \in \{-1, +1\}^{N \times p}$ denote the orthogonal model matrix
# of an $N$ run $2^k$ design ( where $N = 2^k$ for a single replicate, or $N = r 2^k$ for $r$
# replicates ). Every non-intercept column $\mathbf{m} _j$ contains $N/2$ entries equal to $+1$
# and $N/2$ entries equal to $-1$, and satisfies $\mathbf{M}^{\mathsf{T}}\mathbf{M} = N\mathbf{I} _p$.
# Assuming drift has been neutralised, the full factorial effect estimator is the difference
# between the high-level average and low-level average across all $N$ runs:
#
# $$
# \hat{\tau}_j = \bar{y}_{j+} - \bar{y}_{j-} = \frac{2}{N}\mathbf{m}_j^{\mathsf{T}}\mathbf{y}, \qquad \operatorname{Var}(\hat{\tau}_j) = \frac{\sigma^2}{N/2} + \frac{\sigma^2}{N/2} = \frac{4\sigma^2}{N} \tag{0.4}
# $$
#
# Compare equation (0.4) against a one-factor-at-a-time campaign studying $k$ factors. If an
# engineer demands $N/k$ runs per level in $k$ separate two-arm factor comparisons, each
# two-arm difference has variance $2\sigma^2 / (N/k) = 2k\sigma^2 / N$ while consuming $2N$
# total runs — twice the experimental budget for $k/2$ times worse variance. Under a strictly
# equal total budget of $N$ runs partitioned across $k$ separate balanced two-level tests
# ( $N/k$ runs per factor, or $N/(2k)$ runs at $x_j = -1$ and $N/(2k)$ runs at $x_j = +1$ ),
# the variance ratio is exactly $k$:
#
# $$
# \operatorname{Var}(\hat{\tau}_{j,\text{OFAT}}) = \frac{\sigma^2}{N/(2k)} + \frac{\sigma^2}{N/(2k)} = \frac{4k\sigma^2}{N} = k \operatorname{Var}(\hat{\tau}_j) \tag{0.5}
# $$
#
# What if a frugal OFAT experimenter avoids repeating the low setting for every factor and
# instead runs a **shared-baseline OFAT** campaign — comparing one common baseline corner
# $\mathbf{x} _0 = (-1, -1, \dots, -1)$ against $k$ single-factor perturbation groups where only
# factor $j$ is stepped to $+1$? Splitting the fixed $N$ run budget equally across these
# $(k + 1)$ experimental groups allocates $n_g = N / (k + 1)$ independent runs to the baseline
# mean $\bar{y} _0$ and $n_g = N / (k + 1)$ runs to each perturbed group mean $\bar{y} _j$.
# Because $\bar{y} _j$ and $\bar{y} _0$ come from disjoint batches, each carries variance
# $\sigma^2 / [N / (k + 1)] = (k + 1)\sigma^2 / N$, giving the three-line derivation of the
# shared-baseline variance law:
#
# $$
# \hat{\tau}_{j,\text{shared}} = \bar{y}_j - \bar{y}_0 \implies \operatorname{Var}(\hat{\tau}_{j,\text{shared}}) = \operatorname{Var}(\bar{y}_j) + \operatorname{Var}(\bar{y}_0) = \frac{2(k + 1)\sigma^2}{N} = \frac{k + 1}{2}\operatorname{Var}(\hat{\tau}_j) \tag{0.5b}
# $$
#
# Rescaling by $N / \sigma^2$ yields $N\operatorname{Var}(\hat{\tau} _{j,\text{shared}}) / \sigma^2 = 2k + 2$
# (the coral dashed line in Figure 2b), which improves upon disconnected balanced OFAT ( $4k$ )
# by reusing the baseline runs yet still degrades linearly with $k$ (reaching $16$ versus $4$ at
# $k = 7$ factors) and correlates every effect estimate through the shared random error in
# $\bar{y} _0$. Because every corner of the $2^k$ hypercube simultaneously serves as a $+1$ or
# $-1$ observation for every factor, the orthogonal factorial achieves **hidden replication** on
# every main effect while additionally estimating interactions at zero extra run cost.
#
# ### Pure Error Degrees of Freedom from Genuine Replication
#
# In a single unreplicated $2^k$ factorial ( $N = 2^k$ ), fitting all $p = 2^k$ orthogonal
# columns — intercept, main effects, and all interactions up to order $k$ — interpolates the
# data with $N - p = 0$ residual degrees of freedom. Model-independent estimation of
# $\sigma^2$ requires executing $r_i \ge 2$ genuine independent process replicates at $m$
# distinct factor settings ( $N = \sum_{i=1}^{m} r_i$ ), yielding the pooled pure-error
# variance
#
# $$
# s_{\text{pe}}^2 = \frac{1}{\nu_{\text{pe}}} \sum_{i=1}^{m} \sum_{\ell=1}^{r_i} (y_{i\ell} - \bar{y}_{i\cdot})^2, \qquad \nu_{\text{pe}} = \sum_{i=1}^{m} (r_i - 1) \tag{0.6}
# $$
#
# Substituting $s_{\text{pe}}^2$ for $\sigma^2$ in equation (0.4) yields the standard error
# $\operatorname{SE}(\hat{\tau} _j) = 2\sqrt{s_{\text{pe}}^2 / N}$ and exact Student $t$
# statistics $t_j = \hat{\tau} _j / \operatorname{SE}(\hat{\tau} _j)$ on $\nu_{\text{pe}}$
# degrees of freedom.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u_j, u_{j,0}, \Delta u_j$ | Natural factor setting, centre midpoint, and half-span of factor $j$ | Physical process units (e.g., deg C, min, wt%) |
# | $x_j$ | Dimensionless coded factor level $(u_j - u_{j,0}) / \Delta u_j$ | Dimensionless, $[-1, +1]$ at factorial corners |
# | $N, k, r_i$ | Total run count, number of factors, and replicate count at setting $i$ | Positive integers |
# | $\mathbf{M}$ | Expanded factorial model matrix including intercept and interaction columns | Dimensionless, $\{-1, +1\}^{N \times p}$ |
# | $\beta_j, \beta_{j\ell}$ | Regression half-effects for unit coded step $\Delta x = 1$ | Response units (e.g., % yield) |
# | $\tau_j, \tau_{j\ell}$ | Full factorial effects across $[-1, +1]$, satisfying $\tau = 2\beta$ | Response units (e.g., % yield) |
# | $g(t), \varepsilon_i$ | Unobserved deterministic temporal drift and zero-mean random noise | Response units; $\operatorname{Var}(\varepsilon_i) = \sigma^2$ |
# | $s_{\text{pe}}^2, \nu_{\text{pe}}$ | Pooled pure-error sample variance and pure-error degrees of freedom | Squared response units; integer $\nu_{\text{pe}} \ge 1$ |
#
# ### Worked Arithmetic Example
#
# Before writing code, verify the contrast and interaction algebra by hand on a four-run $2^2$
# reactor experiment varying Temperature $A$ ( $u_1 \in \{160, 200\}~^\circ\text{C}$, so
# $u_{1,0} = 180~^\circ\text{C}$ and $\Delta u_1 = 20~^\circ\text{C}$ ) and Catalyst $C$
# ( $x_C \in \{-1, +1\}$ ). Suppose the four corner runs in standard order
# $(x_A, x_C) \in \{(-1,-1), (+1,-1), (-1,+1), (+1,+1)\}$ yield
# $y = [62, 66, 54, 74]^{\mathsf{T}}\text{ \%}$.
#
# 1. **Grand mean:**
#    $\hat{\mu} = (62 + 66 + 54 + 74) / 4 = 64.0\text{ \%}$.
# 2. **Conditional temperature effects:**
#    At Catalyst $C = -1$, raising temperature from $160~^\circ\text{C}$ to
#    $200~^\circ\text{C}$ changes yield by $66 - 62 = +4.0\text{ \%}$. At Catalyst $C = +1$,
#    the same temperature increase raises yield by $74 - 54 = +20.0\text{ \%}$.
# 3. **Main effect and half-effect of Factor A:**
#    Averaging the two conditional effects gives
#    $\hat{\tau}_A = \frac{1}{2}(4.0 + 20.0) = +12.0\text{ \%}$, corresponding to a regression
#    half-effect $\hat{\beta} _A = \hat{\tau} _A / 2 = +6.0\text{ \%}$.
# 4. **Two-factor interaction AC:**
#    Half the difference between the conditional temperature effects across catalyst levels
#    gives $\hat{\tau}_{AC} = \frac{1}{2}(20.0 - 4.0) = +8.0\text{ \%}$, with half-effect
#    $\hat{\beta}_{AC} = +4.0\text{ \%}$. Notice that an OFAT scan along $x_A \in [-1, +1]$
#    with $x_C$ fixed at $0$ measures a slope of $+6.0\text{ \%}$ per unit coded temperature
#    ( full span $\Delta y = +12.0\text{ \%}$ ), matching $\hat{\beta}_A$ on average while
#    remaining completely blind to the $+8.0\text{ \%}$ $AC$ interaction that causes the true
#    temperature response to swing from $+4.0\text{ \%}$ at $C = -1$ to $+20.0\text{ \%}$ at
#    $C = +1$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# An orthogonal $2^k$ analysis reduces to three transparent matrix operations: (1) constructing
# the $2^k \times k$ coded design matrix $\mathbf{X}$ in Yates standard order where column $j$
# alternates sign every $2^j$ rows; (2) forming interaction columns as elementwise products of
# base columns to assemble $\mathbf{M}$; and (3) projecting the response vector $\mathbf{y}$
# onto $\mathbf{M}$ via $\mathbf{c} = \mathbf{M}^{\mathsf{T}}\mathbf{y}$, which avoids matrix
# inversion altogether because $\mathbf{M}^{\mathsf{T}}\mathbf{M} = N\mathbf{I}_p$ is diagonal.
# Below we implement these operations and pooled replication inference in pure NumPy and verify
# them against `engdoe.factorial`.

# %%
import itertools


def scratch_2k_analysis(k: int, y_reps: np.ndarray) -> dict:
    """Pure-NumPy 2^k standard-order matrix, orthogonal contrast effects, and pure-error t statistics."""
    n_cells, r = y_reps.shape
    assert n_cells == 2**k, "Row count of y_reps must equal 2^k"
    # 1. Standard-order base design X: column j alternates -1/+1 in blocks of length 2^j
    X = np.column_stack([np.tile(np.repeat([-1.0, 1.0], 2**j), 2 ** (k - j - 1)) for j in range(k)])
    # 2. Full model matrix M = [I, A, B, C, AB, AC, BC, ABC, ...]
    cols, names = [np.ones(n_cells)], ["I"]
    for order in range(1, k + 1):
        for combo in itertools.combinations(range(k), order):
            cols.append(np.prod(X[:, list(combo)], axis=1))
            names.append("".join(chr(65 + j) for j in combo))
    M = np.column_stack(cols)
    # 3. Orthogonal projection of cell means and pooled within-cell pure-error variance
    ybar = y_reps.mean(axis=1)
    coef = (M.T @ ybar) / n_cells
    eff = 2.0 * coef
    eff[0] = coef[0]
    s2_pe = float(np.mean(y_reps.var(axis=1, ddof=1)))
    df_pe = n_cells * (r - 1)
    se_eff = 2.0 * np.sqrt(s2_pe / (n_cells * r))
    se_vec = np.full(len(eff), se_eff)
    se_vec[0] = se_eff / 2.0
    return {"X": X, "M": M, "names": names, "coef": coef, "effects": eff, "s2": s2_pe, "df": df_pe, "t": eff / se_vec}


bhh = models.bhh_pilot_plant()
Y_demo = np.column_stack([bhh["y"] + R(rep + 10).normal(0.0, 2.5, 8) for rep in range(2)])
scratch = scratch_2k_analysis(3, Y_demo)
ref = fa.replicated_effects(bhh["X"], Y_demo)

assert np.array_equal(scratch["X"].astype(int), fa.full_factorial(3))
assert np.allclose(scratch["M"].T @ scratch["M"], 8.0 * np.eye(8), atol=1e-12)
assert np.allclose(scratch["effects"], ref["effects"], rtol=1e-12, atol=1e-12)
assert np.allclose(scratch["t"], ref["t"], rtol=1e-12, atol=1e-12)
print(f"Gram matrix M^T M == 8 I_8 verified; pooled s^2 = {scratch['s2']:.4f} on {scratch['df']} pure-error df.")
print(f"Max |scratch - engdoe| effect discrepancy: {np.max(np.abs(scratch['effects'] - ref['effects'])):.2e}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Half-effect versus full-effect scaling mismatch:**
# >   Ordinary least-squares regression on $\{-1, +1\}$ columns returns half-effects
# >   $\hat{\beta} _j = (\bar{y} _{j+} - \bar{y} _{j-}) / 2$, whereas factorial contrast tables
# >   report full effects $\hat{\tau} _j = 2\hat{\beta} _j$. Comparing an OFAT finite-difference
# >   slope $(y(+1) - y(-1))/2$ directly against $\hat{\tau}_j$ without accounting for the
# >   factor of $2$ produces a spurious two-fold discrepancy even when interactions are absent.
# >   Always align quantities in the same convention before comparing estimators.
# > - **Pseudo-replication versus genuine process replication:**
# >   Drawing three analytical aliquots from the same reactor batch measures analytical assay
# >   repeatability $\sigma_{\text{assay}}^2$, not batch-to-batch process variance
# >   $\sigma_{\text{batch}}^2 + \sigma_{\text{assay}}^2$. Substituting repeat-assay variance
# >   into equation (0.6) severely underestimates $\operatorname{SE}(\hat{\tau}_j)$ and
# >   inflates false-positive $t$ ratios.
# > - **Unblocked randomisation under severe drift:**
# >   While randomisation guarantees $\mathbb{E}[\hat{\Delta} _{\text{rand}}] = \tau_B - \tau_A$,
# >   large deterministic drift increases the total sampling variance of
# >   $\hat{\Delta}_{\text{rand}}$. When a predictable drift source such as shift, day, or
# >   feedstock lot is known beforehand, pair randomisation *within* orthogonal blocks
# >   (Chapter 03) rather than relying on unrestricted randomisation alone.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Randomisation Against Diurnal Drift and Replication for Pure Error
#
# We first simulate $2{,}000$ shifts of a 16-run comparison between two identical catalyst
# lots ( $\tau_B - \tau_A = 0\text{ \%}$ ) in a reactor whose baseline yield drifts upward by
# $4.0\text{ \%}$ across the day ( $g(t_s) = 4(s - 1)/15$ for $s = 1, \dots, 16$, with random
# batch noise $\sigma = 1.0\text{ \%}$ ). Under sequential execution where all 8 runs of A
# occupy slots $1..8$ and all 8 runs of B occupy slots $9..16$, equation (0.3) predicts an
# exact systematic bias of $\bar{g} _{9..16} - \bar{g} _{1..8} = 2.9333 - 0.8000 = +2.1333\text{ \%}$.
# Under randomisation, the bias vanishes. We also demonstrate on the Box, Hunter, and Hunter
# (2005) $2^3$ pilot-plant benchmark how adding a second independent replicate unlocks
# pure-error degrees of freedom $\nu_{\text{pe}} = 8$ and valid $t$ tests via
# `fa.replicated_effects`.

# %%
n_arm = 8
drift = np.linspace(0.0, 4.0, 2 * n_arm)
theoretical_seq_bias = float(drift[n_arm:].mean() - drift[:n_arm].mean())

sim_diffs = np.empty((2000, 2))
for trial in range(2000):
    gk = R(trial)
    noise = gk.normal(0.0, 1.0, 2 * n_arm)
    y_seq = drift + noise
    diff_seq = y_seq[n_arm:].mean() - y_seq[:n_arm].mean()
    perm = gk.permutation(2 * n_arm)
    y_rand = drift[perm] + noise
    diff_rand = y_rand[n_arm:].mean() - y_rand[:n_arm].mean()
    sim_diffs[trial] = (diff_seq, diff_rand)

assert abs(sim_diffs[:, 0].mean() - theoretical_seq_bias) < 0.03
assert abs(sim_diffs[:, 1].mean()) < 0.05

false_alarm_seq = float(np.mean(np.abs(sim_diffs[:, 0]) / np.sqrt(2.0 / n_arm) > 2.145))
print(
    f"True B - A difference: 0.00 % | Theoretical sequential bias: +{theoretical_seq_bias:.3f} %\n"
    f"Sequential Monte Carlo mean: +{sim_diffs[:, 0].mean():.3f} % (SD {sim_diffs[:, 0].std():.3f} %, "
    f"nominal 5 % t-test false-alarm rate: {100.0 * false_alarm_seq:.1f} %)\n"
    f"Randomised Monte Carlo mean: {sim_diffs[:, 1].mean():+.3f} % (SD {sim_diffs[:, 1].std():.3f} %)"
)

print("\nReplicated 2^3 Pilot-Plant Analysis (2 independent replicates, sigma = 3.0 %):")
Y_bhh_rep = np.column_stack([bhh["y"] + R(k).normal(0.0, 3.0, 8) for k in range(2)])
re_bhh = fa.replicated_effects(bhh["X"], Y_bhh_rep)
print(fa.effects_table(re_bhh, sort=True))

# %% [markdown]
# #### How to Read This Replicated Effects Table
#
# When reading `fa.effects_table(re_bhh, sort=True)` above for the first time, step through its
# four columns systematically:
#
# - **`term` (`I` versus factor contrasts):** Row `I` is the **grand mean** yield across all
#   $N = 16$ batches ( $65.08\text{ \%}$ here ), *not* a high-minus-low factor contrast; its
#   standard error is $\sqrt{s_{\text{pe}}^2 / 16}$, so its massive $t$ ratio simply reflects
#   that average yield is far from $0\text{ \%}$. The coded letters map to the three physical
#   Box–Hunter–Hunter pilot-plant knobs: `A` $\to$ Temperature $T$ ( $160$ to $180~^\circ\text{C}$ ),
#   `B` $\to$ Feed Concentration $C$ ( $20$ to $40\text{ wt\%}$ ), and `C` $\to$ Catalyst Grade
#   $K$ (A to B), while multi-letter labels (`AC`, `AB`, `BC`, `ABC`) denote interactions.
# - **`estimate`:** The full factorial effect $\hat{\tau} _S = \bar{y} _{S+} - \bar{y} _{S-}$ in
#   percentage points of yield across the entire $[-1, +1]$ span. For example, `A = +22.72 %`
#   means raising temperature from $160~^\circ\text{C}$ to $180~^\circ\text{C}$ increases mean
#   yield by $22.72\text{ \%}$ when averaged over both concentrations and catalysts.
# - **`t` and `p`:** Each non-intercept contrast is divided by the pooled pure-error standard
#   error $\operatorname{SE}(\hat{\tau} _S) = 2\sqrt{s_{\text{pe}}^2 / 16}$ computed from
#   equation (0.6) on $\nu_{\text{pe}} = 8(2 - 1) = 8$ genuine replicate degrees of freedom, and
#   `p` reports the two-sided Student $t_8$ tail probability $P(\lvert T_8 \rvert \ge \lvert t_S \rvert)$
#   under $H_0: \tau_S = 0$.
# - **Interpreting borderline rows** (`C` at $p = 0.0568$ ): Temperature `A` ( $p < 10^{-4}$ )
#   and the Temperature-by-Catalyst interaction `AC` ( $+11.18\text{ \%}$ here, $p < 10^{-4}$ )
#   stand unmistakably above batch noise, and Concentration `B` ( $-5.10\text{ \%}$, $p = 0.0017$ )
#   clears the $5\text{ \%}$ threshold easily. Notice that Catalyst main effect `C`
#   ( $+2.45\text{ \%}$, $t = 2.224$ ) sits right on the edge of the $5\text{ \%}$ noise threshold
#   ( $p = 0.0568$ ) in this noisy realisation because random $\sigma = 3.0\text{ \%}$ batch
#   fluctuations nudged its marginal average upward from the noiseless $+1.50\text{ \%}$ value —
#   yet an engineer would *never* drop Catalyst `C`, because its `AC` synergy ( $p < 10^{-4}$ )
#   proves that catalyst choice strongly governs the temperature response.

# %%
fig, axes = figure(1, 2)

# Panel (a): Chronological drift trajectory and sequential vs randomised run schedule
slots = np.arange(1, 2 * n_arm + 1)
g_ex = R(42)
noise_ex = g_ex.normal(0.0, 0.7, 2 * n_arm)
perm_ex = g_ex.permutation(2 * n_arm)
slot_is_B = np.zeros(2 * n_arm, dtype=bool)
slot_is_B[perm_ex[n_arm:]] = True
y_obs_ex = 65.0 + drift + noise_ex

axes[0].plot(slots, 65.0 + drift, "--", color=COLORS["muted"], lw=1.4, label="Unobserved warmup drift")
axes[0].scatter(
    slots[~slot_is_B],
    y_obs_ex[~slot_is_B],
    color=COLORS["cobalt"],
    s=34,
    zorder=3,
    label="Catalyst A (randomised)",
)
axes[0].scatter(
    slots[slot_is_B],
    y_obs_ex[slot_is_B],
    color=COLORS["crimson"],
    marker="s",
    s=34,
    zorder=3,
    label="Catalyst B (randomised)",
)
axes[0].axvline(n_arm + 0.5, color=COLORS["plum"], ls=":", lw=1.1)
axes[0].text(4.3, 70.3, "Seq: all A", fontsize=8.0, color=COLORS["muted"], ha="center")
axes[0].text(12.7, 70.3, "Seq: all B", fontsize=8.0, color=COLORS["muted"], ha="center")
axes[0].set_xlabel("Chronological run slot $s$")
axes[0].set_ylabel("Measured batch yield (%)")
axes[0].set_xlim(0.5, 16.5)
axes[0].set_ylim(63.2, 71.4)
axes[0].legend(loc="lower right")
panel_label(axes[0], "(a)", "Diurnal drift and run assignment")

# Panel (b): Sampling distributions of apparent difference B - A over 2000 trials
bins = np.linspace(-4.2, 5.0, 44)
axes[1].hist(
    sim_diffs[:, 1],
    bins=bins,
    density=True,
    color=COLORS["cobalt"],
    alpha=0.55,
    edgecolor=COLORS["cobalt"],
    lw=0.8,
    label="Randomised order",
)
axes[1].hist(
    sim_diffs[:, 0],
    bins=bins,
    density=True,
    color=COLORS["crimson"],
    alpha=0.50,
    edgecolor=COLORS["crimson"],
    lw=0.8,
    label="Sequential order",
)
axes[1].axvline(0.0, color=COLORS["ink"], ls="--", lw=1.2, label="True $\\Delta = 0$ %")
axes[1].set_xlabel("Apparent difference $\\hat{\\Delta}_{B-A}$ (% yield)")
axes[1].set_ylabel("Probability density (1 / %)")
axes[1].set_xlim(-4.4, 5.2)
axes[1].set_ylim(0.0, 0.88)
axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.6)
panel_label(axes[1], "(b)", "Estimator bias under drift (2000 shifts)")

show_figure(fig, "ch00_drift_randomisation")

# %% [markdown]
# ### The One-Factor-at-a-Time Trap: Aligning Half-Effects and Exposing Hidden Interactions
#
# Next we probe the four-factor synthetic batch reactor (`models.reactor_yield`, noise-free
# response surface $\mu(\mathbf{x}) = 70 + 6x_A + 3x_B - 2x_C + x_D + 4x_A x_C - 2.5x_B^2$,
# where $A$ is temperature, $B$ is reaction time, $C$ is catalyst level, and $D$ is stirring
# rate). An engineer conducting an 8-run OFAT scan around the centre baseline
# $\mathbf{x}_0 = (0, 0, 0, 0)$ perturbs one coded variable at a time to $-1$ and $+1$ and
# computes the finite-difference slope $(y(+1) - y(-1))/2$.
#
# In the comparison table below, we align the OFAT centre slope directly against the $2^4$
# **factorial half-effect (`coef`)** $\hat{\beta} _j = \hat{\tau} _j / 2$
# alongside the
# **full factorial effect** $\hat{\tau}_j$.
# At the symmetric centre $x_C = 0$, the OFAT slopes (`6.00, 3.00, -2.00, 1.00`) match the
# factorial half-effects (`6.00, 3.00, -2.00, 1.00`) because the cross-term $4x_A x_C$
# vanishes along the coordinate axes $x_C = 0$ and $x_A = 0$. However, OFAT obtains `NaN`
# (zero information) on the `+8.00 %` full `AC` interaction (`+4.00 %` half-effect).
# Consequently, OFAT predicts a constant `+12.00 %` full-span temperature effect everywhere,
# whereas the true conditional full effect of temperature `A` flips in magnitude five-fold
# between **`+4.00 %` at `C = -1`**
# and **`+20.00 %` at `C = +1`**.

# %%
def clean_reactor(x: np.ndarray) -> float:
    return models.reactor_yield(x, rng=None, noise=0.0)


x_centre = np.zeros(4)
ofat_slopes = []
for j in range(4):
    x_lo, x_hi = x_centre.copy(), x_centre.copy()
    x_lo[j], x_hi[j] = -1.0, 1.0
    ofat_slopes.append(0.5 * (clean_reactor(x_hi) - clean_reactor(x_lo)))

X4 = fa.full_factorial(4)
y4 = np.array([clean_reactor(x) for x in X4])
e4 = fa.effects(X4, y4)

idx_ac = e4["names"].index("AC")
eff_A_at_C_lo = float(y4[(X4[:, 0] == 1) & (X4[:, 2] == -1)].mean() - y4[(X4[:, 0] == -1) & (X4[:, 2] == -1)].mean())
eff_A_at_C_hi = float(y4[(X4[:, 0] == 1) & (X4[:, 2] == 1)].mean() - y4[(X4[:, 0] == -1) & (X4[:, 2] == 1)].mean())

assert np.allclose(ofat_slopes, [6.0, 3.0, -2.0, 1.0], atol=1e-12)
assert np.allclose(e4["coef"][1:5], [6.0, 3.0, -2.0, 1.0], atol=1e-12)
assert np.allclose(e4["effects"][1:5], [12.0, 6.0, -4.0, 2.0], atol=1e-12)
assert np.isclose(e4["effects"][idx_ac], 8.0, atol=1e-12)
assert np.isclose(eff_A_at_C_lo, 4.0, atol=1e-12) and np.isclose(eff_A_at_C_hi, 20.0, atol=1e-12)

comp_rows = [
    (nm, slope, half_eff, full_eff)
    for nm, slope, half_eff, full_eff in zip("ABCD", ofat_slopes, e4["coef"][1:5], e4["effects"][1:5])
] + [("AC", np.nan, e4["coef"][idx_ac], e4["effects"][idx_ac])]

table(
    comp_rows,
    ["Term", "OFAT slope", "Factorial half-effect (coef)", "Full factorial effect"],
    fmt="%.2f",
)
print(
    f"\nConditional full effect of A (temperature): +{eff_A_at_C_lo:.2f} % at C = -1 "
    f"versus +{eff_A_at_C_hi:.2f} % at C = +1 (difference = +{eff_A_at_C_hi - eff_A_at_C_lo:.2f} %; "
    f"AC full effect = +{e4['effects'][idx_ac]:.2f} %)."
)

# %% [markdown]
# #### How to Read the OFAT-versus-Factorial Comparison Table
#
# Notice two structural features in the printed comparison table above:
#
# 1. **Exact 1 : 1 : 2 column scaling on main effects:** Each `OFAT slope`
#    $(y(+1) - y(-1)) / 2$ measures yield change per unit coded step $\Delta x_j = 1$, matching
#    the `Factorial half-effect (coef)` $\hat{\beta} _j$ identically when evaluated through the
#    symmetric centre $\mathbf{x} _0 = (0, 0, 0, 0)$, whereas the `Full factorial effect`
#    $\hat{\tau} _j = 2\hat{\beta} _j$ reports the yield change across the full operating span
#    $\Delta x_j = 2$ from $-1$ to $+1$.
# 2. **Why `AC` is `nan` under OFAT:** An axial OFAT campaign moves one knob at a time through
#    $(0, 0, 0, 0)$, visiting only points such as $(\pm 1, 0, 0, 0)$ and $(0, 0, \pm 1, 0)$
#    where at least one of $x_A$ or $x_C$ is fixed at zero. Consequently, the interaction
#    predictor $x_A x_C$ equals $0$ on every single OFAT run, providing zero mathematical
#    information (`nan`) about whether temperature and catalyst reinforce or oppose each other at
#    the off-axis diagonal corners $(+1, +1)$ versus $(+1, -1)$.

# %%
fig, axes = figure(1, 2)

# Panel (a): Conditional temperature profiles across catalyst levels vs OFAT centre slice
x_A_grid = np.linspace(-1.0, 1.0, 60)
T_nat_grid = 180.0 + 20.0 * x_A_grid
cols_cat = [COLORS["cobalt"], COLORS["muted"], COLORS["crimson"]]
styles_cat = [
    ("-.", "Catalyst $C = -1$ ($\\Delta y_A = +4$ %)"),
    ("--", "OFAT slice $C = 0$ ($\\Delta y_A = +12$ %)"),
    ("-", "Catalyst $C = +1$ ($\\Delta y_A = +20$ %)"),
]

for c_val, col, (ls, lbl) in zip((-1.0, 0.0, 1.0), cols_cat, styles_cat):
    y_slice = [clean_reactor(np.array([xa, 0.0, c_val, 0.0])) for xa in x_A_grid]
    axes[0].plot(T_nat_grid, y_slice, ls=ls, color=col, lw=1.8, label=lbl)

for idx_c, (c_val, col) in enumerate(((-1.0, COLORS["cobalt"]), (1.0, COLORS["crimson"]))):
    means_corner = [y4[(X4[:, 0] == s) & (X4[:, 2] == c_val)].mean() for s in (-1, 1)]
    lbl_corner = "$2^4$ corner means ($x_B = \\pm 1$)" if idx_c == 0 else None
    axes[0].scatter([160.0, 200.0], means_corner, color=col, s=36, zorder=4, label=lbl_corner)
axes[0].scatter(
    [160.0, 200.0],
    [clean_reactor(np.array([-1.0, 0.0, 0.0, 0.0])), clean_reactor(np.array([1.0, 0.0, 0.0, 0.0]))],
    color=COLORS["muted"],
    marker="D",
    s=30,
    zorder=4,
    label="OFAT baseline runs ($x_B = 0$)",
)

axes[0].set_xlabel("Reactor temperature $T$ ($^\\circ$C)")
axes[0].set_ylabel("Batch yield (%)")
axes[0].set_xlim(157.0, 203.0)
axes[0].set_ylim(53.5, 86.5)
axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.0)
panel_label(axes[0], "(a)", "AC interaction missed by OFAT")

# Panel (b): Variance-efficiency scaling with factor count k (equal N-run budget)
k_vals = np.arange(2, 9)
var_fac = np.full_like(k_vals, 4.0, dtype=float)
var_ofat_shared = 2.0 * (k_vals + 1.0)
var_ofat_bal = 4.0 * k_vals.astype(float)

axes[1].plot(k_vals, var_ofat_bal, "o-", color=COLORS["crimson"], label="Balanced OFAT ($4k$)")
axes[1].plot(k_vals, var_ofat_shared, "s--", color=COLORS["coral"], label="Shared-baseline OFAT ($2k + 2$)")
axes[1].plot(k_vals, var_fac, "^-", color=COLORS["cobalt"], lw=2.0, label="Orthogonal $2^k$ factorial ($4$)")
axes[1].fill_between(k_vals, var_fac, var_ofat_bal, color=COLORS["ice"], alpha=0.55)
axes[1].set_xlabel("Number of investigated factors $k$")
axes[1].set_ylabel("Scaled variance $N \\operatorname{Var}(\\hat{\\tau}_j) / \\sigma^2$ (-)")
axes[1].set_xticks(k_vals)
axes[1].set_ylim(0.0, 35.0)
axes[1].legend(loc="upper left", fontsize=7.8)
panel_label(axes[1], "(b)", "Hidden-replication variance advantage")

show_figure(fig, "ch00_ofat_interaction_efficiency")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Synthetic process simulation:**
#   The dashed grey line tracks the deterministic diurnal warmup drift of $+4.0\text{ \%}$
#   across 16 chronological batch slots. Blue circles and crimson squares show one randomised
#   schedule of 8 Catalyst A and 8 Catalyst B batches; because both catalysts sample early and
#   late slots nearly equally, temporal drift cancels out of their difference. Under the
#   sequential split marked by the vertical dotted line, every Catalyst B run sits on the
#   elevated afternoon plateau.
# - **Figure 1(b) — Monte Carlo sampling recovery:**
#   Across $2{,}000$ simulated shifts with zero true catalyst difference
#   ( $\Delta = 0\text{ \%}$ ), sequential execution produces a crimson histogram displaced to
#   $+2.13\text{ \%}$, triggering false discoveries in over $98\text{ \%}$ of nominal
#   $5\text{ \%}$ two-sample $t$ tests. Randomisation recentres the cobalt histogram directly
#   on the vertical dashed truth line $\Delta = 0\text{ \%}$.
# - **Figure 2(a) — Exact response-surface slices and projected corner means:**
#   The three lines plot exact slices of `models.reactor_yield` across
#   $T \in [160, 200]~^\circ\text{C}$ ( $x_A \in [-1, +1]$ ) with reaction time and stirring held
#   at their centre baseline $x_B = x_D = 0$ (grey diamonds mark the two axial OFAT temperature
#   runs along $x_C = 0$ ). Why do the four circular $2^4$ corner-mean markers sit exactly
#   $2.5\text{ \%}$ vertically below the cobalt and crimson conditional lines while sharing the
#   exact same slopes? In `models.reactor_yield`, reaction time carries a pure quadratic
#   curvature penalty $-2.5 x_B^2$: along the $x_B = 0$ slices that term vanishes ( $-2.5(0)^2 = 0$ ),
#   whereas every corner of the $2^4$ hypercube operates at $x_B = \pm 1$, where
#   $-2.5(\pm 1)^2 = -2.5\text{ \%}$ shifts all four corner averages downward equally without
#   distorting any linear slope or interaction difference. Meanwhile, the OFAT slice along
#   $C = 0$ sees only the $+12.0\text{ \%}$ average rise and misses the five-fold divergence
#   between $+4.0\text{ \%}$ at $C = -1$ and $+20.0\text{ \%}$ at $C = +1$.
# - **Figure 2(b) — Exact analytical variance law:**
#   Plotting dimensionless variance $N\operatorname{Var}(\hat{\tau}_j)/\sigma^2$ from
#   equations (0.4) and (0.5) demonstrates that an orthogonal $2^k$ design maintains constant
#   precision $4$ regardless of $k$, whereas balanced OFAT degrades linearly as $4k$ and
#   shared-baseline OFAT degrades as $2k + 2$. At $k = 7$ factors, a factorial or regular
#   fractional factorial delivers $7$ times lower variance per observation than balanced OFAT.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause in the Plant or Lab | Statistical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Convenience run ordering** | Operator groups all $160~^\circ\text{C}$ runs before ramping furnace to $200~^\circ\text{C}$ | Furnace conditioning or feed aging aliases completely with temperature main effect | Randomise run order (`blocking.run_order`); if ramping is physically costly, analyse honestly as a split-plot design (Chapter 14) |
# | **Analytical subsampling treated as replication** | Three GC injections taken from one reactor batch | Pure error reflects instrument repeatability $\sigma_{\text{GC}}^2 \ll \sigma_{\text{batch}}^2$; massive Type I error inflation | Average subsamples into a single batch observation; replicate full batch setup and reaction independently |
# | **Off-centre OFAT tuning** | Engineer tunes temperature at old Catalyst A ( $C = -1$ ), then switches to Catalyst B ( $C = +1$ ) | Misses $+8.0\text{ \%}$ $AC$ synergy; understates achievable yield at $(A=+1, C=+1)$ by $8.0\text{ \%}$ | Screen factors jointly with a $2^k$ or Resolution IV $2^{k-p}$ design before freezing any variable |
# | **Half-effect vs. full-effect confusion** | Mixing regression coefficients $\hat{\beta} _j$ with contrast effects $\hat{\tau} _j = 2\hat{\beta} _j$ | Factor predictions off by a factor of $2$ when forecasting natural-unit process adjustments | Always document whether reported quantities correspond to $\Delta x_j = 1$ (`coef`) or $\Delta x_j = 2$ (`effects`) |
#
# ### Key Takeaways
#
# - **Randomisation removes bias from unseen drift:**
#   Uniformly permuting execution order guarantees $\mathbb{E}[\hat{\tau} _j] = \tau_j$ under
#   arbitrary unknown temporal trends $g(t)$.
# - **Genuine replication is the sole model-free noise ruler:**
#   An unreplicated $2^k$ saturates all $2^k$ degrees of freedom; independent process
#   replicates provide $\nu_{\text{pe}} = \sum (r_i - 1)$ pure-error degrees of freedom
#   without assuming high-order interactions vanish.
# - **Factorials provide hidden replication and interaction visibility:**
#   In $N$ runs, an orthogonal $2^k$ design achieves $\operatorname{Var}(\hat{\tau}_j) = 4\sigma^2 / N$
#   on every main effect and every interaction — a $k$ fold variance gain over balanced OFAT —
#   while uncovering synergistic cross-terms $\tau_{j\ell}$.
# - **Design quality is determined by the Gram matrix before data collection:**
#   Because $\mathbf{M}^{\mathsf{T}}\mathbf{M} = N\mathbf{I}_p$, every orthogonal factorial
#   contrast is uncorrelated with every other contrast.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does taking three viscometer readings from a single polymer extrusion batch not provide 2 pure-error degrees of freedom for testing extruder screw speed?</strong></summary>
#
# Because extruder setup noise, barrel thermal equilibrium fluctuations, and resin feed
# variability occur *between* independent extrusion runs, not between repeat viscometer
# aliquots drawn from the same extrudate sample. Treating three repeat measurements on one
# batch as $r_i = 3$ replicates estimates only analytical measurement variance
# $\sigma_{\text{meas}}^2$ and omits batch-to-batch process variance $\sigma_{\text{proc}}^2$,
# producing artificially small standard errors and invalid $t$ tests. Average the three
# readings into one batch response and execute independent extruder setups to measure pure
# error.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: An engineer has a strict budget of 16 runs to study 4 two-level factors. How many runs inform Factor A's main effect in a full factorial versus a balanced 16-run OFAT study?</strong></summary>
#
# In the 16-run $2^4$ factorial, all 16 runs inform Factor A ( 8 runs at $x_A = +1$ versus 8
# runs at $x_A = -1$ ), giving $\operatorname{Var}(\hat{\tau}_A) = 4\sigma^2 / 16 = \sigma^2 / 4$.
# In a balanced 16-run OFAT study split equally across 4 factors, only 4 runs test Factor A
# ( 2 runs at $x_A = +1$ versus 2 runs at $x_A = -1$ with $B, C, D$ held constant ), giving
# $\operatorname{Var}(\hat{\tau}_{A,\text{OFAT}}) = 4\sigma^2 / 4 = \sigma^2$ — four times
# larger variance, with zero interaction estimates.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: In a coded regression model y = 70 + 6 x_A - 2 x_C + 4 x_A x_C, what is the predicted yield change when moving from x_A = -1 to x_A = +1 at x_C = -1, and why does it differ from the main effect +12?</strong></summary>
#
# Holding $x_C = -1$, the conditional model reduces to
# $\hat{y}(x_A, -1) = 70 + 6x_A - 2(-1) + 4x_A(-1) = 72 + 2x_A$. Stepping from $x_A = -1$ to
# $x_A = +1$ ( $\Delta x_A = 2$ ) raises $\hat{y}$ from $70$ to $74$, a conditional effect of
# $+4$. At $x_C = +1$, $\hat{y}(x_A, +1) = 68 + 10x_A$, giving a conditional effect of $+20$.
# The main effect $\hat{\tau}_A = +12$ is the average of $+4$ and $+20$; whenever a large
# interaction ( $2\beta_{AC} = +8$ ) is present, the average main effect alone does not
# describe either catalyst level individually.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/00_solutions.ipynb).
#
# 1. **[Verify] Quadratic midday drift under randomisation and 2-block versus 3-block RCBD:**
#    Suppose ambient laboratory humidity peaks at midday according to
#    $g(t_s) = 4\exp(-((s - (N-1)/2)/4)^2)$ across chronological slots $s = 0, 1, \dots, N-1$,
#    with independent Gaussian noise $\sigma = 1.0$ and zero true difference between
#    Treatments A and B. Simulate $2{,}000$ realisations comparing four schedules: (i)
#    sequential order ( $N = 16$ ), (ii) complete randomisation ( $N = 16$ ), (iii) a 2-block
#    morning/afternoon randomised complete block design ( $N = 16$, 2 blocks of 8 runs
#    balanced with 4 of A and 4 of B per block ), and (iv) a 3-block early/midday/late RCBD
#    ( $N = 18$, 3 blocks of 6 runs balanced with 3 of A and 3 of B per block ). Verify
#    quantitatively that all four schedules are unbiased on this symmetric hump
#    ( $\lvert\text{mean}\rvert < 0.05$ ), explain why the 2-block morning/afternoon split
#    yields almost zero variance reduction relative to complete randomisation
#    ( $\operatorname{SD} _{\text{2-blk}} / \operatorname{SD} _{\text{rand}} > 0.95$ ), and
#    confirm that the 3-block early/midday/late split reduces estimator standard deviation
#    below $0.70\operatorname{SD} _{\text{rand}}$.
# 2. **[Diagnose] Off-centre OFAT baselines in the presence of an interaction:**
#    Using the noise-free `models.reactor_yield` simulator, run four-factor OFAT
#    finite-difference scans across $x_j \in \{-1, +1\}$ around three distinct anchor
#    baselines: $\mathbf{x}^{(1)} = (-1, 0, -1, 0)$, $\mathbf{x}^{(2)} = (-1, 0, +1, 0)$, and
#    $\mathbf{x}^{(3)} = (0, 0, 0, 0)$. Verify that the apparent OFAT half-effect slope for
#    Factor A shifts from $+2.00$ to $+10.00$ across anchors while the apparent Factor C slope
#    shifts linearly with $x_A^{(0)}$, and reconcile every anchor's OFAT vector analytically
#    with the $2^4$ factorial coefficients $\boldsymbol{\beta}$.
# 3. **[Extend] Bitwise standard-order factorial generator and Gram orthogonality proof:**
#    Implement a pure-Python/NumPy function `full_factorial_bitwise(k)` using integer
#    bit-shifting `(i >> j) & 1` with zero calls to `engdoe`. Verify exact array equality
#    against `fa.full_factorial(k)` for every $k \in \{2, 3, 4, 5\}$ and assert that the
#    expanded $2^k \times 2^k$ interaction matrix satisfies
#    $\mathbf{M}^{\mathsf{T}}\mathbf{M} = 2^k \mathbf{I}_{2^k}$ to machine precision across
#    all four dimensions.
#
# ### References
#
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters:
#   Design, Innovation, and Discovery* (2nd ed., Chs. 3 and 5). Wiley.
# - Fisher, R. A. (1935). *The Design of Experiments* (Chs. 2–4). Oliver and Boyd.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chs. 1 and 6).
#   Wiley.
# - Wu, C. F. J., & Hamada, M. S. (2021). *Experiments: Planning, Analysis, and Optimization*
#   (3rd ed., Ch. 1). Wiley.
