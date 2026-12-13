# %% [markdown]
# # 18 · Space-filling designs for computer experiments
#
# Physical laboratory campaigns revolve around random measurement noise: we replicate runs to estimate pure error $\sigma^2$, randomize run order to convert hidden temporal drift into unbiased variance, and block batches against day-to-day ambient shifts. Deterministic computer simulations — computational fluid dynamics (CFD) meshes, finite-element structural mechanics solvers, molecular dynamics force-field evaluations, and steady-state chemical process flowsheets — invert every one of those assumptions. Feeding the exact same input vector $\mathbf{x}$ into a converged deterministic PDE solver twice returns the exact same floating-point output ( $s_{\text{PE}}^2 \equiv 0$ ), making pure replication a $100\%$ waste of CPU hours while rendering randomization and blocking irrelevant. Instead, residual discrepancy $y(\mathbf{x}) - \hat{y}(\mathbf{x})$ is pure systematic **surrogate approximation error**, and the experimental design problem shifts from pushing points to boundary corners toward
# filling the interior of $[0, 1]^k$ uniformly across every low-dimensional coordinate projection. This chapter develops Latin Hypercube Sampling, Morris–Mitchell maximin exchange, Halton and Sobol low-discrepancy quasi-Monte Carlo sequences, Warnock's analytical $L_2^{\ast}$ discrepancy, Morris global sensitivity screening, and Gaussian-process versus polynomial surrogate cross-validation.
#
# **Prerequisites:** Chapters 04 (projection properties of factorials), 07 (polynomial response surfaces), and 10 (exchange algorithms).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Explain** why deterministic computer experiments ( $s_{\text{PE}}^2 \equiv 0$ ) invalidate replication and suffer severe projective collapse under $2^k$ or central composite designs whenever active inputs obey factor sparsity ( $k_{\text{active}} \ll k$ ).
# 2. **Derive** McKay–Beckman–Conover Latin Hypercube Sampling (LHS), Morris–Mitchell maximin column exchange, prime-base van der Corput / Halton radical-inverse sequences, GF(2) direction-number Sobol nets (including dyadic $N = 2^m$ balance), and Warnock's closed-form $L_2^{\ast}$ star discrepancy.
# 3. **Implement** Warnock's $L_2^{\ast}$ discrepancy, radical-inverse and Gray-code GF(2) quasi-random generators, Morris elementary-effects global screening, and a squared-exponential Gaussian-process interpolator from scratch in NumPy, verifying every design metric against `engdoe.spacefilling`.
# 4. **Screen and model** a five-input deterministic benchmark simulator (`simulator_lhs.csv` and `models.simulator_5d`), isolating its strictly inert fifth input ( $x_5$ ) and comparing quadratic polynomial versus Gaussian-process leave-one-out cross-validation error.
#
# ### Engineering Context
#
# Suppose a thermal-hydraulics group wraps a 3-D conjugate heat-transfer CFD solver over five normalized dimensionless boundary conditions $\mathbf{x} = (x_1, x_2, x_3, x_4, x_5)^{\top} \in [0, 1]^5$ (inlet swirl ratio, wall heat-flux skew, channel aspect ratio, Reynolds number scale, and an outer-casing emissivity parameter suspected of being decoupled from core Nusselt performance). Each converged CFD solve consumes $4$ wall-clock hours on a cluster node, capping the initial exploratory budget at $n = 30$ runs (`simulator_lhs.csv`, generated from `models.simulator_5d`).
#
# If the team ran a classical $2^{5-1}_{\text{V}}$ fractional factorial ( $16$ corners) plus $10$ axial points and $4$ centre repeats ( $30$ runs total), two disasters would strike simultaneously: the $4$ repeated centre solves would return four identical numbers to 16 digits (wasting $12$ cluster hours), and if only $2$ or $3$ inputs actually govern the core thermal field, all $16$ corner runs would project onto just $4$ or $8$ boundary values with zero interior resolution to capture non-polynomial ridges such as $\sin(\pi x_1 x_2)$. Space-filling designs guarantee $n = 30$ distinct interior levels along *every* coordinate axis simultaneously, regardless of which subset of inputs turns out to be active.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Projective Collapse vs. Latin Hypercube Stratification
#
# Consider a $k$ input deterministic code $y = f(\mathbf{x})$ over the unit hypercube $[0, 1]^k$. When factor sparsity holds — only $k_{\text{active}} \ll k$ inputs materially influence $f$ — projecting a $2^k$ corner design onto the $k_{\text{active}}$ active coordinates collapses $N = 2^k$ distinct $k$ dimensional runs onto just $2^{k_{\text{active}}}$ unique points, each wastefully evaluated $2^{k - k_{\text{active}}}$ times, and evaluates only two levels ( $0$ and $1$ ) per active variable.
#
# **McKay, Beckman, and Conover (1979)** eliminated 1-D projective collapse via **Latin Hypercube Sampling (LHS)**. Partition each coordinate interval $[0, 1]$ into $n$ equal-probability strata $[0, 1/n), [1/n, 2/n), \dots, [(n-1)/n, 1]$. Draw $k$ independent uniform random permutations $\pi_1, \dots, \pi_k$ of $\{0, 1, \dots, n - 1\}$ and set
#
# $$
# x_{ij} = \frac{\pi_j(i) + u_{ij}}{n}, \qquad i = 1, \dots, n, \quad j = 1, \dots, k, \tag{18.1}
# $$
#
# where $u_{ij} \sim \mathcal{U}(0, 1)$ independently (random LHS) or $u_{ij} = \frac{1}{2}$ (centered/lattice LHS). By construction, projecting $\mathbf{X} \in [0, 1]^{n \times k}$ onto *any* single coordinate $j$ places exactly one run inside every stratum of width $1/n$ ( $n$ distinct levels, zero duplicate projections).
#
# A single random draw of Eq. (18.1), however, can still exhibit strong multi-dimensional clumping or spurious column correlation (for instance, $\pi_1 = \pi_2$ places all $n$ runs along the main diagonal $x_{i1} = x_{i2}$, leaving the off-diagonal corners completely empty). **Morris and Mitchell (1995)** optimize multi-dimensional spread *within* the LHS class by maximizing the minimum pairwise Euclidean distance (**maximin LHS**) and monitoring maximum off-diagonal column correlation:
#
# $$
# d_{\min}(\mathbf{X}) = \min_{1 \le a < b \le n} \lVert \mathbf{x}_a - \mathbf{x}_b \rVert_2, \qquad \rho_{\max}(\mathbf{X}) = \max_{1 \le j < l \le k} \lvert \operatorname{Corr}(\mathbf{X}_{:, j}, \mathbf{X}_{:, l}) \rvert. \tag{18.2}
# $$
#
# Swapping two entries $x_{a j} \leftrightarrow x_{b j}$ inside a single column $j$ preserves the exact 1-D LHS permutation property Eq. (18.1) while iteratively increasing $d_{\min}(\mathbf{X})$.
#
# ### Low-Discrepancy Quasi-Random Sequences: Halton and Sobol
#
# An LHS design is tied to a fixed run count $n$: doubling the budget from $n = 30$ to $n = 60$ breaks the $1/60$ strata unless specially nested constructions are used. **Quasi-Monte Carlo (QMC) sequences** fill $[0, 1]^k$ progressively so that prefixes $\mathbf{x} _0, \dots, \mathbf{x} _{n-1}$ can be extended run-by-run without discarding costly prior simulations:
#
# 1. **Van der Corput and Halton (1960) radical-inverse sequences:** Write non-negative integer index $i$ in integer base $b \ge 2$ as $i = \sum_{r=0}^L d_r(i) b^r$ with digits $d_r(i) \in \{0, \dots, b - 1\}$. Reflecting those digits across the radix point defines the 1-D van der Corput radical inverse $\phi_b(i)$, and pairing the first $k$ prime bases $(p_1, \dots, p_k) = (2, 3, 5, 7, 11, \dots)$ forms the $k$ dimensional Halton sequence:
#
# $$
# \phi_b(i) = \sum_{r=0}^L d_r(i) b^{-(r + 1)}, \qquad \mathbf{x}_i^{\text{Halton}} = \left( \phi_{p_1}(i), \phi_{p_2}(i), \dots, \phi_{p_k}(i) \right). \tag{18.3}
# $$
#
# 2. **Sobol (1967) and Joe–Kuo GF(2) direction-number nets:** Every coordinate uses base $b = 2$ so all axes share fine dyadic subdivisions, avoiding the large prime bases ( $p_k \gg 10$ ) that cause diagonal striping in high-dimensional Halton sets. Coordinate $j$ is generated by binary direction numbers $v_{j, 1}, v_{j, 2}, \dots$ driven by a primitive polynomial of degree $s_j$ over $\mathrm{GF}(2)$, $P_j(z) = z^{s_j} + a_{j,1} z^{s_j - 1} + \dots + a_{j, s_j - 1} z + 1$. Using Antonov–Saleev Gray-code ordering, advancing from point $i - 1$ to $i$ requires just a
#   **single bitwise XOR** (`^`) with direction vector $\mathbf{v}_{c(i - 1)}$, where $c(i - 1)$ is the 0-based position of the rightmost zero bit of $i - 1$:
#
# $$
# \mathbf{x}_0 = \mathbf{0}, \qquad \mathbf{q}_i = \mathbf{q}_{i-1} \oplus \mathbf{v}_{c(i - 1)}, \qquad \mathbf{x}_i^{\text{Sobol}} = 2^{-B} \mathbf{q}_i \quad (B = 30\text{ bits}). \tag{18.4}
# $$
#
# Because Sobol sequences are digital $(t, m, k)$ nets in base $2$, choosing a dyadic sample size $N = 2^m$ guarantees exact elementary-box balance: every axis-aligned dyadic sub-interval of volume $2^{-m}$ (or low-order $t$ adjusted box) contains the exact fair share of points.
#
# ### Koksma–Hlawka Integration Bound and Warnock's Exact $L_2^{\ast}$ Discrepancy
#
# How uniformly does an arbitrary point set $\mathbf{X} = \{\mathbf{x} _1, \dots, \mathbf{x} _n\} \subset [0, 1]^k$ fill every anchored hyperrectangle $[\mathbf{0}, \mathbf{u}) = \prod_{j=1}^k [0, u_j)$? Comparing the empirical fraction of points inside $[\mathbf{0}, \mathbf{u})$ against its true volume $\prod_{j=1}^k u_j$ defines discrepancy. By the **Koksma–Hlawka inequality**, quadrature error for any function of bounded Hardy–Krause variation $V_{\text{HK}}(f)$ satisfies
#
# $$
# \left\lvert \frac{1}{n}\sum_{i=1}^n f(\mathbf{x}_i) - \int_{[0, 1]^k} f(\mathbf{x}) \mathrm{d}\mathbf{x} \right\rvert \le V_{\text{HK}}(f) D_{\infty}^{\ast}(\mathbf{X}), \tag{18.5}
# $$
#
# where independent Monte Carlo points decay at $D^{\ast} = \mathcal{O}(n^{-1/2})$ while Halton and Sobol nets achieve $D^{\ast} = \mathcal{O}((\ln n)^k / n)$. Whereas $D_{\infty}^{\ast}$ is NP-hard to evaluate in high dimension, the root-mean-square **star discrepancy** $D_2^{\ast}(\mathbf{X}) = \left(\int_{[0,1]^k} \left[\frac{1}{n}\sum_{i=1}^n \mathbb{I}(\mathbf{x} _i \in [\mathbf{0}, \mathbf{u})) - \prod_{j=1}^k u_j\right]^2 \mathrm{d}\mathbf{u}\right)^{1/2}$ admits
# Warnock's (1972) exact $\mathcal{O}(n^2 k)$ closed-form analytical integral:
#
# $$
# \left(D_2^{\ast}(\mathbf{X})\right)^2 = 3^{-k} - \frac{2^{1 - k}}{n}\sum_{i=1}^n \prod_{j=1}^k \left(1 - x_{ij}^2\right) + \frac{1}{n^2}\sum_{i=1}^n \sum_{l=1}^n \prod_{j=1}^k \left(1 - \max(x_{ij}, x_{lj})\right). \tag{18.6}
# $$
#
# ### Morris Global Sensitivity Screening and Deterministic Surrogate Validation
#
# Before fitting a high-dimensional surrogate, **Morris (1991) elementary-effects screening** walks $r$ randomized one-step trajectories across a $p$ level grid in $[0, 1]^k$ (requiring only $r(k + 1)$ deterministic solves) to compute one-step finite differences $\mathrm{EE} _j^{(m)} = \frac{f(\mathbf{x}^{(m)} + \Delta \mathbf{e} _j) - f(\mathbf{x}^{(m)})}{\Delta}$ and summarizes each input by
#
# $$
# \mu_j^{\ast} = \frac{1}{r}\sum_{m=1}^r \left\lvert \mathrm{EE}_j^{(m)} \right\rvert, \qquad \sigma_j = \sqrt{\frac{1}{r - 1}\sum_{m=1}^r \left(\mathrm{EE}_j^{(m)} - \bar{\mathrm{EE}}_j\right)^2}, \tag{18.7}
# $$
#
# where $\mu_j^{\ast} = 0$ flags a **strictly inert input**, large $\mu_j^{\ast}$ with $\sigma_j = 0$ flags a
# **purely linear additive input**, and large $\sigma_j > 0$ flags
#   **curvature or interactions with other inputs**. Finally, because a deterministic simulator has $\sigma_\varepsilon^2 = 0$, surrogate accuracy must never be judged by in-sample $R^2$ or OLS t-test p-values (an interpolating Gaussian process $\hat{f}(\mathbf{x} _{\ast}) = \mathbf{k} _{\ast}^{\top}(\mathbf{K} + \eta\mathbf{I})^{-1}\mathbf{y}$ has in-sample $R^2 = 1.0000$ by construction); instead, evaluate
#   **leave-one-out cross-validation error** $\text{LOO-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y} _{(-i)}(\mathbf{x} _i))^2}$ or an independent space-filling test set.
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $n, k$ | Number of simulator evaluations and number of input variables | Dimensionless integers, $n \ge 1, k \ge 1$ |
# | $\mathbf{X} = [x_{ij}]$ | Scaled computer-experiment design matrix in unit hypercube | Dimensionless, $x_{ij} \in [0, 1]$ |
# | $d_{\min}(\mathbf{X})$ | Minimum pairwise Euclidean distance between design points | Unit-cube length, $d_{\min} \ge 0$ |
# | $D_2^{\ast}(\mathbf{X})$ | Warnock root-mean-square $L_2^{\ast}$ star discrepancy | Dimensionless volume error in $(0, 1)$ |
# | $\phi_b(i)$ | Base $b$ van der Corput radical-inverse value at index $i$ | Dimensionless in $[0, 1)$ |
# | $\mu_j^{\ast}, \sigma_j$ | Morris mean absolute elementary effect and elementary-effect SD | Response units per unit $x_j$ |
# | $\text{LOO-RMSE}$ | Leave-one-out cross-validated surrogate root-mean-square error | Simulator response units |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Let us verify radical-inverse digit reflection and Warnock's $L_2^{\ast}$ formula by hand:
#
# 1. Halton points in $k = 2$ (bases $p_1 = 2, p_2 = 3$ ) for $i = 0, 1, 2, 3, 6$:
#    - $i = 0$: $(0_2, 0_3) \mapsto (0.0_2, 0.0_3) = (0, 0)$.
#    - $i = 1$: $(1_2, 1_3) \mapsto (0.1_2, 0.1_3) = (1/2, 1/3) = (0.5000, 0.3333)$.
#    - $i = 2$: $(10_2, 2_3) \mapsto (0.01_2, 0.2_3) = (1/4, 2/3) = (0.2500, 0.6667)$.
#    - $i = 3$: $(11_2, 10_3) \mapsto (0.11_2, 0.01_3) = (3/4, 1/9) = (0.7500, 0.1111)$.
#    - $i = 6$: $6 = 110_2 = 20_3 \mapsto (0.011_2, 0.02_3) = (1/4 + 1/8, 2/9) = (0.3750, 0.2222)$.
# 2. Warnock $L_2^{\ast}$ discrepancy for 1-D centered 2-point LHS $\mathbf{X} = \{1/4, 3/4\}$ ( $n = 2, k = 1$ ):
#    By Eq. (18.6), $3^{-1} = 1/3$; the second term is $\frac{2^0}{2}[(1 - 1/16) + (1 - 9/16)] = \frac{1}{2}[\frac{15}{16} + \frac{7}{16}] = \frac{11}{16}$; the pairwise sum over $(i, l) \in \{1, 2\}^2$ gives $(1 - 1/4) + 2(1 - 3/4) + (1 - 3/4) = \frac{3}{4} + \frac{2}{4} + \frac{1}{4} = \frac{6}{4} = \frac{3}{2}$, divided by $n^2 = 4$ gives $\frac{6}{16}$. Summing yields $(D_2^{\ast})^2 = \frac{1}{3} - \frac{11}{16} + \frac{6}{16} = \frac{1}{3} - \frac{5}{16} = \frac{1}{48}$, so $D_2^{\ast} = 1 / \sqrt{48} \approx 0.1443376$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We implement Warnock's $L_2^{\ast}$ discrepancy, radical-inverse Halton and Gray-code 2-D Sobol generation, Morris $(\mu_j^{\ast}, \sigma_j)$ screening, and an analytical leave-one-out squared-exponential Gaussian-process (kernel ridge / noiseless kriging) surrogate directly in NumPy, verifying every design primitive against `engdoe.spacefilling`.
#
# > **Numerical Watch-Outs:**
# > - Boundary origin $\mathbf{x}_0 = \mathbf{0}$ in raw Halton and Sobol sequences: Standard unshifted Halton and Sobol implementations begin at index $i = 0 \implies \mathbf{x}_0 = (0, \dots, 0)$, which fails if a physical simulator divides by $x_j$ (e.g., zero Reynolds number or zero wall thickness). Either drop $i = 0$ and take $i = 1, \dots, 2^m$, or apply a Cranley–Patterson random shift $(\mathbf{X} + \mathbf{u}) \bmod 1$.
# > - **Non-dyadic truncation of Sobol nets:** Stopping a Sobol sequence at $n = 30$ or $n = 50$ leaves partial dyadic quadrants slightly imbalanced; whenever simulation budgets allow flexible sizing, pick $N = 2^m \in \{16, 32, 64, 128\}$.
# > - High-dimensional Halton prime correlations ( $k \ge 10$ ): The 10th and 11th primes ( $29$ and $31$ ) step monotonically through $0, 1/29, 2/29, \dots$ and $0, 1/31, 2/31, \dots$ for the first $29$ runs, creating severe diagonal correlation $\rho \approx 1$ in $(x_{10}, x_{11})$ until $n \gg 900$. Prefer maximin LHS or Sobol nets once $k > 6$.

# %%
from engdoe import datasets, factorial as fa, linmod, models, spacefilling as sf


def warnock_l2_star_scratch(X):
    """Warnock (1972) exact analytical L2-star discrepancy Eq. (18.6)."""
    X = np.atleast_2d(np.asarray(X, float))
    n, k = X.shape
    term1 = 3.0 ** (-k)
    term2 = (2.0 ** (1 - k) / n) * float(np.sum(np.prod(1.0 - X * X, axis=1)))
    pair_prod = np.prod(1.0 - np.maximum(X[:, None, :], X[None, :, :]), axis=2)
    term3 = float(np.sum(pair_prod)) / (n * n)
    return float(np.sqrt(max(0.0, term1 - term2 + term3)))


def vdc_scratch(n, base):
    """Base-b van der Corput radical-inverse sequence Eq. (18.3)."""
    out = np.zeros(n)
    for i in range(1, n):
        val, weight, m = 0.0, 1.0 / base, i
        while m > 0:
            val += (m % base) * weight
            m //= base
            weight /= base
        out[i] = val
    return out


def gp_rbf_loo_rmse(X, y, length_scale=0.55, nugget=1e-4):
    """Closed-form leave-one-out predictions for a constant-mean Gaussian-process / RBF surrogate."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    sq_dist = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    K = np.exp(-0.5 * sq_dist / (length_scale**2)) + nugget * np.eye(len(X))
    K_inv = np.linalg.inv(K)
    # Center around GLS constant mean mu_hat = (1^T K^-1 y) / (1^T K^-1 1)
    ones = np.ones(len(X))
    mu_gls = float((ones @ K_inv @ y) / (ones @ K_inv @ ones))
    alpha = K_inv @ (y - mu_gls)
    # Exact Dubrule (1983) / Sundararajan-Keerthi LOO residual identity: e_(-i) = alpha_i / (K^-1)_ii
    loo_err = alpha / np.diag(K_inv)
    return float(np.sqrt(np.mean(loo_err**2))), y - loo_err


# Verify hand arithmetic and scratch implementations against engdoe.spacefilling
assert np.isclose(warnock_l2_star_scratch([[0.25], [0.75]]), 1.0 / np.sqrt(48.0), atol=1e-14)
assert np.isclose(
    warnock_l2_star_scratch([[0.25], [0.75]]),
    sf.l2_star_discrepancy([[0.25], [0.75]]),
    atol=1e-14,
), "Hand-checked 1/sqrt(48) discrepancy must match sf.l2_star_discrepancy"

H7_sc = np.column_stack([vdc_scratch(7, 2), vdc_scratch(7, 3)])
assert np.allclose(H7_sc[6], [0.375, 2.0 / 9.0], atol=1e-14), "Hand-checked i=6 Halton point must equal (3/8, 2/9)"
assert np.allclose(H7_sc, sf.halton(7, 2), atol=1e-14), "Scratch Halton must match sf.halton"

S32 = sf.sobol(32, 4)
assert np.isclose(warnock_l2_star_scratch(S32), sf.l2_star_discrepancy(S32), atol=1e-14)
# Check dyadic 1-D net balance at N = 32: every interval [m/32, (m+1)/32) for m=0..31 contains exactly 1 Sobol point
for col_j in range(4):
    bins_32 = np.floor(S32[:, col_j] * 32.0).astype(int)
    assert sorted(bins_32.tolist()) == list(range(32)), f"Sobol N=32 column {col_j} must hit all 32 dyadic strata"

print(f"Verified 1-D centered 2-point L2* = {1 / np.sqrt(48):.6f}, Halton(i=6) = {H7_sc[6].round(4).tolist()}, and exact 32-stratum Sobol dyadic balance.")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Comparing Space-Filling Criteria and Surrogates on the 5-D Simulator (`simulator_lhs.csv`)
#
# First, we benchmark five $n = 32$ run designs in $[0, 1]^2$ across all three geometric metrics (`sf.min_distance`, `sf.l2_star_discrepancy`, and `sf.max_correlation`), including the 2-D projection of a 32-run $2^5$ corner factorial scaled to $[0.05, 0.95]^5$. Next, we perform Morris elementary-effects global sensitivity screening on `models.simulator_5d` and compare the 21-term quadratic polynomial surrogate against our length-scale-tuned Gaussian-process surrogate on the 30-run `simulator_lhs.csv` benchmark dataset.

# %%
n_bench = 32
X_proj25 = (fa.full_factorial(5)[:, :2] + 1.0) * 0.45 + 0.05  # 32 runs projected onto (x1, x2) -> only 4 distinct points
bench_designs = {
    "2^5 corners projected (2-D)": X_proj25,
    "Uniform random": R(18).random((n_bench, 2)),
    "Random LHS": sf.latin_hypercube(n_bench, 2, R(19)),
    "Maximin LHS (3000 swaps)": sf.maximin_lhs(n_bench, 2, R(20), n_iter=3000),
    "Halton (bases 2, 3)": sf.halton(n_bench, 2),
    "Sobol (dyadic N = 32)": sf.sobol(n_bench, 2),
}

print("Space-filling metrics for n = 32 runs projected onto [0, 1]^2:")
table(
    [
        (nm, len(np.unique(np.round(Xd, 8), axis=0)), sf.min_distance(Xd), sf.l2_star_discrepancy(Xd), sf.max_correlation(Xd))
        for nm, Xd in bench_designs.items()
    ],
    ["design", "unique 2-D pts", "min distance d_min", "L2* discrepancy", "max |corr|"],
    "%.4f",
)

# Morris elementary-effects screening on models.simulator_5d (r = 16 trajectories x 6 solves = 96 fast evaluations)
rng_morris = R(2026)
r_traj, delta_m = 16, 0.25
ee_mat = np.empty((r_traj, 5))
grid_base = np.linspace(0.0, 0.75, 4)
for m_i in range(r_traj):
    x_curr = rng_morris.choice(grid_base, size=5)
    y_curr = models.simulator_5d(x_curr)
    for j in rng_morris.permutation(5):
        x_next = x_curr.copy()
        x_next[j] += delta_m
        y_next = models.simulator_5d(x_next)
        ee_mat[m_i, j] = (y_next - y_curr) / delta_m
        x_curr, y_curr = x_next, y_next

mu_star = np.mean(np.abs(ee_mat), axis=0)
sigma_ee = np.std(ee_mat, axis=0, ddof=1)
assert mu_star[4] == 0.0 and sigma_ee[4] == 0.0, "Morris screening must identify x5 as identically inert"
assert sigma_ee[3] < 1e-12 and np.isclose(mu_star[3], 5.0, atol=1e-12), "x4 has pure constant linear slope +5.0"

# Surrogate comparison on the 30-run simulator_lhs.csv dataset
sim_df = pd.read_csv(datasets.path("simulator_lhs.csv"), comment="#")
X_sim = sim_df[["x1", "x2", "x3", "x4", "x5"]].to_numpy(float)
y_sim = sim_df["y"].to_numpy(float)

terms_q5 = linmod.polynomial_terms(5, 2)
M_q5 = linmod.polynomial_matrix(X_sim, terms_q5)
fit_q5 = linmod.fit(M_q5, y_sim, [linmod.term_name(t, ["x1", "x2", "x3", "x4", "x5"]) for t in terms_q5])
loo_quad_rmse = float(np.sqrt(fit_q5["press"] / len(y_sim)))
y_loo_quad = y_sim - fit_q5["resid"] / (1.0 - fit_q5["hat"])

# Tune GP length scale over 4 active inputs (x1..x4) vs all 5 inputs by LOO-RMSE
best_ls_5d = min(np.linspace(0.25, 1.0, 31), key=lambda ls: gp_rbf_loo_rmse(X_sim, y_sim, ls)[0])
loo_gp5_rmse, y_loo_gp5 = gp_rbf_loo_rmse(X_sim, y_sim, best_ls_5d)
best_ls_4d = min(np.linspace(0.25, 1.0, 31), key=lambda ls: gp_rbf_loo_rmse(X_sim[:, :4], y_sim, ls)[0])
loo_gp4_rmse, y_loo_gp4 = gp_rbf_loo_rmse(X_sim[:, :4], y_sim, best_ls_4d)

assert loo_gp4_rmse < 0.55 * loo_quad_rmse, "4-D active-subspace GP surrogate must cut quadratic LOO-RMSE by >45%"

print("\nMorris global sensitivity screening (96 trajectory evaluations on models.simulator_5d):")
table(
    [(f"x{j + 1}", mu_star[j], sigma_ee[j], ["nonlinear x1*x2", "nonlinear x1*x2", "quadratic (x3-0.5)^2", "pure linear 5*x4", "strictly inert"][j]) for j in range(5)],
    ["input", "mu* (mean |EE|)", "sigma_EE", "diagnosed role"],
    "%.3f",
)
print(
    f"\n30-run simulator_lhs.csv LOO-RMSE: 21-term quadratic = {loo_quad_rmse:.3f}, "
    f"5-D GP = {loo_gp5_rmse:.3f}, pruned 4-D GP (dropping inert x5) = {loo_gp4_rmse:.3f}"
)

# %% [markdown]
# Notice the synergy between Morris screening and surrogate fitting on a tight 30-run budget:
#
# 1. Quadratic polynomial bias ( $21$ terms on $30$ runs): Fitting all $21$ second-order monomials in 5 variables leaves only $30 - 21 = 9$ residual degrees of freedom, wastes $6$ parameters on the inert coordinate $x_5$, and still suffers $\text{LOO-RMSE} = 2.56$ because a second-degree polynomial cannot bend tightly enough to follow the $\sin(\pi x_1 x_2)$ ridge across $[0, 1]^2$.
# 2. **Active-subspace Gaussian-process gain:** Pruning inert $x_5$ prevents spurious Euclidean distance inflation $\Delta x_5^2$ inside the radial kernel $\exp(-\frac{1}{2}\lVert \mathbf{x} - \mathbf{x}' \rVert_2^2 / \ell^2)$, dropping 30-run leave-one-out error from $2.56$ (quadratic) and $1.31$ (5-D GP) down to $1.18$ (4-D GP) without running a single additional CFD simulation.
#
# ### Publication Visuals: Space-Filling Geometries, Discrepancy Scaling, Screening, and Surrogates

# %%
# Figure 1: 2x2 grid (ncols = 2) comparing design geometries, progressive Sobol nesting, and log-log L2* scaling
fig, axes = figure(2, 2, width=8.2, height=6.8)

# Panel (a): Uniform random vs Projected 2^5 factorial collapse
ax_a = axes[0, 0]
X_rand32 = bench_designs["Uniform random"]
ax_a.scatter(X_rand32[:, 0], X_rand32[:, 1], s=32, color=COLORS["coral"], edgecolors=COLORS["ink"], lw=0.6, label="Uniform random (32)")
ax_a.scatter(
    X_proj25[:, 0],
    X_proj25[:, 1],
    s=95,
    marker="s",
    facecolors="none",
    edgecolors=COLORS["indigo"],
    lw=1.8,
    label="$2^5$ projected (4 unique)",
)
ax_a.set_xlim(-0.03, 1.03)
ax_a.set_ylim(-0.03, 1.03)
ax_a.set_aspect("equal")
ax_a.set_xlabel("Normalized input $x_1$")
ax_a.set_ylabel("Normalized input $x_2$")
ax_a.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
panel_label(ax_a, "(a)", "Random clumping & factorial collapse")

# Panel (b): Maximin LHS (n = 32) showing 1/32 strata and maximized minimum separation
ax_b = axes[0, 1]
X_mm32 = bench_designs["Maximin LHS (3000 swaps)"]
for edge in np.linspace(0.0, 1.0, 9):
    ax_b.axhline(edge, color=COLORS["muted"], ls=":", lw=0.45, alpha=0.45)
    ax_b.axvline(edge, color=COLORS["muted"], ls=":", lw=0.45, alpha=0.45)
ax_b.scatter(X_mm32[:, 0], X_mm32[:, 1], s=34, color=COLORS["cobalt"], edgecolors="white", lw=0.5, zorder=4, label=f"Maximin LHS ($d_{{\\min}}={sf.min_distance(X_mm32):.2f}$)")
ax_b.set_xlim(-0.03, 1.03)
ax_b.set_ylim(-0.03, 1.03)
ax_b.set_aspect("equal")
ax_b.set_xlabel("Normalized input $x_1$")
ax_b.set_ylabel("Normalized input $x_2$")
ax_b.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
panel_label(ax_b, "(b)", "Maximin LHS (exact 1-D stratification)")

# Panel (c): Progressive dyadic Sobol sequence (first 16, next 16 -> 32, next 32 -> 64)
ax_c = axes[1, 0]
S64 = sf.sobol(64, 2)
for edge in (0.25, 0.50, 0.75):
    ax_c.axhline(edge, color=COLORS["muted"], ls="--", lw=0.55, alpha=0.55)
    ax_c.axvline(edge, color=COLORS["muted"], ls="--", lw=0.55, alpha=0.55)
ax_c.scatter(S64[32:64, 0], S64[32:64, 1], s=24, marker="^", color=COLORS["sky"], edgecolors=COLORS["cerulean"], lw=0.6, label="Runs 33-64 (+32)")
ax_c.scatter(S64[16:32, 0], S64[16:32, 1], s=32, marker="s", color=COLORS["coral"], edgecolors=COLORS["ink"], lw=0.5, label="Runs 17-32 (+16)")
ax_c.scatter(S64[:16, 0], S64[:16, 1], s=42, marker="o", color=COLORS["indigo"], edgecolors="white", lw=0.5, label="Runs 1-16 (initial)")
ax_c.set_xlim(-0.03, 1.03)
ax_c.set_ylim(-0.03, 1.03)
ax_c.set_aspect("equal")
ax_c.set_xlabel("Normalized input $x_1$")
ax_c.set_ylabel("Normalized input $x_2$")
ax_c.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
panel_label(ax_c, "(c)", "Progressive dyadic Sobol nesting")

# Panel (d): Log-log Warnock L2* discrepancy convergence in k = 3 dimensions across dyadic N = 8..512
ax_d = axes[1, 1]
ns_dyadic = np.array([8, 16, 32, 64, 128, 256, 512])
d_rand = [np.mean([sf.l2_star_discrepancy(R(100 + s_).random((int(nv), 3))) for s_ in range(8)]) for nv in ns_dyadic]
d_lhs = [np.mean([sf.l2_star_discrepancy(sf.latin_hypercube(int(nv), 3, R(200 + s_))) for s_ in range(8)]) for nv in ns_dyadic]
d_halt = [sf.l2_star_discrepancy(sf.halton(int(nv), 3)) for nv in ns_dyadic]
d_sob = [sf.l2_star_discrepancy(sf.sobol(int(nv), 3)) for nv in ns_dyadic]

ax_d.loglog(ns_dyadic, d_rand, "o--", color=COLORS["coral"], lw=1.5, label="Uniform random")
ax_d.loglog(ns_dyadic, d_lhs, "s-", color=COLORS["cerulean"], lw=1.6, label="Random LHS")
ax_d.loglog(ns_dyadic, d_halt, "^-", color=COLORS["plum"], lw=1.6, label="Halton ($k=3$)")
ax_d.loglog(ns_dyadic, d_sob, "D-", color=COLORS["indigo"], lw=1.8, label="Sobol ($k=3$)")
slope_triangle(ax_d, x0=40.0, y0=0.075, slope=-0.5, width_decades=0.45, label="$-1/2$", above=True)
slope_triangle(ax_d, x0=45.0, y0=0.017, slope=-1.0, width_decades=0.45, label="$-1$", above=False)
ax_d.set_xlabel("Number of simulator runs $n$ (log scale)")
ax_d.set_ylabel("Warnock $L_2^{\\ast}$ discrepancy (log scale)")
ax_d.legend(loc="lower left", fontsize=7.3)
panel_label(ax_d, "(d)", "MC $n^{-1/2}$ vs QMC $n^{-1}$ discrepancy")

show_figure(fig, "ch18_space_filling_geometries_and_discrepancy")

# %%
# Figure 2: 1x2 paired visual — (a) Morris (mu*, sigma) screening plane; (b) LOO-CV parity comparison
fig, axes = figure(1, 2, width=8.4, height=3.7)

cols5 = palette(5)
offsets_txt = [(0.38, -0.55), (0.38, 0.35), (-1.25, -0.70), (-1.1, 0.50), (0.38, 0.45)]
for j in range(5):
    axes[0].scatter([mu_star[j]], [sigma_ee[j]], s=72, color=cols5[j], edgecolors=COLORS["ink"], lw=0.9, zorder=5)
    axes[0].annotate(
        f"$x_{j + 1}$",
        xy=(mu_star[j], sigma_ee[j]),
        xytext=(mu_star[j] + offsets_txt[j][0], sigma_ee[j] + offsets_txt[j][1]),
        fontsize=9.2,
        fontweight="bold",
        color=COLORS["ink"],
    )

axes[0].plot([0, 16.0], [0, 16.0], ":", color=COLORS["muted"], lw=0.9, label="$\\sigma_j = \\mu_j^{\\ast}$ (strong nonlinearity)")
axes[0].axhline(0.0, color=COLORS["muted"], ls="--", lw=0.8)
axes[0].set_xlim(-0.8, 16.5)
axes[0].set_ylim(-1.2, 16.2)
axes[0].set_xlabel("Morris overall importance $\\mu_j^{\\ast}$ (output units)")
axes[0].set_ylabel("Nonlinearity / interaction SD $\\sigma_j$ (output units)")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Morris global sensitivity screening")

# Panel (b): Leave-one-out cross-validated parity plot on the 30-run simulator_lhs.csv dataset
lims = [2.8, 18.2]
axes[1].plot(lims, lims, "--", color=COLORS["ink"], lw=1.1, label="Exact parity ($\\hat{y}_{(-i)} = y_i$)")
axes[1].scatter(
    y_sim,
    y_loo_quad,
    s=38,
    marker="s",
    color=COLORS["coral"],
    edgecolors=COLORS["ink"],
    lw=0.6,
    alpha=0.85,
    label=f"5-D Quadratic (LOO = {loo_quad_rmse:.2f})",
)
axes[1].scatter(
    y_sim,
    y_loo_gp4,
    s=44,
    marker="o",
    color=COLORS["cobalt"],
    edgecolors="white",
    lw=0.6,
    zorder=5,
    label=f"4-D Pruned GP (LOO = {loo_gp4_rmse:.2f})",
)
axes[1].set_xlim(lims)
axes[1].set_ylim(lims)
axes[1].set_aspect("equal")
axes[1].set_xlabel("True deterministic simulator output $y_i$")
axes[1].set_ylabel("Leave-one-out prediction $\\hat{y}_{(-i)}(\\mathbf{x}_i)$")
axes[1].legend(loc="upper left", fontsize=7.5)
panel_label(axes[1], "(b)", "30-run surrogate LOO cross-validation")

show_figure(fig, "ch18_simulator_screening_and_surrogates")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a–b) (Tier 1 exact point-set geometry):** Panel `(a)` contrasts two failure modes in $n = 32$ runs: uniform random points leave large unprobed voids and tight clusters ( $d_{\min} = 0.017$ ), while projecting a 32-run $2^5$ corner factorial onto two active inputs collapses all $32$ runs onto $4$ corners ( $8$ fold wasted overlap, $d_{\min} = 0.000$ ). Panel `(b)` shows how Morris–Mitchell pairwise exchange inside centered LHS pushes $d_{\min}$ up to $0.145$ while keeping all $32$ strata along $x_1$ and $x_2$ strictly occupied.
# - **Figure 1(c–d) (Tier 1 QMC nesting and asymptotic convergence):** Panel `(c)` illustrates progressive dyadic Sobol refinement: runs `1–16` (indigo circles) place exactly one run inside each of the $4 \times 4$ dashed elementary boxes, runs `17–32` (coral squares) bisect every box cleanly, and runs `33–64` (sky triangles) refine to $64$ strata without moving any prior point. Panel `(d)` confirms the Koksma–Hlawka scaling gap in $k = 3$ dimensions: random and basic LHS decay along the $-1/2$ slope triangle, whereas Halton and Sobol follow the quasi-Monte Carlo $-1$ power law.
# - **Figure 2(a) (Tier 1 deterministic sensitivity audit):** The Morris $(\mu_j^{\ast}, \sigma_j)$ plane cleanly diagnoses all five inputs of `models.simulator_5d`: $x_5$ sits identically at $(0, 0)$ (strictly inert); $x_4$ sits on the horizontal axis at $(\mu_4^{\ast} = 5.0, \sigma_4 = 0.0)$ (pure linear drift $+5 x_4$ ); $x_3$ has high $\mu_3^{\ast}$ and high $\sigma_3$ from its symmetric bowl $20(x_3 - 0.5)^2$; and $(x_1, x_2)$ sit together in the high $\mu^{\ast}$, high $\sigma$ quadrant from their coupled $\sin(\pi x_1 x_2)$ ridge.
# - **Figure 2(b) (Tier 2 surrogate cross-validation):** Compares held-out LOO predictions across the 30 runs of `simulator_lhs.csv`. The 21-term quadratic polynomial scatters widely around the parity line ( $\text{LOO-RMSE} = 2.56$ ), whereas dropping the inert coordinate $x_5$ and fitting a smooth squared-exponential Gaussian-process kernel tracks the sinusoidal ridge tightly ( $\text{LOO-RMSE} = 1.18$ ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Numerical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | **Solver crash on run 1 of `sf.sobol` / `sf.halton`** | Unshifted sequence starts at $\mathbf{x}_0 = (0, \dots, 0)$ (zero thickness, zero flow, singular BC) | Map $[0, 1]^k$ strictly to positive physical bounds `[lo, hi]` via `sf.scale(X, bounds)` with `lo > 0`, or apply a Cranley–Patterson shift `(X + u) % 1` |
# | Reporting OLS p-values or in-sample $R^2$ for deterministic GP/polynomial surrogates | No random error exists ( $\sigma_\varepsilon^2 = 0$ ); residuals are systematic model bias, and interpolators have $R_{\text{train}}^2 \equiv 1$ | Always report leave-one-out RMSE ( $\sqrt{PRESS / n}$ ) or RMSE on an independent space-filling validation set |
# | Diagonal striping in Halton designs for $k \ge 10$ | Consecutive prime bases $(p_{j}, p_{j+1})$ step linearly in lockstep for $n < p_j p_{j+1}$ | Audit `sf.max_correlation(X)`; switch to `sf.maximin_lhs` or scrambled `sf.sobol` for $k > 6$ |
# | **Inert inputs degrading Gaussian-process / RBF interpolation** | Isotropic Euclidean distance $\lVert \mathbf{x} - \mathbf{x}' \rVert_2^2$ adds random $\Delta x_{\text{inert}}^2$, making nearby active states appear far apart | Screen first with Morris $(\mu_j^{\ast}, \sigma_j)$ or fit coordinate-wise ARD (automatic relevance determination) length scales $\ell_1, \dots, \ell_k$ |
#
# ### Key Takeaways
#
# - Because deterministic simulators have zero pure-error variance ( $s_{\text{PE}}^2 \equiv 0$ ), replication, randomization, and blocking buy zero statistical precision; every run must explore a distinct input vector with non-collapsing 1-D and 2-D projections.
# - Maximin Latin hypercubes pair exact $1/n$ one-dimensional stratification with maximized pairwise separation for fixed-budget campaigns, whereas dyadic Sobol $(N = 2^m)$ nets allow progressive run-by-run budget expansion with $\mathcal{O}((\ln N)^k / N)$ star discrepancy.
# - Pairing space-filling designs with screening (to prune inert coordinates) and smooth kernel/Gaussian-process surrogates validated by LOO-RMSE lays the direct foundation for sequential Bayesian optimization.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: A colleague generates a 20-point Latin hypercube in 2 dimensions and notices all 20 points fall along the line $x_2 = x_1$. Is that legally a Latin hypercube, and how does `sf.maximin_lhs` prevent it?</strong></summary>
#
# Yes — setting permutation $\pi_2 = \pi_1$ still places exactly one point inside each of the 20 intervals $[m/20, (m+1)/20)$ on both $x_1$ and $x_2$, satisfying McKay–Beckman–Conover's 1-D definition despite having $\rho_{12} = 1.0$ and huge empty triangles off the diagonal. `sf.maximin_lhs` swaps entries within individual columns whenever $d_{\min}(\mathbf{X})$ grows, breaking collinear alignments and spreading points across the full 2-D square while preserving exact 1-D stratification.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Why should you prefer $N = 32$ or $N = 64$ runs over $N = 30$ or $N = 50$ runs when sampling a deterministic simulator with a Sobol sequence?</strong></summary>
#
# Sobol sequences are base-2 digital $(t, m, k)$ nets constructed by recursive binary bisection. At dyadic lengths $N = 2^m$ ( $16, 32, 64, \dots$ ), every elementary dyadic sub-box of volume $2^{-m}$ achieves exact uniform point count; truncating midway at $N = 30$ or $50$ leaves $2$ missing boxes or $18$ over-represented boxes, sacrificing up to a factor of two in $L_2^{\ast}$ balance.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: In Morris screening, input $A$ yields $(\mu_A^{\ast} = 8.0, \sigma_A = 0.0)$ while input $B$ yields $(\mu_B^{\ast} = 8.0, \sigma_B = 9.5)$ and $\bar{\mathrm{EE}}_B \approx 0.1$. Why would a naive signed average $\bar{\mathrm{EE}}_B$ miss input $B$ completely?</strong></summary>
#
# If $f(\mathbf{x})$ has a symmetric U-shaped bowl in $x_B$ (such as $20(x_3 - 0.5)^2$ in `models.simulator_5d`), finite-difference slopes $\mathrm{EE}_B$ are strongly negative for $x_B < 0.5$ and strongly positive for $x_B > 0.5$, cancelling to $\bar{\mathrm{EE}}_B \approx 0$ when averaged with signs. Campolongo, Cariboni, and Saltelli's (2007) absolute-value metric $\mu_B^{\ast} = \frac{1}{r}\sum \lvert \mathrm{EE} _B \rvert$ prevents sign cancellation while $\sigma_B = 9.5$ flags the strong curvature.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Complete the three exercises below and check your derivations and diagnostics against the [Worked Solutions](../solutions/18_solutions.ipynb).
#
# 1. **[Verify] Multi-seed surrogate benchmark across Maximin LHS, Cranley–Patterson shifted Sobol, and Uniform Random designs:** Over $25$ independent random seeds ( $n = 32$ runs in $[0, 1]^5$ evaluated on `models.simulator_5d`), compute the 1,024-point out-of-sample Sobol test-grid RMSE of both the 21-term quadratic polynomial surrogate and the 4-D active-subspace Gaussian-process surrogate ( $\ell = 0.55$, nugget $10^{-4}$ ), alongside in-sample GP LOO-RMSE, for (a) `sf.maximin_lhs(32, 5, rng, 1000)`, (b) Cranley–Patterson randomly shifted dyadic Sobol `(sf.sobol(32, 5) + rng.uniform(size=5)) % 1.0`, and (c) uniform random `rng.random((32, 5))`. Verify that both space-filling designs achieve strictly lower mean and standard deviation of out-of-sample test RMSE than uniform random sampling on both surrogates, and explain why random twin clustering makes in-sample GP LOO-RMSE deceptively optimistic on random point sets.
# 2. [Diagnose] Diagnosing high-dimensional Halton prime correlation striping ( $k = 14, n = 40$ ): Generate an unscrambled 40-point Halton design in $k = 14$ dimensions using `sf.halton(40, 14)` (whose 13th and 14th coordinates use primes $p_{13} = 41$ and $p_{14} = 43$ ). Compute `sf.max_correlation` and inspect the $(x_{13}, x_{14})$ projection: verify quantitatively that $\operatorname{Corr}(x_{13}, x_{14}) > 0.99$ in Halton, whereas a 40-run `sf.maximin_lhs(40, 14, R(2026), 3000)` keeps `sf.max_correlation < 0.30`.
# 3. **[Extend] Quasi-Monte Carlo vs. Monte Carlo integration of the 5-D simulator mean:** By analytical integration over $[0, 1]^5$, prove that the exact mean of $f(\mathbf{x}) = 10\sin(\pi x_1 x_2) + 20(x_3 - 0.5)^2 + 5 x_4$ reduces to the entire cosine integral $\operatorname{Cin}(\pi) = \int_0^{\pi} \frac{1 - \cos t}{t}\mathrm{d}t$ via $\mu_{\text{exact}} = \frac{10}{\pi}\operatorname{Cin}(\pi) + \frac{5}{3} + \frac{5}{2}$, evaluate $\mu_{\text{exact}}$ to 12 digits by 64-node Gauss–Legendre quadrature, and verify across dyadic budgets $N \in \{16, 32, 64, 128, 256, 512\}$ that 20-replicate Cranley–Patterson randomized Sobol integration error decays nearly as $\mathcal{O}(N^{-1})$ and beats standard Monte Carlo RMSE by more than $5\times$ at $N = 512$.
#
# ### References
#
# - Halton, J. H. (1960). On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals. *Numerische Mathematik*, 2(1), 84–90.
# - Sobol', I. M. (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Computational Mathematics and Mathematical Physics*, 7(4), 86–112.
# - Warnock, T. T. (1972). Computational investigations of low-discrepancy point sets. In *Applications of Number Theory to Numerical Analysis* (pp. 319–343). Academic Press.
# - McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code. *Technometrics*, 21(2), 239–245.
# - Sacks, J., Welch, W. J., Mitchell, T. J., & Wynn, H. P. (1989). Design and analysis of computer experiments. *Statistical Science*, 4(4), 409–423.
# - Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. *Technometrics*, 33(2), 161–174.
# - Morris, M. D., & Mitchell, T. J. (1995). Exploratory designs for computational experiments. *Journal of Statistical Planning and Inference*, 43(3), 381–402.
# - Santner, T. J., Williams, B. J., & Notz, W. I. (2018). *The Design and Analysis of Computer Experiments* (2nd ed.). Springer.
