# %% [markdown]
# # 13 · Multiple Comparisons and Planned Contrasts
#
# When an omnibus one-way ANOVA $F$ test rejects equality of treatment means, it establishes only that the $k$ factor levels are not all identical—it does not identify which specific recipes differ, whether a new operating setpoint outperforms a qualified plant baseline, or whether the response follows a linear or quadratic physical trend. Running unadjusted two-sample $t$ tests across all $\binom{k}{2}$ pairs inflates the familywise probability of at least one false-positive discovery far above the nominal $5\%$ risk. Choosing the right post-ANOVA inference tool aligns statistical protection directly with the structure of the engineering question while distinguishing statistical detectability from practical process significance.
#
# **Prerequisites:** Chapter 12 ([12_random_and_mixed_effects_anova.ipynb](./12_random_and_mixed_effects_anova.ipynb)).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Quantify** familywise error rate (FWER) inflation across $m = \binom{k}{2}$ pairwise tests and control it via Bonferroni, Holm's step-down procedure (`anova.holm`), Tukey's studentized-range HSD (`anova.tukey_hsd`), Dunnett's control-comparison multivariate $t$ (`anova.dunnett`), and Scheffé's all-contrasts bound (`anova.scheffe`).
# 2. **Compute** the studentized-range cumulative distribution by Gauss-Legendre order-statistic quadrature and Dunnett's equicorrelated critical constant ( $\rho_{ij} = 1/2$ for balanced groups) from scratch in NumPy.
# 3. **Construct** pre-planned orthogonal linear contrasts (`anova.contrast`) that partition $SS_{\text{treatment}}$ into single-degree-of-freedom mechanistic trend components with full statistical power.
# 4. **Distinguish** statistical significance ( $p < \alpha$ ) from practical engineering significance by comparing simultaneous confidence intervals against a physical specification threshold.
#
# ### Engineering Context
#
# In semiconductor reactive-ion plasma etching (`models.plasma_etch_one_way`, Montgomery 2017, Example 3.1), silicon-nitride wafers are etched in a single-wafer chamber at $k = 4$ radio-frequency (RF) cathode power levels ( $160, 180, 200, 220\text{ W}$ ), with $n = 5$ independent wafers processed in randomized order per power level ( $N = 20$, residual degrees of freedom $\nu = N - k = 16$ ). Etch rate is measured in angstroms per minute ( $\text{\AA min}^{-1}$ ). The one-way ANOVA rejects equal etch rates decisively ( $F = 66.80$ against $MS_E = 333.70\text{ (\AA/min)}^2$ ). Depending on how the experiment was chartered, fab engineers ask four distinct follow-up questions:
#
# - **Unstructured recipe selection (all pairs):** Which among all $\binom{4}{2} = 6$ pairs of power levels differ reliably? (Tukey's HSD or Holm's step-down test.)
# - **Baseline qualification (treatments vs. control):** If $160\text{ W}$ is the legacy production baseline, which of the $k - 1 = 3$ higher power settings exceed baseline by at least $\Delta_{\text{prac}} = 25\text{ \AA min}^{-1}$ (the minimum throughput gain required to justify extra chamber cleaning)? (Dunnett's procedure.)
# - **Exploratory data snooping (arbitrary post-hoc groups):** After viewing the wafer means, an engineer averages the three lower powers and compares them against $220\text{ W}$. (Scheffé's projection bound.)
# - **Mechanistic power scaling (pre-planned trend):** Because RF levels are equally spaced by $20\text{ W}$, does etch rate scale linearly with plasma power or accelerate quadratically at high ionization density? (Orthogonal polynomial contrasts.)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Choosing the Right Post-ANOVA Procedure: Six-Method Decision Table
#
# Different multiple-comparison methods are not interchangeable patches for the same problem; each procedure protects a specific *family of engineering questions*, trading generality of protection against confidence-interval width:
#
# | Engineering Goal | Family of Comparisons Tested | Recommended Procedure | Simultaneous CIs? | Relative Width ( $k = 4, \nu = 16$ ) |
# | :--- | :--- | :--- | :--- | :--- |
# | Test pre-registered mechanistic trends or splits | $1$ to $k - 1$ pre-specified orthogonal contrasts | **Planned Orthogonal Contrasts** (`anova.contrast`) | Individual $(1-\alpha)$ CIs (no multiplicity inflation) | $1.00\times$ ( $2.120 \operatorname{SE}$ ) |
# | Qualify $k - 1$ new recipes against $1$ plant baseline | $k - 1$ treatment-vs-control pairs | **Dunnett's Test** (`anova.dunnett`) | Yes (exact equicorrelated multivariate $t$ ) | $1.22\times$ ( $2.587 \operatorname{SE}_{\text{pair}}$ ) |
# | Rank and bound every pair of candidate recipes | All $m = \binom{k}{2}$ pairwise differences | **Tukey's HSD** (`anova.tukey_hsd`) | Yes (exact studentized range) | $1.35\times$ ( $2.861 \operatorname{SE}_{\text{pair}}$ ) |
# | Maximize test power across $m$ hypotheses (no CIs needed) | Any family of $m$ raw $p$ values | **Holm's Step-Down** (`anova.holm`) | No (sequential rejection / adjusted $p$ values) | N/A (uniformly beats Bonferroni) |
# | Bound a custom shortlist of $m$ pre-chosen contrasts | Any fixed list of $m$ linear contrasts | **Bonferroni** (`anova.bonferroni`) | Yes (Boole union bound at $\alpha / m$ ) | $1.42\times$ ( $3.008 \operatorname{SE}_{\text{pair}}$ for $m = 6$ ) |
# | Explore post-hoc multi-group averages after seeing data | Infinitely many contrasts $\sum_{i=1}^k c_i \mu_i = 0$ | **Scheffé's Bound** (`anova.scheffe`) | Yes (Cauchy-Schwarz $F$ projection) | $1.47\times$ ( $3.117 \operatorname{SE}_{\text{pair}}$ ) |
#
# ### Familywise Error Rate Inflation and Step-Down Bounds
#
# Consider testing a family of $m$ null hypotheses $H_{0,1}, \dots, H_{0,m}$ (for all pairwise comparisons among $k$ treatments, $m = \binom{k}{2} = k(k-1)/2$ ). The **Familywise Error Rate (FWER)** is the probability of making *at least one* Type I false discovery across the entire family when all true differences are zero. If $m$ tests were independent at per-comparison level $\alpha$, FWER would grow as $1 - (1 - \alpha)^m$ (reaching $53.7\%$ for $k = 6, m = 15$ at $\alpha = 0.05$ ); for dependent tests sharing a pooled variance estimate $MS_E$, Boole's union inequality bounds the worst-case FWER:
#
# $$
# \mathrm{FWER}_{\text{ind}} = 1 - (1 - \alpha)^m, \qquad \mathrm{FWER} = \mathbb{P}\left(\bigcup_{l=1}^{m} E_l\right) \le \sum_{l=1}^{m} \mathbb{P}(E_l). \tag{13.1}
# $$
#
# Setting each individual test to $\alpha / m$ yields **Bonferroni's** simultaneous intervals $\bar{y} _i - \bar{y} _j \pm t_{1 - \alpha/(2m), \nu}\operatorname{SE} _{ij}$, where $\operatorname{SE} _{ij} = \sqrt{MS_E(n_i^{-1} + n_j^{-1})}$.
# **Holm (1979)** proved that one can control FWER $\le \alpha$ under *any* correlation structure with strictly greater power than Bonferroni by ordering the raw two-sided $p$ values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$ and comparing $p_{(r)}$ sequentially against $\alpha / (m - r + 1)$, stopping at the first non-rejection (equivalently reporting step-down adjusted $p$ values $\tilde{p} _{(r)} = \max_{1 \le j \le r} \min\left[1, (m - j + 1)p_{(j)}\right]$ ).
#
# ### Tukey's Studentized Range and Honest Significant Difference
#
# Bonferroni treats the $m = \binom{k}{2}$ pairwise $t$ statistics as worst-case disjoint events, ignoring their strong algebraic coupling (for instance, $(\bar{y} _1 - \bar{y} _3) = (\bar{y} _1 - \bar{y} _2) + (\bar{y} _2 - \bar{y} _3)$ ). Under the complete null $\mu_1 = \dots = \mu_k = \mu$ with balanced sample size $n$, *every* pairwise difference $\lvert \bar{y} _i - \bar{y} _j \rvert$ exceeds a threshold $c$ if and only if the single extreme span $\max_i \bar{y} _i - \min_i \bar{y} _i$ exceeds $c$. Dividing by the single-mean standard error $\sqrt{MS_E / n}$ defines **Tukey's studentized range** $Q$:
#
# $$
# Q = \frac{\max_{1 \le i \le k} \bar{y}_i - \min_{1 \le i \le k} \bar{y}_i}{\sqrt{MS_E / n}}, \qquad \mathbb{P}(Q \le q) = \mathbb{E}_S\left[k \int_{-\infty}^{\infty} \phi(z)\left(\Phi(z) - \Phi(z - q S)\right)^{k-1} dz\right], \tag{13.2}
# $$
#
# where $\phi$ and $\Phi$ are the standard normal density and CDF, and $S = \sqrt{\chi_\nu^2 / \nu}$ is independent of the means.
#
# **Plain-English Probability Reading of Equation (13.2):** Conditional on a fixed realization of the noise scale $S$, standardize the $k$ independent group means into $Z_1, \dots, Z_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$. For the range $\max_i Z_i - \min_i Z_i$ not to exceed $q S$:
# 1. Pick which of the $k$ sample means happens to be the largest ( $k$ mutually exclusive, equally likely choices, explaining the prefactor $k$ ).
# 2. Integrate over every possible height $z \in (-\infty, \infty)$ of that winning maximum mean, weighted by its Gaussian density $\phi(z)$.
# 3. Require all remaining $k - 1$ independent standardized means to land inside the window $[z - q S, z]$ —below the maximum $z$, yet no farther than $q S$ below it—which happens with probability $[\Phi(z) - \Phi(z - q S)]^{k-1}$.
#
# Averaging that inner integral over the chi distribution of $S = \sqrt{\chi_\nu^2 / \nu}$ produces the exact studentized-range CDF. Note the normalization carefully: $Q$ divides by $\sqrt{MS_E / n}$ rather than the two-sample difference error $\sqrt{2 MS_E / n}$, so for $k = 2$ groups $q_{1-\alpha; 2, \nu} = \sqrt{2} t_{1-\alpha/2, \nu}$. For general group sizes $n_i$, the **Tukey-Kramer** simultaneous $(1-\alpha)$ intervals are:
#
# $$
# \bar{y}_i - \bar{y}_j \pm \frac{q_{1-\alpha; k, \nu}}{\sqrt{2}} \sqrt{MS_E\left(\frac{1}{n_i} + \frac{1}{n_j}\right)} = \bar{y}_i - \bar{y}_j \pm q_{1-\alpha; k, \nu}\sqrt{\frac{MS_E}{2}\left(\frac{1}{n_i} + \frac{1}{n_j}\right)}, \tag{13.3}
# $$
#
# reducing for equal $n$ to $\mathrm{HSD} = q_{1-\alpha; k, \nu}\sqrt{MS_E / n}$ with exact FWER $= \alpha$.
#
# ### Dunnett's Equicorrelated Multivariate $t$ Control Comparisons
#
# When $k - 1$ treatments ( $i = 2, \dots, k$ ) are compared solely against a designated control ( $i = 1$ ), only $k - 1$ intervals are needed. Because every contrast $D_i = \bar{y} _i - \bar{y} _1$ subtracts the *same* control mean $\bar{y}_1$, any two numerators share covariance $\operatorname{Cov}(D_i, D_j) = \operatorname{Var}(\bar{y} _1) = \sigma^2 / n_1$, giving positive correlation
#
# $$
# \rho_{ij} = \sqrt{\frac{n_i n_j}{(n_1 + n_i)(n_1 + n_j)}} \quad (i \neq j), \qquad \rho_{ij} = \frac{1}{2} \quad (\text{when } n_1 = n_2 = \dots = n_k = n). \tag{13.4}
# $$
#
# Writing $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{R})$ with $R_{ij} = \rho_{ij}$ and $S = \sqrt{\chi_\nu^2 / \nu}$, **Dunnett's (1955)** two-sided critical value $d_{1-\alpha; k-1, \nu}$ satisfies $\mathbb{P}\left(\max_{2 \le i \le k} \lvert Z_i \rvert / S \le d_{1-\alpha; k-1, \nu}\right) = 1 - \alpha$, yielding narrower intervals $\bar{y} _i - \bar{y} _1 \pm d_{1-\alpha; k-1, \nu}\operatorname{SE} _{i1}$ than either Tukey or $(k-1)$ pair Bonferroni.
#
# ### Planned Orthogonal Contrasts and Scheffé's Projection Bound
#
# A linear combination $\Gamma = \sum_{i=1}^k c_i \mu_i$ is a **contrast** when $\sum_{i=1}^k c_i = 0$. Its unbiased estimator $\hat{\Gamma} = \sum_{i=1}^k c_i \bar{y} _i$ has standard error, $t$ statistic, and 1-df sum of squares
#
# $$
# \operatorname{SE}(\hat{\Gamma}) = \sqrt{MS_E \sum_{i=1}^{k} \frac{c_i^2}{n_i}}, \qquad t_0 = \frac{\hat{\Gamma}}{\operatorname{SE}(\hat{\Gamma})}, \qquad SS_C = \frac{\left(\sum_{i=1}^k c_i \bar{y}_i\right)^2}{\sum_{i=1}^k c_i^2 / n_i}. \tag{13.5}
# $$
#
# Notice that $t_0$ and $SS_C$ are invariant to rescaling $\mathbf{c}$ by any nonzero constant, whereas $\hat{\Gamma}$ scales linearly with $\mathbf{c}$. Two contrasts $\mathbf{c}$ and $\mathbf{d}$ are **orthogonal** when $\sum_{i=1}^k c_i d_i / n_i = 0$. Any complete basis of $k - 1$ mutually orthogonal contrasts $\mathbf{c} _1, \dots, \mathbf{c} _{k-1}$ partitions the treatment sum of squares exactly:
#
# $$
# SS_{\text{treatment}} = \sum_{r=1}^{k-1} SS_{C_r}. \tag{13.6}
# $$
#
# When a single contrast is specified *prior* to inspecting the data, $\hat{\Gamma} \pm t_{1-\alpha/2, \nu}\operatorname{SE}(\hat{\Gamma})$ requires no multiplicity penalty. Conversely, if contrasts are chosen *after* snooping the sample means, maximizing $SS_C / MS_E$ over all vectors $\mathbf{c} \perp \mathbf{1}$ via Cauchy-Schwarz yields $\sup_{\mathbf{c} \perp \mathbf{1}} [SS_C / MS_E] = SS_{\text{treatment}} / MS_E = (k - 1)F$. Taking square roots produces **Scheffé's (1953)** simultaneous interval valid across *every* conceivable contrast:
#
# $$
# \hat{\Gamma} \pm \sqrt{(k - 1) F_{1-\alpha; k-1, \nu}}   \operatorname{SE}(\hat{\Gamma}). \tag{13.7}
# $$
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $y_{ij}, \bar{y} _i$ | Wafer silicon-nitride etch rate and power-group mean | $\text{\AA min}^{-1}$ |
# | $P_i$ | RF cathode power setpoint ( $160, 180, 200, 220$ ) | $\text{W}$ |
# | $k, n_i, \nu$ | Number of treatments, replicates in group $i$, and error df $N - k$ | Dimensionless integers |
# | $m$ | Family size of pairwise comparisons $\binom{k}{2} = k(k-1)/2$ | Dimensionless integer |
# | $Q, q_{1-\alpha; k, \nu}$ | Tukey studentized-range statistic and $(1-\alpha)$ quantile | Dimensionless ( $> 0$ ) |
# | $\rho_{ij}, d_{1-\alpha; k-1, \nu}$ | Dunnett control-contrast correlation and critical multiplier | Dimensionless ( $\rho = 1/2$ if balanced) |
# | $\mathbf{c}, \hat{\Gamma}, SS_C$ | Contrast vector ( $\sum c_i = 0$ ), estimated contrast, and 1-df SS | Dimensionless, $\text{\AA min}^{-1}$, $(\text{\AA/min})^2$ |
#
# ### Worked Arithmetic Example (Hand Check)
#
# On Montgomery's plasma etching data ( $k = 4$, $n = 5$, $\nu = 16$, $MS_E = 333.70\text{ (\AA/min)}^2$ ), the four sample means are $\bar{\mathbf{y}} = [551.2, 587.4, 625.4, 707.0]\text{ \AA min}^{-1}$ and $SS_{\text{treatment}} = 66870.55\text{ (\AA/min)}^2$:
#
# 1. **Half-width ladder at 95 percent confidence:** The single-mean standard error is $\sqrt{333.70 / 5} = 8.1695\text{ \AA min}^{-1}$ and the pairwise-difference standard error is $\operatorname{SE}_{\text{pair}} = \sqrt{2 \times 333.70 / 5} = 11.5534\text{ \AA min}^{-1}$. Multiplying $\operatorname{SE}_{\text{pair}}$ by each procedure's standardized multiplier gives:
#    - Unprotected Fisher LSD ( $t_{0.975, 16} = 2.1199$ ): $\pm 24.49\text{ \AA min}^{-1}$
#    - Dunnett vs. $160\text{ W}$ control ( $d_{0.95; 3, 16} \approx 2.59$ ): $\pm 29.9\text{ \AA min}^{-1}$ ( $2.5875 \times 11.5534 = 29.89\text{ \AA min}^{-1}$ )
#    - Tukey HSD ( $q_{0.95; 4, 16} / \sqrt{2} = 4.0461 / \sqrt{2} = 2.8610$ ): $\pm 33.05\text{ \AA min}^{-1}$
#    - Bonferroni ( $m = 6$, $t_{1 - 0.025/6, 16} = 3.0083$ ): $\pm 34.76\text{ \AA min}^{-1}$
#    - Scheffé ( $\sqrt{3 F_{0.95; 3, 16}} = \sqrt{3 \times 3.2389} = 3.1171$ ): $\pm 36.01\text{ \AA min}^{-1}$
# 2. **Planned linear power contrast:** With $\mathbf{c}_{\text{lin}} = [-3, -1, +1, +3]^{\top}$, $\hat{\Gamma}_{\text{lin}} = -3(551.2) - 587.4 + 625.4 + 3(707.0) = 505.4\text{ \AA min}^{-1}$, $\sum c_i^2 / 5 = 20 / 5 = 4.0$, $\operatorname{SE}(\hat{\Gamma}_{\text{lin}}) = \sqrt{333.70 \times 4.0} = 36.5349\text{ \AA min}^{-1}$, $t_0 = 505.4 / 36.5349 = 13.833$, and $SS_{\text{lin}} = 505.4^2 / 4.0 = 63857.29\text{ (\AA/min)}^2$, accounting for $63857.29 / 66870.55 = 95.49\%$ of all variation across the four RF setpoints.

# %%
from engdoe import anova as an, models, special as sf

pe = models.plasma_etch_one_way()
ow_pe = an.one_way(pe["groups"])
se_pair = np.sqrt(2.0 * ow_pe["ms_error"] / 5.0)

th_pe = an.tukey_hsd(pe["groups"])
dn_pe = an.dunnett(pe["groups"], control=0, n_mc=250_000, rng=R(0))
bf_pe = an.bonferroni(pe["groups"])
sc_pe = an.scheffe(pe["groups"])
ls_pe = an.fisher_lsd(pe["groups"])
lin_pe = an.contrast(pe["groups"], [-3, -1, 1, 3])

assert np.isclose(ow_pe["ms_error"], 333.70, atol=1e-10)
assert np.isclose(th_pe["hsd_equal_n"], th_pe["q"] * np.sqrt(333.70 / 5.0), atol=1e-12)
assert ls_pe["t"] * se_pair < dn_pe["critical"] * se_pair < th_pe["hsd_equal_n"] < bf_pe["t"] * se_pair < sc_pe["multiplier"] * se_pair
assert np.isclose(lin_pe["estimate"] ** 2 / 4.0, 63857.29, atol=1e-8)

table(
    [
        ("Fisher LSD (unprotected)", ls_pe["t"], ls_pe["t"] * se_pair),
        ("Dunnett (3 vs 160 W control)", dn_pe["critical"], dn_pe["critical"] * se_pair),
        ("Tukey HSD (all 6 pairs)", th_pe["q"] / np.sqrt(2.0), th_pe["hsd_equal_n"]),
        ("Bonferroni (m = 6 pairs)", bf_pe["t"], bf_pe["t"] * se_pair),
        ("Scheffe (all contrasts)", sc_pe["multiplier"], sc_pe["multiplier"] * se_pair),
    ],
    ["Procedure", "Multiplier (x SE_pair)", "95% Half-width (A/min)"],
    fmt="%.4f",
)

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# To remove all mystery from special quantile tables, we implement three core algorithms in pure NumPy:
# 1. **Gauss-Legendre quadrature for the Studentized Range CDF** in Equation (13.2), inverted by bisection to obtain $q_{0.95; 4, 16}$. Mapping $80$ Gauss-Legendre nodes from $[-1, +1]$ onto $z \in [-7.5, +7.5]$ captures $> 1 - 10^{-13}$ of the standard normal density $\phi(z)$, while mapping $s = \sqrt{\chi_\nu^2 / \nu} \in [0.15, 2.6]$ covers virtually the entire support of the chi scale density for $\nu \ge 4$, yielding five-digit accuracy without adaptive infinite-interval integration.
# 2. **Cholesky multivariate-t simulation for Dunnett's critical multiplier** in Equation (13.4).
# 3. **Holm's step-down sequential p-value adjustment**, verified against `anova.holm`.

# %%
def scratch_studentized_range_cdf(q: float, k: int, nu: int, n_quad: int = 80) -> float:
    """Evaluate Eq. (13.2) via 2-D Gauss-Legendre quadrature over standard normal z and chi scale s."""
    zn, zw = np.polynomial.legendre.leggauss(n_quad)
    z = 7.5 * zn
    wz = 7.5 * zw
    phi_z = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    Phi_z = sf.norm_cdf(z)

    # Integrate s = sqrt(chi2_nu / nu) over [0.15, 2.6] where chi density concentrates for nu >= 4
    sn, sw = np.polynomial.legendre.leggauss(n_quad)
    s = 0.5 * (2.6 - 0.15) * sn + 0.5 * (2.6 + 0.15)
    ws = 0.5 * (2.6 - 0.15) * sw
    log_fs = np.log(2.0) + 0.5 * nu * np.log(0.5 * nu) + (nu - 1.0) * np.log(s) - 0.5 * nu * (s * s) - np.array([math.lgamma(0.5 * nu)])
    fs = np.exp(log_fs)

    # Broadcast (s, z) grid: shape (n_quad, n_quad)
    diff_cdf = Phi_z[None, :] - sf.norm_cdf(z[None, :] - q * s[:, None])
    inner_s = k * np.sum(wz[None, :] * phi_z[None, :] * (diff_cdf ** (k - 1)), axis=1)
    return float(np.sum(ws * fs * inner_s))


def scratch_holm_adjust(p_raw: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values matching anova.holm."""
    m = len(p_raw)
    order = np.argsort(p_raw)
    p_adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * float(p_raw[idx])))
        p_adj[idx] = running_max
    return p_adj


# Bisection for q(0.95; k=4, nu=16)
lo_q, hi_q = 2.0, 6.0
for _ in range(45):
    mid_q = 0.5 * (lo_q + hi_q)
    if scratch_studentized_range_cdf(mid_q, 4, 16) < 0.95:
        lo_q = mid_q
    else:
        hi_q = mid_q
q_scratch = 0.5 * (lo_q + hi_q)

# Cholesky equicorrelated multivariate-t for Dunnett (k - 1 = 3, rho = 0.5, nu = 16)
g_dn = R(42)
R_equi = 0.5 * np.ones((3, 3)) + 0.5 * np.eye(3)
L_chol = np.linalg.cholesky(R_equi)
Z_corr = g_dn.standard_normal((250_000, 3)) @ L_chol.T
S_chi = np.sqrt(g_dn.chisquare(16, size=250_000) / 16.0)
d_scratch = float(np.quantile(np.max(np.abs(Z_corr), axis=1) / S_chi, 0.95))

# Verify Holm adjustment on moderately noisy synthetic 4-group data
synth_grps = [R(90 + i).normal(loc=0.8 * i, scale=1.0, size=5) for i in range(4)]
hm_lib = an.holm(synth_grps)
raw_ps = np.array([row[3] for row in hm_lib["comparisons"]])
adj_ps_lib = np.array([row[4] for row in hm_lib["comparisons"]])

assert np.isclose(q_scratch, th_pe["q"], atol=1e-4)
assert np.isclose(d_scratch, dn_pe["critical"], atol=1.5e-2)
assert np.allclose(scratch_holm_adjust(raw_ps), adj_ps_lib, atol=1e-12)

print(f"Studentized-range q(0.95; 4, 16): scratch = {q_scratch:.5f} | engdoe = {th_pe['q']:.5f}")
print(f"Dunnett critical d(0.95; 3, 16) : scratch = {d_scratch:.4f}  | engdoe = {dn_pe['critical']:.4f}")
print(f"Holm adjusted p-values          : {np.round(adj_ps_lib, 4).tolist()} (raw: {np.round(raw_ps, 4).tolist()})")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **The square-root-of-two studentized-range scaling trap:** Standard tables and `special.studentized_range_ppf` define $Q$ relative to the *single-mean* error $\sqrt{MS_E / n}$, whereas two-sample $t$, Bonferroni, Dunnett, and Scheffé multipliers scale the *difference* error $\sqrt{2 MS_E / n}$. Multiplying $q_{1-\alpha; k, \nu}$ by $\sqrt{2 MS_E / n}$ without dividing by $\sqrt{2}$ over-widens Tukey intervals by $41.4\%$.
# > - **Protected Fisher LSD fails under partial nulls:** A widespread textbook heuristic ("Fisher's Protected LSD") runs unadjusted pairwise $t$ tests whenever the omnibus ANOVA $F$ is significant. While this caps complete-null FWER near $5\%$, it breaks down whenever *one* treatment (e.g., $220\text{ W}$ ) truly differs from the rest: the omnibus $F$ then rejects near $100\%$ of the time, leaving pairwise comparisons among the remaining $k - 1$ identical recipes completely unprotected (Exercise 1).
# > - **Data-snooped contrasts masquerading as planned contrasts:** Testing $\mathbf{c} = [1, 1, 1, -3]^{\top}$ with an unadjusted $t_{1-\alpha/2, \nu}$ quantile is valid *only* if $\mathbf{c}$ was written in the experimental protocol before observing $\bar{\mathbf{y}}$. Selecting $\mathbf{c}$ after seeing that $220\text{ W}$ jumped upward implicitly maximizes over contrast space and requires Scheffé's multiplier $\sqrt{(k-1)F_{1-\alpha; k-1, \nu}}$.
# > - **Heteroscedastic treatment variances:** All pooled $MS_E$ intervals assume $\sigma_1^2 = \dots = \sigma_k^2$. If high-power plasma etching exhibits $4\times$ higher wafer-to-wafer variance than low-power etching, pooled $MS_E$ understates uncertainty at high power and overstates it at low power; apply variance-stabilizing transformations or Welch-Games-Howell unpooled degrees of freedom.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Workflow A: Simultaneous Intervals, Practical Equivalence, and FWER Scaling
#
# On the RF plasma wafer dataset, every adjacent $20\text{ W}$ power step is statistically significant ( $p < 0.05$ even under Scheffé). Yet process engineering asks a sharper question: *does stepping from the $160\text{ W}$ baseline to $180\text{ W}$ guarantee at least $\Delta_{\text{prac}} = 25\text{ \AA min}^{-1}$ of throughput gain?* Let us inspect the simultaneous $95\%$ intervals alongside a Monte Carlo FWER audit across $k \in \{3, 4, 6, 8, 10\}$ treatments.

# %%
# Pairwise intervals on plasma etching + FWER simulation across group counts k = 3..10
pair_labels = []
diffs, tukey_lo, tukey_hi, scheffe_lo, scheffe_hi = [], [], [], [], []
for (i, j, d_ij, t_lo, t_hi, _), (_, _, _, s_lo, s_hi, _) in zip(th_pe["comparisons"], sc_pe["comparisons"]):
    pair_labels.append(f"{pe['levels'][j]} - {pe['levels'][i]} W")
    # Flip sign so j > i represents higher power minus lower power (positive etch-rate gain)
    diffs.append(-d_ij)
    tukey_lo.append(-t_hi)
    tukey_hi.append(-t_lo)
    scheffe_lo.append(-s_hi)
    scheffe_hi.append(-s_lo)

k_grid = [3, 4, 6, 8, 10]
n_per_grp = 5
n_fwer_mc = 700
fwer_lsd, fwer_tukey, fwer_bonf, fwer_scheffe = [], [], [], []

for k_g in k_grid:
    nu_g = k_g * (n_per_grp - 1)
    m_g = k_g * (k_g - 1) // 2
    # Express all critical thresholds in units of (max mean - min mean) / sqrt(MS_E / n)
    c_lsd = np.sqrt(2.0) * float(sf.t_ppf(0.975, nu_g))
    c_tuk = float(sf.studentized_range_ppf(0.95, k_g, nu_g))
    c_bon = np.sqrt(2.0) * float(sf.t_ppf(1.0 - 0.025 / m_g, nu_g))
    c_sch = np.sqrt(2.0 * (k_g - 1) * float(sf.f_ppf(0.95, k_g - 1, nu_g)))

    Y_mc = R(7000 + k_g).standard_normal((n_fwer_mc, k_g, n_per_grp))
    means_mc = Y_mc.mean(axis=2)
    s_pool = np.sqrt(Y_mc.var(axis=2, ddof=1).mean(axis=1))
    q_stat = np.ptp(means_mc, axis=1) / (s_pool / np.sqrt(n_per_grp))

    fwer_lsd.append(100.0 * float(np.mean(q_stat > c_lsd)))
    fwer_tukey.append(100.0 * float(np.mean(q_stat > c_tuk)))
    fwer_bonf.append(100.0 * float(np.mean(q_stat > c_bon)))
    fwer_scheffe.append(100.0 * float(np.mean(q_stat > c_sch)))

assert fwer_lsd[-1] > 55.0
assert 2.5 <= fwer_tukey[-1] <= 7.5

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

y_idx = np.arange(len(pair_labels))
diffs_arr = np.array(diffs)
tuk_hw = diffs_arr - np.array(tukey_lo)
sch_hw = diffs_arr - np.array(scheffe_lo)

axes[0].axvspan(0.0, 25.0, color=COLORS["peach"], alpha=0.80, label=r"Sub-spec gain ($< 25$ $\mathrm{\AA}$/min)")
axes[0].axvline(0.0, color=COLORS["ink"], lw=0.9)
axes[0].axvline(25.0, color=COLORS["carmine"], ls="--", lw=1.2)
axes[0].errorbar(diffs_arr, y_idx + 0.12, xerr=tuk_hw, fmt="o", color=COLORS["cobalt"], capsize=3.2, label="Tukey 95% HSD")
axes[0].errorbar(diffs_arr, y_idx - 0.12, xerr=sch_hw, fmt="s", color=COLORS["plum"], capsize=3.2, label="Scheffé 95% bound")
axes[0].set_yticks(y_idx)
axes[0].set_yticklabels(pair_labels)
axes[0].set_xlabel(r"Etch-rate increase $\Delta y$ ($\mathrm{\AA}$ min$^{-1}$)")
axes[0].set_xlim(-10.0, 208.0)
axes[0].set_ylim(-1.95, 5.55)
axes[0].legend(loc="lower right", ncol=1, **leg_kw)
panel_label(axes[0], "(a)", "Statistical vs practical significance")

axes[1].plot(k_grid, fwer_lsd, "s-", color=COLORS["crimson"], lw=1.8, label="Unprotected Fisher LSD")
axes[1].plot(k_grid, fwer_tukey, "o-", color=COLORS["cobalt"], lw=1.8, label="Tukey HSD (exact)")
axes[1].plot(k_grid, fwer_bonf, "^--", color=COLORS["cerulean"], lw=1.6, label="Bonferroni")
axes[1].plot(k_grid, fwer_scheffe, "d:", color=COLORS["plum"], lw=1.6, label="Scheffé (pairwise)")
axes[1].axhline(5.0, color=COLORS["muted"], ls="--", lw=1.0, label="Nominal FWER = 5.0%")
axes[1].set_xlabel(r"Number of treatment groups $k$ (-)")
axes[1].set_ylabel("Empirical null FWER (%)")
axes[1].set_xticks(k_grid)
axes[1].set_ylim(0.0, 72.0)
axes[1].legend(loc="upper left", **leg_kw)
panel_label(axes[1], "(b)", "Pairwise FWER scaling with k")

show_figure(fig, "ch13_multiplicity_intervals_and_fwer")

# %% [markdown]
# ### Workflow B: Orthogonal Polynomial Trend Contrasts and Critical Multiplier Scaling
#
# Because RF power levels $P = (160, 180, 200, 220)\text{ W}$ are spaced uniformly at $\Delta P = 20\text{ W}$, coding $u_i = (P_i - 190) / 10$ maps the four powers onto $u = [-3, -1, +1, +3]^{\top}$. Notice how the orthogonal polynomial basis and regression divisors in Cell 11 arise directly from the moments of $u$:
# - **Linear polynomial:** For $p_1(u) = u$, $\sum_{i=1}^4 u_i = 0$ and $\sum_{i=1}^4 u_i^2 = 9 + 1 + 1 + 9 = 20$, so $\mathbf{c}_{\text{lin}} = [-3, -1, +1, +3]^{\top}$, the mean squared coordinate is $\overline{u^2} = 20 / 4 = 5.0$, and the orthogonal linear slope is $\hat{b} _1 = (\mathbf{c} _{\text{lin}}^{\top}\bar{\mathbf{y}}) / 20$.
# - **Centered quadratic polynomial:** For $p_2(u) = u^2 - \overline{u^2} = u^2 - 5$, evaluating $u^2 - 5$ at $u = [\pm 3, \pm 1]$ gives $[+4, -4, -4, +4]^{\top} = 4\mathbf{c}_{\text{quad}}$, where $\mathbf{c}_{\text{quad}} = [+1, -1, -1, +1]^{\top}$ is reduced to coprime integers. Its orthogonal projection slope onto $p_2(u) = u^2 - 5$ is therefore $\hat{b} _2 = (4\mathbf{c} _{\text{quad}}^{\top}\bar{\mathbf{y}}) / \sum_{i=1}^4 (\pm 4)^2 = 4(\mathbf{c} _{\text{quad}}^{\top}\bar{\mathbf{y}}) / 64 = (\mathbf{c} _{\text{quad}}^{\top}\bar{\mathbf{y}}) / 16$.
# - **Cubic lack-of-fit polynomial:** The contrast $\mathbf{c}_{\text{cub}} = [-1, +3, -3, +1]^{\top}$ captures the remaining 1-df lack of fit to a parabola, completing the exact partition $SS_{\text{treatment}} = SS_{\text{lin}} + SS_{\text{quad}} + SS_{\text{cub}}$.

# %%
ortho_contrasts = [
    ("Linear trend", np.array([-3.0, -1.0, 1.0, 3.0])),
    ("Quadratic curvature", np.array([1.0, -1.0, -1.0, 1.0])),
    ("Cubic lack-of-fit", np.array([-1.0, 3.0, -3.0, 1.0])),
]

contrast_rows = []
ss_parts = []
for nm, c_vec in ortho_contrasts:
    rc = an.contrast(pe["groups"], c_vec)
    ss_c = rc["estimate"] ** 2 / float(np.sum(c_vec**2 / 5.0))
    ss_parts.append(ss_c)
    contrast_rows.append((nm, rc["estimate"], rc["se"], rc["t"], rc["p"], ss_c, 100.0 * ss_c / ow_pe["ss_treatment"]))

assert np.isclose(sum(ss_parts), ow_pe["ss_treatment"], atol=1e-10)
table(contrast_rows, ["Contrast", "Estimate (A/min)", "SE", "t", "p-value", "SS_C", "% of SS_trt"], fmt="%.4f")

# Fit continuous linear and quadratic trend curves in physical RF power P (W) for visualization
P_levels = np.array(pe["levels"], dtype=float)
u_coded = (P_levels - 190.0) / 10.0  # [-3, -1, +1, +3]
P_dense = np.linspace(156.0, 224.0, 120)
u_dense = (P_dense - 190.0) / 10.0

y_bar_pe = ow_pe["means"]
b0_p = float(np.mean(y_bar_pe))
b1_p = float(ortho_contrasts[0][1] @ y_bar_pe) / 20.0
b2_p = float(ortho_contrasts[1][1] @ y_bar_pe) / 16.0

y_fit_lin = b0_p + b1_p * u_dense
y_fit_quad = b0_p + b1_p * u_dense + b2_p * (u_dense**2 - 5.0)

# Critical multiplier scaling C_0.05(k) (in units of SE_pair) for k = 2..10 with n = 5 per group
k_seq = np.arange(2, 11)
mult_plan, mult_dunn, mult_tuk, mult_bonf, mult_sch = [], [], [], [], []
for kv in k_seq:
    nu_v = int(kv * 4)
    mv = int(kv * (kv - 1) // 2)
    mult_plan.append(float(sf.t_ppf(0.975, nu_v)))
    mult_tuk.append(float(sf.studentized_range_ppf(0.95, int(kv), nu_v)) / np.sqrt(2.0))
    mult_bonf.append(float(sf.t_ppf(1.0 - 0.025 / mv, nu_v)))
    mult_sch.append(np.sqrt((kv - 1) * float(sf.f_ppf(0.95, kv - 1, nu_v))))
    # Equicorrelated Dunnett multiplier (rho = 0.5, kv - 1 comparisons)
    R_k = 0.5 * np.ones((kv - 1, kv - 1)) + 0.5 * np.eye(kv - 1)
    Lk = np.linalg.cholesky(R_k)
    gk = R(800 + int(kv))
    Zk = gk.standard_normal((80_000, kv - 1)) @ Lk.T
    Sk = np.sqrt(gk.chisquare(nu_v, 80_000) / nu_v)
    mult_dunn.append(float(np.quantile(np.max(np.abs(Zk), axis=1) / Sk, 0.95)))

fig, axes = figure(1, 2)

for idx_p, (pw, grp) in enumerate(zip(P_levels, pe["groups"])):
    axes[0].scatter(np.full(len(grp), pw) + np.linspace(-1.4, 1.4, len(grp)), grp, s=26, color=COLORS["cerulean"], alpha=0.85, label="Wafer observations" if idx_p == 0 else None)
axes[0].plot(P_dense, y_fit_lin, ls="--", lw=1.5, color=COLORS["cobalt"], label="Linear contrast (95.5% SS)")
axes[0].plot(P_dense, y_fit_quad, ls="-", lw=1.9, color=COLORS["crimson"], label="Linear + quadratic (99.3% SS)")
axes[0].scatter(P_levels, y_bar_pe, s=48, facecolor="white", edgecolor=COLORS["ink"], lw=1.5, zorder=4, label="Power-level means")
axes[0].set_xlabel(r"RF cathode power $P$ (W)")
axes[0].set_ylabel(r"Silicon-nitride etch rate ($\mathrm{\AA}$ min$^{-1}$)")
axes[0].set_xticks(P_levels)
axes[0].legend(loc="upper left", **leg_kw)
panel_label(axes[0], "(a)", "Orthogonal polynomial etch trends")

axes[1].plot(k_seq, mult_plan, "o-", color=COLORS["ink"], lw=1.5, label="Planned contrast (1 test)")
axes[1].plot(k_seq, mult_dunn, "s-", color=COLORS["cerulean"], lw=1.7, label=r"Dunnett ($k - 1$ vs control)")
axes[1].plot(k_seq, mult_tuk, "^-", color=COLORS["cobalt"], lw=1.8, label="Tukey HSD (all pairs)")
axes[1].plot(k_seq, mult_bonf, "v--", color=COLORS["coral"], lw=1.6, label="Bonferroni (all pairs)")
axes[1].plot(k_seq, mult_sch, "d:", color=COLORS["plum"], lw=1.7, label="Scheffé (all contrasts)")
axes[1].set_xlabel(r"Number of treatment groups $k$ ($n = 5$/group)")
axes[1].set_ylabel(r"95% critical multiplier ($\times\,\mathrm{SE}_{\mathrm{pair}}$)")
axes[1].set_xticks(k_seq)
axes[1].set_ylim(1.9, 4.9)
axes[1].legend(loc="upper left", **leg_kw)
panel_label(axes[1], "(b)", "Multiplicity penalty ladder")

show_figure(fig, "ch13_plasma_contrasts_and_trends")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)** compares Tukey HSD (cobalt circles) and Scheffé (plum squares) $95\%$ simultaneous confidence intervals for all six positive RF power steps against the peach practical-significance threshold ( $\Delta_{\text{prac}} = 25\text{ \AA min}^{-1}$ ). Although `180 - 160 W` ( $\Delta = 36.2\text{ \AA min}^{-1}$ ) and `200 - 180 W` ( $\Delta = 38.0\text{ \AA min}^{-1}$ ) exclude zero—proving a *statistically* real etch-rate rise—their lower confidence bounds dip to $+3.1$ and $+4.9\text{ \AA min}^{-1}$, deep inside the peach sub-specification zone. Only steps of $\ge 40\text{ W}$ (or stepping from $200$ to $220\text{ W}$, lower bound $+48.5\text{ \AA min}^{-1}$ ) guarantee $\Delta > 25\text{ \AA min}^{-1}$ with $95\%$ simultaneous confidence.
# - **Figure 1(b)** plots empirical null FWER from $700$ Monte Carlo realizations per $k$. Unprotected Fisher LSD already inflates FWER to $16.7\%$ at $k = 4$ (theoretical studentized-range tail $16.6\%$ ), reaches $34.7\%$ at $k = 6$, and reaches $60.1\%$ at $k = 10$; Tukey HSD holds $5\%$ across every $k$, whereas Bonferroni and Scheffé sacrifice power by sitting strictly below $5\%$.
# - **Figure 2(a)** overlays individual wafer measurements ( $\text{\AA min}^{-1}$ vs. $\text{W}$ ) with the 1-df linear contrast fit ( $95.49\%$ of $SS_{\text{treatment}}$ ) and the 2-df linear-plus-quadratic fit ( $95.49\% + 3.85\% = 99.35\%$ of $SS_{\text{treatment}}$, rounded to `99.3% SS` in the legend). The statistically significant quadratic contrast ( $t = 2.779, p = 0.0134$ ) captures the physical acceleration in radical dissociation efficiency between $200$ and $220\text{ W}$, while the negligible cubic remainder ( $0.65\%$ of $SS_{\text{treatment}}$, $t = 1.144, p = 0.2694$ ) is indistinguishable from wafer-to-wafer noise.
# - **Figure 2(b)** charts the standardized half-width multiplier $C_{0.05}(k)$ across $k = 2 \dots 10$: pre-planned contrasts pay zero multiplicity penalty, Dunnett grows slowly with $\ln(k-1)$, Tukey beats Bonferroni at every $k \ge 3$, and Scheffé scales as $\sqrt{k-1}$ —making Scheffé overly wide for pairwise checks yet unbeaten when exploring complex multi-group averages.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# 1. **Confusing tiny p-values with engineering importance:** With sufficient wafer replication, an etch-rate difference of $2\text{ \AA min}^{-1}$ yields $p < 0.001$ while being operationally irrelevant. Always plot simultaneous confidence intervals against physical process tolerances ( $\Delta_{\text{prac}}$ ) as in Figure 1(a).
# 2. **Using Scheffé for routine pairwise comparisons or Tukey for post-hoc group averages:** Match the tool to the family tested: **Dunnett** for treatments-vs-control, **Tukey HSD** (or **Holm** for hypothesis testing without intervals) for all pairs, **Planned Contrasts** for pre-registered mechanistic trends, and **Scheffé** exclusively for post-hoc multi-group contrasts.
# 3. **Applying symmetric balanced polynomial weights to unequally spaced setpoints:** The integer weights $[-3, -1, +1, +3]$ require equal spacing ( $160, 180, 200, 220\text{ W}$ ). If setpoints are unequally spaced (e.g., $150, 160, 200, 250\text{ W}$ ) or group sizes $n_i$ differ, construct orthogonal trend vectors via Gram-Schmidt orthogonalization against the inner product $\langle \mathbf{c}, \mathbf{d}\rangle = \sum_i c_i d_i / n_i$.
#
# ### Key Takeaways
#
# - Unadjusted pairwise $t$ tests across $k$ recipes inflate FWER toward $100\%$ as $k$ grows.
# - **Tukey's HSD** exploits the exact studentized-range distribution of $\bar{y} _{\max} - \bar{y} _{\min}$, delivering the narrowest simultaneous confidence intervals across all $\binom{k}{2}$ pairs.
# - **Dunnett's procedure** accounts for the $\rho = 1/2$ shared-control correlation, sharpening baseline comparisons.
# - **Holm's step-down procedure** uniformly dominates single-step Bonferroni without distributional independence assumptions.
# - **Pre-planned orthogonal contrasts** decompose $SS_{\text{treatment}}$ additively into 1-df physical trend hypotheses tested without multiplicity inflation.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why are Dunnett's k - 1 treatment-versus-control statistics correlated with rho = 1/2 instead of being independent?</strong></summary>
#
# Every comparison $D_i = \bar{y} _i - \bar{y} _1$ ( $i = 2, \dots, k$ ) subtracts the *same* random sample mean $\bar{y}_1$ of the control group. If random noise happens to pull $\bar{y}_1$ downward by $-10\text{ \AA min}^{-1}$, all $k - 1$ differences $D_2, \dots, D_k$ shift upward simultaneously by $+10\text{ \AA min}^{-1}$. With equal group sizes $n$, $\operatorname{Cov}(D_i, D_j) = \operatorname{Var}(\bar{y} _1) = \sigma^2 / n$ while $\operatorname{Var}(D_i) = 2\sigma^2 / n$, yielding $\rho_{ij} = (\sigma^2/n) / (2\sigma^2/n) = 1/2$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: When does Holm's step-down procedure reject strictly more hypotheses than Bonferroni?</strong></summary>
#
# Both procedures apply the exact same threshold $\alpha / m$ to the *smallest* raw $p$ value $p_{(1)}$, so they have identical FWER under the complete null. However, once $H_{(1)}$ is rejected as genuinely non-null, at most $m - 1$ true nulls can remain; Holm therefore tests $p_{(2)}$ against $\alpha / (m - 1)$, $p_{(3)}$ against $\alpha / (m - 2)$, and ultimately $p_{(m)}$ against $\alpha / 1 = \alpha$, whereas Bonferroni keeps testing every rank against the conservative $\alpha / m$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Suppose an omnibus ANOVA F test is significant at alpha = 0.05, yet Tukey's HSD finds zero significant pairwise differences. Is that a software bug?</strong></summary>
#
# No. By Equation (13.7), an omnibus $F$ rejection at level $\alpha$ guarantees only that *some* linear contrast $\mathbf{c}$ (such as the average of the two lowest groups versus the average of the two highest groups) is significant by **Scheffé's** test. Every individual pairwise contrast $\mu_i - \mu_j$ could fall slightly short of Tukey's HSD threshold even while a multi-group contrast crosses Scheffé's threshold.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Evaluate *Fisher's Protected LSD* (run unadjusted pairwise $t$ tests at $\alpha = 0.05$ *only* when the omnibus one-way $F$ test has $p < 0.05$ ) across $600$ Monte Carlo simulations for $k = 6$ recipes ( $n = 5$ wafers/recipe) under two scenarios: (a) the *complete null* $\boldsymbol{\mu} = (0, 0, 0, 0, 0, 0)$, and (b) a *partial null* $\boldsymbol{\mu} = (0, 0, 0, 0, 0, 4.5)$ where Recipe 6 has a strong real shift while Recipes $1 \dots 5$ are completely identical (counting a false discovery whenever *any* pair among the five identical Recipes $1 \dots 5$ is declared different). Verify that Protected LSD holds FWER $\le 7.5\%$ under (a), but suffers $> 25\%$ false-discovery FWER among the five identical recipes under (b), whereas Tukey HSD holds partial-null FWER $\le 6.5\%$.
# 2. **[Diagnose]** Construct a synthetic 5-recipe etching study ( $n = 5$ wafers/recipe, seed `R(1)`) with true means $\boldsymbol{\mu} = (500, 500, 518, 535, 560)\text{ \AA min}^{-1}$ and $\sigma = 11\text{ \AA min}^{-1}$. Apply `anova.bonferroni`, `anova.holm`, and `anova.tukey_hsd` across all $\binom{5}{2} = 10$ pairs, verify that every Holm adjusted $p$ value satisfies $\tilde{p} _{\text{Holm}} \le \min(1, 10 p_{\text{raw}})$ with strict inequality on at least $8$ of $10$ pairs, and identify the treatment pair rejected by Holm that single-step Bonferroni misses.
# 3. **[Extend]** When comparing $k - 1$ treatments ( $n_t$ wafers each) against a baseline control ( $n_0$ wafers) under a fixed total wafer budget $N = n_0 + (k - 1)n_t$, Finney's square-root allocation rule recommends oversampling the shared control via $n_0 / n_t \approx \sqrt{k - 1}$. For $k = 5$ ( $4$ treatments + $1$ control) and total budget $N = 30$ wafers, use `anova.dunnett` (or Cholesky multivariate $t$ simulation with exact unequal-size correlation Equation (13.4)) across control allocations $n_0 \in \{2, 6, 10, 14, 18\}$ (with balanced $n_t = (30 - n_0)/4$ ) at fixed $MS_E = 333.70$ to verify that $n_0 = 10$ ( $n_t = 5$, so $n_0 / n_t = 2 = \sqrt{4}$ ) achieves the *narrowest* Dunnett $95\%$ half-width $d_{0.95}\sqrt{MS_E(n_0^{-1} + n_t^{-1})}$, beating equal allocation ( $n_0 = n_t = 6$ ) by $> 3\%$.
#
# Full worked solutions with verification plots are available in [Worked Solutions](../solutions/13_solutions.ipynb).
#
# ### References
#
# - Dunnett, C. W. (1955). A multiple comparison procedure for comparing several treatments with a control. *Journal of the American Statistical Association*, 50(272), 1096-1121.
# - Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
# - Hsu, J. C. (1996). *Multiple Comparisons: Theory and Methods*. Chapman & Hall/CRC.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed.). Wiley, Chapter 3.
# - Scheffé, H. (1953). A method for judging all contrasts in the analysis of variance. *Biometrika*, 40(1-2), 87-104.
# - Tukey, J. W. (1953). *The Problem of Multiple Comparisons*. Unpublished manuscript, Princeton University; reprinted in *The Collected Works of John W. Tukey*, Vol. VIII (1994).
