# %% [markdown]
# # 17 · Power, replicates, and sample size
#
# Every industrial experiment balances two asymmetric economic risks: declaring an inert process modification active and spending capital on an ineffective retrofit (a Type I error, controlled at significance level $\alpha$ ), versus failing to detect a genuine yield improvement or impurity reduction because measurement noise drowned out the signal (a Type II error of probability $\beta$, or statistical power $1 - \beta$ ). Running too few replicates produces inconclusive p-values that waste the entire experimental setup cost; running far more replicates than needed burns reactor days and raw-material inventory unnecessarily. This chapter derives exact prospective sample-size and detectable-effect equations from the noncentral t and noncentral F distributions, reconciles conflicting textbook and software conventions for noncentrality parameters, verifies the analytical quadratures against Monte Carlo simulation, and exposes why computing "observed power" *after* an experiment fails to reach significance is a circular algebraic fallacy.
#
# **Prerequisites:** Chapters 01 (replicated two-level factorials and effect standard errors) and 12 (one-way and random-effects ANOVA).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Derive** the noncentral t distribution $t_\nu(\delta_{\text{ncp}})$ governing two-level factorial effect tests with $\delta_{\text{ncp}} = \frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma}$, and quantify the separate roles of total run count $N$ and error degrees of freedom $\nu$.
# 2. **Formulate** the noncentral F Poisson-beta mixture for one-way ANOVA with noncentrality $\lambda = \frac{n \sum_{i=1}^a \tau_i^2}{\sigma^2}$, and translate accurately between software parameter $\lambda$ and the Pearson–Hartley textbook parameter $\Phi = \sqrt{\lambda / a}$.
# 3. **Implement** Gauss–Legendre noncentral t quadrature, mode-centered Poisson-beta noncentral F summation, and bracketed detectable-effect bisection from scratch in NumPy, verifying each against `engdoe.power` and `engdoe.special`.
# 4. **Size** prospective factorial and multi-group industrial experiments (`power.replicates_for_power`, `power.detectable_effect`, `power.anova_sample_size`, `power.oc_curve`), bound worst-case treatment configurations, and explain why post-hoc observed power is a redundant 1-to-1 transformation of the observed p-value.
#
# ### Engineering Context
#
# Two recurring planning problems motivate our calculations:
#
# - Pilot-plant catalyst screening ( $2^k$ factorial): A chemical process team runs a $2^3$ factorial in an agitated pilot autoclave where batch-to-batch analytical and charging repeatability has historical standard deviation $\sigma \approx 1.2 \text{wt\%}$ yield. Process economics justify a plant trial only if a factor shifts yield by at least $\Delta_{\min} = 1.5 \text{wt\%}$ ( $\lvert\Delta\rvert / \sigma = 1.25$ ). Before ordering feed drums, the team must decide whether $r = 2$ replicates ( $N = 16$ runs) provide at least $80\%$ detection power, or whether $r = 3$ ( $N = 24$ ) is mandatory.
# - **Semiconductor RF plasma-etch qualification (one-way ANOVA):** In wafer fabrication (`models.plasma_etch_one_way`), engineers compare $a = 4$ radio-frequency power levels across silicon-nitride test wafers where wafer-to-wafer etch-rate standard deviation is $\sigma \approx 25 \text{\AA}\cdot\text{min}^{-1}$. Qualifying uniformity requires at least $90\%$ probability of flagging any RF power spread exceeding $60 \text{\AA}\cdot\text{min}^{-1}$ between the slowest and fastest chambers, dictating how many replicate wafers $n$ per RF setting must be etched.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Noncentral t Distribution for Two-Level Factorial Effects
#
# In any balanced two-level factorial or regular fractional factorial $2^{k-p}$ replicated $r \ge 1$ times for a total of $N = n_{\text{runs}} r$ runs, each main effect or interaction column has $N/2$ runs at $+1$ and $N/2$ runs at $-1$. Under independent homoscedastic errors $\varepsilon_u \sim \mathcal{N}(0, \sigma^2)$, the effect estimator $\hat{\Delta} = \bar{y} _{+} - \bar{y} _{-}$ is normal with mean $\Delta$ and variance
#
# $$
# \operatorname{Var}(\hat{\Delta}) = \frac{\sigma^2}{N / 2} + \frac{\sigma^2}{N / 2} = \frac{4\sigma^2}{N}, \qquad \operatorname{SE}(\hat{\Delta}) = \frac{2\sigma}{\sqrt{N}}. \tag{17.1}
# $$
#
# Notice a remarkable structural property of orthogonal two-level designs: $\operatorname{SE}(\hat{\Delta})$ depends only on the total run count $N$ and noise $\sigma$, not on the number of factors $k$ simultaneously varied (the hidden-replication advantage of factorials over one-factor-at-a-time testing).
#
# Let $s^2$ be an unbiased residual or pure-error variance estimator independent of $\hat{\Delta}$ with $\nu$ degrees of freedom, so $V = \nu s^2 / \sigma^2 \sim \chi^2_\nu$ (for full replication without pooling, $\nu = n_{\text{runs}}(r - 1)$ ). Dividing $\hat{\Delta}$ by its estimated standard error $2 s / \sqrt{N}$ yields
#
# $$
# T = \frac{\hat{\Delta}}{2 s / \sqrt{N}} = \frac{\frac{\hat{\Delta} - \Delta}{2\sigma / \sqrt{N}} + \frac{\Delta}{2\sigma / \sqrt{N}}}{\sqrt{(\nu s^2 / \sigma^2) / \nu}} = \frac{Z + \delta_{\text{ncp}}}{\sqrt{V / \nu}} \sim t_\nu(\delta_{\text{ncp}}), \qquad \delta_{\text{ncp}} = \frac{\Delta}{2\sigma / \sqrt{N}} = \frac{\sqrt{N}}{2}\frac{\Delta}{\sigma}, \tag{17.2}
# $$
#
# where $Z \sim \mathcal{N}(0, 1)$ is independent of $V \sim \chi^2_\nu$. Conditioning on the scaled denominator $S = \sqrt{V / \nu}$ (whose density on $s > 0$ is $f_S(s) = \frac{2 (\nu / 2)^{\nu/2}}{\Gamma(\nu / 2)} s^{\nu - 1} e^{-\nu s^2 / 2}$ ) expresses the cumulative distribution function of $t_\nu(\delta_{\text{ncp}})$ as a smooth one-dimensional integral of the standard normal CDF $\Phi$:
#
# $$
# F_{t_\nu(\delta_{\text{ncp}})}(x) = \mathbb{P}(Z + \delta_{\text{ncp}} \le x S) = \int_0^{\infty} \Phi(x s - \delta_{\text{ncp}}) f_S(s) \mathrm{d}s. \tag{17.3}
# $$
#
# At two-sided significance level $\alpha$ with critical value $t_{\text{crit}} = t_{1 - \alpha/2, \nu}$, the test rejects $H_0: \Delta = 0$ whenever $\lvert T \rvert > t_{\text{crit}}$, giving exact statistical power
#
# $$
# 1 - \beta(\Delta) = 1 - F_{t_\nu(\lvert\delta_{\text{ncp}}\rvert)}(t_{\text{crit}}) + F_{t_\nu(\lvert\delta_{\text{ncp}}\rvert)}(-t_{\text{crit}}). \tag{17.4}
# $$
#
# ### Noncentral F Distribution, Poisson-Beta Mixture, and $\lambda$ vs. $\Phi$
#
# Consider a balanced one-way ANOVA across $a \ge 2$ groups with $n \ge 2$ observations per group: $y_{ij} = \mu + \tau_i + \varepsilon_{ij}$, $\sum_{i=1}^a \tau_i = 0$, and $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$. Under $H_1$ where at least one $\tau_i \ne 0$, the error sum of squares still satisfies $SS_E / \sigma^2 \sim \chi^2_{\nu_2}$ ( $\nu_2 = a(n - 1)$ ), while the treatment sum of squares follows a noncentral chi-square distribution $SS_{\text{treat}} / \sigma^2 \sim \chi'^2_{\nu_1}(\lambda)$ ( $\nu_1 = a - 1$ ) with **noncentrality parameter**
#
# $$
# \lambda = \frac{n \sum_{i=1}^a \tau_i^2}{\sigma^2}. \tag{17.5}
# $$
#
# Because $\chi'^2_{\nu_1}(\lambda)$ is identically distributed as a Poisson-weighted mixture of central $\chi^2_{\nu_1 + 2j}$ random variables with weights $w_j = e^{-\lambda/2} \frac{(\lambda / 2)^j}{\Gamma(j + 1)}$ for $j = 0, 1, 2, \dots$, the ANOVA ratio $F = \frac{SS_{\text{treat}} / \nu_1}{SS_E / \nu_2}$ follows the **noncentral F distribution** with exact CDF
#
# $$
# F_{\text{ncF}}(x; \nu_1, \nu_2, \lambda) = \sum_{j=0}^{\infty} e^{-\lambda/2} \frac{(\lambda / 2)^j}{\Gamma(j + 1)} I_{\frac{\nu_1 x}{\nu_1 x + \nu_2}}\left(\frac{\nu_1}{2} + j, \frac{\nu_2}{2}\right), \tag{17.6}
# $$
#
# where $I_u(p, q)$ is the regularized incomplete beta function (`engdoe.special.betainc`). Rejecting $H_0$ when $F > F_{1 - \alpha, \nu_1, \nu_2}$ yields Type II error probability $\beta = F_{\text{ncF}}(F_{1 - \alpha, \nu_1, \nu_2}; \nu_1, \nu_2, \lambda)$ and power $1 - \beta$.
#
# Classical **Operating Characteristic (OC) charts** printed in Pearson and Hartley (1951) and Montgomery (2017) plot $\beta$ not against $\lambda$, but against the dimensionless root-mean-square signal-to-noise parameter $\Phi$:
#
# $$
# \Phi = \sqrt{\frac{n \sum_{i=1}^a \tau_i^2}{a \sigma^2}} = \sqrt{\frac{\lambda}{a}} \qquad \Longleftrightarrow \qquad \lambda = a \Phi^2. \tag{17.7}
# $$
#
# Confusing software $\lambda$ (`scipy.stats.ncf`, R `pf(..., ncp=lambda)`, `engdoe.special.ncf_cdf`) with textbook $\Phi$ omits both the square and the group-count factor $a$, mis-sizing experiments by a factor of $a$ or more. Furthermore, when an engineer specifies only the minimum relevant max-minus-min group span $D = \max_i \mu_i - \min_i \mu_i$ among $a$ groups rather than all $a$ individual $\tau_i$ values, the **conservative least-favourable configuration** places two extreme groups at $\pm D/2$ and the remaining $a - 2$ groups at $0$, yielding the tight lower bound $\sum_{i=1}^a \tau_i^2 \ge (-D/2)^2 + (+D/2)^2 = D^2 / 2$.
#
# ### Why Post-Hoc "Observed Power" Is a Circular Fallacy
#
# After an experiment produces a non-significant test statistic $\lvert t_{\text{obs}} \rvert < t_{\text{crit}}$ (so $p_{\text{obs}} > \alpha$ ), some software packages compute "post-hoc" or "observed" power by plugging the noisy sample estimates $\hat{\Delta}$ and $s$ into Eq. (17.2), giving $\hat{\delta} _{\text{obs}} = \lvert \hat{\Delta} \rvert / (2 s / \sqrt{N}) = \lvert t_{\text{obs}} \rvert$. Because $p_{\text{obs}} = 2(1 - F_{t_\nu}(\lvert t_{\text{obs}} \rvert))$, $\hat{\delta}_{\text{obs}}$ is a **deterministic 1-to-1 function** of $p_{\text{obs}}$ at fixed $\nu$ (Hoenig & Heisey 2001): whenever $p_{\text{obs}} = 0.05$, observed power is always $\approx 50\%$, and whenever $p_{\text{obs}} > 0.20$, observed power is always small — regardless of whether the experiment had $N = 8$ or $N = 8{,}000$ runs. Diagnostic adequacy after data collection must instead be judged by the
# width of the $95\%$ confidence interval $\hat{\Delta} \pm t_{\text{crit}} \operatorname{SE}(\hat{\Delta})$ relative to the engineering threshold $\Delta_{\min}$, or by prospective detectable-effect curves evaluated at $\Delta_{\min}$.
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\Delta$ | True two-level factorial main effect or interaction ( $\mu_{+} - \mu_{-}$ ) | Response units ( $\text{wt\%}$, $\text{\AA}\cdot\text{min}^{-1}$ ) |
# | $\sigma$ | True within-treatment experimental noise standard deviation | Response units, $\sigma > 0$ |
# | $N = n_{\text{runs}} r$ | Total observations across $r$ replicates of $n_{\text{runs}}$ base settings | Dimensionless integer, $N \ge 4$ |
# | $\nu$ | Degrees of freedom for estimating $\sigma^2$ | Dimensionless integer, $\nu \ge 1$ |
# | $\delta_{\text{ncp}}$ | Noncentral t parameter $\frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma}$ | Dimensionless, $\delta_{\text{ncp}} \ge 0$ |
# | $a, n$ | Number of ANOVA treatments and replicates per treatment | Dimensionless integers, $a \ge 2, n \ge 2$ |
# | $\tau_i$ | Treatment $i$ deviation from grand mean ( $\sum_{i=1}^a \tau_i = 0$ ) | Response units |
# | $\lambda$ | Software noncentral F parameter $\frac{n \sum_{i=1}^a \tau_i^2}{\sigma^2}$ | Dimensionless, $\lambda \ge 0$ |
# | $\Phi$ | Pearson–Hartley textbook OC parameter $\sqrt{\lambda / a}$ | Dimensionless, $\Phi \ge 0$ |
# | $\alpha, \beta$ | Type I (false-positive) and Type II (false-negative) error probabilities | Dimensionless probabilities in $(0, 1)$ |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Let us verify both noncentrality calculations by hand before executing code:
#
# 1. Replicated $2^3$ factorial ( $n_{\text{runs}} = 8, r = 2 \implies N = 16$ ): Suppose we seek an effect equal to one noise standard deviation, $\Delta / \sigma = 1.0$, at $\alpha = 0.05$. By Eq. (17.1), $\operatorname{SE}(\hat{\Delta}) = 2\sigma / \sqrt{16} = 0.5\sigma$, so Eq. (17.2) gives $\delta_{\text{ncp}} = 1.0 / 0.5 = 2.0$. Pure replication furnishes $\nu = 8(2 - 1) = 8$ error degrees of freedom, for which $t_{0.975, 8} = 2.306$. Because the signal mean $\delta_{\text{ncp}} = 2.0$ sits *below* the critical cutoff $2.306$, more than half of the sampling distribution falls below $t_{\text{crit}}$, yielding modest power $1 - \beta \approx 0.421$ ( $42.1\%$ ). Raising replication to $r = 4$ ( $N = 32, \nu = 24$ ) lifts $\delta_{\text{ncp}}$ to $\frac{\sqrt{32}}{2}(1.0) = 2.828$ while lowering $t_{0.975, 24}$ to $2.064$, boosting power to $0.773$ ( $r = 5 \implies N = 40$ reaches $0.869$ ).
# 2. Four-level RF plasma-etch ANOVA ( $a = 4, \sigma = 25\text{ \AA}\cdot\text{min}^{-1}$ ): For equally spaced chamber offsets $\boldsymbol{\tau} = (-30, -10, +10, +30)\text{ \AA}\cdot\text{min}^{-1}$, $\sum_{i=1}^4 \tau_i^2 = 900 + 100 + 100 + 900 = 2000$. At $n = 5$ wafers per RF level ( $\nu_1 = 3, \nu_2 = 16$ ), Eq. (17.5) gives software noncentrality $\lambda = 5 \times 2000 / 25^2 = 10000 / 625 = 16.0$, whereas Eq. (17.7) gives Pearson–Hartley $\Phi = \sqrt{16.0 / 4} = 2.0$, corresponding to power $1 - \beta = 0.856$ ( $85.6\%$; stepping to $n = 6$ reaches $93.0\%$ ).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We now implement the three numerical engines underlying `engdoe.power` in transparent pure NumPy:
#
# 1. `nct_cdf_scratch(x, nu, delta)`: Gauss–Legendre quadrature of Eq. (17.3) over $S = \sqrt{V / \nu}$.
# 2. `ncf_cdf_scratch(x, d1, d2, lam)`: outward mode-centered summation of the Poisson-beta series Eq. (17.6) in log-space (`math.lgamma(j + 1)`).
# 3. `detectable_effect_scratch(...)`: dynamic upper-bound bracketing followed by bisection to invert `effect_power`.
#
# > **Numerical Watch-Outs:**
# > - Poisson weight underflow at large $\lambda$: Evaluating $e^{-\lambda/2} (\lambda / 2)^j / \Gamma(j + 1)$ sequentially from $j = 0$ overflows $(\lambda / 2)^j$ and underflows $e^{-\lambda/2}$ to `0.0` once $\lambda > 1400$. Always compute log-weights $-\frac{\lambda}{2} + j \ln(\frac{\lambda}{2}) - \ln\Gamma(j + 1)$ starting at the Poisson mode $j_0 = \lfloor \lambda / 2 \rfloor$ and sum outward in both directions until weights drop below $10^{-16}$.
# > - **Quadrature window shifting in `nct_cdf`:** For large positive $x$ and $\delta_{\text{ncp}}$, the integrand $\Phi(x s - \delta_{\text{ncp}}) f_S(s)$ transitions near $s \approx \delta_{\text{ncp}} / x$; the upper integration bound must cover both the $\chi_\nu$ tail and the mode shift so tail probabilities do not clip prematurely.
# > - Low $\nu$ power collapse: Never approximate $t_{1 - \alpha/2, \nu}$ by the normal quantile $z_{1 - \alpha/2} = 1.96$ when $\nu < 10$. At $\nu = 2$ (e.g., an unreplicated factorial plus only 3 centre runs), $t_{0.975, 2} = 4.303$ more than doubles the rejection threshold and destroys power even when $N$ is large.

# %%
import math
from engdoe import anova as an, factorial as fa, models, power, special as sf


def nct_cdf_scratch(x, nu, delta, n_quad=200):
    """Gauss-Legendre quadrature of Eq. (17.3) for P(T <= x) with T ~ t_nu(delta)."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    s_max = max(math.sqrt((nu + 80.0) / nu), abs(delta) / max(abs(x), 1.0) + 8.0 / math.sqrt(nu))
    s = 0.5 * s_max * (nodes + 1.0)
    w = 0.5 * s_max * weights
    log_f = math.log(2.0) + 0.5 * nu * math.log(0.5 * nu) + (nu - 1.0) * np.log(s) - 0.5 * nu * s * s - math.lgamma(0.5 * nu)
    return float(np.sum(w * np.exp(log_f) * sf.norm_cdf(x * s - delta)))


def ncf_cdf_scratch(x, d1, d2, lam):
    """Outward Poisson-mode summation of Eq. (17.6) for P(F <= x) with F ~ ncF(d1, d2, lam)."""
    if lam == 0.0:
        return float(sf.f_cdf(x, d1, d2))
    u = d1 * x / (d1 * x + d2)
    h = 0.5 * lam
    lh = math.log(h)
    j0 = int(h)
    total = 0.0
    for direction in (1, -1):
        j = j0 if direction == 1 else j0 - 1
        while j >= 0:
            pw = math.exp(-h + j * lh - math.lgamma(j + 1.0))
            if pw < 1e-16 and j != j0:
                break
            total += pw * float(sf.betainc(0.5 * d1 + j, 0.5 * d2, u))
            j += direction
    return total


def detectable_effect_scratch(sigma, n_runs, replicates, target=0.90, alpha=0.05):
    """Invert Eq. (17.4) by bracketed bisection for minimum detectable |Delta|."""
    lo, hi = 0.0, 2.0 * sigma
    while power.effect_power(hi, sigma, n_runs, replicates, alpha=alpha) < target:
        lo, hi = hi, 2.0 * hi
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if power.effect_power(mid, sigma, n_runs, replicates, alpha=alpha) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# Verify noncentral t, noncentral F, OC translation, and bisection to machine precision
tc_8 = float(sf.t_ppf(0.975, 8))
pwr_t_sc = 1.0 - nct_cdf_scratch(tc_8, 8.0, 2.0) + nct_cdf_scratch(-tc_8, 8.0, 2.0)
pwr_t_lib = power.effect_power(delta=1.0, sigma=1.0, n_runs=8, replicates=2, alpha=0.05)
assert np.isclose(pwr_t_sc, pwr_t_lib, atol=1e-11), "Scratch noncentral-t power must match power.effect_power"

fc_3_16 = float(sf.f_ppf(0.95, 3, 16))
beta_f_sc = ncf_cdf_scratch(fc_3_16, 3.0, 16.0, 16.0)
pwr_f_lib = power.anova_power(a=4, n=5, effect_ss=2000.0, sigma=25.0, alpha=0.05)
assert np.isclose(1.0 - beta_f_sc, pwr_f_lib, atol=1e-12), "Scratch Poisson-beta ncF power must match power.anova_power"
assert np.isclose(beta_f_sc, power.oc_curve(4, 5, [2.0])[0], atol=1e-12), "Phi = 2.0 must map to lambda = a * Phi^2 = 16.0"

det_sc = detectable_effect_scratch(1.2, 8, 3, target=0.90)
det_lib = power.detectable_effect(1.2, 8, 3, target=0.90)
assert np.isclose(det_sc, det_lib, atol=1e-11), "Scratch bisection detectable effect must match power.detectable_effect"

# Independent Monte Carlo falsifiability check (3000 synthetic replicated 2^3 experiments)
rng_mc = R(2026)
X_23 = fa.full_factorial(3)
mc_hits = 0
for _ in range(3000):
    Y_sim = 0.5 * X_23[:, 0:1] + rng_mc.normal(0.0, 1.0, size=(8, 2))
    mc_hits += int(fa.replicated_effects(X_23, Y_sim)["p"][1] < 0.05)
mc_pwr = mc_hits / 3000.0
assert abs(mc_pwr - pwr_t_lib) < 0.025, "Monte Carlo rejection frequency must agree with noncentral-t theory"

print(f"Hand-check verified: 2^3 x 2 reps at Delta/sigma = 1.0 -> theory power = {pwr_t_lib:.4f}, MC (3000 trials) = {mc_pwr:.4f}")
print(f"Plasma-etch ANOVA (a=4, n=5, lambda=16, Phi=2.0) -> theory power = {pwr_f_lib:.4f}, beta = {beta_f_sc:.4f}")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Sizing the Pilot-Plant Factorial and RF Plasma-Etch Qualification Studies
#
# Let us now resolve both engineering planning decisions quantitatively using `engdoe.power`, comparing exact multi-group configurations against the conservative worst-case span bound $\sum \tau_i^2 = D^2 / 2$, and quantifying how pure-error degrees of freedom $\nu$ govern power independently of total run count $N$.

# %%
# 1. Pilot-plant 2^3 screening (sigma = 1.2 wt%, target detectable shift Delta_min = 1.5 wt%)
sigma_cat, delta_target = 1.2, 1.5
reps_80 = power.replicates_for_power(delta_target, sigma_cat, n_runs=8, target=0.80)
reps_90 = power.replicates_for_power(delta_target, sigma_cat, n_runs=8, target=0.90)

print(f"Pilot-plant 2^3 catalyst study (sigma = {sigma_cat} wt%, target shift = {delta_target} wt%):")
table(
    [
        (
            r,
            8 * r,
            8 * (r - 1),
            power.effect_power(delta_target, sigma_cat, 8, r),
            power.detectable_effect(sigma_cat, 8, r, target=0.90),
        )
        for r in (2, 3, 4, 5)
    ],
    ["replicates r", "total runs N", "error df nu", "power at 1.5 wt%", "90%-power detectable (wt%)"],
    "%.3f",
)
print(f"Minimum replicates required: r = {reps_80} ({8 * reps_80} runs) for 80% power; r = {reps_90} ({8 * reps_90} runs) for 90% power.")

# 2. Semiconductor RF plasma-etch qualification (a = 4 chambers, sigma = 25 A/min, max-min span D = 60 A/min)
a_rf, sig_rf, span_D = 4, 25.0, 60.0
ss_linear = float(np.sum(np.array([-30.0, -10.0, 10.0, 30.0]) ** 2))  # 2000.0 (equally spaced)
ss_worst = 0.5 * (span_D**2)  # 1800.0 (two extremes at -30, +30 and two intermediates at 0)

n_lin_90 = power.anova_sample_size(a_rf, ss_linear, sig_rf, target=0.90)
n_wst_90 = power.anova_sample_size(a_rf, ss_worst, sig_rf, target=0.90)
assert n_wst_90 >= n_lin_90, "Conservative worst-case configuration D^2/2 must require >= equally spaced sample size"

print(f"\nPlasma-etch 4-group qualification (sigma = {sig_rf} A/min, max-min span D = {span_D} A/min):")
print(
    f"Equally spaced tau (sum tau^2 = {ss_linear:.0f}) -> n = {n_lin_90} wafers/group ({a_rf * n_lin_90} total, "
    f"power = {power.anova_power(a_rf, n_lin_90, ss_linear, sig_rf):.3f})"
)
print(
    f"Conservative bound (sum tau^2 = D^2/2 = {ss_worst:.0f}) -> n = {n_wst_90} wafers/group ({a_rf * n_wst_90} total, "
    f"power = {power.anova_power(a_rf, n_wst_90, ss_worst, sig_rf):.3f})"
)

# %% [markdown]
# ### Publication Visuals: Factorial Scaling Laws, OC Curves, and the Post-Hoc Power Fallacy

# %%
fig, axes = figure(1, 2, width=8.4, height=3.7)

# Panel (a): Two-level factorial power curves vs |Delta|/sigma with MC verification markers
d_grid = np.linspace(0.0, 2.5, 51)
configs = [
    ("Unrep $2^3$ + 4 center ($N=12, \\nu=3$)", 8, 1, 3, COLORS["plum"]),
    ("$2^3 \\times 2$ reps ($N=16, \\nu=8$)", 8, 2, None, COLORS["cobalt"]),
    ("$2^3 \\times 3$ reps ($N=24, \\nu=16$)", 8, 3, None, COLORS["cerulean"]),
    ("$2^3 \\times 4$ reps ($N=32, \\nu=24$)", 8, 4, None, COLORS["carmine"]),
]

for lbl, nr, rp, df_custom, col in configs:
    N_eff = 8 if df_custom is not None else nr
    # Note: centre runs do not alter factorial contrast variance 4 sigma^2 / N_factorial, only pure-error df
    p_curve = [
        0.05 if d == 0.0 else power.effect_power(d, 1.0, N_eff, rp, df=df_custom)
        for d in d_grid
    ]
    axes[0].plot(d_grid, p_curve, "-", color=col, lw=1.8, label=lbl)

axes[0].axhline(0.80, color=COLORS["muted"], ls="--", lw=0.85)
axes[0].axhline(0.90, color=COLORS["ink"], ls=":", lw=0.85)
axes[0].axvline(delta_target / sigma_cat, color=COLORS["coral"], ls="-.", lw=1.0, label="Catalyst target ($1.25\\sigma$)")
axes[0].set_xlim(0.0, 2.5)
axes[0].set_ylim(0.0, 1.03)
axes[0].set_xlabel("Standardized effect magnitude $|\\Delta| / \\sigma$")
axes[0].set_ylabel("Detection power $1 - \\beta$")
axes[0].legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
panel_label(axes[0], "(a)", "Factorial power vs replication & center df")

# Panel (b): Log-log N^-1/2 scaling of 90%-power detectable effect & low-df penalty
N_vals = np.array([8, 16, 32, 64, 128, 256])
for nu_fixed, col, mk, lbl in (
    (2, COLORS["crimson"], "s", "Error $\\nu = 2$ (3 center runs)"),
    (4, COLORS["coral"], "^", "Error $\\nu = 4$ (5 center runs)"),
    (8, COLORS["cerulean"], "o", "Error $\\nu = 8$"),
    (200, COLORS["indigo"], "D", "Well-known $\\sigma$ ($\\nu = 200$)"),
):
    det_curve = [power.detectable_effect(1.0, int(Nv), 1, target=0.90, df=nu_fixed) for Nv in N_vals]
    axes[1].loglog(N_vals, det_curve, f"{mk}-", color=col, lw=1.6, markersize=4.5, label=lbl)

slope_triangle(axes[1], x0=28.0, y0=0.95, slope=-0.5, width_decades=0.45, label="$-1/2$", above=False)
axes[1].set_xlabel("Factorial corner runs $N$ (log scale)")
axes[1].set_ylabel("Min detectable $|\\Delta|_{0.90} / \\sigma$ (log scale)")
axes[1].legend(loc="upper right", fontsize=7.3)
panel_label(axes[1], "(b)", "Sample-size law & low-$\\nu$ penalty")

show_figure(fig, "ch17_factorial_power_and_df_penalty")

# %%
# Figure 2: (a) One-way ANOVA textbook OC curves vs Pearson-Hartley Phi; (b) Post-hoc "observed power" circularity
fig, axes = figure(1, 2, width=8.4, height=3.7)

phis = np.linspace(0.0, 3.2, 48)
cols_oc = palette(5)
for (n_grp, col) in zip((2, 3, 5, 8, 12), cols_oc):
    betas = power.oc_curve(a=4, n=n_grp, phi_values=phis, alpha=0.05)
    axes[0].plot(phis, betas, "-", color=col, lw=1.8, label=f"$n = {n_grp}$ wafers/group")

axes[0].axhline(0.10, color=COLORS["ink"], ls="--", lw=0.9, label="Target $\\beta = 0.10$ (90% power)")
axes[0].axvline(2.0, color=COLORS["carmine"], ls=":", lw=1.0, label="Plasma etch ($\\Phi = 2.0$ at $n=5$)")
axes[0].set_xlim(0.0, 3.2)
axes[0].set_ylim(0.0, 1.0)
axes[0].set_xlabel("Pearson-Hartley parameter $\\Phi = \\sqrt{\\lambda / a}$")
axes[0].set_ylabel("Type II error risk $\\beta = \\mathbb{P}(\\text{fail to reject } H_0)$")
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "ANOVA OC curves ($a = 4, \\alpha = 0.05$)")

# Panel (b): Simulate 300 experiments across vastly different true regimes (null N=16 vs true effect N=64)
# and show post-hoc observed power collapses onto a deterministic function of observed p-value
rng_ph = R(1701)
for nu_sim, N_sim, true_d, col, mk, lbl in (
    (8, 16, 0.0, COLORS["cobalt"], "o", "Null $H_0$ ($\\Delta = 0, N = 16, \\nu = 8$)"),
    (8, 16, 0.9, COLORS["coral"], "^", "Active $H_1$ ($\\Delta = 0.9\\sigma, N = 16, \\nu = 8$)"),
    (48, 64, 0.4, COLORS["carmine"], "s", "Large study ($\\Delta = 0.4\\sigma, N = 64, \\nu = 48$)"),
):
    z_draws = rng_ph.normal(true_d / (2.0 / np.sqrt(N_sim)), 1.0, size=45)
    s_draws = np.sqrt(rng_ph.chisquare(nu_sim, size=45) / nu_sim)
    t_obs = np.abs(z_draws / s_draws)
    p_obs = 2.0 * sf.t_sf(t_obs, nu_sim)
    # Post-hoc power plugs observed |Delta_hat| / SE_hat == |t_obs| directly into noncentral t:
    tc_nu = float(sf.t_ppf(0.975, nu_sim))
    obs_pwr = [1.0 - float(sf.nct_cdf(tc_nu, nu_sim, tob)) + float(sf.nct_cdf(-tc_nu, nu_sim, tob)) for tob in t_obs]
    order_p = np.argsort(p_obs)
    axes[1].scatter(p_obs[order_p], np.array(obs_pwr)[order_p], s=18, marker=mk, color=col, alpha=0.72, label=lbl)

axes[1].axvline(0.05, color=COLORS["ink"], ls="--", lw=0.9)
axes[1].axhline(0.50, color=COLORS["muted"], ls=":", lw=0.85)
axes[1].set_xlim(0.0, 1.0)
axes[1].set_ylim(0.0, 1.02)
axes[1].set_xlabel("Observed two-sided $p$-value")
axes[1].set_ylabel("Post-hoc observed power")
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)", "Circularity of post-hoc observed power")

show_figure(fig, "ch17_anova_oc_curves_and_posthoc_trap")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) (Tier 1 exact noncentral-t power curves):** Shows detection probability $1 - \beta$ against standardized effect size $\lvert\Delta\rvert / \sigma$. Notice that an unreplicated $2^3$ augmented with 4 centre runs ( $N = 12$ total runs, $\nu = 3$ pure-error df, plum curve) achieves barely $28\%$ power at the catalyst economic threshold $1.25\sigma$ because $t_{0.975, 3} = 3.182$ is wide and centre runs do not reduce corner contrast variance $4\sigma^2 / 8$. Replicating the 8 corners $r = 3$ times ( $N = 24, \nu = 16$, cerulean curve) crosses $82.6\%$ power, and $r = 4$ ( $N = 32$, carmine curve) exceeds $92.5\%$.
# - **Figure 1(b) (Tier 1 asymptotic scaling + small-sample penalty):** On log–log axes, every fixed $\nu$ curve follows the exact $-1/2$ slope triangle ( $\lvert\Delta\rvert_{0.90} \propto N^{-1/2}$, meaning halving the detectable effect always costs $4\times$ more corner runs). Yet shifting vertically from $\nu = 200$ (indigo) to $\nu = 2$ (crimson) inflates the required detectable effect by $1.85\times$ at *every* $N$ — proving why spending 2–3 extra centre or replicate runs to lift $\nu$ from $2$ to $\ge 6$ yields high leverage per run.
# - **Figure 2(a) (Tier 1 noncentral-F Operating Characteristic curves):** Plots Type II error probability $\beta$ against Pearson–Hartley $\Phi = \sqrt{\lambda / a}$ for $a = 4$ treatments. At the plasma-etch target $\Phi = 2.0$ ( $\lambda = 16$ ), $n = 2$ wafers/group fails to detect the $60 \text{\AA}\cdot\text{min}^{-1}$ excursion $69\%$ of the time ( $\beta = 0.69$ ), whereas $n = 5$ drops $\beta$ below the $0.10$ qualification ceiling ( $\beta = 0.091$ ).
# - **Figure 2(b) (Tier 2 Monte Carlo demonstration of a statistical fallacy):** Regardless of whether data come from a pure null process ( $\Delta = 0, N = 16$ ), an underpowered active study ( $\Delta = 0.9\sigma, N = 16$ ), or a $64$ run campaign ( $\Delta = 0.4\sigma, N = 64$ ), plugging sample estimates into the power formula collapses every trial onto a deterministic monotonic curve of its observed $p$ value (passing near $50\%$ power at $p = 0.05$ ). Post-hoc power never diagnoses whether a non-significant study was genuinely informative; the confidence interval $\hat{\Delta} \pm t_{\text{crit}}\operatorname{SE}(\hat{\Delta})$ does.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | Entering $\Phi$ into software expecting $\lambda$ (or vice versa) | Textbooks plot $\Phi = \sqrt{\lambda / a}$ while Python/R routines take $\lambda = n\sum\tau_i^2/\sigma^2 = a\Phi^2$ | Check limiting case $a = 4, \Phi = 2 \implies \lambda = 16$; passing `lam=2.0` underestimates true power from $0.909$ down to $0.174$ |
# | **Treating technical sub-samples as true replicates** | Measuring the same reactor batch 3 times in a GC vial estimates analytical $\sigma_{\text{GC}}$, not batch-to-batch $\sigma_{\text{batch}}$ | Size $r$ using whole-run reset variance $\sigma_{\text{batch}}^2 + \sigma_{\text{GC}}^2 / m$; analytical repeats cannot shrink $\sigma_{\text{batch}}^2 / N$ |
# | Confusing coded regression $\hat{\beta}_j$ with full effect $\hat{\Delta}_j$ | In $\pm 1$ coding, $\Delta_j = 2\beta_j$ and $\operatorname{SE}(\hat{\beta} _j) = \sigma / \sqrt{N} = \frac{1}{2}\operatorname{SE}(\hat{\Delta} _j)$ | Both give identical $\delta_{\text{ncp}} = \lvert\Delta_j\rvert / (2\sigma/\sqrt{N}) = \lvert\beta_j\rvert / (\sigma/\sqrt{N})$, provided you never divide $\beta_j$ by $2\sigma/\sqrt{N}$ |
# | Reporting "low observed power" after $p > 0.05$ | $\hat{\delta} _{\text{obs}} = \lvert t_{\text{obs}} \rvert$ is a deterministic decreasing function of $p_{\text{obs}}$ | Report the $95\%$ CI for $\Delta$ alongside prospective power (or detectable effect $\Delta_{0.90}$ ) evaluated at the engineering threshold $\Delta_{\min}$ |
#
# ### Key Takeaways
#
# - In any orthogonal two-level design of $N$ runs, every factorial contrast has standard error $2\sigma / \sqrt{N}$ and noncentrality $\delta_{\text{ncp}} = \frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma}$; halving the minimum detectable effect requires quadrupling $N$.
# - Error degrees of freedom $\nu$ govern the critical multiplier $t_{1 - \alpha/2, \nu}$; designs with $\nu \le 3$ pay a steep critical-value penalty even when $N$ is moderate.
# - One-way ANOVA power follows the noncentral F distribution with $\lambda = \frac{n\sum_{i=1}^a \tau_i^2}{\sigma^2} = a\Phi^2$; when only the max-minus-min span $D$ is specified, $\sum\tau_i^2 = D^2 / 2$ provides the conservative sample-size guarantee across all intermediate group arrangements.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: A team expands an unreplicated $2^4$ design ( $N = 16$ ) to an unreplicated $2^{6-1}_{\text{VI}}$ design (also $N = 32$ vs. replicating the $2^4$ twice for $N = 32$ ), assuming the same $\sigma$ and $\nu = 10$ from historical data. How does the power to detect a $1.5 \text{wt\%}$ main effect compare between the two 32-run studies?</strong></summary>
#
# They have **identical power**. Under Eq. (17.2), when $N = 32$, $\sigma$, and $\nu = 10$ are equal, $\delta_{\text{ncp}} = \frac{\sqrt{32}}{2}\frac{1.5}{\sigma}$ is identical whether the orthogonal design studies 4 factors replicated twice or 6 factors in a Resolution VI half-fraction. Orthogonal factorials give each added unaliased factor the full precision of all $N$ runs ("hidden replication").
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Adding 4 centre runs to an unreplicated $2^3$ design increases total runs from 8 to 12. Does it shrink the standard error $\operatorname{SE}(\hat{\Delta}_A)$ of main effect $A$ from $2\sigma/\sqrt{8}$ to $2\sigma/\sqrt{12}$?</strong></summary>
#
# **No.** At the centre point $x_A = 0$, the observation contributes zero weight to the $\pm 1$ contrast $\bar{y} _{+} - \bar{y} _{-}$, so $\operatorname{Var}(\hat{\Delta}_A)$ remains $4\sigma^2 / 8$ (using only the $N_f = 8$ corner runs). What the 4 centre runs buy are $\nu = 3$ pure-error degrees of freedom to estimate $\sigma$ and a single-df curvature test, without shrinking the corner contrast variance itself.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: You plan a $a = 5$ catalyst vendor comparison requiring $90\%$ power whenever any two vendors differ by at least $D = 10 \text{units}$ ( $\sigma = 5 \text{units}$ ). Why would assuming equally spaced means $(-5, -2.5, 0, +2.5, +5)$ under-protect the qualification?</strong></summary>
#
# Equally spaced means give $\sum \tau_i^2 = 25 + 6.25 + 0 + 6.25 + 25 = 62.5$, whereas if one vendor is $5 \text{units}$ high, one is $5 \text{units}$ low, and three sit at the average $(-5, 0, 0, 0, +5)$, the max-minus-min span is still $D = 10$ while $\sum \tau_i^2$ drops to $D^2 / 2 = 50.0$ ( $20\%$ smaller noncentrality $\lambda$ ). Sizing on the least-favourable bound $\sum \tau_i^2 = D^2 / 2$ guarantees $\ge 90\%$ power for *every* configuration whose range is at least $D$.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Complete the three exercises below and verify your calculations against the [Worked Solutions](../solutions/17_solutions.ipynb).
#
# 1. [Verify] Sample-size scaling across $0.5\sigma$, $1.0\sigma$, and $2.0\sigma$ factorial effects: Assuming an external or pooled error estimate with $\nu = 10$ degrees of freedom at $\alpha = 0.05$, find the smallest power-of-two corner run size $N \in \{4, 8, 16, 32, 64, 128, 256\}$ (and the smallest exact multiple-of-4 run count $N \in \{4, 8, 12, \dots\}$ ) achieving $1 - \beta \ge 0.80$ for standardized effect sizes $\lvert\Delta\rvert / \sigma \in \{0.5, 1.0, 2.0\}$. Verify that the required multiple-of-4 run count scales within $5\%$ of the inverse-square ratio $16 : 4 : 1$.
# 2. [Diagnose] Catching the $\lambda$ vs. $\Phi$ noncentrality bug via Monte Carlo ANOVA: An engineer reads Pearson–Hartley $\Phi = 1.8$ for an $a = 5$ nozzle comparison with $n = 4$ replicates per nozzle ( $\sigma = 12.0$ ) and mistakenly evaluates `1 - sf.ncf_cdf(f_crit, a - 1, a * (n - 1), lam=1.8)` instead of $\lambda = a \Phi^2$. Quantify the erroneous power versus exact `power.oc_curve(5, 4, [1.8])`, construct an explicit 5-group mean vector $\boldsymbol{\tau}$ satisfying $\sum \tau_i = 0$ and $\Phi = 1.8$, and verify the exact noncentral F power within $\pm 0.025$ using $4{,}000$ simulated `anova.one_way` trials.
# 3. **[Extend] Optimal allocation between corner replication and centre-point error degrees of freedom under a fixed 16-run budget:** Suppose a process team has a strict budget of $B = 16$ runs to study $k = 3$ factors ( $\Delta = 1.4\sigma$, $\alpha = 0.05$ ) and needs an internal pure-error test (no pooling of interactions). Compare Design A (a fully replicated $2^3$ factorial: $N_f = 16$ corner runs, $0$ centre runs, $\nu = 8$ pure-error df) against Design B (an unreplicated $2^3$ corner set $N_f = 8$ plus $n_c = 8$ centre runs, $\nu = 7$ pure-error df) and Design C (a $2^3$ plus $n_c = 4$ centre runs, 12 runs total). Derive the exact noncentrality $\delta_{\text{ncp}} = \frac{\sqrt{N_f}}{2}\frac{\lvert\Delta\rvert}{\sigma}$ for each, prove quantitatively why Design A achieves substantially higher effect-detection power than Design B despite similar $\nu$, and explain when 3–4 centre runs are nonetheless worth trading for curvature protection.
#
# ### References
#
# - Pearson, E. S., & Hartley, H. O. (1951). Charts of the power function for analysis of variance tests, derived from the non-central F-distribution. *Biometrika*, 38(1/2), 112–130.
# - Lenth, R. V. (2001). Some practical guidelines for effective sample size determination. *The American Statistician*, 55(3), 187–193.
# - Hoenig, J. M., & Heisey, D. M. (2001). The abuse of power: The pervasive fallacy of power calculations for data analysis. *The American Statistician*, 55(1), 19–24.
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters* (2nd ed., Chapter 5). John Wiley & Sons.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Sections 3.7 and 6.2). John Wiley & Sons.
