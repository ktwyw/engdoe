# %% [markdown]
# # 02 · Unreplicated Designs: Effect Sparsity, Lenth's Method, and Bayesian Screening
#
# Replicating a $2^4$ pilot-plant factorial doubles the experimental campaign from 16 batches to
# 32; for a $2^5$ reactor screen, replication demands 64 batches. When each batch consumes scarce
# catalyst or days of plant time, engineers routinely execute a single unreplicated $2^k$ design,
# leaving zero pure-error degrees of freedom. Statistical inference remains rigorous under the
# **effect sparsity principle**: in physical processes governed by smooth thermodynamics and
# transport laws, total variation is dominated by a small handful of main effects and two-factor
# interactions, while most high-order contrasts behave as independent zero-mean Gaussian noise.
# This chapter develops graphical half-normal plots, derives Lenth's (1989) trimmed Pseudo
# Standard Error ( $\mathrm{PSE}$ ), formulates Box and Meyer's (1986) Bayesian mixture posteriors,
# and applies heredity-constrained $C_p$ model selection to an industrial slurry filtration
# experiment.
#
# **Prerequisites:** Chapters 00 and 01 (orthogonal $2^k$ contrasts, coded variables, and Student
# $t$ inference).
#
# **Estimated time:** 80 min.

# %%
from engdoe import analysis, factorial as fa, linmod, models, special as sf

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Construct and interpret normal and half-normal probability plots** of orthogonal
#    contrasts to separate active physical effects from the linear noise floor visually.
# 2. **Derive Lenth's two-stage trimmed median estimator** ( $s_0$ and $\mathrm{PSE}$ ), including
#    its asymptotic consistency factor $1 / \Phi^{-1}(0.75) \approx 1.4826 \approx 1.5$, and
#    distinguish individual Margins of Error ( $\mathrm{ME}$ ) from Simultaneous Margins of Error
#    ( $\mathrm{SME}$ ).
# 3. **Compute Box–Meyer Bayesian active-effect posterior probabilities** under a
#    scale-contaminated normal mixture prior integrated over Jeffreys' scale-invariant noise
#    prior.
# 4. **Select sparse response models respecting effect heredity** via Mallows' $C_p$ anchored by
#    Lenth's variance estimate, and diagnose when violations of effect sparsity cause trimmed
#    scale estimators to break down.
#
# ### Engineering Context
#
# In Montgomery's (2017, Example 6.2) chemical pilot-plant filtration study
# (`models.montgomery_filtration()`), process engineers measure slurry filtration rate (in
# $\text{gal/h}$ ) across four two-level factors in $N = 16$ unreplicated batches:
#
# - Factor $A$: Slurry temperature ( $u_A \in [u_{A,\text{low}}, u_{A,\text{high}}]$, coded
#   $x_A \in \{-1, +1\}$ ), controlling filtrate viscosity and flocculation kinetics.
# - Factor $B$: Operating pressure drop ( $x_B \in \{-1, +1\}$ ) across the filter septum.
# - Factor $C$: Formaldehyde reactant concentration ( $x_C \in \{-1, +1\}$ ), influencing particle
#   size growth during precipitation.
# - Factor $D$: Impeller stirring rate ( $x_D \in \{-1, +1\}$ ), governing shear breakup of
#   precipitate flocs.
#
# Fitting all $1 + 15 = 16$ factorial columns leaves $\nu = 0$ residual degrees of freedom. The
# engineer must determine objectively which among the 15 contrasts represent genuine hydrodynamic
# or chemical mechanisms and which reflect batch-to-batch slurry variability.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Orthogonal Contrast Distribution Under Effect Sparsity
#
# Map each natural variable $u_j$ to coded coordinates $x_j = (u_j - u_{j,0}) / \Delta u_j \in \{-1, +1\}$.
# In an unreplicated $N = 2^k$ factorial with independent Gaussian errors
# $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, the $m = 2^k - 1$ non-intercept full-effect
# contrasts $c_j = \hat{\tau} _j = \frac{2}{N}\mathbf{m} _j^{\mathsf{T}}\mathbf{y}$ are
# mutually independent normal random variables sharing a common unknown standard error
# $\sigma_{\text{eff}}$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \qquad c_j \sim \mathcal{N}(\tau_j, \sigma_{\text{eff}}^2) \text{ independently for } j = 1, \dots, m, \qquad \sigma_{\text{eff}} = \frac{2\sigma}{\sqrt{N}} \tag{2.1}
# $$
#
# Under the null hypothesis that contrast $j$ is inert ( $\tau_j = 0$ ), $\lvert c_j \rvert$
# follows a half-normal distribution with scale $\sigma_{\text{eff}}$. Sorting the magnitudes
# $\lvert c\rvert _{(1)} \le \dots \le \lvert c\rvert _{(m)}$ (or signed contrasts
# $c_{(1)} \le \dots \le c_{(m)}$ ) against theoretical order-statistic quantiles produces a
# straight line of slope $\sigma_{\text{eff}}$ through the origin for inert effects:
#
# $$
# q_i^{\text{HN}} = \Phi^{-1}\left(\frac{1}{2} + \frac{i - 0.5}{2m}\right), \qquad q_i^{\text{N}} = \Phi^{-1}\left(\frac{i - 0.5}{m}\right), \qquad i = 1, \dots, m \tag{2.2}
# $$
#
# Why does the half-normal quantile formula $q_i^{\text{HN}}$ in equation (2.2) take
# $\frac{1}{2} + \frac{i - 0.5}{2m}$ as its argument instead of $\frac{i - 0.5}{m}$? Taking the
# absolute value $\lvert Z \rvert$ of a standard normal variable $Z \sim \mathcal{N}(0, 1)$
# **folds the negative left half of the Gaussian bell curve across zero onto the positive right
# half**, doubling the probability density for every $q \ge 0$. An inequality
# $\lvert Z \rvert \le q$ is equivalent to the two-sided event $-q \le Z \le +q$, which carries
# standard normal probability $\Phi(q) - [1 - \Phi(q)] = 2\Phi(q) - 1$. When we sort $m$
# absolute contrasts from smallest to largest, the $i$th order statistic $\lvert c \rvert _{(i)}$
# sits at cumulative probability $(i - 0.5) / m$ of this folded distribution; equating
# $2\Phi(q_i^{\text{HN}}) - 1 = (i - 0.5) / m$ and solving for $q_i^{\text{HN}}$ yields
# $\Phi(q_i^{\text{HN}}) = \frac{1}{2} + \frac{i - 0.5}{2m}$ directly. Because every inactive
# contrast ( $\tau_j = 0$ ) is simply a scaled half-normal draw
# $\lvert c_j \rvert = \sigma_{\text{eff}}\lvert Z_j \rvert$, its ordered magnitudes satisfy
# $\mathbb{E}[\lvert c \rvert _{(i)}] \approx \sigma_{\text{eff}} q_i^{\text{HN}}$ and align on a
# **straight origin ray** through $(0, 0)$ with slope $\sigma_{\text{eff}}$, whereas
# genuinely active process effects jump far above that linear noise floor.
#
# ### Consistency of $1.5 \operatorname{median}\lvert c_j\rvert$ and Lenth's Pseudo Standard Error
#
# If all $m$ contrasts are inert ( $c_j = \sigma_{\text{eff}} Z_j$ with $Z_j \sim \mathcal{N}(0, 1)$ ),
# the population median $z_{0.5}$ of $\lvert Z_j \rvert$ satisfies
# $P(\lvert Z_j \rvert \le z_{0.5}) = 2\Phi(z_{0.5}) - 1 = 0.5$, so $\Phi(z_{0.5}) = 0.75$ and
# $z_{0.5} = \Phi^{-1}(0.75) \approx 0.674490$. Consequently,
# $\operatorname{median}\lvert c_j \rvert$ converges in probability to
# $0.674490 \sigma_{\text{eff}}$, and multiplying by $1 / \Phi^{-1}(0.75) \approx 1.482602$
# yields a consistent estimator of $\sigma_{\text{eff}}$. Lenth (1989) rounded $1.4826$ slightly
# upward to $1.5$ to compensate for finite-sample trimming downward bias and introduced a
# two-stage trimmed median that expels large active effects exceeding $2.5 s_0$ before estimating
# the **Pseudo Standard Error** ( $\mathrm{PSE}$ ):
#
# $$
# \frac{1}{\Phi^{-1}(0.75)} \approx 1.4826 \approx 1.5, \qquad s_0 = 1.5 \operatorname{median}_{1 \le j \le m} \lvert c_j \rvert, \qquad \mathrm{PSE} = 1.5 \operatorname{median}_{\lvert c_j \rvert < 2.5 s_0} \lvert c_j \rvert \tag{2.3}
# $$
#
# ### Margin of Error ( $\mathrm{ME}$ ) and Simultaneous Margin of Error ( $\mathrm{SME}$ )
#
# Lenth calibrated the sampling distribution of $c_j / \mathrm{PSE}$ by a Student $t$
# distribution with effective degrees of freedom $d = m / 3$. At significance level $\alpha$
# (default $\alpha = 0.05$ ), testing a single pre-selected contrast uses the individual Margin
# of Error $\mathrm{ME}$, whereas screening all $m$ contrasts simultaneously while bounding the
# familywise Type I error rate near $\alpha$ uses the Šidák quantile $\gamma$ in the
# Simultaneous Margin of Error $\mathrm{SME}$:
#
# $$
# d = \frac{m}{3}, \qquad \mathrm{ME} = t_{1 - \alpha/2, d} \mathrm{PSE}, \qquad \mathrm{SME} = t_{\gamma, d} \mathrm{PSE}, \qquad \gamma = \frac{1 + (1 - \alpha)^{1/m}}{2} \tag{2.4}
# $$
#
# Where does the Šidák quantile $\gamma$ in equation (2.4) come from? Derive it in two steps:
#
# 1. Suppose all $m$ orthogonal contrasts are inert and approximately independent. Requiring
#    **simultaneous familywise coverage** so all $m$ null contrasts stay inside $[-\mathrm{SME}, +\mathrm{SME}]$
#    with familywise confidence $1 - \alpha$ sets
#    $\prod_{j=1}^{m} P(\lvert c_j \rvert \le \mathrm{SME}) = 1 - \alpha$, so each individual
#    two-sided test must achieve coverage $P(\lvert c_j \rvert \le \mathrm{SME}) = (1 - \alpha)^{1/m}$.
# 2. Because a symmetric Student $t_d$ cutoff $\pm t_{\gamma, d}$ leaves tail area $1 - \gamma$
#    on each side, its two-sided coverage equals $1 - 2(1 - \gamma) = 2\gamma - 1$; setting
#    $2\gamma - 1 = (1 - \alpha)^{1/m}$ yields $\gamma = [1 + (1 - \alpha)^{1/m}] / 2$.
#
# In practice, $\mathrm{ME}$ answers *"Would this single contrast stand out at level $\alpha$ if
# I had chosen to test it alone beforehand?"*, whereas $\mathrm{SME}$ answers *"Is this contrast
# too large to be the biggest random noise spike among $m$ simultaneous guesses?"*.
#
# ### Box–Meyer Bayesian Active-Effect Posteriors
#
# Box and Meyer (1986) replaced hard threshold cutoffs with a scale-contaminated Gaussian
# mixture model. Intuitively, imagine comparing how plausible each observed contrast $c_j$ is
# under **two competing bell curves** centred at zero:
#
# - A **narrow background-noise bell curve** $\mathcal{N}(0, \tau^2)$ with standard deviation
#   $\tau$ (given prior weight $1 - \pi_1$, typically $0.80$ ), representing routine batch-to-batch
#   scatter when a factor or interaction is physically inert.
# - A **wide active-signal bell curve** $\mathcal{N}(0, \kappa^2 \tau^2)$ with standard
#   deviation $\kappa\tau = 10\tau$ (given prior weight $\pi_1 = 0.20$ ), representing genuine
#   physical effects whose magnitudes span several multiples of background noise.
#
# At any candidate noise level $\tau$, a small contrast near zero lands near the tall peak of
# the narrow noise bell curve, so noise easily outvotes the flat wide signal curve; conversely,
# a large contrast lands far out in the tail where the narrow noise bell curve has vanished to
# almost zero while the wide $10\tau$ signal curve retains substantial density, pushing the
# active probability toward $1$. Because the true noise level $\tau$ is unknown in an
# unreplicated experiment, Box and Meyer assign Jeffreys' scale-invariant prior
# $p(\tau) \propto 1 / \tau$ (a uniform prior on $\ln \tau$ ) and **average that two-curve Bayes
# ratio over all plausible noise levels** $\tau$, weighting each $\tau$ by the joint marginal
# likelihood $p(\ln\tau \mid \mathbf{c})$ of the entire $m$ contrast vector:
#
# $$
# P(\text{active}_j \mid \mathbf{c}) = \int_{-\infty}^{\infty} \frac{\pi_1 \kappa^{-1}\phi(c_j / (\kappa\tau))}{(1 - \pi_1)\phi(c_j / \tau) + \pi_1 \kappa^{-1}\phi(c_j / (\kappa\tau))} p(\ln\tau \mid \mathbf{c}) d(\ln\tau) \tag{2.5}
# $$
#
# ### Heredity-Constrained Mallows' $C_p$ Selection
#
# Converting $\mathrm{PSE}$ back to the per-run observation variance via equation (2.1) gives
# $\hat{\sigma}^2 = \frac{N}{4}\mathrm{PSE}^2$. Forward model selection
# (`analysis.select_heredity`) adds candidate terms $\mathcal{S}$ only when **weak heredity**
# holds (every interaction $AB$ in $\mathcal{S}$ has at least one parent main effect $A$ or $B$
# already in $\mathcal{S}$ ), minimising Mallows' $C_p$:
#
# $$
# C_p(\mathcal{S}) = \frac{\mathrm{RSS}(\mathcal{S})}{\hat{\sigma}^2} - N + 2(\lvert\mathcal{S}\rvert + 1), \qquad \hat{\sigma}^2 = \frac{N}{4}\mathrm{PSE}^2 \tag{2.6}
# $$
#
# Here $p = \lvert\mathcal{S}\rvert + 1$ is the total parameter count including the intercept.
# When a candidate model $\mathcal{S}$ omits an active physical effect, $\mathrm{RSS}(\mathcal{S})$
# stays far above $(N - p)\hat{\sigma}^2$ and inflates $C_p \gg p$; once all active terms are
# included, $\mathbb{E}[\mathrm{RSS}(\mathcal{S})] \approx (N - p)\sigma^2$, so an unbiased,
# parsimonious model achieves $C_p \approx p$ (or slightly below $p$ when trimmed noise contrasts
# happen to fall slightly below $\mathrm{PSE}$ ).
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $c_j = \hat{\tau} _j$ | Full factorial contrast estimate for term $j \in \{1, \dots, m\}$ | Filtration rate ( $\text{gal/h}$ ) |
# | $m, d$ | Number of non-intercept contrasts ( $2^k - 1$ ) and Lenth df ( $m/3$ ) | Integer $m \ge 3$; real $d = m/3$ |
# | $\sigma, \sigma_{\text{eff}}$ | Batch error SD and contrast standard error $2\sigma / \sqrt{N}$ | $\text{gal/h}$ |
# | $s_0, \mathrm{PSE}$ | Initial untrimmed median scale and trimmed Pseudo Standard Error | $\text{gal/h}$ |
# | $\mathrm{ME}, \mathrm{SME}$ | Individual and Simultaneous Margins of Error at level $\alpha$ | $\text{gal/h}$ |
# | $\pi_1, \kappa$ | Box–Meyer prior active probability and active-effect SD inflation | $\pi_1 \in (0, 1)$, $\kappa > 1$ |
# | $C_p(\mathcal{S})$ | Mallows' scaled mean-squared prediction error criterion | Dimensionless |
#
# ### Worked Arithmetic Example
#
# Let us verify Lenth's method by hand on Montgomery's $2^4$ filtration experiment ( $N = 16$,
# $m = 15$ contrasts). Sorting all 15 contrast magnitudes $\lvert c_j \rvert$ (in $\text{gal/h}$ )
# from smallest to largest gives:
#
# `0.125 (AB), 0.375 (BD), 1.125 (CD), 1.375 (ABCD), 1.625 (ACD), 1.875 (ABC), 2.375 (BC), 2.625 (BCD), 3.125 (B), 4.125 (ABD), 9.875 (C), 14.625 (D), 16.625 (AD), 18.125 (AC), 21.625 (A)`.
#
# 1. **Initial median scale** $s_0$: The median of 15 sorted numbers is the 8th entry
#    (`BCD` $= 2.625$ ), so $s_0 = 1.5 \times 2.625 = 3.9375\text{ gal/h}$.
# 2. **Trimming threshold:** $2.5 s_0 = 2.5 \times 3.9375 = 9.84375\text{ gal/h}$. Notice that
#    `C` ( $9.875 > 9.84375$ ) and the four larger effects (`D, AD, AC, A`) all exceed $9.84375$
#    and are trimmed out, leaving the exact 10 inert contrasts (`0.125` through `4.125`).
# 3. **Pseudo Standard Error:** The median of the remaining 10 magnitudes is the average of the
#    5th (`1.625`) and 6th (`1.875`), namely $1.750\text{ gal/h}$. Multiplying by $1.5$ gives
#    $\mathrm{PSE} = 1.5 \times 1.750 = 2.625\text{ gal/h}$ (corresponding to batch noise
#    $\hat{\sigma} = \frac{\sqrt{16}}{2}(2.625) = 5.25\text{ gal/h}$ ).
# 4. **Critical margins** ( $\alpha = 0.05$, $d = 15 / 3 = 5.0$ ): With $t_{0.975, 5} = 2.5706$,
#    $\mathrm{ME} = 2.5706 \times 2.625 = 6.748\text{ gal/h}$, flagging `A, AC, AD, D, C`. For
#    simultaneous protection, $\gamma = (1 + 0.95^{1/15})/2 = 0.99829$ gives $t_{\gamma, 5} = 5.2187$
#    and $\mathrm{SME} = 13.699\text{ gal/h}$, which `A, AC, AD, D` exceed even under strict
#    familywise testing.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement both Lenth's trimmed median estimator and Box–Meyer log-space Bayesian
# quadrature in 28 lines of pure NumPy (using `engdoe.special.t_ppf` for the exact Student $t$
# quantile) and assert machine-precision agreement with `fa.lenth` and
# `analysis.box_meyer_posteriors`.

# %%
def scratch_lenth_and_box_meyer(c: np.ndarray, alpha: float = 0.05, pi1: float = 0.2, kappa: float = 10.0) -> dict:
    """Pure-NumPy Lenth PSE/ME/SME and Box-Meyer log-scale quadrature posterior active probabilities."""
    c = np.asarray(c, dtype=float)
    m = len(c)
    ac = np.abs(c)
    s0 = 1.5 * float(np.median(ac))
    pse = 1.5 * float(np.median(ac[ac < 2.5 * s0]))
    df = m / 3.0
    me = float(sf.t_ppf(1.0 - alpha / 2.0, df)) * pse
    gamma = 0.5 * (1.0 + (1.0 - alpha) ** (1.0 / m))
    sme = float(sf.t_ppf(gamma, df)) * pse

    # Box-Meyer numerical marginalisation over log(tau) under Jeffreys' prior p(tau) propto 1/tau
    scale_ref = float(np.median(ac[ac > 0.0]))
    log_tau = np.linspace(np.log(scale_ref * 1e-3), np.log(scale_ref * 1e2), 200)
    tau2 = np.exp(2.0 * log_tau)[None, :]
    a0 = np.log(1.0 - pi1) - 0.5 * np.log(2.0 * np.pi * tau2) - 0.5 * (c[:, None] ** 2) / tau2
    a1 = np.log(pi1) - 0.5 * np.log(2.0 * np.pi * (kappa**2) * tau2) - 0.5 * (c[:, None] ** 2) / ((kappa**2) * tau2)
    amax = np.maximum(a0, a1)
    log_mix = amax + np.log(np.exp(a0 - amax) + np.exp(a1 - amax))
    log_w = np.sum(log_mix, axis=0)
    w = np.exp(log_w - np.max(log_w))
    post = np.exp(a1 - log_mix) @ (w / np.sum(w))
    return {"s0": s0, "pse": pse, "me": me, "sme": sme, "posterior": post}


mf = models.montgomery_filtration()
e_mf = fa.effects(mf["X"], mf["y"])
c_mf, nm_mf = e_mf["effects"][1:], e_mf["names"][1:]

sc_res = scratch_lenth_and_box_meyer(c_mf)
ref_L = fa.lenth(c_mf, nm_mf)
ref_bm = analysis.box_meyer_posteriors(c_mf, nm_mf)

assert np.isclose(1.0 / sf.norm_ppf(0.75), 1.4826022185, rtol=1e-9)
assert np.isclose(sc_res["s0"], 3.9375, atol=1e-12) and np.isclose(sc_res["pse"], 2.625, atol=1e-12)
assert np.isclose(sc_res["me"], ref_L["me"], rtol=1e-12, atol=1e-12)
assert np.isclose(sc_res["sme"], ref_L["sme"], rtol=1e-12, atol=1e-12)
assert np.allclose(sc_res["posterior"], ref_bm["posterior"], rtol=1e-12, atol=1e-12)
print(f"Verified PSE = {sc_res['pse']:.3f} gal/h, ME = {sc_res['me']:.3f} gal/h, SME = {sc_res['sme']:.3f} gal/h.")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Breakdown of trimmed medians when effect sparsity fails:**
# >   Lenth's initial estimator $s_0 = 1.5\operatorname{median}\lvert c_j \rvert$ has a $50\text{ \%}$
# >   breakdown point, and finite-sample inflation sets in once more than roughly $m / 3$
# >   contrasts are active. If half of the contrasts in a saturated screen are large, $s_0$ lands
# >   inside the active cluster, $2.5 s_0$ fails to trim them, $\mathrm{PSE}$ inflates by $3\times$
# >   to $5\times$, and statistical power collapses (Exercise 2).
# > - **Low degrees of freedom on tiny eight-run designs:**
# >   For an unreplicated $2^3$ design ( $m = 7$ ), $d = 7 / 3 \approx 2.33$ degrees of freedom yields heavy
# >   Student $t$ tails ( $t_{0.975, 2.33} = 3.76$ and $t_{\gamma, 2.33} = 9.01$ ), making Lenth's
# >   test conservative unless effects exceed $3.8$ to $9$ standard errors (Exercise 1).
# > - **Log-sum-exp stabilisation in Box–Meyer quadrature:**
# >   Evaluating $\exp(-c_j^2 / (2\tau^2))$ directly across five orders of magnitude in $\tau$
# >   underflows to `0.0` at small $\tau$, causing `0.0 / 0.0` NaNs. Always subtract the per-node
# >   maximum `amax = np.maximum(a0, a1)` in log-space before exponentiating, as implemented in
# >   `scratch_lenth_and_box_meyer` and `analysis.box_meyer_posteriors`.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Screening Montgomery's $2^4$ Filtration Experiment: Lenth, Box–Meyer, Pooling, and Heredity $C_p$
#
# We now combine all four unreplicated analysis tools on the filtration rate dataset: (1)
# half-normal geometry (`fa.half_normal`), (2) Lenth's $\mathrm{ME}$ and $\mathrm{SME}$
# (`fa.lenth`), (3) Box–Meyer Bayesian posteriors (`analysis.box_meyer_posteriors`), and (4)
# heredity-respecting $C_p$ selection (`analysis.select_heredity`) compared against traditional
# high-order interaction pooling (pooling the five 3-factor and 4-factor interactions into
# residual error).

# %%
hn = fa.half_normal(c_mf, nm_mf)
sp = analysis.sparsity_summary(c_mf, nm_mf)
sel_mf = analysis.select_heredity(mf["X"], mf["y"], nm_mf, criterion="cp")

# Compare against pooling the 5 three- and four-factor interactions into error
M_full, all_names = fa.model_matrix(mf["X"])
keep_2fi = [j for j, nm in enumerate(all_names) if len(nm) <= 2 or nm == "I"]
fit_pool = linmod.fit(M_full[:, keep_2fi], mf["y"], [all_names[j] for j in keep_2fi])
se_eff_pool = 2.0 * float(fit_pool["se"][1])

assert set(sel_mf["terms"]) == {"A", "C", "D", "AC", "AD"}
assert sp["cumulative_fraction"][4] > 0.95

summary_rows = []
for nm, val, t_l, act_me, act_sme, p_bm in sorted(
    zip(nm_mf, c_mf, ref_L["t"], ref_L["active"], ref_L["active_sme"], ref_bm["posterior"]),
    key=lambda row: -abs(row[1]),
):
    summary_rows.append((nm, val, t_l, "Yes" if act_me else "No", "Yes" if act_sme else "No", p_bm))

table(
    summary_rows,
    ["Contrast", "Effect (gal/h)", "Lenth t", "Beyond ME", "Beyond SME", "Box-Meyer P(active)"],
    fmt="%.3f",
)
print(
    f"\nTop 5 contrasts carry {100.0 * sp['cumulative_fraction'][4]:.1f} % of total sum of squares.\n"
    f"Lenth PSE = {ref_L['pse']:.3f} gal/h vs 3FI+4FI pooled SE(effect) = {se_eff_pool:.3f} gal/h (on {fit_pool['df_resid']} df).\n"
    f"Heredity Cp selected terms: {sel_mf['terms']} (Cp = {sel_mf['cp']:.2f}, R^2 = {sel_mf['fit']['r2']:.4f}, "
    f"R^2_pred = {sel_mf['fit']['r2_pred']:.4f})."
)

# %% [markdown]
# #### How to Read This Unreplicated Screening Table
#
# An engineer auditing the six-column output table and model summary above reads the evidence as
# a coherent whole rather than relying on a single cutoff:
#
# - **`Contrast`, `Effect (gal/h)`, and `Lenth t`:** The 15 contrasts are sorted from largest to
#   smallest magnitude, with `Lenth t` dividing each signed effect by $\mathrm{PSE} = 2.625\text{ gal/h}$
#   (notice how closely Lenth's trimmed median $\mathrm{PSE} = 2.625\text{ gal/h}$ agrees with
#   the classical ANOVA effect standard error $2.528\text{ gal/h}$ obtained by pooling the five
#   3-factor and 4-factor interactions). The top five terms (`A, AC, AD, D, C`) account for
#   $96.6\text{ \%}$ of the entire 16-batch sum of squares.
# - **Reconciling `Beyond ME`, `Beyond SME`, and `Box-Meyer P(active)` on Row 5 (`C`):** The
#   four largest effects (`A, AC, AD, D`, all $\ge 14.625\text{ gal/h}$ ) exceed both the
#   individual threshold $\mathrm{ME} = 6.748\text{ gal/h}$ and the simultaneous threshold
#   $\mathrm{SME} = 13.699\text{ gal/h}$, with Box–Meyer active posteriors $\ge 0.988$. Now
#   examine Formaldehyde concentration `C` ( $+9.875\text{ gal/h}$, `Lenth t = 3.762` ): it is
#   flagged `Beyond ME = Yes` yet `Beyond SME = No`, while `Box-Meyer P(active) = 0.961` assigns
#   a $96.1\text{ \%}$ probability that `C` is genuinely active. Why do `SME` and Box–Meyer
#   diverge here? Because `SME` guards against the worst-case maximum of 15 simultaneous tests
#   using heavy Student $t_5$ tails ( $t_{\gamma, 5} = 5.22$ ), making it conservative toward
#   moderate effects when four larger effects are already present. Box–Meyer instead pools
#   scale information across the ten tightly clustered inert contrasts ( $0.125$ to
#   $4.125\text{ gal/h}$ ), sees that $+9.875\text{ gal/h}$ sits nearly four noise standard
#   deviations out, and confirms activity — a conclusion sealed physically by **strong effect
#   heredity**, because `C` is a parent of the dominant `AC = -18.125 gal/h` interaction.
# - **Interpreting `Cp = 3.08` and `R^2_pred = 0.9128`:** Selecting `['A', 'C', 'D', 'AC', 'AD']`
#   fits $p = 6$ parameters (intercept plus 5 effects) with $10$ residual degrees of freedom.
#   Achieving $C_p = 3.08$ (near and slightly below $p = 6$ because the 10 omitted noise
#   contrasts happen to average slightly less than $\mathrm{PSE}^2$ ) confirms an unbiased fit
#   with zero missing physics. Crucially, `R^2_pred = 0.9128` is the **leave-one-out predictive**
#   $R^2$ computed from PRESS deleted residuals: even when each corner batch is held out in
#   turn, the 5-term model predicts over $91\text{ \%}$ of filtration-rate variance across the
#   operating cube.

# %%
fig, axes = figure(1, 2)

# Panel (a): Half-normal probability plot with PSE slope reference line
q_hn, abs_hn, names_hn = hn["quantiles"], hn["abs_effects"], hn["names"]
is_act_hn = abs_hn > ref_L["me"]
q_line = np.linspace(0.0, 2.25, 50)

axes[0].plot(q_line, ref_L["pse"] * q_line, "--", color=COLORS["muted"], lw=1.3, label=f"Inert slope PSE = {ref_L['pse']:.2f}")
axes[0].axhline(ref_L["me"], color=COLORS["coral"], ls=":", lw=1.1, label=f"ME = {ref_L['me']:.2f} gal/h")
axes[0].scatter(q_hn[~is_act_hn], abs_hn[~is_act_hn], color=COLORS["cobalt"], s=30, zorder=3, label="Inert contrasts")
axes[0].scatter(q_hn[is_act_hn], abs_hn[is_act_hn], color=COLORS["crimson"], marker="s", s=36, zorder=4, label="Active contrasts")

pts_offsets_hn = {
    "C": (6, -2, "left"),
    "D": (6, -2, "left"),
    "AD": (6, -3, "left"),
    "AC": (6, -3, "left"),
    "A": (-7, -2, "right"),
}
for qv, av, nm in zip(q_hn[is_act_hn], abs_hn[is_act_hn], [n for n, a in zip(names_hn, is_act_hn) if a]):
    ox, oy, ha_align = pts_offsets_hn.get(nm, (6, -2, "left"))
    axes[0].annotate(
        nm,
        xy=(qv, av),
        xytext=(ox, oy),
        textcoords="offset points",
        ha=ha_align,
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=COLORS["crimson"],
    )

axes[0].set_xlabel("Half-normal quantile $q_i^{\\mathrm{HN}}$ (-)")
axes[0].set_ylabel("Absolute contrast $|c_j|$ (gal/h)")
axes[0].set_xlim(0.0, 2.30)
axes[0].set_ylim(-0.8, 23.8)
axes[0].legend(loc="upper left", fontsize=7.5)
panel_label(axes[0], "(a)", "Half-normal plot of filtration effects")

# Panel (b): Signed contrast Pareto chart with +/- ME and +/- SME bounds
ord_desc = np.argsort(np.abs(c_mf))
y_pos = np.arange(len(c_mf))
c_ord = c_mf[ord_desc]
nm_ord = [nm_mf[i] for i in ord_desc]
bar_cols = [COLORS["crimson"] if abs(v) > ref_L["me"] else COLORS["cobalt"] for v in c_ord]

axes[1].axvline(0.0, color=COLORS["ink"], lw=0.8)
axes[1].axvline(ref_L["me"], color=COLORS["coral"], ls="--", lw=1.15, label="$\\pm$ ME")
axes[1].axvline(-ref_L["me"], color=COLORS["coral"], ls="--", lw=1.15)
axes[1].axvline(ref_L["sme"], color=COLORS["plum"], ls=":", lw=1.25, label="$\\pm$ SME")
axes[1].axvline(-ref_L["sme"], color=COLORS["plum"], ls=":", lw=1.25)
axes[1].barh(y_pos, c_ord, height=0.66, color=bar_cols, alpha=0.85)
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(nm_ord, fontsize=7.8)
axes[1].yaxis.set_tick_params(which="minor", left=False, right=False)
axes[1].set_xlabel("Signed filtration effect $c_j$ (gal/h)")
axes[1].set_xlim(-24.5, 25.5)
axes[1].legend(loc="lower right", fontsize=7.6)
panel_label(axes[1], "(b)", "Signed effects vs Lenth ME and SME")

show_figure(fig, "ch02_filtration_halfnormal_lenth")

# %% [markdown]
# ### Monte Carlo Error-Rate Calibration and Prior Sensitivity of Box–Meyer Posteriors
#
# How reliably does Lenth's method control false discoveries while maintaining power as the
# number of active effects grows? Below we simulate $1{,}000$ unreplicated $2^4$ experiments
# ( $\sigma = 1.0$, so true $\sigma_{\text{eff}} = 2(1)/\sqrt{16} = 0.50$ ) across active-effect
# counts $k_{\text{act}} \in \{0, 1, 2, 3, 5, 7, 9\}$ (each active effect drawn uniformly from
# $\pm [6, 10]\sigma_{\text{eff}}$, i.e., full effects $\pm [3, 5]$ ) and evaluate both
# familywise false-positive probability and true-positive detection power, alongside Box–Meyer
# posterior sensitivity on the filtration benchmark across $\pi_1 \in \{0.10, 0.20, 0.35\}$.

# %%
X16 = fa.full_factorial(4)
M16, _ = fa.model_matrix(X16)
k_act_grid = [0, 1, 2, 3, 5, 7, 9]
mc_curves = []

for k_act in k_act_grid:
    fwer_me, fwer_sme, power_me = [], [], []
    for trial in range(800):
        gk = R(5000 * k_act + trial)
        beta = np.zeros(16)
        if k_act > 0:
            # half-effects in +/- [1.5, 2.5] -> full effects in +/- [3.0, 5.0] = [6, 10] * sigma_eff
            beta[1 : 1 + k_act] = gk.choice([-1.0, 1.0], k_act) * gk.uniform(1.5, 2.5, k_act)
        y_sim = M16 @ beta + gk.normal(0.0, 1.0, 16)
        c_sim = fa.effects(X16, y_sim)["effects"][1:]
        L_sim = fa.lenth(c_sim)
        inert_me = L_sim["active"][k_act:]
        inert_sme = L_sim["active_sme"][k_act:]
        fwer_me.append(bool(np.any(inert_me)))
        fwer_sme.append(bool(np.any(inert_sme)))
        power_me.append(float(np.mean(L_sim["active"][:k_act])) if k_act > 0 else np.nan)
    mc_curves.append((k_act, float(np.mean(fwer_me)), float(np.mean(fwer_sme)), float(np.nanmean(power_me)) if k_act > 0 else np.nan))

# Under pure null (k_act = 0), SME controls FWER near 5 %, whereas individual ME has FWER > 20 %
assert mc_curves[0][1] > 0.18 and mc_curves[0][2] < 0.08
# Under dense active regime (k_act = 9 > 15/2), ME power drops sharply compared with sparse k_act = 2
assert mc_curves[2][3] > 0.90 and mc_curves[-1][3] < 0.35

table(
    mc_curves,
    ["Active Effects k_act", "ME Familywise FP Rate", "SME Familywise FP Rate", "ME Mean Power"],
    fmt="%.3f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Monte Carlo FWER and Power vs number of active contrasts k_act
ka = np.array([r[0] for r in mc_curves])
f_me = np.array([r[1] for r in mc_curves])
f_sme = np.array([r[2] for r in mc_curves])
pwr = np.array([r[3] for r in mc_curves])

axes[0].axvspan(5.5, 9.3, color=COLORS["peach"], alpha=0.55, label="Sparsity breakdown ($k_{\\mathrm{act}} > m/3$)")
axes[0].plot(ka[1:], pwr[1:], "o-", color=COLORS["cobalt"], lw=1.9, label="ME detection power")
axes[0].plot(ka, f_me, "s--", color=COLORS["crimson"], lw=1.6, label="ME P(any false positive)")
axes[0].plot(ka, f_sme, "^-", color=COLORS["plum"], lw=1.6, label="SME P(any false positive)")
axes[0].axhline(0.05, color=COLORS["muted"], ls=":", lw=1.0)
axes[0].set_xlabel("Number of active contrasts $k_{\\mathrm{act}}$ (out of 15)")
axes[0].set_ylabel("Empirical probability (-)")
axes[0].set_xticks(ka)
axes[0].set_xlim(-0.3, 9.3)
axes[0].set_ylim(-0.03, 1.06)
axes[0].legend(loc="center left", fontsize=7.2)
panel_label(axes[0], "(a)", "Lenth error rates and sparsity cliff")

# Panel (b): Box-Meyer posterior probabilities across prior_active pi_1 in {0.10, 0.20, 0.35}
top_idx = np.argsort(-np.abs(c_mf))[:8]
x_bm = np.arange(len(top_idx))
for pi_val, col_p, mk_p in ((0.10, COLORS["indigo"], "v"), (0.20, COLORS["cobalt"], "o"), (0.35, COLORS["crimson"], "s")):
    bm_p = analysis.box_meyer_posteriors(c_mf, nm_mf, prior_active=pi_val, inflation=10.0)
    axes[1].plot(x_bm, bm_p["posterior"][top_idx], marker=mk_p, ls="-", lw=1.5, color=col_p, label=f"Prior $\\pi_1 = {pi_val:.2f}$")

axes[1].axhline(0.50, color=COLORS["muted"], ls="--", lw=1.0, label="50 % posterior threshold")
axes[1].set_xticks(x_bm)
axes[1].set_xticklabels([nm_mf[i] for i in top_idx])
axes[1].set_xlabel("Top 8 filtration contrasts (ranked by $|c_j|$)")
axes[1].set_ylabel("Box–Meyer $P(\\mathrm{active}_j \\mid \\mathbf{c})$ (-)")
axes[1].set_ylim(-0.04, 1.06)
axes[1].legend(loc="lower left", fontsize=7.5)
panel_label(axes[1], "(b)", "Bayesian posterior prior sensitivity")

show_figure(fig, "ch02_lenth_power_boxmeyer")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Half-normal probability plot (published benchmark data, Montgomery 2017, Example 6.2):**
#   The ten smallest filtration contrasts (cobalt circles, `AB` $= 0.125$ through `ABD` $= 4.125\text{ gal/h}$ )
#   align tightly along the dashed grey origin ray of slope $\mathrm{PSE} = 2.625\text{ gal/h}$,
#   confirming a well-behaved Gaussian batch-noise floor. Five crimson squares (`C, D, AD, AC, A`)
#   break sharply upward above the horizontal dotted $\mathrm{ME} = 6.75\text{ gal/h}$ threshold.
# - **Figure 1(b) — Signed Lenth Pareto chart (published benchmark contrasts):**
#   Plotting signed effects exposes physical directionality that the half-normal magnitude plot
#   conceals: while temperature `A` ( $+21.63\text{ gal/h}$ ), stirring `D` ( $+14.63\text{ gal/h}$ ),
#   formaldehyde `C` ( $+9.88\text{ gal/h}$ ), and `AD` ( $+16.63\text{ gal/h}$ ) are strongly
#   positive, the temperature-by-formaldehyde interaction `AC` ( $-18.13\text{ gal/h}$ ) is
#   strongly *negative*. Operating at high temperature with high formaldehyde cancels the
#   viscosity benefit because accelerated precipitation forms fine, slow-filtering particles
#   unless high shear (`D = +1`) disperses the slurry properly. Notice also that Pressure `B`
#   ( $+3.13\text{ gal/h}$ ) and all its interactions lie well inside $\pm \mathrm{ME}$: the
#   filter cake is compressible, so raising pressure compacts the cake without increasing flow.
# - **Figure 2(a) — Synthetic Monte Carlo calibration (800 trials per setting):**
#   At $k_{\text{act}} = 0$ (all 15 effects inert), testing 15 contrasts individually at
#   $\mathrm{ME}$ yields at least one false positive in $\sim 22\text{ \%}$ of campaigns,
#   whereas $\mathrm{SME}$ holds the familywise error rate near $3\text{ to }5\text{ \%}$. Detection
#   power under $\mathrm{ME}$ exceeds $96\text{ \%}$ across $1 \le k_{\text{act}} \le 5$, then
#   plunges inside the peach-shaded non-sparse zone ( $k_{\text{act}} \ge 7$ ) once active effects
#   contaminate the trimmed median.
# - **Figure 2(b) — Box–Meyer posterior sensitivity:**
#   Across a 3.5-fold change in prior active probability ( $\pi_1 \in [0.10, 0.35]$ ), the five
#   active contrasts (`A, AC, AD, D, C`) retain posterior active probabilities above $0.64$
#   (and above $0.96$ for $\pi_1 \ge 0.20$ ), while the sixth-largest contrast
#   (`ABD` $= +4.125\text{ gal/h}$ ) remains below $0.42$ and violates strong heredity because `B`
#   is inert.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Mechanism | Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Dense active system** | Nearly every factor alters the process strongly ( $k_{\text{act}} > m/3$ ) | Trimmed median includes active effects; $\mathrm{PSE}$ inflates and masks real factors | Always inspect the half-normal plot visually for a distinct low-quantile noise line; add 3–4 centre runs for independent pure error |
# | **Blindly pooling 3FIs without checking half-normal plot** | A genuine three-factor kinetic/phase interaction exists | Pooling inflates residual $\mathrm{MS} _E$ and hides main effects | Verify on the half-normal plot and Box–Meyer posteriors that high-order interactions lie on the noise line before pooling |
# | **Retaining isolated interactions without parent main effects** | Accepting a borderline `ABD` contrast when `B` is inert | Overfits noise and produces physically implausible response surfaces | Enforce weak or strong effect heredity (`analysis.respects_heredity`, `analysis.select_heredity`) |
# | **Using individual ME across 15+ contrasts** | Ignoring multiplicity across $m = 15$ or $31$ orthogonal tests | $20\text{ to }35\text{ \%}$ chance of chasing at least one phantom effect | Require $\mathrm{SME}$ (or Box–Meyer $P > 0.90$ ) for definitive claims; treat effects between $\mathrm{ME}$ and $\mathrm{SME}$ as candidates for confirmation |
#
# ### Key Takeaways
#
# - **Effect sparsity replaces pure error in unreplicated screens:** When at least two-thirds of
#   orthogonal contrasts are inert, their magnitudes trace a half-normal ray whose slope
#   estimates $\sigma_{\text{eff}} = 2\sigma / \sqrt{N}$.
# - **Lenth's PSE formalises visual half-normal screening:** Scaling the trimmed
#   median by $1.5 \approx 1 / \Phi^{-1}(0.75)$ provides an outlier-resistant contrast standard
#   error; $\mathrm{ME}$ controls individual $5\text{ \%}$ risk while $\mathrm{SME}$ controls
#   familywise risk.
# - **Bayesian and frequentist lenses reinforce each other:** Box–Meyer posteriors integrate over
#   all plausible noise scales $\tau$ rather than conditioning on a single point estimate
#   $\mathrm{PSE}$, providing calibrated probabilities directly comparable across experiments.
# - **Inert factors are engineering discoveries:** Discovering in 16 runs that filtration
#   pressure `B` is inert (compressible filter cake) saves capital cost on higher-pressure pumps
#   and collapses the 4-factor system onto a 3-factor (`A, C, D`) projection with $r = 2$
#   effective replicates per corner.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does Lenth's formula multiply the sample median of absolute contrasts by 1.5 instead of 1.0?</strong></summary>
#
# For a standard normal random variable $Z \sim \mathcal{N}(0, 1)$, half of the probability mass
# of $\lvert Z \rvert$ lies below $\Phi^{-1}(0.75) \approx 0.6745$, not below $1.0$. Thus
# $\operatorname{median}\lvert c_j \rvert$ estimates $0.6745 \sigma_{\text{eff}}$, which would
# underestimate $\sigma_{\text{eff}}$ by $32.5\text{ \%}$ without rescaling. Multiplying by
# $1 / 0.6745 \approx 1.4826$ (rounded to $1.5$ to offset slight downward bias from trimming at
# $2.5 s_0$ ) makes $\mathrm{PSE}$ an approximately unbiased estimator of $\sigma_{\text{eff}}$
# under the null model.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: In Montgomery's filtration experiment, Factor B (pressure) is completely inert. What design is obtained by dropping Factor B from the 16-run 2^4 dataset?</strong></summary>
#
# Dropping an inert factor from a $2^4$ full factorial projects the 16 runs onto a **doubly
# replicated $2^3$ full factorial** in Factors `A`, `C`, and `D` ( $8$ corners $\times 2$ true
# process replicates per corner), unlocking $\nu = 8$ model-independent pure-error degrees of
# freedom for testing and response prediction.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: In the filtration study, C (+9.88 gal/h) exceeds ME (6.75 gal/h) and has Box-Meyer posterior P = 0.96, yet falls below SME (13.70 gal/h). Should Factor C be retained in the process model?</strong></summary>
#
# Yes, unequivocally. Aside from its high Box–Meyer posterior ( $0.961$ ) and pooled-ANOVA
# significance ( $p < 0.004$ ), Factor `C` participates in the second-largest effect in the entire
# experiment: the `AC` interaction ( $-18.13\text{ gal/h}$ ), which *does* exceed $\mathrm{SME}$.
# By strong effect heredity, any parent main effect of a confirmed two-factor interaction must
# be retained so the fitted polynomial remains invariant to linear recoding of factor midpoints.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/02_solutions.ipynb).
#
# 1. **[Verify] Small-sample conservatism of Lenth's method on an eight-run factorial:**
#    Apply `fa.lenth` and `analysis.box_meyer_posteriors` to the unreplicated 8-run
#    Box–Hunter–Hunter pilot plant (`models.bhh_pilot_plant()`, $m = 7$ contrasts). Verify that
#    $\mathrm{PSE} = 2.25\text{ \%}$, $d = 7/3 \approx 2.333$, $\mathrm{ME} \approx 8.47\text{ \%}$,
#    and $\mathrm{SME} \approx 20.27\text{ \%}$. Show quantitatively that only `T` ( $+23.0\text{ \%}$ )
#    and `TK` ( $+10.0\text{ \%}$ ) exceed $\mathrm{ME}$, only `T` exceeds $\mathrm{SME}$, and
#    concentration `C` ( $-5.0\text{ \%}$ ) is missed because $t_{0.975, 7/3} = 3.764$ inflates
#    $\mathrm{ME} / \mathrm{PSE}$ by $46\text{ \%}$ relative to a 16-run design ( $d = 5$ ).
# 2. **[Diagnose] Breakdown of Lenth's PSE when effect sparsity is violated:**
#    Simulate $500$ unreplicated $2^4$ experiments ( $\sigma = 1.0$, so true contrast standard
#    error is $\sigma_{\text{eff}} = 0.50$ ) in which $8$ of the $15$ contrasts have active true
#    full effects drawn uniformly from $\pm [4.0, 8.0]$ (i.e., $8$ to $16$ true standard errors).
#    Compare against a sparse baseline with $2$ active effects from the same range. Verify that
#    when $8$ of $15$ effects are active, mean $\mathrm{PSE}$ inflates above $2.0$ (more than
#    $4\times$ the true $\sigma_{\text{eff}} = 0.50$ ) and mean $\mathrm{ME}$ detection power
#    collapses below $0.45$, whereas the sparse $2$ effect baseline maintains mean $\mathrm{PSE} < 0.65$
#    and power $> 0.98$.
# 3. **[Extend] From-scratch half-normal plotter with 60 % trimmed origin-ray estimator:**
#    Write a standalone pure-NumPy function `half_normal_origin_fit(effects, names, trim_frac=0.60)`
#    using `engdoe.special.norm_ppf` that computes exact half-normal quantiles, fits an
#    origin-constrained least-squares line $\hat{\sigma} _{\text{HN}} = (\mathbf{q} _{1:k}^{\mathsf{T}}\lvert\mathbf{c}\rvert _{(1:k)}) / (\mathbf{q} _{1:k}^{\mathsf{T}}\mathbf{q} _{1:k})$
#    to the smallest $k = \lfloor 0.60 m \rfloor$ order statistics, and flags contrasts exceeding
#    $2.0 \hat{\sigma} _{\text{HN}} q_i$. Verify exact quantile agreement (`atol = 1e-12`) with
#    `fa.half_normal` on Montgomery's filtration dataset and confirm that the exact active set
#    `{"A", "C", "D", "AC", "AD"}` is recovered.
#
# ### References
#
# - Box, G. E. P., & Meyer, R. D. (1986). An analysis for unreplicated fractional factorials.
#   *Technometrics*, 28(1), 11–18.
# - Daniel, C. (1959). Use of half-normal plots in interpreting factorial two-level experiments.
#   *Technometrics*, 1(4), 311–341.
# - Lenth, R. V. (1989). Quick and easy analysis of unreplicated factorials. *Technometrics*,
#   31(4), 469–473.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Sec. 6.5, Example
#   6.2). Wiley.
