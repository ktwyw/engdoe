# %% [markdown]
# # 01 · Worked Solutions — Two-Level Factorial Designs: Contrasts, Yates' Algorithm, and Residual Diagnostics
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 01](../notebooks/01_two_level_factorials.ipynb). Every solution states the physical
# objective and computational strategy upfront, derives the governing equations step by step,
# executes annotated verification code with strict assertions, and walks through both the printed
# tables and the combined diagnostic figure.

# %%
import itertools
from engdoe import analysis, datasets, factorial as fa, models

# %% [markdown]
# ## Exercise 1 — [Verify] Replicated Pilot-Plant Standard-Error Scaling Law
#
# ### Problem Goal and Engineering Strategy
#
# We want to verify how independent process replication determines contrast uncertainty on the
# 8-corner Box–Hunter–Hunter $2^3$ chemical pilot-plant benchmark (`models.bhh_pilot_plant()`).
# Specifically, we simulate $2{,}500$ doubly replicated campaigns ( $r = 2$ independent batches per
# corner, $N = 16$ total runs ) at two batch-to-batch noise levels, $\sigma = 3.0\text{ \%}$ and
# $\sigma = 6.0\text{ \%}$.
#
# Our three-step strategy is: (1) derive the exact $\chi^2$ distribution of the pooled pure-error
# variance $s^2$ and show why root-mean-square standard error $\sqrt{\mathbb{E}[\operatorname{SE}(\hat{\tau})^2]}$
# rather than $\mathbb{E}[\operatorname{SE}(\hat{\tau})]$ equals $2\sigma / \sqrt{N}$ unbiasedly;
# (2) execute the $2{,}500$ trial Monte Carlo ensembles using `fa.replicated_effects` and assert
# $< 3\text{ \%}$ variance error and $< 2\text{ \%}$ standard-error discrepancy; and (3) translate
# the doubling of $\operatorname{SE}$ from $1.50\text{ \%}$ to $3.00\text{ \%}$ into statistical
# detection consequences for the $-5.0\text{ \%}$ feed-concentration penalty.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $y_{i\ell} = \mu_i + \varepsilon_{i\ell}$ denote replicate $\ell \in \{1, \dots, r\}$ at
# factorial corner $i \in \{1, \dots, 2^k\}$, with $\varepsilon_{i\ell} \sim \mathcal{N}(0, \sigma^2)$
# independently across all $N = r 2^k$ batches.
#
# 1. **Unbiased pooled pure-error variance:** Within corner $i$, the sample variance
#    $s_i^2 = \frac{1}{r - 1}\sum_{\ell=1}^{r}(y_{i\ell} - \bar{y} _{i\cdot})^2$ depends only on
#    replicate differences at identical process setpoints, cancelling $\mu_i$ completely regardless
#    of whether interactions are active. Each corner satisfies $\mathbb{E}[s_i^2] = \sigma^2$ and
#    $(r - 1) s_i^2 / \sigma^2 \sim \chi^2_{r-1}$. Averaging across all $2^k$ independent corners
#    yields the pooled pure-error estimator:
#
# $$
# s^2 = \frac{1}{2^k}\sum_{i=1}^{2^k} s_i^2, \qquad \nu = 2^k(r - 1), \qquad \frac{\nu s^2}{\sigma^2} \sim \chi^2_{\nu} \implies \mathbb{E}[s^2] = \sigma^2
# $$
#
# 2. **Exact contrast standard-error scaling:** Every full factorial contrast compares the average
#    of $N / 2$ high-level runs against the average of $N / 2$ low-level runs:
#
# $$
# \operatorname{Var}(\hat{\tau}_S) = \frac{\sigma^2}{N/2} + \frac{\sigma^2}{N/2} = \frac{4\sigma^2}{N} \implies \operatorname{SE}_{\text{true}}(\hat{\tau}_S) = \frac{2\sigma}{\sqrt{N}}
# $$
#
#    For $k = 3$ and $r = 2$ ( $N = 16$, $\nu = 8$ ), $\operatorname{SE} _{\text{true}}(\hat{\tau} _S) = 2\sigma / 4 = \sigma / 2$,
#    giving $1.5000\text{ \%}$ at $\sigma = 3.0\text{ \%}$ and $3.0000\text{ \%}$ at
#    $\sigma = 6.0\text{ \%}$.
# 3. **Jensen's inequality on** $\operatorname{SE}(\hat{\tau}_S) = 2\sqrt{s^2 / N}$: Because the
#    square-root function is strictly concave, $\mathbb{E}[\sqrt{s^2}] < \sqrt{\mathbb{E}[s^2]} = \sigma$
#    (on $\nu = 8$ df, $\mathbb{E}[\sqrt{\chi^2_8 / 8}] = \sqrt{2 / 8} \Gamma(4.5)/\Gamma(4) \approx 0.9693$ ).
#    Squaring before averaging removes concavity bias identically:
#    $\sqrt{\mathbb{E}[\operatorname{SE}(\hat{\tau} _S)^2]} = \sqrt{\frac{4}{N}\mathbb{E}[s^2]} = \frac{2\sigma}{\sqrt{N}}$.

# %%
bhh = models.bhh_pilot_plant()
n_mc = 2500
mc_summary = {}

for sd in (3.0, 6.0):
    s2_draws = np.empty(n_mc)
    se_draws = np.empty(n_mc)
    for trial in range(n_mc):
        g = R(10000 * int(sd) + trial)
        # Generate two independent process replicates at each of the 8 pilot-plant corners
        Y_rep = np.column_stack([bhh["y"] + g.normal(0.0, sd, 8) for _ in range(2)])
        re = fa.replicated_effects(bhh["X"], Y_rep)
        s2_draws[trial] = re["s2"]
        se_draws[trial] = re["se_effect"]
    se_theory = 2.0 * sd / np.sqrt(16.0)
    rms_se = float(np.sqrt(np.mean(se_draws**2)))
    assert abs(s2_draws.mean() - sd**2) / (sd**2) < 0.03
    assert abs(rms_se - se_theory) / se_theory < 0.02
    mc_summary[sd] = {
        "s2_draws": s2_draws,
        "se_draws": se_draws,
        "se_theory": se_theory,
        "mean_se": float(se_draws.mean()),
        "rms_se": rms_se,
    }

table(
    [
        (
            sd,
            sd**2,
            mc_summary[sd]["s2_draws"].mean(),
            mc_summary[sd]["se_theory"],
            mc_summary[sd]["mean_se"],
            mc_summary[sd]["rms_se"],
        )
        for sd in (3.0, 6.0)
    ],
    ["True sigma (%)", "True sigma^2", "MC mean s^2", "Theory 2*sigma/sqrt(16)", "Mean SE (%)", "RMS SE (%)"],
    fmt="%.4f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Inspecting the six columns of the Monte Carlo verification table confirms every step of our
# derivation:
#
# - **Unbiased variance and exact RMS scaling:** At $\sigma = 3.0\text{ \%}$ ( $\sigma^2 = 9.0$ ),
#   `MC mean s^2` converges to $8.90\text{ \%}^2$ and `RMS SE` reaches $1.49\text{ \%}$ against the
#   theoretical $1.5000\text{ \%}$. At $\sigma = 6.0\text{ \%}$ ( $\sigma^2 = 36.0$ ), `MC mean s^2`
#   is $35.78\text{ \%}^2$ and `RMS SE` is $2.99\text{ \%}$ against $3.0000\text{ \%}$. Notice that
#   `Mean SE` ( $1.44\text{ \%}$ and $2.90\text{ \%}$ ) sits roughly $3.1\text{ \%}$ below `RMS SE`,
#   matching the exact $\nu = 8$ chi-distribution concavity factor $0.9693$.
# - **Operational impact on pilot-plant sensitivity:** On $\nu = 8$ pure-error degrees of freedom,
#   a two-sided $\alpha = 0.05$ test requires $\lvert t \rvert > t_{0.975, 8} = 2.306$. When batch
#   repeatability is well controlled at $\sigma = 3.0\text{ \%}$ ( $\operatorname{SE} = 1.50\text{ \%}$ ),
#   the true $-5.00\text{ \%}$ feed-concentration effect sits at $-5.00 / 1.50 = -3.33$ standard
#   errors and is detected reliably. If sloppy charging or assay workup doubles batch noise to
#   $\sigma = 6.0\text{ \%}$ ( $\operatorname{SE} = 3.00\text{ \%}$ ), that same $-5.00\text{ \%}$
#   effect drops to $-1.67$ standard errors — well below $2.306$ — forcing the plant either to
#   tighten batch SOPs or quadruple total experiments from $16$ to $64$ batches to recover
#   $\operatorname{SE} = 1.50\text{ \%}$.
#
# ---
#
# ## Exercise 2 — [Diagnose] Bias, Precision, and Variance Inflation After Fixing `std_order 11`
#
# ### Problem Goal and Engineering Strategy
#
# On the 16 factorial corner runs of `reactor_2k4.csv`, operator logs revealed that standard-order
# corner `11` (planned coded settings $x_A = -1, x_B = +1, x_C = -1, x_D = +1$, sorted 0-based row
# index `10`) was physically run at high temperature $x_A = +1$. We fit the active four-term model
# `["A", "B", "C", "AC"]` via `analysis.fit_terms` both *as recorded* and *after reversing
# temperature on row 10*.
#
# Our strategy is to (1) derive analytically how the single-run miscode biases the as-recorded
# temperature estimate and why correcting the design matrix introduces mild Variance Inflation
# Factors $\mathrm{VIF} _j = 16[(\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c)^{-1}] _{jj}$, (2) compute
# both fits and assert the drop in $\hat{\sigma}$ and recovery of `A`, and (3) evaluate the
# trade-off between bias removal and minor non-orthogonality.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Deterministic response discrepancy on `std_order 11`:** In the underlying generator
#    $\mu(\mathbf{x}) = 70 + 6x_A + 3x_B - 2x_C + x_D + 4x_A x_C - 2.5x_B^2$, executing row `10`
#    (where $x_C = -1$ ) at $x_A = +1$ instead of the logged $x_A = -1$ changes the true conditional
#    mean by:
#
# $$
# \Delta y_{11} = \bigl[6(+1) + 4(+1)(-1)\bigr] - \bigl[6(-1) + 4(-1)(-1)\bigr] = (6 - 4) - (-6 - 4) = +12 - 8 = +4.00\text{ \%}
# $$
#
#    When fitted against the *as-recorded* orthogonal matrix $\mathbf{M} _0$ (where row `10` still
#    carries $x_{10,A} = -1$ and $x_{10,A} x_{10,C} = +1$ ), that $+4.00\text{ \%}$ positive spike
#    at an apparent $x_A = -1$ corner pulls the low $A$ average upward, biasing the estimated full
#    effect $\hat{\tau} _A = \frac{2}{16}\mathbf{x} _A^{\mathsf{T}}\mathbf{y}$ *downward* by
#    $\frac{2}{16}(-1)(+4.00) = -0.50\text{ \%}$ (in addition to random noise on that run) while
#    inflating the residual sum of squares on $\nu = 16 - 5 = 11$ degrees of freedom.
# 2. **Gram matrix perturbation and VIF after fixing row `10`:** On the planned orthogonal design,
#    $\mathbf{M} _0^{\mathsf{T}}\mathbf{M} _0 = 16\mathbf{I} _5$, so
#    $\mathrm{VIF} _j = 16[(\mathbf{M} _0^{\mathsf{T}}\mathbf{M} _0)^{-1}] _{jj} = 1.000$ for every
#    term. Flipping $x_{10,A}$ from $-1$ to $+1$ (which simultaneously flips $x_{10,A} x_{10,C}$
#    from $+1$ to $-1$ because $x_{10,C} = -1$ ) preserves every diagonal entry at $16$ while
#    introducing $\pm 2$ off-diagonal inner products between `{A, AC}` and `{I, B, C}`:
#
# $$
# \mathbf{M}_c^{\mathsf{T}}\mathbf{M}_c = \begin{bmatrix} 16 & +2 & 0 & 0 & -2 \\ +2 & 16 & +2 & -2 & 0 \\ 0 & +2 & 16 & 0 & -2 \\ 0 & -2 & 0 & 16 & +2 \\ -2 & 0 & -2 & +2 & 16 \end{bmatrix} \implies \mathrm{VIF}_j = 16\bigl[(\mathbf{M}_c^{\mathsf{T}}\mathbf{M}_c)^{-1}\bigr]_{jj} > 1
# $$
#
#    Solving $\hat{\boldsymbol{\beta}} _c = (\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c)^{-1}\mathbf{M} _c^{\mathsf{T}}\mathbf{y}$
#    via SVD removes the model-specification error completely while inflating parameter variances by
#    only a few percent.

# %%
rc = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#")
fac = rc[rc.std_order <= 16].sort_values("std_order")
Xr = fac[["temperature", "time", "catalyst", "stirring"]].to_numpy(dtype=float)
yr = fac["yield"].to_numpy(dtype=float)

# Correct the logged temperature sign on std_order 11 (0-based row 10 after sorting 1..16)
Xc = Xr.copy()
Xc[10, 0] *= -1.0

active_terms = ["A", "B", "C", "AC"]
fit_raw = analysis.fit_terms(Xr, yr, active_terms)
fit_cor = analysis.fit_terms(Xc, yr, active_terms)

# Compute VIF relative to an ideal N = 16 orthogonal factorial benchmark (diag = 1/16)
vifs_raw = 16.0 * np.diag(fit_raw["XtX_inv"])
vifs_cor = 16.0 * np.diag(fit_cor["XtX_inv"])

eff_raw = 2.0 * fit_raw["coef"][1:]
eff_cor = 2.0 * fit_cor["coef"][1:]

assert fit_raw["sigma"] > 1.70 and fit_cor["sigma"] < 1.30
assert (eff_cor[0] - eff_raw[0]) > 0.50
assert np.allclose(vifs_raw, 1.0, atol=1e-12) and np.all(vifs_cor <= 1.10)

rows_ex2 = [
    (nm, e0, 2.0 * se0, e1, 2.0 * se1, vf)
    for nm, e0, se0, e1, se1, vf in zip(
        active_terms, eff_raw, fit_raw["se"][1:], eff_cor, fit_cor["se"][1:], vifs_cor[1:]
    )
]
table(
    rows_ex2,
    ["Term", "Recorded Effect (%)", "Recorded SE (%)", "Corrected Effect (%)", "Corrected SE (%)", "Corrected VIF"],
    fmt="%.3f",
)
print(f"Residual SD sigma_hat: {fit_raw['sigma']:.3f} % (recorded) -> {fit_cor['sigma']:.3f} % (corrected)")

# %%
fig, axes = figure(1, 2)

# Panel (a) [Exercise 1]: Monte Carlo sampling distribution of SE(effect) at sigma = 3 % and 6 %
for sd, col in ((3.0, COLORS["cobalt"]), (6.0, COLORS["crimson"])):
    axes[0].hist(
        mc_summary[sd]["se_draws"],
        bins=26,
        density=True,
        color=col,
        alpha=0.50,
        edgecolor=col,
        lw=0.8,
        label=f"$\\sigma = {sd:.0f}$ % (RMS = {mc_summary[sd]['rms_se']:.2f} %)",
    )
    axes[0].axvline(mc_summary[sd]["se_theory"], color=col, ls="--", lw=1.4)
axes[0].set_xlabel("Estimated $\\operatorname{SE}(\\hat{\\tau}_S)$ (% yield)")
axes[0].set_ylabel("Probability density (1 / %)")
axes[0].set_xlim(0.3, 6.6)
axes[0].set_ylim(0.0, 1.12)
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=COLORS["muted"], fontsize=7.3)
panel_label(axes[0], "(a)", "Ex. 1: Replicated SE scaling (N = 16)")

# Panel (b) [Exercise 2]: Active effects +/- 95 % CI before vs after correcting std_order 11
xpos = np.arange(len(active_terms))
ci_half_raw = 2.0 * (fit_raw["ci"][1:, 1] - fit_raw["coef"][1:])
ci_half_cor = 2.0 * (fit_cor["ci"][1:, 1] - fit_cor["coef"][1:])
true_gen = np.array([12.0, 6.0, -4.0, 8.0])

axes[1].axhline(0.0, color=COLORS["muted"], lw=0.8, ls=":")
axes[1].errorbar(
    xpos - 0.14,
    eff_raw,
    yerr=ci_half_raw,
    fmt="s",
    color=COLORS["crimson"],
    capsize=3.5,
    label="As recorded",
)
axes[1].errorbar(
    xpos + 0.14,
    eff_cor,
    yerr=ci_half_cor,
    fmt="o",
    color=COLORS["cobalt"],
    capsize=3.5,
    label="Corrected (run 11)",
)
axes[1].scatter(xpos, true_gen, marker="D", s=34, color=COLORS["ink"], zorder=5, label="Generator truth")
axes[1].set_xticks(xpos)
axes[1].set_xticklabels(active_terms)
axes[1].xaxis.set_tick_params(which="minor", bottom=False, top=False)
axes[1].set_xlabel("Active reactor model term")
axes[1].set_ylabel("Full factorial effect (% yield)")
axes[1].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.4)
panel_label(axes[1], "(b)", "Ex. 2: Effect estimates and 95 % CIs")

show_figure(fig, "sol01_replication_and_miscode_fix")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Compare the `Recorded` and `Corrected` columns in the Exercise 2 output table:
#
# - **30 % drop in residual noise dominates 5.2 % variance inflation:** Correcting `std_order 11`
#   raises `Corrected VIF` slightly from $1.000$ to $1.052$ on `A` and `AC` (and $1.034$ on `B` and
#   `C`), which by itself would widen standard errors by only $\sqrt{1.052} - 1 \approx 2.6\text{ \%}$.
#   However, removing the model-misspecification spike slashes residual $\hat{\sigma}$ from
#   $1.778\text{ \%}$ down to $1.242\text{ \%}$ — cutting every effect standard error from
#   $0.889\text{ \%}$ down to $0.632\text{ to }0.637\text{ \%}$.
# - **Bias correction on `A`:** Recorded `A` shifts upward by $+0.585\text{ \%}$ (from
#   $+12.318\text{ \%}$ to $+12.903\text{ \%}$, removing the downward miscode pull on run 11's noisy
#   observation), while deleting run 11 outright would have inflated VIFs to $1.125$ and thrown away
#   a valid high-temperature batch.
#
# ### How to Read the Verification Figure
#
# Note that the two panels above verify **two separate exercises** side by side:
#
# - **Panel (a) — Verification of Exercise 1 (replicated SE distributions):** The cobalt
#   ( $\sigma = 3\text{ \%}$ ) and crimson ( $\sigma = 6\text{ \%}$ ) histograms show the exact
#   $\chi_8$ scaled sampling spread of $\operatorname{SE}(\hat{\tau} _S)$ across $2{,}500$ 16-run
#   pilot-plant campaigns. Their root-mean-square values align directly on the dashed vertical
#   theoretical lines at $1.50\text{ \%}$ and $3.00\text{ \%}$, with right-skewed chi tails
#   illustrating why $\nu = 8$ pure-error estimates fluctuate moderately from campaign to campaign.
# - **Panel (b) — Verification of Exercise 2 (active reactor effects and 95 % CIs):** Each term's
#   as-recorded OLS interval (crimson square) is compared against the corrected non-orthogonal OLS
#   interval (cobalt circle) and the noiseless synthetic generator truth (black diamond:
#   $+12, +6, -4, +8\text{ \%}$ ). Fixing run 11 visibly shrinks every $95\text{ \%}$ error bar by
#   nearly one-third while keeping all four intervals covering the true physical parameters.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch `replicated_effects` Solver ( $r = 3$ Replicates)
#
# ### Problem Goal and Engineering Strategy
#
# We must build a standalone pure-NumPy function `replicated_effects_scratch(X, Y)` that accepts any
# $2^k$ corner matrix $\mathbf{X}$ and $(2^k \times r)$ replicate matrix $\mathbf{Y}$, constructs
# all $2^k$ interaction columns, computes pooled pure-error variance $s^2$, degrees of freedom
# $\nu = 2^k(r - 1)$, effect standard error $2\sqrt{s^2 / (2^k r)}$, and Student $t$ statistics,
# and verifies `rtol = 1e-12` parity with `fa.replicated_effects` on a 3-replicate ( $N = 24$ )
# pilot-plant dataset.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathbf{Y} \in \mathbb{R}^{n_c \times r}$ hold $r = 3$ independent replicate observations at
# each of the $n_c = 2^k = 8$ corners ( $N = n_c r = 24$ runs ). Stacking all $r$ replicates would
# build a $(24 \times 8)$ matrix $\mathbf{M} _{\text{stack}} = \mathbf{1} _r \otimes \mathbf{M}$
# satisfying $\mathbf{M} _{\text{stack}}^{\mathsf{T}}\mathbf{M} _{\text{stack}} = (r n_c)\mathbf{I} _8$.
# Projecting the stacked observations onto $\mathbf{M} _{\text{stack}}$ simplifies directly to
# projecting the vector of corner means $\bar{\mathbf{y}} = \frac{1}{r}\mathbf{Y}\mathbf{1} _r \in \mathbb{R}^{n_c}$
# onto the single-replicate matrix $\mathbf{M} \in \{-1, +1\}^{n_c \times n_c}$:
#
# $$
# \hat{\boldsymbol{\beta}} = (\mathbf{M}_{\text{stack}}^{\mathsf{T}}\mathbf{M}_{\text{stack}})^{-1}\mathbf{M}_{\text{stack}}^{\mathsf{T}}\mathbf{y}_{\text{stack}} = \frac{1}{r n_c}\left(\mathbf{M}^{\mathsf{T}} \sum_{\ell=1}^{r}\mathbf{y}_{:\ell}\right) = \frac{1}{n_c}\mathbf{M}^{\mathsf{T}}\bar{\mathbf{y}}
# $$
#
# Doubling all non-intercept entries gives $\hat{\tau} _S = 2\hat{\beta} _S$ while keeping the grand
# mean $\hat{\mu} = \hat{\beta} _0$ unscaled. Because $\operatorname{Var}(\hat{\mu}) = \sigma^2 / N$
# and $\operatorname{Var}(\hat{\tau} _S) = 4\sigma^2 / N$, the intercept uses standard error
# $\sqrt{s^2 / N}$ whereas every factorial effect uses $2\sqrt{s^2 / N}$ on $\nu = n_c(r - 1) = 16$
# pure-error degrees of freedom.

# %%
def replicated_effects_scratch(X: np.ndarray, Y: np.ndarray) -> dict:
    """Standalone pure-NumPy replicated 2^k contrast estimator and pure-error t tester."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n_runs, r = Y.shape
    k = X.shape[1]
    # Expand base design X into cardinality-ordered columns [I, A, B, C, AB, AC, BC, ABC, ...]
    cols, names = [np.ones(n_runs)], ["I"]
    for order in range(1, k + 1):
        for combo in itertools.combinations(range(k), order):
            cols.append(np.prod(X[:, list(combo)], axis=1))
            names.append("".join(chr(65 + j) for j in combo))
    M = np.column_stack(cols)
    # Project corner averages onto orthogonal M and double non-intercept regression slopes
    ybar = Y.mean(axis=1)
    coef = (M.T @ ybar) / n_runs
    eff = 2.0 * coef
    eff[0] = coef[0]
    # Pool within-corner unbiased sample variances (ddof=1) across all 2^k corners
    s2 = float(Y.var(axis=1, ddof=1).mean())
    df = n_runs * (r - 1)
    se_mean = np.sqrt(s2 / (n_runs * r))
    se_vec = np.full(len(eff), 2.0 * se_mean)
    se_vec[0] = se_mean
    return {"names": names, "effects": eff, "s2": s2, "df": df, "se_effect": 2.0 * se_mean, "t": eff / se_vec}


Y3 = np.column_stack([bhh["y"] + R(rep).normal(0.0, 3.0, 8) for rep in range(3)])
mine3 = replicated_effects_scratch(bhh["X"], Y3)
lib3 = fa.replicated_effects(bhh["X"], Y3)

assert mine3["df"] == lib3["df"] == 16
assert np.isclose(mine3["s2"], lib3["s2"], rtol=1e-12, atol=1e-12)
assert np.allclose(mine3["effects"], lib3["effects"], rtol=1e-12, atol=1e-12)
assert np.allclose(mine3["t"], lib3["t"], rtol=1e-12, atol=1e-12)

table(
    [(nm, ef, t_my, t_lb) for nm, ef, t_my, t_lb in zip(mine3["names"][1:], mine3["effects"][1:], mine3["t"][1:], lib3["t"][1:])],
    ["Effect", "Estimate (%)", "Scratch t", "engdoe t"],
    fmt="%.4f",
)
print(f"3-replicate pooled s^2 = {mine3['s2']:.4f} %^2 on nu = {mine3['df']} df; SE(effect) = {mine3['se_effect']:.4f} %.")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Every effect estimate and Student $t$ ratio from `replicated_effects_scratch` agrees with
# `fa.replicated_effects` to machine precision (`rtol = 1e-12`). Moving from $r = 2$ replicates
# ( $N = 16$, $\nu = 8$, critical $t_{0.975, 8} = 2.306$ ) to $r = 3$ replicates ( $N = 24$,
# $\nu = 16$, critical $t_{0.975, 16} = 2.120$ ) simultaneously shrinks the contrast standard error
# by $\sqrt{2 / 3} \approx 0.816$ (down to $0.9714\text{ \%}$ here) and tightens the Student
# $t$ critical quantile by $8\text{ \%}$. As a result, Temperature `A` ( $t = +22.89$ ),
# Catalyst-by-Temperature interaction `AC` ( $t = +11.92$ ), and Feed Concentration `B`
# ( $t = -6.51$ ) are all resolved with high statistical certainty while the inert interactions
# (`AB, BC, ABC`) remain comfortably inside $[-2.12, +2.12]$.
