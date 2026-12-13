# %% [markdown]
# # 01 · Worked Solutions — Two-Level Factorial Designs
#
# These worked solutions accompany the end-of-chapter exercises in
# [Chapter 01](../notebooks/01_two_level_factorials.ipynb). Each solution derives the
# analytical expectation from linear-model and orthogonal-contrast theory, executes
# self-verifying computations with explicit numerical assertions, and interprets the quantitative
# findings in the context of chemical pilot-plant experimentation.

# %%
import itertools
from engdoe import analysis, datasets, factorial as fa, models

# %% [markdown]
# ## Exercise 1 — [Verify] Replicated Pilot-Plant Standard-Error Scaling Law
#
# ### Mathematical Derivation
#
# For an orthogonal $2^k$ factorial design replicated $r$ independent times across all $2^k$
# corner operating states, the total batch count is $N = r 2^k$. Within each distinct corner
# $i \in \{1, \dots, 2^k\}$, the sample variance across replicates
# $s_i^2 = \frac{1}{r - 1}\sum_{\ell=1}^{r}(y_{i\ell} - \bar{y} _{i\cdot})^2$ is an unbiased
# estimator of the batch-to-batch error variance $\sigma^2$ on $r - 1$ degrees of freedom, and
# $(r - 1) s_i^2 / \sigma^2 \sim \chi^2_{r-1}$ under Gaussian noise. Because replicate batches
# are executed independently across corners, pooling the $2^k$ within-corner variances equally
# produces $s^2 = 2^{-k}\sum_{i=1}^{2^k} s_i^2$, which satisfies $\mathbb{E}[s^2] = \sigma^2$
# with $\nu s^2 / \sigma^2 \sim \chi^2_{\nu}$ on $\nu = 2^k(r - 1)$ pure-error degrees of
# freedom.
#
# Every full factorial contrast compares $N/2$ high-level observations against $N/2$ low-level
# observations, giving exact contrast variance $\operatorname{Var}(\hat{\tau} _S) = 4\sigma^2 / N$.
# Substituting $k = 3$ and $r = 2$ ( $N = 16$ total pilot-plant batches, $\nu = 8$ pure-error
# degrees of freedom ) yields a theoretical effect standard error of
# $\operatorname{SE} _{\text{true}}(\hat{\tau} _S) = 2\sigma / \sqrt{16} = \sigma / 2$:
# specifically $1.50\text{ \%}$ yield at $\sigma = 3.0\text{ \%}$ and $3.00\text{ \%}$ yield at
# $\sigma = 6.0\text{ \%}$. Note that because the square-root function is strictly concave,
# Jensen's inequality implies $\mathbb{E}[\operatorname{SE}(\hat{\tau} _S)] < \sqrt{\mathbb{E}[\operatorname{SE}(\hat{\tau} _S)^2]} = 2\sigma / \sqrt{N}$;
# therefore the root-mean-square standard error across Monte Carlo campaigns is the exact
# unbiased finite-sample comparator for $2\sigma / \sqrt{N}$.

# %%
bhh = models.bhh_pilot_plant()
n_mc = 2500
mc_summary = {}

for sd in (3.0, 6.0):
    s2_draws = np.empty(n_mc)
    se_draws = np.empty(n_mc)
    for trial in range(n_mc):
        g = R(10000 * int(sd) + trial)
        Y_rep = np.column_stack([bhh["y"] + g.normal(0.0, sd, 8) for _ in range(2)])
        re = fa.replicated_effects(bhh["X"], Y_rep)
        s2_draws[trial] = re["s2"]
        se_draws[trial] = re["se_effect"]
    se_theory = 2.0 * sd / np.sqrt(16.0)
    rms_se = float(np.sqrt(np.mean(se_draws**2)))
    assert abs(s2_draws.mean() - sd**2) / (sd**2) < 0.03
    assert abs(rms_se - se_theory) / se_theory < 0.02
    mc_summary[sd] = {"s2_draws": s2_draws, "se_draws": se_draws, "se_theory": se_theory, "rms_se": rms_se}

table(
    [
        (sd, sd**2, mc_summary[sd]["s2_draws"].mean(), mc_summary[sd]["se_theory"], mc_summary[sd]["rms_se"])
        for sd in (3.0, 6.0)
    ],
    ["True sigma (%)", "True sigma^2", "MC mean s^2", "Theory 2*sigma/sqrt(16) (%)", "RMS SE(effect) (%)"],
    fmt="%.4f",
)

# %% [markdown]
# ### Physical Interpretation
#
# Doubling batch noise from $3.0\text{ \%}$ to $6.0\text{ \%}$ doubles every factorial
# contrast's standard error from $1.50\text{ \%}$ to $3.00\text{ \%}$. At $\sigma = 6.0\text{ \%}$,
# the concentration main effect of $-5.0\text{ \%}$ sits at only $-1.67$ standard errors —
# below the $5\text{ \%}$ two-sided critical threshold $t_{0.975, 8} = 2.306$ — so a noisy
# 16-run campaign frequently misses a real $5\text{ \%}$ yield penalty. Restoring a
# $1.50\text{ \%}$ standard error under $\sigma = 6.0\text{ \%}$ requires either tightening
# physical batch control (better temperature regulation and assay workup) or quadrupling the
# total batch budget to $N = 64$ runs ( $r = 8$ replicates ).
#
# ## Exercise 2 — [Diagnose] Bias, Precision, and Variance Inflation After Fixing `std_order 11`
#
# ### Mathematical Derivation
#
# On the planned orthogonal 16-run $2^4$ design, the 5-column active model matrix
# $\mathbf{M} _0 = [\mathbf{1}, \mathbf{x} _A, \mathbf{x} _B, \mathbf{x} _C, \mathbf{x} _A \odot \mathbf{x} _C]$
# satisfies $\mathbf{M} _0^{\mathsf{T}}\mathbf{M} _0 = 16\mathbf{I} _5$. Consequently, every
# variance inflation factor defined relative to an $N$ run orthogonal benchmark,
# $\mathrm{VIF} _j = 16 [(\mathbf{M} _0^{\mathsf{T}}\mathbf{M} _0)^{-1}] _{jj}$, equals $1.000$
# identically.
#
# When `std_order 11` (planned coded settings $x_A = -1, x_B = +1, x_C = -1, x_D = +1$, sorted
# 0-based index `10`) was physically executed at high temperature $x_A = +1$, two terms in the
# true response shifted simultaneously: $+6 x_A$ changed by $+12\text{ \%}$ and $+4 x_A x_C$
# changed by $-8\text{ \%}$ (since $x_C = -1$ ), creating a net $+4\text{ \%}$ deterministic
# discrepancy at that corner. Updating $x_A \mapsto +1$ in $\mathbf{M} _c$ perturbs
# $\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c$ away from $16\mathbf{I} _5$ by $\pm 2$ in the
# off-diagonal entries linking `I`, `A`, `B`, `C`, and `AC`. Solving the rank-checked
# least-squares system $(\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c)\hat{\boldsymbol{\beta}} _c = \mathbf{M} _c^{\mathsf{T}}\mathbf{y}$
# eliminates the model-misspecification bias at the minor cost of $\mathrm{VIF} _j > 1$.

# %%
rc = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#")
fac = rc[rc.std_order <= 16].sort_values("std_order")
Xr = fac[["temperature", "time", "catalyst", "stirring"]].to_numpy(dtype=float)
yr = fac["yield"].to_numpy(dtype=float)

Xc = Xr.copy()
Xc[10, 0] *= -1.0  # std_order 11 sits at 0-based index 10 after sorting 1..16

active_terms = ["A", "B", "C", "AC"]
fit_raw = analysis.fit_terms(Xr, yr, active_terms)
fit_cor = analysis.fit_terms(Xc, yr, active_terms)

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

# Panel (a): Monte Carlo sampling distribution of SE(effect) at sigma = 3 % and 6 %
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
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", "Replicated SE scaling (N = 16)")

# Panel (b): Active effects +/- 95 % CI before vs after correcting std_order 11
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
axes[1].set_xlabel("Active reactor model term")
axes[1].set_ylabel("Full factorial effect (% yield)")
axes[1].legend(loc="lower left", fontsize=7.5)
panel_label(axes[1], "(b)", "Effect estimates and 95 % CIs")

show_figure(fig, "sol01_replication_and_miscode_fix")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (b) demonstrates why auditing and correcting a miscoded run is far superior to either
# ignoring or deleting it. Leaving the miscode uncorrected biases the temperature main effect
# downward by $0.59\text{ \%}$ and inflates the residual standard deviation to
# $\hat{\sigma} = 1.78\text{ \%}$, widening every $95\text{ \%}$ confidence bar. Updating
# `std_order 11` to its actual executed temperature incurs a tiny geometric inflation of
# $\mathrm{VIF} = 1.052$ (only a $2.6\text{ \%}$ increase in $\sqrt{\mathrm{VIF}}$ ) while
# lowering $\hat{\sigma}$ by $30\text{ \%}$ to $1.24\text{ \%}$ and centring all four confidence
# intervals tightly around the true process parameters $(+12, +6, -4, +8)\text{ \%}$.
#
# ## Exercise 3 — [Extend] From-Scratch `replicated_effects` Solver ( $r = 3$ Replicates)
#
# ### Mathematical Formulation and Verification
#
# Given $r = 3$ independent replicates at each of the $n_c = 2^3 = 8$ pilot-plant corners
# ( $N = 24$ total runs, $\nu = 8(3 - 1) = 16$ pure-error degrees of freedom ), orthogonal
# contrasts operate directly on the vector of corner means $\bar{\mathbf{y}} \in \mathbb{R}^8$
# via $\hat{\boldsymbol{\beta}} = \frac{1}{8}\mathbf{M}^{\mathsf{T}}\bar{\mathbf{y}}$ and
# $\hat{\tau} _S = 2\hat{\beta} _S$ for $S \neq I$. Pooling the 8 sample variances (`ddof = 1`)
# provides $s^2$, $\operatorname{SE}(\hat{\mu}) = \sqrt{s^2 / 24}$, and
# $\operatorname{SE}(\hat{\tau} _S) = 2\sqrt{s^2 / 24}$, matching `fa.replicated_effects` to
# floating-point machine precision.

# %%
def replicated_effects_scratch(X: np.ndarray, Y: np.ndarray) -> dict:
    """Standalone pure-NumPy replicated 2^k contrast estimator and pure-error t tester."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n_runs, r = Y.shape
    k = X.shape[1]
    cols, names = [np.ones(n_runs)], ["I"]
    for order in range(1, k + 1):
        for combo in itertools.combinations(range(k), order):
            cols.append(np.prod(X[:, list(combo)], axis=1))
            names.append("".join(chr(65 + j) for j in combo))
    M = np.column_stack(cols)
    ybar = Y.mean(axis=1)
    coef = (M.T @ ybar) / n_runs
    eff = 2.0 * coef
    eff[0] = coef[0]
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
