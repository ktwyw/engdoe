# %% [markdown]
# # 12 · Worked Solutions — Random and Mixed Effects ANOVA
#
# Companion worked solutions for [Chapter 12](../notebooks/12_random_and_mixed_effects_anova.ipynb). Each solution derives the governing Expected Mean Square or likelihood equations, verifies them via NumPy assertions, and interprets the engineering consequences.

# %% [markdown]
# ## Exercise 1 — [Verify] Method-of-Moments Variance Components versus Balanced REML
#
# ### Mathematical Derivation
#
# For a balanced one-way random-effects layout ( $a$ lots, $n$ observations per lot, $N = an$ ), orthogonal Helmert contrasts decouple the $(N - 1)$ zero-mean error-contrast subspace into $(a - 1)$ between-lot contrasts with eigenvalue $\lambda_1 = \sigma^2 + n\sigma_\tau^2$ and $a(n - 1)$ within-lot contrasts with eigenvalue $\lambda_2 = \sigma^2$. Up to an additive constant, the exact Restricted Maximum Likelihood (REML) log-likelihood is
#
# $$
# \ell_{\text{REML}}(\sigma_\tau^2, \sigma^2) = -\frac{a - 1}{2}\ln(\sigma^2 + n\sigma_\tau^2) - \frac{a(n - 1)}{2}\ln\sigma^2 - \frac{SS_A}{2(\sigma^2 + n\sigma_\tau^2)} - \frac{SS_E}{2\sigma^2}.
# $$
#
# Differentiating unrestrictedly with respect to $\lambda_1$ and $\lambda_2$ gives the unique stationary point $\hat{\lambda} _1 = SS_A / (a - 1) = MS_A$ and $\hat{\lambda} _2 = SS_E / [a(n - 1)] = MS_E$. Whenever $MS_A \ge MS_E$, $\hat{\sigma} _\tau^2 = (MS_A - MS_E)/n \ge 0$ lies inside the feasible cone $\sigma_\tau^2 \ge 0$. Whenever $MS_A < MS_E$, $\partial \ell_{\text{REML}} / \partial \sigma_\tau^2 < 0$ across all $\sigma_\tau^2 \ge 0$, pushing the constrained maximum onto the boundary $\hat{\sigma}_{\tau,\text{REML}}^2 = 0$ (with pooled $\hat{\sigma} _{\text{REML}}^2 = (SS_A + SS_E)/(N - 1)$ ). Thus $\hat{\sigma} _{\tau,\text{REML}}^2 = \max\left(0, (MS_A - MS_E)/n\right)$ matches the truncated ANOVA estimator identically on every balanced sample, whereas unbalanced group sizes $n_i$ break eigenvalue decoupling and cause REML and method of moments to diverge.

# %%
from scipy.optimize import minimize_scalar

from engdoe import anova as an, special as sf


def balanced_reml_one_way(groups: list[np.ndarray]) -> tuple[float, float]:
    """Numerical maximization of exact balanced 1-way REML log-likelihood over sigma_tau^2 >= 0, sigma^2 > 0."""
    ow = an.one_way(groups)
    a = len(groups)
    n = int(ow["n"][0])
    df1, df2 = a - 1, a * (n - 1)
    ss_a, ss_e = ow["ss_treatment"], ow["ss_error"]

    # Profile over ratio gamma = sigma_tau^2 / sigma^2 >= 0, where optimal sigma^2(gamma) has closed form
    def neg_profile_reml(gam: float) -> float:
        lam_ratio = 1.0 + n * gam
        sig2_hat = (ss_a / lam_ratio + ss_e) / (df1 + df2)
        return 0.5 * (df1 * np.log(sig2_hat * lam_ratio) + df2 * np.log(sig2_hat) + df1 + df2)

    res = minimize_scalar(neg_profile_reml, bounds=(0.0, 200.0), method="bounded", options={"xatol": 1e-13})
    gam_opt = float(res.x) if neg_profile_reml(float(res.x)) < neg_profile_reml(0.0) else 0.0
    sig2_opt = (ss_a / (1.0 + n * gam_opt) + ss_e) / (df1 + df2)
    return gam_opt * sig2_opt, sig2_opt


a_lots, n_rep = 6, 4
mom_vals, reml_vals, truncated_flags = [], [], []
for trial in range(150):
    gt = R(1000 + trial)
    lot_mu = gt.normal(0.0, np.sqrt(1.5), size=a_lots)
    grps = [lot_mu[i] + gt.normal(0.0, 1.0, size=n_rep) for i in range(a_lots)]
    mom_est = an.one_way(grps, random_effects=True)["sigma2_treatment"]
    reml_est, _ = balanced_reml_one_way(grps)
    mom_vals.append(mom_est)
    reml_vals.append(reml_est)
    truncated_flags.append(mom_est == 0.0)

mom_arr = np.array(mom_vals)
reml_arr = np.array(reml_vals)
max_diff = float(np.max(np.abs(mom_arr - reml_arr)))

assert max_diff < 1e-6
assert int(np.sum(truncated_flags)) >= 2

print(f"150 balanced trials: mean sigma_tau^2 MoM = {mom_arr.mean():.4f}, REML = {reml_arr.mean():.4f}")
print(f"Max |MoM - REML| = {max_diff:.2e} | Boundary-truncated trials (MS_A < MS_E): {int(np.sum(truncated_flags))}/150")

# %% [markdown]
# **Physical Interpretation:** For balanced Gage and batch studies, closed-form ANOVA method of moments (`anova.one_way(..., random_effects=True)`) delivers the exact REML lot variance component in microseconds without iterative optimization. Iterative REML becomes essential only when lost samples make lot sizes $n_i$ unequal.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Restricted versus Unrestricted Mixed-Model Tests of Random Factor B
#
# ### Mathematical Derivation
#
# Under the **unrestricted** two-way mixed model, cell interactions $(\tau\beta) _{ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\tau\beta}^2)$ are drawn independently without forcing $\sum_{i=1}^a (\tau\beta) _{ij} = 0$ within each random lot $j$. Averaging over the $a$ levels of $A$ leaves a non-vanishing residual interaction shift $\overline{(\tau\beta)} _{\cdot j} \sim \mathcal{N}(0, \sigma_{\tau\beta}^2 / a)$ inside lot mean $\bar{y}_{\cdot j \cdot}$, changing the Expected Mean Square of $B$ to
#
# $$
# \mathbb{E}_{\text{unrest}}[MS_B] = \sigma^2 + n\sigma_{\tau\beta}^2 + an\sigma_\beta^2.
# $$
#
# Consequently, when physical interactions do not sum to zero across the fixed treatments, testing $H_0 : \sigma_\beta^2 = 0$ via the restricted denominator $F_{\text{rest}} = MS_B / MS_E$ compares $\sigma^2 + n\sigma_{\tau\beta}^2$ against $\sigma^2$, causing false rejections of $\sigma_\beta^2 = 0$, whereas $F_{\text{unrest}} = MS_B / MS_{AB}$ cancels $\sigma^2 + n\sigma_{\tau\beta}^2$ cleanly.

# %%
a_m, b_m, n_m = 3, 5, 3
A_m = np.repeat(np.arange(a_m), b_m * n_m)
B_m = np.tile(np.repeat(np.arange(b_m), n_m), a_m)

rej_rest = rej_unrest = 0
n_sim2 = 500
for k in range(n_sim2):
    gk = R(5000 + k)
    # sigma_beta = 0 (no main effect of B), unrestricted i.i.d. interaction sd = 2.0, error sd = 1.0
    ab_unrest = gk.normal(0.0, 2.0, size=(a_m, b_m))
    y_u = 20.0 + np.array([-3.0, 0.0, 3.0])[A_m] + ab_unrest[A_m, B_m] + gk.normal(0.0, 1.0, size=len(A_m))
    tw = an.two_way(y_u, A_m, B_m, model="mixed")
    p_rest = tw["tests"]["B"]["p"]  # MS_B / MS_E on (4, 30) df
    f_unrest = tw["ms"]["B"] / tw["ms"]["AB"]
    p_unrest = float(sf.f_sf(f_unrest, tw["df"]["B"], tw["df"]["AB"]))  # MS_B / MS_AB on (4, 8) df
    rej_rest += p_rest < 0.05
    rej_unrest += p_unrest < 0.05

rate_rest = 100.0 * rej_rest / n_sim2
rate_unrest = 100.0 * rej_unrest / n_sim2

assert rate_rest > 45.0
assert rate_unrest <= 8.0

print(f"Null sigma_B^2 = 0 under unrestricted interactions: F_rest (MS_B/MS_E) rejects {rate_rest:.1f}%, F_unrest (MS_B/MS_AB) rejects {rate_unrest:.1f}%")

# %% [markdown]
# **Physical Interpretation:** Whether $\sum_{i=1}^a (\tau\beta) _{ij} = 0$ holds is a physical modeling question: if $\beta_j$ is *defined* as Lot $j$'s average performance across the three specified plant cure temperatures, then deviations around that three-temperature average sum to zero by construction (the Cornfield-Tukey restricted model) and $\sigma_\beta^2$ represents variation of that three-temperature lot average. Only if one separates an abstract baseline lot shift from independent cell perturbations does the unrestricted model apply.

# %% [markdown]
# ## Exercise 3 — [Extend] Three-Factor Gauge R&R and Positive Quasi-F Satterthwaite Synthesis
#
# ### Mathematical Derivation
#
# In a balanced $a \times b \times c$ all-random Gauge R&R study with $n$ replicates per cell ( $N = abcn$ ), the Expected Mean Squares for main effect $A$ and its interacting strata are
#
# $$
# \begin{aligned}
# \mathbb{E}[MS_A] &= \sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2 + bcn\sigma_A^2, \\
# \mathbb{E}[MS_{AB}] &= \sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2, \qquad \mathbb{E}[MS_{AC}] = \sigma^2 + n\sigma_{ABC}^2 + bn\sigma_{AC}^2, \qquad \mathbb{E}[MS_{ABC}] = \sigma^2 + n\sigma_{ABC}^2.
# \end{aligned}
# $$
#
# Under $H_0 : \sigma_A^2 = 0$, the subtractive denominator $M_{\text{sub}} = MS_{AB} + MS_{AC} - MS_{ABC}$ satisfies $\mathbb{E}[M_{\text{sub}}] = \mathbb{E}[MS_A]$, but whenever $\sigma_{ABC}^2$ is appreciable relative to $\sigma_{AB}^2$ and $\sigma_{AC}^2$, sampling variability can drive $M_{\text{sub}} \le 0$. Rearranging the equality $\mathbb{E}[MS_A] + \mathbb{E}[MS_{ABC}] = \mathbb{E}[MS_{AB}] + \mathbb{E}[MS_{AC}]$ under $H_0$ motivates the Hudson-Krutchkoff positive quasi $F$ statistic
#
# $$
# F^{\ast} = \frac{M_{\text{num}}}{M_{\text{den}}} = \frac{MS_A + MS_{ABC}}{MS_{AB} + MS_{AC}},
# $$
#
# where *both* $M_{\text{num}}$ and $M_{\text{den}}$ use strictly positive weights $[+1, +1]$, guaranteeing positivity and stable Satterthwaite degrees of freedom $(\hat{\nu} _{\text{num}}, \hat{\nu} _{\text{den}})$ on every realization.

# %%
def three_way_ms(Y4: np.ndarray) -> dict:
    """Exact balanced 3-way ANOVA mean squares from array Y4 of shape (a, b, c, n)."""
    a, b, c, n = Y4.shape
    gm = float(Y4.mean())
    m_a = Y4.mean(axis=(1, 2, 3))
    m_b = Y4.mean(axis=(0, 2, 3))
    m_c = Y4.mean(axis=(0, 1, 3))
    m_ab = Y4.mean(axis=(2, 3))
    m_ac = Y4.mean(axis=(1, 3))
    m_bc = Y4.mean(axis=(0, 3))
    m_abc = Y4.mean(axis=3)

    ss_a = b * c * n * float(np.sum((m_a - gm) ** 2))
    ss_ab = c * n * float(np.sum((m_ab - m_a[:, None] - m_b[None, :] + gm) ** 2))
    ss_ac = b * n * float(np.sum((m_ac - m_a[:, None] - m_c[None, :] + gm) ** 2))
    ss_abc = n * float(
        np.sum(
            (
                m_abc
                - m_ab[:, :, None]
                - m_ac[:, None, :]
                - m_bc[None, :, :]
                + m_a[:, None, None]
                + m_b[None, :, None]
                + m_c[None, None, :]
                - gm
            )
            ** 2
        )
    )
    ss_e = float(np.sum((Y4 - m_abc[:, :, :, None]) ** 2))
    df_a, df_ab, df_ac, df_abc, df_e = a - 1, (a - 1) * (b - 1), (a - 1) * (c - 1), (a - 1) * (b - 1) * (c - 1), a * b * c * (n - 1)
    return {
        "ms": {"A": ss_a / df_a, "AB": ss_ab / df_ab, "AC": ss_ac / df_ac, "ABC": ss_abc / df_abc, "E": ss_e / df_e},
        "df": {"A": df_a, "AB": df_ab, "AC": df_ac, "ABC": df_abc, "E": df_e},
    }


a3, b3, c3, n3 = 3, 3, 3, 2
n_trials3 = 400
sub_nonpos = 0
rej_sub_valid = 0
rej_pos = 0
p_pos_list, m_sub_list = [], []

for t_idx in range(n_trials3):
    g3 = R(9000 + t_idx)
    # Null sigma_A = 0; active interactions sigma_AB = sigma_AC = 0.8, sigma_ABC = 1.2, repeatability sigma = 0.5 um
    eff_b = g3.normal(0.0, 1.0, (1, b3, 1, 1))
    eff_c = g3.normal(0.0, 1.0, (1, 1, c3, 1))
    eff_ab = g3.normal(0.0, 0.8, (a3, b3, 1, 1))
    eff_ac = g3.normal(0.0, 0.8, (a3, 1, c3, 1))
    eff_bc = g3.normal(0.0, 0.8, (1, b3, c3, 1))
    eff_abc = g3.normal(0.0, 1.2, (a3, b3, c3, 1))
    Y4 = 50.0 + eff_b + eff_c + eff_ab + eff_ac + eff_bc + eff_abc + g3.normal(0.0, 0.5, (a3, b3, c3, n3))

    res3 = three_way_ms(Y4)
    ms, df = res3["ms"], res3["df"]

    # (a) Subtractive Satterthwaite MS_AB + MS_AC - MS_ABC
    m_sub_val = ms["AB"] + ms["AC"] - ms["ABC"]
    m_sub_list.append(m_sub_val)
    if m_sub_val <= 0.0:
        sub_nonpos += 1
    else:
        sat_sub = an.satterthwaite([ms["AB"], ms["AC"], ms["ABC"]], [df["AB"], df["AC"], df["ABC"]], weights=[1.0, 1.0, -1.0])
        p_sub = float(sf.f_sf(ms["A"] / sat_sub["ms"], df["A"], sat_sub["df"]))
        rej_sub_valid += p_sub < 0.05

    # (b) Positive quasi-F (MS_A + MS_ABC) / (MS_AB + MS_AC)
    sat_num = an.satterthwaite([ms["A"], ms["ABC"]], [df["A"], df["ABC"]], weights=[1.0, 1.0])
    sat_den = an.satterthwaite([ms["AB"], ms["AC"]], [df["AB"], df["AC"]], weights=[1.0, 1.0])
    p_pos = float(sf.f_sf(sat_num["ms"] / sat_den["ms"], sat_num["df"], sat_den["df"]))
    p_pos_list.append(p_pos)
    rej_pos += p_pos < 0.05

rate_pos = 100.0 * rej_pos / n_trials3
assert sub_nonpos >= 8
assert 2.0 <= rate_pos <= 8.0

fig, axes = figure(1, 2)

# Panel (a): Exact identity of balanced REML vs ANOVA method of moments across 150 trials (Exercise 1)
axes[0].scatter(mom_arr, reml_arr, s=28, color=COLORS["cobalt"], alpha=0.75, edgecolor="none", label="150 simulated experiments")
lim_hi = float(max(mom_arr.max(), reml_arr.max()) * 1.06)
axes[0].plot([0.0, lim_hi], [0.0, lim_hi], ls="--", lw=1.2, color=COLORS["crimson"], label="Exact 1:1 identity line")
axes[0].set_xlabel("ANOVA method-of-moments sigma_tau^2 (-)")
axes[0].set_ylabel("Exact balanced REML sigma_tau^2 (-)")
axes[0].set_xlim(-0.15, lim_hi)
axes[0].set_ylim(-0.15, lim_hi)
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "Balanced MoM vs REML agreement")

# Panel (b): Subtractive denominator distribution showing M_sub <= 0 breakdowns vs positive quasi-F stability
axes[1].hist(m_sub_list, bins=24, color=COLORS["cerulean"], edgecolor="white", lw=0.7, label="M_sub = MS_AB + MS_AC - MS_ABC")
axes[1].axvline(0.0, color=COLORS["carmine"], ls="--", lw=1.5, label=f"Invalid M_sub <= 0 ({sub_nonpos}/{n_trials3} trials)")
axes[1].set_xlabel("Synthesized denominator M_sub (um^2)")
axes[1].set_ylabel("Simulation count (-)")
axes[1].set_ylim(0.0, 54.0)
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Subtractive Satterthwaite breakdown")

show_figure(fig, "sol12_reml_and_satterthwaite")

print(f"Subtractive Satterthwaite non-positive failures: {sub_nonpos}/{n_trials3} ({100.0 * sub_nonpos / n_trials3:.1f}%)")
print(f"Positive quasi-F Type I rejection rate under H0 : {rate_pos:.2f}% (nominal 5.00%)")

# %% [markdown]
# ### How to Read the Verification Figure
#
# - **Panel (a)** plots numerical Restricted Maximum Likelihood estimates $\hat{\sigma}_{\tau,\text{REML}}^2$ against closed-form ANOVA method-of-moments estimates $\max[0, (MS_A - MS_E)/n]$ across $150$ simulated balanced one-way lot studies ( $a = 6, n = 4$ ). Every marker falls directly on the dashed crimson $1:1$ identity line, including the boundary trials stacked at $(0, 0)$ where sampling variation yielded $MS_A < MS_E$.
# - **Panel (b)** shows the empirical sampling distribution of the subtractive Satterthwaite denominator $M_{\text{sub}} = MS_{AB} + MS_{AC} - MS_{ABC}$ ( $\mu\text{m}^2$ ) across $400$ three-factor Gauge R&R realizations with strong three-way interaction ( $\sigma_{ABC} = 1.2\text{ }\mu\text{m}$ ). Bars to the left of the dashed carmine zero line represent invalid non-positive denominators where subtractive Satterthwaite testing breaks down completely.

# %% [markdown]
# **Physical Interpretation:** Panel (a) confirms visually that every single balanced one-way experiment falls on the $1:1$ diagonal between closed-form ANOVA method of moments and REML, including the cluster pinned at $(0, 0)$ whenever $MS_A < MS_E$. Panel (b) demonstrates why three-factor Gauge R&R software prefers the positive quasi-F ratio $(MS_A + MS_{ABC})/(MS_{AB} + MS_{AC})$: when three-way part-operator-gauge interaction $\sigma_{ABC}$ is large, the subtractive formula $MS_{AB} + MS_{AC} - MS_{ABC}$ crosses below zero in several percent of studies, whereas positive synthesis succeeds on $100\%$ of trials with well-calibrated $5\%$ false-positive control.
