# %% [markdown]
# # 12 · Worked Solutions — Random and Mixed Effects ANOVA
#
# Companion self-study worked solutions for [Chapter 12](../notebooks/12_random_and_mixed_effects_anova.ipynb). Each exercise moves from engineering context and step-by-step Expected Mean Square or likelihood derivations to annotated NumPy verification, printed-output walkthroughs, and visual checks.

# %% [markdown]
# ## Exercise 1 — [Verify] Method-of-Moments Variance Components versus Balanced REML
#
# ### Problem Goal and Engineering Strategy
#
# Modern mixed-model libraries estimate variance components by **Restricted Maximum Likelihood (REML)**, whereas classical engineering Gage and lot studies compute closed-form **ANOVA method-of-moments (MoM)** estimates truncated at zero: $\hat{\sigma} _\tau^2 = \max[0, (MS_A - MS_E)/n]$. Our goal is to understand gently *what* REML actually maximizes using error contrasts, prove by elementary calculus why balanced one-way REML and truncated ANOVA MoM produce the exact same number on every single dataset, and verify that exact agreement across $150$ simulated lot audits.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **What is a Helmert error contrast?** In the balanced one-way random model $y_{ij} = \mu + \tau_i + \varepsilon_{ij}$ ( $i = 1, \dots, a$ lots; $j = 1, \dots, n$ repeats; $N = an$ ), ordinary maximum likelihood estimates $\mu$, $\sigma_\tau^2$, and $\sigma^2$ jointly, which biases $\sigma_\tau^2$ downward because it forgets that $1$ degree of freedom was spent estimating $\hat{\mu} = \bar{y}_{\cdot\cdot}$. REML eliminates $\mu$ *before* writing the likelihood by projecting $\mathbf{y} \in \mathbb{R}^N$ onto $N - 1$ mutually orthogonal unit vectors $\mathbf{k}_m$ satisfying $\mathbf{k} _m^{\top}\mathbf{1} _N = 0$ (*error contrasts*—weighted differences whose coefficients sum to zero, so $\mathbf{k} _m^{\top}(\mu\mathbf{1} _N) = 0$ cancels $\mu$ identically).
#
# 2. **Decoupling into within-lot and between-lot eigenvalues:** Orthogonal **Helmert contrasts** build those $N - 1$ unit vectors in two clean blocks:
#    - **Within-lot contrasts** ( $a(n - 1)$ vectors): differences among repeats *inside* the same lot $i$ (e.g., $(y_{i1} - y_{i2})/\sqrt{2}$ ). Here $\tau_i - \tau_i = 0$ cancels the lot offset too, leaving independent Gaussian variables of variance $\lambda_2 = \sigma^2$ whose squared lengths sum to $SS_E$.
#    - **Between-lot contrasts** ( $a - 1$ vectors): orthogonal differences among the lot averages $\bar{y}_{i\cdot}$. Each unit contrast has variance $\lambda_1 = \sigma^2 + n\sigma_\tau^2$, and their squared lengths sum to $SS_A$.
#
# 3. **Solving the REML stationary equations:** Because the $N - 1$ Helmert contrasts are mutually independent zero-mean Gaussians, their exact joint log-likelihood (up to an additive constant) separates into two scalar terms in $(\lambda_1, \lambda_2)$:
#
#    $$
#    \ell_{\text{REML}}(\lambda_1, \lambda_2) = -\frac{a - 1}{2}\ln\lambda_1 - \frac{a(n - 1)}{2}\ln\lambda_2 - \frac{SS_A}{2\lambda_1} - \frac{SS_E}{2\lambda_2}, \qquad \lambda_1 = \sigma^2 + n\sigma_\tau^2 \ge \lambda_2 = \sigma^2 > 0.
#    $$
#
#    Differentiating with respect to $\lambda_1$ and $\lambda_2$ locates the unrestricted peak:
#
#    $$
#    \frac{\partial \ell_{\text{REML}}}{\partial \lambda_1} = -\frac{a - 1}{2\lambda_1} + \frac{SS_A}{2\lambda_1^2} = 0  \Longrightarrow  \hat{\lambda}_1 = \frac{SS_A}{a - 1} = MS_A, \qquad \frac{\partial \ell_{\text{REML}}}{\partial \lambda_2} = 0  \Longrightarrow  \hat{\lambda}_2 = \frac{SS_E}{a(n - 1)} = MS_E.
#    $$
#
#    - **Case 1 (between-lot MS at least within-lot MS):** When $MS_A \ge MS_E$, the stationary point satisfies $\hat{\lambda} _1 \ge \hat{\lambda} _2$, giving $\hat{\sigma} _{\tau,\text{REML}}^2 = (\hat{\lambda} _1 - \hat{\lambda} _2)/n = (MS_A - MS_E)/n \ge 0$.
#    - **Case 2 (between-lot MS smaller than within-lot MS):** When $MS_A < MS_E$, for every physical $\sigma_\tau^2 \ge 0$ we have $\lambda_1 \ge \lambda_2$; along this feasible cone $\partial \ell_{\text{REML}} / \partial \sigma_\tau^2 = \frac{n}{2\lambda_1^2}(MS_A - \lambda_1) < 0$ whenever $\lambda_1 > MS_A$, pushing the constrained maximum strictly onto the boundary $\hat{\sigma}_{\tau,\text{REML}}^2 = 0$ (where $\lambda_1 = \lambda_2$ pools $\hat{\sigma} _{\text{REML}}^2 = (SS_A + SS_E)/(N - 1)$ ).
#
#    Combining both cases proves $\hat{\sigma} _{\tau,\text{REML}}^2 = \max[0, (MS_A - MS_E)/n]$ identically on every balanced sample.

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
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Across all $150$ simulated experiments, numerical REML maximization and closed-form truncated ANOVA method of moments agree to `Max |MoM - REML| < 1e-6`, including the boundary trials where random sampling produced $MS_A < MS_E$ and both estimators returned `0.0000`. Notice also that the 150-trial sample average sits slightly above or near the true $\sigma_\tau^2 = 1.50$: truncating negative fluctuations at zero prevents unphysical negative variances while introducing a mild positive boundary bias when $a$ is small. Iterative REML becomes distinct from ANOVA MoM only when missing measurements make lot sizes $n_i$ unbalanced, breaking the clean two-eigenvalue Helmert decoupling.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Restricted versus Unrestricted Mixed-Model Tests of Random Factor B
#
# ### Problem Goal and Engineering Strategy
#
# Different statistical software packages report two different $F$ ratios for the *random* main effect $B$ in a two-way mixed model ( $A$ fixed, $B$ random): `engdoe` (following Cornfield & Tukey's *restricted* model) tests $F_{\text{rest}} = MS_B / MS_E$, whereas SAS `PROC GLM` / `MIXED` (under the *unrestricted* model) tests $F_{\text{unrest}} = MS_B / MS_{AB}$. Here we derive why that discrepancy occurs and simulate $500$ datasets generated under unrestricted i.i.d. interactions with zero true lot main effect ( $\sigma_\beta = 0$ ) to watch `F_rest` reject falsely over $90\%$ of the time while `F_unrest` holds the nominal $5\%$ level.
#
# ### Step-by-Step Mathematical Derivation
#
# Under the **unrestricted** mixed model, cell interaction shocks $(\tau\beta) _{ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\tau\beta}^2)$ are drawn independently in all $ab$ cells *without* imposing $\sum_{i=1}^a (\tau\beta) _{ij} = 0$ inside each lot $j$. When we average across the $a$ fixed temperatures to form lot $j$'s sample mean,
#
# $$
# \bar{y}_{\cdot j \cdot} = \mu + \beta_j + \overline{(\tau\beta)}_{\cdot j} + \bar{\varepsilon}_{\cdot j \cdot}, \qquad \overline{(\tau\beta)}_{\cdot j} = \frac{1}{a}\sum_{i=1}^{a}(\tau\beta)_{ij} \sim \mathcal{N}\left(0, \frac{\sigma_{\tau\beta}^2}{a}\right).
# $$
#
# Because $\overline{(\tau\beta)}_{\cdot j}$ no longer vanishes, $\operatorname{Var}(\bar{y} _{\cdot j \cdot}) = \sigma_\beta^2 + \frac{\sigma_{\tau\beta}^2}{a} + \frac{\sigma^2}{an}$. Multiplying by $an$ gives the unrestricted Expected Mean Square of random factor $B$:
#
# $$
# \mathbb{E}_{\text{unrest}}[MS_B] = \sigma^2 + n\sigma_{\tau\beta}^2 + an\sigma_\beta^2, \qquad \mathbb{E}_{\text{unrest}}[MS_{AB}] = \sigma^2 + n\sigma_{\tau\beta}^2.
# $$
#
# When $\sigma_\beta^2 = 0$ and $\sigma_{\tau\beta} = 2.0, \sigma = 1.0, n = 3$, we have $\mathbb{E}[MS_B] = 1 + 3(4) = 13.0$ while $\mathbb{E}[MS_E] = 1.0$. Consequently, $F_{\text{rest}} = MS_B / MS_E$ hovers near $13$ against critical threshold $F_{0.95; 4, 30} = 2.69$, whereas $F_{\text{unrest}} = MS_B / MS_{AB}$ divides two independent estimators of $13.0$ and follows an exact central $F_{4, 8}$ distribution.

# %%
a_m, b_m, n_m = 3, 5, 3
A_m = np.repeat(np.arange(a_m), b_m * n_m)
B_m = np.tile(np.repeat(np.arange(b_m), n_m), a_m)

rej_rest = rej_unrest = 0
n_sim2 = 500
for k in range(n_sim2):
    gk = R(5000 + k)
    # sigma_beta = 0 (no abstract main effect of B), unrestricted i.i.d. interaction sd = 2.0, error sd = 1.0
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
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Look at the stark contrast in the simulation readout: **`F_rest` rejects `90.8%` of trials versus `F_unrest` rejecting `5.4%`** (right at the nominal $5.0\%$ level). Does this mean `F_rest` is "wrong"? No—the two statistics test *different physical definitions* of a lot main effect. Under the unrestricted generator above, even though we set the baseline lot parameter $\beta_j \equiv 0$, averaging three nonzero i.i.d. cell shocks $(\tau\beta) _{1j}, (\tau\beta) _{2j}, (\tau\beta) _{3j}$ gave each lot a genuinely nonzero three-temperature average performance $\overline{(\tau\beta)} _{\cdot j} \neq 0$. `F_rest` tests whether *a lot's average across these three plant temperatures* differs from lot to lot (which is true here, hence $90.8\%$ power), whereas `F_unrest` tests whether an *extra lot-wide baseline variance component* exists above and beyond cell-by-cell erratic interaction (which is zero here, hence $5.4\%$ ). Most importantly, for the *fixed process setpoint* $A$, both models yield the exact same denominator $MS_{AB}$.

# %% [markdown]
# ## Exercise 3 — [Extend] Three-Factor Gauge R&R and Positive Quasi-F Satterthwaite Synthesis
#
# ### Problem Goal and Engineering Strategy
#
# In a balanced $3 \times 3 \times 3$ three-factor random metrology (Gauge R&R) study ( $A =$ parts, $B =$ operators, $C =$ gauges, $n = 2$ repeat readings/cell, $N = 54$, response in $\mu\text{m}$ ), no single mean square serves as an exact error denominator for testing $H_0 : \sigma_A^2 = 0$. We compare the classical subtractive Satterthwaite denominator $M_{\text{sub}} = MS_{AB} + MS_{AC} - MS_{ABC}$ against the strictly positive Hudson-Krutchkoff quasi $F$ ratio $F^{\ast} = (MS_A + MS_{ABC}) / (MS_{AB} + MS_{AC})$ across $400$ null simulations where three-way interaction $\sigma_{ABC} = 1.2\text{ }\mu\text{m}$ is strong.
#
# ### Step-by-Step Mathematical Derivation
#
# Applying Chapter 12's three-step EMS recipe to an all-random $a \times b \times c$ factorial with $n$ replicates gives:
#
# $$
# \begin{aligned}
# \mathbb{E}[MS_A] &= \sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2 + bcn\sigma_A^2, \\
# \mathbb{E}[MS_{AB}] &= \sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2, \\
# \mathbb{E}[MS_{AC}] &= \sigma^2 + n\sigma_{ABC}^2 + bn\sigma_{AC}^2, \\
# \mathbb{E}[MS_{ABC}] &= \sigma^2 + n\sigma_{ABC}^2.
# \end{aligned}
# $$
#
# 1. **Why subtractive synthesis fails:** Adding $\mathbb{E}[MS_{AB}] + \mathbb{E}[MS_{AC}]$ double-counts $\sigma^2 + n\sigma_{ABC}^2$, so subtracting $\mathbb{E}[MS_{ABC}]$ yields $\mathbb{E}[M_{\text{sub}}] = \sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2$, matching $\mathbb{E}[MS_A]$ under $H_0 : \sigma_A^2 = 0$. However, when $\sigma_{ABC}^2$ is large, an upward chi-square fluctuation in $MS_{ABC}$ combined with downward fluctuations in $MS_{AB}$ and $MS_{AC}$ drives $M_{\text{sub}} \le 0$, where variance and degrees of freedom become undefined.
#
# 2. **Positive quasi-F algebraic rearrangement:** Instead of subtracting $MS_{ABC}$ on the denominator side, add $\mathbb{E}[MS_{ABC}]$ to $\mathbb{E}[MS_A]$ on the numerator side:
#
#    $$
#    \mathbb{E}[MS_A + MS_{ABC}] = \underbrace{2\sigma^2 + 2n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2}_{\mathbb{E}[MS_{AB} + MS_{AC}]} + bcn\sigma_A^2.
#    $$
#
#    Under $H_0 : \sigma_A^2 = 0$, numerator $M_{\text{num}} = MS_A + MS_{ABC}$ and denominator $M_{\text{den}} = MS_{AB} + MS_{AC}$ share identical expectations, and **both** use strictly positive weights $[+1, +1]$ on independent chi-square mean squares. Applying `anova.satterthwaite` separately to $M_{\text{num}}$ (yielding $\hat{\nu}_{\text{num}}$ ) and $M_{\text{den}}$ (yielding $\hat{\nu}_{\text{den}}$ ) guarantees $F^{\ast} = M_{\text{num}} / M_{\text{den}} > 0$ and bounded, high-stability degrees of freedom on $100\%$ of datasets.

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
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

# Panel (a): Exact identity of balanced REML vs ANOVA method of moments across 150 trials (Exercise 1)
axes[0].scatter(mom_arr, reml_arr, s=28, color=COLORS["cobalt"], alpha=0.75, edgecolor="none", label="150 simulated experiments")
lim_hi = float(max(mom_arr.max(), reml_arr.max()) * 1.06)
axes[0].plot([0.0, lim_hi], [0.0, lim_hi], ls="--", lw=1.2, color=COLORS["crimson"], label="Exact 1:1 identity line")
axes[0].set_xlabel(r"ANOVA method-of-moments $\hat{\sigma}_{\tau}^2$ (-)")
axes[0].set_ylabel(r"Exact balanced REML $\hat{\sigma}_{\tau}^2$ (-)")
axes[0].set_xlim(-0.15, lim_hi)
axes[0].set_ylim(-0.15, lim_hi)
axes[0].legend(loc="upper left", **leg_kw)
panel_label(axes[0], "(a)", "Balanced MoM vs REML agreement")

# Panel (b): Subtractive denominator distribution showing M_sub <= 0 breakdowns vs positive quasi-F stability
axes[1].hist(m_sub_list, bins=24, color=COLORS["cerulean"], edgecolor="white", lw=0.7, label=r"$M_{\mathrm{sub}} = MS_{AB} + MS_{AC} - MS_{ABC}$")
axes[1].axvline(0.0, color=COLORS["carmine"], ls="--", lw=1.5, label=rf"Invalid $M_{{\mathrm{{sub}}}} \leq 0$ ({sub_nonpos}/{n_trials3} trials)")
axes[1].set_xlabel(r"Synthesized denominator $M_{\mathrm{sub}}$ ($\mu$m$^2$)")
axes[1].set_ylabel("Simulation count (-)")
axes[1].set_ylim(0.0, 56.0)
axes[1].legend(loc="upper right", **leg_kw)
panel_label(axes[1], "(b)", "Subtractive Satterthwaite breakdown")

show_figure(fig, "sol12_reml_and_satterthwaite")

print(f"Subtractive Satterthwaite non-positive failures: {sub_nonpos}/{n_trials3} ({100.0 * sub_nonpos / n_trials3:.1f}%)")
print(f"Positive quasi-F Type I rejection rate under H0 : {rate_pos:.2f}% (nominal 5.00%)")

# %% [markdown]
# ### Walkthrough of Printed Results and Verification Figure Guide
#
# In our $400$ simulated Gauge R&R studies with strong part-by-operator-by-gauge interaction ( $\sigma_{ABC} = 1.2\text{ }\mu\text{m}$ ), the subtractive Satterthwaite denominator $M_{\text{sub}}$ drops below zero and fails outright in several percent of studies, whereas the positive quasi $F$ ratio $(MS_A + MS_{ABC})/(MS_{AB} + MS_{AC})$ executes cleanly on $400 / 400$ trials and holds the empirical Type I error right beside the nominal $5.00\%$ target.
#
# - **Panel (a)** plots numerical REML variance estimates $\hat{\sigma}_{\tau,\text{REML}}^2$ against closed-form truncated ANOVA method-of-moments estimates across all $150$ balanced one-way studies from Exercise 1. Every single circle falls directly on the dashed crimson $1:1$ identity line, including the boundary cluster pinned at $(0, 0)$ whenever $MS_A < MS_E$.
# - **Panel (b)** plots the histogram of $M_{\text{sub}} = MS_{AB} + MS_{AC} - MS_{ABC}$ ( $\mu\text{m}^2$ ) across the $400$ three-way Gauge R&R realizations. Histogram bars lying to the left of the carmine dashed line $M_{\text{sub}} = 0$ mark samples where `anova.satterthwaite(..., weights=[1, 1, -1])` rightfully raises a `ValueError` rather than silently fabricating meaningless negative variance ratios, illustrating why industrial Gauge R&R standards favor positive two-term quasi $F$ synthesis.
