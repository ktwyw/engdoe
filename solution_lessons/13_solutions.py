# %% [markdown]
# # 13 · Worked Solutions — Multiple Comparisons and Planned Contrasts
#
# Companion self-study worked solutions for [Chapter 13](../notebooks/13_multiple_comparisons_and_contrasts.ipynb). Each exercise builds from the engineering problem statement and step-by-step mathematical derivation to annotated NumPy simulations, printed-table walkthroughs, and visual verification.

# %% [markdown]
# ## Exercise 1 — [Verify] Protected Fisher LSD Breakdown Under Partial Nulls
#
# ### Problem Goal and Engineering Strategy
#
# Many legacy process-engineering manuals recommend *Fisher's Protected Least Significant Difference (Protected LSD)*: run the omnibus one-way ANOVA $F$ test first at $\alpha = 0.05$, and if $F$ rejects, perform ordinary unadjusted two-sample $t$ tests across all $\binom{k}{2}$ recipe pairs. While that preliminary $F$ gate controls false positives when *all* $k$ recipes are truly identical, industrial screening campaigns rarely satisfy the complete null—typically one extreme recipe shifts the response while several baseline candidates remain indistinguishable. Our goal is to distinguish **weak FWER control** (under the complete null only) from **strong FWER control** (under *every* partial-null configuration) across $k = 6$ recipes ( $n = 5$ wafers/recipe).
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Weak FWER control under the complete null:** When $\boldsymbol{\mu} = (0, 0, 0, 0, 0, 0)$, let $E_{\text{any}}$ denote the event that Protected LSD declares at least one false pairwise difference among the $6$ identical recipes. Because Protected LSD never executes pairwise tests unless the omnibus $F$ statistic exceeds $F_{0.95; 5, 24}$, event inclusion $\{F > F_{0.95}\} \cap \{\max_{i < j} \lvert\bar{y} _i - \bar{y} _j\rvert > t_{0.975, 24}\operatorname{SE} _{\text{pair}}\} \subseteq \{F > F_{0.95}\}$ implies
#
#    $$
#    \mathrm{FWER}_{\text{complete}}(\text{Protected LSD}) \le \mathbb{P}_{H_0}\left(F_{5, 24} > F_{0.95; 5, 24}\right) = 0.05.
#    $$
#
# 2. **Breakdown under a partial null:** Now suppose $\boldsymbol{\mu} = (0, 0, 0, 0, 0, \Delta)$, where Recipes $1 \dots 5$ share identical true etch rates ( $\mu_1 = \dots = \mu_5 = 0$ ) while Recipe $6$ shifts upward by $\Delta = 4.5\sigma$. The omnibus ANOVA $F$ statistic follows a noncentral $F_{5, 24}(\lambda)$ distribution with noncentrality parameter
#
#    $$
#    \lambda = \frac{n \sum_{i=1}^{6}(\mu_i - \bar{\mu})^2}{\sigma^2} = \frac{5 \times \frac{5}{6}\Delta^2}{\sigma^2} = \frac{25}{6}(4.5)^2 = 84.375,
#    $$
#
#    driving $\mathbb{P}(F > F_{0.95; 5, 24}) \approx 1.000$. Once Recipe $6$ forces the omnibus $F$ gate open on virtually $100\%$ of experiments, Protected LSD tests all $\binom{5}{2} = 10$ pairs among the five identical Recipes $1 \dots 5$ using the unadjusted two-sample threshold $t_{0.975, 24}\sqrt{2 MS_E / 5}$. Equivalently, a false discovery among Recipes $1 \dots 5$ occurs whenever their 5-group studentized range $Q_5 = (\max_{1 \le i \le 5}\bar{y} _i - \min_{1 \le i \le 5}\bar{y} _i)/\sqrt{MS_E / 5}$ exceeds $\sqrt{2} t_{0.975, 24} = \sqrt{2}(2.0639) = 2.9188$, which happens with probability $\approx 28\%$.
#
# 3. **Strong FWER control of Tukey's HSD:** Tukey's HSD compares every pair against the 6-group studentized-range quantile $q_{0.95; 6, 24} = 4.3727$. Because $Q_5$ over the 5-recipe null subset is stochastically smaller than $Q_6$ over $6$ null groups ( $q_{0.95; 5, 24} = 4.166 < 4.373$ ), Tukey's partial-null false-discovery rate satisfies $\mathbb{P}(Q_5 > q_{0.95; 6, 24}) < 0.05$ for *every* $\Delta \in [0, \infty)$.

# %%
from engdoe import anova as an, special as sf

k_ex1, n_ex1 = 6, 5
nu_ex1 = k_ex1 * (n_ex1 - 1)
n_sim1 = 600

f_crit = float(sf.f_ppf(0.95, k_ex1 - 1, nu_ex1))
t_lsd_crit = float(sf.t_ppf(0.975, nu_ex1))
q_tuk_crit = float(sf.studentized_range_ppf(0.95, k_ex1, nu_ex1))

results_ex1 = {}
for label, mu_vec in [
    ("Complete null (0,0,0,0,0,0)", np.zeros(k_ex1)),
    ("Partial null (0,0,0,0,0,4.5)", np.array([0.0, 0.0, 0.0, 0.0, 0.0, 4.5])),
]:
    Y_sim = R(1300 if "Complete" in label else 2600).standard_normal((n_sim1, k_ex1, n_ex1)) + mu_vec[None, :, None]
    means = Y_sim.mean(axis=2)
    gm = means.mean(axis=1, keepdims=True)
    ms_trt = n_ex1 * np.sum((means - gm) ** 2, axis=1) / (k_ex1 - 1)
    ms_err = Y_sim.var(axis=2, ddof=1).mean(axis=1)
    f_vals = ms_trt / ms_err

    # Max difference among the truly identical null subset (all 6 groups under complete null; first 5 under partial null)
    null_cols = 6 if "Complete" in label else 5
    max_null_span = np.ptp(means[:, :null_cols], axis=1)
    se_mean = np.sqrt(ms_err / n_ex1)
    se_diff = np.sqrt(2.0 * ms_err / n_ex1)

    fwer_prot_lsd = 100.0 * float(np.mean((f_vals > f_crit) & (max_null_span > t_lsd_crit * se_diff)))
    fwer_tukey = 100.0 * float(np.mean(max_null_span > q_tuk_crit * se_mean))
    results_ex1[label] = (100.0 * float(np.mean(f_vals > f_crit)), fwer_prot_lsd, fwer_tukey)

assert results_ex1["Complete null (0,0,0,0,0,0)"][1] <= 7.5
assert results_ex1["Partial null (0,0,0,0,0,4.5)"][1] > 25.0
assert results_ex1["Partial null (0,0,0,0,0,4.5)"][2] <= 6.5

table(
    [(lbl, *vals) for lbl, vals in results_ex1.items()],
    ["Scenario (k = 6, n = 5)", "Omnibus F reject (%)", "Protected LSD FWER (%)", "Tukey HSD FWER (%)"],
    fmt="%.2f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Read the two rows of the verification table together:
# - Under the **Complete null**, omnibus $F$ rejects in roughly $4\%$ to $5\%$ of campaigns, capping Protected LSD's false-discovery rate right beside Tukey HSD near the nominal $5\%$ target.
# - Under the **Partial null** ( $\Delta = 4.5\sigma$ on Recipe 6), omnibus $F$ rejects on $100.00\%$ of trials, causing Protected LSD to declare spurious differences among the five identical recipes in `27.83%` *of campaigns* —more than five times the nominal $5\%$ error budget—whereas Tukey HSD holds false discoveries right at the nominal `5.00%` level. Whenever a multi-recipe test includes at least one clearly distinct operating regime, never rely on Protected LSD to compare the remaining candidates.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Step-Down Holm Power Advantage Over Single-Step Bonferroni
#
# ### Problem Goal and Engineering Strategy
#
# Across $k = 5$ plasma etching recipes ( $m = \binom{5}{2} = 10$ pairwise comparisons, $n = 5$ wafers/recipe, $\nu = 20$ error df) with true means $\boldsymbol{\mu} = (500, 500, 518, 535, 560)\text{ \AA min}^{-1}$ and $\sigma = 11\text{ \AA min}^{-1}$, single-step Bonferroni penalizes every comparison as if all $10$ null hypotheses could simultaneously be true. We apply `anova.bonferroni`, `anova.holm`, and `anova.tukey_hsd` to see step by step how Holm's sequential multiplier $(m - r + 1)$ rescues intermediate recipe differences without sacrificing strong FWER control.
#
# ### Step-by-Step Mathematical Derivation
#
# Sort the $m = 10$ raw two-sided pairwise $p$ values in ascending order $p_{(1)} \le p_{(2)} \le \dots \le p_{(10)}$:
# - **Single-step Bonferroni:** Multiplies *every* rank $r$ by the full family size $m = 10$:
#
#   $$
#   \tilde{p}_{\text{Bonf},(r)} = \min\left(1,  10 p_{(r)}\right).
#   $$
#
# - **Holm's step-down procedure (Holm 1979):** Tests the smallest $p$ value $p_{(1)}$ against $\alpha / 10$ (multiplier $10$ ). If $H_{(1)}$ is rejected, at most $9$ true null hypotheses can possibly remain among the other $9$ pairs, so $p_{(2)}$ need only be multiplied by $9$, $p_{(3)}$ by $8$, and rank $r$ by $10 - r + 1$. Enforcing non-decreasing adjusted $p$ values via a cumulative maximum gives
#
#   $$
#   \tilde{p}_{\text{Holm},(r)} = \max_{1 \le j \le r} \min\left(1,  (10 - j + 1) p_{(j)}\right).
#   $$
#
#   Because $10 - j + 1 \le 10$ for all $j \ge 1$ and $10 - j + 1 < 10$ for all $j \ge 2$, $\tilde{p} _{\text{Holm},(r)} \le \tilde{p} _{\text{Bonf},(r)}$ holds identically on every dataset, with strict inequality whenever rank $r \ge 2$ does not saturate at $1.0$ or tie an earlier running maximum.

# %%
mu_5 = np.array([500.0, 500.0, 518.0, 535.0, 560.0])
g_ex2 = R(1)
groups_5 = [g_ex2.normal(loc=m_val, scale=11.0, size=5) for m_val in mu_5]

hm_5 = an.holm(groups_5, level=0.95)
bf_5 = an.bonferroni(groups_5, level=0.95)
th_5 = an.tukey_hsd(groups_5, level=0.95)

rows_ex2 = []
strict_less_count = 0
rescued_pairs = []
for (i, j, diff_ij, p_raw, p_holm, sig_holm), (_, _, _, _, _, sig_bonf), (_, _, _, _, _, sig_tuk) in zip(
    hm_5["comparisons"], bf_5["comparisons"], th_5["comparisons"]
):
    p_bonf = min(1.0, 10.0 * p_raw)
    if p_holm < p_bonf - 1e-12:
        strict_less_count += 1
    if sig_holm and not sig_bonf:
        rescued_pairs.append(f"R{i + 1}-R{j + 1}")
    rows_ex2.append((f"R{i + 1} vs R{j + 1}", diff_ij, p_raw, p_bonf, p_holm, int(sig_bonf), int(sig_holm), int(sig_tuk)))

assert all(r[4] <= r[3] + 1e-12 for r in rows_ex2)
assert strict_less_count >= 8
assert len(rescued_pairs) >= 1

table(rows_ex2, ["Pair", "Diff (A/min)", "p_raw", "p_Bonf", "p_Holm", "Bonf sig", "Holm sig", "Tukey sig"], fmt="%.4f")
print(f"Pairs with strict p_Holm < p_Bonf: {strict_less_count}/10 | Rescued by Holm over Bonferroni: {rescued_pairs}")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Trace the **`R3 vs R4`** row in the printed table above to see Holm's step-down algebra in action:
# 1. Six larger pairwise separations (`R1 vs R4`, `R1 vs R5`, `R2 vs R4`, `R2 vs R5`, `R3 vs R5`, and `R4 vs R5`) have tiny raw $p$ values ( $p_{\text{raw}} \le 0.0020$ ) and are cleanly rejected at sorted ranks $r = 1, \dots, 6$ by all three methods.
# 2. Next in sorted order at rank $r = 7$ sits **`R3 vs R4`** (true shift $535 - 518 = 17\text{ \AA min}^{-1}$ ), with observed sample difference `-17.25 A/min` and raw two-sided `p_raw = 0.0117`.
# 3. **Bonferroni** multiplies `0.0117` by all $10$ pairs: `p_Bonf = 10 * 0.0117 = 0.1172 > 0.05` (`Bonf sig = 0`, *missed*).
# 4. **Holm** recognizes that $6$ hypotheses have already been rejected, leaving only $10 - 7 + 1 = 4$ remaining pairs: `p_Holm = 4 * 0.0117 = 0.0469 < 0.05` (`Holm sig = 1`, *rescued*, detecting the real `17 A/min` step that *both* single-step Bonferroni and single-step Tukey HSD miss at `95%` familywise confidence), while correctly halting before `R1 vs R3`, `R2 vs R3`, and the null pair `R1 vs R2`.

# %% [markdown]
# ## Exercise 3 — [Extend] Optimal Square-Root Control Wafer Allocation in Dunnett's Test
#
# ### Problem Goal and Engineering Strategy
#
# Suppose a semiconductor fab allocates a fixed budget of $N = 30$ test wafers to compare $p_t = k - 1 = 4$ new candidate plasma recipes ( $n_t$ wafers each) against $1$ qualified baseline control recipe ( $n_0$ wafers), so $n_0 + 4 n_t = 30$. Most engineers default to equal group sizes ( $n_0 = n_t = 6$ wafers). Because the *same* control mean $\bar{y}_0$ appears inside every single contrast $\bar{y} _i - \bar{y} _0$, noise in $\bar{y}_0$ hurts all four comparisons simultaneously. Here we derive **Finney's square-root control-allocation law** $n_0 / n_t = \sqrt{k - 1}$ and verify via exact unequal-size Dunnett multivariate $t$ simulation that oversampling the baseline at $n_0 = 10, n_t = 5$ narrows every simultaneous $95\%$ interval by nearly $4\%$ at zero extra wafer cost.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Lagrange-multiplier minimization of pairwise standard error:** Each treatment-versus-control difference $D_i = \bar{y} _i - \bar{y} _0$ ( $i = 1, \dots, p_t$ ) has variance $\sigma^2(n_0^{-1} + n_t^{-1})$, and total error degrees of freedom $\nu = N - (p_t + 1) = 30 - 5 = 25$ depend only on total budget $N = 30$, not on how wafers split between $n_0$ and $n_t$. Forming the Lagrangian $\mathcal{L}(n_0, n_t, \lambda) = n_0^{-1} + n_t^{-1} + \lambda(n_0 + p_t n_t - N)$ and setting partial derivatives to zero gives
#
#    $$
#    \frac{\partial \mathcal{L}}{\partial n_0} = -\frac{1}{n_0^2} + \lambda = 0, \qquad \frac{\partial \mathcal{L}}{\partial n_t} = -\frac{1}{n_t^2} + p_t \lambda = 0 \quad \Longrightarrow \quad \frac{1}{n_t^2} = \frac{p_t}{n_0^2} \quad \Longrightarrow \quad \frac{n_0}{n_t} = \sqrt{p_t} = \sqrt{k - 1}.
#    $$
#
#    For $p_t = 4$ treatments and $N = 30$ wafers, $n_0 = 2 n_t$ combined with $n_0 + 4 n_t = 6 n_t = 30$ yields the exact integer solution $n_0 = 10, n_t = 5$.
#
# 2. **Competing correlation effect on Dunnett's critical constant:** For $d_{0.95}$ in Equation (13.4), when $n_1 = \dots = n_{p_t} = n_t$ share a control of size $n_0$, the equicorrelation among any two standardized differences $D_i$ and $D_j$ is
#
#    $$
#    \rho = \frac{\operatorname{Var}(\bar{y}_0)}{\operatorname{Var}(\bar{y}_0) + \operatorname{Var}(\bar{y}_i)} = \frac{1 / n_0}{1 / n_0 + 1 / n_t} = \frac{n_t}{n_0 + n_t}.
#    $$
#
#    Moving from equal allocation ( $n_0 = n_t = 6 \implies \rho = 1/2$ ) to Finney allocation ( $n_0 = 10, n_t = 5 \implies \rho = 5/15 = 1/3$ ) makes the $4$ comparisons slightly *less* positively correlated, nudging Dunnett's critical multiplier $d_{0.95; 4, 25}$ upward by $\approx 1.2\%$ (from $\approx 2.60$ to $\approx 2.63$ ). However, the standard-error factor $\sqrt{1/n_0 + 1/n_t}$ drops by $5.13\%$ (from $\sqrt{2/6} = 0.5774$ down to $\sqrt{1/10 + 1/5} = \sqrt{0.30} = 0.5477$ ), producing a net $\approx 4.0\%$ reduction in the simultaneous half-width $d_{0.95}\sqrt{MS_E(n_0^{-1} + n_t^{-1})}$.

# %%
N_tot = 30
p_trt = 4
ms_e_ref = 333.70
nu_30 = N_tot - (p_trt + 1)  # 25 error df regardless of allocation
n0_candidates = [2, 6, 10, 14, 18]

alloc_rows = []
half_widths = []
se_factors = []
d_crits = []

for n0 in n0_candidates:
    nt = (N_tot - n0) // p_trt
    # Construct dummy groups of exact sizes [n0, nt, nt, nt, nt] so anova.dunnett computes exact Cholesky correlation
    dummy_groups = [np.linspace(-1.0, 1.0, n0)] + [np.linspace(-1.0, 1.0, nt) for _ in range(p_trt)]
    dn_res = an.dunnett(dummy_groups, control=0, level=0.95, n_mc=300_000, rng=R(300 + n0))
    d_val = dn_res["critical"]
    rho_val = nt / (n0 + nt)
    se_val = np.sqrt(ms_e_ref * (1.0 / n0 + 1.0 / nt))
    hw_val = d_val * se_val
    alloc_rows.append((n0, nt, n0 / nt, rho_val, d_val, se_val, hw_val))
    half_widths.append(hw_val)
    se_factors.append(se_val)
    d_crits.append(d_val)

best_idx = int(np.argmin(half_widths))
assert n0_candidates[best_idx] == 10
hw_gain_vs_equal = 1.0 - half_widths[best_idx] / half_widths[n0_candidates.index(6)]
assert hw_gain_vs_equal > 0.03

table(alloc_rows, ["n_0 (ctrl)", "n_t (trt)", "n_0 / n_t", "Corr rho", "Dunnett d_0.95", "SE (A/min)", "Half-width (A/min)"], fmt="%.4f")
print(f"Optimal control allocation: n_0 = {n0_candidates[best_idx]}, n_t = 5 (half-width reduction vs equal n=6: {100.0 * hw_gain_vs_equal:.2f}%)")

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

# Panel (a): Partial-null FWER breakdown of Protected LSD vs Shift Delta of Recipe 6 (extending Exercise 1)
deltas = np.linspace(0.0, 5.0, 11)
fwer_prot_curve, fwer_tuk_curve = [], []
for d_idx, d_shift in enumerate(deltas):
    mu_v = np.array([0.0, 0.0, 0.0, 0.0, 0.0, d_shift])
    Ys = R(4000 + d_idx).standard_normal((500, k_ex1, n_ex1)) + mu_v[None, :, None]
    mns = Ys.mean(axis=2)
    ms_t = n_ex1 * np.sum((mns - mns.mean(axis=1, keepdims=True)) ** 2, axis=1) / (k_ex1 - 1)
    ms_r = Ys.var(axis=2, ddof=1).mean(axis=1)
    span_null5 = np.ptp(mns[:, :5], axis=1)
    fwer_prot_curve.append(100.0 * float(np.mean(((ms_t / ms_r) > f_crit) & (span_null5 > t_lsd_crit * np.sqrt(2.0 * ms_r / n_ex1)))))
    fwer_tuk_curve.append(100.0 * float(np.mean(span_null5 > q_tuk_crit * np.sqrt(ms_r / n_ex1))))

axes[0].plot(deltas, fwer_prot_curve, "s-", color=COLORS["crimson"], lw=1.8, label="Protected Fisher LSD")
axes[0].plot(deltas, fwer_tuk_curve, "o-", color=COLORS["cobalt"], lw=1.8, label="Tukey HSD")
axes[0].axhline(5.0, color=COLORS["muted"], ls="--", lw=1.0, label="Nominal 5.0% FWER")
axes[0].set_xlabel(r"True shift $\Delta / \sigma$ of outlier Recipe 6 (-)")
axes[0].set_ylabel("Null-subset false-discovery rate (%)")
axes[0].set_ylim(0.0, 44.0)
axes[0].legend(loc="upper left", **leg_kw)
panel_label(axes[0], "(a)", "Partial-null FWER breakdown")

# Panel (b): Dunnett 95% half-width vs control sample size n_0 at fixed total budget N = 30
axes[1].plot(n0_candidates, half_widths, "o-", color=COLORS["indigo"], lw=1.9, label="Dunnett 95% half-width")
axes[1].axvline(10, color=COLORS["crimson"], ls="--", lw=1.3, label=r"Finney optimum $n_0 = 10$ ($n_0 / n_t = 2$)")
axes[1].axvline(6, color=COLORS["muted"], ls=":", lw=1.1, label=r"Equal allocation $n_0 = n_t = 6$")
axes[1].set_xlabel(r"Control wafers $n_0$ (out of fixed $N = 30$)")
axes[1].set_ylabel(r"Dunnett 95% half-width ($\mathrm{\AA}$ min$^{-1}$)")
axes[1].set_xticks(n0_candidates)
axes[1].set_ylim(25.5, 40.5)
axes[1].legend(loc="upper right", **leg_kw)
panel_label(axes[1], "(b)", "Optimal Dunnett control allocation")

show_figure(fig, "sol13_partial_null_and_dunnett_allocation")

# %% [markdown]
# ### Walkthrough of Printed Results and Verification Figure Guide
#
# Inspect the allocation table row by row: under-allocating the shared baseline ( $n_0 = 2, n_t = 7$ ) bloats $\operatorname{SE}$ to $14.65\text{ \AA min}^{-1}$ and widens Dunnett's interval to $\pm 36.33\text{ \AA min}^{-1}$. Moving from equal allocation ( $n_0 = n_t = 6$, half-width $\pm 27.55\text{ \AA min}^{-1}$ ) to Finney's square-root optimum ( $n_0 = 10, n_t = 5$, half-width $\pm 26.46\text{ \AA min}^{-1}$ ) narrows every simultaneous control comparison by `3.97%` ( `4.0%` ) using the exact same $30$ silicon wafers.
#
# - **Panel (a)** traces the partial-null false-discovery rate among the five identical recipes ( $\mu_1 = \dots = \mu_5 = 0$ ) across $500$ trials per point as Recipe 6's shift $\Delta / \sigma$ sweeps from $0$ to $5$. Protected Fisher LSD (crimson squares) starts near $4.2\%$ at $\Delta = 0$, rises rapidly once $\Delta / \sigma \ge 1$, peaks at `31.0%` *near* $\Delta = 2.0\sigma$, and plateaus in the $25\%$ to $29\%$ band (matching `27.83%` at $\Delta = 4.5\sigma$ in Exercise 1) once the omnibus $F$ gate stays open permanently. Tukey's HSD (cobalt circles) stays safely below $5\%$ across the entire curve.
# - **Panel (b)** plots the U-shaped Dunnett $95\%$ half-width curve across $n_0 \in \{2, 6, 10, 14, 18\}$. The minimum sits cleanly on the dashed crimson vertical marker $n_0 = 10$ ( $n_0 / n_t = \sqrt{4} = 2$ ), visually confirming Finney's law for baseline qualification experiments.
