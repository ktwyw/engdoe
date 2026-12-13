# %% [markdown]
# # 13 · Worked Solutions — Multiple Comparisons and Planned Contrasts
#
# Companion worked solutions for [Chapter 13](../notebooks/13_multiple_comparisons_and_contrasts.ipynb). Each solution pairs exact probability or linear-model derivations with self-verifying NumPy simulations and semiconductor process interpretation.

# %% [markdown]
# ## Exercise 1 — [Verify] Protected Fisher LSD Breakdown Under Partial Nulls
#
# ### Mathematical Derivation
#
# Under the **complete null** $H_0 : \mu_1 = \dots = \mu_k$, the omnibus ANOVA $F$ statistic exceeds $F_{1-\alpha; k-1, \nu}$ with probability exactly $\alpha = 0.05$. Because Fisher's Protected LSD executes unadjusted pairwise $t$ tests *only* when the omnibus $F$ rejects, its complete-null familywise error rate is bounded above by $\mathbb{P}(F > F_{1-\alpha}) = \alpha$.
# However, under a **partial null** where $\mu_1 = \dots = \mu_{k-1} = 0$ and $\mu_k = \Delta \gg \sigma / \sqrt{n}$, the noncentrality parameter $\lambda \propto n\Delta^2 / \sigma^2$ drives $\mathbb{P}(F > F_{1-\alpha}) \to 1$. Once the omnibus $F$ gate opens unconditionally, the $\binom{k-1}{2}$ pairwise $t$ tests among the $k - 1$ identical recipes operate with *zero* multiplicity protection, inflating their false-discovery probability to the unprotected $(k - 1)$ group LSD rate. By contrast, Tukey's HSD compares every pair against $q_{1-\alpha; k, \nu}\sqrt{MS_E / n}$, whose threshold exceeds $q_{1-\alpha; k-1, \nu}\sqrt{MS_E / n}$, guaranteeing strong FWER control ( $\le \alpha$ ) under *every* configuration of true means.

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
# **Physical Interpretation:** In real process-development screens, at least one extreme recipe almost always differs from the rest—precisely the partial-null regime where Fisher's Protected LSD fails (producing spurious differences among identical recipes in $> 30\%$ of campaigns). Strong FWER control via Tukey HSD or Holm is essential whenever individual recipe pairs are ranked after a significant $F$ test.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Step-Down Holm Power Advantage Over Single-Step Bonferroni
#
# ### Mathematical Derivation
#
# Across $m = \binom{5}{2} = 10$ pairwise comparisons, single-step Bonferroni multiplies every raw two-sided $p$ value by the full family size $m = 10$: $\tilde{p} _{\text{Bonf},(r)} = \min(1, 10 p_{(r)})$. Holm's step-down procedure orders $p_{(1)} \le \dots \le p_{(10)}$ and scales rank $r$ by the *remaining* candidate count $10 - r + 1$, enforcing monotonicity via $\tilde{p} _{\text{Holm},(r)} = \max_{j \le r} \min\left[1, (10 - j + 1)p_{(j)}\right]$. Because $10 - j + 1 \le 10$ for every $j \ge 1$ (and strictly $< 10$ for $j \ge 2$ ), $\tilde{p} _{\text{Holm}} \le \tilde{p} _{\text{Bonf}}$ holds universally, rescuing moderately separated pairs whose raw $p$ values fall between $\alpha / m = 0.005$ and $\alpha / (m - r + 1)$.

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
# **Physical Interpretation:** Once the strongly separated high-power recipes (`R5` vs. `R1`, `R2`, `R3` and `R4` vs. `R1`, `R2`) are rejected at the top of the step-down sequence, fewer null candidates remain, lowering the multiplicity multiplier and enabling Holm (and Tukey) to detect intermediate recipe steps that single-step Bonferroni misses.

# %% [markdown]
# ## Exercise 3 — [Extend] Optimal Square-Root Control Wafer Allocation in Dunnett's Test
#
# ### Mathematical Derivation
#
# Given $p_t = k - 1$ treatments with $n_t$ wafers each and one shared control with $n_0$ wafers under fixed total budget $N = n_0 + p_t n_t$, each treatment-minus-control estimator has variance $\sigma^2 (n_0^{-1} + n_t^{-1})$. Minimizing $n_0^{-1} + n_t^{-1}$ subject to $n_0 + p_t n_t = N$ via Lagrange multipliers gives
#
# $$
# -\frac{1}{n_0^2} + \lambda = 0, \qquad -\frac{1}{n_t^2} + p_t \lambda = 0 \quad \Longrightarrow \quad \frac{n_0}{n_t} = \sqrt{p_t} = \sqrt{k - 1}.
# $$
#
# For $k = 5$ ( $p_t = 4$ treatments) and $N = 30$ wafers, $\sqrt{k - 1} = 2$, yielding optimal allocation $n_0 = 10$ control wafers and $n_t = 5$ wafers per treatment. Simultaneously, increasing $n_0 / n_t$ reduces the pairwise correlation in Equation (13.4) from $\rho = 1/2$ (at $n_0 = n_t = 6$ ) down to $\rho = n_t / (n_0 + n_t) = 5 / 15 = 1/3$; although lower correlation nudges $d_{0.95}$ upward by $\approx 1.5\%$, the $5.13\%$ drop in $\sqrt{n_0^{-1} + n_t^{-1}}$ dominates, minimizing the physical half-width.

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
    dummy_groups = [np.zeros(n0)] + [np.zeros(nt) for _ in range(p_trt)]
    # Give unit variance inside dummy groups so anova.dunnett runs cleanly
    for idx_g, g_arr in enumerate(dummy_groups):
        dummy_groups[idx_g] = np.linspace(-1.0, 1.0, len(g_arr))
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
axes[0].set_xlabel("True shift Delta/sigma of outlier Recipe 6 (-)")
axes[0].set_ylabel("Null-subset false-discovery rate (%)")
axes[0].set_ylim(0.0, 42.0)
axes[0].legend(loc="upper left")
panel_label(axes[0], "(a)", "Partial-null FWER breakdown")

# Panel (b): Dunnett 95% half-width vs control sample size n_0 at fixed total budget N = 30
axes[1].plot(n0_candidates, half_widths, "o-", color=COLORS["indigo"], lw=1.9, label="Dunnett 95% half-width")
axes[1].axvline(10, color=COLORS["crimson"], ls="--", lw=1.3, label="Finney optimum n0 = 10 (n0/nt = 2)")
axes[1].axvline(6, color=COLORS["muted"], ls=":", lw=1.1, label="Equal allocation n0 = nt = 6")
axes[1].set_xlabel("Control wafers n0 (out of fixed N = 30)")
axes[1].set_ylabel("Dunnett 95% half-width (A/min)")
axes[1].set_xticks(n0_candidates)
axes[1].set_ylim(25.8, 39.2)
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "Optimal Dunnett control allocation")

show_figure(fig, "sol13_partial_null_and_dunnett_allocation")

# %% [markdown]
# ### How to Read the Verification Figure
#
# - **Panel (a)** traces the partial-null familywise error rate ( $\%$ ) among five truly identical etching recipes ( $\mu_1 = \dots = \mu_5 = 0$ ) as the sixth recipe's shift $\Delta / \sigma$ grows from $0$ (complete null) to $5$. Protected Fisher LSD (crimson squares) starts near the dashed $5\%$ nominal level at $\Delta = 0$, but climbs steeply past $30\%$ once $\Delta / \sigma \ge 2$ forces the omnibus ANOVA $F$ gate open on every run. Tukey's HSD (cobalt circles) remains below $5\%$ across the entire shift range.
# - **Panel (b)** plots the simultaneous $95\%$ Dunnett confidence half-width ( $\text{\AA min}^{-1}$ ) for comparing four candidate recipes against one baseline control under a fixed $N = 30$ wafer budget. The U-shaped indigo curve attains its global minimum at the dashed crimson vertical line $n_0 = 10$ ( $n_t = 5$, satisfying Finney's law $n_0 / n_t = \sqrt{4} = 2$ ), outperforming naive equal allocation ( $n_0 = n_t = 6$, dotted line).

# %% [markdown]
# **Physical Interpretation:** Panel (a) exposes the exact transition of Protected Fisher LSD: at $\Delta = 0$ (complete null), the omnibus $F$ gate holds false discoveries near $5\%$, but once a single recipe shifts by $\ge 2\sigma$, the gate stays open permanently and false alarms among the five identical recipes climb above $32\%$. Panel (b) demonstrates Finney's $\sqrt{k-1}$ control-allocation law: under a fixed 30-wafer chamber budget across four experimental recipes and one baseline, assigning $10$ wafers to the baseline and $5$ to each candidate narrows every simultaneous control interval by $3.7\%$ at zero extra wafer cost.
