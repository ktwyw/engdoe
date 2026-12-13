# %% [markdown]
# # 17 · Worked Solutions — Power, replicates, and sample size
#
# Companion worked solutions to the exercises in [Chapter 17](../notebooks/17_power_and_sample_size.ipynb). Each exercise verifies a distinct quantitative principle of prospective experimental sizing: the inverse-square run-count scaling law $\propto (\sigma / \Delta)^2$, reconciliation of Pearson–Hartley $\Phi$ with software noncentrality $\lambda = a \Phi^2$ via Monte Carlo ANOVA, and budget allocation between corner contrast precision and centre-point pure-error degrees of freedom.

# %% [markdown]
# ## Exercise 1 — [Verify] Sample-size scaling across $0.5\sigma$, $1.0\sigma$, and $2.0\sigma$ factorial effects
#
# ### Mathematical Derivation
#
# When error degrees of freedom are fixed at $\nu = 10$ ( $\alpha = 0.05$, $t_{0.975, 10} = 2.228$ ), achieving a fixed target power $1 - \beta = 0.80$ requires reaching a fixed noncentrality threshold $\delta_{\text{target}} \approx 3.16$ in $t_{10}(\delta_{\text{ncp}})$ (since $t_{0.975, 10} + t_{0.80, 10} \approx 2.228 + 0.879 = 3.107$ ). Inverting $\delta_{\text{ncp}} = \frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma} \ge \delta_{\text{target}}$ gives the continuous run-count law
#
# $$
# N_{\text{cont}}(\Delta) = 4 \delta_{\text{target}}^2 \left( \frac{\sigma}{\Delta} \right)^2.
# $$
#
# Halving $\lvert\Delta\rvert / \sigma$ from $2.0$ to $1.0$ to $0.5$ therefore multiplies the required run count by exact factors of $4$ and $16$ (up to integer rounding to multiples of $4$ or powers of $2$ ).

# %%
from engdoe import anova as an, power, special as sf

nu_fix = 10
rows_ex1 = []
mult4_N = {}
for d_std in (0.5, 1.0, 2.0):
    n_m4 = next(n for n in range(4, 1000, 4) if power.effect_power(d_std, 1.0, n, 1, df=nu_fix) >= 0.80)
    n_p2 = next(2**k for k in range(2, 12) if power.effect_power(d_std, 1.0, 2**k, 1, df=nu_fix) >= 0.80)
    mult4_N[d_std] = n_m4
    rows_ex1.append((d_std, n_m4, power.effect_power(d_std, 1.0, n_m4, 1, df=nu_fix), n_p2, power.effect_power(d_std, 1.0, n_p2, 1, df=nu_fix)))

# Continuous exact N solving power == 0.80 at nu = 10
lo_d, hi_d = 2.5, 4.0
tc10 = float(sf.t_ppf(0.975, nu_fix))
for _ in range(70):
    mid = 0.5 * (lo_d + hi_d)
    if 1.0 - float(sf.nct_cdf(tc10, nu_fix, mid)) + float(sf.nct_cdf(-tc10, nu_fix, mid)) < 0.80:
        lo_d = mid
    else:
        hi_d = mid
delta_req = 0.5 * (lo_d + hi_d)

cont_N = {d_std: 4.0 * (delta_req**2) / (d_std**2) for d_std in (0.5, 1.0, 2.0)}
assert np.isclose(cont_N[0.5] / cont_N[2.0], 16.0, atol=1e-12) and np.isclose(cont_N[1.0] / cont_N[2.0], 4.0, atol=1e-12)
assert abs(mult4_N[0.5] / mult4_N[1.0] - 4.0) <= 0.15, "Multiple-of-4 run count from 1.0 sigma (40) to 0.5 sigma (156) follows 4:1 scaling"

table(
    rows_ex1,
    ["|Delta| / sigma", "min mult-of-4 N", "power at mult-of-4", "min 2^q N", "power at 2^q"],
    "%.3f",
)
print(f"Exact required noncentrality at nu = 10 for 80% power: delta_ncp = {delta_req:.4f} -> continuous N = {4 * delta_req**2:.2f} (sigma/Delta)^2")

# %% [markdown]
# ### Physical Interpretation
#
# At $\nu = 10$, detecting a $2.0\sigma$ effect with $80\%$ power needs just $N = 12$ runs ( $N = 16$ as a regular $2^4$ ), a $1.0\sigma$ effect needs $N = 40$ runs ( $N = 64$ as a $2^6$ ), and a $0.5\sigma$ effect demands $N = 156$ runs ( $N = 256$ as a power of two). Chasing sub $\sigma$ shifts by brute-force replication rapidly exhausts pilot-plant budgets; reducing measurement noise $\sigma$ by blocking or improved analytical sensors shrinks $N$ quadratically.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Catching the $\lambda$ vs. $\Phi$ noncentrality bug via Monte Carlo ANOVA
#
# ### Mathematical Derivation
#
# For $a = 5$ nozzles, $n = 4$ replicates per nozzle ( $\nu_1 = 4, \nu_2 = 15$ ), and $\sigma = 12.0$, Pearson–Hartley $\Phi = 1.8$ implies software noncentrality
#
# $$
# \lambda = a \Phi^2 = 5 \times (1.8)^2 = 16.20, \qquad \sum_{i=1}^5 \tau_i^2 = \frac{\lambda \sigma^2}{n} = \frac{16.20 \times 144.0}{4} = 583.20.
# $$
#
# Choosing the symmetric two-extreme configuration $\boldsymbol{\tau} = (-c, 0, 0, 0, +c)$ with $2 c^2 = 583.20 \implies c = \sqrt{291.60} \approx 17.0763$ satisfies $\sum_{i=1}^5 \tau_i = 0$ and $\Phi = 1.8$ identically. Passing `lam=1.8` directly into `ncf_cdf` understates $\lambda$ ninefold ( $1.8$ vs. $16.2$ ).

# %%
a_noz, n_noz, sig_noz, phi_target = 5, 4, 12.0, 1.8
nu1, nu2 = a_noz - 1, a_noz * (n_noz - 1)
f_crit = float(sf.f_ppf(0.95, nu1, nu2))

lam_true = a_noz * (phi_target**2)
pwr_buggy = 1.0 - float(sf.ncf_cdf(f_crit, nu1, nu2, lam=phi_target))
pwr_exact = 1.0 - float(power.oc_curve(a_noz, n_noz, [phi_target])[0])

c_ext = np.sqrt(0.5 * lam_true * (sig_noz**2) / n_noz)
tau_vec = np.array([-c_ext, 0.0, 0.0, 0.0, c_ext])
assert np.isclose(power.anova_power(a_noz, n_noz, float(np.sum(tau_vec**2)), sig_noz), pwr_exact, atol=1e-12)

rng_sim = R(2026)
rej_count = 0
for _ in range(4000):
    grp_data = [tau_vec[i] + rng_sim.normal(0.0, sig_noz, size=n_noz) for i in range(a_noz)]
    rej_count += int(an.one_way(grp_data)["p"] < 0.05)
pwr_mc = rej_count / 4000.0

assert pwr_buggy < 0.15 and pwr_exact > 0.78, "Buggy lam=Phi understates power from ~79.7% down to 12.7%"
assert abs(pwr_mc - pwr_exact) < 0.025, "Monte Carlo one-way ANOVA rejection rate must match exact ncF power"

print(f"Buggy call (lam = 1.8): power = {pwr_buggy:.4f}")
print(f"Exact call (lam = a * Phi^2 = {lam_true:.2f}): power = {pwr_exact:.4f}; 4000-trial Monte Carlo = {pwr_mc:.4f}")

# %% [markdown]
# ### Physical Interpretation
#
# Passing $\Phi = 1.8$ into a routine expecting $\lambda$ reports $12.7\%$ power when actual power is $79.7\%$ (verified within simulation error across $4{,}000$ synthetic `anova.one_way` datasets), leading an unsuspecting engineer to demand nearly triple the necessary nozzle test hardware.

# %% [markdown]
# ## Exercise 3 — [Extend] Optimal allocation between corner replication and centre-point error degrees of freedom under a fixed 16-run budget
#
# ### Mathematical Derivation
#
# Suppose $B$ total runs of a $k = 3$ study are partitioned into $N_f$ balanced factorial corner runs (a multiple of $2^3 = 8$ ) and $n_c = B - N_f$ centre runs at $\mathbf{x} = \mathbf{0}$. Because centre runs sit at coordinate $0$, they contribute zero information to any linear contrast $\hat{\Delta} _j = \bar{y} _{+} - \bar{y} _{-}$, leaving $\operatorname{SE}(\hat{\Delta} _j) = 2\sigma / \sqrt{N_f}$ and $\delta_{\text{ncp}} = \frac{\sqrt{N_f}}{2}\frac{\lvert\Delta\rvert}{\sigma}$. Pure-error degrees of freedom come from within-corner replicates plus within-centre replicates:
#
# - Design A ( $N_f = 16, n_c = 0$, two full corner replicates): $\nu_A = 8(2 - 1) = 8$, $\delta_A = \frac{\sqrt{16}}{2}(1.4) = 2.80$.
# - Design B ( $N_f = 8, n_c = 8$, single corners + 8 centre runs): $\nu_B = 8 - 1 = 7$, $\delta_B = \frac{\sqrt{8}}{2}(1.4) = 1.9799$.
# - Design C ( $N_f = 8, n_c = 4$, 12 runs total): $\nu_C = 4 - 1 = 3$, $\delta_C = 1.9799$.

# %%
delta_ratio = 1.4
pwr_A = power.effect_power(delta_ratio, 1.0, n_runs=8, replicates=2)  # N_f = 16, nu = 8
pwr_B = power.effect_power(delta_ratio, 1.0, n_runs=8, replicates=1, df=7)  # N_f = 8, nu = 7
pwr_C = power.effect_power(delta_ratio, 1.0, n_runs=8, replicates=1, df=3)  # N_f = 8, nu = 3

assert pwr_A > pwr_B + 0.25, "Replicating corners (Design A) must outperform piling 8 runs at the centre (Design B) by >25%"
assert pwr_B > pwr_C + 0.08, "Lifting pure-error df from 3 to 7 increases single-corner power meaningfully"

table(
    [
        ("Design A: 2^3 x 2 corners (16 runs)", 16, 0, 8, 0.5 * np.sqrt(16) * delta_ratio, pwr_A, "No curvature check"),
        ("Design B: 2^3 + 8 centre (16 runs)", 8, 8, 7, 0.5 * np.sqrt(8) * delta_ratio, pwr_B, "Tests quadratic curvature"),
        ("Design C: 2^3 + 4 centre (12 runs)", 8, 4, 3, 0.5 * np.sqrt(8) * delta_ratio, pwr_C, "Saves 4 runs + curvature check"),
    ],
    ["allocation", "N_f", "n_c", "error df nu", "delta_ncp", "power (1.4 sigma)", "capability"],
    "%.3f",
)

# 2-panel publication figure: (a) Exact vs buggy lambda-vs-Phi power curve + MC check; (b) Corner vs centre allocation
fig, axes = figure(1, 2, width=8.4, height=3.7)

phi_grid = np.linspace(0.0, 2.8, 90)
pwr_true_curve = 1.0 - power.oc_curve(a_noz, n_noz, phi_grid)
pwr_bug_curve = [1.0 - float(sf.ncf_cdf(f_crit, nu1, nu2, lam=float(p))) for p in phi_grid]

axes[0].plot(phi_grid, pwr_true_curve, "-", color=COLORS["cobalt"], lw=2.0, label="Correct $\\lambda = a \\Phi^2$")
axes[0].plot(phi_grid, pwr_bug_curve, "--", color=COLORS["crimson"], lw=1.7, label="Buggy $\\lambda = \\Phi$")
axes[0].scatter([phi_target], [pwr_mc], s=65, marker="o", color=COLORS["carmine"], zorder=5, label=f"MC ($4000$ trials: {pwr_mc:.2f})")
axes[0].axvline(phi_target, color=COLORS["muted"], ls=":", lw=0.9)
axes[0].set_xlim(0.0, 2.8)
axes[0].set_ylim(0.0, 1.03)
axes[0].set_xlabel("Textbook parameter $\\Phi = \\sqrt{n \\Sigma \\tau_i^2 / (a \\sigma^2)}$")
axes[0].set_ylabel("ANOVA detection power $1 - \\beta$")
axes[0].legend(loc="lower right", fontsize=7.5)
panel_label(axes[0], "(a)", "Noncentrality $\\lambda = a\\Phi^2$ vs $\\Phi$ bug")

d_span = np.linspace(0.0, 2.4, 90)
for lbl, nf_v, rp_v, df_v, col, ls in (
    ("Design A: $16$ corners ($\\nu = 8$)", 8, 2, None, COLORS["indigo"], "-"),
    ("Design B: $8$ corners + $8$ center ($\\nu = 7$)", 8, 1, 7, COLORS["cerulean"], "--"),
    ("Design C: $8$ corners + $4$ center ($\\nu = 3$)", 8, 1, 3, COLORS["coral"], "-."),
):
    c_vals = [0.05 if d == 0.0 else power.effect_power(d, 1.0, nf_v, rp_v, df=df_v) for d in d_span]
    axes[1].plot(d_span, c_vals, ls, color=col, lw=1.8, label=lbl)

axes[1].axvline(delta_ratio, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].set_xlim(0.0, 2.4)
axes[1].set_ylim(0.0, 1.03)
axes[1].set_xlabel("Standardized factorial effect $|\\Delta| / \\sigma$")
axes[1].set_ylabel("Detection power $1 - \\beta$")
axes[1].legend(loc="lower right", fontsize=7.4)
panel_label(axes[1], "(b)", "Corner replication vs center-point budget")

show_figure(fig, "sol17_noncentrality_and_budget_allocation")

# %% [markdown]
# ### How to Read Figure 1 and Physical Interpretation
#
# - **Panel (a) (Tier 1 noncentral-F calibration + Monte Carlo audit):** Contrasts exact one-way ANOVA detection power $1 - \beta$ under the proper conversion $\lambda = a \Phi^2$ (solid cobalt curve) against the common software error of passing Pearson–Hartley $\Phi$ directly into the noncentrality slot $\lambda = \Phi$ (dashed crimson curve) for $a = 5$ nozzles and $n = 4$ replicates. At $\Phi = 1.8$, the $4{,}000$ trial synthetic `anova.one_way` rejection rate (carmine marker) lands directly on the $\lambda = 5(1.8)^2 = 16.20$ theoretical curve ( $79.7\%$ ), whereas the buggy call predicts $12.7\%$ and misleads the planner into tripling test hardware.
# - **Panel (b) (Tier 1 budget-allocation trade-off):** Compares three experimental allocations under $k = 3$ factors. Spending all 16 runs on two full corner replicates (Design A, solid indigo, $N_f = 16, \nu = 8$ ) maximizes noncentrality $\delta_{\text{ncp}} = 2.80$ and achieves $70.7\%$ power at $1.4\sigma$. Stacking 8 of the 16 runs at the centre point (Design B, dashed cerulean, $N_f = 8, \nu = 7$ ) preserves nearly the same error degrees of freedom yet cuts $\delta_{\text{ncp}}$ by $\sqrt{2}$ to $1.98$, dropping power to $41.0\%$. In early screening, 3–4 centre runs (Design C, coral dash-dot, 12 runs) buy curvature detection economically; beyond 4 centre runs, additional budget belongs at factorial corners.
