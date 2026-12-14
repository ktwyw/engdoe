# %% [markdown]
# # 17 · Worked Solutions — Power, Replicates, and Sample Size
#
# Companion self-study worked solutions to the exercises in [Chapter 17](../notebooks/17_power_and_sample_size.ipynb). Each exercise builds a self-contained tutorial covering the planning goal, exact noncentral-t or noncentral-F derivation, self-verifying Python implementation, walkthrough of every printed table value, and a visual guide to the two-panel diagnostic plot.

# %% [markdown]
# ## Exercise 1 — [Verify] Sample-size scaling across standardized factorial effects ( $0.5\sigma$, $1.0\sigma$, and $2.0\sigma$ )
#
# ### Problem Goal and Engineering Strategy
#
# Process engineers often ask a deceptively simple question: *"If we want to detect a yield gain half as large as last month's target, do we just need twice as many batches?"* Answering "twice as many" under-sizes the campaign twofold and wastes the run budget on an underpowered screen. By fixing error degrees of freedom at $\nu = 10$ (representing an external historical variance estimate or pooled multi-campaign pure error at $\alpha = 0.05$ ), we isolate the pure sample-size scaling law of orthogonal two-level factorials across standardized targets $\lvert\Delta\rvert / \sigma \in \{0.5, 1.0, 2.0\}$ under both exact multiples of $4$ (Hadamard / Plackett–Burman run sizes) and powers of $2$ (regular $2^{k-p}$ run sizes).
#
# ### Step-by-Step Mathematical Derivation
#
# In any orthogonal two-level design of $N$ corner runs with independent variance estimator $s^2$ on $\nu = 10$ degrees of freedom, the two-sided $\alpha = 0.05$ test rejects $H_0: \Delta = 0$ when $\lvert T \rvert > t_{0.975, 10} = 2.2281$, where $T \sim t_{10}(\delta_{\text{ncp}})$ and
#
# $$
# \delta_{\text{ncp}}(N, \Delta) = \frac{\lvert\Delta\rvert}{2\sigma / \sqrt{N}} = \frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma}.
# $$
#
# Because statistical power $1 - \beta = 1 - F_{t_{10}(\delta_{\text{ncp}})}(t_{0.975, 10}) + F_{t_{10}(\delta_{\text{ncp}})}(-t_{0.975, 10})$ depends on $(N, \Delta, \sigma)$ solely through the single scalar $\delta_{\text{ncp}}$ when $\nu = 10$ is fixed, reaching $1 - \beta = 0.80$ corresponds to crossing a single unique noncentrality threshold $\delta_{\text{req}}$ (which satisfies $\delta_{\text{req}} \approx t_{0.975, 10} + z_{0.80} \approx 2.228 + 0.842 = 3.07$, refined below by bisection to $\delta_{\text{req}} = 3.1058$ ). Solving $\frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma} = \delta_{\text{req}}$ for continuous $N$ yields the exact inverse-square sample-size law:
#
# $$
# N_{\text{cont}}(\Delta) = 4   \delta_{\text{req}}^2 \left( \frac{\sigma}{\Delta} \right)^2 \approx 38.58 \left( \frac{\sigma}{\Delta} \right)^2.
# $$
#
# Consequently:
#
# 1. Stepping $\lvert\Delta\rvert / \sigma$ down from $2.0 \to 1.0 \to 0.5$ scales $N_{\text{cont}}$ in the exact ratio $1 : 4 : 16$ ( $9.65 \to 38.58 \to 154.34$ runs).
# 2. Whenever $N$ is quadrupled simultaneously with halving $\lvert\Delta\rvert / \sigma$ — as occurs naturally along the power-of-two ladder $(N = 16,   2.0\sigma) \to (N = 64,   1.0\sigma) \to (N = 256,   0.5\sigma)$ — $\sqrt{N} \lvert\Delta\rvert / \sigma$ stays identically constant, producing the exact same power to 16 decimal places.

# %%
from engdoe import anova as an, power, special as sf

nu_fix = 10
rows_ex1 = []
mult4_N, pow2_pwr = {}, []
for d_std in (0.5, 1.0, 2.0):
    n_m4 = next(n for n in range(4, 1000, 4) if power.effect_power(d_std, 1.0, n, 1, df=nu_fix) >= 0.80)
    n_p2 = next(2**k for k in range(2, 12) if power.effect_power(d_std, 1.0, 2**k, 1, df=nu_fix) >= 0.80)
    p_p2 = power.effect_power(d_std, 1.0, n_p2, 1, df=nu_fix)
    mult4_N[d_std] = n_m4
    pow2_pwr.append(p_p2)
    rows_ex1.append((d_std, n_m4, power.effect_power(d_std, 1.0, n_m4, 1, df=nu_fix), n_p2, p_p2))

# Solve exact required noncentrality delta_req for 80% power at nu = 10 by bisection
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
assert abs(mult4_N[0.5] / mult4_N[1.0] - 4.0) <= 0.05 * 4.0, "Multiple-of-4 run count (156 vs 40) scales within 2.5% of 4:1"
assert np.allclose(pow2_pwr, pow2_pwr[0], atol=1e-14), "Quadrupling 2^q N while halving Delta/sigma leaves delta_ncp = 4.0 invariant"

table(
    rows_ex1,
    ["|Delta| / sigma", "min mult-of-4 N", "power at mult-of-4", "min 2^q N", "power at 2^q"],
    "%.3f",
)
print(f"Exact required noncentrality at nu = 10 for 80% power: delta_ncp = {delta_req:.4f} -> continuous N = {4 * delta_req**2:.2f} (sigma/Delta)^2")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Inspect both run-size ladders in the printed table:
#
# 1. Multiple-of-4 ladder (`156 : 40 : 12` runs): Continuous theory gives $N_{\text{cont}} = (154.34,   38.58,   9.65)$; rounding each up to the next orthogonal Hadamard multiple of $4$ gives $N = 156$ (`power = 0.803`), $N = 40$ (`power = 0.813`), and $N = 12$ (`power = 0.876`), closely tracking the $16 : 4 : 1$ inverse-square ratio ( $156 / 40 = 3.90$, within $2.5\%$ of $4.00$ ).
# 2. Exact power invariance along the power-of-two ladder: Look at the final two columns (`power at 2^q`): $(0.5\sigma, N = 256)$, $(1.0\sigma, N = 64)$, and $(2.0\sigma, N = 16)$ all achieve `power = 0.949` (`0.9488`). That is not a coincidence — evaluate $\delta_{\text{ncp}} = \frac{\sqrt{N}}{2}\frac{\lvert\Delta\rvert}{\sigma}$ across all three rows:
#
#    $$
#    \frac{\sqrt{256}}{2}(0.5) = \frac{16}{2}(0.5) = 4.0, \qquad \frac{\sqrt{64}}{2}(1.0) = \frac{8}{2}(1.0) = 4.0, \qquad \frac{\sqrt{16}}{2}(2.0) = \frac{4}{2}(2.0) = 4.0.
#    $$
#
#    Because $\nu = 10$ is held constant and $\delta_{\text{ncp}} = 4.0$ identically across all three rows, $t_{10}(4.0)$ returns the exact same rejection probability $0.9488$. Practically, notice the cost implication: chasing a $0.5\sigma$ shift by brute-force replication demands $156\text{--}256$ runs, whereas cutting analytical or batch noise $\sigma$ in half (via GC internal standards or blocking) turns a $0.5\sigma$ problem into a $1.0\sigma$ problem and saves $116\text{--}192$ runs.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Catching the noncentrality parameter translation bug via Monte Carlo ANOVA
#
# ### Problem Goal and Engineering Strategy
#
# One of the costliest software bugs in industrial DOE planning occurs when an engineer reads the dimensionless signal-to-noise parameter $\Phi$ from a Pearson–Hartley / Montgomery OC chart and passes $\Phi$ directly into Python or R's noncentral-F routine (`lam=Phi` instead of `lam = a * Phi**2`). For an $a = 5$ nozzle spray-coating uniformity trial with $n = 4$ replicates per nozzle and within-nozzle standard deviation $\sigma = 12.0$, we quantify the power distortion at $\Phi = 1.8$ and verify the analytical formula independently by simulating $4{,}000$ synthetic one-way ANOVA campaigns.
#
# ### Step-by-Step Mathematical Derivation
#
# With $a = 5$ treatment groups and $n = 4$ observations per group, numerator and denominator degrees of freedom are $\nu_1 = a - 1 = 4$ and $\nu_2 = a(n - 1) = 15$, giving critical cutoff $F_{0.95, 4, 15} = 3.0556$. By Eq. (17.7), Pearson–Hartley $\Phi$ relates to software noncentrality $\lambda = \frac{n \sum_{i=1}^a \tau_i^2}{\sigma^2}$ via
#
# $$
# \Phi = \sqrt{\frac{n \sum_{i=1}^a \tau_i^2}{a \sigma^2}} = \sqrt{\frac{\lambda}{a}} \qquad \Longrightarrow \qquad \lambda = a \Phi^2 = 5 \times (1.8)^2 = 16.20.
# $$
#
# Passing `lam = 1.8` understates true treatment noncentrality ninefold ( $1.80$ vs. $16.20$ ). To test $\lambda = 16.20$ empirically without relying on any closed-form noncentral-F series, we construct a centered 5-nozzle offset vector $\boldsymbol{\tau} = (-c, 0, 0, 0, +c)$ satisfying $\sum_{i=1}^5 \tau_i = 0$ and
#
# $$
# \sum_{i=1}^5 \tau_i^2 = 2 c^2 = \frac{\lambda \sigma^2}{n} = \frac{16.20 \times (12.0)^2}{4} = 583.20 \qquad \Longrightarrow \qquad c = \sqrt{291.60} \approx 17.0763,
# $$
#
# draw $y_{ij} \sim \mathcal{N}(\tau_i, 12.0^2)$ across $4{,}000$ synthetic trials, and record the fraction of trials in which `anova.one_way` returns $p < 0.05$.

# %%
a_noz, n_noz, sig_noz, phi_target = 5, 4, 12.0, 1.8
nu1, nu2 = a_noz - 1, a_noz * (n_noz - 1)
f_crit = float(sf.f_ppf(0.95, nu1, nu2))

lam_true = a_noz * (phi_target**2)
pwr_buggy = 1.0 - float(sf.ncf_cdf(f_crit, nu1, nu2, lam=phi_target))
pwr_exact = 1.0 - float(power.oc_curve(a_noz, n_noz, [phi_target])[0])

# Construct explicit zero-sum 5-nozzle mean vector matching Phi = 1.8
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

print(f"Buggy call (lam = 1.80): power = {pwr_buggy:.4f}")
print(f"Exact call (lam = a * Phi^2 = {lam_true:.2f}): power = {pwr_exact:.4f}; 4000-trial Monte Carlo = {pwr_mc:.4f}")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# - Sixfold power error: Entering `lam = 1.80` predicts an alarming $12.73\%$ detection probability (`0.1273`), whereas true analytical power at $\lambda = 16.20$ is $79.73\%$ (`0.7973`).
# - Independent Monte Carlo confirmation: Across $4{,}000$ synthetic datasets analyzed by `anova.one_way`, the empirical rejection rate is *`0.7895` (`79.0%`)*, agreeing with exact Poisson-beta theory within $0.8$ percentage points (standard simulation SE $= \sqrt{0.797(0.203)/4000} = 0.0064$ ). Always check the simple unit test $\lambda = a \Phi^2$ before ordering test hardware.

# %% [markdown]
# ## Exercise 3 — [Extend] Optimal allocation between corner replication and centre-point error degrees of freedom under a fixed 16-run budget
#
# ### Problem Goal and Engineering Strategy
#
# When a team has a strict ceiling of $B = 16$ runs for $k = 3$ continuous factors ( $\lvert\Delta\rvert / \sigma = 1.4$, $\alpha = 0.05$ ) and wants an honest model-independent pure-error variance estimate (without pooling higher-order interactions), how should the 16 runs be divided between factorial corners ( $\pm 1$ ) and centre points ( $0$ )? Some practitioners run an 8-corner $2^3$ and place all $8$ remaining runs at the centre point, believing 8 centre runs provide "just as much replication" as replicating the 8 corners. We derive the exact contrast variance and degrees of freedom for three candidate designs (A, B, C) to separate corner contrast precision from pure-error degrees of freedom.
#
# ### Step-by-Step Mathematical Derivation
#
# Partition $B$ total runs into $N_f$ balanced factorial corner runs (a multiple of $2^3 = 8$ ) and $n_c = B - N_f$ centre runs at $\mathbf{x} = \mathbf{0}$. Because every centre run has coded coordinate $x_{u j} = 0$, it multiplies $y_u$ by $0$ in $\mathbf{X}^{\top}\mathbf{y}$ and contributes zero Fisher information to every linear factorial contrast $\hat{\Delta} _j = \bar{y} _{+} - \bar{y} _{-}$. Thus $\operatorname{Var}(\hat{\Delta} _j) = 4\sigma^2 / N_f$ depends exclusively on the corner count $N_f$, giving noncentrality $\delta_{\text{ncp}} = \frac{\sqrt{N_f}}{2}\frac{\lvert\Delta\rvert}{\sigma}$:
#
# - Design A ( $2^3 \times 2$ corners: $N_f = 16,   n_c = 0$, 16 runs): Pure error comes from the 8 duplicated corner pairs, $\nu_A = 8(2 - 1) = 8$ ( $t_{0.975, 8} = 2.306$ ), and $\delta_A = \frac{\sqrt{16}}{2}(1.4) = \mathbf{2.800}$.
# - Design B ( $2^3 + 8$ centre runs: $N_f = 8,   n_c = 8$, 16 runs): Pure error comes from the 8 repeated centre runs, $\nu_B = 8 - 1 = 7$ ( $t_{0.975, 7} = 2.365$ ), nearly matching $\nu_A$, yet $N_f = 8$ cuts $\delta_B$ by $\sqrt{2}$ down to $\frac{\sqrt{8}}{2}(1.4) = \mathbf{1.980}$.
# - Design C ( $2^3 + 4$ centre runs: $N_f = 8,   n_c = 4$, 12 runs): Same corner noncentrality $\delta_C = \mathbf{1.980}$, with $\nu_C = 4 - 1 = 3$ pure-error degrees of freedom ( $t_{0.975, 3} = 3.182$ ) while saving $4$ runs.

# %%
delta_ratio = 1.4
pwr_A = power.effect_power(delta_ratio, 1.0, n_runs=8, replicates=2)  # N_f = 16, nu = 8
pwr_B = power.effect_power(delta_ratio, 1.0, n_runs=8, replicates=1, df=7)  # N_f = 8, nu = 7
pwr_C = power.effect_power(delta_ratio, 1.0, n_runs=8, replicates=1, df=3)  # N_f = 8, nu = 3

assert pwr_A > pwr_B + 0.25, "Replicating corners (Design A) must outperform piling 8 runs at the centre (Design B) by >25%"
assert pwr_B > pwr_C + 0.08, "Lifting pure-error df from 3 to 7 increases single-corner power meaningfully"

table(
    [
        ("Design A: 2^3 x 2 corners (16 runs)", 16, 0, 8, 0.5 * np.sqrt(16) * delta_ratio, pwr_A, "Max slope power; no curvature check"),
        ("Design B: 2^3 + 8 centre (16 runs)", 8, 8, 7, 0.5 * np.sqrt(8) * delta_ratio, pwr_B, "Wastes 4+ centre runs; tests curvature"),
        ("Design C: 2^3 + 4 centre (12 runs)", 8, 4, 3, 0.5 * np.sqrt(8) * delta_ratio, pwr_C, "Saves 4 runs + tests curvature"),
    ],
    ["allocation", "N_f", "n_c", "error df nu", "delta_ncp", "power (1.4 sigma)", "engineering trade-off"],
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
axes[0].legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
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
axes[1].legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[1], "(b)", "Corner replication vs center-point budget")

show_figure(fig, "sol17_noncentrality_and_budget_allocation")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Compare the `power (1.4 sigma)` column across Designs A, B, and C:
#
# - Design A (`69.0%` power, `0.690`) vs. Design B (`40.1%` power, `0.401`): Both spend the exact same 16 runs and have almost identical pure-error degrees of freedom ( $\nu = 8$ vs. $\nu = 7$ ). Yet Design A beats Design B by $28.9$ percentage points ( $69.0\%$ vs. $40.1\%$ ) because doubling corner runs from $8$ to $16$ cuts contrast standard error by $\sqrt{2}$ and lifts $\delta_{\text{ncp}}$ from $1.980$ to $2.800$. Piling 8 runs onto the centre point is always inefficient: after 3–4 centre runs, additional centre replicates barely budge $t_{0.975, \nu}$ while starving corner precision.
# - When 3–4 centre runs *are* worth their weight (Design C, `28.4%` power in 12 runs, or $16 + 3 = 19$ runs): Design A has one structural blind spot: with zero centre runs, it cannot test whether $\sum \beta_{jj} \ne 0$ (pure quadratic curvature). In sequential screening (Chapter 19), pairing an 8- or 16-run corner factorial with 3–4 centre runs buys an unbiased curvature gate economically; any further run budget should replicate corners (or fold over fractions), never stack 8+ centre runs.
#
# ### Two-Panel Verification Figure Guide
#
# - Panel (a) (Tier 1 noncentral-F translation diagnostic + Monte Carlo check): Contrasts exact 5-nozzle ANOVA power $1 - \beta$ under $\lambda = a \Phi^2$ (solid cobalt curve) against the buggy substitution $\lambda = \Phi$ (dashed crimson curve). At $\Phi = 1.8$ (vertical dotted line), the $4{,}000$ trial `anova.one_way` simulation marker (carmine circle at $0.79$ ) sits squarely on the cobalt curve ( $79.7\%$ ), far above the crimson curve ( $12.7\%$ ).
# - Panel (b) (Tier 1 corner-versus-centre power comparison): Tracks detection power across $\lvert\Delta\rvert / \sigma \in [0, 2.4]$. At the vertical dotted target $1.4\sigma$, moving from Design C ( $28.4\%$, coral dash-dot) to Design B ( $40.1\%$, cerulean dashed) shows the modest t-quantile gain from $\nu = 3 \to 7$, whereas moving from Design B to Design A ( $69.0\%$, solid indigo) shows the much larger $\sqrt{N_f}$ noncentrality gain from replicating the $\pm 1$ corners.
