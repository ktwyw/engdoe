# %% [markdown]
# # 19 · Worked Solutions — Project: Optimising a Process on a 40-Run Budget
#
# Companion self-study worked solutions to the capstone exercises in [Chapter 19](../notebooks/19_project_optimising_a_process_on_a_budget.ipynb). Each exercise is structured as a complete sequential-engineering tutorial walking through the campaign design question, governing budget/optimality equations, annotated multi-seed simulation code, line-by-line interpretation of the printed benchmarks, and a visual guide to the paired ablation and noise-regime figure.

# %% [markdown]
# ## Exercise 1 — [Verify] Budget compression from 40 runs down to 28 runs via D-optimal Stage-3 RSM
#
# ### Problem Goal and Engineering Strategy
#
# Pilot-plant campaigns routinely face mid-quarter budget cuts: what happens if autoclave availability drops by $30\%$ from $B = 40$ down to $B = 28$ batches? A classical 20-run 3-factor rotatable CCD ( $8$ corners $+ 6$ axial stars $+ 6$ centre points) no longer fits after Stage 1 ( $11$ screening runs), Stage 2 ( $4$ steepest-ascent runs), and Stage 4 ( $2$ confirmation runs), which leave only $N_3 = 11$ runs for Stage-3 response-surface fitting. Our strategy is to replace the 20-run CCD with an 11-run D-optimal quadratic design built via `optimal.coordinate_exchange` over $[-1, 1]^3$, compare 30-seed achieved true yield against the full 40-run campaign, and identify exactly which statistical safeguard is sacrificed when $N_3$ shrinks from $20\text{--}21$ down to $11$.
#
# ### Step-by-Step Mathematical Derivation
#
# In $k_{\text{act}} = 3$ active variables, the full second-order polynomial $\eta(\mathbf{x}) = \beta_0 + \sum_{i=1}^3 b_i x_i + \sum_{1 \le i < j \le 3} b_{ij} x_i x_j + \sum_{i=1}^3 b_{ii} x_i^2$ has
#
# $$
# p_2(3) = \frac{(3 + 1)(3 + 2)}{2} = 10 \text{ parameters}.
# $$
#
# Comparing residual degrees of freedom $df_E = N_3 - p_2(3)$ between the two budgets highlights the structural trade-off:
#
# 1. Full $B = 40$ campaign ( $N_1 = 11$, $N_4 = 3$, up to $6$ ascent runs): Whenever steepest ascent crests at Step 4 and reverses on Step 5 (consuming $N_2 = 5$ ascent runs, as occurs on seed `4000`), `rem_rsm = 40 - (11 + 5) - 3 = 21` runs pass dynamically into Stage 3 ( $8$ corners $+ 6$ axial stars $+ 7$ centre runs; or $20$ runs with $6$ centre runs when $N_2 = 6$ ). That leaves $df_E = 21 - 10 = 11$ (or $10$ ) residual degrees of freedom, decomposing cleanly into $df_{\text{LOF}} = 5$ lack-of-fit degrees of freedom and $df_{\text{PE}} = 6$ (or $5$ ) pure-error degrees of freedom with tight $t_{0.975, 11} = 2.201$ intervals.
# 2. Compressed $B = 28$ campaign ( $N_1 = 11$, $N_2 = 4$, $N_3 = 11$, $N_4 = 2$ ): Coordinate exchange maximizes $\log\det(\mathbf{M}^{\top}\mathbf{M})$ over the 5-level grid $\{-1, -0.5, 0, +0.5, +1\}^3$ to guarantee full column rank $\operatorname{rank}(\mathbf{M}) = 10$ in just $N_3 = 11$ runs. However, $df_E = 11 - 10 = \mathbf{1}$ leaves zero internal pure-error replicates inside Stage 3 (no lack-of-fit $F$ test) and inflates standalone Stage-3 t-multipliers to $t_{0.975, 1} = 12.706$ unless pure error is pooled across stages.

# %%
from engdoe import factorial as fa, fractional as fr, linmod, optimal, rsm, sequential as sq, spacefilling as sf_mod

BOUNDS_5D = [(150.0, 210.0), (20.0, 80.0), (0.50, 2.50), (200.0, 600.0), (5.0, 8.0)]
LO_5D = np.array([b[0] for b in BOUNDS_5D], float)
HI_5D = np.array([b[1] for b in BOUNDS_5D], float)
XI0_S1 = np.array([168.0, 38.0, 1.10, 400.0, 6.50])
HALF_S1 = np.array([8.0, 8.0, 0.25, 100.0, 0.75])


def catalytic_reactor_5d(xi_nat, rng=None, sigma=1.1):
    xi = np.asarray(xi_nat, float)
    dT = (xi[0] - 194.5) / 14.0
    dt = (xi[1] - 60.5) / 15.0
    dC = (xi[2] - 1.98) / 0.48
    quad_loss = 4.6 * dT**2 + 3.4 * dt**2 + 3.8 * dC**2 - 1.5 * dT * dC - 0.9 * dT * dt
    charring = 170.0 * np.maximum(0.0, dT - 0.58) ** 2.4 + 60.0 * np.maximum(0.0, dC - 0.52) ** 2.4
    mu = float(np.clip(88.6 - quad_loss - charring, 10.0, 98.0))
    return float(mu + (rng.normal(0.0, sigma) if rng is not None else 0.0))


# Pre-compute reusable 11-run D-optimal 3-factor quadratic design on [-1, 1]^3
terms_q3 = linmod.polynomial_terms(3, 2)
X_dopt11 = optimal.coordinate_exchange(terms_q3, n_runs=11, bounds=[(-1.0, 1.0)] * 3, levels=5, n_starts=12, rng=R(19))["X"]
assert np.linalg.matrix_rank(linmod.polynomial_matrix(X_dopt11, terms_q3)) == 10, "11-run D-optimal RSM design must have full rank 10"


def run_campaign_variant(seed, budget=40, do_ascent=True, sigma=1.1):
    rng = R(seed)
    used = 0
    X1_c = np.vstack([fr.design(5, 2, ["D=AB", "E=AC"])["X"].astype(float), np.zeros((3, 5))])
    y1 = np.array([catalytic_reactor_5d(XI0_S1 + HALF_S1 * row, rng, sigma) for row in X1_c])
    used += len(y1)
    ef5 = fa.effects(X1_c[:8], y1[:8], max_order=1)["coef"][1:]
    act = sorted(np.argsort(-np.abs(ef5))[:3].tolist())

    xi_best = XI0_S1.copy()
    if do_ascent:
        max_asc = 4 if budget <= 30 else 6
        path_c = sq.steepest_ascent_path(ef5[act], step=0.75, n_steps=max_asc)
        ys_a, xis_a = [y1[8:].mean()], [XI0_S1.copy()]
        for m_s, pc in enumerate(path_c[1:], start=1):
            xi_c = XI0_S1.copy()
            xi_c[act] = np.clip(XI0_S1[act] + HALF_S1[act] * pc, LO_5D[act], HI_5D[act])
            ys_a.append(catalytic_reactor_5d(xi_c, rng, sigma))
            xis_a.append(xi_c)
            used += 1
            if m_s >= 2 and ys_a[-1] < ys_a[-2] - 0.5:
                break
        xi_best = xis_a[int(np.argmax(ys_a))]

    n_conf = 2 if budget <= 30 else 3
    rem_rsm = budget - used - n_conf
    h3 = np.array([4.2, 6.8, 0.19])
    if rem_rsm >= 20:
        ccd = rsm.central_composite(3, "rotatable", n_center=rem_rsm - 14)
        X3_c, rad_max = ccd["X"], ccd["alpha"]
    else:
        X3_c, rad_max = (
            X_dopt11 if rem_rsm == 11 else optimal.coordinate_exchange(terms_q3, rem_rsm, [(-1.0, 1.0)] * 3, levels=5, n_starts=6, rng=rng)["X"],
            1.25,
        )

    c3 = np.clip(xi_best[act], LO_5D[act] + rad_max * h3, HI_5D[act] - rad_max * h3)
    X3_n = np.tile(XI0_S1, (len(X3_c), 1))
    X3_n[:, act] = np.clip(c3 + h3 * X3_c, LO_5D[act], HI_5D[act])
    y3 = np.array([catalytic_reactor_5d(row, rng, sigma) for row in X3_n])
    used += len(y3)

    f3 = rsm.second_order_fit(X3_c, y3)
    ca3 = rsm.canonical_analysis(f3)
    x_st = ca3["stationary_point"] if (ca3["nature"] == "maximum" and ca3["distance"] <= rad_max) else rsm.ridge_analysis(f3, [rad_max], maximize=True)["x"][0]
    xi_star = XI0_S1.copy()
    xi_star[act] = np.clip(c3 + h3 * x_st, LO_5D[act], HI_5D[act])
    return {"true_yield": catalytic_reactor_5d(xi_star, None), "df_resid": f3["df_resid"], "runs": used + n_conf}


res_40 = [run_campaign_variant(4000 + s, budget=40, do_ascent=True) for s in range(30)]
res_28 = [run_campaign_variant(4000 + s, budget=28, do_ascent=True) for s in range(30)]
y40 = np.array([r["true_yield"] for r in res_40])
y28 = np.array([r["true_yield"] for r in res_28])

assert y28.mean() > 86.5, "28-run D-optimal sequential strategy must still achieve > 86.5% mean true yield"
assert y40.mean() > y28.mean(), "Full 40-run rotatable CCD campaign must outperform compressed 28-run campaign"

table(
    [
        ("40-run campaign (rotatable CCD)", 40, res_40[0]["df_resid"], y40.mean(), y40.std(), y40.min()),
        ("28-run campaign (11-run D-opt)", 28, res_28[0]["df_resid"], y28.mean(), y28.std(), y28.min()),
    ],
    ["programme", "budget", "Stage-3 df_E (seed 0)", "mean true yield (%)", "SD (%)", "min (%)"],
    "%.2f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Compare the two rows of the 30-seed budget-compression table:
#
# 1. Point-estimate resilience (`87.51%` vs. `88.12%`): Cutting $30\%$ of the experimental budget costs only $0.61$ percentage points of mean true yield (`87.51% +/- 0.67%` vs. `88.12% +/- 0.51%`, with worst-seed minimum `85.55%` vs. `86.33%`), because Stage-1 factor pruning and Stage-2 steepest ascent still relocate the 11-run D-optimal box onto the $>86\%$ plateau.
# 2. Why `Stage-3 df_E (seed 0)` prints `11.00` vs. `1.00`: On seed `4000` (`seed 0`), steepest ascent reverses on Step 5 ( $N_2 = 5$ runs), passing $40 - 11 - 5 - 3 = 21$ runs to Stage 3 ( $21 - 10 = \mathbf{11}$ residual degrees of freedom), whereas the 28-run budget executes all $4$ allowed ascent steps and passes $28 - 11 - 4 - 2 = 11$ runs to Stage 3 ( $11 - 10 = \mathbf{1}$ residual degree of freedom). Surplus Stage-3 runs buy *lack-of-fit falsifiability and tight regulatory confirmation intervals* even more than point movement.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Ablation audit — what breaks if Stage-2 steepest ascent is skipped?
#
# ### Problem Goal and Engineering Strategy
#
# Remember from Chapter 19 Section 4 that Stage-1 curvature tested statistically significant ( $F_{\text{curv}} = 78.31,   p = 0.013$ ) at the conservative baseline $(168\text{ }^{\circ}\text{C}, 38\text{ min}, 1.10\text{ wt\%})$. Suppose an analyst misreads $p = 0.013$ as a signal to skip Stage-2 steepest ascent and spend all remaining $26$ modelling runs ( $8$ corners $+ 6$ axial stars $+ 12$ centre runs, plus $3$ confirmation runs $= 40$ total) on a super-replicated rotatable CCD centred right at the initial baseline. We run this 40-run no-ascent ablation across the exact same 30 seeds (`4000..4029`) to measure the yield penalty quantitatively.
#
# ### Step-by-Step Mathematical Derivation
#
# In `run_campaign_variant(..., do_ascent=False)`, the Stage-3 rotatable CCD ( $\alpha = 8^{1/4} = 1.6818$ ) anchors at $\boldsymbol{\xi}_0^{(1)} = (168.0\text{ }^{\circ}\text{C},   38.0\text{ min},   1.10\text{ wt\%})$ with local half-widths $\mathbf{h}_3 = (4.2\text{ }^{\circ}\text{C},   6.8\text{ min},   0.19\text{ wt\%})$. Its axial reach is $\alpha \mathbf{h}_3 = (7.06\text{ }^{\circ}\text{C},   11.44\text{ min},   0.320\text{ wt\%})$, confining every single Stage-3 run inside the upper wall
#
# $$
# \boldsymbol{\xi}_{\max}^{(3)} = \boldsymbol{\xi}_0^{(1)} + \alpha \mathbf{h}_3 = \left(175.06\text{ }^{\circ}\text{C},   49.44\text{ min},   1.420\text{ wt\%}\right).
# $$
#
# Compare that boundary against the true reactor optimum $(194.5\text{ }^{\circ}\text{C},   60.5\text{ min},   1.98\text{ wt\%})$: the entire 26-run CCD sits $19.4\text{ }^{\circ}\text{C}$, $11.1\text{ min}$, and $0.56\text{ wt\%}$ short of the peak. Because trusting an extrapolated quadratic polynomial far outside $\lVert\mathbf{x}\rVert_2 = \alpha$ is unsafe, Hoerl–Draper ridge optimization stops on the trust-region sphere $\lVert\mathbf{x}^{\ast}\rVert_2 = \alpha = 1.6818$ down on the lower hillside.

# %%
res_no_asc = [run_campaign_variant(4000 + s, budget=40, do_ascent=False) for s in range(30)]
y_no_asc = np.array([r["true_yield"] for r in res_no_asc])

assert y40.mean() - y_no_asc.mean() > 6.0, "Omitting Stage-2 steepest ascent must cost well over 6 percentage points of yield"

print(
    f"With Stage-2 ascent (40 runs): {y40.mean():.2f}% +/- {y40.std():.2f}% vs "
    f"Without ascent (CCD at baseline, 40 runs): {y_no_asc.mean():.2f}% +/- {y_no_asc.std():.2f}% "
    f"(loss = {y40.mean() - y_no_asc.mean():.2f}%)"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# - An $18.14$ percentage-point yield collapse (`69.97%` vs. `88.12%`): Skipping the 5–6 steepest-ascent batches traps all 30 campaigns right at `69.97% +/- 0.08%` true yield (`loss = 18.14%`). Notice the ironic precision `+/- 0.08%`: spending 26 CCD runs on a lower flank produces an ultra-reproducible estimate of the *wrong* operating neighborhood. Relocating the experimental window via steepest ascent whenever $\lVert\hat{\mathbf{b}} _{\text{act}}\rVert_2 \gg \lvert\bar{y} _f - \bar{y} _c\rvert$ is the highest-leverage step in response-surface methodology.

# %% [markdown]
# ## Exercise 3 — [Extend] Noise-regime crossover — Staged DOE/RSM vs. Sequential GP Upper-Confidence-Bound Bayesian Optimization
#
# ### Problem Goal and Engineering Strategy
#
# How does classical 4-stage sequential DOE/RSM compare against one-at-a-time Gaussian-process Upper-Confidence-Bound (`GP-UCB`) Bayesian optimization under identical $B = 40$ run budgets as batch measurement noise grows from analytical-grade ( $\sigma = 0.25\%$ ) to typical pilot-plant repeatability ( $\sigma = 1.10\%$ ) to noisy crude-assay sampling ( $\sigma = 3.00\%$ )? We implement a self-contained 5-D `GP-UCB` loop (12-run maximin LHS warm start $+ 28$ sequential UCB acquisitions $+ \text{final posterior-mean exploitation}$ ) and benchmark both paradigms across 20 random seeds in each noise regime.
#
# ### Step-by-Step Mathematical Derivation
#
# At iteration $t \in \{12, \dots, 39\}$, let $\mathbf{X}_{1:t} \in [0, 1]^{t \times 5}$ and $\mathbf{y}_{1:t} \in \mathbb{R}^t$ denote all reactor batches collected so far. Standardizing responses at each step via $\tilde{\mathbf{y}} _t = (\mathbf{y} _{1:t} - \bar{y} _t \mathbf{1}) / s_y$ (where $s_y = \max(\operatorname{SD}(\mathbf{y} _{1:t}), 1.0)$ ) stabilizes unit-variance RBF kernel conditioning:
#
# 1. Noise-regularized Gram matrix: With isotropic length scale $\ell = 0.38$ on $[0, 1]^5$ and dimensionless noise-to-signal variance $\tau_n^2 = \max((\sigma / s_y)^2, 10^{-3})$, form $K_{ab} = \exp\left(-\frac{\lVert \mathbf{x} _a - \mathbf{x} _b \rVert_2^2}{2\ell^2}\right) + \tau_n^2 \delta_{ab}$.
# 2. Posterior mean, posterior variance, and UCB acquisition: At every candidate $\mathbf{x} _{\ast} \in \mathcal{G} _{1024}$ (a 1,024-point 5-D Sobol pool) with cross-covariance vector $k_{\ast, i} = \exp\left(-\frac{\lVert \mathbf{x} _{\ast} - \mathbf{x} _i \rVert_2^2}{2\ell^2}\right)$, the standardized GP posterior mean and latent noise-free variance are
#
# $$
# \tilde{\mu}_t(\mathbf{x}_{\ast}) = \mathbf{k}_{\ast}^{\top}\mathbf{K}^{-1}\tilde{\mathbf{y}}_t, \qquad \tilde{\sigma}_t^2(\mathbf{x}_{\ast}) = \max\left(0,   1 - \mathbf{k}_{\ast}^{\top}\mathbf{K}^{-1}\mathbf{k}_{\ast}\right).
# $$
#
# Selecting $\mathbf{x} _{t+1} = \arg\max_{\mathbf{x} _{\ast} \in \mathcal{G} _{1024}} \left[\tilde{\mu} _t(\mathbf{x} _{\ast}) + 1.96   \tilde{\sigma} _t(\mathbf{x} _{\ast})\right]$ balances exploring uncertain regions (high $\tilde{\sigma}_t$ ) against exploiting high-yield regions (high $\tilde{\mu}_t$ ).
# 3. Final risk-neutral recommendation ( $t = 40$ ): Once all $40$ noisy batches are complete, exploration bonus $1.96 \tilde{\sigma}_{40}$ is turned off and the plant locks in the pure posterior-mean maximizer $\mathbf{x} _{\text{rec}} = \arg\max_{\mathbf{x} _{\ast} \in \mathcal{G} _{1024} \cup \mathbf{X} _{1:40}} \tilde{\mu} _{40}(\mathbf{x} _{\ast})$ (avoiding picking an uncertain boundary corner).

# %%
CAND_POOL = sf_mod.sobol(1024, 5)


def run_gp_ucb_40(seed, sigma=1.1):
    rng = R(seed)
    # 12-run space-filling warm start in [0, 1]^5
    X_obs = sf_mod.maximin_lhs(12, 5, rng, n_iter=300)
    y_obs = np.array([catalytic_reactor_5d(LO_5D + row * (HI_5D - LO_5D), rng, sigma) for row in X_obs])
    ls = 0.38
    k_cand_self = 1.0

    # 28 sequential one-at-a-time GP-UCB acquisitions (runs 13..40)
    for _ in range(28):
        y_mean = float(y_obs.mean())
        y_std = max(float(y_obs.std()), 1.0)
        y_norm = (y_obs - y_mean) / y_std
        noise_var = max((sigma / y_std) ** 2, 1e-3)
        sq_oo = np.sum((X_obs[:, None, :] - X_obs[None, :, :]) ** 2, axis=2)
        K_inv = np.linalg.inv(np.exp(-0.5 * sq_oo / (ls**2)) + noise_var * np.eye(len(X_obs)))
        sq_co = np.sum((CAND_POOL[:, None, :] - X_obs[None, :, :]) ** 2, axis=2)
        K_co = np.exp(-0.5 * sq_co / (ls**2))
        mu_c = K_co @ (K_inv @ y_norm)
        var_c = np.maximum(0.0, k_cand_self - np.sum((K_co @ K_inv) * K_co, axis=1))
        x_next = CAND_POOL[int(np.argmax(mu_c + 1.96 * np.sqrt(var_c)))]
        y_next = catalytic_reactor_5d(LO_5D + x_next * (HI_5D - LO_5D), rng, sigma)
        X_obs = np.vstack([X_obs, x_next])
        y_obs = np.append(y_obs, y_next)

    # Final exploitation recommendation: posterior-mean maximizer across candidate pool + observed runs
    pool_all = np.vstack([CAND_POOL, X_obs])
    y_mean, y_std = float(y_obs.mean()), max(float(y_obs.std()), 1.0)
    noise_var = max((sigma / y_std) ** 2, 1e-3)
    K_inv = np.linalg.inv(np.exp(-0.5 * np.sum((X_obs[:, None, :] - X_obs[None, :, :]) ** 2, axis=2) / (ls**2)) + noise_var * np.eye(len(X_obs)))
    K_po = np.exp(-0.5 * np.sum((pool_all[:, None, :] - X_obs[None, :, :]) ** 2, axis=2) / (ls**2))
    x_rec01 = pool_all[int(np.argmax(K_po @ (K_inv @ ((y_obs - y_mean) / y_std))))]
    return catalytic_reactor_5d(LO_5D + x_rec01 * (HI_5D - LO_5D), None)


sigmas = (0.25, 1.10, 3.00)
doe_by_sig, bo_by_sig = {}, {}
for sg in sigmas:
    doe_by_sig[sg] = np.array([run_campaign_variant(6000 + k, budget=40, do_ascent=True, sigma=sg)["true_yield"] for k in range(20)])
    bo_by_sig[sg] = np.array([run_gp_ucb_40(6000 + k, sigma=sg) for k in range(20)])

assert doe_by_sig[0.25].mean() > 87.5 and bo_by_sig[0.25].mean() > 87.0, "Both methods must exceed 87% true yield at low noise"
assert doe_by_sig[3.00].mean() > 85.5, "Orthogonal staged RSM must remain > 85.5% mean yield even under heavy 3% batch noise"

table(
    [
        (sg, doe_by_sig[sg].mean(), doe_by_sig[sg].std(), bo_by_sig[sg].mean(), bo_by_sig[sg].std())
        for sg in sigmas
    ],
    ["batch noise sigma (%)", "Staged DOE mean (%)", "Staged DOE SD (%)", "5-D GP-UCB mean (%)", "5-D GP-UCB SD (%)"],
    "%.2f",
)

# 2-panel publication figure: (a) Campaign ablation comparison (40-run vs 28-run vs no-ascent); (b) Noise-regime crossover
fig, axes = figure(1, 2, width=8.5, height=3.7)

p30 = (np.arange(1, 31) - 0.5) / 30.0
axes[0].plot(np.sort(y_no_asc), p30, "^:", color=COLORS["crimson"], lw=1.6, label=f"No ascent, 40 runs ({y_no_asc.mean():.1f}%)")
axes[0].plot(np.sort(y28), p30, "s--", color=COLORS["cerulean"], lw=1.6, label=f"D-opt RSM, 28 runs ({y28.mean():.1f}%)")
axes[0].plot(np.sort(y40), p30, "o-", color=COLORS["indigo"], lw=1.9, label=f"Full 4-stage, 40 runs ({y40.mean():.1f}%)")
axes[0].axvline(88.60, color=COLORS["ink"], ls="--", lw=1.0, label="True peak (88.6%)")
axes[0].set_xlim(66.5, 89.6)
axes[0].set_ylim(0.0, 1.03)
axes[0].set_xlabel("True noise-free yield at recommendation (%)")
axes[0].set_ylabel("Empirical CDF (30 seeds)")
axes[0].legend(loc="center", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[0], "(a)", "Budget & steepest-ascent ablation")

x_pos = np.arange(len(sigmas))
doe_means = [doe_by_sig[sg].mean() for sg in sigmas]
doe_sds = [doe_by_sig[sg].std() for sg in sigmas]
bo_means = [bo_by_sig[sg].mean() for sg in sigmas]
bo_sds = [bo_by_sig[sg].std() for sg in sigmas]

axes[1].errorbar(x_pos - 0.08, doe_means, yerr=doe_sds, fmt="o-", color=COLORS["indigo"], lw=1.8, capsize=3.5, label="4-stage DOE/RSM (pruned 3-D)")
axes[1].errorbar(x_pos + 0.08, bo_means, yerr=bo_sds, fmt="s--", color=COLORS["coral"], lw=1.7, capsize=3.5, label="Sequential 5-D GP-UCB")
axes[1].axhline(88.60, color=COLORS["ink"], ls="--", lw=1.0, label="Global optimum (88.6%)")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels([f"$\\sigma = {sg:.2f}\\%$" for sg in sigmas])
axes[1].set_ylim(81.5, 89.6)
axes[1].set_xlabel("Reactor batch repeatability noise regime")
axes[1].set_ylabel("Achieved true yield (% $\\pm$ 1 SD)")
axes[1].legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[1], "(b)", "Staged DOE vs isotropic 5-D GP-UCB")

show_figure(fig, "sol19_budget_ablation_and_noise_regimes")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Inspecting the 3-row noise-regime table reveals an insightful crossover between classical DOE and isotropic GP-UCB:
#
# - Low and moderate noise ( $\sigma = 0.25\%$ and $\sigma = 1.10\%$ ): Pruned 3-D staged DOE/RSM achieves `88.51% +/- 0.04%` and `88.14% +/- 0.43%`, beating unpruned isotropic 5-D `GP-UCB` (`87.49% +/- 0.83%` and `87.39% +/- 0.76%`) by roughly $0.8\text{--}1.0\%$ while running in $4$ convenient weekly blocks rather than $29$ sequential reactor turnarounds. Just as we saw in Chapter 18, an *isotropic* 5-D RBF kernel wastes distance resolution along the two inert axes (`rpm`, `pH`), whereas Stage-1 screening prunes them cleanly to 3-D (upgrading `GP-UCB` to Automatic Relevance Determination length scales $\ell_1, \dots, \ell_5$ closes that gap, as shown in `engbayesopt` Chapter 16).
# - Heavy batch noise ( $\sigma = 3.00\%$ ): While staged DOE still averages `85.77%`, its seed-to-seed standard deviation widens to `+/- 2.55%`, whereas noise-regularized `GP-UCB` holds `86.97% +/- 0.81%`. Why? In our simple Stage-2 ascent loop, each step runs a *single* batch and halts as soon as $y_m < y_{m-1} - 0.5\%$; when single-batch noise is $\sigma = 3.00\%$, a random $-4\%$ assay dip on Step 2 or Step 3 occasionally halts steepest ascent early on the $81\text{--}83\%$ slope, whereas the GP posterior smooths $\tau_n^2 = (\sigma / s_y)^2$ jointly across all 40 observations without a brittle single-point stopping trigger. Under heavy assay noise, classical steepest ascent should either average duplicate ascent steps or require two consecutive drops before halting.
#
# ### Two-Panel Verification Figure Guide
#
# - Panel (a) (Tier 2 30-seed sequential ablation empirical CDFs): Displays the cumulative distribution of achieved true yield across 30 campaigns. Omitting Stage-2 steepest ascent (crimson dotted triangles) pins all 30 campaigns vertically at $70.0\%$; compressing the 40-run budget down to 28 runs via an 11-run D-optimal Stage-3 design (cerulean dashed squares, $87.5\%$ ) tracks within $0.6\%$ of the full 40-run rotatable CCD policy (solid indigo circles, $88.1\%$ ).
# - Panel (b) (Tier 2 noise-regime crossover): Plots 20-seed mean $\pm 1\text{ SD}$ error bars across $\sigma \in \{0.25\%, 1.10\%, 3.00\%\}$, showing pruned staged DOE/RSM hugging the $88.6\%$ dashed ceiling at $\sigma \le 1.10\%$ and crossing below sequential GP-UCB at $\sigma = 3.00\%$ due to single-batch ascent stopping jitter.
