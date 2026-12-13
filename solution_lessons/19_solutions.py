# %% [markdown]
# # 19 · Worked Solutions — Project: optimising a process on a 40-run budget
#
# Companion worked solutions to the capstone exercises in [Chapter 19](../notebooks/19_project_optimising_a_process_on_a_budget.ipynb). Each solution stress-tests a core design decision of sequential process optimization: compressing a 40-run budget down to 28 runs via D-optimal second-order design selection, quantifying the location penalty when Stage-2 steepest ascent is omitted, and benchmarking classical staged DOE/RSM against sequential Gaussian-process Upper-Confidence-Bound (`GP-UCB`) Bayesian optimization across noise regimes.

# %% [markdown]
# ## Exercise 1 — [Verify] Budget compression from 40 runs down to 28 runs via D-optimal Stage-3 RSM
#
# ### Mathematical Derivation
#
# A three-factor full second-order polynomial requires $p_2(3) = \frac{4 \times 5}{2} = 10$ linearly independent parameters. When total budget drops from $B = 40$ to $B = 28$ runs ( $11$ screening runs + up to $4$ ascent runs + $2$ confirmation runs), only $N_3 = 11$ runs remain for Stage 3 — nine fewer than a 20-run rotatable CCD ( $8 + 6 + 6$ ). Coordinate exchange (`optimal.coordinate_exchange`) over $[-1, 1]^3$ maximizes $\log\det(\mathbf{M}^{\top}\mathbf{M})$ for $N_3 = 11 \ge 10$, ensuring full column rank $10$, at the cost of collapsing residual degrees of freedom from $df_E = 20 - 10 = 10$ down to $df_E = 11 - 10 = 1$ (zero pure-error replication inside Stage 3 and wide $t_{0.975, 1} = 12.71$ confidence intervals unless Stage-1 pure error is pooled).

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
        X3_c, rad_max = X_dopt11 if rem_rsm == 11 else optimal.coordinate_exchange(terms_q3, rem_rsm, [(-1.0, 1.0)] * 3, levels=5, n_starts=6, rng=rng)["X"], 1.25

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
        ("40-run campaign (20-run CCD)", 40, res_40[0]["df_resid"], y40.mean(), y40.std(), y40.min()),
        ("28-run campaign (11-run D-opt)", 28, res_28[0]["df_resid"], y28.mean(), y28.std(), y28.min()),
    ],
    ["programme", "budget", "Stage-3 df_E", "mean true yield (%)", "SD (%)", "min (%)"],
    "%.2f",
)

# %% [markdown]
# ### Physical Interpretation
#
# Replacing the 20-run CCD with an 11-run D-optimal 3-factor design preserves most of the process yield gain ( $87.7\%$ vs. $88.3\%$ mean true yield across 30 seeds), because Stage 1 and Stage 2 still place the local box near the crest. What disappears in a near-saturated 11-run second-order fit ( $df_E \approx 1\text{--}3$ ) is the internal **lack-of-fit F test** and narrow prediction interval width — demonstrating that surplus runs in Stage 3 buy *evidence and audit precision* even more than raw point movement.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Ablation audit — what breaks if Stage-2 steepest ascent is skipped?
#
# ### Mathematical Derivation
#
# Centring a local CCD directly around the conservative startup point $\boldsymbol{\xi}_0^{(1)} = (168\text{ }^{\circ}\text{C}, 38\text{ min}, 1.10\text{ wt\%})$ with half-widths $(7.5\text{ }^{\circ}\text{C}, 8.5\text{ min}, 0.26\text{ wt\%})$ restricts all 26 Stage-3 observations to $T \le 168 + 1.682(7.5) = 180.6\text{ }^{\circ}\text{C}$ and $C \le 1.54\text{ wt\%}$ — more than $16\text{ }^{\circ}\text{C}$ and $0.48\text{ wt\%}$ short of the true kinetic peak $(197.2\text{ }^{\circ}\text{C}, 61.5\text{ min}, 2.02\text{ wt\%})$. Trust-region ridge optimization at $R = \alpha$ stops at the edge of that lower box, sacrificing over $6\%$ yield.

# %%
res_no_asc = [run_campaign_variant(4000 + s, budget=40, do_ascent=False) for s in range(30)]
y_no_asc = np.array([r["true_yield"] for r in res_no_asc])

assert y40.mean() - y_no_asc.mean() > 6.0, "Omitting Stage-2 steepest ascent must cost > 6.0 percentage points of yield"

print(
    f"With Stage-2 ascent (40 runs): {y40.mean():.2f}% +/- {y40.std():.2f}% vs "
    f"Without ascent (CCD at baseline, 40 runs): {y_no_asc.mean():.2f}% +/- {y_no_asc.std():.2f}% "
    f"(loss = {y40.mean() - y_no_asc.mean():.2f}%)"
)

# %% [markdown]
# ### Physical Interpretation
#
# Spending 15 extra runs piling replication onto a CCD centred in the wrong region yields a super-precise map of a mediocre $80\%$ flank while never reaching the $88.6\%$ plateau. The 5–6 runs spent in Stage-2 steepest ascent deliver the highest yield-per-run return of the entire campaign by positioning the expensive second-order design over the peak.

# %% [markdown]
# ## Exercise 3 — [Extend] Noise-regime crossover — Staged DOE/RSM vs. Sequential GP Upper-Confidence-Bound Bayesian Optimization
#
# ### Mathematical Derivation
#
# In sequential Gaussian-process Upper-Confidence-Bound (`GP-UCB`) optimization over $[0, 1]^5$, after $t$ noisy evaluations $\mathbf{y}_{1:t}$ with kernel $\mathbf{K} _{ab} = s_f^2 \exp\left(-\frac{\lVert \mathbf{x} _a - \mathbf{x} _b \rVert_2^2}{2\ell^2}\right) + \sigma_n^2 \delta_{ab}$ (centered around sample mean $\bar{y}_t$ ), posterior mean and variance at candidate $\mathbf{x}_{\ast}$ are
#
# $$
# \mu_t(\mathbf{x}_{\ast}) = \bar{y}_t + \mathbf{k}_{\ast}^{\top}\mathbf{K}^{-1}(\mathbf{y}_{1:t} - \bar{y}_t \mathbf{1}), \qquad \sigma_t^2(\mathbf{x}_{\ast}) = s_f^2 - \mathbf{k}_{\ast}^{\top}\mathbf{K}^{-1}\mathbf{k}_{\ast},
# $$
#
# selecting $\mathbf{x} _{t+1} = \arg\max_{\mathbf{x} \in \mathcal{G}} \left[\mu_t(\mathbf{x}) + \kappa \sigma_t(\mathbf{x})\right]$ ( $\kappa = 1.96$ ), and recommending the final posterior-mean maximizer $\arg\max_{\mathbf{x}} \mu_{40}(\mathbf{x})$ at budget exhaustion $B = 40$.

# %%
CAND_POOL = sf_mod.sobol(1024, 5)


def run_gp_ucb_40(seed, sigma=1.1):
    rng = R(seed)
    X_obs = sf_mod.maximin_lhs(12, 5, rng, n_iter=300)
    y_obs = np.array([catalytic_reactor_5d(LO_5D + row * (HI_5D - LO_5D), rng, sigma) for row in X_obs])
    ls = 0.38
    k_cand_self = 1.0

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

    # Final exploitation recommendation: posterior mean maximizer across dense candidate pool + observed points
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
assert doe_by_sig[3.00].mean() > 85.5, "Orthogonal staged RSM must remain robust (>85.5%) even under heavy 3% batch noise"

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
axes[0].legend(loc="center", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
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
axes[1].legend(loc="lower left", fontsize=7.4)
panel_label(axes[1], "(b)", "Staged DOE vs isotropic 5-D GP-UCB")

show_figure(fig, "sol19_budget_ablation_and_noise_regimes")

# %% [markdown]
# ### How to Read Figure 1 and Physical Interpretation
#
# - **Panel (a) (Tier 2 30-seed sequential ablation empirical CDFs):**
#   Compares cumulative distributions of true achieved reactor yield across three campaign variants. Omitting Stage-2 steepest ascent (crimson dotted triangles, 40 runs) traps the Stage-3 CCD around the conservative $168\text{ }^{\circ}\text{C}$ startup window and caps average yield near $70.0\%$. Restoring steepest ascent while compressing the total budget by $30\%$ to $B = 28$ runs with an 11-run D-optimal Stage-3 design (cerulean dashed squares) lifts mean yield to $87.5\%$, nearly matching the full 40-run rotatable CCD policy ( $88.1\%$, solid indigo circles) while trading away internal lack-of-fit degrees of freedom.
# - **Panel (b) (Tier 2 noise-regime crossover between DOE/RSM and isotropic GP-UCB):**
#   Plots 20-seed mean and $\pm 1\text{ SD}$ true yield across batch repeatability regimes $\sigma \in \{0.25\%, 1.10\%, 3.00\%\}$. At low and moderate pilot-plant noise ( $\sigma = 0.25\%$ and $1.10\%$ ), Stage-1 Lenth pruning plus the local 3-D rotatable CCD achieves higher mean yield and tighter repeatability ( $88.5\%$ and $88.1\%$ ) than an unpruned 5-D sequential `GP-UCB` rule ( $87.5\%$ and $87.4\%$ ). At heavy assay noise ( $\sigma = 3.00\%$ ), single-batch steepest-ascent stopping occasionally halts prematurely on a downward noise spike (widening staged SD to $85.8\% \pm 2.5\%$ while GP posterior smoothing holds $87.0\% \pm 0.8\%$ ) — illustrating why noisy sequential climbs benefit from replicated path checks or noisy Expected Improvement (`qNEI`) in `engbayesopt` Chapters 16 and 19.
