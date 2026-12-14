# %% [markdown]
# # 06 · Worked Solutions — Centre Points and Steepest Ascent
#
# Companion self-study worked solutions for [Chapter 06 — Centre Points, Curvature Testing, and the Path of Steepest Ascent](../notebooks/06_centre_points_and_steepest_ascent.ipynb). Each exercise builds from the engineering motivation and analytical derivation through annotated Python verification (`assert` statements) to a clear walkthrough of the printed tables and two-panel diagnostic figure.

# %% [markdown]
# ## Exercise 1 — [Verify] From-Scratch Steepest Ascent and Step-Point Replication
#
# ### Problem Goal and Engineering Strategy
#
# Along a noisy steepest-ascent trajectory, taking small cautious steps ( such as $s = 0.5$ coded units ) protects the plant against sudden excursions, yet makes each single-step deterministic yield gain $\Delta\mu_m$ comparable to batch-to-batch measurement noise $\sigma$. Under the standard single-decrease stopping rule ( stop at the first station $m \ge 2$ where observed yield drops below station $m - 1$ ), random noise can halt the climb prematurely well below the summit. Our goal is to verify our from-scratch steepest-ascent coordinate generator against `sq.steepest_ascent_path`, and then quantify across $200$ Monte Carlo climbs on `models.hill_process` how averaging $r \in \{1, 2, 3\}$ independent replicate batches at each path station trades experimental run budget against terminal yield and trial-to-trial reproducibility.
#
# ### Step-by-Step Mathematical Derivation
#
# Given a fitted first-order slope vector $\hat{\mathbf{b}} = (\hat{b} _1, \dots, \hat{b} _k)^\top$, normalizing the gradient so that the dominant factor $j^{\ast} = \arg\max_j \lvert \hat{b} _j \rvert$ advances by $s > 0$ coded units per station places station $m$ at:
#
# $$
# \mathbf{x}_m = m \Delta \mathbf{x}, \qquad \Delta \mathbf{x} = s \frac{\hat{\mathbf{b}}}{\lvert \hat{b}_{j^{\ast}} \rvert}, \qquad m = 0, 1, \dots, M. \tag{S6.1}
# $$
#
# Suppose each visited path station $\mathbf{x} _m$ is evaluated with $r$ independent replicate batches whose sample mean is $\bar{y} _m = r^{-1}\sum_{l=1}^r y_{m,l}$, where $y_{m,l} \sim \mathcal{N}(\mu(\mathbf{x} _m), \sigma^2)$. Then $\operatorname{Var}(\bar{y} _m) = \sigma^2 / r$, and the difference between two consecutive station averages obeys $\bar{y} _m - \bar{y} _{m-1} \sim \mathcal{N}(\Delta\mu_m, 2\sigma^2 / r)$, where $\Delta\mu_m = \mu(\mathbf{x} _m) - \mu(\mathbf{x} _{m-1})$. On an uphill segment ( $\Delta\mu_m > 0$ ), the single-step false-stop probability is:
#
# $$
# \mathbb{P}(\bar{y}_m < \bar{y}_{m-1}) = \Phi\left(-\frac{\Delta\mu_m}{\sigma\sqrt{2 / r}}\right) = \Phi\left(-\sqrt{r} \frac{\Delta\mu_m}{\sqrt{2}\sigma}\right),
# $$
#
# which decays rapidly as $\sqrt{r}$ multiplies the signal-to-noise ratio. If a climb evaluates $M_{\mathrm{stop}}$ path stations ( $m = 0, 1, \dots, M_{\mathrm{stop}} - 1$, including the confirmation dip at termination ), it consumes $N_{\mathrm{path}} = r M_{\mathrm{stop}}$ **path confirmation runs** ( plus the fixed $4$ corner runs—or $8$ runs with $4$ center points—of the initial Stage-1 $2^2$ factorial that estimated $\hat{\mathbf{b}}$ ).

# %%
from engdoe import factorial as fa, linmod, models, rsm, sequential as sq


def steepest_ascent_mine(coef, step: float = 1.0, n_steps: int = 10) -> np.ndarray:
    """Generate coded steepest-ascent stations stepping `step` units in argmax |b_j|."""
    b = np.asarray(coef, dtype=float)
    j_star = int(np.argmax(np.abs(b)))
    dx = (b / abs(b[j_star])) * float(step)
    return np.array([m * dx for m in range(n_steps + 1)])


# 1. Verify exact agreement with sq.steepest_ascent_path on a 3D slope vector
b_test = np.array([2.4, -1.6, 0.8])
assert np.allclose(steepest_ascent_mine(b_test, 0.75, 6), sq.steepest_ascent_path(b_test, 0.75, 6), atol=1e-14)

# 2. Estimate initial Stage-1 slopes at z0 = (-1.5, +1.5) with local half-width 0.5
z0, half0 = np.array([-1.5, 1.5]), 0.5
X2 = fa.full_factorial(2).astype(float)
fit_base = linmod.fit(np.column_stack([np.ones(4), X2]), np.array([models.hill_process(z0 + half0 * x, R(0)) for x in X2]))
b_hat0 = fit_base["coef"][1:]


def climb_replicated(step: float, reps: int, seed: int) -> tuple[float, int]:
    """Simulate one noisy ascent with `reps` batches per station; return (true_yield, path_runs)."""
    g = R(seed)
    path = steepest_ascent_mine(b_hat0, step=step, n_steps=16)
    means = []
    for idx, p in enumerate(path):
        means.append(float(np.mean([models.hill_process(z0 + half0 * p, g) for _ in range(reps)])))
        if idx >= 2 and means[-1] < means[-2]:
            break
    best_idx = int(np.argmax(means))
    return models.hill_process(z0 + half0 * path[best_idx], None), len(means) * reps


rep_rows = []
for reps in (1, 2, 3):
    sim = np.array([climb_replicated(0.5, reps, 100 + k) for k in range(200)])
    rep_rows.append((reps, float(sim[:, 0].mean()), float(sim[:, 0].std()), float(sim[:, 1].mean())))

assert rep_rows[1][1] >= rep_rows[0][1] + 0.5, "2 replicates per step must lift mean true yield by >= 0.5 wt%"
assert rep_rows[1][2] < 0.70 * rep_rows[0][2], "2 replicates per step must cut yield SD by > 30%"
table(rep_rows, ["Replicates r", "Mean achieved yield [wt%]", "Yield SD [wt%]", "Mean total runs (path)"], fmt="%.2f")

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Notice first what the `Mean total runs (path)` column counts: `len(means) * reps` tallies the **path confirmation batches** executed along the ascent ray ( stations $m = 0, 1, \dots$ until the first dip ), excluding the fixed initial $2^2$ factorial startup ( add $+4$ runs for an unaugmented $2^2$ startup or $+8$ runs for a $2^2 + 4$ center-point startup to obtain grand-total campaign runs ). At $r = 1$ single batch per station, climbers average `13.06` path batches and reach `82.88 wt%` true yield, but early noise dips leave a wide trial-to-trial standard deviation of `1.64 wt%`. Duplicating each path station ( $r = 2$, averaging `27.44` path batches, i.e., `13.72` stations visited ) raises mean achieved yield by $+0.65\ \mathrm{wt\%}$ to `83.53 wt%` while cutting yield SD by *34%* down to `1.08 wt%`. Triplicating ( $r = 3$, `42.10` path batches ) trims SD to `0.47 wt%` for only $+0.23\ \mathrm{wt\%}$ extra mean yield—showing that once you reach the $83.5\ \mathrm{wt\%}$ plateau, $15$ extra batches are far better spent fitting a second-order CCD than triplicating a straight ray. Notice also an operational compromise used frequently in chemical plants: run $r = 1$ single batch per station while slopes are huge (`m = 1..4`), and replicate only when an apparent decrease $y_m < y_{m-1}$ occurs to confirm whether the dip is genuine ridge rollover or measurement noise.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Step-Size Bias-Variance Trade-Off from a Remote Flank
#
# ### Problem Goal and Engineering Strategy
#
# In Chapter 06 Section 4, we noticed that $s = 2.00$ scored artificially well when climbing along one lucky fixed reference vector `b_ref`. What happens in realistic campaigns when we start **far down a twisted flank** at $\mathbf{z} _0 = (-2.5, +2.5)$ ( over $12$ local coded units away from $\mathbf{z} _{\mathrm{opt}} = (+2.3, -1.1)$ ) and *re-estimate the initial four-run factorial gradient under fresh random measurement noise on every trial*? Our goal is to benchmark step sizes $s \in \{0.25, 0.50, 1.00, 2.00\}$ across $150$ full end-to-end startups (`sq.climb`, `max_steps=30`) to reveal the true step-size bias-variance trade-off.
#
# ### Step-by-Step Mathematical Derivation
#
# From $\mathbf{z} _0 = (-2.5, +2.5)$ with half-width $0.5$, each trial first executes 4 noisy $2^2$ corner runs to estimate $\hat{\mathbf{b}} = \mathbf{b} + \boldsymbol{\eta}$, introducing random angular pointing error $\delta\theta$, and then steps outward at increment $s$ along $\hat{\mathbf{b}}$:
#
# - **Small-step noise vulnerability** ( $s = 0.25$ ): Covering $12$ coded units requires $\sim 24$ to $30$ steps. Even if each individual step has a small $4\%$ to $8\%$ chance of a negative noise fluctuation $\xi_m = \varepsilon_m - \varepsilon_{m-1} < -\Delta\mu_m(s)$, surviving $25$ consecutive coin flips without a single dip has probability $(1 - p_{\mathrm{dip}})^{25} \ll 1$, causing frequent premature stalls down on the hillside.
# - **Large-step discretization overshoot** ( $s = 2.00$ ): Each step leaps $2.0$ local coded units ( $1.0$ full global unit ). When angular error $\delta\theta$ plus off-axis interaction twist makes the ray skim across a narrow ridge crest of half-width $\sim 1$ global unit, a coarse lattice spacing of $s = 2.00$ straddles the ridge peak—landing one station well short of the crest and the next station well past it (*discretization bias*).
# - **Balanced unit step** ( $s = 1.00$ ): Advances right to the tested perimeter of the $2^2$ box on step 1, keeping per-step signal $\Delta\mu_m(1.0) \gg \sqrt{2}\sigma$ while sampling the ridge crest twice as finely as $s = 2.00$.

# %%
z_far = np.array([-2.5, 2.5])
step_choices = [0.25, 0.50, 1.00, 2.00]
far_rows = []
dist_curves = {}

for s_val in step_choices:
    outcomes = []
    for trial in range(150):
        gt = R(2000 + trial)
        # Stage 1: Fresh noisy 2^2 factorial (4 runs) estimating local slopes each trial
        y_init = np.array([models.hill_process(z_far + half0 * x, gt) for x in X2])
        b_init = linmod.fit(np.column_stack([np.ones(4), X2]), y_init)["coef"][1:]
        # Stage 2: Sequential single-decrease climb from z_far along noisy b_init
        cl = sq.climb(lambda x, rng: models.hill_process(z_far + half0 * x, rng), b_init, step=s_val, max_steps=30, rng=gt)
        outcomes.append((models.hill_process(z_far + half0 * cl["best"], None), len(cl["responses"])))
    arr = np.array(outcomes)
    dist_curves[s_val] = arr[:, 0]
    far_rows.append((s_val, float(arr[:, 0].mean()), float(arr[:, 0].std()), float(arr[:, 1].mean())))

means_by_step = {row[0]: row[1] for row in far_rows}
assert means_by_step[1.00] > means_by_step[0.25], "s = 1.00 must beat premature-stopping s = 0.25"
assert means_by_step[1.00] > means_by_step[2.00], "s = 1.00 must beat coarse-overshooting s = 2.00"

table(far_rows, ["Step s [coded]", "Mean final yield [wt%]", "Yield SD [wt%]", "Mean climb runs (excl. 2^2)"], fmt="%.2f")

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Compare the four rows of this realistic re-estimated-gradient study against Chapter 06's fixed-ray table:
# - At `s = 0.25`, climbers spend an average of `25.05` path runs ( `29.05` total including the 4-run $2^2$ ) yet stall at a poor mean yield of `74.74 wt%` with huge dispersion (`SD = 7.06 wt%`).
# - At `s = 0.50`, mean yield jumps to `82.51 wt%` (`SD = 1.56 wt%`) in `17.59` path runs.
# - **`s = 1.00` achieves the global optimum across step sizes:** highest mean true yield (`83.25 wt%`), *tightest reproducibility (`SD = 0.64 wt%`)*, and only `10.41` path runs ( `14.41` total runs including the initial $2^2$ ).
# - Pushing to `s = 2.00` cuts path runs to `6.09` ( `10.09` total including the $2^2$ ), but coarse discretization overshoot across the angled ridge drops mean yield back down to `83.14 wt%` and widens `SD` by $27\%$ to `0.81 wt%`, while risking oversized temperature or residence-time steps into unexplored plant territory.

# %% [markdown]
# ## Exercise 3 — [Extend] Silent Center-Point Cancellation on a Balanced Saddle
#
# ### Problem Goal and Engineering Strategy
#
# Equation (6.3) proved that the center-point curvature contrast $\bar{y} _F - \bar{y} _C$ estimates only the **sum** ( trace ) $\sum_{j=1}^k \beta_{jj}$. Unlike `models.viscosity_surface` ( whose pure quadratics $-6 + 4 - 2 = -4 \neq 0$ leave a nonzero net trace ), a *balanced saddle* $y_{\mathrm{bal}}(\mathbf{x}) = 100 + 4x_1 - 3x_2 + 5x_1^2 - 5x_2^2 + \varepsilon$ ( $\sigma = 0.8$ ) curves strongly upward along $x_1$ and equally strongly downward along $x_2$. Our goal is to verify across $200$ Monte Carlo trials that a 9-run $2^2 + 5$ center-point design (`4` corners + `5` centers) is *statistically blind* to $\pm 5$ saddle curvature, whereas appending just `4` axial star runs at $\alpha = \sqrt{2}$ (`13` total CCD runs) detects both $\beta_{11}$ and $\beta_{22}$ with $> 99\%$ power.
#
# ### Step-by-Step Mathematical Derivation
#
# On $y_{\mathrm{bal}}(\mathbf{x})$, evaluate $\mathbb{E}[\bar{y} _F]$ across the four $(\pm 1, \pm 1)$ corners and $\mathbb{E}[\bar{y} _C]$ at $(0, 0)$:
#
# $$
# \mathbb{E}[\bar{y}_F - \bar{y}_C] = \beta_{11} + \beta_{22} = (+5.0) + (-5.0) = 0.0. \tag{S6.2}
# $$
#
# Because the expected numerator difference is identically zero, $F_{\mathrm{curv}} = SS_{\mathrm{curv}} / s_{\mathrm{pure}}^2$ follows an exact **central** $F_{1, 4}$ null distribution: at nominal significance level $\alpha = 0.05$, it rejects planarity only $5\%$ of the time ( pure Type I false-alarm rate ) even if we multiplied the $\pm 5$ saddle curvatures by a hundred. Once we append the 4 axial runs $(\pm\sqrt{2}, 0)$ and $(0, \pm\sqrt{2})$ to complete the 13-run rotatable CCD, columns $x_1^2$ and $x_2^2$ separate cleanly with $\mathrm{SE}(\hat{\beta} _{jj}) \approx \sigma / \sqrt{6.33} \approx 0.318$, giving individual t-ratios $\lvert \beta_{jj} \rvert / \mathrm{SE} \approx 5.0 / 0.318 \approx 15.7$ on $7$ residual df—driving joint detection power virtually to $1.000$.

# %%
def balanced_saddle(x, rng=None, sigma: float = 0.8) -> float:
    """Evaluate balanced hyperbolic saddle with beta_11 = +5, beta_22 = -5 (zero trace)."""
    mu = 100.0 + 4.0 * x[0] - 3.0 * x[1] + 5.0 * (x[0] ** 2) - 5.0 * (x[1] ** 2)
    return float(mu + (rng.normal(0.0, sigma) if rng is not None else 0.0))


X_ccd2 = rsm.central_composite(2, "rotatable", 5)["X"]
reject_center, reject_ccd = 0, 0
b11_est, b22_est = [], []

for trial in range(200):
    gt = R(4000 + trial)
    y_all = np.array([balanced_saddle(x, gt) for x in X_ccd2])
    # 9-run Stage-1 subset: 4 factorial corners (rows 0..3) + 5 center runs (rows 8..12)
    yf_s, yc_s = y_all[:4], y_all[8:]
    cv_s = fa.curvature_test(X_ccd2[:4], yf_s, yc_s)
    if cv_s["p"] < 0.05:
        reject_center += 1
    # Full 13-run CCD: adds the 4 axial star runs (rows 4..7)
    fit_ccd = rsm.second_order_fit(X_ccd2, y_all, ["x1", "x2"])
    b11_est.append(fit_ccd["coef"][4])
    b22_est.append(fit_ccd["coef"][5])
    if fit_ccd["p"][4] < 0.05 and fit_ccd["p"][5] < 0.05:
        reject_ccd += 1

rate_center = reject_center / 200.0
rate_ccd = reject_ccd / 200.0
assert rate_center < 0.09, f"Balanced saddle center test must stay near nominal alpha=0.05, got {rate_center:.3f}"
assert rate_ccd > 0.99, f"Axial CCD augmentation must detect +/-5 curvature with power > 0.99, got {rate_ccd:.3f}"

print(
    f"Empirical detection rate at alpha = 0.05: "
    f"9-run (2^2 + 5 center) test = {rate_center:.3f}, 13-run rotatable CCD = {rate_ccd:.3f}"
)

fig, axes = figure(1, 2, width=7.8, height=3.4)

ax0 = axes[0]
means_f = [r[1] for r in far_rows]
sds_f = [r[2] for r in far_rows]
ax0.errorbar(
    step_choices,
    means_f,
    yerr=sds_f,
    fmt="o-",
    color=COLORS["cobalt"],
    ecolor=COLORS["cerulean"],
    capsize=3.5,
    lw=1.7,
    label=r"Mean $\pm 1$ SD (150 climbs)",
)
ax0.axhline(85.0, ls="--", color=COLORS["crimson"], lw=1.1, label="Global maximum (85 wt%)")
ax0.set_xlabel(r"Step size $s$ (coded units)")
ax0.set_ylabel("Final true yield (wt%)")
ax0.set_ylim(58.0, 88.5)
ax0.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax0, "(a)", "Remote-flank step-size trade-off")

ax1 = axes[1]
ax1.scatter(b11_est, b22_est, color=COLORS["plum"], s=18, alpha=0.65, label=r"CCD $(\hat{\beta}_{11}, \hat{\beta}_{22})$ estimates")
ax1.scatter([5.0], [-5.0], marker="*", s=110, color=COLORS["crimson"], zorder=5, label=r"True $(+5, -5)$ saddle")
b_lim = np.linspace(3.5, 6.5, 40)
ax1.plot(b_lim, -b_lim, "--", color=COLORS["muted"], lw=1.2, label=r"Blind locus $\beta_{11} + \beta_{22} = 0$")
ax1.set_xlabel(r"Estimated quadratic $\hat{\beta}_{11}$ (response units)")
ax1.set_ylabel(r"Estimated quadratic $\hat{\beta}_{22}$ (response units)")
ax1.set_ylim(-6.4, -3.1)
ax1.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax1, "(b)", "Balanced saddle blind to center test")

show_figure(fig, "sol06_ascent_and_saddle_diagnostics")

# %% [markdown]
# ### Walkthrough of Printed Results and Two-Panel Figure Guide
#
# - **Saddle detection output:** Across 200 independent Monte Carlo campaigns, the 9-run $2^2 + 5$ center-point test ( `4` factorial corners + `5` center replicates ) flags curvature at an empirical rate right around nominal Type I error (`0.04`–`0.06`), completely missing $\beta_{11} = +5$ and $\beta_{22} = -5$. Appending just 4 axial star runs ( raising total campaign size from `9` to `13` runs ) lifts joint detection power to `1.000` ( $200 / 200$ trials ).
# - **Figure Panel (a) (`sol06_ascent_and_saddle_diagnostics`, left):** Visualizes Exercise 2's step-size bias-variance curve from the remote flank $\mathbf{z} _0 = (-2.5, +2.5)$. Error bars ( $\pm 1\ \mathrm{SD}$ ) show why `s = 0.25` fails severely via early noise termination (`74.74 ± 7.06 wt%`), while `s = 1.00` peaks in mean yield (`83.25 wt%`) with the narrowest error bar before `s = 2.00` dips slightly (`83.14 wt%`) from coarse ridge-overshoot discretization.
# - **Figure Panel (b) (`sol06_ascent_and_saddle_diagnostics`, right):** Plots all 200 CCD estimates $(\hat{\beta} _{11}, \hat{\beta} _{22})$ tightly clustered around the crimson star $(+5.0, -5.0)$ directly on top of the dashed diagonal blind line $\beta_{11} + \beta_{22} = 0$ —showing geometrically why center runs alone cannot clear a saddle pass and why axial star runs are indispensable once first-order gradients flatten. In multi-reaction catalysis and polymer extrusion, opposing curvatures arise routinely whenever one factor approaches conversion saturation ( $\beta_{11} < 0$ ) while a second factor accelerates thermal side-reactions or shear structuring ( $\beta_{22} > 0$ ).
