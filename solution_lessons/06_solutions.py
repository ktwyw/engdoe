# %% [markdown]
# # 06 · Worked Solutions: Centre Points and Steepest Ascent
#
# Companion worked solutions for [Chapter 06 — Centre Points, Curvature Testing, and the Path of Steepest Ascent](../notebooks/06_centre_points_and_steepest_ascent.ipynb). Each solution derives the mathematical condition, verifies computations via explicit `assert` checks, and interprets the operational engineering trade-off.

# %% [markdown]
# ## Exercise 1 — [Verify] From-Scratch Steepest Ascent and Step-Point Replication
#
# ### Mathematical Derivation
#
# For a fitted first-order slope vector $\hat{\mathbf{b}} = (\hat{b} _1, \dots, \hat{b} _k)^\top$, moving along the gradient direction normalized to a step of $s > 0$ coded units in the dominant coordinate $j^{\ast} = \arg\max_j \lvert \hat{b} _j \rvert$ places station index $m$ along the ray at:
#
# $$
# \mathbf{x}_m = m \Delta \mathbf{x}, \quad \Delta \mathbf{x} = s\frac{\hat{\mathbf{b}}}{\lvert \hat{b}_{j^{\ast}} \rvert}, \quad m = 0, 1, \dots, M. \tag{S6.1}
# $$
#
# When each station $\mathbf{x} _m$ is replicated $r$ times independently, the sample mean $\bar{y} _m = r^{-1}\sum_{l=1}^r y_{m,l}$ has variance $\sigma^2 / r$. Consequently, the consecutive step difference $\bar{y} _m - \bar{y} _{m-1}$ has standard deviation $\sigma\sqrt{2 / r}$, raising the local signal-to-noise ratio by $\sqrt{r}$. Under the single-decrease rule ( halt at the first $m \ge 2$ where $\bar{y} _m < \bar{y} _{m-1}$ ), a true deterministic step gain $\Delta\mu_m > 0$ suffers false-stop probability $\Phi(-\Delta\mu_m / [\sigma\sqrt{2/r}])$, which drops exponentially with $r$.

# %%
from engdoe import factorial as fa, linmod, models, rsm, sequential as sq


def steepest_ascent_mine(coef, step: float = 1.0, n_steps: int = 10) -> np.ndarray:
    b = np.asarray(coef, dtype=float)
    j_star = int(np.argmax(np.abs(b)))
    dx = (b / abs(b[j_star])) * float(step)
    return np.array([m * dx for m in range(n_steps + 1)])


b_test = np.array([2.4, -1.6, 0.8])
assert np.allclose(steepest_ascent_mine(b_test, 0.75, 6), sq.steepest_ascent_path(b_test, 0.75, 6), atol=1e-14)

z0, half0 = np.array([-1.5, 1.5]), 0.5
X2 = fa.full_factorial(2).astype(float)
fit_base = linmod.fit(np.column_stack([np.ones(4), X2]), np.array([models.hill_process(z0 + half0 * x, R(0)) for x in X2]))
b_hat0 = fit_base["coef"][1:]


def climb_replicated(step: float, reps: int, seed: int) -> tuple[float, int]:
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
table(rep_rows, ["Replicates r", "Mean achieved yield [wt%]", "Yield SD [wt%]", "Mean total runs"], fmt="%.2f")

# %% [markdown]
# ### Physical Interpretation
#
# Doubling to $r = 2$ replicates per path point lifts mean true reactor yield at termination from $82.88\ \mathrm{wt\%}$ to $83.53\ \mathrm{wt\%}$ while cutting trial-to-trial dispersion by $34\%$ ( from $1.64$ to $1.08\ \mathrm{wt\%}$ ), at a cost of about $14$ additional runs. Spending $r = 3$ cuts dispersion further to $0.47\ \mathrm{wt\%}$ at $42.1$ runs; once near the $83\ \mathrm{wt\%}$ plateau, remaining runs are far better invested in axial second-order points than in triplicating first-order transit steps.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Step-Size Bias-Variance Trade-Off from a Remote Flank
#
# ### Mathematical Derivation
#
# Starting far from the summit at $\mathbf{z} _0 = (-2.5, +2.5)$ ( Euclidean distance $\lVert \mathbf{z} _{\mathrm{opt}} - \mathbf{z} _0 \rVert_2 \approx 6.0\ \text{global units} = 12\ \text{local coded units}$ ), each noisy $2^2$ factorial estimates $\hat{\mathbf{b}} = \mathbf{b} + \boldsymbol{\eta}$ with angular error $\delta\theta$, and each climb step $s$ tests $y_m - y_{m-1} = \Delta\mu_m(s) + \xi_m$ where $\xi_m \sim \mathcal{N}(0, 2\sigma^2)$. Small $s = 0.25$ suffers low per-step signal $\Delta\mu_m(s) / (\sqrt{2}\sigma)$, causing cumulative false-stop probability $1 - \prod_m \Phi(\Delta\mu_m / \sqrt{2}\sigma)$ to approach unity well before the ridge. Conversely, large $s = 2.00$ discretizes the ray coarsely, stepping past the narrow ridge maximum.

# %%
z_far = np.array([-2.5, 2.5])
step_choices = [0.25, 0.50, 1.00, 2.00]
far_rows = []
dist_curves = {}

for s_val in step_choices:
    outcomes = []
    for trial in range(150):
        gt = R(2000 + trial)
        y_init = np.array([models.hill_process(z_far + half0 * x, gt) for x in X2])
        b_init = linmod.fit(np.column_stack([np.ones(4), X2]), y_init)["coef"][1:]
        cl = sq.climb(lambda x, rng: models.hill_process(z_far + half0 * x, rng), b_init, step=s_val, max_steps=30, rng=gt)
        outcomes.append((models.hill_process(z_far + half0 * cl["best"], None), len(cl["responses"])))
    arr = np.array(outcomes)
    dist_curves[s_val] = arr[:, 0]
    far_rows.append((s_val, float(arr[:, 0].mean()), float(arr[:, 0].std()), float(arr[:, 1].mean())))

means_by_step = {row[0]: row[1] for row in far_rows}
assert means_by_step[1.00] > means_by_step[0.25], "s = 1.00 must beat premature-stopping s = 0.25"
assert means_by_step[1.00] > means_by_step[2.00], "s = 1.00 must beat coarse-overshooting s = 2.00"

table(far_rows, ["Step s [coded]", "Mean final yield [wt%]", "Yield SD [wt%]", "Mean climb runs"], fmt="%.2f")

# %% [markdown]
# ### Physical Interpretation
#
# An intermediate step of $s = 1.00$ coded unit ( advancing precisely to the boundary of the initial $2^2$ box on step 1 ) balances noise immunity against discretization overshoot, reaching the highest mean yield in roughly $8$ to $10$ exploratory evaluations. Notice how starting at $\mathbf{z} _0 = (-2.5, +2.5)$ amplifies both failure modes compared with starting closer to the ridge: $s = 0.25$ requires roughly $24$ small increments to reach the summit and almost inevitably encounters a random negative fluctuation along the transit, whereas $s = 2.00$ leaps $1.0$ global unit per step and frequently straddles the summit peak by a full unit on either side.

# %% [markdown]
# ## Exercise 3 — [Extend] Silent Center-Point Cancellation on a Balanced Saddle
#
# ### Mathematical Derivation
#
# On the balanced saddle $y_{\mathrm{bal}}(\mathbf{x}) = 100 + 4x_1 - 3x_2 + 5x_1^2 - 5x_2^2 + \varepsilon$ ( $\sigma = 0.8$ ), the individual pure-quadratic curvatures are large ( $\beta_{11} = +5.0$, $\beta_{22} = -5.0$ ), yet their trace vanishes identically:
#
# $$
# \mathbb{E}[\bar{y}_F - \bar{y}_C] = \beta_{11} + \beta_{22} = 5.0 - 5.0 = 0.0. \tag{S6.2}
# $$
#
# Consequently, $F_{\mathrm{curv}} = SS_{\mathrm{curv}} / s_{\mathrm{pure}}^2$ follows a central $F_{1, 4}$ null distribution and rejects at rate $\alpha = 0.05$ regardless of how strongly the saddle bends. Augmenting the $2^2 + 5$ center runs with 4 axial points $( \pm\sqrt{2}, 0 )$ and $( 0, \pm\sqrt{2} )$ forms a 13-run rotatable CCD that estimates $\hat{\beta} _{11}$ and $\hat{\beta} _{22}$ separately with standard error $\sigma / \sqrt{8} \approx 0.283$, yielding noncentrality $|t| \approx 5.0 / 0.283 \approx 17.7$ and near-unit detection power.

# %%
def balanced_saddle(x, rng=None, sigma: float = 0.8) -> float:
    mu = 100.0 + 4.0 * x[0] - 3.0 * x[1] + 5.0 * (x[0] ** 2) - 5.0 * (x[1] ** 2)
    return float(mu + (rng.normal(0.0, sigma) if rng is not None else 0.0))


X_ccd2 = rsm.central_composite(2, "rotatable", 5)["X"]
reject_center, reject_ccd = 0, 0
pvals_center, b11_est, b22_est = [], [], []

for trial in range(200):
    gt = R(4000 + trial)
    y_all = np.array([balanced_saddle(x, gt) for x in X_ccd2])
    yf_s, yc_s = y_all[:4], y_all[8:]
    cv_s = fa.curvature_test(X_ccd2[:4], yf_s, yc_s)
    pvals_center.append(cv_s["p"])
    if cv_s["p"] < 0.05:
        reject_center += 1
    fit_ccd = rsm.second_order_fit(X_ccd2, y_all, ["x1", "x2"])
    b11_est.append(fit_ccd["coef"][4])
    b22_est.append(fit_ccd["coef"][5])
    if fit_ccd["p"][4] < 0.05 and fit_ccd["p"][5] < 0.05:
        reject_ccd += 1

rate_center = reject_center / 200.0
rate_ccd = reject_ccd / 200.0
assert rate_center < 0.09, f"Balanced saddle center test must stay near nominal alpha=0.05, got {rate_center:.3f}"
assert rate_ccd > 0.99, f"Axial CCD augmentation must detect +/-5 curvature with power > 0.99, got {rate_ccd:.3f}"

print(f"Empirical detection rate at alpha = 0.05: center-point test = {rate_center:.3f}, rotatable CCD = {rate_ccd:.3f}")

fig, axes = figure(1, 2, width=7.6, height=3.3)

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
    label="Mean +- 1 SD (150 climbs)",
)
ax0.axhline(85.0, ls="--", color=COLORS["crimson"], lw=1.1, label="Global maximum (85 wt%)")
ax0.set_xlabel("Step size s [coded units]")
ax0.set_ylabel("Final true yield [wt%]")
ax0.set_ylim(58.0, 88.5)
ax0.legend(loc="lower right", fontsize=7.8)
panel_label(ax0, "(a)", "Remote-flank step-size trade-off")

ax1 = axes[1]
ax1.scatter(b11_est, b22_est, color=COLORS["plum"], s=18, alpha=0.65, label="CCD (b11, b22) estimates")
ax1.scatter([5.0], [-5.0], marker="*", s=110, color=COLORS["crimson"], zorder=5, label="True (+5, -5) saddle")
b_lim = np.linspace(3.5, 6.5, 40)
ax1.plot(b_lim, -b_lim, "--", color=COLORS["muted"], lw=1.2, label="Zero-trace blind line b11 + b22 = 0")
ax1.set_xlabel("Estimated quadratic b11 [response units]")
ax1.set_ylabel("Estimated quadratic b22 [response units]")
ax1.legend(loc="upper right", fontsize=7.5)
panel_label(ax1, "(b)", "Balanced saddle blind to center test")

show_figure(fig, "sol06_ascent_and_saddle_diagnostics")

# %% [markdown]
# ### Physical Interpretation
#
# In Panel (b), all 200 simulated realizations cluster tightly around $(\hat{\beta} _{11}, \hat{\beta} _{22}) = (+5.0, -5.0)$ directly along the dashed blind locus $\beta_{11} + \beta_{22} = 0$, where the single-degree-of-freedom center-point test has only $5\%$ nominal Type I size while the 4 axial runs resolve both opposing curvatures with unit power. In chemical and polymer processing, opposing pure-quadratic curvatures arise whenever one variable accelerates conversion toward an asymptote ( $\beta_{11} < 0$ ) while a second variable triggers autocatalytic or runaway side-reactions ( $\beta_{22} > 0$ ). Once first-order slopes diminish or process physics allows opposing curvatures, augmenting the factorial with $2k$ axial points is mandatory even when $\bar{y} _F \approx \bar{y} _C$.
