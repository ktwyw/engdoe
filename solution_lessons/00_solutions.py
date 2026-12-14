# %% [markdown]
# # 00 · Worked Solutions — Why Design? Randomisation, Replication, and the OFAT Trap
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 00](../notebooks/00_why_design_randomisation_and_replication.ipynb). Every solution is
# written to be completely self-contained — restating the physical problem and three-step strategy,
# showing intermediate algebraic steps explicitly, annotating the numerical implementation, and
# walking through every printed table and verification figure panel.

# %%
import itertools
from engdoe import factorial as fa, models

# %% [markdown]
# ## Exercise 1 — [Verify] Quadratic Midday Drift Under Randomisation and 2-Block versus 3-Block RCBD
#
# ### Problem Goal and Engineering Strategy
#
# Suppose ambient laboratory humidity or cooling-water temperature peaks symmetrically at midday
# across chronological batch slots $s = 0, 1, \dots, N - 1$ according to the Gaussian drift curve
# $g(t_s) = 4\exp(-((s - (N - 1)/2)/4)^2)$ (in $\text{\%}$ yield), while independent batch noise
# obeys $\varepsilon_s \sim \mathcal{N}(0, \sigma^2)$ with $\sigma = 1.0\text{ \%}$ and the true
# treatment difference between Catalyst A and Catalyst B is strictly zero ( $\tau_B - \tau_A = 0$ ).
# We wish to compare $2{,}000$ simulated days across four run-assignment schedules:
#
# - **(i) Sequential order** ( $N = 16$ ): 8 runs of A in morning slots $0..7$, followed by 8 runs
#   of B in afternoon slots $8..15$.
# - **(ii) Complete randomisation** ( $N = 16$ ): 8 runs of A and 8 runs of B permuted uniformly
#   across all 16 slots.
# - **(iii) Two-block morning/afternoon RCBD** ( $N = 16$ ): Two contiguous 8-slot blocks, each
#   balanced with 4 runs of A and 4 runs of B randomised independently.
# - **(iv) Three-block early/midday/late RCBD** ( $N = 18$ ): Three contiguous 6-slot blocks, each
#   balanced with 3 runs of A and 3 runs of B randomised independently.
#
# Our three-step strategy is: (1) compute the exact within-block and between-block drift means
# analytically to see which block boundaries capture the midday peak; (2) execute the $2{,}000$
# Monte Carlo trials and assert zero mean bias plus the predicted standard-deviation ratios; and
# (3) explain why the deceptively small standard deviation of the sequential schedule represents a
# fragile symmetry coincidence rather than genuine experimental precision.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\hat{\Delta} = \bar{y} _B - \bar{y} _A$ denote the two-sample difference estimator. In any
# balanced design where every block $h \in \{1, \dots, b\}$ of size $k_b = N / b$ receives exactly
# $k_b / 2$ runs of A and $k_b / 2$ runs of B uniformly at random, the block mean drift
# $\bar{g} _h = \frac{1}{k_b}\sum_{s \in \mathcal{B} _h} g(t_s)$ enters $\bar{y} _A$ and $\bar{y} _B$
# with identical weight $1 / b$ on every single realisation and cancels completely:
#
# $$
# \hat{\Delta}_{\text{RCBD}} = \frac{2}{N}\sum_{h=1}^{b}\sum_{s \in \mathcal{B}_h} z_s \bigl[(g(t_s) - \bar{g}_h) + \varepsilon_s\bigr], \qquad z_s = \begin{cases} +1 & \text{if slot } s \text{ gets B}, \\ -1 & \text{if slot } s \text{ gets A}. \end{cases}
# $$
#
# Taking expectations and variances over the random noise $\varepsilon_s$ and the independent
# within-block permutations of $z_s$ yields three quantitative predictions:
#
# 1. **Exact unbiasedness across all four schedules on a centred symmetric peak:**
#    Because $g(t_s) = g(t_{N-1-s})$ around the midpoint $(N - 1)/2$, even the sequential split at
#    $N = 16$ sees equal morning and afternoon average drift:
#    $\frac{1}{8}\sum_{s=0}^{7} g(t_s) = \frac{1}{8}\sum_{s=8}^{15} g(t_s) \approx 1.878\text{ \%}$,
#    giving $\mathbb{E}[\hat{\Delta} _{\text{seq}}] = 0$. Complete randomisation and both RCBDs
#    satisfy $\mathbb{E}[\hat{\Delta}] = 0$ for *arbitrary* asymmetric drift shapes because
#    $\mathbb{E}[z_s] = 0$ at every slot.
# 2. **Why the 2-block morning/afternoon split removes zero drift variance:**
#    Blocking eliminates the *between-block* drift sum of squares
#    $\mathrm{SS} _{\text{blk}}(g) = \sum_{h=1}^{b} k_b (\bar{g} _h - \bar{g})^2$, leaving the
#    *within-block* drift variation $\mathrm{SS} _{\text{within}}(g) = \sum_{h=1}^{b}\sum_{s \in \mathcal{B} _h}(g(t_s) - \bar{g} _h)^2$
#    inside the randomisation scatter of $\hat{\Delta}$. For 2 half-day blocks on a symmetric
#    hump, $\bar{g} _1 = \bar{g} _2 = \bar{g} \approx 1.878\text{ \%}$, so
#    $\mathrm{SS} _{\text{blk}}(g) = 0$: the entire $+4.0\text{ \%}$ peak-to-wing variation sits
#    *inside* each half-day block. In fact, finite-population variance scaling within smaller
#    blocks of size $8$ (factor $1 / (8 - 1)$ versus $1 / (16 - 1)$ ) makes
#    $\operatorname{SD} _{\text{2-blk}}$ slightly *larger* than $\operatorname{SD} _{\text{rand}}$
#    ( $\operatorname{SD} _{\text{2-blk}} / \operatorname{SD} _{\text{rand}} \approx 1.03 > 0.95$ ).
# 3. **Why the 3-block early/midday/late split eliminates over 80 % of drift variance:**
#    At $N = 18$ (midpoint $s = 8.5$ ), partitioning into three 6-slot blocks separates the cool
#    early wing ( $s = 0..5$, $\bar{g} _1 = 0.67\text{ \%}$ ) and cool late wing ( $s = 12..17$,
#    $\bar{g} _3 = 0.67\text{ \%}$ ) from the warm midday plateau ( $s = 6..11$,
#    $\bar{g} _2 = 3.37\text{ \%}$ ). Because $\bar{g} _2 - \bar{g} _1 = +2.70\text{ \%}$ captures
#    almost the entire vertical swing of the hump, $\mathrm{SS} _{\text{within}}(g)$ drops by more
#    than five-fold, pushing $\operatorname{SD} _{\text{3-blk}}$ well below
#    $0.70\operatorname{SD} _{\text{rand}}$.

# %%
def simulate_midday_schedules(n_trials: int = 2000) -> dict:
    # 16-slot horizon for schedules (i)-(iii), symmetric around midpoint s = 7.5
    N16, n16 = 16, 8
    s16 = np.arange(N16, dtype=float)
    drift16 = 4.0 * np.exp(-(((s16 - 0.5 * (N16 - 1)) / 4.0) ** 2))

    # 18-slot horizon (3 blocks of 6 slots: 3 A and 3 B per block), symmetric around s = 8.5
    N18 = 18
    s18 = np.arange(N18, dtype=float)
    drift18 = 4.0 * np.exp(-(((s18 - 0.5 * (N18 - 1)) / 4.0) ** 2))

    out = np.empty((n_trials, 4))
    base_2blk = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # 0 -> Catalyst A, 1 -> Catalyst B in 8-slot block
    base_3blk = np.array([0, 0, 0, 1, 1, 1])        # 0 -> Catalyst A, 1 -> Catalyst B in 6-slot block

    for k in range(n_trials):
        g = R(k)
        e16 = g.normal(0.0, 1.0, N16)
        y16 = drift16 + e16

        # (i) Sequential convenience schedule: morning slots 0..7 -> A, afternoon slots 8..15 -> B
        d_seq = y16[n16:].mean() - y16[:n16].mean()

        # (ii) Complete randomisation across all 16 chronological slots
        trt_rand = g.permutation(np.r_[np.zeros(n16, int), np.ones(n16, int)])
        d_rand = y16[trt_rand == 1].mean() - y16[trt_rand == 0].mean()

        # (iii) 2-block morning/afternoon RCBD: independent balanced permutation inside each half
        trt_2blk = np.r_[g.permutation(base_2blk), g.permutation(base_2blk)]
        d_2blk = y16[trt_2blk == 1].mean() - y16[trt_2blk == 0].mean()

        # (iv) 3-block early/midday/late RCBD: independent balanced permutation inside each third
        e18 = g.normal(0.0, 1.0, N18)
        y18 = drift18 + e18
        trt_3blk = np.r_[g.permutation(base_3blk), g.permutation(base_3blk), g.permutation(base_3blk)]
        d_3blk = y18[trt_3blk == 1].mean() - y18[trt_3blk == 0].mean()

        out[k] = (d_seq, d_rand, d_2blk, d_3blk)
    return {"diffs": out, "s16": s16, "drift16": drift16, "s18": s18, "drift18": drift18}


res1 = simulate_midday_schedules(2000)
means = res1["diffs"].mean(axis=0)
sds = res1["diffs"].std(axis=0, ddof=1)

# Verify exact 18-slot block drift means quoted in the derivation (0.673 % wings vs 3.373 % midday)
assert np.isclose(res1["drift18"][:6].mean(), 0.6734, atol=1e-3)
assert np.isclose(res1["drift18"][6:12].mean(), 3.3733, atol=1e-3)
assert np.all(np.abs(means) < 0.05)
assert sds[2] / sds[1] > 0.95
assert sds[3] / sds[1] < 0.70

labels_ex1 = [
    "Sequential (N=16)",
    "Complete randomisation (N=16)",
    "2-block morning/afternoon RCBD (N=16)",
    "3-block early/midday/late RCBD (N=18)",
]
table(
    [(nm, m, s) for nm, m, s in zip(labels_ex1, means, sds)],
    ["Schedule", "Monte Carlo mean (%)", "Estimator SD (%)"],
    fmt="%.4f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Midday Gaussian drift hump and 2-block vs 3-block mean capture
s18, d18 = res1["s18"], res1["drift18"]
axes[0].plot(s18 + 1, d18, "o-", color=COLORS["ink"], lw=1.6, ms=4.2, label="Midday drift $g(t_s)$")
axes[0].hlines(res1["drift16"][:8].mean(), 1, 9.5, colors=COLORS["crimson"], linestyles="--", lw=1.7, label="2-block mean (flat)")
axes[0].hlines(res1["drift16"][8:].mean(), 9.5, 18, colors=COLORS["crimson"], linestyles="--", lw=1.7)
for b_idx in range(3):
    b_mean = d18[6 * b_idx : 6 * (b_idx + 1)].mean()
    lbl = "3-block mean (captures peak)" if b_idx == 0 else None
    axes[0].hlines(b_mean, 6 * b_idx + 1, 6 * (b_idx + 1), colors=COLORS["cobalt"], linestyles="-", lw=2.1, label=lbl)
axes[0].set_xlabel("Chronological run slot $s$")
axes[0].set_ylabel("Nuisance drift $g(t_s)$ (% yield)")
axes[0].set_xlim(0.5, 18.5)
axes[0].set_ylim(-0.2, 5.9)
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.4)
panel_label(axes[0], "(a)", "Block averages vs midday drift")

# Panel (b): Sampling spread comparison between 2-block and 3-block RCBD
bins_b = np.linspace(-3.0, 3.0, 38)
axes[1].hist(
    res1["diffs"][:, 2],
    bins=bins_b,
    density=True,
    color=COLORS["crimson"],
    alpha=0.45,
    edgecolor=COLORS["crimson"],
    lw=0.8,
    label=f"2-block RCBD (SD = {sds[2]:.2f} %)",
)
axes[1].hist(
    res1["diffs"][:, 3],
    bins=bins_b,
    density=True,
    color=COLORS["cobalt"],
    alpha=0.55,
    edgecolor=COLORS["cobalt"],
    lw=0.8,
    label=f"3-block RCBD (SD = {sds[3]:.2f} %)",
)
axes[1].axvline(0.0, color=COLORS["ink"], ls="--", lw=1.1)
axes[1].set_xlabel("Estimated difference $\\hat{\\Delta}_{B-A}$ (% yield)")
axes[1].set_ylabel("Probability density (1 / %)")
axes[1].set_xlim(-3.0, 3.0)
axes[1].set_ylim(0.0, 0.94)
axes[1].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.5)
panel_label(axes[1], "(b)", "Variance reduction by 3-block RCBD")

show_figure(fig, "sol00_quadratic_drift_blocking")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Reading across the four rows of the summary table reveals a subtle statistical lesson that trips
# up many beginners:
#
# - **Why `Sequential (N=16)` shows the lowest `Estimator SD = 0.4984 %` in the table:** Under
#   sequential execution, the run order `A..A, B..B` is fixed across every simulated day. Because
#   the deterministic drift $g(t_s)$ is *never randomised*, it adds zero trial-to-trial variance
#   to $\hat{\Delta} _{\text{seq}}$ — its standard deviation reflects pure batch noise
#   $\sqrt{\sigma^2 / 8 + \sigma^2 / 8} = \sqrt{0.25} = 0.5000\text{ \%}$ alone. Only because our
#   synthetic hump happened to peak at the exact geometric midpoint $s = 7.5$ did the deterministic
#   bias cancel to zero. In a real plant where afternoon thermal inertia shifts the peak by just
#   two slots (say to $s = 10$ ), `Sequential (N=16)` retains `SD = 0.50 %` while suffering a
#   catastrophic, unquantified deterministic bias exceeding $+1.6\text{ \%}$ — producing narrow
#   confidence intervals centred on the wrong answer.
# - **Randomisation and block geometry (`0.86 %` vs `0.89 %` vs `0.57 %`):** Complete randomisation
#   guarantees zero bias for *any* peak timing by converting the unmodelled hump into honest
#   sampling spread ( $\operatorname{SD} = 0.8620\text{ \%}$ ). Blocking morning versus afternoon
#   leaves $\operatorname{SD} = 0.8862\text{ \%}$ (ratio $1.028 > 0.95$ ) because both halves share
#   identical mean drift. Splitting into three blocks aligned with the early/midday/late regime
#   drops $\operatorname{SD}$ to $0.5749\text{ \%}$ ( $0.667 \times \operatorname{SD} _{\text{rand}} < 0.70$ ),
#   approaching the drift-free noise limit $\sqrt{2 / 9}\sigma = 0.4714\text{ \%}$ while remaining
#   protected against arbitrary within-block trends.
#
# ### How to Read the Verification Figure
#
# Both panels of the verification figure above analyse **Exercise 1**:
#
# - **Panel (a) — Deterministic drift profile and block step-averages:** The black curve traces
#   the 18-slot midday drift $g(t_s)$ peaking at $+4.00\text{ \%}$. The dashed crimson horizontal
#   segments show the 2-block morning and afternoon averages (flat at $1.88\text{ \%}$ across both
#   halves, capturing zero curvature), whereas the solid cobalt step function tracks the 3-block
#   averages ( $0.67\text{ \%}$ early, $3.37\text{ \%}$ midday, $0.67\text{ \%}$ late), capturing
#   the hump directly.
# - **Panel (b) — Monte Carlo sampling histograms (2000 simulated shifts):** Both the crimson
#   2-block histogram and the cobalt 3-block histogram are centred unbiasedly on the vertical
#   dashed truth line $\Delta = 0\text{ \%}$, while the 3-block schedule visibly contracts the
#   horizontal spread from $\operatorname{SD} = 0.89\text{ \%}$ to $0.57\text{ \%}$.
#
# ---
#
# ## Exercise 2 — [Diagnose] Off-Centre OFAT Baselines in the Presence of an Interaction
#
# ### Problem Goal and Engineering Strategy
#
# Using the noise-free four-factor reactor surface `models.reactor_yield` (true mean response
# $\mu(\mathbf{x}) = 70 + 6x_A + 3x_B - 2x_C + x_D + 4x_A x_C - 2.5x_B^2$ ), we conduct one-factor
# finite-difference scans across $x_j \in \{-1, +1\}$ around three different starting baselines:
# $\mathbf{x}^{(1)} = (-1, 0, -1, 0)$, $\mathbf{x}^{(2)} = (-1, 0, +1, 0)$, and the centre baseline
# $\mathbf{x}^{(3)} = (0, 0, 0, 0)$. Our strategy is to (1) derive the exact partial-difference
# slope formula analytically as a function of the baseline anchor $\mathbf{x}^{(0)}$, (2) compute
# all three OFAT slope vectors alongside the 16-run $2^4$ factorial half-effects, and (3) interpret
# how off-centre OFAT misleads process optimisation.
#
# ### Step-by-Step Mathematical Derivation
#
# For any baseline anchor $\mathbf{x}^{(0)} = (x_A^{(0)}, x_B^{(0)}, x_C^{(0)}, x_D^{(0)})$, an
# OFAT scan on Factor $A$ evaluates $\mu$ at $(+1, x_B^{(0)}, x_C^{(0)}, x_D^{(0)})$ and
# $(-1, x_B^{(0)}, x_C^{(0)}, x_D^{(0)})$ and divides the difference by the coded span $\Delta x_A = 2$.
# Every term not containing $x_A$ cancels in subtraction:
#
# $$
# \hat{\beta}_{A,\text{OFAT}}(\mathbf{x}^{(0)}) = \frac{\mu(+1, x_B^{(0)}, x_C^{(0)}, x_D^{(0)}) - \mu(-1, x_B^{(0)}, x_C^{(0)}, x_D^{(0)})}{2} = \frac{[6(+1) + 4(+1)x_C^{(0)}] - [6(-1) + 4(-1)x_C^{(0)}]}{2} = \beta_A + \beta_{AC} x_C^{(0)} = 6 + 4 x_C^{(0)}
# $$
#
# By identical algebra on Factor $C$, stepping $x_C$ from $-1$ to $+1$ while holding $x_A = x_A^{(0)}$
# gives:
#
# $$
# \hat{\beta}_{C,\text{OFAT}}(\mathbf{x}^{(0)}) = \beta_C + \beta_{AC} x_A^{(0)} = -2 + 4 x_A^{(0)}
# $$
#
# For Factor $B$, the pure quadratic term takes identical values $-2.5(+1)^2 = -2.5(-1)^2 = -2.5$
# at both endpoints and cancels in subtraction, leaving $\hat{\beta} _{B,\text{OFAT}} = \beta_B = +3.00$
# everywhere; similarly $\hat{\beta} _{D,\text{OFAT}} = \beta_D = +1.00$ at every anchor. Evaluating
# the two anchor-dependent formulas across the three baselines predicts:
#
# - At $\mathbf{x}^{(1)} = (-1, 0, -1, 0)$: Slope $A = 6 + 4(-1) = +2.00$, Slope $C = -2 + 4(-1) = -6.00$.
# - At $\mathbf{x}^{(2)} = (-1, 0, +1, 0)$: Slope $A = 6 + 4(+1) = +10.00$, Slope $C = -2 + 4(-1) = -6.00$.
# - At $\mathbf{x}^{(3)} = (0, 0, 0, 0)$: Slope $A = 6 + 4(0) = +6.00$, Slope $C = -2 + 4(0) = -2.00$.

# %%
def clean_reactor_eval(x: np.ndarray) -> float:
    return models.reactor_yield(x, rng=None, noise=0.0)


anchors = {
    "x^(1) = (-1, 0, -1, 0)": np.array([-1.0, 0.0, -1.0, 0.0]),
    "x^(2) = (-1, 0, +1, 0)": np.array([-1.0, 0.0, 1.0, 0.0]),
    "x^(3) = ( 0, 0,  0, 0)": np.array([0.0, 0.0, 0.0, 0.0]),
}

rows_ex2 = []
slopes_by_anchor = {}
for label, x0 in anchors.items():
    sl = []
    for j in range(4):
        # Perturb only factor j to -1 and +1 while freezing all other factors at anchor x0
        lo, hi = x0.copy(), x0.copy()
        lo[j], hi[j] = -1.0, 1.0
        sl.append(0.5 * (clean_reactor_eval(hi) - clean_reactor_eval(lo)))
    slopes_by_anchor[label] = np.array(sl)
    rows_ex2.append((label, *sl))

# Compare against the orthogonal 16-run 2^4 factorial half-effects (coef = full_effect / 2)
X4 = fa.full_factorial(4)
e4 = fa.effects(X4, np.array([clean_reactor_eval(x) for x in X4]))
rows_ex2.append(("2^4 factorial half-effects", *e4["coef"][1:5]))

assert np.allclose(slopes_by_anchor["x^(1) = (-1, 0, -1, 0)"], [2.0, 3.0, -6.0, 1.0], atol=1e-12)
assert np.allclose(slopes_by_anchor["x^(2) = (-1, 0, +1, 0)"], [10.0, 3.0, -6.0, 1.0], atol=1e-12)
assert np.allclose(slopes_by_anchor["x^(3) = ( 0, 0,  0, 0)"], e4["coef"][1:5], atol=1e-12)

table(rows_ex2, ["Anchor / Design", "Slope A", "Slope B", "Slope C", "Slope D"], fmt="%.2f")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# The printed table confirms our analytical formulas to 12 decimal places and exposes why OFAT
# results fail to reproduce across laboratories holding different historical baselines:
#
# - **Apparent temperature importance swings five-fold (`+2.00` vs `+10.00`):** A plant team
#   starting at legacy Catalyst A ( $x_C^{(0)} = -1$, row 1 ) measures a modest $+2.00\text{ \%}$
#   temperature half-effect ( $+4.00\text{ \%}$ full span ) and may conclude furnace upgrades are
#   uneconomical. A second team starting at Catalyst B ( $x_C^{(0)} = +1$, row 2 ) measures a
#   $+10.00\text{ \%}$ half-effect ( $+20.00\text{ \%}$ full span ) on the exact same reactor.
# - **Sign reversal on Catalyst `C` drives suboptimal lock-in:** At both low-temperature anchors
#   ( $x_A^{(0)} = -1$ in rows 1 and 2 ), Catalyst `C` displays a steep negative slope of
#   $-6.00\text{ \%}$ ( $-12.00\text{ \%}$ full span ), tempting an OFAT engineer to lock in
#   $x_C = -1$ permanently. Yet once temperature is raised to $x_A = +1$, the conditional Catalyst
#   slope flips sign to $-2 + 4(+1) = +2.00\text{ \%}$ ( $+4.00\text{ \%}$ full span ), placing the
#   true process optimum at $(x_A = +1, x_C = +1)$. The $2^4$ factorial estimates the global main
#   half-effects `(6.00, 3.00, -2.00, 1.00)` *and* the interaction half-effect $\beta_{AC} = +4.00$
#   simultaneously, predicting all conditional slopes from a single 16-run dataset.
#
# ---
#
# ## Exercise 3 — [Extend] Bitwise Standard-Order Factorial Generator and Gram Orthogonality
#
# ### Problem Goal and Engineering Strategy
#
# We must implement a standalone pure-NumPy generator `full_factorial_bitwise(k)` using integer
# bit-shifting `(i >> j) & 1` with zero calls to `engdoe`, verify exact array equality against
# `fa.full_factorial(k)` across $k \in \{2, 3, 4, 5\}$, and verify that the expanded $2^k \times 2^k$
# full interaction model matrix satisfies $\mathbf{M}^{\mathsf{T}}\mathbf{M} = 2^k \mathbf{I} _{2^k}$
# to floating-point machine precision. Our strategy is to (1) prove Gram orthogonality via binary
# parity over $\{0, 1\}^k$, (2) vectorise bit extraction using NumPy broadcasting, and (3) assert
# exact structural and Gram identities for $N = 4, 8, 16, 32$ runs.
#
# ### Step-by-Step Mathematical Derivation
#
# Write each zero-based row index $i \in \{0, 1, \dots, 2^k - 1\}$ in binary expansion
# $i = \sum_{j=0}^{k-1} b_{ij} 2^j$, where bit $b_{ij} = \lfloor i / 2^j \rfloor \bmod 2 = (i \gg j)\ \&\ 1 \in \{0, 1\}$
# alternates every $2^j$ rows (every $1$ row for $j = 0$, every $2$ rows for $j = 1$, every $4$
# rows for $j = 2$ ). Mapping $\{0, 1\} \to \{-1, +1\}$ via $x_{ij} = 2 b_{ij} - 1 = (-1)^{1 - b_{ij}}$
# produces Yates standard order directly.
#
# Now associate every subset of factors $S \subseteq \{0, \dots, k - 1\}$ with its model-matrix
# column $m_{i,S} = \prod_{j \in S} x_{ij}$ (with $m_{i,\emptyset} = +1$ for the intercept). For
# any two subsets $S_1$ and $S_2$, the inner product of columns $\mathbf{m} _{S_1}$ and
# $\mathbf{m} _{S_2}$ is:
#
# $$
# \mathbf{m}_{S_1}^{\mathsf{T}}\mathbf{m}_{S_2} = \sum_{i=0}^{2^k - 1} \left(\prod_{j \in S_1} x_{ij}\right)\left(\prod_{j \in S_2} x_{ij}\right) = \sum_{i=0}^{2^k - 1} \prod_{j \in S_1 \triangle S_2} x_{ij}
# $$
#
# because any factor $j \in S_1 \cap S_2$ appears twice and cancels via $x_{ij}^2 = (+1)^2 = (-1)^2 = 1$,
# leaving only factors in the symmetric difference $S_1 \triangle S_2$:
#
# - **Diagonal entries** ( $S_1 = S_2$ ): $S_1 \triangle S_1 = \emptyset$, so every summand equals
#   $+1$ and $\mathbf{m} _{S_1}^{\mathsf{T}}\mathbf{m} _{S_1} = \sum_{i=0}^{2^k - 1} 1 = 2^k$.
# - **Off-diagonal entries** ( $S_1 \neq S_2$ ): Pick any element $j^{\ast} \in S_1 \triangle S_2$.
#   For each fixed assignment of the other $k - 1$ bits, flipping bit $b_{i, j^{\ast}}$ between $0$
#   and $1$ pairs a row having $x_{i, j^{\ast}} = -1$ with a partner row having
#   $x_{i', j^{\ast}} = +1$ and identical remaining signs. All $2^{k-1}$ pairs cancel to zero,
#   proving $\mathbf{m} _{S_1}^{\mathsf{T}}\mathbf{m} _{S_2} = 0$ and therefore
#   $\mathbf{M}^{\mathsf{T}}\mathbf{M} = 2^k \mathbf{I} _{2^k}$.

# %%
def full_factorial_bitwise(k: int) -> np.ndarray:
    """Construct the 2^k design matrix in Yates standard order from integer bit representations."""
    n = 1 << k
    # Broadcast (2^k, 1) row indices right-shifted by (1, k) bit positions 0..k-1
    rows = np.arange(n, dtype=int)[:, None]
    bits = (rows >> np.arange(k, dtype=int)[None, :]) & 1
    return 2 * bits - 1


def full_interaction_matrix_scratch(X: np.ndarray) -> np.ndarray:
    """Expand base coded matrix X into all 2^k columns ordered by interaction cardinality."""
    n, k = X.shape
    cols = [np.ones(n, dtype=float)]
    for order in range(1, k + 1):
        for combo in itertools.combinations(range(k), order):
            cols.append(np.prod(X[:, list(combo)], axis=1).astype(float))
    return np.column_stack(cols)


gram_rows = []
for k in (2, 3, 4, 5):
    X_my = full_factorial_bitwise(k)
    assert np.array_equal(X_my, fa.full_factorial(k))
    M_my = full_interaction_matrix_scratch(X_my)
    gram = M_my.T @ M_my
    max_err = float(np.max(np.abs(gram - (2**k) * np.eye(2**k))))
    assert np.allclose(gram, (2**k) * np.eye(2**k), atol=1e-12)
    gram_rows.append((k, 2**k, M_my.shape[1], "Exact match", f"{max_err:.1e}"))

table(
    gram_rows,
    ["Factors k", "Runs N = 2^k", "Expanded Columns p", "Match vs fa.full_factorial", "Max |M^T M - N I|"],
    fmt="%s",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Across $k = 2, 3, 4, 5$ (spanning $N = 4$ to $32$ runs and up to $p = 32$ interaction columns),
# the four-line bitwise shifts reproduce `fa.full_factorial(k)` identically and yield exact integer
# Gram matrices $\mathbf{M}^{\mathsf{T}}\mathbf{M} = 2^k \mathbf{I} _{2^k}$ with zero off-diagonal
# discrepancy (`0.0e+00`). Practically, this identity guarantees two major operational benefits
# before a single reactor batch is run: (1) every main effect and multi-factor interaction achieves
# the Cramér–Rao minimum variance $4\sigma^2 / N$ attainable by any two-level design on $[-1, +1]^k$,
# and (2) dropping or adding orthogonal interaction terms during post-experiment model refinement
# never alters the numerical estimates of any remaining terms.
