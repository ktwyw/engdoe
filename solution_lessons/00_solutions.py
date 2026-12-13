# %% [markdown]
# # 00 · Worked Solutions — Why Design? Randomisation, Replication, and the OFAT Trap
#
# These worked solutions accompany the end-of-chapter exercises in
# [Chapter 00](../notebooks/00_why_design_randomisation_and_replication.ipynb). Every exercise
# combines an analytical derivation with self-verifying computational assertions and physical
# process interpretation.

# %%
import itertools
from engdoe import factorial as fa, models

# %% [markdown]
# ## Exercise 1 — [Verify] Quadratic Midday Drift Under Randomisation and 2-Block versus 3-Block RCBD
#
# ### Mathematical Derivation
#
# Consider a symmetric midday nuisance hump $g(t_s) = 4\exp(-((s - (N-1)/2)/4)^2)$ evaluated
# across chronological time slots $s = 0, 1, \dots, N-1$, with independent Gaussian batch
# error $\varepsilon_s \sim \mathcal{N}(0, \sigma^2)$ where $\sigma = 1.0$ and zero true
# treatment difference $\tau_B - \tau_A = 0$.
#
# 1. **Sequential and completely randomised schedules:**
#    With $N = 16$ and $n = 8$ runs per arm, symmetry around midday $s = 7.5$ satisfies
#    $g(t_s) = g(t_{N-1-s})$, so the morning mean $\frac{1}{8}\sum_{s=0}^{7} g(t_s)$ equals
#    the afternoon mean $\frac{1}{8}\sum_{s=8}^{15} g(t_s)$ exactly. Hence even sequential
#    execution happens to have zero deterministic bias on a perfectly centred symmetric hump,
#    though any phase shift in the peak immediately restores bias. Complete randomisation
#    guarantees $\mathbb{E}[\hat{\Delta}_{\text{rand}}] = 0$ for *every* drift shape, with
#    total variance governed by both $\sigma^2$ and within-day drift dispersion
#    $\sum_s (g(t_s) - \bar{g})^2$.
# 2. **Why a 2-block morning/afternoon RCBD fails to reduce drift variance here:**
#    Partitioning $N = 16$ slots into Block 1 ( $s = 0..7$, morning ) and Block 2
#    ( $s = 8..15$, afternoon ) with 4 runs of A and 4 runs of B randomised independently
#    inside each block removes only the *between-block* sum of squares
#    $\mathrm{SS} _{\text{blocks}} = 8[(\bar{g} _1 - \bar{g})^2 + (\bar{g} _2 - \bar{g})^2]$.
#    Because symmetry forces $\bar{g} _1 = \bar{g} _2 = \bar{g}$, we have
#    $\mathrm{SS}_{\text{blocks}} = 0$: all of the midday curvature remains *inside* each
#    half-day block, leaving the estimator standard deviation essentially unchanged from
#    unrestricted randomisation.
# 3. **Why a 3-block early/midday/late RCBD succeeds:**
#    Partitioning $N = 18$ slots into three contiguous blocks of size $6$ ( $s = 0..5$ early,
#    $s = 6..11$ midday peak, and $s = 12..17$ late, each balanced with 3 runs of A and 3 runs
#    of B ) isolates the high midday plateau ( $\bar{g}_{\text{mid}} \approx 3.60$ ) from the
#    low early and late wings ( $\bar{g} _{\text{early}} = \bar{g} _{\text{late}} \approx 0.72$ ).
#    Subtracting the large between-block drift contrast removes over $80\text{ \%}$ of the
#    deterministic drift variance from $\hat{\Delta}_{B-A}$.

# %%
def simulate_midday_schedules(n_trials: int = 2000) -> dict:
    # 16-slot setup for sequential, completely randomised, and 2-block morning/afternoon RCBD
    N16, n16 = 16, 8
    s16 = np.arange(N16, dtype=float)
    drift16 = 4.0 * np.exp(-(((s16 - 0.5 * (N16 - 1)) / 4.0) ** 2))

    # 18-slot setup (divisible into 3 blocks of 6: 3 A + 3 B per block) for 3-block early/midday/late RCBD
    N18 = 18
    s18 = np.arange(N18, dtype=float)
    drift18 = 4.0 * np.exp(-(((s18 - 0.5 * (N18 - 1)) / 4.0) ** 2))

    out = np.empty((n_trials, 4))
    base_2blk = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # 0 -> A, 1 -> B inside each 8-slot half-day block
    base_3blk = np.array([0, 0, 0, 1, 1, 1])        # 0 -> A, 1 -> B inside each 6-slot third-day block

    for k in range(n_trials):
        g = R(k)
        e16 = g.normal(0.0, 1.0, N16)
        # (i) Sequential: slots 0..7 -> A, slots 8..15 -> B
        y_seq = drift16 + e16
        d_seq = y_seq[n16:].mean() - y_seq[:n16].mean()

        # (ii) Complete randomisation across all 16 slots
        trt_rand = g.permutation(np.r_[np.zeros(n16, int), np.ones(n16, int)])
        y16 = drift16 + e16
        d_rand = y16[trt_rand == 1].mean() - y16[trt_rand == 0].mean()

        # (iii) 2-block morning/afternoon RCBD: randomise 4 A and 4 B independently within each half
        trt_2blk = np.r_[g.permutation(base_2blk), g.permutation(base_2blk)]
        d_2blk = y16[trt_2blk == 1].mean() - y16[trt_2blk == 0].mean()

        # (iv) 3-block early/midday/late RCBD: randomise 3 A and 3 B independently within each third
        e18 = g.normal(0.0, 1.0, N18)
        y18 = drift18 + e18
        trt_3blk = np.r_[g.permutation(base_3blk), g.permutation(base_3blk), g.permutation(base_3blk)]
        d_3blk = y18[trt_3blk == 1].mean() - y18[trt_3blk == 0].mean()

        out[k] = (d_seq, d_rand, d_2blk, d_3blk)
    return {"diffs": out, "s16": s16, "drift16": drift16, "s18": s18, "drift18": drift18}


res1 = simulate_midday_schedules(2000)
means = res1["diffs"].mean(axis=0)
sds = res1["diffs"].std(axis=0, ddof=1)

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
axes[0].set_ylim(-0.2, 5.5)
axes[0].legend(loc="upper right", fontsize=7.5)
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
axes[1].set_ylim(0.0, 0.86)
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", "Variance reduction by 3-block RCBD")

show_figure(fig, "sol00_quadratic_drift_blocking")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (a) makes the mechanism transparent: a morning/afternoon split straddles a midday
# thermal or humidity peak symmetrically, so both halves experience the same mean drift
# ( $\approx 1.88\text{ \%}$ ) and blocking removes zero variance ( $\operatorname{SD} = 0.89\text{ \%}$
# versus $0.86\text{ \%}$ for complete randomisation ). Dividing the shift into early, midday,
# and late thirds aligns block boundaries with the curvature of $g(t_s)$, isolating the midday
# plateau and cutting estimator standard deviation to $0.57\text{ \%}$, approaching the
# pure-noise floor $\sqrt{2/9}\sigma \approx 0.47\text{ \%}$.
#
# ## Exercise 2 — [Diagnose] Off-Centre OFAT Baselines in the Presence of an Interaction
#
# ### Analytical Reconciliation
#
# From the exact response surface
# $\mu(\mathbf{x}) = 70 + 6x_A + 3x_B - 2x_C + x_D + 4x_A x_C - 2.5x_B^2$, computing a
# finite-difference OFAT half-effect across $x_j \in \{-1, +1\}$ around an anchor
# $\mathbf{x}^{(0)} = (x_A^{(0)}, x_B^{(0)}, x_C^{(0)}, x_D^{(0)})$ yields:
#
# $$
# \hat{\beta}_{A,\text{OFAT}}(\mathbf{x}^{(0)}) = \beta_A + \beta_{AC} x_C^{(0)} = 6 + 4 x_C^{(0)}, \qquad \hat{\beta}_{C,\text{OFAT}}(\mathbf{x}^{(0)}) = \beta_C + \beta_{AC} x_A^{(0)} = -2 + 4 x_A^{(0)}
# $$
#
# Meanwhile, because $B$ and $D$ enter without two-factor interactions and $(-1)^2 = (+1)^2 = 1$
# cancels the pure quadratic $-2.5x_B^2$ between corners, $\hat{\beta}_{B,\text{OFAT}} = 3$ and
# $\hat{\beta}_{D,\text{OFAT}} = 1$ at all three anchors.

# %%
f_clean = lambda x: models.reactor_yield(x, rng=None, noise=0.0)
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
        lo, hi = x0.copy(), x0.copy()
        lo[j], hi[j] = -1.0, 1.0
        sl.append(0.5 * (f_clean(hi) - f_clean(lo)))
    slopes_by_anchor[label] = np.array(sl)
    rows_ex2.append((label, *sl))

X4 = fa.full_factorial(4)
e4 = fa.effects(X4, np.array([f_clean(x) for x in X4]))
rows_ex2.append(("2^4 factorial half-effects", *e4["coef"][1:5]))

assert np.allclose(slopes_by_anchor["x^(1) = (-1, 0, -1, 0)"], [2.0, 3.0, -6.0, 1.0], atol=1e-12)
assert np.allclose(slopes_by_anchor["x^(2) = (-1, 0, +1, 0)"], [10.0, 3.0, -6.0, 1.0], atol=1e-12)
assert np.allclose(slopes_by_anchor["x^(3) = ( 0, 0,  0, 0)"], e4["coef"][1:5], atol=1e-12)

table(rows_ex2, ["Anchor / Design", "Slope A", "Slope B", "Slope C", "Slope D"], fmt="%.2f")

# %% [markdown]
# At anchor $\mathbf{x}^{(1)} = (-1, 0, -1, 0)$, an engineer testing Catalyst $C$ observes a
# steep negative slope of $-6.00\text{ \%}$ ( full span $\Delta y_C = -12.00\text{ \%}$ )
# because temperature is pinned at $x_A = -1$, and concludes that Catalyst $+1$ severely
# degrades yield. Yet at high temperature $x_A = +1$, Catalyst $+1$ *increases* yield
# ( $-2 + 4(+1) = +2.00\text{ \%}$ half-effect ) and unlocks the global corner maximum. Only
# joint factorial exploration uncovers this reversal.
#
# ## Exercise 3 — [Extend] Bitwise Standard-Order Factorial Generator and Gram Orthogonality
#
# ### Mathematical Proof and Implementation
#
# In Yates standard order, row index $i \in \{0, 1, \dots, 2^k - 1\}$ encodes factor $j$'s
# level in its $j$th binary bit $b_{ij} = (i \gg j) \bmod 2 \in \{0, 1\}$ via
# $x_{ij} = 2 b_{ij} - 1 \in \{-1, +1\}$. Every subset $S \subseteq \{0, \dots, k-1\}$
# defines an interaction column $m_{i,S} = \prod_{j \in S} x_{ij} = (-1)^{\sum_{j \in S} (1 - b_{ij})}$.
# For any two distinct subsets $S_1 \neq S_2$, their elementwise product is the column of the
# symmetric difference $S_1 \triangle S_2 \neq \emptyset$. Because a non-empty parity sum over
# all $2^k$ binary $k$ tuples takes values $+1$ and $-1$ equally often ( $2^{k-1}$ times
# each ), $\mathbf{m} _{S_1}^{\mathsf{T}}\mathbf{m} _{S_2} = 0$ for $S_1 \neq S_2$ and
# $\mathbf{m} _S^{\mathsf{T}}\mathbf{m} _S = 2^k$, establishing
# $\mathbf{M}^{\mathsf{T}}\mathbf{M} = 2^k \mathbf{I}_{2^k}$.

# %%
def full_factorial_bitwise(k: int) -> np.ndarray:
    """Construct the 2^k design matrix in Yates standard order from integer bit representations."""
    n = 1 << k
    rows = np.arange(n, dtype=int)[:, None]
    bits = (rows >> np.arange(k, dtype=int)[None, :]) & 1
    return 2 * bits - 1


def full_interaction_matrix_scratch(X: np.ndarray) -> np.ndarray:
    n, k = X.shape
    cols = [np.ones(n, dtype=float)]
    for order in range(1, k + 1):
        for combo in itertools.combinations(range(k), order):
            cols.append(np.prod(X[:, list(combo)], axis=1).astype(float))
    return np.column_stack(cols)


for k in (2, 3, 4, 5):
    X_my = full_factorial_bitwise(k)
    assert np.array_equal(X_my, fa.full_factorial(k))
    M_my = full_interaction_matrix_scratch(X_my)
    gram = M_my.T @ M_my
    assert np.allclose(gram, (2**k) * np.eye(2**k), atol=1e-12)
    print(
        f"k = {k}: 2^{k} = {2**k:2d} runs | exact bitwise match with fa.full_factorial | "
        f"||M^T M - {2**k} I||_max = {np.max(np.abs(gram - (2**k) * np.eye(2**k))):.1e}"
    )
