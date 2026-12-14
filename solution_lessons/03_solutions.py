# %% [markdown]
# # 03 · Worked Solutions — Blocking and Confounding: Factorial Block Generators, RCBD, Latin Squares, and BIBDs
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 03](../notebooks/03_blocking_and_confounding.ipynb). Every exercise restates the problem
# setup and three-step plan, derives the algebraic formulas step by step, runs annotated verification
# code with strict assertions, and walks through both the printed outputs and the two-panel figure.

# %%
from engdoe import anova as an, blocking as bl, factorial as fa, linmod, models, special as sf

# %% [markdown]
# ## Exercise 1 — [Verify] Four-Block Confounding Subgroup and Exact Contrast Invariance
#
# ### Problem Goal and Engineering Strategy
#
# We partition a 16-run $2^4$ factorial into $B = 4$ blocks of 4 runs using generators
# `["ABC", "BCD"]` via `fa.block_by_confounding(4, ["ABC", "BCD"])`, add arbitrary block baseline
# shifts $\boldsymbol{\gamma} = [0.0, 7.0, 11.0, 20.0]\text{ gal/h}$ to Montgomery's filtration
# response (`models.montgomery_filtration()["y"]`), and recompute all 15 factorial contrasts.
#
# Our three-step strategy is: (1) derive the confounded block subgroup over $\mathbb{Z}_2^4$ and
# compute the exact analytical shift $\Delta\hat{\tau} _S$ induced on each confounded contrast from
# the block-sign table; (2) verify numerically that all 12 unconfounded contrasts remain invariant
# to `1e-12` while the 3 confounded contrasts shift by our exact hand-derived amounts; and (3)
# evaluate why `["ABC", "BCD"]` is risky for this specific filtration process compared with
# `["ACD", "BCD"]`.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Confounded block subgroup:** Multiplying the two three-letter block generators $G_1 = ABC$
#    and $G_2 = BCD$ modulo $2$ cancels $B^2 = C^2 = I$:
#
# $$
# G_1 G_2 = (ABC)(BCD) = A B^2 C^2 D \equiv AD \pmod{2} \implies \mathcal{G}_{\text{blk}} = \{AD, ABC, BCD\}
# $$
#
# 2. **Binary block indexing and exact shift formulas:** In `fa.block_by_confounding`, each corner
#    $i$ receives binary bits $b_1 = \mathbb{I}(m_{i,ABC} > 0) \in \{0, 1\}$ and
#    $b_2 = \mathbb{I}(m_{i,BCD} > 0) \in \{0, 1\}$, forming block index $h = b_1 + 2 b_2 \in \{0, 1, 2, 3\}$
#    with 4 corners per block:
#    - Block $0$ ( $\gamma_0 = 0$ ): $(m_{ABC}, m_{BCD}) = (-1, -1) \implies m_{AD} = (-1)(-1) = +1$.
#    - Block $1$ ( $\gamma_1 = 7$ ): $(m_{ABC}, m_{BCD}) = (+1, -1) \implies m_{AD} = (+1)(-1) = -1$.
#    - Block $2$ ( $\gamma_2 = 11$ ): $(m_{ABC}, m_{BCD}) = (-1, +1) \implies m_{AD} = (-1)(+1) = -1$.
#    - Block $3$ ( $\gamma_3 = 20$ ): $(m_{ABC}, m_{BCD}) = (+1, +1) \implies m_{AD} = (+1)(+1) = +1$.
#
#    Because $\hat{\tau} _S = \bar{y} _{S+} - \bar{y} _{S-}$ averages the two $+1$ blocks minus the
#    two $-1$ blocks, the exact deterministic shift on each confounded contrast is:
#
# $$
# \Delta\hat{\tau}_{ABC} = \frac{\gamma_1 + \gamma_3}{2} - \frac{\gamma_0 + \gamma_2}{2} = \frac{7 + 20}{2} - \frac{0 + 11}{2} = 13.5 - 5.5 = +8.000\text{ gal/h}
# $$
#
# $$
# \Delta\hat{\tau}_{BCD} = \frac{\gamma_2 + \gamma_3}{2} - \frac{\gamma_0 + \gamma_1}{2} = \frac{11 + 20}{2} - \frac{0 + 7}{2} = 15.5 - 3.5 = +12.000\text{ gal/h}
# $$
#
# $$
# \Delta\hat{\tau}_{AD} = \frac{\gamma_0 + \gamma_3}{2} - \frac{\gamma_1 + \gamma_2}{2} = \frac{0 + 20}{2} - \frac{7 + 11}{2} = 10.0 - 9.0 = +1.000\text{ gal/h}
# $$
#
#    Meanwhile, every column $S \notin \{AD, ABC, BCD\}$ is orthogonal to all four block indicator
#    vectors (two $+1$s and two $-1$s inside every block), so $\Delta\hat{\tau} _S = 0$ identically.

# %%
X4 = fa.full_factorial(4)
blk4 = fa.block_by_confounding(4, ["ABC", "BCD"])
gam = np.array([0.0, 7.0, 11.0, 20.0])

# Inject shift baselines into Montgomery's 16-run filtration response vector
y0 = models.montgomery_filtration()["y"]
y_sh = y0 + gam[blk4]
e0 = fa.effects(X4, y0)
e_sh = fa.effects(X4, y_sh)
deltas = dict(zip(e0["names"][1:], e_sh["effects"][1:] - e0["effects"][1:]))

changed_terms = [nm for nm, dv in deltas.items() if abs(dv) > 1e-12]
assert changed_terms == ["AD", "ABC", "BCD"]
assert np.isclose(deltas["AD"], 1.0, atol=1e-12)
assert np.isclose(deltas["ABC"], 8.0, atol=1e-12)
assert np.isclose(deltas["BCD"], 12.0, atol=1e-12)

table(
    [
        (nm, e0["effects"][1 + j], e_sh["effects"][1 + j], deltas[nm])
        for j, nm in enumerate(e0["names"][1:])
        if nm in ("A", "B", "C", "D", "AC", "AD", "ABC", "BCD")
    ],
    ["Contrast", "Unshifted (gal/h)", "With Block Shifts (gal/h)", "Exact Shift Bias"],
    fmt="%.3f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# All four main effects (`A, B, C, D`) and `AC` suffer `0.000 gal/h` bias despite a $+20\text{ gal/h}$
# swing across the four shifts, while `ABC`, `BCD`, and `AD` move by the exact predicted $+8.000$,
# $+12.000$, and $+1.000\text{ gal/h}$. Notice the practical engineering warning: in this filtration
# unit, `AD` (temperature-by-stirring interaction, true effect $+16.625\text{ gal/h}$ ) is one of the
# largest physical mechanisms. Had shift 3 drifted $+30\text{ gal/h}$ while shifts 1 and 2 stayed at
# $0$, `AD` would have absorbed a $+15\text{ gal/h}$ shift error. Checking
# `fa.confounded_block_effects` *before* execution prompts the engineer to switch generators to
# `["ACD", "BCD"]`, moving the sacrificed 2FI onto the inert pressure interaction `AB`.
#
# ---
#
# ## Exercise 2 — [Diagnose] Insurance Cost of Unnecessary Blocking ( $\sigma_{\text{blk}} = 0$ )
#
# ### Problem Goal and Engineering Strategy
#
# Blocking reserves $b - 1$ residual degrees of freedom to estimate block offsets. What happens if
# an engineer blocks across $b = 5$ feedstock batches for $t = 4$ treatments ( $N = 20$ runs,
# $\sigma = 1.0$ ), and all 5 batches turn out completely identical ( $\sigma_{\text{blk}} = 0$ )?
# We run $1{,}000$ Monte Carlo trials under both $H_0$ ( $\boldsymbol{\tau} = \mathbf{0}$ ) and a
# moderate signal $\boldsymbol{\tau} = [0.0, 0.8, 1.6, 0.8]$, comparing two-way RCBD ANOVA against
# unblocked one-way CRD ANOVA alongside exact noncentral $F$ theory.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Error degrees of freedom and critical thresholds:**
#    - Unblocked CRD pools the $b - 1 = 4$ harmless block degrees of freedom into residual error,
#      giving $\nu_{\text{CRD}} = t(b - 1) = 4(4) = 16$ df and $F_{0.95, 3, 16} = 3.2389$.
#    - Blocked RCBD subtracts $\mathrm{SS} _{\text{blk}}$ on $4$ df, leaving
#      $\nu_{\text{RCBD}} = (t - 1)(b - 1) = 3(4) = 12$ df and a slightly higher critical threshold
#      $F_{0.95, 3, 12} = 3.4903$.
# 2. **Exact noncentrality parameter and theoretical power gap:** When $\sigma_{\text{blk}} = 0$ and
#    $\sigma = 1.0$, both error mean squares satisfy $\mathbb{E}[\mathrm{MS} _E] = 1.0$, and both
#    $F$ statistics share the identical noncentrality parameter $\lambda_{\text{nc}}$:
#
# $$
# \bar{\tau} = \frac{0.0 + 0.8 + 1.6 + 0.8}{4} = 0.80, \qquad \lambda_{\text{nc}} = \frac{b \sum_{i=1}^{t}(\tau_i - \bar{\tau})^2}{\sigma^2} = 5\bigl[(-0.8)^2 + 0^2 + 0.8^2 + 0^2\bigr] = 5(1.28) = 6.40
# $$
#
#    Evaluating $1 - F_{\text{nc}}(F_{0.95, 3, \nu}; 3, \nu, 6.40)$ at $\nu = 16$ versus $\nu = 12$
#    gives exact theoretical power **0.4433 for CRD versus 0.4131 for RCBD** — an exact
#    degree-of-freedom insurance premium of just **3.0 percentage points** ( $0.0302$ ).

# %%
t_n, b_n = 4, 5
crit_rcbd = float(sf.f_ppf(0.95, 3, 12))
crit_crd = float(sf.f_ppf(0.95, 3, 16))
tau_alt = np.array([0.0, 0.8, 1.6, 0.8])

null_rc, null_cr = [], []
alt_rc, alt_cr = [], []

for k in range(1000):
    g0 = R(k)
    # Homogeneous batches: zero block effect (sigma_blk = 0), pure unit Gaussian noise
    Y0 = 10.0 + g0.normal(0.0, 1.0, (t_n, b_n))
    gm0 = Y0.mean()
    ss_t0 = b_n * float(np.sum((Y0.mean(1) - gm0) ** 2))
    ss_b0 = t_n * float(np.sum((Y0.mean(0) - gm0) ** 2))
    ss_e0 = float(np.sum((Y0 - gm0) ** 2)) - ss_t0 - ss_b0
    null_rc.append(((ss_t0 / 3.0) / (ss_e0 / 12.0)) > crit_rcbd)
    null_cr.append(an.one_way([Y0[i] for i in range(t_n)])["F"] > crit_crd)

    # Add moderate treatment vector tau_alt across identical noise realisation
    Y1 = Y0 + tau_alt[:, None]
    gm1 = Y1.mean()
    ss_t1 = b_n * float(np.sum((Y1.mean(1) - gm1) ** 2))
    ss_b1 = t_n * float(np.sum((Y1.mean(0) - gm1) ** 2))
    ss_e1 = float(np.sum((Y1 - gm1) ** 2)) - ss_t1 - ss_b1
    alt_rc.append(((ss_t1 / 3.0) / (ss_e1 / 12.0)) > crit_rcbd)
    alt_cr.append(an.one_way([Y1[i] for i in range(t_n)])["F"] > crit_crd)

size_rc, size_cr = float(np.mean(null_rc)), float(np.mean(null_cr))
pwr_rc_emp, pwr_cr_emp = float(np.mean(alt_rc)), float(np.mean(alt_cr))
lam_nc = b_n * float(np.sum((tau_alt - tau_alt.mean()) ** 2))
pwr_rc_th = 1.0 - float(sf.ncf_cdf(crit_rcbd, 3, 12, lam_nc))
pwr_cr_th = 1.0 - float(sf.ncf_cdf(crit_crd, 3, 16, lam_nc))

assert abs(size_rc - 0.05) < 0.02 and abs(size_cr - 0.05) < 0.02
assert np.isclose(pwr_cr_th - pwr_rc_th, 0.0302, atol=1e-3)
assert 0.01 < (pwr_cr_emp - pwr_rc_emp) < 0.09

table(
    [
        ("RCBD (df_E = 12)", crit_rcbd, size_rc, pwr_rc_th, pwr_rc_emp),
        ("CRD  (df_E = 16)", crit_crd, size_cr, pwr_cr_th, pwr_cr_emp),
    ],
    ["Analysis Layout", "F_0.95 Critical", "MC Null Size", "Exact NCF Power", "MC Alt Power"],
    fmt="%.4f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Both layouts maintain nominal $5\text{ \%}$ Type I error under $H_0$ (`0.0620` and `0.0570` on
# $1{,}000$ finite draws, within $\pm 0.015$ sampling tolerance). Under the alternative $\lambda_{\text{nc}} = 6.40$, sacrificing 4 degrees of freedom costs only
# **`3.0` percentage points in exact theoretical power (`0.4433` vs `0.4131`)** under the noncentral $F$
# distribution and **`3.5` percentage points in the 1,000-trial Monte Carlo sample (`0.4820` vs `0.4470`)**.
# Paying a $3\text{ \%}$
# worst-case power fee when batches happen to be perfectly uniform is an extraordinarily cheap
# insurance policy against the $60+$ percentage-point CRD power collapse that occurs whenever real
# batch-to-batch variation exceeds $\sigma$.
#
# ---
#
# ## Exercise 3 — [Extend] Latin Square Isotopy Randomiser and BIBD Equivalence with Indicator OLS
#
# ### Problem Goal and Engineering Strategy
#
# First, we write a pure-NumPy generator `random_latin_square(p, rng)` using cyclic modular addition
# followed by independent row, column, and symbol permutations, asserting the Latin bijection across
# 100 random $5 \times 5$ squares. Second, on the catalogued reduced $(t = 6, k = 3, b = 10, r = 5, \lambda = 2)$
# BIBD with strong block shifts $[-9, +11]\text{ \%}$, we prove and assert to `1e-11` that closed-form
# `bl.bibd_anova` intra-block estimates $\hat{\tau} _i = \frac{k}{\lambda t} Q_i$ equal full
# two-way ordinary least squares (`linmod.fit`) under sum-to-zero deviation coding.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Latin isotopy invariance:** The cyclic table $L_{rc}^{(0)} = (r + c) \bmod p$ contains every
#    integer $0, \dots, p - 1$ once per row and once per column because addition modulo $p$ is a
#    group bijection. Permuting rows reorders whole columns without creating duplicates; permuting
#    columns reorders whole rows without creating duplicates; and applying a bijection $\pi_s$ to
#    the symbols relabels distinct integers into distinct integers, preserving the Latin property.
# 2. **Equivalence of intra-block totals and sum-to-zero OLS:** In the two-way additive model
#    $y_{ij} = \mu + \tau_i + \beta_j + \varepsilon_{ij}$ subject to $\sum_{i=0}^{t-1}\tau_i = 0$
#    and $\sum_{j=0}^{b-1}\beta_j = 0$, we eliminate the redundant last parameters directly by
#    setting $\tau_{t-1} = -\sum_{i=0}^{t-2}\tau_i$ and $\beta_{b-1} = -\sum_{j=0}^{b-2}\beta_j$.
#    Substituting $\tau_5 = -(\tau_0 + \dots + \tau_4)$ into $\sum_{i=0}^{5} \tau_i \mathbb{I}(\text{trt} = i)$
#    rewrites the linear predictor as:
#
# $$
# \sum_{i=0}^{4} \tau_i \bigl[\mathbb{I}(\text{trt} = i) - \mathbb{I}(\text{trt} = 5)\bigr]
# $$
#
#    This **sum-to-zero deviation coding** assigns $+1$ on rows receiving treatment $i$, $-1$ on
#    rows receiving the last reference treatment $5$, and $0$ elsewhere (unlike drop-one dummy
#    coding, which omits the $-1$ and estimates differences $\tau_i - \tau_5$ relative to Treatment
#    5 rather than zero-sum effects $\tau_i$ ). Solving normal equations on this $(1 + 5 + 9) = 15$
#    column full-rank matrix reduces algebraically to
#    $(r\mathbf{I} _6 - \frac{1}{k}\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}})\hat{\boldsymbol{\tau}} = \mathbf{Q} \implies \frac{\lambda t}{k}\hat{\boldsymbol{\tau}} = \mathbf{Q}$,
#    matching `bl.bibd_anova` identically.

# %%
def random_latin_square(p: int, rng) -> np.ndarray:
    """Construct a cyclic p x p Latin square and randomly permute rows, columns, and symbols."""
    base = (np.arange(p)[:, None] + np.arange(p)[None, :]) % p
    permuted_rc = base[rng.permutation(p)][:, rng.permutation(p)]
    return rng.permutation(p)[permuted_rc]


def is_valid_latin(M: np.ndarray) -> bool:
    p = M.shape[0]
    target = list(range(p))
    return all(sorted(M[r, :].tolist()) == target and sorted(M[:, r].tolist()) == target for r in range(p))


assert all(is_valid_latin(random_latin_square(5, R(seed))) for seed in range(100))

# Construct (t=6, k=3, b=10, r=5, lambda=2) BIBD and simulate strong block trend [-9, +11] %
bib6 = bl.balanced_incomplete_block(6, 3, reduced=True)
N6 = bib6["b"] * bib6["k"]
blk6 = np.repeat(np.arange(bib6["b"]), bib6["k"])
trt6 = bib6["blocks"].ravel()

g6 = R(303)
tau6_true = np.array([-4.0, -1.5, 0.5, 1.0, 1.5, 2.5])
blk6_true = np.linspace(-9.0, 11.0, bib6["b"])
y6 = 60.0 + tau6_true[trt6] + blk6_true[blk6] + g6.normal(0.0, 0.5, N6)

res_bib6 = bl.bibd_anova(y6, blk6, trt6)

# Build sum-to-zero deviation columns (+1 for level i, -1 for last level, 0 otherwise)
Z_trt = np.zeros((N6, 5))
for i in range(5):
    Z_trt[:, i] = (trt6 == i).astype(float) - (trt6 == 5).astype(float)
Z_blk = np.zeros((N6, 9))
for j in range(9):
    Z_blk[:, j] = (blk6 == j).astype(float) - (blk6 == 9).astype(float)

ols6 = linmod.fit(np.column_stack([np.ones(N6), Z_trt, Z_blk]), y6)
tau_ols = np.r_[ols6["coef"][1:6], -np.sum(ols6["coef"][1:6])]
raw6 = np.array([y6[trt6 == i].mean() - y6.mean() for i in range(6)])

assert np.allclose(res_bib6["adjusted_effects"], tau_ols, atol=1e-11)
assert np.isclose(res_bib6["ms_error"], ols6["s2"], rtol=1e-11, atol=1e-11)

table(
    [
        (f"T{i + 1}", tau6_true[i], raw6[i], res_bib6["adjusted_effects"][i], tau_ols[i])
        for i in range(6)
    ],
    ["Formulation", "True tau_i (%)", "Raw Unadjusted (%)", "bibd_anova (%)", "Deviation OLS (%)"],
    fmt="%.4f",
)
print(
    f"100 random 5x5 Latin squares valid. Reduced (6, 3) BIBD efficiency = {bib6['efficiency']:.3f}; "
    f"max |bibd_anova - deviation OLS| = {np.max(np.abs(res_bib6['adjusted_effects'] - tau_ols)):.2e}"
)

# %%
fig, axes = figure(1, 2)

# Panel (a) [Exercise 2]: Exact noncentral-F power curve for RCBD (12 df) vs CRD (16 df) when sigma_blk = 0
lam_grid = np.linspace(0.0, 22.0, 80)
p_rc_curve = [1.0 - float(sf.ncf_cdf(crit_rcbd, 3, 12, lv)) for lv in lam_grid]
p_cr_curve = [1.0 - float(sf.ncf_cdf(crit_crd, 3, 16, lv)) for lv in lam_grid]

axes[0].plot(lam_grid, p_cr_curve, "--", color=COLORS["crimson"], lw=1.7, label="CRD ($\\nu_E = 16$, no blocks)")
axes[0].plot(lam_grid, p_rc_curve, "-", color=COLORS["cobalt"], lw=1.8, label="RCBD ($\\nu_E = 12$, 5 blocks)")
axes[0].axvline(lam_nc, color=COLORS["muted"], ls=":", lw=1.1, label=f"Ex. 2 $\\lambda = {lam_nc:.1f}$")
axes[0].set_xlabel("Noncentrality parameter $\\lambda_{\\mathrm{nc}}$ (-)")
axes[0].set_ylabel("Exact $F$-test power ($\\sigma_{\\mathrm{blk}} = 0$)")
axes[0].set_xlim(0.0, 22.0)
axes[0].set_ylim(0.0, 1.03)
axes[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.3)
panel_label(axes[0], "(a)", "Ex. 2: Small df cost when sigma_blk = 0")

# Panel (b) [Exercise 3]: Parity check of bl.bibd_anova adjusted effects vs deviation OLS and raw means
idx6 = np.arange(1, 7)
axes[1].axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].plot(idx6, tau6_true, "k-", lw=1.3, label="True $\\tau_i$")
axes[1].scatter(idx6, raw6, color=COLORS["crimson"], marker="x", s=46, lw=1.6, zorder=4, label="Raw unadjusted")
axes[1].scatter(idx6, res_bib6["adjusted_effects"], color=COLORS["cobalt"], s=52, zorder=5, label="bibd_anova $\\hat{\\tau}_i$")
axes[1].scatter(idx6, tau_ols, facecolors="none", edgecolors=COLORS["ink"], s=92, lw=1.3, zorder=6, label="Deviation OLS")
axes[1].set_xticks(idx6)
axes[1].set_xticklabels([f"T{i}" for i in idx6])
axes[1].minorticks_off()
axes[1].set_xlabel("Treatment formulation (t = 6, k = 3 BIBD)")
axes[1].set_ylabel("Estimated treatment effect (%)")
axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.2)
panel_label(axes[1], "(b)", "Ex. 3: BIBD formula matches OLS")

show_figure(fig, "sol03_rcbd_cost_and_bibd_ols")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# In the Exercise 3 comparison table, `bibd_anova (%)` and `Deviation OLS (%)` agree across all six
# formulations to `4.51e-14` (`-4.1583, -1.3418, +0.4327, +1.0017, +1.2245, +2.8413 %`), tracking the
# true parameters `(-4.0, -1.5, +0.5, +1.0, +1.5, +2.5 %)` closely despite a $20\text{ \%}$
# autoclave baseline ramp across the 10 incomplete blocks (efficiency factor
# $E_{\text{BIBD}} = \frac{2 \times 6}{5 \times 3} = 0.800$ ). Conversely, `Raw Unadjusted (%)`
# misses `T1` by $-5.67\text{ \%}$ (`-9.67 %` vs `-4.00 %`) and compresses the spacing of `T4`
# and `T5` (`+3.17 %` vs `+3.35 %`) because early blocks hosted more `T1` coupons while late blocks
# hosted more `T4..T6` coupons.
#
# ### How to Read the Verification Figure
#
# The two panels above verify **Exercises 2 and 3**, respectively:
#
# - **Panel (a) — Verification of Exercise 2** (noncentral $F$ power curve under $\sigma_{\text{blk}} = 0$ ):
#   Across the entire signal range $\lambda_{\text{nc}} \in [0, 22]$, the solid cobalt RCBD curve
#   ( $\nu_E = 12$ ) sits just beneath the dashed crimson CRD curve ( $\nu_E = 16$ ) — separated by
#   $3.0$ percentage points at the vertical dotted line $\lambda_{\text{nc}} = 6.4$ and by at most
#   $\sim 4.3$ percentage points near the steepest midpoint $\lambda_{\text{nc}} \approx 11$.
# - **Panel (b) — Verification of Exercise 3 (intra-block BIBD versus OLS parity):** Every open
#   black OLS circle sits concentrically around its solid cobalt `bl.bibd_anova` marker along the
#   black ground-truth curve, while the crimson unadjusted crosses show severe distortion from the
#   incomplete-block baseline trend.
