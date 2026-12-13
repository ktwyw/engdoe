# %% [markdown]
# # 03 · Worked Solutions — Blocking, Confounding, Latin Squares, and BIBDs
#
# These worked solutions accompany the end-of-chapter exercises in
# [Chapter 03](../notebooks/03_blocking_and_confounding.ipynb). Each solution provides the
# algebraic proof, self-verifying computations with explicit numerical assertions, and practical
# engineering interpretation.

# %%
from engdoe import anova as an, blocking as bl, factorial as fa, linmod, models, special as sf

# %% [markdown]
# ## Exercise 1 — [Verify] Four-Block Confounding Subgroup and Exact Contrast Invariance
#
# ### Mathematical Derivation
#
# In `fa.block_by_confounding(4, ["ABC", "BCD"])`, each corner $i$ of the $2^4$ design is mapped
# to block index $h = b_1 + 2 b_2 \in \{0, 1, 2, 3\}$, where $b_1 = \mathbb{I}(m_{i,ABC} > 0)$
# and $b_2 = \mathbb{I}(m_{i,BCD} > 0)$. Let the four block offsets be
# $\boldsymbol{\gamma} = [\gamma_0, \gamma_1, \gamma_2, \gamma_3]^{\mathsf{T}} = [0, 7, 11, 20]^{\mathsf{T}}$.
# Because $m_{i,ABC} = -1$ on blocks $\{0, 2\}$ and $+1$ on blocks $\{1, 3\}$, the shift bias on
# `ABC` is the high-minus-low average of $\boldsymbol{\gamma}$:
#
# $$
# \Delta\hat{\tau} _{ABC} = \frac{\gamma_1 + \gamma_3}{2} - \frac{\gamma_0 + \gamma_2}{2} = \frac{7 + 20}{2} - \frac{0 + 11}{2} = 13.5 - 5.5 = +8.0
# $$
#
# Similarly, $m_{i,BCD} = +1$ on blocks $\{2, 3\}$ and $-1$ on blocks $\{0, 1\}$, giving
# $\Delta\hat{\tau} _{BCD} = \frac{11 + 20}{2} - \frac{0 + 7}{2} = 15.5 - 3.5 = +12.0$. Finally,
# the generalized interaction $ABC \times BCD = AD$ equals $(+1)$ when $m_{i,ABC}$ and
# $m_{i,BCD}$ share the same sign (blocks $\{0, 3\}$ ) and $(-1)$ when their signs differ (blocks
# $\{1, 2\}$ ), giving $\Delta\hat{\tau} _{AD} = \frac{0 + 20}{2} - \frac{7 + 11}{2} = 10.0 - 9.0 = +1.0$.
# Every other contrast $S \notin \{AD, ABC, BCD\}$ sums to zero inside each of the four blocks
# and experiences **exact zero shift**.
#
# Physically, this invariance explains why multi-shift pilot-plant campaigns should never assign
# runs to shifts arbitrarily: by aligning the four shifts with the signs of `ABC` and `BCD`, large
# shift-to-shift ambient temperature or feedstock-lot drifts up to $+20\text{ gal/h}$ are absorbed
# harmlessly into three pre-selected degrees of freedom while leaving main effects `A`, `B`, `C`,
# `D` and priority interactions `AC` completely uncorrupted. Notice, however, that `AD` picked up
# a $+1.0\text{ gal/h}$ bias because `ABC * BCD = AD`; had shifts 0 and 3 differed strongly from
# shifts 1 and 2, the active `AD` filtration effect would have been distorted severely, confirming
# why `["ACD", "BCD"]` (generalized product `AB`) is the superior engineering choice for this
# specific process.

# %%
X4 = fa.full_factorial(4)
blk4 = fa.block_by_confounding(4, ["ABC", "BCD"])
gam = np.array([0.0, 7.0, 11.0, 20.0])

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
    [(nm, e0["effects"][1 + j], e_sh["effects"][1 + j], deltas[nm]) for j, nm in enumerate(e0["names"][1:]) if nm in ("A", "C", "D", "AC", "AD", "ABC", "BCD")],
    ["Contrast", "Unshifted (gal/h)", "With Block Shifts (gal/h)", "Exact Shift Bias"],
    fmt="%.3f",
)

# %% [markdown]
# ## Exercise 2 — [Diagnose] Insurance Cost of Unnecessary Blocking ( $\sigma_{\text{blk}} = 0$ )
#
# ### Mathematical Derivation
#
# When $t = 4$ treatments are tested across $b = 5$ homogeneous blocks ( $\sigma_{\text{blk}} = 0$,
# $\sigma = 1.0$ ), both $\mathrm{MS} _E^{\text{RCBD}}$ (on $\nu_1 = (t - 1)(b - 1) = 12$ df) and
# $\mathrm{MS} _E^{\text{CRD}}$ (on $\nu_2 = t(b - 1) = 16$ df) estimate $\sigma^2 = 1.0$
# unbiasedly. Under $H_0$, both $F$ tests maintain exact $5\text{ \%}$ nominal size against their
# respective critical values $F_{0.95, 3, 12} = 3.490$ and $F_{0.95, 3, 16} = 3.239$. Under a
# moderate alternative $\boldsymbol{\tau} = [0.0, 0.8, 1.6, 0.8]$ (noncentrality parameter
# $\lambda_{\text{nc}} = b\sum_i (\tau_i - \bar{\tau})^2 / \sigma^2 = 5(1.28) = 6.40$ ), the slightly
# higher critical threshold at $12$ versus $16$ error degrees of freedom lowers theoretical
# noncentral $F$ power by roughly $4.3$ percentage points — a modest insurance premium for
# complete protection against unpredictable batch heterogeneity.

# %%
t_n, b_n = 4, 5
crit_rcbd = float(sf.f_ppf(0.95, 3, 12))
crit_crd = float(sf.f_ppf(0.95, 3, 16))
tau_alt = np.array([0.0, 0.8, 1.6, 0.8])

null_rc, null_cr = [], []
alt_rc, alt_cr = [], []

for k in range(1000):
    g0 = R(k)
    Y0 = 10.0 + g0.normal(0.0, 1.0, (t_n, b_n))
    gm0 = Y0.mean()
    ss_t0 = b_n * float(np.sum((Y0.mean(1) - gm0) ** 2))
    ss_b0 = t_n * float(np.sum((Y0.mean(0) - gm0) ** 2))
    ss_e0 = float(np.sum((Y0 - gm0) ** 2)) - ss_t0 - ss_b0
    null_rc.append(((ss_t0 / 3.0) / (ss_e0 / 12.0)) > crit_rcbd)
    null_cr.append(an.one_way([Y0[i] for i in range(t_n)])["F"] > crit_crd)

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
# ## Exercise 3 — [Extend] Latin Square Isotopy Randomiser and BIBD Equivalence with Indicator OLS
#
# ### Mathematical Equivalence of `bibd_anova` and Indicator Least Squares
#
# Fitting the sum-to-zero constrained two-way additive linear model
# $y_{ij} = \mu + \tau_i + \beta_j + \varepsilon_{ij}$ ( $\sum_{i=1}^{t}\tau_i = 0$,
# $\sum_{j=1}^{b}\beta_j = 0$ ) by ordinary least squares (`linmod.fit`) eliminates $\boldsymbol{\beta}$
# via the normal equations $(r\mathbf{I} _t - \frac{1}{k}\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}})\hat{\boldsymbol{\tau}} = \mathbf{Q}$.
# Substituting the BIBD concurrence identity
# $\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}} = (r - \lambda)\mathbf{I} _t + \lambda\mathbf{1}\mathbf{1}^{\mathsf{T}}$
# and $\mathbf{1}^{\mathsf{T}}\hat{\boldsymbol{\tau}} = 0$ simplifies the left-hand matrix to a
# scalar multiple $\frac{\lambda t}{k}\hat{\boldsymbol{\tau}} = \mathbf{Q}$, proving that
# $\hat{\tau} _i = \frac{k}{\lambda t} Q_i$ in `bl.bibd_anova` is the exact Gauss–Markov BLUE
# estimator from full least squares.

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

# Verify (t=6, k=3, b=10, r=5, lambda=2) reduced BIBD intra-block effects against OLS indicator regression
bib6 = bl.balanced_incomplete_block(6, 3, reduced=True)
N6 = bib6["b"] * bib6["k"]
blk6 = np.repeat(np.arange(bib6["b"]), bib6["k"])
trt6 = bib6["blocks"].ravel()

g6 = R(303)
tau6_true = np.array([-4.0, -1.5, 0.5, 1.0, 1.5, 2.5])
blk6_true = np.linspace(-9.0, 11.0, bib6["b"])
y6 = 60.0 + tau6_true[trt6] + blk6_true[blk6] + g6.normal(0.0, 0.5, N6)

res_bib6 = bl.bibd_anova(y6, blk6, trt6)

# Sum-to-zero Helmert/deviation contrast coding for t-1 treatments and b-1 blocks in linmod.fit
Z_trt = np.zeros((N6, 5))
for i in range(5):
    Z_trt[:, i] = (trt6 == i).astype(float) - (trt6 == 5).astype(float)
Z_blk = np.zeros((N6, 9))
for j in range(9):
    Z_blk[:, j] = (blk6 == j).astype(float) - (blk6 == 9).astype(float)

ols6 = linmod.fit(np.column_stack([np.ones(N6), Z_trt, Z_blk]), y6)
tau_ols = np.r_[ols6["coef"][1:6], -np.sum(ols6["coef"][1:6])]

assert np.allclose(res_bib6["adjusted_effects"], tau_ols, atol=1e-11)
assert np.isclose(res_bib6["ms_error"], ols6["s2"], rtol=1e-11, atol=1e-11)
print(
    f"100 random 5x5 Latin squares valid. Reduced (6, 3) BIBD efficiency = {bib6['efficiency']:.3f}; "
    f"max |bibd_anova - indicator OLS| = {np.max(np.abs(res_bib6['adjusted_effects'] - tau_ols)):.2e}"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Theoretical noncentral-F power curve for RCBD (12 df) vs CRD (16 df) when sigma_blk = 0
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
axes[0].legend(loc="lower right", fontsize=7.4)
panel_label(axes[0], "(a)", "Small df cost when blocks do not differ")

# Panel (b): Parity check of bl.bibd_anova adjusted effects vs indicator OLS and raw deviations
idx6 = np.arange(1, 7)
raw6 = np.array([y6[trt6 == i].mean() - y6.mean() for i in range(6)])
axes[1].axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].plot(idx6, tau6_true, "k-", lw=1.3, label="True $\\tau_i$")
axes[1].scatter(idx6, raw6, color=COLORS["crimson"], marker="x", s=46, lw=1.6, zorder=4, label="Raw unadjusted")
axes[1].scatter(idx6, res_bib6["adjusted_effects"], color=COLORS["cobalt"], s=52, zorder=5, label="bibd_anova $\\hat{\\tau}_i$")
axes[1].scatter(idx6, tau_ols, facecolors="none", edgecolors=COLORS["ink"], s=92, lw=1.3, zorder=6, label="Indicator OLS")
axes[1].set_xticks(idx6)
axes[1].set_xticklabels([f"T{i}" for i in idx6])
axes[1].set_xlabel("Treatment formulation (t = 6, k = 3 BIBD)")
axes[1].set_ylabel("Estimated treatment effect (%)")
axes[1].legend(loc="upper left", fontsize=7.2)
panel_label(axes[1], "(b)", "BIBD formula matches indicator OLS")

show_figure(fig, "sol03_rcbd_cost_and_bibd_ols")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (a) shows that sacrificing 4 degrees of freedom to block across 5 feedstock batches costs
# at most $4.3$ percentage points of power even in the worst-case limit where all 5 batches turn
# out completely identical ( $\sigma_{\text{blk}} = 0$ ). In real chemical and materials operations,
# batch-to-batch raw-material and shift heterogeneity almost always exceeds half of the
# within-batch repeatability $\sigma$, where blocking switches immediately from a minor degree-of-freedom
# tax into a decisive variance-reduction gain.
#
# Panel (b) demonstrates that `bl.bibd_anova` is not an approximate heuristic: its closed-form
# intra-block $Q_i$ projection coincides to machine precision ( $10^{-15}$ ) with full indicator
# ordinary least squares while avoiding explicit $(t + b - 1) \times (t + b - 1)$ matrix
# inversion. Equally important, the unadjusted treatment deviations (crimson crosses) err by
# several percentage points and even misorder intermediate formulations because incomplete blocks
# sample unequal subsets of the $[-9, +11]\text{ \%}$ block trend. Randomising row, column, and
# symbol permutations in Latin squares and using intra-block adjusted totals in BIBDs ensures
# unbiased, equal-variance comparisons under strict physical capacity limits.
