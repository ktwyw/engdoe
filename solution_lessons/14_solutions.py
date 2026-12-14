# %% [markdown]
# # 14 · Worked Solutions — Split-Plot Designs and Hard-to-Change Factors
#
# Companion self-study worked solutions for [Chapter 14](../notebooks/14_split_plot_designs.ipynb). Each exercise bridges two-stratum ANOVA algebra and Generalized Least Squares (GLS) covariance matrices to annotated NumPy verification, printed-output walkthroughs, and visual diagnostics.

# %% [markdown]
# ## Exercise 1 — [Verify] Equivalence of Compound-Symmetry GLS and Split-Plot ANOVA
#
# ### Problem Goal and Engineering Strategy
#
# Classical split-plot ANOVA tables (`blocking.split_plot_anova`) and modern mixed-model Generalized Least Squares (GLS) routines often look like two unrelated statistical worlds to self-study learners. Here we construct the $36 \times 36$ compound-symmetry covariance matrix $\boldsymbol{\Sigma}$ of `oven_splitplot.csv` directly from the 9-heat incidence matrix $\mathbf{Z}_{\text{WP}} \in \{0, 1\}^{36 \times 9}$, evaluate the multi-degree-of-freedom GLS Wald statistics for temperature, recipe, and temperature-by-recipe interaction, and prove that GLS and two-stratum split-plot ANOVA produce identical $F$ ratios to machine precision (`atol=1e-11`).
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Visualizing the nine diagonal blocks of the whole-plot covariance:** Write the linear mixed model as $\mathbf{y} = \mathbf{X}\boldsymbol{\gamma} + \mathbf{Z}_{\text{WP}}\boldsymbol{\eta} + \boldsymbol{\varepsilon}$, where $\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{WP}}^2 \mathbf{I} _9)$ holds the $9$ independent oven-heat thermal errors and $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{SP}}^2 \mathbf{I} _{36})$ holds the $36$ tray errors. Column $h \in \{1, \dots, 9\}$ of $\mathbf{Z}_{\text{WP}}$ equals $1$ on the $b = 4$ trays baked together inside Heat $h$ and $0$ on the other $32$ trays. Consequently, entry $(m, m')$ of $\mathbf{Z} _{\text{WP}}\mathbf{Z} _{\text{WP}}^{\top}$ equals $1$ if trays $m$ and $m'$ shared the same oven heat and $0$ otherwise. If we sort the $36$ rows heat by heat, $\mathbf{Z} _{\text{WP}}\mathbf{Z} _{\text{WP}}^{\top}$ is a $36 \times 36$ block-diagonal matrix consisting of *nine* $4 \times 4$ *blocks of all ones* ( $\mathbf{1} _4\mathbf{1} _4^{\top}$ ):
#
#    $$
#    \boldsymbol{\Sigma} = \operatorname{Cov}(\mathbf{y}) = \sigma_{\text{SP}}^2 \mathbf{I}_{36} + \sigma_{\text{WP}}^2 \mathbf{Z}_{\text{WP}}\mathbf{Z}_{\text{WP}}^{\top} = \operatorname{blkdiag}\left(\boldsymbol{\Sigma}_1, \dots, \boldsymbol{\Sigma}_9\right), \qquad \boldsymbol{\Sigma}_h = \sigma_{\text{SP}}^2 \mathbf{I}_4 + \sigma_{\text{WP}}^2 \mathbf{1}_4\mathbf{1}_4^{\top}.
#    $$
#
# 2. **Two-eigenvalue structure of each heat block:** Every $4 \times 4$ block $\boldsymbol{\Sigma}_h$ has two invariant eigenspaces:
#    - Along the heat-average vector $\mathbf{1}_4 = [1, 1, 1, 1]^{\top}$: $\boldsymbol{\Sigma} _h \mathbf{1} _4 = (\sigma_{\text{SP}}^2 \mathbf{1} _4 + 4\sigma_{\text{WP}}^2 \mathbf{1} _4) = (\sigma_{\text{SP}}^2 + 4\sigma_{\text{WP}}^2)\mathbf{1} _4 = MS_{\text{WP}}\mathbf{1} _4$.
#    - Along any vector $\mathbf{v} \perp \mathbf{1}_4$ summing to zero inside the heat (all $3$ recipe contrasts): $\mathbf{1} _4^{\top}\mathbf{v} = 0 \implies \boldsymbol{\Sigma} _h \mathbf{v} = \sigma_{\text{SP}}^2 \mathbf{v} = MS_{\text{SP}}\mathbf{v}$.
#
# 3. **Why GLS Wald ratios equal split-plot ANOVA F ratios:** In the balanced sum-to-zero design matrix $\mathbf{X} \in \mathbb{R}^{36 \times 14}$ (intercept $1$, replicate days $2$, temperatures $2$, recipes $3$, interactions $6$ ), the whole-plot columns (days and temperatures) remain constant within every heat (lying in the $\lambda_{\text{WP}} = MS_{\text{WP}}$ eigenspace of $\boldsymbol{\Sigma}$ ), whereas the subplot columns (recipes and temperature-by-recipe interactions) sum to zero inside every heat (lying in the $\lambda_{\text{SP}} = MS_{\text{SP}}$ eigenspace of $\boldsymbol{\Sigma}$ ). Because every column of $\mathbf{X}$ is already an eigenvector of $\boldsymbol{\Sigma}$, $\hat{\boldsymbol{\gamma}}_{\text{GLS}} = (\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{y}$ equals $\hat{\boldsymbol{\gamma}}_{\text{OLS}}$, while $(\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}$ weights whole-plot blocks by $MS_{\text{WP}}$ and subplot blocks by $MS_{\text{SP}}$, making $\hat{\boldsymbol{\gamma}} _S^{\top}(\mathbf{V} _{\gamma, SS})^{-1}\hat{\boldsymbol{\gamma}} _S / df_S = (SS_S / df_S) / MS_{\text{stratum}} = F_S$.

# %%
from engdoe import blocking as bl, datasets, factorial as fa, special as sf

oven = pd.read_csv(datasets.path("oven_splitplot.csv"), comment="#")
y = oven["score"].to_numpy(dtype=float)
rep = oven["replicate"].to_numpy()
temp = oven["temperature"].to_numpy()
rec = oven["recipe"].to_numpy()

sp = bl.split_plot_anova(y, rep, temp, rec)
sig2_wp = sp["variance_components"]["whole_plot"]
sig2_sp = sp["variance_components"]["subplot"]


def sum_to_zero_dummy(col: np.ndarray) -> np.ndarray:
    """Sum-to-zero contrast columns (L - 1 columns for L levels)."""
    lv = np.unique(col)
    L = len(lv)
    out = np.zeros((len(col), L - 1), dtype=float)
    for k in range(L - 1):
        out[col == lv[k], k] = 1.0
        out[col == lv[-1], k] = -1.0
    return out


C_rep = sum_to_zero_dummy(rep)     # 2 cols (indices 1..2)
C_tmp = sum_to_zero_dummy(temp)    # 2 cols (indices 3..4)
C_rec = sum_to_zero_dummy(rec)     # 3 cols (indices 5..7)
C_int = np.column_stack([C_tmp[:, i] * C_rec[:, j] for i in range(2) for j in range(3)])  # 6 cols (indices 8..13)
X_full = np.column_stack([np.ones(len(y)), C_rep, C_tmp, C_rec, C_int])

# Build 36 x 9 heat-incidence matrix Z_WP (9 columns, each containing four 1s for one oven heat)
heat_keys = [f"{r_}_{t_}" for r_, t_ in zip(rep, temp)]
uniq_heats = sorted(set(heat_keys))
Z_wp = np.column_stack([[1.0 if hk == uh else 0.0 for hk in heat_keys] for uh in uniq_heats])
assert np.array_equal(Z_wp.sum(axis=0), np.full(9, 4.0))

Sigma = sig2_sp * np.eye(len(y)) + sig2_wp * (Z_wp @ Z_wp.T)
Sigma_inv = np.linalg.inv(Sigma)

XtSiX_inv = np.linalg.inv(X_full.T @ Sigma_inv @ X_full)
gamma_gls = XtSiX_inv @ (X_full.T @ (Sigma_inv @ y))


def gls_wald_f(idx_slice: slice) -> float:
    g_sub = gamma_gls[idx_slice]
    V_sub = XtSiX_inv[idx_slice, idx_slice]
    df_s = len(g_sub)
    return float((g_sub @ np.linalg.solve(V_sub, g_sub)) / df_s)


f_gls_temp = gls_wald_f(slice(3, 5))
f_gls_rec = gls_wald_f(slice(5, 8))
f_gls_int = gls_wald_f(slice(8, 14))

assert np.isclose(f_gls_temp, sp["tests"]["whole-plot factor"]["F"], atol=1e-11)
assert np.isclose(f_gls_rec, sp["tests"]["subplot factor"]["F"], atol=1e-11)
assert np.isclose(f_gls_int, sp["tests"]["whole x sub"]["F"], atol=1e-11)

table(
    [
        ("Whole-plot temperature (df=2)", sp["tests"]["whole-plot factor"]["F"], f_gls_temp),
        ("Subplot recipe (df=3)", sp["tests"]["subplot factor"]["F"], f_gls_rec),
        ("Temp x recipe (df=6)", sp["tests"]["whole x sub"]["F"], f_gls_int),
    ],
    ["Term", "Split-plot ANOVA F", "Compound-symmetry GLS Wald F"],
    fmt="%.6f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# All six decimal digits match identically across every stratum (`1.345431` for whole-plot temperature, `29.116696` for subplot recipe, and `1.337111` for temperature-by-recipe interaction). This equivalence explains why mixed-model REML/GLS is the natural workhorse for industrial split-plot campaigns: on balanced tables it reproduces exact two-stratum ANOVA, and when a dropped tray or aborted run makes a whole plot unbalanced, GLS seamlessly weights between-heat and within-heat information without discarding incomplete heats.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Zero Whole-Plot Variance Power Cost and the Pooling Trap
#
# ### Problem Goal and Engineering Strategy
#
# What happens if a process team executes a restricted 9-heat split-plot schedule ( $r = 3, a = 3, b = 4$ ) on an oven that is so thermally repeatable that true whole-plot variance happens to vanish ( $\sigma_{\text{WP}}^2 = 0$, $\sigma_{\text{SP}} = 0.8\text{ pts}$ ), while a modest real temperature trend $\boldsymbol{\alpha} = (-0.6, 0.0, +0.6)\text{ pts}$ is present? We compute exact noncentral $F$ statistical power and run a 500-trial Monte Carlo verification to quantify the degrees-of-freedom cost of restricted randomization, and explain why "preliminary-test pooling" fails as a shortcut.
#
# ### Step-by-Step Mathematical Derivation
#
# When $\sigma_{\text{WP}}^2 = 0$, $\mathbb{E}[MS_{\text{WP}}] = \sigma_{\text{SP}}^2 + 4(0) = \sigma_{\text{SP}}^2 = 0.64\text{ pts}^2 = \mathbb{E}[MS_{\text{SP}}]$. Under $\boldsymbol{\alpha} = (-0.6, 0.0, +0.6)\text{ pts}$, both the valid split-plot statistic $F_A = MS_A / MS_{\text{WP}}$ and the CRD statistic $F_{\text{CRD}} = MS_A / MS_{\text{SP}}$ share the exact same noncentrality parameter
#
# $$
# \lambda_A = \frac{r b \sum_{j=1}^{3} \alpha_j^2}{\sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2} = \frac{3 \times 4 \times (0.36 + 0.00 + 0.36)}{0.64} = \frac{8.64}{0.64} = 13.50.
# $$
#
# The *only* difference between the two tests when $\sigma_{\text{WP}}^2 = 0$ is denominator degrees of freedom:
# - **CRD test (2 and 18 df):** Critical threshold $F_{0.95; 2, 18} = 3.5546$, giving exact power $1 - F_{2, 18}(\text{crit}; \lambda = 13.50) = 86.44\%$.
# - **Valid split-plot test (2 and 4 df):** Critical threshold $F_{0.95; 2, 4} = 6.9443$ (nearly twice as high because $MS_{\text{WP}}$ is estimated from only $4$ df), dropping exact power to $58.89\%$.

# %%
alpha_true = np.array([-0.6, 0.0, 0.6])
sig_sp_0 = 0.8
lam_exact = 12.0 * float(np.sum(alpha_true**2)) / (sig_sp_0**2)

pow_exact_sp = 100.0 * (1.0 - float(sf.ncf_cdf(sf.f_ppf(0.95, 2, 4), 2, 4, lam_exact)))
pow_exact_crd = 100.0 * (1.0 - float(sf.ncf_cdf(sf.f_ppf(0.95, 2, 18), 2, 18, lam_exact)))

rep_t = np.repeat(np.arange(3), 12)
wp_t = np.tile(np.repeat(np.arange(3), 4), 3)
sp_t = np.tile(np.arange(4), 9)

rej_sp = rej_crd = 0
n_sim_ex2 = 500
for k in range(n_sim_ex2):
    gk = R(6000 + k)
    y_0 = 70.0 + alpha_true[wp_t] + gk.normal(0.0, sig_sp_0, size=36)  # sigma_WP = 0
    res0 = bl.split_plot_anova(y_0, rep_t, wp_t, sp_t)
    rej_sp += res0["tests"]["whole-plot factor"]["p"] < 0.05
    rej_crd += res0["wrong_whole_plot_test"]["p"] < 0.05

emp_sp = 100.0 * rej_sp / n_sim_ex2
emp_crd = 100.0 * rej_crd / n_sim_ex2

assert abs(emp_sp - pow_exact_sp) < 4.5
assert abs(emp_crd - pow_exact_crd) < 3.0
assert pow_exact_crd - pow_exact_sp > 25.0

print(f"Exact noncentral-F power (sigma_WP = 0): split-plot (2,4 df) = {pow_exact_sp:.1f}% (MC {emp_sp:.1f}%) | CRD (2,18 df) = {pow_exact_crd:.1f}% (MC {emp_crd:.1f}%)")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Even when $\sigma_{\text{WP}}^2 = 0$, restricting $36$ trays into $9$ oven heats reduces temperature-detection power from `86.4%` *down to* `58.9%` (matched closely by the 500-trial empirical Monte Carlo power). That $27.5$ percentage-point drop is the genuine statistical price of saving $27$ thermal oven resets. Why not test $H_0 : \sigma_{\text{WP}}^2 = 0$ via $MS_{\text{WP}} / MS_{\text{SP}}$ first and pool $MS_{\text{WP}}$ into $MS_{\text{SP}}$ whenever $p > 0.25$ ("preliminary-test pooling")? Because on $(4, 18)$ df, a preliminary $F$ test has low power to detect moderate whole-plot variance (such as $\sigma_{\text{WP}} / \sigma_{\text{SP}} = 0.7$, which already inflates CRD Type I error past $25\%$ ). Whenever the preliminary test misses $\sigma_{\text{WP}}^2 > 0$ and pools erroneously, false-positive control collapses. Instead, if whole-plot sensitivity is critical, budget $r = 5$ or $6$ replicate blocks so $df_{\text{WP}} = (r - 1)(a - 1) \ge 8$.

# %% [markdown]
# ## Exercise 3 — [Extend] Two-Stratum Effect Standard Errors in $2^k$ Split-Plot Factorials
#
# ### Problem Goal and Engineering Strategy
#
# In two-level $2^k$ industrial screening with hard-to-change furnace or autoclave factors, engineers often run a **split-plot factorial** ( $2^{k_1}$ whole-plot settings on hard-to-change factors $A, B$, with $2^{k_2}$ subplot runs per heat on easy-to-change factors $C, D$ ) and then feed all $15$ estimated effects into a single ordinary half-normal plot. We derive the exact two-stratum factorial-effect standard errors across $r = 2$ replicate blocks ( $N = 32$ runs, $8$ whole plots of $b = 4$ subplots) and demonstrate why unscaled half-normal plots fail whereas stratum-standardized half-normal plots recover the true active mechanisms cleanly.
#
# ### Step-by-Step Mathematical Derivation
#
# Any $2^4$ factorial contrast vector $\mathbf{c} \in \{-1, +1\}^{32}$ produces effect estimate $\hat{E}_c = \frac{2}{N}\mathbf{c}^{\top}\mathbf{y}$ with exact variance
#
# $$
# \operatorname{Var}(\hat{E}_c) = \frac{4}{N^2}\mathbf{c}^{\top}\boldsymbol{\Sigma}\mathbf{c} = \frac{4}{N^2}\left(\sigma_{\text{SP}}^2 \mathbf{c}^{\top}\mathbf{c} + \sigma_{\text{WP}}^2 \left\lVert \mathbf{Z}_{\text{WP}}^{\top}\mathbf{c}\right\rVert_2^2\right),
# $$
#
# where $\mathbf{c}^{\top}\mathbf{c} = N = 32$ and entry $h$ of $\mathbf{Z}_{\text{WP}}^{\top}\mathbf{c} \in \mathbb{R}^8$ is the sum of contrast signs across the $b = 4$ subplots inside whole plot $h$:
#
# 1. **Whole-plot effects:** For $\{A, B, AB\}$, because $A$ and $B$ never change inside a whole plot, $\mathbf{c}$ equals $+1$ on all $4$ subplots of four whole plots and $-1$ on all $4$ subplots of the other four whole plots. Thus $\mathbf{Z}_{\text{WP}}^{\top}\mathbf{c} \in \{\pm 4\}^8$ has squared norm $8 \times 4^2 = 128 = 4N$, yielding
#
#    $$
#    \operatorname{SE}(\hat{E}_{\text{WP}}) = \frac{2}{N}\sqrt{N\sigma_{\text{SP}}^2 + 4N\sigma_{\text{WP}}^2} = 2\sqrt{\frac{\sigma_{\text{SP}}^2 + 4\sigma_{\text{WP}}^2}{N}}.
#    $$
#
# 2. **Subplot and whole-by-subplot effects:** For $\{C, D, CD, AC, AD, BC, BD, ABC, ABD, ACD, BCD, ABCD\}$, inside every single whole plot $(C, D)$ visits all four corners of $\{\pm 1\}^2$, so $C$, $D$, and $CD$ each take two $+1$s and two $-1$s per whole plot. Multiplying by a constant whole-plot sign ( $+1$ or $-1$ from $A$, $B$, or $AB$ ) leaves two $+1$s and two $-1$s inside every whole plot. Hence $\mathbf{Z} _{\text{WP}}^{\top}\mathbf{c} = \mathbf{0} _8$, canceling $\sigma_{\text{WP}}^2$ completely:
#
#    $$
#    \operatorname{SE}(\hat{E}_{\text{SP}}) = 2\sqrt{\frac{\sigma_{\text{SP}}^2}{N}}.
#    $$
#
#    With $\sigma_{\text{WP}} = 2.0$, $\sigma_{\text{SP}} = 0.6$, and $N = 32$, $\operatorname{SE}(\hat{E}_{\text{WP}}) = 2\sqrt{16.36 / 32} = 1.4300$ versus $\operatorname{SE}(\hat{E}_{\text{SP}}) = 2\sqrt{0.36 / 32} = 0.2121$ —a *6.74-fold error-scale ratio* across the $15$ effects.

# %%
# Build 32-run (r = 2 blocks of 4 whole plots x 4 subplots) 2^2 x 2^2 split-plot factorial
X_wp_base = fa.full_factorial(2).astype(float)  # 4 whole-plot settings of (A, B)
X_sp_base = fa.full_factorial(2).astype(float)  # 4 subplot settings of (C, D)

rows_32, wp_id_32 = [], []
g_ffsp = R(1414)
sig_wp_true, sig_sp_true = 2.0, 0.6
N_32 = 32

h_counter = 0
for blk in range(2):
    for w_row in X_wp_base:
        eta_h = g_ffsp.normal(0.0, sig_wp_true)
        for s_row in X_sp_base:
            A_v, B_v = w_row[0], w_row[1]
            C_v, D_v = s_row[0], s_row[1]
            # True active effects: E_A = +3.0 (beta = 1.5), E_C = +2.0 (beta = 1.0), E_AC = +2.5 (beta = 1.25)
            mu_y = 50.0 + 1.5 * A_v + 1.0 * C_v + 1.25 * A_v * C_v
            y_val = mu_y + eta_h + g_ffsp.normal(0.0, sig_sp_true)
            rows_32.append([A_v, B_v, C_v, D_v, y_val])
            wp_id_32.append(h_counter)
        h_counter += 1

data_32 = np.array(rows_32)
X_32, y_32 = data_32[:, :4], data_32[:, 4]
Z_wp_32 = np.column_stack([[(1.0 if wid == h else 0.0) for wid in wp_id_32] for h in range(8)])
Sigma_32 = (sig_sp_true**2) * np.eye(N_32) + (sig_wp_true**2) * (Z_wp_32 @ Z_wp_32.T)

eff_res = fa.effects(X_32, y_32)
M_32 = eff_res["M"][:, 1:]
names_15 = eff_res["names"][1:]
ests_15 = eff_res["effects"][1:]

se_exact_15 = np.array([2.0 * np.sqrt(float(M_32[:, j] @ Sigma_32 @ M_32[:, j])) / N_32 for j in range(15)])
se_wp_formula = 2.0 * np.sqrt((sig_sp_true**2 + 4.0 * sig_wp_true**2) / N_32)
se_sp_formula = 2.0 * np.sqrt((sig_sp_true**2) / N_32)

wp_terms_set = {"A", "B", "AB"}
for nm, se_v in zip(names_15, se_exact_15):
    target_se = se_wp_formula if nm in wp_terms_set else se_sp_formula
    assert np.isclose(se_v, target_se, atol=1e-12)

assert se_wp_formula / se_sp_formula > 6.5

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

# Panel (a): Naive combined half-normal plot of raw |effects| (misleadingly mixes two noise scales)
hn_raw = fa.half_normal(ests_15, names_15)
for q_v, e_v, nm_v in zip(hn_raw["quantiles"], hn_raw["abs_effects"], hn_raw["names"]):
    is_wp = nm_v in wp_terms_set
    col = COLORS["crimson"] if is_wp else COLORS["cobalt"]
    mk = "s" if is_wp else "o"
    axes[0].scatter(q_v, e_v, color=col, marker=mk, s=38, zorder=3)
    if e_v > 0.75 or is_wp:
        off_xy = (-3, 7) if e_v < 0.75 else (4, 2)
        axes[0].annotate(nm_v, xy=(q_v, e_v), xytext=off_xy, textcoords="offset points", fontsize=8.2, fontweight="bold", color=col)
q_line = np.linspace(0.0, 2.2, 50)
axes[0].plot(q_line, se_sp_formula * q_line, ls="--", lw=1.2, color=COLORS["cobalt"], label=rf"SP noise slope ($\mathrm{{SE}} = {se_sp_formula:.2f}$)")
axes[0].plot(q_line, se_wp_formula * q_line, ls=":", lw=1.3, color=COLORS["crimson"], label=rf"WP noise slope ($\mathrm{{SE}} = {se_wp_formula:.2f}$)")
axes[0].set_xlabel("Half-normal quantile (-)")
axes[0].set_ylabel(r"Unstandardized $|\hat{E}|$ (-)")
axes[0].set_xlim(-0.05, 2.35)
axes[0].legend(loc="upper left", **leg_kw)
panel_label(axes[0], "(a)", "Raw half-normal mixes two scales")

# Panel (b): Stratum-standardized |effect| / SE_stratum places all 12 inert effects onto unit normal line
t_standardized = ests_15 / se_exact_15
hn_std = fa.half_normal(t_standardized, names_15)
for q_v, t_v, nm_v in zip(hn_std["quantiles"], hn_std["abs_effects"], hn_std["names"]):
    is_wp = nm_v in wp_terms_set
    col = COLORS["crimson"] if is_wp else COLORS["cobalt"]
    mk = "s" if is_wp else "o"
    axes[1].scatter(q_v, t_v, color=col, marker=mk, s=38, zorder=3)
    if t_v > 2.2 or nm_v == "A":
        axes[1].annotate(nm_v, xy=(q_v, t_v), xytext=(4, 2), textcoords="offset points", fontsize=8.2, fontweight="bold", color=col)
axes[1].plot(q_line, q_line, ls="--", lw=1.2, color=COLORS["ink"], label="Unit normal noise line (slope = 1)")
axes[1].axhline(2.0, color=COLORS["muted"], ls=":", lw=1.0, label=r"$|\hat{E}| / \mathrm{SE} = 2$ reference")
axes[1].set_xlabel("Half-normal quantile (-)")
axes[1].set_ylabel(r"Stratum-standardized $|\hat{E}| / \mathrm{SE}$ (-)")
axes[1].set_xlim(-0.05, 2.35)
axes[1].set_ylim(-0.6, 14.8)
axes[1].legend(loc="upper left", **leg_kw)
panel_label(axes[1], "(b)", "Stratum-scaled effects isolate truth")

show_figure(fig, "sol14_gls_power_and_twostratum_halfnormal")

print(f"Exact SE_WP = {se_wp_formula:.4f} vs SE_SP = {se_sp_formula:.4f} (ratio = {se_wp_formula / se_sp_formula:.2f}x)")

# %% [markdown]
# ### Walkthrough of Printed Results and Verification Figure Guide
#
# Every single one of the $12$ subplot and cross-stratum effects matches $\operatorname{SE}_{\text{SP}} = 0.2121$, whereas the $3$ pure whole-plot effects (`A, B, AB`) carry $\operatorname{SE}_{\text{WP}} = 1.4300$ (a $6.74\times$ scale jump).
#
# - **Panel (a)** plots all $15$ unstandardized absolute effects $\lvert\hat{E}\rvert$ on a single conventional half-normal plot. Because `12` of the `15` points sit on the shallow cobalt subplot noise line ( $\text{slope} = 0.21$ ), the eye naturally fits that shallow slope and mistakes inert whole-plot noise (such as `B` or `AB`, crimson squares governed by $\text{slope} = 1.43$ ) for active physical factors.
# - **Panel (b)** studentizes each effect by its own stratum standard error ( $\lvert\hat{E}\rvert / \operatorname{SE}_{\text{stratum}}$ ) before forming half-normal quantiles (or equivalently, constructs separate whole-plot and subplot half-normal plots in unreplicated FFSP screens). All $12$ inactive contrasts—both crimson whole-plot squares (`B, AB`) and cobalt subplot circles—collapse onto the dashed unit-slope diagonal, cleanly isolating the active subplot and cross-stratum effects `AC` and `C` above $9\sigma$ while revealing that whole-plot main effect `A` ( $+3.0$ ) achieves only modest signal-to-noise ( $\lvert\hat{E} _A\rvert / \operatorname{SE} _{\text{WP}} \approx 2.1$ ) across $8$ whole plots.
