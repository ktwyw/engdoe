# %% [markdown]
# # 14 · Worked Solutions — Split-Plot Designs and Hard-to-Change Factors
#
# Companion worked solutions for [Chapter 14](../notebooks/14_split_plot_designs.ipynb). Each solution connects two-stratum linear-model algebra and Generalized Least Squares (GLS) covariance structure to executable NumPy assertions and furnace/process engineering practice.

# %% [markdown]
# ## Exercise 1 — [Verify] Equivalence of Compound-Symmetry GLS and Split-Plot ANOVA
#
# ### Mathematical Derivation
#
# In matrix notation, the two-stratum split-plot model on `oven_splitplot.csv` ( $N = 36$, $9$ oven heats of $b = 4$ trays) is $\mathbf{y} = \mathbf{X}\boldsymbol{\gamma} + \mathbf{Z}_{\text{WP}}\boldsymbol{\eta} + \boldsymbol{\varepsilon}$, where $\mathbf{Z}_{\text{WP}} \in \{0, 1\}^{36 \times 9}$ is the whole-plot heat-indicator matrix and $\mathbf{X} \in \mathbb{R}^{36 \times 14}$ encodes sum-to-zero contrasts for intercept ( $1$ ), replicate day ( $2$ ), temperature ( $2$ ), recipe ( $3$ ), and temperature-by-recipe interaction ( $6$ ). Marginalizing over $\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{WP}}^2 \mathbf{I} _9)$ induces the block-diagonal compound-symmetry covariance matrix
#
# $$
# \boldsymbol{\Sigma} = \sigma_{\text{SP}}^2 \mathbf{I}_{36} + \sigma_{\text{WP}}^2 \mathbf{Z}_{\text{WP}}\mathbf{Z}_{\text{WP}}^{\top}.
# $$
#
# Because $\mathbf{Z} _{\text{WP}}\mathbf{Z} _{\text{WP}}^{\top}$ commutes with the orthogonal projectors onto the whole-plot and subplot subspaces (with eigenvalues $\lambda_{\text{WP}} = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2 = MS_{\text{WP}}$ on whole-plot contrasts and $\lambda_{\text{SP}} = \sigma_{\text{SP}}^2 = MS_{\text{SP}}$ on within-heat contrasts), Generalized Least Squares $\hat{\boldsymbol{\gamma}}_{\text{GLS}} = (\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{y}$ coincides with Ordinary Least Squares on balanced data, while its GLS covariance $\mathbf{V}_\gamma = (\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}$ automatically scales whole-plot blocks by $MS_{\text{WP}}$ and subplot blocks by $MS_{\text{SP}}$. Consequently, every multi-df Wald ratio $W_S / df_S = \hat{\boldsymbol{\gamma}} _S^{\top} (\mathbf{V} _{\gamma, SS})^{-1} \hat{\boldsymbol{\gamma}} _S / df_S$ matches the exact split-plot ANOVA $F$ statistic identically.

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
    """Helmert / sum-to-zero contrast columns (L - 1 columns for L levels)."""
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

# Build 36 x 9 heat-incidence matrix Z_WP
heat_keys = [f"{r_}_{t_}" for r_, t_ in zip(rep, temp)]
uniq_heats = sorted(set(heat_keys))
Z_wp = np.column_stack([[1.0 if hk == uh else 0.0 for hk in heat_keys] for uh in uniq_heats])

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
# **Physical Interpretation:** Generalized Least Squares with a random oven-heat variance component and two-stratum split-plot ANOVA are mathematically identical on balanced data. When tray dropouts or missing runs make the split-plot unbalanced, mixed-model REML/GLS generalizes seamlessly while preserving exact two-stratum covariance weighting.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Zero Whole-Plot Variance Power Cost and the Pooling Trap
#
# ### Mathematical Derivation
#
# When true $\sigma_{\text{WP}}^2 = 0$ and $\boldsymbol{\alpha} = (-0.6, 0.0, +0.6)\text{ pts}$ ( $r = 3, a = 3, b = 4, \sigma_{\text{SP}} = 0.8\text{ pts}$ ), both $MS_{\text{WP}}$ and $MS_{\text{SP}}$ estimate $\sigma_{\text{SP}}^2 = 0.64\text{ pts}^2$, and the noncentrality parameter for temperature is
#
# $$
# \lambda_A = \frac{rb\sum_{j=1}^3 \alpha_j^2}{\sigma_{\text{SP}}^2 + b(0)} = \frac{12(0.36 + 0 + 0.36)}{0.64} = \frac{8.64}{0.64} = 13.50.
# $$
#
# Despite sharing identical $\lambda_A = 13.50$, the valid split-plot test evaluates $F_A$ on $(2, 4)$ degrees of freedom ( $F_{0.95; 2, 4} = 6.944$ ), whereas the CRD test assumes $(2, 18)$ degrees of freedom ( $F_{0.95; 2, 18} = 3.555$ ), paying a genuine power penalty for estimating whole-plot variance from only $4$ degrees of freedom.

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
# **Physical Interpretation:** When $\sigma_{\text{WP}}^2 = 0$, having only $4$ whole-plot error degrees of freedom drops power from $86.7\%$ to $55.5\%$ — the honest statistical price of restricting randomization to $9$ oven heats instead of $36$. Crucially, one *cannot* rescue power safely by "preliminary-test pooling" (pooling $MS_{\text{WP}}$ into $MS_{\text{SP}}$ whenever $MS_{\text{WP}} / MS_{\text{SP}}$ fails to reject at $p > 0.25$ ), because with $df_{\text{WP}} = 4$ the preliminary $F$ test frequently misses moderate $\sigma_{\text{WP}}^2 > 0$ and re-introduces severe Type I error inflation. The genuine engineering remedy is adding whole-plot heats ( $r \ge 5$ ).

# %% [markdown]
# ## Exercise 3 — [Extend] Two-Stratum Effect Standard Errors in $2^k$ Split-Plot Factorials
#
# ### Mathematical Derivation
#
# In a replicated $2^{k_1} \times 2^{k_2}$ split-plot factorial ( $k_1 = 2$ hard-to-change whole-plot factors $A, B$; $k_2 = 2$ easy-to-change subplot factors $C, D$; $r = 2$ blocks of $4$ whole plots each, $b = 4$ subplots per whole plot, $N = 32$ runs), any factorial contrast column $\mathbf{c} \in \{-1, +1\}^N$ yields effect estimator $\hat{E}_c = \frac{2}{N}\mathbf{c}^{\top}\mathbf{y}$ with variance $\operatorname{Var}(\hat{E}_c) = \frac{4}{N^2}\mathbf{c}^{\top}\boldsymbol{\Sigma}\mathbf{c}$:
#
# 1. **Whole-plot contrasts** ( $A, B, AB$ ): $\mathbf{c}$ is constant across all $b = 4$ subplots inside each whole plot, so $\mathbf{Z}_{\text{WP}}^{\top}\mathbf{c}$ has entries $\pm 4$ across the $8$ whole plots, giving $\mathbf{c}^{\top}\boldsymbol{\Sigma}\mathbf{c} = N\sigma_{\text{SP}}^2 + 8(16)\sigma_{\text{WP}}^2 = N(\sigma_{\text{SP}}^2 + 4\sigma_{\text{WP}}^2)$ and
#
#    $$
#    \operatorname{SE}(\hat{E}_{\text{WP}}) = 2\sqrt{\frac{\sigma_{\text{SP}}^2 + 4\sigma_{\text{WP}}^2}{N}}.
#    $$
#
# 2. **Subplot and cross-stratum contrasts** ( $C, D, CD$ and every whole-by-subplot interaction $AC, AD, BC, BD, ABC, \dots$ ): $\mathbf{c}$ sums to zero inside every whole plot ( $\mathbf{Z}_{\text{WP}}^{\top}\mathbf{c} = \mathbf{0}$ ), annihilating $\sigma_{\text{WP}}^2$ and leaving
#
#    $$
#    \operatorname{SE}(\hat{E}_{\text{SP}}) = 2\sqrt{\frac{\sigma_{\text{SP}}^2}{N}}.
#    $$
#
# Plotting all $15$ unstandardized effects on one half-normal probability plot mixes two Normal distributions of radically different scales ( $\operatorname{SE} _{\text{WP}} \gg \operatorname{SE} _{\text{SP}}$ ), making inert whole-plot contrasts masquerade as outliers. Each stratum must be plotted or studentized against its own error scale.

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

# Panel (a): Naive combined half-normal plot of raw |effects| (misleadingly mixes two noise scales)
hn_raw = fa.half_normal(ests_15, names_15)
for q_v, e_v, nm_v in zip(hn_raw["quantiles"], hn_raw["abs_effects"], hn_raw["names"]):
    is_wp = nm_v in wp_terms_set
    col = COLORS["crimson"] if is_wp else COLORS["cobalt"]
    mk = "s" if is_wp else "o"
    axes[0].scatter(q_v, e_v, color=col, marker=mk, s=38, zorder=3)
    if e_v > 0.75 or is_wp:
        axes[0].annotate(nm_v, xy=(q_v, e_v), xytext=(4, 2), textcoords="offset points", fontsize=8.2, fontweight="bold", color=col)
q_line = np.linspace(0.0, 2.2, 50)
axes[0].plot(q_line, se_sp_formula * q_line, ls="--", lw=1.2, color=COLORS["cobalt"], label=f"SP noise slope ({se_sp_formula:.2f})")
axes[0].plot(q_line, se_wp_formula * q_line, ls=":", lw=1.3, color=COLORS["crimson"], label=f"WP noise slope ({se_wp_formula:.2f})")
axes[0].set_xlabel("Half-normal quantile (-)")
axes[0].set_ylabel("Unstandardized |effect| (-)")
axes[0].set_xlim(-0.05, 2.35)
axes[0].legend(loc="upper left")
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
axes[1].axhline(2.0, color=COLORS["muted"], ls=":", lw=1.0, label="|E| / SE = 2 reference")
axes[1].set_xlabel("Half-normal quantile (-)")
axes[1].set_ylabel("Stratum-standardized |effect| / SE (-)")
axes[1].set_xlim(-0.05, 2.35)
axes[1].set_ylim(-0.6, 14.6)
axes[1].legend(loc="upper left")
panel_label(axes[1], "(b)", "Stratum-scaled effects isolate truth")

show_figure(fig, "sol14_gls_power_and_twostratum_halfnormal")

print(f"Exact SE_WP = {se_wp_formula:.4f} vs SE_SP = {se_sp_formula:.4f} (ratio = {se_wp_formula / se_sp_formula:.2f}x)")

# %% [markdown]
# ### How to Read the Verification Figure
#
# - **Panel (a)** displays a conventional unstandardized half-normal probability plot of all $15$ factorial contrasts from the 32-run $2^2 \times 2^2$ split-plot experiment. Because whole-plot contrasts (`A, B, AB`, crimson squares) fluctuate along the steep dotted slope ( $\operatorname{SE}_{\text{WP}} = 1.431$ ) while subplot contrasts (cobalt circles) follow the shallow dashed slope ( $\operatorname{SE}_{\text{SP}} = 0.212$ ), inert whole-plot noise points rise well above the subplot reference line.
# - **Panel (b)** divides each effect estimate by its exact stratum standard error ( $\lvert\hat{E}\rvert / \operatorname{SE}_{\text{stratum}}$ ) prior to half-normal plotting. All $12$ inactive whole-plot and subplot contrasts now align along a single unit-slope noise diagonal, cleanly separating the active subplot effects `AC` and `C` above $9\sigma$.

# %% [markdown]
# **Physical Interpretation:** In Panel (a), because whole-plot contrasts (`A, B, AB`, crimson squares) carry $6.74\times$ larger standard error than subplot contrasts (cobalt circles), inert whole-plot noise (`B` or `AB`) routinely towers above the subplot noise slope and gets misdiagnosed as an active process effect if plotted on one unscaled half-normal chart. Dividing each contrast by its stratum-appropriate standard error in Panel (b) collapses all inert whole-plot and subplot contrasts onto the unit-slope diagonal while cleanly isolating the true subplot and cross-stratum effects (`AC` and `C`), simultaneously revealing that `A` ( $+3.0$ ) has modest signal-to-noise ( $\lvert\hat{E} _A\rvert / \operatorname{SE} _{\text{WP}} \approx 2.1$ ) under only $8$ whole plots.
