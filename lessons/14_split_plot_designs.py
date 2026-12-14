# %% [markdown]
# # 14 · Split-Plot Designs and Hard-to-Change Factors
#
# Full randomization across all $N$ runs of a factorial experiment presumes that every factor can be reset freely run by run. In continuous furnaces, vacuum deposition chambers, paper machines, and industrial baking ovens, thermal equilibration makes at least one factor prohibitively slow or expensive to reset between runs. Rather than abandoning randomization, a **split-plot design** randomizes the hard-to-change factor across large experimental units (**whole plots**) and randomizes the easy-to-change factor across smaller subunits (**subplots**) inside each whole plot. Recognizing the resulting two error strata prevents a pervasive false-positive failure mode in industrial experimentation: whole-plot pseudoreplication.
#
# **Prerequisites:** Chapter 12 ([12_random_and_mixed_effects_anova.ipynb](./12_random_and_mixed_effects_anova.ipynb)).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Identify** restricted-randomization split-plot structures created by hard-to-change process variables and formulate the two-stratum mixed linear model with whole-plot error $\eta_{ij}$ and subplot error $\varepsilon_{ijk}$.
# 2. **Derive** the Expected Mean Squares of both strata, proving why whole-plot main effects must be tested against $MS_{\text{WP}}$ whereas subplot main effects and whole-by-subplot interactions are tested against $MS_{\text{SP}}$ (`blocking.split_plot_anova`).
# 3. **Quantify** whole-plot pseudoreplication analytically and by simulation, showing why misanalyzing a split-plot as a completely randomized design inflates Type I false-positive error from $5\%$ past $40\%$ whenever $\sigma_{\text{WP}} \gg \sigma_{\text{SP}}$.
# 4. **Allocate** whole-plot replicates, subplot sizes, and factor assignments to achieve target statistical power and construct Satterthwaite cross-stratum intervals.
#
# ### Engineering Context
#
# Consider the industrial baking-oven campaign in `oven_splitplot.csv` (`datasets.path("oven_splitplot.csv")`). Process developers evaluate $a = 3$ tunnel-oven temperatures ( $160, 180, 200\text{ }^\circ\text{C}$ ) and $b = 4$ dough formulations (`R1, R2, R3, R4`) across $r = 3$ replicate production days, measuring final product quality score ( $N = r a b = 36$ total batches).
#
# Executing a completely randomized 36-run schedule would require heating and cooling a high-thermal-mass oven up to $35$ times. Instead, on each of the $r = 3$ production days (blocks), the three temperatures are run in randomized order as **three distinct oven heats** ( $r a = 9$ whole plots total).
# Once the oven stabilizes at a chosen temperature, trays of all $b = 4$ formulations are loaded simultaneously into randomized zone positions (**subplots**).
#
# Physically, two formulations baked inside the *same* oven heat share identical thermocouple drift, ambient humidity, and preheat soak history ( $\eta_{ij}$ ); their difference reflects pure tray-to-tray repeatability ( $\sigma_{\text{SP}}^2$ ). Comparing $160\text{ }^\circ\text{C}$ against $180\text{ }^\circ\text{C}$ compares distinct heats, accumulating both tray repeatability and heat-to-heat thermal variance ( $\sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2$ ). Treating the $36$ trays as $36$ independent oven runs mistakes $4$ co-baked trays for $4$ independent furnace resets.
#
# To see how a split-plot differs physically from both a Completely Randomized Design (CRD) and an ordinary Randomized Complete Block Design (RCBD), compare how each layout would execute all $N = 36$ dough trays in the baking plant:
#
# | Design Architecture | Physical Oven Execution Schedule | Total Independent Oven Heats | Experimental Unit for Temperature $A$ | Error Denominator(s) |
# | :--- | :--- | :--- | :--- | :--- |
# | **Completely Randomized (CRD)** | Randomize all $36$ `(Temp, Recipe)` runs freely; reset and equilibrate the oven before every single tray | $36$ heats (up to $35$ thermal resets) | Single-tray oven heat ( $36$ units) | Single pooled residual $MS_E$ ( $24$ df) |
# | **Randomized Complete Block (RCBD)** | Group into $3$ production days (blocks); run all $12$ `(Temp, Recipe)` combinations in random order *individually* each day | $3\text{ days} \times 12\text{ heats/day} = 36$ heats | Single-tray oven heat within day ( $36$ units) | Single block-adjusted residual $MS_E$ ( $22$ df) |
# | **Blocked Split-Plot Design** | On each of $3$ days, run only $3$ randomized oven heats ( $160, 180, 200\text{ }^\circ\text{C}$ ) and co-bake all $4$ recipe trays simultaneously per heat | $3\text{ days} \times 3\text{ heats/day} = 9$ heats | *Whole plot:* 4-tray oven heat ( $9$ units)<br>*Subplot:* individual tray inside heat ( $36$ units) | *Two strata:* $MS_{\text{WP}}$ ( $4$ df) for Temp $A$;<br>$MS_{\text{SP}}$ ( $18$ df) for Recipe $B$ and $A \times B$ |
#
# Notice the decisive distinction between RCBD and Split-Plot: an RCBD still requires $12$ independent oven resets per day ( $36$ heats total), whereas the split-plot cuts thermal equilibration cycles fourfold to **9 heats** by grouping $4$ co-baked recipe subplots inside each temperature whole plot.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Two-Stratum Mixed Linear Model and Compound Symmetry
#
# Let $i \in \{1, \dots, r\}$ index replicate blocks (days), $j \in \{1, \dots, a\}$ index levels of the hard-to-change whole-plot factor $A$ (temperature), and $k \in \{1, \dots, b\}$ index levels of the easy-to-change subplot factor $B$ (recipe). Every whole plot $(i, j)$ receives one setting of $A$ and is subdivided into $b$ subplots receiving all levels of $B$:
#
# $$
# y_{ijk} = \mu + \rho_i + \alpha_j + \eta_{ij} + \beta_k + (\alpha\beta)_{jk} + \varepsilon_{ijk}, \tag{14.1}
# $$
#
# where fixed treatment effects obey $\sum_{j=1}^a \alpha_j = 0$, $\sum_{k=1}^b \beta_k = 0$, and $\sum_{j=1}^a (\alpha\beta) _{jk} = \sum_{k=1}^b (\alpha\beta) _{jk} = 0$, while the whole-plot random error $\eta_{ij}$ and subplot random error $\varepsilon_{ijk}$ are mutually independent Gaussian strata:
#
# $$
# \eta_{ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{WP}}^2), \qquad \varepsilon_{ijk} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{SP}}^2), \qquad \operatorname{Cov}(y_{ijk}, y_{ijk'}) = \begin{cases} \sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2 & (k = k'), \\ \sigma_{\text{WP}}^2 & (k \neq k'). \end{cases} \tag{14.2}
# $$
#
# Equation (14.2) shows that observations within the same whole plot $(i, j)$ have an equicorrelated (compound-symmetric) covariance matrix $\boldsymbol{\Sigma} _{\text{WP}} = \sigma_{\text{SP}}^2 \mathbf{I} _b + \sigma_{\text{WP}}^2 \mathbf{1} _b \mathbf{1} _b^{\top}$ with intraclass correlation $\rho_{\text{WP}} = \sigma_{\text{WP}}^2 / (\sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2)$.
#
# ### Orthogonal Decomposition into Whole-Plot and Subplot Strata
#
# Decomposing $y_{ijk} - \bar{y} _{\cdot\cdot\cdot} = (\bar{y} _{ij\cdot} - \bar{y} _{\cdot\cdot\cdot}) + (y_{ijk} - \bar{y} _{ij\cdot})$ splits total variation cleanly into between-heat variation ( $ra - 1$ degrees of freedom) and within-heat variation ( $ra(b - 1)$ degrees of freedom):
#
# 1. **Whole-plot stratum** (operating on heat averages $\bar{y}_{ij\cdot}$, scaled by $b$ subplots per heat):
#
#    $$
#    SS_{\text{rep}} + SS_A + SS_{\text{WP}} = b\sum_{i=1}^{r}\sum_{j=1}^{a}(\bar{y}_{ij\cdot} - \bar{y}_{\cdot\cdot\cdot})^2, \qquad SS_{\text{WP}} = b\sum_{i=1}^{r}\sum_{j=1}^{a}(\bar{y}_{ij\cdot} - \bar{y}_{i\cdot\cdot} - \bar{y}_{\cdot j\cdot} + \bar{y}_{\cdot\cdot\cdot})^2, \tag{14.3}
#    $$
#
#    carrying $df_{\text{rep}} = r - 1$, $df_A = a - 1$, and $df_{\text{WP}} = (r - 1)(a - 1)$. Mechanically, $SS_{\text{WP}}$ is the replicate-by-whole-plot interaction sum of squares: how much the temperature profile varies from day to day across independent oven resets.
#
# 2. **Subplot stratum** (operating strictly inside heats, where $\rho_i$, $\alpha_j$, and $\eta_{ij}$ cancel out of $y_{ijk} - \bar{y} _{ij\cdot}$ ):
#
#    $$
#    SS_B + SS_{AB} + SS_{\text{SP}} = \sum_{i=1}^{r}\sum_{j=1}^{a}\sum_{k=1}^{b}(y_{ijk} - \bar{y}_{ij\cdot})^2, \tag{14.4}
#    $$
#
#    carrying $df_B = b - 1$, $df_{AB} = (a - 1)(b - 1)$, and $df_{\text{SP}} = a(r - 1)(b - 1)$ residual degrees of freedom.
#
# **How to count split-plot degrees of freedom without memorizing formulas:** Think of the two strata as two separate classical experiments stacked one inside the other:
# - *Upper stratum (9 oven heats):* Collapse each 4-tray heat to a single heat average $\bar{y} _{ij\cdot}$. Those $r a = 9$ heat averages form an ordinary Randomized Complete Block Design with $r = 3$ day blocks ( $r - 1 = 2$ df) and $a = 3$ temperatures ( $a - 1 = 2$ df), leaving $(r a - 1) - (r - 1) - (a - 1) = (r - 1)(a - 1) = 4$ residual block-by-temperature degrees of freedom for $MS_{\text{WP}}$.
# - *Lower stratum (27 within-heat differences):* Inside each of the $9$ heats, $b = 4$ trays yield $b - 1 = 3$ independent differences around their heat mean, totaling $r a(b - 1) = 9 \times 3 = 27$ within-heat degrees of freedom. Subtracting the recipe main effect ( $b - 1 = 3$ df) and temperature-by-recipe interaction ( $(a - 1)(b - 1) = 6$ df) leaves $27 - 3 - 6 = 18 = a(r - 1)(b - 1)$ subplot error degrees of freedom—physically, $(r - 1)(b - 1) = 6$ day-by-recipe repeatability df pooled across each of the $a = 3$ temperatures.
#
# ### Expected Mean Squares and Exact Stratum F Tests
#
# Averaging Equation (14.1) over all $b$ subplots inside heat $(i, j)$ eliminates $\sum_{k=1}^b \beta_k = 0$ and $\sum_{k=1}^b (\alpha\beta) _{jk} = 0$, leaving $\bar{y} _{ij\cdot} = \mu + \rho_i + \alpha_j + \eta_{ij} + \bar{\varepsilon} _{ij\cdot}$. Because $\operatorname{Var}(\eta_{ij} + \bar{\varepsilon} _{ij\cdot}) = \sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2 / b$, multiplying by $b$ yields the Expected Mean Squares across both strata:
#
# $$
# \begin{aligned}
# \mathbb{E}[MS_A] &= \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2 + \frac{rb}{a - 1}\sum_{j=1}^{a}\alpha_j^2, &&\mathbb{E}[MS_{\text{WP}}] = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2, \\
# \mathbb{E}[MS_B] &= \sigma_{\text{SP}}^2 + \frac{ra}{b - 1}\sum_{k=1}^{b}\beta_k^2, &&\mathbb{E}[MS_{AB}] = \sigma_{\text{SP}}^2 + \frac{r}{(a - 1)(b - 1)}\sum_{j=1}^{a}\sum_{k=1}^{b}(\alpha\beta)_{jk}^2, &&\mathbb{E}[MS_{\text{SP}}] = \sigma_{\text{SP}}^2.
# \end{aligned} \tag{14.5}
# $$
#
# Matching null expectations dictates two separate error denominators and method-of-moments variance estimators $\hat{\sigma} _{\text{SP}}^2 = MS_{\text{SP}}$ and $\hat{\sigma} _{\text{WP}}^2 = \max\left[0, (MS_{\text{WP}} - MS_{\text{SP}})/b\right]$:
#
# $$
# F_A = \frac{MS_A}{MS_{\text{WP}}} \sim F_{a-1, (r-1)(a-1)}, \qquad F_B = \frac{MS_B}{MS_{\text{SP}}} \sim F_{b-1, a(r-1)(b-1)}, \qquad F_{AB} = \frac{MS_{AB}}{MS_{\text{SP}}} \sim F_{(a-1)(b-1), a(r-1)(b-1)}. \tag{14.6}
# $$
#
# Notice a striking design bonus in Equation (14.6): *even though $A$ is a noisy whole-plot factor, the whole-by-subplot interaction $AB$ lives entirely in the high-precision subplot stratum* and is tested against $MS_{\text{SP}}$ on $a(r-1)(b-1)$ degrees of freedom, because comparing $(\bar{y} _{ij k} - \bar{y} _{ij k'})$ at temperature $j$ against temperature $j'$ cancels $\eta_{ij}$ inside each heat before comparing temperatures.
#
# ### Analytical Law of Whole-Plot Pseudoreplication
#
# What happens if an analyst ignores the restricted randomization and tests $A$ against the subplot error $F_{\text{wrong}} = MS_A / MS_{\text{SP}}$ on $(a - 1, \nu_{\text{SP}})$ degrees of freedom, where $\nu_{\text{SP}} = a(r - 1)(b - 1)$? Under $H_{0,A} : \alpha_1 = \dots = \alpha_a = 0$, $MS_A / (\sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2) \sim \chi_{a-1}^2 / (a - 1)$ independently of $MS_{\text{SP}} / \sigma_{\text{SP}}^2 \sim \chi_{\nu_{\text{SP}}}^2 / \nu_{\text{SP}}$. Consequently, $F_{\text{wrong}}$ follows a *scaled* central $F$ distribution, and its exact false-positive probability is:
#
# $$
# F_{\text{wrong}} \stackrel{H_{0,A}}{\sim} \left(1 + b\frac{\sigma_{\text{WP}}^2}{\sigma_{\text{SP}}^2}\right) F_{a-1, \nu_{\text{SP}}}, \qquad \mathbb{P}_{H_{0,A}}\left(F_{\text{wrong}} > F_{1-\alpha; a-1, \nu_{\text{SP}}}\right) = \mathbb{P}\left(F_{a-1, \nu_{\text{SP}}} > \frac{F_{1-\alpha; a-1, \nu_{\text{SP}}}}{1 + b\sigma_{\text{WP}}^2 / \sigma_{\text{SP}}^2}\right). \tag{14.7}
# $$
#
# Whenever $b\sigma_{\text{WP}}^2 \gg \sigma_{\text{SP}}^2$, the effective critical threshold divides by $1 + b\sigma_{\text{WP}}^2 / \sigma_{\text{SP}}^2$, driving false-positive rates from $5\%$ past $40\%$ to $95\%$.
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $y_{ijk}$ | Baked product quality score in Day $i$, Temperature $j$, Recipe $k$ | Quality points ( $\text{pts}$ ) |
# | $T_j$ | Whole-plot tunnel-oven temperature ( $160, 180, 200$ ) | $^\circ\text{C}$ |
# | $r, a, b$ | Replicate days ( $3$ ), whole-plot levels ( $3$ ), subplot recipes ( $4$ ) | Dimensionless integers |
# | $\eta_{ij}, \sigma_{\text{WP}}^2$ | Random whole-plot heat error and whole-plot variance component | $\text{pts}$, $\text{pts}^2$ |
# | $\varepsilon_{ijk}, \sigma_{\text{SP}}^2$ | Random subplot tray error and subplot variance component | $\text{pts}$, $\text{pts}^2$ |
# | $MS_{\text{WP}}, MS_{\text{SP}}$ | Whole-plot error MS ( $(r-1)(a-1)$ df) and subplot error MS ( $a(r-1)(b-1)$ df) | $\text{pts}^2$ |
# | $c_{\text{infl}}$ | Pseudoreplication variance inflation factor $1 + b\sigma_{\text{WP}}^2 / \sigma_{\text{SP}}^2$ | Dimensionless ( $\ge 1$ ) |
#
# ### Worked Arithmetic Example (Hand Check)
#
# Consider a split-plot furnace study with $r = 3$ days, $a = 3$ temperatures, and $b = 4$ recipes ( $N = 36$ ), yielding $MS_A = 48.0\text{ pts}^2$ ( $df_A = 2$ ), $MS_{\text{WP}} = 16.0\text{ pts}^2$ ( $df_{\text{WP}} = 4$ ), $MS_B = 27.0\text{ pts}^2$ ( $df_B = 3$ ), and $MS_{\text{SP}} = 1.0\text{ pts}^2$ ( $df_{\text{SP}} = 18$ ):
#
# - **Variance components:** $\hat{\sigma}_{\text{SP}}^2 = 1.0\text{ pts}^2$ and $\hat{\sigma}_{\text{WP}}^2 = (16.0 - 1.0)/4 = 3.75\text{ pts}^2$, so $\hat{\rho}_{\text{WP}} = 3.75 / 4.75 = 78.9\%$ of individual-tray noise comes from heat-to-heat resets.
# - **Valid vs. pseudoreplicated temperature test:** Equation (14.6) gives $F_A = 48.0 / 16.0 = 3.00$ on $(2, 4)$ df ( $F_{0.95; 2, 4} = 6.944$, $p = 0.160$, inconclusive). The naive subplot test reports $F_{\text{wrong}} = 48.0 / 1.0 = 48.00$ on $(2, 18)$ df ( $F_{0.95; 2, 18} = 3.555$, $p < 10^{-7}$ ). By Equation (14.7), with $c_{\text{infl}} = 1 + 4(3.75)/1.0 = 16.0$, even when true temperature effects are identically zero, $F_{\text{wrong}}$ rejects in $\mathbb{P}(F_{2, 18} > 3.5546 / 16.0) = \mathbb{P}(F_{2, 18} > 0.2222) = 80.3\%$ of experiments.
# - **Contrast precision ratio:** Comparing two temperatures ( $12$ trays each across $3$ heats) has $\operatorname{SE}_{\text{WP}} = \sqrt{2(16.0) / 12} = 1.633\text{ pts}$, whereas comparing two recipes ( $9$ trays each within shared heats) has $\operatorname{SE}_{\text{SP}} = \sqrt{2(1.0) / 9} = 0.471\text{ pts}$ —nearly $3.5\times$ sharper precision on the subplot factor.

# %%
from engdoe import anova as an, blocking as bl, datasets, special as sf

# Verify the exact analytical pseudoreplication probability from the hand example
f_crit_2_18 = float(sf.f_ppf(0.95, 2, 18))
p_false_hand = float(sf.f_sf(f_crit_2_18 / 16.0, 2, 18))
assert np.isclose(p_false_hand, 0.8029, atol=1e-3)
print(f"Hand-example exact Type I error of F_wrong at c_infl = 16: {100.0 * p_false_hand:.2f}% (nominal 5.00%)")

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We now implement the balanced two-stratum split-plot ANOVA decomposition and variance-component estimator from Equations (14.3)–(14.6) directly in pure NumPy on `oven_splitplot.csv`, verifying every sum of squares, $F$ ratio, $p$ value, and variance component against `blocking.split_plot_anova`.

# %%
oven_df = pd.read_csv(datasets.path("oven_splitplot.csv"), comment="#")
y_oven = oven_df["score"].to_numpy(dtype=float)
rep_oven = oven_df["replicate"].to_numpy()
temp_oven = oven_df["temperature"].to_numpy()
rec_oven = oven_df["recipe"].to_numpy()


def scratch_split_plot_anova(y: np.ndarray, rep: np.ndarray, whole: np.ndarray, sub: np.ndarray) -> dict:
    """From-scratch two-stratum split-plot ANOVA matching Eqs. (14.3)-(14.6)."""
    r_lv, a_lv, b_lv = np.unique(rep), np.unique(whole), np.unique(sub)
    r, a, b = len(r_lv), len(a_lv), len(b_lv)
    gm = float(np.mean(y))

    m_r = {rv: float(np.mean(y[rep == rv])) for rv in r_lv}
    m_a = {av: float(np.mean(y[whole == av])) for av in a_lv}
    m_b = {bv: float(np.mean(y[sub == bv])) for bv in b_lv}
    m_ra = {(rv, av): float(np.mean(y[(rep == rv) & (whole == av)])) for rv in r_lv for av in a_lv}
    m_ab = {(av, bv): float(np.mean(y[(whole == av) & (sub == bv)])) for av in a_lv for bv in b_lv}

    # Whole-plot stratum sums of squares
    ss_rep = a * b * sum((m_r[rv] - gm) ** 2 for rv in r_lv)
    ss_a = r * b * sum((m_a[av] - gm) ** 2 for av in a_lv)
    ss_wp = b * sum((m_ra[(rv, av)] - m_r[rv] - m_a[av] + gm) ** 2 for rv in r_lv for av in a_lv)

    # Subplot stratum sums of squares
    ss_b = r * a * sum((m_b[bv] - gm) ** 2 for bv in b_lv)
    ss_ab = r * sum((m_ab[(av, bv)] - m_a[av] - m_b[bv] + gm) ** 2 for av in a_lv for bv in b_lv)
    ss_tot = float(np.sum((y - gm) ** 2))
    ss_sp = ss_tot - ss_rep - ss_a - ss_wp - ss_b - ss_ab

    df_a, df_wp = a - 1, (r - 1) * (a - 1)
    df_b, df_ab, df_sp = b - 1, (a - 1) * (b - 1), a * (r - 1) * (b - 1)
    ms_a, ms_wp = ss_a / df_a, ss_wp / df_wp
    ms_b, ms_ab, ms_sp = ss_b / df_b, ss_ab / df_ab, ss_sp / df_sp

    return {
        "ss": {"rep": ss_rep, "A": ss_a, "WP": ss_wp, "B": ss_b, "AB": ss_ab, "SP": ss_sp},
        "ms": {"A": ms_a, "WP": ms_wp, "B": ms_b, "AB": ms_ab, "SP": ms_sp},
        "F_A": ms_a / ms_wp,
        "F_A_wrong": ms_a / ms_sp,
        "F_B": ms_b / ms_sp,
        "F_AB": ms_ab / ms_sp,
        "vc": {"whole_plot": max(0.0, (ms_wp - ms_sp) / b), "subplot": ms_sp},
    }


sc_sp = scratch_split_plot_anova(y_oven, rep_oven, temp_oven, rec_oven)
lib_sp = bl.split_plot_anova(y_oven, rep_oven, temp_oven, rec_oven)
lib_ss_map = {nm: s_val for nm, _, s_val in lib_sp["rows"]}

assert np.isclose(sc_sp["ss"]["WP"], lib_ss_map["whole-plot error"], atol=1e-11)
assert np.isclose(sc_sp["ss"]["SP"], lib_ss_map["subplot error"], atol=1e-11)
assert np.isclose(sc_sp["F_A"], lib_sp["tests"]["whole-plot factor"]["F"], atol=1e-12)
assert np.isclose(sc_sp["F_A_wrong"], lib_sp["wrong_whole_plot_test"]["F"], atol=1e-12)
assert np.isclose(sc_sp["F_B"], lib_sp["tests"]["subplot factor"]["F"], atol=1e-12)
assert np.allclose(
    [sc_sp["vc"]["whole_plot"], sc_sp["vc"]["subplot"]],
    [lib_sp["variance_components"]["whole_plot"], lib_sp["variance_components"]["subplot"]],
    atol=1e-12,
)

print(bl.anova_table(lib_sp))
print(f"\nEstimated variance components: sigma_WP^2 = {lib_sp['variance_components']['whole_plot']:.3f} pts^2, sigma_SP^2 = {lib_sp['variance_components']['subplot']:.3f} pts^2")
print(f"Correct temperature test: F(2, 4)  = {lib_sp['tests']['whole-plot factor']['F']:.3f}, p = {lib_sp['tests']['whole-plot factor']['p']:.4f}")
print(f"Wrong CRD-style test    : F(2, 18) = {lib_sp['wrong_whole_plot_test']['F']:.3f}, p = {lib_sp['wrong_whole_plot_test']['p']:.4g}")

# %% [markdown]
# **Walking Through the Printed Split-Plot ANOVA Table:**
# Read the seven rows printed by `blocking.anova_table(lib_sp)` above to see how the two error strata govern every statistical test:
# - **Why `replicate` and `whole-plot error` leave `F` and `p` blank:** Production days (`replicate`, $df = 2$ ) are randomization-restriction blocks rather than a randomized treatment, so no omnibus $F$ test is assigned to days; meanwhile, `whole-plot error` ( $df = 4$, $MS_{\text{WP}} = 27.449\text{ pts}^2$ ) is not an effect to be tested against subplot noise, but the *error denominator itself* for the upper stratum.
# - **Upper-stratum test of `whole-plot factor` (Oven Temperature):** Dividing $MS_A = 36.931$ by $MS_{\text{WP}} = 27.449$ yields $F_A = 1.345$ on $(2, 4)$ degrees of freedom ( $p = 0.3574$ ). Against day-to-day heat variability of $27.45\text{ pts}^2$, the observed temperature spread is completely consistent with random thermal-reset fluctuations—reversing the pseudoreplicated subplot-denominator ratio $F_{\text{wrong}} = 36.931 / 0.61858 = 59.70$ on $(2, 18)$ df ( $p = 1.14 \times 10^{-8}$ ).
# - **Lower-stratum tests of `subplot factor` (Recipe) and `whole x sub` (Temp-by-Recipe):** Inside shared heats, `subplot error` drops by a factor of $44.4$ to $MS_{\text{SP}} = 0.61858\text{ pts}^2$ on $18$ df. Tested against this sharp denominator, recipe differences are unmistakable ( $F_B = 18.011 / 0.61858 = 29.117, p < 10^{-4}$ ), while temperature-by-recipe interaction is negligible ( $F_{AB} = 0.8271 / 0.61858 = 1.337, p = 0.2919$ ).
#
# > **Numerical Watch-Outs:**
# > - **Default linear-regression ANOVA pools the two error strata:** Fitting `score ~ C(replicate) + C(temperature) * C(recipe)` in ordinary least-squares software lumps `SS_WP` ( $4$ df) and `SS_SP` ( $18$ df) into a single $22$ df residual error dominated by the $18$ small subplot degrees of freedom, testing temperature against an artificially deflated denominator. Always declare the random whole-plot identifier `(replicate, temperature)` explicitly or call `blocking.split_plot_anova`.
# > - **Blocked versus completely randomized whole plots:** `blocking.split_plot_anova` assumes whole plots are arranged in $r$ complete replicate blocks (days), giving $df_{\text{WP}} = (r - 1)(a - 1)$. If $r a$ oven heats are instead run in completely randomized order without day blocking, `SS_rep` merges into `SS_WP` on $a(r - 1)$ whole-plot error degrees of freedom. Never subtract a replicate-block sum of squares unless whole plots were physically grouped into blocks.
# > - **Severe whole-plot df scarcity at small replicate counts:** With $r = 3$ days and $a = 3$ temperatures, $df_{\text{WP}} = (3 - 1)(3 - 1) = 4$, whose $95\%$ critical quantile $F_{0.95; 2, 4} = 6.944$ is nearly double $F_{0.95; 2, 18} = 3.555$. Whenever the hard-to-change factor is of primary scientific interest, budget at least $r \ge 4$ to $6$ whole-plot replicates (or use fractional $2^{k_1}$ whole-plot resets).
# > - **Cross-stratum simple-effect standard errors:** Comparing two recipes at the *same* temperature ( $\bar{y} _{\cdot j k} - \bar{y} _{\cdot j k'}$ ) stays purely inside whole plots ( $\operatorname{SE} = \sqrt{2 MS_{\text{SP}} / r}$ on $df_{\text{SP}}$ ). However, comparing two temperatures for a *single* recipe ( $\bar{y} _{\cdot j k} - \bar{y} _{\cdot j' k}$ ) combines both strata with variance $\frac{2}{rb}\left[MS_{\text{WP}} + (b - 1)MS_{\text{SP}}\right]$, requiring `anova.satterthwaite` to compute valid fractional degrees of freedom.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Workflow A: Visualizing the Two Error Strata and Exact Tier-1 Pseudoreplication Verification
#
# On `oven_splitplot.csv`, `MS_WP` ( $27.45\text{ pts}^2$ on $4$ df) is *44.4 times larger* than `MS_SP` ( $0.619\text{ pts}^2$ on $18$ df), giving $\hat{\sigma}_{\text{WP}}^2 = 6.71\text{ pts}^2$ ( $\hat{\sigma}_{\text{WP}} = 2.59\text{ pts}$ ) versus $\hat{\sigma}_{\text{SP}}^2 = 0.619\text{ pts}^2$ ( $\hat{\sigma}_{\text{SP}} = 0.786\text{ pts}$, observed stratum SD ratio $\hat{\sigma} _{\text{WP}} / \hat{\sigma} _{\text{SP}} = 3.29$ ). Let us visualize all $9$ oven heats directly and benchmark the closed-form analytical pseudoreplication law in Equation (14.7) against $600$ trial Monte Carlo simulations across $\sigma_{\text{WP}} / \sigma_{\text{SP}} \in [0.0, 3.5]$.

# %%
# Benchmark analytical Eq. (14.7) vs Monte Carlo simulation for r = 3, a = 3, b = 4 under H0 (no temperature effect)
ratio_grid = np.linspace(0.0, 3.5, 8)
ratio_fine = np.linspace(0.0, 3.5, 140)
f_crit_sub = float(sf.f_ppf(0.95, 2, 18))
c_infl_fine = 1.0 + 4.0 * (ratio_fine**2)
exact_false_pos_fine = 100.0 * sf.f_sf(f_crit_sub / c_infl_fine, 2, 18)

mc_wrong, mc_right = [], []
n_mc_sp = 600
rep_idx_tpl = np.repeat(np.arange(3), 12)
wp_idx_tpl = np.tile(np.repeat(np.arange(3), 4), 3)
sp_idx_tpl = np.tile(np.arange(4), 9)

for idx_r, rat in enumerate(ratio_grid):
    sig_sp_sim = 0.786
    sig_wp_sim = rat * sig_sp_sim
    w_cnt = r_cnt = 0
    for k_sim in range(n_mc_sp):
        gs = R(20_000 + 1000 * idx_r + k_sim)
        eta_wp = gs.normal(0.0, sig_wp_sim, size=(3, 3))
        y_sim = 74.0 + eta_wp[rep_idx_tpl, wp_idx_tpl] + gs.normal(0.0, sig_sp_sim, size=36)
        res_s = bl.split_plot_anova(y_sim, rep_idx_tpl, wp_idx_tpl, sp_idx_tpl)
        r_cnt += res_s["tests"]["whole-plot factor"]["p"] < 0.05
        w_cnt += res_s["wrong_whole_plot_test"]["p"] < 0.05
    mc_right.append(100.0 * r_cnt / n_mc_sp)
    mc_wrong.append(100.0 * w_cnt / n_mc_sp)

exact_at_grid = 100.0 * sf.f_sf(f_crit_sub / (1.0 + 4.0 * (ratio_grid**2)), 2, 18)
assert np.max(np.abs(np.array(mc_wrong) - exact_at_grid)) < 4.5
assert float(np.array(mc_wrong)[ratio_grid >= 1.0][0]) > 45.0

obs_ratio = np.sqrt(lib_sp["variance_components"]["whole_plot"] / lib_sp["variance_components"]["subplot"])

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

# Panel (a): All 9 oven heats showing vertical whole-plot shifts vs consistent within-heat recipe ordering
day_colors = [COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]]
rec_markers = {"R1": "o", "R2": "s", "R3": "^", "R4": "D"}
for d_val in (1, 2, 3):
    sub_d = oven_df[oven_df["replicate"] == d_val]
    heat_means = sub_d.groupby("temperature")["score"].mean()
    t_vals = heat_means.index.to_numpy(dtype=float)
    offset = (d_val - 2) * 2.2
    axes[0].plot(t_vals + offset, heat_means.to_numpy(), "--", color=day_colors[d_val - 1], lw=1.4, label=f"Day {d_val} heat mean")
    for r_code, mk in rec_markers.items():
        pts_rc = sub_d[sub_d["recipe"] == r_code].sort_values("temperature")
        axes[0].scatter(pts_rc["temperature"].to_numpy(dtype=float) + offset, pts_rc["score"].to_numpy(), marker=mk, s=26, color=day_colors[d_val - 1], alpha=0.85)

axes[0].set_xlabel(r"Oven whole-plot temperature $T$ ($^\circ$C)")
axes[0].set_ylabel("Product quality score (pts)")
axes[0].set_xticks([160, 180, 200])
axes[0].set_ylim(65.5, 80.8)
axes[0].legend(loc="lower center", **leg_kw)
panel_label(axes[0], "(a)", "Nine whole-plot heats (R3 = ^)")

# Panel (b): Tier-1 analytical Eq. (14.7) vs Monte Carlo Type I error inflation
axes[1].plot(ratio_fine, exact_false_pos_fine, "-", color=COLORS["crimson"], lw=1.8, label="Exact Eq. (14.7) wrong test")
axes[1].scatter(ratio_grid, mc_wrong, marker="s", s=34, facecolor="white", edgecolor=COLORS["crimson"], lw=1.4, zorder=4, label="Monte Carlo wrong (CRD)")
axes[1].plot(ratio_grid, mc_right, "o-", color=COLORS["cobalt"], lw=1.7, label=r"Split-plot test ($MS_A / MS_{\mathrm{WP}}$)")
axes[1].axvline(obs_ratio, color=COLORS["plum"], ls=":", lw=1.3, label=rf"Oven data ratio $= {obs_ratio:.2f}$")
axes[1].axhline(5.0, color=COLORS["muted"], ls="--", lw=1.0)
axes[1].set_xlabel(r"Stratum SD ratio $\sigma_{\mathrm{WP}} / \sigma_{\mathrm{SP}}$ (-)")
axes[1].set_ylabel("Null Type I false-positive rate (%)")
axes[1].set_ylim(0.0, 100.0)
axes[1].legend(loc="lower right", bbox_to_anchor=(0.99, 0.12), **leg_kw)
panel_label(axes[1], "(b)", "Whole-plot pseudoreplication")

show_figure(fig, "ch14_oven_strata_and_pseudoreplication")

# %% [markdown]
# ### Workflow B: Precision Asymmetry, Cross-Stratum Contrasts, and Power Allocation
#
# Let us compare the $95\%$ contrast intervals for oven temperatures (whole-plot stratum, $df_{\text{WP}} = 4$ ) versus dough recipes (subplot stratum, $df_{\text{SP}} = 18$ ), and also derive the **cross-stratum standard error** when comparing two temperatures *at a single fixed recipe* (say $\bar{y} _{\cdot, 180, \text{R3}} - \bar{y} _{\cdot, 160, \text{R3}}$ ):
# 1. From Equation (14.1), averaging over $r$ replicate days at fixed temperature $j$ and fixed recipe $k$ leaves error $\bar{\eta} _{\cdot j} + \bar{\varepsilon} _{\cdot j k}$, which has variance $(\sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2) / r$. Subtracting two independent heats $j \neq j'$ doubles that variance to $\frac{2}{r}(\sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2)$.
# 2. Re-expressing $\sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2$ in terms of the unbiased stratum expectations $\mathbb{E}[MS_{\text{WP}}] = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2$ and $\mathbb{E}[MS_{\text{SP}}] = \sigma_{\text{SP}}^2$ gives
#
#    $$
#    \sigma_{\text{WP}}^2 + \sigma_{\text{SP}}^2 = \frac{1}{b}\left(\sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2\right) + \frac{b - 1}{b}\sigma_{\text{SP}}^2 = \frac{1}{b}\mathbb{E}[MS_{\text{WP}}] + \frac{b - 1}{b}\mathbb{E}[MS_{\text{SP}}].
#    $$
#
# 3. For $b = 4$ co-baked recipes per heat, passing `[ms_wp_obs, ms_sp_obs]` with `weights=[1/4, 3/4]` into `anova.satterthwaite` yields $M_{\text{cross}} = \frac{1}{4}MS_{\text{WP}} + \frac{3}{4}MS_{\text{SP}}$ and fractional degrees of freedom $\hat{\nu}_{\text{cross}}$, so $\operatorname{SE}(\bar{y} _{\cdot j k} - \bar{y} _{\cdot j' k}) = \sqrt{2 M_{\text{cross}} / r}$. We then use `special.ncf_cdf` to compute exact statistical power for detecting a $\Delta = 3.0\text{ pts}$ shift as replicate days $r$ grow from $2$ to $10$.

# %%
ms_wp_obs = lib_sp["ms"]["whole-plot error"]
ms_sp_obs = lib_sp["ms"]["subplot error"]
sig2_wp_obs = lib_sp["variance_components"]["whole_plot"]
sig2_sp_obs = lib_sp["variance_components"]["subplot"]

t_means = oven_df.groupby("temperature")["score"].mean()
r_means = oven_df.groupby("recipe")["score"].mean()

se_temp_diff = np.sqrt(2.0 * ms_wp_obs / 12.0)  # 3 days * 4 recipes = 12 cakes per temperature
se_rec_diff = np.sqrt(2.0 * ms_sp_obs / 9.0)    # 3 days * 3 temps = 9 heats per recipe
hw_temp = float(sf.t_ppf(0.975, 4)) * se_temp_diff
hw_rec = float(sf.t_ppf(0.975, 18)) * se_rec_diff

# Also compute Satterthwaite cross-stratum SE for comparing 180 C vs 160 C at fixed recipe R3
sat_cross = an.satterthwaite([ms_wp_obs, ms_sp_obs], [4, 18], weights=[1.0 / 4.0, 3.0 / 4.0])
se_cross = np.sqrt(2.0 * sat_cross["ms"] / 3.0)
print(f"Pairwise SE (pts): Temperature = {se_temp_diff:.3f} (95% HW = +-{hw_temp:.2f}) | Recipe = {se_rec_diff:.3f} (95% HW = +-{hw_rec:.2f})")
print(f"Cross-stratum T diff at fixed recipe: SE = {se_cross:.3f} pts on Satterthwaite nu = {sat_cross['df']:.2f} df")

# Exact power to detect a max-min spread of Delta = 3.0 pts (effect vector [-1.5, 0, +1.5] for a=3; [-1.5, 0, 0, +1.5] for b=4)
r_days = np.arange(2, 11)
delta_shift = 3.0
sum_alpha2 = 2.0 * (0.5 * delta_shift) ** 2  # two extreme levels separated by Delta = 3.0 pts

pow_wp_b4, pow_wp_b8, pow_sp_b4 = [], [], []
for rv in r_days:
    # Whole-plot power with b = 4 subplots/heat
    df1_w, df2_w = 2, int((rv - 1) * 2)
    lam_w4 = (rv * 4 * sum_alpha2) / (sig2_sp_obs + 4.0 * sig2_wp_obs)
    fc_w = float(sf.f_ppf(0.95, df1_w, df2_w))
    pow_wp_b4.append(100.0 * (1.0 - float(sf.ncf_cdf(fc_w, df1_w, df2_w, lam_w4))))

    # Whole-plot power if subplots per heat are doubled to b = 8 (same r oven heats)
    lam_w8 = (rv * 8 * sum_alpha2) / (sig2_sp_obs + 8.0 * sig2_wp_obs)
    pow_wp_b8.append(100.0 * (1.0 - float(sf.ncf_cdf(fc_w, df1_w, df2_w, lam_w8))))

    # Subplot power with b = 4 recipes
    df1_s, df2_s = 3, int(3 * (rv - 1) * 3)
    lam_s4 = (rv * 3 * sum_alpha2) / sig2_sp_obs
    fc_s = float(sf.f_ppf(0.95, df1_s, df2_s))
    pow_sp_b4.append(100.0 * (1.0 - float(sf.ncf_cdf(fc_s, df1_s, df2_s, lam_s4))))

fig, axes = figure(1, 2)

comp_names = [r"$180 - 160\,^\circ$C (WP)", r"$200 - 160\,^\circ$C (WP)", r"$200 - 180\,^\circ$C (WP)", "R3 - R1 (SP)", "R3 - R2 (SP)", "R3 - R4 (SP)"]
comp_ests = np.array(
    [
        t_means[180] - t_means[160],
        t_means[200] - t_means[160],
        t_means[200] - t_means[180],
        r_means["R3"] - r_means["R1"],
        r_means["R3"] - r_means["R2"],
        r_means["R3"] - r_means["R4"],
    ]
)
comp_hws = np.array([hw_temp, hw_temp, hw_temp, hw_rec, hw_rec, hw_rec])
y_pos = np.arange(len(comp_names))

axes[0].axvline(0.0, color=COLORS["muted"], ls=":", lw=1.0)
axes[0].errorbar(comp_ests[:3], y_pos[:3], xerr=comp_hws[:3], fmt="s", color=COLORS["crimson"], capsize=3.5, label=r"Whole-plot ($df = 4$)")
axes[0].errorbar(comp_ests[3:], y_pos[3:], xerr=comp_hws[3:], fmt="o", color=COLORS["cobalt"], capsize=3.5, label=r"Subplot ($df = 18$)")
axes[0].axhline(2.5, color=COLORS["ink"], lw=0.7, ls="--")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(comp_names)
axes[0].set_xlabel(r"Estimated score difference $\pm$ 95% CI (pts)")
axes[0].set_xlim(-10.8, 10.8)
axes[0].set_ylim(-0.5, 5.75)
axes[0].legend(loc="upper left", **leg_kw)
panel_label(axes[0], "(a)", "Two-stratum confidence intervals")

axes[1].plot(r_days, pow_sp_b4, "o-", color=COLORS["cobalt"], lw=1.8, label=r"Subplot factor ($b = 4$)")
axes[1].plot(r_days, pow_wp_b4, "s-", color=COLORS["crimson"], lw=1.8, label=r"Whole-plot factor ($b = 4$)")
axes[1].plot(r_days, pow_wp_b8, "^--", color=COLORS["coral"], lw=1.6, label=r"Whole-plot factor (double $b = 8$)")
axes[1].axhline(80.0, color=COLORS["muted"], ls=":", lw=1.1, label="80% target power")
axes[1].set_xlabel(r"Replicate production days $r$ (-)")
axes[1].set_ylabel(r"Exact power for $\Delta = 3.0$ pts (%)")
axes[1].set_xticks(r_days)
axes[1].set_ylim(0.0, 105.0)
axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 0.77), **leg_kw)
panel_label(axes[1], "(b)", "Power: more trays vs more heats")

show_figure(fig, "ch14_precision_and_design_allocation")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)** plots all $36$ observations across the nine oven heats (Day 1 indigo, Day 2 cerulean, Day 3 crimson). On Day 3 at $200\text{ }^\circ\text{C}$, the entire 4-tray heat dropped by $\approx 5\text{ pts}$ relative to Days 1 and 2 ( $\eta_{3,200}$ ), yet inside all nine heats Recipe `R3` (upward triangle) sits consistently at the top of its 4-tray cluster. That separation produces $MS_{\text{WP}} = 27.45$ versus $MS_{\text{SP}} = 0.619\text{ pts}^2$ (a $44.4$ fold mean-square ratio).
# - **Figure 1(b)** benchmarks Equation (14.7) (solid crimson curve) against $600$ trial Monte Carlo realizations (open squares). Even $\sigma_{\text{WP}} / \sigma_{\text{SP}} = 1.0$ inflates false positives past $50\%$; at the oven dataset's observed ratio ( $3.29$, dotted plum line), naive CRD analysis falsely rejects a null temperature $92\%$ of the time, whereas the valid split-plot $F$ test (cobalt) holds $5\%$.
# - **Figure 2(a)** contrasts individual $95\%$ confidence bars across strata: whole-plot temperature differences carry $\pm 5.94\text{ pts}$ uncertainty bars (all overlapping zero), whereas subplot recipe differences carry $\pm 0.78\text{ pts}$ bars, proving cleanly that Recipe `R3` outperforms `R1`, `R2`, and `R4` by $2.2$ to $3.2\text{ pts}$.
# - **Figure 2(b)** shows why stuffing more trays into each oven heat (`double b = 8`, coral dashed curve) barely lifts whole-plot temperature power by $1\%$: in $\lambda_{\text{WP}} = rb\sum\alpha_j^2 / (\sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2)$, $b$ cancels out once $b\sigma_{\text{WP}}^2 \gg \sigma_{\text{SP}}^2$. Only running additional independent oven heats (increasing $r$ ) raises whole-plot power.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# 1. **Unrecorded sequential run grouping ("accidental split-plotting"):** When a technician sorts a randomized factorial sheet by oven temperature to avoid thermal resets, a planned CRD becomes an *unreplicated* split-plot ( $df_{\text{WP}} = 0$ ), leaving whole-plot effects untestable. Always audit chronological execution logs before analysis.
# 2. **Confusing split-plot designs with strip-plot designs:** If $b$ recipes are mixed in one batch vat per day and baked across $a$ sequential oven heats, both factors are restricted across orthogonal strips, creating three error strata ( $MS_{R \times A}$, $MS_{R \times B}$, and $MS_{R \times A \times B}$ ). Reserve `split_plot_anova` for nested subplot randomization within each whole plot.
# 3. **Assigning the primary unknown factor to the whole plot out of convenience:** Whenever a moderately inconvenient factor is the primary effect of interest, either pay the reset cost for full randomization or budget $r \ge 5$ whole-plot replicate blocks.
#
# ### Key Takeaways
#
# - **Hard-to-change factors** induce restricted randomization with two sizes of experimental unit: whole plots (error variance $\sigma_{\text{WP}}^2$ ) and subplots (error variance $\sigma_{\text{SP}}^2$ ).
# - Test whole-plot main effects against $MS_{\text{WP}}$ on $(r-1)(a-1)$ df, and test both subplot main effects and **whole-by-subplot interactions** against $MS_{\text{SP}}$ on $a(r-1)(b-1)$ df.
# - Testing whole-plot effects against $MS_{\text{SP}}$ scales the null $F$ distribution by $1 + b\sigma_{\text{WP}}^2 / \sigma_{\text{SP}}^2$, inflating Type I error past $40\%$ to $90\%$.
# - Increasing subplots $b$ sharpens subplot and interaction estimates, but whole-plot precision scales with total independent whole-plot resets $r a$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why is the Temperature-by-Recipe interaction (AB) tested against the small subplot error MS_SP even though Temperature is a whole-plot factor?</strong></summary>
#
# An interaction asks whether the difference between two recipes (say `R3 - R1`) changes when we move from $160\text{ }^\circ\text{C}$ to $200\text{ }^\circ\text{C}$. Inside any single $160\text{ }^\circ\text{C}$ oven heat $(i, 160)$, both `R3` and `R1` experience the *exact same* whole-plot thermal error $\eta_{i,160}$, so their difference $y_{i,160,\text{R3}} - y_{i,160,\text{R1}} = (\beta_{\text{R3}} - \beta_{\text{R1}}) + [(\alpha\beta) _{160,\text{R3}} - (\alpha\beta) _{160,\text{R1}}] + (\varepsilon_{i,160,\text{R3}} - \varepsilon_{i,160,\text{R1}})$ cancels $\eta_{i,160}$ completely. Comparing those within-heat differences across temperatures therefore depends only on $\sigma_{\text{SP}}^2$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: A technician sorts a planned 16-run 2^4 factorial by Factor A and runs all 8 (-1) runs on Monday morning in one autoclave cycle and all 8 (+1) runs on Monday afternoon in a second cycle. Can Factor A be tested validly?</strong></summary>
#
# No. Only two whole plots (two autoclave cycles) were executed—one at $A = -1$ and one at $A = +1$ —leaving zero replicate autoclave cycles at the same temperature ( $df_{\text{WP}} = 0$ ). Factor $A$ is 100% confounded with the difference between the morning and afternoon autoclave cycles, whereas $B, C, D$ and all $AX$ interactions remain estimable in the subplot stratum if randomized within each cycle.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Compared with a Completely Randomized Design (CRD) of the same total run size N = 36, can a split-plot design actually provide HIGHER power for the subplot factor?</strong></summary>
#
# Yes. In a CRD across $36$ independent oven heats, heat-to-heat variance $\sigma_{\text{WP}}^2$ enters *every* observation independently, giving error variance $\hat{\sigma} _{\text{CRD}}^2 = \hat{\sigma} _{\text{WP}}^2 + \hat{\sigma} _{\text{SP}}^2 = 6.71 + 0.62 = 7.33\text{ pts}^2$ for all factors. Grouping the $4$ recipes inside shared oven heats acts as complete blocking for the recipes, stripping $\sigma_{\text{WP}}^2$ out of the subplot stratum and dropping recipe error variance to $\hat{\sigma}_{\text{SP}}^2 = 0.62\text{ pts}^2$ —an $11.8\times$ variance reduction for recipes and recipe-by-temperature interactions.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Formulate the exact Generalized Least Squares (GLS) estimator $\hat{\boldsymbol{\gamma}}_{\text{GLS}} = (\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{y}$ and its covariance $(\mathbf{X}^{\top}\boldsymbol{\Sigma}^{-1}\mathbf{X})^{-1}$ in pure NumPy on `oven_splitplot.csv`, constructing the $36 \times 36$ block-diagonal compound-symmetry covariance matrix $\boldsymbol{\Sigma} = \hat{\sigma} _{\text{SP}}^2 \mathbf{I} _{36} + \hat{\sigma} _{\text{WP}}^2 \mathbf{Z} _{\text{WP}}\mathbf{Z} _{\text{WP}}^{\top}$ from the REML/ANOVA variance components ( $\hat{\sigma} _{\text{WP}}^2, \hat{\sigma} _{\text{SP}}^2$ ) where $\mathbf{Z}_{\text{WP}} \in \{0, 1\}^{36 \times 9}$ is the 9-heat incidence matrix. Verify to machine precision (`atol=1e-11`) that the GLS Wald statistics $\hat{\boldsymbol{\gamma}} _S^{\top} [\operatorname{Cov}(\hat{\boldsymbol{\gamma}}) _S]^{-1} \hat{\boldsymbol{\gamma}} _S / df_S$ for whole-plot temperature ( $df = 2$ ), subplot recipe ( $df = 3$ ), and temperature-by-recipe interaction ( $df = 6$ ) equal the exact `blocking.split_plot_anova` $F$ statistics.
# 2. **[Diagnose]** Simulate $500$ realizations of an $r = 3, a = 3, b = 4$ split-plot experiment where true whole-plot variance is identically *zero* ( $\sigma_{\text{WP}}^2 = 0$, $\sigma_{\text{SP}} = 0.8\text{ pts}$ ) and a real linear temperature effect $\boldsymbol{\alpha} = (-0.6, 0.0, +0.6)\text{ pts}$ exists. Quantify the statistical power of the valid split-plot test ( $F_A = MS_A / MS_{\text{WP}}$ on $(2, 4)$ df) versus the CRD subplot-denominator test ( $F_{\text{wrong}}$ on $(2, 18)$ df), confirm the exact theoretical power values via `special.ncf_cdf`, and explain why pooling $MS_{\text{WP}}$ into $MS_{\text{SP}}$ after glancing at the data ("preliminary-test pooling") still inflates Type I error when true $\sigma_{\text{WP}}^2 > 0$.
# 3. **[Extend]** In industrial $2^k$ screening with hard-to-change factors, *fractional factorial split-plot (FFSP)* designs execute $n_{\text{WP}}$ whole-plot resets on $k_1$ hard-to-change factors ( $A, B$ ) and $n_{\text{SP}}$ subplot runs per whole plot on $k_2$ easy-to-change factors ( $C, D$ ). Construct a 16-run $2^2 \times 2^2$ split-plot factorial replicated across $r = 2$ blocks ( $N = 32$ runs, $8$ whole plots of $4$ subplots each) with active effects $A = +3.0, C = +2.0, AC = +2.5$, $\sigma_{\text{WP}} = 2.0$, and $\sigma_{\text{SP}} = 0.6$. Derive and verify in NumPy the two distinct factorial-effect standard errors $\operatorname{SE}(\hat{E} _{\text{WP}}) = 2\sqrt{(\sigma_{\text{SP}}^2 + 4\sigma_{\text{WP}}^2)/N}$ for $\{A, B, AB\}$ versus $\operatorname{SE}(\hat{E} _{\text{SP}}) = 2\sqrt{\sigma_{\text{SP}}^2 / N}$ for $\{C, D, CD, AC, AD, BC, BD, \dots\}$, showing why plotting all $15$ effects on a single half-normal plot misidentifies noise whole-plot contrasts as active effects.
#
# Full worked solutions with verification plots are available in [Worked Solutions](../solutions/14_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., & Jones, S. (1992). Split-plot designs for robust product experimentation. *Journal of Applied Statistics*, 19(1), 3-26.
# - Goos, P., & Vandebroek, M. (2003). D-optimal split-plot designs with given numbers and sizes of whole plots. *Technometrics*, 45(3), 235-245.
# - Jones, B., & Nachtsheim, C. J. (2009). Split-plot designs: What, why, and how. *Journal of Quality Technology*, 41(4), 340-361.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed.). Wiley, Chapter 14.
