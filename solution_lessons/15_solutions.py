# %% [markdown]
# # 15 · Worked Solutions — Mixture Experiments
#
# Companion self-study worked solutions to the exercises in [Chapter 15](../notebooks/15_mixture_experiments.ipynb). Every exercise is written as a complete tutorial walking step by step from the engineering goal and linear-model derivation through annotated NumPy/`engdoe.mixture` verification code, line-by-line interpretation of the printed tables, and a visual reading guide for the diagnostic figures.

# %% [markdown]
# ## Exercise 1 — [Verify] Testing ternary synergy with the special-cubic Scheffé model
#
# ### Problem Goal and Engineering Strategy
#
# In formulation work, chemists frequently wonder whether three ingredients create a genuine three-way mutual synergy (for example, solvent aiding resin flow *only* when titanium-dioxide pigment particles are present simultaneously) or whether pairwise binary interactions explain the entire cured-hardness surface. Adding unnecessary cubic terms to a small 12-blend constrained dataset rapidly consumes residual degrees of freedom and inflates prediction variance across the feasible polygon. Our strategy is to treat the 6-term quadratic Scheffé polynomial as a reduced null model nested inside the 7-term special-cubic Scheffé polynomial, compute the extra-sum-of-squares partial $F$ ratio from their residual sums of squares, and verify its algebraic equivalence to the squared t-statistic of the single added ternary term $\hat{\beta}_{123}^{\ast}$.
#
# ### Step-by-Step Mathematical Derivation
#
# On the three-component simplex $\mathcal{S}_2$ ( $x_1 + x_2 + x_3 = 1$ ), Scheffé's canonical quadratic model $\mathcal{M}_0$ has $p_0 = 6$ parameters ( $\beta_1^{\ast}, \beta_2^{\ast}, \beta_3^{\ast}, \beta_{12}^{\ast}, \beta_{13}^{\ast}, \beta_{23}^{\ast}$ ). Appending the ternary product column $m_{u,7} = x_{u1} x_{u2} x_{u3}$ yields Scheffé's special-cubic model $\mathcal{M}_1$ with $p_1 = 7$ parameters:
#
# $$
# \eta_{\text{sc}}(\mathbf{x}) = \sum_{i=1}^3 \beta_i^{\ast} x_i + \sum_{1 \le i < j \le 3} \beta_{ij}^{\ast} x_i x_j + \beta_{123}^{\ast} x_1 x_2 x_3.
# $$
#
# Physically, $\beta_{123}^{\ast}$ vanishes along every binary edge ( $x_k = 0$ ) and reaches its maximum weight $(1/3)^3 = 1/27$ at the simplex centroid $(1/3, 1/3, 1/3)$, so $\beta_{123}^{\ast} = 27\left[\eta(1/3, 1/3, 1/3) - \eta_{\text{quad}}(1/3, 1/3, 1/3)\right]$. Across $n = 12$ mass-renormalized blends, $\mathcal{M}_0$ leaves $df_{\text{quad}} = 12 - 6 = 6$ residual degrees of freedom and $\mathcal{M}_1$ leaves $df_{\text{sc}} = 12 - 7 = 5$. Under Gaussian errors $\varepsilon_u \sim \mathcal{N}(0, \sigma^2)$ and $H_0: \beta_{123}^{\ast} = 0$, the extra sum of squares $SS_{\text{extra}} = RSS_{\text{quad}} - RSS_{\text{sc}}$ carries $p_1 - p_0 = 1$ degree of freedom and is independent of $RSS_{\text{sc}}$, giving the exact partial $F$ test:
#
# $$
# F = \frac{(RSS_{\text{quad}} - RSS_{\text{sc}}) / (p_1 - p_0)}{RSS_{\text{sc}} / df_{\text{sc}}} = \frac{RSS_{\text{quad}} - RSS_{\text{sc}}}{RSS_{\text{sc}} / 5} \sim F_{1, 5}.
# $$
#
# By orthogonal projection of the added column $\mathbf{m}_7$ off the quadratic column space $\operatorname{col}(\mathbf{M}_0)$ — writing $\mathbf{m} _{7 \perp} = (\mathbf{I} - \mathbf{P} _0)\mathbf{m} _7$ — standard linear-model geometry gives $\hat{\beta} _{123}^{\ast} = \frac{\mathbf{m} _{7 \perp}^{\top}\mathbf{y}}{\lVert \mathbf{m} _{7 \perp} \rVert_2^2}$, $RSS_{\text{quad}} - RSS_{\text{sc}} = (\hat{\beta} _{123}^{\ast})^2 \lVert \mathbf{m} _{7 \perp} \rVert_2^2$, and $\operatorname{SE}(\hat{\beta} _{123}^{\ast})^2 = \frac{RSS_{\text{sc}} / df_{\text{sc}}}{\lVert \mathbf{m} _{7 \perp} \rVert_2^2}$, proving the exact single-degree-of-freedom identity
#
# $$
# F = \frac{(\hat{\beta}_{123}^{\ast})^2 \lVert \mathbf{m}_{7 \perp} \rVert_2^2}{RSS_{\text{sc}} / df_{\text{sc}}} = \left(\frac{\hat{\beta}_{123}^{\ast}}{\operatorname{SE}(\hat{\beta}_{123}^{\ast})}\right)^2 = t_{123}^2.
# $$

# %%
from engdoe import datasets, linmod, mixture as mx, special as sf

# Load the 12-blend constrained polyurethane coating dataset
cm = pd.read_csv(datasets.path("coating_mixture.csv"), comment="#")
X_raw = cm[["resin", "solvent", "pigment"]].to_numpy(float)
y_hard = cm["hardness"].to_numpy(float)

# Fit nested quadratic (p = 6) and special-cubic (p = 7) Scheffe models with mass closure enforced
fit_q = mx.fit(X_raw, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=True)
fit_sc = mx.fit(X_raw, y_hard, "special_cubic", ["resin", "solvent", "pigment"], normalize=True)

# Extra-sum-of-squares partial F statistic on (1, df_sc = 5) degrees of freedom
F_partial = ((fit_q["rss"] - fit_sc["rss"]) / 1.0) / (fit_sc["rss"] / fit_sc["df_resid"])
p_partial = float(sf.f_sf(F_partial, 1, fit_sc["df_resid"]))
t_ternary = float(fit_sc["t"][-1])

assert np.isclose(F_partial, t_ternary**2, rtol=1e-10, atol=1e-10), "Single-df partial F must equal t^2"
assert p_partial > 0.25, "Ternary special-cubic term must be statistically non-significant"

print(
    f"Quadratic RSS = {fit_q['rss']:.4f} (df = {fit_q['df_resid']}); "
    f"Special-cubic RSS = {fit_sc['rss']:.4f} (df = {fit_sc['df_resid']})"
)
print(
    f"Ternary coef beta_123* = {fit_sc['coef'][-1]:.2f} +/- {fit_sc['se'][-1]:.2f} Shore D "
    f"(t = {t_ternary:.3f}, partial F = {F_partial:.3f}, p = {p_partial:.3f})"
)

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Reading the two printed lines step by step confirms why parsimony wins here:
#
# 1. Negligible $RSS$ reduction: Adding $x_1 x_2 x_3$ lowers the residual sum of squares by only $5.4176 - 4.9908 = 0.4268\text{ Shore D}^2$ against a special-cubic mean square error of $4.9908 / 5 = 0.9982\text{ Shore D}^2$ (notice that residual variance $\hat{\sigma}^2$ actually *increases* slightly from $5.4176 / 6 = 0.9029$ to $0.9982\text{ Shore D}^2$ when a degree of freedom is spent on noise).
# 2. Exact $F = t^2$ check and extreme collinearity: Squaring $t_{123} = -0.654$ gives $(-0.6542)^2 = 0.428 = F_{\text{partial}}$, yielding $p = 0.542 \gg 0.25$. Why is $\operatorname{SE}(\hat{\beta}_{123}^{\ast}) = 301.93\text{ Shore D}$ larger than the estimate $-197.45\text{ Shore D}$ itself? Across our bounded coating hexagon ( $0.30 \le x_1 \le 0.70$, $0.10 \le x_2 \le 0.50$, $0.05 \le x_3 \le 0.30$ ), the product $x_1 x_2 x_3$ varies only between $0.011$ and $0.036$, making it nearly collinear with the three binary columns $x_i x_j$. Retaining $\beta_{123}^{\ast}$ would degrade interior prediction precision without capturing real chemistry; the 6-term quadratic model is retained.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Weighing-slip transcription vs. actual charge error
#
# ### Problem Goal and Engineering Strategy
#
# Row 7 of `coating_mixture.csv` (`blend = 7`) records `(0.450, 0.230, 0.300)` with cured hardness $40.32\text{ Shore D}$, summing to $0.980$ while all other 11 rows sum to $1.000$ exactly. Before discarding an expensive cured batch, a formulation engineer audits the bench logbook against two competing physical hypotheses:
#
# - Hypothesis A (actual solvent under-charge): The technician poured $45.0\text{ g}$ resin, $23.0\text{ g}$ solvent (stopping $2.0\text{ g}$ short), and $30.0\text{ g}$ pigment, curing $98.0\text{ g}$ of wet paint. Dividing by actual batch mass $98.0\text{ g}$ recovers the true cured fractions $\mathbf{x}_7^{(A)} = (0.4592, 0.2347, 0.3061)$.
# - Hypothesis B (logbook transcription typo): The technician poured the planned $25.0\text{ g}$ of solvent (targeting the exact Piepel midpoint $(0.450, 0.250, 0.300)$ of the upper-pigment edge $x_3 = 0.30$ between vertices $(0.30, 0.40, 0.30)$ and $(0.60, 0.10, 0.30)$ ), curing $100.0\text{ g}$ at $\mathbf{x}_7^{(B)} = (0.450, 0.250, 0.300)$, and merely typed `0.230` into the spreadsheet.
#
# We compare both mass-closed fits against the naive unnormalized fit (`normalize=False`) to diagnose how breaking $\sum x_i = 1$ in a single row corrupts linear-model subspace detection, $TSS$, and $R^2$.
#
# ### Step-by-Step Mathematical Derivation
#
# In canonical Scheffé regression $\mathbf{y} = \mathbf{M}\boldsymbol{\beta}^{\ast} + \boldsymbol{\varepsilon}$, summing the three linear columns of $\mathbf{M}$ gives the row-sum vector $\mathbf{s} = \mathbf{M} _{:,1} + \mathbf{M} _{:,2} + \mathbf{M} _{:,3} = (\sum_{i=1}^3 x_{1i}, \dots, \sum_{i=1}^3 x_{12,i})^{\top}$.
#
# 1. When mass closure holds ( $\mathbf{s} = \mathbf{1}_{12}$ under Hypotheses A and B): The constant vector $\mathbf{1}_{12}$ lies strictly inside $\operatorname{col}(\mathbf{M})$. Thin SVD $\mathbf{M} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^{\top}$ yields projection residual $\lVert \mathbf{1} _{12} - \mathbf{U}\mathbf{U}^{\top}\mathbf{1} _{12} \rVert_2 \approx 0$, so `linmod.fit` sets `has_intercept_subspace = True` and evaluates centered $TSS_{\text{c}} = \sum_{u=1}^{12}(y_u - \bar{y})^2$ on $n - 1 = 11$ degrees of freedom.
# 2. When Blend 7 is left unclosed ( $s_7 = 0.980 \ne 1$ ): Now $\mathbf{s} = (1, \dots, 0.980, \dots, 1)^{\top} \ne \mathbf{1}_{12}$, and no combination of quadratic columns can reconstruct $\mathbf{1}_{12}$ cleanly across all 12 rows. SVD flags `has_intercept_subspace = False`, switching $TSS$ from centered $\sum (y_u - \bar{y})^2$ to uncentered $\sum y_u^2 = TSS_{\text{c}} + 12 \bar{y}^2$. Because $12 \bar{y}^2 \approx 12(37.89)^2 \approx 17{,}232\text{ Shore D}^2$ dwarfs $TSS_{\text{c}} = 140.28\text{ Shore D}^2$, reported $R^2 = 1 - RSS / TSS$ jumps artificially above $0.999$.

# %%
lower_coat, upper_coat = [0.30, 0.10, 0.05], [0.70, 0.50, 0.30]

# Hypothesis A: actual 23.0 g solvent charge into 98.0 g total batch -> renormalize row 7 by 0.980
X_hyp_A = X_raw / X_raw.sum(axis=1, keepdims=True)

# Hypothesis B: spreadsheet typo for 0.250 solvent on Blend 7 (all 11 other rows already sum to 1.000 exactly)
X_hyp_B = X_raw.copy()
X_hyp_B[6] = [0.450, 0.250, 0.300]
assert np.allclose(X_hyp_B.sum(axis=1), 1.0, atol=1e-12), "Restoring Blend 7 to [0.450, 0.250, 0.300] closes all 12 rows"

fit_raw = mx.fit(X_raw, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)
fit_A = mx.fit(X_hyp_A, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)
fit_B = mx.fit(X_hyp_B, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)

assert not fit_raw["has_intercept_subspace"] and fit_raw["tss"] > 17000.0, "Unclosed blend 7 breaks 1 in col(M) and triggers uncentered TSS"
assert fit_A["has_intercept_subspace"] and fit_B["has_intercept_subspace"], "Both mass-closed hypotheses must restore centered TSS"

grid_full = mx.simplex_grid(80)
feas_mask = np.all((grid_full >= np.array(lower_coat) - 1e-9) & (grid_full <= np.array(upper_coat) + 1e-9), axis=1)
grid_feas = grid_full[feas_mask]

pred_A = mx.predict(fit_A, grid_feas)["mean"]
pred_B = mx.predict(fit_B, grid_feas)["mean"]
max_diff_AB = float(np.max(np.abs(pred_A - pred_B)))
assert max_diff_AB < 0.30, "Both mass-closed hypotheses must agree within 0.30 Shore D across the feasible polygon"

table(
    [
        ("Unnormalized (sum=0.98)", fit_raw["tss"], fit_raw["r2"], fit_raw["sigma"], fit_raw["simplex_max_deviation"]),
        ("Hypothesis A (renormalized)", fit_A["tss"], fit_A["r2"], fit_A["sigma"], fit_A["simplex_max_deviation"]),
        ("Hypothesis B (0.250 typo)", fit_B["tss"], fit_B["r2"], fit_B["sigma"], fit_B["simplex_max_deviation"]),
    ],
    ["data treatment", "TSS (Shore D^2)", "reported R^2", "sigma (Shore D)", "max |sum(x) - 1|"],
    "%.4f",
)
print(
    f"Blend 7 residual (Shore D): unnormalized = {fit_raw['resid'][6]:+.3f}, "
    f"Hyp A = {fit_A['resid'][6]:+.3f}, Hyp B = {fit_B['resid'][6]:+.3f}"
)
print(f"Maximum predicted hardness discrepancy |eta_A - eta_B| across feasible polygon: {max_diff_AB:.3f} Shore D")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Look closely at what changes — and what *does not* change — across the three rows of the diagnostic table:
#
# 1. Total sum-of-squares jump vs. nearly constant residual SD: Leaving Blend 7 unclosed (`max |sum(x) - 1| = 0.0200`) inflates $TSS$ 124-fold from centered `140.2821 Shore D^2` to uncentered `17,372.6544 Shore D^2` and reports a counterfeit $R^2 = 0.9997$ instead of the honest centered $R^2 = 0.9614$ (Hyp A) or $0.9622$ (Hyp B). Meanwhile, residual SD barely moves (`0.9511` vs. `0.9502` and `0.9399 Shore D`), and Blend 7's own residual flips sign modestly from `+0.265 Shore D` (unnormalized) to `-0.254 Shore D` (Hyp A) and `-0.068 Shore D` (Hyp B) because least squares tilts the pure-pigment parameter by nearly $6\text{ Shore D}$ to absorb the missing $0.020$ mass fraction. That is why a residual plot alone will *not* warn you of a broken simplex constraint — you must audit row sums directly before fitting.
# 2. Robustness across Hypotheses A and B inside the feasible window: Because $(0.4592, 0.2347, 0.3061)$ and $(0.450, 0.250, 0.300)$ differ by only $0.015$ in solvent fraction, both properly closed surfaces agree within *`0.173 Shore D`* across every point of the feasible coating polygon — less than one-fifth of the $0.95\text{ Shore D}$ experimental repeatability noise.

# %% [markdown]
# ## Exercise 3 — [Extend] D-optimal 10-blend constrained mixture design via point exchange
#
# ### Problem Goal and Engineering Strategy
#
# Running all $6$ McLean–Anderson vertices, $6$ Piepel edge midpoints, and $1$ interior centroid plus pure-error replicates would require $16\text{--}18$ coating batches. Suppose autoclave curing capacity caps the experiment at $N = 10$ blends to estimate the $p = 6$ quadratic Scheffé parameters while still furnishing internal pure-error degrees of freedom ( $df_{\text{PE}} \ge 2$ ). We unite the $6$ extreme vertices and $7$ `mx.face_centroids` outputs into a $13$ blend candidate pool and implement a multi-start Fedorov point-exchange optimizer maximising $\log\det(\mathbf{M}^{\top}\mathbf{M})$ with candidate repeats allowed.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathcal{C} = \{\mathbf{c} _1, \dots, \mathbf{c} _{13}\} \subset \mathcal{P}$ be the candidate set and $\mathbf{M}_{\text{cand}} \in \mathbb{R}^{13 \times 6}$ be its quadratic Scheffé basis matrix. Selecting an index list $I = (i_1, \dots, i_{10}) \in \{1, \dots, 13\}^{10}$ (with repeats permitted) defines the $10 \times 6$ design matrix $\mathbf{M}_I$ and information matrix $\mathbf{M} _I^{\top}\mathbf{M} _I$. Because the generalized volume of the 95% joint confidence ellipsoid for $\boldsymbol{\beta}^{\ast}$ is proportional to $\det(\mathbf{M} _I^{\top}\mathbf{M} _I)^{-1/2}$, D-optimality maximizes
#
# $$
# \Phi_D(I) = \log\det(\mathbf{M}_I^{\top}\mathbf{M}_I).
# $$
#
# At any feasible composition $\mathbf{x} \in \mathcal{P}$ with Scheffé basis row $\mathbf{f}(\mathbf{x})^{\top} = (x_1, x_2, x_3, x_1 x_2, x_1 x_3, x_2 x_3)$, prediction variance is $\operatorname{Var}(\hat{\eta}(\mathbf{x})) = \sigma^2 \mathbf{f}(\mathbf{x})^{\top}(\mathbf{M} _I^{\top}\mathbf{M} _I)^{-1}\mathbf{f}(\mathbf{x})$, defining *scaled prediction variance (SPV)* and *G-efficiency*:
#
# $$
# \operatorname{SPV}(\mathbf{x}) = N   \mathbf{f}(\mathbf{x})^{\top}(\mathbf{M}_I^{\top}\mathbf{M}_I)^{-1}\mathbf{f}(\mathbf{x}), \qquad G_{\text{eff}} = \frac{p}{\max_{\mathbf{x} \in \mathcal{P}} \operatorname{SPV}(\mathbf{x})}.
# $$
#
# By the Kiefer–Wolfowitz equivalence theorem, a *continuous* D-optimal design measure (allowing arbitrary real weights $w_c \ge 0, \sum_c w_c = 1$ ) achieves $\max_{\mathbf{x} \in \mathcal{P}} \operatorname{SPV}(\mathbf{x}) = p = 6$ ( $G_{\text{eff}} = 1$ ). On an *exact discrete* $N = 10$ design, however, every candidate weight is quantized to multiples of $1/10$ ( $0.0, 0.1, 0.2, \dots$ ), so an un-replicated interior point carrying weight $0.10$ instead of its continuous optimum ( $\approx 0.16$ ) will exhibit $\operatorname{SPV} > 6$ while $r = 2$ replicated vertices ( $w = 0.20$ ) drop below $6$.

# %%
V_coat = mx.extreme_vertices(lower_coat, upper_coat)
C_faces = mx.face_centroids(V_coat, max_dim=2, lower=lower_coat, upper=upper_coat)
cands = np.unique(np.round(np.vstack([V_coat, C_faces]), 8), axis=0)
terms_q = mx.scheffe_terms(3, "quadratic")
M_cand = linmod.polynomial_matrix(cands, terms_q)


def logdet_info(indices):
    M_sub = M_cand[indices]
    sign, ld = np.linalg.slogdet(M_sub.T @ M_sub)
    return float(ld) if sign > 0 else -np.inf


# 25-start Fedorov single-point exchange over the 13-candidate constrained mixture pool
rng_opt = R(2026)
best_idx, best_ld = None, -np.inf
for _ in range(25):
    idx = rng_opt.choice(len(cands), size=10, replace=True).tolist()
    cur_ld = logdet_info(idx)
    for _ in range(30):
        improved = False
        for pos in range(10):
            old_c = idx[pos]
            for c_id in range(len(cands)):
                if c_id == old_c:
                    continue
                idx[pos] = c_id
                cand_ld = logdet_info(idx)
                if cand_ld > cur_ld + 1e-12:
                    cur_ld, old_c, improved = cand_ld, c_id, True
                else:
                    idx[pos] = old_c
        if not improved:
            break
    if cur_ld > best_ld:
        best_ld, best_idx = cur_ld, sorted(idx)

X_dopt = cands[best_idx]
unique_pts, counts = np.unique(X_dopt, axis=0, return_counts=True)
df_pe = int(np.sum(counts - 1))

# Benchmark against 200 random full-rank 10-blend candidate draws
rand_lds = []
while len(rand_lds) < 200:
    r_idx = rng_opt.choice(len(cands), size=10, replace=True)
    if np.linalg.matrix_rank(M_cand[r_idx]) == 6:
        val = logdet_info(r_idx)
        if np.isfinite(val):
            rand_lds.append(val)

M_dopt = linmod.polynomial_matrix(X_dopt, terms_q)
XtXi = np.linalg.inv(M_dopt.T @ M_dopt)
M_grid = linmod.polynomial_matrix(grid_feas, terms_q)
spv_grid = len(X_dopt) * np.sum((M_grid @ XtXi) * M_grid, axis=1)
M_uniq = linmod.polynomial_matrix(unique_pts, terms_q)
spv_uniq = len(X_dopt) * np.sum((M_uniq @ XtXi) * M_uniq, axis=1)

assert np.linalg.matrix_rank(M_cand[best_idx]) == 6, "D-optimal 10-blend design must have full rank 6"
assert best_ld > float(np.mean(rand_lds)) + 1.5, "Point-exchange D-optimum must beat random candidate draws"
assert df_pe >= 2, "D-optimal 10-blend design must supply at least 2 pure-error degrees of freedom"

print(f"Candidate pool size: {len(cands)} blends; D-optimal log det(M^T M) = {best_ld:.4f} (random mean = {np.mean(rand_lds):.4f})")
print(f"Distinct support blends: {len(unique_pts)}, pure-error df_PE = {df_pe}, max SPV = {spv_grid.max():.2f} (G_eff = {6.0 / spv_grid.max():.2f}):")
table(
    [(*pt, int(cnt), sv) for pt, cnt, sv in zip(unique_pts, counts, spv_uniq)],
    ["resin", "solvent", "pigment", "replicates", "SPV at support pt"],
    "%.3f",
)

# Publication 2-panel diagnostic figure: (a) Hypothesis A vs B residual audit, (b) D-optimal 10-blend SPV map
fig, axes = figure(1, 2, width=8.4, height=3.8)

blend_ids = np.arange(1, 13)
axes[0].axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[0].plot(blend_ids, fit_raw["resid"], "o--", color=COLORS["crimson"], lw=1.2, label="Unnormalized ($\\Sigma x_7 = 0.98$)")
axes[0].plot(blend_ids, fit_A["resid"], "s-", color=COLORS["cobalt"], lw=1.5, label="Hyp A (renormalized)")
axes[0].plot(blend_ids, fit_B["resid"], "^-", color=COLORS["cerulean"], lw=1.4, label="Hyp B ($x_{7,2} = 0.250$)")
axes[0].set_xlabel("Blend number")
axes[0].set_ylabel("Hardness residual $y_u - \\hat{y}_u$ (Shore D)")
axes[0].set_xticks(blend_ids)
axes[0].set_ylim(-1.5, 1.95)
axes[0].legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[0], "(a)", "Weighing-slip residual diagnostic")

# Panel (b): Ternary Scaled Prediction Variance N f(x)^T (M^T M)^-1 f(x) of the 10-blend D-optimal design
tri = mx.ternary_xy(np.eye(3))
axes[1].plot(tri[[0, 1, 2, 0], 0], tri[[0, 1, 2, 0], 1], "-", color=COLORS["ink"], lw=1.1)
V_xy = mx.ternary_xy(V_coat)
hull_ord = np.argsort(np.arctan2(V_xy[:, 1] - V_xy[:, 1].mean(), V_xy[:, 0] - V_xy[:, 0].mean()))
hull_cl = np.append(hull_ord, hull_ord[0])
axes[1].plot(V_xy[hull_cl, 0], V_xy[hull_cl, 1], "-", color=COLORS["ink"], lw=1.25, zorder=5)

xy_feas = mx.ternary_xy(grid_feas)
cf_spv = axes[1].tricontourf(xy_feas[:, 0], xy_feas[:, 1], spv_grid, levels=12, cmap=JOSEY_CMAP, zorder=3)
u_xy = mx.ternary_xy(unique_pts)
for (ux, uy), cnt in zip(u_xy, counts):
    axes[1].scatter(
        [ux],
        [uy],
        s=36 + 34 * int(cnt),
        color="white" if cnt == 1 else COLORS["carmine"],
        edgecolors=COLORS["ink"],
        lw=1.0,
        zorder=6,
    )
axes[1].scatter([], [], s=70, color="white", edgecolors=COLORS["ink"], label="Single blend ($r=1$)")
axes[1].scatter([], [], s=104, color=COLORS["carmine"], edgecolors=COLORS["ink"], label="Replicated ($r=2$)")
axes[1].text(-0.02, -0.055, "Resin", ha="center", va="top", fontsize=8.3)
axes[1].text(1.02, -0.055, "Solvent", ha="center", va="top", fontsize=8.3)
axes[1].text(0.50, np.sqrt(3) / 2 + 0.03, "Pigment", ha="center", va="bottom", fontsize=8.3)
axes[1].set_xlim(-0.12, 1.12)
axes[1].set_ylim(-0.10, 0.98)
axes[1].set_aspect("equal")
axes[1].set_xticks([])
axes[1].set_yticks([])
cbar = fig.colorbar(cf_spv, ax=axes[1], shrink=0.80, pad=0.02)
cbar.set_label("Scaled prediction variance $N v(\\mathbf{x})$", fontsize=8.6)
axes[1].legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[1], "(b)", "D-optimal 10-blend design & SPV")

show_figure(fig, "sol15_weighing_slip_and_doptimal_mixture")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Examining the 8-row support table of the $N = 10$ D-optimal design reveals how Fedorov exchange allocates scarce mixture runs across an asymmetric hexagon:
#
# - Determinant gain and pure-error allocation: Point exchange achieves $\log\det(\mathbf{M}^{\top}\mathbf{M}) = -22.1482$, beating the 200-draw random full-rank average ( $-25.27$ ) by more than $3.1$ log-units (a $> 22\times$ larger determinant). Out of $10$ batches, it places single blends ( $r = 1$ ) at four upper/side extreme vertices, the upper-pigment Piepel edge midpoint $(0.450, 0.250, 0.300)$, and the interior centroid $(0.508, 0.308, 0.183)$, while replicating the two widest-separated low-pigment vertices $(0.450, 0.500, 0.050)$ and $(0.700, 0.250, 0.050)$ twice each ( $r = 2$ ). Those $10 - 8 = 2$ surplus batches supply $df_{\text{PE}} = 2$ pure-error degrees of freedom plus $df_{\text{LOF}} = (10 - 6) - 2 = 2$ lack-of-fit degrees of freedom.
# - Why interior $\operatorname{SPV}$ reaches $8.53 > 6$ ( $G_{\text{eff}} = 0.70$ ): Notice the final column `SPV at support pt`. At the two $r = 2$ replicated bottom vertices, doubling the batch count pulls $\operatorname{SPV}$ below $5.0$ (`4.722`). Conversely, because the interior centroid $(0.508, 0.308, 0.183)$ alone estimates central quadratic bowl curvature with a single batch ( $w = 1/10 = 0.10$ ), its leverage is $h_{\text{cent}} = 0.8464$, pushing $\operatorname{SPV} = 10 h_{\text{cent}}$ up to `8.46` (`8.53` peak across the dense grid, sitting inside the `8.0–8.8` top colorbar bin) and giving a discrete G-efficiency of $p / \operatorname{SPV}_{\max} = 6 / 8.53 = 0.70$. If tighter interior prediction intervals matter more than parameter determinant, running an I- or G-optimal exchange shifts one replicate from a bottom corner onto the interior centroid, dropping peak $\operatorname{SPV}$ from $8.53$ down near $6.0$.
#
# ### Two-Panel Verification Figure Guide
#
# - Panel (a) (Tier 2 residual audit across the 12 blends): Plots raw residuals $y_u - \hat{y} _u$ across blends `1..12`. Notice how deceptive raw residuals are when mass closure fails: at Blend 7, the unclosed fit (crimson dashed circles) sits at $+0.27\text{ Shore D}$ versus $-0.25\text{ Shore D}$ (Hyp A, cobalt squares) and $-0.07\text{ Shore D}$ (Hyp B, cerulean triangles), while normal experimental noise places Blends 2, 3, and 9 near $-1.04$ to $+1.27\text{ Shore D}$ under all three fits. Visually, all three residual traces look benign — proving why row-sum checks (`np.abs(X.sum(axis=1) - 1.0)`) and `has_intercept_subspace` are indispensable safeguards against the $17{,}373\text{ Shore D}^2$ uncentered $TSS$ corruption.
# - Panel (b) (Tier 1 exact discrete D-optimal design and SPV contour map): Maps $\operatorname{SPV}(\mathbf{x}) = 10 \mathbf{f}(\mathbf{x})^{\top}(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ across the feasible coating hexagon. Deep blue/purple zones ( $\operatorname{SPV} \approx 3.4\text{--}4.8$ ) surround the two replicated bottom corners (carmine circles, $r = 2$ ) and the upper-pigment edge midpoint, while the concentric warm bullseye ( $\operatorname{SPV} = 8.53$ ) highlights the higher leverage of the single-replicate interior centroid (white circle, $r = 1$ ).
