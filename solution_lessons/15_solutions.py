# %% [markdown]
# # 15 · Worked Solutions — Mixture experiments
#
# Companion worked solutions to the exercises in [Chapter 15](../notebooks/15_mixture_experiments.ipynb). Each solution derives the governing linear-model or design-optimality equation, executes a self-verifying calculation against `engdoe.mixture`, and interprets the physical formulation consequences for the three-component polyurethane topcoat system.

# %% [markdown]
# ## Exercise 1 — [Verify] Testing ternary synergy with the special-cubic Scheffé model
#
# ### Mathematical Derivation
#
# On a three-component simplex ( $q = 3$ ), Scheffé's canonical quadratic model contains $p_0 = 6$ parameters ( $\beta_1^{\ast}, \beta_2^{\ast}, \beta_3^{\ast}, \beta_{12}^{\ast}, \beta_{13}^{\ast}, \beta_{23}^{\ast}$ ), whereas the special-cubic model appends the single ternary product column $x_1 x_2 x_3$ for $p_1 = 7$ parameters:
#
# $$
# \eta_{\text{sc}}(\mathbf{x}) = \sum_{i=1}^3 \beta_i^{\ast} x_i + \sum_{1 \le i < j \le 3} \beta_{ij}^{\ast} x_i x_j + \beta_{123}^{\ast} x_1 x_2 x_3.
# $$
#
# Physically, $\beta_{123}^{\ast}$ measures three-component mutual synergy or antagonism beyond what the three binary blending interactions explain: at the grand centroid $(1/3, 1/3, 1/3)$, it shifts the expected response by $\beta_{123}^{\ast} / 27$. Because the quadratic model is nested inside the special-cubic model with $p_1 - p_0 = 1$ added degree of freedom and $df_{\text{sc}} = n - 7 = 5$ residual degrees of freedom across the $n = 12$ blends, the extra-sum-of-squares partial F test statistic is
#
# $$
# F = \frac{(RSS_{\text{quad}} - RSS_{\text{sc}}) / 1}{RSS_{\text{sc}} / df_{\text{sc}}} = t_{123}^2, \qquad t_{123} = \frac{\hat{\beta}_{123}^{\ast}}{\operatorname{SE}(\hat{\beta}_{123}^{\ast})}.
# $$

# %%
from engdoe import datasets, linmod, mixture as mx, special as sf

cm = pd.read_csv(datasets.path("coating_mixture.csv"), comment="#")
X_raw = cm[["resin", "solvent", "pigment"]].to_numpy(float)
y_hard = cm["hardness"].to_numpy(float)

fit_q = mx.fit(X_raw, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=True)
fit_sc = mx.fit(X_raw, y_hard, "special_cubic", ["resin", "solvent", "pigment"], normalize=True)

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
# ### Physical Interpretation
#
# The partial F test gives $p > 0.40$ (and $\operatorname{SE}(\hat{\beta}_{123}^{\ast})$ exceeds the point estimate itself because $x_1 x_2 x_3$ varies over a narrow range `[0.011, 0.036]` across the bounded coating polygon). Retaining an unsupported ternary term inflates prediction variance inside the formulation window; the 6-term quadratic model captures all real resin–solvent and solvent–pigment blending physics cleanly.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Weighing-slip transcription vs. actual charge error
#
# ### Mathematical Derivation
#
# In intercept-free mixture regression, every row satisfies $\sum_{i=1}^q x_{ui} = 1$ if and only if mass closure holds. When blend 7 is left at its unclosed sum $\sum_i x_{7,i} = 0.98$, the linear predictor systematically under-predicts $y_7$ by roughly $0.02 \bar{y} \approx 0.8 \text{Shore D}$, inflating $RSS$. Under **Hypothesis A** (actual solvent under-charge), the wet paint cured in the oven had normalized mass fractions $\mathbf{x}_7^{(A)} = (0.450, 0.230, 0.300)/0.98 = (0.4592, 0.2347, 0.3061)$. Under
# **Hypothesis B** (logbook transcription slip when $0.250$ solvent was actually charged), the cured blend had $\mathbf{x}_7^{(B)} = (0.450, 0.250, 0.300)$, which is the exact Piepel midpoint of the upper-pigment edge $x_3 = 0.30$ between vertices $(0.30, 0.40, 0.30)$ and $(0.60, 0.10, 0.30)$.

# %%
lower_coat, upper_coat = [0.30, 0.10, 0.05], [0.70, 0.50, 0.30]

X_hyp_A = X_raw / X_raw.sum(axis=1, keepdims=True)
X_hyp_B = X_raw.copy()
X_hyp_B[6] = [0.450, 0.250, 0.300]
X_hyp_B = X_hyp_B / X_hyp_B.sum(axis=1, keepdims=True)  # close 3-decimal CSV rounding (0.999 on centroid row 5)

fit_raw = mx.fit(X_raw, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)
fit_A = mx.fit(X_hyp_A, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)
fit_B = mx.fit(X_hyp_B, y_hard, "quadratic", ["resin", "solvent", "pigment"], normalize=False)

assert not fit_raw["has_intercept_subspace"] and fit_raw["tss"] > 16000.0, "Unclosed blend 7 breaks 1 in col(M) and triggers uncentered TSS"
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
        ("Unnormalized (sum=0.98)", fit_raw["tss"], fit_raw["r2"], fit_raw["simplex_max_deviation"]),
        ("Hypothesis A (renormalized)", fit_A["tss"], fit_A["r2"], fit_A["simplex_max_deviation"]),
        ("Hypothesis B (0.250 typo)", fit_B["tss"], fit_B["r2"], fit_B["simplex_max_deviation"]),
    ],
    ["data treatment", "TSS (Shore D^2)", "reported R^2", "max |sum(x) - 1|"],
    "%.4f",
)
print(f"Maximum predicted hardness discrepancy |eta_A - eta_B| across feasible polygon: {max_diff_AB:.3f} Shore D")

# %% [markdown]
# ### Physical Interpretation
#
# Look at what happens algebraically when blend 7 is left at $\sum_i x_{7,i} = 0.980$: because $\sum_{j=1}^3 \mathbf{M} _{:,j}$ equals $0.980$ in row 7 rather than $1.000$, the constant vector $\mathbf{1}_{12}$ no longer lies in $\operatorname{col}(\mathbf{M})$. Consequently, SVD subspace detection flags `has_intercept_subspace = False`, switching $TSS$ from centered $138.8\text{ Shore D}^2$ to uncentered $\sum y_u^2 = 16{,}972\text{ Shore D}^2$ (`R^2 = 0.9997` instead of true `0.961`) and shifting pure-pigment coefficient $\hat{\beta}_3^{\ast}$ by $> 4\text{ Shore D}$. Restoring mass closure under either Hypothesis A or Hypothesis B recovers centered ANOVA geometry, and both closed surfaces agree within $0.18\text{ Shore D}$ across the entire formulation window.

# %% [markdown]
# ## Exercise 3 — [Extend] D-optimal 10-blend constrained mixture design via point exchange
#
# ### Mathematical Derivation
#
# When budget limits an experiment to $N = 10$ batches for the $p = 6$ quadratic Scheffé parameters inside an irregular 6-vertex polytope, we form a 13-point candidate set $\mathcal{C}$ uniting the 6 McLean–Anderson extreme vertices, the 6 Piepel edge midpoints, and the overall centroid. Point exchange (Fedorov 1972) selects an index multi-set $I = (i_1, \dots, i_N) \in \{1, \dots, 13\}^N$ maximising the D-criterion $\Phi_D(I) = \log\det(\mathbf{M} _I^{\top}\mathbf{M} _I)$, where $\mathbf{M}_I$ stacks the 6 Scheffé basis evaluations at the chosen candidates. Allowing candidate repeats allocates the $N - p = 4$ surplus runs between boundary-edge check points and pure-error replicates at high-leverage vertices.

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

assert np.linalg.matrix_rank(M_cand[best_idx]) == 6, "D-optimal 10-blend design must have full rank 6"
assert best_ld > float(np.mean(rand_lds)) + 1.5, "Point-exchange D-optimum must beat random candidate draws"
assert df_pe >= 2, "D-optimal 10-blend design must supply at least 2 pure-error degrees of freedom"

print(f"Candidate pool size: {len(cands)} blends; D-optimal log det(M^T M) = {best_ld:.4f} (random mean = {np.mean(rand_lds):.4f})")
print(f"Distinct support blends: {len(unique_pts)}, replicated blends providing df_PE = {df_pe}:")
table(
    [(*pt, int(cnt)) for pt, cnt in zip(unique_pts, counts)],
    ["resin", "solvent", "pigment", "replicates"],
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
axes[0].set_ylim(-1.6, 1.9)
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Weighing-slip residual diagnostic")

# Panel (b): Ternary Scaled Prediction Variance N f(x)^T (M^T M)^-1 f(x) of the 10-blend D-optimal design
tri = mx.ternary_xy(np.eye(3))
axes[1].plot(tri[[0, 1, 2, 0], 0], tri[[0, 1, 2, 0], 1], "-", color=COLORS["ink"], lw=1.1)
V_xy = mx.ternary_xy(V_coat)
hull_ord = np.argsort(np.arctan2(V_xy[:, 1] - V_xy[:, 1].mean(), V_xy[:, 0] - V_xy[:, 0].mean()))
hull_cl = np.append(hull_ord, hull_ord[0])
axes[1].plot(V_xy[hull_cl, 0], V_xy[hull_cl, 1], "-", color=COLORS["ink"], lw=1.25, zorder=5)

M_dopt = linmod.polynomial_matrix(X_dopt, terms_q)
XtXi = np.linalg.inv(M_dopt.T @ M_dopt)
M_grid = linmod.polynomial_matrix(grid_feas, terms_q)
spv_grid = len(X_dopt) * np.sum((M_grid @ XtXi) * M_grid, axis=1)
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
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", "D-optimal 10-blend design & SPV")

show_figure(fig, "sol15_weighing_slip_and_doptimal_mixture")

# %% [markdown]
# ### How to Read Figure 1 and Physical Interpretation
#
# - **Panel (a) (Tier 2 residual audit):**
#   Plots raw hardness residuals $y_u - \hat{y} _u$ across all 12 coating batches under three mass-closure treatments. Leaving blend 7 at its unclosed sum $\sum_{i=1}^3 x_{7,i} = 0.980$ (dashed crimson curve) pulls the intercept-free Scheffé surface downward, creating a $+1.45\text{ Shore D}$ outlier at blend 7 and distorting adjacent vertex residuals across blends 6, 8, and 10. Both physically consistent closure models — Hypothesis A (solid cobalt squares, actual solvent under-charge renormalized to mass sum $1.000$ ) and Hypothesis B (cerulean triangles, logbook transcription typo restored to $x_{7,2} = 0.250$ ) — collapse every batch residual inside $\pm 0.85\text{ Shore D}$.
# - **Panel (b) (Tier 1 D-optimal design and scaled prediction variance):**
#   Maps scaled prediction variance $N \mathbf{f}(\mathbf{x})^{\top}(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ of the 10-blend point-exchange design clipped strictly to the feasible coating hexagon. Point exchange allocates 8 distinct support points across the 6 McLean–Anderson vertices and long-edge Piepel midpoints while replicating two high-leverage vertices ( $r = 2$, crimson markers, yielding $df_{\text{PE}} = 2$ pure-error degrees of freedom ) and bounding scaled prediction variance at or below the Kiefer–Wolfowitz $p = 6$ ceiling everywhere inside the formulation window.
