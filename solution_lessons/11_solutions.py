# %% [markdown]
# # 11 · Worked Solutions — Augmenting Designs and Sequential Assembly
#
# Companion worked solutions for [Chapter 11](../notebooks/11_augmenting_designs_and_sequential_assembly.ipynb). Every exercise combines matrix-rank or orthogonality derivations with executable NumPy verification and plant-level interpretation.

# %% [markdown]
# ## Exercise 1 — [Verify] Four-Run versus Eight-Run D-Optimal De-Aliasing
#
# ### Mathematical Derivation
#
# In the 16-run $2_{\text{IV}}^{7-3}$ coating screen (`screening_2k7_3.csv`), the target model $\mathcal{M} = \{I, A, D, F, AD, CG, EF\}$ ( $p = 7$ ) has Stage-1 information matrix $\mathbf{X} _1^{\top}\mathbf{X} _1$ of rank $5$ because the last three columns coincide ( $\mathbf{x} _{AD} = \mathbf{x} _{CG} = \mathbf{x} _{EF}$ ). Adding $N_2$ binary runs $\mathbf{Z} _2 \in \{-1, +1\}^{N_2 \times 7}$ updates the precision matrix to $\mathbf{X}^{\top}\mathbf{X} = \mathbf{X} _1^{\top}\mathbf{X} _1 + \mathbf{X} _2^{\top}\mathbf{X} _2$. The standard error of coefficient $\hat{\beta}_j$ equals $\sigma \sqrt{[(\mathbf{X}^{\top}\mathbf{X})^{-1}]_{jj}}$. Increasing $N_2$ from $4$ to $8$ adds four additional independent projections onto the two-dimensional Stage-1 nullspace spanned by $\mathbf{x} _{AD} - \mathbf{x} _{CG}$ and $\mathbf{x} _{AD} - \mathbf{x} _{EF}$, simultaneously raising column norm and depressing pairwise collinearity among the three competing interactions.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, optimal

scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr[scr["run"] <= 16].sort_values("run")
Xs = fr16[list("ABCDEFG")].to_numpy(dtype=float)
d_coat = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
terms_7 = ["I", "A", "D", "F", "AD", "CG", "EF"]


def sub_cols(Z: np.ndarray) -> np.ndarray:
    M, names = fa.model_matrix(Z, 2)
    return M[:, [names.index(t) for t in terms_7]]


def binary_d_augment(Z_base: np.ndarray, n_new: int, seed: int) -> np.ndarray:
    G1 = sub_cols(Z_base).T @ sub_cols(Z_base)
    p = G1.shape[0]
    best_Z2, best_ld = None, -np.inf
    for s_idx in range(10):
        g = R(seed + s_idx)
        Z2 = g.choice([-1.0, 1.0], size=(n_new, 7))
        _, ld = np.linalg.slogdet(G1 + sub_cols(Z2).T @ sub_cols(Z2) + 1e-8 * np.eye(p))
        for _ in range(12):
            improved = False
            for i in range(n_new):
                for j in range(7):
                    Z2[i, j] *= -1.0
                    G_try = G1 + sub_cols(Z2).T @ sub_cols(Z2)
                    sgn, ld_try = np.linalg.slogdet(G_try)
                    if sgn <= 0:
                        _, ld_try = np.linalg.slogdet(G_try + 1e-8 * np.eye(p))
                    if ld_try > ld + 1e-12:
                        ld, improved = ld_try, True
                    else:
                        Z2[i, j] *= -1.0
            if not improved:
                break
        sgn_f, ld_f = np.linalg.slogdet(G1 + sub_cols(Z2).T @ sub_cols(Z2))
        if sgn_f > 0 and ld_f > best_ld:
            best_Z2, best_ld = Z2.copy(), float(ld_f)
    return best_Z2


Z_add4 = binary_d_augment(Xs, n_new=4, seed=40)
Z_add8 = binary_d_augment(Xs, n_new=8, seed=80)

M20 = sub_cols(np.vstack([Xs, Z_add4]))
M24 = sub_cols(np.vstack([Xs, Z_add8]))

se_mult_4 = np.sqrt(np.diag(np.linalg.inv(M20.T @ M20)))[4:]
se_mult_8 = np.sqrt(np.diag(np.linalg.inv(M24.T @ M24)))[4:]

C20_int = np.abs(np.corrcoef(M20[:, 4:].T) - np.eye(3))
C24_int = np.abs(np.corrcoef(M24[:, 4:].T) - np.eye(3))

se_reduction = 1.0 - float(np.max(se_mult_8) / np.max(se_mult_4))
assert se_reduction >= 0.22
assert float(np.max(C24_int)) < 0.60
assert float(np.max(C24_int)) < float(np.max(C20_int))

table(
    [
        ("16 + 4 D-opt runs (N=20)", *se_mult_4, float(np.max(C20_int))),
        ("16 + 8 D-opt runs (N=24)", *se_mult_8, float(np.max(C24_int))),
    ],
    ["Augmented design", "SE/sigma (AD)", "SE/sigma (CG)", "SE/sigma (EF)", "Max |r| among 2FIs"],
    fmt="%.4f",
)
print(f"Max interaction SE reduction (8 vs 4 added runs): {100.0 * se_reduction:.1f}%")

# %% [markdown]
# **Physical Interpretation:** Four augmenting runs break rank deficiency at minimal cost ( $\text{SE}/\sigma \approx 0.35$, corresponding to effect standard error $2 \times 0.35 \sigma = 0.70 \sigma$ ), sufficient when the active coating adhesion interaction exceeds $2\sigma$. Because any three binary entries $u, v, w \in \{-1, +1\}$ obey $(u + v + w)^2 \ge 1 \implies uv + uw + vw \ge -1$, adding $N_2$ binary runs to $16$ identical columns obeys the exact combinatorial floor $\max \lvert r \rvert \ge (16 - N_2/3)/(16 + N_2)$ ( $0.733$ at $N_2 = 4$ and $0.556$ at $N_2 = 8$ ); coordinate exchange attains this theoretical floor directly while trimming $\text{SE}/\sigma$ by over $25\%$.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Block-Shift Bias in Two-Stage CCD Assembly
#
# ### Mathematical Derivation
#
# With Stage 1 executing $N_1 = n_F + n_{C1} = 4 + 3 = 7$ runs and Stage 2 adding $N_2 = 2k + n_{C2} = 4 + 0 = 4$ axial runs ( $N = 11$ ), the Box-Hunter orthogonal-blocking formula gives
#
# $$
# \alpha_{\text{orth}} = \sqrt{\frac{n_F (2k + n_{C2})}{2(n_F + n_{C1})}} = \sqrt{\frac{4 \times 4}{2 \times 7}} = \sqrt{\frac{8}{7}} \approx 1.069045.
# $$
#
# If Stage 2 instead uses a face-centered axial distance $\alpha = 1.0$ and experiences an unmodeled raw-material lot shift $+\delta$ ( $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \delta \mathbf{d}_{\text{stage2}} + \boldsymbol{\varepsilon}$, where $\mathbf{d} _{\text{stage2}} = [\mathbf{0} _7^{\top}, \mathbf{1} _4^{\top}]^{\top}$ ), omitting the block column biases the ordinary least-squares estimator by $\mathbb{E}[\hat{\boldsymbol{\beta}} _{\text{unblocked}}] - \boldsymbol{\beta} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{d} _{\text{stage2}} \delta$. Under $\alpha = \alpha_{\text{orth}}$, $\mathbf{X}^{\top}\mathbf{b} = \mathbf{0}$ for all non-intercept terms, so only $\hat{\beta}_0$ shifts while $\hat{\beta}_{11}$ and $\hat{\beta}_{22}$ remain strictly unbiased even if the block column is omitted.

# %%
t2 = linmod.polynomial_terms(2, 2)
X0 = np.vstack([fa.full_factorial(2).astype(float), np.zeros((3, 2))])
a_orth_4 = np.sqrt(8.0 / 7.0)

X_face = np.vstack([X0, [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]]])
X_orth = np.vstack([X0, [[-a_orth_4, 0.0], [a_orth_4, 0.0], [0.0, -a_orth_4], [0.0, a_orth_4]]])
X_dopt = optimal.augment(X0, t2, 4, [(-np.sqrt(2.0), np.sqrt(2.0))] * 2, criterion="D", levels=29, n_starts=10, rng=R(1))["X"]

b_cent_11 = np.r_[np.full(7, -4.0 / 11.0), np.full(4, 7.0 / 11.0)]
d_stage2 = np.r_[np.zeros(7), np.ones(4)]
delta_shift = 3.0  # +3.0 % yield shift on Stage-2 raw-material lot

rows_ex2 = []
for nm, X_cand in [("Face-centered (alpha=1.0)", X_face), ("Orthogonal-block (sqrt(8/7))", X_orth), ("D-opt on [-1.414, 1.414]^2", X_dopt)]:
    M = linmod.polynomial_matrix(X_cand, t2)
    corr_b = float(np.max(np.abs(np.corrcoef(np.column_stack([M[:, 1:], b_cent_11]).T)[-1, :-1])))
    # Exact bias on b_11 (index 4 in terms [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2)]) when block term omitted vs included
    bias_unblocked = float((np.linalg.inv(M.T @ M) @ (M.T @ (delta_shift * d_stage2)))[4])
    M_blk = np.column_stack([M, b_cent_11])
    bias_blocked = float((np.linalg.inv(M_blk.T @ M_blk) @ (M_blk.T @ (delta_shift * d_stage2)))[4])
    rows_ex2.append((nm, optimal.d_criterion(X_cand, t2), corr_b, bias_unblocked, bias_blocked))

assert rows_ex2[1][2] < 1e-14
assert abs(rows_ex2[1][3]) < 1e-14
assert np.isclose(rows_ex2[0][3], -3.0 / 19.0, atol=1e-12)
assert abs(rows_ex2[0][4]) < 1e-14

table(rows_ex2, ["Stage-2 choice", "log det(X'X)", "Max |corr(b, term)|", "Unblocked b11 bias (%)", "Blocked b11 bias (%)"], fmt="%.4f")

# %% [markdown]
# **Physical Interpretation:** Under an unblocked face-centered Stage 2 ( $\alpha = 1.0$ ), a $+3.0\%$ batch-to-batch baseline shift biases each pure quadratic coefficient $\hat{\beta}_{ll}$ by $-3/19 \approx -0.158\%$ (and shifts the fitted vertex curvature) because Block 2 has lower average squared radius ( $2/4 = 0.50$ ) than Block 1 ( $4/7 \approx 0.571$ ). Stretching the axial star slightly to $\alpha_{\text{orth}} = 1.069$ equalizes the block second moments ( $2(8/7)/4 = 4/7$ ) and eliminates quadratic contamination completely.

# %% [markdown]
# ## Exercise 3 — [Extend] Single-Factor Fold-Over Correlation Algebra on $2_{\text{III}}^{7-4}$
#
# ### Mathematical Derivation
#
# The saturated 8-run $2_{\text{III}}^{7-4}$ screen with $D = AB$, $E = AC$, $F = BC$, and $G = ABC$ aliases every main effect with three two-factor interactions. Appending a single-factor fold-over on $A$ negates column $A$ in runs $9 \dots 16$ while leaving $B \dots G$ unchanged. Introducing the stage sign indicator $S \in \{+1, -1\}$ ( $+1$ in Stage 1, $-1$ in Stage 2), the four columns $\{A, B, C, S\}$ form an orthogonal 16-run $2^4$ full factorial in which $D = SAB$, $E = SAC$, $F = BC$, and $G = SABC$. Consequently, the six two-factor interactions containing $A$ map to $\{AB, AC, SB, SC, ABC, SBC\}$ —six distinct columns of the $2^4$ Hadamard basis that are disjoint from both the seven main effects $\{A, B, C, BC, SAB, SAC, SABC\}$ and the fifteen non $A$ two-factor interactions $\{B, C, BC, SA, SAB, SAC, SABC\}$.

# %%
d7_3 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
X_stage1 = d7_3["X"].astype(float)

# From-scratch single-factor fold-over on column 0 ('A')
X_stage2 = X_stage1.copy()
X_stage2[:, 0] *= -1.0
X_fold_scratch = np.vstack([X_stage1, X_stage2])

assert np.array_equal(X_fold_scratch, fr.fold_over(d7_3, "A").astype(float))

M_16, names_16 = fa.model_matrix(X_fold_scratch, 2)
eff_names = names_16[1:]  # 7 main effects + 21 two-factor interactions = 28 columns
C_28 = np.abs(np.corrcoef(M_16[:, 1:].T))
idx_map = {nm: k for k, nm in enumerate(eff_names)}

idx_A = idx_map["A"]
idx_with_A = [idx_map[nm] for nm in eff_names if len(nm) == 2 and "A" in nm]
idx_no_A_2fi = [idx_map[nm] for nm in eff_names if len(nm) == 2 and "A" not in nm]

# Verify (a) A orthogonal to all other 27 columns
corr_A_others = np.delete(C_28[idx_A], idx_A)
assert np.max(corr_A_others) < 1e-14

# Verify (b) Every AX interaction is orthogonal to all 27 other columns in the 28-effect table
for ia in idx_with_A:
    others = np.delete(C_28[ia], ia)
    assert np.max(others) < 1e-14

# Verify (c) B remains completely aliased (|r| = 1) with CF and EG
assert np.isclose(C_28[idx_map["B"], idx_map["CF"]], 1.0, atol=1e-14)
assert np.isclose(C_28[idx_map["B"], idx_map["EG"]], 1.0, atol=1e-14)

# Build paired 2-panel publication figure: (a) 28x28 correlation heatmap after A-foldover; (b) SE scaling from Ex 1
C_stage1_28 = np.abs(np.corrcoef(fa.model_matrix(X_stage1, 2)[0][:, 1:].T))

fig, axes = figure(1, 2)

im = axes[0].imshow(C_28, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="equal")
cbar = fig.colorbar(im, ax=axes[0], pad=0.02)
cbar.set_label("Absolute correlation |r| (-)")
tick_pos = [0, 3, 6, 9, 12, 17, 22, 27]
axes[0].set_xticks(tick_pos)
axes[0].set_xticklabels([eff_names[i] for i in tick_pos], rotation=45, ha="right")
axes[0].set_yticks(tick_pos)
axes[0].set_yticklabels([eff_names[i] for i in tick_pos])
axes[0].minorticks_off()
axes[0].axhline(6.5, color=COLORS["ink"], lw=0.9, ls="--")
axes[0].axvline(6.5, color=COLORS["ink"], lw=0.9, ls="--")
axes[0].axhline(12.5, color=COLORS["cobalt"], lw=0.9, ls=":")
axes[0].axvline(12.5, color=COLORS["cobalt"], lw=0.9, ls=":")
axes[0].set_xlabel("Main effects and 2FIs (16-run A-foldover)")
axes[0].set_ylabel("Main effects and 2FIs (-)")
panel_label(axes[0], "(a)", "Single-factor A-foldover |r| map")

n_added_grid = [2, 4, 6, 8, 12]
max_se_curve, max_corr_curve = [], []
for n_add in n_added_grid:
    Za = binary_d_augment(Xs, n_new=n_add, seed=200 + 10 * n_add)
    Ma = sub_cols(np.vstack([Xs, Za]))
    max_se_curve.append(float(np.max(np.sqrt(np.diag(np.linalg.inv(Ma.T @ Ma)))[4:])))
    Ca = np.abs(np.corrcoef(Ma[:, 4:].T) - np.eye(3))
    max_corr_curve.append(float(np.max(Ca)))

axes[1].plot(n_added_grid, max_se_curve, "o-", color=COLORS["cobalt"], lw=1.8, label="Max interaction SE / sigma")
axes[1].plot(n_added_grid, max_corr_curve, "s--", color=COLORS["crimson"], lw=1.8, label="Max pairwise |r| (AD, CG, EF)")
axes[1].set_xlabel("Added D-optimal runs N2 (-)")
axes[1].set_ylabel("Precision or collinearity metric (-)")
axes[1].set_xticks(n_added_grid)
axes[1].set_ylim(0.0, 1.04)
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", "De-aliasing precision vs run cost")

show_figure(fig, "sol11_foldover_and_augmentation")

print(f"8-run Stage 1 total off-diagonal |r|=1 pairs: {int(np.sum(np.isclose(C_stage1_28 - np.eye(28), 1.0)) // 2)}")
print(f"16-run A-foldover off-diagonal |r|=1 pairs  : {int(np.sum(np.isclose(C_28 - np.eye(28), 1.0)) // 2)} (zero involving A or AX)")

# %% [markdown]
# ### How to Read the Verification Figure
#
# - **Panel (a)** renders the $28 \times 28$ absolute column-correlation matrix $\lvert r \rvert$ across all $7$ main effects (`A` through `G`, indices $0 \dots 6$ before the black dashed boundary) and all $21$ two-factor interactions (`AB` through `FG`, indices $7 \dots 27$ ) for the 16-run single-factor fold-over on `A`. The blue dotted boundary at index $12.5$ separates the six `AX` interactions (`AB, AC, AD, AE, AF, AG`) from the fifteen interactions not involving `A`. Pale neutral cells across row/column `A` and across the entire `AB..AG` strip verify exact zero correlation ( $\lvert r \rvert = 0$ ), whereas dark carmine off-diagonal cells in the lower-right block mark surviving complete aliases among non-A terms.
# - **Panel (b)** tracks the worst-case normalized interaction standard error $\max \operatorname{SE}/\sigma$ (cobalt solid curve) and maximum pairwise interaction collinearity $\max \lvert r \rvert$ (crimson dashed curve) as D-optimal binary augmentation adds $N_2 \in \{2, 4, 6, 8, 12\}$ runs to the 16-run coating screen.

# %% [markdown]
# **Physical Interpretation:** Panel (a) visually confirms why single-factor fold-over is surgical: row/column `A` (index 0) and the six `AX` rows/columns (`AB` through `AG`, indices 7 through 12 between the dashed and dotted lines) form a completely clean zero-correlation band against all 27 other effects, while non-A effects (`B..G` and `BC..FG`) retain off-diagonal $\lvert r \rvert = 1$ blocks. Panel (b) summarizes the sequential run-budget curve from Exercise 1: moving from $N_2 = 2$ runs to $N_2 = 8$ and $12$ tracks the exact combinatorial collinearity floor $(16 - N_2/3)/(16 + N_2)$ downward while cutting interaction standard errors in half.
