# %% [markdown]
# # 11 · Worked Solutions — Augmenting Designs and Sequential Assembly
#
# Companion self-study worked solutions for [Chapter 11](../notebooks/11_augmenting_designs_and_sequential_assembly.ipynb). Each exercise develops the underlying matrix-rank, combinatorial-collinearity, or block-orthogonality derivation step by step before executing NumPy assertions and walking through the printed and plotted diagnostics.

# %% [markdown]
# ## Exercise 1 — [Verify] Four-Run versus Eight-Run D-Optimal De-Aliasing
#
# ### Problem Goal and Engineering Strategy
#
# In the 16-run $2_{\text{IV}}^{7-3}$ roll-to-roll coating screen (`screening_2k7_3.csv`), screening isolates three active main effects ( $A, D, F$ ) and one large two-factor interaction contrast confounded across three physical mechanisms: $AD = CG = EF$. Although adding $N_2 = 2$ follow-up runs suffices mathematically to restore column rank from $5$ to $7$, residual collinearity among `{AD, CG, EF}` inflates standard errors when $N_2$ is tiny. Our goal is to prove the exact combinatorial lower bound $\max \lvert r \rvert \ge (16 - N_2 / 3) / (16 + N_2)$ on pairwise interaction correlation for *any* $N_2$ binary $\pm 1$ augmenting runs, and verify numerically how doubling augmentation from $N_2 = 4$ to $N_2 = 8$ runs improves interaction precision.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathcal{M} = \{I, A, D, F, AD, CG, EF\}$ ( $p = 7$ ). On the $N_1 = 16$ Stage-1 runs, the three interaction columns coincide entry for entry: $\mathbf{x} _{AD}^{(1)} = \mathbf{x} _{CG}^{(1)} = \mathbf{x} _{EF}^{(1)} \in \{-1, +1\}^{16}$, so $\operatorname{rank}(\mathbf{X}_1) = 5$ and each Stage-1 row contributes $+1$ to all three pairwise dot products among $\{AD, CG, EF\}$.
#
# 1. **Combinatorial lower bound on pairwise correlation:** Append $N_2$ binary runs $\mathbf{Z} _2 \in \{-1, +1\}^{N_2 \times 7}$. On augmenting row $m \in \{1, \dots, N_2\}$, denote the three interaction entries by $(u_m, v_m, w_m) \in \{-1, +1\}^3$. Because the sum of three odd integers $u_m + v_m + w_m \in \{-3, -1, +1, +3\}$ can never equal zero, its square is at least $1$:
#
#    $$
#    (u_m + v_m + w_m)^2 \ge 1 \quad \Longrightarrow \quad u_m^2 + v_m^2 + w_m^2 + 2(u_m v_m + u_m w_m + v_m w_m) \ge 1.
#    $$
#
#    Substituting $u_m^2 = v_m^2 = w_m^2 = 1$ yields $u_m v_m + u_m w_m + v_m w_m \ge -1$ on every single binary run: you can make two pairs opposite in sign (e.g., $(+1, -1, -1)$, giving $-1 - 1 + 1 = -1$ ), never all three simultaneously.
#
# 2. **Averaging across the three interaction pairs:** Summing over all $16$ Stage-1 rows (where $u_m v_m + u_m w_m + v_m w_m = +3$ ) and $N_2$ Stage-2 rows gives
#
#    $$
#    \mathbf{x}_{AD}^{\top}\mathbf{x}_{CG} + \mathbf{x}_{AD}^{\top}\mathbf{x}_{EF} + \mathbf{x}_{CG}^{\top}\mathbf{x}_{EF} \ge 3(16) - N_2 = 48 - N_2.
#    $$
#
#    Because the maximum of three numbers is at least their arithmetic mean $(16 - N_2 / 3)$, and each column of length $N = 16 + N_2$ has centered variance bounded above by $N$ (with equality when column sums vanish), the maximum pairwise absolute correlation among `{AD, CG, EF}` satisfies
#
#    $$
#    \max_{p \neq q \in \{AD, CG, EF\}} \lvert r_{pq} \rvert \ge \frac{16 - N_2 / 3}{16 + N_2}.
#    $$
#
#    Evaluating this exact bound gives $(16 - 4/3) / 20 = 44 / 60 \approx 0.7333$ at $N_2 = 4$ and $(16 - 8/3) / 24 = 40 / 72 \approx 0.5556$ at $N_2 = 8$. Simultaneously, adding four more informative projections onto the 2-D Stage-1 nullspace shrinks the normalized standard-error multipliers $\operatorname{SE}(\hat{\beta} _j)/\sigma = \sqrt{[(\mathbf{X}^{\top}\mathbf{X})^{-1}] _{jj}}$.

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
    """Coordinate-flip D-optimal binary augmentation holding Stage-1 Gram matrix G1 fixed."""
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

floor_4 = (16.0 - 4.0 / 3.0) / 20.0
floor_8 = (16.0 - 8.0 / 3.0) / 24.0
se_reduction = 1.0 - float(np.max(se_mult_8) / np.max(se_mult_4))

assert float(np.max(C20_int)) >= floor_4 - 1e-12
assert float(np.max(C24_int)) >= floor_8 - 1e-12
assert se_reduction >= 0.22
assert float(np.max(C24_int)) < 0.60

table(
    [
        ("16 + 4 D-opt runs (N=20)", *se_mult_4, float(np.max(C20_int)), floor_4),
        ("16 + 8 D-opt runs (N=24)", *se_mult_8, float(np.max(C24_int)), floor_8),
    ],
    ["Augmented design", "SE/sigma (AD)", "SE/sigma (CG)", "SE/sigma (EF)", "Max |r| among 2FIs", "Theoretical floor"],
    fmt="%.4f",
)
print(f"Max interaction SE reduction (8 vs 4 added runs): {100.0 * se_reduction:.1f}%")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Inspect the last two columns of the table: D-optimal binary exchange drives `Max |r|` close to the exact combinatorial lower bounds ( $0.7980$ vs. theoretical floor $0.7333$ at $N_2 = 4$, and $0.5854$ vs. floor $0.5556$ at $N_2 = 8$ —slightly above the pure three-column floor because D-optimality balances orthogonality against the main effects $A, D, F$ simultaneously). With $N_2 = 4$ added runs, $\operatorname{SE}(\hat{\beta})/\sigma$ sits between $0.346$ and $0.397$ (meaning the full factorial effect $2\hat{\beta}$ has standard error $\le 0.794\sigma$ ), which is entirely adequate when the dominant physical interaction exceeds $2\sigma$. Investing four more coils ( $N_2 = 8$, still saving $8$ runs relative to a 16-run fold-over) trims worst-case interaction standard errors by $29.1\%$ and drops pairwise collinearity to $0.585$.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Block-Shift Bias in Two-Stage CCD Assembly
#
# ### Problem Goal and Engineering Strategy
#
# Suppose Stage 1 executes a two-factor $2^2$ factorial plus $3$ center points ( $N_1 = 7$ ) and detects significant curvature. A week later on a fresh raw-material lot whose baseline yield has shifted upward by $\delta = +3.0\%$, Stage 2 adds $N_2 = 4$ axial runs with zero Stage-2 center points ( $N = 11$ ). We compare three Stage-2 layouts: (a) face-centered $\alpha = 1.0$, (b) orthogonally blocked $\alpha_{\text{orth}} = \sqrt{8/7}$, and (c) unrestricted D-optimal augmentation on $[-\sqrt{2}, +\sqrt{2}]^2$, proving algebraically why unblocked face-centered estimation incurs an exact $-3/19 \approx -0.1579\%$ bias on $\hat{\beta}_{11}$ while unblocked D-optimal augmentation suffers an even larger $+0.8578\%$ bias.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Orthogonal-blocking axial distance:** Substituting $k = 2, n_F = 4, n_{C1} = 3, n_{C2} = 0$ ( $N_1 = 7, N_2 = 4$ ) into Box and Hunter's Equation (11.5) gives
#
#    $$
#    \alpha_{\text{orth}} = \sqrt{\frac{n_F (2k + n_{C2})}{2(n_F + n_{C1})}} = \sqrt{\frac{4 \times 4}{2 \times 7}} = \sqrt{\frac{8}{7}} \approx 1.069045.
#    $$
#
#    Under $\alpha_{\text{orth}}$, both blocks share identical mean squared coordinate $\overline{x_l^2} = 4/7 \approx 0.5714$, making $x_1^2$ and $x_2^2$ strictly orthogonal to the centered block vector $\mathbf{b} = [-\frac{4}{11}\mathbf{1} _7^{\top}, +\frac{7}{11}\mathbf{1} _4^{\top}]^{\top}$.
#
# 2. **Exact derivation of the unblocked face-centered bias:** Under $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \delta \mathbf{d}_2 + \boldsymbol{\varepsilon}$ with Stage-2 indicator $\mathbf{d} _2 = [\mathbf{0} _7^{\top}, \mathbf{1} _4^{\top}]^{\top}$, omitting the block column biases OLS by $\operatorname{Bias}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{d}_2 \delta$. For the symmetric face-centered design ( $\alpha = 1$ ), the odd-degree columns $\{x_1, x_2, x_1 x_2\}$ have zero inner product with $\{1, x_1^2, x_2^2\}$ and with $\mathbf{d}_2$, decoupling the $3 \times 3$ intercept-quadratic normal equations on $\{1, x_1^2, x_2^2\}$:
#
#    $$
#    \mathbf{G}_{q} = \begin{bmatrix} 11 & 6 & 6 \\ 6 & 6 & 4 \\ 6 & 4 & 6 \end{bmatrix}, \qquad \mathbf{X}_q^{\top}\mathbf{d}_2 \delta = \delta \begin{bmatrix} 4 \\ 2 \\ 2 \end{bmatrix}.
#    $$
#
#    Here $\sum 1 = 11$, $\sum x_1^2 = 4(1) + 2(1) = 6$, $\sum x_1^4 = 6$, $\sum x_1^2 x_2^2 = 4(1) = 4$, and in Stage 2 $\sum_{i=8}^{11} 1 = 4$ while $\sum_{i=8}^{11} x_{i1}^2 = 2$. By symmetry $\operatorname{Bias}(\hat{\beta} _{11}) = \operatorname{Bias}(\hat{\beta} _{22}) = b_q$ alongside intercept bias $b_0$, reducing $\mathbf{G} _q [b_0, b_q, b_q]^{\top} = \delta [4, 2, 2]^{\top}$ to two scalar equations:
#
#    $$
#    11 b_0 + 12 b_q = 4\delta, \qquad 6 b_0 + 10 b_q = 2\delta \quad \Longrightarrow \quad (110 - 72) b_q = (22 - 24)\delta \quad \Longrightarrow \quad b_q = -\frac{2}{38}\delta = -\frac{1}{19}\delta.
#    $$
#
#    For $\delta = +3.0\%$, $\operatorname{Bias}(\hat{\beta}_{11}) = -3.0 / 19 = -0.157895\%$. Intuitively, Stage 2 sits closer to the origin on average ( $\overline{x_1^2} = 2/4 = 0.500 < 4/7 = 0.571$ ), so a positive $+3\%$ jump in Stage 2 lifts the interior relative to the corners, bending the unblocked quadratic fit downward (negative curvature bias). Conversely, unrestricted D-optimal augmentation on $[-\sqrt{2}, +\sqrt{2}]^2$ pushes Stage-2 runs out to extreme corners where $\overline{x_1^2} \gg 4/7$, reversing and amplifying the unblocked curvature bias.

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
    # Exact worst-case bias across pure quadratics (b_11, b_22 at indices 4, 5) — invariant to x_1 <-> x_2 tie-breaking
    u_vec = np.linalg.inv(M.T @ M) @ (M.T @ (delta_shift * d_stage2))
    idx_q = 4 + int(abs(u_vec[5]) > abs(u_vec[4]))
    bias_unblocked = float(u_vec[idx_q])
    M_blk = np.column_stack([M, b_cent_11])
    b_vec = np.linalg.inv(M_blk.T @ M_blk) @ (M_blk.T @ (delta_shift * d_stage2))
    bias_blocked = float(b_vec[idx_q])
    rows_ex2.append((nm, optimal.d_criterion(X_cand, t2), corr_b, bias_unblocked, bias_blocked))

assert rows_ex2[1][2] < 1e-14
assert abs(rows_ex2[1][3]) < 1e-14
assert np.isclose(rows_ex2[0][3], -3.0 / 19.0, atol=1e-12)
assert rows_ex2[2][3] > 0.80
assert all(abs(r[4]) < 1e-13 for r in rows_ex2)

table(rows_ex2, ["Stage-2 choice", "log det(X'X)", "Max |corr(b, term)|", "Unblocked b_ii bias (%)", "Blocked b_ii bias (%)"], fmt="%.4f")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Compare the three rows of the diagnostic table:
# - **Face-centered Stage 2:** At $\alpha = 1.0$, modest block-quadratic correlation ( $0.0690$ ) produces our hand-derived `-0.1579%` ( $-3/19$ ) unblocked curvature bias.
# - **Orthogonal-block Stage 2:** At $\alpha = \sqrt{8/7} \approx 1.0690$, `Max |corr(b, term)| = 0.0000` and quadratic bias equals `0.0000%` *even when the analyst forgets to include a block term*.
# - **Unrestricted D-optimal Stage 2:** Searching over $[-\sqrt{2}, +\sqrt{2}]^2$ maximizes unblocked $\log\det(\mathbf{X}^{\top}\mathbf{X}) = 12.4062$ by pushing Stage-2 runs to extreme outer vertices, creating strong block-quadratic correlation ( `0.6004` ) and injecting a severe `+0.8578%` *unblocked quadratic bias* —over five times larger than face-centered augmentation. Crucially, the final column (`Blocked b_ii bias = 0.0000%` on all three rows) shows that including the explicit stage indicator `b_cent_11` in regression eliminates block-shift bias for *any* non-singular Stage-2 geometry, though orthogonal blocking avoids paying any variance-inflation penalty for estimating $\delta$.

# %% [markdown]
# ## Exercise 3 — [Extend] Single-Factor Fold-Over Correlation Algebra on $2_{\text{III}}^{7-4}$
#
# ### Problem Goal and Engineering Strategy
#
# An 8-run saturated Resolution III $2_{\text{III}}^{7-4}$ screen (`D = AB, E = AC, F = BC, G = ABC`) tests seven process factors in minimal runs, leaving every main effect confounded with three two-factor interactions. When Factor $A$ emerges as the dominant main effect, executing a single-factor fold-over on $A$ adds $8$ runs with $A$ negated and $B \dots G$ unchanged. We will prove via a simple stage-indicator variable $S \in \{+1, -1\}$ why folding over on $A$ clears $A$ and *all six* `AX` interactions completely while leaving non-A effects mutually aliased.
#
# ### Step-by-Step Mathematical Derivation
#
# To make the 16-run correlation structure transparent without memorizing alias tables, introduce a stage-sign variable $S$ defined as $S = +1$ on the $8$ Stage-1 runs and $S = -1$ on the $8$ Stage-2 runs:
#
# 1. **Orthogonal 16-run full-factorial basis:** Let us verify why $\{A, B, C, S\}$ forms a complete 16-run $2^4$ full factorial. In Stage 1 ( $S = +1$ ), $(A, B, C)$ visits all $8$ corners of $\{\pm 1\}^3$. In Stage 2 ( $S = -1$ ), $(-A, B, C)$ again visits all $8$ corners of $\{\pm 1\}^3$ —which is the exact same set of $8$ triples. Therefore $(A, B, C, S)$ visits all $16$ distinct corners of $\{\pm 1\}^4$, making the $16$ Hadamard basis columns $\{I, A, B, C, S, AB, AC, \dots, ABCS\}$ mutually orthogonal ( $\mathbf{u}^{\top}\mathbf{v} = 0$ for any two distinct words).
#
# 2. **Expressing generated columns in the orthogonal basis:** For $D, E, F, G$ expressed in $\{A, B, C, S\}$, in Stage 1 ( $S = +1$ ) we have $D = +AB$. In Stage 2 ( $S = -1$ ), we flipped $A \mapsto -A$ *without* changing column $D$, so Stage-2 entries satisfy $D = (-A_{\text{new}}) B = -AB = S A B$. Checking both stages confirms that across all $16$ runs:
#
#    $$
#    D = SAB, \qquad E = SAC, \qquad F = BC, \qquad G = SABC.
#    $$
#
# 3. **Reading off all 28 main effects and two-factor interactions:** Using $A^2 = B^2 = C^2 = S^2 = I$:
#    - **7 main effects:** $A,  B,  C,  D = SAB,  E = SAC,  F = BC,  G = SABC$.
#    - **6 two-factor interactions involving A:** $AB,  AC,  AD = SB,  AE = SC,  AF = ABC,  AG = SBC$.
#    - **15 two-factor interactions not involving A:** Products among $\{B, C, SAB, SAC, BC, SABC\}$ (for instance, $CF = B$, $EG = BC \cdot S^2 A^2 = B$, $BD = SA$ ), all lying strictly inside $\{B, C, BC, SA, SAB, SAC, SABC\}$.
#
#    Inspect the three lists of Hadamard words: `{A}` and the six words `{AB, AC, SB, SC, ABC, SBC}` are *seven distinct basis columns* that do not overlap with each other or with any word in the remaining main-effect or non-A 2FI lists. Hence $A$ and every $AX$ interaction have exact zero correlation ( $\lvert r \rvert = 0$ ) with all $27$ other columns, whereas $B$, $CF$, and $EG$ all collapse onto the same basis column $B$ ( $\lvert r \rvert = 1$ ).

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
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

im = axes[0].imshow(C_28, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="equal")
cbar = fig.colorbar(im, ax=axes[0], pad=0.02)
cbar.set_label(r"Absolute correlation $|r|$ (-)")
tick_pos = [0, 3, 6, 9, 12, 17, 22, 27]
axes[0].set_xticks(tick_pos)
axes[0].set_xticklabels([eff_names[i] for i in tick_pos], rotation=45, ha="right")
axes[0].set_yticks(tick_pos)
axes[0].set_yticklabels([eff_names[i] for i in tick_pos])
axes[0].minorticks_off()
axes[0].axhline(6.5, color="white", lw=1.0, ls="--")
axes[0].axvline(6.5, color="white", lw=1.0, ls="--")
axes[0].axhline(12.5, color=COLORS["cerulean"], lw=1.0, ls=":")
axes[0].axvline(12.5, color=COLORS["cerulean"], lw=1.0, ls=":")
axes[0].set_xlabel(r"Main effects and 2FIs (16-run $A$-foldover)")
axes[0].set_ylabel("Main effects and 2FIs (-)")
panel_label(axes[0], "(a)", "Single-factor A-foldover |r| map")

n_added_grid = [2, 4, 6, 8, 12]
max_se_curve, max_corr_curve, floor_curve = [], [], []
for n_add in n_added_grid:
    Za = binary_d_augment(Xs, n_new=n_add, seed=200 + 10 * n_add)
    Ma = sub_cols(np.vstack([Xs, Za]))
    max_se_curve.append(float(np.max(np.sqrt(np.diag(np.linalg.inv(Ma.T @ Ma)))[4:])))
    Ca = np.abs(np.corrcoef(Ma[:, 4:].T) - np.eye(3))
    max_corr_curve.append(float(np.max(Ca)))
    floor_curve.append((16.0 - n_add / 3.0) / (16.0 + n_add))

axes[1].plot(n_added_grid, max_se_curve, "o-", color=COLORS["cobalt"], lw=1.8, label=r"Max interaction $\mathrm{SE} / \sigma$")
axes[1].plot(n_added_grid, max_corr_curve, "s--", color=COLORS["crimson"], lw=1.8, label=r"Max pairwise $|r|$ ($AD, CG, EF$)")
axes[1].plot(n_added_grid, floor_curve, ":", color=COLORS["muted"], lw=1.3, label=r"Combinatorial $|r|$ floor")
axes[1].set_xlabel(r"Added $D$-optimal runs $N_2$ (-)")
axes[1].set_ylabel("Precision or collinearity metric (-)")
axes[1].set_xticks(n_added_grid)
axes[1].set_ylim(0.0, 1.06)
axes[1].legend(loc="upper right", **leg_kw)
panel_label(axes[1], "(b)", "De-aliasing precision vs run cost")

show_figure(fig, "sol11_foldover_and_augmentation")

print(f"8-run Stage 1 total off-diagonal |r|=1 pairs: {int(np.sum(np.isclose(C_stage1_28 - np.eye(28), 1.0)) // 2)}")
print(f"16-run A-foldover off-diagonal |r|=1 pairs  : {int(np.sum(np.isclose(C_28 - np.eye(28), 1.0)) // 2)} (zero involving A or AX)")

# %% [markdown]
# ### Walkthrough of Printed Results and Verification Figure Guide
#
# In the 8-run Stage-1 $2_{\text{III}}^{7-4}$ fraction, all $28$ columns partition into $7$ completely aliased groups of size $4$, producing $7 \times \binom{4}{2} = 42$ off-diagonal pairs with $\lvert r \rvert = 1$. Appending the 8-run single-factor fold-over on $A$ cuts the completely aliased pairs from $42$ down to $21$, with **zero** remaining nonzero correlations involving $A$ or any $AX$ interaction.
#
# - **Panel (a)** displays the $28 \times 28$ absolute correlation matrix $\lvert r \rvert$ across main effects (`A..G`, indices $0 \dots 6$ before the white dashed dividers) and two-factor interactions (`AB..FG`, indices $7 \dots 27$ ). The cerulean dotted dividers at index $12.5$ isolate the six `AX` interactions (`AB, AC, AD, AE, AF, AG`). Uniform dark-violet zero cells across row/column `A` (index $0$ ) and across the entire `AB..AG` strip (indices $7 \dots 12$ ) confirm exact orthogonality against all $27$ other terms, while dark carmine off-diagonal cells in the non-A sub-blocks reflect surviving aliases such as `B = CF = EG`.
# - **Panel (b)** plots the sequential D-optimal run-cost curve from Exercise 1 across $N_2 \in \{2, 4, 6, 8, 12\}$ augmenting runs on `screening_2k7_3.csv`. The crimson dashed curve (`Max pairwise |r|`) hugs the dotted theoretical combinatorial floor $(16 - N_2/3)/(16 + N_2)$ closely across every run count, while `Max interaction SE / sigma` (cobalt solid curve) drops steeply from $N_2 = 2$ to $N_2 = 8$ before showing diminishing returns past $N_2 = 8$.
