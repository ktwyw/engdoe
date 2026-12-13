# %% [markdown]
# # 05 · Worked Solutions: Screening Designs
#
# Companion worked solutions for [Chapter 05 — Screening Designs: Plackett-Burman, Definitive Screening, and Elementary Effects](../notebooks/05_screening_designs.ipynb). Each solution derives the governing algebraic relationship, verifies numerical identities via explicit `assert` checks, and interprets the physical process consequences.

# %% [markdown]
# ## Exercise 1 — [Verify] Plackett-Burman Cyclic Hadamard Construction and 8-Factor DSD Orthogonality
#
# ### Mathematical Derivation
#
# Paley's 12-run Plackett-Burman matrix derives from the quadratic residues of $\mathrm{GF}(11)$: among $0, 1, \dots, 10$, the nonzero squares modulo $11$ are $\{1, 3, 4, 5, 9\}$, yielding the length-11 cyclic seed vector $\mathbf{r}_0 = (+1, +1, -1, +1, +1, +1, -1, -1, -1, +1, -1)$ (`++-+++---+-`). Right-shifting $\mathbf{r}_0$ cyclically $11$ times forms an $11 \times 11$ circulant block whose off-diagonal column inner products equal $-1$; appending a twelfth row of all $-1$ entries adds $+1$ to every pair, yielding $\mathbf{P}^\top \mathbf{P} = 12\mathbf{I}_{11}$.
#
# For the $k = 8$ Definitive Screening Design, $c = 8$ ( with prime $q = c - 1 = 7$ ) produces a $17 \times 8$ folded conference matrix $\mathbf{D} = [\mathbf{C}; -\mathbf{C}; \mathbf{0} _8^\top]$. Because each column of $\mathbf{C}$ has one diagonal zero and $c - 1 = 7$ unit entries, $\mathbf{D}^\top \mathbf{D} = 2(8 - 1)\mathbf{I} _8 = 14\mathbf{I} _8$, requiring $17$ runs compared with $16$ runs for a regular Resolution IV $2^{8-4} _{\mathrm{IV}}$ fraction. By odd-even fold-over parity across $+\mathbf{C}$ and $-\mathbf{C}$, every main-effect column $\mathbf{d} _j$ has zero inner product with all $\binom{8}{2} = 28$ two-factor interactions and all $8$ mean-centered pure-quadratic columns $\mathbf{d} _m^2 - \overline{\mathbf{d} _m^2}$.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, screening as sc

seed_row = np.array([1 if ch == "+" else -1 for ch in "++-+++---+-"], dtype=int)
P12_scratch = np.vstack([[np.roll(seed_row, shift) for shift in range(11)], -np.ones((1, 11), dtype=int)])
P12_lib = sc.plackett_burman(11)

assert np.array_equal(P12_scratch, P12_lib), "Cyclic Paley-11 matrix must match sc.plackett_burman(11)"
assert np.allclose(P12_scratch.T @ P12_scratch, 12.0 * np.eye(11)), "PB-12 columns must satisfy P^T P = 12 I"

D8 = sc.definitive_screening(8).astype(float)
I2_8, _ = sc.two_factor_interaction_columns(D8)
Q8_centered = D8**2 - np.mean(D8**2, axis=0, keepdims=True)

assert D8.shape == (17, 8)
assert np.allclose(D8.T @ D8, 14.0 * np.eye(8), atol=1e-12), "k=8 DSD must satisfy D^T D = 14 I_8"
assert np.max(np.abs(D8.T @ I2_8)) == 0.0, "DSD main effects must be strictly orthogonal to all 28 2FIs"
assert np.max(np.abs(D8.T @ Q8_centered)) < 1e-12, "DSD main effects must be orthogonal to centered quadratics"

print(
    f"Verified PB-12 shape {P12_scratch.shape} (P^T P = 12 I) and DSD-8 shape {D8.shape} "
    f"(17 runs vs 16 for 2^(8-4)_IV; max |D^T X_2FI| = {np.max(np.abs(D8.T @ I2_8)):.1e})."
)

# %% [markdown]
# ### Physical Interpretation
#
# Adding just one extra coil beyond the 16-run $2^{8-4} _{\mathrm{IV}}$ fraction elevates every factor from two levels to three levels, preserving complete main-effect orthogonality against two-factor interactions while enabling individual pure-quadratic curvature estimation without a separate axial stage when only two or three factors prove active.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Residual Interaction Forensics on the Coating Screen
#
# ### Mathematical Derivation
#
# In `screening_2k7_3.csv`, the 16 factorial coils follow generators $E = ABC$, $F = BCD$, and $G = ACD$. Multiplying the three generator words $ABCE$, $BCDF$, and $ACDG$ in pairs and triples modulo 2 yields the seven nontrivial words of the defining relation:
#
# $$
# I = ABCE = BCDF = ACDG = ADEF = BDEG = ABFG = CEFG. \tag{S5.1}
# $$
#
# Multiplying $AD$ through Equation (S5.1) produces the three-way two-factor alias chain $AD = EF$ ( from $ADEF$ ) $= CG$ ( from $ACDG$ ). Consequently, the columns $\mathbf{x} _A \odot \mathbf{x} _D$, $\mathbf{x} _C \odot \mathbf{x} _G$, and $\mathbf{x} _E \odot \mathbf{x} _F$ are *identical vectors* in $\{-1, +1\}^{16}$. Any unexplained variation left in the residual vector $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}} _{\mathrm{main}}$ by an active $AD$ coupling correlates equally with all three columns.

# %%
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr[scr.run <= 16]
Xs = fr16[list("ABCDEFG")].to_numpy(dtype=float)
ys = fr16["adhesion"].to_numpy(dtype=float)

fit_main = linmod.fit(np.column_stack([np.ones(16), Xs]), ys, ["I"] + list("ABCDEFG"))
I2_coat, names_coat = sc.two_factor_interaction_columns(Xs)
corrs = np.array([abs(np.corrcoef(fit_main["resid"], I2_coat[:, j])[0, 1]) for j in range(I2_coat.shape[1])])

max_corr = float(np.max(corrs))
tied_top = [names_coat[j] for j in np.flatnonzero(np.isclose(corrs, max_corr, atol=1e-12))]
assert tied_top == ["AD", "CG", "EF"], f"Expected ['AD', 'CG', 'EF'], got {tied_top}"
assert max_corr > 0.90, f"Expected |r| > 0.90 on the aliased 2FI contrast, got {max_corr:.4f}"

ad_col = I2_coat[:, names_coat.index("AD")]
fit_aug = linmod.fit(np.column_stack([np.ones(16), Xs, ad_col]), ys)
assert fit_aug["r2"] > 0.96, f"Adding AD contrast should lift R^2 above 0.96, got {fit_aug['r2']:.4f}"

table(
    [(nm, corrs[names_coat.index(nm)]) for nm in ["AD", "CG", "EF", "AF", "DF", "AB"]],
    ["Candidate 2FI column", "Residual |r| with main-effects fit [-]"],
    fmt="%.4f",
)
print(f"Main-effects R^2 = {fit_main['r2']:.4f} -> with AD+CG+EF contrast R^2 = {fit_aug['r2']:.4f}")

# %% [markdown]
# ### Physical Interpretation
#
# Residual forensics narrows 21 candidate two-factor interactions down to a single 1-df subspace $\mathrm{span}\{\mathbf{x} _A \odot \mathbf{x} _D\}$, accounting for over $97\%$ of the residual sum of squares ( $\lvert r \rvert = 0.986$, lifting total $R^2$ from $0.708$ to $0.992$ ). Because oven temperature $A$ and plasma power $D$ are the two strongest main effects while primer solids $C$, nip pressure $E$, and surfactant $G$ lie in the noise, strong effect heredity points physically to thermal activation of plasma-treated surface groups ( $AD$ ).

# %% [markdown]
# ## Exercise 3 — [Extend] Monte Carlo Interaction-Leakage Benchmark: PB-12 vs. DSD-13
#
# ### Mathematical Derivation
#
# For $k = 6$ factors, the 12-run Plackett-Burman subarray $\mathbf{P} _6 \in \{-1, +1\}^{12 \times 6}$ satisfies $\mathbf{P} _6^\top \mathbf{P} _6 = 12\mathbf{I} _6$, giving pure-noise slope standard error $\sigma / \sqrt{12} = 0.8 / \sqrt{12} \approx 0.231\ \mathrm{N/cm}$, but each omitted interaction $\beta_{lm} = 2.0\ \mathrm{N/cm}$ injects $\pm (1/3)(2.0) = \pm 0.667\ \mathrm{N/cm}$ bias into the four main effects $j \notin \{l, m\}$. Conversely, the 13-run Definitive Screening Design $\mathbf{D} _6 \in \{-1, 0, +1\}^{13 \times 6}$ ( $c = 6$ ) satisfies $\mathbf{D} _6^\top \mathbf{D} _6 = 10\mathbf{I} _6$ and $\mathbf{A} _{\mathrm{main,2FI}} = \mathbf{0}$, so its main-effect slope RMSE stays anchored at the pure-noise floor $\sigma / \sqrt{10} = 0.8 / \sqrt{10} \approx 0.253\ \mathrm{N/cm}$ regardless of how many interactions are active.

# %%
P6 = sc.plackett_burman(11)[:, :6].astype(float)
D6 = sc.definitive_screening(6).astype(float)
X1_p6 = np.column_stack([np.ones(len(P6)), P6])
X1_d6 = np.column_stack([np.ones(len(D6)), D6])
I2_p6, _ = sc.two_factor_interaction_columns(P6)
I2_d6, _ = sc.two_factor_interaction_columns(D6)

beta_true = np.array([2.0, 2.0, 2.0, 0.0, 0.0, 0.0])
sigma_noise = 0.8
m_grid = [0, 1, 2, 3]
rmse_pb, rmse_dsd = [], []

for m_int in m_grid:
    sq_err_pb, sq_err_dsd = [], []
    for trial in range(300):
        gt = R(5000 + 100 * m_int + trial)
        b_int = np.zeros(I2_p6.shape[1])
        if m_int > 0:
            b_int[gt.choice(I2_p6.shape[1], m_int, replace=False)] = 2.0
        y_pb = 50.0 + P6 @ beta_true + I2_p6 @ b_int + gt.normal(0.0, sigma_noise, len(P6))
        y_dsd = 50.0 + D6 @ beta_true + I2_d6 @ b_int + gt.normal(0.0, sigma_noise, len(D6))
        bhat_pb = np.linalg.lstsq(X1_p6, y_pb, rcond=None)[0][1:]
        bhat_dsd = np.linalg.lstsq(X1_d6, y_dsd, rcond=None)[0][1:]
        sq_err_pb.append(np.mean((bhat_pb - beta_true) ** 2))
        sq_err_dsd.append(np.mean((bhat_dsd - beta_true) ** 2))
    rmse_pb.append(float(np.sqrt(np.mean(sq_err_pb))))
    rmse_dsd.append(float(np.sqrt(np.mean(sq_err_dsd))))

assert rmse_dsd[-1] < 0.35, f"DSD slope RMSE at m_int=3 must stay < 0.35 N/cm, got {rmse_dsd[-1]:.3f}"
assert rmse_pb[-1] > 0.65, f"PB slope RMSE at m_int=3 must exceed 0.65 N/cm, got {rmse_pb[-1]:.3f}"

table(
    list(zip(m_grid, rmse_pb, rmse_dsd)),
    ["Active 2FIs m_int [-]", "PB-12 slope RMSE [N/cm]", "DSD-13 slope RMSE [N/cm]"],
    fmt="%.4f",
)

fig, axes = figure(1, 2, width=7.6, height=3.3)

ax0 = axes[0]
order_idx = np.argsort(corrs)[::-1]
top_k = 10
bar_cols = [COLORS["crimson"] if corrs[i] > 0.90 else COLORS["cerulean"] for i in order_idx[:top_k]]
ax0.bar(np.arange(top_k), corrs[order_idx[:top_k]], color=bar_cols, width=0.68)
ax0.set_xticks(np.arange(top_k))
ax0.set_xticklabels([names_coat[i] for i in order_idx[:top_k]], rotation=45, ha="right")
ax0.minorticks_off()
ax0.set_ylim(0.0, 1.12)
ax0.set_xlabel("Two-factor interaction column [-]")
ax0.set_ylabel("Residual correlation |r| [-]")
panel_label(ax0, "(a)", "Coating residual 2FI forensics")

ax1 = axes[1]
ax1.plot(m_grid, rmse_pb, "o-", color=COLORS["crimson"], label="PB-12 (N = 12, +-1/3 aliasing)")
ax1.plot(m_grid, rmse_dsd, "s-", color=COLORS["cobalt"], label="DSD-13 (N = 13, orthogonal)")
ax1.axhline(sigma_noise / np.sqrt(10.0), ls="--", color=COLORS["muted"], lw=1.1, label="DSD noise floor sigma/sqrt(10)")
ax1.set_xticks(m_grid)
ax1.set_ylim(0.0, max(rmse_pb) * 1.22)
ax1.set_xlabel("Active 2FI count m_int [-]")
ax1.set_ylabel("Main-effect slope RMSE [N/cm]")
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(b)", "Interaction leakage: PB-12 vs DSD-13")

show_figure(fig, "sol05_screening_diagnostics")

# %% [markdown]
# ### Physical Interpretation
#
# When interactions are absent ( $m_{\mathrm{int}} = 0$ ), the 12-run Plackett-Burman array enjoys a slightly lower slope RMSE ( $0.23\ \mathrm{N/cm}$ ) than the 13-run DSD ( $0.25\ \mathrm{N/cm}$ ) because all 12 rows sit at $\pm 1$ rather than placing zeros on three rows. Once active two-factor interactions of comparable magnitude enter ( $m_{\mathrm{int}} \ge 1$ ), PB-12 error climbs past $0.85\ \mathrm{N/cm}$ at $m_{\mathrm{int}} = 3$, whereas the DSD-13 estimator remains invariant at its $0.25\ \mathrm{N/cm}$ pure-noise floor—demonstrating why spending one extra run on a folded conference design protects physical screening campaigns when synergistic couplings are plausible.
