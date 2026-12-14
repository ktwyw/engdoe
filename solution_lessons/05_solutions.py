# %% [markdown]
# # 05 · Worked Solutions — Screening Designs
#
# Companion self-study worked solutions for [Chapter 05 — Screening Designs: Plackett-Burman, Definitive Screening, and Elementary Effects](../notebooks/05_screening_designs.ipynb). Every exercise walks step by step from the engineering goal and hand-verifiable algebra through annotated NumPy verification code (`assert` checks) to a plain-language walkthrough of the printed tables and diagnostic figures.

# %% [markdown]
# ## Exercise 1 — [Verify] Plackett-Burman Cyclic Hadamard Construction and 8-Factor DSD Orthogonality
#
# ### Problem Goal and Engineering Strategy
#
# Two-level Plackett-Burman screens and three-level Definitive Screening Designs ( DSDs ) achieve their tight run economy through complementary algebraic symmetries: cyclic modular-square shifts for $N = 12$ Hadamard arrays versus conference-matrix sign fold-over for $N = 2k + 1$ DSDs. Our goal is to construct the 12-run, 11-factor Plackett-Burman array directly from elementary clock arithmetic ( modulo $11$, requiring zero abstract finite-field background ), verify its exact column orthogonality $\mathbf{P}^\top \mathbf{P} = 12\mathbf{I} _{11}$, and then audit the 17-run, 8-factor DSD (`sc.definitive_screening(8)`) to prove that spending just **one extra run** beyond a 16-run two-level $2^{8-4} _{\mathrm{IV}}$ fraction elevates all eight factors to three levels while maintaining strict main-effect orthogonality against all $28$ two-factor interactions and all $8$ mean-centered pure-quadratic terms.
#
# ### Step-by-Step Mathematical Derivation
#
# **1. Cyclic 12-run Plackett-Burman seed row via squaring modulo 11:**
# To build an 11-element sign vector for $q = 11$, square the integers $1, 2, 3, 4, 5$ and take their remainders upon division by $11$ ( noting that $(11 - m)^2 \equiv m^2 \pmod{11}$, so $6^2, \dots, 10^2$ repeat the exact same five remainders in reverse ):
#
# $$
# 1^2 = 1 \equiv 1, \quad 2^2 = 4 \equiv 4, \quad 3^2 = 9 \equiv 9, \quad 4^2 = 16 \equiv 5, \quad 5^2 = 25 \equiv 3 \pmod{11}.
# $$
#
# Thus the five nonzero quadratic residues modulo $11$ are $\{1, 3, 4, 5, 9\}$. Following Paley's (1933) convention for $q \equiv 3 \pmod 4$, assign `+1` to index $0$ and to the five quadratic-residue indices $\{1, 3, 4, 5, 9\}$ ( six `+1` entries in total ), and assign `-1` to the remaining five non-residue indices $\{2, 6, 7, 8, 10\}$:
#
# | Index $m \in \{0, \dots, 10\}$ | $0$ | $1$ | $2$ | $3$ | $4$ | $5$ | $6$ | $7$ | $8$ | $9$ | $10$ |
# | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
# | Square remainder status | origin | $1^2$ | non-res | $5^2$ | $2^2$ | $4^2$ | non-res | non-res | non-res | $3^2$ | non-res |
# | Seed sign $\mathbf{r} _0$ (`++-+++---+-`) | `+1` | `+1` | `-1` | `+1` | `+1` | `+1` | `-1` | `-1` | `-1` | `+1` | `-1` |
#
# Cyclically right-shifting $\mathbf{r} _0$ across shifts $0, 1, \dots, 10$ forms an $11 \times 11$ circulant block where every column contains six `+1`s and five `-1`s and any two distinct columns have inner product $-1$. Appending a twelfth row of eleven `-1` entries balances every column to six `+1`s and six `-1`s while adding $(-1)(-1) = +1$ to every off-diagonal dot product, giving $-1 + 1 = 0$ off the diagonal and $12$ on the diagonal: $\mathbf{P}^\top \mathbf{P} = 12\mathbf{I} _{11}$.
#
# **2. Folded 17-run eight-factor Definitive Screening Design:**
# Because $k = 8$ is even and $q = c - 1 = 7$ is prime, folding the $8 \times 8$ conference matrix $\mathbf{C}$ ( one `0` and seven `±1` entries per column, $\mathbf{C}^\top \mathbf{C} = 7\mathbf{I} _8$ ) into $\mathbf{D} = [\mathbf{C}; -\mathbf{C}; \mathbf{0} _8^\top]$ produces $N = 2(8) + 1 = 17$ runs with $\mathbf{D}^\top \mathbf{D} = 2(7)\mathbf{I} _8 = 14\mathbf{I} _8$. Across the top $8$ rows and middle $8$ rows, every main-effect column $\mathbf{d} _j$ reverses sign ( odd parity ), whereas every two-factor product $\mathbf{d} _l \odot \mathbf{d} _m$ and every centered pure-quadratic column $\tilde{\mathbf{q}} _m = \mathbf{d} _m^2 - \frac{14}{17}\mathbf{1} _{17}$ stays unchanged across the first $16$ rows ( even parity ) and sums to zero against $\mathbf{d} _j$ ( whose 17th entry is $0$ ). Hence $\mathbf{D}^\top \mathbf{X} _{\mathrm{2FI}} = \mathbf{0} _{8 \times 28}$ and $\mathbf{D}^\top \tilde{\mathbf{Q}} = \mathbf{0} _{8 \times 8}$. Notice also why centering $\mathbf{d} _m^2$ matters when testing dot products directly: the raw uncentered squared column $\mathbf{d} _m^2 \in \{0, 1\}^{17}$ still has zero inner product with every odd main-effect column $\mathbf{d} _j$ ( because $(+c_{ij})c_{im}^2 + (-c_{ij})c_{im}^2 = 0$ ), whereas subtracting its column mean $14 / 17$ additionally orthogonalizes $\tilde{\mathbf{q}} _m$ against the intercept $\mathbf{1} _{17}$, matching Gauss's full-model alias matrix row by row.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, screening as sc

# 1. Build the 12-run Plackett-Burman array by 11 cyclic right-shifts of ++-+++---+- plus an all -1 row
seed_row = np.array([1 if ch == "+" else -1 for ch in "++-+++---+-"], dtype=int)
P12_scratch = np.vstack([[np.roll(seed_row, shift) for shift in range(11)], -np.ones((1, 11), dtype=int)])
P12_lib = sc.plackett_burman(11)

assert np.array_equal(P12_scratch, P12_lib), "Cyclic Paley-11 matrix must match sc.plackett_burman(11)"
assert np.allclose(P12_scratch.T @ P12_scratch, 12.0 * np.eye(11)), "PB-12 columns must satisfy P^T P = 12 I"

# 2. Build the 17-run k = 8 DSD and check main-effect orthogonality against all 28 2FIs and 8 centered quadratics
D8 = sc.definitive_screening(8).astype(float)
I2_8, _ = sc.two_factor_interaction_columns(D8)
Q8_centered = D8**2 - np.mean(D8**2, axis=0, keepdims=True)

assert D8.shape == (17, 8)
assert np.allclose(D8.T @ D8, 14.0 * np.eye(8), atol=1e-12), "k=8 DSD must satisfy D^T D = 14 I_8"
assert np.max(np.abs(D8.T @ I2_8)) == 0.0, "DSD main effects must be strictly orthogonal to all 28 2FIs"
assert np.max(np.abs(D8.T @ Q8_centered)) < 1e-12, "DSD main effects must be orthogonal to centered quadratics"

print(
    f"Verified PB-12 shape {P12_scratch.shape} (P^T P = 12 I) and DSD-8 shape {D8.shape} "
    f"(17 runs vs 16 for 2^(8-4)_IV; max |D^T X_2FI| = {np.max(np.abs(D8.T @ I2_8)):.1e}, "
    f"max |D^T Q_centered| = {np.max(np.abs(D8.T @ Q8_centered)):.1e})."
)

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Our cyclic `np.roll` construction reproduces `sc.plackett_burman(11)` entry for entry on `(12, 11)` with exact Gram matrix $12\mathbf{I} _{11}$. On the 8-factor Definitive Screening Design (`shape (17, 8)`), the maximum inner product between any of the 8 main effects and any of the $\binom{8}{2} = 28$ two-factor interaction columns is exact floating-point zero (`0.0e+00`), and the maximum inner product against the 8 mean-centered quadratic columns is `0.0e+00`. Practically, spending $17$ coils instead of $16$ coils for a two-level $2^{8-4} _{\mathrm{IV}}$ fraction buys three levels per factor and individual quadratic-curvature identifiability whenever the active subspace collapses to two or three dominant variables.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Residual Interaction Forensics on the Coating Screen
#
# ### Problem Goal and Engineering Strategy
#
# When an analyst fits a main-effects-only model to a Resolution IV fractional factorial, omitted two-factor interactions do not bias the main effects—instead, they remain intact inside the residual vector $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}} _{\mathrm{main}}$. Our goal is to fit the 7-factor main-effects OLS model to the 16 factorial coils of `screening_2k7_3.csv` ( peel adhesion in $\mathrm{N/cm}$ across web tension $A$, drying-zone temperature $B$, primer concentration $C$, UV cure dose $D$, line speed $E$, nip pressure $F$, and corona pretreatment $G$ ), correlate $\mathbf{e}$ against all $\binom{7}{2} = 21$ candidate two-factor interaction columns, prove from the defining relation why three interactions tie at the exact same correlation, and apply effect heredity to select the physically active interaction.
#
# ### Step-by-Step Mathematical Derivation
#
# The 16 factorial coils of `screening_2k7_3.csv` were generated from base factors $A, B, C, D$ via $E = ABC$, $F = BCD$, and $G = ACD$. Multiplying the three generator words $I = ABCE$, $I = BCDF$, and $I = ACDG$ in all pairwise and three-way combinations ( cancelling squared letters $A^2 = I$ modulo 2 ) yields the complete defining relation:
#
# $$
# I = ABCE = BCDF = ACDG = ADEF = BDEG = ABFG = CEFG. \tag{S5.1}
# $$
#
# Notice that no word in Equation (S5.1) has length $3$ ( confirming Resolution IV: main effects are clear of all 2FIs ), while three words have length $4$ and contain the pair $AD$ or its aliases: multiplying $AD$ across $I = ACDG = ADEF$ gives:
#
# $$
# AD = AD(ACDG) = CG, \qquad AD = AD(ADEF) = EF \implies AD = CG = EF. \tag{S5.2}
# $$
#
# Because $\mathbf{x} _A \odot \mathbf{x} _D$, $\mathbf{x} _C \odot \mathbf{x} _G$, and $\mathbf{x} _E \odot \mathbf{x} _F$ are **the exact same 16-element vector** of $+1$ and $-1$ signs, their Pearson correlation $\lvert r_j \rvert$ with the main-effect residual vector $\mathbf{e}$ must be identical to machine precision, and appending any one of the three columns adds the exact same 1-df subspace, increasing $R^2$ by $(1 - R_{\mathrm{main}}^2) r_{AD}^2$.

# %%
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr[scr.run <= 16]
Xs = fr16[list("ABCDEFG")].to_numpy(dtype=float)
ys = fr16["adhesion"].to_numpy(dtype=float)

# Fit 8-parameter main-effects-only OLS model and correlate residuals against all 21 2FI columns
fit_main = linmod.fit(np.column_stack([np.ones(16), Xs]), ys, ["I"] + list("ABCDEFG"))
I2_coat, names_coat = sc.two_factor_interaction_columns(Xs)
corrs = np.array([abs(np.corrcoef(fit_main["resid"], I2_coat[:, j])[0, 1]) for j in range(I2_coat.shape[1])])

max_corr = float(np.max(corrs))
tied_top = [names_coat[j] for j in np.flatnonzero(np.isclose(corrs, max_corr, atol=1e-12))]
assert tied_top == ["AD", "CG", "EF"], f"Expected ['AD', 'CG', 'EF'], got {tied_top}"
assert max_corr > 0.90, f"Expected |r| > 0.90 on the aliased 2FI contrast, got {max_corr:.4f}"

# Augment main-effects model with AD column and verify variance explained
ad_col = I2_coat[:, names_coat.index("AD")]
fit_aug = linmod.fit(np.column_stack([np.ones(16), Xs, ad_col]), ys)
assert fit_aug["r2"] > 0.96, f"Adding AD contrast should lift R^2 above 0.96, got {fit_aug['r2']:.4f}"

table(
    [(nm, corrs[names_coat.index(nm)]) for nm in ["AD", "CG", "EF", "AF", "DF", "AB"]],
    ["Candidate 2FI column", "Residual |r| with main-effects fit [-]"],
    fmt="%.4f",
)
print(
    f"Main-effects R^2 = {fit_main['r2']:.4f} -> with AD+CG+EF contrast R^2 = {fit_aug['r2']:.4f} "
    f"(explains {100.0 * max_corr**2:.1f}% of residual SS)"
)

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Look at the printed correlation table: `AD`, `CG`, and `EF` tie identically at $\lvert r \rvert = 0.9949$, while every other candidate interaction (`AF`, `DF`, `AB`, ...) sits below $0.08$. Because $r^2 = 0.9949^2 = 0.9897$, that single aliased interaction column accounts for **99.0% of the unexplained residual sum of squares**, lifting overall model $R^2$ from `0.6740` all the way to `0.9967`. Which physical pair is responsible? Under strong effect heredity, primer concentration $C$, line speed $E$, and corona pretreatment $G$ were all inert in Chapter 05's Lenth screen, whereas *web tension* $A$ ( $+7.125\ \mathrm{N/cm}$ ) and *UV cure dose* $D$ ( $-5.985\ \mathrm{N/cm}$ ) were the two largest main effects—identifying mechanical-photochemical coupling $AD$ unambiguously. If domain engineers ever suspected a non-hereditary primer-corona interaction $CG$ alongside $AD$, executing just two targeted follow-up coils where $\mathbf{x} _A \odot \mathbf{x} _D = +1$ while $\mathbf{x} _C \odot \mathbf{x} _G = -1$ breaks the collinearity in Equation (S5.2) without repeating the 16-run block.

# %% [markdown]
# ## Exercise 3 — [Extend] Monte Carlo Interaction-Leakage Benchmark: PB-12 vs. DSD-13
#
# ### Problem Goal and Engineering Strategy
#
# For $k = 6$ candidate factors, a 12-run Plackett-Burman subarray (`N = 12`) and a 13-run Definitive Screening Design (`N = 13`) differ in cost by only **one experimental run**. Our goal is to quantify how their main-effect slope estimation errors ( root-mean-square error across all 6 slopes $\hat{\beta} _1, \dots, \hat{\beta} _6$ ) diverge across $300$ Monte Carlo trials as $m_{\mathrm{int}} \in \{0, 1, 2, 3\}$ active two-factor interactions of slope $\beta_{lm} = 2.0\ \mathrm{N/cm}$ accompany $\boldsymbol{\beta} _{\mathrm{main}} = (2, 2, 2, 0, 0, 0)^\top\ \mathrm{N/cm}$ under measurement noise $\sigma = 0.8\ \mathrm{N/cm}$.
#
# ### Step-by-Step Mathematical Derivation
#
# Decompose the expected squared slope error $\mathbb{E}[\lVert \hat{\boldsymbol{\beta}} _{\mathrm{main}} - \boldsymbol{\beta} _{\mathrm{main}} \rVert_2^2 / 6]$ into variance plus squared alias bias from Equation (5.3):
#
# 1. **12-run Plackett-Burman subarray** ( $\mathbf{P} _6 \in \{-1, +1\}^{12 \times 6}$ ): Because $\mathbf{P} _6^\top \mathbf{P} _6 = 12\mathbf{I} _6$, when $m_{\mathrm{int}} = 0$ the pure-noise slope RMSE equals $\sigma / \sqrt{12} = 0.8 / \sqrt{12} = 0.2309\ \mathrm{N/cm}$. However, each active interaction $(l, m)$ leaks $\pm (1/3)\beta_{lm} = \pm 0.6667\ \mathrm{N/cm}$ of bias onto all $4$ main effects $j \notin \{l, m\}$, adding $m_{\mathrm{int}} \times \frac{4}{6} \times (2.0 / 3)^2 = 0.2963 m_{\mathrm{int}}\ \mathrm{(N/cm)^2}$ to mean squared slope error. At $m_{\mathrm{int}} = 3$, theoretical RMSE climbs to $\sqrt{0.8^2 / 12 + 3(0.2963)} \approx \sqrt{0.0533 + 0.8889} \approx 0.97\ \mathrm{N/cm}$.
# 2. **13-run Definitive Screening Design** ( $\mathbf{D} _6 \in \{-1, 0, +1\}^{13 \times 6}$ ): Because three entries per column are zero, $\mathbf{D} _6^\top \mathbf{D} _6 = 10\mathbf{I} _6$, giving a slightly higher zero-interaction noise floor $\sigma / \sqrt{10} = 0.8 / \sqrt{10} = 0.2530\ \mathrm{N/cm}$. Crucially, because $\mathbf{A} _{\mathrm{main,2FI}} \equiv \mathbf{0}$, *interaction bias vanishes identically* for every count $m_{\mathrm{int}}$, locking DSD RMSE right at $0.2530\ \mathrm{N/cm}$ regardless of how many second-order couplings are active in the physical system.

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

fig, axes = figure(1, 2, width=7.8, height=3.4)

ax0 = axes[0]
order_idx = np.argsort(corrs)[::-1]
top_k = 10
bar_cols = [COLORS["crimson"] if corrs[i] > 0.90 else COLORS["cerulean"] for i in order_idx[:top_k]]
ax0.bar(np.arange(top_k), corrs[order_idx[:top_k]], color=bar_cols, width=0.68)
ax0.set_xticks(np.arange(top_k))
ax0.set_xticklabels([names_coat[i] for i in order_idx[:top_k]], rotation=45, ha="right")
ax0.minorticks_off()
ax0.set_ylim(0.0, 1.12)
ax0.set_xlabel("Two-factor interaction column")
ax0.set_ylabel(r"Residual correlation $|r|$")
panel_label(ax0, "(a)", "Coating residual 2FI forensics")

ax1 = axes[1]
ax1.plot(m_grid, rmse_pb, "o-", color=COLORS["crimson"], label=r"PB-12 ($N = 12, \pm 1/3$ aliasing)")
ax1.plot(m_grid, rmse_dsd, "s-", color=COLORS["cobalt"], label=r"DSD-13 ($N = 13$, orthogonal)")
ax1.axhline(sigma_noise / np.sqrt(10.0), ls="--", color=COLORS["muted"], lw=1.1, label=r"DSD noise floor $\sigma/\sqrt{10}$")
ax1.set_xticks(m_grid)
ax1.set_ylim(0.0, max(rmse_pb) * 1.25)
ax1.set_xlabel(r"Active 2FI count $m_{\mathrm{int}}$")
ax1.set_ylabel("Main-effect slope RMSE (N/cm)")
ax1.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax1, "(b)", "Interaction leakage: PB-12 vs DSD-13")

show_figure(fig, "sol05_screening_diagnostics")

# %% [markdown]
# ### Walkthrough of Printed Results and Two-Panel Figure Guide
#
# - **Monte Carlo table walkthrough:** At $m_{\mathrm{int}} = 0$, both empirical RMSEs match our hand-derived pure-noise formulas (`0.231 N/cm` on PB-12 vs. `0.253 N/cm` on DSD-13, reflecting 12 vs. 10 nonzero rows per column). As soon as *one* interaction activates ( $m_{\mathrm{int}} = 1$ ), PB-12 slope RMSE more than doubles to `0.59 N/cm`, climbing past `0.97 N/cm` at $m_{\mathrm{int}} = 3$, whereas DSD-13 stays flat at `0.25 N/cm` across all four rows.
# - **Figure Panel (a) (`sol05_screening_diagnostics`, left):** Displays the top 10 residual correlations from Exercise 2 on `screening_2k7_3.csv`. The three crimson bars (`AD`, `CG`, `EF`) stand at an identical ceiling of $\lvert r \rvert = 0.995$, towering over the cerulean noise bars below $0.08$ and visually confirming the 3-way Resolution IV alias chain of Equation (S5.2).
# - **Figure Panel (b) (`sol05_screening_diagnostics`, right):** Plots main-effect slope RMSE across $m_{\mathrm{int}} \in \{0, 1, 2, 3\}$. The cobalt DSD-13 squares ride horizontally along the dashed $\sigma / \sqrt{10} = 0.253\ \mathrm{N/cm}$ theoretical noise floor, while the crimson PB-12 circles climb steeply away—showing why investing a single extra run in a folded conference DSD is compelling insurance whenever two-factor interactions cannot be ruled out a priori.
