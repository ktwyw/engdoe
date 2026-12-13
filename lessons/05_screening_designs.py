# %% [markdown]
# # 05 · Screening Designs: Plackett-Burman, Definitive Screening, and Elementary Effects
#
# Industrial process development rarely begins with two or three isolated variables. A roll-to-roll coating line, catalytic reactor, or plasma etch chamber typically presents six to twenty candidate controls—temperatures, line speeds, solids fractions, pretreatment powers, additive concentrations, and dwell times—under a budget of twelve to twenty experimental runs. Most physical processes obey effect sparsity: a small subset of factors drives primary response variation while the rest sit near the noise floor. Screening designs exploit effect sparsity to isolate active main effects in roughly $k + 1$ to $2k + 1$ runs before committing runs to response-surface optimization.
#
# Choosing a screening architecture requires knowing how omitted curvature and interactions bias main-effect estimates. Regular Resolution III fractions alias omitted two-factor interactions onto specific main effects with unit weights; non-regular Plackett-Burman arrays disperse each interaction across many main effects at fractional weight; Definitive Screening Designs fold conference matrices so main effects become orthogonal to every quadratic and two-factor interaction term; and Morris trajectories screen high-dimensional nonlinear simulators at linear cost in factor count.
#
# **Prerequisites:** [Chapter 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb) (effect sparsity and Lenth's method) and [Chapter 04](../notebooks/04_regular_fractions_and_aliasing.ipynb) (regular fractional factorials and defining relations).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** the linear alias matrix $\mathbf{A} = (\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{X} _2$ and contrast unit aliasing in regular $2^{7-4} _{\mathrm{III}}$ fractions against $\pm 1/3$ partial aliasing in 12-run Plackett-Burman Hadamard arrays.
# 2. **Construct** Paley conference matrices over finite fields and fold them into Jones-Nachtsheim Definitive Screening Designs of $2k + 1$ runs ( or $2k + 3$ for odd $k$ ) whose main effects are orthogonal to all quadratic and two-factor interaction terms.
# 3. **Implement** Morris randomized one-at-a-time trajectories on a discrete hypercube grid to separate inert, purely linear, and nonlinear or interacting inputs via $\mu_j^{\ast}$ and $\sigma_j$.
# 4. **Diagnose** active factors, aliased two-factor interaction chains, curvature, and false-discovery risk on a seven-factor polymer coating campaign (`screening_2k7_3.csv`) and Monte Carlo simulations.
#
# ### Engineering Context
#
# We examine two complementary engineering screening campaigns:
#
# - **Pilot coating line (`screening_2k7_3.csv`, Tier 2 synthetic recovery benchmark):** Peel adhesion in $\mathrm{N/cm}$ on a polymer film coating line depends potentially on seven controls: oven temperature $A$ in $\mathrm{^\circ C}$, line speed $B$ in $\mathrm{m/min}$, primer solids $C$ in $\mathrm{wt\%}$, corona-plasma power $D$ in $\mathrm{kW}$, nip pressure $E$ in $\mathrm{bar}$, curing airflow $F$ in $\mathrm{m^3/min}$, and surfactant concentration $G$ in $\mathrm{ppm}$. A shift budget of 19 coils accommodates a 16-run Resolution IV $2^{7-3} _{\mathrm{IV}}$ fraction plus 3 center coils to test quadratic curvature.
# - **High-dimensional simulator (`models.simulator_5d`, Tier 1 deterministic sensitivity benchmark):** When a transport or reactor simulator has $k = 5$ to $30$ inputs with non-polynomial couplings on $[0, 1]^k$, Morris elementary effects evaluate randomized grid trajectories in $R(k + 1)$ calls to isolate strictly inert inputs from linear and nonlinear drivers.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Coded Coordinates and the Alias Matrix
#
# Physical settings $u_j$ with center $u_{j,0}$ and half-range $\Delta u_j > 0$ map to dimensionless coded coordinates $x_j \in [-1, +1]$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \quad u_{j,0} = \frac{u_{j,\max} + u_{j,\min}}{2}, \quad \Delta u_j = \frac{u_{j,\max} - u_{j,\min}}{2}, \quad j = 1, \dots, k. \tag{5.1}
# $$
#
# Suppose an analyst fits the first-order model matrix $\mathbf{X} _1 = [\mathbf{1} _N, \mathbf{X}] \in \mathbb{R}^{N \times (k+1)}$ while the physical response also depends on omitted interaction and quadratic columns $\mathbf{X} _2 \in \mathbb{R}^{N \times p_2}$:
#
# $$
# \mathbf{y} = \mathbf{X}_1 \boldsymbol{\beta}_1 + \mathbf{X}_2 \boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}, \quad \mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}, \quad \operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \mathbf{I}_N, \tag{5.2}
# $$
#
# where $\beta_j$ is the coded slope ( half of the two-level factorial effect $2\beta_j$ ). When $\mathbf{X} _1$ has full column rank, ordinary least squares gives $\hat{\boldsymbol{\beta}} _1 = (\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{y}$, whose expectation obeys Gauss's alias identity:
#
# $$
# \mathbb{E}[\hat{\boldsymbol{\beta}}_1] = \boldsymbol{\beta}_1 + \mathbf{A}\boldsymbol{\beta}_2, \quad \mathbf{A} = (\mathbf{X}_1^\top \mathbf{X}_1)^{-1}\mathbf{X}_1^\top \mathbf{X}_2. \tag{5.3}
# $$
#
# Two-level screening families differ directly through $\mathbf{A}$:
#
# 1. **Regular Resolution III fractions** ( $2^{7-4} _{\mathrm{III}}$ in $N = 8$ runs ): Columns form an abelian group under elementwise multiplication, so $\mathbf{X} _1^\top \mathbf{X} _1 = N\mathbf{I} _{k+1}$ and each two-factor interaction $\mathbf{x} _l \odot \mathbf{x} _m$ equals ( up to sign ) one column of $\mathbf{X} _1$ and is orthogonal to all others. Entries of $\mathbf{A}$ lie strictly in $\{0, -1, +1\}$: one active interaction corrupts one specific main effect at full strength.
# 2. **Plackett-Burman Hadamard screens (Plackett & Burman 1946):** Orthogonal $\pm 1$ designs exist whenever $N$ is a multiple of $4$, including $N = 12, 20, 24$. The 12-run design for up to $k = 11$ factors shifts a length-11 quadratic-residue row 11 times and appends a twelfth row of $-1$ entries, satisfying $\mathbf{X} _1^\top \mathbf{X} _1 = 12\mathbf{I} _{12}$. Every interaction $\mathbf{x} _l \odot \mathbf{x} _m$ is orthogonal to $\mathbf{x} _l$ and $\mathbf{x} _m$ but has inner product $\pm 4$ with every third column $\mathbf{x} _j$ ( $j \notin \{l, m\}$ ), giving $\mathbf{A} _{j,lm} = \pm 4/12 = \pm 1/3$.
#
# ### Definitive Screening Designs via Conference Matrices
#
# Two-level designs cannot separate pure-quadratic columns $\mathbf{x} _j^2 \equiv \mathbf{1} _N$ from the intercept. Jones & Nachtsheim (2011) and Xiao, Lin & Bai (2012) build three-level screens from an even-order conference matrix $\mathbf{C} \in \{0, -1, +1\}^{c \times c}$ with $\mathbf{C} _{ii} = 0$, $\mathbf{C} _{ij} = \pm 1$ ( $i \neq j$ ), and $\mathbf{C}^\top \mathbf{C} = (c - 1)\mathbf{I} _c$ ( constructed via Paley's Galois-field character when $q = c - 1$ is an odd prime power ). Folding $\mathbf{C}$ over $-\mathbf{C}$ with a center run gives $\mathbf{D}$:
#
# $$
# \mathbf{C}^\top \mathbf{C} = (c - 1)\mathbf{I}_c, \quad \mathbf{D} = \begin{bmatrix} \mathbf{C} \\ -\mathbf{C} \\ \mathbf{0}_c^\top \end{bmatrix} \in \{-1, 0, +1\}^{(2c+1) \times c}. \tag{5.4}
# $$
#
# For even $k$, $c = k$ uses $N = 2k + 1$ runs; odd $k$ promotes to $c = k + 1$ ( $N = 2k + 3$ runs ) and drops the trailing column. By odd-even parity across $+\mathbf{C}$ and $-\mathbf{C}$:
#
# - Main effects are mutually orthogonal: $\mathbf{D}^\top \mathbf{D} = 2(c - 1)\mathbf{I}_c$.
# - Every main-effect column $\mathbf{d} _j$ is an odd function of sign reversal, whereas $\mathbf{1} _N$, every interaction $\mathbf{d} _l \odot \mathbf{d} _m$, and every pure quadratic $\mathbf{d} _m^2$ is even across the first $2c$ rows and zero at the center row. Hence $\mathbf{d} _j^\top (\mathbf{d} _l \odot \mathbf{d} _m) = 0$ and $\mathbf{d} _j^\top \mathbf{d} _m^2 = 0$: every main-effect row of $\mathbf{A}$ **vanishes identically** against all quadratic and two-factor terms.
# - Each $\mathbf{d} _m^2$ places zeros at rows $m$, $c + m$, and $2c + 1$, making all $k$ pure-quadratic columns linearly independent of the intercept and mutually estimable when active factors are sparse.
#
# ### Morris Elementary Effects
#
# On a grid of $p$ levels $\{0, 1/(p-1), \dots, 1\}^k$ ( even $p \ge 4$ ) with step $\Delta = p / [2(p - 1)]$, Morris (1991) generates $R$ randomized one-at-a-time trajectories of $k + 1$ points. Campolongo, Cariboni & Saltelli (2007) rank each input using the mean absolute elementary effect $\mu_j^{\ast}$ and dispersion $\sigma_j$:
#
# $$
# d_j^{(r)} = \frac{f(\mathbf{x}^{(r)} + s_j^{(r)}\Delta \mathbf{e}_j) - f(\mathbf{x}^{(r)})}{s_j^{(r)}\Delta}, \quad \mu_j^{\ast} = \frac{1}{R}\sum_{r=1}^R \lvert d_j^{(r)} \rvert, \quad \sigma_j = \sqrt{\frac{1}{R - 1}\sum_{r=1}^R \left(d_j^{(r)} - \mu_j\right)^2}, \tag{5.5}
# $$
#
# where $\mu_j = R^{-1}\sum_{r=1}^R d_j^{(r)}$ and $s_j^{(r)} \in \{-1, +1\}$. Ranking by $\mu_j^{\ast}$ prevents symmetric curvature from cancelling signed slopes, while $\sigma_j > 0$ diagnoses nonlinearity or interaction.
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u_j, u_{j,0}, \Delta u_j$ | Natural setting, midpoint, and half-range | Process units ( $\mathrm{^\circ C}$, $\mathrm{kW}$, $\mathrm{bar}$ ) |
# | $x_j$ | Coded factor coordinate | $[-1, +1]$ or $[0, 1]$ |
# | $\mathbf{X} _1, \mathbf{X} _2$ | Fitted first-order and omitted second-order matrices | Dimensionless, $N \times (k+1)$ and $N \times p_2$ |
# | $\boldsymbol{\beta} _1, \boldsymbol{\beta} _2$ | First-order and omitted regression slopes | Response units ( $\mathrm{N/cm}$ ) |
# | $\mathbf{A}$ | Alias matrix $(\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{X} _2$ | Dimensionless bias weights |
# | $\mathbf{C}, \mathbf{D}$ | Conference matrix and folded DSD matrix | Entries in $\{-1, 0, +1\}$, $(2c+1) \times c$ |
# | $\Delta, d_j^{(r)}$ | Morris grid step and elementary effect | Dimensionless; response units |
# | $\mu_j^{\ast}, \sigma_j$ | Mean absolute elementary effect and dispersion | Response units |
#
# ### Worked Arithmetic Example: Omitted Interaction Bias
#
# Suppose factors $x_1$ and $x_2$ carry an omitted interaction slope $\beta_{12} = +3.0\ \mathrm{N/cm}$, while factor $x_3$ is inert ( $\beta_3 = 0.0\ \mathrm{N/cm}$ ):
#
# 1. **Regular fractional design** $2^{3-1} _{\mathrm{III}}$ ( $N = 4$, generator $x_3 = x_1 x_2$ ): Column $\mathbf{x} _1 \odot \mathbf{x} _2$ equals $\mathbf{x} _3$, so $\mathbf{A} _{3,12} = 4/4 = +1$ and $\mathbb{E}[\hat{\beta} _3] = 0 + (+1)(3.0) = +3.0\ \mathrm{N/cm}$.
# 2. **Plackett-Burman 12-run array** ( first 3 columns ): Here $\mathbf{x} _3^\top \mathbf{x} _3 = 12$ and $\mathbf{x} _3^\top (\mathbf{x} _1 \odot \mathbf{x} _2) = -4$, so $\mathbf{A} _{3,12} = -4/12 = -1/3$ and $\mathbb{E}[\hat{\beta} _3] = (-1/3)(3.0) = -1.0\ \mathrm{N/cm}$.
# 3. **Definitive Screening Design** ( $k = 3 \implies c = 4$, $N = 9$ ): Each triple product $C_{i1}C_{i2}C_{i3}$ in $+\mathbf{C}$ is cancelled by $(-C_{i1})(-C_{i2})(-C_{i3}) = -C_{i1}C_{i2}C_{i3}$ in $-\mathbf{C}$, giving $\mathbf{A} _{3,12} = 0/6 = 0$ and $\mathbb{E}[\hat{\beta} _3] = 0.0\ \mathrm{N/cm}$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before invoking `engdoe.screening`, we write both core linear-algebra kernels in pure NumPy: QR-based computation of $\mathbf{A}$ and Paley's quadratic-residue conference fold-over for prime $q = c - 1$. We assert exact agreement with `engdoe` and confirm our three hand-calculated bias values.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, models, screening as sc


def alias_matrix_scratch(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """Compute A = (X1^T X1)^(-1) X1^T X2 via QR least squares."""
    return np.linalg.lstsq(np.asarray(X1, float), np.asarray(X2, float), rcond=None)[0]


def paley_dsd_scratch(k: int) -> np.ndarray:
    """Construct a Definitive Screening Design for prime q = c - 1 >= k (even c)."""
    c = k + 1 if (k % 2 == 1) else k
    q = c - 1
    residues = {(m * m) % q for m in range(1, q)}
    Q = np.zeros((q, q), dtype=int)
    for a in range(q):
        for b in range(q):
            diff = (b - a) % q
            Q[a, b] = 0 if diff == 0 else (1 if diff in residues else -1)
    C = np.zeros((c, c), dtype=int)
    C[0, 1:] = 1
    C[1:, 0] = 1 if (q % 4 == 1) else -1
    C[1:, 1:] = Q
    return np.vstack([C, -C, np.zeros((1, c), dtype=int)])[:, :k]


D6_scratch = paley_dsd_scratch(6)
assert np.array_equal(D6_scratch, sc.definitive_screening(6))
assert np.allclose(D6_scratch.T @ D6_scratch, 10.0 * np.eye(6))

X1_dsd = np.column_stack([np.ones(len(D6_scratch)), D6_scratch])
I2_dsd, _ = sc.two_factor_interaction_columns(D6_scratch)
X2_dsd = np.column_stack([I2_dsd, D6_scratch**2])
A_dsd = alias_matrix_scratch(X1_dsd, X2_dsd)
assert np.allclose(A_dsd, sc.alias_matrix(X1_dsd, X2_dsd), atol=1e-14)
assert np.max(np.abs(A_dsd[1:, :])) < 1e-14

d_231 = fr.design(3, 1, ["C=AB"])["X"]
A_231 = alias_matrix_scratch(np.column_stack([np.ones(4), d_231]), (d_231[:, 0] * d_231[:, 1])[:, None])
P3 = sc.plackett_burman(11)[:, :3]
A_pb3 = alias_matrix_scratch(np.column_stack([np.ones(12), P3]), (P3[:, 0] * P3[:, 1])[:, None])
D3 = paley_dsd_scratch(3)
A_dsd3 = alias_matrix_scratch(np.column_stack([np.ones(9), D3]), (D3[:, 0] * D3[:, 1])[:, None])

assert np.isclose(A_231[3, 0] * 3.0, 3.0, atol=1e-14)
assert np.isclose(abs(A_pb3[3, 0]) * 3.0, 1.0, atol=1e-14)
assert np.isclose(A_dsd3[3, 0] * 3.0, 0.0, atol=1e-14)

table(
    [
        ("Regular 2^(3-1)_III", len(d_231), float(A_231[3, 0]), float(A_231[3, 0] * 3.0)),
        ("Plackett-Burman (12-run, k=3)", len(P3), float(A_pb3[3, 0]), float(A_pb3[3, 0] * 3.0)),
        ("Definitive Screening (k=3, c=4)", len(D3), float(A_dsd3[3, 0]), float(A_dsd3[3, 0] * 3.0)),
    ],
    ["Screening architecture", "Runs N", "Alias entry A_(3,12)", "Bias on inert beta_3 [N/cm]"],
    fmt="%.4f",
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > 1. **Odd-k conference promotion:** Any two columns of a conference matrix of order $c$ share $c - 2$ nonzero $\pm 1$ rows, so orthogonality requires $c$ to be even. Odd $k$ promotes to even $c \ge k + 1$ ( at least $2k + 3$ runs ). Moreover, $c = 16$ ( where $q = 15$ is composite ) is not a prime power, so `sc.definitive_screening` jumps to $c = 18$ for $k \in \{15, 16\}$.
# > 2. **Intercept vs. main-effect rows in the alias matrix:** In a DSD, `A_dsd[1:, :]` vanishes, whereas `A_dsd[0, :]` equals $2(c - 1)/(2c + 1)$ on pure-quadratic columns because $\mathbf{d} _m^2 \ge 0$. Always include the intercept in $\mathbf{X} _1$ when computing $\mathbf{A}$, or mean-center $\mathbf{d} _m^2$ before checking correlations.
# > 3. **Zero-level variance factor:** Three zeros per DSD column give $\operatorname{Var}(\hat{\beta} _j) = \sigma^2 / (N - 3)$ instead of $\sigma^2 / N$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Complete vs. Partial Aliasing Across Seven Candidate Factors
#
# We compare the 8-run regular $2^{7-4} _{\mathrm{III}}$ fraction (`D=AB`, `E=AC`, `F=BC`, `G=ABC`) against the 7-column subarray of the 12-run Plackett-Burman design. Both fit $\mathbf{X}_1 \in \mathbb{R}^{N \times 8}$ while omitting all $\binom{7}{2} = 21$ two-factor interactions.

# %%
d7_reg = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
X_reg = d7_reg["X"].astype(float)
I2_reg, names_2fi = sc.two_factor_interaction_columns(X_reg)
A_reg = np.abs(sc.alias_matrix(np.column_stack([np.ones(len(X_reg)), X_reg]), I2_reg)[1:, :])

X_pb7 = sc.plackett_burman(11)[:, :7].astype(float)
I2_pb7, _ = sc.two_factor_interaction_columns(X_pb7)
A_pb7 = np.abs(sc.alias_matrix(np.column_stack([np.ones(len(X_pb7)), X_pb7]), I2_pb7)[1:, :])

assert set(np.round(np.unique(A_reg), 6)) == {0.0, 1.0}
assert set(np.round(np.unique(A_pb7), 6)) == {0.0, round(1.0 / 3.0, 6)}

fig, axes = figure(1, 2, width=7.6, height=3.4)
factors_7 = list("ABCDEFG")

for ax, mat, lbl, hdr in (
    (axes[0], A_reg, "(a)", "Regular 2^(7-4)_III (N = 8)"),
    (axes[1], A_pb7, "(b)", "Plackett-Burman screen (N = 12, k = 7)"),
):
    im = ax.imshow(mat, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    panel_label(ax, lbl, hdr)
    ax.set_yticks(np.arange(7))
    ax.set_yticklabels(factors_7)
    ax.set_xticks(np.arange(0, 21, 3))
    ax.set_xticklabels([names_2fi[idx] for idx in range(0, 21, 3)], rotation=45, ha="right")
    ax.minorticks_off()
    ax.set_xlabel("Omitted two-factor interaction [-]")

axes[0].set_ylabel("Main-effect estimator [-]")
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.025)
cbar.set_label("Alias magnitude |A_ij| [-]")
show_figure(fig, "ch05_alias_structures")

# %% [markdown]
# ### Coating-Line Screen (`screening_2k7_3.csv`) and Morris Sensitivity Screening
#
# Next we analyze the 19-run coating dataset (`screening_2k7_3.csv`), whose first 16 coils form a Resolution IV $2^{7-3} _{\mathrm{IV}}$ fraction ( $E = ABC$, $F = BCD$, $G = ACD$ ) and whose final 3 coils replicate $\mathbf{x} = \mathbf{0}$. We also run `sc.morris` ( $R = 24$ trajectories, $p = 6$ levels ) on `models.simulator_5d`, and simulate 12-run Plackett-Burman false-positive and false-negative rates across 400 trials as active interactions accumulate.

# %%
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr[scr.run <= 16]
ctr3 = scr[scr.run > 16]

d_coat = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
Xs = fr16[list("ABCDEFG")].to_numpy(dtype=float)
ys = fr16["adhesion"].to_numpy(dtype=float)
yc = ctr3["adhesion"].to_numpy(dtype=float)

eb = fa.effects(Xs[:, :4], ys)


def shortest_alias_chain(word: str) -> str:
    chain = {word} | {"".join(sorted(set(word) ^ set(w))) for w in d_coat["relation"]}
    ordered = sorted(chain, key=lambda t: (len(t), t))
    short = [w for w in ordered if len(w) <= 2]
    return " + ".join(short) if short else ordered[0]


contrast_labels = [shortest_alias_chain(nm) for nm in eb["names"][1:]]
contrast_vals = eb["effects"][1:]
L_coat = fa.lenth(contrast_vals, contrast_labels)
curv_coat = fa.curvature_test(Xs, ys, yc)

assert d_coat["resolution"] == 4
assert curv_coat["p"] > 0.20

top_rows = sorted(zip(contrast_labels, contrast_vals, L_coat["t"]), key=lambda r: -abs(r[1]))
table(
    [(nm, val, t_val, abs(val) > L_coat["me"], abs(val) > L_coat["sme"]) for nm, val, t_val in top_rows[:7]],
    ["Contrast / alias chain", "Effect [N/cm]", "Lenth t [-]", "|Effect| > ME", "|Effect| > SME"],
    fmt="%.3f",
)
print(
    f"Lenth PSE = {L_coat['pse']:.3f} N/cm, ME = {L_coat['me']:.3f} N/cm, SME = {L_coat['sme']:.3f} N/cm; "
    f"center curvature F = {curv_coat['F']:.3f} (p = {curv_coat['p']:.3f})"
)

mor = sc.morris(models.simulator_5d, k=5, r=24, levels=6, rng=R(42))
assert np.isclose(mor["mu_star"][3], 5.0, atol=1e-12) and np.isclose(mor["sigma"][3], 0.0, atol=1e-12)
assert np.isclose(mor["mu_star"][4], 0.0, atol=1e-15) and np.isclose(mor["sigma"][4], 0.0, atol=1e-15)
assert abs(mor["mu"][2]) < 2.5 and mor["mu_star"][2] > 4.5 and mor["sigma"][2] > 3.5

risk_rows = []
Xp11 = sc.plackett_burman(11).astype(float)
M2_11, _ = sc.two_factor_interaction_columns(Xp11)
X1_11 = np.column_stack([np.ones(12), Xp11])
for n_int in (0, 1, 2):
    miss_rates, false_pos = [], []
    for trial in range(400):
        gt = R(1000 + trial)
        beta_main = np.zeros(11)
        beta_main[:3] = 2.0
        beta_int = np.zeros(M2_11.shape[1])
        if n_int > 0:
            beta_int[gt.choice(M2_11.shape[1], n_int, replace=False)] = 2.0
        y_sim = Xp11 @ beta_main + M2_11 @ beta_int + gt.normal(0.0, 1.0, 12)
        eff_hat = 2.0 * np.linalg.lstsq(X1_11, y_sim, rcond=None)[0][1:]
        lt = fa.lenth(eff_hat)
        miss_rates.append(np.mean(~lt["active"][:3]))
        false_pos.append(np.sum(lt["active"][3:]))
    risk_rows.append((n_int, float(np.mean(miss_rates)), float(np.mean(false_pos))))

table(
    risk_rows,
    ["Active 2FIs (effect = 4.0 N/cm)", "P(miss active main effect)", "Mean false positives (of 8 inert)"],
    fmt="%.3f",
)

hn = fa.half_normal(contrast_vals, contrast_labels)
fig, axes = figure(1, 2, width=7.6, height=3.4)

ax = axes[0]
q_hn, eff_hn, nm_hn = hn["quantiles"], hn["abs_effects"], hn["names"]
is_big = eff_hn > L_coat["sme"]
ax.scatter(q_hn[~is_big], eff_hn[~is_big], color=COLORS["cerulean"], s=28, zorder=3, label="Noise / minor contrasts")
ax.scatter(q_hn[is_big], eff_hn[is_big], color=COLORS["crimson"], marker="s", s=40, zorder=4, label="Beyond SME")
q_line = np.linspace(0.0, float(q_hn.max()) * 1.04, 50)
ax.plot(q_line, L_coat["pse"] * q_line, "--", color=COLORS["muted"], lw=1.2, label="Slope = PSE")
ax.axhline(L_coat["me"], color=COLORS["cobalt"], ls=":", lw=1.2, label=f"ME = {L_coat['me']:.2f} N/cm")
ax.axhline(L_coat["sme"], color=COLORS["carmine"], ls="-.", lw=1.2, label=f"SME = {L_coat['sme']:.2f} N/cm")
offsets_a = {
    "F": ((-6, 4), "right"),
    "D": ((6, -8), "left"),
    "A": ((6, -8), "left"),
    "AD + CG + EF": ((-5, 6), "right"),
}
for qv, ev, label_txt in zip(q_hn[is_big], eff_hn[is_big], [nm_hn[i] for i in np.flatnonzero(is_big)]):
    (dx, dy), ha_a = offsets_a.get(label_txt, ((-6, 4), "right"))
    ax.annotate(
        label_txt,
        xy=(qv, ev),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha_a,
        fontsize=8.0,
        color=COLORS["ink"],
    )
panel_label(ax, "(a)", "Coating-line 2^(7-3)_IV half-normal")
ax.set_xlabel("Half-normal quantile [-]")
ax.set_ylabel("Absolute contrast |effect| [N/cm]")
ax.set_ylim(-0.3, float(eff_hn.max()) * 1.15)
ax.legend(loc="upper left", fontsize=7.6)

ax2 = axes[1]
mu_s, sig_s = mor["mu_star"], mor["sigma"]
cols_m = [COLORS["crimson"], COLORS["crimson"], COLORS["plum"], COLORS["cobalt"], COLORS["muted"]]
for idx in range(5):
    ax2.scatter(mu_s[idx], sig_s[idx], color=cols_m[idx], s=46, zorder=4)
m_max = max(float(mu_s.max()), float(sig_s.max())) * 1.15
ax2.plot([0, m_max], [0, m_max], "--", color=COLORS["muted"], lw=1.1, label="sigma = mu_star")
label_specs = [
    (0, "x1 (sinusoidal 2FI)", (-7, -11), "right"),
    (1, "x2 (sinusoidal 2FI)", (-7, 6), "right"),
    (2, "x3 (quadratic)", (-7, -11), "right"),
    (3, "x4 (pure linear)", (0, 7), "center"),
    (4, "x5 (inert)", (6, 4), "left"),
]
for idx, txt, (dx, dy), ha_val in label_specs:
    ax2.annotate(
        txt,
        xy=(mu_s[idx], sig_s[idx]),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha_val,
        fontsize=8.0,
        color=COLORS["ink"],
    )
panel_label(ax2, "(b)", "Morris elementary effects (k = 5)")
ax2.set_xlabel("Mean absolute effect mu_star [response units]")
ax2.set_ylabel("Effect dispersion sigma [response units]")
ax2.set_xlim(-0.6, float(mu_s.max()) * 1.24)
ax2.set_ylim(-0.7, float(sig_s.max()) * 1.20)
ax2.legend(loc="upper left", fontsize=7.8)

show_figure(fig, "ch05_coating_and_morris")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch05_alias_structures`, algebraic design diagnostic):**
#   Cell $(i, j)$ plots $\lvert A_{ij} \rvert$ from Equation (5.3) for main effect $i \in \{A, \dots, G\}$ and omitted interaction $j \in \{AB, \dots, FG\}$. In *Panel (a)*, the 8-run regular $2^{7-4} _{\mathrm{III}}$ fraction concentrates unit weights ( $\lvert A_{ij} \rvert = 1.0$, deep carmine ) onto three interactions per row. In *Panel (b)*, the 12-run Plackett-Burman subarray replaces unit aliasing with uniform $\lvert A_{ij} \rvert = 1/3$ weights across the 15 interactions not involving factor $i$.
# - **Figure 2a (`ch05_coating_and_morris`, left, Tier 2 synthetic recovery on `screening_2k7_3.csv`):**
#   Sorted contrast magnitudes in $\mathrm{N/cm}$ are plotted against half-normal quantiles. Eleven background contrasts track the dashed noise line of slope $\mathrm{PSE} = 0.218\ \mathrm{N/cm}$, whereas four crimson squares exceed $\mathrm{SME} = 1.15\ \mathrm{N/cm}$: main effects $A$ ( $+7.12\ \mathrm{N/cm}$ ), $D$ ( $-5.99\ \mathrm{N/cm}$ ), and $F$ ( $+5.86\ \mathrm{N/cm}$ ), plus the aliased chain $AD + CG + EF$ ( $+7.65\ \mathrm{N/cm}$ ). Strong heredity nominates $AD$ because $A$ and $D$ are the largest main effects, while the center-point test ( $F = 0.258$, $p = 0.658$ ) confirms local planarity.
# - **Figure 2b (`ch05_coating_and_morris`, right, Tier 1 deterministic sensitivity check on `models.simulator_5d`):**
#   Across $R = 24$ trajectories, inert factor $x_5$ sits at $(0, 0)$, additive linear factor $x_4$ sits on the horizontal axis at $(5.0, 0.0)$, symmetric quadratic factor $x_3$ displays large $\mu_3^{\ast}$ and $\sigma_3$ despite near-zero signed mean $\mu_3$, and coupled inputs $x_1, x_2$ sit near $\sigma = \mu^{\ast}$.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Ghost main effects in Resolution III or PB** | Active two-factor interactions leak $\pm \beta_{lm}$ or $\pm \beta_{lm}/3$ into inert main effects | Correlate main-effect residuals against 2FI columns; check effect heredity | Use a DSD or Resolution IV screen, or add fold-over / D-optimal de-aliasing runs |
# | **Symmetric peak missed by 2-level screen** | Quadratic response $y \approx y_0 - c x_j^2$ gives equal values at $x_j = \pm 1$ | Center-point curvature test (Chapter 06) or DSD quadratic terms | Always add $3$ to $5$ center points to two-level screens, or use a three-level DSD |
# | **Lenth PSE inflation** | Over one-third of candidate contrasts are active, biasing median contrast $s_0$ upward | Half-normal plot lacks a linear floor near zero; PSE exceeds historical repeatability | Estimate pure error independently from replicated center runs |
# | **Signed Morris cancellation** | Non-monotonic slope reverses sign across $[0, 1]$, driving $\mu_j \to 0$ | Compare $\mu_j^{\ast}$ against $\lvert \mu_j \rvert$ | Rank inputs strictly by $(\mu_j^{\ast}, \sigma_j)$ rather than signed $\mu_j$ |
#
# ### Key Takeaways
#
# - Compute $\mathbf{A} = (\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{X} _2$ before running any screen to audit exact interaction and quadratic bias weights.
# - Regular Resolution III fractions concentrate aliases cleanly for fold-over follow-up; Plackett-Burman arrays offer multiples-of-four run counts ( $12, 20, 24$ ) with $\pm 1/3$ partial aliasing.
# - Definitive Screening Designs fold even-order conference matrices in $2k + 1$ runs ( for even $k$ ), guaranteeing main effects orthogonal to every quadratic and two-factor interaction term.
# - Morris trajectories screen high-dimensional nonlinear simulators in $R(k + 1)$ evaluations via $(\mu_j^{\ast}, \sigma_j)$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does a Definitive Screening Design for k = 7 require 17 runs rather than 15 runs?</strong></summary>
#
# Two distinct columns of a conference matrix of order $c$ overlap in $c - 2$ nonzero $\pm 1$ positions. For those $c - 2$ unit products to sum to zero, $c$ must be even. Thus $k = 7$ promotes to even order $c = 8$ ( $q = 7$, prime ), yielding $2c + 1 = 17$ runs after dropping the eighth column.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Why cannot a 13-run k = 6 DSD fit the complete second-order polynomial simultaneously?</strong></summary>
#
# A full second-order model in $k = 6$ factors has $p = (6 + 1)(6 + 2) / 2 = 28$ parameters, exceeding $N = 13$ runs. The DSD keeps the 6 main effects orthogonal to all 21 second-order columns, and once screening narrows the active subspace to 3 factors ( $p = 10 \le 13$ ), the projected DSD can estimate that reduced quadratic surface without additional runs.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: What physical model behavior produces mu_star = 5.0 and sigma = 0.0 in a Morris screen?</strong></summary>
#
# Zero dispersion $\sigma_j = 0$ across random base locations proves that the finite difference $\Delta f / \Delta x_j$ is identical everywhere on the grid: the factor enters purely linearly and additively with no curvature and no interaction with other inputs.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Construct the 12-run Plackett-Burman matrix ( $k = 11$ ) from 11 cyclic right-shifts of `++-+++---+-` stacked above eleven $-1$ entries, and assert exact agreement with `sc.plackett_burman(11)` and $\mathbf{P}^\top \mathbf{P} = 12\mathbf{I}_{11}$. Then build `sc.definitive_screening(8)` ( $N = 17$ ) and assert within $10^{-12}$ that $\mathbf{D}^\top \mathbf{D} = 14\mathbf{I}_8$, $\max \lvert \mathbf{D}^\top \mathbf{X} _{\mathrm{2FI}} \rvert = 0$, and centered pure-quadratic columns have zero inner product with every main effect.
# 2. **[Diagnose]** Fit a main-effects-only OLS model to the 16 factorial coils of `screening_2k7_3.csv` (`adhesion` in $\mathrm{N/cm}$ ) and correlate its residuals against all 21 two-factor interaction columns. Assert that three columns (`AD`, `CG`, `EF`) tie at $\lvert r_j \rvert > 0.90$, prove why from the defining relation, and assert that adding `AD` raises $R^2$ above $0.96$.
# 3. **[Extend]** Run a 300-trial Monte Carlo study comparing the 6-factor 12-run Plackett-Burman subarray (`sc.plackett_burman(11)[:, :6]`) against the 13-run DSD (`sc.definitive_screening(6)`) with $\boldsymbol{\beta} _{\mathrm{main}} = (2, 2, 2, 0, 0, 0)^\top\ \mathrm{N/cm}$, $\sigma = 0.8\ \mathrm{N/cm}$, and $m_{\mathrm{int}} \in \{0, 1, 2, 3\}$ active two-factor interactions of slope $2.0\ \mathrm{N/cm}$. Assert that at $m_{\mathrm{int}} = 3$, DSD main-effect slope RMSE stays below $0.35\ \mathrm{N/cm}$ while PB-12 slope RMSE exceeds $0.65\ \mathrm{N/cm}$.
#
# Complete derivations and verification code appear in the [Worked Solutions](../solutions/05_solutions.ipynb).
#
# ### References
#
# - Campolongo, F., Cariboni, J., & Saltelli, A. (2007). An effective screening design for sensitivity analysis of large models. *Environmental Modelling & Software*, 22(10), 1509–1518.
# - Friedman, J. H. (1991). Multivariate adaptive regression splines. *The Annals of Statistics*, 19(1), 1–67.
# - Jones, B., & Nachtsheim, C. J. (2011). A class of three-level designs for definitive screening in the presence of second-order effects. *Journal of Quality Technology*, 43(1), 1–15.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chapters 8–9). Wiley.
# - Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. *Technometrics*, 33(2), 161–174.
# - Plackett, R. L., & Burman, J. P. (1946). The design of optimum multifactorial experiments. *Biometrika*, 33(4), 305–325.
# - Wu, C. F. J., & Hamada, M. S. (2021). *Experiments: Planning, Analysis, and Optimization* (3rd ed., Chapters 5 & 8). Wiley.
# - Xiao, L., Lin, D. K. J., & Bai, F. (2012). Constructing definitive screening designs using conference matrices. *Journal of Quality Technology*, 44(1), 2–8.
