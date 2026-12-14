# %% [markdown]
# # 10 · Worked Solutions — Optimal Designs by Coordinate Exchange
#
# Companion self-study worked solutions for [Chapter 10](../notebooks/10_optimal_designs_by_exchange.ipynb). Each exercise walks step by step from the engineering motivation and information-matrix derivation through annotated NumPy verification, printed-output interpretation, and visual validation.

# %% [markdown]
# ## Exercise 1 — [Verify] Direct 7-Run D-Optimal Exchange versus Saturated Plus Center
#
# ### Problem Goal and Engineering Strategy
#
# When a batch polymerization campaign is restricted to $N = 7$ reactor charges for a two-factor second-order response surface ( $p = 6$ parameters: $1, x_1, x_2, x_1 x_2, x_1^2, x_2^2$ on $\mathcal{X} = [-1, 1]^2$ ), engineers often construct a 6-run saturated D-optimal design first and then append a single safety check run at the center $(0, 0)$. Our goal is to test whether optimizing all $7$ runs simultaneously via coordinate exchange outperforms this greedy "6-run saturated + center" heuristic, and to diagnose why both $N = 7$ layouts remain statistically fragile for estimating experimental noise $\sigma^2$.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathbf{Z}_6 \in [-1, 1]^{6 \times 2}$ be a saturated 6-run D-optimal design with nonsingular expanded model matrix $\mathbf{X}_6 \in \mathbb{R}^{6 \times 6}$, leaving $N - p = 6 - 6 = 0$ residual degrees of freedom.
#
# 1. **Rank-1 determinant gain from appending a center point:** At the coded origin $\mathbf{z}_7 = (0, 0)$, all linear, interaction, and quadratic monomials vanish except the intercept, producing basis vector $\mathbf{v} = \mathbf{f}(0, 0) = [1, 0, 0, 0, 0, 0]^{\top}$. Appending $\mathbf{v}^{\top}$ to $\mathbf{X}_6$ updates the information matrix by rank 1:
#
#    $$
#    \mathbf{X}_{6+c}^{\top}\mathbf{X}_{6+c} = \mathbf{X}_6^{\top}\mathbf{X}_6 + \mathbf{v}\mathbf{v}^{\top}, \qquad \det\left(\mathbf{X}_{6+c}^{\top}\mathbf{X}_{6+c}\right) = \det\left(\mathbf{X}_6^{\top}\mathbf{X}_6\right)\left(1 + \mathbf{v}^{\top}(\mathbf{X}_6^{\top}\mathbf{X}_6)^{-1}\mathbf{v}\right).
#    $$
#
#    Notice that the existing $6$ points remain frozen at positions chosen when no center support existed—so one of those $6$ runs was already pulled inward near the origin to prevent quadratic singularity.
#
# 2. **Joint 7-run coordinate exchange:** Unrestricted 7-run D-optimal optimization searches over the entire $14$ dimensional domain $[-1, 1]^{7 \times 2}$, containing $\{\mathbf{Z}_{6+c}\}$ as a feasible point. Once a dedicated seventh run occupies the interior or an unvisited edge, the other six points are free to migrate outward toward the boundary corners and midpoints to maximize lever arm, guaranteeing $\Phi_D(\mathbf{Z} _7^{\ast}) \ge \Phi_D(\mathbf{Z} _{6+c})$ and relative D-efficiency $D_{\text{eff}}(\mathbf{Z} _7^{\ast}, \mathbf{Z} _{6+c}) = \exp[(\Phi_D(\mathbf{Z} _7^{\ast}) - \Phi_D(\mathbf{Z} _{6+c}))/6] \ge 1$.
#
# 3. **Residual and pure-error degrees of freedom:** Regardless of geometric placement, any full-rank 7-run quadratic design leaves only $df_{\text{resid}} = N - p = 7 - 6 = 1$ residual degree of freedom, and zero pure-error degrees of freedom unless two runs are exact replicates (which would collapse $\operatorname{rank}(\mathbf{X})$ to $6$, returning $df_{\text{lack-of-fit}} = 0$ ).

# %%
from engdoe import factorial as fa, linmod, optimal, rsm

t2 = linmod.polynomial_terms(2, 2)
bounds = [(-1.0, 1.0), (-1.0, 1.0)]

# Direct 7-run D-optimal search vs 6-run saturated D-optimal design augmented with one fixed center run (0, 0)
d7 = optimal.coordinate_exchange(t2, n_runs=7, bounds=bounds, criterion="D", levels=21, n_starts=14, rng=R(0))
d6 = optimal.coordinate_exchange(t2, n_runs=6, bounds=bounds, criterion="D", levels=21, n_starts=14, rng=R(1))
Z_6c = np.vstack([d6["X"], [[0.0, 0.0]]])

ld_7 = optimal.d_criterion(d7["X"], t2)
ld_6c = optimal.d_criterion(Z_6c, t2)
deff_ratio = optimal.d_efficiency(d7["X"], t2, Z_6c)
df_resid = len(d7["X"]) - len(t2)

assert ld_7 >= ld_6c - 1e-12
assert deff_ratio >= 1.0 - 1e-12
assert df_resid == 1

# Sort both 7-run coordinate tables lexicographically so readers can compare point geometry directly
Z7_sorted = np.round(d7["X"][np.lexsort((d7["X"][:, 1], d7["X"][:, 0]))], 3)
Z6c_sorted = np.round(Z_6c[np.lexsort((Z_6c[:, 1], Z_6c[:, 0]))], 3)
coord_rows = [(idx + 1, f"({r7[0]:+.2f}, {r7[1]:+.2f})", f"({r6[0]:+.2f}, {r6[1]:+.2f})") for idx, (r7, r6) in enumerate(zip(Z7_sorted, Z6c_sorted))]
table(coord_rows, ["Sorted run", "Direct 7-run D-exchange (x1, x2)", "6-run saturated + (0,0) (x1, x2)"])

table(
    [
        ("Direct 7-run D-exchange", ld_7, deff_ratio, -optimal.i_criterion(d7["X"], t2, bounds), optimal.g_efficiency(d7["X"], t2, bounds), df_resid),
        ("6-run saturated + (0,0)", ld_6c, 1.0, -optimal.i_criterion(Z_6c, t2, bounds), optimal.g_efficiency(Z_6c, t2, bounds), len(Z_6c) - len(t2)),
    ],
    ["Design", "log det(X'X)", "Relative D-eff", "Mean SPV", "G-efficiency", "df_resid"],
    fmt="%.4f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Compare the two printed coordinate tables row by row. In the **6-run saturated + (0,0)** layout, the underlying 6-run saturated optimizer had already placed an interior support point near the center to estimate curvature; tacking on an extra $(0, 0)$ run crowds two points into the interior while leaving one corner or edge under-supported. By contrast, *direct 7-run D-exchange* places points cleanly on corners and boundary midpoints alongside balanced interior support, lifting $\log\det(\mathbf{X}^{\top}\mathbf{X})$, raising per-run relative D-efficiency above $1.00$, and improving worst-case G-efficiency. Even so, both designs leave $df_{\text{resid}} = 1$, where the two-sided $95\%$ Student quantile is $t_{0.975, 1} = 12.706$ —more than five times wider than $t_{0.975, 5} = 2.571$ at $N = 11$. In practice, budget at least $N = 9$ to $11$ runs so error estimation does not bottleneck parameter inference.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Mixed Continuous-Categorical 12-Run Reactor Design
#
# ### Problem Goal and Engineering Strategy
#
# A pilot reactor screen evaluates $k_c = 3$ continuous process settings ( $x_1, x_2, x_3 \in [-1, 1]$: temperature, pressure, and feed rate) together with a 3-level categorical catalyst vendor $z \in \{0, 1, 2\}$ across $N = 12$ runs. A frequent beginner mistake is encoding the three vendors as a single numeric column $\{-1, 0, +1\}$. Our goal is to prove why single-column vendor coding misspecifies categorical shifts, build the proper $p = 6$ indicator model matrix, derive the exact Hadamard determinant upper bound $\det(\mathbf{X}^{\top}\mathbf{X}) \le 110592$ via a unimodular basis transformation, and verify that coordinate exchange attains that theoretical ceiling automatically.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Why single-column numeric coding fails:** Coding vendors via $z_{\text{num}} \in \{-1, 0, +1\}$ and fitting $\beta_0 + \beta_z z_{\text{num}}$ forces Vendor 1 ( $z_{\text{num}} = 0$ ) to sit midway between Vendor 0 ( $-1$ ) and Vendor 2 ( $+1$ ), consuming only $1$ degree of freedom instead of $2$. If Vendor 1 has the highest catalyst activity while Vendors 0 and 2 are equal, the true vendor shift is V-shaped; a single linear slope estimates $\hat{\beta}_z \approx 0$ and dumps the unmodeled vendor shift into the residual error (or biases continuous slopes if unbalanced).
#
# 2. **Unimodular transformation to orthogonal vendor indicators:** Using Vendor 0 as the reference baseline gives the $p = 6$ basis $\mathbf{f}(x_1, x_2, x_3, z) = [1, x_1, x_2, x_3, \mathbb{I}(z=1), \mathbb{I}(z=2)]^{\top}$. Notice that the three categorical columns $[1, \mathbb{I}(z=1), \mathbb{I}(z=2)]$ map into the three mutually orthogonal group-membership indicators $[\mathbb{I}(z=0), \mathbb{I}(z=1), \mathbb{I}(z=2)]$ via a $3 \times 3$ lower-triangular transformation matrix $\mathbf{T}_{\text{cat}}$ of determinant $+1$:
#
#    $$
#    \begin{bmatrix} \mathbb{I}(z=0) & \mathbb{I}(z=1) & \mathbb{I}(z=2) \end{bmatrix} = \begin{bmatrix} 1 & \mathbb{I}(z=1) & \mathbb{I}(z=2) \end{bmatrix} \mathbf{T}_{\text{cat}}, \qquad \mathbf{T}_{\text{cat}} = \begin{bmatrix} 1 & 0 & 0 \\ -1 & 1 & 0 \\ -1 & 0 & 1 \end{bmatrix}, \qquad \det(\mathbf{T}_{\text{cat}}) = 1.
#    $$
#
#    Extending $\mathbf{T}_{\text{cat}}$ with $\mathbf{I}_3$ on the three continuous columns forms a $6 \times 6$ unimodular matrix $\mathbf{T}$ with $\det(\mathbf{T}) = 1$. Writing $\tilde{\mathbf{X}} = \mathbf{X}\mathbf{T} = [x_1, x_2, x_3, \mathbb{I}(z=0), \mathbb{I}(z=1), \mathbb{I}(z=2)]$ preserves the determinant identically: $\det(\mathbf{X}^{\top}\mathbf{X}) = (\det\mathbf{T})^2 \det(\mathbf{X}^{\top}\mathbf{X}) = \det(\tilde{\mathbf{X}}^{\top}\tilde{\mathbf{X}})$.
#
# 3. **Hadamard upper bound:** Let $n_0 + n_1 + n_2 = 12$ denote the run counts assigned to Vendors $0, 1, 2$. Because distinct vendor indicators never overlap, their three columns in $\tilde{\mathbf{X}}$ are already orthogonal with squared norms $n_0, n_1, n_2$. By Hadamard's determinant inequality (the determinant of a positive-semidefinite Gram matrix cannot exceed the product of its diagonal entries),
#
#    $$
#    \det(\mathbf{X}^{\top}\mathbf{X}) = \det(\tilde{\mathbf{X}}^{\top}\tilde{\mathbf{X}}) \le \left(\prod_{l=1}^{3} \sum_{i=1}^{12} x_{il}^2\right) (n_0 n_1 n_2) \le 12^3 \times 4^3 = 1728 \times 64 = 110592,
#    $$
#
#    where $\sum_{i=1}^{12} x_{il}^2 \le 12$ requires $x_{il} \in \{-1, +1\}$ and $n_0 n_1 n_2 \le (12/3)^3 = 64$ by the AM-GM inequality requires balanced vendor allocation $n_0 = n_1 = n_2 = 4$. Equality holds when all six columns of $\tilde{\mathbf{X}}$ are mutually orthogonal: each continuous column must sum to zero *within every 4-run vendor block* and be orthogonal to the other two continuous columns (achieved by placing a regular 4-run $2^{3-1}$ half-fraction inside each vendor block).

# %%
grid_c = np.linspace(-1.0, 1.0, 5)
levels_z = np.array([0.0, 1.0, 2.0])


def mixed_model_matrix(Z_mix: np.ndarray) -> np.ndarray:
    """Assemble [1, x1, x2, x3, I(z=1), I(z=2)] for continuous x1..x3 and 3-level vendor z."""
    return np.column_stack(
        [
            np.ones(len(Z_mix)),
            Z_mix[:, 0],
            Z_mix[:, 1],
            Z_mix[:, 2],
            (Z_mix[:, 3] == 1.0).astype(float),
            (Z_mix[:, 3] == 2.0).astype(float),
        ]
    )


def mixed_logdet(Z_mix: np.ndarray) -> float:
    M = mixed_model_matrix(Z_mix)
    s, ld = np.linalg.slogdet(M.T @ M)
    return float(ld) if s > 0 else -np.inf


best_mix, best_ld_mix = None, -np.inf
for start in range(16):
    gs = R(100 + start)
    Zm = np.column_stack([gs.choice(grid_c, (12, 3)), gs.choice(levels_z, 12)])
    # Ridge warm-up + exact discrete/continuous coordinate exchange
    for _ in range(15):
        val = mixed_logdet(Zm)
        improved = False
        for i in range(12):
            for j in range(4):
                cur = Zm[i, j]
                cands = grid_c if j < 3 else levels_z
                for v in cands:
                    if v == cur:
                        continue
                    Zm[i, j] = v
                    M_try = mixed_model_matrix(Zm)
                    _, nv = np.linalg.slogdet(M_try.T @ M_try + (0.0 if np.isfinite(val) else 1e-6) * np.eye(6))
                    if nv > (val if np.isfinite(val) else -1e9) + 1e-12:
                        val, cur, improved = nv, v, True
                    else:
                        Zm[i, j] = cur
        if not improved and np.isfinite(val):
            break
    final_ld = mixed_logdet(Zm)
    if final_ld > best_ld_mix:
        best_mix, best_ld_mix = Zm.copy(), final_ld

# Verify unimodular T_cat identity and Hadamard bound attainment
T_cat = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
assert np.isclose(np.linalg.det(T_cat), 1.0, atol=1e-14)

vendor_counts = np.bincount(best_mix[:, 3].astype(int))
assert np.array_equal(vendor_counts, np.array([4, 4, 4]))
assert np.all(np.isclose(np.abs(best_mix[:, :3]), 1.0))
assert np.isclose(np.exp(best_ld_mix), 110592.0, rtol=1e-9)

# Verify within-vendor mean zeroing of x1, x2, x3
within_vendor_sums = [np.sum(best_mix[best_mix[:, 3] == v_id, :3], axis=0).tolist() for v_id in (0.0, 1.0, 2.0)]
assert np.allclose(within_vendor_sums, 0.0, atol=1e-12)

print(f"Vendor allocation counts [n0, n1, n2]: {vendor_counts.tolist()}")
print(f"All continuous entries at +-1 corners: {bool(np.all(np.abs(best_mix[:, :3]) == 1.0))}")
print(f"Within-vendor column sums (x1,x2,x3) : {within_vendor_sums}")
print(f"Achieved det(X'X): {np.exp(best_ld_mix):.1f} (Hadamard upper bound 12^3 * 4^3 = 110592.0, log det = {best_ld_mix:.4f})")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Without any combinatorial rules hard-coded into the search, mixed coordinate exchange discovers an exact orthogonal mixed-level array:
# - `[n0, n1, n2] = [4, 4, 4]` confirms equal 4-run replication per catalyst vendor.
# - Every interior grid candidate ( $-0.5, 0.0, +0.5$ ) was rejected in favor of extreme $\pm 1$ reactor corners, maximizing continuous lever arm.
# - `Within-vendor column sums = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]` confirms that each vendor receives a balanced 4-run $2^{3-1}$ fractional factorial, decoupling vendor-to-vendor catalyst baseline shifts completely from temperature, pressure, and feed-rate slope estimates and hitting the exact Hadamard ceiling $\det(\mathbf{X}^{\top}\mathbf{X}) = 110592.0$.

# %% [markdown]
# ## Exercise 3 — [Extend] Kiefer-Wolfowitz Equivalence Theorem for Continuous versus Exact Designs
#
# ### Problem Goal and Engineering Strategy
#
# In Chapter 10 we observed that the exact 9-run $3^2$ factorial achieves G-efficiency $24/29 \approx 0.8276$ rather than $1.000$. To understand why, we distinguish between a *continuous design measure* $\xi$ (which assigns arbitrary non-negative probability weights $w_i$ summing to $1$ ) and an *exact $N$ run design* (which restricts weights to integer multiples $n_i / N$ ). Here we implement `weighted_spv_grid` for arbitrary probability weights, verify the Kiefer-Wolfowitz Equivalence Theorem on the continuous D-optimal quadratic measure $\xi^{\ast}$ on $[-1, 1]^2$, and track how exact $N$ run D-optimal designs converge toward $G_{\text{eff}} = 1$ as $N$ grows from $6$ to $14$.
#
# ### Step-by-Step Mathematical Derivation
#
# For any probability measure $\xi = \{(\mathbf{z} _i, w_i)\} _{i=1}^m$ with $w_i \ge 0$ and $\sum_{i=1}^m w_i = 1$, the normalized information matrix and generalized scaled prediction variance are
#
# $$
# \mathbf{M}(\xi) = \sum_{i=1}^{m} w_i \mathbf{f}(\mathbf{z}_i)\mathbf{f}(\mathbf{z}_i)^{\top}, \qquad d(\mathbf{z}, \xi) = \mathbf{f}(\mathbf{z})^{\top}\mathbf{M}(\xi)^{-1}\mathbf{f}(\mathbf{z}).
# $$
#
# By the Kiefer-Wolfowitz (1960) General Equivalence Theorem, $\xi^{\ast}$ maximizes $\log\det\mathbf{M}(\xi)$ over $[-1, 1]^2$ if and only if $\max_{\mathbf{z}\in [-1,1]^2} d(\mathbf{z}, \xi^{\ast}) = p = 6$, with $d(\mathbf{z}_i, \xi^{\ast}) = 6$ at every support point carrying positive weight $w_i^{\ast} > 0$.
#
# By symmetry of the square and convexity of $-\log\det\mathbf{M}(\xi)$ (Farrell, Kiefer, & Walbran 1967), $\xi^{\ast}$ for the $k = 2$ quadratic model is supported on the nine points of the $3^2$ lattice with three distinct weight classes:
# - Four corners $(\pm 1, \pm 1)$ (`r^2 = 2`), each receiving $w_c \approx 0.145784$ (total corner mass $4 w_c \approx 0.5831$ ).
# - Four edge midpoints $(\pm 1, 0), (0, \pm 1)$ (`r^2 = 1`), each receiving $w_e \approx 0.080155$ (total edge mass $4 w_e \approx 0.3206$ ).
# - One center point $(0, 0)$ (`r^2 = 0`), receiving $w_0 = 1 - 4w_c - 4w_e \approx 0.096244$.
#
# Under an exact $N$ run budget, weights are quantized to $n_i / N$. At $N = 9$, full rank across the lattice forces $w_i = 1/9 \approx 0.1111$, starving the four corners relative to $w_c = 0.1458$ and inflating corner SPV to $29/4 = 7.25$ ( $G_{\text{eff}} = 6 / 7.25 = 24/29 \approx 0.8276$ ). At $N = 14$, placing $2$ runs at each corner ( $2/14 \approx 0.1429 \approx w_c$ ), $1$ run at each edge midpoint ( $1/14 \approx 0.0714 \approx w_e$ ), and $2$ runs at the center closely approximates $\xi^{\ast}$, pushing discrete $G_{\text{eff}}$ above $0.96$.

# %%
def weighted_spv_grid(Z: np.ndarray, weights: np.ndarray, terms: list[tuple[int, ...]], grid_n: int = 51) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute generalized SPV d(z, xi) = f(z)' M(xi)^-1 f(z) over a grid_n x grid_n square lattice."""
    w = np.asarray(weights, float)
    w = w / np.sum(w)
    F = linmod.polynomial_matrix(Z, terms)
    M_xi = (F * w[:, None]).T @ F
    M_inv = np.linalg.inv(M_xi)
    ax_1d = np.linspace(-1.0, 1.0, grid_n)
    G1, G2 = np.meshgrid(ax_1d, ax_1d)
    P = linmod.polynomial_matrix(np.column_stack([G1.ravel(), G2.ravel()]), terms)
    spv = np.sum((P @ M_inv) * P, axis=1).reshape(G1.shape)
    return ax_1d, spv, float(np.max(spv))


X_3x3 = fa.full_factorial(2, [3, 3]).astype(float) - 1.0
r2_norm = np.round(np.sum(X_3x3**2, axis=1), 3)
w_unif = np.full(9, 1.0 / 9.0)
# Exact Farrell-Kiefer-Walbran continuous D-optimal weights on [-1, 1]^2 for k = 2 quadratic
w_cont = np.where(r2_norm == 2.0, 0.145784, np.where(r2_norm == 1.0, 0.080155, 0.096244))

ax_1d, spv_unif, max_unif = weighted_spv_grid(X_3x3, w_unif, t2, grid_n=51)
_, spv_cont, max_cont = weighted_spv_grid(X_3x3, w_cont, t2, grid_n=51)

assert np.isclose(max_unif, 7.25, atol=1e-10)
assert np.isclose(max_cont, 6.000, atol=2e-3)

N_vals = list(range(6, 15))
geff_exact = []
for idx, n_runs in enumerate(N_vals):
    des_n = optimal.coordinate_exchange(t2, n_runs, bounds, "D", levels=21, n_starts=12, rng=R(500 + idx))
    _, _, m_spv = weighted_spv_grid(des_n["X"], np.ones(n_runs) / n_runs, t2, grid_n=51)
    geff_exact.append(6.0 / m_spv)

assert geff_exact[N_vals.index(13)] > 0.86
assert geff_exact[N_vals.index(14)] > 0.95

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

# Panel (a): Diagonal cross-section from (-1,-1) to (+1,+1) comparing equal-weight 3^2 vs continuous Kiefer-Wolfowitz optimum
diag_idx = np.arange(len(ax_1d))
s_diag = ax_1d * np.sqrt(2.0)
axes[0].plot(s_diag, spv_unif[diag_idx, diag_idx], color=COLORS["cobalt"], lw=1.8, label=r"Exact 9-run $3^2$ ($w_i = 1/9$)")
axes[0].plot(s_diag, spv_cont[diag_idx, diag_idx], color=COLORS["crimson"], lw=1.8, label=r"Continuous $D$-optimum $\xi^{\ast}$")
axes[0].axhline(6.0, color=COLORS["muted"], ls=":", lw=1.1, label=r"Equivalence ceiling $p = 6$")
axes[0].set_xlabel(r"Diagonal reactor coordinate $s$ along $x_1 = x_2$ (-)")
axes[0].set_ylabel(r"Generalized SPV $d(\mathbf{z}, \xi)$ (-)")
axes[0].set_ylim(1.45, 7.9)
axes[0].legend(loc="lower center", **leg_kw)
panel_label(axes[0], "(a)", "Diagonal SPV profile on 3^2 lattice")

# Panel (b): Discrete G-efficiency spectrum across N = 6..14
axes[1].plot(N_vals, geff_exact, "o-", color=COLORS["indigo"], lw=1.8, label=r"Exact $N$-run $D$-optimal")
axes[1].axhline(1.0, color=COLORS["crimson"], ls="--", lw=1.2, label=r"Continuous limit $G_{\mathrm{eff}} = 1.0$")
axes[1].axhline(24.0 / 29.0, color=COLORS["cerulean"], ls=":", lw=1.1, label=r"9-run $3^2$ ($24/29 = 0.828$)")
axes[1].set_xlabel(r"Exact experimental budget $N$ (runs)")
axes[1].set_ylabel(r"Kiefer-Wolfowitz $G_{\mathrm{eff}}$ (-)")
axes[1].set_xticks(N_vals)
axes[1].set_ylim(0.50, 1.05)
axes[1].legend(loc="lower right", **leg_kw)
panel_label(axes[1], "(b)", "Discrete G-efficiency convergence")

show_figure(fig, "sol10_kiefer_wolfowitz")

print(f"Equal-weight 3^2 max SPV: {max_unif:.4f} (G-eff = {6.0 / max_unif:.4f})")
print(f"Continuous xi* max SPV  : {max_cont:.4f} (G-eff = {6.0 / max_cont:.4f})")
print(f"Exact 13-run / 14-run D-opt G-eff: {geff_exact[N_vals.index(13)]:.4f} / {geff_exact[N_vals.index(14)]:.4f}")

# %% [markdown]
# ### Walkthrough of Printed Results and Verification Figure Guide
#
# The printed output confirms that equal weights $w_i = 1/9$ yield $\max d(\mathbf{z}, \xi_9) = 7.2500$ ( $G_{\text{eff}} = 0.8276$ ), whereas the continuous D-optimal weights $(0.145784, 0.080155, 0.096244)$ compress maximum scaled prediction variance to $6.000 = p$ ( $G_{\text{eff}} = 1.0000$ ).
#
# - **Panel (a)** slices the scaled prediction variance surface $d(\mathbf{z}, \xi) = \mathbf{f}(\mathbf{z})^{\top}\mathbf{M}(\xi)^{-1}\mathbf{f}(\mathbf{z})$ along the main reactor diagonal $x_1 = x_2$ ( $s \in [-\sqrt{2}, +\sqrt{2}]$ ). Under equal 9-run weights (cobalt curve), prediction variance sits at $5.00$ at the center $(s = 0)$ but climbs to $7.25$ at both extreme corners ( $s = \pm\sqrt{2}$ ). Reweighting to $\xi^{\ast}$ (crimson curve) lifts the center to $6.00$ and pulls both corners down to $6.00$, touching the dotted Kiefer-Wolfowitz ceiling $p = 6$ tangentially at every support point while dipping strictly below $6$ across the interior intervals between them.
# - **Panel (b)** plots exact discrete $G_{\text{eff}}(N) = 6 / \max_{\mathbf{z}\in [-1,1]^2} \operatorname{SPV}(\mathbf{z})$ for coordinate-exchange D-optimal designs from $N = 6$ to $N = 14$. Sawtooth steps arise because integer run counts $n_i \in \mathbb{Z} _{\ge 0}$ approximate the irrational ideal weights $(0.1458, 0.0802, 0.0962)$ unevenly across $N$: at $N = 13$ (four doubled corners, four single edges, one single center), $G_{\text{eff}}$ reaches $0.872$, and adding a second center replicate at $N = 14$ brings all three weight classes within $0.05$ of $\xi^{\ast}$, lifting discrete G-efficiency to $0.961$.
