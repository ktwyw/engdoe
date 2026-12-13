# %% [markdown]
# # 10 · Worked Solutions — Optimal Designs by Coordinate Exchange
#
# Companion worked solutions for [Chapter 10](../notebooks/10_optimal_designs_by_exchange.ipynb). Each solution pairs the governing information-matrix algebra with self-verifying NumPy checks and physical process interpretation.

# %% [markdown]
# ## Exercise 1 — [Verify] Direct 7-Run D-Optimal Exchange versus Saturated Plus Center
#
# ### Mathematical Derivation
#
# For the two-factor second-order response surface ( $p = 6$ ) on $\mathcal{X} = [-1, 1]^2$, a 6-run saturated D-optimal design $\mathbf{Z}_6$ satisfies $\operatorname{rank}(\mathbf{X}_6) = 6$ with $N - p = 0$ error degrees of freedom. Appending a single center run $\mathbf{z}_7 = (0, 0)$ maps to the basis row $\mathbf{v} = \mathbf{f}(0, 0) = [1, 0, 0, 0, 0, 0]^{\top}$, applying a rank-1 update $\mathbf{X} _{6+c}^{\top}\mathbf{X} _{6+c} = \mathbf{X} _6^{\top}\mathbf{X} _6 + \mathbf{v}\mathbf{v}^{\top}$ whose determinant increases by the factor $1 + \mathbf{v}^{\top}(\mathbf{X} _6^{\top}\mathbf{X} _6)^{-1}\mathbf{v}$. By contrast, unrestricted 7-run coordinate exchange adjusts all $14$ coordinates jointly so every boundary and interior run re-balances its torque around the seventh observation. Consequently, $\Phi_D(\mathbf{Z} _7^{\ast}) \ge \Phi_D(\mathbf{Z} _{6+c})$, while both configurations leave only $df_{\text{resid}} = 7 - 6 = 1$ residual degree of freedom and zero pure-error replicates unless two runs coincide.

# %%
from engdoe import factorial as fa, linmod, optimal, rsm

t2 = linmod.polynomial_terms(2, 2)
bounds = [(-1.0, 1.0), (-1.0, 1.0)]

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

table(
    [
        ("Direct 7-run D-exchange", ld_7, deff_ratio, -optimal.i_criterion(d7["X"], t2, bounds), optimal.g_efficiency(d7["X"], t2, bounds), df_resid),
        ("6-run saturated + (0,0)", ld_6c, 1.0, -optimal.i_criterion(Z_6c, t2, bounds), optimal.g_efficiency(Z_6c, t2, bounds), len(Z_6c) - len(t2)),
    ],
    ["Design", "log det(X'X)", "Relative D-eff", "Mean SPV", "G-efficiency", "df_resid"],
    fmt="%.4f",
)

# %% [markdown]
# **Physical Interpretation:** Joint 7-run exchange outperforms greedy one-point addition on $\log\det(\mathbf{X}^{\top}\mathbf{X})$ and worst-case G-efficiency because the existing six points were optimized without anticipating a seventh run. Nevertheless, $df_{\text{resid}} = 1$ yields a Student $t_{0.975, 1} = 12.71$ quantile, making confidence intervals impractically wide in physical reactor trials; at least $N = 9$ to $11$ runs are advisable whenever resources allow.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Mixed Continuous-Categorical 12-Run Reactor Design
#
# ### Mathematical Derivation
#
# Assigning a 3-level categorical catalyst vendor $z \in \{0, 1, 2\}$ a single numerical score $\{-1, 0, +1\}$ forces Vendor 1 to sit halfway between Vendor 0 and Vendor 2, omitting one degree of freedom and biasing continuous slopes if Vendor 1 has the highest activity. Proper indicator coding defines $\mathbf{f}(x_1, x_2, x_3, z) = [1, x_1, x_2, x_3, \mathbb{I}(z=1), \mathbb{I}(z=2)]^{\top}$ ( $p = 6$ ). By Hadamard's inequality and basis invariance, transforming $[1, \mathbb{I}(z=1), \mathbb{I}(z=2)]$ via a unit-determinant matrix into the three orthogonal vendor indicators $[\mathbb{I}(z=0), \mathbb{I}(z=1), \mathbb{I}(z=2)]$ shows that
#
# $$
# \det(\mathbf{X}^{\top}\mathbf{X}) \le \left(\prod_{l=1}^{3} \sum_{i=1}^{12} x_{il}^2\right) (n_0 n_1 n_2) \le 12^3 \times 4^3 = 110592,
# $$
#
# with equality when $n_0 = n_1 = n_2 = 4$, every $x_{il} \in \{-1, +1\}$, and each continuous column sums to zero within every vendor block while remaining mutually orthogonal (for instance, placing a regular $2^{3-1}$ fraction inside each 4-run vendor group).

# %%
grid_c = np.linspace(-1.0, 1.0, 5)
levels_z = np.array([0.0, 1.0, 2.0])


def mixed_model_matrix(Z_mix: np.ndarray) -> np.ndarray:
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
    # Ridge warm-up + exact coordinate exchange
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

vendor_counts = np.bincount(best_mix[:, 3].astype(int))
assert np.array_equal(vendor_counts, np.array([4, 4, 4]))
assert np.all(np.isclose(np.abs(best_mix[:, :3]), 1.0))
assert np.isclose(np.exp(best_ld_mix), 110592.0, rtol=1e-9)

print(f"Vendor allocation counts: {vendor_counts.tolist()} | Continuous entries all +-1: {bool(np.all(np.abs(best_mix[:, :3]) == 1.0))}")
print(f"Achieved det(X'X): {np.exp(best_ld_mix):.1f} (theoretical Hadamard upper bound 12^3 * 4^3 = 110592.0)")

# %% [markdown]
# **Physical Interpretation:** Coordinate exchange automatically rediscovers combinatorial orthogonality: each catalyst vendor receives four runs arranged as a $2^{3-1}$ fractional factorial at the reactor corners, decoupling vendor lot shifts completely from temperature, pressure, and feed-rate slopes.

# %% [markdown]
# ## Exercise 3 — [Extend] Kiefer-Wolfowitz Equivalence Theorem for Continuous versus Exact Designs
#
# ### Mathematical Derivation
#
# For any probability measure $\xi = \{(\mathbf{z} _i, w_i)\} _{i=1}^m$ with $w_i \ge 0$ and $\sum_{i=1}^m w_i = 1$, the normalized information matrix is $\mathbf{M}(\xi) = \sum_{i=1}^m w_i \mathbf{f}(\mathbf{z} _i)\mathbf{f}(\mathbf{z} _i)^{\top}$ and the generalized scaled prediction variance is $d(\mathbf{z}, \xi) = \mathbf{f}(\mathbf{z})^{\top}\mathbf{M}(\xi)^{-1}\mathbf{f}(\mathbf{z})$. By the Kiefer-Wolfowitz (1960) theorem, $\xi^{\ast}$ maximizes $\log\det\mathbf{M}(\xi)$ over $[-1, 1]^2$ if and only if $\max_{\mathbf{z}\in [-1,1]^2} d(\mathbf{z}, \xi^{\ast}) = p = 6$. On the nine-point $3^2$ support, symmetry reduces the weights to corner weight $w_c$ (4 points), edge-midpoint weight $w_e$ (4 points), and center weight $w_0 = 1 - 4w_c - 4w_e$ (1 point), with exact optimum $w_c \approx 0.14578$, $w_e \approx 0.08015$, and $w_0 \approx 0.09626$. Under exact $N$ run integer constraints ( $w_i = n_i / N$ ), $G_{\text{eff}}(N) = 6 / \max d(\mathbf{z}, \xi_N)$ approaches $1$ as integer ratios approximate $(w_c, w_e, w_0)$.

# %%
def weighted_spv_grid(Z: np.ndarray, weights: np.ndarray, terms: list[tuple[int, ...]], grid_n: int = 51) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute SPV d(z, xi) = f(z)' M(xi)^-1 f(z) over a grid_n x grid_n square lattice."""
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

# Panel (a): Diagonal cross-section from (-1,-1) to (+1,+1) comparing equal-weight 3^2 vs continuous Kiefer-Wolfowitz optimum
diag_idx = np.arange(len(ax_1d))
s_diag = ax_1d * np.sqrt(2.0)
axes[0].plot(s_diag, spv_unif[diag_idx, diag_idx], color=COLORS["cobalt"], lw=1.8, label="Exact 9-run 3^2 (equal w = 1/9)")
axes[0].plot(s_diag, spv_cont[diag_idx, diag_idx], color=COLORS["crimson"], lw=1.8, label="Continuous D-optimum xi*")
axes[0].axhline(6.0, color=COLORS["muted"], ls=":", lw=1.1, label="Equivalence ceiling p = 6")
axes[0].set_xlabel("Diagonal reactor coordinate s along x1 = x2 (-)")
axes[0].set_ylabel("Generalized SPV d(z, xi) (-)")
axes[0].set_ylim(1.45, 7.9)
axes[0].legend(loc="lower center")
panel_label(axes[0], "(a)", "Diagonal SPV profile on 3^2 lattice")

# Panel (b): Discrete G-efficiency spectrum across N = 6..14
axes[1].plot(N_vals, geff_exact, "o-", color=COLORS["indigo"], lw=1.8, label="Exact N-run D-optimal")
axes[1].axhline(1.0, color=COLORS["crimson"], ls="--", lw=1.2, label="Continuous limit G-eff = 1.0")
axes[1].axhline(24.0 / 29.0, color=COLORS["cerulean"], ls=":", lw=1.1, label="9-run 3^2 (24/29 = 0.828)")
axes[1].set_xlabel("Exact experimental budget N (runs)")
axes[1].set_ylabel("Kiefer-Wolfowitz G-efficiency (-)")
axes[1].set_xticks(N_vals)
axes[1].set_ylim(0.50, 1.05)
axes[1].legend(loc="lower right")
panel_label(axes[1], "(b)", "Discrete G-efficiency convergence")

show_figure(fig, "sol10_kiefer_wolfowitz")

print(f"Equal-weight 3^2 max SPV: {max_unif:.4f} (G-eff = {6.0 / max_unif:.4f})")
print(f"Continuous xi* max SPV  : {max_cont:.4f} (G-eff = {6.0 / max_cont:.4f})")
print(f"Exact 13-run / 14-run D-opt G-eff: {geff_exact[N_vals.index(13)]:.4f} / {geff_exact[N_vals.index(14)]:.4f}")

# %% [markdown]
# ### How to Read the Verification Figure
#
# - **Panel (a)** slices the scaled prediction variance surface $d(\mathbf{z}, \xi) = \mathbf{f}(\mathbf{z})^{\top}\mathbf{M}(\xi)^{-1}\mathbf{f}(\mathbf{z})$ along the main diagonal $x_1 = x_2$ ( $s \in [-\sqrt{2}, +\sqrt{2}]$ ) of the $3^2$ reactor lattice. Under uniform discrete weights $w_i = 1/9$ (cobalt curve), prediction variance dips to $5.00$ at the origin $(s = 0)$ and rises to $7.25$ at both extreme corners ( $s = \pm\sqrt{2}$ ). Under the continuous D-optimal probability measure $\xi^{\ast}$ (crimson curve), the curve touches the dotted Kiefer-Wolfowitz ceiling $p = 6$ tangentially at the center and at both corners while remaining strictly below $6$ everywhere in between.
# - **Panel (b)** plots exact discrete $G_{\text{eff}}(N) = 6 / \max_{\mathbf{z}\in [-1,1]^2} \operatorname{SPV}(\mathbf{z})$ for coordinate-exchange D-optimal designs from $N = 6$ to $N = 14$. Non-monotonic steps reflect integer run allocation across the four corners, four edge midpoints, and center; at $N = 14$ (two replicates per corner and two at the center), discrete G-efficiency reaches $0.961$ near the dashed continuous limit of $1.00$.

# %% [markdown]
# **Physical Interpretation:** Along the reactor diagonal $x_1 = x_2$ in Panel (a), the continuous optimal measure $\xi^{\ast}$ touches the horizontal ceiling $d(\mathbf{z}, \xi^{\ast}) = 6.000$ at both corners $(-1,-1)$, $(+1,+1)$ and the center $(0,0)$ while dipping below $6$ everywhere between them — a direct visual confirmation of the Kiefer-Wolfowitz General Equivalence Theorem. Panel (b) explains why discrete designs fluctuate in $G_{\text{eff}}$: at $N = 14$, replicating the four corners ( $2/14 \approx 0.143$ ) and the center closely matches the ideal continuous weights ( $w_c \approx 0.146, w_0 \approx 0.096$ ), lifting discrete G-efficiency above $0.96$.
