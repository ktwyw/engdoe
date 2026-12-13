# %% [markdown]
# # 08 · Worked Solutions: Box-Behnken and Design Comparison
#
# Companion worked solutions for [Chapter 08 — Box-Behnken Designs and Second-Order Design Comparison](../notebooks/08_box_behnken_and_design_comparison.ipynb). Each solution derives the combinatorial or moment relationship, verifies numerical identities via explicit `assert` statements, and interprets the practical design selection consequences.

# %% [markdown]
# ## Exercise 1 — [Verify] Per-Run D-Efficiency Scaling and Half-Fraction CCD Economy ( k = 4, 5 )
#
# ### Mathematical Derivation
#
# Relative per-run D-efficiency compares the normalized information matrix $\mathbf{M}^\top \mathbf{M} / N$ of candidate design $\mathbf{X}$ against a reference design $\mathbf{X} _{\mathrm{ref}}$ of $N_{\mathrm{ref}}$ runs over the $p = (k+1)(k+2)/2$ second-order basis:
#
# $$
# E_D(\mathbf{X}, \mathbf{X}_{\mathrm{ref}}) = \left(\frac{\det(\mathbf{M}^\top \mathbf{M} / N)}{\det(\mathbf{M}_{\mathrm{ref}}^\top \mathbf{M}_{\mathrm{ref}} / N_{\mathrm{ref}})}\right)^{1/p}. \tag{S8.1}
# $$
#
# Note that $E_D > 1.0$ occurs whenever $\mathbf{X}$ spreads its points farther from the origin than $\mathbf{X} _{\mathrm{ref}}$ ( for example, rotatable axial points at $\alpha = n_F^{1/4} = 2.0 > 1.0$ inflate second and fourth design moments relative to $[-1, +1]^k$ ) or avoids spending an exponential share of runs on redundant interior lattice points of $3^k$. At $k = 5$ ( $p = 21$ ), substituting the Resolution V half-fraction $2^{5-1} _{\mathrm{V}}$ ( $I = ABCDE$, $n_F = 16$ ) for the full $2^5$ cube cuts the CCD from $45$ runs to $16 + 10 + 3 = 29$ runs while preserving zero aliasing among all linear and two-factor interaction columns and setting $\alpha_{\mathrm{rot}} = 16^{1/4} = 2.0$.

# %%
import itertools
from engdoe import factorial as fa, fractional as fr, linmod, optimal, rsm

eff_rows = []
for kv in (4, 5):
    tk = linmod.polynomial_terms(kv, 2)
    ref_3k = fa.full_factorial(kv, [3] * kv).astype(float) - 1.0
    cands = [
        ("CCD rotatable (full)", rsm.central_composite(kv, "rotatable", 3)["X"]),
        ("CCD face-centered (full)", rsm.central_composite(kv, "face", 3)["X"]),
        ("Box-Behnken", rsm.box_behnken(kv, 3)["X"]),
        ("Full 3^k factorial", ref_3k),
    ]
    if kv == 5:
        f51 = fr.design(5, 1, ["E=ABCD"])["X"]
        cands.insert(1, ("CCD rotatable (2^(5-1)_V half)", rsm.central_composite(5, "rotatable", 3, fraction=f51)["X"]))
    for nm, Xd in cands:
        eff_rows.append((kv, nm, len(Xd), optimal.d_efficiency(Xd, tk, ref_3k)))

deff_half_5 = next(r[3] for r in eff_rows if r[0] == 5 and "half" in r[1])
assert deff_half_5 > 1.0, f"29-run half-fraction rotatable CCD must exceed 3^5 per-run D-efficiency, got {deff_half_5:.4f}"

table(eff_rows, ["k", "Second-order design", "Runs N", "Per-run D-efficiency vs 3^k"], fmt="%.3f")

# %% [markdown]
# ### Physical Interpretation
#
# At $k = 5$, the 243-run $3^5$ factorial is an algebraic reference rather than an industrial experiment: the 29-run Resolution V half-fraction rotatable CCD estimates all $21$ quadratic parameters with $8$ residual degrees of freedom and $38\%$ higher information determinant per run ( $E_D \approx 1.38$ ) than $3^5$, while the 43-run Box-Behnken design provides a corner-free three-level alternative inside $[-1, +1]^5$ at less than one-fifth the run cost of $3^5$.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Fourth-Moment Audit Across Box-Behnken Dimensions ( k = 3..7 )
#
# ### Mathematical Derivation
#
# Box & Hunter (1957) proved that an even-moment second-order design is rotatable if and only if $\sum_{u=1}^N x_{ui}^2$ and $\sum_{u=1}^N x_{ui}^4$ are uniform across $i$, $\sum_{u=1}^N x_{ui}^2 x_{uj}^2$ is uniform across all pairs $i < j$, and $\sum_{u=1}^N x_{ui}^4 / \sum_{u=1}^N x_{ui}^2 x_{uj}^2 = 3$. For $k \in \{3, 4, 5\}$, every pair co-occurs once in a 4-run $2^2$ block ( $\sum x_{ui}^2 x_{uj}^2 = 4$ ) while each factor appears in $k - 1$ pairs ( $\sum x_{ui}^4 = 4(k - 1)$ ), giving ratio $k - 1$.
#
# For $k = 6$, no $\mathrm{BIBD}(6, 3, \lambda)$ with fewer than $10$ blocks exists because $\lambda \binom{6}{2} / \binom{3}{2} = 5\lambda$ requires $b = 5$ blocks, which would give fractional replication $r = 5(3)/6 = 2.5$. Box & Behnken's 6-block Table 5 construction uses a *partially balanced incomplete block design* ( PBIBD ) with $r = 3$ blocks per factor ( $\sum x_{ui}^4 = 3 \times 8 = 24$ ), where twelve factor pairs co-occur once ( $\lambda_1 = 1 \implies \sum x_{ui}^2 x_{uj}^2 = 8$ ) and three disjoint pairs ( $(0, 3)$, $(1, 4)$, and $(2, 5)$ ) co-occur twice ( $\lambda_2 = 2 \implies \sum x_{ui}^2 x_{uj}^2 = 16$ ). Because mixed fourth moments are non-uniform across pairs, $k = 6$ is non-rotatable, whereas $k = 7$ admits the exact Fano-plane $\mathrm{BIBD}(7, 3, 1)$ with uniform $\lambda = 1$ ( $24 / 8 = 3.0$ ).

# %%
moment_rows = []
for kv in range(3, 8):
    X_bb = rsm.box_behnken(kv, 3)["X"]
    m4_vals = [float(np.sum(X_bb[:, i] ** 4)) for i in range(kv)]
    m22_vals = [float(np.sum((X_bb[:, i] ** 2) * (X_bb[:, j] ** 2))) for i, j in itertools.combinations(range(kv), 2)]
    m4_u = sorted(set(np.round(m4_vals, 8)))
    m22_u = sorted(set(np.round(m22_vals, 8)))
    is_rot = (len(m4_u) == 1) and (len(m22_u) == 1) and np.isclose(m4_u[0] / m22_u[0], 3.0)
    moment_rows.append((kv, len(X_bb), m4_u[0], str(m22_u), m4_u[0] / min(m22_u), is_rot))
    assert is_rot == (kv in (4, 7)), f"Rotatability mismatch at k = {kv}"
    if kv == 6:
        assert m22_u == [8.0, 16.0], f"Expected PBIBD mixed fourth moments [8.0, 16.0] at k=6, got {m22_u}"

table(
    moment_rows,
    ["k", "Runs (n_C=3)", "sum x_i^4", "Unique sum x_i^2 x_j^2", "Max ratio m4/m22", "Rotatable"],
    fmt="%.2f",
)

# %% [markdown]
# ### Physical Interpretation
#
# Even where exact rotatability fails ( $k = 3, 5, 6$ ), the moment ratios remain close to $3$ ( $2.0$ for $k = 3$, $4.0$ for $k = 5$, and $3.0$ or $1.5$ across pairs for $k = 6$ ), producing very narrow directional SPV bands inside the $\rho \le \sqrt{s}$ operating sphere while keeping every run strictly at three discrete levels $\{-1, 0, +1\}$.

# %% [markdown]
# ## Exercise 3 — [Extend] Exact-Symmetry VDG Auditor Capturing Vertex Extrema
#
# ### Mathematical Derivation
#
# Because $\operatorname{SPV}(\rho\mathbf{u})$ on a symmetric second-order design is a quartic polynomial in the unit direction $\mathbf{u} \in \mathbb{S}^{k-1}$ invariant under coordinate permutations and sign flips ( for symmetric designs ), its stationary extrema over $\mathbb{S}^{k-1}$ occur along high-symmetry rays: coordinate axes $(\pm 1, 0, \dots, 0)$, edge bisectors $(\pm 1, \pm 1, 0, \dots, 0)/\sqrt{2}$, and space diagonals $(\pm 1, \dots, \pm 1)/\sqrt{k}$. Appending these deterministic symmetry rays to $n_{\mathrm{dir}}$ Gaussian-normalized spherical samples guarantees exact recovery of $V_{\min}(\rho)$ and $V_{\max}(\rho)$ without Monte Carlo underestimation near sharp corner lobes.

# %%
def symmetry_unit_rays(k: int) -> np.ndarray:
    rays = []
    # Coordinate axes
    for i in range(k):
        for s1 in (-1.0, 1.0):
            v = np.zeros(k)
            v[i] = s1
            rays.append(v)
    # Edge midpoints
    for i, j in itertools.combinations(range(k), 2):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                v = np.zeros(k)
                v[i], v[j] = s1, s2
                rays.append(v / np.sqrt(2.0))
    # Space corners
    for signs in itertools.product((-1.0, 1.0), repeat=k):
        rays.append(np.array(signs, dtype=float) / np.sqrt(float(k)))
    return np.vstack(rays)


def vdg_exact_audit(X: np.ndarray, terms: list[tuple], radii: np.ndarray, n_dir: int = 1500, seed: int = 0) -> dict:
    X_arr = np.asarray(X, dtype=float)
    k = X_arr.shape[1]
    U_mc = R(seed).standard_normal((n_dir, k))
    U_mc /= np.linalg.norm(U_mc, axis=1, keepdims=True)
    U_all = np.vstack([U_mc, symmetry_unit_rays(k)])
    v_min, v_mean, v_max = [], [], []
    for rho in radii:
        spv_mc = rsm.prediction_variance(X_arr, terms, U_mc * float(rho))
        spv_all = rsm.prediction_variance(X_arr, terms, U_all * float(rho))
        v_min.append(float(spv_all.min()))
        v_mean.append(float(spv_mc.mean()))
        v_max.append(float(spv_all.max()))
    return {"radius": np.asarray(radii, float), "min": np.array(v_min), "mean": np.array(v_mean), "max": np.array(v_max)}


t2 = linmod.polynomial_terms(2, 2)
X_ccd2 = rsm.central_composite(2, "rotatable", 5)["X"]
vd_ccd2 = vdg_exact_audit(X_ccd2, t2, np.linspace(0.0, 1.5, 16))
assert np.max(vd_ccd2["max"] - vd_ccd2["min"]) < 1e-12, "Rotatable k=2 CCD must have zero VDG band width"

t3 = linmod.polynomial_terms(3, 2)
X_bb3 = rsm.box_behnken(3, 3)["X"]
vd_bb3 = vdg_exact_audit(X_bb3, t3, np.array([0.0, 1.0, np.sqrt(2.0), np.sqrt(3.0)]))
spv_corner_bb3 = rsm.prediction_variance(X_bb3, t3, np.array([[1.0, 1.0, 1.0]]))[0]
spv_axis_bb3 = rsm.prediction_variance(X_bb3, t3, np.array([[np.sqrt(3.0), 0.0, 0.0]]))[0]
assert np.isclose(vd_bb3["min"][-1], 20.9375, atol=1e-10) and np.isclose(spv_corner_bb3, 20.9375, atol=1e-10)
assert np.isclose(vd_bb3["max"][-1], 32.1875, atol=1e-10) and np.isclose(spv_axis_bb3, 32.1875, atol=1e-10)

# Compare k = 4 (exact rotatable BB) vs k = 3 (nearly rotatable BB) on publication 2-panel figure
t4 = linmod.polynomial_terms(4, 2)
X_bb4 = rsm.box_behnken(4, 3)["X"]
r_grid = np.linspace(0.0, np.sqrt(3.0), 40)
vd3_curve = vdg_exact_audit(X_bb3, t3, r_grid)
vd4_curve = vdg_exact_audit(X_bb4, t4, r_grid)
assert np.max(vd4_curve["max"] - vd4_curve["min"]) < 1e-11, "k=4 Box-Behnken must have zero VDG band width"

fig, axes = figure(1, 2, width=7.6, height=3.3)

ax0 = axes[0]
k5_rows = [r for r in eff_rows if r[0] == 5]
lbls_5 = ["CCD rot\n(N=45)", "CCD half\n(N=29)", "CCD face\n(N=45)", "Box-Behn\n(N=43)", "Full 3^5\n(N=243)"]
vals_5 = [r[3] for r in k5_rows]
bcols = [COLORS["cobalt"], COLORS["crimson"], COLORS["plum"], COLORS["cerulean"], COLORS["muted"]]
ax0.bar(np.arange(len(vals_5)), vals_5, color=bcols, width=0.62)
ax0.axhline(1.0, ls="--", color=COLORS["ink"], lw=1.0)
ax0.set_xticks(np.arange(len(vals_5)))
ax0.set_xticklabels(lbls_5, fontsize=7.8)
ax0.minorticks_off()
ax0.set_ylim(0.0, float(max(vals_5)) * 1.18)
ax0.set_xlabel("k = 5 candidate design [-]")
ax0.set_ylabel("Per-run D-efficiency vs 3^5 [-]")
panel_label(ax0, "(a)", "k = 5 per-run D-efficiency comparison")

ax1 = axes[1]
ax1.fill_between(r_grid, vd3_curve["min"], vd3_curve["max"], color=COLORS["peach"], alpha=0.7, label="BB k=3 [min, max] band")
ax1.plot(r_grid, vd3_curve["mean"], "--", color=COLORS["crimson"], lw=1.7, label="BB k=3 mean (ratio = 2)")
ax1.plot(r_grid, vd4_curve["mean"], "-", color=COLORS["cobalt"], lw=1.8, label="BB k=4 exact rotatable (ratio = 3)")
ax1.axvline(np.sqrt(2.0), ls=":", color=COLORS["muted"], lw=1.1, label="BB support sphere sqrt(2)")
ax1.set_xlim(0.0, float(np.sqrt(3.0)))
ax1.set_ylim(3.0, 29.0)
ax1.set_xlabel("Coded radial distance rho = ||x||_2 [-]")
ax1.set_ylabel("Scaled prediction variance SPV [-]")
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(b)", "BB rotatability: k = 3 vs k = 4")

show_figure(fig, "sol08_bb_efficiency_and_vdg")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (a) highlights why 5-factor industrial response-surface campaigns rely on either the 29-run Resolution V half-fraction CCD or the 43-run Box-Behnken design rather than the 243-run $3^5$ grid. Panel (b) makes Equation (8.1) visually unmistakable: for $k = 3$ ( fourth-moment ratio $r / \lambda = 2$ ), the Box-Behnken VDG stays nearly isotropic inside $\rho \le \sqrt{2}$ before fanning out on the $\rho = \sqrt{3}$ sphere between $V_{\min}(\sqrt{3}) = 20.9375$ ( cube corner $(1, 1, 1)$ ) and $V_{\max}(\sqrt{3}) = 32.1875$ ( axial ray $(\sqrt{3}, 0, 0)$ ), whereas for $k = 4$ ( $r / \lambda = 3$ ), minimum and maximum SPV coincide to machine precision at every radius.
