# %% [markdown]
# # 08 · Worked Solutions — Box-Behnken and Design Comparison
#
# Companion self-study worked solutions for [Chapter 08 — Box-Behnken Designs and Second-Order Design Comparison](../notebooks/08_box_behnken_and_design_comparison.ipynb). Each exercise connects the practical design-selection trade-off and combinatorial moment algebra to annotated NumPy verification (`assert` checks) and a step-by-step walkthrough of the printed tables and two-panel diagnostic figure.

# %% [markdown]
# ## Exercise 1 — [Verify] Per-Run D-Efficiency Scaling and Half-Fraction CCD Economy ( k = 4, 5 )
#
# ### Problem Goal and Engineering Strategy
#
# When factor count reaches $k = 4$ or $k = 5$, running a full three-level $3^k$ lattice (`81` or `243` runs) becomes prohibitively expensive, and even an unfractionated $2^5$ Central Composite Design requires $32 + 10 + 3 = 45$ runs for $p = 21$ quadratic terms. Our goal is to compare the per-run relative D-efficiencies of rotatable CCDs, face-centered CCDs, and Box-Behnken designs against the $3^k$ reference at $k = 4$ and $k = 5$, and demonstrate how replacing the $2^5$ factorial core with the 16-run Resolution V half-fraction $2^{5-1} _{\mathrm{V}}$ (`E = ABCD`) slashes the 5-factor CCD down to **29 runs** while achieving $63.6\%$ higher per-run information determinant than the 243-run $3^5$ grid.
#
# ### Step-by-Step Mathematical Derivation
#
# Relative per-run D-efficiency compares the per-run normalized information matrix $\mathbf{M}^\top \mathbf{M} / N$ of design $\mathbf{X}$ ( $N$ runs ) against reference design $\mathbf{X} _{\mathrm{ref}}$ ( $N_{\mathrm{ref}}$ runs ) over the $p = (k+1)(k+2)/2$ second-order monomial basis:
#
# $$
# E_D(\mathbf{X}, \mathbf{X}_{\mathrm{ref}}) = \left(\frac{\det(\mathbf{M}^\top \mathbf{M} / N)}{\det(\mathbf{M}_{\mathrm{ref}}^\top \mathbf{M}_{\mathrm{ref}} / N_{\mathrm{ref}})}\right)^{1/p}. \tag{S8.1}
# $$
#
# Why does the 29-run half-fraction rotatable CCD exceed $E_D = 1.000$ relative to $3^5$? Two effects work in its favor:
# 1. **Resolution V zero-aliasing guarantee:** Under defining relation $I = ABCDE$ ( word length $5$ ), all $5$ main effects are aliased only with 4-factor interactions, and all $\binom{5}{2} = 10$ two-factor interactions are aliased only with 3-factor interactions. Assuming third- and fourth-order terms are negligible, the 16-run $2^{5-1} _{\mathrm{V}}$ core keeps every linear and 2FI column mutually orthogonal.
# 2. **Wider axial lever arms + zero interior lattice waste:** Setting $\alpha_{\mathrm{rot}} = n_F^{1/4} = 16^{1/4} = 2.000$ places the $10$ axial runs at $\pm 2.0$ ( outside $[-1, +1]^5$ ), increasing second and fourth moments while avoiding spending hundreds of runs on interior face/edge lattice points of $3^5$.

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
# ### Walkthrough of Printed Results
#
# Read the four-factor ( $p = 15$ ) and five-factor ( $p = 21$ ) blocks of the printed table:
# - **Four-factor designs** ( $k = 4$ ): All three compact designs (`CCD rotatable`, `CCD face-centered`, `Box-Behnken`) use the exact same run budget ( `N = 27` vs. `81` for $3^4$ ). On $[-1, +1]^4$, the face-centered CCD retains `96.9%` (`0.969`) of $3^4$'s per-run D-efficiency at one-third the cost, the rotatable CCD ( $\alpha = 2.0$ ) achieves `1.759`, and the corner-free Box-Behnken design ( confined inside $\rho \le \sqrt{2} = 1.414$, well inside corner radius $\sqrt{4} = 2.000$ ) achieves `0.580`.
# - **Five-factor designs** ( $k = 5$ ): The 29-run half-fraction rotatable CCD (`CCD rotatable (2^(5-1)_V half)`) estimates all $21$ quadratic terms with $8$ residual degrees of freedom and achieves *`E_D = 1.636`—a 63.6% higher per-run information determinant* than the 243-run $3^5$ factorial (`1.985` on the 45-run full rotatable CCD and `1.005` on the 45-run face-centered CCD). Notice why fractionating $2^5 \to 2^{5-1} _{\mathrm{V}}$ also improves equipment feasibility: shrinking $n_F$ from $32$ to $16$ pulls $\alpha_{\mathrm{rot}} = n_F^{1/4}$ inward from $32^{1/4} = 2.378$ to an integer $16^{1/4} = 2.000$. When simultaneous 5-factor corners at $\rho = \sqrt{5} \approx 2.236$ are hazardous and $\pm 2.0$ stars are impossible, the 43-run Box-Behnken design (`E_D = 0.403`) keeps every run strictly inside $\rho \le \sqrt{2}$ using fewer than one-fifth the runs of $3^5$.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Fourth-Moment Audit Across Box-Behnken Dimensions ( k = 3..7 )
#
# ### Problem Goal and Engineering Strategy
#
# Why are the 4-factor and 7-factor Box-Behnken designs *exactly* rotatable while $k = 3, 5, 6$ are only *nearly* rotatable—and what makes $k = 6$ structurally different from all the others? Our goal is to audit the pure fourth moments $\sum_{u=1}^N x_{ui}^4$ and pairwise mixed fourth moments $\sum_{u=1}^N x_{ui}^2 x_{uj}^2$ across every Box-Behnken dimension $k \in \{3, 4, 5, 6, 7\}$ and connect the printed moment table directly to incomplete-block combinatorics.
#
# ### Step-by-Step Mathematical Derivation
#
# Box & Hunter (1957) proved that an even-moment second-order design is rotatable if and only if (a) $\sum x_{ui}^2$ and $\sum x_{ui}^4$ are constant across all $i$, (b) $\sum x_{ui}^2 x_{uj}^2$ is constant across **all** factor pairs $i < j$, and (c) their ratio equals $3$:
#
# 1. **Pairwise two-factor block constructions** ( $k = 3, 4, 5$, block size $s = 2$, $2^2 = 4$ runs/block ): Every pair $(i, j)$ meets in $\lambda = 1$ block, giving uniform $\sum x_{ui}^2 x_{uj}^2 = 1 \times 4 = 4$. Factor $i$ pairs with each of the other $k - 1$ factors once ( $r = k - 1$ ), giving $\sum x_{ui}^4 = 4(k - 1)$ and ratio $(k - 1) / 1 = k - 1 \in \{2, 3, 4\}$ —hitting $3.00$ exclusively at *four factors* ( $k = 4$ ).
# 2. **Why six factors require a Partially Balanced Incomplete Block Design ( PBIBD ):** At $k = 6$ with $s = 3$ active factors per $2^3$ block, each block covers $\binom{3}{2} = 3$ factor pairs out of $\binom{6}{2} = 15$ total pairs. A balanced $\mathrm{BIBD}(6, 3, 1)$ would require $b = 15 / 3 = 5$ blocks, which is combinatorially impossible because each factor would have to appear $r = b s / k = 5(3)/6 = 2.5$ ( non-integer ) times. Box & Behnken's 6-block construction uses $r = 3$ blocks per factor ( $\sum x_{ui}^4 = 3 \times 8 = 24$ ), forcing twelve factor pairs to co-occur once ( $\lambda_1 = 1 \implies \sum x_{ui}^2 x_{uj}^2 = 8$ ) and three opposite pairs $(0,3), (1,4), (2,5)$ to co-occur twice ( $\lambda_2 = 2 \implies \sum x_{ui}^2 x_{uj}^2 = 16$ ). Because mixed fourth moments split into $\{8.0, 16.0\}$, condition (b) fails and $k = 6$ is non-rotatable.
# 3. **Projective Fano-plane construction at seven factors:** For $k = 7$ under $\mathrm{BIBD}(7, 3, 1)$, seven blocks of size $s = 3$ give $r = 7(3)/7 = 3$ ( $\sum x_{ui}^4 = 24$ ) and uniform $\lambda = 1$ across all $\binom{7}{2} = 21$ pairs ( $\sum x_{ui}^2 x_{uj}^2 = 8$ ), restoring exact ratio $24 / 8 = 3.00$.

# %%
moment_rows = []
for kv in range(3, 8):
    X_bb = rsm.box_behnken(kv, 3)["X"]
    m4_vals = [float(np.sum(X_bb[:, i] ** 4)) for i in range(kv)]
    m22_vals = [float(np.sum((X_bb[:, i] ** 2) * (X_bb[:, j] ** 2))) for i, j in itertools.combinations(range(kv), 2)]
    m4_u = sorted({round(v, 8) for v in m4_vals})
    m22_u = sorted({round(v, 8) for v in m22_vals})
    is_rot = (len(m4_u) == 1) and (len(m22_u) == 1) and bool(np.isclose(m4_u[0] / m22_u[0], 3.0))
    m22_str = ", ".join(f"{v:.1f}" for v in m22_u)
    moment_rows.append((kv, len(X_bb), m4_u[0], m22_str, m4_u[0] / min(m22_u), is_rot))
    assert is_rot == (kv in (4, 7)), f"Rotatability mismatch at k = {kv}"
    if kv == 6:
        assert m22_u == [8.0, 16.0], f"Expected PBIBD mixed fourth moments [8.0, 16.0] at k=6, got {m22_u}"

table(
    moment_rows,
    ["k", "Runs (n_C=3)", "sum x_i^4", "Unique sum x_i^2 x_j^2", "Max ratio m4/m22", "Rotatable"],
    fmt="%.2f",
)

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Every row of the moment audit confirms our block-counting derivation:
# - For $k = 3, 4, 5$, `Unique sum x_i^2 x_j^2` is a single uniform number `4.0`, while `sum x_i^4` climbs as `8.00`, `12.00`, `16.00`—hitting `Max ratio m4/m22 = 3.00` (`Rotatable = True`) at $k = 4$ (`27` runs).
# - At $k = 6$ (`51` runs), `sum x_i^4 = 24.00` while `Unique sum x_i^2 x_j^2` displays the PBIBD split `8.0, 16.0` ( ratios $24/8 = 3.0$ on 12 pairs and $24/16 = 1.5$ on 3 pairs, so `Rotatable = False` ).
# - At $k = 7$ (`59` runs), the Fano plane restores a single uniform mixed moment `8.0` alongside `24.00`, locking `m4/m22 = 3.00` (`Rotatable = True`).

# %% [markdown]
# ## Exercise 3 — [Extend] Exact-Symmetry VDG Auditor Capturing Vertex Extrema
#
# ### Problem Goal and Engineering Strategy
#
# Standard Variance Dispersion Graph routines estimate $V_{\min}(\rho)$ and $V_{\max}(\rho)$ by sampling random unit directions on $\mathbb{S}^{k-1}$. In $k \ge 3$ dimensions, narrow directional lobes pointing straight down a coordinate axis $(\pm 1, 0, 0)$ or cube corner $(\pm 1, \pm 1, \pm 1)/\sqrt{3}$ occupy tiny solid angles that finite random samples can slightly under-resolve. Our goal is to augment random spherical sampling ( kept separate for unbiased $V_{\mathrm{mean}}(\rho)$ integration ) with all deterministic axis, edge-midpoint, and corner symmetry rays so exact rational SPV extrema on $k = 3$ Box-Behnken at $\rho = \sqrt{3}$ (`20.9375` vs. `32.1875`) and zero-width bands on rotatable designs (`k = 2` CCD and `k = 4` Box-Behnken) are guaranteed to machine precision.
#
# ### Step-by-Step Mathematical Derivation
#
# On any permutation- and sign-symmetric second-order design ( such as $k = 3$ Box-Behnken with $n_C = 3$ ), $\operatorname{SPV}(\rho\mathbf{u})$ on the unit sphere $u_1^2 + u_2^2 + u_3^2 = 1$ reduces by symmetry to a linear function of the quartic directional invariant $S_4(\mathbf{u}) = u_1^4 + u_2^4 + u_3^4 \in [1/3, 1]$:
# - $S_4(\mathbf{u})$ reaches its **minimum** $3(1/\sqrt{3})^4 = 1/3$ along the $8$ cube-corner rays $\mathbf{u} = (\pm 1, \pm 1, \pm 1)/\sqrt{3}$ ( closest in angle to the $12$ edge midpoints of BB(3) ), giving exact minimum $\operatorname{SPV}(\sqrt{3}\mathbf{u}) = 335 / 16 = 20.9375$.
# - $S_4(\mathbf{u})$ reaches its **maximum** $1^4 + 0 + 0 = 1$ along the $6$ coordinate-axis rays $\mathbf{u} = (\pm 1, 0, 0)$ ( farthest from BB(3)'s edge midpoints, since BB places zero runs on the axes outside the origin ), giving exact maximum $\operatorname{SPV}(\sqrt{3}\mathbf{u}) = 515 / 16 = 32.1875$.

# %%
def symmetry_unit_rays(k: int) -> np.ndarray:
    """Return all deterministic axis, edge-midpoint, and hypercube-corner unit vectors in R^k."""
    rays = []
    for i in range(k):
        for s1 in (-1.0, 1.0):
            v = np.zeros(k)
            v[i] = s1
            rays.append(v)
    for i, j in itertools.combinations(range(k), 2):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                v = np.zeros(k)
                v[i], v[j] = s1, s2
                rays.append(v / np.sqrt(2.0))
    for signs in itertools.product((-1.0, 1.0), repeat=k):
        rays.append(np.array(signs, dtype=float) / np.sqrt(float(k)))
    return np.vstack(rays)


def vdg_exact_audit(X: np.ndarray, terms: list[tuple], radii: np.ndarray, n_dir: int = 1500, seed: int = 0) -> dict:
    """Compute spherical VDG using MC rays for unbiased mean and MC + symmetry rays for exact extrema."""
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

t4 = linmod.polynomial_terms(4, 2)
X_bb4 = rsm.box_behnken(4, 3)["X"]
r_grid = np.linspace(0.0, np.sqrt(3.0), 40)
vd3_curve = vdg_exact_audit(X_bb3, t3, r_grid)
vd4_curve = vdg_exact_audit(X_bb4, t4, r_grid)
assert np.max(vd4_curve["max"] - vd4_curve["min"]) < 1e-11, "k=4 Box-Behnken must have zero VDG band width"

print(
    f"BB(k=3) exact SPV on rho = sqrt(3): min = {vd_bb3['min'][-1]:.4f} (335/16 @ corner), "
    f"max = {vd_bb3['max'][-1]:.4f} (515/16 @ axis); BB(k=4) max anisotropy = {np.max(vd4_curve['max'] - vd4_curve['min']):.2e}"
)

fig, axes = figure(1, 2, width=7.8, height=3.4)

ax0 = axes[0]
k5_rows = [r for r in eff_rows if r[0] == 5]
lbls_5 = ["CCD rot\n($N=45$)", "CCD half\n($N=29$)", "CCD face\n($N=45$)", "Box-Behn\n($N=43$)", "Full $3^5$\n($N=243$)"]
vals_5 = [r[3] for r in k5_rows]
bcols = [COLORS["cobalt"], COLORS["crimson"], COLORS["plum"], COLORS["cerulean"], COLORS["muted"]]
ax0.bar(np.arange(len(vals_5)), vals_5, color=bcols, width=0.62)
ax0.axhline(1.0, ls="--", color=COLORS["ink"], lw=1.0)
ax0.set_xticks(np.arange(len(vals_5)))
ax0.set_xticklabels(lbls_5, fontsize=7.5)
ax0.minorticks_off()
ax0.set_ylim(0.0, float(max(vals_5)) * 1.18)
ax0.set_xlabel(r"$k = 5$ candidate design")
ax0.set_ylabel(r"Per-run D-efficiency vs $3^5$")
panel_label(ax0, "(a)", r"$k = 5$ per-run D-efficiency comparison")

ax1 = axes[1]
ax1.fill_between(r_grid, vd3_curve["min"], vd3_curve["max"], color=COLORS["peach"], alpha=0.7, label=r"BB $k=3$ [min, max] band")
ax1.plot(r_grid, vd3_curve["mean"], "--", color=COLORS["crimson"], lw=1.7, label=r"BB $k=3$ mean ($r/\lambda = 2$)")
ax1.plot(r_grid, vd4_curve["mean"], "-", color=COLORS["cobalt"], lw=1.8, label=r"BB $k=4$ rotatable ($r/\lambda = 3$)")
ax1.axvline(np.sqrt(2.0), ls=":", color=COLORS["muted"], lw=1.1, label=r"BB support sphere $\rho = \sqrt{2}$")
ax1.set_xlim(0.0, float(np.sqrt(3.0)))
ax1.set_ylim(3.0, 33.5)
ax1.set_xlabel(r"Coded radial distance $\rho = \|\mathbf{x}\|_2$")
ax1.set_ylabel("Scaled prediction variance SPV")
ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax1, "(b)", r"BB rotatability: $k = 3$ vs $k = 4$")

show_figure(fig, "sol08_bb_efficiency_and_vdg")

# %% [markdown]
# ### Walkthrough of Printed Results and Two-Panel Figure Guide
#
# - **Exact symmetry audit:** On the $\rho = \sqrt{3}$ sphere for $k = 3$ Box-Behnken, our deterministic-plus-MC auditor recovers the exact rational extrema `335 / 16 = 20.9375` along the $(1, 1, 1)$ corner ray and `515 / 16 = 32.1875` along the $(\sqrt{3}, 0, 0)$ axial ray, while confirming machine-zero anisotropy (`< 1e-11`) on the rotatable $k = 4$ Box-Behnken design.
# - **Figure Panel (a) (`sol08_bb_efficiency_and_vdg`, left):** Compares all five $k = 5$ candidates against the dashed $E_D = 1.0$ line of the 243-run $3^5$ factorial. Notice the crimson second bar (`CCD half`, `N = 29`, `E_D = 1.636`): fractionating the $2^5$ cube to $2^{5-1} _{\mathrm{V}}$ saves $214$ runs compared with $3^5$ and $16$ runs compared with the full 45-run CCD while preserving superior per-run information.
# - **Figure Panel (b) (`sol08_bb_efficiency_and_vdg`, right):** Contrasts $k = 3$ Box-Behnken ( dashed crimson with shaded peach band, $r / \lambda = 2$ ) against $k = 4$ Box-Behnken ( solid cobalt line of zero width, $r / \lambda = 3$ ). Inside the $\rho \le \sqrt{2}$ support sphere, $k = 3$ Box-Behnken exhibits almost imperceptible directional spread, fanning out between $20.94$ and $32.19$ only when extrapolated beyond $\rho = \sqrt{2}$ toward $\sqrt{3}$. Notice also that the $k = 4$ curve sits slightly higher vertically than $k = 3$ near $\rho = 0$ simply because $\operatorname{SPV}(\mathbf{0}) = N / n_C$ scales with $N = 27 / 3 = 9.0$ at $k = 4$ versus $15 / 3 = 5.0$ at $k = 3$; adding two more center runs at $k = 4$ ( $n_C = 5, N = 29$ ) lowers its origin SPV cleanly to $5.8$.
