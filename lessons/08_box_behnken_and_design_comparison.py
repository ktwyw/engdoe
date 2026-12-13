# %% [markdown]
# # 08 · Box-Behnken Designs and Second-Order Design Comparison
#
# Central Composite Designs excel when sequential experimentation grows a two-level factorial outward with axial star runs, yet two practical constraints frequently rule them out on industrial equipment. First, a rotatable CCD demands five distinct factor levels ( $-\alpha, -1, 0, +1, +\alpha$ ), which complicates discrete mechanical settings, fixed orifice plates, or pre-blended catalyst lots. Second, both the full $3^k$ factorial and every CCD visit the extreme hypercube vertices $(\pm 1, \pm 1, \dots, \pm 1)$ at Euclidean radius $\sqrt{k}$, where pushing high temperature, high pressure, and long residence time *simultaneously* can coke heterogeneous catalysts, degrade thermally sensitive polymers, trip exothermic runaway interlocks, or extinguish plasma discharges.
#
# Box & Behnken (1960) introduced a family of three-level incomplete-block designs that places every non-center run on edge midpoints ( or $2^3$ sub-cube faces for $k \ge 6$ ), confining all runs to a sphere of radius $\sqrt{2}$ ( or $\sqrt{3}$ for $k \in \{6, 7\}$ ) and avoiding all $2^k$ extreme corners altogether. Choosing wisely among rotatable CCDs, face-centered CCDs, Box-Behnken designs, and $3^k$ factorials requires a fair, run-normalized comparison tool: **Scaled Prediction Variance (SPV)** and Giovannitti-Jensen & Myers (1989) **Variance Dispersion Graphs (VDGs)**.
#
# **Prerequisites:** [Chapter 03](../notebooks/03_blocking_and_confounding.ipynb) (incomplete blocking principles) and [Chapter 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) (Central Composite Designs, rotatability, and the second-order polynomial model).
# **Estimated time:** 70 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Construct** Box-Behnken designs from balanced and partially balanced incomplete block designs paired with $2^2$ ( for $k = 3, 4, 5$ ) and $2^3$ ( for $k = 6, 7$ ) factorials, proving why $k = 4$ and $k = 7$ are exactly rotatable while $k = 3$ is nearly rotatable.
# 2. **Prove** the equiradial origin-variance identity $\operatorname{SPV}(\mathbf{0}) = N / n_C$ and explain why $n_C \ge 1$ is algebraically mandatory for every Box-Behnken design.
# 3. **Implement** Scaled Prediction Variance and spherical Variance Dispersion Graphs from scratch in NumPy to compare directional variance bands across unequally sized designs.
# 4. **Select** second-order designs and center-run counts for corner-constrained chemical reactors and polymer extruders using D-efficiency, G-efficiency, and sequential D-optimal augmentation (`optimal.augment`).
#
# ### Engineering Context
#
# Consider a three-factor catalytic dehydrogenation reactor operating over temperature $u_1 \in [520, 580]\ \mathrm{^\circ C}$, feed space-time $u_2 \in [1.0, 3.0]\ \mathrm{s}$, and hydrogen-to-hydrocarbon dilution ratio $u_3 \in [2.0, 6.0]\ \mathrm{mol/mol}$ ( coded $x_j \in [-1, +1]$ ). Operating at the simultaneous extreme corner $(+1, -1, -1)$ ( maximum temperature $580\ \mathrm{^\circ C}$, minimum space-time, and minimum hydrogen dilution ) causes rapid carbonaceous coking that deactivates the platinum-tin catalyst bed within minutes, whereas varying any *two* factors to $\pm 1$ while holding the third at its midpoint $0$ ( radius $\rho = \sqrt{2} \approx 1.414 < \sqrt{3} \approx 1.732$ ) remains safely inside the non-coking envelope. Conversely, if an engineer specifically needs reliable yield predictions near safe corners of $[-1, +1]^3$, we must quantify how much corner precision a Box-Behnken design sacrifices by never placing runs past $\rho = \sqrt{2}$.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Box-Behnken Incomplete-Block Constructions ( 3 <= k <= 7 )
#
# In coded variables $x_j = (u_j - u_{j,0}) / \Delta u_j \in \{-1, 0, +1\}$, Box & Behnken (1960) combine two-level factorials with balanced incomplete block designs ( BIBDs ) having $k$ treatments arranged in $b$ blocks of size $s \in \{2, 3\}$, where each factor appears in $r$ blocks and each pair of factors co-occurs in $\lambda$ blocks:
#
# 1. **Pairwise two-factor block construction** for $k \in \{3, 4, 5\}$ ( $s = 2, \lambda = 1$ ): Take all $b = \binom{k}{2}$ pairs of factors $(i, j)$ with $1 \le i < j \le k$. For each pair, execute the 4 runs of a full $2^2$ factorial $(x_i, x_j) \in \{-1, +1\}^2$ while holding the remaining $k - 2$ coordinates at $0$, then append $n_C \ge 1$ center runs at $\mathbf{0}$. Every non-center point lies on the sphere $\lVert \mathbf{x} \rVert_2 = \sqrt{1^2 + 1^2} = \sqrt{2}$, using $N = 4\binom{k}{2} + n_C$ runs ( $12 + n_C$ for $k = 3$; $24 + n_C$ for $k = 4$; $40 + n_C$ for $k = 5$ ).
# 2. **Triplet three-factor block constructions** for $k = 6$ and $k = 7$ ( $s = 3$ ): When $k \ge 6$, using $\binom{k}{2}$ pairs becomes inefficient ( $60 + n_C$ runs for $k = 6$ ). Box & Behnken instead replace blocks of size $s = 3$ with 8-run $2^3$ factorials $(\pm 1, \pm 1, \pm 1)$ while holding the remaining $k - 3$ factors at $0$, placing every non-center run on the sphere $\lVert \mathbf{x} \rVert_2 = \sqrt{3}$ ( far inside the cube corner radius $\sqrt{6} \approx 2.45$ or $\sqrt{7} \approx 2.65$ ). For $k = 6$, six partially balanced triples require $48 + n_C$ runs; for $k = 7$, the seven triples of the Fano-plane $\mathrm{BIBD}(7, 3, 1)$ ( $r = 3, \lambda = 1$ ) require only $56 + n_C$ runs for $p = 36$ quadratic parameters.
#
# Checking Box & Hunter's fourth-moment rotatability criterion $\sum_{u=1}^N x_{ui}^4 = 3\sum_{u=1}^N x_{ui}^2 x_{uj}^2$ follows immediately from the block incidence counts $(r, \lambda)$ and sub-factorial size $2^s$:
#
# $$
# \sum_{u=1}^N x_{ui}^4 = r 2^s, \qquad \sum_{u=1}^N x_{ui}^2 x_{uj}^2 = \lambda 2^s \quad (i \neq j) \implies \frac{\sum_{u=1}^N x_{ui}^4}{\sum_{u=1}^N x_{ui}^2 x_{uj}^2} = \frac{r}{\lambda}. \tag{8.1}
# $$
#
# For $k \in \{3, 4, 5\}$, $r = k - 1$ and $\lambda = 1$, so $r / \lambda = k - 1$: the ratio equals $2$ for $k = 3$ ( non-rotatable ), $3$ for $k = 4$ ( *exact rotatability* ), and $4$ for $k = 5$. For $k = 7$ under the Fano-plane $\mathrm{BIBD}(7, 3, 1)$, $r = 3$ and $\lambda = 1$, giving $r / \lambda = 3$ again: the 7-factor Box-Behnken design is *also exactly rotatable* using only three levels per factor.
#
# ### Equiradial Singularity and Exact Origin Prediction Variance
#
# Because every non-center row of a Box-Behnken design has exactly $s$ coordinates at $\pm 1$ and $k - s$ coordinates at $0$, its squared Euclidean norm equals $s$ identically on all $N - n_C$ perimeter rows and $0$ on the $n_C$ center rows:
#
# $$
# \sum_{j=1}^k x_{uj}^2 = \begin{cases} s & u = 1, \dots, N - n_C, \\ 0 & u = N - n_C + 1, \dots, N. \end{cases} \tag{8.2}
# $$
#
# If $n_C = 0$, Equation (8.2) gives $\sum_{j=1}^k \mathbf{x} _j^2 = s\mathbf{1} _N$, making the model matrix $\mathbf{M}$ strictly rank-deficient ( `rsm.box_behnken` raises `ValueError` if `n_center < 1` ). When $n_C \ge 1$, form the contrast column $\mathbf{c} = \mathbf{1} _N - s^{-1}\sum_{j=1}^k \mathbf{x} _j^2$, which equals $0$ on all $N - n_C$ perimeter runs and $+1$ on the $n_C$ center runs. Because $\mathbf{c}$ lies in the column space of $\mathbf{M}$ and has zero support on the perimeter, OLS forces the fitted intercept to equal the pure center-run sample mean, $\hat{\beta} _0 \equiv \bar{y} _C$, with variance $\operatorname{Var}(\hat{\beta} _0) = \sigma^2 / n_C$ completely decoupled from perimeter runs.
#
# ### Scaled Prediction Variance, Variance Dispersion Graphs, and Efficiency Criteria
#
# Comparing a 15-run Box-Behnken design directly against a 20-run CCD or 27-run $3^3$ factorial via raw variance $\mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ would unfairly reward whichever design simply bought more runs. Multiplying by run budget $N$ defines the dimensionless **Scaled Prediction Variance (SPV)**:
#
# $$
# \operatorname{SPV}(\mathbf{x}) = \frac{N}{\sigma^2}\operatorname{Var}[\hat{y}(\mathbf{x})] = N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x}). \tag{8.3}
# $$
#
# By the Kiefer-Wolfowitz General Equivalence Theorem, any design for $p$ parameters on compact region $\mathcal{X}$ satisfies $\max_{\mathbf{x} \in \mathcal{X}} \operatorname{SPV}(\mathbf{x}) \ge p$, motivating G-efficiency $E_G = p / \max_{\mathbf{x} \in \mathcal{X}} \operatorname{SPV}(\mathbf{x}) \in (0, 1]$ alongside per-run relative D-efficiency $E_D(\mathbf{X}, \mathbf{X} _{\mathrm{ref}}) = [\det(\mathbf{M}^\top \mathbf{M} / N) / \det(\mathbf{M} _{\mathrm{ref}}^\top \mathbf{M} _{\mathrm{ref}} / N_{\mathrm{ref}})]^{1/p}$.
#
# To inspect how $\operatorname{SPV}(\mathbf{x})$ varies across both radius $\rho = \lVert \mathbf{x} \rVert_2$ and direction $\mathbf{u} \in \mathbb{S}^{k-1}$, Giovannitti-Jensen & Myers (1989) plot the minimum, spherical average, and maximum SPV on concentric spheres of radius $\rho$:
#
# $$
# V_{\min}(\rho) = \min_{\lVert \mathbf{u} \rVert_2 = 1} \operatorname{SPV}(\rho\mathbf{u}), \quad V_{\mathrm{mean}}(\rho) = \int_{\mathbb{S}^{k-1}} \operatorname{SPV}(\rho\mathbf{u}) d\mu(\mathbf{u}), \quad V_{\max}(\rho) = \max_{\lVert \mathbf{u} \rVert_2 = 1} \operatorname{SPV}(\rho\mathbf{u}). \tag{8.4}
# $$
#
# On a rotatable design, $V_{\min}(\rho) \equiv V_{\mathrm{mean}}(\rho) \equiv V_{\max}(\rho)$ collapses to a single curve; the vertical band width $V_{\max}(\rho) - V_{\min}(\rho)$ measures directional anisotropy directly.
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $k, p, N, n_C$ | Factor count, second-order term count $(k+1)(k+2)/2$, total runs, center runs | Positive integers ( $n_C \ge 1$ ) |
# | $b, s, r, \lambda$ | Incomplete-block count, active factors per block, replications, pair co-occurrences | Combinatorial integers |
# | $\rho, \mathbf{u}$ | Coded radial distance $\lVert \mathbf{x} \rVert_2$ and unit direction vector $\mathbf{x} / \rho$ | Dimensionless; $\mathbf{u} \in \mathbb{S}^{k-1}$ |
# | $\operatorname{SPV}(\mathbf{x})$ | Scaled prediction variance $N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ | Dimensionless ( per-run variance units ) |
# | $V_{\min}, V_{\mathrm{mean}}, V_{\max}$ | Spherical minimum, mean, and maximum SPV at radius $\rho$ | Dimensionless VDG profiles |
# | $E_D, E_G$ | Relative per-run D-efficiency and Kiefer-Wolfowitz G-efficiency | Dimensionless ratios in $(0, 1]$ or $(0, \infty)$ |
#
# ### Worked Arithmetic Example: Origin SPV and Fourth-Moment Ratios
#
# Applying Equations (8.1)–(8.3) by hand to $k = 3$ and $k = 4$ Box-Behnken designs:
#
# - **Origin SPV for three-factor Box-Behnken:** With $12$ edge-midpoint runs on $\rho = \sqrt{2}$ and $n_C = 3$ center runs ( $N = 15$ ), $\hat{\beta} _0 = \bar{y} _C$ gives $\operatorname{Var}[\hat{y}(\mathbf{0})] = \sigma^2 / 3$, so $\operatorname{SPV}(\mathbf{0}) = N / n_C = 15 / 3 = 5.000$. Cutting to a single center run ( $n_C = 1, N = 13$ ) jumps $\operatorname{SPV}(\mathbf{0})$ to $13 / 1 = 13.000$, making the center of the operating box $2.6\times$ noisier per run than with $n_C = 3$.
# - **Rotatability check:** For $k = 3$ ( $s = 2, r = 2, \lambda = 1$ ), $\sum x_{u1}^4 = 2 \times 4 = 8$ while $3\sum x_{u1}^2 x_{u2}^2 = 3 \times (1 \times 4) = 12 \neq 8$, failing rotatability slightly. For $k = 4$ ( $s = 2, r = 3, \lambda = 1$ ), $\sum x_{u1}^4 = 3 \times 4 = 12 = 3 \times 4$, achieving exact rotatability in $24 + 3 = 27$ runs using only levels $\{-1, 0, +1\}$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We build the pairwise $2^2$ Box-Behnken generator, Scaled Prediction Variance evaluator, and spherical Monte Carlo Variance Dispersion Graph sampler in pure NumPy, verifying exact agreement with `rsm.box_behnken`, `rsm.prediction_variance`, `rsm.variance_dispersion`, our exact $\operatorname{SPV}(\mathbf{0}) = N / n_C$ theorem, and exact rotatability for $k \in \{4, 7\}$.

# %%
import itertools
from engdoe import factorial as fa, linmod, optimal, rsm


def box_behnken_pairs_scratch(k: int, n_center: int = 3) -> np.ndarray:
    """Construct k in {3, 4, 5} Box-Behnken design from 2^2 blocks on all factor pairs."""
    rows = []
    for i, j in itertools.combinations(range(k), 2):
        for a in (-1.0, 1.0):
            for b in (-1.0, 1.0):
                row = np.zeros(k, dtype=float)
                row[i], row[j] = a, b
                rows.append(row)
    return np.vstack([rows, np.zeros((n_center, k), dtype=float)])


def spv_and_vdg_scratch(X: np.ndarray, terms: list[tuple], radii: np.ndarray, n_dir: int = 1000, seed: int = 0) -> dict:
    """Compute spherical min/mean/max Scaled Prediction Variance from scratch."""
    M = linmod.polynomial_matrix(X, terms)
    XtX_inv = np.linalg.inv(M.T @ M)
    U = R(seed).standard_normal((n_dir, X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    n_runs = len(M)
    v_min, v_mean, v_max = [], [], []
    for rho in radii:
        Mp = linmod.polynomial_matrix(U * float(rho), terms)
        spv = n_runs * np.sum((Mp @ XtX_inv) * Mp, axis=1)
        v_min.append(float(spv.min()))
        v_mean.append(float(spv.mean()))
        v_max.append(float(spv.max()))
    return {"min": np.array(v_min), "mean": np.array(v_mean), "max": np.array(v_max)}


terms3 = linmod.polynomial_terms(3, 2)
X_bb3_s = box_behnken_pairs_scratch(3, n_center=3)
assert np.array_equal(X_bb3_s, rsm.box_behnken(3, 3)["X"]), "From-scratch BB(3) must match rsm.box_behnken(3, 3)"

# 1. Verify exact equiradial origin SPV(0) = N / n_C across n_C in {1, 3, 5}
for nc_val in (1, 3, 5):
    X_tmp = rsm.box_behnken(3, nc_val)["X"]
    spv0 = rsm.prediction_variance(X_tmp, terms3, np.zeros((1, 3)))[0]
    assert np.isclose(spv0, len(X_tmp) / nc_val, atol=1e-12), f"Expected SPV(0) = N/n_C, got {spv0}"

# 2. Verify from-scratch VDG matches rsm.variance_dispersion identically under matching RNG seed
radii_chk = np.array([0.0, 0.75, np.sqrt(2.0)])
vd_s = spv_and_vdg_scratch(X_bb3_s, terms3, radii_chk, n_dir=1000, seed=9)
vd_p = rsm.variance_dispersion(X_bb3_s, terms3, radii_chk, n_dir=1000, rng=R(9))
assert np.allclose(vd_s["min"], vd_p["min"], atol=1e-12) and np.allclose(vd_s["max"], vd_p["max"], atol=1e-12)

# 3. Verify fourth-moment rotatability classification across k = 3, 4, 5, 6, 7 Box-Behnken designs
rot_flags = {k_v: rsm.is_rotatable(rsm.box_behnken(k_v, 3)["X"], linmod.polynomial_terms(k_v, 2)) for k_v in range(3, 8)}
assert rot_flags == {3: False, 4: True, 5: False, 6: False, 7: True}, f"Unexpected BB rotatability map: {rot_flags}"

# Compare four k = 3 second-order designs on identical benchmark metrics
designs_3 = {
    "CCD rotatable (n_C=6)": rsm.central_composite(3, "rotatable", 6)["X"],
    "CCD face-centered (n_C=3)": rsm.central_composite(3, "face", 3)["X"],
    "Box-Behnken (n_C=3)": X_bb3_s,
    "Full 3^3 factorial": fa.full_factorial(3, [3, 3, 3]).astype(float) - 1.0,
}
ref_33 = designs_3["Full 3^3 factorial"]
comp_rows = []
probe_3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
for nm, Xd in designs_3.items():
    pv = rsm.prediction_variance(Xd, terms3, probe_3)
    max_r = float(np.max(np.linalg.norm(Xd, axis=1)))
    comp_rows.append((nm, len(Xd), optimal.d_efficiency(Xd, terms3, ref_33), pv[0], pv[1], pv[3], max_r))

table(
    comp_rows,
    ["k = 3 Design", "Runs N", "D-eff vs 3^3", "SPV(0)", "SPV(face)", "SPV(corner)", "Max ||x||_2"],
    fmt="%.3f",
)

# %% [markdown]
# > **Numerical Watch-Outs:**
# > 1. **Corner extrapolation penalty in Box-Behnken designs:** Observe the `SPV(corner)` column above: at $(1, 1, 1)$ ( radius $\sqrt{3} \approx 1.732$ ), Box-Behnken SPV surges to $20.94$, more than $50\%$ above both the face-centered CCD value ( $13.51$ ) and the rotatable CCD value ( $13.40$ ), because every Box-Behnken run sits inside the $\rho = \sqrt{2} \approx 1.414$ sphere. Never deploy a Box-Behnken design if corner predictions inside $[-1, +1]^k$ are required; deploy it when corners are physically infeasible or hazardous.
# > 2. **Reference normalization in `optimal.d_efficiency`:** Calling `optimal.d_efficiency(X, terms)` with `reference=None` normalizes against unit determinant $\det(\mathbf{M}^\top \mathbf{M} / N) = 1$, which is attainable only by orthogonal $\pm 1$ first-order/interaction models because pure-quadratic moments on $[-1, +1]^k$ are strictly less than unity. Always pass a common second-order reference design ( such as `ref_33` ) or compare `d_efficiency` ratios across candidate designs on the same domain.
# > 3. **High-dimensional Monte Carlo VDG extrema:** In $k \ge 5$ dimensions, uniform random vectors on $\mathbb{S}^{k-1}$ concentrate away from sparse coordinate axes $( \pm 1, 0, \dots, 0 )$. When auditing exact directional extrema on larger designs in $k \ge 5$ factors, supplement random directions with deterministic axis, edge-midpoint, and corner unit vectors.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Spatial Corner Avoidance and Variance Dispersion Graphs ( k = 3 )
#
# Figure 1 juxtaposes the physical operating geometry of the $k = 3$ catalytic dehydrogenation designs ( projected onto the $(u_1, u_2)$ temperature–space-time plane alongside the $\rho = \sqrt{2}$ Box-Behnken safety boundary ) with the Giovannitti-Jensen & Myers Variance Dispersion Graph across $\rho \in [0, 1.75]$.

# %%
radii_vdg = np.linspace(0.0, 1.75, 36)
vdg_curves = {nm: rsm.variance_dispersion(Xd, terms3, radii_vdg, n_dir=2500, rng=R(21)) for nm, Xd in designs_3.items()}

fig, axes = figure(1, 2, width=7.6, height=3.4)

# Panel (a): Operating envelope projection in natural temperature [deg C] and space-time [s] at u3 = 0 / +-1
ax0 = axes[0]
th = np.linspace(0.0, 2.0 * np.pi, 200)
# Shade corners outside ||x||_2 = sqrt(2) inside [-1, 1]^2 (which already violate rho > sqrt(2) even at x3 = +-1)
u1_box = np.array([520, 580, 580, 520, 520], dtype=float)
u2_box = np.array([1.0, 1.0, 3.0, 3.0, 1.0], dtype=float)
ax0.fill([500, 600, 600, 500], [0.3, 0.3, 3.7, 3.7], color=COLORS["peach"], alpha=0.38, label="Corner coking zone (rho > sqrt(2))")
ax0.fill(550.0 + 30.0 * np.sqrt(2.0) * np.cos(th), 2.0 + 1.0 * np.sqrt(2.0) * np.sin(th), color="white", zorder=2)
ax0.plot(550.0 + 30.0 * np.sqrt(2.0) * np.cos(th), 2.0 + 1.0 * np.sqrt(2.0) * np.sin(th), "--", color=COLORS["plum"], lw=1.3, zorder=3, label="BB sphere (rho = 1.414)")
ax0.plot(u1_box, u2_box, ":", color=COLORS["muted"], lw=1.1, zorder=3)

bb_u1 = 550.0 + 30.0 * X_bb3_s[:, 0]
bb_u2 = 2.0 + 1.0 * X_bb3_s[:, 1]
ccd_rot = designs_3["CCD rotatable (n_C=6)"]
cc_u1 = 550.0 + 30.0 * ccd_rot[:, 0]
cc_u2 = 2.0 + 1.0 * ccd_rot[:, 1]

ax0.scatter(cc_u1[:8], cc_u2[:8], marker="s", facecolors="none", edgecolors=COLORS["crimson"], s=48, lw=1.3, zorder=4, label="CCD corners (rho = 1.732)")
ax0.scatter(cc_u1[8:12], cc_u2[8:12], marker="D", color=COLORS["carmine"], s=32, zorder=5, label="CCD stars (+-1.682)")
ax0.scatter(bb_u1, bb_u2, marker="o", color=COLORS["cobalt"], s=32, zorder=6, label="Box-Behnken nodes")
ax0.set_xlim(496.0, 604.0)
ax0.set_ylim(0.22, 3.78)
panel_label(ax0, "(a)", "Dehydrogenation safe sphere vs CCD")
ax0.set_xlabel("Reactor temperature u1 [deg C]")
ax0.set_ylabel("Feed space-time u2 [s]")
ax0.legend(loc="lower left", fontsize=6.9)

# Panel (b): Variance Dispersion Graph for k = 3 second-order designs
ax1 = axes[1]
style_specs = [
    ("CCD rotatable (n_C=6)", COLORS["cobalt"], "-", None),
    ("Box-Behnken (n_C=3)", COLORS["crimson"], "--", COLORS["peach"]),
    ("CCD face-centered (n_C=3)", COLORS["plum"], "-.", COLORS["ice"]),
    ("Full 3^3 factorial", COLORS["cerulean"], ":", None),
]
for nm, col, ls_val, fill_col in style_specs:
    vd = vdg_curves[nm]
    short_lbl = nm.split(" (")[0]
    ax1.plot(vd["radius"], vd["mean"], ls=ls_val, color=col, lw=1.7, label=short_lbl)
    if fill_col is not None:
        ax1.fill_between(vd["radius"], vd["min"], vd["max"], color=fill_col, alpha=0.55)

ax1.axvline(np.sqrt(2.0), ls=":", color=COLORS["muted"], lw=1.0)
ax1.axhline(10.0, ls=":", color=COLORS["ink"], lw=0.8, alpha=0.5)
ax1.set_xlim(0.0, 1.75)
ax1.set_ylim(2.0, 32.0)
panel_label(ax1, "(b)", "Variance dispersion graph (k = 3)")
ax1.set_xlabel("Coded radial distance rho = ||x||_2 [-]")
ax1.set_ylabel("Scaled prediction variance SPV [-]")
ax1.legend(loc="upper left", fontsize=7.2)

show_figure(fig, "ch08_geometry_and_vdg")

# %% [markdown]
# ### Center-Run Uniform Precision, Dimension Scaling ( k = 3..7 ), and Sequential Augmentation
#
# Next we examine three operational design decisions: (1) how many center runs $n_C$ flatten the SPV profile across the design interior, (2) how run counts and per-run D-efficiency scale from $k = 3$ to $k = 5$ ( and $k = 6, 7$ for Box-Behnken versus fractional/full CCDs ), and (3) how sequential coordinate-exchange augmentation (`optimal.augment`) grows a $2^2 + 3$ center design into a 4-point star when curvature appears.

# %%
# 1. Sequential augmentation of 2^2 + 3 center runs with 4 D-optimal runs on [-1.414, 1.414]^2
X_stage1 = np.vstack([fa.full_factorial(2).astype(float), np.zeros((3, 2))])
terms2 = linmod.polynomial_terms(2, 2)
assert np.linalg.matrix_rank(linmod.polynomial_matrix(X_stage1, terms2)) == 5, "2^2 + center has rank 5 < 6"

aug_res = optimal.augment(X_stage1, terms2, n_new=4, bounds=[(-1.0, 1.0)] * 2, levels=11, n_starts=8, rng=R(4))
assert np.linalg.matrix_rank(linmod.polynomial_matrix(aug_res["X"], terms2)) == 6
d_eff_aug_vs_face = optimal.d_efficiency(aug_res["X"], terms2, rsm.central_composite(2, "face", 3)["X"])
assert d_eff_aug_vs_face > 0.98, f"D-optimal 4-run augmentation on [-1,1]^2 should recover face-CCD efficiency, got {d_eff_aug_vs_face:.4f}"

# 2. Dimension scaling k = 3, 4, 5, 6, 7 run counts and D-efficiencies
scale_rows = []
for kv in (3, 4, 5, 6, 7):
    tk = linmod.polynomial_terms(kv, 2)
    X_bb_k = rsm.box_behnken(kv, 3)["X"]
    X_ccd_k = rsm.central_composite(kv, "face", 3)["X"]
    n_3k = 3**kv
    deff_ratio = optimal.d_efficiency(X_bb_k, tk, X_ccd_k)
    scale_rows.append((kv, len(tk), len(X_bb_k), len(X_ccd_k), n_3k, deff_ratio))

table(
    scale_rows,
    ["Factors k", "Terms p", "Box-Behnken N", "Full face-CCD N", "Full 3^k N", "D-eff (BB vs face-CCD)"],
    fmt="%.3f",
)

# Figure 2: (a) Center-run precision profiles on BB(3); (b) Run count scaling across k = 3..7
rho_in = np.linspace(0.0, 1.45, 32)
nc_choices = [1, 2, 3, 5]
cols_nc = palette(len(nc_choices))

fig, axes = figure(1, 2, width=7.6, height=3.4)

ax0 = axes[0]
for nc_v, col in zip(nc_choices, cols_nc):
    X_nc = rsm.box_behnken(3, nc_v)["X"]
    vd_nc = rsm.variance_dispersion(X_nc, terms3, rho_in, n_dir=1500, rng=R(33))
    ax0.plot(rho_in, vd_nc["mean"], lw=1.7, color=col, label=f"n_C = {nc_v} (N = {len(X_nc)}, SPV(0) = {len(X_nc)/nc_v:.1f})")
ax0.set_xlim(0.0, 1.45)
ax0.set_ylim(2.5, 14.5)
panel_label(ax0, "(a)", "Center-run precision on Box-Behnken")
ax0.set_xlabel("Coded radial distance rho = ||x||_2 [-]")
ax0.set_ylabel("Mean scaled prediction variance [-]")
ax0.legend(loc="upper right", fontsize=7.3)

ax1 = axes[1]
ks = np.array([r[0] for r in scale_rows])
p_arr = np.array([r[1] for r in scale_rows])
n_bb = np.array([r[2] for r in scale_rows])
n_ccd = np.array([r[3] for r in scale_rows])
n_3k_arr = np.array([r[4] for r in scale_rows])

ax1.semilogy(ks, n_3k_arr, "^--", color=COLORS["muted"], lw=1.4, label="Full 3^k factorial")
ax1.semilogy(ks, n_ccd, "s-", color=COLORS["crimson"], lw=1.7, label="Full 2^k + 2k + 3 CCD")
ax1.semilogy(ks, n_bb, "o-", color=COLORS["cobalt"], lw=1.8, label="Box-Behnken (n_C = 3)")
ax1.semilogy(ks, p_arr, ":", color=COLORS["plum"], lw=1.4, label="Parameters p = (k+1)(k+2)/2")
ax1.set_xticks(ks)
ax1.minorticks_off()
panel_label(ax1, "(b)", "Second-order run growth (k = 3..7)")
ax1.set_xlabel("Number of process factors k [-]")
ax1.set_ylabel("Total experimental runs N [log scale]")
ax1.legend(loc="upper left", fontsize=7.3)

show_figure(fig, "ch08_center_runs_and_scaling")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch08_geometry_and_vdg`, left, reactor operating-envelope schematic):**
#   Projected onto temperature $u_1\ [\mathrm{^\circ C}]$ and space-time $u_2\ [\mathrm{s}]$, every Box-Behnken run ( cobalt circles ) sits on or inside the dashed plum safety boundary $\lVert \mathbf{x} \rVert_2 = \sqrt{2}$, avoiding both the shaded peach coking corners $(\pm 1, \pm 1, \pm 1)$ at $\rho = \sqrt{3}$ visited by CCD factorial points ( open crimson squares ) and the extreme $\pm 1.682$ axial excursions ( carmine diamonds ).
# - **Figure 1b (`ch08_geometry_and_vdg`, right, Variance Dispersion Graph):**
#   The rotatable CCD ( solid cobalt ) traces a single zero-width curve because $V_{\min}(\rho) = V_{\max}(\rho)$ at every radius. Box-Behnken ( dashed crimson with peach directional band ) achieves lower SPV per run than the rotatable CCD across the inner sphere $\rho \le 1.15$, then widens and rises sharply past its support sphere $\rho = \sqrt{2}$ ( vertical dotted marker ). The face-centered CCD ( dash-dot plum with pale ice band ) starts lower at $\rho = 1.0$ along axes and holds bounded variance at cube corners $\rho = \sqrt{3}$, at the cost of broad directional anisotropy.
# - **Figure 2a (`ch08_center_runs_and_scaling`, left, center-run sensitivity):**
#   With a single center run ( $n_C = 1$ ), $\operatorname{SPV}(\mathbf{0}) = 13.0$ makes prediction worst right at the nominal plant setpoint $\mathbf{x} = \mathbf{0}$. Increasing to $n_C = 3$ drops $\operatorname{SPV}(\mathbf{0})$ to $5.0$ and flattens mean SPV between $5.0$ and $6.2$ out to $\rho = 1.1$; increasing further to $n_C = 5$ improves origin SPV modestly to $3.4$ while raising boundary SPV because $N$ increases from $15$ to $17$ without adding perimeter leverage.
# - **Figure 2b (`ch08_center_runs_and_scaling`, right, combinatorial scaling):**
#   On a logarithmic run-count axis, the $3^k$ factorial reaches $2187$ runs at $k = 7$ and unfractionated $2^k$ CCDs reach $145$ runs, whereas the triplet $2^3$ block Box-Behnken design requires only $59$ runs ( comfortably above the saturation floor $p = 36$ ). Note that in practice CCDs for $k \ge 5$ also fractionate their factorial core ( e.g. $2^{5-1} _{\mathrm{V}}$ or $2^{6-1} _{\mathrm{VI}}$ ) to stay competitive in run count.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Extrapolating Box-Behnken to cube corners** | Optimum drifts into a safe corner $(+1, +1, +1)$ outside the $\rho = \sqrt{2}$ design sphere | Predicted stationary point has $\lVert \hat{\mathbf{x}} _s \rVert_2 > \sqrt{2}$ and $\operatorname{SPV}(\hat{\mathbf{x}} _s) > 20$ | Choose a face-centered CCD upfront if corners are feasible and of interest, or augment the BB design with targeted corner runs |
# | **Using Box-Behnken in sequential two-stage work** | Engineer already ran a $2^3 + 3$ factorial screen and starts a fresh 15-run BB from scratch | $11$ previous corner/center runs are wasted because BB shares zero corner points with $2^k$ | Augment an existing $2^k + n_C$ factorial into a CCD by adding only the $2k$ axial runs |
# | **Single center run** | Equiradial support isolates $\hat{\beta} _0 = y_C$ on one observation | $\operatorname{SPV}(\mathbf{0}) = N$ and zero pure-error degrees of freedom ( $df_{\mathrm{PE}} = 0$ ) | Always allocate $n_C = 3$ to $5$ center replicates in Box-Behnken and equiradial CCDs |
# | **Comparing raw unscaled variance across run sizes** | Larger $N$ artificially lowers $(\mathbf{M}^\top \mathbf{M})^{-1}$ without measuring per-run efficiency | Multiply by $N$ to inspect $\operatorname{SPV}(\mathbf{x})$ alongside total budget constraint | Compare designs via $\operatorname{SPV}(\mathbf{x})$ and per-run D-efficiency, then divide by desired actual $N$ |
#
# ### Key Takeaways
#
# - Box-Behnken designs require only three levels $\{-1, 0, +1\}$, avoid all extreme corners by confining runs to $\rho = \sqrt{2}$ ( $k \le 5$ ) or $\rho = \sqrt{3}$ ( $k \in \{6, 7\}$ ), and achieve exact rotatability at $k = 4$ and $k = 7$.
# - Every Box-Behnken design is equiradial on its perimeter, yielding $\hat{\beta} _0 = \bar{y} _C$ and $\operatorname{SPV}(\mathbf{0}) = N / n_C$ ( requiring $n_C \ge 1$ for full rank and $n_C \in \{3, 4, 5\}$ for uniform precision and pure error ).
# - Variance Dispersion Graphs reveal both radial precision and directional anisotropy $V_{\max}(\rho) - V_{\min}(\rho)$: prefer rotatable CCDs for spherical exploration, face-centered CCDs for strict cuboidal boxes including corners, and Box-Behnken designs when simultaneous multi-factor extremes are hazardous.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does no Box-Behnken design exist for k = 2 factors?</strong></summary>
#
# For $k = 2$, there is only $\binom{2}{2} = 1$ pair of factors, so placing a $2^2$ factorial on that single pair plus center runs simply reproduces the $2^2 + n_C$ design: all four perimeter points are the corners $(\pm 1, \pm 1)$, where $x_1^2 = x_2^2 = 1$ identically, leaving $\beta_{11}$ and $\beta_{22}$ completely inseparable ( rank $5 < 6$ ). Separating pure quadratics in $k = 2$ requires either axial runs ( CCD ) or edge midpoints ( the 9-run $3^2$ factorial ).
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: An engineer has already completed an 11-run 2^3 + 3 center-point campaign that flagged strong curvature, and simultaneous corners (+-1, +-1, +-1) caused no catalyst coking. Should they run a Box-Behnken design next?</strong></summary>
#
# No. Because the $8$ cube corners and $3$ center runs are already paid for and safe, running only $2k = 6$ axial star runs ( plus $2$ to $3$ center runs in the second block to remove block drift ) completes a full 20-run CCD for half the cost of starting an independent 15-run Box-Behnken design on edge midpoints. Box-Behnken is a *single-stage* second-order design for known curved regions with unsafe corners.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: Why does adding excessive center runs (e.g., n_C = 12 on a 12-point k = 3 Box-Behnken perimeter) eventually degrade SPV near the boundary rho = 1.2?</strong></summary>
#
# Center runs have $\mathbf{x} = \mathbf{0}$, so they contribute zero information to linear slopes $\hat{\beta} _j$, interactions $\hat{\beta} _{ij}$, or curvature differences $\hat{\beta} _{ii} - \hat{\beta} _{jj}$. Increasing $n_C$ from $3$ to $12$ leaves the perimeter variance $\operatorname{Var}[\hat{y}(\mathbf{x}) - \hat{y}(\mathbf{0})]$ unchanged while increasing total run count $N$ from $15$ to $24$, inflating per-run $\operatorname{SPV}(\mathbf{x}) = N \operatorname{Var}[\hat{y}(\mathbf{x})]/\sigma^2$ near the boundary by roughly $24 / 15 = 1.6\times$.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Compute the per-run relative D-efficiency (`optimal.d_efficiency(X, terms, ref)`) of the rotatable CCD ( $n_C = 3$ ), face-centered CCD ( $n_C = 3$ ), and Box-Behnken design ( $n_C = 3$ ) against the full $3^k$ factorial reference for $k = 4$ and $k = 5$, and add a fourth candidate for $k = 5$: the half-fraction rotatable CCD built by passing `fraction=fr.design(5, 1, ["E=ABCD"])["X"]` to `rsm.central_composite(5, "rotatable", 3, fraction=...)` ( $N = 29$ vs $45$ for full CCD and $243$ for $3^5$ ). Assert that at $k = 5$ the 29-run half-fraction CCD achieves higher per-run D-efficiency relative to $3^5$ than the 243-run $3^5$ itself ( $E_D > 1.0$ ).
# 2. **[Diagnose]** Compute the exact fourth moments $\sum_{u=1}^N x_{u1}^4$ and $\sum_{u=1}^N x_{u1}^2 x_{u2}^2$ across all five Box-Behnken dimensions $k \in \{3, 4, 5, 6, 7\}$ ( with $n_C = 3$ ). Assert that the ratio $(\sum x_{u1}^4) / (\sum x_{u1}^2 x_{u2}^2)$ equals $3.0$ if and only if $k \in \{4, 7\}$, and verify for $k = 6$ why `rsm.box_behnken(6, 3)` has two distinct mixed fourth moments ( $\lambda \in \{1, 2\} \implies \sum x_{ui}^2 x_{uj}^2 \in \{8, 16\}$ across pairs ) because a partially balanced incomplete block design is used.
# 3. **[Extend]** Implement a deterministic-plus-spherical VDG auditor `vdg_exact_audit(X, terms, radii, n_dir=1500, seed=0)` that unions $n_{\mathrm{dir}}$ random unit vectors on $\mathbb{S}^{k-1}$ with all $2k$ axis unit vectors, all $2\binom{k}{2}$ edge-midpoint unit vectors, and all $2^k$ corner unit vectors so exact directional SPV extrema on cuboidal designs are guaranteed to be captured. Assert that on the $k = 2$ rotatable CCD ( $n_C = 5$ ), $V_{\max}(\rho) - V_{\min}(\rho) < 10^{-12}$ at every $\rho \in [0, 1.5]$, whereas on the $k = 3$ Box-Behnken design ( $n_C = 3$ ) on the sphere $\rho = \sqrt{3}$, $V_{\min}(\sqrt{3}) = 335 / 16 = 20.9375$ occurs along the cube-corner direction $( \pm 1, \pm 1, \pm 1 ) / \sqrt{3}$ while $V_{\max}(\sqrt{3}) = 515 / 16 = 32.1875$ occurs along the coordinate axis $( \pm\sqrt{3}, 0, 0 )$.
#
# Full derivations, verification asserts, and comparative figures appear in the [Worked Solutions](../solutions/08_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., & Behnken, D. W. (1960). Some new three level designs for the study of quantitative variables. *Technometrics*, 2(4), 455–475.
# - Giovannitti-Jensen, A., & Myers, R. H. (1989). Graphical assessment of the prediction capability of response surface designs. *Technometrics*, 31(2), 159–171.
# - Kiefer, J., & Wolfowitz, J. (1960). The equivalence of two extremum problems. *Canadian Journal of Mathematics*, 12, 363–366.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapter 8). Wiley.
