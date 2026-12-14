# %% [markdown]
# # 08 · Box-Behnken Designs and Second-Order Design Comparison
#
# Central Composite Designs ( Chapter 07 ) are the natural choice whenever sequential climbing leads an existing two-level factorial into a curved summit region and axial star runs can be appended outward. In single-stage industrial experiments, however, two practical hardware constraints frequently rule out a standard CCD:
#
# 1. **Discrete three-level hardware:** A rotatable CCD requires *five* distinct factor levels ( $-\alpha, -1, 0, +1, +\alpha$ ), which can be awkward or expensive when levels correspond to machined extruder die inserts, fixed orifice plates, discrete gear ratios, or pre-formulated catalyst batches.
# 2. **Hazardous simultaneous corners:** Even a three-level face-centered CCD ( $\alpha = 1$ ) or a full $3^k$ factorial visits all $2^k$ extreme vertices $(\pm 1, \pm 1, \dots, \pm 1)$ of the operating hypercube at Euclidean radius $\rho = \sqrt{k}$. Pushing maximum temperature, maximum residence time, and minimum diluent concentration *all at the exact same time* routinely cokes heterogeneous catalysts, thermally degrades polymer melts, trips exothermic safety interlocks, or stalls plasma discharges—even though each individual factor can safely reach $\pm 1$ when at least one companion factor sits at its nominal midpoint $0$.
#
# Box & Behnken (1960) solved both constraints by inventing a family of **three-level incomplete-block designs** that places every non-center run on the *edge midpoints* of the cube ( or on $2^3$ sub-cube faces for $k \in \{6, 7\}$ ). Every factor uses only three levels $\{-1, 0, +1\}$, every simultaneous corner $(\pm 1, \dots, \pm 1)$ is completely avoided, and run counts stay remarkably compact ( $15$ runs for $k = 3$ vs. $27$ for $3^3$; $59$ runs for $k = 7$ vs. $2187$ for $3^7$ ).
#
# Once an engineer has rotatable CCDs, face-centered CCDs, Box-Behnken designs, and $3^k$ grids in the toolbox, how should they compare a 15-run design fairly against a 20-run or 27-run design? Comparing raw prediction variances $\operatorname{Var}[\hat{y}(\mathbf{x})]$ is misleading because buying more runs automatically lowers variance even for a poor geometric layout. In this chapter we build the two universal, run-normalized yardsticks of response-surface design theory: **Scaled Prediction Variance ( SPV )** and Giovannitti-Jensen & Myers (1989) *Variance Dispersion Graphs ( VDGs )*.
#
# **Prerequisites:** [Chapter 03](../notebooks/03_blocking_and_confounding.ipynb) ( blocking principles ) and [Chapter 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb) ( Central Composite Designs, rotatability, and the second-order polynomial model ).
# **Estimated time:** 85 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Construct** Box-Behnken designs visually from cube edge midpoints ( $k = 3$ ) and generally from balanced or partially balanced incomplete block designs paired with $2^2$ ( $k = 3, 4, 5$ ) and $2^3$ ( $k = 6, 7$ ) sub-factorials, proving why $k = 4$ and $k = 7$ achieve exact rotatability.
# 2. **Prove** the equiradial intercept decoupling identity $\hat{\beta} _0 = \bar{y} _C$ and exact origin variance $\operatorname{SPV}(\mathbf{0}) = N / n_C$, explaining why $n_C \ge 1$ is algebraically mandatory for every Box-Behnken design.
# 3. **Implement** Scaled Prediction Variance and spherical Variance Dispersion Graphs from scratch in NumPy, interpreting $\operatorname{SPV}(\mathbf{x})$ physically in terms of equivalent direct replicates $N / \operatorname{SPV}(\mathbf{x})$.
# 4. **Select** second-order designs and center-run allocations for corner-constrained reactors and sequential campaigns using VDGs, relative per-run D-efficiency, Kiefer-Wolfowitz G-efficiency, and sequential D-optimal augmentation (`optimal.augment`).
#
# ### Engineering Context
#
# Consider a three-factor catalytic propane-dehydrogenation reactor operating across bed temperature $u_1 \in [520, 580]\ \mathrm{^\circ C}$, feed space-time $u_2 \in [1.0, 3.0]\ \mathrm{s}$, and hydrogen-to-hydrocarbon dilution ratio $u_3 \in [2.0, 6.0]\ \mathrm{mol/mol}$, coded to $x_j \in [-1, +1]$ around nominal setpoint $(550\ \mathrm{^\circ C}, 2.0\ \mathrm{s}, 4.0\ \mathrm{mol/mol})$. Pushing the reactor to the simultaneous extreme corner $(+1, +1, -1)$ —maximum temperature $580\ \mathrm{^\circ C}$, longest residence space-time $3.0\ \mathrm{s}$, and minimum $\mathrm{H} _2$ dilution $2.0\ \mathrm{mol/mol}$ ( coded radius $\rho = \sqrt{1^2 + 1^2 + (-1)^2} = \sqrt{3} \approx 1.732$ )—triggers rapid carbonaceous coking that fouls the platinum-tin catalyst within minutes. By contrast, pushing any *two* variables to $\pm 1$ while holding the third variable at its midpoint $0$ ( coded radius $\rho = \sqrt{1^2 + 1^2 + 0^2} = \sqrt{2} \approx 1.414$ ) stays safely inside the non-coking envelope. Conversely, if a different process *does* permit safe operation at the cube corners $(\pm 1, \pm 1, \pm 1)$, we must quantify the exact corner extrapolation penalty a Box-Behnken design pays for never placing runs beyond $\rho = \sqrt{2}$.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Visual Anatomy of the $k = 3$ Box-Behnken Cube Before General BIBD Notation
#
# Before writing general combinatorial block symbols, picture a standard wireframe cube $[-1, +1]^3$. A cube has $8$ corner vertices $(\pm 1, \pm 1, \pm 1)$, $6$ face centers $(\pm 1, 0, 0)$, and **twelve edges**. Where do the midpoints of those $12$ edges sit? Each edge midpoint fixes one coordinate at $0$ and varies the other two coordinates across the four $(\pm 1, \pm 1)$ corners of a $2^2$ square:
#
# | Edge-midpoint group | $x_1$ ( Temp ) | $x_2$ ( Space-time ) | $x_3$ ( $\mathrm{H} _2$ ratio ) | Run count | 3D Euclidean radius $\rho = \sqrt{x_1^2 + x_2^2 + x_3^2}$ |
# | :--- | :---: | :---: | :---: | :---: | :---: |
# | **Group 1** ( vary $x_1, x_2$, fix $x_3 = 0$ ) | $\pm 1$ | $\pm 1$ | $0$ | $4$ runs | $\sqrt{1 + 1 + 0} = \sqrt{2} \approx 1.414$ |
# | **Group 2** ( vary $x_1, x_3$, fix $x_2 = 0$ ) | $\pm 1$ | $0$ | $\pm 1$ | $4$ runs | $\sqrt{1 + 0 + 1} = \sqrt{2} \approx 1.414$ |
# | **Group 3** ( vary $x_2, x_3$, fix $x_1 = 0$ ) | $0$ | $\pm 1$ | $\pm 1$ | $4$ runs | $\sqrt{0 + 1 + 1} = \sqrt{2} \approx 1.414$ |
# | **Group 4** ( center replicates ) | $0$ | $0$ | $0$ | $n_C = 3$ runs | $\sqrt{0 + 0 + 0} = 0.000$ |
#
# Inspect that 15-run table ( for $p = 10$ second-order parameters ):
# 1. **Strictly three levels:** Every column contains only $-1$, $0$, and $+1$.
# 2. **Complete corner avoidance:** No row ever has three $\pm 1$ entries simultaneously; all $8$ hazardous corners at $\rho = \sqrt{3} \approx 1.732$ are bypassed.
# 3. **Spherical perimeter:** Every single one of the $12$ non-center runs sits at the exact same 3D distance $\rho = \sqrt{2}$ from the origin—a geometric property called an *equiradial perimeter*.
# 4. **Clean second-order identifiability:** Every factor $x_j$ is active at $\pm 1$ in two groups ( $8$ runs ) and held at $0$ in one group plus the center ( $7$ runs ), separating all three pure quadratics $x_1^2, x_2^2, x_3^2$, while every pair $(x_i, x_j)$ runs a full orthogonal $2^2$ factorial together in its dedicated group to estimate $\beta_{ij}$ cleanly.
#
# ### General Incomplete-Block Constructions Across $3 \le k \le 7$ and Rotatability
#
# Box & Behnken (1960) generalized this 3-factor edge-midpoint idea to higher dimensions by pairing two-level sub-factorials $2^s$ ( $s \in \{2, 3\}$ ) with **balanced incomplete block designs ( BIBDs )** ( and one partially balanced design at $k = 6$ ). Suppose $k$ factors are arranged into $b$ blocks, each containing $s$ active factors, such that each factor is active in $r$ blocks and each pair of factors is active *together* in $\lambda$ blocks:
#
# 1. **Pairwise two-factor blocks** for $k \in \{3, 4, 5\}$ ( $s = 2, \lambda = 1$ ): Form all $b = \binom{k}{2}$ pairs of factors $(i, j)$. In each block, run the $2^2 = 4$ combinations of $(x_i, x_j) \in \{-1, +1\}^2$ while holding the remaining $k - 2$ factors at $0$, then append $n_C \ge 1$ center runs. Every perimeter run sits on the sphere $\rho = \sqrt{2}$, requiring $N = 4\binom{k}{2} + n_C$ runs: $12 + n_C$ ( $k = 3$ ), $24 + n_C$ ( $k = 4$ ), and $40 + n_C$ ( $k = 5$ ). Here each factor pairs with the other $k - 1$ factors once, so $r = k - 1$ and $\lambda = 1$.
# 2. **Triplet three-factor blocks** for $k \in \{6, 7\}$ ( $s = 3$ ): For $k \ge 6$, running all $\binom{k}{2}$ pairs would demand $60 + n_C$ runs at $k = 6$ and $84 + n_C$ runs at $k = 7$. Box & Behnken instead activate $s = 3$ factors at a time in 8-run $2^3$ blocks $(\pm 1, \pm 1, \pm 1)$ while holding the remaining $k - 3$ factors at $0$, placing all perimeter points on the sphere $\rho = \sqrt{3} \approx 1.732$ ( still well inside the hypercube corner radius $\sqrt{6} \approx 2.449$ or $\sqrt{7} \approx 2.646$ ). At $k = 6$, six partially balanced triples require $48 + n_C$ runs ( $r = 3$, $\lambda \in \{1, 2\}$ ); at $k = 7$, the seven triples of the projective Fano-plane $\mathrm{BIBD}(7, 3, 1)$ ( $r = 3, \lambda = 1$ ) require just $56 + n_C$ runs to fit $p = 36$ quadratic terms.
#
# Applying Chapter 07's fourth-moment rotatability test $\sum x_{ui}^4 = 3\sum x_{ui}^2 x_{uj}^2$ takes one line of counting: factor $i$ equals $\pm 1$ in $r$ blocks of $2^s$ runs ( contributing $1^4 = 1$ per run ), while pair $(i, j)$ co-occurs at $(\pm 1, \pm 1)$ in $\lambda$ blocks of $2^s$ runs:
#
# $$
# \sum_{u=1}^N x_{ui}^4 = r 2^s, \qquad \sum_{u=1}^N x_{ui}^2 x_{uj}^2 = \lambda 2^s \quad (i \neq j) \implies \frac{\sum_{u=1}^N x_{ui}^4}{\sum_{u=1}^N x_{ui}^2 x_{uj}^2} = \frac{r}{\lambda}. \tag{8.1}
# $$
#
# Check $r / \lambda$ across dimensions:
# - For $k \in \{3, 4, 5\}$, $r / \lambda = k - 1$: the ratio is $2$ at $k = 3$ ( nearly rotatable ), $3$ at $k = 4$ (**exact rotatability** in $24 + n_C$ runs using only three levels ), and $4$ at $k = 5$.
# - For $k = 7$ under the Fano-plane $\mathrm{BIBD}(7, 3, 1)$, $r = 3$ and $\lambda = 1$, giving $r / \lambda = 3$ again: **the 7-factor Box-Behnken design is also exactly rotatable**.
#
# ### Equiradial Singularity and Exact Origin Variance $\operatorname{SPV}(\mathbf{0}) = N / n_C$
#
# Because every perimeter row of a Box-Behnken design sets exactly $s$ coordinates to $\pm 1$ and the remaining $k - s$ coordinates to $0$, summing the $k$ pure-quadratic columns across any row gives an exact step function:
#
# $$
# \sum_{j=1}^k x_{uj}^2 = \begin{cases} s & u = 1, \dots, N - n_C \quad (\text{all perimeter runs}), \\ 0 & u = N - n_C + 1, \dots, N \quad (\text{center runs}). \end{cases} \tag{8.2}
# $$
#
# Equation (8.2) has two immediate consequences that every self-learner should appreciate:
#
# 1. **Zero center runs is strictly singular** ( $n_C = 0$ ): If $n_C = 0$, then $\sum_{j=1}^k \mathbf{x} _j^2 = s\mathbf{1} _N$ on every row, making the intercept column an exact linear combination of the pure-quadratic columns ( `rsm.box_behnken` raises `ValueError` whenever `n_center < 1` ).
# 2. **The intercept depends exclusively on the center runs:** When $n_C \ge 1$, form the linear combination of model columns $\mathbf{c} = \mathbf{1} _N - \frac{1}{s}\sum_{j=1}^k \mathbf{x} _j^2$. By Equation (8.2), vector $\mathbf{c}$ equals $0$ on all $N - n_C$ perimeter runs and $+1$ on the $n_C$ center runs. Because $\mathbf{c}$ lies in the column space of $\mathbf{M}$, the normal equations $\mathbf{M}^\top(\mathbf{y} - \mathbf{M}\hat{\boldsymbol{\beta}}) = \mathbf{0}$ force $\mathbf{c}^\top(\mathbf{y} - \mathbf{M}\hat{\boldsymbol{\beta}}) = 0 \implies \sum_{m=1}^{n_C}(y_{C,m} - \hat{\beta} _0) = 0$. Therefore, $\hat{\beta} _0 \equiv \bar{y} _C$ *holds identically*, with exact origin prediction variance $\operatorname{Var}[\hat{y}(\mathbf{0})] = \operatorname{Var}(\bar{y} _C) = \sigma^2 / n_C$. None of the $12$, $24$, or $56$ perimeter runs contribute a single bit of precision right at the origin $\mathbf{x} = \mathbf{0}$ —which is why running $n_C = 1$ leaves a huge variance spike in the middle of your operating map, whereas $n_C = 3$ to $5$ flattens it cleanly.
#
# ### Physical Meaning of Scaled Prediction Variance ( SPV ), Efficiency, and VDGs
#
# Suppose Design A uses $N = 15$ runs and achieves prediction variance $0.333 \sigma^2$ at a target point $\mathbf{x}$, while Design B uses $N = 27$ runs and achieves $0.259 \sigma^2$. Raw variance favors Design B simply because Design B spent $80\%$ more batches. Multiplying raw variance by total run budget $N$ ( and dividing out process noise $\sigma^2$ ) defines the dimensionless **Scaled Prediction Variance ( SPV )**:
#
# $$
# \operatorname{SPV}(\mathbf{x}) = \frac{N}{\sigma^2}\operatorname{Var}[\hat{y}(\mathbf{x})] = N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x}). \tag{8.3}
# $$
#
# **How to interpret Scaled Prediction Variance experimentally:** Rearrange Equation (8.3) into the form of a sample-mean variance:
#
# $$
# \operatorname{Var}[\hat{y}(\mathbf{x})] = \frac{\sigma^2}{N / \operatorname{SPV}(\mathbf{x})}.
# $$
#
# Read that denominator $n_{\mathrm{eff}}(\mathbf{x}) = N / \operatorname{SPV}(\mathbf{x})$ physically: if a 15-run design has $\operatorname{SPV}(\mathbf{x}) = 5.0$, then its fitted surface predicts $\hat{y}(\mathbf{x})$ with the **exact same precision** as running $15 / 5.0 = 3$ direct replicate batches right at $\mathbf{x}$. Conversely, if $\operatorname{SPV}(\mathbf{x})$ climbs to $15.0$, precision degrades to a single noisy run ( $15 / 15.0 = 1$ ), and if extrapolation drives $\operatorname{SPV}(\mathbf{x})$ to $30.0$, the prediction is *twice as noisy* as a single raw measurement.
#
# Two global scalar benchmarks accompany $\operatorname{SPV}(\mathbf{x})$:
# - **Kiefer-Wolfowitz bound and G-efficiency:** By the Kiefer & Wolfowitz (1960) General Equivalence Theorem, for *any* `N`-run design fitting $p$ parameters over a compact domain $\mathcal{X}$, the worst-case SPV over $\mathcal{X}$ can never be smaller than $p$: $\max_{\mathbf{x} \in \mathcal{X}} \operatorname{SPV}(\mathbf{x}) \ge p$ ( since the average of $\operatorname{SPV}(\mathbf{x} _u) = N h_{uu}$ across the $N$ design runs themselves equals $\frac{1}{N}\sum_{u=1}^N N h_{uu} = p$ ). Thus $E_G = p / \max_{\mathbf{x} \in \mathcal{X}} \operatorname{SPV}(\mathbf{x}) \in (0, 1]$ measures worst-case minimax prediction efficiency, and the horizontal line $\operatorname{SPV} = p$ serves as a natural reference benchmark on any SPV plot.
# - **Relative per-run D-efficiency:** Comparing normalized information determinants per run against a common reference design $\mathbf{X} _{\mathrm{ref}}$ gives $E_D(\mathbf{X}, \mathbf{X} _{\mathrm{ref}}) = [\det(\mathbf{M}^\top \mathbf{M} / N) / \det(\mathbf{M} _{\mathrm{ref}}^\top \mathbf{M} _{\mathrm{ref}} / N_{\mathrm{ref}})]^{1/p}$, where raising to $1/p$ puts the determinant ratio back onto a per-parameter, per-run scale.
#
# Finally, to see at a glance how $\operatorname{SPV}(\mathbf{x})$ behaves across *every* radius $\rho = \lVert \mathbf{x} \rVert_2$ and *every* compass direction $\mathbf{u} \in \mathbb{S}^{k-1}$, Giovannitti-Jensen & Myers (1989) plot the spherical minimum, spherical mean, and spherical maximum of SPV as three curves versus $\rho$ —a **Variance Dispersion Graph ( VDG )**:
#
# $$
# V_{\min}(\rho) = \min_{\lVert \mathbf{u} \rVert_2 = 1} \operatorname{SPV}(\rho\mathbf{u}), \quad V_{\mathrm{mean}}(\rho) = \int_{\mathbb{S}^{k-1}} \operatorname{SPV}(\rho\mathbf{u}) d\mu(\mathbf{u}), \quad V_{\max}(\rho) = \max_{\lVert \mathbf{u} \rVert_2 = 1} \operatorname{SPV}(\rho\mathbf{u}). \tag{8.4}
# $$
#
# On a rotatable design, $\operatorname{SPV}(\rho\mathbf{u})$ does not depend on $\mathbf{u}$, so $V_{\min}(\rho) = V_{\mathrm{mean}}(\rho) = V_{\max}(\rho)$ collapses onto a single razor-thin curve; on a non-rotatable design, the shaded vertical band $V_{\max}(\rho) - V_{\min}(\rho)$ reveals directional anisotropy immediately.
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
# | $E_D, E_G$ | Relative per-run D-efficiency and Kiefer-Wolfowitz G-efficiency | Dimensionless ratios |
#
# ### Worked Arithmetic Example: Origin SPV and Fourth-Moment Ratios
#
# Checking Equations (8.1)–(8.3) by hand before running code:
# - **Origin SPV for three-factor Box-Behnken:** With $12$ edge-midpoint runs on $\rho = \sqrt{2}$ and $n_C = 3$ center runs ( $N = 15$ ), $\hat{\beta} _0 = \bar{y} _C$ gives $\operatorname{Var}[\hat{y}(\mathbf{0})] = \sigma^2 / 3$, so $\operatorname{SPV}(\mathbf{0}) = N / n_C = 15 / 3 = 5.000$. Cutting center runs to $n_C = 1$ ( $N = 13$ ) inflates $\operatorname{SPV}(\mathbf{0})$ to $13 / 1 = 13.000$ —making predictions right at the nominal plant setpoint $2.6\times$ less efficient per run.
# - **Fourth-moment rotatability:** At $k = 3$ ( $s = 2, r = 2, \lambda = 1$ ), $\sum x_{u1}^4 = 2 \times 4 = 8$ whereas $3\sum x_{u1}^2 x_{u2}^2 = 3 \times (1 \times 4) = 12 \neq 8$, missing exact rotatability modestly ( ratio $2$ vs. $3$ ). At $k = 4$ ( $s = 2, r = 3, \lambda = 1$ ), $\sum x_{u1}^4 = 3 \times 4 = 12 = 3 \times 4$, achieving exact spherical rotatability in $24 + 3 = 27$ three-level runs.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Let us implement the pairwise $2^2$ Box-Behnken generator and spherical Monte Carlo VDG evaluator in pure NumPy, assert machine-precision agreement with `rsm.box_behnken`, `rsm.prediction_variance`, and `rsm.variance_dispersion`, verify our exact $\operatorname{SPV}(\mathbf{0}) = N / n_C$ theorem and $\{3, 4, 5, 6, 7\}$ rotatability classification, and benchmark all four $k = 3$ second-order design families side by side.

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
# ### Column-by-Column Walkthrough of the Four-Design Comparison Table Above
#
# Reading that four-row benchmark table answers almost every practical $k = 3$ design-selection question:
#
# - **Why does `CCD rotatable (n_C=6)` achieve `D-eff vs 3^3 = 1.393`** ( $139.3\% > 100\%$ )? Beginners often assume relative efficiency cannot exceed $1.000$. Remember that every design in this table is evaluated in the *same* coded coordinates where $[-1, +1]^3$ defines the reference $3^3$ cube. Because the rotatable CCD places its 6 axial star points at $\pm 1.682$ *outside* $[-1, +1]^3$, those wider lever arms increase second moments ( $8 + 2(1.682^2) = 13.66$ vs. $18/27 \times 20 = 13.33$ ) and fourth moments ( $8 + 2(1.682^4) = 24.0$ ), raising $(\det(\mathbf{M}^\top \mathbf{M}/N))^{1/10}$ by $39.3\%$ per run relative to $3^3$. Among designs strictly restricted to the $[-1, +1]^3$ cube, `CCD face-centered` achieves `0.934` ( $93.4\%$ of $3^3$'s per-run D-efficiency in $17$ runs instead of $27$ ) and `Box-Behnken` achieves `0.829` in just $15$ runs.
# - **`SPV(0)` vs. `SPV(face)`** ( center $(0, 0, 0)$ vs. face $(1, 0, 0)$ at $\rho = 1.0$ ): Notice how `Full 3^3 factorial` has `SPV(0) = 7.000` ( equivalent to $27 / 7 = 3.86$ replicates ) because only 1 of its 27 runs sits at $(0, 0, 0)$, whereas `Box-Behnken (n_C=3)` achieves `SPV(0) = 15 / 3 = 5.000` and beats the face-centered CCD on the cube faces (`5.938` vs. `8.763`).
# - **`SPV(corner)` vs. `Max ||x||_2`** ( corner $(1, 1, 1)$ at $\rho = 1.732$ ): Here is the engineering trade-off in one number. Because `Box-Behnken` stops at `Max ||x||_2 = 1.414` ( $\sqrt{2}$ ), predicting out at the unsampled corner $(1, 1, 1)$ is an *extrapolation* that drives `SPV(corner)` up to `20.937` ( over $50\%$ higher than `13.395`–`13.750` on the three corner-supported designs ).
#
# > **Numerical Watch-Outs:**
# > 1. **Match the design to the corner physics:** Never pick Box-Behnken if your optimum might sit in a safe cube corner $(+1, +1, +1)$ where `SPV = 20.94`; pick `CCD face-centered`. Conversely, when $(+1, +1, -1)$ cokes the catalyst, `Max ||x||_2 = 1.414` is precisely what keeps all 15 Box-Behnken batches safe.
# > 2. **Always supply a second-order `reference` to `optimal.d_efficiency`:** Calling `optimal.d_efficiency(X, terms)` with `reference=None` benchmarks $\det(\mathbf{M}^\top \mathbf{M} / N)^{1/p}$ against $1.0$, which is achievable only by two-level first-order models because $x_j^2 \in [0, 1]$ has centered variance strictly below $1$ on $[-1, +1]^k$. Always pass a common second-order reference design ( such as `ref_33` or a face-centered CCD ) on the same coded domain.
# > 3. **Supplement random VDG spheres with symmetry rays in five or more factors:** In $k \ge 5$ dimensions, random Gaussian unit vectors concentrate near the equator away from sparse coordinate axes $(\pm 1, 0, \dots, 0)$. Adding deterministic axis, edge-midpoint, and corner unit vectors ( Exercise 3 ) guarantees exact $V_{\min}(\rho)$ and $V_{\max}(\rho)$ envelopes.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### True 3D Spherical Geometry ( Meridional Cross-Section ) and Variance Dispersion Graphs
#
# A subtle visual trap occurs if you naively project 3D points $(x_1, x_2, x_3)$ directly onto a flat $(x_1, x_2)$ square by ignoring $x_3$: in a flat 2D projection, a 3D cube corner $(+1, +1, +1)$ whose true 3D radius is $\rho_{\mathrm{3D}} = \sqrt{3} \approx 1.732$ lands at 2D coordinates $(+1, +1)$, making it appear to sit *right on top of* the 2D circle of radius $\sqrt{2}$ alongside the safe Box-Behnken midpoint $(+1, +1, 0)$.
#
# To preserve **exact, foreshortening-free 3D distances** on a 2D page, Panel (a) of Figure 1 plots the *meridional cross-section* $(r_{12}, x_3)$, where the horizontal coordinate $r_{12} = \sqrt{x_1^2 + x_2^2}$ is the combined coded temperature–space-time excursion and the vertical coordinate $x_3$ is coded $\mathrm{H} _2$ dilution. Because $r_{12}^2 + x_3^2 = x_1^2 + x_2^2 + x_3^2 = \rho_{\mathrm{3D}}^2$, *Euclidean distance from the origin on Panel (a) equals exact 3D radius* $\rho_{\mathrm{3D}}$: every Box-Behnken edge midpoint lies strictly on the dashed plum $\rho_{\mathrm{3D}} = \sqrt{2}$ safety arc, whereas every CCD corner ( at $(r_{12} = \sqrt{2}, x_3 = \pm 1) \implies \rho_{\mathrm{3D}} = \sqrt{3}$ ) and every CCD axial star ( at $\rho_{\mathrm{3D}} = 1.682$ ) sits visibly outside in the shaded peach coking zone. Panel (b) pairs this geometry directly with the $k = 3$ Variance Dispersion Graph across $\rho \in [0, 1.75]$.

# %%
radii_vdg = np.linspace(0.0, 1.75, 36)
vdg_curves = {nm: rsm.variance_dispersion(Xd, terms3, radii_vdg, n_dir=2500, rng=R(21)) for nm, Xd in designs_3.items()}

fig, axes = figure(1, 2, width=7.8, height=3.6)

# Panel (a): Exact foreshortening-free 3D meridional cross-section (r_12 = sqrt(x1^2 + x2^2) vs x3)
ax0 = axes[0]
phi = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 200)
ax0.fill([0.0, 3.85, 3.85, 0.0], [-1.95, -1.95, 1.95, 1.95], color=COLORS["peach"], alpha=0.38, label=r"Coking zone ($\rho > \sqrt{2}$)")
ax0.fill(np.r_[0.0, np.sqrt(2.0) * np.cos(phi), 0.0], np.r_[-np.sqrt(2.0), np.sqrt(2.0) * np.sin(phi), np.sqrt(2.0)], color="white", zorder=2)
ax0.plot(np.sqrt(2.0) * np.cos(phi), np.sqrt(2.0) * np.sin(phi), "--", color=COLORS["plum"], lw=1.4, zorder=3, label=r"BB safe sphere ($\rho = \sqrt{2}$)")
ax0.plot(np.sqrt(3.0) * np.cos(phi), np.sqrt(3.0) * np.sin(phi), ":", color=COLORS["muted"], lw=1.0, zorder=3)

ccd_rot = designs_3["CCD rotatable (n_C=6)"]
r12_bb = np.hypot(X_bb3_s[:, 0], X_bb3_s[:, 1])
r12_cc = np.hypot(ccd_rot[:, 0], ccd_rot[:, 1])

ax0.scatter(
    r12_cc[:8],
    ccd_rot[:8, 2],
    marker="s",
    facecolors="none",
    edgecolors=COLORS["crimson"],
    s=52,
    lw=1.4,
    zorder=5,
    label=r"CCD corners ($\rho = \sqrt{3}$)",
)
ax0.scatter(
    r12_cc[8:14],
    ccd_rot[8:14, 2],
    marker="D",
    color=COLORS["carmine"],
    s=34,
    zorder=5,
    label=r"CCD stars ($\alpha = 1.682$)",
)
ax0.scatter(
    r12_bb,
    X_bb3_s[:, 2],
    marker="o",
    color=COLORS["cobalt"],
    s=34,
    zorder=6,
    label=r"BB mid-edges & center",
)
ax0.set_xlim(-0.14, 3.72)
ax0.set_ylim(-1.88, 1.88)
ax0.set_aspect("equal")
panel_label(ax0, "(a)", "Exact 3D radial cross-section")
ax0.set_xlabel(r"In-plane radius $r_{12} = \sqrt{x_1^2 + x_2^2}$")
ax0.set_ylabel(r"Coded $\mathrm{H}_2$ dilution $x_3$")
ax0.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc")

# Panel (b): Variance Dispersion Graph for k = 3 second-order designs
ax1 = axes[1]
style_specs = [
    ("CCD rotatable (n_C=6)", COLORS["cobalt"], "-", None, "CCD rotatable"),
    ("Box-Behnken (n_C=3)", COLORS["crimson"], "--", COLORS["peach"], "Box-Behnken"),
    ("CCD face-centered (n_C=3)", COLORS["plum"], "-.", COLORS["ice"], "CCD face-centered"),
    ("Full 3^3 factorial", COLORS["cerulean"], ":", None, r"Full $3^3$ factorial"),
]
for nm, col, ls_val, fill_col, lbl_clean in style_specs:
    vd = vdg_curves[nm]
    ax1.plot(vd["radius"], vd["mean"], ls=ls_val, color=col, lw=1.7, label=lbl_clean)
    if fill_col is not None:
        ax1.fill_between(vd["radius"], vd["min"], vd["max"], color=fill_col, alpha=0.55)

ax1.axvline(np.sqrt(2.0), ls=":", color=COLORS["muted"], lw=1.1)
ax1.annotate(
    r"BB sphere $\rho = \sqrt{2}$",
    xy=(float(np.sqrt(2.0)), 29.2),
    xytext=(-5, 0),
    textcoords="offset points",
    ha="right",
    fontsize=7.0,
    color=COLORS["muted"],
)
ax1.axhline(10.0, ls=":", color=COLORS["ink"], lw=0.9, alpha=0.6)
ax1.annotate(
    r"K-W bound $p = 10$",
    xy=(0.04, 10.4),
    fontsize=7.0,
    color=COLORS["ink"],
)
ax1.set_xlim(0.0, 1.75)
ax1.set_ylim(2.0, 32.5)
panel_label(ax1, "(b)", r"Variance dispersion graph ($k = 3$)")
ax1.set_xlabel(r"Coded radial distance $\rho = \|\mathbf{x}\|_2$")
ax1.set_ylabel("Scaled prediction variance SPV")
ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch08_geometry_and_vdg")

# %% [markdown]
# ### Center-Run Uniform Precision, Dimension Scaling ( $k = 3 \dots 7$ ), and Sequential D-Optimal Augmentation
#
# Next we quantify three operational planning decisions:
# 1. **Sequential augmentation (`optimal.augment`):** What if you already ran a 7-run $2^2 + 3$ center design ( rank $5 < 6$ for a 6-term quadratic model ) inside strict cuboidal walls $[-1, +1]^2$ where $\pm 1.414$ stars are illegal? Coordinate-exchange D-optimal augmentation selects the 4 face midpoints $(\pm 1, 0)$ and $(0, \pm 1)$ automatically, recovering the face-centered CCD without wasting a single Stage-1 run.
# 2. **Center-run budget** ( $n_C \in \{1, 2, 3, 5\}$ ): How many center runs flatten $\operatorname{SPV}(\rho)$ across the interior of a $k = 3$ Box-Behnken design?
# 3. **Dimension scaling** ( $k = 3$ to $7$ ): How fast do run counts grow for Box-Behnken designs compared with unfractionated face-centered CCDs and $3^k$ grids?

# %%
# 1. Sequential augmentation of 2^2 + 3 center runs with 4 D-optimal runs on [-1, 1]^2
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

fig, axes = figure(1, 2, width=7.8, height=3.5)

ax0 = axes[0]
for nc_v, col in zip(nc_choices, cols_nc):
    X_nc = rsm.box_behnken(3, nc_v)["X"]
    vd_nc = rsm.variance_dispersion(X_nc, terms3, rho_in, n_dir=1500, rng=R(33))
    ax0.plot(
        rho_in,
        vd_nc["mean"],
        lw=1.7,
        color=col,
        label=rf"$n_C = {nc_v}$ ($N = {len(X_nc)}, \mathrm{{SPV}}(\mathbf{{0}}) = {len(X_nc)/nc_v:.1f}$)",
    )
ax0.set_xlim(0.0, 1.45)
ax0.set_ylim(2.5, 14.8)
panel_label(ax0, "(a)", "Center-run precision on Box-Behnken")
ax0.set_xlabel(r"Coded radial distance $\rho = \|\mathbf{x}\|_2$")
ax0.set_ylabel("Mean scaled prediction variance")
ax0.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

ax1 = axes[1]
ks = np.array([r[0] for r in scale_rows])
p_arr = np.array([r[1] for r in scale_rows])
n_bb = np.array([r[2] for r in scale_rows])
n_ccd = np.array([r[3] for r in scale_rows])
n_3k_arr = np.array([r[4] for r in scale_rows])

ax1.semilogy(ks, n_3k_arr, "^--", color=COLORS["muted"], lw=1.4, label=r"Full $3^k$ factorial")
ax1.semilogy(ks, n_ccd, "s-", color=COLORS["crimson"], lw=1.7, label=r"Full $2^k + 2k + 3$ CCD")
ax1.semilogy(ks, n_bb, "o-", color=COLORS["cobalt"], lw=1.8, label=r"Box-Behnken ($n_C = 3$)")
ax1.semilogy(ks, p_arr, ":", color=COLORS["plum"], lw=1.4, label=r"Parameters $p = (k+1)(k+2)/2$")
ax1.set_xticks(ks)
ax1.minorticks_off()
panel_label(ax1, "(b)", r"Second-order run growth ($k = 3 \dots 7$)")
ax1.set_xlabel(r"Number of process factors $k$")
ax1.set_ylabel(r"Total experimental runs $N$ (log scale)")
ax1.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch08_center_runs_and_scaling")

# %% [markdown]
# **Walkthrough of the dimension-scaling table above:** Follow how run counts and `D-eff (BB vs face-CCD)` evolve from $k = 3$ to $k = 7$. At $k = 3$ and $k = 4$, Box-Behnken uses $15$ and $27$ runs ( matching or slightly undercutting the 17-run and 27-run full face-centered CCD ). By $k = 6$ and $k = 7$, switching from pairwise $2^2$ blocks to triplet $2^3$ blocks keeps Box-Behnken at $51$ and $59$ runs ( comfortably above $p = 28$ and $p = 36$ ), whereas an unfractionated $2^k$ CCD climbs to $79$ and $145$ runs. Why is `D-eff (BB vs face-CCD)` around $0.40$ to $0.60$ for $k \ge 4$? Because a `k`-dimensional hypercube's corners sit at radius $\sqrt{k}$ ( $\sqrt{7} = 2.65$ at $k = 7$ ) while Box-Behnken stays tucked safely inside radius $\sqrt{2} = 1.41$ or $\sqrt{3} = 1.73$: smaller lever arms reduce global determinant volume over $[-1, +1]^k$ in exchange for never exposing equipment to multi-factor corner extremes. *(In Exercise 1, you will also verify how replacing the full $2^5$ cube with a $2^{5-1} _{\mathrm{V}}$ half-fraction trims the $k = 5$ CCD from $45$ down to $29$ runs.)*
#
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch08_geometry_and_vdg`, left, foreshortening-free 3D meridional cross-section):**
#   Plotting $r_{12} = \sqrt{x_1^2 + x_2^2}$ horizontally against $x_3$ vertically makes distance from $(0, 0)$ equal exact 3D Euclidean radius $\rho_{\mathrm{3D}}$. All $12$ Box-Behnken edge midpoints ( cobalt circles at $(\sqrt{2}, 0)$ and $(1, \pm 1)$ ) lie right on the dashed plum safety semicircle $\rho = \sqrt{2}$, and the $3$ center replicates sit at $(0, 0)$. By contrast, all $8$ CCD cube corners ( open crimson squares at $(\sqrt{2}, \pm 1)$ on the outer dotted $\rho = \sqrt{3}$ arc ) and all $6$ rotatable CCD stars ( carmine diamonds at $(1.682, 0)$ and $(0, \pm 1.682)$ ) protrude into the shaded peach coking region $\rho > \sqrt{2}$.
# - **Figure 1b (`ch08_geometry_and_vdg`, right, three-factor Variance Dispersion Graph):**
#   The rotatable CCD ( solid cobalt ) traces a single zero-width curve because $V_{\min}(\rho) \equiv V_{\max}(\rho)$ at every radius, hovering well below the Kiefer-Wolfowitz minimax reference line $p = 10$ across the entire interior $\rho \le 1.5$. Box-Behnken ( dashed crimson with narrow peach anisotropy band ) achieves competitive, nearly isotropic precision inside $\rho \le 1.15$, crosses $p = 10$ near $\rho = 1.35$, and fans out sharply once extrapolated past its support sphere $\rho = \sqrt{2}$ ( vertical dotted line ). The face-centered CCD ( dash-dot plum with wide pale-ice band ) exhibits large directional spread—staying low toward its supported cube corners while rising rapidly along unsupported axial rays past $\rho = 1.0$.
# - **Figure 2a (`ch08_center_runs_and_scaling`, left, center-run sensitivity on three-factor Box-Behnken):**
#   Allocating only $n_C = 1$ center run creates an upside-down precision bowl where $\operatorname{SPV}(\mathbf{0}) = 13.0$ is *worse* at the nominal operating center than anywhere out to $\rho = 1.3$. Increasing to $n_C = 3$ drops $\operatorname{SPV}(\mathbf{0})$ to $5.0$ and holds mean SPV nearly flat between $5.0$ and $6.2$ across $\rho \in [0, 1.1]$ (**uniform precision**). Pushing further to $n_C = 5$ lowers origin SPV slightly to $17 / 5 = 3.4$, at the cost of nudging perimeter SPV upward because $N$ grows from $15$ to $17$ without adding outer lever arms.
# - **Figure 2b (`ch08_center_runs_and_scaling`, right, combinatorial run growth across three to seven factors):**
#   On a logarithmic run axis, the $3^k$ lattice explodes to $2187$ runs at $k = 7$ and unfractionated $2^k$ CCDs reach $145$ runs, whereas the triplet-block Box-Behnken family tracks just above the minimum parameter floor $p = (k+1)(k+2)/2$ ( $59$ runs vs. $p = 36$ at $k = 7$ ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Extrapolating Box-Behnken into cube corners** | Fitted optimum drifts toward a corner $(+1, +1, +1)$ outside the $\rho = \sqrt{2}$ support sphere | Stationary point has $\lVert \hat{\mathbf{x}} _s \rVert_2 > \sqrt{2}$ and $\operatorname{SPV}(\hat{\mathbf{x}} _s) > 20$ | Use a face-centered CCD upfront if corners are safe, or augment BB sequentially with $2$ to $4$ safe corner confirmation runs |
# | **Deploying Box-Behnken after a two-level factorial** | Engineer already paid for an 11-run $2^3 + 3$ screen and starts a fresh 15-run BB on edge midpoints | Zero corner points overlap between $2^k$ and BB, stranding prior runs | Augment an existing $2^k + n_C$ factorial into a CCD by adding only the $2k$ axial star runs ( or `optimal.augment` ) |
# | **Allocating only a single center run** | Equiradial perimeter isolates $\hat{\beta} _0 \equiv y_C$ onto one batch ( $n_C = 1$ ) | $\operatorname{SPV}(\mathbf{0}) = N$ and zero pure-error degrees of freedom ( $df_{\mathrm{PE}} = 0$ ) | Always budget $n_C = 3$ to $5$ center replicates in Box-Behnken and rotatable CCD campaigns |
# | **Comparing raw unscaled variance across run sizes** | Larger $N$ shrinks $(\mathbf{M}^\top \mathbf{M})^{-1}$ trivially without measuring geometric efficiency per batch | Multiply by $N$ to inspect $\operatorname{SPV}(\mathbf{x})$ and per-run $E_D$ | Select geometry via VDGs and per-run efficiency first, then divide by target $N$ to meet precision specs |
#
# ### Key Takeaways
#
# - Box-Behnken designs require strictly three levels $\{-1, 0, +1\}$, bypass all $2^k$ extreme corners by confining runs to $\rho = \sqrt{2}$ ( $k \le 5$ ) or $\rho = \sqrt{3}$ ( $k \in \{6, 7\}$ ), and achieve exact spherical rotatability at $k = 4$ and $k = 7$.
# - Every Box-Behnken design is equiradial on its perimeter, forcing $\hat{\beta} _0 \equiv \bar{y} _C$ and $\operatorname{SPV}(\mathbf{0}) = N / n_C$ —making $n_C \ge 1$ mandatory for full rank and $n_C \in \{3, 4, 5\}$ essential for uniform interior precision and Lack-of-Fit testing.
# - Scaled Prediction Variance $\operatorname{SPV}(\mathbf{x})$ measures precision in units of $N / \operatorname{SPV}(\mathbf{x})$ equivalent direct replicates, while Variance Dispersion Graphs display both radial precision and directional anisotropy $V_{\max}(\rho) - V_{\min}(\rho)$ across competing designs.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does no Box-Behnken design exist for k = 2 factors?</strong></summary>
#
# For $k = 2$, there is only $\binom{2}{2} = 1$ pair of factors. Running a $2^2$ factorial on that single pair plus center runs simply reproduces the two-level $2^2 + n_C$ factorial: all four perimeter runs are the corners $(\pm 1, \pm 1)$ where $x_1^2 = x_2^2 = 1$ identically, leaving pure quadratics $\beta_{11}$ and $\beta_{22}$ inseparable ( rank $5 < 6$ ). Separating $\beta_{11}$ and $\beta_{22}$ in two factors requires either axial runs ( a CCD ) or edge midpoints $(\pm 1, 0), (0, \pm 1)$ alongside corners ( the 9-run $3^2$ factorial ).
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: An engineer has already completed an 11-run 2^3 + 3 center-point campaign that flagged strong curvature, and simultaneous corners (+-1, +-1, +-1) caused zero catalyst coking. Should they run a Box-Behnken design next?</strong></summary>
#
# No. Because the $8$ cube corners and $3$ center runs have already been executed safely, appending just $2k = 6$ axial star runs ( plus $2$ to $3$ second-block center runs to check block drift ) completes a full CCD for roughly half the cost of starting an independent 15-run Box-Behnken design on edge midpoints. Box-Behnken is a single-stage second-order design tailored for known curved regions whose simultaneous multi-factor corners are unsafe or infeasible.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why does adding excessive center runs (e.g., n_C = 12 on a 12-point k = 3 Box-Behnken perimeter) eventually degrade SPV near the boundary rho = 1.2?</strong></summary>
#
# Center runs sit at $\mathbf{x} = \mathbf{0}$, so they contribute zero lever arm to linear slopes $\hat{\beta} _j$, interactions $\hat{\beta} _{ij}$, or curvature differences $\hat{\beta} _{ii} - \hat{\beta} _{jj}$. Increasing $n_C$ from $3$ to $12$ leaves the perimeter slope/curvature variance $\operatorname{Var}[\hat{y}(\mathbf{x}) - \hat{y}(\mathbf{0})]$ unchanged while inflating total run budget $N$ from $15$ to $24$, multiplying per-run $\operatorname{SPV}(\mathbf{x}) = N \operatorname{Var}[\hat{y}(\mathbf{x})] / \sigma^2$ near the boundary by roughly $24 / 15 = 1.6\times$.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Compute the per-run relative D-efficiency (`optimal.d_efficiency(X, terms, ref)`) of the rotatable CCD ( $n_C = 3$ ), face-centered CCD ( $n_C = 3$ ), and Box-Behnken design ( $n_C = 3$ ) against the full $3^k$ factorial reference for $k = 4$ and $k = 5$, and add a fourth candidate for $k = 5$: the half-fraction rotatable CCD built by passing `fraction=fr.design(5, 1, ["E=ABCD"])["X"]` to `rsm.central_composite(5, "rotatable", 3, fraction=...)` ( $N = 29$ vs $45$ for full CCD and $243$ for $3^5$ ). Assert that at $k = 5$ the 29-run half-fraction CCD achieves higher per-run D-efficiency relative to $3^5$ than the 243-run $3^5$ itself ( $E_D > 1.0$ ).
# 2. **[Diagnose]** Compute the exact fourth moments $\sum_{u=1}^N x_{u1}^4$ and $\sum_{u=1}^N x_{u1}^2 x_{u2}^2$ across all five Box-Behnken dimensions $k \in \{3, 4, 5, 6, 7\}$ ( with $n_C = 3$ ). Assert that the ratio $(\sum x_{u1}^4) / (\sum x_{u1}^2 x_{u2}^2)$ equals $3.0$ if and only if $k \in \{4, 7\}$, and verify for $k = 6$ why `rsm.box_behnken(6, 3)` has two distinct mixed fourth moments ( $\lambda \in \{1, 2\} \implies \sum x_{ui}^2 x_{uj}^2 \in \{8, 16\}$ across pairs ) because a partially balanced incomplete block design is used.
# 3. **[Extend]** Implement a deterministic-plus-spherical VDG auditor `vdg_exact_audit(X, terms, radii, n_dir=1500, seed=0)` that unions $n_{\mathrm{dir}}$ random unit vectors on $\mathbb{S}^{k-1}$ with all $2k$ axis unit vectors, all $2\binom{k}{2}$ edge-midpoint unit vectors, and all $2^k$ corner unit vectors so exact directional SPV extrema on cuboidal designs are guaranteed to be captured. Assert that on the $k = 2$ rotatable CCD ( $n_C = 5$ ), $V_{\max}(\rho) - V_{\min}(\rho) < 10^{-12}$ at every $\rho \in [0, 1.5]$, whereas on the $k = 3$ Box-Behnken design ( $n_C = 3$ ) on the sphere $\rho = \sqrt{3}$, $V_{\min}(\sqrt{3}) = 335 / 16 = 20.9375$ occurs along the cube-corner direction $( \pm 1, \pm 1, \pm 1 ) / \sqrt{3}$ while $V_{\max}(\sqrt{3}) = 515 / 16 = 32.1875$ occurs along the coordinate axis $( \pm\sqrt{3}, 0, 0 )$.
#
# Complete step-by-step derivations, annotated verification code, and result walkthroughs appear in the [Worked Solutions](../solutions/08_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., & Behnken, D. W. (1960). Some new three level designs for the study of quantitative variables. *Technometrics*, 2(4), 455–475.
# - Box, G. E. P., & Hunter, J. S. (1957). Multi-factor experimental designs for exploring response surfaces. *The Annals of Mathematical Statistics*, 28(1), 195–241.
# - Giovannitti-Jensen, A., & Myers, R. H. (1989). Graphical assessment of the prediction capability of response surface designs. *Technometrics*, 31(2), 159–171.
# - Kiefer, J., & Wolfowitz, J. (1960). The equivalence of two extremum problems. *Canadian Journal of Mathematics*, 12, 363–366.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapter 8). Wiley.
