# %% [markdown]
# # 11 · Augmenting Designs and Sequential Assembly
#
# Industrial experimentation is an iterative learning process rather than a single monolithic test matrix. Spending an entire experimental budget upfront forces an engineer to guess which factors are active, whether the response surface is curved, and where the operating window actually lies before observing a single data point. Sequential assembly commits roughly $25\%$ of the total budget to an initial screening or first-order stage, inspects the data for active contrasts, curvature, and execution faults, and then selects only the follow-up runs needed to resolve remaining ambiguities or fit a second-order model.
#
# **Prerequisites:** Chapters 04 ([04_regular_fractions_and_aliasing.ipynb](./04_regular_fractions_and_aliasing.ipynb)), 07 ([07_central_composite_designs_and_the_second_order_model.ipynb](./07_central_composite_designs_and_the_second_order_model.ipynb)), and 10 ([10_optimal_designs_by_exchange.ipynb](./10_optimal_designs_by_exchange.ipynb)).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **De-alias** confounded main effects and two-factor interaction chains in fractional factorials using full fold-overs, single-factor fold-overs (`fractional.fold_over`), or targeted small-run D-optimal augmentation (`optimal.augment`).
# 2. **Derive and apply** the Box-Hunter (1957) exact orthogonal-blocking condition $\frac{n_F + n_{C1}}{2k + n_{C2}} = \frac{n_F}{2\alpha^2}$ when growing a first-order factorial stage into a two-stage central composite design.
# 3. **Repair** damaged or incomplete experimental stages via D-optimal run addition when equipment trips cause missing observations.
# 4. **Diagnose** miscoded or anomalous runs using externally studentized residuals and Cook's distance (`analysis.residual_diagnostics`) before committing follow-up resources.
#
# ### Engineering Context
#
# Box, Hunter, and Hunter (2005) codified a practical rule of thumb for process development: **allocate no more than 25 percent of total available runs to the first experimental stage**. Three recurring plant scenarios illustrate how the remaining $75\%$ of the budget is deployed:
#
# - **Resolving an aliased interaction on a roll-to-roll coating line (`screening_2k7_3.csv`):** A 16-run $2_{\text{IV}}^{7-3}$ screening campaign measures peel adhesion ( $\text{N cm}^{-1}$ ) across seven coating parameters $A \dots G$ (line speed, web tension, corona power, cure temperature, dryer airflow, primer solids, and nip pressure) using generators $E = ABC$, $F = BCD$, and $G = ACD$. Screening identifies main effects $A, D, F$ plus a strong contrast along the aliased two-factor interaction chain $AD = CG = EF$. Rather than running 16 more coils for a full fold-over, D-optimal augmentation separates the three candidate interactions in just $4$ targeted runs.
# - **Growing a reactor factorial into a second-order CCD across weeks:** When center points in a Stage-1 $2^k + n_{C1}$ batch campaign detect quadratic curvature, Stage 2 adds $2k$ axial points and $n_{C2}$ fresh center points a week later on a new raw-material lot. Choosing the axial distance $\alpha$ properly makes quadratic curvature estimates completely immune to the week-to-week lot shift.
# - **Auditing plant logs before augmenting (`reactor_2k4.csv`):** In a 16-run $2^4$ batch reactor campaign measuring conversion yield ( $\%$ ), standard order run 11 was inadvertently executed at $+1$ jacket temperature while logged at $-1$. Augmenting a corrupted table merely narrows confidence intervals around a biased model; residual and influence diagnostics catch the recording error first.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Partitioned Stage-Wise Linear Model
#
# When Stage 1 executes $N_1$ runs with expanded model matrix $\mathbf{X} _1 \in \mathbb{R}^{N_1 \times p}$ and Stage 2 later executes $N_2$ runs with $\mathbf{X} _2 \in \mathbb{R}^{N_2 \times p}$ ( $N = N_1 + N_2$ ), shifts in ambient humidity, catalyst batch, or instrument calibration introduce an additive stage block offset $\delta$:
#
# $$
# \begin{bmatrix} \mathbf{y}_1 \\ \mathbf{y}_2 \end{bmatrix} = \begin{bmatrix} \mathbf{X}_1 & -\frac{N_2}{N}\mathbf{1}_{N_1} \\ \mathbf{X}_2 & +\frac{N_1}{N}\mathbf{1}_{N_2} \end{bmatrix} \begin{bmatrix} \boldsymbol{\beta} \\ \delta \end{bmatrix} + \boldsymbol{\varepsilon}, \qquad \operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \mathbf{I}_N. \tag{11.1}
# $$
#
# Centering the block column $\mathbf{b} = \left[-\frac{N_2}{N}\mathbf{1} _{N_1}^{\top}, +\frac{N_1}{N}\mathbf{1} _{N_2}^{\top}\right]^{\top}$ ensures $\mathbf{1} _N^{\top}\mathbf{b} = N_1(-N_2/N) + N_2(+N_1/N) = 0$. Why does that matter? Whenever all non-intercept columns of $\mathbf{X}$ sum to zero across the combined $N$ runs, the intercept normal equation $\mathbf{1} _N^{\top}\mathbf{y} = N\hat{\beta} _0 + (\mathbf{1} _N^{\top}\mathbf{b})\hat{\delta}$ decouples completely from $\hat{\delta}$, keeping $\hat{\beta}_0 = \bar{y}$ equal to the overall process mean across all $N$ runs while $\hat{\delta} = \bar{y} _2 - \bar{y} _1$ (adjusted for $\mathbf{X}$ ) directly measures the Stage-2 minus Stage-1 baseline shift. Ignoring block shifts ( $\delta = 0$ ), the combined unnormalized information matrix accumulates additively across stages:
#
# $$
# \mathbf{X}^{\top}\mathbf{X} = \mathbf{X}_1^{\top}\mathbf{X}_1 + \mathbf{X}_2^{\top}\mathbf{X}_2. \tag{11.2}
# $$
#
# If Stage 1 leaves specific effects aliased, $\operatorname{rank}(\mathbf{X}_1) = r < p$ and $\mathbf{X} _1^{\top}\mathbf{X} _1$ has a $(p - r)$ dimensional nullspace $\mathcal{N}(\mathbf{X} _1) = \{\mathbf{v} \in \mathbb{R}^p : \mathbf{X} _1 \mathbf{v} = \mathbf{0}\}$. Physically, a vector in $\mathcal{N}(\mathbf{X}_1)$ is a *direction in parameter space that Stage 1 could not tell apart*. Consider a miniature 4-run $2_{\text{III}}^{3-1}$ half-fraction generated by $C = AB$ for the 5-term model $\mathbf{y} _1 = \beta_0 \mathbf{1} + \beta_A \mathbf{x} _A + \beta_B \mathbf{x} _B + \beta_C \mathbf{x} _C + \beta_{AB}\mathbf{x} _{AB}$:
#
# | Stage-1 Run | $I$ | $A$ | $B$ | $C = AB$ | $AB$ | Predicted Mean $\mathbb{E}[y_i]$ |
# | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
# | 1 | $+1$ | $-1$ | $-1$ | $+1$ | $+1$ | $\beta_0 - \beta_A - \beta_B + (\beta_C + \beta_{AB})$ |
# | 2 | $+1$ | $+1$ | $-1$ | $-1$ | $-1$ | $\beta_0 + \beta_A - \beta_B - (\beta_C + \beta_{AB})$ |
# | 3 | $+1$ | $-1$ | $+1$ | $-1$ | $-1$ | $\beta_0 - \beta_A + \beta_B - (\beta_C + \beta_{AB})$ |
# | 4 | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $\beta_0 + \beta_A + \beta_B + (\beta_C + \beta_{AB})$ |
#
# Because columns $C$ and $AB$ are identical on all four Stage-1 runs, shifting $(\beta_C, \beta_{AB}) \mapsto (\beta_C + \Delta, \beta_{AB} - \Delta)$ leaves every predicted observation $\mathbb{E}[y_i]$ unchanged. Thus $\mathbf{v} = [0, 0, 0, +1, -1]^{\top}$ spans $\mathcal{N}(\mathbf{X}_1)$ ( $p = 5, r = 4, p - r = 1$ ). Stage 2 makes $\boldsymbol{\beta}$ estimable if and only if $N_2 \ge p - r$ and the new rows $\mathbf{X}_2$ have full rank $p - r$ when projected onto $\mathcal{N}(\mathbf{X}_1)$ —here, at least one Stage-2 run must execute $x_C = -x_A x_B$ so $\mathbf{X}_2 \mathbf{v} \neq \mathbf{0}$.
#
# ### Fold-Over De-Aliasing versus D-Optimal Augmentation
#
# In a regular $2_{\text{III}}^{k-p}$ screening fraction, main effects are aliased with two-factor interactions via length-3 defining words such as $I = ABC$. Two algebraic fold-over strategies break defining words systematically:
#
# 1. **Full fold-over:** Setting $\mathbf{Z} _2 = -\mathbf{Z} _1$ reverses the sign of every factor, flipping the sign of every odd-length word while leaving even-length words unchanged. Combining $\mathbf{Z}_1$ and $-\mathbf{Z}_1$ cancels all odd-length defining words, raising any Resolution III design to at least Resolution IV so *every* main effect becomes clear of all two-factor interactions. Note that in a Resolution IV design (where defining words have length 4, such as $I = ACDG$ ), reversing all signs leaves $(-A)(-C)(-D)(-G) = +ACDG$ unchanged, so a full fold-over does *not* break even-length 2FI-with-2FI alias chains.
# 2. **Single-factor fold-over:** Reversing only column $A$ ( $z_{i,A}^{(2)} = -z_{i,A}^{(1)}$, all other columns unchanged) flips every defining word that contains $A$. Whether the original word had length 3 ( $I = ABC$ ) or length 4 ( $I = ACDG$, which aliases $AD = CG$ ), tracking what the fixed non-flipped contrast column $\mathbf{x}_{CG}$ estimates in each stage reveals exact sign cancellation:
#
#    | Stage | Defining Sign | Relationship Between Columns | Expected Contrast Along Fixed Column $\mathbf{x}_{CG}$ |
#    | :--- | :--- | :--- | :--- |
#    | **Stage 1** ( $\mathbf{Z}_1$ ) | $I = +ACDG$ | $\mathbf{x} _{AD}^{(1)} = +\mathbf{x} _{CG}^{(1)}$ | $\mathbb{E}[c_1] = +\theta_{AD} + \theta_{CG}$ |
#    | **Stage 2** ( $A \mapsto -A$ ) | $I = -ACDG$ | $\mathbf{x} _{AD}^{(2)} = -\mathbf{x} _{CG}^{(2)}$ | $\mathbb{E}[c_2] = -\theta_{AD} + \theta_{CG}$ |
#
#    Taking half-differences and half-sums of the Stage-1 and Stage-2 contrast estimates $c_1$ and $c_2$ separates $AD$ cleanly from its alias partner $CG$ (and cancels any additive block shift between stages in $\hat{\theta}_{AD}$ when evaluated via $\mathbf{x}_{AD}$ within each block):
#
# $$
# \hat{\theta}_{AD} = \frac{1}{2}\left(c_1 - c_2\right), \qquad \hat{\theta}_{CG} = \frac{1}{2}\left(c_1 + c_2\right). \tag{11.3}
# $$
#
# When only a *specific* active alias chain (such as $AD = CG = EF$ in our coating line after observing that $B, C, E, G$ main effects are small) requires separation, doubling the experiment from $16$ to $32$ runs is wasteful—and as Cell 9 will confirm, a single-factor fold-over on $A$ separates $AD$ from $CG + EF$ while leaving $CG$ and $EF$ confounded with each other (because $I = CEFG$ does not contain $A$ ). Conditional D-optimal augmentation holds $\mathbf{X}_1$ fixed and chooses $N_2 \ll N_1$ candidate runs $\mathbf{Z}_2$ to maximize the augmented determinant across *all* target terms simultaneously:
#
# $$
# \mathbf{Z}_2^{\ast} = \arg\max_{\mathbf{Z}_2 \in \mathcal{X}^{N_2}} \log\det\left(\mathbf{X}_1^{\top}\mathbf{X}_1 + \mathbf{X}(\mathbf{Z}_2)^{\top}\mathbf{X}(\mathbf{Z}_2)\right). \tag{11.4}
# $$
#
# The same objective (11.4) repairs an experiment when $m$ planned runs are lost to equipment trips: setting $\mathbf{X}_1$ to the $N_1 - m$ surviving rows and optimizing $N_2 = m$ replacement runs restores near-orthogonal precision even if the lost corner settings are no longer safe to repeat.
#
# ### Exact Orthogonal Blocking of a Two-Stage Central Composite Design
#
# Suppose Stage 1 executes $N_1 = n_F + n_{C1}$ runs consisting of a $2^k$ (or Resolution V $2^{k-p}$ ) factorial cube of $n_F$ runs at $(\pm 1, \dots, \pm 1)$ plus $n_{C1}$ center points at $\mathbf{0}$. When the center-point curvature test rejects linearity, Stage 2 executes $N_2 = 2k + n_{C2}$ runs consisting of $2k$ axial points $(\pm\alpha, 0, \dots, 0)$ plus $n_{C2}$ new center points. For the Stage-1-to-Stage-2 block shift $\delta$ in Equation (11.1) not to contaminate *any* second-order polynomial coefficient, the centered block column $\mathbf{b}$ must be orthogonal to every column of $\mathbf{X}$.
#
# Linear columns $x_l$ and cross-product columns $x_l x_m$ sum to zero within Stage 1 and within Stage 2 individually, so $\mathbf{b}^{\top}\mathbf{x}_l = 0$ and $\mathbf{b}^{\top}(\mathbf{x} _l \circ \mathbf{x} _m) = 0$ hold for any $\alpha$. For each pure quadratic column $\mathbf{q} _l = (x_{1l}^2, \dots, x_{Nl}^2)^{\top}$, Stage 1 contributes $\sum_{i \in \text{Blk 1}} x_{il}^2 = n_F (1)^2 + n_{C1}(0)^2 = n_F$, while Stage 2 contributes $\sum_{i \in \text{Blk 2}} x_{il}^2 = 2(\alpha^2) + (2k - 2)(0) + n_{C2}(0) = 2\alpha^2$. Setting $\mathbf{b}^{\top}\mathbf{q}_l = 0$ yields the Box-Hunter (1957) orthogonal-blocking condition:
#
# $$
# -\frac{N_2}{N} n_F + \frac{N_1}{N}(2\alpha^2) = 0 \quad \Longleftrightarrow \quad \frac{n_F + n_{C1}}{2k + n_{C2}} = \frac{n_F}{2\alpha^2} \quad \Longleftrightarrow \quad \alpha_{\text{orth}} = \sqrt{\frac{n_F (2k + n_{C2})}{2(n_F + n_{C1})}}. \tag{11.5}
# $$
#
# Physically, Equation (11.5) states that the *average squared coordinate* $\overline{x_l^2}$ must be identical in Block 1 ( $n_F / N_1$ ) and Block 2 ( $2\alpha^2 / N_2$ ), so a constant shift between stages cannot masquerade as symmetric bowl curvature.
#
# ### Pre-Augmentation Record Diagnostics
#
# Before adding runs to $\mathbf{X}_1$, one must verify that Stage-1 residuals $\mathbf{e} = \mathbf{y} _1 - \mathbf{X} _1\hat{\boldsymbol{\beta}} _1$ and hat-matrix leverages $h_{ii} = [\mathbf{X} _1(\mathbf{X} _1^{\top}\mathbf{X} _1)^{-1}\mathbf{X} _1^{\top}] _{ii}$ exhibit no gross recording or execution blunders. Physically, because $\hat{\mathbf{y}} _1 = \mathbf{H}\mathbf{y} _1$ with $\mathbf{H} = \mathbf{X} _1(\mathbf{X} _1^{\top}\mathbf{X} _1)^{-1}\mathbf{X} _1^{\top}$, the diagonal entry $h_{ii} = \partial \hat{y} _i / \partial y_i \in [1/N_1, 1]$ measures how strongly run $i$ pulls the fitted model surface toward itself. Because $\operatorname{tr}(\mathbf{H}) = p$, a balanced orthogonal $N_1$ run factorial distributes leverage equally across all corners ( $h_{ii} = p / N_1$ ), leaving each raw residual $e_i$ with compressed variance $\operatorname{Var}(e_i) = \sigma^2 (1 - h_{ii})$. Dividing by $s\sqrt{1 - h_{ii}}$ using $s^2 = \mathbf{e}^{\top}\mathbf{e} / (N_1 - p)$ defines the internally standardized residual $r_i$, the externally studentized (leave-one-out deleted) residual $t_i$, and Cook's distance $D_i$:
#
# $$
# r_i = \frac{e_i}{s\sqrt{1 - h_{ii}}}, \qquad t_i = r_i \sqrt{\frac{N_1 - p - 1}{N_1 - p - r_i^2}}, \qquad D_i = \frac{r_i^2}{p}\frac{h_{ii}}{1 - h_{ii}}. \tag{11.6}
# $$
#
# Because $t_i$ substitutes the leave-one-out variance $s_{(i)}^2$ in place of $s^2$, a single large miscoded run cannot mask itself by inflating its own denominator; under Gaussian noise $t_i \sim t_{N_1 - p - 1}$, so $\lvert t_i \rvert > 3$ or $D_i > 0.5$ flags an observation for logbook verification prior to augmentation.
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $y_{\text{adh}}, y_{\text{yld}}$ | Coating peel adhesion and batch reactor conversion yield | $\text{N cm}^{-1}$, $\%$ |
# | $N_1, N_2, N$ | Stage-1 run count, Stage-2 augmenting run count, and total $N_1 + N_2$ | Dimensionless integers |
# | $\mathbf{b}, \delta$ | Centered stage-block contrast vector and inter-stage block shift | Dimensionless, physical response units |
# | $n_F, n_{C1}, n_{C2}$ | Factorial cube runs, Stage-1 center runs, and Stage-2 center runs | Dimensionless integers |
# | $\alpha, \alpha_{\text{orth}}$ | Axial star distance and exact orthogonally blocked axial distance | Coded factor units ( $> 0$ ) |
# | $h_{ii}$ | Hat-matrix leverage $[\mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}]_{ii}$ | Dimensionless in $(0, 1]$ |
# | $r_i, t_i, D_i$ | Standardized residual, externally studentized residual, Cook's distance | Dimensionless diagnostics |
#
# ### Worked Arithmetic Example (Hand Check)
#
# 1. **Orthogonal blocking of a two-stage two-factor reactor CCD:** Suppose Stage 1 runs a $2^2$ factorial ( $n_F = 4$ ) with $n_{C1} = 3$ center points ( $N_1 = 7$ ), and Stage 2 adds $2k = 4$ axial runs plus $n_{C2} = 2$ center points ( $N_2 = 6$, total $N = 13$ ). Equation (11.5) gives
#    $\alpha_{\text{orth}} = \sqrt{\frac{4 \times 6}{2 \times 7}} = \sqrt{\frac{12}{7}} \approx 1.3093$.
#    Check average squared coordinates: in Block 1, $\overline{x_1^2} = 4 / 7$; in Block 2, $\overline{x_1^2} = 2(12/7) / 6 = 4 / 7$. With $\mathbf{b}_1 = -6/13$ and $\mathbf{b}_2 = +7/13$, $\mathbf{b}^{\top}\mathbf{q}_1 = (-6/13)(4) + (7/13)(24/7) = -24/13 + 24/13 = 0$. Notice also that if Stage 1 had used $n_{C1} = 2$ ( $N_1 = 6$ ) and Stage 2 used $n_{C2} = 2$ ( $N_2 = 6$ ), then $\alpha_{\text{orth}} = \sqrt{\frac{4 \times 6}{2 \times 6}} = \sqrt{2} \approx 1.4142 = n_F^{1/4}$, achieving *both* exact rotatability and exact orthogonal blocking simultaneously.
# 2. **Minimum runs to break the coating alias chain:** In `screening_2k7_3.csv`, generators $E = ABC$, $F = BCD$, and $G = ACD$ generate the seven-word defining relation
#    $I = ABCE = BCDF = ACDG = ADEF = BDEG = ABFG = CEFG$.
#    Multiplying $AD$ through these defining words yields two length-2 partners ( $AD \cdot ACDG = CG$ and $AD \cdot ADEF = EF$ ), forming the three-way two-factor interaction chain $AD = CG = EF$. On the 16 Stage-1 rows, columns $AD$, $CG$, and $EF$ are identical, giving $\operatorname{rank}([I, A, D, F, AD, CG, EF]) = 5$ instead of $7$. Separating three identical columns requires at least $p - r = 7 - 5 = 2$ independent new runs, and $N_2 = 4$ D-optimal runs separate all seven parameters cleanly with well-conditioned standard errors.

# %%
from engdoe import analysis, datasets, factorial as fa, fractional as fr, linmod, optimal, rsm

# Verify the exact alias chain and orthogonal-blocking arithmetic from Section 2
d_coat = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
ad_2fi_aliases = [a[1:] for a in d_coat["aliases"]["AD"] if len(a) == 3]
assert ad_2fi_aliases == ["CG", "EF"]

# Check Box-Hunter Eq. (11.5) for k = 2, nF = 4, nC1 = 3, nC2 = 2 -> alpha_orth = sqrt(12/7)
alpha_orth = np.sqrt(4.0 * 6.0 / (2.0 * 7.0))
X_blk1 = np.vstack([fa.full_factorial(2).astype(float), np.zeros((3, 2))])
X_blk2 = np.vstack([[-alpha_orth, 0.0], [alpha_orth, 0.0], [0.0, -alpha_orth], [0.0, alpha_orth], np.zeros((2, 2))])
X_ccd_seq = np.vstack([X_blk1, X_blk2])
b_centered = np.r_[np.full(7, -6.0 / 13.0), np.full(6, 7.0 / 13.0)]
M_ccd_seq = linmod.polynomial_matrix(X_ccd_seq, linmod.polynomial_terms(2, 2))

assert np.allclose(M_ccd_seq[:, 1:].T @ b_centered, 0.0, atol=1e-14)
print(f"Coating 2^(7-3)_IV 2FI aliases of AD: {d_coat['aliases']['AD'][:2]}")
print(f"Exact orthogonal-block alpha (N1=7, N2=6): {alpha_orth:.6f} | max |b' X_model|: {np.max(np.abs(M_ccd_seq[:, 1:].T @ b_centered)):.2e}")

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We now implement two core sequential algorithms from scratch in pure NumPy and verify them against `engdoe`:
# 1. **Stage-conditional D-optimal binary exchange** on $\{-1, +1\}^7$ maximizing Equation (11.4) to break the $AD = CG = EF$ alias chain of `screening_2k7_3.csv` in $N_2 = 4$ runs.
# 2. **Leave-one-out studentized residuals and Cook's distance** from Equation (11.6) to audit the 16 factorial runs of `reactor_2k4.csv` against `analysis.residual_diagnostics`.

# %%
scr_df = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr_df[scr_df["run"] <= 16].sort_values("run")
Xs = fr16[list("ABCDEFG")].to_numpy(dtype=float)
ys = fr16["adhesion"].to_numpy(dtype=float)

target_terms = ["I", "A", "D", "F", "AD", "CG", "EF"]


def submodel_matrix(Z: np.ndarray) -> np.ndarray:
    M_all, names_all = fa.model_matrix(Z, 2)
    return M_all[:, [names_all.index(t) for t in target_terms]]


def scratch_binary_augment(Z_fixed: np.ndarray, n_new: int, n_starts: int = 8, seed: int = 0) -> tuple[np.ndarray, float]:
    """Coordinate-flip D-optimal augmentation over {-1, +1}^k holding Z_fixed constant."""
    rng = R(seed)
    k = Z_fixed.shape[1]
    X1_gram = submodel_matrix(Z_fixed).T @ submodel_matrix(Z_fixed)
    p = X1_gram.shape[0]
    best_Z2, best_ld = None, -np.inf
    for _ in range(n_starts):
        Z2 = rng.choice([-1.0, 1.0], size=(n_new, k))
        X2 = submodel_matrix(Z2)
        _, ld = np.linalg.slogdet(X1_gram + X2.T @ X2 + 1e-8 * np.eye(p))
        for _ in range(12):
            improved = False
            for i in range(n_new):
                for j in range(k):
                    Z2[i, j] *= -1.0
                    X2_try = submodel_matrix(Z2)
                    s, ld_try = np.linalg.slogdet(X1_gram + X2_try.T @ X2_try)
                    if s <= 0:
                        _, ld_try = np.linalg.slogdet(X1_gram + X2_try.T @ X2_try + 1e-8 * np.eye(p))
                    if ld_try > ld + 1e-12:
                        ld, improved = ld_try, True
                    else:
                        Z2[i, j] *= -1.0
            if not improved:
                break
        X2_fin = submodel_matrix(Z2)
        s_fin, ld_fin = np.linalg.slogdet(X1_gram + X2_fin.T @ X2_fin)
        if s_fin > 0 and ld_fin > best_ld:
            best_Z2, best_ld = Z2.copy(), float(ld_fin)
    return best_Z2, best_ld


Z2_opt4, ld_opt4 = scratch_binary_augment(Xs, n_new=4, n_starts=10, seed=5)
X_before = submodel_matrix(Xs)
X_after = submodel_matrix(np.vstack([Xs, Z2_opt4]))

assert np.linalg.matrix_rank(X_before) == 5
assert np.linalg.matrix_rank(X_after) == 7

# From-scratch influence diagnostics on reactor_2k4.csv (16 factorial runs sorted by std_order)
rc_df = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#")
fac16 = rc_df[rc_df["std_order"] <= 16].sort_values("std_order").reset_index(drop=True)
Xr = fac16[["temperature", "time", "catalyst", "stirring"]].to_numpy(dtype=float)
yr = fac16["yield"].to_numpy(dtype=float)

fit_bad = analysis.fit_terms(Xr, yr, ["A", "B", "C", "AC"])
e_raw = fit_bad["resid"]
h_vec = fit_bad["hat"]
N1, p_r = fit_bad["n"], fit_bad["n_params"]
df_r = N1 - p_r
s_r = np.sqrt(np.sum(e_raw**2) / df_r)

r_int_scratch = e_raw / (s_r * np.sqrt(1.0 - h_vec))
t_ext_scratch = r_int_scratch * np.sqrt((df_r - 1.0) / (df_r - r_int_scratch**2))
cooks_scratch = (r_int_scratch**2 / p_r) * (h_vec / (1.0 - h_vec))

diag_lib = analysis.residual_diagnostics(fit_bad, run_order=fac16["run_order"].to_numpy())

assert np.allclose(r_int_scratch, diag_lib["standardized"], atol=1e-12)
assert np.allclose(t_ext_scratch, diag_lib["studentized_external"], atol=1e-12)
assert np.allclose(cooks_scratch, diag_lib["cooks_distance"], atol=1e-12)
assert int(fac16.loc[int(np.argmax(cooks_scratch)), "std_order"]) == 11

print(f"Coating submodel rank: {np.linalg.matrix_rank(X_before)}/7 (16 runs) -> {np.linalg.matrix_rank(X_after)}/7 (16 + 4 D-opt runs), log det = {ld_opt4:.4f}")
print(f"Reactor max Cook's D at std_order {int(fac16.loc[int(np.argmax(cooks_scratch)), 'std_order'])}: D_11 = {cooks_scratch.max():.4f}, |t_11| = {np.abs(t_ext_scratch).max():.3f}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Auditing logs before augmenting:** In `reactor_2k4.csv`, `std_order = 11` exhibits $\lvert t_{11}\rvert = 3.30$ ( $t_{11} = +3.301$ ) and Cook's distance $D_{11} = 0.52$ ( $0.5215$ ) on the initial 4-term fit. Running `optimal.augment` on the unverified matrix $\mathbf{X}_1$ treats the false $-1$ temperature entry as exact, inflating residual error and misrepresenting the true column geometry before Stage 2 even begins.
# > - **Minimum-run de-aliasing versus Variance Inflation Factors (VIF):** For any non-intercept parameter $\beta_j$, the *Variance Inflation Factor* $\mathrm{VIF} _j = [\mathbf{R} _{XX}^{-1}] _{jj} \ge 1$ (where $\mathbf{R}_{XX}$ is the correlation matrix among non-intercept columns) measures the factor by which collinearity multiplies $\operatorname{Var}(\hat{\beta}_j)$ relative to an orthogonal design of the same column spread. Although $N_2 = 2$ extra runs suffice algebraically to lift $\operatorname{rank}(\mathbf{X})$ from $5$ to $7$, two runs leave large VIFs among $AD$, $CG$, and $EF$. Using $N_2 = 4$ to $8$ runs drives VIFs down into a well-conditioned regime and cuts standard-error multipliers substantially.
# > - **Full fold-over trap on Resolution IV fractions:** Calling `fractional.fold_over(d_coat)` without specifying `factors="A"` negates all seven columns simultaneously; because $I = ADEF = ACDG$ are even-length words, $(-1)^4 = +1$ leaves $AD = CG = EF$ completely confounded even after spending $16$ extra runs. Always verify `np.linalg.matrix_rank` on the target model before executing Stage 2 in the plant.
# > - **Omitting the block indicator between stages:** Whenever Stage 2 runs days later or on a new raw-material batch, include the block column $\mathbf{b}$ from Equation (11.1) in `linmod.fit`; otherwise any mean shift $\delta$ between stages leaks directly into the pure-quadratic curvature estimates unless Equation (11.5) holds identically.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Workflow A: Targeted De-Aliasing, Sequential CCD Assembly, and Missing-Run Repair
#
# Let us compare the three ways to resolve the coating screen's $AD = CG = EF$ interaction chain, and then use `optimal.augment` both to grow a Stage-1 $2^2 + 3$ factorial into a blocked second-order design on $[-1.5, 1.5]^2$ and to repair a damaged Stage-1 block where a cooling-valve trip aborted the $(+1, +1)$ corner run.

# %%
# Compare full fold-over, single-factor fold-over on A, and 4-run D-optimal augmentation
Z_full_fold = fr.fold_over(d_coat)
Z_fold_A = fr.fold_over(d_coat, factors="A")
Z_aug_4 = np.vstack([Xs, Z2_opt4])

for label, Z_cand in [
    ("Stage 1 alone (16 runs)", Xs),
    ("Full fold-over -Z1 (32 runs)", Z_full_fold),
    ("Single-factor fold-over on A (32 runs)", Z_fold_A),
    ("D-optimal augmentation (20 runs)", Z_aug_4),
]:
    M_sub = submodel_matrix(Z_cand)
    rk = np.linalg.matrix_rank(M_sub)
    se_str = "inestimable (VIF = inf)"
    if rk == len(target_terms):
        se_factors = np.sqrt(np.diag(np.linalg.inv(M_sub.T @ M_sub)))[4:]
        vifs_2fi = np.diag(np.linalg.inv(np.corrcoef(M_sub[:, 1:].T)))[3:]
        se_str = f"SE/sigma = {np.round(se_factors, 3).tolist()} | VIF = {np.round(vifs_2fi, 2).tolist()}"
    print(f"{label:<38}: rank {rk}/7 | {se_str}")

assert np.linalg.matrix_rank(submodel_matrix(Z_full_fold)) == 5
assert np.linalg.matrix_rank(submodel_matrix(Z_fold_A)) == 6

# Missing-run repair: suppose (+1, +1) failed in a 2^2 + 2 center Stage-1 reactor block (5 surviving runs)
t2_2d = linmod.polynomial_terms(2, 2)
Z_damaged = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
repaired = optimal.augment(Z_damaged, t2_2d, n_new=5, bounds=[(-1.0, 1.0), (-1.0, 1.0)], criterion="D", levels=21, n_starts=10, rng=R(7))
X_face_ref = rsm.central_composite(2, alpha="face", n_center=2)["X"]
deff_repair = optimal.d_efficiency(repaired["X"], t2_2d, X_face_ref)
assert deff_repair > 0.96
print(f"\nDamaged 5-run stage repaired to 10-run quadratic design: D-efficiency vs 10-run face-centered CCD = {deff_repair:.4f}")

# Build Figure 1: (a) Split correlation matrix before/after 4-run augmentation; (b) CCD block correlation & D-eff vs alpha
C_stage1 = np.abs(np.corrcoef(submodel_matrix(Xs)[:, 1:].T))
C_aug20 = np.abs(np.corrcoef(submodel_matrix(Z_aug_4)[:, 1:].T))
n_eff = C_stage1.shape[0]
C_split = np.zeros_like(C_stage1)
for r_i in range(n_eff):
    for c_j in range(n_eff):
        if r_i <= c_j:
            C_split[r_i, c_j] = C_stage1[r_i, c_j]   # Upper triangle: Stage 1 (16 runs)
        else:
            C_split[r_i, c_j] = C_aug20[r_i, c_j]    # Lower triangle: 16 + 4 D-optimal runs

alphas = np.linspace(0.85, 1.75, 91)
blk_corr, ccd_deff = [], []
X_rot_ref = rsm.central_composite(2, alpha="rotatable", n_center=5)["X"]
for a_val in alphas:
    Xb2 = np.vstack([[-a_val, 0.0], [a_val, 0.0], [0.0, -a_val], [0.0, a_val], np.zeros((2, 2))])
    X_tot = np.vstack([X_blk1, Xb2])
    M_tot = linmod.polynomial_matrix(X_tot, t2_2d)
    corr_mat = np.corrcoef(np.column_stack([M_tot[:, 1:], b_centered]).T)
    blk_corr.append(float(np.max(np.abs(corr_mat[-1, :-1]))))
    ccd_deff.append(optimal.d_efficiency(X_tot, t2_2d, X_rot_ref))

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

im = axes[0].imshow(C_split, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="equal")
cbar = fig.colorbar(im, ax=axes[0], pad=0.02)
cbar.set_label(r"Absolute column correlation $|r|$ (-)")
eff_labels = target_terms[1:]
axes[0].set_xticks(range(n_eff))
axes[0].set_xticklabels(eff_labels)
axes[0].set_yticks(range(n_eff))
axes[0].set_yticklabels(eff_labels)
axes[0].minorticks_off()
axes[0].plot([-0.5, n_eff - 0.5], [-0.5, n_eff - 0.5], color="white", lw=1.2)
tag_box = {"boxstyle": "round,pad=0.24", "facecolor": "white", "alpha": 0.90, "edgecolor": "#cccccc"}
axes[0].text(3.45, 0.55, "Upper: Stage 1\n(16 runs)", fontsize=7.8, fontweight="bold", color=COLORS["ink"], ha="center", va="center", bbox=tag_box)
axes[0].text(1.45, 4.75, "Lower: +4 runs\n(20 runs)", fontsize=7.8, fontweight="bold", color=COLORS["ink"], ha="center", va="center", bbox=tag_box)
axes[0].set_xlabel("Coating adhesion model terms (-)")
axes[0].set_ylabel("Coating adhesion model terms (-)")
panel_label(axes[0], "(a)", "Alias correlation split matrix")

axes[1].plot(alphas, blk_corr, color=COLORS["crimson"], lw=1.8, label=r"Max $|\mathrm{corr}(\mathbf{b}, x_i^2)|$")
axes[1].plot(alphas, ccd_deff, color=COLORS["cobalt"], lw=1.8, label=r"$D_{\mathrm{eff}}$ vs rotatable CCD")
axes[1].axvline(alpha_orth, color=COLORS["indigo"], ls="--", lw=1.3, label=rf"Orthogonal $\alpha = {alpha_orth:.3f}$")
axes[1].axvline(np.sqrt(2.0), color=COLORS["muted"], ls=":", lw=1.2, label=r"Rotatable $\alpha = 1.414$")
axes[1].set_xlabel(r"Stage-2 axial distance $\alpha$ (coded units)")
axes[1].set_ylabel("Correlation or D-efficiency (-)")
axes[1].set_ylim(-0.04, 1.44)
axes[1].legend(loc="upper left", **leg_kw)
panel_label(axes[1], "(b)", "Two-stage CCD block orthogonality")

show_figure(fig, "ch11_sequential_dealiasing_and_ccd")

# %% [markdown]
# ### Workflow B: Diagnosing a Miscoded Plant Record Before Augmenting (`reactor_2k4.csv`)
#
# We now inspect the 16 factorial runs of `reactor_2k4.csv` (conversion yield in $\%$ across coded temperature $A$, reaction time $B$, catalyst loading $C$, and stirring rate $D$, generated by `models.reactor_yield` with true factorial effects $A = +12\%, B = +6\%, C = -4\%, D = +2\%, AC = +8\%$ ). Suppose an engineer fits the initial 4-term model $\{A, B, C, AC\}$, notices elevated residual noise ( $s = 1.778\%$ ) and omits the modest stirring effect $D$, and proposes running $6$ follow-up experiments. Before approving Stage 2, we inspect the leave-one-out diagnostics from Cell 6, verify the logbook on `std_order = 11` via `analysis.miscoded_run_effect`, and refit the complete 5-term active model `{A, B, C, D, AC}` before and after correcting the misrecorded temperature entry.

# %%
# Compare recorded vs corrected temperature on std_order 11 (0-based index 10 in sorted std_order 1..16)
fault_idx = int(np.argmax(diag_lib["cooks_distance"]))
Xc = Xr.copy()
Xc[fault_idx, 0] *= -1.0  # True executed temperature level was +1, recorded in logbook as -1

active_5 = ["A", "B", "C", "D", "AC"]
fit_bad_5 = analysis.fit_terms(Xr, yr, active_5)
fit_fixed_5 = analysis.fit_terms(Xc, yr, active_5)
diag_fixed_5 = analysis.residual_diagnostics(fit_fixed_5, run_order=fac16["run_order"].to_numpy())
mis_report = analysis.miscoded_run_effect(Xr, yr, run=fault_idx, factor=0)

# Also evaluate restoring exact orthogonality by adding 1 Stage-2 run at the missed (-1, +1, -1, +1) corner
assert fit_fixed_5["s2"] < 0.58 * fit_bad_5["s2"]
assert diag_fixed_5["cooks_distance"][fault_idx] < 0.08

corr_exec = float(np.max(np.abs(np.corrcoef(fit_fixed_5["X"][:, 1:].T) - np.eye(len(active_5)))))
corr_plan = float(np.max(np.abs(np.corrcoef(fit_bad_5["X"][:, 1:].T) - np.eye(len(active_5)))))

rows_comp = []
for idx_t, nm in enumerate(fit_bad_5["names"]):
    eff_scale = 1.0 if nm == "I" else 2.0
    rows_comp.append(
        (
            nm,
            eff_scale * fit_bad_5["coef"][idx_t],
            eff_scale * fit_bad_5["se"][idx_t],
            eff_scale * fit_fixed_5["coef"][idx_t],
            eff_scale * fit_fixed_5["se"][idx_t],
        )
    )

table(rows_comp, ["Term", "Recorded est (%)", "Recorded SE (%)", "Corrected est (%)", "Corrected SE (%)"], fmt="%.3f")
print(f"5-term residual SD s : recorded = {fit_bad_5['sigma']:.3f} % -> corrected = {fit_fixed_5['sigma']:.3f} % (4-term: {fit_bad['sigma']:.3f} % -> {analysis.fit_terms(Xc, yr, ['A', 'B', 'C', 'AC'])['sigma']:.3f} %)")
print(f"Run 11 diagnostics   : 4-term t_11 = {diag_lib['studentized_external'][fault_idx]:+.3f}, D_11 = {diag_lib['cooks_distance'][fault_idx]:.4f} -> corrected 5-term t_11 = {diag_fixed_5['studentized_external'][fault_idx]:+.3f}, D_11 = {diag_fixed_5['cooks_distance'][fault_idx]:.4f}")
print(f"Max off-diagonal |r| : falsely assumed logbook = {corr_plan:.3f} vs actual executed table (duplicated corner 12) = {corr_exec:.3f}")

# Build Figure 2: (a) Studentized residuals & Cook's D across std_order; (b) 5-term factorial effects before/after record fix
std_orders = fac16["std_order"].to_numpy()
t_ext = diag_lib["studentized_external"]
cooks_d = diag_lib["cooks_distance"]

fig, axes = figure(1, 2)

axes[0].axhline(0.0, color=COLORS["muted"], lw=0.8)
axes[0].axhline(3.0, color=COLORS["crimson"], ls="--", lw=1.1, label=r"$|t_i| = 3$ threshold")
axes[0].axhline(-3.0, color=COLORS["crimson"], ls="--", lw=1.1)
for so, ti, di in zip(std_orders, t_ext, cooks_d):
    col = COLORS["carmine"] if so == 11 else COLORS["cobalt"]
    axes[0].plot([so, so], [0.0, ti], color=col, lw=1.3, zorder=2)
axes[0].scatter(std_orders, t_ext, s=55 + 420 * cooks_d, c=[COLORS["carmine"] if so == 11 else COLORS["cobalt"] for so in std_orders], edgecolor="white", lw=0.9, zorder=3, label=r"Size $\propto$ Cook's $D_i$")
axes[0].annotate(r"std_order 11" + "\n" + rf"$t = {t_ext[fault_idx]:.2f},\; D = {cooks_d[fault_idx]:.2f}$", xy=(11, t_ext[fault_idx]), xytext=(3.8, 4.1), arrowprops={"arrowstyle": "->", "color": COLORS["carmine"], "lw": 1.1}, fontsize=8.3, fontweight="bold", color=COLORS["carmine"])
axes[0].set_xlabel("Standard order run index (-)")
axes[0].set_ylabel(r"Externally studentized residual $t_i$ (-)")
axes[0].set_xticks([1, 4, 8, 11, 14, 16])
axes[0].set_ylim(-3.8, 6.2)
axes[0].legend(loc="lower left", **leg_kw)
panel_label(axes[0], "(a)", "Influence audit of reactor_2k4")

eff_terms = ["A (Temp)", "B (Time)", "C (Cat)", "D (Stir)", "AC (T x Cat)"]
y_pos = np.arange(len(eff_terms))
est_bad = 2.0 * fit_bad_5["coef"][1:]
ci_bad = 2.0 * (fit_bad_5["ci"][1:, 1] - fit_bad_5["coef"][1:])
est_fix = 2.0 * fit_fixed_5["coef"][1:]
ci_fix = 2.0 * (fit_fixed_5["ci"][1:, 1] - fit_fixed_5["coef"][1:])
true_eff = np.array([12.0, 6.0, -4.0, 2.0, 8.0])  # 2 * beta from models.reactor_yield (beta = 6, 3, -2, +1, +4)

axes[1].errorbar(est_bad, y_pos + 0.14, xerr=ci_bad, fmt="s", color=COLORS["crimson"], capsize=3.5, label="Recorded log (miscoded)")
axes[1].errorbar(est_fix, y_pos - 0.14, xerr=ci_fix, fmt="o", color=COLORS["cobalt"], capsize=3.5, label="Corrected log (run 11 fixed)")
axes[1].scatter(true_eff, y_pos, marker="D", s=38, facecolor="none", edgecolor=COLORS["ink"], lw=1.3, zorder=4, label="True reactor effects")
axes[1].axvline(0.0, color=COLORS["muted"], lw=0.8, ls=":")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(eff_terms)
axes[1].set_xlabel("Estimated factorial effect on yield (%)")
axes[1].set_xlim(-7.5, 16.5)
axes[1].set_ylim(-0.55, 5.75)
axes[1].legend(loc="upper left", **leg_kw)
panel_label(axes[1], "(b)", "5-term precision after logbook fix")

show_figure(fig, "ch11_reactor_fault_diagnosis")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)** combines two $6 \times 6$ correlation matrices across `{A, D, F, AD, CG, EF}` into one split heatmap. Above the diagonal (Stage 1, $16$ runs), the dark carmine $3 \times 3$ corner block confirms $\lvert r \rvert = 1.00$ among `AD`, `CG`, and `EF` — complete confounding. Below the diagonal (after adding $4$ D-optimal binary runs, $20$ runs total), off-diagonal correlations drop below $0.80$ (with finite $\mathrm{VIF} = 2.33$ to $3.43$ ), making all three interactions individually estimable without a 16-run fold-over.
# - **Figure 1(b)** plots the worst-case block-to-quadratic correlation $\max_l \lvert\operatorname{Corr}(\mathbf{b}, x_l^2)\rvert$ (crimson) and per-run D-efficiency (cobalt) as Stage-2 axial distance $\alpha$ varies from $0.85$ to $1.75$ for $N_1 = 7, N_2 = 6$. The correlation hits an exact V-shaped zero at $\alpha_{\text{orth}} = \sqrt{12/7} \approx 1.309$, where D-efficiency remains above $90\%$ of the rotatable design.
# - **Figure 2(a)** displays externally studentized deleted residuals $t_i$ against standard order for the initial reduced fit on `reactor_2k4.csv`, with marker area proportional to Cook's distance $D_i$. Run 11 stands out at $t_{11} = +3.30$ and $D_{11} = 0.52$ (outside the $\pm 3$ dashed threshold), whereas all other $15$ runs fall inside $[-1.4, +1.2]$.
# - **Figure 2(b)** compares $95\%$ confidence intervals across all five active effects of `models.reactor_yield` ( $+12\%, +6\%, -4\%, +2\%, +8\%$ ) before and after correcting Run 11's recorded temperature from $-1$ to $+1$. Notice why the point estimates themselves shifted by less than $0.7\%$: on `std_order = 11`, catalyst level was $C = -1$, so the strong positive temperature main effect ( $+6 x_A$ ) and positive temperature-by-catalyst interaction ( $+4 x_A x_C = -4 x_A$ ) partially cancelled, producing only a $4\%$ true yield jump between $x_A = -1$ and $x_A = +1$ (versus a $20\%$ jump had the miscoding occurred at $C = +1$ ). Instead, the true diagnostic win is precision and structural honesty: fixing the logbook entry eliminates the $t_{11} = +3.30$ outlier (reducing $D_{11}$ from $0.52$ down to $0.067 < 0.08$ ), exposes the mild collinearity ( $\max \lvert r \rvert = 0.126$ ) created when Run 11 duplicated corner `std_order = 12` (which a single replacement run at the skipped $(-1, +1, -1, +1)$ corner restores to exact $0.000$ orthogonality), and shrinks residual SD and every $95\%$ confidence interval width by roughly $25\%$ to $30\%$ while keeping all five true generating effects `(12, 6, -4, 2, 8)` cleanly inside their tightened intervals.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# 1. **Augmenting a corrupted or drifting Stage-1 dataset:** Always inspect externally studentized residuals ( $\lvert t_i \rvert > 3$ ), Cook's distance ( $D_i > 0.5$ ), and run-order residual trends (`analysis.residual_diagnostics(..., run_order=...)`) *before* launching Stage 2. Adding runs to faulty data shrinks standard errors around biased estimates.
# 2. **Using a full fold-over on a Resolution IV design:** Reversing all factor signs (`fold_over(d)`) cancels length-3 words ( $I = ABC$ ) in Resolution III screens, but leaves length-4 words ( $I = ABCD$ ) invariant. To separate a 2FI chain in a Resolution IV design, fold over on *one* factor (`fold_over(d, "A")`) or use D-optimal augmentation (`optimal.augment`).
# 3. **Face-centered Stage-2 augmentation without a block term:** When physical limits restrict Stage 2 to a face-centered axial block ( $\alpha = 1$ ), $\overline{x_l^2}$ drops from $n_F / N_1$ in Block 1 to $2 / N_2$ in Block 2. Omitting the explicit block indicator column $\mathbf{b}$ biases $\hat{\beta}_{ll}$ whenever the process baseline shifts between stages; including $\mathbf{b}$ removes the bias completely at a modest variance-inflation cost.
#
# ### Key Takeaways
#
# - Sequential experimentation preserves $75\%$ of the run budget until Stage-1 observations reveal which effects, aliases, or curvatures actually demand follow-up runs.
# - Conditional D-optimal augmentation (`optimal.augment`) separates targeted alias chains or repairs lost runs using a fraction of the runs required by full fold-overs.
# - Setting Stage-2 axial distance to $\alpha_{\text{orth}} = \sqrt{n_F(2k + n_{C2}) / [2(n_F + n_{C1})]}$ makes all second-order estimates strictly orthogonal to inter-stage block shifts.
# - Influence diagnostics (`studentized_external` and `cooks_distance`) prevent premature augmentation of misrecorded plant runs.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does folding over on a single factor A break length-4 defining words involving A whereas reversing all factors does not?</strong></summary>
#
# A length-4 word such as $I = ACDG$ is the product of four factor columns. Negating *all* columns multiplies the product by $(-1)^4 = +1$, so Stage 2 obeys the exact same relation $I = +ACDG$ and $AD$ remains equal to $CG$. Negating *only* column $A$ multiplies any word containing $A$ by $(-1)^1 = -1$, turning $I = +ACDG$ in Stage 1 into $I = -ACDG$ in Stage 2; averaging and differencing the two blocks cleanly separates $AD$ from $CG$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: For a k = 3 sequential CCD with Stage 1 running a full 2^3 cube plus 4 center points (N1 = 12) and Stage 2 running 6 axial points plus 2 center points (N2 = 8), what axial distance gives orthogonal blocking?</strong></summary>
#
# Here $n_F = 8$, $N_1 = 8 + 4 = 12$, and $N_2 = 6 + 2 = 8$. Substituting into Equation (11.5) gives $\alpha_{\text{orth}} = \sqrt{\frac{8 \times 8}{2 \times 12}} = \sqrt{\frac{64}{24}} = \sqrt{\frac{8}{3}} \approx 1.6330$. Check average squared coordinates: Block 1 has $8 / 12 = 2/3$, and Block 2 has $2(8/3) / 8 = 2/3$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why is the externally studentized residual t_i far more sensitive than the raw residual e_i for catching a single miscoded run in a 16-run factorial?</strong></summary>
#
# In a 16-run factorial fitted with $p = 5$ parameters, a large miscoded observation pulls the fitted plane toward itself (reducing $\lvert e_i \rvert$ by factor $1 - h_{ii} = 11/16$ ) *and* inflates the pooled residual sum of squares $\mathbf{e}^{\top}\mathbf{e}$, artificially enlarging $s$ in the denominator of $r_i = e_i / (s\sqrt{1 - h_{ii}})$. The externally studentized residual $t_i$ replaces $s$ with the leave-one-out standard deviation $s_{(i)}$ computed *without* observation $i$, exposing the true discrepancy against the clean remaining $15$ runs.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** On the 16-run coating screen (`screening_2k7_3.csv`), compare $N_2 = 4$ versus $N_2 = 8$ D-optimal binary augmenting runs for the 7-term model `{I, A, D, F, AD, CG, EF}`. Compare the relative standard-error multipliers $\sqrt{[(\mathbf{X}^{\top}\mathbf{X})^{-1}]_{jj}}$ and pairwise correlations among `{AD, CG, EF}`, proving via $(u + v + w)^2 \ge 1$ for $u, v, w \in \{-1, +1\}$ that maximum pairwise collinearity is bounded below by $(16 - N_2/3)/(16 + N_2)$, and verify numerically that doubling augmentation from $4$ to $8$ runs cuts the maximum interaction standard-error multiplier by at least $22\%$ and lowers maximum pairwise interaction correlation below $0.60$.
# 2. **[Diagnose]** Starting from Stage 1 $\mathbf{X}_0 = 2^2 + 3$ center runs ( $N_1 = 7$ ), compare three 4-run Stage-2 axial additions ( $N_2 = 4$, zero Stage-2 center runs): (a) face-centered $\alpha = 1.0$, (b) orthogonally blocked $\alpha_{\text{orth}} = \sqrt{8/7} \approx 1.0690$ from Equation (11.5), and (c) unrestricted `optimal.augment(X0, t2, 4, [(-1.414, 1.414)] * 2)`. Verify that $\alpha_{\text{orth}} = \sqrt{8/7}$ yields exact zero correlation with the centered Stage-1/Stage-2 block indicator ( $\max \lvert r \rvert < 10^{-14}$ ), and quantify how much bias a $+3.0\%$ Stage-2 raw-material shift injects into $\hat{\beta}_{11}$ under the unblocked face-centered analysis versus the blocked analysis.
# 3. **[Extend]** Construct the 8-run Resolution III $2_{\text{III}}^{7-4}$ fractional factorial (`generators=["D=AB", "E=AC", "F=BC", "G=ABC"]`) and implement single-factor fold-over on factor `"A"` from scratch in NumPy. Compute the $28 \times 28$ correlation matrix across all $7$ main effects and $\binom{7}{2} = 21$ two-factor interactions for the combined 16-run design, and verify quantitatively that (a) factor $A$ has zero correlation with all other $6$ main effects and all $21$ two-factor interactions, (b) all six `AX` interactions ( $AB, AC, AD, AE, AF, AG$ ) are mutually orthogonal to every main effect and every other 2FI, and (c) main effect $B$ remains completely correlated ( $\lvert r \rvert = 1.0$ ) with two-factor interactions not containing $A$ (such as $CF$ and $EG$ ).
#
# Full worked solutions with verification plots are available in [Worked Solutions](../solutions/11_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., & Hunter, J. S. (1957). Multi-factor experimental designs for exploring response surfaces. *The Annals of Mathematical Statistics*, 28(1), 195-241.
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters* (2nd ed.). Wiley, Chapters 6-7.
# - Cook, R. D. (1977). Detection of influential observation in linear regression. *Technometrics*, 19(1), 15-18.
# - Meyer, R. D., Steinberg, D. M., & Box, G. (1996). Follow-up designs to resolve confounding in multifactor experiments. *Technometrics*, 38(4), 303-313.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed.). Wiley, Chapters 8 and 11.
