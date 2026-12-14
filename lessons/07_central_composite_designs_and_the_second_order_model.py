# %% [markdown]
# # 07 · Central Composite Designs and the Second-Order Response-Surface Model
#
# Once sequential steepest ascent brings a process onto the summit plateau ( Chapter 06 ), first-order linear slopes flatten out and the center-point test flags statistically significant quadratic curvature. At that moment, two-level experimentation hits an algebraic wall. Even when augmented with replicated center points, a $2^k$ factorial can only estimate the *sum* of pure-quadratic curvatures $\beta_{11} + \beta_{22} + \dots + \beta_{kk}$, because every coded factor column $x_j \in \{-1, +1\}$ squares to the exact same indicator column $(1, \dots, 1, 0, \dots, 0)^\top$. Mapping whether yield peaks softly along reaction time while dropping sharply along temperature—or whether two factors form an indefinite hyperbolic saddle—requires fitting every pure-quadratic term $\beta_{jj} x_j^2$ separately, which demands **at least three distinct levels per factor**.
#
# A beginner's first instinct is often to propose a full three-level $3^k$ factorial grid. For $k = 2$ factors, $3^2 = 9$ runs is modest, yet run counts explode combinatorially thereafter: $3^3 = 27$ runs for three factors, $3^4 = 81$ runs for four factors, and $3^5 = 243$ runs for five factors ( merely to estimate $21$ quadratic coefficients ). Worse still, throwing away the $2^k + n_C$ runs you *just* executed at the end of Chapter 06 to start a fresh $3^k$ grid wastes half your experimental budget.
#
# Box & Wilson (1951) solved both problems simultaneously by inventing the **Central Composite Design ( CCD )**. Instead of discarding the existing two-level factorial corners and center replicates, you simply *append axial ( "star" ) runs*— $2k$ runs placed out along each coordinate axis at coded distance $\pm\alpha$ while holding all other factors at zero. For $k = 4$ factors, augmenting $16$ cube corners and $5$ center runs with $2(4) = 8$ axial runs requires $N = 29$ total runs rather than $81$. Better yet, treating the axial distance $\alpha$ and center-run count $n_C$ as continuous design knobs lets the engineer shape the spatial precision of the fitted surface—making prediction variance identical in all compass directions at a given distance from the center (*rotatability*), making centered quadratic columns mutually orthogonal, or pulling the stars onto the cube faces ( $\alpha = 1$ ) when hard equipment safety limits forbid stepping outside $[-1, +1]^k$.
#
# **Prerequisites:** [Chapter 01](../notebooks/01_two_level_factorials.ipynb) ( two-level factorials ) and [Chapter 06](../notebooks/06_centre_points_and_steepest_ascent.ipynb) ( center points, pure error, and curvature detection ).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** the full $p = (k+1)(k+2)/2$ second-order Taylor response-surface model in scalar and symmetric matrix-quadratic forms, enforcing the mandatory off-diagonal half-factor $B_{ij} = \beta_{ij} / 2$.
# 2. **Prove** Box & Hunter's 2D rotational invariance condition $\sum x_{ui}^4 = 3\sum x_{ui}^2 x_{uj}^2$ leading to $\alpha_{\mathrm{rot}} = n_F^{1/4}$, derive $\alpha_{\mathrm{orth}}$, and demonstrate why omitting center runs ( $n_C = 0$ ) causes exact or near-singular pure-quadratic breakdown.
# 3. **Implement** second-order model matrices, orthogonal Lack-of-Fit versus Pure-Error ANOVA tables, and hat-matrix leverage leave-one-out $\mathrm{PRESS}$ and $R_{\mathrm{pred}}^2$ cross-validation from scratch in NumPy.
# 4. **Fit and validate** both a concave yield dome on Montgomery's chemical reactor benchmark (`models.montgomery_chemical_ccd`) and a three-factor polymer melt viscosity saddle (`viscosity_ccd.csv`), reading every line of their ANOVA and diagnostic outputs.
#
# ### Engineering Context
#
# We analyze two second-order experimental campaigns representing opposite curvature regimes:
#
# - **Batch chemical conversion yield (`models.montgomery_chemical_ccd`, Tier 3 published textbook benchmark, Montgomery 2017 Example 11.2):** After sequential climbing reaches the high-yield region of a batch chemical reactor, engineers execute a 13-run rotatable CCD ( $n_F = 4$ factorial corners, $2k = 4$ axial runs at $\alpha = 1.414$, and $n_C = 5$ center runs ) varying reaction time $u_1$ around $u_{1,0} = 85.0\ \mathrm{min}$ ( $\Delta u_1 = 5.0\ \mathrm{min}$ ) and reaction temperature $u_2$ around $u_{2,0} = 175.0\ \mathrm{^\circ C}$ ( $\Delta u_2 = 5.0\ \mathrm{^\circ C}$ ), measuring isolated product yield $y$ in $\mathrm{wt\%}$.
# - **Polymer melt viscosity (`viscosity_ccd.csv`, Tier 2 synthetic recovery dataset):** A 20-run three-factor rotatable CCD ( $n_F = 8$ cube corners, $2k = 6$ axial runs at $\alpha = 8^{1/4} \approx 1.682$, and $n_C = 6$ center runs ) varies coded melt temperature $T$, extruder shear rate $S$, and rheology-modifier additive loading $A$, measuring dynamic melt viscosity $y$ in $\mathrm{mPa \cdot s}$. Rather than forming a closed dome, opposing thermal thinning and shear-induced structuring produce an indefinite quadratic saddle.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Second-Order Taylor Model and Why Off-Diagonal Entries Carry a Factor of One-Half
#
# Around the current operating center $\mathbf{u} _0$ in coded coordinates $x_j = (u_j - u_{j,0}) / \Delta u_j$, a second-order Taylor series approximates any smooth physical response surface using four groups of terms: $1$ intercept, $k$ linear slopes, $\binom{k}{2} = k(k-1)/2$ two-factor interactions, and $k$ pure-quadratic curvatures. Summing those counts gives $p = 1 + k + \frac{k(k-1)}{2} + k = \frac{(k + 1)(k + 2)}{2}$ regression parameters ( $p = 6$ for $k = 2$; $p = 10$ for $k = 3$; $p = 15$ for $k = 4$; $p = 21$ for $k = 5$ ):
#
# $$
# y(\mathbf{x}) = \beta_0 + \sum_{j=1}^k \beta_j x_j + \sum_{1 \le i < j \le k} \beta_{ij} x_i x_j + \sum_{j=1}^k \beta_{jj} x_j^2 + \varepsilon = \beta_0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x} + \varepsilon, \tag{7.1}
# $$
#
# where $\varepsilon \sim \mathcal{N}(0, \sigma^2)$, $\mathbf{b} = (\beta_1, \dots, \beta_k)^\top$ collects the linear slopes, and $\mathbf{B} \in \mathbb{R}^{k \times k}$ is a **symmetric quadratic matrix**.
#
# Beginners moving between regression tables and matrix optimization frequently make a factor-of-two error when building $\mathbf{B}$. Write out $\mathbf{x}^\top \mathbf{B}\mathbf{x}$ explicitly for $k = 2$:
#
# $$
# \begin{bmatrix} x_1 & x_2 \end{bmatrix} \begin{bmatrix} B_{11} & B_{12} \\ B_{12} & B_{22} \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = B_{11} x_1^2 + (B_{12} + B_{12}) x_1 x_2 + B_{22} x_2^2 = B_{11} x_1^2 + 2 B_{12} x_1 x_2 + B_{22} x_2^2.
# $$
#
# Because $x_1 x_2$ appears **twice** in the symmetric matrix product ( once from row 1, col 2 and once from row 2, col 1 ) whereas $\beta_{12} x_1 x_2$ appears *once* in the regression sum (7.1), matching $2 B_{ij} = \beta_{ij}$ forces every off-diagonal entry of $\mathbf{B}$ to equal *half* the fitted interaction coefficient:
#
# $$
# B_{jj} = \beta_{jj} \quad (j = 1, \dots, k), \qquad B_{ij} = B_{ji} = \frac{1}{2}\beta_{ij} \quad (1 \le i < j \le k), \qquad \nabla_{\mathbf{x}}\mathbb{E}[y(\mathbf{x})] = \mathbf{b} + 2\mathbf{B}\mathbf{x}. \tag{7.2}
# $$
#
# Note that the true Calculus Hessian matrix of second partial derivatives $\nabla_{\mathbf{x}}^2 \mathbb{E}[y]$ equals $2\mathbf{B}$ ( since $\partial^2 (B_{11}x_1^2)/\partial x_1^2 = 2 B_{11} = 2\beta_{11}$ and $\partial^2 (2 B_{12}x_1 x_2)/\partial x_1 \partial x_2 = 2 B_{12} = \beta_{12}$ ). Forgetting to divide $\beta_{ij}$ by $2$ when forming $\mathbf{B}$ doubles all cross-curvatures and shifts the stationary optimum in Chapter 09 to the wrong operating recipe.
#
# ### Anatomy of a Central Composite Design and 3-Line Proof of Rotatability
#
# A Central Composite Design builds its $N \times k$ coordinate matrix $\mathbf{X}$ ( $N = n_F + 2k + n_C$ ) by stacking three symmetric blocks:
#
# | Block | Run count | Example coordinates ( $k = 2$ ) | Distance from origin $\rho = \lVert\mathbf{x}\rVert_2$ | Role in fitting Equation (7.1) |
# | :--- | :---: | :---: | :---: | :--- |
# | **1. Factorial core** | $n_F$ | $(-1,-1), (+1,-1), (-1,+1), (+1,+1)$ | $\sqrt{k}$ ( $\sqrt{2}$ for $k=2$ ) | Estimates linear $\beta_j$ and all two-factor interactions $\beta_{ij}$ |
# | **2. Axial ( "star" ) points** | $2k$ | $(-\alpha, 0), (+\alpha, 0), (0, -\alpha), (0, +\alpha)$ | $\alpha$ | Provides levels $\pm\alpha$ and $0$ to separate individual $\beta_{11}, \dots, \beta_{kk}$ |
# | **3. Center replicates** | $n_C$ | $(0, 0)$ repeated $n_C$ times | $0$ | Anchors intercept $\beta_0$, flattens interior variance, supplies pure error |
#
# *(Note: For $k \ge 5$, the factorial core need not be the full $2^k$ cube; any Resolution V fraction $2^{k-q} _{\mathrm{V}}$ keeps all main effects and two-factor interactions unaliased while cutting $n_F$ in half or better.)*
#
# By $\pm$ sign symmetry of the Resolution $\ge \mathrm{V}$ factorial and axial stars, all odd design moments up to fourth order vanish identically ( $\sum_u x_{ui} = \sum_u x_{ui}^3 = \sum_u x_{ui}^2 x_{uj} = \sum_u x_{ui}x_{uj}x_{ul}x_{um} = 0$ ). Summing powers across the three blocks gives the three non-zero even moments: $\sum_{u=1}^N x_{ui}^2 = n_F(1)^2 + 2(\alpha)^2 + 0 = n_F + 2\alpha^2$, $\sum_{u=1}^N x_{ui}^4 = n_F(1)^4 + 2(\alpha)^4 + 0 = n_F + 2\alpha^4$, and $\sum_{u=1}^N x_{ui}^2 x_{uj}^2 = n_F(1)(1) + 0 + 0 = n_F$ for $i \neq j$ ( because at least one coordinate is zero on every axial and center run ).
#
# **Why does rotatability require the 3-to-1 fourth-moment ratio and** $\alpha_{\mathrm{rot}} = n_F^{1/4}$?
# Box & Hunter (1957) defined a design as **rotatable** when the prediction variance $\operatorname{Var}[\hat{y}(\mathbf{x})] = \sigma^2 \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ depends strictly on radial distance $\rho = \lVert \mathbf{x} \rVert_2$ —meaning that rotating the coordinate axes by any angle $\theta$ leaves $\mathbf{M}^\top \mathbf{M}$ completely unchanged. You can prove the fourth-moment condition in three lines for $k = 2$:
#
# 1. Rotate the coded axes by an arbitrary angle $\theta$, so the new first coordinate is $x_{u1}' = x_{u1}\cos\theta + x_{u2}\sin\theta$.
# 2. Expand $(x_{u1}')^4$ by the binomial theorem and sum over $u = 1, \dots, N$ ( using $\sum x_{u1}^3 x_{u2} = \sum x_{u1} x_{u2}^3 = 0$ and $\sum x_{u2}^4 = \sum x_{u1}^4$ ):
#    $$\sum_{u=1}^N (x_{u1}')^4 = (\cos^4\theta + \sin^4\theta)\sum_{u=1}^N x_{u1}^4 + 6\cos^2\theta\sin^2\theta\sum_{u=1}^N x_{u1}^2 x_{u2}^2.$$
# 3. Substitute the identity $1 = (\cos^2\theta + \sin^2\theta)^2 = \cos^4\theta + \sin^4\theta + 2\cos^2\theta\sin^2\theta$: the right-hand side equals $1 \cdot \sum_{u=1}^N x_{u1}^4$ for *every* angle $\theta$ **if and only if** the coefficient of $\cos^2\theta\sin^2\theta$ matches $2\sum x_{u1}^4$, namely $6\sum x_{u1}^2 x_{u2}^2 = 2\sum x_{u1}^4$:
#
# $$
# \sum_{u=1}^N x_{ui}^4 = 3\sum_{u=1}^N x_{ui}^2 x_{uj}^2 \iff n_F + 2\alpha^4 = 3 n_F \iff 2\alpha^4 = 2 n_F \iff \alpha_{\mathrm{rot}} = n_F^{1/4}. \tag{7.3}
# $$
#
# Two alternative choices of $\alpha$ address specific algebraic or equipment goals:
#
# - **Orthogonal quadratic coding** ( $\alpha_{\mathrm{orth}}$ ): Mean-centered pure-quadratic columns $\tilde{q} _{ui} = x_{ui}^2 - (n_F + 2\alpha^2)/N$ satisfy $\sum_{u=1}^N \tilde{q} _{ui}\tilde{q} _{uj} = n_F - (n_F + 2\alpha^2)^2 / N$. Setting that inner product to zero decouples $\hat{\beta} _{11}, \dots, \hat{\beta} _{kk}$ into orthogonal estimates.
# - **Face-centered cuboidal bounds** ( $\alpha_{\mathrm{face}} = 1.0$ ): When $x_j = \pm 1$ already sits against hard physical equipment limits ( maximum heater wattage, relief-valve trip pressure, or zero concentration floor ) so $\pm\alpha_{\mathrm{rot}}$ cannot be run, setting $\alpha = 1$ pulls the axial stars onto the centers of the cube faces, requiring only *three* levels $\{-1, 0, +1\}$ per factor:
#
# $$
# \alpha_{\mathrm{orth}} = \sqrt{\frac{\sqrt{N n_F} - n_F}{2}}, \qquad \alpha_{\mathrm{face}} = 1.0. \tag{7.4}
# $$
#
# ### Why Omitting Center Runs Breaks Pure-Quadratic Estimation
#
# A common beginner question is: *"Why spend $4$ or $5$ runs repeating the exact same center point $(0, \dots, 0)$? Couldn't we drop $n_C$ to $0$ and save five batches?"*
#
# Check what happens to the squared radius $\sum_{j=1}^k x_{uj}^2$ on a $k = 2$ rotatable CCD ( $n_F = 4$, $\alpha = 4^{1/4} = \sqrt{2}$ ) when $n_C = 0$:
# - On all $4$ corner runs $(\pm 1, \pm 1)$, $x_{u1}^2 + x_{u2}^2 = 1 + 1 = 2$.
# - On all $4$ axial runs $(\pm\sqrt{2}, 0)$ and $(0, \pm\sqrt{2})$, $x_{u1}^2 + x_{u2}^2 = 2 + 0 = 2$.
#
# Without center points, **every single run lies on the exact same circle** of radius $\sqrt{2}$. Consequently, column $\mathbf{x} _1^2$ plus column $\mathbf{x} _2^2$ equals $2\mathbf{1} _8$ ( twice the intercept column ) on every row: the $8 \times 6$ design matrix $\mathbf{M}$ loses rank ( $\operatorname{rank}(\mathbf{M}) = 5 < 6$ ) and $(\mathbf{M}^\top \mathbf{M})$ is *strictly non-invertible*. Geometrically, trying to fit a parabolic dome from 8 points all standing on one ring is like trying to infer how high a circus tent peaks in the middle when you only measured the height of the outer ring poles. Even for $k = 3$ where corner radius $\sqrt{3} \approx 1.732$ differs slightly from star radius $8^{1/4} \approx 1.682$ ( $\rho^2 = 3.00$ vs. $2.83$ ), omitting center runs leaves $\sum \mathbf{x} _j^2$ almost collinear with $\mathbf{1} _N$, inflating $\operatorname{Var}(\hat{\beta} _0)$ at the center by orders of magnitude. Including $n_C = 3$ to $6$ center runs at $\rho^2 = 0$ simultaneously breaks this collinearity, holds prediction error flat across the unit sphere (*uniform precision*), and provides model-free pure error.
#
# ### Lack-of-Fit vs. Pure-Error ANOVA and Physical Intuition for Leverage & PRESS
#
# Two diagnostic tools protect you from trusting an inadequate or overfitted second-order polynomial:
#
# 1. **Orthogonal Lack-of-Fit ( LOF ) Partitioning:** Suppose $N$ total runs visit $G < N$ distinct factor coordinate sites, with $n_g \ge 1$ replicates at site $g$ ( $\sum_{g=1}^G n_g = N$ ). On a standard CCD where only the center is replicated $n_C$ times, $G = n_F + 2k + 1$ and $N - G = n_C - 1$. The OLS residual sum of squares $SS_E = \lVert \mathbf{y} - \hat{\mathbf{y}} \rVert_2^2$ ( $N - p$ df ) splits into two independent components:
#    - **Pure Error** ( $SS_{\mathrm{PE}}$, $df_{\mathrm{PE}} = N - G$ ): Variation among true replicates executed at *identical* factor settings. No algebraic polynomial—quadratic, cubic, or tenth-degree—can ever predict two different numbers at the exact same $\mathbf{x}$, so $MS_{\mathrm{PE}} = SS_{\mathrm{PE}} / (N - G)$ estimates $\sigma^2$ without model bias.
#    - **Lack of Fit** ( $SS_{\mathrm{LOF}} = SS_E - SS_{\mathrm{PE}}$, $df_{\mathrm{LOF}} = G - p$ ): Weighted squared discrepancies between the $G$ distinct site averages $\bar{y} _g$ and the fitted quadratic surface $\hat{y}(\mathbf{x} _g)$. If a quadratic surface truly describes the physics, $\mathbb{E}[MS_{\mathrm{LOF}}] = \sigma^2$ as well, so the ratio $F_{\mathrm{LOF}}$ follows a central F-distribution:
#
# $$
# SS_{\mathrm{PE}} = \sum_{g=1}^G \sum_{m=1}^{n_g} (y_{gm} - \bar{y}_g)^2, \qquad F_{\mathrm{LOF}} = \frac{SS_{\mathrm{LOF}} / (G - p)}{SS_{\mathrm{PE}} / (N - G)} \sim F_{G - p, N - G}. \tag{7.5}
# $$
#
# 2. **Hat-Matrix Leverage and Allen's Leave-One-Out PRESS:** Ordinary $R^2 = 1 - SS_E / SS_{\mathrm{tot}}$ always increases when you add parameters: fitting $p = 10$ terms to $N = 15$ runs can yield $R^2 > 0.90$ on pure noise. Why? Write the fitted vector as $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$, where $\mathbf{H} = \mathbf{M}(\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{M}^\top$ is the $N \times N$ *hat matrix*. Its `u`-th diagonal entry $h_{uu} = \partial \hat{y} _u / \partial y_u \in [1/N, 1)$ is the *leverage* of run $u$ ( with $\sum_{u=1}^N h_{uu} = p$ ):
#    - Physically, if a high-leverage boundary corner or star run has $h_{uu} = 0.67$, that single data point **pulls the fitted surface two-thirds of the way toward its own measurement error**, leaving an artificially small ordinary residual $e_u = y_u - \hat{y} _u = (1 - 0.67)(\text{leave-one-out error})$.
#    - By the Sherman-Morrison-Woodbury rank-one update identity, if you delete run $u$, refit the 10-term polynomial to the remaining $N - 1$ runs, and predict run $u$ out-of-sample as $\hat{y} _{u,(-u)}$, the exact leave-one-out error amplifies $e_u$ by $1 / (1 - h_{uu})$ ( e.g. $e_u / (1 - 0.67) = 3 e_u$, squaring to $9 e_u^2$ )—without actually refitting the model $N$ times. Summing these squared leave-one-out errors defines Allen's (1974) **Prediction Error Sum of Squares ( PRESS )** and *predictive R-squared* $R_{\mathrm{pred}}^2$:
#
# $$
# y_u - \hat{y}_{u,(-u)} = \frac{e_u}{1 - h_{uu}}, \qquad \mathrm{PRESS} = \sum_{u=1}^N \left(\frac{e_u}{1 - h_{uu}}\right)^2, \qquad R_{\mathrm{pred}}^2 = 1 - \frac{\mathrm{PRESS}}{\sum_{u=1}^N (y_u - \bar{y})^2}. \tag{7.6}
# $$
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $x_j, \alpha$ | Coded factor coordinate and axial star distance | Dimensionless; $\alpha \in \{1, n_F^{1/4}, \alpha_{\mathrm{orth}}\}$ |
# | $p$ | Second-order parameter count $(k+1)(k+2)/2$ | Positive integer ( $6$ for $k=2$; $10$ for $k=3$ ) |
# | $\beta_0, \mathbf{b}, \mathbf{B}$ | Intercept, linear slope vector, and symmetric quadratic matrix | Response units; $B_{ij} = \beta_{ij}/2$ for $i \neq j$ |
# | $\mathbf{M}, \mathbf{f}(\mathbf{x})$ | Design model matrix ( $N \times p$ ) and monomial basis vector | Dimensionless monomials |
# | $G, SS_{\mathrm{PE}}, SS_{\mathrm{LOF}}$ | Distinct design sites, pure-error SS, and lack-of-fit SS | Integer; squared response units |
# | $h_{uu}, \mathrm{PRESS}, R_{\mathrm{pred}}^2$ | Leverage of run $u$, LOO error sum of squares, and predictive $R^2$ | $h_{uu} \in [1/N, 1)$; squared units; $(-\infty, 1]$ |
#
# ### Worked Arithmetic Example: Axial Distances and Pure-Error SS for $k = 2$
#
# On Montgomery's $k = 2$ reactor CCD with $n_F = 4$ corners, $2k = 4$ axial runs, and $n_C = 5$ center runs ( $N = 13$ total runs, $G = 4 + 4 + 1 = 9$ distinct geometric sites, $p = 6$ parameters ):
#
# - **Rotatable and orthogonal axial distances:** Equation (7.3) gives $\alpha_{\mathrm{rot}} = 4^{1/4} = \sqrt{2} \approx 1.4142$, checking fourth moments $\sum x_1^4 = 4(1)^4 + 2(\sqrt{2})^4 + 0 = 4 + 8 = 12 = 3(4) = 3\sum x_1^2 x_2^2$. Equation (7.4) gives $\alpha_{\mathrm{orth}} = \sqrt{(\sqrt{13 \times 4} - 4)/2} = \sqrt{(7.2111 - 4)/2} = 1.2671$.
# - **Pure-error sum of squares:** The five center batches at $(85\ \mathrm{min}, 175\ \mathrm{^\circ C})$ record $\{79.9, 80.3, 80.0, 79.7, 79.8\}\ \mathrm{wt\%}$ with sample mean $\bar{y} _C = 79.94\ \mathrm{wt\%}$. Summing squared deviations gives $SS_{\mathrm{PE}} = (-0.04)^2 + (0.36)^2 + (0.06)^2 + (-0.24)^2 + (-0.14)^2 = 0.0016 + 0.1296 + 0.0036 + 0.0576 + 0.0196 = 0.2120\ \mathrm{wt\%^2}$ on $df_{\mathrm{PE}} = 13 - 9 = 4$ df, or $MS_{\mathrm{PE}} = 0.2120 / 4 = 0.0530\ \mathrm{wt\%^2}$ ( $\hat{\sigma} _{\mathrm{pure}} = 0.230\ \mathrm{wt\%}$ ), leaving $df_{\mathrm{LOF}} = G - p = 9 - 6 = 3$ degrees of freedom to test quadratic Lack of Fit.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before invoking `rsm.second_order_fit`, we build the six-column $k = 2$ polynomial model matrix, SVD least-squares solver, exact SVD leverage vector `hat = np.sum(U * U, axis=1)` ( since $\mathbf{H} = \mathbf{U}\mathbf{U}^\top$ when $\mathbf{M} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ ), Allen's $\mathrm{PRESS}$, and Lack-of-Fit decomposition in pure NumPy. We assert machine-precision agreement with `engdoe` and confirm the exact rank drop from $6$ to $5$ when center runs are removed from the $k = 2$ rotatable CCD.

# %%
from engdoe import datasets, factorial as fa, linmod, models, rsm, special as sf


def fit_second_order_2d_scratch(X: np.ndarray, y: np.ndarray) -> dict:
    """Transparent k = 2 second-order OLS, PRESS, and Lack-of-Fit decomposition."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    M = np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] * X[:, 1], X[:, 0] ** 2, X[:, 1] ** 2])
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    coef = Vt.T @ ((U.T @ y) / s)
    resid = y - M @ coef
    hat = np.sum(U * U, axis=1)
    rss = float(resid @ resid)
    tss = float(np.sum((y - y.mean()) ** 2))
    press = float(np.sum((resid / (1.0 - hat)) ** 2))

    _, inv = np.unique(np.round(X, 8), axis=0, return_inverse=True)
    ss_pe, df_pe = 0.0, 0
    for grp in np.unique(inv):
        yg = y[inv == grp]
        if len(yg) > 1:
            ss_pe += float(np.sum((yg - yg.mean()) ** 2))
            df_pe += len(yg) - 1
    df_resid = len(y) - M.shape[1]
    df_lof = df_resid - df_pe
    ss_lof = rss - ss_pe
    f_lof = (ss_lof / df_lof) / (ss_pe / df_pe)
    return {
        "coef": coef,
        "rss": rss,
        "press": press,
        "r2_pred": 1.0 - press / tss,
        "ss_pe": ss_pe,
        "ss_lof": ss_lof,
        "F_lof": f_lof,
        "p_lof": float(sf.f_sf(f_lof, df_lof, df_pe)),
    }


mc = models.montgomery_chemical_ccd()
s_fit = fit_second_order_2d_scratch(mc["X"], mc["y"])
p_fit = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])

assert np.allclose(s_fit["coef"], p_fit["coef"], atol=1e-13)
assert np.isclose(s_fit["ss_pe"], 0.2120, atol=1e-12), "Pure-error SS must match hand-computed 0.2120 wt%^2"
assert np.isclose(s_fit["press"], p_fit["press"], rtol=1e-13)
assert np.isclose(s_fit["F_lof"], p_fit["anova"]["lack_of_fit"]["F"], rtol=1e-13)

# Verify orthogonal alpha formula and exact rank drop (5 < 6) when n_C = 0 on exact rotatable k = 2 CCD
ccd_orth = rsm.central_composite(2, "orthogonal", n_center=5)
assert np.isclose(ccd_orth["alpha"], np.sqrt((np.sqrt(13.0 * 4.0) - 4.0) / 2.0), atol=1e-14)
X_nc0 = rsm.central_composite(2, "rotatable", n_center=0)["X"]
M_nc0 = linmod.polynomial_matrix(X_nc0, linmod.polynomial_terms(2, 2))
assert np.linalg.matrix_rank(M_nc0) == 5, "Equiradial k=2 rotatable CCD with n_C=0 must have rank 5 < 6"

# Verify off-diagonal B_12 = beta_12 / 2 convention
b0_mc, b_mc, B_mc = rsm.coefficient_matrices(p_fit)
assert np.isclose(B_mc[0, 1], 0.5 * p_fit["coef"][3], atol=1e-15)

table(
    [(nm, c, se, t_v, pv) for nm, c, se, t_v, pv in zip(p_fit["names"], p_fit["coef"], p_fit["se"], p_fit["t"], p_fit["p"])],
    ["Model term", "Coefficient [wt%]", "SE [wt%]", "t-ratio [-]", "p-value [-]"],
    fmt="%.4f",
)
print(
    f"R^2 = {p_fit['r2']:.4f}, R^2_adj = {p_fit['adj_r2']:.4f}, R^2_pred = {p_fit['r2_pred']:.4f}, "
    f"PRESS = {p_fit['press']:.4f} wt%^2; Lack-of-Fit F = {s_fit['F_lof']:.3f} (p = {s_fit['p_lof']:.3f})"
)

# %% [markdown]
# **Walkthrough of Montgomery's parameter table above:**
# - **Intercept `I`** ( $+79.9400 \pm 0.1191\ \mathrm{wt\%}$ ): Equals the exact mean of the 5 center runs at $(85\ \mathrm{min}, 175\ \mathrm{^\circ C})$.
# - **Linear slopes `x1` and `x2`** ( $+0.9951\ \mathrm{wt\%}, p = 0.0000$ and $+0.5152\ \mathrm{wt\%}, p = 0.0009$ ): Both positive and small compared with typical hillside slopes, showing that the optimum lies slightly northeast of the center $(0, 0)$ inside the experimental circle.
# - **Pure-quadratic curvatures `x1^2` and `x2^2`** ( $-1.3764\ \mathrm{wt\%}, p = 0.0000$ and $-1.0013\ \mathrm{wt\%}, p = 0.0000$ ): Both strongly negative ( $|t| > 9.9$ ), proving that yield bends downward in both time and temperature around an enclosed dome peak, while the cross-product `x1*x2` ( $+0.2500\ \mathrm{wt\%}, p = 0.1025$ ) introduces only a mild diagonal tilt. Notice that $R^2 = 0.9827$, $R_{\mathrm{adj}}^2 = 0.9704$, and $R_{\mathrm{pred}}^2 = 0.9181$ sit within $0.07$ of one another—confirming strong out-of-sample predictive stability.
#
# > **Numerical Watch-Outs:**
# > 1. **Rounded textbook stars hide an exact singularity behind huge condition numbers:** In `models.montgomery_chemical_ccd()`, the published axial coordinate rounds $\sqrt{2}$ to `1.414`, so $1.414^2 = 1.999396$ differs from $2.000000$ by $6 \times 10^{-4}$. If you omit the 5 center runs on rounded data ( Exercise 1 ), NumPy will not throw a hard `LinAlgError`; instead it solves a near-singular system with condition number $> 1.4 \times 10^4$, blowing up $\mathrm{SE}(\hat{\beta} _0)$ from $0.119\ \mathrm{wt\%}$ to $74.9\ \mathrm{wt\%}$ and hallucinating $\hat{\beta} _0 \approx -1164\ \mathrm{wt\%}$. Always include $n_C \ge 3$ center runs.
# > 2. **Off-diagonal Hessian half-factor:** Notice in the table above that `x1*x2` has regression coefficient $\hat{\beta} _{12} = +0.2500\ \mathrm{wt\%}$, whereas `B_mc[0, 1]` asserted above equals $+0.1250\ \mathrm{wt\%}$. Always call `rsm.coefficient_matrices(fit)` before doing matrix calculus.
# > 3. **Boundary leverage amplification in PRESS:** On a $k = 3$ rotatable CCD ( $N = 20, p = 10$ ), factorial corners carry leverage $h_{uu} = 0.67$ and axial stars carry $h_{uu} = 0.61$, multiplying their squared residuals in Equation (7.6) by $(1 - h_{uu})^{-2} \approx 6.6$ to $9.2$. Always check $R_{\mathrm{pred}}^2$ alongside ordinary $R^2$ so a single mis-executed star run does not quietly warp your quadratic contours.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Concave Reactor Yield Surface and How to Read a Lack-of-Fit ANOVA Table
#
# Let us print the full ANOVA decomposition for Montgomery's reactor CCD, map both predicted yield contours and the standard error of the fitted mean $\mathrm{SE}[\hat{y}(\mathbf{u})]$ back into physical reactor units ( $u_1 = 85 + 5x_1\ \mathrm{min}$, $u_2 = 175 + 5x_2\ \mathrm{^\circ C}$ ), and verify the interior yield optimum.

# %%
print(linmod.anova_table(p_fit["anova"]))
ca_mc = rsm.canonical_analysis(p_fit)
u_stat = np.array([85.0, 175.0]) + 5.0 * ca_mc["stationary_point"]
assert ca_mc["nature"] == "maximum"
assert np.allclose(ca_mc["stationary_point"], [0.389, 0.306], atol=2e-3)

x1_lin = np.linspace(-1.94, 1.94, 90)
x2_lin = np.linspace(-2.50, 1.80, 95)
X1g, X2g = np.meshgrid(x1_lin, x2_lin)
U1g, U2g = 85.0 + 5.0 * X1g, 175.0 + 5.0 * X2g
grid_coded = np.column_stack([X1g.ravel(), X2g.ravel()])
pred_mc = linmod.predict(p_fit, linmod.polynomial_matrix(grid_coded, p_fit["terms"]))

U_pts = np.array([85.0, 175.0]) + 5.0 * mc["X"]
theta = np.linspace(0.0, 2.0 * np.pi, 180)
r_star = 5.0 * np.sqrt(2.0)

fig, axes = figure(1, 2, width=7.8, height=3.6)

ax0 = axes[0]
cf0 = ax0.contourf(U1g, U2g, pred_mc["mean"].reshape(X1g.shape), levels=15, cmap=JOSEY_CMAP)
cs0 = ax0.contour(U1g, U2g, pred_mc["mean"].reshape(X1g.shape), levels=8, colors=COLORS["ink"], linewidths=0.55, alpha=0.6)
ax0.clabel(cs0, fmt="%.1f", fontsize=7.1)
ax0.plot(85.0 + r_star * np.cos(theta), 175.0 + r_star * np.sin(theta), ":", color=COLORS["ink"], lw=1.1)
ax0.scatter(U_pts[:4, 0], U_pts[:4, 1], marker="s", s=32, color=COLORS["cobalt"], zorder=5, label=r"$2^2$ corners")
ax0.scatter(U_pts[4:8, 0], U_pts[4:8, 1], marker="D", s=32, color=COLORS["plum"], zorder=5, label=r"Axial ($\pm 1.414$)")
ax0.scatter([85.0], [175.0], marker="o", s=42, color=COLORS["ink"], zorder=5, label=r"Center ($n_C = 5$)")
ax0.scatter([u_stat[0]], [u_stat[1]], marker="*", s=110, color=COLORS["carmine"], edgecolor="white", linewidth=0.7, zorder=6, label="Optimum")
ax0.set_xlim(75.3, 94.7)
ax0.set_ylim(162.5, 184.0)
ax0.set_aspect("equal")
panel_label(ax0, "(a)", "Fitted reactor yield surface")
ax0.set_xlabel(r"Reaction time $u_1$ (min)")
ax0.set_ylabel(r"Reaction temperature $u_2$ ($^{\circ}\mathrm{C}$)")
ax0.legend(loc="lower left", ncol=2, fontsize=6.5, columnspacing=0.7, handletextpad=0.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
cb0 = fig.colorbar(cf0, ax=ax0, shrink=0.86, pad=0.02)
cb0.set_label("Predicted yield (wt%)")

ax1 = axes[1]
se_map = pred_mc["se_mean"].reshape(X1g.shape)
cf1 = ax1.contourf(U1g, U2g, se_map, levels=15, cmap=JOSEY_CMAP)
cs1 = ax1.contour(U1g, U2g, se_map, levels=[0.12, 0.14, 0.18, 0.24, 0.32], colors=COLORS["ink"], linewidths=0.55, alpha=0.65)
ax1.clabel(cs1, fmt="%.2f", fontsize=7.1)
ax1.plot(85.0 + r_star * np.cos(theta), 175.0 + r_star * np.sin(theta), ":", color=COLORS["ink"], lw=1.1, label=r"Star circle ($\rho = \alpha$)")
ax1.scatter(U_pts[:, 0], U_pts[:, 1], s=18, color=COLORS["ink"], zorder=5, label="CCD support sites")
ax1.set_xlim(75.3, 94.7)
ax1.set_ylim(162.5, 184.0)
ax1.set_aspect("equal")
panel_label(ax1, "(b)", r"Rotatable $\mathrm{SE}[\hat{y}]$ map")
ax1.set_xlabel(r"Reaction time $u_1$ (min)")
ax1.set_ylabel(r"Reaction temperature $u_2$ ($^{\circ}\mathrm{C}$)")
ax1.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
cb1 = fig.colorbar(cf1, ax=ax1, shrink=0.86, pad=0.02)
cb1.set_label("SE of fitted mean (wt%)")

show_figure(fig, "ch07_montgomery_ccd_surface")

# %% [markdown]
# ### Self-Study Guide: How to Read Every Row of the Lack-of-Fit ANOVA Table Above
#
# If you are learning response-surface ANOVA independently, trace the five rows printed by `linmod.anova_table` above so every degree of freedom (`df`), sum of squares (`SS`), mean square (`MS = SS / df`), and `p`-value clicks into place:
#
# 1. **`total` (`df = 12`, `SS = 28.743`):** Across $N = 13$ batches, subtracting the overall mean leaves $N - 1 = 12$ total degrees of freedom and $28.743\ \mathrm{wt\%^2}$ of total yield variation.
# 2. **`regression` (`df = 5`, `SS = 28.247`, `MS = 5.6493`):** Fitting $p = 6$ second-order parameters spends $1$ df on the intercept and $p - 1 = 5$ df on the five active basis terms $(x_1, x_2, x_1 x_2, x_1^2, x_2^2)$, explaining $28.247 / 28.743 = 98.27\%$ of total variation ( $R^2 = 0.9827$ ).
# 3. **`residual` (`df = 7`, `SS = 0.49637`, `MS = 0.07091`):** What the 6-parameter quadratic surface leaves unexplained has $N - p = 13 - 6 = 7$ df, and splits additively into the next two indented sub-rows ( notice $3 + 4 = 7$ df and $0.28437 + 0.212 = 0.49637$ ):
#    - **`pure error` (`df = 4`, `SS = 0.212`, `MS = 0.053`):** Computed strictly from the $n_C = 5$ true center replicates ( $n_C - 1 = 4$ df, matching our hand calculation $0.2120 / 4 = 0.0530\ \mathrm{wt\%^2}$ ). This is our model-free benchmark for genuine batch-to-batch noise $\sigma^2$.
#    - **`lack of fit` (`df = 3`, `SS = 0.28437`, `MS = 0.094791`):** The 13 runs occupy $G = 9$ distinct $(u_1, u_2)$ locations ( $4$ corners + $4$ stars + $1$ center ). Fitting a $p = 6$ parameter surface across $G = 9$ distinct site means leaves $G - p = 9 - 6 = 3$ degrees of freedom where systematic cubic or higher-order surface bending could show up.
# 4. **Crucial Rule on Opposite p-Value Directions:** Notice the two F-tests printed below the table—beginners frequently read the second one backwards:
#    - **Regression F-test (`F = 5.6493 / 0.07091 = 79.67`, `p = 5.15e-06`):** Tests $H_0:\text{surface is completely flat}$. Here a *tiny p-value* ( $p \ll 0.05$ ) is *good news*, proving that our reactor controls genuinely move yield.
#    - **Lack-of-Fit F-test (`F = 0.094791 / 0.0530 = 1.789`, `p = 0.289`):** Tests $H_0:\text{quadratic Taylor surface has zero systematic bias}$. Here a *large p-value* ( $p = 0.289 > 0.05$ ) is *good news*: it tells us that `MS_LOF` ( $0.095$ ) is statistically indistinguishable from pure batch noise `MS_PE` ( $0.053$ ), so no cubic terms or variable transformations are needed.
#
# ### Three-Factor Polymer Melt Viscosity CCD: Saddle Geometry and PRESS Cross-Validation
#
# Not every second-order fit encloses a summit dome. Next we fit the $p = 10$ parameter quadratic surface to the 20-run rotatable CCD in `viscosity_ccd.csv` ( $k = 3$ factors: coded temperature $T$, shear rate $S$, and additive $A$; $\alpha = 8^{1/4} \approx 1.682$; $n_C = 6$ center runs ) and audit both its Lack-of-Fit ANOVA table and leave-one-out cross-validation predictions $\hat{y} _{u,(-u)} = y_u - e_u / (1 - h_{uu})$.

# %%
vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
Xv = vc[["temperature", "shear", "additive"]].to_numpy(dtype=float)
yv = vc["viscosity"].to_numpy(dtype=float)
fit_v = rsm.second_order_fit(Xv, yv, ["T", "S", "A"])
ca_v = rsm.canonical_analysis(fit_v)

assert ca_v["nature"] == "saddle", "Polymer viscosity CCD must classify as an indefinite saddle surface"
assert fit_v["anova"]["lack_of_fit"]["p"] > 0.10, "Quadratic model should show adequate lack-of-fit p > 0.10"
assert fit_v["r2_pred"] > 0.75, f"Expected predictive R^2 > 0.75 on viscosity CCD, got {fit_v['r2_pred']:.3f}"

table(
    [(nm, c, se, pv) for nm, c, se, pv in zip(fit_v["names"], fit_v["coef"], fit_v["se"], fit_v["p"])],
    ["Viscosity term", "Coefficient [mPa s]", "SE [mPa s]", "p-value [-]"],
    fmt="%.3f",
)
print(linmod.anova_table(fit_v["anova"]))
print(
    f"Viscosity R^2 = {fit_v['r2']:.4f}, R^2_pred = {fit_v['r2_pred']:.4f}; "
    f"canonical eigenvalues = {ca_v['eigenvalues'].round(3)} -> {ca_v['nature']}"
)

# Slice at additive x3 = 0 and LOO cross-validation parity
t_lin = np.linspace(-1.92, 1.92, 85)
Tg, Sg = np.meshgrid(t_lin, t_lin)
grid_v = np.column_stack([Tg.ravel(), Sg.ravel(), np.zeros(Tg.size)])
z_visc = (linmod.polynomial_matrix(grid_v, fit_v["terms"]) @ fit_v["coef"]).reshape(Tg.shape)
y_loo = yv - fit_v["resid"] / (1.0 - fit_v["hat"])

fig, axes = figure(1, 2, width=7.8, height=3.6)

ax0 = axes[0]
cfv = ax0.contourf(Tg, Sg, z_visc, levels=16, cmap=JOSEY_CMAP)
csv = ax0.contour(Tg, Sg, z_visc, levels=9, colors=COLORS["ink"], linewidths=0.55, alpha=0.6)
ax0.clabel(csv, fmt="%.0f", fontsize=7.1)
in_plane = np.isclose(Xv[:, 2], 0.0)
ax0.scatter(Xv[in_plane, 0], Xv[in_plane, 1], color=COLORS["ink"], s=24, zorder=5, label=r"Runs in $A = 0$ plane")
ax0.scatter(
    Xv[~in_plane, 0],
    Xv[~in_plane, 1],
    marker="s",
    facecolors="none",
    edgecolors=COLORS["cobalt"],
    s=30,
    zorder=5,
    label=r"Projected $A = \pm 1$",
)
ax0.set_xlim(-1.92, 1.92)
ax0.set_ylim(-1.92, 1.92)
ax0.set_aspect("equal")
panel_label(ax0, "(a)", r"Viscosity saddle slice ($A = 0$)")
ax0.set_xlabel(r"Coded melt temperature $T$")
ax0.set_ylabel(r"Coded shear rate $S$")
ax0.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
cbv = fig.colorbar(cfv, ax=ax0, shrink=0.86, pad=0.02)
cbv.set_label(r"Predicted viscosity ($\mathrm{mPa\cdot s}$)")

ax1 = axes[1]
lims = [float(min(yv.min(), y_loo.min())) - 4.5, float(max(yv.max(), y_loo.max())) + 4.5]
ax1.plot(lims, lims, "--", color=COLORS["muted"], lw=1.2, label="1:1 parity")
ax1.scatter(yv[:8], y_loo[:8], marker="s", s=32, color=COLORS["cobalt"], zorder=4, label=r"Factorial LOO ($h = 0.67$)")
ax1.scatter(yv[8:14], y_loo[8:14], marker="D", s=32, color=COLORS["crimson"], zorder=5, label=r"Axial LOO ($h = 0.61$)")
ax1.scatter(yv[14:], y_loo[14:], marker="o", s=32, color=COLORS["cerulean"], zorder=4, label=r"Center LOO ($h = 0.17$)")
panel_label(ax1, "(b)", rf"LOO parity ($R_{{\mathrm{{pred}}}}^2 = {fit_v['r2_pred']:.3f}$)")
ax1.set_xlim(lims)
ax1.set_ylim(lims)
ax1.set_aspect("equal")
ax1.set_xlabel(r"Measured viscosity ($\mathrm{mPa\cdot s}$)")
ax1.set_ylabel(r"Leave-one-out predicted ($\mathrm{mPa\cdot s}$)")
ax1.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch07_viscosity_saddle_and_diagnostics")

# %% [markdown]
# **Walkthrough of the polymer melt viscosity fit above:**
# - Look immediately at the pure-quadratic rows `T^2` and `S^2`: melt temperature has **negative** pure-quadratic curvature ( $\hat{\beta} _{TT} = -4.825 \pm 0.906\ \mathrm{mPa \cdot s}, p = 0.0003$ ), whereas extruder shear rate has *positive* pure-quadratic curvature ( $\hat{\beta} _{SS} = +5.565 \pm 0.906\ \mathrm{mPa \cdot s}, p = 0.0001$ ), coupled by a significant cross-product interaction `TS` ( $\hat{\beta} _{TS} = +4.019 \pm 1.216\ \mathrm{mPa \cdot s}, p = 0.0079$ ), while additive $A$ exhibits weak linear slope ( $p = 0.236$ ) and borderline negative curvature ( $\hat{\beta} _{AA} = -1.878\ \mathrm{mPa \cdot s}, p = 0.065$ ).
# - Checking the ANOVA table using our opposite-`p`-value rule confirms both strong physical signal ( Regression $F = 25.27, p = 9.99 \times 10^{-6}$ ) and clean quadratic adequacy: across $N = 20$ runs on $G = 8 + 6 + 1 = 15$ distinct sites, `residual` (`df = 10`) partitions into `lack of fit` (`df = 15 - 10 = 5`, `MS = 14.686`) and `pure error` (`df = 6 - 1 = 5`, `MS = 8.966`), yielding $F_{\mathrm{LOF}} = 1.638$ with large $p = 0.301 > 0.05$. Because `p_LOF` is non-significant and $R_{\mathrm{pred}}^2 = 0.779$, the opposite-signed curvatures ( eigenvalues $-5.234, -1.880, +5.976\ \mathrm{mPa \cdot s}$ ) represent genuine saddle rheology rather than polynomial underfitting.
#
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch07_montgomery_ccd_surface`, left, Tier 3 textbook benchmark on `montgomery_chemical_ccd`):**
#   Closed elliptical yield contours enclose an interior maximum ( carmine star ) at $u_1^{\ast} = 86.95\ \mathrm{min}$ and $u_2^{\ast} = 176.53\ \mathrm{^\circ C}$ ( coded $(0.389, 0.306)$ ) with predicted yield $80.21\ \mathrm{wt\%}$, well inside the dotted circle of radius $\alpha = \sqrt{2}$ ( $7.07\ \mathrm{min}$ and $7.07\ \mathrm{^\circ C}$ ) carrying all eight perimeter runs.
# - **Figure 1b (`ch07_montgomery_ccd_surface`, right):**
#   Contours of $\mathrm{SE}[\hat{y}(\mathbf{u})]$ form exact concentric circles centered at $(85\ \mathrm{min}, 175\ \mathrm{^\circ C})$, providing a direct visual proof of Box & Hunter rotatability. Notice how the five center runs hold $\mathrm{SE}[\hat{y}]$ essentially flat around $0.12\ \mathrm{wt\%}$ from the center out to $\rho = 1.0$, before standard error climbs rapidly outside the $\alpha = \sqrt{2}$ star circle—demonstrating visually why second-order polynomials must never be extrapolated beyond their experimental support sphere.
# - **Figure 2a (`ch07_viscosity_saddle_and_diagnostics`, left, Tier 2 synthetic recovery on `viscosity_ccd.csv`):**
#   Because temperature carries negative pure-quadratic curvature ( $\hat{\beta} _{TT} = -4.83\ \mathrm{mPa \cdot s}$ ) while shear rate carries positive pure-quadratic curvature ( $\hat{\beta} _{SS} = +5.57\ \mathrm{mPa \cdot s}$ ), the $(T, S)$ contours at $A = 0$ form hyperbolic saddle branches: viscosity drops when moving toward extreme low temperatures at moderate shear, yet climbs above $140\ \mathrm{mPa \cdot s}$ toward low shear and moderately high temperature.
# - **Figure 2b (`ch07_viscosity_saddle_and_diagnostics`, right):**
#   Leave-one-out predictions $\hat{y} _{u,(-u)}$ track the $1:1$ parity line across the full $88$ to $144\ \mathrm{mPa \cdot s}$ range ( $R^2 = 0.9579$, $R_{\mathrm{pred}}^2 = 0.7791$, Lack-of-Fit $F = 1.638, p = 0.301$ ). Notice the leverage stratification in the legend: factorial corners ( $h_{uu} = 0.67$ ) and axial stars ( $h_{uu} = 0.61$ ) carry nearly four times the leverage of center replicates ( $h_{uu} = 0.17$ ), which is why leaving out an outer run tests the polynomial far more stringently than ordinary residuals.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Axial star trips equipment safety limit** | Rotatable $\alpha = n_F^{1/4}$ reaches $\pm 1.682$ ( $k=3$ ) or $\pm 2.0$ ( $k=4$ ), exceeding coking temperature or vessel pressure limits | Check physical star setpoints $u_{j,0} \pm \alpha \Delta u_j$ against interlock limits before running | Use a face-centered CCD ( $\alpha = 1.0$ ), switch to a Box-Behnken design ( Chapter 08 ), or define $\Delta u_j = (u_{j,\max} - u_{j,\min}) / (2\alpha)$ |
# | **Omitted center runs** | Equiradial star and corner points make $\sum x_j^2$ constant ( $k=2$ ) or nearly collinear with $\mathbf{1} _N$ ( $k \ge 3$ ) | Singular matrix or huge $\mathrm{SE}(\hat{\beta} _0)$; zero pure-error df ( $df_{\mathrm{PE}} = 0$ ) | Always include $n_C = 3$ to $6$ genuine center replicates in every CCD |
# | **Significant Lack-of-Fit F-test** | Experimental box is too wide, exposing asymmetric cubic kinetics, saturation floors, or Arrhenius exponentials | $p_{\mathrm{LOF}} < 0.05$ paired with a wide gap $R^2 - R_{\mathrm{pred}}^2 > 0.20$ | Apply a physically motivated transformation ( e.g. $\ln y$ for viscosity or rate constants ) or shrink $\Delta u_j$ around the peak |
# | **Unmodeled block shift between stages** | Factorial block ran last week; axial block ran this week on a new feedstock batch without a block variable | Axial residuals share a systematic positive or negative offset relative to factorial residuals | Include $2$ to $3$ center runs in *each* stage and fit an explicit block indicator column |
#
# ### Key Takeaways
#
# - The second-order Taylor response-surface model has $p = (k+1)(k+2)/2$ parameters and symmetric quadratic matrix $\mathbf{B}$ with diagonal $B_{jj} = \beta_{jj}$ and off-diagonal $B_{ij} = \beta_{ij} / 2$.
# - Setting $\alpha_{\mathrm{rot}} = n_F^{1/4}$ satisfies $\sum x_{ui}^4 = 3\sum x_{ui}^2 x_{uj}^2$, making prediction variance strictly a function of radial distance $\rho = \lVert \mathbf{x} \rVert_2$; setting $\alpha_{\mathrm{face}} = 1.0$ trades spherical isotropy for strict three-level containment inside $[-1, +1]^k$.
# - Replicated center runs ( $n_C \in \{3, \dots, 6\}$ ) prevent pure-quadratic collinearity with the intercept, flatten interior prediction error, and supply $n_C - 1$ pure-error degrees of freedom for $F_{\mathrm{LOF}}$.
# - Validate every quadratic fit by confirming **both** a small Regression `p`-value and a *large* Lack-of-Fit `p`-value alongside leave-one-out $R_{\mathrm{pred}}^2$ before optimizing its contours ( Chapter 09 ).
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: For k = 5 factors, a full 2^5 factorial CCD requires 32 + 10 + 6 = 48 runs. How can a half-fraction CCD cut the run count while keeping every second-order parameter unaliased, and how does alpha_rot change?</strong></summary>
#
# Replace the 32-run $2^5$ factorial core with the 16-run Resolution V half-fraction $2^{5-1} _{\mathrm{V}}$ ( generator $E = ABCD$, defining relation $I = ABCDE$ ), reducing total runs from $48$ down to $16 + 10 + 6 = 32$ for $p = 21$ quadratic parameters. Because Resolution V keeps every main effect clear of three-factor interactions and every two-factor interaction clear of every other two-factor interaction, all $21$ parameters remain mutually estimable. Since $n_F$ drops from $32$ to $16$, $\alpha_{\mathrm{rot}} = n_F^{1/4}$ shrinks cleanly from $32^{1/4} = 2.378$ to $16^{1/4} = 2.000$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why is the rotatable CCD in k = 4 factors (n_F = 16, alpha = 2.0) practically convenient in plant trials when process limits permit?</strong></summary>
#
# Because $\alpha_{\mathrm{rot}} = 16^{1/4} = 2.0$ is an exact integer, the five coded levels $\{-2, -1, 0, +1, +2\}$ are equally spaced in physical units. If the engineer maps the outer allowable equipment bounds directly to $\pm 2$ by setting $\Delta u_j = (u_{j,\max} - u_{j,\min}) / 4$, then every factorial corner at $\pm 1$ and every axial star at $\pm 2$ lands on round, evenly spaced physical setpoints strictly inside safe vessel limits.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: What does it mean physically if R^2 = 0.94 on a 15-run second-order fit (p = 10), yet R^2_pred = 0.18?</strong></summary>
#
# Fitting $p = 10$ parameters to $N = 15$ runs leaves only $5$ residual degrees of freedom, giving boundary runs leverages $h_{uu} > 0.75$. High ordinary $R^2$ paired with near-zero $R_{\mathrm{pred}}^2$ warns that the 10-term polynomial is interpolating noise or a single high-leverage boundary outlier: deleting one outer point causes its out-of-sample prediction error to triple or quadruple via $e_u / (1 - h_{uu})$. Audit high-leverage runs and prune inactive interaction terms before trusting the fitted surface.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Fit the second-order model to the first 8 non-center runs of `models.montgomery_chemical_ccd()` ( omitting the 5 center runs ) and compare against the full 13-run fit. Explain why `mc["X"][:8]` does not throw an exact SVD zero-pivot ( hint: compare $1.414^2$ with $2.0$ ), assert that the intercept standard error $\mathrm{SE}(\hat{\beta} _0)$ inflates above $70\ \mathrm{wt\%}$ ( more than $600\times$ larger than the 13-run value $0.119\ \mathrm{wt\%}$ ), and confirm that pure-error degrees of freedom drop to zero.
# 2. **[Diagnose]** Construct $k = 3$ rotatable ( $\alpha = 8^{1/4}$ ) and face-centered ( $\alpha = 1.0$ ) CCDs with $n_C = 6$ center runs (`N = 20`), and evaluate their scaled prediction variance $\operatorname{SPV}(\mathbf{x}) = N \mathbf{f}(\mathbf{x})^\top (\mathbf{M}^\top \mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ via `rsm.prediction_variance` at three diagnostic locations: a cube face $(1, 0, 0)$, the rotatable star radius $(1.6818, 0, 0)$, and a cube corner $(1, 1, 1)$. Assert directional anisotropy on the face-centered CCD: even though $(1, 1, 1)$ sits at larger radius ( $\rho = 1.732$ ) than $(1.6818, 0, 0)$, the face-centered CCD achieves more than $3.5\times$ lower SPV at the supported corner $(1, 1, 1)$ than along the unsupported coordinate axis at $(1.6818, 0, 0)$, where the rotatable CCD achieves more than $5\times$ lower SPV.
# 3. **[Extend]** Write a general Lack-of-Fit decomposition function `lack_of_fit_from_scratch(X, y, order=2)` that groups arbitrarily ordered replicated rows of $\mathbf{X}$, computes $SS_{\mathrm{PE}}$, $df_{\mathrm{PE}}$, $SS_{\mathrm{LOF}}$, $df_{\mathrm{LOF}}$, $F_{\mathrm{LOF}}$, and $p_{\mathrm{LOF}}$ via `engdoe.special.f_sf`, and assert machine-precision agreement ( `rtol=1e-12` ) with `rsm.second_order_fit(...)["anova"]["lack_of_fit"]` on both `models.montgomery_chemical_ccd()` and `viscosity_ccd.csv`. Then add a strong cubic term $+6.5 x_1^3$ to synthetic `viscosity_surface` realizations and assert that $F_{\mathrm{LOF}}$ detects the misspecification ( $p_{\mathrm{LOF}} < 0.01$ ).
#
# Complete step-by-step derivations, annotated verification code, and result walkthroughs appear in the [Worked Solutions](../solutions/07_solutions.ipynb).
#
# ### References
#
# - Allen, D. M. (1974). The relationship between variable selection and data augmentation and a method for prediction. *Technometrics*, 16(1), 125–127.
# - Box, G. E. P., & Hunter, J. S. (1957). Multi-factor experimental designs for exploring response surfaces. *The Annals of Mathematical Statistics*, 28(1), 195–241.
# - Box, G. E. P., & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. *Journal of the Royal Statistical Society: Series B*, 13(1), 1–45.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chapter 11, Example 11.2). Wiley.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapters 6–7). Wiley.
