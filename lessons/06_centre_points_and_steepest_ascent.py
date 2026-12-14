# %% [markdown]
# # 06 · Centre Points, Curvature Testing, and the Path of Steepest Ascent
#
# Screening narrows ten or fifteen candidate controls down to the two to four active factors that genuinely drive your process, yet the existing plant operating window almost never happens to sit on top of the economic optimum. Imagine hiking up a fog-shrouded mountain where visibility extends only ten meters around your boots. If you stand on a steep, uniform hillside two kilometers below the summit, staking out an elaborate twenty-point survey grid just to measure tiny local ground curvature wastes time and budget—what you need first is a fast, reliable compass reading that tells you (1) whether the ground underfoot is still essentially a flat inclined plane, and (2) which compass heading climbs steepest uphill. Only after sequential hikes bring you onto the rounded summit plateau—where slopes flatten out and the ground bends downward in every direction—does it pay to deploy a full second-order survey grid ( Chapters 07–09 ).
#
# This two-phase sequential philosophy, introduced in the foundational paper of Box & Wilson (1951), is the engine of industrial **Response Surface Methodology ( RSM )**. *Replicated center points*—three to five independent runs executed right at the midpoint $\mathbf{x} = \mathbf{0}$ of a two-level factorial box—provide the exact statistical bridge between Phase I ( planar exploration and climbing ) and Phase II ( quadratic surface fitting ):
#
# 1. **Zero perturbation of factorial effects:** Appending center runs at $\mathbf{x} = \mathbf{0}$ leaves every orthogonal $2^k$ main-effect and interaction estimate algebraically identical to the unaugmented factorial.
# 2. **Model-free pure error:** True replicates at $\mathbf{x} = \mathbf{0}$ measure batch-to-batch process repeatability $\sigma^2$ directly on $n_C - 1$ degrees of freedom without having to duplicate all $2^k$ corner runs.
# 3. **Single-degree-of-freedom curvature alarm:** Comparing the average of the $n_F$ corners ( $\bar{y} _F$ ) against the average of the $n_C$ center runs ( $\bar{y} _C$ ) isolates the sum of all pure-quadratic curvatures $\sum_{j=1}^k \beta_{jj}$ in a clean two-sample comparison.
#
# When that curvature test confirms local planarity, the fitted first-order slopes define the **path of steepest ascent**—subject to a crucial geometric subtlety that trips up many practitioners on their first plant trial: steepest ascent is defined in *coded* coordinates, meaning that changing the physical half-ranges $\Delta u_j$ you chose when coding your factors physically rotates the search trajectory across the operating map by $(\Delta u_j)^2$.
#
# **Prerequisites:** [Chapter 01](../notebooks/01_two_level_factorials.ipynb) ( orthogonal two-level factorials ) and [Chapter 05](../notebooks/05_screening_designs.ipynb) ( screening designs, coding, and omitted-variable bias ).
# **Estimated time:** 85 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Prove** that appending $n_C$ center runs at $\mathbf{x} = \mathbf{0}$ preserves column orthogonality and leaves all $2^k$ main-effect and interaction slopes unchanged while estimating $\sum_{j=1}^k \beta_{jj}$ via $\bar{y} _F - \bar{y} _C$.
# 2. **Derive** the single-degree-of-freedom curvature sum of squares $SS_{\mathrm{curv}}$ directly from the squared two-sample `t`-statistic comparing corners against center replicates, yielding an exact pure-error F-test on $(1, n_C - 1)$ degrees of freedom.
# 3. **Formulate** the Box-Wilson Lagrangian steepest-ascent vector $\Delta \mathbf{x} \propto \hat{\mathbf{b}}$ and prove algebraically and numerically why rescaling natural half-ranges $\Delta u_j$ rotates the physical step ratio $\Delta u_1 / \Delta u_2$ proportionally to $(\Delta u_1 / \Delta u_2)^2$.
# 4. **Design** noise-resilient sequential climbs (`sq.steepest_ascent_path`, `sq.climb`) comparing step sizes and single- versus two-decrease stopping rules on a catalytic reactor yield surface (`models.hill_process`) and confirming local planarity on the coating screen (`screening_2k7_3.csv`).
#
# ### Engineering Context
#
# Two process campaigns illustrate how center-point diagnostics and sequential climbing operate together:
#
# - **Catalytic reactor yield climb (`models.hill_process`, Tier 2 synthetic response-surface simulator):** A continuous stirred catalytic reactor converts feed into desired product yield $y$ in $\mathrm{wt\%}$ governed by two active controls identified during screening: mean residence time $u_1$ in $\mathrm{min}$ ( initial local center $u_{1,0} = 15.0\ \mathrm{min}$, half-range $\Delta u_1 = 5.0\ \mathrm{min}$ ) and jacket temperature $u_2$ in $\mathrm{^\circ C}$ ( initial local center $u_{2,0} = 165.0\ \mathrm{^\circ C}$, half-range $\Delta u_2 = 5.0\ \mathrm{^\circ C}$ ). Under the simulator's global benchmark mapping $z_1 = (u_1 - 30)/10$ and $z_2 = (u_2 - 150)/10$, this initial $2^2$ window centers at $\mathbf{z} _0 = (-1.5, +1.5)$ with local half-width $\Delta \mathbf{z} = (0.5, 0.5)$ —far down the flank from the true yield summit of $85.0\ \mathrm{wt\%}$ located at $(u_1^{\ast}, u_2^{\ast}) = (53.0\ \mathrm{min}, 139.0\ \mathrm{^\circ C})$, i.e., $\mathbf{z} _{\mathrm{opt}} = (+2.3, -1.1)$, under run-to-run measurement noise $\sigma = 0.8\ \mathrm{wt\%}$.
# - **Roll-to-roll coating screen follow-up (`screening_2k7_3.csv`, Tier 2 synthetic recovery dataset):** Before moving web tension $A$, UV cure dose $D$, and nip pressure $F$ after Chapter 05's 16-run $2^{7-3} _{\mathrm{IV}}$ screen, the three center coils ( runs 17–19, peel adhesion in $\mathrm{N/cm}$ ) test whether the operating region is already curved or safe for a planar step.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Why Appending Center Points Leaves Every Factorial Slope Untouched
#
# Around the current plant operating center $\mathbf{u} _0 = (u_{1,0}, \dots, u_{k,0})^\top$ with chosen physical half-ranges $\Delta u_j > 0$, define local coded coordinates $x_j \in [-1, +1]$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \quad j = 1, \dots, k. \tag{6.1}
# $$
#
# Consider an orthogonal two-level design ( either a full $2^k$ factorial or a regular fractional factorial of Resolution $\ge \mathrm{III}$ ) with $n_F$ corner runs $\mathbf{x} _u \in \{-1, +1\}^k$ ( $u = 1, \dots, n_F$ ), and append $n_C \ge 2$ replicated runs right at the origin $\mathbf{x} _u = \mathbf{0}$ ( $u = n_F + 1, \dots, N$, where $N = n_F + n_C$ ). To see visually why center runs never disturb factorial contrasts, write out the design columns of a $2^2$ factorial augmented with $n_C = 3$ center runs:
#
# | Run group | $1$ (Intercept) | $x_1$ | $x_2$ | $x_1 x_2$ | $x_1^2$ | $x_2^2$ |
# | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
# | Corner 1 | $+1$ | $-1$ | $-1$ | $+1$ | $+1$ | $+1$ |
# | Corner 2 | $+1$ | $+1$ | $-1$ | $-1$ | $+1$ | $+1$ |
# | Corner 3 | $+1$ | $-1$ | $+1$ | $-1$ | $+1$ | $+1$ |
# | Corner 4 | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ |
# | Centers 5–7 ( $n_C = 3$ ) | $+1$ | $0$ | $0$ | $0$ | $0$ | $0$ |
#
# Inspect columns $x_1$, $x_2$, and $x_1 x_2$ in that table. Appending zeros at the bottom adds $0$ to every column sum ( $\sum_{u=1}^N x_{uj} = 0$, so columns $x_1, x_2, x_1 x_2$ remain strictly orthogonal to the intercept column $1$ and to each other ), adds $0$ to every column sum of squares ( $\sum_{u=1}^N x_{uj}^2 = n_F$ ), and adds $0 \times y_u = 0$ to every numerator inner product ( $\sum_{u=1}^N x_{uj} y_u = \sum_{u=1}^{n_F} x_{uj} y_u$ ). Therefore, ordinary least-squares estimates $\hat{\beta} _j = (\sum_{u=1}^{n_F} x_{uj} y_u) / n_F$ and $\hat{\beta} _{jl} = (\sum_{u=1}^{n_F} x_{uj} x_{ul} y_u) / n_F$ are **algebraically invariant** to how many center runs you add.
#
# ### Isolating Pure-Quadratic Curvature and the Two-Sample `t`-Test Connection
#
# Now look at the last two columns of the table above— $x_1^2$ and $x_2^2$ —when the true physical response follows a smooth second-order Taylor surface:
#
# $$
# y(\mathbf{x}) = \beta_0 + \sum_{j=1}^k \beta_j x_j + \sum_{1 \le j < l \le k} \beta_{jl} x_j x_l + \sum_{j=1}^k \beta_{jj} x_j^2 + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma^2). \tag{6.2}
# $$
#
# Notice that $x_1^2$ and $x_2^2$ are still identical to each other ( $+1$ on every corner, $0$ at every center run ), so a $2^k + n_C$ design **cannot** separate $\beta_{11}$ from $\beta_{22}$ individually. However, they are no longer identical to the intercept column $1$. Let $\bar{y} _F = n_F^{-1}\sum_{u=1}^{n_F} y_u$ be the sample average of all $n_F$ corner runs and $\bar{y} _C = n_C^{-1}\sum_{m=1}^{n_C} y_{C,m}$ be the sample average of the $n_C$ center replicates:
#
# - **At the center** ( $\mathbf{x} = \mathbf{0}$ ): every $x_j = 0$, $x_j x_l = 0$, and $x_j^2 = 0$, leaving $\mathbb{E}[\bar{y} _C] = \beta_0$. Geometrically, $\bar{y} _C$ measures the true surface height right at the middle of the box.
# - **Across the corners** ( $\mathbf{x} \in \{-1, +1\}^k$ ): every $x_{uj}^2 = (\pm 1)^2 = +1$, while the balanced $\pm 1$ signs force $\sum_{u=1}^{n_F} x_{uj} = 0$ and ( for any design of Resolution $\ge \mathrm{III}$ ) $\sum_{u=1}^{n_F} x_{uj}x_{ul} = 0$. Thus all linear slopes and two-factor interactions cancel out of the corner average, leaving $\mathbb{E}[\bar{y} _F] = \beta_0 + \sum_{j=1}^k \beta_{jj}$. Geometrically, on a flat plane $\bar{y} _F$ predicts the exact height at the midpoint by linear interpolation; if the surface is a concave dome curving downward ( $\sum \beta_{jj} < 0$ ), the corners sag below the center peak so $\bar{y} _F - \bar{y} _C < 0$.
#
# Subtracting the two independent sample averages isolates the exact trace ( diagonal sum ) of the pure-quadratic curvatures:
#
# $$
# \mathbb{E}[\bar{y}_F - \bar{y}_C] = \sum_{j=1}^k \beta_{jj}, \qquad \operatorname{Var}(\bar{y}_F - \bar{y}_C) = \operatorname{Var}(\bar{y}_F) + \operatorname{Var}(\bar{y}_C) = \sigma^2\left(\frac{1}{n_F} + \frac{1}{n_C}\right) = \sigma^2 \frac{n_F + n_C}{n_F n_C}. \tag{6.3}
# $$
#
# How do we test the null hypothesis of local planarity, $H_0: \sum_{j=1}^k \beta_{jj} = 0$? Rather than memorizing the curvature sum-of-squares formula out of thin air, recognize that comparing the corner mean $\bar{y} _F$ ( sample size $n_F$ ) against the independent center mean $\bar{y} _C$ ( sample size $n_C$ ) using the pure-error sample variance $s_{\mathrm{pure}}^2 = \frac{1}{n_C - 1}\sum_{m=1}^{n_C}(y_{C,m} - \bar{y} _C)^2$ is simply an ordinary **two-sample t-test**:
#
# $$
# t_{\mathrm{curv}} = \frac{\bar{y}_F - \bar{y}_C}{\sqrt{s_{\mathrm{pure}}^2\left(\frac{1}{n_F} + \frac{1}{n_C}\right)}} \implies F_{\mathrm{curv}} = t_{\mathrm{curv}}^2 = \frac{(\bar{y}_F - \bar{y}_C)^2 / \left(\frac{1}{n_F} + \frac{1}{n_C}\right)}{s_{\mathrm{pure}}^2} = \frac{SS_{\mathrm{curv}}}{s_{\mathrm{pure}}^2},
# $$
#
# where simplifying $(1/n_F + 1/n_C)^{-1} = n_F n_C / (n_F + n_C)$ in the numerator produces the single-degree-of-freedom curvature sum of squares:
#
# $$
# SS_{\mathrm{curv}} = \frac{n_F n_C (\bar{y}_F - \bar{y}_C)^2}{n_F + n_C}, \quad s_{\mathrm{pure}}^2 = \frac{1}{n_C - 1}\sum_{m=1}^{n_C} (y_{C,m} - \bar{y}_C)^2, \quad F_{\mathrm{curv}} = \frac{SS_{\mathrm{curv}}}{s_{\mathrm{pure}}^2} \sim F_{1, n_C - 1}. \tag{6.4}
# $$
#
# Keep one geometric caveat in mind whenever you read Equation (6.3): center runs measure only the **sum** $\beta_{11} + \dots + \beta_{kk}$. On an opposing saddle surface where $\beta_{11} = +5.0$ ( curving upward along factor 1 ) and $\beta_{22} = -5.0$ ( curving equally downward along factor 2 ), the upward and downward bends cancel in the corner average ( $\mathbb{E}[\bar{y} _F - \bar{y} _C] = +5.0 - 5.0 = 0$ ), fooling $F_{\mathrm{curv}}$ until axial runs are added ( Exercise 3 ).
#
# ### Box-Wilson Steepest Ascent and Why Factor Coding Rotates the Physical Path
#
# Suppose $F_{\mathrm{curv}}$ is small ( $p > 0.05$, consistent with a locally planar hillside ) while at least one linear slope $\hat{b} _j$ stands well above its standard error $\sqrt{s_{\mathrm{pure}}^2 / n_F}$. Fitting the first-order plane $\hat{y}(\mathbf{x}) = \hat{\beta} _0 + \hat{\mathbf{b}}^\top \mathbf{x}$ gives our local compass heading. Across all points $\mathbf{x}$ lying on a coded sphere of fixed radius $\rho > 0$ ( $\mathbf{x}^\top \mathbf{x} = \rho^2$ ), which point maximizes predicted yield $\hat{y}(\mathbf{x})$?
#
# Forming the Lagrangian $\mathcal{L}(\mathbf{x}, \lambda) = \hat{\beta} _0 + \hat{\mathbf{b}}^\top \mathbf{x} - \lambda(\mathbf{x}^\top \mathbf{x} - \rho^2)$ and setting $\nabla_{\mathbf{x}}\mathcal{L} = \hat{\mathbf{b}} - 2\lambda\mathbf{x} = \mathbf{0}$ ( with $\lambda > 0$ for maximization; $\lambda < 0$ gives **steepest descent** when minimizing defect rate or impurity ) shows that the optimal move in coded coordinates points directly parallel to the coded slope vector $\hat{\mathbf{b}}$:
#
# $$
# \Delta \mathbf{x} = \frac{\rho}{\lVert \hat{\mathbf{b}} \rVert_2}\hat{\mathbf{b}} \propto \hat{\mathbf{b}}, \quad \text{or normalized to dominant factor } j^{\ast} = \arg\max_j \lvert \hat{b}_j \rvert: \quad \Delta x_j = s \frac{\hat{b}_j}{\lvert \hat{b}_{j^{\ast}} \rvert}, \tag{6.5}
# $$
#
# where $s > 0$ is the user-chosen coded step increment in the most influential factor $j^{\ast}$ ( typically $s = 0.5$ to $1.0$ coded units per exploratory run, so $s = 1.0$ steps by one half-range $\Delta u_{j^{\ast}}$ per station ).
#
# Now let us unpack the single most important practical lesson in sequential RSM: **why does changing your coding half-ranges physically rotate the steepest-ascent ray?**
#
# Write the true physical hillside in natural engineering variables $\mathbf{u}$ as $y(\mathbf{u}) = \gamma_0 + \sum_{j=1}^k \gamma_j (u_j - u_{j,0})$, where $\gamma_j = \partial y / \partial u_j$ is the invariant physical partial derivative ( e.g. $+0.60\ \mathrm{wt\% / min}$ of residence time or $-0.40\ \mathrm{wt\% / ^\circ C}$ of jacket temperature ). Substituting $u_j - u_{j,0} = \Delta u_j x_j$ from Equation (6.1) enters $\Delta u_j$ **twice** along the journey from physical plane to physical step:
#
# 1. **First factor of the half-range ( coding the slope ):** Moving one coded unit $\Delta x_j = 1$ moves natural variable $u_j$ by $\Delta u_j$, so the coded slope equals $b_j = \gamma_j \Delta u_j$. A wider factorial box makes that factor's coded slope look proportionally larger.
# 2. **Second factor of the half-range ( decoding the step ):** Equation (6.5) takes a coded step $\Delta x_j = \alpha b_j = \alpha \gamma_j \Delta u_j$. Converting that coded increment *back* into physical operating units multiplies by $\Delta u_j$ a second time, $\Delta u_j^{\mathrm{step}} = \Delta u_j \Delta x_j$:
#
# $$
# \Delta u_j^{\mathrm{step}} = \Delta u_j (\alpha b_j) = \alpha \gamma_j (\Delta u_j)^2 \implies \frac{\Delta u_1^{\mathrm{step}}}{\Delta u_2^{\mathrm{step}}} = \frac{\gamma_1}{\gamma_2}\left(\frac{\Delta u_1}{\Delta u_2}\right)^2. \tag{6.6}
# $$
#
# Read Equation (6.6) carefully: because $(\Delta u_1 / \Delta u_2)$ is **squared**, if two engineers study the exact same reactor hillside and Engineer B chooses a residence-time half-range $\Delta u_1$ twice as wide as Engineer A's while keeping $\Delta u_2$ identical, Engineer B's physical trajectory across the $(u_1, u_2)$ temperature-time map tilts $2^2 = 4$ times more aggressively along residence time. Mathematically, "steepest" always presupposes a distance metric: saying "move radius $\rho$ in coded space" defines a circle $\sum (u_j - u_{j,0})^2 / (\Delta u_j)^2 = \rho^2$, which is an ellipse in physical space whose axes are your chosen half-ranges $\Delta u_j$. Always choose $\Delta u_j$ so that one coded unit represents roughly comparable process latitude or engineering effort across all factors.
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u_j, u_{j,0}, \Delta u_j$ | Natural factor setting, local center, and coding half-range | Process units ( $\mathrm{min}$, $\mathrm{^\circ C}$, $\mathrm{bar}$ ) |
# | $x_j$ | Local coded coordinate $(u_j - u_{j,0}) / \Delta u_j$ | Dimensionless, $[-1, +1]$ on initial factorial box |
# | $n_F, n_C$ | Number of factorial corner runs and replicated center runs | Positive integers ( $n_C \ge 2$; typically $3$ to $5$ ) |
# | $\bar{y} _F, \bar{y} _C$ | Sample mean over factorial corners and over center replicates | Response units ( $\mathrm{wt\%}$ or $\mathrm{N/cm}$ ) |
# | $SS_{\mathrm{curv}}, s_{\mathrm{pure}}^2$ | Single-df curvature sum of squares and pure-error variance | Squared response units ( $\mathrm{wt\%^2}$ ) |
# | $\gamma_j, b_j$ | Physical slope $\partial y / \partial u_j$ and coded slope $\gamma_j \Delta u_j$ | Response per natural unit; response per coded unit |
# | $s, \Delta \mathbf{x}, \Delta \mathbf{u}^{\mathrm{step}}$ | Dominant-factor coded step and step vectors in coded/natural space | Coded units; natural process units |
#
# ### Worked Arithmetic Example: Curvature F-Test and Scale-Induced Path Rotation
#
# Let us work two quick hand calculations that we will immediately assert in Python:
#
# 1. **Curvature F-test near a summit:** Suppose a $2^2$ reactor design ( $n_F = 4$ ) records corner average $\bar{y} _F = 80.50\ \mathrm{wt\%}$, while $n_C = 4$ independent center batches yield $\{84.10, 84.90, 84.30, 84.70\}\ \mathrm{wt\%}$ with center mean $\bar{y} _C = 84.50\ \mathrm{wt\%}$.
#    - Pure-error variance on $n_C - 1 = 3$ df: $s_{\mathrm{pure}}^2 = [(-0.40)^2 + (0.40)^2 + (-0.20)^2 + (0.20)^2] / 3 = 0.40 / 3 = 0.1333\ \mathrm{wt\%^2}$.
#    - Trace curvature estimate: $\bar{y} _F - \bar{y} _C = 80.50 - 84.50 = -4.00\ \mathrm{wt\%}$ ( corners sit $4\ \mathrm{wt\%}$ below the center, diagnosing a concave dome $\hat{\beta} _{11} + \hat{\beta} _{22} = -4.00\ \mathrm{wt\%}$ ).
#    - From Equation (6.4), $SS_{\mathrm{curv}} = \frac{4 \times 4 \times (-4.00)^2}{4 + 4} = 2.0 \times 16.0 = 32.00\ \mathrm{wt\%^2}$, giving $F_{\mathrm{curv}} = 32.00 / 0.1333 = 240.0$. Since the $5\%$ critical value on $(1, 3)$ df is $F_{0.05; 1, 3} = 10.13$, planarity is rejected decisively—stop climbing and add axial points.
# 2. **Quadratic rotation under rescaling:** On a planar hillside with invariant physical slopes $\gamma_1 = +0.60\ \mathrm{wt\% / min}$ and $\gamma_2 = -0.40\ \mathrm{wt\% / ^\circ C}$:
#    - **Baseline Coding A** ( $\Delta u_1 = 5\ \mathrm{min}$, $\Delta u_2 = 10\ \mathrm{^\circ C}$ ): coded slopes are $b_1 = 0.60 \times 5 = +3.0\ \mathrm{wt\%}$ and $b_2 = -0.40 \times 10 = -4.0\ \mathrm{wt\%}$. Stepping $s = 1.0$ coded unit in dominant factor $x_2$ gives $\Delta x_2 = -1.0$ and $\Delta x_1 = +3.0 / 4.0 = +0.75$, which decodes to physical step $(\Delta u_1^{\mathrm{step}}, \Delta u_2^{\mathrm{step}}) = (+3.75\ \mathrm{min}, -10.0\ \mathrm{^\circ C})$ —a physical step ratio of $-0.3750\ \mathrm{min / ^\circ C}$.
#    - **Rescaled Coding B** ( doubling $\Delta u_1' = 10\ \mathrm{min}$, keeping $\Delta u_2 = 10\ \mathrm{^\circ C}$ ): now $b_1' = 0.60 \times 10 = +6.0\ \mathrm{wt\%}$ overtakes $b_2' = -4.0\ \mathrm{wt\%}$ as the dominant factor. Stepping $s = 1.0$ coded unit gives $\Delta x_1' = +1.0$ and $\Delta x_2' = -4.0 / 6.0 = -2/3$, decoding to physical step $(+10.0\ \mathrm{min}, -6.6667\ \mathrm{^\circ C})$ —a physical ratio of $-1.5000\ \mathrm{min / ^\circ C}$, which is exactly $2^2 = 4$ times $-0.3750$ as predicted by Equation (6.6).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Let us translate Equations (6.4) and (6.5) directly into transparent NumPy helpers and assert machine-precision agreement with `fa.curvature_test`, `sq.steepest_ascent_path`, factorial slope invariance under center-point augmentation, and our $4\times$ physical-path rotation identity.

# %%
from engdoe import datasets, factorial as fa, linmod, models, rsm, sequential as sq, special as sf


def curvature_test_scratch(y_fact: np.ndarray, y_cent: np.ndarray) -> dict:
    """Single-df center-point curvature test against pure error from center replicates."""
    yf = np.asarray(y_fact, dtype=float)
    yc = np.asarray(y_cent, dtype=float)
    nf, nc = len(yf), len(yc)
    diff = float(yf.mean() - yc.mean())
    ss_curv = nf * nc * (diff**2) / (nf + nc)
    s2_pure = float(yc.var(ddof=1))
    f_stat = ss_curv / s2_pure
    p_val = float(sf.f_sf(f_stat, 1, nc - 1))
    return {"ss_curvature": ss_curv, "s2_pure": s2_pure, "F": f_stat, "p": p_val, "difference": diff}


def steepest_ascent_scratch(coef: np.ndarray, step: float = 1.0, n_steps: int = 10) -> np.ndarray:
    """Normalized coded steepest-ascent coordinates stepping `step` units in argmax |b_j|."""
    b = np.asarray(coef, dtype=float)
    j_dom = int(np.argmax(np.abs(b)))
    delta_x = (b / abs(b[j_dom])) * float(step)
    return np.array([m * delta_x for m in range(n_steps + 1)])


# 1. Verify worked arithmetic curvature test and package agreement
yf_hand = np.array([79.0, 81.0, 80.0, 82.0])  # mean 80.50 wt%
yc_hand = np.array([84.10, 84.90, 84.30, 84.70])  # mean 84.50 wt%
c_scratch = curvature_test_scratch(yf_hand, yc_hand)
c_pkg = fa.curvature_test(fa.full_factorial(2), yf_hand, yc_hand)

assert np.isclose(c_scratch["ss_curvature"], 32.0, atol=1e-12)
assert np.isclose(c_scratch["F"], 240.0, atol=1e-10)
assert np.isclose(c_scratch["F"], c_pkg["F"], rtol=1e-13) and np.isclose(c_scratch["p"], c_pkg["p"], rtol=1e-13)

# 2. Verify main-effect and interaction invariance when center points are appended to a 2^2 design
X_corners = fa.full_factorial(2).astype(float)
X_with_ctr = np.vstack([X_corners, np.zeros((4, 2))])
M_c = np.column_stack([np.ones(4), X_corners, X_corners[:, 0] * X_corners[:, 1]])
M_aug = np.column_stack([np.ones(8), X_with_ctr, X_with_ctr[:, 0] * X_with_ctr[:, 1]])
b_corners = linmod.fit(M_c, yf_hand)["coef"]
b_aug = linmod.fit(M_aug, np.r_[yf_hand, yc_hand])["coef"]
assert np.allclose(b_corners[1:], b_aug[1:], atol=1e-12), "Center runs must leave factorial slopes identical"

# 3. Verify worked natural-scale rotation factor of (10 / 5)^2 = 4.0 and match sq.steepest_ascent_path
gamma_phys = np.array([0.60, -0.40])
du_A, du_B = np.array([5.0, 10.0]), np.array([10.0, 10.0])
path_A = steepest_ascent_scratch(gamma_phys * du_A, step=1.0, n_steps=5)
path_B = steepest_ascent_scratch(gamma_phys * du_B, step=1.0, n_steps=5)
assert np.allclose(path_A, sq.steepest_ascent_path(gamma_phys * du_A, step=1.0, n_steps=5), atol=1e-14)
du_step_A = du_A * path_A[1]
du_step_B = du_B * path_B[1]
assert np.isclose((du_step_B[0] / du_step_B[1]) / (du_step_A[0] / du_step_A[1]), 4.0, rtol=1e-13)

table(
    [
        ("Coding A (du = 5 min, 10 deg C)", *(gamma_phys * du_A), *du_step_A, du_step_A[0] / du_step_A[1]),
        ("Coding B (du = 10 min, 10 deg C)", *(gamma_phys * du_B), *du_step_B, du_step_B[0] / du_step_B[1]),
    ],
    ["Factor scaling choice", "b1 [wt%]", "b2 [wt%]", "du1 [min]", "du2 [deg C]", "Ratio du1/du2 [min/deg C]"],
    fmt="%.4f",
)

# %% [markdown]
# **Walkthrough of the scaling verification table above:** Notice how the underlying physical surface $\gamma = (+0.60\ \mathrm{wt\%/min}, -0.40\ \mathrm{wt\%/^\circ C})$ did not change at all between rows 1 and 2. Simply widening the residence-time coding half-range $\Delta u_1$ from $5\ \mathrm{min}$ to $10\ \mathrm{min}$ doubled $b_1$ from $+3.0000$ to $+6.0000\ \mathrm{wt\%}$ and flipped the physical search direction from $+0.3750\ \mathrm{min}$ per $-1\ \mathrm{^\circ C}$ to $+1.5000\ \mathrm{min}$ per $-1\ \mathrm{^\circ C}$ —a fourfold rotation in physical operating space.
#
# > **Numerical Watch-Outs:**
# > 1. **Physical unit conversion vs. physical half-range change:** Does converting $u_1$ on your spreadsheet from minutes to seconds rotate the path? *No*, provided your actual experimental corners stay at the exact same physical times: converting $5\ \mathrm{min}$ to $300\ \mathrm{s}$ multiplies $\Delta u_1$ by $60$ and divides $\gamma_1 = \partial y / \partial u_1$ by $60$, leaving $b_1 = \gamma_1 \Delta u_1$ and the physical target points unchanged ( Self-Check Question 3 ). Rotation occurs whenever you widen or narrow the *physical box* $\Delta u_1$ relative to $\Delta u_2$.
# > 2. **Never test curvature against the pooled first-order OLS residual:** If you fit `linmod.fit([1, X], y)` across all $n_F + n_C$ runs, any active interaction $\beta_{12} x_1 x_2$ or pure-quadratic shift $\bar{y} _F - \bar{y} _C$ gets dumped directly into the residual mean square $s^2$, inflating the F-test denominator and masking real curvature. Always test $SS_{\mathrm{curv}}$ strictly against the model-free pure-error variance $s_{\mathrm{pure}}^2$ of the $n_C$ genuine center replicates (`fa.curvature_test`), allocating $n_C \in \{3, 4, 5\}$ so $F_{1, n_C - 1}$ has adequate statistical power.
# > 3. **Inspect interaction contrasts alongside the curvature F-test:** A non-significant $F_{\mathrm{curv}}$ only guarantees $\sum \beta_{jj} \approx 0$. Always check two-factor interaction contrasts $\hat{\beta} _{jl}$ in Stage 1 before launching a long climb: if $\lvert \hat{\beta} _{12} \rvert$ rivals $\lvert \hat{\beta} _1 \rvert, \lvert \hat{\beta} _2 \rvert$, the hillside twists as you walk outward and a straight ray will drift off the ridge after $3$ to $4$ steps.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Sequential Two-Stage Reactor Climb and Trajectory Rotation (`models.hill_process`)
#
# Let us execute the complete Box-Wilson sequential workflow on the catalytic reactor (`models.hill_process`). Natural residence time $u_1 \in [10, 70]\ \mathrm{min}$ and jacket temperature $u_2 \in [120, 180]\ \mathrm{^\circ C}$ map to global simulator coordinates $\mathbf{z} = ((u_1 - 30)/10, (u_2 - 150)/10)^\top$, whose true noise-free yield peaks at $85.0\ \mathrm{wt\%}$ at $(u_1^{\ast}, u_2^{\ast}) = (53.0\ \mathrm{min}, 139.0\ \mathrm{^\circ C})$, i.e., $\mathbf{z} _{\mathrm{opt}} = (2.3, -1.1)$.
#
# Starting down on the cold-conversion / hot-deactivation flank at $\mathbf{u} _0 = (15.0\ \mathrm{min}, 165.0\ \mathrm{^\circ C})$ ( $\mathbf{z} _0 = (-1.5, +1.5)$ ) with balanced physical half-ranges $\Delta \mathbf{u} = (5.0\ \mathrm{min}, 5.0\ \mathrm{^\circ C})$ ( $\Delta \mathbf{z} = (0.5, 0.5)$ ), we:
# 1. Run an 8-batch Stage-1 experiment ( $2^2$ corners + $n_C = 4$ center replicates ), verify that $F_{\mathrm{curv}}$ passes local planarity, and extract the fitted slope vector $\hat{\mathbf{b}}$.
# 2. Step outward along `sq.steepest_ascent_path` at $s = 1.0$ coded unit per step ( $m = 0, 1, \dots, 8$ ), comparing the physical trajectory against an anisotropic coding $\Delta \mathbf{u} _{\mathrm{wide}} = (10.0\ \mathrm{min}, 5.0\ \mathrm{^\circ C})$ on the exact same yield surface.
# 3. Re-center a Stage-2 $2^2 + 4$ factorial around the best observed step along the climb to verify when flat slopes and strong concave curvature signal the switch to a Central Composite Design.

# %%
g0 = R(0)
u0 = np.array([15.0, 165.0])
du_iso = np.array([5.0, 5.0])  # maps to dz = (0.5, 0.5) around z0 = (-1.5, +1.5)


def reactor_natural(u_vec, rng=None) -> float:
    z = np.array([(u_vec[0] - 30.0) / 10.0, (u_vec[1] - 150.0) / 10.0])
    return models.hill_process(z, rng)


X2 = fa.full_factorial(2).astype(float)
yf_1 = np.array([reactor_natural(u0 + du_iso * x, g0) for x in X2])
yc_1 = np.array([reactor_natural(u0, g0) for _ in range(4)])
cv_1 = fa.curvature_test(X2, yf_1, yc_1)
fit_1 = linmod.fit(np.column_stack([np.ones(4), X2]), yf_1, ["I", "x1", "x2"])

assert cv_1["p"] > 0.05, "Initial remote reactor window should pass planar adequacy test at alpha = 0.05"

path_iso = sq.steepest_ascent_path(fit_1["coef"][1:], step=1.0, n_steps=8)
u_path_iso = u0 + du_iso * path_iso
y_true_iso = np.array([reactor_natural(u, None) for u in u_path_iso])
g_climb = R(12)
y_obs_iso = np.array([reactor_natural(u, g_climb) for u in u_path_iso])

# Compare physical trajectory when residence-time half-range is doubled (du1 = 10 min, du2 = 5 deg C)
du_aniso = np.array([10.0, 5.0])
yf_aniso_noiseless = np.array([reactor_natural(u0 + du_aniso * x, None) for x in X2])
b_aniso = linmod.fit(np.column_stack([np.ones(4), X2]), yf_aniso_noiseless)["coef"][1:]
u_path_aniso = u0 + du_aniso * sq.steepest_ascent_path(b_aniso, step=0.6, n_steps=7)

# Deploy a second 2^2 + 4 center design at the observed peak of the baseline climb
best_step = int(np.argmax(y_obs_iso))
u_stop = u_path_iso[best_step]
du_stage2 = np.array([10.0, 10.0])  # wider local box around stopping point (dz = 1.0)
yf_2 = np.array([reactor_natural(u_stop + du_stage2 * x, R(20 + i)) for i, x in enumerate(X2)])
yc_2 = np.array([reactor_natural(u_stop, R(30 + i)) for i in range(4)])
cv_2 = fa.curvature_test(X2, yf_2, yc_2)
fit_2 = linmod.fit(np.column_stack([np.ones(4), X2]), yf_2)

assert cv_2["p"] < 0.01, f"Second-stage design near peak must detect strong curvature, got p = {cv_2['p']:.4f}"
assert y_true_iso[best_step] > 83.0, "Baseline climb must reach within 2 wt% of the 85 wt% summit"

table(
    [(m, u[0], u[1], yt, yo) for m, (u, yt, yo) in enumerate(zip(u_path_iso, y_true_iso, y_obs_iso))],
    ["Step m", "Time u1 [min]", "Temp u2 [deg C]", "True yield [wt%]", "Observed yield [wt%]"],
    fmt="%.2f",
)
print(
    f"Stage 1 @ ({u0[0]:.1f} min, {u0[1]:.1f} C): slopes = {fit_1['coef'][1:].round(2)}, "
    f"curvature F = {cv_1['F']:.2f} (p = {cv_1['p']:.3f})\n"
    f"Stage 2 @ ({u_stop[0]:.1f} min, {u_stop[1]:.1f} C): slopes = {fit_2['coef'][1:].round(2)}, "
    f"curvature F = {cv_2['F']:.2f} (p = {cv_2['p']:.4f}) -> switch to CCD"
)

u1_grid = np.linspace(8.0, 68.0, 90)
u2_grid = np.linspace(125.0, 175.0, 90)
U1, U2 = np.meshgrid(u1_grid, u2_grid)
Z_yield = 85.0 - 1.5 * ((U1 - 30.0) / 10.0 - 2.3) ** 2 - 2.0 * ((U2 - 150.0) / 10.0 + 1.1) ** 2 + 0.8 * (
    (U1 - 30.0) / 10.0 - 2.3
) * ((U2 - 150.0) / 10.0 + 1.1)

fig, axes = figure(1, 2, width=7.8, height=3.5)

ax0 = axes[0]
cf = ax0.contourf(U1, U2, Z_yield, levels=16, cmap=JOSEY_CMAP)
ax0.contour(U1, U2, Z_yield, levels=10, colors=COLORS["ink"], linewidths=0.45, alpha=0.45)
corners_u = u0 + du_iso * X2
ax0.scatter(corners_u[:, 0], corners_u[:, 1], marker="s", s=34, color=COLORS["ink"], zorder=5, label=r"Stage 1 $2^2$ box")
ax0.plot(
    u_path_iso[:, 0],
    u_path_iso[:, 1],
    "o-",
    color=COLORS["cobalt"],
    lw=1.8,
    ms=4.5,
    zorder=6,
    label=r"$\Delta\mathbf{u} = (5\ \mathrm{min}, 5\ ^{\circ}\mathrm{C})$",
)
ax0.plot(
    u_path_aniso[:, 0],
    u_path_aniso[:, 1],
    "^--",
    color=COLORS["carmine"],
    lw=1.6,
    ms=4.5,
    zorder=6,
    label=r"$\Delta\mathbf{u} = (10\ \mathrm{min}, 5\ ^{\circ}\mathrm{C})$",
)
ax0.scatter([53.0], [139.0], marker="*", s=110, color=COLORS["ink"], edgecolor="white", linewidth=0.7, zorder=7, label="True peak (85 wt%)")
panel_label(ax0, "(a)", "Physical path rotation under rescaling")
ax0.set_xlabel(r"Residence time $u_1$ (min)")
ax0.set_ylabel(r"Jacket temperature $u_2$ ($^{\circ}\mathrm{C}$)")
ax0.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
cbar = fig.colorbar(cf, ax=ax0, shrink=0.88, pad=0.025)
cbar.set_label("True reactor yield (wt%)")

ax1 = axes[1]
steps_m = np.arange(len(u_path_iso))
ax1.plot(steps_m, y_true_iso, "-", color=COLORS["cobalt"], lw=1.8, label="Noise-free yield along path")
ax1.plot(steps_m, y_obs_iso, "o--", color=COLORS["crimson"], lw=1.3, ms=5, label="Observed single-run yield")
ax1.axvline(best_step, ls=":", color=COLORS["plum"], lw=1.3, label=f"Deploy Stage 2 ($m = {best_step}$)")
ax1.axhline(85.0, ls="-.", color=COLORS["muted"], lw=1.0, label="Global maximum (85 wt%)")
panel_label(ax1, "(b)", "Yield along steepest ascent")
ax1.set_xlabel(r"Ascent step index $m$")
ax1.set_ylabel("Reactor yield (wt%)")
ax1.set_xticks(steps_m)
ax1.set_ylim(38.0, 88.5)
ax1.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch06_steepest_ascent_and_scaling")

# %% [markdown]
# **Walkthrough of the Stage-1 climb output above:** At the initial operating center $(15.0\ \mathrm{min}, 165.0\ \mathrm{^\circ C})$, reactor yield sits at a dismal $41.92\ \mathrm{wt\%}$. Stage 1 estimates strong, nearly equal-magnitude coded slopes $\hat{\mathbf{b}} = (+6.58, -6.57)\ \mathrm{wt\%}$ ( calling for longer residence time and cooler jacket temperature ) while center-point curvature remains non-significant at $\alpha = 0.05$ ( $F = 6.32, p = 0.087$ ). Stepping $+5.00\ \mathrm{min}$ and $-4.99\ \mathrm{^\circ C}$ per station lifts true yield rapidly from $41.92\ \mathrm{wt\%}$ ( $m = 0$ ) to $72.60\ \mathrm{wt\%}$ ( $m = 3$ ) and $83.98\ \mathrm{wt\%}$ at $m = 6$ ( $45.00\ \mathrm{min}, 135.05\ \mathrm{^\circ C}$ ), where observed yield also peaks at $83.48\ \mathrm{wt\%}$ before dipping to $82.43\ \mathrm{wt\%}$ at $m = 7$. Re-centering Stage 2 at $m = 6$ shrinks the linear slopes by roughly fivefold while $F_{\mathrm{curv}}$ surges from $6.32$ to $78.43\ ( p = 0.0030 )$, providing an unmistakable statistical signal to halt first-order climbing and augment into a second-order CCD.
#
# ### Noisy Stopping-Rule Trade-Offs and Three-Station Curvature Diagnostics
#
# In sequential plant operation, you do not execute all 8 climb stations blindly; `sq.climb` evaluates stations one batch at a time and stops as soon as an observed batch drops below the previous batch ( $y_m < y_{m-1}$ for $m \ge 2$ ). When step size $s$ is tiny, the deterministic gain $\Delta\mu_m$ between adjacent steps is smaller than the noise difference standard deviation $\sqrt{2}\sigma$, so a random negative measurement fluctuation halts the climb prematurely far down the slope. Requiring **two consecutive decreases** ( $y_m < y_{m-1} < y_{m-2}$ ) filters out isolated single-batch dips at the cost of one extra confirmation run. Below we compare both stopping rules across 250 Monte Carlo climbs per step size $s \in \{0.25, 0.50, 0.75, 1.00, 1.50, 2.00\}$ along the fixed Stage-1 reference direction $\hat{\mathbf{b}} _{\mathrm{ref}}$, and plot center-point curvature residuals across all three experimental stations: the 19-run coating screen (`screening_2k7_3.csv`), Reactor Stage 1, and Reactor Stage 2.

# %%
def climb_two_decreases(objective, coef, step: float, max_steps: int, rng) -> dict:
    path = sq.steepest_ascent_path(coef, step=step, n_steps=max_steps)
    ys = []
    for i, x in enumerate(path):
        ys.append(float(objective(x, rng)))
        if i >= 2 and ys[-1] < ys[-2] < ys[-3]:
            break
    best_i = int(np.argmax(ys))
    return {"best": path[best_i], "n_runs": len(ys)}


step_grid = [0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
mean_one, sd_one, runs_one = [], [], []
mean_two, sd_two, runs_two = [], [], []
b_ref = fit_1["coef"][1:]

for s_val in step_grid:
    y1_end, r1_cnt, y2_end, r2_cnt = [], [], [], []
    for trial in range(250):
        c1 = sq.climb(lambda x, rng: reactor_natural(u0 + du_iso * x, rng), b_ref, step=s_val, max_steps=22, rng=R(300 + trial))
        y1_end.append(reactor_natural(u0 + du_iso * c1["best"], None))
        r1_cnt.append(len(c1["responses"]))
        c2 = climb_two_decreases(
            lambda x, rng: reactor_natural(u0 + du_iso * x, rng), b_ref, step=s_val, max_steps=22, rng=R(300 + trial)
        )
        y2_end.append(reactor_natural(u0 + du_iso * c2["best"], None))
        r2_cnt.append(c2["n_runs"])
    mean_one.append(float(np.mean(y1_end)))
    sd_one.append(float(np.std(y1_end)))
    runs_one.append(float(np.mean(r1_cnt)))
    mean_two.append(float(np.mean(y2_end)))
    sd_two.append(float(np.std(y2_end)))
    runs_two.append(float(np.mean(r2_cnt)))

assert mean_two[0] > mean_one[0] + 2.0, "Two-decrease rule must mitigate premature stopping at small step s = 0.25"

table(
    list(zip(step_grid, mean_one, runs_one, mean_two, runs_two)),
    ["Step s [coded]", "1-decrease yield [wt%]", "1-dec runs", "2-decrease yield [wt%]", "2-dec runs"],
    fmt="%.2f",
)

# Coating-line center-point curvature check from screening_2k7_3.csv
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
yf_coat = scr[scr.run <= 16]["adhesion"].to_numpy(dtype=float)
yc_coat = scr[scr.run > 16]["adhesion"].to_numpy(dtype=float)
cv_coat = fa.curvature_test(scr[scr.run <= 16][list("ABCDEFG")].to_numpy(float), yf_coat, yc_coat)
assert cv_coat["F"] < 1.0 and cv_coat["p"] > 0.50

fig, axes = figure(1, 2, width=7.8, height=3.5)

ax0 = axes[0]
s_arr = np.array(step_grid)
m1_arr, sd1_arr = np.array(mean_one), np.array(sd_one)
m2_arr, sd2_arr = np.array(mean_two), np.array(sd_two)
ax0.fill_between(s_arr, m1_arr - sd1_arr, m1_arr + sd1_arr, color=COLORS["peach"], alpha=0.75)
ax0.fill_between(s_arr, m2_arr - sd2_arr, m2_arr + sd2_arr, color=COLORS["ice"], alpha=0.75)
ax0.plot(s_arr, m1_arr, "o-", color=COLORS["crimson"], label="Stop after 1 decrease")
ax0.plot(s_arr, m2_arr, "s-", color=COLORS["cobalt"], label="Stop after 2 decreases")
ax0.axhline(85.0, ls="--", color=COLORS["muted"], lw=1.1, label="True summit (85 wt%)")
panel_label(ax0, "(a)", "Step size & stopping-rule performance")
ax0.set_xlabel(r"Step size $s$ (coded units)")
ax0.set_ylabel("True yield at stopped point (wt%)")
ax0.set_ylim(66.0, 87.5)
ax0.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

ax1 = axes[1]
stations = [
    ("Coating\nscreen", yc_coat - yf_coat.mean(), cv_coat["p"], COLORS["cerulean"]),
    ("Reactor\nStage 1", yc_1 - yf_1.mean(), cv_1["p"], COLORS["cobalt"]),
    ("Reactor\nStage 2", yc_2 - yf_2.mean(), cv_2["p"], COLORS["crimson"]),
]
ax1.axhline(0.0, ls="--", color=COLORS["muted"], lw=1.1, label=r"Planar null ($\bar{y}_C - \bar{y}_F = 0$)")
for idx, (st_name, diffs, pv, col) in enumerate(stations):
    jitter = np.linspace(-0.10, 0.10, len(diffs))
    ax1.scatter(np.full(len(diffs), idx) + jitter, diffs, color=col, s=34, zorder=4)
    ax1.plot([idx - 0.22, idx + 0.22], [diffs.mean(), diffs.mean()], "-", color=COLORS["ink"], lw=2.0, zorder=5)
    ax1.annotate(
        f"$p = {pv:.3f}$" if pv >= 0.001 else f"$p = {pv:.1e}$",
        xy=(idx, float(diffs.max())),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        fontsize=7.9,
        color=COLORS["ink"],
    )
ax1.set_xticks([0, 1, 2])
ax1.set_xticklabels([s[0] for s in stations])
ax1.minorticks_off()
ax1.set_xlim(-0.55, 2.55)
ax1.set_ylim(-2.8, 6.4)
ax1.set_xlabel("Experimental campaign stage")
ax1.set_ylabel(r"Center shift $y_{C,m} - \bar{y}_F$ (N/cm or wt%)")
ax1.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax1, "(b)", "Center-point curvature emergence")

show_figure(fig, "ch06_stopping_and_curvature")

# %% [markdown]
# ### Candid Walkthrough of the Step-Size Comparison Table Above
#
# Inspect the six rows of the step-size table carefully—both what they teach about small steps and why the bottom row (`s = 2.00`) requires careful engineering scrutiny:
#
# - **Why `s = 0.25` stalls under the 1-decrease rule (`76.40 wt%` vs. `83.00 wt%`):** At $s = 0.25$ coded units ( only $1.25\ \mathrm{min}$ and $-1.25\ \mathrm{^\circ C}$ per batch ), reaching the ridge takes roughly $24$ tiny steps. As the slope flattens past $75\ \mathrm{wt\%}$, each step gains less than $1.0\ \mathrm{wt\%}$, whereas the difference of two noisy runs has standard deviation $\sqrt{2}\sigma = \sqrt{2}(0.8) = 1.13\ \mathrm{wt\%}$. A single unlucky fluctuation triggers `y[m] < y[m-1]` early at `76.40 wt%`. Requiring two consecutive decreases filters out isolated noise spikes and lifts mean yield by $+6.60\ \mathrm{wt\%}$ to `83.00 wt%` ( spending `22.88` runs vs. `17.17` ).
# - **Why did `s = 2.00` score `83.97 wt%` in `5.00` runs here—and why shouldn't you blindly leap `s = 2.00` in plant trials?** Notice that in this simulation, all 250 trials climbed along the *fixed* Stage-1 reference slope vector `b_ref = (+6.58, -6.57)`, which happened to aim almost straight across the `(45.0 min, 135.05 °C)` ridge crest—so taking $3$ double-sized steps of $s = 2.00$ landed step $m = 3$ right on top of the exact same `(45.0 min, 135.05 °C)` coordinate as step $m = 6$ of the $s = 1.00$ path. In real plant campaigns where the initial $2^2$ gradient $\hat{\mathbf{b}}$ is itself estimated with random measurement noise from a remote, twisted flank ( which you will simulate across 150 independent noisy $2^2$ startups in *Exercise 2* ), angular uncertainty in $\hat{\mathbf{b}}$ combined with coarse $s = 2.00$ leaps vaults right over narrow ridges and lowers mean achieved yield below $s = 1.00$ while risking unsafe process excursions. In practice, *moderate coded steps* of $s = 0.75$ to $1.00$ (`83.70`–`83.80 wt%` in `8`–`11` runs) hit the sweet spot between noise immunity, run economy, and plant safety.
#
# ### How to Read Figures 1 and 2
#
# - **Figure 1a (`ch06_steepest_ascent_and_scaling`, left, Tier 2 synthetic response-surface climb):**
#   Filled contours display the noise-free `models.hill_process` yield surface in natural operating coordinates $(u_1\text{ in }\mathrm{min}, u_2\text{ in }\mathrm{^\circ C})$. From the initial $2^2$ box centered at $(15.0\ \mathrm{min}, 165.0\ \mathrm{^\circ C})$, the cobalt circle trajectory ( balanced half-ranges $\Delta u_1 = 5\ \mathrm{min}, \Delta u_2 = 5\ \mathrm{^\circ C}$ ) climbs orthogonally across the local contours to within $1.0\ \mathrm{wt\%}$ of the $85.0\ \mathrm{wt\%}$ global maximum star. Doubling only the residence-time coding half-range to $\Delta u_1 = 10\ \mathrm{min}$ ( carmine dashed triangles ) rotates the physical path eastward by Equation (6.6), passing south of the summit crest.
# - **Figure 1b (`ch06_steepest_ascent_and_scaling`, right):**
#   Along the baseline trajectory, the true response rises monotonically from $41.9\ \mathrm{wt\%}$ ( $41.92\ \mathrm{wt\%}$ ) at $m = 0$ to $84.0\ \mathrm{wt\%}$ ( $83.98\ \mathrm{wt\%}$ ) at $m = 6$ before descending on the far flank. The noisy single-run observations peak at $m = 6$ ( vertical plum dotted line at $83.48\ \mathrm{wt\%}$ ), marking the center for Stage 2.
# - **Figure 2a (`ch06_stopping_and_curvature`, left, Monte Carlo stopping study):**
#   Shaded bands indicate $\pm 1\ \mathrm{SD}$ around mean achieved true yield across 250 noisy climbs along `b_ref`. At small step $s = 0.25$, stopping after a single decrease ( crimson ) stalls at $76.4\ \mathrm{wt\%}$ with wide scatter; requiring two consecutive decreases ( cobalt ) holds mean achieved yield at or above $83.0\ \mathrm{wt\%}$ across the entire $s \in [0.25, 2.00]$ range.
# - **Figure 2b (`ch06_stopping_and_curvature`, right, three-station curvature diagnostics):**
#   Individual center replicates minus the factorial corner mean ( $y_{C,m} - \bar{y} _F$ ) remain consistent with the planar null ( $\bar{y} _C - \bar{y} _F = 0$ ) at $\alpha = 0.05$ for both the coating screen (`screening_2k7_3.csv`, $p = 0.658$ ) and Reactor Stage 1 ( $p = 0.087$ ), green-lighting a first-order ascent. At Reactor Stage 2 near the summit, all four center runs jump $+3.2$ to $+4.5\ \mathrm{wt\%}$ above the corner average ( $p = 0.003$ ), diagnosing strong concave summit curvature ( $\sum \beta_{jj} < 0$ ) and triggering axial augmentation into a Central Composite Design ( Chapter 07 ).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Premature climb termination** | Small step $s$ gives deterministic step gain $\Delta\mu < \sqrt{2}\sigma$, so noise triggers `y[m] < y[m-1]` early | Compare expected gain $\lVert \hat{\mathbf{b}} \rVert \Delta x$ against $s_{\mathrm{pure}}$ from center runs | Use $s \approx 0.75$ to $1.0$ coded units, replicate path points ( Exercise 1 ), or require two consecutive decreases |
# | **Skewed physical climb direction** | Disproportionate coding ranges ( wide $\Delta u_1$, narrow $\Delta u_2$ ) weight physical steps by $(\Delta u_j)^2$ | Inspect natural step vector $\Delta \mathbf{u}^{\mathrm{step}}$ before executing plant batches | Choose half-ranges $\Delta u_j$ commensurate with physical sensitivity and safe operating margins |
# | **Twisted ridge missed by straight ray** | Large interaction $\hat{\beta} _{12}$ rotates true gradient $\nabla y(\mathbf{x}) = \mathbf{b} + 2\mathbf{B}\mathbf{x}$ away from $\hat{\mathbf{b}}$ as $\lVert \mathbf{x} \rVert$ grows | Audit two-factor interaction contrasts in Stage 1 before climbing | Take $4$ to $6$ steps, stop at the local crest, and run a re-centered factorial to re-orient or augment |
# | **Pseudo-replicated center runs** | Operator draws 4 lab aliquots from a single center batch instead of resetting the reactor 4 independent times | $s_{\mathrm{pure}}^2$ appears unrealistically tiny; $F_{\mathrm{curv}}$ flags false alarms everywhere | Intersperse genuine reset center runs across the beginning, middle, and end of the factorial schedule |
#
# ### Key Takeaways
#
# - Appending $n_C$ center runs at $\mathbf{x} = \mathbf{0}$ leaves all orthogonal $2^k$ main-effect and interaction estimates completely invariant while providing $n_C - 1$ pure-error degrees of freedom and a 1-df two-sample test for $\sum_{j=1}^k \beta_{jj}$ via $SS_{\mathrm{curv}} = n_F n_C (\bar{y} _F - \bar{y} _C)^2 / (n_F + n_C)$.
# - Box-Wilson steepest ascent steps proportionally to coded slopes $\hat{\mathbf{b}}$, translating into physical increments $\Delta u_j^{\mathrm{step}} \propto \gamma_j (\Delta u_j)^2$ —making factor coding half-ranges an explicit metric decision.
# - Steepest ascent is a fast transit compass, not a precision summit locator: once a re-centered factorial exhibits diminished slopes and significant $F_{\mathrm{curv}}$, stop climbing and append axial star runs ( Chapter 07 ).
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why must the four center runs in a 2^2 + 4 design be interspersed across the corner run schedule rather than executed back-to-back at the end?</strong></summary>
#
# Executing four center runs back-to-back without resetting reactor temperature, feed flow, and pressure measures only short-term analytical repeatability rather than genuine batch-to-batch setup variance $\sigma^2$. Because $s_{\mathrm{pure}}^2$ sits in the denominator of $F_{\mathrm{curv}} = SS_{\mathrm{curv}} / s_{\mathrm{pure}}^2$, underestimating $s_{\mathrm{pure}}^2$ produces false-positive curvature alarms; spacing center runs across the beginning, middle, and end of the shift also exposes chronological catalyst or sensor drift.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Suppose a 2^3 + 4 center design yields corner mean 62.1 and center mean 62.0 (F_curv = 0.04), yet one two-factor interaction estimate b_12 = +6.5 is five times larger than any main effect. Is the surface planar?</strong></summary>
#
# No. Center runs detect only the sum of pure-quadratic curvatures $\beta_{11} + \beta_{22} + \beta_{33}$. A pure bilinear saddle $y = \beta_0 + \beta_{12}x_1 x_2$ has $\beta_{jj} = 0$ everywhere, so $\mathbb{E}[\bar{y} _F - \bar{y} _C] = 0$, yet twists strongly along the diagonals $x_1 = \pm x_2$. When main effects are tiny and $\hat{\beta} _{12}$ dominates, the linear gradient at $\mathbf{0}$ vanishes; the engineer must explore along the rising interaction diagonal ( $x_1$ and $x_2$ having the same sign when $\hat{\beta} _{12} > 0$ ) or fit a full second-order model.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: If an engineer converts residence-time units from minutes to seconds without changing the physical experimental corners, does the physical steepest-ascent path rotate?</strong></summary>
#
# No, provided the physical corner setpoints remain unchanged. Converting $\Delta u_1 = 5\ \mathrm{min}$ to $300\ \mathrm{s}$ multiplies $\Delta u_1$ by $60$ while dividing the physical derivative $\gamma_1 = \partial y / \partial u_1$ by $60$, leaving the coded slope $b_1 = \gamma_1 \Delta u_1$ and coded step $\Delta x_1$ identical, while $\Delta u_1^{\mathrm{step}} = 300 \Delta x_1\ \mathrm{s} = 5 \Delta x_1\ \mathrm{min}$ lands on the exact same physical clock time. Path rotation occurs only when you change the physical half-range $\Delta u_1$ relative to $\Delta u_2$.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Implement `steepest_ascent_mine(coef, step, n_steps)` from Equation (6.5) and assert exact agreement with `sq.steepest_ascent_path` on $\hat{\mathbf{b}} = (2.4, -1.6, 0.8)^\top$. Next, simulate 200 noisy climbs on `models.hill_process` from $\mathbf{z} _0 = (-1.5, +1.5)$ with half-width $0.5$ at step $s = 0.5$ coded units comparing $r \in \{1, 2, 3\}$ replicate runs averaged at each path step under the single-decrease stopping rule; assert that $r = 2$ raises mean achieved true yield by at least $0.5\ \mathrm{wt\%}$ and reduces trial-to-trial yield SD by more than $30\%$ relative to $r = 1$ while quantifying total run cost.
# 2. **[Diagnose]** Start far down the flank of `models.hill_process` at $\mathbf{z} _0 = (-2.5, +2.5)$ ( half-width $0.5$ ) and run 150 simulated experiments ( re-estimating the initial $2^2$ slopes under noise each trial ) for step sizes $s \in \{0.25, 0.50, 1.00, 2.00\}$ coded units using `sq.climb` (`max_steps=30`). Assert that $s = 1.00$ achieves higher mean final true yield than both $s = 0.25$ ( premature noise stopping ) and $s = 2.00$ ( coarse discretization overshoot ), and explain the bias-variance trade-off.
# 3. **[Extend]** Demonstrate silent center-point failure on a symmetric saddle: evaluate a balanced saddle $y_{\mathrm{bal}}(\mathbf{x}) = 100 + 4x_1 - 3x_2 + 5x_1^2 - 5x_2^2 + \varepsilon$ with $\sigma = 0.8$ ( comparing against `models.viscosity_surface`, whose pure-quadratic trace is $-6 + 4 - 2 = -4 \neq 0$ ) on a $2^2 + 5$ center-point design across 200 Monte Carlo trials. Assert that on $y_{\mathrm{bal}}$ the empirical rejection rate of `fa.curvature_test` at $\alpha = 0.05$ stays below $0.09$ despite strong $\pm 5$ quadratic curvature, whereas adding 4 axial runs at $\alpha = \sqrt{2}$ detects $\beta_{11}$ and $\beta_{22}$ with power exceeding $0.99$.
#
# Complete step-by-step derivations, annotated verification code, and result walkthroughs appear in the [Worked Solutions](../solutions/06_solutions.ipynb).
#
# ### References
#
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters* (2nd ed., Chapters 11–12). Wiley.
# - Box, G. E. P., & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. *Journal of the Royal Statistical Society: Series B*, 13(1), 1–45.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology* (4th ed., Chapter 5). Wiley.
