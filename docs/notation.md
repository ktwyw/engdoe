# Notation and Mathematical Conventions

Throughout the 20 chapters, worked-solution tutorials, and `engdoe` modules:

- **Matrices** are written in bold uppercase ($\mathbf{X}, \mathbf{M}, \mathbf{B}$), and **column vectors** in bold lowercase ($\mathbf{x}, \mathbf{y}, \mathbf{b}$).
- **Natural engineering settings** in physical units ($^\circ\text{C}$, $\text{kPa}$, $\text{min}$, $\text{wt\%}$) are written $u_j$, and **dimensionless coded experimental coordinates** are written $x_j$.

```{important}
**Two Factor-of-2 Conventions Every Self-Learner Should Check First**

1. **Full Factorial Effect ($\tau_j$) vs. Coded Regression Slope ($\beta_j$):**
   In a two-level design coded at $x_j \in \{-1, +1\}$, stepping from the low corner ($x_j = -1$) to the high corner ($x_j = +1$) spans **two** coded units ($\Delta x_j = (+1) - (-1) = 2$).
   - The **regression coefficient (half-effect)** $\hat{\beta}_j$ in $\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x_1 + \dots$ measures the change per **1 coded unit** (center $0 \to +1$).
   - The **full factorial effect** $\hat{\tau}_j = \bar{y}_{j+} - \bar{y}_{j-}$ measures the total change across the full span ($-1 \to +1$).
   - Therefore, **$\hat{\tau}_j = 2\hat{\beta}_j$** and **$\operatorname{SE}(\hat{\tau}_j) = 2\operatorname{SE}(\hat{\beta}_j) = 2\sigma/\sqrt{N}$**, so their $t$-statistic $\hat{\tau}_j / \operatorname{SE}(\hat{\tau}_j) = \hat{\beta}_j / \operatorname{SE}(\hat{\beta}_j)$ is identical.
   - *Quick numeric check:* If yield averages $60\%$ at $x_1 = -1$ and $72\%$ at $x_1 = +1$, then $\hat{\beta}_0 = 66\%$, regression slope $\hat{\beta}_1 = +6\%$, and full factorial effect $\hat{\tau}_1 = 72\% - 60\% = +12\% = 2\hat{\beta}_1$.

2. **Quadratic Matrix Off-Diagonal Halving ($B_{ij} = \frac{1}{2}\hat{\beta}_{ij}$):**
   Expanding $\mathbf{x}^\top\mathbf{B}\mathbf{x}$ for $k = 2$ gives $B_{11}x_1^2 + (B_{12} + B_{21})x_1 x_2 + B_{22}x_2^2 = B_{11}x_1^2 + 2 B_{12} x_1 x_2 + B_{22}x_2^2$. Matching $\hat{\beta}_{11}x_1^2 + \hat{\beta}_{12}x_1 x_2 + \hat{\beta}_{22}x_2^2$ requires **$B_{ii} = \hat{\beta}_{ii}$** on the diagonal and **$B_{ij} = B_{ji} = \frac{1}{2}\hat{\beta}_{ij}$** off the diagonal (`rsm.coefficient_matrices`).
```

---

## 1. Natural vs. Coded Coordinates and Linear Models (`linmod`, `analysis`)

| Symbol | Formula / Domain | Plain-English Experimental Meaning |
|---|---|---|
| $u_j \in [u_{j,\text{low}}, u_{j,\text{high}}]$ | Physical units ($^\circ\text{C}$, $\text{kPa}$, $\text{min}$, $\text{wt\%}$) | Natural physical setpoint of controllable factor $j \in \{1, \dots, k\}$ |
| $u_{j,0}, \Delta u_j$ | $u_{j,0} = \frac{1}{2}(u_{j,\text{low}} + u_{j,\text{high}})$, $\Delta u_j = \frac{1}{2}(u_{j,\text{high}} - u_{j,\text{low}})$ | Physical midpoint ($x_j = 0$) and half-span ($1$ coded step) of factor $j$ |
| $x_j = (u_j - u_{j,0})/\Delta u_j$ | Dimensionless ($[-1, +1]$ on cube; $\pm\alpha$ on CCD stars) | Dimensionless coded coordinate placing all factors on equal numeric scale |
| $N$ (or $n$), $p$ | Positive integers ($N \ge p$ for full rank) | Total executed runs $N$ and total estimated model parameters $p$ |
| $\mathbf{M} \in \mathbb{R}^{N \times p}$ | $M_{ui} = f_i(\mathbf{x}_u)$ | Expanded regression matrix containing intercept, linear, interaction, and quadratic columns |
| $\hat{\boldsymbol{\beta}} = (\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{M}^\top\mathbf{y}$ | $\mathbb{R}^p$ (`linmod.fit` via SVD) | Least-squares coefficients minimizing $\sum_{u=1}^N (y_u - \hat{y}_u)^2$ |
| $\mathbf{H} = \mathbf{M}(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{M}^\top$ | $\mathbb{R}^{N \times N}$, $\sum_{u=1}^N h_{uu} = p$ | Hat (projection) matrix; diagonal **leverage** $h_{uu} \in [0, 1]$ measures how strongly run $u$ pulls $\hat{y}_u$ toward $y_u$ |
| $e_u = y_u - \hat{y}_u$, $s^2 = \mathrm{RSS}/(N - p)$ | Response units, squared response units | Residual at run $u$ and residual mean square ($MS_E$) estimating $\sigma^2$ on $\nu = N - p$ df |
| $s_{\text{PE}}^2$, $F_{\text{LoF}} = MS_{\text{LoF}} / s_{\text{PE}}^2$ | Pure-error variance on $\sum (r_g - 1)$ df | Model-free repeatability variance from true replicates, and Lack-of-Fit $F$-ratio ($p_{\text{LoF}} > 0.05$ indicates adequate model form) |
| $\mathrm{PRESS} = \sum_{u=1}^N [e_u / (1 - h_{uu})]^2$ | Allen (1974) leave-one-out shortcut | Exact sum of squared prediction errors when each run $u$ is predicted without having been used in the fit |
| $R_{\text{pred}}^2 = 1 - \mathrm{PRESS}/\mathrm{TSS}$ | $(-\infty, 1]$ | Predictive $R^2$ guarding against overfitting (drops sharply when too many terms chase noise) |
| $D_u = \frac{e_u^2}{p s^2}\frac{h_{uu}}{(1 - h_{uu})^2}$ | Cook (1977) distance | How far all $p$ fitted coefficients shift jointly if run $u$ is deleted ($D_u > 0.5\text{–}1$ flags an influential run or typo) |

---

## 2. Factorials, Fractions, and Screening (`factorial`, `fractional`, `screening`)

| Symbol | Definition | Plain-English Experimental Meaning |
|---|---|---|
| $\hat{\tau}_j = \bar{y}_{j+} - \bar{y}_{j-} = 2\hat{\beta}_j$ | $\frac{2}{N}\mathbf{m}_j^\top\mathbf{y}$ on orthogonal $\{\pm 1\}$ columns | Average response at the $+1$ face minus average response at the $-1$ face across all $N$ runs |
| $\operatorname{Var}(\hat{\tau}_j) = \frac{4\sigma^2}{N}$ | Squared response units | Contrast variance in any orthogonal two-level design (depends only on total runs $N$, independent of factor count $k$) |
| $s_0 = 1.5\,\operatorname{median}\lvert c_j \rvert$ | $1/\Phi^{-1}(0.75) \approx 1.4826 \approx 1.5$ | Initial Lenth (1989) noise estimate from the median magnitude of all $m$ contrasts |
| $\mathrm{PSE} = 1.5\,\operatorname{median}\{\lvert c_j \rvert < 2.5 s_0\}$ | Response units (`factorial.lenth`) | Lenth's **Pseudo Standard Error** after trimming large active-effect candidates above $2.5 s_0$ |
| $\mathrm{ME}, \mathrm{SME}$ | $t_{1-\alpha/2,\,m/3}\,\mathrm{PSE}$, $t_{\gamma,\,m/3}\,\mathrm{PSE}$ | **Margin of Error** (per-contrast cutoff) and **Simultaneous Margin of Error** (Šidák family-wise cutoff across all $m$ contrasts, $\gamma = [1 + (1-\alpha)^{1/m}]/2$) |
| $P(\text{active}_j \mid \mathbf{y})$ | Box & Meyer (1986) (`analysis.box_meyer_posteriors`) | Bayesian probability that contrast $j$ came from a wide active signal distribution ($k\tau$) rather than background noise ($\tau$) |
| $I = W_1 = \dots = W_{2^p-1}$ | Defining contrast subgroup of size $2^p$ | All interaction words fixed identically to $+1$ (or $-1$) in a $2^{k-p}$ fractional factorial; multiplying any effect by this list reveals every effect aliased with it |
| $R = \min_{g \ne I} \lvert W_g \rvert$ | Roman numeral $\mathrm{III}, \mathrm{IV}, \mathrm{V}, \dots$ | **Resolution** (length of shortest defining word): $\mathrm{III}$ aliases main effects with 2FIs; $\mathrm{IV}$ clears main effects from 2FIs; $\mathrm{V}$ clears both main effects and 2FIs |
| $W = (A_3, A_4, \dots, A_k)$ | Counts of length-$\ell$ defining words | **Word-length pattern**; **minimum aberration** picks the fraction with the fewest short words $(A_3, A_4, \dots)$ |
| $\mathbf{A} = (\mathbf{X}_1^\top\mathbf{X}_1)^{-1}\mathbf{X}_1^\top\mathbf{X}_2$ | $\mathbb{E}[\hat{\boldsymbol{\beta}}_1] = \boldsymbol{\beta}_1 + \mathbf{A}\boldsymbol{\beta}_2$ | **Alias matrix** showing exactly how much each omitted interaction in $\mathbf{X}_2$ leaks into each fitted main effect in $\mathbf{X}_1$ |
| $\mu_j^{\ast}, \sigma_j$ | Mean of $\lvert d_j^{(r)} \rvert$ and SD of $d_j^{(r)}$ | Morris (1991) global sensitivity metrics: large $\mu_j^{\ast}$ means factor $j$ is influential; large $\sigma_j$ means factor $j$ curves or interacts with other inputs |

---

## 3. Response Surfaces, Optimal Designs, and Mixtures (`rsm`, `optimal`, `mixture`)

| Symbol | Definition | Plain-English Experimental Meaning |
|---|---|---|
| $\hat{y}(\mathbf{x}) = \hat{\beta}_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x}$ | $B_{ii} = \hat{\beta}_{ii}$, $B_{ij} = \frac{1}{2}\hat{\beta}_{ij}\ (i \ne j)$ | Fitted curved second-order surface near an operating peak, valley, or saddle |
| $\alpha = n_F^{1/4}$ | Rotatable CCD axial star distance | Distance of the $2k$ star runs ($\pm\alpha$ along each axis) making prediction uncertainty equal in all compass directions at radius $R$ |
| $\mathbf{x}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ | $\hat{y}_s = \hat{\beta}_0 + \frac{1}{2}\mathbf{b}^\top\mathbf{x}_s$ | **Stationary point** where $\nabla\hat{y} = \mathbf{0}$ (a peak if all eigenvalues of $\mathbf{B}$ are negative, bowl if all positive, saddle if mixed) |
| $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ | $\mu > \lambda_{\max}(\mathbf{B})$ for max on $\lVert\mathbf{x}\rVert_2 = R$ | **Hoerl–Draper ridge locus**: traces the highest predicted response on every sphere of radius $R$ when $\mathbf{x}_s$ is a saddle or lies outside safe bounds |
| $\operatorname{SPV}(\mathbf{x}) = N\,\mathbf{f}(\mathbf{x})^\top(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ | $N \operatorname{Var}[\hat{y}(\mathbf{x})]/\sigma^2 \ge p$ at maximum | **Scaled Prediction Variance**: per-run prediction uncertainty at $\mathbf{x}$ relative to $\sigma^2/N$; Kiefer–Wolfowitz proves $\max_{\mathbf{x}} \operatorname{SPV}(\mathbf{x}) \ge p$ |
| $\Delta_{q-1} = \{\mathbf{x} \ge \mathbf{0} : \sum_{i=1}^q x_i = 1\}$ | $(q-1)$-dimensional mixture simplex | Blend composition domain where proportions sum to $100\%$, requiring **Scheffé canonical polynomials** without a separate $\beta_0$ or pure $x_i^2$ |
| $x_i' = (x_i - L_i)/(1 - \sum_{\ell=1}^q L_\ell)$ | $\sum_{i=1}^q x_i' = 1,\ x_i' \ge 0$ | **L-pseudocomponents** rescaling a lower-bounded blend window ($x_i \ge L_i$) back onto a full $[0, 1]$ simplex |

---

## 4. Blocking, Mixed ANOVA, Split-Plots, Robust Design, Power & QMC (`blocking`, `anova`, `robustdesign`, `power`, `spacefilling`)

| Symbol | Definition | Plain-English Experimental Meaning |
|---|---|---|
| $(t, b, r, k, \lambda)$ | $tr = bk$, $\lambda(t - 1) = r(k - 1)$ | **Balanced Incomplete Block Design** parameters ($t$ treatments in $b$ small blocks of size $k < t$, each pair meeting $\lambda$ times), with efficiency $E = \lambda t/(rk)$ |
| $\mathbb{E}[MS_{\text{source}}]$ | Cornfield–Tukey Expected Mean Squares | Average value of an ANOVA mean square under random batch/lot variation; identifies the exact denominator mean square for valid $F$-tests |
| $\eta_{ij} \sim \mathcal{N}(0, \sigma_{\text{WP}}^2)$, $\varepsilon_{ijk} \sim \mathcal{N}(0, \sigma_{\text{SP}}^2)$ | $\mathbb{E}[MS_{\text{WP err}}] = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2$ | Whole-plot (oven-reset) and subplot (within-heat tray) noise components in a two-stratum **split-plot** experiment |
| $\hat{\nu} = \frac{(\sum_i c_i MS_i)^2}{\sum_i (c_i MS_i)^2 / \nu_i}$ | Satterthwaite (1946) (`anova.satterthwaite`) | Effective degrees of freedom when an exact variance denominator must be synthesized by combining two or more mean squares |
| $Q = (\bar{y}_{\max} - \bar{y}_{\min}) / \sqrt{MS_E / n}$ | Studentized range $q_{1-\alpha,\,k,\,\nu}$ | **Tukey's HSD** statistic protecting all $k(k-1)/2$ pairwise group comparisons simultaneously at family-wise error rate $\alpha$ |
| $\operatorname{Var}_{\mathbf{z}}(y \mid \mathbf{x}) = \sigma_\varepsilon^2 + \sum_{j=1}^{k_z} (\frac{\partial y}{\partial z_j})^2 \sigma_{z_j}^2$ | Combined-array transmitted variance | Output variance caused by uncontrolled field/material noise $\mathbf{z}$, minimized by choosing control settings $\mathbf{x}$ that flatten noise slopes $\partial y / \partial z_j = \gamma_j + \sum_i \delta_{ij} x_i$ |
| $\delta_{\text{ncp}} = \frac{\sqrt{N}}{2}\frac{\Delta}{\sigma}$, $\lambda = \frac{n\sum_{i=1}^a \tau_i^2}{\sigma^2}$ | Textbook OC chart $\Phi = \sqrt{\lambda / a}$ | Signal-to-noise **noncentrality parameters** governing detection power $1 - \beta$ in $2^k$ factorials (noncentral $t$) and one-way ANOVA (noncentral $F$) |
| $D_N^{\ast}(\mathbf{X})$ | Warnock (1972) analytical $L_2^{\ast}$ discrepancy | Root-mean-square mismatch between the fraction of points landing inside anchored boxes $[\mathbf{0}, \mathbf{t})$ and box volume $\prod_j t_j$ across $[0, 1]^d$ |
