# Notation and Mathematical Conventions

Throughout the 20 chapters, worked solutions, and `engdoe` modules, matrices are written in bold uppercase ($\mathbf{X}, \mathbf{M}, \mathbf{B}$), column vectors in bold lowercase ($\mathbf{x}, \mathbf{y}, \mathbf{b}$), natural engineering variables in physical units as $u_j$, and dimensionless coded experimental coordinates as $x_j$.

## Natural vs. Coded Coordinates and Linear Models (`linmod`, `analysis`)

| Symbol | Formula / Domain | Meaning |
|---|---|---|
| $u_j \in [u_{j,\min}, u_{j,\max}]$ | Physical units ($^\circ\text{C}$, $\text{kPa}$, $\text{min}$, $\text{wt\%}$) | Natural level of factor $j \in \{1, \dots, k\}$ |
| $u_{j,0}, \Delta u_j$ | $u_{j,0} = \frac{1}{2}(u_{j,\min} + u_{j,\max})$, $\Delta u_j = \frac{1}{2}(u_{j,\max} - u_{j,\min})$ | Center level and half-range (step scale) of factor $j$ |
| $x_j = (u_j - u_{j,0})/\Delta u_j$ | Dimensionless ($[-1, +1]$ on factorial cube; $\pm\alpha$ on CCD stars) | Coded experimental coordinate |
| $N$ (or $n$), $p$ | Positive integers | Total experimental runs and number of fitted model columns |
| $\mathbf{M} \in \mathbb{R}^{N \times p}$ | Model matrix ($M_{ui} = f_i(\mathbf{x}_u)$) | Expanded regression design matrix (`polynomial_matrix` / `model_matrix`) |
| $\hat{\boldsymbol{\beta}} = (\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{M}^\top\mathbf{y}$ | $\mathbb{R}^p$ | Ordinary least-squares (OLS) parameter estimate (`linmod.fit` via SVD) |
| $\mathbf{H} = \mathbf{M}(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{M}^\top$ | $\mathbb{R}^{N \times N}$, $\operatorname{tr}(\mathbf{H}) = \operatorname{rank}(\mathbf{M})$ | Orthogonal projection (hat) matrix with leverages $h_{uu} = H_{uu}$ |
| $e_u = y_u - \hat{y}_u$, $s^2 = \mathrm{RSS}/(N - p)$ | Response units, squared response units | Raw residual and residual mean square ($MS_E$) |
| $\mathrm{PRESS} = \sum_{u=1}^N [e_u / (1 - h_{uu})]^2$ | Squared response units | Allen's (1974) analytic leave-one-out Prediction Error Sum of Squares |
| $R_{\text{pred}}^2 = 1 - \mathrm{PRESS}/\mathrm{TSS}$ | $(-\infty, 1]$ | Leave-one-out predictive coefficient of determination |
| $D_u = \frac{e_u^2}{p s^2}\frac{h_{uu}}{(1 - h_{uu})^2}$ | Dimensionless | Cook's (1977) influence distance |

## Factorials, Fractions, and Screening (`factorial`, `fractional`, `screening`)

| Symbol | Definition | Meaning |
|---|---|---|
| $\hat{\tau}_j = \bar{y}_{j+} - \bar{y}_{j-} = 2\hat{\beta}_j$ | $\frac{2}{N}\mathbf{m}_j^\top\mathbf{y}$ on orthogonal $\{\pm 1\}$ columns | Two-level factorial effect (full change from $-1$ to $+1$, twice the slope $\hat{\beta}_j$) |
| $\operatorname{Var}(\hat{\tau}_j) = \frac{4\sigma^2}{N}$ | Squared response units | Exact variance of every orthogonal two-level factorial contrast |
| $s_0 = 1.5\,\operatorname{median}\lvert c_j \rvert$ | Initial scale ($1/\Phi^{-1}(0.75) \approx 1.4826$) | First-stage Lenth (1989) median scale across $m$ orthogonal contrasts |
| $\mathrm{PSE} = 1.5\,\operatorname{median}\{\lvert c_j \rvert < 2.5 s_0\}$ | Response units | Lenth's trimmed Pseudo Standard Error |
| $\mathrm{ME}, \mathrm{SME}$ | $t_{1-\alpha/2,\,m/3}\,\mathrm{PSE}$, $t_{\gamma,\,m/3}\,\mathrm{PSE}$ | Individual and simultaneous Lenth margins ($\gamma = [1 + (1-\alpha)^{1/m}]/2$) |
| $I = W_1 = \dots = W_{2^p-1}$ | Subgroup of $\mathbb{Z}_2^k$ of order $2^p$ | Defining contrast subgroup of a regular $2^{k-p}$ fraction |
| $R = \min_{g \ne I} \lvert W_g \rvert$ | Integer $\ge 3$ (written $\mathrm{III}, \mathrm{IV}, \mathrm{V}, \dots$) | Design resolution (shortest word length in the defining relation) |
| $W = (A_3, A_4, \dots, A_k)$ | Counts of length-$\ell$ defining words | Word-length pattern minimized lexicographically under Fries–Hunter minimum aberration |
| $\mathbf{A} = (\mathbf{X}_1^\top\mathbf{X}_1)^{-1}\mathbf{X}_1^\top\mathbf{X}_2$ | $\mathbb{E}[\hat{\boldsymbol{\beta}}_1] = \boldsymbol{\beta}_1 + \mathbf{A}\boldsymbol{\beta}_2$ | Alias (bias) matrix of omitted model columns $\mathbf{X}_2$ on fitted columns $\mathbf{X}_1$ |
| $\mu_j^{\ast}, \sigma_j$ | Mean of $\lvert d_j^{(r)} \rvert$ and SD of $d_j^{(r)}$ | Morris (1991) / Campolongo et al. (2007) elementary-effect sensitivity indices |

## Response Surfaces, Optimal Designs, and Mixtures (`rsm`, `optimal`, `mixture`)

| Symbol | Definition | Meaning |
|---|---|---|
| $\hat{y}(\mathbf{x}) = \hat{\beta}_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x}$ | $B_{ii} = \hat{\beta}_{ii}$, $B_{ij} = \frac{1}{2}\hat{\beta}_{ij}\ (i \ne j)$ | Matrix form of the fitted second-order response surface |
| $\alpha = n_F^{1/4}$ | Axial star distance | Box–Hunter (1957) rotatable CCD star distance ($\sum x_{iu}^4 = 3\sum x_{iu}^2 x_{ju}^2$) |
| $\mathbf{x}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ | $\hat{y}_s = \hat{\beta}_0 + \frac{1}{2}\mathbf{b}^\top\mathbf{x}_s$ | Stationary point and predicted stationary response |
| $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ | $\mu > \lambda_{\max}(\mathbf{B})$ for max on $\lVert\mathbf{x}\rVert_2 = R$ | Hoerl (1959) / Draper (1963) constrained Lagrangian ridge locus |
| $\operatorname{SPV}(\mathbf{x}) = N\,\mathbf{f}(\mathbf{x})^\top(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{f}(\mathbf{x})$ | Dimensionless ($\max_{\mathbf{x}\in\mathcal{X}}\operatorname{SPV}(\mathbf{x}) \ge p$) | Scaled Prediction Variance (Kiefer–Wolfowitz lower bound $p$ at $D$/$G$-optimum) |
| $\Delta_{q-1} = \{\mathbf{x} \in \mathbb{R}_{\ge 0}^q : \sum_{i=1}^q x_i = 1\}$ | $(q-1)$-dimensional simplex | Mixture proportion domain (eliminating separate $\beta_0$ and pure $x_i^2$) |
| $x_i' = (x_i - L_i)/(1 - \sum_{\ell=1}^q L_\ell)$ | $\sum_{i=1}^q x_i' = 1,\ x_i' \ge 0$ | Kurotori $L$-pseudocomponent transformation |

## Blocking, Mixed ANOVA, Split-Plots, Robust Design, Power & QMC (`blocking`, `anova`, `robustdesign`, `power`, `spacefilling`)

| Symbol | Definition | Meaning |
|---|---|---|
| $(t, b, r, k, \lambda)$ | $tr = bk$, $\lambda(t - 1) = r(k - 1)$ | BIBD parameters with intra-block efficiency factor $E = \lambda t / (r k)$ |
| $\eta_{ij} \sim \mathcal{N}(0, \sigma_{\text{WP}}^2)$, $\varepsilon_{ijk} \sim \mathcal{N}(0, \sigma_{\text{SP}}^2)$ | $\mathbb{E}[MS_{\text{WP err}}] = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2$ | Two-stratum whole-plot and subplot variance components in split-plot layouts |
| $\hat{\nu} = \frac{(\sum_i c_i MS_i)^2}{\sum_i (c_i MS_i)^2 / \nu_i}$ | Positive real degrees of freedom | Satterthwaite (1946) synthesized denominator degrees of freedom |
| $Q = (\bar{y}_{\max} - \bar{y}_{\min}) / \sqrt{MS_E / n}$ | Studentized range $q_{1-\alpha,\,k,\,\nu}$ | Tukey's (1949) Honest Significant Difference test statistic |
| $\operatorname{Var}_{\mathbf{z}}(y \mid \mathbf{x}) = \sigma_\varepsilon^2 + \sum_{j=1}^{k_z} (\gamma_j + \sum_{i=1}^{k_x}\delta_{ij}x_i)^2 \sigma_{z_j}^2$ | Squared response units | Transmitted noise variance in a combined control $\times$ noise response model |
| $\delta_{\text{ncp}} = \frac{\Delta}{2\sigma/\sqrt{N}}$, $\lambda = \frac{n\sum_{i=1}^a \tau_i^2}{\sigma^2}$ | Textbook $\Phi = \sqrt{\lambda / a}$ | Noncentral-$t$ and noncentral-$F$ power parameters |
| $D_N^{\ast}(\mathbf{X})$ | $\left[\int_{[0,1]^d} \left(\frac{1}{N}\sum_{u=1}^N \mathbb{I}\{\mathbf{x}_u \in [\mathbf{0},\mathbf{t})\} - \prod_{j=1}^d t_j\right)^2 d\mathbf{t}\right]^{1/2}$ | Warnock (1972) analytical $L_2^{\ast}$ star discrepancy |
