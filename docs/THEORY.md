# Mathematical Theory Overview

This summary collects the mathematical identities implemented across `src/engdoe/` and tested by the 206 checks in [`docs/VALIDATION.md`](VALIDATION.md).

## 1. Two-Level Factorials, Regular Fractions, and Screening (`factorial`, `fractional`, `screening`)

In a $2^k$ factorial design coded in $x_{uj} \in \{-1, +1\}$, the expanded $N \times 2^k$ model matrix $\mathbf{M}$ ($N = 2^k$) is a Hadamard matrix satisfying $\mathbf{M}^\top\mathbf{M} = N\mathbf{I}$. Consequently, every factorial effect $\tau_S = \mu_{S+} - \mu_{S-}$ is estimated independently from all $N$ runs:

$$
\hat{\tau}_S = \frac{2}{N}\mathbf{m}_S^\top\mathbf{y} = 2\hat{\beta}_S, \qquad \operatorname{Var}(\hat{\tau}_S) = \frac{4\sigma^2}{N}, \qquad \operatorname{Var}(\bar{y}) = \frac{\sigma^2}{N}.
$$

Yates' (1937) butterfly recurrence evaluates all $2^k$ contrasts $\mathbf{M}^\top\mathbf{y}$ in $k$ passes of $N$ additions/subtractions. When $r = 1$ ($N = 2^k$ unreplicated), pure-error degrees of freedom vanish ($\nu_E = 0$). Under **effect sparsity** (Box & Meyer 1986), inactive contrasts follow $\mathcal{N}(0, \sigma_{\text{eff}}^2)$ independently, motivating two complementary inference tools:

1. **Lenth's (1989) trimmed median PSE**: Because $\Phi^{-1}(0.75) \approx 0.6745 \approx 1/1.4826$, $s_0 = 1.5\,\operatorname{median}\lvert c_j \rvert$ estimates $\sigma_{\text{eff}}$, and trimming large candidates yields $\mathrm{PSE} = 1.5\,\operatorname{median}\{\lvert c_j \rvert : \lvert c_j \rvert < 2.5 s_0\}$ with reference Student-$t$ degrees of freedom $d = m/3$, individual margin $\mathrm{ME} = t_{1-\alpha/2,\,d}\,\mathrm{PSE}$, and simultaneous margin $\mathrm{SME} = t_{\gamma,\,d}\,\mathrm{PSE}$ where $\gamma = [1 + (1-\alpha)^{1/m}]/2$.
2. **Box–Meyer (1986) scale-contaminated posteriors**: Modeling active contrasts with prior probability $\pi$ and variance $k^2 \tau^2$ against inactive variance $\tau^2$ and integrating $\ln\tau$ numerically under Jeffreys' prior $p(\tau) \propto \tau^{-1}$ yields marginal posterior active probabilities $P(\text{active}_j \mid \mathbf{y})$ (`analysis.box_meyer_posteriors`).

A regular $2^{k-p}$ fractional factorial equates $p$ added columns to signed interaction products of $q = k - p$ base columns. The $2^p$ products of these generators form an Abelian subgroup $\mathcal{G} = \{I, W_1, \dots, W_{2^p-1}\} \subset \mathbb{Z}_2^k$ (**defining relation**); multiplying any effect $E$ by $\mathcal{G}$ generates its $2^p$-term alias coset. The **resolution** $R = \min_{g \ne I}\lvert W_g \rvert$ governs projectivity onto any $R - 1$ factors, while the **word-length pattern** $W = (A_3, A_4, \dots, A_k)$ ranks competing designs of equal resolution by **minimum aberration** (Fries & Hunter 1980).

When fitting a reduced model $\mathbf{y} = \mathbf{X}_1\boldsymbol{\beta}_1 + \mathbf{X}_2\boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}$ by OLS on $\mathbf{X}_1$ alone, omitted effects $\boldsymbol{\beta}_2$ bias the estimates through the **alias matrix** $\mathbf{A} = (\mathbf{X}_1^\top\mathbf{X}_1)^{-1}\mathbf{X}_1^\top\mathbf{X}_2$:

$$
\mathbb{E}[\hat{\boldsymbol{\beta}}_1] = \boldsymbol{\beta}_1 + \mathbf{A}\boldsymbol{\beta}_2.
$$

Plackett–Burman (1946) Hadamard designs ($N \equiv 0 \pmod 4$) exhibit partial aliasing ($\lvert A_{ij} \rvert = 1/3$ for $N = 12$). **Definitive Screening Designs** (Jones & Nachtsheim 2011; Xiao, Lin & Bai 2012) stack a skew/symmetric Paley conference matrix $\mathbf{C}$ ($\mathbf{C}^\top\mathbf{C} = (n - 1)\mathbf{I}_n$, $C_{ii} = 0$), its negative $-\mathbf{C}$, and a center run $\mathbf{0}^\top$: fold-over odd/even parity forces $\mathbf{D}^\top\mathbf{X}_{\text{2FI}} = \mathbf{0}$ and $\mathbf{D}^\top(\mathbf{D}^{\circ 2}) = \mathbf{0}$ identically, making all main effects completely orthogonal to every quadratic and two-factor interaction in $2k + 1$ (even $k$) or $2k + 3$ (odd $k$) three-level runs. For high-dimensional computer simulators, **Morris (1991)** randomized one-at-a-time trajectories estimate global importance $\mu_j^{\ast}$ and nonlinearity/interaction spread $\sigma_j$ in $r(k + 1)$ runs.

## 2. Steepest Ascent, Response Surfaces, Optimal Exchange, and Mixtures (`rsm`, `optimal`, `mixture`, `sequential`)

Adding $n_C \ge 2$ center runs at $\mathbf{x} = \mathbf{0}$ to an $n_F$-run factorial leaves all linear/interaction contrasts orthogonal while testing pure quadratic curvature $\sum_{j=1}^k \beta_{jj}$ on $1$ df via

$$
SS_{\text{curv}} = \frac{n_F n_C (\bar{y}_F - \bar{y}_C)^2}{n_F + n_C}, \qquad F_0 = \frac{SS_{\text{curv}}}{s_{\text{PE}}^2}.
$$

While first-order effects dominate, Box & Wilson's (1951) **steepest ascent** steps along $\Delta\mathbf{x} \propto \hat{\mathbf{b}}$ in coded coordinates (requiring careful choice of physical half-ranges $\Delta u_j$, since rescaling $\Delta u_j$ rotates the physical trajectory). Near an extremum or ridge, the full second-order polynomial ($p = (k+1)(k+2)/2$)

$$
\hat{y}(\mathbf{x}) = \hat{\beta}_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x}, \qquad B_{ii} = \hat{\beta}_{ii},\quad B_{ij} = \tfrac{1}{2}\hat{\beta}_{ij}\ (i \ne j),
$$

is fitted on a **Central Composite Design** ($2^k$ or $2_{\text{V}}^{k-p}$ cube + $2k$ axial stars at $\pm\alpha\mathbf{e}_j$ + $n_C$ center points) or a three-level **Box–Behnken (1960)** incomplete-block design. Spherical **rotatability** (prediction variance depending solely on $R = \lVert\mathbf{x}\rVert_2$) requires $\sum_u x_{iu}^4 = 3\sum_u x_{iu}^2 x_{ju}^2$, satisfied by $\alpha = n_F^{1/4}$ in a CCD and by $k \in \{4, 7\}$ in Box–Behnken designs. Stationary analysis solves $\nabla\hat{y}(\mathbf{x}_s) = \mathbf{b} + 2\mathbf{B}\mathbf{x}_s = \mathbf{0} \implies \mathbf{x}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ and diagonalizes $\mathbf{B} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$. When $\mathbf{x}_s$ falls outside the experimental region or forms a saddle/rising ridge, **Hoerl–Draper spectral ridge analysis** solves $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ subject to $\lVert\mathbf{x}\rVert_2 = R$ with $\mu > \lambda_{\max}(\mathbf{B})$ for maximization (and handles boundary-eigenspace degeneracies $\mathbf{v}_{\max}^\top\mathbf{b} = 0$ analytically).

On constrained or irregular domains, **Meyer & Nachtsheim (1995) coordinate exchange** optimizes design functionals of the normalized information matrix $\mathbf{M}(\xi) = N^{-1}\mathbf{M}^\top\mathbf{M}$:

- **$D$-optimality**: maximize $\log\det(\mathbf{M}^\top\mathbf{M})$ (minimizing parameter confidence-ellipsoid volume);
- **$A$-optimality**: maximize $-\operatorname{tr}(\mathbf{M}^\top\mathbf{M})^{-1}$;
- **$I$-optimality**: minimize average Scaled Prediction Variance $N\operatorname{tr}[(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{W}]$ using the exact hyperrectangle moment matrix $\mathbf{W} = \lvert\mathcal{X}\rvert^{-1}\int_{\mathcal{X}}\mathbf{f}(\mathbf{x})\mathbf{f}(\mathbf{x})^\top d\mathbf{x}$;
- **$G$-optimality**: minimize $\max_{\mathbf{x} \in \mathcal{X}}\operatorname{SPV}(\mathbf{x})$, linked to continuous $D$-optimality by the **Kiefer–Wolfowitz (1960) General Equivalence Theorem** ($\max_{\mathbf{x}\in\mathcal{X}}\operatorname{SPV}(\mathbf{x}) \ge p$, with equality at the continuous $D$-/$G$-optimum).

For **mixture experiments** on the $(q-1)$-simplex $\sum_{i=1}^q x_i = 1$, substituting $1 = \sum_i x_i$ and $x_i^2 = x_i(1 - \sum_{j \ne i} x_j)$ removes the redundant intercept and pure quadratics, yielding **Scheffé's (1958)** canonical linear, quadratic, special-cubic, and full-cubic polynomials (for which $\mathbf{1} = \sum_{i=1}^q \mathbf{X}_{:,i} \in \operatorname{col}(\mathbf{M})$, so centered $TSS$ remains exact). Upper and lower component bounds $L_i \le x_i \le U_i$ generate convex sub-polytopes enumerated by **McLean & Anderson (1966)** extreme vertices and **Piepel (1988)** boundary $d$-face centroids.

## 3. Blocking, Mixed-Model EMS, Split-Plots, Robust Design, Power, and QMC (`blocking`, `anova`, `robustdesign`, `power`, `spacefilling`)

In **Balanced Incomplete Block Designs** ($k < t$, $tr = bk$, $\lambda(t-1) = r(k-1)$), treatments and blocks are non-orthogonal; eliminating block effects yields adjusted treatment totals $Q_i = y_{i\cdot} - \frac{1}{k}\sum_{j \in B(i)} B_{\cdot j}$ and intra-block sum of squares $SS_{\text{trt(adj)}} = \frac{k}{\lambda t}\sum_{i=1}^t Q_i^2$ (`blocking.bibd_anova`) with relative efficiency $E = \lambda t / (rk) < 1$.

In **random and mixed-effects layouts** and **split-plot experiments**, **Expected Mean Squares (EMS)** dictate exact $F$-test denominators:

- In a balanced two-way random/mixed model with random factor $B$, $\mathbb{E}[MS_A] = \sigma^2 + n\sigma_{AB}^2 + bn\theta_A$, so $A$ must be tested against $MS_{AB}$ rather than $MS_E$ (and synthesized linear combinations $\sum_i c_i MS_i$ use **Satterthwaite's 1946** degrees of freedom).
- In a **split-plot experiment** with whole-plot random error $\eta_{ij} \sim \mathcal{N}(0, \sigma_{\text{WP}}^2)$ and subplot error $\varepsilon_{ijk} \sim \mathcal{N}(0, \sigma_{\text{SP}}^2)$, $\mathbb{E}[MS_{\text{WP}}] = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2 + \frac{rb}{a-1}\sum_j \alpha_j^2$, requiring the whole-plot error stratum $MS_{\text{Rep}\times\text{WP}}$ on $(r-1)(a-1)$ df; pooling error strata commits **whole-plot pseudoreplication** and severely inflates Type-I false positives.

In **robust parameter design**, fitting a **combined control $\times$ noise response model** (Welch et al. 1990; Shoemaker, Tsui & Wu 1991) $y(\mathbf{x},\mathbf{z}) = \beta_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x} + \boldsymbol{\gamma}^\top\mathbf{z} + \mathbf{x}^\top\boldsymbol{\Delta}\mathbf{z} + \varepsilon$ separates mean targeting $\mathbb{E}_{\mathbf{z}}[y \mid \mathbf{x}]$ from **transmitted noise variance** $\operatorname{Var}_{\mathbf{z}}(y \mid \mathbf{x}) = \sigma_\varepsilon^2 + \sum_{j=1}^{k_z}(\gamma_j + [\boldsymbol{\Delta}^\top\mathbf{x}]_j)^2\sigma_{z_j}^2$, avoiding location–dispersion confounding in Taguchi's nominal-the-best $\mathrm{SN} = 10\log_{10}(\bar{y}^2/s^2)$.

For **deterministic computer experiments** ($\sigma_\varepsilon^2 \equiv 0$), replication yields zero new information and boundary factorials collapse projectively when only a few inputs are active. **Latin Hypercube Sampling** (McKay, Beckman & Conover 1979) guarantees exact 1-D marginal stratification, maximin exchange maximizes $\min_{u \ne v}\lVert\mathbf{x}_u - \mathbf{x}_v\rVert_2$, and **Halton (1960)** and **Sobol' (1967) / Joe–Kuo (2008)** low-discrepancy sequences drive **Warnock's (1972) $L_2^{\ast}$ discrepancy** down at $\mathcal{O}(N^{-1}(\log N)^d)$ compared with $\mathcal{O}(N^{-1/2})$ for independent Monte Carlo sampling.
