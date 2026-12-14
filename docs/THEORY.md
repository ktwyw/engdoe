# Guided Mathematical Theory Companion

This companion walks step by step through the core mathematical derivations implemented across `src/engdoe/` and verified by the 206 automated benchmarks in [`docs/VALIDATION.md`](VALIDATION.md). Rather than stating final identities in isolation, each section explains **what physical problem the mathematics solves**, shows the **key intermediate algebra steps**, and links directly to the chapter where you build and test the algorithm in code.

---

## Part I — Randomization, $2^k$ Factorials, Unreplicated Inference, and Blocking (Chapters 00–03)

### 1.1 Orthogonal $2^k$ Contrasts and Hidden Replication ([Ch 00](../notebooks/00_why_design_randomisation_and_replication.ipynb)–[Ch 01](../notebooks/01_two_level_factorials.ipynb))

*Physical problem:* How do we vary $k$ process knobs simultaneously without allowing one knob's estimate to contaminate another's?

In a complete $2^k$ factorial coded at $x_{uj} \in \{-1, +1\}$ ($N = 2^k$ runs, or $N = r\,2^k$ with $r$ replicates), every main-effect column $\mathbf{m}_j$ and every interaction product column $\mathbf{m}_S = \prod_{j \in S} \mathbf{x}_j$ contains exactly $N/2$ entries equal to $+1$ and $N/2$ entries equal to $-1$. Furthermore, for any two distinct subsets $S_1 \ne S_2$, their row-by-row product is another non-empty interaction column $\mathbf{m}_{S_1 \triangle S_2}$, whose entries sum to zero. Thus the expanded $N \times 2^k$ model matrix $\mathbf{M}$ satisfies **Hadamard orthogonality**:

$$
\mathbf{M}^\top\mathbf{M} = N\mathbf{I}_{2^k} \quad \implies \quad (\mathbf{M}^\top\mathbf{M})^{-1} = \frac{1}{N}\mathbf{I}_{2^k}.
$$

Because $(\mathbf{M}^\top\mathbf{M})^{-1}$ is diagonal, ordinary least squares $\hat{\boldsymbol{\beta}} = \frac{1}{N}\mathbf{M}^\top\mathbf{y}$ estimates every term *as if no other terms were present*. Since the full factorial effect $\hat{\tau}_S = \bar{y}_{S+} - \bar{y}_{S-}$ spans $\Delta x = 2$ coded units ($\hat{\tau}_S = 2\hat{\beta}_S$),

$$
\hat{\tau}_S = \frac{2}{N}\mathbf{m}_S^\top\mathbf{y}, \qquad \operatorname{Var}(\hat{\tau}_S) = \frac{\sigma^2}{N/2} + \frac{\sigma^2}{N/2} = \frac{4\sigma^2}{N}, \qquad \operatorname{Var}(\bar{y}) = \frac{\sigma^2}{N}.
$$

Notice that $\operatorname{Var}(\hat{\tau}_S) = 4\sigma^2/N$ depends **only on total run count $N$**, never on how many factors $k$ share the experiment (**hidden replication**). Yates' (1937) butterfly algorithm computes $\mathbf{M}^\top\mathbf{y}$ in $k$ passes of $N$ pairwise sums and differences instead of $N^2$ multiplications (`factorial.yates`).

### 1.2 Lenth's Trimmed Median PSE and Box–Meyer Posteriors ([Ch 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb))

*Physical problem:* An unreplicated $2^4$ trial ($N = 16$) estimates $1$ mean and $m = 15$ contrasts, leaving $\nu_E = 0$ pure-error degrees of freedom. How can we test significance without replicates?

Under **effect sparsity** (Box & Meyer 1986), most of the $m$ contrasts are inactive Gaussian noise $c_j \sim \mathcal{N}(0, \sigma_{\text{eff}}^2)$. For a half-normal variable $\lvert Z \rvert$ with $Z \sim \mathcal{N}(0, 1)$, the median satisfies $\mathbb{P}(\lvert Z \rvert \le z_{0.5}) = 2\Phi(z_{0.5}) - 1 = 0.5 \implies \Phi(z_{0.5}) = 0.75$, giving $z_{0.5} = \Phi^{-1}(0.75) \approx 0.6745$ and $1/z_{0.5} \approx 1.4826 \approx 1.5$.

1. **Lenth (1989) two-stage trimmed median (`factorial.lenth`):**
   Compute initial scale $s_0 = 1.5\,\operatorname{median}\lvert c_j \rvert$, discard large active candidates exceeding $2.5 s_0$, and re-estimate the **Pseudo Standard Error**:

   $$
   \mathrm{PSE} = 1.5\,\operatorname{median}\bigl\{\lvert c_j \rvert : \lvert c_j \rvert < 2.5 s_0\bigr\}.
   $$

   Using $d = m/3$ effective Student-$t$ degrees of freedom, the individual cutoff is $\mathrm{ME} = t_{1-\alpha/2,\,d}\,\mathrm{PSE}$. To hold the simultaneous false-alarm probability across all $m$ independent null contrasts to $\alpha$, Šidák's rule requires each two-sided test to have coverage $(1 - \alpha)^{1/m}$, whose upper-tail CDF probability is

   $$
   \gamma = 1 - \frac{1 - (1 - \alpha)^{1/m}}{2} = \frac{1 + (1 - \alpha)^{1/m}}{2}, \qquad \mathrm{SME} = t_{\gamma,\,d}\,\mathrm{PSE}.
   $$

2. **Box–Meyer (1986) Bayesian posterior probabilities (`analysis.box_meyer_posteriors`):**
   Model each contrast independently as coming from an inactive noise distribution $\mathcal{N}(0, \tau^2)$ with prior probability $1 - \pi$, or a wide active distribution $\mathcal{N}(0, k^2\tau^2)$ (typically $\pi = 0.2, k = 10$) with prior probability $\pi$. Integrating out the unknown log-noise $\ln\tau$ numerically under Jeffreys' scale-invariant prior $p(\tau) \propto \tau^{-1}$ yields direct posterior probabilities $P(\text{active}_j \mid \mathbf{c}) \in [0, 1]$.

### 1.3 Confounded Factorial Blocks and Intra-Block BIBD Recovery ([Ch 03](../notebooks/03_blocking_and_confounding.ipynb))

*Physical problem:* What if a raw-material batch holds only $k < t$ runs so not every treatment can appear in every block?

In a **Balanced Incomplete Block Design** with $t$ treatments, $b$ blocks of size $k < t$, $r$ replicates per treatment ($tr = bk$), and every treatment pair meeting in $\lambda = r(k - 1)/(t - 1)$ blocks, treatment and block columns are non-orthogonal with $t \times b$ incidence matrix $\mathbf{N}_{\text{inc}}$ satisfying $\mathbf{N}_{\text{inc}}\mathbf{N}_{\text{inc}}^\top = (r - \lambda)\mathbf{I}_t + \lambda\mathbf{1}\mathbf{1}^\top$.

Eliminating the nuisance block parameters $\hat{\beta}_j = \frac{1}{k}(B_{\cdot j} - \sum_i n_{ij}\hat{\tau}_i) - \hat{\mu}$ from the treatment normal equations gives the **reduced intra-block equations**:

$$
\left(r\mathbf{I}_t - \frac{1}{k}\mathbf{N}_{\text{inc}}\mathbf{N}_{\text{inc}}^\top\right)\hat{\boldsymbol{\tau}} = \mathbf{Q}, \qquad Q_i = y_{i\cdot} - \frac{1}{k}\sum_{j=1}^b n_{ij} B_{\cdot j}.
$$

Under the sum-to-zero constraint $\mathbf{1}^\top\hat{\boldsymbol{\tau}} = 0$, the term $\lambda\mathbf{1}\mathbf{1}^\top\hat{\boldsymbol{\tau}}$ vanishes, reducing the left-hand matrix to a scalar multiple $\bigl(r - \frac{r - \lambda}{k}\bigr)\hat{\boldsymbol{\tau}} = \frac{rk - r + \lambda}{k}\hat{\boldsymbol{\tau}} = \frac{\lambda t}{k}\hat{\boldsymbol{\tau}}$ (using $r(k-1) = \lambda(t-1)$). Thus

$$
\hat{\tau}_i = \frac{k}{\lambda t}Q_i, \qquad SS_{\text{trt(adj)}} = \sum_{i=1}^t \hat{\tau}_i Q_i = \frac{k}{\lambda t}\sum_{i=1}^t Q_i^2, \qquad E = \frac{\lambda t}{r k} < 1,
$$

where $E$ is the BIBD efficiency factor relative to a complete block design (`blocking.bibd_anova`).

---

## Part II — Regular Fractions, Non-Regular Screening, and Steepest Ascent (Chapters 04–06)

### 2.1 Regular $2^{k-p}$ Fractions, Resolution, Aberration, and Fold-Over ([Ch 04](../notebooks/04_regular_fractions_and_aliasing.ipynb))

*Physical problem:* Screening $k = 7$ knobs in a full $2^7$ factorial costs $128$ runs, $113$ of which estimate 3-factor and higher-order interactions. How do we test all $7$ knobs orthogonally in $16$ runs while knowing *beforehand* which effects share columns?

Start from a full $2^q$ factorial ($q = k - p$) in base factors $x_1, \dots, x_q$, and assign each of the $p$ added factors to a signed interaction product of base columns, e.g. $x_5 = x_1 x_2 x_3$. Because $x_{uj}^2 = (+1)^2 = (-1)^2 = +1$ at every run, multiplying both sides by $x_5$ gives the **generating word** $I = x_1 x_2 x_3 x_5$. Taking all $2^p$ products of the $p$ generating words (canceling squared letters modulo $2$) forms the **defining contrast subgroup** $\mathcal{G} = \{I, W_1, \dots, W_{2^p-1}\}$:

- **Alias chains:** Multiplying any effect $S$ by every word in $\mathcal{G}$ produces the $2^p$ effects sharing that column: $\mathbb{E}[\hat{\tau}_S] = \tau_S + \sum_{W \in \mathcal{G}\setminus\{I\}} s_W \tau_{S \triangle W}$.
- **Resolution $R$:** Length of the shortest non-identity word in $\mathcal{G}$. Under Resolution $R$, projecting onto *any* $R - 1$ factors yields a replicated full factorial (**Box–Hunter projectivity**).
- **Minimum aberration (Fries & Hunter 1980):** Among fractions of equal Resolution $R$, minimize the word-length count vector $W = (A_3, A_4, \dots, A_k)$ lexicographically (`fractional.search_generators`).
- **Sequential fold-over (`fractional.fold_over`):** Appending $\mathbf{X}_2 = -\mathbf{X}_1$ flips every odd-length word (lifting Resolution $\mathrm{III} \to \mathrm{IV}$); flipping a single column $j^{\ast}$ cancels every defining word containing $j^{\ast}$, clearing main effect $j^{\ast}$ and all $k - 1$ two-factor interactions $j^{\ast}\ell$.

### 2.2 Alias Matrices, Plackett–Burman, Definitive Screening, and Morris OAT ([Ch 05](../notebooks/05_screening_designs.ipynb))

When the true surface obeys $\mathbf{y} = \mathbf{X}_1\boldsymbol{\beta}_1 + \mathbf{X}_2\boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}$ and we fit only $\mathbf{X}_1$ by OLS, taking expectations yields

$$
\mathbb{E}[\hat{\boldsymbol{\beta}}_1] = (\mathbf{X}_1^\top\mathbf{X}_1)^{-1}\mathbf{X}_1^\top(\mathbf{X}_1\boldsymbol{\beta}_1 + \mathbf{X}_2\boldsymbol{\beta}_2) = \boldsymbol{\beta}_1 + \mathbf{A}\boldsymbol{\beta}_2, \qquad \mathbf{A} = (\mathbf{X}_1^\top\mathbf{X}_1)^{-1}\mathbf{X}_1^\top\mathbf{X}_2.
$$

- **Plackett–Burman (1946) Hadamard screens** ($N = 12, 20, 24$) spread omitted 2FIs partially across main effects ($\lvert A_{ij} \rvert = 1/3$ for $N = 12$) rather than complete $\pm 1$ confounding.
- **Definitive Screening Designs (Jones & Nachtsheim 2011; Xiao, Lin & Bai 2012)** stack a $c \times c$ Paley conference matrix $\mathbf{C}$ ($C_{ii} = 0$, $C_{ij} \in \{\pm 1\}$, $\mathbf{C}^\top\mathbf{C} = (c - 1)\mathbf{I}_c$), its fold-over $-\mathbf{C}$, and a center row $\mathbf{0}^\top$. Because main-effect columns are odd under sign reversal ($\mathbf{C} \to -\mathbf{C}$) while quadratic and 2FI columns are even, $\mathbf{D}^\top\mathbf{X}_{\text{2FI}} = \mathbf{0}$ and $\mathbf{D}^\top(\mathbf{D}^{\circ 2}) = \mathbf{0}$ identically: every main effect is **completely orthogonal** to every quadratic and two-factor interaction in $2k + 1$ (even $k$) or $2k + 3$ (odd $k$) runs!

### 2.3 Single-Degree-of-Freedom Center Curvature and Steepest Ascent ([Ch 06](../notebooks/06_centre_points_and_steepest_ascent.ipynb))

Adding $n_C \ge 2$ center runs at $\mathbf{x} = \mathbf{0}$ to an $n_F$-run $2^{k-p}$ factorial supplies $n_C - 1$ pure-error degrees of freedom without altering any $\pm 1$ factorial contrast. Under a second-order surface, $\mathbb{E}[\bar{y}_F] = \beta_0 + \sum_{j=1}^k \beta_{jj}$ whereas $\mathbb{E}[\bar{y}_C] = \beta_0$, so $\bar{y}_F - \bar{y}_C$ estimates total pure-quadratic curvature $\sum_{j=1}^k \beta_{jj}$ with variance $\sigma^2(1/n_F + 1/n_C) = \sigma^2(n_F + n_C)/(n_F n_C)$. Squaring the standardized difference gives the exact $1$-df curvature sum of squares:

$$
t_{\text{curv}}^2 = \frac{(\bar{y}_F - \bar{y}_C)^2}{s_{\text{PE}}^2\left(\frac{1}{n_F} + \frac{1}{n_C}\right)} = \frac{SS_{\text{curv}}}{s_{\text{PE}}^2} = F_{\text{curv}}, \qquad SS_{\text{curv}} = \frac{n_F n_C (\bar{y}_F - \bar{y}_C)^2}{n_F + n_C}.
$$

When linear slope $\lVert\hat{\mathbf{b}}\rVert_2$ dominates curvature, **Box–Wilson steepest ascent** steps along $\Delta\mathbf{x} \propto \hat{\mathbf{b}}$ in coded units (which corresponds in physical units to $\Delta u_j \propto (\Delta u_j)^2 \partial\hat{y}/\partial u_j$, illustrating why physical half-ranges $\Delta u_j$ must reflect engineering judgement).

---

## Part III — Response Surfaces, Ridge Analysis, Optimal Exchange, and Augmentation (Chapters 07–11)

### 3.1 Central Composite Designs, Rotatability, and Allen's PRESS ([Ch 07](../notebooks/07_central_composite_designs_and_the_second_order_model.ipynb)–[Ch 08](../notebooks/08_box_behnken_and_design_comparison.ipynb))

Near an operating optimum, we fit the $p = (k+1)(k+2)/2$-parameter second-order surface $\hat{y}(\mathbf{x}) = \hat{\beta}_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x}$ on a **Central Composite Design** ($n_F$ cube corners at $\pm 1$, $2k$ axial stars at $\pm\alpha\mathbf{e}_j$, and $n_C$ center points) or a 3-level **Box–Behnken (1960)** edge-midpoint design.

*Why does $\alpha = n_F^{1/4}$ make a CCD rotatable?* Rotating 2-D coordinates by angle $\theta$ ($x_1' = x_1\cos\theta + x_2\sin\theta$) transforms the fourth design moment into

$$
\sum_{u=1}^N (x_{u1}')^4 = (\cos^4\theta + \sin^4\theta)\sum_{u=1}^N x_{u1}^4 + 6\cos^2\theta\sin^2\theta\sum_{u=1}^N x_{u1}^2 x_{u2}^2
$$

(odd powers vanish by symmetry). This equals $(\cos^2\theta + \sin^2\theta)^2\sum x_{u1}^4 = \sum x_{u1}^4$ independently of $\theta$ **if and only if** $6\sum x_{u1}^2 x_{u2}^2 = 2\sum x_{u1}^4$, i.e. $\sum x_{ui}^4 = 3\sum x_{ui}^2 x_{uj}^2$. For a CCD, $\sum x_{ui}^4 = n_F + 2\alpha^4$ and $\sum x_{ui}^2 x_{uj}^2 = n_F$, giving $n_F + 2\alpha^4 = 3 n_F \implies \alpha = n_F^{1/4}$!

Applying the Sherman–Morrison rank-1 downdate $(\mathbf{M}^\top\mathbf{M} - \mathbf{m}_u\mathbf{m}_u^\top)^{-1}$ proves **Allen's (1974) leave-one-out shortcut**: deleting run $u$ inflates its ordinary residual $e_u = y_u - \hat{y}_u$ by $1/(1 - h_{uu})$, so $\mathrm{PRESS} = \sum_{u=1}^N [e_u / (1 - h_{uu})]^2$ evaluates $N$ separate cross-validation refits from a single SVD fit (`linmod.fit`).

### 3.2 Canonical Eigen-Analysis and Spectral Hoerl–Draper Ridge Analysis ([Ch 09](../notebooks/09_canonical_and_ridge_analysis.ipynb))

Setting $\nabla\hat{y}(\mathbf{x}_s) = \mathbf{b} + 2\mathbf{B}\mathbf{x}_s = \mathbf{0}$ locates the stationary point $\mathbf{x}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$. Orthogonal diagonalization $\mathbf{B} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ rotates shifted coordinates $\mathbf{w} = \mathbf{V}^\top(\mathbf{x} - \mathbf{x}_s)$ into pure principal curvatures:

$$
\hat{y}(\mathbf{x}) = \hat{y}_s + \sum_{j=1}^k \lambda_j w_j^2, \qquad \hat{y}_s = \hat{\beta}_0 + \tfrac{1}{2}\mathbf{b}^\top\mathbf{x}_s.
$$

When $\mathbf{x}_s$ is a saddle (mixed $\lambda_j$ signs) or lies outside safe process bounds, **ridge analysis** maximizes $\hat{y}(\mathbf{x})$ on each sphere $\lVert\mathbf{x}\rVert_2 = R$. Introducing Lagrange multiplier $-\mu$ yields $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ with $\mu > \lambda_{\max}(\mathbf{B})$ guaranteeing a global maximum on the sphere. Transforming into the eigenbasis ($\tilde{\mathbf{b}} = \mathbf{V}^\top\mathbf{b}$) reduces the sphere constraint to a 1-D monotone **secular equation**:

$$
g(\mu) = \lVert\mathbf{x}(\mu)\rVert_2^2 = \frac{1}{4}\sum_{j=1}^k \frac{\tilde{b}_j^2}{(\lambda_j - \mu)^2} = R^2, \qquad \mu \in (\lambda_{\max}, \infty),
$$

solved to machine precision via shifted coordinate $\delta = \mu - \lambda_{\max} > 0$ (`rsm.ridge_analysis`).

### 3.3 $D/A/I/G$-Optimal Coordinate Exchange and Kiefer–Wolfowitz Duality ([Ch 10](../notebooks/10_optimal_designs_by_exchange.ipynb)–[Ch 11](../notebooks/11_augmenting_designs_and_sequential_assembly.ipynb))

On irregular, constrained, or non-standard run budgets, **Meyer & Nachtsheim (1995) coordinate exchange** optimizes criteria of $\mathbf{M}^\top\mathbf{M}$ directly:

- **$D$-optimality** maximizes $\log\det(\mathbf{M}^\top\mathbf{M})$ (shrinking joint parameter confidence ellipsoid volume).
- **$I$-optimality** minimizes average Scaled Prediction Variance across $\mathcal{X}$. Applying the cyclic trace identity $\mathbf{f}^\top\mathbf{A}\mathbf{f} = \operatorname{tr}(\mathbf{A}\mathbf{f}\mathbf{f}^\top)$ moves the spatial integral inside a precomputed **moment matrix** $\mathbf{W}$:

  $$
  \frac{1}{\lvert\mathcal{X}\rvert}\int_{\mathcal{X}} N\,\mathbf{f}(\mathbf{x})^\top(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{f}(\mathbf{x})\,d\mathbf{x} = N\,\operatorname{tr}\!\left[(\mathbf{M}^\top\mathbf{M})^{-1}\mathbf{W}\right], \qquad \mathbf{W} = \frac{1}{\lvert\mathcal{X}\rvert}\int_{\mathcal{X}} \mathbf{f}(\mathbf{x})\mathbf{f}(\mathbf{x})^\top d\mathbf{x}.
  $$

- **Kiefer–Wolfowitz (1960) General Equivalence Theorem:** For any $N$-run design with $p$ full-rank parameters, the average of $\operatorname{SPV}(\mathbf{x}_u)$ across the $N$ design runs is $\frac{1}{N}\sum_{u=1}^N N h_{uu} = \operatorname{tr}(\mathbf{H}) = p$, so $\max_{\mathbf{x}\in\mathcal{X}}\operatorname{SPV}(\mathbf{x}) \ge p$ always, reaching equality $p$ ($G\text{-efficiency} = 1$) at the continuous $D$-/$G$-optimum.

---

## Part IV — Random Effects, Multiple Comparisons, and Split-Plot Designs (Chapters 12–14)

### 4.1 Expected Mean Squares, REML, and Satterthwaite Synthesis ([Ch 12](../notebooks/12_random_and_mixed_effects_anova.ipynb))

When factor $B$ represents randomly sampled resin lots ($b$ lots, $n$ replicates/cell) crossed with $a$ fixed temperatures $A$, two measurements sharing lot $j$ share its random offset $\beta_j \sim \mathcal{N}(0, \sigma_\beta^2)$ and interaction $(\tau\beta)_{ij}$. Under the **Cornfield–Tukey (1956)** restricted mixed model,

$$
\mathbb{E}[MS_A] = \sigma^2 + n\sigma_{\tau\beta}^2 + \frac{bn\sum_{i=1}^a \tau_i^2}{a - 1}, \qquad \mathbb{E}[MS_{AB}] = \sigma^2 + n\sigma_{\tau\beta}^2, \qquad \mathbb{E}[MS_E] = \sigma^2.
$$

Notice that even under $H_0: \tau_i \equiv 0$, $\mathbb{E}[MS_A] = \sigma^2 + n\sigma_{\tau\beta}^2 > \sigma^2$: testing fixed temperature $A$ against $MS_E$ fails to cancel lot-by-temperature variability $n\sigma_{\tau\beta}^2$; the exact denominator is **$MS_{AB}$**! When no single row matches the required null expectation (such as 3-factor mixed designs or cross-stratum contrasts), matching the mean and variance of a linear combination $M_{\text{syn}} = \sum_r c_r MS_r$ to a scaled $\chi_{\hat{\nu}}^2 / \hat{\nu}$ variable ($\operatorname{Var}(MS_r) = 2(\mathbb{E}[MS_r])^2/\nu_r$) gives **Satterthwaite's (1946)** degrees of freedom (`anova.satterthwaite`):

$$
\hat{\nu} = \frac{\left(\sum_r c_r MS_r\right)^2}{\sum_r \frac{(c_r MS_r)^2}{\nu_r}}.
$$

### 4.2 Family-Wise Error Control and Planned Orthogonal Contrasts ([Ch 13](../notebooks/13_multiple_comparisons_and_contrasts.ipynb))

Testing all $\binom{k}{2}$ pairs among $k$ groups at unadjusted $\alpha = 0.05$ inflates family-wise false alarms rapidly. **Tukey's (1949) HSD** bases simultaneous intervals on the exact distribution of the max-minus-min **Studentized range** $Q = (\bar{y}_{\max} - \bar{y}_{\min})/\sqrt{MS_E/n}$: conditioning on $S = \sqrt{\chi_\nu^2/\nu}$ and choosing which of the $k$ normal means is largest ($z$) requires all remaining $k - 1$ means to lie inside $[z - qS, z]$, giving the 2-D Gauss–Legendre integral

$$
\mathbb{P}(Q \le q) = \int_0^\infty f_S(s)\left[k\int_{-\infty}^\infty \phi(z)\bigl[\Phi(z) - \Phi(z - qs)\bigr]^{k-1}\,dz\right]ds
$$

(`special.studentized_range_cdf`). **Dunnett (1955)** sharpens intervals when comparing $k - 1$ treatments solely against one baseline control; **Holm (1979)** uniformly dominates Bonferroni via step-down multipliers $m, m-1, \dots, 1$; and **Scheffé (1953)** protects *all* linear contrasts $\mathbf{c}^\top\bar{\mathbf{y}}$ ($\mathbf{1}^\top\mathbf{c} = 0$) simultaneously via $\sqrt{(k - 1)F_{1-\alpha,\,k-1,\,\nu}}$.

### 4.3 Two-Stratum Split-Plot ANOVA ([Ch 14](../notebooks/14_split_plot_designs.ipynb))

When $b$ subplot recipes are co-baked simultaneously inside each reset of a hard-to-change oven temperature ($a$ temperatures across $r$ replicate blocks/days), each oven heat carries a shared whole-plot shock $\eta_{ij} \sim \mathcal{N}(0, \sigma_{\text{WP}}^2)$ atop tray noise $\varepsilon_{ijk} \sim \mathcal{N}(0, \sigma_{\text{SP}}^2)$:

- **Whole-plot stratum:** $\mathbb{E}[MS_{\text{WP}}] = \sigma_{\text{SP}}^2 + b\sigma_{\text{WP}}^2 + \frac{rb}{a-1}\sum \alpha_j^2$, tested against $MS_{\text{Rep}\times\text{WP}}$ on $(r-1)(a-1)$ df.
- **Subplot stratum:**Subplot recipe $B$ and $A \times B$ interaction cancel $\eta_{ij}$ *within* each heat and are tested against $MS_{\text{SP}}$ on $a(r-1)(b-1)$ df (`blocking.split_plot_anova`). Analyzing a split-plot as a completely randomized design pools small $MS_{\text{SP}}$ with large $MS_{\text{WP}}$, producing severe false-positive **whole-plot pseudoreplication**.

---

## Part V — Mixtures, Robust Design, Power, and Computer Experiments (Chapters 15–19)

### 5.1 Scheffé Mixture Polynomials and Piepel Constrained Polytopes ([Ch 15](../notebooks/15_mixture_experiments.ipynb))

On the $q$-component simplex $\sum_{i=1}^q x_i = 1$ ($x_i \ge 0$), an ordinary quadratic polynomial is rank-deficient because $1 \equiv \sum_{i=1}^q x_i$ and $x_i^2 \equiv x_i(1 - \sum_{j \ne i} x_j) = x_i - \sum_{j \ne i} x_i x_j$. Substituting both identities eliminates the redundant intercept and pure squares, yielding **Scheffé's (1958)** canonical quadratic mixture model:

$$
\mathbb{E}[y(\mathbf{x})] = \sum_{i=1}^q \beta_i x_i + \sum_{1 \le i < j \le q} \beta_{ij} x_i x_j
$$

($\beta_i$ is the expected pure-component response at $x_i = 1$, and $\beta_{ij}$ measures binary blending synergy/antagonism). Notice that summing the linear columns recovers $\sum_{i=1}^q \mathbf{X}_{:,i} = \mathbf{1} \in \operatorname{col}(\mathbf{M})$, so centered $TSS = \sum (y_u - \bar{y})^2$ remains exact whenever blend proportions sum to $1$. Under component bounds $L_i \le x_i \le U_i$, **McLean & Anderson (1966)** enumerate extreme vertices and **Piepel (1988)** identifies boundary $d$-face centroids via active bound intersections (`mixture.extreme_vertices`, `mixture.face_centroids`).

### 5.2 Combined Control $\times$ Noise Arrays vs. Taguchi SN Ratios ([Ch 16](../notebooks/16_robust_parameter_design.ipynb))

In **Welch–Shoemaker–Tsui–Wu combined-array robust design**, control factors $\mathbf{x}$ and noise factors $\mathbf{z}$ (which vary randomly in field service with $\mathbb{E}[\mathbf{z}] = \mathbf{0}$, $\operatorname{Cov}(\mathbf{z}) = \operatorname{diag}(\sigma_{z_1}^2, \dots, \sigma_{z_{k_z}}^2)$) are modeled jointly:

$$
y(\mathbf{x}, \mathbf{z}) = \beta_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x} + \boldsymbol{\gamma}^\top\mathbf{z} + \mathbf{x}^\top\boldsymbol{\Delta}\mathbf{z} + \varepsilon.
$$

Taking expectation and variance over field noise $\mathbf{z}$ at fixed control setting $\mathbf{x}$ yields explicit **dual response surfaces** (`robustdesign.transmitted_variance`):

$$
\mathbb{E}_{\mathbf{z}}[y \mid \mathbf{x}] = \beta_0 + \mathbf{b}^\top\mathbf{x} + \mathbf{x}^\top\mathbf{B}\mathbf{x}, \qquad \operatorname{Var}_{\mathbf{z}}(y \mid \mathbf{x}) = \sigma_\varepsilon^2 + \sum_{j=1}^{k_z}\left(\gamma_j + \sum_{i=1}^{k_x}\Delta_{ij}x_i\right)^2\sigma_{z_j}^2.
$$

Control-by-noise interactions $\Delta_{ij}$ allow the engineer to choose $\mathbf{x}$ so $\gamma_j + \sum_i \Delta_{ij}x_i \approx 0$ (nullifying environmental sensitivity), while adjustment factors with $\Delta_{ij} \approx 0$ move the mean onto target $T$ without inflating variance — avoiding location–dispersion confounding in Taguchi's $\mathrm{SN}_{\text{nom}} = 10\log_{10}(\bar{y}^2/s^2)$.

### 5.3 Noncentral-$t$ / Noncentral-$F$ Power and Space-Filling Computer Experiments ([Ch 17](../notebooks/17_power_and_sample_size.ipynb)–[Ch 19](../notebooks/19_project_optimising_a_process_on_a_budget.ipynb))

- **Statistical power (`power.py`):** A true two-level factorial effect $\Delta$ shifts the Student-$t$ numerator by $\delta_{\text{ncp}} = \frac{\sqrt{N}}{2}\frac{\Delta}{\sigma}$, following the noncentral $t_\nu(\delta_{\text{ncp}})$ distribution (`special.nct_cdf`). In one-way ANOVA ($a$ groups of size $n$), group offsets $\tau_i$ induce noncentrality $\lambda = n\sum_{i=1}^a \tau_i^2/\sigma^2 = a\Phi^2$; the noncentral $F_{\nu_1,\nu_2}(\lambda)$ CDF expands exactly as a Poisson-weighted mixture of central incomplete beta functions summed outward from mode $j_0 = \lfloor\lambda/2\rfloor$ (`special.ncf_cdf`).
- **Deterministic computer experiments (`spacefilling.py`):** When $\sigma_\varepsilon^2 \equiv 0$, repeating a point yields zero information and $2^k$ corner grids collapse onto duplicate sites if several inputs are inert. **Maximin Latin Hypercubes** enforce exact 1-D marginal stratification while maximizing $\min_{u \ne v}\lVert\mathbf{x}_u - \mathbf{x}_v\rVert_2$; **Joe–Kuo Sobol' $(t, d)$-nets** achieve $\mathcal{O}(N^{-1}(\log N)^d)$ **Warnock (1972) $L_2^{\ast}$ star discrepancy**:

  $$
  \bigl[D_N^{\ast}(\mathbf{X})\bigr]^2 = \frac{1}{3^d} - \frac{2}{N}\sum_{u=1}^N \prod_{j=1}^d \frac{1 - x_{uj}^2}{2} + \frac{1}{N^2}\sum_{u=1}^N\sum_{v=1}^N \prod_{j=1}^d \bigl(1 - \max(x_{uj}, x_{vj})\bigr).
  $$
