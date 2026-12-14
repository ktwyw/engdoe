# %% [markdown]
# # 12 · Random and Mixed Effects ANOVA
#
# Classical fixed-effects analysis of variance compares specific, repeatable factor levels chosen deliberately by the experimenter—such as four radio-frequency power setpoints ( $160, 180, 200, 220\text{ W}$ ) or three cure temperatures ( $150, 165, 180\text{ }^\circ\text{C}$ ). In industrial manufacturing and metrology, many factors instead represent a random sample drawn from a broad population of nuisance units: raw-material resin lots, shift operators, analytical instruments, or powder batches nested inside suppliers. For a random factor, comparing the particular sampled units is beside the point; the engineering objective is to partition the total process variance into actionable variance components and to select the statistically valid Expected Mean Square (EMS) denominator when testing fixed process setpoints across random lots.
#
# **Prerequisites:** Chapter 03 ([03_blocking_and_confounding.ipynb](./03_blocking_and_confounding.ipynb)).
# **Estimated time:** 75 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Formulate** structural linear models and covariance structures for one-way random, two-way crossed (fixed, random, and Cornfield-Tukey restricted mixed), and two-stage nested layouts (`anova.one_way`, `anova.two_way`, `anova.nested`).
# 2. **Derive** Expected Mean Squares (EMS) to identify the exact $F$ test denominator for each effect and explain why testing a fixed factor against $MS_E$ in the presence of random-lot interactions inflates Type I error.
# 3. **Estimate** variance components and the intraclass correlation coefficient ( $\mathrm{ICC}$ ) by the method of moments while accounting for negative-estimate truncation and sampling-allocation trade-offs.
# 4. **Synthesize** approximate error denominators and fractional degrees of freedom via Satterthwaite's (1946) approximation (`anova.satterthwaite`) when multi-factor random models lack a single exact EMS denominator.
#
# ### Engineering Context
#
# Three plant quality and process-development problems motivate random and mixed-effects modeling:
#
# - **Lot-to-lot polymer resin consistency (one-way random model):** An extrusion line experiences die-pressure swings traced to incoming polypropylene pellets. Quality engineers sample $a = 8$ incoming railcar lots at random and measure melt-flow index ( $\text{MFI}$, $\text{g / 10 min}$ ) on $n = 5$ grabs per lot. The intraclass correlation $\mathrm{ICC} = \sigma_\tau^2 / (\sigma_\tau^2 + \sigma^2)$ determines whether capital should go toward supplier lot homogenization ( $\sigma_\tau^2$ dominant) or analytical viscometer repeatability ( $\sigma^2$ dominant).
# - **Cure optimization across random catalyst lots (two-way mixed model):** Process engineers evaluate $a = 3$ fixed oven cure temperatures ( $150, 165, 180\text{ }^\circ\text{C}$ ) across $b = 4$ randomly sampled catalyst production lots ( $n = 3$ coated panels per cell, dry-film thickness in $\mu\text{m}$ ). Because the selected temperature must perform reliably across *future* catalyst lots rather than just these four jars, lot-by-temperature interaction variance $\sigma_{\tau\beta}^2$ enters the uncertainty of the temperature main effect.
# - **Hierarchical supplier qualification (two-stage nested design):** A structural ceramics plant qualifies $a = 4$ powder suppliers by sampling $b = 2$ production batches per supplier and sintering $n = 3$ flexure bars per batch (flexural strength in $\text{MPa}$ ). Batch 1 of Supplier 1 has no physical connection to Batch 1 of Supplier 2: batches are *nested* within suppliers, denoted $B(A)$, making batches—not individual test bars—the true experimental replicates for comparing suppliers.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Deciding Between Fixed and Random Factors: A Three-Question Checklist
#
# Before writing down an ANOVA denominator, classify every experimental factor using three practical engineering questions:
#
# 1. **If you repeated the study next month, would you use the exact same levels?** Setting an oven controller back to $150, 165, 180\text{ }^\circ\text{C}$ reproduces the exact same levels (*fixed*), whereas sampling four incoming railcars of polypropylene pellets draws four *new* railcars from the vendor's stream (*random*).
# 2. **Do you care about differences between specific tested units, or the variance across the population they came from?** Ranking Supplier A against Supplier B targets specific level shifts $\tau_i - \tau_{i'}$ (*fixed*), whereas auditing shift operators or raw-material lots targets the variance component $\sigma_\tau^2$ across all operators or lots (*random*).
# 3. **Must your engineering decision generalize to unseen units outside the experiment?** Selecting a cure temperature that works across *all future catalyst lots* requires treating the tested catalyst lots as *random* so lot-by-temperature variability enters the standard error of the temperature comparison.
#
# ### One-Way Random Effects and Intraclass Correlation
#
# Let $a$ levels be drawn at random from an infinite population of lots, with $n_i$ observations in lot $i$ ( $N = \sum_{i=1}^a n_i$ ). The one-way random-effects (variance-components) model is
#
# $$
# y_{ij} = \mu + \tau_i + \varepsilon_{ij}, \qquad \tau_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\tau^2), \qquad \varepsilon_{ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2), \tag{12.1}
# $$
#
# with $\tau_i$ and $\varepsilon_{ij}$ mutually independent. Why are two measurements $y_{ij}$ and $y_{ij'}$ ( $j \neq j'$ ) taken from the *same* random lot $i$ positively correlated even though their analytical measurement errors $\varepsilon_{ij}$ and $\varepsilon_{ij'}$ are independent? Expanding their covariance via bilinearity shows that both observations share the exact same random lot realization $\tau_i$:
#
# $$
# \begin{aligned}
# \operatorname{Cov}(y_{ij}, y_{ij'}) &= \operatorname{Cov}\left(\mu + \tau_i + \varepsilon_{ij},  \mu + \tau_i + \varepsilon_{ij'}\right) \\
# &= \operatorname{Var}(\tau_i) + \operatorname{Cov}(\tau_i, \varepsilon_{ij'}) + \operatorname{Cov}(\varepsilon_{ij}, \tau_i) + \operatorname{Cov}(\varepsilon_{ij}, \varepsilon_{ij'}) = \sigma_\tau^2 + 0 + 0 + 0 = \sigma_\tau^2.
# \end{aligned}
# $$
#
# Dividing this shared between-lot covariance $\sigma_\tau^2$ by the total marginal variance $\operatorname{Var}(y_{ij}) = \sigma_\tau^2 + \sigma^2$ defines the **intraclass correlation coefficient** ( $\mathrm{ICC}$ ):
#
# $$
# \mathrm{ICC} = \operatorname{Corr}(y_{ij}, y_{ij'}) = \frac{\sigma_\tau^2}{\sigma_\tau^2 + \sigma^2}, \qquad \mathbb{E}[MS_A] = \sigma^2 + n_0 \sigma_\tau^2, \qquad n_0 = \frac{N - \frac{1}{N}\sum_{i=1}^a n_i^2}{a - 1}. \tag{12.2}
# $$
#
# Because $\mathbb{E}[MS_E] = \sigma^2$, testing $H_0 : \sigma_\tau^2 = 0$ uses the exact statistic $F = MS_A / MS_E \sim F_{a-1, N-a}$ under $H_0$. Equating observed and expected mean squares yields the method-of-moments estimators $\hat{\sigma}^2 = MS_E$ and $\hat{\sigma} _\tau^2 = \max\left(0, (MS_A - MS_E) / n_0\right)$, where $n_0 = n$ for balanced sampling ( $n_i \equiv n$ ).
#
# ### Two-Way Crossed Layouts and Cornfield-Tukey Expected Mean Squares
#
# For a balanced $a \times b$ crossed factorial with $n \ge 2$ replicates per cell ( $N = abn$ ), all three models share the same algebraic sums of squares ( $SS_A, SS_B, SS_{AB}, SS_E$ ) on $(a-1)$, $(b-1)$, $(a-1)(b-1)$, and $ab(n-1)$ degrees of freedom from the structural equation
#
# $$
# y_{ijk} = \mu + \tau_i + \beta_j + (\tau\beta)_{ij} + \varepsilon_{ijk}, \qquad \varepsilon_{ijk} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2). \tag{12.3}
# $$
#
# However, how $\tau_i$, $\beta_j$, and $(\tau\beta)_{ij}$ are sampled changes the Expected Mean Squares completely:
#
# - **All fixed:** $\sum_{i=1}^a \tau_i = 0$, $\sum_{j=1}^b \beta_j = 0$, and $\sum_i (\tau\beta) _{ij} = \sum_j (\tau\beta) _{ij} = 0$.
# - **All random:** $\tau_i \sim \mathcal{N}(0, \sigma_\tau^2)$, $\beta_j \sim \mathcal{N}(0, \sigma_\beta^2)$, and $(\tau\beta) _{ij} \sim \mathcal{N}(0, \sigma_{\tau\beta}^2)$ independently.
# - **Restricted mixed (A fixed, B random; Cornfield & Tukey 1956):** Fixed effects satisfy $\sum_{i=1}^a \tau_i = 0$, random lot main effects satisfy $\beta_j \sim \mathcal{N}(0, \sigma_\beta^2)$, and interaction profiles sum to zero across the exhaustive fixed set for every sampled lot $j$: $\sum_{i=1}^a (\tau\beta) _{ij} = 0$, with $\operatorname{Var}((\tau\beta) _{ij}) = \frac{a-1}{a}\sigma_{\tau\beta}^2$ and $\operatorname{Cov}((\tau\beta) _{ij}, (\tau\beta) _{i'j}) = -\frac{1}{a}\sigma_{\tau\beta}^2$ ( $i \neq i'$ ).
#
# **Why restricted mixed-model interactions have negative covariance within a lot:** Imagine drawing $a$ independent Gaussian shocks $z_{1j}, \dots, z_{aj} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\tau\beta}^2)$ for lot $j$ and absorbing their within-lot average $\bar{z} _{\cdot j} = \frac{1}{a}\sum_{i=1}^a z_{ij}$ into the lot main effect $\beta_j$, leaving centered interaction deviations $(\tau\beta) _{ij} = z_{ij} - \bar{z} _{\cdot j}$ that sum to zero across all $a$ fixed temperatures. Because $(\tau\beta) _{1j} + \dots + (\tau\beta) _{aj} = 0$, if Lot $j$ happens to react unusually high at $150\text{ }^\circ\text{C}$, its remaining deviations at $165$ and $180\text{ }^\circ\text{C}$ must average out negative to balance the sum to zero. Algebraically, $\operatorname{Var}(z_{ij} - \bar{z} _{\cdot j}) = \left(1 - \frac{1}{a}\right)\sigma_{\tau\beta}^2 = \frac{a-1}{a}\sigma_{\tau\beta}^2$ and $\operatorname{Cov}(z_{ij} - \bar{z} _{\cdot j}, z_{i'j} - \bar{z} _{\cdot j}) = -\frac{1}{a}\sigma_{\tau\beta}^2$. (In Monte Carlo code such as Cell 9, if we start from raw draws of marginal standard deviation `sig_ab` and wish to preserve per-cell marginal variance $\sigma_{\text{cell}}^2$ after centering, we rescale the centered array by $\sqrt{a / (a - 1)}$; under the Cornfield-Tukey notation $\sigma_{\tau\beta}^2 \equiv \frac{a}{a-1}\operatorname{Var}((\tau\beta) _{ij})$, that rescaling simply sets $\sigma_{\tau\beta}^2 = \frac{a}{a-1}\sigma_{\text{cell}}^2$.)
#
# **A Three-Step Recipe for Deriving Expected Mean Squares:**
# You do not need to expand tedious quadratic expectations by hand to obtain Equation (12.4) for a balanced $a \times b$ factorial with $n$ replicates; follow three mechanical steps for any effect row:
# 1. **Collect candidate terms:** Write $\sigma^2$ plus every model term whose subscripts *contain* all subscripts of the row being evaluated (for row $A$ with subscript $i$, include $(\tau\beta) _{ij}$ and $\tau_i$; for row $AB$ with $ij$, include only $(\tau\beta) _{ij}$ ).
# 2. **Attach sample-size multipliers:** Multiply each term by the level counts of all indices *absent* from its subscripts (e.g., $\tau_i$ lacks $j, k \to bn$; $(\tau\beta) _{ij}$ lacks $k \to n$ ), writing $\sum \tau_i^2 / (a - 1)$ for pure fixed terms and $\sigma_{(\cdot)}^2$ for terms containing any random index.
# 3. **Apply fixed-summation cancellation:** Delete any interaction term whose *extra* subscripts (beyond the row's own subscripts) belong to *fixed* factors. For row $A$ ( $i$ ), $(\tau\beta) _{ij}$ has extra subscript $j$ (random $B$ ) $\to$ *kept*. For row $B$ ( $j$ ), $(\tau\beta) _{ij}$ has extra subscript $i$ (fixed $A$ ) $\to$ *deleted* because averaging over all $a$ fixed levels cancels $\sum_{i=1}^a (\tau\beta) _{ij} = 0$.
#
# Applying this three-step recipe produces the three EMS regimes implemented in `anova.two_way`:
#
# $$
# \begin{aligned}
# \text{Fixed:} &\quad \mathbb{E}[MS_A] = \sigma^2 + \frac{bn\sum \tau_i^2}{a-1}, &&\mathbb{E}[MS_B] = \sigma^2 + \frac{an\sum \beta_j^2}{b-1}, &&\mathbb{E}[MS_{AB}] = \sigma^2 + \frac{n\sum (\tau\beta)_{ij}^2}{(a-1)(b-1)}, \\
# \text{Random:} &\quad \mathbb{E}[MS_A] = \sigma^2 + n\sigma_{\tau\beta}^2 + bn\sigma_\tau^2, &&\mathbb{E}[MS_B] = \sigma^2 + n\sigma_{\tau\beta}^2 + an\sigma_\beta^2, &&\mathbb{E}[MS_{AB}] = \sigma^2 + n\sigma_{\tau\beta}^2, \\
# \text{Mixed:} &\quad \mathbb{E}[MS_A] = \sigma^2 + n\sigma_{\tau\beta}^2 + \frac{bn\sum \tau_i^2}{a-1}, &&\mathbb{E}[MS_B] = \sigma^2 + an\sigma_\beta^2, &&\mathbb{E}[MS_{AB}] = \sigma^2 + n\sigma_{\tau\beta}^2.
# \end{aligned} \tag{12.4}
# $$
#
# Look closely at the **Mixed** row of Equation (12.4):
# 1. When computing $\bar{y}_{\cdot j \cdot}$ to form $MS_B$, we average over *all* $a$ levels of fixed factor $A$, so $\frac{1}{a}\sum_{i=1}^a (\tau\beta) _{ij} = 0$ cancels identically. Thus $\mathbb{E}[MS_B] = \sigma^2 + an\sigma_\beta^2$ contains no interaction variance, and random factor $B$ is tested against $MS_E$.
# 2. When computing $\bar{y}_{i \cdot \cdot}$ to form $MS_A$, we average over only a *random sample* of $b$ lots from an infinite population, so $\frac{1}{b}\sum_{j=1}^b (\tau\beta) _{ij}$ does *not* vanish — it has variance $\frac{a-1}{ab}\sigma_{\tau\beta}^2$. Under $H_0 : \tau_1 = \dots = \tau_a = 0$, $\mathbb{E}[MS_A] = \sigma^2 + n\sigma_{\tau\beta}^2 = \mathbb{E}[MS_{AB}]$. Therefore, fixed factor $A$ must always be tested against $MS_{AB}$ on $(a-1, (a-1)(b-1))$ degrees of freedom, not against $MS_E$.
#
# ### Two-Stage Nested Hierarchies
#
# When $b$ random batches are nested uniquely inside each of $a$ suppliers ( $n$ measurements per batch), there is no crossed $A \times B$ interaction because batch $j$ exists only inside supplier $i$:
#
# $$
# y_{ijk} = \mu + \tau_i + \beta_{j(i)} + \varepsilon_{(ij)k}, \qquad \beta_{j(i)} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{B(A)}^2), \qquad \varepsilon_{(ij)k} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2). \tag{12.5}
# $$
#
# Partitioning $y_{ijk} - \bar{y} _{\cdot\cdot\cdot} = (\bar{y} _{i\cdot\cdot} - \bar{y} _{\cdot\cdot\cdot}) + (\bar{y} _{ij\cdot} - \bar{y} _{i\cdot\cdot}) + (y_{ijk} - \bar{y} _{ij\cdot})$ decomposes total variation into $SS_T = SS_A + SS_{B(A)} + SS_E$ with degrees of freedom $(a-1)$, $a(b-1)$, and $ab(n-1)$, and Expected Mean Squares
#
# $$
# \mathbb{E}[MS_A] = \sigma^2 + n\sigma_{B(A)}^2 + Q_A, \qquad \mathbb{E}[MS_{B(A)}] = \sigma^2 + n\sigma_{B(A)}^2, \qquad \mathbb{E}[MS_E] = \sigma^2, \tag{12.6}
# $$
#
# where $Q_A = bn\sum_{i=1}^a \tau_i^2 / (a-1)$ for fixed suppliers or $Q_A = bn\sigma_A^2$ for randomly sampled suppliers. In *both* cases, $A$ is tested against $MS_{B(A)}$ ( $F_A = MS_A / MS_{B(A)}$ ), and the variance of a supplier sample mean $\bar{y}_{i\cdot\cdot}$ is $\operatorname{Var}(\bar{y} _{i\cdot\cdot}) = \frac{\sigma_{B(A)}^2}{b} + \frac{\sigma^2}{bn}$.
#
# ### Satterthwaite's Synthesized Denominator
#
# In three-factor random or mixed Gauge R&R studies ( $A \times B \times C$, all random), $\mathbb{E}[MS_A] = \sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2 + bcn\sigma_A^2$. No single mean square isolates $\sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2$, so one forms a linear combination $M_{\text{syn}} = \sum_{r=1}^m c_r MS_r$ (such as $MS_{AB} + MS_{AC} - MS_{ABC}$ ). How many effective degrees of freedom $\hat{\nu}_{\text{syn}}$ does $M_{\text{syn}}$ carry? Satterthwaite (1946) matched the first two moments of $M_{\text{syn}}$ to a single scaled chi-square random variable $Y \sim (\mu_{\text{syn}} / \hat{\nu} _{\text{syn}})\chi_{\hat{\nu} _{\text{syn}}}^2$ in three lines:
#
# 1. Because $\mathbb{E}[\chi_\nu^2] = \nu$ and $\operatorname{Var}(\chi_\nu^2) = 2\nu$, a single scaled chi-square variable satisfies $\operatorname{Var}(Y) = 2\mu_{\text{syn}}^2 / \hat{\nu} _{\text{syn}}$, or $\hat{\nu} _{\text{syn}} = 2\mu_{\text{syn}}^2 / \operatorname{Var}(M_{\text{syn}})$.
# 2. Each independent constituent mean square obeys $MS_r \sim (\mu_r / \nu_r)\chi_{\nu_r}^2$ with $\operatorname{Var}(MS_r) = 2\mu_r^2 / \nu_r$, so independence gives $\operatorname{Var}(M_{\text{syn}}) = \sum_{r=1}^m c_r^2 \operatorname{Var}(MS_r) = 2\sum_{r=1}^m (c_r \mu_r)^2 / \nu_r$.
# 3. Canceling the factor of $2$ and substituting observed $MS_r$ for $\mu_r$ yields Satterthwaite's degrees-of-freedom estimator:
#
# $$
# M_{\text{syn}} = \sum_{r=1}^{m} c_r MS_r, \qquad \hat{\nu}_{\text{syn}} = \frac{\left(\sum_{r=1}^{m} c_r MS_r\right)^2}{\sum_{r=1}^{m} \dfrac{(c_r MS_r)^2}{\nu_r}}. \tag{12.7}
# $$
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $y_{ijk}$ | Measured physical response (MFI, film thickness, flexural strength) | $\text{g / 10 min}$, $\mu\text{m}$, or $\text{MPa}$ |
# | $a, b, n$ | Outer factor levels, inner/crossed levels, and cell replicates | Dimensionless integers ( $\ge 2$ ) |
# | $\sigma^2, \sigma_\tau^2, \sigma_{\tau\beta}^2$ | Repeatability error, lot/treatment, and interaction variance components | Squared response units ( $\ge 0$ ) |
# | $\sigma_{B(A)}^2$ | Nested batch-within-supplier variance component | Squared response units ( $\ge 0$ ) |
# | $\mathrm{ICC}$ | Intraclass correlation $\sigma_\tau^2 / (\sigma_\tau^2 + \sigma^2)$ | Dimensionless fraction in $[0, 1]$ |
# | $n_0$ | Effective group sample size in unbalanced one-way random ANOVA | Dimensionless ( $n_0 = n$ if balanced) |
# | $M_{\text{syn}}, \hat{\nu} _{\text{syn}}$ | Satterthwaite synthesized mean square and approximate degrees of freedom | Squared response units, positive real |
#
# ### Worked Arithmetic Example (Hand Check)
#
# 1. **Two-stage nested ceramic powder qualification:** Suppose $a = 3$ suppliers each deliver $b = 2$ powder batches, and $n = 4$ sintered bars are broken per batch ( $N = 24$ ), yielding $MS_A = 142.0\text{ MPa}^2$ ( $df_A = 2$ ), $MS_{B(A)} = 34.0\text{ MPa}^2$ ( $df_{B(A)} = 3$ ), and $MS_E = 6.0\text{ MPa}^2$ ( $df_E = 18$ ).
#    - **Supplier test:** By Equation (12.6), $F_A = MS_A / MS_{B(A)} = 142.0 / 34.0 = 4.176$ on $(2, 3)$ df ( $p = 0.136$, inconclusive with only 2 batches per supplier). Had an analyst pooled all 8 bars per supplier against $MS_E$, they would have reported $F_{\text{wrong}} = 142.0 / 6.0 = 23.67$ on $(2, 18)$ df ( $p < 10^{-5}$ )—a severe pseudoreplication error.
#    - **Variance components (random A):** $\hat{\sigma}^2 = 6.0\text{ MPa}^2$, $\hat{\sigma}_{B(A)}^2 = (34.0 - 6.0)/4 = 7.0\text{ MPa}^2$, and $\hat{\sigma}_A^2 = (142.0 - 34.0)/(2 \times 4) = 13.5\text{ MPa}^2$.
# 2. **Satterthwaite denominator synthesis:** In a three-factor random gauge study with $MS_{AB} = 25.0$ ( $\nu_{AB} = 4$ ), $MS_{AC} = 19.0$ ( $\nu_{AC} = 6$ ), and $MS_{ABC} = 4.0$ ( $\nu_{ABC} = 12$ ), choosing weights $\mathbf{c} = (+1, +1, -1)$ gives $M_{\text{syn}} = 25.0 + 19.0 - 4.0 = 40.0$ and
#    $\hat{\nu}_{\text{syn}} = \frac{40.0^2}{25.0^2/4 + 19.0^2/6 + (-4.0)^2/12} = \frac{1600.0}{156.25 + 60.1667 + 1.3333} = \frac{1600.0}{217.75} \approx 7.3479\text{ df}$.

# %%
from engdoe import anova as an, models, special as sf

# Verify the hand-calculated Satterthwaite synthesis and nested F test immediately
sat_hand = an.satterthwaite([25.0, 19.0, 4.0], [4, 6, 12], weights=[1.0, 1.0, -1.0])
assert np.isclose(sat_hand["ms"], 40.0, atol=1e-12)
assert np.isclose(sat_hand["df"], 1600.0 / 217.75, atol=1e-12)

f_nested_hand = an.f_test(142.0, 34.0, 2, 3)
assert np.isclose(f_nested_hand["F"], 142.0 / 34.0, atol=1e-12)
print(f"Hand-checked Satterthwaite M_syn = {sat_hand['ms']:.2f} on nu_hat = {sat_hand['df']:.4f} df")
print(f"Hand-checked nested supplier F = {f_nested_hand['F']:.3f}, p = {f_nested_hand['p']:.4f} (vs naive F = {142.0 / 6.0:.2f})")

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we write transparent pure-NumPy implementations of (1) balanced two-way restricted mixed-model ANOVA, (2) two-stage nested ANOVA with variance components, and (3) Satterthwaite's moment-matched degrees of freedom, verifying every output against `engdoe.anova`.

# %%
def scratch_two_way_mixed(y: np.ndarray, A: np.ndarray, B: np.ndarray) -> dict:
    """From-scratch Cornfield-Tukey restricted mixed-model ANOVA (A fixed, B random)."""
    a_lv, b_lv = np.unique(A), np.unique(B)
    a, b = len(a_lv), len(b_lv)
    n = len(y) // (a * b)
    gm = float(np.mean(y))
    ya = np.array([np.mean(y[A == i]) for i in a_lv])
    yb = np.array([np.mean(y[B == j]) for j in b_lv])
    yab = np.array([[np.mean(y[(A == i) & (B == j)]) for j in b_lv] for i in a_lv])

    ss_a = b * n * float(np.sum((ya - gm) ** 2))
    ss_b = a * n * float(np.sum((yb - gm) ** 2))
    ss_ab = n * float(np.sum((yab - ya[:, None] - yb[None, :] + gm) ** 2))
    ss_e = float(np.sum((y - gm) ** 2)) - ss_a - ss_b - ss_ab

    df_a, df_b, df_ab, df_e = a - 1, b - 1, (a - 1) * (b - 1), a * b * (n - 1)
    ms_a, ms_b, ms_ab, ms_e = ss_a / df_a, ss_b / df_b, ss_ab / df_ab, ss_e / df_e
    return {
        "ms": {"A": ms_a, "B": ms_b, "AB": ms_ab, "error": ms_e},
        "F_A": ms_a / ms_ab,  # Fixed A tested against MS_AB
        "F_B": ms_b / ms_e,   # Random B tested against MS_E (restricted model)
        "F_AB": ms_ab / ms_e,
        "vc": {"error": ms_e, "AB": max(0.0, (ms_ab - ms_e) / n), "B": max(0.0, (ms_b - ms_e) / (a * n))},
    }


def scratch_nested_anova(y: np.ndarray, A: np.ndarray, B: np.ndarray, a_random: bool = True) -> dict:
    """From-scratch balanced two-stage nested ANOVA B(A) with method-of-moments variance components."""
    a_lv = np.unique(A)
    a = len(a_lv)
    b = len(np.unique(B[A == a_lv[0]]))
    n = len(y) // (a * b)
    gm = float(np.mean(y))
    ya = np.array([np.mean(y[A == ai]) for ai in a_lv])
    ss_a = b * n * float(np.sum((ya - gm) ** 2))
    ss_ba = sum(n * float((np.mean(y[(A == ai) & (B == bj)]) - ya[idx]) ** 2) for idx, ai in enumerate(a_lv) for bj in np.unique(B[A == ai]))
    ss_e = float(np.sum((y - gm) ** 2)) - ss_a - ss_ba
    ms_a, ms_ba, ms_e = ss_a / (a - 1), ss_ba / (a * (b - 1)), ss_e / (a * b * (n - 1))
    vc = {"error": ms_e, "B(A)": max(0.0, (ms_ba - ms_e) / n)}
    if a_random:
        vc["A"] = max(0.0, (ms_a - ms_ba) / (b * n))
    return {"ms": {"A": ms_a, "B(A)": ms_ba, "error": ms_e}, "F_A": ms_a / ms_ba, "F_BA": ms_ba / ms_e, "vc": vc}


g_chk = R(12)
a_c, b_c, n_c = 3, 4, 3
A_vec = np.repeat(np.arange(a_c), b_c * n_c)
B_vec = np.tile(np.repeat(np.arange(b_c), n_c), a_c)
y_mix = 45.0 + np.array([-2.0, 0.0, 2.0])[A_vec] + g_chk.normal(0.0, 3.0, b_c)[B_vec] + g_chk.normal(0.0, 1.8, (a_c, b_c))[A_vec, B_vec] + g_chk.normal(0.0, 0.9, len(A_vec))

sc_mix = scratch_two_way_mixed(y_mix, A_vec, B_vec)
lib_mix = an.two_way(y_mix, A_vec, B_vec, model="mixed")

assert np.isclose(sc_mix["F_A"], lib_mix["tests"]["A"]["F"], atol=1e-12)
assert np.isclose(sc_mix["F_B"], lib_mix["tests"]["B"]["F"], atol=1e-12)
assert np.allclose([sc_mix["vc"][k] for k in ("error", "AB", "B")], [lib_mix["variance_components"][k] for k in ("error", "AB", "B")], atol=1e-12)

A_nst = np.repeat(np.arange(4), 6)
B_nst = np.repeat(np.arange(8), 3)
y_nst = 380.0 + np.array([-12.0, 6.0, 14.0, -8.0])[A_nst] + g_chk.normal(0.0, 9.0, 8)[B_nst] + g_chk.normal(0.0, 3.5, 24)

sc_nst = scratch_nested_anova(y_nst, A_nst, B_nst, a_random=True)
lib_nst = an.nested(y_nst, A_nst, B_nst, a_random=True)

assert np.isclose(sc_nst["F_A"], lib_nst["tests"]["A"]["F"], atol=1e-12)
assert np.allclose([sc_nst["vc"][k] for k in ("error", "B(A)", "A")], [lib_nst["variance_components"][k] for k in ("error", "B(A)", "A")], atol=1e-12)

print("Two-way mixed ANOVA table (A = cure temperature fixed, B = catalyst lot random):")
print(an.table(lib_mix))

# %% [markdown]
# **Walking Through the Printed Mixed-Model ANOVA Table:**
# Read the `expected MS` column of the table printed above from bottom to top to see why mixed-model inference reverses naive fixed-effects conclusions:
# - **Repeatability error (`error`):** With $df = 24$ and $MS_E = 0.4217\text{ }\mu\text{m}^2$, this row measures panel-to-panel coating thickness variance inside the same cure run and catalyst jar ( $\hat{\sigma} = \sqrt{0.4217} = 0.65\text{ }\mu\text{m}$ ).
# - **Temperature-by-lot interaction (`AB`):** With $df = 6$, $MS_{AB} = 23.444$, and $F = 23.444 / 0.4217 = 55.595$ ( $p < 10^{-4}$ ), different catalyst lots exhibit markedly different sensitivity to cure temperature ( $\hat{\sigma}_{\tau\beta}^2 = (23.444 - 0.4217)/3 = 7.674\text{ }\mu\text{m}^2$ ).
# - **Random catalyst lot main effect (`B`):** With $df = 3$, $MS_B = 19.689$, and $F = 19.689 / 0.4217 = 46.689$ ( $p < 10^{-4}$ ), under the restricted model each lot's three-temperature average thickness varies substantially across jars ( $\hat{\sigma}_\beta^2 = (19.689 - 0.4217)/9 = 2.141\text{ }\mu\text{m}^2$ ).
# - **Fixed cure temperature main effect (`A`):** With $df = 2$ and $MS_A = 59.601$, the valid mixed ratio is $F_{\text{mixed}} = 59.601 / 23.444 = 2.542$ on $(2, 6)$ df ( $p = 0.1586$ ). Had we treated the four catalyst jars as fixed (`model="fixed"` in Cell 8 below), software would divide $MS_A$ by $MS_E$ and report $F_{\text{fixed}} = 59.601 / 0.4217 = 141.33$ on $(2, 24)$ df ( $p < 10^{-13}$ ). That huge fixed-effects $F$ only says temperature shifted thickness *averaged over these exact four jars*. Dividing by $MS_{AB} = 23.444$ asks whether the mean temperature trend stands out above lot-to-lot slope swings across *future* incoming catalyst lots—and with only $b = 4$ lots sampled, $p = 0.1586$ warns rightly that four lots are too noisy to guarantee a universal plant-wide temperature gain.
#
# > **Numerical Watch-Outs:**
# > - **Negative method-of-moments variance estimates versus REML:** Because $MS_A$ and $MS_E$ are independent scaled chi-square random variables, random sampling fluctuations can yield $MS_A < MS_E$ whenever true $\sigma_\tau^2$ is small or lot count $a$ is modest, making the raw moment difference $(MS_A - MS_E)/n$ negative—a physical impossibility for a squared standard deviation. Restricted Maximum Likelihood (REML) maximizes the Gaussian log-likelihood of zero-mean error contrasts subject to non-negativity constraints $\sigma_\tau^2 \ge 0$. On balanced datasets (as proved in Exercise 1), exact REML coincides identically with truncating negative moment estimates at zero (`max(0.0, ...)`, as implemented in `engdoe.anova`), trading unbiasedness for physical admissibility at the boundary $\sigma_\tau^2 = 0$.
# > - **Subtractive cancellation in Satterthwaite synthesis:** In $M_{\text{syn}} = MS_{AB} + MS_{AC} - MS_{ABC}$, a random upward spike in $MS_{ABC}$ can make $M_{\text{syn}}$ tiny or even negative (`anova.satterthwaite` raises `ValueError` when $M_{\text{syn}} \le 0$ ). In small-sample Gauge R&R studies, rewrite the test as the strictly positive two-numerator, two-denominator quasi $F$ ratio $F^{\ast} = (MS_A + MS_{ABC}) / (MS_{AB} + MS_{AC})$, applying `anova.satterthwaite` separately with positive weights $[+1, +1]$ to numerator and denominator.
# > - **Restricted versus unrestricted mixed-model conventions:** `engdoe.anova.two_way(..., model="mixed")` implements the Cornfield-Tukey *restricted* mixed model ( $\sum_{i=1}^a (\tau\beta) _{ij} = 0$ ), which tests random $B$ against $MS_E$. Some statistical packages default to the *unrestricted* model ( $(\tau\beta) _{ij} \sim \mathcal{N}(0, \sigma_{\tau\beta}^2)$ i.i.d. without summing to zero across $A$ ), under which $\mathbb{E}[MS_B] = \sigma^2 + n\sigma_{\tau\beta}^2 + an\sigma_\beta^2$ and $B$ is tested against $MS_{AB}$. Notice that **both** conventions agree that fixed factor $A$ must be tested against $MS_{AB}$.
# > - **Unbalanced two-way cells:** Algebraic cell-mean formulas require equal replication $n_{ij} \equiv n$ (`anova.two_way` validates balance explicitly). When missing observations create unbalanced cells, fit a linear mixed model by REML rather than plugging harmonic-mean cell sizes into balanced EMS formulas.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Workflow A: One-Way Resin Batches and Two-Way Mixed-Model Type I Error Audit
#
# First we examine an 8-lot polypropylene melt-flow index audit ( $\text{g / 10 min}$, true lot SD $\sigma_\tau = 1.6\text{ g / 10 min}$, analytical SD $\sigma = 0.7\text{ g / 10 min}$, theoretical $\mathrm{ICC} = 2.56 / 3.05 = 0.839$ ). Next we return to our $3 \times 4$ coating cure-temperature-by-catalyst-lot experiment ( $\mu\text{m}$ ) and run a Monte Carlo study across interaction ratios $\sigma_{\tau\beta} / \sigma \in [0.0, 2.5]$ under the null hypothesis of *zero* cure-temperature main effect ( $\tau_1 = \tau_2 = \tau_3 = 0$ ).

# %%
# 1-way random-effects audit on 8 polypropylene resin railcar lots (5 grabs/lot, g/10 min)
g_mfi = R(2026)
lot_means = g_mfi.normal(12.0, 1.6, size=8)
mfi_lots = [g_mfi.normal(mu_l, 0.7, size=5) for mu_l in lot_means]
res_mfi = an.one_way(mfi_lots, random_effects=True)

print(f"Resin MFI 1-way random ANOVA: F = {res_mfi['F']:.2f} (p = {res_mfi['p']:.4g})")
print(f"Estimated sigma_lot^2 = {res_mfi['sigma2_treatment']:.3f}, sigma_err^2 = {res_mfi['sigma2_error']:.3f} (g/10 min)^2 -> ICC = {res_mfi['icc']:.3f}")

# Compare fixed vs mixed analysis on the same 3x4 coating thickness dataset y_mix (um)
tw_fixed = an.two_way(y_mix, A_vec, B_vec, model="fixed")
tw_mixed = an.two_way(y_mix, A_vec, B_vec, model="mixed")
print(f"\nCoating thickness cure-T test: fixed F = {tw_fixed['tests']['A']['F']:.2f} (p = {tw_fixed['tests']['A']['p']:.4f}) vs mixed F = {tw_mixed['tests']['A']['F']:.2f} (p = {tw_mixed['tests']['A']['p']:.4f})")

# Monte Carlo Type I error inflation when random lot factor B is misclassified as fixed
ratios = np.linspace(0.0, 2.5, 11)
n_mc = 600
rej_wrong_fixed, rej_exact_mixed = [], []
sigma_e = 1.0
for r_idx, ratio in enumerate(ratios):
    sig_ab = ratio * sigma_e
    c_fix = c_mix = 0
    for trial in range(n_mc):
        gt = R(50_000 + 1000 * r_idx + trial)
        # Null hypothesis for A: tau = [0, 0, 0]; random lot B (sd = 3.0 um) + A x B interaction (sd = sig_ab)
        b_eff = gt.normal(0.0, 3.0, b_c)
        ab_raw = gt.normal(0.0, sig_ab, (a_c, b_c))
        # Enforce restricted sum_i (tau*beta)_ij = 0 across fixed levels of A (scaling by sqrt(a/(a-1)) preserves Var = (a-1)/a * sig_ab^2)
        ab_rest = (ab_raw - ab_raw.mean(axis=0, keepdims=True)) * np.sqrt(a_c / (a_c - 1.0)) if sig_ab > 0 else ab_raw
        y0 = 45.0 + b_eff[B_vec] + ab_rest[A_vec, B_vec] + gt.normal(0.0, sigma_e, len(A_vec))
        c_fix += an.two_way(y0, A_vec, B_vec, "fixed")["tests"]["A"]["p"] < 0.05
        c_mix += an.two_way(y0, A_vec, B_vec, "mixed")["tests"]["A"]["p"] < 0.05
    rej_wrong_fixed.append(100.0 * c_fix / n_mc)
    rej_exact_mixed.append(100.0 * c_mix / n_mc)

assert rej_wrong_fixed[-1] > 45.0
assert 2.0 <= rej_exact_mixed[-1] <= 8.5

temps_c = np.array([150.0, 165.0, 180.0])
lot_colors = palette(4)

fig, axes = figure(1, 2)
leg_kw = {"frameon": True, "facecolor": "white", "framealpha": 0.92, "edgecolor": "#cccccc"}

for j in range(b_c):
    axes[0].plot(temps_c, tw_mixed["cell_means"][:, j], "o-", color=lot_colors[j], lw=1.6, label=f"Catalyst lot {j + 1}")
axes[0].plot(temps_c, tw_mixed["cell_means"].mean(axis=1), "s--", color=COLORS["ink"], lw=2.0, markersize=6, label="Mean across 4 lots")
axes[0].set_xlabel(r"Oven cure temperature $T$ ($^\circ$C)")
axes[0].set_ylabel(r"Dry-film coating thickness ($\mu$m)")
axes[0].set_xticks(temps_c)
axes[0].set_ylim(38.0, 56.8)
axes[0].legend(loc="upper left", ncol=2, **leg_kw)
panel_label(axes[0], "(a)", "Lot-specific temperature profiles")

axes[1].plot(ratios, rej_wrong_fixed, "s-", color=COLORS["crimson"], lw=1.8, label=r"Misclassified fixed ($MS_A / MS_E$)")
axes[1].plot(ratios, rej_exact_mixed, "o-", color=COLORS["cobalt"], lw=1.8, label=r"Mixed model ($MS_A / MS_{AB}$)")
axes[1].axhline(5.0, color=COLORS["muted"], ls="--", lw=1.1, label=r"Nominal $\alpha = 5.0\%$")
axes[1].set_xlabel(r"Interaction-to-noise ratio $\sigma_{AB} / \sigma$ (-)")
axes[1].set_ylabel("Null Type I false-positive rate (%)")
axes[1].set_ylim(0.0, 98.0)
axes[1].legend(loc="center right", bbox_to_anchor=(0.99, 0.33), **leg_kw)
panel_label(axes[1], "(b)", "False-positive inflation under H0")

show_figure(fig, "ch12_mixed_ems_and_type1_error")

# %% [markdown]
# ### Workflow B: Nested Ceramic Supplier Qualification and Sampling Budget Allocation
#
# Now let us analyze the 24-specimen nested ceramic flexural-strength study ( $a = 4$ fixed candidate suppliers, $b = 2$ powder batches nested per supplier, $n = 3$ sintered bars per batch, strength in $\text{MPa}$ ) using `anova.nested(y_nst, A_nst, B_nst, a_random=False)`, and evaluate how re-allocating batches $b$ versus test bars per batch $n$ governs the standard error of a supplier's estimated mean strength $\operatorname{SE}(\bar{y} _{i\cdot\cdot}) = \sqrt{\hat{\sigma} _{B(A)}^2 / b + \hat{\sigma}^2 / (bn)}$.

# %%
nst_fixed_a = an.nested(y_nst, A_nst, B_nst, a_random=False)
sig2_ba = nst_fixed_a["variance_components"]["B(A)"]
sig2_err = nst_fixed_a["variance_components"]["error"]

table(
    [
        ("Suppliers A", nst_fixed_a["df"]["A"], nst_fixed_a["ms"]["A"], nst_fixed_a["tests"]["A"]["F"], nst_fixed_a["tests"]["A"]["p"]),
        ("Batches B(A)", nst_fixed_a["df"]["B(A)"], nst_fixed_a["ms"]["B(A)"], nst_fixed_a["tests"]["B(A)"]["F"], nst_fixed_a["tests"]["B(A)"]["p"]),
        ("Bars E", nst_fixed_a["df"]["error"], nst_fixed_a["ms"]["error"], np.nan, np.nan),
    ],
    ["Source", "df", "MS (MPa^2)", "F", "p-value"],
    fmt="%.3f",
)
print(f"Estimated variance components: sigma_B(A)^2 = {sig2_ba:.2f} MPa^2, sigma_bar^2 = {sig2_err:.2f} MPa^2")
print(f"Batch variance fraction within a supplier: {100.0 * sig2_ba / (sig2_ba + sig2_err):.1f}%")

fig, axes = figure(1, 2)

# Panel (a): Nested hierarchy plot across 8 batches within 4 suppliers
batch_x = np.arange(1, 9)
sup_palette = palette(4)
for b_idx in range(8):
    s_idx = b_idx // 2
    vals = y_nst[B_nst == b_idx]
    jit = np.array([-0.10, 0.0, 0.10])
    axes[0].scatter(np.full(3, batch_x[b_idx]) + jit, vals, s=30, color=sup_palette[s_idx], alpha=0.80, zorder=3)
    axes[0].plot([batch_x[b_idx] - 0.24, batch_x[b_idx] + 0.24], [vals.mean(), vals.mean()], color=COLORS["ink"], lw=1.8, zorder=4)

for s_idx in range(4):
    s_mean = y_nst[A_nst == s_idx].mean()
    x_lo, x_hi = 2 * s_idx + 0.65, 2 * s_idx + 2.35
    axes[0].plot([x_lo, x_hi], [s_mean, s_mean], ls="--", lw=1.3, color=sup_palette[s_idx], label=f"Supplier {s_idx + 1}" if s_idx < 4 else None)
    if s_idx < 3:
        axes[0].axvline(2 * s_idx + 2.5, color=COLORS["muted"], lw=0.7, ls=":")

axes[0].set_xticks(batch_x)
axes[0].set_xticklabels([f"B{(j % 2) + 1}\nS{(j // 2) + 1}" for j in range(8)], fontsize=8.2)
axes[0].set_xlabel("Nested powder batches within suppliers (-)")
axes[0].set_ylabel("Flexural strength (MPa)")
axes[0].set_ylim(345.0, 418.0)
panel_label(axes[0], "(a)", "Nested ceramic batch hierarchy")

# Panel (b): Supplier mean SE vs total test bars M = b * n under competing sampling designs
M_bars = np.arange(4, 37, 2)
se_fix_b2 = np.sqrt(sig2_ba / 2.0 + sig2_err / M_bars)          # Fixed b = 2 batches, increasing bars n = M/2
se_fix_b4 = np.sqrt(sig2_ba / 4.0 + sig2_err / M_bars)          # Fixed b = 4 batches, increasing bars n = M/4
se_fix_n2 = np.sqrt(sig2_ba / (M_bars / 2.0) + sig2_err / M_bars)  # Fixed n = 2 bars/batch, increasing batches b = M/2

axes[1].plot(M_bars, se_fix_b2, "s-", color=COLORS["crimson"], lw=1.7, label=r"Fix $b = 2$ batches (vary $n$)")
axes[1].plot(M_bars, se_fix_b4, "^-", color=COLORS["cerulean"], lw=1.7, label=r"Fix $b = 4$ batches (vary $n$)")
axes[1].plot(M_bars, se_fix_n2, "o-", color=COLORS["cobalt"], lw=1.8, label=r"Fix $n = 2$ bars/batch (vary $b$)")
axes[1].axhline(np.sqrt(sig2_ba / 2.0), color=COLORS["crimson"], ls=":", lw=1.0, label=r"$b = 2$ floor $\sqrt{\hat{\sigma}_{B(A)}^2 / 2}$")
axes[1].set_xlabel(r"Total sintered bars per supplier $M = b n$ (-)")
axes[1].set_ylabel("Supplier mean SE (MPa)")
axes[1].set_ylim(1.5, 8.6)
axes[1].legend(loc="upper right", **leg_kw)
panel_label(axes[1], "(b)", "Sampling allocation: batches vs bars")

show_figure(fig, "ch12_nested_variance_and_allocation")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)** plots cell-mean coating thickness ( $\mu\text{m}$ ) across oven cure temperatures ( $150, 165, 180\text{ }^\circ\text{C}$ ) for each of the four random catalyst lots. Not only do individual lots sit at different vertical baselines ( $\sigma_\beta$ ), their slopes cross ( $\sigma_{\tau\beta} > 0$ ). Testing the dashed black overall mean profile against future lots therefore requires benchmarking temperature variation against lot-to-lot slope variation ( $MS_{AB}$ ), not within-cup analytical repeatability ( $MS_E$ ).
# - **Figure 1(b)** shows the empirical false-positive rate under $H_0 : \tau_1 = \tau_2 = \tau_3 = 0$ as $\sigma_{\tau\beta} / \sigma$ grows from $0$ to $2.5$. Misclassifying random catalyst lots as fixed tests $MS_A / MS_E$, driving false alarms past $55\%$ and toward $90\%$; the Cornfield-Tukey mixed test $MS_A / MS_{AB}$ tracks the nominal $5\%$ dashed line across all interaction regimes.
# - **Figure 2(a)** displays the nested ceramic dataset: three replicate bars per batch cluster tightly around each solid black batch-mean bar ( $\hat{\sigma} = \sqrt{6.99} = 2.64\text{ MPa}$ ), whereas sibling batches inside the *same* supplier jump vertically by $10$ to $18\text{ MPa}$ ( $\hat{\sigma}_{B(A)} = \sqrt{63.03} = 7.94\text{ MPa}$, accounting for $90.0\%$ of within-supplier variance).
# - **Figure 2(b)** translates those variance components into experimental design economics. Holding batch count fixed at $b = 2$ (crimson) hits an irreducible asymptotic floor $\sqrt{\hat{\sigma}_{B(A)}^2 / 2} = \sqrt{63.03 / 2} = 5.61\text{ MPa}$ even if an engineer breaks $36$ bars per supplier. Testing just $n = 2$ bars per batch while sampling more batches $b = M / 2$ (cobalt) drives $\operatorname{SE}(\bar{y}_{i\cdot\cdot})$ below $2.0\text{ MPa}$ for the same laboratory effort.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Failure Modes and Diagnostic Checks
#
# 1. **Treating nested batches as crossed factors:** Labeling Batch 1 and Batch 2 inside each of four suppliers as levels `"1"` and `"2"` of a crossed factor $B$ creates a fictional 1-df main effect `"Batch 1 vs Batch 2"` and pools the remaining batch differences into a fictional $A \times B$ interaction. Always encode nested units uniquely (or pass `(y, supplier, batch)` to `anova.nested`) so $df_{B(A)} = a(b-1)$ is preserved.
# 2. **Over-replicating analytical repeats instead of upper-stratum units:** Whenever $\hat{\sigma}_{B(A)}^2 \gg \hat{\sigma}^2$ (a pervasive pattern in chemical batches, wafer lots, and furnace runs), adding analytical subsamples $n$ barely moves $\operatorname{Var}(\bar{y} _{i\cdot\cdot}) = \sigma_{B(A)}^2 / b + \sigma^2 / (bn)$. Spend budget on independent batches $b$.
# 3. **Small-sample denominator starvation:** Testing $a = 3$ cure temperatures across only $b = 2$ random catalyst lots leaves $(a-1)(b-1) = 2$ denominator degrees of freedom for $MS_{AB}$ ( $F_{0.95, 2, 2} = 19.00$ ), starving the mixed-model test of power. Sample at least $b \ge 4$ to $6$ random lots whenever fixed factors interact with lots.
#
# ### Key Takeaways
#
# - A factor is **fixed** if inference applies solely to the specific levels tested, and **random** if the tested levels sample a population to which conclusions and variance estimates must generalize.
# - Expected Mean Squares dictate every $F$ ratio: under $H_0$, numerator and denominator EMS must differ *only* by the single effect or variance component under test.
# - In a two-way restricted mixed model ( $A$ fixed, $B$ random), test $A$ against $MS_{AB}$ and $B$ against $MS_E$.
# - In a two-stage nested hierarchy $B(A)$, test $A$ against $MS_{B(A)}$ and allocate replicates at the highest variance stratum.
# - When multi-factor random models provide no exact EMS denominator, Satterthwaite's formula (12.7) synthesizes a linear combination of mean squares and matches its effective degrees of freedom.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does the interaction variance component appear in E[MS_A] for fixed A, yet disappear from E[MS_B] for random B in the restricted mixed model?</strong></summary>
#
# Under the Cornfield-Tukey restricted parameterization, the interaction deviations $(\tau\beta) _{1j}, \dots, (\tau\beta) _{aj}$ sum to zero across the *entire* population of $a$ fixed levels of $A$ for every lot $j$. Because the experiment observes all $a$ fixed levels, each lot mean $\bar{y}_{\cdot j \cdot}$ averages over all $a$ levels and cancels $(\tau\beta)_{ij}$ identically. Conversely, the experiment observes only a random sample of $b$ lots out of infinitely many possible lots, so the fixed-level mean $\bar{y}_{i \cdot \cdot}$ averages $b$ non-canceling random interaction draws, contributing $n\sigma_{\tau\beta}^2$ to $\mathbb{E}[MS_A]$.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Suppose an extrusion plant measures ICC = 0.85 in a one-way random study of incoming resin lots. Will upgrading to a 10x more precise laboratory viscometer solve die-pressure variability?</strong></summary>
#
# No. An intraclass correlation of $\mathrm{ICC} = \sigma_\tau^2 / (\sigma_\tau^2 + \sigma^2) = 0.85$ indicates that $85\%$ of measured variance resides *between* incoming resin lots ( $\sigma_\tau^2$ ) and at most $15\%$ stems from within-lot sampling and viscometer error ( $\sigma^2$ ). Even reducing analytical measurement noise $\sigma^2$ to zero leaves $85\%$ of total variation untouched; engineering effort must target upstream resin blending or lot-specific feed-forward die control.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: When can Satterthwaite's formula produce a synthesized df smaller than every constituent mean square's df?</strong></summary>
#
# Whenever negative weights $c_r < 0$ appear—for example, $M_{\text{syn}} = MS_{AB} + MS_{AC} - MS_{ABC}$. Subtracting $MS_{ABC}$ reduces the numerator $M_{\text{syn}}^2$ while *adding* a positive variance contribution $(-MS_{ABC})^2 / \nu_{ABC}$ to the denominator of Equation (12.7). If $MS_{ABC}$ is comparable in magnitude to $MS_{AB} + MS_{AC}$, $\hat{\nu}_{\text{syn}}$ shrinks sharply, warning that the subtractive denominator is noisy; shifting $MS_{ABC}$ to the numerator via $(MS_A + MS_{ABC}) / (MS_{AB} + MS_{AC})$ avoids subtraction altogether.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Simulate $150$ independent balanced one-way random-effects experiments ( $a = 6$ lots, $n = 4$ repeats/lot, true $\sigma_\tau^2 = 1.5$, $\sigma^2 = 1.0$ ) and compare the ANOVA method-of-moments variance component `anova.one_way(..., random_effects=True)["sigma2_treatment"]` against exact Restricted Maximum Likelihood (REML), obtained by maximizing the closed-form balanced REML profile log-likelihood $\ell_{\text{REML}}(\sigma_\tau^2, \sigma^2) = -\frac{a-1}{2}\ln(\sigma^2 + n\sigma_\tau^2) - \frac{a(n-1)}{2}\ln\sigma^2 - \frac{SS_A}{2(\sigma^2 + n\sigma_\tau^2)} - \frac{SS_E}{2\sigma^2}$ over $\sigma_\tau^2 \ge 0, \sigma^2 > 0$. Prove analytically and verify numerically to `atol=1e-6` across all $150$ trials that balanced REML and truncated ANOVA method of moments coincide *identically* on every dataset (including trials where $MS_A < MS_E$ truncates both to $0.0$ ).
# 2. **[Diagnose]** For a balanced two-way mixed experiment ( $a = 3$ fixed levels of $A$, $b = 5$ random levels of $B$, $n = 3$ replicates/cell), compare testing random factor $B$ under the *restricted* mixed model ( $F_{\text{rest}} = MS_B / MS_E$ on $(4, 30)$ df) versus the *unrestricted* mixed model ( $F_{\text{unrest}} = MS_B / MS_{AB}$ on $(4, 8)$ df). Simulate $500$ datasets with $\sigma_\beta = 0$ (no main effect of $B$ ) but nonzero unrestricted i.i.d. cell interactions $(\tau\beta) _{ij} \sim \mathcal{N}(0, 2.0^2)$ and $\sigma = 1.0$, and verify that $F_{\text{unrest}}$ maintains nominal $5\%$ size ( $\le 8\%$ ) whereas $F_{\text{rest}}$ rejects in $> 45\%$ of trials because $\sum_i (\tau\beta) _{ij} \neq 0$ leaks interaction energy into $\bar{y}_{\cdot j \cdot}$.
# 3. **[Extend]** In a balanced $3 \times 3 \times 3$ three-factor random Gauge R&R experiment ( $n = 2$ replicates/cell, $N = 54$, response in $\mu\text{m}$ ), factor $A$ (parts) has EMS $\sigma^2 + n\sigma_{ABC}^2 + cn\sigma_{AB}^2 + bn\sigma_{AC}^2 + bcn\sigma_A^2$. Write a pure-NumPy 3-way ANOVA decomposition computing $MS_A, MS_{AB}, MS_{AC}, MS_{ABC}, MS_E$, test $H_0 : \sigma_A^2 = 0$ via both (a) subtractive Satterthwaite synthesis $M_{\text{sub}} = MS_{AB} + MS_{AC} - MS_{ABC}$ (`anova.satterthwaite(..., weights=[1, 1, -1])`) and (b) Hudson-Krutchkoff positive quasi $F$ synthesis $F^{\ast} = (MS_A + MS_{ABC}) / (MS_{AB} + MS_{AC})$, and verify across a $400$ trial null simulation ( $\sigma_A = 0, \sigma_{AB} = \sigma_{AC} = 0.8, \sigma_{ABC} = 1.2, \sigma = 0.5$ ) how often $M_{\text{sub}} \le 0$ fails versus positive synthesis holding valid Type I control.
#
# Full worked solutions with verification plots are available in [Worked Solutions](../solutions/12_solutions.ipynb).
#
# ### References
#
# - Cornfield, J., & Tukey, J. W. (1956). Average values of mean squares in factorials. *The Annals of Mathematical Statistics*, 27(4), 907-949.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed.). Wiley, Chapters 13-14.
# - Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*, 2(6), 110-114.
# - Searle, S. R., Casella, G., & McCulloch, C. E. (1992). *Variance Components*. Wiley.
