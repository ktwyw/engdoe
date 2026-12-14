# %% [markdown]
# # 03 · Blocking and Confounding: Factorial Block Generators, RCBD, Latin Squares, and BIBDs
#
# Industrial experiments rarely execute inside a homogeneous environment: a 16-run reactor study
# spans four operating shifts, a feedstock drum holds enough monomer for only four batches, and a
# high-pressure test manifold accommodates only three catalyst coupons at a time. Whereas
# randomisation guards against *unforeseen* trends, **blocking** neutralises *known, controllable*
# nuisance sources — batches, shifts, operators, days, or manifold runs — by grouping experimental
# units into homogeneous blocks and comparing treatments *within* blocks. This chapter derives
# $\mathbb{Z}_2^k$ block confounding and generalized interactions for $2^k$ factorials, develops
# the Randomised Complete Block Design (RCBD) and orthogonal Latin and Graeco-Latin squares, and
# formulates Balanced Incomplete Block Designs (BIBDs) with intra-block adjusted treatment ANOVA
# when physical block capacity is smaller than the number of treatments.
#
# **Prerequisites:** Chapters 00 and 01 (orthogonal $2^k$ contrasts, coded variables, and sums of
# squares).
#
# **Estimated time:** 85 min.

# %%
from engdoe import anova as an, blocking as bl, factorial as fa, models, special as sf

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Partition a two-level factorial into power-of-two orthogonal blocks** of size $2^{k-q}$ by selecting
#    $q$ independent block generators and computing all $2^q - 1$ confounded generalized
#    interactions over $\mathbb{Z}_2^k$.
# 2. **Formulate and analyse a Randomised Complete Block Design (RCBD)**, quantifying both the
#    error-variance reduction achieved when blocks differ and the minor degree-of-freedom cost
#    incurred when blocks are homogeneous.
# 3. **Eliminate two or three orthogonal nuisance factors simultaneously** in $N = p^2$ runs
#    using $p \times p$ Latin squares and Graeco-Latin squares while respecting residual
#    degree-of-freedom constraints.
# 4. **Verify the combinatorial balance identities of a Balanced Incomplete Block Design (BIBD)**
#    ( $t r = b k$, $\lambda(t - 1) = r(k - 1)$, efficiency $\lambda t / (r k)$ ) and compute
#    intra-block adjusted treatment totals $Q_i$ and exact $F$ tests via `blocking.bibd_anova`.
#
# ### Engineering Context
#
# Blocking arises across three recurring plant and laboratory geometries:
#
# - **Multi-shift factorial campaigns:** Executing a 16-run $2^4$ slurry filtration study
#   at four batches per shift across four shifts exposes runs to shift-to-shift ambient
#   temperature and feed-age offsets. Confounding the 3 between-shift degrees of freedom with
#   selected high-order interactions keeps all main effects and priority two-factor interactions
#   completely invariant to arbitrary shift offsets.
# - **Two-way and three-way nuisance grids:** Testing $p = 4$ polymer extrusion die geometries
#   across $4$ extrusion lines (rows) and $4$ resin lots (columns) — optionally across $4$ shift
#   crews (Greek letters) — requires an arrangement where every die sees every line, lot, and crew
#   exactly once in $16$ (or $25$ for $p = 5$ ) runs.
# - **Capacity-limited parallel test rigs (BIBDs):** A corrosion-testing autoclave holds only
#   $k = 3$ alloy coupons per pressure cycle, yet $t = 7$ candidate inhibitor formulations must be
#   compared with equal pairwise precision. Because $k < t$, no single autoclave cycle can hold a
#   complete replicate, making raw treatment averages biased unless intra-block adjustment removes
#   cycle-to-cycle baseline shifts.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Confounding a $2^k$ Factorial into $2^q$ Blocks
#
# Before introducing group notation, inspect what happens physically when an 8-run $2^3$ reactor
# design cannot be completed in a single shift and must be split across **two 4-run days** (Block 1
# and Block 2). If we assign the four corners where the three-factor product $x_A x_B x_C = -1$ to
# Block 1 and the four corners where $x_A x_B x_C = +1$ to Block 2, writing out all seven effect
# columns reveals why this split protects every main effect and two-factor interaction:
#
# | Block (Shift) | Std Run | $A$ | $B$ | $C$ | $AB$ | $AC$ | $BC$ | $ABC$ |
# | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
# | **Block 1** ( $ABC = -1$ ) | 1 | $-1$ | $-1$ | $-1$ | $+1$ | $+1$ | $+1$ | $-1$ |
# | **Block 1** ( $ABC = -1$ ) | 4 | $+1$ | $+1$ | $-1$ | $+1$ | $-1$ | $-1$ | $-1$ |
# | **Block 1** ( $ABC = -1$ ) | 6 | $+1$ | $-1$ | $+1$ | $-1$ | $+1$ | $-1$ | $-1$ |
# | **Block 1** ( $ABC = -1$ ) | 7 | $-1$ | $+1$ | $+1$ | $-1$ | $-1$ | $+1$ | $-1$ |
# | **Block 2** ( $ABC = +1$ ) | 2 | $+1$ | $-1$ | $-1$ | $-1$ | $-1$ | $+1$ | $+1$ |
# | **Block 2** ( $ABC = +1$ ) | 3 | $-1$ | $+1$ | $-1$ | $-1$ | $+1$ | $-1$ | $+1$ |
# | **Block 2** ( $ABC = +1$ ) | 5 | $-1$ | $-1$ | $+1$ | $+1$ | $-1$ | $-1$ | $+1$ |
# | **Block 2** ( $ABC = +1$ ) | 8 | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ |
#
# Check the six columns `A, B, C, AB, AC, BC` by eye: inside **Block 1**, every one of those six
# columns contains **equal high and low counts** (two $+1$ entries and two $-1$ entries, sum $= 0$ );
# inside **Block 2**, every one of those six columns *also* contains two $+1$ entries and two
# $-1$ entries (column sum $= 0$ ). Therefore,
# if opening a new monomer drum on Block 2 shifts every Block 2 yield upward by $+\gamma_2$, that
# offset enters twice with $+1$ and twice with $-1$ in `A, B, C, AB, AC, BC`, cancelling to
# $0.00$ identically. Only column `ABC` — which equals $-1$ throughout Block 1 and $+1$ throughout
# Block 2 — absorbs the shift offset $+\gamma_2$: we deliberately **confound** the negligible
# three-factor interaction `ABC` with blocks so all six lower-order effects remain completely free
# of day-to-day drift.
#
# To generalise from two blocks to $B = 2^q$ blocks of equal size $2^{k-q}$ ( $1 \le q < k$ ), map
# each natural factor $u_j$ to coded coordinates $x_j = (u_j - u_{j,0}) / \Delta u_j \in \{-1, +1\}$
# under additive block shifts $\gamma_{b(i)}$ for block index $b(i) \in \{0, 1, \dots, 2^q - 1\}$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \qquad y_i = \mu + \sum_{S \neq \emptyset} \beta_S m_{i,S} + \gamma_{b(i)} + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2) \tag{3.1}
# $$
#
# Choose $q$ algebraically independent interaction words $G_1, \dots, G_q \subseteq \{1, \dots, k\}$
# as **block generators**, and assign corner $i$ to the unique block indexed by the binary $q$
# tuple of generator signs $(m_{i,G_1}, \dots, m_{i,G_q}) \in \{-1, +1\}^q$. Within any single
# block, every generator $G_r$ is constant ( $+1$ or $-1$ ), and therefore every product of
# generators modulo $2$ (where repeated letters cancel because $x_{ij}^2 = +1$ ) is *also*
# constant inside each block. These $2^q - 1$ non-empty products form the **confounded block
# subgroup** $\mathcal{G}_{\text{blk}}$ over $\mathbb{Z}_2^k$:
#
# $$
# \mathcal{G}_{\text{blk}} = \left\{ \prod_{r=1}^{q} G_r^{a_r} \pmod{2} : \mathbf{a} \in \{0, 1\}^q \setminus \{\mathbf{0}\} \right\}, \qquad \lvert\mathcal{G}_{\text{blk}}\rvert = 2^q - 1 \tag{3.2}
# $$
#
# Because $\mathbf{M}^{\mathsf{T}}\mathbf{M} = 2^k \mathbf{I}$, every unconfounded column
# $S \notin \mathcal{G}_{\text{blk}} \cup \{I\}$ is orthogonal to all $2^q$ block indicator
# vectors — meaning $\sum_{i \in \mathcal{B} _h} m_{i,S} = 0$ inside every block $h$. Thus
# arbitrary block shifts $\gamma_h$ cancel identically out of $\hat{\tau} _S$ for all
# $S \notin \mathcal{G}_{\text{blk}}$.
#
# ### Randomised Complete Block Design (RCBD)
#
# When comparing $t$ discrete treatments across $b$ complete blocks of size $t$ ( $N = t b$, with
# treatments randomised independently inside each block), the additive linear model
# $y_{ij} = \mu + \tau_i + \beta_j + \varepsilon_{ij}$ ( $\sum_i \tau_i = \sum_j \beta_j = 0$ )
# partitions total variation orthogonally into treatment, block, and residual error sums of
# squares:
#
# $$
# \mathrm{SS} _T = b\sum_{i=1}^{t}(\bar{y} _{i\cdot} - \bar{y} _{\cdot\cdot})^2 + t\sum_{j=1}^{b}(\bar{y} _{\cdot j} - \bar{y} _{\cdot\cdot})^2 + \mathrm{SS} _E, \qquad F_{\text{RCBD}} = \frac{\mathrm{SS} _{\text{trt}} / (t - 1)}{\mathrm{SS} _E / [(t - 1)(b - 1)]} \tag{3.3}
# $$
#
# Had blocks been ignored in a Completely Randomised Design (CRD) one-way analysis,
# $\mathrm{SS} _{\text{blk}}$ would be pooled into the denominator error sum of squares on
# $t(b - 1)$ degrees of freedom, inflating $\mathrm{MS} _E$ whenever between-block variation
# exceeds $\sigma^2$.
#
# ### Latin and Graeco-Latin Squares ( $N = p^2$ )
#
# A $p \times p$ **Latin square** arranges $p$ treatments across $p$ row blocks and $p$ column
# blocks so each symbol appears exactly once per row and once per column ( $N = p^2$ runs). Two
# Latin squares $\mathbf{A}$ and $\mathbf{B}$ of order $p$ form an orthogonal **Graeco-Latin
# square** if every ordered pair $(A_{rc}, B_{rc}) \in \{0, \dots, p-1\}^2$ occurs exactly once,
# blocking three nuisance factors (rows, columns, and Greek letters) simultaneously:
#
# $$
# \mathrm{SS} _T^{\text{LS}} = \mathrm{SS} _{\text{row}} + \mathrm{SS} _{\text{col}} + \mathrm{SS} _{\text{trt}} + \mathrm{SS} _E, \qquad \nu_E^{\text{LS}} = (p - 1)(p - 2), \qquad \nu_E^{\text{GLS}} = (p - 1)(p - 3) \tag{3.4}
# $$
#
# ### Balanced Incomplete Block Designs (BIBD) and Intra-Block ANOVA
#
# When physical block size $k < t$ precludes running all $t$ treatments in one block, a
# **Balanced Incomplete Block Design** runs $b$ blocks of size $k$ such that every treatment is
# replicated $r$ times and every unordered pair of distinct treatments co-occurs inside exactly
# $\lambda$ blocks. Counting total observations and within-block pairs shared with a fixed
# treatment yields two mandatory combinatorial identities and the design's **efficiency factor**
# $E_{\text{BIBD}}$ (the ratio of CRD pairwise variance $2\sigma^2 / r$ to BIBD intra-block
# pairwise variance $2 k \sigma^2 / (\lambda t)$ ):
#
# $$
# N = t r = b k, \qquad \lambda(t - 1) = r(k - 1), \qquad E_{\text{BIBD}} = \frac{\lambda t}{r k} = \frac{t(k - 1)}{k(t - 1)} \tag{3.5}
# $$
#
# Let $\mathbf{N} _{\text{inc}} = [n_{ij}] \in \{0, 1\}^{t \times b}$ be the treatment-by-block
# incidence matrix ( $n_{ij} = 1$ if treatment $i$ appears in block $j$, else $0$ ), satisfying
# $\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}} = (r - \lambda)\mathbf{I} _t + \lambda \mathbf{1}\mathbf{1}^{\mathsf{T}}$.
# Because treatments do not appear in every block, the raw treatment sum $y_{i\cdot}$ is
# contaminated by the totals $B_{\cdot j}$ of whichever blocks hosted treatment $i$. Where do the
# closed-form **intra-block estimator** $\hat{\tau} _i = \frac{k}{\lambda t} Q_i$ and the
# efficiency factor $E_{\text{BIBD}} = \frac{\lambda t}{r k}$ come from? Eliminating the nuisance
# block means from the additive least-squares normal equations derives both in four short lines:
#
# 1. **Eliminate block parameters:** Differentiating $\sum_{(i,j)} (y_{ij} - \mu - \tau_i - \beta_j)^2$
#    with respect to $\mu + \beta_j$ sets $k(\hat{\mu} + \hat{\beta} _j) = B_{\cdot j} - \sum_{\ell=1}^{t} n_{\ell j}\hat{\tau} _\ell$.
# 2. **Form the reduced intra-block system:** Substituting $\hat{\mu} + \hat{\beta} _j$ into the
#    treatment normal equation $r\hat{\tau} _i + \sum_{j=1}^{b} n_{ij}(\hat{\mu} + \hat{\beta} _j) = y_{i\cdot}$
#    collects all observations into the **adjusted treatment total** vector $\mathbf{Q}$:
#    $\left(r\mathbf{I} _t - \frac{1}{k}\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}}\right)\hat{\boldsymbol{\tau}} = \mathbf{Q}$,
#    where $Q_i = y_{i\cdot} - \frac{1}{k}\sum_{j=1}^{b} n_{ij} B_{\cdot j}$.
# 3. **Exploit BIBD symmetry:** Substituting
#    $\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}} = (r - \lambda)\mathbf{I} _t + \lambda\mathbf{1}\mathbf{1}^{\mathsf{T}}$
#    and enforcing $\mathbf{1}^{\mathsf{T}}\hat{\boldsymbol{\tau}} = 0$ kills the rank-one term
#    $\lambda\mathbf{1}\mathbf{1}^{\mathsf{T}}\hat{\boldsymbol{\tau}} = \mathbf{0}$ and collapses
#    the matrix coefficient to a single scalar via $r(k - 1) = \lambda(t - 1)$:
#    $\left[r - \frac{r - \lambda}{k}\right]\hat{\boldsymbol{\tau}} = \frac{r(k - 1) + \lambda}{k}\hat{\boldsymbol{\tau}} = \frac{\lambda t}{k}\hat{\boldsymbol{\tau}} = \mathbf{Q}$,
#    giving $\hat{\tau} _i = \frac{k}{\lambda t} Q_i$ directly without matrix inversion.
# 4. **Pairwise variance and efficiency:** Since $\operatorname{Cov}(\mathbf{Q}) = \sigma^2\left(\frac{\lambda t}{k}\mathbf{I} _t - \frac{\lambda}{k}\mathbf{1}\mathbf{1}^{\mathsf{T}}\right)$,
#    any pairwise contrast $\hat{\tau} _i - \hat{\tau} _{i'}$ has variance
#    $\frac{2 k \sigma^2}{\lambda t}$; comparing an equal-replication CRD's pairwise variance
#    $\frac{2\sigma^2}{r}$ to $\frac{2 k \sigma^2}{\lambda t}$ yields
#    $E_{\text{BIBD}} = \frac{2\sigma^2 / r}{2 k \sigma^2 / (\lambda t)} = \frac{\lambda t}{r k}$.
#
# Collecting the intra-block quantities implemented in `blocking.bibd_anova`:
#
# $$
# Q_i = y_{i\cdot} - \frac{1}{k}\sum_{j=1}^{b} n_{ij} B_{\cdot j}, \qquad \hat{\tau} _i = \frac{k}{\lambda t} Q_i, \qquad \mathrm{SS} _{\text{trt(adj)}} = \frac{k \sum_{i=1}^{t} Q_i^2}{\lambda t}, \qquad \nu_E = N - t - b + 1 \tag{3.6}
# $$
#
# With unadjusted block sum of squares $\mathrm{SS} _{\text{blk(unadj)}} = \frac{1}{k}\sum_{j=1}^{b} B_{\cdot j}^2 - \frac{y_{\cdot\cdot}^2}{N}$,
# the intra-block residual sum of squares is
# $\mathrm{SS} _E = \mathrm{SS} _T - \mathrm{SS} _{\text{blk(unadj)}} - \mathrm{SS} _{\text{trt(adj)}}$
# on $\nu_E = N - t - b + 1$ degrees of freedom, and
# $F_0 = [\mathrm{SS} _{\text{trt(adj)}}/(t - 1)] / (\mathrm{SS} _E / \nu_E)$ tests
# $H_0: \tau_1 = \dots = \tau_t = 0$ free of block differences.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $q, B = 2^q$ | Number of independent factorial block generators and resulting block count | Integers $1 \le q < k$ |
# | $G_r, \mathcal{G} _{\text{blk}}$ | Block generator words and $(2^q - 1)$ element confounded subgroup | Subsets over $\mathbb{Z}_2^k$ |
# | $t, b, k, r, \lambda$ | BIBD treatments, blocks, block size ( $k < t$ ), replication, pair concurrence | Positive integers |
# | $E_{\text{BIBD}}$ | Intra-block variance efficiency relative to an equal $r$ complete design | Dimensionless, $(0, 1)$ |
# | $\mathbf{N}_{\text{inc}}$ | Binary treatment-by-block incidence matrix $[n_{ij}]$ | $\{0, 1\}^{t \times b}$ |
# | $Q_i, \hat{\tau} _i$ | Intra-block adjusted treatment total and adjusted treatment effect | Response units |
#
# ### Worked Arithmetic Example
#
# **1. Choosing block generators in a four-block 16-run design:**
# Suppose an engineer blocks a $2^4$ design ( $q = 2$ ) into $2^2 = 4$ shifts using generators $G_1 = AB$ and
# $G_2 = CD$. Their generalized interaction is $G_1 G_2 = ABCD$, so
# $\mathcal{G}_{\text{blk}} = \{AB, CD, ABCD\}$ sacrifices
# **two** two-factor interactions.
# Choosing three-letter generators $G_1 = ABC$ and $G_2 = BCD$ instead yields generalized
# interaction $G_1 G_2 = AB C^2 B C D \equiv AD \pmod{2}$ (since $B^2 = C^2 = I$ ), giving
# $\mathcal{G}_{\text{blk}} = \{AD, ABC, BCD\}$ — sacrificing
# **only one** two-factor interaction
# instead of two.
#
# **2. BIBD parameter and adjusted-total hand check:**
# For $t = 4$ catalysts ( $i \in \{1, 2, 3, 4\}$ ) in a $k = 3$ cell autoclave, taking all
# $\binom{4}{3} = 4$ triples gives $b = 4$ blocks: $\mathcal{B} _1 = (1, 2, 3)$,
# $\mathcal{B} _2 = (1, 2, 4)$, $\mathcal{B} _3 = (1, 3, 4)$, $\mathcal{B} _4 = (2, 3, 4)$. Check
# equation (3.5): $N = b k = 12$, $r = N / t = 3$, $\lambda = r(k - 1)/(t - 1) = 3(2)/3 = 2$,
# efficiency $E_{\text{BIBD}} = (2 \times 4)/(3 \times 3) = 8/9 \approx 0.8889$, and
# $\nu_E = 12 - 4 - 4 + 1 = 5$. To see $Q_1$ strip out block drift by hand, suppose all four
# catalysts have zero true difference ( $\tau_i = 0$ ) around baseline $50$, while the four
# autoclave cycles drift upward by $[0, +3, +6, +9]$, so every coupon in Blocks $1, 2, 3, 4$
# reads $50, 53, 56, 59$ (block totals $B_{\cdot 1} = 150, B_{\cdot 2} = 159, B_{\cdot 3} = 168, B_{\cdot 4} = 177$,
# grand mean $54.5$ ). Catalyst $1$ appears in Blocks $1, 2, 3$ with raw total
# $y_{1\cdot} = 50 + 53 + 56 = 159$ (raw mean $53.0$, biased by $-1.5$ simply because it missed
# high-drift Block $4$ ). Computing $Q_1$ subtracts one-third of its three host block totals:
# $Q_1 = 159 - \frac{1}{3}(150 + 159 + 168) = 159 - 159 = 0.0$, recovering
# $\hat{\tau} _1 = \frac{3}{2 \times 4}(0.0) = 0.0$ free of cycle drift. Moreover,
# $\sum_{i=1}^{4} Q_i = \sum_i y_{i\cdot} - \frac{1}{3}\sum_j (\sum_i n_{ij}) B_{\cdot j} = y_{\cdot\cdot} - \frac{3}{3} y_{\cdot\cdot} = 0$
# holds identically for any data.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement both $\mathbb{Z}_2^k$ multi-generator block confounding and intra-block BIBD
# adjusted ANOVA in 30 lines of pure NumPy and verify every output against
# `fa.confounded_block_effects`, `fa.block_by_confounding`, and `bl.bibd_anova`.

# %%
import itertools


def scratch_confounding_and_bibd(k_fac: int, gens: list[str], y_bib: np.ndarray, blk_id: np.ndarray, trt_id: np.ndarray) -> dict:
    """Pure-NumPy Z_2^k block-confounding subgroup and BIBD intra-block adjusted ANOVA."""
    # 1. Generalized block interactions over Z_2^k via symmetric set difference (XOR)
    clean_g = [set(g) for g in gens]
    words = []
    for r_ord in range(1, len(clean_g) + 1):
        for combo in itertools.combinations(clean_g, r_ord):
            s: set[str] = set()
            for w in combo:
                s ^= w
            words.append("".join(sorted(s)))
    words.sort(key=lambda w: (len(w), w))
    X = fa.full_factorial(k_fac)
    bits = np.array([np.prod(X[:, [ord(c) - 65 for c in g]], axis=1) > 0 for g in gens], dtype=int)
    blocks = (bits * (2 ** np.arange(len(gens)))[:, None]).sum(axis=0)

    # 2. Intra-block BIBD incidence matrix, adjusted Q_i totals, and adjusted F test
    b, t = int(blk_id.max()) + 1, int(trt_id.max()) + 1
    N = len(y_bib)
    k_sz = N // b
    N_inc = np.zeros((t, b), dtype=int)
    for bi, ti in zip(blk_id, trt_id):
        N_inc[ti, bi] += 1
    lam = int((N_inc @ N_inc.T)[0, 1])
    B_sums = np.bincount(blk_id, weights=y_bib, minlength=b)
    T_sums = np.bincount(trt_id, weights=y_bib, minlength=t)
    Q = T_sums - (N_inc @ B_sums) / k_sz
    ss_tot = float(np.sum((y_bib - y_bib.mean()) ** 2))
    ss_blk_unadj = float(np.sum(B_sums**2) / k_sz - (y_bib.sum() ** 2) / N)
    ss_trt_adj = float(k_sz * np.sum(Q**2) / (lam * t))
    ss_err = ss_tot - ss_blk_unadj - ss_trt_adj
    df_trt, df_err = t - 1, N - t - b + 1
    F_stat = (ss_trt_adj / df_trt) / (ss_err / df_err)
    return {"words": words, "blocks": blocks, "Q": Q, "tau_hat": (k_sz / (lam * t)) * Q, "F": F_stat}


# Test on 2^4 blocked by ["ABC", "BCD"] and a 7-treatment Fano-plane BIBD (k = 3, b = 7, lambda = 1)
fano = bl.balanced_incomplete_block(7, 3, reduced=True)
blk_vec = np.repeat(np.arange(fano["b"]), fano["k"])
trt_vec = fano["blocks"].ravel()
g_bib = R(2026)
true_tau7 = np.array([-3.0, -1.5, 0.0, 1.0, 2.0, -2.5, 4.0])
true_blk7 = np.array([-10.0, -6.0, -2.0, 0.0, 4.0, 8.0, 14.0])
y_fano = 75.0 + true_blk7[blk_vec] + true_tau7[trt_vec] + g_bib.normal(0.0, 0.6, len(trt_vec))

sc3 = scratch_confounding_and_bibd(4, ["ABC", "BCD"], y_fano, blk_vec, trt_vec)
ref_bib = bl.bibd_anova(y_fano, blk_vec, trt_vec)

assert sc3["words"] == fa.confounded_block_effects(["ABC", "BCD"]) == ["AD", "ABC", "BCD"]
assert np.array_equal(sc3["blocks"], fa.block_by_confounding(4, ["ABC", "BCD"]))
assert np.isclose(np.sum(sc3["Q"]), 0.0, atol=1e-11)
assert np.allclose(sc3["Q"], ref_bib["Q"], rtol=1e-12, atol=1e-12)
assert np.allclose(sc3["tau_hat"], ref_bib["adjusted_effects"], rtol=1e-12, atol=1e-12)
assert np.isclose(sc3["F"], ref_bib["F"], rtol=1e-12, atol=1e-12)
print(f"Confounded subgroup verified: {sc3['words']}; Fano BIBD intra-block F = {sc3['F']:.2f} (p = {ref_bib['p']:.2e}).")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Algebraically dependent or active-aliased block generators:**
# >   Supplying three generators for 8 blocks where $G_3 = G_1 G_2 \pmod{2}$ causes a generalized
# >   interaction to collapse onto the identity $I$, leaving half the blocks empty
# >   (`fa.confounded_block_effects` raises `ValueError`). Equally important, in Montgomery's
# >   filtration process where `AD = +16.625 gal/h` is huge, blocking on `["ABC", "BCD"]`
# >   confounds `AD` with shifts — an engineer expecting an active `AD` term should instead pick
# >   `["ACD", "BCD"]`, whose generalized product is `AB` (inert). Always match the confounded
# >   subgroup to domain knowledge.
# > - **Non-orthogonality of treatments and blocks in a BIBD:**
# >   In an RCBD, $\mathrm{SS} _{\text{trt}}$ and $\mathrm{SS} _{\text{blk}}$ are orthogonal and
# >   order-independent. In a BIBD ( $k < t$ ), treatments and blocks are *partially confounded*:
# >   $\mathrm{SS} _T = \mathrm{SS} _{\text{blk(unadj)}} + \mathrm{SS} _{\text{trt(adj)}} + \mathrm{SS} _E$,
# >   which does **not** equal $\mathrm{SS} _{\text{blk(unadj)}} + \mathrm{SS} _{\text{trt(unadj)}} + \mathrm{SS} _E$.
# >   Using unadjusted treatment sums $y_{i\cdot}$ in a BIBD leaks block differences directly
# >   into treatment estimates.
# > - **Error degree-of-freedom starvation in small Latin and Graeco-Latin squares:**
# >   A single $3 \times 3$ Latin square leaves only $\nu_E = (3 - 1)(3 - 2) = 2$ error degrees
# >   of freedom ( $F_{0.95, 2, 2} = 19.00$ ), and a single $3 \times 3$ Graeco-Latin square leaves
# >   $\nu_E = (3 - 1)(3 - 3) = 0$ degrees of freedom (saturated). Use $p \ge 4$ for Graeco-Latin
# >   squares (Note: no orthogonal pair exists at $p = 6$, Euler's 36-officers theorem) or
# >   replicate smaller squares across independent blocks.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Multi-Block Confounding of a $2^4$ Factorial and RCBD Precision Gains
#
# First we block Montgomery's 16-run $2^4$ filtration experiment into $2^2 = 4$ shifts of 4 runs
# using generators `["ACD", "BCD"]` (confounded subgroup `["AB", "ACD", "BCD"]`), inject severe
# shift offsets `[0.0, +6.0, +14.0, +22.0] gal/h`, and confirm that all 12 unconfounded effects —
# including all four main effects and active interactions `AC` and `AD` — remain invariant to
# machine precision. Second, we sweep between-block standard deviation
# $\sigma_{\text{blk}} \in [0, 5]\text{ \%}$ on a $t = 4$ treatment, $b = 5$ batch RCBD
# ( $\sigma = 1.0\text{ \%}$, treatment vector $[0, 1.2, 2.4, 0.8]\text{ \%}$ ) to compare RCBD
# against an unblocked CRD analysis.

# %%
mf = models.montgomery_filtration()
X4, y4_clean = mf["X"], mf["y"]
blk4 = fa.block_by_confounding(4, ["ACD", "BCD"])
conf_words = set(fa.confounded_block_effects(["ACD", "BCD"]))
shift_offsets = np.array([0.0, 6.0, 14.0, 22.0])
y4_shifted = y4_clean + shift_offsets[blk4]

e4_clean = fa.effects(X4, y4_clean)
e4_shift = fa.effects(X4, y4_shifted)

for nm, v_c, v_s in zip(e4_clean["names"][1:], e4_clean["effects"][1:], e4_shift["effects"][1:]):
    if nm not in conf_words:
        assert np.isclose(v_c, v_s, atol=1e-12)

table(
    [
        (nm, v_c, v_s, v_s - v_c, "Confounded" if nm in conf_words else "Protected")
        for nm, v_c, v_s in zip(e4_clean["names"][1:], e4_clean["effects"][1:], e4_shift["effects"][1:])
    ],
    ["Term", "True Effect (gal/h)", "Shifted Effect (gal/h)", "Shift Bias", "Status"],
    fmt="%.3f",
)

# Sweep sigma_blk across [0, 5] for RCBD vs CRD statistical power (t = 4, b = 5)
t_rc, b_rc = 4, 5
tau_rc = np.array([0.0, 1.2, 2.4, 0.8])
sig_blk_grid = np.linspace(0.0, 5.0, 9)
f_crit_rcbd = float(sf.f_ppf(0.95, t_rc - 1, (t_rc - 1) * (b_rc - 1)))
f_crit_crd = float(sf.f_ppf(0.95, t_rc - 1, t_rc * (b_rc - 1)))
pwr_rcbd, pwr_crd = [], []

for idx_s, s_blk in enumerate(sig_blk_grid):
    hits_rc, hits_cr = 0, 0
    for tr in range(400):
        g = R(9000 + 500 * idx_s + tr)
        b_eff = g.normal(0.0, s_blk, b_rc)
        Y_mat = 50.0 + tau_rc[:, None] + b_eff[None, :] + g.normal(0.0, 1.0, (t_rc, b_rc))
        gm = Y_mat.mean()
        ss_t = b_rc * float(np.sum((Y_mat.mean(axis=1) - gm) ** 2))
        ss_b = t_rc * float(np.sum((Y_mat.mean(axis=0) - gm) ** 2))
        ss_e = float(np.sum((Y_mat - gm) ** 2)) - ss_t - ss_b
        f_rc = (ss_t / (t_rc - 1)) / (ss_e / ((t_rc - 1) * (b_rc - 1)))
        f_cr = an.one_way([Y_mat[i] for i in range(t_rc)])["F"]
        hits_rc += int(f_rc > f_crit_rcbd)
        hits_cr += int(f_cr > f_crit_crd)
    pwr_rcbd.append(hits_rc / 400.0)
    pwr_crd.append(hits_cr / 400.0)

assert pwr_rcbd[-1] > 0.80 and pwr_crd[-1] < 0.20

# %%
fig, axes = figure(1, 2)

# Panel (a): Protected vs confounded contrasts in 4-block 2^4 filtration design
names15 = e4_clean["names"][1:]
idx15 = np.arange(len(names15))
is_conf = np.array([nm in conf_words for nm in names15])

axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[0].scatter(idx15, e4_clean["effects"][1:], color=COLORS["cobalt"], s=38, zorder=4, label="Unshifted truth")
axes[0].scatter(
    idx15[~is_conf],
    e4_shift["effects"][1:][~is_conf],
    facecolors="none",
    edgecolors=COLORS["ink"],
    s=68,
    lw=1.3,
    zorder=5,
    label="Protected (4 shifts)",
)
axes[0].scatter(
    idx15[is_conf],
    e4_shift["effects"][1:][is_conf],
    color=COLORS["crimson"],
    marker="s",
    s=44,
    zorder=5,
    label="Confounded (AB, ACD, BCD)",
)
for i_c in np.flatnonzero(is_conf):
    axes[0].plot([i_c, i_c], [e4_clean["effects"][1 + i_c], e4_shift["effects"][1 + i_c]], ":", color=COLORS["crimson"], lw=1.2)
axes[0].set_xticks(idx15)
axes[0].set_xticklabels(names15, rotation=55, fontsize=7.3)
axes[0].xaxis.set_tick_params(which="minor", bottom=False, top=False)
axes[0].set_xlabel("$2^4$ factorial contrast term")
axes[0].set_ylabel("Estimated effect (gal/h)")
axes[0].set_ylim(-22.0, 31.5)
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.1)
panel_label(axes[0], "(a)", "Exact invariance of unconfounded terms")

# Panel (b): RCBD vs CRD detection power across between-block heterogeneity sigma_blk
axes[1].plot(sig_blk_grid, pwr_rcbd, "o-", color=COLORS["cobalt"], lw=1.9, label="Blocked RCBD (12 error df)")
axes[1].plot(sig_blk_grid, pwr_crd, "s--", color=COLORS["crimson"], lw=1.7, label="Unblocked CRD (16 error df)")
axes[1].set_xlabel("Between-batch standard deviation $\\sigma_{\\mathrm{blk}}$ (% yield)")
axes[1].set_ylabel("Detection power at $\\alpha = 0.05$ (-)")
axes[1].set_xlim(-0.15, 5.15)
axes[1].set_ylim(0.0, 1.05)
axes[1].legend(loc="center right", fontsize=7.6)
panel_label(axes[1], "(b)", "RCBD vs unblocked CRD power")

show_figure(fig, "ch03_factorial_confounding_rcbd")

# %% [markdown]
# ### Latin/Graeco-Latin Squares and Intra-Block Recovery in a Fano-Plane BIBD
#
# Next we construct an order-4 randomised Latin square (`bl.latin_square`), an order-5
# orthogonal Graeco-Latin square (`bl.graeco_latin_square`, blocking three 5-level nuisance
# sources in 25 runs), and analyse the 7-treatment, 7-block Fano-plane BIBD ( $t = 7$ inhibitors
# tested in an autoclave holding $k = 3$ coupons per cycle, $r = 3$, $\lambda = 1$,
# $E_{\text{BIBD}} = 7/9 \approx 0.778$ ). Comparing raw unadjusted deviations
# $\bar{y} _{i\cdot} - \bar{y} _{\cdot\cdot}$ against intra-block adjusted effects
# $\hat{\tau} _i = \frac{k}{\lambda t} Q_i$ from `bl.bibd_anova` reveals how intra-block
# projection strips away the $[-10, +14]\text{ \%}$ autoclave cycle shifts.

# %%
L4 = bl.latin_square(4, R(7))
A5, B5 = bl.graeco_latin_square(5)
assert bl.is_orthogonal_pair(A5, B5)

# Verify Fano BIBD combinatorial parameters and intra-block recovery error vs unadjusted means
assert (fano["t"], fano["k"], fano["b"], fano["r"], fano["lambda"]) == (7, 3, 7, 3, 1)
assert np.isclose(fano["efficiency"], 7.0 / 9.0, atol=1e-12)

raw_trt_dev = np.array([y_fano[trt_vec == i].mean() - y_fano.mean() for i in range(7)])
adj_trt_eff = ref_bib["adjusted_effects"]

rmse_raw = float(np.sqrt(np.mean((raw_trt_dev - true_tau7) ** 2)))
rmse_adj = float(np.sqrt(np.mean((adj_trt_eff - true_tau7) ** 2)))
assert rmse_adj < 0.25 * rmse_raw

print("Order-5 Graeco-Latin pair (Latin, Greek) grid:")
print(np.array([[f"{A5[r_, c_]},{B5[r_, c_]}" for c_ in range(5)] for r_ in range(5)]))
print(
    f"\nFano BIBD (t=7, k=3, b=7, r=3, lambda=1, efficiency={fano['efficiency']:.3f}, df_error={ref_bib['df_error']}):\n"
    f"Raw unadjusted effect RMSE = {rmse_raw:.2f} % vs BIBD intra-block adjusted RMSE = {rmse_adj:.2f} % "
    f"(F_adj = {ref_bib['F']:.2f}, p = {ref_bib['p']:.2e})."
)

# %% [markdown]
# #### How to Read the $5 \times 5$ Graeco-Latin Square Schedule
#
# Each cell `"a,b"` in the printed $5 \times 5$ Graeco-Latin grid above schedules one run of a
# four-factor polymer extrusion campaign across $N = 25$ total runs (out of $5^4 = 625$ possible
# combinations):
#
# - **Row index ( `0..4` ):** Extrusion line (5 parallel extruders in the plant).
# - **Column index ( `0..4` ):** Incoming resin lot (5 monomer batches).
# - **First digit `a` ( `0..4`, Latin symbol ):** Candidate die geometry under evaluation.
# - **Second digit `b` ( `0..4`, Greek symbol ):** Operating shift crew executing the run.
#
# Inspect the $5 \times 5$ grid horizontally, vertically, and across symbol pairs: every die
# geometry `0..4` appears **exactly once on each extrusion line** (row) and **exactly once in
# each resin lot** (column); every shift crew `0..4` likewise appears once per row and once per
# column; and across all 25 cells, every ordered `(die, crew)` pair from `"0,0"` through `"4,4"`
# occurs **once and only once**. Consequently, additive line-to-line, lot-to-lot, and crew-to-crew
# offsets cancel completely out of the five die-geometry averages while preserving
# $\nu_E = (5 - 1)(5 - 3) = 8$ residual degrees of freedom for error estimation.

# %%
fig, axes = figure(1, 2)

# Panel (a): Fano-plane BIBD incidence matrix N_inc (7 treatments x 7 incomplete blocks of size 3)
N_fano = np.zeros((7, 7), dtype=float)
for bj, row_trts in enumerate(fano["blocks"]):
    for ti in row_trts:
        N_fano[ti, bj] = 1.0

im = axes[0].imshow(N_fano, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
cbar = fig.colorbar(im, ax=axes[0], ticks=[0.0, 1.0], fraction=0.046, pad=0.04)
cbar.set_label("Incidence $n_{ij}$ (-)", fontsize=8.5)
axes[0].set_xticks(np.arange(7))
axes[0].set_xticklabels([f"B{j + 1}" for j in range(7)])
axes[0].set_yticks(np.arange(7))
axes[0].set_yticklabels([f"T{i + 1}" for i in range(7)])
axes[0].minorticks_off()
axes[0].set_xlabel("Autoclave manifold cycle (block $j$)")
axes[0].set_ylabel("Inhibitor formulation (treatment $i$)")
panel_label(axes[0], "(a)", "Fano BIBD incidence (t=7, k=3)")

# Panel (b): True inhibitor effects vs raw unadjusted means vs intra-block adjusted effects
t_idx = np.arange(1, 8)
axes[1].axhline(0.0, color=COLORS["muted"], ls=":", lw=0.9)
axes[1].plot(t_idx, true_tau7, "D-", color=COLORS["ink"], lw=1.4, ms=5.0, label="True effect $\\tau_i$")
axes[1].scatter(t_idx - 0.12, raw_trt_dev, color=COLORS["crimson"], marker="s", s=34, zorder=4, label=f"Raw unadjusted (RMSE {rmse_raw:.2f} %)")
axes[1].scatter(t_idx + 0.12, adj_trt_eff, color=COLORS["cobalt"], marker="o", s=36, zorder=5, label=f"BIBD adjusted (RMSE {rmse_adj:.2f} %)")
axes[1].set_xticks(t_idx)
axes[1].set_xticklabels([f"T{i}" for i in t_idx])
axes[1].xaxis.set_tick_params(which="minor", bottom=False, top=False)
axes[1].set_xlabel("Inhibitor formulation $i$")
axes[1].set_ylabel("Inhibitor effect (% efficiency)")
axes[1].set_ylim(-8.5, 9.5)
axes[1].legend(loc="upper left", fontsize=7.2)
panel_label(axes[1], "(b)", "Intra-block recovery vs raw bias")

show_figure(fig, "ch03_fano_bibd_recovery")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Exact algebraic invariance on Montgomery's filtration benchmark:**
#   Adding large shift baselines (`0, +6, +14, +22 gal/h`) across four shifts blocked by
#   `["ACD", "BCD"]` displaces only the three crimson squares belonging to the confounded
#   subgroup (`AB`, `ACD`, `BCD`). Every open black circle on the remaining 12 contrasts sits
#   concentrically over its cobalt true value (`0.000 gal/h` bias), proving visually that
#   orthogonal block confounding insulates active process effects (`A, C, D, AC, AD`) completely.
# - **Figure 1(b) — Monte Carlo RCBD versus CRD power curves:**
#   At $\sigma_{\text{blk}} = 0$ (perfectly uniform batches), reserving $b - 1 = 4$ degrees of
#   freedom for blocks lowers error degrees of freedom from $16$ to $12$ and trims power by a
#   negligible $\sim 3\text{ \%}$. As soon as batch-to-batch heterogeneity exceeds within-batch
#   noise ( $\sigma_{\text{blk}} \ge 1.5\text{ \%}$ ), unblocked CRD power collapses toward the
#   $5\text{ \%}$ Type I floor because $\sigma_{\text{blk}}^2$ floods $\mathrm{MS} _E$, whereas
#   RCBD maintains flat $\sim 88\text{ \%}$ detection power across arbitrarily large batch
#   shifts.
# - **Figure 2(a) — Fano-plane projective geometry BIBD incidence matrix:**
#   Warm carmine cells ( $n_{ij} = 1$ ) and cool plum cells ( $n_{ij} = 0$ ) verify visual balance:
#   every column contains $k = 3$ active coupons per autoclave cycle, every row contains $r = 3$
#   replicates per inhibitor, and any two rows overlap in exactly $\lambda = 1$ column.
# - **Figure 2(b) — Synthetic recovery of intra-block BIBD adjustment:**
#   Because Inhibitor T7 happened to land in higher-baseline late autoclave cycles while T1
#   landed in lower-baseline early cycles, raw unadjusted deviations (crimson squares) suffer an
#   RMSE of $3.56\text{ \%}$. Applying equation (3.6) via `bl.bibd_anova` (cobalt circles)
#   eliminates the incomplete-block shifts and recovers the true inhibitor vector to an RMSE of
#   $0.30\text{ \%}$.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Analytical Cause | Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Omitting generalized block interactions** | Blocking a $2^4$ into 4 shifts on `AB` and `BC` without multiplying them | $AB \times BC = AC$ confounds a critical two-factor interaction unexpectedly | Always call `fa.confounded_block_effects(generators)` before running a single batch |
# | **Analysing an incomplete block design via raw treatment means** | Computing one-way ANOVA or $\bar{y} _{i\cdot}$ when $k < t$ | Block baselines bias every treatment comparison directly | Verify $\mathbf{N} _{\text{inc}}\mathbf{N} _{\text{inc}}^{\mathsf{T}}$ balance and use `bl.bibd_anova` (or general `linmod.fit` with block indicators) |
# | **Strong block-by-treatment interaction** | Inhibitor rank order genuinely reverses in dirty vs clean feedstock batches | Additive RCBD/Latin-square residual $\mathrm{MS} _E$ absorbs $\tau \times \beta$ interaction and loses power | Plot residuals by block and treatment; model feedstock purity explicitly as a crossed factorial factor |
# | **Failing to randomise *within* blocks** | Running treatments $1, 2, 3, 4$ in fixed order inside every shift | Within-shift warmup drift biases treatment contrasts despite between-shift blocking | Generate independent random permutations per block via `bl.randomized_block(t, b, rng)` |
#
# ### Key Takeaways
#
# - **"Block what you can, randomise what you cannot":** Blocking removes predictable
#   between-batch variance from $\mathrm{MS} _E$; within-block randomisation removes bias from
#   unmeasured intra-block trends.
# - **Multi-generator blocking sacrifices generalized interactions:** Dividing a $2^k$ into $2^q$ blocks confounds $2^q - 1$ effects; selecting high-order
#   generators whose $\mathbb{Z}_2^k$ products avoid main effects and priority 2FIs preserves
#   full $N$ run precision on all remaining contrasts.
# - **Latin and Graeco-Latin squares block multiple nuisance axes:** In $p^2$ runs, provided
#   additivity holds and $p \ge 4$ (or squares are replicated), two or three nuisance grids are
#   removed orthogonally.
# - **BIBDs restore equal-precision comparisons in small blocks:** When $k < t$, constant pairwise concurrence
#   $\lambda$ ensures every treatment pair $\hat{\tau} _i - \hat{\tau} _{i'}$ shares identical
#   variance $2 k \sigma^2 / (\lambda t)$, paying only the efficiency factor
#   $E_{\text{BIBD}} = \lambda t / (r k)$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: An engineer wants to divide a 16-run 2^4 factorial into 4 blocks of 4 runs using block generators G_1 = AB and G_2 = BC. Which three effects are confounded with blocks, and can a better pair be chosen?</strong></summary>
#
# Multiplying modulo $2$ gives $G_1 G_2 = A B^2 C = AC$, so the confounded subgroup is
# $\{AB, BC, AC\}$ — sacrificing **three** two-factor interactions. Choosing three-letter
# generators $G_1 = ABC$ and $G_2 = BCD$ yields $G_1 G_2 = AD$, confounding $\{AD, ABC, BCD\}$
# and sacrificing only **one** two-factor interaction (the theoretical minimum for a 16-run
# $2^4$ in 4 blocks).
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Does a Balanced Incomplete Block Design exist for t = 6 catalyst formulations tested in blocks of size k = 4 across b = 5 autoclave cycles?</strong></summary>
#
# Check the two necessary integer conditions in equation (3.5) for $t = 6$ and $k = 4$. First,
# $N = b k = 5 \times 4 = 20$ must equal $t r = 6 r$, which fails immediately because $20 / 6$ is
# not an integer. Increasing to $b = 6$ cycles gives $r = 24 / 6 = 4$, where pairwise concurrence
# $\lambda = r(k - 1)/(t - 1) = 4(3)/5 = 12/5$ still fails integrality. Testing $r = 5$ gives an
# integer $\lambda = 5(3)/5 = 3$, yet fails the first condition because $b k = t r = 30$ is not
# divisible by $k = 4$. Because $b = 3r / 2$ requires $r$ even and $\lambda = 3r / 5$ requires $r$
# divisible by $5$, the smallest feasible parameters occur at $r = \operatorname{lcm}(2, 5) = 10$,
# $b = 15$ cycles, and $\lambda = 6$ (realised by taking all $\binom{6}{4} = 15$ subsets of size 4).
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why do the intra-block adjusted treatment totals Q_i in a BIBD always sum to zero identically?</strong></summary>
#
# Summing $Q_i = y_{i\cdot} - \frac{1}{k}\sum_{j=1}^{b} n_{ij} B_{\cdot j}$ over all
# $i = 1, \dots, t$ gives $\sum_{i=1}^{t} y_{i\cdot} - \frac{1}{k}\sum_{j=1}^{b} (\sum_{i=1}^{t} n_{ij}) B_{\cdot j}$.
# Because every block $j$ contains exactly $k$ treatments, $\sum_{i=1}^{t} n_{ij} = k$, reducing
# the expression to $y_{\cdot\cdot} - \frac{k}{k}\sum_{j=1}^{b} B_{\cdot j} = y_{\cdot\cdot} - y_{\cdot\cdot} = 0$.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/03_solutions.ipynb).
#
# 1. **[Verify] Four-block confounding subgroup and exact invariance of factorial contrasts:**
#    Partition a $2^4$ factorial into 4 blocks of 4 runs using `fa.block_by_confounding(4, ["ABC", "BCD"])`.
#    Add arbitrary block offsets `[0.0, 7.0, 11.0, 20.0]` to Montgomery's filtration response
#    (`models.montgomery_filtration()["y"]`) and recompute all 15 factorial contrasts. Verify by
#    assertion that *only* `AD`, `ABC`, and `BCD` change while all 12 remaining contrasts agree
#    with their unshifted values to `1e-12`, and verify analytically how the three shift changes
#    relate to the four block offsets.
# 2. **[Diagnose] The insurance cost of unnecessary blocking (RCBD versus CRD under zero block variance):**
#    Simulate $1{,}000$ realisations of a $t = 4$ treatment, $b = 5$ block layout ( $N = 20$,
#    $\sigma = 1.0$ ) with **zero** between-block variance ( $\sigma_{\text{blk}} = 0$ ): first
#    under $H_0$ ( $\boldsymbol{\tau} = \mathbf{0}$ ) to verify empirical $5\text{ \%}$ Type I
#    size for both RCBD ( $\nu_E = 12$ ) and CRD ( $\nu_E = 16$ ), and second under a moderate
#    treatment signal $\boldsymbol{\tau} = [0.0, 0.8, 1.6, 0.8]$ to quantify the exact finite-df
#    power loss ( $\mathrm{Power} _{\text{CRD}} - \mathrm{Power} _{\text{RCBD}}$ ) caused by
#    sacrificing $b - 1 = 4$ error degrees of freedom when blocks are completely homogeneous.
# 3. **[Extend] From-scratch Latin square isotopy randomiser and intra-block BIBD verification:**
#    Write a pure-NumPy function `random_latin_square(p, rng)` that builds a $p \times p$ cyclic
#    Latin square and independently permutes rows, columns, and treatment symbols; assert the
#    exact Latin row-and-column bijection property across $100$ random draws for $p = 5$. Then
#    analyse the catalogued $(t = 6, k = 3, b = 10, r = 5, \lambda = 2)$ reduced BIBD
#    (`bl.balanced_incomplete_block(6, 3, reduced=True)`) using `bl.bibd_anova` on synthetic
#    data with large block shifts, asserting that adjusted treatment means match ordinary
#    least-squares indicator regression (`linmod.fit`) to `1e-11`.
#
# ### References
#
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters:
#   Design, Innovation, and Discovery* (2nd ed., Ch. 4 and Sec. 5.13). Wiley.
# - Cochran, W. G., & Cox, G. M. (1957). *Experimental Designs* (2nd ed., Chs. 9 and 11). Wiley.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chs. 4 and 7).
#   Wiley.
# - Yates, F. (1936). Incomplete randomized blocks. *Annals of Eugenics*, 7(2), 121–140.
