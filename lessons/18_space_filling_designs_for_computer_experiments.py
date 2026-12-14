# %% [markdown]
# # 18 · Space-Filling Designs for Computer Experiments
#
# Physical laboratory campaigns revolve around random batch-to-batch noise: we replicate runs to estimate pure error $\sigma^2$, randomize run order to protect against ambient drift, and block campaigns across shifts or raw-material lots. Deterministic computer simulations — computational fluid dynamics (CFD) solvers, finite-element structural mechanics codes, molecular dynamics force-field calculations, and steady-state process flowsheets — overturn all three rules at once.
#
# Feeding the exact same input vector $\mathbf{x}$ into a converged deterministic PDE solver on Tuesday and again on Wednesday returns the exact same floating-point number to 16 digits ( $s_{\text{PE}}^2 \equiv 0$ ). Pure replication is therefore a $100\%$ waste of cluster hours, and randomization or blocking changes nothing. Instead, the mismatch $y(\mathbf{x}) - \hat{y}(\mathbf{x})$ between the expensive simulator and a fast metamodel is pure systematic **surrogate approximation bias**, and the design problem shifts from pushing points onto boundary corners toward spreading runs evenly throughout the interior of $[0, 1]^k$ across every low-dimensional coordinate projection. This chapter builds Latin Hypercube Sampling (LHS), Morris–Mitchell maximin exchange, Halton and Sobol quasi-Monte Carlo sequences, Warnock's analytical $L_2^{\ast}$ discrepancy, Morris global sensitivity screening, and Gaussian-process (GP) leave-one-out validation step by step for engineers with no prior background in bit-level quasi-random sequences or kriging.
#
# **Prerequisites:** [Chapter 04](./04_regular_fractions_and_aliasing.ipynb) (projection properties of factorials), [Chapter 07](./07_central_composite_designs_and_the_second_order_model.ipynb) (polynomial response surfaces), and [Chapter 10](./10_optimal_designs_by_exchange.ipynb) (exchange algorithms).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this chapter, you will be able to:
#
# 1. **Explain** why deterministic computer experiments ( $s_{\text{PE}}^2 \equiv 0$ ) invalidate replication and suffer severe projective collapse under $2^k$ or central composite designs whenever active inputs obey factor sparsity ( $k_{\text{active}} \ll k$ ).
# 2. **Derive** McKay–Beckman–Conover Latin Hypercube Sampling (LHS), Morris–Mitchell maximin column exchange, prime-base van der Corput / Halton radical-inverse sequences, $\mathrm{GF}(2)$ bitwise-XOR Sobol nets (including dyadic $N = 2^m$ box balance), and Warnock's closed-form $L_2^{\ast}$ star discrepancy.
# 3. **Implement** Warnock's $L_2^{\ast}$ discrepancy, radical-inverse generators, Morris elementary-effects global screening, and a squared-exponential Gaussian-process interpolator with Dubrule's exact leave-one-out shortcut from scratch in NumPy, verifying every design metric against `engdoe.spacefilling`.
# 4. **Screen and model** a five-input deterministic benchmark simulator (`simulator_lhs.csv` and `models.simulator_5d`), isolating its strictly inert fifth input ( $x_5$ ) and quantifying why pruning an inert coordinate dramatically sharpens Gaussian-process cross-validation accuracy.
#
# ### Engineering Context
#
# Suppose a thermal-hydraulics group wraps a 3-D conjugate heat-transfer CFD solver over five normalized dimensionless boundary conditions $\mathbf{x} = (x_1, x_2, x_3, x_4, x_5)^{\top} \in [0, 1]^5$ (inlet swirl ratio, wall heat-flux skew, channel aspect ratio, Reynolds number scale, and an outer-casing emissivity parameter suspected of being thermally decoupled from core Nusselt performance). Each converged CFD solve consumes $4$ wall-clock hours on a cluster node, capping the initial exploratory budget at $n = 30$ runs (`simulator_lhs.csv`, generated from `models.simulator_5d`).
#
# Why not run a classical 30-run central composite design ( $16$ corners of a $2_{\mathrm{V}}^{5-1}$ fraction $+ 10$ axial stars $+ 4$ centre runs)? Two failures occur immediately:
#
# 1. **Wasted centre repeats:** All $4$ centre runs evaluate the exact same input $(0.5, 0.5, 0.5, 0.5, 0.5)$ and return four identical numbers, burning $12$ cluster hours for zero new information.
# 2. **Projective collapse:** If only $x_1$ and $x_2$ govern a coupled swirl-heat ridge such as $\sin(\pi x_1 x_2)$, projecting all $16$ corner runs onto $(x_1, x_2)$ collapses $16$ four-hour CFD runs onto just *4 corner points* (each duplicated 4 times at identical $(x_1, x_2)$ coordinates) plus a handful of midpoints — testing only $3$ levels per variable and completely missing interior sinusoidal curvature.
#
# Space-filling designs guarantee $n = 30$ distinct interior levels along *every* coordinate axis simultaneously, no matter which subset of inputs turns out to be active.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Projective Collapse vs. Latin Hypercube Stratification
#
# Consider a $k$ input deterministic simulator $y = f(\mathbf{x})$ scaled to the unit hypercube $[0, 1]^k$. Under factor sparsity ( $k_{\text{active}} \ll k$ ), projecting an $N = 2^k$ corner factorial onto the $k_{\text{active}}$ active axes collapses $2^k$ runs onto $2^{k_{\text{active}}}$ corners (each repeated $2^{k - k_{\text{active}}}$ times) and probes only two boundary values ( $0$ and $1$ ) per axis.
#
# **McKay, Beckman, and Conover (1979)** eliminated 1-D projective collapse via **Latin Hypercube Sampling (LHS)** — the continuous $k$ dimensional generalization of a Latin square (where every row and every column of a chessboard contains exactly one rook). Slice each input interval $[0, 1]$ into $n$ equal-width strata $[0, 1/n), [1/n, 2/n), \dots, [(n-1)/n, 1]$. Draw $k$ independent random permutations $\pi_1, \dots, \pi_k$ of the stratum indices $\{0, 1, \dots, n - 1\}$ and set
#
# $$
# x_{ij} = \frac{\pi_j(i) + u_{ij}}{n}, \qquad i = 1, \dots, n, \quad j = 1, \dots, k, \tag{18.1}
# $$
#
# where $u_{ij} \sim \mathcal{U}(0, 1)$ independently (random LHS) or $u_{ij} = \frac{1}{2}$ (centered/lattice LHS). By construction, projecting $\mathbf{X} \in [0, 1]^{n \times k}$ onto *any* single coordinate $j$ places one and only one run inside every $1/n$ bin ( $n$ distinct levels, zero duplicate projections).
#
# One-dimensional stratification alone, however, does not guarantee good 2-D or $k$ D geometry: if two random permutations happen to agree ( $\pi_1 = \pi_2$ ), all $n$ runs line up along the diagonal $x_{i1} = x_{i2}$, leaving two huge empty triangles off the diagonal. **Morris and Mitchell (1995)** optimize multi-dimensional spread *inside* the LHS class by maximizing the minimum pairwise Euclidean distance (**maximin LHS**) while auditing maximum pairwise column correlation:
#
# $$
# d_{\min}(\mathbf{X}) = \min_{1 \le a < b \le n} \lVert \mathbf{x}_a - \mathbf{x}_b \rVert_2, \qquad \rho_{\max}(\mathbf{X}) = \max_{1 \le j < l \le k} \lvert \operatorname{Corr}(\mathbf{X}_{:, j}, \mathbf{X}_{:, l}) \rvert. \tag{18.2}
# $$
#
# Crucially, swapping two entries $x_{a j} \leftrightarrow x_{b j}$ within a single column $j$ leaves the set of occupied 1-D strata in column $j$ unchanged (preserving exact LHS stratification) while iteratively pushing nearby points apart to enlarge $d_{\min}(\mathbf{X})$.
#
# ### Low-Discrepancy Quasi-Random Sequences: Halton and Sobol (with a 4-Point Bitwise XOR Walkthrough)
#
# An LHS design is locked to its pre-chosen run count $n$: if $n = 30$ runs are not accurate enough and you want to add $10$ more runs, $40$ points no longer sit one-per-bin inside $1/40$ strata. **Quasi-Monte Carlo (QMC) low-discrepancy sequences** solve progressive sampling by generating deterministic points $\mathbf{x} _0, \mathbf{x} _1, \mathbf{x} _2, \dots$ one by one so each new point lands in the largest remaining gap of all previous points:
#
# 1. **Van der Corput and Halton (1960) radical-inverse sequences:** Write integer index $i \ge 0$ in base $b \ge 2$ as $i = \sum_{r=0}^L d_r(i) b^r$ with digits $d_r(i) \in \{0, \dots, b - 1\}$, and reflect those digits across the radix point (`decimal` point in base $b$ ). Pairing the first $k$ prime bases $(p_1, \dots, p_k) = (2, 3, 5, 7, 11, \dots)$ forms the $k$ dimensional Halton sequence:
#
# $$
# \phi_b(i) = \sum_{r=0}^L d_r(i) b^{-(r + 1)}, \qquad \mathbf{x}_i^{\text{Halton}} = \left( \phi_{p_1}(i), \phi_{p_2}(i), \dots, \phi_{p_k}(i) \right). \tag{18.3}
# $$
#
# 2. Sobol (1967) and Joe–Kuo $\mathrm{GF}(2)$ direction-number nets: Why not use Halton in $k = 15$ dimensions? Because the 15th prime is $p_{15} = 47$, so for the first $47$ runs $\phi_{47}(i) = i / 47$ crawls monotonically from $0$ to $46/47$ in lockstep with $\phi_{43}(i) = i / 43$, creating severe diagonal striping (Exercise 2). **Sobol sequences** avoid large primes completely by keeping *every* coordinate in base $b = 2$, scrambling each coordinate differently via binary *direction numbers* $v_{j, 1}, v_{j, 2}, \dots$ generated from a primitive polynomial over the two-element field $\mathrm{GF}(2)$ (where addition is bitwise exclusive-OR, `XOR` $\oplus$: $0 \oplus 0 = 0$, $1 \oplus 0 = 1$, $0 \oplus 1 = 1$, $1 \oplus 1 = 0$, i.e. binary addition without carry). Using Antonov–Saleev *Gray-code ordering*, stepping from point $i - 1$ to point $i$ flips only a single direction vector $\mathbf{v}_{c(i - 1)}$, where $c(i - 1)$ is the 1-based position of the rightmost zero bit of integer $i - 1$:
#
# $$
# \mathbf{x}_0 = \mathbf{0}, \qquad \mathbf{q}_i = \mathbf{q}_{i-1} \oplus \mathbf{v}_{c(i - 1)}, \qquad \mathbf{x}_i^{\text{Sobol}} = 2^{-B} \mathbf{q}_i \quad (B = 30\text{ bits}). \tag{18.4}
# $$
#
# **Concrete 4-point hand walkthrough of Eq. (18.4) in 2-D (zero computer-science background required):**
# To see how bitwise `XOR` ( $\oplus$ ) teleports consecutive Sobol points across opposite quadrants of $[0, 1]^2$, write two-bit binary fractions $0.b_1 b_2 = \frac{b_1}{2} + \frac{b_2}{4}$ (`0.00_2 = 0`, `0.01_2 = 1/4`, `0.10_2 = 1/2`, `0.11_2 = 3/4`). Coordinate $x_1$ uses standard van der Corput direction numbers $v_{1, 1} = 0.10_2$ ( $1/2$ ) and $v_{1, 2} = 0.01_2$ ( $1/4$ ); coordinate $x_2$ (driven by primitive polynomial $z + 1$ ) uses $v_{2, 1} = 0.10_2$ ( $1/2$ ) and $v_{2, 2} = 0.11_2$ ( $3/4$ ). Now trace $i = 0, 1, 2, 3$ bit by bit:
#
# | Point $i$ | Prior index $i - 1$ in binary | Rightmost zero bit $c(i - 1)$ | Direction vector $\mathbf{v}_c$ XORed | Binary update $\mathbf{x} _{i-1} \oplus \mathbf{v} _c$ | Decimal $(x_1, x_2)$ & Quadrant |
# | :---: | :---: | :---: | :---: | :---: | :--- |
# | $i = 0$ | — | — | Start at origin | $(0.00_2,   0.00_2)$ | $(0.00, 0.00)$ — Lower-Left |
# | $i = 1$ | $0 = \dots 0\mathbf{0}_2$ | Bit $1$ | $\mathbf{v} _1 = (0.10_2,   0.10_2)$ | $(0.00 \oplus 0.10,   0.00 \oplus 0.10) = (0.10_2,   0.10_2)$ | $(0.50, 0.50)$ — Upper-Right |
# | $i = 2$ | $1 = \dots \mathbf{0}1_2$ | Bit $2$ | $\mathbf{v} _2 = (0.01_2,   0.11_2)$ | $(0.10 \oplus 0.01,   0.10 \oplus 0.11) = (0.11_2,   0.01_2)$ | $(0.75, 0.25)$ — Lower-Right |
# | $i = 3$ | $2 = \dots 1\mathbf{0}_2$ | Bit $1$ | $\mathbf{v} _1 = (0.10_2,   0.10_2)$ | $(0.11 \oplus 0.10,   0.01 \oplus 0.10) = (0.01_2,   0.11_2)$ | $(0.25, 0.75)$ — Upper-Left |
#
# Look at what those three single-XOR operations just achieved at dyadic budget $N = 2^2 = 4$:
#
# - Every one of the four $2 \times 2$ quadrants $[0, \frac{1}{2})^2$, $[\frac{1}{2}, 1) \times [0, \frac{1}{2})$, $[0, \frac{1}{2}) \times [\frac{1}{2}, 1)$, and $[\frac{1}{2}, 1)^2$ contains **exactly 1 point**.
# - Projecting onto $x_1$ gives $\{0, 1/4, 1/2, 3/4\}$ (one point in every $1/4$ strip), and projecting onto $x_2$ *also* gives $\{0, 1/4, 1/2, 3/4\}$ (one point in every $1/4$ strip), without placing points on the diagonal $x_2 = x_1$.
#
# Extending to $N = 2^m$ ( $8, 16, 32, 64, \dots$ ) subdivides every elementary dyadic box of volume $2^{-m}$ recursively with exact uniform point counts — which is why Sobol sequences are called digital $(t, m, k)$ nets in base $2$.
#
# ### Visual Picture of Star Discrepancy, Koksma–Hlawka Bound, and Warnock's Exact $L_2^{\ast}$ Formula
#
# How do we assign a single objective score to how evenly an arbitrary point set $\mathbf{X} = \{\mathbf{x} _1, \dots, \mathbf{x} _n\} \subset [0, 1]^k$ fills the unit cube?
#
# **Anchored-rectangle intuition in 2-D:** Picture pinning the lower-left corner of a test rectangle at the origin $(0, 0)$ and dragging its upper-right corner $\mathbf{u} = (u_1, u_2)$ anywhere inside $[0, 1]^2$. That anchored rectangle $[\mathbf{0}, \mathbf{u}) = [0, u_1) \times [0, u_2)$ occupies a fraction $u_1 u_2$ of the unit square's total area. If our $n$ design points fill $[0, 1]^2$ evenly, the empirical fraction of design points landing inside the box should nearly equal its area:
#
# $$
# \Delta(\mathbf{u}) = \underbrace{\frac{1}{n}\sum_{i=1}^n \mathbb{I}(\mathbf{x}_i \in [\mathbf{0}, \mathbf{u}))}_{\text{fraction of runs inside box}} - \underbrace{\prod_{j=1}^k u_j}_{\text{true box volume}}.
# $$
#
# Where points clump together, $\Delta(\mathbf{u}) > 0$; where big voids sit empty, $\Delta(\mathbf{u}) < 0$. Taking the worst-case anchored box $\sup_{\mathbf{u} \in [0, 1]^k} \lvert \Delta(\mathbf{u}) \rvert$ defines the $L_{\infty}$ star discrepancy $D_{\infty}^{\ast}(\mathbf{X})$, which directly bounds numerical integration error for any smooth integrand $f$ (specifically, functions of bounded Hardy–Krause total variation $V_{\text{HK}}(f)$ ) via the **Koksma–Hlawka inequality**:
#
# $$
# \left\lvert \frac{1}{n}\sum_{i=1}^n f(\mathbf{x}_i) - \int_{[0, 1]^k} f(\mathbf{x})  \mathrm{d}\mathbf{x} \right\rvert \le V_{\text{HK}}(f) D_{\infty}^{\ast}(\mathbf{X}), \tag{18.5}
# $$
#
# explaining why independent Monte Carlo averages converge slowly at $\mathcal{O}(n^{-1/2})$ whereas Halton and Sobol nets achieve $D^{\ast} = \mathcal{O}((\ln n)^k / n) \approx \mathcal{O}(n^{-1})$.
#
# Searching over all corners $\mathbf{u}$ to compute $D_{\infty}^{\ast}$ is NP-hard in high dimension, whereas averaging the squared box error $\Delta(\mathbf{u})^2$ over *every* corner $\mathbf{u} \in [0, 1]^k$ — the root-mean-square Warnock (1972) $L_2^{\ast}$ star discrepancy $D_2^{\ast}(\mathbf{X}) = \left(\int_{[0, 1]^k} \Delta(\mathbf{u})^2  \mathrm{d}\mathbf{u}\right)^{1/2}$ — integrates out $\mathbf{u}$ analytically in closed $\mathcal{O}(n^2 k)$ form (using $\int_0^1 u_j^2 \mathrm{d}u_j = 1/3$, $\int_{x_{ij}}^1 u_j \mathrm{d}u_j = \frac{1}{2}(1 - x_{ij}^2)$, and $\int_{\max(x_{ij}, x_{lj})}^1 1 \mathrm{d}u_j = 1 - \max(x_{ij}, x_{lj})$ ):
#
# $$
# \left(D_2^{\ast}(\mathbf{X})\right)^2 = 3^{-k} - \frac{2^{1 - k}}{n}\sum_{i=1}^n \prod_{j=1}^k \left(1 - x_{ij}^2\right) + \frac{1}{n^2}\sum_{i=1}^n \sum_{l=1}^n \prod_{j=1}^k \left(1 - \max(x_{ij}, x_{lj})\right). \tag{18.6}
# $$
#
# ### Morris Global Screening, RBF Gaussian-Process Surrogates, and Dubrule's LOO Shortcut
#
# When a simulator has $k = 5\text{--}30$ candidate inputs, fitting a flexible surrogate blindly over all $k$ dimensions wastes runs on inactive parameters. **Morris (1991) elementary-effects screening** walks $r$ short randomized one-factor-at-a-time trajectories through $[0, 1]^k$ (costing $r(k + 1)$ fast solves) to compute local finite differences $\mathrm{EE} _j^{(m)} = \frac{f(\mathbf{x}^{(m)} + \Delta \mathbf{e} _j) - f(\mathbf{x}^{(m)})}{\Delta}$ across widely separated baseline points $\mathbf{x}^{(m)}$, summarizing each input $j$ by two numbers (Campolongo et al. 2007):
#
# $$
# \mu_j^{\ast} = \frac{1}{r}\sum_{m=1}^r \left\lvert \mathrm{EE}_j^{(m)} \right\rvert, \qquad \sigma_j = \sqrt{\frac{1}{r - 1}\sum_{m=1}^r \left(\mathrm{EE}_j^{(m)} - \bar{\mathrm{EE}}_j\right)^2}. \tag{18.7}
# $$
#
# Taking the absolute value in $\mu_j^{\ast}$ prevents positive and negative slopes on opposite sides of a U-shaped bowl from cancelling to zero: $\mu_j^{\ast} = 0$ certifies a **strictly inert input**, large $\mu_j^{\ast}$ with $\sigma_j = 0$ certifies a *purely linear additive input*, and large $\sigma_j > 0$ signals *nonlinear curvature or multi-input interactions*.
#
# Once inert inputs are pruned, how do we build and validate a smooth metamodel on $n = 30$ deterministic runs? Polynomials of degree $2$ are rigid globally and consume $\binom{k+2}{2}$ parameters ( $21$ terms for $k = 5$ ). A **constant-mean squared-exponential (radial basis function, RBF) Gaussian-process surrogate** (Sacks et al. 1989; Santner et al. 2018) instead predicts any untried state $\mathbf{x}_{\ast}$ as a smooth distance-weighted blend of the $n$ observed simulator runs:
#
# $$
# \hat{f}(\mathbf{x}_{\ast}) = \hat{\mu}_{\text{GLS}} + \sum_{i=1}^n \alpha_i \exp\left(-\frac{\lVert \mathbf{x}_{\ast} - \mathbf{x}_i \rVert_2^2}{2\ell^2}\right), \qquad K_{ab} = \exp\left(-\frac{\lVert \mathbf{x}_a - \mathbf{x}_b \rVert_2^2}{2\ell^2}\right) + \eta\delta_{ab}, \tag{18.8}
# $$
#
# where $\ell > 0$ is the correlation **length scale** (how far across $[0, 1]^k$ smoothness persists), $\eta \approx 10^{-4}$ is a tiny diagonal *nugget* stabilizing matrix inversion $\mathbf{K}^{-1}$, $\hat{\mu}_{\text{GLS}} = \frac{\mathbf{1}^{\top}\mathbf{K}^{-1}\mathbf{y}}{\mathbf{1}^{\top}\mathbf{K}^{-1}\mathbf{1}}$ is the generalized-least-squares baseline mean, and $\boldsymbol{\alpha} = \mathbf{K}^{-1}(\mathbf{y} - \hat{\mu}_{\text{GLS}}\mathbf{1})$ are the dual interpolation weights.
#
# Because an interpolator passes essentially right through every training point ( $R_{\text{train}}^2 \approx 1.0000$ even on nonsense models), deterministic surrogates must **never** be judged by in-sample $R^2$ or OLS p-values. Instead, we hold out one run at a time and compute *leave-one-out root-mean-square error* $\text{LOO-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n e_{(-i)}^2}$, where $e_{(-i)} = y_i - \hat{f} _{(-i)}(\mathbf{x} _i)$. Just as Chapter 07 used Allen's PRESS shortcut $e_{(-i)}^{\text{OLS}} = e_i / (1 - h_{ii})$ to avoid refitting OLS $n$ times, *Dubrule's (1983) partitioned-inverse identity* gives all $n$ exact GP leave-one-out errors from the *single* full-data inverse $\mathbf{K}^{-1}$:
#
# $$
# e_{(-i)}^{\text{GP}} = y_i - \hat{f}_{(-i)}(\mathbf{x}_i) = \frac{\alpha_i}{(\mathbf{K}^{-1})_{ii}}. \tag{18.9}
# $$
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $n, k$ | Number of simulator evaluations and number of input variables | Dimensionless integers, $n \ge 1, k \ge 1$ |
# | $\mathbf{X} = [x_{ij}]$ | Scaled computer-experiment design matrix in unit hypercube | Dimensionless, $x_{ij} \in [0, 1]$ |
# | $d_{\min}(\mathbf{X})$ | Minimum pairwise Euclidean distance between design points | Unit-cube length, $d_{\min} \ge 0$ |
# | $D_2^{\ast}(\mathbf{X})$ | Warnock root-mean-square $L_2^{\ast}$ star discrepancy | Dimensionless volume error in $(0, 1)$ |
# | $\phi_b(i)$ | Base $b$ van der Corput radical-inverse value at index $i$ | Dimensionless in $[0, 1)$ |
# | $\mu_j^{\ast}, \sigma_j$ | Morris mean absolute elementary effect and elementary-effect SD | Response units per unit $x_j$ |
# | $\ell, \eta$ | Gaussian-process correlation length scale and diagonal nugget | Unit-cube length $\ell > 0$; dimensionless $\eta > 0$ |
# | $\text{LOO-RMSE}$ | Leave-one-out cross-validated surrogate root-mean-square error | Simulator response units |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Let us verify radical-inverse digit reflection and Warnock's $L_2^{\ast}$ formula by hand:
#
# 1. Halton points in $k = 2$ (bases $p_1 = 2, p_2 = 3$ ) for $i = 0, 1, 2, 3, 6$:
#    - $i = 0$: $(0_2, 0_3) \mapsto (0.0_2, 0.0_3) = (0, 0)$.
#    - $i = 1$: $(1_2, 1_3) \mapsto (0.1_2, 0.1_3) = (1/2, 1/3) = (0.5000, 0.3333)$.
#    - $i = 2$: $(10_2, 2_3) \mapsto (0.01_2, 0.2_3) = (1/4, 2/3) = (0.2500, 0.6667)$.
#    - $i = 3$: $(11_2, 10_3) \mapsto (0.11_2, 0.01_3) = (3/4, 1/9) = (0.7500, 0.1111)$.
#    - $i = 6$: $6 = 110_2 = 20_3 \mapsto (0.011_2, 0.02_3) = (1/4 + 1/8,   2/9) = (0.3750, 0.2222)$.
# 2. Warnock $L_2^{\ast}$ discrepancy for 1-D centered 2-point LHS $\mathbf{X} = \{1/4, 3/4\}$ ( $n = 2, k = 1$ ):
#    By Eq. (18.6), $3^{-1} = 1/3$; the second term is $\frac{2^0}{2}[(1 - 1/16) + (1 - 9/16)] = \frac{1}{2}[\frac{15}{16} + \frac{7}{16}] = \frac{11}{16}$; the pairwise sum over $(i, l) \in \{1, 2\}^2$ gives $(1 - 1/4) + 2(1 - 3/4) + (1 - 3/4) = \frac{3}{4} + \frac{2}{4} + \frac{1}{4} = \frac{6}{4} = \frac{3}{2}$, which divided by $n^2 = 4$ gives $\frac{6}{16}$. Summing yields $(D_2^{\ast})^2 = \frac{1}{3} - \frac{11}{16} + \frac{6}{16} = \frac{1}{3} - \frac{5}{16} = \frac{1}{48}$, so $D_2^{\ast} = 1 / \sqrt{48} \approx 0.1443376$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We implement Warnock's $L_2^{\ast}$ discrepancy, radical-inverse Halton generation, our 4-point bitwise-XOR Sobol check, and Dubrule's exact leave-one-out RBF Gaussian-process evaluator directly in NumPy, verifying every design primitive against `engdoe.spacefilling`.
#
# > **Numerical Watch-Outs:**
# > - Boundary origin $\mathbf{x}_0 = \mathbf{0}$ in raw Halton and Sobol sequences: Standard unshifted Halton and Sobol sequences begin at $i = 0 \implies \mathbf{x}_0 = (0, \dots, 0)$, which crashes physical solvers if $0$ represents zero Reynolds number, zero flow rate, or zero wall thickness. Always map $[0, 1]^k$ to strictly positive physical intervals `[lo, hi]` via `sf.scale(X, bounds)`, drop $i = 0$, or apply a Cranley–Patterson random shift `(X + u) % 1.0`.
# > - **Non-dyadic truncation of Sobol nets:** Stopping a Sobol sequence at $n = 30$ or $n = 50$ leaves partial binary sub-boxes imbalanced; whenever cluster budgets allow flexible sizing, choose dyadic powers $N = 2^m \in \{16, 32, 64, 128\}$.
# > - High-dimensional Halton prime correlations ( $k \ge 10$ ): Consecutive large prime bases such as $29$ and $31$ (or $41$ and $43$ in $k = 14$ ) step linearly through $i / 29$ and $i / 31$ for $i < 29$, producing near-perfect diagonal collinearity $\rho > 0.99$ until $n \gg 900$. Prefer `sf.maximin_lhs` or `sf.sobol` once $k > 6$.

# %%
from engdoe import datasets, factorial as fa, linmod, models, spacefilling as sf


def warnock_l2_star_scratch(X):
    """Warnock (1972) exact analytical L2-star discrepancy Eq. (18.6)."""
    X = np.atleast_2d(np.asarray(X, float))
    n, k = X.shape
    term1 = 3.0 ** (-k)
    term2 = (2.0 ** (1 - k) / n) * float(np.sum(np.prod(1.0 - X * X, axis=1)))
    pair_prod = np.prod(1.0 - np.maximum(X[:, None, :], X[None, :, :]), axis=2)
    term3 = float(np.sum(pair_prod)) / (n * n)
    return float(np.sqrt(max(0.0, term1 - term2 + term3)))


def vdc_scratch(n, base):
    """Base-b van der Corput radical-inverse sequence Eq. (18.3)."""
    out = np.zeros(n)
    for i in range(1, n):
        val, weight, m = 0.0, 1.0 / base, i
        while m > 0:
            val += (m % base) * weight
            m //= base
            weight /= base
        out[i] = val
    return out


def gp_rbf_loo_rmse(X, y, length_scale=0.55, nugget=1e-4):
    """Closed-form leave-one-out predictions for a constant-mean Gaussian-process / RBF surrogate."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    sq_dist = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    K = np.exp(-0.5 * sq_dist / (length_scale**2)) + nugget * np.eye(len(X))
    K_inv = np.linalg.inv(K)
    # Center around GLS constant mean mu_hat = (1^T K^-1 y) / (1^T K^-1 1)
    ones = np.ones(len(X))
    mu_gls = float((ones @ K_inv @ y) / (ones @ K_inv @ ones))
    alpha = K_inv @ (y - mu_gls)
    # Exact Dubrule (1983) LOO residual identity Eq. (18.9): e_(-i) = alpha_i / (K^-1)_ii
    loo_err = alpha / np.diag(K_inv)
    return float(np.sqrt(np.mean(loo_err**2))), y - loo_err


# Verify hand arithmetic and scratch implementations against engdoe.spacefilling
assert np.isclose(warnock_l2_star_scratch([[0.25], [0.75]]), 1.0 / np.sqrt(48.0), atol=1e-14)
assert np.isclose(
    warnock_l2_star_scratch([[0.25], [0.75]]),
    sf.l2_star_discrepancy([[0.25], [0.75]]),
    atol=1e-14,
), "Hand-checked 1/sqrt(48) discrepancy must match sf.l2_star_discrepancy"

H7_sc = np.column_stack([vdc_scratch(7, 2), vdc_scratch(7, 3)])
assert np.allclose(H7_sc[6], [0.375, 2.0 / 9.0], atol=1e-14), "Hand-checked i=6 Halton point must equal (3/8, 2/9)"
assert np.allclose(H7_sc, sf.halton(7, 2), atol=1e-14), "Scratch Halton must match sf.halton"

# Verify our 4-point bitwise-XOR Sobol hand table against sf.sobol(4, 2)
S4_hand = np.array([[0.0, 0.0], [0.5, 0.5], [0.75, 0.25], [0.25, 0.75]])
assert np.allclose(sf.sobol(4, 2), S4_hand, atol=1e-14), "First 4 2-D Sobol points must match bitwise-XOR hand table"

S32 = sf.sobol(32, 4)
assert np.isclose(warnock_l2_star_scratch(S32), sf.l2_star_discrepancy(S32), atol=1e-14)
# Check dyadic 1-D net balance at N = 32: every interval [m/32, (m+1)/32) for m=0..31 contains exactly 1 Sobol point
for col_j in range(4):
    bins_32 = np.floor(S32[:, col_j] * 32.0).astype(int)
    assert sorted(bins_32.tolist()) == list(range(32)), f"Sobol N=32 column {col_j} must hit all 32 dyadic strata"

print(f"Verified 1-D centered 2-point L2* = {1 / np.sqrt(48):.6f}, Halton(i=6) = {H7_sc[6].round(4).tolist()}, 4-pt XOR Sobol, and 32-stratum dyadic balance.")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Comparing Space-Filling Criteria and Surrogates on the 5-D Simulator (`simulator_lhs.csv`)
#
# First, we benchmark six $n = 32$ run designs in $[0, 1]^2$ across all three geometric metrics (`sf.min_distance`, `sf.l2_star_discrepancy`, and `sf.max_correlation`), including the 2-D projection of a 32-run $2^5$ corner factorial scaled to $[0.05, 0.95]^5$. Next, we run Morris elementary-effects global sensitivity screening on `models.simulator_5d` and compare the 21-term quadratic polynomial surrogate, the unpruned 5-D Gaussian-process surrogate, and the pruned 4-D active-subspace Gaussian-process surrogate on the 30-run `simulator_lhs.csv` benchmark dataset.

# %%
n_bench = 32
X_proj25 = (fa.full_factorial(5)[:, :2] + 1.0) * 0.45 + 0.05  # 32 runs projected onto (x1, x2) -> only 4 distinct points
bench_designs = {
    "2^5 corners projected (2-D)": X_proj25,
    "Uniform random": R(18).random((n_bench, 2)),
    "Random LHS": sf.latin_hypercube(n_bench, 2, R(19)),
    "Maximin LHS (3000 swaps)": sf.maximin_lhs(n_bench, 2, R(20), n_iter=3000),
    "Halton (bases 2, 3)": sf.halton(n_bench, 2),
    "Sobol (dyadic N = 32)": sf.sobol(n_bench, 2),
}

print("Space-filling metrics for n = 32 runs projected onto [0, 1]^2:")
table(
    [
        (nm, len(np.unique(np.round(Xd, 8), axis=0)), sf.min_distance(Xd), sf.l2_star_discrepancy(Xd), sf.max_correlation(Xd))
        for nm, Xd in bench_designs.items()
    ],
    ["design", "unique 2-D pts", "min distance d_min", "L2* discrepancy", "max |corr|"],
    "%.4f",
)

# Morris elementary-effects screening on models.simulator_5d (r = 16 trajectories x 6 solves = 96 fast evaluations)
rng_morris = R(2026)
r_traj, delta_m = 16, 0.25
ee_mat = np.empty((r_traj, 5))
grid_base = np.linspace(0.0, 0.75, 4)
for m_i in range(r_traj):
    x_curr = rng_morris.choice(grid_base, size=5)
    y_curr = models.simulator_5d(x_curr)
    for j in rng_morris.permutation(5):
        x_next = x_curr.copy()
        x_next[j] += delta_m
        y_next = models.simulator_5d(x_next)
        ee_mat[m_i, j] = (y_next - y_curr) / delta_m
        x_curr, y_curr = x_next, y_next

mu_star = np.mean(np.abs(ee_mat), axis=0)
sigma_ee = np.std(ee_mat, axis=0, ddof=1)
assert mu_star[4] == 0.0 and sigma_ee[4] == 0.0, "Morris screening must identify x5 as identically inert"
assert sigma_ee[3] < 1e-12 and np.isclose(mu_star[3], 5.0, atol=1e-12), "x4 has pure constant linear slope +5.0"

# Surrogate comparison on the 30-run simulator_lhs.csv dataset
sim_df = pd.read_csv(datasets.path("simulator_lhs.csv"), comment="#")
X_sim = sim_df[["x1", "x2", "x3", "x4", "x5"]].to_numpy(float)
y_sim = sim_df["y"].to_numpy(float)

terms_q5 = linmod.polynomial_terms(5, 2)
M_q5 = linmod.polynomial_matrix(X_sim, terms_q5)
fit_q5 = linmod.fit(M_q5, y_sim, [linmod.term_name(t, ["x1", "x2", "x3", "x4", "x5"]) for t in terms_q5])
loo_quad_rmse = float(np.sqrt(fit_q5["press"] / len(y_sim)))
y_loo_quad = y_sim - fit_q5["resid"] / (1.0 - fit_q5["hat"])

# Tune GP length scale over 4 active inputs (x1..x4) vs all 5 inputs by LOO-RMSE
best_ls_5d = min(np.linspace(0.25, 1.0, 31), key=lambda ls: gp_rbf_loo_rmse(X_sim, y_sim, ls)[0])
loo_gp5_rmse, y_loo_gp5 = gp_rbf_loo_rmse(X_sim, y_sim, best_ls_5d)
best_ls_4d = min(np.linspace(0.25, 1.0, 31), key=lambda ls: gp_rbf_loo_rmse(X_sim[:, :4], y_sim, ls)[0])
loo_gp4_rmse, y_loo_gp4 = gp_rbf_loo_rmse(X_sim[:, :4], y_sim, best_ls_4d)

assert loo_gp4_rmse < 0.55 * loo_quad_rmse, "4-D active-subspace GP surrogate must cut quadratic LOO-RMSE by >45%"

print("\nMorris global sensitivity screening (96 trajectory evaluations on models.simulator_5d):")
table(
    [(f"x{j + 1}", mu_star[j], sigma_ee[j], ["nonlinear x1*x2", "nonlinear x1*x2", "quadratic (x3-0.5)^2", "pure linear 5*x4", "strictly inert"][j]) for j in range(5)],
    ["input", "mu* (mean |EE|)", "sigma_EE", "diagnosed role"],
    "%.3f",
)
print(
    f"\n30-run simulator_lhs.csv LOO-RMSE: 21-term quadratic = {loo_quad_rmse:.3f}, "
    f"5-D GP = {loo_gp5_rmse:.3f}, pruned 4-D GP (dropping inert x5) = {loo_gp4_rmse:.3f}"
)

# %% [markdown]
# ### Step-by-Step Walkthrough of the Geometry, Screening, and Surrogate Results
#
# 1. **Reading the 32-run 2-D geometry table:**
#    - The projected $2^5$ corner factorial collapses 32 five-dimensional runs onto just $4$ unique 2-D points ( $d_{\min} = 0.0000$, massive $L_2^{\ast} = 0.1920$ ).
#    - Pure uniform random sampling (`Uniform random`) produces $32$ unique points, yet random clumping places two runs almost on top of each other ( $d_{\min} = 0.0077$ ) and leaves $L_2^{\ast} = 0.0496$ nearly double that of structured designs.
#    - Single-draw `Random LHS` immediately lifts $d_{\min}$ eightfold to $0.0638$ and cuts $L_2^{\ast}$ to $0.0292$; running `Maximin LHS (3000 swaps)` pushes minimum pairwise separation up to $d_{\min} = 0.0988$ ( $\approx 0.10$ ) while lowering $L_2^{\ast}$ to $0.0255$. Meanwhile, dyadic `Sobol (N = 32)` achieves the lowest discrepancy ( $L_2^{\ast} = 0.0240$ ) and near-zero column correlation ( $\lvert\rho\rvert = 0.0147$ ) while retaining $d_{\min} = 0.0884$.
# 2. Two-stage surrogate accuracy jump ( $2.56 \to 2.01 \to 1.18$ ) on `simulator_lhs.csv`:
#    - Stage A — Polynomial vs. smooth RBF kernel ( $2.559 \to 2.012$ ): Fitting all $21$ second-order monomials in 5 variables to $n = 30$ runs leaves only $30 - 21 = 9$ degrees of freedom, spends $6$ parameters fitting noise-like curvature along inert $x_5$, and suffers $\text{LOO-RMSE} = 2.559$ (`2.56`) because a parabola cannot track the non-polynomial ridge $10\sin(\pi x_1 x_2)$. Switching to an isotropic 5-D RBF Gaussian process drops $\text{LOO-RMSE}$ to $2.012$ (`2.01`).
#    - Stage B — Pruning inert $x_5$ via Morris screening ( $2.012 \to 1.176$ ): Why did dropping a single zero-effect column cut the GP's cross-validation error by another $41.5\%$, from **`2.01` down to `1.18` (`1.176`)**? Look inside the isotropic RBF kernel Eq. (18.8): $\lVert \mathbf{x} _a - \mathbf{x} _b \rVert_2^2 = \sum_{j=1}^4 (x_{aj} - x_{bj})^2 + (x_{a5} - x_{b5})^2$. Two runs that sit very close in the *true* active variables $(x_1, x_2, x_3, x_4)$ can sit $0.8$ units apart in the irrelevant fifth coordinate $x_5$, fooling the 5-D kernel into down-weighting a true physical neighbor. Screening out inert coordinates (or fitting coordinate-wise Automatic Relevance Determination length scales $\ell_1, \dots, \ell_k$ ) is therefore essential before isotropic GP interpolation.
#
# ### Publication Visuals: Space-Filling Geometries, Discrepancy Scaling, Screening, and Surrogates

# %%
# Figure 1: 2x2 grid (ncols = 2) comparing design geometries, progressive Sobol nesting, and log-log L2* scaling
fig, axes = figure(2, 2, width=8.2, height=7.4)


def style_unit_square_with_header(ax):
    """Draw explicit [0, 1]^2 dotted boundary and reserve y in (1.02, 1.24) above the unit square for a framed legend."""
    ax.plot([0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0], ":", color=COLORS["muted"], lw=0.85, zorder=2)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.25)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Normalized input $x_1$")
    ax.set_ylabel("Normalized input $x_2$")


# Panel (a): Uniform random vs Projected 2^5 factorial collapse
ax_a = axes[0, 0]
style_unit_square_with_header(ax_a)
X_rand32 = bench_designs["Uniform random"]
ax_a.scatter(X_rand32[:, 0], X_rand32[:, 1], s=32, color=COLORS["coral"], edgecolors=COLORS["ink"], lw=0.6, zorder=4, label="Uniform random (32)")
ax_a.scatter(
    X_proj25[:, 0],
    X_proj25[:, 1],
    s=92,
    marker="s",
    facecolors="none",
    edgecolors=COLORS["indigo"],
    lw=1.8,
    zorder=5,
    label="$2^5$ projected (4 unique)",
)
ax_a.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95, edgecolor=COLORS["muted"])
panel_label(ax_a, "(a)", "Random clumping & factorial collapse")

# Panel (b): Maximin LHS (n = 32) showing 1/32 strata and maximized minimum separation
ax_b = axes[0, 1]
style_unit_square_with_header(ax_b)
X_mm32 = bench_designs["Maximin LHS (3000 swaps)"]
for edge in np.linspace(0.0, 1.0, 9):
    ax_b.plot([0.0, 1.0], [edge, edge], ":", color=COLORS["muted"], lw=0.45, alpha=0.45, zorder=1)
    ax_b.plot([edge, edge], [0.0, 1.0], ":", color=COLORS["muted"], lw=0.45, alpha=0.45, zorder=1)
ax_b.scatter(
    X_mm32[:, 0],
    X_mm32[:, 1],
    s=34,
    color=COLORS["cobalt"],
    edgecolors="white",
    lw=0.5,
    zorder=4,
    label=f"Maximin LHS ($d_{{\\min}}={sf.min_distance(X_mm32):.2f}$)",
)
ax_b.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor=COLORS["muted"])
panel_label(ax_b, "(b)", "Maximin LHS (exact 1-D stratification)")

# Panel (c): Progressive dyadic Sobol sequence (first 16, next 16 -> 32, next 32 -> 64)
ax_c = axes[1, 0]
style_unit_square_with_header(ax_c)
S64 = sf.sobol(64, 2)
for edge in (0.25, 0.50, 0.75):
    ax_c.plot([0.0, 1.0], [edge, edge], "--", color=COLORS["muted"], lw=0.55, alpha=0.55, zorder=1)
    ax_c.plot([edge, edge], [0.0, 1.0], "--", color=COLORS["muted"], lw=0.55, alpha=0.55, zorder=1)
ax_c.scatter(S64[32:64, 0], S64[32:64, 1], s=24, marker="^", color=COLORS["sky"], edgecolors=COLORS["cerulean"], lw=0.6, zorder=3, label="33-64 (+32)")
ax_c.scatter(S64[16:32, 0], S64[16:32, 1], s=32, marker="s", color=COLORS["coral"], edgecolors=COLORS["ink"], lw=0.5, zorder=4, label="17-32 (+16)")
ax_c.scatter(S64[:16, 0], S64[:16, 1], s=42, marker="o", color=COLORS["indigo"], edgecolors="white", lw=0.5, zorder=5, label="1-16 (init)")
ax_c.legend(
    loc="upper center",
    ncol=3,
    fontsize=6.7,
    columnspacing=0.8,
    handletextpad=0.3,
    frameon=True,
    facecolor="white",
    framealpha=0.95,
    edgecolor=COLORS["muted"],
)
panel_label(ax_c, "(c)", "Progressive dyadic Sobol nesting")

# Panel (d): Log-log Warnock L2* discrepancy convergence in k = 3 dimensions across dyadic N = 8..512
ax_d = axes[1, 1]
ns_dyadic = np.array([8, 16, 32, 64, 128, 256, 512])
d_rand = [np.mean([sf.l2_star_discrepancy(R(100 + s_).random((int(nv), 3))) for s_ in range(8)]) for nv in ns_dyadic]
d_lhs = [np.mean([sf.l2_star_discrepancy(sf.latin_hypercube(int(nv), 3, R(200 + s_))) for s_ in range(8)]) for nv in ns_dyadic]
d_halt = [sf.l2_star_discrepancy(sf.halton(int(nv), 3)) for nv in ns_dyadic]
d_sob = [sf.l2_star_discrepancy(sf.sobol(int(nv), 3)) for nv in ns_dyadic]

ax_d.loglog(ns_dyadic, d_rand, "o--", color=COLORS["coral"], lw=1.5, label="Uniform random")
ax_d.loglog(ns_dyadic, d_lhs, "s-", color=COLORS["cerulean"], lw=1.6, label="Random LHS")
ax_d.loglog(ns_dyadic, d_halt, "^-", color=COLORS["plum"], lw=1.6, label="Halton ($k=3$)")
ax_d.loglog(ns_dyadic, d_sob, "D-", color=COLORS["indigo"], lw=1.8, label="Sobol ($k=3$)")
slope_triangle(ax_d, x0=40.0, y0=0.075, slope=-0.5, width_decades=0.45, label="$-1/2$", above=True)
slope_triangle(ax_d, x0=45.0, y0=0.017, slope=-1.0, width_decades=0.45, label="$-1$", above=False)
ax_d.set_xlabel("Number of simulator runs $n$ (log scale)")
ax_d.set_ylabel("Warnock $L_2^{\\ast}$ discrepancy (log scale)")
ax_d.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(ax_d, "(d)", "MC $n^{-1/2}$ vs QMC $n^{-1}$ discrepancy")

show_figure(fig, "ch18_space_filling_geometries_and_discrepancy")

# %%
# Figure 2: 1x2 paired visual — (a) Morris (mu*, sigma) screening plane; (b) LOO-CV parity comparison
fig, axes = figure(1, 2, width=8.4, height=3.7)

cols5 = palette(5)
offsets_txt = [(0.38, -0.55), (0.38, 0.35), (-1.25, -0.70), (-1.1, 0.50), (0.38, 0.45)]
for j in range(5):
    axes[0].scatter([mu_star[j]], [sigma_ee[j]], s=72, color=cols5[j], edgecolors=COLORS["ink"], lw=0.9, zorder=5)
    axes[0].annotate(
        f"$x_{j + 1}$",
        xy=(mu_star[j], sigma_ee[j]),
        xytext=(mu_star[j] + offsets_txt[j][0], sigma_ee[j] + offsets_txt[j][1]),
        fontsize=9.2,
        fontweight="bold",
        color=COLORS["ink"],
    )

axes[0].plot([0, 16.0], [0, 16.0], ":", color=COLORS["muted"], lw=0.9, label="$\\sigma_j = \\mu_j^{\\ast}$ (strong nonlinearity)")
axes[0].axhline(0.0, color=COLORS["muted"], ls="--", lw=0.8)
axes[0].set_xlim(-0.8, 16.5)
axes[0].set_ylim(-1.2, 16.2)
axes[0].set_xlabel("Morris overall importance $\\mu_j^{\\ast}$ (output units)")
axes[0].set_ylabel("Nonlinearity / interaction SD $\\sigma_j$ (output units)")
axes[0].legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[0], "(a)", "Morris global sensitivity screening")

# Panel (b): Leave-one-out cross-validated parity plot on the 30-run simulator_lhs.csv dataset
lims = [-0.4, 21.0]
axes[1].plot(lims, lims, "--", color=COLORS["ink"], lw=1.1, label="Exact parity ($\\hat{y}_{(-i)} = y_i$)")
axes[1].scatter(
    y_sim,
    y_loo_quad,
    s=38,
    marker="s",
    color=COLORS["coral"],
    edgecolors=COLORS["ink"],
    lw=0.6,
    alpha=0.85,
    label=f"5-D Quadratic (LOO = {loo_quad_rmse:.2f})",
)
axes[1].scatter(
    y_sim,
    y_loo_gp4,
    s=44,
    marker="o",
    color=COLORS["cobalt"],
    edgecolors="white",
    lw=0.6,
    zorder=5,
    label=f"4-D Pruned GP (LOO = {loo_gp4_rmse:.2f})",
)
axes[1].set_xlim(lims)
axes[1].set_ylim(lims)
axes[1].set_aspect("equal")
axes[1].set_xlabel("True deterministic simulator output $y_i$")
axes[1].set_ylabel("Leave-one-out prediction $\\hat{y}_{(-i)}(\\mathbf{x}_i)$")
axes[1].legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[1], "(b)", "30-run surrogate LOO cross-validation")

show_figure(fig, "ch18_simulator_screening_and_surrogates")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a–b) (Tier 1 exact point-set geometry):** Every scatter point inside the dotted $[0, 1]^2$ boundary is displayed without legend occlusion. Panel `(a)` contrasts two 32-run failure modes: uniform random sampling leaves wide unprobed voids alongside tight near-duplicate pairs ( $d_{\min} = 0.008$, `0.0077` in Cell 7), while projecting a 32-run $2^5$ corner factorial onto two active axes collapses all $32$ runs onto just $4$ corners ( $8$ fold overlap, $d_{\min} = 0.000$ ). Panel `(b)` shows how Morris–Mitchell pairwise column swaps inside random LHS lift minimum separation twelvefold to $d_{\min} = 0.099$ (`0.10` rounded) while preserving exact one-point-per $1/32$ bin stratification along both $x_1$ and $x_2$.
# - **Figure 1(c–d) (Tier 1 QMC nesting and asymptotic convergence):** Panel `(c)` illustrates progressive dyadic Sobol refinement: runs `1–16` (indigo circles) place exactly one run inside each of the $4 \times 4$ dashed elementary boxes, runs `17–32` (coral squares) bisect every box cleanly, and runs `33–64` (sky triangles) refine to $64$ strata without moving any earlier run. Panel `(d)` confirms the Koksma–Hlawka scaling gap in $k = 3$ dimensions: uniform random and unoptimized random LHS decay along the $-1/2$ slope triangle, whereas Halton and Sobol follow the quasi-Monte Carlo $-1$ power law.
# - **Figure 2(a) (Tier 1 deterministic sensitivity audit):** The Morris $(\mu_j^{\ast}, \sigma_j)$ plane diagnoses all five inputs of `models.simulator_5d` in $96$ fast evaluations: $x_5$ sits identically at $(0, 0)$ (strictly inert); $x_4$ sits on the horizontal axis at $(\mu_4^{\ast} = 5.0, \sigma_4 = 0.0)$ (pure linear drift $+5 x_4$ ); $x_3$ has high $\mu_3^{\ast}$ and high $\sigma_3$ from its symmetric quadratic bowl $20(x_3 - 0.5)^2$; and $(x_1, x_2)$ sit high in the nonlinear interaction sector from their coupled ridge $10\sin(\pi x_1 x_2)$.
# - **Figure 2(b) (Tier 2 surrogate cross-validation):** Compares held-out LOO predictions across the 30 runs of `simulator_lhs.csv`. The 21-term 5-D quadratic polynomial scatters widely off the parity line ( $\text{LOO-RMSE} = 2.56$ ), whereas dropping inert $x_5$ and evaluating Dubrule's GP interpolator Eq. (18.9) tracks the sinusoidal surface tightly ( $\text{LOO-RMSE} = 1.18$, down from $2.01$ on the unpruned 5-D GP).

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Numerical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | **Solver crash on run 1 of `sf.sobol` / `sf.halton`** | Unshifted sequence starts at $\mathbf{x}_0 = (0, \dots, 0)$ (zero thickness, zero flow, singular BC) | Map $[0, 1]^k$ strictly to positive physical bounds `[lo, hi]` via `sf.scale(X, bounds)` with `lo > 0`, or apply a Cranley–Patterson shift `(X + u) % 1` |
# | Reporting OLS p-values or in-sample $R^2$ for deterministic GP/polynomial surrogates | No random error exists ( $\sigma_\varepsilon^2 = 0$ ); residuals are systematic model bias, and interpolators have $R_{\text{train}}^2 \equiv 1$ | Always report leave-one-out RMSE ( $\sqrt{PRESS / n}$ or Dubrule's $\alpha_i / (K^{-1}) _{ii}$ ) or RMSE on an independent space-filling test grid |
# | Diagonal striping in Halton designs for $k \ge 10$ | Consecutive prime bases $(p_j, p_{j+1})$ step linearly in lockstep for $n < p_j p_{j+1}$ | Audit `sf.max_correlation(X)`; switch to `sf.maximin_lhs` or scrambled `sf.sobol` for $k > 6$ |
# | **Inert inputs degrading Gaussian-process / RBF interpolation** | Isotropic Euclidean distance $\lVert \mathbf{x} - \mathbf{x}' \rVert_2^2$ adds random $\Delta x_{\text{inert}}^2$, making nearby active states appear far apart | Screen first with Morris $(\mu_j^{\ast}, \sigma_j)$ or fit coordinate-wise ARD (automatic relevance determination) length scales $\ell_1, \dots, \ell_k$ |
#
# ### Key Takeaways
#
# - Because deterministic simulators have zero pure-error variance ( $s_{\text{PE}}^2 \equiv 0$ ), replication, randomization, and blocking buy zero statistical precision; every run must probe a distinct input vector with non-collapsing 1-D and 2-D projections.
# - Maximin Latin hypercubes pair exact $1/n$ one-dimensional stratification with maximized pairwise separation for fixed-budget campaigns, whereas dyadic Sobol ( $N = 2^m$ ) bitwise-XOR nets allow progressive run-by-run budget expansion with $\mathcal{O}((\ln N)^k / N)$ star discrepancy.
# - Pairing space-filling designs with Morris global screening (to prune inert coordinates) and smooth Gaussian-process surrogates validated by Dubrule's exact LOO-RMSE lays the direct foundation for sequential Bayesian optimization.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: A colleague generates a 20-point Latin hypercube in 2 dimensions and notices all 20 points fall along the line x_2 = x_1. Is that legally a Latin hypercube, and how does sf.maximin_lhs prevent it?</strong></summary>
#
# Yes — setting permutation $\pi_2 = \pi_1$ still places exactly one point inside each of the 20 intervals $[m/20, (m+1)/20)$ on both $x_1$ and $x_2$, satisfying McKay–Beckman–Conover's 1-D definition despite having $\rho_{12} = 1.0$ and huge empty triangles off the diagonal. `sf.maximin_lhs` swaps entries within individual columns whenever $d_{\min}(\mathbf{X})$ grows, breaking collinear alignments and spreading points across the full 2-D square while preserving exact 1-D stratification.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why should you prefer N = 32 or N = 64 runs over N = 30 or N = 50 runs when sampling a deterministic simulator with a Sobol sequence?</strong></summary>
#
# Sobol sequences are base-2 digital $(t, m, k)$ nets constructed by recursive binary bisection via bitwise XOR. At dyadic lengths $N = 2^m$ ( $16, 32, 64, \dots$ ), every elementary dyadic sub-box of volume $2^{-m}$ achieves exact uniform point count; truncating midway at $N = 30$ or $50$ leaves $2$ missing boxes or $18$ doubly occupied boxes, sacrificing up to a factor of two in $L_2^{\ast}$ balance.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: In Morris screening, input A yields (mu_A* = 8.0, sigma_A = 0.0) while input B yields (mu_B* = 8.0, sigma_B = 9.5) and signed mean EE_bar_B approx 0.1. Why would a naive signed average EE_bar_B miss input B completely?</strong></summary>
#
# If $f(\mathbf{x})$ has a symmetric U-shaped bowl in $x_B$ (such as $20(x_3 - 0.5)^2$ in `models.simulator_5d`), finite-difference slopes $\mathrm{EE}_B$ are strongly negative for $x_B < 0.5$ and strongly positive for $x_B > 0.5$, cancelling to $\bar{\mathrm{EE}}_B \approx 0$ when averaged with signs. Campolongo, Cariboni, and Saltelli's (2007) absolute-value metric $\mu_B^{\ast} = \frac{1}{r}\sum \lvert \mathrm{EE} _B \rvert$ prevents sign cancellation while $\sigma_B = 9.5$ flags the strong curvature.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Complete the three exercises below and check your derivations and diagnostics against the [Worked Solutions](../solutions/18_solutions.ipynb).
#
# 1. **[Verify] Multi-seed surrogate benchmark across Maximin LHS, Cranley–Patterson shifted Sobol, and Uniform Random designs:** Over $25$ independent random seeds ( $n = 32$ runs in $[0, 1]^5$ evaluated on `models.simulator_5d`), compute the 1,024-point out-of-sample Sobol test-grid RMSE of both the 21-term quadratic polynomial surrogate and the 4-D active-subspace Gaussian-process surrogate ( $\ell = 0.55$, nugget $10^{-4}$ ), alongside in-sample GP LOO-RMSE, for (a) `sf.maximin_lhs(32, 5, rng, 1000)`, (b) Cranley–Patterson randomly shifted dyadic Sobol `(sf.sobol(32, 5) + rng.uniform(size=5)) % 1.0`, and (c) uniform random `rng.random((32, 5))`. Verify that both space-filling designs achieve strictly lower mean and standard deviation of out-of-sample test RMSE than uniform random sampling on both surrogates, and explain why random twin clustering makes in-sample GP LOO-RMSE deceptively optimistic on random point sets.
# 2. **[Diagnose] Diagnosing high-dimensional Halton prime correlation striping** ( $k = 14, n = 40$ ): Generate an unscrambled 40-point Halton design in $k = 14$ dimensions using `sf.halton(40, 14)` (whose 13th and 14th coordinates use primes $p_{13} = 41$ and $p_{14} = 43$ ). Compute `sf.max_correlation` and inspect the $(x_{13}, x_{14})$ projection: verify quantitatively that $\operatorname{Corr}(x_{13}, x_{14}) > 0.99$ in Halton, whereas a 40-run `sf.maximin_lhs(40, 14, R(2026), 3000)` keeps `sf.max_correlation < 0.30`.
# 3. **[Extend] Quasi-Monte Carlo vs. Monte Carlo integration of the 5-D simulator mean:** By analytical integration over $[0, 1]^5$, prove that the exact mean of $f(\mathbf{x}) = 10\sin(\pi x_1 x_2) + 20(x_3 - 0.5)^2 + 5 x_4$ reduces to the entire cosine integral $\operatorname{Cin}(\pi) = \int_0^{\pi} \frac{1 - \cos t}{t} \mathrm{d}t$ via $\mu_{\text{exact}} = \frac{10}{\pi}\operatorname{Cin}(\pi) + \frac{5}{3} + \frac{5}{2}$, evaluate $\mu_{\text{exact}}$ to 12 digits by 64-node Gauss–Legendre quadrature, and verify across dyadic budgets $N \in \{16, 32, 64, 128, 256, 512\}$ that 20-replicate Cranley–Patterson randomized Sobol integration error decays nearly as $\mathcal{O}(N^{-1})$ and beats standard Monte Carlo RMSE by more than $5\times$ at $N = 512$.
#
# ### References
#
# - Halton, J. H. (1960). On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals. *Numerische Mathematik*, 2(1), 84–90.
# - Sobol', I. M. (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Computational Mathematics and Mathematical Physics*, 7(4), 86–112.
# - Warnock, T. T. (1972). Computational investigations of low-discrepancy point sets. In *Applications of Number Theory to Numerical Analysis* (pp. 319–343). Academic Press.
# - McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code. *Technometrics*, 21(2), 239–245.
# - Dubrule, O. (1983). Cross validation of kriging in a unique neighborhood. *Mathematical Geology*, 15(6), 687–699.
# - Sacks, J., Welch, W. J., Mitchell, T. J., & Wynn, H. P. (1989). Design and analysis of computer experiments. *Statistical Science*, 4(4), 409–423.
# - Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. *Technometrics*, 33(2), 161–174.
# - Morris, M. D., & Mitchell, T. J. (1995). Exploratory designs for computational experiments. *Journal of Statistical Planning and Inference*, 43(3), 381–402.
# - Campolongo, F., Cariboni, J., & Saltelli, A. (2007). An effective screening design for sensitivity analysis of large models. *Environmental Modelling & Software*, 22(10), 1509–1518.
# - Santner, T. J., Williams, B. J., & Notz, W. I. (2018). *The Design and Analysis of Computer Experiments* (2nd ed.). Springer.
