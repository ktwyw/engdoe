# %% [markdown]
# # 05 · Screening Designs: Plackett-Burman, Definitive Screening, and Elementary Effects
#
# Industrial process development rarely starts with only two or three variables. A roll-to-roll polymer coating line, catalytic reactor, or plasma etch chamber routinely presents six to twenty candidate controls—web tensions, zone temperatures, primer concentrations, cure doses, line speeds, nip pressures, and surface pretreatments—under a single-shift budget of twelve to twenty runs. Running a full $2^{11} = 2048$ factorial or fitting $\binom{13}{2} = 78$ quadratic terms is out of the question.
#
# Physical processes almost universally obey **effect sparsity**: out of many candidate knobs, typically two to four active drivers govern primary response variation while the remaining factors sit near background noise. *Screening designs* isolate those few active factors in $k + 1$ to $2k + 3$ runs so follow-up response-surface experiments ( Chapters 06–09 ) invest runs only where they matter. Every compact screen trades run count against potential omitted-effect bias, which we audit through *Gauss's alias matrix*:
#
# - **Regular Resolution III fractions** ( Chapter 04 ) alias each omitted two-factor interaction onto one specific main effect at unit weight ( $\pm 1$ ).
# - **Plackett-Burman ( PB ) arrays** support multiples-of-four run sizes ( $N = 12, 20, 24$ ), dispersing each omitted two-factor interaction across many main effects at fractional weight ( $\pm 1/3$ in $N = 12$ ).
# - **Definitive Screening Designs ( DSDs )** fold three-level conference matrices over their negatives so every main effect becomes *strictly orthogonal* to every pure-quadratic and two-factor interaction term in $2k + 1$ runs ( for even $k$ ).
# - **Morris elementary-effect trajectories** screen high-dimensional nonlinear computer simulators ( $k = 5$ to $50$ ) at linear cost in $k$.
#
# **Prerequisites:** [Chapter 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb) ( effect sparsity, half-normal plots, and Lenth's method ) and [Chapter 04](../notebooks/04_regular_fractions_and_aliasing.ipynb) ( regular fractional factorials, generators, and defining relations ).
# **Estimated time:** 90 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** Gauss's linear alias matrix $\mathbf{A} = (\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{X} _2$ from ordinary least squares and contrast unit aliasing ( $\lvert A_{ij} \rvert \in \{0, 1\}$ ) in regular $2^{7-4} _{\mathrm{III}}$ fractions against partial aliasing ( $\lvert A_{ij} \rvert \in \{0, 1/3\}$ ) in 12-run Plackett-Burman Hadamard screens.
# 2. **Construct** Paley quadratic-residue conference matrices from modular arithmetic and fold them into Jones-Nachtsheim Definitive Screening Designs of $2k + 1$ runs ( or $2k + 3$ for odd $k$ ) whose main effects carry zero bias from any quadratic or two-factor interaction term.
# 3. **Implement** Morris randomized one-at-a-time grid trajectories with equal-coverage step size $\Delta = p / [2(p - 1)]$ to separate strictly inert, purely linear, and nonlinear or interacting simulator inputs via $(\mu_j^{\ast}, \sigma_j)$.
# 4. **Diagnose** active factors, aliased two-factor interaction chains, center-point curvature, and Lenth PSE-inflation failure modes on a seven-factor roll-to-roll polymer coating campaign (`screening_2k7_3.csv`), a curved 6-factor DSD benchmark, and Monte Carlo interaction-risk simulations.
#
# ### Engineering Context
#
# We anchor the mathematics in two concrete engineering screening problems:
#
# - **Roll-to-roll polymer coating line (`screening_2k7_3.csv`, Tier 2 synthetic recovery benchmark):** Continuing the seven-factor coating process introduced in Chapter 04, process engineers measure peel adhesion strength in $\mathrm{N/cm}$ across seven candidate line controls: web tension $A$, drying-zone temperature $B$, primer concentration $C$, UV cure dose $D$, line speed $E$, nip pressure $F$, and corona pretreatment $G$. A single-shift allocation of 19 experimental coils accommodates a 16-run Resolution IV $2^{7-3} _{\mathrm{IV}}$ fraction ( generators $E = ABC$, $F = BCD$, $G = ACD$ ) augmented with 3 replicated center coils at $\mathbf{x} = \mathbf{0}$ to check whether quadratic curvature is already active.
# - **Multiphysics simulator sensitivity screen (`models.simulator_5d`, Tier 1 deterministic sensitivity benchmark):** Before calibrating a computationally expensive reactor or transport code with $k = 5$ to $30$ continuous inputs on $[0, 1]^k$, engineers need a model-free screen that costs linearly in $k$. Morris elementary effects evaluate $R$ randomized grid paths in $R(k + 1)$ function calls to classify which inputs can be frozen at nominal values and which exhibit strong curvature or cross-couplings.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Coded Coordinates and Gauss's Alias Matrix: A Leakage Ledger
#
# Across physical experiments, candidate factors carry incompatible engineering units—newtons per meter for web tension, degrees Celsius for drying ovens, millijoules per square centimeter for UV lamps, and bars for nip rollers. To compare effects on an equal geometric footing, we map each natural factor setting $u_j \in [u_{j,\min}, u_{j,\max}]$ around its midpoint $u_{j,0}$ and half-range $\Delta u_j > 0$ into a dimensionless coded coordinate $x_j \in [-1, +1]$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \quad u_{j,0} = \frac{u_{j,\max} + u_{j,\min}}{2}, \quad \Delta u_j = \frac{u_{j,\max} - u_{j,\min}}{2}, \quad j = 1, \dots, k. \tag{5.1}
# $$
#
# Under coding (5.1), setting $x_j = -1$ means running factor $j$ at its low boundary $u_{j,\min}$, $x_j = 0$ means running at its center $u_{j,0}$, and $x_j = +1$ means running at its high boundary $u_{j,\max}$.
#
# Now consider what happens mathematically during a screening analysis. Because run count $N$ is small ( say $N = 8$, $12$, or $13$ for $k = 6$ to $7$ factors ), the analyst fits a compact **first-order main-effects model** with design matrix $\mathbf{X} _1 = [\mathbf{1} _N, \mathbf{X}] \in \mathbb{R}^{N \times (k+1)}$, consisting of an intercept column of ones and the $k$ coded factor columns. Meanwhile, nature does not care that our budget was small: the true physical response may also depend on a matrix $\mathbf{X} _2 \in \mathbb{R}^{N \times p_2}$ of *omitted columns*—specifically the $\binom{k}{2}$ two-factor interaction products $x_l x_m$ and the $k$ pure-quadratic curvature columns $x_m^2$:
#
# $$
# \mathbf{y} = \mathbf{X}_1 \boldsymbol{\beta}_1 + \mathbf{X}_2 \boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}, \quad \mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}, \quad \operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \mathbf{I}_N. \tag{5.2}
# $$
#
# Recall the factor-of-two convention from Chapter 01: in coded coordinates $x_j \in [-1, +1]$, the regression slope $\beta_j$ measures the response change per *one* coded unit ( from $0$ to $+1$ ), whereas the traditional two-level factorial "effect" measures the full span from $-1$ to $+1$ ( two coded units, equal to $2\beta_j$ ).
#
# When the analyst estimates $\boldsymbol{\beta} _1$ from the reduced model by ordinary least squares, $\hat{\boldsymbol{\beta}} _1 = (\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{y}$, how much bias enters from the omitted terms $\mathbf{X} _2 \boldsymbol{\beta} _2$? Substituting Equation (5.2) into the OLS formula and taking expectations ( using $\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$ ) yields **Gauss's alias identity**:
#
# $$
# \mathbb{E}[\hat{\boldsymbol{\beta}}_1] = (\mathbf{X}_1^\top \mathbf{X}_1)^{-1}\mathbf{X}_1^\top (\mathbf{X}_1 \boldsymbol{\beta}_1 + \mathbf{X}_2 \boldsymbol{\beta}_2) = \boldsymbol{\beta}_1 + \mathbf{A}\boldsymbol{\beta}_2, \qquad \mathbf{A} = (\mathbf{X}_1^\top \mathbf{X}_1)^{-1}\mathbf{X}_1^\top \mathbf{X}_2. \tag{5.3}
# $$
#
# For self-study, pause and read Equation (5.3) physically. Think of the $(k + 1) \times p_2$ alias matrix $\mathbf{A}$ as a **leakage ledger**:
#
# - Notice that column $m$ of $\mathbf{A}$ is literally the OLS regression vector $(\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{x} _{2,m}$ obtained by regressing omitted column $m$ onto the fitted main-effect columns $\mathbf{X} _1$.
# - Entry $A_{j,m}$ tells you the **exact fraction** of omitted parameter $\beta_{2,m}$ that masquerades inside your fitted coefficient $\hat{\beta} _{1,j}$.
# - When $\mathbf{X} _1$ has mutually orthogonal columns ( as in regular fractions, Plackett-Burman arrays, and Definitive Screening Designs ), $\mathbf{X} _1^\top \mathbf{X} _1$ is purely diagonal, so each alias weight reduces to a simple normalized dot product: $A_{j,m} = (\mathbf{x} _{1,j}^\top \mathbf{x} _{2,m}) / (\mathbf{x} _{1,j}^\top \mathbf{x} _{1,j})$.
#
# ### Regular Resolution III Fractions vs. Plackett-Burman Hadamard Screens
#
# Equation (5.3) explains the structural difference between the two classic two-level ( $\pm 1$ ) screening families:
#
# 1. **Regular Resolution III fractions** ( e.g., $2^{7-4} _{\mathrm{III}}$ in $N = 8$ runs ): Because $N$ must be a power of two ( $4, 8, 16, 32$ ) and dependent columns are generated by exact elementwise products of base columns ( such as $D = AB$, $E = AC$, $F = BC$, $G = ABC$ ), the columns form a closed group under elementwise multiplication. Every two-factor interaction $\mathbf{x} _l \odot \mathbf{x} _m$ is *identical* ( up to $\pm 1$ sign ) to one column of $\mathbf{X} _1$ and strictly orthogonal to every other column. Consequently, every entry of $\mathbf{A}$ lies in $\{0, -1, +1\}$ (*complete aliasing*): an omitted interaction does zero damage to most main effects, but hits one specific aliased main effect at $100\%$ strength.
# 2. **Plackett-Burman Hadamard designs (Plackett & Burman 1946; Paley 1933):** Suppose you have $k = 9$ or $11$ candidate factors. A power-of-two regular fraction forces you to jump from $N = 8$ ( too small for $9$ factors ) all the way to $N = 16$. Plackett and Burman constructed two-level orthogonal arrays with $\mathbf{X} _1^\top \mathbf{X} _1 = N\mathbf{I} _{k+1}$ whenever $N$ is a *multiple of four* ( $N = 12, 16, 20, 24, 28, \dots$ ), filling the budget gaps at $N = 12$, $20$, and $24$.
#    - In the widely used **12-run Plackett-Burman design** ( screening up to $k = 11$ factors ), the first row is the length-11 sign pattern `++-+++---+-`. Rows $2$ through $11$ shift that pattern cyclically one step to the right each time, and row $12$ sets all eleven factors to `-1`.
#    - Every column contains six `+1`s and six `-1`s, and every pair of columns $(j, l)$ hits each of the four level combinations `(+1,+1)`, `(+1,-1)`, `(-1,+1)`, and `(-1,-1)` exactly $12 / 4 = 3$ times, making all main effects mutually orthogonal ( $\mathbf{x} _j^\top \mathbf{x} _l = 0$ ).
#    - However, the array is *non-regular*: the elementwise product $\mathbf{x} _l \odot \mathbf{x} _m$ of two columns is orthogonal to $\mathbf{x} _l$ and $\mathbf{x} _m$ themselves, yet has inner product $\mathbf{x} _j^\top (\mathbf{x} _l \odot \mathbf{x} _m) = \pm 4$ with **every single one** of the remaining $9$ factor columns $j \notin \{l, m\}$. Dividing by $\mathbf{x} _j^\top \mathbf{x} _j = 12$ yields $A_{j,lm} = \pm 4 / 12 = \pm 1/3$ (*partial or complex aliasing*). Instead of corrupting one main effect at full strength, an active interaction sprays one-third of its magnitude across nine different main effects. As we will verify in Section 4, this dispersion looks benign on paper when interactions are tiny, yet triggers a severe failure mode in Lenth's method when even one strong interaction is present.
#
# ### Definitive Screening Designs via Conference Matrices
#
# All two-level designs—both regular fractions and Plackett-Burman arrays—share an inescapable blind spot: because $(-1)^2 = (+1)^2 = +1$, every pure-quadratic column $\mathbf{x} _m^2$ equals the all-ones intercept column $\mathbf{1} _N$. If process yield peaks inside $[-1, +1]$ and drops symmetrically toward both $-1$ and $+1$, a pure two-level screen sees equal yields at both ends and concludes that the factor has zero slope.
#
# Jones & Nachtsheim (2011) and Xiao, Lin & Bai (2012) resolved both two-factor interaction leakage and pure-quadratic blindness simultaneously by building three-level screens ( $x_{ij} \in \{-1, 0, +1\}$ ) from an even-order **conference matrix** $\mathbf{C} \in \{0, -1, +1\}^{c \times c}$. By definition, a conference matrix of even order $c$ places *zeros on its main diagonal* ( $C_{ii} = 0$ ), *unit-magnitude entries* $\pm 1$ on every off-diagonal position ( $C_{ij} = \pm 1$ for $i \neq j$ ), and has mutually orthogonal columns satisfying $\mathbf{C}^\top \mathbf{C} = (c - 1)\mathbf{I} _c$.
#
# > **Self-Study Box — Building a 6-by-6 Conference Matrix by Modular Squaring ( Zero Abstract Algebra Required ):**
# > Textbooks often state tersely that *"Paley (1933) constructs $\mathbf{C}$ from the Legendre quadratic-residue character over $\mathrm{GF}(q)$."* In plain arithmetic, for any odd prime $q = c - 1$ ( say $q = 5$ for $c = 6$ factors ), the recipe takes four elementary lines:
# > 1. List the nonzero integers modulo $5$, namely $\{1, 2, 3, 4\}$, and square each integer modulo $5$:
# >    $1^2 = 1 \equiv 1$, $2^2 = 4 \equiv 4$, $3^2 = 9 \equiv 4$, and $4^2 = 16 \equiv 1 \pmod 5$.
# > 2. Notice that half of the remainders— $\{1, 4\}$ —appear as squares; these are called **quadratic residues** and receive code `+1`. The remaining half— $\{2, 3\}$ —never appear as squares; these are *non-residues* and receive code `-1`, while remainder $0$ receives `0`.
# > 3. Form a $5 \times 5$ core matrix $\mathbf{Q}$ indexed by $a, b \in \{0, 1, 2, 3, 4\}$ using the cyclic difference $(b - a) \bmod 5$: its first row $(0, 1, 2, 3, 4)$ maps to `(0, +1, -1, -1, +1)`, and each subsequent row shifts that pattern one step to the right.
# > 4. Border $\mathbf{Q}$ with a top row $(0, +1, +1, +1, +1, +1)$ and left column $(0, +1, +1, +1, +1, +1)^\top$ ( when $q \equiv 3 \pmod 4$, such as $q = 7$, the left border uses `-1` below the corner zero so $\mathbf{C}$ is skew-symmetric ). You immediately obtain a $6 \times 6$ matrix $\mathbf{C}$ with one `0` per column and five `±1`s per column whose columns satisfy $\mathbf{C}^\top \mathbf{C} = 5\mathbf{I} _6$.
#
# How does stacking $\mathbf{C}$, its sign-reversed twin $-\mathbf{C}$, and one center row of zeros create a **Definitive Screening Design** $\mathbf{D}$? Write out the block structure explicitly:
#
# $$
# \mathbf{C}^\top \mathbf{C} = (c - 1)\mathbf{I}_c, \qquad \mathbf{D} = \begin{bmatrix} +\mathbf{C} \\ -\mathbf{C} \\ \mathbf{0}_c^\top \end{bmatrix} \in \{-1, 0, +1\}^{(2c+1) \times c}. \tag{5.4}
# $$
#
# When factor count $k$ is **even**, we set $c = k$ directly, requiring $N = 2k + 1$ runs ( e.g. $N = 13$ runs for $k = 6$ factors ). When $k$ is *odd*, no odd-order conference matrix can exist ( because two distinct columns share $c - 2$ nonzero rows, and an odd number of $\pm 1$ products can never sum to zero ), so we promote to the next even order $c = k + 1$, build the $(2k + 3) \times (k + 1)$ matrix, and drop the unused last column ( e.g. $N = 17$ runs for $k = 7$ ).
#
# Look at how **odd-even fold-over parity** makes $\mathbf{D}$ behave like an algebraic filter across its three blocks of rows:
#
# | Column Type | Top $c$ rows ( $+\mathbf{C}$ ) | Middle $c$ rows ( $-\mathbf{C}$ ) | Bottom row ( $\mathbf{0}^\top$ ) | Parity under sign flip |
# | :--- | :---: | :---: | :---: | :--- |
# | Main effect $\mathbf{d} _j$ | $+c_{ij}$ | $-c_{ij}$ | $0$ | **Odd** ( flips sign ) |
# | Two-factor interaction $\mathbf{d} _l \odot \mathbf{d} _m$ | $+c_{il}c_{im}$ | $(-c_{il})(-c_{im}) = +c_{il}c_{im}$ | $0$ | **Even** ( identical ) |
# | Pure quadratic $\mathbf{d} _m^2$ | $+c_{im}^2$ | $(-c_{im})^2 = +c_{im}^2$ | $0$ | **Even** ( identical ) |
#
# Now take the dot product of any main-effect column $\mathbf{d} _j$ against any interaction $\mathbf{d} _l \odot \mathbf{d} _m$ or any pure quadratic $\mathbf{d} _m^2$:
#
# - Every row $i \in \{1, \dots, c\}$ in the top block contributes $+c_{ij}(c_{il}c_{im})$, while its twin row $c + i$ in the middle block contributes $(-c_{ij})(+c_{il}c_{im}) = -c_{ij}(c_{il}c_{im})$, and the center row contributes $0$. The top and middle blocks **cancel row by row to exact zero**.
# - Consequently, $\mathbf{d} _j^\top (\mathbf{d} _l \odot \mathbf{d} _m) = 0$ and $\mathbf{d} _j^\top \mathbf{d} _m^2 = 0$ for **all** $j, l, m$: every main-effect row of the alias matrix $\mathbf{A}$ vanishes identically against all $\binom{k}{2}$ two-factor interactions and all $k$ pure-quadratic terms ( in standard resolution terminology, a DSD is automatically Resolution IV for main effects *plus* unbiased by pure quadratics ).
# - Furthermore, because $\mathbf{C}$ has zeros down its diagonal, column $\mathbf{d} _m$ places its three zero levels specifically on rows $m$, $c + m$, and $2c + 1$. Thus each squared column $\mathbf{d} _m^2$ contains zeros in a *unique* pair of non-center rows ( and `+1` everywhere else ), making all $k$ pure-quadratic columns linearly independent of the intercept $\mathbf{1} _N$ and of each other. If screening reveals that only two or three factors are active, you can immediately fit a complete quadratic response surface in those active factors using the **already collected** $2k + 1$ DSD runs without executing a separate follow-up CCD.
#
# ### Morris Elementary Effects for High-Dimensional Simulators
#
# Physical plant runs are noisy ( $\sigma > 0$ ) and benefit from boundary levels $\pm 1$ that maximize slope precision. Deterministic computer simulators ( CFD, kinetic ODE networks, process flowsheets ) pose the opposite challenge: evaluation noise is zero, $k$ may equal $20$ or $40$, and responses can oscillate or saturate sharply inside $[0, 1]^k$.
#
# Morris (1991) discretizes the unit hypercube $[0, 1]^k$ into an even `p`-level regular grid $\{0, \frac{1}{p-1}, \frac{2}{p-1}, \dots, 1\}^k$ ( typically $p = 4$ or $6$ ) and launches $R$ randomized **one-at-a-time ( OAT ) trajectories** ( typically $R = 10$ to $30$ ). Starting from a randomly sampled grid point $\mathbf{x}^{(0)}$, a trajectory perturbs each of the $k$ coordinates once in a random order by step $\pm\Delta$, generating $k + 1$ evaluations that supply one finite-difference *elementary effect* $d_j^{(r)}$ for every input $j = 1, \dots, k$. Campolongo, Cariboni & Saltelli (2007) summarize the $R$ elementary effects of input $j$ via the mean absolute effect $\mu_j^{\ast}$ and standard deviation $\sigma_j$:
#
# $$
# d_j^{(r)} = \frac{f(\mathbf{x}^{(r)} + s_j^{(r)}\Delta \mathbf{e}_j) - f(\mathbf{x}^{(r)})}{s_j^{(r)}\Delta}, \quad \mu_j^{\ast} = \frac{1}{R}\sum_{r=1}^R \lvert d_j^{(r)} \rvert, \quad \sigma_j = \sqrt{\frac{1}{R - 1}\sum_{r=1}^R \left(d_j^{(r)} - \mu_j\right)^2}, \tag{5.5}
# $$
#
# where $\mu_j = R^{-1}\sum_{r=1}^R d_j^{(r)}$ is the signed sample mean and $s_j^{(r)} \in \{-1, +1\}$ keeps the perturbed point inside $[0, 1]^k$.
#
# Why does Morris specify the step size $\Delta = \frac{p}{2(p - 1)}$ instead of a single grid spacing $\frac{1}{p - 1}$? Consider $p = 4$, where the grid levels are $\{0, 1/3, 2/3, 1\}$ and $\Delta = \frac{4}{2(3)} = \frac{2}{3}$. Adding $+\frac{2}{3}$ maps base level $0 \mapsto \frac{2}{3}$ and base level $\frac{1}{3} \mapsto 1$, partitioning the four grid levels into two disjoint pairs $\{0, 2/3\}$ and $\{1/3, 1\}$ so that choosing the base uniformly from $\{0, 1/3\}$ visits **all four grid levels with equal probability** $1/4$. By contrast, a naive step of $\frac{1}{3}$ would sample interior levels $\{1/3, 2/3\}$ twice as often as boundary levels $\{0, 1\}$. For example, one 3-point 2D Morris trajectory on the $p = 4$ grid starts at $\mathbf{x}^{(0)} = (1/3, 0)$, steps $+\frac{2}{3}$ along $x_2$ to $\mathbf{x}^{(1)} = (1/3, 2/3)$ to evaluate $d_2 = [f(1/3, 2/3) - f(1/3, 0)] / (2/3)$, and then steps $+\frac{2}{3}$ along $x_1$ to $\mathbf{x}^{(2)} = (1, 2/3)$ to evaluate $d_1 = [f(1, 2/3) - f(1/3, 2/3)] / (2/3)$ —yielding both partial slopes in just $k + 1 = 3$ simulator calls.
#
# Plotting $(\mu_j^{\ast}, \sigma_j)$ classifies every input cleanly:
# - $\mu_j^{\ast} = 0, \sigma_j = 0$: input $x_j$ has **zero influence** anywhere on the grid and can be fixed.
# - $\mu_j^{\ast} > 0, \sigma_j = 0$: the slope $\Delta f / \Delta x_j$ is identical everywhere— $x_j$ enters **purely linearly and additively**.
# - $\mu_j^{\ast} > 0, \sigma_j > 0$: the local slope changes with position— $x_j$ acts **nonlinearly or interacts** with other inputs ( using $\mu_j^{\ast}$ rather than signed $\mu_j$ prevents a U-shaped parabola whose left slope is $-6$ and right slope is $+6$ from cancelling out to $\mu_j \approx 0$ ).
#
# ### Notation and Physical Units
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u_j, u_{j,0}, \Delta u_j$ | Natural factor setting, midpoint, and half-range | Process units ( $\mathrm{N/m}$, $\mathrm{^\circ C}$, $\mathrm{mJ/cm^2}$, $\mathrm{bar}$ ) |
# | $x_j$ | Coded factor coordinate | $[-1, +1]$ ( experiments ) or $[0, 1]$ ( Morris ) |
# | $\mathbf{X} _1, \mathbf{X} _2$ | Fitted first-order and omitted second-order matrices | Dimensionless, $N \times (k+1)$ and $N \times p_2$ |
# | $\boldsymbol{\beta} _1, \boldsymbol{\beta} _2$ | First-order and omitted regression slopes ( half-effects ) | Response units ( $\mathrm{N/cm}$ ) |
# | $\mathbf{A}$ | Alias matrix $(\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{X} _2$ | Dimensionless bias weights |
# | $\mathbf{C}, \mathbf{D}$ | Even-order conference matrix and folded DSD matrix | Entries in $\{-1, 0, +1\}$, $(2c+1) \times c$ |
# | $p, \Delta, d_j^{(r)}$ | Morris grid level count, step $p/[2(p-1)]$, and elementary effect | Integer; dimensionless; response units |
# | $\mu_j^{\ast}, \sigma_j$ | Mean absolute elementary effect and effect dispersion | Response units |
#
# ### Worked Arithmetic Example: Omitted Interaction Bias Across Three Families
#
# Suppose factors $x_1$ and $x_2$ interact strongly with omitted regression slope $\beta_{12} = +3.0\ \mathrm{N/cm}$, while factor $x_3$ is physically inert ( true $\beta_3 = 0.0\ \mathrm{N/cm}$ ). What expected slope $\mathbb{E}[\hat{\beta} _3]$ does each screening family report for the inert third factor?
#
# 1. **Regular Resolution III fraction** $2^{3-1} _{\mathrm{III}}$ ( $N = 4$ runs, generator $x_3 = x_1 x_2$ ): Because $\mathbf{x} _1 \odot \mathbf{x} _2 = \mathbf{x} _3$ identically, $(\mathbf{x} _3^\top \mathbf{x} _3) = 4$ and $\mathbf{x} _3^\top (\mathbf{x} _1 \odot \mathbf{x} _2) = +4$. Equation (5.3) gives $A_{3,12} = 4 / 4 = +1.0$ and $\mathbb{E}[\hat{\beta} _3] = 0 + (+1.0)(3.0) = +3.0\ \mathrm{N/cm}$: the inert factor appears just as strong as the true interaction.
# 2. **Plackett-Burman 12-run screen** ( first 3 columns, $N = 12$ ): Here $\mathbf{x} _3^\top \mathbf{x} _3 = 12$ while $\mathbf{x} _3^\top (\mathbf{x} _1 \odot \mathbf{x} _2) = -4$, giving $A_{3,12} = -4 / 12 = -1/3 \approx -0.3333$ and $\mathbb{E}[\hat{\beta} _3] = 0 + (-1/3)(3.0) = -1.0\ \mathrm{N/cm}$: one-third of the omitted interaction leaks into the inert factor as a ghost negative slope.
# 3. **Definitive Screening Design** ( $k = 3 \implies c = 4$, $N = 2(4) + 1 = 9$ runs ): Every row product $C_{i1}C_{i2}C_{i3}$ in $+\mathbf{C}$ is paired with $(-C_{i1})(-C_{i2})(-C_{i3}) = -C_{i1}C_{i2}C_{i3}$ in $-\mathbf{C}$, summing to zero. With $\mathbf{d} _3^\top \mathbf{d} _3 = 2(4 - 1) = 6$, Equation (5.3) gives $A_{3,12} = 0 / 6 = 0.0$ and $\mathbb{E}[\hat{\beta} _3] = 0.0\ \mathrm{N/cm}$: zero interaction bias leaks onto $x_3$.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Before calling `engdoe.screening`, we write both linear-algebra engines from scratch in fewer than 25 lines of NumPy: QR-based least-squares evaluation of Gauss's alias matrix $\mathbf{A}$ and Paley's modular-squaring conference fold-over for prime $q = c - 1$. Notice how lines `residues = {(m * m) % q ...}` and `np.vstack([C, -C, np.zeros(...)])` translate our $q = 5$ Self-Study Box directly into code.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, models, screening as sc


def alias_matrix_scratch(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """Compute A = (X1^T X1)^(-1) X1^T X2 via QR least squares."""
    return np.linalg.lstsq(np.asarray(X1, float), np.asarray(X2, float), rcond=None)[0]


def paley_dsd_scratch(k: int) -> np.ndarray:
    """Construct a Definitive Screening Design for prime q = c - 1 >= k (even c)."""
    c = k + 1 if (k % 2 == 1) else k
    q = c - 1
    residues = {(m * m) % q for m in range(1, q)}
    Q = np.zeros((q, q), dtype=int)
    for a in range(q):
        for b in range(q):
            diff = (b - a) % q
            Q[a, b] = 0 if diff == 0 else (1 if diff in residues else -1)
    C = np.zeros((c, c), dtype=int)
    C[0, 1:] = 1
    C[1:, 0] = 1 if (q % 4 == 1) else -1
    C[1:, 1:] = Q
    return np.vstack([C, -C, np.zeros((1, c), dtype=int)])[:, :k]


D6_scratch = paley_dsd_scratch(6)
assert np.array_equal(D6_scratch, sc.definitive_screening(6))
assert np.allclose(D6_scratch.T @ D6_scratch, 10.0 * np.eye(6))

X1_dsd = np.column_stack([np.ones(len(D6_scratch)), D6_scratch])
I2_dsd, _ = sc.two_factor_interaction_columns(D6_scratch)
X2_dsd = np.column_stack([I2_dsd, D6_scratch**2])
A_dsd = alias_matrix_scratch(X1_dsd, X2_dsd)
assert np.allclose(A_dsd, sc.alias_matrix(X1_dsd, X2_dsd), atol=1e-14)
assert np.max(np.abs(A_dsd[1:, :])) < 1e-14

d_231 = fr.design(3, 1, ["C=AB"])["X"]
A_231 = alias_matrix_scratch(np.column_stack([np.ones(4), d_231]), (d_231[:, 0] * d_231[:, 1])[:, None])
P3 = sc.plackett_burman(11)[:, :3]
A_pb3 = alias_matrix_scratch(np.column_stack([np.ones(12), P3]), (P3[:, 0] * P3[:, 1])[:, None])
D3 = paley_dsd_scratch(3)
A_dsd3 = alias_matrix_scratch(np.column_stack([np.ones(9), D3]), (D3[:, 0] * D3[:, 1])[:, None])

assert np.isclose(A_231[3, 0] * 3.0, 3.0, atol=1e-14)
assert np.isclose(abs(A_pb3[3, 0]) * 3.0, 1.0, atol=1e-14)
assert np.isclose(A_dsd3[3, 0] * 3.0, 0.0, atol=1e-14)

table(
    [
        ("Regular 2^(3-1)_III", len(d_231), float(A_231[3, 0]), float(A_231[3, 0] * 3.0)),
        ("Plackett-Burman (12-run, k=3)", len(P3), float(A_pb3[3, 0]), float(A_pb3[3, 0] * 3.0)),
        ("Definitive Screening (k=3, c=4)", len(D3), float(A_dsd3[3, 0]), float(A_dsd3[3, 0] * 3.0)),
    ],
    ["Screening architecture", "Runs N", "Alias entry A_(3,12)", "Bias on inert beta_3 [N/cm]"],
    fmt="%.4f",
)

# %% [markdown]
# **How to read the verification table above:** Each row subjects the exact same inert factor ( $\beta_3 = 0$ ) to an omitted interaction $\beta_{12} = +3.0000\ \mathrm{N/cm}$. The 4-run regular $2^{3-1} _{\mathrm{III}}$ fraction transfers $100\%$ of $\beta_{12}$ onto $\hat{\beta} _3$ ( $+3.0000\ \mathrm{N/cm}$ ); the 12-run Plackett-Burman array transfers $-1/3$ of $\beta_{12}$ ( $-1.0000\ \mathrm{N/cm}$ ); and the 9-run Definitive Screening Design cancels the leakage completely ( $0.0000\ \mathrm{N/cm}$ ).
#
# > **Numerical Watch-Outs:**
# > 1. **Odd-k conference promotion and prime-power gaps:** Because orthogonality requires even conference order $c$, any odd factor count $k$ promotes to $c \ge k + 1$ ( at least $2k + 3$ runs, such as $9$ runs for $k = 3$ or $17$ runs for $k = 7$ ). Moreover, when $q = c - 1$ is neither prime nor a prime power—the first case being $c = 16$ where $q = 15 = 3 \times 5$ —no symmetric/skew-symmetric Paley conference matrix exists, so `sc.definitive_screening` promotes $k \in \{15, 16\}$ cleanly to $c = 18$ ( $q = 17$, prime ).
# > 2. **Intercept row vs. main-effect rows of the alias matrix:** In our assertion `np.max(np.abs(A_dsd[1:, :])) < 1e-14`, rows `1:` correspond to the six main effects $\hat{\beta} _1, \dots, \hat{\beta} _6$, which suffer zero bias. Row `0` is the *intercept* $\hat{\beta} _0$, where `A_dsd[0, 15:]` equals $10 / 13 \approx 0.7692$ because uncentered squared columns $\mathbf{d} _m^2 \in \{0, 1\}^{13}$ have non-negative mean $10 / 13$. Always include the intercept column $\mathbf{1} _N$ inside $\mathbf{X} _1$ when computing $\mathbf{A}$ so quadratic offsets are absorbed into $\hat{\beta} _0$ rather than misattributed.
# > 3. **Three-zero slope variance factor:** Because each DSD column contains three zero entries ( one in $+\mathbf{C}$, one in $-\mathbf{C}$, and the center run ), $\mathbf{d} _j^\top \mathbf{d} _j = N - 3$ rather than $N$, so $\operatorname{Var}(\hat{\beta} _j) = \sigma^2 / (N - 3)$ instead of the two-level variance $\sigma^2 / N$ ( e.g. $\sigma^2 / 10$ on a 13-run $k = 6$ DSD vs. $\sigma^2 / 12$ on a 12-run PB array ).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Complete vs. Partial Aliasing Across Seven Candidate Factors
#
# Let us scale our leakage ledger up to $k = 7$ factors—matching our coating-line dimensionality—and compare the 8-run regular $2^{7-4} _{\mathrm{III}}$ fraction (`D=AB`, `E=AC`, `F=BC`, `G=ABC`) against the first 7 columns of the 12-run Plackett-Burman screen. Both designs fit an 8-column first-order model $\mathbf{X} _1 \in \mathbb{R}^{N \times 8}$ while omitting all $\binom{7}{2} = 21$ two-factor interactions $AB, AC, \dots, FG$.

# %%
d7_reg = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
X_reg = d7_reg["X"].astype(float)
I2_reg, names_2fi = sc.two_factor_interaction_columns(X_reg)
A_reg = np.abs(sc.alias_matrix(np.column_stack([np.ones(len(X_reg)), X_reg]), I2_reg)[1:, :])

X_pb7 = sc.plackett_burman(11)[:, :7].astype(float)
I2_pb7, _ = sc.two_factor_interaction_columns(X_pb7)
A_pb7 = np.abs(sc.alias_matrix(np.column_stack([np.ones(len(X_pb7)), X_pb7]), I2_pb7)[1:, :])

assert set(np.round(np.unique(A_reg), 6)) == {0.0, 1.0}
assert set(np.round(np.unique(A_pb7), 6)) == {0.0, round(1.0 / 3.0, 6)}

fig, axes = figure(1, 2, width=7.8, height=3.5)
factors_7 = list("ABCDEFG")

for ax, mat, lbl, hdr in (
    (axes[0], A_reg, "(a)", r"Regular $2^{7-4}_{\mathrm{III}}$ ($N = 8$)"),
    (axes[1], A_pb7, "(b)", r"Plackett-Burman screen ($N = 12, k = 7$)"),
):
    im = ax.imshow(mat, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    panel_label(ax, lbl, hdr)
    ax.set_yticks(np.arange(7))
    ax.set_yticklabels(factors_7)
    ax.set_xticks(np.arange(len(names_2fi)))
    ax.set_xticklabels(names_2fi, rotation=90, ha="center", fontsize=6.2)
    ax.minorticks_off()
    ax.set_xlabel("Omitted two-factor interaction")

axes[0].set_ylabel("Main-effect estimator")
cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.025)
cbar.set_label(r"Alias magnitude $|A_{ij}|$")
show_figure(fig, "ch05_alias_structures")

# %% [markdown]
# ### Definitive Screening Data-Fitting Demo: Resolving Curvature in 13 Runs
#
# Before analyzing our two-level coating dataset, let us witness a **13-run 6-factor Definitive Screening Design** (`sc.definitive_screening(6)`) fit actual curved response data—something no two-level $2^{6-2} _{\mathrm{IV}}$ fraction ( $N = 16$ runs ) could ever accomplish. Suppose a 6-factor pilot unit obeys the true curved law $y(\mathbf{x}) = 50.0 + 4.0 x_1 - 3.0 x_3 - 5.0 x_1^2 + 2.5 x_1 x_3 + \varepsilon$, where factors $x_2, x_4, x_5, x_6$ are completely inert, $x_1$ and $x_3$ carry active linear slopes and a synergistic interaction, and $x_1$ sits near a strongly curved quadratic optimum ( $\beta_{11} = -5.0$ ). Below we verify two DSD properties in sequence: (1) Stage-1 main-effects OLS recovers the active linear slopes with *zero bias* from $-5.0 x_1^2$ and $+2.5 x_1 x_3$, and (2) projecting those *exact same 13 runs* onto the active $(x_1, x_3)$ subspace recovers both $-5.0 x_1^2$ and $+2.5 x_1 x_3$ directly.

# %%
D6_demo = sc.definitive_screening(6).astype(float)
y_dsd_clean = 50.0 + 4.0 * D6_demo[:, 0] - 3.0 * D6_demo[:, 2] - 5.0 * (D6_demo[:, 0] ** 2) + 2.5 * D6_demo[:, 0] * D6_demo[:, 2]
y_dsd_noisy = y_dsd_clean + R(7).normal(0.0, 0.25, len(D6_demo))

# Stage 1: Main-effects screen on all 6 factors (7 parameters on 13 runs)
b1_clean = linmod.fit(np.column_stack([np.ones(13), D6_demo]), y_dsd_clean)["coef"]
assert np.allclose(b1_clean[1:], [4.0, 0.0, -3.0, 0.0, 0.0, 0.0], atol=1e-13), "DSD main effects must have zero 2nd-order bias"
fit_dsd_stage1 = linmod.fit(np.column_stack([np.ones(13), D6_demo]), y_dsd_noisy, ["I", "x1", "x2", "x3", "x4", "x5", "x6"])

# Stage 2: Project the existing 13 runs onto active factors (x1, x3) and fit the full quadratic surface
x1_d, x3_d = D6_demo[:, 0], D6_demo[:, 2]
M_proj = np.column_stack([np.ones(13), x1_d, x3_d, x1_d * x3_d, x1_d**2, x3_d**2])
fit_dsd_stage2 = linmod.fit(M_proj, y_dsd_noisy, ["I", "x1", "x3", "x1*x3", "x1^2", "x3^2"])
assert abs(fit_dsd_stage2["coef"][4] - (-5.0)) < 0.35 and fit_dsd_stage2["p"][4] < 1e-5

table(
    [(nm, c, se, pv) for nm, c, se, pv in zip(fit_dsd_stage2["names"], fit_dsd_stage2["coef"], fit_dsd_stage2["se"], fit_dsd_stage2["p"])],
    ["Projected DSD term (N = 13)", "Estimated coef", "SE", "p-value"],
    fmt="%.4f",
)

# %% [markdown]
# **Walkthrough of the 13-run DSD fit above:** Notice two lessons in that six-row table. First, our Stage-1 assertion confirmed that even with a huge omitted quadratic curvature ( $-5.0 x_1^2$ ) and interaction ( $+2.5 x_1 x_3$ ), a main-effects-only regression on `D6_demo` suffered *zero deterministic bias* on every single linear slope—whereas on a 16-run two-level $2^{6-2} _{\mathrm{IV}}$ design, $-5.0 x_1^2$ would merge invisibly into the intercept and give zero warning that $x_1$ curves sharply downward. Second, once Stage 1 flags only $x_1$ and $x_3$ as active, projecting the *already executed* 13 DSD runs onto $\{1, x_1, x_3, x_1 x_3, x_1^2, x_3^2\}$ estimates all 6 second-order parameters with $13 - 6 = 7$ residual degrees of freedom, pinpointing $\hat{\beta} _{11} = -5.06\ ( p < 10^{-4} )$ and $\hat{\beta} _{13} = +2.50\ ( p < 10^{-4} )$ while confirming $\hat{\beta} _{33} \approx 0\ ( p = 0.65 )$.
#
# ### Coating-Line Screen (`screening_2k7_3.csv`), Morris Trajectories, and PB-12 Interaction Risk
#
# Now let us analyze the 19-run roll-to-roll coating campaign (`screening_2k7_3.csv`), whose first 16 coils form a regular Resolution IV $2^{7-3} _{\mathrm{IV}}$ fraction ( $E = ABC$, $F = BCD$, $G = ACD$ ) across web tension $A$, drying-zone temperature $B$, primer concentration $C$, UV cure dose $D$, line speed $E$, nip pressure $F$, and corona pretreatment $G$, and whose final 3 coils replicate the center recipe $\mathbf{x} = \mathbf{0}$. In parallel, we run `sc.morris` ( $R = 24$ trajectories, $p = 6$ grid levels ) on `models.simulator_5d`, and execute a 400-trial Monte Carlo stress test of the 12-run Plackett-Burman design ( $k = 11$, three active main effects of full effect $4.0\ \mathrm{N/cm}$, i.e., $\beta_j = 2.0\ \mathrm{N/cm}$ ) as $0$, $1$, or $2$ active two-factor interactions of equal strength enter the physics.

# %%
scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr[scr.run <= 16]
ctr3 = scr[scr.run > 16]

d_coat = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
Xs = fr16[list("ABCDEFG")].to_numpy(dtype=float)
ys = fr16["adhesion"].to_numpy(dtype=float)
yc = ctr3["adhesion"].to_numpy(dtype=float)

eb = fa.effects(Xs[:, :4], ys)


def shortest_alias_chain(word: str) -> str:
    chain = {word} | {"".join(sorted(set(word) ^ set(w))) for w in d_coat["relation"]}
    ordered = sorted(chain, key=lambda t: (len(t), t))
    short = [w for w in ordered if len(w) <= 2]
    return " + ".join(short) if short else ordered[0]


contrast_labels = [shortest_alias_chain(nm) for nm in eb["names"][1:]]
contrast_vals = eb["effects"][1:]
L_coat = fa.lenth(contrast_vals, contrast_labels)
curv_coat = fa.curvature_test(Xs, ys, yc)

assert d_coat["resolution"] == 4
assert curv_coat["p"] > 0.20

top_rows = sorted(zip(contrast_labels, contrast_vals, L_coat["t"]), key=lambda r: -abs(r[1]))
table(
    [(nm, val, t_val, abs(val) > L_coat["me"], abs(val) > L_coat["sme"]) for nm, val, t_val in top_rows[:7]],
    ["Contrast / alias chain", "Effect [N/cm]", "Lenth t [-]", "|Effect| > ME", "|Effect| > SME"],
    fmt="%.3f",
)
print(
    f"Lenth PSE = {L_coat['pse']:.3f} N/cm, ME = {L_coat['me']:.3f} N/cm, SME = {L_coat['sme']:.3f} N/cm; "
    f"center curvature F = {curv_coat['F']:.3f} (p = {curv_coat['p']:.3f})"
)

mor = sc.morris(models.simulator_5d, k=5, r=24, levels=6, rng=R(42))
assert np.isclose(mor["mu_star"][3], 5.0, atol=1e-12) and np.isclose(mor["sigma"][3], 0.0, atol=1e-12)
assert np.isclose(mor["mu_star"][4], 0.0, atol=1e-15) and np.isclose(mor["sigma"][4], 0.0, atol=1e-15)
assert abs(mor["mu"][2]) < 2.5 and mor["mu_star"][2] > 4.5 and mor["sigma"][2] > 3.5

risk_rows = []
Xp11 = sc.plackett_burman(11).astype(float)
M2_11, _ = sc.two_factor_interaction_columns(Xp11)
X1_11 = np.column_stack([np.ones(12), Xp11])
for n_int in (0, 1, 2):
    miss_rates, false_pos = [], []
    for trial in range(400):
        gt = R(1000 + trial)
        beta_main = np.zeros(11)
        beta_main[:3] = 2.0
        beta_int = np.zeros(M2_11.shape[1])
        if n_int > 0:
            beta_int[gt.choice(M2_11.shape[1], n_int, replace=False)] = 2.0
        y_sim = Xp11 @ beta_main + M2_11 @ beta_int + gt.normal(0.0, 1.0, 12)
        eff_hat = 2.0 * np.linalg.lstsq(X1_11, y_sim, rcond=None)[0][1:]
        lt = fa.lenth(eff_hat)
        miss_rates.append(np.mean(~lt["active"][:3]))
        false_pos.append(np.sum(lt["active"][3:]))
    risk_rows.append((n_int, float(np.mean(miss_rates)), float(np.mean(false_pos))))

table(
    risk_rows,
    ["Active 2FIs (effect = 4.0 N/cm)", "P(miss active main effect)", "Mean false positives (of 8 inert)"],
    fmt="%.3f",
)

hn = fa.half_normal(contrast_vals, contrast_labels)
fig, axes = figure(1, 2, width=7.8, height=3.5)

ax = axes[0]
q_hn, eff_hn, nm_hn = hn["quantiles"], hn["abs_effects"], hn["names"]
is_big = eff_hn > L_coat["sme"]
ax.scatter(q_hn[~is_big], eff_hn[~is_big], color=COLORS["cerulean"], s=28, zorder=3, label="Noise / minor contrasts")
ax.scatter(q_hn[is_big], eff_hn[is_big], color=COLORS["crimson"], marker="s", s=40, zorder=4, label="Beyond SME")
q_line = np.linspace(0.0, float(q_hn.max()) * 1.04, 50)
ax.plot(q_line, L_coat["pse"] * q_line, "--", color=COLORS["muted"], lw=1.2, label="Slope = PSE")
ax.axhline(L_coat["me"], color=COLORS["cobalt"], ls=":", lw=1.2, label=f"ME = {L_coat['me']:.2f} N/cm")
ax.axhline(L_coat["sme"], color=COLORS["carmine"], ls="-.", lw=1.2, label=f"SME = {L_coat['sme']:.2f} N/cm")
offsets_a = {
    "F": ((-6, 4), "right"),
    "D": ((6, -8), "left"),
    "A": ((6, -8), "left"),
    "AD + CG + EF": ((-5, 6), "right"),
}
for qv, ev, label_txt in zip(q_hn[is_big], eff_hn[is_big], [nm_hn[i] for i in np.flatnonzero(is_big)]):
    (dx, dy), ha_a = offsets_a.get(label_txt, ((-6, 4), "right"))
    ax.annotate(
        label_txt,
        xy=(qv, ev),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha_a,
        fontsize=8.0,
        color=COLORS["ink"],
    )
panel_label(ax, "(a)", r"Coating-line $2^{7-3}_{\mathrm{IV}}$ half-normal")
ax.set_xlabel("Half-normal quantile")
ax.set_ylabel(r"Absolute contrast $|\mathrm{effect}|$ (N/cm)")
ax.set_ylim(-0.3, float(eff_hn.max()) * 1.16)
ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

ax2 = axes[1]
mu_s, sig_s = mor["mu_star"], mor["sigma"]
cols_m = [COLORS["crimson"], COLORS["crimson"], COLORS["plum"], COLORS["cobalt"], COLORS["muted"]]
for idx in range(5):
    ax2.scatter(mu_s[idx], sig_s[idx], color=cols_m[idx], s=46, zorder=4)
m_max = max(float(mu_s.max()), float(sig_s.max())) * 1.18
ax2.plot([0, m_max], [0, m_max], "--", color=COLORS["muted"], lw=1.1, label=r"$\sigma_j = \mu_j^{\ast}$")
label_specs = [
    (0, r"$x_1$ (sinusoidal 2FI)", (4, -14), "center"),
    (1, r"$x_2$ (sinusoidal 2FI)", (-6, 7), "right"),
    (2, r"$x_3$ (quadratic)", (-8, -4), "right"),
    (3, r"$x_4$ (pure linear)", (0, 7), "center"),
    (4, r"$x_5$ (inert)", (7, 4), "left"),
]
for idx, txt, (dx, dy), ha_val in label_specs:
    ax2.annotate(
        txt,
        xy=(mu_s[idx], sig_s[idx]),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha_val,
        fontsize=8.0,
        color=COLORS["ink"],
    )
panel_label(ax2, "(b)", r"Morris elementary effects ($k = 5$)")
ax2.set_xlabel(r"Mean absolute effect $\mu_j^{\ast}$ (response units)")
ax2.set_ylabel(r"Effect dispersion $\sigma_j$ (response units)")
ax2.set_xlim(-0.6, float(mu_s.max()) * 1.30)
ax2.set_ylim(-0.9, float(sig_s.max()) * 1.22)
ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")

show_figure(fig, "ch05_coating_and_morris")

# %% [markdown]
# ### Walkthrough of the Two Output Tables Above
#
# - **Table 1 — Coating-line 16-run Resolution IV Lenth analysis (`screening_2k7_3.csv`):**
#   Because a Resolution IV design keeps all seven main effects clear of every two-factor interaction, we can trust the main-effect rows directly. Three controls stand out far beyond the simultaneous margin of error $\mathrm{SME} = 1.155\ \mathrm{N/cm}$: **web tension** $A$ ( $+7.125\ \mathrm{N/cm}$ ), *UV cure dose* $D$ ( $-5.985\ \mathrm{N/cm}$, where excessive UV cross-linking embrittles the adhesive layer ), and *nip pressure* $F$ ( $+5.858\ \mathrm{N/cm}$ ), while *drying-zone temperature* $B$ ( $+1.140\ \mathrm{N/cm}$ ) exceeds the individual margin $\mathrm{ME} = 0.569\ \mathrm{N/cm}$ as a secondary contributor just below $\mathrm{SME}$. Even larger than any single main effect is the three-way aliased interaction contrast `AD + CG + EF` at $+7.650\ \mathrm{N/cm}$. How do we tell whether $AD$, $CG$, or $EF$ physically caused that $+7.650\ \mathrm{N/cm}$ jump? By *strong effect heredity*: primer concentration $C$, line speed $E$, and corona pretreatment $G$ have negligible main effects, whereas web tension $A$ and UV cure dose $D$ are the two strongest primary drivers—pointing directly to mechanical-photochemical coupling $AD$ ( confirmed independently in Exercise 2 ). Meanwhile, the 3 replicated center coils yield $F_{\mathrm{curv}} = 0.265\ ( p = 0.658 )$, confirming zero net quadratic curvature at the current operating center.
# - **Table 2 — Why did adding ONE active interaction in PB-12 jump `P(miss)` from `1.3%` to `90.5%` while dropping `false positives` to `0.000`?**
#   At first glance, the second table looks paradoxical: beginners usually fear that partial aliasing in Plackett-Burman screens creates *false positives* ( ghost main effects ), yet going from `0` to `1` active two-factor interaction ( effect $2\beta_{lm} = 4.0\ \mathrm{N/cm}$ ) dropped mean false positives from `0.115` to `0.000` while blinding Lenth's test to `90.5%` of the **real** $4.0\ \mathrm{N/cm}$ main effects. Trace the algebra of Lenth's median to see why:
#   1. With `0` active interactions, $3$ columns carry true effects of $4.0\ \mathrm{N/cm}$ and $8$ inert columns contain pure Gaussian noise ( $\mathrm{SD} = 2\sigma / \sqrt{12} \approx 0.577\ \mathrm{N/cm}$ ). Because $8$ of $11$ contrasts sit near zero, the median absolute contrast stays small, $\mathrm{PSE}$ accurately reflects noise, and Lenth's test catches $98.7\%$ of the active factors.
#   2. Add **just one** active interaction of effect $4.0\ \mathrm{N/cm}$. By Figure 1b, that single interaction leaks $\pm (1/3)(4.0) = \pm 1.333\ \mathrm{N/cm}$ of deterministic bias into *9 of the 11* orthogonal main-effect columns. Suddenly almost *no* column sits near the noise floor: at least $9$ of the $11$ contrasts have magnitudes around $1.33\ \mathrm{N/cm}$ or higher.
#   3. **Effect sparsity collapses:** Lenth's initial scale estimate $s_0 = 1.5 \times \operatorname{median}\lvert c_j \rvert$ triples, inflating $\mathrm{PSE}$ and pushing the detection threshold $\mathrm{ME} = t_{0.975, d} \mathrm{PSE}$ above $4.5\ \mathrm{N/cm}$. That inflated threshold blocks every $\pm 1.33\ \mathrm{N/cm}$ ghost effect ( driving false positives to `0.000` ) *and simultaneously drowns the true* $4.0\ \mathrm{N/cm}$ *main effects* ( driving the miss rate to `90.5%` ). Whenever physical interactions are plausible on an unreplicated Plackett-Burman screen, either upgrade to a Definitive Screening Design / Resolution IV fraction or include replicated center runs for an independent pure-error variance estimate.
#
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch05_alias_structures`, algebraic design diagnostic):**
#   Each cell $(i, j)$ displays $\lvert A_{ij} \rvert$ from Equation (5.3) for main effect $i \in \{A, \dots, G\}$ ( rows ) and omitted two-factor interaction $j \in \{AB, \dots, FG\}$ ( all 21 vertical column labels ). In *Panel (a)*, the 8-run regular $2^{7-4} _{\mathrm{III}}$ fraction concentrates unit weights ( $\lvert A_{ij} \rvert = 1.0$, deep carmine squares ) onto exactly three interactions per row while leaving the other eighteen interactions at $0.0$. In *Panel (b)*, the 12-run Plackett-Burman subarray eliminates unit collisions by spreading uniform $\lvert A_{ij} \rvert = 1/3$ weights across all $15$ interactions not involving factor $i$ ( and $0.0$ on the $6$ interactions that contain factor $i$ ).
# - **Figure 2a (`ch05_coating_and_morris`, left, Tier 2 synthetic recovery on `screening_2k7_3.csv`):**
#   Sorted contrast magnitudes in $\mathrm{N/cm}$ are plotted against half-normal quantiles. Ten background contrasts hug the dashed noise line of slope $\mathrm{PSE} = 0.221\ \mathrm{N/cm}$ ( with factor $B$ sitting just below $\mathrm{SME}$ at $1.140\ \mathrm{N/cm}$ ), whereas four crimson squares rise cleanly past $\mathrm{SME} = 1.155\ \mathrm{N/cm}$: web tension $A$ ( $+7.125\ \mathrm{N/cm}$ ), UV cure dose $D$ ( $-5.985\ \mathrm{N/cm}$ ), nip pressure $F$ ( $+5.858\ \mathrm{N/cm}$ ), and the aliased chain $AD + CG + EF$ ( $+7.650\ \mathrm{N/cm}$ ).
# - **Figure 2b (`ch05_coating_and_morris`, right, Tier 1 deterministic sensitivity benchmark on `models.simulator_5d`):**
#   Across $R = 24$ randomized Morris trajectories ( $24 \times 6 = 144$ function calls ), inert input $x_5$ sits pinned at $(0, 0)$, purely linear additive input $x_4$ lies directly on the horizontal axis at $(\mu_4^{\ast}, \sigma_4) = (5.0, 0.0)$, symmetric quadratic input $x_3$ exhibits large $\mu_3^{\ast} = 5.67$ and $\sigma_3 = 6.80$ even though its signed mean $\mu_3 = 1.00$ nearly cancels across $[0, 1]$, and coupled sinusoidal inputs $x_1$ and $x_2$ cluster above the dashed $\sigma_j = \mu_j^{\ast}$ wedge at $(7.36, 8.06)$ and $(6.79, 8.41)$.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Screening Selection Guide
#
# When starting a new experimental campaign with $k \ge 5$ candidate factors, match the design family to your physical system and run budget:
#
# - **Choose a Definitive Screening Design** ( $2k + 1$ or $2k + 3$ runs ) when every factor is quantitative and continuous ( allowing three levels $-1, 0, +1$ ) and smooth curvature or two-factor interactions are physically likely. You gain zero second-order bias on main effects *and* immediate quadratic projection onto $2$ to $3$ active factors without a second campaign.
# - **Choose a Regular Resolution IV Fractional Factorial plus Center Runs** ( e.g. $2^{6-2} _{\mathrm{IV}}$, $2^{7-3} _{\mathrm{IV}}$, or $2^{8-4} _{\mathrm{IV}}$ in $16 + 3 = 19$ runs ) when some factors are two-level categorical choices ( e.g., Primer Supplier A vs. B, Argon vs. Nitrogen purge ) where a midpoint level `0` does not physically exist, while still keeping main effects clear of all two-factor interactions.
# - **Choose a Plackett-Burman or Regular Resolution III Screen** only when run cost is extreme ( e.g. $k = 10$ in $12$ runs ) and interactions are expected to be minor—and always budget either replicated runs for pure error or a follow-up fold-over block ( Chapter 04 ) to untangle ambiguous signals.
# - **Choose Morris Elementary Effects** ( $R(k + 1)$ runs ) for deterministic computer codes with $k \ge 10$ inputs where thresholds, exponentials, or trigonometric couplings violate low-order polynomial Taylor approximations.
#
# ### Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical Cause | Diagnostic Check | Corrective Action |
# | :--- | :--- | :--- | :--- |
# | **Ghost main effects or Lenth blackout in PB-12** | Active two-factor interactions leak $\pm \beta_{lm}/3$ into $9$ of $11$ columns, inflating median $s_0$ and $\mathrm{PSE}$ | Half-normal plot lacks a flat linear floor near zero; $\mathrm{PSE}$ far exceeds historical repeatability | Use a DSD or Resolution IV screen, add pure-error replicates, or de-alias via sequential fold-over |
# | **Symmetric peak missed by two-level screen** | Concave response $y \approx y_0 - c x_j^2$ yields equal values at $x_j = -1$ and $x_j = +1$ | Center-point curvature test ( Chapter 06 ) or DSD pure-quadratic terms | Always append $3$ to $5$ center points to two-level screens, or deploy a three-level DSD |
# | **Misassigning a Resolution IV 2FI chain** | Aliased contrast $AD + CG + EF$ attributed to inert factors $C, G$ instead of active drivers $A, D$ | Check main-effect magnitudes and process physics under strong/weak effect heredity | Test candidate interactions via forward heredity selection or run $2$ to $4$ D-optimal de-aliasing trials |
# | **Signed Morris cancellation** | Non-monotonic slope reverses sign across $[0, 1]$, driving signed $\mu_j \to 0$ | Compare $\mu_j^{\ast}$ against $\lvert \mu_j \rvert$ | Rank inputs strictly by $(\mu_j^{\ast}, \sigma_j)$ rather than signed $\mu_j$ |
#
# ### Key Takeaways
#
# - Always audit $\mathbf{A} = (\mathbf{X} _1^\top \mathbf{X} _1)^{-1}\mathbf{X} _1^\top \mathbf{X} _2$ before running a screen so every interaction and quadratic leakage weight is explicit rather than hidden.
# - Regular Resolution III fractions isolate aliases into crisp chains suitable for fold-over; Plackett-Burman arrays provide $N \equiv 0 \pmod 4$ run economy with $\pm 1/3$ dispersion that demands strict interaction sparsity.
# - Definitive Screening Designs fold even-order conference matrices $[\mathbf{C}; -\mathbf{C}; \mathbf{0}^\top]$ in $2k + 1$ runs ( for even $k$ ), using odd-even parity to make main effects strictly orthogonal to every quadratic and two-factor interaction while keeping pure quadratics estimable.
# - Morris trajectories with equal-coverage step $\Delta = p / [2(p - 1)]$ screen high-dimensional nonlinear simulators at linear cost $R(k + 1)$ via $(\mu_j^{\ast}, \sigma_j)$.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does a Definitive Screening Design for k = 7 require 17 runs rather than 15 runs?</strong></summary>
#
# Two distinct columns of a conference matrix of order $c$ overlap in $c - 2$ nonzero $\pm 1$ positions ( since each column has its single diagonal zero in a different row ). For those $c - 2$ unit products $\pm 1$ to cancel out to zero sum, $c - 2$ —and therefore $c$ —must be an even integer. Thus $k = 7$ promotes to even order $c = 8$ ( where $q = c - 1 = 7$ is prime ), yielding $2c + 1 = 17$ runs after dropping the eighth column.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why cannot a 13-run k = 6 DSD fit the complete 6-factor second-order polynomial simultaneously, and why is it still valuable for curvature?</strong></summary>
#
# A full second-order model in $k = 6$ factors contains $p = (6 + 1)(6 + 2) / 2 = 28$ parameters, which exceeds $N = 13$ runs. What makes the DSD powerful is two-stage projection under effect sparsity: first, its $6$ main effects are strictly orthogonal to all $21$ second-order columns so active factors are identified without quadratic or 2FI bias; second, once screening narrows the active drivers down to $2$ or $3$ factors ( requiring $p = 6$ or $p = 10 \le 13$ parameters ), the existing $13$ runs project onto a full-rank three-level response-surface design that estimates that reduced quadratic model immediately.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: What physical model behavior produces mu_star = 5.0 and sigma = 0.0 in a Morris screen?</strong></summary>
#
# Zero dispersion $\sigma_j = 0$ across $R$ random base locations proves that the finite difference $\Delta f / \Delta x_j$ takes the exact same numerical value everywhere on the hypercube grid: input $x_j$ enters the simulator purely linearly and additively, with zero curvature and zero interaction with any other input.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# 1. **[Verify]** Construct the 12-run Plackett-Burman matrix ( $k = 11$ ) from 11 cyclic right-shifts of `++-+++---+-` stacked above eleven $-1$ entries, and assert exact agreement with `sc.plackett_burman(11)` and $\mathbf{P}^\top \mathbf{P} = 12\mathbf{I} _{11}$. Then build `sc.definitive_screening(8)` ( $N = 17$ ) and assert within $10^{-12}$ that $\mathbf{D}^\top \mathbf{D} = 14\mathbf{I} _8$, $\max \lvert \mathbf{D}^\top \mathbf{X} _{\mathrm{2FI}} \rvert = 0$, and centered pure-quadratic columns have zero inner product with every main effect.
# 2. **[Diagnose]** Fit a main-effects-only OLS model to the 16 factorial coils of `screening_2k7_3.csv` (`adhesion` in $\mathrm{N/cm}$ ) and correlate its residuals against all 21 two-factor interaction columns. Assert that three columns (`AD`, `CG`, `EF`) tie at $\lvert r_j \rvert > 0.90$, prove why from the defining relation, and assert that adding `AD` raises $R^2$ above $0.96$.
# 3. **[Extend]** Run a 300-trial Monte Carlo study comparing the 6-factor 12-run Plackett-Burman subarray (`sc.plackett_burman(11)[:, :6]`) against the 13-run DSD (`sc.definitive_screening(6)`) with $\boldsymbol{\beta} _{\mathrm{main}} = (2, 2, 2, 0, 0, 0)^\top\ \mathrm{N/cm}$, $\sigma = 0.8\ \mathrm{N/cm}$, and $m_{\mathrm{int}} \in \{0, 1, 2, 3\}$ active two-factor interactions of slope $2.0\ \mathrm{N/cm}$. Assert that at $m_{\mathrm{int}} = 3$, DSD main-effect slope RMSE stays below $0.35\ \mathrm{N/cm}$ while PB-12 slope RMSE exceeds $0.65\ \mathrm{N/cm}$.
#
# Complete step-by-step derivations, annotated verification code, and result walkthroughs appear in the [Worked Solutions](../solutions/05_solutions.ipynb).
#
# ### References
#
# - Campolongo, F., Cariboni, J., & Saltelli, A. (2007). An effective screening design for sensitivity analysis of large models. *Environmental Modelling & Software*, 22(10), 1509–1518.
# - Jones, B., & Nachtsheim, C. J. (2011). A class of three-level designs for definitive screening in the presence of second-order effects. *Journal of Quality Technology*, 43(1), 1–15.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chapters 8–9). Wiley.
# - Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. *Technometrics*, 33(2), 161–174.
# - Paley, R. E. A. C. (1933). On orthogonal matrices. *Journal of Mathematics and Physics*, 12(1–4), 311–320.
# - Plackett, R. L., & Burman, J. P. (1946). The design of optimum multifactorial experiments. *Biometrika*, 33(4), 305–325.
# - Wu, C. F. J., & Hamada, M. S. (2021). *Experiments: Planning, Analysis, and Optimization* (3rd ed., Chapters 5 & 8). Wiley.
# - Xiao, L., Lin, D. K. J., & Bai, F. (2012). Constructing definitive screening designs using conference matrices. *Journal of Quality Technology*, 44(1), 2–8.
