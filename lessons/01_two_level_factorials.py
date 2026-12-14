# %% [markdown]
# # 01 · Two-Level Factorial Designs: Contrasts, Yates' Algorithm, and Residual Diagnostics
#
# The $2^k$ factorial design is the workhorse of industrial process investigation: $k$ process
# variables are tested at two controlled levels each across all $2^k$ corner combinations of
# the operating hypercube. From a single unified set of runs, the design estimates every main
# effect and every multi-factor interaction orthogonally at full $N$ run precision. This
# chapter connects natural engineering variables to coded contrasts, derives the equivalence of
# geometric face differences, Yates' fast butterfly transform, and ordinary least-squares
# regression, interprets synergistic interaction profiles, tests for pure quadratic curvature
# using centre runs, and diagnoses a miscoded plant run through studentized residuals.
#
# **Prerequisites:** Chapter 00 (randomisation, pure-error replication, and coded design
# matrices).
#
# **Estimated time:** 85 min.

# %%
from engdoe import analysis, datasets, factorial as fa, linmod, models

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Construct two-level factorial designs in Yates standard order** from natural process units
#    and compute identical effect estimates via orthogonal contrasts, Yates' $O(k 2^k)$
#    butterfly recurrence, and least-squares regression.
# 2. **Interpret geometric cube diagrams and two-factor interaction plots** to determine when
#    synergistic or antagonistic cross-terms invalidate unconditional main-effect operating
#    rules.
# 3. **Test for pure quadratic curvature** by augmenting a $2^k$ corner design with replicated
#    centre points and evaluating the single-degree-of-freedom curvature $F$ statistic against
#    centre-point pure error.
# 4. **Detect and remediate a miscoded experimental run** using internally and externally
#    studentized residuals and Cook's distance, and explain why correcting a recorded factor
#    level destroys exact contrast orthogonality and requires full least-squares refitting.
#
# ### Engineering Context
#
# Two chemical reaction case studies anchor this chapter:
#
# - **Box, Hunter, and Hunter (2005) pilot-plant reactor (8 runs):** A chemical
#   development team uses a $2^3$ layout across reaction temperature $T \in \{160, 180\}~^\circ\text{C}$,
#   feed concentration $C \in \{20, 40\}\text{ wt\%}$, and catalyst grade
#   $K \in \{\text{A}, \text{B}\}$ to maximise isolated product yield (in $\text{\%}$ ).
#   Because catalyst grade modifies the activation energy barrier, temperature and catalyst
#   interact strongly.
# - **Four-factor batch reactor qualification (`reactor_2k4.csv`, 18 runs):** An industrial
#   pilot reactor is mapped across temperature, residence time, catalyst charge, and impeller
#   stirring speed using a $2^4$ corner factorial augmented with 2 centre points. During the
#   randomised campaign, an operator inadvertently executed standard-order run 11 at the
#   opposite temperature setpoint while logging the planned level — a realistic plant fault
#   that residual diagnostics must isolate and repair without discarding hard-won batch data.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Coded Variables and the Saturated Multi-Linear Polynomial
#
# Each continuous process factor $u_j \in [u_{j,\text{low}}, u_{j,\text{high}}]$ is centred at
# $u_{j,0} = (u_{j,\text{high}} + u_{j,\text{low}})/2$ and scaled by half-span
# $\Delta u_j = (u_{j,\text{high}} - u_{j,\text{low}})/2$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j} \in \{-1, +1\}, \qquad y = \beta_0 + \sum_{j=1}^{k} \beta_j x_j + \sum_{1 \le j < \ell \le k} \beta_{j\ell} x_j x_\ell + \dots + \beta_{1\cdots k}\prod_{j=1}^{k} x_j + \varepsilon \tag{1.1}
# $$
#
# Because $x_j^2 = 1$ at every corner of $\{-1, +1\}^k$, pure quadratic terms $\beta_{jj} x_j^2$
# collapse onto the constant intercept column $\mathbf{1}$ on the factorial corners. Thus the
# $2^k$ subsets $S \subseteq \{1, \dots, k\}$ span all $2^k$ degrees of freedom of the corner
# design.
#
# ### Contrasts, Orthogonal Least Squares, and Sums of Squares
#
# Let $\mathbf{M} \in \{-1, +1\}^{N \times 2^k}$ be the expanded model matrix across $N = r 2^k$
# total observations ( $r \ge 1$ replicates per corner). For every non-empty interaction subset
# $S$, column $\mathbf{m} _S = \prod_{j \in S} \mathbf{x} _j$ satisfies
# $\mathbf{m} _S^{\mathsf{T}}\mathbf{1} = 0$ and $\mathbf{M}^{\mathsf{T}}\mathbf{M} = N\mathbf{I} _{2^k}$.
# Consequently, the scalar contrast $C_S = \mathbf{m} _S^{\mathsf{T}}\mathbf{y}$, the full
# factorial effect $\hat{\tau} _S$, the regression half-effect $\hat{\beta} _S$, and the
# single-degree-of-freedom sum of squares $\mathrm{SS} _S$ are linked by exact algebraic
# identities:
#
# $$
# C_S = \mathbf{m} _S^{\mathsf{T}}\mathbf{y}, \qquad \hat{\tau} _S = \bar{y} _{S+} - \bar{y} _{S-} = \frac{2}{N} C_S = 2\hat{\beta} _S, \qquad \mathrm{SS} _S = \frac{C_S^2}{N} = \frac{N}{4}\hat{\tau} _S^2 \tag{1.2}
# $$
#
# ### Yates' Fast Butterfly Transform
#
# Before writing matrix algebra, observe why Yates' (1937) paper-and-pencil algorithm works
# directly from the pattern of standard order. Because Factor $A$ alternates sign on every row
# (`-1, +1, -1, +1, -1, +1, -1, +1`), pairing adjacent observations `(1, 2), (3, 4), (5, 6), (7, 8)`
# matches runs that share identical $(B, C)$ settings and differ *solely* in $A$:
#
# - **Top half of Pass 1** (pairwise sums $y_{2m+2} + y_{2m+1}$ ): Adding the low $A$ and high $A$
#   yields at each fixed $(B, C)$ setting collapses Factor $A$ out, producing a 4-element table
#   of $(B, C)$ totals ready to be summed and differenced across Factor $B$ in Pass 2.
# - **Bottom half of Pass 1** (pairwise differences $y_{2m+2} - y_{2m+1}$ ): Subtracting low $A$
#   from high $A$ measures the local $A$ step at each of the four $(B, C)$ combinations. When
#   Pass 2 and Pass 3 sum those local $A$ steps together, they accumulate the overall $A$ main
#   effect contrast; when Pass 2 and Pass 3 *difference* those local $A$ steps across $B$ and
#   $C$, they measure how the $A$ step changes with $B$ and $C$ — which is literally the
#   definition of the $AB$, $AC$, and $ABC$ interactions.
#
# Formally, forming $\mathbf{M}^{\mathsf{T}}\mathbf{y}$ by dense matrix multiplication requires
# $O(4^k)$ arithmetic operations, whereas Yates exploited the Kronecker-product factorisation
# $\mathbf{M} _{\text{Yates}} = \bigotimes_{j=1}^{k} \begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$
# when $\mathbf{y}^{(0)} = \mathbf{y}$ is arranged in standard order. Applying $k$ identical
# butterfly passes ( $p = 1, \dots, k$ ) where the top half stores pairwise sums and the bottom
# half stores pairwise differences (second minus first) computes all $2^k$ contrasts in just
# $k 2^k$ additions and subtractions:
#
# $$
# v_m^{(p)} = v_{2m}^{(p-1)} + v_{2m+1}^{(p-1)}, \qquad v_{m + 2^{k-1}}^{(p)} = v_{2m+1}^{(p-1)} - v_{2m}^{(p-1)}, \qquad m = 0, 1, \dots, 2^{k-1} - 1 \tag{1.3}
# $$
#
# After pass $k$, $\mathbf{v}^{(k)}$ contains the exact contrasts $C_S$ ordered by binary bit
# mask (`I, A, B, AB, C, AC, BC, ABC, ...`).
#
# ### Centre-Point Test for Pure Quadratic Curvature
#
# Augmenting $n_f = 2^k$ factorial corner runs (where $x_j^2 = 1$ ) with $n_c \ge 2$ replicated
# centre runs at $\mathbf{x} = \mathbf{0}$ (where $x_j^2 = 0$ ) separates the sum of pure
# quadratic coefficients $\sum_{j=1}^{k} \beta_{jj}$ from the intercept without altering any
# factorial contrast estimate (since $x_j = 0$ adds zero to $\mathbf{m} _S^{\mathsf{T}}\mathbf{y}$ ).
# Under a full second-order response surface, $\mathbb{E}[\bar{y} _f - \bar{y} _c] = \sum_{j=1}^{k}\beta_{jj}$,
# yielding a single-degree-of-freedom $F$ test against the centre-point pure-error variance
# $s_c^2 = \frac{1}{n_c - 1}\sum_{\ell=1}^{n_c}(y_{c,\ell} - \bar{y} _c)^2$:
#
# $$
# \mathrm{SS} _{\text{curv}} = \frac{n_f n_c (\bar{y} _f - \bar{y} _c)^2}{n_f + n_c}, \qquad F_{\text{curv}} = \frac{\mathrm{SS} _{\text{curv}}}{s_c^2} \sim F_{1, n_c - 1} \text{ under } H_0: \sum_{j=1}^{k}\beta_{jj} = 0 \tag{1.4}
# $$
#
# ### Studentized Residuals, Influence, and Miscoded Factor Levels
#
# When a reduced model matrix $\mathbf{M} _r \in \mathbb{R}^{N \times p}$ ( $p < N$, residual
# degrees of freedom $\nu = N - p$ ) is fitted by ordinary least squares, observation $i$ has
# raw residual $e_i = y_i - \hat{y} _i$ and hat-matrix leverage
# $h_{ii} = [\mathbf{M} _r(\mathbf{M} _r^{\mathsf{T}}\mathbf{M} _r)^{-1}\mathbf{M} _r^{\mathsf{T}}] _{ii}$.
# Because $\operatorname{Var}(e_i) = \sigma^2(1 - h_{ii})$, gross execution errors are
# diagnosed via the internally studentized residual $r_i$, the externally studentized
# (leave-one-out deleted) residual $t_i$, and Cook's influence distance $D_i$:
#
# $$
# r_i = \frac{e_i}{s\sqrt{1 - h_{ii}}}, \qquad t_i = r_i \sqrt{\frac{\nu - 1}{\nu - r_i^2}}, \qquad D_i = \frac{r_i^2}{p}\frac{h_{ii}}{1 - h_{ii}} \tag{1.5}
# $$
#
# For self-study and routine plant diagnostics, interpret the four quantities in equation (1.5)
# using clear physical meanings and practical rules of thumb:
#
# - **Hat-matrix leverage** $h_{ii} \in (0, 1)$: Quantifies how strongly run $i$'s coordinates in
#   factor space pull the fitted prediction $\hat{y} _i$ toward $y_i$. Because
#   $\sum_{i=1}^{N} h_{ii} = p$, the average leverage across all $N$ runs is $p / N$ (and on an
#   orthogonal $N$ run factorial subset model with $p$ columns, every corner shares uniform
#   leverage $h_{ii} = p / N$ ). Points with $h_{ii} > 2p / N$ sit at geometric extremes where a
#   recording error exerts heavy torque on the regression plane.
# - **Internally studentized residual** $r_i$: Scales the raw residual $e_i$ by its estimated
#   standard deviation $s\sqrt{1 - h_{ii}}$. Roughly $95\text{ \%}$ of clean Gaussian runs lie
#   within $\lvert r_i \rvert \le 2.0$. However, because a single gross blunder inflates the
#   pooled residual scale $s$ appearing in its own denominator, $r_i$ is bounded above by
#   $\sqrt{\nu}$ and partially masks severe single-run outliers.
# - **Externally studentized (deleted R-student) residual** $t_i$: Replaces $s$ with the
#   leave-one-out standard error $s_{(-i)}$ computed *after deleting run* $i$, so an outlier
#   cannot inflate its own yardstick. Under clean Gaussian noise, $t_i$ follows an exact Student
#   $t_{\nu - 1}$ distribution; **practical rule of thumb:** $\lvert t_i \rvert > 3.0$ flags
#   a prime candidate execution blunder or transcription slip that warrants checking physical
#   batch logs before trusting the model.
# - **Cook's influence distance** $D_i$: Multiplies squared residual discrepancy $r_i^2 / p$ by
#   the leverage ratio $h_{ii} / (1 - h_{ii})$ to measure how far the entire fitted coefficient
#   vector shifts if run $i$ is omitted. **Practical threshold:** values exceeding $D_i > 4 / N$
#   merit close inspection, and $D_i > 0.5$ signals substantial single-run influence on the model.
#
# If plant logs reveal that run $i^{\ast}$ was physically executed with factor $j^{\ast}$ at
# $-x_{i^{\ast}, j^{\ast}}$ rather than $x_{i^{\ast}, j^{\ast}}$, replacing row $i^{\ast}$ in
# the corrected model matrix $\mathbf{M} _c$ destroys pairwise column orthogonality:
#
# $$
# (\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c)_{S, S'} = N\delta_{S,S'} + \Delta_{S,S'}(i^{\ast}, j^{\ast}) \neq N\mathbf{I} _p, \qquad \hat{\boldsymbol{\beta}} _c = (\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c)^{-1}\mathbf{M} _c^{\mathsf{T}}\mathbf{y} \tag{1.6}
# $$
#
# Whenever column $S$ contains factor $j^{\ast}$ and column $S'$ does not, flipping
# $x_{i^{\ast}, j^{\ast}}$ shifts column $S$'s sum from $0$ to $\pm 2$ (centred sum of squares
# $N - 4/N$, or $15.75$ at $N = 16$ ) and shifts the inner product between $S$ and $S'$ from $0$
# to $\pm 2$. On an $N = 16$ corner design, this induces an exact off-diagonal Pearson
# correlation of $\lvert r \rvert = 2 / \sqrt{16 \times 15.75} = 1 / \sqrt{63} \approx 0.1260$
# (whereas on $N = 8$ runs the uncentred inner-product ratio reaches $2 / 8 = 0.25$ ). Simple
# contrast division $\frac{2}{N}\mathbf{M} _c^{\mathsf{T}}\mathbf{y}$ is therefore biased on the
# non-orthogonal design, whereas full least-squares inversion (1.6) unentangles the correlated
# columns cleanly.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $T, C, K$ | Pilot-plant temperature, concentration, and catalyst grade | $^\circ\text{C}$, $\text{wt\%}$, categorical $\{\text{A}, \text{B}\}$ |
# | $x_j$ | Coded factor setting $(u_j - u_{j,0})/\Delta u_j$ | Dimensionless, $\{-1, +1\}$ (or $0$ at centre) |
# | $C_S, \hat{\tau} _S, \hat{\beta} _S$ | Orthogonal contrast, full effect, and regression half-effect for word $S$ | Response units (e.g., % yield) |
# | $\mathrm{SS} _S, \mathrm{SS} _{\text{curv}}$ | Single-df contrast sum of squares and pure-quadratic curvature SS | Squared response units |
# | $n_f, n_c, s_c^2$ | Factorial corner run count, centre run count, and centre pure-error variance | Integers $n_f = 2^k, n_c \ge 2$; $(\text{\%})^2$ |
# | $h_{ii}, r_i, t_i, D_i$ | Leverage, standardized residual, deleted R-student residual, Cook's distance | Dimensionless; $0 < h_{ii} < 1$ |
#
# ### Natural-Unit Factor Table and Worked Yates Butterfly Arithmetic
#
# Table 1 lists the complete Box, Hunter, and Hunter (2005, Table 5.2) $2^3$ pilot-plant
# dataset in both natural process units ( $u_T, u_C, u_K$, with midpoints $T_0 = 170~^\circ\text{C}$,
# $\Delta T = 10~^\circ\text{C}$ and $C_0 = 30\text{ wt\%}$, $\Delta C = 10\text{ wt\%}$ ) and
# coded coordinates $(x_T, x_C, x_K)$, together with the three hand-computed Yates butterfly
# passes from equation (1.3):
#
# | Std Run | $T$ ( $^\circ\text{C}$ ) | $C$ ( $\text{wt\%}$ ) | Catalyst $K$ | $(x_T, x_C, x_K)$ | Yield $y$ (%) | Pass 1 | Pass 2 | Pass 3 ( $C_S$ ) | Yates Term | Full Effect $\hat{\tau} _S$ (%) |
# | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
# | 1 | $160$ | $20$ | A | $(-1, -1, -1)$ | $60$ | $132$ | $254$ | $514$ | `I` (Mean) | $514 / 8 = 64.25$ |
# | 2 | $180$ | $20$ | A | $(+1, -1, -1)$ | $72$ | $122$ | $260$ | $+92$ | `T` | $+92 / 4 = +23.00$ |
# | 3 | $160$ | $40$ | A | $(-1, +1, -1)$ | $54$ | $135$ | $+26$ | $-20$ | `C` | $-20 / 4 = -5.00$ |
# | 4 | $180$ | $40$ | A | $(+1, +1, -1)$ | $68$ | $125$ | $+66$ | $+6$ | `TC` | $+6 / 4 = +1.50$ |
# | 5 | $160$ | $20$ | B | $(-1, -1, +1)$ | $52$ | $+12$ | $-10$ | $+6$ | `K` | $+6 / 4 = +1.50$ |
# | 6 | $180$ | $20$ | B | $(+1, -1, +1)$ | $83$ | $+14$ | $-10$ | $+40$ | `TK` | $+40 / 4 = +10.00$ |
# | 7 | $160$ | $40$ | B | $(-1, +1, +1)$ | $45$ | $+31$ | $+2$ | $0$ | `CK` | $0 / 4 = 0.00$ |
# | 8 | $180$ | $40$ | B | $(+1, +1, +1)$ | $80$ | $+35$ | $+4$ | $+2$ | `TCK` | $+2 / 4 = +0.50$ |
#
# Trace all three passes across Table 1 by eye to solidify how the butterfly operates:
#
# 1. **Pass 1** (collapsing and differencing $T$ ): The top four entries are pairwise sums across
#    adjacent low/high temperature runs ( $60+72=132$, $54+68=122$, $52+83=135$, $45+80=125$ );
#    the bottom four entries are pairwise temperature gains at each $(C, K)$ setting
#    ( $72-60=+12$, $68-54=+14$ on Catalyst A; $83-52=+31$, $80-45=+35$ on Catalyst B ).
# 2. **Pass 2** (collapsing and differencing $C$ ): Applying the identical pairwise rule to the
#    Pass 1 column puts four sums in rows 1–4 ( $132+122=254$, $135+125=260$, $12+14=+26$,
#    $31+35=+66$ — note that $+26$ and $+66$ are already the total temperature gains on
#    Catalyst A and Catalyst B ) and four differences in rows 5–8 ( $122-132=-10$,
#    $125-135=-10$, $14-12=+2$, $35-31=+4$ ).
# 3. **Pass 3** (collapsing and differencing $K$ ): One final pass yields the grand sum
#    $254+260=514$ (`I`), the overall temperature contrast $+26+66=+92$ (`T`, dividing by
#    $N/2 = 4$ gives $+23.00\text{ \%}$ ), the overall concentration contrast $-10+(-10)=-20$
#    (`C`, giving $-5.00\text{ \%}$ ), and the temperature-by-catalyst contrast $+66-26=+40$
#    (`TK`, giving $+10.00\text{ \%}$ ). All eight published pilot-plant effects (`T = +23.0,
#    C = -5.0, K = +1.5, TC = +1.5, TK = +10.0, CK = 0.0, TCK = +0.5`) emerge in 24 additions
#    and subtractions without explicitly forming a single interaction column.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement Yates' $O(k 2^k)$ butterfly algorithm, recursive Yates label generation,
# the single-df centre-point curvature $F$ test, and SVD rank-checked least-squares correction
# of a miscoded run in pure NumPy, verifying every output against `engdoe.factorial` and
# `engdoe.analysis` to machine precision.

# %%
def scratch_yates(y_std: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Pure-NumPy Yates butterfly transform and recursive binary-order effect labels."""
    v = np.asarray(y_std, dtype=float).copy()
    n = len(v)
    k = int(round(np.log2(n)))
    assert (1 << k) == n, "Yates transform requires 2^k standard-order observations"
    labels = ["I"]
    for j in range(k):
        v = np.r_[v[0::2] + v[1::2], v[1::2] - v[0::2]]
        letter = chr(65 + j)
        labels = labels + [(nm + letter).replace("I", "") for nm in labels]
    return v, labels


def scratch_curvature_and_miscode(X: np.ndarray, y_fac: np.ndarray, y_ctr: np.ndarray, bad_row: int, bad_col: int) -> dict:
    """Pure-NumPy centre-point curvature F statistic and non-orthogonal SVD refit for a miscoded run."""
    nf, nc = len(y_fac), len(y_ctr)
    ss_curv = nf * nc * float((y_fac.mean() - y_ctr.mean()) ** 2) / (nf + nc)
    s2_pure = float(y_ctr.var(ddof=1))
    # Build 2FI model matrix on corrected design X_corr and solve via SVD
    X_corr = X.astype(float).copy()
    X_corr[bad_row, bad_col] *= -1.0
    M_corr, names_2fi = fa.model_matrix(X_corr, max_order=2)
    U, s, Vt = np.linalg.svd(M_corr, full_matrices=False)
    coef_corr = Vt.T @ ((U.T @ y_fac) / s)
    corr_mat = np.corrcoef(M_corr[:, 1:].T)
    max_off_corr = float(np.max(np.abs(corr_mat - np.eye(M_corr.shape[1] - 1))))
    return {"ss_curv": ss_curv, "F_curv": ss_curv / s2_pure, "effects_corr": 2.0 * coef_corr, "max_corr": max_off_corr}


bhh = models.bhh_pilot_plant()
v_yates, nm_yates = scratch_yates(bhh["y"])
assert nm_yates == fa.yates_names(3)
assert np.allclose(v_yates, fa.yates(bhh["y"]), atol=1e-12)

# Verify Yates contrasts match fa.effects when mapped from Yates order to cardinality order
e_bhh = fa.effects(bhh["X"], bhh["y"])
perm_to_std = [nm_yates.index(nm) for nm in e_bhh["names"][1:]]
assert np.allclose(v_yates[perm_to_std] / 4.0, e_bhh["effects"][1:], atol=1e-12)

# Verify curvature test and miscoded-run refit on reactor_2k4.csv
rc_df = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#")
fac_df = rc_df[rc_df.std_order <= 16].sort_values("std_order")
ctr_df = rc_df[rc_df.std_order > 16]
Xr = fac_df[["temperature", "time", "catalyst", "stirring"]].to_numpy(dtype=float)
yr = fac_df["yield"].to_numpy(dtype=float)
yc = ctr_df["yield"].to_numpy(dtype=float)

sc_diag = scratch_curvature_and_miscode(Xr, yr, yc, bad_row=10, bad_col=0)
ref_curv = fa.curvature_test(Xr, yr, yc)
ref_misc = analysis.miscoded_run_effect(Xr, yr, run=10, factor=0)

assert np.isclose(sc_diag["F_curv"], ref_curv["F"], rtol=1e-12, atol=1e-12)
assert np.allclose(sc_diag["effects_corr"], ref_misc["effects_corrected"], rtol=1e-12, atol=1e-12)
assert np.isclose(sc_diag["max_corr"], ref_misc["max_correlation"], rtol=1e-12, atol=1e-12)
yates_fmt = ", ".join(f"{nm}: {float(val):.1f}" if nm == "I" else f"{nm}: {float(val):+.1f}" for nm, val in zip(nm_yates, v_yates))
print(f"Yates 8-contrast check passed: {{{yates_fmt}}}")
print(f"Curvature F = {sc_diag['F_curv']:.3f}; miscoded-run max off-diagonal |r| = {sc_diag['max_corr']:.4f}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Yates binary order versus cardinality order:**
# >   `fa.yates(y)` returns contrasts ordered by binary bit mask (`I, A, B, AB, C, AC, BC, ABC`),
# >   whereas `fa.model_matrix(X)` orders columns by interaction order (`I, A, B, C, AB, AC, BC, ABC`).
# >   Indexing Yates contrasts without mapping through `fa.yates_names(k)` swaps `AB` (index 3)
# >   with main effect `C` (index 4).
# > - **Yates' algorithm fails silently if runs are out of order or non-orthogonal:**
# >   Equation (1.3) assumes every corner is present exactly once (or averaged over equal
# >   replicates) and sorted strictly by `std_order` rather than chronological `run_order`. If
# >   one run is missing or miscoded as in `reactor_2k4.csv`, contrast projections become
# >   weakly correlated (`max_correlation = 0.1260`, exact $1 / \sqrt{63} \approx 0.13$ on
# >   $N = 16$ runs); always use rank-checked SVD least squares (`linmod.fit` or
# >   `analysis.fit_terms`) whenever exact orthogonality is broken.
# > - **Single-df pure error from only two centre runs:**
# >   With $n_c = 2$ centre points, $s_c^2$ rests on $\nu_c = n_c - 1 = 1$ degree of freedom,
# >   where the $95\text{ \%}$ critical value is $F_{0.95, 1, 1} = 161.45$. Industrial
# >   screening campaigns normally include $n_c = 3$ to $5$ centre points so $\nu_c \ge 2$ and
# >   $F_{0.95, 1, 4} = 7.71$ provides adequate power to detect moderate quadratic curvature.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Three Equivalent Estimators and Geometric Interaction Analysis on the Pilot Plant
#
# We first confirm on the Box, Hunter, and Hunter (2005) pilot-plant dataset that orthogonal
# contrasts (`fa.effects`), Yates' transform (`fa.yates`), and full linear regression
# (`linmod.fit`) produce identical estimates. We then visualise the 8-corner yield geometry
# alongside the conditional natural-unit response profiles for $T \times K$ and $T \times C$.

# %%
M_bhh, names_bhh = fa.model_matrix(bhh["X"])
fit_bhh = linmod.fit(M_bhh, bhh["y"], names_bhh)
yt_bhh = fa.yates(bhh["y"])
yt_map = [fa.yates_names(3).index(nm) for nm in names_bhh[1:]]

bhh_labels = ["T", "C", "K", "TC", "TK", "CK", "TCK"]
rows_bhh = [
    (lbl, c_eff, y_c / 4.0, 2.0 * b_reg)
    for lbl, c_eff, y_c, b_reg in zip(bhh_labels, e_bhh["effects"][1:], yt_bhh[yt_map], fit_bhh["coef"][1:])
]
table(rows_bhh, ["Pilot-Plant Term", "Contrast / 4 (%)", "Yates / 4 (%)", "2 x OLS Coef (%)"], fmt="%.2f")

X_p, y_p = bhh["X"], bhh["y"]
dT_catA = float(y_p[(X_p[:, 0] == 1) & (X_p[:, 2] == -1)].mean() - y_p[(X_p[:, 0] == -1) & (X_p[:, 2] == -1)].mean())
dT_catB = float(y_p[(X_p[:, 0] == 1) & (X_p[:, 2] == 1)].mean() - y_p[(X_p[:, 0] == -1) & (X_p[:, 2] == 1)].mean())
print(
    f"\nConditional temperature yield gain (160 -> 180 deg C): +{dT_catA:.1f} % with Catalyst A "
    f"versus +{dT_catB:.1f} % with Catalyst B (TK interaction = 0.5 x ({dT_catB:.1f} - {dT_catA:.1f}) = +10.0 %)."
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Isometric 2D schematic projection of the 2^3 BHH operating cube with corner yields
dx_depth, dy_depth = 0.36, 0.32


def cube_xy(xt: float, xc: float, xk: float) -> tuple[float, float]:
    u = 0.5 * (xt + 1.0) + 0.5 * (xk + 1.0) * dx_depth
    v = 0.5 * (xc + 1.0) + 0.5 * (xk + 1.0) * dy_depth
    return u, v


corners_2d = [cube_xy(*row) for row in X_p]
for i in range(8):
    for j in range(i + 1, 8):
        if int(np.sum(X_p[i] != X_p[j])) == 1:
            is_back = (X_p[i, 2] == 1) or (X_p[j, 2] == 1)
            axes[0].plot(
                [corners_2d[i][0], corners_2d[j][0]],
                [corners_2d[i][1], corners_2d[j][1]],
                ls="--" if (X_p[i, 2] != X_p[j, 2]) else "-",
                lw=1.35,
                color=COLORS["crimson"] if (X_p[i, 2] == 1 and X_p[j, 2] == 1) else COLORS["cobalt"],
                alpha=0.75 if is_back else 0.95,
                zorder=2,
            )

for (u, v), row, y_val in zip(corners_2d, X_p, y_p):
    col_edge = COLORS["crimson"] if row[2] == 1 else COLORS["cobalt"]
    axes[0].scatter([u], [v], s=235, facecolor="white", edgecolor=col_edge, lw=1.6, zorder=4)
    axes[0].text(u, v, f"{int(y_val)}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=col_edge, zorder=5)

axes[0].annotate("", xy=(0.88, -0.14), xytext=(0.12, -0.14), arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=1.1))
axes[0].text(0.50, -0.24, "$T$: $160 \\rightarrow 180~^\\circ$C", ha="center", va="center", fontsize=8.3)
axes[0].text(-0.14, 0.50, "$C$: $20 \\rightarrow 40$ wt%", ha="center", va="center", rotation=90, fontsize=8.3)
axes[0].text(1.22, 1.44, "Back: Cat B", ha="right", va="center", fontsize=8.0, color=COLORS["crimson"], fontweight="bold")
axes[0].text(0.02, 1.14, "Front: Cat A", ha="left", va="center", fontsize=8.0, color=COLORS["cobalt"], fontweight="bold")
axes[0].set_xlim(-0.26, 1.54)
axes[0].set_ylim(-0.34, 1.56)
axes[0].set_xticks([])
axes[0].set_yticks([])
axes[0].set_xlabel("Projected coded operating cube (yield % at vertices)")
panel_label(axes[0], "(a)", "BHH $2^3$ cube geometry (yield %)")

# Panel (b): Natural-unit T x K (strong interaction) and T x C (parallel) profiles
T_levels = np.array([160.0, 180.0])
for k_lv, lbl_k, col_k, mk in ((-1, "Catalyst A ($K=-1$)", COLORS["cobalt"], "o"), (1, "Catalyst B ($K=+1$)", COLORS["crimson"], "s")):
    means_tk = [y_p[(X_p[:, 0] == s) & (X_p[:, 2] == k_lv)].mean() for s in (-1, 1)]
    axes[1].plot(T_levels, means_tk, marker=mk, ls="-", lw=1.9, color=col_k, label=lbl_k)

for c_lv, lbl_c, col_c in ((-1, "$C = 20$ wt% ($C=-1$)", COLORS["cerulean"]), (1, "$C = 40$ wt% ($C=+1$)", COLORS["coral"])):
    means_tc = [y_p[(X_p[:, 0] == s) & (X_p[:, 1] == c_lv)].mean() for s in (-1, 1)]
    axes[1].plot(T_levels, means_tc, marker="^", ls="--", lw=1.35, color=col_c, label=lbl_c)

axes[1].set_xlabel("Reaction temperature $T$ ($^\\circ$C)")
axes[1].set_ylabel("Mean isolated yield (%)")
axes[1].set_xticks([160.0, 170.0, 180.0])
axes[1].set_xlim(156.5, 183.5)
axes[1].set_ylim(45.0, 86.0)
axes[1].legend(loc="upper left", fontsize=7.5)
panel_label(axes[1], "(b)", "Synergistic TK vs additive TC")

show_figure(fig, "ch01_bhh_cube_interactions")

# %% [markdown]
# ### Diagnosing Curvature and Isolating the Miscoded Plant Run (`reactor_2k4.csv`)
#
# Turning to the 18-run batch reactor qualification log `reactor_2k4.csv` (factors `A` =
# temperature, `B` = reaction time, `C` = catalyst, `D` = stirring speed), we first inspect
# the 16 corner contrasts and test the 2 centre points for pure quadratic curvature. Notice in
# the printed `fa.effects_table(er_raw)` output below that the `t` and `p` columns are
# intentionally blank: on an unreplicated $2^4$ corner design, estimating the grand mean `I`
# plus all 15 factorial contrasts consumes all $16$ observations, leaving $N - p = 0$ residual
# degrees of freedom for a model-free standard error.
#
# To obtain degrees of freedom for residual diagnostics without discarding active physics, we
# call `analysis.select_heredity(Xr, yr, ...)`. As a brief preview of Chapter 02 — where we
# derive unreplicated sparsity inference in full — `select_heredity` uses forward stepwise
# selection constrained by **effect heredity** (an interaction such as `AC` is eligible only
# once a parent main effect enters) to minimise **Mallows'** $C_p$ against Lenth's outlier-robust
# noise scale. Once that sparse 5-parameter model (`I, A, B, C, AC`, leaving $\nu = 16 - 5 = 11$
# residual degrees of freedom) is fitted, we compute studentized residuals and Cook's distances
# (`analysis.residual_diagnostics`), isolate the anomalous run at `std_order = 11`
# (chronological `run_order = 18`), and apply `analysis.miscoded_run_effect` to verify how
# restoring the true executed temperature collapses the residual standard deviation while
# introducing mild off-diagonal predictor correlation (`max_correlation = 0.1260`, or `0.13` to
# two decimal places, exact $1 / \sqrt{63}$ ).

# %%
er_raw = fa.effects(Xr, yr)
print("As-recorded 2^4 corner effects (sorted by magnitude):")
print(fa.effects_table(er_raw, sort=True))

curv = fa.curvature_test(Xr, yr, yc)
print(
    f"\nCentre runs mean: {yc.mean():.2f} % vs factorial corner mean: {yr.mean():.2f} % "
    f"(difference = {curv['difference']:+.2f} %, F = {curv['F']:.2f}, p = {curv['p']:.3f} on 1 and {curv['df_pure']} df)."
)

sel_raw = analysis.select_heredity(Xr, yr, er_raw["names"][1:])
diag_raw = analysis.residual_diagnostics(sel_raw["fit"], fac_df["run_order"].to_numpy())
worst_idx = int(np.argmax(np.abs(diag_raw["standardized"])))
worst_std_order = int(fac_df["std_order"].iloc[worst_idx])

assert worst_std_order == 11
assert abs(diag_raw["standardized"][worst_idx]) > 2.35
assert abs(diag_raw["studentized_external"][worst_idx]) > 3.25

# Refit after correcting temperature (column 0) on row worst_idx (std_order 11)
misc = analysis.miscoded_run_effect(Xr, yr, run=worst_idx, factor=0)
Xr_fixed = Xr.copy()
Xr_fixed[worst_idx, 0] *= -1.0
fit_fixed = analysis.fit_terms(Xr_fixed, yr, sel_raw["terms"])
diag_fixed = analysis.residual_diagnostics(fit_fixed, fac_df["run_order"].to_numpy())

M2_raw, n2_names = fa.model_matrix(Xr, 2)
M2_fix, _ = fa.model_matrix(Xr_fixed, 2)
sd_2fi_raw = float(linmod.fit(M2_raw, yr)["sigma"])
sd_2fi_fix = float(linmod.fit(M2_fix, yr)["sigma"])
assert sd_2fi_fix < 0.75 * sd_2fi_raw

print(
    f"\nOutlier detected at std_order = {worst_std_order} (run_order = {int(fac_df['run_order'].iloc[worst_idx])}): "
    f"standardized r_i = {diag_raw['standardized'][worst_idx]:+.2f}, "
    f"deleted R-student t_i = {diag_raw['studentized_external'][worst_idx]:+.2f}, "
    f"Cook's D_i = {diag_raw['cooks_distance'][worst_idx]:.3f}."
)
print(
    f"2FI model residual SD: {sd_2fi_raw:.2f} % (as recorded) -> {sd_2fi_fix:.2f} % (temperature corrected); "
    f"max |off-diagonal column correlation| = {misc['max_correlation']:.4f}."
)

rows_fix = [
    (t_nm, 2.0 * b_before, 2.0 * se_before, 2.0 * b_after, 2.0 * se_after)
    for t_nm, b_before, se_before, b_after, se_after in zip(
        sel_raw["terms"],
        sel_raw["fit"]["coef"][1:],
        sel_raw["fit"]["se"][1:],
        fit_fixed["coef"][1:],
        fit_fixed["se"][1:],
    )
]
table(
    rows_fix,
    ["Selected Term", "Effect (as recorded, %)", "SE (recorded, %)", "Effect (corrected, %)", "SE (corrected, %)"],
    fmt="%.2f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): Normal Q-Q plot of standardized residuals before and after correcting std_order 11
q_Lim = np.array([-2.15, 2.15])
axes[0].plot(q_Lim, q_Lim, "--", color=COLORS["muted"], lw=1.2, label="Unit-slope normal line")
axes[0].scatter(
    diag_raw["qq_theoretical"],
    diag_raw["qq_sample"],
    color=COLORS["crimson"],
    marker="s",
    s=30,
    alpha=0.85,
    label="As recorded (miscode present)",
)
axes[0].scatter(
    diag_fixed["qq_theoretical"],
    diag_fixed["qq_sample"],
    color=COLORS["cobalt"],
    marker="o",
    s=30,
    alpha=0.90,
    label="After fixing std_order 11",
)
q_worst = float(diag_raw["qq_theoretical"][-1])
r_worst = float(diag_raw["qq_sample"][-1])
axes[0].annotate(
    "std_order 11",
    xy=(q_worst, r_worst),
    xytext=(q_worst - 1.25, r_worst - 0.35),
    fontsize=8.0,
    color=COLORS["crimson"],
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=COLORS["crimson"], lw=1.0),
)
axes[0].set_xlabel("Theoretical standard normal quantile $z_i$ (-)")
axes[0].set_ylabel("Standardized residual $r_i$ (-)")
axes[0].set_xlim(-2.25, 2.25)
axes[0].set_ylim(-2.5, 3.2)
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", "Residual Q-Q before and after fix")

# Panel (b): Standardized residuals across standard run order 1..16
std_idx = fac_df["std_order"].to_numpy()
axes[1].axhline(0.0, color=COLORS["ink"], lw=0.9)
axes[1].axhline(2.0, color=COLORS["muted"], ls=":", lw=1.0)
axes[1].axhline(-2.0, color=COLORS["muted"], ls=":", lw=1.0)
axes[1].vlines(std_idx - 0.14, 0.0, diag_raw["standardized"], color=COLORS["crimson"], lw=1.6)
axes[1].scatter(std_idx - 0.14, diag_raw["standardized"], color=COLORS["crimson"], marker="s", s=26, label="As recorded")
axes[1].vlines(std_idx + 0.14, 0.0, diag_fixed["standardized"], color=COLORS["cobalt"], lw=1.6)
axes[1].scatter(std_idx + 0.14, diag_fixed["standardized"], color=COLORS["cobalt"], marker="o", s=26, label="Temperature corrected")
axes[1].set_xlabel("Standard order corner index (1 to 16)")
axes[1].set_ylabel("Standardized residual $r_i$ (-)")
axes[1].set_xticks(np.arange(1, 17, 2))
axes[1].set_xlim(0.2, 16.8)
axes[1].set_ylim(-2.5, 3.2)
axes[1].legend(loc="upper left", fontsize=7.8)
panel_label(axes[1], "(b)", "Residual spike isolated at run 11")

show_figure(fig, "ch01_reactor_miscoded_diagnostics")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Published benchmark cube diagram (Box, Hunter, and Hunter 2005, Table 5.2):**
#   Each circular vertex badge displays the exact pilot-plant yield (%) at the corresponding
#   $(T, C, K)$ corner, with Catalyst A ( $K = -1$ ) on the cobalt front face and Catalyst B
#   ( $K = +1$ ) on the crimson back face. Comparing right-minus-left differences on the front
#   face ( $72 - 60 = +12\text{ \%}$ and $68 - 54 = +14\text{ \%}$ ) against those on the back
#   face ( $83 - 52 = +31\text{ \%}$ and $80 - 45 = +35\text{ \%}$ ) reveals visually why
#   temperature and catalyst cannot be interpreted independently.
# - **Figure 1(b) — Conditional interaction profiles (published benchmark means):**
#   The solid cobalt and crimson lines diverge sharply from $160~^\circ\text{C}$ to
#   $180~^\circ\text{C}$ (slopes $+13.0\text{ \%}$ versus $+33.0\text{ \%}$ ), encoding the
#   $+10.0\text{ \%}$ `TK` interaction: Catalyst B appears inferior at $160~^\circ\text{C}$
#   ( $48.5\text{ \%}$ versus $57.0\text{ \%}$ ) yet superior at $180~^\circ\text{C}$
#   ( $81.5\text{ \%}$ versus $70.0\text{ \%}$ ). By contrast, the dashed cerulean and coral
#   concentration lines remain nearly parallel (`TC = +1.5 %`), showing an almost purely
#   additive $-5.0\text{ \%}$ concentration penalty across both temperatures.
# - **Figure 2(a,b) — Synthetic diagnostic recovery (`reactor_2k4.csv`):**
#   In the as-recorded fit (crimson squares), `std_order = 11` (`run_order = 18`, logged as
#   $x_A = -1, x_B = +1, x_C = -1, x_D = +1$ with yield $73.65\text{ \%}$ ) produces an
#   internally studentized residual of $+2.40$ and an externally studentized R-student residual
#   of $+3.30$ (exceeding our $\lvert t_i \rvert > 3$ blunder threshold, with Cook's
#   $D_{11} = 0.521 > 4 / 16 = 0.25$ ). Flipping $x_A$ on that run to $+1$ (the true executed
#   temperature) eliminates the $+2.40$ outlier spike: the 16 corrected standardized residuals
#   now span $[-2.16, +1.47]$ (with `std_order = 6` at $r_6 = -2.15$ and zero externally
#   studentized residuals exceeding $\lvert t_i \rvert > 2.6$ ), cutting the active-model effect
#   standard errors from $0.89\text{ \%}$ to $0.63\text{ to }0.64\text{ \%}$ and shifting the
#   estimated temperature effect upward by $+0.59\text{ \%}$ toward the underlying generator's
#   $+12.00\text{ \%}$.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Analytical Cause | Statistical Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Reporting main effects when an interaction dominates** | Summarising BHH pilot plant as "Catalyst B adds $+1.5\text{ \%}$ yield" | Misleads plant engineers at $160~^\circ\text{C}$ where Catalyst B *loses* $8.5\text{ \%}$ yield | Always plot two-factor interaction profiles whenever $\lvert\hat{\tau} _{j\ell}\rvert$ rivals main effects |
# | **Deleting an outlier instead of auditing run logs** | Dropping `std_order 11` without checking operator batch sheets | Throws away $1/16$ of the experimental budget and inflates variance unnecessarily | Cross-check large deleted R-student residuals ( $\lvert t_i\rvert > 3$ ) against physical controller logs first |
# | **Applying contrast division after fixing a miscoded run** | Computing $\frac{2}{N}\mathbf{M} _c^{\mathsf{T}}\mathbf{y}$ when $\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c \neq N\mathbf{I}$ | Off-diagonal correlation ( $\lvert r\rvert = 1/\sqrt{63} \approx 0.1260$ on $N = 16$ ) biases main-effect and interaction estimates | Refit via SVD-checked least squares (`linmod.fit` or `analysis.fit_terms`) whenever orthogonality is lost |
# | **Passing `run_order` vector directly to `fa.yates`** | Forgetting to sort observations by `std_order` before calling Yates | Scrambles butterfly pairs and assigns arbitrary combinations of responses to effect names | Sort strictly by `std_order` before Yates, or use `fa.effects(X, y)` which projects against explicit $\mathbf{X}$ rows |
#
# ### Key Takeaways
#
# - **Three routes, one geometry:** On any complete orthogonal $2^k$ design, high-minus-low
#   face averages, Yates' $O(k 2^k)$ butterfly passes, and doubled least-squares coefficients
#   yield identical effect estimates with $\operatorname{SE}(\hat{\tau} _S) = 2\sigma / \sqrt{N}$.
# - **Large interactions override marginal main effects:** Whenever $\tau_{j\ell}$ is active,
#   state conditional effects of factor $j$ at each level of factor $\ell$ rather than quoting
#   $\tau_j$ in isolation.
# - **Centre runs provide a cheap curvature alarm:** Replicated runs at $\mathbf{x} = \mathbf{0}$
#   leave orthogonal corner contrasts untouched while testing $\sum \beta_{jj} = 0$ prior to
#   committing to a full response-surface design (Chapters 06–07).
# - **Residual diagnostics turn plant slips into recoverable data:** Externally studentized
#   residuals isolate single-run execution errors without downward variance masking; correcting
#   the design matrix and refitting by least squares salvages the run honestly.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: In the Box-Hunter-Hunter pilot plant, the main effect of Catalyst K is only +1.5 %. Should an engineer drop Catalyst K from the process specification as inert?</strong></summary>
#
# No. Although the marginal main effect of Catalyst K averaged across both temperatures is
# $+1.5\text{ \%}$, the `TK` interaction is $+10.0\text{ \%}$. At $160~^\circ\text{C}$,
# switching from Catalyst A to Catalyst B changes yield by $+1.5 - 10.0 = -8.5\text{ \%}$,
# whereas at $180~^\circ\text{C}$ it changes yield by $+1.5 + 10.0 = +11.5\text{ \%}$ and
# reaches the maximum yield region ( $80\text{ to }83\text{ \%}$ ). Under strong heredity, any
# parent factor participating in a large two-factor interaction must be retained and controlled.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: Why is the externally studentized residual t_i larger in magnitude than the internally studentized residual r_i for a single miscoded run?</strong></summary>
#
# In the internally studentized residual $r_i = e_i / (s\sqrt{1 - h_{ii}})$, the denominator
# $s$ includes observation $i$'s own huge squared residual $e_i^2$, inflating $s$ and partially
# masking the outlier. The externally studentized (deleted R-student) residual
# $t_i = r_i\sqrt{(\nu - 1)/(\nu - r_i^2)}$ replaces $s$ with the leave-one-out standard
# deviation $s_{(-i)}$ computed *without* run $i$, preventing outlier self-masking and
# following an exact Student $t_{\nu - 1}$ null distribution.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: Why does adding 4 centre runs at x = (0, 0, 0) to an 8-run 2^3 factorial not change the standard error of the corner factorial effects when pure error s^2 is already known?</strong></summary>
#
# At the centre point $\mathbf{x} = \mathbf{0}$, every linear and interaction predictor column
# $x_j$ and $x_j x_\ell$ equals $0$. Therefore the diagonal entries of $\mathbf{M}^{\mathsf{T}}\mathbf{M}$
# for all non-intercept factorial columns remain equal to $n_f = 8$ rather than $n_f + n_c = 12$,
# so $\operatorname{Var}(\hat{\tau} _S) = 4\sigma^2 / n_f = \sigma^2 / 2$ depends only on the
# corner run count $n_f$. The centre runs contribute pure-error degrees of freedom
# $\nu_c = n_c - 1$ to *estimate* $\sigma^2$ and test $\sum \beta_{jj} = 0$, not leverage on
# the corner slopes.
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/01_solutions.ipynb).
#
# 1. **[Verify] Replicated pilot-plant standard-error scaling law:**
#    Simulate two independent replicates ( $r = 2$, so $N = 16$ total runs) of the 8-run
#    Box–Hunter–Hunter pilot plant (`models.bhh_pilot_plant()`) across $2{,}500$ Monte Carlo
#    campaigns at two batch-noise levels: $\sigma = 3.0\text{ \%}$ and $\sigma = 6.0\text{ \%}$.
#    Verify using `fa.replicated_effects` that the empirical mean pooled variance $\mathbb{E}[s^2]$
#    agrees with $\sigma^2$ within $3\text{ \%}$ and that the theoretical effect standard error
#    $2\sigma / \sqrt{N}$ equals $1.50\text{ \%}$ at $\sigma = 3.0\text{ \%}$ and $3.00\text{ \%}$
#    at $\sigma = 6.0\text{ \%}$, matching $\sqrt{\mathbb{E}[\operatorname{SE}(\hat{\tau})^2]}$
#    within $2\text{ \%}$.
# 2. **[Diagnose] Bias, precision, and variance-inflation impact of correcting `std_order 11`:**
#    On `reactor_2k4.csv` (16 corner runs), fit the active model `["A", "B", "C", "AC"]` via
#    `analysis.fit_terms` both as recorded and after reversing temperature (`factor = 0`) on
#    `std_order = 11` (0-based sorted corner index `10`). Verify quantitatively that
#    correcting the run lowers residual $\hat{\sigma}$ below $1.30\text{ \%}$ (from above
#    $1.70\text{ \%}$ ), shifts the estimated full `A` effect upward by more than $+0.50\text{ \%}$
#    toward the true $+12.0\text{ \%}$ value, and compute the exact variance inflation factors
#    $\mathrm{VIF} _j = 16 [(\mathbf{M} _c^{\mathsf{T}}\mathbf{M} _c)^{-1}] _{jj}$ induced by
#    the loss of orthogonality.
# 3. **[Extend] From-scratch `replicated_effects` solver and three-replicate verification:**
#    Implement a standalone pure-NumPy function `replicated_effects_scratch(X, Y)` that accepts
#    any $2^k$ design $\mathbf{X}$ and $(2^k \times r)$ replicate matrix $\mathbf{Y}$, builds
#    all $2^k$ interaction columns, computes pooled pure-error variance $s^2$, degrees of
#    freedom $\nu = 2^k(r - 1)$, effect standard error $2\sqrt{s^2 / (2^k r)}$, and Student $t$
#    ratios. Verify exact agreement (`rtol = 1e-12`) against `fa.replicated_effects` on a
#    3-replicate ( $N = 24$ ) pilot-plant dataset.
#
# ### References
#
# - Box, G. E. P., Hunter, J. S., & Hunter, W. G. (2005). *Statistics for Experimenters:
#   Design, Innovation, and Discovery* (2nd ed., Ch. 5, Table 5.2). Wiley.
# - Cook, R. D. (1977). Detection of influential observation in linear regression.
#   *Technometrics*, 19(1), 15–18.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Ch. 6). Wiley.
# - Yates, F. (1937). *The Design and Analysis of Factorial Experiments* (Technical
#   Communication No. 35). Imperial Bureau of Soil Science, Harpenden.
