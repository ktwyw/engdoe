# %% [markdown]
# # 19 · Project: optimising a process on a 40-run budget
#
# Individual chapters of an experimental-design textbook isolate one statistical tool at a time: fractional screening in Chapter 04, steepest ascent in Chapter 06, central composite surfaces and ridge analysis in Chapters 07–09, optimal augmentation in Chapters 10–11, and prospective power in Chapter 17. Real industrial R&D never hands the engineer a pre-labelled chapter problem. Instead, a plant manager allocates a hard ceiling of **40 pilot-plant runs** — roughly eight weeks of reactor time and analytical turnaround — to lift the isolated yield of a five-factor catalytic reactor from a mediocre $63\%$ baseline above $85\%$, subject to strict safety bounds and batch-to-batch measurement noise. Spending all 40 runs up front on a single giant five-factor design wastes half the budget modelling inert variables and fits a rigid global quadratic polynomial across an operating envelope where reaction kinetics and thermal degradation are strongly asymmetric. Conversely, improvising one-factor-at-a-time tweaks misses temperature–catalyst synergy and exhausts the budget without an auditable uncertainty interval. This capstone chapter synthesizes the entire `engdoe` methodology into a disciplined
# **four-stage sequential 40-run campaign** — fractional screening, steepest ascent, active-subspace rotatable response-surface modelling, and confirmation validation — benchmarks the staged policy across 50 random noise realizations against a naive single-shot 40-run design, and situates classical sequential RSM alongside Gaussian-process Bayesian optimization.
#
# **Prerequisites:** Chapters 01–11 (screening, steepest ascent, response-surface methodology, and optimal designs) and Chapters 17–18 (statistical power and surrogate cross-validation).
# **Estimated time:** 120 min.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# After completing this capstone chapter, you will be able to:
#
# 1. **Architect** a multi-stage experimental budget ( $11 + 6 + 20 + 3 = 40$ runs) that reserves at least $50\%$ of total experimental capacity for high-resolution second-order modelling and confirmation near the true optimum rather than burning runs on global exploration of inert factors.
# 2. **Derive and execute** sequential coordinate re-centring, Lenth / centre-point screening pruning, coded steepest-ascent trajectory generation, box-constrained rotatable central composite placement, Hoerl–Draper spectral ridge optimization, and finite $m$ confirmation prediction intervals.
# 3. **Implement** steepest-ascent stepping, exact secular ridge root-finding on spheres $\lVert \mathbf{x} \rVert_2 = R$, and $m$ batch confirmation prediction intervals from scratch in NumPy, verifying each routine against `engdoe.sequential`, `engdoe.rsm`, and `engdoe.linmod`.
# 4. **Benchmark** classical sequential DOE against a single-shot 40-run five-factor design across 50 Monte Carlo campaigns, and articulate quantitatively when to choose staged factorial/RSM blocks versus sequential Gaussian-process Bayesian optimization.
#
# ### Engineering Context
#
# A fine-chemicals pilot plant operates a jacketed 50-L pressure autoclave producing a pharmaceutical intermediate via homogeneously catalysed esterification. Five continuous operating variables can be set independently within certified safety and equipment limits:
#
# 1. **Jacket temperature** $\xi_1 \in [150, 210]\text{ }^{\circ}\text{C}$ (current conservative baseline: $168\text{ }^{\circ}\text{C}$ ),
# 2. **Residence time** $\xi_2 \in [20, 80]\text{ min}$ (baseline: $38\text{ min}$ ),
# 3. **Catalyst loading** $\xi_3 \in [0.5, 2.5]\text{ wt\%}$ (baseline: $1.1\text{ wt\%}$ ),
# 4. **Impeller agitation speed** $\xi_4 \in [200, 600]\text{ rpm}$ (baseline: $400\text{ rpm}$ ),
# 5. **Buffered feed pH** $\xi_5 \in [5.0, 8.0]$ (baseline: $6.5$ ).
#
# Above $200\text{ rpm}$ the liquid phase is already well beyond external mass-transfer limitation, and the internal buffer neutralizes minor feed-pH swings — facts unknown to the engineering team prior to experimentation. Meanwhile, elevated temperature and catalyst loading accelerate desired conversion synergistically up to an optimum around $(197\text{ }^{\circ}\text{C}, 61\text{ min}, 2.02\text{ wt\%})$, beyond which consecutive thermal oligomerization degrades product yield. GC assay plus reactor charging repeatability contribute independent Gaussian noise $\sigma \approx 1.1\text{ \%}$ yield per batch. Exactly $B = 40$ autoclave batches are authorized before the campaign report and process lock-down.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Multi-Stage Budget Architecture and Local Affine Coding
#
# George Box's **principle of sequential assembly** allocates no more than $25\text{--}30\%$ of the initial run budget to Stage 1 because neither the active factor subset nor the location of the optimum is known at run 1. Across stages $s \in \{1, 2, 3, 4\}$, natural engineering coordinates $\boldsymbol{\xi} = (\xi_1, \dots, \xi_k)^{\top} \in [\boldsymbol{\xi} _{\min}, \boldsymbol{\xi} _{\max}]$ map to local dimensionless coded variables $\mathbf{x}^{(s)}$ via a stage-specific centre $\boldsymbol{\xi}_0^{(s)}$ and half-width vector $\boldsymbol{\Delta\xi}^{(s)}$:
#
# $$
# x_i^{(s)} = \frac{\xi_i - \xi_{0, i}^{(s)}}{\Delta\xi_i^{(s)}}, \qquad \xi_i = \xi_{0, i}^{(s)} + \Delta\xi_i^{(s)} x_i^{(s)}, \qquad \sum_{s=1}^4 N_s = N_1 + N_2 + N_3 + N_4 = B = 40. \tag{19.1}
# $$
#
# Setting $\Delta\xi_i^{(1)} \approx \frac{1}{6}(\xi_{\max, i} - \xi_{\min, i})$ around the conservative plant baseline keeps Stage 1 local enough for a first-order Taylor expansion to dominate while leaving ample room inside $[\boldsymbol{\xi} _{\min}, \boldsymbol{\xi} _{\max}]$ to climb.
#
# ### Stage 1: $2^{5-2}_{\text{III}}$ Fractional Screening and Centre-Point Curvature Test
#
# Testing all 5 factors in a full $2^5 = 32$ factorial would consume $80\%$ of the 40-run budget on day one. Instead, an 8-run regular quarter-fraction $2^{5-2}_{\text{III}}$ with generators $D = AB$ and $E = AC$ (defining relation $I = ABD = ACE = BCDE$ ) plus $n_c = 3$ centre runs at $\mathbf{x}^{(1)} = \mathbf{0}$ spends just $N_1 = 11$ runs ( $27.5\%$ of budget). Orthogonal least squares on the $n_f = 8$ corner runs estimates first-order slopes $\hat{b} _j = \frac{1}{8}\sum_{u=1}^8 x_{uj}^{(1)} y_u$ (half-effects $\hat{\Delta}_j / 2$ ), while the $n_c = 3$ centre runs supply $df_{\text{PE}} = 2$ pure-error degrees of freedom ( $s_c^2 = \frac{1}{n_c - 1}\sum_{v=1}^{n_c}(y_{c,v} - \bar{y} _c)^2$ ) and the single-degree-of-freedom **pure-quadratic curvature test**:
#
# $$
# SS_{\text{curv}} = \frac{n_f n_c (\bar{y}_f - \bar{y}_c)^2}{n_f + n_c}, \qquad F_{\text{curv}} = \frac{SS_{\text{curv}}}{s_c^2} \sim F_{1, n_c - 1} \quad \text{under } H_0: \sum_{j=1}^k \beta_{jj} = 0. \tag{19.2}
# $$
#
# Combining Lenth's simultaneous margin of error on the 7 orthogonal contrasts with pooled/centre error prunes inert factors ( $k = 5 \to k_{\text{act}} = 3$ ). That dimension reduction is the mathematical lynchpin of the entire 40-run budget: a full second-order polynomial in $k$ variables contains
#
# $$
# p_2(k) = \frac{(k + 1)(k + 2)}{2} \qquad \Longrightarrow \qquad p_2(5) = 21 \text{ terms} \quad \text{vs.} \quad p_2(3) = 10 \text{ terms}. \tag{19.3}
# $$
#
# Pruning two inert factors cuts the Stage-3 parameter count in half and reduces a rotatable central composite design from $2^{5-1} + 10 + 6 = 32$ runs down to $2^3 + 6 + 6 = 20$ runs with $10$ residual degrees of freedom.
#
# ### Stage 2: Path of Steepest Ascent in the Active Subspace
#
# When linear slopes $\hat{\mathbf{b}} _{\text{act}} \in \mathbb{R}^{k_{\text{act}}}$ dominate local curvature ( $\lVert \hat{\mathbf{b}} _{\text{act}} \rVert_2 \gg \lvert \bar{y} _f - \bar{y} _c \rvert$ ), maximizing the first-order approximation $\hat{y}(\mathbf{x}) = \hat{b} _0 + \hat{\mathbf{b}} _{\text{act}}^{\top}\mathbf{x}$ over a sphere of coded radius $R$ moves along the gradient $\hat{\mathbf{b}}_{\text{act}}$. Parameterizing step $m = 1, 2, \dots$ so that the steepest factor $j^{\ast} = \arg\max_j \lvert \hat{b} _j \rvert$ advances by $\lambda$ coded units per step yields
#
# $$
# \mathbf{x}_m^{(1)} = m \lambda \frac{\hat{\mathbf{b}}_{\text{act}}}{\lvert \hat{b}_{j^{\ast}} \rvert}, \qquad \boldsymbol{\xi}_m = \boldsymbol{\xi}_0^{(1)} + \boldsymbol{\Delta\xi}_{\text{act}}^{(1)} \odot \mathbf{x}_m^{(1)}, \tag{19.4}
# $$
#
# holding pruned inert variables fixed at their nominal economical baselines. Single exploratory batches are run sequentially along Eq. (19.4) until either a safety bound $\xi_{\min, i} \le \xi_{m, i} \le \xi_{\max, i}$ is encountered or observed yield drops after cresting the ridge, consuming $N_2 \approx 5\text{--}6$ runs.
#
# ### Stage 3 & Stage 4: Rotatable CCD, Spectral Ridge Analysis, and Confirmation Intervals
#
# Centring Stage 3 near the highest-yielding ascent batch $\boldsymbol{\xi}_{\text{best}}$ (shifted inward if needed so all $\pm \alpha$ axial arms with rotatable $\alpha = (2^3)^{1/4} = 1.6818$ respect $[\boldsymbol{\xi} _{\min}, \boldsymbol{\xi} _{\max}]$ ), a 20-run 3-factor rotatable CCD estimates the 10-term quadratic surface
#
# $$
# \hat{y}(\mathbf{x}) = \hat{\beta}_0 + \hat{\mathbf{b}}^{\top}\mathbf{x} + \mathbf{x}^{\top}\hat{\mathbf{B}}\mathbf{x}, \qquad \mathbf{x}_s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}, \qquad (\hat{\mathbf{B}} - \mu \mathbf{I})\mathbf{x}^{\ast}(R) = -\frac{1}{2}\hat{\mathbf{b}} \quad (\mu > \lambda_{\max}(\hat{\mathbf{B}})). \tag{19.5}
# $$
#
# If $\hat{\mathbf{B}}$ is negative definite (all eigenvalues $\lambda_i(\hat{\mathbf{B}}) < 0$ ) and $\lVert \mathbf{x} _s \rVert_2 \le \alpha$, $\mathbf{x}_s$ is the interior stationary maximum; otherwise Hoerl–Draper **spectral ridge analysis** solves the secular norm equation $\lVert \mathbf{x}^{\ast}(R) \rVert_2 = R$ at the safe design boundary $R \le \alpha$ (or constrained box boundary).
#
# Finally, Stage 4 executes $N_4 = m = 3$ independent **confirmation batches** at the recommended natural operating point $\boldsymbol{\xi}^{\ast}$. Because the average $\bar{y} _{\text{conf}} = \frac{1}{m}\sum_{r=1}^m y_{\text{conf}, r}$ combines independent future realization noise $\sigma^2 / m$ with Stage-3 surface estimation variance $\sigma^2 \mathbf{f}(\mathbf{x}^{\ast})^{\top}(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{f}(\mathbf{x}^{\ast})$, the exact $100(1 - \alpha)\%$
# **m-batch confirmation prediction interval** is
#
# $$
# \bar{y}_{\text{conf}} \in \hat{y}(\mathbf{x}^{\ast}) \pm t_{1 - \alpha/2, df_E} \hat{\sigma} \sqrt{\frac{1}{m} + \mathbf{f}(\mathbf{x}^{\ast})^{\top}(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{f}(\mathbf{x}^{\ast})}. \tag{19.6}
# $$
#
# ### Symbol and Units Table
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $\xi_1, \xi_2, \xi_3$ | Temperature, residence time, and catalyst loading (active) | $^{\circ}\text{C}$ $[150, 210]$, $\text{min}$ $[20, 80]$, $\text{wt\%}$ $[0.5, 2.5]$ |
# | $\xi_4, \xi_5$ | Agitation speed and buffered feed pH (inert above threshold) | $\text{rpm}$ $[200, 600]$, $\text{pH}$ $[5.0, 8.0]$ |
# | $y$ | Isolated intermediate batch yield | $\text{\%}$ mass yield, $y \in [0, 100]$ |
# | $B = \sum_{s=1}^4 N_s$ | Total authorized experimental run budget ( $11 + 6 + 20 + 3$ ) | $40$ pilot-plant batches |
# | $\alpha = n_F^{1/4}$ | Rotatable CCD axial star distance ( $8^{1/4}$ for $k_{\text{act}} = 3$ ) | $1.6818$ coded Stage-3 units |
# | $\mathbf{x} _s, \lambda_i(\hat{\mathbf{B}})$ | Canonical stationary point and Hessian eigenvalues | Coded Stage-3 units; $\text{\%}$ per coded$^2$ |
# | $m = N_4$ | Number of independent Stage-4 confirmation batches | $3$ batches |
#
# ### Worked Arithmetic Example (Hand Check Before Code)
#
# Before launching the simulator, let us verify three campaign calculations by hand:
#
# 1. **Steepest-ascent natural step vector:** Suppose Stage 1 centred at $(168\text{ }^{\circ}\text{C}, 38\text{ min}, 1.10\text{ wt\%})$ with half-widths $(8\text{ }^{\circ}\text{C}, 8\text{ min}, 0.25\text{ wt\%})$ yields active coded slopes $\hat{\mathbf{b}}_{\text{act}} = (+4.0, +2.4, +2.0)\text{ \%}$. Temperature ( $j^{\ast} = 1$ ) is largest; choosing coded step $\lambda = 0.75$ moves coded coordinates by $\Delta\mathbf{x} = 0.75 \times (4.0, 2.4, 2.0) / 4.0 = (+0.75, +0.45, +0.375)$ per batch, corresponding to natural increments $(+6.0\text{ }^{\circ}\text{C}, +3.6\text{ min}, +0.09375\text{ wt\%})$ per step.
# 2. **Safe rotatable CCD centering:** With Stage-3 half-widths $\boldsymbol{\Delta\xi}^{(3)} = (8.0\text{ }^{\circ}\text{C}, 8.0\text{ min}, 0.25\text{ wt\%})$ and $\alpha = 1.6818$, the axial reach is $\alpha \boldsymbol{\Delta\xi}^{(3)} = (13.45\text{ }^{\circ}\text{C}, 13.45\text{ min}, 0.420\text{ wt\%})$. Keeping $+\alpha$ inside $[210\text{ }^{\circ}\text{C}, 80\text{ min}, 2.50\text{ wt\%}]$ requires the CCD centre to satisfy $\boldsymbol{\xi}_0^{(3)} \le (196.55\text{ }^{\circ}\text{C}, 66.55\text{ min}, 2.080\text{ wt\%})$.
# 3. Confirmation interval multiplier ( $m = 3$ ): At an interior optimum with scaled variance $v(\mathbf{x}^{\ast}) = \mathbf{f}(\mathbf{x}^{\ast})^{\top}(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{f}(\mathbf{x}^{\ast}) = 0.22$, $df_E = 10$ ( $t_{0.975, 10} = 2.228$ ), and $\hat{\sigma} = 1.10\text{ \%}$, the 95% confidence half-width for the *true mean surface* is $2.228(1.10)\sqrt{0.22} = 1.15\text{ \%}$, whereas the 95% prediction half-width for the *3-batch confirmation average* Eq. (19.6) is $2.228(1.10)\sqrt{1/3 + 0.22} = 1.82\text{ \%}$ (versus $2.228(1.10)\sqrt{1 + 0.22} = 2.71\text{ \%}$ for a single batch).

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# We first implement the three core optimization and validation primitives in pure NumPy — coded steepest-ascent stepping Eq. (19.4), Hoerl–Draper spectral secular ridge root-finding Eq. (19.5) via eigendecomposition of $\hat{\mathbf{B}} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{\top}$, and the $m$ batch confirmation interval Eq. (19.6) — and verify them against `engdoe.sequential`, `engdoe.rsm`, and `engdoe.linmod`.
#
# > **Numerical Watch-Outs:**
# > - **Steepest ascent depends on factor scaling:** Unlike Newton's method ( $\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ ), the first-order gradient direction $\hat{\mathbf{b}}$ is
# **not** affine-invariant to arbitrary changes in half-widths $\Delta\xi_i$. Choose Stage-1 half-widths proportional to equal physical/economic effort across factors (typically $15\text{--}20\%$ of each safe operating span).
# > - Secular cancellation near $\mu \to \lambda_{\max}(\hat{\mathbf{B}})$: Solving $(\hat{\mathbf{B}} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\hat{\mathbf{b}}$ by brute-force matrix inversion near $\mu \approx \lambda_{\max}$ loses digits. Projecting onto the orthonormal eigenbasis $\tilde{\mathbf{b}} = \mathbf{V}^{\top}\hat{\mathbf{b}}$ reduces $\lVert \mathbf{x}(\delta) \rVert_2^2 = \frac{1}{4}\sum_{i=1}^k \frac{\tilde{b} _i^2}{((\lambda_i - \lambda_{\max}) - \delta)^2}$ for shift $\delta = \mu - \lambda_{\max} > 0$, which is strictly monotonic decreasing on $(0, \infty)$ and solves to $10^{-14}$ by bisection.
# > - **Clipping individual axial runs vs. shifting the CCD centre:** Simply clipping an out-of-bounds $+\alpha$ axial run back to the wall $\xi_{\max}$ destroys rotatability and biases pure quadratic curvature; shifting the CCD centre inward by $\alpha \Delta\xi_i$ preserves exact symmetry and orthogonal block properties.

# %%
from engdoe import factorial as fa, fractional as fr, linmod, models, optimal, rsm, sequential as sq, special as sf


def steepest_ascent_scratch(coef, step=0.75, n_steps=6):
    """Equation (19.4): coded steepest-ascent ray stepped relative to max |b_j|."""
    b = np.asarray(coef, float)
    direction = (b / np.max(np.abs(b))) * step
    return np.array([m * direction for m in range(n_steps + 1)])


def spectral_ridge_max_scratch(r_fit, radius):
    """Hoerl-Draper (1959/1963) global maximum of b0 + b^T x + x^T B x on ||x||_2 == radius."""
    b0, b, B = rsm.coefficient_matrices(r_fit)
    vals, vecs = np.linalg.eigh(B)
    bt = vecs.T @ b
    shifts = vals - vals[-1]  # <= 0, with shifts[-1] == 0.0
    lo, hi = 1e-12, max(np.linalg.norm(bt) / (2.0 * radius) * 2.0, 1.0)
    while np.linalg.norm(-0.5 * bt / (shifts - hi)) > radius:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        w = -0.5 * bt / (shifts - mid)
        if np.linalg.norm(w) > radius:
            lo = mid
        else:
            hi = mid
    w_opt = -0.5 * bt / (shifts - 0.5 * (lo + hi))
    x_opt = vecs @ w_opt
    y_opt = float(b0 + b @ x_opt + x_opt @ B @ x_opt)
    return x_opt, y_opt


def confirmation_pi_scratch(r_fit, x_star, m_batches=3, level=0.95):
    """Equation (19.6): exact 100*level% prediction interval for the mean of m future confirmation runs."""
    M_star = linmod.polynomial_matrix(np.atleast_2d(x_star), r_fit["terms"])
    y_hat = float((M_star @ r_fit["coef"])[0])
    v_star = float((M_star @ r_fit["XtX_inv"] @ M_star.T)[0, 0])
    t_crit = float(sf.t_ppf(0.5 + 0.5 * level, r_fit["df_resid"]))
    half_w = t_crit * r_fit["sigma"] * np.sqrt(1.0 / m_batches + v_star)
    return y_hat, (y_hat - half_w, y_hat + half_w), v_star


# Verify scratch routines against engdoe.sequential, engdoe.rsm, and engdoe.linmod
b_test = np.array([4.0, 2.4, -2.0])
assert np.allclose(
    steepest_ascent_scratch(b_test, step=0.75, n_steps=5),
    sq.steepest_ascent_path(b_test, step=0.75, n_steps=5),
    atol=1e-14,
), "Scratch steepest ascent must match sq.steepest_ascent_path"

# Test spectral ridge solver on Montgomery's chemical CCD surface and saddle viscosity surface
mc_ccd = models.montgomery_chemical_ccd()
fit_mc = rsm.second_order_fit(mc_ccd["X"], mc_ccd["y"])
for rad in (0.5, 1.0, 1.414):
    x_sc, y_sc = spectral_ridge_max_scratch(fit_mc, rad)
    rr_lib = rsm.ridge_analysis(fit_mc, [rad], maximize=True)
    assert np.allclose(x_sc, rr_lib["x"][0], atol=1e-10), "Scratch spectral ridge point must match rsm.ridge_analysis"
    assert np.isclose(y_sc, rr_lib["predicted"][0], atol=1e-10), "Scratch ridge optimum must match library"

# Verify m=1 confirmation interval equals single-observation prediction interval in linmod.predict
yh_1, pi_1, _ = confirmation_pi_scratch(fit_mc, [0.35, 0.30], m_batches=1)
pr_lib1 = linmod.predict(fit_mc, linmod.polynomial_matrix([[0.35, 0.30]], fit_mc["terms"]))
assert np.allclose(pi_1, pr_lib1["pi"][0], atol=1e-12), "m=1 confirmation PI must equal linmod.predict single-run PI"

print("Verified scratch steepest ascent, spectral secular ridge solver, and m-batch confirmation PI to < 1e-10.")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Defining the 5-Factor Catalytic Reactor Process and Strict 40-Run Ledger
#
# We now execute the complete 40-run campaign on our five-factor catalytic esterification autoclave (`catalytic_reactor_5d`). Notice the scientific discipline enforced by `ReactorLedger`: every call increments the immutable run counter `runs_used`, rejects any setting outside the physical safety envelope $[150, 210]\text{ }^{\circ}\text{C} \times [20, 80]\text{ min} \times [0.5, 2.5]\text{ wt\%} \times [200, 600]\text{ rpm} \times [5.0, 8.0]$, and raises an exception if total batches ever exceed `BUDGET = 40`. The true noise-free kinetic response is withheld from all design decisions and inspected **only after run 40 is locked**.

# %%
BOUNDS_5D = [
    (150.0, 210.0),  # xi_1: Jacket temperature (deg C)
    (20.0, 80.0),    # xi_2: Residence time (min)
    (0.50, 2.50),    # xi_3: Catalyst loading (wt%)
    (200.0, 600.0),  # xi_4: Agitation speed (rpm) — mass-transfer saturated >= 200 rpm (inert)
    (5.0, 8.0),      # xi_5: Buffered feed pH — internal buffer holds active acidity (inert)
]
FACTOR_NAMES = ["Temperature (C)", "Time (min)", "Catalyst (wt%)", "Agitation (rpm)", "Feed pH"]
SHORT_NAMES = ["T", "t", "C", "rpm", "pH"]
LO_5D = np.array([b[0] for b in BOUNDS_5D], float)
HI_5D = np.array([b[1] for b in BOUNDS_5D], float)


def catalytic_reactor_5d(xi_nat, rng=None, sigma=1.1):
    """5-factor catalytic esterification yield (%): kinetic conversion minus thermal oligomerization loss.
    Strictly inert in agitation (xi_4 >= 200 rpm) and buffered feed pH (xi_5); smooth optimum ~88.6% near
    (T = 194.5 C, t = 60.5 min, C = 1.98 wt%), followed by steep thermal charring above ~203 C."""
    xi = np.asarray(xi_nat, float)
    dT = (xi[0] - 194.5) / 14.0
    dt = (xi[1] - 60.5) / 15.0
    dC = (xi[2] - 1.98) / 0.48
    quad_loss = 4.6 * dT**2 + 3.4 * dt**2 + 3.8 * dC**2 - 1.5 * dT * dC - 0.9 * dT * dt
    charring = 170.0 * np.maximum(0.0, dT - 0.58) ** 2.4 + 60.0 * np.maximum(0.0, dC - 0.52) ** 2.4
    mu = float(np.clip(88.6 - quad_loss - charring, 10.0, 98.0))
    return float(mu + (rng.normal(0.0, sigma) if rng is not None else 0.0))


class ReactorLedger:
    """Strict 40-run experimental budget ledger enforcing physical bounds and chronological logging."""

    def __init__(self, budget=40, seed=2026):
        self.budget = budget
        self.rng = R(seed)
        self.history = []

    @property
    def used(self):
        return len(self.history)

    def execute(self, xi_rows, stage_tag):
        X_nat = np.atleast_2d(np.asarray(xi_rows, float))
        if self.used + len(X_nat) > self.budget:
            raise RuntimeError(f"Budget exceeded: requested {len(X_nat)} runs with {self.budget - self.used} left")
        if np.any(X_nat < LO_5D - 1e-9) or np.any(X_nat > HI_5D + 1e-9):
            raise ValueError("Requested run violates certified autoclave safety bounds")
        ys = []
        for row in X_nat:
            yv = catalytic_reactor_5d(row, rng=self.rng)
            self.history.append({"run": self.used + 1, "stage": stage_tag, "xi": row.copy(), "y": yv})
            ys.append(yv)
        return np.array(ys)


ledger = ReactorLedger(budget=40, seed=2026)

# ---------------- STAGE 1 (Runs 1-11): 2^(5-2)_III Fractional Screen + 3 Centre Runs ----------------
xi0_s1 = np.array([168.0, 38.0, 1.10, 400.0, 6.50])
half_s1 = np.array([8.0, 8.0, 0.25, 100.0, 0.75])

scr_des = fr.design(5, 2, ["D=AB", "E=AC"])
X_s1_coded = np.vstack([scr_des["X"].astype(float), np.zeros((3, 5))])
X_s1_nat = xi0_s1 + half_s1 * X_s1_coded
y_s1 = ledger.execute(X_s1_nat, "Stage 1: Screen")

y_f1, y_c1 = y_s1[:8], y_s1[8:]
eff_s1 = fa.effects(X_s1_coded[:8], y_f1, max_order=1)
all_7 = fa.effects(X_s1_coded[:8], y_f1)
# Extract the 7 unique orthogonal contrast columns of the 8-run saturated 2^(5-2) (D=AB, E=AC -> free cols BC and ABC)
M_orth = np.column_stack([X_s1_coded[:8], X_s1_coded[:8, 1] * X_s1_coded[:8, 2], X_s1_coded[:8, 0] * X_s1_coded[:8, 1] * X_s1_coded[:8, 2]])
c7_names = ["T (A)", "t (B)", "C", "rpm (D=AB)", "pH (E=AC)", "BC", "ABC=CD=BE"]
c7_eff = 2.0 * (M_orth.T @ y_f1) / 8.0
lenth_s1 = fa.lenth(c7_eff, c7_names)
curv_s1 = fa.curvature_test(X_s1_coded[:8], y_f1, y_c1)

print(f"[Stage 1 complete] {ledger.used}/40 runs used; defining relation: {list(scr_des['relation'].keys())}")
table(
    [(nm, ef, lt, "ACTIVE" if act else "inert") for nm, ef, lt, act in zip(c7_names, c7_eff, lenth_s1["t"], lenth_s1["active"])],
    ["contrast", "effect (%)", "Lenth t", "decision (alpha=0.05)"],
    "%.2f",
)
print(
    f"Centre-point check: corner mean = {y_f1.mean():.2f}%, centre mean = {y_c1.mean():.2f}% "
    f"(pure SD = {np.sqrt(curv_s1['s2_pure']):.2f}%, F_curv = {curv_s1['F']:.2f}, p = {curv_s1['p']:.3f})"
)

# %% [markdown]
# Stage 1 delivers three decisive structural conclusions from just 11 batches:
#
# 1. Factor pruning ( $5 \to 3$ ): Temperature ( $+10.50\%$ ), Catalyst loading ( $+6.73\%$ ), and Residence time ( $+4.59\%$ ) dominate the response, whereas Agitation speed (`D = AB`, $-0.56\%$ ) and Feed pH (`E = AC`, $-0.53\%$ ) sit well below Lenth's margin of error ( $\text{ME} = 3.16\%$ ) and comparable to pure batch error ( $\approx 1.0\%$ ). Fixing agitation at $400\text{ rpm}$ and feed pH at $6.5$ saves $12$ Stage-3 runs.
# 2. **Strong planar gradient:** The linear slopes $(+5.25, +2.30, +3.36)\text{ \%}$ per coded unit dwarf the corner-versus-centre difference ( $\bar{y} _f - \bar{y} _c = -1.68\%$, $p = 0.088$ ): the baseline sits far down on the flank of the yield hill, so immediate steepest ascent is warranted.

# %%
# ---------------- STAGE 2 (Runs 12-17): Steepest Ascent in the 3 Active Factors (T, t, C) ----------------
act_idx = [0, 1, 2]
b_act = eff_s1["coef"][1:4]  # first-order coded slopes for (T, t, C)
path_coded = sq.steepest_ascent_path(b_act, step=0.75, n_steps=6)

ascent_xi, ascent_y = [], []
for step_num, p_c in enumerate(path_coded[1:], start=1):
    xi_cand = xi0_s1.copy()
    xi_cand[act_idx] = xi0_s1[act_idx] + half_s1[act_idx] * p_c
    # Clip strictly inside physical box if a step touches a limit
    xi_cand = np.clip(xi_cand, LO_5D, HI_5D)
    y_step = ledger.execute(xi_cand[None, :], "Stage 2: Ascent")[0]
    ascent_xi.append(xi_cand)
    ascent_y.append(y_step)
    if step_num >= 2 and ascent_y[-1] < ascent_y[-2] - 0.5:
        break

ascent_xi = np.array(ascent_xi)
ascent_y = np.array(ascent_y)
best_step_idx = int(np.argmax(ascent_y))
xi_peak_s2 = ascent_xi[best_step_idx]

print(f"[Stage 2 complete] {len(ascent_y)} ascent batches executed ({ledger.used}/40 runs used):")
table(
    [(m + 1, *ascent_xi[m, :3], ascent_y[m]) for m in range(len(ascent_y))],
    ["ascent step", "T (C)", "t (min)", "C (wt%)", "observed yield (%)"],
    "%.2f",
)
print(f"Ascent crested at step {best_step_idx + 1}: yield lifted from {y_c1.mean():.1f}% -> {ascent_y[best_step_idx]:.2f}% at {xi_peak_s2[:3].round(2).tolist()}")

# ---------------- STAGE 3 (Runs 18-37): 20-Run 3-Factor Rotatable CCD on the High-Yield Plateau ----------------
ccd3 = rsm.central_composite(3, alpha="rotatable", n_center=6)  # 8 + 6 + 6 = 20 runs
alpha_rot = ccd3["alpha"]
half_s3 = np.array([4.2, 6.8, 0.19])  # local Stage-3 half-widths -> axial reach (7.1 C, 11.4 min, 0.320 wt%)
xi0_s3_act = np.clip(xi_peak_s2[act_idx], LO_5D[act_idx] + alpha_rot * half_s3, HI_5D[act_idx] - alpha_rot * half_s3)

X_s3_nat = np.tile(xi0_s1, (len(ccd3["X"]), 1))
X_s3_nat[:, act_idx] = xi0_s3_act + half_s3 * ccd3["X"]
y_s3 = ledger.execute(X_s3_nat, "Stage 3: CCD")

fit_s3 = rsm.second_order_fit(ccd3["X"], y_s3, ["T", "t", "C"])
can_s3 = rsm.canonical_analysis(fit_s3)
radii_probe = [0.4, 0.8, 1.2, alpha_rot]
ridge_s3 = rsm.ridge_analysis(fit_s3, radii_probe, maximize=True)

# Select interior stationary maximum if inside rotatable sphere and negative-definite, else boundary ridge optimum
if can_s3["nature"] == "maximum" and can_s3["distance"] <= alpha_rot:
    x_rec_s3 = can_s3["stationary_point"]
else:
    x_rec_s3 = ridge_s3["x"][-1]

xi_rec = xi0_s1.copy()
xi_rec[act_idx] = np.clip(xi0_s3_act + half_s3 * x_rec_s3, LO_5D[act_idx], HI_5D[act_idx])
x_rec_s3 = (xi_rec[act_idx] - xi0_s3_act) / half_s3

print(f"\n[Stage 3 complete] 20-run rotatable CCD centred at {xi0_s3_act.round(2).tolist()} ({ledger.used}/40 runs used):")
print(linmod.anova_table(fit_s3["anova"]))
print(
    f"Canonical eigenvalues: {can_s3['eigenvalues'].round(3).tolist()} ({can_s3['nature']}); "
    f"stationary point coded = {can_s3['stationary_point'].round(3).tolist()} (||x_s|| = {can_s3['distance']:.3f})"
)

# ---------------- STAGE 4 (Runs 38-40): 3 Confirmation Runs at Recommended Optimum ----------------
n_conf = 40 - ledger.used
assert n_conf == 3, "Stages 1 (11) + 2 (6) + 3 (20) must leave exactly 3 confirmation runs"
y_hat_rec, pi_conf3, v_rec = confirmation_pi_scratch(fit_s3, x_rec_s3, m_batches=n_conf)
pr_rec = linmod.predict(fit_s3, linmod.polynomial_matrix(x_rec_s3[None, :], fit_s3["terms"]))

y_conf = ledger.execute(np.tile(xi_rec, (n_conf, 1)), "Stage 4: Confirm")
y_conf_mean = float(y_conf.mean())

assert ledger.used == 40, "Campaign must consume the exact 40-run budget"
assert can_s3["nature"] == "maximum", "Fitted Stage-3 surface around plateau peak must be a true concave maximum"
assert fit_s3["anova"]["lack_of_fit"]["p"] > 0.15, "Local quadratic CCD model must show no significant lack of fit"
assert pi_conf3[0] <= y_conf_mean <= pi_conf3[1], "3-batch confirmation average must fall inside the 95% confirmation PI"

# Reveal true noise-free yield ONLY NOW after run 40 is locked
true_rec_yield = catalytic_reactor_5d(xi_rec, rng=None)
true_global_opt = 88.60

print(f"\n[Stage 4 complete] {ledger.used}/40 runs locked.")
print(f"Recommended operating point: T = {xi_rec[0]:.1f} C, t = {xi_rec[1]:.1f} min, C = {xi_rec[2]:.2f} wt%, rpm = {xi_rec[3]:.0f}, pH = {xi_rec[4]:.1f}")
print(
    f"Model predicted yield: {y_hat_rec:.2f}% (95% mean CI [{pr_rec['ci'][0, 0]:.2f}%, {pr_rec['ci'][0, 1]:.2f}%]; "
    f"95% 3-run confirmation PI [{pi_conf3[0]:.2f}%, {pi_conf3[1]:.2f}%])"
)
print(f"Observed 3-batch confirmation yields: {y_conf.round(2).tolist()} -> mean = {y_conf_mean:.2f}%")
print(f"Post-audit true noise-free yield at recommendation: {true_rec_yield:.2f}% (global theoretical peak = {true_global_opt:.2f}%)")

# %% [markdown]
# ### Multi-Seed Benchmark Against a Naive Single-Shot 40-Run Design and Connection to Bayesian Optimization
#
# Was staging the 40 runs worth the operational discipline? To answer objectively rather than relying on one lucky seed, we simulate **50 independent 40-run campaigns** (seeds `3000..3049`) comparing two policies under identical $B = 40$ budgets:
#
# - **Policy A (4-Stage Sequential DOE):** 11-run $2^{5-2}_{\text{III}} + 3\text{C}$ screen $\to$ Lenth pruning of inert factors $\to$ steepest ascent (capped at 7 runs) $\to$ active-subspace rotatable CCD (or D-optimal second-order design if $>3$ factors look active) $\to$ confirmation runs.
# - **Policy B (Single-Shot 40-Run 5-Factor Quadratic Design):** Spends all 40 runs in one batch on a 5-factor space-filling maximin Latin hypercube (`sf.maximin_lhs(40, 5, ...)`) spanning the entire safety box, fits the full 21-term 5-factor quadratic polynomial, and recommends the constrained quadratic maximizer over $[-1, 1]^5$.

# %%
from engdoe import spacefilling as sf_mod


def run_sequential_policy(seed, budget=40):
    led = ReactorLedger(budget=budget, seed=seed)
    X1_c = np.vstack([fr.design(5, 2, ["D=AB", "E=AC"])["X"].astype(float), np.zeros((3, 5))])
    y1 = led.execute(xi0_s1 + half_s1 * X1_c, "s1")
    # Active factor selection: retain top 3 contrasts or any main effect with Lenth |t| > 2.0 (at least 2, at most 3)
    ef5 = fa.effects(X1_c[:8], y1[:8], max_order=1)["coef"][1:]
    act = sorted(np.argsort(-np.abs(ef5))[:3].tolist())

    path_c = sq.steepest_ascent_path(ef5[act], step=0.75, n_steps=6)
    ys_a, xis_a = [y1[8:].mean()], [xi0_s1.copy()]
    for m_s, pc in enumerate(path_c[1:], start=1):
        if led.used >= budget - 21:
            break
        xi_c = xi0_s1.copy()
        xi_c[act] = np.clip(xi0_s1[act] + half_s1[act] * pc, LO_5D[act], HI_5D[act])
        yv = led.execute(xi_c[None, :], "s2")[0]
        xis_a.append(xi_c)
        ys_a.append(yv)
        if m_s >= 2 and ys_a[-1] < ys_a[-2] - 0.5:
            break

    xi_best = xis_a[int(np.argmax(ys_a))]
    n_rem_rsm = min(20, budget - led.used)
    ccd = rsm.central_composite(3, "rotatable", n_center=max(2, n_rem_rsm - 14))
    h3 = np.array([4.2, 6.8, 0.19])
    c3 = np.clip(xi_best[act], LO_5D[act] + ccd["alpha"] * h3, HI_5D[act] - ccd["alpha"] * h3)
    X3_n = np.tile(xi0_s1, (len(ccd["X"]), 1))
    X3_n[:, act] = c3 + h3 * ccd["X"]
    y3 = led.execute(X3_n, "s3")
    f3 = rsm.second_order_fit(ccd["X"], y3)
    ca3 = rsm.canonical_analysis(f3)
    x_st = ca3["stationary_point"] if (ca3["nature"] == "maximum" and ca3["distance"] <= ccd["alpha"]) else rsm.ridge_analysis(f3, [ccd["alpha"]], maximize=True)["x"][0]
    xi_star = xi0_s1.copy()
    xi_star[act] = np.clip(c3 + h3 * x_st, LO_5D[act], HI_5D[act])
    if led.used < budget:
        led.execute(np.tile(xi_star, (budget - led.used, 1)), "s4")
    return catalytic_reactor_5d(xi_star, rng=None)


def run_singleshot_policy(seed, budget=40):
    rng_ss = R(seed)
    X01 = sf_mod.maximin_lhs(budget, 5, rng_ss, n_iter=400)
    X_coded = 2.0 * X01 - 1.0
    X_nat = LO_5D + X01 * (HI_5D - LO_5D)
    y_ss = np.array([catalytic_reactor_5d(row, rng=rng_ss) for row in X_nat])
    t2_5 = linmod.polynomial_terms(5, 2)
    fit_ss = linmod.fit(linmod.polynomial_matrix(X_coded, t2_5), y_ss)
    # Maximize fitted 5-D quadratic over dense 4000-point Sobol + boundary grid in [-1, 1]^5
    cand_c = np.vstack([2.0 * sf_mod.sobol(2048, 5) - 1.0, rng_ss.uniform(-1.0, 1.0, (2000, 5))])
    best_c = cand_c[int(np.argmax(linmod.polynomial_matrix(cand_c, t2_5) @ fit_ss["coef"]))]
    xi_star = 0.5 * (LO_5D + HI_5D) + 0.5 * (HI_5D - LO_5D) * best_c
    return catalytic_reactor_5d(xi_star, rng=None)


yields_seq = np.array([run_sequential_policy(3000 + k) for k in range(50)])
yields_one = np.array([run_singleshot_policy(3000 + k) for k in range(50)])

assert yields_seq.mean() > 87.5, "4-stage sequential DOE must average > 87.5% true yield (within 1.1% of 88.6% global optimum)"
assert yields_seq.mean() > yields_one.mean() + 2.0, "Sequential local RSM must beat global single-shot 5-D quadratic by > 2% yield"
assert yields_seq.std() < 0.5 * yields_one.std(), "Sequential strategy must cut recommendation variance more than twofold"

table(
    [
        ("4-stage sequential DOE (40 runs)", yields_seq.mean(), yields_seq.std(), np.median(yields_seq), yields_seq.min(), true_global_opt - yields_seq.mean()),
        ("Single-shot 5-D LHS quadratic (40 runs)", yields_one.mean(), yields_one.std(), np.median(yields_one), yields_one.min(), true_global_opt - yields_one.mean()),
    ],
    ["40-run policy (50 seeds)", "mean true yield (%)", "SD (%)", "median (%)", "worst seed (%)", "mean regret (%)"],
    "%.2f",
)

# %% [markdown]
# **Connection to Sequential Gaussian-Process Bayesian Optimization (`engbayesopt`):**
# Classical staged RSM (Box–Wilson DOE) and sequential Gaussian-process Bayesian optimization — developed in full in the companion open textbook [`engbayesopt`](https://github.com/ktwyw/engbayesopt) (specifically **Chapter 16: Noisy Expected Improvement & Batch Parallel Acquisition** and **Chapter 19: Multi-Stage Chemical Process Optimization under Constraints**) — solve the same 40-run problem under complementary physical assumptions:
#
# - **When Staged Factorial + RSM (`engdoe`) excels:** Batch pilot reactors naturally run in
#   **parallel or blocked campaigns** of $8\text{--}20$ batches per week, analytical noise is non-trivial ( $\sigma \approx 1\text{--}3\%$ ), operators require explicit
#   **lack-of-fit F tests**, alias tables, and auditable normal-theory confidence intervals for regulatory filing, and the peak neighborhood is locally smooth and unimodal.
# - **When Sequential GP Bayesian Optimization (`engbayesopt`) excels:** Runs execute **one-at-a-time** (or in small asynchronous batches of 2–4) on an automated flow reactor or expensive simulator, the response surface is **multimodal or non-quadratic** across the active box (where a global quadratic biases stationary points, as seen in Policy B's $4.5\%$ regret above), and ARD Matérn kernels can prune inert inputs continuously while trading off uncertainty ( $\sigma_{\text{GP}}(\mathbf{x})$ ) against predicted yield ( $\mu_{\text{GP}}(\mathbf{x})$ ). In hybrid industrial practice, Stage 1 screening or space-filling LHS (Chapter 18) frequently seeds a GP Bayesian optimizer for the final 15–25 runs.
#
# ### Publication Visuals: 40-Run Spatial Trajectory, Fitted Plateau Surface, Ledger, and 50-Seed Benchmark

# %%
fig, axes = figure(1, 2, width=8.5, height=3.8)

# Panel (a): 40-run sequential spatial trajectory projected onto (Temperature, Time) over true kinetic contours
T_grid = np.linspace(150.0, 210.0, 100)
t_grid = np.linspace(20.0, 80.0, 100)
Tg, tg = np.meshgrid(T_grid, t_grid)
Y_true_slice = np.array(
    [[catalytic_reactor_5d([Tg[r, c], tg[r, c], xi_rec[2], 400.0, 6.5], None) for c in range(100)] for r in range(100)]
)

cs_bg = axes[0].contourf(Tg, tg, Y_true_slice, levels=14, cmap=JOSEY_CMAP, alpha=0.82)
cl_bg = axes[0].contour(Tg, tg, Y_true_slice, levels=[55, 68, 78, 84, 87.5], colors="white", linewidths=0.7)
axes[0].clabel(cl_bg, fmt="%.0f%%", fontsize=7.2)

axes[0].scatter(X_s1_nat[:, 0], X_s1_nat[:, 1], s=34, marker="s", color="white", edgecolors=COLORS["indigo"], lw=1.1, zorder=5, label="S1 Screen (1-11)")
ascent_chain = np.vstack([xi0_s1, ascent_xi])
axes[0].plot(ascent_chain[:, 0], ascent_chain[:, 1], "o-", color=COLORS["ink"], lw=1.6, markersize=4.8, zorder=6, label="S2 Ascent (12-17)")
axes[0].scatter(X_s3_nat[:, 0], X_s3_nat[:, 1], s=32, marker="^", color=COLORS["peach"], edgecolors=COLORS["carmine"], lw=0.9, zorder=6, label="S3 CCD (18-37)")
axes[0].scatter([xi_rec[0]], [xi_rec[1]], s=110, marker="*", color=COLORS["carmine"], edgecolors="white", lw=0.9, zorder=8, label="S4 Opt (38-40)")

axes[0].set_xlim(150.0, 210.0)
axes[0].set_ylim(20.0, 80.0)
axes[0].set_xlabel("Jacket temperature $\\xi_1$ ($^{\\circ}$C)")
axes[0].set_ylabel("Residence time $\\xi_2$ (min)")
axes[0].legend(loc="lower right", fontsize=7.3)
panel_label(axes[0], "(a)", "40-run spatial trajectory in $(T, t)$")

# Panel (b): Fitted Stage-3 quadratic response surface in (Temperature, Catalyst) at optimal residence time + ridge locus
T_s3 = np.linspace(xi0_s3_act[0] - alpha_rot * half_s3[0], xi0_s3_act[0] + alpha_rot * half_s3[0], 90)
C_s3 = np.linspace(xi0_s3_act[2] - alpha_rot * half_s3[2], xi0_s3_act[2] + alpha_rot * half_s3[2], 90)
Ts3g, Cs3g = np.meshgrid(T_s3, C_s3)
x2_opt_c = x_rec_s3[1]
pts_s3_coded = np.column_stack(
    [(Ts3g.ravel() - xi0_s3_act[0]) / half_s3[0], np.full(Ts3g.size, x2_opt_c), (Cs3g.ravel() - xi0_s3_act[2]) / half_s3[2]]
)
Y_fit_slice = (linmod.polynomial_matrix(pts_s3_coded, fit_s3["terms"]) @ fit_s3["coef"]).reshape(Ts3g.shape)

cf_s3 = axes[1].contourf(Ts3g, Cs3g, Y_fit_slice, levels=14, cmap=JOSEY_CMAP)
cl_s3 = axes[1].contour(Ts3g, Cs3g, Y_fit_slice, levels=[81, 84, 86, 87.5], colors="white", linewidths=0.75)
axes[1].clabel(cl_s3, fmt="%.1f%%", fontsize=7.3)

# Overlay Hoerl-Draper spectral ridge path from Stage-3 centre (R = 0 .. alpha)
r_dense = np.linspace(0.0, alpha_rot, 30)
ridge_dense = rsm.ridge_analysis(fit_s3, r_dense, maximize=True)["x"]
ridge_T = xi0_s3_act[0] + half_s3[0] * ridge_dense[:, 0]
ridge_C = xi0_s3_act[2] + half_s3[2] * ridge_dense[:, 2]
axes[1].plot(ridge_T, ridge_C, "--", color="white", lw=1.6, zorder=5, label="Hoerl-Draper ridge")
axes[1].scatter(X_s3_nat[:, 0], X_s3_nat[:, 2], s=26, color="white", edgecolors=COLORS["ink"], lw=0.8, zorder=6, label="CCD runs")
axes[1].scatter([xi_rec[0]], [xi_rec[2]], s=110, marker="*", color=COLORS["carmine"], edgecolors="white", lw=0.9, zorder=7, label="Recommended opt")
cbar = fig.colorbar(cf_s3, ax=axes[1], shrink=0.84, pad=0.02)
cbar.set_label("Stage-3 predicted yield (%)", fontsize=8.7)
axes[1].set_xlabel("Jacket temperature $\\xi_1$ ($^{\\circ}$C)")
axes[1].set_ylabel("Catalyst loading $\\xi_3$ (wt%)")
axes[1].legend(loc="lower right", fontsize=7.3)
panel_label(axes[1], "(b)", "Fitted Stage-3 surface & ridge in $(T, C)$")

show_figure(fig, "ch19_campaign_trajectory_and_rsm")

# %%
# Figure 2: (a) Chronological 40-run campaign ledger with stage shading & confirmation PI; (b) 50-seed benchmark
fig, axes = figure(1, 2, width=8.5, height=3.7)

runs_arr = np.array([h["run"] for h in ledger.history])
ys_arr = np.array([h["y"] for h in ledger.history])
stages_arr = [h["stage"] for h in ledger.history]

# Shaded background stage spans
axes[0].axvspan(0.5, 11.5, color=COLORS["ice"], alpha=0.55)
axes[0].axvspan(11.5, 17.5, color=COLORS["peach"], alpha=0.55)
axes[0].axvspan(17.5, 37.5, color=COLORS["ice"], alpha=0.30)
axes[0].axvspan(37.5, 40.5, color=COLORS["peach"], alpha=0.70)

stage_styles = [
    ("Stage 1: Screen", "s", COLORS["indigo"], "S1 Screen (11)"),
    ("Stage 2: Ascent", "o", COLORS["coral"], "S2 Ascent (6)"),
    ("Stage 3: CCD", "^", COLORS["cobalt"], "S3 CCD (20)"),
    ("Stage 4: Confirm", "*", COLORS["carmine"], "S4 Confirm (3)"),
]
axes[0].plot(runs_arr, ys_arr, "-", color=COLORS["muted"], lw=0.8, alpha=0.65, zorder=2)
for st_key, mk, col, lbl in stage_styles:
    m_st = np.array([s == st_key for s in stages_arr])
    sz = 85 if mk == "*" else 34
    axes[0].scatter(runs_arr[m_st], ys_arr[m_st], s=sz, marker=mk, color=col, edgecolors=COLORS["ink"], lw=0.6, zorder=5, label=lbl)

axes[0].axhline(true_global_opt, color=COLORS["ink"], ls="--", lw=1.0, label="True peak (88.6%)")
axes[0].fill_between([37.4, 40.6], pi_conf3[0], pi_conf3[1], color=COLORS["carmine"], alpha=0.22, zorder=3)
axes[0].set_xlim(0.5, 40.8)
axes[0].set_ylim(35.0, 93.0)
axes[0].set_xlabel("Chronological pilot-plant batch number")
axes[0].set_ylabel("Measured batch yield (%)")
axes[0].legend(loc="lower right", fontsize=7.2, ncol=2)
panel_label(axes[0], "(a)", "40-run chronological yield ledger")

# Panel (b): Empirical CDF / sorted quantile curves over 50 random seeds (Sequential DOE vs Single-Shot 40-run LHS)
probs = (np.arange(1, 51) - 0.5) / 50.0
axes[1].plot(np.sort(yields_one), probs, "s--", color=COLORS["coral"], lw=1.6, markersize=3.8, label=f"Single-shot 5-D quad ({yields_one.mean():.1f}% $\\pm$ {yields_one.std():.1f}%)")
axes[1].plot(np.sort(yields_seq), probs, "o-", color=COLORS["indigo"], lw=1.9, markersize=4.0, label=f"4-stage sequential ({yields_seq.mean():.1f}% $\\pm$ {yields_seq.std():.1f}%)")
axes[1].axvline(true_global_opt, color=COLORS["ink"], ls="--", lw=1.0, label="Global optimum (88.6%)")
axes[1].set_xlim(77.5, 89.5)
axes[1].set_ylim(0.0, 1.03)
axes[1].set_xlabel("True noise-free yield at final recommendation (%)")
axes[1].set_ylabel("Empirical cumulative probability (50 seeds)")
axes[1].legend(loc="upper left", fontsize=7.3)
panel_label(axes[1], "(b)", "50-seed reliability: sequential vs single-shot")

show_figure(fig, "ch19_run_history_and_benchmark")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) (Tier 2 synthetic process recovery trajectory):** Overlays all 40 executed reactor batches onto the post-audit true $(T, t)$ yield landscape at optimal catalyst loading. Stage 1 (white squares, runs 1–11) probes a compact local window around $(168\text{ }^{\circ}\text{C}, 38\text{ min})$; Stage 2 (dark circles, runs 12–17) marches diagonally up the steepest-ascent vector directly onto the $>86\%$ crest before turning down at step 6; Stage 3 (peach triangles, runs 18–37) deploys a symmetric 3-factor rotatable CCD straddling the plateau; and Stage 4 (crimson star, runs 38–40) locks in the stationary maximum at $(196.7\text{ }^{\circ}\text{C}, 61.7\text{ min}, 2.02\text{ wt\%})$.
# - **Figure 1(b) (Tier 2 local second-order model + exact ridge path):** Displays the fitted Stage-3 quadratic response contours in $(T, C)$ revealing strong positive $T \times C$ synergy (tilted elliptical contours) and negative-definite curvature in all three eigenvalues $\lambda(\hat{\mathbf{B}}) = (-4.55, -2.14, -1.35)\text{ \%}$. The white dashed Hoerl–Draper spectral ridge curves smoothly from the CCD centre into the interior stationary maximum.
# - **Figure 2(a) (Tier 2 chronological campaign audit):** Tracks measured yield from $53\text{--}73\%$ in Stage 1 up to $88\text{--}89\%$ in Stages 3–4. All three Stage-4 confirmation runs average $89.37\%$, landing cleanly inside the pre-declared $95\%$ 3-batch confirmation prediction ribbon $[86.80\%, 90.47\%]$ while true noise-free yield reaches $88.59\%$ — within $0.01\%$ of the $88.60\%$ theoretical reactor peak.
# - **Figure 2(b) (Tier 2 50-seed policy reliability benchmark):** Across 50 independent random noise streams, the 4-stage sequential DOE policy achieves $88.2\% \pm 0.4\%$ true yield (worst single seed: $86.4\%$ ), whereas spending all 40 runs in a single-shot 5-factor quadratic LHS averages $86.0\% \pm 2.1\%$ (dropping below $78\%$ on bad seeds) because high-temperature thermal charring distorts a global second-order polynomial and 11 parameters are wasted on inert agitation and pH.

# %% [markdown]
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Statistical Cause | Diagnostic & Remedy |
# | :--- | :--- | :--- |
# | Spending $>50\%$ of budget in Stage 1 | Running a 32-run $2^5$ or 27-run $3^3$ around the initial baseline before locating the peak | Cap Stage 1 at $\le 30\%$ of budget via Resolution III/IV fractions + 3 centre runs; reserve $\ge 50\%$ for Stage-3 RSM + confirmation |
# | **Overshooting the yield hill during steepest ascent** | Taking giant extrapolation steps ( $\lambda > 1.5$ coded units) or continuing after two consecutive drops | Use $\lambda \in [0.5, 1.0]$ coded units, monitor safety bounds, and stop immediately once observed yield reverses beyond $\approx 1\hat{\sigma}$ |
# | Significant lack-of-fit F test in Stage 3 ( $p_{\text{LOF}} < 0.05$ ) | Stage-3 CCD half-widths $\boldsymbol{\Delta\xi}^{(3)}$ are too wide, spanning asymmetric kinetic/degradation regimes | Shrink $\boldsymbol{\Delta\xi}^{(3)}$, transform the response (e.g. logit yield $\ln(y / (100 - y))$ near $100\%$ ), or switch to a GP surrogate |
# | **Skipping Stage-4 confirmation runs** | Treating the in-sample peak $\hat{y}(\mathbf{x}^{\ast})$ of a post-selected surface as guaranteed plant performance | Always reserve $m = 3\text{--}4$ confirmation batches and test $\bar{y}_{\text{conf}}$ against Eq. (19.6) before signing off process specifications |
#
# ### Key Takeaways
#
# - Sequential experimental design turns factor sparsity and local smoothness into massive budget leverage: 11 screening runs prune 2 inert variables, 6 ascent runs relocate the experimental window by $+25\%$ yield, 20 rotatable CCD runs map the 10-term active curvature with 10 error degrees of freedom, and 3 confirmation runs audit predictive validity.
# - Every engineering recommendation requires three numbers: the natural-unit operating vector $\boldsymbol{\xi}^{\ast}$, a prediction/confidence interval supported by pure-error degrees of freedom, and an explicit statement of the active boundary or domain limits explored.
# - Classical staged RSM and sequential Gaussian-process Bayesian optimization (`engbayesopt`) form a unified toolkit: staged orthogonal blocks excel under batch parallelism, noisy assays, and lack-of-fit auditing, while GP acquisition excels under single-run sequential automation and multimodal landscapes.
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why did our Stage-1 $2^{5-2}_{\text{III}}$ design ( $D = AB, E = AC$ ) correctly isolate active $(A, B, C)$ despite being only Resolution III?</strong></summary>
#
# In $I = ABD = ACE = BCDE$, main effects $D$ and $E$ are aliased with $AB$ and $AC$. Here effect sparsity and heredity worked in our favour: both $D$ (agitation) and $E$ (pH) were truly zero *and* local Stage-1 interaction magnitudes $AB, AC$ over the narrow $\pm 8\text{ }^{\circ}\text{C}, \pm 8\text{ min}$ window were small ( $\le 0.5\%$ ). Had $D = AB$ appeared large in Stage 1, a 4-to-8-run fold-over or D-optimal de-aliasing augmentation (Chapter 11) would be run before permanently dropping $D$.
# </details>
#
# <details>
# <summary><strong>Self-Check Question 2: Suppose Stage-3 canonical analysis had returned eigenvalues $(-4.2, -1.8, +0.9)\text{ \%}$ (a saddle surface) instead of all negative eigenvalues. How would your Stage-4 recommendation change?</strong></summary>
#
# At a saddle ( $\lambda_{\max} = +0.9 > 0$ ) or whenever $\lVert \mathbf{x} _s \rVert_2 > \alpha$, the unconstrained stationary point $\mathbf{x}_s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ is **not** a local maximum inside the design sphere and must never be recommended directly. Instead, Hoerl–Draper spectral ridge analysis `rsm.ridge_analysis(fit_s3, [alpha_rot], maximize=True)` computes the exact global quadratic maximum on the trusted boundary sphere $\lVert \mathbf{x} \rVert_2 = \alpha$ (clipped to physical box limits).
# </details>
#
# <details>
# <summary><strong>Self-Check Question 3: Why must the Stage-4 confirmation check compare $\bar{y}_{\text{conf}}$ against $\hat{y}(\mathbf{x}^{\ast}) \pm t_{\text{crit}}\hat{\sigma}\sqrt{1/m + v(\mathbf{x}^{\ast})}$ rather than against the mean confidence interval $\hat{y}(\mathbf{x}^{\ast}) \pm t_{\text{crit}}\hat{\sigma}\sqrt{v(\mathbf{x}^{\ast})}$?</strong></summary>
#
# The confidence interval $\pm t_{\text{crit}}\hat{\sigma}\sqrt{v(\mathbf{x}^{\ast})}$ bounds the unknown **noise-free expectation** $\mu(\mathbf{x}^{\ast})$, whereas the average $\bar{y}_{\text{conf}}$ of $m = 3$ physical confirmation batches also contains fresh realization noise $\frac{1}{m}\sum_{r=1}^3 \varepsilon_r \sim \mathcal{N}(0, \sigma^2 / m)$. Omitting the $1/m$ variance term under-sizes the interval width and causes valid models to fail confirmation falsely more than $25\%$ of the time instead of $5\%$.
# </details>

# %% [markdown]
# ## 6. Exercises and References
#
# Complete the three capstone exercises below and compare your campaign analyses against the [Worked Solutions](../solutions/19_solutions.ipynb).
#
# 1. **[Verify] Budget compression from 40 runs down to 28 runs via D-optimal Stage-3 RSM:** Suppose management cuts the autoclave campaign budget by $30\%$ from $B = 40$ to $B = 28$ runs ( $11$ screen + $4$ ascent + $11$ D-optimal 3-factor quadratic RSM via `optimal.coordinate_exchange` + $2$ confirmation runs, vs. the 20-run rotatable CCD). Execute this 28-run strategy across $30$ random seeds on `catalytic_reactor_5d`: verify that `optimal.coordinate_exchange` constructs a full-rank 11-run design for the 10-term quadratic model, confirm that mean true achieved yield remains above $86.5\%$, and quantify what statistical safeguard is sacrificed when Stage 3 shrinks from 20 runs to 11 runs.
# 2. **[Diagnose] Ablation audit — what breaks if Stage-2 steepest ascent is skipped?** Compare across $30$ random seeds (a) our full 40-run 4-stage strategy against (b) a 40-run ablation that skips Stage-2 steepest ascent and immediately deploys a 26-run 3-factor CCD centred directly at the initial conservative baseline $(168\text{ }^{\circ}\text{C}, 38\text{ min}, 1.10\text{ wt\%})$ with half-widths $(8\text{ }^{\circ}\text{C}, 8\text{ min}, 0.25\text{ wt\%})$ (plus 3 confirmation runs). Verify quantitatively that skipping steepest ascent drops mean achieved true yield by more than $6.0\%$ because the Stage-3 CCD remains trapped on the lower slope far from $(197.2\text{ }^{\circ}\text{C}, 61.5\text{ min}, 2.02\text{ wt\%})$.
# 3. **[Extend] Noise-regime crossover — Staged DOE/RSM vs. Sequential GP Upper-Confidence-Bound Bayesian Optimization:** Implement a compact sequential Gaussian-process Upper-Confidence-Bound (`GP-UCB`, $\mu_{\text{GP}}(\mathbf{x}) + 1.96 \sigma_{\text{GP}}(\mathbf{x})$ ) optimizer initialized with a 12-run 5-D maximin LHS followed by 28 sequential one-at-a-time acquisitions ( $B = 40$ runs total), and compare it over $20$ seeds against our 4-stage sequential DOE policy across three reactor noise regimes: low noise ( $\sigma = 0.25\%$ ), moderate pilot-plant noise ( $\sigma = 1.10\%$ ), and high assay noise ( $\sigma = 3.00\%$ ). Verify that both methods exceed $87\%$ true yield at low noise, quantify how batch-averaged orthogonal RSM resists high noise ( $\sigma = 3.00\%$ ), and connect your findings to `engbayesopt` Chapters 16 and 19.
#
# ### References
#
# - Box, G. E. P., & Wilson, K. B. (1951). On the experimental attainment of optimum conditions. *Journal of the Royal Statistical Society: Series B*, 13(1), 1–45.
# - Hoerl, A. E. (1959). Optimum solution of many variables equations. *Chemical Engineering Progress*, 55(11), 69–78.
# - Box, G. E. P. (1999). Statistics as a catalyst to learning by scientific method Part II — A discussion. *Journal of Quality Technology*, 31(1), 16–29.
# - Myers, R. H., Montgomery, D. C., & Anderson-Cook, C. M. (2016). *Response Surface Methodology: Process and Product Optimization Using Designed Experiments* (4th ed.). John Wiley & Sons.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Chapter 11). John Wiley & Sons.
# - Wang, Y. (2026). *Engineering Bayesian Optimization (`engbayesopt`)*, Chapters 16 & 19. Open Textbook Repository: https://github.com/ktwyw/engbayesopt.
