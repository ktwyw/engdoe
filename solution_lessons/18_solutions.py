# %% [markdown]
# # 18 · Worked Solutions — Space-Filling Designs for Computer Experiments
#
# Companion self-study worked solutions to the exercises in [Chapter 18](../notebooks/18_space_filling_designs_for_computer_experiments.ipynb). Each exercise is written as a step-by-step tutorial progressing from the computational-design goal and mathematical derivation through annotated NumPy/`engdoe.spacefilling` verification code, detailed interpretation of printed benchmarks, and a visual guide to the two-panel diagnostic figure.

# %% [markdown]
# ## Exercise 1 — [Verify] Multi-seed surrogate benchmark across Maximin LHS, Cranley–Patterson shifted Sobol, and Uniform Random designs
#
# ### Problem Goal and Engineering Strategy
#
# A single lucky 32-run random sample can occasionally fit a simulator well, while another random seed leaves a large void right over a nonlinear ridge. To evaluate computer-experiment designs fairly, we benchmark three $n = 32$ run sampling families across $25$ independent random seeds on `models.simulator_5d`: (a) Morris–Mitchell `Maximin LHS`, (b) Cranley–Patterson randomly shifted dyadic `Sobol (N = 32)`, and (c) `Uniform random` Monte Carlo. For every training set, we evaluate true out-of-sample global accuracy on a dense 1,024-point Sobol test grid for both the 21-term 5-D quadratic polynomial and the 4-D active-subspace RBF Gaussian-process surrogate, and compare true global GP error against in-sample Dubrule GP leave-one-out RMSE (`4D-GP LOO`).
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\mathbf{X} \in [0, 1]^{32 \times 5}$ be a training design with deterministic simulator responses $\mathbf{y} = f(\mathbf{X}) \in \mathbb{R}^{32}$, and let $\mathbf{X}_{\text{test}} \in [0, 1]^{1024 \times 5}$ be an independent validation grid.
#
# 1. Cranley–Patterson (1976) randomized QMC shift: A raw Sobol sequence $\mathbf{S}_{32} \in [0, 1)^{32 \times 5}$ is deterministic and starts at $\mathbf{0}$. Drawing a single uniform shift vector $\mathbf{u} \sim \mathcal{U}([0, 1)^5)$ and wrapping modulo $1$ across every row — $\tilde{\mathbf{X}} = (\mathbf{S} _{32} + \mathbf{1} _{32}\mathbf{u}^{\top}) \bmod 1$ — randomizes the point set so every point is marginally $\mathcal{U}([0, 1)^5)$ while preserving dyadic torus balance across seeds.
# 2. 4-D active-subspace RBF Gaussian process and Dubrule's LOO identity: Restricting to the four active coordinates $\mathbf{X}_{:, 1:4}$ (dropping inert $x_5$ ) with regularized kernel matrix $K_{ab} = \exp\left(-\frac{\lVert \mathbf{x} _{a,1:4} - \mathbf{x} _{b,1:4} \rVert_2^2}{2\ell^2}\right) + \eta\delta_{ab}$ ( $\ell = 0.55,   \eta = 10^{-4}$ ), the generalized-least-squares constant mean and dual weight vector are
#
# $$
# \hat{\mu}_{\text{GLS}} = \frac{\mathbf{1}^{\top}\mathbf{K}^{-1}\mathbf{y}}{\mathbf{1}^{\top}\mathbf{K}^{-1}\mathbf{1}}, \qquad \boldsymbol{\alpha} = \mathbf{K}^{-1}(\mathbf{y} - \hat{\mu}_{\text{GLS}}\mathbf{1}).
# $$
#
# Out-of-sample predictions on the 1,024-point test set evaluate $\hat{\mathbf{y}} _{\text{test}} = \hat{\mu} _{\text{GLS}}\mathbf{1} + \mathbf{K} _{\text{test, train}}\boldsymbol{\alpha}$, while Dubrule's (1983) partitioned-inverse shortcut gives all $32$ held-out training residuals in one vector division:
#
# $$
# e_{(-i)}^{\text{GP}} = y_i - \hat{f}_{(-i)}(\mathbf{x}_i) = \frac{\alpha_i}{(\mathbf{K}^{-1})_{ii}}, \qquad \text{LOO-RMSE} = \sqrt{\frac{1}{32}\sum_{i=1}^{32} \left(e_{(-i)}^{\text{GP}}\right)^2}.
# $$
#
# Why can `LOO-RMSE` under-predict true test error on a clustered random sample? When two random points $\mathbf{x} _a \approx \mathbf{x} _b$ land very close together ("twin clustering"), holding $\mathbf{x}_a$ out leaves its twin $\mathbf{x}_b$ right next door, making $e_{(-a)}^{\text{GP}} \approx 0$ artificially small while unprobed voids elsewhere in $[0, 1]^4$ suffer large out-of-sample errors.

# %%
from engdoe import linmod, models, spacefilling as sf

terms_q5 = linmod.polynomial_terms(5, 2)
X_test1024 = sf.sobol(1024, 5)
y_test1024 = np.array([models.simulator_5d(row) for row in X_test1024])
M_test1024 = linmod.polynomial_matrix(X_test1024, terms_q5)
X_test4 = X_test1024[:, :4]


def eval_surrogates(X):
    y = np.array([models.simulator_5d(row) for row in X])
    b_q = np.linalg.lstsq(linmod.polynomial_matrix(X, terms_q5), y, rcond=None)[0]
    quad_test = float(np.sqrt(np.mean((y_test1024 - M_test1024 @ b_q) ** 2)))

    # 4-D active-subspace GP (length_scale = 0.55, nugget = 1e-4): compare 1024-pt global test RMSE vs Dubrule LOO-RMSE
    X4 = X[:, :4]
    sq_d = np.sum((X4[:, None, :] - X4[None, :, :]) ** 2, axis=2)
    K_inv = np.linalg.inv(np.exp(-0.5 * sq_d / (0.55**2)) + 1e-4 * np.eye(len(X)))
    ones = np.ones(len(X))
    mu_g = float((ones @ K_inv @ y) / (ones @ K_inv @ ones))
    alpha = K_inv @ (y - mu_g)
    gp_loo = float(np.sqrt(np.mean((alpha / np.diag(K_inv)) ** 2)))

    K_to = np.exp(-0.5 * np.sum((X_test4[:, None, :] - X4[None, :, :]) ** 2, axis=2) / (0.55**2))
    gp_test = float(np.sqrt(np.mean((y_test1024 - (mu_g + K_to @ alpha)) ** 2)))
    return quad_test, gp_test, gp_loo


base_sob32 = sf.sobol(32, 5)
stats = {"Maximin LHS": [], "Shifted Sobol (N=32)": [], "Uniform random": []}
for seed in range(25):
    stats["Maximin LHS"].append(eval_surrogates(sf.maximin_lhs(32, 5, R(1000 + seed), n_iter=1000)))
    stats["Shifted Sobol (N=32)"].append(eval_surrogates((base_sob32 + R(2000 + seed).random(5)) % 1.0))
    stats["Uniform random"].append(eval_surrogates(R(3000 + seed).random((32, 5))))

summary_rows = []
for nm, vals in stats.items():
    arr = np.array(vals)
    summary_rows.append((nm, arr[:, 0].mean(), arr[:, 0].std(), arr[:, 1].mean(), arr[:, 1].std(), arr[:, 2].mean()))

df_sum = pd.DataFrame(
    summary_rows,
    columns=["design (n=32)", "Quad Test RMSE", "Quad Test SD", "4D-GP Test RMSE", "4D-GP Test SD", "4D-GP LOO"],
)
assert df_sum.loc[0, "Quad Test RMSE"] < df_sum.loc[2, "Quad Test RMSE"], "Maximin LHS must beat random on quadratic test RMSE"
assert df_sum.loc[1, "Quad Test RMSE"] < df_sum.loc[2, "Quad Test RMSE"], "Shifted Sobol must beat random on quadratic test RMSE"
assert df_sum.loc[0, "4D-GP Test RMSE"] < df_sum.loc[2, "4D-GP Test RMSE"], "Maximin LHS must beat random on out-of-sample GP RMSE"
assert df_sum.loc[1, "4D-GP Test RMSE"] < df_sum.loc[2, "4D-GP Test RMSE"], "Shifted Sobol must beat random on out-of-sample GP RMSE"

print("25-seed surrogate RMSE benchmark on models.simulator_5d (n = 32 training runs, 1024-pt test grid):")
print(df_sum.round(3).to_string(index=False))

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# Walk across the columns of the 25-seed benchmark table:
#
# 1. Quadratic surrogate stability (`Quad Test RMSE`): Fitting $21$ quadratic terms to $n = 32$ uniform random points suffers high average error and severe seed-to-seed instability (`2.487 +/- 0.485`) because clustered random points produce ill-conditioned polynomial matrices. Both space-filling designs slash quadratic error and halve its seed-to-seed standard deviation (`Shifted Sobol: 2.018 +/- 0.292`; `Maximin LHS: 2.059 +/- 0.199`).
# 2. **4-D Gaussian-process global accuracy (`4D-GP Test RMSE`):** On the 1,024-point Sobol validation grid, `Shifted Sobol (N=32)` achieves `1.140 +/- 0.177` and `Maximin LHS` achieves `1.142 +/- 0.163`, both cleanly outperforming `Uniform random` at `1.242 +/- 0.230` in both mean error and worst-case spread.
# 3. **The twin-clustering trap in `4D-GP LOO` (`1.350` vs. `1.493` and `1.518`):** Look at the final column. In-sample GP leave-one-out error prints `1.350` on `Uniform random` — *lower* than `1.493` on `Shifted Sobol` and `1.518` on `Maximin LHS`, even though `Uniform random` has the *worst* true global test error (`1.242`). Because `Maximin LHS` pushes every training point far away from its neighbors ( $d_{\min}$ maximized), holding any point out forces the GP to bridge a maximal gap (making LOO slightly conservative), whereas random clusters give closely spaced twins an easy local interpolation shortcut while hiding large empty voids from LOO cross-validation (Santner, Williams, & Notz 2018).

# %% [markdown]
# ## Exercise 2 — [Diagnose] Diagnosing high-dimensional Halton prime correlation striping ( $k = 14, n = 40$ )
#
# ### Problem Goal and Engineering Strategy
#
# Unscrambled Halton sequences work smoothly in $k = 2\text{--}5$ dimensions, tempting engineers to call `sf.halton(n, k)` blindly when screening $k = 14$ finite-element parameters on a tight $n = 40$ run budget. We inspect the 13th and 14th coordinates of `sf.halton(40, 14)` alongside `sf.max_correlation` and compare directly against a 40-run 14-dimensional `sf.maximin_lhs` design.
#
# ### Step-by-Step Mathematical Derivation
#
# Coordinate $j$ of the Halton sequence reflects base $p_j$ digits across the radix point, where the first $14$ primes are $(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, \mathbf{41}, \mathbf{43})$. Look at what happens in bases $p_{13} = 41$ and $p_{14} = 43$ across all $n = 40$ run indices $i \in \{0, 1, \dots, 39\}$:
#
# - Because every index satisfies $0 \le i \le 39 < 41 < 43$, neither base $41$ nor base $43$ ever carries into a second digit. Every index $i$ has the single-digit representation $i = d_0(i) \cdot b^0$ with $d_0(i) = i$.
# - Reflecting that single digit across the radix point yields
#
# $$
# x_{i, 13} = \phi_{41}(i) = \frac{i}{41}, \qquad x_{i, 14} = \phi_{43}(i) = \frac{i}{43} \qquad (i = 0, 1, \dots, 39).
# $$
#
# Eliminating $i = 41 x_{i, 13}$ gives the exact deterministic straight line $x_{i, 14} = \frac{41}{43} x_{i, 13}$, forcing the Pearson linear correlation between columns $13$ and $14$ to be identically $\rho = 1.0000$.

# %%
X_halt14 = sf.halton(40, 14)
X_mm14 = sf.maximin_lhs(40, 14, R(2026), n_iter=3000)

corr_h13_14 = float(np.corrcoef(X_halt14[:, 12], X_halt14[:, 13])[0, 1])
max_c_halt = sf.max_correlation(X_halt14)
max_c_mm = sf.max_correlation(X_mm14)

assert corr_h13_14 > 0.99 and max_c_halt > 0.99, "Unscrambled 14-D Halton at n=40 must exhibit exact linear correlation"
assert max_c_mm < 0.30, "40-run 14-D maximin LHS must keep maximum pairwise column correlation below 0.30"

print(f"Halton (n=40, k=14): Corr(x13 [p=41], x14 [p=43]) = {corr_h13_14:.4f}; overall max |corr| = {max_c_halt:.4f}")
print(f"Maximin LHS (n=40, k=14): overall max |corr| across all 91 column pairs = {max_c_mm:.4f}")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# - Complete column aliasing in 14-D Halton: `Corr(x13, x14) = 1.0000` (and pairs `(x11, x12)` with primes `31, 37` also suffer severe diagonal striping because $40$ barely wraps past $31$ once). Any surrogate or sensitivity analysis fit to `X_halt14` cannot separate the physical effect of parameter $13$ from parameter $14$.
# - Clean 91-pair decorrelation in Maximin LHS: Across all $\binom{14}{2} = 91$ two-dimensional projections, `sf.maximin_lhs(40, 14, ...)` bounds the worst pairwise correlation at *`0.2799` (`< 0.30`)* while maintaining exact $1/40$ stratification on every axis.

# %% [markdown]
# ## Exercise 3 — [Extend] Quasi-Monte Carlo vs. Monte Carlo integration of the 5-D simulator mean
#
# ### Problem Goal and Engineering Strategy
#
# In uncertainty quantification (propagating uniform input uncertainties $\mathbf{x} \sim \mathcal{U}([0, 1]^5)$ through a deterministic PDE code to compute the expected performance $\mu = \int_{[0, 1]^5} f(\mathbf{x}) \mathrm{d}\mathbf{x}$ ), Koksma–Hlawka theory predicts that dyadic quasi-Monte Carlo nets accelerate integration convergence from standard Monte Carlo's $\mathcal{O}(N^{-1/2})$ up to nearly $\mathcal{O}(N^{-1})$. First we derive the exact analytical integral $\mu_{\text{exact}}$ of `models.simulator_5d`, evaluate its special-function term to machine precision via 64-node Gauss–Legendre quadrature, and then compare 20-replicate randomized Sobol (RQMC) against standard Monte Carlo across $N \in \{16, 32, 64, 128, 256, 512\}$.
#
# ### Step-by-Step Mathematical Derivation
#
# Because $f(\mathbf{x}) = 10\sin(\pi x_1 x_2) + 20(x_3 - 0.5)^2 + 5 x_4 + 0 \cdot x_5$ is a sum of terms on disjoint coordinate subsets over the unit hypercube $[0, 1]^5$ (where $\int_0^1 1 \mathrm{d}x_j = 1$ for every absent variable), $\mu_{\text{exact}} = \int_{[0, 1]^5} f(\mathbf{x}) \mathrm{d}\mathbf{x} = I_{12} + I_3 + I_4$ separates into three elementary pieces:
#
# 1. Coupled sinusoidal ridge $I_{12}$: Integrate first over the inner variable $x_2 \in [0, 1]$ holding $x_1 \in (0, 1]$ fixed:
#
# $$
# \int_0^1 \sin(\pi x_1 x_2)  \mathrm{d}x_2 = \left[ -\frac{\cos(\pi x_1 x_2)}{\pi x_1} \right]_{x_2 = 0}^{x_2 = 1} = \frac{1 - \cos(\pi x_1)}{\pi x_1},
# $$
#
# whose removable singularity at $x_1 \to 0$ approaches $0$ smoothly because $1 - \cos(\pi x_1) \sim \frac{1}{2}\pi^2 x_1^2$. Integrating next over $x_1 \in [0, 1]$ and substituting $t = \pi x_1$ ( $\mathrm{d}x_1 = \mathrm{d}t / \pi$, mapping $x_1 \in [0, 1] \to t \in [0, \pi]$ ) yields the entire cosine integral $\operatorname{Cin}(\pi)$:
#
# $$
# I_{12} = 10 \int_0^1 \frac{1 - \cos(\pi x_1)}{\pi x_1}  \mathrm{d}x_1 = \frac{10}{\pi} \int_0^{\pi} \frac{1 - \cos t}{t}  \mathrm{d}t = \frac{10}{\pi}\operatorname{Cin}(\pi).
# $$
#
# 2. Quadratic and linear terms $I_3$ and $I_4$:
#
# $$
# I_3 = 20 \int_0^1 (x_3 - 0.5)^2  \mathrm{d}x_3 = 20 \left[ \frac{(x_3 - 0.5)^3}{3} \right]_0^1 = 20 \left(\frac{1/8 + 1/8}{3}\right) = \frac{5}{3}, \qquad I_4 = 5 \int_0^1 x_4  \mathrm{d}x_4 = \frac{5}{2}.
# $$
#
# Because $(1 - \cos t)/t$ is an entire analytic function (power series $\sum_{m=1}^{\infty} \frac{(-1)^{m-1} t^{2m-1}}{\Gamma(2m + 1)}$ with infinite radius of convergence), 64-node Gauss–Legendre quadrature on $[0, \pi]$ evaluates $I_{12}$ — and hence $\mu_{\text{exact}} = \frac{10}{\pi}\operatorname{Cin}(\pi) + \frac{5}{3} + \frac{5}{2}$ — to full 16-digit IEEE double precision.

# %%
# 64-node Gauss-Legendre exact reference integral for mu_exact
gl_nodes, gl_weights = np.polynomial.legendre.leggauss(64)
t_pts = 0.5 * np.pi * (gl_nodes + 1.0)
w_pts = 0.5 * np.pi * gl_weights
I_12 = float((10.0 / np.pi) * np.sum(w_pts * (1.0 - np.cos(t_pts)) / t_pts))
mu_exact = I_12 + (5.0 / 3.0) + 2.5

ns_qmc = np.array([16, 32, 64, 128, 256, 512])
rmse_mc, rmse_rqmc = [], []
for Nv in ns_qmc:
    base_s = sf.sobol(int(Nv), 5)
    err_mc_sq, err_qmc_sq = [], []
    for rep in range(20):
        g = R(5000 + int(Nv) * 30 + rep)
        X_mc = g.random((int(Nv), 5))
        X_rq = (base_s + g.random(5)) % 1.0
        est_mc = np.mean([models.simulator_5d(row) for row in X_mc])
        est_rq = np.mean([models.simulator_5d(row) for row in X_rq])
        err_mc_sq.append((est_mc - mu_exact) ** 2)
        err_qmc_sq.append((est_rq - mu_exact) ** 2)
    rmse_mc.append(float(np.sqrt(np.mean(err_mc_sq))))
    rmse_rqmc.append(float(np.sqrt(np.mean(err_qmc_sq))))

slope_rqmc = float(np.polyfit(np.log(ns_qmc), np.log(rmse_rqmc), 1)[0])
assert rmse_mc[-1] / rmse_rqmc[-1] > 5.0, "Randomized Sobol QMC must beat MC RMSE by >5x at N = 512"
assert slope_rqmc < -0.85, "Randomized QMC RMSE on smooth integrand must decay near O(N^-1)"

print(f"Exact 5-D simulator integral mu_exact = {mu_exact:.10f} (I_12 = {I_12:.6f}, I_3 + I_4 = {5/3 + 2.5:.6f})")
print(f"At N = 512: MC RMSE = {rmse_mc[-1]:.5f} vs Randomized Sobol RMSE = {rmse_rqmc[-1]:.5f} (speedup ratio = {rmse_mc[-1]/rmse_rqmc[-1]:.1f}x, QMC log-slope = {slope_rqmc:.2f})")

# 2-panel publication figure: (a) 14-D Halton prime striping vs Maximin LHS; (b) QMC vs MC integration convergence
fig, axes = figure(1, 2, width=8.4, height=3.7)

axes[0].scatter(
    X_halt14[:, 12],
    X_halt14[:, 13],
    s=38,
    marker="s",
    color=COLORS["crimson"],
    edgecolors=COLORS["ink"],
    lw=0.5,
    label=f"Halton ($p=41,43$, $\\rho={corr_h13_14:.2f}$)",
)
axes[0].scatter(
    X_mm14[:, 12],
    X_mm14[:, 13],
    s=38,
    marker="o",
    color=COLORS["cobalt"],
    edgecolors="white",
    lw=0.5,
    label=f"Maximin LHS ($|\\rho|_{{\\max}}={max_c_mm:.2f}$)",
)
axes[0].set_xlim(-0.04, 1.04)
axes[0].set_ylim(-0.04, 1.04)
axes[0].set_aspect("equal")
axes[0].set_xlabel("13th input $x_{13}$")
axes[0].set_ylabel("14th input $x_{14}$")
axes[0].legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[0], "(a)", "14-D Halton prime collinearity ($n = 40$)")

axes[1].loglog(ns_qmc, rmse_mc, "o--", color=COLORS["coral"], lw=1.7, label="Standard Monte Carlo")
axes[1].loglog(ns_qmc, rmse_rqmc, "D-", color=COLORS["indigo"], lw=1.9, label="Shifted dyadic Sobol (RQMC)")
slope_triangle(axes[1], x0=85.0, y0=0.66, slope=-0.5, width_decades=0.45, label="$-1/2$", above=True)
slope_triangle(axes[1], x0=95.0, y0=0.042, slope=-1.0, width_decades=0.40, label="$-1$", above=False)
axes[1].set_ylim(5e-3, 1.8)
axes[1].set_xticks([16, 32, 64, 128, 256, 512])
axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_xlabel("Simulator evaluations $N$ (dyadic log scale)")
axes[1].set_ylabel("Integration RMSE $|\\hat{\\mu}_N - \\mu_{\\mathrm{exact}}|$")
axes[1].legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"])
panel_label(axes[1], "(b)", "5-D simulator mean: MC vs RQMC")

show_figure(fig, "sol18_halton_striping_and_qmc_convergence")

# %% [markdown]
# ### Walkthrough of Printed Results and Physical Interpretation
#
# - Exact benchmark mean: Combining $I_{12} = \frac{10}{\pi}\operatorname{Cin}(\pi) = 5.246583\dots$ with $I_3 + I_4 = \frac{5}{3} + \frac{5}{2} = 4.166667\dots$ pins $\mu_{\text{exact}} = 9.4132499\dots$.
# - Order-of-magnitude RQMC accuracy gain ( $> 15\times$ smaller RMSE at $N = 512$ ): Across dyadic budgets $N = 16 \to 512$, Cranley–Patterson shifted Sobol decays with fitted log–log slope $\approx -1.01$ ( $\mathcal{O}(N^{-1})$ ), reaching $\text{RMSE} = 0.010$ at $N = 512$ versus $0.163$ for standard Monte Carlo ( $\approx 16\times$ lower error). Because standard Monte Carlo error shrinks only as $N^{-1/2}$, matching a 512-run Sobol estimate by crude Monte Carlo would require $512 \times 16^2 \approx 130{,}000$ CFD runs.
#
# ### Two-Panel Verification Figure Guide
#
# - Panel (a) (Tier 1 high-dimensional projection diagnostic): Plots $(x_{13}, x_{14})$ for $n = 40$ runs in $k = 14$ dimensions. All 40 unscrambled Halton points (crimson squares, primes $41$ and $43$ ) collapse onto the single ray $x_{14} = (41/43)x_{13}$ ( $\rho = 1.00$ ), whereas 14-D Maximin LHS (cobalt circles) fills the entire unit square with $\lvert\rho\rvert_{\max} = 0.28$.
# - Panel (b) (Tier 1 Koksma–Hlawka integration convergence): Plots 20-seed integration RMSE on log–log axes against dyadic sample sizes $N = 16 \dots 512$. Standard Monte Carlo (coral dashed circles) tracks the upper $-1/2$ reference triangle, whereas shifted dyadic Sobol (solid indigo diamonds) tracks the steeper $-1$ reference triangle across the entire range.
