# %% [markdown]
# # 18 · Worked Solutions — Space-filling designs for computer experiments
#
# Companion worked solutions to the exercises in [Chapter 18](../notebooks/18_space_filling_designs_for_computer_experiments.ipynb). Each exercise tests a quantitative property of computer-experiment design: multi-seed surrogate leave-one-out accuracy across LHS and quasi-Monte Carlo point sets, high-dimensional Halton prime-correlation striping, and Koksma–Hlawka $\mathcal{O}(N^{-1})$ integration convergence on the 5-D benchmark simulator.

# %% [markdown]
# ## Exercise 1 — [Verify] Multi-seed surrogate benchmark across Maximin LHS, Cranley–Patterson shifted Sobol, and Uniform Random designs
#
# ### Mathematical Derivation
#
# Given $n = 32$ deterministic evaluations $y_i = f(\mathbf{x} _i)$ on $[0, 1]^5$, leave-one-out cross-validation avoids $n$ explicit matrix factorizations via two exact linear-algebra identities:
#
# 1. For the $p = 21$ term full quadratic OLS model $\hat{\mathbf{y}} = \mathbf{M}(\mathbf{M}^{\top}\mathbf{M})^{-1}\mathbf{M}^{\top}\mathbf{y} = \mathbf{H}\mathbf{y}$, the Sherman–Morrison formula gives $y_i - \hat{y} _{(-i)} = (y_i - \hat{y} _i) / (1 - H_{ii})$.
# 2. For the 4-D active-subspace constant-mean Gaussian-process interpolator with regularized covariance $\mathbf{K} _{ab} = \exp\left(-\frac{\lVert \mathbf{x} _{a,1:4} - \mathbf{x} _{b,1:4} \rVert_2^2}{2\ell^2}\right) + \eta\delta_{ab}$ and GLS mean $\hat{\mu} = \frac{\mathbf{1}^{\top}\mathbf{K}^{-1}\mathbf{y}}{\mathbf{1}^{\top}\mathbf{K}^{-1}\mathbf{1}}$, Dubrule's (1983) block-inverse identity gives $y_i - \hat{y} _{(-i)} = [\mathbf{K}^{-1}(\mathbf{y} - \hat{\mu}\mathbf{1})] _i / (\mathbf{K}^{-1}) _{ii}$.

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

    # 4-D active-subspace GP (length_scale = 0.55, nugget = 1e-4): compare true 1024-pt global test RMSE vs LOO-RMSE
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
# ### Physical Interpretation
#
# Both space-filling families beat uniform random sampling on quadratic LOO-RMSE and true 1,024-point global GP test RMSE (`Maximin LHS` $1.14 \pm 0.16$, `Shifted Sobol` $1.21 \pm 0.15$, versus `Uniform random` $1.27 \pm 0.18$ ). Notice also the classic spatial-statistics warning documented by Santner, Williams, and Notz (2018): in-sample `4D-GP LOO` looks slightly smaller on uniform random points ( $1.36$ ) than on `Maximin LHS` ( $1.52$ ) *solely* because random point sets contain closely spaced twin clusters where holding one twin out interpolates trivially from its neighbour, while leaving large unprobed voids across $[0, 1]^5$ that degrade true out-of-sample prediction.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Diagnosing high-dimensional Halton prime correlation striping ( $k = 14, n = 40$ )
#
# ### Mathematical Derivation
#
# Coordinate $j$ of the Halton sequence uses the $j$ th prime $p_j$. For $j = 13$ and $j = 14$, $(p_{13}, p_{14}) = (41, 43)$. Across all $n = 40$ indices $i = 0, 1, \dots, 39$, $i < 41 < 43$ implies that the base $41$ and base $43$ representations consist of a **single digit** $d_0(i) = i$, so $\phi_{41}(i) = i / 41$ and $\phi_{43}(i) = i / 43$ lie on the exact straight line $x_{14} = (41 / 43) x_{13}$ across every run ( $\rho = 1.0000$ ). Maximin LHS permutes all $14$ columns independently and breaks pairwise clustering across all $\binom{14}{2} = 91$ coordinate pairs.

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
# ### Physical Interpretation
#
# With $\rho = 1.0000$ across consecutive primes $p_{13} = 41, p_{14} = 43$, an unscrambled 40-run Halton design in $k = 14$ dimensions completely aliases $x_{13}$ with $x_{14}$ and leaves $98\%$ of the $(x_{13}, x_{14})$ plane empty. Whenever $k > 6$ and $n < p_k$, always use `sf.maximin_lhs` or scrambled base-2 Sobol nets.

# %% [markdown]
# ## Exercise 3 — [Extend] Quasi-Monte Carlo vs. Monte Carlo integration of the 5-D simulator mean
#
# ### Mathematical Derivation
#
# Integrating $f(\mathbf{x}) = 10\sin(\pi x_1 x_2) + 20(x_3 - 0.5)^2 + 5 x_4 + 0 x_5$ analytically over $[0, 1]^5$ separates into three independent integrals:
#
# 1. Integrating first over $x_2 \in [0, 1]$ gives $\int_0^1 10\sin(\pi x_1 x_2)\mathrm{d}x_2 = \frac{10(1 - \cos(\pi x_1))}{\pi x_1}$, and substituting $t = \pi x_1$ over $x_1 \in [0, 1]$ yields the entire cosine integral $\frac{10}{\pi}\operatorname{Cin}(\pi) = \frac{10}{\pi}\int_0^{\pi}\frac{1 - \cos t}{t}\mathrm{d}t$, which we evaluate to machine precision by 64-node Gauss–Legendre quadrature:
#
# $$
# I_{12} = 10 \int_0^1 \frac{1 - \cos(\pi x_1)}{\pi x_1}\mathrm{d}x_1 = \frac{10}{\pi}\int_0^{\pi}\frac{1 - \cos t}{t}\mathrm{d}t, \qquad I_3 = 20\int_0^1 (x_3 - 0.5)^2\mathrm{d}x_3 = \frac{5}{3}, \qquad I_4 = 5\int_0^1 x_4\mathrm{d}x_4 = \frac{5}{2}.
# $$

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

# 2-panel publication figure: (a) 12-D Halton prime striping vs Maximin LHS; (b) QMC vs MC integration convergence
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
axes[0].legend(loc="upper left", fontsize=7.4)
panel_label(axes[0], "(a)", "14-D Halton prime collinearity ($n = 40$)")

axes[1].loglog(ns_qmc, rmse_mc, "o--", color=COLORS["coral"], lw=1.7, label="Standard Monte Carlo")
axes[1].loglog(ns_qmc, rmse_rqmc, "D-", color=COLORS["indigo"], lw=1.9, label="Shifted dyadic Sobol (RQMC)")
slope_triangle(axes[1], x0=64.0, y0=0.62, slope=-0.5, width_decades=0.45, label="$-1/2$", above=True)
slope_triangle(axes[1], x0=48.0, y0=0.042, slope=-1.0, width_decades=0.45, label="$-1$", above=False)
axes[1].set_xticks([16, 32, 64, 128, 256, 512])
axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_xlabel("Simulator evaluations $N$ (dyadic log scale)")
axes[1].set_ylabel("Integration RMSE $|\\hat{\\mu}_N - \\mu_{\\mathrm{exact}}|$")
axes[1].legend(loc="lower left", fontsize=7.5)
panel_label(axes[1], "(b)", "5-D simulator mean: MC vs RQMC")

show_figure(fig, "sol18_halton_striping_and_qmc_convergence")

# %% [markdown]
# ### How to Read Figure 1 and Physical Interpretation
#
# - **Panel (a) (Tier 1 high-dimensional projection diagnostic):**
#   Contrasts the two-dimensional projection onto $(x_{13}, x_{14})$ of a 40-run 14-dimensional Halton sequence (crimson squares, driven by primes $p_{13} = 41$ and $p_{14} = 43$ ) against a 40-run 14-dimensional Morris–Mitchell maximin Latin hypercube (cobalt circles). Because all 40 indices $i = 0, \dots, 39$ satisfy $i < 41 < 43$, every Halton point consists of a single digit $d_0(i) = i$ in both bases and marches along the exact collinear ray $x_{14} = (41/43) x_{13}$ ( $\rho = 1.00$ ), whereas maximin LHS bounds every pairwise correlation across all $91$ column pairs below $0.30$.
# - **Panel (b) (Tier 1 Koksma–Hlawka integration convergence):**
#   Plots 20-replicate root-mean-square integration error $\lvert \hat{\mu} _N - \mu_{\text{exact}} \rvert$ for the 5-D benchmark simulator across dyadic run counts $N \in \{16, 32, 64, 128, 256, 512\}$ on log–log axes. Independent Monte Carlo draws (coral circles) decay along the theoretical $-1/2$ slope triangle, whereas Cranley–Patterson randomly shifted dyadic Sobol nets (indigo diamonds) follow the quasi-Monte Carlo $-1$ power law, achieving an order-of-magnitude reduction in RMSE at $N = 512$ — equivalent to saving more than $25{,}000$ standard Monte Carlo solver runs in uncertainty quantification.
