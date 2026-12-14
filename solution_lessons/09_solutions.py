# %% [markdown]
# # 09 · Worked Solutions — Canonical and Ridge Analysis
#
# Companion self-study worked solutions for [Chapter 09 — Canonical Analysis, Ridge Analysis, and Stationary-Point Uncertainty](../notebooks/09_canonical_and_ridge_analysis.ipynb). Every exercise builds from the engineering goal and spectral/Lagrangian derivation through annotated NumPy verification (`assert` checks) to a detailed walkthrough of the printed tables and two-panel diagnostic figure.

# %% [markdown]
# ## Exercise 1 — [Verify] Canonical Eigenvector Cross-Sections of the Polymer Viscosity Saddle
#
# ### Problem Goal and Engineering Strategy
#
# A 10-parameter quadratic model in three variables ( `viscosity_ccd.csv`: temperature $T$, shear rate $S$, additive $A$ ) is hard to picture directly, yet canonical analysis predicts that slicing the surface along any unit eigenvector $\mathbf{v} _j$ of $\mathbf{B}$ passing through the stationary point $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ collapses all 10 terms into a single pure parabola $\hat{y} _s + \lambda_j t^2$. Our goal is to evaluate full 10-term polynomial predictions (`linmod.predict`) along both the steepest falling eigenvector $\mathbf{v} _1$ ( $\lambda_1 < 0$ ) and the steepest rising eigenvector $\mathbf{v} _3$ ( $\lambda_3 > 0$ ) across $t \in [-1.5, +1.5]$, verify exact machine-precision agreement with $\hat{y} _s + \lambda_j t^2$ and finite-difference curvature $d^2\hat{y}/dt^2 = 2\lambda_j$, and read the eigenvector loadings physically.
#
# ### Step-by-Step Mathematical Derivation
#
# Substitute the ray $\mathbf{x}(t) = \mathbf{x} _s + t\mathbf{v} _j$ ( where $\mathbf{B}\mathbf{v} _j = \lambda_j \mathbf{v} _j$ and $\mathbf{v} _j^\top \mathbf{v} _j = 1$ ) into $\hat{y}(\mathbf{x}) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x}$:
#
# $$
# \hat{y}(\mathbf{x}_s + t\mathbf{v}_j) = \underbrace{\hat{\beta}_0 + \mathbf{b}^\top \mathbf{x}_s + \mathbf{x}_s^\top \mathbf{B}\mathbf{x}_s}_{\hat{y}_s} + t\underbrace{(\mathbf{b} + 2\mathbf{B}\mathbf{x}_s)^\top}_{\mathbf{0}^\top} \mathbf{v}_j + t^2 (\mathbf{v}_j^\top \mathbf{B}\mathbf{v}_j) = \hat{y}_s + \lambda_j t^2, \qquad \frac{d^2\hat{y}}{dt^2} = 2\lambda_j. \tag{S9.1}
# $$
#
# Because $\mathbf{x} _s$ zeroes the linear gradient and $\mathbf{v} _j$ is a unit eigenvector of $\mathbf{B}$, every linear slope and cross-term cancels identically along the ray, leaving pure second derivative $2\lambda_j$ everywhere and exact end-of-ray shifts $\Delta\hat{y}(\pm 1.5) = 2.25 \lambda_j$.

# %%
from engdoe import datasets, linmod, models, rsm

vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
Xv = vc[["temperature", "shear", "additive"]].to_numpy(dtype=float)
yv = vc["viscosity"].to_numpy(dtype=float)
fit_v = rsm.second_order_fit(Xv, yv, ["T", "S", "A"])
ca_v = rsm.canonical_analysis(fit_v)

t_ray = np.linspace(-1.5, 1.5, 61)
dt = float(t_ray[1] - t_ray[0])
ray_profiles = {}

for j_idx, tag in ((0, "falling"), (2, "rising")):
    vj = ca_v["eigenvectors"][:, j_idx]
    lam_j = float(ca_v["eigenvalues"][j_idx])
    pts_t = ca_v["stationary_point"] + np.outer(t_ray, vj)
    y_pred = linmod.predict(fit_v, linmod.polynomial_matrix(pts_t, fit_v["terms"]))["mean"]
    y_analytic = ca_v["predicted"] + lam_j * (t_ray**2)
    d2_fd = np.diff(y_pred, n=2) / (dt**2)
    assert np.allclose(y_pred, y_analytic, atol=1e-11), f"Canonical parabola mismatch on {tag} axis"
    assert np.allclose(d2_fd, 2.0 * lam_j, atol=1e-9), f"Second derivative must equal 2*lambda on {tag} axis"
    ray_profiles[tag] = (lam_j, vj, float(lam_j * 1.5**2))

table(
    [
        ("Falling ray v_1", ray_profiles["falling"][0], 2.0 * ray_profiles["falling"][0], ray_profiles["falling"][2], *ray_profiles["falling"][1]),
        ("Rising ray v_3", ray_profiles["rising"][0], 2.0 * ray_profiles["rising"][0], ray_profiles["rising"][2], *ray_profiles["rising"][1]),
    ],
    ["Principal ray", "lambda_j", "d^2 y / dt^2", "Shift at t=+-1.5 [mPa s]", "v_T", "v_S", "v_A"],
    fmt="%.3f",
)
print(f"Stationary saddle vertex: x_s = {ca_v['stationary_point'].round(3)}, y_s = {ca_v['predicted']:.3f} mPa s")

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Starting from the saddle vertex $\mathbf{x} _s = (1.018, 0.174, 0.587)^\top$ where predicted viscosity is $\hat{y} _s = 122.871\ \mathrm{mPa \cdot s}$:
# - **Along the rising shear-dominated eigenvector** $\mathbf{v} _3 = (-0.185, -0.980, -0.068)^\top$ ( $\lambda_3 = +5.976\ \mathrm{mPa \cdot s}$, second derivative $2\lambda_3 = +11.952$ ): stepping $t = \pm 1.5$ coded units increases melt viscosity by $+5.976 \times (1.5)^2 = +13.446\ \mathrm{mPa \cdot s}$ ( reaching $136.32\ \mathrm{mPa \cdot s}$ ). Notice that $\mathbf{v} _3$ loads $98.0\%$ onto extruder shear rate $S$ with a small same-sign temperature coupling ( $-0.185$ ), reflecting strong shear-rate quadratic structuring across the saddle pass.
# - **Along the falling temperature-dominated eigenvector** $\mathbf{v} _1 = (-0.979, +0.178, +0.100)^\top$ ( $\lambda_1 = -5.234\ \mathrm{mPa \cdot s}$, second derivative $2\lambda_1 = -10.469$ ): stepping $t = \pm 1.5$ coded units drops melt viscosity by $-5.234 \times (1.5)^2 = -11.777\ \mathrm{mPa \cdot s}$ ( down to $111.09\ \mathrm{mPa \cdot s}$ ), loading $97.9\%$ onto melt temperature $T$ via thermal thinning. Meanwhile, the omitted intermediate axis $\mathbf{v} _2 = (+0.086, -0.085, +0.993)^\top$ ( $\lambda_2 = -1.880\ \mathrm{mPa \cdot s}$ ) aligns $99.3\%$ with modifier additive $A$, explaining why additive concentration acts almost orthogonally to the primary $(T, S)$ rheology saddle.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Studentized-Residual Bootstrap: Cauchy Blow-Up of Stationary Points vs. Ridge Stability
#
# ### Problem Goal and Engineering Strategy
#
# Why should an engineer never target an unconstrained stationary point $\hat{\mathbf{x}} _s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ when one eigenvalue is modest or indefinite, and why is Hoerl-Draper constrained ridge optimization so much more reproducible across repeat experiments? Our goal is to run a 300-replicate **studentized-residual bootstrap** on `viscosity_ccd.csv` and compare both the raw standard deviations and outlier-resistant interquartile ranges ( IQRs ) of $\hat{\mathbf{x}} _s^{(b)}$ against those of the sphere-constrained maximum-ridge recipe $\hat{\mathbf{x}}^{\ast,(b)}(R = 1.2)$.
#
# ### Step-by-Step Mathematical Derivation
#
# Because ordinary OLS residuals $e_u = y_u - \hat{y} _u$ have non-uniform variance $\operatorname{Var}(e_u) = \sigma^2(1 - h_{uu})$ —shrinking boundary corner residuals ( $h_{uu} = 0.67$ ) relative to center residuals ( $h_{uu} = 0.17$ )—we studentize by $\sqrt{1 - h_{uu}}$ and mean-center before resampling with replacement:
#
# $$
# \tilde{e}_u = \frac{e_u}{\sqrt{1 - h_{uu}}}, \qquad \mathbf{y}^{(b)} = \hat{\mathbf{y}} + \mathbf{e}^{\ast,(b)}, \quad e_u^{\ast,(b)} \sim \mathrm{Uniform}\left\{\tilde{e}_m - \overline{\tilde{e}}\right\}_{m=1}^N. \tag{S9.2}
# $$
#
# Now compare how the two estimators invert $\hat{\mathbf{B}}^{(b)}$ in the canonical eigenbasis:
# - **Unconstrained stationary point:** $\hat{w} _{s,j}^{(b)} = -\tilde{b} _j^{(b)} / (2\hat{\lambda} _j^{(b)})$. On `viscosity_ccd.csv`, intermediate eigenvalue $\lambda_2 = -1.880\ \mathrm{mPa \cdot s}$ ( aligned $99.3\%$ with Additive $A$, whose quadratic `p`-value is $0.065$ ) sits only about two standard errors away from zero. Whenever a bootstrap draw lands near $\hat{\lambda} _2^{(b)} \approx 0$, dividing by $\hat{\lambda} _2^{(b)}$ triggers *Cauchy-like ratio blow-up*, shooting $\hat{\mathbf{x}} _s^{(b)}$ tens or hundreds of coded units away from the origin.
# - **Constrained maximum-ridge point** ( $R = 1.2$ ): $\hat{w} _j^{\ast,(b)} = -\tilde{b} _j^{(b)} / [2(\hat{\lambda} _j^{(b)} - \mu^{\ast,(b)})]$ with $\mu^{\ast,(b)} > \hat{\lambda} _3^{(b)} \approx +6.0$. Shifting every denominator by $-\mu^{\ast,(b)} < -6.0$ acts as automatic *spectral Tikhonov regularization*, keeping $\lvert \hat{\lambda} _2^{(b)} - \mu^{\ast,(b)} \rvert > 6.0$ bounded far away from zero on every single draw.

# %%
g_res = R(909)
e_stud = fit_v["resid"] / np.sqrt(1.0 - fit_v["hat"])
e_stud -= e_stud.mean()

natures_b, xs_b, xridge_b, lam2_b = [], [], [], []
for _ in range(300):
    yb = fit_v["fitted"] + g_res.choice(e_stud, size=len(yv), replace=True)
    fb = rsm.second_order_fit(Xv, yb)
    cb = rsm.canonical_analysis(fb)
    natures_b.append(cb["nature"])
    xs_b.append(cb["stationary_point"])
    lam2_b.append(cb["eigenvalues"][1])
    xridge_b.append(rsm.ridge_analysis(fb, [1.2], maximize=True)["x"][0])

xs_b = np.array(xs_b)
xridge_b = np.array(xridge_b)
lam2_b = np.array(lam2_b)
saddle_frac = natures_b.count("saddle") / 300.0
sd_xs = xs_b.std(axis=0)
sd_ridge = xridge_b.std(axis=0)
iqr_xs = np.percentile(xs_b, 75, axis=0) - np.percentile(xs_b, 25, axis=0)
iqr_ridge = np.percentile(xridge_b, 75, axis=0) - np.percentile(xridge_b, 25, axis=0)
n_outside_box = int(np.sum((np.abs(xs_b[:, 0]) > 2.2) | (np.abs(xs_b[:, 1]) > 2.2)))

assert saddle_frac > 0.98, f"Expected saddle classification > 98%, got {saddle_frac:.3f}"
assert np.linalg.norm(sd_ridge) < 0.35 * np.linalg.norm(sd_xs), "Constrained ridge recommendation must be much stabler than x_s"

table(
    [
        (coord, sd_xs[i], iqr_xs[i], sd_ridge[i], iqr_ridge[i])
        for i, coord in enumerate(["Temperature T", "Shear rate S", "Additive A"])
    ],
    ["Factor coordinate", "x_s SD [coded]", "x_s IQR [coded]", "Ridge x*(1.2) SD", "Ridge x*(1.2) IQR"],
    fmt="%.3f",
)
print(
    f"Bootstrap saddle rate: {100.0 * saddle_frac:.1f}%; min |lambda_2^(b)| = {np.min(np.abs(lam2_b)):.4f} mPa s; "
    f"x_s draws outside [-2.2, 2.2]^2 window: {n_outside_box}/300"
)

# %% [markdown]
# ### Walkthrough of Printed Results
#
# Those four spread columns tell a compelling statistical story:
# - First, **100.0%** of the $300$ studentized-residual resamples classify the viscosity surface as a `"saddle"` because $\hat{\lambda} _1^{(b)} \approx -5.2$ and $\hat{\lambda} _3^{(b)} \approx +6.0$ stay far from zero.
# - Second, look at why raw `x_s SD` explodes to **`[21.807, 13.799, 93.139]` coded units**—over *290-fold to 1000-fold larger* than `Ridge x*(1.2) SD = [0.075, 0.012, 0.089]`. Because intermediate eigenvalue $\hat{\lambda} _2^{(b)}$ ( aligned with Additive $A$ ) crosses arbitrarily close to zero in a handful of resamples (`min |lambda_2^(b)| = 0.0013 mPa s`), $-\frac{1}{2}(\hat{\mathbf{B}}^{(b)})^{-1}\hat{\mathbf{b}}^{(b)}$ suffers heavy-tailed Cauchy ratio blow-up, flinging `13` of the `300` $(T_s, S_s)$ draws outside the `[-2.2, +2.2]` plot window.
# - Even when we strip out those extreme ratio outliers using the central $50\%$ **interquartile range ( IQR )**, `x_s IQR = [0.337, 0.290, 0.958]` remains *3.2-fold to 19.3-fold wider* than `Ridge x*(1.2) IQR = [0.104, 0.015, 0.128]`. Constrained ridge analysis turns an ill-conditioned stationary-point inversion into a well-conditioned plant setpoint.

# %% [markdown]
# ## Exercise 3 — [Extend] Direct Lagrangian Bisection and Transition Across an Interior Maximum
#
# ### Problem Goal and Engineering Strategy
#
# What happens to Hoerl-Draper sphere-constrained ridge analysis $\lVert \mathbf{x} \rVert_2 = R$ when the surface *does* have a true interior maximum $\mathbf{x} _s$ inside the experimental circle ( as in `models.montgomery_chemical_ccd()`, where $\lambda_1 < \lambda_2 < 0$ and $R_s = \lVert \mathbf{x} _s \rVert_2 \approx 0.4950$ )? Our goal is to implement both maximum-ridge bisection ( $\mu > \lambda_{\max}$ ) and minimum-ridge bisection ( $\mu < \lambda_{\min}$ ) directly from $(\mathbf{B} - \mu\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$, verify agreement with `rsm.ridge_analysis` across $R \in \{0.20, 0.35, R_s, 0.80, 1.20\}$, and watch the Lagrange multiplier $\mu^{\ast}(R)$ change sign smoothly through $\mu^{\ast}(R_s) = 0$ right at the unconstrained summit.
#
# ### Step-by-Step Mathematical Derivation
#
# On a strictly concave dome where $\lambda_1 < \lambda_2 < 0$, the global maximum branch $\mu \in (\lambda_2, +\infty)$ contains $\mu = 0$ inside its interior because $\lambda_2 = -0.9635 < 0 < +\infty$:
#
# 1. **Small spheres inside the peak** ( $0 < R < R_s$ ): Because yield is still climbing outward toward $\mathbf{x} _s$, the constraint $\lVert \mathbf{x} \rVert_2 = R$ holds the solution back with a positive outward multiplier $\mu^{\ast}(R) > 0$.
# 2. **Exact summit sphere** ( $R = R_s = \lVert \mathbf{x} _s \rVert_2 = 0.4950$ ): Setting $\mu^{\ast} = 0$ in $(\mathbf{B} - 0\mathbf{I})\mathbf{x} = -\frac{1}{2}\mathbf{b}$ recovers $\mathbf{x}^{\ast}(R_s) = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b} = \mathbf{x} _s$ identically: the sphere passes right through the unconstrained peak so the constraint exerts zero radial force ( $\mu^{\ast} = 0$ ).
# 3. **Larger spheres beyond the peak** ( $R > R_s$ ): Notice that `ridge_analysis` imposes an *equality* sphere constraint $\lVert \mathbf{x} \rVert_2 = R$ ( asking for the best recipe at distance $R$, e.g., if minimum throughput requires operating at radius $R$ ). Forced past $\mathbf{x} _s$, the multiplier turns negative, $\lambda_2 < \mu^{\ast}(R) < 0$, pulling inward while sliding out along the gentlest loss valley $w_2$ ( $\lambda_2 = -0.9635$ ). *(If your engineering constraint is an inequality ball $\lVert \mathbf{x} \rVert_2 \le R$ with $R \ge R_s$, you simply stop and operate right at the unconstrained peak $\mathbf{x} _s$ where $\mu = 0$.)*

# %%
mc = models.montgomery_chemical_ccd()
fit_mc = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
b0_m, b_m, B_m = rsm.coefficient_matrices(fit_mc)
ca_mc = rsm.canonical_analysis(fit_mc)
eigs_m = np.linalg.eigvalsh(B_m)


def bisection_ridge_point(R_target: float, maximize: bool = True) -> tuple[np.ndarray, float, float]:
    """Solve (B - mu I) x = -0.5 b for ||x||_2 = R_target on global max/min secular branch."""
    if maximize:
        lo, hi = float(eigs_m[-1]) + 1e-11, float(eigs_m[-1]) + 1e3
        for _ in range(90):
            mu = 0.5 * (lo + hi)
            x = -0.5 * np.linalg.solve(B_m - mu * np.eye(2), b_m)
            if np.linalg.norm(x) > R_target:
                lo = mu
            else:
                hi = mu
    else:
        lo, hi = float(eigs_m[0]) - 1e3, float(eigs_m[0]) - 1e-11
        for _ in range(90):
            mu = 0.5 * (lo + hi)
            x = -0.5 * np.linalg.solve(B_m - mu * np.eye(2), b_m)
            if np.linalg.norm(x) > R_target:
                hi = mu
            else:
                lo = mu
    mu_star = 0.5 * (lo + hi)
    x_star = -0.5 * np.linalg.solve(B_m - mu_star * np.eye(2), b_m)
    y_star = float(b0_m + b_m @ x_star + x_star @ B_m @ x_star)
    return x_star, y_star, mu_star


r_check = [0.20, 0.35, ca_mc["distance"], 0.80, 1.20]
lib_max = rsm.ridge_analysis(fit_mc, r_check, maximize=True)
lib_min = rsm.ridge_analysis(fit_mc, r_check, maximize=False)
ridge_rows = []

for idx, rv_r in enumerate(r_check):
    xm, ym, mum = bisection_ridge_point(rv_r, maximize=True)
    xn, yn, _ = bisection_ridge_point(rv_r, maximize=False)
    assert np.allclose(xm, lib_max["x"][idx], atol=1e-6) and np.isclose(ym, lib_max["predicted"][idx], atol=1e-6)
    assert np.allclose(xn, lib_min["x"][idx], atol=1e-6) and np.isclose(yn, lib_min["predicted"][idx], atol=1e-6)
    ridge_rows.append((rv_r, xm[0], xm[1], mum, ym, yn))

assert abs(ridge_rows[2][3]) < 1e-7, f"At R = ||x_s||_2, multiplier mu* must vanish, got {ridge_rows[2][3]:.2e}"
table(ridge_rows, ["Radius R", "x1* (max)", "x2* (max)", "Multiplier mu*", "Max yield [wt%]", "Min yield [wt%]"], fmt="%.4f")

r_fine = np.linspace(0.02, 1.40, 50)
rmax_fine = rsm.ridge_analysis(fit_mc, r_fine, maximize=True)
rmin_fine = rsm.ridge_analysis(fit_mc, r_fine, maximize=False)

fig, axes = figure(1, 2, width=7.8, height=3.4)

ax0 = axes[0]
in_win = (np.abs(xs_b[:, 0]) <= 2.2) & (np.abs(xs_b[:, 1]) <= 2.2)
ax0.scatter(xs_b[in_win, 0], xs_b[in_win, 1], s=14, color=COLORS["cerulean"], alpha=0.5, label=r"Bootstrap saddle $\hat{\mathbf{x}}_s$")
ax0.scatter(xridge_b[:, 0], xridge_b[:, 1], s=18, color=COLORS["crimson"], alpha=0.7, zorder=4, label=r"Bootstrap ridge $\hat{\mathbf{x}}^{\ast}(1.2)$")
th = np.linspace(0.0, 2.0 * np.pi, 160)
ax0.plot(1.2 * np.cos(th), 1.2 * np.sin(th), ":", color=COLORS["ink"], lw=1.0, label=r"Trust circle $R = 1.2$")
ax0.set_xlim(-2.2, 2.2)
ax0.set_ylim(-2.2, 2.2)
ax0.set_aspect("equal")
ax0.set_xlabel(r"Coded melt temperature $T$")
ax0.set_ylabel(r"Coded shear rate $S$")
ax0.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax0, "(a)", r"Saddle $\hat{\mathbf{x}}_s$ scatter vs ridge stability")

ax1 = axes[1]
xg = np.linspace(-1.55, 1.55, 75)
Xg1, Xg2 = np.meshgrid(xg, xg)
Zg = (linmod.polynomial_matrix(np.column_stack([Xg1.ravel(), Xg2.ravel()]), fit_mc["terms"]) @ fit_mc["coef"]).reshape(Xg1.shape)
cs1 = ax1.contour(Xg1, Xg2, Zg, levels=10, cmap=JOSEY_CMAP, linewidths=1.1)
ax1.clabel(cs1, fmt="%.1f", fontsize=7.0)
ax1.plot(rmax_fine["x"][:, 0], rmax_fine["x"][:, 1], "-", color=COLORS["crimson"], lw=1.9, label=r"Max ridge ($\mu > \lambda_{\max}$)")
ax1.plot(rmin_fine["x"][:, 0], rmin_fine["x"][:, 1], "--", color=COLORS["cobalt"], lw=1.8, label=r"Min ridge ($\mu < \lambda_{\min}$)")
ax1.scatter(*ca_mc["stationary_point"], marker="*", s=110, color=COLORS["ink"], zorder=6, label=r"Peak $\mathbf{x}_s$ ($\mu = 0$)")
ax1.set_xlim(-1.55, 1.55)
ax1.set_ylim(-1.55, 1.55)
ax1.set_aspect("equal")
ax1.set_xlabel(r"Coded reaction time $x_1$")
ax1.set_ylabel(r"Coded reaction temperature $x_2$")
ax1.legend(loc="lower left", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc")
panel_label(ax1, "(b)", r"Max & min ridge loci through $\mathbf{x}_s$")

show_figure(fig, "sol09_bootstrap_and_ridge_loci")

# %% [markdown]
# ### Walkthrough of Printed Results and Two-Panel Figure Guide
#
# - **Lagrange multiplier sign transition:** Watch column `Multiplier mu*` across the five spheres in Exercise 3's table: `mu*` decreases monotonically from `+1.6332` at `R = 0.20` and `+0.4519` at `R = 0.35` to *`0.0000` at `R = 0.4950`*, where `(x1*, x2*) = (0.3892, 0.3058)` and `Max yield = 80.2124 wt%` hit the exact unconstrained summit $\mathbf{x} _s$. Beyond `R = 0.4950`, `mu*` becomes negative (`-0.4013` at `R = 0.80`, `-0.6058` at `R = 1.20`, asymptotically approaching $\lambda_2 = -0.9635$ from above) as the sphere-constrained maximum slides gently down the shallow $w_2$ valley (`80.1138` and `79.6938 wt%`).
# - **Figure Panel (a) (`sol09_bootstrap_and_ridge_loci`, left):** Contrasts the wide cerulean scatter of the `287` in-window bootstrap saddle points $\hat{\mathbf{x}} _s^{(b)}$ (with `13` additional Cauchy-tail draws flying completely outside `[-2.2, +2.2]^2`) against the razor-sharp crimson cluster of $\hat{\mathbf{x}}^{\ast,(b)}(1.2)$ sitting near $(+0.14, -1.19)$ on the dotted $R = 1.2$ circle, completely clear of the lower-left legend.
# - **Figure Panel (b) (`sol09_bootstrap_and_ridge_loci`, right):** Shows Montgomery's concave reactor contours cut cleanly by the solid crimson maximum-ridge curve (which leaves $(0, 0)$ along steepest ascent, threads directly through the black summit star $\mathbf{x} _s$ at $\mu = 0$, and exits northeast along the flat $w_2$ tolerance crest) and the dashed cobalt minimum-ridge curve heading southwest down the steepest drop direction.
