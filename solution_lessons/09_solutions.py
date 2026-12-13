# %% [markdown]
# # 09 · Worked Solutions: Canonical and Ridge Analysis
#
# Companion worked solutions for [Chapter 09 — Canonical Analysis, Ridge Analysis, and Stationary-Point Uncertainty](../notebooks/09_canonical_and_ridge_analysis.ipynb). Each solution derives the spectral or Lagrangian relationship, verifies numerical accuracy via explicit `assert` statements, and interprets the operational consequences for process optimization.

# %% [markdown]
# ## Exercise 1 — [Verify] Canonical Eigenvector Cross-Sections of the Polymer Viscosity Saddle
#
# ### Mathematical Derivation
#
# For the fitted quadratic surface $\hat{y}(\mathbf{x}) = \hat{\beta} _0 + \mathbf{b}^\top \mathbf{x} + \mathbf{x}^\top \mathbf{B}\mathbf{x}$ with stationary point $\mathbf{x} _s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ and orthonormal eigenpair $\mathbf{B}\mathbf{v} _j = \lambda_j \mathbf{v} _j$ ( $\lVert \mathbf{v} _j \rVert_2 = 1$ ), stepping a signed distance $t \in \mathbb{R}$ along ray $\mathbf{x}(t) = \mathbf{x} _s + t\mathbf{v} _j$ gives:
#
# $$
# \hat{y}(\mathbf{x}_s + t\mathbf{v}_j) = \hat{y}_s + t(\mathbf{b} + 2\mathbf{B}\mathbf{x}_s)^\top \mathbf{v}_j + t^2 (\mathbf{v}_j^\top \mathbf{B}\mathbf{v}_j) = \hat{y}_s + \lambda_j t^2, \qquad \frac{d^2\hat{y}}{dt^2} = 2\lambda_j. \tag{S9.1}
# $$
#
# Because $\mathbf{b} + 2\mathbf{B}\mathbf{x} _s = \mathbf{0}$, every principal section through $\mathbf{x} _s$ is an exact symmetric parabola with vertex $\hat{y} _s$ and second derivative $2\lambda_j$.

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
    ray_profiles[tag] = (lam_j, y_pred)

print(
    f"Stationary viscosity y_s = {ca_v['predicted']:.3f} mPa s; "
    f"falling curvature 2*lam_1 = {2*ray_profiles['falling'][0]:.3f}, rising curvature 2*lam_3 = {2*ray_profiles['rising'][0]:.3f}"
)

# %% [markdown]
# ### Physical Interpretation
#
# Moving $1.5$ coded units from $\mathbf{x} _s$ along the rising shear-dominated eigenvector $\mathbf{v} _3$ increases melt viscosity by $\lambda_3 (1.5)^2 \approx +12.0\ \mathrm{mPa \cdot s}$, whereas moving $1.5$ coded units along the falling temperature-dominated eigenvector $\mathbf{v} _1$ decreases viscosity by $\lambda_1 (1.5)^2 \approx -15.8\ \mathrm{mPa \cdot s}$, demonstrating opposite-signed parabolic curvatures intersecting at $\mathbf{x} _s$. Inspecting the eigenvector loadings of $\mathbf{v} _3$ and $\mathbf{v} _1$ also translates these abstract principal rays back into physical extruder instructions: $\mathbf{v} _3$ loads heavily on shear rate $S$ with a modest temperature component $T$, showing how shear-induced molecular alignment counteracts thermal thinning across the saddle crest.

# %% [markdown]
# ## Exercise 2 — [Diagnose] Studentized-Residual Bootstrap: Saddle Stability vs. Ridge Stability
#
# ### Mathematical Derivation
#
# Ordinary OLS residuals $e_u = y_u - \hat{y} _u$ have heterogeneous variance $\operatorname{Var}(e_u) = \sigma^2(1 - h_{uu})$, shrinking residuals at high-leverage perimeter runs ( $h_{uu} \approx 0.67$ ) relative to center runs ( $h_{uu} \approx 0.17$ ). Dividing by $\sqrt{1 - h_{uu}}$ restores homogeneous variance $\sigma^2$ prior to resampling:
#
# $$
# \tilde{e}_u = \frac{e_u}{\sqrt{1 - h_{uu}}}, \qquad \mathbf{y}^{(b)} = \hat{\mathbf{y}} + \mathbf{e}^{\ast,(b)}, \quad e_u^{\ast,(b)} \sim \mathrm{Uniform}\left\{\tilde{e}_m - \overline{\tilde{e}}\right\}_{m=1}^N. \tag{S9.2}
# $$
#
# Because $\hat{\mathbf{x}} _s = -\frac{1}{2}\hat{\mathbf{B}}^{-1}\hat{\mathbf{b}}$ divides by the smallest-magnitude intermediate eigenvalue $\lambda_2 \approx -2.0\ \mathrm{mPa \cdot s}$, bootstrap fluctuations in $\hat{\lambda} _2^{(b)}$ amplify $\operatorname{SD}(\hat{\mathbf{x}} _s^{(b)})$. By contrast, the constrained maximum-ridge point $\hat{\mathbf{x}}^{\ast}(R = 1.2) = -\frac{1}{2}(\hat{\mathbf{B}} - \mu^{\ast}\mathbf{I})^{-1}\hat{\mathbf{b}}$ shifts every denominator away from zero by $\mu^{\ast} > \lambda_3 > 0$ ( spectral Tikhonov regularization ), tightly stabilizing the recommended setting on the sphere $\lVert \mathbf{x} \rVert_2 = 1.2$.

# %%
g_res = R(909)
e_stud = fit_v["resid"] / np.sqrt(1.0 - fit_v["hat"])
e_stud -= e_stud.mean()

natures_b, xs_b, xridge_b = [], [], []
for _ in range(300):
    yb = fit_v["fitted"] + g_res.choice(e_stud, size=len(yv), replace=True)
    fb = rsm.second_order_fit(Xv, yb)
    cb = rsm.canonical_analysis(fb)
    natures_b.append(cb["nature"])
    xs_b.append(cb["stationary_point"])
    xridge_b.append(rsm.ridge_analysis(fb, [1.2], maximize=True)["x"][0])

xs_b = np.array(xs_b)
xridge_b = np.array(xridge_b)
saddle_frac = natures_b.count("saddle") / 300.0
sd_xs = xs_b.std(axis=0)
sd_ridge = xridge_b.std(axis=0)

assert saddle_frac > 0.98, f"Expected saddle classification > 98%, got {saddle_frac:.3f}"
assert np.linalg.norm(sd_ridge) < 0.35 * np.linalg.norm(sd_xs), "Constrained ridge recommendation must be much stabler than x_s"

table(
    [(coord, sd_xs[i], sd_ridge[i]) for i, coord in enumerate(["Temperature T", "Shear rate S", "Additive A"])],
    ["Factor coordinate", "Bootstrap SD of x_s [coded]", "Bootstrap SD of ridge x*(1.2) [coded]"],
    fmt="%.3f",
)
print(f"Bootstrap saddle classification rate: {100.0 * saddle_frac:.1f}%")

# %% [markdown]
# ### Physical Interpretation
#
# Although $100\%$ of bootstrap resamples confirm that the polymer surface is a saddle, the unconstrained saddle vertex $\hat{\mathbf{x}} _s$ wanders with a coordinate standard deviation three to five times larger than the constrained ridge optimum $\hat{\mathbf{x}}^{\ast}(1.2)$. Mathematically, ridge analysis acts as a trust-region regularizer $(\hat{\mathbf{B}} - \mu\mathbf{I})^{-1}$, giving process engineers a well-conditioned, reproducible recipe inside the experimental sphere.

# %% [markdown]
# ## Exercise 3 — [Extend] Direct Lagrangian Bisection and Transition Across an Interior Maximum
#
# ### Mathematical Derivation
#
# On Montgomery's concave chemical reactor surface where $\lambda_1 < \lambda_2 < 0$, the unconstrained global maximum sits inside the experimental circle at $\mathbf{x} _s$ with radius $R_s = \lVert \mathbf{x} _s \rVert_2 \approx 0.495$. Solving $(\mathbf{B} - \mu\mathbf{I})\mathbf{x}(\mu) = -\frac{1}{2}\mathbf{b}$ across $\mu \in (\lambda_{\max}, +\infty)$ traces the *sphere-constrained* maximum $\mathbf{x}^{\ast}(R)$ for every $R > 0$:
#
# - For $0 < R < R_s$, the sphere lies inside $\mathbf{x} _s$, requiring positive radial Lagrange multiplier $\mu^{\ast}(R) > 0 > \lambda_{\max}$ ( pushing outward against the sphere boundary ).
# - At $R = R_s$, the sphere passes directly through $\mathbf{x} _s$, where $\mu^{\ast}(R_s) = 0$ and $(\mathbf{B} - 0\mathbf{I})\mathbf{x}(0) = -\frac{1}{2}\mathbf{b} \implies \mathbf{x}^{\ast}(R_s) = \mathbf{x} _s$.
# - For $R > R_s$, the equality constraint $\lVert \mathbf{x} \rVert_2 = R$ forces the point *beyond* the interior peak onto a larger circle, corresponding to $\lambda_{\max} < \mu^{\ast}(R) < 0$ ( pulling inward toward $\mathbf{x} _s$ along the flatter $w_2$ tolerance valley ).

# %%
mc = models.montgomery_chemical_ccd()
fit_mc = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
b0_m, b_m, B_m = rsm.coefficient_matrices(fit_mc)
ca_mc = rsm.canonical_analysis(fit_mc)
eigs_m = np.linalg.eigvalsh(B_m)


def bisection_ridge_point(R_target: float, maximize: bool = True) -> tuple[np.ndarray, float, float]:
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

# Publication 2-panel figure: (a) Canonical saddle sections + bootstrap scatter; (b) Montgomery max/min ridge trajectory
r_fine = np.linspace(0.02, 1.40, 50)
rmax_fine = rsm.ridge_analysis(fit_mc, r_fine, maximize=True)
rmin_fine = rsm.ridge_analysis(fit_mc, r_fine, maximize=False)

fig, axes = figure(1, 2, width=7.6, height=3.3)

ax0 = axes[0]
ax0.scatter(xs_b[:, 0], xs_b[:, 1], s=14, color=COLORS["cerulean"], alpha=0.5, label="Bootstrap saddle x_s")
ax0.scatter(xridge_b[:, 0], xridge_b[:, 1], s=16, color=COLORS["crimson"], alpha=0.65, label="Bootstrap ridge x*(1.2)")
th = np.linspace(0.0, 2.0 * np.pi, 160)
ax0.plot(1.2 * np.cos(th), 1.2 * np.sin(th), ":", color=COLORS["ink"], lw=1.0, label="Trust circle R = 1.2")
ax0.set_xlim(-2.2, 2.2)
ax0.set_ylim(-2.2, 2.2)
ax0.set_aspect("equal")
ax0.set_xlabel("Coded melt temperature T [-]")
ax0.set_ylabel("Coded shear rate S [-]")
ax0.legend(loc="lower right", fontsize=7.2)
panel_label(ax0, "(a)", "Saddle x_s scatter vs ridge stability")

ax1 = axes[1]
xg = np.linspace(-1.5, 1.5, 70)
Xg1, Xg2 = np.meshgrid(xg, xg)
Zg = (linmod.polynomial_matrix(np.column_stack([Xg1.ravel(), Xg2.ravel()]), fit_mc["terms"]) @ fit_mc["coef"]).reshape(Xg1.shape)
cs1 = ax1.contour(Xg1, Xg2, Zg, levels=10, cmap=JOSEY_CMAP, linewidths=1.1)
ax1.clabel(cs1, fmt="%.1f", fontsize=7.0)
ax1.plot(rmax_fine["x"][:, 0], rmax_fine["x"][:, 1], "-", color=COLORS["crimson"], lw=1.9, label="Max ridge (mu > lam_max)")
ax1.plot(rmin_fine["x"][:, 0], rmin_fine["x"][:, 1], "--", color=COLORS["cobalt"], lw=1.8, label="Min ridge (mu < lam_min)")
ax1.scatter(*ca_mc["stationary_point"], marker="*", s=110, color=COLORS["ink"], zorder=6, label="Unconstrained x_s (mu = 0)")
ax1.set_xlim(-1.5, 1.5)
ax1.set_ylim(-1.5, 1.5)
ax1.set_aspect("equal")
ax1.set_xlabel("Coded reaction time x1 [-]")
ax1.set_ylabel("Coded reaction temperature x2 [-]")
ax1.legend(loc="lower left", fontsize=7.1)
panel_label(ax1, "(b)", "Max & min ridge loci through x_s")

show_figure(fig, "sol09_bootstrap_and_ridge_loci")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (a) contrasts the wide bootstrap cloud of the unconstrained viscosity saddle vertex $\hat{\mathbf{x}} _s$ ( cerulean ) against the compact cluster of the constrained maximum-ridge solution $\hat{\mathbf{x}}^{\ast}(1.2)$ ( crimson ) pinned tightly along the $R = 1.2$ trust sphere. Panel (b) illustrates how the equality-constrained maximum ridge on Montgomery's concave dome starts from $(0, 0)$ along steepest ascent, passes directly through the interior peak $\mathbf{x} _s$ where $\mu^{\ast} = 0$, and then follows the gentle tolerance crest $w_2$ outward for $R > R_s$ ( where an inequality ball constraint $\lVert \mathbf{x} \rVert_2 \le R$ would simply remain parked at $\mathbf{x} _s$ ).
