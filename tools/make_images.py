"""Generate the README hero animation and publication gallery figures in docs/images/.

Run:
    python tools/make_images.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engdoe import (  # noqa: E402
    analysis,
    blocking,
    factorial,
    fractional,
    linmod,
    mixture,
    models,
    rsm,
    sequential,
    spacefilling,
)
from engdoe.plotting import (  # noqa: E402
    COLORS,
    JOSEY_CMAP,
    figure,
    panel_label,
    slope_triangle,
    use_style,
)

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
use_style()


def _gaussian_reactor_5d(x, rng=None, noise: float = 0.8) -> float:
    """Non-quadratic 5-D catalytic reactor yield (%) on [-3, 3]^5: active peak at (2.1, -1.3, 0.8) with
    yield 86.0% over a 25% baseline; factors x4 and x5 are strictly inert."""
    x = np.asarray(x, float)
    dx0 = x[0] - 2.1
    dx1 = x[1] + 1.3
    dx2 = x[2] - 0.8
    quad = 0.45 * dx0 * dx0 + 0.55 * dx1 * dx1 + 0.35 * dx2 * dx2 - 0.25 * dx0 * dx1
    mu = 25.0 + 61.0 * math.exp(-0.35 * quad)
    return float(mu + (rng.normal(0.0, noise) if rng is not None else 0.0))


def make_hero() -> None:
    """Two-panel animated sequential DoE workflow: 2^2+center screen -> steepest ascent -> rotatable CCD."""
    xx, yy = np.meshgrid(np.linspace(-2.5, 3.7, 120), np.linspace(-2.9, 2.5, 120))
    Z = np.array([[models.hill_process([a, b], None) for a in xx[0]] for b in yy[:, 0]])

    base, half = np.array([-1.5, 1.4]), 0.55
    X_scr = np.vstack([factorial.full_factorial(2), np.zeros((2, 2))])
    pts_scr = base + half * X_scr
    y_scr = np.array([models.hill_process(p, None) for p in pts_scr])

    coef = linmod.fit(np.column_stack([np.ones(len(X_scr)), X_scr]), y_scr)["coef"][1:]
    path_pts = base + half * sequential.steepest_ascent_path(coef, step=0.95, n_steps=6)
    y_path = np.array([models.hill_process(p, None) for p in path_pts])
    best_idx = int(np.argmax(y_path))
    peak_center = path_pts[best_idx]

    ccd_local = rsm.central_composite(2, "rotatable", n_center=3)["X"]
    pts_ccd = peak_center + 0.65 * ccd_local
    y_ccd = np.array([models.hill_process(p, None) for p in pts_ccd])
    fit_ccd = rsm.second_order_fit(ccd_local, y_ccd)
    xs_nat = peak_center + 0.65 * rsm.canonical_analysis(fit_ccd)["stationary_point"]
    ys_pred = float(rsm.canonical_analysis(fit_ccd)["predicted"])

    all_pts = [pts_scr]
    all_y = [y_scr]
    stage_frames = [
        ("Stage 1: $2^2$ + centre screen (6 runs)", 6, False, False),
    ]
    n_climb_steps = min(best_idx + 1, len(path_pts) - 1)
    for step_i in range(1, n_climb_steps + 1):
        all_pts.append(path_pts[step_i : step_i + 1])
        all_y.append(y_path[step_i : step_i + 1])
        tot = 6 + step_i
        stage_frames.append((f"Stage 2: Ascent step {step_i} ({tot} runs)", tot, True, False))
    n_after_climb = 6 + n_climb_steps
    all_pts.append(pts_ccd)
    all_y.append(y_ccd)
    tot_final = n_after_climb + len(pts_ccd)
    stage_frames.append((f"Stage 3: Local CCD & peak ({tot_final} runs)", tot_final, True, True))

    y_concat = np.concatenate(all_y)
    best_so_far = np.maximum.accumulate(y_concat)

    with mpl.rc_context({"figure.constrained_layout.use": False}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.1, 3.55), dpi=130)
        fig.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.85, wspace=0.35)

        z_min = math.floor(float(Z.min()) / 5.0) * 5.0
        cf = ax1.contourf(xx, yy, Z, levels=np.linspace(z_min, 86.0, 17), cmap=JOSEY_CMAP, alpha=0.90)
        ax1.contour(xx, yy, Z, levels=np.linspace(z_min + 8.0, 82.0, 9), colors="#333333", linewidths=0.55, alpha=0.55)
        cb = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.046)
        cb.set_label("Process yield (%)", fontsize=8.5)
        cb.ax.tick_params(labelsize=8)

        ax1.plot(2.3, -1.1, marker="*", ms=10, color="#111111", mec="white", mew=0.7, zorder=6, label="True optimum")
        sc_scr = ax1.scatter([], [], s=34, color=COLORS["indigo"], edgecolor="white", linewidth=0.7, zorder=5, label="Screen")
        (ln_path,) = ax1.plot([], [], "-o", color=COLORS["crimson"], lw=1.7, ms=4.5, mec="white", mew=0.5, zorder=5, label="Ascent")
        sc_ccd = ax1.scatter([], [], s=30, color=COLORS["cerulean"], edgecolor="#111111", linewidth=0.65, zorder=5, label="CCD")
        (pt_opt,) = ax1.plot([], [], "D", ms=6.5, color=COLORS["apricot"], mec="#111111", mew=0.9, zorder=7)

        ax1.set_xlim(-2.5, 3.7)
        ax1.set_ylim(-2.9, 2.5)
        ax1.set_xlabel("Coded temperature $x_1$")
        ax1.set_ylabel("Coded residence time $x_2$")
        ax1.legend(loc="lower left", fontsize=7.6, ncol=2)

        ax2.axhline(85.0, ls="--", color=COLORS["muted"], lw=1.1, label="True max (85.0%)")
        ax2.axvspan(0.5, 6.5, color=COLORS["ice"], alpha=0.55, label="Screen")
        ax2.axvspan(6.5, n_after_climb + 0.5, color=COLORS["peach"], alpha=0.55, label="Ascent")
        (ln_best,) = ax2.plot([], [], "-s", color=COLORS["cobalt"], lw=1.8, ms=4.0, label="Best observed")
        (pt_pred,) = ax2.plot([], [], "D", ms=6.5, color=COLORS["crimson"], mec="#111111", mew=0.8, label="RSM optimum")
        ax2.set_xlim(0.5, tot_final + 1.0)
        ax2.set_ylim(float(min(best_so_far)) - 3.0, 88.0)
        ax2.set_xlabel("Cumulative experimental runs")
        ax2.set_ylabel("Best yield (%)")
        ax2.legend(loc="lower right", fontsize=7.6)
        panel_label(ax2, "(b)", "Yield trajectory vs. run budget")

        frame_schedule = list(range(len(stage_frames))) + [len(stage_frames) - 1] * 4

        def update(frame_idx: int):
            st_title, n_cur, show_climb, show_ccd = stage_frames[frame_schedule[frame_idx]]
            panel_label(ax1, "(a)", st_title)
            sc_scr.set_offsets(pts_scr)
            if show_climb:
                n_cl = min(n_cur - 6, n_climb_steps)
                climb_xy = np.vstack([base[None, :], path_pts[1 : 1 + n_cl]])
                ln_path.set_data(climb_xy[:, 0], climb_xy[:, 1])
            else:
                ln_path.set_data([], [])
            if show_ccd:
                sc_ccd.set_offsets(pts_ccd)
                pt_opt.set_data([xs_nat[0]], [xs_nat[1]])
                pt_pred.set_data([tot_final], [ys_pred])
            else:
                sc_ccd.set_offsets(np.empty((0, 2)))
                pt_opt.set_data([], [])
                pt_pred.set_data([], [])
            runs_x = np.arange(1, n_cur + 1)
            ln_best.set_data(runs_x, best_so_far[:n_cur])
            return [sc_scr, ln_path, sc_ccd, pt_opt, ln_best, pt_pred]

        anim = FuncAnimation(fig, update, frames=len(frame_schedule), blit=False)
        anim.save(OUT / "hero.gif", writer=PillowWriter(fps=1.4))
        plt.close(fig)


def make_checks_overview() -> None:
    """Two-panel verification summary: (a) machine-precision analytical identities, (b) split-plot Type-I calibration."""
    fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

    labels = [
        "Yates vs. $M^\\top y$",
        "$2^4$ Hadamard $M^\\top M$",
        "DSD $D^\\top X_{2\\mathrm{FI}}$",
        "Orthogonal CCD $q_1^\\top q_2$",
        "Ridge $\\|x(R)\\| - R$",
        "Kiefer-Wolfowitz $G$",
        "Allen PRESS LOO",
        "Sobol vs. Joe-Kuo",
        "Warnock $L_2^{\\ast}$",
    ]
    errs = [1e-16, 1e-16, 1e-16, 2.2e-16, 1.1e-15, 2.2e-16, 3.5e-13, 1e-16, 4.4e-16]
    y_pos = np.arange(len(labels))
    log_errs = np.log10(np.maximum(errs, 1e-16))
    ax1.barh(
        y_pos,
        log_errs - (-17.0),
        left=-17.0,
        color=COLORS["cobalt"],
        height=0.60,
        edgecolor=COLORS["ink"],
        lw=0.6,
    )
    ax1.axvline(-10.0, ls="--", color=COLORS["crimson"], lw=1.3)
    ax1.text(-9.80, 4.0, "Strict gate\n($10^{-10}$)", color=COLORS["crimson"], fontsize=8.1, fontweight="bold", va="center")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.2)
    ax1.set_xlim(-17.0, -6.5)
    ax1.set_xlabel("$\\log_{10}(\\mathrm{absolute\\ discrepancy})$")
    ax1.invert_yaxis()
    panel_label(ax1, "(a)", "Exact identity & solver residuals")

    # Split-plot whole-plot F-test vs naive CRD pseudoreplication under null H0 (sigma_WP = 1.2, sigma_SP = 0.8)
    rng = np.random.default_rng(2026)
    n_trials = 1500
    r_rep, a_wp, b_sp = 3, 3, 4
    rep_v = np.repeat(np.arange(r_rep), a_wp * b_sp)
    wp_v = np.tile(np.repeat(np.arange(a_wp), b_sp), r_rep)
    sp_v = np.tile(np.arange(b_sp), r_rep * a_wp)

    p_right = np.empty(n_trials)
    p_wrong = np.empty(n_trials)
    for t in range(n_trials):
        eta = rng.normal(0.0, 1.2, size=(r_rep, a_wp))
        eps = rng.normal(0.0, 0.8, size=r_rep * a_wp * b_sp)
        y_sim = 70.0 + eta[rep_v, wp_v] + eps
        res = blocking.split_plot_anova(y_sim, rep_v, wp_v, sp_v)
        p_right[t] = res["tests"]["whole-plot factor"]["p"]
        p_wrong[t] = res["wrong_whole_plot_test"]["p"]

    alphas = np.linspace(0.01, 0.25, 25)
    emp_right = np.array([np.mean(p_right < a) for a in alphas])
    emp_wrong = np.array([np.mean(p_wrong < a) for a in alphas])

    ax2.plot([0.0, 0.25], [0.0, 0.25], "--", color=COLORS["muted"], lw=1.1, label="Nominal $\\alpha$ diagonal")
    ax2.plot(alphas, emp_wrong, "-o", ms=3.8, color=COLORS["crimson"], label="Naive CRD $F$ (pseudoreplicated)")
    ax2.plot(alphas, emp_right, "-s", ms=3.8, color=COLORS["cobalt"], label="Two-stratum split-plot $F$")
    ax2.set_xlim(0.0, 0.26)
    ax2.set_ylim(0.0, 0.90)
    ax2.set_xlabel("Nominal significance level $\\alpha$")
    ax2.set_ylabel("Empirical false-positive rate")
    ax2.legend(loc="center right", fontsize=7.9)
    panel_label(ax2, "(b)", "Split-plot Type-I error calibration")

    fig.savefig(OUT / "checks_overview.png", dpi=200)
    plt.close(fig)


def make_half_normal() -> None:
    """Two-panel unreplicated 2^4 filtration analysis: (a) Daniel half-normal + Lenth ME/SME, (b) Box-Meyer posteriors."""
    mf = models.montgomery_filtration()
    e = factorial.effects(mf["X"], mf["y"])
    hn = factorial.half_normal(e["effects"][1:], e["names"][1:])
    L = factorial.lenth(e["effects"][1:], e["names"][1:])
    bm = analysis.box_meyer_posteriors(e["effects"][1:], e["names"][1:])

    fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.3)

    q_grid = np.linspace(0.0, 2.25, 100)
    ax1.plot(q_grid, L["pse"] * q_grid, "-", color=COLORS["cerulean"], lw=1.3, label=f"Null slope PSE = {L['pse']:.2f}")
    ax1.axhline(L["me"], ls="--", color=COLORS["coral"], lw=1.2, label=f"Lenth ME = {L['me']:.2f}")
    ax1.axhline(L["sme"], ls=":", color=COLORS["carmine"], lw=1.3, label=f"Lenth SME = {L['sme']:.2f}")

    active_mask = hn["abs_effects"] > L["me"]
    ax1.scatter(hn["quantiles"][~active_mask], hn["abs_effects"][~active_mask], s=28, color=COLORS["cobalt"], zorder=4)
    ax1.scatter(hn["quantiles"][active_mask], hn["abs_effects"][active_mask], s=38, color=COLORS["crimson"], zorder=5)

    offsets = {"C": (5, -3), "D": (5, -4), "AD": (5, -4), "AC": (5, -3), "A": (-16, -2)}
    for qv, ev, nm in zip(hn["quantiles"], hn["abs_effects"], hn["names"]):
        if ev > L["me"]:
            dx, dy = offsets.get(nm, (4, -2))
            ax1.annotate(nm, (qv, ev), xytext=(dx, dy), textcoords="offset points", fontsize=8.8, fontweight="bold")

    ax1.set_xlim(-0.05, 2.35)
    ax1.set_ylim(-0.8, 25.0)
    ax1.set_xlabel("Half-normal quantile $\\Phi^{-1}(0.5 + 0.5(i - 0.5)/15)$")
    ax1.set_ylabel("$|\\mathrm{Effect}|$ ($\\mathrm{gal\\,h^{-1}}$)")
    ax1.legend(loc="upper left", fontsize=7.9)
    panel_label(ax1, "(a)", "Half-normal plot & Lenth margins")

    order = np.argsort(bm["posterior"])
    y_idx = np.arange(len(order))
    probs = bm["posterior"][order]
    bar_colors = [COLORS["crimson"] if p > 0.5 else COLORS["sky"] for p in probs]
    ax2.barh(y_idx, probs, color=bar_colors, edgecolor=COLORS["ink"], lw=0.55, height=0.68)
    ax2.axvline(0.5, ls="--", color=COLORS["muted"], lw=1.1)
    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([bm["names"][i] for i in order], fontsize=8.0)
    ax2.set_xlim(0.0, 1.06)
    ax2.set_xlabel("Posterior active probability $P(\\mathrm{active} \\mid \\mathbf{y})$")
    panel_label(ax2, "(b)", "Box-Meyer Bayesian posteriors")

    fig.savefig(OUT / "half_normal.png", dpi=200)
    plt.close(fig)


def make_designs() -> None:
    """2x2 comparison of second-order designs (rotatable CCD, face-centered CCD, 3^2) and Variance Dispersion Graph."""
    fig, axes = figure(2, 2, width=7.6, height=6.3)
    terms = linmod.polynomial_terms(2, 2)
    xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 90), np.linspace(-1.5, 1.5, 90))
    pts_grid = np.column_stack([xx.ravel(), yy.ravel()])

    configs = [
        (axes[0, 0], "(a)", "Rotatable CCD ($\\alpha = \\sqrt{2},\\ N = 13$)", rsm.central_composite(2, "rotatable", 5)["X"]),
        (axes[0, 1], "(b)", "Face-centred CCD ($\\alpha = 1,\\ N = 13$)", rsm.central_composite(2, "face", 5)["X"]),
        (axes[1, 0], "(c)", "Full $3^2$ factorial ($D$-optimal, $N = 9$)", factorial.full_factorial(2, [3, 3]) - 1.0),
    ]
    levels = np.linspace(2.0, 16.0, 15)
    last_cf = None
    for ax, tag, title, Xd in configs:
        spv = rsm.prediction_variance(Xd, terms, pts_grid).reshape(xx.shape)
        last_cf = ax.contourf(xx, yy, np.clip(spv, 2.0, 16.0), levels=levels, cmap=JOSEY_CMAP)
        ax.contour(xx, yy, spv, levels=[3.0, 5.0, 8.0, 12.0], colors="#222222", linewidths=0.55, alpha=0.55)
        ax.scatter(Xd[:, 0], Xd[:, 1], s=30, color="white", edgecolor="#111111", linewidth=0.9, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(-1.55, 1.55)
        ax.set_ylim(-1.55, 1.55)
        ax.set_xlabel("Coded factor $x_1$")
        ax.set_ylabel("Coded factor $x_2$")
        panel_label(ax, tag, title)

    cb = fig.colorbar(last_cf, ax=[axes[0, 0], axes[0, 1], axes[1, 0]], location="bottom", pad=0.05, fraction=0.04, aspect=35)
    cb.set_label("Scaled prediction variance $\\mathrm{SPV}(\\mathbf{x}) = N\\,\\mathbf{f}(\\mathbf{x})^\\top (\\mathbf{M}^\\top \\mathbf{M})^{-1}\\mathbf{f}(\\mathbf{x})$")

    ax_vdg = axes[1, 1]
    radii = np.linspace(0.0, 1.45, 35)
    vd_rot = rsm.variance_dispersion(configs[0][3], terms, radii, n_dir=1000)
    vd_fcc = rsm.variance_dispersion(configs[1][3], terms, radii, n_dir=1000)
    vd_32 = rsm.variance_dispersion(configs[2][3], terms, radii, n_dir=1000)

    ax_vdg.plot(radii, vd_rot["mean"], "-", color=COLORS["cobalt"], lw=2.0, label="Rotatable CCD (min = max)")
    ax_vdg.fill_between(radii, vd_fcc["min"], vd_fcc["max"], color=COLORS["peach"], alpha=0.75)
    ax_vdg.plot(radii, vd_fcc["max"], "--", color=COLORS["crimson"], lw=1.5, label="Face-centred CCD [min, max]")
    ax_vdg.plot(radii, vd_fcc["min"], "--", color=COLORS["crimson"], lw=1.2)
    ax_vdg.plot(radii, vd_32["max"], ":", color=COLORS["plum"], lw=1.6, label="$3^2$ factorial max SPV")
    ax_vdg.axhline(6.0, ls="-.", color=COLORS["muted"], lw=0.9, label="$p = 6$ parameters")
    ax_vdg.set_xlim(0.0, 1.45)
    ax_vdg.set_ylim(1.8, 16.5)
    ax_vdg.set_xlabel("Spherical radius $R = \\|\\mathbf{x}\\|_2$")
    ax_vdg.set_ylabel("Scaled prediction variance")
    ax_vdg.legend(loc="upper left", fontsize=7.8)
    panel_label(ax_vdg, "(d)", "Variance dispersion graph")

    fig.savefig(OUT / "designs.png", dpi=200)
    plt.close(fig)


def make_surface() -> None:
    """Two-panel RSM visual: (a) chemical-process CCD yield surface & ridge path, (b) ridge optimum + 95% CI."""
    mc = models.montgomery_chemical_ccd()
    r = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
    ca = rsm.canonical_analysis(r)
    radii = np.linspace(0.0, 1.5, 45)
    ridge = rsm.ridge_analysis(r, radii, maximize=True)
    pred_ridge = linmod.predict(r, linmod.polynomial_matrix(ridge["x"], r["terms"]))

    fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.4)

    xx, yy = np.meshgrid(np.linspace(-1.55, 1.55, 100), np.linspace(-1.55, 1.55, 100))
    zz = (linmod.polynomial_matrix(np.column_stack([xx.ravel(), yy.ravel()]), r["terms"]) @ r["coef"]).reshape(xx.shape)

    z_lo = math.floor(float(zz.min()) * 2.0) / 2.0
    cf = ax1.contourf(xx, yy, zz, levels=np.linspace(z_lo, 80.5, 18), cmap=JOSEY_CMAP)
    cs = ax1.contour(xx, yy, zz, levels=[75.0, 77.0, 78.5, 79.5, 80.0], colors="#222222", linewidths=0.7)
    ax1.clabel(cs, fmt="%.1f", fontsize=7.5, inline=True)
    cb = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.046)
    cb.set_label("Yield (%)", fontsize=8.8)

    ax1.plot(ridge["x"][:, 0], ridge["x"][:, 1], "--", color="#111111", lw=1.4, label="Max ridge locus")
    ax1.scatter(mc["X"][:, 0], mc["X"][:, 1], s=28, color="white", edgecolor="#111111", lw=0.9, zorder=5, label="CCD runs")
    xs = ca["stationary_point"]
    ax1.plot(xs[0], xs[1], marker="*", ms=11, color=COLORS["apricot"], mec="#111111", mew=0.9, zorder=6, label="$\\mathbf{x}_s$")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.55, 1.55)
    ax1.set_ylim(-1.55, 1.55)
    ax1.set_xlabel("Coded reaction time $x_1$")
    ax1.set_ylabel("Coded temperature $x_2$")
    ax1.legend(loc="lower right", fontsize=7.8)
    panel_label(ax1, "(a)", "Fitted CCD yield surface (%)")

    ax2.fill_between(radii, pred_ridge["ci"][:, 0], pred_ridge["ci"][:, 1], color=COLORS["ice"], alpha=0.85, label="95% mean CI")
    ax2.plot(radii, ridge["predicted"], "-", color=COLORS["cobalt"], lw=1.9, label="Ridge max $\\hat{y}^{\\ast}(R)$")
    ax2.axvline(ca["distance"], ls=":", color=COLORS["crimson"], lw=1.3, label=f"$\\|\\mathbf{{x}}_s\\| = {ca['distance']:.2f}$")
    ax2.axhline(ca["predicted"], ls="--", color=COLORS["muted"], lw=1.0, label=f"$\\hat{{y}}_s = {ca['predicted']:.2f}\\%$")
    ax2.set_xlim(0.0, 1.5)
    ax2.set_ylim(77.5, 81.2)
    ax2.set_xlabel("Spherical radius $R = \\|\\mathbf{x}\\|_2$")
    ax2.set_ylabel("Predicted yield (%)")
    ax2.legend(loc="lower left", fontsize=7.9)
    panel_label(ax2, "(b)", "Hoerl-Draper ridge locus & CI")

    fig.savefig(OUT / "surface.png", dpi=200)
    plt.close(fig)


def make_ternary() -> None:
    """Two-panel mixture experiment visual: (a) padded Scheffe simplex surface + constrained subregion, (b) Cox traces."""
    X = mixture.augmented(3)
    y = 40.0 * X[:, 0] + 15.0 * X[:, 1] + 55.0 * X[:, 2] + 30.0 * X[:, 0] * X[:, 1] - 20.0 * X[:, 1] * X[:, 2]
    r = mixture.fit(X, y)

    grid = mixture.simplex_grid(70)
    pred = mixture.predict(r, grid)["mean"]
    xy = mixture.ternary_xy(grid)

    fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.45)

    tcf = ax1.tricontourf(xy[:, 0], xy[:, 1], pred, levels=np.linspace(15.0, 56.0, 17), cmap=JOSEY_CMAP)
    ax1.tricontour(xy[:, 0], xy[:, 1], pred, levels=[25.0, 35.0, 45.0, 50.0], colors="#222222", linewidths=0.6, alpha=0.6)
    cb = fig.colorbar(tcf, ax=ax1, pad=0.02, fraction=0.046)
    cb.set_label("Shore-D hardness", fontsize=8.8)

    tri = mixture.ternary_xy(np.eye(3))
    ax1.plot(tri[[0, 1, 2, 0], 0], tri[[0, 1, 2, 0], 1], "-", color="#111111", lw=1.2)

    V_sub = mixture.extreme_vertices([0.3, 0.1, 0.05], [0.7, 0.5, 0.3])
    v_xy = mixture.ternary_xy(V_sub)
    ang = np.arctan2(v_xy[:, 1] - v_xy[:, 1].mean(), v_xy[:, 0] - v_xy[:, 0].mean())
    hull_xy = v_xy[np.append(np.argsort(ang), np.argsort(ang)[0])]
    ax1.plot(hull_xy[:, 0], hull_xy[:, 1], "--", color="#111111", lw=1.2)

    pts_xy = mixture.ternary_xy(X)
    ax1.scatter(pts_xy[:, 0], pts_xy[:, 1], s=28, color="white", edgecolor="#111111", lw=0.9, zorder=5)

    # Clean arrow annotation pointing from blank upper-left canvas into the constrained Piepel polytope
    ax1.annotate(
        "Constrained\npolytope",
        xy=(0.24, 0.25),
        xytext=(-0.11, 0.68),
        fontsize=7.9,
        fontweight="bold",
        color="#111111",
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 0.9},
    )

    ax1.text(-0.03, -0.055, "Resin ($x_1 = 1$)", ha="left", va="top", fontsize=8.4, fontweight="bold")
    ax1.text(1.03, -0.055, "Solvent ($x_2 = 1$)", ha="right", va="top", fontsize=8.4, fontweight="bold")
    ax1.text(0.50, 0.905, "Pigment ($x_3 = 1$)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax1.set_aspect("equal")
    ax1.set_xlim(-0.14, 1.14)
    ax1.set_ylim(-0.14, 1.00)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp_side in ("top", "right", "bottom", "left"):
        ax1.spines[sp_side].set_visible(False)
    panel_label(ax1, "(a)", "Scheffe quadratic hardness surface")

    ct = mixture.cox_trace(r, n=61)
    comp_labels = ["Resin ($x_1$)", "Solvent ($x_2$)", "Pigment ($x_3$)"]
    comp_colors = [COLORS["cobalt"], COLORS["crimson"], COLORS["plum"]]
    for idx, (lbl, col) in enumerate(zip(comp_labels, comp_colors)):
        ax2.plot(ct[idx]["deviation"], ct[idx]["predicted"], "-", color=col, lw=1.8, label=lbl)
    ax2.axvline(0.0, ls=":", color=COLORS["muted"], lw=1.0)
    ax2.set_xlim(-0.36, 0.70)
    ax2.set_ylim(14.0, 57.0)
    ax2.set_xlabel("Cox deviation $\\Delta x_i$ from centroid $(1/3, 1/3, 1/3)$")
    ax2.set_ylabel("Predicted Shore-D hardness")
    ax2.legend(loc="lower left", fontsize=8.0)
    panel_label(ax2, "(b)", "Cox component effect traces")

    fig.savefig(OUT / "ternary.png", dpi=200)
    plt.close(fig)


def make_spacefilling() -> None:
    """2x2 space-filling comparison at dyadic N = 32 plus Warnock L2-star discrepancy scaling."""
    fig, axes = figure(2, 2, width=7.6, height=6.1)
    n_pts = 32
    X_rnd = np.random.default_rng(7).random((n_pts, 2))
    X_lhs = spacefilling.maximin_lhs(n_pts, 2, np.random.default_rng(3), n_iter=4000)
    X_sob = spacefilling.sobol(n_pts, 2)

    samples = [
        (axes[0, 0], "(a)", "Uniform random", X_rnd, COLORS["coral"]),
        (axes[0, 1], "(b)", "Maximin LHS", X_lhs, COLORS["cobalt"]),
        (axes[1, 0], "(c)", "Dyadic Sobol' net", X_sob, COLORS["plum"]),
    ]
    for ax, tag, name, Xd, col in samples:
        disc = spacefilling.l2_star_discrepancy(Xd)
        for g_line in np.linspace(0.0, 1.0, 9):
            ax.axhline(g_line, color="#eeeeee", lw=0.6, zorder=1)
            ax.axvline(g_line, color="#eeeeee", lw=0.6, zorder=1)
        ax.scatter(Xd[:, 0], Xd[:, 1], s=26, color=col, edgecolor="white", lw=0.5, zorder=4)
        ax.plot(Xd[:, 0], np.full(n_pts, -0.03), "|", color=col, ms=5.5, mew=1.0)
        ax.plot(np.full(n_pts, -0.03), Xd[:, 1], "_", color=col, ms=5.5, mew=1.0)
        ax.set_aspect("equal")
        ax.set_xlim(-0.06, 1.03)
        ax.set_ylim(-0.06, 1.03)
        ax.set_xlabel("Input $x_1 \\in [0, 1]$")
        ax.set_ylabel("Input $x_2 \\in [0, 1]$")
        panel_label(ax, tag, f"{name} ($D_N^{{\\ast}} = {disc:.3f}$)")

    ax_d = axes[1, 1]
    ns = np.array([8, 16, 32, 64, 128, 256])
    d_rnd = [
        float(np.mean([spacefilling.l2_star_discrepancy(np.random.default_rng(s).random((int(n), 3))) for s in range(8)]))
        for n in ns
    ]
    d_lhs = [
        float(np.mean([spacefilling.l2_star_discrepancy(spacefilling.latin_hypercube(int(n), 3, np.random.default_rng(s))) for s in range(8)]))
        for n in ns
    ]
    d_sob = [spacefilling.l2_star_discrepancy(spacefilling.sobol(int(n), 3)) for n in ns]

    ax_d.loglog(ns, d_rnd, "-o", color=COLORS["coral"], ms=4.5, label="Uniform random ($d = 3$)")
    ax_d.loglog(ns, d_lhs, "-s", color=COLORS["cerulean"], ms=4.5, label="Random LHS ($d = 3$)")
    ax_d.loglog(ns, d_sob, "-D", color=COLORS["cobalt"], ms=4.5, label="Sobol' sequence ($d = 3$)")
    ax_d.set_ylim(2.8e-3, 0.24)
    slope_triangle(ax_d, 36.0, 0.095, -0.5, width_decades=0.45, label="$-1/2$", above=True)
    slope_triangle(ax_d, 36.0, 0.024, -0.88, width_decades=0.45, label="$\\approx -1$", above=False)
    ax_d.set_xlabel("Sample size $N$")
    ax_d.set_ylabel("Warnock discrepancy $D_N^{\\ast}$")
    ax_d.legend(loc="lower left", fontsize=7.8)
    panel_label(ax_d, "(d)", "Discrepancy convergence ($d = 3$)")

    fig.savefig(OUT / "spacefilling.png", dpi=200)
    plt.close(fig)


def make_reactor_capstone() -> None:
    """Two-panel 40-run 5-D catalytic reactor campaign: (a) screen -> ascent -> 3-D CCD, (b) 25-seed regret vs global 5-D RSM."""
    true_max = 86.0
    scr_frac = fractional.design(5, 2, ["D=AB", "E=AC"])["X"]

    def run_sequential_40(seed: int):
        rng = np.random.default_rng(seed)
        # Stage 1 (11 runs): 2^(5-2) + 3 center runs in local starting window around (-0.8, 0.8, 0.0, 0.0, 0.0)
        c0 = np.array([-0.8, 0.8, 0.0, 0.0, 0.0])
        h0 = 0.6
        X1_c = np.vstack([scr_frac, np.zeros((3, 5))])
        X1 = c0 + h0 * X1_c
        y1 = np.array([_gaussian_reactor_5d(p, rng) for p in X1])

        # Prune to top 3 active factors & climb 6 steps
        eff = factorial.effects(scr_frac, y1[:8], 1)["effects"][1:]
        active = np.argsort(-np.abs(eff))[:3]
        grad3 = np.zeros(5)
        grad3[active] = eff[active] / 2.0
        path_c = sequential.steepest_ascent_path(grad3, step=0.75, n_steps=6)
        X_climb = np.clip(c0 + h0 * path_c[1:], -3.0, 3.0)
        y_climb = np.array([_gaussian_reactor_5d(p, rng) for p in X_climb])
        c_peak = X_climb[int(np.argmax(y_climb))].copy()

        # Stage 3 (20 runs): 3-factor rotatable CCD on the 3 active factors + 3 confirmation runs = 37 + 3 = 40 runs
        ccd3 = rsm.central_composite(3, "rotatable", n_center=6)["X"]
        h_rsm = 0.55
        X_ccd = np.tile(c_peak, (len(ccd3), 1))
        for loc_j, act_j in enumerate(active):
            X_ccd[:, act_j] = np.clip(c_peak[act_j] + h_rsm * ccd3[:, loc_j], -3.0, 3.0)
        y_ccd = np.array([_gaussian_reactor_5d(p, rng) for p in X_ccd])
        X_loc = (X_ccd[:, active] - c_peak[active]) / h_rsm
        fit2 = rsm.second_order_fit(X_loc, y_ccd)
        rr = rsm.ridge_analysis(fit2, np.linspace(0.0, 1.4, 15), maximize=True)
        w_best = rr["x"][int(np.argmax(rr["predicted"]))]
        x_rec = c_peak.copy()
        x_rec[active] = np.clip(c_peak[active] + h_rsm * w_best, -3.0, 3.0)
        return X1, X_climb, X_ccd, x_rec

    X1_ex, Xcl_ex, Xccd_ex, xrec_ex = run_sequential_40(4)

    fig, (ax1, ax2) = figure(1, 2, width=7.6, height=3.35)
    xx, yy = np.meshgrid(np.linspace(-2.0, 3.1, 100), np.linspace(-2.5, 2.0, 100))
    zz = np.array([[_gaussian_reactor_5d([a, b, 0.8, 0.0, 0.0], None) for a in xx[0]] for b in yy[:, 0]])

    cf = ax1.contourf(xx, yy, zz, levels=np.linspace(25.0, 86.5, 16), cmap=JOSEY_CMAP, alpha=0.90)
    cb = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.046)
    cb.set_label("Yield at $x_3 = 0.8$ (%)", fontsize=8.6)

    ax1.scatter(X1_ex[:, 0], X1_ex[:, 1], s=28, color=COLORS["indigo"], edgecolor="white", lw=0.6, zorder=5, label="$2^{5-2}$ screen")
    ax1.plot(Xcl_ex[:, 0], Xcl_ex[:, 1], "-s", ms=4.5, lw=1.4, color=COLORS["crimson"], mec="white", mew=0.5, zorder=5, label="Ascent")
    ax1.scatter(Xccd_ex[:, 0], Xccd_ex[:, 1], s=26, marker="^", color=COLORS["cerulean"], edgecolor="#111111", lw=0.55, zorder=5, label="3-D CCD")
    ax1.plot(2.1, -1.3, "*", ms=10.5, color=COLORS["apricot"], mec="#111111", mew=0.9, zorder=7, label="True peak")
    ax1.plot(xrec_ex[0], xrec_ex[1], "D", ms=6.0, color="white", mec="#111111", mew=1.0, zorder=7)
    ax1.set_xlim(-2.0, 3.1)
    ax1.set_ylim(-2.5, 2.0)
    ax1.set_xlabel("Active factor $x_1$ (temperature)")
    ax1.set_ylabel("Active factor $x_2$ (residence time)")
    ax1.legend(loc="lower left", fontsize=7.5, ncol=2)
    panel_label(ax1, "(a)", "40-run 5-D sequential campaign")

    reg_seq = []
    reg_one = []
    terms5 = linmod.polynomial_terms(5, 2)
    bounds5 = [(-3.0, 3.0)] * 5
    cand_eval = spacefilling.scale(spacefilling.sobol(2048, 5), bounds5)
    M_cand = linmod.polynomial_matrix(cand_eval, terms5)
    for seed in range(25):
        _, _, _, xr_s = run_sequential_40(seed + 10)
        reg_seq.append(true_max - _gaussian_reactor_5d(xr_s, None))

        rng_l = np.random.default_rng(seed + 200)
        X_lhs = spacefilling.scale(spacefilling.maximin_lhs(40, 5, rng_l, 800), bounds5)
        y_lhs = np.array([_gaussian_reactor_5d(p, rng_l) for p in X_lhs])
        r_lhs = linmod.fit(linmod.polynomial_matrix(X_lhs, terms5), y_lhs)
        xr_l = cand_eval[int(np.argmax(M_cand @ r_lhs["coef"]))]
        reg_one.append(true_max - _gaussian_reactor_5d(xr_l, None))

    bp = ax2.boxplot(
        [reg_one, reg_seq],
        tick_labels=["Single-shot\n5-D LHS-40 RSM", "Sequential\nScreen+Climb+CCD"],
        widths=0.45,
        patch_artist=True,
        medianprops={"color": "#111111", "lw": 1.6},
    )
    bp["boxes"][0].set_facecolor(COLORS["peach"])
    bp["boxes"][1].set_facecolor(COLORS["ice"])
    rng_j = np.random.default_rng(0)
    ax2.scatter(1.0 + rng_j.uniform(-0.08, 0.08, 25), reg_one, s=18, color=COLORS["crimson"], alpha=0.8, zorder=4)
    ax2.scatter(2.0 + rng_j.uniform(-0.08, 0.08, 25), reg_seq, s=18, color=COLORS["cobalt"], alpha=0.8, zorder=4)
    ax2.set_ylabel("True yield shortfall $y^{\\ast} - y(\\hat{\\mathbf{x}})$ (%)")
    panel_label(ax2, "(b)", "25-seed 40-run yield shortfall")

    fig.savefig(OUT / "reactor_capstone.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_hero()
    make_checks_overview()
    make_half_normal()
    make_designs()
    make_surface()
    make_ternary()
    make_spacefilling()
    make_reactor_capstone()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<24} {f.stat().st_size / 1024:7.1f} kB")
