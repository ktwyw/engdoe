"""README images: the hero animation and the gallery, computed with engdoe. Run: python tools/make_images.py"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engdoe import factorial, linmod, mixture, models, rsm, sequential, spacefilling  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def hero():
    """A screen, a climb and a central composite design, run in sequence over a contour map."""
    xx, yy = np.meshgrid(np.linspace(-3, 4.5, 90), np.linspace(-3.5, 3, 90))
    Z = np.array([[models.hill_process([a, b], None) for a in xx[0]] for b in yy[:, 0]])
    base, half = np.array([-1.5, 1.5]), 0.5
    X1 = factorial.full_factorial(2)
    y1 = np.array([models.hill_process(base + half * x, None) for x in X1])
    coef = linmod.fit(np.column_stack([np.ones(4), X1]), y1)["coef"][1:]
    path = base + half * sequential.steepest_ascent_path(coef, 1.0, 7)
    ys = [models.hill_process(p, None) for p in path]
    best = path[int(np.argmax(ys))]
    ccd = best + 0.7 * rsm.central_composite(2, "rotatable", 3)["X"]
    stages = [("screen: a 2^2 factorial", base + half * X1)] + [(f"steepest ascent, step {i}", path[: i + 1]) for i in range(1, len(path))] + [("central composite design at the top", ccd)]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=80)
    ax.contour(xx, yy, Z, 18, colors="0.7", linewidths=0.7)
    ax.set_xticks([])
    ax.set_yticks([])
    sc = ax.scatter([], [], s=40, color="C3", zorder=3)
    (ln,) = ax.plot([], [], "k-", lw=1)
    sc2 = ax.scatter([], [], s=28, color="C0", zorder=3)

    def update(f):
        k = min(f, len(stages) - 1)
        nm, pts = stages[k]
        if k == 0:
            sc.set_offsets(pts)
        elif k < len(stages) - 1:
            ln.set_data(pts[:, 0], pts[:, 1])
        else:
            sc2.set_offsets(pts)
        ax.set_title(nm)
        return [sc, ln, sc2]

    anim = FuncAnimation(fig, update, frames=len(stages) + 6)
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def half_normal():
    mf = models.montgomery_filtration()
    e = factorial.effects(mf["X"], mf["y"])
    hn = factorial.half_normal(e["effects"][1:], e["names"][1:])
    L = factorial.lenth(e["effects"][1:], e["names"][1:])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.scatter(hn["quantiles"], hn["abs_effects"], s=22)
    for q, v, n in zip(hn["quantiles"], hn["abs_effects"], hn["names"]):
        if v > L["me"]:
            ax.annotate(n, (q, v), fontsize=9, xytext=(4, -2), textcoords="offset points")
    ax.axhline(L["me"], ls=":", color="C3")
    ax.set_xlabel("half-normal quantile")
    ax.set_ylabel("|effect|")
    ax.set_title("Montgomery's 2^4: half-normal plot with Lenth's margin")
    fig.tight_layout()
    fig.savefig(OUT / "half_normal.png")
    plt.close(fig)


def surface():
    mc = models.montgomery_chemical_ccd()
    r = rsm.second_order_fit(mc["X"], mc["y"])
    ca = rsm.canonical_analysis(r)
    xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 70), np.linspace(-1.5, 1.5, 70))
    z = linmod.polynomial_matrix(np.column_stack([xx.ravel(), yy.ravel()]), r["terms"]) @ r["coef"]
    fig, ax = plt.subplots(figsize=(4.4, 4))
    cs = ax.contour(xx, yy, z.reshape(xx.shape), 14)
    ax.clabel(cs, fontsize=7)
    ax.scatter(*mc["X"].T, color="k", s=14)
    ax.plot(*ca["stationary_point"], "r*", ms=12)
    ax.set_aspect("equal")
    ax.set_title("CCD, fitted surface and its maximum")
    fig.tight_layout()
    fig.savefig(OUT / "surface.png")
    plt.close(fig)


def designs():
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
    terms = linmod.polynomial_terms(2, 2)
    for a, (nm, X) in zip(ax, (("rotatable CCD", rsm.central_composite(2)["X"]), ("face-centred CCD", rsm.central_composite(2, "face")["X"]), ("3^2 (D-optimal, 9 runs)", factorial.full_factorial(2, [3, 3]) - 1.0))):
        xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 60), np.linspace(-1.5, 1.5, 60))
        pv = rsm.prediction_variance(X, terms, np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        a.contourf(xx, yy, np.minimum(pv, 20), 20, cmap="viridis")
        a.scatter(*X.T, color="w", s=18, edgecolor="k")
        a.set_aspect("equal")
        a.set_title(nm, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("scaled prediction variance of three second-order designs", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "designs.png")
    plt.close(fig)


def ternary():
    X = mixture.augmented(3)
    y = 40 * X[:, 0] + 15 * X[:, 1] + 55 * X[:, 2] + 30 * X[:, 0] * X[:, 1] - 20 * X[:, 1] * X[:, 2]
    r = mixture.fit(X, y)
    grid = mixture.simplex_grid(60)
    pred = mixture.predict(r, grid)["mean"]
    xy = mixture.ternary_xy(grid)
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.tricontourf(xy[:, 0], xy[:, 1], pred, 16)
    tri = mixture.ternary_xy(np.eye(3))
    ax.plot(*tri[[0, 1, 2, 0]].T, "k-")
    ax.scatter(*mixture.ternary_xy(X).T, color="w", s=22, edgecolor="k")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("mixture design and Scheffé surface")
    fig.tight_layout()
    fig.savefig(OUT / "ternary.png")
    plt.close(fig)


def spacefill():
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.1))
    g = np.random.default_rng(0)
    for a, (nm, X) in zip(ax, (("random", g.random((40, 2))), ("maximin LHS", spacefilling.maximin_lhs(40, 2, np.random.default_rng(1), 3000)), ("Sobol", spacefilling.sobol(40, 2)))):
        a.scatter(*X.T, s=14)
        a.set_aspect("equal")
        a.set_title(f"{nm}: discrepancy {spacefilling.l2_star_discrepancy(X):.3f}", fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "spacefilling.png")
    plt.close(fig)


if __name__ == "__main__":
    hero()
    half_normal()
    surface()
    designs()
    ternary()
    spacefill()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<18} {f.stat().st_size / 1024:7.1f} kB")
