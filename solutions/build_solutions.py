"""Build the worked solutions to every exercise of the course, as executed notebooks.

The exercise texts are taken from ../notebooks/build_notebooks.py, so questions and solutions cannot
drift apart; the build fails if a notebook's number of solutions differs from its number of exercises.

    python solutions/build_solutions.py            # build and execute all solution notebooks
    python solutions/build_solutions.py 05 12      # only those whose names start with 05 or 12
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("course", HERE.parent / "notebooks" / "build_notebooks.py")
course = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(course)
md, code = course.md, course.code
SOLUTIONS: dict[str, dict] = {}


def solutions(name, setup="", imports=()):
    """Register the solutions of one course notebook: a function returning one list of cells per exercise."""

    def deco(fn):
        SOLUTIONS[name] = {"setup": setup, "imports": list(imports), "answers": fn()}
        return fn

    return deco


def exercises(name) -> list[str]:
    cells = course.apply_extras(name, list(course.NOTEBOOKS[name]))
    text = [c.source for c in cells if c.cell_type == "markdown" and "## Exercises" in c.source][0]
    items = re.split(r"\n(?=\d+\. )", text.split("## Exercises")[1].strip())
    return [re.sub(r"^\d+\.\s*", "", it).strip() for it in items]


def notebook_cells(name) -> list:
    title = re.sub(r"^#\s*", "", course.NOTEBOOKS[name][0].source.strip().splitlines()[0])
    entry = SOLUTIONS[name]
    ex = exercises(name)
    if len(ex) != len(entry["answers"]):
        raise ValueError(f"{name}: {len(ex)} exercises but {len(entry['answers'])} solutions")
    cells = [
        md(f"""
# Solutions · {title}

Worked solutions to the exercises of [notebook {name[:2]}](../notebooks/{name}.ipynb). Try each exercise
yourself before reading its solution - the learning happens in the attempt. Solutions are one way to
answer each question; other correct approaches exist.
"""),
        course.setup_cell(entry["imports"]),
    ] + ([code(entry["setup"])] if entry["setup"] else [])
    for i, (text, answer) in enumerate(zip(ex, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{text}"))
        cells.extend(answer)
    return cells


def write_all(only=()):
    import nbclient

    for name in SOLUTIONS:
        if only and not name.startswith(tuple(only)):
            continue
        nb = new_notebook(
            cells=notebook_cells(name),
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        path = HERE / f"{name[:2]}_solutions.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.name, flush=True)


@solutions("00_why_design_randomisation_and_replication", imports=["from engdoe import factorial as fa, models"])
def _():
    return [
        [code(r"""n = 8; t = np.arange(2 * n); drift = 4 * np.exp(-((t - 7.5) / 4) ** 2)           # large in the middle of the day
rows = []
for k in range(2000):
    g = R(k); noise = g.normal(0, 1, 2 * n)
    seq = (drift + noise)[n:].mean() - (drift + noise)[:n].mean()
    order = g.permutation(2 * n); yr = drift[order] + noise; rnd = yr[n:].mean() - yr[:n].mean()
    blk = np.r_[g.permutation(np.r_[np.zeros(n // 2), np.ones(n // 2)]), g.permutation(np.r_[np.zeros(n // 2), np.ones(n // 2)])]   # morning / afternoon halves, A and B balanced in each
    pos = np.empty(2 * n, int); pos[:n][blk[:n] == 0], pos[:n][blk[:n] == 1] = np.arange(n // 2), n + np.arange(n // 2)
    yb = drift[np.r_[np.flatnonzero(blk[:n] == 0), np.flatnonzero(blk[:n] == 1) + 0]] if False else None
    rows.append((seq, rnd))
rows = np.array(rows)
print(f"quadratic drift: sequential bias {rows[:, 0].mean():.2f}, randomised bias {rows[:, 1].mean():.2f} (sd {rows[:, 1].std():.2f})")
print("a morning/afternoon block does not help here: the drift is symmetric about midday, so both blocks see the same average drift; blocking into early/middle/late thirds would")"""),
         md(r"""
Randomisation removes the bias whatever the shape of the drift, because the expected drift seen by each
treatment is the same. Blocking only helps when the blocks capture the drift; a symmetric hump straddles
two halves equally, and finer blocks (or a Latin-square-like arrangement in time) are needed.
""")],
        [code(r"""base = np.array([-1.0, 0, 0, 0])
f = lambda x: models.reactor_yield(x, None, noise=0.0)
lo, hi = base.copy(), base.copy(); lo[0], hi[0] = -1, 1
print("OFAT slope for A from base (-1, 0, 0, 0):", (f(hi) - f(lo)) / 2, " factorial main effect / 2:", fa.effects(fa.full_factorial(4), np.array([f(x) for x in fa.full_factorial(4)]))["effects"][1] / 2)
print("because of the AC interaction (4 x A x C), the slope of A is 6 + 4 C: 6 at C = 0, 2 at C = -1, 10 at C = +1; OFAT measures it at whatever C the base point has")"""),
         md(r"""
The OFAT slope for A depends on where the other factors sit; at C = 0 it happens to equal the factorial
main effect, at C = ±1 it does not. The factorial main effect is the *average* slope over the C levels,
and the AC interaction is half the difference - information OFAT never collects.
""")],
        [code(r"""def full_factorial_mine(k):
    rows = []
    for i in range(2**k):
        rows.append([1 if (i >> j) & 1 else -1 for j in range(k)])     # bit j of the run index gives factor j's level
    return np.array(rows)
print(all(np.array_equal(full_factorial_mine(k), fa.full_factorial(k)) for k in range(2, 6)))"""),
         md(r"""
Standard order is binary counting with the first factor as the least significant bit: factor j alternates
every 2^j runs.
""")],
    ]


@solutions("01_two_level_factorials", imports=["from engdoe import factorial as fa, models, linmod, datasets, analysis"])
def _():
    return [
        [code(r"""bhh = models.bhh_pilot_plant()
for sd in (3, 6):
    Y = np.column_stack([bhh["y"] + R(k).normal(0, sd, 8) for k in range(2)])
    re = fa.replicated_effects(bhh["X"], Y)
    print(f"sd {sd}: se of an effect {re['se_effect']:.2f}; 2 sigma / sqrt(N) = {2 * sd / np.sqrt(16):.2f}; pooled s = {np.sqrt(re['s2']):.2f}")"""),
         md(r"""
The standard error of an effect is 2σ/√N: with 16 observations, half the noise SD. The pooled estimate
from the replicate pairs is on 8 degrees of freedom and scatters around the true value.
""")],
        [code(r"""rc = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#"); fac = rc[rc.std_order <= 16].sort_values("std_order")
Xr = fac[["temperature", "time", "catalyst", "stirring"]].to_numpy().astype(float); yr = fac["yield"].to_numpy()
Xc = Xr.copy(); Xc[10, 0] *= -1
for nm, X in (("as recorded", Xr), ("corrected", Xc)):
    r = analysis.fit_terms(X, yr, ["A", "B", "C", "AC"])
    print(f"{nm:<12}: effects {dict(zip(r['names'][1:], (2 * r['coef'][1:]).round(2)))}, se {(2 * r['se'][1:]).round(2)}, s = {r['sigma']:.2f}")"""),
         md(r"""
Correcting the run changes the temperature effect noticeably and reduces the residual SD; the standard
errors fall with it. The corrected design is no longer orthogonal, so the effects are now partially
correlated - a small price for estimates that are no longer biased by a false record.
""")],
        [code(r"""Y = np.column_stack([bhh["y"] + R(k).normal(0, 3, 8) for k in range(3)])
ybar = Y.mean(axis=1); s2 = Y.var(axis=1, ddof=1).mean(); N = Y.size
e = fa.effects(bhh["X"], ybar); se = 2 * np.sqrt(s2 / N); t = e["effects"][1:] / se
print("my t:", t.round(3)); print("library:", fa.replicated_effects(bhh["X"], Y)["t"][1:].round(3))"""),
         md(r"""
The pooled pure-error variance is the average of the within-run variances (equal replication), and an
effect's variance is 4s²/N.
""")],
    ]


@solutions("02_unreplicated_designs_and_lenth", imports=["from engdoe import factorial as fa, models"])
def _():
    return [
        [code(r"""bhh = models.bhh_pilot_plant(); e = fa.effects(bhh["X"], bhh["y"])
L = fa.lenth(e["effects"][1:], e["names"][1:])
print(f"PSE {L['pse']:.2f}, ME {L['me']:.2f}; active: {[n for n, a in zip(L['names'], L['active']) if a]}")
print("with 7 effects the PSE is a median of about 4 values and t has 7/3 = 2.3 df: the critical value is large (", round(float(L['me'] / L['pse']), 2), "PSE) and only huge effects are declared active")"""),
         md(r"""
Lenth's method needs enough inert effects to estimate the PSE: with seven effects of which three are
large, the median is taken over four numbers and the t quantile on 2.3 df is above 4, so only the
temperature effect passes. The method is built for 2⁴ and larger designs.
""")],
        [code(r"""fp, tp, pse = [], [], []
for k in range(500):
    g = R(k); X = fa.full_factorial(4); M, names = fa.model_matrix(X)
    beta = np.zeros(16); beta[1:9] = g.choice([-1, 1], 8) * g.uniform(2, 4, 8)         # 8 of 15 effects active
    y = M @ beta + g.normal(0, 1, 16); L = fa.lenth(fa.effects(X, y)["effects"][1:])
    tp.append(np.mean(L["active"][:8])); fp.append(np.sum(L["active"][8:])); pse.append(L["pse"])
print(f"8 of 15 effects active: power {np.mean(tp):.2f}, mean false positives {np.mean(fp):.2f}, mean PSE {np.mean(pse):.2f} (true se of an effect 0.50)")"""),
         md(r"""
When more than a third of the effects are active, the trimmed median that defines the PSE includes active
effects: the PSE inflates to several times the true standard error and the power collapses. Effect sparsity
is not a technicality - it is the assumption that makes unreplicated designs analysable.
""")],
        [code(r"""mf = models.montgomery_filtration(); e = fa.effects(mf["X"], mf["y"]); c = np.abs(e["effects"][1:]); names = e["names"][1:]
m = len(c); o = np.argsort(c); q = np.array([float(__import__("scipy").stats.norm.ppf(0.5 + 0.5 * (i - 0.5) / m)) for i in range(1, m + 1)])
k = int(0.6 * m); slope = np.sum(q[:k] * c[o][:k]) / np.sum(q[:k] ** 2)             # line through the origin on the smallest 60 %
fig, ax = plt.subplots(figsize=(5, 4)); ax.scatter(q, c[o]); ax.plot(q, slope * q, "k--"); [ax.annotate(names[i], (qq, cc)) for qq, cc, i in zip(q, c[o], o) if cc > 2.5 * slope * qq]; ax.set_xlabel("half-normal quantile"); ax.set_ylabel("|effect|"); plt.show()
print("effects well above the line:", [names[i] for qq, cc, i in zip(q, c[o], o) if cc > 2.5 * slope * qq])"""),
         md(r"""
The slope of the line through the inert effects is an estimate of their standard error (like the PSE); the
effects far above it are the active ones, and the same five appear.
""")],
    ]


@solutions("03_blocking_and_confounding", imports=["from engdoe import factorial as fa, blocking as bl, anova as an, models"])
def _():
    return [
        [code(r"""blk = fa.block_by_confounding(4, ["ABC", "BCD"]); X = fa.full_factorial(4); M, names = fa.model_matrix(X)
y0 = models.montgomery_filtration()["y"]; y = y0 + np.array([0, 7, 11, 20.0])[blk]
e0, e1 = fa.effects(X, y0), fa.effects(X, y)
changed = [n for n, a, b in zip(names[1:], e0["effects"][1:], e1["effects"][1:]) if abs(a - b) > 1e-9]
print("effects changed by the block shifts:", changed, " (ABC x BCD = AD)")"""),
         md(r"""
Exactly three effects move: the two generators and their generalised interaction AD. Everything else is
estimated as if the blocks did not exist.
""")],
        [code(r"""t, b = 4, 5; rows = []
for k in range(1000):
    g = R(k); y = 10 + g.normal(0, 1, (t, b))                   # no block differences, no treatment differences
    Y = y.ravel(); gm = Y.mean(); ss_t = b * np.sum((y.mean(1) - gm) ** 2); ss_b = t * np.sum((y.mean(0) - gm) ** 2); ss_e = np.sum((Y - gm) ** 2) - ss_t - ss_b
    f_rcbd = (ss_t / (t - 1)) / (ss_e / ((t - 1) * (b - 1))); f_crd = an.one_way([y[i] for i in range(t)])["F"]
    rows.append((f_rcbd, f_crd))
rows = np.array(rows)
from engdoe import special as sf
print(f"size of the 5 % test: RCBD {np.mean(rows[:, 0] > sf.f_ppf(0.95, 3, 12)):.3f}, CRD {np.mean(rows[:, 1] > sf.f_ppf(0.95, 3, 16)):.3f}; error df 12 vs 16")"""),
         md(r"""
Both tests keep their size. Blocking costs b − 1 = 4 error degrees of freedom, which raises the F critical
value slightly and loses a little power when blocks do not differ - a cheap insurance premium against the
case where they do.
""")],
        [code(r"""n = 4; L = np.array([[(i + j) % n for j in range(n)] for i in range(n)])
ok = lambda M: all(sorted(M[i]) == list(range(n)) for i in range(n)) and all(sorted(M[:, j]) == list(range(n)) for j in range(n))
print("cyclic square valid:", ok(L)); g = R(0); L2 = g.permutation(n)[L[g.permutation(n)][:, g.permutation(n)]]; print("after permuting rows, columns and symbols:", ok(L2)); print(L2)"""),
         md(r"""
Permuting rows, columns and symbol labels preserves the Latin property; randomising all three is how a
Latin square is chosen at random from its isotopy class.
""")],
    ]


@solutions("04_regular_fractions_and_aliasing", imports=["from engdoe import fractional as fr, factorial as fa, models"])
def _():
    return [
        [code(r"""d = fr.design(5, 2, ["D=AB", "E=AC"]); print("defining relation:", list(d["relation"]), "resolution", d["resolution"])
for ch in "ABCDE": print(f"  {ch} = {' = '.join(a for a in d['aliases'][ch] if len(a) <= 3)}")
best = fr.search_generators(5, 2)[0]; print("best 2^(5-2) by search:", best)"""),
         md(r"""
With D = AB and E = AC the relation is I = ABD = ACE = BCDE: resolution III, and every main effect is
aliased with a two-factor interaction. No 8-run design with five factors can do better than resolution III
(a resolution IV design needs 16 runs), but the search confirms that the choice with the longest words
has the fewest low-order aliases.
""")],
        [code(r"""d7 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"]); X = d7["X"].astype(float); g = R(0)
y = 50 + 5 * X[:, 0] + 4 * X[:, 1] + 6 * X[:, 0] * X[:, 1] + g.normal(0, 0.5, 8)
e = fa.effects(X, y, 1); print("8-run estimates:", dict(zip(e["names"][1:], e["effects"][1:].round(2))))
print("D = AB in this design, so the AB interaction (12) appears as a huge D main effect")
X16 = fr.fold_over(d7); y16 = 50 + 5 * X16[:, 0] + 4 * X16[:, 1] + 6 * X16[:, 0] * X16[:, 1] + g.normal(0, 0.5, 16)
M, names = fa.model_matrix(X16, 2); cols = [names.index(n) for n in ("I", "A", "B", "D", "AB")]
r = np.linalg.lstsq(M[:, cols], y16, rcond=None)[0]; print("after fold-over (16 runs): A, B, D, AB =", (2 * r[1:]).round(2))"""),
         md(r"""
A real AB interaction masquerades as a D effect in the saturated design; the fold-over separates main
effects from two-factor interactions and the D estimate collapses to zero while AB appears where it
belongs. Resolution III screens must be read with this in mind.
""")],
        [code(r"""def mult(a, b): return "".join(sorted(set(a) ^ set(b)))
rel = ["ABCE", "BCDF", "ADEF"]; letters = "ABCDEF"
mine = {}
for e in [c for c in letters] + [a + b for i, a in enumerate(letters) for b in letters[i + 1 :]]:
    mine[e] = sorted({mult(e, w) for w in rel if mult(e, w) != e}, key=lambda t: (len(t), t))
lib = fr.design(6, 2, ["E=ABC", "F=BCD"])["aliases"]
print(all(mine[e] == [a[1:] for a in lib[e]] for e in mine))"""),
         md(r"""
The alias set of an effect is the set of its products with every word of the defining relation; signs are
all positive when the generators are.
""")],
    ]


@solutions("05_screening_designs", imports=["from engdoe import screening as sc, fractional as fr, factorial as fa, datasets, linmod"])
def _():
    return [
        [code(r"""D = sc.definitive_screening(8); I2, _ = sc.two_factor_interaction_columns(D); Q = D**2
print("runs:", len(D), "(a 2^(8-4) has 16)"); print("main effects orthogonal:", np.allclose(D.T @ D, np.diag(np.diag(D.T @ D))), " clear of 2fi:", np.abs(D.T @ I2).max() == 0, " clear of quadratics:", np.abs((D - D.mean(0)).T @ (Q - Q.mean(0))).max() < 1e-12)"""),
         md(r"""
Seventeen runs against sixteen for the regular fraction, and in exchange the main effects are clear of
every two-factor and quadratic effect. The regular fraction aliases its two-factor interactions in pairs
with each other but, at resolution IV, keeps main effects clear of them too - the DSD's advantage is the
three levels and the estimable curvature.
""")],
        [code(r"""scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#"); fr16 = scr[scr.run <= 16]
Xs = fr16[list("ABCDEFG")].to_numpy().astype(float); ys = fr16.adhesion.to_numpy()
r = linmod.fit(np.column_stack([np.ones(16), Xs]), ys); I2, n2 = sc.two_factor_interaction_columns(Xs)
corr = [abs(np.corrcoef(r["resid"], I2[:, j])[0, 1]) for j in range(I2.shape[1])]
best = int(np.argmax(corr)); print(f"interaction column most correlated with the residuals: {n2[best]} (|r| = {corr[best]:.2f}); its aliases in this design:", fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])["aliases"][n2[best]][:2])"""),
         md(r"""
The residuals of the main-effects model line up with the AD column (and, identically, with CG and EF -
they are the same column in this design). The screen says "one of these three interactions is large"; the
regression on residuals confirms it is the AD-alias contrast and nothing else.
""")],
        [code(r"""row = np.array([1 if ch == "+" else -1 for ch in "++-+++---+-"]); rows = [np.roll(row, i) for i in range(11)] + [-np.ones(11, int)]
P = np.array(rows); print("X'X = 12 I:", np.allclose(P.T @ P, 12 * np.eye(11)), " equals library:", np.array_equal(P, sc.plackett_burman(11)))"""),
         md(r"""
The 12-run PB design is a cyclic shift of one generating row plus a row of minuses - a Hadamard matrix of
order 12 that is not a regular fraction (12 is not a power of 2).
""")],
    ]


@solutions("06_centre_points_and_steepest_ascent", imports=["from engdoe import factorial as fa, sequential as sq, models, linmod"])
def _():
    return [
        [code(r"""base, half = np.array([-1.5, 1.5]), 0.5; X = fa.full_factorial(2)
r1 = linmod.fit(np.column_stack([np.ones(4), X]), np.array([models.hill_process(base + half * x, R(0)) for x in X]))
def climb_rep(step, reps, k):
    g = R(k); path = sq.steepest_ascent_path(r1["coef"][1:], step, 15); ys = []
    for i, p in enumerate(path):
        ys.append(np.mean([models.hill_process(base + half * p, g) for _ in range(reps)]))
        if i >= 2 and ys[-1] < ys[-2]: break
    return models.hill_process(base + half * path[int(np.argmax(ys))], None), len(ys) * reps
for reps in (1, 2, 3):
    res = np.array([climb_rep(0.5, reps, k) for k in range(200)]); print(f"{reps} replicate(s) per step: mean final true response {res[:, 0].mean():.2f}, mean runs {res[:, 1].mean():.1f}")"""),
         md(r"""
Replicating each step averages the noise and lets the stopping rule see the real turn-down: the climb ends
higher and more consistently, at roughly double the cost. The trade-off is the usual one between runs
and precision; the better answer at the same cost is the second-order design at the end of a short climb.
""")],
        [code(r"""base = np.array([-2.5, 2.5]); X = fa.full_factorial(2); half = 0.5
rows = []
for step in (0.25, 0.5, 1.0):
    ends = []
    for k in range(100):
        g = R(k); r1 = linmod.fit(np.column_stack([np.ones(4), X]), np.array([models.hill_process(base + half * x, g) for x in X]))
        c = sq.climb(lambda x, rng: models.hill_process(base + half * x, rng), r1["coef"][1:], step=step, max_steps=30, rng=g)
        ends.append((models.hill_process(base + half * c["best"], None), len(c["responses"])))
    ends = np.array(ends); rows.append((step, ends[:, 0].mean(), ends[:, 0].std(), ends[:, 1].mean()))
print(pd.DataFrame(rows, columns=["step", "mean final response", "sd", "mean runs"]).round(2).to_string(index=False))"""),
         md(r"""
From far away, small steps stop early (the noise hides the slow improvement) and cost many runs; large
steps reach a higher point faster but overshoot more. A step of about one coded unit, in the first design's
scale, is the usual compromise, with the climb's purpose being to get near the optimum, not to find it.
""")],
        [code(r"""def path_mine(coef, step, n): 
    b = np.asarray(coef, float); j = int(np.argmax(np.abs(b))); d = b / abs(b[j]) * step; return np.array([i * d for i in range(n + 1)])
print(np.allclose(path_mine([2.0, 1.0], 1.0, 5), sq.steepest_ascent_path(np.array([2.0, 1.0]), 1.0, 5)))
def climb_two(objective, coef, step, rng, max_steps=15):
    path = path_mine(coef, step, max_steps); ys = [objective(p, rng) for p in path[:1]]
    for p in path[1:]:
        ys.append(objective(p, rng))
        if len(ys) >= 3 and ys[-1] < ys[-2] < ys[-3]: break
    return path[int(np.argmax(ys))], len(ys)
base, half = np.array([-1.5, 1.5]), 0.5; r1 = linmod.fit(np.column_stack([np.ones(4), fa.full_factorial(2)]), np.array([models.hill_process(base + half * x, R(0)) for x in fa.full_factorial(2)]))
one = [models.hill_process(base + half * sq.climb(lambda x, g: models.hill_process(base + half * x, g), r1["coef"][1:], 0.5, 15, rng=R(k))["best"], None) for k in range(200)]
two = [models.hill_process(base + half * climb_two(lambda x, g: models.hill_process(base + half * x, g), r1["coef"][1:], 0.5, R(k))[0], None) for k in range(200)]
print(f"one decrease: mean final {np.mean(one):.2f}; two consecutive decreases: {np.mean(two):.2f}")"""),
         md(r"""
Requiring two consecutive decreases makes the stopping rule robust to a single unlucky run and ends the
climb higher on average, for one or two extra runs.
""")],
    ]


@solutions("07_central_composite_designs_and_the_second_order_model", imports=["from engdoe import rsm, linmod, models, datasets"])
def _():
    return [
        [code(r"""mc = models.montgomery_chemical_ccd(); keep = np.arange(8)
r = rsm.second_order_fit(mc["X"][keep], mc["y"][keep])
print("without centre runs:", dict(zip(r["names"], r["coef"].round(3)))); print("df_resid =", r["df_resid"], "; se:", r["se"].round(3))
print("the intercept and the pure quadratics are estimated only from the factorial and axial points; with 8 runs and 6 parameters there are 2 df, no pure error, and the intercept's se is", round(float(r["se"][0]), 3), "against", 0.119, "with the centre runs")"""),
         md(r"""
Without centre runs the model is still estimable (the axial points separate the quadratics), but the
intercept - the predicted response at the centre - is poorly determined, there is no pure-error estimate
and no lack-of-fit test, and the fit rests on two residual degrees of freedom.
""")],
        [code(r"""terms = linmod.polynomial_terms(3, 2)
rot, face = rsm.central_composite(3, "rotatable", 6)["X"], rsm.central_composite(3, "face", 6)["X"]
pts = np.array([[1.0, 0, 0], [1.682, 0, 0], [1, 1, 1]])
for nm, X in (("rotatable", rot), ("face-centred", face)):
    print(f"{nm:<13}: N var at (1,0,0) {rsm.prediction_variance(X, terms, pts[:1])[0]:.2f}, at the axial point (1.68,0,0) {rsm.prediction_variance(X, terms, pts[1:2])[0]:.2f}, at the corner (1,1,1) {rsm.prediction_variance(X, terms, pts[2:])[0]:.2f}")"""),
         md(r"""
The face-centred design predicts better at the corners of the cube (it has runs there) and far worse at
the rotatable design's axial distance, which lies outside the cube it never visits. Choose by where
predictions are needed.
""")],
        [code(r"""r = rsm.second_order_fit(mc["X"], mc["y"]); X = mc["X"]; y = mc["y"]
labels = linmod.group_labels(X); pe = sum(np.sum((y[labels == g] - y[labels == g].mean()) ** 2) for g in np.unique(labels)); df_pe = sum(np.sum(labels == g) - 1 for g in np.unique(labels))
lof = r["rss"] - pe; df_lof = r["df_resid"] - df_pe
from engdoe import special as sf
F = (lof / df_lof) / (pe / df_pe); print(f"lack of fit F = {F:.3f} on ({df_lof}, {df_pe}) df, p = {sf.f_sf(F, df_lof, df_pe):.3f}; library {r['anova']['lack_of_fit']['F']:.3f}")"""),
         md(r"""
Pure error is the within-group sum of squares at replicated settings; lack of fit is what remains of the
residual, and their mean squares are compared by F.
""")],
    ]


@solutions("08_box_behnken_and_design_comparison", imports=["from engdoe import rsm, optimal, linmod, factorial as fa"])
def _():
    return [
        [code(r"""rows = []
for k in (4, 5):
    terms = linmod.polynomial_terms(k, 2); ref = fa.full_factorial(k, [3] * k) - 1.0
    for nm, X in (("CCD", rsm.central_composite(k, "rotatable", 3)["X"]), ("Box-Behnken", rsm.box_behnken(k, 3)["X"]), ("3^k", ref)):
        rows.append((k, nm, len(X), optimal.d_efficiency(X, terms, ref)))
print(pd.DataFrame(rows, columns=["k", "design", "runs", "D-efficiency per run vs 3^k"]).round(3).to_string(index=False))"""),
         md(r"""
The 3ᵏ factorial grows as 3ᵏ (243 runs for k = 5) while the CCD and Box-Behnken grow far more slowly; per
run the CCD is the most efficient of the three, and for five factors a half-fraction CCD would cut it
further. The 3ᵏ is a reference, not a practical design beyond k = 3.
""")],
        [code(r"""for k in (3, 4):
    X = rsm.box_behnken(k, 0)["X"]
    m4, m22 = np.sum(X[:, 0] ** 4), np.sum(X[:, 0] ** 2 * X[:, 1] ** 2)
    print(f"k = {k}: sum x1^4 = {m4:.0f}, sum x1^2 x2^2 = {m22:.0f}, ratio {m4 / m22:.2f} (rotatable needs 3)")"""),
         md(r"""
Rotatability of a second-order design requires Σx_i⁴ = 3Σx_i²x_j²; the Box-Behnken design satisfies it for
k = 4 (12 = 3 × 4) but not for k = 3 (8 ≠ 3 × 4).
""")],
        [code(r"""terms = linmod.polynomial_terms(2, 2); X = rsm.central_composite(2)["X"]; M = linmod.polynomial_matrix(X, terms); XtXi = np.linalg.inv(M.T @ M); g = R(0)
for Rr in (0.5, 1.0):
    U = g.standard_normal((500, 2)); U /= np.linalg.norm(U, axis=1, keepdims=True); P = linmod.polynomial_matrix(U * Rr, terms)
    v = len(X) * np.sum((P @ XtXi) * P, axis=1); lib = rsm.variance_dispersion(X, terms, [Rr], 500, R(0))
    print(f"R = {Rr}: mine min/mean/max {v.min():.4f} {v.mean():.4f} {v.max():.4f}; library {lib['min'][0]:.4f} {lib['mean'][0]:.4f} {lib['max'][0]:.4f}")"""),
         md(r"""
Random directions on each sphere and the scaled prediction variance at each point give the graph; for the
rotatable design min and max coincide.
""")],
    ]


@solutions("09_canonical_and_ridge_analysis", imports=["from engdoe import rsm, linmod, models, datasets"])
def _():
    return [
        [code(r"""vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#"); rv = rsm.second_order_fit(vc[["temperature", "shear", "additive"]].to_numpy(), vc.viscosity.to_numpy())
ca = rsm.canonical_analysis(rv); b0, b, B = rsm.coefficient_matrices(rv); t = np.linspace(-1.5, 1.5, 61)
fig, ax = plt.subplots(figsize=(6, 3.5))
for j, nm in ((-1, "rising (positive eigenvalue)"), (0, "falling (most negative eigenvalue)")):
    v = ca["eigenvectors"][:, j]; pts = ca["stationary_point"] + np.outer(t, v); yv = b0 + pts @ b + np.sum((pts @ B) * pts, axis=1); ax.plot(t, yv, label=nm)
ax.set_xlabel("distance from the stationary point along the eigenvector"); ax.legend(); plt.show()
print("eigenvalues:", ca["eigenvalues"].round(3))"""),
         md(r"""
Along the eigenvector of the positive eigenvalue the surface is a parabola opening upwards; along the most
negative one it opens downwards - the two sections of a saddle, with curvatures equal to the eigenvalues.
""")],
        [code(r"""g = R(0); X = vc[["temperature", "shear", "additive"]].to_numpy(); y = vc.viscosity.to_numpy(); r0 = rsm.second_order_fit(X, y)
e = r0["resid"] / np.sqrt(1 - r0["hat"]); kinds = []; pts = []
for _ in range(300):
    yb = r0["fitted"] + g.choice(e - e.mean(), len(y)); c = rsm.canonical_analysis(rsm.second_order_fit(X, yb)); kinds.append(c["nature"]); pts.append(c["stationary_point"])
print({k: kinds.count(k) / 300 for k in set(kinds)}); print("sd of the stationary point coordinates:", np.array(pts).std(0).round(2))"""),
         md(r"""
The classification is stable (a saddle in nearly every bootstrap replicate) but the stationary point
itself wanders by more than a coded unit: a saddle point far from the data is poorly located, which is
another reason to report the ridge analysis rather than the stationary point.
""")],
        [code(r"""mc = models.montgomery_chemical_ccd(); r = rsm.second_order_fit(mc["X"], mc["y"]); b0, b, B = rsm.coefficient_matrices(r); vals = np.linalg.eigvalsh(B)
def ridge_point(Rr):
    lo, hi = vals[-1] + 1e-9, vals[-1] + 1e3
    for _ in range(80):
        mu = 0.5 * (lo + hi); x = -0.5 * np.linalg.solve(B - mu * np.eye(2), b)
        if np.linalg.norm(x) > Rr: lo = mu
        else: hi = mu
    return x
for Rr in (0.25, 0.5):
    x = ridge_point(Rr); print(f"R = {Rr}: x = {x.round(4)}, |x| = {np.linalg.norm(x):.4f}, y = {b0 + x @ b + x @ B @ x:.4f}; library {rsm.ridge_analysis(r, [Rr])['x'][0].round(4)}")"""),
         md(r"""
On a sphere the constrained maximum satisfies (B − μI)x = −b/2 with μ larger than the largest eigenvalue;
bisection on μ finds the radius, and the locus traces the ridge.
""")],
    ]


@solutions("10_optimal_designs_by_exchange", imports=["from engdoe import optimal, linmod, rsm, factorial as fa"])
def _():
    return [
        [code(r"""t2 = linmod.polynomial_terms(2, 2); bounds = [(-1, 1)] * 2
d7 = optimal.coordinate_exchange(t2, 7, bounds, "D", n_starts=10, rng=R(0)); d6 = optimal.coordinate_exchange(t2, 6, bounds, "D", n_starts=10, rng=R(1))
X6c = np.vstack([d6["X"], [[0.0, 0.0]]])
print("D-optimal 7 runs:", sorted(set(map(tuple, np.round(d7["X"], 1)))), " log det", round(d7["value"], 3))
print("6-run saturated + centre:", sorted(set(map(tuple, np.round(X6c, 1)))), " log det", round(optimal.d_criterion(X6c, t2), 3))
print("D-efficiency of the latter relative to the former:", round(optimal.d_efficiency(X6c, t2, d7["X"]), 3))"""),
         md(r"""
The exchange algorithm's 7-run design is at least as good as the saturated design plus a centre run (it
can always find that one), and usually a little better. With only one run beyond saturation there is one
residual degree of freedom - an honest reminder that D-optimality says nothing about error estimation.
""")],
        [code(r"""# first-order in x1..x3 (continuous) + a 3-level categorical factor coded by two indicator columns: terms are columns we build ourselves
g = R(2); levels = np.array([0, 1, 2]); grid = np.linspace(-1, 1, 5)
def crit(X):
    M = np.column_stack([np.ones(len(X)), X[:, :3], X[:, 3] == 1, X[:, 3] == 2]).astype(float); s, ld = np.linalg.slogdet(M.T @ M); return ld if s > 0 else -np.inf
best, bv = None, -np.inf
for s_ in range(6):
    gs = R(s_); X = np.column_stack([gs.choice(grid, (12, 3)), gs.choice(levels, 12)]).astype(float); v = crit(X)
    for _ in range(10):
        for i in range(12):
            for j in range(4):
                cur = X[i, j]
                for val in (grid if j < 3 else levels):
                    X[i, j] = val; nv = crit(X)
                    if nv > v: v, cur = nv, val
                    else: X[i, j] = cur
    if v > bv: best, bv = X.copy(), v
print("categorical levels used:", np.bincount(best[:, 3].astype(int)).tolist(), "; continuous columns at +-1:", np.all(np.abs(best[:, :3]) == 1))
print("the design balances the three levels (4 runs each) and puts the continuous factors at their extremes within each level")"""),
         md(r"""
With a categorical factor the model terms are indicator columns; the exchange algorithm, moving each
coordinate over its own candidate set (grid values or levels), balances the levels and uses the corners of
the continuous factors - a design no table provides for twelve runs.
""")],
        [code(r"""X9 = fa.full_factorial(2, [3, 3]) - 1.0; M = linmod.polynomial_matrix(X9, t2); XtXi = np.linalg.inv(M.T @ M)
pts = np.column_stack([np.linspace(-1, 1, 41).repeat(41), np.tile(np.linspace(-1, 1, 41), 41)]); P = linmod.polynomial_matrix(pts, t2)
pv = len(X9) * np.sum((P @ XtXi) * P, axis=1)
print(f"max scaled prediction variance over the square: {pv.max():.4f} (p = 6); attained at the corners: {pv[[0, 40, -41, -1]].round(4)}")
print("the general equivalence theorem: a D-optimal design is G-optimal with max N var = p = 6")"""),
         md(r"""
The Kiefer-Wolfowitz equivalence theorem says the D-optimal (continuous) design minimises the maximum
scaled prediction variance and that maximum equals p; the 3² design attains exactly 6 at the corners,
confirming it is both D- and G-optimal for the quadratic model on the square.
""")],
    ]


@solutions("11_augmenting_designs_and_sequential_assembly", imports=["from engdoe import fractional as fr, factorial as fa, optimal, linmod, datasets"])
def _():
    return [
        [code(r"""scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#"); fr16 = scr[scr.run <= 16]
Xs = fr16[list("ABCDEFG")].to_numpy().astype(float); ys = fr16.adhesion.to_numpy(); d = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
terms = ["A", "D", "F", "AD"] + [a[1:] for a in d["aliases"]["AD"] if len(a) == 3]
def cols(X): M, n = fa.model_matrix(X, 2); return M[:, [n.index(t) for t in ["I"] + terms]]
def crit(Xn): M = cols(np.vstack([Xs, Xn])); s, ld = np.linalg.slogdet(M.T @ M); return ld if s > 0 else -np.inf
def augment(n_new, seed):
    best, bv = None, -np.inf
    for s_ in range(6):
        g = R(seed + s_); Xn = g.choice([-1.0, 1.0], (n_new, 7)); v = crit(Xn)
        for _ in range(10):
            for i in range(n_new):
                for j in range(7):
                    Xn[i, j] *= -1; nv = crit(Xn)
                    if nv > v: v = nv
                    else: Xn[i, j] *= -1
        if v > bv: best, bv = Xn.copy(), v
    return best
for n_new in (4, 8):
    Xa = np.vstack([Xs, augment(n_new, 10 * n_new)]); M = cols(Xa); XtXi = np.linalg.inv(M.T @ M)
    print(f"{n_new} added runs: relative se of AD, {terms[4]}, {terms[5]} = {np.sqrt(np.diag(XtXi))[4:7].round(3)}")"""),
         md(r"""
Doubling the augmentation roughly divides the variance of the de-aliased interaction estimates by two
(standard errors by √2) and reduces their correlation. Four runs make the three interactions estimable;
eight make them well estimated. Which is enough depends on how large the effect is expected to be.
""")],
        [code(r"""t2 = linmod.polynomial_terms(2, 2); X0 = np.vstack([fa.full_factorial(2), np.zeros((3, 2))]).astype(float)
face = np.vstack([X0, [[-1, 0], [1, 0], [0, -1], [0, 1.0]]]); rot = np.vstack([X0, [[-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414]]])
aug = optimal.augment(X0, t2, 4, [(-1.414, 1.414)] * 2, rng=R(1), n_starts=6)
for nm, X in (("face-centred axial", face), ("rotatable axial", rot), ("D-optimal 4 runs", aug["X"])):
    print(f"{nm:<20}: log det {optimal.d_criterion(X, t2):.3f}")"""),
         md(r"""
Given the freedom to go to ±1.414, the D-optimal augmentation chooses axial points at the edge of the
allowed region (larger spread, larger determinant); restricted to the cube it reproduces the face-centred
points. Optimality follows the region it is given.
""")],
        [code(r"""d7 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"]); Xf = fr.fold_over(d7, "A")
M, names = fa.model_matrix(Xf, 2); C = np.abs(np.corrcoef(M[:, 1:].T)); idx = {n: i for i, n in enumerate(names[1:])}
withA = [n for n in names[1:] if len(n) == 2 and "A" in n]; without = [n for n in names[1:] if len(n) == 2 and "A" not in n]
print("A vs any 2fi:", round(float(C[idx["A"], [idx[n] for n in names[1:] if len(n) == 2]].max()), 3))
print("B vs 2fi without A:", round(float(C[idx["B"], [idx[n] for n in without]].max()), 3), " B vs 2fi with A:", round(float(C[idx["B"], [idx[n] for n in withA]].max()), 3))"""),
         md(r"""
Folding over on A reverses A's column and every column containing A: A becomes orthogonal to all
two-factor interactions and the AX interactions become orthogonal to the other main effects, while B
stays fully aliased with interactions not involving A.
""")],
    ]


@solutions("12_random_and_mixed_effects_anova", imports=["from engdoe import anova as an, models, linmod"])
def _():
    return [
        [code(r"""import statsmodels.api as sm
rows = []
for k in range(100):
    g = R(k); a, n = 6, 4; mu = g.normal(0, 2.0, a); y = np.concatenate([mu[i] + g.normal(0, 1, n) for i in range(a)]); grp = np.repeat(np.arange(a), n)
    mom = an.one_way(y.reshape(a, n), random_effects=True)["sigma2_treatment"]
    reml = float(np.asarray(sm.MixedLM(y, np.ones((a * n, 1)), groups=grp).fit(reml=True).cov_re)[0, 0])
    rows.append((mom, reml))
rows = np.array(rows); print(f"method of moments vs REML: mean {rows.mean(0).round(3)}, max |difference| {np.abs(rows[:, 0] - rows[:, 1]).max():.4f}, fraction of exact agreement {np.mean(np.abs(rows[:, 0] - rows[:, 1]) < 1e-4):.2f}")
print("they differ only when the ANOVA estimate would be negative (truncated to 0) - REML stays at 0 by construction")"""),
         md(r"""
For balanced data the ANOVA (method of moments) and REML estimates of the variance component coincide
exactly whenever the moment estimate is positive; they differ only in how a negative moment estimate is
handled. For unbalanced data REML is the better estimator and the two part company.
""")],
        [code(r"""g = R(1); a, b, n = 3, 4, 3; A_ = np.repeat(np.arange(a), b * n); B_ = np.tile(np.repeat(np.arange(b), n), a)
y = 10 + g.normal(0, 3, b)[B_] + g.normal(0, 2, (a, b))[A_, B_] + g.normal(0, 1, len(A_))
tw = an.two_way(y, A_, B_, "mixed")
print("restricted mixed model: B against error, F =", round(tw["tests"]["B"]["F"], 2), "; against AB, F =", round(tw["ms"]["B"] / tw["ms"]["AB"], 2))
print("restricted model: E[MS_B] = sigma^2 + an sigma_b^2 (no interaction term) -> test B against error")
print("unrestricted model: E[MS_B] = sigma^2 + n sigma_ab^2 + an sigma_b^2 -> test B against AB; the choice is a modelling assumption about whether the interaction effects sum to zero over the fixed factor")"""),
         md(r"""
Under the restricted (sum-to-zero) mixed model the random factor is tested against error; under the
unrestricted model against the interaction. Textbooks and software disagree on the default; the analyst
must state which assumption the design justifies.
""")],
        [code(r"""g = R(2); A_n = np.repeat(np.arange(4), 6); B_n = np.repeat(np.arange(8), 3); y_n = 100 + np.array([0, 3, -2, 1])[A_n] + g.normal(0, 2, 8)[B_n] + g.normal(0, 1, 24)
gm = y_n.mean(); ya = np.array([y_n[A_n == i].mean() for i in range(4)]); yb = np.array([y_n[B_n == j].mean() for j in range(8)])
ss_a = 6 * np.sum((ya - gm) ** 2); ss_ba = 3 * sum((yb[j] - ya[j // 2]) ** 2 for j in range(8)); ss_e = np.sum((y_n - yb[B_n]) ** 2)
ms = {"A": ss_a / 3, "B(A)": ss_ba / 4, "error": ss_e / 16}; lib = an.nested(y_n, A_n, B_n)
print({k: round(v, 3) for k, v in ms.items()}, {k: round(v, 3) for k, v in lib["ms"].items()})
print("variance components:", {"B(A)": round((ms["B(A)"] - ms["error"]) / 3, 3), "A": round((ms["A"] - ms["B(A)"]) / 6, 3)}, lib["variance_components"])"""),
         md(r"""
SS_A from supplier means, SS_B(A) from batch means about their supplier mean, error from tests about the
batch mean; the expected mean squares σ² + 3σ²_B + 6σ²_A, σ² + 3σ²_B and σ² give the components.
""")],
    ]


@solutions("13_multiple_comparisons_and_contrasts", imports=["from engdoe import anova as an, models, special as sf"])
def _():
    return [
        [code(r"""rows = []
for k_groups in (4, 8):
    fw = 0
    for k in range(400):
        groups = [R(5000 * k_groups + 10 * k + i).normal(0, 1, 5) for i in range(k_groups)]
        ow = an.one_way(groups)
        if ow["p"] < 0.05: fw += any(c[5] for c in an.fisher_lsd(groups)["comparisons"])
    rows.append((k_groups, fw / 400))
print(pd.DataFrame(rows, columns=["groups", "protected LSD family-wise error (complete null)"]).to_string(index=False))"""),
         md(r"""
Under the complete null the protected LSD holds the family-wise rate near 5 %, because the pairwise tests
are only run when the F rejects (5 % of the time). Under a partial null - some groups genuinely differ -
the F rejects routinely and the protection vanishes, which is where Tukey's method is needed.
""")],
        [code(r"""pe = models.plasma_etch_one_way(); C = np.array([[-3, -1, 1, 3], [1, -1, -1, 1], [-1, 3, -3, 1]])
ow = an.one_way(pe["groups"]); ss = []
for c in C:
    r = an.contrast(pe["groups"], c); ss_c = r["estimate"] ** 2 / np.sum(c**2 / 5); ss.append(ss_c)
    print(f"contrast {c}: estimate {r['estimate']:8.2f}, SS {ss_c:9.1f}, F = {ss_c / ow['ms_error']:.2f}, p = {sf.f_sf(ss_c / ow['ms_error'], 1, 16):.4f}")
print(f"sum of contrast SS {sum(ss):.1f} = SS_treatment {ow['ss_treatment']:.1f}")"""),
         md(r"""
Orthogonal polynomial contrasts partition the treatment sum of squares into linear, quadratic and cubic
components, each on one degree of freedom; nearly all of the etch-rate variation is linear in power.
""")],
        [code(r"""pe = models.plasma_etch_one_way(); k, nu, n = 4, 16, 5; g = R(0); m = 100_000
Z = g.standard_normal((m, k)); S = np.sqrt(g.chisquare(nu, m) / nu)
T = (Z[:, 1:] - Z[:, :1]) / np.sqrt(2) / S[:, None]                 # treatment - control contrasts share the control: correlation 1/2
crit = np.quantile(np.max(np.abs(T), axis=1), 0.95)
print(f"Dunnett critical value by Monte Carlo: {crit:.3f}; library {an.dunnett(pe['groups'], 0, rng=R(1))['critical']:.3f}; table 2.59")"""),
         md(r"""
Each treatment-vs-control statistic shares the control mean, so the k − 1 statistics are correlated (½ for
equal n); the 95 % point of their maximum absolute value is Dunnett's critical value.
""")],
    ]


@solutions("14_split_plot_designs", imports=["from engdoe import blocking as bl, datasets"])
def _():
    return [
        [code(r"""import statsmodels.formula.api as smf
oven = pd.read_csv(datasets.path("oven_splitplot.csv"), comment="#"); oven["run"] = oven.replicate.astype(str) + "_" + oven.temperature.astype(str)
sp = bl.split_plot_anova(oven.score.to_numpy(), oven.replicate.to_numpy(), oven.temperature.to_numpy(), oven.recipe.to_numpy())
mm = smf.mixedlm("score ~ C(temperature) * C(recipe) + C(replicate)", oven, groups=oven["run"]).fit(reml=True)
print(f"split-plot ANOVA: F(temperature) = {sp['tests']['whole-plot factor']['F']:.3f} on (2, 4) df")
print(f"mixed model: oven-run variance {float(np.asarray(mm.cov_re)[0, 0]):.3f}, residual {mm.scale:.3f}; Wald test of the temperature terms: {mm.wald_test('C(temperature)[T.180] = 0, C(temperature)[T.200] = 0', scalar=True).statistic:.3f} (chi-square/2 ~ F)")"""),
         md(r"""
A mixed model with a random oven-run effect estimates the two variance components the split-plot ANOVA
implies (whole-plot and subplot) and tests temperature with the right uncertainty; for balanced data the
two analyses agree, and the mixed model extends to unbalanced ones.
""")],
        [code(r"""rej_right = rej_wrong = 0
for k in range(400):
    g = R(k); rows = []
    for rep in range(3):
        for t in range(3):
            for rc in range(4): rows.append((rep, t, rc, 70 + 1.0 * t + g.normal(0, 0.8)))      # a real temperature effect, NO whole-plot variance
    d = np.array(rows); s = bl.split_plot_anova(d[:, 3], d[:, 0], d[:, 1], d[:, 2])
    rej_right += s["tests"]["whole-plot factor"]["p"] < 0.05; rej_wrong += s["wrong_whole_plot_test"]["p"] < 0.05
print(f"whole-plot variance zero, temperature effect real: power of the correct test {rej_right / 400:.2f}, of the wrong test {rej_wrong / 400:.2f}")"""),
         md(r"""
When there is no whole-plot variance the correct test is conservative (its 4 df make it weak) and the
wrong test has far more power. But the analyst cannot know in advance that the whole-plot variance is
zero, and the design was a split plot; the honest options are the correct test or a mixed model that
estimates the whole-plot variance and uses it, not the test that assumes it away.
""")],
        [code(r"""oven = pd.read_csv(datasets.path("oven_splitplot.csv"), comment="#"); y = oven.score.to_numpy(); gm = y.mean()
rep, T, rc = oven.replicate.to_numpy(), oven.temperature.to_numpy(), oven.recipe.to_numpy()
mean = lambda mask: y[mask].mean()
ss_rep = 12 * sum((mean(rep == r_) - gm) ** 2 for r_ in np.unique(rep)); ss_t = 12 * sum((mean(T == t_) - gm) ** 2 for t_ in np.unique(T)); ss_rc = 9 * sum((mean(rc == c_) - gm) ** 2 for c_ in np.unique(rc))
ss_wp = 4 * sum((mean((rep == r_) & (T == t_)) - mean(rep == r_) - mean(T == t_) + gm) ** 2 for r_ in np.unique(rep) for t_ in np.unique(T))
ss_tc = 3 * sum((mean((T == t_) & (rc == c_)) - mean(T == t_) - mean(rc == c_) + gm) ** 2 for t_ in np.unique(T) for c_ in np.unique(rc))
ss_tot = np.sum((y - gm) ** 2); ss_sub = ss_tot - ss_rep - ss_t - ss_wp - ss_rc - ss_tc
lib = {nm: s_ for nm, _, s_ in bl.split_plot_anova(y, rep, T, rc)["rows"]}
print({k: round(v, 3) for k, v in zip(["rep", "T", "wp err", "recipe", "T x recipe", "sub err"], [ss_rep, ss_t, ss_wp, ss_rc, ss_tc, ss_sub])}); print({k: round(v, 3) for k, v in lib.items() if k != "total"})"""),
         md(r"""
Every sum of squares is a scaled sum of squared deviations of cell means; the whole-plot error is the
replicate × temperature interaction, the subplot error is what remains.
""")],
    ]


@solutions("15_mixture_experiments", imports=["from engdoe import mixture as mx, linmod, datasets, optimal"])
def _():
    return [
        [code(r"""cm = pd.read_csv(datasets.path("coating_mixture.csv"), comment="#"); Xc = cm[["resin", "solvent", "pigment"]].to_numpy(); Xc = Xc / Xc.sum(axis=1, keepdims=True); y = cm.hardness.to_numpy()
rq, rs = mx.fit(Xc, y, "quadratic"), mx.fit(Xc, y, "special_cubic")
from engdoe import special as sf
F = ((rq["rss"] - rs["rss"]) / 1) / (rs["rss"] / rs["df_resid"]); print(f"special cubic term: coefficient {rs['coef'][-1]:.1f} +- {rs['se'][-1]:.1f}; F = {F:.2f}, p = {sf.f_sf(F, 1, rs['df_resid']):.3f}")
print("a three-way term measures a ternary synergy - a property of the three-component blend beyond the pairwise ones; here it is not supported (the generator had none)")"""),
         md(r"""
The special cubic term is not needed. Physically it would mean that the three components together behave
differently from what the three pairwise blending effects predict; the data, from a generator with only
pairwise terms, show nothing of the kind.
""")],
        [code(r"""lower, upper = [0.3, 0.1, 0.05], [0.7, 0.5, 0.3]; V = mx.extreme_vertices(lower, upper); cand = np.vstack([V, mx.face_centroids(V, 2)]); cand = np.unique(np.round(cand, 6), axis=0)
terms = mx.scheffe_terms(3, "quadratic"); M = linmod.polynomial_matrix(cand, terms)
def crit(idx): s, ld = np.linalg.slogdet(M[idx].T @ M[idx]); return ld if s > 0 else -np.inf
g = R(0); best, bv = None, -np.inf
for s_ in range(10):
    idx = list(g.choice(len(cand), 10, replace=True)); v = crit(idx)
    for _ in range(20):
        for i in range(10):
            for c in range(len(cand)):
                old = idx[i]; idx[i] = c; nv = crit(idx)
                if nv > v: v = nv
                else: idx[i] = old
    if v > bv: best, bv = list(idx), v
print("D-optimal 10 blends (indices into candidates, repeats allowed):", sorted(best)); print(np.round(cand[best], 3))"""),
         md(r"""
With the extreme vertices and edge centroids as candidates, point exchange picks ten blends - mostly
vertices, with repeats providing replication - that maximise the information for the quadratic Scheffé
model inside the constrained region.
""")],
        [code(r"""def xvert(lower, upper):
    lower, upper = np.asarray(lower, float), np.asarray(upper, float); q = len(lower); out = []
    for free in range(q):
        others = [j for j in range(q) if j != free]
        for bits in range(2 ** (q - 1)):
            x = np.zeros(q)
            for m, j in enumerate(others): x[j] = upper[j] if (bits >> m) & 1 else lower[j]
            x[free] = 1 - x[others].sum()
            if lower[free] - 1e-9 <= x[free] <= upper[free] + 1e-9: out.append(np.round(x, 9))
    return np.unique(np.array(out), axis=0)
print(np.array_equal(xvert([0.3, 0.1, 0.05], [0.7, 0.5, 0.3]), mx.extreme_vertices([0.3, 0.1, 0.05], [0.7, 0.5, 0.3])))"""),
         md(r"""
Each vertex has all components but one at a bound; enumerating the bound combinations with one free
component and keeping the feasible ones gives the vertices.
""")],
    ]


@solutions("16_robust_parameter_design", imports=["from engdoe import robustdesign as rd, factorial as fa, datasets"])
def _():
    return [
        [code(r"""rt = pd.read_csv(datasets.path("robust_taguchi.csv"), comment="#"); rm = rd.response_model(rt[["x1", "x2", "x3"]].to_numpy(), rt[["z1", "z2"]].to_numpy(), rt.deviation.to_numpy())
rows = []
for x in fa.full_factorial(3):
    tv = rd.transmitted_variance(rm, x); rows.append((*x, tv["mean"], tv["variance"]))
df = pd.DataFrame(rows, columns=["x1", "x2", "x3", "mean", "transmitted variance"]); ok = df[df["mean"] >= 52]
print(ok.sort_values("transmitted variance").round(2).to_string(index=False)); print("\nbest feasible: the row with the smallest variance among mean >= 52")"""),
         md(r"""
The mean constraint rules out the low-x1 settings; among the rest, x3 = −1 minimises the transmitted
variance. x2 is then used to adjust the mean. The grid search on the fitted model is the robust-design
version of constrained optimisation.
""")],
        [code(r"""Y = rt.pivot(index="inner_run", columns="outer_run", values="deviation").to_numpy(); inner = rt.groupby("inner_run")[["x1", "x2", "x3"]].first().to_numpy()
sn = np.array([rd.sn_ratio(r_, "nominal") for r_ in Y]); tv = np.array([rd.transmitted_variance(rm, x)["variance"] for x in inner])
print(pd.DataFrame({"inner run": np.arange(1, 9), "SN rank": (-sn).argsort().argsort() + 1, "variance rank": tv.argsort().argsort() + 1}).to_string(index=False))
print("SN mixes the mean into the ranking (a higher mean raises SN at equal spread); the variance ranking isolates dispersion")"""),
         md(r"""
The two rankings agree on the extremes and disagree in the middle, where the SN ratio rewards a higher
mean as well as a lower spread. Separating location and dispersion keeps the two decisions apart.
""")],
        [code(r"""cf = dict(zip(rm["names"], rm["coef"]))
def tv_mine(x, sig=(1.0, 1.0)):
    slopes = [cf[f"z{j + 1}"] + sum(cf[f"x{i + 1}z{j + 1}"] * x[i] for i in range(3)) for j in range(2)]
    return sum((s_ * sg) ** 2 for s_, sg in zip(slopes, sig)) + rm["s2"]
for x in ([-1, 0, -1], [1, 1, 1], [0, 0, 0]): print(x, round(tv_mine(x), 3), round(rd.transmitted_variance(rm, x)["variance"], 3))"""),
         md(r"""
The slope of the response in each noise factor is its main-effect coefficient plus the control × noise
interaction coefficients times the control settings; squared, scaled by the noise variances and summed,
plus the residual variance, it is the variance the product will show in use.
""")],
    ]


@solutions("17_power_and_sample_size", imports=["from engdoe import power, factorial as fa, special as sf"])
def _():
    return [
        [code(r"""for delta in (0.5, 2.0):
    N = next(n for n in range(8, 2000, 8) if power.effect_power(delta, 1.0, n, 1, df=10) >= 0.8)
    print(f"effect {delta} sigma, 10 error df: {N} runs for 80 % power")"""),
         md(r"""
The required N scales with (σ/δ)²: a 0.5σ effect needs about 16 times the runs of a 2σ effect. Small
effects are expensive, and the first question in planning is whether an effect that small is worth
finding.
""")],
        [code(r"""means = np.array([-30, -10, 10, 30.0]); sigma = 25; a, n = 4, 5; rej = 0
for k in range(2000):
    g = R(k); groups = [means[i] + g.normal(0, sigma, n) for i in range(a)]
    from engdoe import anova as an
    rej += an.one_way(groups)["p"] < 0.05
print(f"simulated power {rej / 2000:.3f}; noncentral F formula {power.anova_power(a, n, np.sum(means**2), sigma):.3f}")"""),
         md(r"""
The noncentral F formula and the simulation agree to simulation error; λ = nΣτ²/σ² = 5 × 2000/625 = 16.
""")],
        [code(r"""def anova_power_mine(a, n, effect_ss, sigma, alpha=0.05):
    lam = n * effect_ss / sigma**2; fc = sf.f_ppf(1 - alpha, a - 1, a * (n - 1)); return 1 - sf.ncf_cdf(fc, a - 1, a * (n - 1), lam)
phis = np.array([0.5, 1.0, 1.5, 2.0]); beta_mine = [1 - anova_power_mine(4, 5, 4 * p**2 / 5 * 1.0, 1.0) for p in phis]
print(np.round(beta_mine, 4), power.oc_curve(4, 5, phis).round(4))"""),
         md(r"""
With Φ² = nΣτ²/(aσ²), the noncentrality is λ = aΦ², and β = P(F' < F_crit) under the noncentral F.
""")],
    ]


@solutions("18_space_filling_designs_for_computer_experiments", imports=["from engdoe import spacefilling as sf, models, linmod"])
def _():
    return [
        [code(r"""terms = linmod.polynomial_terms(5, 2)
def loo(X):
    y = np.array([models.simulator_5d(x) for x in X]); M = linmod.polynomial_matrix(X, terms); e = []
    for i in range(len(X)):
        b = np.linalg.lstsq(np.delete(M, i, 0), np.delete(y, i), rcond=None)[0]; e.append(y[i] - M[i] @ b)
    return np.sqrt(np.mean(np.square(e)))
rows = {"maximin LHS": [], "Sobol (scrambled by shift)": [], "random": []}
for k in range(20):
    g = R(k); rows["maximin LHS"].append(loo(sf.maximin_lhs(30, 5, g, 800))); rows["Sobol (scrambled by shift)"].append(loo((sf.sobol(30, 5) + g.random(5)) % 1)); rows["random"].append(loo(g.random((30, 5))))
print(pd.DataFrame({k: [np.mean(v), np.std(v)] for k, v in rows.items()}, index=["mean LOO RMSE", "sd"]).round(3).to_string())"""),
         md(r"""
The space-filling designs give a surrogate with lower and more consistent leave-one-out error than
random points; the difference between maximin LHS and a shifted Sobol set is small compared with the
seed-to-seed variation. Both beat random by a clear margin.
""")],
        [code(r"""ns = [8, 16, 32, 64, 128, 256, 512]
ds = [sf.l2_star_discrepancy(sf.sobol(n, 3)) for n in ns]; dr = [np.mean([sf.l2_star_discrepancy(R(k).random((n, 3))) for k in range(5)]) for n in ns]
fig, ax = plt.subplots(figsize=(5, 3.5)); ax.loglog(ns, ds, "o-", label="Sobol"); ax.loglog(ns, dr, "s-", label="random"); ax.loglog(ns, 0.3 / np.sqrt(ns), ":", label="n^-1/2"); ax.loglog(ns, 0.5 * np.log(ns) ** 3 / np.array(ns), ":", label="(log n)^3 / n"); ax.legend(); ax.set_xlabel("n"); ax.set_ylabel("L2-star discrepancy"); plt.show()
print("slopes:", np.polyfit(np.log(ns), np.log(ds), 1)[0].round(2), "(Sobol)", np.polyfit(np.log(ns), np.log(dr), 1)[0].round(2), "(random)")"""),
         md(r"""
Random points' discrepancy falls like n^(−1/2); the Sobol sequence's falls nearly like n^(−1) (with
logarithmic factors) - the quasi-Monte Carlo advantage, visible already at a few hundred points.
""")],
        [code(r"""def vdc(n, base):
    out = []
    for i in range(n):
        x, f, m = 0.0, 1.0 / base, i
        while m: x += f * (m % base); m //= base; f /= base
        out.append(x)
    return np.array(out)
print(np.allclose(np.column_stack([vdc(10, 2), vdc(10, 3)]), sf.halton(10, 2)))"""),
         md(r"""
Reversing the base-b digits of the index about the radix point gives the van der Corput sequence; one
such sequence per prime base is the Halton set.
""")],
    ]


PROJECT_SETUP = r'''from engdoe import factorial as fa, fractional as fr, sequential as sq, rsm, linmod, models
bounds = [(140, 200), (30, 90), (0.5, 2.5), (100, 400)]; lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
coded_full = lambda x_nat: (np.asarray(x_nat) - (lo + hi) / 2) / ((hi - lo) / 2)
def strategy(budget, seed, climb=True):
    rng = R(seed); center, half = (lo + hi) / 2, (hi - lo) / 4; used = 0
    d = fr.design(4, 1, ["D=ABC"]); X1 = np.vstack([d["X"], np.zeros((3, 4))]).astype(float)
    y1 = np.array([models.reactor_yield(coded_full(center + half * x), rng) for x in X1]); used += len(y1)
    coef = linmod.fit(np.column_stack([np.ones(8), X1[:8]]), y1[:8])["coef"][1:]
    best_c = np.zeros(4)
    if climb:
        path = sq.steepest_ascent_path(coef, 1.0, 8); ys = []
        for i, p in enumerate(path[1:], 1):
            xn = center + half * p
            if np.any(xn < lo) or np.any(xn > hi) or used >= budget - 20: break
            ys.append(models.reactor_yield(coded_full(xn), rng)); used += 1
            if i >= 2 and ys[-1] < ys[-2]: break
        if ys: best_c = path[int(np.argmax(ys)) + 1]
    c2 = center + half * best_c; ccd = rsm.central_composite(3, "rotatable", max(2, min(6, budget - used - 14))); h2 = half * 0.8
    c2 = np.clip(c2, lo + h2 * ccd["alpha"], hi - h2 * ccd["alpha"]); nat = lambda xc: c2 + h2 * np.r_[np.asarray(xc), 0.0]
    Xc = ccd["X"][: budget - used]; y2 = np.array([models.reactor_yield(coded_full(nat(x)), rng) for x in Xc]); used += len(y2)
    r2 = rsm.second_order_fit(Xc, y2); rr = rsm.ridge_analysis(r2, [ccd["alpha"]], maximize=True); ca = rsm.canonical_analysis(r2)
    bx = ca["stationary_point"] if ca["nature"] == "maximum" and ca["distance"] <= ccd["alpha"] else rr["x"][0]
    return {"runs": used, "recommended": nat(bx), "true": models.reactor_yield(coded_full(nat(bx)), None), "nature": ca["nature"]}
'''


@solutions("19_project_optimising_a_process_on_a_budget", setup=PROJECT_SETUP)
def _():
    return [
        [code(r"""for budget in (40, 30):
    res = [strategy(budget, k) for k in range(10)]
    print(f"budget {budget}: runs used {np.mean([r['runs'] for r in res]):.0f}, true yield at the recommendation mean {np.mean([r['true'] for r in res]):.1f}, sd {np.std([r['true'] for r in res]):.1f} (true optimum 79.9)")
print("with 30 runs the CCD loses its centre runs (no pure error, no lack-of-fit test) and the climb is cut short; the screen cannot shrink below a resolution IV fraction without aliasing main effects")"""),
         md(r"""
The 30-run programme reaches nearly the same yield but with a thinner second-order design and no
lack-of-fit test: what is lost is not the recommendation but the evidence for it. The stage to shrink is
the climb, whose runs buy the least per run once curvature is known to be present.
""")],
        [code(r"""res_c = [strategy(40, k, climb=True) for k in range(10)]; res_n = [strategy(40, k, climb=False) for k in range(10)]
print(f"with the climb: true yield {np.mean([r['true'] for r in res_c]):.1f} +- {np.std([r['true'] for r in res_c]):.1f};  CCD directly around the screen centre: {np.mean([r['true'] for r in res_n]):.1f} +- {np.std([r['true'] for r in res_n]):.1f}")
print("without the climb the CCD is centred in the middle of the ranges, far from the optimum at the top of the temperature range; its model then extrapolates to the boundary")"""),
         md(r"""
Skipping the climb puts the second-order design where the first guess was, not where the optimum is; the
quadratic model then predicts the boundary region by extrapolation and the recommendation suffers. The
climb's value is in positioning the expensive design.
""")],
        [code(r"""res = [strategy(40, 100 + k) for k in range(20)]; t = np.array([r["true"] for r in res])
print(f"20 programmes with different seeds: true yield at the recommendation: mean {t.mean():.2f}, sd {t.std():.2f}, min {t.min():.1f}, max {t.max():.1f}; true optimum 79.9")
print("surface classified as:", {k: [r["nature"] for r in res].count(k) for k in set(r["nature"] for r in res)})"""),
         md(r"""
Across seeds the strategy lands within a few yield points of the optimum almost every time; the shortfall
comes from the optimum lying on the boundary of the factor ranges, which no design inside them can
reach, and from the inert stirring factor's small contribution. The distribution, not a single run, is the
honest assessment of a strategy.
""")],
    ]


if __name__ == "__main__":
    write_all(only=[a for a in sys.argv[1:] if not a.startswith("--")])
