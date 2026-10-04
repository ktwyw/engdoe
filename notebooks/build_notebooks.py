"""Generate the course notebooks (single source of truth) and execute them.

python notebooks/build_notebooks.py            # write and execute all notebooks
python notebooks/build_notebooks.py 03 15      # only notebooks whose names start with 03 or 15
python notebooks/build_notebooks.py --no-run   # write without executing
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
NOTEBOOKS: dict[str, list] = {}
EXTRAS: dict[str, dict] = {}

COLAB = """try:                      # on Google Colab (or anywhere engdoe is missing): install it from GitHub
    import engdoe
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engdoe"], check=True)"""

STYLE = '''plt.rcParams.update({"figure.figsize": (7, 4), "figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

import inspect
from IPython.display import Code

def show_source(obj):
    """Display the source code of a library function or class."""
    return Code(inspect.getsource(obj), language="python")

R = np.random.default_rng      # R(seed): a fresh, reproducible generator

def table(rows, columns, fmt="%.4g"):
    """Print a list of rows as a compact table."""
    print(pd.DataFrame(rows, columns=columns).to_string(index=False, float_format=lambda v: fmt % v))'''


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


def setup_cell(extra_imports=()):
    lines = ["import math", "import matplotlib.pyplot as plt", "import numpy as np", "import pandas as pd"]
    for imp in extra_imports:
        if imp not in lines:
            lines.append(imp)
    return code(COLAB + "\n" + "\n".join(lines) + "\n" + STYLE)


# =====================================================================================================

NOTEBOOKS["00_why_design_randomisation_and_replication"] = [
    md(r"""
# 00 · Why design? Randomisation, replication and the one-factor-at-a-time trap

An experiment is a question put to a process, and the design is the form of the question. This notebook
makes three points by simulation before any formula: that randomisation protects against trends you cannot
see, that replication is the only source of an honest error estimate, and that changing one factor at a
time cannot find an interaction - the reason factorial designs exist.
"""),
    setup_cell(["from engdoe import factorial as fa, models, linmod"]),
    md("## A drifting process and an unrandomised comparison"),
    code(r"""g = R(0); n = 8
drift = np.linspace(0, 4, 2 * n)                       # the process warms up during the day
rows = []
for trial in range(2000):
    gk = R(trial)
    noise = gk.normal(0, 1, 2 * n)
    y_seq = drift + noise                               # A first, then B: all of A in the morning
    diff_seq = y_seq[n:].mean() - y_seq[:n].mean()
    order = gk.permutation(2 * n); y_rand = drift[order] + noise      # treatment i runs in time slot order[i]
    diff_rand = y_rand[n:].mean() - y_rand[:n].mean()
    rows.append((diff_seq, diff_rand))
rows = np.array(rows)
print(f"true difference between A and B: 0. Sequential order: mean apparent difference {rows[:, 0].mean():.2f} (sd {rows[:, 0].std():.2f}); randomised: {rows[:, 1].mean():.2f} (sd {rows[:, 1].std():.2f})")
print(f"fraction of sequential experiments that would 'detect' an effect at |t| > 2: {np.mean(np.abs(rows[:, 0]) / (1 / np.sqrt(4)) > 2):.0%}")"""),
    md(r"""
With A run in the morning and B in the afternoon, the warm-up drift becomes the treatment effect: every
sequential experiment finds a difference of about 2 units that does not exist. Randomising the order
turns the drift into noise - it inflates the scatter but removes the bias. Randomisation is cheap and is
the only protection against influences nobody thought to measure.

## Replication and the error estimate
"""),
    code(r"""bhh = models.bhh_pilot_plant()
e = fa.effects(bhh["X"], bhh["y"])
print("2^3 pilot plant, one run per cell: effects", dict(zip(e["names"][1:], e["effects"][1:].round(2))))
print("no degrees of freedom are left for error: every contrast is an effect, and no effect has a standard error")
Y = np.column_stack([bhh["y"] + R(k).normal(0, 3, 8) for k in range(2)])
re = fa.replicated_effects(bhh["X"], Y)
print(f"\nwith a second replicate: pooled error variance {re['s2']:.2f} on {re['df']} df, se of an effect {re['se_effect']:.2f}")
print(fa.effects_table(re, sort=True))"""),
    md(r"""
A single unreplicated 2³ gives eight numbers from which eight quantities (the mean and seven effects) are
computed; nothing is left to measure noise. Replication provides pure error - the variation between runs at
identical settings - and with it standard errors and t tests. Notebook 02 shows the alternative for
unreplicated designs: assume the high-order interactions are noise (Lenth's method).

## One factor at a time cannot see an interaction
"""),
    code(r"""def process(x, rng): return models.reactor_yield(x, rng, noise=0.0)
x0 = np.zeros(4)
ofat = []
for j in range(4):
    lo, hi = x0.copy(), x0.copy(); lo[j], hi[j] = -1, 1
    ofat.append((process(hi, None) - process(lo, None)) / 2)
X = fa.full_factorial(4); y = np.array([process(x, None) for x in X])
e = fa.effects(X, y)
table([(nm, o, f) for nm, o, f in zip("ABCD", ofat, e["effects"][1:5])] + [("AC", np.nan, e["effects"][e["names"].index("AC")])], ["factor", "OFAT slope", "factorial effect / 2"], "%.2f")
print("OFAT at the centre: 4 x 2 = 8 runs; the 2^4: 16 runs that estimate all 4 main effects, 6 two-factor interactions and more, each from all 16 runs")"""),
    md(r"""
Varying one factor at a time from a base point measures each slope *at that base point*. When temperature
and catalyst interact (the AC effect), the OFAT slope for A at catalyst = 0 is the average of two very
different slopes, and the recommendation "raise A" is wrong at one catalyst level. The factorial sees the
interaction because every run informs every effect - and each main effect is estimated from all 16 runs,
with the precision of an 8-vs-8 comparison, instead of from 2.

## What a design is
"""),
    code(r"""M, names = fa.model_matrix(fa.full_factorial(3))
print("model matrix of a 2^3 (columns I, A, B, C, AB, AC, BC, ABC):"); print(M.astype(int))
print("\nX'X = 8 I:", np.allclose(M.T @ M, 8 * np.eye(8)), " -> every effect is estimated independently of every other, with the same precision")"""),
    md(r"""
A design is a matrix chosen before any data exist, and its quality - which effects it can estimate, how
precisely, and how they entangle - is a property of that matrix alone. The orthogonality of the 2ᵏ (X′X
diagonal) is why its effects are clean; the rest of the course is about what happens when a design cannot
afford to be a full factorial, and how to keep as much of this property as possible.
"""),
]

NOTEBOOKS["01_two_level_factorials"] = [
    md(r"""
# 01 · Two-level factorial designs

The 2ᵏ factorial is the workhorse of experimentation: k factors at two levels each, every combination run,
all main effects and interactions estimated from the same runs. This notebook builds the design in standard
order, estimates effects three ways (contrasts, Yates' algorithm, regression), reads interaction plots,
tests effects with replication, and analyses the reactor data - whose one miscoded run is found by the
residuals.
"""),
    setup_cell(["from engdoe import factorial as fa, models, linmod, datasets, analysis"]),
    md("## Standard order, contrasts, and three equivalent estimates"),
    code(r"""bhh = models.bhh_pilot_plant()
print("design (standard order; T, C, K):"); print(np.column_stack([bhh["X"], bhh["y"]]).astype(int))
e = fa.effects(bhh["X"], bhh["y"])
yt = fa.yates(bhh["y"])
M, names = fa.model_matrix(bhh["X"]); r = linmod.fit(M, bhh["y"])
table([(nm, c, y_ / 4, 2 * b) for nm, c, y_, b in zip(names[1:], e["effects"][1:], yt[[1, 2, 4, 3, 5, 6, 7]], r["coef"][1:])], ["effect", "contrast / 4", "Yates / 4", "2 x regression coef"], "%.2f")
print("\nBHH's published effects: T 23, C -5, K 1.5, TC 1.5, TK 10, CK 0, TCK 0.5")"""),
    md(r"""
An effect is the average response at the high level minus the average at the low level, which is the
contrast (±1 column times y) divided by half the number of runs. Yates' algorithm computes all contrasts
with k passes of adding and subtracting adjacent pairs; a regression on the ±1 columns gives half the
effects as coefficients. The three are the same arithmetic, and the Box, Hunter & Hunter numbers come out
exactly.

## Reading an interaction
"""),
    code(r"""X, y = bhh["X"], bhh["y"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for j, (nm, pair) in enumerate((("T x K (effect 10)", (0, 2)), ("T x C (effect 1.5)", (0, 1)))):
    a, b = pair
    for lv, c_ in ((-1, "C0"), (1, "C3")):
        m = [y[(X[:, a] == s) & (X[:, b] == lv)].mean() for s in (-1, 1)]
        ax[j].plot([-1, 1], m, "o-", color=c_, label=f"{'TCK'[b]} = {lv}")
    ax[j].set_xlabel("TCK"[a]); ax[j].set_title(nm); ax[j].legend()
plt.show()
print("the effect of temperature is", y[(X[:, 0] == 1) & (X[:, 2] == 1)].mean() - y[(X[:, 0] == -1) & (X[:, 2] == 1)].mean(), "with catalyst B and", y[(X[:, 0] == 1) & (X[:, 2] == -1)].mean() - y[(X[:, 0] == -1) & (X[:, 2] == -1)].mean(), "with catalyst A")"""),
    md(r"""
An interaction plot shows the effect of one factor at each level of another; non-parallel lines are the
interaction. Temperature raises yield by 33 with catalyst B but only 13 with catalyst A: the TK interaction
of 10 is half the difference of those slopes. When an interaction is large, the main effects alone
misdescribe the process - "temperature adds 23" is true on average and wrong for both catalysts.

## The reactor data: effects, replication of the centre, and a suspicious run
"""),
    code(r"""rc = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#")
fac = rc[rc.std_order <= 16].sort_values("std_order"); ctr = rc[rc.std_order > 16]
Xr = fac[["temperature", "time", "catalyst", "stirring"]].to_numpy(); yr = fac["yield"].to_numpy()
er = fa.effects(Xr, yr)
print(fa.effects_table(er, sort=True))
cv = fa.curvature_test(Xr, yr, ctr["yield"].to_numpy())
print(f"\ncentre runs: mean {ctr['yield'].mean():.2f} vs factorial mean {yr.mean():.2f}; factorial - centre = {cv['difference']:.2f} - curvature (the generator has -2.5 time^2, which lowers every corner)")"""),
    md(r"""
Four large effects (temperature, time, catalyst, and the temperature × catalyst interaction) and a sea of
small ones: effect sparsity. The two centre runs sit *above* the factorial average, which a first-order model
cannot explain - the signature of curvature (here a negative quadratic in time that lowers every corner),
and the reason centre points are added to two-level designs.
With only two centre runs the curvature test has one degree of freedom for pure error; notebook 07 does it
properly.

## Finding the miscoded run
"""),
    code(r"""sel = analysis.select_heredity(Xr, yr, er["names"][1:])
r = sel["fit"]; d = analysis.residual_diagnostics(r, fac.run_order.to_numpy())
print("selected terms:", sel["terms"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].scatter(d["qq_theoretical"], d["qq_sample"]); ax[0].set_title("normal plot of standardised residuals")
ax[1].stem(fac.std_order, d["standardized"], markerfmt=" ", basefmt=" "); ax[1].set_xlabel("standard order"); ax[1].set_title("residual by run"); plt.show()
worst = int(np.argmax(np.abs(d["standardized"])))
print(f"run with the largest residual: standard order {fac.std_order.iloc[worst]}, standardised residual {d['standardized'][worst]:.2f}")
Xfix = Xr.copy(); Xfix[worst, 0] *= -1
M2, n2 = fa.model_matrix(Xfix, 2); M0, _ = fa.model_matrix(Xr, 2)
print("if that run had temperature at the opposite level, the residual SD of the two-factor-interaction model would be",
      round(float(np.sqrt(linmod.fit(M2, yr)["s2"])), 2), "instead of", round(float(np.sqrt(linmod.fit(M0, yr)["s2"])), 2))
print("effects after the correction:", {n: round(float(v), 2) for n, v in zip(sel["terms"], 2 * linmod.fit(M2[:, [n2.index(t) for t in ["I"] + sel["terms"]]], yr)["coef"][1:])}, " before:", {n: round(float(v), 2) for n, v in zip(sel["terms"], 2 * r["coef"][1:])})"""),
    md(r"""
One run stands out in both plots. The data file documents that a run was executed with temperature at the
wrong level and recorded as planned; refitting with the corrected level removes the outlier and shrinks
the residual SD.
A miscoded run is not an outlier to delete but a design error to correct - and correcting it costs the
orthogonality that made the analysis simple, which is why the corrected fit is a regression rather than a
contrast calculation (notebook 04 returns to this).
"""),
]

NOTEBOOKS["02_unreplicated_designs_and_lenth"] = [
    md(r"""
# 02 · Unreplicated designs: half-normal plots and Lenth's method

Replicating a 2⁴ doubles the cost; running it once leaves no error estimate. The way out is *effect
sparsity*: in most systems only a few effects are large, so the small ones are noise and can estimate it.
This notebook applies normal and half-normal plots and Lenth's pseudo standard error to Montgomery's
filtration experiment, shows by simulation how well the method controls false positives, and compares it
with pooling high-order interactions into error.
"""),
    setup_cell(["from engdoe import factorial as fa, models, linmod, analysis"]),
    md("## The filtration experiment"),
    code(r"""mf = models.montgomery_filtration()
e = fa.effects(mf["X"], mf["y"])
print(fa.effects_table(e, sort=True))
hn = fa.half_normal(e["effects"][1:], e["names"][1:]); nm = fa.normal_plot(e["effects"][1:], e["names"][1:])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].scatter(hn["quantiles"], hn["abs_effects"]); [ax[0].annotate(n, (q, v), fontsize=8) for q, v, n in zip(hn["quantiles"], hn["abs_effects"], hn["names"]) if v > 5]; ax[0].set_title("half-normal plot")
ax[1].scatter(nm["quantiles"], nm["effects"]); [ax[1].annotate(n, (q, v), fontsize=8) for q, v, n in zip(nm["quantiles"], nm["effects"], nm["names"]) if abs(v) > 5]; ax[1].set_title("normal plot"); plt.show()"""),
    md(r"""
On a half-normal plot the inert effects fall on a line through the origin and the active ones stand off it:
A, C, D, AC and AD. The normal plot shows the same with signs. The judgement is visual; Lenth's method makes
it numerical.

## Lenth's pseudo standard error
"""),
    code(r"""L = fa.lenth(e["effects"][1:], e["names"][1:])
print(f"s0 = 1.5 median|effect| = {L['s0']:.3f}; PSE = 1.5 median of |effects| below 2.5 s0 = {L['pse']:.3f}")
print(f"margin of error ME = t(0.975, m/3) PSE = {L['me']:.2f}; simultaneous margin SME = {L['sme']:.2f}")
table([(n, v, t, a) for n, v, t, a in zip(L["names"], e["effects"][1:], L["t"], L["active"]) if abs(v) > 2], ["effect", "estimate", "t = effect/PSE", "beyond ME"], "%.3f")
print("\nMontgomery reports PSE = 2.625 and ME = 6.74")"""),
    md(r"""
Lenth's PSE estimates the standard error of an effect from the small effects: the median of their absolute
values, with the large ones trimmed out, scaled so that it is unbiased when all effects are noise. Effects
beyond the margin of error are declared active; the simultaneous margin guards all 15 tests at once. Five
effects exceed ME, agreeing with the plot - and only AC and AD among the interactions, both involving A, the
largest main effect (heredity).

## How well does it work? Null and alternative simulations
"""),
    code(r"""rows = []; rows_sme = []; rows_sme_tag = [-1]
for n_active in (0, 2, 5):
    fp, tp = [], []
    for k in range(1000):
        gk = R(k); X = fa.full_factorial(4); M, names = fa.model_matrix(X)
        beta = np.zeros(16); beta[1:1 + n_active] = gk.choice([-1, 1], n_active) * gk.uniform(3, 6, n_active)
        y = M @ beta + gk.normal(0, 1, 16)                      # effects = 2 beta, sigma = 1 -> se(effect) = 0.5
        L_ = fa.lenth(fa.effects(X, y)["effects"][1:]); eff_ = fa.effects(X, y)["effects"][1:]
        fp.append(np.sum(L_["active"][n_active:])); tp.append(np.mean(L_["active"][:n_active]) if n_active else 1.0)
        fps = np.abs(eff_[n_active:]) > L_["sme"]; fp_sme = np.sum(fps)
        rows_sme = rows_sme + [fp_sme] if n_active == rows_sme_tag[0] else [fp_sme]; rows_sme_tag[0] = n_active
    rows.append((n_active, np.mean(np.array(fp) > 0), np.mean(fp), np.mean(np.array(rows_sme) > 0), np.mean(tp)))
table(rows, ["active effects", "ME: P(any false positive)", "ME: mean false positives", "SME: P(any false positive)", "ME power (true effects found)"], "%.3f")"""),
    md(r"""
Lenth's margin of error is an *individual* 5 % test: with 15 inert effects, at least one is flagged in
about a quarter of experiments. The simultaneous margin (SME) holds the family-wise rate near 5 % at the
cost of power. With five active effects of 12-24 standard errors the method finds all of them while the
false-positive rate falls slightly, because the PSE is computed from the remaining ten. The method weakens
when more than about a third of the effects are active - the sparsity assumption fails and the PSE inflates.

## Pooling high-order interactions as the alternative
"""),
    code(r"""M, names = fa.model_matrix(mf["X"])
keep = [j for j, n in enumerate(names) if len(n) <= 2 or n == "I"]           # main effects and 2fi; pool 3fi and 4fi into error
r = linmod.fit(M[:, keep], mf["y"], [names[j] for j in keep])
print(f"pooled error from the 5 three- and four-factor interactions: s = {r['sigma']:.3f} on {r['df_resid']} df -> se(effect) = {2 * r['se'][1]:.3f} (Lenth's PSE {L['pse']:.3f})")
table([(n, 2 * b, t, p) for n, b, t, p in zip(r["names"][1:], r["coef"][1:], r["t"][1:], r["p"][1:]) if abs(2 * b) > 2], ["effect", "estimate", "t", "p"], "%.3f")
sel = analysis.select_heredity(mf["X"], mf["y"], names[1:])
print("\nheredity-respecting Cp selection (sigma from Lenth):", sel["terms"], " R2 of that model:", round(sel["fit"]["r2"], 3))"""),
    md(r"""
Declaring the three- and four-factor interactions negligible and pooling them gives five degrees of freedom
for error and t tests on everything else; here it agrees with Lenth. The two approaches make the same
assumption in different clothes - sparsity for Lenth, hierarchy for pooling - and disagree when a high-order
interaction is real. The reduced model with A, C, D, AC and AD explains 97 % of the variation, and its
residuals (notebook 04) are what justify it.
"""),
]

NOTEBOOKS["03_blocking_and_confounding"] = [
    md(r"""
# 03 · Blocking and confounding

Sixteen runs rarely fit in one batch of raw material or one shift. Blocking assigns runs to blocks so that
block differences cancel out of the effects we care about - at the price of confounding the block effect
with an interaction we are prepared to sacrifice. This notebook builds blocks by confounding, shows what
is lost and what is protected, extends to four blocks, and introduces the randomised complete block and
Latin square designs for comparing treatments.
"""),
    setup_cell(["from engdoe import factorial as fa, blocking as bl, anova as an, models, linmod"]),
    md("## Two blocks of a 2^3: confound ABC"),
    code(r"""X = fa.full_factorial(3); M, names = fa.model_matrix(X)
blk = fa.block_by_confounding(3, ["ABC"])
print("runs in block 1:", np.flatnonzero(blk == 0).tolist(), " block 2:", np.flatnonzero(blk == 1).tolist(), " (the ABC column:", M[:, 7].astype(int).tolist(), ")")
bhh = models.bhh_pilot_plant(); y = bhh["y"] + 8.0 * (blk == 1)          # block 2 runs 8 units higher
e_block = fa.effects(X, y); e_true = fa.effects(X, bhh["y"])
table([(n, t, b) for n, t, b in zip(names[1:], e_true["effects"][1:], e_block["effects"][1:])], ["effect", "without block effect", "with an 8-unit block shift"], "%.2f")"""),
    md(r"""
Putting the four runs with ABC = +1 in one block and the others in the second makes the block difference
indistinguishable from ABC: an 8-unit shift between blocks changes the ABC estimate by exactly 8 and no
other effect at all, because every other contrast has two +1 and two −1 runs in each block. We give up
ABC - the effect least likely to matter - to protect the rest from the batch difference.

## Four blocks: two generators and their product
"""),
    code(r"""blk4 = fa.block_by_confounding(4, ["AB", "CD"])
X4 = fa.full_factorial(4); M4, names4 = fa.model_matrix(X4)
print("block sizes:", np.bincount(blk4).tolist())
shift = np.array([0, 5, 9, 16.0])[blk4]
y4 = models.montgomery_filtration()["y"] + shift
e4 = fa.effects(X4, y4); e0 = fa.effects(X4, models.montgomery_filtration()["y"])
changed = [(n, a, b) for n, a, b in zip(names4[1:], e0["effects"][1:], e4["effects"][1:]) if abs(a - b) > 1e-9]
table(changed, ["effect confounded with blocks", "true", "with block shifts"], "%.3f")"""),
    md(r"""
Four blocks need two generators, and their *product* is confounded too: choosing AB and CD sacrifices
ABCD as well (AB × CD = ABCD). A better choice for a 2⁴ in four blocks is ABC and BCD, whose product is AD -
still a two-factor interaction lost, which is the price in 16 runs. Always compute the generalised
interaction before accepting a blocking scheme.

## Randomised complete block design for treatments
"""),
    code(r"""g = R(1); t, b = 4, 5
block_eff = g.normal(0, 4, b); treat_eff = np.array([0, 1.5, 3.0, 1.0])
y = np.array([[10 + block_eff[j] + treat_eff[i] + g.normal(0, 1) for j in range(b)] for i in range(t)])
# analysis as a two-way layout without interaction: treatment and block
Y = y.ravel(); T = np.repeat(np.arange(t), b); B = np.tile(np.arange(b), t)
gm = Y.mean(); ss_t = b * np.sum((y.mean(1) - gm) ** 2); ss_b = t * np.sum((y.mean(0) - gm) ** 2); ss_tot = np.sum((Y - gm) ** 2); ss_e = ss_tot - ss_t - ss_b
f_rcbd = (ss_t / (t - 1)) / (ss_e / ((t - 1) * (b - 1)))
ow = an.one_way([y[i] for i in range(t)])              # ignoring blocks: completely randomised analysis
print(f"RCBD: F = {f_rcbd:.2f} on ({t - 1}, {(t - 1) * (b - 1)}) df; ignoring blocks: F = {ow['F']:.2f} on ({ow['df_treatment']}, {ow['df_error']}) df")
print(f"block SS {ss_b:.1f} would otherwise sit in the error SS ({ss_e:.1f} + {ss_b:.1f} = {ow['ss_error']:.1f})")"""),
    md(r"""
When blocks differ a lot (here SD 4 against a within-block SD of 1), the RCBD removes the block sum of
squares from error and the treatment F rises sharply. The cost is a few degrees of freedom. The design
also forces the comparison to be fair: every treatment appears once in every block, so no treatment can be
favoured by a good batch.

## Latin squares: two blocking factors
"""),
    code(r"""L = bl.latin_square(4, R(2)); print("Latin square (rows: operators, columns: days, symbols: treatments):"); print(L)
A, B = bl.graeco_latin_square(5); print(f"\nGraeco-Latin square of order 5: orthogonal pair = {bl.is_orthogonal_pair(A, B)} (three blocking factors in 25 runs)")
bib = bl.balanced_incomplete_block(4, 3)
print(f"\nBIBD for 4 treatments in blocks of 3: b = {bib['b']}, r = {bib['r']}, lambda = {bib['lambda']}, efficiency {bib['efficiency']:.3f}")"""),
    md(r"""
A Latin square blocks on two nuisance factors at once - operator and day - in n² runs for n treatments,
with each treatment once in every row and column; a Graeco-Latin square adds a third. When the block size
is smaller than the number of treatments, a balanced incomplete block design keeps every pair of treatments
together equally often (λ times), so all comparisons have the same precision.
"""),
]

NOTEBOOKS["04_regular_fractions_and_aliasing"] = [
    md(r"""
# 04 · Fractional factorials: generators, aliases and resolution

Seven factors at two levels need 128 runs for the full factorial; a 2⁷⁻⁴ gives their main effects in 8.
The price is aliasing: each contrast estimates a sum of effects, and the design's *defining relation* says
which. This notebook constructs fractions from generators, derives the alias structure, explains
resolution and minimum aberration, and shows how a fold-over breaks the aliases that matter.
"""),
    setup_cell(["from engdoe import fractional as fr, factorial as fa, models"]),
    md("## A half fraction of the 2^4"),
    code(r"""d = fr.design(4, 1, ["D=ABC"])
print("design (D = ABC):"); print(d["X"])
print("defining relation: I =", list(d["relation"]), " resolution", d["resolution"])
print(fr.alias_table(d))"""),
    md(r"""
Setting D equal to the ABC column means the ABC contrast *is* the D contrast: I = ABCD is the defining
relation, and multiplying any effect by it gives its alias (A × ABCD = BCD, AB × ABCD = CD). Every main
effect is aliased with a three-factor interaction and every two-factor interaction with another
two-factor interaction - a resolution IV design, named by the shortest word in the defining relation.

## What the half fraction estimates
"""),
    code(r"""mf = models.montgomery_filtration(); X4, y4 = mf["X"], mf["y"]
mask = np.prod(X4, axis=1) == 1                     # the runs with ABCD = +1: the half fraction
e_half = fa.effects(X4[mask][:, :3], y4[mask]); e_full = fa.effects(X4, y4)
full = dict(zip(e_full["names"], e_full["effects"]))
rows = []
for nm, est in zip(e_half["names"][1:], e_half["effects"][1:]):
    alias = "".join(sorted(set(nm) ^ set("ABCD")))                  # multiply by the defining word I = ABCD
    rows.append((f"{nm} + {alias}", est, full[nm] + full[alias]))
table(rows, ["alias pair", "half-fraction estimate", "sum of the two full-factorial effects"], "%.3f")"""),
    md(r"""
Each half-fraction contrast equals the *sum* of the two aliased effects from the full factorial, exactly.
The large AC + BD and AD + BC estimates cannot be resolved from these eight runs alone: AC = −18 and BD ≈ 0
is one explanation, BD = −18 the other. Heredity (A and C are large, B is not) argues for the first,
but it is an argument, not an estimate.

## Resolution, word-length pattern and minimum aberration
"""),
    code(r"""for gens in (["E=ABCD"], ["E=ABC"], ["E=AB"]):
    d = fr.design(5, 1, gens); print(f"2^(5-1) with {gens[0]}: resolution {d['resolution']}, words {list(d['relation'])}")
print()
cands = fr.search_generators(6, 2)
table([(", ".join(c["generators"]), c["resolution"], c["wlp"]) for c in cands[:4]], ["generators", "resolution", "word-length pattern (3, 4, 5, 6)"])
print("\nthe minimum-aberration 2^(6-2) (E = ABC, F = BCD) has no 3-letter words and only three 4-letter words")"""),
    md(r"""
The highest-order generator gives the highest resolution; among designs of the same resolution, the one
with the fewest shortest words (minimum aberration) aliases the fewest low-order effects with each other.
The search enumerates generator sets and ranks them; the published tables of "best" fractions are exactly
this ranking.

## The 2^(7-4): seven factors in eight runs
"""),
    code(r"""d7 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
print(f"resolution {d7['resolution']}; the defining relation has {len(d7['relation'])} words: lengths {d7['word_length_pattern']}")
print(fr.alias_table(d7, max_len=2))"""),
    md(r"""
A saturated resolution III design: every main effect is aliased with three two-factor interactions, and
nothing is left for error. It can screen seven factors in eight runs *if* interactions are small, and tells
you nothing about them if they are not - which is where the fold-over comes in.

## Fold-over
"""),
    code(r"""X16 = fr.fold_over(d7)
M16, n16 = fa.model_matrix(X16, 2)
C = np.corrcoef(M16[:, 1:].T); off = np.abs(C[:7, 7:]).max()
print(f"original + full fold-over = {len(X16)} runs; max |correlation| between a main effect and any two-factor interaction: {off:.2f}")
print("main effects are now clear of all two-factor interactions (resolution IV); the 2fi remain aliased among themselves")
Xa = fr.fold_over(d7, "A")
Ma, _ = fa.model_matrix(Xa, 2); Ca = np.corrcoef(Ma[:, 1:].T)
print(f"\nfold-over on A alone: A and all interactions with A are de-aliased (max |corr| of A with 2fi: {np.abs(Ca[0, 7:]).max():.2f}), the other main effects are not")"""),
    md(r"""
Reversing all signs and running the eight new runs produces a 16-run resolution IV design: the sum of the
two fractions estimates main effects free of two-factor interactions, and the difference estimates the
interaction aliases. Folding over a single factor clears that factor and its interactions only - the
cheapest follow-up when one factor turned out to matter. Sequential assembly of fractions is the
practical way to run a screening programme.
"""),
]

NOTEBOOKS["05_screening_designs"] = [
    md(r"""
# 05 · Screening: Plackett-Burman, definitive screening designs, and the coating line

Before optimising a process one must know which of its many factors matter. Screening designs estimate
main effects for k factors in about k + 1 runs by accepting that interactions are aliased - either
cleanly (regular fractions) or partially (Plackett-Burman), or, with definitive screening designs, hardly
at all for main effects. This notebook builds the three kinds, compares their alias structures, and
screens the seven-factor coating experiment.
"""),
    setup_cell(["from engdoe import screening as sc, fractional as fr, factorial as fa, datasets, linmod"]),
    md("## Three 12-ish run screens for 11, 7 and 6 factors"),
    code(r"""P = sc.plackett_burman(11); print("Plackett-Burman, 11 factors in 12 runs; X'X = 12 I:", np.allclose(P.T @ P, 12 * np.eye(11)))
I2, n2 = sc.two_factor_interaction_columns(P)
A = sc.alias_matrix(P, np.column_stack([np.ones(12), P]), I2)
print("alias matrix entries (main effects vs 2fi): values", np.unique(np.round(np.abs(A[1:]), 3)).tolist())
d7 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"]); M7, n7 = fa.model_matrix(d7["X"], 2)
A7 = sc.alias_matrix(d7["X"], M7[:, :8], M7[:, 8:])
print("regular 2^(7-4): alias matrix entries", np.unique(np.round(np.abs(A7[1:]), 3)).tolist(), "- each main effect fully aliased with 3 interactions, clear of the rest")"""),
    md(r"""
In a regular fraction an interaction is either fully aliased with a main effect (coefficient 1) or not at
all. In a Plackett-Burman design the bias is spread: every two-factor interaction biases every main effect
by a third of its size. Neither is better in general: the PB design's partial aliasing makes a single large
interaction less damaging to any one main effect and leaves a trace in the data that can sometimes be
untangled; the regular fraction's clean structure makes fold-overs straightforward.

## Definitive screening designs
"""),
    code(r"""D = sc.definitive_screening(6)
print("DSD for 6 factors:", D.shape, "runs x factors, three levels each; centre run last")
I2d, _ = sc.two_factor_interaction_columns(D)
print("main effects vs each other: X'X =", np.unique(np.round(D.T @ D, 6)).tolist(), " main effects vs 2fi: max |X'Z| =", np.abs(D.T @ I2d).max())
Q = D**2
print("quadratic columns vs main effects: max |correlation| =", round(float(np.abs(np.corrcoef(np.column_stack([D, Q]).T)[:6, 6:]).max()), 3), "; quadratic vs quadratic:", round(float(np.abs(np.corrcoef(Q.T) - np.eye(6)).max()), 3))"""),
    md(r"""
A definitive screening design (Jones and Nachtsheim 2011) folds a conference matrix and adds a centre run:
2k + 1 runs in which main effects are orthogonal to each other, to every two-factor interaction *and* to
every quadratic effect. Interactions and quadratics are only partially aliased with one another. For six
factors it costs 13 runs - one more than the PB design - and can detect curvature, which no two-level
design can.

## Screening the coating line
"""),
    code(r"""scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
fr16 = scr[scr.run <= 16]; ctr = scr[scr.run > 16]
d = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"]); print(f"design: resolution {d['resolution']}, {len(d['relation'])} words")
Xs = fr16[list("ABCDEFG")].to_numpy(); ys = fr16.adhesion.to_numpy()
eb = fa.effects(Xs[:, :4], ys)                                    # the 15 estimable contrasts, named by the base factors A-D
def alias_string(word):                                           # every effect the contrast estimates, shortest first
    names_ = {word} | {"".join(sorted(set(word) ^ set(w))) for w in d["relation"]}
    return " = ".join(sorted(names_, key=lambda t: (len(t), t))[:3])
L = fa.lenth(eb["effects"][1:], eb["names"][1:])
rows = sorted(zip(eb["names"][1:], eb["effects"][1:], L["t"]), key=lambda t: -abs(t[1]))
table([(alias_string(n), v, t, abs(v) > L["me"]) for n, v, t in rows[:8]], ["contrast (aliases)", "estimate", "Lenth t", "beyond ME"], "%.2f")
print(f"\nLenth PSE {L['pse']:.2f}, ME {L['me']:.2f}: active contrasts {[alias_string(n) for n, a in zip(L['names'], L['active']) if a]}")
print("the AD contrast is aliased with:", d["aliases"]["AD"][:2])"""),
    md(r"""
Four contrasts stand far apart: three main effects (A, D, F) and one two-factor-interaction contrast as
large as a main effect. Two more just cross Lenth's margin, because the PSE - computed from eleven
contrasts that are almost pure noise - comes out very small; a half-normal plot would show the gap between
the four and the rest, and B is at most a candidate for the follow-up. The large interaction contrast
estimates AD + CG + EF; heredity points to AD, since A and D are the two largest main effects, but the
design cannot confirm it - a fold-over on A (notebook 04) or a few extra runs chosen for the purpose
(notebook 11) would. The centre runs sit near the factorial mean: no curvature, so the next stage can be
a first-order climb.

## How much screening can go wrong
"""),
    code(r"""rows = []
for n_int in (0, 1, 2):
    miss, false = [], []
    for k in range(400):
        gk = R(k); Xp = sc.plackett_burman(11); beta_main = np.zeros(11); beta_main[:3] = 4
        M2, _ = sc.two_factor_interaction_columns(Xp); bi = np.zeros(M2.shape[1]); bi[gk.choice(M2.shape[1], n_int, replace=False)] = 4
        y = Xp @ beta_main / 2 + M2 @ bi / 2 + gk.normal(0, 1, 12)
        L_ = fa.lenth(2 * np.linalg.lstsq(np.column_stack([np.ones(12), Xp]), y, rcond=None)[0][1:])
        miss.append(np.mean(~L_["active"][:3])); false.append(np.sum(L_["active"][3:]))
    rows.append((n_int, np.mean(miss), np.mean(false)))
table(rows, ["active 2fi (size 4, as large as the main effects)", "P(miss a true main effect)", "mean false positives"], "%.3f")"""),
    md(r"""
With no interactions the PB screen finds the three active factors reliably; one large interaction raises
the false-positive rate (its third-strength aliases leak into several main effects) and two begin to hide
true effects. Screening assumes interactions are smaller than main effects; when that is doubtful, use a
DSD or follow the screen with a fold-over before trusting it.
"""),
]

NOTEBOOKS["06_centre_points_and_steepest_ascent"] = [
    md(r"""
# 06 · Centre points, curvature and the path of steepest ascent

A two-level design fits a plane; the process is not one. Centre points test whether a plane is adequate,
and when it is, the first-order model's gradient is the direction in which to move. This notebook adds
centre points, tests curvature, follows the path of steepest ascent on a known surface until the response
turns down, and shows why the step size and the stopping rule matter.
"""),
    setup_cell(["from engdoe import factorial as fa, sequential as sq, rsm, models, linmod"]),
    md("## Centre points: pure error and a test for curvature"),
    code(r"""g = R(0); X = fa.full_factorial(2); half = 0.5; base = np.array([-1.5, 1.5])
yf = np.array([models.hill_process(base + half * x, g) for x in X]); yc = np.array([models.hill_process(base, g) for _ in range(4)])
cv = fa.curvature_test(X, yf, yc)
print(f"factorial mean {yf.mean():.2f}, centre mean {yc.mean():.2f}; pure-error variance {cv['s2_pure']:.2f} on {cv['df_pure']} df")
print(f"curvature F = {cv['F']:.2f}, p = {cv['p']:.3f} -> {'curvature detected' if cv['p'] < 0.05 else 'a first-order model is adequate here'}")
r1 = linmod.fit(np.column_stack([np.ones(4), X]), yf); print("first-order coefficients:", r1["coef"][1:].round(2))"""),
    md(r"""
Far from the optimum the surface is nearly a plane: the centre runs agree with the factorial average and
the curvature test does not reject. The four replicated centre runs also give three degrees of freedom of
pure error without replicating the whole design - the standard economical way to get an error estimate.
The first-order coefficients give the direction to move.

## The path of steepest ascent
"""),
    code(r"""path = sq.steepest_ascent_path(r1["coef"][1:], step=1.0, n_steps=8)
ys = [models.hill_process(base + half * p, None) for p in path]
table([(i, *(base + half * p), y) for i, (p, y) in enumerate(zip(path, ys))], ["step", "x1", "x2", "true response"], "%.2f")
xx, yy = np.meshgrid(np.linspace(-3, 4, 80), np.linspace(-3, 3, 80)); Z = np.array([[models.hill_process([a, b], None) for a in xx[0]] for b in yy[:, 0]])
fig, ax = plt.subplots(figsize=(6, 4.5)); ax.contour(xx, yy, Z, 20); pts = base + half * path; ax.plot(pts[:, 0], pts[:, 1], "ko-"); ax.scatter(*(base + half * X).T, marker="s", color="C3"); ax.set_title("steepest ascent from the first design"); plt.show()"""),
    md(r"""
The path moves in proportion to the coefficients (in coded units), so it points up the gradient of the
fitted plane. Along it the true response rises, peaks, and falls: the plane fitted far away stops being a
good description, and the place where the response turns down is where the next design should go.

## Climbing with noise: the stopping rule
"""),
    code(r"""rows = []
for step in (0.5, 1.0, 2.0):
    ends = []
    for k in range(200):
        c = sq.climb(lambda x, rng: models.hill_process(base + half * x, rng), r1["coef"][1:], step=step, max_steps=15, rng=R(k))
        ends.append(models.hill_process(base + half * c["best"], None))
    rows.append((step, np.mean(ends), np.std(ends), np.mean([len(sq.climb(lambda x, rng: models.hill_process(base + half * x, rng), r1["coef"][1:], step=step, max_steps=15, rng=R(k))["responses"]) for k in range(50)])))
table(rows, ["step (coded units)", "mean response at the stopping point", "sd", "mean runs used"], "%.2f")
print("the true maximum is 85")"""),
    md(r"""
"Stop after the first decrease" is a cheap rule that noise defeats: with small steps the differences
between consecutive runs are smaller than the noise and the climb stops early, with large steps it
overshoots. A middle step size, or a rule that requires two consecutive decreases, or replicating each
path point, all help; what the climb cannot do is locate the optimum precisely - that needs the
second-order design of notebook 07, placed where the climb ended.

## A second first-order design where the climb stopped
"""),
    code(r"""best = base + half * path[int(np.argmax(ys))]; half2 = 1.0                # a wider design around the stopping point
X2 = fa.full_factorial(2); yf2 = np.array([models.hill_process(best + half2 * x, R(5)) for x in X2]); yc2 = np.array([models.hill_process(best, R(6 + i)) for i in range(4)])
cv2 = fa.curvature_test(X2, yf2, yc2); r2 = linmod.fit(np.column_stack([np.ones(4), X2]), yf2)
print(f"at {best.round(2)}: first-order coefficients {r2['coef'][1:].round(2)} (small), curvature F = {cv2['F']:.1f}, p = {cv2['p']:.4f}")
print("the plane is now flat and curvature is strong: time for a second-order design")"""),
    md(r"""
Near the optimum the gradient vanishes and the centre runs fall off the factorial average: the curvature
test now rejects decisively. That is the signal to stop climbing and augment the 2² with axial runs to
make a central composite design.
"""),
]

NOTEBOOKS["07_central_composite_designs_and_the_second_order_model"] = [
    md(r"""
# 07 · Central composite designs and the second-order model

Near an optimum the response bends, and a second-order model needs more than two levels per factor. The
central composite design adds axial points and centre runs to a two-level factorial; its axial distance
decides whether the prediction variance is the same in every direction (rotatability) or the design stays
inside the cube. This notebook builds CCDs, fits the second-order model to Montgomery's chemical process,
reads the lack-of-fit test, and draws the fitted surface.
"""),
    setup_cell(["from engdoe import rsm, linmod, models, factorial as fa"]),
    md("## Anatomy of a CCD"),
    code(r"""for k in (2, 3):
    for kind in ("rotatable", "face", "orthogonal"):
        c = rsm.central_composite(k, kind, 5 if k == 2 else 6)
        print(f"k = {k}, {kind:<10}: alpha = {c['alpha']:.3f}, runs = {len(c['X'])} ({c['n_factorial']} factorial + {c['n_axial']} axial + {c['n_center']} centre)")
c2 = rsm.central_composite(2); terms = linmod.polynomial_terms(2, 2)
fig, ax = plt.subplots(figsize=(4, 4)); ax.scatter(*c2["X"].T, s=40); ax.add_patch(plt.Circle((0, 0), c2["alpha"], fill=False, ls=":")); ax.set_aspect("equal"); ax.set_title("rotatable CCD, k = 2: all non-centre points at radius 1.414"); plt.show()
vd = rsm.variance_dispersion(c2["X"], terms, np.linspace(0, 1.5, 7))
table([(r, lo, hi) for r, lo, hi in zip(vd["radius"], vd["min"], vd["max"])], ["radius", "min scaled prediction variance", "max"], "%.3f")"""),
    md(r"""
With α = (n_F)^{1/4} the factorial and axial points lie on one sphere and the design is *rotatable*: the
variance of a prediction depends only on the distance from the centre, so no direction is favoured. The
face-centred design (α = 1) keeps every run inside the cube - needed when the factors cannot exceed their
ranges - and sacrifices rotatability. Centre runs provide pure error and keep the prediction variance at
the centre from being larger than at the edges.

## Montgomery's chemical process
"""),
    code(r"""mc = models.montgomery_chemical_ccd()
r = rsm.second_order_fit(mc["X"], mc["y"], ["x1", "x2"])
table([(n, b, se, t, p) for n, b, se, t, p in zip(r["names"], r["coef"], r["se"], r["t"], r["p"])], ["term", "coefficient", "se", "t", "p"], "%.4f")
print("\nMontgomery: b0 79.94, b1 0.995, b2 0.515, b11 -1.376, b22 -1.001, b12 0.250")
print(linmod.anova_table(r["anova"]))"""),
    md(r"""
The fitted coefficients match the textbook to the printed digits. The ANOVA splits the residual into lack
of fit (the model's inability to follow the data at the distinct design points) and pure error (the five
centre runs); a non-significant lack-of-fit F means the quadratic model is adequate at this level of noise.
That test is only possible because the design has replicated points.

## The fitted surface
"""),
    code(r"""xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 60), np.linspace(-1.5, 1.5, 60))
grid = np.column_stack([xx.ravel(), yy.ravel()]); z = linmod.polynomial_matrix(grid, r["terms"]) @ r["coef"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
cs = ax[0].contour(xx, yy, z.reshape(xx.shape), 15); ax[0].clabel(cs, fontsize=7); ax[0].scatter(*mc["X"].T, color="k", s=12); ax[0].set_title("fitted yield (contours)")
ca = rsm.canonical_analysis(r); ax[0].plot(*ca["stationary_point"], "r*", ms=12)
p = linmod.predict(r, linmod.polynomial_matrix(grid, r["terms"]))
ax[1].contourf(xx, yy, p["se_mean"].reshape(xx.shape), 15); ax[1].set_title("standard error of the fitted mean"); ax[1].set_aspect("equal"); plt.show()
print(f"stationary point {ca['stationary_point'].round(3)} (Montgomery: 0.389, 0.306), predicted {ca['predicted']:.2f}, a {ca['nature']}")"""),
    md(r"""
The contours show a maximum just inside the design region at the stationary point (notebook 09 analyses
it formally). The standard-error map is circular - rotatability made visible - and grows quickly beyond
the axial points: the model should not be used outside the sphere it was fitted on.

## Viscosity: a three-factor CCD with a different shape
"""),
    code(r"""from engdoe import datasets
vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
rv = rsm.second_order_fit(vc[["temperature", "shear", "additive"]].to_numpy(), vc.viscosity.to_numpy(), ["T", "S", "A"])
table([(n, b, p) for n, b, p in zip(rv["names"], rv["coef"], rv["p"])], ["term", "coefficient", "p"], "%.3f")
print(linmod.anova_table(rv["anova"]))
cav = rsm.canonical_analysis(rv); print(f"\nstationary point {cav['stationary_point'].round(2)}, eigenvalues {cav['eigenvalues'].round(2)}: a {cav['nature']}")"""),
    md(r"""
The viscosity surface has a positive and a negative curvature: the stationary point is a saddle, so there
is no interior optimum, and "the best setting" depends on which direction one is allowed to move. The
canonical analysis of notebook 09 turns the eigenvalues into that statement; the ridge analysis says
where to go within a given distance of the centre.
"""),
]

NOTEBOOKS["08_box_behnken_and_design_comparison"] = [
    md(r"""
# 08 · Box-Behnken designs and comparing second-order designs

The CCD is not the only second-order design. Box-Behnken designs use three levels and avoid the corners of
the cube - useful when extreme combinations are dangerous or impossible - and the 3ᵏ factorial uses all of
them. This notebook builds them, compares run counts, prediction variance and D-efficiency, and shows how
to choose a design for the question being asked rather than from habit.
"""),
    setup_cell(["from engdoe import rsm, optimal, linmod, factorial as fa"]),
    md("## Three second-order designs for three factors"),
    code(r"""terms = linmod.polynomial_terms(3, 2)
designs = {"CCD rotatable (6 centre)": rsm.central_composite(3, "rotatable", 6)["X"], "CCD face-centred (3 centre)": rsm.central_composite(3, "face", 3)["X"],
           "Box-Behnken (3 centre)": rsm.box_behnken(3, 3)["X"], "3^3 factorial": fa.full_factorial(3, [3, 3, 3]) - 1.0}
ref = designs["3^3 factorial"]
rows = []
for nm, X in designs.items():
    pv = rsm.prediction_variance(X, terms, np.vstack([np.zeros((1, 3)), np.eye(3), np.ones((1, 3))]))
    rows.append((nm, len(X), optimal.d_efficiency(X, terms, ref), pv[0], pv[1], pv[4], float(np.max(np.abs(X))), rsm.is_rotatable(X, terms, tol=1e-6)))
table(rows, ["design", "runs", "D-efficiency vs 3^3 (per run)", "N var at centre", "at a face", "at a corner", "max |x|", "rotatable"], "%.3f")"""),
    md(r"""
Per run, the designs are close in D-efficiency, so the choice is driven by other things: the rotatable
CCD extrapolates to |x| = 1.68 and must be allowed to; the face-centred CCD stays in the cube but predicts
worst at the corners; the Box-Behnken never visits a corner (its points sit on the edges' midpoints) and
has the lowest variance at the faces but the highest at the corners. If the corners are the regions of
interest, do not choose a Box-Behnken design; if they are infeasible, do.

## Variance dispersion graphs
"""),
    code(r"""fig, ax = plt.subplots(figsize=(7, 4))
for nm, X in designs.items():
    vd = rsm.variance_dispersion(X, terms, np.linspace(0, 1.7, 18))
    ax.plot(vd["radius"], vd["mean"], label=nm); ax.fill_between(vd["radius"], vd["min"], vd["max"], alpha=0.15)
ax.set_xlabel("distance from the centre"); ax.set_ylabel("scaled prediction variance (band: min to max over directions)"); ax.legend(fontsize=8); plt.show()"""),
    md(r"""
A variance dispersion graph plots the scaled prediction variance against the distance from the centre;
the width of the band is the departure from rotatability. The rotatable CCD has no band; the face-centred
CCD and the Box-Behnken spread with distance; all rise steeply beyond the region their points cover. The
graph answers the question that matters for a design: how well will it predict where I intend to use it?

## Centre runs and the variance at the centre
"""),
    code(r"""rows = []
for nc in (1, 2, 3, 5, 8):
    X = rsm.central_composite(2, "rotatable", nc)["X"]; t2 = linmod.polynomial_terms(2, 2)
    pv = rsm.prediction_variance(X, t2, np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]))
    rows.append((nc, len(X), pv[0], pv[1], pv[2]))
table(rows, ["centre runs", "N", "N var at centre", "at (1, 0)", "at (1, 1)"], "%.3f")"""),
    md(r"""
With a single centre run the second-order model predicts worst at the centre of the region - the place
usually of most interest - because only one run informs the pure-quadratic curvature there. Three to five
centre runs flatten the variance profile (uniform precision) and provide pure error. More than that buys
little; the runs are better spent elsewhere.

## Augmenting a factorial into a CCD
"""),
    code(r"""X22 = fa.full_factorial(2).astype(float); X_aug = np.vstack([X22, np.zeros((3, 2))])
t2 = linmod.polynomial_terms(2, 2)
print("2^2 + 3 centre: can the quadratic model be fitted?", np.linalg.matrix_rank(linmod.polynomial_matrix(X_aug, t2)), "of 6 columns independent")
X_ccd = np.vstack([X_aug, rsm.central_composite(2)["X"][4:8]])
print("after adding the 4 axial runs:", np.linalg.matrix_rank(linmod.polynomial_matrix(X_ccd, t2)), "of 6 - the CCD is a 2^2 plus centre plus axial, so a factorial can be grown into it")
ex = optimal.augment(X_aug, t2, 4, [(-1.5, 1.5)] * 2, rng=R(0), n_starts=4)
print("D-optimal choice of 4 additional runs (coordinate exchange):"); print(np.round(ex["X"][7:], 2))"""),
    md(r"""
A 2² with centre runs cannot separate the two pure-quadratic terms (their columns coincide); the four axial
runs are exactly what separates them, which is why the CCD is the natural second stage after a factorial
with curvature. Asking a D-optimal algorithm for the best four runs to add returns axial-like points -
the classical design rediscovered by a criterion, a theme notebook 11 develops.
"""),
]

NOTEBOOKS["09_canonical_and_ridge_analysis"] = [
    md(r"""
# 09 · Canonical analysis, ridge analysis and the nature of the surface

A fitted quadratic surface has a stationary point where all gradients vanish; it may be a maximum, a
minimum or a saddle, and may lie far outside the region explored. Canonical analysis - the eigenvalues
and eigenvectors of the quadratic coefficient matrix - answers which, and ridge analysis finds the best
point within any given distance of the centre when the stationary point is not usable. This notebook does
both for the chemical and viscosity surfaces.
"""),
    setup_cell(["from engdoe import rsm, linmod, models, datasets"]),
    md("## Stationary point and canonical form"),
    code(r"""mc = models.montgomery_chemical_ccd(); r = rsm.second_order_fit(mc["X"], mc["y"])
b0, b, B = rsm.coefficient_matrices(r); ca = rsm.canonical_analysis(r)
print("b =", b.round(4), "\nB =\n", B.round(4))
print(f"\nstationary point x_s = -B^-1 b / 2 = {ca['stationary_point'].round(3)}; predicted response there {ca['predicted']:.3f}")
print(f"eigenvalues of B: {ca['eigenvalues'].round(3)} -> {ca['nature']}")
print("eigenvectors (columns):\n", ca["eigenvectors"].round(3))"""),
    md(r"""
Writing the model as y = b₀ + x′b + x′Bx, the stationary point is where the gradient b + 2Bx vanishes. In the
rotated coordinates of B's eigenvectors the surface is a sum of squares with the eigenvalues as
coefficients: both negative here, so the stationary point is a maximum, and the eigenvalue closer to zero
(−0.96 against −1.41) names the direction in which the surface is flattest - the direction along which the
process can drift with least loss.

## A saddle: the viscosity surface
"""),
    code(r"""vc = pd.read_csv(datasets.path("viscosity_ccd.csv"), comment="#")
rv = rsm.second_order_fit(vc[["temperature", "shear", "additive"]].to_numpy(), vc.viscosity.to_numpy())
cv = rsm.canonical_analysis(rv)
print(f"stationary point {cv['stationary_point'].round(2)} at distance {cv['distance']:.2f} from the centre; eigenvalues {cv['eigenvalues'].round(2)} -> {cv['nature']}")
print("eigenvector of the positive eigenvalue (the rising direction):", cv["eigenvectors"][:, -1].round(2))
xx, yy = np.meshgrid(np.linspace(-1.7, 1.7, 60), np.linspace(-1.7, 1.7, 60))
grid = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]); z = linmod.polynomial_matrix(grid, rv["terms"]) @ rv["coef"]
fig, ax = plt.subplots(figsize=(5, 4.5)); cs = ax.contour(xx, yy, z.reshape(xx.shape), 15); ax.clabel(cs, fontsize=7); ax.set_xlabel("temperature"); ax.set_ylabel("shear"); ax.set_title("viscosity at additive = 0: a saddle"); plt.show()"""),
    md(r"""
Mixed signs mean a saddle: viscosity rises along one eigen-direction and falls along another, and the
stationary point is neither a maximum nor a minimum. Asking "where is the optimum?" has no answer inside
the region; the useful questions are "which direction raises viscosity fastest?" and "what is the best
I can do within the region I have explored?" - the second is ridge analysis.

## Ridge analysis
"""),
    code(r"""radii = np.linspace(0.2, 1.68, 8)
rr_max = rsm.ridge_analysis(rv, radii, maximize=True); rr_min = rsm.ridge_analysis(rv, radii, maximize=False)
table([(R_, *xm.round(2), ym, yn) for R_, xm, ym, yn in zip(radii, rr_max["x"], rr_max["predicted"], rr_min["predicted"])], ["radius", "T", "S", "A (for max)", "max viscosity", "min viscosity"], "%.2f")
print("\nthe maximum-viscosity locus moves along the rising eigen-direction; the predictions beyond radius 1.68 (the axial distance) are extrapolations")"""),
    md(r"""
Ridge analysis fixes a distance R from the centre and finds the best predicted response on that sphere;
tracing R gives the locus of constrained optima and the response along it. Reported as a table, it tells a
process engineer "to raise viscosity by 20 units, move this far in this direction" without pretending that
a stationary point outside the data is a recommendation.

## Confidence in the stationary point
"""),
    code(r"""g = R(0); n_boot = 300; pts = []
mcX, mcy = mc["X"], mc["y"]; r0 = rsm.second_order_fit(mcX, mcy)
e = r0["resid"] / np.sqrt(1 - r0["hat"])
for _ in range(n_boot):
    yb = r0["fitted"] + g.choice(e - e.mean(), len(mcy))
    pts.append(rsm.canonical_analysis(rsm.second_order_fit(mcX, yb))["stationary_point"])
pts = np.array(pts)
print(f"residual-bootstrap distribution of the stationary point: mean {pts.mean(0).round(3)}, sd {pts.std(0).round(3)}; 95 % box x1 ({np.quantile(pts[:, 0], 0.025):.2f}, {np.quantile(pts[:, 0], 0.975):.2f}), x2 ({np.quantile(pts[:, 1], 0.025):.2f}, {np.quantile(pts[:, 1], 0.975):.2f})")"""),
    md(r"""
The stationary point is a nonlinear function of the coefficients, so its uncertainty is not a simple
interval; the residual bootstrap refits the surface on resampled residuals and collects the stationary
points. The spread is a sizeable fraction of the design region even for this well-behaved surface - a
reminder that "the optimum is at (0.39, 0.31)" deserves a region around it.
"""),
]

NOTEBOOKS["10_optimal_designs_by_exchange"] = [
    md(r"""
# 10 · Optimal designs: criteria and the coordinate-exchange algorithm

Classical designs assume a cube, a model with all terms, and a run count the design dictates. When the
region is odd, some runs impossible, the model known in advance, or the budget fixed at 11 runs, a design
can be computed instead: choose the runs that make the information matrix X′X as large as possible in some
sense. This notebook defines the D, A, I and G criteria, builds the coordinate-exchange algorithm, recovers
the classical designs as its solutions, and finds designs no table contains.
"""),
    setup_cell(["from engdoe import optimal, linmod, rsm, factorial as fa"]),
    md("## The criteria"),
    code(r"""t1 = linmod.polynomial_terms(2, 1); t2 = linmod.polynomial_terms(2, 2)
X22 = fa.full_factorial(2).astype(float); Xbad = np.array([[-1, -1], [-1, -0.9], [-0.9, -1], [1, 1.0]])
for nm, X in (("2^2 factorial", X22), ("four points, three clustered", Xbad)):
    print(f"{nm:<28}: log det X'X = {optimal.d_criterion(X, t1):7.3f}, -trace (X'X)^-1 = {optimal.a_criterion(X, t1):7.3f}, "
          f"-avg pred var = {optimal.i_criterion(X, t1, [(-1, 1)] * 2):7.3f}, -max pred var = {optimal.g_criterion(X, t1, [(-1, 1)] * 2):7.3f}")"""),
    md(r"""
D-optimality maximises the determinant of X′X - the volume of the confidence ellipsoid shrinks; A minimises
the average variance of the coefficients; I minimises the average prediction variance over the region; G
minimises its maximum. For a first-order model in the square, spreading the four runs to the corners wins
on every criterion; the criteria disagree when the model is richer and the budget tight.

## Coordinate exchange
"""),
    code(r"""d = optimal.coordinate_exchange(t2, 9, [(-1, 1)] * 2, "D", n_starts=6, rng=R(0))
print("D-optimal 9 runs for the quadratic model in the square:"); print(np.round(d["X"], 2)); print("= the 3^2 factorial; D-efficiency relative to it:", round(optimal.d_efficiency(d["X"], t2, fa.full_factorial(2, [3, 3]) - 1.0), 4))
d6 = optimal.coordinate_exchange(t2, 6, [(-1, 1)] * 2, "D", n_starts=10, rng=R(1))
print("\nD-optimal 6 runs (saturated):"); print(np.round(d6["X"], 2))
d11 = optimal.coordinate_exchange(t2, 11, [(-1, 1)] * 2, "D", n_starts=6, rng=R(2))
print(f"\n11 runs: D-efficiency vs the 3^2 (per run) {optimal.d_efficiency(d11['X'], t2, d['X']):.3f}; points:", sorted(set(map(tuple, np.round(d11["X"], 1)))))"""),
    md(r"""
Coordinate exchange starts from a random design and repeatedly moves each coordinate of each run to the
grid value that most improves the criterion, from several random starts. For nine runs and the quadratic
model it finds the 3² factorial - the classical design is the D-optimal one. For six runs (as many as
parameters) it finds a saturated design; for eleven it decides where the two extra runs are most
informative. The algorithm is simple enough to write in thirty lines and general enough to handle
any model and any region.

## Where classical designs do not exist
"""),
    code(r"""bounds = [(-1, 1), (-1, 1)]
infeasible = lambda x: x[0] + x[1] > 1.2                 # the top-right corner cannot be run
grid = [np.linspace(-1, 1, 11)] * 2
# restrict the grid by running exchange on a candidate set: simplest is to penalise infeasible points
def crit_feasible(X):
    return -np.inf if any(infeasible(x) for x in X) else optimal.d_criterion(X, t2)
best, bv = None, -np.inf
for s in range(8):
    g = R(10 + s); X = np.column_stack([g.choice(grid[0], 9), g.choice(grid[1], 9)])
    v = crit_feasible(X)
    for _ in range(15):
        for i in range(9):
            for j in range(2):
                cur = X[i, j]
                for val in grid[j]:
                    X[i, j] = val; nv = crit_feasible(X)
                    if nv > v: v, cur = nv, val
                    else: X[i, j] = cur
    if v > bv: best, bv = X.copy(), v
fig, ax = plt.subplots(figsize=(4.2, 4)); ax.scatter(*best.T, s=40); ax.plot([0.2, 1], [1, 0.2], "r--"); ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_aspect("equal"); ax.set_title("D-optimal 9 runs with a cut corner"); plt.show()
print(f"D-efficiency relative to the (infeasible) 3^2: {optimal.d_efficiency(best, t2, fa.full_factorial(2, [3, 3]) - 1.0):.3f}")"""),
    md(r"""
When a corner of the region cannot be run, no table offers a design; the exchange algorithm, with the
infeasible points excluded, pushes runs to the feasible boundary and loses only a little efficiency.
The same machinery handles mixtures with constraints (notebook 15), categorical factors, and models with
some terms known to be absent.

## I versus D: what you optimise is what you get
"""),
    code(r"""dI = optimal.coordinate_exchange(t2, 9, bounds, "I", n_starts=4, rng=R(3))
pts = np.column_stack([np.linspace(-1, 1, 21).repeat(21), np.tile(np.linspace(-1, 1, 21), 21)])
for nm, X in (("D-optimal", d["X"]), ("I-optimal", dI["X"])):
    pv = rsm.prediction_variance(X, t2, pts)
    print(f"{nm}: points {sorted(set(map(tuple, np.round(X, 1))))}; scaled prediction variance over the square: mean {pv.mean():.3f}, max {pv.max():.3f}; log det {optimal.d_criterion(X, t2):.3f}")"""),
    md(r"""
The I-optimal design puts more runs at the centre and fewer at the corners than the D-optimal: it is
estimating the surface, not the coefficients, and the centre is where a quadratic surface is hardest to
pin down. The average prediction variance falls, the determinant rises slightly. Use D when the goal is to
tell which effects exist; use I when the goal is to predict and optimise.
"""),
]

NOTEBOOKS["11_augmenting_designs_and_sequential_assembly"] = [
    md(r"""
# 11 · Augmenting a design

Experiments are rarely run in one piece. A screening fraction leaves aliases; a factorial shows curvature;
a budget allows six more runs. Augmentation chooses the new runs to resolve what the old ones left open -
by fold-over for regular fractions, or by optimal design for anything else. This notebook de-aliases the
coating screen, grows a factorial into a second-order design, and shows blocking between the stages.
"""),
    setup_cell(["from engdoe import fractional as fr, factorial as fa, optimal, linmod, screening as sc, datasets, analysis"]),
    md("## The coating screen's aliased interaction"),
    code(r"""scr = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#"); fr16 = scr[scr.run <= 16]
Xs = fr16[list("ABCDEFG")].to_numpy().astype(float); ys = fr16.adhesion.to_numpy()
d = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
print("AD is aliased with:", d["aliases"]["AD"])
M, names = fa.model_matrix(Xs, 2)
Mad = M[:, [names.index(n) for n in ("I", "A", "D", "F", "AD")]]
print(f"a model with A, D, F and the AD-alias contrast: R2 = {linmod.fit(Mad, ys)['r2']:.3f}; the contrast estimates AD + {' + '.join(a[1:] for a in d['aliases']['AD'][:2])} ...")"""),
    md(r"""
The screen found three main effects and one large contrast that the design cannot attribute: it could be
AD, or one of its aliases. Three ways to resolve it: a full fold-over (16 more runs), a fold-over on A
(16 runs, clears everything involving A), or a handful of runs chosen to break just this alias.

## Optimal augmentation: the fewest runs that separate AD from its aliases
"""),
    code(r"""terms_full = ["A", "D", "F", "AD"] + [a[1:] for a in d["aliases"]["AD"] if len(a) == 3]
cols = {n: j for j, n in enumerate(names)}
def design_cols(X): 
    M_, n_ = fa.model_matrix(X, 2); return M_[:, [n_.index(t) for t in ["I"] + terms_full]]
def crit(X): 
    s, ld = np.linalg.slogdet(design_cols(X).T @ design_cols(X)); return ld if s > 0 else -np.inf
print("existing 16 runs: can the five terms be separated?", np.linalg.matrix_rank(design_cols(Xs)), "of", 1 + len(terms_full), "columns")
best, bv = None, -np.inf
for s in range(6):
    g = R(s); Xn = g.choice([-1.0, 1.0], (4, 7))
    v = crit(np.vstack([Xs, Xn]))
    for _ in range(10):
        for i in range(4):
            for j in range(7):
                Xn[i, j] *= -1; nv = crit(np.vstack([Xs, Xn]))
                if nv > v: v = nv
                else: Xn[i, j] *= -1
    if v > bv: best, bv = Xn.copy(), v
print("four augmenting runs chosen by D-optimality for the model {A, D, F, AD and its aliases}:"); print(best.astype(int))
Xa = np.vstack([Xs, best]); print("rank after augmentation:", np.linalg.matrix_rank(design_cols(Xa)), "of", 1 + len(terms_full), " - the aliases are separable")"""),
    md(r"""
Four extra runs - chosen so that the columns for AD and its two aliases become linearly independent -
suffice to separate the three candidates, against sixteen for a fold-over. The augmented design is no
longer orthogonal, so the analysis is a regression, and the three interaction estimates will be correlated;
but they are estimable, which they were not before.

## Growing a 2^2 with centre runs into a CCD, in a second block
"""),
    code(r"""t2 = linmod.polynomial_terms(2, 2)
X0 = np.vstack([fa.full_factorial(2), np.zeros((3, 2))]).astype(float)
aug = optimal.augment(X0, t2, 6, [(-1.5, 1.5)] * 2, rng=R(1), n_starts=6)
new = aug["X"][7:]; print("six runs chosen D-optimally to add:"); print(np.round(new, 2))
block = np.r_[np.zeros(7), np.ones(6)]
Mfull = np.column_stack([linmod.polynomial_matrix(aug["X"], t2), block])
print("with a block indicator column the model (6 terms + block) has rank", np.linalg.matrix_rank(Mfull), "of 7; the block effect is estimable and orthogonal to the pure quadratics only if the axial runs balance - which they nearly do")
C = np.corrcoef(Mfull[:, 1:].T); print("max |correlation| of the block column with the model terms:", round(float(np.abs(C[-1, :-1]).max()), 3))"""),
    md(r"""
The six added runs are axial points and extra centre runs: the algorithm reconstructs the CCD. Running the
second stage days later means a block effect; including a block indicator costs one degree of freedom and,
when the two stages are each balanced, leaves the quadratic terms clean - the orthogonal blocking that
Box and Hunter designed the CCD's centre-run allocation for.

## When augmentation is the wrong answer
"""),
    code(r"""rc = pd.read_csv(datasets.path("reactor_2k4.csv"), comment="#"); fac = rc[rc.std_order <= 16].sort_values("std_order")
Xr = fac[["temperature", "time", "catalyst", "stirring"]].to_numpy().astype(float); yr = fac["yield"].to_numpy()
worst = 10; Xc = Xr.copy(); Xc[worst, 0] *= -1
e_ok = analysis.fit_terms(Xc, yr, ["A", "B", "C", "AC"]); e_bad = analysis.fit_terms(Xr, yr, ["A", "B", "C", "AC"])
print(f"reactor model with the miscoded run as recorded: s = {e_bad['sigma']:.2f}; with the run corrected: s = {e_ok['sigma']:.2f}")
print("adding runs to a design whose records are wrong adds precision to a wrong answer: fix the records first")"""),
    md(r"""
Augmentation presumes the existing data are what they claim to be. The reactor's miscoded run inflates the
error estimate and biases the temperature effect; six new runs would reduce the standard errors around a
biased centre. The order of operations is: check the records, then check the model, then decide what runs
to add.
"""),
]

NOTEBOOKS["12_random_and_mixed_effects_anova"] = [
    md(r"""
# 12 · ANOVA with random effects: expected mean squares and variance components

When the levels of a factor are a sample - batches, operators, days - the question is not "which batch is
best?" but "how much do batches vary?". Random-effects models answer it with variance components, and
they change which mean square is the right denominator for an F test. This notebook builds the expected
mean squares for one-way and two-way layouts, estimates variance components, and shows what goes wrong
when a random factor is treated as fixed.
"""),
    setup_cell(["from engdoe import anova as an, models"]),
    md("## One way: fixed versus random"),
    code(r"""pe = models.plasma_etch_one_way()
fx = an.one_way(pe["groups"]); print(an.table(fx)); print("Montgomery: F = 66.80, MS_E = 333.70")
g = R(0); batches = [g.normal(mu, 2.0, 5) for mu in g.normal(50, 4.0, 8)]
rd = an.one_way(batches, random_effects=True)
print(f"\n8 random batches, 5 measurements each: MS_batch = {rd['ms_treatment']:.2f}, MS_E = {rd['ms_error']:.2f}")
print(f"expected mean squares: batch = {rd['expected_ms']['treatment']}, error = {rd['expected_ms']['error']}")
print(f"variance components: sigma_batch^2 = {rd['sigma2_treatment']:.2f} (true 16), sigma^2 = {rd['sigma2_error']:.2f} (true 4); ICC = {rd['icc']:.2f}")"""),
    md(r"""
The same F test asks a different question: for fixed effects, whether the four RF-power levels differ; for
random batches, whether the batch variance is zero. The expected mean square of the treatment line,
σ² + nσ²_τ, gives the method-of-moments estimate σ̂²_τ = (MS_A − MS_E)/n, and the intraclass correlation
σ²_τ/(σ²_τ + σ²) says what fraction of the variation is between batches - the number a process engineer
needs to decide whether to control batches or the within-batch process.

## Two factors: who tests whom
"""),
    code(r"""g = R(1); a, b, n = 3, 4, 3
A_ = np.repeat(np.arange(a), b * n); B_ = np.tile(np.repeat(np.arange(b), n), a)
y = 10 + np.array([0, 2, 4])[A_] + g.normal(0, 3, b)[B_] + g.normal(0, 1.5, (a, b))[A_, B_] + g.normal(0, 1, len(A_))
for model in ("fixed", "random", "mixed"):
    print(f"--- {model} model" + (" (A fixed, B random)" if model == "mixed" else "")); print(an.table(an.two_way(y, A_, B_, model))); print()"""),
    md(r"""
Three analyses of the same numbers. With both factors random, each main effect is tested against the
interaction mean square, because the interaction variance appears in its expected mean square; with A
fixed and B random, A is tested against AB but B against error. The F for A changes from 13 (fixed) to a
much smaller value (mixed) because the interaction - the extent to which A's effect varies across the
random B levels - is the right yardstick for "does A have an effect in general?"

## The cost of calling a random factor fixed
"""),
    code(r"""rej_fixed = rej_mixed = 0
for k in range(500):
    gk = R(100 + k)
    y0 = 10 + gk.normal(0, 3, b)[B_] + gk.normal(0, 2.0, (a, b))[A_, B_] + gk.normal(0, 1, len(A_))      # A has NO effect; AB interaction variance 4
    rej_fixed += an.two_way(y0, A_, B_, "fixed")["tests"]["A"]["p"] < 0.05
    rej_mixed += an.two_way(y0, A_, B_, "mixed")["tests"]["A"]["p"] < 0.05
print(f"A has no effect, B random with an A x B interaction: the fixed-effects test rejects in {rej_fixed / 500:.0%} of experiments, the mixed-model test in {rej_mixed / 500:.0%} (nominal 5 %)")"""),
    md(r"""
Treating the random factor as fixed tests A against the wrong error and declares an effect in a large
fraction of experiments where none exists. The effect of A *in these particular B levels* may be real, but
the question was about A in general, and the interaction variance is part of the uncertainty of that
answer. Which factors are random is decided by what the conclusion is meant to apply to.

## Nested factors and the components of a measurement system
"""),
    code(r"""g = R(2); A_n = np.repeat(np.arange(4), 6); B_n = np.repeat(np.arange(8), 3)           # 4 suppliers, 2 batches within each, 3 tests per batch
y_n = 100 + np.array([0, 3, -2, 1])[A_n] + g.normal(0, 2, 8)[B_n] + g.normal(0, 1, 24)
ne = an.nested(y_n, A_n, B_n)
print("nested ANOVA (batches within suppliers):")
for k in ("A", "B(A)", "error"): print(f"  {k:<6} df {ne['df'][k]:>2}  MS {ne['ms'][k]:8.3f}" + (f"  F {ne['tests'][k]['F']:.2f} p {ne['tests'][k]['p']:.3f}" if k in ne["tests"] else ""))
print("variance components:", {k: round(v, 2) for k, v in ne["variance_components"].items()}, "(true: batch 4, test 1)")"""),
    md(r"""
Batches belong to suppliers, so batch is nested, not crossed, and suppliers are compared against the
batch-to-batch mean square - two batches per supplier is the effective sample size for that comparison,
however many tests are run on each. The variance components say where to spend effort: here the
batch-to-batch variance dominates the test-to-test variance, so more batches, not more tests per batch.
"""),
]

NOTEBOOKS["13_multiple_comparisons_and_contrasts"] = [
    md(r"""
# 13 · Multiple comparisons and contrasts

The ANOVA F says the treatment means differ; it does not say which. Comparing every pair with a t test at
5 % inflates the chance of at least one false claim to far above 5 %. This notebook builds Tukey's HSD
(the studentized range), Dunnett's comparisons with a control, Fisher's LSD and Bonferroni, measures
their family-wise error rates by simulation, and shows contrasts as the way to ask a planned question
with full power.
"""),
    setup_cell(["from engdoe import anova as an, models, special as sf"]),
    md("## Plasma etching: which power levels differ?"),
    code(r"""pe = models.plasma_etch_one_way()
th = an.tukey_hsd(pe["groups"]); ls = an.fisher_lsd(pe["groups"]); bf = an.bonferroni(pe["groups"]); dn = an.dunnett(pe["groups"], 0, rng=R(0))
print(f"Tukey q(0.05; 4, 16) = {th['q']:.3f}, HSD = {th['hsd_equal_n']:.2f} (Montgomery: 33.09); LSD = {ls['t'] * np.sqrt(2 * 333.7 / 5):.2f} (24.49); Dunnett d = {dn['critical']:.2f} (2.59)")
rows = []
for (i, j, d, lo, hi, sig), (_, _, _, lo2, hi2, sig2), (_, _, _, lo3, hi3, sig3) in zip(th["comparisons"], ls["comparisons"], bf["comparisons"]):
    rows.append((f"{pe['levels'][i]} - {pe['levels'][j]} W", d, hi - lo, sig, hi2 - lo2, sig2, hi3 - lo3, sig3))
table(rows, ["comparison", "difference", "Tukey width", "sig", "LSD width", "sig", "Bonferroni width", "sig"], "%.1f")"""),
    md(r"""
All six pairs differ at every power level - the effect is strong - but the intervals tell the story: Fisher's
LSD is the narrowest (no protection), Bonferroni the widest (it protects against the worst case), Tukey in
between (exact for all pairwise comparisons). Dunnett's procedure, for comparing treatments only with a
control, is narrower than Tukey because it makes fewer comparisons.

## Family-wise error rates
"""),
    code(r"""rows = []
for k_groups in (4, 8):
    n_ = 5; nu = k_groups * (n_ - 1); m_pairs = k_groups * (k_groups - 1) // 2
    crit = {"LSD": sf.t_ppf(0.975, nu) * np.sqrt(2 / n_), "Tukey": sf.studentized_range_ppf(0.95, k_groups, nu) / np.sqrt(n_), "Bonferroni": sf.t_ppf(1 - 0.025 / m_pairs, nu) * np.sqrt(2 / n_)}
    fw = {k: 0 for k in crit}
    for k in range(600):
        Y = R(1000 * k_groups + k).normal(size=(k_groups, n_)); means = Y.mean(1); s_ = np.sqrt(Y.var(1, ddof=1).mean())
        maxdiff = np.ptp(means) / s_                                         # the largest pairwise difference in units of s
        for nm, c in crit.items(): fw[nm] += maxdiff > c
    rows.append((k_groups, m_pairs, *(v / 600 for v in fw.values())))
table(rows, ["groups", "pairs", "P(any false claim): LSD", "Tukey", "Bonferroni"], "%.3f")"""),
    md(r"""
With no real differences, unprotected pairwise t tests make at least one false claim in 20-40 % of
experiments, more as the number of groups grows; Tukey holds the family-wise rate at 5 % exactly (it uses
the distribution of the largest difference); Bonferroni holds it below 5 % and pays in power. The
protected LSD - pairwise tests only after a significant F - is a common compromise but still exceeds 5 %
for many groups.

## The studentized range, computed
"""),
    code(r"""qs = np.linspace(1, 7, 61); k_, nu = 4, 16
cdf = [sf.studentized_range_cdf(q, k_, nu) for q in qs]
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.plot(qs, cdf); ax.axhline(0.95, ls=":"); ax.axvline(th["q"], ls=":"); ax.set_xlabel("q"); ax.set_ylabel("P(Q <= q)"); ax.set_title(f"studentized range, k = {k_}, {nu} df"); plt.show()
print("the critical value is the 95 % point of the distribution of (max mean - min mean)/sqrt(MS_E/n) under H0")"""),
    md(r"""
Tukey's critical value is a quantile of the studentized range: the largest difference among k normal
means in units of the standard error, which the library computes by integrating over the normal order
statistics and the chi distribution of the error estimate. It is exactly the quantity the largest pairwise
difference follows, which is why the method is exact.

## Contrasts: a planned question
"""),
    code(r"""c_lin = np.array([-3, -1, 1, 3]); c_quad = np.array([1, -1, -1, 1])
for nm, c in (("linear in power", c_lin), ("quadratic", c_quad), ("low two vs high two", [1, 1, -1, -1])):
    r = an.contrast(pe["groups"], c); print(f"{nm:<22}: estimate {r['estimate']:8.2f}, se {r['se']:6.2f}, t = {r['t']:6.2f}, p = {r['p']:.4f}")"""),
    md(r"""
When the treatment levels are ordered - here four power settings - the question "does etch rate rise with
power?" is one contrast, tested with the full power of a single t test and no multiplicity correction. The
linear contrast is overwhelming, and the quadratic one is also detectable - the rate rises faster at the
highest power. Planned contrasts, decided before the data, are more powerful than any post-hoc pairwise
procedure; the pairwise methods are for when there is no plan.
"""),
]

NOTEBOOKS["14_split_plot_designs"] = [
    md(r"""
# 14 · Split-plot designs: two sizes of experimental unit

Some factors are hard to change. An oven is set to one temperature for a whole batch of cakes; the recipe
can vary cake by cake. Randomising both freely would mean resetting the oven between every cake. The
split-plot design randomises the hard-to-change factor over whole plots and the easy one within them - and
the analysis must use two error terms, one per size of unit. This notebook analyses the oven data both
ways and shows how wrong the wrong way is.
"""),
    setup_cell(["from engdoe import blocking as bl, anova as an, datasets, linmod"]),
    md("## The oven experiment"),
    code(r"""oven = pd.read_csv(datasets.path("oven_splitplot.csv"), comment="#")
print(oven.groupby(["temperature", "recipe"]).score.mean().unstack().round(2))
sp = bl.split_plot_anova(oven.score.to_numpy(), oven.replicate.to_numpy(), oven.temperature.to_numpy(), oven.recipe.to_numpy())
print("\n" + bl.anova_table(sp))"""),
    md(r"""
Each oven run (one temperature, one replicate day) bakes four recipes. Differences between oven runs at
the same temperature - the whole-plot error - include day effects, oven variation and anything else that
changes between batches; differences between cakes in the same run - the subplot error - do not. The
whole-plot error is nearly an order of magnitude larger, and temperature must be tested against it, on
four degrees of freedom.

## The wrong analysis
"""),
    code(r"""w = sp["wrong_whole_plot_test"]; r_ = sp["tests"]["whole-plot factor"]
print(f"temperature tested against the subplot error (as a completely randomised design): F = {w['F']:.1f} on ({w['df1']}, {w['df2']}) df, p = {w['p']:.2g}")
print(f"temperature tested against the whole-plot error (correct):                        F = {r_['F']:.1f} on ({r_['df1']}, {r_['df2']}) df, p = {r_['p']:.3f}")
print(f"recipe (subplot factor, correctly against subplot error): F = {sp['tests']['subplot factor']['F']:.1f}, p = {sp['tests']['subplot factor']['p']:.4f}")"""),
    md(r"""
Ignoring the split-plot structure tests temperature against the small subplot error with many degrees of
freedom, and the p-value drops from marginal to vanishing. The temperature effect was estimated from nine
oven runs, not thirty-six cakes; the cakes within a run are not independent replicates of the temperature.
This error is common because the wrong analysis is the default in most software and gives the more
exciting answer.

## Simulating the two analyses under the null
"""),
    code(r"""rej_right = rej_wrong = 0
for k in range(500):
    g = R(k); rows = []
    for rep in range(3):
        for t in range(3):
            wp = g.normal(0, 2.5)
            for rc in range(4):
                rows.append((rep, t, rc, 70 + wp + g.normal(0, 0.8)))       # temperature has NO effect
    d = np.array(rows)
    s = bl.split_plot_anova(d[:, 3], d[:, 0], d[:, 1], d[:, 2])
    rej_right += s["tests"]["whole-plot factor"]["p"] < 0.05; rej_wrong += s["wrong_whole_plot_test"]["p"] < 0.05
print(f"no temperature effect: correct test rejects {rej_right / 500:.0%}, wrong test rejects {rej_wrong / 500:.0%}")"""),
    md(r"""
With a whole-plot variance three times the subplot variance and no temperature effect, the wrong test
rejects most of the time. The right test holds 5 %. A split-plot structure is never a detail of the
analysis; it is the design, and it decides what the data can show.

## Precision for the two kinds of factor
"""),
    code(r"""ss = {nm: (df, s_) for nm, df, s_ in sp["rows"]}
ms_wp, ms_sp = ss["whole-plot error"][1] / ss["whole-plot error"][0], ss["subplot error"][1] / ss["subplot error"][0]
print(f"se of a temperature mean difference (12 cakes each, but 3 oven runs each): sqrt(2 MS_wp / 12) = {np.sqrt(2 * ms_wp / 12):.2f}")
print(f"se of a recipe mean difference (9 cakes each, within runs):                sqrt(2 MS_sp / 9)  = {np.sqrt(2 * ms_sp / 9):.2f}")
print("the subplot factor and the interaction are estimated far more precisely than the whole-plot factor: put the factor you most need to learn about in the subplots")"""),
    md(r"""
The split plot is not only a restriction to live with; it is a design choice. The factor assigned to the
subplots - and its interaction with the whole-plot factor - is compared within oven runs and estimated
precisely; the whole-plot factor is compared between runs and estimated roughly. When one factor is hard
to change *and* already well understood, the split plot costs nothing; when the hard-to-change factor is
the one of interest, more whole plots (more oven runs) are the only remedy.
"""),
]

NOTEBOOKS["15_mixture_experiments"] = [
    md(r"""
# 15 · Mixture experiments

When the factors are the proportions of ingredients, they sum to one and cannot be varied independently:
the design region is a simplex, the model has no intercept, and "the effect of resin" has no meaning on its
own. This notebook builds simplex-lattice and simplex-centroid designs, fits Scheffé polynomials, handles
lower and upper bounds with extreme vertices and pseudo-components, reads Cox-direction trace plots, and
analyses the coating data - including its blend that does not add up.
"""),
    setup_cell(["from engdoe import mixture as mx, linmod, datasets"]),
    md("## Designs on the simplex"),
    code(r"""fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, (nm, X) in zip(ax, (("{3, 2} simplex lattice", mx.simplex_lattice(3, 2)), ("simplex centroid", mx.simplex_centroid(3)), ("augmented {3, 2}", mx.augmented(3)))):
    xy = mx.ternary_xy(X); tri = mx.ternary_xy(np.eye(3)); a.plot(*tri[[0, 1, 2, 0]].T, "k-", lw=0.8); a.scatter(*xy.T, s=40); a.set_title(f"{nm}: {len(X)} points"); a.set_aspect("equal"); a.axis("off")
plt.show()
print("{3, 2} lattice points:"); print(mx.simplex_lattice(3, 2))"""),
    md(r"""
A {q, m} simplex lattice takes all proportions on the grid 0, 1/m, ..., 1 that sum to one - the vertices
(pure components), edge midpoints (binary blends) and so on; the centroid design adds the centre of every
face; the augmented design adds interior points so that the model can be checked inside the region, where
the blends of interest usually are.

## Scheffé polynomials: a model without an intercept
"""),
    code(r"""X = mx.augmented(3); g = R(0)
y = 40 * X[:, 0] + 15 * X[:, 1] + 55 * X[:, 2] + 30 * X[:, 0] * X[:, 1] - 20 * X[:, 1] * X[:, 2] + g.normal(0, 1, len(X))
r = mx.fit(X, y, "quadratic", ["resin", "solvent", "pigment"])
table([(n, b, se, p) for n, b, se, p in zip(r["names"], r["coef"], r["se"], r["p"])], ["term", "coefficient", "se", "p"], "%.2f")
print(linmod.anova_table(r["anova"]))
print("\nlinear coefficients are the responses of the pure components; a positive binary coefficient means synergy (the blend exceeds the straight line between the pure responses)")"""),
    md(r"""
Because x₁ + x₂ + x₃ = 1, an intercept would be collinear with the linear terms; Scheffé's model drops it
and the linear coefficients become the pure-component responses. The quadratic terms measure departures
from linear blending: resin and solvent blend synergistically (+30), solvent and pigment antagonistically
(−20). The lack-of-fit test, from the replicated-free design, needs replicated points to be meaningful -
a mixture design should include some.

## Response surface on the triangle and Cox traces
"""),
    code(r"""grid = mx.simplex_grid(50); pred = mx.predict(r, grid)["mean"]; xy = mx.ternary_xy(grid)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].tricontourf(xy[:, 0], xy[:, 1], pred, 15); tri = mx.ternary_xy(np.eye(3)); ax[0].plot(*tri[[0, 1, 2, 0]].T, "k-"); ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].set_title("predicted hardness over the simplex")
ct = mx.cox_trace(r)
for i, nm in enumerate(["resin", "solvent", "pigment"]): ax[1].plot(ct[i]["deviation"], ct[i]["predicted"], label=nm)
ax[1].set_xlabel("deviation of the component from the centroid blend"); ax[1].set_ylabel("predicted"); ax[1].legend(); ax[1].set_title("Cox traces"); plt.show()"""),
    md(r"""
A Cox trace moves one component away from a reference blend while keeping the others in their original
ratio - the mixture version of "the effect of x". Pigment raises hardness steeply; solvent lowers it; resin
is nearly flat near the centroid because its synergy with solvent and the loss of pigment cancel. The
contour plot on the triangle is the full picture, but the traces are what a formulator reads.

## Bounds: extreme vertices and pseudo-components
"""),
    code(r"""lower, upper = [0.3, 0.1, 0.05], [0.7, 0.5, 0.3]
V = mx.extreme_vertices(lower, upper); print("extreme vertices of the feasible region:"); print(V)
pc = mx.pseudo_components(V, lower); print("\nin pseudo-components (lower bounds subtracted and rescaled):"); print(np.round(pc, 3))
fig, ax = plt.subplots(figsize=(4.5, 4)); tri = mx.ternary_xy(np.eye(3)); ax.plot(*tri[[0, 1, 2, 0]].T, "k-", lw=0.8); hull = V[np.argsort(np.arctan2(*(mx.ternary_xy(V) - mx.ternary_xy(V).mean(0)).T[::-1]))]; ax.fill(*mx.ternary_xy(hull).T, alpha=0.3); ax.scatter(*mx.ternary_xy(V).T, s=30); ax.set_aspect("equal"); ax.axis("off"); ax.set_title("feasible region inside the simplex"); plt.show()"""),
    md(r"""
Lower and upper bounds cut the simplex into a polygon whose vertices are the natural design points
(McLean and Anderson's extreme vertices), with edge and face centroids added for interior coverage.
Pseudo-components rescale the region so that lower bounds become zero; when only lower bounds bind, the
region is again a simplex and the standard designs apply to it.

## The coating data
"""),
    code(r"""cm = pd.read_csv(datasets.path("coating_mixture.csv"), comment="#")
sums = cm[["resin", "solvent", "pigment"]].sum(axis=1); print("blend proportion sums:", sums.round(3).tolist())
bad = cm[np.abs(sums - 1) > 0.01]; print("blend not summing to 1:", bad.blend.tolist(), "- the file documents a weighing slip; proportions renormalised for the analysis")
Xc = cm[["resin", "solvent", "pigment"]].to_numpy(); Xc = Xc / Xc.sum(axis=1, keepdims=True)
rc = mx.fit(Xc, cm.hardness.to_numpy(), "quadratic", ["resin", "solvent", "pigment"])
table([(n, b, se, p) for n, b, se, p in zip(rc["names"], rc["coef"], rc["se"], rc["p"])], ["term", "coefficient", "se", "p"], "%.1f")
print("generator: 40, 15, 55; 30 (resin x solvent), 0, -20 (solvent x pigment) - the pure-component coefficients are extrapolations far outside the bounded region and have large standard errors")"""),
    md(r"""
A mixture whose proportions do not add to one is either a recording error or a hidden fourth component; it
cannot be analysed as it stands, and the choice (renormalise, or treat the missing 2 % as a component) must
be stated. The fitted coefficients for the pure components have large standard errors because no blend
comes near a pure component inside the bounds: the model is good where the data are and the "effect of
pure pigment" is an extrapolation. Report predictions inside the region, not the coefficients.
"""),
]

NOTEBOOKS["16_robust_parameter_design"] = [
    md(r"""
# 16 · Robust parameter design

A product should perform well not only on average but despite the things nobody controls - ambient
humidity, material lots, user habits. Taguchi's insight was to vary those noise factors deliberately in
the experiment and choose control settings at which the response is insensitive to them. This notebook
runs a crossed inner × outer array, computes Taguchi's signal-to-noise ratios, then shows the response-model
alternative that explains *why* a setting is robust - through control × noise interactions - and estimates
the transmitted variance directly.
"""),
    setup_cell(["from engdoe import robustdesign as rd, factorial as fa, linmod, datasets"]),
    md("## The crossed array"),
    code(r"""rt = pd.read_csv(datasets.path("robust_taguchi.csv"), comment="#")
Y = rt.pivot(index="inner_run", columns="outer_run", values="deviation").to_numpy()
inner = rt.groupby("inner_run")[["x1", "x2", "x3"]].first().to_numpy()
print("inner array (2^3 on control factors), each row run at the 4 outer-array noise settings:"); print(np.column_stack([inner, Y.round(1)]))
ia = rd.inner_outer_analysis(inner, Y, "nominal")
table([(i + 1, *inner[i], m, s, sn) for i, (m, s, sn) in enumerate(zip(ia["summary"]["mean"], ia["summary"]["sd"], ia["summary"]["sn"]))], ["inner run", "x1", "x2", "x3", "mean", "sd over noise", "SN (nominal, dB)"], "%.2f")"""),
    md(r"""
Each control setting is run under every combination of the noise factors, and the four responses are
summarised: their mean (the location) and their spread (the sensitivity to noise). Taguchi combines them
into a signal-to-noise ratio - for a nominal-the-best characteristic, 10 log(ȳ²/s²) - and picks the control
settings that maximise it.

## Effects on the mean and on the spread
"""),
    code(r"""table([("x" + str(j + 1), ia["effects"]["mean"][j], ia["effects"]["sd"][j], ia["effects"]["log_sd"][j], ia["effects"]["sn"][j]) for j in range(3)], ["control factor", "effect on mean", "effect on sd", "effect on log sd", "effect on SN"], "%.3f")
print("x1 shifts the mean and changes the spread; x3 changes the spread without moving the mean (a dispersion factor); x2 moves the mean only (an adjustment factor)")"""),
    md(r"""
Analysing the mean and the log standard deviation separately (Box's suggestion) is cleaner than the SN
ratio, which mixes them: x3 is a pure dispersion factor - set it to the level that minimises the spread -
and x2 is a pure adjustment factor, free to bring the mean onto target afterwards. x1 affects both and is
the design compromise. The SN ratio reaches the same conclusion but hides the reasoning.

## The response model: why x3 reduces the spread
"""),
    code(r"""rm = rd.response_model(rt[["x1", "x2", "x3"]].to_numpy(), rt[["z1", "z2"]].to_numpy(), rt.deviation.to_numpy())
table([(n, b, p) for n, b, p in zip(rm["names"], rm["coef"], rm["p"]) if abs(b) > 0.3 or n == "I"], ["term", "coefficient", "p"], "%.3f")
print("generator: x1 3, x2 1, z1 2, z2 -1.5, x1z1 2.5, x3z2 -1.8")
for setting in ([-1, 0, -1], [1, 0, 1], [-1, 0, 1], [1, 0, -1]):
    tv = rd.transmitted_variance(rm, setting, sigma_noise=1.0)
    print(f"x = {setting}: slope of y in z1 = {tv['noise_slopes'][0]:6.2f}, in z2 = {tv['noise_slopes'][1]:6.2f}; transmitted variance {tv['variance']:.2f}")"""),
    md(r"""
Fitting one model to all 32 runs with control × noise interactions shows the mechanism: the slope of the
response in z₁ is 2 + 2.5x₁ and in z₂ is −1.5 − 1.8x₃. Setting x₁ = −1 nearly cancels the humidity
sensitivity, x₃ = −1 nearly cancels the lot sensitivity, and the transmitted variance σ²_y = Σ(slope_j
σ_zj)² + σ² is minimised there. The response model uses every observation, gives standard errors, and
extends to noise factors with any distribution.

## The combined array: fewer runs for the same information
"""),
    code(r"""from engdoe import fractional as fr
d = fr.search_generators(5, 1)[0]; print("a 2^(5-1) resolution V design in the 5 factors (3 control + 2 noise) estimates all 2fi, including every control x noise interaction, in 16 runs instead of 32:", d["generators"])
d16 = fr.design(5, 1, d["generators"]); Xc16 = d16["X"][:, :3].astype(float); Xn16 = d16["X"][:, 3:].astype(float)
g = R(0); y16 = 50 + 3 * Xc16[:, 0] + Xc16[:, 1] + 2 * Xn16[:, 0] - 1.5 * Xn16[:, 1] + 2.5 * Xc16[:, 0] * Xn16[:, 0] - 1.8 * Xc16[:, 2] * Xn16[:, 1] + g.normal(0, 0.7, 16)
r16 = rd.response_model(Xc16, Xn16, y16); cf = dict(zip(r16["names"], r16["coef"]))
print(f"from 16 runs: x1z1 = {cf['x1z1']:.2f}, x3z2 = {cf['x3z2']:.2f} (true 2.5, -1.8)")"""),
    md(r"""
The crossed array spends 32 runs to estimate control × noise interactions that a 16-run resolution V
fraction of the combined factors estimates just as well. Treating noise factors as ordinary factors in a
single design - the combined array - is both cheaper and more informative, and the robustness analysis is
then the ordinary analysis of a fractional factorial with the transmitted variance computed at the end.

## Propagation of error: robustness without an experiment
"""),
    code(r"""f = lambda x: x[0] * x[1] ** 2 / (1 + x[2])          # a known transfer function
for x in ([1.0, 2.0, 0.5], [1.0, 1.0, 2.0]):
    pe = rd.propagation_of_error(f, x, [0.05, 0.05, 0.05])
    print(f"at {x}: mean {pe['mean']:.3f}, transmitted sd {np.sqrt(pe['variance']):.4f}, gradient {pe['gradient'].round(3)}")"""),
    md(r"""
When the transfer function is known, the transmitted variance follows from its gradient and the input
variances without any experiment - the delta method of error propagation. Robust design is then the choice
of nominal settings where the gradient is small; the experiment is needed only when the function is not
known, which is the usual case.
"""),
]

NOTEBOOKS["17_power_and_sample_size"] = [
    md(r"""
# 17 · Power, replicates and sample size

How many runs are enough? The answer depends on the smallest effect worth detecting, the noise, and the
risk one accepts of missing it. This notebook computes the power of a factorial effect test from the
noncentral t distribution, the power of the ANOVA F test from the noncentral F, the replicates needed for
a target power, and the operating-characteristic curves of the textbooks - and checks the formulas by
simulation.
"""),
    setup_cell(["from engdoe import power, factorial as fa, anova as an, special as sf"]),
    md("## Power of a factorial effect"),
    code(r"""rows = []
for reps in (1, 2, 3, 4):
    for delta in (0.5, 1.0, 2.0):
        if reps == 1:
            rows.append((reps, delta, np.nan, "no error df: Lenth or pooling"))
        else:
            rows.append((reps, delta, power.effect_power(delta, 1.0, 8, reps), ""))
table(rows, ["replicates of a 2^3", "effect / sigma", "power (alpha 0.05)", "note"], "%.3f")
print("an effect estimate has variance 4 sigma^2 / N; with N = 16 the se is sigma/2, so an effect of one sigma is 2 se")"""),
    md(r"""
With 16 runs the standard error of an effect is half the noise SD, so an effect equal to the noise SD is a
2-standard-error effect: power only about 40 % once the t critical value on 8 df is accounted for. Doubling the effect size quadruples the noncentrality and
power approaches one; doubling the replicates helps less, because the standard error falls only with the
square root of N. The arithmetic is the same for every two-level design: power depends on N and δ/σ, not
on the number of factors.

## Checking the formula by simulation
"""),
    code(r"""delta, reps = 1.0, 2
hits = 0
for k in range(2000):
    g = R(k); X = fa.full_factorial(3); Y = np.column_stack([delta / 2 * X[:, 0] + g.normal(0, 1, 8) for _ in range(reps)])
    re = fa.replicated_effects(X, Y); hits += re["p"][1] < 0.05
print(f"simulated power {hits / 2000:.3f}; formula {power.effect_power(delta, 1.0, 8, reps):.3f}")"""),
    md(r"""
The noncentral t formula and the simulation agree. The simulation is the honest check of any power
calculation: generate data under the alternative, analyse as planned, count rejections.

## Replicates and detectable effects
"""),
    code(r"""for target in (0.8, 0.9):
    print(f"replicates of a 2^3 for {target:.0%} power to detect an effect of 1 sigma: {power.replicates_for_power(1.0, 1.0, 8, target)};  of 0.75 sigma: {power.replicates_for_power(0.75, 1.0, 8, target)}")
for reps in (2, 3, 5):
    print(f"with {reps} replicates ({8 * reps} runs) the smallest effect detectable at 90 % power is {power.detectable_effect(1.0, 8, reps):.2f} sigma")"""),
    md(r"""
Turned around, the same formula says what an experiment of a given size *can* find. A 16-run experiment
detects effects of about 1.9σ with 90 % power, a 40-run experiment about 1σ; to halve the detectable
effect needs four times the runs. Deciding the
smallest effect worth finding before the experiment - and being honest about σ - is the single most
useful planning calculation.

## ANOVA power and the OC curve
"""),
    code(r"""a_, sigma = 4, 25.0
effect_ss = np.sum((np.array([-30, -10, 10, 30.0])) ** 2)
rows = [(n, power.anova_power(a_, n, effect_ss, sigma)) for n in (2, 3, 4, 5, 6)]
table(rows, ["n per group", "power to detect means (-30, -10, 10, 30) with sigma 25"], "%.3f")
print("n for 90 % power:", power.anova_sample_size(a_, effect_ss, sigma))
phis = np.linspace(0.2, 3, 30)
fig, ax = plt.subplots(figsize=(6, 3.5))
for n in (2, 3, 5, 10): ax.plot(phis, power.oc_curve(a_, n, phis), label=f"n = {n}")
ax.set_xlabel("Phi = sqrt(n sum tau^2 / (a sigma^2))"); ax.set_ylabel("beta = P(fail to reject)"); ax.legend(); ax.set_title("operating characteristic curves, a = 4"); plt.show()"""),
    md(r"""
For the ANOVA F test the noncentrality λ = nΣτ²/σ² collects the treatment differences; the OC curves of the
textbooks plot β against Φ = √(λ/a) for each n. Four groups with means 60 units apart and σ = 25 need five
observations per group for 90 % power. The same curves answer the inverse question - what difference an
experiment of a given size would miss - and are read before, not after, the experiment.

## Power when the error is estimated from few degrees of freedom
"""),
    code(r"""rows = [(df, power.effect_power(1.5, 1.0, 8, 2, df=df)) for df in (2, 4, 8, 16, 100)]
table(rows, ["error degrees of freedom", "power for an effect of 1.5 sigma (N = 16)"], "%.3f")"""),
    md(r"""
With the same number of runs, power also depends on how well σ is known: an error estimate on two degrees
of freedom makes the t critical value large and costs a third of the power that a well-estimated σ would
give. Centre runs and replication buy degrees of freedom; pooling high-order interactions buys them on an
assumption.
"""),
]

NOTEBOOKS["18_space_filling_designs_for_computer_experiments"] = [
    md(r"""
# 18 · Space-filling designs for computer experiments

A simulation has no noise: running the same input twice gives the same output, so replication, centre
points and blocking are pointless, and the aim becomes covering the input space so that a flexible
surrogate can be fitted to it. This notebook builds Latin hypercubes and improves them by the maximin
criterion, generates Sobol and Halton sequences, measures how well each fills the space, fits a surrogate
to the five-input simulator, and finds which inputs matter.
"""),
    setup_cell(["from engdoe import spacefilling as sf, models, datasets, linmod, rsm, factorial as fa"]),
    md("## Four ways to place 30 points in the unit square"),
    code(r"""g = R(0); n = 30
designs = {"uniform random": g.random((n, 2)), "Latin hypercube": sf.latin_hypercube(n, 2, R(1)), "maximin LHS": sf.maximin_lhs(n, 2, R(2), 3000), "Sobol": sf.sobol(n, 2), "Halton": sf.halton(n, 2)}
fig, ax = plt.subplots(1, 5, figsize=(15, 3.2))
for a, (nm, X) in zip(ax, designs.items()):
    a.scatter(*X.T, s=12); a.set_title(nm, fontsize=9); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
plt.show()
table([(nm, sf.min_distance(X), sf.l2_star_discrepancy(X), sf.max_correlation(X)) for nm, X in designs.items()], ["design", "min pairwise distance", "L2-star discrepancy", "max |column correlation|"], "%.4f")"""),
    md(r"""
Random points cluster and leave holes; a Latin hypercube guarantees one point per stratum in every
coordinate (perfect one-dimensional coverage) but can still cluster in two; the maximin exchange spreads
the points; the quasi-random sequences fill the square progressively and have the lowest discrepancy.
Minimum distance, discrepancy and column correlation measure different things, and a good design scores
well on all of them.

## Why Latin hypercubes: projections
"""),
    code(r"""X = sf.maximin_lhs(12, 4, R(3), 2000); X22 = (fa.full_factorial(4) + 1) / 2 * 0.98 + 0.01
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
ax[0].scatter(X[:, 0], X[:, 1], s=20); ax[0].set_title("LHS: 12 distinct values of x1 and of x2"); ax[1].scatter(X22[:, 0], X22[:, 1], s=20); ax[1].set_title("2^4 factorial projected: 2 values each, 4 points on top of each other")
for a in ax: a.set_aspect("equal")
plt.show()
print("if only x1 matters, the LHS has 12 distinct levels of it; the factorial has 2 - space-filling designs are built for the case where you do not know which inputs matter")"""),
    md(r"""
A simulator with ten inputs usually depends strongly on two or three; a design that projects onto every
subset of inputs with distinct points keeps its information whichever inputs those turn out to be. Two-level
factorials project onto repeated points (wasted runs in a deterministic simulation); Latin hypercubes
project onto n distinct values along every axis by construction, and maximin spreading extends that to
pairs.

## Sobol and Halton: progressive filling
"""),
    code(r"""S = sf.sobol(256, 2)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
for a, m in zip(ax, (16, 64, 256)):
    a.scatter(*S[:m].T, s=6); a.set_title(f"first {m} Sobol points"); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
plt.show()
rows = [(m, sf.l2_star_discrepancy(S[:m]), sf.l2_star_discrepancy(R(4).random((m, 2))), sf.l2_star_discrepancy(sf.latin_hypercube(m, 2, R(5)))) for m in (16, 64, 256)]
table(rows, ["n", "Sobol discrepancy", "random", "LHS"], "%.4f")"""),
    md(r"""
A quasi-random sequence can be extended: the first 16 points are a reasonable design, the first 64 a
better one, and the earlier runs are never wasted. Its discrepancy falls roughly like (log n)^k / n against
1/√n for random points. For an experiment whose budget may grow, that is the property to have; for a
fixed budget a maximin LHS is usually at least as good.

## The simulator: a surrogate and the active inputs
"""),
    code(r"""sim = pd.read_csv(datasets.path("simulator_lhs.csv"), comment="#"); X5 = sim[["x1", "x2", "x3", "x4", "x5"]].to_numpy(); y5 = sim.y.to_numpy()
terms = linmod.polynomial_terms(5, 2)
r = linmod.fit(linmod.polynomial_matrix(X5, terms), y5, [linmod.term_name(t, ["x1", "x2", "x3", "x4", "x5"]) for t in terms])
big = [(n, b, p) for n, b, p in zip(r["names"], r["coef"], r["p"]) if p < 0.05]
table(big, ["term", "coefficient", "p"], "%.3f")
print(f"\nquadratic surrogate on 30 LHS runs: R2 = {r['r2']:.4f}; terms involving x5 (inert by construction): all non-significant")
lo = sum((y5[i] - linmod.polynomial_matrix(X5[i:i + 1], terms) @ linmod.fit(np.delete(linmod.polynomial_matrix(X5, terms), i, 0), np.delete(y5, i))["coef"])[0] ** 2 for i in range(30))
print(f"leave-one-out RMSE of the surrogate: {np.sqrt(lo / 30):.3f} (the response ranges over {y5.min():.1f} to {y5.max():.1f})")"""),
    md(r"""
Thirty space-filling runs and a quadratic surrogate identify the active inputs (x₁, x₂ through their
product, x₃ through its square, x₄ linearly) and the inert one, but predict held-out runs only to about
a fifth of the range: a quadratic cannot follow the sine ridge in x₁x₂. For a deterministic simulator the
surrogate's error is approximation error, not noise, and leave-one-out is the right measure. A more
flexible surrogate - a Gaussian process, the subject of the companion Bayesian-optimisation course - does
far better, and it starts from exactly this design.
"""),
]

NOTEBOOKS["19_project_optimising_a_process_on_a_budget"] = [
    md(r"""
# 19 · Project: optimising a reactor on a budget of 40 runs

The task: a four-factor batch reactor (temperature, time, catalyst loading, stirring) with a yield that
costs about one run-day to measure. Forty runs are available. Find the settings that maximise yield,
with a defensible estimate of the yield there and of how confident one should be. The reactor is a
simulator with noise (`models.reactor_yield`), so the student's answer can be checked against the truth -
once, at the end.

The sequence is the course: screen (notebooks 01-05), test for curvature (06), climb (06), model the
region of the optimum with a second-order design (07-09), and report with the uncertainty the data
support (17).
"""),
    setup_cell(["from engdoe import factorial as fa, fractional as fr, sequential as sq, rsm, linmod, analysis, models"]),
    md("## 1. The budget and the plan"),
    code(r"""BUDGET = 40
bounds = [(140, 200), (30, 90), (0.5, 2.5), (100, 400)]                     # natural units
names = ["temperature", "time", "catalyst", "stirring"]
lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
center, half = (lo + hi) / 2, (hi - lo) / 4                                   # the first design covers the middle half of each range
to_natural = lambda xc, c=center, h=half: c + h * np.asarray(xc)
rng = R(2026); runs_used = 0
def run(xc_rows, tag):
    global runs_used
    y = np.array([models.reactor_yield((to_natural(x) - (lo + hi) / 2) / ((hi - lo) / 2), rng) for x in xc_rows])   # the simulator takes coded (-1..1 over the full range)
    runs_used += len(y); print(f"[{tag}] {len(y)} runs, {runs_used}/{BUDGET} used"); return y
print("plan: 2^(4-1) + 3 centre runs (11) -> climb (about 8) -> CCD around the best point (about 20)")"""),
    md(r"""
A written plan with a run budget per stage is the first deliverable. Half the budget is reserved for the
final second-order design, because that is where precision matters; the screen is as small as resolution
IV allows; the climb is open-ended but capped.

## 2. Screening: a resolution IV half fraction with centre runs
"""),
    code(r"""d = fr.design(4, 1, ["D=ABC"]); X1 = np.vstack([d["X"], np.zeros((3, 4))]).astype(float)
y1 = run(X1, "screen")
yf, yc = y1[:8], y1[8:]
e = fa.effects(X1[:8], yf, 1); L = fa.lenth(fa.effects(X1[:8], yf)["effects"][1:7], fa.effects(X1[:8], yf)["names"][1:7])
table([(n, v, t) for n, v, t in zip(L["names"], fa.effects(X1[:8], yf)["effects"][1:7], L["t"])], ["effect (aliases: AB=CD, AC=BD, AD=BC)", "estimate", "Lenth t"], "%.2f")
cv = fa.curvature_test(X1[:8], yf, yc); print(f"\ncurvature: factorial mean {yf.mean():.1f}, centre mean {yc.mean():.1f}, F = {cv['F']:.1f}, p = {cv['p']:.3f}")
r1 = linmod.fit(np.column_stack([np.ones(8), X1[:8]]), yf); print("first-order coefficients (coded):", dict(zip(names, r1["coef"][1:].round(2))))"""),
    md(r"""
Temperature dominates, time and catalyst matter, stirring barely; one interaction contrast is large
(AC = BD in this fraction, and heredity says AC). The centre runs sit below the factorial mean - curvature
is already present, mostly in time - so the climb should be short and the second-order stage comes soon.

## 3. A short climb
"""),
    code(r"""coef = r1["coef"][1:]
path = sq.steepest_ascent_path(coef, step=1.0, n_steps=6)
ys = []
for i, p in enumerate(path[1:], 1):
    if np.any(to_natural(p) < lo) or np.any(to_natural(p) > hi):
        print(f"step {i} would leave the factor ranges ({dict(zip(names, to_natural(p).round(0)))}): the climb stops at the boundary"); break
    yp = run(p[None, :], f"climb step {i}"); ys.append(yp[0])
    if i >= 2 and ys[-1] < ys[-2]: break
best_step = int(np.argmax(ys)) + 1; best_coded = path[best_step]
print("responses along the path:", np.round(ys, 1).tolist(), f"-> best at step {best_step}: coded {best_coded.round(2)}, natural {to_natural(best_coded).round(1)}")"""),
    md(r"""
The climb gains a few yield points and stops when the response turns down. With curvature in time already
visible, a long climb would have overshot; the stopping point is only approximate, which is why the next
design is centred there with a generous half-width.

## 4. A central composite design around the best point
"""),
    code(r"""center2 = to_natural(best_coded); remaining = BUDGET - runs_used
ccd = rsm.central_composite(3, "rotatable", n_center=min(6, remaining - 14))
half2 = half * 0.8
center2 = np.clip(center2, lo + half2 * ccd["alpha"], hi - half2 * ccd["alpha"])            # shift the centre so that every axial run stays inside the factor ranges
to_nat2 = lambda xc3: center2 + half2 * np.r_[np.asarray(xc3), 0.0]      # stirring (inert in the screen) fixed at the current centre
print("second design centred at", dict(zip(names, center2.round(1))), "with half-widths", half2[:3].round(2))
print(f"stirring was inert: a CCD in the three active factors costs {ccd['n_factorial']} + {ccd['n_axial']} + {ccd['n_center']} = {len(ccd['X'])} runs against 16 + 8 + centre for four; remaining budget {remaining}")
Xc = ccd["X"]
y2 = np.array([models.reactor_yield((to_nat2(x) - (lo + hi) / 2) / ((hi - lo) / 2), rng) for x in Xc]); runs_used += len(y2); print(f"[rsm] {len(y2)} runs, {runs_used}/{BUDGET} used")
r2 = rsm.second_order_fit(Xc, y2, ["T", "t", "C"])
print(linmod.anova_table(r2["anova"]))
table([(n, b, p) for n, b, p in zip(r2["names"], r2["coef"], r2["p"]) if p < 0.1 or n == "I"], ["term (p < 0.1)", "coefficient", "p"], "%.3f")"""),
    md(r"""
Dropping the inert factor is the screen's payoff: a three-factor CCD (8 + 6 + 6 = 20 runs) estimates the
ten-term second-order model with ten residual degrees of freedom and a lack-of-fit test from the centre
runs, where a four-factor CCD would have needed 30 runs for fifteen terms. The pure quadratic in time and
the temperature × catalyst interaction are the structure the screen hinted at.

## 5. Where is the optimum, and how sure are we?
"""),
    code(r"""ca = rsm.canonical_analysis(r2)
print(f"stationary point (coded, second design): {ca['stationary_point'].round(2)}, distance {ca['distance']:.2f}; eigenvalues {ca['eigenvalues'].round(2)} -> {ca['nature']}")
rr = rsm.ridge_analysis(r2, [0.5, 1.0, 1.5, ccd["alpha"]], maximize=True)
table([(R_, *to_nat2(x).round(1)[:3], y_) for R_, x, y_ in zip(rr["radius"], rr["x"], rr["predicted"])], ["radius", *names[:3], "predicted yield"], "%.1f")
best_x = rr["x"][-1] if ca["nature"] != "maximum" or ca["distance"] > ccd["alpha"] else ca["stationary_point"]
pred = linmod.predict(r2, linmod.polynomial_matrix(best_x[None, :], r2["terms"]))
print(f"\nrecommended setting (natural units): {dict(zip(names, to_nat2(best_x).round(1)))}; predicted yield {pred['mean'][0]:.1f}, 95 % CI for the mean ({pred['ci'][0, 0]:.1f}, {pred['ci'][0, 1]:.1f})")"""),
    md(r"""
When the stationary point is a saddle or lies outside the design, ridge analysis gives the best point
within a chosen radius; when it is a maximum inside, it is the recommendation. Either way the prediction
carries a confidence interval, and the interval is wide where the design is thin. The recommendation is a
setting *and* an interval, not a number.

## 6. Checking against the truth (only now)
"""),
    code(r"""true_at = lambda x_nat: models.reactor_yield((np.asarray(x_nat) - (lo + hi) / 2) / ((hi - lo) / 2), None)
print(f"true (noise-free) yield at the recommended setting: {true_at(to_nat2(best_x)):.1f}")
xx = np.linspace(-1, 1, 21); grid = np.array([[a, b, c, d_] for a in xx for b in xx for c in xx for d_ in (-1, 1)])
true_grid = np.array([models.reactor_yield(x, None) for x in grid]); i = int(np.argmax(true_grid))
print(f"true maximum over the full factor ranges: {true_grid[i]:.1f} at {dict(zip(names, ((lo + hi) / 2 + (hi - lo) / 2 * grid[i]).round(0)))}")
at_edge = [n for n, v in zip(names[:3], best_x) if abs(v) > 0.9 * ccd["alpha"]]
print(f"runs used: {runs_used} of {BUDGET}; factors at the edge of the second design: {at_edge}")"""),
    md(r"""
The 40-run strategy finds a setting within a few yield points of the true optimum, which lies on the
boundary of the factor ranges in temperature and catalyst - a reminder that the design region, not only
the model, limits what can be found. Stirring, judged inert in the screen, is worth about one yield point
at its maximum: a small effect the 11-run screen could not resolve. The report should say what was found,
how close the model thinks it is, and which direction the next experiment should explore.

## 7. The report
"""),
    code(r"""print(f'''# Reactor yield optimisation: 40-run programme

Stage 1 - screen: 2^(4-1) resolution IV + 3 centre runs (11 runs). Active: temperature, time, catalyst, and the AC=BD interaction contrast (heredity -> temperature x catalyst). Stirring inert. Curvature detected (p = {cv['p']:.3f}).
Stage 2 - climb: {best_step} steps of steepest ascent along ({', '.join(f'{c:+.2f}' for c in coef)}); best yield {max(ys):.1f} at {dict(zip(names, to_natural(best_coded).round(0)))}.
Stage 3 - model: stirring fixed (inert); rotatable CCD in T, t, C ({len(Xc)} runs) centred there; second-order model, lack of fit p = {r2['anova']['lack_of_fit']['p']:.2f}; surface is a {ca['nature']}.
Recommendation: {dict(zip(names, to_nat2(best_x).round(0)))}; predicted yield {pred['mean'][0]:.1f} (95 % CI {pred['ci'][0, 0]:.1f}-{pred['ci'][0, 1]:.1f}).
Limits: factors at the edge of the final design: {at_edge}; the ranges themselves bound what was explored. Stirring can be set for convenience.
Runs: {runs_used} of {BUDGET}. All designs, data and analyses are in this notebook.''')"""),
    md(r"""
A report of an experimental programme states each stage's design and what it decided, the final
recommendation with its uncertainty, and the limits of the region explored - which is where the next
programme starts.
"""),
]
# =====================================================================================================
# Teaching layer
def _x(objectives, prereq, time, inside, exercises=(), implement=""):
    return dict(objectives=objectives, prereq=prereq, time=time, inside=inside, exercises=list(exercises), implement=implement)


EXTRAS["00_why_design_randomisation_and_replication"] = _x(
    ["explain by simulation why randomisation removes bias from unseen trends", "explain why replication is the only source of pure error", "show why one-factor-at-a-time experiments cannot estimate interactions", "describe a design as a matrix with properties fixed before data exist"],
    "basic statistics (means, standard deviations, t tests)", "60 min",
    [md("## Inside the algorithm: an effect as a contrast"), code(r"""X = fa.full_factorial(3); y = models.bhh_pilot_plant()["y"]
A_col = X[:, 0]; print("effect of A = mean(y | A = +1) - mean(y | A = -1) =", y[A_col == 1].mean() - y[A_col == -1].mean(), "= (A column . y) / 4 =", A_col @ y / 4)""")],
    ["Repeat the drift simulation with a drift that is quadratic (large in the middle of the day). Does randomisation still remove the bias? Does blocking into morning/afternoon help?",
     "For the reactor simulator, run a one-factor-at-a-time study from the base point (-1, 0, 0, 0) instead of the centre and compare the OFAT slope for A with the factorial main effect. Explain the difference with the AC interaction."],
    "**Implement it yourself:** write a function that returns the 2^k design in standard order using nested loops (no library), and check it equals fa.full_factorial(k) for k = 2..5.")

EXTRAS["01_two_level_factorials"] = _x(
    ["construct 2^k designs in standard order and compute effects by contrasts, Yates' algorithm and regression", "read interaction plots", "use replication to obtain standard errors", "detect a miscoded run from residuals"],
    "notebook 00", "75 min",
    [md("## Inside the algorithm: Yates in one loop"), code(r"""y = models.bhh_pilot_plant()["y"].copy(); n = len(y)
for _ in range(3): y = np.r_[y[0::2] + y[1::2], y[1::2] - y[0::2]]
print("Yates contrasts:", y.tolist(), " / 4 ->", (y / 4).round(2).tolist(), " (I, A, B, AB, C, AC, BC, ABC)")""")],
    ["Replicate the BHH 2^3 twice with simulated noise (sd 3) and compare the standard error of an effect with 2 sigma / sqrt(N). Then with sd 6.",
     "In the reactor data, fit the model with A, B, C and AC after correcting the miscoded run (reverse temperature for that run). How much do the effects and their standard errors change?"],
    "**Implement it yourself:** write replicated_effects() from scratch - pooled variance from the replicates, se of an effect = 2 sqrt(s^2 / N) - and reproduce the library's t statistics on the BHH data with 3 replicates.")

EXTRAS["02_unreplicated_designs_and_lenth"] = _x(
    ["draw and read half-normal and normal plots of effects", "compute Lenth's PSE, ME and SME and apply them", "measure the method's error rates by simulation", "compare with pooling high-order interactions"],
    "notebook 01", "60 min",
    [md("## Inside the algorithm: Lenth's PSE"), code(r"""c = np.abs(e["effects"][1:]); s0 = 1.5 * np.median(c); pse = 1.5 * np.median(c[c < 2.5 * s0])
print(f"s0 = {s0:.3f}, PSE = {pse:.3f}; library PSE {L['pse']:.3f}")""")],
    ["Apply Lenth's method to the 8 effects of the BHH pilot plant. Which effects are active? Why is the method weaker with only 7 effects?",
     "Simulate 2^4 experiments where 8 of 15 effects are active and check whether Lenth's PSE is inflated and the power falls (effect sparsity violated)."],
    "**Implement it yourself:** write the half-normal plot from scratch (sorted |effects| against Phi^-1(0.5 + 0.5 (i - 0.5)/m)) and add a line through the origin fitted to the smallest 60 % of effects; read off the active ones.")

EXTRAS["03_blocking_and_confounding"] = _x(
    ["assign a 2^k to blocks by confounding chosen interactions", "compute generalised interactions for multi-block schemes", "analyse randomised complete block designs", "construct Latin, Graeco-Latin and balanced incomplete block designs"],
    "notebook 01", "60 min",
    [md("## Inside the algorithm: block assignment by a sign"), code(r"""X = fa.full_factorial(3); abc = np.prod(X, axis=1)
print("ABC column:", abc.tolist(), "-> block 1 = runs with ABC = -1:", np.flatnonzero(abc < 0).tolist(), "; library:", fa.block_by_confounding(3, ["ABC"]).tolist())""")],
    ["Block a 2^4 in four blocks using ABC and BCD. Verify by computation that only ABC, BCD and AD are confounded with blocks (add block shifts and recompute effects).",
     "Simulate an RCBD with 5 blocks and 4 treatments where blocks do not differ at all. Compare the RCBD and completely-randomised F tests: what does blocking cost when it is not needed?"],
    "**Implement it yourself:** construct a 4 x 4 Latin square by cyclic shifts and verify the row/column property; then permute rows, columns and symbols at random and verify again.")

EXTRAS["04_regular_fractions_and_aliasing"] = _x(
    ["construct 2^(k-p) designs from generators and derive the defining relation", "read alias structures and resolution", "choose generators by minimum aberration", "use fold-over to de-alias effects"],
    "notebooks 01 and 03", "75 min",
    [md("## Inside the algorithm: multiplying words"), code(r"""def mult(a, b): return "".join(sorted(set(a) ^ set(b)))
print("A x ABCD =", mult("A", "ABCD"), "; AB x ABCD =", mult("AB", "ABCD"), "; ABCE x BCDF =", mult("ABCE", "BCDF"))""")],
    ["Construct the 2^(5-2) with D = AB, E = AC. Write its defining relation (three words) and the aliases of each main effect. Then find, by search, the best 2^(5-2) and compare.",
     "Take the 2^(7-4) and simulate a response with large A, B and AB effects. Analyse the 8 runs: which main effect appears falsely active, and why? Then fold over and reanalyse."],
    "**Implement it yourself:** write alias_structure() from scratch - multiply every effect by every word of the defining relation - and reproduce the library's aliases for the 2^(6-2).")

EXTRAS["05_screening_designs"] = _x(
    ["construct Plackett-Burman and definitive screening designs", "compare alias structures through the alias matrix", "screen a seven-factor process and decide the follow-up", "assess screening risk by simulation"],
    "notebook 04", "60 min",
    [md("## Inside the algorithm: the alias matrix"), code(r"""X1 = np.column_stack([np.ones(12), P]); X2 = I2
A_ = np.linalg.solve(X1.T @ X1, X1.T @ X2)
print("E[b_hat] = b + A b2: alias matrix shape", A_.shape, "; entries for the A main effect:", np.round(A_[1, :5], 3).tolist())""")],
    ["Build a DSD for 8 factors and verify numerically its three orthogonality properties. How many runs does it take compared with a 2^(8-4)?",
     "In the coating screen, fit main effects only and look at the residuals against each two-factor interaction column. Which interaction column explains the most residual variation?"],
    "**Implement it yourself:** build the Plackett-Burman 12-run design from its generating row by cyclic shifts plus a row of -1, and verify X'X = 12 I.")

EXTRAS["06_centre_points_and_steepest_ascent"] = _x(
    ["add centre points and test for curvature", "compute and follow the path of steepest ascent", "choose step sizes and stopping rules under noise", "recognise when to switch to a second-order design"],
    "notebooks 01-02", "60 min",
    [md("## Inside the algorithm: the curvature sum of squares"), code(r"""nf, nc = 4, 4; ss = nf * nc * (yf.mean() - yc.mean()) ** 2 / (nf + nc)
print(f"SS_curvature = {ss:.3f}; F = SS / s^2_pure = {ss / yc.var(ddof=1):.2f}; library F = {cv['F']:.2f}")""")],
    ["Replicate each point on the path of steepest ascent twice before deciding to stop. Does the climb reach a higher response, and how many runs does it cost?",
     "Start the climb from a corner of the region far from the optimum of hill_process and compare steps of 0.25, 0.5 and 1.0 coded units over 100 simulated climbs."],
    "**Implement it yourself:** write steepest_ascent_path() from the first-order coefficients and reproduce the library's path; then write the stopping rule 'two consecutive decreases' and compare with 'one decrease'.")

EXTRAS["07_central_composite_designs_and_the_second_order_model"] = _x(
    ["construct rotatable, face-centred and orthogonal CCDs", "fit the second-order model with lack-of-fit and pure-error ANOVA", "draw fitted surfaces and prediction-variance maps", "recognise maxima, minima and saddles"],
    "notebooks 01 and 06", "75 min",
    [md("## Inside the algorithm: the second-order model matrix"), code(r"""Xm = mc["X"]; M_ = np.column_stack([np.ones(len(Xm)), Xm[:, 0], Xm[:, 1], Xm[:, 0] * Xm[:, 1], Xm[:, 0] ** 2, Xm[:, 1] ** 2])
b_ = np.linalg.lstsq(M_, mc["y"], rcond=None)[0]; print("coefficients:", b_.round(4), " library:", r["coef"].round(4))""")],
    ["Fit the second-order model to Montgomery's CCD without the five centre runs. Which terms become inestimable or poorly estimated, and why?",
     "Build a face-centred CCD for the viscosity factors and compare its prediction variance at the axial points and at the corners with the rotatable design."],
    "**Implement it yourself:** write the lack-of-fit decomposition (pure error from replicated points, lack of fit = residual - pure error) and reproduce the library's F test for the chemical CCD.")

EXTRAS["08_box_behnken_and_design_comparison"] = _x(
    ["construct Box-Behnken designs and compare them with CCDs and 3^k factorials", "read variance dispersion graphs", "choose the number of centre runs", "augment a factorial into a second-order design"],
    "notebook 07", "60 min",
    [md("## Inside the algorithm: scaled prediction variance"), code(r"""X = rsm.box_behnken(3)["X"]; M_ = linmod.polynomial_matrix(X, terms); XtXi = np.linalg.inv(M_.T @ M_)
x0 = linmod.polynomial_matrix(np.array([[1.0, 1.0, 1.0]]), terms); print("N x'(X'X)^-1 x at a corner:", float((len(X) * x0 @ XtXi @ x0.T)[0, 0]), " library:", rsm.prediction_variance(X, terms, [[1.0, 1.0, 1.0]])[0])""")],
    ["Compute the D-efficiency per run of the Box-Behnken, CCD and 3^k designs for k = 4 and 5. How does the run count grow, and which design is cheapest per unit of information?",
     "For the Box-Behnken k = 3, compute the fourth moments sum x_i^4 and sum x_i^2 x_j^2 and show why it fails rotatability; then do the same for k = 4."],
    "**Implement it yourself:** write a variance dispersion graph from scratch (random directions on each sphere, prediction variance at each point) and reproduce the library's min/mean/max for the rotatable CCD.")

EXTRAS["09_canonical_and_ridge_analysis"] = _x(
    ["compute the stationary point and the canonical form of a quadratic surface", "classify the surface by eigenvalues", "perform ridge analysis when the stationary point is unusable", "quantify the uncertainty of the stationary point"],
    "notebook 07", "60 min",
    [md("## Inside the algorithm: the stationary point"), code(r"""b0_, b_, B_ = rsm.coefficient_matrices(r); xs = -0.5 * np.linalg.solve(B_, b_)
print("x_s =", xs.round(4), "; gradient there b + 2 B x_s =", (b_ + 2 * B_ @ xs).round(8))""")],
    ["For the viscosity surface, compute the predicted response along the eigenvector of the positive eigenvalue and along that of the most negative one, from -1.5 to 1.5. Plot both.",
     "Bootstrap the stationary point of the viscosity surface. How often is it classified as a saddle? What does that say about the recommendation?"],
    "**Implement it yourself:** write ridge analysis from the Lagrange condition x = -(B - mu I)^-1 b / 2 with mu found by bisection so that |x| = R, and reproduce the library's locus for the chemical surface.")

EXTRAS["10_optimal_designs_by_exchange"] = _x(
    ["compute D, A, I and G criteria for a design and model", "implement coordinate exchange", "recover classical designs as optimal ones", "construct designs for irregular regions and compare criteria"],
    "notebooks 07-08", "75 min",
    [md("## Inside the algorithm: one coordinate-exchange pass"), code(r"""g_ = R(7); X = g_.choice(np.linspace(-1, 1, 11), (9, 2)); v = optimal.d_criterion(X, t2)
for i in range(9):
    for j in range(2):
        for val in np.linspace(-1, 1, 11):
            old = X[i, j]; X[i, j] = val; nv = optimal.d_criterion(X, t2)
            if nv > v: v = nv
            else: X[i, j] = old
print("after one pass: log det", round(v, 3), "; points", sorted(set(map(tuple, np.round(X, 1)))))""")],
    ["Find the D-optimal 7-run design for the quadratic model in two factors and compare it with the 6-run saturated design plus one centre run.",
     "Construct a D-optimal 12-run design for a first-order model in four factors where one factor has three categorical levels (use three indicator columns as the model terms)."],
    "**Implement it yourself:** write the G-criterion (max prediction variance on a grid) and check that the 3^2 factorial, which is D-optimal, is also G-optimal for the quadratic model (the equivalence theorem).")

EXTRAS["11_augmenting_designs_and_sequential_assembly"] = _x(
    ["de-alias interactions by optimal augmentation with few runs", "grow a factorial into a CCD in a second block", "include block effects between stages", "know when augmentation is premature"],
    "notebooks 04, 07 and 10", "60 min",
    [md("## Inside the algorithm: estimability as rank"), code(r"""M16, n16 = fa.model_matrix(Xs, 2); cols_ = [n16.index(t) for t in ["I", "A", "D", "F", "AD"] + [a[1:] for a in d["aliases"]["AD"] if len(a) == 3]]
print("rank of the 16-run columns for {I, A, D, F, AD, aliases}:", np.linalg.matrix_rank(M16[:, cols_]), "of", len(cols_))""")],
    ["Augment the coating screen with 8 runs instead of 4 and compare the standard errors of the three competing interactions.",
     "Grow the 2^2 + centre into a CCD using a face-centred (alpha = 1) choice and compare the D-criterion with the D-optimal augmentation."],
    "**Implement it yourself:** write a fold-over on one factor and verify, via the correlation matrix of the combined design, that the factor and its interactions are de-aliased and the others are not.")

EXTRAS["12_random_and_mixed_effects_anova"] = _x(
    ["distinguish fixed and random factors by the question asked", "derive expected mean squares and estimate variance components", "choose the right denominator for each F test", "analyse nested designs"],
    "notebook 03", "60 min",
    [md("## Inside the algorithm: a variance component"), code(r"""ms_a, ms_e, n_ = rd["ms_treatment"], rd["ms_error"], 5
print(f"E[MS_A] = sigma^2 + n sigma_tau^2 -> sigma_tau^2 = (MS_A - MS_E)/n = ({ms_a:.2f} - {ms_e:.2f})/{n_} = {(ms_a - ms_e) / n_:.2f}")""")],
    ["Simulate a one-way random-effects experiment and compare the ANOVA (method-of-moments) variance component with REML (fit a mixed model in statsmodels or by maximising the REML likelihood). When do they differ?",
     "In the two-way mixed model, test B against error and against AB. Which is right under the restricted model, and what changes under the unrestricted one?"],
    "**Implement it yourself:** write the nested ANOVA from the definitions (SS_A from supplier means, SS_B(A) from batch means within suppliers) and reproduce the library's mean squares and variance components.")

EXTRAS["13_multiple_comparisons_and_contrasts"] = _x(
    ["apply Tukey, Dunnett, Fisher LSD and Bonferroni procedures", "measure family-wise error rates", "compute the studentized range distribution", "use planned contrasts"],
    "notebook 12", "60 min",
    [md("## Inside the algorithm: Tukey's HSD"), code(r"""q_ = sf.studentized_range_ppf(0.95, 4, 16); print(f"q = {q_:.3f}; HSD = q sqrt(MS_E / n) = {q_ * np.sqrt(333.7 / 5):.2f}")""")],
    ["Compute the protected LSD (pairwise t tests only when the overall F is significant) family-wise error rate by simulation for 4 and 8 groups.",
     "Test the orthogonal polynomial contrasts (linear, quadratic, cubic) for the plasma etching data and show that their sums of squares add to SS_treatment."],
    "**Implement it yourself:** compute Dunnett's critical value by Monte Carlo from the joint distribution of the k - 1 correlated t statistics and compare with the library's value and the table (2.59).")

EXTRAS["14_split_plot_designs"] = _x(
    ["recognise hard-to-change factors and the split-plot structure", "analyse a split plot with two error strata", "show the consequences of the wrong analysis", "decide which factor to assign to subplots"],
    "notebook 12", "60 min",
    [md("## Inside the algorithm: the whole-plot error"), code(r"""wp = oven.groupby(["replicate", "temperature"]).score.mean(); gm = oven.score.mean(); rep_m = oven.groupby("replicate").score.mean(); t_m = oven.groupby("temperature").score.mean()
ss_wp = 4 * sum((wp[(r_, t_)] - rep_m[r_] - t_m[t_] + gm) ** 2 for r_, t_ in wp.index)
print(f"SS whole-plot error (replicate x temperature, scaled by 4 cakes) = {ss_wp:.3f}; library {ss['whole-plot error'][1]:.3f}")""")],
    ["Reanalyse the oven data with a mixed model (random oven-run effect) and compare the F for temperature with the split-plot ANOVA.",
     "Simulate a split plot where the whole-plot variance is zero. How much power is lost by the correct analysis compared with the wrong one, and is the wrong one then acceptable?"],
    "**Implement it yourself:** write the split-plot ANOVA from the sums of squares of the cell means and reproduce the library table for the oven data.")

EXTRAS["15_mixture_experiments"] = _x(
    ["construct simplex-lattice, centroid and augmented designs", "fit and interpret Scheffé polynomials", "handle bounds with extreme vertices and pseudo-components", "read Cox-direction traces"],
    "notebook 07", "60 min",
    [md("## Inside the algorithm: a point along the Cox direction"), code(r"""ref = np.full(3, 1 / 3); dv = 0.2; x = ref.copy(); x[0] += dv; x[1:] = ref[1:] * (1 - x[0]) / (1 - ref[0])
print("resin +0.2 along the Cox direction:", x.round(3), " sum", x.sum())""")],
    ["Fit the special cubic model to the coating data. Is the three-way term needed (compare by F test)? What does it mean physically?",
     "Construct a D-optimal 10-blend design for the quadratic Scheffé model inside the coating bounds using the extreme vertices and centroids as candidates."],
    "**Implement it yourself:** write extreme_vertices() by enumerating the 2^(q-1) bound combinations with one free component, and reproduce the library's six vertices for the coating bounds.")

EXTRAS["16_robust_parameter_design"] = _x(
    ["run and analyse a crossed inner/outer array", "compute SN ratios and separate location from dispersion", "fit a response model with control x noise interactions", "estimate transmitted variance and choose robust settings"],
    "notebooks 01 and 04", "60 min",
    [md("## Inside the algorithm: the slope in a noise factor"), code(r"""cf_ = dict(zip(rm["names"], rm["coef"])); x1 = -1.0
print(f"dy/dz1 at x1 = {x1}: c_z1 + c_x1z1 x1 = {cf_['z1']:.2f} + {cf_['x1z1']:.2f} x ({x1}) = {cf_['z1'] + cf_['x1z1'] * x1:.2f}")""")],
    ["Find the control setting that minimises the transmitted variance subject to the mean being at least 52 (a grid search over the 8 inner-array points and the response model).",
     "Compare the SN-ratio ranking of the inner runs with the transmitted-variance ranking from the response model. Where do they disagree and why?"],
    "**Implement it yourself:** write the transmitted variance from the response model (sum over noise factors of (slope x sigma)^2 plus the residual variance) and reproduce the library for three control settings.")

EXTRAS["17_power_and_sample_size"] = _x(
    ["compute the power of a factorial effect test and of the ANOVA F test", "find replicates and sample sizes for a target power", "read operating characteristic curves", "check power calculations by simulation"],
    "notebooks 01 and 12", "45 min",
    [md("## Inside the algorithm: the noncentral t"), code(r"""N, delta, sigma, nu = 16, 1.0, 1.0, 8; ncp = delta / (2 * sigma / np.sqrt(N)); tc = sf.t_ppf(0.975, nu)
print(f"noncentrality {ncp:.2f}; power = P(|T| > {tc:.3f}) = {1 - sf.nct_cdf(tc, nu, ncp) + sf.nct_cdf(-tc, nu, ncp):.3f}")""")],
    ["How many runs of a 2^(k-p) (any k) are needed to detect an effect of 0.5 sigma with 80 % power if the error df is 10? Compare with the number for a 2 sigma effect.",
     "Simulate the ANOVA power for a = 4, n = 5 and means (-30, -10, 10, 30) with sigma = 25 and compare with the noncentral F formula."],
    "**Implement it yourself:** write anova_power() from the noncentral F distribution (library special.ncf_cdf) and reproduce the OC curve for a = 4, n = 5.")

EXTRAS["18_space_filling_designs_for_computer_experiments"] = _x(
    ["construct Latin hypercube, maximin, Sobol and Halton designs", "measure space-filling by distance, discrepancy and correlation", "explain projection properties", "fit a surrogate to a deterministic simulator and identify active inputs"],
    "notebook 07", "60 min",
    [md("## Inside the algorithm: a Latin hypercube"), code(r"""g_ = R(11); n_, k_ = 6, 2; Xl = np.column_stack([(g_.permutation(n_) + g_.random(n_)) / n_ for _ in range(k_)])
print(np.round(Xl, 3)); print("one point per sixth in each column:", all(sorted(np.floor(Xl[:, j] * n_).astype(int)) == list(range(n_)) for j in range(k_)))""")],
    ["Compare 30-point maximin LHS, Sobol and random designs on the simulator by the leave-one-out RMSE of a quadratic surrogate, over 20 random seeds.",
     "Compute the L2-star discrepancy of the first n Sobol points for n = 8, 16, ..., 512 and of random points; plot both against n on log axes and read the rates."],
    "**Implement it yourself:** write the van der Corput sequence in base 2 and 3 by digit reversal and reproduce the first 10 Halton points.")

EXTRAS["19_project_optimising_a_process_on_a_budget"] = _x(
    ["plan a multi-stage experimental programme under a run budget", "screen, test curvature, climb and model with the appropriate designs", "report a recommendation with its uncertainty and the limits of the explored region", "evaluate a strategy against the truth"],
    "the whole course", "4 h",
    [md("## Inside the analysis: what the budget bought"), code(r"""print(f"screen {len(X1)} runs -> {len(L['names'])} effects and a curvature test; climb {len(ys)} runs -> +{max(ys) - yf.mean():.1f} yield; CCD {len(Xc)} runs -> a {ca['nature']} with {r2['df_resid']} residual df")""")],
    ["Rerun the whole programme with a different seed and with a budget of 30 runs. Which stage would you shrink, and what is lost?",
     "Replace the climb with a direct CCD around the screening design's centre (spending the climb's runs on centre points). Does the final recommendation improve or worsen? Why?"],
    "**Implement it yourself:** write the budgeted strategy as a function (screen -> curvature test -> climb while the plane is adequate -> CCD) and run it 20 times with different seeds on models.reactor_yield; report the distribution of the true yield at the recommended setting.")
def apply_extras(name, cells):
    ex = EXTRAS[name]
    header = md(
        "**What you will learn**\n"
        + "\n".join(f"- {o}" for o in ex["objectives"])
        + f"\n\n**Before you start:** {ex['prereq']}  ·  **Time:** about {ex['time']}"
    )
    cells = [cells[0], header] + list(cells[1:])
    items = ex["exercises"] + [ex["implement"]]
    exercises = md("## Exercises\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(items, 1)))
    return cells + list(ex["inside"]) + [exercises]


def write_all(run: bool = True, only=()):
    import nbclient

    for name in sorted(NOTEBOOKS):
        if only and not name.startswith(tuple(only)):
            continue
        cells = apply_extras(name, NOTEBOOKS[name])
        nb = new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        if run:
            nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbformat.write(nb, HERE / f"{name}.ipynb")
        print("wrote", name, flush=True)


if __name__ == "__main__":
    write_all(run="--no-run" not in sys.argv, only=[a for a in sys.argv[1:] if not a.startswith("--")])
