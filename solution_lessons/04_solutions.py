# %% [markdown]
# # 04 · Worked Solutions — Regular Fractional Factorials, Aliasing, and Fold-Over
#
# These worked solutions accompany the end-of-chapter exercises in
# [Chapter 04](../notebooks/04_regular_fractions_and_aliasing.ipynb). Each solution derives the
# governing $\mathbb{Z}_2^k$ algebraic structure, executes self-verifying computations with
# explicit assertions, and interprets the findings for sequential industrial screening.

# %%
import itertools
from engdoe import factorial as fa, fractional as fr, linmod

# %% [markdown]
# ## Exercise 1 — [Verify] Generator Choice and Minimum Aberration for an 8-Run $2^{5-2}$ Design
#
# ### Mathematical Derivation
#
# In an 8-run $2^{5-2}$ fraction ( $q = k - p = 3$ base factors `A, B, C` and $p = 2$ added factors
# `D, E`), only four non-main-effect columns exist in the $2^3$ base table: `AB`, `AC`, `BC`, and
# `ABC`. By the pigeonhole principle (or the combinatorial Resolution IV bound $k \le 2^{q-1} = 4$ ),
# at least one of the two added factors *must* be equated to a two-letter base interaction, producing
# a 3-letter defining word ( $R = 3$ ).
#
# - Choosing `D = AB` and `E = AC` yields $W_1 = ABD$ and $W_2 = ACE$, whose modulo-2 product is
#   $W_1 W_2 = BCDE$ (length 4), giving word-length pattern $W = (A_3, A_4, A_5) = (2, 1, 0)$.
#   Notice that Factor `A` appears in *both* 3-letter words (`A = BD = CE`), leaving zero clear
#   main effects except `B = AD`, `C = AE`, `D = AB`, `E = AC` — all five main effects are aliased
#   with at least one 2FI.
# - Could replacing one generator by the 3-letter word `E = ABC` (with `D = AB`) improve $W$? That
#   choice gives $W_1 = ABD$ (length 3) and $W_2 = ABCE$ (length 4), whose product is
#   $W_1 W_2 = CDE$ (length 3), again yielding $W = (2, 1, 0)$ — isomorphic up to factor relabelling
#   (now `B` and `A` are in one 3-letter word while `C, D, E` are in the other, still leaving zero
#   clear main effects or one clear main effect depending on overlap: `AB D` and `CDE` share `D`, so
#   all 5 letters appear in a 3-letter word). Achieving Resolution IV for $k = 5$ requires
#   $N = 2^4 = 16$ runs ( $2^{5-1}_{\mathrm{V}}$ with `E = ABCD`).

# %%
d52 = fr.design(5, 2, ["D=AB", "E=AC"])
cands52 = fr.search_generators(5, 2)
n_res4 = fr.runs_needed(5, 4)

assert d52["resolution"] == 3
assert set(d52["relation"].keys()) == {"ABD", "ACE", "BCDE"}
assert cands52[0]["resolution"] == 3 and cands52[0]["wlp"] == (2, 1, 0)
assert n_res4 == 16

print(f"2^(5-2) defining words: {list(d52['relation'].keys())}; optimal 8-run WLP: {cands52[0]['wlp']}; runs needed for Res IV: {n_res4}")
for ch in "ABCDE":
    short_al = [a for a in d52["aliases"][ch] if len(a) - 1 <= 2]
    print(f"  Main effect {ch} aliased with <=2FIs: {', '.join(short_al)}")

# %% [markdown]
# ## Exercise 2 — [Diagnose] Phantom Main Effect in $2^{7-4}_{\mathrm{III}}$ and Fold-Over Cure
#
# ### Mathematical Derivation
#
# On the saturated 8-run $2^{7-4}_{\mathrm{III}}$ screen with generator `D = AB`, column $\mathbf{x} _D$
# equals $\mathbf{x} _A \odot \mathbf{x} _B$ identically across all 8 runs. Under the true process
# surface
#
# $$
# y = 50 + 5 x_A + 4 x_B + 6 x_A x_B + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, 0.4^2)
# $$
#
# the true full effects are $\tau_A = 2(5) = +10.0$, $\tau_B = 2(4) = +8.0$,
# $\tau_{AB} = 2(6) = +12.0$, and $\tau_C = \tau_D = \tau_E = \tau_F = \tau_G = 0$. By equation
# (4.2), the 8-run contrast on column `D` has expectation
# $\mathbb{E}[\hat{\tau} _D^{(8)}] = \tau_D + \tau_{AB} + \tau_{CE} + \tau_{FG} = 0 + 12.0 + 0 + 0 = +12.0$:
# completely inert Factor `D` appears to be the *single strongest factor in the entire reactor*.
#
# Appending the 8-run full fold-over $\mathbf{X} _2 = -\mathbf{X} _1$ reverses the sign of `D`
# ( $-x_D$ ) while preserving the sign of the even product `AB` ( $(-x_A)(-x_B) = +x_A x_B$ ). In the
# combined 16-run Resolution IV design, $\mathbf{x} _D$ and $\mathbf{x} _A \odot \mathbf{x} _B$ are
# strictly orthogonal ( $\mathbf{x} _D^{\mathsf{T}}(\mathbf{x} _A \odot \mathbf{x} _B) = 0$ ),
# causing $\hat{\tau} _D^{(16)}$ to collapse immediately to zero while $\hat{\tau} _{AB}^{(16)}$
# recovers $+12.0$.

# %%
d74 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
X8 = d74["X"].astype(float)
g8 = R(404)
y8 = 50.0 + 5.0 * X8[:, 0] + 4.0 * X8[:, 1] + 6.0 * X8[:, 0] * X8[:, 1] + g8.normal(0.0, 0.4, 8)
e8 = fa.effects(X8, y8, max_order=1)
est8 = dict(zip(e8["names"][1:], e8["effects"][1:]))

assert est8["D"] > est8["A"] and abs(est8["D"] - 12.0) < 0.8

# Append full fold-over (8 additional runs -> 16 runs total)
X16 = fr.fold_over(d74).astype(float)
X2_only = X16[8:]
y2 = 50.0 + 5.0 * X2_only[:, 0] + 4.0 * X2_only[:, 1] + 6.0 * X2_only[:, 0] * X2_only[:, 1] + g8.normal(0.0, 0.4, 8)
y16 = np.r_[y8, y2]

M16, n16 = fa.model_matrix(X16, max_order=2)
cols_fit = [n16.index(nm) for nm in ("I", "A", "B", "D", "AB")]
fit16 = linmod.fit(M16[:, cols_fit], y16, ["I", "A", "B", "D", "AB"])
eff16 = dict(zip(fit16["names"][1:], 2.0 * fit16["coef"][1:]))

assert abs(eff16["D"]) < 0.8
assert abs(eff16["AB"] - 12.0) < 0.8
assert abs(eff16["A"] - 10.0) < 0.8 and abs(eff16["B"] - 8.0) < 0.8

table(
    [
        ("A (true +10.0)", est8["A"], eff16["A"]),
        ("B (true +8.0)", est8["B"], eff16["B"]),
        ("D (true 0.0, aliased with AB in 8 runs)", est8["D"], eff16["D"]),
        ("AB (true +12.0, unestimable separately in 8 runs)", np.nan, eff16["AB"]),
    ],
    ["Model Term", "8-Run Res-III Estimate", "16-Run Fold-Over Estimate"],
    fmt="%.3f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): 8-run saturated Res-III main-effect bars showing phantom Factor D
terms7 = list("ABCDEFG")
vals8 = [est8[ch] for ch in terms7]
e16_main = fa.effects(X16, y16, max_order=1)
vals16_main = e16_main["effects"][1:8]
x7 = np.arange(7)

axes[0].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[0].bar(x7 - 0.17, vals8, width=0.34, color=COLORS["crimson"], alpha=0.85, label="8-run $2^{7-4}_{\\mathrm{III}}$")
axes[0].bar(x7 + 0.17, vals16_main, width=0.34, color=COLORS["cobalt"], alpha=0.88, label="16-run full fold-over")
axes[0].set_xticks(x7)
axes[0].set_xticklabels(terms7)
axes[0].set_xlabel("Candidate main effect")
axes[0].set_ylabel("Estimated main effect (% yield)")
axes[0].set_ylim(-2.0, 14.5)
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "Phantom D vanishes after fold-over")

# Panel (b): Sum vs difference of the two 8-run half-fractions separating D from AB + CE + FG
e_fold_2 = fa.effects(X2_only, y2, max_order=1)
half_sum = 0.5 * (e8["effects"][1:8] + e_fold_2["effects"][1:8])
half_diff = 0.5 * (e8["effects"][1:8] - e_fold_2["effects"][1:8])

axes[1].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[1].scatter(x7 - 0.12, half_sum, color=COLORS["cobalt"], marker="o", s=38, zorder=4, label="0.5 (Blk1 + Blk2) -> Main")
axes[1].scatter(x7 + 0.12, half_diff, color=COLORS["plum"], marker="s", s=38, zorder=4, label="0.5 (Blk1 - Blk2) -> 2FI chain")
axes[1].annotate("AB recovered\non D contrast", xy=(3.12, half_diff[3]), xytext=(3.7, 10.3), fontsize=7.6, color=COLORS["plum"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=COLORS["plum"], lw=1.0))
axes[1].set_xticks(x7)
axes[1].set_xticklabels(terms7)
axes[1].set_xlabel("Contrast column index")
axes[1].set_ylabel("De-aliased component (% yield)")
axes[1].set_ylim(-2.0, 14.5)
axes[1].legend(loc="center right", fontsize=7.1)
panel_label(axes[1], "(b)", "Half-sum vs half-difference split")

show_figure(fig, "sol04_phantom_foldover_dealiasing")

# %% [markdown]
# ### Physical Interpretation
#
# Panels (a) and (b) illustrate equation (4.5) in action: had the engineering team stopped after
# the 8-run Resolution III screen and locked in Factor `D` at $+1$ while ignoring the `AB` synergy,
# scale-up would have missed the true mechanism completely and wasted capital modifying an inert
# process knob. Running the 8-run full fold-over splits every column cleanly into its half-sum
# (pure main effect, cobalt circles) and half-difference (pure 2FI alias chain, plum squares),
# migrating the $+12.0\text{ \%}$ signal off `D` onto `AB`. This sequential philosophy — run a
# compact fraction first, inspect whether interactions rival main effects, and invest in fold-over
# runs only when needed — achieves full Resolution IV clarity in 16 runs instead of committing 128
# runs upfront.
#
# ## Exercise 3 — [Extend] From-Scratch Signed Coset `alias_structure` Builder
#
# ### Implementation and Signed-Fraction Verification
#
# When a generator carries a minus sign — such as `E = -ABC`, corresponding to $I = -ABCE$
# ( $s_{ABCE} = -1$ ) — multiplying two defining words multiplies both their $\mathbb{Z}_2^k$
# letter sets (via symmetric difference) and their scalar signs $s_{W_1} s_{W_2} \in \{-1, +1\}$.
# Hence for `["E=-ABC", "F=BCD"]`, the defining subgroup contains $I = -ABCE = +BCDF = -ADEF$.
# Tracking word signs explicitly is critical whenever engineers run complementary fractions
# sequentially or select alternate fractions to avoid unsafe high-temperature, high-pressure corner
# combinations (such as avoiding the all $+1$ corner by choosing negative generators): reversing a
# generator sign flips the sign of its aliased partner inside the coset expectation
# (for example, `AB` estimates $\tau_{AB} - \tau_{CE}$ rather than $\tau_{AB} + \tau_{CE}$ ), and
# misrecording that sign reverses the de-aliased interaction estimate when two fractions are
# combined.

# %%
def alias_structure_scratch(generators: list[str], k: int, max_order: int = 2) -> dict:
    """Standalone signed defining-relation and coset-alias generator over Z_2^k."""
    mult = lambda a, b: "".join(sorted(set(a) ^ set(b)))
    gen_words = []
    for g in generators:
        lhs, rhs = g.replace(" ", "").upper().split("=", 1)
        sgn = -1 if rhs.startswith("-") else 1
        rhs = rhs.lstrip("+-")
        gen_words.append((mult(lhs, rhs), sgn))

    relation = {}
    for r_ord in range(1, len(gen_words) + 1):
        for combo in itertools.combinations(gen_words, r_ord):
            w, s = "", 1
            for wd, sg in combo:
                w, s = mult(w, wd), s * sg
            relation[w] = s

    letters = [chr(65 + j) for j in range(k)]
    aliases = {}
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(letters, order):
            ef = "".join(combo)
            al = [
                ("+" if s > 0 else "-") + mult(ef, w)
                for w, s in relation.items()
                if mult(ef, w) != ef and 0 < len(mult(ef, w)) <= k
            ]
            aliases[ef] = sorted(al, key=lambda t: (len(t), t))
    return aliases


for gens in (["E=ABC", "F=BCD"], ["E=-ABC", "F=BCD"]):
    mine_al = alias_structure_scratch(gens, k=6, max_order=2)
    lib_al = fr.design(6, 2, gens)["aliases"]
    assert mine_al == lib_al
    print(f"Generators {gens}: exact signed match across all {len(mine_al)} effects; AB -> {mine_al['AB']}, AD -> {mine_al['AD']}")
