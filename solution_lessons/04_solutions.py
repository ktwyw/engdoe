# %% [markdown]
# # 04 · Worked Solutions — Regular Fractional Factorials: Defining Relations, Aliasing, Aberration, and Fold-Over
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 04](../notebooks/04_regular_fractions_and_aliasing.ipynb). Every exercise restates the
# physical context and three-step plan, derives the $\mathbb{Z}_2^k$ word algebra step by step,
# executes annotated code with strict assertions, and walks through both the printed tables and the
# de-aliasing verification figure.

# %%
import itertools
from engdoe import factorial as fa, fractional as fr, linmod

# %% [markdown]
# ## Exercise 1 — [Verify] Generator Choice and Minimum Aberration for an 8-Run $2^{5-2}$ Design
#
# ### Problem Goal and Engineering Strategy
#
# We construct the 8-run $2^{5-2}$ quarter-fraction with generators `["D=AB", "E=AC"]` via
# `fr.design(5, 2, ["D=AB", "E=AC"])`, inspect its three-word defining relation, word-length pattern
# $W = (A_3, A_4, A_5)$, and main-effect alias chains, and then run `fr.search_generators(5, 2)` and
# `fr.runs_needed(5, 4)` to prove why no 8-run regular fraction for 5 factors can exceed Resolution
# III ( $W = (2, 1, 0)$ is globally minimum aberration ) and why reaching Resolution IV requires 16
# runs.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **Combinatorial impossibility of Resolution IV in 8 runs for** $k = 5$: An 8-run regular
#    fraction starts from $q = k - p = 3$ base columns (`A, B, C`) whose $2^3 - 1 = 7$ non-intercept
#    orthogonal columns consist of 3 main effects (`A, B, C`), 3 two-factor products (`AB, AC, BC`),
#    and only **1** three-factor product (`ABC`). Assigning $p = 2$ added factors (`D` and `E`) to
#    distinct non-main-effect base columns therefore forces *at least one* added factor to equal a
#    two-letter base column (by the pigeonhole principle, or equation 4.3's parity bound
#    $k \le 2^{q-1} = 2^2 = 4 < 5$ ), creating a 3-letter defining word ( $R = \mathrm{III}$ ).
# 2. **Comparing candidate generator pairs:**
#    - **Pair 1 (`D = AB, E = AC`):** The generating words are $W_1 = ABD$ (length 3) and
#      $W_2 = ACE$ (length 3), with modulo-2 product $W_1 W_2 = (ABD)(ACE) = A^2 BCDE = BCDE$
#      (length 4). Thus $\mathcal{D} = \{I, ABD, ACE, BCDE\}$ has word-length pattern
#      $W = (A_3, A_4, A_5) = (2, 1, 0)$. Because $\{A, B, D\} \cup \{A, C, E\} = \{A, B, C, D, E\}$
#      covers all five letters (overlapping on `A`), every main effect is aliased with at least one
#      2FI (`A = BD = CE`, `B = AD`, `C = AE`, `D = AB`, `E = AC`), leaving **zero clear main
#      effects**.
#    - **Pair 2 (`D = AB, E = ABC`, attempting to use the 3-letter base column):** Here $W_1 = ABD$
#      (length 3) and $W_2 = ABCE$ (length 4), yet their generalized product cancels $A$ and $B$:
#      $W_1 W_2 = (ABD)(ABCE) = CDE$ (length 3). Again $W = (2, 1, 0)$, and because the two
#      3-letter words $ABD$ and $CDE$ cover all five letters $\{A, B, C, D, E\}$ (overlapping on
#      `D` instead of `A`), every single main effect remains aliased with a 2FI, leaving **zero
#      clear main effects**. Up to relabelling `A <-> D`, Pair 1 and Pair 2 are algebraically
#      isomorphic. Reaching Resolution IV for $k = 5$ requires $q = 4$ ( $N = 2^4 = 16$ runs, where
#      `E = ABCD` actually achieves Resolution V).

# %%
d52 = fr.design(5, 2, ["D=AB", "E=AC"])
cands52 = fr.search_generators(5, 2)
n_res4 = fr.runs_needed(5, 4)
cl52 = fr.clear_effects(d52)

assert d52["resolution"] == 3
assert set(d52["relation"].keys()) == {"ABD", "ACE", "BCDE"}
assert cands52[0]["resolution"] == 3 and cands52[0]["wlp"] == (2, 1, 0)
assert cl52["main_effects"] == [] and cl52["two_factor"] == []
assert n_res4 == 16

alias_rows_52 = []
for ch in "ABCDE":
    short_al = [a for a in d52["aliases"][ch] if len(a) - 1 <= 2]
    all_al = ", ".join(d52["aliases"][ch])
    alias_rows_52.append((ch, ", ".join(short_al), all_al))

table(alias_rows_52, ["Main Effect", "Aliased <=2FIs", "Complete 4-Term Coset Partners"], fmt="%s")
print(
    f"Exhaustive search top WLP = {cands52[0]['wlp']} across {len(cands52)} valid generator pairs; "
    f"clear main effects = {cl52['main_effects']}; runs needed for Res >= IV: {n_res4}."
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Exhaustive generator search confirms that $W = (2, 1, 0)$ is the best achievable word-length
# pattern for five two-level factors in 8 runs, with `clear_effects` returning `[]` for both main
# effects and 2FIs. Notice from the printed coset table that Factor `A` carries **double** 2FI
# exposure (`+BD, +CE`) because `A` sits in the intersection $ABD \cap ACE$, whereas `B, C, D, E`
# each carry one 2FI alias and one 3FI alias. An engineer forced into an 8-run 5-factor screen
# should assign the factor *least* physically prone to two-factor interactions (such as an ambient
# binary toggle rather than reactor temperature) to the overlap letter `A`, and budget an 8-run
# fold-over block if multiple effects emerge active.
#
# ---
#
# ## Exercise 2 — [Diagnose] Phantom Main Effect in $2^{7-4}_{\mathrm{III}}$ and Fold-Over Cure
#
# ### Problem Goal and Engineering Strategy
#
# On the saturated 8-run $2^{7-4}_{\mathrm{III}}$ design (`["D=AB", "E=AC", "F=BC", "G=ABC"]`), we
# simulate a catalytic reactor governed solely by Factors `A` and `B` and their strong synergistic
# interaction, $y = 50 + 5 x_A + 4 x_B + 6 x_A x_B + \varepsilon$ ( $\sigma = 0.4\text{ \%}$, while
# Factors `C, D, E, F, G` are strictly inert with zero true coefficients).
#
# Our three-step strategy is: (1) prove via coset expectation why completely inert Factor `D`
# masquerades as the largest apparent main effect ( $+12.0\text{ \%}$ ) in the initial 8-run screen;
# (2) append the 8-run full fold-over (`fr.fold_over`) to reach 16 runs and refit `["I", "A", "B", "D", "AB"]`;
# and (3) show how half-sums and half-differences across the two 8-run blocks separate main effects
# from two-factor interaction chains cleanly.
#
# ### Step-by-Step Mathematical Derivation
#
# 1. **True full effects:** Doubling the coded regression half-effects gives true full effects
#    $\tau_A = 2(5) = +10.0\text{ \%}$, $\tau_B = 2(4) = +8.0\text{ \%}$,
#    $\tau_{AB} = 2(6) = +12.0\text{ \%}$, and $\tau_S = 0$ for every other main effect and
#    interaction.
# 2. **Phantom signal on column `D` in Block 1 (8 runs):** Because generator `D = AB` enforces
#    $x_{i,D} = x_{i,A} x_{i,B}$ on every row of Block 1 ( $I = +ABD = +ACE = +BCF = +ABCG = \dots$ ),
#    equation (4.2) gives the expected main-effect contrast on column `D`:
#
# $$
# \mathbb{E}\bigl[\hat{\tau}_D^{(1)}\bigr] = \tau_D + \tau_{AB} + \tau_{CE} + \tau_{FG} + \text{(higher order)} = 0 + 12.0 + 0 + 0 = +12.0\text{ \%}
# $$
#
#    Inert Factor `D` therefore outranks both genuine active factors `A` ( $+10.0\text{ \%}$ ) and
#    `B` ( $+8.0\text{ \%}$ ).
# 3. **Full fold-over cancellation in Block 2** ( $\mathbf{X} _2 = -\mathbf{X} _1$ ): Reversing all
#    7 factor signs in Block 2 flips odd-length word $ABD$ to $I = -ABD$ because
#    $(-x_A)(-x_B)(-x_D) = -(x_A x_B x_D) = -1$, reversing the sign of $\tau_{AB}$ inside Block 2's
#    `D` contrast: $\mathbb{E}[\hat{\tau} _D^{(2)}] = \tau_D - \tau_{AB} - \tau_{CE} - \tau_{FG} = -12.0\text{ \%}$.
#    Combining the two 8-run blocks via half-sum and half-difference (equation 4.5) decouples them:
#
# $$
# \mathbb{E}\left[\frac{\hat{\tau}_D^{(1)} + \hat{\tau}_D^{(2)}}{2}\right] = \tau_D = 0.0\text{ \%}, \qquad \mathbb{E}\left[\frac{\hat{\tau}_D^{(1)} - \hat{\tau}_D^{(2)}}{2}\right] = \tau_{AB} + \tau_{CE} + \tau_{FG} = +12.0\text{ \%}
# $$

# %%
d74 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
X8 = d74["X"].astype(float)
g8 = R(404)

# Simulate Block 1 (8 runs): only A, B, and AB are physically active; C..G are completely inert
y8 = 50.0 + 5.0 * X8[:, 0] + 4.0 * X8[:, 1] + 6.0 * X8[:, 0] * X8[:, 1] + g8.normal(0.0, 0.4, 8)
e8 = fa.effects(X8, y8, max_order=1)
est8 = dict(zip(e8["names"][1:], e8["effects"][1:]))

assert est8["D"] > est8["A"] and abs(est8["D"] - 12.0) < 0.8

# Append Block 2 via full fold-over (-X8) to upgrade the combined 16-run design to Resolution IV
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
    ["Model Term", "8-Run Res-III Estimate (%)", "16-Run Fold-Over Estimate (%)"],
    fmt="%.3f",
)

# %%
fig, axes = figure(1, 2)

# Panel (a): 8-run saturated Res-III main-effect bars vs 16-run de-aliased main effects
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
axes[0].minorticks_off()
axes[0].set_xlabel("Candidate main-effect column")
axes[0].set_ylabel("Estimated main effect (% yield)")
axes[0].set_ylim(-2.0, 14.5)
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.3)
panel_label(axes[0], "(a)", "Phantom D vanishes after fold-over")

# Panel (b): Half-sum (pure main effects) vs half-difference (2FI alias chains) across the 7 columns
e_fold_2 = fa.effects(X2_only, y2, max_order=1)
half_sum = 0.5 * (e8["effects"][1:8] + e_fold_2["effects"][1:8])
half_diff = 0.5 * (e8["effects"][1:8] - e_fold_2["effects"][1:8])

axes[1].axhline(0.0, color=COLORS["ink"], lw=0.8)
axes[1].scatter(x7 - 0.12, half_sum, color=COLORS["cobalt"], marker="o", s=38, zorder=4, label="0.5 (Blk1 + Blk2) -> Main")
axes[1].scatter(x7 + 0.12, half_diff, color=COLORS["plum"], marker="s", s=38, zorder=4, label="0.5 (Blk1 - Blk2) -> 2FI chain")
axes[1].annotate(
    "AB + CE + FG\nrecovered on D",
    xy=(3.12, half_diff[3]),
    xytext=(3.75, 10.3),
    fontsize=7.5,
    color=COLORS["plum"],
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=COLORS["plum"], lw=1.0),
)
axes[1].set_xticks(x7)
axes[1].set_xticklabels(terms7)
axes[1].minorticks_off()
axes[1].set_xlabel("Contrast column index")
axes[1].set_ylabel("De-aliased component (% yield)")
axes[1].set_ylim(-2.0, 14.5)
axes[1].legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.0)
panel_label(axes[1], "(b)", "Half-sum vs half-difference split")

show_figure(fig, "sol04_phantom_foldover_dealiasing")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# In the 8-run column of the output table, inert Factor `D` displays `+12.284 %`, outranking genuine
# `A` (`+10.017 %`) and `B` (`+8.296 %`), while `AB` is unestimable (`nan`) because its column is
# colinear with `D`. After appending the 8-run full fold-over, `D` drops immediately to `+0.241 %`
# (pure $\sigma = 0.4\text{ \%}$ sampling noise around `0.000 %`), while `AB` emerges cleanly at
# `+12.043 %` alongside `A = +9.818 %` and `B = +8.124 %`. Because `A` and `B` are the sole active
# main effects among the six parent letters in `AB + CE + FG`, strong effect heredity identifies `AB`
# unambiguously within just 16 total runs instead of $2^7 = 128$.
#
# ### How to Read the Verification Figure
#
# Both panels above illustrate **Exercise 2**:
#
# - **Panel (a) — Main-effect estimates before and after full fold-over:** In the 8-run
#   $2^{7-4}_{\mathrm{III}}$ screen (crimson bars), `D` towers at $+12.3\text{ \%}$. Adding the
#   8-run reversed block $-\mathbf{X} _1$ (cobalt bars) leaves true main effects `A` and `B` intact
#   while collapsing `D` right back onto the zero baseline alongside inert `C, E, F, G`.
# - **Panel (b) — Algebraic half-sum versus half-difference decomposition:** Every column splits
#   into its half-sum (cobalt circle, pure main effect clear of all 2FIs) and half-difference (plum
#   square, pure three-2FI alias chain). On column `D`, the entire $+12.0\text{ \%}$ signal transfers
#   from the main effect onto the `AB + CE + FG` 2FI chain.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Signed Coset `alias_structure` Builder
#
# ### Problem Goal and Engineering Strategy
#
# Engineers frequently run signed alternate fractions (such as `E = -ABC` instead of `E = +ABC`)
# either to execute complementary fold-over blocks sequentially or to avoid hazardous all-high
# corner combinations. We write a standalone pure-Python function
# `alias_structure_scratch(generators, k, max_order=2)` that parses arbitrary `+`/`-` generator
# strings, expands all $2^p - 1$ signed words of the defining subgroup over $\mathbb{Z}_2^k$, and
# verifies exact dictionary equality against `fr.design(6, 2, gens)["aliases"]` on both
# `["E=ABC", "F=BCD"]` and `["E=-ABC", "F=BCD"]`.
#
# ### Step-by-Step Mathematical Derivation
#
# Each signed generator $x_{\text{lhs}} = s_r \prod_{j \in B_r} x_j$ with $s_r \in \{-1, +1\}$
# defines a signed generating word $(W_r, s_r)$ where $W_r = \{\text{lhs}\} \triangle B_r$ satisfies
# $\prod_{j \in W_r} x_{ij} = s_r$ across every row of the fraction. When we multiply any subset
# $C \subseteq \{1, \dots, p\}$ of generating equations together, repeated letters cancel in pairs
# via $x_{ij}^2 = +1$ while their scalar signs multiply directly in $\{-1, +1\}$:
#
# $$
# W_C = \bigtriangleup_{r \in C} W_r, \qquad s_C = \prod_{r \in C} s_r \in \{-1, +1\}
# $$
#
# For `["E=-ABC", "F=BCD"]`, $(W_1, s_1) = (ABCE, -1)$ and $(W_2, s_2) = (BCDF, +1)$, so their
# generalized interaction carries both the symmetric difference $ABCE \triangle BCDF = ADEF$ and the
# product sign $(-1)(+1) = -1$, giving $I = -ABCE = +BCDF = -ADEF$. Multiplying any target effect
# $S$ by $(W_C, s_C)$ produces its coset partner $S \triangle W_C$ with sign $s_C$ (so `AB` aliases
# with `-CE`, `+ACDF`, and `-BDEF`, whereas `AD` aliases with `-EF`, `+ABCF`, and `-BCDE`).

# %%
def alias_structure_scratch(generators: list[str], k: int, max_order: int = 2) -> dict:
    """Standalone signed defining-relation and coset-alias generator over Z_2^k."""
    def mult_z2(a: str, b: str) -> str:
        return "".join(sorted(set(a) ^ set(b)))

    gen_words = []
    for g in generators:
        lhs, rhs = g.replace(" ", "").upper().split("=", 1)
        sgn = -1 if rhs.startswith("-") else 1
        rhs = rhs.lstrip("+-")
        gen_words.append((mult_z2(lhs, rhs), sgn))

    # Expand all 2^p - 1 non-empty subsets of generating words with signed parity
    relation = {}
    for r_ord in range(1, len(gen_words) + 1):
        for combo in itertools.combinations(gen_words, r_ord):
            w, s = "", 1
            for wd, sg in combo:
                w, s = mult_z2(w, wd), s * sg
            relation[w] = s

    letters = [chr(65 + j) for j in range(k)]
    aliases = {}
    for order in range(1, max_order + 1):
        for combo in itertools.combinations(letters, order):
            ef = "".join(combo)
            al = [
                ("+" if s > 0 else "-") + mult_z2(ef, w)
                for w, s in relation.items()
                if mult_z2(ef, w) != ef and 0 < len(mult_z2(ef, w)) <= k
            ]
            aliases[ef] = sorted(al, key=lambda t: (len(t), t))
    return aliases


comp_rows_ex3 = []
for gens in (["E=ABC", "F=BCD"], ["E=-ABC", "F=BCD"]):
    mine_al = alias_structure_scratch(gens, k=6, max_order=2)
    lib_al = fr.design(6, 2, gens)["aliases"]
    assert mine_al == lib_al
    comp_rows_ex3.append((str(gens), ", ".join(mine_al["A"]), ", ".join(mine_al["AB"]), ", ".join(mine_al["AD"])))

table(comp_rows_ex3, ["Generators", "Aliases of A", "Aliases of AB", "Aliases of AD"], fmt="%s")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Both the principal fraction `['E=ABC', 'F=BCD']` and the mixed-sign alternate fraction
# `['E=-ABC', 'F=BCD']` match `fr.design(6, 2, gens)["aliases"]` identically across all 21 main
# effects and two-factor interactions. Compare the two rows in the output table: flipping `E = +ABC`
# to `E = -ABC` reverses the signs on every alias partner generated by $W_1 = ABCE$ and
# $W_1 W_2 = ADEF$ (`A` shifts from `+BCE, +DEF` to `-BCE, -DEF`; `AB` shifts from `+CE` to `-CE`;
# `AD` shifts from `+EF` to `-EF`), while leaving partners generated solely by $W_2 = BCDF$
# (`+ABCDF` on `A`, `+ACDF` on `AB`, and `+ABCF` on `AD`) `+`-signed. Tracking those exact signs ensures
# that when an alternate fraction is run to avoid an unsafe operating corner or combined with a
# previous screening block, interaction signs are never inadvertently inverted.
