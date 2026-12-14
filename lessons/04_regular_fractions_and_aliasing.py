# %% [markdown]
# # 04 · Regular Fractional Factorials: Defining Relations, Aliasing, Aberration, and Fold-Over
#
# Exploring seven process factors in a complete $2^7$ factorial requires 128 experimental batches —
# an prohibitive cost when screening a new coating line, membrane casting dope, or catalytic
# reactor where 113 of those 127 degrees of freedom estimate three-factor and higher-order
# interactions that are physically negligible. A **regular fractional factorial** $2^{k-p}$ runs a
# structured $2^{-p}$ slice ( $N = 2^{k-p}$ runs) chosen by algebraic generators over the Boolean
# group $\mathbb{Z}_2^k$. Every column remains strictly orthogonal, so every estimable contrast
# retains full $N$ run hidden-replication precision; the controlled price is **aliasing**, whereby
# each contrast estimates a well-defined linear coset of effects determined before any data are
# collected. This chapter formulates the defining contrast subgroup, coset alias chains, design
# resolution, the Fries–Hunter word-length pattern and minimum aberration, clear effects,
# Box–Hunter projectivity, and sequential full versus single-factor fold-over de-aliasing.
#
# **Prerequisites:** Chapters 01–03 (orthogonal $2^k$ contrasts, Lenth's method, and
# $\mathbb{Z}_2^k$ generalized interactions).
#
# **Estimated time:** 85 min.

# %%
from engdoe import datasets, factorial as fa, fractional as fr, linmod, models

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Construct regular fractional factorials** of type $2^{k-p}$ from signed generators, derive the
#    $(2^p - 1)$ word defining contrast subgroup over $\mathbb{Z}_2^k$, and write the exact
#    expected value of every coset contrast.
# 2. **Rank competing fractions of identical run size** using design Resolution (III, IV, V), the
#    Fries–Hunter word-length pattern $W = (A_3, A_4, \dots, A_k)$ (minimum aberration), and the
#    count of clear main effects and two-factor interactions (`fractional.clear_effects`).
# 3. **Exploit Box–Hunter projectivity** to collapse a Resolution $R$ screening dataset onto a
#    replicated full factorial in the active subset of $(R - 1)$ factors after inert variables are
#    eliminated.
# 4. **Design sequential full fold-over and single-factor fold-over follow-up blocks** to break
#    ambiguous two-factor interaction alias chains cleanly without repeating the entire factorial.
#
# ### Engineering Context
#
# On an industrial roll-to-roll polymer coating line (`screening_2k7_3.csv`), process engineers
# must screen $k = 7$ candidate variables — web tension `A`, drying-zone temperature `B`, primer
# concentration `C`, UV cure dose `D`, line speed `E`, nip pressure `F`, and corona pretreatment
# `G` — to maximise peel adhesion strength (measured in $\text{N/cm}$ ) within a 20-run pilot
# window. A full $2^7$ factorial (128 runs) is impossible; an 8-run $2^{7-4}_{\mathrm{III}}$
# saturated screen risks confounding main effects directly with active two-factor interactions.
# Using a minimum-aberration 16-run $2^{7-3}_{\mathrm{IV}}$ fraction (`E = ABC, F = BCD, G = ACD`)
# plus 3 centre runs keeps all 7 main effects completely clear of two-factor interactions, reveals
# three active main effects alongside one large aliased 2FI chain (`AD + CG + EF`), and permits
# targeted fold-over de-aliasing in just a handful of follow-up runs.
#
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Concrete Column Matching Before Group Algebra: The Four-Run $2^{3-1}$ Half-Fraction
#
# Before introducing abstract group notation, see where aliasing comes from on a concrete four-run
# experiment. Suppose you need to screen three factors (`A, B, C`) with budget for only $N = 4$
# runs instead of $2^3 = 8$. You write down the complete 4-run $2^2$ design for base factors `A`
# and `B`, and set the third factor equal to their product, $x_C = x_A x_B$. Now expand all eight
# columns that would exist in a full $2^3$ model (`I, A, B, AB, C, AC, BC, ABC`) across these four
# executed runs:
#
# | Run | `I` | `A` | `B` | `AB` | `C (= AB)` | `AC` | `BC` | `ABC` |
# | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
# | 1 | $+1$ | $-1$ | $-1$ | $+1$ | $+1$ | $-1$ | $-1$ | $+1$ |
# | 2 | $+1$ | $+1$ | $-1$ | $-1$ | $-1$ | $-1$ | $+1$ | $+1$ |
# | 3 | $+1$ | $-1$ | $+1$ | $-1$ | $-1$ | $+1$ | $-1$ | $+1$ |
# | 4 | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ | $+1$ |
#
# Compare the columns in this table directly by eye:
#
# - Column `C` and column `AB` contain the **exact same four numbers** `[+1, -1, -1, +1]`. No
#   regression algorithm can distinguish them on these four runs: computing the high-minus-low
#   contrast on `C` automatically measures the sum of both physical mechanisms, $\tau_C + \tau_{AB}$.
# - Column `A` and column `BC` are identically `[-1, +1, -1, +1]` (estimating $\tau_A + \tau_{BC}$ ),
#   and column `B` and column `AC` are identically `[-1, -1, +1, +1]` (estimating $\tau_B + \tau_{AC}$ ).
# - Column `I` and column `ABC` are identically `[+1, +1, +1, +1]` (so `ABC` merges into the grand
#   mean $\mu + \frac{1}{2}\tau_{ABC}$ ).
#
# Notice the algebraic shortcut hiding in that table: because $x_A^2 = x_B^2 = x_C^2 = +1$ on every
# row, multiplying our assignment $x_C = x_A x_B$ on both sides by $x_C$ writes the constant $+1$
# column as the **defining relation** $I = ABC$. Multiplying $I = ABC$ by any letter cancels
# squared letters ( $A^2 = I$ ) and immediately reveals its identical partner column:
# $A \cdot I = A(ABC) = BC$, $B \cdot I = B(ABC) = AC$, and $C \cdot I = C(ABC) = AB$. What
# textbooks call the Boolean group $\mathbb{Z}_2^k$ is simply compact, reliable shorthand for this
# exact column-matching phenomenon when $k = 7$ or $15$ makes writing out $2^k$ columns impractical.
#
# ### Generators and the Defining Contrast Subgroup Over $\mathbb{Z}_2^k$
#
# Map each natural variable $u_j$ to coded levels $x_j = (u_j - u_{j,0}) / \Delta u_j \in \{-1, +1\}$.
# To construct a $2^{k-p}$ fraction in $N = 2^q$ runs ( $q = k - p$ ), write the complete $2^q$
# factorial in the first $q$ base factors $x_1, \dots, x_q$, and assign each of the $p$ added
# factors $r = 1, \dots, p$ to a signed product of base columns $B_r \subseteq \{1, \dots, q\}$
# with sign $s_r \in \{-1, +1\}$:
#
# $$
# x_j = \frac{u_j - u_{j,0}}{\Delta u_j}, \qquad x_{q+r} = s_r \prod_{j \in B_r} x_j \iff I = s_r x_{q+r} \prod_{j \in B_r} x_j = s_r W_r, \qquad r = 1, \dots, p \tag{4.1}
# $$
#
# Because $x_{ij}^2 = +1$ at every design corner, multiplying words corresponds to symmetric set
# difference $S_1 \triangle S_2$ over the Boolean group $(\mathbb{Z}_2^k, \triangle)$. Taking all
# $2^p$ products of the $p$ generating words $W_1, \dots, W_p$ generates the **defining contrast
# subgroup** $\mathcal{D}$ of order $\lvert\mathcal{D}\rvert = 2^p$ (containing $I$ and $2^p - 1$
# defining words). Partitioning $\mathbb{Z}_2^k$ into $2^{k-p}$ disjoint cosets $S \triangle \mathcal{D}$
# shows that every column $\mathbf{m} _{S \triangle W} = s_W \mathbf{m} _S$ is colinear on the
# fraction, so the contrast estimator $\hat{\tau} _S = \frac{2}{N}\mathbf{m} _S^{\mathsf{T}}\mathbf{y}$
# estimates the signed sum over its entire $2^p$ element coset:
#
# $$
# \mathcal{D} = \left\{ \prod_{r=1}^{p} W_r^{a_r} \pmod{2} : \mathbf{a} \in \{0, 1\}^p \right\}, \qquad \mathbb{E}[\hat{\tau} _S] = \tau_S + \sum_{W \in \mathcal{D} \setminus \{I\}} s_W \tau_{S \triangle W} \tag{4.2}
# $$
#
# ### Design Resolution and Box–Hunter Projectivity
#
# The **Resolution** $R$ of a regular fraction is the length (number of letters) of the shortest
# non-identity word in $\mathcal{D}$, denoted by Roman numerals:
#
# $$
# R = \min_{W \in \mathcal{D} \setminus \{I\}} \lvert W \rvert \implies \begin{cases} R = \mathrm{III}: & \text{main effects aliased with 2FIs } (k \le 2^q - 1), \\ R = \mathrm{IV}: & \text{main effects clear of 2FIs; 2FIs aliased in pairs/chains } (k \le 2^{q-1}), \\ R = \mathrm{V}: & \text{main effects and all 2FIs clear of one another.} \end{cases} \tag{4.3}
# $$
#
# A direct corollary (Box and Hunter 1961) is **projectivity**: because no defining word contains
# fewer than $R$ factors, no subset of $R - 1$ columns can satisfy any defining relation. Hence,
# projecting a $2^{k-p}$ design of Resolution $R$ onto *any* subset of $R - 1$ factors yields a
# complete $2^{R-1}$ full factorial replicated $2^{(k-p) - (R-1)}$ times (`fractional.projection`).
#
# ### Fries–Hunter Word-Length Pattern, Minimum Aberration, and Clear Effects
#
# Two $2^{k-p}$ fractions can share the same Resolution $R$ yet differ markedly in how severely
# low-order effects entangle. Fries and Hunter (1980) defined the **word-length pattern**
# $W(\mathcal{D})$ by counting the number of defining words $A_\ell$ of each length
# $\ell \in \{3, 4, \dots, k\}$:
#
# $$
# W(\mathcal{D}) = (A_3, A_4, \dots, A_k), \qquad A_\ell = \lvert\{W \in \mathcal{D} \setminus \{I\} : \lvert W \rvert = \ell\}\rvert, \qquad \sum_{\ell=3}^{k} A_\ell = 2^p - 1 \tag{4.4}
# $$
#
# Given two designs $\mathcal{D}_1$ and $\mathcal{D}_2$, $\mathcal{D}_1$ has **less aberration**
# than $\mathcal{D}_2$ if $A_{r}(\mathcal{D} _1) < A_{r}(\mathcal{D} _2)$ at the first index $r$
# where their word-length patterns differ; a design minimising $W(\mathcal{D})$ lexicographically
# has **minimum aberration** (`fractional.search_generators`). Complementarily, Wu and Hamada
# (2021) define a main effect or two-factor interaction as **clear** (`fractional.clear_effects`)
# if none of its $2^p - 1$ aliases is a main effect or a two-factor interaction.
#
# ### Full Fold-Over and Single-Factor Fold-Over De-Aliasing
#
# When a screening fraction flags ambiguous cosets, appending a second fraction $\mathbf{X} _2$ of
# equal size $N$ breaks targeted alias links sequentially (`fractional.fold_over`):
#
# - **Full fold-over** ( $\mathbf{X} _2 = -\mathbf{X} _1$, reversing all $k$ factor signs ): Every
#   odd-length defining word $W$ changes sign between $\mathbf{X} _1$ and $\mathbf{X} _2$
#   (since $(-1)^{\lvert W \rvert} = -1$ for odd $\lvert W \rvert$ ), disappearing from the
#   combined $2N$ run defining relation. Combining a Resolution III design $\hat{\tau} _j^{(1)}$
#   with its full fold-over $\hat{\tau} _j^{(2)}$ raises the combined design to at least
#   Resolution IV:
#
# $$
# \frac{\hat{\tau} _j^{(1)} + \hat{\tau} _j^{(2)}}{2} \xrightarrow{\mathbb{E}} \tau_j + \text{(3FIs and higher)}, \qquad \frac{\hat{\tau} _j^{(1)} - \hat{\tau} _j^{(2)}}{2} \xrightarrow{\mathbb{E}} \sum_{\lvert j \triangle W \rvert = 2} s_W \tau_{j \triangle W} \tag{4.5}
# $$
#
# - **Single-factor fold-over** on factor $j^{\ast}$ (reversing only column $j^{\ast}$ in $\mathbf{X} _2$ ):
#   Every defining word $W \in \mathcal{D}$ that *contains* letter $j^{\ast}$ flips sign in
#   $\mathbf{X} _2$ and cancels from the combined $2N$ run defining subgroup $\mathcal{D}_{\text{comb}}$:
#
# $$
# \mathcal{D}_{\text{comb}} = \{W \in \mathcal{D} : j^{\ast} \notin W\}, \qquad \lvert\mathcal{D}_{\text{comb}}\rvert = 2^{p-1} \tag{4.6}
# $$
#
# Because no remaining word in $\mathcal{D}_{\text{comb}}$ contains $j^{\ast}$, multiplying
# $j^{\ast}$ by any $W \in \mathcal{D}_{\text{comb}} \setminus \{I\}$ ( $\lvert W \rvert \ge 3$ )
# produces a word of length at least $4$, and multiplying $j^{\ast}\ell$ ( $\ell \neq j^{\ast}$ ) by
# $W$ produces a word containing $j^{\ast}$ of length at least $1 + (\lvert W \rvert - 1) \ge 3$.
# Thus a single-factor fold-over on $j^{\ast}$ clears main effect $j^{\ast}$ *and every two-factor
# interaction $j^{\ast}\ell$ involving $j^{\ast}$* simultaneously.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $k, p, q = k - p$ | Total factors, number of generators, and base factorial exponent | Integers $0 \le p < k$, $N = 2^q$ |
# | $W_r, \mathcal{D}$ | Generating words and $2^p$ element defining contrast subgroup | Words over $\mathbb{Z}_2^k$ |
# | $R$ | Design resolution $\min\{\lvert W \rvert : W \in \mathcal{D} \setminus \{I\}\}$ | Integer $R \ge 3$ (Roman III, IV, V) |
# | $W(\mathcal{D}) = (A_3, \dots, A_k)$ | Fries–Hunter word-length pattern counting words of length $\ell$ | Non-negative integer tuple |
# | $\hat{\tau} _S$ | Orthogonal contrast estimator for coset $S \triangle \mathcal{D}$ | Physical response units (e.g., $\text{N/cm}$ ) |
#
# ### Worked Arithmetic Example
#
# Compare two 16-run $2^{6-2}$ fractions ( $k = 6, p = 2$, base factors `A, B, C, D`):
#
# 1. **Design 1 (`E = ABC, F = BCD`):**
#    Generating words are $W_1 = ABCE$ and $W_2 = BCDF$. Their modulo-2 product cancels $B$ and
#    $C$: $W_1 W_2 = (ABCE)(BCDF) = ADEF$. Hence $\mathcal{D}_1 = \{I, ABCE, BCDF, ADEF\}$ has
#    word-length pattern $W(\mathcal{D} _1) = (A_3, A_4, A_5, A_6) = (0, 3, 0, 0)$ —
#    **Resolution IV** and minimum aberration. Every main effect is clear (aliased only with
#    3FIs/5FIs), while the 15 two-factor interactions partition into three 2FI pairs/triples
#    (`AB = CE`, `BC = AE = DF`, etc.), leaving zero clear 2FIs.
# 2. **Design 2 (`E = AB, F = ACD`):**
#    Generating words are $W_1 = ABE$ (length 3) and $W_2 = ACDF$ (length 4), with product
#    $W_1 W_2 = BCDEF$ (length 5). Thus $W(\mathcal{D}_2) = (1, 1, 1, 0)$ — only
#    **Resolution III** (`A = BE, B = AE, E = AB`). Yet because `C, D, F` do not appear in the
#    sole 3-letter word `ABE`, main effects `C, D, F` are clear, and two-factor interactions
#    such as `DE` (`= ABD = BCEF`, aliased only with 3FI/4FI) become
#    **clear** (`DE`, `CE`, `EF`, etc.). Minimum aberration maximises worst-case protection when
#    active factors are unknown beforehand; clear-effect designs suit asymmetrical prior
#    knowledge.

# %% [markdown]
# ## 3. Inside the Algorithm: From-Scratch Derivation and Numerical Watch-Outs
#
# Below we implement $\mathbb{Z}_2^k$ subgroup generation, signed coset alias enumeration,
# word-length pattern computation, and `clear_effects` classification in 30 lines of pure Python
# and NumPy, asserting exact agreement with `engdoe.fractional`.

# %%
import itertools


def word_mult_z2(a: str, b: str) -> str:
    """Multiply two interaction words over Z_2^k (repeated factor letters cancel in pairs)."""
    return "".join(sorted(set(a) ^ set(b)))


def scratch_regular_fraction(k: int, p: int, generators: list[str]) -> dict:
    """Pure-NumPy 2^(k-p) design matrix, defining relation, word-length pattern, aliases, and clear effects."""
    q = k - p
    X_base = fa.full_factorial(q)
    cols = {chr(65 + j): X_base[:, j].copy() for j in range(q)}
    gen_words = []
    for g in generators:
        lhs, rhs = g.replace(" ", "").upper().split("=")
        sgn = -1 if rhs.startswith("-") else 1
        rhs = rhs.lstrip("+-")
        cols[lhs] = sgn * np.prod([cols[ch] for ch in rhs], axis=0)
        gen_words.append((word_mult_z2(lhs, rhs), sgn))

    X = np.column_stack([cols[chr(65 + j)] for j in range(k)])
    relation = {}
    for r_ord in range(1, p + 1):
        for combo in itertools.combinations(gen_words, r_ord):
            w, s = "", 1
            for wd, sg in combo:
                w, s = word_mult_z2(w, wd), s * sg
            relation[w] = s

    wlp = tuple(sum(1 for w in relation if len(w) == L) for L in range(3, k + 1))
    res = min(len(w) for w in relation)
    letters = [chr(65 + j) for j in range(k)]
    aliases, clear_1, clear_2 = {}, [], []
    for order in (1, 2):
        for combo in itertools.combinations(letters, order):
            ef = "".join(combo)
            al = sorted([("+" if s > 0 else "-") + word_mult_z2(ef, w) for w, s in relation.items()], key=lambda t: (len(t), t))
            aliases[ef] = al
            if not any((len(a) - 1) <= 2 for a in al):
                (clear_1 if order == 1 else clear_2).append(ef)
    return {"X": X, "relation": relation, "resolution": res, "wlp": wlp, "aliases": aliases, "clear": (clear_1, clear_2)}


sc_62 = scratch_regular_fraction(6, 2, ["E=ABC", "F=BCD"])
ref_62 = fr.design(6, 2, ["E=ABC", "F=BCD"])
cl_62 = fr.clear_effects(ref_62)

sc_62_alt = scratch_regular_fraction(6, 2, ["E=AB", "F=ACD"])
ref_62_alt = fr.design(6, 2, ["E=AB", "F=ACD"])
cl_62_alt = fr.clear_effects(ref_62_alt)

assert np.array_equal(sc_62["X"], ref_62["X"])
assert sc_62["relation"] == ref_62["relation"] and sc_62["resolution"] == 4
assert sc_62["wlp"] == (0, 3, 0, 0) == fr.search_generators(6, 2)[0]["wlp"]
assert sc_62["aliases"] == ref_62["aliases"]
assert sc_62["clear"] == (cl_62["main_effects"], cl_62["two_factor"]) == (list("ABCDEF"), [])
assert sc_62_alt["clear"] == (cl_62_alt["main_effects"], cl_62_alt["two_factor"])
print(f"Minimum-aberration 2^(6-2) WLP = {sc_62['wlp']}, clear main = {sc_62['clear'][0]}, clear 2FI = {sc_62['clear'][1]}")
print(f"Asymmetric Res-III 2^(6-2) WLP = {sc_62_alt['wlp']}, clear main = {sc_62_alt['clear'][0]}, clear 2FI = {sc_62_alt['clear'][1]}")

# %% [markdown]
# > **Numerical Watch-Outs:**
# > - **Rank deficiency when passing aliased columns to ordinary least squares:**
# >   On a $2^{7-3}_{\mathrm{IV}}$ fraction (`E = ABC, F = BCD, G = ACD`), columns `AD`, `CG`, and
# >   `EF` are *identical* vectors in $\{-1, +1\}^{16}$. Passing `["A", "D", "AD", "CG"]` to
# >   `linmod.fit` triggers `LinAlgError: Design matrix is rank-deficient` via SVD rank detection.
# >   Fit at most one representative per estimable coset until fold-over runs split the coset.
# > - **Complementary fraction signs:**
# >   In the alternate fraction $D = -ABC$ (versus $D = +ABC$ ), the defining word is $I = -ABCD$ (`relation["ABCD"] == -1`),
# >   so the contrast on column `A` estimates $\tau_A - \tau_{BCD}$ (*difference*, not sum) and
# >   `AC` estimates $\tau_{AC} - \tau_{BD}$. Averaging and differencing complementary half-fractions
# >   recovers the full factorial exactly because the opposite signs cancel.
# > - **Generator search starvation if 2-letter generators are enumerated first:**
# >   For $k = 8, p = 4$ ( $16$ runs), enumerating 2-letter combinations first wastes thousands of
# >   candidates on Resolution III designs before reaching the Resolution IV parity design
# >   (`E=BCD, F=ACD, G=ABD, H=ABC`, $W = (0, 14, 0, 0, 0, 1)$ ). `fr.search_generators` enumerates
# >   longest and odd-length base words first so high-resolution designs are found immediately.
#
# ## 4. Library Workflow and Publication Visuals
#
# ### Verifying Coset Expectation on $2^{4-1}_{\mathrm{IV}}$ and Screening the Coating Line (`screening_2k7_3.csv`)
#
# We first confirm equation (4.2) to machine precision by extracting the $I = +ABCD$ principal
# half-fraction from Montgomery's $2^4$ filtration benchmark and comparing its 7 contrasts against
# the exact pairwise sums of the 15 full-factorial effects. Next we analyse the 19-run industrial
# coating-line screen `screening_2k7_3.csv` ( $2^{7-3}_{\mathrm{IV}}$ with `E=ABC, F=BCD, G=ACD`
# plus 3 centre runs), check centre-point curvature, identify active cosets via Lenth's method,
# and verify Box–Hunter projectivity onto `(A, D, F)` via `fr.projection`.

# %%
mf = models.montgomery_filtration()
X4, y4 = mf["X"], mf["y"]
mask_half = np.prod(X4, axis=1) == 1
e_half = fa.effects(X4[mask_half][:, :3], y4[mask_half])
e_full = fa.effects(X4, y4)
full_map = dict(zip(e_full["names"], e_full["effects"]))

for nm_b, est_h in zip(e_half["names"][1:], e_half["effects"][1:]):
    partner = word_mult_z2(nm_b, "ABCD")
    assert np.isclose(est_h, full_map[nm_b] + full_map[partner], atol=1e-12)

# Analyse the 19-run 2^(7-3)_IV coating adhesion dataset
scr_df = pd.read_csv(datasets.path("screening_2k7_3.csv"), comment="#")
f16 = scr_df[scr_df.run <= 16]
c3 = scr_df[scr_df.run > 16]
Xs = f16[list("ABCDEFG")].to_numpy(dtype=float)
ys = f16["adhesion"].to_numpy(dtype=float)
yc_s = c3["adhesion"].to_numpy(dtype=float)

d73 = fr.design(7, 3, ["E=ABC", "F=BCD", "G=ACD"])
assert np.array_equal(Xs.astype(int), d73["X"])
assert d73["resolution"] == 4 and d73["word_length_pattern"] == {4: 7}

# Project onto base columns A..D to obtain the 15 orthogonal non-intercept coset contrasts
eb_s = fa.effects(Xs[:, :4], ys)


def coset_label(word: str, rel: dict) -> str:
    members = sorted({word} | {word_mult_z2(word, w) for w in rel}, key=lambda t: (len(t), t))
    short = [m for m in members if len(m) <= 2]
    return " + ".join(short) if short else f"{members[0]} (+3FIs)"


coset_names = [coset_label(nm, d73["relation"]) for nm in eb_s["names"][1:]]
L_coat = fa.lenth(eb_s["effects"][1:], coset_names)
curv_coat = fa.curvature_test(Xs, ys, yc_s)

# Verify Resolution IV -> projects onto active triple (A, D, F) as a doubly replicated 2^3 full factorial
X_proj = fr.projection(d73, ["A", "D", "F"])
_, counts_proj = np.unique(X_proj, axis=0, return_counts=True)
assert len(counts_proj) == 8 and np.all(counts_proj == 2)

rows_coat = sorted(
    zip(coset_names, eb_s["effects"][1:], L_coat["t"], L_coat["active"], L_coat["active_sme"]),
    key=lambda r: -abs(r[1]),
)
table(
    [(nm, val, tv, "Yes" if act else "No", "Yes" if act_s else "No") for nm, val, tv, act, act_s in rows_coat],
    ["Estimable Coset (<= 2FI members)", "Contrast (N/cm)", "Lenth t", "Beyond ME", "Beyond SME"],
    fmt="%.2f",
)
print(
    f"\nLenth PSE = {L_coat['pse']:.2f} N/cm, ME = {L_coat['me']:.2f} N/cm, SME = {L_coat['sme']:.2f} N/cm.\n"
    f"Centre-point curvature: corner mean {ys.mean():.2f} vs centre mean {yc_s.mean():.2f} N/cm "
    f"(F = {curv_coat['F']:.2f}, p = {curv_coat['p']:.3f})."
)

# %% [markdown]
# #### How to Read This Fractional-Factorial Coset Table
#
# Reading a fractional-factorial screening table differs from a full factorial in two essential
# ways that every self-learner should trace across the 15 rows above:
#
# 1. **Why rows list single letters alongside three-pair sums:** Because `screening_2k7_3.csv` is a
#    Resolution IV $2^{7-3}_{\mathrm{IV}}$ design (7 defining words of length 4), all seven main
#    effects — web tension `A`, drying-zone temperature `B`, primer concentration `C`, UV cure dose
#    `D`, line speed `E`, nip pressure `F`, and corona pretreatment `G` — appear **alone** in the
#    `<= 2FI members` column (their seven hidden aliases are 3-factor and higher interactions). By
#    contrast, the $\binom{7}{2} = 21$ two-factor interactions partition into **seven 3-term alias
#    chains** (`AD + CG + EF`, `AB + CE + FG`, etc.), while the 15th degree of freedom
#    `ABD (+3FIs)` estimates a coset composed purely of 3-factor and 4-factor interactions.
# 2. **Four unmistakable signals versus two borderline `ME`-only contrasts:** Four cosets tower far
#    above the Simultaneous Margin of Error $\mathrm{SME} = 1.15\text{ N/cm}$ with `Lenth t` ratios
#    between $26$ and $35$: `AD + CG + EF` ( $+7.65\text{ N/cm}$ ), web tension `A`
#    ( $+7.12\text{ N/cm}$ ), UV cure dose `D` ( $-5.98\text{ N/cm}$ ), and nip pressure `F`
#    ( $+5.86\text{ N/cm}$ ). Now look carefully at rows 5 and 6, which clear individual
#    $\mathrm{ME} = 0.57\text{ N/cm}$ (`Beyond ME = Yes`) yet stop short of $\mathrm{SME} = 1.15\text{ N/cm}$
#    (`Beyond SME = No`): drying-zone temperature `B = +1.14 N/cm` (sitting right on the
#    $\mathrm{SME}$ doorstep, representing a modest candidate secondary effect worth monitoring)
#    and the all-3FI coset `ABD (+3FIs) = -0.59 N/cm` (barely clearing $\mathrm{ME} = 0.57\text{ N/cm}$ ).
#    Why did an inert 3FI coset slip past `ME`? When screening $m = 15$ independent contrasts at
#    individual $\alpha = 0.05$, roughly $15 \times 0.05 = 0.75$ pure-noise contrasts per campaign
#    are expected to exceed `ME` by random chance alone — illustrating concretely why `SME` is the
#    proper familywise gatekeeper against chasing phantom high-order noise.

# %%
fig, axes = figure(1, 2)

# Panel (a): Half-normal screening plot of the 15 cosets in screening_2k7_3.csv
hn_c = fa.half_normal(eb_s["effects"][1:], coset_names)
q_c, abs_c, nm_c = hn_c["quantiles"], hn_c["abs_effects"], hn_c["names"]
big4 = abs_c > L_coat["sme"]
q_ray = np.linspace(0.0, 2.25, 40)

axes[0].plot(q_ray, L_coat["pse"] * q_ray, "--", color=COLORS["muted"], lw=1.3, label=f"PSE ray ({L_coat['pse']:.2f} N/cm)")
axes[0].axhline(L_coat["sme"], color=COLORS["plum"], ls=":", lw=1.15, label=f"SME = {L_coat['sme']:.2f} N/cm")
axes[0].scatter(q_c[~big4], abs_c[~big4], color=COLORS["cobalt"], s=30, zorder=3, label="Noise / minor cosets")
axes[0].scatter(q_c[big4], abs_c[big4], color=COLORS["crimson"], marker="s", s=38, zorder=4, label="Dominant cosets (> SME)")

lbl_offsets = {"F": (-0.12, 0.45), "D": (-0.06, -0.78), "A": (-0.10, 0.48), "AD + CG + EF": (-0.52, 0.55)}
for qv, av, nm in zip(q_c[big4], abs_c[big4], [n for n, b in zip(nm_c, big4) if b]):
    dx, dy = lbl_offsets.get(nm, (-0.15, 0.4))
    axes[0].text(qv + dx, av + dy, nm, fontsize=7.8, fontweight="bold", color=COLORS["crimson"])

axes[0].set_xlabel("Half-normal quantile $q_i^{\\mathrm{HN}}$ (-)")
axes[0].set_ylabel("Absolute coset effect $|\\hat{\\tau}_S|$ (N/cm)")
axes[0].set_xlim(0.0, 2.35)
axes[0].set_ylim(-0.5, 10.6)
axes[0].legend(loc="upper left", fontsize=7.3)
panel_label(axes[0], "(a)", "Coating $2^{7-3}_{\\mathrm{IV}}$ coset screen")

# Panel (b): Projected 2^3 interaction profile in (A, D) stratified by F (r = 2 replicates per corner)
for f_lv, col_f, mk_f, ls_f in ((-1, COLORS["cobalt"], "o", "--"), (1, COLORS["crimson"], "s", "-")):
    for d_lv, al_d in ((-1, 0.55), (1, 1.0)):
        means_adf = [
            ys[(X_proj[:, 0] == a_lv) & (X_proj[:, 1] == d_lv) & (X_proj[:, 2] == f_lv)].mean()
            for a_lv in (-1, 1)
        ]
        lbl = f"$D = {d_lv:+d}, F = {f_lv:+d}$"
        axes[1].plot(
            [-1.0, 1.0],
            means_adf,
            marker=mk_f,
            ls="-" if d_lv == 1 else "--",
            lw=1.7,
            color=col_f,
            alpha=al_d,
            label=lbl,
        )
axes[1].scatter([0.0] * len(yc_s), yc_s, color=COLORS["ink"], marker="D", s=28, zorder=5, label="Centre runs")
axes[1].set_xticks([-1.0, 0.0, 1.0])
axes[1].set_xticklabels(["-1 (Low)", "0 (Centre)", "+1 (High)"])
axes[1].set_xlabel("Web tension $x_A$ (coded)")
axes[1].set_ylabel("Coating peel adhesion (N/cm)")
axes[1].set_xlim(-1.25, 1.25)
axes[1].set_ylim(35.0, 61.0)
axes[1].legend(loc="lower right", fontsize=6.9, ncol=2)
panel_label(axes[1], "(b)", "Projected $2^3$ profiles in (A, D, F)")

show_figure(fig, "ch04_coating_screen_aliasing")

# %% [markdown]
# ### Full Fold-Over versus Single-Factor Fold-Over De-Aliasing
#
# To see how sequential fold-over breaks aliasing algebraically, consider the saturated 8-run
# $2^{7-4}_{\mathrm{III}}$ fraction (`D = AB, E = AC, F = BC, G = ABC`), where every main effect
# is fully correlated ( $\lvert r \rvert = 1$ ) with three two-factor interactions. Calling
# `fr.fold_over(d7)` appends $-\mathbf{X}$ (8 new runs, 16 total) and clears *all* 7 main effects
# from *all* 21 two-factor interactions ( $\max \lvert r_{\text{main, 2FI}} \rvert = 0$ ). Calling
# `fr.fold_over(d7, "A")` reverses *only* column `A` in the second 8-run block: as proved in
# equation (4.6), Factor `A` and all six interactions involving `A` (`AB, AC, AD, AE, AF, AG`)
# become completely orthogonal to every other main effect and 2FI. Likewise, folding the 16-run
# $2^{7-3}_{\mathrm{IV}}$ coating design on `"A"` splits the ambiguous `AD + CG + EF` chain into
# an isolated, clear `AD` column and `CG + EF`.

# %%
d74 = fr.design(7, 4, ["D=AB", "E=AC", "F=BC", "G=ABC"])
M8, names8 = fa.model_matrix(d74["X"], 2)
R8_m_2fi = np.abs(np.corrcoef(M8[:, 1:].T)[:7, 7:])

X16_full = fr.fold_over(d74)
M16_full, _ = fa.model_matrix(X16_full, 2)
R16_full_m_2fi = np.abs(np.corrcoef(M16_full[:, 1:].T)[:7, 7:])

X16_A = fr.fold_over(d74, "A")
M16_A, names_A = fa.model_matrix(X16_A, 2)
C16_A = np.abs(np.corrcoef(M16_A[:, 1:].T))
R16_A_m_2fi = C16_A[:7, 7:]

# Verify equation (4.5) and equation (4.6) correlation zeros
assert np.isclose(R16_full_m_2fi.max(), 0.0, atol=1e-12)
assert np.isclose(R16_A_m_2fi[0, :].max(), 0.0, atol=1e-12)
a_2fi_indices = [j for j, nm in enumerate(names_A[1:]) if len(nm) == 2 and "A" in nm]
for idx_a2 in a_2fi_indices:
    off_diag = np.delete(C16_A[idx_a2, :], idx_a2)
    assert np.isclose(off_diag.max(), 0.0, atol=1e-12)

# Verify single-factor fold-over on "A" for the 2^(7-3)_IV coating design clears AD from CG and EF
X32_coat_A = fr.fold_over(d73, "A")
M32_coat, n32 = fa.model_matrix(X32_coat_A, 2)
i_ad, i_cg, i_ef = n32.index("AD"), n32.index("CG"), n32.index("EF")
assert np.isclose(M32_coat[:, i_ad] @ M32_coat[:, i_cg], 0.0, atol=1e-12)
assert np.isclose(M32_coat[:, i_ad] @ M32_coat[:, i_ef], 0.0, atol=1e-12)

print(
    f"8-run 2^(7-4)_III: {int(np.sum(R8_m_2fi > 0.99))} unit main-by-2FI alias links (3 per main effect).\n"
    f"16-run full fold-over: max |corr(main, 2FI)| = {R16_full_m_2fi.max():.2f} (all 7 main effects clear).\n"
    f"16-run fold-over on A: max |corr(A, all 2FIs)| = {R16_A_m_2fi[0, :].max():.2f}, and all 6 A* 2FIs are 100 % clear."
)

# %%
fig, axes = figure(1, 2)

# Panel (a): 7 x 21 |correlation| heatmap between main effects and 2FIs in saturated 2^(7-4)_III
two_fi_labels = names8[8:]
main_labels = names8[1:8]

im0 = axes[0].imshow(R8_m_2fi, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
cb0 = fig.colorbar(im0, ax=axes[0], ticks=[0.0, 0.5, 1.0], fraction=0.046, pad=0.04)
cb0.set_label("$|r|$ (-)", fontsize=8.2)
axes[0].set_yticks(np.arange(7))
axes[0].set_yticklabels(main_labels, fontsize=8.0)
axes[0].set_xticks(np.arange(21))
axes[0].set_xticklabels(two_fi_labels, rotation=90, fontsize=6.2)
axes[0].minorticks_off()
axes[0].set_xlabel("Two-factor interaction columns (21 pairs)")
axes[0].set_ylabel("Main-effect column")
panel_label(axes[0], "(a)", "$2^{7-4}_{\\mathrm{III}}$ main vs 2FI aliasing")

# Panel (b): 7 x 21 |correlation| heatmap after single-factor fold-over on Factor A
im1 = axes[1].imshow(R16_A_m_2fi, cmap=JOSEY_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
cb1 = fig.colorbar(im1, ax=axes[1], ticks=[0.0, 0.5, 1.0], fraction=0.046, pad=0.04)
cb1.set_label("$|r|$ (-)", fontsize=8.2)
axes[1].set_yticks(np.arange(7))
axes[1].set_yticklabels(main_labels, fontsize=8.0)
axes[1].set_xticks(np.arange(21))
axes[1].set_xticklabels(two_fi_labels, rotation=90, fontsize=6.2)
axes[1].minorticks_off()
axes[1].set_xlabel("Two-factor interaction columns (21 pairs)")
axes[1].set_ylabel("Main-effect column")
panel_label(axes[1], "(b)", "After single-factor fold-over on A")

show_figure(fig, "ch04_foldover_correlation_dealiasing")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Half-normal coset screen (`screening_2k7_3.csv`, synthetic coating dataset):**
#   Of the 15 orthogonal contrasts in the 16-run $2^{7-3}_{\mathrm{IV}}$ screen, 11 hug the low
#   noise slope ( $\mathrm{PSE} = 0.22\text{ N/cm}$ ) while four stand far above
#   $\mathrm{SME} = 1.15\text{ N/cm}$: main effects `A`, `D`, `F`, and the three-2FI alias chain
#   `AD + CG + EF`. Because `A` and `D` are dominant main effects while `C, E, G` lie near the
#   noise floor, strong effect heredity points strongly toward `AD`, though algebra alone cannot
#   rule out `CG` or `EF` without follow-up runs.
# - **Figure 1(b) — Projected three-factor interaction geometry and centre runs:**
#   Projecting onto `(A, D, F)` exhibits two parallel planes separated by nip pressure `F`
#   ( $+5.86\text{ N/cm}$ ) and a steep fan-out between `D = -1` (dashed) and `D = +1` (solid): at
#   high UV cure dose `D = +1`, low web tension `A = -1` causes severe embrittlement and peel
#   failure ( $\sim 38\text{ N/cm}$ ), whereas high web tension `A = +1` restores $57.7\text{ N/cm}$
#   adhesion. The three black diamond centre runs average $50.83\text{ N/cm}$, sitting right on top
#   of the 16-corner grand mean ( $50.25\text{ N/cm}$, $F = 0.27$, $p = 0.658$ ) and confirming
#   zero pure quadratic curvature across the operating window.
# - **Figure 2(a,b) — Exact correlation matrices before and after single-factor fold-over:**
#   In the 8-run $2^{7-4}_{\mathrm{III}}$ fraction (Panel a), every row contains three carmine
#   blocks ( $\lvert r \rvert = 1.0$ ): `A` is indistinguishable from `BD, CE, FG`. Appending 8
#   runs with only `A` reversed (Panel b) turns the entire top row `A` and all six `A*` columns
#   (`AB` through `AG`, leftmost six columns) uniformly plum ( $\lvert r \rvert = 0.0$ ), isolating
#   `A` and every interaction with `A` while leaving two carmine aliases per remaining factor.
#
# ## 5. Engineering Interpretation, Failure Modes, Summary, and Self-Check
#
# ### Practical Failure Modes and Diagnostic Checks
#
# | Failure Mode | Physical / Analytical Cause | Consequence | Preventive Action / Diagnostic Check |
# | :--- | :--- | :--- | :--- |
# | **Treating Resolution III main effects as interaction-free** | Active `AB` interaction exists in $2^{7-4}_{\mathrm{III}}$ where `D = AB` | `AB` masquerades 100 % as a phantom main effect of inert factor `D` (Exercise 2) | Prefer Resolution IV ( $k \le N/2$ ) whenever budget permits, or budget an immediate fold-over block |
# | **Assigning an aliased 2FI chain by software default label** | Reporting `AB` when the coset actually estimates `AB + CE` | Adjusts the wrong factor pair in plant scale-up if `CE` was the true mechanism | Print full cosets via `fr.alias_table(d)` and cross-check against effect heredity and physical mechanism |
# | **Using a full fold-over on a Resolution IV design** | Reversing *all* signs of an even-word design ( $I = ABCD$ ) | $(-1)^4 = +1$ leaves every 4-letter word intact; replicates the *exact same* aliases instead of breaking them | To break 2FI=2FI chains in a Resolution IV design, fold over on **one single factor** (`fr.fold_over(d, "A")`) |
# | **Dropping both parents of a suspicious 2FI chain prematurely** | Eliminating `C, E, G` before verifying `AD` vs `CG` vs `EF` | Irreversibly freezes `C, E, G` if strong heredity failed (e.g., azeotropic or stoichiometric cancellation) | Run a single-factor fold-over or 2–4 D-optimal de-aliasing runs (Chapter 11) when stakes are high |
#
# ### Key Takeaways
#
# - **Defining relations govern aliasing before data exist:** In a $2^{k-p}$ regular fraction, $p$
#   generators induce $2^p - 1$ defining words and partition all $2^k - 1$ effects into
#   $2^{k-p} - 1$ orthogonal cosets of size $2^p$.
# - **Resolution sets global separation; minimum aberration refines ties:** Resolution III aliases
#   main effects with 2FIs; Resolution IV clears all main effects of 2FIs; Resolution V clears all
#   main effects and 2FIs of one another. Among designs of equal resolution, minimum aberration
#   minimises the count of shortest words $A_R$.
# - **Projectivity turns sequential screening into replication:** Eliminating inert factors from a
#   Resolution $R$ screen automatically yields a replicated full factorial in any $(R - 1)$ active
#   variables.
# - **Match the fold-over to the resolution:** Full fold-over ( $\mathbf{X} _2 = -\mathbf{X} _1$ )
#   upgrades Resolution III to Resolution IV; single-factor fold-over breaks 2FI=2FI chains inside
#   Resolution IV designs (and isolates one focal factor + its 2FIs in Resolution III).
#
# ### Self-Check Questions
#
# <details>
# <summary><strong>Self-Check Question 1: Why does running a full fold-over (reversing all four factor signs) on a 2^(4-1)_IV design with I = +ABCD NOT separate AC from BD?</strong></summary>
#
# In the original 8 runs, $x_A x_B x_C x_D = +1$. When all four signs are reversed simultaneously,
# $(-x_A)(-x_B)(-x_C)(-x_D) = (-1)^4 x_A x_B x_C x_D = +1$. Thus the reversed runs satisfy the
# *identical* even-length defining relation $I = +ABCD$ and merely replicate the original half-fraction,
# leaving `AC` and `BD` 100 % aliased. Reversing a **single** factor (such as `A` alone) produces
# the complementary half-fraction $I = -ABCD$, which cancels $ABCD$ from the combined 16-run
# design and recovers the full $2^4$ factorial.
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 2: What is the smallest regular 2^(k-p) run count capable of achieving Resolution IV for k = 6 factors, and how many defining words does it have?</strong></summary>
#
# By equation (4.3), Resolution IV requires $k \le 2^{q-1}$, so $6 \le 2^{q-1} \implies 2^{q-1} \ge 6 \implies q - 1 = 3 \implies q = 4$,
# requiring $N = 2^4 = 16$ runs (a $2^{6-2}_{\mathrm{IV}}$ quarter-fraction, verified by
# `fr.runs_needed(6, 4) == 16`). With $p = 2$ generators, its defining relation contains
# $2^2 - 1 = 3$ non-identity words (`ABCE, BCDF, ADEF` in the minimum-aberration choice).
# </details>

# %% [markdown]
# <details>
# <summary><strong>Self-Check Question 3: A 16-run 2^(5-1)_V half-fraction is built using generator E = ABCD. Which effects are clear in this design?</strong></summary>
#
# With $p = 1$, the defining subgroup has only one non-identity word, $I = ABCDE$ (length $R = 5$ ).
# Every main effect is aliased solely with a 4-factor interaction (e.g., `A = BCDE`), and every
# two-factor interaction is aliased solely with a 3-factor interaction (e.g., `AB = CDE`).
# Therefore **all 5 main effects and all 10 two-factor interactions are clear** (`15` clear terms
# estimated across the `15` non-intercept degrees of freedom).
# </details>
#
# ## 6. Exercises and References
#
# Complete worked solutions with verification assertions and diagnostic plots are available in
# [Worked Solutions](../solutions/04_solutions.ipynb).
#
# 1. **[Verify] Generator choice and minimum aberration for an eight-run five-factor quarter-fraction:**
#    Construct the 8-run $2^{5-2}$ design with generators `["D=AB", "E=AC"]` via `fr.design(5, 2, ["D=AB", "E=AC"])`,
#    verify its three-word defining relation, word-length pattern $W = (A_3, A_4, A_5)$, and main-effect
#    alias chains. Then run `fr.search_generators(5, 2)` and `fr.runs_needed(5, 4)` to prove
#    computationally why no 8-run regular fraction for 5 factors can exceed Resolution III ( $W = (2, 1, 0)$
#    is optimal across all generator choices) and confirm that reaching Resolution IV requires 16 runs.
# 2. **[Diagnose] Phantom main-effect discovery in Resolution III and de-aliasing via fold-over:**
#    On the saturated 8-run $2^{7-4}_{\mathrm{III}}$ design (`["D=AB", "E=AC", "F=BC", "G=ABC"]`),
#    simulate a reactor process whose true mean depends *only* on Factors `A` and `B` with a strong
#    synergistic interaction: $y = 50 + 5 x_A + 4 x_B + 6 x_A x_B + \varepsilon$ ( $\sigma = 0.4$,
#    Factors `C..G` strictly inert with zero true coefficients). Show on the 8-run analysis that
#    inert Factor `D` exhibits a phantom full effect near $+12.0$ — *larger* than either genuine
#    main effect `A` ( $+10.0$ ) or `B` ( $+8.0$ ). Then append the full fold-over (`fr.fold_over`) to
#    reach 16 runs, fit `["I", "A", "B", "D", "AB"]`, and assert that `D` collapses within $\pm 0.8$
#    of zero while `AB` recovers $+12.0$ within $\pm 0.8$.
# 3. **[Extend] From-scratch signed coset `alias_structure` builder for arbitrary signed generators:**
#    Write a standalone pure-Python function `alias_structure_scratch(generators, k, max_order=2)`
#    that parses signed generator strings (including negative generators such as `["E=-ABC", "F=+BCD"]`),
#    expands all $2^p - 1$ signed words of the defining relation over $\mathbb{Z}_2^k$, and returns
#    the sorted signed alias dictionary for all effects up to `max_order`. Verify exact dictionary
#    equality against `fr.design(6, 2, gens)["aliases"]` for both `["E=ABC", "F=BCD"]` and the
#    mixed-sign fraction `["E=-ABC", "F=BCD"]`.
#
# ### References
#
# - Box, G. E. P., & Hunter, J. S. (1961). The $2^{k-p}$ fractional factorial designs, Parts I and
#   II. *Technometrics*, 3(3), 311–351; 3(4), 449–458.
# - Fries, A., & Hunter, W. G. (1980). Minimum aberration $2^{k-p}$ designs. *Technometrics*,
#   22(4), 601–608.
# - Montgomery, D. C. (2017). *Design and Analysis of Experiments* (9th ed., Ch. 8). Wiley.
# - Wu, C. F. J., & Hamada, M. S. (2021). *Experiments: Planning, Analysis, and Optimization*
#   (3rd ed., Chs. 5–6). Wiley.
