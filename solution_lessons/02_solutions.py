# %% [markdown]
# # 02 · Worked Solutions — Unreplicated Designs: Effect Sparsity, Lenth's Method, and Bayesian Screening
#
# These self-study worked solutions accompany the end-of-chapter exercises in
# [Chapter 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb). Each solution restates the
# engineering objective and solution strategy, walks through every intermediate algebraic step,
# provides annotated code with executable assertions, and explains how to read both the printed
# diagnostics and the verification figure panels.

# %%
from engdoe import analysis, factorial as fa, models, special as sf

# %% [markdown]
# ## Exercise 1 — [Verify] Small-Sample Conservatism of Lenth's Method on an Unreplicated $2^3$
#
# ### Problem Goal and Engineering Strategy
#
# We apply `fa.lenth` and `analysis.box_meyer_posteriors` to the unreplicated 8-run Box, Hunter, and
# Hunter pilot-plant experiment (`models.bhh_pilot_plant()`, $m = 2^3 - 1 = 7$ non-intercept
# contrasts ) to understand why Lenth's frequentist cutoffs become conservative on tiny 8-run
# designs.
#
# Our three-step strategy is: (1) compute $s_0$, the $2.5 s_0$ trimming gate, $\mathrm{PSE}$,
# $\mathrm{ME}$, and $\mathrm{SME}$ by hand on the 7 pilot-plant contrasts; (2) verify our manual
# figures against `fa.lenth` and compare the fractional Student quantile $t_{0.975, 7/3}$ against a
# 16-run design's $t_{0.975, 5}$; and (3) reconcile why Feed Concentration `C` ( $-5.0\text{ \%}$ )
# misses Lenth's $\mathrm{ME}$ while receiving an intermediate Box–Meyer active posterior near
# $0.52$.
#
# ### Step-by-Step Mathematical Derivation
#
# On the 8-run pilot-plant dataset, the seven full factorial contrasts (for `T, C, K, TC, TK, CK, TCK`)
# are $[+23.0, -5.0, +1.5, +1.5, +10.0, 0.0, +0.5]\text{ \%}$. Sorting their absolute magnitudes
# from smallest to largest gives:
#
# $$
# \lvert\mathbf{c}\rvert_{(1:7)} = [0.0, 0.5, 1.5, 1.5, 5.0, 10.0, 23.0]\text{ \%}
# $$
#
# 1. **Stage-1 untrimmed median scale** $s_0$: For $m = 7$, the sample median is the 4th ordered
#    magnitude, $\lvert c \rvert _{(4)} = 1.50\text{ \%}$, giving
#    $s_0 = 1.5 \times 1.50 = 2.25\text{ \%}$.
# 2. **Stage-2 trimmed Pseudo Standard Error:** The trimming threshold
#    $2.5 s_0 = 2.5 \times 2.25 = 5.625\text{ \%}$ expels `TK` ( $10.0\text{ \%}$ ) and `T`
#    ( $23.0\text{ \%}$ ), leaving the five contrasts $[0.0, 0.5, 1.5, 1.5, 5.0]\text{ \%}$ (note
#    that `C` at $5.0\text{ \%} < 5.625\text{ \%}$ remains inside the trimmed pool). The median of
#    these 5 remaining values is the 3rd value, $1.50\text{ \%}$, so
#    $\mathrm{PSE} = 1.5 \times 1.50 = 2.25\text{ \%}$.
# 3. **Fractional-df Student tail inflation:** Lenth assigns effective degrees of freedom
#    $d = m / 3 = 7 / 3 \approx 2.3333$. At $\alpha = 0.05$:
#    - The individual two-sided quantile is $t_{0.975, 7/3} = 3.7641$, compared with
#      $t_{0.975, 5} = 2.5706$ for a 16-run design ( $m = 15, d = 5$ ) — a **46.4 % wider**
#      critical multiplier, pushing $\mathrm{ME} = 3.7641 \times 2.25 = 8.469\text{ \%}$.
#    - The simultaneous Šidák upper quantile $\gamma = (1 + 0.95^{1/7}) / 2 = 0.996344$ reaches far
#      into the heavy $d = 2.33$ tail to $t_{\gamma, 7/3} = 9.0083$, driving
#      $\mathrm{SME} = 9.0083 \times 2.25 = 20.269\text{ \%}$.

# %%
bhh = models.bhh_pilot_plant()
e_bhh = fa.effects(bhh["X"], bhh["y"])
bhh_names = ["T", "C", "K", "TC", "TK", "CK", "TCK"]

# Evaluate frequentist Lenth margins and Bayesian Box-Meyer active posteriors on m = 7 contrasts
L_bhh = fa.lenth(e_bhh["effects"][1:], bhh_names)
bm_bhh = analysis.box_meyer_posteriors(e_bhh["effects"][1:], bhh_names)

mult_7 = float(L_bhh["me"] / L_bhh["pse"])
mult_15 = float(sf.t_ppf(0.975, 15.0 / 3.0))

assert np.isclose(L_bhh["pse"], 2.25, atol=1e-12)
assert np.isclose(L_bhh["me"], 8.4693, atol=1e-3)
assert np.isclose(L_bhh["sme"], 20.2687, atol=1e-3)
assert [nm for nm, act in zip(bhh_names, L_bhh["active"]) if act] == ["T", "TK"]
assert [nm for nm, act in zip(bhh_names, L_bhh["active_sme"]) if act] == ["T"]
assert (mult_7 / mult_15) > 1.46

table(
    [
        (nm, val, t_v, "Yes" if a_me else "No", "Yes" if a_sme else "No", p_bm)
        for nm, val, t_v, a_me, a_sme, p_bm in zip(
            bhh_names, e_bhh["effects"][1:], L_bhh["t"], L_bhh["active"], L_bhh["active_sme"], bm_bhh["posterior"]
        )
    ],
    ["Term", "Effect (%)", "Lenth t", "Beyond ME", "Beyond SME", "Box-Meyer P"],
    fmt="%.3f",
)
print(
    f"Critical multiplier ME/PSE: {mult_7:.3f} on d = 2.33 df vs {mult_15:.3f} on d = 5.00 df "
    f"(+{100.0 * (mult_7 / mult_15 - 1.0):.1f} %)."
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Reading across the seven rows of the pilot-plant screening table highlights why unreplicated
# 8-run screens demand careful engineering judgment:
#
# - **`Beyond ME` and `Beyond SME` columns:** Only Temperature `T` ( $+23.000\text{ \%}$,
#   `Lenth t = +10.222` ) clears both $\mathrm{ME} = 8.469\text{ \%}$ and $\mathrm{SME} = 20.269\text{ \%}$.
#   The genuine `TK` catalyst-by-temperature synergy ( $+10.000\text{ \%}$, `Lenth t = +4.444` )
#   clears $\mathrm{ME}$ (`Yes`) yet falls short of $\mathrm{SME}$ (`No`), while Concentration `C`
#   ( $-5.000\text{ \%}$, `Lenth t = -2.222` ) misses even $\mathrm{ME}$ because $d = 2.33\text{ df}$
#   demands $\lvert t \rvert > 3.764$.
# - **Why `Box-Meyer P` adds nuance (`0.515` on `C`):** Whereas Lenth's binary cutoff labels `C`
#   flatly `"No"`, Box–Meyer numerical marginalisation compares $-5.000\text{ \%}$ against the four
#   tightly clustered small contrasts ( $0.0$ to $1.5\text{ \%}$ ) and assigns `T` ( $P = 0.978$ ),
#   `TK` ( $P = 0.843$ ), and an inconclusive candidate posterior **`P = 0.515`** ( $0.52$ ) on
#   Concentration `C` — signaling that `C` is roughly 50–50 between a moderate real effect and tail
#   noise. Whenever an industrial campaign is restricted to an 8-run $2^3$ or $2^{k-p}$ design,
#   appending 3 to 4 replicated centre runs provides independent pure-error degrees of freedom that
#   avoid the $d = 2.33$ Student-tail penalty altogether.
#
# ---
#
# ## Exercise 2 — [Diagnose] Breakdown of Lenth's $\mathrm{PSE}$ Under Violated Effect Sparsity
#
# ### Problem Goal and Engineering Strategy
#
# Lenth's estimator relies on **effect sparsity** — that the majority of orthogonal contrasts are
# inert zero-mean noise. To diagnose what fails when a system is effect-dense, we simulate $500$
# unreplicated 16-run $2^4$ experiments (batch noise $\sigma = 1.0$, true contrast standard error
# $\sigma_{\text{eff}} = 2(1.0) / \sqrt{16} = 0.50$ ) under two regimes:
#
# - **Sparse baseline** ( $k_{\text{act}} = 2$ of $15$ active ): Two true full effects drawn
#   uniformly from $\pm [4.0, 8.0]$ ( $8$ to $16$ true standard errors).
# - **Dense breakdown regime** ( $k_{\text{act}} = 8$ of $15$ active ): Eight true full effects
#   drawn from the same large range $\pm [4.0, 8.0]$.
#
# Our strategy is to (1) prove via order-statistic counting why $k_{\text{act}} > \lfloor m / 2 \rfloor$
# guarantees contamination of the initial median $s_0$, (2) simulate 500 campaigns per regime and
# assert both $\mathrm{PSE}$ inflation and power collapse, and (3) state the diagnostic remedy.
#
# ### Step-by-Step Mathematical Derivation
#
# Among $m = 15$ sorted absolute contrasts $\lvert c \rvert _{(1)} \le \dots \le \lvert c \rvert _{(15)}$,
# the untrimmed median is the 8th order statistic $\lvert c \rvert _{(8)}$.
#
# - When $k_{\text{act}} = 2$, $m - k_{\text{act}} = 13$ contrasts are pure noise
#   $\lvert \mathcal{N}(0, 0.50^2) \rvert$. Even if both active effects sit at the very top (ranks
#   14 and 15), rank 8 is the 8th smallest of 13 half-normal draws (close to the 60th
#   percentile rather than the 50th), so $s_0$ rises only slightly above $0.50$, the gate
#   $2.5 s_0 \approx 1.5$ trims both active effects ( $\ge 4.0$ ) cleanly, and $\mathrm{PSE}$
#   estimates $\sigma_{\text{eff}} = 0.50$ accurately.
# - When $k_{\text{act}} = 8$, only $15 - 8 = 7$ inert contrasts exist in the entire experiment.
#   By the pigeonhole principle, **at most 7 contrasts can lie below rank 8**, so the 8th
#   ordered magnitude $\lvert c \rvert _{(8)}$ is *forced* to be one of the active effects in
#   $[4.0, 8.0]$ (typically the smallest of the 8 active draws, near $\approx 4.4$ ). Multiplying
#   by $1.5$ drives $s_0 \approx 1.5 \times 4.4 = 6.6$, which pushes the trimming cutoff
#   $2.5 s_0 \approx 16.5$ far *above* every single active contrast in $[4.0, 8.0]$. Zero active
#   effects are trimmed, $\mathrm{PSE}$ equals $s_0 \approx 6.4$ (nearly $13\times$ the true
#   $\sigma_{\text{eff}} = 0.50$ ), and $\mathrm{ME} = 2.571 \mathrm{PSE} \approx 16.4$ masks even
#   $16\sigma_{\text{eff}}$ effects.

# %%
X4 = fa.full_factorial(4)
M4, _ = fa.model_matrix(X4)
sim_ex2 = {}

for k_act in (2, 8):
    pse_list, pwr_list, fp_list = [], [], []
    for trial in range(500):
        g = R(2000 * k_act + trial)
        beta = np.zeros(16)
        # Full effects tau in +/- [4.0, 8.0] correspond to regression half-effects beta = tau / 2 in +/- [2.0, 4.0]
        beta[1 : 1 + k_act] = g.choice([-1.0, 1.0], k_act) * g.uniform(2.0, 4.0, k_act)
        y_s = M4 @ beta + g.normal(0.0, 1.0, 16)
        L_s = fa.lenth(fa.effects(X4, y_s)["effects"][1:])
        pse_list.append(L_s["pse"])
        pwr_list.append(float(np.mean(L_s["active"][:k_act])))
        fp_list.append(int(np.sum(L_s["active"][k_act:])))
    sim_ex2[k_act] = {
        "pse": np.array(pse_list),
        "mean_pse": float(np.mean(pse_list)),
        "power": float(np.mean(pwr_list)),
        "mean_fp": float(np.mean(fp_list)),
    }

assert sim_ex2[2]["mean_pse"] < 0.65 and sim_ex2[2]["power"] > 0.98
assert sim_ex2[8]["mean_pse"] > 2.00 and sim_ex2[8]["power"] < 0.45

table(
    [
        (k_act, 0.50, sim_ex2[k_act]["mean_pse"], sim_ex2[k_act]["power"], sim_ex2[k_act]["mean_fp"])
        for k_act in (2, 8)
    ],
    ["Active Contrasts (of 15)", "True SE_eff", "Mean Lenth PSE", "Mean ME Power", "Mean False Positives"],
    fmt="%.3f",
)

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Compare the two rows of the simulation table:
#
# - **Sparse regime (`2` active of `15`):** `Mean Lenth PSE = 0.526` sits within $5.2\text{ \%}$ of
#   `True SE_eff = 0.500`, achieving `Mean ME Power = 1.000` (every $8\sigma_{\text{eff}}$ to
#   $16\sigma_{\text{eff}}$ effect is caught) with only `0.372` average false positives across the 13
#   inert contrasts.
# - **Dense breakdown regime (`8` active of `15`):** `Mean Lenth PSE` explodes to `6.379` (nearly
#   $13\times$ the true $0.500$ scale), collapsing `Mean ME Power` all the way to **`0.000`** — not a
#   single active effect clears $\mathrm{ME} \approx 16.4$ because the active cluster has hijacked
#   the median ruler. Visually, a half-normal plot diagnoses this failure mode immediately: instead
#   of one tight origin ray of 10–13 points plus 2–5 outliers, the engineer sees seven tiny points
#   near $[0, 1]$ followed by a cliff jump to eight points between $4$ and $8$. Adding 3 to 5
#   replicated centre runs supplies an external pure-error $\hat{\sigma}$ immune to effect density.
#
# ---
#
# ## Exercise 3 — [Extend] From-Scratch Half-Normal Plotter and $60\text{ \%}$ Trimmed Origin Fit
#
# ### Problem Goal and Engineering Strategy
#
# Following Daniel's (1959) graphical screening principle, we write a standalone pure-NumPy function
# `half_normal_origin_fit(effects_, names, trim_frac=0.60)` using `sf.norm_ppf` that (1) computes
# exact half-normal order-statistic quantiles, (2) fits a zero-intercept least-squares ray through
# the smallest $k = \lfloor 0.60 m \rfloor$ absolute contrasts, and (3) flags active contrasts
# exceeding $2.0 \hat{\sigma} _{\text{HN}} q_i$, verifying exact quantile agreement with
# `fa.half_normal` and recovering `{"A", "C", "D", "AC", "AD"}` on Montgomery's filtration benchmark.
#
# ### Step-by-Step Mathematical Derivation
#
# Let $\lvert c \rvert _{(1)} \le \dots \le \lvert c \rvert _{(m)}$ be the sorted contrast magnitudes
# paired with folded normal quantiles $q_i = \Phi^{-1}\bigl(\frac{1}{2} + \frac{i - 0.5}{2m}\bigr)$
# for $i = 1, \dots, m$. Along the lower inert tail $i = 1, \dots, k$ ( $k = \lfloor 0.60 \times 15 \rfloor = 9$ ),
# $\mathbb{E}[\lvert c \rvert _{(i)}] \approx \sigma_{\text{eff}} q_i$. Minimising the
# origin-constrained sum of squares $J(\sigma) = \sum_{i=1}^{k} (\lvert c \rvert _{(i)} - \sigma q_i)^2$
# sets $dJ / d\sigma = -2\sum_{i=1}^{k} q_i(\lvert c \rvert _{(i)} - \sigma q_i) = 0$, giving the
# closed-form projection slope:
#
# $$
# \hat{\sigma}_{\text{HN}} = \frac{\sum_{i=1}^{k} q_i \lvert c \rvert_{(i)}}{\sum_{i=1}^{k} q_i^2} = \frac{\mathbf{q}_{1:k}^{\mathsf{T}}\lvert\mathbf{c}\rvert_{(1:k)}}{\mathbf{q}_{1:k}^{\mathsf{T}}\mathbf{q}_{1:k}}
# $$
#
# Note an instructive subtlety from Daniel (1959): when 5 of the 15 contrasts are genuinely active,
# the 10 truly inert contrasts occupy ranks $1..10$ of a **10-element null sample**, yet in a
# single-pass plot they are plotted against the compressed lower quantiles $q_1, \dots, q_{10}$ of
# an $m = 15$ **sample** (where $q_9(m=15) = 0.783$ versus $q_9(m'=10) = 1.440$ ), steepening the
# single-pass ray above $\mathrm{PSE}$. Recomputing the half-normal quantiles iteratively on the
# remaining $m' = 10$ inert contrasts after trimming the 5 flagged active effects restores the
# origin-ray slope directly to the true noise scale ( $2.266\text{ gal/h}$ ).

# %%
def half_normal_origin_fit(effects_: np.ndarray, names: list[str], trim_frac: float = 0.60) -> dict:
    """Pure-NumPy half-normal quantiles and trimmed zero-intercept least-squares noise slope."""
    c_abs = np.abs(np.asarray(effects_, dtype=float))
    m = len(c_abs)
    order = np.argsort(c_abs)
    # Folded standard normal quantiles: Phi^{-1}(0.5 + (i - 0.5) / (2 m))
    q = sf.norm_ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m)
    c_sorted = c_abs[order]
    nm_sorted = [names[i] for i in order]
    k_trim = int(trim_frac * m)
    slope = float(np.dot(q[:k_trim], c_sorted[:k_trim]) / np.dot(q[:k_trim], q[:k_trim]))
    flagged = [nm for qq, cc, nm in zip(q, c_sorted, nm_sorted) if cc > 2.0 * slope * qq]
    # Daniel (1959) stage-2 refit: recompute quantiles on the m' unflagged inert contrasts
    inert_c = c_sorted[[nm not in flagged for nm in nm_sorted]]
    q_refit = sf.norm_ppf(0.5 + 0.5 * (np.arange(1, len(inert_c) + 1) - 0.5) / len(inert_c))
    slope_refit = float(np.dot(q_refit, inert_c) / np.dot(q_refit, q_refit))
    return {
        "quantiles": q,
        "abs_effects": c_sorted,
        "names": nm_sorted,
        "slope": slope,
        "slope_refit": slope_refit,
        "active": flagged,
    }


mf = models.montgomery_filtration()
e_mf = fa.effects(mf["X"], mf["y"])
hn_my = half_normal_origin_fit(e_mf["effects"][1:], e_mf["names"][1:], trim_frac=0.60)
hn_lib = fa.half_normal(e_mf["effects"][1:], e_mf["names"][1:])
L_mf = fa.lenth(e_mf["effects"][1:], e_mf["names"][1:])

assert np.allclose(hn_my["quantiles"], hn_lib["quantiles"], atol=1e-12)
assert np.allclose(hn_my["abs_effects"], hn_lib["abs_effects"], atol=1e-12)
assert set(hn_my["active"]) == {"A", "C", "D", "AC", "AD"}
print(
    f"Single-pass 60 % OLS slope = {hn_my['slope']:.3f} gal/h | Iterative Daniel refit slope = {hn_my['slope_refit']:.3f} gal/h "
    f"(Lenth PSE = {L_mf['pse']:.3f} gal/h)\nFlagged active contrasts: {hn_my['active']}"
)

# %%
fig, axes = figure(1, 2)

# Panel (a) [Exercise 2]: PSE inflation distribution when effect sparsity breaks down (k_act = 8 vs 2)
axes[0].hist(
    sim_ex2[2]["pse"],
    bins=24,
    density=True,
    color=COLORS["cobalt"],
    alpha=0.55,
    edgecolor=COLORS["cobalt"],
    lw=0.8,
    label=f"Sparse $k_{{\\mathrm{{act}}}} = 2$ (power {sim_ex2[2]['power']:.2f})",
)
axes[0].hist(
    sim_ex2[8]["pse"],
    bins=28,
    density=True,
    color=COLORS["crimson"],
    alpha=0.50,
    edgecolor=COLORS["crimson"],
    lw=0.8,
    label=f"Dense $k_{{\\mathrm{{act}}}} = 8$ (power {sim_ex2[8]['power']:.2f})",
)
axes[0].axvline(0.50, color=COLORS["ink"], ls="--", lw=1.3, label="True $\\sigma_{\\mathrm{eff}} = 0.50$")
axes[0].set_xlabel("Estimated Lenth PSE (-)")
axes[0].set_ylabel("Probability density (-)")
axes[0].set_xlim(0.0, 9.2)
axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.3)
panel_label(axes[0], "(a)", "Ex. 2: PSE inflation when sparsity fails")

# Panel (b) [Exercise 3]: From-scratch half-normal plot with 60 % trimmed OLS ray vs Lenth PSE ray
q_v, c_v, nm_v = hn_my["quantiles"], hn_my["abs_effects"], hn_my["names"]
act_mask = np.array([nm in hn_my["active"] for nm in nm_v])
q_grid = np.linspace(0.0, 2.25, 40)

axes[1].plot(q_grid, hn_my["slope"] * q_grid, "-", color=COLORS["cobalt"], lw=1.5, label=f"60 % OLS ray ({hn_my['slope']:.2f})")
axes[1].plot(q_grid, L_mf["pse"] * q_grid, "--", color=COLORS["muted"], lw=1.3, label=f"Lenth PSE ray ({L_mf['pse']:.2f})")
axes[1].scatter(q_v[~act_mask], c_v[~act_mask], color=COLORS["cobalt"], s=28, zorder=3, label="Inert contrasts")
axes[1].scatter(q_v[act_mask], c_v[act_mask], color=COLORS["crimson"], marker="s", s=34, zorder=4, label="Flagged active")

sol02_offsets = {
    "C": (6, -2, "left"),
    "D": (6, -2, "left"),
    "AD": (6, -3, "left"),
    "AC": (6, -3, "left"),
    "A": (-7, -2, "right"),
}
for qq, cc, nm in zip(q_v[act_mask], c_v[act_mask], [n for n, a in zip(nm_v, act_mask) if a]):
    ox, oy, ha_al = sol02_offsets.get(nm, (6, -2, "left"))
    axes[1].annotate(
        nm,
        xy=(qq, cc),
        xytext=(ox, oy),
        textcoords="offset points",
        ha=ha_al,
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=COLORS["crimson"],
    )
axes[1].set_xlabel("Half-normal quantile $q_i^{\\mathrm{HN}}$ (-)")
axes[1].set_ylabel("Absolute contrast $|c_j|$ (gal/h)")
axes[1].set_xlim(0.0, 2.30)
axes[1].set_ylim(-0.8, 23.8)
axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["muted"], fontsize=7.2)
panel_label(axes[1], "(b)", "Ex. 3: Trimmed half-normal fit")

show_figure(fig, "sol02_sparsity_breakdown_halfnormal")

# %% [markdown]
# ### Walkthrough of Printed Results and Engineering Interpretation
#
# Our standalone `half_normal_origin_fit` reproduces `fa.half_normal` quantiles to `1e-12` and
# cleanly isolates the exact five-term active filtration family `['C', 'D', 'AD', 'AC', 'A']`. Notice
# how the printed slopes validate Daniel's iterative quantile refit: the single-pass $60\text{ \%}$
# slope on full-sample $m = 15$ quantiles is $4.055\text{ gal/h}$, whereas recomputing quantiles on
# the $m' = 10$ unflagged inert contrasts brings the slope immediately to $2.266\text{ gal/h}$,
# matching Lenth's trimmed median $\mathrm{PSE} = 2.625\text{ gal/h}$ and the pooled 3FI+4FI
# standard error $2.528\text{ gal/h}$.
#
# ### How to Read the Verification Figure
#
# The two panels above verify **Exercises 2 and 3**, respectively:
#
# - **Panel (a) — Verification of Exercise 2 (Lenth PSE breakdown histogram):** Under sparse physics
#   ( $k_{\text{act}} = 2$, cobalt histogram ), $\mathrm{PSE}$ concentrates tightly around the
#   dashed vertical truth $\sigma_{\text{eff}} = 0.50$. Under dense physics ( $k_{\text{act}} = 8$,
#   crimson histogram ), $\mathrm{PSE}$ shifts rightward to $4.5\text{ to }8.5$, illustrating visually how
#   median breakdown destroys unreplicated screening power.
# - **Panel (b) — Verification of Exercise 3 (trimmed half-normal origin fit):** The ten inert
#   filtration contrasts (cobalt circles) track the linear origin ray, while the five active terms
#   (crimson squares, each labelled directly adjacent to its marker) break sharply above both the
#   single-pass $60\text{ \%}$ OLS ray ( $4.05\text{ gal/h}$ ) and Lenth's $\mathrm{PSE}$ ray
#   ( $2.62\text{ gal/h}$ ).
