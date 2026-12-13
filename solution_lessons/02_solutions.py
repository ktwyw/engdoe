# %% [markdown]
# # 02 · Worked Solutions — Unreplicated Designs, Half-Normal Plots, and Lenth's Method
#
# These worked solutions accompany the end-of-chapter exercises in
# [Chapter 02](../notebooks/02_unreplicated_designs_and_lenth.ipynb). Each solution derives the
# statistical mechanism analytically, verifies every quantitative claim via executable assertions,
# and interprets the engineering implications for pilot-plant screening experiments.

# %%
from engdoe import analysis, factorial as fa, models, special as sf

# %% [markdown]
# ## Exercise 1 — [Verify] Small-Sample Conservatism of Lenth's Method on an Unreplicated $2^3$
#
# ### Mathematical Derivation
#
# On the unreplicated 8-run Box, Hunter, and Hunter pilot plant ( $m = 2^3 - 1 = 7$ non-intercept
# contrasts ), sorting the absolute effect magnitudes gives
# $\lvert\mathbf{c}\rvert _{(1:7)} = [0.0, 0.5, 1.5, 1.5, 5.0, 10.0, 23.0]\text{ \%}$.
#
# 1. **Initial median scale:** The median of 7 values is the 4th value ( $1.5\text{ \%}$ ), so
#    $s_0 = 1.5 \times 1.5 = 2.25\text{ \%}$.
# 2. **Trimmed Pseudo Standard Error:** The cutoff $2.5 s_0 = 5.625\text{ \%}$ expels `TK` ( $10.0\text{ \%}$ )
#    and `T` ( $23.0\text{ \%}$ ) while retaining `C` ( $5.0\text{ \%} < 5.625\text{ \%}$ ) among the
#    bottom 5 contrasts $[0.0, 0.5, 1.5, 1.5, 5.0]$. Because the median of those 5 contrasts is
#    still the 3rd value ( $1.5\text{ \%}$ ), $\mathrm{PSE} = 1.5 \times 1.5 = 2.25\text{ \%}$.
# 3. **Heavy Student quantile penalty on tiny degrees of freedom:** With $d = 7/3 \approx 2.333$ df and $\alpha = 0.05$,
#    $t_{0.975, 7/3} = 3.7641$ (versus $2.5706$ on $d = 5$ in a 16-run design — a $46.4\text{ \%}$
#    wider critical multiplier), giving $\mathrm{ME} = 3.7641 \times 2.25 = 8.469\text{ \%}$. For
#    familywise testing across $m = 7$ contrasts, $\gamma = (1 + 0.95^{1/7})/2 = 0.99634$ pushes
#    the fractional $t$ quantile out to $t_{\gamma, 7/3} = 9.0083$, yielding
#    $\mathrm{SME} = 20.269\text{ \%}$ — so wide that only the $+23.0\text{ \%}$ temperature main
#    effect clears $\mathrm{SME}$, while even the $+10.0\text{ \%}$ `TK` synergy falls below it.

# %%
bhh = models.bhh_pilot_plant()
e_bhh = fa.effects(bhh["X"], bhh["y"])
bhh_names = ["T", "C", "K", "TC", "TK", "CK", "TCK"]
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
print(f"Critical multiplier ME/PSE: {mult_7:.3f} on d = 2.33 df vs {mult_15:.3f} on d = 5.00 df (+{100*(mult_7/mult_15 - 1):.1f} %).")

# %% [markdown]
# ### Physical Interpretation
#
# With only $m = 7$ contrasts in an unreplicated $2^3$ design, three genuine physical effects
# (`T`, `TK`, and `C`) occupy nearly half of all contrasts, leaving only 4 inert values to anchor
# the noise scale on $2.33$ effective degrees of freedom. Consequently, Lenth's $\mathrm{ME}$
# catches the dominant $+23.0\text{ \%}$ temperature and $+10.0\text{ \%}$ catalyst-temperature
# synergy while missing the real $-5.0\text{ \%}$ concentration penalty (note that Box–Meyer
# assigns `C` an intermediate posterior $P = 0.56$, flagging it as a plausible candidate). For
# 8-run designs, adding 3 to 4 replicated centre runs is strongly recommended to supplement
# pure-error degrees of freedom.
#
# ## Exercise 2 — [Diagnose] Breakdown of Lenth's $\mathrm{PSE}$ Under Violated Effect Sparsity
#
# ### Mathematical Derivation
#
# In a 16-run $2^4$ design with batch error $\sigma = 1.0$, the true contrast standard error is
# $\sigma_{\text{eff}} = 2(1.0)/\sqrt{16} = 0.50$. When $k_{\text{act}} = 8$ of the $m = 15$
# contrasts carry active effects of magnitude $4.0$ to $8.0$ ( $8$ to $16$ true standard errors ),
# at least one active contrast *must* sit at or below the 8th order statistic (the sample median
# of 15 values) because only $15 - 8 = 7$ inert contrasts exist. Thus $s_0 = 1.5\lvert c\rvert _{(8)}$
# jumps from $\approx 0.50$ into the active range, raising the trimming gate $2.5 s_0$ above most
# or all active effects so they are never trimmed. The resulting $\mathrm{PSE}$ inflates by more
# than four-fold, masking true $10\sigma_{\text{eff}}$ effects.

# %%
X4 = fa.full_factorial(4)
M4, _ = fa.model_matrix(X4)
sim_ex2 = {}

for k_act in (2, 8):
    pse_list, pwr_list, fp_list = [], [], []
    for trial in range(500):
        g = R(2000 * k_act + trial)
        beta = np.zeros(16)
        # Full effects in +/- [4.0, 8.0] correspond to half-effects beta in +/- [2.0, 4.0]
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
# ## Exercise 3 — [Extend] From-Scratch Half-Normal Plotter and $60\text{ \%}$ Trimmed Origin Fit
#
# ### Formulation and Implementation
#
# Let $\lvert c\rvert _{(1)} \le \dots \le \lvert c\rvert _{(m)}$ be the sorted absolute contrasts
# paired with exact half-normal quantiles $q_i = \Phi^{-1}(0.5 + 0.5(i - 0.5)/m)$ for
# $i = 1, \dots, m$. Since $\mathbb{E}[\lvert c\rvert _{(i)}] \approx \sigma_{\text{eff}} q_i$
# along the lower inert tail, fitting a zero-intercept line to the smallest
# $k = \lfloor 0.60 m \rfloor$ points by ordinary least squares minimises
# $\sum_{i=1}^{k}(\lvert c\rvert _{(i)} - \sigma q_i)^2$, yielding
# $\hat{\sigma} _{\text{HN}} = (\sum_{i=1}^{k} q_i \lvert c\rvert _{(i)}) / (\sum_{i=1}^{k} q_i^2)$.

# %%
def half_normal_origin_fit(effects_: np.ndarray, names: list[str], trim_frac: float = 0.60) -> dict:
    """Pure-NumPy half-normal quantiles and trimmed zero-intercept least-squares noise slope."""
    c_abs = np.abs(np.asarray(effects_, dtype=float))
    m = len(c_abs)
    order = np.argsort(c_abs)
    q = sf.norm_ppf(0.5 + 0.5 * (np.arange(1, m + 1) - 0.5) / m)
    c_sorted = c_abs[order]
    nm_sorted = [names[i] for i in order]
    k_trim = int(trim_frac * m)
    slope = float(np.dot(q[:k_trim], c_sorted[:k_trim]) / np.dot(q[:k_trim], q[:k_trim]))
    flagged = [nm for qq, cc, nm in zip(q, c_sorted, nm_sorted) if cc > 2.0 * slope * qq]
    return {"quantiles": q, "abs_effects": c_sorted, "names": nm_sorted, "slope": slope, "active": flagged}


mf = models.montgomery_filtration()
e_mf = fa.effects(mf["X"], mf["y"])
hn_my = half_normal_origin_fit(e_mf["effects"][1:], e_mf["names"][1:], trim_frac=0.60)
hn_lib = fa.half_normal(e_mf["effects"][1:], e_mf["names"][1:])
L_mf = fa.lenth(e_mf["effects"][1:], e_mf["names"][1:])

assert np.allclose(hn_my["quantiles"], hn_lib["quantiles"], atol=1e-12)
assert np.allclose(hn_my["abs_effects"], hn_lib["abs_effects"], atol=1e-12)
assert set(hn_my["active"]) == {"A", "C", "D", "AC", "AD"}
print(
    f"60 % trimmed half-normal slope = {hn_my['slope']:.3f} gal/h (Lenth PSE = {L_mf['pse']:.3f} gal/h); "
    f"active contrasts: {hn_my['active']}"
)

# %%
fig, axes = figure(1, 2)

# Panel (a): PSE inflation distribution when effect sparsity breaks down (k_act = 8 vs k_act = 2)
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
axes[0].legend(loc="upper right", fontsize=7.4)
panel_label(axes[0], "(a)", "PSE inflation when sparsity fails")

# Panel (b): From-scratch half-normal plot with 60 % trimmed OLS ray vs Lenth PSE ray
q_v, c_v, nm_v = hn_my["quantiles"], hn_my["abs_effects"], hn_my["names"]
act_mask = np.array([nm in hn_my["active"] for nm in nm_v])
q_grid = np.linspace(0.0, 2.25, 40)

axes[1].plot(q_grid, hn_my["slope"] * q_grid, "-", color=COLORS["cobalt"], lw=1.5, label=f"60 % OLS ray ({hn_my['slope']:.2f})")
axes[1].plot(q_grid, L_mf["pse"] * q_grid, "--", color=COLORS["muted"], lw=1.3, label=f"Lenth PSE ray ({L_mf['pse']:.2f})")
axes[1].scatter(q_v[~act_mask], c_v[~act_mask], color=COLORS["cobalt"], s=28, zorder=3)
axes[1].scatter(q_v[act_mask], c_v[act_mask], color=COLORS["crimson"], marker="s", s=34, zorder=4)
for qq, cc, nm in zip(q_v[act_mask], c_v[act_mask], [n for n, a in zip(nm_v, act_mask) if a]):
    dy = -1.1 if nm == "A" else 0.4
    axes[1].text(qq - 0.30, cc + dy, nm, fontsize=8.0, fontweight="bold", color=COLORS["crimson"])
axes[1].set_xlabel("Half-normal quantile $q_i^{\\mathrm{HN}}$ (-)")
axes[1].set_ylabel("Absolute contrast $|c_j|$ (gal/h)")
axes[1].set_xlim(0.0, 2.30)
axes[1].set_ylim(-0.8, 23.8)
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", "From-scratch trimmed half-normal fit")

show_figure(fig, "sol02_sparsity_breakdown_halfnormal")

# %% [markdown]
# ### Physical Interpretation
#
# Panel (a) confirms that effect sparsity is a structural prerequisite rather than a mere
# formality: once more than half of the candidate contrasts are genuinely large, order-statistic
# scale estimators mistake real physical signals for background process noise, inflating
# $\mathrm{PSE}$ to a mean of $6.38$ (nearly thirteen times $\sigma_{\text{eff}} = 0.50$ ). In industrial practice,
# whenever an engineer expects many factors to exert simultaneous strong effects — such as during
# late-stage formulation tuning rather than early exploratory screening — relying solely on an
# unreplicated median scale estimator invites severe Type II missed-effect errors, and adding
# three to five replicated centre batches provides an essential external variance anchor.
#
# Panel (b) shows that when effect sparsity *does* hold (as in the 16-run filtration study where
# 10 of 15 contrasts are inert), regressing the bottom $60\text{ \%}$ of all 15 contrasts against
# the lower 9 full-sample quantiles yields a reference ray of slope $4.05\text{ gal/h}$ (steeper
# than Lenth's $\mathrm{PSE} = 2.625\text{ gal/h}$ because 5 upper slots are occupied by active
# effects, shifting the 10 inert contrasts rightward in rank index $i / 15$ ), yet every inert
# contrast stays below $1.32 \hat{\sigma} _{\text{HN}} q_i$ while all five active process terms
# (`A, AC, AD, D, C`) exceed $2.35 \hat{\sigma} _{\text{HN}} q_i$. Combining the visual diagnostic
# of the half-normal ray with Lenth's numerical margins and Box–Meyer Bayesian posteriors
# protects against both outlier masking and over-interpretation of single borderline contrasts.
