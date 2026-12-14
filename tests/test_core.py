"""Pure-NumPy unit, invariance, physical-admissibility, and edge-case test suite for engdoe."""

from __future__ import annotations

import math

import numpy as np
import pytest

import engdoe
from engdoe import (
    analysis,
    anova,
    blocking,
    datasets,
    factorial,
    fractional,
    linmod,
    mixture,
    models,
    optimal,
    power,
    robustdesign,
    rsm,
    screening,
    sequential,
    spacefilling,
)
from engdoe import special as sf


def R(seed: int):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ 1. Special functions
def test_special_ncf_large_lambda_and_edges():
    assert sf.ncf_cdf(0.0, 2, 3, 1.0) == 0.0
    assert sf.ncf_cdf(5.0, 2, 10, 0.0) == pytest.approx(float(sf.f_cdf(5.0, 2, 10)), abs=1e-10)
    # Regression test for P0-1: large noncentrality lambda = 500 must sum outward from Poisson mode
    assert sf.ncf_cdf(180.0, 3, 20, 500.0) == pytest.approx(0.5474515, abs=1e-6)
    assert sf.ncf_cdf(1e6, 3, 20, 600.0) == pytest.approx(1.0, abs=1e-12)


def test_special_studentized_range_dynamic_bracket():
    assert sf.studentized_range_cdf(0.0, 3, 10) == 0.0
    assert sf.studentized_range_cdf(3.0, 3, float("inf")) > 0.5
    # Regression test for P0-1: extreme quantile > 20 must not clamp at 20.0
    q99 = sf.studentized_range_ppf(0.99, 5, 2)
    assert q99 == pytest.approx(24.717186, rel=1e-4)


def test_special_upper_tails_and_inverses():
    p_tail = 1.0 - 1e-12
    assert sf.chi2_ppf(p_tail, 2.0) == pytest.approx(-2.0 * math.log(1.0 - p_tail), rel=1e-12)
    assert math.isfinite(sf.f_ppf(1.0 - 1e-7, 1.0, 1.0))
    assert sf.t_ppf(0.999999, 3.0) > 100.0
    assert sf.t_sf(10.0, 4.0) == pytest.approx(float(0.5 * sf.betainc(2.0, 0.5, 4.0 / 104.0)), rel=1e-13)
    assert sf.nct_cdf(5.0, 0.3, 1.0) == pytest.approx(0.57262, abs=1e-4)


# ------------------------------------------------------------------ 2. Linear models & scale invariance
def test_linmod_rank_deficiency_raises():
    X_collinear = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [1.0, -1.0, -1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        linmod.fit(X_collinear, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(np.linalg.LinAlgError):
        linmod.fit(np.ones((2, 4)), [1.0, 2.0])


def test_linmod_scale_invariance_and_through_origin():
    X = np.column_stack([np.ones(6), np.linspace(-1.0, 1.0, 6)])
    y = np.array([1.2, 1.9, 3.1, 3.8, 5.2, 5.9])
    r1 = linmod.fit(X, y)
    r_scaled = linmod.fit(X, 1e6 * y)
    assert np.allclose(r_scaled["coef"], 1e6 * r1["coef"])
    assert np.allclose(r_scaled["t"], r1["t"])
    assert r_scaled["r2"] == pytest.approx(r1["r2"], abs=1e-12)
    assert r_scaled["r2_pred"] == pytest.approx(r1["r2_pred"], abs=1e-12)

    # Genuine through-the-origin model (1 not in col(X))
    x0 = np.array([[1.0], [2.0], [3.0], [4.0]])
    r0 = linmod.fit(x0, np.array([2.0, 4.0, 6.0, 8.0]))
    assert not r0["has_intercept_subspace"]
    assert r0["r2"] == pytest.approx(1.0)
    a0 = linmod.anova(r0)
    assert a0["rows"][0][1] == 1  # df_reg == 1


def test_linmod_edges_and_terms():
    X = np.column_stack([np.ones(5), np.arange(5.0)])
    r = linmod.fit(X, 2 * np.arange(5.0))
    assert r["s2"] == pytest.approx(0.0)
    a = linmod.anova(r)
    assert a["rows"][-1][0] == "total"
    assert "regression F" in linmod.anova_table(a)
    assert linmod.term_name((0, 0)) == "I"
    assert linmod.term_name((2, 1)) == "A^2B"
    assert len(linmod.polynomial_terms(3, 2, interactions=False)) == 7
    assert linmod.group_labels([[1.0], [1.0], [2.0]]).tolist() == [0, 0, 1]


# ------------------------------------------------------------------ 3. Factorials & fractional factorials
def test_factorial_replicated_mean_ci_and_lenth_zero_pse():
    X = factorial.full_factorial(2)
    Y = np.array([[10.0, 12.0], [14.0, 16.0], [8.0, 10.0], [18.0, 20.0]])
    re = factorial.replicated_effects(X, Y)
    # Regression test for P0-10: grand mean CI half-width must be half of effect CI half-width
    hw_mean = 0.5 * (re["ci"][0, 1] - re["ci"][0, 0])
    hw_eff = 0.5 * (re["ci"][1, 1] - re["ci"][1, 0])
    assert hw_eff == pytest.approx(2.0 * hw_mean, rel=1e-12)

    # Noise-free sparse contrasts (>50% exact zeros) must not emit RuntimeWarning
    L0 = factorial.lenth([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ["A", "B", "AB", "C", "AC", "BC", "ABC"])
    assert L0["pse"] == 0.0
    assert L0["active"].tolist() == [True, False, False, False, False, False, False]

    # Dependent block generators must raise ValueError
    with pytest.raises(ValueError):
        factorial.block_by_confounding(3, ["AB", "BC", "AC"])


def test_factorial_helpers():
    assert factorial.factor_names(3) == ["A", "B", "C"]
    assert factorial.effect_names(3, 1) == ["A", "B", "C"]
    X = factorial.full_factorial(2, [2, 3])
    assert X.shape == (6, 2)
    _, names = factorial.model_matrix(factorial.full_factorial(2), intercept=False)
    assert names == ["A", "B", "AB"]
    assert factorial.yates_names(2) == ["I", "A", "B", "AB"]
    t = factorial.effects_table(factorial.effects(factorial.full_factorial(2), [1, 2, 3, 4.0]))
    assert "AB" in t
    np_ = factorial.normal_plot([3.0, -1.0, 0.5], ["A", "B", "C"])
    assert np_["names"] == ["B", "C", "A"]


def test_fractional_high_resolution_search_and_edges():
    # Regression test for P0-7: 9 factors at Resolution IV needs 32 runs (not 256)
    assert fractional.runs_needed(9, 4) == 32
    d0 = fractional.design(3, 0, [])
    assert d0["X"].shape == (8, 3)
    dp = fractional.design(4, 1, ["D=+ABC"])
    assert dp["resolution"] == 4
    d = fractional.design(5, 2, ["D=AB", "E=-AC"])
    assert d["resolution"] == 3
    assert any(s < 0 for s in d["relation"].values())
    assert "only higher" in fractional.alias_table(fractional.design(5, 1, ["E=ABCD"]), max_len=1)


# ------------------------------------------------------------------ 4. Screening & RSM
def test_screening_dsd_all_k_and_morris():
    with pytest.raises(ValueError):
        screening.plackett_burman(27)
    with pytest.raises(ValueError):
        screening.conference_matrix(16)
    for k in (3, 4, 5, 15, 16, 21, 22, 24):
        D = screening.definitive_screening(k)
        assert D.shape[1] == k
        I2, _ = screening.two_factor_interaction_columns(D)
        assert np.allclose(D.T @ I2, 0.0)
    m = screening.morris(lambda x: 3.0 * x[0] - 2.0 * x[1] ** 2 + 0.0 * x[2], 3, r=8, levels=4, rng=R(0))
    assert m["mu"][0] == pytest.approx(3.0)
    assert m["sigma"][0] == pytest.approx(0.0, abs=1e-12)
    assert m["mu_star"][2] == pytest.approx(0.0, abs=1e-12)


def test_rsm_ridge_all_regimes_and_box_behnken():
    # Regression test for P0-4 across R=0, large gradient, tiny gradient, and degenerate secular boundary
    X = rsm.central_composite(2)["X"]
    # 1) Large gradient: b = [5000, 0], B = -I
    r_big = rsm.second_order_fit(X, 1.0 + 5000.0 * X[:, 0] - X[:, 0] ** 2 - X[:, 1] ** 2)
    rr_big = rsm.ridge_analysis(r_big, [0.0, 0.5])
    assert np.linalg.norm(rr_big["x"][0]) == 0.0
    assert np.linalg.norm(rr_big["x"][1]) == pytest.approx(0.5, abs=1e-12)
    # 2) Tiny gradient: b = [1e-12, 0], B = diag(-1, -2)
    r_tiny = rsm.second_order_fit(X, 1.0 + 1e-12 * X[:, 0] - X[:, 0] ** 2 - 2.0 * X[:, 1] ** 2)
    rr_tiny = rsm.ridge_analysis(r_tiny, [1.0])
    assert np.linalg.norm(rr_tiny["x"][0]) == pytest.approx(1.0, abs=1e-11)
    # 3) Degenerate secular: y = 10 + 2 x2 + 3 x1^2 - x2^2 on ||x|| = 1 -> max = 13.25
    r_deg = rsm.second_order_fit(X, 10.0 + 2.0 * X[:, 1] + 3.0 * X[:, 0] ** 2 - X[:, 1] ** 2)
    rr_deg = rsm.ridge_analysis(r_deg, [1.0])
    assert np.linalg.norm(rr_deg["x"][0]) == pytest.approx(1.0, abs=1e-12)
    assert rr_deg["predicted"][0] == pytest.approx(13.25, abs=1e-10)

    with pytest.raises(ValueError):
        rsm.box_behnken(2)
    assert len(rsm.box_behnken(6, n_center=6)["X"]) == 54
    assert rsm.is_rotatable(rsm.box_behnken(7)["X"], linmod.polynomial_terms(7, 2), tol=1e-6)


# ------------------------------------------------------------------ 5. Optimal & mixture designs
def test_optimal_scaling_and_singular_recovery():
    t1 = linmod.polynomial_terms(2, 1)
    X4 = factorial.full_factorial(2).astype(float)
    X8 = np.vstack([X4, X4])
    # Regression test for P0-5: I- and G-criteria use SPV (invariant to pure design replication!)
    assert optimal.i_criterion(X4, t1, [(-1, 1)] * 2) == pytest.approx(optimal.i_criterion(X8, t1, [(-1, 1)] * 2))
    assert optimal.g_criterion(X4, t1, [(-1, 1)] * 2) == pytest.approx(-3.0, abs=1e-12)
    assert optimal.g_efficiency(X4, t1, [(-1, 1)] * 2) == pytest.approx(1.0, abs=1e-12)

    X_sing = np.zeros((2, 1))
    assert optimal.d_criterion(X_sing, linmod.polynomial_terms(1, 1)) == -np.inf
    d = optimal.coordinate_exchange(linmod.polynomial_terms(1, 2), 3, [(-1, 1)], "D", n_starts=2, levels=3, rng=R(0))
    assert math.isfinite(d["value"])


def test_mixture_piepel_faces_and_bounds():
    # Regression test for P0-6: lower > upper must return empty array, and hexagon has 7 face centroids
    assert mixture.extreme_vertices([0.6, 0.1, 0.1], [0.4, 0.8, 0.8]).shape == (0, 3)
    V_hex = mixture.extreme_vertices([0.2, 0.1, 0.0], [0.6, 0.5, 0.4])
    assert len(V_hex) == 6
    assert len(mixture.face_centroids(V_hex, 2)) == 7
    with pytest.raises(ValueError):
        mixture.scheffe_terms(3, "quartic_typo")
    # Cox trace from pure vertex [1, 0, 0] must not emit divide-by-zero RuntimeWarning
    Xm = mixture.augmented(3)
    rm = mixture.fit(Xm, Xm[:, 0] + 2 * Xm[:, 1] + 3 * Xm[:, 2] + 4 * Xm[:, 0] * Xm[:, 1])
    ct_v = mixture.cox_trace(rm, reference=[1.0, 0.0, 0.0])
    assert np.all(np.isfinite(ct_v[0]["predicted"]))


# ------------------------------------------------------------------ 6. Blocking, ANOVA, Power, Robust, Sequential, Spacefilling
def test_anova_and_blocking_balance_checks():
    # Regression test for P0-8: unbalanced cells must raise ValueError rather than negative SS_error
    y_unbal = np.arange(8.0)
    A_unbal = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    B_unbal = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    with pytest.raises(ValueError):
        anova.two_way(y_unbal, A_unbal, B_unbal)
    with pytest.raises(ValueError):
        blocking.split_plot_anova(np.arange(4.0), [0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1])

    # Nested fixed vs random outer factor A
    y = R(9).normal(size=12)
    A = np.repeat([0, 1, 2], 4)
    B = np.repeat(np.arange(6), 2)
    ne_fix = anova.nested(y, A, B, a_random=False)
    ne_rnd = anova.nested(y, A, B, a_random=True)
    assert "A" not in ne_fix["variance_components"]
    assert "A" in ne_rnd["variance_components"]
    assert "sigma_B(A)^2" in anova.table(ne_fix)


def test_diagnostics_saturated_and_raw_durbin_watson():
    # Regression test for P0-9: saturated design (h_ii = 1) must not emit RuntimeWarning
    X_sat = factorial.full_factorial(2)
    M_sat, names_sat = factorial.model_matrix(X_sat)
    r_sat = linmod.fit(M_sat, [1.0, 3.0, 2.0, 5.0], names_sat)
    d_sat = analysis.residual_diagnostics(r_sat, run_order=[0, 1, 2, 3])
    assert np.all(np.isnan(d_sat["standardized"]))

    # Raw-residual Durbin-Watson on unequal-leverage design
    mc = models.montgomery_chemical_ccd()
    r_ccd = rsm.second_order_fit(mc["X"], mc["y"])
    d_ccd = analysis.residual_diagnostics(r_ccd, run_order=np.arange(len(mc["y"])))
    e = r_ccd["resid"]
    expected_dw = float(np.sum(np.diff(e) ** 2) / np.sum(e**2))
    assert d_ccd["durbin_watson"] == pytest.approx(expected_dw, rel=1e-12)


def test_power_robust_sequential_spacefilling_edges():
    with pytest.raises(ValueError):
        power.replicates_for_power(0.05, 1.0, 4, target=0.99, max_reps=5)
    with pytest.raises(ValueError):
        power.anova_sample_size(3, 0.01, 1.0, target=0.99, max_n=5)
    with pytest.raises(ValueError):
        robustdesign.sn_ratio([1.0, 2.0], "typo_kind")
    assert robustdesign.sn_ratio([0.0, 1.0, -1.0], "nominal") == -math.inf

    # Saturated L8 inner array crossed with 2^2 outer array (32 runs) auto-omits 21 control x control columns
    L8 = robustdesign.orthogonal_array("L8")
    cr = robustdesign.crossed_array(L8, factorial.full_factorial(2))
    Xc, Xn = cr["X"][:, :7], cr["X"][:, 7:]
    y_rob = 10.0 + 2.0 * Xc[:, 0] + 1.5 * Xn[:, 0] + 1.2 * Xc[:, 0] * Xn[:, 0] + R(5).normal(0, 0.2, 32)
    rmod = robustdesign.response_model(Xc, Xn, y_rob)
    assert not rmod["control_interactions"]
    assert dict(zip(rmod["names"], rmod["coef"]))["x1z1"] == pytest.approx(1.2, abs=0.3)

    # Zero-gradient steepest ascent & Halton k = 20 (> 15) & 1-D spacefilling guards
    p0 = sequential.steepest_ascent_path([0.0, 0.0], step=1.0, n_steps=3)
    assert np.all(p0 == 0.0)
    assert spacefilling.halton(10, 20).shape == (10, 20)
    assert spacefilling.min_distance([[0.5, 0.5]]) == math.inf
    assert spacefilling.max_correlation([[0.1], [0.5], [0.9]]) == 0.0


def test_lazy_plotting_attribute_and_datasets():
    assert engdoe.__version__ == "1.1.0"
    assert "plotting" in engdoe.__all__
    pl = engdoe.plotting
    assert hasattr(pl, "use_style") and hasattr(pl, "panel_label")
    with pytest.raises(ValueError):
        pl.figure(1, 3)
    assert datasets.available() == sorted(datasets.INFO)
    with pytest.raises(KeyError):
        datasets.path("nope.csv")


def test_v110_edge_guards_and_csv_closure():
    # 1. Singular quadratic matrix B raises informative LinAlgError in canonical_analysis
    ccd2 = rsm.central_composite(2, "rotatable", 3)
    y_planar = 10.0 + 2.0 * ccd2["X"][:, 0] - 1.5 * ccd2["X"][:, 1] + 3.0 * ccd2["X"][:, 0] ** 2
    r_planar = rsm.second_order_fit(ccd2["X"], y_planar)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        rsm.canonical_analysis(r_planar)

    # 2. Lowercase & out-of-range factor validation in fractional.fold_over and projection
    d_fr = fractional.design(5, 2, ["D=AB", "E=AC"])
    assert np.array_equal(fractional.fold_over(d_fr, ["a"]), fractional.fold_over(d_fr, ["A"]))
    assert np.array_equal(fractional.projection(d_fr, ["a", "c"]), fractional.projection(d_fr, ["A", "C"]))
    with pytest.raises(ValueError):
        fractional.fold_over(d_fr, ["Z"])

    # 3. Slice-indexed transmitted_variance handles colliding custom letters without string ambiguity
    Xc = factorial.full_factorial(2)
    Xn = factorial.full_factorial(2)
    cr = robustdesign.crossed_array(Xc, Xn)
    C_mat, N_mat = cr["X"][:, :2], cr["X"][:, 2:]
    y_cn = 5.0 + 2.0 * C_mat[:, 0] - 1.0 * C_mat[:, 1] + 3.0 * N_mat[:, 0] + 1.5 * C_mat[:, 0] * N_mat[:, 1]
    rmod = robustdesign.response_model(C_mat, N_mat, y_cn, letters=["A", "AB", "BC", "C"])
    tv = robustdesign.transmitted_variance(rmod, [1.0, -1.0], sigma_noise=[1.0, 2.0])
    assert tv["mean"] == pytest.approx(8.0, abs=1e-12)
    assert tv["noise_slopes"] == pytest.approx([3.0, 1.5], abs=1e-12)
    assert tv["variance"] == pytest.approx(3.0**2 + (1.5 * 2.0) ** 2, abs=1e-12)

    # 4. Unreplicated 2-way ANOVA table prints blank instead of 'nan' for 0-df error MS
    tbl_unrep = anova.table(anova.two_way([10.0, 12.0, 14.0, 19.0], [0, 0, 1, 1], [0, 1, 0, 1], model="mixed"))
    assert "nan" not in tbl_unrep.lower()

    # 5. coating_mixture.csv closes all non-fault blends to 1.000 exactly while keeping blend 7 at 0.980
    lines = datasets.path("coating_mixture.csv").read_text(encoding="utf-8").splitlines()
    data_rows = [ln.split(",") for ln in lines if not ln.startswith("#")][1:]
    for row in data_rows:
        b_id = int(row[0])
        s = sum(float(v) for v in row[1:4])
        expected = 0.980 if b_id == 7 else 1.000
        assert s == pytest.approx(expected, abs=1e-12)
