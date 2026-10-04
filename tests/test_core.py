import numpy as np
import pytest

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


def R(seed):
    return np.random.default_rng(seed)


def test_special_edges():
    assert sf.ncf_cdf(0.0, 2, 3, 1.0) == 0.0 and sf.ncf_cdf(5.0, 2, 10, 0.0) == pytest.approx(
        float(sf.f_cdf(5.0, 2, 10)), abs=1e-10
    )
    assert sf.studentized_range_cdf(0.0, 3, 10) == 0.0
    assert sf.studentized_range_cdf(3.0, 3, float("inf")) > 0.5


def test_factorial_helpers():
    assert factorial.factor_names(3) == ["A", "B", "C"] and factorial.effect_names(3, 1) == ["A", "B", "C"]
    X = factorial.full_factorial(2, [2, 3])
    assert X.shape == (6, 2)
    M, names = factorial.model_matrix(factorial.full_factorial(2), intercept=False)
    assert names == ["A", "B", "AB"]
    assert factorial.yates_names(2) == ["I", "A", "B", "AB"]
    t = factorial.effects_table(factorial.effects(factorial.full_factorial(2), [1, 2, 3, 4.0]))
    assert "AB" in t
    np_ = factorial.normal_plot([3.0, -1.0, 0.5], ["A", "B", "C"])
    assert np_["names"] == ["B", "C", "A"]


def test_fractional_edges():
    d = fractional.design(5, 2, ["D=AB", "E=-AC"])
    assert d["resolution"] == 3 and any(s < 0 for s in d["relation"].values())
    assert "only higher" in fractional.alias_table(
        fractional.design(5, 1, ["E=ABCD"]), max_len=1
    ) or "=" in fractional.alias_table(d)
    assert fractional.runs_needed(3, 3) in (4, 8)


def test_screening_edges():
    with pytest.raises(ValueError):
        screening.plackett_burman(27)
    with pytest.raises(ValueError):
        screening.conference_matrix(16)
    assert screening.definitive_screening(5).shape == (13, 5)
    assert screening.column_correlations(screening.plackett_burman(7)).shape == (7, 7)


def test_linmod_edges():
    X = np.column_stack([np.ones(5), np.arange(5.0)])
    r = linmod.fit(X, 2 * np.arange(5.0))
    assert r["s2"] == pytest.approx(0.0)
    a = linmod.anova(r)
    assert a["rows"][-1][0] == "total" and "regression F" in linmod.anova_table(a)
    assert linmod.term_name((0, 0)) == "I" and linmod.term_name((2, 1)) == "A^2B"
    assert len(linmod.polynomial_terms(3, 2, interactions=False)) == 7
    assert linmod.group_labels([[1.0], [1.0], [2.0]]).tolist() == [0, 0, 1]


def test_rsm_edges():
    c = rsm.central_composite(2, 1.2, 2)
    assert c["alpha"] == 1.2
    r = rsm.second_order_fit(c["X"], c["X"][:, 0] ** 2 + 0.5 * c["X"][:, 1] ** 2 + c["X"][:, 0] + 1)
    ca = rsm.canonical_analysis(r)
    assert ca["nature"] == "minimum"
    p = rsm.steepest_ascent([1.0, 2.0], 1, 0.5, 2)
    assert p[2].tolist() == [0.5, 1.0]
    rr = rsm.ridge_analysis(r, [0.5], maximize=False)
    assert np.linalg.norm(rr["x"][0]) == pytest.approx(0.5, abs=1e-5)


def test_optimal_edges():
    t1 = linmod.polynomial_terms(1, 1)
    X = np.array([[0.0], [0.0]])
    assert optimal.d_criterion(X, t1) == -np.inf and optimal.a_criterion(X, t1) == -np.inf
    assert optimal.i_criterion(X, t1, [(-1, 1)]) == -np.inf and optimal.g_criterion(X, t1, [(-1, 1)]) == -np.inf
    assert optimal.d_efficiency(X, t1) == 0.0
    d = optimal.coordinate_exchange(t1, 3, [(-1, 1)], "A", n_starts=2, levels=5, rng=R(0))
    assert np.all(np.abs(d["X"]) == 1)
    g = optimal.coordinate_exchange(t1, 3, [(-1, 1)], "G", n_starts=1, levels=5, rng=R(0))
    assert g["n_runs"] == 3


def test_mixture_edges():
    assert mixture.simplex_lattice(2, 1).tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert mixture.scheffe_terms(3, "linear") == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    assert mixture.extreme_vertices([0.6, 0.6, 0.0], [1, 1, 1]).shape[0] == 0
    V = mixture.extreme_vertices([0.0, 0.0, 0.0], [1, 1, 1])
    assert len(V) == 3 and mixture.face_centroids(V, 3).shape[1] == 3
    assert mixture.simplex_grid(2).shape == (6, 3)


def test_blocking_edges():
    with pytest.raises(ValueError):
        blocking.graeco_latin_square(6)
    assert blocking.latin_square(3).tolist() == [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
    assert blocking.split_plot(2, 2, 2, R(0)).shape == (8, 3)
    assert len(blocking.run_order(5, R(1))) == 5
    sp = blocking.split_plot_anova(
        R(2).normal(size=8), np.repeat([0, 1], 4), np.tile(np.repeat([0, 1], 2), 2), np.tile([0, 1], 4)
    )
    assert "whole-plot error" in blocking.anova_table(sp)


def test_anova_edges():
    g = [[1.0, 2.0], [2.0, 3.0], [4.0, 6.0]]
    a = anova.one_way(g)
    assert "treatment" in anova.table(a)
    assert anova.bonferroni(g)["t"] > anova.fisher_lsd(g)["t"]
    y = np.arange(8.0)
    tw = anova.two_way(y, np.repeat([0, 1], 4), np.tile(np.repeat([0, 1], 2), 2), "fixed")
    assert tw["df"]["error"] == 4 and "expected MS" in anova.table(tw)
    assert anova.f_test(1.0, 0.0, 1, 1)["p"] == 0.0


def test_power_edges():
    with pytest.raises(ValueError):
        power.effect_power(1.0, 1.0, 8, 1)
    assert power.replicates_for_power(10.0, 1.0, 8) == 2
    assert power.anova_sample_size(3, 100.0, 1.0) == 2


def test_robust_sequential_edges():
    assert robustdesign.sn_ratio([1.0, 2.0], "larger") == pytest.approx(-10 * np.log10((1 + 0.25) / 2))
    cr = robustdesign.crossed_array([[1, 1]], [[-1], [1]])
    assert cr["X"].shape == (2, 3)
    c = sequential.climb(lambda x: -float(np.sum(x**2)), [1.0, 0.0], step=0.5, max_steps=3)
    assert c["best_index"] == 0
    bs = sequential.budgeted_strategy(models.hill_process, 2, [(-3, 3)] * 2, 14, R(0))
    assert bs["fit"] is None or bs["runs"] <= 14


def test_spacefilling_edges():
    with pytest.raises(ValueError):
        spacefilling.sobol(4, 9)
    X = spacefilling.scale(spacefilling.grid(2, 3), [(0, 10), (-1, 1)])
    assert X.shape == (9, 2) and X[:, 0].max() == 10
    assert spacefilling.max_correlation(spacefilling.sobol(8, 2)) >= 0


def test_analysis_models_datasets():
    assert not analysis.respects_heredity(["A", "BC"], strong=True)
    mf = models.montgomery_filtration()
    sel = analysis.select_heredity(mf["X"], mf["y"], ["A", "AC"], "aic")
    assert "A" in sel["terms"]
    d = analysis.residual_diagnostics(
        linmod.fit(np.column_stack([np.ones(6), np.arange(6.0)]), np.arange(6.0) + R(3).normal(size=6)),
        run_order=np.arange(6),
    )
    assert "durbin_watson" in d
    assert analysis.all_subsets_heredity(mf["X"], mf["y"], ["A", "B", "AB"], 2)[0]["terms"] is not None
    assert models.simulator_5d([0, 0, 0.5, 0, 0]) == pytest.approx(0.0)
    assert datasets.available() == sorted(datasets.INFO) and "reactor" in datasets.describe("reactor_2k4.csv")
    with pytest.raises(KeyError):
        datasets.path("nope.csv")
