from copy import deepcopy
from itertools import product
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from qfe_infra._reports import save_tables
from qfe_infra.economics import structural_inference as model
from qfe_infra.economics.julia_bridge import DEPOT


def test_four_sign_reduction_and_observational_equivalence():
    signs = np.array(list(product([-1, 1], repeat=4)))
    groups = model.counts(signs[:, None], 1)
    np.testing.assert_array_equal(groups.sum(axis=0), [6, 2, 6, 2])
    pairs = np.array([np.mean([s[i]*s[j] for i in range(4) for j in range(i)]) for s in signs])
    np.testing.assert_allclose(groups @ [-1/3, 0, 0, 1], pairs)
    majority = np.sign(signs[:, :3].sum(axis=1))
    np.testing.assert_array_equal(groups @ [0, 0, 1, 1], majority == signs[:, 3])
    # When flip is unknown these two distinct economies induce the very same law.
    easy = model._closed_form(.30, 0.)
    noisy = model._closed_form(.60, .25)
    np.testing.assert_allclose(easy, noisy)
    np.testing.assert_allclose(model._closed_form(.8, .5), groups.mean(axis=0)[None, :])
    for bad in (signs[:, None, :3], np.zeros((1, 1, 4)), np.ones((1, 1, 4), bool)):
        with pytest.raises(ValueError, match="sign"):
            model.counts(bad, 1)


def test_polynomial_and_finite_sample_test_inversion():
    mass = model._closed_form(np.array([0., .45, .8]), .15)
    law = model._pair_law(mass, 3)
    for prob, pmf in zip(mass, law, strict=True):
        exact = np.zeros(13)
        for states in product(range(4), repeat=3):
            score = sum([0, 1, 1, 4][s] for s in states)
            exact[score] += np.prod(prob[list(states)])
        np.testing.assert_allclose(exact, pmf, atol=1e-14)
    accepted, size = model._invert(np.arange(13), law, np.array([3., 4., 9.]), .90)
    np.testing.assert_allclose((accepted*law).sum(axis=1), size)
    assert size.min() >= .90
    ties, _ = model._invert(np.arange(3), np.array([[.1, .8, .1]]), np.array([1.]), .90)
    assert ties.all()


def test_indirect_tie_break_respects_absolute_tolerance():
    # Only differences within 1e-13 can count as ties, even at large distances.
    binding = np.array([-3.-2e-13, -3.-5e-14, 3.])
    np.testing.assert_array_equal(model._nearest(np.array([0., 1.]), binding), [1, 2])


def test_coverage_grade_keeps_empty_sets_and_holes():
    grid = np.arange(5)/5
    mask = np.array([[1, 1, 0, 1, 1], [0]*5, [1]*5], bool)
    intervals = model._intervals(grid, mask)
    stats, trials = model.score(grid, .4, np.full(3, .4), intervals, "weak")
    assert (stats["empty"], stats["disconnected"], stats["attempted"]) == (1, 1, 3)
    assert stats["hits"] == 1 and stats["coverage"] == 1/3
    assert trials.covered.tolist() == [False, False, True]
    assert stats["wilson_lower"] < 1/3 < stats["wilson_upper"]
    with pytest.raises(ValueError, match="off-grid"):
        model.score(grid, .5, np.full(3, .4), intervals, "weak")
    with pytest.raises(ValueError, match="missing estimate"):
        model.score(grid, .4, np.full(3, np.nan), intervals, "weak")


def test_posterior_agrees_with_adaptive_quadrature():
    from scipy.integrate import quad
    from scipy.stats import beta

    grid = np.array(model.calibration()["grid"])
    # Eight unanimous four-order markets, all 16 sign patterns marginalized over value.
    likelihood = 8*np.log(model._closed_form(grid, 0.)[:, -1])
    for prior in ("flat", "low"):
        def kernel(a):
            density = 1 if prior == "flat" else beta.pdf(a/.8, 2, 5)
            return density*(((1+a)/2)**4+((1-a)/2)**4)**8

        expected = quad(lambda x: x*kernel(x), 0., .8)[0]/quad(kernel, 0., .8)[0]
        point, cdf = model._posterior(grid, likelihood[None, :], prior)
        assert point[0] == pytest.approx(expected, abs=3e-5)
        assert cdf[0, 0] == 0 and cdf[0, -1] == 1
        assert np.min(np.diff(cdf[0])) >= 0


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    report, tables = model.structural_inference_study()
    folder = save_tables(tmp_path_factory.mktemp("ce13"), report, tables)
    assert json.loads((folder/"summary.json").read_text())["schema"] == "ce.structural_inference.v1"
    assert len(pd.read_csv(folder/"trials.csv")) == 10000
    return report, tables


def test_smm_breaks_integer_ties_at_lowest_alpha(study):
    report, tables = study
    p = report["parameters"]
    b = tables["binding"].loc[.4]
    # Reconstruct exact numerators from the simulated categories, without using the float moment.
    draws = model.uniforms(p).ravel()
    draws.sort()
    split = np.searchsorted(draws, b.split)
    unanimous = len(draws)-np.searchsorted(draws, 1-b.unanimous)
    simulated = 3*unanimous-split
    observed = tables["observations"].loc["weak"]
    targets = (3*observed.unanimous-observed.split).to_numpy()*p["panels"]
    assert targets[43] == 640
    np.testing.assert_array_equal(simulated[141:143], [639, 641])
    estimates = tables["trials"].loc[("weak", "smm"), "estimate"]
    assert estimates.loc[[43, 60, 154, 263, 287, 333, 408]].eq(.3525).all()
    expected = b.index.to_numpy()[abs(targets[:, None]-simulated).argmin(axis=1)]
    np.testing.assert_array_equal(estimates, expected)


def test_recovery_weak_identification_and_prior_sensitivity(study):
    report, tables = study
    assert max(report["diagnostics"].values()) < 1e-12
    assert {"liquidity.py", "information.py", "structural_inference.jl"} <= report["source_sha256"].keys()
    assert "truth" not in report["parameters"] and "signs" not in report["parameters"]
    assert len(tables["binding"]) == 3*321 and tables["observations"].sum(axis=1).eq(256).all()
    coverage = tables["coverage"]
    assert coverage.attempted.eq(500).all()
    assert coverage.loc["clean60"].rmse.max() < .06
    for method in ("smm", "indirect"):
        assert coverage.loc[("weak", method), "status"] == "weak"
        assert coverage.loc[("weak", method), "empty"] > 0
        assert coverage.loc[("weak", method), "mean_width"] > .65
        assert coverage.loc[("blind", method), "estimates"] == 0
        assert coverage.loc[("blind", method), "mean_width"] == pytest.approx(.8)
        assert coverage.loc[("boundary", method), "pair_slope_at_truth"] == 0
        for checks in report["inference_checks"].values():
            assert checks[method]["coverage_min"] >= .90-1e-10
    assert coverage.loc[("weak", "bayes_flat"), "coverage"] > coverage.loc[("weak", "bayes_low"), "coverage"]
    for method, mean in [("bayes_flat", .4), ("bayes_low", .8*2/7)]:
        np.testing.assert_allclose(tables["trials"].loc[("blind", method), "estimate"], mean, atol=1e-5)
        assert coverage.loc[("boundary", method), "hits"] == 0
    for (design, method), row in coverage.iterrows():
        group = tables["trials"].xs((design, method))
        hits = sum(any(lo <= row.truth <= hi for lo, hi in json.loads(s)) for s in group.intervals)
        assert hits == row.hits and hits/len(group) == row.coverage


@pytest.mark.parametrize("column,value", [
    ("smm", .12), ("indirect", .1), ("dissent", .07), ("agree", False),
    ("alpha", .5), ("flip", .21), ("split", np.nan)])
def test_corrupt_binding_table(study, column, value):
    report, tables = study
    rows = tables["binding"].reset_index().to_dict("records")
    damaged = deepcopy(rows)
    damaged[0][column] = value
    with pytest.raises(ValueError):
        model.verify(report["parameters"], damaged)


def test_replay_same_signs_without_truth_and_no_cross_sample_fit(study):
    report, tables = study
    p = report["parameters"]
    binding = tables["binding"].reset_index()
    signs = model.simulate(.3, 0., p["markets"], 500, 13001)
    with pytest.raises(ValueError, match="grid"):
        model.fit(p, binding, signs)
    counts, fitted, _ = model.fit(p, binding[binding.flip == 0.], signs[:10])
    np.testing.assert_array_equal(counts, tables["observations"].loc["clean30"].values[:10])
    for method, (point, _, _) in fitted.items():
        original = tables["trials"].xs(("clean30", method)).estimate
        np.testing.assert_allclose(original.values[:10], point)
