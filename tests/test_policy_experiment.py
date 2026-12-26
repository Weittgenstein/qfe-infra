"""CE27. The equilibrium yield differs from its instrument. Ranks can change."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("scipy")
from qfe_infra.economics import policy_experiment as pe
from qfe_infra.economics.distributional import hank_steady, nonlinear
from qfe_infra.economics.heterogeneous import rouwenhorst


@pytest.fixture(scope="module")
def state():
    return hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))


@pytest.fixture(scope="module")
def run(state):
    return pe.target_rate(state, .5**np.arange(8), target_bp=25., period=0,
                          convention="quarterly", bracket=(0., .01))


def test_recover_price_from_real_return_and_next_inflation(state, run):
    raw = nonlinear(state, .0025*run.shape)
    assert pe.rate_change_bp(state, raw, convention="quarterly")[0] < 21.
    assert abs(run.residual_bp) <= run.tolerance_bp
    p = run.path
    recovered = p.gross_real[1:]*np.exp(np.r_[p.inflation[1:], 0.])
    np.testing.assert_allclose(recovered, p.nominal, rtol=0, atol=1e-12)
    assert (recovered[0]-1-state.rules.rate)*1e4 == pytest.approx(25, abs=1e-6)
    assert run.amplitude > .0025
    assert max(run.checks.values()) < 1e-8
    with pytest.raises(ArithmeticError, match="identity"):
        pe.check_policy(state, replace(p, nominal=p.nominal+.0001), run.monetary)


def test_anticipated_cut_and_distinct_annual_quotes(state):
    run = pe.target_rate(state, [0., 1., .4, .1], target_bp=-25., period=1,
                         convention="annual_effective", bracket=(-.003, 0.))
    i = run.path.nominal[1]
    base = 1 + state.rules.rate
    assert (i**4-base**4)*1e4 == pytest.approx(-25., abs=1e-6)
    simple = pe.rate_change_bp(state, run.path, convention="annual_simple")[1]
    assert simple == pytest.approx(4*(i-base)*1e4)
    assert abs(simple+25.) > .1


@pytest.mark.parametrize("direction", [1., -1.])
def test_bracket_in_either_direction(state, direction):
    r = pe.target_rate(state, [direction], target_bp=5., period=0,
                       convention="quarterly", bracket=(-.002, .002))
    assert direction*r.amplitude > 0.
    assert r.achieved_bp == pytest.approx(5., abs=1e-6)


def test_branch_diagnostics(state, monkeypatch):
    settings = dict(target_bp=1., period=0, convention="quarterly", bracket=(0., .002))
    for invalid in [dict(target_bp=-100), dict(period=-1), dict(period=1),
                    dict(tolerance_bp=0), dict(convention="bp"), dict(probes=2)]:
        with pytest.raises(ValueError):
            pe.target_rate(state, [1.], **(settings | invalid))
    with pytest.raises(ValueError):
        pe.target_rate(state, [0.], **settings)
    with monkeypatch.context() as patch:
        patch.setattr(pe, "brentq", lambda *args, **kwargs: .001)
        with pytest.raises(ArithmeticError, match="missed"):
            pe.target_rate(state, [1.], **settings)
    # A folded response with two candidate roots may not silently select one.
    path = nonlinear(state, [0.])
    monkeypatch.setattr(pe, "nonlinear", lambda s, m: replace(
        path, nominal=1+s.rules.rate+200*(m-.001)**2))
    with pytest.raises(ValueError, match="Ambiguous"):
        pe.target_rate(state, [1.], **settings)


def test_cohorts_and_current_ranks_have_separate_counterfactuals(state, run):
    cuts = (0., .1, .5, .85, 1.)
    cohort = pe.group_consumption(state, run.path, quantiles=cuts)
    current = pe.group_consumption(state, run.path, quantiles=cuts, grouping="current")
    for g in (cohort, current):
        np.testing.assert_allclose(g.weights, [.1, .4, .35, .15])
        np.testing.assert_allclose(g.change @ g.weights, run.path.output-1, rtol=0., atol=1e-8)
    np.testing.assert_allclose(cohort.change[0], current.change[0])
    np.testing.assert_allclose(current.baseline[1], current.baseline[0])
    assert not np.allclose(cohort.baseline[1], cohort.baseline[0])
    assert not np.allclose(current.change[1], cohort.change[1])
    for grouping in ("initial", "current"):
        np.testing.assert_allclose(pe.group_consumption(
            state, nonlinear(state, np.zeros(3)), grouping=grouping).change, 0., atol=1e-8)


def test_atomic_tie_and_expected_cohort_consumption(state, run):
    # Split the atom at zero liquid assets in two. Both subgroups have the
    # same composition, including retirement assets and current efficiency.
    mass = state.mass[0].sum()
    g = pe.group_consumption(state, run.path, rank="liquid",
                             quantiles=(0., mass/2, mass, 1.))
    np.testing.assert_allclose(g.scenario[:, 0], g.scenario[:, 1])
    grid = state.preferences.grid
    expected = 0.
    for j, weight in enumerate(state.mass[0]/mass):
        # Pull next consumption back onto each off-grid saving choice.
        # The implementation pushes initial mass forward instead.
        conditional = state.consumption @ state.transition[j]
        expected += weight*np.interp(state.saving[0, j], grid, conditional)
    assert g.baseline[1, 0] == pytest.approx(expected, abs=1e-11)
    bad = replace(run.path, consumption=run.path.consumption+.0001)
    with pytest.raises(ArithmeticError, match="reconcile"):
        pe.group_consumption(state, bad)
    for args in [dict(grouping="fixed"), dict(rank="h"), dict(quantiles=(0., 0., 1.))]:
        with pytest.raises(ValueError):
            pe.group_consumption(state, run.path, **args)
