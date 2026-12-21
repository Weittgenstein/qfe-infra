from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
from scipy.stats import norm

from qfe_infra.datasets.macro import Observation
from qfe_infra.economics import dsge
from qfe_infra.economics.structural_nk import (
    NK, compare_forecasts, conditioning_error, fit_grid, identification, impulse_error,
    quarterly_panel, us_nk,
)


def test_response_matches_ce4_and_backward_induction():
    p = dsge.calibration()
    model = NK(beta=p["beta"], persistence=(.6, .2, p["rho_m"]))
    s = model.solve()
    shock = p["monetary"]*p["rho_m"]**np.arange(20)
    reference = dsge._linear(p, "nk", shock)
    np.testing.assert_allclose(shock[:, None]*s.response[:, 2], reference[:, [0, 2, 3]], atol=1e-14)
    assert model.roots()[0] > 1.
    assert impulse_error(s) < 1e-11
    with pytest.raises(ValueError, match="roots"):
        replace(model, inflation_response=.5).solve()


@pytest.mark.parametrize("change", [dict(beta=1.), dict(sigma=0.), dict(kappa=-1.),
                         dict(persistence=(.5, 1., .7)), dict(scale=(1., 0., 1.)),
                         dict(intercept=[1., 2.]), dict(noise=[np.nan]*3)])
def test_invalid_model(change):
    with pytest.raises(ValueError):
        NK(**change)


def test_stationarity_smoothing_innovations_and_decomposition():
    s = NK().solve()
    q = np.diag([*np.square(s.model.scale), 0, 0, 0])
    np.testing.assert_allclose(s.transition@s.stationary@s.transition.T + q, s.stationary)
    y = s.simulate(periods=24, seed=2)
    originals = y.copy()
    assert max(conditioning_error(s, y).values()) < 1e-10
    pieces, residual, shocks = s.historical(y)
    f = s.kalman(y, smooth=True)
    np.testing.assert_allclose(residual.T, f.smoothed_measurement_disturbance, atol=1e-12)
    np.testing.assert_allclose(shocks[1:].T, f.smoothed_state_disturbance[:, :-1], atol=1e-12)
    np.testing.assert_allclose(pieces.sum(axis=2)+residual+s.model.intercept, y)
    np.testing.assert_array_equal(y, originals)
    assert identification(s.model)["rank"] == 6
    assert identification(s.model)["step_error"] < 1e-6


def test_conditional_surprise_and_discrete_prior():
    s = NK().solve()
    y = s.simulate(periods=180, seed=81)
    alternative = replace(s.model, scale=(.7,.7,.7))
    fit = fit_grid(y, [s.model, alternative], prior=[.1, .9])
    assert fit.probabilities[0] > .999
    with pytest.raises(ValueError, match="distinct"):
        fit_grid(y, [alternative, alternative])
    with pytest.raises(ValueError, match="prior"):
        fit_grid(y, [s.model, alternative], prior=[0, 1])
    surprise = np.array([0., 0., .0625])
    effect = fit.scenario(y, periods=3, innovation=surprise)-fit.scenario(y, periods=3)
    for t in range(3):
        current = s.response @ (surprise*np.power(s.model.persistence, t))
        lag = 0. if not t else s.response[0] @ (surprise*np.power(s.model.persistence, t-1))
        np.testing.assert_allclose(effect[t], 4*(current-[lag, 0., 0.]), atol=1e-12)


def test_freeze_posterior_and_match_forecasts_without_future_observations():
    s = NK().solve()
    y = s.simulate(periods=45, seed=230)
    more = replace(s.model, persistence=(.82,.5,.7))
    fit, r = compare_forecasts(y, train=30, candidates=[s.model, more])
    mutated = y.copy()
    mutated[37:] += 15.
    other, v = compare_forecasts(mutated, train=30, candidates=[s.model, more])
    np.testing.assert_allclose(fit.probabilities, other.probabilities)
    for key in r:
        np.testing.assert_allclose(r[key][:8], v[key][:8])
    np.testing.assert_allclose(r["structural"][7], fit.scenario(y[:37], periods=1)[0])
    prefix = s.kalman(y[:37])
    mean = s.design @ prefix.predicted_state[:, -1]+s.model.intercept
    sig = s.design @ prefix.predicted_state_cov[:, :, -1] @ s.design.T + np.diag(np.square(s.model.noise))
    _, one = compare_forecasts(y, train=30, candidates=[s.model])
    np.testing.assert_allclose(one["upper"][7], mean+norm.ppf(.95)*np.sqrt(sig.diagonal()))
    with pytest.raises(ValueError, match="Rank"):
        compare_forecasts(np.ones_like(y), train=30, candidates=[s.model])


def test_first_joint_quarter_freezes_same_vintage_base():
    def row(name, month, value, stamp):
        return Observation(name, date(2023, month, 1), value, "units", None,
                           stamp, "2024-01-01T00:00Z", stamp, "fixture")

    apr, jul, aug = "2023-04-02T00:00Z", "2023-07-02T00:00Z", "2023-08-02T00:00Z"
    rows = [row(series, month, 100 if month <= 3 else 204, apr if month <= 3 else jul)
            for series in ("PCEPI", "PCEC96") for month in range(1, 7)]
    rows.extend(row("FEDFUNDS", month, month, jul) for month in range(4, 7))
    rows.extend(row("PCEPI", month, 200, jul) for month in range(1, 4))
    rows.append(row("PCEPI", 6, 9999, aug))
    period = dict(start="2023Q2", end="2023Q2")
    q = quarterly_panel(rows, **period, cutoff=aug).iloc[0]
    assert q.known == pd.Timestamp(jul)
    assert q.inflation == pytest.approx(400*np.log(1.02))
    assert q.funds_rate == 5.
    with pytest.raises(ValueError, match="Missing joint"):
        quarterly_panel(rows, **period, cutoff=apr)
    with pytest.raises(ValueError, match="units"):
        quarterly_panel(rows + [replace(rows[0], unit="changed")], **period, cutoff=aug)


def test_pinned_reference_cannot_be_substituted_with_an_empty_archive(tmp_path):
    with pytest.raises(ValueError, match="pinned"):
        us_nk(tmp_path, as_of="2026-12-16T00:00Z")
