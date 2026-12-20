import json

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics.crowding import calibration, reference
from qfe_infra.microstructure.population import COHORTS, DT, STEPS, deviations, population_study, simulate


@pytest.mark.parametrize("adaptive", [False, True])
def test_population_recovers_crowding(adaptive):
    p = calibration()
    ref = reference(p, STEPS)
    market, account, _ = simulate(np.zeros(STEPS), np.zeros(STEPS), adaptive=adaptive)
    np.testing.assert_allclose(market["flow"], ref["flow"])
    np.testing.assert_allclose(market["mid"], ref["mid"][:-1])
    np.testing.assert_allclose(account["inventory"], ref["inventory"][COHORTS, 1:])
    np.testing.assert_allclose(account["speed"], ref["speed"][COHORTS])


@pytest.mark.parametrize("adaptive", [False, True])
def test_population_observation_times(adaptive):
    public = np.linspace(-.4, .5, STEPS)
    shocks = np.linspace(-.1, .1, STEPS)
    before, a, _ = simulate(public, shocks, adaptive=adaptive)
    shocks[4] += 5
    public[5:] += 1.
    after, b, _ = simulate(public, shocks, adaptive=adaptive)
    for field in ("speed", "inventory", "price", "cash"):
        np.testing.assert_array_equal(a[field][:, :5], b[field][:, :5])
    assert after["next_mid"][4]-before["next_mid"][4] == pytest.approx(5.)
    if adaptive:
        assert before["flow"][5] != after["flow"][5]
    else:
        np.testing.assert_array_equal(a["speed"], b["speed"])


def test_paired_path_cash_and_marked_cost():
    summary, tables = population_study()
    json.dumps(summary, allow_nan=False)
    market = tables["market"]
    exogenous = ["shock", "external", "outside_impact"]
    fixed, adaptive = [market.xs(k, level="rule") for k in ("fixed", "adaptive")]
    pd.testing.assert_frame_equal(fixed[exogenous], adaptive[exogenous])
    assert not fixed.next_mid.equals(adaptive.next_mid)
    np.testing.assert_allclose(market.next_mid-market.mid, market.impact+market.outside_impact+market.shock,
                               rtol=0, atol=3e-14)
    a = tables["accounts"]
    p = calibration()
    initial = np.take(p["initial"], a.cohort)
    keys = ["path", "rule", "trader"]
    np.testing.assert_allclose(a.inventory, initial+a.shares.groupby(level=keys).cumsum())
    np.testing.assert_allclose(a.cash, -(a.shares*a.price).groupby(level=keys).cumsum())
    equity = a.cash+a.inventory*market.next_mid.reindex(a.index.droplevel("trader")).to_numpy()
    penalties = (a.inventory_cost+a.terminal_cost).groupby(level=keys).cumsum()
    np.testing.assert_allclose(initial*p["spot"]-equity+penalties, a.loss.groupby(level=keys).cumsum(),
                               rtol=0, atol=1e-11)


def test_single_trader_gain_at_finite_size():
    p = calibration()
    ref = reference(p, STEPS)
    results = deviations()
    for (n, cohort), row in results.iterrows():
        initial = p["initial"][cohort]
        v = ref["speed"][cohort]

        def cost(d):
            end = initial+DT*np.cumsum(v+d)
            flow = ref["flow"]+d/n
            return DT*np.sum(p["eta"]*(v+d)**2+p["phi"]*end**2-p["impact"]*end*flow)+p["terminal"]*end[-1]**2

        delta = row.filter(like="change_").to_numpy()
        assert cost(0.)-cost(delta) == pytest.approx(row.gain, abs=1e-13)
        assert row.max_mid_change == pytest.approx(p["impact"]*DT*np.max(abs(delta.cumsum()))/n, abs=1e-13)
        for step in np.eye(STEPS)*1e-4:
            assert cost(delta) < min(cost(delta+step), cost(delta-step))
    for _, group in results.groupby(level="cohort"):
        assert group.gain.is_monotonic_decreasing
        assert group.gain.iloc[0]/group.gain.iloc[-1] == pytest.approx(100, rel=.01)


@pytest.mark.parametrize("path", [np.ones(STEPS-1), np.full(STEPS, np.nan)])
def test_invalid_population_path(path):
    with pytest.raises(ValueError):
        simulate(path, np.zeros(STEPS), adaptive=True)
