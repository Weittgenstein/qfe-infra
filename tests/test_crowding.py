from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics import crowding as game
from qfe_infra.economics.julia_bridge import DEPOT


def test_terminal_cost_only_and_single_step_feedback():
    p = dict(game.calibration(), phi=0.)
    independent = game.reference(p, 16, impact=0.)
    speed = -np.array(p["initial"])*p["terminal"]/(p["eta"]+p["terminal"])
    np.testing.assert_allclose(independent["speed"], np.repeat(speed[:, None], 16, axis=1))
    dt, flow = .1, .35
    y = np.array([-2., 0., 1.])
    v = game.best_response(p, y, [flow], dt=dt)
    expected = (p["impact"]*flow*dt/2-p["terminal"]*y)/(p["eta"]+dt*p["terminal"])
    np.testing.assert_allclose(v[:, 0], expected)


def test_zero_net_flow_and_population_replication():
    p = dict(game.calibration(), initial=[-1., 1.], mass=[.5, .5])
    symmetric = game.reference(p)
    np.testing.assert_allclose(symmetric["flow"], 0., atol=1e-14)
    np.testing.assert_allclose(symmetric["speed"], game.reference(p, impact=0.)["speed"])
    p = game.calibration()
    ref = game.reference(p)
    repeated = np.repeat(p["initial"], [2, 5, 3])
    expanded = game.reference(dict(p, initial=repeated, mass=[.1]*10))
    np.testing.assert_allclose(ref["mid"], expanded["mid"])
    np.testing.assert_allclose(ref["speed"], expanded["speed"][[0, 2, 7]])


@pytest.mark.parametrize("settings", [
    dict(initial=[1.]), dict(mass=[-.1, .6, .5]), dict(mass=[.1, .2, .3]), dict(phi=-1),
    dict(eta=0), dict(terminal=np.nan), dict(impact=np.inf), dict(initial=[0., np.nan, 2.])])
def test_reject_invalid_population_or_costs(settings):
    with pytest.raises(ValueError):
        game.reference(dict(game.calibration(), **settings))


@pytest.mark.parametrize("inputs", [
    ([1.], [], .5), ([], [1.], .5), ([1.], [[1.]], .5), ([1.], [np.nan], .5), ([1.], [1.], 0.)])
def test_response_requires_a_flow_forecast(inputs):
    q, flow, dt = inputs
    with pytest.raises(ValueError):
        game.best_response(game.calibration(), q, flow, dt=dt)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    cmd = [sys.executable, "examples/crowding.py", "--output-dir", str(tmp_path_factory.mktemp("ce8"))]
    path = Path(subprocess.check_output(cmd, text=True).strip())
    meta = json.loads(path.read_text())
    market, trades = [pd.read_csv(path.with_name(f"{name}.csv"), float_precision="round_trip")
                      .set_index(["impact", "steps"]) for name in ("market", "trades")]
    cases = []
    for row in meta["diagnostics"]:
        key = row["impact"], row["steps"]
        cases.append(dict(impact=key[0], steps=key[1], iteration=row["iterations"],
                          market=market.loc[key, :"intercept"].values.tolist(),
                          trades=trades.loc[key, :"next_inventory"].values.tolist()))
    assert game.verify(meta["parameters"], cases) == meta["diagnostics"]
    return meta, market, trades, cases


def test_flow_feedback_and_continuous_refinement(report):
    d, markets, trades, _ = report
    p = d["parameters"]
    assert len(markets) == 240 and len(trades) == 720
    for alpha in (0., p["impact"]):
        cases = [row for row in d["diagnostics"] if row["impact"] == alpha]
        assert [r["steps"] for r in cases] == p["steps"]
        gaps = np.array([r["continuous_inventory_error"] for r in cases])
        assert 1.8 < gaps[-2]/gaps[-1] < 2.2
        for row in cases:
            n = row["steps"]
            market = markets.loc[alpha, n]
            m = market.realized.to_numpy()
            np.testing.assert_allclose(m, market.forecast, atol=1e-12, rtol=0.)
            np.testing.assert_allclose(market.next_mid-market.mid, alpha*m/n, atol=3e-14)
            # Off-equilibrium inventory and a truncated horizon, using the original time step.
            for t in (0, n//2, n-1):
                new = np.array([-1.2, 0., 2.7])
                v = game.best_response(p, new, m[t:], dt=1/n, impact=alpha)
                model = market.iloc[t]
                np.testing.assert_allclose(v[:, 0], model.intercept+model.slope*new, atol=1e-12)
    assert markets.loc[.2, 64].realized.iloc[0] < markets.loc[0., 64].realized.iloc[0]


def test_unilateral_deviations_at_fixed_population(report):
    d, markets, trades, _ = report
    p = d["parameters"]
    rng = np.random.default_rng(872)
    for case in d["diagnostics"]:
        n, alpha = case["steps"], case["impact"]
        m = markets.loc[alpha, n].realized.to_numpy()
        baseline = game.reference(p, n, 0.)["speed"]
        for i, path in trades.loc[alpha, n].groupby("cohort"):
            def loss(v):
                end = p["initial"][i]+np.cumsum(v)/n
                return (np.mean(p["eta"]*v**2+p["phi"]*end**2-alpha*m*end)
                        + p["terminal"]*end[-1]**2)

            v = path.speed.to_numpy()
            actual = loss(v)
            assert case["cost"][i] == pytest.approx(actual, abs=1e-12)
            assert case["unilateral_gain"][i] < 1e-12
            assert case["independent_gain"][i] == pytest.approx(loss(baseline[i])-actual, abs=1e-12)
            bump = rng.normal(size=n)*.03
            assert min(loss(v+bump), loss(v-bump)) > actual
            np.testing.assert_allclose(path.cash, -np.cumsum(path.shares*path.price), atol=1e-12)
            assert np.sum(path.shares) == pytest.approx(path.next_inventory.iloc[-1]-path.inventory.iloc[0])


@pytest.mark.parametrize("field", ["steps", "impact", "iteration", "missing", "market", "trades"])
def test_reject_wrong_results(report, field):
    d, _, _, results = report
    bad = deepcopy(results)
    if field == "missing":
        bad.pop()
    elif field in ("market", "trades"):
        for i in range(len(bad[-1][field][0])):
            bad[-1][field][0][i] += .01
            with pytest.raises(ValueError):
                game.verify(d["parameters"], bad)
            bad[-1][field][0][i] -= .01
        return
    else:
        bad[-1][field] = 0
    with pytest.raises(ValueError):
        game.verify(d["parameters"], bad)
