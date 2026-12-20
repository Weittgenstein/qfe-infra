from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics import asset_demand as ad
from qfe_infra.economics._asset_iv import anderson_rubin, identify
from qfe_infra.economics.julia_bridge import DEPOT


def test_cobb_douglas_weights_clear_exactly_and_scale_in_dollars():
    w = np.array([[.3, .2, .1], [.1, .2, .45]])
    funds = np.array([60., 40.])
    supply = np.array([3., 2., 4.])
    anchor = np.array([10., 7., 5.])
    eq = ad.reference(anchor, supply, funds, w, [1., 1.])
    np.testing.assert_allclose(eq["price"], (funds @ w)/supply, atol=1e-12, rtol=0)
    np.testing.assert_allclose(eq["cash"], funds*(1-w.sum(axis=1)))
    eta = [1.1, 2.]
    eq = ad.reference(anchor, supply, funds, w, eta)
    more = ad.reference(anchor*3, supply, funds*3, w, eta)
    np.testing.assert_allclose(more["price"], 3*eq["price"])
    np.testing.assert_allclose(more["quantity"], eq["quantity"])
    np.testing.assert_allclose(more["cash"], 3*eq["cash"])


@pytest.mark.parametrize("key,bad", [
    ("weights", [[.1, .9]]), ("weights", [[0., .1]]), ("anchor", [-1., 2.]),
    ("supply", [1., 0.]), ("budgets", [np.nan]), ("elasticity", [.9]), ("elasticity", [1., 1.])])
def test_clearing_rejects_invalid_domains(key, bad):
    kwargs = dict(anchor=[1., 2.], supply=[1., 2.], budgets=[5.], weights=[[.3, .5]], elasticity=[1.1])
    with pytest.raises(ValueError):
        ad.reference(**(kwargs | {key: bad}))


def test_ar_inversion_matches_explicit_f_tests_even_with_disconnected_sets():
    from scipy.stats import f

    n = 20
    z, noise, weak = np.eye(n)[:3]
    for y, x, region in [(-1.6*z+.3*noise, z, "bounded"),
                         (z+.1*noise, weak, "two_rays"), (noise, weak, "all_real")]:
        result = anderson_rubin(y, x, z, n-1)
        assert result["region"] == region
        for eta in np.linspace(-8, 8, 101):
            u = y+eta*x
            resid = u-z*(z @ u)
            statistic = (n-1)*((u @ u)/(resid @ resid)-1)
            if region == "all_real":
                accepted = True
            else:
                left, right = result["bounds"]
                accepted = (left <= eta <= right) == (region == "bounded")
            assert accepted == (f.sf(statistic, 1, n-1) >= .05)
    with pytest.raises(ValueError):
        anderson_rubin(noise, weak, 0*z, n-1)


def test_estimator_uses_only_visible_revisions_and_rejects_absent_identification():
    pytest.importorskip("linearmodels")
    p = dict(ad.calibration(), periods=14, firm_index=list(range(3))*4)
    rows = [r for r in ad.panel(p, "strong") if r.investor == "growth"]
    late = replace(rows[0], quantity=8*rows[0].quantity, revision="new",
                   published_at="2023-01-01T00:00Z", available_at="2023-06-01T00:00Z")
    settings = dict(identification="Simulated excluded supply shock", exclusion_valid=True)
    first, observed = identify([late, *rows[::-1]], as_of=p["as_of"], **settings)
    second, revised = identify([late, *rows], as_of=late.available_at, **settings)
    assert first["iv_slope"] != pytest.approx(second["iv_slope"])
    assert observed.iloc[0].revision == "first" and revised.iloc[0].revision == "new"
    with pytest.raises(ValueError, match="Rank-deficient"):
        identify([replace(r, supply_shift=0.) for r in rows], as_of=p["as_of"], **settings)
    with pytest.raises(ValueError, match="balanced"):
        identify(rows[:-1], as_of=p["as_of"], **settings)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    pytest.importorskip("linearmodels")
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    cmd = [sys.executable, "examples/asset_demand.py", "--output-dir", str(tmp_path_factory.mktemp("ce10"))]
    path = Path(subprocess.check_output(cmd, text=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"}).strip())
    meta = json.loads(path.read_text())
    p = meta["parameters"]

    def table(name, *columns):
        return pd.read_csv(path.with_name(name+".csv"), float_precision="round_trip").set_index(list(columns))

    market = table("market", "case", "asset")
    positions = table("positions", "case", "investor", "asset")
    accounts = table("accounts", "case", "investor")
    holdings = table("holdings", "design", "period", "asset", "investor")
    rows = []
    for case in p["cases"]:
        key = case["name"]
        diag = meta["diagnostics"]["cases"][key]
        rows.append(dict(name=key, investors=p["investors"], assets=p["assets"],
                         iteration=diag["iterations"], residual=diag["residual"],
                         price=market.loc[key].price.tolist(), cash=accounts.loc[key].cash.tolist(),
                         quantities=[positions.loc[key].loc[i].shares.tolist() for i in p["investors"]]))
    assert ad.verify(p, rows)["derivative_error"] < 1e-7
    return meta, market, positions, accounts, holdings, rows


def test_known_truth_and_weak_and_exclusion_failures(results):
    meta, _, _, _, holdings, _ = results
    p = meta["parameters"]
    designs = meta["identification"]
    assert meta["schema"] == "ce.asset_demand.v1"
    assert {"investment.py", "_asset_iv.py", "demand.py", "causal.py", "asset_demand.py",
            "asset_demand.jl"} <= set(meta["source_sha256"])
    assert len(holdings) == 3*24*40*2 and holdings.index.is_unique
    assert pd.to_datetime(holdings.available_at, utc=True).max() <= pd.Timestamp(p["as_of"])
    for row in designs["strong"]:
        assert row["decision"] == "admitted" and row["reference"] == "chi2(1)"
        assert row["partial_r_squared"] > .6
        assert abs(row["elasticity"]-row["truth"]) < .08 < abs(row["ols_slope"]+row["truth"])
        left, right = row["ar"]["bounds"]
        assert 1 < left < row["truth"] < right
        assert max(row["errors"].values()) < 1e-8
    for row in designs["weak"]:
        assert row["decision"] == "weak_or_wrong_sign" and row["elasticity"] is None
        assert row["ar"]["region"] == "all_real" and row["partial_r_squared"] < .005
    for row in designs["invalid"]:
        assert row["decision"] == "invalid_exclusion" and row["elasticity"] is None
        assert row["partial_r_squared"] > .4 and row["iv_error"] > .5
    for name in ("weak", "invalid"):
        with pytest.raises(ValueError, match="identifying"):
            ad._counterfactuals(p, designs[name], holdings.loc[name])


def test_equilibrium_funding_and_price_response(results):
    meta, market, positions, accounts, holdings, _ = results
    p = meta["parameters"]
    base = market.loc["baseline"]
    assert (base.change == 0).all()
    assert (market.excess_shares.abs() < 1e-9).all()
    prior = holdings.sort_index().loc[("strong", p["benchmark_date"])]
    before = positions.loc["baseline"]
    np.testing.assert_allclose(before.shares, prior.quantity.swaplevel().reindex(before.index))
    for key, row in accounts.groupby(level="case"):
        m = market.loc[key]
        np.testing.assert_allclose(row.equity+row.cash, row.budget, atol=1e-9, rtol=0)
        assert m.supply @ m.price+row.cash.sum() == pytest.approx(row.budget.sum(), abs=1e-9)
    transfer = market.loc["transfer"]
    assert accounts.loc["transfer"].flow.sum() == 0
    assert transfer.change.min() < -.04 and transfer.change.max() > .06
    assert (market.loc["inflow"].change > 0).all()
    assert (market.loc["relax_finance"].value_ratio > 1).all()
    assert meta["diagnostics"]["estimated_vs_true_max_return_gap"] < .003
    # Own-price and cross-price elasticities differ from the within-IV coefficient.
    for investor in p["investors"]:
        rows = before.loc[investor]
        eta = accounts.loc[("baseline", investor)].elasticity
        w = rows.weight.to_numpy()
        shift = np.zeros(len(w))
        shift[0] = 1e-5

        def log_shares(delta):
            raw = w*np.exp((1-eta)*delta)
            return np.log(raw/(1-w.sum()+raw.sum()))-delta

        derivative = (log_shares(shift)-log_shares(-shift))/(2*shift[0])
        np.testing.assert_allclose(derivative[0], rows.own_slope.iloc[0], atol=1e-9, rtol=0)
        np.testing.assert_allclose(derivative[1:], rows.cross_slope.iloc[0], atol=1e-9, rtol=0)


@pytest.mark.parametrize("key", ["missing", "assets", "name", "residual", "iteration", "price", "cash", "quantities"])
def test_mismatched_solver_results_are_rejected(results, key):
    p = results[0]["parameters"]
    rows = deepcopy(results[-1])
    row = rows[1]
    if key == "missing":
        rows.pop()
    elif key == "assets":
        row[key].reverse()
    elif key == "name":
        row[key] = "unknown"
    elif key == "quantities":
        row[key][0][0] = True
    elif key in ("price", "cash"):
        row[key][0] += .01
    else:
        row[key] = 100
    with pytest.raises(ValueError):
        ad.verify(p, rows)
