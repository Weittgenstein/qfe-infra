import json
import shutil
from copy import deepcopy
from itertools import product

import numpy as np
import pandas as pd
import pytest

from qfe_infra._reports import save_tables
from qfe_infra.economics import liquidity as model
from qfe_infra.economics.julia_bridge import DEPOT


def test_enumerate_every_history_and_source_by_hand():
    # Order probabilities conditional on state. Aggregate all 2**5 sign histories.
    spec = dict(name="asymmetric", low=90., high=110., prior=.3, informed=.2, cost=.1)
    table = model.reference(spec, 6).loc["asymmetric"]
    for k in range(6):
        mass = np.zeros(k+1)
        for signs in product([-1, 1], repeat=k):
            b = signs.count(1)
            state = np.array([.7, .3])
            for sign in signs:
                state *= [.4, .6] if sign == 1 else [.6, .4]
            mass[b] += sum(state)
            node = table.loc[k+1, b]
            assert node.prior == pytest.approx(state[1]/sum(state))
            for sign, quote in [(-1, node.bid), (1, node.ask)]:
                # Dealer covers processing separately on each side.
                pnl = 0.
                for j, v in enumerate([90., 110.]):
                    prob = .4 + .2*(sign == 2*j-1)
                    pnl += state[j]*prob*(sign*(quote-v)-.1)
                assert pnl == pytest.approx(0., abs=1e-13)
        np.testing.assert_allclose(table.loc[k+1].reach, mass)
    pd.testing.assert_frame_equal(table.loc[:4], model.reference(spec, 4).loc["asymmetric"])


@pytest.mark.parametrize("key,value", [("prior", 0), ("prior", True), ("cost", 10.),
                                        ("informed", 1), ("high", float("nan")), ("low", 130.)])
def test_quote_domain_including_insider_participation(key, value):
    with pytest.raises(ValueError):
        model.reference(dict(model.calibration()["quotes"][2], **{key: value}), 6)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    report, tables = model.liquidity_study()
    out = save_tables(tmp_path_factory.mktemp("ce11"), report, tables)
    assert json.loads((out/"summary.json").read_text())["schema"] == "ce.liquidity.v1"
    assert {"information.py", "asset_demand.py", "liquidity.jl"} <= report["source_sha256"].keys()
    assert len(pd.read_csv(out/"quotes.csv")) == 126
    return report, tables


def test_no_asymmetry_and_adverse_selection_transfer(study):
    report, tables = study
    assert max(report["diagnostics"].values()) < 1e-10
    m = tables["expected"]
    np.testing.assert_allclose(m.loc["symmetric"], 0, atol=1e-12)
    np.testing.assert_allclose(m.loc["processing"].spread, .1)
    assert m.loc["private"].spread.is_monotonic_decreasing
    assert m.loc[("private", 1), "spread"] == pytest.approx(16.)
    assert m.loc[("private", 1), "dealer_loss"] == pytest.approx(4.8)
    np.testing.assert_allclose(m.loc["private"].dealer_loss, m.loc["both"].dealer_loss)
    assert m.loc[("both", 1), "informed_profit"] == pytest.approx(4.78)
    assert m.loc[("fund_flow", 1), "information"] > 0


def test_gaussian_auction_orthogonality_and_deviations(study):
    report, tables = study
    for s in report["parameters"]["auctions"]:
        row = tables["auctions"].loc[s["name"]]
        if not s["insider"]:
            assert row.impact == row.beta == row.insider_profit == 0
            continue
        # A product two-point rule integrates all quadratic moments exactly.
        v, u = np.array(list(product([-1., 1.], repeat=2))).T
        v *= s["value_sd"]
        u *= s["noise_sd"]
        x = row.beta*v
        price = row.impact*(x+u)
        assert np.mean((v-price)*(x+u)) == pytest.approx(0., abs=1e-10)
        assert np.mean((v-price)*x) == pytest.approx(row.insider_profit)
        assert np.mean((v-price)**2) == pytest.approx(row.posterior_variance)
        for y in [.99*x, 1.01*x]:
            assert np.mean((v-row.impact*(y+u))*y) < row.insider_profit


@pytest.mark.parametrize("field,bad", [("ask", 1.), ("informed_profit", np.nan), ("order", 0),
                                        ("dealer_loss", False), ("reach", -1.)])
def test_invalid_solver_evidence(study, field, bad):
    report, tables = study
    result = {k: tables[t].reset_index().to_dict("records")
              for k, t in [("nodes", "quotes"), ("auctions", "auctions")]}
    assert model.verify(report["parameters"], result)
    corrupt = deepcopy(result)
    corrupt["nodes"][0][field] = bad
    with pytest.raises(ValueError):
        model.verify(report["parameters"], corrupt)
