"""Independent checks on household demand, firm policies and conditional pricing."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from examples import transmission as demo
from qfe_infra.corporate.valuation import value_operations
from qfe_infra.economics import transmission as tx
from qfe_infra.economics.julia_bridge import DEPOT


QUALITY = [1.8, 2.4, 2.7]
PRICES = [1.7, 2., 2.5]
HOUSEHOLDS = dict(weights=[2, 3, 1], sensitivity=[2., 1.4, 1.2], outside=[.4, .1, .2],
                  feasible=[[True, True, False], [True, True, True], [False]*3])


def test_demand_is_mixture_of_individual_choices_with_outside_option():
    result = tx.demand(PRICES, QUALITY, **HOUSEHOLDS)
    shares = []
    for group, allowed in enumerate(HOUSEHOLDS["feasible"]):
        alpha = HOUSEHOLDS["sensitivity"][group]
        keep = HOUSEHOLDS["outside"][group]
        odds = [np.exp(x-p*alpha-keep) if ok else 0.
                for x, p, ok in zip(QUALITY, PRICES, allowed, strict=True)]
        shares.append(np.array(odds)/(1+sum(odds)))
    np.testing.assert_allclose(result["shares"], np.average(shares, axis=0, weights=[2, 3, 1]))
    assert result["retained"][-1] == 1.
    coefficients = tx.recover_sensitivity(PRICES, QUALITY, outside=HOUSEHOLDS["outside"],
                                          feasible=HOUSEHOLDS["feasible"], retained=result["retained"],
                                          conditional=result["conditional"])
    assert coefficients[-1] is None
    np.testing.assert_allclose(coefficients[:2], [2., 1.4], rtol=0, atol=1e-12)
    altered = deepcopy(result["conditional"])
    altered[1][:2] = altered[1][1::-1]
    with pytest.raises(ValueError, match="Inconsistent"):
        tx.recover_sensitivity(PRICES, QUALITY, outside=HOUSEHOLDS["outside"],
                               feasible=HOUSEHOLDS["feasible"], retained=result["retained"],
                               conditional=altered)


def test_price_derivative_conditioned_on_feasibility():
    def shares(p):
        return np.array(tx.demand(p, QUALITY, **HOUSEHOLDS)["shares"])
    result = tx.demand(PRICES, QUALITY, **HOUSEHOLDS)
    approx = np.column_stack([(shares(PRICES+h)-shares(PRICES-h))/(2e-5) for h in np.eye(3)*1e-5])
    np.testing.assert_allclose(result["derivative"], approx, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result["elasticity"], approx * PRICES / shares(PRICES)[:, None], atol=1e-9)
    blocked = dict(HOUSEHOLDS, feasible=np.zeros((3, 3), dtype=bool))
    assert tx.demand(PRICES, QUALITY, **blocked)["elasticity"] == [None]*3


@pytest.mark.parametrize("patch", [
    dict(weights=[0., 0., 0.]), dict(weights=[1., 2., -1.]), dict(sensitivity=[0., 5., 3.]),
    dict(outside=[float("nan")]*3), dict(feasible=np.eye(3)), dict(feasible=[[True]]),
])
def test_invalid_purchase_conditions(patch):
    with pytest.raises(ValueError):
        tx.demand(PRICES, QUALITY, **dict(HOUSEHOLDS, **patch))


def test_amortization_and_down_payment_are_distinct_constraints():
    inputs = dict(weights=[1, 1, 1], sensitivity=[.01]*3, outside=[1.]*3,
                  liquid=[19., 20., 30.], debt_service=[20., 7.99, 8.], periods=10, down_payment=.2)
    zero = tx.financed_demand([100.], [1.], rate=0., **inputs)
    assert zero["feasible"] == [[False], [False], [True]]
    assert zero["payment"] == [8.]
    market = tx.financed_demand([100.], [1.], rate=.02, **inputs)
    assert market["outside"] == 1.
    balance = 80.
    for _ in range(10):
        balance = balance*1.02-market["payment"][0]
    assert abs(balance) < 1e-10


def test_single_type_recovers_ce15_and_mixture_passes_profit_deviations():
    pytest.importorskip("scipy")
    from qfe_infra.economics.product_market import bertrand
    costs, owners = [1.1, 1.25, 1.7], ["A", "A", "B"]
    ce15 = bertrand(QUALITY, costs, owners, 1.3)
    baseline = tx.competing_prices(costs, QUALITY, owners, weights=[1], outside=[0.],
                                   sensitivity=[1.3], feasible=[[True]*3])
    np.testing.assert_allclose(baseline["prices"], ce15["price"], atol=1e-10, rtol=0)
    fit = tx.competing_prices(costs, QUALITY, owners, **HOUSEHOLDS)
    assert fit["residual"] < 1e-10
    prices = np.array(fit["prices"])

    def profit(quotes, firm):
        x = np.array(owners) == firm
        return (x * (quotes-costs)) @ tx.demand(quotes, QUALITY, **HOUSEHOLDS)["shares"]

    for direction, firm in zip(np.eye(3), owners, strict=True):
        for sign in (-1, 1):
            assert profit(prices + sign*.001*direction, firm) < profit(prices, firm)


def test_deterministic_dynamic_lot_sizing_against_complete_enumeration():
    prices, costs, orders = [6., 8., 6.], [2., 6., 4.], [1, 3, 2]
    plan = tx.operations(prices, costs, orders, inventory=1, capacity=2, cash=2., credit=3.,
                         rate=.1, discount=.95, storage=.25, expansion_cost=1.)
    candidates = []
    for buys in product(range(2), range(2), [0]):
        for quantities in product(range(3), range(4), range(5)):
            stock, capital, cash, pv = 1, 2, 2., 0.
            for t, (expand, q) in enumerate(zip(buys, quantities, strict=True)):
                if q > capital:
                    break
                opening = cash
                loan = max(0, q*costs[t]+expand-opening)
                if loan > 3:
                    break
                cash += loan - expand - q*costs[t]
                stock += q
                sold = min(orders[t], stock)
                stock -= sold
                cash += sold*prices[t] - 1.1*loan - .25*stock
                if cash < 0:
                    break
                capital += expand
                pv += (cash-opening)*.95**(t+1)
            else:
                candidates.append(pv)
    assert abs(plan["value"] - max(candidates)) < 1e-10
    np.testing.assert_allclose(2+np.cumsum(plan["cashflow"]), plan["cash"])
    np.testing.assert_allclose(np.cumsum(plan["production"])+1-np.cumsum(plan["deliveries"]),
                               plan["inventory"])


def test_markov_investment_is_nonanticipating():
    # One extra unit of capacity costs 2 now and yields 5 next period only in the high state.
    common = dict(prices=[[1.], [6.]], costs=[1, 1], orders=[[0], [1]], state=0, periods=2,
                  inventory=0, capacity=0, cash=3., discount=.9, expansion_cost=2.)
    low = tx.markov_operations(transition=[[.7, .3], [.4, .6]], **common)
    high = tx.markov_operations(transition=[[.3, .7], [.4, .6]], **common)
    assert low["value"] == 0 and low["policy"][0]["expanded"] == 0
    assert high["value"] == pytest.approx(.9*(-2+.9*.7*5))
    assert high["policy"][0]["expanded"] == 1
    assert [r["parent"] for r in high["policy"]] == [None, 0, 0]
    assert [r["production"] for r in high["policy"]] == [0, 0, 1]
    assert [r["capacity"] for r in high["policy"]] == [0, 1, 1]
    with pytest.raises(ValueError):
        tx.markov_operations(transition=[[.2, .7], [.4, .6]], **common)


def test_exit_and_financing_constraints():
    common = dict(prices=[1], costs=[2.], orders=[1], inventory=1, capacity=2, cash=0., overhead=2.)
    with pytest.raises(ValueError, match="feasible"):
        tx.operations(**common)
    closed = tx.operations(**common, liquidation=.5)
    assert closed["exited"] == [True] and closed["cash"] == [.5]
    lines = demo.financing()
    assert lines["0"]["value"] < lines["2"]["value"] < lines["6"]["value"]
    assert [s["policy"][0]["expanded"] for s in lines.values()] == [0, 0, 1]
    assert lines["6"]["policy"][0]["borrowing"] == pytest.approx(2.3)


@pytest.mark.parametrize("patch", [
    dict(cash=-1.), dict(discount=1.1), dict(prices=[0]), dict(rate=-1.),
    dict(orders=[2.5]), dict(capacity=2.4), dict(expansion_cost=-1), dict(inventory=-1),
])
def test_invalid_production_plans(patch):
    with pytest.raises(ValueError):
        tx.operations(**dict(dict(prices=[6], costs=[2], orders=[1], inventory=1, capacity=1, cash=5), **patch))


def test_price_news_is_order_symmetric_and_respects_interactions():
    flows, rates = [[12], [18]], [[.05], [.12]]
    r = tx.attribute(flows, rates)
    assert r["cashflow_news"] == pytest.approx(3/1.05 + 3/1.12)
    assert r["discount_news"] == pytest.approx(15*(1/1.12 - 1/1.05))
    risk_free = [[.025], [.045]]
    full = tx.attribute(flows, rates, risk_free=risk_free)
    reverse = tx.attribute(flows[::-1], rates[::-1], risk_free=risk_free[::-1])
    assert full["cashflow_news"]+full["discount_news"] == pytest.approx(18/1.12 - 12/1.05)
    for key in ("cashflow_news", "risk_free_news", "premium_news"):
        assert full[key] == pytest.approx(-reverse[key])


def test_state_independent_kernel_matches_wacc_apv_and_bond_valuation():
    flows = [[90., 120.], [110., 140.]]
    args = dict(cost_of_equity=.05, cost_of_debt=.05, debt_weight=.3, tax_rate=.2)
    apv, ledger = value_operations([100., 130.], **args)
    # Equal required debt and equity returns imply a 5% unlevered rate under the target rule.
    discount = np.tile(1.05**-np.arange(1, 3), (2, 1))
    shields = np.tile(ledger.shield.values, (2, 1))
    result = tx.claim_values(flows, discount, weights=[1., 1.], shield_flows=shields, **args)
    assert result["operations"] == pytest.approx(apv["apv"])
    assert abs(result["gap"]) < 1e-10
    with pytest.raises(ValueError, match="Missing"):
        tx.claim_values(flows, discount, weights=[1., 1.], **args)
    with pytest.raises(ValueError, match="Tax shield"):
        tx.claim_values(flows, discount, weights=[1., 1.], shield_flows=shields+1, **args)


def test_sdf_risk_adjustment_and_invalid_discounts():
    r = tx.claim_values([[4], [8]], [[1.], [.8]], weights=[.5, .5], cost_of_equity=.05)
    assert r["risk_adjustment"] == pytest.approx([-.2])
    assert r["state_value"] == pytest.approx(5.2)
    assert abs(r["gap"]) > .1
    with pytest.raises(ValueError):
        tx.attribute([[1.], [1.]], [[-1.], [.04]])
    with pytest.raises(ValueError):
        tx.claim_values([[4.], [8.]], [[0.], [.8]], weights=[1, 1], cost_of_equity=.05)


def test_offline_example(tmp_path, capsys):
    demo.main(["--output-dir", str(tmp_path)])
    result = json.loads(Path(capsys.readouterr().out.strip()).read_text())
    study = result["durable"]
    assert study["loan_pv_error"] < 1e-10
    base, high = study["markets"]
    assert base["shares"][0] < high["shares"][0] and base["shares"][1] > high["shares"][1]
    assert study["repricing"]["discount_news"] < 0
    assert study["repricing"]["cashflow_news"] < 0
    assert abs(study["matched_kernel"]["gap"]) < 1e-10


@pytest.mark.skipif(not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir(),
                    reason="Requires CE1 Julia environment")
def test_dynamic_game_and_household_link():
    from qfe_infra.economics import industry_game, reference
    metadata, policy = industry_game.industry_game()
    p = metadata["parameters"]
    assert metadata["diagnostics"]["max_gain"] < 1e-12
    assert metadata["diagnostics"]["forward_error"] < 1e-10
    assert policy[0]["actions"] == [0, 0] and policy[-8]["actions"] == [2, 0]
    wrong = deepcopy(policy)
    wrong[-8]["actions"] = [0, 0]
    with pytest.raises(ValueError, match="equilibrium"):
        industry_game.verify(p, wrong)
    report = demo.household_scenario(reference.solve("hank"), as_of=None)
    assert report["base"]["outside"] < report["policy"]["outside"] < report["joint"]["outside"]
