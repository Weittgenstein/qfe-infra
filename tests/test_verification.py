"""Independent scientific controls and deliberately plausible defects."""
from dataclasses import replace
from math import exp

import numpy as np
import pandas as pd
import pytest

from qfe_infra.verification import (
    check_ewma, compare, european_reference, iv_two_way_reference, minimum_variance_gap,
)


@pytest.fixture
def suite():
    pytest.importorskip("scipy")
    from examples import verification
    return verification


def test_comparison_cannot_broadcast_round_or_reorder():
    def check(a, b):
        return compare("NAV", a, b, unit="cents", tolerance=0.,
                       method="addition", shared="records", limitation="one day")
    for x, y in ((1., [1.]), (np.inf, np.inf), ([], []), (2**53, 2**53+1),
                 (pd.Series([1, 2]), pd.Series([1, 2], index=[1, 0]))):
        with pytest.raises(ValueError):
            check(x, y)
    result = check([[1., 2.], [3., 4.]], [[1., 2.], [2., 4.]])
    assert result.coordinate == (1, 0) and result.count == 4
    with pytest.raises(ArithmeticError, match="cents"):
        result.require()


def test_geometric_weights_catch_wrong_clock_even_with_correct_forecast():
    pytest.importorskip("arch")
    pytest.importorskip("linearmodels")
    from qfe_infra.econometrics import volatility
    returns = pd.Series([.01, -.02, .005, .008, .4])
    settings = dict(as_of=3, decay=.91, steps=5)
    fit = volatility(returns, model="ewma", **settings)
    for row in check_ewma(returns, fit, **settings):
        row.require()
    # Keep the first missing value and future forecasts unchanged.
    old = fit.conditional_variance.copy()
    fit.conditional_variance.iloc[1:-1] = old.iloc[2:].to_numpy()
    history, future, horizon = check_ewma(returns, fit, **settings)
    future.require()
    horizon.require()
    with pytest.raises(ArithmeticError):
        history.require()
    with pytest.raises(ValueError, match="cutoff"):
        check_ewma(returns, fit, **(settings | dict(as_of=4)))


def test_iv_uses_two_way_correction_and_joint_cells(suite, monkeypatch):
    pytest.importorskip("arch")
    pytest.importorskip("linearmodels")
    from qfe_infra import econometrics

    for row in suite.panel():
        row.require()
    fit = econometrics.iv_2sls

    def omit_time(*args, clusters, **kwargs):
        return fit(*args, clusters=clusters.firm, **kwargs)
    monkeypatch.setattr(econometrics, "iv_2sls", omit_time)
    beta, sandwich = suite.panel()
    beta.require()
    with pytest.raises(ArithmeticError, match="Two-way"):
        sandwich.require()


def test_cluster_label_invariance_and_hand_influence_scores():
    y = pd.Series([1., 4., 1.5, 3., -1., 2., 5., 2.])
    x = pd.DataFrame({"const": np.ones(8)})
    ids = pd.DataFrame({"firm": ["a", "a", "a", "a", "b", "b", "b", "b"],
                        "period": [101, 101, 130, 130]*2})
    b, v = iv_two_way_reference(y, x, x, ids)
    assert b["const"] == pytest.approx(y.mean())
    u = y-y.mean()
    firm = u[:4].sum()**2 + u[4:].sum()**2
    period = u[ids.period == 101].sum()**2 + u[ids.period == 130].sum()**2
    joint = sum(u[i:i+2].sum()**2 for i in range(0, 8, 2))
    assert v.iloc[0, 0] == pytest.approx((2*firm + 2*period - 4/3*joint)/64)
    _, reverse = iv_two_way_reference(y, x, x, ids.iloc[:, ::-1])
    pd.testing.assert_frame_equal(reverse, v)
    orthogonal = pd.DataFrame({"z": [-1., 1.]*4})
    with pytest.raises(ValueError, match="Projected"):
        iv_two_way_reference(y, x, orthogonal, ids)
    for bad in (ids[::-1], ids.assign(firm="same"), ids.assign(firm=None)):
        with pytest.raises(ValueError):
            iv_two_way_reference(y, x, x, bad)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_carry_chain_rule_and_put_call_density_scores(kind):
    pytest.importorskip("scipy")
    from qfe_infra.derivatives import EuropeanOption, black_scholes, greeks
    from qfe_infra.stochastic import GBM

    def price(spot):
        return european_reference(kind=kind, spot=spot, strike=90., maturity=.75,
                                  volatility=.17, dividend=.03, rate=-.01)
    q = price(100.)
    model = GBM(spot=100*exp(-.03*.75), volatility=.17, measure="Q", drift=-.01)
    contract = EuropeanOption(kind=kind, strike=90., maturity=.75)
    assert q["price"] == pytest.approx(black_scholes(model, contract), abs=1e-9)
    h = .001
    gradient = (price(100+h)["price"] - price(100-h)["price"])/(2*h)
    assert q["delta"] == pytest.approx(gradient, abs=1e-8)
    # Directly reusing the prepaid-spot delta loses the carry factor.
    g = greeks(model, contract)
    assert abs(q["delta"]-g.delta) > .001
    assert q["delta"] == pytest.approx(exp(-.03*.75)*g.delta, abs=1e-9)
    with pytest.raises(ValueError, match="moneyness"):
        price(.01)


def test_closed_form_greeks_against_quadrature(suite):
    for row in suite.options():
        row.require()


def test_budget_feasibility_alone_does_not_prove_optimality(suite):
    suite.allocation()[0].require()
    covariance = pd.DataFrame(np.diag([.01, .04]))
    gap = minimum_variance_gap(covariance, pd.Series([.5, .5]), cap=.7, budget=1.)
    assert gap == pytest.approx(.015)
    assert minimum_variance_gap(covariance, pd.Series([.7, .3]), cap=.7, budget=1.) == 0.
    for weights in ([.7, .1], [.8, .2]):
        with pytest.raises(ValueError):
            minimum_variance_gap(covariance, pd.Series(weights), cap=.7, budget=1.)


def test_household_response_wrong_date(suite, monkeypatch):
    suite.households()[0].require()
    solve = suite.sequence_jacobian

    def lagged(*args):
        jac = solve(*args)
        return replace(jac, monetary=np.roll(jac.monetary, 1, axis=0))
    monkeypatch.setattr(suite, "sequence_jacobian", lagged)
    with pytest.raises(ArithmeticError, match="consumption derivative"):
        suite.households()[0].require()


def test_earnings_as_cash_fails_issuer_budget(suite, monkeypatch):
    for row in suite.issuer():
        row.require()
    advance = suite.advance

    def omit_working_capital(*args):
        period = advance(*args)
        return replace(period, fcfe=period.closing.account.net_income)
    monkeypatch.setattr(suite, "advance", omit_working_capital)
    for row in suite.issuer():
        with pytest.raises(ArithmeticError):
            row.require()


def test_zero_fee_record_fails_ledger(suite, monkeypatch):
    suite.custody()[0].require()
    audit = suite.audit

    def waive(book):
        next(e for e in book.events if e["kind"] == "fill")["fee"] = 0
        return audit(book)
    monkeypatch.setattr(suite, "audit", waive)
    with pytest.raises(ValueError, match="ledger"):
        suite.custody()


def test_flagship_incorrect_label_score(suite, monkeypatch):
    from examples.monetary_policy_to_execution import run
    suite.flagship()[0].require()
    study = run.study

    def stale(*args, **kwargs):
        report = study(*args, **kwargs)
        next(row for row in report["cfo_scores"] if row["status"] == "scored")["error"] += 1
        return report
    monkeypatch.setattr(run, "study", stale)
    with pytest.raises(ValueError, match="score"):
        suite.flagship()
