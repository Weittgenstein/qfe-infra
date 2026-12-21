from decimal import Decimal
from math import exp

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from scipy.stats import poisson

from examples.professional_execution import experiment
from qfe_infra.microstructure.execution import (
    QueueRates, capacity_band, fit_impact, intraday, schedule, shortfall,
)


D = pd.Timestamp("2025-01-02T13:00Z")
M = pd.Timedelta(minutes=1)


def test_fills_reduce_to_count_law_and_competing_risks():
    law = QueueRates(2., 0., 0.).fills(ahead=2, size=3, seconds=2.)
    exact = [poisson.cdf(2, 4), poisson.pmf(3, 4), poisson.pmf(4, 4), poisson.sf(4, 4)]
    np.testing.assert_allclose(law, exact, atol=1e-12)
    q = QueueRates.fit(seconds=10, ahead_lot_seconds=20, executed=15, cancelled_ahead=10, price_moves=5)
    assert q.fills(ahead=0, size=1, seconds=1.)[1] == pytest.approx(.75*(1-exp(-2.)))
    assert q.fills(ahead=4, size=2, seconds=0.).tolist() == [1., 0., 0.]
    slow = QueueRates(1.5, 0., .5).fills(ahead=4, size=2, seconds=5.)
    assert q.fills(ahead=4, size=2, seconds=5.)[-1] > slow[-1]
    assert QueueRates(0., 1., 0.).fills(ahead=10, size=2, seconds=4.)[0] == pytest.approx(1.)


def test_intraday_includes_midpoint_but_avoids_cross_bucket_pairs():
    data = pd.DataFrame(dict(time=[D+i*M for i in range(6)], trade_row=list(range(6)),
        Symbol=["A"]*5+["B"], reason=["included", "included", "midpoint", "included", "bad_prior", "close"],
        sign=[1., -1., None, -1., None, None], impact_bp=[3., 2., None, 1., None, None],
        shares=[2., 1., 5., 2., 100., 1.]))
    r = intraday(data, start=D, end=D+6*M, buckets=2)
    assert r.loc[("A", 0), "lag_product"] == -1.
    assert r.loc[("A", 0), "volume_share"] == .8
    assert np.isnan(r.loc[("A", 1), "lag_product"])
    assert r.loc[("B", 0), "prints"] == 0
    assert r.shares.sum() == 11.


def test_session_resampling_and_impact_capacity():
    data = pd.DataFrame(dict(order_id=list("ABCDE"), known=[D]*4+[D+M], completed=[D]*5,
        session=[1,1,2,2,3], participation=[.1,.2,.1,.2,.1],
        halfspread_bp=[1.]*5, slippage_bp=[2., 3., 4., 7., 1000.]))
    fit = fit_impact(data, as_of=D)
    assert fit.days == 2 and fit.slope_bp == pytest.approx(20.)
    assert set(fit.bootstrap.round(8)) == {10., 20., 30.}
    inputs = dict(fractions=[.5,.5], volumes=[100.,100.], halfspreads=[1.,1.],
                  participation=.25, max_cost_bp=3.)
    result = capacity_band(fit, **inputs)
    assert result["quantity"] == pytest.approx(20.)
    assert result["low"] == pytest.approx(400./30)
    assert capacity_band(fit, **inputs, borrow_limit=10.)["high"] == 10.
    with pytest.raises(ValueError, match="completion"):
        fit_impact(data.assign(completed=D+M), as_of=D)


def test_execution_closed_form_and_participation():
    p = dict(quantity=100., volumes=[200.,300.,500.], halfspreads=[1.]*3,
             slope_bp=25., volatility_bp=[10.]*3, participation=.2)
    vwap = schedule(**p, risk=0.)
    np.testing.assert_allclose(vwap.shares, [20.,30.,50.], atol=1e-6)
    faster = schedule(**p, risk=.1)
    assert faster.shares[0] == pytest.approx(40.)
    assert faster.timing_variance_bp2 < vwap.timing_variance_bp2
    assert faster.friction_bp > vwap.friction_bp
    assert abs(faster.optimality_gap) < 1e-6
    with pytest.raises(ValueError, match="infeasible"):
        schedule(**dict(p, quantity=201.), risk=.1)


def test_execution_saturates_first_bucket_with_large_inventory_penalty():
    # Cost less constant spread is 5 sum(x^2) + 45 ((1-x1)^2 + x3^2).
    # The cap binds on x1 and equal marginal costs give x2 = 10 x3.
    params = dict(quantity=100., volumes=[500.]*3, halfspreads=[1.]*3, slope_bp=25.,
                  risk=.05, participation=.1)
    for last in (30., 1e6):
        plan = schedule(**params, volatility_bp=[30., 30., last])
        np.testing.assert_allclose(plan.shares, [50., 500./11, 50./11], atol=1e-6, rtol=0)
        assert plan.timing_variance_bp2 == pytest.approx(900.*(.25+1/22**2))
        assert abs(plan.optimality_gap) < 1e-6


@pytest.mark.parametrize("n,upper", [(2, 30.), (13, 90.), (26, 180.)])
def test_execution_inventory_quadratic_and_feasible_exchange(n, upper):
    rng = np.random.default_rng(50)
    for _ in range(10):
        volume = rng.uniform(1000./n, 10000./n, n)
        spread = rng.uniform(.2, 4., n)
        vol = rng.uniform(1., upper, n)
        risk, slope = rng.uniform(0., .1), rng.uniform(5., 60.)
        result = schedule(quantity=100., volumes=volume, halfspreads=spread, slope_bp=slope,
                          volatility_bp=vol, risk=risk, participation=.1)
        x = result.shares/100.
        cap = .1*volume/100.
        assert x.sum() == pytest.approx(1., abs=1e-10)
        assert (x >= 0.).all() and (x <= cap+1e-10).all()
        # Reconstruct the complete quadratic in child fractions. All cash
        # and inventory terms remain in bp or bp squared.
        load = np.triu(np.ones((n, n)), k=1)
        timing = load.T @ np.diag(vol**2) @ load
        cost = np.diag(slope*100./volume)
        assert result.timing_variance_bp2 == pytest.approx(x @ timing @ x)
        assert result.friction_bp == pytest.approx(spread @ x+x @ cost @ x)
        gradient = spread+2*(cost+risk*timing) @ x
        # A feasible transfer between any two buckets cannot improve the
        # linearized cost by more than the global certificate.
        transfers = np.minimum.outer(x, np.maximum(0., cap-x))
        improvement = transfers*(gradient[:, None]-gradient[None, :])
        assert improvement.max() <= abs(result.optimality_gap)+1e-9
        assert abs(result.optimality_gap) < 1e-5


@pytest.mark.parametrize("side,sign", [("buy", 1), ("sell", -1)])
def test_partial_fills_cost_identity_and_duplicate_receipts(side, sign):
    args = dict(side=side, quantity=10, decision=(D, 100), arrival=(D+M,101), deadline=(D+4*M,105))
    child = ("1", D+M, 3, "102.25", 102, ".2")
    result = shortfall(**args, fills=[child])
    assert result["delay"] == 3*sign and result["timing"] == 3*sign
    assert result["opportunity"] == 35*sign
    assert result["total"] == sign*Decimal("41.75")+Decimal(".2")
    assert result["total"] == result["paper_pnl"]-result["actual_pnl"]
    with pytest.raises(ValueError, match="fill"):
        shortfall(**args, fills=[child]*2)
    with pytest.raises(ValueError, match="fill"):
        shortfall(**args, fills=[("2",D,1,100,100,0)])


def test_synthetic_design_runs_independently_of_taq():
    summary, tables = experiment()
    assert abs(summary["slope_bp"]-24.) < 1.
    assert "retrospective" not in summary
    assert (tables["schedules"].gap.abs() < 1e-6).all()
