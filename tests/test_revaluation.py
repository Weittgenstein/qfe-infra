from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from qfe_infra.joint.revaluation import Leg, physical_paths, revalue
from qfe_infra.stochastic import GBM


DAYS = [date(2024, 1, 2)+timedelta(days=i) for i in range(4)]


def flat():
    return pd.DataFrame(dict(open=100., close=100., rate=0., vol=0.), index=DAYS)


def test_flat_no_cost_positions_and_expiry():
    leg = Leg(DAYS[2], 95., "call", 1)
    frame, marks = revalue(flat(), [leg], stock_bps=0, contract_fee=0)
    assert frame.premium.tolist() == [-500, 0, 0, 0]
    assert frame.option_value.tolist() == [500, 500, 0, 0]
    assert frame.trade.tolist() == [0, -100, 0, 0]
    assert frame.shares.tolist() == [0, -100, 0, 0]
    assert (frame.nav == 100000.).all()
    assert marks.exercise.sum() == 1


@pytest.mark.parametrize("kind,strike,end,delivery", [
    ("call", 105., 110., 100), ("put", 95., 90., -100), ("put", 95., 95., 0)])
@pytest.mark.parametrize("side", [1, -1])
def test_signed_delivery_once(kind, strike, end, delivery, side):
    path = flat()
    path.loc[DAYS[2]:, "close"] = end
    leg = Leg(DAYS[2], strike, kind, side)
    frame, _ = revalue(path, [leg], hedge=False, contract_fee=1.)
    assert frame.premium.sum() == 0
    assert frame.shares.iloc[-1] == side*delivery
    assert frame.strike_cash.sum() == -strike*side*delivery
    expected = 100000-1-bool(delivery)+side*delivery*(end-strike)
    assert frame.nav.iloc[-1] == pytest.approx(expected)


def test_delay_funding_and_future_shocks():
    path = flat()
    path["vol"], path["rate"] = .2, .04
    path.loc[DAYS[1], "open"] = 103.
    leg = Leg(DAYS[3], 99., "put", -2)
    frame, marks = revalue(path, [leg])
    shares = 200*marks.delta.iloc[0]
    assert frame.trade.iloc[1] == pytest.approx(shares)
    cash = 100000+200*marks.price.iloc[0]-1.30
    cash = (cash*np.exp(.75*.04/365)-shares*103-abs(shares)*103*.0002)*np.exp(.25*.04/365)
    assert frame.cash.iloc[1] == pytest.approx(cash)
    path.loc[DAYS[-1], ["close", "open", "vol", "rate"]] = [75., 76., .85, -.01]
    changed, _ = revalue(path, [leg])
    pd.testing.assert_frame_equal(frame.iloc[:-1], changed.iloc[:-1])
    assert changed.trade.iloc[-1] == frame.trade.iloc[-1]
    np.testing.assert_allclose(changed.nav, changed.reconstructed, atol=1e-8, rtol=0)


def test_simulated_paths_repeat_and_reject_wrong_measure():
    def paths(measure):
        model = GBM(spot=100, volatility=.3, drift=.05, measure=measure)
        return list(physical_paths(model, DAYS, paths=2, seed=99))
    one, two = paths("P")
    pd.testing.assert_frame_equal(one, paths("P")[0])
    assert (one.iloc[-1] != two.iloc[-1]).all()
    with pytest.raises(ValueError):
        paths("Q")


@pytest.mark.parametrize("case", ["order", "vol", "clock", "expiry", "cost"])
def test_invalid_revaluation(case):
    path = flat()
    if case == "vol":
        path.iloc[1, -1] = -1
    if case == "order":
        path = path.iloc[::-1]
    if case == "expiry":
        path = path.drop(DAYS[2])
    leg = Leg(DAYS[0] if case == "clock" else DAYS[2], 110., "put", 1)
    with pytest.raises(ValueError):
        revalue(path, [leg], stock_bps=-1 if case == "cost" else 0)
