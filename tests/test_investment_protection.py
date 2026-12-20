from datetime import date
from math import exp

import numpy as np
import pytest

from qfe_infra.derivatives.curves import DiscountCurve, ParRate
from qfe_infra.derivatives.european import EuropeanOption, black_scholes
from qfe_infra.derivatives.surface import OptionQuote, calibrate_surface
from qfe_infra.investment import Account, Mandate, Put
from qfe_infra.investment.protection import chain_inputs, protect, put_quote
from qfe_infra.stochastic import GBM

NOW = "2025-01-02T21:00Z"
END = "2026-01-02T21:00Z"
CONTRACT = Put("PUT", "IX", 10000, END, 10)
PRICES = {"A": 1000, "IX": 10000, "PUT": 100}
STATES = [{"A": 500, "IX": 5000}, {"A": 1200, "IX": 12000}, {"A": 1500, "IX": 15000}]


def test_hedge_and_equity_on_common_outcomes():
    book = Account(120000, puts=[CONTRACT])
    intent, rows = protect(book, {"A": 100}, PRICES, CONTRACT, STATES, as_of=NOW, horizon=END,
                           tail=.5, gamma=1.)
    assert intent.targets == {"A": 100, "PUT": 1}
    assert rows[0]["wealth"] == [69900, 139900, 169900]
    assert rows[1]["wealth"] == [94950, 129950, 144950]
    assert rows[2]["wealth"] == [118899, 138899, 168899]
    for row in rows:
        a, b, c = row["wealth"]
        assert row["ce"] == pytest.approx((a*b*c)**(1/3))
        assert row["es"] == pytest.approx(120000-(2*a+b)/3)
    assert book.cash == 120000 and not book.events
    assert -10 < rows[2]["delta"] < 0
    ix = [dict(s, IX=10000) for s in STATES]
    _, no_match = protect(book, {"A": 100}, PRICES, CONTRACT, ix, as_of=NOW, horizon=END)
    assert no_match[2]["wealth"][0] == 68899


def test_q_revaluation_and_hedge_denials():
    t = "2025-07-02T21:00Z"
    book = Account(120000, puts=[CONTRACT], mandate=Mandate(max_premium=999))
    intent, rows = protect(book, {"A": 100}, PRICES, CONTRACT, STATES, as_of=NOW, horizon=t,
                           max_loss=.01)
    assert intent.action == "ABSTAIN" and not any(row["feasible"] for row in rows)
    assert rows[-1]["wealth"][1] > 138899
    with pytest.raises(ValueError):
        protect(book, {"A": 100}, PRICES, CONTRACT, STATES, as_of=NOW, horizon=NOW)


def test_real_curve_interface_and_held_out_strike():
    pytest.importorskip("scipy")
    expiry = date(2026, 1, 2)
    source = dict(observed_at=NOW, published_at=NOW, available_at=NOW, revision="v1")
    par = ParRate(**source, payments=(expiry,), rate=exp(.04)-1)
    curve = DiscountCurve(as_of=NOW, quotes=(par,))
    model = GBM(spot=10000., volatility=.2, measure="Q", drift=.04)
    prices = []
    for strike in range(9000, 12000, 1000):
        put = EuropeanOption(kind="put", strike=strike, maturity=1.)
        prices.append(OptionQuote(**source, strike=strike, kind="put", expiry=expiry,
                                  premium=black_scholes(model, put)))
    surface = calibrate_surface(curve, spot=10000, quotes=prices, held_out=[(expiry, 10000)])
    inputs = chain_inputs(CONTRACT, surface, NOW)
    np.testing.assert_allclose([inputs["rate"], inputs["volatility"]], [.04, .2], rtol=0, atol=1e-10)
    mark = put_quote(CONTRACT, spot=10000, as_of=NOW, **inputs)
    call = EuropeanOption(kind="call", strike=10000, maturity=1.)
    assert mark == round(black_scholes(model, call)+10000*(exp(-.04)-1))
    assert put_quote(CONTRACT, spot=9000, as_of=END, **inputs) == 1000
    with pytest.raises(ValueError, match="clocks"):
        chain_inputs(CONTRACT, surface, "2025-01-02T20:59Z")
