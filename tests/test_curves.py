from dataclasses import replace
from datetime import date, timedelta
from math import exp, log

import pytest

from examples.forward_carry import check
from qfe_infra.derivatives import DiscountCurve, ParRate, forward


NOW = "2024-02-01T16:00Z"
START = date(2024, 2, 1)
MID = START + timedelta(days=182)
END = START + timedelta(days=365)
FIRST = ParRate(rate=.03, payments=(MID,), observed_at=NOW, published_at=NOW,
                available_at=NOW, revision="one")
LAST = replace(FIRST, rate=.05, payments=(MID, END))


def curve(*quotes, as_of=NOW):
    return DiscountCurve(as_of=as_of, quotes=quotes or (LAST, FIRST))


def test_dated_coupon_bootstrap_interpolation_and_forwards():
    c = curve()
    a, b = 182/365, 183/365
    d1 = 1 / (1+a*.03)
    d2 = (1-.05*a*d1) / (1+.05*b)
    assert c.dates == (START, MID, END)
    assert c.factors == pytest.approx([1, d1, d2])
    assert c.discount(START + timedelta(days=91)) == pytest.approx(d1**.5)
    assert c.forward_rate(MID, END) == pytest.approx(log(d1/d2)/b)
    assert .05*(a*c.discount(MID)+b*c.discount(END))+c.discount(END) == pytest.approx(1)
    fair = forward(c, spot=100, maturity=END, income=[(MID, 2)])
    assert fair.delivery_price == pytest.approx((100-2*d1)/d2)
    assert fair.value(fair.delivery_price) == pytest.approx(0)
    assert fair.value(95) == pytest.approx(100-2*d1-95*d2)
    carry = forward(c, spot=100, maturity=END, yield_rate=.03, storage_rate=.01)
    assert carry.delivery_price == pytest.approx(100*exp(-.02)/d2)


def test_visibility_both_clocks_negative_rates_and_no_stale_carry():
    late = replace(FIRST, rate=-.01, revision="late", published_at="2024-02-01T16:15Z",
                   available_at="2024-02-01T16:30Z")
    assert curve(late, FIRST, LAST, as_of="2024-02-01T16:20Z").quotes == (FIRST, LAST)
    assert curve(replace(late, available_at=NOW), FIRST).quotes == (FIRST,)
    assert curve(FIRST, late, as_of=late.available_at).discount(MID) > 1
    with pytest.raises(ValueError, match="visible"):
        curve(as_of="2024-02-02T12:00Z")
    with pytest.raises(ValueError, match="Ambiguous"):
        curve(FIRST, FIRST)


@pytest.mark.parametrize("quotes", [(LAST,), (replace(FIRST, rate=-3),), (FIRST, replace(LAST, rate=4))])
def test_incomplete_or_impossible_curve(quotes):
    with pytest.raises(ValueError):
        curve(*quotes)


@pytest.mark.parametrize("kwargs", [dict(rate=True), dict(rate=float("inf")), dict(payments=()),
                                    dict(payments=(END, MID)), dict(payments=(START,)),
                                    dict(available_at="2024-02-01"), dict(published_at="2024-02-01T10:00Z")])
def test_bad_pillar(kwargs):
    with pytest.raises(ValueError):
        replace(FIRST, **kwargs)


@pytest.mark.parametrize("kwargs", [dict(income=[(MID, 110)]), dict(income=[(START, 1)]),
                                    dict(income=[(MID, 2)], yield_rate=.01), dict(storage_rate=-.1)])
def test_impossible_carry(kwargs):
    with pytest.raises(ValueError):
        forward(curve(), spot=100, maturity=END, **kwargs)


def test_curve_domain_and_settlement():
    with pytest.raises(ValueError):
        curve().forward_rate(END, MID)
    with pytest.raises(ValueError):
        curve().discount(END+timedelta(days=1))
    result = check()
    assert list(result["daily_usd"].values()) == [125, -75, 150, 0, -25]
    assert result["delivery"] == 100 and result["ending_cash"] == 15171
    df = (1 + .05*7/365)**-1
    assert result["pv_daily"] == pytest.approx(125*df**(1/7)-75*df**(2/7)+150*df**(3/7)-25*df)
    assert result["pv_terminal"] == pytest.approx(175*df)
    assert result["pv_daily"] > result["pv_terminal"]
