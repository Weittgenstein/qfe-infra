from dataclasses import replace
from decimal import Decimal as D

import pytest

from examples.option_account import check, covered
from qfe_infra.accounts.equity import Policy
from qfe_infra.accounts.options import Delivery, reconcile_option, replay_option


def test_covered_call_from_order_to_delivery():
    entry, hedge, mark, expiry, settlement = check()
    assert entry.fill.day > entry.fill.order.datetime.date()
    assert entry.premium == 300 and entry.fees == 1 and entry.contracts == -1
    assert not entry.hedge.fills and hedge.hedge.fills[0].price == 100
    assert hedge.hedge.commissions == 1 and mark.mark == 5
    assert expiry.decision == "assignment" and expiry.contracts == 0
    assert expiry.pending == Delivery(10000, -100) and expiry.delivered == Delivery()
    assert settlement.delivered == expiry.pending and settlement.pending == Delivery()
    assert settlement.shares == 0 and settlement.cash == 15296
    assert settlement.fees == 2 and settlement.decision is None


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("direction", ["BUY", "SELL"])
@pytest.mark.parametrize("lag", [False, True])
def test_cash_strike_and_signed_payout(kind, direction, lag):
    b = covered()
    s = replace(b.series, kind=kind, strike=100 if kind == "call" else 120, delivery="cash",
                settlement=b.series.settlement if lag else b.series.expiry)
    book = replace(b, series=s, hedges=(), sessions=b.sessions if lag else b.sessions[:-1],
                   opening=replace(b.opening, direction=direction, quantity=2))
    rows = replay_option(book)
    assert reconcile_option(rows, book)
    expiry = rows[-2 if lag else -1]
    sign = 1 if direction == "BUY" else -1
    assert expiry.decision == ("exercise" if sign == 1 else "assignment")
    assert rows[0].premium == -600*sign
    assert expiry.pending == (Delivery(2000*sign) if lag else Delivery())
    assert rows[-1].delivered == Delivery(2000*sign)
    assert rows[-1].cash == rows[-1].nav == 15000 + sign*(2000-600) - 6


@pytest.mark.parametrize("kind,direction,shares,cash,hedge", [
    ("call", "BUY", 100, 4697, False), ("put", "BUY", 0, 16696, True),
    ("put", "SELL", 100, 3297, False),
])
def test_physical_delivery_and_post_expiry_risk(kind, direction, shares, cash, hedge):
    b = covered()
    s = replace(b.series, kind=kind, strike=100 if kind == "call" else 120)
    book = replace(b, series=s, hedges=b.hedges if hedge else (), opening=replace(b.opening, direction=direction))
    rows = replay_option(book)
    assert reconcile_option(rows, book)
    assert rows[-1].shares == shares and rows[-1].cash == cash
    assert rows[-1].nav == cash+shares*108
    assert rows[-1].nav-rows[-2].nav == -2*shares-2


@pytest.mark.parametrize("strike", [110, 111])
def test_no_exercise_at_or_out_of_money(strike):
    b = covered()
    b = replace(b, series=replace(b.series, strike=strike))
    rows = replay_option(b)
    assert reconcile_option(rows, b)
    assert rows[-2].decision == "expire" and rows[-2].pending == Delivery()
    assert rows[-1].fees == 0 and rows[-1].delivered == Delivery()
    assert rows[-1].shares == 100 and rows[-1].nav == 16098


def test_short_hedge_borrow_cost_and_long_exercise():
    b = covered()
    sessions = tuple(replace(s, short_limits={"ABC": 100}) for s in b.sessions)
    book = replace(b, sessions=sessions, opening=replace(b.opening, direction="BUY"),
                   hedges=(replace(b.hedges[0], direction="SELL"),),
                   policy=Policy(per_share="0.01", borrow_rate="0.0365"))
    rows = replay_option(book)
    assert reconcile_option(rows, book)
    assert [r.hedge.borrow_fee for r in rows] == [0, 0, D("1.01"), D("1.03"), D("3.30")]
    assert rows[-1].cash == D("14690.66") and rows[-1].shares == 0


def test_future_marks_do_not_change_history():
    b = covered()
    rows = replay_option(b)
    sessions = list(b.sessions)
    sessions[-2] = replace(sessions[-2], closes={"ABC": 99})
    revised = replay_option(replace(b, sessions=sessions))
    assert revised[:-2] == rows[:-2] and revised[-2].decision == "expire"


def test_funding_locates_and_timing():
    b = covered()
    for changed in (replace(b, hedges=()),
                    replace(b, capital=5000, hedges=(), opening=replace(b.opening, direction="BUY"))):
        with pytest.raises(ValueError, match="settlement"):
            replay_option(changed)
    with pytest.raises(ValueError, match="margin"):
        replay_option(replace(b, capital=1000, hedges=(),
                              sessions=tuple(replace(s, short_limits={"ABC": 100}) for s in b.sessions)))
    for args in [dict(opening=replace(b.opening, datetime=b.sessions[1].day)),
                 dict(marks={}), dict(premium=3.1), dict(sessions=b.sessions[:-1]),
                 dict(hedges=(replace(b.hedges[0], datetime=b.series.expiry),))]:
        with pytest.raises(ValueError):
            replace(b, **args)
    for args in [dict(delivery="other"), dict(multiplier=True), dict(kind="american"),
                 dict(settlement=b.sessions[1].day)]:
        with pytest.raises(ValueError):
            replace(b.series, **args)


@pytest.mark.parametrize("i,field,value", [
    (0, "fill", None), (0, "premium", 0), (0, "fees", 0), (1, "contracts", 1), (1, "mark", 3),
    (-2, "decision", "expire"), (-2, "pending", Delivery()), (-1, "delivered", Delivery()),
    (-1, "cash", 0), (-1, "shares", 100), (-1, "nav", 0), (1, "hedge", None),
])
def test_reject_corrupt_ledger(i, field, value):
    b = covered()
    rows = list(replay_option(b))
    if field == "hedge":
        value = replace(rows[i].hedge, fills=())
    rows[i] = replace(rows[i], **{field: value})
    with pytest.raises(ValueError, match="mismatch"):
        reconcile_option(rows, b)
