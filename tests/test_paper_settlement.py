from datetime import datetime, timedelta, timezone
from decimal import localcontext
from fractions import Fraction
from random import Random

import pytest

from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Conflict, Frame, Order
from qfe_infra.paper.market import CENT, USD, Action, Tick
from qfe_infra.paper.settlement import Balance, Notice, Ticket, commission, settle


def tick(day=1, *, kind="open", **data):
    stamp = datetime(2025, 1, 1, 15 if kind == "open" else 21, tzinfo=timezone.utc)+timedelta(days=day-1)
    return Tick(seq=day*2-int(kind == "open"), kind=kind, at=stamp, received_at=stamp, **data)


def order(symbol, signed, key=None):
    return Ticket(client_id=key or symbol, symbol=symbol, signed=signed)


def verify(before, event, orders=()):
    """Apply only the published deltas to reconstruct the resulting account."""
    after, changes = settle(before, event, orders)
    assert Balance.model_validate_json(after.model_dump_json()) == after
    cash, paid = before.cash, before.fees
    held, exits = dict(before.positions), dict(before.exits)
    for notice in changes:
        assert Notice.model_validate_json(notice.model_dump_json()) == notice
        cash += notice.cash
        paid += notice.fee
        symbol = notice.symbol
        held[symbol] = held.get(symbol, 0)+notice.signed
        if notice.kind == "exit":
            exits[symbol] = notice.price
        assert cash >= 0 and held[symbol] >= 0
    assert after == Balance(cash=cash, fees=paid, exits=tuple(sorted(exits.items())),
                            marks=event.prices, positions=tuple(sorted((s, q) for s, q in held.items() if q)))
    return after, changes


def test_dividend_precedes_split_and_execution_without_rounding():
    prior = Balance(cash=100*USD, positions=(("A", 10), ("B", 3)))
    events = (Action(symbol="A", dividend=11, numerator=3, denominator=2),
              Action(symbol="B", dividend=12), Action(symbol="C", dividend=13),
              Action(symbol="D", numerator=2))
    opening = tick(prices=(("A", 50*USD), ("B", 12*USD), ("C", 3*USD+1)), actions=events)
    orders = (order("A", -10), order("B", -3), order("C", 7), order("D", 1))
    with localcontext() as context:
        context.prec = 4
        after, notices = verify(prior, opening, orders)
    assert [(n.kind, n.symbol, n.signed, n.reason) for n in notices] == [
        ("dividend", "A", 0, ""), ("split", "A", 5, ""), ("dividend", "B", 0, ""),
        ("cancelled", "A", 0, "split"), ("filled", "B", -3, ""),
        ("filled", "C", 7, ""), ("cancelled", "D", 0, "split")]
    assert after.positions == (("A", 15), ("C", 7))
    assert after.fees == 202*CENT
    assert after.cash == 115*USD+10*11+3*12-7-after.fees
    assert after.nav == 886*USD+146-after.fees
    reverse = tick(2, actions=(Action(symbol="A", denominator=5),))
    adjusted, (notice,) = verify(after, reverse)
    assert notice.signed == -12 and adjusted.positions == (("A", 3), ("C", 7))
    assert adjusted.nav is None


def test_fractional_shares_reject_entire_open_without_credit():
    prior = Balance(cash=0, positions=(("A", 12), ("B", 3)))
    event = tick(actions=(Action(symbol="A", dividend=USD), Action(symbol="B", dividend=USD, denominator=2)))
    with pytest.raises(Conflict, match="fractional"):
        settle(prior, event, (order("A", -1),))
    assert prior == Balance(cash=0, positions=(("A", 12), ("B", 3)))


@pytest.mark.parametrize("payout", [0, 3*USD+1])
def test_quarantine_then_confirm_without_revising_the_past(payout):
    prior = Balance(cash=50*USD, positions=(("A", 7), ("B", 3)), marks=(("A", USD), ("B", USD)))
    prices = (("B", 20*USD), ("C", 2*USD))
    unknown = tick(exits=(("A", None), ("X", None)), prices=prices)
    orders = (order("A", -7), order("B", -2), order("C", 5))
    pending, changes = verify(prior, unknown, orders)
    assert changes[0].price is None and changes[0].cash == changes[0].signed == 0
    assert [n.reason for n in changes] == ["", "", "delisted", "", "unpriced_holdings"]
    assert pending.nav is None and pending.positions == (("A", 7), ("B", 1))
    assert pending.cash == 90*USD-101*CENT
    assert verify(pending, tick(2, exits=(("A", None),), prices=prices)) == (pending, ())
    known = tick(3, exits=(("A", payout),), prices=prices)
    cleared, (notice,) = verify(pending, known)
    assert notice == Notice(kind="exit", symbol="A", price=payout, cash=7*payout, signed=-7)
    assert cleared.cash == pending.cash+7*payout and cleared.nav == cleared.cash+20*USD
    assert cleared.positions == (("B", 1),) and pending.nav is None
    assert verify(cleared, tick(4, prices=prices, exits=(("A", payout),))) == (cleared, ())
    for bad in (tick(5, exits=(("A", None),)), tick(5, exits=(("A", payout+1),)),
                tick(5, prices=(("A", USD),)), tick(5, actions=(Action(symbol="A", dividend=3),))):
        with pytest.raises(Conflict):
            settle(cleared, bad)


def test_known_payout_available_before_orders_and_exit_is_terminal():
    prior = Balance(cash=0, positions=(("A", 2),))
    event = tick(prices=(("B", 4*USD),), exits=(("A", 5*USD), ("Z", None)))
    state, changes = verify(prior, event, (order("A", -2), order("B", 2)))
    assert state.nav == 10*USD-101*CENT
    assert [n.kind for n in changes] == ["exit", "exit", "cancelled", "filled"]
    _, (blocked,) = verify(state, tick(2), (order("A", 2),))
    assert blocked.reason == "delisted"


def test_close_never_fills_or_carries_absent_marks():
    prior = Balance(cash=5*USD, positions=(("A", 2),), marks=(("A", 3*USD),))
    waiting = (order("A", -2),)
    stale, notices = verify(prior, tick(kind="close", members=()), waiting)
    assert not notices and stale.nav is None and not stale.marks
    suspended, notices = verify(stale, tick(2, suspended=("A",), prices=(("A", 8*USD),)), waiting)
    assert suspended.nav == 21*USD and notices[0].reason == "suspended"
    assert suspended.positions == prior.positions and suspended.cash == prior.cash


def test_missing_price_blocks_risk_increases_only_with_unvalued_holdings():
    prior = Balance(cash=100*USD, positions=(("A", 2),))
    opening = tick(prices=(("B", USD),))
    stale, notices = verify(prior, opening, (order("A", -2), order("B", 1)))
    assert stale.nav is None and [n.reason for n in notices] == ["missing_price", "unpriced_holdings"]
    released, notices = verify(stale, tick(2, prices=(("A", USD), ("B", USD))), (order("B", 1), order("C", 1)))
    assert released.nav == 102*USD-101*CENT and [n.reason for n in notices] == ["", "missing_price"]


@pytest.mark.parametrize("members, admitted", [(None, ("A", "B")), ((), ()), (("B",), ("B",))])
def test_opening_membership_change_blocks_new_buys_but_permits_exit(members, admitted):
    prior = Balance(cash=100*USD, positions=(("C", 2),))
    event = tick(prices=(("A", USD), ("B", USD), ("C", 3*USD)), members=members)
    orders = (order("A", 4), order("B", 4), order("C", -2))
    result, notices = verify(prior, event, orders)
    assert [(n.kind, n.reason) for n in notices] == [
        ("filled", "") if s in admitted else ("cancelled", "not_member") for s in ("A", "B")
    ] + [("filled", "")]
    assert result.positions == tuple((s, 4) for s in admitted)
    assert result.fees == (1+len(admitted))*101*CENT
    assert result.cash == (106-4*len(admitted))*USD-result.fees


def test_capacity_shared_by_actual_fills_only():
    opening = tick(prices=(("A", USD),), capacity=(("A", 73),))
    working = (order("A", -2, "short"), order("A", 61, "a"), order("A", 20, "b"), order("A", 1, "c"))
    result, notices = verify(Balance(cash=100*USD), opening, working)
    assert result.positions == (("A", 73),) and result.fees == 223*CENT
    assert [(n.client_id, n.kind, n.reason) for n in notices] == [
        ("short", "cancelled", "shares_limit"), ("a", "filled", ""),
        ("b", "partial", ""), ("b", "cancelled", "capacity"), ("c", "cancelled", "capacity")]
    assert notices[2].signed == 12 and result.cash == 27*USD-result.fees


def test_gaps_and_tiny_sales_cannot_overdraw_cash():
    prior = Balance(cash=0, positions=(("A", 1), ("B", 1)))
    opening = tick(prices=(("A", USD), ("B", 4*USD), ("C", USD)))
    orders = (order("A", -1), order("C", 1, "early"), order("B", -1), order("C", 1, "late"))
    result, notices = verify(prior, opening, orders)
    assert [n.reason for n in notices] == ["cash_limit", "cash_limit", "", ""]
    assert result.cash == 3*USD-202*CENT and result.positions == (("A", 1), ("C", 1))


def test_exact_account_totals_against_rational_dollars():
    rng = Random(2302)
    state = Balance(cash=1_000_000_000*USD+1)
    cash, shares, cost = Fraction(state.cash, USD), 0, Fraction(0)
    for day in range(1, 81):
        price = rng.randrange(1, 100*USD)
        size = rng.randrange(1, 100)
        signed = -size if shares >= size and rng.randrange(2) else size
        opening = tick(day, prices=(("A", price),))
        state, (fill,) = verify(state, opening, (order("A", signed, f"t{day}"),))
        fee = max(Fraction(101, 100), Fraction(2*size, 100))
        cash -= signed*Fraction(price, USD)+fee
        cost += fee
        shares += signed
        assert fill.kind == "filled" and fill.signed == signed
        assert Fraction(state.nav, USD) == cash+shares*Fraction(price, USD)
        assert Fraction(state.cash, USD) == cash and Fraction(state.fees, USD) == cost


def test_cent_prices_match_legacy_broker_per_open(tmp_path):
    legacy = PaperBroker(tmp_path/"legacy", "paper", create=True)
    balance = Balance(cash=legacy.snapshot().initial_cash*CENT)
    working = ()
    for day, a, b, limits, quantities in [
        (1, 5500, 7000, (), (75, 10)),
        (2, 5560, 7110, (("A", 61), ("B", 0)), (-50, 100)),
        (3, 5610, 120_000, (), ()),
    ]:
        prices = (("A", a), ("B", b))
        for kind in ("open", "close"):
            event = tick(day, kind=kind, prices=tuple((s, p*CENT) for s, p in prices),
                         capacity=limits if kind == "open" else ())
            prior = legacy.snapshot()
            legacy.advance(Frame(seq=event.seq, kind=kind, at=event.at, prices=prices, capacity=event.capacity))
            balance, changes = verify(balance, event, working)
            expected = legacy.snapshot()
            assert balance.positions == expected.positions and balance.cash == expected.cash*CENT
            assert balance.fees == expected.fees*CENT
            updates = expected.updates[len(prior.updates):]
            assert [(n.client_id, n.kind, n.signed, n.price or 0, n.fee, n.reason) for n in changes] == [
                (u.client_id, u.status, u.signed, u.price*CENT, u.fee*CENT, u.reason) for u in updates]
            working = ()
        if quantities:
            working = tuple(order(s, q, f"{s}_{day}") for s, q in zip(("A", "B"), quantities, strict=True))
            for ticket in working:
                legacy.submit(Order(frame_seq=event.seq, **ticket.model_dump()))
            assert all(u.status == "accepted" for u in legacy.snapshot().updates[-2:])


@pytest.mark.parametrize("data", [
    dict(cash=True), dict(cash=-1), dict(fees=-1), dict(positions=(("A", 0),)),
    dict(marks=(("B", USD), ("A", USD))), dict(exits=(("A", None), ("A", USD))),
    dict(positions=(("A", 3),), exits=(("A", 0),)), dict(marks=(("A", USD),), exits=(("A", None),))])
def test_balance_validation(data):
    with pytest.raises(ValueError):
        Balance(**dict({"cash": 0}, **data))


@pytest.mark.parametrize("data", [
    dict(kind="filled", client_id="a", signed=1, price=USD, cash=-USD),
    dict(kind="cancelled", client_id="a", reason="capacity", fee=5),
    dict(kind="exit", signed=-1), dict(kind="dividend", price=5, cash=9),
    dict(kind="split", signed=0), dict(kind="split", signed=3, client_id="x")])
def test_notice_validation(data):
    with pytest.raises(ValueError):
        Notice(symbol="A", **data)


def test_forged_instances_invalid_orders_and_duplicate_ids_are_rejected():
    before = Balance(cash=USD)
    event = tick(prices=(("A", USD),))
    first = order("A", 2)
    assert commission(0) == 0
    for bad in (True, 1.5, 0):
        with pytest.raises(ValueError):
            order("A", bad)
        with pytest.raises(ValueError):
            settle(before, event, (first.model_copy(update=dict(signed=bad)),))
    with pytest.raises(ValueError):
        commission(True)
    with pytest.raises(Conflict):
        settle(before, event, (first, order("B", 2, first.client_id)))
    with pytest.raises(ValueError):
        settle(before.model_copy(update=dict(cash=-1)), event)
    with pytest.raises(ValueError):
        settle(before, event.model_copy(update=dict(prices=(("A", 0),))))
