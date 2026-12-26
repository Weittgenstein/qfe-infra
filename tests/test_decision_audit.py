"""Independent checks of daily, intraday book and delayed option hedge assumptions."""
from dataclasses import replace

import pytest

from qfe_infra.decision_audit import Fill, audit_order
from qfe_infra.integration import ExecutionClock, Observation, Quantity, observe


DAY = "2024-05-02T20:00:00Z"
NEXT = "2024-05-03T13:30:00Z"
SUBMIT = "2024-05-03T13:29:59Z"
RECEIPT = "2024-05-03T13:30:01Z"
SETTLE = "2024-05-06T15:00:00Z"
CLOCK = ExecutionClock(DAY, SUBMIT, NEXT, RECEIPT, SETTLE)
PRICE = Quantity("USD/share", "event", "price", "equity", "nominal USD")
CLOSE = Observation("A", "close", PRICE, 100, DAY, DAY, DAY, "exchange")
OPEN = Observation("A", "open", PRICE, 110, NEXT, NEXT, RECEIPT, "exchange")
BUDGET = replace(CLOSE, name="budget", spec=replace(PRICE, unit="USD", kind="stock"), value=1000)


def size(signal, sizing):
    close, = signal
    budget, = sizing
    return int(budget.read(BUDGET.spec) // close.read(PRICE))


def order(**changes):
    options = dict(clock=CLOCK, order_id="1", instrument="A", signal_at=DAY, signal_inputs=(CLOSE,),
                   sizing_inputs=(BUDGET,), submitted=10, rule=size, benchmark=CLOSE)
    return audit_order(**(options | changes))


def test_future_auction_does_not_change_intent():
    amended = replace(CLOSE, value=110, published_at=NEXT, available_at=RECEIPT)
    signals = observe([amended, CLOSE], as_of=DAY).history("A", "close")
    for price in [110, 80]:
        event = Fill("1", 10, replace(OPEN, value=price), assumption="Cross at the opening uncross")
        audit = order(fill=event, signal_inputs=signals)
        assert audit.status == "conditional"
        assert audit.submitted == 10
        assert audit.gross_shortfall == 10*price - 1000
    with pytest.raises(ValueError, match="Future"):
        order(signal_inputs=[OPEN], submitted=9)
    with pytest.raises(ValueError, match="Future"):
        order(sizing_inputs=(BUDGET, replace(OPEN, name="daily_volume")))
    with pytest.raises(ValueError, match="pretrade"):
        order(submitted=9)
    with pytest.raises(ValueError, match="Late comparison"):
        order(benchmark=OPEN)


def test_maturity_precedes_fitting_and_signal():
    last = "2024-05-01T20:00:00Z"
    signal = replace(CLOSE, name="valid_return", period_end=last, published_at=last, available_at=last)
    audit = order(labels=[signal], fit_at=last)
    assert audit.labels == (signal,)
    for bad in (replace(signal, available_at=DAY), replace(signal, published_at=DAY), OPEN):
        with pytest.raises(ValueError, match="Future"):
            order(labels=[bad], fit_at=last)
    with pytest.raises(ValueError, match="fit time"):
        order(labels=[signal])
    with pytest.raises(ValueError, match="fit must"):
        order(labels=[signal], fit_at=NEXT)
    with pytest.raises(ValueError, match="signal"):
        order(signal_at=NEXT)


def test_trading_constraints():
    flag = replace(CLOSE, name="available", value=1, spec=replace(PRICE, unit="flag", kind="index"))
    shares = replace(BUDGET, name="sellable", spec=replace(BUDGET.spec, unit="shares"), value=10)
    sale = dict(rule=lambda signal, sizing: -size(signal, sizing), submitted=-10,
                fill=Fill("1", -6, replace(OPEN, value=95), receipt_id="m1"))
    audit = order(**sale, tradable=flag, sellable=shares, lot_size=5)
    assert audit.status == "reported"
    assert audit.gross_shortfall == 30
    with pytest.raises(ValueError, match="available shares"):
        order(**sale, sellable=replace(shares, value=9))
    with pytest.raises(ValueError, match="trading"):
        order(tradable=replace(flag, value=0))
    with pytest.raises(ValueError, match="Future"):
        order(tradable=replace(flag, available_at=NEXT))
    with pytest.raises(ValueError, match="lots"):
        order(lot_size=3)


def test_receipt_dates_and_match_limits():
    receipt = Fill("1", 10, OPEN, receipt_id="R-1")
    for change in ({"quantity": 11}, {"quantity": -1}, {"quantity": True},
                   {"order_id": "2"}, {"price": replace(OPEN, entity="B")},
                   {"assumption": "at touch"}, {"receipt_id": None},
                   {"price": replace(OPEN, available_at=SETTLE)},
                   {"price": replace(OPEN, spec=replace(PRICE, unit="EUR"))},
                   {"price": replace(OPEN, spec=replace(PRICE, measure="Q"))}):
        with pytest.raises(ValueError):
            order(fill=replace(receipt, **change))
    with pytest.raises(ValueError, match="strictly"):
        order(clock=replace(CLOCK, submitted_at=NEXT))


def test_book_ambiguity_and_deferred_signal():
    # Same reported volume, different queue priority, same order size.
    clock = ExecutionClock("2024-05-03T13:29:59.999100Z", "2024-05-03T13:29:59.999600Z",
                           NEXT, RECEIPT, SETTLE)
    at = "2024-05-03T13:29:59.999000Z"
    bid = Observation("A", "bid", PRICE, 110, at, at, at, "level-1")
    options = dict(clock=clock, signal_at=at, signal_inputs=(bid,), benchmark=bid,
                   submitted=9, sizing_inputs=(BUDGET,))
    unknown = order(**options)
    assert unknown.status == "unidentified" and unknown.fill is None and unknown.gross_shortfall is None
    fills = [order(**options, fill=Fill("1", q, OPEN, assumption=f"{9-q} shares ahead")) for q in (9, 2)]
    assert {a.status for a in fills} == {"conditional"}
    assert {a.fill.quantity for a in fills} == {9, 2}
    with pytest.raises(ValueError, match="Future"):
        order(**(options | dict(signal_inputs=(replace(bid, available_at=clock.decision_at),))))


def test_delayed_put_hedge():
    from qfe_infra.derivatives import EuropeanOption, greeks
    from qfe_infra.stochastic import GBM

    def hedge(signal, sizing):
        spot, = signal
        model = GBM(spot=spot.read(PRICE), volatility=.2, measure="Q", drift=.02)
        put = EuropeanOption(kind="put", strike=100, maturity=.25)
        return round(-100*greeks(model, put).delta)

    # d1 = 0.1. Long 100 puts need 46 shares to the nearest whole share.
    audit = order(submitted=46, rule=hedge, sizing_inputs=(),
                  fill=Fill("1", 46, OPEN, assumption="Order crosses on next open"))
    assert audit.gross_shortfall == 460
    assert audit.status == "conditional"
    with pytest.raises(ValueError, match="strictly"):
        order(clock=replace(CLOCK, submitted_at=DAY, executed_at=DAY), submitted=46, rule=hedge)


def test_ledger_can_balance_even_with_a_future_dependent_order():
    from qfe_infra.investment import Account, Intent, audit

    book = Account(200_000)
    shares = int(BUDGET.value // OPEN.value)
    book.approve(Intent("REBALANCE", {"A": shares}), DAY, {"A": 10000})
    oid = book.submit("A", shares, 11000, SUBMIT)
    book.receive(oid, "match-1", shares, 11000, NEXT, RECEIPT)
    book.end(SETTLE)
    audit(book)
    assert book.cash == 200_000 - shares*(11000+1)
    with pytest.raises(ValueError, match="pretrade"):
        order(order_id=str(oid), submitted=shares, fill=Fill(str(oid), shares, OPEN, receipt_id="match-1"))


def test_repeated_market_marks_must_be_consistent_across_roles():
    with pytest.raises(ValueError, match="Conflicting"):
        order(benchmark=replace(CLOSE, value=1000), fill=Fill("1", 10, OPEN, receipt_id="matched"))
    with pytest.raises(ValueError, match="observed outcomes"):
        order(labels=[replace(CLOSE, role="assumed", method="proxy")], fit_at=DAY)


def test_two_matching_lot_quotes_still_cannot_be_multiplied_by_shares():
    quote = replace(PRICE, unit="USD/100 shares")
    with pytest.raises(ValueError, match="per share"):
        order(benchmark=replace(CLOSE, name="lot_close", spec=quote),
              fill=Fill("1", 10, replace(OPEN, spec=quote), receipt_id="matched"))
