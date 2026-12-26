"""A synthetic hedge sleeve in a user's base currency, using public interfaces only."""
from decimal import Decimal
from math import erf, sqrt

import pytest

from qfe_infra.accounts.settlement import Fixing, Holdings, Posting, statement
from qfe_infra.capabilities import discover
from qfe_infra.decision_audit import Fill, audit_order
from qfe_infra.derivatives import EuropeanOption, greeks
from qfe_infra.integration import ExecutionClock, Observation, Quantity
from qfe_infra.stochastic import GBM


CLOSE = "2024-05-02T20:00Z"
OPEN = "2024-05-03T13:30Z"
RECEIPT = "2024-05-03T13:30:01Z"
DUE = "2024-05-07T18:00Z"
END = "2024-05-07T20:00Z"
STOCK = Quantity("USD/share", "event", "price", "stock", "nominal USD")


def hedge(signal, sizing):
    last, = signal
    model = GBM(spot=last.read(STOCK), volatility=.2, measure="Q", drift=.02)
    put = EuropeanOption(kind="put", strike=100, maturity=.25)
    return round(-100 * greeks(model, put).delta)


@pytest.mark.parametrize("price", [90, 110])
def test_partial_hedge_and_export_to_an_aud_statement(price):
    """Only the stock sleeve enters the ledger. The option book is external."""
    pytest.importorskip("scipy")
    card = discover("inspect", "timing")
    assert any(edge["target"] == "settlement" and edge["condition"] for edge in card["relationships"])

    close = Observation("A", "close", STOCK, 100, CLOSE, CLOSE, CLOSE, "quote")
    auction = Observation("A", "open", STOCK, price, OPEN, OPEN, RECEIPT, "auction")
    clock = ExecutionClock(CLOSE, "2024-05-03T13:25Z", OPEN, RECEIPT, DUE)
    # ATM put, no carry income. d1 = (r + sigma^2 / 2) sqrt(T) / sigma = 0.1.
    shares = round(50 * (1 - erf(.1 / sqrt(2))))
    order = dict(instrument="A", order_id="hedge", signal_at=CLOSE, sizing_inputs=(),
                 rule=hedge, submitted=shares, benchmark=close)
    with pytest.raises(ValueError, match="Future"):
        audit_order(clock, signal_inputs=(auction,), **order)
    assert audit_order(clock, signal_inputs=(close,), **order).status == "unidentified"
    match = Fill("hedge", 35, auction, assumption="Partial opening allocation")
    audit = audit_order(clock, signal_inputs=(close,), fill=match, **order)
    assert audit.status == "conditional" and audit.submitted == 46
    assert audit.gross_shortfall == 35 * (price - 100)

    # Transfer integral dollar amounts exactly in these two scenarios.
    cost = Decimal(str(audit.fill.price.value)) * audit.fill.quantity
    events = (
        Posting(currency="USD", key="capital", kind="flow", at=CLOSE, known_at=CLOSE, amount=6000),
        Posting(currency="USD", key="purchase", kind="trade", at=OPEN, known_at=RECEIPT,
                due_at=DUE, amount=-cost, fee=3),
        Posting(currency="USD", key="paid", kind="payment", at=DUE, known_at=DUE,
                settles="purchase", amount=-cost-3),
    )
    marks = [Holdings(currency="USD", at=OPEN, known_at=RECEIPT, value=cost),
             Holdings(currency="USD", at=END, known_at=END, value=111*audit.fill.quantity)]
    rates = [Fixing(currency="USD", base="AUD", at=t, known_at=t, rate=rate)
             for t, rate in [(CLOSE, "1.50"), (END, "1.52")]]
    initial, booked, paid, final = (
        statement(events, as_of=t, base="AUD", marks=marks, fixings=rates)
        for t in (CLOSE, RECEIPT, DUE, END)
    )
    assert booked.nav == paid.nav == Decimal("8995.50")
    assert booked.wallets["USD"].available == paid.wallets["USD"].settled == 6000 - 35*price - 3
    # Local gain at the closing exchange rate plus FX on the initial funding.
    assert final.gain_since(initial) == Decimal("1.52") * (35*(111-price)-3) + Decimal(".02")*6000
