from datetime import datetime, timezone

import pytest

from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Conflict, Frame, Order, Snapshot, Update
from qfe_infra.paper.feed import synthetic_stream
from qfe_infra.paper.ledger import audit


def test_sealed_protocol_rejects_unknown_routes_and_nonexecution_terms():
    kwargs = dict(client_id="request", frame_seq=2, symbol="A", signed=10)
    with pytest.raises(ValueError):
        Order(**kwargs, route="live")
    for value in (True, .5, 0, 10**9):
        with pytest.raises(ValueError):
            Order(**dict(kwargs, signed=value))
    with pytest.raises(ValueError):
        Update(seq=1, frame_seq=2, client_id="o", status="accepted", signed=1, price=5)
    with pytest.raises(ValueError):
        Update(seq=1, frame_seq=2, client_id="o", status="filled", signed=0, price=5)


@pytest.mark.parametrize("prices", [(("A", 0),), (("B", 1), ("A", 1)), (("A", 1), ("A", 2)), (("C", 1.),)])
def test_closed_symbol_vectors(prices):
    with pytest.raises(ValueError):
        Frame(seq=1, kind="open", at=datetime.now(timezone.utc), prices=prices)


@pytest.fixture
def broker(tmp_path):
    broker = PaperBroker(tmp_path/"broker", "sample", create=True)
    stream = list(synthetic_stream(periods=2))
    for d in stream[:2]:
        broker.advance(d.frame)
    for symbol, signed in (("A", 20), ("B", 10), ("C", -1)):
        broker.submit(Order(client_id=symbol, frame_seq=2, signed=signed, symbol=symbol))
    broker.advance(stream[2].frame.model_copy(update=dict(capacity=(("A", 12),))))
    return broker


def test_partial_fills_with_same_open_cancellation(broker):
    snap = broker.snapshot()
    ledger = audit(snap)
    assert not ledger.working and (ledger.fills, ledger.cancelled, ledger.rejected) == (2, 1, 1)
    assert ledger.nav == snap.initial_cash-202 and snap.fees == 202
    assert snap.positions == (("A", 12), ("B", 10))
    assert Snapshot.model_validate_json(snap.model_dump_json()) == snap


def test_independent_reconciliation_rejects_tampering(broker):
    snap = broker.snapshot()
    for edit in (dict(cash=snap.cash+1), dict(positions=()), dict(fees=1), dict(orders=snap.orders[::-1])):
        with pytest.raises(Conflict):
            audit(snap.model_copy(update=edit))
    for idx, change in ((0, dict(status="rejected", reason="cash_limit")), (2, dict(reason="gross_limit")),
                        (3, dict(fee=102)), (3, dict(price=1)), (4, dict(reason="halted")), (5, dict(seq=4))):
        events = list(snap.updates)
        events[idx] = events[idx].model_copy(update=change)
        with pytest.raises(Conflict):
            audit(snap.model_copy(update={"updates": tuple(events)}))
    a,b,c,d,e,f = snap.updates
    reordered = tuple(u.model_copy(update=dict(seq=n)) for n,u in enumerate((a,b,c,f,d,e), 1))
    with pytest.raises(Conflict, match="lifecycle"):
        audit(snap.model_copy(update=dict(updates=reordered)))
