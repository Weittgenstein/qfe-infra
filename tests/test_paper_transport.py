"""Exercise the installed adapter and a real local subprocess with disposable accounts."""
from datetime import datetime, timezone
import os
import signal
from time import monotonic

import pytest

pytest.importorskip("pydantic")
from qfe_infra.paper import transport
from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Conflict, Disconnected, Frame, Order
from qfe_infra.paper.transport import ProcessBroker

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX pipe selectors and signals")


def frame(seq):
    return Frame(seq=seq, kind="open" if seq % 2 else "close",
                 at=datetime(2025, 1, 6+(seq-1)//2, 15 if seq % 2 else 21, tzinfo=timezone.utc),
                 prices=(("AAA", 10_000+seq),), capacity=(("AAA", 3),) if seq == 3 else ())


def test_lost_submission_ack_real_worker_death_and_reconnect(tmp_path):
    path = tmp_path/"paper.db"
    order = Order(client_id="buy-1", frame_seq=2, symbol="AAA", signed=5)
    with ProcessBroker(path, "demo", create=True, initial_cash=500_000) as broker:
        assert broker.account == "demo"
        broker.advance(frame(1))
        broker.advance(frame(2))
        broker.lose_next_reply()
        assert broker.lookup(order.client_id) is None
        with pytest.raises(Disconnected):
            broker.submit(order)
        assert broker._process.returncode == -signal.SIGKILL
        with pytest.raises(Disconnected):
            broker.snapshot()
    # Inspect committed state independently before attempting any further operation.
    reader = PaperBroker(path, "demo")
    accepted = reader.snapshot()
    assert accepted.orders == (order,)
    assert [u.status for u in accepted.updates] == ["accepted"]
    assert not accepted.stopped and accepted.cash == 500_000 and not accepted.positions
    with ProcessBroker(path, "demo") as recovered:
        assert recovered.lookup(order.client_id) == order
        assert recovered.snapshot() == accepted
        recovered.submit(order)
        with pytest.raises(Conflict):
            recovered.submit(order.model_copy(update={"signed": 4}))
        assert recovered.snapshot() == accepted
        recovered.advance(frame(3))
        recovered.advance(frame(3))
        result = recovered.snapshot()
        assert result == reader.snapshot()
        assert [u.status for u in result.updates] == ["accepted", "partial", "cancelled"]
        assert result.cash == 500_000-3*10_003-101
        assert result.positions == (("AAA", 3),) and result.fees == 101
        recovered.halt()
        assert recovered.snapshot().stopped
    assert reader.snapshot().stopped


def test_process_loss_before_send_does_not_retry_or_halt(tmp_path):
    path = tmp_path/"paper.db"
    with ProcessBroker(path, "demo", create=True) as broker:
        broker.advance(frame(1))
        broker.advance(frame(2))
        broker._process.kill()
        broker._process.wait(timeout=2.)
        with pytest.raises(Disconnected):
            broker.submit(Order(client_id="lost", symbol="AAA", signed=5, frame_seq=2))
    broker.close()
    with ProcessBroker(path, "demo") as other:
        assert other.lookup("lost") is None
        assert other.snapshot().frames == (frame(1), frame(2))
    with pytest.raises(Disconnected):
        other.snapshot()
    assert not PaperBroker(path, "demo").snapshot().stopped


def test_stopped_worker_times_out_and_is_reaped(tmp_path):
    path = tmp_path/"paper.db"
    with ProcessBroker(path, "demo", create=True) as broker:
        # Timeout just the exchange, independent of Python startup time on a busy machine.
        broker._timeout = .05
        os.kill(broker._process.pid, signal.SIGSTOP)
        start = monotonic()
        with pytest.raises(Disconnected):
            broker.advance(frame(1))
        assert monotonic()-start < 2.
        assert broker._process.returncode == -signal.SIGKILL
    assert PaperBroker(path, "demo").snapshot().frames == ()


def test_pinned_local_account_and_operation_set(tmp_path, monkeypatch):
    path = tmp_path/"with spaces"/"paper.db"
    # A parent may have a development PYTHONPATH and provider configuration.
    (tmp_path/"sitecustomize.py").write_text("raise SystemExit(17)")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    with ProcessBroker(path, "demo", create=True) as broker:
        original = broker.snapshot()
        for op, body in [
            ("bind", {"account": "other"}), ("execute", {"sql": "SELECT 1"}),
            ("connect", {"endpoint": "remote"}), ("halt", {"extra": 1}),
            ("advance", {**frame(1).model_dump(mode="json"), "source": "elsewhere"}),
            ("submit", dict(client_id="a", frame_seq=1, symbol="AAA", signed=True)),
        ]:
            with pytest.raises(ValueError) as caught:
                broker._call(op, body)
            assert type(caught.value) is ValueError
        with pytest.raises(ValueError):
            broker.lookup("a/b")
        with pytest.raises(Conflict):
            broker.advance(frame(2))
        assert broker.snapshot() == original
    with pytest.raises(Conflict):
        ProcessBroker(path, "other")
    with pytest.raises(Conflict):
        ProcessBroker(path, "demo", create=True)
    with pytest.raises(Conflict):
        ProcessBroker(tmp_path/"missing.db", "demo")
    assert not (tmp_path/"missing.db").exists()


@pytest.mark.parametrize("packet", [
    b'["paper.stdio.v2",1,"snapshot",null]\n',
    b'["paper.stdio.v1",true,"snapshot",null]\n',
    b'["paper.stdio.v1",2,"snapshot",null]\n',
    b'["paper.stdio.v1",1,"snapshot",null,null]\n',
    b'["paper.stdio.v1",1,"snapshot",null]',
    b'["paper.stdio.v1",1,"snapshot",null]\n\n',
    b'["paper.stdio.v1",1,"submit",{"a":"1","a":"2"}]\n',
    b'["paper.stdio.v1",1,"submit",NaN]\n',
])
def test_invalid_protocol_envelope_fails_closed(packet):
    with pytest.raises(ValueError):
        transport._decode(packet, 1)


def test_mismatched_reply_invalidates_connection(tmp_path, monkeypatch):
    with ProcessBroker(tmp_path/"paper.db", "demo", create=True) as broker:
        monkeypatch.setattr(transport, "_exchange", lambda *_: transport._encode(1, "ok", None))
        with pytest.raises(Disconnected):
            broker.advance(frame(1))
        assert broker._process.returncode is not None
        with pytest.raises(Disconnected):
            broker.advance(frame(1))


def test_local_only_and_finite_budget(tmp_path):
    for path in (":memory:", "file:other.db", "https://example.invalid"):
        with pytest.raises(ValueError):
            ProcessBroker(path, "demo")
    for timeout in (True, 0, -1, float("inf"), float("nan"), 61):
        with pytest.raises(ValueError):
            ProcessBroker(tmp_path/"paper.db", "demo", timeout=timeout)
    with pytest.raises(ValueError):
        transport._encode(1, "submit", "a"*transport._MAX)


def test_snapshot_split_over_multiple_pipe_reads(tmp_path):
    prices = tuple((f"AAA{i:029}", 10_000) for i in range(256))
    path = tmp_path/"paper.db"
    with ProcessBroker(path, "demo", create=True) as broker:
        for seq in range(1, 9):
            broker.advance(frame(seq).model_copy(update={"prices": prices, "capacity": ()}))
        actual = broker.snapshot()
        assert len(actual.model_dump_json()) > 65536
        assert actual == PaperBroker(path, "demo").snapshot()
