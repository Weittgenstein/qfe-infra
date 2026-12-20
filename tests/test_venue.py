from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from qfe_infra.microstructure.book import replay
from qfe_infra.microstructure.venue import Cancel, Latency, Limit, Send, Timer, simulate


ZERO = Latency(0, 0, 0)
DELAYS = dict(a=ZERO, b=Latency(1, 3, 7), c=ZERO)


def test_example(tmp_path):
    path = Path(subprocess.check_output([sys.executable, "examples/venue.py", "--output-dir", tmp_path],
                                        text=True).strip())
    data = json.loads(path.read_text())
    assert data["accounts"]["seller"] == dict(position=-8, cash=792, fees=8, equity=-16)
    frames = pd.read_csv(path.with_name("decisions.csv"))
    assert frames.position.tolist() == [0]*10+[2, 2, 3, 3]
    assert frames.bid.dropna().index.tolist() == list(range(5, 11))
    assert pd.read_csv(path.with_name("orders.csv")).arrival_ns.tolist() == [2, 2, 5, 7, 8, 9]


def test_price_time_and_multilevel_sweep():
    orders = [Send(0, "a", Limit(1, "ask", 103, 5)), Send(1, "c", Limit(2, "ask", 102, 2)),
              Send(0, "b", Limit(3, "ask", 102, 1)), Send(2, "a", Cancel(2)),
              Send(4, "d", Limit(4, "bid", 104, 5))]
    result = simulate(dict(**DELAYS, d=ZERO), orders, fee=2, mark=100)
    assert [(t.maker, t.price, t.qty) for t in result.fills] == [(3, 102, 1), (2, 102, 2), (1, 103, 2)]
    assert result.accounts["d"] == dict(cash=-522, fees=10, position=5, equity=-22)
    assert result.closing.asks == ((103, 3),)
    assert list(replay(result.tape, "L3"))[-1] == result.closing
    assert "cancel_rejected" in [r.kind for r in result.responses if r.trader == "a"]


def test_arrival_ties_with_earlier_decision_and_later_fixed_send():
    timer = Timer(0, "b", lambda _: (Limit(1, "bid", 100, 1),))
    fixed = [Send(1, "a", Limit(2, "bid", 100, 1)), Send(2, "c", Limit(3, "ask", 99, 1))]
    result = simulate(DELAYS, fixed, timers=[timer], mark=100)
    assert result.fills[0].buyer == "b"
    assert result.closing.orders[0].order_id == 2


def test_decisions_share_public_cutoff_and_do_not_see_zero_delay_actions():
    timers = [Timer(1, "a", lambda v: (Limit(1, "bid", 101, 2),)),
              Timer(1, "c", lambda v: (Limit(2, "ask", 100, 2),) if v.book.bids else ()),
              Timer(2, "c", lambda v: (Limit(3, "ask", 100, 2),) if v.book.bids else ())]
    result = simulate(DELAYS, [], timers=timers, mark=100)
    assert [v.book.bids for v in result.observations] == [(), (), ((101, 2),)]
    assert result.fills[0].taker == 3
    with pytest.raises(FrozenInstanceError):
        result.observations[-1].book.orders[0].qty = 9


def test_no_future_leak_between_exchange_and_local_clock():
    def run(qty):
        orders = [Send(0, "b", Limit(1, "bid", 100, 10)), Send(3, "a", Limit(2, "ask", 99, qty))]
        timers = [Timer(t, "b", lambda v: ()) for t in range(12)]
        return simulate(DELAYS, orders, timers=timers, mark=100)
    a, b = run(3), run(5)
    assert a.observations[:6] == b.observations[:6]
    assert a.observations[6].book.bids != b.observations[6].book.bids
    assert a.observations[2].book is None
    assert [v.position for v in a.observations] == [0]*10+[3, 3]
    for view in a.observations:
        assert view.book is None or view.book.message.receive_ns <= view.now
        assert all(r.receive_ns <= view.now and r.trader == view.trader for r in view.reports)
    assert a == run(3)


def test_ioc_remainder_and_prevent_self_cross():
    orders = [Send(0, "a", Limit(1, "bid", 100, 2)), Send(1, "c", Limit(2, "bid", 99, 3)),
              Send(2, "c", Limit(3, "ask", 98, 5)), Send(3, "a", Limit(4, "ask", 98, 5, True)),
              Send(4, "a", Limit(4, "ask", 98, 5, True)), Send(5, "a", Cancel(4))]
    result = simulate(DELAYS, orders, mark=100)
    assert [(t.taker, t.qty) for t in result.fills] == [(3, 2), (4, 3)]
    assert [r.kind for r in result.responses if r.kind not in ("fill", "accepted", "resting")] == [
        "self_trade_prevented", "expired", "duplicate_id", "cancel_rejected"]
    assert not result.closing.orders


@pytest.mark.parametrize("bad", [lambda: Latency(0, -1, 1), lambda: Latency(False, 0, 1),
    lambda: Limit(1, "bid", 0, 1), lambda: Limit(None, "bid", 100, 1), lambda: Cancel(0),
    lambda: simulate(DELAYS, [Send(2**63-1, "b", Cancel(1))], mark=100),
    lambda: simulate(DELAYS, [Send(0, "z", Cancel(1))], mark=100),
    lambda: simulate(DELAYS, [], fee=-1, mark=100),
    lambda: simulate(DELAYS, [], timers=[Timer(-1, "a", lambda _: ())], mark=100)])
def test_bad_request(bad):
    with pytest.raises(ValueError):
        bad()
