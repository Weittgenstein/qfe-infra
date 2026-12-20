from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import subprocess
import sys

import pandas as pd
import pytest

from examples.book_replay import fixture
from qfe_infra.microstructure.book import Book, Entry, Message, Trade, replay
from qfe_infra.microstructure.flow import features
from qfe_infra.ticks import Status


def event(seq, kind, **values):
    return Message(seq, seq, seq, kind, **values)


@pytest.mark.parametrize("depth", ["L1", "L2", "L3"])
def test_known_images_and_refresh(depth):
    data = fixture(depth)
    out = list(features(data, depth))
    views = [x.view for x in out]
    assert [v.status for v in views] == [
        Status.SNAPSHOT, *([Status.APPLY]*6), Status.GAP, Status.STALE, Status.WAIT,
        Status.SNAPSHOT, Status.APPLY, Status.APPLY]
    initial, checked = views[0], views[6]
    assert initial.bids[0] == (100, 9) and initial.asks[0] == (102, 6)
    assert checked.bids[0] == (101, 3) and checked.asks == ((103, 7),)
    assert checked.bids[1:] == (() if depth == "L1" else ((100, 7), (99, 8)))
    assert all(not v.valid and not (v.trade or v.orders or v.bids or v.asks) for v in views[7:10])
    assert views[10].bids == ((98, 2),) and views[10].asks == ((100, 1),)
    assert out[10].realized_volatility is None and out[10].signed_lots == 0
    assert [(x.view.trade.qty, x.sign, x.method) for x in out if x.view.trade] == [
        (2, 1, "midpoint"), (6, 1, "reported"), (4, 0, "unknown")]
    assert out[11].unknown_lots == 4
    assert out[0].imbalance == pytest.approx(.2)
    obs = [o for o in out[:7] if o.ofi is not None]
    assert [o.ofi for o in obs if o.ofi] == [-2, 3, 6]
    target = math.hypot(math.log(101.5/101), math.log(102/101.5))
    assert obs[-1].realized_volatility == pytest.approx(target)

    # Replacing an authoritative check with an inconsistent one must fail.
    data[6] = replace(data[6], entries=data[6].entries[1:])
    with pytest.raises(ValueError, match="snapshot mismatch"):
        list(features(data, depth))


def test_receive_clock_future_change_and_duplicate():
    data = fixture("L3")
    horizon = data[4].exchange_ns
    before = list(features(data, "L3", as_of=horizon))
    assert before == list(features(data[:4], "L3"))
    assert before[-1].view.asks[0] == (102, 6)
    data[4] = replace(data[4], qty=1)
    assert before == list(features(data, "L3", as_of=horizon))
    same = list(features([*data[:5], data[4]], "L3"))
    assert same[-2].view.asks[0] == (102, 5)
    assert same[-1].view.status == Status.STALE
    assert same[-1].view.trade is same[-1].signed_lots is None
    assert same[-2].view.orders == same[-1].view.orders
    assert same[-1].view.valid


def test_queue_priority_and_immutable_views():
    rows = (Entry("bid", 99, 1, 4), Entry("bid", 100, 7, 7), Entry("bid", 100, 2, 1))
    data = [Message(0, 1, 1, "snapshot", entries=rows),
            Message(1, 1, 1, "cancel", order_id=1, qty=1),
            Message(2, 1, 1, "execute", order_id=7, qty=5),
            Message(3, 1, 1, "execute", order_id=7, qty=2),
            Message(4, 1, 1, "add", order_id=6, qty=2, side="bid", price=100)]
    views = list(replay(data, "L3"))
    assert [v.bids[0] for v in views] == [(100, n) for n in (9, 8, 3, 1, 3)]
    assert views[2].trade == Trade(100, 5, "ask")
    assert [e.order_id for e in views[-1].orders] == [1, 6, 4]
    assert views[0].orders == (rows[1], rows[2], rows[0])
    bad = (rows[0], rows[2], rows[1])
    with pytest.raises(ValueError, match="mismatch"):
        list(replay([data[0], event(1, "check", entries=bad)], "L3"))


@pytest.mark.parametrize("operation", [
    dict(kind="cancel", order_id=8, qty=55), dict(kind="cancel", order_id=9, qty=2),
    dict(kind="execute", order_id=7, qty=1), dict(kind="execute", order_id=6, qty=1),
    dict(kind="add", order_id=8, qty=1, side="ask", price=102),
    dict(kind="add", order_id=9, qty=1, side="ask", price=100),
    dict(kind="quote"), dict(kind="level", side="bid", price=100, qty=0)])
def test_rejected_update_needs_fresh_snapshot(operation):
    rows = (Entry("bid", 100, 2, 8), Entry("bid", 100, 1, 7), Entry("bid", 99, 3, 6))
    book = Book("L3")
    book.apply(event(1, "snapshot", entries=rows))
    with pytest.raises(ValueError):
        book.apply(event(2, **operation))
    skipped = book.apply(event(3, "trade", price=105, qty=4))
    assert skipped.status == Status.WAIT and not skipped.valid
    assert book.apply(event(4, "snapshot")).valid


@pytest.mark.parametrize("depth,rows", [
    ("L1", (Entry("bid", 100, 1), Entry("bid", 99, 3))),
    ("L1", (Entry("bid", 100, 1, 7),)),
    ("L2", (Entry("ask", 100, 1), Entry("ask", 100, 3))),
    ("L2", (Entry("ask", 100, 1), Entry("bid", 101, 3))),
    ("L3", (Entry("bid", 100, 2),))])
def test_bad_snapshot(depth, rows):
    with pytest.raises(ValueError):
        Book(depth).apply(event(1, "snapshot", entries=rows))


@pytest.mark.parametrize("fields", [
    dict(kind="trade", qty=True, price=100), dict(kind="trade", price=0, qty=1),
    dict(kind="trade", side="buy", price=100, qty=1), dict(kind="snapshot", entries=[]),
    dict(kind="level", price=1.0, qty=2, side="ask"), dict(kind="execute", qty=2, order_id=False),
    dict(kind="cancel", qty=1, order_id=3, price=10), dict(kind="invalid")])
def test_invalid_message(fields):
    with pytest.raises(ValueError):
        event(0, **fields)


def test_stream_identity_and_time_bounds():
    m = Message(1, 10, 20, "snapshot", instrument="X", channel=5, venue=2)
    with pytest.raises(ValueError):
        Book("L1").apply(m)
    book = Book("L1", instrument="X", channel=5, venue=2)
    assert book.apply(m).valid
    with pytest.raises(ValueError):
        book.apply(replace(m, seq=2, receive_ns=19))
    with pytest.raises(ValueError):
        list(replay([], "L2", as_of=False))
    with pytest.raises(ValueError):
        list(features([], "L1", window_ns=0))


def test_tick_rule_one_sided_window_and_gap():
    tape = [event(0, "snapshot")] + [
        event(i, "trade", price=p, qty=i) for i, p in enumerate([100, 100, 99, 99, 100], 1)]
    data = list(features(tape, "L1", window_ns=2))
    assert [x.sign for x in data] == [None, 0, 0, -1, -1, 1]
    assert all(x.realized_volatility is None and x.imbalance is None for x in data)
    assert data[3].unknown_lots == 2
    assert data[4].signed_lots == -7 and data[4].confidence == "low"
    assert data[5].signed_lots == 1
    bad = event(7, "trade", price=101, qty=1)
    resumed = list(features([*tape, bad, event(7, "snapshot"), event(8, "trade", price=101, qty=2)], "L1"))
    assert resumed[-1].sign == 0 and resumed[-1].signed_lots == 0


def test_two_sided_window_and_price_changes():
    def q(i, b, a, n, m):
        return event(i, "quote" if i else "snapshot", entries=(Entry("bid", b, n), Entry("ask", a, m)))
    data = [q(0, 99, 101, 4, 5), q(1, 98, 100, 3, 6), q(2, 98, 100, 3, 7),
            event(3, "quote"), q(4, 101, 102, 1, 3)]
    out = list(features(data, "L1", window_ns=2))
    assert [o.ofi for o in out] == [None, -10, -1, None, None]
    assert out[1].realized_volatility == pytest.approx(abs(math.log(99/100)))
    assert out[2].realized_volatility == 0
    assert out[4].realized_volatility is None


def test_differential_mbo_against_independent_price_levels():
    rng = random.Random(2001)
    mbo, mbp = Book("L3"), Book("L2")
    for book in [mbo, mbp]:
        book.apply(event(0, "snapshot"))
    active = {}
    for i in range(1, 501):
        if not active or rng.random() < .53:
            side = rng.choice(["bid", "ask"])
            price = rng.randint(95, 99) if side == "bid" else rng.randint(100, 104)
            size = rng.randint(1, 8)
            order = event(i, "add", side=side, price=price, qty=size, order_id=i)
            active[i] = side, price, size
        else:
            key = rng.choice(list(active))
            side, price, size = active[key]
            amount = rng.randint(1, size)
            order = event(i, "cancel", order_id=key, qty=amount)
            if amount == size:
                del active[key]
            else:
                active[key] = side, price, size-amount
        total = sum(n for s, p, n in active.values() if s == side and p == price)
        a = mbo.apply(order)
        b = mbp.apply(event(i, "level", side=side, price=price, qty=total))
        assert a.bids == b.bids and a.asks == b.asks
        assert sum(qty for _, qty in a.bids+a.asks) == sum(n for _, _, n in active.values())


def test_offline_cli_normalized_jsonl(tmp_path):
    source = tmp_path/"input.jsonl"
    source.write_text("".join(json.dumps(asdict(m))+"\n" for m in fixture("L2")))
    cmd = [sys.executable, "examples/book_replay.py", "--depth", "L2", "--input", source,
           "--output-dir", tmp_path, "--as-of", "912"]
    path = Path(subprocess.check_output(cmd, text=True).strip())
    summary = json.loads(path.read_text())["streams"]["L2"]
    assert summary["checked"] == 1 and summary["lots"] == 8 and not summary["synchronized"]
    assert len(pd.read_csv(path.parent/"L2_book.csv")) == 8
    assert len(pd.read_csv(path.parent/"L2_features.csv")) == 6
    source.write_text('{"seq": 2}\n')
    assert subprocess.run(cmd, capture_output=True).returncode == 2


def test_initial_wait_and_stale_recovery_are_invisible():
    initial = event(1, "trade", price=100, qty=1)
    old = Message(0, 0, 1, "snapshot")
    data = list(features([initial, old, event(1, "snapshot"), event(2, "trade", price=101, qty=1)], "L1"))
    assert [o.view.status for o in data] == [Status.WAIT, Status.STALE, Status.SNAPSHOT, Status.APPLY]
    assert all(o.view.trade is None and o.signed_lots is None for o in data[:2])
    assert data[-1].sign == 0


def test_empty_tape_header_precision_and_prefix_fingerprint():
    from examples.book_replay import report

    depth = 2**53+5
    data = [event(1, "snapshot", entries=(Entry("bid", 99, 1), Entry("ask", 101, 1))),
            event(2, "level", side="bid", price=99, qty=depth+1)]
    baseline, tables = report(data, "L2", 5, 2)
    assert tables["trades"].empty and "qty" in tables["trades"]
    assert str(depth) in tables["features"].to_csv()
    assert report([*data, event(3, "trade", price=100, qty=2)], "L2", 5, 2)[0] == baseline
    assert report(data[:-1], "L2", 5, 2)[0]["prefix_sha256"] != baseline["prefix_sha256"]


def test_expiring_volatile_quotes_against_direct_window():
    rng = random.Random(2002)
    mids = [rng.randint(50, 150) for _ in range(200)]
    data = [event(i, "quote" if i else "snapshot", entries=(Entry("bid", p-1, 1), Entry("ask", p+1, 1)))
            for i, p in enumerate(mids)]
    for i, obs in enumerate(features(data, "L1", window_ns=9)):
        if i:
            terms = [math.log(mids[j]/mids[j-1]) for j in range(max(1, i-7), i+1)]
            assert obs.realized_volatility == pytest.approx(math.hypot(*terms), abs=1e-13, rel=0)
