from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3
import subprocess
import sys

import pandas as pd
import pytest

from qfe_infra.accounts.equity import replay_equities
from qfe_infra.accounts.sleeves import FEES, synthetic
from qfe_infra.event import OrderEvent
from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Conflict, Frame, Order


def frame(seq, a=100, b=200, capacity=()):
    day = datetime(2025, 1, 6, tzinfo=timezone.utc)+timedelta(days=(seq-1)//2)
    return Frame(seq=seq, kind="open" if seq % 2 else "close",
                 at=day.replace(hour=14 if seq % 2 else 21),
                 prices=(("A", a), ("B", b)), capacity=capacity)


def order(client="buy", seq=2, symbol="A", signed=20):
    return Order(client_id=client, frame_seq=seq, symbol=symbol, signed=signed)


def start(path, funds=100_000):
    broker = PaperBroker(path, "paper", create=True, initial_cash=funds)
    broker.advance(frame(1))
    broker.advance(frame(2))
    return broker


def test_exclusive_account_and_no_implicit_initialization(tmp_path):
    path = tmp_path/"sample #1"/"paper.sqlite3"
    with pytest.raises(Conflict):
        PaperBroker(path, "paper")
    assert not path.exists()
    initial = start(path).snapshot()
    with pytest.raises(Conflict):
        PaperBroker(path, "paper", create=True)
    with pytest.raises(Conflict):
        PaperBroker(path, "other")
    link = tmp_path/"link"
    link.symlink_to(path)
    with pytest.raises(Conflict):
        PaperBroker(link, "paper")
    broker = PaperBroker(path, "paper")
    assert broker.snapshot() == initial
    path.rename(tmp_path/"moved")
    with pytest.raises(Conflict):
        broker.lookup("buy")
    assert not path.exists()


@pytest.mark.parametrize("path", ["", ":memory:", "file:remote", "https://example.invalid/paper"])
def test_requires_local_file_path(path):
    with pytest.raises(ValueError):
        PaperBroker(path, "paper", create=True)


def test_no_reinvestment_of_unsettled_sales(tmp_path):
    broker = start(tmp_path/"store", funds=10_000)
    broker.submit(order(signed=1))
    broker.advance(frame(3, a=9_899))
    broker.advance(frame(4, a=9_899))
    broker.submit(order("exit", 4, "A", -1))
    broker.submit(order("other", 4, "B", 1))
    assert [u.reason for u in broker.snapshot().updates[-2:]] == ["", "cash_limit"]
    broker.advance(frame(5, a=9_899))
    state = broker.snapshot()
    assert not state.positions and state.cash == 10_000-2*101


@pytest.mark.parametrize("close, expected", [(140, "accepted"), (150, "rejected")])
def test_reserve_cash_for_both_pending_sale_shortfall_and_buy(tmp_path, close, expected):
    broker = start(tmp_path/"store", funds=10_000)
    broker.submit(order(signed=1))
    broker.advance(frame(3, a=9_549))
    broker.advance(frame(4, a=1, b=close))
    broker.submit(order("exit", 4, "A", -1))
    broker.submit(order("other", 4, "B", 1))
    # Leave 350 cents. Selling costs 100 and buying costs either 241 or 251.
    assert [u.status for u in broker.snapshot().updates[-2:]] == ["accepted", expected]
    broker.advance(frame(5, a=1, b=150))
    state = broker.snapshot()
    assert [u.reason for u in state.updates if u.client_id == "other"][-1] == "cash_limit"
    assert not state.positions and state.cash == 250


def test_partial_fill_then_cancel_remainder_and_sell(tmp_path):
    path = tmp_path/"store"
    broker = start(path)
    broker.submit(order(signed=75))
    broker.submit(order("other", 2, "B", 5))
    prior = broker.snapshot()
    assert prior.cash == prior.initial_cash and not prior.positions and not prior.fees
    broker.advance(frame(3, 110, 200, (("A", 61),)))
    broker.advance(frame(4))
    broker.submit(order("exit", 4, "B", -5))
    broker.advance(frame(5, 120, 201))
    state = PaperBroker(path, "paper").snapshot()
    assert state.positions == (("A", 61),)
    assert state.fees == 122+101+101
    assert state.cash == 100_000-61*110+5-state.fees
    assert [u.seq for u in state.updates] == list(range(1, 8))
    assert [(u.frame_seq, u.status, u.signed, u.fee, u.reason) for u in state.updates] == [
        (2, "accepted", 0, 0, ""), (2, "accepted", 0, 0, ""), (3, "partial", 61, 122, ""),
        (3, "cancelled", 0, 0, "capacity"), (3, "filled", 5, 101, ""),
        (4, "accepted", 0, 0, ""), (5, "filled", -5, 101, "")]


def test_stable_ids_and_exact_duplicates_even_after_halt(tmp_path):
    path = tmp_path/"store"
    broker = start(path)
    assert broker.lookup("buy") is None
    broker.submit(order())
    broker.submit(order("second", 2, "B", 7))
    broker.halt()
    state = broker.snapshot()
    assert state.stopped and [r.reason for r in state.updates] == ["", "", "halted", "halted"]
    reopened = PaperBroker(path, "paper")
    reopened.halt()
    reopened.submit(order())
    reopened.advance(frame(1))
    assert reopened.lookup("buy") == order()
    for conflict in [lambda: reopened.submit(order(signed=30)), lambda: reopened.submit(order("fresh")),
                     lambda: reopened.advance(frame(3)), lambda: reopened.advance(frame(2, 105))]:
        with pytest.raises(Conflict):
            conflict()
    assert reopened.snapshot() == state
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone() == (6,)


@pytest.mark.parametrize("action", [
    lambda b: b.submit(order(seq=1)), lambda b: b.submit(order(seq=4)),
    lambda b: b.submit(order(symbol="X")), lambda b: b.advance(frame(1, 110)),
    lambda b: b.advance(frame(4)), lambda b: b.advance(frame(3).model_copy(update={"kind": "close"})),
    lambda b: b.advance(frame(3).model_copy(update={"at": frame(2).at})),
    lambda b: b.advance(frame(3).model_copy(update={"prices": (("A", 100),)}))])
def test_conflict_rolls_back(tmp_path, action):
    broker = start(tmp_path/"store")
    before = broker.snapshot()
    with pytest.raises(Conflict):
        action(broker)
    assert broker.snapshot() == before


def test_first_frame_and_utc_clock(tmp_path):
    broker = PaperBroker(tmp_path/"store", "paper", create=True)
    with pytest.raises(Conflict):
        broker.advance(frame(2).model_copy(update={"seq": 1}))
    broker.advance(frame(1))
    with pytest.raises(Conflict):
        broker.submit(order(seq=1))
    with pytest.raises(Conflict):
        broker.advance(frame(2).model_copy(update={"at": frame(4).at}))
    with pytest.raises(ValueError):
        broker.advance(frame(2).model_copy(update={"at": datetime(2025, 1, 6, 18)}))
    broker.advance(frame(2))
    with pytest.raises(ValueError):
        broker.submit(order().model_copy(update={"signed": True}))
    assert not broker.snapshot().orders


@pytest.mark.parametrize("size,reason", [
    (-1, "shares_limit"), (425, "symbol_limit"), (481, "gross_limit"), (995, "cash_limit")])
def test_durable_risk_rejection(tmp_path, size, reason):
    path = tmp_path/"store"
    broker = start(path)
    instruction = order(signed=size)
    broker.submit(instruction)
    broker.submit(instruction)
    assert broker.lookup("buy") == instruction
    with pytest.raises(Conflict):
        broker.submit(order("new"))
    broker.advance(frame(3))
    state = PaperBroker(path, "paper").snapshot()
    update, = state.updates
    assert (update.status, update.reason) == ("rejected", reason)
    assert state.cash == state.initial_cash and not state.fees and not state.positions


@pytest.mark.parametrize("second, expected", [(30, ""), (31, "gross_limit"), (300, "cash_limit")])
def test_risk_accounts_for_pending_buys_including_fees(tmp_path, second, expected):
    broker = start(tmp_path/"store")
    broker.submit(order(signed=420))  # exactly 42% single-name exposure
    broker.submit(order("second", 2, "B", second))
    first, other = broker.snapshot().updates
    assert first.status == "accepted"
    assert other.reason == expected


@pytest.mark.parametrize("mode", ["gap", "capacity", "expensive_sale", "reserve"])
def test_open_funding_and_unavailable_sales(tmp_path, mode):
    broker = start(tmp_path/"store", 10_000)
    broker.submit(order(signed=1))
    if mode == "gap":
        broker.advance(frame(3, a=10_000))
    elif mode == "capacity":
        broker.advance(frame(3, capacity=(("A", 0),)))
    else:
        broker.advance(frame(3, a=9_899))
        broker.advance(frame(4, a=1 if mode == "reserve" else 9_899))
        broker.submit(order("sell", 4, "A", -1))
        broker.advance(frame(5, a=50))
    last = broker.snapshot().updates[-1]
    assert last.status == ("rejected" if mode == "reserve" else "cancelled")
    assert last.reason == ("capacity" if mode == "capacity" else "cash_limit")
    assert broker.snapshot().cash == (10_000 if mode in ("gap", "capacity") else 0)


def test_same_account_concurrent_writers(tmp_path):
    path = tmp_path/"paper"
    def create(_):
        try:
            PaperBroker(path, "paper", create=True)
        except Conflict:
            return 0
        return 1

    def retry(_):
        b = PaperBroker(path, "paper")
        b.advance(frame(1))
        b.advance(frame(2))
        b.submit(order())
        b.advance(frame(3))
        return b.snapshot()

    with ThreadPoolExecutor(6) as pool:
        assert sum(pool.map(create, range(6))) == 1
        snapshots = list(pool.map(retry, range(12)))
    assert all(row == snapshots[0] for row in snapshots)
    assert snapshots[0].positions == (("A", 20),)
    assert len(snapshots[0].orders) == 1 and snapshots[0].fees == 101


def test_stop_races_open_atomically(tmp_path):
    path = tmp_path/"paper"
    b = start(path)
    b.submit(order())
    with ThreadPoolExecutor(2) as pool:
        stop = pool.submit(PaperBroker(path, "paper").halt)
        advance = pool.submit(b.advance, frame(3))
        stop.result()
        try:
            advance.result()
        except Conflict:
            pass
    snapshot = b.snapshot()
    assert snapshot.stopped
    assert len(snapshot.updates) == 2
    if len(snapshot.frames) == 3:
        assert snapshot.updates[-1].status == "filled" and snapshot.cash == 97_899
    else:
        assert snapshot.updates[-1].reason == "halted" and snapshot.cash == 100_000


@pytest.mark.parametrize("committed", [False, True])
def test_process_loss_before_or_after_commit(tmp_path, committed):
    path = tmp_path/"paper"
    start(path)
    worker = """
import os, sys
from qfe_infra.paper import broker
from qfe_infra.paper.contract import Order
b = broker.PaperBroker(sys.argv[1], 'paper')
save = broker._save
def interrupt(*args):
    save(*args)
    os._exit(82)
if sys.argv[2] == "False":
    broker._save = interrupt
b.submit(Order(client_id="buy", frame_seq=2, symbol="A", signed=20))
os._exit(83)
"""
    process = subprocess.run([sys.executable, "-c", worker, path, str(committed)])
    assert process.returncode == (83 if committed else 82)
    b = PaperBroker(path, "paper")
    assert b.lookup("buy") == (order() if committed else None)
    if not committed:
        b.submit(order())
    b.advance(frame(3))
    assert len(b.snapshot().orders) == 1 and b.snapshot().fees == 101


@pytest.mark.parametrize("sql", [
    "UPDATE events SET command='changed' WHERE seq=2", "DELETE FROM events WHERE seq=3",
    "UPDATE account SET data='{}'"])
def test_detect_broken_local_history(tmp_path, sql):
    path = tmp_path/"paper"
    start(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(sql)
    with pytest.raises(Conflict):
        PaperBroker(path, "paper")


def test_independent_phase15_replay(tmp_path):
    sessions = synthetic(seed=2201, periods=24)
    broker = PaperBroker(tmp_path/"broker", "paper", create=True)
    commands = []
    for i, day in enumerate(sessions):
        for kind, prices, hour in (("open", day.opens, 14), ("close", day.closes, 21)):
            snapshot = Frame(seq=2*i+1+int(kind == "close"), kind=kind,
                             at=datetime.combine(day.day, datetime.min.time(), tzinfo=timezone.utc).replace(hour=hour),
                             prices=tuple((symbol, int(p*100)) for symbol, p in sorted(prices.items())))
            broker.advance(snapshot)
        if i % 3 == 0:
            signed = 84 if i % 6 == 0 else -84
            oid = f"trade_{i}"
            broker.submit(order(oid, 2*i+2, "A", signed))
            commands.append(OrderEvent(oid, "paper", "A", pd.Timestamp(day.day, tz="UTC"),
                                       "MKT", abs(signed), "BUY" if signed > 0 else "SELL"))
    expected = replay_equities(sessions, commands, capital=100_000, policy=FEES)
    snapshot = broker.snapshot()
    assert snapshot.cash == int(expected[-1].balance.cash*100)
    assert [(u.signed, u.price, u.fee) for u in snapshot.updates if u.status == "filled"] == [
        (f.signed, int(f.price*100), int(f.fee*100)) for day in expected for f in day.fills]
