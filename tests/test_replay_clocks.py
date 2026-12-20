"""Controlled contrasts across bars, message recovery and exchange allocation."""

import numpy as np
import pandas as pd
import pytest

from qfe_infra import Backtest, BacktestConfig
from qfe_infra.microstructure.book import Entry, Message, replay
from qfe_infra.microstructure.venue import Latency, Limit, Send, Timer, simulate
from qfe_infra.replay import ReplayBatch
from qfe_infra.ticks import NativeScanner, Status, pack, scan


def _venue(first, size=4):
    # Identical size and price at the same arrival time. Only the queue order changes.
    offers = [Send(1, name, Limit(i, "ask", 101, 3)) for i, name in [(1, "A"), (2, "B")]]
    if first == "B":
        offers.reverse()
    zero = Latency(0, 0, 0)
    return simulate(
        {"A": zero, "B": zero, "buyer": Latency(1, 2, 5)},
        [*offers, Send(2, "buyer", Limit(3, "bid", 101, size, ioc=True))],
        timers=[Timer(t, "buyer", lambda _: ()) for t in (3, 5, 8)],
        mark=101,
    )


def _bar(session):
    prices = [fill.price for fill in session.fills]
    return dict(open=prices[0], high=max(prices), low=min(prices), close=prices[-1],
                volume=sum(fill.qty for fill in session.fills), num_trans=len(prices))


def test_same_bars_and_price_levels_allow_different_fifo_allocations():
    a, b = _venue("A"), _venue("B")
    assert _bar(a) == _bar(b) == dict(open=101, high=101, low=101, close=101, volume=4, num_trans=2)
    levels = [Message(0, 0, 0, "snapshot")]
    for seq, (t, total) in enumerate([(1, 3), (1, 6), (3, 3), (3, 2)], start=1):
        levels.append(Message(seq, t, t, "level", side="ask", price=101, qty=total))
    mbp = list(replay(levels, "L2"))
    assert all(not v.orders and not v.trade for v in mbp)
    for session, queue in ((a, [1, 2]), (b, [2, 1])):
        mbo = list(replay(session.tape, "L3"))
        assert [v.asks for v in mbo] == [v.asks for v in mbp]
        assert [o.order_id for o in mbo[2].orders] == queue
        assert [v.trade.qty for v in mbo if v.trade] == [3, 1]
        assert [f.maker for f in session.fills] == queue
    assert [run.accounts["A"]["position"] for run in (a, b)] == [-3, -1]


def test_exchange_public_feed_and_private_reports_advance_separately():
    run = _venue("A")
    assert [f.exchange_ns for f in run.fills] == [3, 3]
    assert [v.now for v in run.observations] == [3, 5, 8]
    assert [v.book.asks for v in run.observations] == [((101, 6),), ((101, 2),), ((101, 2),)]
    assert [(v.position, v.cash) for v in run.observations] == [(0, 0), (0, 0), (4, -404)]
    assert [len(v.reports) for v in run.observations] == [0, 0, 3]


@pytest.mark.parametrize("native", [False, True])
def test_intraday_bar_next_open_has_no_fifo_capacity(tmp_path, request, native):
    library = request.getfixturevalue("replay_library") if native else None
    # Illustrative conversion only. Use USD 1 per tick and one share per lot.
    dates = pd.date_range("2024-01-02 15:30", periods=2, freq="min", tz="UTC")
    rows = pd.DataFrame([_bar(_venue(name)) for name in ("A", "B")])
    rows.assign(datetime=dates).to_csv(tmp_path / "DEMO.csv", index=False)
    config = BacktestConfig(tmp_path, ("DEMO",), data_format="hft", base_quantity=7,
                            minimum_commission=0, commission_per_share=0)
    batch = ReplayBatch(config, library=library).run(np.array([[[7], [0]]], dtype=np.int64))
    callback = Backtest(config).simulate_trading()
    assert batch.orders().updated_at.tolist() == callback.fills.timeindex.tolist() == [dates[1]]
    assert batch.ledger.positions[0, :, 0].tolist() == callback.positions.DEMO.tolist()[1:] == [0, 7]
    assert batch.ledger.cash[0, 1] == config.initial_capital - 7 * 101
    probe = _venue("A", size=7)
    assert probe.accounts["buyer"]["position"] == 6
    assert any(r.kind == "expired" and r.order_id == 3 for r in probe.responses)


@pytest.mark.parametrize("native", [False, True])
def test_gap_recovery_and_timestamp_ties_have_distinct_contracts(make_config, request, native):
    library = request.getfixturevalue("replay_library") if native else None
    days = pd.date_range("2024-01-01", periods=4, tz="UTC")
    config = make_config(opens=(99, 100, 101, 102), alignment="union", sessions=days,
                         minimum_commission=0, commission_per_share=0)
    path = config.csv_dir / "AAPL.csv"
    pd.read_csv(path).drop(2).to_csv(path, index=False)
    batch = ReplayBatch(config, library=library).run(np.array([[[1], [-1], [0], [0]]], dtype=np.int64))
    assert batch.orders().reason.tolist() == ["", "missing opening bar"]
    assert batch.ledger.nav[0].tolist() == [100000, 100000, 100000, 100002]

    # Seq 8 arrives behind seq 9 at the same receive time. It cannot repair the gap.
    tape = [
        Message(7, 20, 26, "snapshot", entries=(Entry("bid", 100, 4),)),
        Message(9, 24, 29, "level", side="bid", price=100, qty=2),
        Message(8, 22, 29, "level", side="bid", price=100, qty=3),
        Message(10, 25, 30, "level", side="bid", price=100, qty=1),
        Message(10, 26, 31, "snapshot", entries=(Entry("bid", 100, 1),)),
    ]
    headers = pack(m.tick for m in tape)
    states = NativeScanner(library.with_name("libqfe_ticks.so")).scan(headers) if native else scan(headers)
    book = list(replay(tape, "L2"))
    assert states.tolist() == [v.status for v in book] == [
        Status.SNAPSHOT, Status.GAP, Status.STALE, Status.WAIT, Status.SNAPSHOT]
    assert list(replay(tape, "L2", as_of=29)) == book[:3]
    assert all(not v.valid and not v.bids for v in book[1:4])
    assert book[4].valid and book[4].bids == ((100, 1),)

    config = make_config(opens=(99, 100), dates=[days[0], days[0]], data_format="hft")
    with pytest.raises(ValueError, match="duplicate timestamps"):
        ReplayBatch(config, library=library)
