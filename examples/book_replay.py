"""Replay a normalized JSONL stream, or compare three independent synthetic book feeds."""
import argparse
from collections import Counter
from dataclasses import asdict, fields
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.microstructure.book import Entry, Message, Trade
from qfe_infra.microstructure.flow import Observation, features


def fixture(depth):
    """Equivalent hand-recorded tapes. An L3 execution combines print and depletion."""
    def event(seq, kind, **values):
        return Message(seq, seq*100, seq*100+12, kind, **values)

    def image(seq, kind, *rows):
        return event(seq, kind, entries=tuple(Entry(*row) for row in rows))

    if depth == "L3":
        b, c, d = ("bid", 100, 5, 1), ("bid", 100, 2, 2), ("bid", 99, 8, 3)
        a, far, top = ("ask", 102, 6, 4), ("ask", 103, 7, 5), ("bid", 101, 3, 6)
        start = image(1, "snapshot", b, ("bid", 100, 4, 2), d, a, far)
        changes = [event(3, "cancel", order_id=2, qty=2),
                   event(4, "add", order_id=6, side="bid", price=101, qty=3),
                   event(5, "execute", order_id=4, qty=6),
                   image(6, "check", top, b, c, d, far)]
        expected = (top, b, c, d, far)
        recovery = (("bid", 98, 2, 7), ("ask", 100, 1, 8))
    else:
        quote = ("ask", 102, 6)
        extra = (("bid", 99, 8), ("ask", 103, 7)) if depth == "L2" else ()
        start = image(1, "snapshot", ("bid", 100, 9), quote, *extra)
        top = ("bid", 101, 3)
        expected = (top, ("ask", 103, 7))
        if depth == "L2":
            expected += (("bid", 100, 7), ("bid", 99, 8))
            changes = [event(3, "level", side="bid", price=100, qty=7),
                       event(4, "level", side="bid", price=101, qty=3),
                       event(5, "trade", side="bid", price=102, qty=6),
                       event(6, "level", side="ask", price=102, qty=0)]
        else:
            changes = [image(3, "quote", ("bid", 100, 7), quote),
                       image(4, "quote", top, quote),
                       event(5, "trade", side="bid", price=102, qty=6),
                       image(6, "quote", *expected)]
        recovery = (("bid", 98, 2), ("ask", 100, 1))
    return [start, event(2, "trade", price=102, qty=2), *changes,
            image(7, "check", *expected), event(9, "trade", price=102, qty=2),
            Message(8, 800, 915, "trade", price=102, qty=1),
            event(10, "trade", price=99, qty=5), image(10, "snapshot", *recovery),
            event(11, "trade", price=99, qty=4), image(12, "check", *recovery)]


def load(path, cutoff):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Expected a message object")
            if cutoff is not None and row["receive_ns"] > cutoff:
                break
            entries = row.pop("entries", [])
            if not isinstance(entries, list):
                raise ValueError("Expected an array of entries")
            yield Message(**row, entries=tuple(Entry(**e) for e in entries))


def report(messages, depth, window_ns, cutoff):
    messages = iter(messages)
    first = next(messages, None)
    if first is None:
        raise ValueError("No observations through the cutoff")
    key = dict(venue=first.venue, channel=first.channel, instrument=first.instrument)
    rows, signals, trades = [], [], []
    digest = sha256()
    clock_fields = ["row", "seq", "exchange_ns", "receive_ns"]
    signal_fields = [f.name for f in fields(Observation) if f.name != "view"]
    trade_fields = [f.name for f in fields(Trade)] + ["sign", "method", "confidence"]
    for i, obs in enumerate(features(chain([first], messages), depth, window_ns=window_ns, as_of=cutoff, **key)):
        view = obs.view
        m = view.message
        digest.update((json.dumps(asdict(m), sort_keys=True, separators=(",", ":"))+"\n").encode())
        clocks = dict(row=i, seq=m.seq, exchange_ns=m.exchange_ns, receive_ns=m.receive_ns)
        rows.append(dict(**clocks, kind=m.kind, status=view.status.name, valid=view.valid,
                         bids=json.dumps(view.bids), asks=json.dumps(view.asks),
                         orders=json.dumps([asdict(e) for e in view.orders])))
        if obs.signed_lots is not None:
            signals.append(dict(**clocks, **{field: getattr(obs, field) for field in signal_fields}))
        if view.trade:
            trades.append(dict(**clocks, **asdict(view.trade), sign=obs.sign, method=obs.method,
                               confidence=obs.confidence))
    if not rows:
        raise ValueError("No observations through the cutoff")
    summary = dict(**key, prefix_sha256=digest.hexdigest(), status=dict(Counter(row["status"] for row in rows)),
                   checked=sum(row["kind"] == "check" and row["status"] == "APPLY" for row in rows),
                   synchronized=rows[-1]["valid"], trades=len(trades), lots=sum(t["qty"] for t in trades))
    # Retain integer lots even with missing observations, including above 2**53.
    return summary, dict(book=pd.DataFrame(rows),
                         features=pd.DataFrame(signals, columns=clock_fields+signal_fields, dtype=object),
                         trades=pd.DataFrame(trades, columns=clock_fields+trade_fields, dtype=object))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--depth", choices=["L1", "L2", "L3"])
    parser.add_argument("--as-of", type=int)
    parser.add_argument("--window-ns", type=int, default=1_000_000_000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/book_replay"))
    args = parser.parse_args()
    if args.input and not args.depth:
        parser.error("--input requires --depth")
    summary = dict(source="normalized JSONL" if args.input else "synthetic",
                   as_of=args.as_of, window_ns=args.window_ns, streams={})
    tables = {}
    try:
        for depth in [args.depth] if args.depth else ["L1", "L2", "L3"]:
            stream = load(args.input, args.as_of) if args.input else fixture(depth)
            meta, data = report(stream, depth, args.window_ns, args.as_of)
            summary["streams"][depth] = meta
            tables.update({depth+"_"+name: table.set_index("row") for name, table in data.items()})
        output = save_tables(args.output_dir, summary, tables)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print((output/"summary.json").resolve())


if __name__ == "__main__":
    main()
