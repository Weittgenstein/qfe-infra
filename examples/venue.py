"""Hand-check an order queue, a race to cancel and the trader's delayed book."""
import argparse
from dataclasses import asdict
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.microstructure.venue import Cancel, Latency, Limit, Send, Timer, simulate


def study():
    latency = dict(first=Latency(2, 1, 1), second=Latency(2, 3, 5), seller=Latency(1, 2, 2))
    orders = [
        Send(0, "first", Limit(1, "bid", 100, 5)),
        Send(0, "second", Limit(2, "bid", 100, 4)),
        Send(4, "seller", Limit(3, "ask", 99, 7, True)),
        Send(6, "second", Cancel(2)),
        Send(6, "seller", Limit(4, "ask", 99, 1, True)),
        Send(8, "seller", Limit(5, "ask", 99, 1, True)),
    ]
    timers = [Timer(t, "second", lambda view: ()) for t in range(14)]
    session = simulate(latency, orders, timers=timers, fee=1, mark=101)
    if ([(f.exchange_ns, f.maker, f.qty) for f in session.fills] != [(5, 1, 5), (5, 2, 2), (7, 2, 1)]
            or session.accounts["second"] != dict(cash=-303, position=3, fees=3, equity=0)
            or session.observations[8].book.bids != ((100, 2),)
            or session.observations[8].position != 0):
        raise ArithmeticError("Reference queue or account mismatch")
    return dict(kind="synthetic FIFO", mark=101, fee_per_lot=1, accounts=session.accounts,
                latency_ns={k: asdict(v) for k, v in latency.items()}), session.tables()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/venue"))
    args = parser.parse_args()
    print((save_tables(args.output_dir, *study())/"summary.json").resolve())


if __name__ == "__main__":
    main()
