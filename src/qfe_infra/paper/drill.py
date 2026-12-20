"""Phase 28. Offline, isolated account supervisor and database-loss rehearsal."""
from datetime import timedelta
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .account import Account
from .feed import synthetic_stream
from .ledger import require
from .market import CENT, Tick, USD, ticks
from .recovery import backup_account, restore_account


def replay_ticks(snapshot, sessions):
    """A v2 raw archive or the synthetic weekday tape with simulated reception times."""
    if snapshot is not None:
        yield from islice(ticks(snapshot), 2*sessions)
        return
    for event in synthetic_stream(periods=sessions):
        f = event.frame
        yield Tick(seq=f.seq, kind=f.kind, at=f.at, received_at=event.received_at,
                   prices=tuple((s, value*CENT) for s, value in f.prices), capacity=f.capacity)


def run_due(account, through):
    """Offline timer driver. Never run a synthetic callback beyond the observed clock."""
    schedule = account.status().supervision
    while schedule.next_due <= through:
        schedule = account.supervise(schedule.interval_seconds, as_of=schedule.next_due).state.supervision


def rehearse(snapshot=None):
    """Keep the feed up during a three-session supervisor outage. Fail over with orders working."""
    with TemporaryDirectory() as folder:
        return _drill(Path(folder), snapshot)


def _drill(root, snapshot):
    account = Account.create(root, "drill", clock="replay")
    events = tuple(replay_ticks(snapshot, 8))
    if len(events) != 16:
        raise ValueError("Expected eight complete daily sessions")
    symbol = next(iter(dict(events[0].prices)))
    if any(symbol not in dict(t.prices) or any(a.symbol == symbol for a in t.actions) for t in events):
        raise ValueError("This drill requires an action-free opening window for its first symbol")
    start = events[0].received_at
    account.supervise(6*3600, as_of=start)
    permit = account.authorize("original", expires_at=start+timedelta(days=7), paper_orders=True)
    for event in events:
        if event.seq == 11:
            account.supervise(6*3600, as_of=event.received_at)
            permit = account.authorize("relief", expires_at=event.received_at+timedelta(days=7),
                                       paper_orders=True)
        elif not 5 <= event.seq <= 10:
            run_due(account, event.received_at)
        receipt = account.advance(event)
        if event.seq == 5:
            require(not receipt.state.mandate and len(receipt.notices) == 1
                    and receipt.notices[0].reason == "supervisor_gap", "outage must fence before fill")
        if event.seq in (2, 4, 12, 14):
            account.submit(permit, event.seq, {symbol: 7 if event.seq == 2 else 1})
        if event.seq == 2:
            permit = account.renew(permit, expires_at=start+timedelta(days=30), paper_orders=True)
        if event.seq == 12:
            archive = root/"copy"
            anchor = account.verify()
            require(backup_account(root, "drill", archive) == anchor, "backup anchor")
            # Quarantine this disposable simulator only. Restore into the original, empty slot.
            account.path.rename(root/"failed")
            recovery = restore_account(root, "drill", archive, expected_checksum=anchor,
                                       as_of=event.received_at)
            account = Account(root, "drill", expected_checksum=recovery["checksum"])
            require(recovery["revoked"] and recovery["cancelled"] == 1, "restore fence")
            require(account.advance(event).duplicate, "restore cursor")
            permit = account.authorize("restored", expires_at=event.received_at+timedelta(days=7),
                                       paper_orders=True)
    final = account.stop().state
    journal = account.history()
    b = final.balance
    fees = 202*CENT
    cash = 100_000*USD-7*dict(events[2].prices)[symbol]-dict(events[14].prices)[symbol]-fees
    require((b.cash, b.fees, b.positions, b.nav) ==
            (cash, fees, ((symbol, 8),), cash+8*dict(events[-1].prices)[symbol]), "independent marks")
    reasons = [n.reason or n.kind for row in journal for n in row.receipt.notices]
    require(reasons == ["filled", "supervisor_gap", "revoked", "filled"], "notice sequence")
    return dict(source="historical" if snapshot else "synthetic", sessions=8, outage_sessions=3,
                missed=final.supervision.missed, breaches=final.supervision.breaches, notices=reasons,
                checks=final.supervision.checks, restored_at=recovery["seq"], entries=len(journal),
                symbol=symbol, shares=8, cash=cash, fees=fees, nav=b.nav, units_per_usd=USD,
                stopped=final.stopped, external_confirmations=0)
