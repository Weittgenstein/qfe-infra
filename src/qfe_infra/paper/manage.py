"""Host CLI for persistent local paper accounts. Amount inputs are decimal USD."""
import argparse
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import sqlite3

from .account import Account
from .feed import _unique
from .market import dollars, read_ticks, ticks, units


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/accounts"))
    p.add_argument("--account", required=True)
    p.add_argument("--expected-checksum", help="Previously confirmed external journal anchor")
    commands = p.add_subparsers(dest="action", required=True)
    for name in ("create", "status", "verify", "advance", "authorize", "renew", "submit", "heartbeat",
                 "supervise", "revoke", "stop", "backup", "restore"):
        cmd = commands.add_parser(name)
        if name in ("backup", "restore"):
            cmd.add_argument("--archive", type=Path, required=True)
        if name == "supervise":
            cmd.add_argument("--interval-seconds", type=int, required=True)
        if name == "create":
            cmd.add_argument("--clock", choices=("wall", "replay"), default="wall")
            cmd.add_argument("--capital", default="100000")
            cmd.add_argument("--max-age", type=int, default=60)
        if name == "advance":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--input", type=Path, help="v2 JSONL stream")
            source.add_argument("--snapshot", type=Path, help="Historical raw USD snapshot")
            history = cmd.add_mutually_exclusive_group()
            history.add_argument("--history", type=Path, help="Dated security facts for unbound input")
            history.add_argument("--djia-sample", action="store_true", help="Three-stock 2022-24 subset only")
            cmd.add_argument("--limit", type=int)
        if name in ("authorize", "renew", "submit", "heartbeat", "supervise", "restore"):
            cmd.add_argument("--as-of", type=datetime.fromisoformat, help="Replay clock only")
        if name in ("authorize", "renew", "submit", "revoke"):
            cmd.add_argument("--task", required=True)
        if name in ("authorize", "renew"):
            cmd.add_argument("--allow-paper-orders", action="store_true", required=True)
            cmd.add_argument("--expires-at", type=datetime.fromisoformat, required=True)
        if name == "authorize":
            cmd.add_argument("--max-orders", type=int, default=64)
            cmd.add_argument("--max-order-usd", default="42000")
        if name in ("submit", "renew", "revoke"):
            cmd.add_argument("--key", required=True, help="Host-issued mandate identity")
        if name == "submit":
            cmd.add_argument("--close-seq", type=int, required=True)
            cmd.add_argument("--changes", required=True, help="JSON object of signed whole shares")
    return p


def _operate(args):
    extra = {}
    if args.action == "restore":
        from .recovery import restore_account
        if not args.expected_checksum:
            raise ValueError("Require an independent latest journal checksum")
        return restore_account(args.root, args.account, args.archive, expected_checksum=args.expected_checksum,
                               as_of=args.as_of)
    if args.action == "create":
        if args.expected_checksum:
            raise ValueError("Cannot anchor a new account")
        account = Account.create(args.root, args.account, capital=units(args.capital),
                                 clock=args.clock, max_age_seconds=args.max_age)
    else:
        account = Account(args.root, args.account, expected_checksum=args.expected_checksum)
    receipt = None
    if args.action == "backup":
        from .recovery import backup_account
        return dict(account=args.account, checksum=backup_account(args.root, args.account, args.archive))
    if args.action == "advance":
        if args.limit is not None and args.limit < 1:
            raise ValueError("Invalid limit")
        source = read_ticks(args.input) if args.input else ticks(args.snapshot)
        if args.history or args.djia_sample:
            from ..datasets.history import SecurityHistory
            from ..universe.historical import djia_sample
            from .securities import with_history
            source = with_history(source, djia_sample() if args.djia_sample else SecurityHistory.read(args.history))
        accepted = duplicates = 0
        for tick in islice(source, args.limit):
            received = account.advance(tick)
            duplicates += int(received.duplicate)
            accepted += int(not received.duplicate)
        extra.update(accepted=accepted, duplicates=duplicates)
    elif args.action == "authorize":
        permit = account.authorize(args.task, expires_at=args.expires_at, as_of=args.as_of,
                                   max_orders=args.max_orders, max_order_atoms=units(args.max_order_usd),
                                   paper_orders=args.allow_paper_orders)
        extra["key"] = permit.key
    elif args.action in ("submit", "renew", "revoke"):
        permit = account.status().mandate
        if permit is None or (permit.task, permit.key) != (args.task, args.key):
            raise PermissionError("Wrong active mandate")
        if args.action == "submit":
            changes = json.loads(args.changes, object_pairs_hook=_unique)
            receipt = account.submit(permit, args.close_seq, changes, as_of=args.as_of)
        elif args.action == "renew":
            extra["key"] = account.renew(permit, expires_at=args.expires_at, as_of=args.as_of,
                                         paper_orders=args.allow_paper_orders).key
        else:
            receipt = account.revoke(permit)
    elif args.action == "supervise":
        receipt = account.supervise(args.interval_seconds, as_of=args.as_of)
    elif args.action == "heartbeat":
        receipt = account.heartbeat(as_of=args.as_of)
    elif args.action == "stop":
        receipt = account.stop()
    if receipt:
        extra.update(duplicate=receipt.duplicate, notices=[n.model_dump() for n in receipt.notices])
    tip = account.history()[-1]
    state = tip.receipt.state
    b = state.balance
    active = state.mandate
    if timer := state.supervision:
        age = (state.watermark-state.last.at).total_seconds() if state.last else None
        extra.update(supervision=timer.model_dump(mode="json"), age_seconds=age,
                     stale=age is None or age > state.max_age_seconds, unpriced=b.nav is None,
                     overdue=timer.late(state.watermark),
                     remaining_orders=active.max_orders-state.used if active else 0,
                     ttl_seconds=(active.expires_at-state.watermark).total_seconds() if active else None)
    return dict(version="paper.v2", account=state.account, clock=state.clock, stopped=state.stopped,
                entries=tip.number, checksum=tip.checksum, seq=state.last.seq if state.last else 0,
                watermark=state.watermark.isoformat() if state.watermark else None,
                task=active.task if active else None, expires_at=active.expires_at.isoformat() if active else None,
                used=state.used, working=[o.model_dump() for o in state.working],
                positions=dict(b.positions), fees_usd=str(dollars(b.fees)), cash_usd=str(dollars(b.cash)),
                nav_usd=None if b.nav is None else str(dollars(b.nav)), **extra)


def main():
    args = _parser().parse_args()
    try:
        print(json.dumps(_operate(args), allow_nan=False))
    except (ValueError, OSError, ArithmeticError, sqlite3.Error, RecursionError):
        print(json.dumps({"error": "paper_account_unavailable"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
