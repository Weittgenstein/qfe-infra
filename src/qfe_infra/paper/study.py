"""Three-way offline reconciliation of a fixed, unlevered equity rule."""
from collections import defaultdict
import csv
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

from .. import Backtest, BacktestConfig
from ..comparison.audit import reconcile
from ..experiments.archive import canonical, checksum, revision
from ..strategy import Strategy
from ..universe import MarketPanel
from ..universe.historical import djia_sample
from .account import Account
from .market import dollars, ticks
from .reference import ReferenceDay, reference
from .securities import with_history

TOLERANCE_USD = 1e-8


class _BuyWhenEligible(Strategy):
    """The daily engine makes its own decisions from the visible close."""
    def calculate_signals(self, event):
        for symbol in self.symbol_list:
            if (not self.positions[symbol] and symbol not in self.pending_symbols
                    and not self.bars.close_blocker(symbol, "BUY")):
                self.emit_signal(symbol, "LONG")


def _daily(path, panel, changes, quantity):
    config = BacktestConfig(path, panel.symbols, alignment="union", sessions=tuple(panel.sessions),
                            universe_changes=changes, base_quantity=quantity,
                            minimum_commission=1.01, commission_per_share=.02)
    result = Backtest(config, strategy=_BuyWhenEligible).simulate_trading()
    ledger = reconcile(result, panel)
    if not ledger.index.equals(panel.sessions):
        raise ValueError("Daily calendar mismatch")
    return result, ledger


def _journal(entries):
    """Compare the complete economic history, excluding only random grant identities."""
    fingerprint = sha256()
    for entry in entries:
        row = entry.receipt.state.model_dump(mode="json")
        if row["mandate"]:
            del row["mandate"]["key"]
        effects = [n.model_dump() for n in entry.receipt.notices]
        fingerprint.update((canonical([entry.kind, row, effects])+"\n").encode())
    return fingerprint.hexdigest()


def _paper(path, folder, panel, history, quantity, reconnect):
    account = Account.create(folder, "study", clock="replay")
    source = ticks(path)
    if history is not None:
        source = with_history(source, history)
    rows = []
    actions = []
    permit = None
    restarts = retries = 0
    for tick in source:
        receipt = account.advance(tick)
        if tick.kind == "open":
            actions.extend((tick.day, action) for action in tick.actions)
            dividends = dollars(sum(n.cash for n in receipt.notices if n.kind == "dividend"))
            fills = tuple((n.symbol, n.signed, dollars(n.price), dollars(n.fee))
                          for n in receipt.notices if n.kind in ("filled", "partial"))
            if permit is not None:
                account.revoke(permit)
                permit = None
            continue
        b = receipt.state.balance
        if b.nav is None:
            raise ValueError("Cannot reconcile an unpriced account")
        # Session volume is visible at this close only. Membership comes
        # directly from the admitted delivery, independently of the reference.
        volume = panel.history("volume", as_of=tick.day).iloc[-1]
        batch = {s: quantity for s, _ in tick.prices if s not in dict(b.positions)
                 and (tick.members is None or s in tick.members)
                 and s not in tick.suspended and volume[s] > 0}
        if batch:
            permit = account.authorize(f"close-{tick.seq}", expires_at=tick.at+timedelta(days=7),
                                       paper_orders=True, max_orders=len(batch))
            account.submit(permit, tick.seq, batch)
        if reconnect and (batch or tick.seq % 512 == 0):
            account = Account(folder, "study", expected_checksum=account.verify())
            restarts += 1
            if not account.advance(tick).duplicate:
                raise ValueError("Redelivered close was treated as new")
            if batch:
                if not account.submit(permit, tick.seq, batch).duplicate:
                    raise ValueError("Order retried twice")
                retries += 1
        rows.append(ReferenceDay(tick.day, b.positions, dollars(b.cash), dollars(b.fees), dollars(b.nav),
                                 dividends, fills, tuple(sorted(batch.items()))))
    final = account.stop().state
    entries = account.history()
    if not final.stopped or final.working:
        raise ValueError("Unconfirmed stop")
    return tuple(rows), actions, dict(entries=len(entries), checksum=entries[-1].checksum,
                                      economics_sha256=_journal(entries), restarts=restarts, retries=retries)


def _compare(expected, paper, actions, daily, ledger, symbols, destination):
    actual_actions = {(r.datetime.date(), r.symbol): r for r in daily.corporate_actions.itertuples()}
    if len(actual_actions) != len(actions):
        raise ValueError("Corporate action count mismatch")
    for day, a in actions:
        r = actual_actions[day, a.symbol]
        if (r.div_cash != dollars(a.dividend)
                or r.split_factor.as_integer_ratio() != (a.numerator, a.denominator)):
            raise ValueError(f"Corporate action terms mismatch at {day}")
    fills, orders = defaultdict(list), defaultdict(list)
    for order in daily.orders.itertuples():
        if order.direction != "BUY" or order.status not in ("FILLED", "CANCELLED"):
            raise ValueError("Unexpected daily order")
        orders[order.datetime.date()].append((order.symbol, order.quantity))
    for fill in daily.fills.itertuples():
        fills[fill.timeindex.date()].append((fill.symbol, fill.quantity, fill.fill_price, fill.commission))

    maxima = dict(cash=0., fees=0., nav=0., dividends=0., price=0., commission=0.)
    def check(field, actual, target, day):
        error = abs(float(actual)-float(target))
        if not isfinite(error) or error > TOLERANCE_USD:
            raise ValueError(f"Backtest {field} mismatch at {day}")
        maxima[field] = max(maxima[field], error)

    with destination.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["day", "positions", "orders", "fills", "dividends", "cash", "fees", "nav",
                         "paper_cash", "paper_fees", "paper_nav", "daily_cash", "daily_fees", "daily_nav"])
        for ref, actual, date in zip(expected, paper, ledger.index, strict=True):
            day = date.date()
            if ref != actual or ref.day != day:
                raise ValueError(f"Exact paper or calendar mismatch at {day}")
            shares = tuple(sorted((s, daily.positions.at[date, s]) for s in symbols if daily.positions.at[date, s]))
            if shares != ref.positions or tuple(sorted(orders[day])) != ref.orders:
                raise ValueError(f"Backtest shares or orders mismatch at {day}")
            for trade, truth in zip(sorted(fills[day]), ref.fills, strict=True):
                if trade[:2] != truth[:2]:
                    raise ValueError(f"Backtest trade mismatch at {day}")
                check("price", trade[2], truth[2], day)
                check("commission", trade[3], truth[3], day)
            cash, fees, nav = (daily.equity.at[date, k] for k in ("cash", "commission", "total"))
            check("cash", cash, ref.cash, day)
            check("fees", fees, ref.fees, day)
            check("nav", nav, ref.nav, day)
            check("dividends", ledger.at[date, "dividends"], ref.dividends, day)
            writer.writerow([day, canonical(ref.positions), canonical(ref.orders),
                             json.dumps(ref.fills, default=str), ref.dividends, ref.cash, ref.fees, ref.nav,
                             actual.cash, actual.fees, actual.nav, cash, fees, nav])
    return maxima


def compare(snapshot, root, *, quantity=7, history=None):
    """Fresh accounts only. A mismatch aborts the comparison without publishing a pass."""
    path, root = Path(snapshot), Path(root)
    expected = reference(path, quantity=quantity, history=history)
    changes = tuple(history.changes()) if history is not None else None
    panel = MarketPanel.from_snapshot(path, changes=changes)
    daily, ledger = _daily(path, panel, changes, quantity)
    clean, actions, straight = _paper(path, root/"clean", panel, history, quantity, False)
    recovered, repeated, restart = _paper(path, root/"restart", panel, history, quantity, True)
    if clean != recovered or actions != repeated or straight["economics_sha256"] != restart["economics_sha256"]:
        raise ValueError("Restart changed the paper ledger")
    errors = _compare(expected, recovered, actions, daily, ledger, panel.symbols, root/"ledger.csv")
    end = expected[-1]
    return dict(sessions=len(expected), rows=len(expected)*len(panel.symbols), symbols=list(panel.symbols),
                start=str(expected[0].day), end=str(end.day), actions=len(actions),
                fills=len(daily.fills), orders=len(daily.orders), quantity=quantity,
                cash=str(end.cash), fees=str(end.fees), positions=dict(end.positions), nav=str(end.nav),
                dividends=str(sum((r.dividends for r in expected), Decimal(0))),
                clean=straight, recovered=restart, exact_paper_match=True, max_error_usd=errors,
                sources=dict(panel.metadata["sources"]), ledger_sha256=checksum(root/"ledger.csv"),
                history_sha256=history.enrich(panel).metadata["security_history"] if history else None)


def study(snapshot, output, *, include_djia=False, quantity=7):
    path, parent = Path(snapshot), Path(output)
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="integrity-", dir=parent))
    manifest = checksum(path/"manifest.json")
    cases = {"fixed": compare(path, root/"fixed", quantity=quantity)}
    if include_djia:
        cases["dated"] = compare(path, root/"dated", quantity=quantity, history=djia_sample())
    if checksum(path/"manifest.json") != manifest:
        raise ValueError("Snapshot changed during study")
    report = dict(version="integrity.v1", manifest_sha256=manifest, revision=revision(),
                  tolerance_usd=TOLERANCE_USD, cases=cases,
                  scope="Offline accounting exercise. Selected symbols, simulated delivery and fills.")
    out = root/"comparison.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return out
