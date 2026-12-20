"""Independent effect and authorization checks for a stopped paper.v2 account."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3

from pydantic import TypeAdapter

from .experiments.archive import canonical, digest
from .lab.contract import Digest
from .paper.account import _replay, _tip
from .paper.contract import AccountId, Conflict
from .paper.market import CENT
from .paper.settlement import Notice, Ticket


def require(condition, reason):
    if not condition:
        raise Conflict(f"Mandate audit failed: {reason}")


def _fee(shares):
    return max(101, 2*abs(shares))*CENT


def _within_limits(positions, prices, nav):
    values = [q*prices[s] for s, q in positions.items() if q]
    return sum(values) <= 48*nav//100 and max(values, default=0) <= 42*nav//100


class _Book:
    """Derive expected notices directly from prior shares, market terms and tickets."""

    def __init__(self, capital):
        self.cash, self.fees = capital, 0
        self.positions, self.exits, self.prices = {}, {}, {}
        self.effects = []

    @property
    def nav(self):
        if self.positions.keys() <= self.prices.keys():
            return self.cash+sum(q*self.prices[s] for s, q in self.positions.items())
        return None

    def post(self, kind, symbol, **terms):
        effect = Notice(kind=kind, symbol=symbol, **terms)
        self.effects.append(effect)
        self.cash += effect.cash
        self.fees += effect.fee
        qty = self.positions.get(symbol, 0)+effect.signed
        require(qty >= 0 and self.cash >= 0, "unfunded effect")
        if qty:
            self.positions[symbol] = qty
        else:
            self.positions.pop(symbol, None)
        if kind == "exit":
            self.exits[symbol] = effect.price

    def batch(self, prior, changes):
        close, permit = prior.last, prior.mandate
        require(0 < len(changes) <= 256 and prior.used+len(changes) <= permit.max_orders
                and self.nav is not None and not prior.working, "closing order budget")
        orders = tuple(Ticket(symbol=s, signed=q, client_id=digest([prior.account, close.seq, s]))
                       for s, q in changes)
        require(len({o.symbol for o in orders}) == len(orders)
                and changes == sorted(changes, key=lambda pair: (pair[1] > 0, pair[0])), "batch identity")
        cash = self.cash
        stress = self.positions.copy()
        for order in orders:
            s, q = order.symbol, order.signed
            require(s in self.prices and s not in close.suspended
                    and self.positions.get(s, 0)+q >= 0, "closing instrument or shares")
            value = q*self.prices[s]
            require(abs(value) <= permit.max_order_atoms, "closing notional")
            cash -= max(0, value+_fee(q))
            if q > 0:
                require(prior.members is None or s in prior.members, "closing membership")
                stress[s] = stress.get(s, 0)+q
                require(_within_limits(stress, self.prices, self.nav), "closing exposure")
        require(cash >= 0, "closing reservation")
        return orders

    def market(self, tick, working, mandate):
        self.prices = dict(tick.prices)
        require(not self.exits.keys() & (self.prices.keys() | {a.symbol for a in tick.actions}),
                "post-exit market data")
        splits = set()
        for action in tick.actions:
            s = action.symbol
            held = self.positions.get(s, 0)
            if held and action.dividend:
                self.post("dividend", s, price=action.dividend, cash=held*action.dividend)
            if action.numerator != action.denominator:
                splits.add(s)
                quantity, remainder = divmod(held*action.numerator, action.denominator)
                require(not remainder, "fractional split")
                if held:
                    self.post("split", s, signed=quantity-held)
        for s, price in tick.exits:
            if s in self.exits and price == self.exits[s]:
                continue
            require(self.exits.get(s) is None, "changed exit proceeds")
            qty = self.positions.get(s, 0) if price is not None else 0
            self.post("exit", s, signed=-qty, price=price, cash=qty*(price or 0))
        for order in working:
            require(tick.kind == "open" and mandate is not None, "unauthorized execution")
            self.match(tick, order, mandate.max_order_atoms, splits)

    def match(self, tick, order, cap, splits):
        s, q, key = order.symbol, order.signed, order.client_id
        price = self.prices.get(s, 0)
        size = min(abs(q), dict(tick.capacity).get(s, abs(q)))
        signed = size if q > 0 else -size
        fee = _fee(signed) if size else 0
        net = -signed*price-fee
        after = self.positions.copy()
        after[s] = after.get(s, 0)+signed
        # The first failed precondition determines the order's terminal notice.
        checks = (
            (s in self.exits, "delisted"), (s in splits, "split"),
            (s in tick.suspended, "suspended"), (not price, "missing_price"),
            (q > 0 and tick.members is not None and s not in tick.members, "not_member"),
            (q > 0 and self.nav is None, "unpriced_holdings"), (not size, "capacity"),
            (after[s] < 0, "shares_limit"), (self.cash+net < 0, "cash_limit"),
            (size*price > cap, "notional_limit"))
        reason = next((label for failed, label in checks if failed), None)
        if not reason and q > 0 and not _within_limits(after, self.prices, self.nav-fee):
            reason = "exposure_limit"
        if not reason:
            self.post("filled" if signed == q else "partial", s, client_id=key, price=price,
                      signed=signed, cash=net, fee=fee)
            if signed != q:
                reason = "capacity"
        if reason:
            self.post("cancelled", s, client_id=key, reason=reason)

    def check(self, receipt):
        b = receipt.state.balance
        require(tuple(self.effects) == receipt.notices, "individual settlement notices")
        require((self.cash, self.fees, self.nav) == (b.cash, b.fees, b.nav)
                and self.positions == dict(b.positions) and self.exits == dict(b.exits)
                and self.prices == dict(b.marks), "account balances or marks")
        self.effects.clear()


def _check_command(prior, entry, key, data, issued, book):
    state, kind = entry.receipt.state, entry.kind
    now = state.watermark
    require(now.utcoffset() == timedelta(0) and now <= datetime.now(timezone.utc)
            and (not prior.watermark or now >= prior.watermark), "mandate clock")
    previous = permit = prior.mandate
    working, used = prior.working, prior.used
    schedule = prior.supervision
    gap = schedule and now >= schedule.next_due+timedelta(seconds=schedule.interval_seconds)
    reason = None
    if permit and now >= permit.expires_at:
        reason = "expired"
    elif permit and gap:
        reason = "supervisor_gap"
    elif kind in ("stop", "revoke"):
        reason = "halted" if kind == "stop" else "revoked"
    if reason:
        for order in working:
            book.post("cancelled", order.symbol, client_id=order.client_id, reason=reason)
        permit, used, working = None, 0, ()

    request, payload = None, {}
    if kind in ("authorize", "renew"):
        new = state.mandate
        require(not prior.stopped and not gap and new and new.account == prior.account
                and new.key not in issued and new.expires_at > now, "mandate issuance")
        issued.add(new.key)
        payload = new.model_dump(mode="json")
        if kind == "renew":
            require(permit and new.expires_at > permit.expires_at
                    and new == permit.model_copy(update=dict(key=new.key, expires_at=new.expires_at)),
                    "changed renewal scope")
            payload = dict(prior=permit.model_dump(mode="json"), mandate=payload)
        else:
            require(permit is None, "overlapping mandates")
        permit = new
    elif kind == "submit":
        close = prior.last
        require(not prior.stopped and permit and close and close.kind == "close"
                and close.received_at <= now <= close.at+timedelta(seconds=prior.max_age_seconds),
                "unauthorized close")
        request = f"submit/{close.seq}"
        working = book.batch(prior, data["changes"])
        used += len(working)
        payload = dict(mandate=permit.model_dump(mode="json"), close_seq=close.seq,
                       changes=[(o.symbol, o.signed) for o in working])
        if entry.decision_sha256 is not None:
            payload["decision_sha256"] = entry.decision_sha256
    elif kind == "tick":
        tick = state.last
        require(tick.seq == (prior.last.seq+1 if prior.last else 1)
                and tick.received_at <= now <= tick.at+timedelta(seconds=state.max_age_seconds),
                "market clock")
        request, payload = f"tick/{tick.seq}", tick.model_dump(mode="json")
        book.market(tick, working, permit)
        working = ()
    elif kind == "revoke":
        require(previous is not None, "unbound revocation")
        request, payload = "revoke/"+previous.key, previous.model_dump(mode="json")
    elif kind == "supervise":
        payload = dict(interval_seconds=state.supervision.interval_seconds)
    elif kind == "stop":
        request = "stop"
    else:
        require(kind == "heartbeat", "unexpected command")
    require(key == request and canonical(data) == canonical(payload), "request binding")
    require(state.mandate == permit and state.used == used and state.working == working
            and state.stopped == (prior.stopped or kind == "stop"), "mandate or ticket continuity")


def _audit(rows, tip, account, anchor):
    require(tip[1] == anchor, "expected terminal checksum")
    counts, notices, reasons = Counter(), Counter(), Counter()
    prior, issued, orders, dividends, proceeds = None, set(), 0, 0, 0
    ledger = ""
    # Account's native replay checks the chain, transition and each serialized receipt.
    for entry, row in zip(_replay(rows, tip, account, anchor), rows, strict=True):
        receipt, kind = entry.receipt, entry.kind
        state = receipt.state
        counts[kind] += 1
        data = json.loads(row[4])
        if prior is None:
            capital = data["capital"]
            origin = dict(account=account, clock=state.clock, age=state.max_age_seconds, capital=capital)
            require(kind == "create" and row[2] == "paper.v2" and capital > 0
                    and canonical(data) == canonical(origin), "opening capital")
            book = _Book(capital)
        else:
            _check_command(prior, entry, row[2], data, issued, book)
        book.check(receipt)
        if kind == "submit":
            orders += len(state.working)
        for event in receipt.notices:
            notices[event.kind] += 1
            if event.reason:
                reasons[event.reason] += 1
            if event.kind == "dividend":
                dividends += event.cash
            if event.kind == "exit":
                proceeds += event.cash
        # Compare economics across reconnects without exposing task credentials.
        if kind in ("create", "tick", "submit") or receipt.notices:
            ledger = digest([ledger, kind, data if kind == "tick" else None,
                             [o.model_dump() for o in state.working], [n.model_dump() for n in receipt.notices],
                             state.balance.model_dump()])
        prior = state
    require(prior.stopped and not prior.working and not prior.mandate and prior.used == 0
            and notices["filled"]+notices["cancelled"] == orders, "open mandate or orders")
    require(book.nav is not None, "unpriced terminal holdings")
    return dict(account=account, entries=tip[0], checksum=anchor, ledger_sha256=ledger,
                stopped=True, ticks=counts["tick"], orders=orders, fills=notices["filled"]+notices["partial"],
                cancelled=notices["cancelled"], counts=dict(counts), notices=dict(notices),
                cancellation_reasons=dict(reasons), capital=capital, cash=book.cash, fees=book.fees,
                positions=book.positions, nav=book.nav, dividends=dividends, exit_proceeds=proceeds)


def audit_mandate(root, *, paper_account, expected_checksum: str) -> dict:
    """Verify one exact terminal paper.v2 tip. All money values are integer USD atoms."""
    account = TypeAdapter(AccountId).validate_python(paper_account, strict=True)
    anchor = TypeAdapter(Digest).validate_python(expected_checksum, strict=True)
    path = Path(root).absolute()/(account+".sqlite3")
    require(path.is_file() and not path.is_symlink(), "missing local paper account")
    try:
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN")
            tip = _tip(db)
            rows = db.execute("SELECT * FROM journal ORDER BY number").fetchall()
        return _audit(rows, tip, account, anchor)
    except Conflict:
        raise
    except (ValueError, PermissionError, KeyError, TypeError, ArithmeticError, sqlite3.Error):
        raise Conflict("Malformed mandate journal") from None
