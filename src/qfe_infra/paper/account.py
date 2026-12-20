"""A persistent, single-currency paper account independent of its decision makers.

One local transaction covers each market delivery or host instruction. The
bounded checkpoint supports operation. The ordered commands support replay.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, TypeAdapter

from ..experiments.archive import canonical, digest
from ..lab.contract import Digest
from .broker import _transaction
from .contract import AccountId, Conflict, Message, Positive, Token
from .market import Tick, USD
from .settlement import Balance, Notice, Ticket, commission, exposure_breach, settle


class Mandate(Message):
    """A host-issued identity. Secrets and filesystem access stay outside the model."""
    account: AccountId
    task: Token
    key: Token
    expires_at: AwareDatetime
    max_orders: Positive
    max_order_atoms: Positive


class Supervision(Message):
    """A host timer. A full missed interval fences orders until the next check."""
    interval_seconds: int = Field(gt=0, le=86400)
    next_due: AwareDatetime
    checks: Positive = 1
    missed: int = Field(default=0, ge=0)
    breaches: int = Field(default=0, ge=0)

    def late(self, now):
        return (now-self.next_due) // timedelta(seconds=self.interval_seconds) >= 1


class State(Message):
    account: AccountId
    clock: Literal["replay", "wall"]
    max_age_seconds: int = Field(gt=0, le=3600)
    balance: Balance
    watermark: AwareDatetime | None = None
    last: Tick | None = None
    members: tuple[str, ...] | None = None
    mandate: Mandate | None = None
    used: int = 0
    working: tuple[Ticket, ...] = ()
    stopped: bool = False
    supervision: Supervision | None = None


@dataclass(frozen=True)
class Receipt:
    state: State
    notices: tuple[Notice, ...] = ()
    duplicate: bool = False


@dataclass(frozen=True)
class Entry:
    number: int
    kind: str
    checksum: str
    receipt: Receipt
    decision_sha256: str | None = None


def _time(value):
    if not isinstance(value, datetime) or value.utcoffset() is None or getattr(value, "nanosecond", 0):
        raise ValueError("Expected aware timestamp with at most microsecond precision")
    return value.astimezone(timezone.utc)


def _utc():
    return datetime.now(timezone.utc)


def _clock(state, as_of, tick, emergency):
    current = _utc()
    if state.clock == "wall":
        if as_of is not None:
            raise ValueError("Cannot override wall clock")
        now = current
    elif as_of is not None:
        now = _time(as_of)
    elif tick is not None:
        now = max(state.watermark or tick.received_at, tick.received_at)
    elif state.watermark:
        now = state.watermark
    elif emergency:
        now = current
    else:
        raise ValueError("First replay operation needs a delivery or as_of")
    if emergency and state.watermark:
        return max(state.watermark, now)
    if now > current or state.watermark and now < state.watermark:
        raise Conflict("Future or regressing account clock")
    return now


def _fresh(state, tick, now):
    if tick.received_at > now or (now-tick.at).total_seconds() > state.max_age_seconds:
        raise Conflict("Future receipt or stale quote")


def _admit(state, tick, now):
    _fresh(state, tick, now)
    prior = state.last
    if tick.seq != (prior.seq+1 if prior else 1) or tick.kind != ("open" if tick.seq % 2 else "close"):
        raise Conflict("Noncontiguous market stream")
    if prior and (tick.at <= prior.at or tick.received_at < prior.received_at
                  or (prior.day == tick.day) != (tick.kind == "close")):
        raise Conflict("Inconsistent session or receipt order")
    if tick.kind == "close" and state.working:
        raise Conflict("Unsettled opening")


def _risk(state, tickets):
    balance = state.balance
    mandate = state.mandate
    if not tickets or state.used+len(tickets) > mandate.max_orders:
        raise PermissionError("Order budget")
    prices, positions = dict(balance.marks), dict(balance.positions)
    nav = balance.nav
    if nav is None:
        raise Conflict("Unpriced holdings")
    reserved = 0
    for order in tickets:
        symbol, delta = order.symbol, order.signed
        if symbol not in prices or symbol in state.last.suspended:
            raise Conflict("No tradable closing quote")
        if delta > 0 and state.members is not None and symbol not in state.members:
            raise PermissionError("Outside the authorized universe")
        value = delta*prices[symbol]
        if abs(value) > mandate.max_order_atoms:
            raise PermissionError("Order notional limit")
        reserved += max(0, value+commission(delta))
        positions[symbol] = positions.get(symbol, 0)+delta
        if positions[symbol] < 0 or reserved > balance.cash:
            raise Conflict("Unfunded order")
    # Sells may reduce an existing breach. A buy must also be safe without
    # any proceeds or exposure relief from other, possibly cancelled, sells.
    if any(o.signed > 0 for o in tickets):
        exposure = {s: q*prices[s] for s, q in balance.positions}
        for order in tickets:
            if order.signed > 0:
                exposure[order.symbol] = exposure.get(order.symbol, 0)+order.signed*prices[order.symbol]
        if exposure_breach(exposure.values(), nav):
            raise PermissionError("Closing exposure limit")


def _cancel(state, reason):
    notices = tuple(Notice(kind="cancelled", symbol=o.symbol, client_id=o.client_id, reason=reason)
                    for o in state.working)
    return state.model_copy(update=dict(mandate=None, working=(), used=0)), notices


def _check_deltas(before, after, notices):
    shares = Counter(dict(before.positions))
    for notice in notices:
        shares[notice.symbol] += notice.signed
    if (shares != Counter(dict(after.positions))
            or before.cash+sum(n.cash for n in notices) != after.cash
            or before.fees+sum(n.fee for n in notices) != after.fees):
        raise Conflict("Unbalanced settlement")


def _restore(cls, payload):
    return cls.model_validate_json(canonical(payload))


def _schedule(schedule, now, seconds):
    period = timedelta(seconds=seconds)
    if schedule is None:
        return Supervision(interval_seconds=seconds, next_due=now+period)
    if seconds != schedule.interval_seconds:
        raise Conflict("Cannot change the supervision period")
    if now < schedule.next_due:
        return schedule
    missed = (now-schedule.next_due)//period
    return Supervision(interval_seconds=seconds, next_due=schedule.next_due+(1+missed)*period,
                       checks=schedule.checks+1, missed=schedule.missed+missed,
                       breaches=schedule.breaches+int(missed > 0))


def _transition(prior, kind, now, data):
    """Deterministic transition used for both admission and complete replay."""
    if prior is None:
        if kind != "create" or now is not None:
            raise Conflict("Missing account origin")
        return Receipt(State(account=data["account"], clock=data["clock"], max_age_seconds=data["age"],
                             balance=Balance(cash=data["capital"])))
    if now is None or prior.watermark and now < prior.watermark:
        raise Conflict("Regressing account history")
    state = prior.model_copy(update=dict(watermark=now))
    notices = ()
    if state.mandate and now >= state.mandate.expires_at:
        state, notices = _cancel(state, "expired")
    gap = state.supervision and state.supervision.late(now)
    if gap and state.mandate:
        state, notices = _cancel(state, "supervisor_gap")
    if kind == "tick":
        tick = _restore(Tick, data)
        _admit(state, tick, now)
        cap = state.mandate.max_order_atoms if state.mandate else None
        balance, effects = settle(state.balance, tick, state.working, max_order_atoms=cap)
        _check_deltas(state.balance, balance, effects)
        members = state.members if tick.members is None else tick.members
        state = state.model_copy(update=dict(balance=balance, last=tick, working=(), members=members))
        notices += effects
    elif kind == "authorize":
        permit = _restore(Mandate, data)
        if gap or state.stopped or state.mandate or permit.account != state.account or permit.expires_at <= now:
            raise PermissionError("Cannot issue mandate")
        state = state.model_copy(update=dict(mandate=permit))
    elif kind == "supervise":
        schedule = _schedule(state.supervision, now, data["interval_seconds"])
        state = state.model_copy(update=dict(supervision=schedule))
    elif kind == "renew":
        old = _restore(Mandate, data["prior"])
        new = _restore(Mandate, data["mandate"])
        if (state.stopped or old != state.mandate or new.key == old.key
                or new.expires_at <= old.expires_at
                or new != old.model_copy(update=dict(key=new.key, expires_at=new.expires_at))):
            raise PermissionError("Cannot extend mandate")
        state = state.model_copy(update=dict(mandate=new))
    elif kind == "submit":
        permit = _restore(Mandate, data["mandate"])
        if state.stopped or permit != state.mandate:
            raise PermissionError("Expired or unbound mandate")
        close = state.last
        if not close or close.kind != "close" or data["close_seq"] != close.seq or state.working:
            raise Conflict("Not the current uncommitted close")
        _fresh(state, close, now)
        tickets = tuple(Ticket(client_id=digest([state.account, close.seq, symbol]),
                               symbol=symbol, signed=signed) for symbol, signed in data["changes"])
        if len({order.symbol for order in tickets}) != len(tickets):
            raise Conflict("Repeated symbol")
        _risk(state, tickets)
        state = state.model_copy(update=dict(working=tickets, used=state.used+len(tickets)))
    elif kind == "revoke":
        if prior.mandate != _restore(Mandate, data):
            raise PermissionError("Wrong mandate")
        if state.mandate:
            state, notices = _cancel(state, "revoked")
    elif kind == "stop":
        if state.mandate:
            state, notices = _cancel(state, "halted")
        state = state.model_copy(update=dict(stopped=True))
    elif kind != "heartbeat":
        raise Conflict("Unknown account operation")
    return Receipt(state, notices)


def _encoded(number, previous, kind, key, now, data, receipt):
    stamp = now.isoformat() if now is not None else None
    # Preserve every pre-supervision v2 journal checksum.
    exclude = {"supervision"} if receipt.state.supervision is None else set()
    raw = canonical(receipt.state.model_dump(mode="json", exclude=exclude))
    effects = [n.model_dump(mode="json") for n in receipt.notices]
    row = (number, kind, key, stamp, canonical(data), canonical(effects), digest(raw))
    return raw, (*row, digest([previous, *row]))


def _record(db, number, previous, kind, key, now, data, receipt):
    raw, row = _encoded(number, previous, kind, key, now, data, receipt)
    db.execute("INSERT INTO journal VALUES(?,?,?,?,?,?,?,?)", row)
    db.execute("INSERT OR REPLACE INTO head VALUES(1,?,?,?)", (number, row[-1], raw))
    return row[-1]


def _tip(db):
    row = db.execute("""SELECT h.number,h.checksum,h.state,j.result FROM head h JOIN journal j
                        ON h.number=j.number AND h.checksum=j.checksum
                        WHERE h.number=(SELECT max(number) FROM journal)""").fetchone()
    if row is None or digest(row[2]) != row[3]:
        raise Conflict("Invalid checkpoint")
    return row[0], row[1], State.model_validate_json(row[2])


def _replay(rows, tip, account, anchor):
    if anchor is not None and not any(row[-1] == anchor for row in rows):
        raise Conflict("Missing previously confirmed account history")
    state = None
    previous = ""
    for i, row in enumerate(rows, 1):
        _, kind, key, stamp, payload, *_ = row
        now = datetime.fromisoformat(stamp) if stamp else None
        data = json.loads(payload)
        receipt = _transition(state, kind, now, data)
        if row != _encoded(i, previous, kind, key, now, data, receipt)[1]:
            raise Conflict("Account history mismatch")
        state, previous = receipt.state, row[-1]
        evidence = data.get("decision_sha256")
        if evidence is not None:
            TypeAdapter(Digest).validate_python(evidence, strict=True)
        yield Entry(i, kind, previous, receipt, evidence)
    if (len(rows), previous, state) != tip or state.account != account:
        raise Conflict("Account identity or checkpoint mismatch")


class Account:
    """Trusted host API. One short SQLite transaction per operation, no remote route."""

    @classmethod
    def create(cls, root, account, *, capital=100_000*USD, clock="wall", max_age_seconds=60):
        account = TypeAdapter(AccountId).validate_python(account, strict=True)
        data = dict(account=account, clock=clock, age=max_age_seconds, capital=capital)
        receipt = _transition(None, "create", None, data)
        if capital <= 0:
            raise ValueError("Expected positive opening capital")
        folder = Path(root).absolute()
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with TemporaryDirectory(dir=folder) as directory:
            temp = Path(directory)/"account"
            temp.touch(mode=0o600)
            with _transaction(temp, write=True) as db:
                db.execute("""CREATE TABLE journal(number INTEGER PRIMARY KEY, kind TEXT NOT NULL,
                              request TEXT UNIQUE, stamp TEXT, payload TEXT NOT NULL, notices TEXT NOT NULL,
                              result TEXT NOT NULL, checksum TEXT NOT NULL) STRICT""")
                db.execute("""CREATE TABLE head(id INTEGER PRIMARY KEY CHECK(id=1),number INTEGER NOT NULL,
                              checksum TEXT NOT NULL,state TEXT NOT NULL) STRICT""")
                _record(db, 1, "", "create", "paper.v2", None, data, receipt)
            try:
                (folder/(account+".sqlite3")).hardlink_to(temp)
            except FileExistsError:
                raise Conflict("Paper account already exists") from None
        return cls(folder, account)

    def __init__(self, root, account, *, expected_checksum=None):
        self.account = TypeAdapter(AccountId).validate_python(account, strict=True)
        self.path = Path(root).absolute()/(account+".sqlite3")
        self._verified = expected_checksum
        self.verify()

    def history(self):
        """Read a stable journal and validate every effect against the checkpoint."""
        with _transaction(self.path, write=False) as db:
            tip = _tip(db)
            rows = db.execute("SELECT * FROM journal ORDER BY number").fetchall()
        entries = tuple(_replay(rows, tip, self.account, self._verified))
        self._verified = entries[-1].checksum
        return entries

    def verify(self):
        return self.history()[-1].checksum

    def _read(self, db):
        number, link, state = _tip(db)
        if state.account != self.account:
            raise Conflict("Account identity mismatch")
        if link != self._verified:
            # An independent worker advanced this account. Check its effects
            # in the same transaction before using them to authorize anything.
            rows = db.execute("SELECT * FROM journal ORDER BY number").fetchall()
            for _ in _replay(rows, (number, link, state), self.account, self._verified):
                pass
            self._verified = link
        return number, link, state

    def status(self) -> State:
        """Last confirmed state. Use heartbeat to settle expiry without a tick."""
        with _transaction(self.path, write=False) as db:
            return self._read(db)[2]

    def _write(self, kind, data, *, key=None, as_of=None, tick=None, expected_checksum=None):
        failure = None
        with _transaction(self.path, write=True) as db:
            number, link, prior = self._read(db)
            now = _clock(prior, as_of, tick, kind in ("stop", "revoke"))
            found = key and db.execute("SELECT payload FROM journal WHERE request=?", (key,)).fetchone()
            try:
                if expected_checksum is not None and link != expected_checksum:
                    raise Conflict("Account changed since decision")
                if found:
                    if kind == "submit" and (not prior.mandate or now >= prior.mandate.expires_at
                                             or prior.supervision and prior.supervision.late(now)
                                             or prior.mandate != _restore(Mandate, data["mandate"])):
                        raise PermissionError("Expired or unbound mandate")
                    if tick is not None:
                        original = Tick.model_validate_json(found[0])
                        # Redelivery may change receipt time but never market content.
                        if tick.received_at > now or tick.model_copy(update={
                                "received_at": original.received_at}) != original:
                            raise Conflict("Conflicting market delivery")
                    elif canonical(data) != found[0]:
                        raise Conflict("Idempotency key used for a different instruction")
                    if prior.watermark == now:
                        return Receipt(prior, duplicate=True)
                    kind, key, data = "heartbeat", None, {}
                receipt = _transition(prior, kind, now, data)
            except (ValueError, PermissionError, ArithmeticError) as exc:
                # Even a rejected instruction can observe expiry. Never roll
                # the clock or protective cancellation back with that instruction.
                if prior.watermark == now:
                    raise
                failure = exc
                kind, key, data = "heartbeat", None, {}
                receipt = _transition(prior, kind, now, data)
            checksum = _record(db, number+1, link, kind, key, now, data, receipt)
        self._verified = checksum
        if failure:
            raise failure
        if found:
            return Receipt(receipt.state, receipt.notices, duplicate=True)
        return receipt

    def advance(self, tick: Tick, *, as_of=None) -> Receipt:
        event = Tick.model_validate(tick)
        return self._write("tick", event.model_dump(mode="json"), key=f"tick/{event.seq}",
                           as_of=as_of, tick=event)

    def authorize(self, task, *, expires_at, max_orders=64, max_order_atoms=42_000*USD,
                  paper_orders=False, as_of=None) -> Mandate:
        if paper_orders is not True:
            raise PermissionError("Separate host authorization required")
        permit = Mandate(account=self.account, task=task, key=uuid4().hex, expires_at=_time(expires_at),
                         max_orders=max_orders, max_order_atoms=max_order_atoms)
        self._write("authorize", permit.model_dump(mode="json"), as_of=as_of)
        return permit

    def renew(self, mandate: Mandate, *, expires_at, paper_orders=False, as_of=None) -> Mandate:
        """Rotate the grant in place. Preserve open orders and cumulative usage."""
        if paper_orders is not True:
            raise PermissionError("Separate host authorization required")
        old = Mandate.model_validate(mandate)
        new = old.model_copy(update=dict(key=uuid4().hex, expires_at=_time(expires_at)))
        self._write("renew", dict(prior=old.model_dump(mode="json"), mandate=new.model_dump(mode="json")),
                    as_of=as_of)
        return new

    def supervise(self, interval_seconds: int, *, as_of=None) -> Receipt:
        """One host timer invocation. Early polls never postpone the next due time."""
        if type(interval_seconds) is not int or not 1 <= interval_seconds <= 86400:
            raise ValueError("Expected a supervision period of 1 to 86400 seconds")
        return self._write("supervise", dict(interval_seconds=interval_seconds), as_of=as_of)

    def submit(self, mandate: Mandate, close_seq: int, changes: dict[str, int], *, as_of=None,
               expected_checksum=None, decision_sha256=None) -> Receipt:
        """Submit one atomic batch of signed whole shares against a committed close."""
        permit = Mandate.model_validate(mandate)
        if (type(close_seq) is not int or type(changes) is not dict or not 1 <= len(changes) <= 256
                or any(type(k) is not str or type(v) is not int for k, v in changes.items())):
            raise ValueError("Invalid closing order batch")
        batch = sorted(changes.items(), key=lambda item: (item[1] > 0, item[0]))
        data = dict(mandate=permit.model_dump(mode="json"), close_seq=close_seq, changes=batch)
        if decision_sha256 is not None:
            data["decision_sha256"] = TypeAdapter(Digest).validate_python(decision_sha256, strict=True)
        return self._write("submit", data, key=f"submit/{close_seq}", as_of=as_of,
                           expected_checksum=expected_checksum)

    def heartbeat(self, *, as_of=None) -> Receipt:
        return self._write("heartbeat", {}, as_of=as_of)

    def revoke(self, mandate: Mandate) -> Receipt:
        permit = Mandate.model_validate(mandate)
        return self._write("revoke", permit.model_dump(mode="json"), key="revoke/"+permit.key)

    def stop(self) -> Receipt:
        """Latch the order fence. The account can still receive marks and entitlements."""
        return self._write("stop", {}, key="stop")
