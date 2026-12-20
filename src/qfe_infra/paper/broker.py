"""A local paper-only exchange. All mutations and acknowledgements have a durable order."""
from contextlib import closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from ..lab.contract import Token
from .contract import AccountId, Conflict, Disconnected, Frame, Order, Snapshot, Update


def _commission(signed):
    return max(101, 2*abs(signed))


def _working(state):
    last = {u.client_id: u.status for u in state.updates}
    return [o for o in state.orders if last[o.client_id] == "accepted"]


def _risk(state, frame, order):
    prices = dict(frame.prices)
    positions = dict(state.positions)
    nav = state.cash+sum(q*prices[s] for s, q in positions.items())
    reserved = 0
    for item in [*_working(state), order]:
        symbol = item.symbol
        positions[symbol] = positions.get(symbol, 0)+item.signed
        # Do not pre-spend sale proceeds. Even a sale can cost more than its proceeds.
        reserved += max(0, item.signed*prices[symbol]+_commission(item.signed))
    if min(positions.values()) < 0:
        return "shares_limit"
    if reserved > state.cash:
        return "cash_limit"
    values = [positions[s]*prices[s] for s in positions]
    if 100*sum(values) > 48*nav:
        return "gross_limit"
    if 100*max(values) > 42*nav:
        return "symbol_limit"
    return ""


def _submit(state, order):
    for old in state.orders:
        if old.client_id == order.client_id:
            if old != order:
                raise Conflict("Client order ID already bound to a different request")
            return state
    if state.stopped or not state.frames:
        raise Conflict("No active market")
    frame = state.frames[-1]
    if frame.seq != order.frame_seq or frame.kind != "close" or order.symbol not in dict(frame.prices):
        raise Conflict("Expected an instrument at the current close")
    if any(o.frame_seq == frame.seq and o.symbol == order.symbol for o in state.orders):
        raise Conflict("Only one instruction per symbol per close")
    reason = _risk(state, frame, order)
    response = Update(seq=len(state.updates)+1, client_id=order.client_id, frame_seq=frame.seq,
                      status="rejected" if reason else "accepted", reason=reason)
    return state.model_copy(update=dict(orders=(*state.orders, order), updates=(*state.updates, response)))


def _cross(order, frame, seq, price, limit, cash, holding):
    key = dict(seq=seq, client_id=order.client_id, frame_seq=frame.seq)
    lots = min(abs(order.signed), limit)
    if not lots:
        return Update(**key, status="cancelled", reason="capacity")
    signed = lots if order.signed > 0 else -lots
    fee = _commission(signed)
    if holding+signed < 0:
        return Update(**key, status="cancelled", reason="shares_limit")
    if cash < signed*price+fee:
        return Update(**key, status="cancelled", reason="cash_limit")
    return Update(**key, status="filled" if signed == order.signed else "partial",
                  signed=signed, price=price, fee=fee)


def _settle(state, frame=None):
    """A halt cancels outstanding orders. Only the next open can fill an order."""
    updates = list(state.updates)
    positions = dict(state.positions)
    cash, fees = state.cash, state.fees
    if frame is not None:
        prices, capacity = dict(frame.prices), dict(frame.capacity)
    for order in _working(state):
        if frame is None:
            updates.append(Update(seq=len(updates)+1, client_id=order.client_id, frame_seq=len(state.frames),
                                  status="cancelled", reason="halted"))
            continue
        symbol = order.symbol
        held = positions.get(symbol, 0)
        event = _cross(order, frame, len(updates)+1, prices[symbol],
                       capacity.get(symbol, abs(order.signed)), cash, held)
        updates.append(event)
        if event.signed:
            cash -= event.signed*event.price+event.fee
            fees += event.fee
            positions[symbol] = held+event.signed
        if event.status == "partial":
            updates.append(Update(seq=len(updates)+1, client_id=order.client_id, frame_seq=frame.seq,
                                  status="cancelled", reason="capacity"))
    return state.model_copy(update=dict(stopped=frame is None, updates=tuple(updates), cash=cash, fees=fees,
                                        positions=tuple(sorted((s, q) for s, q in positions.items() if q))))


def _advance(state, frame):
    if frame.seq <= len(state.frames):
        if frame != state.frames[frame.seq-1]:
            raise Conflict("Conflicting market frame")
        return state
    if state.stopped or frame.seq != len(state.frames)+1:
        raise Conflict("Stopped broker or sequence gap")
    if state.frames:
        prior = state.frames[-1]
        if (frame.at <= prior.at or frame.kind == prior.kind
                or (frame.kind == "close") != (frame.day == prior.day)
                or dict(frame.prices).keys() != dict(prior.prices).keys()):
            raise Conflict("Invalid market clock or changed symbols")
    elif frame.kind != "open":
        raise Conflict("First frame must be an open")
    if frame.kind == "open":
        state = _settle(state, frame)
    return state.model_copy(update=dict(frames=(*state.frames, frame)))


@contextmanager
def _transaction(path, *, write):
    # mode=rw prevents a missing persistent broker from being recreated on reconnect.
    if path.is_symlink() or not path.is_file():
        raise Conflict("Missing paper broker file")
    try:
        with closing(sqlite3.connect(path.as_uri()+"?mode=rw", uri=True, timeout=10)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    except sqlite3.DatabaseError as exc:
        if (getattr(exc, "sqlite_errorcode", 0) & 255) in (
                sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CANTOPEN,
                sqlite3.SQLITE_READONLY, sqlite3.SQLITE_FULL):
            raise Disconnected("Paper broker unavailable. Reconnect and query first.") from exc
        raise Conflict("Invalid paper broker database") from exc


def _hash(previous, text):
    return sha256((previous+text).encode()).hexdigest()


def _save(db, state, command, previous):
    chain = _hash(previous, command)
    db.execute("INSERT INTO events(command,checksum) VALUES (?,?)", (command, chain))
    raw = state.model_dump_json()
    db.execute("INSERT OR REPLACE INTO account VALUES (1,?,?)", (raw, _hash(chain, raw)))


def _load(db, account):
    row = db.execute("SELECT data,checksum FROM account WHERE id=1").fetchone()
    chain, count = "", 0
    for seq, command, checksum in db.execute("SELECT seq,command,checksum FROM events ORDER BY seq"):
        count += 1
        chain = _hash(chain, command)
        if seq != count or chain != checksum:
            raise Conflict("Invalid broker history")
    if not row or row[1] != _hash(chain, row[0]):
        raise Conflict("Invalid broker snapshot")
    state = Snapshot.model_validate_json(row[0])
    if state.account != account or count != 1+len(state.frames)+len(state.orders)+int(state.stopped):
        raise Conflict("Mismatched account or history length")
    return state, chain


class PaperBroker:
    """Dedicated SQLite file, one writer transaction per mutation, no external routing."""

    def __init__(self, path, account: str, *, create=False, initial_cash=10_000_000):
        path = os.fspath(path)
        if not isinstance(path, str) or not path or path.startswith(("file:", ":")) or "://" in path:
            raise ValueError("Expected a local paper database path")
        self._path = Path(path).absolute()
        self._account = TypeAdapter(AccountId).validate_python(account, strict=True)
        if type(create) is not bool:
            raise ValueError("Expected explicit creation flag")
        if create:
            state = Snapshot(account=self.account, initial_cash=initial_cash, cash=initial_cash, positions=(),
                             fees=0, frames=(), orders=(), updates=(), stopped=False)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Publish a complete database exclusively. A failed creator cannot truncate an account.
            with TemporaryDirectory(dir=self._path.parent) as directory:
                temp = Path(directory)/"broker"
                temp.touch(mode=0o600)
                with _transaction(temp, write=True) as db:
                    db.execute("CREATE TABLE account(id INTEGER PRIMARY KEY CHECK(id=1), data TEXT NOT NULL,"
                               "checksum TEXT NOT NULL) STRICT")
                    db.execute("CREATE TABLE events(seq INTEGER PRIMARY KEY, command TEXT NOT NULL,"
                               "checksum TEXT NOT NULL) STRICT")
                    _save(db, state, "paper.v1:"+state.model_dump_json(), "")
                try:
                    self._path.hardlink_to(temp)
                except FileExistsError:
                    raise Conflict("Paper account already exists") from None
        else:
            self.snapshot()

    @property
    def account(self):
        return self._account

    def snapshot(self) -> Snapshot:
        with _transaction(self._path, write=False) as db:
            return _load(db, self.account)[0]

    def lookup(self, client_id: str) -> Order | None:
        key = TypeAdapter(Token).validate_python(client_id, strict=True)
        return next((order for order in self.snapshot().orders if order.client_id == key), None)

    def _apply(self, command, change):
        with _transaction(self._path, write=True) as db:
            prior, chain = _load(db, self.account)
            current = change(prior)
            if current is not prior:
                _save(db, current, command, chain)

    def advance(self, frame: Frame) -> None:
        frame = Frame.model_validate(frame)
        self._apply("frame:"+frame.model_dump_json(), lambda state: _advance(state, frame))

    def submit(self, order: Order) -> None:
        order = Order.model_validate(order)
        self._apply("order:"+order.model_dump_json(), lambda state: _submit(state, order))

    def halt(self) -> None:
        self._apply("halt", lambda state: state if state.stopped else _settle(state))
