"""A dedicated paper account and a durable client with at most one unresolved operation."""
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from time import time
from typing import Literal
from uuid import uuid4

from pydantic import Field

from ..accounts import sleeves
from ..experiments.archive import canonical, digest, revision
from ..experiments.registry import ExperimentBusy
from ..mission_clock import elapsed, start_timer
from ..mission_store import MissionStore
from .broker import PaperBroker
from .contract import AccountId, Conflict, Disconnected, Frame, Message, Order, Snapshot
from .feed import Delivery, admit, freshness, utc_now
from .ledger import audit, portfolio, requests, require
from .transport import ProcessBroker


class Grant(Message):
    """Host limits. The same dedicated account must be authorized at every attachment."""
    account: AccountId
    clock: Literal["wall", "replay"] = "wall"
    max_age_seconds: int = Field(default=60, gt=0, le=3600)
    max_orders: int = Field(default=64, ge=0, le=256)
    max_submissions: int = Field(default=80, ge=0, le=512)
    max_order_cents: int = Field(default=4_200_000, gt=0)
    max_frames: int = Field(default=256, gt=0, le=512)
    lifetime_seconds: int = Field(default=3600, gt=0, le=86400)


def _restore(cls, data):
    return cls.model_validate_json(canonical(data))


def _assert_account(s, account):
    if (s.get("kind") != "paper.v1" or type(account) is not str or s["grant"]["account"] != account
            or s["permissions"] != ["paper_order"]):
        raise PermissionError("Explicit paper account authorization required")


def _path(store):
    return store.path/"paper.sqlite3"


def _create(root, grant, strategy):
    grant = Grant.model_validate(grant)
    mid = "m_"+uuid4().hex
    store = MissionStore(root, mid, create=True)
    broker = PaperBroker(_path(store), grant.account, create=True)
    summary = dict(kind="paper.v1", mission_id=mid, status="running", grant=grant.model_dump(),
                   permissions=["paper_order"], strategy=strategy, package_sha256=revision()["package_sha256"],
                   steps=0, tokens=0, tokens_complete=True, model_cost_usd=0., submissions=0,
                   recovered=0, disconnects=0, notifications=0, duplicates=0, alerts={}, last_event=None)
    state = dict(summary=summary, timer=start_timer(), start=time(), phase="waiting",
                 operation=None, decisions=[], halt_reason=None,
                 snapshot=broker.snapshot().model_dump(mode="json"), watermark=None, last_receipt=None)
    if grant.clock == "wall":
        state["market_origin"] = utc_now().timestamp()
    store.save(state, "created", account=grant.account, mission_id=mid)
    return mid


def start(root, *, grant: Grant, rule="fixed"):
    if type(rule) is not str or rule not in sleeves.REQUESTS:
        raise ValueError("Unknown strategy")
    return _create(root, grant, dict(kind="rule", rule=rule))


def _clock(state, at=None):
    if state["summary"]["grant"]["clock"] == "wall":
        if at is not None:
            raise ValueError("Cannot override the wall clock")
        return utc_now()
    if at is None:
        return datetime.fromisoformat(state["watermark"]) if state["watermark"] else None
    if not isinstance(at, datetime) or at.utcoffset() is None or at > utc_now():
        raise ValueError("Expected a past or present aware replay clock")
    return at.astimezone(timezone.utc)


def _age_seconds(state, frame, now, spent):
    # A UTC correction cannot make an old quote young again. The age bound
    # must never be used to admit a receipt that is still in the future.
    age = (now-frame.at).total_seconds()
    if "market_origin" in state:
        age = max(age, state["market_origin"]-frame.at.timestamp()+spent)
    return age


def _report(store, state, now):
    snap = _restore(Snapshot, state["snapshot"])
    ledger = audit(snap)
    s = state["summary"]
    latest = snap.frames[-1] if snap.frames else None
    if state["watermark"] and now < datetime.fromisoformat(state["watermark"]):
        if not store.cancelled():
            raise ValueError("Clock moved backwards")
        # A rollback must never prevent or obscure an emergency stop.
        now = datetime.fromisoformat(state["watermark"])
    if latest and (now is None or now < latest.at) and not store.cancelled():
        raise ValueError("Clock predates the local ledger")
    pending = state["operation"]
    spent = elapsed(state, time())
    age = _age_seconds(state, latest, now, spent) if latest else None
    return dict(s, phase=state["phase"], stop_requested=store.cancelled(), stopped=snap.stopped,
                choices=[r["rule"] for r in state["decisions"]],
                last_at=latest.at.isoformat() if latest else None, frame_count=len(snap.frames),
                age_seconds=age, stale=age is None or spent < 0 or not 0 <= age <= s["grant"]["max_age_seconds"],
                unknown=pending["kind"] if pending else None, order_count=len(snap.orders),
                update_count=len(snap.updates), working=list(ledger.working), cash=snap.cash,
                positions=dict(snap.positions), nav=ledger.nav, fees=snap.fees, fills=ledger.fills,
                rejected=ledger.rejected, cancelled=ledger.cancelled, ledger_sha256=digest(state["snapshot"]),
                halt_reason=state["halt_reason"], elapsed_seconds=state.get("elapsed", max(0., spent)))


def status(root, mid, *, as_of=None):
    """A read-only view of the last confirmed local account. No broker call or implicit resume."""
    store = MissionStore(root, mid)
    state = store.load()
    if state["summary"].get("kind") != "paper.v1":
        raise ValueError("Not a paper account")
    return _report(store, state, _clock(state, as_of))


class _Halt(Exception):
    pass


class _Worker:
    def __init__(self, store, state, broker, *, as_of):
        self.store, self.state, self.broker = store, state, broker
        self.s = state["summary"]
        self.grant = Grant.model_validate(self.s["grant"])
        self.snap = _restore(Snapshot, state["snapshot"])
        self.as_of = as_of
        require(self.snap.account == broker.account == self.grant.account, "account binding")

    def now(self):
        return _clock(self.state, self.as_of)

    def save(self, kind, **fields):
        self.store.save(self.state, kind, **fields)

    def check(self, frame=None):
        if self.store.cancelled():
            raise _Halt("cancelled")
        spent = elapsed(self.state, time())
        if not 0 <= spent < self.grant.lifetime_seconds:
            raise _Halt("expired")
        if frame:
            now = self.now()
            if (not freshness(frame, as_of=now, max_age_seconds=self.grant.max_age_seconds)
                    or _age_seconds(self.state, frame, now, spent) > self.grant.max_age_seconds):
                raise _Halt("stale_pending")

    def alert(self, reason):
        counts = self.s["alerts"]
        counts[reason] = counts.get(reason, 0)+1
        self.s["last_event"] = reason
        self.save("alert", reason=reason)

    def confirm(self, *, recovery=False):
        """Only one exact, pre-recorded operation may extend the local prefix."""
        before, op = self.snap, self.state["operation"]
        current = self.broker.snapshot()
        require(before.account == current.account and before.initial_cash == current.initial_cash
                and before.updates == current.updates[:len(before.updates)], "broker identity or revision")
        if current.stopped and self.store.cancelled() and not before.stopped:
            # Another connection can fence a busy worker. Either its sole in-flight
            # operation won the broker's transaction lock or the stop won it.
            orders, frames = before.orders, before.frames
            if op and op["kind"] == "submit":
                order = _restore(Order, op["data"])
                found = self.broker.lookup(order.client_id)
                require(found in (None, order), "stop lookup")
                if found:
                    orders = (*orders, order)
            if op and op["kind"] == "advance" and current.frames != frames:
                frames = (*frames, _restore(Frame, op["data"]))
            require((orders, frames) == (current.orders, current.frames), "stop race")
            audit(current)
            self.snap = current
            self.state.update(snapshot=current.model_dump(mode="json"), operation=None)
            self.save("stop_receipt", updates=[u.model_dump() for u in current.updates[len(before.updates):]],
                      snapshot_sha256=digest(self.state["snapshot"]))
            return True
        if not op:
            require(current == before, "unsolicited broker change")
            return True
        kind = op["kind"]
        frames, orders, stopped = before.frames, before.orders, before.stopped
        if kind == "submit":
            item = _restore(Order, op["data"])
            found = self.broker.lookup(item.client_id)
            require(found in (None, item) and (found is None) == (current == before), "lookup disagreement")
            orders = (*orders, item)
        elif kind == "advance":
            frames = (*frames, _restore(Frame, op["data"]))
        else:
            require(kind == "halt", "unknown operation")
            stopped = True
        if current == before:
            if not recovery:
                raise Disconnected("Missing broker effect")
            return False
        require((current.frames, current.orders, current.stopped) == (frames, orders, stopped),
                "foreign or missing effects")
        audit(current)
        events = current.updates[len(before.updates):]
        self.snap = current
        self.state.update(snapshot=current.model_dump(mode="json"), operation=None, phase="ready")
        self.s["recovered"] += int(recovery)
        self.save("receipt", operation=kind, recovered=recovery,
                  updates=[u.model_dump() for u in events], snapshot_sha256=digest(self.state["snapshot"]))
        return True

    def dispatch(self, kind, data=None):
        """Persist the exact key before crossing the independently committed broker boundary."""
        if kind == "submit":
            if self.s["submissions"] >= self.grant.max_submissions:
                raise _Halt("submission_limit")
            self.s["submissions"] += 1
        op = dict(kind=kind, data=data.model_dump(mode="json") if data else None)
        require(self.state["operation"] in (None, op), "retry changed command")
        self.state.update(operation=op, phase="intent")
        self.save("intent", operation=op, checksum=digest(op))
        if kind == "submit":
            self.check(self.snap.frames[-1])
            self.broker.submit(data)
        elif kind == "advance":
            self.check(data)
            self.broker.advance(data)
        else:
            self.broker.halt()
        self.confirm()

    def reconcile(self):
        if not self.confirm(recovery=True):
            op = self.state["operation"]
            if self.state["halt_reason"] or self.store.cancelled():
                self.state["operation"] = None
                self.save("not_applied", operation=op)
            elif op["kind"] == "advance":
                self.dispatch("advance", _restore(Frame, op["data"]))
            elif op["kind"] == "submit":
                self.check(self.snap.frames[-1])
                # Reconstruct the approved order and repeat all limits before any resend.
                self.settle_close()
            else:
                self.dispatch("halt")

    def choose(self, ctx, frame):
        self.s["steps"] += 1
        return self.s["strategy"]["rule"], {}

    def validate(self):
        require(self.s["steps"] == len(self.state["decisions"]), "decision count")
        require(len(self.snap.orders) <= self.s["submissions"] <= self.grant.max_submissions
                and len(self.snap.orders) <= self.grant.max_orders
                and len(self.snap.frames) <= self.grant.max_frames, "paper limits")

    def settle_close(self):
        ledger = audit(self.snap)
        mid = self.s["mission_id"]
        choices = self.state["decisions"]
        try:
            ctx, missing, _ = portfolio(mid, self.snap, ledger, choices)
        except Conflict:
            raise
        except (ValueError, ArithmeticError):
            # A legal opening fill can leave an individual strategy without
            # capital. Keep the confirmed account and stop before estimating returns.
            raise _Halt("portfolio_unavailable") from None
        if ctx is not None:
            frame = self.snap.frames[-1]
            self.check(frame)
            choice, evidence = self.choose(ctx, frame)
            self.check(frame)
            plan = sleeves.plan(ctx, choice)
            missing = requests(mid, frame, plan)
            record = dict(frame_seq=frame.seq, rule=choice, rejection=plan.rejection,
                          plan_sha256=digest(asdict(plan)), **evidence)
            choices.append(record)
            self.state["phase"] = "ready"
            self.save("allocation", decision=record, orders=[o.model_dump() for o in missing])
            if plan.rejection:
                self.alert(plan.rejection)
        if missing:
            frame = self.snap.frames[-1]
            if len(missing)+len(self.snap.orders) > self.grant.max_orders:
                raise _Halt("order_limit")
            if len(missing)+self.s["submissions"] > self.grant.max_submissions:
                raise _Halt("submission_limit")
            if any(abs(o.signed)*dict(frame.prices)[o.symbol] > self.grant.max_order_cents for o in missing):
                raise _Halt("notional_limit")
            for o in missing:
                self.check(frame)
                self.dispatch("submit", o)
        require(self.state["operation"] is None, "unmatched intent")

    def ingest(self, delivery):
        self.check()
        try:
            d = Delivery.model_validate(delivery)
        except (ValueError, OverflowError):
            self.alert("malformed_stream")
            return False
        if d.received_at > utc_now():
            self.s["notifications"] += 1
            self.alert("future")
            return False
        if self.grant.clock == "replay":
            self.as_of = max(filter(None, (self.now(), d.received_at)))
        now = self.now()
        event = admit(self.snap.frames, d, as_of=now, max_age_seconds=self.grant.max_age_seconds)
        if event == "accepted" and self.grant.clock == "wall":
            if _age_seconds(self.state, d.frame, now, elapsed(self.state, time())) > self.grant.max_age_seconds:
                event = "stale"
        self.state["watermark"] = now.isoformat()
        if event == "accepted" and self.state["last_receipt"] and (
                d.received_at < datetime.fromisoformat(self.state["last_receipt"])):
            event = "out_of_order"
        self.s["notifications"] += 1
        self.s["last_event"] = event
        if event == "duplicate":
            self.s["duplicates"] += 1
            self.save("duplicate", seq=d.frame.seq)
            return True
        if event != "accepted":
            self.alert(event)
            return False
        if len(self.snap.frames) >= self.grant.max_frames:
            raise _Halt("frame_limit")
        self.state["last_receipt"] = d.received_at.isoformat()
        self.dispatch("advance", d.frame)
        if d.frame.kind == "close":
            self.settle_close()
        return True

    def finish(self, reason):
        self.state["halt_reason"] = reason
        self.state["phase"] = "stopping"
        self.save("stopping", reason=reason)
        self.reconcile()
        if not self.snap.stopped:
            self.dispatch("halt")
        require(not audit(self.snap).working and self.snap.stopped, "unconfirmed stop")
        self.state.update(phase="terminal", elapsed=max(0., elapsed(self.state, time())))
        self.s["status"] = "stopped"
        self.save("terminal", status="stopped", reason=reason)

    def run(self, deliveries):
        pending = self.state["phase"]
        if self.state["halt_reason"]:
            self.finish(self.state["halt_reason"])
            return
        try:
            if pending == "inference":
                raise _Halt("unknown_inference")
            self.check()
            self.validate()
            self.reconcile()
            self.check()
            self.settle_close()
            source = iter(deliveries)
            while True:
                try:
                    event = next(source)
                except StopIteration:
                    break
                except (ValueError, OSError):
                    self.alert("malformed_stream")
                    break
                if not self.ingest(event):
                    break
            self.check()
            self.state["phase"] = "waiting"
            self.save("waiting", cursor=len(self.snap.frames))
        except _Halt as exc:
            self.finish(str(exc))


def _export(store, state):
    store.export(state["summary"])
    path = store.path/"confirmed.json"
    temp = store.path/(".confirmed-"+uuid4().hex)
    temp.write_text(canonical(state["snapshot"]))
    temp.replace(path)


def _execute(root, mid, deliveries, *, paper_account, process, as_of, lose_reply, worker, strategy=None,
             stopping=False):
    if type(process) is not bool or type(lose_reply) is not bool or lose_reply and not process:
        raise ValueError("Lost acknowledgments require the local process adapter")
    store = MissionStore(root, mid)
    with store.writer():
        state = store.load()
        s = state["summary"]
        _assert_account(s, paper_account)
        if not stopping:
            bound = s["strategy"]
            if not (bound == strategy if strategy is not None else bound.get("kind") == "rule"):
                raise PermissionError("Different strategy or mission type")
        now = _clock(state, as_of)
        if state["watermark"] and now < datetime.fromisoformat(state["watermark"]) and not store.cancelled():
            raise ValueError("Clock moved backwards")
        if s["status"] != "running":
            _export(store, state)
            return _report(store, state, now)
        if now and not store.cancelled():
            state["watermark"] = now.isoformat()
        if state["phase"] == "inference":
            state["halt_reason"] = "unknown_inference"
        if not state["halt_reason"] and s["package_sha256"] != revision()["package_sha256"]:
            state["halt_reason"] = "implementation_changed"
        if state["phase"] == "blocked":
            state["halt_reason"] = "reconciliation_failed"
        path = _path(store)
        try:
            adapter = (ProcessBroker(path, paper_account) if process
                       else nullcontext(PaperBroker(path, paper_account)))
            with adapter as broker:
                if lose_reply:
                    broker.lose_next_reply()
                runner = worker(store, state, broker, as_of=as_of)
                try:
                    runner.run(deliveries)
                except Conflict:
                    if store.cancelled() and not state["halt_reason"]:
                        runner.finish("cancelled")
                        _export(store, state)
                        return _report(store, state, runner.now())
                    # A mismatched account is never adopted. The dedicated broker
                    # is fenced against further fills, even if the client cannot reconcile.
                    state["halt_reason"] = "reconciliation_failed"
                    store.save(state, "quarantine")
                    broker.halt()
                    raise
                now = runner.now()
        except Disconnected:
            s["disconnects"] += 1
            state["phase"] = "disconnected"
            store.save(state, "disconnected", pending=state["operation"])
        except Conflict:
            state["phase"] = "blocked"
            state["halt_reason"] = "reconciliation_failed"
            store.save(state, "blocked")
        _export(store, state)
        return _report(store, state, _clock(state, None) if state["watermark"] else now)


def run(root, mid, deliveries=(), *, paper_account=None, process=False, as_of=None, lose_reply=False):
    """Reattach a rules worker, reconcile uncertain effects, then consume the stream lazily."""
    return _execute(root, mid, deliveries, paper_account=paper_account, process=process, as_of=as_of,
                    lose_reply=lose_reply, worker=_Worker)


def stop(root, mid, *, paper_account=None, process=False):
    """Signal out of band. Cancellation remains latched even if the broker is down."""
    store = MissionStore(root, mid)
    _assert_account(store.load()["summary"], paper_account)
    store.cancel()
    try:
        return _execute(root, mid, (), paper_account=paper_account, process=process, as_of=None,
                        lose_reply=False, stopping=True, worker=_Worker)
    except ExperimentBusy:
        # The worker may be blocked on a model or input. Fence the account
        # through the same SQLite transaction boundary without its client lock.
        try:
            PaperBroker(_path(store), paper_account).halt()
        except (Disconnected, Conflict):
            pass  # A request alone is never reported as a confirmed stop.
        return status(root, mid)
