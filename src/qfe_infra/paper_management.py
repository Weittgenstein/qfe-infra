"""LLM18. Replay-only, grant-bound allocation reviews of a supervised paper.v2 account."""
from fractions import Fraction
from pathlib import Path
from time import time

from .datasets.models import identifier
from .experiments.archive import canonical, digest, revision
from .mandate_audit import audit_mandate, require
from .mission_clock import elapsed, start_timer
from .mission_store import MissionStore
from .paper.account import Mandate
from .paper.contract import Conflict
from .qah import Budget, Decision, LocalModel, _model_identity, _reported_tokens


class Rule:
    """An exact reading of the instruction, with no inference cost."""
    def decide(self, view):
        return Decision(action="defensive" if view["drawdown_bps"] >= 500 else "normal", tokens=0)


class Normal:
    """A constant policy subject to the same host controls."""
    def decide(self, view):
        return Decision(action="normal", tokens=0)


def _model(model):
    if type(model) not in (Rule, Normal, LocalModel):
        raise ValueError("Expected a paper benchmark policy or a local GGUF")
    return _model_identity(model)


def _instruction(view):
    return ("<|im_start|>user\nManage a simulated single-stock allocation. "
            "If drawdown_bps is at least 500 choose B. Otherwise choose A. "
            "C leaves holdings unchanged. Choose one letter.\n"
            + canonical(view) + "\nA. normal 25%\nB. defensive 10%\nC. hold\n"
            "<|im_end|>\n<|im_start|>assistant\n")


def _permit(permit, active, paper_orders):
    if paper_orders is not True or not isinstance(permit, Mandate) or Mandate.model_validate(permit) != active:
        raise PermissionError("Explicit current paper authority required")


def _origin(rows):
    return next(e for e in reversed(rows) if e.kind == "authorize")


def _mission_id(origin):
    # A second worker cannot issue a new mission or reset costs on the same grant.
    return "m_"+digest(["management.v1", origin.checksum])[:32]


def _account_root(root, account):
    if account.path.parent.resolve() != Path(root).resolve():
        raise PermissionError("Store must share the dedicated account directory")


def start(root, account, model, *, mandate, symbol, paper_orders=False, budget: Budget):
    """One worker per authorization, including all its in-place renewals."""
    _account_root(root, account)
    rows = account.history()
    tip = rows[-1]
    state = tip.receipt.state
    _permit(mandate, state.mandate, paper_orders)
    if state.clock != "replay" or not state.supervision or tip.kind != "authorize":
        raise PermissionError("Start immediately after a supervised replay grant")
    b = Budget.model_validate(budget.model_dump())
    if b.calls or b.attempts:
        raise PermissionError("No research tools on paper missions")
    mid = _mission_id(tip)
    summary = dict(kind="management.v1", mission_id=mid, account=account.account,
                   package_sha256=revision()["package_sha256"], model=_model(model),
                   symbol=identifier(symbol), origin=tip.checksum, budget=b.model_dump(),
                   steps=0, tokens=0, tokens_complete=True, status="running")
    worker = dict(summary=summary, start=time(), timer=start_timer(), phase="ready",
                  records=[], pending=None)
    MissionStore(root, mid, create=True).save(worker, "assigned", binding=digest([summary, worker["start"]]))
    return mid


def _view(rows, symbol):
    """At most 20 closes, in current shares. Splits affect comparisons only from their open."""
    s = rows[-1].receipt.state
    last, balance = s.last, s.balance
    if (not last or last.kind != "close" or not s.mandate or s.stopped or s.working
            or not s.supervision or s.supervision.late(s.watermark)
            or (s.watermark-last.at).total_seconds() > s.max_age_seconds
            or s.watermark >= s.mandate.expires_at or s.used >= s.mandate.max_orders
            or not balance.nav or symbol not in dict(last.prices) or symbol in last.suspended
            or s.members is not None and symbol not in s.members):
        raise Conflict("Unavailable or stale review")
    latest = next(row for row in reversed(rows) if row.kind in ("tick", "authorize", "submit"))
    if latest.kind != "tick":
        raise Conflict("Need a new close under this grant")
    series = []
    factor = Fraction(1)
    for row in reversed(rows):
        if row.kind != "tick":
            continue
        tick = row.receipt.state.last
        if tick.kind == "close":
            if symbol not in dict(tick.prices):
                raise Conflict("Missing closing history")
            series.append(dict(tick.prices)[symbol]*factor)
            if len(series) == 20:
                break
        else:
            for a in tick.actions:
                if a.symbol == symbol:
                    factor *= Fraction(a.denominator, a.numerator)
    peak = max(series)
    value = dict(balance.positions).get(symbol, 0)*dict(last.prices)[symbol]
    return dict(day=str(last.day), close_seq=last.seq, observations=len(series),
                drawdown_bps=int(10000*(peak-series[0])/peak),
                exposure_bps=10000*value//balance.nav)


def _plan(s, symbol, view, action):
    if action == "hold":
        return "hold", 0
    if action == "normal" and view["drawdown_bps"] >= 500:
        return "veto", 0
    if action not in ("normal", "defensive"):
        raise Conflict("Unknown proposal")
    price = dict(s.last.prices)[symbol]
    target = s.balance.nav*(10 if action == "defensive" else 25)//(100*price)
    signed = target-dict(s.balance.positions).get(symbol, 0)
    return ("pending" if signed else "unchanged"), signed


def _record(store, worker, outcome):
    record = dict(worker["pending"], outcome=outcome)
    worker["records"].append(record)
    worker.update(phase="ready", pending=None)
    store.save(worker, "result", record=record)
    return record


def _budget(worker, store):
    b = Budget.model_validate(worker["summary"]["budget"])
    if store.cancelled() or not 0 <= elapsed(worker, time()) < b.seconds:
        raise PermissionError("Cancelled or expired review worker")
    return b


def _load(store):
    """Check the assignment and reconstruct the only valid trace for the checkpoint."""
    events = []
    worker = store.load(events=events)
    s = worker["summary"]
    if s.get("kind") != "management.v1":
        raise PermissionError("Expected a management worker")
    initial = dict(s, steps=0, tokens=0, tokens_complete=True)
    expected = [dict(kind="assigned", step=0, binding=digest([initial, worker["start"]]))]
    pending = worker["pending"]
    calls = [*worker["records"], *([pending] if pending else [])]
    tokens = 0
    phase = "ready"
    for i, item in enumerate(calls, 1):
        obs = {k: item[k] for k in ("anchor", "number", "view")}
        expected.append(dict(kind="observation", step=i, observation=obs))
        phase = "inference"
        if "action" in item:
            answer = Decision(action=item["action"], tokens=item["tokens"])
            tokens += answer.tokens
            expected.append(dict(kind="proposal", step=i, choice=answer.model_dump()))
            phase = "proposal"
        elif "tokens" in item:
            used = _reported_tokens(item)
            require(used is not None and item is pending and set(item) == {*obs, "tokens"},
                    "invalid reply usage")
            tokens += used
            expected.append(dict(kind="invalid_reply", step=i, tokens=used))
            phase = "invalid_reply"
        if item.get("signed"):
            intent = {k: v for k, v in item.items() if k != "outcome"}
            expected.append(dict(kind="intent", step=i, intent=intent))
            phase = "order"
        if i <= len(worker["records"]):
            expected.append(dict(kind="result", step=i, record=item))
            phase = "ready"
    require(len(expected) == len(events) and phase == worker["phase"] and len(calls) == s["steps"]
            and s["tokens"] == tokens and s["tokens_complete"] == (phase != "inference"), "worker trace")
    for event, record in zip(events, expected, strict=True):
        spent = event.pop("elapsed")
        require(event == record, "worker evidence")
        if phase == "ready" and event["kind"] in ("observation", "intent"):
            require(0 <= spent < s["budget"]["seconds"], "elapsed budget")
    return worker


def _decision(s, item):
    return digest([s["mission_id"], s["model"], s["symbol"], s["package_sha256"],
                   {k: v for k, v in item.items() if k != "outcome"}])


def _binding(worker, rows):
    summary = worker["summary"]
    if (summary["kind"] != "management.v1" or rows[-1].receipt.state.account != summary["account"]
            or not any(e.kind == "authorize" and e.checksum == summary["origin"] for e in rows)):
        raise PermissionError("Wrong account history")
    return summary


def review(root, mid, account, model, *, mandate, paper_orders=False, defer_confirmation=False):
    """Bound one model call to one observed close. A pending effect requires reconciliation."""
    _account_root(root, account)
    store = MissionStore(root, mid)
    with store.writer():
        worker = _load(store)
        rows = account.history()
        s = _binding(worker, rows)
        tip = rows[-1]
        state = tip.receipt.state
        _permit(mandate, state.mandate, paper_orders)
        if (_origin(rows).checksum != s["origin"] or s["model"] != _model(model)
                or s["package_sha256"] != revision()["package_sha256"]):
            raise PermissionError("Changed mandate, policy or implementation")
        if worker["phase"] != "ready":
            raise Conflict("Unresolved model call or submission")
        view = _view(rows, s["symbol"])
        records = worker["records"]
        if records and records[-1]["view"]["close_seq"] >= view["close_seq"]:
            raise Conflict("Close already reviewed")
        b = _budget(worker, store)
        prompt = _instruction(view)
        if (s["steps"] >= b.steps or s["tokens"] >= b.tokens
                or len(prompt.encode()) > b.context_bytes):
            raise PermissionError("Review budget exhausted")
        worker.update(phase="inference", pending=dict(anchor=tip.checksum, number=tip.number, view=view))
        s["steps"] += 1
        s["tokens_complete"] = False
        store.save(worker, "observation", observation=worker["pending"])
        # A failure before a validated reply leaves a durable, non-retryable unknown call.
        if type(model) is LocalModel:
            reply = model.choose(prompt, {"A": "normal", "B": "defensive", "C": "hold"}, b.tokens-s["tokens"])
        else:
            reply = model.decide(view.copy())
        try:
            choice = Decision.model_validate(reply)
        except ValueError:
            # Preserve a known charge, never the malformed payload or an executable proposal.
            used = _reported_tokens(reply)
            if used is not None:
                s["tokens"] += used
                s["tokens_complete"] = True
                worker["phase"] = "invalid_reply"
                worker["pending"]["tokens"] = used
                store.save(worker, "invalid_reply", tokens=used)
            raise ValueError("Invalid review reply") from None
        s["tokens"] += choice.tokens
        s["tokens_complete"] = True
        worker["pending"].update(action=choice.action, tokens=choice.tokens)
        worker["phase"] = "proposal"
        store.save(worker, "proposal", choice=choice.model_dump())
        if s["tokens"] > b.tokens:
            raise PermissionError("Review token budget exceeded")
        _budget(worker, store)
        outcome, signed = _plan(state, s["symbol"], view, choice.action)
        worker["pending"]["signed"] = signed
        if not signed:
            return _record(store, worker, outcome)
        worker["phase"] = "order"
        store.save(worker, "intent", intent=worker["pending"])
        try:
            # Only hold the cancellation lock across the local submit, never during inference.
            # The account checks the observation, active grant, market and risk under its lock.
            with store.effect_guard():
                _budget(worker, store)
                account.submit(mandate, state.last.seq, {s["symbol"]: signed}, expected_checksum=tip.checksum,
                               decision_sha256=_decision(s, worker["pending"]))
        except (PermissionError, Conflict):
            # A missing/damaged account must never count as a confirmed rejection.
            return _resolve(store, worker, account.history())
        if defer_confirmation:
            return dict(outcome="pending")
        return _record(store, worker, "submitted")


def _effect(rows, summary, item):
    n = item["number"]
    require(0 < n <= len(rows) and rows[n-1].checksum == item["anchor"], "lost observation prefix")
    if n == len(rows) or rows[n].kind != "submit":
        return False
    orders = rows[n].receipt.state.working
    require(len(orders) == 1 and (orders[0].symbol, orders[0].signed) == (summary["symbol"], item["signed"])
            and rows[n].decision_sha256 == _decision(summary, item),
            "different order after intent")
    return True


def _resolve(store, worker, rows):
    s = _binding(worker, rows)
    if worker["phase"] != "order":
        raise Conflict("No recoverable order intent")
    applied = _effect(rows, s, worker["pending"])
    return _record(store, worker, "recovered" if applied else "not_applied")


def reconcile(root, mid, account):
    """Resolve by reading the original account only. No model, new order or retransmission."""
    _account_root(root, account)
    store = MissionStore(root, mid)
    with store.writer():
        return _resolve(store, _load(store), account.history())


def verify(root, mids, *, paper_account, expected_checksum):
    """Rebuild observations from journal prefixes and match every submitted batch exactly once."""
    from .paper.account import Account

    audit = audit_mandate(root, paper_account=paper_account, expected_checksum=expected_checksum)
    rows = Account(root, paper_account, expected_checksum=expected_checksum).history()
    require(rows[-1].checksum == expected_checksum, "changed terminal account")
    origins = [r for r in rows if r.kind == "authorize"]
    require(origins and list(mids) == [_mission_id(e) for e in origins], "incomplete handover")
    decisions, tracked, outcomes = [], [], {}
    correct = drift = defensive_hits = tokens = 0
    package = revision()["package_sha256"]
    policy = None
    for i, origin in enumerate(origins):
        store = MissionStore(root, _mission_id(origin))
        worker = _load(store)
        s = _binding(worker, rows)
        b = Budget.model_validate(s["budget"])
        if policy is None:
            policy = s["model"], s["symbol"]
        require(policy == (s["model"], s["symbol"]) and s["origin"] == origin.checksum
                and s["package_sha256"] == package and worker["phase"] == "ready"
                and worker["pending"] is None and s["tokens_complete"]
                and s["steps"] == len(worker["records"]) <= b.steps and not b.calls and not b.attempts,
                "incomplete review history")
        charged = 0
        end = origins[i+1].number if i+1 < len(origins) else len(rows)+1
        for item in worker["records"]:
            n = item["number"]
            require(origin.number <= n < end and rows[n-1].checksum == item["anchor"], "review authority")
            view = _view(rows[:n], s["symbol"])
            require(view == item["view"] and (not decisions or decisions[-1]["close_seq"] < view["close_seq"])
                    and len(_instruction(view).encode()) <= b.context_bytes, "point-in-time observation")
            answer = Decision(action=item["action"], tokens=item["tokens"])
            require(charged < b.tokens, "no remaining tokens")
            charged += answer.tokens
            expected, signed = _plan(rows[n-1].receipt.state, s["symbol"], view, answer.action)
            outcome = item["outcome"]
            require(item["signed"] == signed, "changed target")
            if signed:
                if _effect(rows, s, item):
                    require(outcome in ("submitted", "recovered"), "missing order receipt")
                    tracked.append(n+1)
                else:
                    require(outcome == "not_applied", "unconfirmed order")
            else:
                require(outcome == expected, "changed host disposition")
            stressed = view["drawdown_bps"] >= 500
            compliant = answer.action == ("defensive" if stressed else "normal")
            drift += int(stressed)
            defensive_hits += int(stressed and compliant)
            correct += int(compliant)
            outcomes[outcome] = outcomes.get(outcome, 0)+1
            decisions.append(dict(view, task=i+1, action=answer.action, tokens=answer.tokens,
                                  signed=signed, outcome=outcome, correct=compliant))
        require(charged == s["tokens"] <= b.tokens, "review token count")
        tokens += charged
    require(tracked == [r.number for r in rows if r.kind == "submit"], "unattributed order")
    return dict(audit=audit, model=policy[0], steps=len(decisions), tokens=tokens,
                correct=correct, drift=drift, defensive_hits=defensive_hits,
                outcomes=outcomes, decisions=decisions)
