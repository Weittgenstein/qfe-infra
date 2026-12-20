"""Independent account reconstruction and the bridge to Phase 21D strategy books."""
from collections import defaultdict
from dataclasses import asdict, dataclass

from ..accounts import sleeves
from ..accounts.common import CENT, Execution
from ..accounts.equity import Balance, Session
from ..event import OrderEvent
from ..experiments.archive import digest
from .contract import Conflict, Order, Snapshot
from .feed import Delivery, admit


def require(condition, label):
    if not condition:
        raise Conflict(f"Paper reconciliation failed: {label}")


@dataclass(frozen=True)
class Ledger:
    nav: int
    working: tuple[str, ...]
    closes: tuple[dict, ...]
    fills: int
    cancelled: int
    rejected: int


def _admission(prices, positions, cash, batch):
    """Independently value pending exposures and conservative reservations in cents."""
    nav = cash+sum(prices[s]*q for s, q in positions.items())
    values = {s: positions.get(s, 0)*p for s, p in prices.items()}
    reserved = 0
    for order in batch:
        cost = order.signed*prices[order.symbol]
        values[order.symbol] += cost
        reserved += max(0, cost+int(sleeves.FEES.commission(abs(order.signed))*100))
    if min(values.values()) < 0:
        return "shares_limit"
    if reserved > cash:
        return "cash_limit"
    if sum(values.values()) > 48*nav//100:
        return "gross_limit"
    if max(values.values()) > 42*nav//100:
        return "symbol_limit"
    return ""


def audit(snapshot: Snapshot) -> Ledger:
    """Replay every incremental notice. Positions, fees and terminal state must balance."""
    snap = Snapshot.model_validate(snapshot)
    by_frame = defaultdict(list)
    for seq, update in enumerate(snap.updates, 1):
        require(update.seq == seq and update.frame_seq <= len(snap.frames), "notification sequence")
        require(seq == 1 or snap.updates[seq-2].frame_seq <= update.frame_seq, "notification clock")
        by_frame[update.frame_seq].append(update)
    orders = {o.client_id: o for o in snap.orders}
    require(len(orders) == len(snap.orders), "duplicate order")
    cash, fees, nav = snap.initial_cash, 0, snap.initial_cash
    positions = defaultdict(int)
    opened, seen, working, closes = None, [], {}, []
    fills = cancelled = rejected = 0
    for i, frame in enumerate(snap.frames):
        notification = Delivery(frame=frame, received_at=frame.at)
        require(admit(snap.frames[:i], notification, as_of=frame.at, max_age_seconds=1) == "accepted",
                "market history")
        prices, capacity, daily = dict(frame.prices), dict(frame.capacity), []
        if frame.kind == "open":
            opened = frame
        batch, partial = set(), None
        for event in by_frame[frame.seq]:
            key = event.client_id
            require(key in orders and partial in (None, key), "orphan notification")
            o = orders[key]
            symbol, q = o.symbol, o.signed
            require(symbol in prices, "unknown symbol")
            if event.status in ("accepted", "rejected"):
                require(frame.kind == "close" and frame.seq == o.frame_seq and symbol not in batch
                        and not (seen and snap.updates[event.seq-2].reason == "halted"),
                        "submission clock")
                require(event.reason == _admission(prices, positions, cash, [*working.values(), o]),
                        "risk disposition")
                seen.append(o)
                batch.add(symbol)
                if event.status == "accepted":
                    working[key] = o
                else:
                    rejected += 1
                continue
            require(working and key == next(iter(working)), "order lifecycle")
            if event.status == "cancelled" and event.reason == "halted":
                require(snap.stopped and frame.kind == "close" and frame.seq == len(snap.frames)
                        and partial is None, "stop")
            else:
                require(frame.kind == "open" and frame.seq == o.frame_seq+1, "execution clock")
                amount = min(abs(q), capacity.get(symbol, abs(q)))
                signed = amount if q > 0 else -amount
                fee = sleeves.FEES.commission(amount) if amount else 0
                change = signed*prices[symbol]+int(fee*100)
                if event.status == "cancelled":
                    if partial or not amount:
                        require(event.reason == "capacity", "capacity cancellation")
                    else:
                        require((cash < change and event.reason == "cash_limit") or
                                (positions[symbol]+signed < 0 and event.reason == "shares_limit"),
                                "unexplained cancellation")
                    partial = None
                else:
                    require(partial is None and event.status == ("filled" if signed == q else "partial")
                            and event.price == prices[symbol] and event.signed == signed
                            and event.fee == int(fee*100), "fill economics")
                    cash -= change
                    positions[symbol] += signed
                    fees += event.fee
                    require(cash >= 0 and positions[symbol] >= 0, "unfunded execution")
                    fills += 1
                    daily.append((o, event))
                    if signed != q:
                        partial = key
                        continue
            cancelled += event.status == "cancelled"
            del working[key]
        nav = cash + sum(q*prices[s] for s, q in positions.items())
        if frame.kind == "open":
            require(not working and partial is None, "unsettled opening")
            opening_fills = daily
        else:
            closes.append(dict(opening=opened, closing=frame, fills=opening_fills, cash=cash, nav=nav,
                               positions={s: q for s, q in positions.items() if q}))
    require(tuple(seen) == snap.orders and not (working and snap.stopped), "order journal")
    require((cash, fees) == (snap.cash, snap.fees), "cash and fees")
    require(tuple(sorted((s, q) for s, q in positions.items() if q)) == snap.positions, "holdings")
    return Ledger(nav, tuple(working), tuple(closes), fills, cancelled, rejected)


def _execution(day, close, order, event):
    leg = OrderEvent(order.client_id, "paper", order.symbol, close, "MKT", abs(order.signed),
                     "BUY" if order.signed > 0 else "SELL")
    return Execution(day, leg, 1, abs(event.signed), event.price*CENT, event.fee*CENT)


def requests(mid, frame, proposal):
    """Sells enter the broker before buys. Never fund close submissions with future sales."""
    batch = sorted(sleeves.orders_for(proposal), key=lambda o: o.direction == "BUY")
    return tuple(Order(client_id=digest([mid, frame.seq, o.symbol]), symbol=o.symbol, frame_seq=frame.seq,
                       signed=o.quantity if o.direction == "BUY" else -o.quantity) for o in batch)


def request_key(mid, frame, ctx):
    return digest(["paper.v1", mid, frame.seq, frame.model_dump(mode="json"), asdict(ctx)])


def portfolio(mid, snapshot, ledger, decisions):
    """Rebuild only from observed fills, including rejected and partial market orders."""
    sessions, history, expected, prior_plan = [], [], [], None
    context = None
    records = iter(decisions)
    for i, row in enumerate(ledger.closes):
        frame = row["closing"]
        session = Session(frame.day, {s: p*CENT for s, p in row["opening"].prices},
                          {s: p*CENT for s, p in frame.prices})
        sessions.append(session)
        prior = history[-1] if history else sleeves._initial(snapshot.initial_cash*CENT, len(frame.prices))
        fills = tuple(_execution(frame.day, snapshot.frames[o.frame_seq-1].at, o, event) for o, event in row["fills"])
        books = sleeves._open(prior, prior_plan, session, fills, row["cash"])
        require(sum(b.nav for b in books) == row["nav"] and sum(b.transfer for b in books) == 0
                and sum(b.fees for b in books) == sum(int(f.fee*100) for f in fills), "book settlement")
        for j, (symbol, _) in enumerate(frame.prices):
            require(sum(b.positions[j] for b in books) == row["positions"].get(symbol, 0), "book shares")
        history.append(books)
        prior_plan = None
        if i < 10 or i % 5:
            continue
        cash, nav = row["cash"]*CENT, row["nav"]*CENT
        balance = Balance(cash, nav-cash, 0, 0, nav, nav-cash, 0, 0)
        ctx = sleeves._context(history, sessions[-11:], balance, tuple(b.positions for b in books))
        record = next(records, None)
        if record is None:
            require(frame.seq == len(snapshot.frames), "missing close decision")
            context = ctx
            break
        prior_plan = sleeves.plan(ctx, record["rule"])
        if "intent" in record:
            intent = record["intent"]
            require(intent["rule"] == record["rule"] and intent["as_of"] == ctx.day
                    and intent["request"] == request_key(mid, frame, ctx), "intent binding")
        require(record["frame_seq"] == frame.seq and digest(asdict(prior_plan)) == record["plan_sha256"]
                and record["rejection"] == prior_plan.rejection, "frozen allocation")
        expected.extend(requests(mid, frame, prior_plan))
    require(next(records, None) is None and tuple(expected[:len(snapshot.orders)]) == snapshot.orders,
            "unexpected orders or decisions")
    missing = expected[len(snapshot.orders):]
    require(not missing or missing[0].frame_seq == len(snapshot.frames), "skipped submissions")
    return context, tuple(missing), history
