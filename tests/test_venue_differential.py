"""Compare the event scheduler to a sorted batch of sends and per-price FIFO queues."""
from collections import defaultdict, deque
from dataclasses import astuple
import random

import pytest

from qfe_infra.microstructure.book import replay
from qfe_infra.microstructure.venue import Cancel, Latency, Limit, Send, Timer, simulate


def stream(seed):
    rng = random.Random(seed)
    # A sweep fills one maker before reaching the taker's own order and stopping.
    orders = [Send(0, "a", Limit(1, "ask", 99, 4)), Send(0, "b", Limit(2, "ask", 100, 4)),
              Send(1, "b", Limit(3, "bid", 101, 10, True)), Send(5, "a", Cancel(2)),
              Send(4, "b", Cancel(2)), Send(7, "a", Limit(4, "bid", 100, 1, True)),
              Send(7, "d", Limit(5, "ask", 101, 8)), Send(9, "a", Limit(6, "bid", 101, 3))]
    for oid in range(7, 207):
        who = rng.choice("abcd")
        at = rng.randint(10, 39)
        if rng.random() < .2:
            action = Cancel(rng.randrange(1, oid))
        else:
            ident = 1 if rng.random() < .05 else oid
            action = Limit(ident, rng.choice(("bid", "ask")), rng.randint(94, 106),
                           rng.randint(1, 12), rng.random() < .35)
        orders.append(Send(at, who, action))
    rng.shuffle(orders)
    return orders


def reference(orders, delays, fee):
    queues = {side: defaultdict(deque) for side in ("bid", "ask")}
    owner, left = {}, {}
    history, fills, responses = [(0, ())], [], []

    def record():
        image = tuple((side, p, left[k], k)
                      for side, prices in queues.items()
                      for p in sorted(prices, reverse=side == "bid") for k in prices[p])
        history.append((now, image))

    def ack(who, key, kind, leaves=0, lots=0, price=0):
        responses.append((who, key, now, now+delays[who].response, kind, leaves,
                          len(fills) if lots else 0, lots, price, fee*abs(lots)))

    # Stable ties follow the order of submissions, then their input position.
    arrivals = sorted(((s.send_ns+delays[s.trader].outbound, s.send_ns, i, s)
                       for i, s in enumerate(orders)))
    for now, _, _, send in arrivals:
        who, order = send.trader, send.action
        oid = order.order_id
        if isinstance(order, Cancel):
            if owner.get(oid) == who and left[oid]:
                for prices in queues.values():
                    for queue in prices.values():
                        if oid in queue:
                            queue.remove(oid)
                left[oid] = 0
                record()
                ack(who, oid, "cancelled")
            else:
                ack(who, oid, "cancel_rejected")
            continue
        if oid in owner:
            ack(who, oid, "duplicate_id")
            continue
        owner[oid], left[oid] = who, order.qty
        ack(who, oid, "accepted", order.qty)
        buy = order.side == "bid"
        opposite = queues["ask" if buy else "bid"]
        prices = [p for p in opposite if (p <= order.price if buy else p >= order.price)]
        for price in sorted(prices, reverse=not buy):
            queue = opposite[price]
            while queue and left[oid]:
                head = queue[0]
                if owner[head] == who:
                    ack(who, oid, "self_trade_prevented")
                    left[oid] = 0
                    break
                size = min(left[head], left[oid])
                left[head] -= size
                left[oid] -= size
                if not left[head]:
                    queue.popleft()
                buyer, seller = (who, owner[head]) if buy else (owner[head], who)
                fills.append((len(fills)+1, now, head, oid, buyer, seller, price, size))
                record()
                for k in (head, oid):
                    ack(owner[k], k, "fill", left[k], size if owner[k] == buyer else -size, price)
        if left[oid] and order.ioc:
            left[oid] = 0
            ack(who, oid, "expired")
        if left[oid]:
            queues[order.side][order.price].append(oid)
            record()
            ack(who, oid, "resting", left[oid])
    return arrivals, history, fills, sorted(responses, key=lambda row: row[3])


@pytest.mark.parametrize("seed", [2003, 2004, 2005, 2006])
def test_fifo_partial_ioc_cancel_and_delayed_private_ledgers(seed):
    delays = dict(a=Latency(0, 3, 0), b=Latency(2, 0, 3), c=Latency(4, 2, 1), d=Latency(1, 3, 4))
    orders = stream(seed)
    timers = [Timer(t, who, lambda _: ()) for t in range(48) for who in delays]
    out = simulate(delays, orders, timers=timers, fee=2, mark=100)
    arrivals, history, fills, responses = reference(orders, delays, 2)
    assert [astuple(f) for f in out.fills] == fills
    assert [astuple(r) for r in out.responses] == responses
    assert {r[4] for r in responses} == {"accepted", "fill", "duplicate_id", "self_trade_prevented",
                                        "cancel_rejected", "cancelled", "resting", "expired"}
    assert [(row["arrival_ns"], row["trader"], row["order_id"]) for row in out.requests] == [
        (at, cmd.trader, cmd.action.order_id) for at, _, _, cmd in arrivals]
    assert [(v.now, v.trader) for v in out.observations] == [(x.at_ns, x.trader) for x in timers]
    assert [(v.message.exchange_ns, tuple(astuple(e) for e in v.orders))
            for v in replay(out.tape, "L3")] == history
    for local in out.observations:
        who, t = local.trader, local.now
        delay = delays[who]
        if t < delay.feed:
            assert local.book is None
        else:
            n = max(i for i, (at, _) in enumerate(history) if at+delay.feed <= t)
            assert local.book.message.seq == n
            assert local.book.message.receive_ns == history[n][0]+delay.feed
            assert tuple(astuple(e) for e in local.book.orders) == history[n][1]
        assert [astuple(r) for r in local.reports] == [r for r in responses if r[0] == who and r[3] <= t]
        owned = [(price, n if buyer == who else -n) for _, at, _, _, buyer, seller, price, n in fills
                 if who in (buyer, seller) and at+delay.response <= t]
        fees = 2*sum(abs(n) for _, n in owned)
        cash = -sum(price*n for price, n in owned)-fees
        position = sum(n for _, n in owned)
        assert (local.cash, local.position) == (cash, position)
        if t == 47:
            assert out.accounts[who] == dict(position=position, cash=cash, fees=fees, equity=cash+100*position)
