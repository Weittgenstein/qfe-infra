"""Parent orders routed to independently replenished, public price-time books."""
from dataclasses import dataclass
from math import isfinite

import pandas as pd

from ..datasets.models import identifier, instant
from ..microstructure.venue import Latency, Limit, Send, simulate
from .account import Account, Intent, integer
from .audit import audit


@dataclass(frozen=True)
class Liquidity:
    """Known opening volume profile, quoted spreads and impact, in lots and cents."""
    depth: int
    profile: tuple[int, ...] = (2, 5, 3)
    spread: int = 1
    impact: int = 2

    def __post_init__(self):
        integer(self.depth)
        integer(self.spread)
        integer(self.impact, 1)
        if not self.profile or not isinstance(self.profile, tuple):
            raise ValueError("Expected a nonempty volume profile")
        for value in self.profile:
            integer(value, 1)


def net_orders(positions, sleeves):
    """Net signed lot changes against current holdings before a common risk review."""
    net = {}
    for deltas in sleeves:
        for k, n in deltas.items():
            if type(n) is not int:
                raise ValueError("Expected signed integer lots")
            net[k] = net.get(k, 0)+n
    targets = {identifier(k): integer(positions.get(k, 0))+n for k, n in net.items() if n}
    return Intent("REBALANCE", targets) if targets else Intent("HOLD")


def _profile(n, weights):
    # Preserve total quantity. Allocate residual units by nearest cumulative lot.
    scale = sum(weights)
    cum = before = 0
    lots = []
    for w in weights:
        cum += w
        end = (2*n*cum+scale)//(2*scale)
        lots.append(end-before)
        before = end
    return lots


def _books(liquidity):
    """Opening depth forecast by window, venue and price level."""
    for t, volume in enumerate(_profile(liquidity.depth, liquidity.profile)):
        for venue, size in enumerate(_profile(volume, (3, 2))):
            first = liquidity.spread + venue
            near, far = _profile(size, (2, 1))
            yield t, venue, ((first, near), (first+liquidity.impact, far))


def _cheapest(liquidity, n):
    """Exact minimum expected spread plus impact with deterministic capacities."""
    levels = sorted((cost, t, venue, size) for t, venue, book in _books(liquidity)
                    for cost, size in book)
    plan, total = {}, 0
    for cost, t, venue, size in levels:
        fill = min(size, n)
        plan[t, venue] = plan.get((t, venue), 0) + fill
        total += cost*fill
        n -= fill
    return plan, total


def capacity_intent(book, targets, edge, liquidity, *, fee=1):
    """Maximize expected implementation gain on a long-only path to a target.

    Each stock's edge is a signed forecast of price change in cents per share.
    Independent linear gains, no cross-impact. Approval and funding remain separate.
    """
    integer(fee)
    deltas = {}
    for k, n in targets.items():
        if k in book.puts:
            raise ValueError("Supply stock price changes only")
        change = integer(n)-book.positions.get(k, 0)
        direction = 1 if change > 0 else -1
        if not isfinite(edge[k]):
            raise ValueError("Nonfinite expected change")
        beneficial = sum(size for _, _, levels in _books(liquidity[k]) for cost, size in levels
                         if edge[k]*direction > cost+fee)
        deltas[k] = direction*min(abs(change), beneficial)
    return net_orders(book.positions, [deltas])


def _match(levels, sign, mid, order_size, limit, latency_us, competing):
    """Only the existing venue matches. Commission is charged once by custody."""
    side, passive = ("bid", "ask") if sign > 0 else ("ask", "bid")
    zero = Latency(0, 0, 0)
    clocks = {"market": zero, "rival": zero, "self": Latency(latency_us*1000, 0, 2000)}
    requests = [Send(0, "market", Limit(i, passive, mid+sign*cost, size))
                for i, (cost, size) in enumerate(levels, 1) if size and mid+sign*cost > 0]
    if competing:
        requests.append(Send(5000, "rival", Limit(3, side, limit, competing, True)))
    requests.append(Send(1000, "self", Limit(4, side, limit, order_size, True)))
    venue = simulate(clocks, requests, mark=mid)
    return [r for r in venue.responses if r.trader == "self" and r.kind == "fill"]


def _child(book, symbol, at, levels, requested, mid, fee, delay, rival):
    side = 1 if requested > 0 else -1
    multiple = book.multiplier(symbol)
    limit = max(1, mid+side*levels[-1][0])
    qty = abs(requested)
    if side > 0:
        qty = min(qty, book.buy_capacity(symbol, limit))
    elif limit*multiple < fee:
        qty = 0
    if not qty or not mid:
        return dict(order=None, requested=requested, submitted=0, quantity=0, cost=0)
    order = book.submit(symbol, side*qty, limit, at+pd.Timedelta(microseconds=1))
    filled = cost = 0
    for r in _match(levels, side, mid, qty, limit, delay, rival):
        book.receive(order, f"{order}/{r.match}", r.lots, r.price, at+pd.Timedelta(r.exchange_ns, "ns"),
                     at+pd.Timedelta(r.receive_ns, "ns"))
        filled += r.lots
        cost += abs(r.lots)*fee + (r.price-mid)*r.lots*multiple
    if abs(filled) != qty:
        book.cancel(order, at+pd.Timedelta(microseconds=3+delay))
    return dict(order=order, requested=requested, submitted=side*qty, quantity=filled, cost=cost)


def execute(book, intent, *, decision_at, open_at, close_prices, open_prices, depth,
            rule="twap", fee=1, latency_us=1, rival=0, deadline_prices=None):
    """One simulated rebalance. Prices are cents at the decision close and later open.

    Depth is a per-asset opening forecast (integer lots or Liquidity). Rival flow
    consumes depth after five microseconds per venue. Deadline marks enter only
    the opportunity-cost report. Sell parents precede buys, then sort by symbol.
    """
    start, now = instant(decision_at), instant(open_at)
    if start >= now or rule not in ("twap", "vwap", "optimal"):
        raise ValueError("Invalid execution clock or rule")
    integer(fee)
    integer(latency_us)
    integer(rival)
    if latency_us > 10**6 or rival >= 2**63:
        raise ValueError("Unsupported venue clock or size")
    terminal = open_prices if deadline_prices is None else deadline_prices
    books = {}
    count = 0
    for k, target in intent.targets.items():
        if target == book.positions.get(k, 0):
            continue
        liq = depth[k] if isinstance(depth[k], Liquidity) else Liquidity(depth[k])
        books[k] = liq
        integer(open_prices[k], int(k not in book.puts))
        integer(terminal[k], int(k not in book.puts))
        if max(liq.depth, open_prices[k]+liq.spread+liq.impact+1, target) >= 2**63:
            raise ValueError("Unsupported venue price or size")
        count += 2*len(liq.profile)
    tick = pd.Timedelta(microseconds=latency_us+10)
    finish = now+count*tick
    if any(finish >= instant(book.puts[k].expiry)
           for k in set(book.positions) | set(books) if k in book.puts):
        raise ValueError("Schedule crosses expiry")
    mark_hedges = (book.mandate.max_premium is not None
                   and any(k in book.puts and q > book.positions.get(k, 0)
                           for k, q in intent.targets.items()))
    if mark_hedges:
        for k in book.positions.keys() & book.puts.keys():
            integer(open_prices[k])
    changes = book.approve(intent, start, close_prices, fee=fee)
    action = book.events[-1]["action"]
    if changes and mark_hedges:
        book.mark_hedges(now, open_prices)
    rows, parents = [], []
    for k in sorted(changes, key=lambda name: (changes[name] > 0, name)):
        n = abs(changes[k])
        sign = 1 if changes[k] > 0 else -1
        liquidity = books[k]
        weights = liquidity.profile if rule == "vwap" else (1,)*len(liquidity.profile)
        schedule = _profile(n, weights)
        optimal, _ = _cheapest(liquidity, n)
        filled = cost = 0
        for t, route, levels in _books(liquidity):
            requested = optimal[t, route] if rule == "optimal" else sum(schedule[:t+1])-filled
            # TWAP and forecast VWAP sweep the lower spread venue first, then catch up.
            if requested:
                row = _child(book, k, now, levels, sign*requested, open_prices[k], fee,
                             latency_us+route, rival)
                rows.append(dict(symbol=k, window=t, venue=route, **row))
                filled += abs(row["quantity"])
                cost += row["cost"]
            now += tick
        multiple = book.multiplier(k)
        gap = sign*filled*(open_prices[k]-close_prices[k])*multiple
        opportunity = sign*(n-filled)*(terminal[k]-close_prices[k])*multiple
        parents.append(dict(symbol=k, requested=changes[k], filled=filled, unfilled=n-filled,
                            shortfall=gap+cost+opportunity, gap=gap, trading_cost=cost,
                            opportunity=opportunity, fees=fee*filled))
    book.end(now)
    fields = ("filled", "unfilled", "fees", "shortfall", "opportunity", "gap", "trading_cost")
    return dict(action=action, parents=parents, children=rows,
                **{f: sum(p[f] for p in parents) for f in fields})


def execution_study():
    """Hold the parent fixed across schedules, then allow liquidity to change the target."""
    rows = []
    for total, delay, edge in ((30, 1, 10), (30, 8, 10), (18, 1, 10), (30, 1, 2.5)):
        for strategy in ("twap", "vwap", "optimal", "feedback"):
            book = Account(500_000)
            depth = {"A": Liquidity(total)}
            target = {"A": 24}
            feedback = strategy == "feedback"
            intent = (capacity_intent(book, target, {"A": edge}, depth)
                      if feedback else Intent("REBALANCE", target))
            result = execute(book, intent, decision_at="2024-01-02T21:00Z",
                             open_at="2024-01-03T14:30Z", close_prices={"A": 10000},
                             open_prices={"A": 10000}, deadline_prices={"A": 10008},
                             depth=depth, latency_us=delay, rival=2,
                             rule="optimal" if feedback else strategy)
            audit(book)
            rows.append(dict(depth=total, latency_us=delay, edge=edge, strategy=strategy,
                             requested=sum(intent.targets.values()), filled=result["filled"],
                             shortfall=result["shortfall"], trading_cost=result["trading_cost"],
                             net_gain=book.nav({"A": 10008})-book.initial))
    return rows
