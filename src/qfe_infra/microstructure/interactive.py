"""Paired synthetic book experiments. All arms submit new orders to the same venue model."""
from dataclasses import asdict

import numpy as np
import pandas as pd

from .venue import Latency, Limit, Send, Timer, simulate


ROUNDS = 8
TARGET = 24
MARK = 10000
LATENCY = dict(depth=Latency(0, 0, 0), outside=Latency(1, 1, 1), buyer=Latency(2, 2, 3),
               replenisher=Latency(1, 2, 1), observer=Latency(0, 0, 0))


def _buyer(rule):
    def decide(local):
        # At t+4 all earlier replies have arrived, but not this round's competing buy.
        step = local.now//20
        remaining = TARGET-local.position
        if rule == "absent" or not remaining:
            return ()
        price, lots = local.book.asks[0]
        if step == ROUNDS-1:
            size = remaining
        elif rule == "fixed":
            size = TARGET//ROUNDS
        else:
            # Take visible cheap depth up to six lots, else buy one. Keep the final target fixed.
            size = min(6, lots) if price == MARK+1 else 1
        return (Limit(100+step, "bid", MARK+7, min(remaining, size), ioc=True),)
    return decide


def _replenish(local):
    """Restore two lots inside a wide spread after observed depletion."""
    if local.book.asks[0][0] > MARK+1:
        return (Limit(200+local.now//20, "ask", MARK+1, 2),)
    return ()


def book_session(supply, demand, rule):
    """Identical external supply and demand schedules, endogenous quotes and executions."""
    if rule not in ("absent", "fixed", "adaptive"):
        raise ValueError("Unknown book policy")
    if any(len(x) != ROUNDS or any(type(q) is not int or not 1 <= q <= 6 for q in x)
           for x in (supply, demand)):
        raise ValueError("Expected eight integer shocks in 1..6")
    # More than enough outer depth to fill all demand in every arm.
    orders = [Send(0, "depth", Limit(1, "bid", MARK-1, 100)),
              Send(0, "depth", Limit(2, "ask", MARK+7, 100))]
    timers = []
    for step, (offer, buy) in enumerate(zip(supply, demand, strict=True)):
        t = 20*step
        orders.append(Send(t, "depth", Limit(10+step, "ask", MARK+1, offer)))
        orders.append(Send(t+7, "outside", Limit(30+step, "bid", MARK+7, buy, True)))
        timers.extend([Timer(t+4, "buyer", _buyer(rule)), Timer(t+10, "replenisher", _replenish),
                       Timer(t+10, "observer", lambda local: ())])
    session = simulate(LATENCY, orders, timers=timers, mark=MARK, fee=1)
    if (session.accounts["buyer"]["position"] != (0 if rule == "absent" else TARGET)
            or session.accounts["outside"]["position"] != sum(demand)):
        raise ArithmeticError("Unexpected unfilled demand")
    return session


def book_study():
    seed, paths = 2004, 32
    rng = np.random.default_rng(seed)
    outcomes, quotes, shocks, details = [], [], [], {}
    for path in range(paths):
        supply, demand = rng.integers(1, 7, size=(2, ROUNDS)).tolist()
        shocks.extend(dict(path=path, step=i, supply=s, demand=d)
                      for i, (s, d) in enumerate(zip(supply, demand, strict=True)))
        for rule in ("absent", "fixed", "adaptive"):
            run = book_session(supply, demand, rule)
            if path == 0:
                for key, table in run.tables().items():
                    details.setdefault(key, {})[rule] = table
            key = dict(path=path, rule=rule)
            views = [obs.book for obs in run.observations if obs.trader == "observer"]
            mids = []
            for step, v in enumerate(views):
                bid, ask = v.bids[0][0], v.asks[0][0]
                mids.append((bid+ask)/2)
                quotes.append(dict(**key, step=step, bid=bid, ask=ask, displayed_ask=v.asks[0][1],
                                   spread=ask-bid, mid=mids[-1]))
            buyer = run.accounts["buyer"]
            slippage = sum(f.qty*(f.price-MARK) for f in run.fills if f.buyer == "buyer")
            shortfall = slippage+buyer["fees"]
            if shortfall != -buyer["equity"]:
                raise ArithmeticError("Implementation shortfall mismatch")
            outcomes.append(dict(**key, buyer_lots=buyer["position"], net_cost=shortfall,
                                 outside_cost=-run.accounts["outside"]["equity"],
                                 replenisher_fills=-run.accounts["replenisher"]["position"],
                                 mean_mid=np.mean(mids)))
    df = pd.DataFrame(outcomes).set_index(["path", "rule"])
    base = df.xs("absent", level="rule")
    for name in ("mean_mid", "outside_cost", "replenisher_fills"):
        df[name+"_change"] = df[name]-base[name].reindex(df.index, level="path")
    cost = df.net_cost.unstack()
    gap = cost.adaptive-cost.fixed
    summary = dict(kind="synthetic FIFO", seed=seed, paths=paths, target=TARGET,
                   rounds=ROUNDS, mark=MARK, fee_per_lot=1, latency_ns={k: asdict(v) for k, v in LATENCY.items()},
                   units="ticks, lots and nanoseconds", detail_path=0, adaptive_minus_fixed=gap.mean(),
                   paired_se=gap.sem(), means=df.groupby(level="rule").mean().T.to_dict())
    tables = {f"first_{k}": pd.concat(v, names=["rule", "row"]) for k, v in details.items()}
    return summary, dict(outcomes=df, quotes=pd.DataFrame(quotes).set_index(["path", "rule", "step"]),
                         shocks=pd.DataFrame(shocks).set_index(["path", "step"]), **tables)
