"""Synthetic two-venue parent execution. Learn child size and route on sampled market transitions."""
from functools import lru_cache

import numpy as np
import pandas as pd

from ..microstructure.venue import Limit, Send
from .venue import FEE, MID, PERIODS, TEST_PATHS, TRAIN_PATHS, compare, stage


TARGET, PENALTY = 12, 8
TRAIN_SEEDS, TEST_SEED = (21044, 21045, 21046), 21907
# Known before the parent starts. Each route also offers one outer lot per period.
NEAR = np.array([[1, 2], [3, 2], [2, 4], [2, 1]])
FORECAST = NEAR.sum(axis=1)+2
STRESS = {"base": (0, 2), "latency": (4, 2), "impact": (0, 7)}


def scenarios(seed, paths):
    rng = np.random.default_rng(seed)
    near = NEAR + rng.integers(-1, 2, (paths, PERIODS, 2))*(NEAR > 1)
    demand = rng.integers(0, 3, near.shape)
    change = rng.choice([-1, 1], size=(paths, PERIODS))
    return np.concatenate([near, demand, change[:, :, None]], axis=2).tolist()


@lru_cache(maxsize=4096)
def _route(venue, qty, near, rival, delay, impact):
    """IOC may walk the second level. Tick translation leaves the matching rule invariant."""
    touch = MID+1+venue
    book = [Send(0, "depth", Limit(1, "ask", touch, near)),
            Send(0, "depth", Limit(2, "ask", touch+impact, 1))]
    if rival:
        book.append(Send(5, "flow", Limit(3, "bid", MID+10, rival, True)))
    limits = (Limit(4, "bid", MID+10, qty, True),) if qty else ()
    filled, cash, fees = stage(book, limits, 1+venue+delay)
    if not 0 <= filled <= qty or fees != FEE*filled:
        raise ArithmeticError("Invalid child fill")
    return filled, -cash-MID*filled


def train(paths):
    """Sampled Bellman minimization over quantities and routes, including a wait action."""
    if not paths or any(len(path) != PERIODS for path in paths):
        raise ValueError("Expected full training paths")
    left = np.arange(TARGET+1)
    value = PENALTY*left
    policy = np.zeros((PERIODS, TARGET+1, 2), dtype=int)
    for t in reversed(range(PERIODS)):
        costs = np.full((TARGET+1, 2, TARGET+1), np.inf)
        for route, size in np.ndindex(2, TARGET+1):
            samples = []
            for path in paths:
                row = path[t]
                filled, cost = _route(route, size, row[route], row[2+route], *STRESS["base"])
                rest = left[size:]-filled
                samples.append(cost+rest*row[4]+value[rest])
            costs[size:, route, size] = np.mean(samples, axis=0)
        # Different child sizes can exhaust exactly the same liquidity.
        # Resolve equal expected costs by venue then smallest size.
        best = costs.reshape(TARGET+1, -1).round(12).argmin(axis=1)
        policy[t] = np.column_stack(np.divmod(best, TARGET+1))
        value = costs.min(axis=(1, 2))
    return policy


def schedule(weights):
    """Route to the larger forecast and catch up to the cumulative schedule after missed fills."""
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (PERIODS,) or not np.isfinite(weights).all() or weights.min() <= 0:
        raise ValueError("Expected one positive forecast per interval")
    cumulative = np.rint(TARGET*np.cumsum(weights)/np.sum(weights)).astype(int)
    policy = np.zeros((PERIODS, TARGET+1, 2), dtype=int)
    policy[:, :, 0] = NEAR.argmax(axis=1)[:, None]
    policy[:, :, 1] = np.maximum(0, cumulative[:, None]-TARGET+np.arange(TARGET+1))
    return policy


def execute(path, policy, scenario):
    if len(path) != PERIODS:
        raise ValueError("Incomplete execution horizon")
    delay, impact = STRESS[scenario]
    left, mid, cash, fees, cost = TARGET, MID, 0, 0, 0
    details = []
    for t, (a, b, rival_a, rival_b, move) in enumerate(path):
        route, size = policy[t, left].tolist()
        if type(size) is not int or not 0 <= size <= left or type(route) is not int or route not in (0, 1):
            raise ValueError("Invalid parent instruction")
        fill, paid = _route(route, size, (a, b)[route], (rival_a, rival_b)[route], delay, impact)
        left -= fill
        cash -= paid+mid*fill
        fees += FEE*fill
        cost += paid+left*move
        details.append(dict(step=t, route=route, requested=size, filled=fill, remaining=left, cash=cash,
                            arrival_ns=20*t+3+route+delay if size else None, mid=mid, delta=move,
                            near_a=a, near_b=b, rival_a=rival_a, rival_b=rival_b))
        mid += move
    opportunity = left*(mid-MID)
    slippage = -cash-(TARGET-left)*MID-fees
    if cost != slippage+fees+opportunity:
        raise ArithmeticError("Shortfall or deadline mismatch")
    return dict(filled=TARGET-left, unfilled=left, completed=int(not left), slippage=slippage, fees=fees,
                opportunity=opportunity, shortfall=cost, objective=cost+PENALTY*left), details


def execution_study():
    rules = {("twap", 0): schedule(np.ones(PERIODS)), ("vwap", 0): schedule(FORECAST)}
    for seed in TRAIN_SEEDS:
        rules["learned", seed] = train(scenarios(seed, TRAIN_PATHS))
    held = scenarios(TEST_SEED, TEST_PATHS)
    rows, table, orders = [], [], []
    for (name, seed), policy in rules.items():
        for t, left in np.ndindex(PERIODS, TARGET+1):
            route, size = policy[t, left]
            table.append(dict(rule=name, seed=seed, step=t, remaining=left, route=route, size=size))
        for scenario in STRESS:
            for i, path in enumerate(held):
                key = dict(rule=name, seed=seed, scenario=scenario, path=i)
                result, detail = execute(path, policy, scenario)
                rows.append(dict(**key, **result))
                orders.extend(dict(**key, **row) for row in detail)
    comparison, outcomes = compare(rows, "twap", "shortfall",
                                   ["filled", "unfilled", "completed", "slippage", "fees",
                                    "opportunity", "shortfall", "objective"])
    return dict(**comparison, train_seeds=TRAIN_SEEDS, test_seed=TEST_SEED, train_paths=TRAIN_PATHS,
                paths=TEST_PATHS, forecast=FORECAST.tolist(), near=NEAR.tolist(), quantity=TARGET,
                side="buy", deadline_ns=70, penalty=PENALTY, fee=FEE, stress=STRESS), dict(
                    outcomes=outcomes, orders=pd.DataFrame(orders), rules=pd.DataFrame(table))
