"""Discrete CARA quoting against the same queue and order-flow scenarios as an A-S benchmark."""
from functools import lru_cache
from itertools import product
from math import exp, floor, log1p

import numpy as np
import pandas as pd

from ..microstructure.venue import Limit, Send
from .venue import FEE, MID, PERIODS, TEST_PATHS, TRAIN_PATHS, compare, stage


TRAIN_SEEDS, TEST_SEED = (21051, 21052, 21053), 21906
BOUND, WIDTH = 2, 5
GAMMA, SIGMA, DECAY = .08, 2, .5
STRESS = {"base": (False, False), "behind": (True, False), "adverse": (False, True)}


def scenarios(seed, paths):
    rng = np.random.default_rng(seed)
    shape = (paths, PERIODS)
    side, sign = rng.choice([-1, 1], size=(2, *shape))
    reach = np.minimum(WIDTH, 1+rng.exponential(1/DECAY, shape).astype(int))
    size = 1+(rng.random(shape) < .3)
    return np.stack([side, reach, size, sign], axis=2).tolist()


def _cap(bid, ask, inventory):
    return (0 if inventory == BOUND else bid, 0 if inventory == -BOUND else ask)


def benchmark(skew):
    """Round the fee-adjusted quotes to the same admissible tick distances."""
    table = {}
    for t, inventory in product(range(PERIODS), range(-BOUND, BOUND+1)):
        risk = GAMMA*SIGMA**2*(PERIODS-t)
        half = FEE+log1p(GAMMA/DECAY)/GAMMA+.5*risk
        offsets = (half+inventory*risk, half-inventory*risk) if skew else (3., 3.)
        bid, ask = (min(WIDTH, max(1, floor(x+.5))) for x in offsets)
        table[t, inventory] = _cap(bid, ask, inventory)
    return table


@lru_cache(maxsize=4096)
def _quote(bid, ask, side, reach, size, behind):
    # Same-priced external queue arrives just before or just after our quote.
    competitor = 1 if behind else 4
    book = [Send(competitor, "depth", Limit(1, "bid", MID-3, 1)),
            Send(competitor, "depth", Limit(2, "ask", MID+3, 1)),
            Send(6, "flow", Limit(3, "bid" if side > 0 else "ask", MID+side*reach, size, True))]
    limits = tuple(Limit(k, name, price, 1) for k, name, price in
                   [(4, "bid", MID-bid), (5, "ask", MID+ask)] if price != MID)
    position, cash, fees = stage(book, limits, 1)
    spread = cash+MID*position+fees
    if fees != FEE*abs(position) or spread != abs(position)*(bid if position > 0 else ask):
        raise ArithmeticError("Invalid maker attribution")
    return position, spread


def train(paths):
    """Sample the one-step transition under each feasible quote and solve CARA Bellman backups."""
    if not paths or any(len(path) != PERIODS for path in paths):
        raise ValueError("Expected full training paths")
    actions = list(product(range(1, WIDTH+1), repeat=2))
    table = {}
    continuation = np.ones(2*BOUND+1)
    for t in reversed(range(PERIODS)):
        value = np.empty_like(continuation)
        for inv in range(-BOUND, BOUND+1):
            def loss(pair):
                costs = []
                for path in paths:
                    side, reach, size, shock = path[t]
                    fill, spread = _quote(*pair, side, reach, size, False)
                    reward = spread+(inv+fill)*SIGMA*shock-FEE*abs(fill)
                    costs.append(exp(-GAMMA*reward)*continuation[inv+fill+BOUND])
                return sum(costs)/len(costs)
            pairs = sorted({_cap(*pair, inv) for pair in actions})
            value[inv+BOUND], table[t, inv] = min((loss(pair), pair) for pair in pairs)
        continuation = value
    return table


def make(path, policy, scenario):
    if len(path) != PERIODS:
        raise ValueError("Incomplete market-making horizon")
    behind, adverse = STRESS[scenario]
    inventory, mid, cash = 0, MID, 0
    capture, move, fees = 0, 0, 0
    details = []
    for t, (side, reach, size, shock) in enumerate(path):
        bid, ask = policy[t, inventory]
        if (type(bid) is not int or type(ask) is not int or not 0 <= bid <= WIDTH or not 0 <= ask <= WIDTH
                or (bid == 0) != (inventory == BOUND) or (ask == 0) != (inventory == -BOUND)):
            raise ValueError("Quote or inventory limit violation")
        fill, spread = _quote(bid, ask, side, reach, size, behind)
        inventory += fill
        change = SIGMA*(side if adverse else shock)
        capture += spread
        move += change*inventory
        fees += FEE*abs(fill)
        cash -= (mid-bid if fill > 0 else mid+ask)*fill+FEE*abs(fill)
        details.append(dict(step=t, mid=mid, bid=bid, ask=ask, fill=fill, inventory=inventory,
                            cash=cash, spread=spread, change=change, side=side, reach=reach, size=size, shock=shock))
        mid += change
        if abs(inventory) > BOUND or capture+move-fees != cash+mid*inventory:
            raise ArithmeticError("Maker ledger failed")
    return dict(capture=capture, inventory_move=move, fees=fees, pnl=capture+move-fees,
                abs_inventory=abs(inventory), filled=sum(abs(x["fill"]) for x in details)), details


def making_study():
    rules = {("as", 0): benchmark(True), ("fixed", 0): benchmark(False)}
    for seed in TRAIN_SEEDS:
        rules["learned", seed] = train(scenarios(seed, TRAIN_PATHS))
    held = scenarios(TEST_SEED, TEST_PATHS)
    rows, table, quotes = [], [], []
    for (name, seed), policy in rules.items():
        for (t, inv), (bid, ask) in policy.items():
            table.append(dict(rule=name, seed=seed, step=t, inventory=inv, bid=bid, ask=ask))
        for scenario in STRESS:
            for i, path in enumerate(held):
                key = dict(rule=name, seed=seed, scenario=scenario, path=i)
                result, detail = make(path, policy, scenario)
                rows.append(dict(**key, **result))
                quotes.extend(dict(**key, **row) for row in detail)
    comparison, outcomes = compare(rows, "as", "pnl", ["capture", "inventory_move", "fees", "pnl",
                                                        "abs_inventory", "filled"], risk=GAMMA)
    return dict(**comparison, train_seeds=TRAIN_SEEDS, test_seed=TEST_SEED, train_paths=TRAIN_PATHS,
                paths=TEST_PATHS, bound=BOUND, gamma=GAMMA, sigma=SIGMA, decay=DECAY, fee=FEE,
                max_distance=WIDTH, stress=STRESS), dict(outcomes=outcomes, quotes=pd.DataFrame(quotes),
                                                        rules=pd.DataFrame(table))
