"""CE20. Two competing firms with sunk entry costs, discrete prices and persistent market size."""
from itertools import product

import numpy as np

from .structural import array, benchmark, require
from .transmission import demand


def calibration():
    return dict(periods=4, size=[5., 18.], transition=[[.75, .25], [.2, .8]], discount=.95,
                quality=[2.3, 2.1], cost=[1., 1.15], menu=[[1.8, 1.95, 2.1], [1.85, 2., 2.15]],
                weights=[.4, .6], sensitivity=[1.4, 2.2], outside=[0., .2],
                entry=[.55, .68], fixed=[.65, .78], tol=1e-12)


def verify(p, rows):
    """Rebuild market shares, best replies and values independently for every subgame."""
    n = len(p["size"])
    states = list(product(range(4), range(n)))
    require(len(rows) == len(states)*p["periods"], "Missing pricing subgames")
    menu = [range(len(m)+1) for m in p["menu"]]
    actions = list(product(*menu))
    profits = {}
    for a in actions:
        mask = np.greater(a, 0)
        prices = np.array([m[i-1] for m, i in zip(p["menu"], a, strict=True)])
        # The masked offer has no demand, irrespective of its placeholder price.
        r = demand(prices, p["quality"], weights=p["weights"], sensitivity=p["sensitivity"],
                   outside=p["outside"], feasible=[mask]*len(p["weights"]))
        profits[a] = ((prices-p["cost"])*r["shares"], int(mask[0])+2*int(mask[1]))
    transition = np.array(p["transition"])
    values = np.zeros((4, n, 2))
    errors, policies, gains = [], {}, []
    for t in range(p["periods"], 0, -1):
        current = np.zeros_like(values)
        for prior, z in states:
            row = rows[len(errors)]
            require((row["period"], row["prior"], row["regime"]) == (t, prior, z),
                    "Unexpected state in pricing game")
            candidate = tuple(row["actions"])
            active = np.array([prior % 2, prior // 2], dtype=bool)
            costs = p["fixed"] + (~active)*p["entry"]
            payoff = {}
            for a, (margins, status) in profits.items():
                cash = p["size"][z]*margins - costs*np.greater(a, 0)
                payoff[a] = p["discount"]*(cash + transition[z] @ values[status])
            equilibria = []
            for a in actions:
                gain = max(payoff[b][i]-payoff[a][i] for i in (0, 1) for b in actions if b[1-i] == a[1-i])
                if gain <= p["tol"]:
                    equilibria.append(a)
                if a == candidate:
                    gains.append(gain)
            require(equilibria and equilibria[0] == candidate and row["count"] == len(equilibria),
                    "Invalid equilibrium or selection")
            current[prior, z] = payoff[candidate]
            errors.append(max(abs(array(row["values"], (2,))-payoff[candidate])))
            policies[t, prior, z] = candidate
        values = current

    # Forward path enumeration starts with neither firm active and the low-demand regime.
    expected = np.zeros(2)
    for suffix in product(range(n), repeat=p["periods"]-1):
        status, probability, previous = 0, 1., 0
        for t, z in enumerate((0, *suffix), 1):
            if t > 1:
                probability *= transition[previous, z]
            a = policies[t, status, z]
            margin, new_status = profits[a]
            active = np.array([status % 2, status // 2], dtype=bool)
            cash = p["size"][z]*margin - np.greater(a, 0)*(p["fixed"] + (~active)*p["entry"])
            # Add the whole path with its unconditional weight at the final node.
            if t == 1:
                value = np.zeros(2)
            value += p["discount"]**t*cash
            previous, status = z, new_status
        expected += probability*value
    forward = max(abs(expected-values[0, 0]))
    require(max(*errors, forward) < 1e-10, "Pricing game valuation error")
    return dict(max_gain=max(gains), max_value_error=max(errors), forward_error=forward,
                low_entry_values=expected.tolist(), multiple=sum(r["count"] > 1 for r in rows))


def industry_game(**runtime):
    """Run the Julia equilibrium benchmark, checking all incumbent and entrant deviations."""
    units = dict(price="currency per unit", size="potential unit purchases per period",
                 profit="currency per period", entry="one-off cost on entering")
    return benchmark("industry_game", units, calibration(), verify, **runtime)
