"""A small, exactly enumerable investment and hedge problem with proportional lot fees."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb, exp, fsum, log

import numpy as np
import pandas as pd

from ..numeric import finite_real as _real
from .account import Account, Intent, Put, integer
from .audit import audit


# A four-way physical transition. The index and the issuer have separate innovations.
_SHOCKS = tuple(product((-1, 1), repeat=2))
_METHODS = ("buy_hold", "periodic", "band", "myopic", "mpc", "sampled_q", "dynamic")


@dataclass(frozen=True)
class HedgeTree:
    """Calendar steps and price innovations are synthetic. All cash amounts are cents."""
    cash: int = 12000
    fee: int = 4
    gamma: float = 4.
    flows: tuple[int, ...] = (150, 0, -400)
    up: tuple[float, float, float] = (.58, .36, .72)
    index_step: int = 120
    basis_step: int = 80
    lot: int = 4

    def __post_init__(self):
        for n in (self.cash, self.lot, self.index_step):
            integer(n, 1)
        integer(self.basis_step)
        integer(self.fee)
        if (not isinstance(self.flows, tuple) or not 1 <= len(self.flows) <= 3
                or any(type(x) is not int for x in self.flows)
                or self.cash + sum(min(x, 0) for x in self.flows) <= 0
                or self.index_step % 8 or (self.index_step+self.basis_step)*len(self.flows) >= 1000
                or not 0 < _real(self.gamma, "risk aversion") <= 10
                or len(self.up) != 3 or not all(0 < _real(p, "up probability") < 1 for p in self.up)):
            raise ValueError("Invalid tree, cash flows or risk preferences")

    @property
    def horizon(self):
        return len(self.flows)

    @property
    def multiplier(self):
        return self.lot*2

    def markets(self, path):
        """Q is uniform over shocks, so both price processes are martingales."""
        index = 1000+self.index_step*sum(_SHOCKS[b][0] for b in path)
        share = index+self.basis_step*sum(_SHOCKS[b][1] for b in path)
        steps = self.horizon-len(path)
        # Index payoff only. All allowed step sizes give integer premiums.
        total = sum(comb(steps, j)*max(0, 1000-index-(2*j-steps)*self.index_step)
                    for j in range(steps+1))
        return share, index, total//(2**steps)

    def probabilities(self, path):
        """P for the next move, conditional on the last public index move."""
        p = self.up[0 if not path else 1+int(_SHOCKS[path[-1]][0] == 1)]
        return ((1-p)/2, (1-p)/2, p/2, p/2)

    def utility(self, wealth):
        x = wealth/self.cash
        return log(x) if self.gamma == 1 else (x**(1-self.gamma)-1)/(1-self.gamma)

    def equivalent(self, value):
        q = 1-self.gamma
        return self.cash * (exp(value) if q == 0 else (1+q*value)**(1/q))


class HedgePolicy:
    """Finite-state feedback law. Solve using only P or draws from the training simulator."""

    def __init__(self, tree, method, *, seed=4001, samples=64):
        if method not in _METHODS:
            raise ValueError("Unknown control policy")
        self.tree = tree
        self.method = method
        self.actions = tuple(product((0, tree.lot, 2*tree.lot), (0, 1)))
        rng = np.random.default_rng(integer(seed))
        integer(samples, 1)
        self._weights = {}
        for t in range(tree.horizon):
            for path in product(range(4), repeat=t):
                p = tree.probabilities(path)
                if method == "sampled_q":
                    # Common next-shock draws for all actions at the same public node.
                    p = tuple(rng.multinomial(samples, p)/samples)
                self._weights[path] = p
        self._solve = lru_cache(maxsize=None)(self._bellman)

    def _wealth(self, path, cash, held):
        stock, _, premium = self.tree.markets(path)
        return cash+held[0]*stock+held[1]*premium*self.tree.multiplier

    def _feasible(self, path, cash, held):
        """Fully fund future liabilities even if there are no more trades."""
        wealth = self._wealth(path, cash, held)
        _, _, premium = self.tree.markets(path)
        reserve = -sum(min(f, 0) for f in self.tree.flows[len(path):])
        for lots in self.actions:
            if premium == 0 and lots[1] != held[1]:
                continue
            if ((lots[0] < held[0] and path and self.tree.markets(path)[0] < self.tree.fee)
                    or (lots[1] < held[1] and premium*self.tree.multiplier < self.tree.fee)):
                continue
            fees = self.tree.fee*sum(abs(b-a) for a, b in zip(held, lots))
            free = wealth-self._wealth(path, 0, lots)-fees
            if free >= reserve and (free > reserve or lots[0]):
                yield lots, free

    def _bellman(self, path, cash, held, steps):
        if not steps:
            return self.tree.utility(self._wealth(path, cash, held)), held
        values = []
        for lots, remaining in self._feasible(path, cash, held):
            at_next = remaining+self.tree.flows[len(path)]
            value = fsum(w*self._solve(path+(b,), at_next, lots, steps-1)[0]
                         for b, w in enumerate(self._weights[path]))
            values.append((value, lots))
        return max(values, key=lambda item: item[0])

    def decide(self, path, cash, held):
        """State inputs are the public shock prefix, cash cents and (shares, puts)."""
        if path not in self._weights or held not in self.actions:
            raise ValueError("Invalid observation or lot state")
        integer(cash)
        tree = self.tree
        remaining = tree.horizon-len(path)
        if self.method in ("buy_hold", "periodic", "band"):
            choices = [lots for lots, _ in self._feasible(path, cash, held) if not lots[1]]
            stock = tree.markets(path)[0]
            wealth = self._wealth(path, cash, held)
            if self.method == "buy_hold" and path:
                return held
            if self.method == "band" and .35 <= held[0]*stock/wealth <= .65:
                return held
            return min(choices, key=lambda a: (abs(2*a[0]*stock-wealth), -a[0]))
        depth = min(remaining, {"myopic": 1, "mpc": 2}.get(self.method, remaining))
        return self._solve(path, cash, held, depth)[1]

    def optimal_value(self):
        if self.method != "dynamic":
            raise ValueError("Exact optimal policy required")
        return self._solve((), self.tree.cash, (0, 0), self.tree.horizon)[0]


def _replay(policy, path):
    """Run one shock path through the account using full fills at unchanged next opens."""
    tree = policy.tree
    start = pd.Timestamp("2025-02-03T21:00:00Z")
    expiry = start+pd.Timedelta(days=tree.horizon)
    contract = Put("PUT", "INDEX", 1000, expiry, tree.multiplier)
    book = Account(tree.cash, puts=[contract])
    prob = 1.
    trades = []
    for t, b in enumerate(path):
        prefix = path[:t]
        prob *= tree.probabilities(prefix)[b]
        at = start+pd.Timedelta(days=t)
        opening = at+pd.Timedelta(hours=17, minutes=30)
        share, _, premium = tree.markets(prefix)
        prices = dict(STOCK=share, PUT=premium)
        held = tuple(book.positions.get(k, 0) for k in prices)
        target = policy.decide(prefix, book.cash, held)
        trades.append(target)
        intent = Intent("REBALANCE", dict(zip(prices, target)))
        orders = book.approve(intent, at, prices, fee=tree.fee)
        if book.events[-1]["action"] == "BLOCKED":
            raise ArithmeticError("Infeasible control action")
        for k, n in sorted(orders.items(), key=lambda x: x[1]):
            order = book.submit(k, n, prices[k], opening)
            book.receive(order, f"tree/{order}", n, prices[k], opening, opening)
        book.end(opening)
        if t == tree.horizon-1:
            share, index, _ = tree.markets(path)
            book.expire(expiry, {"INDEX": index})
        flow = tree.flows[t]
        book.cashflow(at+pd.Timedelta(days=1), income=max(flow, 0), liability=max(-flow, 0))
    report = audit(book)
    terminal = book.nav({"STOCK": share})
    return dict(probability=prob, fees=report["fees"], wealth=terminal, choices=trades,
                utility=tree.utility(terminal), shocks=path)


def control_study(tree=HedgeTree(), *, seed=4001, samples=64):
    """Return policy comparisons and the exhaustive common evaluation paths."""
    results, paths = [], {}
    floor_wealth = tree.cash+sum(tree.flows)
    optimum = HedgePolicy(tree, "dynamic")
    benchmark = optimum.optimal_value()
    for method in _METHODS:
        policy = optimum if method == "dynamic" else HedgePolicy(tree, method, seed=seed, samples=samples)
        rows = [_replay(policy, path) for path in product(range(4), repeat=tree.horizon)]
        paths[method] = rows
        def mean(key):
            return fsum(row[key]*row["probability"] for row in rows)
        if abs(fsum(r["probability"] for r in rows)-1.) > 1e-12:
            raise ArithmeticError("Incomplete control tree")
        utility = mean("utility")
        if utility > benchmark+1e-12 or (method == "dynamic" and abs(utility-benchmark) > 1e-12):
            raise ArithmeticError("Controlled paths do not reproduce the Bellman optimum")
        tail, loss = .10, 0.
        for row in sorted(rows, key=lambda r: r["wealth"]):
            mass = min(tail, row["probability"])
            loss += mass*(floor_wealth-row["wealth"])
            tail -= mass
        error = fsum(r["probability"]*(min(0, r["wealth"]-floor_wealth)**2) for r in rows)
        results.append(dict(method=method, utility=utility, ce=tree.equivalent(utility),
                            ce_loss=tree.equivalent(benchmark)-tree.equivalent(utility),
                            fees=mean("fees"), es=loss/.1, downside_rmse=error**.5))
    return dict(results=results, paths=paths, seed=seed, samples=samples)
