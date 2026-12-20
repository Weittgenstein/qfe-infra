"""Two-date recursive portfolio learning with unspanned wages, debt and turnover costs."""
from itertools import product

import numpy as np
import pandas as pd

from ..control import Preferences, solve_costs, solve_income
from ..economics.structural import require

INITIAL = 100.
DEBT = 25.
COST = .01
GROSS = np.repeat([.8, 1.3], 2)
WAGE = np.tile([4., 16.], 2)
PROB = np.array([.3125, .1875, .1875, .3125])
ACTIONS = np.array(list(product(np.linspace(.1, .4, 7), np.linspace(0., 1., 11))))
SEEDS = (21301, 21302, 21303)
TRAIN_PATHS = 128
CASES = {"additive": (2., .5), "higher_psi": (2., .75), "higher_gamma": (3., .5)}


def _period(wealth, stock, actions):
    """Consume a fraction of wealth and rebalance to a post-cost fraction, then receive wages."""
    fraction, target = np.moveaxis(actions, -1, 0)
    consumption = wealth*fraction
    desired = (wealth-consumption)*target-stock
    trade = desired/(1+COST*target*np.sign(desired))
    fee = COST*abs(trade)
    position = stock+trade
    cash = wealth-stock-consumption-trade-fee
    require(min(np.min(cash), np.min(position)) >= -1e-10 and np.min(consumption) > 0,
            "Negative cash, shares or consumption")
    require(np.max(abs(position-target*(wealth-consumption-fee))) < 1e-10, "Position mismatch")
    marked = np.asarray(position)[..., None]*GROSS
    return consumption, fee, np.asarray(cash)[..., None]+marked+WAGE, marked


def _aggregate(pref, consumption, expected):
    d = np.exp(-pref.rho)
    total = (1-d)/pref.rho*consumption**pref.p+d*(pref.q*expected)**(pref.p/pref.q)
    return total**(pref.q/pref.p)/pref.q


def learn(pref, probabilities, conditional):
    """Two backward greedy backups on a finite action grid, one decision per visible history."""
    p, cond = np.asarray(probabilities), np.asarray(conditional)
    require(p.shape == (4,) and cond.shape == (4, 4) and np.min(p) > 0 and np.min(cond) > 0
            and abs(p.sum()-1) < 1e-12 and np.max(abs(cond.sum(axis=1)-1)) < 1e-12, "Invalid tree")
    current, _, wealth, stock = _period(INITIAL, 0., ACTIONS)
    later, _, final, _ = _period(wealth[..., None], stock[..., None], ACTIONS)
    require(np.min(final) > DEBT, "Infeasible terminal debt")
    utilities = (pref.bequest*(final-DEBT))**pref.q/pref.q
    values = _aggregate(pref, later, (utilities*cond[None, :, None, :]).sum(axis=-1))
    first = np.argmax(_aggregate(pref, current, values.max(axis=2) @ p))
    return np.r_[first, values[first].argmax(axis=1)]


def estimate(pref, seed):
    # Only the sampler has access to the true law. One pseudocount per possible child.
    sample = np.random.default_rng(seed).choice(4, size=(TRAIN_PATHS, 2), p=PROB)
    first = np.bincount(sample[:, 0], minlength=4)+1
    counts = np.bincount(sample @ [4, 1], minlength=16).reshape(4, 4)+1
    return learn(pref, first/first.sum(), counts/counts.sum(axis=1, keepdims=True))


def _benchmark(gamma, oracle):
    """Compare terminal controls with the full-information oracle's consumption fractions."""
    costs = solve_costs([.8, 1.3], [.5, .5], safe_gross=1., gamma=gamma, periods=2, cost=COST)
    income = solve_income([.8, 1.3], safe_gross=1., wealth=INITIAL, income=[10., 10.],
                          income_risk=.6, correlation=.25, liability=DEBT, gamma=gamma, floor=5.)

    consumption = ACTIONS[oracle, 0]

    def snap(t, weight):
        return np.argmin((ACTIONS[:, 0]-consumption[t])**2+(ACTIONS[:, 1]-weight)**2)

    start = snap(0, costs.bands[-1].execute(INITIAL*(1-consumption[0]), 0.).weight)
    _, _, wealth, stock = _period(INITIAL, 0., ACTIONS[start])
    liquid = wealth*(1-consumption[1:])
    future = [snap(i, costs.bands[0].execute(w, x/w).weight)
              for i, (w, x) in enumerate(zip(liquid, stock), 1)]
    return dict(cost_band=np.array([start, *future]),
                income_tree=np.array([snap(i, w) for i, w in enumerate(np.concatenate(income.weights))]))


def evaluate(pref, policy):
    """Independent Phase 17B recursion, plus exact consumption equivalent and leaf probabilities."""
    ids = np.asarray(policy)
    require(ids.shape == (5,) and ids.dtype.kind in "iu" and ids.min() >= 0 and ids.max() < len(ACTIONS),
            "Invalid policy menu")
    c, fee, w, x = _period(INITIAL, 0., ACTIONS[ids[0]])
    flow, fees, final, _ = _period(w, x, ACTIONS[ids[1:]])
    surplus = final-DEBT
    require(surplus.min() > 0, "Unpaid liability")
    terminal = np.array([[pref.terminal(v) for v in row] for row in surplus])
    continuation = np.array([pref.step(pay, 1., row, PROB) for pay, row in zip(flow, terminal)])
    utility = pref.step(c, 1., continuation, PROB)
    # The equivalent stream pays a constant flow at both dates and equally valued bequest.
    d = np.exp(-pref.rho)
    unit = (1-d*d)/pref.rho+d*d
    equivalent = ((pref.q*utility)**(pref.p/pref.q)/unit)**(1/pref.p)
    expected_fee = fee+PROB @ fees
    if abs(pref.p-pref.q) < 1e-12:
        direct = (1-d)/pref.rho*(c**pref.q+d*(PROB @ flow**pref.q))/pref.q+d*d*(PROB @ terminal @ PROB)
        require(abs(utility-direct) < 1e-12, "Additive utility limit failed")
    leaves = pd.DataFrame(dict(first=np.repeat(np.arange(4), 4), second=np.tile(np.arange(4), 4),
                               probability=np.outer(PROB, PROB).ravel(), initial_consumption=c,
                               later_consumption=flow.repeat(4), fees=fee+fees.repeat(4),
                               terminal_surplus=surplus.ravel(), terminal_utility=terminal.ravel()))
    metrics = dict(utility=utility, equivalent=equivalent, expected_fee=expected_fee,
                   minimum_surplus=surplus.min(), shortfall_probability=0.)
    return metrics, leaves


def _path_equivalents(pref, leaves, mass):
    """Independent groups of evaluation paths, with a conditional lottery at the middle date."""
    probabilities = mass.sum(axis=2)
    require(probabilities.min() > 0, "Missing evaluation branch")
    child = (mass*leaves.terminal_utility.to_numpy().reshape(4, 4)).sum(axis=2)/probabilities
    middle = _aggregate(pref, leaves.later_consumption.to_numpy()[::4], child)
    value = _aggregate(pref, leaves.initial_consumption.iloc[0], (middle*probabilities).sum(axis=1))
    d = np.exp(-pref.rho)
    return ((pref.q*value)**(pref.p/pref.q)/((1-d*d)/pref.rho+d*d))**(1/pref.p)


def welfare_study(*, test_seed=21309):
    policies, failures = {}, []
    for case, (gamma, psi) in CASES.items():
        pref = Preferences(gamma, .04, 1., psi)
        oracle = learn(pref, PROB, np.tile(PROB, (4, 1)))
        candidates = dict(oracle=oracle, **_benchmark(gamma, oracle))
        for seed in SEEDS:
            try:
                candidates[str(seed)] = estimate(pref, seed)
            except (ValueError, ArithmeticError) as exc:
                failures.append(dict(case=case, seed=seed, error=str(exc)))
        policies[case] = pref, candidates

    groups, batch = 32, 256
    sample = np.random.default_rng(test_seed).multinomial(batch, np.outer(PROB, PROB).ravel(), size=groups)
    masses = sample.reshape(groups, 4, 4)/batch
    outcomes, metrics, dispersion, decisions = {}, [], {}, {}
    for case, (pref, candidates) in policies.items():
        oracle, leaves = evaluate(pref, candidates["oracle"])
        baseline = _path_equivalents(pref, leaves, masses)
        training = []
        for name, ids in candidates.items():
            stats, detail = evaluate(pref, ids)
            require(stats["equivalent"] <= oracle["equivalent"]+1e-10, "Control exceeds exact grid bound")
            paired = _path_equivalents(pref, detail, masses)-baseline
            metrics.append(dict(case=case, policy=name, **stats, gap=stats["equivalent"]-oracle["equivalent"],
                                sampled_gap=paired.mean(), path_se=paired.std(ddof=1)/np.sqrt(groups)))
            if name.isdigit():
                training.append(stats["equivalent"])
            outcomes[case, name] = detail
            decisions[case, name] = pd.DataFrame(ACTIONS[ids], columns=["consume_fraction", "weight"],
                                                  index=["start", "LL", "LH", "HL", "HH"])
        if len(training) > 1:
            dispersion[case] = np.std(training, ddof=1)
    summary = dict(objective="recursive utility", selection="greedy sampled Bellman, ties first",
                   seeds=SEEDS, train_paths=TRAIN_PATHS, test_seed=test_seed, test_groups=groups, group_size=batch,
                   seed_equivalent_sd=dispersion, preferences=CASES, cost=COST, liability=DEBT,
                   initial=INITIAL, actions=len(ACTIONS), failures=failures)
    return summary, dict(metrics=pd.DataFrame(metrics).set_index(["case", "policy"]),
                         policies=pd.concat(decisions, names=["case", "policy", "history"]),
                         leaves=pd.concat(outcomes, names=["case", "policy", "leaf"]))
