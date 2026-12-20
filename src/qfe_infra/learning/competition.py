"""Phase 21C. Frozen policy comparisons with finite traders under paired innovations."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..economics.crowding import calibration, reference
from ..economics.structural import require
from ..microstructure import interactive as book, population as pop
from ..microstructure.venue import Limit, Send, Timer, simulate

SEEDS = (21401, 21402, 21403)
TRAIN = 48
TEST = 32
OPPONENTS = ("fixed", "adaptive")
FOCAL = 7  # First two-share trader in Phase 20C.


def _bids(rule, history, exploration):
    def decide(local):
        left = book.TARGET-local.position
        step = local.now//20
        if not left:
            return ()
        price, capacity = local.book.asks[0]
        cheap = capacity if price == book.MARK+1 else 0
        if step == book.ROUNDS-1:
            amount = left
        else:
            # Only this trader's delayed reports and displayed depth are visible.
            state = (int(left > 3*(book.ROUNDS-step)), min(cheap, 3))
            action = int(rule[state])
            if exploration is not None and exploration.random() < .25:
                action = int(exploration.integers(3))
            history.append((state, action, left, -(local.cash+book.MARK*local.position)))
            amount = (3, min(6, cheap) if cheap else 1, 0)[action]
        if not amount:
            return ()
        return (Limit(100+step, "bid", book.MARK+7, min(left, amount), ioc=True),)
    return decide


def book_game(supply, demand, opponent, rule, *, exploration=None):
    """One new FIFO simulation. Each opponent's reaction rule stays fixed across deviations."""
    require(opponent in OPPONENTS and all(len(x) == book.ROUNDS and
            all(type(v) is int and 1 <= v <= 6 for v in x) for x in (supply, demand)), "Invalid scenario")
    rule = np.asarray(rule)
    require(rule.shape == (2, 4) and rule.dtype.kind in "iu" and rule.min() >= 0 and rule.max() <= 2,
            "Invalid action table")
    history = []
    buyer = _bids(rule, history, exploration)

    def replenish(view):
        if opponent == "adaptive":
            return book._replenish(view)
        return (Limit(200+view.now//20, "ask", book.MARK+1, 2),)

    orders = [Send(0, "depth", Limit(1, "bid", book.MARK-1, 100)),
              Send(0, "depth", Limit(2, "ask", book.MARK+7, 100))]
    timers = []
    for step, (offer, buy) in enumerate(zip(supply, demand)):
        t = step*20
        orders.extend([Send(t, "depth", Limit(10+step, "ask", book.MARK+1, offer)),
                       Send(t+7, "outside", Limit(30+step, "bid", book.MARK+7, buy, True))])
        timers.extend([Timer(t+4, "buyer", buyer), Timer(t+10, "replenisher", replenish),
                       Timer(t+10, "observer", lambda local: ())])
    session = simulate(book.LATENCY, orders, timers=timers, mark=book.MARK, fee=1)
    cost = sum((x.price-book.MARK+1)*x.qty for x in session.fills if x.buyer == "buyer")
    require(session.accounts["buyer"]["position"] == book.TARGET
            and session.accounts["outside"]["position"] == sum(demand)
            and -session.accounts["buyer"]["equity"] == cost, "Unfilled or inconsistent buyer account")
    return session, history


def train_book(seed, opponent):
    """Every-visit Monte Carlo control on a deliberately compressed observation."""
    rng = np.random.default_rng(seed)
    paths = rng.integers(1, 7, (TRAIN, 2, book.ROUNDS)).tolist()
    values = np.zeros((2, 4, 3))
    count = np.zeros_like(values, dtype=int)
    losses = []
    for supply, demand in paths:
        session, history = book_game(supply, demand, opponent, values.argmin(axis=-1), exploration=rng)
        cost = -session.accounts["buyer"]["equity"]
        losses.append(cost)
        for state, action, left, spent in history:
            # Cost to go above the cheapest price plus fee for all remaining lots.
            k = (*state, action)
            count[k] += 1
            values[k] += (cost-spent-2*left-values[k])/count[k]
    return values.argmin(axis=-1), values, count, losses


def _book_metrics(session, demand):
    # The evaluator's latent value moves with informed external demand. It is never a policy input.
    value = book.MARK+np.where(np.array(demand) >= 4, 1., -1.)
    views = [x for x in session.observations if x.trader == "observer"]
    ask, depth = np.array([x.book.asks[0] for x in views]).T
    bid = np.array([x.book.bids[0][0] for x in views])
    mid = (ask+bid)/2
    buyer = [x for x in session.observations if x.trader == "buyer"]
    before = np.array([(x.book.bids[0][0]+x.book.asks[0][0])/2 for x in buyer])
    return dict(cost=-session.accounts["buyer"]["equity"], price_mse=np.mean((mid-value)**2),
                discovery_gain=np.mean((before-value)**2-(mid-value)**2), spread=np.mean(ask-bid),
                ask_depth=np.mean(depth), inventory=np.mean([x.position for x in buyer]),
                seller_inventory=session.accounts["replenisher"]["position"],
                external_cost=-session.accounts["outside"]["equity"])


@dataclass(frozen=True)
class Crowd:
    external: np.ndarray
    shock: np.ndarray
    other_speed: np.ndarray
    fixed: np.ndarray
    adaptive: np.ndarray
    features: np.ndarray


def crowd_game(external, shock, opponent):
    """Peers in Phase 20C condition on external flow, never on the focal trader's action."""
    require(opponent in OPPONENTS, "Unknown population rule")
    _, fixed, _ = pop.simulate(external, shock, adaptive=False)
    _, adaptive, _ = pop.simulate(external, shock, adaptive=True)
    others = fixed if opponent == "fixed" else adaptive
    features = np.column_stack([np.ones(pop.STEPS), np.arange(pop.STEPS)*pop.DT, external,
                                np.cumsum(external)*pop.DT])
    return Crowd(external, shock, others["speed"], fixed["speed"][FOCAL],
                 adaptive["speed"][FOCAL], features)


def _run(crowd, focal):
    p = calibration()
    speeds = crowd.other_speed.copy()
    speeds[FOCAL] = focal
    return pop._accounts(p, np.take(p["initial"], pop.COHORTS), speeds, crowd.external, crowd.shock)


def _crowds(seed, paths, opponent):
    rng = np.random.default_rng(seed)
    outside = rng.normal(0., .5, (paths, pop.STEPS))
    for t in range(1, pop.STEPS):
        outside[:, t] += pop.RHO*outside[:, t-1]
    shocks = rng.normal(0., .3*np.sqrt(pop.DT), (paths, pop.STEPS))
    return [crowd_game(u, e, opponent) for u, e in zip(outside, shocks)]


def train_crowd(seed, opponent):
    """Fit a quadratic expected-loss surface from simulated costs on a fixed design."""
    episodes = _crowds(seed, TRAIN, opponent)

    def score(theta):
        return np.mean([_run(ep, ep.fixed+ep.features @ theta)[1]["loss"][FOCAL].sum() for ep in episodes])

    basis = np.eye(4)
    start = score(np.zeros(4))
    pos = np.array([score(v) for v in basis])
    neg = np.array([score(-v) for v in basis])
    gradient = (pos-neg)/2
    hessian = np.diag(pos+neg-2*start)
    for i in range(4):
        for j in range(i):
            hessian[i, j] = hessian[j, i] = score(basis[i]+basis[j])-pos[i]-pos[j]+start
    require(np.linalg.eigvalsh(hessian)[0] > 1e-8, "Unidentified quadratic policy")
    theta = np.linalg.solve(hessian, -gradient)
    fitted = score(theta)
    require(abs(fitted-start-.5*gradient @ theta) < 1e-10, "Off-design policy fit failed")
    return theta, start, fitted


def _crowd_metrics(ep, speed):
    market, accounts, error = _run(ep, speed)
    return dict(cost=accounts["loss"][FOCAL].sum(), inventory=np.mean(abs(accounts["inventory"][FOCAL])),
                temporary=accounts["temporary"][FOCAL].sum(), impact=market["impact"].sum(),
                peer_loss=np.delete(accounts["loss"], FOCAL, axis=0).sum(axis=1).mean(),
                max_wealth_error=error)


def _ce8():
    p = calibration()
    base = reference(p, pop.STEPS)
    zero = np.zeros(pop.STEPS)
    ep = crowd_game(zero, zero, "fixed")
    change = pop.deviations().loc[len(pop.COHORTS), pop.COHORTS[FOCAL]]
    delta = change.filter(like="change_").to_numpy()
    initial = _crowd_metrics(ep, ep.fixed)
    gain = initial["cost"]-_crowd_metrics(ep, ep.fixed+delta)["cost"]
    error = np.max(abs(ep.adaptive-base["speed"][pop.COHORTS[FOCAL]]))
    require(error < 1e-11 and abs(change.gain-gain) < 1e-11 and gain > 0, "CE8 finite deviation mismatch")
    return dict(max_error=error, finite_gain=gain)


def _compare(frame):
    rows, spreads = [], {}
    for opponent in OPPONENTS:
        table = frame.xs(opponent, level="opponent")
        costs = table.cost.unstack("policy")
        for key in costs:
            if key in OPPONENTS:
                continue
            for baseline in OPPONENTS:
                # Positive gain means the focal trader can save by switching to this baseline.
                gain = costs[key]-costs[baseline]
                rows.append(dict(opponent=opponent, learned=key, deviation=baseline, gain=gain.mean(),
                                 paired_se=gain.std(ddof=1)/np.sqrt(len(gain))))
        for group in ("local", "transfer"):
            keys = [k for k in costs if k not in OPPONENTS and k.startswith("transfer_") == (group == "transfer")]
            if len(keys) > 1:
                spreads[opponent+"_"+group] = costs[keys].mean().std()
    return spreads, pd.DataFrame(rows)


def competition_study(*, test_seed=21409):
    policies, traces, failures, training = {}, [], [], []
    for opponent in OPPONENTS:
        policies[opponent] = dict(fixed=(np.zeros((2, 4), int), None),
                                  adaptive=(np.ones((2, 4), int), None))
        for seed in SEEDS:
            try:
                rule, values, counts, losses = train_book(seed, opponent)
                theta, start, fitted = train_crowd(seed, opponent)
            except (ValueError, ArithmeticError) as exc:
                failures.append(dict(opponent=opponent, seed=seed, error=str(exc)))
                continue
            policies[opponent][str(seed)] = rule, theta
            for i, j, action in np.ndindex(values.shape):
                traces.append(dict(opponent=opponent, seed=seed, behind=i, depth=j, action=action,
                                   estimate=values[i, j, action], visits=counts[i, j, action],
                                   chosen=action == rule[i, j]))
            training.append(dict(opponent=opponent, seed=seed, mean_book_cost=np.mean(losses),
                                 fixed_loss=start, learned_loss=fitted, **{f"theta_{i}": v for i, v in enumerate(theta)}))

    # Cross-play freezes the exact same focal policy when changing the opponent.
    for opponent, other in zip(OPPONENTS, reversed(OPPONENTS)):
        policies[opponent].update({"transfer_"+k: v for k, v in policies[other].items() if k.isdigit()})
    shocks = np.random.default_rng(test_seed).integers(1, 7, (TEST, 2, book.ROUNDS)).tolist()
    books, crowds, sample = [], [], {}
    for opponent in OPPONENTS:
        episodes = _crowds(test_seed, TEST, opponent)
        for i, ((supply, demand), ep) in enumerate(zip(shocks, episodes)):
            for name, (rule, theta) in policies[opponent].items():
                run, _ = book_game(supply, demand, opponent, rule)
                key = dict(opponent=opponent, path=i, policy=name)
                books.append(dict(**key, **_book_metrics(run, demand)))
                speed = getattr(ep, name) if theta is None else ep.fixed+ep.features @ theta
                crowds.append(dict(**key, **_crowd_metrics(ep, speed)))
                if not i:
                    sample[opponent, name] = run.tables()["fills"]
    summary = dict(kind="synthetic paired unilateral deviations", seeds=SEEDS, train_paths=TRAIN,
                   test_seed=test_seed, paths=TEST, selection="freeze every final policy",
                   crowd_rollouts_per_path=16, ce8=_ce8(), failures=failures)
    public = [dict(path=i, step=t, supply=s, demand=d, latent=book.MARK+(1 if d >= 4 else -1))
              for i, (supply, demand) in enumerate(shocks) for t, (s, d) in enumerate(zip(supply, demand))]
    tables = dict(training=pd.DataFrame(training), book_values=pd.DataFrame(traces),
                  shocks=pd.DataFrame(public).set_index(["path", "step"]),
                  first_fills=pd.concat(sample, names=["opponent", "policy", "row"]))
    for name, rows in (("book", books), ("crowd", crowds)):
        frame = tables[name] = pd.DataFrame(rows).set_index(["opponent", "path", "policy"])
        summary[name+"_cost_seed_sd"], tables[name+"_deviations"] = _compare(frame)
    return summary, tables
