"""Sampled Bellman updates and predictable martingale tests for the Phase 17C economy."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..control import Market, Preferences, merton, solve_hjb

MARKET = Market(.02, [.08], [[.04]])
PREF = Preferences(2., .04, .04)
HORIZON = 2.
SEEDS = (21101, 21102, 21103)
GRIDS = (16, 32, 64, 128)
PAIRS = 2048


def _flow(dt):
    return -np.expm1(-PREF.rho*dt)/PREF.rho


def _growth(pi, dt, dw):
    sigma = np.sqrt(MARKET.covariance[0][0])
    return dt*(MARKET.rate+pi*(MARKET.drift[0]-MARKET.rate)-.5*(pi*sigma)**2)+pi*sigma*dw


def fit(steps, seed):
    """Finite-horizon fitted value iteration with antithetic one-step transitions.

    The value coefficient is q V(t, 1). Controls are homogeneous fractions,
    kept constant through each step of the log-wealth simulator.
    """
    dt, q = HORIZON/steps, PREF.q
    z = np.random.default_rng(seed).normal(size=PAIRS)*np.sqrt(dt)
    dw = np.r_[z, -z]

    # Portfolio gross growth and the consumption multiplier separate in this model.
    def score(pi):
        slope = (MARKET.drift[0]-MARKET.rate-pi*MARKET.covariance[0][0])*dt
        slope = slope+np.sqrt(MARKET.covariance[0][0])*dw
        return np.mean(np.exp(q*_growth(pi, dt, dw))*slope)

    weight = brentq(score, 0., 2.)
    continuation = np.exp(q*_growth(weight, dt, dw)-PREF.rho*dt).mean()
    values = [PREF.terminal(1.)]
    consumption = []
    for _ in range(steps):
        future = continuation*values[-1]
        def marginal(m):
            return _flow(dt)*m**(q-1)-q*dt*future*np.exp(-q*m*dt)
        m = brentq(marginal, .001, 1.)
        values.append(_flow(dt)*m**q/q + future*np.exp(-q*m*dt))
        consumption.append(m)
    return np.full(steps, weight), np.array(consumption[::-1]), np.array(values[::-1])


def rollout(weights, rates, dw):
    """Discounted cumulative reward with exact log transitions at frozen controls."""
    n = len(rates)
    dt, q = HORIZON/n, PREF.q
    if (dw.ndim != 2 or dw.shape[1] != n or weights.shape != rates.shape
            or not np.isfinite(dw).all() or not ((weights >= 0) & (weights <= 2)).all()
            or not ((rates >= .001) & (rates <= 1)).all()):
        raise ValueError("Infeasible control or increments")
    log_growth = _growth(weights, dt, dw)-rates*dt
    wealth = np.exp(np.column_stack([np.zeros(len(dw)), log_growth.cumsum(axis=1)]))
    discount = np.exp(-PREF.rho*dt*np.arange(n+1))
    rewards = discount[:-1]*_flow(dt)*(rates*wealth[:, :-1])**q/q
    reward = rewards.sum(axis=1)+discount[-1]*(PREF.bequest*wealth[:, -1])**q/q
    return reward, wealth, rewards


def martingale(weights, rates, values, dw):
    """One independent observation per path for each predictable test instrument."""
    reward, wealth, rewards = rollout(weights, rates, dw)
    remaining = np.linspace(HORIZON, 0., len(values))
    discounted = np.exp(-PREF.rho*(HORIZON-remaining))*values*wealth**PREF.q
    increments = np.diff(discounted, axis=1)+rewards
    if not np.allclose(increments.sum(axis=1), reward-values[0], atol=1e-11, rtol=0):
        raise ArithmeticError("Terminal utility mismatch")
    tests = dict(constant=1., lagged_log_wealth=np.log(wealth[:, :-1]))
    for name, instrument in tests.items():
        moment = (instrument*increments).sum(axis=1)
        yield dict(instrument=name, mean=moment.mean(), se=moment.std(ddof=1)/np.sqrt(len(dw)))


def _grid(n):
    dt = HORIZON/n
    oracle = [merton(MARKET, PREF, remaining=k*dt, wealth=1.) for k in range(n, -1, -1)]
    exact = (np.array([x.weights[0] for x in oracle[:-1]]), np.array([x.consumption for x in oracle[:-1]]),
             np.array([x.value for x in oracle]))
    mesh = solve_hjb(MARKET, PREF, horizon=HORIZON, nodes=81, steps=n, wealth_bounds=(np.exp(-1), np.e))
    hjb = mesh.weights[:0:-1, 39, 0], mesh.consumption[:0:-1, 39], mesh.values[::-1, 40]
    return exact, hjb


def continuous_study(*, test_seed=21109):
    policies, failures = {}, []
    for n in GRIDS:
        exact, hjb = _grid(n)
        policies[n] = {"merton": exact, "hjb": hjb}
        for seed in SEEDS:
            try:
                policies[n][str(seed)] = fit(n, seed)
            except (ValueError, ArithmeticError) as exc:
                failures.append(dict(steps=n, seed=seed, error=str(exc)))

    paths = 4096
    fine = np.random.default_rng(test_seed).normal(size=(paths, GRIDS[-1]))*np.sqrt(HORIZON/GRIDS[-1])
    stats, moments, schedules, dispersion = [], [], {}, []
    for n, candidates in policies.items():
        dw = fine.reshape(paths, n, -1).sum(axis=2)
        pi, m, value = candidates["merton"]
        reference = rollout(pi, m, dw)[0]
        for name, v in (("merton", value), ("wrong_value", value+np.linspace(3., 0., n+1))):
            moments.extend(dict(steps=n, value=name, **row) for row in martingale(pi, m, v, dw))
        fitted = []
        for label, (w, c, v) in candidates.items():
            realized = rollout(w, c, dw)[0]
            gap = realized-reference
            stats.append(dict(steps=n, solver=label, weight=w[0], rate=c[0], value=v[0],
                              max_weight_error=np.max(abs(w-pi)), max_rate_error=np.max(abs(c-m)),
                              max_relative_value_error=np.max(abs(v/value-1)),
                              mean_utility=realized.mean(), paired_utility_gap=gap.mean(),
                              paired_se=gap.std(ddof=1)/np.sqrt(paths),
                              wealth_equivalent_ratio=(realized.mean()/reference.mean())**(1/PREF.q)))
            schedules[n, label] = pd.DataFrame(dict(weight=w, consumption_rate=c, unit_value=v[:-1]))
            if label.isdigit():
                fitted.append([w[0], c[0], gap.mean()])
        if len(fitted) > 1:
            a, b, g = np.std(fitted, axis=0, ddof=1)
            dispersion.append(dict(steps=n, weight_sd=a, rate_sd=b, mean_gap_sd=g))
    summary = dict(objective="additive CRRA utility", horizon_years=HORIZON, grids=GRIDS, seeds=SEEDS,
                   paths=paths, test_seed=test_seed, train_pairs_per_grid=PAIRS, seed_dispersion=dispersion,
                   selection="all fitted schedules, no tuning", failures=failures)
    return summary, dict(metrics=pd.DataFrame(stats).set_index(["steps", "solver"]),
                         moments=pd.DataFrame(moments).set_index(["steps", "value", "instrument"]),
                         policies=pd.concat(schedules, names=["steps", "solver", "decision"]))
