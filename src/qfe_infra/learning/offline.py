"""Finite-horizon tabular IQL and CQL with held-out, coverage-gated policy evaluation."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, softmax

from .mdp import HORIZON, Episodes, check_policy, rule, sample, score


TAU, TEMPERATURE, PENALTY = .7, 1., .35
MIN_COUNT, MIN_PROPENSITY, MIN_ESS = 20, .05, 128
TRAIN_SEEDS, LOG_SEED, ROLLOUT_SEED = (21021, 21022, 21023), 21902, 21903


def _counts(log):
    cells = 8*np.arange(HORIZON)+2*log.state+log.action
    return np.bincount(cells.ravel(), minlength=8*HORIZON).reshape(HORIZON, 4, 2)


def _conservative(mean, mass):
    """Solve the two-action CQL(H) first-order conditions in the Q difference."""
    def solve(y, p):
        def residual(d):
            return d-y[1]+y[0]+PENALTY*(expit(d)-p[1])/(p[0]*p[1])
        width = abs(y[1]-y[0])+PENALTY/p.min()+1
        prob = expit(brentq(residual, -width, width))
        return y-PENALTY*(np.array([1-prob, prob])-p)/p
    return np.stack([solve(y, p) for y, p in zip(mean, mass, strict=True)])


def fit(log: Episodes, method, *, target=None):
    """Backward fitted Bellman regressions. Inputs are exclusively logged transitions."""
    if method not in ("iql", "cql", "fqe"):
        raise ValueError("Unknown offline learner")
    counts = _counts(log)
    if counts.min() == 0:
        raise ValueError("Incomplete training support")
    mass = counts/counts.sum(axis=2, keepdims=True)
    q = np.empty_like(mass)
    v = np.zeros((HORIZON+1, 4))
    if method == "fqe":
        target = check_policy(target)
    for t in reversed(range(HORIZON)):
        cell = 2*log.state[:, t]+log.action[:, t]
        y = log.reward[:, t]
        if t+1 < HORIZON:
            y = y+v[t+1, log.state[:, t+1]]
        mean = np.bincount(cell, weights=y).reshape(4, 2)/counts[t]
        if method == "iql":
            q[t] = mean
            # For two actions the expectile is between their two Q values.
            weights = mass[t]*np.where(mean == mean.max(axis=1, keepdims=True), TAU, 1-TAU)
            v[t] = (weights*mean).sum(axis=1)/weights.sum(axis=1)
        elif method == "cql":
            q[t] = _conservative(mean, mass[t])
            v[t] = q[t].max(axis=1)
        else:
            q[t] = mean
            v[t] = (target[t]*mean).sum(axis=1)
    if method == "iql":
        target = softmax(np.log(mass)+(q-v[:-1, :, None])/TEMPERATURE, axis=2)
    elif method == "cql":
        target = np.eye(2)[q.argmax(axis=2)]
    return check_policy(target), q, v[:-1]


def evaluate(train, held, policy):
    """Trajectory IS and sequential doubly robust estimates, with an independent FQE nuisance fit."""
    if train.seed == held.seed:
        raise ValueError("Training and held-out logging streams must be independent")
    p = check_policy(policy)
    need = p > 0
    support = _counts(held)[need].min()
    propensity = held.behavior[need].min()
    report = dict(status="insufficient_coverage", count=int(support), min_probability=propensity,
                  ess=None, importance=None, importance_se=None, dr=None, dr_se=None)
    if support < MIN_COUNT or propensity < MIN_PROPENSITY:
        return report
    ratios = p[np.arange(HORIZON), held.state, held.action]/held.propensity
    weights = ratios.prod(axis=1)
    ess = weights.sum()**2/(weights@weights) if weights.any() else 0.
    report["ess"] = ess
    if ess < MIN_ESS:
        return report
    _, q, v = fit(train, "fqe", target=p)
    dr = np.zeros(len(weights))
    for t in reversed(range(HORIZON)):
        s, a = held.state[:, t], held.action[:, t]
        dr = v[t, s]+ratios[:, t]*(held.reward[:, t]+dr-q[t, s, a])
    report["status"] = "estimated"
    for name, estimate in (("importance", weights*held.reward.sum(axis=1)), ("dr", dr)):
        report[name] = estimate.mean()
        report[name+"_se"] = estimate.std(ddof=1)/np.sqrt(len(estimate))
    return report


def offline_study():
    behavior = rule(.5)
    logs = {seed: sample(behavior, 2048, seed) for seed in TRAIN_SEEDS}
    frozen = {(seed, method): fit(log, method) for seed, log in logs.items() for method in ("iql", "cql")}
    held = sample(behavior, 8192, LOG_SEED)
    optimum = sample(rule(1.), 8192, ROLLOUT_SEED).reward.sum(axis=1)
    baseline = sample(behavior, 8192, ROLLOUT_SEED).reward.sum(axis=1)
    scores, cells = [], []
    for (seed, method), (p, q, v) in frozen.items():
        ope = evaluate(logs[seed], held, p)
        direct = sample(p, 8192, ROLLOUT_SEED).reward.sum(axis=1)
        scores.append(dict(method=method, seed=seed, **ope, **score(direct, optimum)))
        for t, s in np.ndindex(v.shape):
            cells.append(dict(method=method, seed=seed, step=t, state=s, value=v[t, s],
                              q0=q[t, s, 0], q1=q[t, s, 1], p1=p[t, s, 1]))
    missing = sample(rule(0.), 8192, LOG_SEED+100)
    refused = evaluate(logs[TRAIN_SEEDS[0]], missing, frozen[TRAIN_SEEDS[0], "cql"][0])
    summary = dict(training_seeds=TRAIN_SEEDS, training_paths=2048, logging_seed=LOG_SEED,
                   rollout_seed=ROLLOUT_SEED, evaluation_paths=8192, logging_match_probability=.5,
                   tau=TAU, temperature=TEMPERATURE, cql_penalty=PENALTY, min_count=MIN_COUNT,
                   min_propensity=MIN_PROPENSITY, min_ess=MIN_ESS, unsupported=refused,
                   baseline=score(baseline, optimum), runs=scores,
                   seed_sd=pd.DataFrame(scores).groupby("method")["mean"].std().to_dict())
    logs[LOG_SEED] = held
    return summary, dict(policies=pd.DataFrame(cells), episodes=pd.concat(
        {s: log.frame() for s, log in logs.items()}, names=["seed", "row"]))
