from dataclasses import replace

import numpy as np
import pytest
from scipy.special import softmax

from qfe_infra.learning.mdp import HORIZON, rule, sample
from qfe_infra.learning.offline import PENALTY, TAU, evaluate, fit, offline_study


@pytest.mark.parametrize("method", ["iql", "cql"])
def test_backward_bellman_and_first_order_conditions(method):
    log = sample(rule(.4), 1024, 5)
    policy, q, v = fit(log, method)
    for t, s in np.ndindex(v.shape):
        here = log.state[:, t] == s
        actions = log.action[here, t]
        mass = np.bincount(actions)/len(actions)
        y = log.reward[here, t]
        if t < HORIZON-1:
            y += v[t+1, log.state[here, t+1]]
        label = np.array([y[actions == a].mean() for a in (0, 1)])
        if method == "iql":
            np.testing.assert_allclose(q[t, s], label)
            residual = label-v[t, s]
            assert abs(mass @ (residual*np.where(residual > 0, TAU, 1-TAU))) < 1e-12
            clone = mass*np.exp(residual)
            np.testing.assert_allclose(policy[t, s], clone/clone.sum())
        else:
            penalty = PENALTY*(softmax(q[t, s])-mass)
            np.testing.assert_allclose(mass*(q[t, s]-label)+penalty, 0., atol=1e-12)
            assert policy[t, s, q[t, s].argmax()] == 1


def test_trajectory_weights_and_sequential_dr_against_expanded_sum():
    train, held = (sample(rule(.55), 4096, seed) for seed in (61, 62))
    target = rule(.75)
    report = evaluate(train, held, target)
    _, q, v = fit(train, "fqe", target=target)
    assert report["status"] == "estimated"
    weight = np.ones(len(held.state))
    values = v[0, held.state[:, 0]]
    for t in range(HORIZON):
        s, a = held.state[:, t], held.action[:, t]
        weight *= np.where(a == s//2, .75/.55, .25/.45)
        future = 0 if t == HORIZON-1 else v[t+1, held.state[:, t+1]]
        values += weight*(held.reward[:, t]+future-q[t, s, a])
    assert report["importance"] == pytest.approx(weight @ held.reward.sum(axis=1)/len(weight))
    assert report["dr"] == pytest.approx(values.mean())
    assert report["dr_se"] == pytest.approx(values.std(ddof=1)/np.sqrt(len(values)))


@pytest.mark.parametrize("p,n", [(0., 4096), (.03, 8192), (.5, 1024)])
def test_withhold_for_absent_or_rare_actions_and_low_effective_sample(p, n):
    train = sample(rule(.5), 4096, 42)
    held = sample(rule(p), n, 43)
    row = evaluate(train, held, rule(1.))
    assert row["status"] == "insufficient_coverage"
    assert row["importance"] is row["dr"] is None
    if n == 1024:
        assert row["count"] > 20 and row["ess"] < 128


def test_fixed_logs_no_overlap_or_missing_actions():
    log = sample(rule(.5), 256, 64)
    with pytest.raises(ValueError, match="independent"):
        evaluate(log, log, rule(1.))
    with pytest.raises(ValueError, match="support"):
        fit(sample(rule(1.), 100, 7), "iql")
    with pytest.raises(ValueError):
        replace(log, behavior=rule(1.))
    frame = log.frame()
    assert (frame.elapsed == 1).all()
    assert (frame.next_state.eq(-1) == frame.termination.eq("horizon")).all()
    assert frame.termination.eq("horizon").sum() == 256


def test_ope_matches_independent_rollouts():
    report, tables = offline_study()
    assert report["unsupported"]["dr"] is None
    assert len(tables["episodes"]) == (3*2048+8192)*5
    for row in report["runs"]:
        for estimator in ("dr", "importance"):
            standard_error = np.hypot(row[estimator+"_se"], row["path_se"])
            assert abs(row["mean"]-row[estimator]) < 4*standard_error
