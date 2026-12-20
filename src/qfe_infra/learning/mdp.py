"""Finite-horizon directional bets. Only the environment observes the latent regime."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


HORIZON, STAY, COST = 5, .75, .2
STATES = np.arange(4)  # 2 * regime bit + previous action bit
SEEDS = (21011, 21012, 21013)
TEST_SEED, PATHS = 21901, 8192


def check_policy(policy):
    p = np.asarray(policy, dtype=float)
    if (p.shape != (HORIZON, 4, 2) or not np.isfinite(p).all() or p.min() < 0
            or p.max() > 1 or not np.allclose(p.sum(axis=2), 1., atol=1e-12, rtol=0)):
        raise ValueError("Expected a probability simplex for every period and state")
    return p


def rule(match):
    """Match the current observed sign with the specified probability."""
    p = np.where(STATES//2 == 1, match, 1-match)
    return check_policy(np.tile(np.column_stack([1-p, p]), (HORIZON, 1, 1)))


def backward(policy=None):
    """Optimal values or the exact value of a specified Markov policy."""
    if policy is not None:
        policy = check_policy(policy)
    v = np.zeros((HORIZON+1, 4))
    q = np.empty((HORIZON, 4, 2))
    for t in reversed(range(HORIZON)):
        for state in STATES:
            z, x = divmod(state, 2)
            for a in (0, 1):
                expected = STAY*v[t+1, 2*z+a]+(1-STAY)*v[t+1, 2*(1-z)+a]
                q[t, state, a] = (1 if z == a else -1)-COST*(a != x)+expected
        v[t] = q[t].max(axis=1) if policy is None else (policy[t]*q[t]).sum(axis=1)
    return v[:-1], q


def shocks(paths, seed):
    if type(paths) is not int or paths < 1:
        raise ValueError("Expected a positive number of paths")
    rng = np.random.default_rng(seed)
    switches = rng.random((paths, HORIZON)) >= STAY
    switches[:, 0] = rng.integers(2, size=paths)
    z = np.logical_xor.accumulate(switches, axis=1).astype(int)
    return z, rng.integers(2, size=paths), rng.random(switches.shape)


@dataclass(frozen=True)
class Episodes:
    """Complete trajectories. Terminal continuation is zero. Truncated logs are rejected."""
    state: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    behavior: np.ndarray
    seed: int

    def __post_init__(self):
        check_policy(self.behavior)
        s, a, r = self.state, self.action, self.reward
        if (s.ndim != 2 or not len(s) or s.shape[1] != HORIZON or s.shape != a.shape or s.shape != r.shape
                or s.dtype.kind not in "iu" or a.dtype.kind not in "iu" or not np.isfinite(r).all()
                or s.min() < 0 or s.max() >= 4 or a.min() < 0 or a.max() >= 2
                or np.any(s[:, 1:] % 2 != a[:, :-1]) or np.any(self.propensity <= 0)):
            raise ValueError("Invalid or incomplete logged episode")
        for field in (s, a, r, self.behavior):
            field.setflags(write=False)

    @property
    def propensity(self):
        return self.behavior[np.arange(HORIZON), self.state, self.action]

    def frame(self):
        step = np.tile(np.arange(HORIZON), len(self.state))
        after = np.roll(self.state, -1, axis=1).ravel()
        return pd.DataFrame(dict(episode=np.repeat(np.arange(len(self.state)), HORIZON), step=step,
                                 state=self.state.ravel(), action=self.action.ravel(), reward=self.reward.ravel(),
                                 elapsed=1, next_state=np.where(step == HORIZON-1, -1, after),
                                 termination=np.where(step == HORIZON-1, "horizon", "continue"),
                                 p1=self.behavior[step, self.state.ravel(), 1], propensity=self.propensity.ravel()))


def sample(policy, paths, seed):
    p = check_policy(policy).copy()
    z, x, draws = shocks(paths, seed)
    s, a = np.empty_like(z), np.empty_like(z)
    for t in range(HORIZON):
        s[:, t] = 2*z[:, t]+x
        a[:, t] = draws[:, t] < p[t, s[:, t], 1]
        x = a[:, t]
    r = np.where(a == z, 1., -1.)-COST*(a != s % 2)
    return Episodes(s, a, r, p, seed)


@dataclass(frozen=True, slots=True)
class Observation:
    step: int
    position: int
    last_reward: float | None
    mask: tuple[bool, bool] = (True, True)


def hidden_rollout(decide, regimes, initial):
    """Deliver only observable history. No current regime, next reward or privileged action mask."""
    returns = []
    for row, x in zip(regimes, initial, strict=True):
        total, last = 0., None
        for t, bit in enumerate(row):
            action = decide(Observation(t, int(x), last))
            if type(action) is not int or action not in (0, 1):
                raise ValueError("Infeasible action")
            last = float((1 if action == bit else -1)-COST*(action != x))
            x = action
            total += last
        returns.append(total)
    return np.array(returns)


def learn(log, batch=256):
    """Synchronous minibatch TD(0) and Q-learning, one pass with decreasing gains."""
    n = len(log.state)
    if type(batch) is not int or batch < 1 or n % batch:
        raise ValueError("Expected complete batches")
    v, q = np.zeros((HORIZON, 4)), np.zeros((HORIZON, 4, 2))
    for i in range(0, n, batch):
        part = slice(i, i+batch)
        k = np.arange(HORIZON)*4 + log.state[part]
        alpha = min(1., 6/(1+i//batch))
        for table, index in ((v, k), (q, 2*k+log.action[part])):
            continuation = v if table is v else q.max(axis=2)
            errors = log.reward[part] - table.ravel()[index]
            errors[:, :-1] += continuation[np.arange(1, HORIZON), log.state[part, 1:]]
            counts = np.bincount(index.ravel(), minlength=table.size)
            sums = np.bincount(index.ravel(), weights=errors.ravel(), minlength=table.size)
            table += (alpha*sums/counts.clip(min=1)).reshape(table.shape)
    return v, q


def score(payoff, optimal):
    gap = optimal-payoff
    return dict(mean=payoff.mean(), path_se=payoff.std(ddof=1)/np.sqrt(len(payoff)),
                gap=gap.mean(), paired_se=gap.std(ddof=1)/np.sqrt(len(gap)))


def mdp_study():
    behavior = rule(.6)
    v, _ = backward(behavior)
    best, q = backward()
    runs, cells = [], []
    for seed in SEEDS:
        td, fitted = learn(sample(behavior, 65536, seed))
        policy = np.eye(2)[fitted.argmax(axis=2)]
        runs.append(dict(seed=seed, td_error=abs(td-v).max(), q_error=abs(fitted-q).max(),
                         action_errors=int(np.sum(fitted.argmax(axis=2) != q.argmax(axis=2)))))
        for t, s in np.ndindex(v.shape):
            cells.append(dict(seed=seed, step=t, state=s, td=td[t, s], value=v[t, s],
                              q0=fitted[t, s, 0], q1=fitted[t, s, 1], exact0=q[t, s, 0], exact1=q[t, s, 1]))
        runs[-1]["policy"] = policy
    # Freeze each seed's policy before opening paired evaluation paths.
    optimal = sample(np.eye(2)[q.argmax(axis=2)], PATHS, TEST_SEED).reward.sum(axis=1)
    regimes, initial, _ = shocks(PATHS, TEST_SEED)
    hidden = hidden_rollout(lambda obs: obs.position if obs.last_reward is None or obs.last_reward > 0
                            else 1-obs.position, regimes, initial)
    for run in runs:
        learned = sample(run.pop("policy"), PATHS, TEST_SEED)
        run.update(score(learned.reward.sum(axis=1), optimal))
    summary = dict(horizon=HORIZON, stay=STAY, switch_cost=COST, match_probability=.6, train_paths=65536,
                   batch=256, test_paths=PATHS, test_seed=TEST_SEED, exact_optimum=best[0].mean(),
                   exact_behavior=v[0].mean(), optimum=score(optimal, optimal),
                   behavior=score(sample(behavior, PATHS, TEST_SEED).reward.sum(axis=1), optimal),
                   hidden_history=score(hidden, hidden), information_value=float((optimal-hidden).mean()),
                   hold=score(hidden_rollout(lambda obs: obs.position, regimes, initial), hidden),
                   runs=runs, seed_sd=np.std([r["mean"] for r in runs], ddof=1))
    return summary, dict(values=pd.DataFrame(cells))
