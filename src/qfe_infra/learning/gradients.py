"""Bounded linear-quadratic control with clipped PPO and replay-based soft actor-critic."""
from dataclasses import dataclass
from math import log, pi

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import softplus

from .mdp import score


H = 4
BATCH, ROUNDS, UPDATES = 32, 32, 4
ALPHA, CLIP, RATE = .025, .2, .035
SEEDS, TEST_SEED = (21031, 21032, 21033), 21904
DTYPE = torch.float64


def optimum():
    """Riccati feedback and expected score for x0 = +/- .8 with equiprobable noise."""
    gains = np.empty(H)
    p, offset = .2, 0.
    for t in reversed(range(H)):
        curvature = 1.15+.16*p
        gains[t] = (.6+.24*p)/curvature
        offset += .12**2*p
        p = .36+.36*p-curvature*gains[t]**2
    return gains, -(.8**2*p+offset)


def draws(generator, n):
    signs = 2*torch.randint(2, (n, H+1), generator=generator, dtype=DTYPE)-1
    return .8*signs[:, 0], .12*signs[:, 1:], torch.randn((n, H), generator=generator, dtype=DTYPE)


def density(theta, x, z):
    """Log density at action tanh(z), including its change of variables."""
    mean, scale = theta[..., 0]*x, theta[..., 1]
    normal = -.5*(((z-mean)*(-scale).exp())**2+log(2*pi))-scale
    return normal-2*(log(2)-z-softplus(-2*z))


def _actor(theta, x, noise):
    return theta[..., 0]*x+theta[..., 1].exp()*noise


@dataclass(frozen=True)
class Batch:
    state: torch.Tensor
    z: torch.Tensor
    reward: torch.Tensor
    logp: torch.Tensor


def rollout(inputs, theta=None, *, feedback=None):
    x, shocks, noise = inputs
    states, latent, rewards = [], [], []
    for t in range(H):
        states.append(x)
        if theta is not None:
            z = _actor(theta[t], x, noise[:, t])
            a = z.tanh()
        else:
            a = -feedback[t]*x
            z = a.atanh()
        x = .6*x+.4*a+shocks[:, t]
        rewards.append(-(a+.6*states[-1]).square()-.15*a.square())
        latent.append(z)
    rewards[-1] = rewards[-1]-.2*x.square()
    s, z, r = (torch.stack(items, dim=1) for items in (states, latent, rewards))
    if not torch.isfinite(z).all() or not torch.isfinite(r).all():
        raise ArithmeticError("Invalid state or action")
    logp = torch.zeros_like(z) if theta is None else density(theta, s, z)
    return Batch(s, z, r, logp)


def _ridge(design, target):
    # A separate regression per period, using paths as rows of the design.
    x = design.transpose(0, 1)
    cov = x.mT @ x + .01*torch.eye(x.shape[-1], dtype=DTYPE)
    return torch.linalg.solve(cov, x.mT @ target.T.unsqueeze(-1)).squeeze(-1)


def _clip(theta, data, advantage, noise):
    ratio = (density(theta, data.state, data.z)-data.logp).exp()
    surrogate = torch.minimum(ratio*advantage, ratio.clamp(1-CLIP, 1+CLIP)*advantage)
    logp = density(theta, data.state, _actor(theta, data.state, noise))
    return -(surrogate-ALPHA*logp).mean()


def _design(x, a):
    return torch.stack([torch.ones_like(x), x*x, x*a, a*a], dim=2)


def _q(weights, x, a):
    return (_design(x, a)*weights[:, None]).sum(dim=3).amin(dim=0)


def _sac(theta, memory, target, rng):
    def replay():
        i = torch.randint(len(memory), (128,), generator=rng)
        x, z, r = memory[i].unbind(dim=2)
        noise = torch.randn(x.shape, generator=rng, dtype=DTYPE)
        return x, z.tanh(), r, noise

    with torch.no_grad():
        critics = []
        for _ in range(2):
            x, a, r, noise = replay()
            z = _actor(theta, x, noise)
            soft = _q(target, x, z.tanh())-ALPHA*density(theta, x, z)
            y = r.clone()
            y[:, :-1] += soft[:, 1:]
            critics.append(_ridge(_design(x, a), y))
        weights = torch.stack(critics)
        target.lerp_(weights, .2)
    x, _, _, noise = replay()
    z = _actor(theta, x, noise)
    return (ALPHA*density(theta, x, z)-_q(weights, x, z.tanh())).mean()


def train(method, seed):
    if method not in ("ppo", "sac"):
        raise ValueError("Expected ppo or sac")
    theta = torch.tensor([[0., -.5]]*H, dtype=DTYPE, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=RATE)
    # Common exogenous paths and exploration draws. Gradient sampling gets its own stream.
    rng = torch.Generator().manual_seed(seed)
    updates = torch.Generator().manual_seed(seed+100)
    value = torch.zeros((H, 2), dtype=DTYPE)
    target = torch.zeros((2, H, 4), dtype=DTYPE)
    memory, records = [], []
    for i in range(ROUNDS):
        with torch.no_grad():
            batch = rollout(draws(rng, BATCH), theta)
            if method == "ppo":
                design = torch.stack([torch.ones_like(batch.state), batch.state**2], dim=2)
                soft = batch.reward-ALPHA*batch.logp
                returns = soft.flip(1).cumsum(1).flip(1)
                # Current entropy is differentiated directly. Keep only future entropy in the advantage.
                advantage = returns+ALPHA*batch.logp-(design*value).sum(dim=2)
                value = _ridge(design, returns)
            else:
                memory.append(torch.stack([batch.state, batch.z, batch.reward], dim=2))
                buffer = torch.cat(memory)
        for _ in range(UPDATES):
            if method == "ppo":
                loss = _clip(theta, batch, advantage, torch.randn(batch.state.shape, generator=updates, dtype=DTYPE))
            else:
                loss = _sac(theta, buffer, target, updates)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                theta[:, 1].clamp_(-4., 1.)
        if not torch.isfinite(theta).all():
            raise ArithmeticError("Nonfinite actor")
        records.append(dict(method=method, seed=seed, interactions=(i+1)*BATCH*H,
                            mean_return=batch.reward.sum(1).mean().item(), actor_loss=loss.item()))
    return theta.detach(), records


def gradient_check():
    """Common random numbers for a pathwise derivative and a frozen PPO surrogate."""
    inputs = draws(torch.Generator().manual_seed(21030), 64)
    base = torch.tensor([[-.2, -.7]]*H, dtype=DTYPE)
    frozen = rollout(inputs, base)

    def objective(p):
        batch = rollout(inputs, p)
        return (batch.reward-ALPHA*batch.logp).sum(dim=1).mean()

    def clipped(p):
        return _clip(p, frozen, frozen.reward, inputs[2])

    result = {}
    for f in (objective, clipped):
        theta = base.clone().requires_grad_()
        derivative, = torch.autograd.grad(f(theta), theta)
        reference = torch.empty_like(base)
        for i in np.ndindex(tuple(base.shape)):
            h = torch.zeros_like(base)
            h[i] = 1e-5
            reference[i] = (f(base+h)-f(base-h))/(2e-5)
        result[f.__name__] = (derivative-reference).abs().max().item()
    if max(result.values()) > 1e-8:
        raise ArithmeticError("Gradient mismatch")
    return result


def _study():
    checks = gradient_check()
    records, frozen, failures = [], {}, []
    for seed in SEEDS:
        for method in ("ppo", "sac"):
            try:
                theta, rows = train(method, seed)
            except (ArithmeticError, RuntimeError) as exc:
                failures.append(dict(seed=seed, method=method, reason=type(exc).__name__))
                continue
            frozen[seed, method] = theta
            records.extend(rows)
    inputs = draws(torch.Generator().manual_seed(TEST_SEED), 8192)
    gains, exact = optimum()
    best = rollout(inputs, feedback=gains).reward.sum(1).numpy()
    zero = rollout(inputs, feedback=np.zeros(H)).reward.sum(1).numpy()
    results = []
    for (seed, method), theta in frozen.items():
        batch = rollout(inputs, theta)
        reward = batch.reward.sum(1).numpy()
        median = rollout((*inputs[:2], torch.zeros_like(inputs[2])), theta)
        results.append(dict(method=method, seed=seed, theta=theta.tolist(), **score(reward, best),
                            policy_error=(batch.z.tanh()+batch.state*torch.from_numpy(gains)).abs().mean().item(),
                            regularized=(batch.reward-ALPHA*batch.logp).sum(1).mean().item(),
                            median_policy=score(median.reward.sum(1).numpy(), best),
                            violations=int((batch.z.tanh().abs() > 1).sum())))
    dispersion = {}
    for method in ("ppo", "sac"):
        scores = [row["mean"] for row in results if row["method"] == method]
        dispersion[method] = np.std(scores, ddof=1) if len(scores) > 1 else None
    return dict(torch=str(torch.__version__), threads=torch.get_num_threads(), dtype="float64",
                horizon=H, rounds=ROUNDS, batch=BATCH, interactions=H*ROUNDS*BATCH,
                updates_per_round=UPDATES, rate=RATE, entropy=ALPHA, clip=CLIP, checks=checks,
                test_seed=TEST_SEED, test_paths=len(best), gains=gains.tolist(), exact_optimum=exact,
                optimum=score(best, best), zero=score(zero, best), runs=results,
                failures=failures, seed_sd=dispersion), dict(
                    training=pd.DataFrame(records))


def gradient_study():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _study()
    finally:
        torch.set_num_threads(threads)
