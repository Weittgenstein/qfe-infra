"""CE8. Deterministic trade crowding with temporary and aggregate price impact."""
import numpy as np
import pandas as pd

from ..numeric import finite_array as _array, finite_real as _real
from .structural import array, benchmark, require


def calibration():
    return dict(initial=[-1., 1., 2.], mass=[.2, .5, .3], eta=.2, phi=.1, terminal=1.,
                spot=100., impact=.2, steps=[8, 16, 32, 64], tol=1e-12, max_iter=100,
                residual_tol=1e-10, gain_tol=1e-12, finest_inventory_tol=1e-3)


def _quadratic(p, n, dt, impact):
    """Half Hessian in speeds, forcing by market flow and forcing by initial shares."""
    dt = _real(dt, "time step")
    eta, phi, terminal = (_real(p[k], k) for k in ("eta", "phi", "terminal"))
    alpha = _real(p["impact"] if impact is None else impact, "impact")
    require(dt > 0 and eta > 0 and min(phi, terminal, alpha) >= 0, "Invalid trading costs or time step")
    # End-of-step shares equal initial shares plus L @ speed.
    L = np.tril(np.full((n, n), dt))
    weights = np.full(n, phi)
    weights[-1] += terminal/dt
    return eta*np.eye(n) + (L.T*weights) @ L, .5*alpha*L.T, L.T @ weights


def best_response(p, initial, flow, *, dt, impact=None):
    """One speed path per starting position, conditional on an anticipated exogenous net speed."""
    q, m = _array(initial, "positions"), _array(flow, "flow")
    require(q.ndim == m.ndim == 1 and q.size and m.size, "Expected nonempty positions and flow vectors")
    H, B, c = _quadratic(p, len(m), dt, impact)
    return np.linalg.solve(H, (B @ m)[:, None]-np.outer(c, q)).T


def reference(p, steps=16, impact=None):
    """NumPy equilibrium for a unit day. Solve the population first-order conditions directly."""
    require(type(steps) is int and steps > 0, "Expected positive integer steps")
    q = _array(p["initial"], "initial inventory")
    weights = array(p["mass"], q.shape)
    require(q.ndim == 1 and len(q) and weights.min() > 0 and abs(weights.sum()-1) < 1e-13,
            "Expected positive atom masses summing to one")
    dt, alpha = 1/steps, p["impact"] if impact is None else impact
    H, B, c = _quadratic(p, steps, dt, alpha)
    m = np.linalg.solve(H-B, -c*(weights @ q))
    speed = np.linalg.solve(H, (B @ m)[:, None]-np.outer(c, q)).T
    require(np.max(abs(weights @ speed-m)) < p["residual_tol"], "Population mismatch")
    inventory = np.column_stack([q, q[:, None]+dt*speed.cumsum(axis=1)])
    mid = _real(p["spot"], "spot")+alpha*dt*np.r_[0., m.cumsum()]
    return dict(speed=speed, inventory=inventory, flow=m, mid=mid)


def _continuous(p, steps, impact):
    """Mean inventory and deviations solve distinct continuous boundary-value problems."""
    def unit(alpha):
        roots = np.roots([p["eta"], alpha/2, -p["phi"]])
        terminal = (p["eta"]*roots+p["terminal"])*np.exp(roots)
        coeff = np.linalg.solve([[1., 1.], terminal], [1., 0.])
        return coeff @ np.exp(np.outer(roots, np.linspace(0., 1., steps+1)))

    start = np.array(p["initial"])
    mean = start @ p["mass"]
    return mean*unit(impact) + (start-mean)[:, None]*unit(0.)


def _gains(p, speed, flow, alpha, dt):
    # All unilateral changes leave flow fixed in an atomless population.
    # The strictly positive quadratic form gives the exact gap without subtractive cancellation.
    optimum = best_response(p, p["initial"], flow, dt=dt, impact=alpha)
    independent = best_response(p, p["initial"], flow, dt=dt, impact=0.)
    H, _, _ = _quadratic(p, len(flow), dt, alpha)

    def gap(candidate):
        diff = candidate-optimum
        return dt*np.sum((diff @ H)*diff, axis=1)

    return gap(speed), gap(independent)


def _check(p, result, alpha, n):
    count = len(p["initial"])
    require(type(result["steps"]) is int and result["steps"] == n and type(result["impact"]) in (int, float)
            and result["impact"] == alpha and type(result["iteration"]) is int
            and 0 < result["iteration"] <= p["max_iter"], "Unexpected game or iteration count")
    market = array(result["market"], (n, 6))
    trades = array(result["trades"], (n*count, 5))
    require(np.array_equal(market[:, 0], np.arange(n))
            and np.array_equal(trades[:, 0], np.repeat(np.arange(n), count))
            and np.array_equal(trades[:, 1], np.tile(np.arange(count), n)), "Unexpected game keys")
    dt = 1/n
    _, expected, mid, next_mid, slope, intercept = market.T
    q, speed, end = trades.reshape(n, count, 5).T[2:]
    actual = p["mass"] @ speed
    inventory = np.column_stack([q[:, 0], end])
    price = mid + p["eta"]*speed
    cash = (-dt*speed*price).cumsum(axis=1)
    penalties = p["phi"]*dt*np.sum(end**2, axis=1)+p["terminal"]*end[:, -1]**2
    cost = dt*np.sum(p["eta"]*speed**2-alpha*actual*end, axis=1)+penalties
    marked_loss = p["spot"]*inventory[:, 0]-cash[:, -1]-next_mid[-1]*end[:, -1]+penalties
    ref = reference(p, n, alpha)
    errors = dict(fixed_point=np.max(abs(expected-actual)),
                  policy=np.max(abs(slope*q+intercept-speed)),
                  transition=np.max(abs(q+dt*speed-end)),
                  inventory=np.max(abs(inventory-ref["inventory"])),
                  opening=np.max(abs(q-ref["inventory"][:, :-1])),
                  speeds=np.max(abs(speed-ref["speed"])),
                  flow=np.max(abs(actual-ref["flow"])),
                  mid=max(np.max(abs(mid-ref["mid"][:-1])), np.max(abs(next_mid-ref["mid"][1:]))),
                  wealth=np.max(abs(marked_loss-cost)))
    gains, baseline = _gains(p, speed, actual, alpha, dt)
    require(errors["fixed_point"] <= 1.01*p["tol"] and max(errors.values()) < p["residual_tol"],
            "Population, price or position discrepancy")
    require(np.max(gains) < p["gain_tol"] and
            (np.min(baseline) > p["gain_tol"] if alpha else np.max(baseline) < p["gain_tol"]),
            "Unilateral gain check failed")
    continuous = _continuous(p, n, alpha)
    return dict(impact=alpha, steps=n, iterations=result["iteration"], errors=errors,
                unilateral_gain=gains.tolist(), independent_gain=baseline.tolist(), cost=cost.tolist(),
                continuous_inventory_error=np.max(abs(inventory-continuous)))


def verify(p, results):
    cases = [(alpha, n) for alpha in (0., p["impact"]) for n in p["steps"]]
    checks = [_check(p, row, alpha, n) for (alpha, n), row in zip(cases, results, strict=True)]
    for alpha in (0., p["impact"]):
        errors = [c["continuous_inventory_error"] for c in checks if c["impact"] == alpha]
        require(np.all(np.diff(errors) < 0) and errors[-1] < p["finest_inventory_tol"],
                "Continuous limit check failed")
    return checks


def crowding_study(**runtime):
    """Solve both interaction settings on four grids and publish only validated observations."""
    p = calibration()
    units = dict(time="one model day", quantity="shares", speed="shares/day", price="USD/share",
                 cost="USD", mass="population fraction", constraints="unbounded signed positions")
    report, results = benchmark("crowding", units, p, verify, **runtime)
    markets, trades = {}, {}
    for row in results:
        key = row["impact"], row["steps"]
        market = pd.DataFrame(row["market"], columns=["step", "forecast", "mid", "next_mid", "slope", "intercept"])
        trade = pd.DataFrame(row["trades"], columns=["step", "cohort", "inventory", "speed", "next_inventory"])
        trade["mass"] = np.take(p["mass"], trade.cohort)
        trade["shares"] = trade.speed/row["steps"]
        trade["price"] = market.mid.to_numpy()[trade.step]+p["eta"]*trade.speed
        trade["cash"] = (-trade.shares*trade.price).groupby(trade.cohort).cumsum()
        market["realized"] = (trade.mass*trade.speed).groupby(trade.step).sum()
        markets[key] = market.set_index("step")
        trades[key] = trade.set_index(["step", "cohort"])
    return report, dict(market=pd.concat(markets, names=["impact", "steps"]),
                        trades=pd.concat(trades, names=["impact", "steps"]))
