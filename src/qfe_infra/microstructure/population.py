"""Phase 20C. Finite price impact under paired shocks, separate from order-book replay."""
import numpy as np
import pandas as pd

from ..economics.crowding import best_response, calibration, reference
from ..economics.structural import array, require

STEPS = 16
DT = 1/STEPS
RHO = .65
COHORTS = np.repeat(np.arange(3), [2, 5, 3])


def _accounts(p, initial, speed, external, shocks):
    """Settle at the pre-move mid plus temporary impact. Carry inventory through the price move."""
    own = speed.mean(axis=0)
    impact = p["impact"]*DT*own
    outside = p["impact"]*DT*external
    mid = p["spot"]+np.r_[0., (impact+outside+shocks).cumsum()]
    quantity = DT*speed
    end = initial[:, None]+quantity.cumsum(axis=1)
    price = mid[:-1]+p["eta"]*speed
    cash = -(quantity*price).cumsum(axis=1)
    opening = initial[:, None]*p["spot"]
    marked = cash+end*mid[1:]
    temporary = p["eta"]*speed*quantity
    inventory = DT*p["phi"]*end**2
    terminal = np.zeros_like(end)
    terminal[:, -1] = p["terminal"]*end[:, -1]**2
    loss = temporary-end*impact-end*outside-end*shocks+inventory+terminal
    error = np.max(abs(opening-marked+(inventory+terminal).cumsum(axis=1)-loss.cumsum(axis=1)))
    require(np.isfinite(error) and error < 1e-10, "Marked wealth and execution costs disagree")
    market = dict(mid=mid[:-1], next_mid=mid[1:], flow=own, external=external, impact=impact,
                  outside_impact=outside, shock=shocks)
    accounts = dict(speed=speed, shares=quantity, price=price, inventory=end, cash=cash, wealth=marked,
                    temporary=temporary, market_pnl=end*impact, outside_pnl=end*outside,
                    shock_pnl=end*shocks, inventory_cost=inventory, terminal_cost=terminal, loss=loss)
    return market, accounts, error


def simulate(external, shocks, *, adaptive):
    """Current public outside speed arrives before orders. Mid-price innovation arrives afterwards."""
    p = calibration()
    public = array(external, (STEPS,))
    noise = array(shocks, (STEPS,))
    require(type(adaptive) is bool, "Expected a policy switch")
    ref = reference(p, STEPS)
    initial = np.take(p["initial"], COHORTS)
    speed = ref["speed"][COHORTS].copy()
    if adaptive:
        q = initial.copy()
        for t in range(STEPS):
            # Forecast the frozen internal schedule plus the conditional outside path.
            forecast = ref["flow"][t:]+public[t]*RHO**np.arange(STEPS-t)
            speed[:, t] = best_response(p, q, forecast, dt=DT)[:, 0]
            q += DT*speed[:, t]
    return _accounts(p, initial, speed, public, noise)


def deviations():
    """Optimize one deterministic deviation with all other traders on their CE8 paths."""
    p = calibration()
    ref = reference(p, STEPS)
    zero = np.zeros(STEPS)
    # Half Hessian divided by dt. Two trades share inventory risk on every date after both.
    idx = np.arange(STEPS)
    shared = STEPS-np.maximum.outer(idx, idx)
    H = p["eta"]*np.eye(STEPS)+p["phi"]*DT**2*shared+p["terminal"]*DT
    rows = []
    for copies in (1, 2, 5, 10):
        members = np.tile(COHORTS, copies)
        n = len(members)
        initial = np.take(p["initial"], members)
        speed = ref["speed"][members]
        before, base, _ = _accounts(p, initial, speed, zero, zero)
        # Changing speed by d shifts the population by d/N and changes this trader's
        # post-trade inventory. Include both terms when optimizing the deviation.
        scale = p["impact"]/(2*n)
        adjusted = H-scale*DT*(1+np.eye(STEPS))
        require(np.linalg.eigvalsh(adjusted)[0] > 0, "Nonconvex deviation")
        for group in range(len(p["initial"])):
            i = np.flatnonzero(members == group)[0]
            change = np.linalg.solve(adjusted, scale*base["inventory"][i])
            altered = speed.copy()
            altered[i] += change
            after, trial, _ = _accounts(p, initial, altered, zero, zero)
            shift = after["next_mid"]-before["next_mid"]
            gain = (base["loss"][i]-trial["loss"][i]).sum()
            require(np.max(abs(shift-p["impact"]*DT*change.cumsum()/n)) < 1e-11
                    and abs(gain-DT*change @ adjusted @ change) < 1e-11 and gain > 0,
                    "Unilateral deviation accounting mismatch")
            rows.append(dict(population=n, cohort=group, gain=gain, max_mid_change=np.max(abs(shift)),
                             **{f"change_{t}": v for t, v in enumerate(change)}))
    return pd.DataFrame(rows).set_index(["population", "cohort"])


def population_study():
    """Compare finite-population schedules under identical synthetic external shocks."""
    p = calibration()
    ref = reference(p, STEPS)
    errors = []
    for adaptive in (False, True):
        market, account, _ = simulate(np.zeros(STEPS), np.zeros(STEPS), adaptive=adaptive)
        errors.extend([np.max(abs(market["flow"]-ref["flow"])), np.max(abs(market["next_mid"]-ref["mid"][1:])),
                       np.max(abs(account["speed"]-ref["speed"][COHORTS])),
                       np.max(abs(account["inventory"]-ref["inventory"][COHORTS, 1:]))])
    require(max(errors) < 1e-11, "CE8 zero-shock comparison failed")

    seed, paths = 2003, 32
    rng = np.random.default_rng(seed)
    outside = rng.normal(0., .5, (paths, STEPS))
    for t in range(1, STEPS):
        outside[:, t] += RHO*outside[:, t-1]
    noise = rng.normal(0., .3*np.sqrt(DT), (paths, STEPS))
    markets, accounts, max_error = {}, {}, 0.
    for j in range(paths):
        for rule in ("fixed", "adaptive"):
            m, a, error = simulate(outside[j], noise[j], adaptive=rule == "adaptive")
            max_error = max(max_error, error)
            markets[j, rule] = pd.DataFrame(m).rename_axis("step")
            index = pd.MultiIndex.from_product([range(len(COHORTS)), range(STEPS)], names=["trader", "step"])
            frame = pd.DataFrame({k: v.ravel() for k, v in a.items()}, index=index)
            frame["cohort"] = np.repeat(COHORTS, STEPS)
            accounts[j, rule] = frame
    market = pd.concat(markets, names=["path", "rule"])
    account = pd.concat(accounts, names=["path", "rule"])
    loss = account.loss.groupby(level=["path", "rule"]).sum().unstack()/len(COHORTS)
    gap = loss.adaptive-loss.fixed
    changes = deviations()
    summary = dict(kind="synthetic finite population", seed=seed, paths=paths, population=len(COHORTS),
                   steps=STEPS, dt_days=DT, outside_rho=RHO, outside_innovation_sd=.5, daily_mid_sd=.3,
                   calibration=p, max_ce8_error=max(errors), max_wealth_error=max_error,
                   mean_loss_usd=loss.mean().to_dict(), adaptive_minus_fixed=gap.mean(),
                   paired_se=gap.sem(), max_gain_by_size=changes.gain.groupby(level=0).max().to_dict())
    return summary, dict(market=market, accounts=account, deviations=changes)
