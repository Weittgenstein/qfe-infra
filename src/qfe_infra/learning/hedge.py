"""Delayed neural hedges for one physically settled call on Phase 18B paths."""
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr

from ..joint.revaluation import Leg, physical_paths
from ..stochastic import GBM

EXPIRY = 8
DATES = tuple(date(2024, 1, 2)+timedelta(days=t) for t in range(EXPIRY+2))
CALL = Leg(DATES[EXPIRY], 100., "call", -1)
MODEL = GBM(spot=100., drift=.06, volatility=.18, measure="P")
CAPITAL = 100000.
FEE = .0002
CONTRACT = .65
SEEDS = (21201, 21202, 21203)
BATCH = 64
UPDATES = 24
WIDTH = 8
EXPLORATION = .24


@dataclass(frozen=True)
class Scenarios:
    opening: np.ndarray
    close: np.ndarray
    rate: np.ndarray
    vol: np.ndarray
    mark: np.ndarray
    delta: np.ndarray
    features: np.ndarray


def scenarios(n, seed):
    paths = physical_paths(MODEL, DATES, paths=n, seed=seed)
    opening, close, rate, vol = np.stack([x.to_numpy() for x in paths]).transpose(2, 0, 1)
    # Vectorized Phase 18B term structures. The last decision precedes delivery.
    t = np.arange(EXPIRY, 0, -1)/365
    spot, short, level = (x[:, :EXPIRY] for x in (close, rate, vol))
    pv = CALL.strike*np.exp(-short*t*(1+.15*t))
    sigma = level*np.sqrt(t*(1+.2*t))
    d1 = np.log(spot/pv)/sigma + sigma/2
    delta = ndtr(d1)
    mark = spot*delta-pv*ndtr(d1-sigma)
    features = np.stack([np.ones_like(delta), 2*delta-1, (spot/CALL.strike-1)*25,
                         t*365/EXPIRY+0*spot, (level-.22)*10, (short-.03)*100], axis=-1)
    return Scenarios(opening, close, rate, vol, mark, delta, features)


def settle(s, targets):
    """Buy yesterday's target at today's open. Unwind the residual at the post-expiry open."""
    h = np.asarray(targets)
    if (h.shape != s.delta.shape or not np.isfinite(h).all() or (h < 0).any() or (h > 100).any()):
        raise ValueError("Expected one target in [0,100] per decision")
    delivered = -100.*(s.close[:, EXPIRY] > CALL.strike)
    trades = np.diff(np.column_stack([np.zeros(len(h)), h, -delivered]), axis=1)
    opening = s.opening[:, 1:]
    commission = abs(trades)*opening*FEE
    accrual = s.rate[:, :-1]/365
    fees = CONTRACT*(1+(delivered < 0))
    # Roll the cash account over each overnight and intraday subperiod.
    cash = CAPITAL+100*s.mark[:, 0]-CONTRACT
    shares = np.zeros(len(h))
    audit = cash-100*s.mark[:, 0]
    records = []
    for i in range(EXPIRY+1):
        overnight = cash*np.expm1(.75*accrual[:, i])
        trade = trades[:, i]
        cash = cash+overnight-trade*opening[:, i]-commission[:, i]
        day = cash*np.expm1(.25*accrual[:, i])
        cash += day
        spot = s.close[:, i+1]
        stock_pnl = shares*(spot-s.close[:, i])+trade*(spot-opening[:, i])
        shares += trade
        old = s.mark[:, i] if i < EXPIRY else 0.
        mark = s.mark[:, i+1] if i+1 < EXPIRY else 0.
        option_pnl = 100*(old-mark)
        if i+1 == EXPIRY:
            cash -= delivered*CALL.strike+CONTRACT*(delivered < 0)
            shares += delivered
            option_pnl -= 100*np.maximum(spot-CALL.strike, 0.)+CONTRACT*(delivered < 0)
        audit += overnight+day-commission[:, i]+stock_pnl+option_pnl
        nav = cash+shares*spot-100*mark
        records.append((cash, shares.copy(), nav, abs(nav-audit)))
    cash_history, inventory, nav, errors = np.stack(records, axis=2)
    if (not np.isfinite(nav).all() or errors.max() > 1e-7 or np.max(abs(shares)) > 1e-10):
        raise ArithmeticError("Unreconciled hedge")
    # Terminal regret relative to the initial cash carried at realized short rates.
    loss = CAPITAL*np.exp(accrual.sum(axis=1))-nav[:, -1]
    # Marginal terminal cost of each trade, compounded to the horizon. Use zero at the fee kink.
    remaining = np.exp(accrual[:, ::-1].cumsum(axis=1)[:, ::-1]-.75*accrual)
    slope = opening*(1+FEE*np.sign(trades))*remaining
    return dict(loss=loss, fees=fees+commission.sum(axis=1), gradient=-np.diff(slope, axis=1),
                errors=errors, inventory=inventory, nav=nav, trades=trades, cash=cash_history,
                delivery=delivered, commission=commission)


def policy(s, theta, noise=None):
    """Residual neural control around the Q delta. Features contain no next-open quantities."""
    hidden = np.tanh(s.features @ theta[:-1])
    residual = hidden @ theta[-1]
    d = np.clip(s.delta, 1e-8, 1-1e-8)
    latent = np.log(d/(1-d))+residual
    if noise is not None:
        latent = latent+EXPLORATION*noise
    return 100*expit(latent), hidden


def gradient(s, theta, noise=None):
    h, hidden = policy(s, theta, noise)
    outcome = settle(s, h)
    score = (outcome["loss"]/100)**2
    if noise is None:
        # Pathwise differentiation through target changes, costs and funding.
        dz = (2*outcome["loss"][:, None]/10000)*outcome["gradient"]*h*(1-h/100)
    else:
        # REINFORCE. The control variate excludes the sampled episode itself.
        baseline = (score.sum()-score)/(len(score)-1)
        dz = (score-baseline)[:, None]*noise/EXPLORATION
    da = dz[..., None]*(1-hidden**2)*theta[-1]
    first = s.features.reshape(-1, s.features.shape[-1]).T @ da.reshape(-1, WIDTH)
    last = (dz[..., None]*hidden).sum(axis=(0, 1))
    return score.mean(), np.vstack([first, last])/len(h)


def train(seed):
    """Both estimators see the same sequences of training paths and start from the same network."""
    rng = np.random.default_rng(seed)
    initial = rng.normal(0., .2, (7, WIDTH))
    initial[-1] = 0.
    models = {label: initial.copy() for label in ("pathwise", "reinforce")}
    history, failures = [], []
    for step in range(UPDATES):
        s = scenarios(BATCH, seed*100+step)
        exploration = rng.normal(size=s.delta.shape)
        for name, theta in list(models.items()):
            try:
                score, grad = gradient(s, theta, exploration if name == "reinforce" else None)
                norm = np.linalg.norm(grad)
                if not np.isfinite(norm+score):
                    raise ArithmeticError("Nonfinite policy update")
                theta -= .04*grad/max(1., norm)
                history.append(dict(seed=seed, estimator=name, step=step, objective=score, norm=norm))
            except (ValueError, ArithmeticError) as exc:
                failures.append(dict(seed=seed, estimator=name, step=step, error=str(exc)))
                del models[name]
    return models, history, failures


def hedge_study(*, test_seed=21209):
    policies, history, failures = {}, [], []
    for seed in SEEDS:
        models, trace, failed = train(seed)
        history.extend(trace)
        failures.extend(failed)
        policies.update({(method, seed): theta for method, theta in models.items()})
    s = scenarios(512, test_seed)
    outcomes, params, stats, ledgers = {}, {}, [], {}
    comparison = {("delta", 0): 100*s.delta}
    for key, theta in policies.items():
        comparison[key] = policy(s, theta)[0]
        params[key] = pd.DataFrame(theta)
    for (name, seed), h in comparison.items():
        result = settle(s, h)
        loss = result["loss"]
        if name == "delta":
            baseline = loss
        cutoff = np.quantile(loss, .95)
        gap = (loss-baseline)*(loss+baseline)
        stats.append(dict(estimator=name, seed=seed, mean=loss.mean(), std=loss.std(ddof=1),
                          loss_se=loss.std(ddof=1)/np.sqrt(len(loss)), rms=np.sqrt(np.mean(loss**2)),
                          p95=cutoff, tail_mean=loss[loss >= cutoff].mean(), mean_fees=result["fees"].mean(),
                          paired_mse_gap=gap.mean(), paired_se=gap.std(ddof=1)/np.sqrt(len(loss)),
                          max_error=result["errors"].max()))
        outcomes[name, seed] = pd.DataFrame(dict(loss=loss, costs=result["fees"], delivery=result["delivery"],
                                                 final_nav=result["nav"][:, -1], error=result["errors"].max(axis=1)))
        # A compact audit trail includes two contrasting delivery states when available.
        for i in np.unique([result["delivery"].argmin(), result["delivery"].argmax()]):
            ledgers[name, seed, int(i)] = pd.DataFrame(dict(
                requested=np.r_[h[i], 0.], prior_delta=np.r_[s.delta[i], 0.],
                prior_mark=np.r_[s.mark[i], 0.], prior_rate=s.rate[i, :-1], opening=s.opening[i, 1:],
                close=s.close[i, 1:], trade=result["trades"][i], commission=result["commission"][i],
                delivered=np.r_[np.zeros(EXPIRY-1), result["delivery"][i], 0.],
                cash=result["cash"][i], shares=result["inventory"][i], nav=result["nav"][i]),
                index=pd.Index(DATES[1:], name="date"))
    metrics = pd.DataFrame(stats).set_index(["estimator", "seed"])
    dispersion = metrics.rms.groupby(level=0).std().dropna().to_dict()
    summary = dict(objective="minimize mean squared funding-relative loss, USD 100 units", seeds=SEEDS,
                   selection="final network, exploration off", updates=UPDATES, batch=BATCH, paths=len(s.mark),
                   decisions=EXPIRY, test_seed=test_seed, exploration=EXPLORATION, seed_rms_sd=dispersion,
                   failures=failures, max_error=metrics.max_error.max(), capital=CAPITAL, stock_fee=FEE,
                   contract_fee=CONTRACT, width=WIDTH, strike=CALL.strike, expiry=CALL.expiry.isoformat())
    tables = dict(metrics=metrics, outcomes=pd.concat(outcomes, names=["estimator", "seed", "path"]),
                  ledger=pd.concat(ledgers, names=["estimator", "seed", "path"]), history=pd.DataFrame(history))
    if params:
        tables["weights"] = pd.concat(params, names=["estimator", "seed", "layer_row"])
    return summary, tables
