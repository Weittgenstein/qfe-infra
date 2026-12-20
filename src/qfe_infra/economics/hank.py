"""CE5. Finite-life HANK with idiosyncratic risk and constrained portfolios."""
import numpy as np

from .structural import array, benchmark, require


def calibration():
    return dict(periods=12, assets=[1, 2], gross=1.01, spending=.10, dividend=.003,
                income_risk=.25, equity_risk=.45, beta_price=.99, slope=.08,
                phi_pi=1.5, phi_y=.125, shock=.0001, persistence=.5,
                young=[.28, .40, .56, .66, .76, .86, .96, 1.12],
                old=[.24, .26, .27, .29, .31, .33, .34, .36],
                beta=[.91, .92, .93, .94, .95, .96, .97, .98],
                difference=1e-6, solve_tol=1e-12, budget_tol=1e-9, kkt_tol=1e-9,
                derivative_tol=1e-5, response_tol=1e-6)


CHANNELS = ("direct_rate", "rate_feedback", "earnings", "fiscal", "repricing", "dividend")
RESPONSES = ("output", "inflation", "log_price", "consumption")
SCENARIOS = ("steady", "positive", "negative", "half", "minus_half", "news", "minus_news")


def _risks(p):
    income = 1 + p["income_risk"]*np.array([-1, -1, 1, 1])
    resale = 1 + p["equity_risk"]*np.array([-1, 1, -1, 1])
    return income, resale


def _check_path(p, row, shock, assets, debt, price, initial, *, transfers=None):
    """Audit levels, including inherited assets, and each conditional retirement budget."""
    T, n = p["periods"], len(p["beta"])
    path = array(row["path"], (T, 9))
    t, m, y, pi, nominal, r, tax, q, consumption = path.T
    require(np.array_equal(t, np.arange(1, T+1)) and np.allclose(m, shock, atol=1e-15, rtol=0),
            "Invalid shock path")
    require(min(y.min(), q.min(), nominal.min(), r.min(), consumption.min()) > 0, "Invalid levels")
    tol = p["budget_tol"]
    d = p["dividend"] if assets == 2 else 0.
    require(assets == 2 or np.all(q == 1.), "Unexpected equity price")
    rules = np.array([pi - p["beta_price"]*np.r_[pi[1:], 0.] - p["slope"]*np.log(y),
                      np.log(nominal/p["gross"]) - p["phi_pi"]*pi - p["phi_y"]*np.log(y) - shock,
                      r*np.exp(pi) - np.r_[p["gross"], nominal[:-1]]])
    require(np.max(abs(rules)) < tol, "Price or rate equation failed")
    govt = np.max(abs(tax + debt - p["spending"] - r*debt))
    require(govt < tol, "Government budget failed")
    a = array(row["agents"], (T*n, 9)).reshape(T, n, 9)
    require((a[:, :, 0] == t[:, None]).all() and (a[:, :, 1] == np.arange(1, n+1)).all(),
            "Invalid cohort keys")
    b, h, c = a[:, :, 2:5].transpose(2, 0, 1)
    old = a[:, :, 5:]
    require(min(c.min(), old.min()) > 0 and min(b.min(), h.min()) >= 0, "Infeasible household choices")
    income, resale = _risks(p)
    next_y = np.r_[y[1:], 1.]
    next_r = np.r_[r[1:], nominal[-1]]
    payoff = np.outer(np.r_[q[1:], price], resale) + d*next_y[:, None]
    young_budget = (1-d)*np.outer(y, p["young"]) - tax[:, None] - b - q[:, None]*h - c
    if transfers is not None:
        young_budget += array(transfers, (T, n))
    old_budget = ((1-d)*np.outer(next_y, p["old"])[:, :, None]*income + (next_r[:, None]*b)[:, :, None]
                  + h[:, :, None]*payoff[:, None, :] - old)
    budgets = max(np.max(abs(young_budget)), np.max(abs(old_budget)))
    require(budgets < tol, "Household budget failed")
    beta = np.array(p["beta"])
    marginal = beta[None, :, None]/old
    bond_grad = 1/c - next_r[:, None]*marginal.mean(axis=2)
    kkt = np.max(abs(np.minimum(b, bond_grad)))
    if assets == 2:
        equity_grad = q[:, None]/c - (payoff[:, None, :]*marginal).mean(axis=2)
        kkt = max(kkt, np.max(abs(np.minimum(h, equity_grad))))
    require(kkt < p["kkt_tol"], "Household KKT failed")
    markets = max(np.max(abs(b.mean(axis=1)-debt)), np.max(abs(h.mean(axis=1)-(assets-1))))
    require(markets < tol, "Asset markets failed")
    # At t=0 the old own steady-state assets but experience realized prices and returns.
    previous = np.vstack([initial, a[:-1, :, 2:4].mean(axis=1)])
    retired = (1-d)*y*np.mean(p["old"]) + r*previous[:, 0] + (q+d*y)*previous[:, 1]
    goods = max(np.max(abs(consumption + p["spending"] - y)),
                np.max(abs(c.mean(axis=1) + retired - consumption)))
    require(goods < tol, "Goods market failed")
    return dict(government=govt, household=budgets, kkt=kkt, assets=markets, goods=goods)


def _local_derivatives(p, steady, assets, price):
    """Differentiate active Euler equations in quantities, holding inactive positions fixed.

    Columns are five current and five next-period inputs. Rows are mean young
    consumption, expected old consumption, bond holdings and equity holdings.
    """
    income, resale = _risks(p)
    d = p["dividend"] if assets == 2 else 0.
    unit = np.eye(10)
    prices = np.array([1., price])
    payoffs = np.column_stack((np.full(4, p["gross"]), price*resale+d))
    dp = np.stack([np.zeros(10), unit[3]])
    df = np.stack([np.tile(unit[5], (4, 1)), np.outer(resale, unit[8]) + unit[9]], axis=1)
    total = np.zeros((4, 10))
    for i, state in enumerate(array(steady, (len(p["beta"]), 9))):
        beta = p["beta"][i]
        a, cy, co = state[2:4], state[4], state[5:]
        free = a > 0
        dy = p["young"][i]*unit[1] - unit[2] - a @ dp
        do = np.outer(income*p["old"][i], unit[6]) + np.einsum("sik,i->sk", df, a)
        hess = np.outer(prices, prices)/cy**2 + beta/4 * (payoffs.T/co**2) @ payoffs
        residual = dp/cy - np.outer(prices, dy)/cy**2 - beta/4 * (
            (df/co[:, None, None]).sum(axis=0) - (payoffs.T/co**2) @ do)
        da = np.zeros((2, 10))
        da[free] = np.linalg.solve(hess[np.ix_(free, free)], -residual[free])
        total += np.vstack([dy - prices @ da, (do + payoffs @ da).mean(axis=0), da])
    return total / len(steady)


def _check_jacobians(p, steady, assets, debt, price, J):
    T = p["periods"]
    d = p["dividend"] if assets == 2 else 0.
    y, pi = J["output"], J["inflation"]
    require(np.max(abs(pi - p["slope"]*y - p["beta_price"]*np.vstack([pi[1:], np.zeros(T)])))
            < p["derivative_tol"], "Linear Phillips curve failed")
    rate = p["gross"] * (np.vstack([np.zeros(T), np.eye(T)+p["phi_pi"]*pi+p["phi_y"]*y])
                         - np.vstack([pi, np.zeros(T)]))
    direct = p["gross"] * np.vstack([np.zeros(T), np.eye(T)])
    extend = lambda v: np.vstack([v, np.zeros(T)])
    inputs = [direct, rate-direct, (1-d)*extend(y), debt*rate, price*extend(J["log_price"]), d*extend(y)]
    local = _local_derivatives(p, steady, assets, price)
    initial = [debt, np.mean(p["old"]), 0, assets-1, assets-1]
    errors = []
    demands = np.zeros((2, T, T))
    for key, j, x in zip(CHANNELS, (0, 0, 1, 2, 3, 4), inputs, strict=True):
        block = local[:, j, None, None]*x[:-1] + local[:, j+5, None, None]*x[1:]
        implied = block[0] + np.vstack([initial[j]*x[0], block[1, :-1]])
        errors.append(np.max(abs(implied-J[key])))
        demands += block[2:]
    errors.extend([np.max(abs(demands)), np.max(abs(sum(J[k] for k in CHANNELS)-J["consumption"])),
                   np.max(abs(y-J["consumption"]))])
    require(max(errors) < p["derivative_tol"], "Sequence-space channel or clearing derivative failed")
    return max(errors)


def _check_economy(p, assets, result):
    T = p["periods"]
    require(result["assets"] == assets, "Unexpected HANK asset count")
    debt, price = array([result["debt"], result["price"]], (2,))
    require(debt > 0 and price > 0 and (assets == 2 or price == 1), "Invalid steady prices")
    J = {k: array(result["jacobian"][k], (T, T)) for k in RESPONSES + CHANNELS}
    require(assets == 2 or not np.any(J["log_price"]), "Unexpected stock price response")
    shock = p["shock"]*p["persistence"]**np.arange(T)
    news = np.eye(T)[T//2]*p["shock"]
    shocks = [np.zeros(T), shock, -shock, shock/2, -shock/2, news, -news]
    paths = result["paths"]
    stats = [_check_path(p, row, s, assets, debt, price, [debt, assets-1])
             for row, s in zip(paths, shocks, strict=True)]
    levels = np.array([row["path"] for row in paths])
    require(np.max(abs(levels[0, :, [2, 7]].T - [1., price])) < p["budget_tol"],
            "Invalid steady state")
    steady = np.array(paths[0]["agents"])[:len(p["beta"])]
    derivative = _check_jacobians(p, steady, assets, debt, price, J)
    central, linear = [], []
    for i in (1, 3, 5):
        s = shocks[i]
        actual = levels[i:i+2, :, [2, 3, 7, 8]].copy()
        actual[:, :, 0] = np.log(actual[:, :, 0])
        actual[:, :, 2] = np.log(actual[:, :, 2]/price)
        actual[:, :, 3] -= 1-p["spending"]
        predicted = np.column_stack([J[k] @ s for k in RESPONSES])
        central.append(np.max(abs((actual[0]-actual[1])/2 - predicted))/max(s))
        linear.append(np.max(abs(levels[i, :, 2]-1 - predicted[:, 0])))
    require(max(central) < p["response_tol"] and linear[1] > 0 and 3.7 < linear[0]/linear[1] < 4.3,
            "Perturbed equilibrium response failed")
    return dict(assets=assets, debt=debt, price=price, jacobian_error=derivative,
                perturbation_errors=central, output_error=linear, halving_ratio=linear[0]/linear[1],
                impact={key: J[key][0] @ shock for key in J},
                constrained_bonds=int(np.sum(steady[:, 2] == 0)),
                max_residuals={k: max(x[k] for x in stats) for k in stats[0]})


def verify(p, result):
    return [_check_economy(p, assets, row) for assets, row in zip(p["assets"], result, strict=True)]


def hank_study(**runtime):
    return benchmark("hank", "model periods, gross returns, log monetary shocks", calibration(), verify, **runtime)
