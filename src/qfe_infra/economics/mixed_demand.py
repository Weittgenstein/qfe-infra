"""Random tastes, endogenous prices and ownership in finite differentiated markets."""
from itertools import product
from math import pi

import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import softmax

from ..numeric import finite_real as _real
from .structural import require


def _inputs(quality, taste, prices, sensitivity, dispersion, nodes):
    q, x, p = [np.asarray(values) for values in (quality, taste, prices)]
    require(q.ndim == 1 and len(q) > 0 and q.shape == x.shape == p.shape
            and all(v.dtype.kind in "fiu" and np.isfinite(v).all() for v in (q, x, p)),
            "Expected aligned finite product vectors")
    require(type(nodes) is int and nodes >= 3 and _real(sensitivity, "sensitivity") > 0
            and _real(dispersion, "dispersion") >= 0 and min(p) > 0, "Invalid price or taste distribution")
    return tuple(v.astype(float, copy=False) for v in (q, x, p))


def _demand(delta, x, alpha, sigma, rule, *, invert=False):
    z, w = rule
    indices = delta[:, None] + sigma*x[:, None]*z
    prob = softmax(np.vstack([indices, np.zeros(len(z))]), axis=0)[:-1]
    share = prob @ w
    derivative = np.diag(share) - (prob*w) @ prob.T
    if not invert:
        return share, -alpha*derivative
    shift = (prob*(x[:, None]-x @ prob)) @ (w*z)
    return share, -alpha*derivative, -np.linalg.solve(derivative, shift)


def _rule(nodes):
    z, w = np.polynomial.hermite_e.hermegauss(nodes)
    return z, w/np.sqrt(2*pi)


def _ownership(owners, n):
    ids = np.asarray(owners)
    require(ids.shape == (n,) and not pd.isna(ids).any()
            and all(isinstance(a, str) and a.strip() for a in owners), "Missing ownership")
    return ids[:, None] == ids


def mixed_shares(quality, taste, prices, *, sensitivity, dispersion, nodes=31):
    """Unit outside option, positive price disutility and a normal taste on one characteristic."""
    q, x, p = _inputs(quality, taste, prices, sensitivity, dispersion, nodes)
    s, jac = _demand(q-sensitivity*p, x, sensitivity, dispersion, _rule(nodes))
    require(np.isfinite(jac).all() and min(s) > 0 and s.sum() < 1, "Boundary product shares")
    return s, jac


def mixed_bertrand(quality, taste, costs, owners, *, sensitivity, dispersion, nodes=31):
    """Solve the differentiated Bertrand FOCs and check each firm's local curvature."""
    q, x, c = _inputs(quality, taste, costs, sensitivity, dispersion, nodes)
    same = _ownership(owners, len(c))
    rule = _rule(nodes)

    def compute(prices):
        return _demand(q-sensitivity*prices, x, sensitivity, dispersion, rule)

    def residual(prices):
        share, jac = compute(prices)
        return prices - c + np.linalg.solve(jac.T*same, share)

    def gradient(prices):
        share, jac = compute(prices)
        return share + (jac.T*same) @ (prices-c)

    sol = root(residual, c+1/sensitivity, tol=1e-11)
    prices = sol.x
    share, jac = compute(prices)
    error = float(max(abs(gradient(prices))))
    require(sol.success and min(prices-c) > 0 and 0 < share.sum() < 1 and min(share) > 0
            and max(abs(sol.fun)) < 1e-8 and error < 1e-9, "No interior price solution")
    steps = 1e-5*np.maximum(1., prices)
    hessian = np.column_stack([(gradient(prices+step)-gradient(prices-step))/(2*steps[j])
                                for j, step in enumerate(np.diag(steps))])
    curvature = max(float(np.linalg.eigvalsh(hessian[np.ix_(group, group)]).max()) for group in same)
    require(curvature < -1e-9, "Owner Hessian does not certify a strict local maximum")
    return dict(prices=prices, shares=share, jacobian=jac, max_first_order_error=error,
                largest_owner_curvature=curvature)


def participation(quality, taste, costs, owners, *, sensitivity, dispersion,
                  market_size, fixed, entry, incumbents, nodes=31):
    """Enumerate two-stage firm participation and reprice each active set."""
    _inputs(quality, taste, costs, sensitivity, dispersion, nodes)
    _ownership(owners, len(costs))
    names = tuple(dict.fromkeys(owners))
    incumbents = set(incumbents)
    require(1 <= len(names) <= 8 and set(fixed) == set(entry) == set(names)
            and incumbents <= set(names) and _real(market_size, "market size") > 0
            and all(_real(v, "fixed or entry cost") >= 0 for v in [*fixed.values(), *entry.values()]),
            "Invalid firm set or fixed costs")
    owners = np.asarray(owners)
    values = {}
    for state in product((False, True), repeat=len(names)):
        active = [firm for firm, enabled in zip(names, state, strict=True) if enabled]
        values[state] = np.zeros(len(names))
        if not active:
            continue
        use = np.isin(owners, active)
        q, x, c, ids = (np.asarray(v)[use] for v in (quality, taste, costs, owners))
        eq = mixed_bertrand(q, x, c, ids, sensitivity=sensitivity, dispersion=dispersion, nodes=nodes)
        profit = market_size*eq["shares"]*(eq["prices"]-c)
        for j, firm in enumerate(names):
            if state[j]:
                values[state][j] = profit[ids == firm].sum()-fixed[firm]
                if firm not in incumbents:
                    values[state][j] -= entry[firm]
    records = []
    for state, payoffs in values.items():
        gains = []
        for j in range(len(state)):
            other = (*state[:j], not state[j], *state[j+1:])
            gains.append(values[other][j]-payoffs[j])
        for j, firm in enumerate(names):
            records.append(dict(active=state, firm=firm, operates=state[j], incumbent=firm in incumbents,
                                payoff=float(payoffs[j]), deviation=float(gains[j]), pure=max(gains) <= 1e-8))
    return pd.DataFrame(records)


def paired_markets(*, pairs=16, seed=2601, dispersion=.65, sensitivity=1.25):
    """Synthetic cost instruments and matched opposite utility innovations for exact exclusion."""
    require(type(pairs) is int and pairs >= 2, "Need at least two market pairs")
    rng = np.random.default_rng(seed)
    owners = ["A", "B", "A", "C"]
    base = np.array([2., 1.9, 2.1, 1.75])
    x = np.array([1., .85, -1.1, -.8])
    rows = []
    for pair in range(pairs):
        shift = rng.uniform(-.6, .6, 4)
        costs = np.array([1.25, 1.15, 1.35, 1.05])+shift
        xi = .28*rng.normal(size=4)
        for sign in (-1, 1):
            q = base+sign*xi
            result = mixed_bertrand(q, x, costs, owners, sensitivity=sensitivity,
                                    dispersion=dispersion, nodes=51)
            for j, owner in enumerate(owners):
                rows.append(dict(market_ids=2*pair+int(sign > 0), product_ids=f"P{j}", firm_ids=owner,
                                 prices=result["prices"][j], shares=result["shares"][j], taste=x[j],
                                 cost_shift=shift[j], peer_shift=shift[j^1], other_shift=shift[j^2],
                                 truth_cost=costs[j], truth_quality=q[j]))
    return pd.DataFrame(rows)


def _instrument_check(data, instruments, min_partial):
    required = ["market_ids", "product_ids", "firm_ids", "prices", "shares", "taste"]
    require(isinstance(data, pd.DataFrame) and data.columns.is_unique and len(data)
            and isinstance(instruments, (tuple, list)) and len(instruments) >= 2
            and all(isinstance(s, str) and s.strip() for s in instruments)
            and len(set(instruments)) == len(instruments) and not set(instruments).intersection(required)
            and set([*required, *instruments]).issubset(data), "Need product keys and separate instruments")
    panel = data[required+list(instruments)].copy().reset_index(drop=True)
    require(not panel.isna().any().any() and not panel.duplicated(required[:2]).any()
            and all(isinstance(s, str) and s.strip() for s in panel.product_ids)
            and all(isinstance(s, str) and s.strip() for s in panel.firm_ids),
            "Missing or duplicate product identity")
    numeric = panel[["prices", "shares", "taste", *instruments]]
    require(all(d.kind in "fiu" for d in numeric.dtypes) and np.isfinite(numeric.to_numpy(dtype=float)).all()
            and panel.prices.min() > 0 and panel.shares.min() > 0
            and panel.groupby("market_ids").shares.sum().max() < 1, "Invalid price, share or instrument")
    # Pricing fixed effects need repeated products. Identification of the
    # random taste requires a separate, nonlinear Jacobian check after fitting.
    controls = pd.get_dummies(panel.product_ids, dtype=float).to_numpy()
    z = np.column_stack([controls, panel[list(instruments)]])
    price = panel.prices.to_numpy()
    require(len(price) > z.shape[1] and np.linalg.matrix_rank(z) == z.shape[1],
            "Dependent cost instruments")
    projection = np.linalg.qr(z, mode="reduced")[0]
    demeaned = price - controls @ np.linalg.lstsq(controls, price, rcond=None)[0]
    require(demeaned @ demeaned > 1e-14, "No within-product price variation")
    partial = np.linalg.norm(projection.T @ demeaned)**2/(demeaned @ demeaned)
    require(0 < _real(min_partial, "partial R squared floor") < 1 and partial >= min_partial,
            "Weak excluded price instruments")
    return panel, controls, projection, float(partial)


def estimate_demand(products, *, instruments, exclusion, nodes=25, start=.45, min_partial=.05):
    """One-step PyBLP GMM with product fixed effects and one normal taste coefficient."""
    if not isinstance(exclusion, str) or not exclusion.strip():
        raise ValueError("Supply an explicit exclusion argument")
    require(type(nodes) is int and 3 <= nodes <= 25 and 0 < _real(start, "initial dispersion") < 3,
            "Invalid quadrature size or start")
    panel, controls, projection, partial = _instrument_check(products, instruments, min_partial)
    require(panel.taste.abs().max() > 0, "No taste variation")
    import pyblp

    panel = panel.rename(columns={key: f"demand_instruments{j}" for j, key in enumerate(instruments)})
    spec = (pyblp.Formulation("0 + prices + C(product_ids)"), pyblp.Formulation("0 + taste"))
    problem = pyblp.Problem(spec, panel, integration=pyblp.Integration("product", size=nodes))
    options = pyblp.Optimization("l-bfgs-b", {"ftol": 1e-15, "gtol": 1e-11})
    fit = problem.solve(sigma=np.array([[start]]), sigma_bounds=(np.array([[0.]]), np.array([[3.]])),
                        method="1s", optimization=options, error_behavior="raise",
                        iteration=pyblp.Iteration("squarem", {"atol": 1e-13}))
    alpha, sigma = -float(fit.beta[0, 0]), float(fit.sigma[0, 0])
    require(fit.converged and alpha > 0 and 1e-6 < sigma < 3-1e-6,
            "Invalid demand sign, boundary taste estimate or failed optimization")
    # At fixed sigma, the one-step IV projection has a closed-form
    # coefficient. This also checks the price convention and column order.
    projected = projection.T @ np.column_stack([panel.prices, controls])
    coefficient = np.linalg.lstsq(projected, projection.T @ fit.delta, rcond=None)[0]
    iv_error = float(abs(coefficient[0, 0]+alpha))
    require(iv_error < 1e-8, "Independent price IV check failed")
    panel["cost"] = fit.compute_costs().ravel()
    panel["quality"] = fit.delta.ravel()+alpha*panel.prices
    panel["own_elasticity"] = np.nan
    diversion = fit.compute_diversion_ratios()
    error = 0.
    rule = _rule(nodes)
    shifts = np.zeros(len(panel))
    rows = []
    for market, data in panel.groupby("market_ids", sort=False):
        idx = data.index
        prices, shares = data.prices.to_numpy(), data.shares.to_numpy()
        q, x = data.quality.to_numpy(), data.taste.to_numpy()
        same = _ownership(data.firm_ids, len(data))
        s, jac, shifts[idx] = _demand(q-alpha*prices, x, alpha, sigma, rule, invert=True)
        c = prices+np.linalg.solve(jac.T*same, s)
        div = -jac.T/np.diag(jac)[:, None]
        np.fill_diagonal(div, 0.)
        np.fill_diagonal(div, 1.-div.sum(axis=1))
        difference = np.r_[shares-s, c-data.cost, (div-diversion[idx, :len(data)]).ravel()]
        require(np.isfinite(difference).all(), "Nonfinite share, cost or diversion ratio")
        error = max(error, np.max(abs(difference)))
        elasticities = jac*prices[None, :]/shares[:, None]
        panel.loc[idx, "own_elasticity"] = np.diag(elasticities)
        ids = data.product_ids.to_list()
        for i, j in product(range(len(idx)), repeat=2):
            rows.append(dict(market=market, source=ids[i], recipient=ids[j],
                             elasticity=elasticities[j, i], diversion=div[i, j]))
    require(error < 1e-7 and np.isfinite(panel.cost).all(), "Independent demand or markup check failed")
    jacobian = projection.T @ np.column_stack([controls, panel.prices, shifts])
    singular = np.linalg.svd(jacobian, compute_uv=False)
    require(singular[-1] > 1e-9*singular[0], "Underidentified nonlinear demand moments")
    report = dict(pyblp=pyblp.__version__, markets=panel.market_ids.nunique(),
                  observations=len(panel), exclusion=exclusion, instruments=list(instruments),
                  partial_r_squared=partial, nodes=nodes, start=start, sensitivity=alpha, dispersion=sigma,
                  objective=float(np.asarray(fit.objective).item()), condition=float(singular[0]/singular[-1]),
                  max_error=float(error), iv_error=iv_error)
    return report, panel, pd.DataFrame(rows)
