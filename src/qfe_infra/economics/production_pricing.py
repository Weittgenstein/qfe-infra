"""CE17. Optimal investment, household state prices and the replication of an unused claim."""
from importlib.metadata import version

import numpy as np
import pandas as pd

from ..corporate.valuation import dcf, wacc
from ..numeric import finite_real as _real
from . import dynamic_firm
from .structural import array, benchmark, require


COLUMNS = ("node", "capital", "investment", "distribution", "consumption", "sdf",
           "bond", "stock", "payment", "claim")


def _technology(p):
    """Express capital in the entire tree as k = initial + loading @ (I0, I1L, I1H)."""
    d = 1-p["depreciation"]
    initial = p["capital"]*d**np.array(p["year"])
    loading = np.zeros((len(initial), 3))
    for i, j in enumerate(p["parent"][1:], 1):
        loading[i] = d*loading[j]
        if j < 3:
            loading[i, j] += 1.
    return initial, loading


def _payments(p, z, x):
    base, loading = _technology(p)
    k = base+loading @ x
    distributions = dynamic_firm.surplus(p, k, z)
    distributions[:3] -= x+p["adjustment"]*x*x/2
    distributions[7:] = p["salvage"]*k[7:]
    return k, distributions


def _firm(p, z, prices):
    """The price-taking firm's strictly concave quadratic problem at fixed state prices."""
    base, loading = _technology(p)
    curvature = np.where(np.array(p["year"]) < 3, p["curvature"], 0.)
    marginal = np.where(np.array(p["year"]) < 3, z-p["curvature"]*base, p["salvage"])
    hessian = loading.T @ np.diag(prices*curvature) @ loading + np.diag(prices[:3]*p["adjustment"])
    require(np.linalg.eigvalsh(hessian).min() > 0., "Invalid investment curvature")
    return np.linalg.solve(hessian, loading.T @ (prices*marginal)-prices[:3])


def _probability(p):
    mass = np.array(p["probability"], dtype=float)
    children = np.bincount(p["parent"][1:], weights=mass[1:])
    require(np.allclose(children, 1., atol=1e-13, rtol=0.), "Invalid conditional probabilities")
    for i, parent in enumerate(p["parent"][1:], 1):
        mass[i] *= mass[parent]
    require(min(mass) > 0. and np.allclose(np.bincount(p["year"], weights=mass), 1., atol=1e-13, rtol=0.),
            "Invalid node probabilities")
    return mass


def calibration(*, strike=.65):
    strike = _real(strike, "strike")
    require(strike >= 0., "Negative strike")
    base = dynamic_firm.calibration()
    p = {k: base[k] for k in ("beta", "curvature", "adjustment", "depreciation", "salvage", "capital")}
    p.update(year=[0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], parent=[-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6],
             probability=[1., .45, .55, .65, .35, .25, .75, 1., 1., 1., 1.],
             risk_aversion=2., step=1e-5, max_iter=30, tol=1e-12, strike=strike)
    # Choose deterministic endowments so the unconstrained production plan
    # at constant beta permits a flat consumption path, including liquidation.
    z = np.array([.9]*7+[0.]*4)
    weights = _probability(p)*p["beta"]**np.asarray(p["year"])
    _, pay = _payments(p, z, _firm(p, z, weights))
    p["cases"] = [dict(name="flat", productivity=z.tolist(), endowment=(3.-pay).tolist()),
                  dict(name="risky", productivity=[.9]+[.65, 1.25]*3+[0.]*4, endowment=[3.]*7+[3.8]*4)]
    return p


def _planner(p, z, e, weights):
    """Maximize lifetime household utility directly over the three nonanticipating investments."""
    from scipy.optimize import minimize

    exponent = 1-p["risk_aversion"]

    def loss(x):
        _, pay = _payments(p, z, x)
        c = e+pay
        require(min(c) > 0., "Planner left the positive consumption region")
        return -weights @ c**exponent/exponent

    fit = minimize(loss, [.25]*3, method="SLSQP", bounds=[(0., 1.)]*3, options=dict(ftol=1e-14))
    require(fit.success and 0 < min(fit.x) <= max(fit.x) < 1, "Planner optimum unresolved")
    return fit.x


def _check(p, case, result):
    require(result["name"] == case["name"] and type(result["iteration"]) is int
            and 0 < result["iteration"] <= p["max_iter"], "Incorrect equilibrium result")
    nodes = len(p["year"])
    ids, k, inv, pay, c, m, bond, stock, payment, claim = array(result["rows"], (nodes, len(COLUMNS))).T
    require(np.array_equal(ids, np.arange(nodes)) and np.all(inv[:3] > 0) and not np.any(inv[3:])
            and min(c) > 0 and min(m) > 0 and min(bond[:7]) > 0 and max(bond[3:7])*p["salvage"] <= 1.,
            "Investment, consumption or discount domain")
    weights = _probability(p)*p["beta"]**np.asarray(p["year"])
    prices = weights*(c[0]/c)**p["risk_aversion"]
    parent = np.array(p["parent"])
    z, e = np.array(case["productivity"]), np.array(case["endowment"])
    capital, flows = _payments(p, z, inv[:3])
    household_wealth = prices @ (e+pay)
    demand = (weights/prices)**(1/p["risk_aversion"])
    demand *= household_wealth/(prices @ demand)
    index = np.array(p["year"]) == 2
    expected = np.where(index, np.maximum(pay-p["strike"], 0.), 0.)
    errors = dict(capital=max(abs(k-capital)), cash_flow=max(abs(flows-pay)), resources=max(abs(c-e-pay)),
                  household=max(abs(c-demand)), firm=max(abs(_firm(p, z, prices)-inv[:3])),
                  sdf=max(abs(m-np.r_[1., p["beta"]*(c[parent[1:]]/c[1:])**p["risk_aversion"]])),
                  stock=abs(stock[0]+pay[0]-prices @ pay), claim=abs(claim[0]-prices @ expected),
                  payment=max(abs(expected-payment)))
    planner = max(abs(_planner(p, z, e, weights)-inv[:3]))
    require(planner < 1e-6, "Equilibrium differs from planner")
    # Replicate both next-period financial wealth and the holdout using
    # the traded stock and bond, without using household marginal utilities.
    wealth, replica = demand-e, np.zeros(nodes)
    residuals = []
    for j in reversed(range(nodes)):
        children = np.flatnonzero(parent == j)
        if not children.size:
            residuals.extend((stock[j], bond[j], claim[j]))
            continue
        q = prices[children]/prices[j]
        cum_stock = pay[children]+stock[children]
        target = payment[children]+replica[children]
        residuals.extend((stock[j]-q @ cum_stock, bond[j]-sum(q), claim[j]-q @ target))
        if len(children) == 2 and case["name"] == "risky":
            spanning = np.column_stack([cum_stock, np.ones(2)])
            require(abs(np.linalg.det(spanning)) > 1e-6, "Held-out claim cannot be spanned")
            portfolio = np.linalg.solve(spanning, wealth[children])
            residuals.extend(portfolio-[1., 0.])
            replica[j] = np.array([stock[j], bond[j]]) @ np.linalg.solve(spanning, target)
        else:
            require(np.ptp(target) < 1e-10, "Unexpected risk in a deterministic branch")
            replica[j] = bond[j]*target[0]
        wealth[j] += q @ wealth[children]
    errors["clearing"] = max(abs(wealth-stock-pay))
    errors["replication"] = max(abs(replica-claim))
    errors["pricing"] = max(abs(np.asarray(residuals)))
    rate = None
    if case["name"] == "flat":
        rate = wacc(1/p["beta"]-1, 0., 0., 0.)
        errors["flat"] = max(abs(c-3.))
        errors["dcf"] = abs(pay[0]+dcf(pay[[1, 3, 7]], rate)-prices @ pay)
    require(max(errors.values()) < 1e-9, "Equilibrium or held-out claim failed independent checks")
    return dict(name=case["name"], investment=inv[0], cum_value=stock[0]+pay[0],
                bond=bond[0], risk_free_return=1/bond[0]-1, holdout=claim[0],
                phase32_wacc=rate, planner_error=planner, errors=errors)


def verify(p, results):
    return [_check(p, c, row) for c, row in zip(p["cases"], results, strict=True)]


def production_pricing_study(*, strike=.65, **runtime):
    p = calibration(strike=strike)
    meta, results = benchmark("production_pricing", dict(time="years", cash="real consumption goods",
                              stock="ex-distribution", bond="one-period unit payoff"), p, verify, **runtime)
    meta.update(sample="synthetic", scipy=version("scipy"))
    cases = {}
    for case, row in zip(p["cases"], results, strict=True):
        df = pd.DataFrame(row["rows"], columns=COLUMNS).set_index("node")
        cases[case["name"]] = df.assign(year=p["year"], parent=p["parent"], probability=_probability(p),
                                         productivity=case["productivity"], endowment=case["endowment"])
    return meta, dict(equilibria=pd.concat(cases, names=["case"]))


def replicate_claim(tree, *, stock=True):
    """Test attainability of a CE17 payment stream on an audited scenario tree.

    Use one-period bonds everywhere and optionally the ex-distribution stock.
    The household SDF and the model's claim prices are excluded from the fit.
    """
    columns = ["parent", "payment", "bond"] + (["distribution", "stock"] if stock else [])
    require(type(stock) is bool and isinstance(tree, pd.DataFrame) and len(tree) > 1
            and tree.columns.is_unique and set(columns).issubset(tree)
            and tree.index.equals(pd.RangeIndex(len(tree))), "Invalid replication tree")
    data = array(tree[columns].to_numpy(), (len(tree), len(columns)))
    parent, payment, bond = data[:, :3].T
    require(parent[0] == -1 and np.all(parent[1:] >= 0) and np.all(parent < np.arange(len(tree)))
            and np.array_equal(parent, np.floor(parent)), "Invalid node order")
    replica = np.zeros(len(tree))
    error = 0.
    for node in reversed(range(len(tree))):
        children = np.flatnonzero(parent == node)
        if not children.size:
            continue
        require(bond[node] > 0, "Invalid bond quote")
        target = (payment+replica)[children]
        payoffs = np.ones((children.size, 1))
        quotes = np.array([bond[node]])
        if stock:
            payoffs = np.column_stack([payoffs, data[children, 3]+data[children, 4]])
            quotes = np.append(quotes, data[node, 4])
        holdings = np.linalg.lstsq(payoffs, target, rcond=None)[0]
        error = max(error, float(np.max(abs(payoffs @ holdings-target))))
        if error > 1e-10:
            return dict(spanned=False, failed_node=node, price=None, error=error)
        replica[node] = quotes @ holdings
    return dict(spanned=True, failed_node=None, price=float(replica[0]), error=error)
