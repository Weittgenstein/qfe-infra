"""Conditional transmission of household budget shocks to products, operations and dated claims."""
from functools import lru_cache
from itertools import permutations
from math import expm1, fsum, log1p

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real
from .structural import require


def _vector(values, label, size=None):
    x = _array(values, label)
    require(x.ndim == 1 and x.size and (size is None or size == len(x)), f"Expected aligned {label}")
    return x


def _mass(weights, size=None):
    weights = _vector(weights, "weights", size)
    total = weights.sum()
    require(weights.min() >= 0 and 0 < total < np.inf, "Invalid weights")
    return weights / total


def demand(prices, quality, *, weights, outside, sensitivity, feasible):
    """Finite-mixture logit. Price derivatives condition on the current set of feasible alternatives."""
    p = _vector(prices, "prices")
    q = _vector(quality, "quality", len(p))
    mass = _mass(weights)
    outside = _vector(outside, "outside utility", len(mass))
    alpha = _vector(sensitivity, "price coefficients", len(mass))
    available = np.asarray(feasible)
    require(p.min() > 0 and alpha.min() > 0 and available.dtype.kind == "b"
            and available.shape == (len(mass), len(p)), "Invalid prices, coefficients or choice sets")
    utilities = np.column_stack([outside, q - np.outer(alpha, p)])
    require(np.isfinite(utilities).all(), "Nonfinite utility")
    utilities[:, 1:][~available] = -np.inf
    exp = np.exp(utilities-utilities.max(axis=1, keepdims=True))
    probabilities = exp/exp.sum(axis=1, keepdims=True)
    conditional = probabilities[:, 1:]
    total = mass @ probabilities
    # Each type contributes alpha times (s s' - diag(s)). Aggregate only after differentiation.
    kernel = (alpha*mass)[:, None]*conditional
    derivative = conditional.T @ kernel - np.diag(kernel.sum(axis=0))
    require(abs(total.sum()-1) < 1e-12 and np.isfinite(derivative).all(), "Unbalanced household market")
    elasticities = [None if share == 0 else (row*p/share).tolist()
                    for row, share in zip(derivative, total[1:], strict=True)]
    return dict(shares=total[1:].tolist(), outside=float(total[0]), conditional=conditional.tolist(),
                retained=probabilities[:, 0].tolist(), derivative=derivative.tolist(), elasticity=elasticities)


def financed_demand(prices, quality, *, weights, outside, sensitivity, liquid, debt_service,
                    rate, periods, down_payment):
    """Fixed-payment durable purchase versus retaining an existing good. Common payment period."""
    p = _vector(prices, "prices")
    w = _mass(weights)
    assets = _vector(liquid, "liquid resources", len(w))
    budget = _vector(debt_service, "payment capacity", len(w))
    i = _real(rate, "effective loan rate")
    fraction = _real(down_payment, "down payment")
    require(0 <= fraction <= 1 and i >= 0 and type(periods) is int and periods > 0
            and min(assets.min(), budget.min()) >= 0, "Invalid financing terms")
    deposit = p*fraction
    payment = (p-deposit)*(i/-expm1(-periods*log1p(i)) if i else 1/periods)
    eligible = (assets[:, None] >= deposit) & (budget[:, None] >= payment)
    result = demand(p, quality, weights=w, outside=outside, sensitivity=sensitivity, feasible=eligible)
    return dict(result, feasible=eligible.tolist(), payment=payment.tolist(), deposit=deposit.tolist())


def household_market(snapshot, shocks, *, prices, quality, rate, periods, down_payment,
                     service_share, outside, sensitivity, as_of=None, sensitivity_elasticity=0.):
    """Use model consumption as the budget proxy and bonds as liquid resources, all in CE5 goods."""
    from .reference import household_response
    h = household_response(snapshot, shocks, as_of=as_of)
    budget = np.add(h["consumption"], h["change"])
    fraction = _real(service_share, "payment share")
    require(0 < fraction <= 1 and budget.min() > 0, "Invalid consumption or payment share")
    power = _real(sensitivity_elasticity, "consumption elasticity of price sensitivity")
    alpha = _vector(sensitivity, "price coefficients", len(budget)) * (budget/h["consumption"])**power
    return financed_demand(prices, quality, weights=np.ones(len(budget)), outside=outside,
                           sensitivity=alpha, liquid=h["bonds"], debt_service=fraction*budget,
                           rate=rate, periods=periods, down_payment=down_payment)


def recover_sensitivity(prices, quality, *, outside, conditional, retained, feasible):
    """Recover a coefficient per type from interior probabilities and known price-free utilities."""
    p = _vector(prices, "prices")
    q = _vector(quality, "quality", len(p))
    u = _vector(outside, "outside utility")
    keep = _vector(retained, "outside shares", len(u))
    shares, mask = _array(conditional, "shares"), np.asarray(feasible)
    require(p.min() > 0 and keep.min() > 0 and shares.shape == mask.shape == (len(u), len(p))
            and mask.dtype.kind == "b" and np.all(shares[mask] > 0) and np.all(shares[~mask] == 0)
            and np.allclose(shares.sum(axis=1)+keep, 1., rtol=0, atol=1e-12), "Invalid conditional shares")
    estimates = []
    for h, enabled in enumerate(mask):
        if not enabled.any():
            estimates.append(None)
            continue
        y = q[enabled] - u[h] - (np.log(shares[h, enabled])-np.log(keep[h]))
        slope = np.linalg.lstsq(p[enabled, None], y, rcond=None)[0][0]
        require(slope > 0 and np.allclose(p[enabled]*slope, y, atol=1e-9, rtol=1e-10),
                "Inconsistent known-utility restriction")
        estimates.append(float(slope))
    return estimates


def competing_prices(costs, quality, owners, **households):
    """Solve interior multiproduct Bertrand conditions holding choice sets fixed (SciPy)."""
    from scipy.optimize import least_squares

    c = _vector(costs, "costs")
    require(c.min() >= 0 and len(owners) == len(c) and all(isinstance(f, str) and f.strip() for f in owners),
            "Invalid cost or ownership")
    ownership = np.equal.outer(owners, owners)

    def margins(markup):
        result = demand(c+markup, quality, **households)
        shares = np.asarray(result["shares"])
        slopes = ownership*np.asarray(result["derivative"]).T
        require(min(shares) > 0 and min(-np.diag(slopes)) > 0, "Interior sales required")
        return (shares + slopes @ markup) / -np.diag(slopes)

    start = np.full_like(c, 1/np.mean(_vector(households["sensitivity"], "price coefficients")))
    fit = least_squares(margins, start, bounds=(0, np.inf), ftol=1e-13, gtol=1e-13, xtol=1e-13)
    error = float(np.max(abs(margins(fit.x))))
    require(fit.success and error < 1e-9 and np.min(fit.x) > 0, "No interior pricing solution")
    result = demand(c+fit.x, quality, **households)
    return dict(result, prices=(c+fit.x).tolist(), markups=fit.x.tolist(), residual=error)


def _policy(prices, costs, orders, transition, *, state, periods, inventory, capacity, cash, credit,
            storage, rate, discount, expansion_cost, overhead, liquidation):
    """Finite-horizon dynamic program. Regime at t is observed before choosing price and production."""
    require(all(type(x) is int and x >= 0 for x in (inventory, capacity, state)) and
            type(periods) is int and periods > 0, "Expected integer state, horizon, capacity and inventory")
    funds = _real(cash, "cash")
    line = _real(credit, "credit")
    carry = _real(storage, "holding cost")
    interest = _real(rate, "loan rate")
    beta = _real(discount, "discount factor")
    fixed = _real(overhead, "overhead")
    invest = None if expansion_cost is None else _real(expansion_cost, "expansion cost")
    if liquidation is not None:
        liquidation = _real(liquidation, "liquidation per unit")
        require(liquidation >= 0, "Negative liquidation")
    require(min(funds, line, carry, interest, fixed) >= 0 and 0 < beta <= 1
            and (invest is None or invest > 0), "Invalid production or financing assumptions")
    n = len(costs)
    require(prices.ndim == 2 and prices.shape == orders.shape and prices.shape[0] == n
            and prices.shape[1] > 0 and 0 <= state < n and transition.shape == (n, n)
            and transition.min() >= 0 and np.allclose(transition.sum(axis=1), 1., atol=1e-12, rtol=0)
            and (prices > 0).all() and costs.min() >= 0 and np.all(orders >= 0)
            and np.array_equal(orders, np.floor(orders)), "Invalid operating menu or transition")
    # Production has no terminal salvage. A voluntary early exit can liquidate opening stocks.
    branches = [np.flatnonzero(row) for row in transition]

    @lru_cache(maxsize=None)
    def choose(t, z, stock, plant, budget):
        if t == periods:
            return 0., None
        value, decision = -np.inf, None
        if liquidation is not None:
            proceeds = liquidation*stock
            value = beta*proceeds
            decision = dict(exited=True, production=0, deliveries=0, inventory=0, expanded=0,
                            investment=0., price=None, orders=0, sales=0., borrowing=0., interest=0.,
                            liquidation=proceeds, cashflow=proceeds, cash=budget+proceeds)
        unit = float(costs[z])
        for price, quantity in zip(prices[z], orders[z], strict=True):
            price, quantity = float(price), int(quantity)
            limit = min(plant, max(0, quantity-stock)) if t == periods-1 else plant
            expansion = (0, 1) if invest is not None and t+1 < periods else (0,)
            for addition in expansion:
                capex = invest if addition else 0.
                for q in range(limit+1):
                    spend = q*unit + capex + fixed
                    debt = max(0., spend-budget)
                    if debt > line:
                        break
                    sold = min(stock + q, quantity)
                    remaining = stock + q - sold
                    revenue = price*sold
                    coupon = debt*interest
                    flow = revenue - spend - coupon - carry*remaining
                    closing = budget + flow
                    if closing < 0:
                        continue
                    continuation = fsum(transition[z, j]*choose(t+1, j, remaining, plant+addition, closing)[0]
                                        for j in branches[z])
                    candidate = beta*(flow+continuation)
                    if candidate > value:
                        value = candidate
                        decision = dict(exited=False, production=q, deliveries=sold, inventory=remaining,
                                        expanded=addition, investment=capex, price=price, orders=quantity,
                                        sales=revenue, borrowing=debt, interest=coupon, liquidation=0.,
                                        cashflow=flow, cash=closing)
        return value, decision

    value, _ = choose(0, state, inventory, capacity, funds)
    require(np.isfinite(value), "No feasible operating plan")
    # Retain only reachable decisions, including the response to each possible next regime.
    policy = []

    def record(t, z, stock, plant, budget, probability, parent):
        if t == periods:
            return
        v, action = choose(t, z, stock, plant, budget)
        idx = len(policy)
        policy.append(dict(period=t+1, regime=int(z), parent=parent, probability=probability,
                           value=v, capacity=plant, **action))
        if not action["exited"]:
            for j in branches[z]:
                record(t+1, j, action["inventory"], plant+action["expanded"], action["cash"],
                       probability*float(transition[z, j]), idx)

    record(0, state, inventory, capacity, funds, 1., None)
    choose.cache_clear()
    # Forward valuation uses unconditional path probabilities rather than Bellman values.
    pv = fsum(a["probability"] * beta**a["period"] * a["cashflow"] for a in policy)
    require(abs(pv-value) < 1e-9*max(1., abs(pv)), "Operating policy fails forward valuation")
    return dict(value=value, policy=policy)


def operations(prices, costs, orders, *, inventory, capacity, cash, credit=0., storage=0.,
               rate=0., discount=.97, expansion_cost=None, overhead=0., liquidation=None):
    """Optimize a deterministic conditional plan. Unfilled sales expire at the end of each period."""
    p = _vector(prices, "prices")
    c = _vector(costs, "costs", len(p))
    d = _vector(orders, "orders", len(p))
    # The deterministic chain advances to the next period with certainty.
    transition = np.eye(len(c))[np.minimum(np.arange(len(c))+1, len(c)-1)]
    result = _policy(p[:, None], c, d[:, None], transition, state=0, periods=len(c),
                     inventory=inventory, capacity=capacity, cash=cash, credit=credit, storage=storage,
                     rate=rate, discount=discount, expansion_cost=expansion_cost, overhead=overhead,
                     liquidation=liquidation)
    policy = result["policy"]
    return dict(value=result["value"], **{k: [r[k] for r in policy] for k in policy[0]
                                          if k not in ("period", "regime", "parent", "probability", "value")})


def markov_operations(prices, costs, orders, transition, *, state, periods, inventory, capacity, cash,
                      credit=0., storage=0., rate=0., discount=.97, expansion_cost=None,
                      overhead=0., liquidation=None):
    """Regime by price menu, integer demand, and an exogenous row-stochastic regime transition."""
    return _policy(_array(prices, "prices"), _vector(costs, "costs"), _array(orders, "orders"),
                   _array(transition, "transition"), state=state, periods=periods,
                   inventory=inventory, capacity=capacity, cash=cash, credit=credit, storage=storage,
                   rate=rate, discount=discount, expansion_cost=expansion_cost, overhead=overhead,
                   liquidation=liquidation)


def _paths(values, name):
    x = _array(values, name)
    if x.ndim == 2:
        x = x[:, None, :]
    require(x.ndim == 3 and x.shape[0] == 2 and min(x.shape) > 0,
            "Expected two regimes, one or more scenarios and a payment horizon")
    return x


def attribute(cashflows, rates, *, weights=None, risk_free=None):
    """Symmetric repricing of two conditional valuation scenarios using effective rates per period."""
    flows = _paths(cashflows, "cash flows")
    cost = np.broadcast_to(_paths(rates, "discount rates"), flows.shape)
    mass = _mass(np.ones(flows.shape[1]) if weights is None else weights, flows.shape[1])
    channels = ["cashflow", "discount"] if risk_free is None else ["cashflow", "risk_free", "premium"]
    if risk_free is not None:
        base_rates = np.broadcast_to(_paths(risk_free, "risk-free rates"), flows.shape)
        premia = cost-base_rates

    def value(active):
        r = (cost[int("discount" in active)] if risk_free is None else
             base_rates[int("risk_free" in active)]+premia[int("premium" in active)])
        require(np.all(r > -1), "Invalid actual or counterfactual discount rate")
        discounts = np.cumprod(1/(1+r), axis=1)
        pv = mass @ np.sum(discounts*flows[int("cashflow" in active)], axis=1)
        return _real(pv, "conditional present value")

    base, shocked = value(set()), value(set(channels))
    contributions = {key: [] for key in channels}
    # Average each channel's marginal contribution over every update order.
    for order in permutations(channels):
        active, previous = set(), base
        for key in order:
            active.add(key)
            updated = value(active)
            contributions[key].append(updated-previous)
            previous = updated
    news = {key+"_news": fsum(v)/len(v) for key, v in contributions.items()}
    if risk_free is not None:
        news["discount_news"] = news["risk_free_news"] + news["premium_news"]
    require(abs(base+news["cashflow_news"]+news["discount_news"]-shocked) <
            1e-10*max(1, abs(base), abs(shocked)), "Repricing does not reconcile")
    return dict(base=base, shocked=shocked, **news)


def claim_values(cashflows, sdf, *, weights, cost_of_equity, cost_of_debt=0.,
                 tax_rate=0., debt_weight=0., shield_flows=None):
    """Compare finite annual FCFF and tax shields with a cumulative state-price kernel under P."""
    from ..corporate.valuation import value_operations

    cf, kernel = _array(cashflows, "FCFF"), _array(sdf, "cumulative discount factors")
    require(cf.ndim == 2 and min(cf.shape) > 0 and cf.shape == kernel.shape and kernel.min() > 0,
            "Expected positive cumulative SDF on every scenario and date")
    mass = _mass(weights, len(cf))
    cost, schedule = value_operations(mass @ cf, cost_of_equity=cost_of_equity,
                                     cost_of_debt=cost_of_debt, tax_rate=tax_rate, debt_weight=debt_weight)
    require(shield_flows is not None or not schedule.shield.any(), "Missing state-contingent tax shields")
    shields = np.zeros_like(cf) if shield_flows is None else _array(shield_flows, "tax shields")
    require(shields.shape == cf.shape and shields.min() >= 0
            and np.allclose(mass @ shields, schedule.shield, rtol=1e-10, atol=1e-10),
            "Tax shield amounts differ from the financing convention")
    total = cf+shields
    discount = mass @ kernel
    risky = mass @ (kernel*total)
    covariance = mass @ ((kernel-discount)*(total-mass @ total))
    safe = discount*(mass @ total)
    require(np.allclose(safe+covariance, risky, rtol=1e-10, atol=1e-10),
            "SDF price does not reconcile to bond prices and covariance")
    return dict(wacc=cost["wacc"], operations=cost["operations"], apv=cost["apv"],
                state_value=float(risky.sum()), gap=float(risky.sum()-cost["operations"]),
                cash_value=float(np.sum(mass @ (kernel*cf))),
                shield_value=float(np.sum(mass @ (kernel*shields))), bond_prices=discount.tolist(),
                risk_adjustment=covariance.tolist())
