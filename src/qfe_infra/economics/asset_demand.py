"""CE10. Identify a two-fund CES demand system, then clear fixed supplies after flows."""
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd

from ..numeric import finite_array as _array
from ._asset_iv import identify
from .julia_bridge import _manifest
from .structural import array, benchmark, require


def calibration():
    from .investment import reference as firm

    firms = []
    for productivity in (.6, .8, 1.):
        constrained = firm(productivity=productivity, limit=.05).iloc[0]
        relaxed = firm(productivity=productivity, limit=None).iloc[0]
        firms.append(dict(productivity=productivity, capital=.5, limit=.05, value=constrained.value,
                          payout=constrained.payout, issuance=constrained.issuance, relaxed=relaxed.value))
    return dict(seed=10101, firms=firms, firm_index=list(range(3))*8, periods=40,
                first="2020-01-31", as_of="2023-05-05T00:00:00Z", investors=["growth", "income"],
                budgets=[550., 450.], truth=[1.4, 2.1], risky=[.75, .55], tilt=1.25,
                common_sd=.09, private_sd=.10, supply_sd=.05,
                designs=dict(strong=dict(supply=.22, taste=0.), weak=dict(supply=.001, taste=0.),
                             invalid=dict(supply=.22, taste=.08)),
                min_partial=.05, recovery_tol=.08, flow=.05, step=1e-5, max_iter=40,
                tol=1e-12, residual_tol=1e-9, derivative_tol=1e-7)


def reference(anchor, supply, budgets, weights, elasticity):
    """Independent SciPy clearing in levels. Weights are those at the anchor prices."""
    from scipy.optimize import least_squares

    base = _array(anchor, "anchor prices")
    funds = _array(budgets, "budgets")
    shares = array(supply, base.shape)
    eta = array(elasticity, funds.shape)
    w = array(weights, (funds.size, base.size))
    outside = 1-w.sum(axis=1)
    require(base.ndim == funds.ndim == 1 and base.size and funds.size and
            all(np.min(v) > 0 for v in (base, shares, funds, w, outside)) and np.min(eta) >= 1,
            "Expected positive prices, supplies, budgets and interior weights with eta >= 1")

    def allocation(log_relative):
        risky = w*np.exp(np.outer(1-eta, log_relative))
        return risky/(outside+risky.sum(axis=1))[:, None]

    def excess(x):
        return (funds @ allocation(x))/(base*shares)-np.exp(x)

    result = least_squares(excess, np.zeros_like(base), gtol=1e-13, xtol=1e-13)
    require(result.success and max(abs(result.fun)) < 1e-10, "Reference clearing failed")
    price = base*np.exp(result.x)
    quantity = funds[:, None]*allocation(result.x)/price
    return dict(price=price, quantity=quantity, cash=funds-quantity @ price)


def panel(p, design):
    """Matched innovations across designs. No counterfactual uses a future observation."""
    from .demand import Holding

    rng = np.random.default_rng(p["seed"])
    case = p["designs"][design]
    values = np.array([p["firms"][k]["value"] for k in p["firm_index"]])
    n = len(values)
    tilt = np.linspace(-p["tilt"], p["tilt"], n)
    risky = np.exp([tilt, -tilt])
    risky *= (p["risky"]/risky.sum(axis=1))[:, None]
    supply = (p["budgets"] @ risky)/values
    periods = pd.date_range(p["first"], periods=p["periods"], freq="ME", tz="UTC")
    for day in periods:
        z, noise, common, a, b = rng.normal(size=(5, n))
        shares = supply*np.exp(case["supply"]*z+p["supply_sd"]*noise)
        tastes = case["taste"]*z+p["common_sd"]*common+p["private_sd"]*np.array([a, b])
        raw = risky*np.exp(tastes)
        w = raw/(1-risky.sum(axis=1)+raw.sum(axis=1))[:, None]
        eq = reference(values, shares, p["budgets"], w, p["truth"])
        require(np.max(abs(eq["quantity"].sum(axis=0)-shares)) < p["residual_tol"], "Panel clearing error")
        for i, fund in enumerate(p["investors"]):
            for j in range(n):
                yield Holding(fund, f"A{j:02d}", day.date(), eq["quantity"][i, j], eq["price"][j], z[j],
                              day+pd.Timedelta(days=3), day+pd.Timedelta(days=4), f"CES/{design}", "first")


def _estimate(p):
    diagnostics, holdings = {}, {}
    for name, case in p["designs"].items():
        rows = list(panel(p, name))
        reports, samples = [], []
        restriction = ("Independent supply shifter excluded from tastes and fund budgets" if not case["taste"]
                       else "Supply shifter also enters tastes directly")
        for i, fund in enumerate(p["investors"]):
            report, sample = identify([r for r in rows if r.investor == fund], as_of=p["as_of"],
                                      identification=restriction, exclusion_valid=case["taste"] == 0.,
                                      min_partial=p["min_partial"])
            eta = p["truth"][i]
            report.update(truth=eta, iv_error=abs(eta+report["iv_slope"]))
            if name == "strong":
                require(report["decision"] == "admitted" and report["iv_error"] < p["recovery_tol"],
                        "Failed to recover the structural elasticity")
            else:
                require(report["elasticity"] is None, "An unidentified estimate entered the experiment")
            reports.append(report)
            samples.append(sample)
        diagnostics[name] = reports
        holdings[name] = pd.concat(samples).sort_index()
    return diagnostics, holdings


def _counterfactuals(p, estimates, sample):
    """Infer taste intercepts entirely from pre-flow holdings and outside balances."""
    require([r["investor"] for r in estimates] == p["investors"] and
            all(r["decision"] == "admitted" for r in estimates), "Weak or invalid identifying variation")
    common = sample.groupby(level=["period", "asset"])[["price", "supply_shift"]].nunique()
    require((common == 1).all().all(), "Inconsistent prices or supply shifts across funds")
    last = sample.loc[sample.index.get_level_values("period").max()]
    prices = last.price.unstack("investor")
    quantity = last.quantity.unstack("investor")[p["investors"]].to_numpy().T
    require((prices.nunique(axis=1) == 1).all() and len(prices) == len(p["firm_index"]),
            "Inconsistent benchmark holdings")
    base = prices.iloc[:, 0].to_numpy()
    w = quantity*base/np.asarray(p["budgets"])[:, None]
    estimated = [r["elasticity"] for r in estimates]
    p = dict(p, assets=prices.index.tolist(), price=base.tolist(), supply=quantity.sum(axis=0).tolist(),
             weights=w.tolist(), benchmark_date=str(sample.index.get_level_values("period").max()),
             sample_sha256=_manifest(sample, pd.Timestamp(p["as_of"]))["snapshot_sha256"])
    f, h = p["flow"], p["step"]
    p["cases"] = [dict(name=name, elasticity=eta, flow=[a, b], relax=relax)
                  for name, eta, a, b, relax in (
                      ("baseline", estimated, 0., 0., False),
                      ("transfer", estimated, f, -f, False),
                      ("reverse_transfer", estimated, -f, f, False),
                      ("inflow", estimated, f, 0., False),
                      ("small_plus", estimated, h, -h, False),
                      ("small_minus", estimated, -h, h, False),
                      ("known_elasticity", p["truth"], f, -f, False),
                      ("fixed_weight", [1., 1.], f, -f, False),
                      ("lower_endpoints", [r["ar"]["bounds"][0] for r in estimates], f, -f, False),
                      ("upper_endpoints", [r["ar"]["bounds"][1] for r in estimates], f, -f, False),
                      ("relax_finance", estimated, 0., 0., True))]
    return p


def _shift(p, case):
    funds = np.asarray(p["budgets"])
    values = np.asarray(p["price"])
    if case["relax"]:
        firms = [p["firms"][k] for k in p["firm_index"]]
        values = values*np.array([firm["relaxed"]/firm["value"] for firm in firms])
    return values, funds+funds.sum()*np.array(case["flow"])


def marginal_impact(p):
    """d log price / d shifted fraction of total funds, around the observed allocation."""
    funds, w = np.array(p["budgets"]), np.array(p["weights"])
    eta = np.asarray(p["cases"][0]["elasticity"])
    H = np.diag(np.array(p["price"])*p["supply"])
    for budget, slope, row in zip(funds, eta, w, strict=True):
        H += budget*(slope-1)*(np.diag(row)-np.outer(row, row))
    require(np.linalg.eigvalsh(H).min() > 0., "Singular market Jacobian")
    return np.linalg.solve(H, funds.sum()*(w[0]-w[1]))


def _numeric(raw, shape):
    require(all(type(v) in (int, float) for v in np.asarray(raw, dtype=object).flat),
            "Expected numeric solver data")
    return array(raw, shape)


def verify(p, results):
    n, m = len(p["assets"]), len(p["investors"])
    base, supply = np.array(p["price"]), np.array(p["supply"])
    diagnostics, prices = {}, {}
    for case, row in zip(p["cases"], results, strict=True):
        name = case["name"]
        require(row["name"] == name and row["assets"] == p["assets"]
                and row["investors"] == p["investors"], "Demand table keys differ")
        require(type(row["iteration"]) is int and 1 <= row["iteration"] <= p["max_iter"]
                and type(row["residual"]) in (float, int) and 0 <= row["residual"] <= p["tol"],
                "Market did not converge")
        price = _numeric(row["price"], (n,))
        q = _numeric(row["quantities"], (m, n))
        cash = _numeric(row["cash"], (m,))
        require(min(price.min(), q.min(), cash.min()) > 0., "Nonpositive equilibrium")
        anchor, funds = _shift(p, case)
        ref = reference(anchor, supply, funds, p["weights"], case["elasticity"])
        relative = np.max(abs(q.sum(axis=0)/supply-1))
        errors = dict(clearing=np.max(abs(q.sum(axis=0)-supply)),
                      budget=np.max(abs(q @ price+cash-funds)),
                      quantity=np.max(abs(q-ref["quantity"])), cash=np.max(abs(cash-ref["cash"])),
                      price=np.max(abs(price-ref["price"])),
                      funding=abs(price @ supply+cash.sum()-funds.sum()))
        if name == "baseline":
            errors["zero_shock"] = np.max(abs(price-base))
        elif name == "fixed_weight":
            errors["constant_weights"] = np.max(abs(price-funds @ p["weights"]/supply))
        require(relative <= p["tol"]+1e-14 and abs(relative-row["residual"]) < 1e-14 and
                max(errors.values()) < p["residual_tol"], "Market or investor accounting mismatch")
        prices[name] = price
        diagnostics[name] = dict(iterations=row["iteration"], residual=row["residual"], errors=errors,
                                 cap_change=(price-base) @ supply, min_return=min(price/base)-1,
                                 max_return=max(price/base)-1)
    derivative = (np.log(prices["small_plus"])-np.log(prices["small_minus"]))/(2*p["step"])
    error = np.max(abs(derivative-marginal_impact(p)))
    require(error < p["derivative_tol"], "Incorrect flow derivative")
    require(min(prices["transfer"]-base) < 0 < max(prices["transfer"]-base)
            and min(prices["inflow"]-base) > 0, "Unexpected price response to funding")
    return dict(cases=diagnostics, derivative_error=error,
                estimated_vs_true_max_return_gap=max(abs(prices["transfer"]-prices["known_elasticity"])/base))


def _tables(p, results):
    base, supply = np.array(p["price"]), np.array(p["supply"])
    issuer = pd.DataFrame([p["firms"][j] for j in p["firm_index"]], index=pd.Index(p["assets"], name="asset"))
    issuer["marginal_transfer"] = marginal_impact(p)
    markets, positions, accounts = {}, {}, {}
    for case, row in zip(p["cases"], results, strict=True):
        name = case["name"]
        price, q = np.array(row["price"]), np.array(row["quantities"])
        anchor, funds = _shift(p, case)
        markets[name] = pd.DataFrame(dict(price=price, prior=base, supply=supply,
            change=price/base-1, value_ratio=anchor/base, excess_shares=q.sum(axis=0)-supply),
            index=issuer.index)
        accounts[name] = pd.DataFrame(dict(budget=funds, flow=funds-p["budgets"], cash=row["cash"],
            equity=q @ price, elasticity=case["elasticity"]), index=pd.Index(p["investors"], name="investor"))
        for i, fund in enumerate(p["investors"]):
            w = q[i]*price/funds[i]
            slope = case["elasticity"][i]
            positions[name, fund] = pd.DataFrame(dict(shares=q[i], weight=w, own_slope=-slope+(slope-1)*w,
                                                      cross_slope=(slope-1)*w), index=issuer.index)
    return dict(issuers=issuer, market=pd.concat(markets, names=["case"]),
                accounts=pd.concat(accounts, names=["case"]),
                positions=pd.concat(positions, names=["case", "investor"]))


def asset_demand_study(**runtime):
    """Fit on dated holdings, then send the admitted counterfactuals in one Julia batch."""
    start = perf_counter()
    p = calibration()
    diagnostics, holdings = _estimate(p)
    p = _counterfactuals(p, diagnostics["strong"], holdings["strong"])
    units = dict(currency="real model dollars", quantity="shares", price="dollars per share",
                 flow="fraction of total initial budgets", time="static monthly snapshots",
                 supply_shift="independent standard normal", constraints="positive interior holdings and cash")
    estimation_seconds = perf_counter()-start
    report, results = benchmark("asset_demand", units, p, verify, **runtime)
    report.update(identification=diagnostics, estimation_seconds=estimation_seconds,
                  libraries={pkg: version(pkg) for pkg in ("linearmodels", "scipy", "pandas", "statsmodels")})
    tables = _tables(p, results)
    tables["holdings"] = pd.concat(holdings, names=["design"])
    return report, tables
