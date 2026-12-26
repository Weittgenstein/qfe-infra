"""CE15. Dated product markets, excluded cost shifts and multiproduct Bertrand pricing."""
from importlib.metadata import version
from itertools import product

import numpy as np
import pandas as pd

from ..numeric import finite_array as _array, finite_real as _real
from .structural import array, benchmark, require


def calibration():
    return dict(products=["A1", "A2", "B1"], owners=["A", "A", "B"], quarter="2025Q1",
                quality=[2.1, 1.8, 1.95], costs=[1.1, 1.3, 1.2], truth=1.25, taste_sd=.18,
                designs=dict(strong=[.3, 0.], weak=[.0001, 0.], invalid=[.3, .12]),
                min_partial=.05, shock=.2, step=1e-4, tol=1e-13, max_iter=200,
                examples=[dict(region="North", size=12000, market=5),
                          dict(region="South", size=8000, market=54)],
                fixed_costs={"A": 1500., "B": 900.},
                single=dict(cost=2., scale=8000., elasticity=2.5),
                entry=dict(discount=.95, streams=[[100., 80., 50.], [100., -80., 50.]]))


def _shares(utility):
    from scipy.special import softmax
    return softmax(np.r_[utility, 0.])


def bertrand(quality, costs, owners, alpha):
    """Solve one static logit market. Markups are absolute amounts per unit."""
    from scipy.optimize import root

    v, c = _array(quality, "quality"), _array(costs, "costs")
    a = _real(alpha, "price coefficient")
    require(v.ndim == 1 and v.size > 0 and c.shape == v.shape and a > 0 and c.min() >= 0
            and isinstance(owners, (list, tuple, np.ndarray)) and len(owners) == len(c)
            and all(isinstance(f, str) and f.strip() for f in owners), "Invalid product market")
    ownership = np.equal.outer(owners, owners)

    def residual(markup):
        s = _shares(v-a*(c+markup))[:-1]
        return markup - 1/a - ownership @ (s*markup)

    fit = root(residual, np.full(len(c), 1/a), tol=1e-11)
    price = c+fit.x
    shares = _shares(v-a*price)
    require(fit.success and min(shares) > 0 and min(fit.x) > 0 and max(abs(fit.fun)) < 1e-10,
            "No interior Bertrand solution")
    return dict(price=price, share=shares[:-1], outside=float(shares[-1]), markup=fit.x)


def _panel(p, design):
    """Full factorial markets balance the excluded shift exactly against independent quality shocks."""
    cost_shift, violation = p["designs"][design]
    rows = []
    for market, shocks in enumerate(product((-1., 1.), repeat=6)):
        z, taste = np.split(np.asarray(shocks), 2)
        c = p["costs"] + cost_shift*z
        v = p["quality"] + p["taste_sd"]*taste + violation*z
        eq = bertrand(v, c, p["owners"], p["truth"])
        for j, name in enumerate(p["products"]):
            rows.append(dict(market=market, product=name, owner=p["owners"][j], instrument=z[j],
                             price=eq["price"][j], share=eq["share"][j], outside=eq["outside"],
                             true_cost=c[j], true_quality=v[j]))
    return pd.DataFrame(rows)


def identify(sample, *, exclusion_valid, min_partial=.05):
    """Instrument logit price with a cost shift after product effects. Exclusion is a maintained assumption."""
    from ..econometrics import iv_2sls

    require(type(exclusion_valid) is bool and 0 < min_partial < 1, "Invalid identification assumptions")
    d = sample.reset_index(drop=True)
    require(not d.empty and not d[["market", "product"]].isna().any().any(), "Missing product market keys")
    g = d.groupby("market")
    require(not d.duplicated(["market", "product"]).any() and d.price.gt(0).all()
            and d.share.gt(0).all() and d.outside.gt(0).all() and g.outside.nunique().eq(1).all()
            and np.allclose(g.share.sum()+g.outside.first(), 1., rtol=0., atol=1e-12)
            and np.isfinite(d[["price", "share", "outside", "instrument"]]).all().all(),
            "Invalid market shares or observations")
    d["log_odds"] = np.log(d.share/d.outside)
    cols = ["log_odds", "price", "instrument"]
    y, x, z = (d[cols]-d.groupby("product")[cols].transform("mean")).to_numpy().T
    partial = (z @ x)**2/((z @ z)*(x @ x)) if min(z @ z, x @ x) > 0 else 0.
    report = dict(exclusion_valid=exclusion_valid, partial_r_squared=float(partial), alpha=None)
    if not exclusion_valid:
        return dict(report, status="invalid_exclusion")
    if partial < min_partial or z @ x <= 0:
        return dict(report, status="weak_or_wrong_sign")
    fit = iv_2sls(d.log_odds, d[["price"]], d[["instrument"]],
                  controls=pd.get_dummies(d["product"], drop_first=True, dtype=float),
                  cov="cluster", clusters=d.market)
    alpha = -float(fit.regression.params.price)
    require(abs(alpha+(z @ y)/(z @ x)) < 1e-10
            and abs(partial-fit.first_stage.loc["price", "partial_r_squared"]) < 1e-10,
            "Independent IV mismatch")
    if alpha <= 0:
        return dict(report, status="wrong_demand_sign")
    return dict(report, status="admitted", alpha=alpha, ols_alpha=float(-(x @ y)/(x @ x)))


def _scenarios(p, sample, estimate):
    require(estimate["status"] == "admitted", "Product demand unidentified")
    a = estimate["alpha"]
    require(abs(a-p["truth"]) < 1e-10, "Failed to recover price sensitivity")
    cases = []
    for region in p["examples"]:
        d = sample[sample.market == region["market"]].set_index("product").loc[p["products"]]
        s = d.share.to_numpy()
        v = np.log(s/d.outside.to_numpy())+a*d.price.to_numpy()
        ownership = np.equal.outer(p["owners"], p["owners"])
        slope = a*(np.diag(s)-np.outer(s, s))
        cost = d.price.to_numpy()-np.linalg.solve(ownership*slope, s)
        require(max(abs(cost-d.true_cost)) < 1e-10 and max(abs(v-d.true_quality)) < 1e-10,
                "Inversion failed to recover synthetic primitives")
        for name, delta in (("baseline", 0.), ("shock", p["shock"]), ("up", p["step"]), ("down", -p["step"])):
            shifted = cost.copy()
            shifted[0] += delta
            cases.append(dict(**region, name=name, costs=shifted.tolist(), quality=v.tolist()))
    return dict(p, cases=cases, alpha=a)


def _pyblp(sample, alpha):
    import pyblp

    data = sample.rename(columns=dict(market="market_ids", owner="firm_ids", product="product_ids",
                                      instrument="demand_instruments0", price="prices", share="shares"))
    fit = pyblp.Problem(pyblp.Formulation("0 + prices + C(product_ids)"), data).solve(method="1s")
    error = max(abs(float(fit.beta[0, 0])+alpha),
                max(abs(fit.compute_costs().ravel()-sample.true_cost)),
                max(abs(fit.compute_profits().ravel()-(sample.price-sample.true_cost)*sample.share)))
    require(error < 1e-8, "PyBLP disagrees on demand, costs or normalized profits")
    return dict(version=version("pyblp"), error=float(error))


def _check_market(p, case, row):
    a, n = p["alpha"], len(p["products"])
    require((row["region"], row["name"]) == (case["region"], case["name"])
            and type(row["iterations"]) is int and 0 < row["iterations"] <= p["max_iter"],
            "Unexpected market result")
    price, share, volume, contribution = array(row["products"], (n, 4)).T
    v, c = np.array(case["quality"]), np.array(case["costs"])
    owners = np.equal.outer(p["owners"], p["owners"])
    sol = bertrand(v, c, p["owners"], a)
    derivative = array(row["derivative"], (n, n))
    h = p["step"]
    numeric = np.column_stack([(_shares(v-a*(price+d))[:-1]-_shares(v-a*(price-d))[:-1])/(2*h)
                               for d in np.eye(n)*h])
    foc = share + (owners*derivative.T) @ (price-c)
    error = max(np.max(abs(price-sol["price"])), np.max(abs(share-sol["share"])),
                abs(_real(row["outside"], "outside share")-sol["outside"]), np.max(abs(foc)),
                np.max(abs(volume-case["size"]*share)), np.max(abs(contribution-volume*(price-c))))
    require(error < 1e-9 and np.max(abs(numeric-derivative)) < 1e-8,
            "Price, share, derivative or issuer contribution mismatch")
    # Differentiate p - c = 1 / [alpha (1 - firm share)] at the pre-shock solution.
    jacobian = np.eye(n)-(owners @ derivative)/(a*(1-owners @ share)**2)[:, None]
    return price, np.linalg.solve(jacobian, np.eye(n)[0]), float(error)


def verify(p, result):
    prices, responses, errors = {}, {}, []
    for case, row in zip(p["cases"], result["markets"], strict=True):
        price, passthrough, err = _check_market(p, case, row)
        key = case["region"], case["name"]
        prices[key], responses[key] = price, passthrough
        errors.append(err)
    response_error = {}
    for region in p["examples"]:
        key = region["region"]
        empirical = (prices[key, "up"]-prices[key, "down"])/(2*p["step"])
        gap = max(abs(empirical-responses[key, "baseline"]))
        require(gap < 1e-7, "Incorrect pass-through")
        response_error[key] = float(gap)
    single = p["single"]
    price, quantity = array(result["single"], (2, 2)).T
    eta = single["elasticity"]
    recovered = -np.diff(np.log(quantity))[0]/np.diff(np.log(price))[0]
    mc = np.array([single["cost"], single["cost"]+p["shock"]])
    require(abs(recovered-eta) < 1e-10 and max(abs((price-mc)/price-1/eta)) < 1e-10
            and max(abs(quantity-single["scale"]*price**(-eta))) < 1e-9, "Incorrect monopoly solution")
    break_even = []
    for stream, entry in zip(p["entry"]["streams"], result["entry"], strict=True):
        pv = np.cumsum(np.array(stream)*p["entry"]["discount"]**np.arange(1, len(stream)+1))
        options = np.r_[0., pv]
        threshold = float(max(options))
        require(abs(entry["threshold"]-threshold) < 1e-10 and entry["operated"] == int(options.argmax())
                and entry["enter"] == [True, False, False], "Incorrect entry or irreversible exit")
        break_even.append(threshold)
    return dict(elasticity=float(recovered), break_even=break_even,
                passthrough_error=response_error, max_market_error=max(errors))


def _tables(p, result):
    products = []
    for case, row in zip(p["cases"], result["markets"], strict=True):
        d = np.array(row["derivative"])
        for j, (price, share, volume, contribution) in enumerate(row["products"]):
            cost = case["costs"][j]
            products.append(dict(quarter=p["quarter"], region=case["region"], scenario=case["name"],
                                 product=p["products"][j], owner=p["owners"][j], cost=cost, price=price,
                                 markup=price-cost, share=share, outside=row["outside"], units=volume,
                                 own_elasticity=d[j, j]*price/share, contribution=contribution))
    goods = pd.DataFrame(products)
    issuer = goods.groupby(["quarter", "scenario", "owner"]).contribution.sum().to_frame()
    issuer["fixed_cost"] = issuer.index.get_level_values("owner").map(p["fixed_costs"])
    issuer["profit"] = issuer.contribution-issuer.fixed_cost
    return dict(products=goods.set_index(["quarter", "region", "scenario", "product"]), issuers=issuer)


def product_market_study(*, with_pyblp=False, **runtime):
    p = calibration()
    panels = {k: _panel(p, k) for k in p["designs"]}
    reports = {k: identify(x, exclusion_valid=p["designs"][k][1] == 0., min_partial=p["min_partial"])
               for k, x in panels.items()}
    require(all(reports[k]["alpha"] is None for k in ("invalid", "weak")), "Failed identification control")
    p = _scenarios(p, panels["strong"], reports["strong"])
    units = dict(price="USD per unit", size="potential unit purchases per region-quarter",
                 profit="USD per quarter", entry="USD, end-of-year operating flows")
    meta, result = benchmark("product_market", units, p, verify, **runtime)
    tables = _tables(p, result)
    tables["observations"] = pd.concat(panels, names=["design", "row"])
    meta.update(sample="synthetic", identification=reports, single=result["single"], entry=result["entry"],
                libraries={k: version(k) for k in ("scipy", "linearmodels", "pandas")},
                pyblp=_pyblp(panels["strong"], p["alpha"]) if with_pyblp else None)
    return meta, tables
