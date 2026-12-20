"""CE11. Sequential one-share quotes and a separate Gaussian call auction."""
from math import comb, isfinite

import numpy as np
import pandas as pd

from .information import adverse_selection
from .structural import benchmark, require


def calibration():
    """Use a two-stock version of CE10 to construct two possible terminal values."""
    from .asset_demand import reference

    market = dict(anchor=[100., 100.], supply=[4., 3.], weights=[[.6, .1], [.2, .5]],
                  elasticity=[1.4, 2.1])
    values = [float(reference(**market, budgets=[500+x, 500-x])["price"][0]) for x in (-50, 50)]
    quotes = [
        dict(name=name, prior=prior, informed=a, cost=c, low=lo, high=hi)
        for name, prior, a, c, lo, hi in (
            ("symmetric", .5, 0., 0., 80., 120.), ("processing", .5, 0., .05, 80., 120.),
            ("private", .5, .4, 0., 80., 120.), ("both", .5, .4, .05, 80., 120.),
            ("skewed", .2, .25, 0., 80., 120.), ("fund_flow", .5, .4, 0., *values))]
    auctions = [dict(name=name, value_sd=v, noise_sd=u, insider=active)
                for name, v, u, active in [("uninformed", 20., 100., False),
                                            ("base", 20., 100., True), ("deep", 20., 200., True),
                                            ("volatile", 40., 100., True)]]
    return dict(orders=6, quotes=quotes, auctions=auctions, root_tol=1e-14, max_iter=80,
                abs_tol=1e-10, market=dict(**market, transfers=[-50, 50], initial_budgets=[500, 500]))


def reference(s, orders):
    """Closed-form binomial mixture for reach, Phase 14E log odds for quotes."""
    a, c, lo, hi, prior = (s[k] for k in ("informed", "cost", "low", "high", "prior"))
    require(type(orders) is int and 1 <= orders <= 32 and
            all(type(v) in (float, int) and isfinite(v) for v in (a, c, lo, hi, prior)) and
            0 <= a < 1 and c >= 0 and 0 < prior < 1 and 0 < lo < hi, "Invalid quote parameters")
    clock = pd.date_range("2000-01-01", periods=orders, freq="s", tz="UTC")
    rows = []
    # All paths with the same counts are equivalent. A final dummy sign is
    # used only to request the two pre-trade quotes after that history.
    for b in range(orders):
        signs = pd.Series([1]*b + [-1]*(orders-b), index=clock)
        path = adverse_selection(signs, low=lo, high=hi, prior=prior, informed=a, as_of=clock[-1])
        for k in range(b, orders):
            node = path.iloc[k]
            u, d = (1+a)/2, (1-a)/2
            reach = comb(k, b)*(prior*u**b*d**(k-b) + (1-prior)*d**b*u**(k-b))
            require(reach > 0, "Unrepresentable state probability")
            if a:
                require(node.bid-c >= lo and node.ask+c <= hi, "Informed trader would abstain")
            loss = (1-a)*node.spread/2
            rows.append(dict(name=s["name"], order=k+1, buys=b, reach=reach, prior=node.prior,
                             value=node.value, buy_probability=node.buy_probability, bid=node.bid-c,
                             ask=node.ask+c, spread=node.spread+2*c, information=node.spread,
                             processing=2*c, informed_profit=loss-a*c,
                             noise_loss=loss+(1-a)*c, dealer_loss=loss, dealer_gain=loss))
    return pd.DataFrame(rows).set_index(["name", "order", "buys"]).sort_index()


def _error(actual, expected):
    require(actual.index.is_unique and actual.index.equals(expected.index)
            and set(actual.columns) == set(expected.columns), "Mismatched equilibrium keys")
    require(all(pd.api.types.is_numeric_dtype(t) and t.kind in "fiu" for t in actual.dtypes),
            "Invalid equilibrium value")
    return float(np.max(np.abs(actual[expected.columns].to_numpy()-expected.to_numpy())))


def _frames(result):
    require(isinstance(result, dict) and set(result) == {"nodes", "auctions"},
            "Expected quote and auction tables")
    for records in result.values():
        require(isinstance(records, list) and records and all(
            isinstance(r, dict) and isinstance(r.get("name"), str)
            and all(type(x) in (float, int) and isfinite(x) for k, x in r.items() if k != "name")
            for r in records), "Malformed solver records")
    nodes = pd.DataFrame(result["nodes"])
    require({"order", "buys"} <= set(nodes) and nodes.order.dtype.kind in "iu"
            and nodes.buys.dtype.kind in "iu", "Invalid order history")
    return (nodes.set_index(["name", "order", "buys"]).sort_index(),
            pd.DataFrame(result["auctions"]).set_index("name").sort_index())


def verify(p, result):
    nodes, auctions = _frames(result)
    expected = pd.concat([reference(s, p["orders"]) for s in p["quotes"]]).sort_index()
    quote_error = _error(nodes, expected)
    reach = nodes.reach.groupby(level=["name", "order"]).sum()
    q = nodes.buy_probability
    residuals = dict(quote_error=quote_error, mass=float((reach-1).abs().max()),
                     price=float((q*(nodes.ask-nodes.processing/2)
                                  +(1-q)*(nodes.bid+nodes.processing/2)-nodes.value).abs().max()),
                     dealer=float((nodes.dealer_gain-nodes.dealer_loss).abs().max()),
                     transfers=float((nodes.noise_loss-nodes.informed_profit-nodes.processing/2).abs().max()))
    rows = []
    for s in p["auctions"]:
        v, u = s["value_sd"], s["noise_sd"]
        active = s["insider"]
        rows.append(dict(name=s["name"], beta=u/v if active else 0., impact=v/(2*u) if active else 0.,
                         insider_profit=u*v/2 if active else 0., noise_loss=u*v/2 if active else 0.,
                         posterior_variance=v*v/(1+active)))
    it = auctions.pop("iterations")
    require(it.dtype.kind in "iu" and all(int(s["insider"]) <= it[s["name"]] <=
            p["max_iter"]*s["insider"] for s in p["auctions"]), "Invalid iteration count")
    residuals["auction_error"] = _error(auctions, pd.DataFrame(rows).set_index("name").sort_index())
    require(all(x <= p["abs_tol"] for x in residuals.values()), "Equilibrium verification failed")
    return residuals


def liquidity_study(**runtime):
    from scipy import __version__

    p = calibration()
    units = dict(time="one incoming order", quantity="shares", price="model dollars per share",
                 impact="model dollars per share squared", profit="model dollars per arrival",
                 auction_profit="model dollars per auction")
    summary, result = benchmark("liquidity", units, p, verify, **runtime)
    nodes, auctions = _frames(result)
    columns = ["spread", "information", "processing", "informed_profit", "noise_loss",
               "dealer_gain", "dealer_loss"]
    means = nodes[columns].mul(nodes.reach, axis=0).groupby(level=["name", "order"]).sum()
    summary.update(pandas=pd.__version__, scipy=__version__, source="synthetic")
    return summary, dict(quotes=nodes, expected=means, auctions=auctions)
