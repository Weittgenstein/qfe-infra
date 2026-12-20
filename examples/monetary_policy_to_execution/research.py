"""Research functions receive a materialized public prefix, never a provider."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from qfe_infra.corporate.expectations import implied_margins
from qfe_infra.corporate.valuation import dcf, wacc
from qfe_infra.economics.transmission import attribute
from .builders import rates
from .schema import INDEX, STOCKS, SCHEMA


@dataclass(frozen=True)
class Outlook:
    """Replace this mapping when the industry changes. Values are issuer totals in USD."""

    shares: int
    cash: int
    debt: int
    quarterly_sales: float
    ebit_margin: float
    annual_fcfe: float
    prior_fcfe: float
    revision: float
    annual_discount: float
    valuation: float
    channels: dict


def value(before, after, initial_rate, policy):
    f, r = after
    account = f.result.closing.account

    # A temporary inventory release is not a perpetual distribution.
    # Smooth one quarter with three at maintenance capital and unchanged working capital.
    def normalized(x):
        return x.fcfe + 3 * x.closing.account.net_income

    prior = normalized(before[0].result)
    annual = normalized(f.result)
    ke = 0.07 + policy
    # A five-year equity scenario plus a liquidation payment at opening book equity.
    flows = [[amount * 1.02**t for t in range(5)] for amount in (prior, annual)]
    if before[1]["shares"] != r["shares"]:
        raise ValueError("Reconcile share bases before decomposing revisions")
    for path, (forecast, _) in zip(flows, (before, after), strict=True):
        path[-1] += forecast.opening.account.equity
    news = attribute(flows, [[0.07 + initial_rate] * 5, [ke] * 5])
    price = dcf(flows[1], ke) / r["shares"]
    if abs(price - news["shocked"] / r["shares"]) > 1e-8:
        raise ValueError("Discount bridge failed")
    return Outlook(
        r["shares"],
        r["cash"],
        r["debt"],
        r["sales"],
        account.operating_income / account.revenue if account.revenue else 0.0,
        annual,
        prior,
        (annual - prior) / r["sales"],
        ke,
        price,
        {k: float(news[k]) / r["shares"] for k in ("base", "shocked", "cashflow_news", "discount_news")},
    )


def quote(view, security, field, stamp):
    rows = view.history(security, field)
    if not rows or rows[-1].period_end != stamp:
        raise ValueError(f"Missing {security} {field} at {stamp}")
    amount = rows[-1].read(SCHEMA[field])
    if not amount.is_integer() or amount < int(field != "depth"):
        raise ValueError("Expected whole cents or lots")
    return int(amount)


def features(info, outlooks, close):
    """Use market-implied expectations as features. Never treat a DCF gap as a return."""
    policy, mortgage, shock = rates(info)
    rows, valuation = [], {}
    if not outlooks:
        return None, {}, "incomplete filing"
    for symbol in STOCKS:
        o = outlooks[symbol]
        price = close[symbol] / 100
        ev = price * o.shares + o.debt - o.cash
        if ev <= 0:
            return None, {}, f"{symbol} nonpositive enterprise value"
        cost = wacc(o.annual_discount, policy + 0.02, 0.25, 0.2)
        grid = implied_margins(
            ev,
            o.quarterly_sales * 4,
            rates=[cost, cost + 0.01],
            growth=[0.0, 0.03],
            ronic=[0.10, 0.16],
            periods=[3, 7],
        )
        implied = [z["margin"] for z in grid if z["feasible"]]
        if not implied:
            return None, {}, f"{symbol} no feasible implied margin"
        valuation[symbol] = dict(
            quote=price,
            conditional_value=o.valuation,
            grid=grid,
            forecast_margin=o.ebit_margin,
            news=o.channels,
        )
        marks = info.history(symbol, "close")
        momentum = price * 100 / marks[-2].read(SCHEMA["close"]) - 1 if len(marks) > 1 else 0.0
        rows.append(
            [
                momentum,
                o.ebit_margin,
                o.valuation / price - 1,
                o.ebit_margin - np.mean(implied),
                o.revision,
                mortgage,
                shock,
                o.debt / (price * o.shares),
            ]
        )
    return np.array(rows), valuation, None


def allocate(book, prices, paths):
    """Exact CRRA optimum on a predeclared 10-point grid, with a turnover allowance."""
    nav = book.nav(prices)
    marks = np.array([prices[s] for s in STOCKS])
    current = np.array([book.positions.get(s, 0) for s in STOCKS])
    weights = np.array([v for v in product(range(5), repeat=3) if sum(v) == 8]) * 0.1
    lots = np.floor(nav * weights / marks).astype(int)
    fees = 3 * np.abs(lots - current).sum(axis=1)
    wealth = nav - fees + paths @ (lots * marks).T
    if np.any(wealth <= 0):
        raise ValueError("Infeasible scenario wealth")
    best = np.argmin((wealth**-2).mean(axis=0))
    return dict(zip(STOCKS, lots[best].tolist()))


def scenarios(prices, draws, index_returns):
    """Index exposure includes an empirical basis residual, independent of the Q premium."""
    if len(index_returns) < 2:
        raise ValueError("Insufficient market history")
    x = np.array([row[0] for row in index_returns])
    y = np.array([row[1] for row in index_returns])
    beta = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]
    residual = y - beta[0] - x * beta[1]
    rng = np.random.default_rng(701)
    market = beta[0] + beta[1] * draws.mean(axis=1) + rng.choice(residual, len(draws))
    return [
        {k: max(1, round(prices[k] * (1 + float(v)))) for k, v in zip((*STOCKS, INDEX), row)}
        for row in np.column_stack((draws, market))
    ]
