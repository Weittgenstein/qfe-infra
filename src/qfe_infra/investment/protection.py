"""Physical joint scenarios with cash-settled European put marks under Q."""
from math import exp, floor, fsum, log

from ..datasets.models import instant
from ..derivatives.european import EuropeanOption, black_scholes
from ..derivatives.surface import greeks
from ..numeric import finite_real as _real
from ..stochastic import GBM
from .account import Intent, integer


def _model(contract, spot, at, rate, volatility):
    years = (instant(contract.expiry)-instant(at)).total_seconds() / (365*86400)
    option = EuropeanOption(kind="put", strike=contract.strike, maturity=years)
    return GBM(spot=integer(spot, 1), volatility=volatility, measure="Q", drift=rate), option


def put_quote(contract, *, spot, as_of, rate, volatility):
    """Q mark in cents per index unit, ACT/365F, flat continuously compounded rate."""
    return round(black_scholes(*_model(contract, spot, as_of, rate, volatility)))


def chain_inputs(contract, calibration, as_of):
    """Freeze a dated fitted volatility and zero rate for a matched listed contract."""
    curve = calibration.curve
    expiry = instant(contract.expiry)
    if curve.as_of != instant(as_of) or curve.as_of.time() != expiry.time():
        raise ValueError("Curve and option clocks differ")
    rows = [r for r in calibration.rows if r.quote.kind == "put" and
            r.quote.expiry == expiry.date() and r.quote.strike == contract.strike]
    if len(rows) != 1:
        raise ValueError("Expected one matching put in cents")
    return dict(rate=curve.forward_rate(curve.as_of.date(), expiry.date()),
                volatility=rows[0].fitted_vol)


def _utility(wealth, gamma, tail):
    """Equal-mass observations, including the fractional observation at the tail cutoff."""
    values = sorted(wealth)
    count = len(values)
    boundary = tail*count
    i = floor(boundary)
    worst = (fsum(values[:i]) + ((boundary-i)*values[i] if i < count else 0.))/boundary
    if min(values) <= 0:
        return 0., worst
    if gamma == 1:
        return exp(fsum(map(log, values))/count), worst
    # Rescale in the direction that prevents overflow for high risk aversion.
    scale = min(values) if gamma > 1 else max(values)
    ce = scale*(fsum((v/scale)**(1-gamma) for v in values)/count)**(1/(1-gamma))
    return ce, worst


def protect(book, targets, prices, contract, scenarios, *, as_of, horizon, rate=.03,
            volatility=.2, gamma=3., tail=.1, max_loss=1., fee=1):
    """Rank three absolute targets using expected utility and an ES constraint.

    Each P scenario gives stock and index levels in cents at the same horizon.
    Both the current premium and the revaluation model are explicit. Residual
    cash earns zero, as it does in the simulated account.
    """
    at, end = instant(as_of), instant(horizon)
    g, alpha, cap = (_real(x, "risk preference") for x in (gamma, tail, max_loss))
    if not 0 < g or not 0 < alpha <= 1 or not 0 <= cap <= 1 or not scenarios:
        raise ValueError("Invalid preference, tail probability, loss cap or scenarios")
    book._check(at)
    key = contract.symbol
    if (book._decision is not None or book.puts.get(key) != contract or
            not at < end <= instant(contract.expiry) or set(targets) & (book.puts.keys() | book.indices)
            or not targets or book.positions.keys()-targets.keys()-{key}):
        raise ValueError("Expected a settled account, all stocks and one unexpired hedge")
    integer(fee)
    spot = integer(prices[contract.index], 1)
    premium = integer(prices[key])
    notional = sum(integer(prices[k], 1)*integer(v) for k, v in targets.items())
    count = max(1, round(notional/(spot*contract.multiplier)))
    strategies = {"equity": dict(targets), "reduce": {k: v//2 for k, v in targets.items()},
                  "put": dict(targets)}
    nav = book.nav(prices)
    model = _model(contract, spot, at, rate, volatility)
    delta = greeks(*model).delta
    rows = []
    for method, lots in strategies.items():
        lots[key] = count if method == "put" else 0
        charges = sum(abs(q-book.positions.get(k, 0))*fee for k, q in lots.items())
        cash = nav-charges-sum(q*prices[k]*book.multiplier(k) for k, q in lots.items())
        wealth = []
        for path in scenarios:
            # Portfolio and index can move in opposite directions under P.
            payoff = put_quote(contract, spot=path[contract.index], as_of=end,
                               rate=rate, volatility=volatility)
            stocks = sum(integer(path[k])*lots[k] for k in targets)
            wealth.append(cash + stocks + payoff*lots[key]*contract.multiplier)
        ce, worst = _utility(wealth, g, alpha)
        es = nav-worst
        feasible = (cash >= book.mandate.reserve and not book._blocked(lots, prices)
                    and min(wealth) > 0 and es <= cap*nav and (not lots[key] or premium > 0))
        rows.append(dict(method=method, targets=lots, ce=ce, es=es, feasible=feasible,
                         cash=cash, fees=charges, wealth=wealth, delta=lots[key]*contract.multiplier*delta,
                         q_price=round(black_scholes(*model)), premium=premium))
    best = max((r for r in rows if r["feasible"]), key=lambda r: r["ce"], default=None)
    intent = Intent("ABSTAIN") if best is None else Intent("REBALANCE", best["targets"])
    return intent, rows
