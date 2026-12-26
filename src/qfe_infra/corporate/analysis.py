"""Rebuild quarterly earnings, DuPont and operating capital measures from dated filings."""

from math import isclose, isfinite

from ..numeric import finite_real as _real
from .accounting import require_balanced, snapshot


def _fraction(value, name):
    result = _real(value, name)
    if not 0 <= result <= 1:
        raise ValueError(f"Expected {name} in [0, 1]")
    return result


def _delta(a, b):
    return None if a is None or b is None else a - b


def _mean(a, b):
    return None if a is None or b is None else (a + b) / 2


def _check(left, right, identity):
    if not isclose(left, right, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError(f"Inconsistent {identity}")


def _classify(row, operating_cash_fraction):
    """Separate interest-bearing funding from the liabilities of operations."""
    keys = ("operating_working_capital", "operating_assets", "operating_liabilities",
            "invested_capital", "financing_debt", "nonoperating_cash")
    amounts = dict.fromkeys(keys)
    if row is None:
        return amounts
    cash = getattr(row, "cash", None)
    short = getattr(row, "short_debt", None)
    long = getattr(row, "long_debt", None)
    ca = getattr(row, "current_assets", None)
    cl = getattr(row, "current_liabilities", None)
    if any(x is not None and x < 0 for x in (cash, ca, cl, short, long)):
        raise ValueError("Invalid cash, current balances or debt")
    if ((None not in (cash, ca) and cash > ca) or (None not in (short, cl) and short > cl)
            or (None not in (ca, row.assets) and ca > row.assets)
            or (None not in (cl, row.liabilities) and cl > row.liabilities)):
        raise ValueError("Inconsistent operating classification")
    if cash is not None:
        excluded = cash * (1 - operating_cash_fraction)
        amounts["nonoperating_cash"] = excluded
        amounts["operating_assets"] = _delta(row.assets, excluded)
        if None not in (ca, cl, short):
            amounts["operating_working_capital"] = ca - excluded - (cl - short)
    if None not in (short, long):
        debt = short + long
        if row.liabilities is not None and debt > row.liabilities:
            raise ValueError("Debt exceeds liabilities")
        amounts["financing_debt"] = debt
        amounts["operating_liabilities"] = _delta(row.liabilities, debt)
        capital = _delta(amounts["operating_assets"], amounts["operating_liabilities"])
        amounts["invested_capital"] = capital
        equity = getattr(row, "total_equity", None)
        if equity is None:
            equity = row.equity
        if None not in (capital, equity):
            _check(capital, equity + debt - amounts["nonoperating_cash"], "capital funding")
    return amounts


def _quarter(current, previous, *, tax_rate, cash_fraction, operating):
    require_balanced(current, previous)
    reasons = {}

    def ratio(name, numerator, denominator):
        if numerator is None or denominator is None:
            reasons[name] = "missing"
        elif denominator <= 0:
            reasons[name] = "nonpositive_denominator"
        else:
            result = numerator / denominator
            if not isfinite(result):
                raise ValueError(f"Nonfinite {name}")
            return result
        return None

    c = current
    assets = _mean(c.assets, getattr(previous, "assets", None))
    equity = _mean(c.equity, getattr(previous, "equity", None))
    cfo, profit = c.operating_cash_flow, c.net_income
    margin = ratio("net_margin", profit, c.revenue)
    turnover = ratio("asset_turnover", c.revenue, assets)
    leverage = ratio("equity_multiplier", assets, equity)
    roe = ratio("roe", profit, equity)
    dupont = None
    if None not in (margin, turnover, leverage):
        dupont = margin * turnover * leverage
        _check(dupont, roe, "DuPont identity")
    else:
        reasons["dupont"] = "incomplete_factors"
    metrics = dict(net_margin=margin, asset_turnover=turnover, equity_multiplier=leverage,
                   roe=roe, dupont=dupont, average_assets=assets, average_equity=equity,
                   accruals_to_assets=ratio("accruals_to_assets", _delta(profit, cfo), assets),
                   cash_conversion=ratio("cash_conversion", cfo, profit),
                   operating_cash_margin=ratio("operating_cash_margin", cfo, c.revenue),
                   cash_after_capex=_delta(cfo, c.capex))
    if operating:
        now = _classify(current, cash_fraction)
        old = _classify(previous, cash_fraction)
        wc = "operating_working_capital"
        capital = _mean(now["invested_capital"], old["invested_capital"])
        ebit = getattr(current, "operating_income", None)
        nopat = None if ebit is None else ebit - max(0, ebit) * tax_rate
        metrics.update(now, change_in_working_capital=_delta(now[wc], old[wc]),
                       average_invested_capital=capital, nopat=nopat, roic=ratio("roic", nopat, capital))
    else:
        reasons["roic"] = "outside_nonfinancial_sample"
    known = c.known_at if previous is None else max(c.known_at, previous.known_at)
    return dict(symbol=c.symbol, year=c.fiscal_year, quarter=c.quarter, filing=c.filing_id,
                previous=previous.filing_id if previous else None, known_at=known.isoformat(),
                metrics=metrics, exclusions=reasons)


def analyze(rows, as_of, *, nonfinancial, tax_rate, operating_cash_fraction=0.):
    """Quarterly, unannualized measures. Apply the operating split only to named issuers."""
    if isinstance(nonfinancial, str):
        raise ValueError("Supply a collection of nonfinancial issuer symbols")
    issuers = set(nonfinancial)
    tax = _fraction(tax_rate, "operating tax rate")
    fraction = _fraction(operating_cash_fraction, "operating cash fraction")
    panel = snapshot(rows, as_of)
    versions = {(s.symbol, s.ordinal): s for s in panel}
    return [_quarter(s, versions.get((s.symbol, s.ordinal - 1)), tax_rate=tax,
                     cash_fraction=fraction, operating=s.symbol in issuers) for s in panel]
