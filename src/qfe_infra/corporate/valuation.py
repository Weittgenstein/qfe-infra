"""Issuer valuation in nominal USD. Rates are effective decimals per payment period."""
from dataclasses import asdict, dataclass
from datetime import date
from math import fsum, isclose
from statistics import median

import pandas as pd

from ..datasets.models import identifier, instant, session_date
from ..numeric import finite_real as _real


def _nonnegative(value, name):
    x = _real(value, name)
    if x < 0:
        raise ValueError(f"Expected nonnegative {name}")
    return x


def _fraction(value, name):
    x = _nonnegative(value, name)
    if x > 1:
        raise ValueError(f"Expected {name} at most one")
    return x


def _rate(value, name):
    x = _real(value, name)
    if x <= -1:
        raise ValueError(f"Expected {name} above -100%")
    return x


def _path(values):
    if isinstance(values, (str, bytes, dict, set, frozenset)) or not hasattr(values, "__iter__"):
        raise ValueError("Expected ordered cash flows")
    path = tuple(_real(x, "cash flow") for x in values)
    if not path:
        raise ValueError("Expected at least one future cash flow")
    return path


def fcff(nopat, capex, depreciation, delta_working_capital):
    """After-tax operating earnings less net investment. Capex is a positive use."""
    return fsum((_real(nopat, "NOPAT"), -_nonnegative(capex, "capex"),
                 _nonnegative(depreciation, "depreciation"),
                 -_real(delta_working_capital, "operating working capital change")))


def fcfe(firm_cash_flow, interest, tax_rate, net_borrowing):
    """Common equity cash flow with full deductibility and debt as the only senior claim."""
    return fsum((_real(firm_cash_flow, "FCFF"), _real(net_borrowing, "net borrowing"),
                 -_nonnegative(interest, "interest") * (1 - _fraction(tax_rate, "tax rate"))))


def wacc(cost_of_equity, cost_of_debt, tax_rate, debt_weight):
    """Target D/(D+E) by market value. The cost of debt is pre-tax."""
    weight = _fraction(debt_weight, "debt weight")
    tax = _fraction(tax_rate, "tax rate")
    return ((1 - weight) * _rate(cost_of_equity, "cost of equity")
            + weight * _nonnegative(cost_of_debt, "cost of debt") * (1 - tax))


def dcf(cash_flows, rate, *, terminal_value=0.):
    """Present value at zero of end-of-period flows 1..N and an ex-payment value at N."""
    gross = 1 + _rate(rate, "discount rate")
    value = _real(terminal_value, "terminal value")
    for payment in reversed(_path(cash_flows)):
        value = (payment + value) / gross
    return _real(value, "present value")


def growing_perpetuity(next_cash_flow, rate, growth):
    """Value one period before the first payment of a constant growth stream."""
    spread = _rate(rate, "discount rate") - _rate(growth, "growth")
    if spread <= 0:
        raise ValueError("Discount rate must exceed perpetual growth")
    return _real(_real(next_cash_flow, "next cash flow") / spread, "perpetuity")


def stable_value(next_nopat, rate, growth, ronic):
    """Steady state with constant returns on new investment and no external capital needs."""
    profit = _nonnegative(next_nopat, "next NOPAT")
    g = _nonnegative(growth, "growth")
    r = _nonnegative(ronic, "return on new investment")
    if not r or g > r:
        raise ValueError("Require positive RONIC and a reinvestment rate at most one")
    return growing_perpetuity(profit * (1 - g / r), rate, g)


def equity_value(operations, *, debt, nonoperating_assets=0., other_claims=0.):
    """Signed bridge at market values. A negative residual signals a funding gap."""
    return fsum((_real(operations, "operations"), _nonnegative(nonoperating_assets, "assets"),
                 -_nonnegative(debt, "debt"), -_nonnegative(other_claims, "other claims")))


def diluted_price(equity, shares, *, warrants=0, strike=0.):
    """Immediately expiring warrants of one strike. Add cash only on exercise."""
    value = _nonnegative(equity, "common equity before warrants")
    k = _nonnegative(strike, "strike")
    if type(shares) is not int or shares < 1 or type(warrants) is not int or warrants < 0:
        raise ValueError("Invalid share or warrant count")
    if value / shares <= k:
        return value / shares
    return (value + warrants * k) / (shares + warrants)


def dividend_value(dividends, cost_of_equity, *, terminal_growth=None):
    """Dividend discount model for a fixed number of shares, in total or per share."""
    payments = _path(dividends)
    if min(payments) < 0:
        raise ValueError("Negative dividends are equity calls")
    terminal = 0.
    if terminal_growth is not None:
        g = _rate(terminal_growth, "dividend growth")
        terminal = growing_perpetuity(payments[-1] * (1 + g), cost_of_equity, g)
    return dcf(payments, cost_of_equity, terminal_value=terminal)


@dataclass(frozen=True, kw_only=True)
class Estimate:
    """A nominal USD annual capital cost input or a dimensionless parameter."""
    name: str
    value: float
    observed_at: pd.Timestamp
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    source: str

    def __post_init__(self):
        for field in ("observed_at", "published_at", "available_at"):
            object.__setattr__(self, field, instant(getattr(self, field)))
        if (self.name not in _NAMES or self.observed_at > self.published_at
                or not isinstance(self.source, str) or not self.source.strip()):
            raise ValueError("Invalid estimate name, chronology or source")
        object.__setattr__(self, "value", _real(self.value, self.name))


_NAMES = ("risk_free", "equity_beta", "market_premium", "cost_of_debt", "tax_rate", "debt_weight")


def _latest(rows, cutoff, kind, key):
    selected, seen = {}, set()
    for row in rows:
        if not isinstance(row, kind):
            raise ValueError("Unexpected input type")
        if max(row.published_at, row.available_at) > cutoff:
            continue
        name = key(row)
        rank = row.observed_at, row.published_at
        if (name, rank) in seen:
            raise ValueError(f"Ambiguous revision for {name}")
        seen.add((name, rank))
        if name not in selected or rank > selected[name][0]:
            selected[name] = rank, row
    return {name: row for name, (_, row) in selected.items()}


def capital_cost(estimates, *, as_of):
    """Latest visible observation then publication per field, with the CAPM decomposition."""
    cutoff = instant(as_of)
    selected = _latest(estimates, cutoff, Estimate, lambda x: x.name)
    if set(selected) != set(_NAMES):
        raise ValueError("Incomplete capital cost inputs at cutoff")
    values = {k: selected[k].value for k in _NAMES}
    premium = values["equity_beta"] * values["market_premium"]
    ke = _rate(values["risk_free"], "risk-free rate") + premium
    kd, tax, weight = (values[k] for k in ("cost_of_debt", "tax_rate", "debt_weight"))
    rate = wacc(ke, kd, tax, weight)
    return dict(as_of=cutoff.isoformat(), **values, equity_premium=premium, cost_of_equity=ke,
                equity_component=(1 - weight) * ke, debt_component=weight * kd * (1 - tax),
                wacc=rate, sources={k: selected[k].source for k in _NAMES})


@dataclass(frozen=True, kw_only=True)
class Peer:
    """Contemporaneous USD enterprise value and trailing EBITDA for one peer."""
    issuer: str
    enterprise_value: float
    ebitda: float
    period_end: date
    observed_at: pd.Timestamp
    published_at: pd.Timestamp
    available_at: pd.Timestamp

    def __post_init__(self):
        identifier(self.issuer)
        for field in ("observed_at", "published_at", "available_at"):
            object.__setattr__(self, field, instant(getattr(self, field)))
        if session_date(self.period_end) > self.observed_at.date() or self.observed_at > self.published_at:
            raise ValueError("Invalid peer chronology")
        for field in ("enterprise_value", "ebitda"):
            object.__setattr__(self, field, _real(getattr(self, field), field))


def comparable_value(peers, *, issuer, period_end, ebitda, as_of):
    """Apply a peer median to known target LTM EBITDA. Report excluded visible peers."""
    identifier(issuer)
    cutoff = instant(as_of)
    ebitda = _real(ebitda, "target EBITDA")
    if session_date(period_end) > cutoff.date() or ebitda <= 0:
        raise ValueError("Expected positive trailing target EBITDA")
    rows = _latest(peers, cutoff, Peer, lambda x: x.issuer)
    excluded, multiples = {}, {}
    for name, p in sorted(rows.items()):
        if name == issuer:
            raise ValueError("Issuer cannot be its own comparable")
        if p.period_end != period_end or p.observed_at.date() != cutoff.date():
            excluded[name] = "different dates"
        elif p.ebitda <= 0 or p.enterprise_value <= 0:
            excluded[name] = "nonpositive EV or EBITDA"
        else:
            multiples[name] = _real(p.enterprise_value / p.ebitda, "EV/EBITDA")
    if not multiples:
        raise ValueError("No comparable observations")
    reference = median(multiples.values())
    return dict(multiples=multiples, excluded=excluded, median=reference,
                operations=_real(reference * ebitda, "comparable value"))


def value_operations(cash_flows, *, cost_of_equity, cost_of_debt, tax_rate, debt_weight,
                     terminal_growth=None):
    """Annual target leverage reset with a full interest tax shield (Miles and Ezzell).

    FCFF at 1..N. A supplied growth rate extends the final flow forever.
    The debt account resets after each payment. All residual equity cash is
    paid out, or raised from owners if negative. The latter rules out a DDM.
    """
    flows = _path(cash_flows)
    rate = wacc(cost_of_equity, cost_of_debt, tax_rate, debt_weight)
    ke, kd, tax, weight = map(float, (cost_of_equity, cost_of_debt, tax_rate, debt_weight))
    if weight == 1:
        raise ValueError("Target must leave a common equity claim")
    # The next coupon shield bears debt risk. Earlier periods bear operating risk.
    ku = (1 + rate) / (1 - tax * kd * weight / (1 + kd)) - 1
    terminal = unlevered_terminal = shield_terminal = 0.
    if terminal_growth is not None:
        g = _rate(terminal_growth, "perpetual growth")
        if flows[-1] <= 0 or g >= ke:
            raise ValueError("Need positive final FCFF and growth below cost of equity")
        next_flow = flows[-1] * (1 + g)
        terminal = growing_perpetuity(next_flow, rate, g)
        unlevered_terminal = growing_perpetuity(next_flow, ku, g)
        shield_terminal = growing_perpetuity(tax * kd * weight * terminal, ku, g) * (1 + ku) / (1 + kd)

    after = terminal
    rows = []
    for year in range(len(flows), 0, -1):
        flow = flows[year - 1]
        before = (flow + after) / (1 + rate)
        if before <= 0:
            raise ValueError("Target leverage requires positive operations each year")
        debt, closing = weight * before, weight * after
        interest = debt * kd
        residual = fcfe(flow, interest, tax, closing - debt)
        rows.append(dict(year=year, fcff=flow, operations=before, debt=debt, closing_debt=closing,
                         interest=interest, shield=interest * tax, fcfe=residual,
                         closing_equity=after - closing))
        after = before
    ledger = pd.DataFrame(rows[::-1]).set_index("year")
    operations = dcf(flows, rate, terminal_value=terminal)
    equity = equity_value(operations, debt=ledger.debt.iloc[0])
    residual_value = dcf(ledger.fcfe, ke, terminal_value=(1 - weight) * terminal)
    ddm = (dividend_value(ledger.fcfe, ke, terminal_growth=terminal_growth)
           if min(ledger.fcfe) >= 0 else None)
    unlevered = dcf(flows, ku, terminal_value=unlevered_terminal)
    shields = fsum(row["shield"] / (1 + kd) / (1 + ku)**(row["year"] - 1) for row in rows)
    shields += shield_terminal / (1 + ku)**len(flows)
    apv = unlevered + shields
    if not (isclose(equity, residual_value, rel_tol=1e-10, abs_tol=1e-10)
            and isclose(operations, apv, rel_tol=1e-10, abs_tol=1e-10)
            and (ddm is None or isclose(equity, ddm, rel_tol=1e-10, abs_tol=1e-10))):
        raise ArithmeticError("Inconsistent claim valuations")
    return dict(wacc=rate, unlevered_rate=ku, terminal=terminal, operations=operations,
                equity=equity, fcfe_value=residual_value, ddm=ddm, unlevered=unlevered,
                shield_value=shields, apv=apv), ledger


def valuation_study(*, check_npv=False):
    """Synthetic annual forecast, dated CAPM, four valuations and a dilution exercise."""
    cutoff = "2025-02-28T21:00:00Z"
    inputs = [Estimate(name=k, value=x, observed_at="2025-02-27T21:00:00Z",
                       published_at="2025-02-28T10:00:00Z", available_at="2025-02-28T10:30:00Z",
                       source=f"synthetic-{k}")
              for k, x in zip(_NAMES, (.04, 1.2, .05, .05, .25, .32), strict=True)]
    costs = capital_cost(inputs, as_of=cutoff)
    growth = .03
    operating = []
    for year in range(1, 4):
        scale = (1 + growth)**(year - 1)
        nopat, depreciation = 100 * scale, (50 / 3) * scale
        capex, change = depreciation + 20 * scale, 5 * scale
        operating.append(dict(year=year, nopat=nopat, capex=capex, depreciation=depreciation,
                              delta_working_capital=change, fcff=fcff(nopat, capex, depreciation, change)))
    forecast = pd.DataFrame(operating).set_index("year")
    report, path = value_operations(forecast.fcff, terminal_growth=growth, **{
        k: costs[k] for k in ("cost_of_equity", "cost_of_debt", "tax_rate", "debt_weight")})
    cases = [dict(ronic=r, reinvestment=100 * growth / r,
                  operations=stable_value(100, costs["wacc"], growth, r)) for r in (.12, .08, .06)]
    period = date(2024, 12, 31)
    peers = [Peer(issuer=name, enterprise_value=v, ebitda=e, period_end=period, observed_at=cutoff,
                  published_at=cutoff, available_at=cutoff)
             for name, v, e in (("A", 800, 100), ("B", 1200, 120), ("C", 600, 50), ("D", 100, -5))]
    comparison = comparable_value(peers, issuer="TARGET", period_end=period, ebitda=150, as_of=cutoff)
    common = equity_value(report["operations"], debt=path.debt.iloc[0], nonoperating_assets=75, other_claims=15)
    price = diluted_price(common, 10, warrants=2, strike=60)
    # A separate, explicitly backward-looking debt and tax proxy comparison.
    proxy = wacc(costs["cost_of_equity"], 13.6 / 340, 20 / 100, 340 / (340 + 1020))
    checks = [(report[k], 1500.) for k in ("operations", "apv")]
    checks += [(report[k], 1020.) for k in ("equity", "fcfe_value", "ddm")]
    checks += [(comparison["operations"], 1500.), (common, 1080.), (price, 100.), (proxy, .083)]
    checks += [(row["operations"], v) for row, v in zip(cases, (1500., 1250., 1000.), strict=True)]
    external = None
    if check_npv:
        import numpy_financial as npf

        payments = [0., *forecast.fcff]
        payments[-1] += report["terminal"]
        error = abs(float(npf.npv(costs["wacc"], payments)) - report["operations"])
        external = dict(version=npf.__version__, absolute_error=error)
        checks.append((error, 0.))
    errors = [_real(abs(actual - expected), "benchmark error") for actual, expected in checks]
    if max(errors) > 1e-9:
        raise ArithmeticError("Valuation benchmark failed")
    summary = dict(source="synthetic", units="nominal USD", frequency="annual", growth=growth,
                   capital_cost=costs, accounting_proxy_wacc=proxy, valuation=report, peers=comparison,
                   common_equity=common, diluted_price=price, numpy_financial=external,
                   max_absolute_error=max(errors))
    return summary, dict(inputs=pd.DataFrame([asdict(item) for item in inputs]).set_index("name"),
                         forecast=forecast, financing=path, growth=pd.DataFrame(cases).set_index("ronic"),
                         peers=pd.DataFrame([asdict(p) for p in peers]).set_index("issuer"))
