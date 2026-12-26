"""Certain annual USD project cash flows, amortizing debt and fair repurchases."""
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from math import fsum, isclose

import pandas as pd

from ..numeric import finite_real as _real
from .valuation import _fraction, _nonnegative, _path, dcf


@dataclass(frozen=True, kw_only=True)
class Project:
    """One initial investment. EBITDA converts to cash before interest and tax."""
    investment: float
    operating_cash: tuple[float, ...]
    depreciation: tuple[float, ...]
    rate: float

    def __post_init__(self):
        object.__setattr__(self, "investment", _nonnegative(self.investment, "investment"))
        object.__setattr__(self, "rate", _nonnegative(self.rate, "risk-free rate"))
        for name in ("operating_cash", "depreciation"):
            object.__setattr__(self, name, _path(getattr(self, name)))
        if (not self.investment or len(self.operating_cash) != len(self.depreciation)
                or min(self.operating_cash) < 0 or min(self.depreciation) < 0
                or not isclose(fsum(self.depreciation), self.investment, rel_tol=1e-12)):
            raise ValueError("Expected a fully depreciated project with matching nonnegative annual flows")


@dataclass(frozen=True, kw_only=True)
class Financing:
    """Debt outstanding after each payment from year zero through final settlement."""
    debt: tuple[float, ...] = ()
    tax_rate: float = 0.
    fee_rate: float = 0.
    repurchase_fraction: float = 0.
    shares: int = 100

    def __post_init__(self):
        for name in ("tax_rate", "fee_rate", "repurchase_fraction"):
            object.__setattr__(self, name, _fraction(getattr(self, name), name))
        if type(self.shares) is not int or self.shares < 1:
            raise ValueError("Expected positive initial shares")
        if isinstance(self.debt, (list, tuple)) and not self.debt:
            object.__setattr__(self, "debt", ())
            return
        path = _path(self.debt)
        if path[-1] or any(a < b for a, b in zip(path, path[1:])):
            raise ValueError("Debt must amortize to zero")
        object.__setattr__(self, "debt", path)


def evaluate_project(project: Project, financing: Financing = Financing()):
    """Return APV net of investment and a ledger of dated transfers to all claimants.

    Borrow at par at inception. Interest deductions cannot offset tax in
    other years. All equity cash is distributed. No default or capital calls.
    """
    n = len(project.operating_cash)
    rate = project.rate
    debt = financing.debt or (0.,) * (n + 1)
    if len(debt) != n + 1 or debt[0] > project.investment:
        raise ValueError("Match the project term and finance at most the initial outlay")
    fee = debt[0] * financing.fee_rate
    contribution = project.investment - debt[0] + fee
    rows = [dict(year=0, operating_cash=0., investment=project.investment, depreciation=0.,
                 unlevered_tax=0., tax=0., shield=0., debt=debt[0], principal=0., interest=0.,
                 lender=-debt[0], fee=fee, equity=-contribution)]
    for year, (cash, dep) in enumerate(zip(project.operating_cash, project.depreciation, strict=True), 1):
        interest = rate * debt[year - 1]
        principal = debt[year - 1] - debt[year]
        unlevered_tax = max(cash - dep, 0.) * financing.tax_rate
        tax = max(cash - dep - interest, 0.) * financing.tax_rate
        residual = fsum((cash, -tax, -interest, -principal))
        if residual < -1e-12 * max(1., cash):
            raise ValueError(f"Debt service exceeds available cash in year {year}")
        residual = max(0., residual)
        rows.append(dict(year=year, operating_cash=cash, investment=0., depreciation=dep,
                         unlevered_tax=unlevered_tax, tax=tax, shield=unlevered_tax - tax,
                         debt=debt[year], principal=principal, interest=interest,
                         lender=principal + interest, fee=0., equity=residual))

    # The fair tender price is ex-dividend, before retiring any shares.
    value = 0.
    for row in reversed(rows):
        row["closing_equity"] = value
        value = (row["equity"] + value) / (1 + rate)
    shares = financing.shares
    for row in rows:
        payout = row["equity"] if row["year"] else 0.
        buyback = financing.repurchase_fraction * payout if row["closing_equity"] else 0.
        price = (row["closing_equity"] + buyback) / shares
        retired = buyback / price if buyback else 0.
        shares -= retired
        if shares <= 0:
            raise ArithmeticError("Lost the continuing equity claim")
        row.update(dividend=payout - buyback, repurchase=buyback, price=price,
                   retired=retired, shares=shares)
    ledger = pd.DataFrame(rows).set_index("year")
    future = ledger.iloc[1:]
    base = dcf(future.operating_cash - future.unlevered_tax, rate) - project.investment
    shields = dcf(future.shield, rate)
    report = dict(unlevered_npv=base, shield_pv=shields, issuance_fee=fee,
                  adjusted_npv=base + shields - fee,
                  equity_npv=rows[0]["closing_equity"] - contribution,
                  lender_npv=dcf(future.lender, rate) - debt[0])
    report["max_absolute_error"] = audit_policy(project, financing, report, ledger)
    return report, ledger


def audit_policy(project, financing, report, ledger):
    """Independently rebuild transfers and fair values with forward decimal sums."""
    with localcontext() as ctx:
        ctx.prec = 40
        return _audit(project, financing, report, ledger)


def _audit(project, financing, report, ledger):
    def dec(x):
        return Decimal(str(_real(x, "ledger amount")))

    errors = []

    def check(actual, expected, label):
        gap = abs(dec(actual) - expected)
        if gap > Decimal("1e-10") + Decimal("1e-11") * abs(expected):
            raise ValueError(f"Project reconciliation failed for {label}")
        errors.append(float(gap))

    n = len(project.operating_cash)
    fields = {"operating_cash", "investment", "depreciation", "unlevered_tax", "tax", "shield", "debt",
              "principal", "interest", "lender", "fee", "equity", "closing_equity",
              "dividend", "repurchase", "price", "retired", "shares"}
    if (not ledger.index.equals(pd.RangeIndex(n + 1)) or not ledger.columns.is_unique
            or set(ledger.columns) != fields):
        raise ValueError("Invalid project ledger")
    debt = list(map(dec, financing.debt or (0.,) * (n + 1)))
    if len(debt) != n + 1 or debt[0] > dec(project.investment):
        raise ValueError("Debt and project mismatch")
    rate, tax = dec(project.rate), dec(financing.tax_rate)
    fee = debt[0] * dec(financing.fee_rate)
    base = -dec(project.investment)
    shields = lender_npv = Decimal(0)
    owner_flows = []
    for t in range(n + 1):
        previous = debt[t - 1] if t else Decimal(0)
        coupon = rate * previous
        lender = previous - debt[t] + coupon
        capex = dec(project.investment) if t == 0 else Decimal(0)
        cash = dec(project.operating_cash[t - 1]) if t else Decimal(0)
        dep = dec(project.depreciation[t - 1]) if t else Decimal(0)
        taxable = max(cash - dep, Decimal(0))
        shield = tax * min(coupon, taxable)
        taxes = tax * taxable - shield
        cost = fee if not t else Decimal(0)
        equity = cash - capex - lender - taxes - cost
        if t and equity < Decimal("-1e-12") * max(1, cash):
            raise ValueError("Infeasible debt service")
        expected = dict(operating_cash=cash, depreciation=dep, investment=capex, debt=debt[t],
                        principal=previous - debt[t] if t else Decimal(0), interest=coupon,
                        lender=lender, equity=equity, fee=cost, tax=taxes, shield=shield,
                        unlevered_tax=tax * taxable)
        for name, value in expected.items():
            check(ledger.at[t, name], value, f"{name} at {t}")
        gross = (1 + rate)**t
        base += (cash - tax * taxable) / gross
        shields += shield / gross
        lender_npv += lender / gross
        owner_flows.append((max(equity, Decimal(0)) if t else equity) / gross)

    shares = Decimal(financing.shares)
    for t, flow in enumerate(owner_flows):
        continuing = sum(owner_flows[t + 1:], Decimal(0)) * (1 + rate)**t
        payout = flow * (1 + rate)**t if t else Decimal(0)
        buy = payout * dec(financing.repurchase_fraction) if continuing else Decimal(0)
        after = shares * continuing / (continuing + buy) if buy else shares
        for name, value in dict(dividend=payout - buy, repurchase=buy, closing_equity=continuing,
                                retired=shares - after, shares=after, price=continuing / after).items():
            check(ledger.at[t, name], value, f"{name} at {t}")
        shares = after

    for name, value in dict(unlevered_npv=base, shield_pv=shields, issuance_fee=fee,
                            adjusted_npv=base + shields - fee, equity_npv=sum(owner_flows),
                            lender_npv=lender_npv).items():
        check(report[name], value, name)
    check(report["lender_npv"], Decimal(0), "par debt")
    check(report["equity_npv"], base + shields - fee, "adjusted NPV")
    return max(errors)


def capital_budget(projects, *, max_outlay, tax_rate=0.):
    """Choose one affordable all-equity project or abstain. Break ties by name."""
    limit = _nonnegative(max_outlay, "outlay limit")
    policy = Financing(tax_rate=tax_rate)
    if not projects or any(not isinstance(k, str) or not k.strip() for k in projects):
        raise ValueError("Supply named investment alternatives")
    options = []
    for name, project in sorted(projects.items()):
        result, _ = evaluate_project(project, policy)
        options.append(dict(name=name, investment=project.investment, npv=result["unlevered_npv"],
                            feasible=project.investment <= limit))
    frame = pd.DataFrame(options).set_index("name")
    attractive = frame[frame.feasible & (frame.npv > 0)]
    return (attractive.npv.idxmax() if len(attractive) else None), frame


def policy_study():
    """Keep physical investment fixed while changing financing and payout terms."""
    project = Project(investment=120, operating_cash=(42, 55, 65), depreciation=(40,) * 3, rate=.05)
    debt = (60, 40, 20, 0)
    cases = {
        "equity": Financing(),
        "debt": Financing(debt=debt),
        "tender": Financing(debt=debt, repurchase_fraction=.5),
        "tax_equity": Financing(tax_rate=.25),
        "tax_debt": Financing(debt=debt, tax_rate=.25),
        "fee_debt": Financing(debt=debt, fee_rate=.02),
        "combined": Financing(debt=debt, tax_rate=.25, fee_rate=.02, repurchase_fraction=.5),
    }
    values, ledgers, errors = {}, {}, []
    for name, policy in cases.items():
        result, ledger = evaluate_project(project, policy)
        values[name], ledgers[name] = result, ledger
        errors.append(result["max_absolute_error"])
    scenarios = pd.DataFrame.from_dict(values, orient="index").rename_axis("case")
    gain = scenarios.adjusted_npv
    shield = .5 / 1.05 + .5 / 1.05**2 + .25 / 1.05**3
    errors.extend([abs(gain["equity"] - gain["debt"]), abs(gain["debt"] - gain["tender"]),
                   abs(gain["tax_debt"] - gain["tax_equity"] - shield),
                   abs(gain["fee_debt"] - gain["debt"] + 1.2),
                   abs(gain["combined"] - gain["tax_debt"] + 1.2)])
    options = dict(base=project,
                   larger=Project(investment=150, operating_cash=(60, 70, 80), depreciation=(50,) * 3, rate=.05),
                   loss=Project(investment=100, operating_cash=(25, 25, 25), depreciation=(40, 30, 30), rate=.05))
    winner, ranking = capital_budget(options, max_outlay=120)
    if max(errors) > 1e-9 or winner != "base":
        raise ArithmeticError("Financial policy benchmark failed")
    summary = dict(source="synthetic", units="nominal USD", frequency="annual", project=asdict(project),
                   financing={k: asdict(p) for k, p in cases.items()}, max_absolute_error=max(errors),
                   capital_budget=120, selected=winner, alternatives={k: asdict(p) for k, p in options.items()})
    return summary, dict(scenarios=scenarios, ledger=pd.concat(ledgers, names=["case"]), budget=ranking)
