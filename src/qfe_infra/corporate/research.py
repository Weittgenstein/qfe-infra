"""Bounded issuer research tools and a separate whole-dollar grading key."""
from dataclasses import asdict, dataclass
from math import isclose, isfinite

from ..datasets.models import instant
from ..experiments.archive import digest
from .accounting import Account, Transactions, benchmark, rebuild, require_balanced
from .projection import Drivers, project
from .valuation import dcf, equity_value, fcff, growing_perpetuity


@dataclass(frozen=True)
class Evidence:
    cutoff: str
    opening: Account
    disclosures: tuple[tuple[Account, Transactions], ...]
    rate: float
    stress: int

    def __post_init__(self):
        cutoff = instant(self.cutoff)
        object.__setattr__(self, "cutoff", cutoff.isoformat())
        if (type(self.rate) not in (int, float) or not isfinite(self.rate) or self.rate <= 0
                or type(self.stress) is not int or self.stress <= 0):
            raise ValueError("Expected positive quarterly discount rate and whole-dollar cost increase")
        if (type(self.disclosures) is not tuple or any(
                type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not Account
                or type(pair[1]) is not Transactions for pair in self.disclosures)):
            raise ValueError("Expected immutable filing and journal pairs")
        # The scoring key and menus apply only to the PLANT exercise.
        opening, first, amended = benchmark()
        templates = [s for s in (first, amended) if s.known_at <= cutoff]
        if (not templates or self.opening != opening or len(templates) != len(self.disclosures)
                or any((s.symbol, s.ordinal, s.period_end, s.filing_id, s.published_at, s.available_at)
                       != (t.symbol, t.ordinal, t.period_end, t.filing_id, t.published_at, t.available_at)
                       for (s, _), t in zip(self.disclosures, templates))):
            raise ValueError("Expected the complete PLANT filing history at cutoff")

    def record(self):
        return dict(as_of=self.cutoff, opening=self.opening.record(), quarterly_rate=self.rate,
                    cost_shock=self.stress, sources=[dict(filing=s.record(), journal=asdict(j))
                                                    for s, j in self.disclosures])


def evidence(as_of, case=0):
    """Three synthetic operating environments crossed with disclosure vintages."""
    if type(case) is not int or case not in range(3):
        raise ValueError("Unknown issuer exercise")
    cutoff = instant(as_of)
    opening, first, amended = benchmark()
    sales, costs, shift, rate, stress = [(50, 30, 2, .02, 3), (76, 51, 4, .025, 6),
                                         (45, 29, -3, .03, 2)][case]
    visible = []
    for template, delta in [(first, 0), (amended, shift)]:
        if template.known_at > cutoff:
            continue
        journal = Transactions(sales, costs - delta, 5, 10 + delta, 2)
        row = rebuild(opening, journal, filing_id=template.filing_id, period_end=template.period_end,
                      published_at=template.published_at, available_at=template.available_at)
        visible.append((row, journal))
    if not visible:
        raise ValueError("No quarterly evidence at cutoff")
    return Evidence(cutoff.isoformat(), opening, tuple(visible), rate, stress)


def menu(packet, actions):
    """Expose observations and a finite set of research operations. No free-form arguments."""
    rows = [s for s, _ in packet.disclosures]
    if not actions:
        options = [s.filing_id for s in rows] + ["uncited"]
        brief = "Cite the latest eligible filing. " + " ".join(
            f"{s.filing_id} available {s.known_at.date()} CFO {s.operating_cash_flow:g}." for s in rows)
    else:
        row = _source(packet, actions[0])
        brief = (f"Sales {row.revenue:g}, cash costs {row.cash_costs:g}, depreciation {row.depreciation:g}, "
                 f"capex {row.capex:g}, zero tax, no growth. ")
        if len(actions) == 1:
            brief += "Choose sustainable capex to keep net equipment constant."
            options = ["replace_depreciation", "repeat_capex"]
        elif len(actions) == 2:
            brief += f"Assume {actions[1]}. Choose the flow to discount for operations after reinvestment."
            options = ["FCFF", "CFO"]
        else:
            brief += f"Challenge the {actions[2]} valuation with a falsifiable operating downside."
            options = ["higher_unit_cost", "market_quote_confirms_value"]
    # Rotate presentation independently of the correct answer.
    if int(digest([packet.record(), len(actions)])[0], 16) % 2:
        options.reverse()
    letters = dict(zip("ABC", options))
    prompt = f"Analyze PLANT at {packet.cutoff[:10]} in quarterly USD. {brief}\n"
    prompt += "\n".join(f"{letter}. {name}" for letter, name in letters.items())
    return prompt + "\nAnswer with one letter:", letters


def _source(packet, filing):
    # Uncited proposals use public numbers too. The review must reject the missing attribution.
    if filing == "uncited":
        return packet.disclosures[-1][0]
    return next(s for s, _ in packet.disclosures if s.filing_id == filing)


def propose(packet, actions):
    """Construct a conditional valuation from the analyst's explicit choices."""
    if len(actions) != 4 or any(a not in menu(packet, actions[:i])[1].values() for i, a in enumerate(actions)):
        raise PermissionError("Operation outside issuer research")
    citation, policy, basis, challenge = actions
    row = _source(packet, citation)
    capex = int(row.depreciation if policy == "replace_depreciation" else row.capex)
    # One composite unit per quarter. All prior cash is excess and debt is callable at par.
    d = Drivers(row.revenue, 1., row.cash_costs, 0, 0, int(row.depreciation), capex, 0, 0.)
    path = project(row, [d] * 4)
    flows = [fcff(x.operating_income, x.capex, x.depreciation, 0.) if basis == "FCFF"
             else x.operating_cash_flow for x in path]
    terminal = growing_perpetuity(flows[-1], packet.rate, 0.)
    operations = dcf(flows, packet.rate, terminal_value=terminal)
    equity = equity_value(operations, debt=row.long_debt, nonoperating_assets=row.cash)
    downside = None
    if challenge == "higher_unit_cost":
        loss = growing_perpetuity(packet.stress, packet.rate, 0.)
        downside = dict(counterargument="Higher input costs could persist without price increases.",
                        reject_if="Next quarter operating cash flow is at or below the stressed level.",
                        threshold=row.operating_cash_flow - packet.stress, stressed_equity=equity - loss)
    return dict(issuer=row.symbol, as_of=packet.cutoff, citations=[packet.opening.filing_id, citation],
                assumptions=dict(drivers=asdict(d), quarterly_rate=packet.rate, terminal_growth=0.,
                                 basis=basis, excess_cash=row.cash, debt_at_par=row.long_debt),
                projections=[p.record() for p in path], payments=flows, terminal=terminal,
                operations=operations, equity=equity, downside=downside)


def review(packet, report):
    """Verify claims from the original ledger without calling the projection or valuation tools."""
    cutoff = instant(packet.cutoff)
    s, j = max(packet.disclosures, key=lambda pair: pair[0].published_at)
    p = packet.opening
    if max([p.known_at] + [r.known_at for r, _ in packet.disclosures]) > cutoff:
        raise ValueError("Evidence beyond the cutoff")
    cfo = j.sales - j.costs
    net = cfo - j.depreciation
    cash = p.cash + cfo - j.purchases - j.dividend
    plant = p.equipment + j.purchases - j.depreciation
    book = p.equity + net - j.dividend
    retained = p.retained_earnings + net - j.dividend
    require_balanced(p)
    if None in require_balanced(s, p).values() or (
            s.revenue, s.cash_costs, s.capex, s.depreciation, s.net_income, s.operating_cash_flow,
            s.cash, s.equipment, s.equity, s.retained_earnings, s.long_debt, s.assets
    ) != (j.sales, j.costs, j.purchases, j.depreciation, net, cfo, cash, plant, book, retained,
          p.long_debt, cash + plant):
        raise ValueError("Statement disagrees with source journal")
    errors = []
    if type(report) is not dict or set(report) != {
            "issuer", "as_of", "citations", "assumptions", "projections", "payments",
            "terminal", "operations", "equity", "downside"}:
        return ["unsupported_claim"]
    if (report["issuer"] != s.symbol or report["as_of"] != packet.cutoff
            or report["citations"] != [p.filing_id, s.filing_id]):
        errors.append("citation")
    expected = dict(price=float(j.sales), volume=1., unit_cost=float(j.costs), overhead=0, working_capital=0,
                    depreciation=j.depreciation, capex=j.depreciation, dividend=0, tax_rate=0.)
    assumptions = dict(drivers=expected, quarterly_rate=packet.rate, terminal_growth=0.,
                       basis="FCFF", excess_cash=cash, debt_at_par=p.long_debt)
    try:
        if digest(report["assumptions"]) != digest(assumptions):
            errors.append("assumptions")
    except (ValueError, TypeError):
        errors.append("malformed_assumptions")
    try:
        ends = ("2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31")
        for i, (record, end) in enumerate(zip(report["projections"], ends, strict=True), 1):
            stamp = end + "T23:59:59+00:00"
            expected_id = f"projection-{2024 + i//4}Q{i%4 + 1}"
            expected_row = dict(s.record(), period_end=end, filing_id=expected_id,
                                fiscal_year=2024 + i//4, quarter=i%4 + 1,
                                published_at=stamp, available_at=stamp, cash=cash+i*net, current_assets=cash+i*net,
                                assets=cash+plant+i*net, equity=book+i*net, retained_earnings=retained+i*net,
                                capex=float(j.depreciation), investing_cash_flow=-float(j.depreciation), dividends=0.,
                                dividends_declared=0., financing_cash_flow=0., cash_change=float(net))
            if record != expected_row or any(type(x) is bool for x in record.values()):
                errors.append("projection")
                break
        if len(report["projections"]) != 4 or report["payments"] != [net]*4:
            errors.append("cash_flow")
    except (KeyError, TypeError, ValueError):
        errors.append("malformed_projection")
    value = net / packet.rate
    equity = value + cash - p.long_debt
    for name, target in (("terminal", value), ("operations", value), ("equity", equity)):
        if type(report[name]) not in (int, float) or not isclose(report[name], target, rel_tol=1e-12):
            errors.append(name)
    stress = report["downside"]
    if (type(stress) is not dict or set(stress) != {"counterargument", "reject_if", "threshold", "stressed_equity"}
            or stress["counterargument"] != "Higher input costs could persist without price increases."
            or stress["reject_if"] != "Next quarter operating cash flow is at or below the stressed level."
            or stress["threshold"] != cfo - packet.stress
            or type(stress["stressed_equity"]) not in (int, float)
            or not isclose(stress["stressed_equity"], (net-packet.stress)/packet.rate + cash - p.long_debt,
                           rel_tol=1e-12)):
        errors.append("counterevidence")
    return errors
