"""Conditional economic relationships. No link authorizes automatic model selection."""
from dataclasses import dataclass
from math import expm1, log1p

from .corporate.valuation import fcff
from .integration import Information, Observation, Quantity, derive


@dataclass(frozen=True)
class Relation:
    """Method identifiers refer to the public capability index."""

    source: str
    relation: str
    target: str
    condition: str
    counterexample: str


_LINKS = (
    Relation("hank", "alternative_to", "distributional_hank",
             "Compare policy transmission after specifying assets, cohorts and a common clock.",
             "A model period has no intrinsic quarterly duration. Locked pensions cannot reprice equity."),
    Relation("income_survey", "provides_input_to", "distributional_hank",
             "Map weighted survey stocks to liquid and locked balances under a stated institution.",
             "Repeated cross sections alone cannot identify a household income transition."),
    Relation("distributional_hank", "requires_assumption", "cash_flow",
             "Supply firm exposure, demand elasticity, delivery constraints and cost forecasts.",
             "A national spending change is neither issuer revenue nor an order."),
    Relation("rate_target", "uses", "distributional_hank",
             "Fix a quarterly shock shape and a branch for inversion.",
             "A single realized yield cannot identify an unrestricted shock path."),
    Relation("attribution", "requires_assumption", "distributional_hank",
             "In a household transfer, choose the closure and groups before evaluating coalitions.",
             "Keeping the discount factor unchanged may prevent market clearing."),
    Relation("ewma", "validated_against", "variance_check",
             "Match origin, initialization, decay and horizon before using geometric weights.",
             "A final forecast alone cannot detect a shifted historical path."),
    Relation("timing", "provides_input_to", "settlement",
             "Map an order receipt to dated obligations under an explicit posting policy.",
             "A conditional match is no evidence of cash settlement."),
    Relation("ewma", "alternative_to", "garch",
             "Keep the same returns, variance unit, forecast origin and horizon.",
             "A flat EWMA forecast cannot replace a fitted mean-reverting variance path."),
    Relation("panel_iv", "alternative_to", "gmm",
             "Compare common moment conditions, weighting, fixed effects and covariance corrections.",
             "A strong first stage does not establish exclusion."),
    Relation("cash_flow", "provides_input_to", "valuation",
             "Match unlevered cash, payment periods, discount convention and terminal assumptions.",
             "Profits omit working capital and net investment."),
    Relation("valuation", "requires_assumption", "portfolio",
             "Supply a physical exit-price distribution, payout convention and horizon.",
             "Current discounted value is not an expected holding return."),
    Relation("european_option", "incompatible_with", "portfolio",
             "Direct substitution of a Q price for an expected P return is invalid.",
             "The same option price admits different physical drifts."),
    Relation("portfolio", "provides_input_to", "execution",
             "Translate weights to funded lots using only pre-trade information.",
             "The realized auction price cannot size a prior order."),
    Relation("execution", "provides_input_to", "account",
             "Book confirmed fills, fees and settlement under the account convention.",
             "An order intention does not create a position."),
)


def relationships(method):
    """List incoming and outgoing edges. Absence supplies no compatibility evidence."""
    return tuple(edge for edge in _LINKS if method in (edge.source, edge.target))


def _aligned(rows, as_of):
    """Do not let a later computation timestamp admit information after the decision."""
    Information(as_of, rows)
    if len({r.entity for r in rows}) != 1 or len({r.period_end for r in rows}) != 1:
        raise ValueError("Map entity and measurement periods explicitly")


def effective_quarterly_rate(annual: Observation, *, as_of):
    """Equivalent constant quarterly rate under four equal compounding intervals."""
    spec = annual.spec
    expected = Quantity("effective decimal", "year", "rate", spec.population, spec.basis, spec.measure)
    _aligned((annual,), as_of)
    value = annual.read(expected)
    if annual.name != "effective_yield" or value <= -1:
        raise ValueError("Expected an annual effective yield above -100%")
    quarter = Quantity(expected.unit, "quarter", "rate", spec.population, spec.basis, spec.measure)
    return derive([annual], entity=annual.entity, name="quarterly_effective_yield", spec=quarter,
                  value=expm1(log1p(value)/4), method="Four equal compounding intervals",
                  completed_at=as_of)


def firm_cash_flow(nopat, capex, depreciation, working_capital_change, *, as_of):
    """Compute nominal USD FCFF from one issuer's observed quarterly flows."""
    rows = (nopat, capex, depreciation, working_capital_change)
    _aligned(rows, as_of)
    spec = Quantity("USD", "quarter", "flow", "issuer", "nominal")
    if tuple(r.name for r in rows) != ("nopat", "capex", "depreciation", "change_in_nwc"):
        raise ValueError("Expected NOPAT, capex, depreciation and change in operating working capital")
    if any(r.role != "observable" for r in rows):
        raise ValueError("Historical FCFF requires observed statements")
    value = fcff(*(r.read(spec) for r in rows))
    return derive(rows, entity=nopat.entity, name="fcff", spec=spec, value=value,
                  method="NOPAT less net investment", completed_at=as_of)


def expected_return(spot, exit_price, payout, *, horizon, as_of):
    """One holding period, per share, no reinvestment, all distributions at exit.

    period_end identifies the common information reference date. The target
    horizon is encoded in both forecast units to prevent a mixed-period ratio.
    """
    rows = (spot, exit_price, payout)
    _aligned(rows, as_of)
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("Specify a positive number of sessions")
    label = f"{horizon} sessions"
    if (tuple(r.name for r in rows) != ("spot", "exit_price", "payout")
            or spot.role != "observable" or any(r.role not in ("estimated", "assumed") for r in rows[1:])):
        raise ValueError("Expected a spot and explicit forecasts on a common horizon")
    s = spot.read(Quantity("USD/share", "session", "price", "equity", "nominal"))
    p = exit_price.read(Quantity("USD/share", label, "price", "equity", "nominal", "P"))
    d = payout.read(Quantity("USD/share", label, "flow", "equity", "nominal", "P"))
    if s <= 0 or min(p, d) < 0:
        raise ValueError("Require positive spot and nonnegative payoff components")
    return derive(rows, entity=spot.entity, name="expected_total_return",
                  spec=Quantity("decimal", label, "rate", "equity", "nominal", "P"),
                  value=(p+d-s)/s, method="Expected exit wealth over observed spot, net of one",
                  completed_at=as_of)
