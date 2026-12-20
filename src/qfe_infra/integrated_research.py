"""LLM20. Read-only operations on one dated issuer and an optional model snapshot."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import exp, fsum, isclose, isfinite, log

import numpy as np

from .corporate.valuation import dcf, growing_perpetuity
from .datasets.models import identifier, instant
from .economics import reference
from .experiments.archive import digest


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Expected a finite number")
    return value


@dataclass(frozen=True)
class Brief:
    """One investor-visible packet. Availability is the latest input or computation time."""

    symbol: str
    as_of: str
    available_at: str
    source: str
    price: float                  # USD per common share at the decision
    forecast: float               # first year's normalized FCFE per share
    discount: float               # effective annual nominal cost of common equity
    growth: float                 # annual nominal growth in FCFE per share
    expected: float | None        # separate quarterly P forecast, from next open
    risk: float                   # corresponding quarterly standard deviation
    rate_shock: float             # annual rate change, decimal
    margin: float                 # operating profit / sales
    history: tuple[float, ...] = ()
    demand_history: tuple[tuple[float, float], ...] = ()  # financing rate, units

    def __post_init__(self):
        identifier(self.symbol)
        if type(self.source) is not str or not self.source.strip() or len(self.source) > 256:
            raise ValueError("Expected a source identifier")
        for name in ("as_of", "available_at"):
            object.__setattr__(self, name, instant(getattr(self, name)).isoformat())
        if instant(self.available_at) > instant(self.as_of):
            raise ValueError("Unavailable research packet")
        if (type(self.history) is not tuple or type(self.demand_history) is not tuple
                or max(len(self.history), len(self.demand_history)) > 512):
            raise ValueError("Use bounded immutable histories")
        for number in (self.price, self.forecast, self.discount, self.growth, self.risk,
                       self.rate_shock, self.margin, *self.history):
            _number(number)
        if (self.price <= 0 or self.risk < 0 or self.discount <= -1 or self.growth <= -1
                or self.expected is not None and _number(self.expected) < -1):
            raise ValueError("Invalid price, rate or volatility")
        for pair in self.demand_history:
            if (type(pair) is not tuple or len(pair) != 2 or _number(pair[0]) <= -1
                    or _number(pair[1]) <= 0):
                raise ValueError("Expected rate and positive units")

    @property
    def fingerprint(self):
        return digest(asdict(self))


def benchmark():
    """Synthetic quarter-end research packet shared by Python and MCP examples."""
    return Brief("SAMPLE", "2024-03-28T20:00Z", "2024-03-28T20:00Z", "Q1-v1",
                 100., 9., .10, .02, .035, .12, .01, .15, (7., 8., 8.5),
                 ((.04, 104.), (.05, 101.), (.06, 95.), (.045, 104.)))


def _demand(b):
    """Descriptive log demand slope. The packet supplies no excluded instrument."""
    history = b.demand_history
    if len(history) < 3 or np.ptp([p[0] for p in history]) < 1e-8:
        return dict(status="insufficient_variation", causal=False)
    rates, volume = np.array(history, dtype=float).T
    # Center both variables first to retain tiny changes around a large constant.
    y = np.log(volume)
    fit, _, rank, _ = np.linalg.lstsq((rates - rates.mean())[:, None], y - y.mean(), rcond=None)
    if rank < 1:
        return dict(status="insufficient_variation", causal=False)
    return dict(status="descriptive", causal=False, log_slope=float(fit[0]),
                scenario_units=float(volume[-1] * exp(b.rate_shock * fit[0])))


def _forecast(b):
    return dict(annual_fcfe=[b.forecast * (1 + b.growth)**i for i in range(3)],
                historical_mean=fsum(b.history)/len(b.history) if b.history else None,
                unit="USD/share", assumption="Constant nominal growth from the supplied forward FCFE.")


def _value(b, stress):
    # These stresses are alternatives. None is inferred from the HANK benchmark.
    rate, cash = b.discount, b.forecast
    if stress == "discount_stress":
        rate += abs(b.rate_shock)
    if stress == "margin_stress":
        if b.margin <= .01:
            return dict(status="unsupported_margin")
        cash *= (b.margin - .01) / b.margin
    if stress == "volume_stress":
        demand = _demand(b)
        if demand["status"] != "descriptive" or demand["scenario_units"] >= b.demand_history[-1][1]:
            return dict(status="no_volume_downside")
        cash *= demand["scenario_units"] / b.demand_history[-1][1]
    if cash <= 0 or rate <= b.growth:
        return dict(status="unsupported_perpetuity")
    flows = [cash * (1 + b.growth)**i for i in range(3)]
    terminal = growing_perpetuity(flows[-1] * (1 + b.growth), rate, b.growth)
    equity = dcf(flows, rate, terminal_value=terminal)
    return dict(status="conditional", equity=equity, price_gap=equity / b.price - 1,
                implied_growth=rate - cash / b.price, first_fcfe=cash, cost_of_equity=rate)


def _check_value(b, name, result):
    """Independent one-step recursion and reverse price identity at the declared payment date."""
    if name == "margin_stress" and b.margin <= .01:
        return result == {"status": "unsupported_margin"}
    cash = b.forecast - (b.forecast * .01 / b.margin if name == "margin_stress" else 0)
    if name == "volume_stress":
        demand = _demand(b)
        _verify(b, "demand", demand)
        if demand["status"] != "descriptive" or b.rate_shock * demand["log_slope"] >= 0:
            return result == {"status": "no_volume_downside"}
        cash *= exp(b.rate_shock * demand["log_slope"])
    rate = b.discount + (abs(b.rate_shock) if name == "discount_stress" else 0)
    if cash <= 0 or rate <= b.growth:
        return result == {"status": "unsupported_perpetuity"}
    value = result["equity"]
    return (set(result) == {"status", "first_fcfe", "cost_of_equity", "price_gap", "equity", "implied_growth"}
            and result["status"] == "conditional" and result["cost_of_equity"] == rate
            and isclose(result["first_fcfe"], cash, rel_tol=1e-11)
            and isclose(value * (rate - b.growth), cash, rel_tol=1e-11)
            and isclose(b.price * (1 + result["price_gap"]), value, rel_tol=1e-11, abs_tol=1e-10)
            and isclose(b.price * (rate - result["implied_growth"]), cash, rel_tol=1e-11, abs_tol=1e-10))


def _verify(b, op, result):
    if op in ("valuation", "margin_stress", "discount_stress", "volume_stress"):
        if not _check_value(b, op, result):
            raise ValueError("Unreconciled equity value")
    elif op == "demand" and result["status"] == "descriptive":
        rates, units = zip(*b.demand_history)
        x = [r - fsum(rates) / len(rates) for r in rates]
        y = [log(u) for u in units]
        slope = fsum(a * (v - fsum(y)/len(y)) for a, v in zip(x, y)) / fsum(a*a for a in x)
        if (result["causal"] or not isclose(slope, result["log_slope"], rel_tol=1e-8, abs_tol=1e-10)
                or not isclose(result["scenario_units"], units[-1] * exp(slope * b.rate_shock),
                               rel_tol=1e-8)):
            raise ValueError("Unreconciled demand estimate")


OPERATIONS = {
    "sources": "Inspect the dated evidence, assumptions and measurement conventions.",
    "models": "Find reference model cards and inspect the optional frozen posterior.",
    "calibration": "Inspect the HANK parameters and any model-period household response.",
    "demand": "Fit descriptive log sales on financing rates and apply the rate scenario.",
    "forecast": "Project three annual FCFE payments and compare with the historical mean.",
    "valuation": "Value future equity cash flows and infer growth conditional on the cost of equity.",
    "discount_stress": "Pass the absolute annual rate shock through to the cost of equity one for one.",
    "margin_stress": "Cut operating margin by one percentage point with proportional FCFE.",
    "volume_stress": "Reprice equity if the estimated volume decline passes through to FCFE.",
    "risk": "Inspect the separate quarterly physical return and volatility forecast.",
}


class ResearchTools:
    """The host binds paths and input vintages. A caller can only name a public operation."""

    def __init__(self, brief, *, snapshot=None):
        if type(brief) is not Brief:
            raise ValueError("Expected a research brief")
        self.brief = brief
        self.available_at = brief.available_at
        self._reference = None
        self._calibration = dict(parameters=reference.calibrate("hank"), kind="benchmark",
                                 compatible_rate=False, impact=None,
                                 reason="An abstract log policy innovation needs a frequency and lending-rate mapping.")
        if snapshot is not None:
            model = reference.load(snapshot, as_of=brief.as_of)
            if model.card.get("available_at") is not None:
                self.available_at = max(instant(brief.available_at), instant(model.card["available_at"])).isoformat()
            self._reference = dict(card=model.card, digest=model.digest,
                                   posteriors=(model.diagnostics.get("posteriors")
                                               if isinstance(model.diagnostics, dict) else None))
            if model.card["name"] == "hank":
                p = model.parameters
                self._calibration.update(parameters=p, kind=model.card["method"])
                if 2 in p["assets"]:
                    impulse = p["shock"] * p["persistence"]**np.arange(p["periods"])
                    response = reference.household_response(model, impulse, as_of=brief.as_of)
                    self._calibration["impact"] = dict(log_innovation=p["shock"],
                                                       consumption_change=response["change"], mpc=response["mpc"])
        self.identity = digest([brief.fingerprint, self._reference])

    def call(self, operation):
        if type(operation) is not str or operation not in OPERATIONS:
            raise PermissionError("Unknown research operation")
        b = self.brief
        if digest([b.fingerprint, self._reference]) != self.identity:
            raise ValueError("Research packet changed")
        if operation == "sources":
            result = dict(brief=asdict(b), cash_flow="nominal annual FCFE USD/share",
                          return_horizon="next quarter from the subsequent open")
        elif operation == "models":
            result = dict(cards=reference.catalog(), snapshot=deepcopy(self._reference))
        elif operation == "calibration":
            result = deepcopy(self._calibration)
        elif operation == "demand":
            result = _demand(b)
        elif operation == "forecast":
            result = _forecast(b)
        elif operation == "risk":
            result = dict(measure="P", expected=b.expected, volatility=b.risk, horizon="quarter")
        else:
            result = _value(b, operation)
        _verify(b, operation, result)
        digest(result)  # Also reject non-finite outputs before crossing the tool boundary.
        return dict(operation=operation, as_of=b.as_of, available_at=self.available_at,
                    evidence_sha256=self.identity, result=result)


def run_tools(brief, *, snapshot=None):
    """Run every read-only operation through the same entry point as the agents."""
    tools = ResearchTools(brief, snapshot=snapshot)
    return {op: tools.call(op) for op in OPERATIONS}
