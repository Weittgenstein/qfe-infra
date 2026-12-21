"""LLM23. Discover methods or select a single host-pinned economic model offline."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from .datasets.models import instant
from .economics import reference
from .experiments.archive import canonical, digest


OPERATIONS = {
    "model_catalog": "Read specimen equations, assumptions, data requirements, costs and independent checks.",
    "model_request": "Inspect the frozen research question, jurisdiction, clock and evidence requirement.",
    "model_selection": "Read compatible methods or a reason to abstain. No authorization follows.",
    "model_evidence": "Read the matched model's calibration or authorized edition and diagnostics.",
}


@dataclass(frozen=True)
class Method:
    question: str
    period: str
    equation: str
    inputs: str
    cost: str
    check: str
    limitation: str


_METHODS = {
    "income_survey": Method("survey", "survey", "mean = sum(w*x)/sum(w) within each implicate",
                            "SCF implicates and replicate weights", "999 replicate columns",
                            "Balance identities and between-imputation covariance",
                            "Cross sections cannot identify earnings transitions."),
    "capital_saving": Method("saving", "year", "K = E[a], w = (1-alpha)*K^alpha",
                          "Wealth and labor income moments", "Grid sweeps and scalar root",
                          "Euler inequalities, clearing and untargeted quantiles",
                          "Liquid saving is an approximation to net worth."),
    "distributional_hank": Method("transmission", "quarter", "pi[t] = kappa*log(Y[t]) + beta_p*pi[t+1]",
                      "Liquid and retirement balances, rate and policy assumptions",
                      "Steady fit and sequence derivatives across the horizon",
                      "Opposite nonlinear shocks and market residuals",
                      "Steady moments do not identify policy dynamics."),
    "life_cycle": Method("retirement", "year", "V = max(u(c) + beta*survival*E[V_next])",
                           "Age incomes and survival schedule", "Finite grid by age and allocation",
                           "Exhaustive small case and cohort accounting",
                           "Finite portfolio menu and no bequest motive."),
    "growth_filter": Method("growth", "quarter", "x[t+1] = A*x[t] + B*shock[t+1]",
                     "Release-vintage real GDP growth", "Filter by parameter node and release",
                     "Gaussian conditioning and a matched AR benchmark",
                     "Prior and measurement choices affect inference."),
    "inflation_filter": Method("inflation", "quarter", "pi[t] = beta*E_t[pi[t+1]] + kappa*gap[t] + cost[t]",
                    "Dated macro observations and shock restrictions", "State-space filtering",
                    "Stability and observable responses",
                    "Structural attribution requires shock restrictions."),
    "conditional_prices": Method("pricing", "month", "E[R_excess | X] = beta(X)*lambda(X)",
                         "Dated test assets and factors", "Rolling regressions and block refits",
                         "Common-window errors and joint uncertainty",
                         "Pricing errors alone cannot select a trade."),
    "ar1": Method("persistence", "quarter", "y[t+1] = intercept + rho*y[t] + error[t+1]",
                  "Contiguous observations available at the origin", "Two-parameter GMM",
                  "Centered sums and one-step loss on later observations",
                  "A fitted slope has no structural policy interpretation."),
}
_EDITIONS = {"us_households": "income_survey", "us_aiyagari": "capital_saving",
             "us_hank": "distributional_hank", "us_lifecycle": "life_cycle",
             "us_rbc": "growth_filter", "us_nk": "inflation_filter", "us_pricing": "conditional_prices"}
_BENCHMARKS = {"aiyagari": "capital_saving", "hank": "distributional_hank", "rbc": "growth_filter"}


@dataclass(frozen=True)
class Request:
    """Level zero asks for a portable specification. Other levels require a match."""
    as_of: str
    question: str
    period: str
    level: int = 0
    country: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "as_of", instant(self.as_of).isoformat())
        if (self.question not in {spec.question for spec in _METHODS.values()}
                or self.period not in {"year", "quarter", "month", "survey", "model period"}
                or type(self.level) is not int or self.level not in (0, 1, 2, 3)
                or ((self.level >= 2) != (self.country is not None))
                or self.country is not None and (not isinstance(self.country, str)
                                                  or not re.fullmatch("[A-Z]{2}", self.country))):
            raise ValueError("Invalid model question, clock, level or jurisdiction")


def catalog():
    """Model families and independent checks, without starting solvers or reading files."""
    methods = {name: asdict(spec) for name, spec in _METHODS.items()}
    for name, card in reference.catalog().items():
        source = _METHODS[_BENCHMARKS[name]]
        methods[name] = dict(card, question=source.question, period=card["frequency"],
                             equation={"hank": "young saving + consumption = current cash",
                                       "aiyagari": "K = E[a]", "rbc": source.equation}[name],
                             inputs="Installed L1 reference parameters",
                             cost="Julia benchmark plus Python verification",
                             check={"hank": "Nonlinear perturbations",
                                    "aiyagari": "Independent Euler and capital checks",
                                    "rbc": "Independent Gaussian conditioning"}[name])
    return methods


def _select(request, edition):
    cards = catalog()
    if request.level < 2:
        candidates = _METHODS if request.level == 0 else _BENCHMARKS
        matches = [key for key in candidates if cards[key]["question"] == request.question]
        if not matches:
            return None, "no_benchmark"
        name, = matches
    elif edition is None:
        return None, "no_pinned_edition"
    else:
        if edition.level == 3:
            name = edition.parameters.get("model_family")
            if edition.parameters.get("period") != request.period:
                return None, "period_mismatch"
        else:
            name = _EDITIONS.get(edition.name)
        if not isinstance(name, str) or name not in _METHODS or cards[name]["question"] != request.question:
            return None, "question_mismatch"
        if edition.level != request.level:
            return None, "level_mismatch"
        if edition.country != request.country:
            return None, "country_mismatch"
    if cards[name]["period"] != request.period:
        return None, "period_mismatch"
    return name, None


class ModelTools:
    """Freeze host-selected evidence. Client calls accept no files or overrides."""
    def __init__(self, request, *, edition=None, pin=None):
        if type(request) is not Request or ((edition is None) != (pin is None)):
            raise ValueError("Expected a request and a separate digest for any edition")
        item = None
        if edition is not None:
            if request.level < 2 or type(pin) is not str or not re.fullmatch("[a-f0-9]{64}", pin):
                raise ValueError("Expected a pinned empirical or project edition")
            from .economics.editions import load
            item = load(edition, as_of=request.as_of, digest=pin)
            if item.digest != pin or not instant(item.cutoff) <= instant(item.available_at) <= instant(request.as_of):
                raise ValueError("Unverified model or availability")
        name, reason = _select(request, item)
        evidence = None
        if name and request.level == 1:
            evidence = dict(model=name, method="benchmark", resolver=f"reference.calibrate('{name}')",
                            historical_availability=False)
            try:
                parameters = reference.calibrate(name)
            except ImportError:
                evidence["required_extra"] = "econometrics"
            else:
                evidence["parameters_sha256"] = digest(parameters)
                evidence["parameters"] = {k: v for k, v in parameters.items()
                                          if type(v) in (int, float, str, bool)}
        elif name and item is not None:
            evidence = {key: getattr(item, key) for key in (
                "name", "version", "country", "level", "unit", "method", "sample", "cutoff",
                "available_at", "digest", "parameters", "diagnostics", "validation", "limitations")}
            evidence["sources_sha256"] = digest(item.sources)
        results = dict(model_request=asdict(request), model_catalog=catalog(),
                       model_selection=dict(selected=name, abstention=reason),
                       model_evidence=evidence)
        self._body = canonical(results)
        self.identity = digest(results)
        self.as_of = request.as_of

    def call(self, operation):
        if operation not in OPERATIONS:
            raise PermissionError("Unknown catalog operation")
        return dict(operation=operation, as_of=self.as_of, evidence_sha256=self.identity,
                    result=json.loads(self._body)[operation])


def _arguments(parser, *, required=True):
    parser.add_argument("--models-as-of", required=required, help="Host cutoff with UTC offset")
    parser.add_argument("--question", required=required)
    parser.add_argument("--period", required=required)
    parser.add_argument("--country")
    parser.add_argument("--level", type=int)
    parser.add_argument("--edition", type=Path)
    parser.add_argument("--pin")


def _tools(args):
    request = Request(args.models_as_of, args.question, args.period, args.level or 0, args.country)
    return ModelTools(request, edition=args.edition, pin=args.pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    args = parser.parse_args()
    tools = _tools(args)
    print(json.dumps([tools.call(op) for op in OPERATIONS], allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
