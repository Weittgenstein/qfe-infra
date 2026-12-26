"""Find a public research method without loading estimators or granting access.

The index describes entry points in this installation. It is deliberately
smaller than the public API. A lookup never chooses an empirical edition.
"""
import argparse
from dataclasses import asdict, dataclass
from importlib.util import find_spec
import json
import re
from shutil import which

from ._version import __version__
from .model_catalog import catalog


@dataclass(frozen=True)
class _Method:
    domain: str
    title: str
    terms: str
    entry: str
    period: str  # Empty for model periods owned by the existing model catalog.
    inputs: str
    outputs: str
    limitations: str
    check: str
    source: str
    example: str
    requires: tuple[str, ...] = ()


# The public econometrics namespace imports the entire estimator suite.
_ECON = ("scipy", "statsmodels", "linearmodels", "arch")
_METHODS = {
    "hank": _Method(
        "households", "CE5 two-cohort HANK with equity repricing",
        "transmission monetary policy fed hikes spending consumption wealth stocks stock revaluation rates rate 股价 加息 消费",
        "economics.reference.solve", "",
        "Log policy rule innovation, endowments and bond/equity menu. Julia with the CE1 depot.",
        "Verified equilibrium snapshot with household portfolios and price responses.",
        "Two-period lives. Mapping the period to a quarter needs a new economic argument.",
        "Check active Euler equations, complementary slackness, clearing and opposite shocks in Python.",
        "test_hank",
        """from qfe_infra.economics.reference import solve
result = solve("hank").diagnostics""", ("julia",)),
    "distributional_hank": _Method(
        "households", "CE24 distributional HANK with locked retirement balances",
        "transmission monetary policy fed hikes spending consumption wealth liquidity pensions rates rate 加息 消费 财富 流动性",
        "economics.distributional.nonlinear", "",
        "Cleared steady state and path of quarterly log innovations to the policy rule.",
        "Equilibrium consumption, probability masses and gross nominal rates.",
        "A rule innovation need not equal the rate change. No active equity choice. Liquid ranks alone cannot isolate a joint asset group.",
        "Compare the sequence derivative with opposite nonlinear solves. Check asset and goods residuals.",
        "test_distributional",
        """from qfe_infra.economics.heterogeneous import rouwenhorst
from qfe_infra.economics.distributional import hank_steady, nonlinear
steady = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
result = nonlinear(steady, [.0001 * .5**t for t in range(12)]).nominal""", ("scipy",)),
    "income_survey": _Method(
        "households", "Household survey imputation and sampling uncertainty",
        "scf income wealth replicate weights 调查 财富",
        "economics.us_survey.combine", "",
        "Aligned estimate matrices for implicates and first-implicate replicates.",
        "Mean, sampling covariance and adjusted between-imputation covariance in estimate units squared.",
        "The replication design is survey-specific. Cross sections do not identify transitions.",
        "Recompute both sample variances separately, multiplying the between term by 1 + 1/M.",
        "test_calibration_inputs",
        """from qfe_infra.economics.us_survey import combine
result = combine([[1], [2], [3]], [[.8], [1.2], [1]])"""),
    "capital_saving": _Method(
        "households", "Aiyagari saving and stationary capital clearing",
        "assets precautionary heterogeneous income borrowing 储蓄",
        "economics.heterogeneous.aiyagari", "",
        "Markov income, preferences and Cobb-Douglas technology with unit labor.",
        "Capital in goods, net rate, wage, household policies and invariant law.",
        "One liquid asset. Interpret survey net worth only after choosing an asset mapping.",
        "Verify factor prices, resource balance and grid refinement.",
        "test_heterogeneous",
        """from qfe_infra.economics.heterogeneous import aiyagari, rouwenhorst, Savings
result = aiyagari(rouwenhorst(3, transitory_sd=0.), Savings(points=81)).assets""", ("scipy",)),
    "ar1": _Method(
        "inference", "First-order persistence in quarterly data",
        "forecast autoregression ar lag 持续性",
        "econometrics.autoregression", "",
        "One ordered series, lag one and an observed cutoff.",
        "Intercept, slope, stability flag and forecast in observation units.",
        "Reduced-form AR. The public entry also accepts other lags and frequencies.",
        "Compare the slope with centered sums and the forecast with an explicit recursion.",
        "test_econometrics_time",
        """import pandas as pd
from qfe_infra.econometrics import autoregression
x = pd.Series([1., 2., 3., 2., 1., 1., 3., 4., 2.])
result = autoregression(x, lags=1).forecasts""", _ECON),
    "panel_iv": _Method(
        "inference", "Instrumental variables with one-way or two-way clustered inference",
        "panel iv 2sls iv_2sls covariance clusters clustering fixed effects 双向聚类 工具变量",
        "econometrics.iv_2sls", "observation",
        "Aligned y, endogenous X and excluded Z. Pass nonredundant effects in controls and one or two cluster columns.",
        "Second-stage coefficients, debiased covariance, cluster counts and first-stage diagnostics.",
        "Few clusters undermine inference. Relevance alone cannot establish exclusion.",
        "Check projected regressors and residual scores. Direct linearmodels shares the estimator.",
        "test_econometrics_causal",
        """import numpy as np
import pandas as pd
from qfe_infra.econometrics import iv_2sls
firm, period = np.divmod(np.arange(600), 20)
groups = pd.DataFrame(dict(firm=firm, period=period))
effects = pd.get_dummies(groups.astype(str), drop_first=True, dtype=float)
z, u, e = np.random.default_rng(3).normal(size=(3, len(groups)))
x = z + u
fit = iv_2sls(pd.Series(2*x + u + e), pd.DataFrame(dict(x=x)), pd.DataFrame(dict(z=z)),
              controls=effects, cov="cluster", clusters=groups)
result = fit.regression.diagnostics["cluster_counts"]""", _ECON),
    "gmm": _Method(
        "inference", "Two-step linear GMM with Bartlett HAC weighting",
        "moments instruments overidentification 矩估计",
        "econometrics.linear_gmm", "ordered observation",
        "Dated offsets a and one aligned loading matrix B per parameter for E[a - B theta] = 0.",
        "Estimates, HAC covariance and an overidentification test when applicable.",
        "Requires full rank and nonsingular moment covariance. The analyst defends moment validity.",
        "Compare with a direct weighted system and sandwich covariance.",
        "test_pricing_moments",
        """import pandas as pd
from qfe_infra.econometrics import linear_gmm
a = pd.DataFrame(dict(moment=[1., 2., 4., 1., 2.]))
result = linear_gmm(a, {"mean": a*0 + 1}).params""", _ECON),
    "ewma": _Method(
        "risk", "EWMA conditional variance and integrated variance",
        "volatility variance risk decay exponentially weighted exponential 波动率 方差",
        "econometrics.volatility", "session",
        "Ordered decimal returns through an observed as_of, decay in (0,1) and steps.",
        "Seed with first squared return. Conditional variance lags the update. Sum forecasts for integrated variance.",
        "Zero mean and flat future variance. No annualization or volatility scaling.",
        "Expand geometric weights manually. pandas.ewm shares the production update.",
        "test_econometrics_time",
        """import pandas as pd
from qfe_infra.econometrics import volatility
r = pd.Series([.01, -.02, .03, .5])
result = volatility(r, model="ewma", decay=.94, as_of=2, steps=5).integrated_variance""", _ECON),
    "garch": _Method(
        "risk", "Gaussian GARCH(1,1) variance forecast",
        "volatility variance conditional risk persistence 波动率 方差",
        "econometrics.volatility", "session",
        "At least 50 ordered decimal returns through an observed cutoff.",
        "Zero-mean variance path per session, persistence and forecast sum.",
        "The arch fit assumes Gaussian innovations. Check convergence and persistence.",
        "Recompute the variance recursion and square scaling under a change of units.",
        "test_econometrics_time",
        """import numpy as np
import pandas as pd
from qfe_infra.econometrics import volatility
r = pd.Series(np.random.default_rng(91).normal(0., .01, 400))
result = volatility(r, model="garch", steps=5).forecasts""", _ECON),
    "european_option": _Method(
        "pricing", "European option price and Greeks under Q",
        "black scholes put puts call options delta gamma carry yield dividend 期权 定价",
        "derivatives.black_scholes", "model year",
        "Q dynamics, continuous short rate, annual volatility and European strike.",
        "Value per share. With constant yield q, use prepaid spot S exp(-qT) and multiply its delta by exp(-qT).",
        "No yield argument. Forwards accept yield_rate. Discrete dividends need a separate model.",
        "Check put-call parity and perturb original spot for delta. Parity alone cannot certify a surface.",
        "test_european",
        """from math import exp
from qfe_infra.stochastic import GBM
from qfe_infra.derivatives import EuropeanOption, black_scholes, greeks
factor = exp(-.02 * .5)
m = GBM(spot=100*factor, volatility=.2, measure="Q", drift=.04)
p = EuropeanOption(kind="put", strike=100, maturity=.5)
result = black_scholes(m, p), factor * greeks(m, p).delta"""),
    "forward": _Method(
        "pricing", "Dated forward with proportional carry or cash income",
        "prepaid yield dividend discount carry 远期",
        "derivatives.forward", "ACT/365F",
        "Dated USD discount curve, spot, maturity and cash income or annual yield/storage rates.",
        "Prepaid amount, forward delivery price and discount factor.",
        "Deterministic discounting. Do not combine income and proportional carry.",
        "Multiply the delivery price by the discount factor to recover the prepaid amount.",
        "test_curves",
        """from datetime import date
from qfe_infra.derivatives import DiscountCurve, ParRate, forward
t, end = "2025-01-01T10:00Z", date(2026, 1, 1)
p = ParRate(observed_at=t, published_at=t, available_at=t, revision="1", payments=(end,), rate=.04)
curve = DiscountCurve(as_of=t, quotes=(p,))
result = forward(curve, spot=100, maturity=end, yield_rate=.02).prepaid"""),
    "cash_flow": _Method(
        "issuers", "Free cash flow to the firm",
        "fcff issuer earnings working capital company enterprise 现金流",
        "corporate.valuation.fcff", "fiscal period",
        "NOPAT, positive capex, depreciation and change in operating working capital in one currency.",
        "Unlevered cash after net investment.",
        "The study defines operating items. Earnings and cash can differ materially.",
        "Reconstruct net investment from balance changes before discounting.",
        "test_corporate_valuation",
        """from qfe_infra.corporate.valuation import fcff
result = fcff(100, 30, 10, 5)"""),
    "valuation": _Method(
        "issuers", "Discounted cash flow valuation",
        "dcf value firm company enterprise wacc forecast 估值",
        "corporate.valuation.dcf", "cash flow period",
        "Equally spaced end-period flows, matching decimal discount rate and ex-payment terminal value.",
        "Present value in the cash flow currency.",
        "An intrinsic value alone does not imply an expected market return.",
        "Sum each discounted payment and terminal amount separately.",
        "test_corporate_valuation",
        """from qfe_infra.corporate.valuation import dcf
result = dcf([75, 80], .08, terminal_value=900)"""),
    "portfolio": _Method(
        "investment", "Constrained long-only portfolio allocation",
        "optimization minimize minimum variance covariance risk weights 组合 优化",
        "risk.optimizer.optimize", "year",
        "Annualized covariance with aligned assets, constraints and optional expected returns.",
        "Target weights as fractions of wealth.",
        "Fixed invested budget. Order formation and liquidity require a separate model.",
        "Compare diagonal minimum variance with normalized inverse variances.",
        "test_optimizer",
        """import pandas as pd
from qfe_infra.risk.optimizer import optimize
cov = pd.DataFrame([[.04, 0.], [0., .09]], index=["A", "B"], columns=["A", "B"])
result = optimize(cov)""", ("scipy",)),
    "execution": _Method(
        "investment", "Simulated order execution against finite depth",
        "orders trade fills latency hedge liquidity 成交 执行 订单",
        "investment.execute", "event",
        "Decision, later open, price marks in cents, depth, mandate and absolute targets.",
        "Executed lots and shortfall conditional on simulated order flow.",
        "Realized queue priority cannot be inferred from aggregate prints.",
        "Reconstruct the shortfall and check the event ledger with investment.audit.",
        "test_investment_execution",
        """from qfe_infra.investment import Account, Intent, Liquidity, execute
book = Account(500000)
result = execute(book, Intent("REBALANCE", {"A": 24}), decision_at="2024-01-02T21:00Z",
                 open_at="2024-01-03T14:30Z", close_prices={"A": 10000},
                 open_prices={"A": 10000}, deadline_prices={"A": 10008},
                 depth={"A": Liquidity(30)})["filled"]"""),
    "futures": _Method(
        "investment", "Dated futures margin requirements",
        "contracts cny usd collateral settlement clearing 期货 保证金",
        "futures.MarginRequirement", "effective session",
        "Published and received revision with initial and maintenance margin per contract.",
        "USD amounts in whole cents and the earliest usable instant.",
        "USD only. CNY amounts cannot be relabeled or inferred from local trading files.",
        "Delay local receipt and compare margin availability against the opening cutoff.",
        "test_futures",
        """from datetime import date
from decimal import Decimal
from qfe_infra.futures import MarginRequirement
result = MarginRequirement(instrument_id="ES", effective=date(2025, 1, 3), source="S", revision="1",
                           published_at="2025-01-01T01:00Z", available_at="2025-01-02T01:00Z",
                           initial=Decimal(100), maintenance=Decimal(80)).known_at"""),
    "account": _Method(
        "investment", "Simulated custody and independent ledger reconciliation",
        "accounting balance position cash portfolio settlement audit 账户 核算",
        "investment.audit", "event",
        "Completed Account log with decision marks, reservations and fills.",
        "Reconstructed cash and fees in USD cents, positions and fill count.",
        "This simulation settles on receipt. A delayed settlement needs separate treatment.",
        "Rebuild custody without account mutators and challenge duplicate fills.",
        "test_investment_account",
        """from qfe_infra.investment import Account, audit
book = Account(500000)
result = audit(book)["cash"]"""),
    "rate_target": _Method(
        "households", "Realized nominal yield target under a monetary rule",
        "basis points quarterly shock innovation nonlinear policy response 利率 基点",
        "economics.policy_experiment.target_rate", "quarter",
        "CE24 steady state, impulse shape, period, yield convention, branch and tolerance in bp.",
        "Nonlinear transition, innovation and achieved yield change, with equilibrium checks.",
        "A local branch gives no global uniqueness or causal identification.",
        "Recover posted yield from the next real return and inflation, then quote in bp.",
        "test_policy_experiment",
        """from qfe_infra.economics.policy_experiment import target_rate
from qfe_infra.economics.heterogeneous import rouwenhorst
from qfe_infra.economics.distributional import hank_steady
s = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
result = target_rate(s, [.5**i for i in range(8)], target_bp=25, period=0,
                     convention="quarterly", bracket=(0., .01)).achieved_bp""", ("scipy",)),
    "attribution": _Method(
        "households", "Order sensitivity of institutional counterfactuals",
        "shapley decomposition calibration transfer 迁移 归因",
        "economics.calibration_transfer.decompose", "experiment",
        "One to eight named changes and a study-owned scalar evaluator on subsets.",
        "Joint effect, standalone contributions, order ranges and Shapley averages.",
        "Specify equilibrium closure separately. Decomposition does not establish causality.",
        "Enumerate all permutations on a small design and reconcile to the joint change.",
        "test_calibration_transfer",
        """from qfe_infra.economics.calibration_transfer import decompose
result = decompose(["income", "propensity"],
                   lambda s: (100 + 10*("income" in s))*(.8 - .1*("propensity" in s)))""", ("scipy",)),
    "claim": _Method(
        "research", "Research facts and report verification",
        "target tolerance evidence realized basis points 报告",
        "claims.target_check", "experiment",
        "Realization, stated target and absolute tolerance in a common unit at one horizon.",
        "Error and pass flag. Save with research_record and check a recomputation with verify_report.",
        "A numerical match cannot validate prose or causal interpretation.",
        "Perturb the achieved response without changing the published claim.",
        "test_claims",
        """from qfe_infra.claims import target_check
result = target_check(24.85, target=25, tolerance=.01, unit="bp", horizon="impact")"""),
    "timing": _Method(
        "execution", "Pretrade sizing and execution evidence",
        "clock auction timing receipt queue 定量 成交",
        "decision_audit.audit_order", "event",
        "Execution clock, dated observations, signed submitted shares and deterministic sizing rule.",
        "Recomputed order, with reported, conditional or unidentified match.",
        "Audits declared inputs only. No proof of queue position or liquidity.",
        "Perturb the later fill. The earlier submitted quantity should not change.",
        "test_decision_audit",
        """from qfe_infra.decision_audit import audit_order
from qfe_infra.integration import Observation, ExecutionClock, Quantity
t = [f"2025-05-01T14:0{i}Z" for i in range(5)]
p = Observation("X", "spot", Quantity("USD/share", "tick", "price", "X", "nominal"),
                50, t[0], t[0], t[0], "market")
result = audit_order(ExecutionClock(*t), instrument="X", order_id="a", signal_at=t[0],
                     signal_inputs=[p], sizing_inputs=[], submitted=2,
                     rule=lambda s, x: int(100/s[0].value))"""),
    "settlement": _Method(
        "execution", "Multi-currency cash, dividends and pending obligations",
        "wallet posting fx receivable receivables payable payables settled 结算 外汇 股息",
        "accounts.settlement.statement", "event",
        "Dated postings, base currency, trade-date marks and timestamped translation rates.",
        "Wallet cash, pending claims, flows and translated NAV.",
        "Project supplies entitlements and holdings. Currency translation executes no trade.",
        "With fixed marks, cash receipt replaces a right without creating a profit.",
        "test_account_settlement",
        """from qfe_infra.accounts.settlement import Posting, statement
t = "2025-03-07T21:00Z"
p = Posting(key="deposit", currency="AUD", at=t, known_at=t, kind="flow", amount="200")
result = statement([p], as_of=t, base="AUD").nav"""),
    "variance_check": _Method(
        "risk", "Independent geometric-weight variance verification",
        "geometric weights cross-check 复核",
        "verification.check_ewma", "session",
        "Returns, fitted path, cutoff, decay and forecast length.",
        "Separate controls for lagged variances, flat forecasts and horizon total.",
        "Tests the variance calculation under its assumptions, not tail probabilities.",
        "Shift the historical path while retaining the final forecast.",
        "test_verification",
        """from qfe_infra.verification import check_ewma
from qfe_infra.econometrics import volatility
import pandas as pd
r = pd.Series([.02, -.013, .08])
result = check_ewma(r, volatility(r, model="ewma", steps=4), as_of=2, decay=.94, steps=4)""", _ECON),
    "design": _Method(
        "research", "Pre-estimation design review and stopping rule",
        "method selection identification falsification escalation 研究设计",
        "research_design.review", "study",
        "Estimand, minimal method, alternative explanation, falsifier and available inputs.",
        "Missing prerequisites, a proposal for scientific review or a reason to abstain.",
        "The host states permissions. Passing the checklist cannot identify a causal effect.",
        "Remove the instrument or change the method period and inspect the block.",
        "test_research_design",
        """from qfe_infra.research_design import Design, review
d = Design("price slope", "descriptive OLS", "association", "cost shock",
           "pre-trend", "no price series")
result = review(d, route="local", method="OLS", period="month",
                required=["prices", "sales"], available=["sales"])"""),
    "recovery": _Method(
        "research", "Durable research steps and evidence receipts",
        "checkpoint restart budget resume recovery 中断 恢复",
        "study_recovery.Plan", "mission",
        "Ordered step names, pinned project specification, attempts and time limits.",
        "Research plan. Use study_recovery.create and resume under a separate host grant.",
        "Only repeat pure computations. Unknown external effects require reconciliation.",
        "Interrupt after writing evidence, restart and count receipts.",
        "test_study_recovery",
        """from hashlib import sha256
from qfe_infra.study_recovery import Plan
result = Plan(steps=("fit", "verify"), specification_sha256=sha256(b"example").hexdigest(),
              attempts=2, seconds=60.)""", ("pyarrow", "pydantic")),
    "evidence": _Method(
        "research", "Dated research evidence and source citations",
        "provenance revision memory citation cutoff reproducibility 证据",
        "evidence_memory.reference", "instant",
        "A host-classified Record with four aware timestamps and original bytes.",
        "Content commitment including source and revision metadata.",
        "A digest does not authorize access or validate a scientific claim.",
        "Change source bytes under a fixed revision and check identity.",
        "test_evidence_memory",
        """from datetime import datetime, timezone
from qfe_infra.evidence_memory import Record, reference
t = datetime(2025, 1, 1, tzinfo=timezone.utc)
r = Record(mission_id="m", source_id="s", topic="price", kind="statistics",
           finding="inconclusive", observed_at=t, published_at=t, available_at=t, received_at=t)
result = reference(r, source=b"summary")""", ("pydantic",)),
}


def _summary(key, models):
    method = _METHODS[key]
    return dict(id=key, title=method.title, period=method.period or models[key]["period"])


def _score(key, term):
    """Count distinct keyword hits. Never equate a text match with suitability."""
    method = _METHODS[key]
    tokens = set(re.findall(r"[a-z0-9]+", term))
    words = re.findall(r"[a-z0-9]+", f"{key} {method.title.lower()} {method.domain}")
    tags = set(method.terms.split())
    hits = (tokens & (tags | set(words))) - {
        "and", "in", "or", "the", "to", "under", "with", "one", "two", "first", "way"}
    aliases = {tag for tag in tags if not tag.isascii() and tag in term}
    return len(hits) + len(aliases)


def _missing(requires):
    """Only check import names and PATH. A Julia depot still needs verification."""
    return [name for name in requires
            if not (which(name) if name == "julia" else find_spec(name))]


def discover(view="overview", term=""):
    """Return one bounded JSON-ready response with no study data or authority.

    Search for several candidates, then use an exact id to inspect a method
    or retrieve its synthetic example. No match means unindexed or unknown.
    """
    if type(view) is not str or type(term) is not str or len(term) > 200:
        raise ValueError("Expected a view and at most 200 characters")
    term = term.strip().lower()
    result = dict(version="capabilities.v1", package_version=__version__)
    if view == "overview" and not term:
        areas = {}
        for key, m in _METHODS.items():
            areas.setdefault(m.domain, []).append(key)
        return dict(result, domains=areas, scope="Selected public methods. Use search, inspect and evidence.",
                    levels=["L0 specification", "L1 benchmark", "L2 dated reference", "L3 user study"])
    if view == "search" and term:
        scores = {key: _score(key, term) for key in _METHODS}
        order = sorted((k for k in scores if scores[k]), key=lambda k: (-scores[k], k))
        models = catalog()
        return dict(result, matches=[_summary(k, models) for k in order[:5]],
                    additional=len(order[5:]), status="candidates" if order else "not_indexed")
    if view not in ("inspect", "evidence") or not term:
        raise ValueError("Use overview alone or search, inspect or evidence with a term")
    if term not in _METHODS:
        return dict(result, status="not_indexed")
    m = _METHODS[term]
    models = catalog()
    result.update(_summary(term, models), entry="qfe_infra." + m.entry)
    if view == "evidence":
        return dict(result, example=m.example, check=m.check, source=f"tests/{m.source}.py")
    from .relationships import relationships
    result["relationships"] = [asdict(edge) for edge in relationships(term)]
    if term in models:
        card = models[term]
        result.update(question=card["question"], equation=card["equation"], cost="OLS on lagged observations" if term == "ar1" else card["cost"])
    return dict(result, inputs=m.inputs, outputs=m.outputs, limitations=m.limitations,
                requires=list(m.requires), missing_runtime=_missing(m.requires))


def constraints(method, *, period, inputs_ready, authorized):
    """Screen host-declared prerequisites. No return value authorizes a study."""
    if (type(period) is not str or not period.strip() or type(inputs_ready) is not bool
            or type(authorized) is not bool):
        raise ValueError("Supply the period, input status and grant status explicitly")
    card = discover("inspect", method)
    if card.get("status") == "not_indexed":
        return ["not_indexed"]
    issues = []
    if card["period"] != period:
        issues.append("period_mismatch")
    if card["missing_runtime"]:
        issues.append("missing_runtime")
    if not inputs_ready:
        issues.append("missing_inputs")
    if not authorized:
        issues.append("missing_grant")
    return issues


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("view", nargs="?", default="overview",
                        choices=["overview", "search", "inspect", "evidence"])
    parser.add_argument("term", nargs="?", default="", help="Keywords for search or an exact method id")
    args = parser.parse_args(argv)
    try:
        result = discover(args.view, args.term)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
