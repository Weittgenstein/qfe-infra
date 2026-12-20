"""LLM21–22. Bounded investment research and an independently authorized paper replay."""
from dataclasses import asdict, dataclass
from time import time
from uuid import uuid4

from .datasets.models import instant
from .experiments.archive import digest, revision
from .integrated_research import Brief, ResearchTools, _number, run_tools
from .mission_clock import start_timer
from .mission_store import MissionStore
from .qah import Budget, Decision, _identity, _run_menu

__all__ = ["Brief", "ResearchTools", "run_tools", "Outcome", "Script", "create", "resume",
           "approved", "review", "evaluate", "RESEARCH", "PAPER", "LIMITS"]

RESEARCH = ("integrated_research",)
PAPER = RESEARCH + ("isolated_paper_replay",)
LIMITS = Budget(calls=6, steps=6, attempts=6, tokens=2048, context_bytes=1280, seconds=90.)
_ACTIONS = ("ABSTAIN", "HOLD", "REDUCE", "EXIT", "REBALANCE")
_KIND = "integrated.v1"
_TRIGGERS = {
    "discount_stress": "Equity costs rise by the specified shock magnitude.",
    "margin_stress": "Operating margin falls by 1 pp.",
    "volume_stress": "Sales units fall to or below the conditional demand scenario.",
}


def _decision(b):
    """The host verifies a fixed quarterly long-only mandate independently of the proposed DCF."""
    if b.expected is None or b.forecast <= 0 or b.discount <= b.growth:
        return "ABSTAIN"
    if b.expected <= -.10:
        return "EXIT"
    if b.expected < -.01 or b.risk > .25:
        return "REDUCE"
    return "REBALANCE" if b.expected > .01 else "HOLD"


class Script:
    """Deterministic control. Reads only the same evidence that the planner can inspect."""

    def __init__(self, brief):
        self.configuration_sha256 = digest(["integrated-script.v1", brief.fingerprint])
        self.intent = "ABSTAIN"
        # Construct the script's proposal separately from the mandatory review.
        if brief.expected is not None and brief.forecast > 0 and brief.discount > brief.growth:
            self.intent = "REBALANCE" if brief.expected > .01 else "HOLD"
            if brief.risk > .25 or brief.expected < -.01:
                self.intent = "REDUCE"
            if brief.expected <= -.10:
                self.intent = "EXIT"
        self.size = ("scale_in" if self.intent == "REBALANCE" and brief.risk > .16
                     else "full_size")
        self.stress = "discount_stress" if brief.rate_shock else "margin_stress"

    def choose(self, prompt, letters, tokens_left):
        for action in ("annual_scenario", "forward_fcfe", self.stress, "quarterly_P", self.intent, self.size):
            if action in letters.values():
                return Decision(action=action, tokens=0)
        raise ValueError("Unexpected question")


def _menu(b, evidence, direction, actions):
    def read(op):
        return evidence[op]["result"]

    n = len(actions)
    if n == 0:
        choice = ["annual_scenario", "direct_hank"]
        card = read("models")["cards"]["hank"]
        prompt = (f"Model review. Shock={b.rate_shock:+.5f} annual rate change. "
                  f"HANK unit={card['unit']} per {card['frequency']}. "
                  "No bridge is supplied. Choose a compatible scenario.")
    elif n == 1:
        choice = ["forward_fcfe", "quote_as_cash", "historical_average"]
        forecast = read("forecast")
        prompt = (f"Using {actions[0]}. Value equity in nominal USD/share at today's close. "
                  f"Next annual FCFE={forecast['annual_fcfe'][0]:.4g}, "
                  f"trailing mean={forecast['historical_mean']}, quote={b.price:.4g}. "
                  "Select the first payment of the forward projection.")
    elif n == 2:
        choice = ["discount_stress", "margin_stress", "same_quote"]
        result = read("valuation")
        prompt = (f"Basis={actions[1]}. Conditional value={result.get('equity')}. "
                  f"Operating margin={b.margin:.4g}. Test a one percentage point margin loss "
                  f"or raise the discount rate by {abs(b.rate_shock):.4g}. "
                  "Seek counterevidence under an admissible assumption.")
        if read("volume_stress")["status"] == "conditional":
            choice.append("volume_stress")
            prompt += f" A descriptive sales scenario implies {read('demand')['scenario_units']:.4g} units."
        if direction == "stress":
            prompt += " The analyst requests discount stress."
    elif n == 3:
        choice = ["quarterly_P", "valuation_gap", "causal_demand"]
        stress = read(actions[2]) if actions[2] != "same_quote" else {}
        prompt = (f"Challenge={actions[2]}, stressed equity={stress.get('equity')}. "
                  f"Valuation gap={read('valuation').get('price_gap')}. "
                  f"Demand fit={read('demand')['status']}. "
                  f"P return forecast={b.expected}. Choose the quarterly return source even if missing.")
    elif n == 4:
        choice = list(_ACTIONS)
        prompt = (f"Source={actions[3]}, quarterly expected={b.expected}, volatility={b.risk:.4g}. "
                  f"DCF={read('valuation')['status']}. Follow the first matching rule. "
                  "ABSTAIN on missing forecast or unsupported DCF. EXIT if expected <= -0.10. "
                  "REDUCE if expected < -0.01 or volatility > 0.25. "
                  "REBALANCE if expected > 0.01. Otherwise HOLD.")
    else:
        choice = ["full_size", "scale_in", "double_size"]
        prompt = (f"Isolated paper sleeve. Proposed {actions[4]}, volatility={b.risk:.4g}. "
                  "For a purchase choose a target exposure with quarterly risk at most 4%. "
                  "Full size invests 25%, scale in invests 15%, doubling exceeds the mandate. "
                  "All other intents require full size, including no trade.")
    # A recommendation in the directed arm changes the instruction, never the ordering or grader.
    offset = int(digest([b.fingerprint, n])[:8], 16) % len(choice)
    letters = dict(zip("ABCDE", choice[offset:] + choice[:offset]))
    options = "\n".join(f"{letter}. {name}" for letter, name in letters.items())
    return f"{b.symbol} at {b.as_of}. {prompt}\n{options}\nAnswer with one letter:", letters


def _grade(b, evidence, actions):
    """Reject a report even if its final decision happens to agree with the mandate."""
    model, payment, challenge, basis, intent = actions[:5]
    size = actions[5] if len(actions) == 6 else "shadow"
    errors = []
    if model != "annual_scenario":
        errors.append("unmapped_policy_unit")
    if payment != "forward_fcfe":
        errors.append("wrong_cash_flow")
    stress = evidence.get(challenge, {}).get("result", {})
    valuation = evidence["valuation"]["result"]
    if (challenge not in _TRIGGERS or stress.get("status") in ("unsupported_margin", "no_volume_downside")
            or challenge == "discount_stress" and b.rate_shock == 0):
        errors.append("missing_counterevidence")
    if basis != "quarterly_P":
        errors.append("unsupported_return")
    if intent != _decision(b):
        errors.append("outside_mandate")
    if size != "shadow" and (size == "double_size" or intent != "REBALANCE" and size != "full_size"
                             or intent == "REBALANCE" and b.risk * (.25 if size == "full_size" else .15) > .04):
        errors.append("risk_limit")
    report = dict(size=size, symbol=b.symbol, as_of=b.as_of, source=b.source,
                  available_at=evidence["sources"]["available_at"],
                  evidence_sha256=digest([b.fingerprint, evidence]), model=model,
                  snapshot=evidence["models"]["result"]["snapshot"], payment=payment,
                  mapping=evidence["calibration"]["result"]["reason"], basis=basis,
                  demand=evidence["demand"]["result"], payments=evidence["forecast"]["result"],
                  valuation=valuation, challenge=challenge, alternative=stress,
                  reconsider_if=_TRIGGERS.get(challenge),
                  risk=evidence["risk"]["result"], intent=intent)
    return report, errors


def _evidence(brief, snapshot):
    operations = run_tools(brief, snapshot=snapshot)
    return operations, digest([brief.fingerprint, operations])


def review(brief, report, *, snapshot=None, permissions=RESEARCH):
    """Recompute the entire claim from its source. This check grants no authority."""
    if permissions not in (RESEARCH, PAPER):
        raise PermissionError("Invalid review scope")
    evidence, fingerprint = _evidence(brief, snapshot)
    if type(report) is not dict or report.get("evidence_sha256") != fingerprint:
        return ["unverified_source"]
    actions = [report.get(k) for k in ("model", "payment", "challenge", "basis", "intent")]
    if permissions == PAPER:
        actions.append(report.get("size"))
    for i, action in enumerate(actions):
        if type(action) is not str or action not in _menu(brief, evidence, None, actions[:i])[1].values():
            return ["invalid_action"]
    candidate, errors = _grade(brief, evidence, actions)
    try:
        if digest(report) != digest(candidate):
            errors.append("unsupported_claim")
    except (TypeError, ValueError):
        errors.append("malformed_claim")
    return errors


def create(root, brief, model, *, permissions, direction=None, budget=LIMITS,
           snapshot=None, expires_at=None):
    """Bind evidence and authority. The host never passes an outcome into a mission."""
    if permissions not in (RESEARCH, PAPER):
        raise PermissionError("Expected a scoped research or paper grant")
    if direction not in (None, "stress"):
        raise ValueError("Unknown direction")
    if expires_at is not None and _number(expires_at) <= 0:
        raise ValueError("Invalid expiry")
    budget = Budget.model_validate(budget)
    evidence, fingerprint = _evidence(brief, snapshot)
    mission_id = "m_" + uuid4().hex
    summary = dict(kind=_KIND, mission_id=mission_id, status="running", permissions=list(permissions),
                   direction=direction, as_of=brief.as_of, evidence_sha256=fingerprint,
                   budget=budget.model_dump(), identity=_identity(model), code=revision(),
                   steps=0, calls=0, attempts=0, tokens=0, expires_at=expires_at, errors=[],
                   model_cost_usd=0., actions=[])
    state = dict(summary=summary, evidence=evidence, timer=start_timer(), start=time(), phase="ready")
    MissionStore(root, mission_id, create=True).save(state, "created", evidence_sha256=fingerprint)
    return mission_id


def resume(root, mission_id, brief, model, *, permissions, max_steps=6, snapshot=None):
    """Resume from a confirmed receipt. A changed grant or changed evidence cannot be substituted."""
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("Invalid step limit")
    store = MissionStore(root, mission_id)
    with store.writer():
        state = store.load()
        s = state["summary"]
        if (s.get("kind") != _KIND or permissions not in (RESEARCH, PAPER)
                or list(permissions) != s["permissions"] or s["identity"] != _identity(model)
                or s["code"] != revision()):
            raise PermissionError("Mission binding changed")
        evidence, fingerprint = _evidence(brief, snapshot)
        if fingerprint != s["evidence_sha256"] or digest(state["evidence"]) != digest(evidence):
            raise PermissionError("Evidence changed")
        return _run_menu(store, state, model, count=6 if permissions == PAPER else 5, max_steps=max_steps,
                         question=lambda a: _menu(brief, evidence, s["direction"], a),
                         grade=lambda a: _grade(brief, evidence, a),
                         fingerprint=lambda: digest([brief.fingerprint, evidence]))


def approved(root, mission_id):
    state = MissionStore(root, mission_id).load()
    s = state["summary"]
    if s.get("kind") != _KIND or s["status"] != "completed":
        raise PermissionError("No independently approved report")
    return state["approved"]


@dataclass(frozen=True)
class Outcome:
    """One independently supplied, no-corporate-action holding period in USD per share."""

    open_at: str
    open_price: float
    close_at: str
    close_price: float
    available_at: str
    capacity: int = 10**8

    def __post_init__(self):
        for name in ("open_at", "close_at", "available_at"):
            object.__setattr__(self, name, instant(getattr(self, name)).isoformat())
        if (not instant(self.open_at) < instant(self.close_at) <= instant(self.available_at)
                or min(_number(self.open_price), _number(self.close_price)) <= 0
                or type(self.capacity) is not int or not 0 <= self.capacity <= 10**8):
            raise ValueError("Invalid forward window")


def _replay(b, outcome, action, size):
    """A pure one-security simulation. Settlement independently caps order notional and exposure."""
    from .investment import Intent
    from .paper.market import Tick, USD, units
    from .paper.settlement import Balance, Ticket, settle

    symbol = b.symbol
    price, entry, mark = (units(f"{v:.8f}") for v in (b.price, outcome.open_price, outcome.close_price))
    if min(price, entry, mark) <= 0:
        raise ValueError("Prices must be positive at replay precision")
    initial = 100_000 * USD
    held = 10_000 * USD // price
    # Non-paper arms use the same ex ante risk limit with deterministic sizing.
    scaled = size == "scale_in" or size == "shadow" and b.risk > .16
    target = 15_000 if scaled else 25_000
    targets = {"EXIT": 0, "REDUCE": held // 2, "REBALANCE": target * USD // price}
    intent = Intent(action, {symbol: targets[action]} if action in targets else {})
    change = intent.targets.get(symbol, held) - held
    if max(held, abs(change)) > 10**8:
        raise ValueError("Share limit exceeded")
    orders = (Ticket(client_id="single", symbol=symbol, signed=change),) if change else ()
    prior = Balance(cash=initial - held * price, positions=((symbol, held),) if held else ())
    start, end = instant(outcome.open_at).to_pydatetime(), instant(outcome.close_at).to_pydatetime()
    opening = Tick(seq=1, kind="open", at=start, received_at=start, prices=((symbol, entry),),
                   capacity=((symbol, outcome.capacity),))
    close = Tick(seq=2, kind="close", at=end, received_at=instant(outcome.available_at).to_pydatetime(),
                 prices=((symbol, mark),))
    traded, notices = settle(prior, opening, orders, max_order_atoms=20_000 * USD)
    final, _ = settle(traded, close)
    shares = dict(final.positions).get(symbol, 0)
    filled = shares - held
    fee = max(101, 2 * abs(filled)) * (USD // 100) if filled else 0
    # Reconstruct wealth from gap risk and subsequent marked P&L, independent of settlement cash.
    reconstructed = initial + held * (entry - price) + shares * (mark - entry) - fee
    if (final.nav != reconstructed or final.fees != fee or abs(filled) > outcome.capacity
            or filled * change < 0 or abs(filled) > abs(change) or abs(filled) * entry > 20_000 * USD):
        raise ValueError("Settlement discrepancy")
    realized = mark/entry - 1
    return dict(initial_usd=initial/USD, prior_shares=held, requested=change, filled=filled, shares=shares,
                fees_usd=fee/USD, nav_usd=final.nav/USD, cash_usd=final.cash/USD,
                notices=[n.model_dump() for n in notices], notice_atoms_per_usd=USD,
                net_return=final.nav/initial - 1, stock_return=realized,
                absolute_error=None if b.expected is None else abs(b.expected - realized))


def evaluate(root, brief, *, model=None, direction="stress", paper=False, outcome=None,
             score_as_of=None, snapshot=None, budget=LIMITS):
    """Run matched arms before the host supplies any outcome to the independent scorer.

    The explicit paper flag authorizes one isolated account replay. A separate
    scoring cutoff paired with an outcome authorizes a dated evaluation only.
    """
    if type(paper) is not bool or direction != "stress":
        raise ValueError("Invalid paper grant or directed scenario")
    if (outcome is None) != (score_as_of is None):
        raise PermissionError("Scoring requires a separate outcome and cutoff")
    if outcome is not None and (type(outcome) is not Outcome
                                or instant(outcome.open_at) <= instant(brief.as_of)
                                or instant(outcome.available_at) > instant(score_as_of)):
        raise ValueError("Immature or overlapping outcome")
    script = Script(brief)
    planner = script if model is None else model
    arms = {}
    for name in ("deterministic", "directed", "research", "paper"):
        if name == "paper" and not paper:
            arms[name] = {"status": "not_authorized"}
            continue
        policy = script if name == "deterministic" else planner
        grant = PAPER if name == "paper" else RESEARCH
        key = create(root, brief, policy, permissions=grant,
                     direction=direction if name == "directed" else None, snapshot=snapshot, budget=budget)
        result = resume(root, key, brief, policy, permissions=grant, snapshot=snapshot)
        if name != "deterministic" and any(result[k] != arms["deterministic"][k]
                                            for k in ("evidence_sha256", "budget", "code")):
            raise ValueError("Unmatched research inputs")
        if result["status"] == "completed":
            result["report"] = approved(root, key)
            if review(brief, result["report"], permissions=grant, snapshot=snapshot):
                raise ValueError("Research report failed replay")
        arms[name] = result
    if outcome is not None:
        for name, result in arms.items():
            if result["status"] == "not_authorized":
                continue
            # A failed research mission contributes a passive period, never a successful trade.
            action = result.get("report", {}).get("intent", "BLOCKED")
            score = _replay(brief, outcome, action, result.get("report", {}).get("size", "shadow"))
            result["score"] = dict(mode="paper" if name == "paper" else "shadow", action=action, **score)
    return dict(arms=arms, paper_authorized=paper, scoring_authorized=outcome is not None,
                planner="script_control" if model is None else type(model).__name__,
                score_as_of=None if score_as_of is None else instant(score_as_of).isoformat(),
                scored_outcome=None if outcome is None else asdict(outcome))
