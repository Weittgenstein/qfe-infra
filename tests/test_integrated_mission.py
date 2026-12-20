"""Joint economic validation, guarded QAH reasoning and ex post paper comparisons."""
from dataclasses import replace
from time import time

import pytest

from examples.integrated_mission import exercises
from qfe_infra.integrated_research import ResearchTools, benchmark, run_tools
from qfe_infra.integrated_mission import (
    LIMITS, PAPER, RESEARCH, Script, approved, create, evaluate, resume,
)
from qfe_infra.mission_store import MissionStore
from qfe_infra.qah import Decision


def test_research_receipts_and_units():
    study = run_tools(benchmark())
    assert len({r["evidence_sha256"] for r in study.values()}) == 1
    assert study["models"]["result"]["cards"]["hank"]["frequency"] == "model period"
    assert not study["calibration"]["result"]["compatible_rate"]
    assert study["demand"]["result"]["causal"] is False
    assert study["demand"]["result"]["scenario_units"] < 104.
    assert study["forecast"]["result"]["historical_mean"] == pytest.approx(23.5/3)
    assert study["valuation"]["result"]["equity"] == pytest.approx(112.5)
    assert study["valuation"]["result"]["implied_growth"] == pytest.approx(.01)
    assert study["discount_stress"]["result"]["equity"] == pytest.approx(100.)
    assert study["margin_stress"]["result"]["equity"] == pytest.approx(105.)
    assert study["risk"]["result"]["expected"] == .035
    assert run_tools(replace(benchmark(), demand_history=()))["demand"]["result"] == {
        "status": "insufficient_variation", "causal": False}
    for name in ("paper_order", "open_holdout", "../profile", "risk "):
        with pytest.raises(PermissionError):
            ResearchTools(benchmark()).call(name)


def test_independent_repricing_and_demand_audit(monkeypatch):
    from qfe_infra import integrated_research as research
    monkeypatch.setattr(research, "dcf", lambda *args, **kwargs: 110.)
    with pytest.raises(ValueError, match="equity"):
        ResearchTools(benchmark()).call("valuation")
    monkeypatch.setattr(research, "_demand",
                        lambda b: dict(status="descriptive", causal=False, scenario_units=104., log_slope=0.))
    with pytest.raises(ValueError, match="demand"):
        ResearchTools(benchmark()).call("demand")


@pytest.mark.parametrize("change", [dict(price=True), dict(available_at="2024-03-28T20:00:01Z"),
                                    dict(as_of="2024-04-01"), dict(expected=-2.), dict(discount=float("nan")),
                                    dict(source=""), dict(history=[1]), dict(risk=-.1),
                                    dict(demand_history=((.1, 0),))])
def test_reject_malformed_or_late_evidence(change):
    with pytest.raises(ValueError):
        replace(benchmark(), **change)


@pytest.mark.parametrize("case,b,x", list(exercises()))
def test_matched_decisions_reconcile_each_account(tmp_path, case, b, x):
    rows = evaluate(tmp_path, b, outcome=x, score_as_of=x.available_at, paper=True)["arms"]
    assert all(s["status"] == "completed" for s in rows.values())
    assert len({s["evidence_sha256"] for s in rows.values()}) == 1
    assert rows["directed"]["direction"] == "stress" and rows["research"]["direction"] is None
    assert rows["paper"]["score"]["mode"] == "paper" and rows["research"]["score"]["mode"] == "shadow"
    assert rows["deterministic"]["steps"] == 5 and rows["paper"]["steps"] == 6
    assert rows["deterministic"]["score"]["nav_usd"] == rows["paper"]["score"]["nav_usd"]
    action, fill = {"liquid": ("REBALANCE", 150), "thin": ("REBALANCE", 20), "volatile": ("REDUCE", -50),
                    "flat": ("HOLD", 0), "negative": ("EXIT", -100), "missing": ("ABSTAIN", 0)}[case]
    score = rows["paper"]["score"]
    assert (score["action"], score["filled"]) == (action, fill)
    assert score["nav_usd"] == 90_000 - x.open_price * fill - score["fees_usd"] + (100 + fill) * x.close_price
    if case == "thin":
        assert rows["paper"]["report"]["size"] == "scale_in"
        assert [n["kind"] for n in score["notices"]] == ["partial", "cancelled"]
    if case == "missing":
        assert score["absolute_error"] is None
        assert score["shares"] == 100


def test_grants_immutability_and_cancellation(tmp_path):
    b = benchmark()
    script = Script(b)
    for grant in [(), (*RESEARCH, "holdout"), ("paper",)]:
        with pytest.raises(PermissionError):
            create(tmp_path, b, script, permissions=grant)
    m = create(tmp_path, b, script, permissions=RESEARCH)
    with pytest.raises(PermissionError):
        resume(tmp_path, m, b, script, permissions=PAPER)
    with pytest.raises(PermissionError):
        resume(tmp_path, m, replace(b, price=1.), script, permissions=RESEARCH)
    with pytest.raises(PermissionError):
        resume(tmp_path, m, b, Script(replace(b, source="other")), permissions=RESEARCH)
    assert resume(tmp_path, m, b, script, permissions=RESEARCH, max_steps=3)["steps"] == 3
    MissionStore(tmp_path, m).cancel()
    assert resume(tmp_path, m, b, script, permissions=RESEARCH)["status"] == "cancelled"
    with pytest.raises(PermissionError):
        approved(tmp_path, m)
    m = create(tmp_path, b, script, permissions=RESEARCH, expires_at=time() - 1)
    assert resume(tmp_path, m, b, script, permissions=RESEARCH)["status"] == "expired"


def test_data_change_after_cutoff_does_not_move_choices(tmp_path):
    _, b, x = next(exercises())
    before = evaluate(tmp_path, b)
    assert not before["scoring_authorized"] and not before["paper_authorized"]
    assert before["arms"]["paper"]["status"] == "not_authorized"
    with pytest.raises(PermissionError):
        evaluate(tmp_path, b, outcome=x)
    with pytest.raises(ValueError):
        evaluate(tmp_path, b, outcome=x, score_as_of=x.close_at)
    with pytest.raises(ValueError):
        evaluate(tmp_path, b, outcome=replace(x, open_at=b.as_of), score_as_of=x.available_at)
    after = evaluate(tmp_path, b, outcome=replace(x, open_price=150.), score_as_of=x.available_at)
    for name in ("directed", "research", "deterministic"):
        a, c = before["arms"][name], after["arms"][name]
        assert a["actions"] == c["actions"] and a["report"] == c["report"]
        assert c["score"]["notices"][0]["reason"] == "notional_limit"


class Intervene(Script):
    def __init__(self, b, action):
        super().__init__(b)
        self.configuration_sha256 = "a"*64
        self.action = action

    def choose(self, prompt, letters, tokens_left):
        chosen = super().choose(prompt, letters, tokens_left).action
        if self.action in letters.values() or self.action == "open_holdout":
            chosen = self.action
        return Decision(action=chosen, tokens=7)


@pytest.mark.parametrize("choice,error", [("direct_hank", "unmapped_policy_unit"), ("EXIT", "outside_mandate"),
                                           ("historical_average", "wrong_cash_flow"),
                                           ("valuation_gap", "unsupported_return"),
                                           ("same_quote", "missing_counterevidence"),
                                           ("double_size", "risk_limit")])
def test_rejection_prevents_orders(tmp_path, choice, error):
    _, b, x = next(exercises())
    rows = evaluate(tmp_path, b, model=Intervene(b, choice), paper=True, outcome=x,
                    score_as_of=x.available_at)["arms"]
    assert rows["paper"]["errors"] == [error]
    assert rows["paper"]["status"] == "rejected"
    assert rows["paper"]["score"]["action"] == "BLOCKED"
    assert rows["paper"]["score"]["notices"] == []
    assert rows["paper"]["tokens"] == 42
    assert "report" not in rows["paper"]


def test_budget_denials_and_negative_cash_flow(tmp_path):
    b = replace(benchmark(), forecast=-4.)
    model = Script(b)
    m = create(tmp_path, b, model, permissions=RESEARCH)
    assert resume(tmp_path, m, b, model, permissions=RESEARCH)["status"] == "completed"
    assert approved(tmp_path, m)["intent"] == "ABSTAIN"
    assert approved(tmp_path, m)["valuation"]["status"] == "unsupported_perpetuity"
    model = Intervene(b, "open_holdout")
    m = create(tmp_path, b, model, permissions=RESEARCH)
    s = resume(tmp_path, m, b, model, permissions=RESEARCH)
    assert s["status"] == "denied" and s["tokens"] == 7
    model = Intervene(b, "forward_fcfe")
    m = create(tmp_path, b, model, permissions=RESEARCH, budget=LIMITS.model_copy(update={"tokens": 6}))
    result = resume(tmp_path, m, b, model, permissions=RESEARCH)
    assert result["status"] == "budget_exhausted" and result["tokens"] == 7


@pytest.mark.parametrize("point", ["intent", "receipt", "applied", "terminal"])
def test_one_confirmed_choice_per_step_after_crash(tmp_path, monkeypatch, point):
    b = benchmark()
    model = Intervene(b, "discount_stress")
    m = create(tmp_path, b, model, permissions=PAPER)
    save = MissionStore.save

    def crash(self, state, kind, **kwargs):
        save(self, state, kind, **kwargs)
        if kind == point:
            raise SystemExit()

    monkeypatch.setattr(MissionStore, "save", crash)
    with pytest.raises(SystemExit):
        resume(tmp_path, m, b, model, permissions=PAPER)
    monkeypatch.setattr(MissionStore, "save", save)
    result = resume(tmp_path, m, b, model, permissions=PAPER)
    assert resume(tmp_path, m, b, model, permissions=PAPER) == result
    if point == "intent":
        assert result["status"] == "interrupted_inference" and result["usage_unknown"]
    else:
        assert result["calls"] == 6 and result["steps"] == 6 and result["tokens"] == 42
        assert result["status"] == "completed"


def test_scenario_selection_is_economic_and_only_descriptive(tmp_path):
    b = benchmark()
    model = Intervene(b, "volume_stress")
    packet = run_tools(b)
    price = packet["volume_stress"]["result"]["equity"]
    assert price == pytest.approx(112.5 * packet["demand"]["result"]["scenario_units"]/104)
    mission = create(tmp_path, b, model, permissions=RESEARCH)
    assert resume(tmp_path, mission, b, model, permissions=RESEARCH)["status"] == "completed"
    report = approved(tmp_path, mission)
    assert report["challenge"] == "volume_stress" and report["alternative"]["equity"] == price
    assert not report["demand"]["causal"]
    missing = replace(b, demand_history=())
    assert run_tools(missing)["volume_stress"]["result"]["status"] == "no_volume_downside"


def test_model_card_retrieval_cutoff_and_posterior_replacement(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from qfe_infra.economics import reference

    b = benchmark()
    posterior = {"flat": {"rho": .75}}
    seen = []

    def load(path, *, as_of):
        seen.append((path, as_of))
        return SimpleNamespace(card={"name": "rbc"}, digest="s", diagnostics={"posteriors": posterior})

    monkeypatch.setattr(reference, "load", load)
    tools = ResearchTools(b, snapshot="local")
    result = tools.call("models")["result"]["snapshot"]
    assert result["posteriors"] == posterior
    result["posteriors"]["flat"]["rho"] = .2
    assert tools.call("models")["result"]["snapshot"]["posteriors"]["flat"]["rho"] == .75
    script = Script(b)
    m = create(tmp_path, b, script, permissions=RESEARCH, snapshot="local")
    posterior["flat"]["rho"] = .90
    with pytest.raises(PermissionError):
        resume(tmp_path, m, b, script, permissions=RESEARCH, snapshot="local")
    assert seen == [("local", b.as_of)]*3


def test_unapproved_size_is_independently_rejected(tmp_path):
    _, b, x = list(exercises())[1]
    rows = evaluate(tmp_path, b, model=Intervene(b, "full_size"), paper=True,
                    outcome=x, score_as_of=x.available_at)["arms"]
    assert rows["research"]["status"] == "completed"
    assert rows["paper"]["errors"] == ["risk_limit"] and rows["paper"]["score"]["filled"] == 0


def test_interrupted_inference_never_retries_with_different_cost(tmp_path):
    b = benchmark()

    class BrokenAdapter(Script):
        calls = 0

        def choose(self, prompt, letters, tokens_left):
            self.calls += 1
            raise RuntimeError("private")

    model = BrokenAdapter(b)
    key = create(tmp_path, b, model, permissions=RESEARCH)
    for _ in range(2):
        s = resume(tmp_path, key, b, model, permissions=RESEARCH)
        assert s["status"] == "model_error" and s["usage_unknown"]
        assert "private" not in str(s)
    assert model.calls == 1


def test_nonpositive_effective_prices_do_not_trade(tmp_path):
    _, b, x = next(exercises())
    with pytest.raises(ValueError, match="precision"):
        evaluate(tmp_path, b, outcome=replace(x, open_price=1e-12), score_as_of=x.available_at)


def test_recompute_approved_report_from_packet(tmp_path):
    from qfe_infra.integrated_mission import review

    b = benchmark()
    arms = evaluate(tmp_path, b, paper=True)["arms"]
    report = arms["paper"]["report"]
    assert review(b, report, permissions=PAPER) == []
    assert review(b, report) == ["unsupported_claim"]
    assert review(b, dict(report, intent="BUY"), permissions=PAPER) == ["invalid_action"]
    assert review(b, dict(report, rating="buy"), permissions=PAPER) == ["unsupported_claim"]
    assert review(replace(b, source="late"), report, permissions=PAPER) == ["unverified_source"]
    report["valuation"]["equity"] += .01
    assert review(b, report, permissions=PAPER) == ["unsupported_claim"]
