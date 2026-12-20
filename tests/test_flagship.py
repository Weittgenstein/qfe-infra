"""Transfer, data leakage, independent reconstruction and research permissions."""

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from examples.monetary_policy_to_execution import generate, run, subscriptions
from examples.monetary_policy_to_execution.providers import records
from examples.monetary_policy_to_execution.schema import SCHEMA
from examples.monetary_policy_to_execution.verify import verify


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    root = tmp_path_factory.mktemp("forecast-study") / "releases"
    generate.export(root, 16)
    return root


@pytest.fixture(scope="module")
def history(archive):
    return tuple(records(archive / "public.jsonl"))


@pytest.fixture(scope="module")
def portfolio(history):
    return run.study(history, quarters=16, dynamic=True, protection="put", rule="optimal")


def test_provider_equivalence_without_generator(archive, portfolio, tmp_path):
    # This copy can read the vendor tape but cannot import the fixture producer.
    project = tmp_path / "study"
    project.mkdir()
    for name in ("run", "research", "providers", "builders", "schema", "verify"):
        shutil.copy(Path(run.__file__).with_name(name + ".py"), project)
    cmd = [
        sys.executable,
        "-m",
        "study.run",
        str(archive / "tape.csv"),
        "out",
        "--quarters",
        "16",
        "--dynamic",
        "--protection",
        "put",
        "--rule",
        "optimal",
    ]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    path = tmp_path / "out/study.json"
    assert json.loads(path.read_bytes()) == json.loads(json.dumps(portfolio))
    subprocess.run([sys.executable, "-I", "-S", str(project / "verify.py"), str(path)], check=True)


def test_independent_ledger_and_actual_feedback(portfolio):
    assert verify(portfolio)["fills"] > 0
    assert any(e["kind"] == "expiry" for e in portfolio["events"])
    assert any(d["execution"]["unfilled"] for d in portfolio["decisions"])
    assert len(portfolio["cfo_scores"]) == 15 * 3 * 2
    assert all(x["status"] == "scored" for x in portfolio["cfo_scores"])
    assert [r["training"] for r in portfolio["decisions"]] == list(range(15))
    assert len(portfolio["scores"]) == 7
    assert all(d["action"] == "ABSTAIN" for d in portfolio["decisions"][:8])


@pytest.mark.parametrize("attribute", ["fee", "price", "quantity", "at"])
def test_corrupted_reports_fail(portfolio, attribute):
    copy = deepcopy(portfolio)
    row = next(e for e in copy["events"] if e["kind"] == "fill")
    row[attribute] = "1999-01-01T00:00:00+00:00" if attribute == "at" else row[attribute] + 1
    with pytest.raises(ValueError):
        verify(copy)


def test_approval_and_financial_evidence_are_reconstructed(portfolio):
    copy = deepcopy(portfolio)
    copy["decisions"][-1]["targets"]["ASH"] += 1
    with pytest.raises(ValueError):
        verify(copy)
    copy = deepcopy(portfolio)
    copy["forecasts"][-1]["statement"]["cash"] += 1
    with pytest.raises(ValueError):
        verify(copy)


def test_risk_and_covariance_use_the_same_empirical_probability(portfolio):
    for d in portfolio["decisions"]:
        for model in d["distributions"].values():
            for i, risk in enumerate(model["risk"]):
                assert model["covariance"][i][i] == pytest.approx(risk**2, abs=1e-14)


@pytest.mark.parametrize(
    "field", ["covariance", "return label", "return score", "CFO score", "hedge payoff", "hedge feasibility"]
)
def test_verifier_rederives_scores_and_protection(portfolio, field):
    report = deepcopy(portfolio)
    d = report["decisions"][-1]
    if field == "covariance":
        d["distributions"]["factor"]["covariance"][0][1] += 0.01
    elif field == "return label":
        report["scores"][-1]["actual"][1] += 0.01
    elif field == "return score":
        report["scores"][-1]["metrics"]["ensemble"]["crps"] += 0.001
    elif field == "CFO score":
        report["cfo_scores"][0]["error"] += 1
    elif field == "hedge payoff":
        d["protection"][-1]["wealth"][0] += 1
    else:
        p = d["protection"][-1]
        p["feasible"] = not p["feasible"]
    with pytest.raises(ValueError, match=field):
        verify(report)


def test_next_open_and_delayed_restatement_cannot_rewrite_order(history, portfolio):
    d = portfolio["decisions"][10]
    changed = [
        replace(x, value=x.value + 200)
        if x.name == "open" and x.known_at.isoformat() == d["entry"]
        else replace(x, value=180.0)
        if x.source == "restated-10"
        else x
        for x in history
    ]
    other = run.study(changed, quarters=16, dynamic=True, protection="put", rule="optimal")
    assert other["decisions"][:10] == portfolio["decisions"][:10]
    for key in ("action", "information", "evidence", "paths", "targets"):
        assert other["decisions"][10][key] == d[key]
    assert other["decisions"][10]["open_prices"] != d["open_prices"]
    assert other["scores"] != portfolio["scores"]
    verify(other)


def test_substitute_renewals_model_and_independent_history():
    result = run.study(subscriptions.provider(), quarters=16, industry=subscriptions.renewals)
    assert verify(result)["fills"] > 0
    assert all(r["method"] == "renewals" for r in result["forecasts"])
    assert all(r["inventory"] == 0 for r in result["forecasts"])


def test_unavailable_inputs_preserve_holdings_and_do_not_backselect_agent(history, tmp_path):
    broken = [x for x in history if x.source != "ASH-14"]
    report = run.study(broken, quarters=16)
    d = report["decisions"][-1]
    assert d["action"] == "ABSTAIN" and d["abstention"] == "incomplete filing"
    assert d["holdings"] and d["holdings"] == report["ledger"]["positions"]
    assert run.agent_task(report, tmp_path)["status"] == "unavailable"
    assert not list(tmp_path.iterdir())
    verify(report)


def test_harness_task_requires_separate_grants(portfolio, tmp_path):
    result = run.agent_task(portfolio, tmp_path)
    assert result["arms"]["paper"]["status"] == "not_authorized"
    assert result["arms"]["research"]["status"] == "completed"
    assert "score" not in result["arms"]["research"]
    scored = run.agent_task(portfolio, tmp_path, paper=True, scoring=True)
    assert scored["arms"]["paper"]["score"]["mode"] == "paper"
    assert scored["arms"]["research"]["score"]["mode"] == "shadow"
    assert scored["arms"]["research"]["report"]["as_of"] == portfolio["decisions"][-1]["at"]


def test_overlapping_or_dimensionally_invalid_reports(history):
    bad = [
        replace(x, spec=replace(SCHEMA["sales"], frequency="year")) if x.name == "sales" else x
        for x in history
    ]
    with pytest.raises(ValueError, match="Incompatible"):
        run.study(bad, quarters=3)
    with pytest.raises(ValueError, match="ambiguous"):
        run.study(history + history, quarters=3)


def test_agent_rejects_tampering_and_nonboolean_grants(portfolio, tmp_path):
    with pytest.raises(PermissionError):
        run.agent_task(portfolio, tmp_path, scoring="False")
    report = deepcopy(portfolio)
    report["decisions"][-1]["distributions"]["ensemble"]["mean"][0] = -0.95
    with pytest.raises(ValueError, match="distribution"):
        run.agent_task(report, tmp_path, paper=True)
    assert not list(tmp_path.iterdir())


def test_revision_does_not_revalue_prior_equity(history):
    from qfe_infra.integration import observe

    from examples.monetary_policy_to_execution.builders import forecasts
    from examples.monetary_policy_to_execution.research import value
    from examples.monetary_policy_to_execution.schema import calendar

    end = history[0].period_end
    _, close, _ = calendar(end)
    first = forecasts(observe(history, as_of=close), end)["ASH"]
    revised = [
        replace(x, value=x.value + 1_000_000) if x.name == "cash" and x.source == "ASH-0" else x
        for x in history
    ]
    second = forecasts(observe(revised, as_of=close), end)["ASH"]
    a, b = value(first, first, 0.03, 0.03), value(first, second, 0.03, 0.03)
    assert b.channels["base"] == a.channels["base"]
    assert b.valuation > a.valuation
    with pytest.raises(ValueError, match="share bases"):
        value(first, (second[0], dict(second[1], shares=2)), 0.03, 0.03)
