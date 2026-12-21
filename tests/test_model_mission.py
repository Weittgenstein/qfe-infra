"""Numerical replay, selective abstention, grants and solver receipts."""
from dataclasses import replace

import numpy as np
import pytest

from qfe_infra import model_mission as m
from qfe_infra.mission_store import MissionStore


def start(root, study, model, **kwargs):
    return m.create(root, study, model, permissions=m.GRANT, **kwargs)


class Choice(m.Analyst):
    def __init__(self, option):
        self.option = option
        self.configuration_sha256 = m.digest(option)

    def choose(self, prompt, letters, tokens_left):
        if self.option in letters.values():
            return m.Decision(action=self.option, tokens=1)
        return super().choose(prompt, letters, tokens_left)


@pytest.mark.parametrize("case", ["saving", "persistence", "weak"])
def test_approved_replays_only_verified_results(tmp_path, case):
    model, study = m.Analyst(), m.benchmark(case)
    mid = start(tmp_path, study, model)
    first = m.resume(tmp_path, mid, study, model, max_steps=2)
    assert first["steps"] == 2 and not first["solver_calls"]
    with pytest.raises(PermissionError):
        m.approved(tmp_path, mid)
    middle = m.resume(tmp_path, mid, study, model, max_steps=1)
    assert middle["steps"] == 3 and middle["solver_calls"] == 1
    final = m.resume(tmp_path, mid, study, m.Analyst())
    assert final["status"] == "completed" and final["solver_calls"] == 1 and final["calls"] == 5
    assert final == m.resume(tmp_path, mid, study, model)
    report = m.approved(tmp_path, mid)
    assert m.review(study, report) == []
    fit = report["fit"]
    assert final["fit_sha256"] == m.digest(fit)
    if case == "weak":
        assert fit["parameters"] is None and fit["losses"] is None
        assert final["actions"][-2:] == ["withhold", "insufficient"]
    elif case == "saving":
        assert fit["parameters"]["beta"] == pytest.approx(.95515738)
        assert fit["candidate"]["invariant_l1"] < 1e-12 and fit["target_error"] < 1e-8
    else:
        assert fit["parameters"]["rho"] == pytest.approx(.83917693)
        assert fit["losses"]["candidate"] == pytest.approx(.08434327)
    fit["parameters"] = {}
    assert m.review(study, report) == ["numerical_replay"]
    assert m.review(study, m.approved(tmp_path, mid)) == []


@pytest.mark.parametrize("case", ["saving", "persistence"])
def test_validation_cannot_modify_fit(case):
    study = m.benchmark(case)
    initial = m._fit(study)
    target = float(np.mean(study.values[:study.train])) if case == "persistence" else .125
    changed = replace(study, values=study.values[:study.train]+(target,)*(len(study.values)-study.train))
    alternate = m._fit(changed)
    assert initial["parameters"] == alternate["parameters"]
    assert m._verdict(initial) == "candidate" and m._verdict(alternate) == "benchmark"


def test_small_regular_ar_uses_training_slope_even_when_the_gradient_is_tiny():
    # The Gram ratio is just above 2e-6. Starting at zero used to fail the
    # independent slope check although the lag relation is exact.
    packet = replace(m.benchmark(), values=(0., .003)*5, train=8)
    fit = m._fit(packet)
    assert fit["status"] == "regular" and 2e-6 < fit["rank_ratio"] < 3e-6
    assert fit["parameters"] == pytest.approx(dict(intercept=.003, rho=-1.), abs=1e-12)
    assert fit["losses"]["candidate"] < 1e-24
    assert fit["losses"]["benchmark"] == pytest.approx(.0015**2)
    weak = m._fit(replace(packet, values=(0., .001)*5))
    assert weak["status"] == "weak" and weak["losses"] is weak["parameters"] is None


@pytest.mark.parametrize("option,expected", [("capital_saving", 0), ("fit_all", 0), ("causal", 1),
                                            ("weak", 1), ("benchmark", 1)])
def test_host_rejects_misuse(tmp_path, option, expected):
    model, study = Choice(option), m.benchmark()
    mid = start(tmp_path, study, model)
    result = m.resume(tmp_path, mid, study, model)
    assert result["status"] == "rejected" and result["solver_calls"] == expected and result["errors"]
    with pytest.raises(PermissionError):
        m.approved(tmp_path, mid)


def test_no_retries_on_unknown_solver_usage(tmp_path, monkeypatch):
    model, study = m.Analyst(), m.benchmark()
    mid = start(tmp_path, study, model)

    def interrupt(packet):
        raise KeyboardInterrupt()

    monkeypatch.setattr(m, "_fit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.resume(tmp_path, mid, study, model)
    summary = m.resume(tmp_path, mid, study, model)
    assert summary["status"] == "interrupted_solver" and summary["solver_calls"] == 1


def test_unconfirmed_inference_and_checked_solver_receipt(tmp_path, monkeypatch):
    model, study = m.Analyst(), m.benchmark()
    mid = start(tmp_path, study, model)
    original = MissionStore.save

    def interrupt(store, state, kind, **kwargs):
        if kind == "receipt" and state["summary"]["steps"] == 2:
            raise KeyboardInterrupt()
        return original(store, state, kind, **kwargs)

    monkeypatch.setattr(MissionStore, "save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.resume(tmp_path, mid, study, model)
    summary = m.resume(tmp_path, mid, study, model)
    assert summary["status"] == "interrupted_inference" and summary["usage_unknown"]
    assert summary["solver_calls"] == 1 and summary["calls"] == 3


def test_independent_check_rejects_bad_numerics(tmp_path, monkeypatch):
    model, study = m.Analyst(), m.benchmark()
    mid = start(tmp_path, study, model)
    original = m.moments
    monkeypatch.setattr(m, "moments", lambda *a, **kw: replace(original(*a, **kw), params=np.zeros(2)))
    assert m.resume(tmp_path, mid, study, model)["status"] == "solver_failed"
    saving = replace(m.benchmark("saving"), values=(90., .1))
    mid = start(tmp_path, saving, model)
    assert m.resume(tmp_path, mid, saving, model)["status"] == "solver_failed"


def test_permission_cutoff_and_binding(tmp_path):
    model, study = m.Analyst(), m.benchmark()
    with pytest.raises(ValueError):
        replace(study, as_of="2025-01-01T00:00:00Z")
    with pytest.raises(ValueError):
        replace(study, values=(1.,)*10+(float("nan"),)*26)
    with pytest.raises(PermissionError):
        m.create(tmp_path, study, model, permissions=m.GRANT+("holdout",))
    mid = start(tmp_path, study, model)
    with pytest.raises(PermissionError):
        m.resume(tmp_path, mid, m.benchmark("weak"), model)
    with pytest.raises(PermissionError):
        m.resume(tmp_path, mid, study, Choice("causal"))
    MissionStore(tmp_path, mid).cancel()
    assert m.resume(tmp_path, mid, study, model)["status"] == "cancelled"


def test_budget_stops_before_solver(tmp_path):
    model, study = m.Analyst(), m.benchmark()
    for options in (dict(budget=m.Budget(calls=2)), dict(budget=m.Budget(context_bytes=8)), dict(expires_at=1)):
        mid = start(tmp_path, study, model, **options)
        result = m.resume(tmp_path, mid, study, model)
        assert result["status"] in {"expired", "budget_exhausted"} and not result["solver_calls"]


@pytest.mark.parametrize("overrides", [{"seconds": "bad"}, {"attempts": -1}, {"calls": 500}])
def test_copied_budgets_are_revalidated_before_creating_a_mission(tmp_path, overrides):
    with pytest.raises(ValueError):
        start(tmp_path, m.benchmark(), m.Analyst(), budget=m.LIMITS.model_copy(update=overrides))
    assert not list(tmp_path.iterdir())
