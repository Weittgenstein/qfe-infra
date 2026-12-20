from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from qfe_infra import isolated, research_code as rc

ROWS = ((2., 4.), (3., 1.5))
TARGET = (-1., .5)


def solve(model, calls, **options):
    return rc.solve("REV_5", model, ROWS, TARGET, grant=True, repair=False,
                    record=lambda event, fields: calls.append(event), **options)


def test_chronological_windows_and_training_only():
    data = pd.DataFrame(dict(a=[1, 2, 3, 4], b=[11, 12, 13, 14]))
    assert rc.windows(data, 2) == ((1, 2, 3), (11, 12, 13), (2, 3, 4), (12, 13, 14))
    for frame in (data[::-1], data*0, data*np.nan, data.rename(columns={"b": "a"})):
        with pytest.raises(ValueError):
            rc.windows(frame, 2)
    for w in (True, 0, -1, 4, 64):
        with pytest.raises(ValueError):
            rc.windows(data, w)


def test_grant_before_writing_or_model_loading(tmp_path):
    with pytest.raises(PermissionError):
        rc.study(tmp_path, grant=1)
    assert not list(tmp_path.iterdir())
    with pytest.raises(PermissionError):
        rc.solve("REV_5", None, ROWS, TARGET, grant=False, repair=True, record=None)


def test_feedback_one_repair_and_journal(monkeypatch):
    outputs = iter([rc.Program(rc.formula(1), 8), rc.Program(rc.formula(-1), 9)])
    prompts = []

    class Repair:
        def generate(self, task, prompt, remaining):
            prompts.append(prompt)
            return next(outputs)

    def execute(source, rows):
        assert rows == ROWS
        return dict(isolated=True, status="ok", source_sha256=sha256(source.encode()).hexdigest(),
                    values=list(TARGET) if source == rc.formula(-1) else [1., -.5])

    monkeypatch.setattr(isolated, "execute", execute)
    calls = []
    result = solve(Repair(), calls)
    assert result["accepted"] and result["calls"] == 2 and result["tokens"] == 17
    assert result["attempts"][0]["receipt"]["status"] == "wrong_sign"
    assert "wrong_sign" in prompts[1] and "wrong_sign" not in prompts[0]
    assert calls == ["generate", "execute", "graded"]*2 + ["finished"]
    assert "values" not in result["attempts"][1]["receipt"]


def test_model_failure_or_budget_cannot_trigger_execution(monkeypatch):
    monkeypatch.setattr(isolated, "execute", lambda *args: pytest.fail("unexpected execution"))

    class Bad:
        def generate(self, *args):
            raise ValueError("private detail")

    result = solve(Bad(), [])
    assert not result["tokens_complete"] and result["status"] == "unknown_inference"
    assert "private" not in str(result)

    class Cost:
        def generate(self, *args):
            return rc.Program(rc.formula(1), 1025)

    assert solve(Cost(), [])["status"] == "budget_exhausted"

    class Malformed:
        def generate(self, *args):
            return rc.Program(None, 7)

    result = solve(Malformed(), [])
    assert result["status"] == "invalid_response" and result["tokens"] == 7
    assert result["calls"] == 1 and result["attempts"][0]["tokens"] == 7


def test_denied_text_is_never_replayed_or_saved(monkeypatch):
    class Text:
        def generate(self, *args):
            return rc.Program("do_not_repeat()", 9)

    monkeypatch.setattr(isolated, "execute", lambda *args: dict(status="forbidden", raw="do_not_repeat"))
    events = []
    result = rc.solve("REV_5", Text(), ROWS, TARGET, grant=True, repair=False,
                      record=lambda event, fields: events.append(json.dumps(fields)))
    assert not result["accepted"] and result["calls"] == 1
    assert "do_not_repeat" not in str(events)
    assert rc._allowed_repair("def factor(x):\n    return (x[0] / x[1] - 1.0)")


@pytest.mark.parametrize("change", [{"isolated": False}, {"source_sha256": "bad"}, {"values": [1.]},
                                    {"values": [True, False]}, {"values": [1., np.inf]}])
def test_invalid_worker_receipt_cannot_pass(monkeypatch, change):
    source = rc.formula(-1)
    result = dict(status="ok", isolated=True, source_sha256=sha256(source.encode()).hexdigest(),
                  values=list(TARGET))
    monkeypatch.setattr(isolated, "execute", lambda *args: {**result, **change})
    with pytest.raises(ValueError):
        rc.check(source, ROWS, TARGET)


def test_llm14_prefix_against_real_worker(tmp_path):
    if isolated.execute(rc.formula(1), ROWS)["status"] == "isolation_unavailable":
        pytest.skip("Linux isolation unavailable")
    root = rc.study(tmp_path, grant=True, models=(tmp_path/"missing",))
    plan = json.loads((root/"manifest.json").read_text())
    result = json.loads((root/"results.json").read_text())
    assert plan["holdout"] == "sealed" and plan["through"].startswith("2021-12-03")
    assert result["research_trials"] == 0 and result["unavailable"] == [1]
    assert len(result["results"]) == 4
    for r in result["results"]:
        assert r["accepted"] and r["calls"] == 1
        assert len(r["attempts"]) == int(r["repair"])+1
        step = r["attempts"][-1]["receipt"]
        assert step["max_error"] < 1e-14 and step["rows"] == (2820 if r["task"] == "REV_5" else 2640)
        if r["repair"]:
            assert r["attempts"][0]["receipt"]["status"] == "wrong_sign"
