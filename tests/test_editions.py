"""US evidence identity, dating and matched evaluation controls."""
from dataclasses import replace
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics import editions, reference
from qfe_infra.economics.julia_bridge import DEPOT


CLOCK = "2026-12-21T05:44:00Z"


def study(**overrides):
    fields = dict(name="project-income", version="3", country="CA", method="survey mean",
                  unit="CAD", sample="2021", cutoff="2022-01-01T00:00Z", available_at=CLOCK,
                  sources={"households": "illustration"}, parameters={"mean": np.float64(100)},
                  diagnostics={"n": 2}, validation={"direct": 100}, limitations="Synthetic pair",
                  results={"weights": np.array([.5, .5])})
    return editions.project(**(fields | overrides))


def test_project_pin_and_clock(tmp_path):
    path = tmp_path/"fit.json"
    record = study()
    digest = record.save(path)
    assert editions.load(path, as_of=CLOCK, digest=digest, name=record.name, country="CA", unit="CAD") == record
    with pytest.raises(FileExistsError):
        record.save(path)
    for options in (dict(name="another"), dict(unit="USD"), dict(country="US"),
                    dict(as_of="2026-12-21T05:43Z"), dict(digest="0"*64)):
        with pytest.raises(ValueError):
            editions.load(path, **(dict(as_of=CLOCK, digest=digest) | options))
    record.parameters["mean"] = 10
    with pytest.raises(ValueError, match="digest"):
        record.save(tmp_path/"changed")
    edited = json.loads(path.read_text())
    edited["parameters"]["mean"] = 10
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="digest"):
        editions.load(path, as_of=CLOCK, digest=digest)
    path.write_text("{}")
    with pytest.raises(ValueError, match="format"):
        editions.load(path, as_of=CLOCK, digest=digest)


@pytest.mark.parametrize("change", [dict(name="us_nk"), dict(version=""), dict(unit=" "),
    dict(sources={}), dict(diagnostics={}), dict(validation={}), dict(parameters={"beta": np.nan}),
    dict(available_at="2021-01-01T01:00Z"), dict(cutoff="2022-01-01")])
def test_project_cannot_claim_reference_or_drop_evidence(change):
    with pytest.raises(ValueError):
        study(**change)


def test_missing_archives_and_future_receipt(tmp_path):
    from qfe_infra.economics.us_macro import _series, PINS
    with pytest.raises(ValueError, match="receipt"):
        editions.pricing_edition(tmp_path, as_of=CLOCK, received_at="2027-01-01T00:00Z")
    pin = PINS["FEDFUNDS"]
    clock = pd.Timestamp(CLOCK)
    with pytest.raises(ValueError, match="pinned"):
        _series(tmp_path, "FEDFUNDS", "annual percent", clock)
    path = tmp_path/"fred-example"
    path.mkdir()
    (path/"manifest.json").write_text(json.dumps(dict(params={"series_id": "FEDFUNDS"},
        sha256=pin, ingested_at="2027-01-01T00:00Z")))
    with pytest.raises(ValueError, match="received"):
        _series(tmp_path, "FEDFUNDS", "annual percent", clock)


@pytest.mark.skipif(not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir(),
                    reason="CE1 Julia environment required")
def test_rolling_errors_use_frozen_fit_and_initial_releases():
    pytest.importorskip("linearmodels")
    pytest.importorskip("arch")
    from qfe_infra.economics import empirical_validation, us_macro
    rows, _ = empirical_validation.synthetic_archive()
    model = reference.solve("rbc")
    window = ("2014Q4", "2024Q4")
    def evaluate(data):
        return us_macro.evaluate_rbc(model, data, window=window, train_through="2019Q4", cutoff=CLOCK)
    fit, metrics = evaluate(rows)
    assert fit.card["level"] == 3 and metrics["n"] == 20
    values = [r.value for r in rows if r.revision == "original"][1:]
    assert len(values) == 41
    slope, intercept = np.polyfit(values[:20], values[1:21], 1)
    forecasts = pd.DataFrame(metrics["forecasts"])
    np.testing.assert_allclose(forecasts.ar, slope*np.array(values[20:-1])+intercept)
    assert (pd.to_datetime(forecasts.origin) < pd.to_datetime(forecasts.known)).all()
    assert metrics["paired"]["mean"] == pytest.approx(metrics["mae"]-metrics["ar_mae"])
    changed = [replace(r, value=50.) if r.revision == "revised" or r.period == rows[-1].period else r
               for r in rows]
    updated, altered = evaluate(changed)
    assert updated.digest == fit.digest
    assert [f["mean"] for f in altered["forecasts"]] == forecasts["mean"].tolist()
    assert metrics["mae"] != altered["mae"]
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate(rows[:-2])
