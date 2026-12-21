"""Changing economics or a GDP calendar invalidates the earlier answer."""
from dataclasses import replace
import shutil

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics import reference
from qfe_infra.economics.julia_bridge import DEPOT


def test_reject_bad_control_and_transition_before_starting_julia():
    info = reference.specification("aiyagari")
    assert info["beta"]["meaning"] == "discount factor"
    p = reference.calibrate("aiyagari")
    for overrides in ({"transition": [[.7, .3], [.5, .5]]}, {"bracket": [6., 6.]},
                      {"tol": .1}, {"beta": True}, {"alpha": 1}):
        with pytest.raises(ValueError):
            reference.solve("aiyagari", dict(p, **overrides), available_at="2024-04-01T00:00Z",
                            julia="should-not-start")


julia = pytest.mark.skipif(not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir(),
                           reason="CE1 Julia environment required")


@julia
def test_recompute_custom_steady_state(tmp_path):
    pytest.importorskip("scipy")
    p = dict(reference.calibrate("aiyagari"), beta=.961)
    clock = "2024-04-01T00:00Z"
    usage = {}
    solved = reference.solve("aiyagari", p, available_at=clock, source="sensitivity", resources=usage)
    assert usage["peak_rss_bytes"] > 0 and usage["subprocess_seconds"] > 0
    assert solved.card["level"] == 3 and solved.card["changed"] == ["beta"]
    path = tmp_path/"model.json"
    digest = solved.save(path)
    restored = reference.load(path, as_of=clock, parameters=p, digest=digest)
    row = restored.solution[-1]
    law = np.array(row["rows"])[:, -1].reshape(-1, 2)
    assert p["grids"][-1]["assets"] @ law.sum(axis=1) == pytest.approx(row["k"], abs=1e-6)
    with pytest.raises(ValueError, match="Stale"):
        reference.load(path, as_of=clock, parameters=reference.calibrate("aiyagari"))


@julia
def test_another_calendar_and_coefficient(tmp_path):
    pytest.importorskip("linearmodels")
    pytest.importorskip("arch")
    from qfe_infra.economics import empirical_validation, reference_gdp as gdp
    rows, _ = empirical_validation.synthetic_archive()
    # Shift even the release clocks and deliberately use a familiar vendor label.
    def shift(t):
        return None if t is None else t + pd.DateOffset(years=10)
    rows = [replace(row, source="FRED:project", period=shift(pd.Timestamp(row.period)).date(),
                    release=shift(row.release), available=shift(row.available), ingested=shift(row.ingested),
                    valid_until=shift(row.valid_until)) for row in rows]
    p = dict(reference.calibrate("rbc"), alpha=.34)
    s = reference.solve("rbc", p, available_at=rows[0].known)
    with pytest.raises(ValueError, match="window"):
        gdp.estimate(s, rows, as_of=rows[32].known)
    model = gdp.estimate(s, rows, as_of=rows[32].known, window=("2024Q4", "2030Q4"))
    assert model.card["level"] == 3 and model.card["observations"] == 16
    path = tmp_path/"gdp.json"
    model.save(path)
    f = reference.load(path, as_of=rows[32].known)
    cov = f.diagnostics["covariance"]["flat"]
    assert min(np.linalg.eigvalsh(cov)) > 0
    a = gdp.forecast(f, rows, as_of=rows[32].known)
    assert a["target"] == "2028Q4"
    assert a == gdp.forecast(f, rows[2:33], as_of=rows[32].known)
    with pytest.raises(ValueError, match="prefix"):
        gdp.forecast(f, [replace(rows[2], value=-2.), *rows[3:]], as_of=rows[32].known)
