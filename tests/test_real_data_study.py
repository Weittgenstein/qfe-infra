from datetime import date
import json

import pytest

from examples.real_data_study import study
from qfe_infra.datasets.calendar import expected_sessions
from qfe_infra.datasets.export import export_snapshot


class Fixture:
    def query(self, **scope):
        days = sorted(expected_sessions(scope["exchange"], scope["start"], scope["end"]))
        return {"ID": [(day, 10, 10, 10, 10, 100, "test", "America/New_York", "USD", None, None)
                       for day in days if day.day != 12]}


def test_study_measures_real_and_replicated_rows_separately(tmp_path):
    snap = export_snapshot(Fixture(), tmp_path, vendor="SYNTH", exchange="XNAS", tickers=["ID"],
                           start=date(2023, 1, 3), end=date(2023, 3, 31), include_actions=True)
    report = json.loads(study(snap, tmp_path, 3).read_text())
    base, scale = report["study"], report["scale"]
    assert base["vendor"] == "SYNTH" and base["missing_bars"]["ID"] > 0
    assert base["max_equity_error"] < 1e-8 and base["stale_sessions"] > 0
    assert scale["rows"] == 3 * base["rows"] and scale["peak_traced_bytes"] > 0
    with pytest.raises(ValueError, match="copies"):
        study(snap, tmp_path, 0)
