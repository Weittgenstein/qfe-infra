from dataclasses import replace
from datetime import date
from hashlib import sha256
import json

import pytest

from qfe_infra.datasets.macro import (
    Consensus, Observation, TreasuryCurve, event_calendar, fred, vintage,
)

DAY = date(2023, 7, 3)
LATER = "2023-07-10T12:00Z"


def sample():
    return Observation("X", DAY, 3, "percent", "2023-07-03T13:30-04:00", "2023-07-03T17:31Z",
                       LATER, "first", "test")


def test_archived_revisions_and_missing(tmp_path):
    obs = [dict(date=str(DAY), realtime_start=start, realtime_end=end, value=v)
           for start, end, v in [("2023-07-04", "2023-07-07", "4"),
                                 ("2023-07-08", "2023-07-31", "5"),
                                 ("2023-08-01", "2023-08-31", ".")]]
    raw = json.dumps(dict(observations=obs, output_type=1, count=3)).encode()
    params = dict(series_id="X", observation_start=str(DAY), observation_end=str(DAY),
                  realtime_start=str(DAY), realtime_end="2023-08-31")
    meta = dict(sha256=sha256(raw).hexdigest(), provider="fred", params=params,
                ingested_at="2023-09-01T12:00Z")
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    (tmp_path / "response.json").write_bytes(raw)
    rows = fred(tmp_path, "percent")
    assert not vintage(rows, "2023-07-05T03:59Z")
    assert vintage(rows, "2023-07-05T04:00Z")["X", DAY].value == 4
    assert vintage(rows[::-1], LATER)["X", DAY].value == 5
    assert not vintage(rows, LATER, local=True)
    assert vintage(rows, "2023-08-10T00:00Z")["X", DAY].value is None
    assert not vintage(rows, "2023-09-10T12:00Z")


def test_surprise_on_early_close_before_holiday():
    row = sample()
    closes = ["2023-07-03T13:00-04:00", "2023-07-05T16:00-04:00"]
    first = Consensus("X", DAY, "percent", 2, "2023-07-03T09:00-04:00", "poll")
    final = replace(first, recorded="2023-07-03T17:00Z", estimate=2.5)
    assert not event_calendar([row], [first], closes, as_of="2023-07-04T21:00Z")
    result = event_calendar([row], [final, first], closes, as_of=LATER)
    assert result[0]["surprise"] == .5 and result[0]["session_close"].day == 5
    for bad in [row.release, row.available]:
        with pytest.raises(ValueError, match="announcement"):
            event_calendar([row], [replace(first, recorded=bad)], closes, as_of=LATER)
    with pytest.raises(ValueError, match="Exact"):
        event_calendar([replace(row, release=None)], [first], closes, as_of=LATER)


def test_timestamp_and_release_guards():
    row = sample()
    with pytest.raises(ValueError):
        replace(row, available="2023-07-01")
    assert not vintage([replace(row, available="2023-07-01T13:00Z")], "2023-07-03T17:00Z")
    with pytest.raises(ValueError):
        vintage([row, row], LATER)


def test_curve_reconstruction():
    nodes = (replace(sample(), series="DGS10", value=4), replace(sample(), series="DGS2", value=2))
    curve = TreasuryCurve(DAY, LATER, nodes, "semiannual", "ACT/ACT")
    assert [curve.yield_decimal(m) for m in (24, 72, 120)] == pytest.approx([.02, .03, .04])
    with pytest.raises(ValueError):
        curve.yield_decimal(12)
    for wrong in [dict(unit="bp"), dict(value=None), dict(period=date(2023, 7, 2)),
                  dict(available="2024-01-01T00:00Z")]:
        with pytest.raises(ValueError):
            replace(curve, nodes=(nodes[0], replace(nodes[1], **wrong)))


def test_duplicate_old_vintage_rejected_even_after_newer_version():
    row = sample()
    latest = replace(row, available=LATER)
    with pytest.raises(ValueError, match="ambiguous"):
        vintage([row, latest, row], LATER)
