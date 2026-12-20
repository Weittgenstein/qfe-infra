from datetime import date, timedelta, timezone
from decimal import localcontext
from hashlib import sha256
import json

import pytest

pytest.importorskip("pydantic")

from qfe_infra.paper.contract import Frame
from qfe_infra.paper.feed import (
    MAX_LINE_BYTES, Delivery, admit, freshness, historical_stream, read_stream,
    synthetic_stream, utc_now,
)


def status(history, event, *, age=1, now=None):
    return admit(history, event, as_of=event.received_at if now is None else now,
                 max_age_seconds=age)


def test_synthetic_replay_recovers_contiguous_prefix(tmp_path):
    source = tuple(synthetic_stream())
    assert len(source) == 44
    with localcontext(prec=2):
        assert source[:4] == tuple(synthetic_stream(periods=2))
    assert source[0].frame.prices != next(synthetic_stream(seed=99)).frame.prices
    path = tmp_path / "stream.jsonl"
    path.write_text("".join(x.model_dump_json()+"\n" for x in source), encoding="utf-8")
    history = tuple(x.frame for x in source[:3])
    assert status(history, source[4]) == "gap"
    for idx, event in enumerate(read_stream(path), 1):
        assert event == source[idx-1]
        if idx <= 3:
            assert status(history, event, now=source[2].received_at) == "duplicate"
        else:
            assert status(history, event) == "accepted"
            history += (event.frame,)
        assert event.frame.seq == idx
        assert event.frame.kind == ("open" if idx % 2 else "close")
    assert history == tuple(x.frame for x in source)


def test_synthetic_only_reads_close_after_open(monkeypatch):
    from qfe_infra.accounts import sleeves

    class Pending:
        day = date(2026, 4, 1)
        opens = {"Z": "27.95", "A": "1.00"}
        capacity = {"Z": 5}

        @property
        def closes(self):
            raise RuntimeError("close unavailable")

    monkeypatch.setattr(sleeves, "synthetic", lambda **kwargs: iter([Pending()]))
    stream = synthetic_stream()
    first = next(stream)
    assert first.frame.prices == (("A", 100), ("Z", 2795))
    assert first.frame.capacity == (("Z", 5),)
    with pytest.raises(RuntimeError, match="close unavailable"):
        next(stream)


def test_freshness_is_published_age_and_receipt_is_a_separate_bound():
    assert utc_now().tzinfo == timezone.utc
    opening = next(synthetic_stream())
    t = opening.frame.at
    step = timedelta(microseconds=1)
    assert not freshness(opening.frame, as_of=t-step, max_age_seconds=1)
    assert status((), opening, now=t) == "future"
    assert status((), opening, now=t-step) == "future"
    assert status((), opening, now=opening.received_at) == "accepted"
    assert status((), opening, now=opening.received_at+step) == "stale"
    late = Delivery(frame=opening.frame, received_at=t+timedelta(seconds=2))
    assert status((), late) == "stale"
    assert status((opening.frame,), late) == "duplicate"
    assert status((opening.frame,), late, now=t) == "future"
    assert not freshness(opening.frame, as_of=late.received_at, max_age_seconds=1)
    other_zone = late.received_at.astimezone(timezone(timedelta(hours=-4)))
    assert Delivery(frame=opening.frame, received_at=other_zone).received_at.tzinfo == timezone.utc
    assert status((), late, now=other_zone, age=2) == "accepted"
    with pytest.raises(ValueError, match="precedes"):
        Delivery(frame=opening.frame, received_at=t-step)
    with pytest.raises(ValueError):
        Delivery(frame=opening.frame, received_at=t.replace(tzinfo=None))
    assert status((), opening, now=t.replace(tzinfo=None)) == "invalid"
    for age in (True, 0, -1, 1.2):
        assert status((), opening, age=age) == "invalid"
        with pytest.raises(ValueError):
            freshness(opening.frame, as_of=t, max_age_seconds=age)


def test_no_corrections_or_bad_boundaries():
    opening, close, following, _ = synthetic_stream(periods=2)
    first, second = opening.frame, close.frame

    def changed(event, **updates):
        frame = Frame.model_validate(event.frame.model_dump() | updates)
        return Delivery(frame=frame, received_at=frame.at)

    assert status((), close) == "gap"
    assert status((), changed(opening, kind="close")) == "invalid"
    assert status((first,), changed(opening, capacity=(("A", 0),))) == "conflict"
    assert status((first, second), changed(opening, prices=(("A", 5),)),
                  now=close.received_at) == "conflict"
    assert status((first,), changed(close, kind="open")) == "invalid"
    assert status((first,), changed(close, at=first.at)) == "invalid"
    assert status((first,), changed(close, at=first.at-timedelta(seconds=5))) == "invalid"
    assert status((first,), changed(close, at=following.frame.at)) == "invalid"
    assert status((first,), changed(close, prices=(("B", 5),))) == "invalid"
    assert status((first, second), changed(following, at=second.at+timedelta(seconds=1))) == "invalid"
    assert status((first, second), changed(following, prices=(("X", 5),))) == "invalid"
    assert status((second,), following) == "invalid"
    assert status((first,), close) == "accepted"


def test_admission_revalidates_copied_messages():
    event = next(synthetic_stream())
    malformed = event.frame.model_copy(update={"seq": True})
    assert status((), event.model_copy(update={"frame": malformed})) == "invalid"
    assert status((), event.model_copy(update={"received_at": event.frame.at-timedelta(days=1)})) == "invalid"
    assert admit((), event.model_dump(), as_of=event.received_at, max_age_seconds=1) == "invalid"


def test_jsonl_rejects_bad_rows_only_when_consumed_and_redacts_contents(tmp_path):
    item = next(synthetic_stream())
    line = item.model_dump_json().encode()
    path = tmp_path / "stream.jsonl"
    for bad_row in (
        b'', b'\xff', b'[]', b'null', b'private data', b'{}',
        line.replace(b'"seq":1', b'"seq":1,"seq":1'),
        line.replace(b'"seq":1', b'"seq":1,"extra":"private data"'),
        line.replace(b'"seq":1', b'"seq":true'),
        line.replace(b'14:30:01Z', b'14:30:01'),
        line.replace(b'14:30:01Z', b'14:30:01.0000001Z'),
        line.replace(b'2022-01-03T14:30:00Z', b'1691999999'),
        line.replace(b'14:30:01Z', b'14:29:59Z'),
        line+b' '*(MAX_LINE_BYTES-len(line)),
    ):
        path.write_bytes(line+b'\n'+bad_row+b'\n')
        stream = read_stream(path)
        assert next(stream) == item
        with pytest.raises(ValueError, match="^(Invalid|Oversized) delivery at line 2$"):
            next(stream)
        assert next(stream, None) is None
    path.write_bytes(line.ljust(MAX_LINE_BYTES-1)+b'\n'+line)
    assert list(read_stream(path)) == [item, item]


def fixture_stream(path, *, close="16.15", dividend="0", split="1", actions=True,
                   start="2023-11-22", end="2023-11-24", missing=False):
    pytest.importorskip("exchange_calendars")
    rows = [
        "datetime,open,high,low,close,volume,div_cash,split_factor",
        "2023-11-22,15.84,17,14,15.90,1200,0,1",
        f"2023-11-24,16,17,15,{close},900,{dividend},{split}",
    ]
    if missing:
        rows.pop()
    if not actions:
        rows = [row.rsplit(",", 2)[0] for row in rows]
    data = "\n".join(rows).encode()
    (path / "XYZ.csv").write_bytes(data)
    info = dict(format_version=2 if actions else 1, price_basis="raw", currency="USD",
                exchange="XNAS", vendor="fixture", requested_start="2023-11-22",
                requested_end="2023-11-24",
                files={"XYZ.csv": {"sha256": sha256(data).hexdigest(), "rows": len(rows)-1}})
    (path / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
    return historical_stream(path, start=start, end=end)


def test_snapshot_observes_early_close_and_holiday(tmp_path):
    events = list(fixture_stream(tmp_path))
    assert [x.frame.at.strftime("%d %H:%M %Z") for x in events] == [
        "22 14:30 UTC", "22 21:00 UTC", "24 14:30 UTC", "24 18:00 UTC"]
    assert [dict(x.frame.prices)["XYZ"] for x in events] == [1584, 1590, 1600, 1615]
    prefix = ()
    for x in events:
        assert not x.frame.capacity and status(prefix, x) == "accepted"
        prefix += (x.frame,)
    stream = fixture_stream(tmp_path, close="16.151")
    assert [next(stream) for _ in range(3)] == events[:3]
    with pytest.raises(ValueError, match="whole cents"):
        next(stream)


def test_snapshot_stops_on_missing_values_actions_or_bad_windows(tmp_path):
    for args in ({"dividend": "0.25"}, {"split": "2"}, {"missing": True}):
        stream = fixture_stream(tmp_path, **args)
        assert next(stream).frame.seq == 1
        assert next(stream).frame.seq == 2
        with pytest.raises(ValueError):
            next(stream)
    with pytest.raises(ValueError, match="explicit corporate action"):
        next(fixture_stream(tmp_path, actions=False))
    with pytest.raises(ValueError, match="inclusive window"):
        next(fixture_stream(tmp_path, end="2023-11-23"))
