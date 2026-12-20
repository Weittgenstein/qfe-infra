from datetime import datetime, timedelta, timezone
from decimal import Decimal, Inexact, Rounded, localcontext
from fractions import Fraction
from hashlib import sha256
import json

import pytest

pytest.importorskip("pydantic")

from qfe_infra.paper.feed import MAX_LINE_BYTES
from qfe_infra.paper.market import Action, CENT, Tick, USD, dollars, read_ticks, ticks, units


def test_signed_usd_never_rounds_even_with_a_small_decimal_context():
    assert USD == 10**12 and CENT == 10**10
    with localcontext(prec=1, Emax=1, Emin=-1) as ctx:
        ctx.traps[Inexact] = ctx.traps[Rounded] = True
        for text in ("-99999999999999999999.123456789012", "-0.000000000001", "-1.2e-6",
                     "0.0000000000000", "+1.0012345678900", "0", "1000000000000000000000"):
            amount = units(text)
            assert type(amount) is int and amount == Fraction(text)*10**12
            assert dollars(amount) == Decimal(text)
            assert units(dollars(amount)) == amount
        assert units(-100) == -100*USD
        assert dollars(101*CENT) == Decimal("1.01")
        assert dollars(units(".003125")*127) == Decimal("0.396875")
        assert dollars(10**40+1) == Decimal("10000000000000000000000000000.000000000001")


def test_invalid_amounts_are_not_coerced_or_rounded():
    for bad in (True, None, 0.1, float("inf"), "12_345", "1e999999999", " -1", "0.0000000000001",
                Decimal("-23.9999999999999"), Decimal("NaN"), "-Infinity", Decimal("sNaN")):
        with pytest.raises(ValueError):
            units(bad)
    for bad in (False, 1., Decimal("1"), "1", None):
        with pytest.raises(ValueError):
            dollars(bad)


def opening(**extra):
    t = datetime(2024, 6, 3, 9, 30, tzinfo=timezone(timedelta(hours=-4)))
    params = dict(seq=1, kind="open", at=t, received_at=t+timedelta(seconds=1))
    return Tick(**(params | extra))


def test_ticks_are_immutable_and_differentiate_no_quote_suspension_and_exit():
    tick = opening(prices=(("A", units("99999999999999999999.123456789012")),),
                   actions=(Action(symbol="B", dividend=1, numerator=1, denominator=8),),
                   suspended=("A",), exits=(("C", None), ("D", 0)), capacity=(("A", 0),))
    assert tick.at.hour == 13 and tick.at.tzinfo == tick.received_at.tzinfo == timezone.utc
    assert tick.day == tick.at.date()
    assert Tick.model_validate_json(tick.model_dump_json()) == tick
    assert opening().prices == () and opening().members is None
    assert opening(members=()).members == ()
    assert opening(members=("A", "B")).members == ("A", "B")
    assert opening(kind="close", members=()).members == ()
    with pytest.raises(ValueError):
        tick.seq = 2
    with pytest.raises(ValueError):
        tick.actions[0].dividend = 2
    with pytest.raises(ValueError):
        Tick.model_validate(tick.model_copy(update={"seq": True}))


def test_only_well_formed_nonempty_corporate_actions():
    for changes in ({"symbol": "bad"}, {"dividend": True}, {"dividend": -1},
                    {"dividend": 0}, {"numerator": 0}, {"numerator": 1.5},
                    {"denominator": False}, {"denominator": -1},
                    {"numerator": 4, "denominator": 2}, {"unknown": 3}):
        with pytest.raises(ValueError):
            Action(**({"symbol": "A", "dividend": 1} | changes))


def test_rejects_invalid_clocks_symbols_and_conflicting_instructions():
    dividend = Action(symbol="A", dividend=1)
    for changes in (
        {"seq": 0}, {"at": opening().at.replace(tzinfo=None)},
        {"received_at": opening().at-timedelta(microseconds=1)},
        {"suspended": ("A", "A")}, {"suspended": ("bad",)},
        {"prices": (("A", False),)}, {"prices": (("A", 0),)}, {"prices": (("A", 1), ("A", 2))},
        {"prices": (("B", 1), ("A", 1))}, {"prices": (("a", 1),)}, {"prices": (("A", 10**32),)},
        {"actions": (dividend, dividend)}, {"actions": (dividend.model_copy(update={"dividend": -1}),)},
        {"exits": (("C", -1),)}, {"exits": (("C", False),)}, {"exits": (("C", 1), ("C", 1))},
        {"exits": (("A", None),), "prices": (("A", 1),)},
        {"exits": (("A", None),), "actions": (dividend,)},
        {"exits": (("A", 0),), "suspended": ("A",)},
        {"members": ("B", "A")}, {"kind": "close", "members": ("A", "A")},
        {"kind": "close", "actions": (dividend,)}, {"kind": "close", "exits": (("A", None),)},
        {"capacity": (("A", 1),)}, {"capacity": (("A", 1),), "prices": (("A", 1),), "suspended": ("A",)},
        {"capacity": (("A", 1),), "prices": (("A", 1),), "kind": "close"},
    ):
        with pytest.raises(ValueError):
            opening(**changes)


def test_read_ticks_is_lazy_and_rejects_duplicate_keys_and_ambiguous_times(tmp_path):
    tick = opening(actions=(Action(symbol="A", dividend=1),))
    raw = tick.model_dump_json().encode()
    path = tmp_path/"events.jsonl"
    for row in (b"", b"private", b"\xff", b"[]", b"null", b" "*MAX_LINE_BYTES,
                raw.replace(b'"dividend":1', b'"dividend":1,"dividend":2'),
                raw.replace(b'"seq":1', b'"seq":1,"extra":"private"'),
                raw.replace(b"13:30:00Z", b"13:30:00.1234567Z"),
                raw.replace(b'13:30:01Z', b'13:30:01'),
                raw.replace(b'"2024-06-03T13:30:01Z"', b'1717421401')):
        path.write_bytes(raw+b"\n"+row+b"\n")
        stream = read_ticks(path)
        assert next(stream) == tick
        with pytest.raises(ValueError, match="^(Invalid|Oversized) tick at line 2$"):
            next(stream)
    path.write_bytes(raw+b"\n"+raw)
    assert list(read_ticks(path)) == [tick, tick]


FIRST = "2023-11-22T00:00:00Z,123456789.123456789012,123456790,99,105.99995,900,0,1"
LAST = "2023-11-24,16.4321,17,15,16.925,0,0.000000000013,1.5"


def snapshot(root, source, **updates):
    pytest.importorskip("exchange_calendars")
    files = {}
    for symbol, rows in source.items():
        header = "datetime,open,high,low,close,volume,div_cash,split_factor"
        raw = ("\n".join([header, *rows])+"\n").encode()
        path = root/f"{symbol}.csv"
        path.write_bytes(raw)
        files[path.name] = dict(sha256=sha256(raw).hexdigest(), rows=len(rows))
    manifest = dict(format_version=2, price_basis="raw", currency="USD", exchange="XNAS",
                    vendor="fixture", requested_start="2023-11-22", requested_end="2023-11-24",
                    files=files)
    (root/"manifest.json").write_text(json.dumps(manifest | updates))
    return root


def test_snapshot_exact_quotes_and_actions_with_complete_calendar(tmp_path):
    path = snapshot(tmp_path, {"Z": [LAST], "A.A": [FIRST, LAST], "A": [LAST, FIRST]})
    with localcontext(prec=2):
        first, close, second, last = ticks(path)
    assert [event.seq for event in (first, close, second, last)] == [1, 2, 3, 4]
    assert first.prices == (("A", 123456789123456789012), ("A.A", 123456789123456789012))
    assert not (first.actions or first.capacity or first.suspended or first.exits)
    assert dict(close.prices)["A"] == units("105.99995")
    assert second.actions == tuple(Action(symbol=s, dividend=13, numerator=3, denominator=2)
                                   for s in ("A", "A.A", "Z"))
    assert second.at.isoformat() == "2023-11-24T14:30:00+00:00"
    assert last.at.isoformat() == "2023-11-24T18:00:00+00:00"
    assert last.received_at-last.at == timedelta(seconds=1)
    assert not last.actions and not second.capacity
    assert tuple(ticks(path, "2023-11-24")) == (second.model_copy(update={"seq": 1}),
                                               last.model_copy(update={"seq": 2}))
    assert tuple(ticks(path, end="2023-11-22")) == (first, close)
    with pytest.raises(ValueError):
        next(ticks(path, start="2023-11-23"))


def test_future_bars_and_same_day_close_and_volume_do_not_change_open(tmp_path):
    before = list(ticks(snapshot(tmp_path, {"A": [FIRST, LAST]})))
    revised = FIRST.replace("105.99995,900", "104.00003,0")
    after = list(ticks(snapshot(tmp_path, {"A": [revised]})))
    assert before[0] == after[0] and before[1].prices != after[1].prices
    assert before[2].actions
    assert [t.prices for t in after[2:]] == [(), ()]
    for tick in after[2:]:
        assert not (tick.suspended or tick.exits or tick.actions or tick.capacity)
        assert tick.members is None


def test_snapshot_rejects_tampering_missing_action_schema_and_invalid_bars(tmp_path):
    path = snapshot(tmp_path, {"A": [FIRST]})
    (path/"A.csv").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        next(ticks(path))
    for fields in ({"format_version": 1}, {"currency": "EUR"}, {"price_basis": "adjusted"},
                   {"files": {"../A.csv": {}}}):
        with pytest.raises(ValueError):
            next(ticks(snapshot(tmp_path, {"A": [FIRST]}, **fields)))
    for rows in ([FIRST, FIRST], [FIRST.replace("2023-11-22", "2023-11-23")],
                 [LAST.replace("16.4321", "16.4321000000001")], [LAST.replace("1.5", "0")],
                 [LAST.replace("16.925", "17.000000000001")], [LAST.rsplit(",", 1)[0]]):
        with pytest.raises(ValueError):
            next(ticks(snapshot(tmp_path, {"A": rows})))
