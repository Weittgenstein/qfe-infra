from dataclasses import replace
from datetime import date
from decimal import Decimal, localcontext
import json
from random import Random

import pytest

from examples.futures_inputs import TERMS, check, demo_chain, demo_inputs
from qfe_infra.datasets.calendar import FuturesCalendar
from qfe_infra.datasets.models import DailyBar
from qfe_infra.futures import FuturesChain, FuturesInputs, MarginRequirement, Settlement, variation_margin
from qfe_infra.instruments import InstrumentRegistry


MARCH, JUNE = "IDXMAR24", "IDXJUN24"
DAY = date(2024, 3, 12)
CLOSE = "2024-03-12T21:00Z"


@pytest.fixture
def mark():
    return Settlement(instrument_id=MARCH, kind="daily", day=DAY, price="101.25",
                      published_at="2024-03-12T20:32Z", available_at="2024-03-12T20:35Z",
                      source="fixture", revision="original")


@pytest.fixture
def margin():
    return MarginRequirement(instrument_id=MARCH, effective=DAY, initial="5000", maintenance="4000",
                             published_at="2024-03-10T00:00Z", available_at="2024-03-10T01:00Z",
                             source="fixture", revision="original")


def test_fixture_has_two_disjoint_clearing_histories_and_delayed_correction():
    inputs = demo_inputs()
    before = inputs.settlement(MARCH, DAY, as_of=CLOSE)
    assert before.price == Decimal("101.25")
    assert inputs.settlement(MARCH, DAY, as_of="2024-03-13T13:09:59Z") == before
    assert inputs.settlement(MARCH, DAY, as_of="2024-03-13T13:10Z").price == Decimal("101.50")
    last = date(2024, 3, 14)
    cutoff = "2024-03-18T21:00Z"
    assert inputs.settlement(MARCH, last, as_of=cutoff).price == 102
    assert inputs.settlement(JUNE, last, as_of=cutoff).price == 112
    assert inputs.settlement(MARCH, date(2024, 3, 18), as_of=cutoff).kind == "final"
    assert inputs.settlement(JUNE, date(2024, 6, 24), as_of="2024-06-24T21:00Z").price == 115
    assert inputs.margin(MARCH, date(2024, 3, 13)).initial == 5000
    assert inputs.margin(MARCH, last).initial == 5500
    assert inputs.margin(JUNE, last).maintenance == 4800
    with pytest.raises(ValueError, match="not tradable"):
        inputs.margin(MARCH, date(2024, 3, 15))


def test_late_receipt_cannot_revert_newer_publication_or_change_prefix(mark):
    chain = demo_chain()
    delayed = replace(mark, price=109, published_at="2024-03-12T21:06Z", available_at="2024-03-14T01:00Z")
    newer = replace(mark, price=102, published_at="2024-03-13T13:00Z", revision="newer")
    inputs = FuturesInputs(chain, settlements=[newer, delayed, mark], margins=[])
    original = FuturesInputs(chain, settlements=[mark], margins=[])
    with pytest.raises(ValueError, match="missing settlement"):
        inputs.settlement(MARCH, DAY, as_of="2024-03-12T20:34:59Z")
    for cutoff in (mark.known_at, CLOSE, "2024-03-13T12:59:59Z"):
        assert inputs.settlement(MARCH, DAY, as_of=cutoff) == original.settlement(MARCH, DAY, as_of=cutoff)
    for cutoff in ("2024-03-13T08:00-05:00", "2024-03-14T18:00Z"):
        assert inputs.settlement(MARCH, DAY, as_of=cutoff) == newer


def test_missing_mark_cannot_use_close_previous_mark_or_next_contract(mark):
    chain = demo_chain()
    bar = DailyBar(DAY, 99, 105, 98, 103, 1000)
    with pytest.raises(ValueError, match="Settlement records"):
        FuturesInputs(chain, settlements=[bar], margins=[])
    inputs = FuturesInputs(chain, settlements=[mark], margins=[])
    assert inputs.settlement(MARCH, DAY, as_of=CLOSE).price != bar.close
    for uid, day in ((MARCH, date(2024, 3, 13)), (JUNE, DAY), (MARCH, date(2024, 3, 18))):
        with pytest.raises(ValueError, match="missing settlement"):
            inputs.settlement(uid, day, as_of="2024-03-19T12:00Z")
    for day in (date(2024, 3, 15), date(2024, 3, 19), date(2024, 3, 29)):
        with pytest.raises(ValueError, match="no scheduled settlement"):
            inputs.settlement(MARCH, day, as_of="2024-04-01T12:00Z")


def test_separate_trading_and_clearing_dates_including_final_only_day(mark):
    cal = demo_chain().calendar
    final = date(2024, 3, 18)
    trading = [s for day, s in cal.sessions.items() if day not in (DAY, final)]
    clearing = dict(cal.settlements)
    del clearing[date(2024, 3, 13)]
    cal = FuturesCalendar(cal.venue, cal.calendar, cal.timezone.key, trading, clearing)
    chain = FuturesChain(InstrumentRegistry.read(TERMS), cal, "IDX")
    assert DAY not in cal.sessions and DAY in chain.settlement_days(MARCH)
    assert date(2024, 3, 13) not in chain.settlement_days(MARCH)
    assert chain.settlement_terms(MARCH, final).last_trade == date(2024, 3, 14)
    assert FuturesInputs(chain, settlements=[mark], margins=[]).settlement(MARCH, DAY, as_of=CLOSE) == mark


def test_margin_uses_open_and_effective_date_then_publication(margin):
    chain = demo_chain()
    rows = [
        margin,
        replace(margin, initial=5300, published_at="2024-03-11T22:00Z"),
        replace(margin, initial=5800, published_at="2024-03-11T20:00Z", available_at="2024-03-12T23:00Z"),
        replace(margin, initial=6100, effective=date(2024, 3, 14)),
        replace(margin, initial=8000, published_at="2024-03-13T21:55Z"),
    ]
    inputs = FuturesInputs(chain, settlements=[], margins=reversed(rows))
    with pytest.raises(ValueError, match="missing margin"):
        inputs.margin(MARCH, date(2024, 3, 11))
    with pytest.raises(ValueError, match="missing margin"):
        inputs.margin(JUNE, DAY)
    assert inputs.margin(MARCH, DAY) == margin
    assert inputs.margin(MARCH, date(2024, 3, 13)) == rows[1]
    assert inputs.margin(MARCH, date(2024, 3, 14)) == rows[3]


def test_reject_unknown_keys_wrong_fixing_and_ambiguous_revisions(mark, margin):
    chain = demo_chain()
    for invalid in (replace(mark, kind="final"), replace(mark, published_at="2024-03-12T20:29Z"),
                    replace(mark, instrument_id="IDX"), replace(mark, instrument_id="DEMO"),
                    replace(mark, day=date(2024, 3, 15)), replace(mark, price=120)):
        with pytest.raises(ValueError):
            FuturesInputs(chain, settlements=[mark, invalid], margins=[])
    for invalid in (replace(margin, effective=date(2024, 3, 15)), replace(margin, instrument_id="IDX"),
                    replace(margin, initial=12000)):
        with pytest.raises(ValueError):
            FuturesInputs(chain, settlements=[], margins=[margin, invalid])


def test_reject_invalid_decimal_clock_and_provenance(mark, margin):
    for values in (dict(initial="0"), dict(maintenance=-1), dict(initial=1.0), dict(initial="5000.001"),
                   dict(maintenance=5001), dict(published_at="2024-03-08"), dict(revision=" ")):
        with pytest.raises(ValueError):
            replace(margin, **values)
    for values in (dict(price="NaN"), dict(price=True), dict(price=0), dict(kind="close"),
                   dict(price=100.3), dict(available_at="NaT"), dict(source="")):
        with pytest.raises(ValueError):
            replace(mark, **values)


def test_bad_archive_points_to_row(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"settlements": [], "margins": [{"effective": "yesterday"}]}))
    with pytest.raises(ValueError, match="margins row 1"):
        FuturesInputs.read(demo_chain(), path)


def test_variation_margin_hand_schedule_and_endpoint_identity():
    inputs = demo_inputs()
    for size, amounts in ((2, (12500, -7500, 15000, -2500)), (-3, (-18750, 11250, -22500, 3750))):
        flows = variation_margin(inputs, MARCH, entry_day=DAY, entry_price=100, quantity=size,
                                 cutoffs={date(2024, 3, d): f"2024-03-{d}T21:00Z" for d in (18, 14, 13, 12)})
        assert [f.amount * 100 for f in flows] == list(amounts)
        assert all(f.contract.instrument_id == MARCH for f in flows)
        assert [f.settlement.kind for f in flows] == ["daily"] * 3 + ["final"]
        assert sum(f.amount for f in flows) == size * 7 * Decimal("12.50")  # Seven ticks.
        assert flows[1].basis == Decimal("101.25")
        assert flows[-1].contract.expiry < flows[-1].settlement.day
        assert all(f.settlement.known_at <= f.as_of for f in flows)


def test_variation_freezes_each_cutoff_and_refuses_to_skip_missing_marks(mark):
    chain = demo_chain()
    tomorrow = date(2024, 3, 13)
    next_mark = replace(mark, price=100, day=tomorrow, published_at="2024-03-13T20:35Z")
    correction = replace(mark, price=105, published_at="2024-03-12T20:45Z", available_at="2024-03-13T13:10Z")
    kwargs = dict(entry_day=DAY, entry_price=100, quantity=2)
    cutoffs = {DAY: CLOSE, tomorrow: "2024-03-13T21:00Z"}
    before = FuturesInputs(chain, settlements=[mark, next_mark], margins=[])
    after = FuturesInputs(chain, settlements=[correction, next_mark, mark], margins=[])
    flows = variation_margin(before, MARCH, cutoffs=cutoffs, **kwargs)
    assert variation_margin(after, MARCH, cutoffs=cutoffs, **kwargs) == flows
    assert variation_margin(after, MARCH, cutoffs={DAY: CLOSE}, **kwargs) == flows[:1]
    assert [f.amount for f in flows] == [125, -125]
    later = variation_margin(after, MARCH, cutoffs={**cutoffs, DAY: correction.known_at}, **kwargs)
    assert [f.amount for f in later] == [500, -500]
    missing = FuturesInputs(chain, settlements=[next_mark], margins=[])
    with pytest.raises(ValueError, match="missing settlement"):
        variation_margin(missing, MARCH, cutoffs=cutoffs, **kwargs)
    for invalid in ({}, {tomorrow: CLOSE}, {DAY: CLOSE, date(2024, 3, 14): "2024-03-14T21:00Z"}):
        with pytest.raises(ValueError, match="without gaps"):
            variation_margin(after, MARCH, cutoffs=invalid, **kwargs)
    with pytest.raises(ValueError, match="next scheduled mark"):
        variation_margin(after, MARCH, cutoffs={DAY: "2024-03-13T20:30Z"}, **kwargs)


def test_round_individual_contract_values_before_subtracting_or_scaling(mark):
    terms = replace(demo_chain().contract_on(MARCH, DAY), multiplier=1, tick_size="0.001", lot_size=3)
    chain = FuturesChain(InstrumentRegistry([terms]), demo_chain().calendar, "IDX")
    inputs = FuturesInputs(chain, settlements=[replace(mark, price="1.014")], margins=[])
    with localcontext() as ctx:
        ctx.prec = 3
        for size in (3, -3):
            for entry, cents in (("1.004", size), ("1.005", 0), ("1.015", -size)):
                flow, = variation_margin(inputs, MARCH, entry_day=DAY, entry_price=entry,
                                         quantity=size, cutoffs={DAY: CLOSE})
                assert flow.amount * 100 == cents
    for q in (False, 0, 2, 3.0):
        with pytest.raises(ValueError, match="lot_size"):
            variation_margin(inputs, MARCH, entry_day=DAY, entry_price=1, quantity=q, cutoffs={DAY: CLOSE})
    with pytest.raises(ValueError, match="tick grid"):
        variation_margin(inputs, MARCH, entry_day=DAY, entry_price="1.0001", quantity=3, cutoffs={DAY: CLOSE})


def test_reject_carry_across_changed_multiplier(mark):
    terms = demo_chain().contract_on(MARCH, DAY)
    tomorrow = date(2024, 3, 13)
    changed = replace(terms, effective=tomorrow, multiplier=25)
    chain = FuturesChain(InstrumentRegistry([terms, changed]), demo_chain().calendar, "IDX")
    inputs = FuturesInputs(chain, settlements=[mark], margins=[])
    with pytest.raises(ValueError, match="multiplier change"):
        variation_margin(inputs, MARCH, entry_day=DAY, entry_price=100, quantity=1,
                         cutoffs={DAY: CLOSE, tomorrow: "2024-03-13T21:00Z"})


def test_variation_matches_integer_cent_reference(mark):
    rng = Random(151502)
    base = demo_chain()
    terms = base.contract_on(MARCH, DAY)
    for _ in range(25):
        m = rng.randint(1, 100000)
        contract = replace(terms, multiplier=Decimal(m).scaleb(-2), tick_size="0.001")
        chain = FuturesChain(InstrumentRegistry([contract]), base.calendar, "IDX")
        for _ in range(40):
            start, end = rng.randint(1, 1000000), rng.randint(1, 1000000)
            q = rng.choice([-1, 1]) * rng.randint(1, 100)
            # Prices in thousandths of a point, multiplier in cents per point.
            cents = q * ((m * end + 500) // 1000 - (m * start + 500) // 1000)
            row = replace(mark, price=Decimal(end).scaleb(-3))
            inputs = FuturesInputs(chain, settlements=[row], margins=[])
            flow, = variation_margin(inputs, MARCH, entry_day=DAY, entry_price=Decimal(start).scaleb(-3),
                                     quantity=q, cutoffs={DAY: CLOSE})
            assert flow.amount * 100 == cents


def test_same_day_final_is_a_single_mark(mark):
    terms = replace(demo_chain().contract_on(MARCH, DAY), last_trade=DAY, expiry=DAY, final_settlement=DAY)
    chain = FuturesChain(InstrumentRegistry([terms]), demo_chain().calendar, "IDX")
    with pytest.raises(ValueError, match="settlement kind"):
        FuturesInputs(chain, settlements=[mark], margins=[])
    inputs = FuturesInputs(chain, settlements=[replace(mark, kind="final")], margins=[])
    flow, = variation_margin(inputs, MARCH, entry_day=DAY, entry_price=100, quantity=1, cutoffs={DAY: CLOSE})
    assert flow.amount == Decimal("62.50")


def test_demo_roll_is_separate_from_variation_check():
    result = check()
    assert [s["instrument_id"] for s in result["selections"]] == [MARCH, JUNE]
    schedules = result["variation_margin"]
    assert [s["total"] for s in schedules] == [175, Decimal("-262.50")]
    assert all(s["max_abs_error"] == 0 and s["instrument_id"] == MARCH for s in schedules)
