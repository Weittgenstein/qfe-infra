from dataclasses import replace
from datetime import date

import pytest

from examples.futures_inputs import TERMS, demo_calendar, demo_chain
from qfe_infra.datasets.calendar import FuturesCalendar, TradingSession
from qfe_infra.futures import FuturesChain
from qfe_infra.instruments import InstrumentRegistry


MARCH, JUNE = "IDXMAR24", "IDXJUN24"


@pytest.fixture
def march():
    return InstrumentRegistry.read(TERMS).as_of(MARCH, "2024-03-08")


def test_overnight_session_dst_short_close_and_holiday():
    calendar = demo_calendar()
    assert calendar.session_at("2024-03-07T23:00Z").day == date(2024, 3, 8)
    assert calendar.session_at("2024-03-10T22:00Z").day == date(2024, 3, 11)
    assert calendar.session_at("2024-03-11T01:00+03:00").day == date(2024, 3, 11)
    assert calendar.session_at("2024-03-28T16:59:59.999999Z").day == date(2024, 3, 28)
    assert calendar.session_at("2024-03-31T17:00-05:00").day == date(2024, 4, 1)
    for stamp in ("2024-03-07T22:59Z", "2024-03-10T21:59Z", "2024-03-11T21:00Z",
                  "2024-03-28T17:00Z", "2024-03-28T22:00Z", "2024-03-29T12:00Z",
                  "2024-03-31T21:59Z", "2024-06-25T01:00Z"):
        with pytest.raises(ValueError, match="outside trading"):
            calendar.session_at(stamp)
    with pytest.raises(ValueError, match="timezone"):
        calendar.session_at("2024-03-08")
    with pytest.raises(ValueError, match="no trading session"):
        calendar.session(date(2024, 3, 29))


def test_calendar_rejects_ambiguous_or_mislabeled_hours():
    day = date(2024, 3, 8)
    session = TradingSession(day, "2024-03-07T23:00Z", "2024-03-08T22:00Z")

    def calendar(*sessions, mark="2024-03-08T21:30Z"):
        return FuturesCalendar("XCME", "INDEX_FUT", "America/Chicago", sessions, {day: mark})

    with pytest.raises(ValueError, match="open before close"):
        replace(session, closes_at=session.opens_at)
    with pytest.raises(ValueError, match="overlapping"):
        calendar(session, session)
    with pytest.raises(ValueError, match="overlapping"):
        calendar(session, TradingSession(date(2024, 3, 11), "2024-03-08T21:59Z", "2024-03-11T21:00Z"))
    with pytest.raises(ValueError, match="closing date"):
        calendar(replace(session, day=date(2024, 3, 7)))
    with pytest.raises(ValueError, match="settlement date"):
        calendar(session, mark="2024-03-08T00:00Z")


def test_roll_by_venue_sessions_and_explicit_lifecycle(march):
    chain = demo_chain()
    assert march.last_trade < march.expiry < march.final_settlement
    assert [r.instrument_id for r in chain.contracts_on(march.last_trade)] == [MARCH, JUNE]
    assert chain.front("2024-03-13T22:00Z") == march
    assert chain.front("2024-03-13T22:00Z", roll_sessions=1).instrument_id == JUNE
    assert chain.front("2024-03-14T22:00Z").instrument_id == JUNE
    assert chain.front("2024-03-18T12:00Z").instrument_id == JUNE
    # June 19 is closed. The penultimate session is the shortened June 18.
    assert chain.front("2024-06-18T16:00Z", roll_sessions=1).instrument_id == JUNE
    with pytest.raises(ValueError, match="no eligible"):
        chain.front("2024-06-18T16:00Z", roll_sessions=2)
    with pytest.raises(ValueError, match="no eligible"):
        chain.front("2024-06-21T14:00Z")
    with pytest.raises(ValueError, match="roll_sessions"):
        chain.front("2024-03-12T16:00Z", roll_sessions=True)


def test_preopen_information_set_survives_same_date_revisions(march):
    rows = [
        march,
        replace(march, revision="late", published_at="2024-03-10T19:00Z",
                available_at="2024-03-11T06:00Z"),
        replace(march, revision="visible", published_at="2024-03-10T21:59Z"),
        replace(march, revision="at open", published_at="2024-03-10T22:00Z"),
        replace(march, revision="after", published_at="2024-03-10T22:30Z"),
        replace(march, revision="new", effective=date(2024, 3, 13)),
    ]
    registry = InstrumentRegistry(reversed(rows))
    chain = FuturesChain(registry, demo_calendar(), "IDX")
    assert registry.as_of(MARCH, "2024-03-11").revision == "after"
    assert chain.front("2024-03-11T15:00Z").revision == "visible"
    assert chain.front("2024-03-12T15:00Z").revision == "after"
    assert chain.front("2024-03-13T15:00Z").revision == "new"
    for day, session in chain.calendar.sessions.items():
        visible = [r for r in rows if r.effective <= day <= r.last_trade
                   and r.available_at < session.opens_at and r.published_at < session.opens_at]
        assert chain.contracts_on(day) == tuple(sorted(
            visible, key=lambda r: (r.effective, r.published_at))[-1:])


def test_chain_rejects_invalid_or_ambiguous_terms(march):
    for change in (dict(last_trade=None), dict(product=None), dict(last_trade=date(2024, 3, 18)),
                   dict(final_settlement=date(2024, 3, 14)), dict(asset_type="equity", multiplier=1, expiry=None)):
        with pytest.raises(ValueError):
            replace(march, **change)
    with pytest.raises(ValueError, match="lifecycle"):
        InstrumentRegistry([march, replace(march, last_trade=march.expiry, published_at="2024-03-11T12:00Z")])
    for change in (dict(venue="OTHER"), dict(calendar="OTHER"), dict(settlement_currency="EUR"),
                   dict(final_settlement=date(2024, 3, 17)), dict(last_trade=date(2024, 3, 10))):
        with pytest.raises(ValueError, match="calendar"):
            FuturesChain(InstrumentRegistry([replace(march, **change)]), demo_calendar(), "IDX")
    with pytest.raises(ValueError, match="ambiguous expiry"):
        FuturesChain(InstrumentRegistry([march, replace(march, instrument_id="ALIAS")]), demo_calendar(), "IDX")
