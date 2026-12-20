from datetime import date, datetime

import pytest

from qfe_infra.datasets.calendar import expected_sessions


@pytest.mark.parametrize("exchange", ["XNYS", "XNAS", "ARCX", "XASE"])
def test_holiday_weekend_and_early_close(exchange):
    assert expected_sessions(exchange, date(2024, 7, 3), date(2024, 7, 7)) == {
        date(2024, 7, 3), date(2024, 7, 5)
    }


def test_single_dates():
    for day, open_day in [(date(2024, 7, 3), True), (date(2024, 7, 4), False),
                          (date(2025, 1, 9), False)]:
        assert expected_sessions("XNYS", day, day) == ({day} if open_day else set())


def test_invalid_calendar_inputs():
    day = date(2024, 1, 1)
    with pytest.raises(ValueError, match="Unsupported"):
        expected_sessions("SYNTH", day, day)
    with pytest.raises(ValueError, match="Start date"):
        expected_sessions("XNYS", date(2024, 1, 2), day)
    with pytest.raises(ValueError, match="datetime.date"):
        expected_sessions("XNYS", datetime(2024, 1, 1), day)
