from datetime import date

from qfe_infra.datasets.quality import session_report


def test_shared_gap_and_unexpected_day_do_not_cancel():
    rows = [(date(2024, 1, d),) for d in (8, 10, 13)]
    report = session_report({"AAA": rows, "BBB": rows, "EMPTY": []}, exchange="XNAS",
                            start=date(2024, 1, 8), end=date(2024, 1, 13))
    assert report["status"] == "WARNING"
    for ticker in ("AAA", "BBB"):
        assert report["symbols"][ticker] == {
            "expected": 5, "actual": 3, "missing": ["2024-01-09", "2024-01-11", "2024-01-12"],
            "unexpected": ["2024-01-13"], "coverage": 0.4, "status": "WARNING",
        }
    assert report["symbols"]["EMPTY"]["coverage"] == 0


def test_no_expected_sessions():
    day = date(2024, 1, 13)
    for rows, status in [([], "PASS"), ([(day,)], "WARNING")]:
        report = session_report({"AAA": rows}, exchange="XNYS", start=day, end=day)
        assert report["status"] == status
        assert report["symbols"]["AAA"]["coverage"] is None
