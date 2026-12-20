"""Synthetic prices with a fixed, public corporate action schedule."""

import json
from datetime import date
from hashlib import sha256

import pytest

from examples.verify_aapl import Backtest, reconcile
from qfe_infra.datasets.calendar import expected_sessions


def sample(tmp_path, dividend_day=7, *, entry="200.25", final="54.50"):
    rows = ["datetime,open,high,low,close,volume,div_cash,split_factor"]
    for day in sorted(expected_sessions("XNAS", date(2020, 8, 3), date(2020, 8, 31))):
        opening = {4: entry, 31: "50"}.get(day.day, "200")
        close = final if day.day == 31 else "201"
        low, high = sorted((opening, close), key=float)
        cash = "0.82" if day.day == dividend_day else "0"
        factor = 4 if day.day == 31 else 1
        rows.append(f"{day}T00:00:00Z,{opening},{high},{low},{close},10,{cash},{factor}")
    path = tmp_path / "AAPL.csv"
    path.write_text("\n".join(rows))
    manifest = dict(format_version=2, exchange="XNAS", price_basis="raw", currency="USD",
                    vendor="TEST", files={"AAPL.csv": {"sha256": sha256(path.read_bytes()).hexdigest()}})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("entry,final,expected", [
    ("200.25", "54.50", "101855.70"),
    ("207.13", "47.67", "98435.70"),
])
def test_reconcile_from_open_and_final_close(tmp_path, entry, final, expected):
    sample(tmp_path, entry=entry, final=final)
    output = reconcile(tmp_path, tmp_path / "results")
    report = json.loads((output / "reconciliation.json").read_text())
    assert report["status"] == "PASS" and report["sessions"] == 21
    assert report["expected_final_equity"] == expected
    assert report["actual_final_equity"] == pytest.approx(float(expected), rel=0, abs=1e-7)


def test_reject_modified_file(tmp_path):
    path = sample(tmp_path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        reconcile(tmp_path, tmp_path / "results")


@pytest.mark.parametrize("metric,message", [
    ("final_equity", "Final equity mismatch"),
    ("total_return", "Cumulative return mismatch"),
])
def test_reject_incorrect_summary_with_valid_daily_balances(tmp_path, monkeypatch, metric, message):
    sample(tmp_path)
    simulate = Backtest.simulate_trading

    def misreport(backtest):
        result = simulate(backtest)
        result.metrics[metric] += 0.01
        return result

    monkeypatch.setattr(Backtest, "simulate_trading", misreport)
    with pytest.raises(ValueError, match=message):
        reconcile(tmp_path, tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_wrong_dividend_date_even_if_final_equity_matches(tmp_path):
    sample(tmp_path, dividend_day=10)
    with pytest.raises(ValueError, match="unexpected event"):
        reconcile(tmp_path, tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_verification_failure_is_redacted_and_has_stage(monkeypatch, tmp_path):
    from examples import verify_tiingo

    monkeypatch.setenv("QUANT_TEST_DB_NAME", "private_db")
    monkeypatch.setattr("sys.argv", ["verify", "--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        verify_tiingo.main()
    raw = next(tmp_path.glob("*/verification.json")).read_text()
    assert "private_db" not in raw
    assert json.loads(raw)["stage"] == "database"
