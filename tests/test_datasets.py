from datetime import date, datetime
from decimal import Decimal
import json

import pytest

from qfe_infra import Backtest, BacktestConfig
from qfe_infra.datasets import DatabaseConfig, DailyBar
from qfe_infra.datasets.__main__ import demo_bars
from qfe_infra.datasets.export import export_snapshot
from qfe_infra.datasets.models import identifier, validate_bars


def test_config_uses_explicit_environment(monkeypatch):
    for name in ("HOST", "PORT", "NAME", "USER", "PASSWORD"):
        monkeypatch.delenv("QUANT_DB_" + name, raising=False)
    assert DatabaseConfig.from_env().host == "127.0.0.1"
    monkeypatch.setenv("QUANT_DB_PASSWORD", "test-secret")
    assert "test-secret" not in repr(DatabaseConfig.from_env())
    monkeypatch.setenv("QUANT_DB_PORT", "0")
    with pytest.raises(ValueError):
        DatabaseConfig.from_env()


@pytest.mark.parametrize("value", [float("nan"), 1.2, "NaN", "Infinity", "-1", "0", "0.0000000000001"])
def test_invalid_prices(value):
    with pytest.raises(ValueError):
        DailyBar(date(2024, 1, 2), value, 105, 99, 101, 100)


def test_exact_prices_and_dates():
    bar = DailyBar(date(2024, 1, 2), "100.123456789012", 105, 99, 101, 100)
    assert bar.open == Decimal("100.123456789012")
    with pytest.raises(ValueError):
        DailyBar(datetime(2024, 1, 2), 100, 105, 99, 101, 100)


@pytest.mark.parametrize("volume", [-1, True, 1.5, 2**63])
def test_volume_validation(volume):
    with pytest.raises(ValueError):
        DailyBar(date(2024, 1, 2), 100, 105, 99, 101, volume)


def test_bounds_empty_and_duplicate_dates():
    with pytest.raises(ValueError):
        DailyBar(date(2024, 1, 2), 100, 99, 98, 101, 100)
    with pytest.raises(ValueError):
        validate_bars([])
    with pytest.raises(ValueError):
        validate_bars([demo_bars()[0]] * 2)
    assert validate_bars(reversed(demo_bars())) == demo_bars()


@pytest.mark.parametrize("value", ["../A", "A/B", "aapl", "CON", "COM1", "A.", "=A", ""])
def test_identifier_rejects_unsafe_names(value):
    with pytest.raises(ValueError):
        identifier(value)


class MemoryQuery:
    def query(self, **kwargs):
        return {"DEMO": [(*b.values(), "batch-1", "America/New_York", "USD") for b in demo_bars()]}


def test_snapshot_roundtrip_and_no_overwrite(tmp_path):
    options = dict(vendor="SYNTHETIC", exchange="SYNTH", tickers=["DEMO"],
                   start=date(2024, 1, 2), end=date(2024, 1, 15))
    first = export_snapshot(MemoryQuery(), tmp_path, **options)
    second = export_snapshot(MemoryQuery(), tmp_path, **options)
    assert first != second
    assert (first / "DEMO.csv").read_bytes() == (second / "DEMO.csv").read_bytes()
    manifest = json.loads((first / "manifest.json").read_text())
    from hashlib import sha256
    assert manifest["files"]["DEMO.csv"]["sha256"] == sha256((first / "DEMO.csv").read_bytes()).hexdigest()
    assert manifest["files"]["DEMO.csv"]["rows"] == 10
    result = Backtest(BacktestConfig(first, ("DEMO",))).simulate_trading()
    assert result.metrics["final_equity"] == pytest.approx(100798.7)


def test_cli_hides_driver_error(monkeypatch, capsys):
    from qfe_infra.datasets.__main__ import main
    monkeypatch.setenv("QUANT_DB_PASSWORD", "test-secret")
    monkeypatch.setattr("sys.argv", ["datasets", "check"])
    def fail(self):
        raise OSError("test-secret")
    monkeypatch.setattr(DatabaseConfig, "connect", fail)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "test-secret" not in capsys.readouterr().err


@pytest.mark.parametrize("cash,factor", [(-1, 1), (0, 0), (0, -2), ("NaN", 1),
                                         (0, "Infinity"), (True, 1), (0, "1.0000000000001")])
def test_invalid_action_values(cash, factor):
    with pytest.raises(ValueError):
        DailyBar(*demo_bars()[0].values(), div_cash=cash, split_factor=factor)
