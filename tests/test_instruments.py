from dataclasses import replace
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.__main__ import main
from qfe_infra.comparison import reconcile
from qfe_infra.datasets.history import Fact, SecurityHistory
from qfe_infra.instruments import Contract, InstrumentRegistry
from qfe_infra.strategies import PeriodicTargetStrategy
from qfe_infra.strategy import Strategy
from qfe_infra.universe import MarketPanel


@pytest.fixture
def equity():
    return Contract(instrument_id="EQ1", asset_type="equity", venue="XNAS", calendar="XNYS",
                    settlement_currency="USD", multiplier=1, tick_size="0.01", lot_size=1,
                    effective=date(2024, 1, 2), published_at="2023-12-29T10:00Z",
                    available_at="2023-12-30T09:00Z", source="fixture", revision="original")


@pytest.fixture
def future(equity):
    return replace(equity, instrument_id="IDXMAR24", asset_type="future", venue="XCME",
                   calendar="INDEX_FUT", expiry=date(2024, 3, 15), tick_size="0.25", multiplier=50)


def test_individual_futures_and_exact_units(future, tmp_path):
    june = replace(future, instrument_id="IDXJUN24", expiry=date(2024, 6, 21))
    path = tmp_path / "contracts.json"
    path.write_text(json.dumps([c.to_dict() for c in (future, june)]))
    registry = InstrumentRegistry.read(path)
    assert registry.as_of("IDXMAR24", "2024-03-15") == future
    assert registry.as_of("IDXJUN24", "2024-03-18") == june
    assert future.tick_value == Decimal("12.50")
    with pytest.raises(ValueError, match="expired"):
        registry.as_of("IDXMAR24", "2024-03-18")
    with pytest.raises(ValueError, match="no known"):
        registry.as_of("IDX", "2024-03-15")


def test_contract_clocks_corrections_and_late_delivery(equity):
    corrected = replace(equity, revision="correction", published_at="2024-01-02T00:00Z",
                        available_at="2024-01-02T21:30-05:00", tick_size="0.05")
    changed = replace(equity, revision="new", effective=date(2024, 1, 5), venue="XNYS")
    late = replace(equity, revision="stale", published_at="2024-01-05T00:00Z")
    registry = InstrumentRegistry([late, corrected, changed, equity])
    with pytest.raises(ValueError, match="no known"):
        registry.as_of("EQ1", "2024-01-01")
    assert registry.as_of("EQ1", "2024-01-03") == equity
    assert registry.as_of("EQ1", "2024-01-04") == corrected
    assert registry.as_of("EQ1", "2024-01-05") == changed
    assert registry.as_of("EQ1", "2024-01-08") == changed
    with pytest.raises(ValueError, match="midnight"):
        registry.as_of("EQ1", "2024-01-04T01:00Z")


def test_lookup_matches_visible_rows_with_out_of_order_receipts(equity):
    rows = [
        equity,
        replace(equity, revision="slow", published_at="2024-01-01T12:00Z", available_at="2024-01-06T00:00Z"),
        replace(equity, revision="later", published_at="2024-01-02T13:00Z"),
        replace(equity, revision="new", effective=date(2024, 1, 5), published_at="2024-01-03T14:00Z"),
        replace(equity, revision="same day", effective=date(2024, 1, 5), published_at="2024-01-04T15:00Z"),
    ]
    registry = InstrumentRegistry(reversed(rows))
    for day in pd.date_range("2024-01-02", "2024-01-09", tz="UTC"):
        visible = [r for r in rows if r.effective <= day.date() and r.published_at < day and r.available_at < day]
        assert registry.as_of("EQ1", day) == max(visible, key=lambda c: (c.effective, c.published_at))


def test_ambiguous_or_repurposed_id(equity, future):
    with pytest.raises(ValueError, match="ambiguous"):
        InstrumentRegistry([equity, replace(equity, revision="other", tick_size="0.1")])
    with pytest.raises(ValueError, match="asset type"):
        InstrumentRegistry([equity, replace(future, instrument_id="EQ1", effective=date(2024, 1, 3))])
    with pytest.raises(ValueError, match="expiry"):
        InstrumentRegistry([future, replace(future, effective=date(2024, 2, 1), expiry=date(2024, 6, 21))])


@pytest.mark.parametrize("invalid", [
    {"instrument_id": "../EQ1"}, {"venue": ""}, {"calendar": "???"},
    {"asset_type": "continuous"}, {"asset_type": "future"},
    {"asset_type": "future", "expiry": date(2024, 1, 1)}, {"expiry": date(2024, 3, 1)},
    {"multiplier": 2}, {"multiplier": 0}, {"lot_size": True}, {"lot_size": 0},
    {"tick_size": 0.1}, {"tick_size": "NaN"}, {"tick_size": "-1"}, {"settlement_currency": "US"},
    {"published_at": "2024-01-01"}, {"available_at": "NaT"}, {"source": " "}, {"revision": ""},
])
def test_invalid_terms(equity, invalid):
    with pytest.raises(ValueError):
        replace(equity, **invalid)


def test_equity_replay_parity_and_ledger(make_config, equity, future):
    dates = pd.bdate_range("2024-01-02", periods=6, tz="UTC")
    config = make_config(symbols=("EQ1", "EQ2"), dates=dates, opens=(10, 10, 5, 5, 5, 6),
                         lot_size=5, alignment="union", slippage_bps=10, initial_capital=1000)
    path = config.csv_dir / "EQ1.csv"
    bars = pd.read_csv(path)
    bars["div_cash"] = [0, 0, 1, 0, 0, 0]
    bars["split_factor"] = [1, 1, 2, 1, 1, 1]
    bars.drop(3).to_csv(path, index=False)
    schedule = {"2024-01-02": {"EQ1": .5}, "2024-01-03": {"EQ1": 0},
                "2024-01-04": {"EQ1": 0}, "2024-01-08": {"EQ1": 0, "EQ2": .3}}
    kwargs = dict(strategy=PeriodicTargetStrategy, strat_params_dict={"schedule": schedule})
    original = Backtest(config, **kwargs).simulate_trading()
    other = replace(equity, instrument_id="EQ2", lot_size=5)
    registry = InstrumentRegistry([equity, other, future])
    result = Backtest(config, instruments=registry, **kwargs).simulate_trading()
    for field in ("orders", "fills", "positions", "equity", "order_updates", "signals",
                  "corporate_actions", "rebalances", "session_status"):
        pd.testing.assert_frame_equal(getattr(result, field), getattr(original, field), check_exact=True)
    assert result.metrics == original.metrics
    assert result.metadata["config"] == original.metadata["config"]
    assert "instruments" not in original.metadata
    assert [row["instrument_id"] for row in result.metadata["instruments"]] == ["EQ1", "EQ2"]
    audit = reconcile(result, MarketPanel.from_csv(config.csv_dir, config.symbol_list))
    assert audit.equity_error.abs().max() < 1e-8
    assert audit.dividends.sum() == 50
    assert audit.stale_value.max() == 500
    assert audit.fees.sum() > 0
    assert set(result.fills.direction) == {"BUY", "SELL"}


def test_warmup_active_terms_and_future_revision_invariance(make_config, equity):
    config = make_config(symbols=("EQ1",), dates=pd.date_range("2024-01-02", periods=3),
                         warmup_bars=1)
    revised = replace(equity, published_at="2024-01-03T00:00Z", revision="revised", tick_size="0.05")
    future = replace(equity, published_at="2024-01-04T00:00Z", revision="future", lot_size=10)

    class Observe(Strategy):
        def calculate_signals(self, event):
            snapshots.append(self.bars.current_contracts)
            if self.bars.trading_enabled and not self.positions["EQ1"]:
                self.emit_signal("EQ1", "LONG")

    snapshots = []
    results = [Backtest(config, instruments=InstrumentRegistry(rows), strategy=Observe).simulate_trading()
               for rows in ([equity, revised], [future, revised, equity])]
    assert [s["EQ1"] for s in snapshots] == [equity, equity, revised] * 2
    with pytest.raises(TypeError):
        snapshots[0]["EQ1"] = revised
    assert results[0].metadata == results[1].metadata
    assert len(results[0].fills) == 1
    pd.testing.assert_frame_equal(results[0].equity, results[1].equity, check_exact=True)
    assert results[1].metadata["instruments"] == [
        dict(equity.to_dict(), first_used="2024-01-02"),
        dict(revised.to_dict(), first_used="2024-01-04"),
    ]
    with pytest.raises(ValueError, match="no known"):
        Backtest(config, instruments=InstrumentRegistry([revised])).simulate_trading()


def test_ticker_change_keeps_order_and_holding_on_stable_id(make_config, equity):
    config = make_config(symbols=("EQ1",), dates=pd.date_range("2024-01-02", periods=3))
    history = SecurityHistory([
        Fact("EQ1", "ticker", ticker, effective, equity.published_at, equity.available_at, "fixture", ticker)
        for ticker, effective in [("OLD", date(2024, 1, 2)), ("NEW", date(2024, 1, 3))]
    ])
    result = Backtest(config, instruments=InstrumentRegistry([equity])).simulate_trading()
    order, fill = result.orders.iloc[0], result.fills.iloc[0]
    assert order.symbol == fill.symbol == "EQ1"
    assert history.as_of(order.datetime)[order.symbol]["ticker"] == "OLD"
    assert history.as_of(fill.timeindex)[fill.symbol]["ticker"] == "NEW"
    assert result.positions.iloc[-1]["EQ1"] == fill.quantity


def test_union_allows_prelisting_gaps(make_config, equity):
    config = make_config(symbols=("EQ1", "EQ2"), dates=pd.date_range("2024-01-02", periods=3),
                         alignment="union")
    path = config.csv_dir / "EQ2.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    other = replace(equity, instrument_id="EQ2", effective=date(2024, 1, 3))
    result = Backtest(config, instruments=InstrumentRegistry([equity, other])).simulate_trading()
    assert result.metadata["instruments"][1]["first_used"] == "2024-01-03"


def test_reject_incompatible_revision_before_fill(make_config, equity):
    config = make_config(symbols=("EQ1",), dates=pd.date_range("2024-01-02", periods=3))
    revised = replace(equity, revision="new", effective=date(2024, 1, 3), lot_size=10)
    engine = Backtest(config, instruments=InstrumentRegistry([equity, revised]))
    with pytest.raises(ValueError, match="lot_size"):
        engine.simulate_trading()
    assert engine.orders == 1 and engine.fills == 0


def test_reject_invalid_book_or_calendar(make_config, equity, future):
    for row, match in [(future, "USD equities"), (replace(equity, settlement_currency="EUR"), "USD equities"),
                       (replace(equity, calendar="OTHER"), "unsupported"),
                       (equity, "outside XNYS calendar")]:
        config = make_config(symbols=(row.instrument_id,), dates=["2024-01-04", "2024-01-05", "2024-01-06"])
        with pytest.raises(ValueError, match=match):
            Backtest(config, instruments=InstrumentRegistry([row])).simulate_trading()
    with pytest.raises(ValueError, match="standard daily"):
        Backtest(replace(config, data_format="hft"), instruments=InstrumentRegistry([equity]))


def test_cli_contract_audit_and_invalid_input(tmp_path, monkeypatch, make_config, equity):
    make_config(symbols=("EQ1",), dates=pd.date_range("2024-01-02", periods=3))
    equity = replace(equity, lot_size=5)
    path = tmp_path / "terms.json"
    path.write_text(json.dumps([equity.to_dict()]))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["qfe_infra", "--csv-dir", str(tmp_path), "--symbols", "EQ1",
                                     "--instruments", str(path), "--lot-size", "5", "--output-dir", str(out)])
    main()
    summary = json.loads(next(out.glob("*/summary.json")).read_text())
    assert summary["metadata"]["instruments"] == [dict(equity.to_dict(), first_used="2024-01-02")]
    assert summary["metadata"]["library_versions"]["exchange_calendars"]
    path.write_text("[{}]")
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_demo_calendar_validation_is_opt_in():
    from qfe_infra import BacktestConfig

    root = Path(__file__).resolve().parents[1] / "examples" / "data"
    registry = InstrumentRegistry.read(root / "instruments.json")
    config = BacktestConfig(root, ("DEMO",))
    assert Backtest(config).simulate_trading().metrics["final_equity"] == pytest.approx(100798.70)
    with pytest.raises(ValueError, match="outside XNYS calendar on 2024-01-15"):
        Backtest(config, instruments=registry).simulate_trading()
    short = replace(config, end_date="2024-01-12")
    result = Backtest(short, instruments=registry).simulate_trading()
    assert result.metrics["final_equity"] == pytest.approx(100398.70)
