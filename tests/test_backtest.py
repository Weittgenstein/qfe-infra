from dataclasses import replace
import json

import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.event import SignalEvent
from qfe_infra.optimisation import grid_search
from qfe_infra.strategies import MovingAverageCrossStrategy
from qfe_infra.strategy import Strategy


class NoTrade(Strategy):
    def calculate_signals(self, event):
        pass


class RoundTrip(Strategy):
    def calculate_signals(self, event):
        n = len(self.bars.get_latest_bars(self.symbol_list[0], 100))
        if n == 1:
            self.emit_signal(self.symbol_list[0], "LONG")
        elif n == 2:
            self.emit_signal(self.symbol_list[0], "EXIT")


class EnterFirstOnly(Strategy):
    def calculate_signals(self, event):
        if self.bars.bar_index == 1:
            self.emit_signal(self.symbol_list[0], "LONG")


def test_no_trade_flat_equity_and_undefined_sharpe(make_config):
    config = make_config()
    result = Backtest(config, strategy=NoTrade).simulate_trading()
    assert result.equity.total.tolist() == [100000] * 4
    assert result.equity.equity_curve.tolist() == [1] * 4
    assert result.metrics["sharpe_ratio"] is None
    assert result.metrics["max_drawdown"] == 0
    assert result.orders.empty and result.fills.empty
    assert result.equity.index.is_unique


def test_next_open_fill_and_same_bar_post_fill_snapshot(make_config):
    config = make_config(opens=(100, 105, 110), closes=(101, 106, 111))
    engine = Backtest(config)
    result = engine.simulate_trading()
    assert len(result.fills) == 1
    fill = result.fills.iloc[0]
    assert fill.fill_price == 105  # Neither first close 101 nor second close 106.
    assert fill.timeindex == pd.Timestamp("2024-01-02", tz="UTC")
    assert result.equity.iloc[1].total == 100000  # First close, order still pending.
    assert result.equity.iloc[2].cash == pytest.approx(89498.7)
    assert result.equity.iloc[2].total == pytest.approx(100098.7)
    assert result.equity.iloc[-1].total == pytest.approx(100598.7)
    assert engine.portfolio.current_holdings["total"] == pytest.approx(100598.7)
    assert engine.strategy.positions == {"AAPL": 100}
    assert not engine.strategy.pending_symbols
    assert result.metadata["counts"] == {"signals": 1, "orders": 1, "fills": 1}
    assert result.equity.index.is_unique and len(result.equity) == 4


def test_round_trip_hand_calculated_cash_with_slippage_and_fees(make_config):
    config = make_config(opens=(100, 110, 120), closes=(100, 111, 120), base_quantity=10,
                         slippage_bps=100, commission_per_share=0.1, minimum_commission=1)
    result = Backtest(config, strategy=RoundTrip).simulate_trading()
    assert result.fills.fill_price.tolist() == pytest.approx([111.1, 118.8])
    assert result.metrics["final_equity"] == pytest.approx(100075)
    assert result.equity.iloc[-1].cash == pytest.approx(100075)
    assert result.equity.iloc[-1].commission == 2
    assert result.positions.iloc[-1].AAPL == 0
    assert result.orders.status.tolist() == ["FILLED", "FILLED"]


def test_gap_rejects_order_and_clears_reservation(make_config):
    config = make_config(opens=(5, 20), base_quantity=100, initial_capital=1000)
    engine = Backtest(config, strategy=EnterFirstOnly)
    result = engine.simulate_trading()
    assert result.orders.status.tolist() == ["REJECTED"]
    assert "cash" in result.orders.iloc[0].reason
    assert result.fills.empty
    assert engine.portfolio.reserved_cash == 0
    assert not engine.strategy.pending_symbols
    assert result.metrics["final_equity"] == 1000


def test_buyhold_can_retry_after_gap_rejection(make_config):
    config = make_config(opens=(5, 20, 5, 5), closes=(5, 5, 5, 5), initial_capital=1000)
    result = Backtest(config).simulate_trading()
    assert result.orders.status.tolist() == ["REJECTED", "FILLED"]
    assert result.fills.iloc[0].timeindex == pd.Timestamp("2024-01-03", tz="UTC")


def test_reservations_stop_two_symbols_spending_same_cash(make_config):
    config = make_config(opens=(6, 6), symbols=("AAPL", "MSFT"), initial_capital=1000)
    result = Backtest(config).simulate_trading()
    assert len(result.fills) == 1
    assert result.fills.iloc[0].symbol == "AAPL"
    assert "REJECTED" in result.orders.status.values
    assert (result.equity.cash >= 0).all()


def test_last_bar_order_cancelled_without_phantom_fill_or_snapshot(make_config):
    engine = Backtest(make_config(opens=(100,)))
    result = engine.simulate_trading()
    assert result.orders.status.tolist() == ["CANCELLED"]
    assert result.fills.empty
    assert len(result.equity) == 2  # Explicit initial row + one real market row.
    assert result.equity.iloc[-1].reserved_cash == 0
    assert result.equity.iloc[-1].available_cash == 100000
    assert engine.portfolio.current_positions["AAPL"] == 0
    assert not engine.strategy.pending_symbols


def test_date_range_warmup_and_full_moving_average_window(make_config):
    config = make_config(opens=(100, 101, 102, 103, 104, 105), start_date="2024-01-04",
                         end_date="2024-01-05", warmup_bars=3)
    result = Backtest(config, strategy=MovingAverageCrossStrategy,
                      strat_params_dict={"short_window": 2, "long_window": 4}).simulate_trading()
    assert len(result.equity) == 3  # initial + Jan 4 and 5, no warmup snapshots.
    assert result.signals.iloc[0].datetime == pd.Timestamp("2024-01-04", tz="UTC")
    assert result.fills.iloc[0].timeindex == pd.Timestamp("2024-01-05", tz="UTC")
    assert result.metadata["data"]["warmup_bars"] == 3


def test_mac_does_not_use_short_incomplete_window(make_config):
    result = Backtest(make_config(), strategy=MovingAverageCrossStrategy,
                      strat_params_dict={"short_window": 2, "long_window": 4}).simulate_trading()
    assert result.signals.empty


def test_signal_during_warmup_is_rejected(make_config):
    config = make_config(start_date="2024-01-02", warmup_bars=1)
    with pytest.raises(ValueError, match="warmup"):
        Backtest(config, strategy=EnterFirstOnly).simulate_trading()


def test_same_instance_cannot_run_twice(make_config):
    engine = Backtest(make_config())
    engine.simulate_trading()
    with pytest.raises(RuntimeError, match="single-use"):
        engine.simulate_trading()


def test_parameter_runs_are_isolated_and_full_precision(make_config):
    config = make_config(opens=(100, 102, 104, 101, 99, 103))
    sweep = grid_search(config, MovingAverageCrossStrategy, {"short_window": [1, 2], "long_window": [3]})
    assert len(sweep.summary) == 2
    for n, short in enumerate((1, 2)):
        standalone = Backtest(config, strategy=MovingAverageCrossStrategy,
                              strat_params_dict={"short_window": short, "long_window": 3}).simulate_trading()
        pd.testing.assert_frame_equal(sweep.runs[n].equity, standalone.equity)
        pd.testing.assert_frame_equal(sweep.runs[n].orders, standalone.orders)
        assert sweep.runs[n].equity.iloc[0].cash == 100000
    hold = Backtest(config).simulate_trading()
    expected = (hold.equity.iloc[-1].total / 100000) - 1
    assert hold.metrics["total_return"] == expected


def test_result_save_does_not_overwrite_and_empty_ledgers_have_headers(make_config, tmp_path):
    result = Backtest(make_config(), strategy=NoTrade).simulate_trading()
    first, second = result.save(tmp_path / "results"), result.save(tmp_path / "results")
    assert first != second
    payload = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    assert payload["metrics"]["sharpe_ratio"] is None
    assert len(payload["metadata"]["data"]["sources"]["AAPL"]["sha256"]) == 64
    assert pd.read_csv(first / "orders.csv").empty
    assert pd.read_csv(first / "fills.csv").empty


class StrongSignal(Strategy):
    def __init__(self, bars, events, strength=1.5):
        super().__init__(bars, events)
        self.strength = strength

    def calculate_signals(self, event):
        if self.bars.bar_index == 1:
            self.emit_signal("AAPL", "LONG", self.strength)


def test_strength_and_lot_size(make_config):
    config = make_config(base_quantity=100, lot_size=20)
    result = Backtest(config, strategy=StrongSignal).simulate_trading()
    assert result.fills.iloc[0].quantity == 140


def test_weight_limit_rejects_before_submission(make_config):
    config = make_config(initial_capital=1000, base_quantity=5, max_position_weight=0.4)
    result = Backtest(config, strategy=EnterFirstOnly).simulate_trading()
    assert result.orders.iloc[0].status == "REJECTED"
    assert "weight" in result.orders.iloc[0].reason
    assert result.metadata["counts"]["orders"] == 0


class ShortSignal(Strategy):
    def calculate_signals(self, event):
        if self.bars.bar_index == 1:
            self.emit_signal("AAPL", "SHORT")


def test_short_signal_is_recorded_as_rejected_not_fake_short_fill(make_config):
    result = Backtest(make_config(), strategy=ShortSignal).simulate_trading()
    assert result.orders.iloc[0].status == "REJECTED"
    assert "short" in result.orders.iloc[0].reason
    assert result.fills.empty


def test_future_data_cannot_change_past_results(make_config):
    config = make_config(opens=(100, 102, 103, 104, 105), closes=(100, 102, 103, 104, 105))
    first = Backtest(config).simulate_trading()
    path = config.csv_dir / "AAPL.csv"
    frame = pd.read_csv(path)
    frame.loc[4, ["open", "high", "low", "close", "adj_close"]] = [200, 202, 199, 201, 201]
    frame.to_csv(path, index=False)
    second = Backtest(config).simulate_trading()
    pd.testing.assert_frame_equal(first.equity.iloc[:-1], second.equity.iloc[:-1])
    pd.testing.assert_frame_equal(first.fills, second.fills)


def test_weight_limit_rechecked_at_gap_open(make_config):
    config = make_config(opens=(100, 300), initial_capital=10000,
                         base_quantity=10, max_position_weight=0.2)
    result = Backtest(config, strategy=EnterFirstOnly).simulate_trading()
    assert result.order_updates.status.tolist() == ["SUBMITTED", "REJECTED"]
    assert "weight" in result.orders.iloc[0].reason
    assert result.fills.empty
    assert result.equity.iloc[-1].cash == 10000


class CallbackSignal(EnterFirstOnly):
    def on_fill(self, fill):
        super().on_fill(fill)
        self.emit_signal(fill.symbol, "EXIT")


def test_notification_callbacks_cannot_trade_using_open_phase_future_close(make_config):
    with pytest.raises(ValueError, match="callbacks must not enqueue"):
        Backtest(make_config(), strategy=CallbackSignal).simulate_trading()


def test_zero_lot_after_rounding_is_explicit_error(make_config):
    with pytest.raises(ValueError, match="zero quantity"):
        Backtest(make_config(lot_size=100), strategy=StrongSignal,
                 strat_params_dict={"strength": 0.1}).simulate_trading()


def test_saved_grid_has_summary_and_separate_run_ledgers(make_config, tmp_path):
    sweep = grid_search(make_config(opens=(100, 102, 104, 101, 99)), MovingAverageCrossStrategy,
                        {"short_window": [1, 2], "long_window": [3]}, tmp_path / "experiments")
    summary = pd.read_csv(sweep.output_path / "summary.csv")
    assert len(summary) == 2
    assert len(set(summary.output_path)) == 2
    assert (sweep.output_path / "experiment.json").is_file()
    for run in sweep.runs:
        assert run.equity.iloc[0].total == 100000


def test_cash_plus_marked_positions_equals_equity_on_every_snapshot(make_config):
    config = make_config(opens=(100, 102, 104, 101, 99, 103), symbols=("AAPL", "MSFT"))
    result = Backtest(config, strategy=MovingAverageCrossStrategy,
                      strat_params_dict={"short_window": 1, "long_window": 3}).simulate_trading()
    calculated = result.equity.cash + result.equity.AAPL + result.equity.MSFT
    pd.testing.assert_series_equal(result.equity.total, calculated, check_names=False)
    assert (result.equity.cash >= 0).all()
