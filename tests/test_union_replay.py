from dataclasses import replace

import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.strategy import Strategy
from qfe_infra.universe import MarketPanel, UniverseChange


class Daily(Strategy):
    def calculate_signals(self, event):
        if self.bars.trading_enabled:
            self.emit_targets({"A": .5, "B": .5})


def config_for(make_config, **kwargs):
    return make_config(symbols=("A", "B"), opens=(10, 10, 10, 10, 10),
                       alignment="union", initial_capital=1000,
                       minimum_commission=0, commission_per_share=0, **kwargs)


def test_late_start_missing_open_and_stale_valuation(make_config):
    config = config_for(make_config)
    path = config.csv_dir / "A.csv"
    bars = pd.read_csv(path)
    bars["div_cash"], bars["split_factor"] = 0, 1
    bars.loc[4, "div_cash"] = 1
    bars.drop([1, 3]).to_csv(path, index=False)
    path = config.csv_dir / "B.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    engine = Backtest(config, strategy=Daily)
    result = engine.simulate_trading()
    assert result.positions.B.tolist() == [0, 0, 0, 50, 50, 50]
    assert result.orders.status.iloc[0] == "CANCELLED"
    assert "missing opening" in result.orders.reason.iloc[0]
    assert result.equity.reserved_cash.iloc[2] == 500
    assert result.metadata["data"]["sources"]["A"]["rows_in_replay"] == 3
    assert result.corporate_actions.cash_credit.tolist() == [0]
    assert pd.isna(engine.data_handler.get_latest_bar_value("A", "returns"))
    assert pd.isna(engine.data_handler.get_adjusted_closes("A", 3)[1])


def test_shared_gap_keeps_marks_and_no_synthetic_bar(make_config, tmp_path):
    days = pd.date_range("2024-01-01", periods=6, tz="UTC")
    config = config_for(make_config, sessions=days)
    for symbol in config.symbol_list:
        path = config.csv_dir / f"{symbol}.csv"
        bars = pd.read_csv(path)
        bars["div_cash"], bars["split_factor"] = 0, 1
        bars.loc[3, "div_cash"] = 1
        bars.drop(2).to_csv(path, index=False)
    engine = Backtest(config, strategy=Daily)
    result = engine.simulate_trading()
    assert result.equity.index[1:].equals(days)
    assert result.equity.A.iloc[3] == 500
    assert result.equity.total.tolist() == [1000] * 4 + [1100] * 3
    assert result.positions.A.iloc[-1] == 55
    assert pd.isna(engine.data_handler.get_latest_bar_value("A", "open"))
    assert (result.save(tmp_path) / "summary.json").is_file()


def test_explicit_calendar_validation_and_date_filter(make_config):
    config = config_for(make_config)
    days = pd.date_range("2024-01-01", periods=5, tz="UTC")
    with pytest.raises(ValueError, match="outside"):
        Backtest(replace(config, sessions=days[1:]))
    with pytest.raises(ValueError, match="increasing"):
        replace(config, sessions=days[::-1])
    result = Backtest(replace(config, sessions=days, start_date=days[2], end_date=days[3],
                              warmup_bars=1), strategy=Daily).simulate_trading()
    assert result.equity.index[1:].equals(days[2:4])


def test_full_day_volume_cannot_prevent_same_open_fill(make_config):
    config = config_for(make_config)
    path = config.csv_dir / "B.csv"
    frame = pd.read_csv(path)
    frame.loc[1, "volume"] = 0
    frame.to_csv(path, index=False)
    result = Backtest(config, strategy=Daily).simulate_trading()
    assert result.positions.B.iloc[2] == 50


class ExitAfterEntry(Strategy):
    def calculate_signals(self, event):
        self.emit_targets({"A": 1 if self.bars.bar_index == 1 else 0})


def change(day, known=None, **state):
    return UniverseChange("A", f"2024-01-0{day}", f"2024-01-0{known or day}", **state)


@pytest.mark.parametrize("known,filled", [(1, False), (2, True)])
def test_suspension_timing_and_explicit_retry(make_config, known, filled):
    changes = [change(1, member=True), change(2, known, suspended=True),
               change(4, suspended=False)]
    config = config_for(make_config, universe_changes=changes)
    result = Backtest(config, strategy=ExitAfterEntry).simulate_trading()
    status = result.session_status.query("symbol == 'A'").reset_index(drop=True)
    assert status.close_sell_block.tolist() == ["", "suspended", "suspended", "", ""]
    assert status.open_buy_block.iloc[1] == ("" if filled else "suspended")
    assert result.equity.reserved_cash.iloc[2] == 0
    if filled:
        assert result.positions.A.tolist() == [0, 0, 100, 100, 100, 0]
        assert result.orders.direction.tolist() == ["BUY", "SELL"]
    else:
        assert result.orders.status.tolist() == ["CANCELLED"]
        assert result.orders.reason.tolist() == ["suspended"]
        assert result.fills.empty


def test_removed_stock_can_exit_but_cannot_reenter(make_config, tmp_path):
    changes = [change(1, member=True), change(2, member=False)]
    config = config_for(make_config, universe_changes=changes)
    result = Backtest(config, strategy=ExitAfterEntry).simulate_trading()
    assert result.positions.A.tolist() == [0, 0, 100, 0, 0, 0]
    assert result.orders.status.tolist() == ["FILLED", "FILLED"]
    assert (result.save(tmp_path) / "session_status.csv").is_file()
    held = Backtest(config, strategy=Daily).simulate_trading()
    assert held.positions.A.iloc[-1] == 50
    assert held.positions.B.eq(0).all()
    assert held.session_status.query("symbol == 'A'").close_buy_block.iloc[-1] == "outside universe"


def test_terminal_delisting_keeps_unsettled_holding_visible(make_config):
    changes = [change(1, member=True), change(2, delisted=True), change(4, member=True)]
    config = config_for(make_config, universe_changes=changes)
    path = config.csv_dir / "A.csv"
    pd.read_csv(path).iloc[:2].to_csv(path, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list, changes=changes)
    result = Backtest(config, strategy=ExitAfterEntry).simulate_trading()
    status = result.session_status.query("symbol == 'A'")
    assert status.delisted.tolist() == [False, True, True, True, True]
    assert status.close_sell_block.tolist() == [""] + ["delisted"] * 4
    assert status.member.tolist() == panel.history("member", as_of=panel.sessions[-1]).A.tolist()
    assert panel.eligible_symbols(panel.sessions[1]) == ()
    assert result.positions.A.iloc[-1] == 100
    assert result.equity.A.iloc[-1] == 1000
    assert result.equity.cash.iloc[-1] == 0
    assert len(result.fills) == 1


def test_announced_removal_cancels_pending_fixed_buy(make_config):
    changes = [change(1, member=True), change(2, 1, member=False)]
    config = config_for(make_config, universe_changes=changes)
    run = Backtest(config)
    result = run.simulate_trading()
    assert result.fills.empty
    assert result.orders.query("symbol == 'A'").status.iloc[0] == "CANCELLED"
    assert result.orders.reason.eq("outside universe").all()
    assert result.equity.reserved_cash.iloc[-1] == 0
    assert not run.strategy.pending_symbols


def test_invalid_state_and_wrong_alignment(make_config):
    with pytest.raises(ValueError, match="terminal"):
        change(2, delisted=False)
    with pytest.raises(ValueError, match="union"):
        replace(config_for(make_config), alignment="intersection", universe_changes=[])
