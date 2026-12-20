from queue import Queue

import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.data import HistoricCSVDataHandler
from qfe_infra.strategies import MovingAverageCrossStrategy
from qfe_infra.strategy import Strategy


def add_actions(config, cash, factors, symbol="AAPL"):
    path = config.csv_dir / f"{symbol}.csv"
    bars = pd.read_csv(path)
    bars["div_cash"] = cash
    bars["split_factor"] = factors
    bars.to_csv(path, index=False)


class RoundTrip(Strategy):
    def calculate_signals(self, event):
        self.emit_signal("AAPL", "LONG" if self.bars.bar_index == 1 else "EXIT")


def test_dividend_then_split_on_prior_shares(make_config, tmp_path):
    config = make_config(opens=(100, 100, 49, 196))
    add_actions(config, [0, 1, 2, 0], [1, 1, 2, "0.25"])
    run = Backtest(config)
    result = run.simulate_trading()
    assert result.positions.AAPL.tolist() == [0, 0, 100, 200, 50]
    assert run.strategy.positions["AAPL"] == 50
    assert result.corporate_actions.cash_credit.tolist() == [0, 200, 0]
    assert result.equity.total.tolist() == pytest.approx([100000, 100000] + [99998.70] * 3)
    assert result.equity.cash.iloc[-1] == pytest.approx(90198.70)
    assert len(result.fills) == 1
    assert (result.save(tmp_path) / "corporate_actions.csv").is_file()


def test_seller_keeps_dividend(make_config):
    config = make_config(opens=(100, 100, 99))
    add_actions(config, [0, 0, 1], 1)
    result = Backtest(config, strategy=RoundTrip).simulate_trading()
    assert result.corporate_actions.cash_credit.tolist() == [100]
    assert result.fills.direction.tolist() == ["BUY", "SELL"]
    assert result.equity.cash.iloc[-1] == pytest.approx(99997.40)


def test_split_cancels_only_affected_buy(make_config):
    config = make_config(opens=(100, 50, 51), symbols=("AAPL", "MSFT"))
    add_actions(config, 0, [1, 2, 1])
    result = Backtest(config).simulate_trading()
    assert result.orders.status.tolist() == ["CANCELLED", "FILLED", "FILLED"]
    assert result.fills.symbol.tolist() == ["MSFT", "AAPL"]
    assert result.fills.fill_price.tolist() == [50, 51]
    assert result.equity.reserved_cash.iloc[2] == pytest.approx(5001.3)
    assert result.equity.reserved_cash.iloc[-1] == 0


def test_split_cancels_exit_and_allows_new_full_odd_lot_exit(make_config):
    config = make_config(opens=(100, 100, 200, 200), lot_size=100)
    add_actions(config, 0, [1, 1, "0.5", 1])
    run = Backtest(config, strategy=RoundTrip)
    result = run.simulate_trading()
    assert result.orders.status.tolist() == ["FILLED", "CANCELLED", "FILLED"]
    assert result.fills.quantity.tolist() == [100, 50]
    assert run.strategy.positions["AAPL"] == 0
    assert result.metrics["final_equity"] == pytest.approx(99997.40)


def test_fractional_shares_fail_before_credit(make_config):
    config = make_config(base_quantity=101)
    add_actions(config, [0, 0, 2], [1, 1, "0.5"])
    run = Backtest(config)
    with pytest.raises(ValueError, match="fractional shares"):
        run.simulate_trading()
    assert run.portfolio.current_holdings["cash"] == run.portfolio.all_holdings[-1]["cash"]


def test_warmup_and_published_adjustments_only(make_config):
    config = make_config(opens=(100, 49, 50, 25), warmup_bars=2)
    add_actions(config, [0, 2, 0, 0], [1, 2, 1, 2])
    bars = HistoricCSVDataHandler(Queue(), config)
    bars.update_bars()
    assert bars.get_adjusted_closes("AAPL", 4).tolist() == [100]
    bars.update_bars()
    assert bars.get_adjusted_closes("AAPL", 4) == pytest.approx([49, 49])
    assert bars.get_latest_bar_value("AAPL", "returns") == 0
    bars.update_bars()
    assert bars.get_adjusted_closes("AAPL", 4) == pytest.approx([49, 49, 50])
    assert bars.get_latest_bars_values("AAPL", "close", 4).tolist() == [100, 49, 50]
    result = Backtest(config, strategy=MovingAverageCrossStrategy,
                      strat_params_dict={"short_window": 1, "long_window": 3}).simulate_trading()
    assert result.signals.signal_type.iloc[0] == "LONG"
    assert len(result.corporate_actions) == 1
    assert result.orders.status.iloc[0] == "CANCELLED"


@pytest.mark.parametrize("cash,factor", [(-1, 1), (0, 0), ("NaN", 1), (0, "Inf"), (0, "abc")])
def test_bad_action_csv(make_config, cash, factor):
    config = make_config()
    add_actions(config, cash, factor)
    with pytest.raises(ValueError, match="invalid"):
        Backtest(config)


def test_intersection_must_not_discard_actions(make_config):
    config = make_config(symbols=("AAPL", "MSFT"))
    add_actions(config, 0, [1, 2, 1])
    path = config.csv_dir / "MSFT.csv"
    pd.read_csv(path).drop(index=1).to_csv(path, index=False)
    with pytest.raises(ValueError, match="alignment drops"):
        Backtest(config)


def test_missing_pair_or_intraday_actions_rejected(make_config):
    config = make_config()
    path = config.csv_dir / "AAPL.csv"
    frame = pd.read_csv(path)
    frame["divCash"] = 1
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="require both"):
        Backtest(config)
    frame["splitFactor"] = 1
    frame["datetime"] = pd.to_datetime(frame.datetime) + pd.Timedelta(hours=1)
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="daily UTC"):
        Backtest(config)
