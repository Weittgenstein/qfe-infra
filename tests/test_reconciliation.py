import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.comparison import reconcile
from qfe_infra.strategies import PeriodicTargetStrategy
from qfe_infra.universe import MarketPanel


@pytest.fixture
def account(make_config):
    config = make_config(symbols=("A", "B"), opens=(10, 10, 5, 5, 5), alignment="union",
                         slippage_bps=10, initial_capital=1000)
    path = config.csv_dir / "A.csv"
    frame = pd.read_csv(path)
    frame["div_cash"] = [0, 0, 1, 0, 0]
    frame["split_factor"] = [1, 1, 2, 1, 1]
    frame.drop(3).to_csv(path, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    schedule = {"2024-01-01": {"A": .5}, "2024-01-02": {"A": 0},
                "2024-01-03": {"A": 0}, "2024-01-05": {"A": 0}}
    result = Backtest(config, strategy=PeriodicTargetStrategy,
                      strat_params_dict={"schedule": schedule}).simulate_trading()
    return result, panel


def test_reconstruct_split_dividend_gaps_and_cancellations(account):
    result, panel = account
    audit = reconcile(result, panel)
    assert audit.dividends.tolist() == [0, 0, 50, 0, 0]
    assert audit.cash.iloc[-1] == pytest.approx(1000 - 500.5 - 1.3 + 50)
    assert audit.stale_value.tolist() == [0, 0, 0, 500, 0]
    assert audit.equity_error.abs().max() < 1e-8
    assert result.orders.status.tolist() == ["FILLED", "CANCELLED", "CANCELLED", "CANCELLED"]


@pytest.mark.parametrize("table,column", [
    ("positions", "A"), ("equity", "cash"), ("equity", "total"), ("equity", "commission"),
    ("orders", "quantity"), ("fills", "fill_price"), ("fills", "commission"),
])
def test_reject_tampering(account, table, column):
    result, panel = account
    data = getattr(result, table)
    data.loc[data.index[0 if table in ("orders", "fills") else 2], column] += 1
    with pytest.raises(ValueError, match="mismatch"):
        reconcile(result, panel)


def test_empty_trade_book(make_config):
    config = make_config()
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    result = Backtest(config, strategy=PeriodicTargetStrategy,
                      strat_params_dict={"schedule": {}}).simulate_trading()
    assert reconcile(result, panel).total.eq(config.initial_capital).all()


def test_reject_altered_dividend_credit(account):
    result, panel = account
    result.corporate_actions.loc[0, "cash_credit"] += 1
    with pytest.raises(ValueError, match="Corporate action mismatch"):
        reconcile(result, panel)
