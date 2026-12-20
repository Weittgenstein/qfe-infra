import pandas as pd
import pytest

from qfe_infra import Backtest
from qfe_infra.strategies import PeriodicTargetStrategy


DAYS = ["2024-12-27", "2024-12-30", "2024-12-31", "2025-01-02",
        "2025-01-03", "2025-01-07", "2025-02-03"]


def replay(make_config, frequency, *, missing=(), **kwargs):
    config = make_config(opens=[10] * len(DAYS), dates=DAYS, **kwargs)
    schedule = {day: {"AAPL": .5} for day in DAYS if day not in missing}
    return Backtest(config, strategy=PeriodicTargetStrategy,
                    strat_params_dict=dict(schedule=schedule, frequency=frequency)).simulate_trading()


@pytest.mark.parametrize("frequency,indices", [
    ("daily", range(7)), ("weekly", [0, 1, 5, 6]), ("monthly", [0, 3, 6]),
])
def test_first_session_including_short_weeks_and_iso_year(make_config, frequency, indices):
    result = replay(make_config, frequency)
    assert result.signals.datetime.tolist() == [pd.Timestamp(DAYS[i], tz="UTC") for i in indices]
    assert result.fills.timeindex.iloc[0] == pd.Timestamp(DAYS[1], tz="UTC")


def test_warmup_does_not_consume_first_decision_and_missing_date_skips_period(make_config):
    result = replay(make_config, "monthly", warmup_bars=1, missing=[DAYS[3]])
    assert result.signals.datetime.dt.strftime("%Y-%m-%d").tolist() == [DAYS[1], DAYS[6]]


def test_bad_frequency(make_config):
    with pytest.raises(ValueError, match="frequency"):
        replay(make_config, "quarterly")


def rotation(make_config, *, prices=(10, 10, 10), **options):
    config = make_config(symbols=("A", "B"), opens=prices, initial_capital=1000,
                         commission_per_share=0, **options)
    schedule = {"2024-01-01": {"A": 1}, "2024-01-02": {"A": 0, "B": 1},
                "2024-01-03": {"B": 0}}
    return Backtest(config, strategy=PeriodicTargetStrategy,
                    strat_params_dict={"schedule": schedule}).simulate_trading()


def test_one_way_turnover_includes_cash_and_eof_cancellation(make_config, tmp_path):
    result = rotation(make_config, minimum_commission=0)
    log = result.rebalances
    assert log.target_turnover.tolist() == [1, 1, 1]
    assert log.planned_turnover.tolist() == [1, 1, 1]
    assert log.filled_turnover.tolist() == [1, 1, 0]
    assert log.bought.tolist() == [1000, 1000, 0]
    assert log.sold.tolist() == [0, 1000, 0]
    assert log.orders.tolist() == [1, 2, 1]
    assert log.fills.tolist() == [1, 2, 0]
    assert (result.save(tmp_path) / "rebalances.csv").is_file()


def test_turnover_scales_differences_and_rounds_lots(make_config):
    result = rotation(make_config, max_turnover=.35, minimum_commission=0, lot_size=10)
    assert result.positions.A.tolist() == [0, 0, 30, 20]
    assert result.positions.B.tolist() == [0, 0, 0, 30]
    assert result.rebalances.target_turnover.tolist() == [1, 1, .3]
    assert result.rebalances.planned_turnover.tolist() == [.3, .3, .3]
    assert result.rebalances.filled_turnover.tolist() == [.3, .3, 0]


def test_gap_changes_filled_not_planned_and_costs_reconcile(make_config):
    result = rotation(make_config, prices=(10, 12, 12), max_turnover=.5,
                      minimum_commission=2, slippage_bps=100)
    log = result.rebalances
    assert log.planned_turnover.iloc[0] == .5
    assert log.filled_turnover.iloc[0] == pytest.approx(50 * 12.12 / 1000)
    assert log.commission.sum() == result.equity.commission.iloc[-1]
    assert log.slippage.sum() == pytest.approx(result.fills.quantity.sum() * .12)
    assert result.equity.total.iloc[-1] == pytest.approx(1000 - log.commission.sum() - log.slippage.sum())


def test_zero_limit_is_audited_without_orders(make_config):
    result = rotation(make_config, max_turnover=0)
    assert result.orders.empty
    assert result.rebalances.planned_turnover.eq(0).all()
    assert result.rebalances.filled_turnover.eq(0).all()
    assert result.rebalances.target_turnover.tolist() == [1, 1, 0]


@pytest.mark.parametrize("bad", [True, -1, 1.1, float("nan"), "0.2"])
def test_invalid_cap(make_config, bad):
    with pytest.raises(ValueError, match="max_turnover"):
        make_config(max_turnover=bad)


def test_rejected_gap_cannot_inflate_filled_turnover(make_config):
    result = rotation(make_config, prices=(10, 25, 25), minimum_commission=0)
    assert result.orders.status.iloc[0] == "REJECTED"
    assert result.rebalances.planned_turnover.iloc[0] == 1
    assert result.rebalances.filled_turnover.iloc[0] == 0
    assert result.rebalances.commission.iloc[0] == 0
    assert result.rebalances.slippage.iloc[0] == 0


def test_proportional_initial_build_and_actual_weight_drift(make_config):
    config = make_config(symbols=("A", "B"), opens=(10, 10, 10), closes=(10, 20, 20),
                         initial_capital=1000, max_turnover=.4, minimum_commission=0,
                         commission_per_share=0)
    schedule = {"2024-01-01": {"A": .75, "B": .25}, "2024-01-02": {"A": .75, "B": .25}}
    result = Backtest(config, strategy=PeriodicTargetStrategy,
                      strat_params_dict={"schedule": schedule}).simulate_trading()
    assert result.positions.A.iloc[2] == 30 and result.positions.B.iloc[2] == 10
    assert result.rebalances.equity.iloc[1] == 1400
    assert result.rebalances.target_turnover.iloc[1] == pytest.approx(600 / 1400)
    assert result.rebalances.planned_turnover.max() <= .4
