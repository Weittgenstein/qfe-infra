from math import log

import numpy as np
import pandas as pd
import pytest

from qfe_infra.comparison.audit import reconcile
from qfe_infra.control import (Control, Market, Preferences, attribute_policy, merton,
                                  replay_policy)
from qfe_infra.universe import MarketPanel


MARKET = Market(log(1.01), [.05], [[.04]])


def config_for(make_config, **changes):
    return make_config(**{**dict(initial_capital=1000., opens=(10,11,13), closes=(10,12,14),
                                commission_per_share=0., minimum_commission=1., periods_per_year=1.),
                          **changes})


def test_actual_account_next_open_cash_and_withdrawals(make_config, tmp_path):
    config = config_for(make_config)
    states = []
    def policy(state):
        states.append(state)
        return Control((.5 if not state.time else 0.,), 20.)
    replay = replay_policy(config, MARKET, policy, horizon_steps=2)
    result, ledger = replay.result, replay.ledger
    assert [s.time for s in states] == [0,1]
    assert states[1].shares == (49,) and states[1].prices == (12,)
    assert states[1].cash == pytest.approx(1000+10-20-49*11-1)
    assert result.positions.AAPL.tolist() == [0,0,49,0]
    assert result.fills.fill_price.tolist() == [11,13]
    assert result.fills.timeindex.tolist() == list(ledger.index[1:])
    assert result.policy_flows.withdrawal.tolist() == [0,20,20]
    assert result.policy_flows.interest.tolist() == pytest.approx([0,10,4.5])
    assert ledger.total.iloc[-1] == pytest.approx(450*1.01 - 20 + 49*13 - 1)
    assert np.max(abs(ledger.equity_error)) < 1e-8
    assert result.equity.reserved_cash.iloc[1] == 20+490+1
    assert (result.save(tmp_path)/"policy_flows.csv").is_file()


def test_rejected_gap_is_observed_and_no_lookahead(make_config):
    config = config_for(make_config, opens=(10,50,6), closes=(10,11,7))
    states = []
    def policy(state):
        states.append(state)
        return Control((.7,), 2.)
    result = replay_policy(config, MARKET, policy, horizon_steps=2).result
    assert result.orders.status.tolist() == ["REJECTED","FILLED"]
    assert states[1].shares == (0,) and states[1].cash == pytest.approx(1008)
    first = states.copy()
    states.clear()
    other = config_for(make_config, opens=(10,50,40), closes=(10,11,51))
    replay_policy(other, MARKET, policy, horizon_steps=2)
    assert states == first


def test_cutoff_cancels_unexecuted_consumption(make_config):
    run = replay_policy(config_for(make_config), MARKET, lambda _: Control((0.,), 10.), horizon_steps=8)
    assert run.result.metadata["policy_account"]["truncated"]
    assert run.result.metadata["policy_account"]["unsettled"] == 10.
    assert run.ledger.withdrawal.sum() == 20.
    assert run.result.equity.reserved_cash.iloc[-1] == 0


def test_dividend_and_split_with_cash_flows(make_config):
    config = config_for(make_config, opens=(10,10,5), closes=(10,10,5))
    source = config.csv_dir/"AAPL.csv"
    frame = pd.read_csv(source)
    frame["div_cash"] = [0,0,1.]
    frame["split_factor"] = [1,1,2]
    frame.to_csv(source, index=False)
    run = replay_policy(config, MARKET, lambda _: Control((.5,), 10.), horizon_steps=2, every=2)
    assert run.result.positions.AAPL.iloc[-1] == 98
    assert run.ledger.dividends.sum() == 49
    assert run.ledger.withdrawal.sum() == 20
    assert run.ledger.cash.iloc[-1] == pytest.approx(509*1.01 - 10 + 49)


@pytest.mark.parametrize("field", ["withdrawal", "interest", "requested", "fees", "time", "positions", "nav"])
def test_corrupt_ledger_rejected(make_config, field):
    config = config_for(make_config)
    result = replay_policy(config, MARKET, lambda _: Control((.5,), 10.), horizon_steps=2).result
    if field == "fees":
        result.fills.loc[0, "commission"] += 1
    elif field == "time":
        result.fills.loc[0, "timeindex"] = result.orders.loc[0,"datetime"]
    elif field == "positions":
        result.positions.iloc[-1,0] += 1
    elif field == "nav":
        result.equity.loc[result.equity.index[-1],"total"] += 1
    else:
        result.policy_flows.loc[result.policy_flows.index[1],field] += 1
    with pytest.raises(ValueError):
        reconcile(result, MarketPanel.from_csv(config.csv_dir, config.symbol_list))


def test_attribution_and_merton_translation(make_config):
    config = config_for(make_config, periods_per_year=252, slippage_bps=10)
    market = Market(.02, [.06], [[.04]])
    def factory():
        return lambda s: merton(market, Preferences(2,.04,.04), remaining=2/252-s.time,
                                wealth=s.wealth).target(1/252)
    frame = attribute_policy(config, market, factory, horizon_steps=2, every=2)
    assert frame.nav_gap.sum() == pytest.approx(frame.terminal_nav.iloc[-1]-frame.terminal_nav.iloc[0])
    assert frame.loc["costs","nav_gap"] < 0
    assert frame.loc["frequency","nav_gap"] != 0
    assert frame.loc["execution","nav_gap"] != 0
    assert frame.consumed.min() > 0


def test_cash_only_does_not_promise_pending_sales(make_config):
    config = config_for(make_config, opens=(10,10,10))
    with pytest.raises(ValueError, match="unencumbered"):
        replay_policy(config, MARKET, lambda s: Control((.9,), 300 if s.time else 0), horizon_steps=2)


def test_contract_before_data_end(make_config):
    with pytest.raises(ValueError, match="horizon"):
        replay_policy(config_for(make_config), MARKET, lambda s: Control((0,)), horizon_steps=1)


def test_multi_asset_rebalance_attribution_and_interest(make_config):
    config = config_for(make_config, symbols=("B", "A"), opens=(10,10,10), closes=(10,10,10))
    market = Market(-.01, [.02,.05], [[.04,0.],[0.,.08]])
    def factory():
        return lambda s: Control((0., .4) if s.time else (.4, 0.), 5.)
    replay = replay_policy(config, market, factory(), horizon_steps=2)
    assert replay.ledger.interest.sum() < 0
    assert replay.result.fills.symbol.tolist() == ["B","B","A"]
    assert replay.result.positions.iloc[-1].B == 0
    gaps = attribute_policy(config, market, factory, horizon_steps=2, every=1)
    assert gaps.loc["frequency", "nav_gap"] == 0
    assert gaps.loc["costs", "terminal_nav"] == pytest.approx(replay.ledger.total.iloc[-1])


@pytest.mark.parametrize("column", ["target_AAPL", "rebalance"])
def test_signal_alignment_audited(make_config, column):
    config = config_for(make_config)
    result = replay_policy(config, MARKET, lambda _: Control((.4,), 0.), horizon_steps=2).result
    result.policy_flows.loc[result.policy_flows.index[0],column] = False if column == "rebalance" else .7
    with pytest.raises(ValueError, match="(weights|schedule)"):
        reconcile(result, MarketPanel.from_csv(config.csv_dir, config.symbol_list))


def test_zero_flow_replay_preserves_existing_account(make_config):
    from qfe_infra import Backtest
    from qfe_infra.strategy import Strategy

    class Fixed(Strategy):
        def calculate_signals(self, event):
            if self.bars.bar_index <= 2:
                self.emit_targets({"AAPL": .5})

    config = config_for(make_config)
    native = Backtest(config, strategy=Fixed).simulate_trading()
    policy = replay_policy(config, Market(0, [.02], [[.04]]), lambda _: Control((.5,)), horizon_steps=2)
    for field in ("equity", "positions", "orders", "fills", "order_updates", "rebalances"):
        pd.testing.assert_frame_equal(getattr(native, field), getattr(policy.result, field))
