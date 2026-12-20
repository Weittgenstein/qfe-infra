import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from qfe_infra.factors import FactorEngine
from qfe_infra.ml import FeatureSpec
from qfe_infra.ml.models import ModelSpec
from qfe_infra.ml.rolling import walk_forward
from qfe_infra.risk.optimizer import Limits
from qfe_infra.risk.replay import replay_optimized
from qfe_infra.universe import MarketPanel


@pytest.fixture
def inputs(make_config):
    rng = np.random.default_rng(10)
    symbols = ("B", "A", "C", "D")
    cfg = make_config(opens=range(100, 160), symbols=symbols, alignment="union",
                      max_turnover=.25, slippage_bps=5)
    for name in symbols:
        make_config(opens=100*np.exp(rng.normal(0, .01, 60).cumsum()), symbols=(name,))
    panel = MarketPanel.from_csv(cfg.csv_dir, symbols)
    engine = FactorEngine(panel)
    run = walk_forward(engine, FeatureSpec(["REV_5"]), [ModelSpec("ridge")], horizon=2,
                       train_end=panel.sessions[29], validation_end=panel.sessions[44])
    return cfg, run, engine


@pytest.mark.parametrize("method", ["min_variance", "risk_parity", "mean_variance"])
def test_account_weights_and_risk_at_each_close(inputs, method):
    cfg, run, engine = inputs
    history = pd.DataFrame([list("TTFF")]*60, index=engine.panel.sessions, columns=cfg.symbol_list)
    replay = replay_optimized(*inputs, method=method, limits=Limits(budget=.8, max_sector=.5,
                              max_weight=.4), sectors=history, window=20, minimum=15)
    assert replay.result.fills.timeindex.min() == run.sessions[1]
    log = replay.decisions
    assert log.target.iloc[0] == pytest.approx(.25)
    assert (log.target_turnover <= .25 + 1e-9).all()
    assert (log.planned_turnover <= .25 + 1e-9).all()
    assert replay.assets.groupby(["datetime", "sector"]).weight.sum().max() <= .5 + 1e-9
    np.testing.assert_allclose(replay.assets.groupby("datetime").contribution.sum(), log.volatility)
    for day in log.index:
        actual = replay.result.equity.loc[day]
        for symbol in cfg.symbol_list:
            assert replay.assets.at[(day, symbol), "current"] == pytest.approx(actual[symbol]/actual.total)
    assert replay.audit.equity_error.abs().max() < 1e-8


def test_reject_unverified_inputs(inputs):
    with pytest.raises(ValueError, match="sector history"):
        replay_optimized(*inputs, limits=Limits(max_sector=.4))
    inputs[1].predictions.iloc[0, 0] += .001
    with pytest.raises(ValueError, match="Prediction"):
        replay_optimized(*inputs)


def test_matched_study_and_report(inputs, tmp_path):
    import re
    from qfe_infra.risk.study import compare_risk
    from qfe_infra.risk.report import save_risk_study
    study = compare_risk(*inputs, k=2, weights={"REV_1": 1}, window=20, minimum=15,
                         limits=Limits(budget=.8, max_weight=.5))
    assert study.daily.shape == (15, 6)
    assert study.summary.decisions.nunique() == 1
    for method, row in study.summary.iterrows():
        attribution = study.realized.loc[method]
        assert attribution.net_pnl.sum() == pytest.approx(row.final_equity - 100000)
        assert attribution.return_contribution.sum() == pytest.approx(row.total_return)
        assert attribution.volatility_contribution.sum() == pytest.approx(row.annual_volatility)
    folder = save_risk_study(study, tmp_path, source="<test>")
    html = (folder / "report.html").read_text()
    assert "风险平价" in html and "&lt;test&gt;" in html
    for link in re.findall(r'href="([^"]+)"', html):
        assert (folder / link).is_file()


def test_realized_attribution_includes_dividends_and_costs(make_config):
    from qfe_infra.comparison import run_comparison
    from qfe_infra.risk.study import realized_attribution

    cfg = make_config(opens=[100, 100, 50, 51], alignment="union", slippage_bps=5)
    path = cfg.csv_dir / "AAPL.csv"
    bars = pd.read_csv(path)
    bars["split_factor"] = [1, 1, 2, 1]
    bars["div_cash"] = [0, 0, 1, 0]
    bars.to_csv(path, index=False)
    account = run_comparison(cfg, weights={"REV_1": 1}, k=1, cash_reserve=.1).benchmark
    table = realized_attribution(account)
    assert account.corporate_actions.cash_credit.sum() > 0
    assert table.net_pnl.iloc[0] == pytest.approx(account.equity.total.iloc[-1] - cfg.initial_capital)
    account.fills.loc[0, "commission"] += 1
    with pytest.raises(ValueError, match="attribution"):
        realized_attribution(account)


def test_ramp_reserves_room_for_exits_and_drift():
    from qfe_infra.risk.replay import _reachable_budget
    from qfe_infra.risk.optimizer import optimize
    current = pd.Series({"A": .21, "B": .13, "C": .12, "D": .02, "exit": .05})
    names = current.index[:-1]
    sectors = pd.Series(list("TTFF"), index=names)
    limits = Limits(budget=.9, max_weight=.2, max_sector=.3, max_turnover=.15)
    budget = _reachable_budget(current, names, sectors, limits)
    assert budget == pytest.approx(.59)
    cov = pd.DataFrame(np.eye(4), index=names, columns=names)
    from dataclasses import replace
    w = optimize(cov, sectors=sectors, current=current, limits=replace(limits, budget=budget))
    delta = w.reindex(current.index, fill_value=0) - current
    assert delta.clip(lower=0).sum() == pytest.approx(.15)
    assert -delta.clip(upper=0).sum() == pytest.approx(.09)
