import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments import FactorTrial, Registry
from qfe_infra.factors import FactorEngine, audit_factors, compile_expression
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


def test_equivalence_gaps_and_prefix(tmp_path):
    panel = demo(tmp_path, count=5, periods=90)
    path = tmp_path / "DEMO00.csv"
    pd.read_csv(path).drop(index=35).to_csv(path, index=False)
    engine = FactorEngine(MarketPanel.from_csv(tmp_path, panel.symbols))
    cases = {
        "MOM_20": "compound_returns(returns, 20)",
        "VOL_20": "ts_std(returns, 20)",
        "REV_5": "-compound_returns(returns, 5)",
        "RANGE_20": "ts_mean((high - low) / open, 20)",
        "PV_CORR_20": "correlation(returns, delta(log(close * volume), 1), 20)",
    }
    names = []
    for base, source in cases.items():
        name = "X_" + base
        names.append(name)
        factor = compile_expression(name, source)
        assert factor.lookback == engine.registry.get(base).lookback
        engine.registry.register(factor)
        for mask in (False, True):
            result = engine.compute([base, name], eligible_only=mask)
            pd.testing.assert_series_equal(result[base], result[name], check_names=False)
    assert audit_factors(engine, names, cutoffs=panel.sessions[[30, 47, 65]])["status"] == "PASS"
    assert compile_expression("SKIP", "delay(compound_returns(returns, 231), 21)").lookback == 253


def test_cross_section_uses_eligible_and_ready_peers(tmp_path):
    panel = demo(tmp_path, count=6, periods=10)
    for i in (0, 1):
        path = tmp_path / f"DEMO0{i}.csv"
        frame = pd.read_csv(path)
        if i:
            frame.loc[6, "volume"] = 0
        else:
            frame = frame.drop(index=5)
        frame.to_csv(path, index=False)
    panel = MarketPanel.from_csv(tmp_path, panel.symbols)
    engine = FactorEngine(panel)
    engine.registry.register(compile_expression("X", "rank(delay(close, 2))"))
    engine.registry.register(compile_expression("ZERO", "open / (open - open)"))
    values = engine.compute(["X", "ZERO"], eligible_only=False)
    assert values.ZERO.isna().all()
    expected = panel.cross_section(panel.sessions[4]).close.iloc[2:].rank(pct=True)
    actual = values.X.loc[panel.sessions[6]]
    assert actual.iloc[:2].isna().all()
    pd.testing.assert_series_equal(actual.dropna(), expected, check_names=False)


@pytest.mark.parametrize("source", [
    "future", "forward_returns(close, 1)", "label", "eligible", "member + close",
    "returns.shift(-1)", "close[0]", "delay(close, -1)", "delay(close, True)",
    "delay(close, 0)", "delay(close, 1.0)", "ts_mean(close, volume)", "ts_std(open, 1)",
    "ts_sum(close, 99999)", "correlation(open, close)", "rank(close, eligible=True)",
    "ts_sum(2, 2)", "open * 2", "open ** close", "__import__('os')", "1", "(", "",
    "delay(delay(open, 4095), 1)", "log(" * 18 + "close" + ")" * 18,
])
def test_reject_invalid_expression(source):
    with pytest.raises(ValueError):
        compile_expression("INVALID", source)


def test_declare_and_replay_expression(tmp_path):
    panel = demo(tmp_path, count=6, periods=90)
    db = Registry(tmp_path / "registry")
    options = dict(hypothesis="Does volatility rank predict?", train_end=panel.sessions[49],
                   validation_end=panel.sessions[71])
    trials = [FactorTrial("CUSTOM", 1)]
    expression = "rank(ts_std(returns, 5))"
    key = db.declare(panel, trials, expressions={"CUSTOM": expression}, **options)
    spec = db.describe(key)
    assert spec["definitions"]["CUSTOM"]["expression"] == expression
    assert key == db.declare(panel, trials, expressions={"CUSTOM": expression.replace(" ", "")}, **options)
    assert key != db.declare(panel, trials, expressions={"CUSTOM": "rank(volume)"}, **options)
    assert db.run(key)[0]["status"] == "succeeded"
    assert db.replay(key)[0]["matched"]
    with pytest.raises(ValueError, match="Duplicate"):
        db.declare(panel, [FactorTrial("MOM_20")], expressions={"MOM_20": "close"}, **options)
    with pytest.raises(ValueError):
        db.declare(panel, trials, expressions={"CUSTOM": "delay(close, -1)"}, **options)
    assert len(db.catalog()) == 2
