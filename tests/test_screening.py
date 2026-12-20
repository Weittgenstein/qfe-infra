import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments.screening import _rank_information, screen
from qfe_infra.factors import FactorEngine, compile_expression
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


def test_partial_spearman_matches_separate_regressions():
    idx = pd.MultiIndex.from_product([[1, 2], range(6)], names=["datetime", "symbol"])
    x, y, z = (pd.Series(values * 2, index=idx, dtype=float) for values in
               ([1, 1, 5, 3, 2, 8], [2, 4, 3, 8, 5, 2], [0, 1, 2, 3, 4, 5]))
    y.loc[(1, 2)] = np.nan
    raw, partial = _rank_information(x, y, z, 4)
    for day in (1, 2):
        ranks = pd.concat([x, y, z], axis=1).loc[day].dropna().rank()
        design = np.column_stack([np.ones(len(ranks)), ranks[2]])
        pair = ranks[[0, 1]].to_numpy()
        errors = pair - design @ np.linalg.lstsq(design, pair, rcond=None)[0]
        assert raw[day] == pytest.approx(np.corrcoef(pair.T)[0, 1])
        assert partial[day] == pytest.approx(np.corrcoef(errors.T)[0, 1])
    assert _rank_information(z, y, z, 4)[1].isna().all()


def test_screen_audits_baseline_duplicate_and_history(tmp_path, monkeypatch):
    panel = demo(tmp_path, count=9, periods=110)
    cutoff = panel.sessions[75]
    original = MarketPanel.history

    def guard(self, field, *, as_of):
        assert as_of <= cutoff
        return original(self, field, as_of=as_of)

    monkeypatch.setattr(MarketPanel, "history", guard)
    engine = FactorEngine(panel)
    engine.registry.register(compile_expression("COPY", "-ts_std(returns, 20)"))
    engine.registry.register(compile_expression("BASE", "-compound_returns(returns, 5)"))
    names = ("VOL_20", "COPY", "BASE", "MOM_252_21")
    result = screen(engine, names, baseline="REV_5", cutoff=cutoff, horizon=5)
    rows = result.decisions
    assert result.kept == ("VOL_20",)
    assert rows.loc["BASE", "reference"] == "REV_5"
    assert rows.loc["COPY", "reference"] == "VOL_20"
    assert rows.loc["MOM_252_21", "decision"] == "insufficient_overlap"
    assert result.daily.columns.tolist() == list(names)
    assert result.daily.index[-1] == panel.sessions[69]
    assert result.daily["MOM_252_21"].isna().all()
    assert rows.loc["VOL_20", "days"] == 50


def test_screen_all_redundant_and_invalid_inputs(tmp_path):
    panel = demo(tmp_path, count=5, periods=80)
    engine = FactorEngine(panel)
    engine.registry.register(compile_expression("FLIP", "-compound_returns(returns, 20)"))
    options = dict(baseline="MOM_20", cutoff=panel.sessions[70], horizon=1)
    assert not screen(engine, ["FLIP"], **options).kept
    for update in ({"minimum": 2}, {"threshold": 0}, {"cutoff": panel.sessions[0]}):
        with pytest.raises(ValueError):
            screen(engine, ["VOL_20"], **(options | update))
