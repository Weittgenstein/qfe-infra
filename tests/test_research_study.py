import numpy as np
import pandas as pd
import pytest

from examples.run_factors import synthetic_panel
from qfe_infra.factors import FactorEngine
from qfe_infra.research import factor_correlations, run_study, screen_redundancy


def test_pairwise_correlations_and_overlap():
    idx = pd.MultiIndex.from_product([[1, 2], list("ABCD")], names=["datetime", "symbol"])
    x = pd.DataFrame({"A": [1, 2, 3, 4]*2, "B": [4, 3, 2, 1]*2,
                      "C": [4, 3, 2, 1, 1, 1, np.nan, np.nan]}, index=idx)
    corr, overlap = factor_correlations(x, minimum=3)
    assert corr.loc["A", "B"] == pytest.approx(-1)
    assert overlap.loc["A", "C"] == 1
    train = pd.DataFrame({"rank_ic": [.5, -.4, .2], "rank_ic_days": [2, 2, 2]}, index=x.columns)
    selection = screen_redundancy(train, corr, overlap, min_days=2)
    assert selection.decision.tolist() == ["keep", "redundant", "insufficient_overlap"]


def test_study_uses_only_training_for_selection(tmp_path):
    panel = synthetic_panel(tmp_path, periods=100)
    values = FactorEngine(panel).compute(["REV_1", "MOM_20", "VOL_20"])
    values["COPY"] = -values.REV_1
    opts = dict(train_end=panel.sessions[49], validation_end=panel.sessions[74],
                horizons=(1, 5), groups=3, minimum=3, min_days=5)
    study = run_study(panel, values, **opts)
    assert study.summary.shape[0] == 24
    assert study.selection.loc["COPY", "decision"] == "redundant"
    assert set(study.daily.index.get_level_values("datetime")).isdisjoint(
        study.split[study.split == "purged"].index)
    values.loc[panel.sessions[50]:, "COPY"] = np.nan
    changed = run_study(panel, values, **opts)
    pd.testing.assert_frame_equal(study.selection, changed.selection)
    pd.testing.assert_frame_equal(study.correlations, changed.correlations)
    pd.testing.assert_frame_equal(study.summary.loc["train"], changed.summary.loc["train"])
    assert changed.summary.loc[("test", 1, "COPY"), "rank_ic_days"] == 0


def test_report_has_all_blocks_and_replayable_tables(tmp_path):
    from qfe_infra.research import save_study
    panel = synthetic_panel(tmp_path, periods=100)
    values = FactorEngine(panel).compute(["REV_1", "MOM_252_21"])
    study = run_study(panel, values, train_end=panel.sessions[49], validation_end=panel.sessions[74],
                      horizons=(1, 5), groups=3, minimum=3)
    path = save_study(study, tmp_path, source="demo <script>")
    html = (path / "report.html").read_text()
    assert 'id="test"' in html and 'id="validation"' in html and html.count("<details") == 6
    assert "历史不足" in html and "&lt;script&gt;" in html and "<script>" not in html
    pd.testing.assert_frame_equal(pd.read_parquet(path / "daily.parquet"), study.daily)
    pd.testing.assert_frame_equal(pd.read_parquet(path / "labels.parquet"), study.labels.rename(columns=str))
