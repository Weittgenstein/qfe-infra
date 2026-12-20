import pandas as pd
import pytest

from qfe_infra.research import chronological_split, forward_returns
from qfe_infra.universe import MarketPanel


def test_cash_and_share_basis_and_elapsed_horizon(make_config):
    config = make_config(opens=[11, 100, 49, 50, 102])
    path = config.csv_dir / "AAPL.csv"
    bars = pd.read_csv(path)
    bars["div_cash"] = [0, 9, 2, 1, 0]
    bars["split_factor"] = [1, 3, 2, 1, 0.5]
    bars.to_csv(path, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    labels = forward_returns(panel, [3, 1, 2])
    assert labels.iloc[0].tolist() == pytest.approx([.06, 0, .04])
    assert labels.iloc[1][1] == pytest.approx(51 / 49 - 1)
    assert labels[3].isna().sum() == 4
    early = forward_returns(panel, [1, 2], as_of=panel.sessions[2])
    assert early[2].isna().all() and early[1].count() == 1


def test_missing_intermediate_bar_and_nontradable_exit(make_config):
    config = make_config(opens=range(10, 18))
    path = config.csv_dir / "AAPL.csv"
    bars = pd.read_csv(path)
    bars.loc[6, "volume"] = 0
    bars.drop(index=2).to_csv(path, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list,
                                 sessions=pd.date_range("2024-01-01", periods=8))
    labels = forward_returns(panel, [1, 2, 10])
    assert pd.isna(labels.iloc[0][2]) and pd.isna(labels.iloc[4][1])
    assert labels.iloc[3][1] == pytest.approx(15 / 14 - 1)
    assert labels[10].isna().all()
    for h in ([], [1, 1], [0], [True]):
        with pytest.raises(ValueError):
            forward_returns(panel, h)


def test_boundaries_purge_entire_label_and_optional_embargo():
    dates = pd.bdate_range("2024-01-01", periods=30)
    opts = dict(train_end=dates[9], validation_end=dates[19], horizon=3)
    split = chronological_split(dates, embargo=2, **opts)
    assert split.tolist() == (["train"] * 6 + ["purged"] * 6 + ["validation"] * 4
                              + ["purged"] * 6 + ["test"] * 4 + ["purged"] * 4)
    with pytest.raises(ValueError, match="Insufficient"):
        chronological_split(dates, embargo=6, **opts)
    with pytest.raises(ValueError, match="increasing"):
        chronological_split(dates[::-1], **opts)
