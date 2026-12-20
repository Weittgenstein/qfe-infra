import numpy as np
import pandas as pd
import pytest

from qfe_infra.factors import Factor, FactorEngine
from qfe_infra.universe import MarketPanel

NAMES = ["MOM_20", "MOM_60", "REV_5", "VOL_20", "ILLIQ_20"]


def make_engine(make_config, prices, *, drop=None, zero=None, actions=False):
    config = make_config(opens=prices)
    path = config.csv_dir / "AAPL.csv"
    bars = pd.read_csv(path)
    if drop is not None:
        bars = bars.drop(index=drop)
    if zero is not None:
        bars.loc[zero, "volume"] = 0
    if actions:
        bars["div_cash"] = 0
        bars["split_factor"] = 1
        bars.loc[10, ["div_cash", "split_factor"]] = [2, 2]
    bars.to_csv(path, index=False)
    return FactorEngine(MarketPanel.from_csv(config.csv_dir, config.symbol_list,
                        sessions=pd.date_range("2024-01-01", periods=len(prices))))


def test_reference_formulas_and_lookbacks(make_config):
    prices = np.arange(100, 161)
    engine = make_engine(make_config, prices)
    output = engine.compute(NAMES)
    assert output.columns.tolist() == NAMES
    assert [output[name].isna().sum() for name in NAMES] == [20, 60, 5, 20, 20]
    returns = np.diff(prices[-21:]) / prices[-21:-1]
    assert output.iloc[-1].tolist() == pytest.approx([
        160/140 - 1, 160/100 - 1, -(160/155 - 1), np.std(returns, ddof=1),
        np.mean(abs(returns) * 1_000_000 / (prices[-20:] * 10_000)),
    ])
    engine.check_prefix(NAMES, as_of="2024-02-01")


def test_split_dividend_continuity(make_config):
    engine = make_engine(make_config, [100] * 10 + [49] * 51, actions=True)
    result = engine.compute(NAMES)
    assert result.iloc[-1].tolist() == pytest.approx([0] * 5)
    assert result["MOM_20"].iloc[20] == pytest.approx(0)


def test_missing_session_and_zero_volume(make_config):
    engine = make_engine(make_config, list(range(100, 135)), drop=3, zero=8)
    out = engine.compute(NAMES, eligible_only=False)
    assert out.iloc[3].isna().all()
    assert pd.isna(out.MOM_20.iloc[23]) and pd.notna(out.MOM_20.iloc[24])
    assert pd.isna(out.ILLIQ_20.iloc[27]) and pd.notna(out.ILLIQ_20.iloc[28])
    assert not np.isinf(out.to_numpy()).any()
    assert len(engine.compute(NAMES)) == 33


def test_prefix_detects_forward_shift_and_rejects_last_date(make_config):
    engine = make_engine(make_config, [10, 12, 15])
    engine.registry.register(Factor("LEAK", ("close",), 1, lambda x: x["close"].shift(-1)))
    with pytest.raises(ValueError, match="LEAK: later data changed AAPL on 2024-01-02"):
        engine.check_prefix(["LEAK"], as_of="2024-01-02")
    with pytest.raises(ValueError, match="later session"):
        engine.check_prefix(["REV_5"], as_of="2024-01-03")


def test_momentum_rank_excludes_ineligible_before_ranking(make_config):
    from examples.run_factors import momentum_rank
    from qfe_infra.universe import UniverseChange

    symbols = ("AAA", "BBB", "CCC")
    config = make_config(symbols=symbols, opens=list(range(100, 125)))
    for name, slope in zip(symbols, [1, 3, 2]):
        path = config.csv_dir / f"{name}.csv"
        bars = pd.read_csv(path)
        for field in ("open", "close", "high", "low"):
            bars[field] = 100 + slope * bars.index
        bars.to_csv(path, index=False)
    changes = [UniverseChange(name, "2024-01-01", "2024-01-01", member=True) for name in symbols]
    changes.append(UniverseChange("BBB", "2024-01-22", "2024-01-22", suspended=True))
    panel = MarketPanel.from_csv(config.csv_dir, symbols, changes=changes)
    engine = FactorEngine(panel)
    engine.registry.register(Factor("MOM_RANK_20", ("returns", "eligible"), 21, momentum_rank))
    ranked = engine.compute(["MOM_RANK_20"], eligible_only=False).MOM_RANK_20.unstack()
    assert ranked.iloc[20].tolist() == pytest.approx([1/3, 1, 2/3])
    assert ranked.iloc[21].dropna().to_dict() == {"AAA": 0.5, "CCC": 1}
    engine.check_prefix(["MOM_RANK_20"], as_of="2024-01-21")


def test_full_catalog_windows_and_reference_values(make_config):
    prices = 100 + np.arange(270) % 17
    engine = make_engine(make_config, prices)
    catalog = engine.registry.catalog()
    assert len(catalog) == 30 and all(f["description"] for f in catalog)
    output = engine.compute([f["name"] for f in catalog])
    for item in catalog:
        assert output[item["name"]].first_valid_index() == output.index[item["lookback"] - 1]
    last = output.iloc[-1]
    assert last.MOM_252_21 == pytest.approx(prices[-22] / prices[-253] - 1)
    for n in (1, 5, 10):
        assert last[f"REV_{n}"] == pytest.approx(1 - prices[-1] / prices[-n-1])
    for n in (20, 60):
        p = prices[-n-1:]
        r = np.diff(p) / p[:-1]
        reference = dict(
            DOWNSIDE=np.sqrt(np.mean(np.minimum(r, 0)**2)), RANGE=np.mean(2 / p[1:]),
            DOLLAR_VOL=p[1:].mean() * 10000, REL_VOLUME=1, MAX_RET=r.max(),
            PV_CORR=np.corrcoef(r, np.diff(np.log(p)))[0, 1],
            TREND=np.average(r, weights=np.arange(1, n+1)), UP_FREQ=np.mean(r > 0),
            INTRADAY=0, OVERNIGHT=r.mean(),
        )
        for name, expected in reference.items():
            assert last[f"{name}_{n}"] == pytest.approx(expected)


def test_split_normalizes_volume_and_overnight(make_config):
    config = make_config(opens=[100]*10 + [49]*11)
    path = config.csv_dir / "AAPL.csv"
    bars = pd.read_csv(path)
    bars["div_cash"], bars["split_factor"] = 0, 1
    bars.loc[10, ["div_cash", "split_factor"]] = [2, 2]
    bars.loc[10:, "volume"] *= 2
    bars.to_csv(path, index=False)
    engine = FactorEngine(MarketPanel.from_csv(config.csv_dir, config.symbol_list))
    values = engine.compute(["OVERNIGHT_20", "REL_VOLUME_20", "PV_CORR_20"]).iloc[-1]
    assert values.OVERNIGHT_20 == 0 and values.REL_VOLUME_20 == 1
    assert np.isnan(values.PV_CORR_20)
