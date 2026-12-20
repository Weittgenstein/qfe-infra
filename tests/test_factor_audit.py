import json

import pandas as pd
import pytest

from examples.run_factors import synthetic_panel
from qfe_infra.factors import Factor, FactorEngine, audit_factors, preprocess
from qfe_infra.universe import MarketPanel, UniverseChange


def test_entire_catalog_and_preprocessing_on_long_history(tmp_path):
    panel = synthetic_panel(tmp_path, periods=270)
    report = audit_factors(FactorEngine(panel), cutoffs=panel.sessions[[5, 21, 62, 254, 268]],
                           transform=preprocess)
    assert len(report["stages"]["raw"]) == 30
    assert report["status"] == "PASS", json.dumps(report)
    assert report["stages"]["processed"]["MOM_252_21"]["comparisons"] > 0


def test_explicit_leaks_in_raw_and_transformed_results(make_config):
    config = make_config(opens=[11, 12, 13, 14, 15])
    engine = FactorEngine(MarketPanel.from_csv(config.csv_dir, config.symbol_list))
    engine.registry.register(Factor("FUTURE", ("close",), 1, lambda x: x["close"].shift(-1)))
    engine.registry.register(Factor("PRICE", ("close",), 1, lambda x: x["close"]))
    report = audit_factors(engine, ["PRICE", "FUTURE", "MOM_60"],
                           transform=lambda x: x - x.mean())
    assert report["status"] == "FAIL" and len(report["cutoffs"]) == 4
    raw = report["stages"]["raw"]
    assert raw["PRICE"]["status"] == "PASS"
    assert raw["FUTURE"]["mismatches"] == 4
    assert raw["FUTURE"]["first_failure"]["symbol"] == "AAPL"
    assert raw["MOM_60"]["status"] == "INCONCLUSIVE"
    assert report["stages"]["processed"]["PRICE"]["status"] == "FAIL"
    assert audit_factors(engine, ["MOM_60"])["status"] == "INCONCLUSIVE"


def test_invalid_cutoffs_and_transform(tmp_path):
    panel = synthetic_panel(tmp_path, periods=6)
    engine = FactorEngine(panel)
    for dates in ([], ["2024-01-01"], [panel.sessions[-1]], [panel.sessions[0]] * 2):
        with pytest.raises(ValueError, match="cutoffs"):
            audit_factors(engine, ["REV_1"], cutoffs=dates)
    with pytest.raises(ValueError, match="axes"):
        audit_factors(engine, ["REV_1"], transform=lambda x: x.iloc[::-1])


def test_future_events_price_and_membership_do_not_change_prior_values(tmp_path):
    original = synthetic_panel(tmp_path, periods=270)
    cutoff = original.sessions[255]
    names = [item["name"] for item in FactorEngine(original).registry.catalog()]
    before = FactorEngine(original).compute(names, as_of=cutoff)
    path = tmp_path / "AAA.csv"
    bars = pd.read_csv(path)
    bars["div_cash"], bars["split_factor"] = 0, 1
    bars.loc[256, ["div_cash", "split_factor"]] = [1, 2]
    bars.loc[256:, ["open", "high", "low", "close"]] /= 2
    bars.loc[256:, "volume"] *= 2
    bars.to_csv(path, index=False)
    changes = [UniverseChange(s, original.sessions[0], original.sessions[0], member=True)
               for s in original.symbols]
    changes.append(UniverseChange("BBB", original.sessions[1], original.sessions[256], member=False))
    altered = MarketPanel.from_csv(tmp_path, original.symbols, changes=changes)
    after = FactorEngine(altered).compute(names)
    pd.testing.assert_frame_equal(before, after.loc[:cutoff])
