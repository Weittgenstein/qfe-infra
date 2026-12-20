import json

import pandas as pd
import pytest

from qfe_infra.factors import Factor, FactorEngine, FactorRegistry, FactorStore
from qfe_infra.universe import MarketPanel, UniverseChange


def engine_for(config, **kwargs):
    return FactorEngine(MarketPanel.from_csv(config.csv_dir, config.symbol_list, **kwargs))


def test_roundtrip_hit_and_tampering(make_config, tmp_path, monkeypatch):
    config = make_config(opens=range(100, 125))
    engine = engine_for(config)
    store = FactorStore(tmp_path / "cache")
    names = ["MOM_20", "REV_5"]
    result = store.compute(engine, names)
    key = result.attrs["cache_key"]
    monkeypatch.setattr(engine, "compute", lambda *a, **k: pytest.fail("recomputed"))
    pd.testing.assert_frame_equal(store.compute(engine, names), result)
    assert store.catalog()[0]["spec"]["factors"][0]["name"] == "MOM_20"
    (store.root / key / "values.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        store.load(key)
    with pytest.raises(ValueError, match="key"):
        store.load("../elsewhere")


def test_inputs_universe_cutoff_and_future_invalidation(make_config, tmp_path):
    config = make_config(opens=[10, 11, 12])
    store = FactorStore(tmp_path / "cache")
    old = engine_for(config)
    def key(engine, **opts):
        return store.compute(engine, ["REV_1"], **opts).attrs["cache_key"]
    early = key(old, as_of="2024-01-02")
    full = key(old)
    config = make_config(opens=[10, 11, 50])
    new = engine_for(config)
    assert key(new, as_of="2024-01-02") == early
    assert len({early, full, key(new), key(new, eligible_only=False)}) == 4
    change = UniverseChange("AAPL", "2024-01-02", "2024-01-02", member=True)
    assert key(engine_for(config, changes=[change])) != key(new)
    empty = key(engine_for(config, changes=[]))
    assert store.load(empty).empty


def test_custom_versions_can_be_reloaded(make_config, tmp_path):
    config = make_config()
    store = FactorStore(tmp_path / "cache")
    panel = engine_for(config).panel
    keys = []
    for version in (1, 2):
        factor = Factor("P", ("close",), 1, lambda x: x["close"], version=version)
        engine = FactorEngine(panel, FactorRegistry([factor]))
        with pytest.raises(ValueError, match="revision"):
            store.compute(engine, ["P"])
        keys.append(store.compute(engine, ["P"], revision="test").attrs["cache_key"])
    assert keys[0] != keys[1]
    assert store.load(keys[0]).attrs["factors"][0]["version"] == 1
    path = store.root / keys[1] / "manifest.json"
    data = json.loads(path.read_text())
    data["spec"]["revision"] = "changed"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest"):
        store.load(keys[1])
