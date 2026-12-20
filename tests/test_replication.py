import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments import FactorTrial, Registry
from qfe_infra.experiments.replication import independent
from qfe_infra.universe import MarketPanel


def sample(*, ties=False):
    rng = np.random.default_rng(1616)
    days = pd.bdate_range("2021-01-04", periods=300, tz="UTC", name="datetime")
    names = pd.Index([f"X{i}" for i in range(9)], name="symbol")
    fields = {k: pd.DataFrame(rng.uniform(90, 110, (300, 9)), index=days, columns=names)
              for k in ("open", "close")}
    for k, value in dict(tradable=True, observed=True, eligible=True, div_cash=0., split_factor=1.).items():
        fields[k] = pd.DataFrame(value, index=days, columns=names)
    if ties:
        x = np.array([1, 2, 3, 4, 5, 6, 6, 8, 9])
        close, opening = fields["close"], fields["open"]
        close.iloc[0], close.iloc[1] = 100., 100. + x
        opening.iloc[2], opening.iloc[3] = 100., 100. + x
        close.iloc[2] = close.iloc[1] * [1, 2, 4, 4, 4, 4, 4, 4, 4]
        close.iloc[3] = close.iloc[2]
        opening.iloc[6] = opening.iloc[5]
    return fields


def declare(tmp_path, fields, candidates, cut=179, end=239):
    db = Registry(tmp_path / "registry")
    panel = MarketPanel(fields, {})
    names = [f"CANDIDATE_{i}" for i in range(len(candidates))]
    expr = {name: ("-" if sign < 0 else "") + f"returns(close,{window})"
            for name, (window, sign) in zip(names, candidates, strict=True)}
    key = db.declare(panel, [FactorTrial(name, 1, "rank", None) for name in names],
                     expressions=expr, train_end=panel.sessions[cut], validation_end=panel.sessions[end],
                     source_kind="synthetic", hypothesis="LLM16 independent replication",
                     embargo=2, groups=3, minimum=3, min_days=20, round_trip_bps=10)
    spec, engine = db.inputs(key)
    return db, key, engine.panel, {k: spec["split"][k] for k in ("train_end", "validation_end")}


def test_replicate_full_family_and_ties(tmp_path):
    family = [(w, d) for w in (1, 2, 5, 10, 15, 20) for d in (1, -1)]
    db, key, panel, bounds = declare(tmp_path, sample(ties=True), family)
    days = panel.sessions
    assert len(days) == 240
    for run, (window, direction) in zip(db.run(key), family, strict=True):
        result = independent(panel, window=window, direction=direction, **bounds)
        assert run["status"] == result["status"] == "succeeded"
        assert result["validation_days"] == 56
        assert result["train_days"] == run["outcome"]["metrics"]["train"]["rank_ic_days"]
        daily = result["daily"]
        reference = db.daily(key, run["id"]).droplevel("factor").dropna(subset=["rank_ic"])
        pd.testing.assert_frame_equal(daily, reference[["rank_ic", "net_top", "maturity"]],
                                      rtol=0., atol=1e-15)
        assert daily.loc["train"].index[0] == days[window]
        assert daily.loc["train"].maturity.max() == days[179]
        assert daily.loc["validation"].index[0] == days[182]
        assert daily.loc["validation"].maturity.max() == days[-1]
        if window == 1:
            row = daily.loc[("train", days[1]), :]
            assert row.rank_ic == direction
            # Positions 6 and 7 tie exactly at the upper bucket boundary.
            assert row.net_top == pytest.approx((.0725 if direction == 1 else .02) - .001)
            assert row.maturity == days[3]
            if direction == 1:
                assert np.isnan(daily.loc[("train", days[2]), "net_top"])
            assert days[3] not in daily.loc["train"].index  # flat signal
            assert days[4] not in daily.loc["train"].index  # flat label


@pytest.mark.parametrize("cut,end,train,validation", [(4, 65, 0, 0), (40, 65, 19, 0),
                                                       (41, 64, 20, 19), (41, 65, 20, 20)])
def test_exact_minimum_and_failure_order(tmp_path, cut, end, train, validation):
    db, key, panel, bounds = declare(tmp_path, sample(), [(20, 1)], cut, end)
    run, = db.run(key)
    result = independent(panel, window=20, direction=1, **bounds)
    assert (result["train_days"], result["validation_days"]) == (train, validation)
    assert result["status"] == run["status"] == ("succeeded" if min(train, validation) == 20 else "failed")
    assert len(result["daily"]) == train + validation
    if train < 20:
        assert f"Insufficient train Rank IC dates: {train}" in run["outcome"]["reason"]


def test_never_read_after_validation_or_rewrite_training(monkeypatch):
    fields = sample()
    panel = MarketPanel(fields, {})
    days = panel.sessions
    original = MarketPanel.history

    def guarded(self, field, *, as_of):
        assert as_of <= days[239]
        return original(self, field, as_of=as_of)

    monkeypatch.setattr(MarketPanel, "history", guarded)
    opts = dict(window=10, direction=-1, train_end=days[179], validation_end=days[239])
    first = independent(panel, **opts)["daily"]
    fields["close"].iloc[240:] = np.nan
    fields["open"].iloc[240:] = -1.
    pd.testing.assert_frame_equal(first, independent(panel, **opts)["daily"])
    fields["open"].iloc[180:] = 100.
    revised = independent(panel, **opts)
    pd.testing.assert_frame_equal(first.loc["train"], revised["daily"].loc["train"])
    assert revised["status"] == "failed" and revised["validation_days"] == 0


def test_no_production_scorer_or_split_dependency(monkeypatch):
    from qfe_infra.experiments import factors

    def forbidden(*args, **kwargs):
        pytest.fail("The independent calculation entered the production evaluator")

    for name in ("evaluate", "chronological_split", "forward_returns", "preprocess",
                 "daily_metrics", "summarize"):
        monkeypatch.setattr(factors, name, forbidden)
    monkeypatch.setattr(factors.FactorEngine, "compute", forbidden)
    panel = MarketPanel(sample(), {})
    result = independent(panel, window=5, direction=1, train_end=panel.sessions[179],
                         validation_end=panel.sessions[239])
    assert (result["train_days"], result["validation_days"]) == (173, 56)


@pytest.mark.parametrize("field,value", [("div_cash", .2), ("split_factor", 2.), ("observed", False),
                                          ("tradable", False), ("eligible", False), ("close", 0.),
                                          ("open", np.nan)])
def test_reject_unsupported_data(field, value):
    fields = sample()
    days = fields["close"].index
    fields[field].iloc[3, 2] = value
    with pytest.raises(ValueError):
        independent(MarketPanel(fields, {}), window=1, direction=1,
                    train_end=days[179], validation_end=days[239])


def test_reject_other_protocols_and_mismatched_axes():
    fields = sample()
    panel = MarketPanel(fields, {})
    days = panel.sessions
    opts = dict(window=1, direction=-1, train_end=days[179], validation_end=days[239])
    for invalid in (dict(window=3), dict(direction=True), dict(direction=0), dict(window=False),
                    dict(train_end=None), dict(validation_end=days[239]+pd.Timedelta(hours=1)),
                    dict(train_end=days[179]+pd.Timedelta(hours=1)), dict(validation_end=days[100])):
        with pytest.raises(ValueError):
            independent(panel, **(opts | invalid))
    fields["open"] = fields["open"].iloc[:, ::-1]
    with pytest.raises(ValueError, match="axes"):
        independent(panel, **opts)
    fields["close"] = fields["close"].iloc[:, :8]
    with pytest.raises(ValueError, match="nine"):
        independent(panel, **opts)
