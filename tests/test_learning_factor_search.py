import io
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qfe_infra.experiments import SearchSpace
from qfe_infra.learning import factor_search as search
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    folder = tmp_path_factory.mktemp("factors")
    panel = demo(folder, periods=180, count=8, seed=2110)
    path = folder/"events.jsonl"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(search, "CALIBRATE", 19)
        patch.setattr(search, "AUDIT", 10)
        report, tables = search.factor_search(panel, path)
        yield panel, path, report, tables


def test_13c_and_learned_generators_use_same_budget_and_grammar(sample):
    _, path, report, tables = sample
    proposals = tables["proposals"].sort_index()
    assert len(tables["grammar_tests"]) == len(report["plan"]["grammar"]) == 36
    for seed in search.SEEDS:
        fixed = proposals.loc[("13C", seed)]
        adaptive = proposals.loc[("adaptive", seed)]
        assert fixed.name.tolist() == list(SearchSpace(seed=seed, budget=search.BUDGET, **search.GRAMMAR).propose())
        assert len(fixed) == len(adaptive) == adaptive.name.nunique() == search.BUDGET
        assert set(adaptive.name).issubset(report["plan"]["grammar"])
        assert adaptive.probability.iat[0] == pytest.approx(1/36)
        assert not np.allclose(fixed.probability, adaptive.probability)
        for attempts in (fixed, adaptive):
            np.testing.assert_allclose(attempts.reward, (100*attempts.gain).clip(-1, 1))
            assert attempts.sse_after.le(attempts.sse_before).all()
            assert attempts.status.eq("kept").equals(attempts.gain.gt(0))
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert events[0]["event"] == "declaration" and events[-1]["event"] == "audit"
    assert sum(e["event"] == "proposal" for e in events) == 30*2*2*search.BUDGET
    for i, event in enumerate(events):
        if event["event"] == "proposal":
            assert events[i+1]["event"] == "outcome"
            for k in ("path", "method", "seed", "step"):
                assert event[k] == events[i+1][k]


def test_maturity_and_first_increment_against_sklearn(sample):
    panel, _, _, tables = sample
    days = panel.sessions
    for row in tables["folds"].itertuples():
        assert days.get_loc(row.train_end)+2 == days.get_loc(row.cutoff)
        assert days.get_loc(row.cutoff)+2 == days.get_loc(row.first)
        assert days.get_loc(row.last)+2 == days.get_loc(row.last_maturity)
    engine, grammar, _ = search._grammar(panel)
    x, y, _ = search._prefix(engine, grammar, search.TRAIN)
    first = tables["proposals"].loc[("adaptive", search.SEEDS[0], 0)]
    j = list(grammar).index(first["name"])+1
    before = after = 0.
    for start in (46, 66, 86):
        fit = slice(15*8, (start-3)*8)
        score = slice(start*8, (start+20)*8)
        for cols in ([0], [0, j]):
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.)).fit(x[fit][:, cols], y[fit])
            error = ((model.predict(x[score][:, cols])-y[score])**2).sum()
            if len(cols) == 1:
                before += error
            else:
                after += error
    assert first.sse_before == pytest.approx(before, abs=1e-14)
    assert first.gain == pytest.approx(1-after/before, abs=1e-14)


def test_full_null_paths_and_joint_correction(sample):
    _, _, report, tables = sample
    noise, results = tables["noise"].reset_index(), tables["validation"].reset_index()
    assert noise.path.nunique() == 29
    for (mode, _), group in noise.groupby(["method", "seed"]):
        if mode == "13C":
            assert group.sequence.nunique() == 1
        else:
            assert group.sequence.nunique() > 1
    maxima = noise[noise.path < 19].groupby("path").validation_gain.max().to_numpy()
    for row in results.itertuples():
        assert row.p_search == (1+(maxima >= row.validation_gain-1e-12).sum())/20
        assert row.p_search >= row.p_single
    paths = results[results.path >= 19].groupby("path").p_search.min()
    assert report["null_paths_with_rejection"]["any"]["p_search"] == sum(paths <= .05)
    best = results[results.path == -1].sort_values("mse").iloc[0]
    assert report["selected"] == (best.features if best.validation_gain > 0 else [search.BASE])


def test_replay_sealed_holdout_and_corruption(sample, tmp_path):
    panel, path, report, _ = sample
    demo(tmp_path, periods=180, count=8, seed=2110)
    price = tmp_path/(panel.symbols[0]+".csv")
    rows = price.read_text().splitlines()
    first = search.VALIDATION+1  # allow for the CSV header
    rows[first] = rows[first].split(",")[0]+",20,21,22,19,1000"
    price.write_text("\n".join(rows)+"\n")
    modified = MarketPanel.from_csv(tmp_path, panel.symbols)
    restored, _ = search.factor_search(modified, path, replay=True)
    assert report == restored
    with pytest.raises(FileExistsError):
        search.factor_search(panel, path)
    damaged = tmp_path/"corrupted.jsonl"
    damaged.write_text(path.read_text().replace('"event":"outcome"', '"event":"lost"', 1))
    with pytest.raises(ValueError, match="transcript"):
        search.factor_search(panel, damaged, replay=True)


def test_validation_labels_never_steer_proposals(sample, tmp_path):
    panel, _, _, tables = sample
    demo(tmp_path, periods=180, count=8, seed=2110)
    price = tmp_path/(panel.symbols[0]+".csv")
    rows = price.read_text().splitlines()
    rows[120] = rows[120].split(",")[0]+",20,21,22,19,1000"
    price.write_text("\n".join(rows)+"\n")
    modified = MarketPanel.from_csv(tmp_path, panel.symbols)
    _, new = search.factor_search(modified, tmp_path/"events.jsonl")
    pd.testing.assert_frame_equal(tables["proposals"], new["proposals"])
    assert new["validation"].iloc[0].mse != tables["validation"].iloc[0].mse


def test_invalid_duplicate_and_failed_scores_consume_attempts(monkeypatch):
    buffer = io.StringIO()
    journal = search.Journal(buffer, replay=False)
    names = list("abcd")
    policy = search.Policy("13C", 6, names, np.ones((4, 1)))
    proposals = iter(["a", "a", "unknown", "b", "c", "d"])
    monkeypatch.setattr(policy, "propose", lambda: (next(proposals), .25))

    class Loss:
        def errors(self, columns, labels):
            if len(columns) > 1:
                assert json.loads(buffer.getvalue().splitlines()[-1])["event"] == "proposal"
                if columns[-1] == 2:
                    raise FloatingPointError
            return 10.-len(columns)

    _, result, log = search._episode(journal, {}, policy, dict.fromkeys(names), [Loss()], None)
    assert [r["status"] for r in log] == ["kept", "duplicate", "invalid", "failed", "kept", "kept"]
    assert result["issues"] == 3 and journal.count == 12
