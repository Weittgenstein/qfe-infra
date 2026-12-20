"""Hand ranks, published DSR values and an independent covariance calculation."""
from itertools import combinations
import json
from math import comb, sqrt

import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments.diagnostics import _iid, calibrate, diagnostics


def panel(values=None):
    if values is None:
        values = np.random.default_rng(37).standard_t(6, size=(85, 6))
    dates = pd.bdate_range("2000-01-03", periods=len(values), tz="UTC")
    return pd.DataFrame(values, index=dates, columns=[f"C{i}" for i in range(values.shape[1])])


def test_original_dsr_numerical_example():
    # Bailey and López de Prado (2014), numerical example and two sensitivity checks.
    sr = 2.5/sqrt(250)
    paper = _iid(sr, 1250, -3, 10, sqrt(.002), 100)
    assert paper["threshold"] == pytest.approx(.1132, abs=.00005)
    assert paper["dsr"] == pytest.approx(.9004, abs=.00005)
    for skew, kurt, trials in [(-3, 10, 46), (0, 3, 88)]:
        assert _iid(sr, 1250, skew, kurt, sqrt(.002), trials)["dsr"] == pytest.approx(.9505, abs=.00005)


def test_cscv_against_enumerated_raw_returns_and_midrank_logit():
    data = panel()
    report = diagnostics(data)
    assert len(report["cscv"]) == report["combinations"] == comb(8, 4)
    assert report["discarded_prefix"] == 5
    assert report["block_calendar"][0]["start"] == data.index[5].isoformat()
    groups = np.repeat(np.arange(8), 10)
    logits = []
    for entry, ids in zip(report["cscv"], combinations(range(8), 4), strict=True):
        assert entry["train_blocks"] == list(ids)
        assert set(entry["test_blocks"]) == set(range(8))-set(ids)
        mask = np.isin(groups, ids)
        train, test = data.iloc[5:].iloc[mask], data.iloc[5:].iloc[~mask]
        sr = train.mean()/train.std()
        other = test.mean()/test.std()
        choice = sr.idxmax()
        rank = other.rank().loc[choice]
        logit = np.log(rank/(len(other)+1-rank))
        assert entry["winner"] == choice
        assert entry["train_sharpe"] == pytest.approx(sr[choice])
        assert entry["test_sharpe"] == pytest.approx(other[choice])
        assert entry["test_rank"] == rank and entry["logit"] == pytest.approx(logit)
        logits.append(logit)
    assert report["pbo"] == np.mean(np.array(logits) <= 0)
    json.dumps(report, allow_nan=False)


def test_known_rank_extremes_and_exact_ties():
    noise = np.tile([-1., 1., -1., 1.], 4)
    stable = panel(np.column_stack([noise+.1, noise-.1]))
    assert diagnostics(stable, blocks=4)["pbo"] == 0
    x = noise+np.repeat([-4, -1, 2, 3.1], 4)
    reversal = diagnostics(panel(np.column_stack([x, -x])), blocks=4)
    assert reversal["pbo"] == 1
    assert reversal["average_correlation"] == pytest.approx(-1)
    shifts = np.repeat([[2, 2, -1], [2, 2, -1], [0, 1, -1], [0, 1, -1]], 4, axis=0)
    tied = diagnostics(panel(noise[:, None]+shifts), blocks=4)
    first, last = tied["cscv"][0], tied["cscv"][-1]
    assert first["winner"] == "C0" and first["train_ties"] == 2
    assert first["test_rank"] == 2 and first["logit"] == 0
    assert last["test_ties"] == 2 and last["test_rank"] == 2.5
    assert tied["median_ties"] == 1
    assert tied["pbo"] == pytest.approx(tied["pbo_strict"]+1/6)
    assert tied["pbo_mid"] == pytest.approx(tied["pbo_strict"]+1/12)


def test_higher_moments_hac_and_dependence_against_scipy_and_kernel_matrix():
    stats = pytest.importorskip("scipy.stats")
    data = panel()
    data.iloc[:, 1] = data.iloc[:, 1].to_numpy()**2
    result = diagnostics(data, lags=7)
    k, n = data.shape[1], len(data)
    scores = data.mean()/data.std()
    x = data[scores.idxmax()].to_numpy()
    s, mean, sigma = scores.max(), x.mean(), x.std()
    assert result["winner"] == scores.idxmax()
    assert result["sharpe"] == pytest.approx(s)
    assert result["skewness"] == pytest.approx(stats.skew(x))
    assert result["kurtosis"] == pytest.approx(stats.kurtosis(x, fisher=False))
    z = (1-np.euler_gamma)*stats.norm.ppf(1-1/k)+np.euler_gamma*stats.norm.ppf(1-1/(k*np.e))
    benchmark = z*scores.std()
    q2 = 1-stats.skew(x)*s+(stats.kurtosis(x, fisher=False)-1)*s*s/4
    assert result["threshold"] == pytest.approx(benchmark)
    assert result["dsr"] == pytest.approx(stats.norm.cdf((s-benchmark)*sqrt((n-1)/q2)))

    # Construct the full T by T Bartlett kernel on the raw first and second moments.
    distance = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    kernel = np.maximum(0., 1-distance/8)
    moments = np.column_stack((x, x*x))
    centered = moments-moments.mean(axis=0)
    derivative = np.array([1/sigma+s*mean/sigma**2, -s/(2*sigma**2)])
    covariance = centered.T @ kernel @ centered/n
    robust = sqrt(derivative @ covariance @ derivative/(n-1))
    assert result["se_hac"] == pytest.approx(robust)
    assert result["dsr_hac"] == pytest.approx(stats.norm.cdf((s-benchmark)/robust))
    all_z = stats.zscore(data.to_numpy())
    cov = all_z.T @ kernel @ all_z/n
    off = np.tril_indices(k, -1)
    expected = z*sqrt((np.diag(cov).mean()-cov[off].mean())/(n-1))
    assert result["threshold_joint"] == pytest.approx(expected)
    assert result["dsr_joint"] == pytest.approx(stats.norm.cdf((s-expected)/robust))
    no_lags = diagnostics(data, lags=0)
    assert no_lags["dsr"] == pytest.approx(no_lags["dsr_hac"])
    larger = diagnostics(data, trials=40)
    assert larger["threshold"] > no_lags["threshold"] and larger["dsr"] < no_lags["dsr"]
    assert larger["pbo"] == no_lags["pbo"]


def test_walk_forward_is_paired_and_precedes_embargo_and_as_of():
    data = panel()
    report = diagnostics(data, embargo=3)
    assert len(report["walk_forward"]) == 4 and report["baseline"] == "C0"
    for i, row in enumerate(report["walk_forward"]):
        start = 45+10*i
        train = data.iloc[start-40:start-3]
        test = data.iloc[start:start+10]
        choice = (train.mean()/train.std()).idxmax()
        assert row["winner"] == choice and row["train_end"] == train.index[-1].isoformat()
        assert row["test_start"] == test.index[0].isoformat() and row["test_end"] == test.index[-1].isoformat()
        assert row["test_sharpe"] == pytest.approx(test[choice].mean()/test[choice].std())
        assert row["difference"] == pytest.approx((test[choice]-test.iloc[:, 0]).mean())
    revised = data.copy()
    revised.iloc[42:, 1] += 100
    first = diagnostics(revised, embargo=3)["walk_forward"][0]
    assert first["winner"] == report["walk_forward"][0]["winner"]
    assert first["train_sharpe"] == report["walk_forward"][0]["train_sharpe"]
    cutoff = data.index[50]+pd.Timedelta(hours=1)
    old = diagnostics(data.iloc[:51])
    revised = data.copy()
    revised.iloc[51:] = np.nan
    assert old == diagnostics(revised, as_of=cutoff)


@pytest.mark.parametrize("settings", [
    {"blocks": 3}, {"blocks": 5}, {"blocks": 18}, {"lags": -1}, {"lags": 85},
    {"embargo": -1}, {"embargo": 37}, {"trials": 5}, {"trials": True},
    {"alpha": .5}, {"alpha": True}, {"alpha": np.nan},
])
def test_invalid_search_design(settings):
    with pytest.raises(ValueError):
        diagnostics(panel(), **settings)


def test_no_silent_pruning_or_degenerate_splits():
    x = panel()
    for invalid in (x.iloc[::-1], x.set_axis(x.index.tz_localize(None)), x.iloc[:, :1],
                    x.iloc[:31], x.rename(columns={"C0": "C1"}), x.astype(bool),
                    x.assign(C0=np.nan), x.assign(C0=np.inf), x.assign(C1=1),
                    pd.concat([x, x.iloc[-1:]])):
        with pytest.raises(ValueError):
            diagnostics(invalid)
    with pytest.raises(ValueError, match="dispersion"):
        diagnostics(x[["C0"]].assign(other=x.C0))
    x.iloc[5:45, 0] = 0
    with pytest.raises(ValueError, match="Degenerate"):
        diagnostics(x)


def test_null_calibration_repeats_winner_search_and_counts_pathwise_events():
    params = dict(periods=120, candidates=6, paths=25, rho=.4, ar=.5, seed=3, embargo=2)
    result = calibrate(**params)
    assert result == calibrate(**params)
    json.dumps(result, allow_nan=False)
    shocks = np.random.default_rng(3).normal(size=(120, 7))
    residual = shocks[:, :1]*sqrt(.4)+shocks[:, 1:]*sqrt(.6)
    for i in range(1, 120):
        residual[i] = residual[i-1]*.5+residual[i]*sqrt(.75)
    first = diagnostics(panel(residual), embargo=2)
    row = result["paths"][0]
    assert row["winner"] == int(first["winner"][1:])
    for key in ("pbo", "dsr", "dsr_hac", "dsr_joint", "walk_mean_difference"):
        assert row[key] == pytest.approx(first[key])
    for key, stats in result["rates"].items():
        assert stats["count"] == sum(row["flag_"+key] for row in result["paths"])
        assert stats["count"]/25 == stats["rate"]
        assert stats["lower"] <= stats["rate"] <= stats["upper"]
    short = calibrate(**dict(params, paths=1))
    assert short["paths"][0] == result["paths"][0]
    for invalid in ({"ar": 1}, {"rho": 1}, {"rho": -.2}, {"seed": True}, {"paths": 0}):
        with pytest.raises(ValueError):
            calibrate(**dict(params, **invalid))


def test_iid_null_family_not_a_single_prespecified_test():
    result = calibrate(periods=256, candidates=12, paths=500, rho=0., ar=0.)
    # Under independent, approximately Gaussian PSRs a single 5% test becomes a search.
    assert abs(result["rates"]["psr"]["rate"]-(1-.95**12)) < .08
    assert abs(result["mean_pbo"]-.5) < .05
    assert result["rates"]["dsr"]["rate"] < .05
