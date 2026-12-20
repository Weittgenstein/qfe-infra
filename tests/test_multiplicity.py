import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments.multiplicity import block_tests, noise_study


def test_block_tests_match_manual_joint_draws_and_keep_missing():
    x = pd.DataFrame({"a": [1., 1, np.nan, 3, 1, 3, -1], "b": [1, -1, 1, 1, -1, 2, 4]})
    x["copy"], x["missing"] = -x.a, np.nan
    result = block_tests(x, block_size=2, draws=513, seed=19, min_days=3)
    blocks = np.array([[2., 0], [3., 2], [4., 1], [-1., 4]])
    scale = np.sqrt((blocks**2).sum(axis=0))
    signs = np.random.default_rng(19).choice([-1., 1.], size=(513, 4))
    trials = np.abs(signs @ blocks) / scale
    expected = abs(blocks.sum(axis=0)) / scale
    assert np.allclose(result.statistic.iloc[:2], expected)
    for i, col in enumerate(["a", "b"]):
        assert result.loc[col, "p_value"] == (1 + sum(trials[:, i] >= expected[i])) / 514
        assert result.loc[col, "p_max"] == (1 + sum(trials.max(axis=1) >= expected[i])) / 514
    assert result.loc["a"].equals(result.loc["copy"])
    assert result.loc["missing", "p_max"] == 1 and not result.loc["missing", "testable"]
    assert (result.p_value <= result.p_max).all()
    assert result.p_holm.min() == min(1., 4 * result.p_value.min())


def test_signal_and_empty_blocks():
    frame = pd.DataFrame({"x": np.ones(100), "y": np.zeros(100), "z": [1.] + [np.nan] * 99})
    out = block_tests(frame, block_size=5)
    assert out.reject_holm.tolist() == out.reject_max.tolist() == [True, False, False]
    assert out.loc["x", "p_value"] >= 1 / 1000
    assert out.testable.tolist() == [True, False, False]
    for data in [frame.iloc[::-1], pd.concat([frame, frame], axis=1)]:
        with pytest.raises(ValueError):
            block_tests(data, block_size=5)
    for options in (dict(draws=0), dict(alpha=1), dict(seed=True)):
        with pytest.raises(ValueError):
            block_tests(frame, block_size=3, **options)


def test_correlated_null_family_false_positives():
    counts = noise_study(trials=120, candidates=10, seed=53, draws=499)
    pd.testing.assert_frame_equal(counts, noise_study(trials=120, candidates=10, seed=53, draws=499))
    rates = counts.gt(0).mean()
    assert rates.raw > rates.max_t
    assert max(rates.holm, rates.max_t) < .12
