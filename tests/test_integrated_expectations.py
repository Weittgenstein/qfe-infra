from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from qfe_infra.corporate.expectations import Sample, evaluate, implied_margins, predict


def test_reverse_conditional_values_not_point_identification():
    grid = implied_margins(
        120, 100, rates=[0.08, 0.1], growth=[0, 0.08, 0.12], ronic=[0.12, 0.25], periods=[1, 5]
    )
    assert len(grid) == 24 and len({r["margin"] for r in grid}) > 4
    assert max(abs(row["error"]) for row in grid) < 1e-10
    assert grid[0]["margin"] == pytest.approx(0.128)
    for row in grid:
        # Direct year-by-year reinvestment and liquidation of the perpetuity.
        pv, nopat = 0.0, 75 * row["margin"]
        for t in range(1, row["periods"] + 1):
            nopat *= 1 + row["growth"]
            pv += nopat * (1 - row["growth"] / row["ronic"]) / (1 + row["rate"]) ** t
        pv += nopat * (1 + row["growth"]) / row["rate"] / (1 + row["rate"]) ** t
        assert pv == pytest.approx(120)
    assert not implied_margins(5000, 100, rates=[0.08], growth=[0], ronic=[0.1])[0]["feasible"]
    with pytest.raises(ValueError):
        implied_margins(1, 1, rates=[0.1], growth=[0.2], ronic=[0.1])


def test_forecasts_use_mature_dates_and_preserve_joint_residuals():
    clock = pd.date_range("2000-01-01", periods=40, tz="UTC")
    x = [[1, 2], [1, 2]]
    rows = [Sample(*clock[4 * i : 4 * i + 4], x, [i * 0.01, -i * 0.01]) for i in range(10)]
    methods = dict(factor=[0], linked=[0, 1], tree=[1])

    def fit(samples, t):
        return predict(samples, x, as_of=clock[t], methods=methods, draws=10)

    assert fit(rows, 30) is None
    a = fit(rows, 31)
    b = fit(rows[:8], 31)
    assert a["dates"] == 8
    for name, paths in a["scenarios"].items():
        np.testing.assert_array_equal(paths, b["scenarios"][name])
        np.testing.assert_allclose(paths.sum(axis=1), 0.0, atol=1e-14)
    assert len(a["scenarios"]["ensemble"]) == 30
    with pytest.raises(ValueError):
        replace(rows[-1], available_at=clock[1])
    with pytest.raises(ValueError):
        fit(rows + rows, 39)


def test_crps_against_pairwise_formula_and_fractional_tail():
    p = np.array([[-0.3, 0.1], [0, 0.1], [0.2, 0.5]])
    y = np.array([0.0, 0.2])
    r = evaluate(p, y, tail=0.4)
    assert r["crps"] == pytest.approx(abs(p - y).mean() - 0.5 * abs(p[:, None, :] - p[None, :, :]).mean())
    assert r["es"] == pytest.approx((0.1 - 0.2 * 0.05) / 1.2)
