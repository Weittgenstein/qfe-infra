import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from qfe_infra.risk import attribute
from qfe_infra.risk.optimizer import Limits, optimize


@pytest.fixture
def cov():
    return pd.DataFrame(np.diag([.04, .01]), index=["X", "Y"], columns=["X", "Y"])


def test_inverse_variance_and_equal_risk(cov):
    assert optimize(cov).tolist() == pytest.approx([.2, .8])
    w = optimize(cov, method="risk_parity", limits=Limits(budget=.9))
    assert w.tolist() == pytest.approx([.3, .6], abs=1e-6)
    assert attribute(cov, w).assets.risk_share.tolist() == pytest.approx([.5, .5], abs=1e-6)
    assert optimize(cov, limits=Limits(max_weight=.55)).tolist() == pytest.approx([.45, .55])
    with pytest.raises(ValueError, match="Infeasible"):
        optimize(cov, limits=Limits(max_weight=.4))
    with pytest.raises(ValueError, match="positive definite"):
        optimize(cov * 0, method="risk_parity")


def test_mean_variance_tradeoff(cov):
    mu = pd.Series([.1, .05], index=cov.index)
    w = optimize(cov, method="mean_variance", expected=mu, risk_aversion=2)
    assert w.tolist() == pytest.approx([.7, .3])
    safer = optimize(cov, method="mean_variance", expected=mu, risk_aversion=10)
    assert safer.X < w.X
    with pytest.raises(ValueError, match="aligned"):
        optimize(cov, method="mean_variance", expected=mu[::-1])
    with pytest.raises(ValueError, match="aversion"):
        optimize(cov, method="mean_variance", expected=mu, risk_aversion=0)


def test_turnover_counts_exits_and_cash(cov):
    current = pd.Series({"Z": .2, "X": .6, "Y": .2})
    with pytest.raises(ValueError, match="turnover"):
        optimize(cov, current=current, limits=Limits(max_turnover=.19))
    w = optimize(cov, current=current, limits=Limits(max_turnover=.25))
    assert w.tolist() == pytest.approx([.55, .45])
    cash = current * 0
    with pytest.raises(ValueError, match="turnover"):
        optimize(cov, current=cash, limits=Limits(max_turnover=.5))
    assert optimize(cov, current=cash, limits=Limits(budget=.4, max_turnover=.4)).sum() == pytest.approx(.4)


def test_sector_and_risk_cap(cov):
    sectors = pd.Series(["T", "F"], index=cov.index)
    w = optimize(cov, sectors=sectors, limits=Limits(max_sector=.6))
    assert w.tolist() == pytest.approx([.4, .6])
    with pytest.raises(ValueError, match="sector"):
        optimize(cov, sectors=sectors[::-1], limits=Limits(max_sector=.6))
    with pytest.raises(ValueError, match="sector"):
        optimize(cov, sectors=sectors.replace("F", "T"), limits=Limits(max_sector=.6))
    w = optimize(cov, method="mean_variance", expected=pd.Series([.5, 0], index=cov.index),
                 limits=Limits(max_volatility=.1))
    assert w.tolist() == pytest.approx([.4, .6])
    with pytest.raises(ValueError, match="infeasible"):
        optimize(cov, limits=Limits(max_volatility=.03))


def test_sector_universe_can_narrow_between_decisions():
    names = list("ABC")
    cov = pd.DataFrame(np.diag([.01, .02, .03]), index=names, columns=names)
    labels = pd.Series(list("XXY"), index=names)
    categorical = labels.astype(pd.CategoricalDtype(list("ZXY"), ordered=True))
    for sectors in (labels, categorical):
        with np.errstate(all="raise"):
            w = optimize(cov, sectors=sectors, limits=Limits(max_sector=.70))
        assert w.to_list() == pytest.approx([7/15, 7/30, .3], abs=1e-9)
        with pytest.raises(ValueError, match="Infeasible sector"):
            optimize(cov, sectors=sectors, limits=Limits(max_sector=.49))
        with pytest.raises(ValueError, match="complete"):
            optimize(cov, sectors=sectors.mask(labels == "Y"), limits=Limits(max_sector=.70))
    assert list(categorical.cat.categories) == list("ZXY")


@pytest.mark.parametrize("method", ["min_variance", "mean_variance", "risk_parity"])
def test_combined_constraints(method):
    ids = list("ABCD")
    cov = pd.DataFrame(np.diag([.01, .01, .02, .04]), index=ids, columns=ids)
    current = pd.Series(.2, index=ids)
    sectors = pd.Series(["T", "T", "F", "F"], index=ids)
    limits = Limits(budget=.8, max_weight=.27, max_sector=.45, max_volatility=.06, max_turnover=.045)
    mu = pd.Series([.08, .02, .04, .07], index=ids) if method == "mean_variance" else None
    w = optimize(cov, method=method, expected=mu, sectors=sectors, limits=limits, current=current)
    assert w.max() <= .27 + 1e-10 and w.sum() == pytest.approx(.8)
    assert w.groupby(sectors).sum().max() <= .45 + 1e-9
    assert (w-current).abs().sum() <= .09 + 1e-9
    assert attribute(cov, w).volatility <= .06 + 1e-9
