from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.datasets.macro import Consensus, Observation
from qfe_infra.economics.policy import policy_responses


def inputs():
    rng = np.random.default_rng(1402)
    closes = pd.bdate_range("2022-01-01", periods=400, tz="UTC") + pd.Timedelta(hours=20)
    regimes = np.where(np.arange(len(closes)) % 20 < 10, "weak", "strong")
    # Changes on the announcement day cannot classify that day's response.
    states = pd.DataFrame(dict(as_of=closes - pd.Timedelta(hours=4), regime=regimes))
    events, polls = [], []
    y = pd.Series(rng.normal(scale=.03, size=len(closes)), index=closes)
    for i in range(1, len(y), 3):
        stamp = closes[i] - pd.Timedelta(hours=2)
        surprise = 25 * rng.normal()
        event = Observation("policy", stamp.date(), 300 + surprise, "bp", stamp,
                            stamp + pd.Timedelta(minutes=1), stamp, "first", "agency")
        events.append(event)
        polls.append(Consensus("policy", stamp.date(), "bp", 300,
                               stamp - pd.Timedelta(hours=1), "survey"))
        y.iloc[i] += surprise / 25 * (2 if regimes[i-1] == "weak" else -.5)
    return y, events, polls, states


def run(y, events, polls, states):
    return policy_responses(y, events, polls, states, as_of=y.index[350], max_horizon=2,
                            identification="Synthetic independent innovations")


def test_preannouncement_regime_and_projection_design():
    y, events, polls, states = inputs()
    study = run(y, events, polls, states)
    sample = study.sample
    assert sample.index.equals(y.index[1:351])
    assert list(sample.regime) == list(states.regime[:350])
    assert (sample.state_at.to_numpy() <= y.index[:350].to_numpy()).all()
    assert study.announcements.expected_bp.eq(300).all()
    response = study.responses
    assert response.loc[("weak", 0), "coefficient"] == pytest.approx(2, abs=.02)
    assert response.loc[("strong", 0), "coefficient"] == pytest.approx(-.5, abs=.02)
    # Direct regression in the separate-slope parameterization.
    shock = sample.surprise_bp / 25
    weak = sample.regime.eq("weak").astype(float)
    x = np.column_stack([np.ones(len(sample)), weak, shock*weak, shock*(1-weak),
                         sample.outcome.shift(), shock.shift()])
    for h in range(3):
        beta = np.linalg.lstsq(x[1:len(x)-h], sample.outcome.iloc[1+h:], rcond=None)[0]
        np.testing.assert_allclose(response.loc[["weak", "strong"]].xs(h, level="horizon").coefficient,
                                   beta[2:4])
    states.loc[350:, "regime"] = "invalid"
    y.iloc[351:] = np.nan
    pd.testing.assert_frame_equal(study.responses, run(y, events[:-1], polls, states).responses)


def test_missing_or_contaminated_announcements_are_not_zero_shocks():
    y, events, polls, states = inputs()
    for excluded in (polls[1:], [replace(polls[0], recorded=events[0].release), *polls[1:]]):
        with pytest.raises(ValueError):
            run(y, events, excluded, states)
    for bad in (dict(unit="percent"), dict(available=y.index[3]), dict(release=None), dict(value=None)):
        with pytest.raises(ValueError):
            run(y, [replace(events[0], **bad), *events[1:]], polls, states)
    with pytest.raises(ValueError, match="regime"):
        run(y, events, polls, states.iloc[1:])
    with pytest.raises(ValueError, match="identification"):
        policy_responses(y, events, polls, states, as_of=y.index[-1], max_horizon=2, identification="")
