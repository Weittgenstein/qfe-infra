"""Announcement surprises and state-dependent projections, separate from forecast scoring."""
from dataclasses import dataclass

import pandas as pd

from ..datasets.macro import event_calendar
from ..econometrics import local_projections
from ..fundamentals.statements import _instant


@dataclass
class PolicyStudy:
    sample: pd.DataFrame
    announcements: pd.DataFrame
    responses: pd.DataFrame
    identification: str


def policy_responses(outcome, events, estimates, states, *, as_of, max_horizon,
                     identification, lags=1, bandwidth=None):
    """Responses per +25 bp surprise on a complete close calendar, split at the prior close."""
    if not isinstance(identification, str) or not identification.strip():
        raise ValueError("Document identification assumptions or a descriptive interpretation")
    if (not isinstance(outcome, pd.Series) or not isinstance(outcome.index, pd.DatetimeIndex)
            or outcome.index.tz is None or not outcome.index.is_monotonic_increasing
            or not outcome.index.is_unique):
        raise ValueError("Supply ordered distinct timezone-aware closes")
    y = outcome.tz_convert("UTC").loc[:_instant(as_of)]
    if len(y) < 2:
        raise ValueError("Need a previous close")
    closes = y.index
    # Keep the full time grid for lags, horizons and HAC distances.
    dated = states[["as_of", "regime"]].copy()
    dated["as_of"] = dated.as_of.map(_instant)
    dated = dated.loc[dated.as_of <= closes[-2]].set_index("as_of").sort_index()
    if (dated.empty or dated.index.has_duplicates or dated.index[0] > closes[0]
            or not dated.regime.isin(["weak", "strong"]).all()):
        raise ValueError("Need unambiguous filtered regimes at or before each previous close")
    prior = dated.iloc[dated.index.searchsorted(closes[:-1], side="right") - 1]
    sample = pd.DataFrame(dict(outcome=y.iloc[1:], state_at=prior.index,
                               regime=prior.regime.to_numpy(), surprise_bp=0.))

    selected = []
    for event in events:
        if event.release is None:
            raise ValueError("Exact announcement time required")
        if closes[0] < event.release <= closes[-1]:
            close = closes[closes.searchsorted(event.release)]
            if event.unit != "bp" or event.known > close:
                raise ValueError("Require bp announcements available by the first affected close")
            selected.append(event)
    keys = {(r.series, r.period) for r in selected}
    if len({r.series for r in selected}) != 1:
        raise ValueError("Supply one policy series and its complete release calendar")
    polls = [r for r in estimates if (r.series, r.period) in keys and r.recorded <= closes[-1]]
    calendar = event_calendar(selected, polls, closes, as_of=closes[-1])
    audit = []
    for result in calendar:
        day, surprise = result["session_close"], result["surprise"]
        event, poll = result["observation"], result["consensus"]
        if surprise is None:
            raise ValueError("Missing announcement value or pre-release consensus")
        if audit and day == audit[-1]["close"]:
            raise ValueError("Multiple announcements on one close")
        sample.at[day, "surprise_bp"] = surprise
        audit.append(dict(close=day, series=event.series, period=event.period,
                          release=event.release, known=event.known, revision=event.revision,
                          source=event.source, actual_bp=event.value, expected_bp=poll.estimate,
                          recorded=poll.recorded, poll_source=poll.source, surprise_bp=surprise))

    shock = sample.surprise_bp / 25
    weak = sample.regime.eq("weak").astype(float)
    # Reparameterize the same interaction to get each slope and its full HAC uncertainty.
    results = {}
    for regime, other in (("strong", weak), ("weak", 1 - weak)):
        controls = pd.DataFrame(dict(weak=weak, interaction=shock * other))
        results[regime] = local_projections(sample.outcome, shock, controls=controls,
                                             max_horizon=max_horizon, lags=lags,
                                             bandwidth=bandwidth)
    responses = pd.concat(results, names=["regime", "horizon"])
    return PolicyStudy(sample, pd.DataFrame(audit).set_index("close"), responses, identification)
