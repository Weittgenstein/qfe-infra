"""Point-in-time US equity panels built from dated security facts and raw ticker snapshots."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.history import Fact, SecurityHistory
from .membership import session_label
from .panel import MarketPanel


def djia_sample() -> SecurityHistory:
    """Three survivors only. See docs/historical_universe.md for sources and clock assumptions."""
    start = date(2022, 1, 1)
    prior = "2021-12-31T23:59:59Z"
    hennessy = "SEC:0000898531-21-000486"
    amazon = "SEC:0001018724-21-000028"
    facts = []
    for uid in ("AAPL", "MSFT", "AMZN"):
        facts.append(Fact(uid, "ticker", uid, start, prior, prior,
                          amazon if uid == "AMZN" else hennessy, "opening"))
        facts.append(Fact(uid, "member", uid != "AMZN", start, prior, prior, hennessy, "opening"))
    announcement = "2024-02-20T23:59:59-05:00"
    facts.append(Fact("AMZN", "member", True, date(2024, 2, 26),
                      announcement, announcement, "S&P DJI:2024-02-20", "addition"))
    return SecurityHistory(facts, coverage=(start, date(2024, 12, 31)))


def historical_universe(path: str | Path, history: SecurityHistory, *,
                        min_history: int = 1, as_of=None) -> MarketPanel:
    """Map each raw row through the ticker known on that date, before computing returns."""
    raw = MarketPanel.from_snapshot(path, min_history=min_history)
    end = raw.sessions[-1] if as_of is None else session_label(as_of)
    if end not in raw.sessions:
        raise ValueError("Expected a snapshot session as cutoff")
    days = raw.sessions[raw.sessions <= end]
    selected = SecurityHistory((f for f in history.facts if f.first <= end), coverage=history.coverage)
    ids = sorted({f.security for f in selected.facts})
    if not ids:
        raise ValueError("No known security identities at cutoff")
    slots = {uid: idx for idx, uid in enumerate(ids)}
    columns = pd.Index(ids, name="symbol")
    shape = len(days), len(ids)
    source = {ticker: j for j, ticker in enumerate(raw.symbols)}
    locator = np.full(shape, -1, dtype=np.intp)
    tickers = np.full(shape, None, dtype=object)
    proceeds = np.full(shape, np.nan)
    known = np.zeros(shape, dtype=bool)
    membership_known = np.zeros(shape, dtype=bool)
    suspension_known = np.zeros(shape, dtype=bool)

    for i, state in enumerate(selected.versions(days)):
        for uid, info in state.items():
            j = slots[uid]
            known[i, j] = True
            membership_known[i, j] = "member" in info
            suspension_known[i, j] = "suspended" in info
            if "ticker" in info:
                tickers[i, j] = info["ticker"].value
            if "delisting" in info:
                if info["delisting"].value is not None:
                    proceeds[i, j] = info["delisting"].value
            else:
                locator[i, j] = source.get(tickers[i, j], -1)

    def matrix(values):
        return pd.DataFrame(values, index=days, columns=columns)

    rows, cols = np.nonzero(locator >= 0)
    # Keep missing ticker values and their dtype stable when a future code appears.
    fields = dict(ticker=pd.DataFrame(tickers, index=days, columns=columns, dtype=object),
                  identity_known=matrix(known),
                  membership_known=matrix(membership_known), suspension_known=matrix(suspension_known),
                  delisting_proceeds=matrix(proceeds))
    for key in ("open", "high", "low", "close", "volume", "div_cash", "split_factor"):
        values = raw.history(key, as_of=end).to_numpy()
        # No forward fill. Do not copy a previous ticker's returns or rolling history.
        aligned = np.full(shape, np.nan)
        aligned[rows, cols] = values[rows, locator[rows, cols]]
        fields[key] = matrix(aligned)

    counts = raw.history("observed", as_of=end).sum(axis=1).tolist()
    coverage = [d.isoformat() for d in selected.coverage] if selected.coverage else None
    metadata = dict(raw.metadata, membership="security_history", coverage=coverage,
                    snapshot_rows=counts, source_key="ticker")
    panel = MarketPanel._from_observations(fields, metadata, selected.changes())
    return selected.enrich(panel)


def audit_universe(panel: MarketPanel, *, as_of) -> dict:
    """Count only known identities through an exact session and reconcile member-days."""
    if panel.metadata.get("membership") != "security_history":
        raise ValueError("Expected a historical universe panel")
    end = session_label(as_of)
    if end not in panel.sessions:
        raise ValueError("Expected an exact session as cutoff")

    def data(field):
        return panel.history(field, as_of=end)

    def count(mask):
        return int(mask.to_numpy().sum())

    known, member, observed = data("identity_known"), data("member"), data("observed")
    departed, eligible = data("delisted"), data("eligible")
    dates = member.index
    tickers = data("ticker")
    # The first blocking reason wins. Each member-day belongs to exactly one cell.
    remaining = member.copy()
    breakdown = {}
    for reason, blocked in (
        ("unknown_ticker", tickers.isna()),
        ("missing_bar", ~observed),
        ("suspended", data("suspended")),
        ("zero_volume", data("volume").eq(0)),
        ("insufficient_history", ~data("history_ready")),
    ):
        breakdown[reason] = count(remaining & blocked)
        remaining &= ~blocked
    breakdown["eligible"] = count(eligible)
    if not remaining.equals(eligible) or sum(breakdown.values()) != count(member):
        raise ValueError("Membership and eligibility do not reconcile")

    def names(row):
        return row.index[row].tolist()

    changes = []
    delta = member.astype(int).diff().iloc[1:]
    for day, row in delta.loc[delta.ne(0).any(axis=1)].iterrows():
        changes.append(dict(day=day.date().isoformat(), added=names(row.gt(0)),
                            removed=names(row.lt(0))))

    bars = sum(panel.metadata["snapshot_rows"][:len(dates)])
    mapped = count(observed)
    if mapped > bars:
        raise ValueError("More assigned bars than source observations")
    proceeds = data("delisting_proceeds").iloc[-1]
    exits = departed.iloc[-1]
    uncovered = known.iloc[-1] & ~observed.any(axis=0)
    return dict(
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        sessions=len(dates), min_history=panel.metadata["min_history"],
        identities=names(known.iloc[-1]), opening_members=names(member.iloc[0]),
        closing_members=names(member.iloc[-1]), membership_changes=changes,
        ticker_changes=count(tickers.notna() & tickers.shift().notna() & tickers.ne(tickers.shift())
                             & ~departed),
        bars=dict(total=bars, assigned=mapped, unassigned=bars-mapped),
        identities_without_bars=names(uncovered),
        member_days=count(member), member_day_breakdown=breakdown,
        unknown_membership_days=count(known & ~departed & ~data("membership_known")),
        member_days_without_suspension_record=count(member & ~data("suspension_known")),
        suspended_member_days=count(member & data("suspended")),
        delisted=names(exits), unknown_proceeds=names(exits & proceeds.isna()),
        zero_proceeds=names(exits & proceeds.eq(0)),
    )
