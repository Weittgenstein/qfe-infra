"""Bind raw ticker deliveries to the security facts available on each UTC session."""
from collections.abc import Iterable, Iterator

from ..datasets.history import SecurityHistory
from .market import Tick, units


def _bind(tick, facts):
    active = {uid: row for uid, row in facts.items() if not row["delisted"]}
    # SecurityHistory rejects collisions among active tickers before this inversion.
    by_ticker = {row["ticker"]: uid for uid, row in active.items() if "ticker" in row}

    def identity(symbol):
        if symbol not in by_ticker:
            raise ValueError(f"No active identity for {symbol} on {tick.day}")
        return by_ticker[symbol]

    def mapped(pairs):
        return tuple(sorted((identity(symbol), value) for symbol, value in pairs))

    actions = (action.model_copy(update={"symbol": identity(action.symbol)}) for action in tick.actions)
    exits = ()
    if tick.kind == "open":
        # Emit the entire visible exit state so a restarted stream yields identical ticks.
        # Settlement credits the first confirmed amount once, including explicit zero.
        exits = tuple(sorted((uid, None if row["delisting"] is None else units(str(row["delisting"])))
                             for uid, row in facts.items() if row["delisted"]))
    return Tick(seq=tick.seq, kind=tick.kind, at=tick.at, received_at=tick.received_at,
                prices=mapped(tick.prices), capacity=mapped(tick.capacity),
                actions=tuple(sorted(actions, key=lambda a: a.symbol)), exits=exits,
                members=tuple(sorted(uid for uid, row in active.items() if row["member"])),
                suspended=tuple(sorted(uid for uid, row in active.items() if row.get("suspended"))))


def with_history(stream: Iterable[Tick], history: SecurityHistory) -> Iterator[Tick]:
    """Enrich unbound ticks lazily. Never use receipt time or a later session for identity."""
    day = None
    for raw in stream:
        tick = Tick.model_validate(raw)
        if tick.members is not None or tick.suspended or tick.exits:
            raise ValueError("Expected raw ticks without membership, suspension or exit state")
        if tick.day != day:
            day = tick.day
            facts = history.as_of(day)
        yield _bind(tick, facts)
