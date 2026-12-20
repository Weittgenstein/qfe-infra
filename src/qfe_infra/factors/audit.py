"""Repeat historical calculations from truncated inputs, bypassing cached results."""

import numpy as np
import pandas as pd

from ..universe.membership import session_label


def _compare(stats, early, full, cutoff):
    reference = full.loc[early.index]
    for name, entry in stats.items():
        matches = np.isclose(early[name], reference[name], rtol=1e-10, atol=1e-12, equal_nan=True)
        entry["comparisons"] += int(early[name].notna().sum())
        if not matches.all():
            entry["mismatches"] += int((~matches).sum())
            day, symbol = early.index[~matches][0]
            entry.setdefault("first_failure", dict(cutoff=cutoff.isoformat(),
                                                   date=day.isoformat(), symbol=symbol))


def audit_factors(engine, names=None, *, cutoffs=None, transform=None, as_of=None):
    """Audit all earlier closes by default. The optional transform must preserve both axes."""
    sessions = engine.panel.sessions
    if as_of is not None:
        day = session_label(as_of)
        if day not in sessions:
            raise ValueError("Audit end must be a panel session")
        sessions = sessions[:sessions.get_loc(day) + 1]
    if names is None:
        names = [f["name"] for f in engine.registry.catalog()]
    if isinstance(names, str):
        raise ValueError("Pass a sequence of factor names")
    names = tuple(names)
    dates = list(sessions[:-1]) if cutoffs is None else [session_label(t) for t in cutoffs]
    if not dates or len(set(dates)) != len(dates) or any(t not in sessions[:-1] for t in dates):
        raise ValueError("Provide distinct panel cutoffs with at least one later session")

    def calculate(day):
        raw = engine.compute(names, as_of=day, eligible_only=False)
        tables = {"raw": raw}
        if transform is not None:
            mask = engine.panel.history("eligible", as_of=day).to_numpy().reshape(-1)
            eligible = raw.loc[mask]
            processed = transform(eligible.copy())
            if (not isinstance(processed, pd.DataFrame) or not processed.index.equals(eligible.index)
                    or not processed.columns.equals(eligible.columns)):
                raise ValueError("Audit transform must preserve both axes")
            tables["processed"] = processed
        return tables

    full = calculate(sessions[-1])
    stages = {stage: {name: dict(comparisons=0, mismatches=0) for name in names} for stage in full}
    for date in sorted(dates):
        for stage, early in calculate(date).items():
            _compare(stages[stage], early, full[stage], date)
    status = "PASS"
    for entries in stages.values():
        for entry in entries.values():
            if entry["mismatches"]:
                entry["status"] = status = "FAIL"
            elif not entry["comparisons"]:
                entry["status"] = "INCONCLUSIVE"
                if status == "PASS":
                    status = "INCONCLUSIVE"
            else:
                entry["status"] = "PASS"
    return dict(status=status, cutoffs=[t.isoformat() for t in sorted(dates)], stages=stages)
