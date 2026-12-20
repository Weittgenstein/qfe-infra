"""Accounting proxies for pricing power with accession-level lineage."""
import numpy as np
import pandas as pd

from ..fundamentals import attach_statements
from ..universe.membership import session_label


def firm_margins(panel, statements, trace, *, as_of, max_age_days=180):
    """Gross margins in fractions, using SEC traces normalized with include_margins."""
    cutoff = session_label(as_of)
    if cutoff not in panel.sessions:
        raise ValueError("Expected an observed session")
    records = {}
    for entry in trace:
        key = entry["symbol"], entry["accession"]
        if key in records or entry["unit"] != "USD":
            raise ValueError("Ambiguous filing or invalid currency")
        records[key] = entry
    visible = [s for s in statements if s.known_at < cutoff]
    amounts = {}
    for s in visible:
        key = s.symbol, s.filing_id
        entry = records.get(key)
        if (not entry or entry["fiscal_year"] != s.fiscal_year or entry["quarter"] != s.quarter
                or entry["end"] != str(s.period_end) or entry["revenue"] != s.revenue):
            raise ValueError("Mismatched SEC filing and margin trace")
        gross = entry["gross_profit"]
        if gross is not None and not np.isfinite(gross):
            raise ValueError("Invalid gross profit")
        if s.revenue is not None and s.revenue > 0 and gross is not None:
            amounts[key] = (gross, s.revenue)

    attached = attach_statements(panel, visible, max_age_days=max_age_days)
    audit = attached.audit.loc[:cutoff].copy()
    symbols = audit.index.get_level_values("symbol")
    gross, sales = [], []
    for lag in range(5):
        keys = zip(symbols, audit[f"filing_lag_{lag}"])
        values = np.array([amounts.get(key, (np.nan, np.nan)) for key in keys])
        gross.append(values[:, 0])
        sales.append(values[:, 1])
    current = gross[0] / sales[0]
    metrics = pd.DataFrame(dict(gross_margin=current,
                                gross_margin_ttm=sum(gross[:4]) / sum(sales[:4]),
                                change_yoy=current - gross[4] / sales[4]), index=audit.index)
    metrics.loc[audit.status != "available"] = np.nan
    return audit.join(metrics)
