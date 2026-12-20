"""Cross-sectional transforms on long factor tables, isolated by session."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype


def _residual(y, controls):
    design = controls.copy()
    design.insert(0, "_intercept", 1.0)
    valid = y.notna() & design.notna().all(axis=1)
    residual = pd.Series(np.nan, index=y.index)
    if not valid.any():
        return residual
    a = design.loc[valid].to_numpy(dtype=float)
    b = y.loc[valid].to_numpy(dtype=float)
    beta, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if len(b) > rank:
        errors = b - a @ beta
        # Do not amplify round-off when the controls explain the entire factor.
        if np.linalg.norm(errors) <= 1e-12 * np.linalg.norm(b):
            errors.fill(0)
        residual.loc[valid] = errors
    return residual


def preprocess(values, *, eligible=None, missing="keep", clip="mad", limit=3.0,
               scale="zscore", industry=None, market_cap=None, orthogonalize=False):
    """Clip, optionally impute, residualize and standardize one close at a time."""
    if (not isinstance(values.index, pd.MultiIndex)
            or list(values.index.names) != ["datetime", "symbol"]
            or not values.index.is_unique or not values.columns.is_unique
            or values.index.to_frame(index=False).isna().any().any()):
        raise ValueError("Expected unique (datetime, symbol) rows and unique factor names")
    if not all(is_float_dtype(t) or is_integer_dtype(t) for t in values.dtypes):
        raise TypeError("Factors must be numeric")
    if missing not in ("keep", "median") or scale not in (None, "rank", "zscore"):
        raise ValueError("Invalid missing or scale option")
    if clip not in (None, "mad", "quantile") or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid clipping method or limit")
    if clip == "quantile" and limit >= 0.5:
        raise ValueError("Quantile tail probability must be below 0.5")
    if scale == "rank" and (industry is not None or market_cap is not None or orthogonalize):
        raise ValueError("Ranking residuals would change their exposures")
    for series in (eligible, industry, market_cap):
        if series is not None and (not isinstance(series, pd.Series)
                                   or not series.index.equals(values.index)):
            raise ValueError("Controls and mask must match factor index exactly")
    if eligible is not None and not is_bool_dtype(eligible.dtype):
        raise TypeError("Eligibility mask must be boolean")

    data = values.astype(float)
    if np.isinf(data.to_numpy()).any():
        raise ValueError("Infinite factor values")
    allowed = pd.Series(True, index=data.index) if eligible is None else eligible.fillna(False)
    if industry is not None:
        allowed = allowed & industry.notna()
    if market_cap is not None:
        market_cap = market_cap.astype(float)
        allowed = allowed & np.isfinite(market_cap) & (market_cap > 0)
    selected = data.loc[allowed]
    grouped = selected.groupby(level="datetime", sort=False)
    if clip == "mad":
        center = grouped.transform("median")
        width = (selected - center).abs().groupby(level="datetime").transform("median")
        width = width.where(width > 0) * (1.4826 * limit)
        selected = selected.clip(center - width, center + width)
    elif clip == "quantile":
        selected = selected.clip(grouped.transform("quantile", q=limit),
                                 grouped.transform("quantile", q=1 - limit))
    if missing == "median":
        selected = selected.fillna(selected.groupby(level="datetime").transform("median"))
    if industry is not None or market_cap is not None or orthogonalize:
        residuals = selected.copy()
        for _, group in selected.groupby(level="datetime", sort=False):
            controls = pd.DataFrame(index=group.index)
            if industry is not None:
                controls = pd.get_dummies(industry.loc[group.index], prefix="sector", drop_first=True,
                                          dtype=float)
            if market_cap is not None:
                controls["log_cap"] = np.log(market_cap.loc[group.index])
            group = group.copy()
            for i, name in enumerate(group.columns):
                group[name] = _residual(group[name], controls)
                if orthogonalize and group[name].notna().any():
                    controls[f"previous_{i}"] = group[name]
            residuals.loc[group.index] = group.to_numpy()
        selected = residuals
    grouped = selected.groupby(level="datetime", sort=False)
    if scale == "zscore":
        std = grouped.transform("std")
        selected = (selected - grouped.transform("mean")) / std.where(std > 0)
    elif scale == "rank":
        selected = grouped.rank(pct=True)
    out = selected.reindex(data.index)
    out.attrs.update(values.attrs)
    out.attrs["preprocessing"] = dict(missing=missing, clip=clip, limit=limit, scale=scale,
                                      industry=industry is not None, market_cap=market_cap is not None,
                                      orthogonalize=orthogonalize, eligible=eligible is not None)
    return out
