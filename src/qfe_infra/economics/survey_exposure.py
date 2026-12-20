"""CE12. Static SCF exposures, conditional on two common one-period price changes."""
from numbers import Real

import numpy as np
import pandas as pd


BALANCES = ["ASSET", "DEBT", "NETWORTH", "HEQUITY", "HDEBT"]
EXPOSURES = ["LIQ", "CCBAL", "HELOC", "STOCKS", "EQUITY"]


def household_balances(archive, *, extra=()):
    """Read the 2022 summary extract from a previously authenticated ZIP."""
    columns = ["YY1", "Y1", "WGT", *BALANCES, *extra]
    with archive.open("SCFP2022.csv") as source:
        frame = pd.read_csv(source, usecols=columns)
    if (frame.empty or any(dtype.kind not in "iuf" for dtype in frame.dtypes)
            or not np.isfinite(frame).all().all() or (frame.WGT <= 0).any()
            or not (frame.Y1 // 10 == frame.YY1).all() or not frame.Y1.is_unique
            or not (frame.Y1 % 10).isin(range(1, 6)).all()
            or not frame.groupby("YY1").size().eq(5).all()
            or not frame[["HEQUITY", "HDEBT"]].isin([0, 1]).all().all()):
        raise ValueError("Invalid SCF households, implicates or weights")
    error = (frame.ASSET - frame.DEBT - frame.NETWORTH).abs()
    if (error > .001 + 1e-9 * frame.ASSET).any():
        raise ValueError("SCF balance sheet mismatch")
    return frame, float(error.max())


def _reconcile(implicate, variables, rate, price):
    """Compare contributions with all-household weighted means and repriced means."""
    weights = implicate.WGT / implicate.WGT.sum()
    group = implicate.NWCAT.astype(int).astype(str).rename("wealth_group")
    shares = weights.groupby(group).sum()
    if list(shares.index) != list("12345"):
        raise ValueError("Expected each SCF wealth group in every implicate")
    contributions = implicate[variables].mul(weights, axis=0).groupby(group).sum()
    means = contributions.div(shares, axis=0)
    means["share"] = shares
    # A contribution is a mean across the entire population, counting zero outside the group.
    change = ["rate_cashflow", "all_debt_cashflow", "equity_revaluation", "direct_revaluation"]
    means = means.join(contributions[change].add_suffix("_contribution"))
    aggregate = pd.Series(np.average(implicate[variables], weights=implicate.WGT, axis=0),
                          index=variables)
    gaps = (contributions.sum() - aggregate).abs()
    implied = [rate * (aggregate.LIQ - aggregate.CCBAL - aggregate.HELOC),
               rate * (aggregate.LIQ - aggregate.DEBT),
               price * aggregate.EQUITY, price * aggregate.STOCKS]
    error = max(float(gaps.max()), float((aggregate[change] - implied).abs().max()))
    if (not np.isfinite(means).all().all() or not np.isfinite(aggregate).all()
            or abs(shares.sum() - 1) > 1e-12 or error > 1e-7):
        raise ValueError("SCF exposure reconciliation failed")
    means.loc["all"] = dict(**aggregate, share=1.,
                            **{k+"_contribution": aggregate[k] for k in change})
    return means, error


def survey_exposure(archive, *, rate_change, equity_return):
    """Reprice fixed holdings. Rate change is an absolute difference, equity return a fraction.

    The caller selects the dated SCF edition. No behavioral response or cash-flow
    reinvestment is assumed. All quantities use one model period, with no annualization.
    """
    if (any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
            for x in (rate_change, equity_return)) or equity_return < -1):
        raise ValueError("Expected finite shocks and a nonnegative equity price")
    frame, balance_error = household_balances(archive, extra=["NWCAT", *EXPOSURES])
    tol = .001 + 1e-9 * frame.ASSET
    if (not frame.NWCAT.isin(range(1, 6)).all()
            or (frame[["ASSET", "DEBT", *EXPOSURES]] < 0).any().any()
            or (frame.CCBAL + frame.HELOC > frame.DEBT + .001 + 1e-9 * frame.DEBT).any()
            or (frame.STOCKS > frame.EQUITY + tol).any()
            or (frame[["LIQ", "EQUITY"]].max(axis=1) > frame.ASSET + tol).any()
            or not frame.HEQUITY.eq(frame.EQUITY > 0).all()
            or not frame.HDEBT.eq(frame.DEBT > 0).all()):
        raise ValueError("Invalid SCF exposure or wealth group")
    # Two explicit repricing conventions. Neither identifies contractual reset dates.
    frame["rate_cashflow"] = rate_change * (frame.LIQ - (frame.CCBAL + frame.HELOC))
    frame["all_debt_cashflow"] = rate_change * (frame.LIQ - frame.DEBT)
    frame["rate_loss_share"] = (frame.rate_cashflow < 0).astype(float)
    frame["equity_revaluation"] = equity_return * frame.EQUITY
    frame["direct_revaluation"] = equity_return * frame.STOCKS
    frame["marked_networth"] = frame.NETWORTH + frame.equity_revaluation
    variables = BALANCES + EXPOSURES + ["rate_cashflow", "all_debt_cashflow", "rate_loss_share",
                                       "equity_revaluation", "direct_revaluation", "marked_networth"]
    estimates, errors = {}, []
    for i, group in frame.groupby(frame.Y1 % 10):
        estimates[i], error = _reconcile(group, variables, rate_change, equity_return)
        errors.append(error)
    implicates = pd.concat(estimates, names=["implicate", "wealth_group"])
    # Average the contributions themselves. Group membership and mass vary by implicate.
    wealth = implicates.groupby(level="wealth_group").mean()
    summary = dict(households=int(frame.YY1.nunique()), implicates=len(estimates),
                   dollars=2025, rate_change=float(rate_change), equity_return=float(equity_return),
                   basis="SCF 2022, NWCAT, fixed quantities, one model period",
                   rate_scenarios=["LIQ less CCBAL and HELOC", "LIQ less DEBT"],
                   equity_scenarios=["EQUITY", "STOCKS only"],
                   max_balance_error=balance_error, max_aggregation_error=max(errors),
                   liquid_plus_equity_above_assets=int((frame.LIQ + frame.EQUITY > frame.ASSET + tol).sum()),
                   weighted_means=wealth.loc["all"].to_dict())
    return summary, dict(wealth=wealth, implicates=implicates)
