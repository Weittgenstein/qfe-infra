"""Phase 27. Close-time risk of actual positions in a pooled long-only account."""
from dataclasses import dataclass
from math import isclose

import numpy as np
import pandas as pd

from ..risk import attribute
from . import sleeves
from .common import check
from .equity import _schedule

WINDOW, MINIMUM = 20, 10
NET_LOSS, BOOK_LOSS, VOLATILITY = .03, .05, .15
FLAGS = ("net_loss", "book_loss", "missing_open", "order_failure", "plan_rejected", "volatility")


@dataclass(frozen=True)
class Observation:
    """Book vectors follow sleeves.NAMES. Exposures use net NAV, returns use prior book NAV."""
    observations: int
    net_return: float
    book_returns: tuple[float, ...]
    exposures: tuple[float, ...]
    volatility: float | None
    contributions: tuple[float, ...] | None
    flags: tuple[str, ...]
    alarm: bool


def covariance(sessions):
    """Annualized asset covariance, in sorted symbol order, through the last supplied close."""
    window = tuple(sessions)[-WINDOW-1:]
    _schedule(window, ())
    if len(window) <= MINIMUM:
        return None
    symbols = sorted(window[-1].closes)
    prices = np.array([[float(s.closes[k]) for k in symbols] for s in window])
    returns = np.diff(prices, axis=0)/prices[:-1]
    sample = np.atleast_2d(np.cov(returns, rowvar=False))*252
    matrix = .8*sample + .2*np.diag(sample.diagonal()) + 1e-8*np.eye(len(symbols))
    return pd.DataFrame(matrix, index=symbols, columns=symbols)


def _holdings(session, books, net):
    """Match dollar marks to integer cents before converting to risky weights."""
    symbols = sorted(session.closes)
    check(net.day == session.day, "risk date")
    check(tuple(b.name for b in books) == sleeves.NAMES, "risk books")
    marks = [int(session.closes[s]*100) for s in symbols]
    amounts = []
    for b in books:
        check(len(b.positions) == len(symbols) and all(type(q) is int and q >= 0 for q in b.positions),
              "risk positions")
        values = [q*p for q, p in zip(b.positions, marks, strict=True)]
        check(b.cash >= 0 and b.nav > 0 and b.cash + sum(values) == b.nav, "book marks")
        amounts.append(values)
    shares = [sum(b.positions[i] for b in books) for i in range(len(symbols))]
    check(tuple((s, q) for s, q in zip(symbols, shares, strict=True) if q) == net.positions, "net shares")
    check(sum(b.cash for b in books) == net.balance.cash*100, "net cash")
    check(sum(b.fees for b in books) == net.commissions*100, "net fees")
    check(sum(b.transfer for b in books) == 0, "capital transfers")
    totals = [q*p for q, p in zip(shares, marks, strict=True)]
    check(sum(totals) == net.balance.long_value*100 and not net.balance.short_value, "net holdings")
    nav = sum(b.nav for b in books)
    check(nav == net.balance.nav*100, "net NAV")
    return nav, np.array(amounts, dtype=float)/nav, pd.Series(totals, index=symbols, dtype=float)/nav


def _euler(matrix, weights, total):
    """Compare the asset decomposition to a direct book-by-book covariance calculation."""
    risk = attribute(matrix, total)
    joint = weights @ matrix.to_numpy() @ weights.T
    sigma = risk.volatility
    component = joint.sum(axis=1)/sigma if sigma else np.zeros(len(weights))
    check(isclose(joint.sum(), sigma**2, rel_tol=1e-10, abs_tol=1e-15)
          and isclose(component.sum(), sigma, rel_tol=1e-10, abs_tol=1e-15), "Euler totals")
    if sigma:
        check(np.allclose(component, weights @ risk.assets.marginal, rtol=1e-10, atol=1e-14),
              "Euler contributions")
    return sigma, tuple(map(float, component))


def observe(sessions, books, net, *, plan_rejected=False):
    """Assess today's closed ledger, without future prices or scenario labels."""
    window = tuple(sessions)[-WINDOW-1:]
    matrix = covariance(window)
    today = window[-1]
    nav, weights, total = _holdings(today, books, net)
    pnl = sum(b.pnl for b in books)
    previous = [b.nav - b.transfer - b.pnl for b in books]
    check(min(previous) > 0 and sum(previous) == nav-pnl, "prior book NAV")
    net_return = pnl/(nav-pnl)
    returns = tuple(b.pnl/value for b, value in zip(books, previous, strict=True))
    volatility, contributions = (None, None) if matrix is None else _euler(matrix, weights, total)
    triggered = (net_return <= -NET_LOSS, min(returns) <= -BOOK_LOSS,
                 today.opens.keys() != today.closes.keys(),
                 any(u.status in ("REJECTED", "CANCELLED", "AMEND_REJECTED") for u in net.updates),
                 plan_rejected, volatility is not None and volatility > VOLATILITY)
    flags = tuple(name for name, hit in zip(FLAGS, triggered, strict=True) if hit)
    return Observation(len(window)-1, net_return, returns, tuple(map(float, weights.sum(axis=1))),
                       volatility, contributions, flags, bool(flags))
