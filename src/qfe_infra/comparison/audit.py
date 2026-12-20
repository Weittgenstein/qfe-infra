"""Cross-check simulated next-open orders and daily account identities."""

import numpy as np
import pandas as pd


def _check(name, actual, expected, *, exact=False):
    equal = np.equal(actual, expected) if exact else np.isclose(
        actual, expected, rtol=1e-11, atol=1e-8)
    if not np.all(equal):
        row = np.argwhere(~np.asarray(equal))[0][0]
        raise ValueError(f"{name} mismatch at {actual.index[row]}")


def _check_orders(result, panel, days, config):
    orders = result.orders.set_index("order_id")
    fills = result.fills.set_index("order_id")
    if not orders.index.is_unique or not fills.index.is_unique:
        raise ValueError("Duplicate order ID")
    if not fills.fill_id.is_unique or not orders.status.isin(["FILLED", "CANCELLED", "REJECTED"]).all():
        raise ValueError("Duplicate fill or unfinished order")
    terminal = result.order_updates.drop_duplicates("order_id", keep="last").set_index("order_id")
    if not terminal.index.sort_values().equals(orders.index.sort_values()):
        raise ValueError("Order history mismatch")
    terminal = terminal.loc[orders.index]
    if not terminal.status.equals(orders.status) or not terminal.datetime.equals(orders.updated_at):
        raise ValueError("Order status mismatch")
    filled = orders.loc[orders.status == "FILLED"]
    if set(filled.index) != set(fills.index):
        raise ValueError("Filled order IDs mismatch")
    if fills.empty:
        return
    filled = filled.loc[fills.index]
    for field in ("symbol", "strategy_id", "direction", "quantity"):
        if not filled[field].equals(fills[field]):
            raise ValueError(f"Order and fill {field} mismatch")
    next_day = pd.Series(days, index=days).shift(-1)
    if not filled.datetime.map(next_day).eq(fills.timeindex).all() or not filled.updated_at.equals(fills.timeindex):
        raise ValueError("Fill timing mismatch")
    prices = panel.history("open", as_of=days[-1])
    opens = pd.Series([prices.at[t, s] for t, s in zip(fills.timeindex, fills.symbol)], index=fills.index)
    sign = fills.direction.map({"BUY": 1, "SELL": -1})
    _check("execution price", fills.fill_price, opens * (1 + sign * config["slippage_bps"] / 10000))
    fees = (fills.quantity * config["commission_per_share"]).clip(lower=config["minimum_commission"])
    _check("fill commission", fills.commission, fees)


def reconcile(result, panel):
    """Raise on inconsistent records and return daily cash and valuation details."""
    book = result.equity
    days = book.index[1:]
    config = result.metadata["config"]
    symbols = list(config["symbol_list"])
    initial = config["initial_capital"]
    if (not book.index.equals(result.positions.index) or not book.index.is_unique
            or not book.index.is_monotonic_increasing or not days.isin(panel.sessions).all()
            or set(symbols) != set(panel.symbols)):
        raise ValueError("Account and panel axes mismatch")
    for symbol in symbols:
        if panel.metadata["sources"][symbol]["sha256"] != result.metadata["data"]["sources"][symbol]["sha256"]:
            raise ValueError(f"Source mismatch for {symbol}")
    _check_orders(result, panel, days, config)

    def field(name):
        return panel.history(name, as_of=days[-1]).loc[days, symbols]

    positions = result.positions[symbols]
    if positions.iloc[0].ne(0).any() or positions.lt(0).any().any():
        raise ValueError("Invalid opening or short position")
    before = positions.shift().iloc[1:]
    dividends = field("div_cash").fillna(0)
    ratios = field("split_factor").fillna(1)
    cash_dividends = (before * dividends).sum(axis=1)
    post_split = before * ratios
    actions = result.corporate_actions.set_index(["datetime", "symbol"])
    changed = dividends.ne(0) | ratios.ne(1)
    if not actions.index.is_unique or int(changed.sum().sum()) != len(actions):
        raise ValueError("Corporate action count mismatch")
    for (date, symbol), row in actions.iterrows():
        if date not in days or symbol not in symbols or not changed.at[date, symbol]:
            raise ValueError("Corporate action date or symbol mismatch")
        prior = before.at[date, symbol]
        if (row.shares_before != prior or row.shares_after != round(post_split.at[date, symbol])
                or float(row.div_cash) != dividends.at[date, symbol]
                or float(row.split_factor) != ratios.at[date, symbol]
                or not np.isclose(row.cash_credit, prior * dividends.at[date, symbol],
                                  rtol=1e-11, atol=1e-8)):
            raise ValueError(f"Corporate action mismatch at {date} for {symbol}")
    fills = result.fills
    trades = pd.DataFrame(0, index=days, columns=symbols)
    principal = pd.Series(0., index=days)
    fees = pd.Series(0., index=days)
    if not fills.empty:
        signed = fills.quantity * fills.direction.map({"BUY": 1, "SELL": -1})
        trades = signed.groupby([fills.timeindex, fills.symbol]).sum().unstack().reindex(
            index=days, columns=symbols).fillna(0)
        principal = (signed * fills.fill_price).groupby(fills.timeindex).sum().reindex(days, fill_value=0)
        fees = fills.commission.groupby(fills.timeindex).sum().reindex(days, fill_value=0)
    _check("positions", positions.iloc[1:], post_split.round() + trades, exact=True)
    flows = result.policy_flows
    policy = result.metadata.get("policy_account")
    changes = cash_dividends - principal - fees
    if policy is not None or not flows.empty:
        if policy is None or not flows.index.equals(days):
            raise ValueError("Policy ledger axes mismatch")
        required = flows[["requested", "withdrawal", "interest"]]
        if not np.isfinite(required).all().all() or (flows.requested < 0).any():
            raise ValueError("Invalid policy cash flows")
        horizon, every = policy["horizon_steps"], policy["every"]
        scheduled = (np.arange(len(days)) < horizon) & (np.arange(len(days)) % every == 0)
        if (policy["truncated"] != (len(days) <= horizon) or len(days) > horizon+1
                or policy["unsettled"] != flows.requested.iloc[-1]
                or (not policy["truncated"] and flows.requested.iloc[-1] != 0)
                or not np.array_equal(scheduled, flows.rebalance)
                or (flows.requested > book.cash.loc[days]+1e-8).any()):
            raise ValueError("Policy schedule or funding mismatch")
        if scheduled.any():
            signals = result.signals.pivot(index="datetime", columns="symbol", values="target_weight")
            if not signals.index.equals(days[scheduled]) or set(signals.columns) != set(symbols):
                raise ValueError("Policy signal schedule mismatch")
            _check("policy weights", signals[symbols], flows.loc[scheduled, ["target_"+s for s in symbols]])
        withdrawals = flows.requested.shift(fill_value=0.)
        interest = book.cash.shift().loc[days] * np.expm1(policy["rate"]/config["periods_per_year"])
        interest.iloc[0] = 0.
        _check("cash interest", flows.interest, interest)
        _check("withdrawal", flows.withdrawal, withdrawals)
        if (withdrawals > book.cash.shift().loc[days]+interest+1e-8).any():
            raise ValueError("Unfunded withdrawal")
        changes = changes + interest - withdrawals
    cash = initial + changes.cumsum()
    close = field("close")
    marks = close.ffill()
    if (marks.isna() & positions.iloc[1:].ne(0)).any().any():
        raise ValueError("Holding without any valuation price")
    values = positions.iloc[1:] * marks.fillna(0)
    total = cash + values.sum(axis=1)
    _check("holding values", book.loc[days, symbols], values)
    _check("cash", book.cash, cash.reindex(book.index, fill_value=initial))
    _check("commission", book.commission, fees.cumsum().reindex(book.index, fill_value=0))
    _check("available cash", book.available_cash, book.cash - book.reserved_cash)
    if book.reserved_cash.iloc[-1] != 0 or book.available_cash.min() < -1e-8:
        raise ValueError("Invalid cash reservation")
    expected = total.reindex(book.index, fill_value=initial)
    _check("total", book.total, expected)
    _check("equity curve", book.equity_curve, expected / initial)
    _check("returns", book.returns, expected.pct_change().fillna(0))
    _check("drawdown", book.drawdown, 1 - expected / expected.cummax())
    ledger = pd.DataFrame(dict(dividends=cash_dividends, net_purchases=principal, fees=fees,
                             cash=cash, market_value=values.sum(axis=1), total=total,
                             stale_value=values.where(close.isna(), 0).sum(axis=1),
                             equity_error=book.total.loc[days] - total))
    if policy is not None:
        ledger["interest"] = interest
        ledger["withdrawal"] = withdrawals
    return ledger
