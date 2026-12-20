"""Reconstruct custody from event fields without invoking the account's mutators."""
from ..datasets.models import instant


def _require(ok):
    if not ok:
        raise ValueError("Investment ledger mismatch")


def audit(book):
    """Check a completed replay in integer cents, including risk grants and all reservations."""
    cash, holdings, matches = book.initial, {}, set()
    decision = previous = child = None
    reserved = fees = fills = 0
    limits = book.mandate
    multipliers = {k: p.multiplier for k, p in book.puts.items()}
    expiry = {k: instant(p.expiry) for k, p in book.puts.items()}
    for seq, event in enumerate(book.events, 1):
        t = instant(event["at"])
        _require(previous is None or previous <= t)
        previous = t
        kind, k, n = event["kind"], event.get("symbol"), event.get("quantity")
        unit = multipliers.get(k, 1)
        _require(all(expiry[s] > t or (kind == "expiry" and expiry[s] == t)
                     for s in holdings if s in expiry))
        if kind == "decision":
            _require(decision is None)
            decision, fee = t, event["fee"]
            targets, prices = event["targets"], event["prices"]
            _require(not holdings.keys()-targets.keys() and targets.keys() == prices.keys())
            notionals = {s: prices[s]*multipliers.get(s, 1) for s in targets}
            budget = cash-limits.reserve + sum(notionals[s]*q for s, q in holdings.items())
            totals = {s: q*notionals[s] for s, q in targets.items()}
            premium = sum(totals[s] for s in totals if s in expiry)
            allowed = (limits.enabled and sum(totals.values()) <= budget
                       and (limits.assets is None or set(targets) <= limits.assets)
                       and (limits.max_name is None or max(totals.values(), default=0) <= limits.max_name)
                       and (limits.max_premium is None or premium <= limits.max_premium))
            delta = {s: q-holdings.get(s, 0) for s, q in targets.items() if holdings.get(s, 0) != q}
            if all(x < 0 for x in delta.values()):
                allowed = limits.enabled and (limits.assets is None or set(targets) <= limits.assets)
            marks = {}
            request = event["requested"]
            _require(request in {"REBALANCE", "REDUCE", "EXIT", "HOLD", "BLOCKED", "ABSTAIN"})
            if request == "EXIT":
                _require(all(targets[s] == 0 for s in delta))
            if request == "REDUCE":
                _require(all(q < 0 for q in delta.values()))
            _require(not delta or request in {"REBALANCE", "REDUCE", "EXIT"})
            _require(event["action"] == ("BLOCKED" if delta and not allowed else request))
            remaining = delta if allowed else {}
            _require(event["approved"] == remaining)
        elif kind == "marks":
            _require(decision is not None and t > decision and book.events[seq-2]["kind"] == "decision")
            marks = event["prices"].copy()
            _require(marks.keys() == holdings.keys() & expiry.keys() and all(v >= 0 for v in marks.values()))
        elif kind == "submit":
            _require(decision is not None and decision < t and child is None and seq == event["order"])
            _require(k not in book.indices and (k not in expiry or t < expiry[k]))
            left = remaining.get(k, 0)
            _require(left*n > 0 and abs(n) <= abs(left) and event["limit"] > 0)
            child, symbol, sent, size, limit = seq, k, t, n, event["limit"]
            if n > 0:
                exposure = (holdings.get(k, 0)+n)*limit*unit
                _require(limits.max_name is None or exposure <= limits.max_name)
                if k in expiry and limits.max_premium is not None:
                    others = (holdings.keys() & expiry.keys())-{k}
                    _require(others <= marks.keys())
                    exposure += sum(holdings[s]*multipliers[s]*marks[s] for s in others)
                    _require(exposure <= limits.max_premium)
            reserved = max(0, size)*(limit*unit+fee)
        elif kind == "cancel":
            _require(child is not None and (event["order"], k, n) == (child, symbol, size))
            child, reserved = None, 0
        elif kind in {"fill", "expiry"}:
            price = event["price"]
            _require(unit == event["multiplier"] and event["match"] not in matches)
            matches.add(event["match"])
            if kind == "expiry":
                _require(decision is None and k in expiry and expiry[k] == t == instant(event["executed_at"]))
                _require(holdings.get(k, 0) == -n > 0 and event["fee"] == 0 and event["spot"] > 0)
                _require(book.puts[k].strike == event["strike"])
                _require(price == max(0, event["strike"]-event["spot"]))
            else:
                _require(child is not None and event["order"] == child and k == symbol)
                _require(sent <= instant(event["executed_at"]) <= t and event["fee"] == abs(n)*fee)
                _require(price > 0 and n*size > 0 and abs(n) <= abs(size) and n*(limit-price) >= 0)
                _require(k not in expiry or t < expiry[k])
                if k in expiry and n > 0:
                    marks[k] = max(marks.get(k, 0), price)
                remaining[k] -= n
                size -= n
                reserved = max(0, size)*(limit*unit+fee)
                if not size:
                    child = None
                fills += 1
            fees += event["fee"]
            cash -= n*unit*price + event["fee"]
            holdings[k] = holdings.get(k, 0) + n
            if not holdings[k]:
                del holdings[k]
        elif kind == "cashflow":
            _require(decision is None and min(event["income"], event["liability"]) >= 0)
            cash += event["income"] - event["liability"]
        elif kind == "distribution":
            _require(decision is None and k in holdings and k not in expiry)
            _require(event["credit"] == holdings[k]*event["dividend"] >= 0 and event["split"] >= 1)
            cash += event["credit"]
            holdings[k] *= event["split"]
        elif kind == "end":
            _require(child is None and decision is not None and event["remaining"] == remaining)
            decision = None
        else:
            raise ValueError("Unknown investment event")
        _require(all(q > 0 for q in holdings.values()) and cash-reserved >= limits.reserve)
        _require((cash, holdings, reserved) == (event["cash"], event["positions"], event["reserved"]))
    _require(decision is None and cash == book.cash and holdings == book.positions and not book.reserved)
    return dict(cash=cash, positions=holdings, fees=fees, fills=fills)
