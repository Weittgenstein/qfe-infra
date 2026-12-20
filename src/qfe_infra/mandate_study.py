"""LLM18. One year of local paper supervision, renewal and handover on a fixed tape."""
from datetime import timedelta

from .experiments.archive import digest
from .paper.account import Account
from .paper.drill import replay_ticks, run_due
from .paper.ledger import require
from .paper.market import USD
from .paper_management import reconcile, review, start, verify
from .qah import Budget

SESSIONS = 252
INTERVAL = 6*3600
RENEWAL = timedelta(days=28)
LIFETIME = timedelta(days=35)
BUDGET = Budget(steps=32, calls=0, attempts=0, seconds=1800, tokens=16384)


def _authorize(account, task, now):
    return account.authorize(task, expires_at=now+LIFETIME, max_orders=32, max_order_atoms=42_000*USD,
                             paper_orders=True, as_of=now)


def _check_handover(root, account, model, previous, current):
    """The previous task must fail with both its former and its successor's authority."""
    mid, prior = previous
    before = account.status()
    for grant in (prior, current):
        try:
            review(root, mid, account, model, mandate=grant, paper_orders=True)
        except PermissionError:
            require(account.status() == before, "revoked task changed the account")
        else:
            raise ValueError("Revoked task allowed to review a close")


def run_study(root, model, *, paper_account, paper_orders=False, snapshot=None):
    """Use a new, dedicated account. Only the host advances timers or changes permissions."""
    if paper_orders is not True:
        raise PermissionError("Separate paper agent authorization required")
    events = tuple(replay_ticks(snapshot, SESSIONS))
    if len(events) != 2*SESSIONS or not events[0].prices:
        raise ValueError("Expected 252 complete paper sessions with a priced opening")
    symbol = events[0].prices[0][0]
    account = Account.create(root, paper_account, clock="replay")
    mids, reviews, denied, skipped = [], [], [], []
    outage, idle, reconciled = 0, 0, 0
    try:
        origin = events[0].at-timedelta(seconds=1)
        account.supervise(INTERVAL, as_of=origin)
        permit = _authorize(account, "primary", origin)
        mids.append(start(root, account, model, mandate=permit, symbol=symbol,
                          budget=BUDGET, paper_orders=True))
        due = origin+RENEWAL
        for event in events:
            day, now = (event.seq+1)//2, event.received_at
            opening = event.kind == "open"
            if day == 68 and opening:
                account.supervise(INTERVAL, as_of=now)
            elif not 61 <= day <= 67:
                # Interleave host callbacks by timestamp, even over weekends.
                while permit and due <= now:
                    run_due(account, due)
                    used = account.status().used
                    permit = account.renew(permit, expires_at=due+LIFETIME, paper_orders=True, as_of=due)
                    require(account.status().used == used, "renewal reset the order budget")
                    due += RENEWAL
                run_due(account, now)
            if opening and day in (68, 156):
                permit = _authorize(account, "relief" if day == 68 else "successor", now)
                due = now+RENEWAL
                mids.append(start(root, account, model, mandate=permit, symbol=symbol,
                                  budget=BUDGET, paper_orders=True))
            receipt = account.advance(event)
            if day == 61 and opening:
                previous = mids[-1], permit
                permit = None
            if not permit:
                require(not receipt.state.mandate and not receipt.state.working, "unfenced interruption")
                if opening:
                    outage += int(day <= 67)
                    idle += int(day > 150)
            if opening:
                continue
            if day in (68, 156):
                _check_handover(root, account, model, previous, permit)
                denied.append(day)
            if day < 10 or day % 5:
                continue
            if not permit:
                skipped.append(day)
                continue
            result = review(root, mids[-1], account, model, mandate=permit, paper_orders=True,
                            defer_confirmation=not reconciled)
            reviews.append(day)
            if result["outcome"] == "pending":
                account = Account(root, paper_account)
                confirmed = account.status()
                resolution = reconcile(root, mids[-1], account)
                require(resolution["outcome"] == "recovered" and account.status() == confirmed,
                        "missing confirmation or changed paper ledger")
                reconciled += 1
            if day == 150:
                account.revoke(permit)
                previous = mids[-1], permit
                permit = None
    finally:
        final = account.stop().state

    result = verify(root, mids, paper_account=paper_account, expected_checksum=account.verify())
    audit = result["audit"]
    require(result["steps"] == len(reviews) == 47 and skipped == [65, 155]
            and (outage, idle) == (7, 5) and denied == [68, 156]
            and reconciled == int(audit["orders"] > 0) and audit["ticks"] == len(events)
            and final.supervision.breaches == 1, "incomplete annual paper study")
    return dict(result, source="historical" if snapshot is not None else "synthetic",
                tape_sha256=digest([e.model_dump(mode="json") for e in events]),
                symbol=symbol, sessions=SESSIONS, units_per_usd=USD, review_days=reviews,
                skipped_days=skipped, outage_sessions=outage, unassigned_sessions=idle,
                handover_checks=denied, denied_reviews=2*len(denied), reconciled=reconciled,
                budget_per_task=BUDGET.model_dump(), supervision=final.supervision.model_dump(mode="json"),
                recovery_exercised=bool(reconciled), external_confirmations=0)
