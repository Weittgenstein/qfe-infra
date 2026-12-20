"""LLM11. Explicitly authorized, event-driven portfolio decisions on dedicated paper accounts."""
from functools import partial
from time import time

from pydantic import ValidationError

from .mission_clock import elapsed
from .mission_store import MissionStore
from .paper.ledger import request_key, require
from .paper.operations import Grant, _create, _execute, _Halt, _Worker
from .portfolio_mission import DEFAULT, Intent, _adapter, infer_allocation
from .qah import Budget, _Stop


def _authorization(paper_orders):
    if paper_orders is not True:
        raise PermissionError("Separate autonomous paper order authorization required")


def _strategy(model, budget):
    if budget.calls or budget.attempts:
        raise ValueError("Paper agents cannot request research permissions")
    return dict(kind="agent", adapter=_adapter(model), budget=budget.model_dump())


def start_paper(root, model, *, grant: Grant, paper_orders=False, budget=DEFAULT):
    _authorization(paper_orders)
    budget = Budget.model_validate(budget.model_dump())
    return _create(root, grant, _strategy(model, budget))


class _Agent(_Worker):
    def __init__(self, *args, model, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model
        self.budget = Budget.model_validate(self.s["strategy"]["budget"])

    def check(self, frame=None):
        super().check(frame)
        if not 0 <= elapsed(self.state, time()) < self.budget.seconds:
            raise _Halt("budget_exhausted")

    def validate(self):
        super().validate()
        try:
            tokens = sum(Intent.model_validate(r.get("intent")).tokens for r in self.state["decisions"])
        except ValidationError:
            raise _Halt("invalid_checkpoint") from None
        require(self.s["tokens_complete"] and self.s["tokens"] == tokens <= self.budget.tokens
                and self.s["steps"] <= self.budget.steps, "model budget")

    def choose(self, ctx, frame):
        request = request_key(self.s["mission_id"], frame, ctx)
        try:
            intent = infer_allocation(self.model, ctx, request, self.budget, self.store,
                                      self.state, lambda: self.check(frame))
        except _Stop as exc:
            raise _Halt(str(exc)) from None
        return intent.rule, dict(intent=intent.model_dump())


def resume_paper(root, mid, model, deliveries=(), *, paper_account=None, paper_orders=False,
                 process=True, as_of=None, lose_reply=False):
    """Reconcile before any new model call. A host can always use operations.stop without a model."""
    _authorization(paper_orders)
    bound = MissionStore(root, mid).load()["summary"].get("strategy", {})
    if bound.get("kind") != "agent":
        raise PermissionError("Expected an autonomous paper mission")
    strategy = _strategy(model, Budget.model_validate(bound["budget"]))
    return _execute(root, mid, deliveries, paper_account=paper_account, process=process, as_of=as_of,
                    lose_reply=lose_reply, worker=partial(_Agent, model=model), strategy=strategy)
