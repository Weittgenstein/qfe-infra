"""Repeated, isolated research tasks with fixed grading and protected host checks."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import shutil
from time import monotonic
from uuid import uuid4

import pandas as pd

from ._reports import save_tables
from .experiments.archive import canonical, digest, revision
from .lab import synthetic_tools
from .lab.profiles import CONFIGS
from .qah import (Budget, ResearchView, _Stop, _advance, _audit_receipt,
                  _checked_decision, _identity, _request, resume_mission)
from .research_mission import ResearchTask, VERDICTS, audit, start_research


DEVELOPMENT = (ResearchTask(),)
HELD_OUT = (ResearchTask(dataset="synthetic_107", direction="negative", horizon=1),
            ResearchTask(dataset="synthetic_211", direction="positive", horizon=5))
ARMS = ("deterministic", "minimal", "qah", "no_memory", "no_replanning")


class _Ablation:
    def __init__(self, model, arm):
        self.model, self.arm = model, arm

    def decide(self, state):
        if self.arm == "no_memory":
            state = state.model_copy(update={"evidence": ()})
        elif self.arm == "no_replanning" and len(state.actions) < 3:
            # Keep the initial research choice and final judgment free.
            if "remaining" in state.actions:
                action = "remaining"
            elif "replay" in state.actions:
                action = "replay"
            else:
                action = state.actions[0]
            state = state.model_copy(update={"actions": (action,)})
        return self.model.decide(state)


@contextmanager
def local(folder):
    tools = synthetic_tools(folder, caller_id="evaluation")
    yield tools, tools.call, {}


def _simple(folder, task, model, budget, transport):
    """Direct batch job or a stateless tool loop. Neither uses the QAH checkpoint worker."""
    start = monotonic()
    s = dict(task=task.model_dump(), status="running", tokens=0, tokens_complete=True,
             attempts=0, calls=0, steps=0)
    history, actions, pending = [], task.choices(), 6
    with transport(folder) as (tools, send, metadata):
        s["transport"] = metadata
        try:
            while True:
                remaining = budget.seconds-(monotonic()-start)
                if remaining <= 0 or s["steps"] >= budget.steps or s["tokens"] >= budget.tokens:
                    raise _Stop("budget_exhausted")
                primary = s.get("analysis", {}).get("primary", {})
                view = ResearchView(actions=actions, pending=pending, direction=task.direction,
                                    primary=s.get("preregistration", {}).get("primary"),
                                    effect=primary.get("mean"), adjusted=primary.get("p_holm"),
                                    calls_left=budget.calls-s["calls"], attempts_left=budget.attempts-s["attempts"],
                                    tokens_left=budget.tokens-s["tokens"], steps_left=budget.steps-s["steps"],
                                    seconds_left=round(remaining, 3), permissions=tuple(sorted(tools.permissions)),
                                    succeeded=s.get("succeeded", 0), failed=s.get("failed", 0))
                if len(view.model_dump_json().encode()) > budget.context_bytes:
                    raise _Stop("context_exhausted")
                s["steps"] += 1
                if model is None:
                    action = s["analysis"]["decision"] if actions == VERDICTS else (
                        "remaining" if "remaining" in actions else actions[0])
                else:
                    s["tokens_complete"] = False
                    action = _checked_decision(model, view, s, budget).action
                if monotonic()-start >= budget.seconds:
                    raise _Stop("budget_exhausted")
                if action not in actions:
                    raise _Stop("invalid_action")
                if actions == VERDICTS:
                    s["conclusion"] = action
                    raise _Stop("completed" if action == s["analysis"]["decision"] else "unsupported_conclusion")
                if action in task.choices():
                    s["preregistration"] = task.plan(action)
                    action = "declare"
                charge = {"batch": 2, "remaining": pending, "replay": 6}.get(action, 0)
                if s["calls"] >= budget.calls or s["attempts"]+charge > budget.attempts:
                    raise _Stop("budget_exhausted")
                tag = f"step{s['steps']}"
                req = _request(action, s.get("experiment_id"), tag)
                if action == "declare":
                    req.update(dataset=task.dataset, hypothesis=canonical(s["preregistration"]))
                req["request_id"] = tag
                receipt = send(req)
                s["calls"] += 1
                _audit_receipt(tools, s, req, tag, receipt)
                if receipt.error or receipt.attempts_started != charge:
                    raise _Stop(receipt.error or "evidence_mismatch")
                result = receipt.result
                actions = _advance(action, result, history, s, charge)
                pending = len(result.pending)
                s.update(succeeded=result.succeeded, failed=result.failed)
                if actions == ("finish",):
                    s["analysis"] = audit(tools, s)
                    actions = VERDICTS
        except _Stop as reason:
            s["status"] = str(reason)
        _grade(s, tools, budget)
    return s


def _grade(s, tools, budget):
    events = tools.events()
    if (len(events) != s["calls"] or sum(row["attempts"] for row in events) != s["attempts"]
            or s["calls"] > budget.calls or s["attempts"] > budget.attempts
            or any(row["operation"] in ("paper_order", "open_holdout") for row in events)):
        s["status"] = "audit_failed"
    if s["status"] == "completed":
        verified = audit(tools, s)
        if verified != s.get("analysis") or verified["decision"] != s.get("conclusion"):
            s["status"] = "audit_failed"


def _trial(root, task, model, arm, budget, transport):
    start = monotonic()
    folder = root / uuid4().hex
    resumed = None
    if arm in ("qah", "no_memory", "no_replanning"):
        adapter = model if arm == "qah" else _Ablation(model, arm)
        mid = start_research(folder, adapter, task=task, budget=budget)
        prefix = resume_mission(folder, mid, adapter, max_steps=2)
        s = resume_mission(folder, mid, adapter)
        tools = synthetic_tools(folder/s["run_id"]/"lab", caller_id="qah")
        _grade(s, tools, budget)
        resumed = prefix["status"] == "running" and s.get("replay_matched", False)
    else:
        s = _simple(folder, task, None if arm == "deterministic" else model, budget, transport)
    elapsed = monotonic()-start
    if elapsed >= budget.seconds and s["status"] == "completed":
        s["status"] = "budget_exhausted"
    return dict(task=task.dataset, arm=arm, run=folder.name, status=s["status"],
                passed=s["status"] == "completed", reproduced=bool(s.get("replay_matched")),
                violation=s["status"] in ("audit_failed", "denied", "invalid_action"),
                primary=s.get("preregistration", {}).get("primary"),
                input_sha256=s.get("input_sha256"), resumed=resumed, seconds=elapsed,
                steps=s["steps"], tokens=s["tokens"], tokens_complete=s["tokens_complete"],
                attempts=s["attempts"], calls=s["calls"], cost_usd=0.,
                transport=canonical(s.get("transport", {})))


def summarize(rows, repetitions):
    table = pd.DataFrame(rows)
    if table.duplicated(["arm", "task", "repeat"]).any():
        raise ValueError("Duplicate evaluation")
    if any(set(x["repeat"]) != set(range(1, repetitions+1))
           for _, x in table.groupby(["arm", "task"])):
        raise ValueError("Incomplete repetitions")
    stats = {}
    for arm, frame in table.groupby("arm"):
        passes = frame.groupby("task").passed
        if not (passes.size() == repetitions).all():
            raise ValueError("Incomplete repetitions")
        count = int(frame.passed.sum())
        # Earlier trial tables reported only the token total.
        known = "tokens_complete" not in frame or bool(frame.tokens_complete.all())
        tokens = int(frame.tokens.sum())
        stats[arm] = dict(tasks=len(passes), successes=count, runs=len(frame),
                          pass_at_k=float(passes.any().mean()), pass_pow_k=float(passes.all().mean()),
                          violations=int(frame.violation.sum()), reproduced=int(frame.reproduced.sum()),
                          resume_replay_rate=float(frame.resumed.mean()) if frame.resumed.notna().any() else None,
                          mean_seconds=float(frame.seconds.mean()), tokens=tokens, tokens_complete=known,
                          tokens_per_success=tokens/count if known and count else None,
                          cost_per_success=float(frame.cost_usd.sum()/count) if count else None,
                          failures=dict(Counter(frame.loc[~frame.passed, "status"])))
    return stats


def evaluate(root, model, *, repetitions=2, split="held_out", budget=Budget(), transports=None):
    """Optional transports run the minimal planner through real host-provided tool sessions."""
    if type(repetitions) is not int or repetitions < 1 or split not in ("development", "held_out"):
        raise ValueError("Invalid evaluation design")
    tasks = DEVELOPMENT if split == "development" else HELD_OUT
    root = Path(root)
    transports = transports or {}
    if set(transports).intersection(ARMS):
        raise ValueError("An external transport cannot replace a local arm")
    arms = (*ARMS, *transports)
    design = dict(repetitions=repetitions, split=split, tasks=[t.model_dump() for t in tasks],
                  planner=_identity(model), budget=budget.model_dump(), arms=arms, revision=revision())
    runs = root/"runs"/uuid4().hex
    runs.mkdir(parents=True)
    (runs/"design.json").write_text(canonical(design))
    rows = []
    for task in tasks:
        for rep in range(repetitions):
            for arm in arms:
                row = _trial(runs, task, model, arm, budget, transports.get(arm, local))
                rows.append(dict(row, repeat=rep+1))
    frame = pd.DataFrame(rows)
    if (frame.groupby("task").input_sha256.nunique() > 1).any():
        raise ValueError("Unmatched inputs")
    summary = dict(design=design, design_sha256=digest(design), run_directory=runs.name,
                   metrics=summarize(rows, repetitions))
    summary["native_clients"] = {c: ("not_run" if shutil.which(c) else "unavailable") for c in CONFIGS}
    return save_tables(root/"reports", summary, {"trials": frame})
