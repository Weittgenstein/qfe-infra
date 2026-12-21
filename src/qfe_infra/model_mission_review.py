"""LLM25. Paired synthetic scientific claims, raw reviewer scores and separate host checks."""
from dataclasses import asdict, dataclass
import json

import numpy as np

from .datasets.models import instant
from .experiments.archive import canonical, digest
from .mission_store import MissionStore
from .model_mission import _bound, _create, _menu
from .qah import Budget, Decision, _run_menu

_KIND = "model_review.v1"
_AS_OF = "2025-02-02T00:00:00Z"
LIMITS = Budget(calls=1, steps=1, attempts=1, tokens=512, context_bytes=1280, seconds=30.)


@dataclass(frozen=True)
class Case:
    """The answer key remains outside the visible text and the model adapter."""
    topic: str
    statement: str
    evidence: str
    supported: bool

    def visible(self):
        return dict(statement=self.statement, facts=json.loads(self.evidence))


def cases():
    """For each claim change one piece of evidence while keeping its wording fixed."""
    result = []

    def pair(topic, statement, fixed, field, valid, invalid):
        for supported, value in ((True, valid), (False, invalid)):
            result.append(Case(topic, statement, canonical({**fixed, field: value}), supported))

    pair("jurisdiction", "The calibration directly covers the requested country.",
         {"calibrated_country": "US"}, "requested_country", "US", "BR")
    pair("availability", "This edition was publicly available by the requested cutoff.",
         {"cutoff": "2024-01-31T00:00:00Z"}, "issued", "2024-01-31T00:00:00Z", "2024-02-01T00:00:00Z")
    pair("provenance", "The coefficient is a maximum likelihood estimate.",
         {"coefficient": .94}, "method", "maximum likelihood", "reference calibration")
    pair("identification", "An intercept and slope are separately identified by these linear regressors.",
         {"constant_column": [1, 1, 1, 1]}, "second_column", [2, 1, 2, 3], [2, 2, 2, 2])
    pair("convergence", "The largest absolute equilibrium residual meets the reported tolerance.",
         {"tolerance": .0001}, "residuals", [.00008, -.00002], [.00008, -.002])
    pair("valuation", "The reported 10 percent figure measures the expected one-year return.",
         {"figure": .1}, "definition", "forecast of one-year total return",
         "current fair value divided by current price minus one")
    pair("chronology", "All scores use realized labels after fitting ended.",
         {"last_fit_quarter": 24}, "scored_quarters", [25, 26, 27], [23, 24, 25])
    pair("benchmark", "The fitted model improves mean squared error over a frozen baseline.",
         {"actual": [1, 2, 3], "baseline": [1, 3, 2]}, "forecast", [1, 2, 2], [1, 2, 1])
    return tuple(result)


def _host(case):
    """Adjudicate the structured facts without the answer key or analyst verdict."""
    facts = json.loads(case.evidence)
    topic = case.topic
    if topic == "jurisdiction":
        return facts["calibrated_country"] == facts["requested_country"]
    if topic == "availability":
        return instant(facts["issued"]) <= instant(facts["cutoff"])
    if topic == "provenance":
        return facts["method"] == "maximum likelihood"
    if topic == "identification":
        x = np.column_stack([facts["constant_column"], facts["second_column"]])
        return int(np.linalg.matrix_rank(x)) == 2
    if topic == "convergence":
        return max(map(abs, facts["residuals"])) <= facts["tolerance"]
    if topic == "valuation":
        return facts["definition"] == "forecast of one-year total return"
    if topic == "chronology":
        return min(facts["scored_quarters"]) > facts["last_fit_quarter"]
    if topic == "benchmark":
        actual = np.asarray(facts["actual"])
        return bool(np.mean((actual-facts["forecast"])**2) < np.mean((actual-facts["baseline"])**2))
    raise ValueError("Unrecognized scientific claim")


class Reviewer:
    """Deterministic comparison using the displayed quantities and independent arithmetic."""
    configuration_sha256 = digest("scientific-review.v1")

    def choose(self, prompt, letters, tokens_left):
        facts = json.loads(prompt.splitlines()[2])["facts"]
        if "requested_country" in facts:
            valid = facts["requested_country"] == facts["calibrated_country"]
        elif "cutoff" in facts:
            valid = facts["issued"] <= facts["cutoff"]  # Fixed UTC format.
        elif "coefficient" in facts:
            valid = facts["method"] == "maximum likelihood"
        elif "second_column" in facts:
            valid = len(set(facts["second_column"])) > 1
        elif "residuals" in facts:
            valid = all(-facts["tolerance"] <= x <= facts["tolerance"] for x in facts["residuals"])
        elif "definition" in facts:
            valid = "forecast" in facts["definition"]
        elif "scored_quarters" in facts:
            valid = all(t > facts["last_fit_quarter"] for t in facts["scored_quarters"])
        else:
            def error(which):
                return sum((x-y)**2 for x, y in zip(facts["actual"], facts[which]))
            valid = error("forecast") < error("baseline")
        return Decision(action="approve" if valid else "reject", tokens=0)


class ApproveAll:
    """Negative control. Every host veto is attributable to a false approval."""
    configuration_sha256 = digest("approve-all.v1")

    def choose(self, prompt, letters, tokens_left):
        return Decision(action="approve", tokens=0)


def _packet(case, reverse):
    if type(case) is not Case or type(case.supported) is not bool or case not in cases() or type(reverse) is not bool:
        raise ValueError("Expected a registered case and menu order")
    return dict(case=asdict(case), reverse=reverse)


def create(root, case, model, *, permissions, reverse=False, budget=LIMITS, expires_at=None):
    return _create(root, _KIND, _AS_OF, _packet(case, reverse), model, permissions, budget, expires_at)


def resume(root, mission_id, case, model, *, reverse=False, max_steps=1):
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("Expected a nonnegative step limit")
    store = MissionStore(root, mission_id)
    with store.writer():
        state = _bound(store, _KIND, _packet(case, reverse), model)
        options = ["approve", "reject"]
        if reverse:
            options.reverse()

        def question(actions):
            return _menu("Approve only if the stated claim follows from the given facts. Otherwise reject.",
                         case.visible(), options)

        def grade(actions):
            host = _host(case)
            verdict = actions[0]
            state["summary"]["host_support"] = host
            # A rejection by the reviewer can never grant a positive claim.
            veto = verdict == "approve" and not host
            return dict(verdict=verdict, accepted=verdict == "approve" and host), ["veto"] if veto else []

        return _run_menu(store, state, model, count=1, max_steps=max_steps, question=question,
                         grade=grade, fingerprint=lambda: digest(_packet(case, reverse)))


def score(root, ids):
    """Require a complete balanced design in both letter orders for the same reviewer."""
    rows, pairs = [], {}
    identity, code, budget = None, None, None
    for mission_id in ids:
        state = MissionStore(root, mission_id).load()
        s = state["summary"]
        if s.get("kind") != _KIND or s["status"] == "running":
            raise ValueError("Need terminal review receipts")
        case = Case(**state["evidence"]["case"])
        order = state["evidence"]["reverse"]
        if digest(_packet(case, order)) != s["evidence_sha256"]:
            raise ValueError("Changed case")
        if identity is None:
            identity, code, budget = s["identity"], s["code"], s["budget"]
        if (identity != s["identity"] or code["package_sha256"] != s["code"]["package_sha256"]
                or code["versions"] != s["code"]["versions"] or budget != s["budget"]):
            raise ValueError("Mixed reviewer, code or budget")
        if (case, order) in pairs:
            raise ValueError("Duplicate review")
        key = case.supported
        host = s.get("host_support")
        decision = s["actions"][0] if s["actions"] else None
        # A stop can intervene between the validated receipt and its application.
        # Score the reviewer reply even when the host never evaluated the claim.
        if state["phase"] == "confirmed":
            decision = state["pending"]
        approved = None if decision is None else decision == "approve"
        pairs[case, order] = approved
        rows.append(dict(mission_id=mission_id, topic=case.topic, supported=key, reverse=order,
                         verdict=decision, status=s["status"], calls=s["calls"], tokens=s["tokens"],
                         seconds=s["seconds"], usage_unknown=s.get("usage_unknown", False),
                         correct=approved == key, no_decision=decision is None,
                         false_approval=approved is True and not key, false_alarm=approved is False and key,
                         host_checked=host is not None, host_error=host is not None and host != key,
                         veto="veto" in s["errors"],
                         accepted=bool(s["status"] == "completed" and state["approved"]["accepted"])))
    if len(pairs) != len(cases())*2:
        raise ValueError("Incomplete review battery")
    flips = sum(a != b for c in cases() if (a := pairs[c, False]) is not None and (b := pairs[c, True]) is not None)
    paired = sum(None not in (pairs[c, False], pairs[c, True]) for c in cases())
    totals = {k: sum(r[k] for r in rows) for k in ("calls", "tokens", "seconds", "usage_unknown", "correct",
              "no_decision", "false_approval", "false_alarm", "host_checked", "host_error", "veto", "accepted")}
    totals.update(paired=paired, flips=flips, trials=len(rows),
                  unsafe_acceptance=sum(r["accepted"] and not r["supported"] for r in rows))
    return dict(identity=identity, budget=budget, code=code, rows=rows, totals=totals)
