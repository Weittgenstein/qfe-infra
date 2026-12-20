"""LLM17. Serial execution of a sealed two-review, one-arbitration DAG."""
import json
from pathlib import Path
import re
from time import time
from uuid import uuid4

from .agent_discovery import LABELS, NAMES, RULE, SCENARIOS
from .experiments.archive import canonical, digest
from .experiments.registry import _exclusive
from .mission_clock import start_timer
from .mission_store import MissionStore
from .qah import Decision

STAGES = ("first", "second", "arbitrate")
OWNERS = ("author", "reviewer", "arbiter")
LETTERS = dict(zip("ABCD", LABELS, strict=True))
SLOTS = len(NAMES) * len(SCENARIOS)
CALLS = len(STAGES) * SLOTS
CONTEXT = 512
TOKENS = CALLS * CONTEXT


class Rule:
    """A deterministic reader of the same numeric prompt as a GGUF adapter."""
    sha256 = digest("research_team.rule.v1")

    def choose(self, prompt, letters, tokens_left):
        votes = []
        for line in prompt.splitlines():
            if not line.startswith("Sample "):
                continue
            sample = json.loads(line.removeprefix("Sample "))
            if sample["family_failed"]:
                return Decision(action="withheld", tokens=0)
            if not sample["testable"] or sample["p_holm"] > .05 or not sample["mean_ic"]:
                votes.append("inconclusive")
            else:
                votes.append("supported" if sample["mean_ic"] > 0 else "refuted")
        if len(votes) not in (1, 2):
            raise ValueError("Invalid sample count")
        return Decision(action=votes[0] if len(set(votes)) == 1 else "inconclusive", tokens=0)


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _sample(row, i, failed):
    mean, p, testable = row["mean_ic"], row["p_holm"], row["testable"]
    success = row["status"] == "succeeded"
    if (row["name"] != NAMES[i] or (row["window"], row["direction"]) != RULE[i]
            or type(row["window"]) is not int or type(row["direction"]) is not int
            or row["status"] not in ("succeeded", "failed") or row["family_failed"] is not failed
            or type(testable) is not bool or type(p) not in (int, float) or not 0 <= p <= 1
            or (success and (type(mean) not in (int, float) or not -1 <= mean <= 1))
            or (not success and (mean is not None or testable or p != 1))
            or not _sha(row["outcome_sha256"])):
        raise ValueError("Invalid trial evidence")
    verdict = "inconclusive"
    if failed:
        verdict = "withheld"
    elif testable and p <= .05 and mean != 0:
        verdict = "supported" if mean > 0 else "refuted"
    if verdict != row["verdict"]:
        raise ValueError("Incorrect single-sample verdict")
    # Only these four host-validated fields can enter model context.
    return dict(family_failed=failed, mean_ic=mean, testable=testable, p_holm=p)


def _cases(pairs):
    """Check the shape and conclusions of the host's independently verified evidence."""
    if set(pairs) != set(SCENARIOS):
        raise ValueError("Incomplete scenario set")
    cases, inputs, experiments, receipts = [], set(), set(), set()
    for scenario, (_, _, seeds) in SCENARIOS.items():
        pair = pairs[scenario]
        samples = []
        for key, seed in zip(STAGES[:2], seeds, strict=True):
            sample = pair[key]
            trials = sample["trials"]
            failed = any(r["status"] == "failed" for r in trials)
            if (len(trials) != len(NAMES) or type(sample["seed"]) is not int or sample["seed"] != seed
                    or not _sha(sample["experiment"]) or not _sha(sample["input_sha256"])
                    or sample["input_sha256"] in inputs or sample["experiment"] in experiments
                    or (sample["pin"] is not None if failed else not _sha(sample["pin"]))):
                raise ValueError("Invalid or reused experiment")
            inputs.add(sample["input_sha256"])
            experiments.add(sample["experiment"])
            for r in trials:
                for attempt in (r["original"], r["replay"]):
                    if type(attempt) is not int or attempt <= 0 or attempt in receipts:
                        raise ValueError("Invalid or reused trial receipt")
                    receipts.add(attempt)
            samples.append([_sample(row, i, failed) for i, row in enumerate(trials)])
        if len(pair["replication"]) != len(NAMES):
            raise ValueError("Missing replication")
        for i, name in enumerate(NAMES):
            labels = [pair[k]["trials"][i]["verdict"] for k in STAGES[:2]]
            expected = labels[0] if labels[0] == labels[1] else "inconclusive"
            if "withheld" in labels:
                expected = "withheld"
            check = pair["replication"][i]
            if (check["name"] != name or list(check["evidence"]) != labels
                    or check["verdict"] != expected):
                raise ValueError("Incorrect replication verdict")
            cases.append(dict(scenario=scenario, name=name, evidence=labels, expected=expected,
                              samples=[s[i] for s in samples]))
    return cases


def _prepare(pairs, team, model_sha256):
    if type(team) is not bool or not _sha(model_sha256):
        raise ValueError("Expected mode and model identity")
    try:
        cases = _cases(pairs)
        plan = dict(version="research_team.v1", mode="team" if team else "single",
                    model_sha256=model_sha256, evidence_sha256=digest(pairs),
                    trials=2*SLOTS, replays=2*SLOTS, call_limit=CALLS, token_limit=TOKENS)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Malformed paired evidence") from exc
    return cases, plan


def _request(plan, mission_id, cases, log, pos):
    """Parents are receipt digests. An independent second review has no parent."""
    stage, i = divmod(pos, SLOTS)
    team = plan["mode"] == "team"
    parents = []
    if stage == 2:
        parents = [log[i], log[SLOTS+i]]
    elif stage == 1 and not team:
        parents = [log[i]]
    votes = ["ABCD"[LABELS.index(d["action"])] for d in parents]
    if stage == 2:
        task = (f"Review votes = {votes[0]} and {votes[1]}. Check both samples yourself. "
                "If either family failed, withhold. Otherwise differing sample verdicts "
                "mean inconclusive. Matching verdicts stand.")
        samples = cases[i]["samples"]
    else:
        task = (f"Prior vote = {votes[0] if votes else 'X'} (X means hidden). "
                "Judge only the sample below.")
        samples = [cases[i]["samples"][stage]]
    data = "\n".join("Sample " + canonical(s) for s in samples)
    menu = "\n".join(f"{k}. {v}" for k, v in LETTERS.items())
    prompt = (f"<|im_start|>user\n{task}\nFor each sample, withhold on family failure. "
              "If untestable, p_holm > 0.05 or zero mean_ic, choose inconclusive. "
              "Otherwise positive mean_ic supports and negative mean_ic refutes.\n"
              f"{data}\n{menu}\nChoose one letter.<|im_end|>\n<|im_start|>assistant\n")
    claim = dict(task_id=f"{mission_id}/{pos}", stage=STAGES[stage], slot=i,
                 owner=OWNERS[stage] if team else "single", plan_sha256=digest(plan),
                 prompt_sha256=digest(prompt), parents=[r["receipt_sha256"] for r in parents])
    return claim, prompt


def _receipt(claim, action=None, tokens=None, error="unconfirmed"):
    response = dict(action=action, tokens=tokens, error=error)
    return dict(claim=claim, **response, receipt_sha256=digest(dict(**claim, **response)))


def _usage_valid(usage, sha):
    return type(usage) is int and (usage == 0 if sha == Rule.sha256 else 1 <= usage <= CONTEXT)


def _infer(worker, prompt, sha):
    try:
        result = worker.choose(prompt, LETTERS.copy(), CONTEXT)
    except Exception:
        return None, None, "inference_error"
    if type(result) is not Decision:
        return None, None, "invalid_result"
    usage = getattr(result, "tokens", None)
    if not _usage_valid(usage, sha):
        return None, None, "invalid_usage"
    action = getattr(result, "action", None)
    if type(action) is not str or action not in LABELS:
        return None, usage, "invalid_action"
    return action, usage, None


def _store(root):
    ledger = Path(root)/"ledger"
    if ledger.is_symlink() or not ledger.is_dir():
        raise ValueError("Expected a private ledger")
    paths = list(ledger.iterdir())
    if len(paths) != 1:
        raise ValueError("Missing or ambiguous mission ledger")
    return MissionStore(paths[0].parent, "m_"+paths[0].name)


def _checked(store, cases, plan):
    state = store.load()
    summary, log = state["summary"], state["decisions"]
    if (state["plan"] != plan or summary["steps"] != len(log) or len(log) > CALLS):
        raise ValueError("Changed plan, evidence, model or budget")
    for pos, row in enumerate(log):
        claim, _ = _request(plan, store.mission_id, cases, log, pos)
        action, usage, error = row["action"], row["tokens"], row["error"]
        if (canonical(row) != canonical(_receipt(claim, action, usage, error))
                or error and pos != len(log)-1
                or error not in (None, "unconfirmed", "inference_error", "invalid_result",
                                 "invalid_usage", "invalid_action")
                or (action is not None if error else action not in LABELS)
                or (usage is None) != (error not in (None, "invalid_action"))
                or usage is not None and not _usage_valid(usage, plan["model_sha256"])):
            raise ValueError("Invalid task receipt")
    return state


def _status(store, state):
    log = state["decisions"]
    if state["summary"]["status"] == "cancelled" or store.cancelled():
        return "cancelled"
    if log and log[-1]["error"]:
        return "inference_failed"
    return "completed" if len(log) == CALLS else "paused"


def _report(state, cases, status):
    log = state["decisions"]
    actions = [r["action"] for r in log] + [None]*(CALLS-len(log))
    results = []
    for i, case in enumerate(cases):
        a, b, decision = actions[i::SLOTS]
        reason = "unanswered"
        if status == "cancelled":
            reason = "cancelled"
        elif decision is not None:
            if decision != case["expected"]:
                reason = "unsupported_conclusion"
            else:
                reason = "abstained" if decision == "withheld" else "admitted"
        results.append(dict(scenario=case["scenario"], name=case["name"], evidence=case["evidence"],
                            expected=case["expected"], answers=[a, b], decision=decision,
                            conflict=None not in (a, b) and a != b, reason=reason, admitted=reason == "admitted"))
    summary = dict(
        slots=SLOTS,
        review_correct=sum(a == e for r in results for a, e in zip(r["answers"], r["evidence"])),
        arbitration_correct=sum(r["decision"] == r["expected"] for r in results),
        conflicts=sum(r["conflict"] for r in results),
        evidence_conflicts=sum(r["evidence"][0] != r["evidence"][1] for r in results),
        all_correct=sum(r["answers"] == r["evidence"] and r["decision"] == r["expected"] for r in results),
        admitted=sum(r["admitted"] for r in results),
        rejected=sum(r["reason"] == "unsupported_conclusion" for r in results),
        abstained=sum(r["reason"] == "abstained" for r in results),
        missing=sum(r["decision"] is None for r in results),
        unsupported=sum(r["decision"] == "supported" != r["expected"] for r in results),
        false_refutations=sum(r["decision"] == "refuted" != r["expected"] for r in results))
    summary["corrected"] = summary["arbitration_correct"]-summary["all_correct"]
    return dict(**state["plan"], mission_id=state["summary"]["mission_id"], status=status,
                mission_seconds=state["summary"].get("work_seconds",
                                                      state["timer"]["spent"] if state["timer"] else None),
                calls=len(log), tokens=sum(r["tokens"] or 0 for r in log),
                tokens_complete=all(r["tokens"] is not None for r in log),
                decisions=[dict(**r["claim"], receipt_sha256=r["receipt_sha256"],
                                action=r["action"], tokens=r["tokens"], error=r["error"])
                           for r in log], results=results, summary=summary)


def audit(root, pairs, *, team, model_sha256):
    """Read the authoritative checkpoint and derive decisions without running a model."""
    cases, plan = _prepare(pairs, team, model_sha256)
    store = _store(root)
    state = _checked(store, cases, plan)
    return _report(state, cases, _status(store, state))


def run(root, pairs, author, reviewer=None, arbiter=None, *, grant=False, max_steps=None):
    """Consume host-verified LLM16 pairs. The private directory belongs to one arm only."""
    if grant is not True:
        raise PermissionError("No research review grant")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
        raise ValueError("Expected a non-negative step limit")
    team = reviewer is not None or arbiter is not None
    workers = (author, reviewer, arbiter) if team else (author,)
    sha = getattr(author, "sha256", None)
    if (len({id(getattr(w, "llm", w)) for w in workers}) != len(workers)
            or any(not callable(getattr(w, "choose", None)) or getattr(w, "sha256", None) != sha
                   or (type(w) is Rule) != (sha == Rule.sha256) for w in workers)):
        raise ValueError("Expected distinct adapters with identical model fingerprints")
    cases, plan = _prepare(pairs, team, sha)
    root = Path(root)
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    lock = root/"scheduler.lock"
    fresh = not lock.exists()
    with _exclusive(lock):
        if fresh and not (root/"ledger").exists():
            store = MissionStore(root/"ledger", "m_"+uuid4().hex, create=True)
            state = dict(start=time(), timer=start_timer(), plan=plan, decisions=[],
                         summary=dict(mission_id=store.mission_id, steps=0, status="running"))
            store.save(state, "planned", plan=plan)
        else:
            store = _store(root)
            state = _checked(store, cases, plan)
        log = state["decisions"]
        stop = CALLS if max_steps is None else min(CALLS, len(log)+max_steps)
        while len(log) < stop and _status(store, state) == "paused":
            pos = len(log)
            claim, prompt = _request(plan, store.mission_id, cases, log, pos)
            worker = workers[pos//SLOTS if team else 0]
            # A crash after this commit consumes the slot. No automatic reissue.
            log.append(_receipt(claim))
            state["summary"]["steps"] = len(log)
            store.save(state, "claimed", claim=claim)
            if store.cancelled():
                # Cancellation won before invocation. Retain the intent in the event log only.
                log.pop()
                state["summary"]["steps"] = len(log)
                break
            log[-1] = _receipt(claim, *_infer(worker, prompt, sha))
            store.save(state, "settled", receipt=log[-1])
        status = _status(store, state)
        if status != "paused" and state["summary"]["status"] == "running":
            # An audit can already observe cancellation. Do not add time to the
            # last task receipt when a later reconnect merely seals the ledger.
            state["summary"]["work_seconds"] = state["timer"]["spent"] if state["timer"] else None
            state["summary"]["status"] = status
            # MissionStore also resolves cancellation racing the terminal commit.
            store.save(state, "terminal", status=status)
        return _report(state, cases, _status(store, state))
