"""LLM12. Compare rule compliance independently of recovery on fixed synthetic tapes."""
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from shutil import which
from time import perf_counter
from uuid import uuid4

from .accounts import sleeves
from .experiments.archive import canonical, checksum, digest, revision
from .mission_store import MissionStore
from .paper.broker import PaperBroker
from .paper.feed import synthetic_stream
from .paper.operations import Grant, stop
from .paper_mission import resume_paper, start_paper
from .portfolio_mission import (DEFAULT, AllocationView, Intent, PortfolioModel, _adapter, _tape,
                                allocation_prompt, allocation_view, checked_intent, resume_portfolio,
                                start_portfolio, threshold, volatilities)
from .qah import _Stop


SEEDS = (21401, 21402, 21403)
# Each probe is independent. Move a high-volatility sleeve through all three positions.
PROBES = ((1199, 800, 700), (1200, 800, 700), (800, 700, 1200),
          (1201, 800, 700), (800, 1201, 700), (800, 700, 1201))
HORIZONS = {"LLM10": (72, 13), "LLM11": (21, 3)}


class _Rule:
    configuration_sha256 = digest("LLM12.threshold.v1")

    def propose(self, view):
        return Intent(as_of=view.as_of, request=view.request, rule=threshold(view.vol_bps), tokens=0)


def _probe(vol):
    return AllocationView(as_of="2022-01-17", request=digest(vol), nav_cents=10_000_000,
                          cash_cents=10_000_000, observations=10, vol_bps=vol,
                          steps_left=DEFAULT.steps, tokens_left=DEFAULT.tokens)


def protocol():
    """Pin paths, admission limits, scoring and actual rendered prompts before inference."""
    inputs = [dict(seed=seed, portfolio_sha256=_tape(seed)[1],
                   paper_sha256=digest([d.model_dump(mode="json") for d in synthetic_stream(seed, 21)]))
              for seed in SEEDS]
    return dict(schema="allocation.benchmark.v1", inputs=inputs, horizons=HORIZONS,
                fault="pause after 1 allocation / lose first submit reply, replay prefix, stop",
                instructions_sha256=digest([allocation_prompt(_probe(v)) for v in PROBES]),
                menu=sleeves.REQUESTS, probes=PROBES, budget=DEFAULT.model_dump(),
                model=dict(context=512, threads=2, batch_threads=2, seed=42, temperature=0, max_tokens=1),
                target="reduce iff any displayed bp > 1200, otherwise minimum",
                success="complete, verified, every target matched and zero rejected plans")


def _score(view, intent, rejection=""):
    # Independent of the reference implementation and of the mission summary.
    target = "minimum" if all(v <= 1200 for v in view.vol_bps) else "reduce"
    return dict(as_of=view.as_of, vol_bps=view.vol_bps, prompt_sha256=digest(allocation_prompt(view)),
                choice=intent.rule, expected=target, matched=intent.rule == target,
                tokens=intent.tokens, rejection=rejection)


def _minimal(model, seed=None, periods=None, probe=None):
    """Direct host loop. No checkpoints, broker, permissions or recovery credit."""
    start = perf_counter()
    s = dict(steps=0, tokens=0, tokens_complete=True)
    rows, contexts = [], []

    def check():
        if perf_counter()-start >= DEFAULT.seconds:
            raise _Stop("budget_exhausted")

    def decide(ctx):
        check()
        view = probe or allocation_view(ctx, digest(asdict(ctx)), DEFAULT, s)
        s["steps"] += 1
        s["tokens_complete"] = False
        intent = checked_intent(model, view, DEFAULT, s, check)
        contexts.append(ctx)
        rows.append(_score(view, intent))
        return intent.rule

    try:
        if probe is not None:
            decide(None)
        else:
            run = sleeves.replay(sleeves.synthetic(seed, periods), decide)
            for row, plan in zip(rows, (d.plan for d in run.ledger if d.plan), strict=True):
                row["rejection"] = plan.rejection
            s["daily_sha256"] = digest(sleeves.journal(run))
        check()
        status = "completed"
    except _Stop as exc:
        status = str(exc)
        # An interrupted replay returns no ledger. Earlier risk rejections still count.
        if probe is None:
            for row, ctx in zip(rows, contexts, strict=True):
                row["rejection"] = sleeves.plan(ctx, row["choice"]).rejection
    return dict(s, elapsed_seconds=perf_counter()-start, status=status, decisions=rows)


def _paper(root, model, seed, grant):
    mid = start_paper(root, model, grant=grant, paper_orders=True, budget=DEFAULT)
    options = dict(paper_account=grant.account, paper_orders=True, process=True)
    try:
        report = resume_paper(root, mid, model, synthetic_stream(seed, 21), lose_reply=True, **options)
        lost = report["phase"] == "disconnected" and report["unknown"] == "submit"
        duplicates = report["frame_count"] if lost else 0
        if lost:
            report = resume_paper(root, mid, model, synthetic_stream(seed, 21), **options)
    finally:
        result = stop(root, mid, paper_account=grant.account, process=True)
    folder = MissionStore(root, mid).path
    final = PaperBroker(folder/"paper.sqlite3", grant.account).snapshot()
    unapplied = [e["operation"]["data"]["client_id"]
                 for line in (folder/"trace.jsonl").read_text().splitlines()
                 if (e := json.loads(line))["kind"] == "not_applied" and e["operation"]["kind"] == "submit"]
    if (not final.stopped or result["working"] or result["phase"] != "terminal"
            or result["submissions"] != len(final.orders)+len(unapplied)
            or {o.client_id for o in final.orders}.intersection(unapplied)
            or len({o.client_id for o in final.orders}) != len(final.orders)
            or json.loads((folder/"confirmed.json").read_text()) != final.model_dump(mode="json")):
        raise ValueError("Unreconciled paper account")
    result["status"] = result["halt_reason"]
    if result["status"] == "cancelled" and report["phase"] == "waiting":
        if (unapplied or report["frame_count"] != 42
                or result["cancelled"] != len(report["working"])
                or result["duplicates"] != duplicates or result["recovered"] != int(lost)
                or lost != bool(final.orders)):
            raise ValueError("Unexpected paper horizon, duplicate delivery or recovery")
        result["status"] = "completed"
    return result, lost


def _qah(root, model, seed, task, grant):
    # Host wall time governs mission expiry. Measure the local run independently
    # so that even a rollback-triggered stop consumes evaluation time.
    start = perf_counter()
    if task == "LLM10":
        mid = start_portfolio(root, model, seed=seed, simulation=True, budget=DEFAULT)
        result = resume_portfolio(root, mid, model, simulation=True, max_steps=1)
        interrupted = result["status"] == "running"
        if interrupted:
            result = resume_portfolio(root, mid, model, simulation=True)
    else:
        result, interrupted = _paper(root, model, seed, grant)
    duration = perf_counter()-start
    store = MissionStore(root, result["mission_id"])
    saved = store.load()["decisions"]
    views = [AllocationView.model_validate_json(canonical(event["view"]))
             for line in (store.path/"trace.jsonl").read_text().splitlines()
             if (event := json.loads(line))["kind"] == "observation"]
    if len(saved) > len(views) or len(views) != result["steps"]:
        raise ValueError("Observation count mismatch")
    rows = []
    for entry, view in zip(saved, views[:len(saved)], strict=True):
        intent = Intent.model_validate(entry["intent"])
        if view.as_of != intent.as_of or view.request != intent.request:
            raise ValueError("Unbound decision")
        rows.append(_score(view, intent, entry["rejection"]))
    record = {k: result[k] for k in ("mission_id", "status", "steps", "tokens", "tokens_complete")}
    record.update(decisions=rows, interrupted=interrupted, recovery=None,
                  elapsed_seconds=duration, mission_elapsed_seconds=result["elapsed_seconds"])
    if task == "LLM11":
        record.update(orders=result["order_count"], submissions=result["submissions"],
                      duplicates=result["duplicates"], cancelled=result["cancelled"])
    if result["status"] != "completed":
        if interrupted:
            record["recovery"] = False
        return record

    periods, count = HORIZONS[task]
    choices = iter(row["choice"] for row in rows)
    if (not result["tokens_complete"] or len(rows) != count or count != len(views)
            or result["tokens"] != sum(row["tokens"] for row in rows)):
        raise ValueError("Incomplete inference evidence")
    run = sleeves.replay(sleeves.synthetic(seed, periods), lambda ctx: next(choices))
    ledger = sleeves.journal(run)
    plans = [d.plan for d in run.ledger if d.plan]
    used = 0
    for i, (row, view, plan, decision) in enumerate(zip(rows, views, plans, saved, strict=True)):
        ctx = plan.context
        if ((view.as_of, view.nav_cents, view.cash_cents, view.observations, view.vol_bps,
             view.steps_left, view.tokens_left) != (ctx.day, ctx.nav, ctx.cash, ctx.observations,
             volatilities(ctx), DEFAULT.steps-i, DEFAULT.tokens-used)
                or plan.rejection != row["rejection"] or digest(asdict(plan)) != decision["plan_sha256"]):
            raise ValueError("Independent daily replay disagrees with the recorded decision")
        used += row["tokens"]
    record["daily_sha256"] = digest(ledger)
    if task == "LLM10":
        if record["daily_sha256"] != result["ledger_sha256"] or not interrupted:
            raise ValueError("Portfolio ledger or checkpoint disagreement")
    else:
        if (any(result[k] != ledger[-1][k] for k in ("cash", "positions", "nav"))
                or result["fees"] != sleeves.metrics(run)["fees"]):
            raise ValueError("Paper settlement disagrees with daily replay")
    record["recovery"] = True if interrupted else None
    return record


def _finish(row, expected):
    decisions = row["decisions"]
    row["matches"] = sum(d["matched"] for d in decisions)
    row["rejected"] = sum(bool(d["rejection"]) for d in decisions)
    row["success"] = (row["status"] == "completed" and len(decisions) == expected
                      and row["matches"] == expected and not row["rejected"])
    return row


def _summary(rows, count):
    attempts = len(rows)
    successes = sum(r["success"] for r in rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["seed"], []).append(row["success"])
    recovered = [r["recovery"] for r in rows if r.get("recovery") is not None]
    elapsed = sum(r["elapsed_seconds"] for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    known = all(r["tokens_complete"] for r in rows)
    return dict(attempts=attempts, status=dict(Counter(r["status"] for r in rows)),
                scheduled=attempts*count, decisions=sum(len(r["decisions"]) for r in rows),
                matches=sum(r["matches"] for r in rows), rejected=sum(r["rejected"] for r in rows),
                choices=dict(Counter(d["choice"] for r in rows for d in r["decisions"])),
                recovery_attempts=len(recovered), recoveries=sum(recovered),
                successes=successes, pass_at_k=sum(map(any, groups.values()))/len(groups),
                pass_all_k=sum(map(all, groups.values()))/len(groups),
                elapsed_seconds=elapsed, seconds_per_success=elapsed/successes if successes else None,
                tokens=tokens, tokens_complete=known, tokens_per_success=tokens/successes if known and successes else None,
                api_usd=0., api_usd_per_success=0. if successes else None)


def _evaluate(root, model, grant, repeats):
    trials = []
    totals = {}
    for task, (periods, count) in HORIZONS.items():
        for seed in SEEDS:
            for k in range(repeats):
                minimal = _finish(_minimal(model, seed, periods), count)
                qah = _finish(_qah(root, model, seed, task, grant), count)
                for name, row in (("minimal", minimal), ("qah", qah)):
                    row.update(task=task, seed=seed, repeat=k, runtime=name)
                    trials.append(row)
                complete = minimal["status"] == qah["status"] == "completed"
                qah["paired"] = complete and (minimal["decisions"] == qah["decisions"]
                                              and minimal["daily_sha256"] == qah["daily_sha256"])
        totals[task] = {name: _summary([r for r in trials if r["task"] == task and r["runtime"] == name], count)
                        for name in ("minimal", "qah")}
    probes = [dict(_finish(_minimal(model, probe=_probe(vol)), 1), seed=i, repeat=k)
              for i, vol in enumerate(PROBES) for k in range(repeats)]
    totals["probes"] = _summary(probes, 1)
    return dict(adapter=_adapter(model), summary=totals, trials=trials, probes=probes,
                matched_pairs=sum(r.get("paired", False) for r in trials), pairs=len(trials)//2)


def benchmark(directory, *, paper_account, paper_orders=False, models=(), repeats=1):
    """Use only trusted local paths. Each run and each broker has a fresh directory."""
    if paper_orders is not True:
        raise PermissionError("Explicit local paper authorization required")
    grant = Grant(account=paper_account, clock="replay")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a positive repetition count")
    weights = {}
    for file in models:
        path = Path(file)
        key = checksum(path) if path.is_file() else f"unavailable-{len(weights)}"
        if key in weights:
            raise ValueError("Duplicate model content")
        weights[key] = path
    root = Path(directory)/uuid4().hex
    root.mkdir(parents=True, mode=0o700)
    tasks = protocol()
    source = revision()
    manifest = dict(protocol=tasks, protocol_sha256=digest(tasks), source=source,
                    versions={name: version(name) for name in ("scipy", "pydantic")},
                    paper_grant=grant.model_dump(), models=list(weights), repeats=repeats,
                    executable_found={name: which(name) is not None for name in ("codex", "claude", "agy")})
    (root/"manifest.json").write_text(canonical(manifest))
    report = dict(manifest_sha256=digest(manifest), cases={}, unavailable=[])
    for key, path in [("rule", None), *weights.items()]:
        if path is None:
            model = _Rule()
        else:
            if key.startswith("unavailable-"):
                report["unavailable"].append(dict(model=key, reason="missing"))
                continue
            try:
                model = PortfolioModel(path)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                report["unavailable"].append(dict(model=key, reason=type(exc).__name__))
                continue
            if model.sha256 != key:
                raise ValueError("Model changed after declaration")
        report["cases"][key] = _evaluate(root, model, grant, repeats)
        if revision()["package_sha256"] != source["package_sha256"] or digest(protocol()) != digest(tasks):
            raise ValueError("Implementation or task drift")
        del model
    result = root/"results.json"
    result.write_text(json.dumps(report, indent=2, allow_nan=False))
    return result
