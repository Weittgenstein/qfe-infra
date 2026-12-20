"""LLM16. Paired, precommitted proposals and out-of-sample refutations."""
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from .experiments import FactorTrial, Registry, reliability
from .experiments.archive import canonical, checksum, digest, revision
from .experiments.multiplicity import block_tests
from .experiments.replication import independent
from .qah import Decision, LocalModel, _reported_tokens
from .research_code import check, formula, windows
from .universe import MarketPanel

POOLS = ((1, 2), (5, 10), (15, 20))
RULE = ((1, -1), (5, -1), (20, 1))
NAMES = ("FAST", "MEDIUM", "SLOW")
SCENARIOS = {"reversal": (-.6, 150, (1601, 1602)), "persistence": (.6, 150, (1603, 1604)),
             "null": (0., 150, (1605, 1606)), "short": (0., 33, (1607, 1608))}
TEST = dict(block_size=10, draws=999, seed=1616, alpha=.05, min_days=20)
PLAN = reliability.ReliabilityPlan(paths=64, seed=1600, blocks=4, lags=2)
TOKENS = 6144
LABELS = ("supported", "refuted", "inconclusive", "withheld")


def _market(rho, seed):
    """Nine complete names. Opening at the previous close does not advance maturity."""
    r = np.random.default_rng(seed).normal(0., .01, (300, 9))
    for t in range(1, len(r)):
        r[t] += rho*r[t-1]
    days = pd.bdate_range("2020-01-02", periods=300, tz="UTC", name="datetime")
    symbols = pd.Index([f"X{i}" for i in range(9)], name="symbol")
    close = pd.DataFrame(100*np.exp(r.cumsum(axis=0)), index=days, columns=symbols)
    fields = dict(close=close, open=close.shift(1, fill_value=100.))
    for k, v in dict(tradable=True, observed=True, eligible=True, div_cash=0., split_factor=1.).items():
        fields[k] = pd.DataFrame(v, index=days, columns=symbols)
    return MarketPanel(fields, dict(design="llm16_ar_v1", rho=rho))


def _choose(model, log, task, options):
    letters = dict(zip("ABCD", options, strict=True))
    menu = "\n".join(f"{k}. {text}" for k, text in letters.items())
    prompt = f"<|im_start|>user\n{task}\n{menu}\nChoose one letter.<|im_end|>\n<|im_start|>assistant\n"
    remaining = TOKENS - sum(entry["tokens"] for entry in log)
    entry = dict(prompt_sha256=digest(prompt), tokens=0, completed=False)
    log.append(entry)
    if remaining <= 0:
        raise ValueError("Decision budget exhausted")
    choice = model.choose(prompt, letters.copy(), remaining)
    used = _reported_tokens(choice)
    if used is None:
        raise ValueError("Malformed decision")
    entry["tokens"] = used
    if type(choice) is not Decision or not 1 <= used <= remaining:
        raise ValueError("Unverified decision")
    choice = Decision.model_validate(choice)
    if choice.action not in options:
        raise ValueError("Unverified decision")
    entry.update(completed=True, action=choice.action)
    return choice.action


def _propose(model, log):
    if model is None:
        return RULE
    family = []
    for pool in POOLS:
        options = {f"{w} days {kind}": (w, d) for w in pool
                   for d, kind in ((-1, "reversal"), (1, "momentum"))}
        task = ("Propose a signed return with positive next-session cross-sectional Rank IC. "
                "Short-lived reversal competes with trend continuation. No outcomes are available.")
        family.append(options[_choose(model, log, task, options)])
    return tuple(family)


def _declare(db, family, scenario, seed, plan_sha, planner):
    rho, train, seeds = SCENARIOS[scenario]
    if (seed not in seeds or len(family) != 3 or any(
            type(w) is not int or w not in pool or type(d) is not int or d not in (-1, 1)
            for (w, d), pool in zip(family, POOLS, strict=True))):
        raise ValueError("Outside the proposed family or paired calendar")
    panel = _market(rho, seed)
    expressions = {name: ("-" if d < 0 else "") + f"returns(close,{w})"
                   for name, (w, d) in zip(NAMES, family, strict=True)}
    return reliability.declare(
        db, panel, [FactorTrial(name, 1, "rank", None) for name in NAMES],
        hypothesis="Positive validation Rank IC of each signed return",
        train_end=panel.sessions[train-1], validation_end=panel.sessions[239],
        plan=PLAN, source_kind="synthetic", data_seed=seed, expressions=expressions,
        preregistration=dict(plan_sha256=plan_sha, planner=planner, family=family,
                             scenario=scenario, seeds=seeds, test=TEST, correction="holm",
                             require="two concordant full families"))


def _programs(engine, family):
    prices = engine.panel.history("close", as_of=engine.panel.sessions[-1])
    values = engine.compute(list(NAMES), as_of=prices.index[-1])
    receipts = []
    for name, (w, d) in zip(NAMES, family, strict=True):
        target = values[name].unstack("symbol").reindex(index=prices.index, columns=prices.columns)
        receipt = check(formula(d), windows(prices, w), target.iloc[w:].to_numpy().ravel())
        if receipt["status"] != "ok":
            raise ValueError("Isolated signal verification failed: " + receipt["status"])
        receipts.append(receipt)
    return receipts


def _replicate(db, key, run, panel, spec, w, d):
    result = independent(panel, window=w, direction=d, train_end=spec["split"]["train_end"],
                         validation_end=spec["split"]["validation_end"])
    if result["status"] != run["status"]:
        raise ValueError("Independent trial status mismatch")
    if run["status"] == "failed":
        n = result["train_days"]
        expected = dict(status="failed", error="TrialFailure", reason=f"Insufficient train Rank IC dates: {n} < 20")
        if n >= 20 or run["outcome"] != expected:
            raise ValueError("Unexpected trial failure")
        return None
    daily = db.daily(key, run["id"]).droplevel("factor").dropna(subset=["rank_ic"])
    pd.testing.assert_frame_equal(result["daily"], daily[["rank_ic", "net_top", "maturity"]],
                                  rtol=0., atol=1e-12)
    return daily.loc["validation"]


def _verdict(complete, effect, testable, p):
    if not complete:
        return "withheld"
    if not testable or p > TEST["alpha"] or not np.isfinite(effect) or effect == 0:
        return "inconclusive"
    return "supported" if effect > 0 else "refuted"


def _evaluate(db, key):
    spec, engine = db.inputs(key)
    pre = spec["protocol"]["preregistration"]
    family = pre["family"]
    days = engine.panel.sessions
    if len(days) != 240 or spec["protocol"]["holdout"] != "sealed" or db.history(key):
        raise ValueError("Expected fresh, prefix-only experiment")
    rho, train, seeds = SCENARIOS[pre["scenario"]]
    if (spec["source"]["rho"] != rho or spec["data_seed"] not in seeds or pre["test"] != TEST
            or spec["protocol"]["plan"] != asdict(PLAN) or pre["correction"] != "holm"
            or spec["split"]["train_end"] != days[train-1].date().isoformat()
            or spec["trials"] != [asdict(FactorTrial(name, 1, "rank", None)) for name in NAMES]):
        raise ValueError("Unexpected experiment design")
    receipts = _programs(engine, family)
    runs = db.run(key)
    complete = all(r["status"] == "succeeded" for r in runs)
    if complete != (pre["scenario"] != "short"):
        raise ValueError("Unexpected family status")
    pin = None
    if complete:
        # Publication itself performs one full replay.
        pin = reliability.freeze(db, key).name
        reliability.verify_frozen(db, key, expected_sha256=pin)
    else:
        db.replay(key)
    history = db.history(key)
    if len(history) != 6 or history[:3] != runs or any(
            r["mode"] != "replay" or r["matched"] is not True or r["reference_id"] != o["id"]
            or r["outcome_hash"] != o["outcome_hash"]
            for o, r in zip(runs, history[3:], strict=True)):
        raise ValueError("Expected one matching replay per trial")
    calendar = days[train+2:-2]
    ic = pd.DataFrame(np.nan, index=calendar, columns=NAMES)
    records = []
    for i, ((w, d), run) in enumerate(zip(family, runs, strict=True)):
        daily = _replicate(db, key, run, engine.panel, spec, w, d)
        item = dict(name=NAMES[i], window=w, direction=d, original=run["id"], replay=history[i+3]["id"],
                    status=run["status"], reason=run["outcome"].get("reason"), program=receipts[i],
                    outcome_sha256=run["outcome_hash"], mean_ic=None, mean_net_top=None)
        if daily is not None:
            if not daily.index.equals(calendar):
                raise ValueError("Misaligned validation sample")
            ic[NAMES[i]] = daily.rank_ic
            item.update(mean_ic=float(daily.rank_ic.mean()), mean_net_top=float(daily.net_top.mean()))
        records.append(item)
    stats = block_tests(ic, **TEST)
    for item in records:
        row = stats.loc[item["name"]]
        item.update(family_failed=not complete, days=int(row.days), testable=bool(row.testable), p_holm=float(row.p_holm),
                    verdict=_verdict(complete, item["mean_ic"], row.testable, row.p_holm))
    return dict(experiment=key, input_sha256=spec["input_sha256"], pin=pin, seed=spec["data_seed"],
                trials=records)


def _pair(first, second):
    if first["seed"] == second["seed"] or first["input_sha256"] == second["input_sha256"]:
        raise ValueError("Independent replication requires new observations")
    results = []
    for a, b in zip(first["trials"], second["trials"], strict=True):
        if any(a[k] != b[k] for k in ("name", "window", "direction")):
            raise ValueError("Family changed between samples")
        labels = a["verdict"], b["verdict"]
        verdict = "withheld" if "withheld" in labels else labels[0] if labels[0] == labels[1] else "inconclusive"
        results.append(dict(name=a["name"], evidence=labels, verdict=verdict))
    return results


def _interpret(model, log, row):
    if model is None:
        return row["verdict"]
    task = ("Review a positive Rank IC hypothesis. Withhold if any trial failed. Otherwise if untestable "
            "or adjusted p > 0.05 choose inconclusive. A significant positive effect supports and "
            "a significant negative effect refutes. "
            f"Family failed={row['family_failed']}, testable={row['testable']}, "
            f"mean={row['mean_ic']}, adjusted p={row['p_holm']}.")
    return _choose(model, log, task, LABELS)


def _load(path, sha):
    model = LocalModel(path)
    if model.sha256 != sha:
        raise ValueError("Model changed")
    return model


def _review(path, entry, pairs):
    log = entry["decisions"]
    try:
        model = _load(path, entry["model_sha256"]) if path else None
        for pair in pairs.values():
            for row in pair["first"]["trials"]:
                row["answer"] = _interpret(model, log, row)
    except Exception:
        # A missing answer consumes its slot. Never substitute the reference label.
        entry["status"] = "review_failed"
    rows = [r for p in pairs.values() for r in p["first"]["trials"]]
    answers = [r for r in rows if "answer" in r]
    labels = [r["verdict"] for p in pairs.values() for r in p["replication"]]
    return dict(slots=len(rows), answered=len(answers), correct=sum(r["answer"] == r["verdict"] for r in answers),
                unsupported=sum(r["answer"] == "supported" and r["verdict"] != "supported" for r in answers),
                replicated=dict(Counter(labels)),
                null_flags=sum(r["verdict"] in ("supported", "refuted") for r in pairs["null"]["replication"]),
                failed=sum(r["status"] == "failed" for p in pairs.values() for k in ("first", "second")
                           for r in p[k]["trials"]))


def study(root, *, models=(), grant=False):
    """Freeze all proposals and input pairs before observing the first score."""
    if grant is not True:
        raise PermissionError("No discovery and execution grant")
    folder = Path(root)/uuid4().hex
    folder.mkdir(mode=0o700, parents=True)
    db = Registry(folder/"registry")
    paths = [None, *(Path(m) for m in models)]
    planners = []
    for i, path in enumerate(paths):
        start = perf_counter()
        entry = dict(planner=i, status="ready", decisions=[], model_sha256=None)
        if path:
            try:
                sha = checksum(path)
                entry.update(model_sha256=sha, llama_cpp_python=version("llama-cpp-python"))
                entry["family"] = _propose(_load(path, sha), entry["decisions"])
            except Exception:
                entry["status"] = "proposal_unavailable"
        else:
            entry["family"] = RULE
        entry["proposal_seconds"] = perf_counter()-start
        planners.append(entry)
    budget = len(NAMES)*sum(len(seeds) for _, _, seeds in SCENARIOS.values())
    plan = dict(version="agent_discovery.v1", revision=revision(), scenarios=SCENARIOS, pools=POOLS,
                trials=budget, replays=budget, holdout="sealed", test=TEST, reliability=asdict(PLAN),
                required="same Holm verdict on both full families", planners=planners,
                tokens_per_model=TOKENS, model_seed=42, temperature=0)
    plan_sha = digest(plan)
    (folder/"plan.json").write_text(canonical(plan))
    keys = {}
    for entry in planners:
        if entry["status"] == "ready":
            i = entry["planner"]
            keys[i] = {name: [_declare(db, entry["family"], name, s, plan_sha, i) for s in seeds]
                       for name, (_, _, seeds) in SCENARIOS.items()}
    (folder/"declarations.json").write_text(canonical(keys))
    paired = {}
    for i, scenarios in keys.items():
        entry = planners[i]
        start = perf_counter()
        pairs = {}
        for name, (a, b) in scenarios.items():
            first, second = _evaluate(db, a), _evaluate(db, b)
            inputs = (first["input_sha256"], second["input_sha256"])
            if paired.setdefault(name, inputs) != inputs:
                raise ValueError("Planner input paths differ")
            pairs[name] = dict(first=first, second=second, replication=_pair(first, second))
        entry.update(pairs=pairs, trials=budget, replays=budget, evaluation_seconds=perf_counter()-start)
        start = perf_counter()
        entry["summary"] = _review(paths[i], entry, pairs)
        entry["review_seconds"] = perf_counter()-start
        if entry["status"] == "ready":
            entry["status"] = "completed"
    for entry in planners:
        entry["known_tokens"] = sum(d["tokens"] for d in entry["decisions"])
        entry["tokens_complete"] = all(d["completed"] for d in entry["decisions"])
    report = dict(plan_sha256=plan_sha, declarations_sha256=digest(keys), planners=planners)
    (folder/"results.json").write_text(canonical(report))
    return folder
