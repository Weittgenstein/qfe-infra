"""LLM17. Compare a single worker and a three-role scheduler on one frozen research panel."""
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from . import agent_discovery as discovery, research_team as team
from .experiments import Registry, reliability
from .experiments.archive import canonical, checksum, digest, revision
from .experiments.multiplicity import block_tests
from .experiments.registry import _exclusive
from .qah import LocalModel
from .research_code import formula


def _exact(ic):
    """All 2**9 common flips. A terminal six-day block remains on the original calendar."""
    if ic.shape != (86, 3) or not np.isfinite(ic).all():
        raise ValueError("Incomplete paired validation panel")
    blocks = np.add.reduceat(ic, np.arange(0, 86, 10), axis=0)
    signs = np.asarray(list(product((-1, 1), repeat=len(blocks))))
    observed = abs(blocks.sum(axis=0))
    p = (abs(signs @ blocks) >= observed-1e-12).mean(axis=0)
    order = p.argsort()
    adjusted = np.empty(3)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order]*[3, 2, 1]))
    return adjusted


def _design(identities):
    return dict(version="team_study.v1", revision=revision(), models=identities,
                family=discovery.RULE, scenarios=discovery.SCENARIOS, holdout="sealed",
                primary="exhaustive joint sign flips, Holm within complete family",
                blocks=9, block_size=10, alpha=.05, sensitivity=discovery.TEST,
                trials=24, replays=24, slots=team.SLOTS, calls=team.CALLS, tokens=team.TOKENS,
                model_seed=42, temperature=0, modes=["single", "team"])


def _prepare(folder, plan):
    (folder/"plan.json").write_text(canonical(plan))
    db = Registry(folder/"registry")
    keys = {case: [discovery._declare(db, discovery.RULE, case, seed, digest(plan), 0)
                   for seed in seeds] for case, (_, _, seeds) in discovery.SCENARIOS.items()}
    (folder/"declarations.json").write_text(canonical(keys))
    frozen = {case: [discovery._evaluate(db, key) for key in batch] for case, batch in keys.items()}
    (folder/"samples.json").write_text(canonical(frozen))
    (folder/"receipt.json").write_text(canonical(dict(plan=digest(plan), samples=digest(frozen),
                                                     declarations=digest(keys))))


def _read_sample(db, key, case, seed, plan_hash, sample):
    """Reconstruct each review from the registry. No trial, code execution or model call."""
    spec, engine = db.inputs(key)
    protocol = spec["protocol"]
    pre = protocol["preregistration"]
    rho, train, _ = discovery.SCENARIOS[case]
    full = case != "short"
    pin = sample["pin"]
    if (sample["experiment"] != key or sample["input_sha256"] != spec["input_sha256"]
            or spec["data_seed"] != seed or sample["seed"] != seed or spec["source"]["rho"] != rho
            or protocol["holdout"] != "sealed" or len(engine.panel.sessions) != 240
            or pre["plan_sha256"] != plan_hash or pre["scenario"] != case
            or pre["family"] != list(map(list, discovery.RULE))
            or len(sample["trials"]) != 3 or (not full and pin is not None)):
        raise ValueError("Inconsistent evidence scope")
    if full:
        if not pin or reliability.verify_frozen(db, key, expected_sha256=pin)["holdout"] != "sealed":
            raise ValueError("Missing validation pin")
    history = db.history(key)
    if len(history) != 6:
        raise ValueError("Unexpected trial count")
    daily = np.full((240-train-4, 3), np.nan)
    records = []
    for i, (name, (w, direction), item) in enumerate(zip(
            discovery.NAMES, discovery.RULE, sample["trials"], strict=True)):
        run, replay = history[i], history[i+3]
        receipt = item["program"]
        if (run["mode"] != "run" or run["number"] != i+1 or replay["number"] != i+1
                or replay["mode"] != "replay" or replay["matched"] is not True
                or run["id"] != replay["reference_id"] or run["id"] != item["original"]
                or replay["id"] != item["replay"] or run["outcome_hash"] != replay["outcome_hash"]
                or run["outcome_hash"] != item["outcome_sha256"] or run["status"] != item["status"]
                or item["status"] != ("failed" if not full and i == 2 else "succeeded")
                or receipt["isolated"] is not True or receipt["status"] != "ok"
                or receipt["source_sha256"] != sha256(formula(direction).encode()).hexdigest()
                or receipt["rows"] != (240-w)*9 or not 0 <= receipt["max_error"] <= 1e-12):
            raise ValueError("Invalid trial, replay or isolated program")
        table = discovery._replicate(db, key, run, engine.panel, spec, w, direction)
        mean = None
        if table is not None:
            if not table.index.equals(engine.panel.sessions[train+2:-2]):
                raise ValueError("Different scoring dates")
            daily[:, i] = table.rank_ic.to_numpy()
            mean = float(table.rank_ic.mean())
        if (item["mean_ic"] != mean or type(item["family_failed"]) is not bool or item["family_failed"] == full
                or (item["name"], item["window"], item["direction"]) != (name, w, direction)):
            raise ValueError("Unverified trial statistic")
        records.append(dict(name=name, window=w, direction=direction, status=run["status"],
                            family_failed=not full, original=run["id"], replay=replay["id"],
                            outcome_sha256=run["outcome_hash"], mean_ic=mean))
    # Keep the deliberately failed family out of inference. Reproduce LLM16's
    # randomized sensitivity before substituting the LLM17 primary statistic.
    check = block_tests(pd.DataFrame(daily), **discovery.TEST)
    for i, item in enumerate(sample["trials"]):
        test = check.iloc[i]
        expected = discovery._verdict(full, item["mean_ic"], test.testable, test.p_holm)
        if (item["p_holm"] != test.p_holm or item["testable"] != test.testable
                or item["verdict"] != expected or item["days"] != test.days):
            raise ValueError("Unverified sensitivity result")
    adjusted = _exact(daily) if full else np.ones(3)
    for item, p in zip(records, adjusted, strict=True):
        item.update(p_holm=float(p), testable=full,
                    verdict=discovery._verdict(full, item["mean_ic"], full, p))
    return dict(experiment=key, input_sha256=spec["input_sha256"], seed=seed, pin=pin, trials=records)


def evidence(folder, plan):
    """Check the immutable input bundle before granting the scheduler a bounded view."""
    folder = Path(folder)

    def read(name):
        return json.loads((folder/f"{name}.json").read_text())

    samples, keys = read("samples"), read("declarations")
    if (canonical(read("plan")) != canonical(plan)
            or read("receipt") != dict(plan=digest(plan), samples=digest(samples), declarations=digest(keys))
            or samples.keys() != keys.keys() or samples.keys() != discovery.SCENARIOS.keys()):
        raise ValueError("Changed team evidence or design")
    db = Registry(folder/"registry")
    if len(db.catalog()) != 8:
        raise ValueError("Unexpected research family count")
    pairs = {}
    for case, (_, _, seeds) in discovery.SCENARIOS.items():
        a, b = (_read_sample(db, k, case, seed, digest(plan), sample)
                for k, seed, sample in zip(keys[case], seeds, samples[case], strict=True))
        pairs[case] = dict(first=a, second=b, replication=discovery._pair(a, b))
    return pairs


def _workers(model, fingerprint, group):
    workers = [team.Rule() if model is None else LocalModel(model) for _ in range(3 if group else 1)]
    if any(w.sha256 != fingerprint for w in workers):
        raise ValueError("Model file changed")
    return workers


def _run_arm(path, pairs, model, sha, group, steps):
    start = perf_counter()
    # Keep a second reference outside the arm so losing the whole subdirectory
    # cannot reset a partially spent task to a new, empty ledger.
    anchor = path.with_suffix(".mission")
    if anchor.exists():
        previous = team.audit(path, pairs, team=group, model_sha256=sha)
        if anchor.read_text() != previous["mission_id"]:
            raise ValueError("Changed arm identity")
        if previous["status"] != "paused":
            return dict(previous, invocation_seconds=perf_counter()-start)
    try:
        workers = _workers(model, sha, group)
    except (ImportError, RuntimeError, OSError, ValueError):
        return dict(mode="team" if group else "single", status="unavailable", model_sha256=sha)
    if not anchor.exists():
        initial = team.run(path, pairs, *workers, grant=True, max_steps=0)
        with anchor.open("x") as f:
            f.write(initial["mission_id"])
    result = team.run(path, pairs, *workers, grant=True, max_steps=steps)
    if result != team.audit(path, pairs, team=group, model_sha256=sha):
        raise ValueError("Team audit mismatch")
    return dict(result, invocation_seconds=perf_counter()-start)


def study(root, *, models=(), grant=False, resume=None, max_steps=None):
    """One paired comparison per model. Resume only at a completed evidence boundary."""
    if grant is not True:
        raise PermissionError("No execution and research review grant")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
        raise ValueError("Expected nonnegative step limit")
    files = [None, *(Path(p) for p in models)]
    hashes = [team.Rule.sha256, *(checksum(p) if p.is_file() else None for p in files[1:])]
    plan = _design(hashes)
    folder = Path(resume) if resume is not None else Path(root)/uuid4().hex
    if resume is None:
        folder.mkdir(mode=0o700, parents=True)
    elif not (folder/"receipt.json").is_file():
        raise ValueError("Cannot resume without completed evidence")
    with _exclusive(folder/"study.lock"):
        if resume is None:
            _prepare(folder, plan)
        else:
            # A documentation-only commit need not invalidate a paused mission.
            # Keep its original Git metadata. Registry.inputs also checks code and versions.
            saved = json.loads((folder/"plan.json").read_text())
            for field in ("commit", "dirty"):
                plan["revision"][field] = saved["revision"][field]
        pairs = evidence(folder, plan)
        sha = digest(pairs)
        results = []
        for i, (model, fingerprint) in enumerate(zip(files, hashes, strict=True)):
            single, group = [_run_arm(folder/f"{i}-{mode}", pairs, model, fingerprint, mode == "team", max_steps)
                             for mode in plan["modes"]]
            completed = single["status"] == group["status"] == "completed"
            equal = (completed and single["calls"] == group["calls"] == team.CALLS
                     and single["tokens"] == group["tokens"] and single["tokens_complete"]
                     and group["tokens_complete"])
            results.append(dict(model=i, single=single, team=group, matched_cost=equal,
                                correct_delta=(group["summary"]["arbitration_correct"]
                                               - single["summary"]["arbitration_correct"]) if equal else None))
        if digest(evidence(folder, plan)) != sha:
            raise ValueError("Changed evidence during review")
        report = dict(plan_sha256=digest(plan), evidence_sha256=sha, results=results)
        if any(r["model"] and r["single"]["status"] != "unavailable" for r in results):
            report["llama_cpp_python"] = version("llama-cpp-python")
        temp = folder/".report.tmp"
        temp.write_text(canonical(report))
        temp.replace(folder/"results.json")
    return folder
