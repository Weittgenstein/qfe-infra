"""QAH's bounded research task. The host, not the planner, grades archived evidence."""
from typing import Literal

import pandas as pd

from .experiments import Registry
from .experiments.archive import canonical, digest
from .experiments.multiplicity import block_tests
from .lab.contract import Strict

FACTORS = ("REV_5", "MOM_20", "MOM_252_21")
VERDICTS = ("inconclusive", "supported", "contradicted")
TEST = dict(block_size=6, draws=999, seed=73, alpha=.05, min_days=20)


class ResearchTask(Strict):
    dataset: Literal["synthetic_42", "synthetic_107", "synthetic_211"] = "synthetic_42"
    direction: Literal["positive", "negative"] = "positive"
    horizon: Literal[1, 5] = 5

    def choices(self):
        return tuple(f"{factor}/{self.horizon}" for factor in FACTORS)

    def plan(self, primary):
        if primary not in self.choices():
            raise ValueError("Primary not in task")
        return dict(version="research.v1", primary=primary, **self.model_dump(),
                    statistic="validation_rank_ic", correction="holm", test=TEST.copy(),
                    stop="six trials then six replays", holdout="sealed")


def verdict(effect, adjusted, direction):
    if effect is None or adjusted > TEST["alpha"] or effect == 0:
        return "inconclusive"
    return "supported" if (effect > 0) == (direction == "positive") else "contradicted"


def audit(tools, summary):
    """Use verified Phase 13 daily series, including null columns for failed members."""
    plan = summary["preregistration"]
    task = ResearchTask(**summary["task"])
    db = Registry(tools._root)
    key = summary["experiment_id"]
    spec, engine = db.inputs(key)
    days = engine.panel.sessions
    runs = db.history(key)
    events = tools.events()
    pairs = [(f, h) for f in FACTORS for h in (1, 5)]
    if (plan != task.plan(plan["primary"]) or canonical(plan) != spec["hypothesis"]
            or spec["data_seed"] != int(task.dataset.split("_")[1])
            or [(t["factor"], t["horizon"]) for t in spec["trials"]] != pairs
            or spec["split"] != dict(train_end="2021-09-10", validation_end="2021-12-03", embargo=2)
            or spec["costs"]["round_trip_bps"] != 10 or spec["input_sha256"] != summary["input_sha256"]
            or days[-1].date().isoformat() != spec["split"]["validation_end"]
            or spec["calendar"][-1] <= spec["split"]["validation_end"]
            or len(events) != summary["calls"] or sum(e["attempts"] for e in events) != 12
            or any(e["operation"] not in ("declare", "show", "run", "replay") for e in events)
            or len(runs) != 12 or summary["attempts"] != 12 or len(db.catalog()) != 1):
        raise ValueError("Research plan, budget or holdout mismatch")
    index = days[days > pd.Timestamp(spec["split"]["train_end"], tz="UTC")]
    family = pd.DataFrame(index=index, columns=[f"{f}/{h}" for f, h in pairs], dtype=float)
    records = []
    for number, (name, first, replay) in enumerate(zip(family, runs[:6], runs[6:], strict=True), 1):
        if (first["number"] != number or replay["number"] != number or first["mode"] != "run"
                or replay["mode"] != "replay" or replay["reference_id"] != first["id"]
                or not replay["matched"] or first["outcome_hash"] != replay["outcome_hash"]):
            raise ValueError("Incomplete or unmatched family")
        if first["status"] == "succeeded":
            table = db.daily(key, first["id"]).xs("validation")
            dates = table.index.get_level_values("datetime")
            if (not dates.is_unique or not dates.isin(index).all() or table.maturity.isna().any()
                    or not (table.maturity <= days[-1]).all()
                    or not (days.get_indexer(table.maturity) - days.get_indexer(dates) == pairs[number-1][1]+1).all()):
                raise ValueError("Unverified label dates")
            family.loc[dates, name] = table.rank_ic.to_numpy()
        elif first["status"] != "failed" or first["outcome"].get("error") != "TrialFailure":
            raise ValueError("Unexpected trial failure")
        records.append(dict(candidate=name, reference=first["id"], replay=replay["id"],
                            outcome=first["outcome_hash"], reason=first["outcome"].get("reason")))
    tests = block_tests(family, **TEST)
    for record in records:
        name = record["candidate"]
        values = family[name].dropna()
        record.update(days=len(values), mean=float(values.mean()) if len(values) else None,
                      p_holm=float(tests.loc[name, "p_holm"]))
    primary = next(row for row in records if row["candidate"] == plan["primary"])
    conclusion = verdict(primary["mean"], primary["p_holm"], task.direction)
    return dict(family=records, decision=conclusion, primary=primary, archived_through=str(days[-1].date()),
                holdout="sealed", plan_sha256=digest(plan), attempt_count=len(runs))


class ResearchPolicy:
    """Deterministic planning control. Consume only the same observation as a model."""
    def decide(self, state):
        from .qah import Decision
        if state.actions == VERDICTS:
            action = verdict(state.effect, state.adjusted, state.direction)
        elif "remaining" in state.actions:
            action = "remaining"
        else:
            action = state.actions[0]
        return Decision(action=action, tokens=0)


def start_research(root, model, *, task=ResearchTask(), **options):
    from .qah import create_mission
    return create_mission(root, model, research=task, **options)


def run_research(root, model, **options):
    from .qah import resume_mission
    return resume_mission(root, start_research(root, model, **options), model)
