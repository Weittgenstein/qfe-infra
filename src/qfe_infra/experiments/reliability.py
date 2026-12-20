"""Fixed-family Sharpe diagnostics on the Phase 13 validation prefix only."""
from dataclasses import asdict, dataclass
import json
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .._reports import save_tables
from ..research import chronological_split
from .archive import canonical, checksum, digest, verify_table
from .factors import FactorTrial
from .registry import _exclusive, _now, _results


@dataclass(frozen=True)
class ReliabilityPlan:
    """Lengths are in sessions except blocks and HAC lags (sampled returns)."""
    embargo: int = 2
    groups: int = 3
    minimum: int = 3
    min_days: int = 20
    round_trip_bps: float = 10.
    blocks: int = 8
    lags: int = 5
    alpha: float = .05
    paths: int = 500
    seed: int = 2501
    rho: float = .5
    ar: float = .3

    def __post_init__(self):
        for name, low, high in (("embargo", 0, 10000), ("groups", 2, 10000),
                                ("minimum", 2, 10000), ("min_days", 1, 100000),
                                ("blocks", 4, 12), ("lags", 0, 1000),
                                ("paths", 1, 10000), ("seed", 0, 2**32-2)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Invalid {name}")
        if self.blocks % 2:
            raise ValueError("Expected even blocks")
        for name in ("round_trip_bps", "alpha", "rho", "ar"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"Invalid {name}")
        if not (0 <= self.round_trip_bps < 10000 and 0 < self.alpha < .5
                and 0 <= self.rho < 1 and -1 < self.ar < 1):
            raise ValueError("Invalid costs, significance or null dependence")

    def settings(self):
        return {k: getattr(self, k) for k in
                ("embargo", "groups", "minimum", "min_days", "round_trip_bps")}


def _design(days, trials, train_end, validation_end, plan, preregistration):
    if not isinstance(plan, ReliabilityPlan) or not 2 <= len(trials) <= 512 or not all(
            isinstance(t, FactorTrial) for t in trials):
        raise ValueError("Declare a reliability plan and 2–512 factor trials")
    if len({t.factor for t in trials}) != len(trials) or len({t.horizon for t in trials}) != 1:
        raise ValueError("Require distinct factor names on one common horizon")
    if preregistration is not None and not isinstance(preregistration, dict):
        raise ValueError("Expected a JSON preregistration")
    h = trials[0].horizon
    split = chronological_split(days, train_end=train_end, validation_end=validation_end,
                                horizon=h, embargo=plan.embargo)
    pos = np.flatnonzero(split.eq("validation"))[::h]
    # At signal t the previous sampled outcome matures at t+1. Purge
    # until the last fitted observation matures at or before t-1-embargo.
    gap = ceil((plan.embargo + 2) / h)
    n = len(pos)
    if (n < 4 * plan.blocks or plan.lags >= n or gap > n // plan.blocks * (plan.blocks // 2) - 4
            or split.eq("train").sum() < plan.min_days or split.eq("validation").sum() < plan.min_days):
        raise ValueError("Insufficient sessions for the declared design")
    schedule = pd.DataFrame(dict(signal=split.index[pos], entry=split.index[pos+1],
                                 maturity=split.index[pos+h+1]))
    protocol = dict(
        kind="validation_reliability_v1", plan=asdict(plan), trials=len(trials),
        horizon=h, return_series="net_top_nonoverlap_zero_cash_rate",
        missing="withhold_entire_family", selection="validation_sharpe",
        trial_adjustment="all_declared", validation_observations=n,
        comparison="trailing_half_vs_first", null_model="gaussian_equicorrelated_ar1",
        uncertainty="bartlett", blocked_prefix_trim=n % plan.blocks,
        schedule_sha256=digest(schedule.astype(str).values.tolist()),
        walk_forward_gap=gap, holdout="sealed",
        nulls=dict(iid=dict(seed=plan.seed, rho=0., ar=0.),
                   dependent=dict(seed=plan.seed+1, rho=plan.rho, ar=plan.ar)),
        preregistration=preregistration,
    )
    return protocol, schedule


def declare(db, panel, trials, *, hypothesis, train_end, validation_end, plan=ReliabilityPlan(),
            source_kind="panel", data_seed=None, preregistration=None, expressions=None):
    """Bind the ordered family, calendar, estimands and nulls before the first trial."""
    trials = tuple(trials)
    protocol, _ = _design(panel.sessions, trials, train_end, validation_end, plan, preregistration)
    if max(plan.minimum, plan.groups) > len(panel.symbols):
        raise ValueError("Cross-sectional minimum exceeds universe")
    return db.declare(panel, trials, hypothesis=hypothesis, train_end=train_end,
                      validation_end=validation_end, expressions=expressions, source_kind=source_kind,
                      data_seed=data_seed, protocol=protocol, **plan.settings())


def _read_design(spec):
    protocol = spec.get("protocol", {})
    if protocol.get("kind") != "validation_reliability_v1":
        raise ValueError("Expected a Phase 25 declaration")
    plan = ReliabilityPlan(**protocol["plan"])
    expected, schedule = _design(
        spec["calendar"], [FactorTrial(**t) for t in spec["trials"]], spec["split"]["train_end"],
        spec["split"]["validation_end"], plan, protocol["preregistration"])
    settings = dict(**spec["metrics"], min_days=spec["min_days"], embargo=spec["split"]["embargo"],
                    round_trip_bps=spec["costs"]["round_trip_bps"])
    if canonical(protocol) != canonical(expected) or settings != plan.settings():
        raise ValueError("Protocol differs from registered experiment")
    return plan, schedule

def _references(db, key, spec):
    history = db.history(key)
    first, _ = _results(history)
    if (len(first) != len(spec["trials"]) or any(r["status"] != "succeeded" for r in first.values())
            or any(r["matched"] is False for r in history)):
        raise ValueError("Withholding statistics for an incomplete, failed or mismatched family")
    replay = {}
    for run in history:
        if run["mode"] != "replay" or run["status"] in ("interrupted", "running"):
            continue
        original = first[run["number"]]
        if (run["matched"] is not True or run["reference_id"] != original["id"]
                or run["outcome_hash"] != original["outcome_hash"]):
            raise ValueError("Invalid replay reference")
        replay.setdefault(run["number"], run["id"])
    if first.keys() != replay.keys():
        raise ValueError("Missing full-family replay")
    refs = []
    for i in range(1, len(first)+1):
        row = first[i]
        verify_table(db.root / "daily", row["outcome"]["daily_sha256"])
        refs.append(dict(number=i, original_id=row["id"], replay_id=replay[i],
                         outcome_sha256=row["outcome_hash"]))
    return refs


def _returns(db, key, spec, refs, schedule):
    values = {}
    for ref, trial in zip(refs, spec["trials"], strict=True):
        name = trial["factor"]
        daily = db.daily(key, ref["original_id"]).xs(("validation", name), level=("split", "factor"))
        rows = daily.reindex(schedule.signal)
        if (not (rows.maturity.array == schedule.maturity.array).all()
                or not np.isfinite(rows.net_top).all() or (rows.available < spec["metrics"]["minimum"]).any()
                or not rows.paired.eq(rows.available).all()):
            raise ValueError("Missing or misdated validation evidence on the fixed schedule")
        values[name] = rows.net_top.to_numpy()
    return pd.DataFrame(values, index=pd.DatetimeIndex(schedule.maturity))


def _analyse(spec, plan, schedule, returns):
    from .diagnostics import calibrate, diagnostics

    protocol = spec["protocol"]
    settings = dict(blocks=plan.blocks, lags=plan.lags, trials=protocol["trials"],
                    embargo=protocol["walk_forward_gap"], alpha=plan.alpha)
    result = diagnostics(returns, as_of=pd.Timestamp(spec["split"]["validation_end"], tz="UTC"),
                         **settings)
    tables = dict(schedule=schedule, returns=returns)
    for name in ("cscv", "walk_forward", "scores"):
        tables[name] = pd.DataFrame(result.pop(name))
    simulations = {}
    for scenario, parameters in protocol["nulls"].items():
        sim = calibrate(periods=len(returns), candidates=len(returns.columns), paths=plan.paths,
                        **settings, **parameters)
        tables[f"null_{scenario}"] = pd.DataFrame(sim.pop("paths"))
        simulations[scenario] = sim
    return result, simulations, tables


def _manifest(folder):
    if not folder.is_dir() or folder.is_symlink() or any(
            not p.is_file() or p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Missing or invalid reliability report")
    return {p.name: checksum(p) for p in folder.iterdir() if p.name != "manifest.json"}


def _pin(db, key):
    with db._db() as conn:
        return conn.execute("SELECT * FROM reliability_reports WHERE experiment_id=?", (key,)).fetchone()


def verify_frozen(db, key, *, expected_sha256=None):
    """Read an archived report without running code from its original environment."""
    spec = db.describe(key)
    pin = _pin(db, key)
    if not pin or expected_sha256 is not None and pin["manifest_sha256"] != expected_sha256:
        raise ValueError("Missing or mismatched reliability report pin")
    folder = db.root / "reliability" / key / pin["manifest_sha256"]
    manifest = dict(files=_manifest(folder), published_at=pin["published_at"])
    if (digest(manifest) != pin["manifest_sha256"] or not (folder / "manifest.json").is_file()
            or (folder / "manifest.json").read_text(encoding="utf-8") != canonical(manifest)):
        raise ValueError("Reliability report checksum mismatch")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    verify_table(db.root / "inputs", spec["input_sha256"])
    if (summary["experiment_id"] != key or summary["declaration"] != spec
            or summary["references"] != _references(db, key, spec)):
        raise ValueError("Unverified reliability references")
    return dict(**summary, manifest_sha256=pin["manifest_sha256"], published_at=pin["published_at"])


def freeze(db, key):
    """Run and reproduce the full family, then publish one immutable validation report."""
    spec = db.describe(key)
    plan, schedule = _read_design(spec)
    root = db.root / "reliability" / key
    root.mkdir(parents=True, exist_ok=True)
    with _exclusive(root / "publish.lock"):
        if _pin(db, key):
            return root / verify_frozen(db, key)["manifest_sha256"]
        db.run(key)
        db.replay(key)
        with _exclusive(db.root / f"{key}.lock"):
            refs = _references(db, key, spec)
            returns = _returns(db, key, spec, refs, schedule)
            result, nulls, tables = _analyse(spec, plan, schedule, returns)
            summary = dict(experiment_id=key, declaration=spec, references=refs, diagnostics=result,
                           nulls=nulls, holdout="sealed", known_through=spec["split"]["validation_end"])
            with TemporaryDirectory(dir=root) as tmp:
                stage = save_tables(Path(tmp), summary, tables)
                files = _manifest(stage)
                # Timestamp the publication transaction only once the report is complete
                # and the writer has acquired the lock. Orphan directories carry no pin.
                with db._db() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    manifest = dict(files=files, published_at=_now())
                    sha = digest(manifest)
                    (stage / "manifest.json").write_text(canonical(manifest), encoding="utf-8")
                    folder = stage.rename(root / sha)
                    conn.execute("INSERT INTO reliability_reports VALUES (?, ?, ?)",
                                 (key, sha, manifest["published_at"]))
            return folder
