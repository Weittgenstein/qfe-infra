"""Local reference models. Model data never select executable code or filesystem paths."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..datasets.models import instant
from . import hank, households
from .julia_bridge import _encode
from .structural import array, benchmark, require


# The signed S8/S9 tree. Its artifacts can be checked by the same equations.
# Never infer compatibility from a version number or a partial source match.
_PREVIOUS = {
    "hank": "c6fd5ba2bd2d9070d1444b3c922119735512d9a73f40319b39e3caa2a79884f1",
    "aiyagari": "ae4ac5c5166e4a21c72dc3de76712d7df3005d5b0d0faa37d65ee5f6b44020ac",
    "rbc": "db4e4dd0b56783311570355b684a47238399160bcd11f4fb051110a11296dd84",
}


def catalog():
    """List installed specifications without starting Julia or importing estimators."""
    return {
        "hank": dict(name="hank", version=1, frequency="model period", unit="log nominal policy innovation",
                     description="CE5 finite-life HANK with constrained saving and idiosyncratic risk.",
                     limitations="Two cohorts. No mapping from a model period to an annual mortgage rate."),
        "aiyagari": dict(name="aiyagari", version=1, frequency="year", unit="goods",
                         description="CE2 incomplete markets with two labor states and a borrowing limit.",
                         limitations="Stationary equilibrium. The coarse replication grid truncates wealth."),
        "rbc": dict(name="rbc", version=1, frequency="quarter", unit="percent q/q SAAR",
                    description="CE14 fixed-labor RBC for first-release real GDP growth.",
                    limitations="Fixed measurement noise. Weak persistence evidence in short samples."),
    }


def calibrate(name):
    """Return an independent copy of the L1 calibration, including numerical settings."""
    if name == "hank":
        return hank.calibration()
    if name == "aiyagari":
        return households.calibration()
    if name == "rbc":
        from .estimation import RBC
        from .measurement import calibration
        return calibration(RBC.rhos)
    raise ValueError("Unknown model")


def _sources(name):
    script = {"hank": "hank", "aiyagari": "households", "rbc": "measurement"}[name]
    files = ["reference.py", "structural.py", "julia_bridge.py", script+".py",
             "julia/batch.jl", "julia/"+script+".jl", "julia/Project.toml", "julia/Manifest.toml"]
    if name == "rbc":
        files += ["dsge.py", "estimation.py", "empirical_validation.py", "structural_study.py",
                  "reference_gdp.py", "nowcast.py", "study.py", "../datasets/macro.py"]
    if name == "hank":
        files += ["macro_finance.py", "survey_exposure.py"]
    root = Path(__file__).parent
    return {f: sha256((root/f).read_bytes()).hexdigest() for f in files}


def _digest(value):
    return sha256(_encode(value)).hexdigest()


@dataclass(frozen=True)
class Snapshot:
    """One reproducible solve or fit. Use a separate state for each replay."""

    card: dict
    parameters: dict
    solution: list
    diagnostics: dict | list
    digest: str

    def check(self, *, as_of, parameters=None, name=None):
        """Reject accidental mutation, incompatible solves and future snapshots."""
        cutoff = None if as_of is None else instant(as_of)
        require(_digest(self._payload()) == self.digest, "Snapshot digest mismatch")
        expected = catalog().get(self.card.get("name"))
        require(expected and (name is None or name == expected["name"])
                and all(self.card.get(k) == v for k, v in expected.items()), "Incompatible model card")
        require(self.card["sources"] == _sources(expected["name"])
                or _digest(self.card["sources"]) == _PREVIOUS[expected["name"]], "Incompatible model revision")
        if parameters is not None:
            require(_encode(self.parameters) == _encode(parameters), "Stale solution for requested calibration")
        if self.card["method"] == "benchmark":
            require(self.card["level"] == 1 and _encode(self.parameters) == _encode(calibrate(expected["name"])),
                    "Invalid benchmark identity")
        else:
            require(self.card["level"] in (2, 3) and self.card["available_at"] is not None,
                    "Missing calibration time")
        if self.card["available_at"] is not None:
            require(cutoff is not None and instant(self.card["available_at"]) <= cutoff,
                    "Snapshot unavailable at cutoff")
        return self

    def _payload(self):
        return dict(schema="qfe.reference.v1", card=self.card, parameters=self.parameters,
                    solution=self.solution, diagnostics=self.diagnostics)

    def save(self, path):
        """Write once. Pin the returned digest separately for subsequent imports."""
        payload = self._payload()
        require(_digest(payload) == self.digest, "Snapshot digest mismatch")
        with Path(path).open("xb") as out:
            out.write(_encode(dict(payload, digest=self.digest)))
        return self.digest


def _snapshot(card, parameters, solution, diagnostics):
    # Decouple arrays and nested containers from caller-owned calibrations and older snapshots.
    payload = json.loads(_encode(dict(schema="qfe.reference.v1", card=card, parameters=parameters,
                                      solution=solution, diagnostics=diagnostics)))
    digest = _digest(payload)
    del payload["schema"]
    return Snapshot(**payload, digest=digest)


def _hank_parameters(p):
    ref = hank.calibration()
    require(isinstance(p, dict) and p.keys() == ref.keys() and p["assets"] in ([1], [2], [1, 2])
            and all(type(a) is int for a in p["assets"])
            and all(type(v) in (int, float) for k, v in p.items() if k not in ("assets", "beta", "young", "old"))
            and isinstance(p["beta"], list)
            and type(p["periods"]) is int and p["periods"] >= 2
            and all(p[k] == ref[k] for k in ref if k.endswith("_tol")),
            "Invalid HANK specification or tolerance")
    n = len(p["beta"])
    young, old, beta = array([p["young"], p["old"], p["beta"]], (3, n))
    require(n and np.all((0 < beta) & (beta < 1)) and np.min(old) > 0
            and np.min(young) > 0 and abs((young+old).mean()-1) < 1e-12
            and 0 < p["income_risk"] < 1 and 0 < p["equity_risk"] < 1
            and 0 < p["dividend"] < 1 and 0 <= p["spending"] < 1
            and p["gross"] > 0 and p["shock"] > 0 and p["difference"] > 0
            and 0 <= p["persistence"] < 1, "Invalid household or policy parameters")


def _hank_verify(p, results):
    checks = hank.verify(p, results)
    n = len(p["beta"])
    for result, stats in zip(results, checks, strict=True):
        steady = np.array(result["paths"][0]["agents"])[:n]
        wealth = steady[:, 2] + stats["price"]*steady[:, 3]
        mpc = -_derivatives(p, steady, stats["assets"], stats["price"])[:, 0, 2]
        require(np.all((0 < mpc) & (mpc <= 1+1e-10)), "Invalid cash MPC")
        stats.update(mpc=mpc.tolist(), wealth=wealth.tolist())
    return checks


def _derivatives(p, steady, assets, price):
    """Household-specific consumption and holdings responses before aggregation."""
    if assets == 2:
        from .macro_finance import _derivatives as two_assets
        return two_assets(p, steady, price)
    return np.array([hank._local_derivatives(
        dict(p, **{k: [p[k][i]] for k in ("young", "old", "beta")}), [row], assets, price)
        for i, row in enumerate(steady)])


def specification(name):
    """Parameter meaning, domain and provenance of the default. Grids are solver inputs."""
    source = {"hank": "CE5", "rbc": "CE4 and CE6", "aiyagari": "CE2"}[name]
    fields = {
        "alpha": ("capital elasticity", "(0,1)"), "beta": ("discount factor", "(0,1) per type"),
        "delta": ("depreciation", "(0,1)"), "drift": ("annualized log growth, percent", "finite"),
        "noise_sd": ("measurement standard deviation, annualized log percent", "positive"),
        "transition": ("labor transition probabilities", "positive stochastic 2 by 2"),
        "rhos": ("persistence support", "CE6 fixed grid"),
        "bracket": ("capital per effective worker", "positive increasing pair"),
        "phi_pi": ("policy response to inflation", "finite"), "phi_y": ("output response", "finite"),
        "gross": ("gross bond return", "positive"), "young": ("working endowment", "positive"),
        "old": ("retirement endowment", "positive"), "persistence": ("policy shock persistence", "[0,1)"),
        "shock": ("monetary impulse", "positive"), "dividend": ("dividend share", "(0,1)"),
        "spending": ("government share", "[0,1)"), "income_risk": ("income risk", "(0,1)"),
        "equity_risk": ("equity risk", "(0,1)"), "assets": ("asset menu", "one or two assets"),
        "periods": ("horizon", "integer >= 2"), "difference": ("finite difference step", "positive"),
    }
    return {k: dict(default=v, source=source, meaning=label, domain=domain)
            for k, v in calibrate(name).items()
            for label, domain in [fields.get(k, ("numerical control", "fixed"))]}


def _validate(name, p):
    if name == "hank":
        return _hank_parameters(p)
    base = calibrate(name)
    require(isinstance(p, dict) and p.keys() == base.keys(), "Invalid parameter set")
    for k in ("alpha", "beta", "delta"):
        require(type(p[k]) in (int, float) and 0 < p[k] < 1, "Invalid structural parameter")
    mutable = {"alpha", "beta", "delta"}
    if name == "rbc":
        mutable.update(("noise_sd", "drift"))
        require(type(p["noise_sd"]) in (int, float) and p["noise_sd"] > 0
                and type(p["drift"]) in (int, float), "Invalid measurement parameters")
    else:
        mutable.update(("bracket", "transition"))
        lo, hi = array(p["bracket"], (2,))
        t = array(p["transition"], (2, 2))
        require(0 < lo < hi and (t > 0).all() and max(abs(t.sum(1)-1)) < 1e-12
                and abs(t[0, 1]-t[1, 0]) < 1e-12, "Invalid bracket or unnormalized labor transition")
    for k in base.keys()-mutable:
        require(_encode(p[k]) == _encode(base[k]), "Incompatible grid or numerical control")


def _benchmark(name, parameters, card, *, resources=None, **runtime):
    if name == "hank":
        _hank_parameters(parameters)
        task = ("hank", "model periods, gross returns, log monetary shocks", parameters, _hank_verify)
    elif name == "aiyagari":
        task = ("households", dict(time="year", rate="net decimal", assets="goods", law="mass"),
                parameters, households._verify)
    else:
        from . import measurement
        task = ("measurement", measurement.UNITS, parameters, measurement._verify)
    report, result = benchmark(*task, **runtime)
    if resources is not None:
        resources.update({key: report[key] for key in (
            "preparation_seconds", "subprocess_seconds", "validation_seconds", "first_seconds",
            "repeat_seconds", "repeat_bytes", "peak_rss_bytes", "request_bytes", "response_bytes")})
    metadata = dict(catalog()[name], **card, sources=_sources(name),
                    runtime={k: report[k] for k in ("python", "numpy", "julia", "json_version")})
    return _snapshot(metadata, parameters, result, report["diagnostics"])


def solve(name, parameters=None, *, available_at=None, source=None, resources=None, **runtime):
    """Solve a benchmark, or a dated user calibration, and check the equilibrium."""
    reference = calibrate(name)
    parameters = reference if parameters is None else json.loads(_encode(parameters))
    custom = _encode(parameters) != _encode(reference)
    require(not custom or available_at is not None, "Specify available_at for a custom calibration")
    require(source is None or (custom and isinstance(source, str) and source.strip()), "Invalid source")
    _validate(name, parameters)
    card = dict(method="custom calibration" if custom else "benchmark", level=3 if custom else 1,
                available_at=None if available_at is None else instant(available_at).isoformat())
    if custom:
        card.update(parameter_source=source or "user supplied", changed=sorted(
            k for k in reference if _encode(reference[k]) != _encode(parameters[k])))
    return _benchmark(name, parameters, card, resources=resources, **runtime)


def load(path, *, as_of, name=None, parameters=None, digest=None):
    """Read a local JSON snapshot and repeat Python checks without solving the model in Julia."""
    try:
        record = json.loads(Path(path).read_bytes())
        require(record.pop("schema") == "qfe.reference.v1", "Incompatible reference format")
        model = Snapshot(**record).check(as_of=as_of, name=name, parameters=parameters)
        require(digest is None or model.digest == digest, "Unexpected snapshot digest")
        name, p, rows = model.card["name"], model.parameters, model.solution
        if name == "hank":
            _hank_parameters(p)
            checks = _hank_verify(p, rows)
            for original, fresh in zip(model.diagnostics, checks, strict=True):
                for metric in ("mpc", "wealth"):
                    require(np.allclose(original[metric], fresh[metric], atol=1e-10, rtol=0),
                            "Inconsistent household diagnostics")
        else:
            _validate(name, p)
            if name == "aiyagari":
                checks = households._verify(p, rows)
                for key, metrics in checks.items():
                    if isinstance(metrics, dict):
                        for k, value in metrics.items():
                            require(abs(model.diagnostics[key][k]-value) < 1e-8, "Stale household diagnostics")
            else:
                from .reference_gdp import verify
                verify(model)
        return model
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed reference model") from exc


def household_response(snapshot, shocks, *, as_of=None):
    """Two-asset HANK. Return young households' impact responses to an announced log policy path."""
    p = snapshot.parameters
    snapshot.check(as_of=as_of, name="hank")
    require(2 in p["assets"], "Expected a two-asset solution")
    row = snapshot.solution[p["assets"].index(2)]
    T, n = p["periods"], len(p["beta"])
    policy = array(shocks, (T,))
    steady = np.array(row["paths"][0]["agents"])[:n]
    y, pi, q = [row["jacobian"][k] @ policy for k in ("output", "inflation", "log_price")]
    # Only the next purchase receives the first nominal rate. Inherited bonds reprice with inflation.
    rate = p["gross"] * np.array([-pi[0], policy[0]+p["phi_pi"]*pi[0]+p["phi_y"]*y[0]-pi[1]])
    d = p["dividend"]
    shift = np.column_stack([rate, (1-d)*y[:2], row["debt"]*rate, row["price"]*q[:2], d*y[:2]])
    derivative = _derivatives(p, steady, 2, row["price"])
    impacts = derivative @ shift.ravel()
    # Young consumption plus inherited payments to the old must clear the goods market.
    old = np.array([row["debt"], np.mean(p["old"]), 0., 1., 1.]) @ shift[0]
    error = impacts.mean(axis=0)[[0, 2, 3]] - [y[0]-old, 0., 0.]
    require(np.isfinite(impacts).all() and np.max(abs(error)) <= p["derivative_tol"] * abs(policy).sum(),
            "Household impact failed to clear markets")
    return dict(income=((1-d)*np.array(p["young"])).tolist(), bonds=steady[:, 2].tolist(),
                equity=steady[:, 3].tolist(), consumption=steady[:, 4].tolist(),
                mpc=(-derivative[:, 0, 2]).tolist(), change=impacts[:, 0].tolist())


def _income_grid(frame, n):
    """Weighted generalized inverses per implicate, averaged across the five imputations."""
    require(type(n) is int and 2 <= n <= 100, "Expected 2 to 100 income ranks")
    levels = np.linspace(.1, .9, n)
    by_age = {"young": frame.loc[frame.AGE.between(25, 54)], "old": frame.loc[frame.AGE >= 65]}
    p = calibrate("hank")
    p.update(assets=[2], beta=np.linspace(.91, .98, n).tolist())
    moments = dict(ranks=levels.tolist(), households=int(frame.YY1.nunique()))
    for age, cohort in by_age.items():
        samples = []
        for _, group in cohort.groupby(cohort.Y1 % 10):
            x, w = group.sort_values("NORMINC")[["NORMINC", "WGT"]].to_numpy().T
            samples.append(x[np.searchsorted(w.cumsum()/w.sum(), levels)])
        require(len(samples) == 5, "Missing age group in an SCF implicate")
        income = np.mean(samples, axis=0)
        require(np.min(income) > 0, "Nonpositive normal income quantile")
        p[age] = (np.mean(p[age])*income/income.mean()).tolist()
        moments[age] = dict(rows=len(cohort), p90_over_p10=income[-1]/income[0])
    return p, moments


def survey_hank(archive, *, source, as_of, ranks=16, **runtime):
    """Calibrate two cohort income profiles from an authenticated SCF 2022 summary archive."""
    from .survey_exposure import household_balances
    received = instant(source["ingested_at"])
    require(received <= instant(as_of), "Survey unavailable at cutoff")
    require(isinstance(source["sha256"], str) and len(source["sha256"]) == 64
            and all(c in "0123456789abcdef" for c in source["sha256"]), "Missing survey identity")
    frame, _ = household_balances(archive, extra=["AGE", "NORMINC"])
    p, moments = _income_grid(frame, ranks)
    card = dict(level=2, available_at=instant(as_of).isoformat(), method="SCF 2022 normal income ranks",
                last_release=received.isoformat(), clock="local receipt",
                survey_sha256=source["sha256"], moments=moments,
                assumption="Equal type weights, matched ranks across cohorts and increasing patience")
    return _benchmark("hank", p, card, **runtime)


def select(snapshots, *, name, as_of, method, parameters=None):
    """Resolve one explicitly chosen model family and method on the host, before handing it to research."""
    clock = instant(as_of)
    eligible = {}
    for model in snapshots:
        card = model.card
        if card["name"] != name or card["method"] != method:
            continue
        stamp = instant(card["available_at"]) if card["available_at"] is not None else None
        if stamp is None or stamp <= clock:
            eligible.setdefault(stamp, {})[model.digest] = model
    require(eligible, "No eligible model snapshot")
    newest = max((stamp for stamp in eligible if stamp is not None), default=None)
    require(len(eligible[newest]) == 1, "Ambiguous model snapshot")
    return next(iter(eligible[newest].values())).check(as_of=as_of, parameters=parameters, name=name)
