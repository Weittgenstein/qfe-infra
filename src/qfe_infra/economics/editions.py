"""CE25. Local evidence records with separate study, receipt and decision clocks."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from platform import python_version

import numpy as np

from ..datasets.models import instant
from .julia_bridge import _encode
from .structural import require


# Version the empirical design separately from the distribution.
VERSIONS = {name: "1.0" for name in (
    "us_households", "us_rbc", "us_aiyagari", "us_hank", "us_lifecycle", "us_pricing", "us_nk")}
_SCHEMA = "qfe.edition.v1"


def _payload(value):
    def scalar(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError("Expected ordinary model data")
    return json.loads(json.dumps(value, default=scalar, allow_nan=False))


@dataclass(frozen=True)
class Edition:
    """Versioned evidence and model output. Executables and credentials are never embedded."""
    name: str
    version: str
    level: int
    country: str
    method: str
    unit: str
    sample: str
    cutoff: str
    available_at: str
    sources: dict
    parameters: dict
    diagnostics: dict
    validation: dict
    limitations: str
    results: dict
    runtime: dict
    digest: str

    def _body(self):
        body = asdict(self)
        del body["digest"]
        return dict(body, schema=_SCHEMA)

    def check(self, *, as_of, digest, name=None, country=None, unit=None):
        require(self.digest == digest == sha256(_encode(self._body())).hexdigest(), "Edition digest mismatch")
        require(all(isinstance(v, str) and v.strip() for v in (self.name, self.country, self.sample,
                    self.unit, self.method, self.version, self.limitations)), "Missing model description")
        require(all(isinstance(v, dict) and v for v in (self.sources, self.parameters, self.diagnostics,
                    self.validation, self.runtime)) and isinstance(self.results, dict), "Incomplete evidence")
        require(type(self.level) is int and ((self.level == 2 and self.country == "US"
                and VERSIONS.get(self.name) == self.version)
                or (self.level == 3 and self.name not in VERSIONS)), "Invalid reference identity")
        require(instant(self.cutoff) <= instant(self.available_at) <= instant(as_of),
                "Edition unavailable at this time")
        require(all(v is None or v == expected for v, expected in
                    ((name, self.name), (country, self.country), (unit, self.unit))), "Incompatible study")
        return self

    def save(self, path):
        self.check(as_of=self.available_at, digest=self.digest)
        with Path(path).open("xb") as f:
            f.write(_encode(dict(self._body(), digest=self.digest)))
        return self.digest


def load(path, *, as_of, digest, name=None, country=None, unit=None):
    """Compare with a separately retained digest before using the record."""
    data = json.loads(Path(path).read_bytes())
    require(isinstance(data, dict) and data.pop("schema", None) == _SCHEMA, "Unknown edition format")
    try:
        return Edition(**data).check(as_of=as_of, digest=digest, name=name, country=country, unit=unit)
    except (TypeError, AttributeError) as exc:
        raise ValueError("Malformed edition") from exc


def restore_rbc(edition, *, as_of, digest):
    """Check both clocks and the solved equilibrium before exposing the dated GDP filter."""
    from .reference import Snapshot
    from .reference_gdp import verify
    edition.check(as_of=as_of, digest=digest, name="us_rbc", unit="percent q/q SAAR")
    data = dict(edition.results["fit"])
    require(data.pop("schema") == "qfe.reference.v1", "Unknown fit")
    fit = Snapshot(**data).check(as_of=edition.cutoff, name="rbc")
    verify(fit)
    require(fit.card["through"] == "2019Q4" and fit.card["observations"] == 22
            and fit.diagnostics["posteriors"] == edition.parameters
            and fit.diagnostics["covariance"] == edition.results["covariance"], "Inconsistent GDP evidence")
    return fit


def _build(*, name, version_id, level, country, cutoff, available_at, **fields):
    runtime = dict(python=python_version(), numpy=np.__version__, pandas=version("pandas"))
    if level == 2:
        dependencies = {
            "us_households": ("us_survey", "survey_exposure"),
            "us_rbc": ("us_macro", "reference_gdp", "reference", "measurement", "estimation"),
            "us_nk": ("us_macro", "structural_nk"),
            "us_pricing": ("../asset_pricing/conditional", "../asset_pricing/french"),
        }.get(name, ("us_households", "distributional", "heterogeneous", "lifecycle", "us_macro"))
        runtime["source_sha256"] = {m: sha256((Path(__file__).parent / (m+".py")).read_bytes()).hexdigest()
                                    for m in ("editions", *dependencies)}
        if name != "us_households":
            runtime["scipy"] = version("scipy")
    body = _payload(dict(name=name, version=version_id, country=country, level=level,
                         available_at=instant(available_at).isoformat(), cutoff=instant(cutoff).isoformat(),
                         runtime=runtime, **fields))
    digest = sha256(_encode(dict(body, schema=_SCHEMA))).hexdigest()
    return Edition(**body, digest=digest).check(as_of=available_at, digest=digest)


def project(*, name, version, country, method, unit, sample, cutoff, available_at, sources,
            parameters, diagnostics, validation, limitations, results):
    """Record a user-owned L3 study. Call the appropriate solver before constructing its record."""
    return _build(name=name, version_id=version, level=3, country=country, method=method, unit=unit,
                  sample=sample, cutoff=cutoff, available_at=available_at, sources=sources, parameters=parameters,
                  diagnostics=diagnostics, validation=validation, limitations=limitations, results=results)


def _us(name, issued, cutoff, method, unit, sample, sources, limitations, result):
    rest = dict(result)
    return _build(name=name, version_id=VERSIONS[name], country="US", level=2, cutoff=cutoff,
                  available_at=issued, method=method, unit=unit, sample=sample, sources=sources,
                  parameters=rest.pop("parameters"), diagnostics=rest.pop("diagnostics"),
                  validation=rest.pop("validation"), results=rest, limitations=limitations)


def household_editions(root, *, as_of):
    from .us_households import calibrate_us
    from .us_macro import historical_rate
    from .us_survey import scf_moments
    survey = scf_moments(Path(root)/"expansion/survey", as_of=as_of)
    rate = historical_rate(root, as_of=as_of)
    selected = calibrate_us(survey["moments"], uncertainty=survey["uncertainty"],
                            comparison_rate=rate["rate"])
    source = dict(summary=survey["sources"][0], replicates=survey["sources"][1])
    # Fed SCF 2022 Table 4 reports the share at one decimal place.
    published_gap = 100*survey["moments"]["indebted_share"]-77.4
    require(abs(published_gap) <= .05, "Survey share outside publication rounding")
    survey_card = _us("us_households", as_of, survey["available_at"], "weighted survey statistics",
                      survey["unit"], "2022 SCF, November 2026 summary edition", source,
                      "Cross section only. Does not identify transitions or preferences.",
                      dict(parameters=survey["moments"], diagnostics=survey["diagnostics"],
                           validation=dict(debt_share_gap_pp=published_gap,
                                           balance_identity=survey["diagnostics"]["assets_less_debt"],
                                           households=survey["households"]), uncertainty=survey["uncertainty"]))
    cards = {survey_card.name: survey_card}
    methods = {
        "aiyagari": ("stationary wealth calibration", "annual goods",
                     "Net worth proxies productive capital. Median wealth is an untargeted check."),
        "hank": ("quarterly liquid and locked balance calibration", "quarterly goods and log shocks",
                 "Locked pension assets and assumed nominal rigidities. Policy dynamics are unidentified."),
        "lifecycle": ("age profile calibration", "annual working income units",
                      "Repeated cross section proxies age effects. No cohort identification."),
    }
    for key, (method, unit, limitation) in methods.items():
        sources = dict(survey=survey_card.digest, annual_persistence="Floden and Linde (2001), Table IV")
        dates = [instant(survey_card.cutoff)]
        if key != "aiyagari":
            sources["rate_sensitivity"] = rate
            dates.extend(instant(v["ingested_at"]) for v in rate["sources"].values())
        if key == "lifecycle":
            sources["survival"] = "SSA 2022 period life table, 2025 Trustees Report"
        name = "us_"+key
        cards[name] = _us(name, as_of, max(dates), method, unit, "2022 SCF, assumed income dynamics",
                          sources, limitation, selected[key])
    return cards


def macro_edition(root, *, as_of, name, **runtime):
    if name == "us_rbc":
        from .us_macro import us_rbc
        study = us_rbc(root, as_of=as_of, **runtime)
        meta = ("RBC posterior quadrature", "percent q/q SAAR", "2014Q3–2019Q4 fit, 2020Q1–2024Q4 evaluation",
                "One shock, fixed measurement noise, selected grid and previously studied US releases.")
    elif name == "us_nk":
        from .structural_nk import us_nk
        study = us_nk(root, as_of=as_of)
        meta = ("linear New Keynesian estimation", "annualized percentage points",
                "2010Q2–2018Q4 fit, 2019–2024 evaluation",
                "Proxy gap, fixed Taylor rule, no lower bound and concentrated prior support.")
    else:
        raise ValueError("Unknown macro reference")
    return _us(name, as_of, study.pop("available_at"), *meta[:3], study.pop("sources"), meta[3], study)


def pricing_edition(root, *, as_of, received_at):
    """The French archive has no local receipt sidecar. Require explicit host evidence."""
    from ..asset_pricing.conditional import us_pricing
    from ..asset_pricing.french import read_french
    receipt = instant(received_at)
    require(instant("2026-11-01T00:00Z") <= receipt <= instant(as_of), "Invalid French receipt")
    r = us_pricing(read_french(Path(root)/"french_24")).summary
    source = r["source"]
    require(source["vintage"] == "202610" and {k: v["sha256"] for k, v in source["archives"].items()} == {
        "official": "f1a8f8fbe751f733e5d4382744cbf0732160a288f10af8aba400867d8fa029ba",
        "legs": "9b2df595953a45509158ce7f3d5efbf0a652024f55bf0c3e7e0974e24cf1d088",
        "training": "2620276e6c6bc05e53ced0e329e4285ade808c5f27e195e4bf4615a87e1b1e81",
        "test": "13935b0f6e099f8c37561e111a9c4c4e8658b9be53e52db540f96ff3c8c1522e"},
        "Incompatible French edition")
    return _us("us_pricing", as_of, receipt, "rolling two-pass and SDF", r["units"],
               "1963-07 to 2024-12, SDF fit through 2000-12", source,
               "One retrospective vendor edition. Earlier historical availability is unverified.",
               dict(parameters=r["risk_prices"], diagnostics=dict(condition=r["max_cross_condition"],
                    matched=r["matched_months"], replication=r["replication"]),
                    validation=dict(changes=r["changes"], sdf=r["sdf"], levels=r["levels"]),
                    covariance=r["risk_price_covariance"], design=r["design"], code=r["code_sha256"]))
