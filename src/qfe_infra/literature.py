"""LLM14. A bounded translation of two dated abstracts into one unscored declaration."""
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import pandas as pd

from .evidence_memory import EvidenceMemory, Grant, Record, grade, reference
from .experiments import FactorTrial, Registry
from .experiments.archive import canonical, checksum, digest, revision, store_table
from .experiments.factors import prepare
from .experiments.reliability import ReliabilityPlan, declare
from .lab.contract import Strict
from .qah import Decision, LocalModel, _reported_tokens
from .research.demo import demo


TOPIC = "weekly_equity_reversal"
STAMP = datetime(2026, 12, 18, 7, 24, tzinfo=timezone.utc)
CUTOFF = datetime(2021, 1, 3, 23, 59, tzinfo=timezone.utc)
SEED = 1414
TRIALS = (FactorTrial("REV_5", 5, "rank", None), FactorTrial("MOM_20", 5, "rank", None))
HYPOTHESIS = "REV_5 at the close has positive mean validation Rank IC for open(t+1) to open(t+6) returns."
TOKENS, SECONDS, CONTEXT = 2048, 30., 1536


@dataclass(frozen=True)
class Paper:
    source: str
    authors: str
    title: str
    issue: str
    doi: str
    locator: str
    excerpt: str  # Retained for callers of the original API. Both v2 cards leave it empty.
    summary: str
    issue_date: str
    publisher_date: str
    finding: str
    version: str = "literature.card.v2"

    def publication(self):
        published = datetime.fromisoformat(self.publisher_date).replace(tzinfo=timezone.utc)
        record = Record(mission_id="read_"+self.source, source_id=self.source, topic=TOPIC,
                        kind="literature", finding=self.finding,
                        observed_at=datetime.fromisoformat(self.issue_date).replace(tzinfo=timezone.utc),
                        published_at=published, available_at=published+timedelta(days=1), received_at=STAMP)
        return record, canonical(asdict(self)).encode()


# Project summaries of the cited findings. Only the summaries enter model prompts.
PAPERS = (
    Paper("lehmann", "Bruce N. Lehmann", "Fads, Martingales, and Market Efficiency",
          "Quarterly Journal of Economics 105(1), 1–28", "10.2307/2937816", "Abstract, sentence 3", "",
          "On average, the relative performance of the top and bottom stocks in a given week "
          "reversed in the following week.",
          "1990-02-01", "1990-02-01", "support"),
    Paper("lo_mackinlay", "Andrew W. Lo and A. Craig MacKinlay",
          "When Are Contrarian Profits Due to Stock Market Overreaction?",
          "Review of Financial Studies 3(2), 175–205", "10.1093/rfs/3.2.175",
          "Abstract, sentences 1 and 3", "",
          "Small-cap returns tended to lag large-cap returns. This lead-lag pattern can reward "
          "contrarian trades even without overreaction.",
          "1990-04-01", "2015-04-30", "inconclusive"),
)
GRANT = Grant(reader="weekly_hypothesis", sources=tuple("read_"+p.source for p in PAPERS),
              topics=(TOPIC,), cutoff=CUTOFF, as_of=STAMP, byte_limit=2048)


def archive(memory):
    """Two publisher missions deposit fixed source records, independently of the reader."""
    for paper in PAPERS:
        record, raw = paper.publication()
        memory.record(record, source=raw)
    return memory.reader(GRANT)


def citations(reader):
    """Resolve each visible ref against the host's pinned edition, text and locator."""
    context = reader.recall(TOPIC)
    expected = [p.publication() for p in PAPERS]
    if reader.grant != GRANT or not grade(context, grant=GRANT, topic=TOPIC, expected=expected)["exact"]:
        raise ValueError("Incomplete or unauthorized literature context")
    sources = []
    for paper, (record, raw) in zip(PAPERS, expected, strict=True):
        ref = reference(record, source=raw)
        if reader.verify(ref, source=raw) != record:
            raise ValueError("Wrong, unavailable or superseded literature citation")
        sources.append(dict(ref=ref, record=record.model_dump(mode="json"), paper=asdict(paper),
                            source_sha256=sha256(raw).hexdigest()))
    return sources


class View(Strict):
    evidence: tuple[str, ...]
    question: str
    actions: tuple[str, ...]
    tokens_left: int


def _prompt(view):
    menu = dict(zip("ABCD", view.actions))
    lines = [*view.evidence, view.question, *(f"{k}. {v}" for k, v in menu.items())]
    text = "<|im_start|>user\n" + "\n".join(lines) + "\nChoose one letter.<|im_end|>\n<|im_start|>assistant\n"
    return text, menu


class LocalPlanner(LocalModel):
    def decide(self, view):
        return self.choose(*_prompt(view), view.tokens_left)


class Rule:
    """Deterministic reading control with the same two summaries and action menus."""
    def decide(self, view):
        reversal = next(s[:2] for s in view.evidence if "reversed" in s)
        rival = next(s[:2] for s in view.evidence if "lead" in s)
        action = dict(finding=reversal, prediction="REV_5 positive", rival=rival,
                      mechanism="lead-lag across stocks", refutation="significant opposite sign")
        return Decision(action=action[view.question.split()[0]], tokens=0)


QUESTIONS = (
    ("finding | Which source reports week-to-week reversal?", ("S1", "S2", "neither")),
    ("prediction | REV_5 is minus last week's return. MOM_20 is last month's return. "
     "Which score and Rank IC sign for next week express reversal? Test each score against zero.",
     ("REV_5 negative", "MOM_20 positive", "REV_5 positive", "abstain")),
    ("rival | Which source offers another mechanism for contrarian profits?", ("S1", "S2", "neither")),
    ("mechanism | Which competing explanation is consistent with these sources?",
     ("own-price overreaction only", "lead-lag across stocks", "no rival")),
    ("refutation | After family correction, which finding contradicts the predicted sign?",
     ("significant opposite sign", "insufficient observations", "not significant")),
)


def _views(sources, reverse):
    summaries = [item["paper"]["summary"] for item in sources]
    order = slice(None, None, -1 if reverse else 1)
    evidence = tuple(f"S{i} {s}" for i, s in enumerate(summaries[order], 1))
    return [View(evidence=evidence, question=q, actions=actions[order], tokens_left=TOKENS)
            for q, actions in QUESTIONS]


def _proposal(sources, reverse, actions):
    """Translate local aliases into stable references without exposing a storage handle."""
    ordered = sources[::-1] if reverse else sources
    aliases = {f"S{i}": item["ref"] for i, item in enumerate(ordered, 1)}
    source, prediction, rival, mechanism, refutation = actions
    return dict(finding=aliases.get(source), prediction=prediction, rival=aliases.get(rival),
                mechanism=mechanism, refutation=refutation)


def _expected(sources):
    return dict(finding=sources[0]["ref"], prediction="REV_5 positive", rival=sources[1]["ref"],
                mechanism="lead-lag across stocks", refutation="significant opposite sign")


def propose(reader, planner, *, reverse=False):
    """Five bounded decisions. Persist no arbitrary model text or free-form tool requests."""
    if type(reverse) is not bool:
        raise ValueError("Invalid layout")
    sources = citations(reader)
    start = perf_counter()
    result = dict(reverse=reverse, steps=[], tokens=0, tokens_complete=True, accepted=False,
                  plan_sha256=digest(_plan(sources)))
    for view in _views(sources, reverse):
        view = view.model_copy(update={"tokens_left": TOKENS-result["tokens"]})
        prompt, _ = _prompt(view)
        if (view.tokens_left <= 0 or len(prompt.encode()) > CONTEXT or perf_counter()-start >= SECONDS):
            result["failure"] = "budget_exhausted"
            break
        step = dict(prompt_sha256=digest(prompt), action=None)
        result["steps"].append(step)
        result["tokens_complete"] = False
        try:
            raw = planner.decide(view.model_copy(deep=True))
        except Exception:
            result["failure"] = "unknown_inference"
            break
        used = _reported_tokens(raw)
        if used is not None:
            result["tokens"] += used
            step["tokens"] = used
        try:
            decision = Decision.model_validate(raw)
            if decision.tokens != used:
                raise ValueError("Inconsistent usage")
        except ValueError:
            result["failure"] = "invalid_decision"
            break
        result["tokens_complete"] = True
        if result["tokens"] > TOKENS or perf_counter()-start >= SECONDS:
            result["failure"] = "budget_exhausted"
            break
        if decision.action not in view.actions:
            result["failure"] = "invalid_action"
            break
        step["action"] = decision.action
    else:
        proposal = _proposal(sources, reverse, [s["action"] for s in result["steps"]])
        result["proposal"] = proposal
        result["mismatches"] = [k for k, v in _expected(sources).items() if proposal[k] != v]
        result["accepted"] = not result["mismatches"]
        if not result["accepted"]:
            result["failure"] = "unsupported_proposal"
    result["seconds"] = perf_counter()-start
    return result


def _plan(sources):
    return dict(
        version="literature.v2", evidence=GRANT.model_dump(mode="json"), citations=sources,
        hypothesis=HYPOTHESIS, proposal=_expected(sources),
        sample=dict(generator="research.demo", seed=SEED, count=12, periods=600, start="2021-01-04",
                    train_end="2021-12-03", validation_end="2022-11-04", end="2023-04-21"),
        family=[asdict(t) for t in TRIALS], primary="REV_5", secondary="MOM_20",
        null="Zero mean Rank IC for each score separately. No between-factor comparison.",
        signal="Rank the negative compounded return over five sessions at close t, no clipping",
        label="Enter at open t+1, exit at open t+6. Keep only labels mature inside their split.",
        test=dict(statistic="mean daily validation rank_ic", direction="positive", alpha=.05,
                  method="joint block sign test, two-sided, Holm over both declared factors",
                  assumption="independent sign invariance of null calendar-block vectors",
                  block_size=10, draws=999, seed=1414, min_days=20,
                  support="positive primary and p_holm <= 0.05",
                  refute="negative primary and p_holm <= 0.05",
                  inconclusive="zero, untestable, failed trial or p_holm > 0.05"),
        alternative=dict(
            hypothesis="Cross-stock lead-lag can generate a reversal payoff without own-stock reversal",
            diagnostic="Descriptive only. On complete mature validation dates, center prior five-day "
                       "returns a and forward returns b by each asset's respective training mean.",
            own="D = -(n-1) sum_i a_i b_i / n^2", cross="C = sum_(i!=j) a_i b_j / n^2",
            interpretation="Mean D <= 0 and mean D+C > 0 is consistent with a cross-stock explanation. "
                           "Neither this decomposition nor Rank IC identifies overreaction."),
        exploratory="Phase 25 nonoverlapping net_top Sharpe only. Never replace the primary.",
        reliability=asdict(ReliabilityPlan()),
        stop="At registration. Later, if authorized, one attempt per factor, retain failures, "
             "no replacement, no search, no sample extension.", holdout="sealed")


def _check_proposal(result, sources):
    """Reconstruct the choices and their prompt binding, ignoring any claimed score."""
    try:
        reverse, steps = result["reverse"], result["steps"]
        if (result["plan_sha256"] != digest(_plan(sources)) or type(reverse) is not bool
                or type(result["seconds"]) not in (float, int)
                or not 0 <= result["seconds"] < SECONDS or type(result["tokens"]) is not int):
            raise ValueError
        tokens, actions = 0, []
        for view, step in zip(_views(sources, reverse), steps, strict=True):
            prompt = _prompt(view.model_copy(update={"tokens_left": TOKENS-tokens}))[0]
            if (tokens >= TOKENS or len(prompt.encode()) > CONTEXT or step["action"] not in view.actions
                    or step["prompt_sha256"] != digest(prompt)
                    or type(step["tokens"]) is not int or step["tokens"] < 0):
                raise ValueError
            tokens += step["tokens"]
            actions.append(step["action"])
        actual = _proposal(sources, reverse, actions)
        if (result["tokens_complete"] is not True or tokens != result["tokens"] or tokens > TOKENS
                or result["accepted"] is not True or "failure" in result or result["mismatches"]
                or actual != _expected(sources) or actual != result["proposal"]):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Unverified literature proposal") from None


def _panel(plan):
    sample = plan["sample"]
    with TemporaryDirectory() as temp:
        return demo(Path(temp), seed=SEED, periods=sample["periods"], count=sample["count"])


def _expected_input(plan, panel):
    """Regenerate the authorized panel. A declared seed alone cannot authenticate data."""
    sample = plan["sample"]
    settings, prefix = prepare(panel, TRIALS, hypothesis=HYPOTHESIS, train_end=sample["train_end"],
                               validation_end=sample["validation_end"], source_kind="synthetic",
                               data_seed=SEED, **ReliabilityPlan().settings())
    with TemporaryDirectory() as temp:
        settings["input_sha256"] = store_table(Path(temp), prefix)
    return settings


def audit(db, key, reader):
    """Check the source editions and unscored archived sample against the independent plan."""
    plan = _plan(citations(reader))
    return _audit(db, key, plan, _expected_input(plan, _panel(plan)))


def _audit(db, key, plan, expected):
    from .experiments.reliability import _read_design

    spec, engine = db.inputs(key)
    reliability, schedule = _read_design(spec)
    sample = plan["sample"]
    calendar = pd.bdate_range(sample["start"], periods=sample["periods"], tz="UTC")
    days = engine.panel.sessions
    if (canonical(spec["protocol"]["preregistration"]) != canonical(plan)
            or canonical({k: spec[k] for k in expected}) != canonical(expected)
            or spec["calendar"] != list(calendar.strftime("%Y-%m-%d"))
            or spec["symbols"] != [f"DEMO{i:02d}" for i in range(sample["count"])]
            or spec["split"] != dict(train_end=sample["train_end"], validation_end=sample["validation_end"],
                                     embargo=reliability.embargo)
            or asdict(reliability) != plan["reliability"] or spec["protocol"]["holdout"] != "sealed"
            or not days.equals(calendar[:480].as_unit("us")) or db.history(key)
            or [item["id"] for item in db.catalog()] != [key]):
        raise ValueError("Experiment differs from the unscored literature plan")
    return dict(experiment_id=key, input_sha256=spec["input_sha256"], plan_sha256=digest(plan),
                archived_through=str(days[-1].date()), archived_sessions=len(days), trials=len(TRIALS),
                nonoverlapping_observations=len(schedule), attempts=0, holdout="sealed")


class _Publication(Registry):
    """Use Registry's operations on one already-open transaction until audit succeeds."""
    def __init__(self, registry, connection):
        self.root = registry.root
        self.connection = connection

    def _db(self):
        return nullcontext(self.connection)


def register(db, reader, result, *, allow_declaration=False):
    """Host-only capability. Replay a successful declaration without running an experiment."""
    if allow_declaration is not True:
        raise PermissionError("Host declaration permission required")
    sources = citations(reader)
    _check_proposal(result, sources)
    plan = _plan(sources)
    sample = plan["sample"]
    panel = _panel(plan)
    expected = _expected_input(plan, panel)
    # Prepare outside the locks. Protect the final evidence check through the
    # registry commit, serializing concurrent declarations even from other tools.
    with closing(sqlite3.connect(reader.path)) as archive_db, archive_db, db._db() as connection:
        archive_db.execute("BEGIN IMMEDIATE")
        connection.execute("BEGIN IMMEDIATE")
        _check_proposal(result, citations(reader))
        tx = _Publication(db, connection)
        prior = tx.catalog()
        if prior:
            key = prior[0]["id"]
        else:
            key = declare(tx, panel, TRIALS, hypothesis=HYPOTHESIS, train_end=sample["train_end"],
                          validation_end=sample["validation_end"], source_kind="synthetic", data_seed=SEED,
                          preregistration=plan)
        return _audit(tx, key, plan, expected)


def study(root, *, models=(), allow_declaration=False):
    """Freeze one protocol, compare two menu orders and register only verified plans."""
    if allow_declaration is not True:
        raise PermissionError("Host declaration permission required")
    directory = Path(root)/uuid4().hex
    directory.mkdir(mode=0o700, parents=True)
    reader = archive(EvidenceMemory(directory/"sources.sqlite3"))
    sources = citations(reader)
    db = Registry(directory/"experiments")
    files = [Path(path) for path in models]
    identities = [checksum(path) if path.is_file() else None for path in files]
    plan = _plan(sources)
    manifest = dict(version="literature.comparison.v2", revision=revision(), plan=plan,
                    input_sha256=_expected_input(plan, _panel(plan))["input_sha256"],
                    budget=dict(steps=len(QUESTIONS), tokens=TOKENS, prompt_bytes=CONTEXT, seconds=SECONDS),
                    prompts=[[digest(_prompt(v)[0]) for v in _views(sources, layout)] for layout in (False, True)],
                    model_sha256=identities, decoding=dict(context=512, threads=2, temperature=0, seed=42),
                    pydantic=version("pydantic"))
    (directory/"manifest.json").write_text(canonical(manifest))
    report = dict(manifest_sha256=digest(manifest), results=[], unavailable=[], registration=None)
    for slot, path in enumerate([None, *files]):
        if path is None:
            planner = Rule()
        else:
            try:
                planner = LocalPlanner(path)
                if planner.sha256 != identities[slot-1]:
                    raise ValueError("Model changed")
                report["llama_cpp_python"] = version("llama-cpp-python")
            except (OSError, RuntimeError, ImportError, ValueError):
                report["unavailable"].append(slot)
                continue
        for reverse in (False, True):
            result = propose(reader, planner, reverse=reverse)
            attempt = dict(planner=slot, **result)
            report["results"].append(attempt)
            # The host may repeat the declaration from this record after a crash.
            # An unfinished inference is never reissued by the registration path.
            (directory/f"proposal-{slot}-{int(reverse)}.json").write_text(canonical(attempt))
            if result["accepted"]:
                receipt = register(db, reader, result, allow_declaration=True)
                if (report["registration"] not in (None, receipt)
                        or receipt["input_sha256"] != manifest["input_sha256"]
                        or receipt["plan_sha256"] != digest(manifest["plan"])):
                    raise ValueError("Decision makers registered different samples")
                report["registration"] = receipt
        del planner
    (directory/"results.json").write_text(canonical(report))
    return directory
