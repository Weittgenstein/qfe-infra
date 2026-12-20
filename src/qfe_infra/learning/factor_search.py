"""21B. A masked policy gradient on Phase 13C expressions, with full-policy null draws."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..experiments import SearchSpace
from ..experiments.archive import canonical, digest
from ..experiments.multiplicity import block_tests
from ..experiments.screening import screen
from ..factors import FactorEngine, compile_expression
from ..ml import FeatureSpec
from ..ml.archive import versions
from ..research import chronological_split, forward_returns


BASE = "REV_5"
SEEDS = (2111, 2112)
BUDGET = 6
GRAMMAR = dict(windows=(3, 5, 10), max_operators=3, max_history=16)
TRAIN = 108
VALIDATION = 144
RIDGE = 10.
START = 15
RATE = 1.5
ALPHA = .05
CALIBRATE = 399
AUDIT = 200


class Journal:
    """A single writer appends requests before scoring. Replay compares each event."""
    def __init__(self, stream, replay):
        self.stream = stream
        self.replay = replay
        self.count = 0
        self.head = None

    def emit(self, event, **payload):
        record = dict(event=event, index=self.count, previous=self.head, **payload)
        line = canonical(record)+"\n"
        if self.replay:
            if self.stream.readline() != line:
                raise ValueError(f"Search transcript mismatch at event {self.count}")
        else:
            self.stream.write(line)
            self.stream.flush()
        self.head = sha256(line.encode()).hexdigest()
        self.count += 1


def _grammar(panel):
    engine = FactorEngine(panel)
    grammar = SearchSpace(seed=0, budget=36, **GRAMMAR).propose()
    for name, source in grammar.items():
        engine.registry.register(compile_expression(name, source))
    # Share credit across formulae with the same leading function and similar history.
    kinds = [source.partition("(")[0] for source in grammar.values()]
    operators = sorted(set(kinds))
    x = [[float(root == op) for op in operators]+[engine.registry.get(key).lookback/16]
         for key, root in zip(grammar, kinds, strict=True)]
    return engine, grammar, np.array(x)


@dataclass(frozen=True)
class Fold:
    fit: slice
    score: slice
    x: np.ndarray
    test: np.ndarray

    def errors(self, columns, labels):
        """Same centered and standardized ridge problem for every nested comparison."""
        y = labels[self.fit]
        x = self.x[:, columns]
        beta = np.linalg.solve(x.T@x + RIDGE*np.eye(len(columns)), x.T@(y-y.mean()))
        residual = self.test[:, columns]@beta + y.mean()-labels[self.score]
        loss = residual@residual
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite ridge loss")
        return float(loss)


def _folds(values, n, ranges):
    for begin, end in ranges:
        # Signal at t, entry t+1, exit t+2. Leave a one-session embargo before begin.
        fit = slice(START*n, (begin-3)*n)
        score = slice(begin*n, end*n)
        train = values[fit]
        mean, sd = train.mean(axis=0), train.std(axis=0)
        sd = np.where(sd > 0, sd, 1.)
        yield Fold(fit, score, (train-mean)/sd, (values[score]-mean)/sd)


def _prefix(engine, grammar, stop):
    panel = engine.panel
    cutoff = panel.sessions[stop-1]
    frame, _ = FeatureSpec((BASE, *grammar), "rank")._grid(engine, cutoff)
    target = forward_returns(panel, [1], as_of=cutoff)[1]
    if not frame.index.equals(target.index):
        raise ValueError("Mismatched feature and label calendars")
    n = len(panel.symbols)
    x, y = frame.to_numpy(), target.to_numpy()[:-2*n]
    if not np.isfinite(x[START*n:]).all() or not np.isfinite(y[START*n:]).all():
        raise ValueError("Expected balanced mature observations")
    return x, y, sha256(frame.join(target.rename("label")).to_csv().encode()).hexdigest()


class Policy:
    def __init__(self, method, seed, names, descriptors):
        self.fixed = iter(SearchSpace(seed=seed, budget=BUDGET, **GRAMMAR).propose()) if method == "13C" else None
        self.rng = np.random.default_rng(seed)
        self.names = names
        self.x = descriptors
        self.weights = np.zeros(self.x.shape[1])
        self.used = np.zeros(len(names), dtype=bool)

    def propose(self):
        if self.fixed is not None:
            return next(self.fixed), 1./(~self.used).sum()
        logits = self.x @ self.weights
        logits[self.used] = -np.inf
        prob = np.exp(logits-logits.max())
        prob /= prob.sum()
        chosen = self.rng.choice(len(prob), p=prob)
        self.gradient = self.x[chosen] - prob@self.x
        return self.names[chosen], prob[chosen]

    def feedback(self, reward):
        if self.fixed is None:
            self.weights += RATE*reward*self.gradient


def _episode(journal, key, policy, grammar, folds, labels):
    columns = [0]
    previous = sum(f.errors(columns, labels) for f in folds)
    initial = previous
    if initial <= 0:
        raise ValueError("Degenerate baseline training loss")
    history, trace = [], []
    for step in range(BUDGET):
        name, probability = policy.propose()
        journal.emit("proposal", **key, step=step, name=name, probability=float(probability))
        history.append(name)
        before, gain, reward = previous, None, -1.
        if name not in grammar:
            status = "invalid"
        elif policy.used[policy.names.index(name)]:
            status = "duplicate"
        else:
            i = policy.names.index(name)
            policy.used[i] = True
            try:
                trial = columns+[i+1]
                current = sum(f.errors(trial, labels) for f in folds)
                gain = (previous-current)/max(previous, 1e-16)
                reward = float(np.clip(100*gain, -1., 1.))
                status = "kept" if gain > 0 else "rejected"
                if gain > 0:
                    columns, previous = trial, current
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                status = "failed"
        policy.feedback(reward)
        row = dict(step=step, status=status, sse_before=before, gain=gain, reward=reward,
                   sse_after=previous, pool=[BASE]+[policy.names[j-1] for j in columns[1:]])
        journal.emit("outcome", **key, **row)
        trace.append(dict(**key, name=name, probability=probability, **row))
    info = dict(**key, sequence=digest(history), features=trace[-1]["pool"], inner_gain=1-previous/initial,
                issues=sum(t["status"] in ("duplicate", "invalid", "failed") for t in trace))
    return columns, info, trace


def _search(journal, path, grammar, descriptors, folds, train):
    runs, actions = [], []
    for seed in SEEDS:
        for method in ("13C", "adaptive"):
            key = dict(path=path, method=method, seed=seed)
            policy = Policy(method, seed, list(grammar), descriptors)
            selection, info, trace = _episode(journal, key, policy, grammar, folds, train)
            runs.append((selection, info))
            actions.extend(trace)
    return runs, actions


def _validate(journal, runs, validation, labels):
    base = validation.errors([0], labels)
    if base <= 0:
        raise ValueError("Degenerate baseline validation loss")
    rows = []
    for columns, result in runs:
        loss = validation.errors(columns, labels)
        paired = validation.score.stop-validation.score.start
        row = dict(**result, mse=loss/paired, base_mse=base/paired, validation_gain=1-loss/base)
        journal.emit("validation", **row)
        rows.append(row)
    return rows


def _null(journal, grammar, descriptors, folds, validation, n):
    """Resample labels, then rerun both generators from scratch on each common path."""
    rng = np.random.default_rng(2113)
    rows = []
    for path in range(CALIBRATE+AUDIT):
        y = (rng.normal(0, .006, (VALIDATION-2, 1))+rng.normal(0, .015, (VALIDATION-2, n))).ravel()
        runs, _ = _search(journal, path, grammar, descriptors, folds, y[:(TRAIN-2)*n])
        rows.extend(_validate(journal, runs, validation, y))
    return pd.DataFrame(rows)


def _adjust(noise, observed):
    """Calibrate the maximum across methods and seeds before examining the audit paths."""
    panel = noise.pivot(index="path", columns=["seed", "method"], values="validation_gain")
    calibration = panel.iloc[:CALIBRATE]
    maxima = calibration.max(axis=1).to_numpy()
    evaluation = pd.concat([observed, noise.loc[noise.path >= CALIBRATE]], ignore_index=True)
    for i, row in evaluation.iterrows():
        raw = calibration[row.seed, row.method].to_numpy()
        for key, reference in (("p_single", raw), ("p_search", maxima)):
            evaluation.loc[i, key] = (1+np.sum(reference >= row.validation_gain-1e-12))/(1+len(reference))
    audit = evaluation.loc[evaluation.path >= CALIBRATE]
    groups = {"any": audit}
    groups.update({name: frame for name, frame in audit.groupby("method")})
    counts = {name: {key: int((group.groupby("path")[key].min() <= ALPHA).sum())
                     for key in ("p_single", "p_search")} for name, group in groups.items()}
    return evaluation, counts


def factor_search(panel, journal_path, *, data_seed=None, replay=False):
    """Create a fresh transcript or reproduce a prior one. No test-period evaluation."""
    days, n = panel.sessions, len(panel.symbols)
    if len(days) < VALIDATION+4 or n < 5:
        raise ValueError("Need 148 sessions and five symbols")
    split = chronological_split(days, train_end=days[TRAIN-1], validation_end=days[VALIDATION-1],
                                horizon=1, embargo=1)
    inner = [(46, 66), (66, 86), (86, 106)]
    valid = (TRAIN+1, VALIDATION-2)
    if not split.iloc[slice(*valid)].eq("validation").all():
        raise ValueError("Unexpected validation split")
    engine, grammar, descriptors = _grammar(panel)
    plan = dict(schema="adaptive_v1", baseline=BASE, data_seed=data_seed, grammar=grammar, order=list(grammar),
                search_space=SearchSpace(seed=0, budget=BUDGET, **GRAMMAR).declaration(),
                seeds=SEEDS, methods=["13C", "adaptive"], budget_per_method_seed=BUDGET,
                stop="fixed count including failures", feedback="clip(100 * fractional SSE reduction, -1, 1)",
                invalid_reward=-1., embargo=1, horizon=1, sign_test=dict(block_size=5, draws=999, seed=2114),
                policy="softmax direct reward gradient without replacement", rate=RATE, ridge=RIDGE,
                accept="positive gain", choose="lowest validation MSE, ties keep baseline then declaration order",
                first=START, train=TRAIN, validation=VALIDATION, inner=inner, holdout="sealed",
                null_seed=2113, calibrate=CALIBRATE, audit=AUDIT, alpha=ALPHA,
                noise="Gaussian labels, .006 shared + .015 independent, conditional on fixed features",
                family="all generator-seed pairs", versions=versions(), source=sha256(Path(__file__).read_bytes()).hexdigest())
    with Path(journal_path).open("r" if replay else "x", encoding="utf-8") as stream, threadpool_limits(limits=1):
        journal = Journal(stream, replay)
        journal.emit("declaration", **plan)
        xt, yt, train_hash = _prefix(engine, grammar, TRAIN)
        journal.emit("training", digest=train_hash)
        folds = list(_folds(xt, n, inner))
        runs, actions = _search(journal, -1, grammar, descriptors, folds, yt)
        xv, yv, valid_hash = _prefix(engine, grammar, VALIDATION)
        journal.emit("validation_prefix", digest=valid_hash)
        validation, = _folds(xv, n, [valid])
        observed = pd.DataFrame(_validate(journal, runs, validation, yv))
        best = observed.loc[observed.mse.idxmin()]
        winner = best.features if best.validation_gain > 0 else [BASE]
        journal.emit("freeze", features=winner)
        frozen = journal.head
        control = screen(engine, list(grammar), baseline=BASE, cutoff=days[TRAIN-1], horizon=1)
        tests = block_tests(control.daily, **plan["sign_test"], alpha=ALPHA)
        noise = _null(journal, grammar, descriptors, folds, validation, n)
        evaluations, counts = _adjust(noise, observed)
        journal.emit("audit", false_discoveries=counts, tests=sha256(tests.to_csv().encode()).hexdigest())
        if replay and stream.read(1):
            raise ValueError("Trailing search events")
    report = dict(plan=plan, training_sha256=train_hash, validation_sha256=valid_hash, selected=winner,
                  frozen_sha256=frozen, events=journal.count, transcript_sha256=journal.head,
                  null_paths_with_rejection=counts, rejected_holm=int(tests.reject_holm.sum()),
                  rejected_max=int(tests.reject_max.sum()))
    fold_info = pd.DataFrame([dict(first=days[a], last=days[b-1], train_end=days[a-4], cutoff=days[a-2],
                                   last_maturity=days[b+1]) for a, b in [*inner, valid]]).rename_axis("fold")
    return report, dict(proposals=pd.DataFrame(actions).set_index(["method", "seed", "step"]),
                        validation=evaluations.set_index(["path", "method", "seed"]),
                        grammar_tests=tests, noise=noise.set_index(["path", "method", "seed"]), folds=fold_info)
