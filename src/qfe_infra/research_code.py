"""LLM15. Host-graded programs on the training prefix of the LLM14 design."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from . import literature
from .evidence_memory import EvidenceMemory
from .experiments.archive import canonical, checksum, digest, revision
from .factors import FactorEngine
from .qah import LocalModel

TASKS = {"REV_5": (5, -1), "MOM_20": (20, 1)}
LIMITS = dict(attempts=2, tokens=1024, seconds=30., prompt_bytes=1500, abs_error=1e-12)
GRAMMAR = r'''root ::= "def factor(x):\n    return " sign "(" index " / " index " - 1.0)"
sign ::= "" | "-"
index ::= "x[" ("0" | "-1" | "1" | "-2") "]"'''


@dataclass(frozen=True)
class Program:
    source: str
    tokens: int


def formula(direction):
    """Return one of two host-constructed, fixed-width research programs."""
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("Expected signed direction")
    sign = "-" if direction == -1 else ""
    return f"def factor(x):\n    return {sign}(x[-1] / x[0] - 1.0)"


def windows(closes, lag):
    """A fresh, chronological row per signal and symbol. No leading partial rows."""
    values = closes.to_numpy(dtype=float)
    if (type(lag) is not int or not 1 <= lag <= 63 or len(values) <= lag
            or not closes.index.is_monotonic_increasing or not closes.index.is_unique
            or not closes.columns.is_unique or not np.isfinite(values).all() or (values <= 0).any()
            or not 1 <= (len(values)-lag)*len(closes.columns) <= 12000):
        raise ValueError("Invalid research price window")
    matrix = np.lib.stride_tricks.sliding_window_view(values, lag+1, axis=0)
    return tuple(tuple(row) for row in matrix.reshape(-1, lag+1).tolist())


def check(source, rows, expected):
    """Only the trusted grader sees targets. No model text is evaluated in this process."""
    from .isolated import execute
    result = execute(source, rows)
    if result.get("status") != "ok":
        return {k: result[k] for k in ("status", "isolated", "elapsed_ms", "input_bytes", "output_bytes")
                if k in result}
    if (result.get("isolated") is not True or result.get("source_sha256") != sha256(source.encode()).hexdigest()
            or not isinstance(result.get("values"), list) or len(result["values"]) != len(rows)
            or any(type(v) not in (int, float) for v in result["values"])):
        raise ValueError("Unverified worker receipt")
    values = np.array(result.pop("values"), dtype=float)
    target = np.asarray(expected, dtype=float)
    if (values.shape != (len(rows),) or target.shape != values.shape or not np.isfinite(values).all()
            or not np.isfinite(target).all()):
        raise ValueError("Nonfinite or misaligned numerical results")
    error = float(np.max(np.abs(values-target)))
    status = "ok"
    if error > LIMITS["abs_error"]:
        status = "wrong_sign" if np.max(np.abs(values+target)) <= LIMITS["abs_error"] else "wrong_values"
    return dict(result, status=status, max_error=error, rows=len(rows), values_sha256=digest(values.tolist()))


def _prompt(task, previous, feedback):
    lag, sign = TASKS[task]
    op = "negative of the simple" if sign < 0 else "simple"
    text = (f"Write Python def factor(x) returning the {op} close-to-close return over {lag} "
            f"sessions. x contains {lag+1} positive prices, oldest first. Use the first and last "
            "price. A simple return is last divided by first minus one. Output code only.")
    if previous:
        text += f"\nPrevious program:\n{previous}\nGrader: {feedback}. Repair the program."
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


class Coder(LocalModel):
    def generate(self, task, prompt, remaining):
        from llama_cpp import LlamaGrammar
        ids = self.llm.tokenize(prompt.encode(), special=True)
        if len(ids)+48 > min(remaining, self.llm.n_ctx()):
            raise ValueError("Insufficient context")
        response = self.llm.create_completion(
            ids, max_tokens=48, temperature=0,
            grammar=LlamaGrammar.from_string(GRAMMAR, verbose=False))
        return Program(response["choices"][0]["text"], response["usage"]["total_tokens"])


class Rule:
    def generate(self, task, prompt, remaining):
        return Program(formula(TASKS[task][1]), 0)


def _allowed_repair(source):
    # No arbitrary tool output or rejected source text enters the repair context.
    indices = ("x[-1]", "x[0]", "x[1]", "x[-2]")
    return source in {f"def factor(x):\n    return {sign}({a} / {b} - 1.0)"
                      for sign in ("", "-") for a in indices for b in indices}


def solve(task, model, rows, target, *, repair, grant, record):
    """One trial plus at most one repair. Log an intent before each effect."""
    if grant is not True:
        raise PermissionError("No isolated execution grant")
    started = perf_counter()
    result = dict(task=task, repair=repair, attempts=[], tokens=0, tokens_complete=True,
                  calls=0, accepted=False)
    previous, status = "", "budget_exhausted"
    for i in range(LIMITS["attempts"]):
        if perf_counter()-started >= LIMITS["seconds"]:
            status = "budget_exhausted"
            break
        seeded = repair and i == 0
        step = dict(index=i+1, seeded=seeded)
        result["attempts"].append(step)
        if seeded:
            program = Program(formula(-TASKS[task][1]), 0)
        else:
            prompt = _prompt(task, previous, status)
            if len(prompt.encode()) > LIMITS["prompt_bytes"] or result["tokens"] >= LIMITS["tokens"]:
                status = "budget_exhausted"
                break
            step["prompt_sha256"] = digest(prompt)
            record("generate", step)
            result["calls"] += 1
            result["tokens_complete"] = False
            try:
                program = model.generate(task, prompt, LIMITS["tokens"]-result["tokens"])
            except Exception:
                status = "unknown_inference"
                break
            if type(program) is not Program or type(program.tokens) is not int or program.tokens < 0:
                status = "invalid_response"
                break
            result["tokens_complete"] = True
        step["tokens"] = program.tokens
        result["tokens"] += program.tokens
        if (result["tokens"] > LIMITS["tokens"] or perf_counter()-started >= LIMITS["seconds"]):
            status = "budget_exhausted"
            break
        code = program.source
        if type(code) is not str:
            status = "invalid_response"
            break
        if not 0 < len(code) <= 2048 or not code.isascii():
            status = "invalid_source"
            break
        step["source_sha256"] = sha256(code.encode()).hexdigest()
        if _allowed_repair(code):
            step["program"] = code
        record("execute", step)
        receipt = check(code, rows, target)
        step["receipt"] = receipt
        record("graded", step)
        status = receipt["status"]
        if perf_counter()-started >= LIMITS["seconds"]:
            status = "budget_exhausted"
            break
        if status == "ok":
            result["accepted"] = True
            break
        if status not in ("wrong_values", "wrong_sign") or "program" not in step:
            break
        previous = code
    result.update(status=status, seconds=perf_counter()-started)
    record("finished", result)
    return result


def _inputs(plan):
    panel = literature._panel(plan)
    cutoff = plan["sample"]["train_end"]
    closes = panel.history("close", as_of=cutoff)
    if (panel.history("div_cash", as_of=cutoff).ne(0).any().any()
            or panel.history("split_factor", as_of=cutoff).ne(1).any().any()):
        raise ValueError("Unadjusted ratios require action-free histories")
    expected = FactorEngine(panel).compute(list(TASKS), as_of=cutoff)
    for name, (lag, _) in TASKS.items():
        table = expected[name].unstack("symbol").reindex(index=closes.index, columns=closes.columns)
        target = table.iloc[lag:].to_numpy().ravel()
        if not np.isfinite(target).all():
            raise ValueError("Incomplete trusted reference")
        yield name, (windows(closes, lag), target)


def study(root, *, models=(), grant=False):
    if grant is not True:
        raise PermissionError("No isolated execution grant")
    folder = Path(root)/uuid4().hex
    folder.mkdir(parents=True, mode=0o700)
    reader = literature.archive(EvidenceMemory(folder/"sources.sqlite3"))
    plan = literature._plan(literature.citations(reader))
    data = dict(_inputs(plan))
    files = [Path(m) for m in models]
    identities = [checksum(m) if m.is_file() else None for m in files]
    manifest = dict(version="research_code.v1", revision=revision(), limits=LIMITS, rules=TASKS,
                    sample=plan["sample"], literature_sha256=digest(plan), holdout="sealed",
                    input_sha256={k: digest(rows) for k, (rows, _) in data.items()},
                    through=plan["sample"]["train_end"], model_sha256=identities,
                    grammar=GRAMMAR, temperature=0, seed=42, max_tokens=48)
    (folder/"manifest.json").write_text(canonical(manifest))
    report = dict(manifest_sha256=digest(manifest), results=[], unavailable=[], research_trials=0)
    for j, path in enumerate([None, *files]):
        model = Rule()
        if path:
            try:
                model = Coder(path)
                if model.sha256 != identities[j-1]:
                    raise ValueError("Model changed")
                report["llama_cpp_python"] = version("llama-cpp-python")
            except (ImportError, ValueError, RuntimeError, OSError):
                report["unavailable"].append(j)
                continue
        for task, (rows, target) in data.items():
            for repair in (False, True):
                with (folder/f"{j}-{task}-{int(repair)}.jsonl").open("x") as journal:
                    def record(event, fields):
                        print(canonical(dict(event=event, fields=fields)), file=journal, flush=True)

                    r = solve(task, model, rows, target, repair=repair, grant=grant, record=record)
                    report["results"].append(dict(coder=j, **r))
        del model
    (folder/"results.json").write_text(canonical(report))
    return folder
