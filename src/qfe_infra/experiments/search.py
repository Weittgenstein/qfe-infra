"""Generate a finite family without access to data, labels or scores."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from random import Random

from ..factors import compile_expression


@dataclass(frozen=True)
class SearchSpace:
    """A versioned grammar, sampled without replacement under hard limits."""

    budget: int = 12
    seed: int = 13
    windows: tuple[int, ...] = (3, 5, 10, 20)
    max_operators: int = 5
    max_history: int = 64

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a nonnegative search seed")
        for value, limit in ((self.budget, 512), (self.max_operators, 5), (self.max_history, 4096)):
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"Expected a positive integer up to {limit}")
        if (not isinstance(self.windows, tuple) or not 1 <= len(self.windows) <= 16
                or any(type(n) is not int or not 2 <= n <= 4094 for n in self.windows)
                or len(set(self.windows)) != len(self.windows)):
            raise ValueError("Expected 1–16 distinct integer windows between 2 and 4094")

    def declaration(self):
        return {**asdict(self), "windows": list(self.windows), "grammar": "price_volume_v1"}

    def _grammar(self):
        for n in self.windows:
            for fn in ("compound_returns", "ts_std", "ts_min", "ts_max", "ts_rank", "decay_linear"):
                yield 1, f"{fn}(returns, {n})"
            yield 2, f"ts_mean(abs(returns), {n})"
            yield 2, f"ts_zscore(close * volume, {n})"
            yield 3, f"ts_mean((high - low) / open, {n})"
            yield 3, f"correlation(returns, log(close * volume), {n})"
            yield 3, f"ts_mean((close - open) / open, {n})"
            for m in self.windows:
                if n < m:
                    yield 3, f"ts_std(returns, {n}) / ts_std(returns, {m})"
                    yield 5, f"rank(compound_returns(returns, {n})) - rank(ts_std(returns, {m}))"

    def propose(self):
        pool = [source for size, source in self._grammar() if size <= self.max_operators]
        Random(self.seed).shuffle(pool)
        expressions = {}
        for source in pool:
            factor = compile_expression("PROPOSAL", source)
            if factor.lookback > self.max_history:
                continue
            formula = factor.description
            name = "EX_" + sha256(formula.encode()).hexdigest()[:16].upper()
            expressions[name] = formula
            if len(expressions) == self.budget:
                return expressions
        raise ValueError(f"Search budget exceeds admissible family of {len(expressions)}")
