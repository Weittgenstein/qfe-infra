"""A bounded expression language for causal, date-by-symbol factors."""
import ast
from dataclasses import dataclass
import operator

import numpy as np

from ..fundamentals.panel import AMOUNTS, FLOWS, PRIOR
from . import operators as op
from .base import Factor

_FIELDS = {"open", "high", "low", "close", "volume", "returns", "div_cash", "split_factor"}
_FIELDS.update("fin_" + name for name in AMOUNTS)
_FIELDS.update("fin_" + name + "_ttm" for name in FLOWS)
_FIELDS.update("fin_" + name + "_prior_year" for name in PRIOR)
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: lambda x, y: x / y.where(y != 0)}
_UNARY = {"abs": abs, "log": op.log, "sign": op.sign}
_CROSS = {"rank": op.rank, "zscore": op.zscore}
_LAG = {"delay": op.delay, "delta": op.delta, "returns": op.returns}
_ROLLING = {fn.__name__: fn for fn in (
    op.ts_sum, op.ts_mean, op.ts_std, op.ts_min, op.ts_max, op.ts_argmax, op.ts_rank,
    op.ts_zscore, op.decay_linear, op.compound_returns)}
_PAIR = {"correlation": op.correlation, "covariance": op.covariance}


@dataclass(frozen=True)
class ExpressionFactor(Factor):
    """Store the normalized syntax as part of the factor identity."""

    def metadata(self):
        return {**super().metadata(), "expression": self.description}


def compile_expression(name, source):
    """Type-check without executing Python. Only windows can be integer literals."""
    if not isinstance(source, str) or not 0 < len(source) <= 2048 or not source.isascii():
        raise ValueError("Expected a short ASCII factor expression")
    try:
        root = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid factor expression") from exc
    if sum(1 for _ in ast.walk(root)) > 192:
        raise ValueError("Expression exceeds node limit")
    fields = set()

    def matrix(node, depth=1):
        if depth > 16:
            raise ValueError("Expression exceeds depth limit")

        def child(arg):
            return matrix(arg, depth + 1)

        if isinstance(node, ast.Name) and node.id in _FIELDS:
            fields.add(node.id)
            return (2 if node.id == "returns" else 1), lambda data: data[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            history, value = child(node.operand)
            return history, lambda data: -value(data)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, x = child(node.left)
            right, y = child(node.right)
            fn = _BINARY[type(node.op)]
            return max(left, right), lambda data: fn(x(data), y(data))
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
                or node.keywords):
            raise ValueError("Expected a supported numeric panel field or matrix expression")
        key, args = node.func.id, node.args
        if key in _UNARY and len(args) == 1:
            history, value = child(args[0])
            return history, lambda data: _UNARY[key](value(data))
        if key in _CROSS and len(args) == 1:
            history, value = child(args[0])
            fields.update(("eligible", "observed"))

            def cross(data):
                # Apply the child's readiness mask before computing peer statistics.
                ready = data["observed"].rolling(history).sum().eq(history)
                return _CROSS[key](value(data), eligible=data["eligible"] & ready)

            return history, cross
        if (key not in _PAIR and key not in _LAG and key not in _ROLLING
                or len(args) != (3 if key in _PAIR else 2)):
            raise ValueError(f"Unknown operator or wrong arity: {key}")
        window = args[-1]
        minimum = 2 if key in _PAIR or key in ("ts_std", "ts_zscore") else 1
        if (not isinstance(window, ast.Constant) or type(window.value) is not int
                or not minimum <= window.value <= 4096):
            raise ValueError(f"{key} requires an integer window in [{minimum}, 4096]")
        n = window.value
        history, x = child(args[0])
        if key in _PAIR:
            other, y = child(args[1])
            return max(history, other) + n - 1, lambda data: _PAIR[key](x(data), y(data), n)
        if key in _LAG:
            return history + n, lambda data: _LAG[key](x(data), n)
        return history + n - 1, lambda data: _ROLLING[key](x(data), n)

    lookback, evaluate = matrix(root)
    if lookback > 4096:
        raise ValueError("Expression exceeds history limit")

    def formula(data):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return evaluate(data)

    return ExpressionFactor(name, tuple(sorted(fields)), lookback, formula,
                            description=ast.unparse(root))
