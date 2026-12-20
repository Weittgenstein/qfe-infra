"""Fixed stdlib-only worker. Parse untrusted syntax only after the sandbox is in place."""
import ast
import math
import operator
import struct
import sys


MAX_SOURCE = 2048
MAX_ROWS = 12_000
MAX_WIDTH = 64
HEADER = struct.Struct("!HHH")  # source bytes, rows, columns
MAX_REPLY = 3 + MAX_ROWS * 8
ERRORS = frozenset({"forbidden", "invalid_source", "out_of_bounds", "resource_limit",
                    "arithmetic_error", "worker_error"})
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


class _Reject(Exception):
    pass


def _instructions(source, width, rows):
    """Translate one return expression to a bounded stack program. No Python bytecode."""
    if "#" in source:
        raise _Reject("forbidden")
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise _Reject("forbidden")
    fn = tree.body[0]
    arg = fn.args
    if (fn.name != "factor" or fn.decorator_list or fn.returns or getattr(fn, "type_params", ())
            or arg.posonlyargs or arg.kwonlyargs or arg.defaults or arg.vararg or arg.kwarg
            or len(arg.args) != 1 or arg.args[0].arg != "x" or arg.args[0].annotation
            or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return)):
        raise _Reject("forbidden")

    code = []

    def emit(node, depth):
        if depth > 48:
            raise _Reject("resource_limit")
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            code.append(("literal", node.value))
        elif (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
              and node.value.id == "x"):
            index = node.slice
            sign = 1
            if isinstance(index, ast.UnaryOp) and type(index.op) in _UNARY:
                sign = _UNARY[type(index.op)](1)
                index = index.operand
            if not isinstance(index, ast.Constant) or type(index.value) is not int:
                raise _Reject("forbidden")
            offset = sign * index.value
            if not -width <= offset < width:
                raise _Reject("out_of_bounds")
            code.append(("read", offset))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            emit(node.operand, depth + 1)
            code.append(("unary", _UNARY[type(node.op)]))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            emit(node.left, depth + 1)
            emit(node.right, depth + 1)
            code.append(("binary", _BINARY[type(node.op)]))
        else:
            raise _Reject("forbidden")
        if len(code) > 128 or len(code) * rows > 1_000_000:
            raise _Reject("resource_limit")

    emit(fn.body[0].value, 1)
    return code


def _calculate(code, row):
    stack = []
    for kind, operand in code:
        if kind == "read":
            value = row[operand]
        elif kind == "literal":
            value = operand
        elif kind == "unary":
            value = operand(stack.pop())
        else:
            right = stack.pop()
            value = operand(stack.pop(), right)
        if not math.isfinite(value):
            raise ArithmeticError
        stack.append(value)
    return float(stack[0])


def _run(stream):
    size, count, width = HEADER.unpack(stream.read(HEADER.size))
    if not (0 < size <= MAX_SOURCE and 0 < count <= MAX_ROWS and 0 < width <= MAX_WIDTH):
        raise _Reject("resource_limit")
    code = _instructions(stream.read(size).decode("ascii"), width, count)
    layout = struct.Struct(f"!{width}d")
    values = []
    for _ in range(count):
        row = layout.unpack(stream.read(layout.size))
        if not all(math.isfinite(x) and x > 0 for x in row):
            raise _Reject("worker_error")
        values.append(_calculate(code, row))
    if stream.read(1):
        raise _Reject("worker_error")
    return b"ok\n" + struct.pack(f"!{count}d", *values)


def _confine():
    import os
    import resource

    os.environ.clear()
    for limit, value in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0),
                         (resource.RLIMIT_NOFILE, 3), (resource.RLIMIT_NPROC, 0),
                         (resource.RLIMIT_AS, 96 << 20), (resource.RLIMIT_CPU, 2)):
        resource.setrlimit(limit, (value, value))


def _main():
    _confine()
    try:
        result = _run(sys.stdin.buffer)
    except _Reject as exc:
        result = exc.args[0].encode("ascii")
    except (SyntaxError, ValueError):
        result = b"invalid_source"
    except ArithmeticError:
        result = b"arithmetic_error"
    except (MemoryError, RecursionError):
        result = b"resource_limit"
    except Exception:
        result = b"worker_error"
    sys.stdout.buffer.write(result)


if __name__ == "__main__":
    _main()
