"""Expression engine for dimensions, variables and configuration inputs.

Expressions are Onshape-style: ``#width / 2 + 5 mm``, ``2 in``, ``45 deg``,
``sqrt(#a^2 + #b^2)``.  Values carry a dimension (length exponent, angle
exponent) so that ``10 mm * 2`` is a length and ``sin(30 deg)`` is a number.

Base units: millimetre and radian.  A dimensionless result used where a length
is expected is read as millimetres; where an angle is expected, as degrees.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping


class ExpressionError(ValueError):
    pass


@dataclass(frozen=True)
class Quantity:
    value: float
    length: float = 0.0   # exponent of length
    angle: float = 0.0    # exponent of angle

    @property
    def dim(self):
        return (self.length, self.angle)

    def _same(self, o: "Quantity", op: str) -> "Quantity":
        if self.dim != o.dim:
            # a bare number adopts the dimension of the other operand (5 mm + 2 -> 7 mm)
            if self.dim == (0, 0):
                return Quantity(self.value * _bare_factor(o), *o.dim)
            if o.dim == (0, 0):
                return self
            raise ExpressionError(f"cannot {op} {describe(self)} and {describe(o)}")
        return self

    def __add__(self, o):
        o = q(o); a = self._same(o, "add"); b = o._same(self, "add")
        return Quantity(a.value + b.value, *a.dim)

    def __sub__(self, o):
        o = q(o); a = self._same(o, "subtract"); b = o._same(self, "subtract")
        return Quantity(a.value - b.value, *a.dim)

    def __mul__(self, o):
        o = q(o)
        return Quantity(self.value * o.value, self.length + o.length, self.angle + o.angle)

    def __truediv__(self, o):
        o = q(o)
        if o.value == 0:
            raise ExpressionError("division by zero")
        return Quantity(self.value / o.value, self.length - o.length, self.angle - o.angle)

    def __neg__(self):
        return Quantity(-self.value, *self.dim)

    def __pow__(self, o):
        o = q(o)
        if o.dim != (0, 0):
            raise ExpressionError("exponent must be a plain number")
        return Quantity(self.value ** o.value, self.length * o.value, self.angle * o.value)


def _bare_factor(like: Quantity) -> float:
    """Scale applied to a bare number combined with a quantity of dimension `like`."""
    return math.pi / 180.0 if like.dim == (0, 1) else 1.0


def q(x) -> Quantity:
    if isinstance(x, Quantity):
        return x
    if isinstance(x, bool):
        return Quantity(float(x))
    if isinstance(x, (int, float)):
        return Quantity(float(x))
    raise ExpressionError(f"not a number: {x!r}")


def describe(x: Quantity) -> str:
    if x.dim == (0, 0):
        return f"{x.value:g}"
    if x.dim == (1, 0):
        return f"{x.value:g} mm"
    if x.dim == (0, 1):
        return f"{math.degrees(x.value):g} deg"
    return f"{x.value:g} [mm^{x.length:g} rad^{x.angle:g}]"


UNITS = {
    "mm": Quantity(1.0, 1), "cm": Quantity(10.0, 1), "m": Quantity(1000.0, 1),
    "um": Quantity(1e-3, 1), "in": Quantity(25.4, 1), "inch": Quantity(25.4, 1),
    "ft": Quantity(304.8, 1), "mil": Quantity(0.0254, 1),
    "deg": Quantity(math.pi / 180.0, 0, 1), "rad": Quantity(1.0, 0, 1),
}
CONSTANTS = {"pi": Quantity(math.pi), "PI": Quantity(math.pi), "e": Quantity(math.e)}


def _angle_arg(x) -> float:
    x = q(x)
    if x.dim == (0, 1):
        return x.value
    if x.dim == (0, 0):
        return math.radians(x.value)   # bare numbers are degrees
    raise ExpressionError("trig functions need an angle")


def _plain(x, name) -> float:
    x = q(x)
    if x.dim != (0, 0):
        raise ExpressionError(f"{name}() needs a plain number")
    return x.value


def _sqrt(x):
    x = q(x)
    if x.value < 0:
        raise ExpressionError("sqrt of a negative number")
    return Quantity(math.sqrt(x.value), x.length / 2, x.angle / 2)


def _minmax(fn):
    def f(*args):
        qs = [q(a) for a in args]
        d = next((a.dim for a in qs if a.dim != (0, 0)), (0, 0))
        vals = [(a.value * (_bare_factor(Quantity(0, *d)) if a.dim == (0, 0) and d != (0, 0) else 1.0)) for a in qs]
        return Quantity(fn(vals), *d)
    return f


def _keepdim(fn):
    return lambda x: Quantity(fn(q(x).value), *q(x).dim)


FUNCTIONS = {
    "sin": lambda x: Quantity(math.sin(_angle_arg(x))),
    "cos": lambda x: Quantity(math.cos(_angle_arg(x))),
    "tan": lambda x: Quantity(math.tan(_angle_arg(x))),
    "asin": lambda x: Quantity(math.asin(_plain(x, "asin")), 0, 1),
    "acos": lambda x: Quantity(math.acos(_plain(x, "acos")), 0, 1),
    "atan": lambda x: Quantity(math.atan(_plain(x, "atan")), 0, 1),
    "atan2": lambda y, x: Quantity(math.atan2(q(y).value, q(x).value), 0, 1),
    "sqrt": _sqrt,
    "abs": _keepdim(abs), "floor": _keepdim(math.floor), "ceil": _keepdim(math.ceil),
    "round": _keepdim(round),
    "min": _minmax(min), "max": _minmax(max),
    "exp": lambda x: Quantity(math.exp(_plain(x, "exp"))),
    "log": lambda x: Quantity(math.log(_plain(x, "log"))),
}

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: a ** b,
        ast.Mod: lambda a, b: Quantity(math.fmod(a.value, q(b).value), *a.dim)}
_CMP = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}

_UNAMES = "|".join(sorted(UNITS, key=len, reverse=True))
_UNIT_NUM_RE = re.compile(r"(?<![\w.#])(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)\s*(" + _UNAMES + r")\b")
_UNIT_PAR_RE = re.compile(r"\)\s*(" + _UNAMES + r")\b")
_VAR_RE = re.compile(r"#([A-Za-z_]\w*)")


def _preprocess(src: str) -> str:
    s = src.strip().replace("^", "**")
    s = _VAR_RE.sub(r"__v_\1", s)
    s = _UNIT_NUM_RE.sub(r"(\1*__u_\2)", s)      # "10 mm" -> "(10*mm)"
    s = _UNIT_PAR_RE.sub(r")*__u_\1", s)          # "(a+b) mm" -> "(a+b)*mm"
    return s


def evaluate(expr: Any, variables: Mapping[str, Any] | None = None) -> Any:
    """Evaluate an expression to a Quantity (or bool / str for non-numeric values)."""
    variables = variables or {}
    if isinstance(expr, Quantity):
        return expr
    if isinstance(expr, bool):
        return expr
    if isinstance(expr, (int, float)):
        return Quantity(float(expr))
    if not isinstance(expr, str):
        raise ExpressionError(f"cannot evaluate {expr!r}")
    if not expr.strip():
        raise ExpressionError("empty expression")
    try:
        tree = ast.parse(_preprocess(expr), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"syntax error in '{expr}'") from exc

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool):
                return n.value
            if isinstance(n.value, (int, float)):
                return Quantity(float(n.value))
            if isinstance(n.value, str):
                return n.value
            raise ExpressionError(f"unsupported literal {n.value!r}")
        if isinstance(n, ast.Name):
            name = n.id
            if name.startswith("__v_"):
                name = name[4:]
                if name not in variables:
                    raise ExpressionError(f"unknown variable #{name}")
                return _coerce(variables[name])
            if name in variables:
                return _coerce(variables[name])
            if name.startswith("__u_"):
                return UNITS[name[4:]]
            if name in UNITS:
                return UNITS[name]
            if name in CONSTANTS:
                return CONSTANTS[name]
            if name in ("true", "True"):
                return True
            if name in ("false", "False"):
                return False
            raise ExpressionError(f"unknown name '{name}'")
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            return _BIN[type(n.op)](q(a), q(b))
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -q(v)
            if isinstance(n.op, ast.UAdd):
                return q(v)
            if isinstance(n.op, ast.Not):
                return not _truth(v)
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP:
            a, b = ev(n.left), ev(n.comparators[0])
            if isinstance(a, str) or isinstance(b, str):
                if not isinstance(n.ops[0], (ast.Eq, ast.NotEq)):
                    raise ExpressionError("text values can only be compared with == or !=")
                return (a == b) if isinstance(n.ops[0], ast.Eq) else (a != b)
            a, b = q(a), q(b)
            a2, b2 = a._same(b, "compare"), b._same(a, "compare")
            return _CMP[type(n.ops[0])](a2.value, b2.value)
        if isinstance(n, ast.BoolOp):
            vals = [_truth(ev(v)) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.IfExp):
            return ev(n.body) if _truth(ev(n.test)) else ev(n.orelse)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            fn = FUNCTIONS.get(n.func.id)
            if fn is None:
                raise ExpressionError(f"unknown function '{n.func.id}'")
            try:
                return fn(*[ev(a) for a in n.args])
            except (TypeError, ValueError) as exc:
                raise ExpressionError(f"{n.func.id}(): {exc}") from exc
        raise ExpressionError(f"unsupported syntax in '{expr}'")

    try:
        return ev(tree)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ExpressionError(f"math error in '{expr}': {exc}") from exc


def _truth(v) -> bool:
    return bool(v.value) if isinstance(v, Quantity) else bool(v)


def _coerce(v):
    if isinstance(v, (Quantity, bool, str)):
        return v
    return Quantity(float(v))


def length(expr, variables=None) -> float:
    """Evaluate to millimetres."""
    v = evaluate(expr, variables)
    if isinstance(v, bool) or not isinstance(v, Quantity) or v.dim not in ((0, 0), (1, 0)):
        raise ExpressionError(f"'{expr}' is not a length")
    return v.value


def angle(expr, variables=None) -> float:
    """Evaluate to radians (bare numbers are degrees)."""
    v = evaluate(expr, variables)
    if isinstance(v, bool) or not isinstance(v, Quantity) or v.dim not in ((0, 0), (0, 1)):
        raise ExpressionError(f"'{expr}' is not an angle")
    return v.value if v.dim == (0, 1) else math.radians(v.value)


def number(expr, variables=None) -> float:
    v = evaluate(expr, variables)
    if isinstance(v, bool):
        return float(v)
    if not isinstance(v, Quantity) or v.dim != (0, 0):
        raise ExpressionError(f"'{expr}' is not a plain number")
    return v.value


def integer(expr, variables=None) -> int:
    v = number(expr, variables)
    if abs(v - round(v)) > 1e-9:
        raise ExpressionError(f"'{expr}' is not an integer")
    return int(round(v))


def boolean(expr, variables=None) -> bool:
    if isinstance(expr, bool):
        return expr
    return _truth(evaluate(expr, variables))
