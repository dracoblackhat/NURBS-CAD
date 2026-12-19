"""PartScript checker and interpreter.

Scripts never touch Python: the interpreter walks its own syntax tree, so a script can only
do arithmetic, build sketches and call modelling features.  There is no file, network or
module access, and every run has a step budget, a time limit and size limits."""
from __future__ import annotations

import math
import time

import numpy as np

from .. import expressions as ex
from .. import kernel as k
from ..expressions import Quantity
from ..sketch import Sketch, SketchError
from ..state import FeatureError
from .parser import TYPES, UNITS, FeatureDef, FunctionDef, Node, Program, ScriptError, parse

MAX_STEPS = 3_000_000
MAX_SECONDS = 120.0
MAX_DEPTH = 150
MAX_ITEMS = 200_000          # elements in one array / characters in one string
MAX_FEATURES = 5_000         # native feature calls per run
MAX_LOG = 200

# native features a script may not call (file access, assembly plumbing, recursion)
BLOCKED = {"import", "context", "custom", "variable", "sketch"}

UNIT_VALUES = {u: ex.UNITS[u] for u in UNITS}
NUM0 = (0.0, 0.0)


def num(v) -> Quantity:
    return Quantity(float(v))


def is_num(v):
    return isinstance(v, Quantity)


def type_name(v) -> str:
    if v is None:
        return "undefined"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, Quantity):
        if v.dim == (0, 0):
            return "int" if float(v.value).is_integer() else "number"
        if v.dim == (1, 0):
            return "length"
        if v.dim == (0, 1):
            return "angle"
        return f"quantity [mm^{v.length:g} rad^{v.angle:g}]"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "map"
    if isinstance(v, SketchObj):
        return "sketch"
    return type(v).__name__


def conforms(v, t: str) -> bool:
    if t == "any":
        return True
    if t == "number":
        return is_num(v) and v.dim == (0, 0)
    if t == "int":
        return is_num(v) and v.dim == (0, 0) and float(v.value).is_integer()
    if t == "length":
        return is_num(v) and v.dim == (1, 0)
    if t == "angle":
        return is_num(v) and v.dim == (0, 1)
    if t == "bool":
        return isinstance(v, bool)
    if t == "string":
        return isinstance(v, str)
    if t == "vector":
        return isinstance(v, list) and len(v) == 3 and all(is_num(c) for c in v) and len({c.dim for c in v}) == 1
    if t == "array":
        return isinstance(v, list)
    if t == "map":
        return isinstance(v, dict)
    if t == "query":
        return isinstance(v, (str, dict, list))
    if t == "sketch":
        return isinstance(v, SketchObj)
    return False


def _fmt(x: float) -> str:
    r = float(f"{x:.10g}")
    return str(int(r)) if r.is_integer() and abs(r) < 1e15 else f"{r:.10g}"


def show(v) -> str:
    if v is None:
        return "undefined"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, Quantity):
        if v.dim == (0, 0):
            return _fmt(v.value)
        if v.dim == (0, 1):
            return f"{_fmt(math.degrees(v.value))} deg"
        if v.angle == 0:
            return f"{_fmt(v.value)} mm" + ("" if v.length == 1 else f"^{v.length:g}")
        return ex.describe(v)
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "[" + ", ".join(show(x) for x in v[:50]) + (", ..." if len(v) > 50 else "") + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{a}: {show(b)}" for a, b in list(v.items())[:50]) + "}"
    if isinstance(v, SketchObj):
        return f"sketch({v.id})"
    return str(v)


class SketchObj:
    """A sketch being drawn by a script.  It becomes a real sketch of the feature tree the
    first time it is used by a feature (or when solve() is called)."""

    def __init__(self, run: "Run", sid: str, plane):
        self.run, self.id, self.plane = run, sid, plane
        self.sk = Sketch()
        self.done = False
        self.info = None

    def commit(self):
        if not self.done:
            self.info = self.run.native("sketch", {"plane": self.plane, **self.sk.to_dict()}, self.id)
            self.done = True
        return self.id


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        self.value = value


# --------------------------------------------------------------------------- built-in functions
def _plain(v, what):
    if not (is_num(v) and v.dim == (0, 0)):
        raise ScriptError(f"{what} must be a plain number, got {type_name(v)}")
    return v.value


def _ang(v, fn):
    if is_num(v) and v.dim in ((0, 1), (0, 0)):
        return v.value
    raise ScriptError(f"{fn}() needs an angle (or a number of radians), got {type_name(v)}")


def _numarg(v, fn):
    if not is_num(v):
        raise ScriptError(f"{fn}() needs a number, got {type_name(v)}")
    return v


def _same(vals, fn):
    vals = [_numarg(v, fn) for v in vals]
    if len({v.dim for v in vals}) > 1:
        raise ScriptError(f"{fn}() arguments must have the same units")
    return vals


def _int(v, what):
    x = _plain(v, what)
    if not float(x).is_integer():
        raise ScriptError(f"{what} must be a whole number, got {x:g}")
    return int(x)


def _arr(v, fn):
    if not isinstance(v, list):
        raise ScriptError(f"{fn}() needs an array, got {type_name(v)}")
    return v


def _vec(v, fn):
    v = _arr(v, fn)
    if not v or not all(is_num(c) for c in v) or len({c.dim for c in v}) != 1:
        raise ScriptError(f"{fn}() needs a vector of numbers with the same units")
    return v


def _b_minmax(pick):
    def f(run, *a):
        vals = a[0] if len(a) == 1 and isinstance(a[0], list) else list(a)
        if not vals:
            raise ScriptError("min/max of nothing")
        vals = _same(vals, "min/max")
        return pick(vals, key=lambda q: q.value)
    return f


def _b_range(run, a, b=None, step=None):
    lo, hi = (0, _int(a, "range bound")) if b is None else (_int(a, "range bound"), _int(b, "range bound"))
    st = 1 if step is None else _int(step, "range step")
    if st == 0:
        raise ScriptError("range step cannot be 0")
    if abs(hi - lo) // abs(st) > MAX_ITEMS:
        raise ScriptError("range is too large")
    return [num(i) for i in range(lo, hi, st)]


def _b_size(run, v):
    if isinstance(v, (list, dict, str)):
        return num(len(v))
    raise ScriptError(f"size() needs an array, map or string, got {type_name(v)}")


def _b_cross(run, a, b):
    a, b = _vec(a, "cross"), _vec(b, "cross")
    if len(a) != 3 or len(b) != 3:
        raise ScriptError("cross() needs two 3D vectors")
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _b_dot(run, a, b):
    a, b = _vec(a, "dot"), _vec(b, "dot")
    if len(a) != len(b):
        raise ScriptError("dot() needs vectors of the same size")
    out = a[0] * b[0]
    for x, y in zip(a[1:], b[1:]):
        out = Quantity(out.value + x.value * y.value, *out.dim)
    return out


def _b_norm(run, a):
    a = _vec(a, "norm")
    return Quantity(math.sqrt(sum(c.value ** 2 for c in a)), *a[0].dim)


def _b_normalize(run, a):
    n = _b_norm(run, a).value
    if n < 1e-300:
        raise ScriptError("cannot normalize a zero vector")
    return [num(c.value / n) for c in a]


def _b_slice(run, a, i, j=None):
    i = _int(i, "slice index")
    j = None if j is None else _int(j, "slice index")
    if isinstance(a, (list, str)):
        return a[i:j]
    raise ScriptError("slice() needs an array or string")


def _b_sum(run, a):
    a = _arr(a, "sum")
    if not a:
        return num(0)
    vals = _same(a, "sum")
    return Quantity(sum(v.value for v in vals), *vals[0].dim)


def _b_sqrt(run, v):
    v = _numarg(v, "sqrt")
    if v.value < 0:
        raise ScriptError("sqrt of a negative value")
    return Quantity(math.sqrt(v.value), v.length / 2, v.angle / 2)


def _keep(fn, name):
    def f(run, v):
        v = _numarg(v, name)
        return Quantity(float(fn(v.value)), *v.dim)
    return f


def _trig(fn, name):
    return lambda run, v: num(fn(_ang(v, name)))


def _atrig(fn, name):
    def f(run, v):
        x = _plain(v, f"{name}() argument")
        if name in ("asin", "acos") and abs(x) > 1 + 1e-12:
            raise ScriptError(f"{name}() argument out of range: {x:g}")
        return Quantity(fn(max(-1.0, min(1.0, x)) if name != "atan" else x), 0, 1)
    return f


def _b_atan2(run, y, x):
    y, x = _same([y, x], "atan2")
    return Quantity(math.atan2(y.value, x.value), 0, 1)


def _b_append(run, a, v):
    a = _arr(a, "append")
    if len(a) >= MAX_ITEMS:
        raise ScriptError("array is too large")
    return a + [v]


def _b_concat(run, *arrs):
    out = []
    for a in arrs:
        out += _arr(a, "concat")
    if len(out) > MAX_ITEMS:
        raise ScriptError("array is too large")
    return out


def _b_str(run, *vals):
    return "".join(show(v) for v in vals)


def _b_error(run, *vals):
    raise ScriptError("".join(show(v) for v in vals) or "error")


def _b_assert(run, cond, *msg):
    if cond is not True:
        raise ScriptError("".join(show(v) for v in msg) or "assertion failed")


def _b_print(run, *vals):
    if len(run.log) < MAX_LOG:
        run.log.append(" ".join(show(v) for v in vals)[:2000])


def _b_vector(run, x, y, z=None):
    v = [x, y] if z is None else [x, y, z]
    return _vec(v, "vector")


def _b_keys(run, m):
    if not isinstance(m, dict):
        raise ScriptError("keys() needs a map")
    return list(m.keys())


def _b_values(run, m):
    if not isinstance(m, dict):
        raise ScriptError("values() needs a map")
    return list(m.values())


def _b_has(run, m, key):
    if isinstance(m, dict):
        return key in m
    if isinstance(m, list):
        return any(_equal(key, x) for x in m)
    raise ScriptError("has() needs a map or array")


def _b_round(run, v, digits=None):
    v = _numarg(v, "round")
    d = 0 if digits is None else _int(digits, "digits")
    return Quantity(float(round(v.value, d)), *v.dim)


def _b_exp(run, v):
    x = _plain(v, "exp() argument")
    if x > 700:
        raise ScriptError("exp() overflow")
    return num(math.exp(x))


def _b_log(run, v):
    x = _plain(v, "log() argument")
    if x <= 0:
        raise ScriptError("log() of a non-positive value")
    return num(math.log(x))


def _b_merge(run, a, b):
    if not (isinstance(a, dict) and isinstance(b, dict)):
        raise ScriptError("merge() needs two maps")
    return {**a, **b}


# name -> (function, min args, max args or None)
BUILTINS = {
    "sin": (_trig(math.sin, "sin"), 1, 1), "cos": (_trig(math.cos, "cos"), 1, 1), "tan": (_trig(math.tan, "tan"), 1, 1),
    "asin": (_atrig(math.asin, "asin"), 1, 1), "acos": (_atrig(math.acos, "acos"), 1, 1),
    "atan": (_atrig(math.atan, "atan"), 1, 1), "atan2": (_b_atan2, 2, 2),
    "sqrt": (_b_sqrt, 1, 1), "abs": (_keep(abs, "abs"), 1, 1), "floor": (_keep(math.floor, "floor"), 1, 1),
    "ceil": (_keep(math.ceil, "ceil"), 1, 1), "round": (_b_round, 1, 2), "exp": (_b_exp, 1, 1), "log": (_b_log, 1, 1),
    "min": (_b_minmax(min), 1, None), "max": (_b_minmax(max), 1, None),
    "size": (_b_size, 1, 1), "append": (_b_append, 2, 2), "concat": (_b_concat, 1, None), "range": (_b_range, 1, 3),
    "reverse": (lambda run, a: list(reversed(_arr(a, "reverse"))), 1, 1), "slice": (_b_slice, 2, 3),
    "sum": (_b_sum, 1, 1), "keys": (_b_keys, 1, 1), "values": (_b_values, 1, 1), "has": (_b_has, 2, 2),
    "merge": (_b_merge, 2, 2),
    "vector": (_b_vector, 2, 3), "dot": (_b_dot, 2, 2), "cross": (_b_cross, 2, 2), "norm": (_b_norm, 1, 1),
    "normalize": (_b_normalize, 1, 1),
    "str": (_b_str, 0, None), "print": (_b_print, 0, None), "error": (_b_error, 0, None), "assert": (_b_assert, 1, None),
    "typeOf": (lambda run, v: type_name(v), 1, 1), "isUndefined": (lambda run, v: v is None, 1, 1),
    # modelling built-ins (need a model; see Run)
    "sketch": (lambda run, plane="top": run.new_sketch(plane), 0, 1),
    "bodies": (lambda run: list(run.state().solid_ids()), 0, 0),
    "faces": (lambda run, sel: run.names(sel, "face"), 1, 1),
    "edges": (lambda run, sel: run.names(sel, "edge"), 1, 1),
    "evCount": (lambda run, sel, kind="face": num(len(run.select(sel, _kind(kind), True))), 1, 2),
    "evVolume": (lambda run, sel=None: run.measure(sel, "volume"), 0, 1),
    "evArea": (lambda run, sel: run.measure(sel, "area"), 1, 1),
    "evLength": (lambda run, sel: run.measure(sel, "length"), 1, 1),
    "evBox": (lambda run, sel=None: run.box(sel), 0, 1),
    "evCenter": (lambda run, sel, kind="body": run.centre(sel, _kind(kind)), 1, 2),
    "evPlane": (lambda run, sel: run.face_plane(sel), 1, 1),
    "getVariable": (lambda run, name: run.get_variable(name), 1, 1),
    "setVariable": (lambda run, name, value: run.set_variable(name, value), 2, 2),
    "hasVariable": (lambda run, name: name in run.state().variables, 1, 1),
}
CONSTANTS = {"PI": num(math.pi), "E": num(math.e), **UNIT_VALUES}
SKETCH_METHODS = {"point": (2, 3), "line": (4, 5), "circle": (3, 4), "arc": (6, 7), "spline": (1, 2),
                  "polyline": (1, 2), "polygon": (1, 1), "rectangle": (4, 4), "constrain": (2, None), "solve": (0, 0)}


def _kind(v):
    if v not in ("face", "edge", "body"):
        raise ScriptError("kind must be \"face\", \"edge\" or \"body\"")
    return v


def _equal(a, b) -> bool:
    if isinstance(a, Quantity) and isinstance(b, Quantity):
        return a.dim == b.dim and a.value == b.value
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[x], b[x]) for x in a)
    return a is b if isinstance(a, SketchObj) else a == b


# --------------------------------------------------------------------------- static checks
def native_names() -> list:
    from ..features import REGISTRY
    return sorted(n for n in REGISTRY if n not in BLOCKED)


class Checker:
    """Finds mistakes that do not need a run: unknown names and functions, wrong argument
    counts, duplicate declarations, assignment to constants, stray break/continue."""

    def __init__(self, prog: Program):
        self.prog = prog
        self.errors: list[ScriptError] = []
        self.natives = set(native_names())
        self.scopes: list[dict] = []
        self.loops = 0
        self.fn: FunctionDef | None = None

    def err(self, msg, node):
        self.errors.append(ScriptError(msg, node.line, node.col))

    def declare(self, name, node, const=False):
        if name in self.scopes[-1]:
            self.err(f"'{name}' is already declared in this block", node)
        self.scopes[-1][name] = const

    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        return None

    def run(self) -> list:
        self.scopes = [{}]
        for name in self.prog.functions:
            if name in BUILTINS or name in self.natives:
                f = self.prog.functions[name]
                self.errors.append(ScriptError(f"function name '{name}' is taken by a built-in", f.line, 1))
        for d in self.prog.consts:
            self.stmt(d)
        for f in self.prog.functions.values():
            self.fn = f
            self.scopes.append({})
            for typ, pn in f.params:
                if pn in self.scopes[-1]:
                    self.errors.append(ScriptError(f"parameter '{pn}' is repeated", f.line, 1))
                self.scopes[-1][pn] = False
            self.block(f.body, new_scope=False)
            self.scopes.pop()
            if f.returns and not self._returns(f.body):
                self.errors.append(ScriptError(f"function '{f.name}' may end without returning a {f.returns}", f.line, 1))
        self.fn = None
        for ft in self.prog.features.values():
            self.scopes.append({})
            for key, e in ft.meta.items():
                self.expr(e)
            for p in ft.params:
                if p.default is not None:
                    self.expr(p.default)
                if p.spec is not None:
                    self.expr(p.spec)
                    bad = [key for key, _ in p.spec.a if key not in ("label", "description", "min", "max", "options")]
                    if bad:
                        self.err(f"unknown parameter setting '{bad[0]}' (use label, description, min, max, options)", p.spec)
                if p.type == "enum" and not (p.spec and any(key == "options" for key, _ in p.spec.a)):
                    self.errors.append(ScriptError(f"enum parameter '{p.name}' needs options", p.line, 1))
                self.scopes[-1][p.name] = True
            self.block(ft.body, new_scope=True)
            self.scopes.pop()
        return self.errors

    def _returns(self, n: Node) -> bool:
        if n.kind == "return":
            return True
        if n.kind == "block":
            return any(self._returns(s) for s in n.a)
        if n.kind == "if":
            return n.c is not None and self._returns(n.b) and self._returns(n.c)
        if n.kind == "expr" and n.a.kind == "call" and n.a.a.kind == "name" and n.a.a.a == "error":
            return True
        return False

    def block(self, n: Node, new_scope=True):
        if new_scope:
            self.scopes.append({})
        for s in n.a:
            self.stmt(s)
        if new_scope:
            self.scopes.pop()

    def stmt(self, n: Node):
        kd = n.kind
        if kd == "block":
            self.block(n)
        elif kd == "decl":
            if n.c is not None:
                self.expr(n.c)
            self.declare(n.a, n, n.d)
        elif kd == "if":
            self.expr(n.a)
            self.scoped(n.b)
            if n.c is not None:
                self.scoped(n.c)
        elif kd == "while":
            self.expr(n.a)
            self.loop(n.b)
        elif kd == "for":
            self.scopes.append({})
            for part in (n.a, n.c):
                if part is not None:
                    self.stmt(part)
            if n.b is not None:
                self.expr(n.b)
            self.loop(n.d)
            self.scopes.pop()
        elif kd == "forin":
            self.expr(n.b)
            self.scopes.append({n.a: False})
            self.loop(n.c)
            self.scopes.pop()
        elif kd == "return":
            if n.a is not None:
                self.expr(n.a)
                if self.fn is None:
                    self.err("a feature body cannot return a value (use 'return;')", n)
                elif self.fn.returns is None:
                    self.err(f"function '{self.fn.name}' declares no return type", n)
            elif self.fn is not None and self.fn.returns:
                self.err(f"function '{self.fn.name}' must return a {self.fn.returns}", n)
        elif kd in ("break", "continue"):
            if not self.loops:
                self.err(f"'{kd}' outside a loop", n)
        elif kd == "assign":
            self.expr(n.c)
            t = n.a
            self.expr(t)
            while t.kind in ("index", "member"):
                t = t.a
            if t.kind != "name":
                self.err("cannot assign to this expression", n)
            elif self.lookup(t.a) is True:
                self.err(f"'{t.a}' is constant and cannot be changed", n)
        elif kd == "expr":
            self.expr(n.a)

    def scoped(self, n: Node):
        self.scopes.append({})
        self.stmt(n) if n.kind != "block" else self.block(n, new_scope=False)
        self.scopes.pop()

    def loop(self, n: Node):
        self.loops += 1
        self.scoped(n)
        self.loops -= 1

    def expr(self, n: Node):
        kd = n.kind
        if kd == "name":
            if self.lookup(n.a) is None and n.a not in CONSTANTS:
                if n.a in BUILTINS or n.a in self.natives or n.a in self.prog.functions:
                    self.err(f"'{n.a}' is a function; call it with ()", n)
                else:
                    self.err(f"unknown name '{n.a}'", n)
        elif kd == "call":
            for a in n.b:
                self.expr(a)
            c = n.a
            if c.kind == "name":
                nm, na = c.a, len(n.b)
                if nm in self.prog.functions:
                    want = len(self.prog.functions[nm].params)
                    if na != want:
                        self.err(f"function '{nm}' takes {want} argument(s), got {na}", n)
                elif nm in BUILTINS:
                    _, lo, hi = BUILTINS[nm]
                    if na < lo or (hi is not None and na > hi):
                        self.err(f"{nm}() takes {lo if lo == hi else f'{lo} to {hi}' if hi is not None else f'at least {lo}'} "
                                 f"argument(s), got {na}", n)
                elif nm in self.natives:
                    if na != 1:
                        self.err(f"feature function {nm}() takes one map of parameters", n)
                elif nm in BLOCKED:
                    self.err(f"'{nm}' cannot be called from a script", n)
                else:
                    self.err(f"unknown function '{nm}'", n)
            elif c.kind == "member":
                self.expr(c.a)
                if c.b not in SKETCH_METHODS:
                    self.err(f"unknown method '{c.b}' (sketch methods: {', '.join(SKETCH_METHODS)})", n)
                else:
                    lo, hi = SKETCH_METHODS[c.b]
                    if len(n.b) < lo or (hi is not None and len(n.b) > hi):
                        self.err(f"sketch.{c.b}() got {len(n.b)} argument(s)", n)
            else:
                self.err("this expression cannot be called", n)
        elif kd in ("bin",):
            self.expr(n.b)
            self.expr(n.c)
        elif kd in ("un", "unit"):
            self.expr(n.b if kd == "un" else n.a)
        elif kd == "paren":
            self.expr(n.a)
        elif kd == "cond":
            self.expr(n.a)
            self.expr(n.b)
            self.expr(n.c)
        elif kd == "index":
            self.expr(n.a)
            self.expr(n.b)
        elif kd == "member":
            self.expr(n.a)
        elif kd == "array":
            for a in n.a:
                self.expr(a)
        elif kd == "map":
            seen = set()
            for key, e in n.a:
                if key in seen:
                    self.err(f"map key '{key}' is repeated", n)
                seen.add(key)
                self.expr(e)


# --------------------------------------------------------------------------- execution
class Run:
    """One evaluation of a script.  ``ctx`` is the feature context (None for constant folding)."""

    def __init__(self, prog: Program, ctx=None, max_steps=MAX_STEPS, max_seconds=MAX_SECONDS):
        self.prog, self.ctx = prog, ctx
        self.steps, self.max_steps = 0, max_steps
        self.deadline = time.monotonic() + max_seconds
        self.depth = 0
        self.log: list[str] = []
        self.sub: list[str] = []
        self.counts: dict = {}
        self.globals: dict = {}
        self.scopes: list[dict] = [self.globals]
        self.node: Node | None = None
        for d in prog.consts:
            self.exec(d)

    # -- model access -------------------------------------------------------
    def state(self):
        if self.ctx is None:
            raise ScriptError("the model is not available here")
        return self.ctx.state

    def new_id(self, kind, given=None):
        if given is not None:
            if not isinstance(given, str) or not given.replace("_", "a").isalnum():
                raise ScriptError("id must be a string of letters, digits and _")
            sid = f"{self.ctx.fid}_{given}"
            if sid in self.sub:
                raise ScriptError(f"id '{given}' is used twice")
        else:
            while True:
                self.counts[kind] = self.counts.get(kind, 0) + 1
                sid = f"{self.ctx.fid}_{kind}{self.counts[kind]}"
                if sid not in self.sub:
                    break
        return sid

    def new_sketch(self, plane):
        self.state()
        given = None
        if isinstance(plane, dict) and ("plane" in plane or "id" in plane) and "normal" not in plane:
            given, plane = plane.get("id"), plane.get("plane", "top")
        sid = self.new_id("sketch", given)
        self.sub.append(sid)
        return SketchObj(self, sid, self.to_json(plane))

    def native(self, kind, params, sid):
        from ..features import REGISTRY, Ctx
        if len(self.sub) > MAX_FEATURES:
            raise ScriptError(f"more than {MAX_FEATURES} feature calls in one script run")
        if time.monotonic() > self.deadline:
            raise ScriptError("script ran out of time")
        try:
            return REGISTRY[kind](Ctx(self.ctx.state, sid), params)
        except ScriptError:
            raise
        except (FeatureError, k.KernelError, ex.ExpressionError, SketchError) as e:
            raise ScriptError(f"{kind}: {e}") from e
        except (KeyError, TypeError, IndexError, ValueError, AttributeError) as e:
            raise ScriptError(f"{kind}: bad parameters ({type(e).__name__}: {e})") from e
        except Exception as e:      # OpenCascade failures
            raise ScriptError(f"{kind}: geometry kernel error ({type(e).__name__})") from e

    def call_native(self, kind, arg):
        if not isinstance(arg, dict):
            raise ScriptError(f"{kind}() takes one map of parameters, e.g. {kind}({{ ... }})")
        st = self.state()
        params = self.to_json(arg)
        sid = self.new_id(kind, params.pop("id", None))
        before = set(st.bodies)
        self.sub.append(sid)
        info = self.native(kind, params, sid)
        made = info.get("bodies") if isinstance(info, dict) else None
        if not (isinstance(made, list) and all(isinstance(b, str) for b in made)):
            made = [b for b in self.ctx.state.bodies if b not in before]
        return {"id": sid, "bodies": [b for b in made if b in self.ctx.state.bodies], "info": self.from_json(info)}

    def to_json(self, v):
        """Script value -> plain feature parameter (mm, and angles as explicit radians)."""
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, Quantity):
            if v.dim == (0, 0):
                return int(v.value) if float(v.value).is_integer() and abs(v.value) < 2 ** 53 else v.value
            if v.dim == (1, 0):
                return v.value
            if v.dim == (0, 1):
                return f"{v.value!r} rad"
            raise ScriptError(f"a feature parameter cannot be a {type_name(v)}")
        if isinstance(v, list):
            return [self.to_json(x) for x in v]
        if isinstance(v, dict):
            return {a: self.to_json(b) for a, b in v.items() if b is not None}
        if isinstance(v, SketchObj):
            return v.commit()
        raise ScriptError(f"cannot pass a {type_name(v)} to a feature")

    def from_json(self, v, depth=0):
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, float, np.integer, np.floating)):
            return num(v)
        if isinstance(v, Quantity):
            return v
        if isinstance(v, np.ndarray):
            v = v.tolist()
        if depth > 12:
            return None
        if isinstance(v, (list, tuple)):
            return [self.from_json(x, depth + 1) for x in v[:MAX_ITEMS]]
        if isinstance(v, dict):
            return {str(a): self.from_json(b, depth + 1) for a, b in v.items()}
        return str(v)

    def select(self, sel, kind, allow_empty=False):
        try:
            return self.state().select(self.to_json(sel), kind, allow_empty=allow_empty)
        except (FeatureError, KeyError, TypeError, ValueError) as e:
            raise ScriptError(f"selection: {e}") from e

    def names(self, sel, kind):
        st = self.state()
        out = []
        cache = {}
        for s in self.select(sel, kind, True):
            if kind == "face":
                nm = st.face_name(s)
            else:
                bid = st.body_of(s)
                if bid not in cache:
                    cache[bid] = st.edge_names(bid) if bid else {}
                nm = cache[bid].get(k.Key(s))
            if nm:
                out.append(f"{kind}:{nm}")
        return out

    def measure(self, sel, what):
        st = self.state()
        if what == "volume":
            ids = st.solid_ids() if sel is None else self.select(sel, "body")
            return Quantity(sum(k.volume(st.bodies[b]) for b in ids), 3, 0)
        if what == "length":
            return Quantity(sum(k.length_of(e) for e in self.select(sel, "edge")), 1, 0)
        js = self.to_json(sel)
        if isinstance(js, str) and js in st.bodies:
            return Quantity(k.area(st.bodies[js]), 2, 0)
        return Quantity(sum(k.area(f) for f in self.select(sel, "face")), 2, 0)

    def _lenvec(self, a):
        return [Quantity(float(c), 1, 0) for c in a]

    def box(self, sel):
        st = self.state()
        ids = st.solid_ids() if sel is None else self.select(sel, "body")
        if not ids:
            raise ScriptError("evBox: no bodies")
        lo, hi = k.bbox(k.compound([st.bodies[b] for b in ids]))
        return {"min": self._lenvec(lo), "max": self._lenvec(hi)}

    def centre(self, sel, kind):
        st = self.state()
        items = self.select(sel, kind)
        shapes = [st.bodies[b] for b in items] if kind == "body" else items
        return self._lenvec(k.center(shapes[0] if len(shapes) == 1 else k.compound(shapes)))

    def face_plane(self, sel):
        fs = self.select(sel, "face")
        if len(fs) != 1:
            raise ScriptError(f"evPlane needs exactly one face (got {len(fs)})")
        try:
            o, n = k.face_plane(fs[0])
        except k.KernelError as e:
            raise ScriptError(f"evPlane: {e}") from e
        return {"origin": self._lenvec(o), "normal": [num(c) for c in n]}

    def get_variable(self, name):
        v = self.state().variables.get(name)
        if v is None:
            raise ScriptError(f"variable #{name} is not defined")
        return v if isinstance(v, (Quantity, bool, str)) else self.from_json(v)

    def set_variable(self, name, value):
        if not isinstance(name, str) or not name.replace("_", "a").isalnum() or name[0].isdigit():
            raise ScriptError(f"bad variable name {show(name)}")
        if not isinstance(value, (Quantity, bool, str)):
            raise ScriptError("a variable must be a number, quantity, bool or string")
        self.state().variables[name] = value

    # -- sketch methods -----------------------------------------------------
    def _mm(self, v, what="coordinate"):
        if is_num(v) and v.dim in ((1, 0), (0, 0)):
            return v.value
        raise ScriptError(f"sketch {what} must be a length, got {type_name(v)}")

    def _pts(self, arr):
        out = []
        for p in _arr(arr, "points"):
            if not (isinstance(p, list) and len(p) == 2):
                raise ScriptError("sketch points are [x, y] pairs")
            out.append((self._mm(p[0]), self._mm(p[1])))
        return out

    def sketch_method(self, s: SketchObj, name, args):
        if name == "solve":
            s.commit()
            return self.from_json((s.info or {}).get("solve"))
        if s.done:
            raise ScriptError("this sketch is already used by a feature and cannot be changed")
        sk = s.sk
        if len(sk.entities) > 20_000:
            raise ScriptError("sketch is too large")
        try:
            if name == "constrain":
                ctype, rest = args[0], list(args[1:])
                kw = self.to_json(rest.pop()) if rest and isinstance(rest[-1], dict) else {}
                value = None
                if rest and not isinstance(rest[-1], str):
                    value = self.to_json(rest.pop())
                if not isinstance(ctype, str) or not all(isinstance(r, str) for r in rest):
                    raise ScriptError("constrain(type, entity..., [value], [options])")
                return num(sk.constrain(ctype, *rest, value=value, **kw))
            nco = {"point": 2, "line": 4, "circle": 3, "arc": 6}.get(name)
            if nco:
                kw = {}
                if len(args) > nco:
                    if not isinstance(args[-1], dict):
                        raise ScriptError(f"sketch.{name}(): last argument must be an options map")
                    kw = self.to_json(args[-1])
                co = [self._mm(a) for a in args[:nco]]
                return getattr(sk, name)(*co, **{a: b for a, b in kw.items() if a in ("construction", "id")})
            if name == "spline":
                kw = self.to_json(args[1]) if len(args) > 1 and isinstance(args[1], dict) else {}
                pts = self._pts(args[0])
                if len(pts) < 2:
                    raise ScriptError("a spline needs at least 2 points")
                return sk.spline(pts, **{a: b for a, b in kw.items() if a in ("construction", "closed")})
            if name in ("polyline", "polygon"):
                pts = self._pts(args[0])
                close = name == "polygon" or (len(args) > 1 and args[1] is True)
                if close and len(pts) > 2 and math.dist(pts[0], pts[-1]) < 1e-9:
                    pts = pts[:-1]
                if len(pts) < 2:
                    raise ScriptError(f"{name} needs at least 2 points")
                segs = list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if close and len(pts) > 2 else [])
                return [sk.line(a[0], a[1], b[0], b[1]) for a, b in segs]      # exact joints, no solver load
            if name == "rectangle":
                x0, y0, x1, y1 = (self._mm(a) for a in args)
                return [sk.line(x0, y0, x1, y0), sk.line(x1, y0, x1, y1), sk.line(x1, y1, x0, y1), sk.line(x0, y1, x0, y0)]
        except SketchError as e:
            raise ScriptError(f"sketch: {e}") from e
        raise ScriptError(f"unknown sketch method '{name}'")

    # -- interpreter core ---------------------------------------------------
    def fail(self, msg, node=None):
        node = node or self.node
        return ScriptError(msg, node.line if node else 0, node.col if node else 0)

    def tick(self, node):
        self.steps += 1
        self.node = node
        if self.steps > self.max_steps:
            raise self.fail(f"script exceeded its budget of {self.max_steps} steps (endless loop?)", node)
        if self.steps % 20_000 == 0 and time.monotonic() > self.deadline:
            raise self.fail("script ran out of time", node)

    def find(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s
        return None

    def declare(self, name, value, typ, const, node):
        if typ and typ != "any" and not conforms(value, typ) and not (value is None and not const):
            raise self.fail(f"'{name}' is declared {typ} but the value is {type_name(value)} ({show(value)})", node)
        self.scopes[-1][name] = [value, typ, const]

    def exec(self, n: Node):
        self.tick(n)
        kd = n.kind
        if kd == "expr":
            self.ev(n.a)
        elif kd == "decl":
            self.declare(n.a, None if n.c is None else self.ev(n.c), n.b, n.d, n)
        elif kd == "assign":
            self.assign(n)
        elif kd == "block":
            self.scopes.append({})
            try:
                for s in n.a:
                    self.exec(s)
            finally:
                self.scopes.pop()
        elif kd == "if":
            if self.truth(n.a):
                self.exec(n.b)
            elif n.c is not None:
                self.exec(n.c)
        elif kd == "while":
            while self.truth(n.a):
                try:
                    self.exec(n.b)
                except _Break:
                    break
                except _Continue:
                    pass
        elif kd == "for":
            self.scopes.append({})
            try:
                if n.a is not None:
                    self.exec(n.a)
                while n.b is None or self.truth(n.b):
                    try:
                        self.exec(n.d)
                    except _Break:
                        break
                    except _Continue:
                        pass
                    if n.c is not None:
                        self.exec(n.c)
            finally:
                self.scopes.pop()
        elif kd == "forin":
            seq = self.ev(n.b)
            if isinstance(seq, dict):
                seq = list(seq.keys())
            if not isinstance(seq, list):
                raise self.fail(f"cannot loop over a {type_name(seq)}", n)
            for item in list(seq):
                self.scopes.append({n.a: [item, None, False]})
                try:
                    self.exec(n.c)
                except _Break:
                    break
                except _Continue:
                    pass
                finally:
                    self.scopes.pop()
        elif kd == "return":
            raise _Return(None if n.a is None else self.ev(n.a))
        elif kd == "break":
            raise _Break()
        elif kd == "continue":
            raise _Continue()
        else:
            raise self.fail(f"cannot run '{kd}'", n)

    def truth(self, e: Node) -> bool:
        v = self.ev(e)
        if not isinstance(v, bool):
            raise self.fail(f"condition must be a bool, got {type_name(v)}", e)
        return v

    def assign(self, n: Node):
        value = self.ev(n.c)
        t = n.a
        if n.b != "=":
            value = self.binop(n.b[0], self.ev(t), value, n)
        if t.kind == "name":
            sc = self.find(t.a)
            if sc is None:
                raise self.fail(f"unknown name '{t.a}' (declare it with var)", n)
            slot = sc[t.a]
            if slot[2]:
                raise self.fail(f"'{t.a}' is constant and cannot be changed", n)
            if slot[1] and slot[1] != "any" and not conforms(value, slot[1]):
                raise self.fail(f"'{t.a}' is a {slot[1]}; cannot assign {type_name(value)} ({show(value)})", n)
            slot[0] = value
            return
        box = self.ev(t.a)
        if t.kind == "member":
            if not isinstance(box, dict):
                raise self.fail(f"cannot set .{t.b} on a {type_name(box)}", n)
            box[t.b] = value
            return
        key = self.ev(t.b)
        if isinstance(box, dict):
            if not isinstance(key, str):
                raise self.fail("map keys are strings", n)
            box[key] = value
        elif isinstance(box, list):
            i = self.index_of(key, len(box), n)
            box[i] = value
        else:
            raise self.fail(f"cannot index a {type_name(box)}", n)

    def index_of(self, key, size, n):
        if not (is_num(key) and key.dim == (0, 0) and float(key.value).is_integer()):
            raise self.fail(f"array index must be a whole number, got {show(key)}", n)
        i = int(key.value)
        if not 0 <= i < size:
            raise self.fail(f"index {i} is outside the array (size {size})", n)
        return i

    def ev(self, n: Node):
        self.tick(n)
        kd = n.kind
        if kd == "num":
            return Quantity(n.a)
        if kd == "name":
            sc = self.find(n.a)
            if sc is not None:
                return sc[n.a][0]
            if n.a in CONSTANTS:
                return CONSTANTS[n.a]
            raise self.fail(f"unknown name '{n.a}'", n)
        if kd == "unit":
            v = self.ev(n.a)
            if not (is_num(v) and v.dim == (0, 0)):
                raise self.fail(f"a unit can only follow a plain number, got {type_name(v)}", n)
            u = UNIT_VALUES[n.b]
            return Quantity(v.value * u.value, *u.dim)
        if kd == "paren":
            return self.ev(n.a)
        if kd == "bin":
            op = n.a
            if op in ("&&", "||"):
                left = self.truth(n.b)
                if (op == "&&") != left:
                    return left
                return self.truth(n.c)
            return self.binop(op, self.ev(n.b), self.ev(n.c), n)
        if kd == "un":
            v = self.ev(n.b)
            if n.a == "!":
                if not isinstance(v, bool):
                    raise self.fail(f"! needs a bool, got {type_name(v)}", n)
                return not v
            if isinstance(v, list):
                return [self.neg(x, n) for x in v] if n.a == "-" else v
            return self.neg(v, n) if n.a == "-" else self.neg(self.neg(v, n), n)
        if kd == "call":
            return self.call(n)
        if kd == "str" or kd == "bool":
            return n.a
        if kd == "undef":
            return None
        if kd == "array":
            if len(n.a) > MAX_ITEMS:
                raise self.fail("array is too large", n)
            return [self.ev(x) for x in n.a]
        if kd == "map":
            return {key: self.ev(e) for key, e in n.a}
        if kd == "cond":
            return self.ev(n.b) if self.truth(n.a) else self.ev(n.c)
        if kd == "index":
            box, key = self.ev(n.a), self.ev(n.b)
            if isinstance(box, dict):
                if not isinstance(key, str):
                    raise self.fail("map keys are strings", n)
                return box.get(key)
            if isinstance(box, list):
                return box[self.index_of(key, len(box), n)]
            if isinstance(box, str):
                return box[self.index_of(key, len(box), n)]
            raise self.fail(f"cannot index a {type_name(box)}", n)
        if kd == "member":
            box = self.ev(n.a)
            if isinstance(box, dict):
                return box.get(n.b)
            if isinstance(box, SketchObj):
                if n.b == "id":
                    return box.id
                raise self.fail(f"a sketch has no field '{n.b}' (use .id, or call a method)", n)
            if isinstance(box, list) and n.b in ("x", "y", "z") and len(box) > "xyz".index(n.b):
                return box["xyz".index(n.b)]
            raise self.fail(f"cannot read .{n.b} of a {type_name(box)}", n)
        raise self.fail(f"cannot evaluate '{kd}'", n)

    def neg(self, v, n):
        if not is_num(v):
            raise self.fail(f"cannot negate a {type_name(v)}", n)
        return Quantity(-v.value, *v.dim)

    def binop(self, op, a, b, n):
        if op in ("==", "!="):
            return _equal(a, b) == (op == "==")
        if is_num(a) and is_num(b):
            if op in ("+", "-", "%", "<", "<=", ">", ">="):
                if a.dim != b.dim:
                    raise self.fail(f"units do not match: {type_name(a)} {op} {type_name(b)} ({show(a)} {op} {show(b)})", n)
                if op == "+":
                    return Quantity(a.value + b.value, *a.dim)
                if op == "-":
                    return Quantity(a.value - b.value, *a.dim)
                if op == "%":
                    if b.value == 0:
                        raise self.fail("modulo by zero", n)
                    return Quantity(math.fmod(a.value, b.value), *a.dim)
                return {"<": a.value < b.value, "<=": a.value <= b.value, ">": a.value > b.value,
                        ">=": a.value >= b.value}[op]
            if op == "*":
                return Quantity(a.value * b.value, a.length + b.length, a.angle + b.angle)
            if op == "/":
                if b.value == 0:
                    raise self.fail("division by zero", n)
                return Quantity(a.value / b.value, a.length - b.length, a.angle - b.angle)
            if op == "^":
                if b.dim != (0, 0):
                    raise self.fail("an exponent must be a plain number", n)
                try:
                    r = a.value ** b.value
                except (OverflowError, ZeroDivisionError) as e:
                    raise self.fail(f"cannot compute {show(a)} ^ {show(b)}", n) from e
                if isinstance(r, complex):
                    raise self.fail(f"cannot compute {show(a)} ^ {show(b)}", n)
                return Quantity(r, a.length * b.value, a.angle * b.value)
        if isinstance(a, str) and isinstance(b, str):
            if op == "+":
                if len(a) + len(b) > MAX_ITEMS:
                    raise self.fail("string is too long", n)
                return a + b
            if op in ("<", "<=", ">", ">="):
                return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
        if isinstance(a, list) and isinstance(b, list) and op in ("+", "-"):
            if len(a) != len(b):
                raise self.fail(f"arrays differ in size ({len(a)} and {len(b)})", n)
            return [self.binop(op, x, y, n) for x, y in zip(a, b)]
        if isinstance(a, list) and is_num(b) and op in ("*", "/"):
            return [self.binop(op, x, b, n) for x in a]
        if is_num(a) and isinstance(b, list) and op == "*":
            return [self.binop(op, a, x, n) for x in b]
        hint = " (use str() to build text)" if op == "+" and (isinstance(a, str) or isinstance(b, str)) else ""
        raise self.fail(f"cannot apply {op} to {type_name(a)} and {type_name(b)}{hint}", n)

    def call(self, n: Node):
        c = n.a
        args = [self.ev(a) for a in n.b]
        self.node = n
        try:
            if c.kind == "member":
                obj = self.ev(c.a)
                if not isinstance(obj, SketchObj):
                    raise self.fail(f"a {type_name(obj)} has no method '{c.b}'", n)
                r = self.sketch_method(obj, c.b, args)
                return self.from_json(r) if not isinstance(r, Quantity) else r
            name = c.a
            fn = self.prog.functions.get(name)
            if fn is not None:
                return self.call_user(fn, args, n)
            if name in BUILTINS:
                f, lo, hi = BUILTINS[name]
                if len(args) < lo or (hi is not None and len(args) > hi):
                    raise self.fail(f"{name}() got {len(args)} argument(s)", n)
                return f(self, *args)
            if name in BLOCKED:
                raise self.fail(f"'{name}' cannot be called from a script", n)
            from ..features import REGISTRY
            if name in REGISTRY:
                if len(args) != 1:
                    raise self.fail(f"{name}() takes one map of parameters", n)
                return self.call_native(name, args[0])
            raise self.fail(f"unknown function '{name}'", n)
        except ScriptError as e:
            if not e.line:
                raise ScriptError(e.message, n.line, n.col) from e
            raise

    def call_user(self, fn: FunctionDef, args, n):
        if len(args) != len(fn.params):
            raise self.fail(f"function '{fn.name}' takes {len(fn.params)} argument(s), got {len(args)}", n)
        if self.depth >= MAX_DEPTH:
            raise self.fail("functions are nested too deeply (endless recursion?)", n)
        frame = {}
        for (typ, pn), v in zip(fn.params, args):
            if typ and not conforms(v, typ):
                raise self.fail(f"{fn.name}(): '{pn}' must be a {typ}, got {type_name(v)} ({show(v)})", n)
            frame[pn] = [v, typ, False]
        saved = self.scopes
        self.scopes = [self.globals, frame]
        self.depth += 1
        result = None
        try:
            for s in fn.body.a:
                self.exec(s)
        except _Return as r:
            result = r.value
        finally:
            self.depth -= 1
            self.scopes = saved
        if fn.returns and not conforms(result, fn.returns):
            raise self.fail(f"function '{fn.name}' must return a {fn.returns}, got {type_name(result)}", n)
        return result

    # -- feature entry ------------------------------------------------------
    def bind_params(self, ft: FeatureDef, args: dict, raw: bool) -> dict:
        """Check and convert feature arguments.  ``raw`` arguments are document values
        (numbers or expression strings); otherwise they are already script values."""
        unknown = [a for a in args if a not in {p.name for p in ft.params}]
        if unknown:
            raise ScriptError(f"{ft.name} has no parameter '{unknown[0]}' "
                              f"(parameters: {', '.join(p.name for p in ft.params) or 'none'})", ft.line, 1)
        frame = {}
        self.scopes = [self.globals, frame]
        for p in ft.params:
            spec = self.ev(p.spec) if p.spec is not None else {}
            if args.get(p.name) is not None:
                v = self.convert(p, args[p.name]) if raw else args[p.name]
            elif p.default is not None:
                v = self.ev(p.default)
            else:
                raise ScriptError(f"{ft.name}: parameter '{p.name}' is required", p.line, 1)
            want = "string" if p.type == "enum" else p.type
            if v is None and p.default is not None:          # "= undefined": optional parameter
                frame[p.name] = [None, None, True]
                continue
            if not conforms(v, want):
                raise ScriptError(f"{ft.name}: parameter '{p.name}' must be a {p.type}, got {type_name(v)} ({show(v)})",
                                  p.line, 1)
            if p.type == "enum":
                opts = spec.get("options")
                if not (isinstance(opts, list) and opts and all(isinstance(o, str) for o in opts)):
                    raise ScriptError(f"{ft.name}: options of '{p.name}' must be an array of strings", p.line, 1)
                if v not in opts:
                    raise ScriptError(f"{ft.name}: '{p.name}' must be one of {', '.join(opts)} (got {v})", p.line, 1)
            for bound, bad in (("min", lambda a, b: a < b), ("max", lambda a, b: a > b)):
                lim = spec.get(bound)
                if lim is not None and is_num(v):
                    if not (is_num(lim) and lim.dim == v.dim):
                        raise ScriptError(f"{ft.name}: {bound} of '{p.name}' must be a {p.type}", p.line, 1)
                    if bad(v.value, lim.value):
                        raise ScriptError(f"{ft.name}: '{p.name}' = {show(v)} is {'below' if bound == 'min' else 'above'} "
                                          f"its {bound}imum {show(lim)}", p.line, 1)
            frame[p.name] = [v, None, True]
        return frame

    def convert(self, p, raw):
        variables = self.ctx.state.variables if self.ctx is not None else {}
        try:
            if p.type == "length":
                return Quantity(ex.length(raw, variables), 1, 0)
            if p.type == "angle":
                return Quantity(ex.angle(raw, variables), 0, 1)
            if p.type == "number":
                return num(ex.number(raw, variables))
            if p.type == "int":
                return num(ex.integer(raw, variables))
            if p.type == "bool":
                return ex.boolean(raw, variables)
        except ex.ExpressionError as e:
            raise ScriptError(f"parameter '{p.name}': {e}", p.line, 1) from e
        if p.type in ("string", "enum"):
            if not isinstance(raw, str):
                raise ScriptError(f"parameter '{p.name}' must be text", p.line, 1)
            return raw
        return raw      # query: any selector

    def run_feature(self, name: str, args: dict | None = None, raw=True):
        ft = self.prog.features.get(name)
        if ft is None:
            raise ScriptError(f"the script defines no feature '{name}'")
        frame = self.bind_params(ft, dict(args or {}), raw)
        self.scopes = [self.globals, frame]
        try:
            self.exec(ft.body)
        except _Return:
            pass
        except (_Break, _Continue):
            raise self.fail("break/continue outside a loop")
        except RecursionError:
            raise self.fail("expression is nested too deeply")
        return {"feature": name, "parameters": {a: show(b[0]) for a, b in frame.items()},
                "sub_features": list(self.sub), "log": list(self.log), "steps": self.steps}


# --------------------------------------------------------------------------- module
class Module:
    """A compiled script: one or more features plus helper functions."""

    def __init__(self, source: str):
        self.source = source
        self.program = parse(source)
        self.errors = Checker(self.program).run()
        if not self.program.features and not self.errors:
            self.errors.append(ScriptError("the script defines no feature", 1, 1))

    @property
    def ok(self):
        return not self.errors

    @property
    def features(self) -> list:
        return list(self.program.features)

    def require_ok(self):
        if self.errors:
            raise self.errors[0]

    def schema(self) -> list:
        """Toolbar entries: label, description and typed parameters of each feature."""
        out = []
        for ft in self.program.features.values():
            run = Run(self.program, None, max_steps=200_000, max_seconds=5)
            frame = {}
            run.scopes = [run.globals, frame]

            def const(e):
                try:
                    return run.ev(e)
                except (ScriptError, RecursionError):
                    return None
            meta = {key: const(e) for key, e in ft.meta.items()}
            params = []
            for p in ft.params:
                spec = (const(p.spec) if p.spec is not None else None) or {}
                d = const(p.default) if p.default is not None else None
                frame[p.name] = [d, None, True]
                entry = {"name": p.name, "type": p.type, "label": spec.get("label") or p.name,
                         "required": p.default is None,
                         "default": None if d is None else (d if isinstance(d, (bool, str)) else
                                                            run.to_json(d) if not is_num(d) else
                                                            (run.to_json(d) if d.dim == (0, 0) else show(d)))}
                for key in ("min", "max"):
                    if is_num(spec.get(key)):
                        entry[key] = run.to_json(spec[key]) if spec[key].dim == (0, 0) else show(spec[key])
                if isinstance(spec.get("options"), list):
                    entry["options"] = [show(o) for o in spec["options"]]
                if isinstance(spec.get("description"), str):
                    entry["description"] = spec["description"]
                params.append(entry)
            out.append({"type": ft.name, "label": show(meta.get("name") or ft.name),
                        "description": show(meta.get("description") or ""),
                        "category": show(meta.get("category") or "Custom"),
                        "icon": show(meta.get("icon") or "script"), "params": params})
        return out


def run_script(module: Module, feature: str, ctx, args: dict | None = None, raw=True,
               max_steps=MAX_STEPS, max_seconds=MAX_SECONDS) -> dict:
    module.require_ok()
    run = None
    try:
        run = Run(module.program, ctx, max_steps, max_seconds)
        return run.run_feature(feature, args, raw)
    except RecursionError:
        raise ScriptError("expression is nested too deeply")
    except ScriptError as e:
        e.log = list(run.log) if run is not None else []
        raise
