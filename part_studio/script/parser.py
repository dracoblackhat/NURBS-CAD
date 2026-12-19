"""PartScript lexer and parser.  PartScript is a small, strongly typed, C-like language for
writing custom parametric features.  See docs.py for the language reference."""
from __future__ import annotations

from dataclasses import dataclass, field

UNITS = ("mm", "cm", "m", "um", "inch", "ft", "deg", "rad")
TYPES = ("number", "int", "length", "angle", "bool", "string", "vector", "array", "map", "query", "sketch", "any")
PARAM_TYPES = ("number", "int", "length", "angle", "bool", "string", "enum", "query")
KEYWORDS = {"feature", "param", "body", "function", "returns", "var", "const", "if", "else", "for", "in", "while",
            "break", "continue", "return", "true", "false", "undefined"} | set(TYPES) | {"enum"}
OPS = ["&&", "||", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "+", "-", "*", "/", "%", "^", "<", ">", "!", "=",
       "?", ":", ".", ",", ";", "(", ")", "[", "]", "{", "}"]


class ScriptError(Exception):
    """Compile-time or run-time script error with a source position."""

    def __init__(self, message, line=0, col=0):
        super().__init__(f"line {line}:{col}: {message}" if line else message)
        self.message, self.line, self.col = message, line, col

    def as_dict(self):
        return {"message": self.message, "line": self.line, "column": self.col}


@dataclass
class Tok:
    kind: str       # num | str | id | kw | op | eof
    value: object
    line: int
    col: int


def tokenize(src: str) -> list:
    toks, i, line, col = [], 0, 1, 1
    n = len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            i += 1; line += 1; col = 1
            continue
        if c in " \t\r":
            i += 1; col += 1
            continue
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise ScriptError("unterminated comment", line, col)
            seg = src[i:j + 2]
            line += seg.count("\n")
            col = len(seg) - seg.rfind("\n") if "\n" in seg else col + len(seg)
            i = j + 2
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            if j < n and src[j] in "eE" and j + 1 < n and (src[j + 1].isdigit() or (src[j + 1] in "+-" and j + 2 < n and src[j + 2].isdigit())):
                j += 2
                while j < n and src[j].isdigit():
                    j += 1
            text = src[i:j]
            try:
                val = float(text)
            except ValueError:
                raise ScriptError(f"bad number '{text}'", line, col)
            toks.append(Tok("num", (val, "." not in text and "e" not in text.lower()), line, col))
            col += j - i; i = j
            continue
        if c == '"':
            j, out = i + 1, []
            while j < n and src[j] != '"':
                if src[j] == "\n":
                    raise ScriptError("unterminated string", line, col)
                if src[j] == "\\" and j + 1 < n:
                    out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(src[j + 1], src[j + 1]))
                    j += 2
                else:
                    out.append(src[j]); j += 1
            if j >= n:
                raise ScriptError("unterminated string", line, col)
            toks.append(Tok("str", "".join(out), line, col))
            col += j + 1 - i; i = j + 1
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            toks.append(Tok("kw" if word in KEYWORDS else "id", word, line, col))
            col += j - i; i = j
            continue
        for op in OPS:
            if src.startswith(op, i):
                toks.append(Tok("op", op, line, col))
                i += len(op); col += len(op)
                break
        else:
            raise ScriptError(f"unexpected character '{c}'", line, col)
    toks.append(Tok("eof", None, line, col))
    return toks


@dataclass
class Node:
    kind: str
    line: int
    col: int
    a: object = None
    b: object = None
    c: object = None
    d: object = None


@dataclass
class Param:
    name: str
    type: str
    default: Node | None
    spec: Node | None
    line: int


@dataclass
class FeatureDef:
    name: str
    meta: dict
    params: list
    body: Node
    line: int


@dataclass
class FunctionDef:
    name: str
    params: list            # [(type | None, name)]
    returns: str | None
    body: Node
    line: int


@dataclass
class Program:
    features: dict = field(default_factory=dict)
    functions: dict = field(default_factory=dict)
    consts: list = field(default_factory=list)       # declaration nodes, run once per evaluation


class Parser:
    def __init__(self, src: str):
        self.t = tokenize(src)
        self.i = 0

    # -- token helpers
    @property
    def cur(self) -> Tok:
        return self.t[self.i]

    def err(self, msg, tok=None):
        tok = tok or self.cur
        return ScriptError(msg, tok.line, tok.col)

    def at(self, kind, value=None, ahead=0):
        tk = self.t[min(self.i + ahead, len(self.t) - 1)]
        return tk.kind == kind and (value is None or tk.value == value)

    def eat(self, kind, value=None):
        if self.at(kind, value):
            self.i += 1
            return self.t[self.i - 1]
        return None

    def need(self, kind, value=None, what=None):
        tk = self.eat(kind, value)
        if tk is None:
            got = "end of file" if self.cur.kind == "eof" else f"'{self.cur.value if self.cur.kind != 'num' else self.cur.value[0]}'"
            raise self.err(f"expected {what or repr(value or kind)}, got {got}")
        return tk

    # -- top level
    def program(self) -> Program:
        prog = Program()
        while not self.at("eof"):
            if self.at("kw", "feature"):
                f = self.feature()
                if f.name in prog.features:
                    raise ScriptError(f"feature '{f.name}' is defined twice", f.line, 1)
                prog.features[f.name] = f
            elif self.at("kw", "function"):
                f = self.function()
                if f.name in prog.functions:
                    raise ScriptError(f"function '{f.name}' is defined twice", f.line, 1)
                prog.functions[f.name] = f
            elif self.at("kw", "const"):
                prog.consts.append(self.declaration())
            else:
                raise self.err("expected 'feature', 'function' or 'const' at the top level")
        return prog

    def feature(self) -> FeatureDef:
        start = self.need("kw", "feature")
        name = self.need("id", what="feature name").value
        self.need("op", "{")
        meta, params, body = {}, [], None
        while not self.eat("op", "}"):
            if self.eat("kw", "param"):
                tt = self.cur
                if not (tt.kind == "kw" and tt.value in PARAM_TYPES):
                    raise self.err(f"parameter type must be one of: {', '.join(PARAM_TYPES)}")
                self.i += 1
                pn = self.need("id", what="parameter name")
                if any(p.name == pn.value for p in params):
                    raise self.err(f"parameter '{pn.value}' is declared twice", pn)
                default = self.expr() if self.eat("op", "=") else None
                spec = self.map_literal() if self.at("op", "{") else None
                self.need("op", ";")
                params.append(Param(pn.value, tt.value, default, spec, pn.line))
            elif self.at("kw", "body"):
                if body is not None:
                    raise self.err("a feature has one body")
                self.i += 1
                body = self.block()
            elif self.at("id") and self.at("op", ":", 1):
                key = self.need("id").value
                self.need("op", ":")
                meta[key] = self.expr()
                self.need("op", ";")
            else:
                raise self.err("expected 'param', 'body' or a 'key: value;' line in the feature")
        if body is None:
            raise ScriptError(f"feature '{name}' has no body", start.line, start.col)
        return FeatureDef(name, meta, params, body, start.line)

    def function(self) -> FunctionDef:
        start = self.need("kw", "function")
        name = self.need("id", what="function name").value
        self.need("op", "(")
        params = []
        while not self.eat("op", ")"):
            if params:
                self.need("op", ",")
            typ = None
            if self.cur.kind == "kw" and self.cur.value in TYPES:
                typ = self.cur.value
                self.i += 1
            params.append((typ, self.need("id", what="parameter name").value))
        returns = None
        if self.eat("kw", "returns"):
            if not (self.cur.kind == "kw" and self.cur.value in TYPES):
                raise self.err("expected a return type")
            returns = self.cur.value
            self.i += 1
        return FunctionDef(name, params, returns, self.block(), start.line)

    # -- statements
    def block(self) -> Node:
        start = self.need("op", "{")
        stmts = []
        while not self.eat("op", "}"):
            if self.at("eof"):
                raise self.err("missing '}'", start)
            stmts.append(self.statement())
        return Node("block", start.line, start.col, stmts)

    def declaration(self) -> Node:
        tk = self.cur
        self.i += 1
        typ = None if tk.value in ("var", "const") else tk.value
        if self.cur.kind == "kw":
            raise self.err(f"'{self.cur.value}' is a reserved word and cannot be a variable name")
        name = self.need("id", what="variable name")
        init = self.expr() if self.eat("op", "=") else None
        if tk.value == "const" and init is None:
            raise self.err("a const needs a value", name)
        self.need("op", ";")
        return Node("decl", tk.line, tk.col, name.value, typ, init, tk.value == "const")

    def statement(self) -> Node:
        tk = self.cur
        if tk.kind == "op" and tk.value == "{":
            return self.block()
        if tk.kind == "kw":
            v = tk.value
            if v in ("var", "const") or (v in TYPES and self.at("id", None, 1)):
                return self.declaration()
            if v == "if":
                self.i += 1
                self.need("op", "(")
                cond = self.expr()
                self.need("op", ")")
                then = self.statement()
                other = self.statement() if self.eat("kw", "else") else None
                return Node("if", tk.line, tk.col, cond, then, other)
            if v == "while":
                self.i += 1
                self.need("op", "(")
                cond = self.expr()
                self.need("op", ")")
                return Node("while", tk.line, tk.col, cond, self.statement())
            if v == "for":
                self.i += 1
                self.need("op", "(")
                if self.at("kw", "var") and self.at("id", None, 1) and self.at("kw", "in", 2):
                    self.i += 1
                    name = self.need("id").value
                    self.need("kw", "in")
                    seq = self.expr()
                    self.need("op", ")")
                    return Node("forin", tk.line, tk.col, name, seq, self.statement())
                init = None
                if not self.at("op", ";"):
                    init = self.declaration() if (self.cur.kind == "kw" and (self.cur.value in ("var",) or self.cur.value in TYPES)) else self.simple(True)
                else:
                    self.need("op", ";")
                cond = None if self.at("op", ";") else self.expr()
                self.need("op", ";")
                step = None if self.at("op", ")") else self.simple(False)
                self.need("op", ")")
                return Node("for", tk.line, tk.col, init, cond, step, self.statement())
            if v == "return":
                self.i += 1
                val = None if self.at("op", ";") else self.expr()
                self.need("op", ";")
                return Node("return", tk.line, tk.col, val)
            if v in ("break", "continue"):
                self.i += 1
                self.need("op", ";")
                return Node(v, tk.line, tk.col)
        return self.simple(True)

    def simple(self, semi: bool) -> Node:
        """Assignment or expression statement."""
        tk = self.cur
        e = self.expr()
        op = next((o for o in ("=", "+=", "-=", "*=", "/=") if self.at("op", o)), None)
        if op:
            if e.kind not in ("name", "index", "member"):
                raise self.err("cannot assign to this expression", tk)
            self.i += 1
            node = Node("assign", tk.line, tk.col, e, op, self.expr())
        else:
            node = Node("expr", tk.line, tk.col, e)
        if semi:
            self.need("op", ";")
        return node

    # -- expressions
    def expr(self) -> Node:
        return self.ternary()

    def ternary(self) -> Node:
        c = self.binary(0)
        if self.at("op", "?"):
            tk = self.eat("op", "?")
            a = self.expr()
            self.need("op", ":")
            return Node("cond", tk.line, tk.col, c, a, self.expr())
        return c

    LEVELS = [("||",), ("&&",), ("==", "!="), ("<", "<=", ">", ">="), ("+", "-"), ("*", "/", "%")]

    def binary(self, lvl) -> Node:
        if lvl == len(self.LEVELS):
            return self.unary()
        left = self.binary(lvl + 1)
        while self.cur.kind == "op" and self.cur.value in self.LEVELS[lvl]:
            tk = self.cur
            self.i += 1
            left = Node("bin", tk.line, tk.col, tk.value, left, self.binary(lvl + 1))
        return left

    def unary(self) -> Node:
        tk = self.cur
        if tk.kind == "op" and tk.value in ("-", "!", "+"):
            self.i += 1
            return Node("un", tk.line, tk.col, tk.value, self.unary())
        return self.power()

    def power(self) -> Node:
        base = self.postfix()
        if self.at("op", "^"):
            tk = self.eat("op", "^")
            return Node("bin", tk.line, tk.col, "^", base, self.unary())
        return base

    def args(self) -> list:
        out = []
        while not self.eat("op", ")"):
            if out:
                self.need("op", ",")
            out.append(self.expr())
        return out

    def postfix(self) -> Node:
        e = self.primary()
        while True:
            tk = self.cur
            if self.eat("op", "("):
                e = Node("call", tk.line, tk.col, e, self.args())
            elif self.eat("op", "["):
                idx = self.expr()
                self.need("op", "]")
                e = Node("index", tk.line, tk.col, e, idx)
            elif self.eat("op", "."):
                name = self.cur
                if name.kind not in ("id", "kw"):
                    raise self.err("expected a name after '.'")
                self.i += 1
                e = Node("member", tk.line, tk.col, e, name.value)
            else:
                return e

    def unit_suffix(self, e: Node) -> Node:
        if self.cur.kind == "id" and self.cur.value in UNITS:
            tk = self.cur
            self.i += 1
            return Node("unit", tk.line, tk.col, e, tk.value)
        if self.cur.kind == "kw" and self.cur.value == "in":
            raise self.err("write 'inch' for inches ('in' is a keyword)")
        return e

    def map_literal(self) -> Node:
        start = self.need("op", "{")
        items = []
        while not self.eat("op", "}"):
            if items:
                self.need("op", ",")
                if self.eat("op", "}"):
                    break
            key = self.cur
            if key.kind not in ("id", "str", "kw"):
                raise self.err("expected a map key")
            self.i += 1
            self.need("op", ":")
            items.append((key.value, self.expr()))
        return Node("map", start.line, start.col, items)

    def primary(self) -> Node:
        tk = self.cur
        if tk.kind == "num":
            self.i += 1
            return self.unit_suffix(Node("num", tk.line, tk.col, tk.value[0], tk.value[1]))
        if tk.kind == "str":
            self.i += 1
            return Node("str", tk.line, tk.col, tk.value)
        if tk.kind == "kw" and tk.value in ("true", "false"):
            self.i += 1
            return Node("bool", tk.line, tk.col, tk.value == "true")
        if tk.kind == "kw" and tk.value == "undefined":
            self.i += 1
            return Node("undef", tk.line, tk.col)
        if tk.kind == "id" or (tk.kind == "kw" and tk.value in ("vector", "sketch", "int", "string", "number") and self.at("op", "(", 1)):
            self.i += 1
            return Node("name", tk.line, tk.col, tk.value)
        if tk.kind == "op" and tk.value == "(":
            self.i += 1
            e = self.expr()
            self.need("op", ")")
            return self.unit_suffix(Node("paren", tk.line, tk.col, e))
        if tk.kind == "op" and tk.value == "[":
            self.i += 1
            items = []
            while not self.eat("op", "]"):
                if items:
                    self.need("op", ",")
                    if self.eat("op", "]"):
                        break
                items.append(self.expr())
            return Node("array", tk.line, tk.col, items)
        if tk.kind == "op" and tk.value == "{":
            return self.map_literal()
        got = "end of file" if tk.kind == "eof" else f"'{tk.value}'"
        raise self.err(f"unexpected {got}")


def parse(src: str) -> Program:
    return Parser(src).program()
