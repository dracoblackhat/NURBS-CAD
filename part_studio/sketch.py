"""2D parametric sketch: entities, geometric constraints, driving dimensions and a
Gauss-Newton constraint solver with degree-of-freedom analysis.

Pure numpy (no CAD kernel) so it can also run in a worker or be ported to the browser.

Entities (dict form, all coordinates in sketch-plane millimetres)::

    {"type": "point",  "x": 0, "y": 0}
    {"type": "line",   "x1": 0, "y1": 0, "x2": 10, "y2": 0}
    {"type": "circle", "cx": 0, "cy": 0, "r": 5}
    {"type": "arc",    "cx": 0, "cy": 0, "x1": 5, "y1": 0, "x2": 0, "y2": 5}   # CCW start -> end
    {"type": "spline", "points": [[0, 0], [5, 3], [10, 0]]}                     # interpolated

Any entity may carry ``"construction": true``.  Points are referenced as ``"P1"``,
``"L1.start"``, ``"L1.end"``, ``"C1.center"``, ``"A1.start"``, ``"S1.p0"`` or ``"origin"``.

Constraints: ``{"type": ..., "refs": [...], "value": <expression>}``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import expressions as ex


class SketchError(ValueError):
    pass


GEOMETRIC = ("coincident", "horizontal", "vertical", "parallel", "perpendicular", "tangent",
             "concentric", "equal", "symmetric", "midpoint", "collinear", "fix")
DIMENSIONAL = ("distance", "length", "radius", "diameter", "angle")
_PARAMS = {"point": ("x", "y"), "line": ("x1", "y1", "x2", "y2"), "circle": ("cx", "cy", "r"),
           "arc": ("cx", "cy", "x1", "y1", "x2", "y2")}
_POINTS = {"point": {"": (0, 1)}, "line": {"start": (0, 1), "end": (2, 3)},
           "circle": {"center": (0, 1)}, "arc": {"center": (0, 1), "start": (2, 3), "end": (4, 5)}}


@dataclass
class SolveResult:
    converged: bool
    dof: int
    status: str                     # "fully-constrained" | "under-constrained" | "over-constrained"
    residual: float
    iterations: int
    redundant: int = 0              # constraint equations that add no information
    failing: list = field(default_factory=list)   # indices of constraints left unsatisfied

    def as_dict(self):
        return dict(converged=self.converged, dof=self.dof, status=self.status, residual=self.residual,
                    iterations=self.iterations, redundant=self.redundant, failing=self.failing)


class Sketch:
    def __init__(self, entities: dict | None = None, constraints: list | None = None):
        self.entities: dict[str, dict] = {k: dict(v) for k, v in (entities or {}).items()}
        self.constraints: list[dict] = [dict(c) for c in (constraints or [])]
        self.result: SolveResult | None = None

    # ------------------------------------------------------------ authoring helpers
    def _new_id(self, prefix):
        i = 1
        while f"{prefix}{i}" in self.entities:
            i += 1
        return f"{prefix}{i}"

    def add(self, ent: dict, id: str | None = None) -> str:
        t = ent.get("type")
        if t not in _PARAMS and t != "spline":
            raise SketchError(f"unknown entity type '{t}'")
        id = id or self._new_id({"point": "P", "line": "L", "circle": "C", "arc": "A", "spline": "S"}[t])
        if "." in id or id == "origin":
            raise SketchError(f"invalid entity id '{id}'")
        self.entities[id] = dict(ent)
        return id

    def point(self, x, y, **kw): return self.add(dict(type="point", x=x, y=y, **kw))
    def line(self, x1, y1, x2, y2, **kw): return self.add(dict(type="line", x1=x1, y1=y1, x2=x2, y2=y2, **kw))
    def circle(self, cx, cy, r, **kw): return self.add(dict(type="circle", cx=cx, cy=cy, r=r, **kw))
    def arc(self, cx, cy, x1, y1, x2, y2, **kw):
        return self.add(dict(type="arc", cx=cx, cy=cy, x1=x1, y1=y1, x2=x2, y2=y2, **kw))
    def spline(self, points, **kw): return self.add(dict(type="spline", points=[list(p) for p in points], **kw))

    def constrain(self, type: str, *refs, value=None, **kw) -> int:
        if type not in GEOMETRIC and type not in DIMENSIONAL:
            raise SketchError(f"unknown constraint '{type}'")
        c = dict(type=type, refs=list(refs), **kw)
        if value is not None:
            c["value"] = value
        self.constraints.append(c)
        return len(self.constraints) - 1

    def rectangle(self, x0, y0, x1, y1) -> list[str]:
        """Corner rectangle with coincident corners and horizontal/vertical sides."""
        ids = [self.line(x0, y0, x1, y0), self.line(x1, y0, x1, y1),
               self.line(x1, y1, x0, y1), self.line(x0, y1, x0, y0)]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            self.constrain("coincident", f"{a}.end", f"{b}.start")
        self.constrain("horizontal", ids[0]); self.constrain("horizontal", ids[2])
        self.constrain("vertical", ids[1]); self.constrain("vertical", ids[3])
        return ids

    def polyline(self, pts, close=False) -> list[str]:
        pts = list(pts)
        segs = list(zip(pts, pts[1:] + (pts[:1] if close else [])))
        if not close:
            segs = segs[:len(pts) - 1]
        ids = [self.line(a[0], a[1], b[0], b[1]) for a, b in segs]
        for a, b in zip(ids, ids[1:]):
            self.constrain("coincident", f"{a}.end", f"{b}.start")
        if close and len(ids) > 2:
            self.constrain("coincident", f"{ids[-1]}.end", f"{ids[0]}.start")
        return ids

    def to_dict(self):
        return {"entities": {k: dict(v) for k, v in self.entities.items()},
                "constraints": [dict(c) for c in self.constraints]}

    # ------------------------------------------------------------ parameter layout
    def _layout(self):
        idx, x = {}, []
        for id, e in self.entities.items():
            t = e["type"]
            if t == "spline":
                idx[id] = len(x)
                for p in e["points"]:
                    x += [float(p[0]), float(p[1])]
            else:
                idx[id] = len(x)
                x += [float(e[k]) for k in _PARAMS[t]]
        n = len(x)
        x += [0.0, 0.0]             # origin, never free
        return idx, np.array(x), n

    def _store(self, idx, x):
        for id, e in self.entities.items():
            i = idx[id]
            if e["type"] == "spline":
                e["points"] = [[float(x[i + 2 * k]), float(x[i + 2 * k + 1])] for k in range(len(e["points"]))]
            else:
                for k, name in enumerate(_PARAMS[e["type"]]):
                    e[name] = float(x[i + k])

    def _pt(self, ref: str, idx, n):
        """Indices (ix, iy) of a point reference."""
        if ref == "origin":
            return (n, n + 1)
        id, _, sub = ref.partition(".")
        e = self.entities.get(id)
        if e is None:
            raise SketchError(f"unknown sketch entity '{id}'")
        t = e["type"]
        if t == "spline":
            if sub.startswith("p") and sub[1:].isdigit() and int(sub[1:]) < len(e["points"]):
                k = int(sub[1:])
            elif sub == "start":
                k = 0
            elif sub == "end":
                k = len(e["points"]) - 1
            else:
                raise SketchError(f"'{ref}' is not a point")
            return (idx[id] + 2 * k, idx[id] + 2 * k + 1)
        if sub not in _POINTS[t]:
            raise SketchError(f"'{ref}' is not a point")
        a, b = _POINTS[t][sub]
        return (idx[id] + a, idx[id] + b)

    def _is_point(self, ref):
        if ref == "origin":
            return True
        id, _, sub = ref.partition(".")
        e = self.entities.get(id)
        if e is None:
            raise SketchError(f"unknown sketch entity '{id}'")
        return e["type"] == "point" or bool(sub)

    def _kind(self, ref):
        if self._is_point(ref):
            return "point"
        return self.entities[ref]["type"]

    # ------------------------------------------------------------ residual assembly
    def _equations(self, idx, x0, n, variables):
        """List of (constraint index or -1, residual function of x -> array)."""
        eqs: list[tuple[int, Callable]] = []
        P = lambda r: self._pt(r, idx, n)

        def line(r):
            if self._kind(r) != "line":
                raise SketchError(f"'{r}' is not a line")
            i = idx[r]
            return (i, i + 1), (i + 2, i + 3)

        def circ(r):
            """(center indices, radius function)"""
            k = self._kind(r)
            i = idx[r]
            if k == "circle":
                return (i, i + 1), (lambda x, i=i: x[i + 2])
            if k == "arc":
                return (i, i + 1), (lambda x, i=i: math.hypot(x[i + 2] - x[i], x[i + 3] - x[i + 1]))
            raise SketchError(f"'{r}' is not a circle or arc")

        def d(x, a, b):
            return np.array([x[b[0]] - x[a[0]], x[b[1]] - x[a[1]]])

        def ldir(x, l):
            v = d(x, l[0], l[1])
            return v / max(np.linalg.norm(v), 1e-12)

        def cross(u, v):
            return u[0] * v[1] - u[1] * v[0]

        def pt_line(x, p, l):
            """Signed distance of point p from line l."""
            return cross(ldir(x, l), d(x, l[0], p))

        # arcs: start and end at the same radius
        for id, e in self.entities.items():
            if e["type"] == "arc":
                i = idx[id]
                eqs.append((-1, lambda x, i=i: [math.hypot(x[i + 2] - x[i], x[i + 3] - x[i + 1])
                                                - math.hypot(x[i + 4] - x[i], x[i + 5] - x[i + 1])]))

        for ci, c in enumerate(self.constraints):
            t, refs = c["type"], c.get("refs", [])
            kinds = [self._kind(r) for r in refs]
            val = c.get("value")
            add = lambda f, ci=ci: eqs.append((ci, f))

            def need(k):
                if len(refs) != k:
                    raise SketchError(f"{t} needs {k} reference(s), got {len(refs)}")

            if t == "coincident":
                need(2)
                if kinds == ["point", "point"]:
                    a, b = P(refs[0]), P(refs[1])
                    add(lambda x, a=a, b=b: d(x, a, b))
                else:
                    pr, other = (refs[0], refs[1]) if kinds[0] == "point" else (refs[1], refs[0])
                    if not self._is_point(pr):
                        raise SketchError("coincident needs at least one point")
                    p = P(pr)
                    ko = self._kind(other)
                    if ko == "line":
                        l = line(other)
                        add(lambda x, p=p, l=l: [pt_line(x, p, l)])
                    elif ko in ("circle", "arc"):
                        cc, rf = circ(other)
                        add(lambda x, p=p, cc=cc, rf=rf: [np.linalg.norm(d(x, cc, p)) - rf(x)])
                    else:
                        raise SketchError(f"cannot make a point coincident with a {ko}")
            elif t in ("horizontal", "vertical"):
                k = 1 if t == "horizontal" else 0
                if len(refs) == 1:
                    a, b = line(refs[0])
                else:
                    need(2)
                    a, b = P(refs[0]), P(refs[1])
                add(lambda x, a=a, b=b, k=k: [x[b[k]] - x[a[k]]])
            elif t == "parallel":
                need(2); l1, l2 = line(refs[0]), line(refs[1])
                add(lambda x, l1=l1, l2=l2: [cross(ldir(x, l1), ldir(x, l2))])
            elif t == "perpendicular":
                need(2); l1, l2 = line(refs[0]), line(refs[1])
                add(lambda x, l1=l1, l2=l2: [float(np.dot(ldir(x, l1), ldir(x, l2)))])
            elif t == "collinear":
                need(2); l1, l2 = line(refs[0]), line(refs[1])
                add(lambda x, l1=l1, l2=l2: [cross(ldir(x, l1), ldir(x, l2)), pt_line(x, l2[0], l1)])
            elif t == "tangent":
                need(2)
                if "line" in kinds:
                    lr, cr = (refs[0], refs[1]) if kinds[0] == "line" else (refs[1], refs[0])
                    l = line(lr); cc, rf = circ(cr)
                    s = 1.0 if pt_line(x0, cc, l) >= 0 else -1.0
                    add(lambda x, l=l, cc=cc, rf=rf, s=s: [s * pt_line(x, cc, l) - rf(x)])
                else:
                    c1, r1 = circ(refs[0]); c2, r2 = circ(refs[1])
                    dist0 = np.linalg.norm(d(x0, c1, c2))
                    external = abs(dist0 - (r1(x0) + r2(x0))) <= abs(dist0 - abs(r1(x0) - r2(x0)))
                    if external:
                        add(lambda x, c1=c1, c2=c2, r1=r1, r2=r2: [np.linalg.norm(d(x, c1, c2)) - r1(x) - r2(x)])
                    else:
                        s = 1.0 if r1(x0) >= r2(x0) else -1.0
                        add(lambda x, c1=c1, c2=c2, r1=r1, r2=r2, s=s:
                            [np.linalg.norm(d(x, c1, c2)) - s * (r1(x) - r2(x))])
            elif t == "concentric":
                need(2)
                a = P(refs[0]) if kinds[0] == "point" else circ(refs[0])[0]
                b = P(refs[1]) if kinds[1] == "point" else circ(refs[1])[0]
                add(lambda x, a=a, b=b: d(x, a, b))
            elif t == "equal":
                if len(refs) < 2:
                    raise SketchError("equal needs at least 2 references")
                for r1_, r2_ in zip(refs, refs[1:]):
                    if self._kind(r1_) == "line" and self._kind(r2_) == "line":
                        l1, l2 = line(r1_), line(r2_)
                        add(lambda x, l1=l1, l2=l2: [np.linalg.norm(d(x, *l1)) - np.linalg.norm(d(x, *l2))])
                    else:
                        (_, ra), (_, rb) = circ(r1_), circ(r2_)
                        add(lambda x, ra=ra, rb=rb: [ra(x) - rb(x)])
            elif t == "symmetric":
                need(3)
                a, b, l = P(refs[0]), P(refs[1]), line(refs[2])

                def f(x, a=a, b=b, l=l):
                    u = ldir(x, l)
                    mid = np.array([(x[a[0]] + x[b[0]]) / 2 - x[l[0][0]], (x[a[1]] + x[b[1]]) / 2 - x[l[0][1]]])
                    return [cross(u, mid), float(np.dot(u, d(x, a, b)))]
                add(f)
            elif t == "midpoint":
                need(2)
                pr, lr = (refs[0], refs[1]) if kinds[0] == "point" else (refs[1], refs[0])
                p, l = P(pr), line(lr)
                add(lambda x, p=p, l=l: [x[p[0]] - (x[l[0][0]] + x[l[1][0]]) / 2,
                                         x[p[1]] - (x[l[0][1]] + x[l[1][1]]) / 2])
            elif t == "fix":
                for r in refs:
                    if self._is_point(r):
                        ids = list(P(r))
                    else:
                        e = self.entities[r]
                        cnt = 2 * len(e["points"]) if e["type"] == "spline" else len(_PARAMS[e["type"]])
                        ids = list(range(idx[r], idx[r] + cnt))
                    tgt = x0[ids].copy()
                    add(lambda x, ids=ids, tgt=tgt: x[ids] - tgt)
            elif t == "length":
                need(1); l = line(refs[0]); v = ex.length(val, variables)
                add(lambda x, l=l, v=v: [np.linalg.norm(d(x, *l)) - v])
            elif t in ("radius", "diameter"):
                need(1); _, rf = circ(refs[0])
                v = ex.length(val, variables) / (2.0 if t == "diameter" else 1.0)
                if v <= 0:
                    raise SketchError(f"{t} must be positive")
                add(lambda x, rf=rf, v=v: [rf(x) - v])
            elif t == "distance":
                v = ex.length(val, variables)
                direction = c.get("direction")
                if len(refs) == 1:
                    l = line(refs[0]); a, b = l
                    kinds2 = ["point", "point"]
                else:
                    need(2); kinds2 = kinds
                    a = b = None
                if kinds2 == ["point", "point"]:
                    if a is None:
                        a, b = P(refs[0]), P(refs[1])
                    if direction in ("horizontal", "vertical"):
                        k = 0 if direction == "horizontal" else 1
                        s = 1.0 if x0[b[k]] - x0[a[k]] >= 0 else -1.0
                        add(lambda x, a=a, b=b, k=k, s=s, v=v: [s * (x[b[k]] - x[a[k]]) - v])
                    else:
                        add(lambda x, a=a, b=b, v=v: [np.linalg.norm(d(x, a, b)) - v])
                elif "line" in kinds2 and "point" in kinds2:
                    pr, lr = (refs[0], refs[1]) if kinds2[0] == "point" else (refs[1], refs[0])
                    p, l = P(pr), line(lr)
                    s = 1.0 if pt_line(x0, p, l) >= 0 else -1.0
                    add(lambda x, p=p, l=l, s=s, v=v: [s * pt_line(x, p, l) - v])
                elif kinds2 == ["line", "line"]:
                    l1, l2 = line(refs[0]), line(refs[1])
                    s = 1.0 if pt_line(x0, l2[0], l1) >= 0 else -1.0
                    add(lambda x, l1=l1, l2=l2, s=s, v=v: [s * pt_line(x, l2[0], l1) - v,
                                                         cross(ldir(x, l1), ldir(x, l2))])
                elif kinds2[0] in ("circle", "arc") or kinds2[1] in ("circle", "arc"):
                    # centre-to-centre / centre-to-point / centre-to-line
                    def cen(r):
                        return P(r) if self._is_point(r) else circ(r)[0]
                    if "line" in kinds2:
                        lr = refs[kinds2.index("line")]; orr = refs[1 - kinds2.index("line")]
                        p, l = cen(orr), line(lr)
                        s = 1.0 if pt_line(x0, p, l) >= 0 else -1.0
                        add(lambda x, p=p, l=l, s=s, v=v: [s * pt_line(x, p, l) - v])
                    else:
                        a, b = cen(refs[0]), cen(refs[1])
                        add(lambda x, a=a, b=b, v=v: [np.linalg.norm(d(x, a, b)) - v])
                else:
                    raise SketchError(f"distance between {kinds2[0]} and {kinds2[1]} is not supported")
            elif t == "angle":
                need(2); l1, l2 = line(refs[0]), line(refs[1]); v = ex.angle(val, variables)

                def ang(x, l1=l1, l2=l2):
                    u, w = ldir(x, l1), ldir(x, l2)
                    return math.atan2(cross(u, w), float(np.dot(u, w)))
                s = 1.0 if ang(x0) >= 0 else -1.0

                def f(x, ang=ang, s=s, v=v):
                    r = s * ang(x) - v
                    return [math.atan2(math.sin(r), math.cos(r))]
                add(f)
            else:
                raise SketchError(f"unknown constraint '{t}'")
        return eqs

    # ------------------------------------------------------------ solve
    def solve(self, variables=None, tol=1e-9, max_iter=200) -> SolveResult:
        idx, x, n = self._layout()
        x0 = x.copy()
        eqs = self._equations(idx, x0, n, variables or {})

        def R(xv):
            if not eqs:
                return np.zeros(0)
            return np.concatenate([np.atleast_1d(np.asarray(f(xv), dtype=float)) for _, f in eqs])

        def J(xv, r0):
            Jm = np.zeros((len(r0), n))
            for j in range(n):
                h = 1e-7 * max(1.0, abs(xv[j]))
                xp = xv.copy(); xp[j] += h
                xm = xv.copy(); xm[j] -= h
                Jm[:, j] = (R(xp) - R(xm)) / (2 * h)
            return Jm

        r = R(x)
        it = 0
        if n and len(r):
            for it in range(1, max_iter + 1):
                if np.linalg.norm(r) < tol:
                    break
                Jm = J(x, r)
                # minimum-norm step: under-constrained geometry moves as little as possible
                dx, *_ = np.linalg.lstsq(Jm, -r, rcond=1e-10)
                f0 = float(r @ r)
                step, ok = 1.0, False
                while step > 1e-6:
                    xn = x.copy(); xn[:n] += step * dx
                    rn = R(xn)
                    if np.all(np.isfinite(rn)) and float(rn @ rn) < f0 * (1 - 1e-4 * step):
                        x, r, ok = xn, rn, True
                        break
                    step /= 2
                if not ok:
                    # Levenberg-Marquardt fallback out of a singular configuration
                    lam, moved = 1e-3, False
                    for _ in range(12):
                        dx = np.linalg.solve(Jm.T @ Jm + lam * np.eye(n), -Jm.T @ r)
                        xn = x.copy(); xn[:n] += dx
                        rn = R(xn)
                        if np.all(np.isfinite(rn)) and float(rn @ rn) < f0:
                            x, r, moved = xn, rn, True
                            break
                        lam *= 10
                    if not moved:
                        break
        res = float(np.linalg.norm(r)) if len(r) else 0.0
        scale = max(1.0, float(np.max(np.abs(x[:n]))) if n else 1.0)
        converged = res < 1e-7 * scale
        if n and len(r):
            Jm = J(x, r)
            sv = np.linalg.svd(Jm, compute_uv=False)
            rank = int(np.sum(sv > 1e-7 * max(1.0, sv[0]))) if len(sv) else 0
        else:
            rank = 0
        dof = n - rank
        redundant = len(r) - rank
        failing = []
        if not converged:
            off = 0
            for ci, f in eqs:
                k = len(np.atleast_1d(f(x)))
                if ci >= 0 and np.linalg.norm(r[off:off + k]) > 1e-6 * scale and ci not in failing:
                    failing.append(ci)
                off += k
        status = "over-constrained" if not converged else ("fully-constrained" if dof == 0 else "under-constrained")
        if converged:
            self._store(idx, x)
        self.result = SolveResult(converged, dof, status, res, it, redundant, failing)
        return self.result

    # ------------------------------------------------------------ queries
    def point_xy(self, ref: str) -> tuple[float, float]:
        idx, x, n = self._layout()
        a, b = self._pt(ref, idx, n)
        return float(x[a]), float(x[b])

    def radius_of(self, id: str) -> float:
        e = self.entities[id]
        if e["type"] == "circle":
            return e["r"]
        if e["type"] == "arc":
            return math.hypot(e["x1"] - e["cx"], e["y1"] - e["cy"])
        raise SketchError(f"'{id}' has no radius")
