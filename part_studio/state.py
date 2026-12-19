"""Model state during regeneration: bodies, persistent face names and selection queries.

Persistent naming
-----------------
Every face gets a name when the feature that creates it runs (``<feature>.start``,
``<feature>.side.<sketch entity>``, ``<feature>.f3`` ...).  Later features carry names
forward through the kernel's modification history, falling back to a same-surface
geometric match.  Edges are named by the faces they separate (``A|B``), so they never
need their own bookkeeping.  Selections stored in the document are either names or
geometric queries, both of which survive upstream edits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_SOLID
from OCP.TopoDS import TopoDS

from . import kernel as k


class FeatureError(RuntimeError):
    pass


class History:
    """Uniform view over BRepBuilderAPI_MakeShape / BRepTools_History."""

    def __init__(self, obj):
        self.o = obj

    def modified(self, s):
        try:
            out = list(self.o.Modified(s))
        except Exception:
            out = []
        if not out and hasattr(self.o, "ModifiedShape"):
            try:
                m = self.o.ModifiedShape(s)
                if m is not None and not m.IsNull() and not m.IsSame(s):
                    out = [m]
            except Exception:
                pass
        return out

    def deleted(self, s):
        try:
            if hasattr(self.o, "IsDeleted"):
                return bool(self.o.IsDeleted(s))
            return bool(self.o.IsRemoved(s))
        except Exception:
            return False


@dataclass
class ToolRecord:
    """What a feature added/removed, kept so feature patterns can replay it."""
    shape: object
    operation: str
    scope: list | None
    names: dict


@dataclass
class State:
    variables: dict = field(default_factory=dict)
    bodies: dict = field(default_factory=dict)        # id -> TopoDS_Shape (insertion ordered)
    body_names: dict = field(default_factory=dict)    # id -> display name
    names: dict = field(default_factory=dict)         # Key(face) -> persistent name
    sketches: dict = field(default_factory=dict)      # feature id -> SketchGeometry
    planes: dict = field(default_factory=dict)        # feature id -> Plane
    tools: dict = field(default_factory=dict)         # feature id -> [ToolRecord]
    sheets: dict = field(default_factory=dict)        # sheet-metal model id -> SheetModel
    frames: dict = field(default_factory=dict)        # feature id -> [member / plate records]
    refs: set = field(default_factory=set)            # body ids that are reference-only (assembly context)

    def copy(self) -> "State":
        return State(dict(self.variables), dict(self.bodies), dict(self.body_names), dict(self.names),
                     dict(self.sketches), dict(self.planes), {a: list(b) for a, b in self.tools.items()},
                     dict(self.sheets), {a: list(b) for a, b in self.frames.items()}, set(self.refs))

    # ------------------------------------------------------------------ bodies
    def is_solid(self, bid) -> bool:
        return self.bodies[bid].ShapeType() in (TopAbs_SOLID, TopAbs_COMPSOLID) or (
            self.bodies[bid].ShapeType() == TopAbs_COMPOUND and bool(k.solids(self.bodies[bid])))

    def solid_ids(self) -> list:
        return [b for b in self.bodies if b not in self.refs and self.is_solid(b)]

    def new_body_id(self, base: str) -> str:
        if base not in self.bodies:
            return base
        i = 2
        while f"{base}.{i}" in self.bodies:
            i += 1
        return f"{base}.{i}"

    def add_body(self, base_id: str, shape, name=None) -> str:
        bid = self.new_body_id(base_id)
        self.bodies[bid] = shape
        self.body_names[bid] = name or f"Part {len(self.bodies)}"
        return bid

    def remove_body(self, bid):
        shape = self.bodies.pop(bid)
        self.body_names.pop(bid, None)
        self.refs.discard(bid)
        for f in k.faces(shape):
            self.names.pop(k.Key(f), None)

    def body_of(self, sub) -> str | None:
        key = k.Key(sub)
        kind = sub.ShapeType()
        for bid, shape in self.bodies.items():
            if any(k.Key(s) == key for s in k.subshapes(shape, kind)):
                return bid
        return None

    # ------------------------------------------------------------------ naming
    def name_faces(self, shape, fid: str, given: dict | None = None):
        """Name the faces of a brand-new shape: explicit names first, then <fid>.f<k>."""
        self._finish_names(shape, fid, dict(given or {}), [])

    def rebuild(self, old_ids: list, new: list, fid: str, histories=(), extra_names: dict | None = None):
        """Replace bodies `old_ids` by `new` [(id, shape)], carrying face names through `histories`."""
        olds = [self.bodies[i] for i in old_ids]
        current, old_named = {}, []
        for old in olds:
            for f in k.faces(old):
                key = k.Key(f)
                nm = self.names.get(key)
                if nm is not None:
                    current[key] = nm
                    old_named.append((f, nm))
        for key, nm in (extra_names or {}).items():
            if nm:
                current.setdefault(key, nm)
                old_named.append((key.shape, nm))
        for h in histories:
            h = h if isinstance(h, History) else History(h)
            nxt = {}
            for key, nm in current.items():
                mods = h.modified(key.shape)
                if mods:
                    for m in mods:
                        nxt.setdefault(k.Key(m), nm)
                elif not h.deleted(key.shape):
                    nxt.setdefault(key, nm)
            current = nxt
        for old in olds:
            for f in k.faces(old):
                self.names.pop(k.Key(f), None)
        new_ids = [i for i, _ in new]
        for i in old_ids:
            if i not in new_ids:
                self.bodies.pop(i, None)
                self.body_names.pop(i, None)
        for i, shape in new:
            if i not in self.bodies:
                self.body_names.setdefault(i, self.body_names.get(old_ids[0], None) or f"Part {len(self.bodies) + 1}")
            self.bodies[i] = shape
        self._finish_names(k.compound([s for _, s in new]) if len(new) != 1 else new[0][1], fid, current, old_named)

    def _finish_names(self, shape, fid, carried: dict, old_named: list):
        fs = k.faces(shape)
        present = {k.Key(f): f for f in fs}
        named = {key: nm for key, nm in carried.items() if key in present}
        # geometric fallback: an unnamed face lying on the surface of a formerly named face
        used_olds = {nm for nm in named.values()}
        cands = [(f, nm) for f, nm in old_named if nm not in used_olds]
        if cands:
            for key, f in present.items():
                if key in named:
                    continue
                nm = _same_surface_match(f, cands)
                if nm:
                    named[key] = nm
        # disambiguate split faces, then number the rest
        taken = set(self.names.values())
        by_name = {}
        for key, nm in named.items():
            by_name.setdefault(nm, []).append(key)
        final = {}
        for nm, keys in by_name.items():
            keys.sort(key=lambda kk: _geo_key(kk.shape))
            for i, key in enumerate(keys):
                cand = nm if i == 0 else f"{nm}.{i + 1}"
                while cand in taken:
                    i += 1
                    cand = f"{nm}.{i + 1}"
                taken.add(cand)
                final[key] = cand
        rest = sorted((key for key in present if key not in final), key=lambda kk: _geo_key(kk.shape))
        n = 1
        for key in rest:
            while f"{fid}.f{n}" in taken:
                n += 1
            final[key] = f"{fid}.f{n}"
            taken.add(final[key])
        self.names.update(final)

    def face_name(self, face) -> str | None:
        return self.names.get(k.Key(face))

    def face_by_name(self, name: str):
        for key, nm in self.names.items():
            if nm == name:
                return TopoDS.Face_s(key.shape)
        return None

    def edge_names(self, bid: str) -> dict:
        """Key(edge) -> 'A|B' or 'A|B#k' for a body."""
        shape = self.bodies[bid]
        groups = {}
        for key, fs in k.edge_face_map(shape).items():
            nms = sorted({self.names.get(k.Key(f), "?") for f in fs})
            groups.setdefault("|".join(nms if len(nms) > 1 else nms * 2), []).append(key)
        out = {}
        for nm, keys in groups.items():
            keys.sort(key=lambda kk: _geo_key(kk.shape))
            for i, key in enumerate(keys):
                out[key] = nm if len(keys) == 1 else f"{nm}#{i + 1}"
        return out

    # ------------------------------------------------------------------ selection
    def select(self, sel, kind: str, allow_empty=False) -> list:
        """Resolve a selector to faces / edges / body ids.

        A selector is a name string (``"face:<name>"``, ``"edge:<A>|<B>"``, a body id), a query
        dict, or a list of selectors.
        """
        if sel is None:
            out = []
        elif isinstance(sel, (list, tuple)):
            out, seen = [], set()
            for s in sel:
                for item in self.select(s, kind, allow_empty=True):
                    key = item if isinstance(item, str) else k.Key(item)
                    if key not in seen:
                        seen.add(key)
                        out.append(item)
        elif isinstance(sel, str):
            out = self._select_name(sel, kind)
        elif isinstance(sel, dict):
            out = self._select_query(sel, kind)
        else:
            raise FeatureError(f"bad selection {sel!r}")
        if not out and not allow_empty:
            raise FeatureError(f"selection matched no {kind}: {sel!r}")
        return out

    def _select_name(self, s: str, kind: str) -> list:
        if kind == "body":
            bid = s[5:] if s.startswith("body:") else s
            if bid == "*":
                return list(self.bodies)
            return [bid] if bid in self.bodies else []
        if kind == "face":
            nm = s[5:] if s.startswith("face:") else s
            f = self.face_by_name(nm)
            return [f] if f is not None else []
        if kind == "edge":
            nm = s[5:] if s.startswith("edge:") else s
            a, _, b = nm.partition("#")
            want = "|".join(sorted(a.split("|"))) + (f"#{b}" if b else "")
            out = []
            for bid in self.bodies:
                for key, en in self.edge_names(bid).items():
                    if en == want or (not b and en.partition("#")[0] == want):
                        out.append(key.shape)
            return out
        raise FeatureError(f"unknown selection kind '{kind}'")

    def _select_query(self, qd: dict, kind: str) -> list:
        if kind == "body":
            if "name" in qd:
                return [b for b, n in self.body_names.items() if n == qd["name"]]
            if "feature" in qd:
                f = qd["feature"]
                return [b for b in self.bodies if b == f or b.startswith(f + ".")]
            if qd.get("all"):
                return list(self.bodies)
            if "near" in qd:
                v = k.vertex(qd["near"])
                return [min(self.bodies, key=lambda b: k.distance(v, self.bodies[b]))] if self.bodies else []
            raise FeatureError(f"bad body query {qd!r}")
        bodies = self.select(qd["body"], "body") if "body" in qd else list(self.bodies)
        items = []
        for bid in bodies:
            items += k.faces(self.bodies[bid]) if kind == "face" else k.edges(self.bodies[bid])
        if "name" in qd and kind == "face":
            items = [f for f in items if self.names.get(k.Key(f)) == qd["name"]]
        if "feature" in qd and kind == "face":
            pre = qd["feature"] + "."
            items = [f for f in items if (self.names.get(k.Key(f)) or "").startswith(pre)]
        if "of_faces" in qd and kind == "edge":
            fs = self.select(qd["of_faces"], "face")
            keys = {k.Key(e) for f in fs for e in k.edges(f)}
            items = [e for e in items if k.Key(e) in keys]
        if "between" in qd and kind == "edge":
            a = {k.Key(e) for f in self.select(qd["between"][0], "face") for e in k.edges(f)}
            b = {k.Key(e) for f in self.select(qd["between"][1], "face") for e in k.edges(f)}
            items = [e for e in items if k.Key(e) in a and k.Key(e) in b]
        if "surface" in qd and kind == "face":
            items = [f for f in items if k.surface_type(f) == qd["surface"]]
        if "curve" in qd and kind == "edge":
            items = [e for e in items if k.curve_type(e) == qd["curve"]]
        if "normal" in qd and kind == "face":
            n = k.unit(_axis(qd["normal"]))
            items = [f for f in items if k.surface_type(f) == "plane" and float(k.face_plane(f)[1] @ n) > 1 - 1e-6]
        if "parallel" in qd:
            d = k.unit(_axis(qd["parallel"]))
            if kind == "edge":
                items = [e for e in items if k.curve_type(e) == "line" and abs(float(k.edge_dir(e) @ d)) > 1 - 1e-6]
            else:
                items = [f for f in items if k.surface_type(f) == "cylinder"
                         and abs(float(k.unit(k.face_axis(f)[1]) @ d)) > 1 - 1e-6]
        if "radius" in qd:
            r = float(qd["radius"])
            if kind == "face":
                items = [f for f in items if k.surface_type(f) == "cylinder" and abs(k.face_axis(f)[2] - r) < 1e-6]
            else:
                from OCP.BRepAdaptor import BRepAdaptor_Curve
                items = [e for e in items if k.curve_type(e) == "circle"
                         and abs(BRepAdaptor_Curve(e).Circle().Radius() - r) < 1e-6]
        if "at" in qd:
            v = k.vertex(qd["at"])
            items = [s for s in items if k.distance(v, s) < 1e-5]
        if "extreme" in qd and items:
            spec = str(qd["extreme"]).strip().lower()
            sign = -1.0 if spec.startswith("-") else 1.0
            d = _axis(spec.lstrip("+-")) * sign
            vals = [float(k.center(s) @ d) for s in items]
            top = max(vals)
            items = [s for s, v in zip(items, vals) if v > top - 1e-6]
        if "near" in qd and items:
            v = k.vertex(qd["near"])
            items = [min(items, key=lambda s: k.distance(v, s))]
        return items


def _axis(a) -> np.ndarray:
    if isinstance(a, str):
        s = a.strip().lower()
        sign = -1.0 if s.startswith("-") else 1.0
        v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(s.lstrip("+-"))
        if v is None:
            raise FeatureError(f"unknown axis '{a}'")
        return np.array(v, float) * sign
    return np.asarray(a, float)


def _geo_key(shape):
    c = k.center(shape)
    size = k.area(shape) if shape.ShapeType().name == "TopAbs_FACE" else k.length_of(shape)
    return (round(float(c[0]), 5), round(float(c[1]), 5), round(float(c[2]), 5), round(size, 5))


def _same_surface_match(face, cands):
    """Name of the candidate whose underlying surface the face lies on (closest centre wins)."""
    try:
        p = k.point_on_face(face)
        n = k.face_normal(face)
    except Exception:
        return None
    best, bd = None, None
    st = k.surface_type(face)
    for old, nm in cands:
        try:
            if k.surface_type(old) != st:
                continue
            surf = BRep_Tool.Surface_s(old)
            pr = GeomAPI_ProjectPointOnSurf(k.pnt(p), surf)
            if pr.NbPoints() == 0 or pr.LowerDistance() > 1e-5:
                continue
            if st == "plane" and float(k.face_plane(old)[1] @ n) < 0.999:
                continue
            d = float(np.linalg.norm(k.center(old) - k.center(face)))
            if bd is None or d < bd:
                best, bd = nm, d
        except Exception:
            continue
    return best
