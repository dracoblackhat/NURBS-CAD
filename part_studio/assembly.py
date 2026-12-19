"""Assemblies: instances of Part Studio bodies and standard parts, positioned by mate
connectors and mates, with kinematic relations, travel limits, interference detection,
mass properties and in-context editing.

A mate connector is a coordinate frame attached to a part (picked from a face or edge, so
it follows the geometry parametrically).  One mate between two connectors replaces the
usual stack of plane/axis mates:

    fastened 0 DOF | revolute rz | slider tz | cylindrical rz, tz | pin_slot rz, tx
    planar tx, ty, rz | ball rx, ry, rz | parallel tx, ty, tz, rz (axes stay parallel)

Internally lengths are mm and angles radians; the API accepts expressions ("30 deg").
"""
from __future__ import annotations

import copy
import io
import json
import math

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Trsf
from OCP.GProp import GProp_GProps

from . import expressions as ex
from . import kernel as k
from . import standard_content
from .geometry import Plane
from .studio import PartStudio, StudioError

MATE_DOFS = {"fastened": (), "revolute": ("rz",), "slider": ("tz",), "cylindrical": ("rz", "tz"),
             "pin_slot": ("rz", "tx"), "planar": ("tx", "ty", "rz"), "ball": (), "parallel": ("tx", "ty", "tz", "rz")}
FREE_DOF_COUNT = {"fastened": 0, "revolute": 1, "slider": 1, "cylindrical": 2, "pin_slot": 2, "planar": 3,
                  "ball": 3, "parallel": 4}
RELATIONS = ("gear", "rack_pinion", "screw", "linear")
DEFAULT_DENSITY = 7850.0        # kg/m^3 (steel) unless the instance says otherwise


class AssemblyError(ValueError):
    pass


# ---------------------------------------------------------------------- small SE(3) toolbox
def _T(R=None, p=None):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    if p is not None:
        M[:3, 3] = p
    return M


def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _exp(w):
    th = np.linalg.norm(w)
    return np.eye(3) if th < 1e-14 else _rot(w / th, th)


def _log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return v / 2
    if abs(th - math.pi) < 1e-6:
        # near pi: axis from the diagonal
        ax = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, 1))
        i = int(np.argmax(ax))
        ax = np.array([R[i, 0] + (i == 0), R[i, 1] + (i == 1), R[i, 2] + (i == 2)])
        ax = ax / np.linalg.norm(ax)
        return ax * th
    return v / (2 * math.sin(th)) * th


def _inv(M):
    R, p = M[:3, :3], M[:3, 3]
    return _T(R.T, -R.T @ p)


def _frame(origin, z, x=None):
    z = np.asarray(z, float); z = z / np.linalg.norm(z)
    if x is None:
        x = Plane.from_normal(np.zeros(3), z).x
    x = np.asarray(x, float)
    x = x - z * float(x @ z)
    x = x / np.linalg.norm(x)
    return _T(np.column_stack([x, np.cross(z, x), z]), np.asarray(origin, float))


def _trsf(M) -> gp_Trsf:
    t = gp_Trsf()
    t.SetValues(*[float(v) for v in M[:3, :].reshape(-1)])
    return t


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _mate_matrix(mtype, v):
    """Connector-B frame expressed in connector-A frame for given DOF values."""
    M = np.eye(4)
    M[:3, :3] = _rot((0, 0, 1), v.get("rz", 0.0))
    M[:3, 3] = (v.get("tx", 0.0), v.get("ty", 0.0), v.get("tz", 0.0))
    return M


class _MateFrames:
    """Connector frames as seen by a mate (side b is turned over when the mate is flipped)."""

    def __init__(self, frames, mates, flip):
        self.frames, self.flip = frames, flip
        self.flipped = {m["b"] + "@" + mid for mid, m in mates.items() if m.get("flip")}
        self.current = None

    def of(self, mate, side):
        M = self.frames[mate[side]]
        return M @ self.flip if side == "b" and mate.get("flip") else M


class SolveInfo(dict):
    @property
    def ok(self):
        return self["converged"]


class Assembly:
    def __init__(self, name="Assembly 1", studios: dict | None = None):
        self.name = name
        self.studios: dict[str, PartStudio] = dict(studios or {})
        self.instances: list[dict] = []
        self.connectors: list[dict] = []
        self.mates: list[dict] = []
        self.relations: list[dict] = []
        self.last: SolveInfo | None = None
        self._geom: dict = {}

    # ------------------------------------------------------------------ building
    def _uid(self, items, prefix):
        used = {i["id"] for i in items}
        n = 1
        while f"{prefix}{n}" in used:
            n += 1
        return f"{prefix}{n}"

    def add_studio(self, key: str, studio: PartStudio):
        self.studios[key] = studio

    def insert(self, studio: str, body: str | None = None, *, id: str | None = None, at=(0, 0, 0), fixed=False,
               configuration=None, density: float | None = None, name: str | None = None) -> str:
        """Insert one body of a Part Studio as a component."""
        if studio not in self.studios:
            raise AssemblyError(f"no Part Studio '{studio}' in this assembly")
        iid = id or self._uid(self.instances, "part")
        self._check_new_instance(iid)
        self.instances.append({"id": iid, "name": name or iid, "fixed": bool(fixed), "density": density,
                               "source": {"studio": studio, "body": body, "configuration": configuration},
                               "transform": _T(p=np.asarray(at, float)).tolist()})
        return iid

    def insert_standard(self, spec: dict | None = None, *, id: str | None = None, at=(0, 0, 0), fixed=False, **kw) -> str:
        """Insert a library part: insert_standard(kind="hex_bolt", size="M8", length=30)."""
        spec = {**(spec or {}), **kw}
        part = standard_content.make(spec)          # validates
        iid = id or self._uid(self.instances, spec["kind"])
        self._check_new_instance(iid)
        self.instances.append({"id": iid, "name": part["designation"], "fixed": bool(fixed), "density": None,
                               "source": {"standard": spec}, "transform": _T(p=np.asarray(at, float)).tolist()})
        return iid

    def _check_new_instance(self, iid):
        if any(i["id"] == iid for i in self.instances):
            raise AssemblyError(f"instance '{iid}' already exists")
        if "." in iid:
            raise AssemblyError("instance ids cannot contain '.'")

    def instance(self, iid) -> dict:
        for i in self.instances:
            if i["id"] == iid:
                return i
        raise AssemblyError(f"no instance '{iid}'")

    def fix(self, iid, fixed=True):
        self.instance(iid)["fixed"] = bool(fixed)

    def move(self, iid, translate=(0, 0, 0), axis=None, angle=0.0):
        """Nudge a component (then call solve(snap=False) to pull it back onto its mates)."""
        inst = self.instance(iid)
        M = np.array(inst["transform"], float)
        D = _T(p=np.asarray(translate, float))
        if axis is not None:
            D = D @ _T(_rot(axis, ex.angle(angle)))
        inst["transform"] = (D @ M).tolist()

    def connector(self, instance: str, *, id: str | None = None, **definition) -> str:
        """Define a mate connector on a component.

        connector("base", face={"type": "face", "normal": "z", "extreme": "z"})   # centre of a planar face
        connector("shaft", face={"type": "face", "surface": "cylinder"})          # on a cylinder axis
        connector("plate", edge={"type": "edge", "curve": "circle", "near": [...]})  # centre of a hole edge
        connector("part", origin=[0, 0, 10], z=[0, 0, 1])                          # explicit, part coordinates
        connector("bolt1", standard="under_head")                                 # library connector
        Options: offset=[x, y, z] in the connector frame, flip=True, angle="30 deg".
        """
        self.instance(instance)
        cid = id or self._uid(self.connectors, "mc")
        if any(c["id"] == cid for c in self.connectors):
            raise AssemblyError(f"connector '{cid}' already exists")
        if not any(key in definition for key in ("face", "edge", "origin", "standard", "at_origin")):
            raise AssemblyError("a connector needs a face, edge, origin or standard name")
        self.connectors.append({"id": cid, "instance": instance, **definition})
        return cid

    def _connector_id(self, ref) -> str:
        if isinstance(ref, dict):
            d = dict(ref)
            return self.connector(d.pop("instance"), **d)
        if any(c["id"] == ref for c in self.connectors):
            return ref
        if isinstance(ref, str) and "." in ref:                 # "bolt1.under_head"
            inst, _, name = ref.partition(".")
            for c in self.connectors:
                if c["instance"] == inst and c.get("standard") == name and len(c) == 3:
                    return c["id"]
            return self.connector(inst, standard=name)
        raise AssemblyError(f"no mate connector '{ref}'")

    def mate(self, type: str, a, b, *, id: str | None = None, limits: dict | None = None, flip: bool = False,
             **values) -> str:
        """Mate connector `b` onto connector `a` (origins coincide, Z axes aligned).  Connectors
        picked from faces and hole edges point out of the material, so two faces that should
        touch need flip=True.  Extra keyword values preset / drive DOFs (rz="30 deg", tz=5).
        limits={"rz": ["-45 deg", "45 deg"], "tz": [0, 20]}."""
        if type not in MATE_DOFS:
            raise AssemblyError(f"unknown mate type '{type}'")
        mid = id or self._uid(self.mates, type)
        if any(m["id"] == mid for m in self.mates):
            raise AssemblyError(f"mate '{mid}' already exists")
        ca, cb = self._connector_id(a), self._connector_id(b)
        if self._conn(ca)["instance"] == self._conn(cb)["instance"]:
            raise AssemblyError("a mate joins connectors on two different components")
        m = {"id": mid, "type": type, "a": ca, "b": cb, "values": {d: 0.0 for d in MATE_DOFS[type]}, "driven": [],
             "limits": {}, "flip": bool(flip)}
        for d, lim in (limits or {}).items():
            if d not in MATE_DOFS[type]:
                raise AssemblyError(f"{type} mate has no '{d}' travel")
            lo, hi = (self._val(d, v) if v is not None else None for v in lim)
            if lo is not None and hi is not None and lo > hi:
                raise AssemblyError("limit minimum is above its maximum")
            m["limits"][d] = [lo, hi]
        self.mates.append(m)
        for d, v in values.items():
            self.set_value(mid, d, v)
        return mid

    @staticmethod
    def _val(dof, v) -> float:
        try:
            return ex.angle(v) if dof.startswith("r") else ex.length(v)
        except ex.ExpressionError as e:
            raise AssemblyError(str(e)) from e

    def _conn(self, cid):
        for c in self.connectors:
            if c["id"] == cid:
                return c
        raise AssemblyError(f"no mate connector '{cid}'")

    def _mate(self, mid):
        for m in self.mates:
            if m["id"] == mid:
                return m
        raise AssemblyError(f"no mate '{mid}'")

    def relation(self, type: str, mate1: str, mate2: str | None = None, *, id: str | None = None, ratio=None,
                 teeth: tuple | None = None, pitch_radius=None, travel_per_rev=None, pitch=None, reverse=False) -> str:
        """Couple mate travels.

        gear:        relation("gear", rev1, rev2, teeth=(20, 40))        rz2 = -(20/40) rz1
        rack_pinion: relation("rack_pinion", rev, slider, pitch_radius=15)   tz = r * rz
        screw:       relation("screw", cyl, pitch=1.25)                  tz = pitch * turns   (one cylindrical mate)
        linear:      relation("linear", slider1, slider2, ratio=2)       tz2 = 2 tz1
        """
        if type not in RELATIONS:
            raise AssemblyError(f"unknown relation '{type}'")
        m1 = self._mate(mate1)
        m2 = self._mate(mate2) if mate2 else m1
        need = {"gear": ("rz", "rz"), "rack_pinion": ("rz", "tz"), "screw": ("rz", "tz"), "linear": ("tz", "tz")}[type]
        if type != "screw" and m2 is m1:
            raise AssemblyError(f"a {type} relation needs two mates")
        if need[0] not in m1["values"] or need[1] not in m2["values"]:
            raise AssemblyError(f"{type} relation needs a mate with '{need[0]}' and one with '{need[1]}' travel")
        if type == "gear":
            kk = (teeth[0] / teeth[1]) if teeth else float(ratio if ratio is not None else 1.0)
            kk = kk if reverse else -kk                      # external gears turn opposite ways
        elif type == "rack_pinion":
            if pitch_radius is None and travel_per_rev is None:
                raise AssemblyError("rack_pinion needs pitch_radius or travel_per_rev")
            kk = ex.length(pitch_radius) if pitch_radius is not None else ex.length(travel_per_rev) / (2 * math.pi)
            kk = -kk if reverse else kk
        elif type == "screw":
            if pitch is None:
                raise AssemblyError("screw needs a pitch (travel per turn)")
            kk = ex.length(pitch) / (2 * math.pi)
            kk = -kk if reverse else kk
        else:
            kk = float(ratio if ratio is not None else 1.0)
            kk = -kk if reverse else kk
        if abs(kk) < 1e-12:
            raise AssemblyError("relation ratio cannot be zero")
        rid = id or self._uid(self.relations, type)
        self.relations.append({"id": rid, "type": type, "a": [m1["id"], need[0]], "b": [m2["id"], need[1]], "k": kk})
        self.set_value(m1["id"], need[0], m1["values"][need[0]])
        return rid

    # ------------------------------------------------------------------ driving DOFs
    def _coupled(self, mid, dof, value):
        """Targets for every DOF linked to (mid, dof) through relations."""
        tgt = {(mid, dof): value}
        todo = [(mid, dof)]
        while todo:
            n = todo.pop()
            for r in self.relations:
                a, b = tuple(r["a"]), tuple(r["b"])
                if a == n and b not in tgt:
                    tgt[b] = r["k"] * tgt[n]; todo.append(b)
                elif b == n and a not in tgt:
                    tgt[a] = tgt[n] / r["k"]; todo.append(a)
        return tgt

    def set_value(self, mate: str, dof: str, value) -> dict:
        """Drive a mate DOF.  Coupled DOFs follow through the relations; travel limits anywhere
        in the chain stop the motion at the limit."""
        m = self._mate(mate)
        if dof not in m["values"]:
            raise AssemblyError(f"{m['type']} mate has no '{dof}' travel")
        target = self._val(dof, value)
        tgt = self._coupled(mate, dof, target)
        frac, by = 1.0, None
        for (mid, d), v in tgt.items():
            mm = self._mate(mid)
            cur = mm["values"][d]
            lo, hi = mm["limits"].get(d, [None, None])
            for bound in (lo, hi):
                if bound is None:
                    continue
                if (bound is lo and v < lo - 1e-12) or (bound is hi and v > hi + 1e-12):
                    if abs(v - cur) < 1e-15:
                        f = 0.0
                    else:
                        f = float(np.clip((bound - cur) / (v - cur), 0.0, 1.0))
                    if f < frac:
                        frac, by = f, {"mate": mid, "dof": d, "limit": bound}
        cur0 = m["values"][dof]
        reached = cur0 + frac * (target - cur0)
        for (mid, d), v in self._coupled(mate, dof, reached).items():
            mm = self._mate(mid)
            mm["values"][d] = v
            if d not in mm["driven"]:
                mm["driven"].append(d)
        return {"reached": by is None, "value": reached, "limited_by": by}

    def release(self, mate: str, dof: str | None = None):
        """Stop driving a DOF so it moves freely again (unless a relation holds it)."""
        m = self._mate(mate)
        held = {tuple(r[s]) for r in self.relations for s in ("a", "b")}
        m["driven"] = [d for d in m["driven"] if (dof is not None and d != dof) or (m["id"], d) in held]

    def value(self, mate: str, dof: str) -> float:
        return self._mate(mate)["values"][dof]

    # ------------------------------------------------------------------ geometry
    def _geometry(self, inst):
        """-> {"shape", "result" | None, "standard" | None} (cached while sources are unchanged)."""
        src = inst["source"]
        if "standard" in src:
            key = ("std", json.dumps(src["standard"], sort_keys=True))
            if self._geom.get(inst["id"], (None,))[0] != key:
                self._geom[inst["id"]] = (key, {"shape": None, "result": None, "standard": standard_content.make(src["standard"])})
                self._geom[inst["id"]][1]["shape"] = self._geom[inst["id"]][1]["standard"]["shape"]
            return self._geom[inst["id"]][1]
        st = self.studios.get(src["studio"])
        if st is None:
            raise AssemblyError(f"instance '{inst['id']}': Part Studio '{src['studio']}' is missing")
        res = st.regenerate(src.get("configuration"))
        if not res.ok:
            raise AssemblyError(f"instance '{inst['id']}': Part Studio '{src['studio']}' has errors: {res.errors()}")
        body = src.get("body")
        if body is None:
            solids = [b for b in res.bodies if res.state.is_solid(b)] or res.bodies
            if len(solids) != 1:
                raise AssemblyError(f"instance '{inst['id']}': say which body of '{src['studio']}' to insert "
                                    f"({', '.join(res.bodies)})")
            body = solids[0]
        if body not in res.state.bodies:
            raise AssemblyError(f"instance '{inst['id']}': '{src['studio']}' has no body '{body}'")
        return {"shape": res.state.bodies[body], "result": res, "standard": None, "body": body}

    def _local_frame(self, c, geom) -> np.ndarray:
        if "standard" in c:
            if geom["standard"] is None or c["standard"] not in geom["standard"]["connectors"]:
                raise AssemblyError(f"connector '{c['id']}': no library connector '{c['standard']}'")
            f = geom["standard"]["connectors"][c["standard"]]
            M = _frame(f["origin"], f["z"], f.get("x"))
        elif "origin" in c:
            M = _frame([ex.length(v) for v in c["origin"]], c.get("z", (0, 0, 1)), c.get("x"))
        elif c.get("at_origin"):
            M = np.eye(4)
        else:
            if geom["result"] is None:
                raise AssemblyError(f"connector '{c['id']}': library parts use their named connectors")
            st = geom["result"].state
            kind = "face" if "face" in c else "edge"
            sel = c[kind]
            sel = {**sel, "body": geom["body"]} if isinstance(sel, dict) and "body" not in sel else sel
            try:
                items = st.select(sel, kind)
            except Exception as e:
                raise AssemblyError(f"connector '{c['id']}': {e}") from e
            own = {k.Key(s) for s in k.subshapes(geom["shape"], items[0].ShapeType())}
            items = [s for s in items if k.Key(s) in own]
            if not items:
                raise AssemblyError(f"connector '{c['id']}': the selection is not on this component")
            s = items[0]
            if kind == "face":
                stype = k.surface_type(s)
                if stype == "plane":
                    o, n = k.face_plane(s)
                    M = _frame(o, n)
                elif stype in ("cylinder", "cone"):
                    from OCP.BRepAdaptor import BRepAdaptor_Surface
                    ax = BRepAdaptor_Surface(s).Cylinder().Axis() if stype == "cylinder" else BRepAdaptor_Surface(s).Cone().Axis()
                    p0, d = k.arr(ax.Location()), k.arr(ax.Direction())
                    cen = k.center(s)
                    M = _frame(p0 + d * float((cen - p0) @ d), d)
                else:
                    raise AssemblyError(f"connector '{c['id']}': pick a planar or cylindrical face")
            else:
                ct = k.curve_type(s)
                if ct == "circle":
                    from OCP.BRepAdaptor import BRepAdaptor_Curve
                    ci = BRepAdaptor_Curve(s).Circle()
                    z = k.arr(ci.Axis().Direction())
                    # point out of the material: follow the flat face the circle lies in
                    for f in k.edge_face_map(geom["shape"]).get(k.Key(s), []):
                        if k.surface_type(f) == "plane" and abs(abs(float(k.face_plane(f)[1] @ z)) - 1) < 1e-6:
                            z = k.face_plane(f)[1]
                            break
                    M = _frame(k.arr(ci.Location()), z)
                elif ct == "line":
                    M = _frame(k.edge_mid(s), k.edge_dir(s))
                else:
                    raise AssemblyError(f"connector '{c['id']}': pick a straight or circular edge")
        if c.get("offset") is not None:
            M = M @ _T(p=[ex.length(v) for v in c["offset"]])
        if c.get("flip"):
            M = M @ _T(_rot((1, 0, 0), math.pi))
        if c.get("angle") is not None:
            M = M @ _T(_rot((0, 0, 1), ex.angle(c["angle"])))
        return M

    # ------------------------------------------------------------------ solving
    def solve(self, snap: bool = True, tol: float = 1e-9, max_iter: int = 60) -> SolveInfo:
        """Position every component so all mates hold.  With snap=True components are first
        placed from the stored mate values (exact for open chains), then closed loops are
        resolved numerically.  With snap=False the solve starts from the current positions."""
        insts = {i["id"]: i for i in self.instances if not i.get("suppressed")}
        if not insts:
            self.last = SolveInfo(converged=True, dof=0, residual=0.0, iterations=0, limits_hit=[], grounded=None)
            return self.last
        geom = {iid: self._geometry(i) for iid, i in insts.items()}
        C0 = {c["id"]: self._local_frame(c, geom[c["instance"]]) for c in self.connectors if c["instance"] in insts}
        mates = [m for m in self.mates if not m.get("suppressed")
                 and self._conn(m["a"])["instance"] in insts and self._conn(m["b"])["instance"] in insts]
        FLIP = _T(_rot((1, 0, 0), math.pi))
        C = _MateFrames(C0, {m["id"]: m for m in mates}, FLIP)
        W = {iid: np.array(i["transform"], float) for iid, i in insts.items()}
        fixed = [iid for iid, i in insts.items() if i["fixed"]]
        grounded = None
        if not fixed:
            grounded = next(iter(insts))
            fixed = [grounded]
        ia = lambda m: self._conn(m["a"])["instance"]
        ib = lambda m: self._conn(m["b"])["instance"]

        if snap:
            placed, changed = set(fixed), True
            while changed:
                changed = False
                for m in mates:
                    a, b = ia(m), ib(m)
                    if (a in placed) == (b in placed):
                        continue
                    if m["type"] == "parallel":
                        continue
                    M = _mate_matrix(m["type"], m["values"])
                    if a in placed:
                        Fa = W[a] @ C.of(m, "a")
                        if m["type"] == "ball":
                            Fb = W[b] @ C.of(m, "b")
                            W[b] = _T(p=Fa[:3, 3] - Fb[:3, 3]) @ W[b]
                        else:
                            W[b] = Fa @ M @ _inv(C.of(m, "b"))
                        placed.add(b)
                    else:
                        Fb = W[b] @ C.of(m, "b")
                        if m["type"] == "ball":
                            Fa = W[a] @ C.of(m, "a")
                            W[a] = _T(p=Fb[:3, 3] - Fa[:3, 3]) @ W[a]
                        else:
                            W[a] = Fb @ _inv(M) @ _inv(C.of(m, "a"))
                        placed.add(a)
                    changed = True

        free = [iid for iid in insts if iid not in fixed]
        col = {iid: 6 * n for n, iid in enumerate(free)}
        scale = max(1.0, max((float(np.linalg.norm(k.bbox(g["shape"])[1] - k.bbox(g["shape"])[0])) for g in geom.values()), default=1.0))

        def residual(Wc, locked):
            out = []
            for m in mates:
                T = _inv(Wc[ia(m)] @ C.of(m, "a")) @ (Wc[ib(m)] @ C.of(m, "b"))
                p, R = T[:3, 3] / scale, T[:3, :3]
                t = m["type"]
                zpar = [R[0, 2], R[1, 2]]
                if t == "fastened":
                    out += [*p, *_log(R)]
                elif t == "revolute":
                    out += [*p, *zpar]
                elif t == "slider":
                    out += [p[0], p[1], *_log(R)]
                elif t == "cylindrical":
                    out += [p[0], p[1], *zpar]
                elif t == "pin_slot":
                    out += [p[1], p[2], *zpar]
                elif t == "planar":
                    out += [p[2], *zpar]
                elif t == "ball":
                    out += [*p]
                elif t == "parallel":
                    out += zpar
                for d in locked.get(m["id"], ()):
                    v = m["values"][d]
                    if d == "rz":
                        out.append(_wrap(math.atan2(R[1, 0], R[0, 0]) - v))
                    else:
                        out.append(p["xyz".index(d[1])] - v / scale)
            return np.array(out, float)

        def apply(Wc, x):
            Wn = dict(Wc)
            for iid in free:
                c = col[iid]
                M = Wc[iid].copy()
                M[:3, :3] = _exp(x[c + 3:c + 6]) @ M[:3, :3]
                M[:3, 3] = M[:3, 3] + x[c:c + 3] * scale
                Wn[iid] = M
            return Wn

        def newton(Wc, locked):
            n = 6 * len(free)
            r = residual(Wc, locked)
            it = 0
            J = np.zeros((len(r), n))
            if n == 0 or len(r) == 0:
                return Wc, float(np.linalg.norm(r)) if len(r) else 0.0, 0, 0
            for it in range(1, max_iter + 1):
                h = 1e-6
                for j in range(n):
                    x = np.zeros(n); x[j] = h
                    xm = np.zeros(n); xm[j] = -h
                    J[:, j] = (residual(apply(Wc, x), locked) - residual(apply(Wc, xm), locked)) / (2 * h)
                if np.linalg.norm(r) < tol:
                    break
                dx, *_ = np.linalg.lstsq(J, -r, rcond=1e-9)
                step, f0 = 1.0, float(r @ r)
                while step > 1e-4:
                    Wn = apply(Wc, dx * step)
                    rn = residual(Wn, locked)
                    if float(rn @ rn) < f0:
                        Wc, r = Wn, rn
                        break
                    step /= 2
                else:
                    break
            sv = np.linalg.svd(J, compute_uv=False)
            rank = int(np.sum(sv > 1e-6 * max(1.0, sv[0]))) if len(sv) else 0
            return Wc, float(np.linalg.norm(r)), it, rank

        locked = {m["id"]: list(m["driven"]) for m in mates}
        limits_hit = []
        for _ in range(4):
            Wc, res, its, rank = newton(W, locked)
            # read back free DOF values; a free DOF beyond its travel is held at the limit
            again = False
            for m in mates:
                T = _inv(Wc[ia(m)] @ C.of(m, "a")) @ (Wc[ib(m)] @ C.of(m, "b"))
                meas = {"rz": math.atan2(T[1, 0], T[0, 0]), "tx": T[0, 3], "ty": T[1, 3], "tz": T[2, 3]}
                for d in m["values"]:
                    if d in locked[m["id"]]:
                        continue
                    v = meas[d]
                    if d == "rz":                                   # keep multi-turn continuity
                        v = m["values"][d] + _wrap(v - m["values"][d])
                    lo, hi = m["limits"].get(d, [None, None])
                    if lo is not None and v < lo - 1e-9 or hi is not None and v > hi + 1e-9:
                        m["values"][d] = lo if (lo is not None and v < lo) else hi
                        locked[m["id"]].append(d)
                        limits_hit.append({"mate": m["id"], "dof": d, "limit": m["values"][d]})
                        again = True
                    else:
                        m["values"][d] = v
            W = Wc
            if not again:
                break
        for iid in insts:
            insts[iid]["transform"] = W[iid].tolist()
        n_res = len(residual(W, locked))
        self.last = SolveInfo(converged=bool(res < 1e-6), residual=res, iterations=its,
                              dof=6 * len(free) - rank, redundant=max(0, n_res - rank),
                              limits_hit=limits_hit, grounded=grounded)
        return self.last

    # ------------------------------------------------------------------ results
    def transform(self, iid) -> np.ndarray:
        return np.array(self.instance(iid)["transform"], float)

    def world_shape(self, iid):
        inst = self.instance(iid)
        return k.transform(self._geometry(inst)["shape"], _trsf(np.array(inst["transform"], float)))

    def connector_frame(self, cid) -> np.ndarray:
        """World frame (4x4) of a mate connector at the current positions."""
        c = self._conn(cid)
        inst = self.instance(c["instance"])
        return np.array(inst["transform"], float) @ self._local_frame(c, self._geometry(inst))

    def _active(self):
        return [i for i in self.instances if not i.get("suppressed")]

    def interferences(self, min_volume: float = 1e-6, ignore: list | None = None) -> list:
        """Pairs of components whose solids overlap, with the overlap volume (mm^3)."""
        skip = {frozenset(p) for p in (ignore or [])}
        items = [(i["id"], self.world_shape(i["id"])) for i in self._active()]
        boxes = {iid: k.bbox(s) for iid, s in items}
        out = []
        for x in range(len(items)):
            for y in range(x + 1, len(items)):
                (a, sa), (b, sb) = items[x], items[y]
                if frozenset((a, b)) in skip:
                    continue
                (lo1, hi1), (lo2, hi2) = boxes[a], boxes[b]
                if np.any(lo1 > hi2 + 1e-9) or np.any(lo2 > hi1 + 1e-9):
                    continue
                if not k.solids(sa) or not k.solids(sb):
                    continue
                cm = BRepAlgoAPI_Common(sa, sb)
                if not cm.IsDone():
                    continue
                v = sum(abs(k.volume(s)) for s in k.solids(cm.Shape()))
                if v > min_volume:
                    out.append({"a": a, "b": b, "volume": float(v), "center": k.center(cm.Shape()).tolist()})
        return out

    def clearance(self, a: str, b: str) -> float:
        """Smallest distance between two components (0 when touching or overlapping)."""
        return float(k.distance(self.world_shape(a), self.world_shape(b)))

    def sweep(self, mate: str, dof: str, start, end, steps: int = 20, ignore: list | None = None) -> dict:
        """Drive a DOF through a range and check for collisions at every step."""
        a, b = self._val(dof, start), self._val(dof, end)
        frames, first = [], None
        for i in range(steps + 1):
            v = a + (b - a) * i / steps
            drive = self.set_value(mate, dof, v)
            info = self.solve()
            hits = self.interferences(ignore=ignore)
            frames.append({"value": drive["value"], "reached": drive["reached"], "converged": info.ok,
                           "interferences": hits,
                           "transforms": {i_["id"]: i_["transform"] for i_ in self._active()}})
            if hits and first is None:
                first = {"value": drive["value"], "step": i, "pairs": [(h["a"], h["b"]) for h in hits]}
            if not drive["reached"]:
                break
        return {"frames": frames, "first_collision": first, "limit_reached": not frames[-1]["reached"]}

    def mass_properties(self, instances: list | None = None) -> dict:
        """Mass (kg), centre of gravity (mm, world) and inertia tensor about it (kg mm^2)."""
        rows, M, mc = [], 0.0, np.zeros(3)
        for inst in self._active():
            if instances and inst["id"] not in instances:
                continue
            g = self._geometry(inst)
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(g["shape"], props)
            vol = props.Mass()
            rho = inst.get("density") or (g["standard"]["density"] if g["standard"] else DEFAULT_DENSITY)
            mass = vol * 1e-9 * rho
            Wm = np.array(inst["transform"], float)
            cog = Wm[:3, :3] @ k.arr(props.CentreOfMass()) + Wm[:3, 3]
            mi = props.MatrixOfInertia()
            I = np.array([[mi.Value(r, c) for c in (1, 2, 3)] for r in (1, 2, 3)]) * 1e-9 * rho
            I = Wm[:3, :3] @ I @ Wm[:3, :3].T
            rows.append({"id": inst["id"], "mass": mass, "volume": vol, "density": rho, "cog": cog, "inertia": I})
            M += mass
            mc += mass * cog
        cog = mc / M if M > 0 else np.zeros(3)
        I = np.zeros((3, 3))
        for r in rows:
            d = r["cog"] - cog
            I += r["inertia"] + r["mass"] * (float(d @ d) * np.eye(3) - np.outer(d, d))
        return {"mass": M, "cog": cog.tolist(), "inertia": I.tolist(),
                "volume": float(sum(r["volume"] for r in rows)),
                "instances": [{**r, "cog": r["cog"].tolist(), "inertia": r["inertia"].tolist()} for r in rows]}

    def bom(self) -> list:
        groups = {}
        for inst in self._active():
            src = inst["source"]
            if "standard" in src:
                key, name = json.dumps(src["standard"], sort_keys=True), self._geometry(inst)["standard"]["designation"]
            else:
                key = json.dumps([src["studio"], self._geometry(inst)["body"], src.get("configuration")], sort_keys=True, default=str)
                name = f"{src['studio']} / {self._geometry(inst)['body']}"
            g = groups.setdefault(key, {"item": name, "quantity": 0, "instances": [], "standard": "standard" in src})
            g["quantity"] += 1
            g["instances"].append(inst["id"])
        return list(groups.values())

    def mesh(self, lin_defl=0.1, ang_defl=0.3) -> dict:
        """Per-instance display mesh in part coordinates plus its 4x4 world transform."""
        out = []
        for inst in self._active():
            verts, tris, base = [], [], 0
            for v, t in k.tessellate(self._geometry(inst)["shape"], lin_defl, ang_defl):
                verts += v.tolist(); tris += (t + base).tolist(); base += len(v)
            out.append({"id": inst["id"], "name": inst["name"], "transform": inst["transform"], "vertices": verts,
                        "triangles": tris})
        return {"instances": out}

    def export(self, path, format: str | None = None, **options) -> str:
        """Write the assembled instances to STEP, IGES, BREP, STL, OBJ, glTF / GLB or 3DM (by file extension)."""
        from . import exchange
        insts = self._active()
        try:
            return exchange.export_shapes([self.world_shape(i["id"]) for i in insts], path, format,
                                          names=[i.get("name") or i["id"] for i in insts], **options)
        except exchange.ExchangeError as e:
            raise AssemblyError(str(e)) from e

    def export_step(self, path):
        k.write_step([self.world_shape(i["id"]) for i in self._active()], str(path))
        return str(path)

    # ------------------------------------------------------------------ in-context editing
    def update_context(self, instance: str, include: list | None = None, feature_id: str = "context") -> str:
        """Edit a part in place: snapshot the neighbouring components, at their assembled
        positions, into the part's own Part Studio as reference geometry (feature `context`).
        The part's features can then pick their faces and edges, project them into sketches or
        use them as boolean tools.  Call again after the assembly moves to refresh the snapshot."""
        inst = self.instance(instance)
        if "studio" not in inst["source"]:
            raise AssemblyError("library parts cannot be edited in context")
        self.solve()
        Wt = np.array(inst["transform"], float)
        bodies = {}
        for other in self._active():
            if other["id"] == instance or (include and other["id"] not in include):
                continue
            rel = _inv(Wt) @ np.array(other["transform"], float)
            shape = k.transform(self._geometry(other)["shape"], _trsf(rel))
            buf = io.BytesIO()
            BRepTools.Write_s(shape, buf)
            bodies[other["id"]] = buf.getvalue().decode()
        studio = self.studios[inst["source"]["studio"]]
        params = {"bodies": bodies, "assembly": self.name, "instance": instance}
        if any(f["id"] == feature_id for f in studio.features):
            studio.get(feature_id)["params"] = params
        else:
            studio.add("context", params, id=feature_id, name="Assembly context", index=0)
        return feature_id

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"format": "nurbs-cad.assembly", "version": 1, "name": self.name, "units": "mm",
                "studios": {key: s.to_dict() for key, s in self.studios.items()},
                "instances": copy.deepcopy(self.instances), "connectors": copy.deepcopy(self.connectors),
                "mates": copy.deepcopy(self.mates), "relations": copy.deepcopy(self.relations)}

    @classmethod
    def from_dict(cls, d: dict) -> "Assembly":
        if d.get("format") != "nurbs-cad.assembly":
            raise AssemblyError("not an assembly document")
        a = cls(d.get("name", "Assembly 1"), {key: PartStudio.from_dict(s) for key, s in d.get("studios", {}).items()})
        a.instances = copy.deepcopy(d.get("instances", []))
        a.connectors = copy.deepcopy(d.get("connectors", []))
        a.mates = copy.deepcopy(d.get("mates", []))
        a.relations = copy.deepcopy(d.get("relations", []))
        return a

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path) -> "Assembly":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))
