"""Post-compile face resolver: zone rules -> final OpenCascade face indices.

Downstream tools (``cem_shape_opt.cad_io``, ``xband_stealth_opt``, the OpenFOAM
exporter) key boundary conditions by the position of a face in
``TopExp_Explorer(shape, TopAbs_FACE)`` over the shape they read from the STEP file.
Those positions change after sewing, booleans and STEP round trips, so the save file
never stores them. This module works them out from scratch every time:

1. ``canonicalize`` writes the compiled compound to STEP and reads it back. The shape
   that comes back is what any OCP STEP reader sees; its explorer order is the index.
2. Every face of that shape is tied to the compiled face it came from (centroid + area
   signature, then nearest-surface fallback), which gives its ``FaceOrigin`` lineage.
3. ``SurfaceZoneRule`` objects are evaluated in list order against the lineage, or, for
   painted anchors, by projecting each anchor point on the final shape with
   ``BRepExtrema_DistShapeShape``.

The result is deterministic: same IR in, same index table out.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Controller, STEPControl_Reader, STEPControl_Writer
from scipy.spatial import cKDTree

from . import occ_utils as ou
from .ir import AircraftDesignIR, FuselageComponent, LiftingSurfaceComponent, SurfaceZoneRule
from .ocp_compiler import CompiledAircraft, FaceOrigin

_STEP_LOCK = threading.Lock()  # Interface_Static is process-global
STEPControl_Controller.Init_s()  # defines the write.step.* / xstep.* statics
try:  # the STEP writer prints a transfer banner on every call
    from OCP.Message import Message, Message_Gravity

    for _p in list(Message.DefaultMessenger_s().Printers()):
        _p.SetTraceLevel(Message_Gravity.Message_Fail)
except Exception:  # pragma: no cover - cosmetic only
    pass

BODY_NAME = {"wing": "wing", "canard": "wing", "tail": "tail", "vertical_tail": "tail"}  # everything else: fuselage


def body_name(role: str) -> str:
    """Coarse body class xband_stealth_opt works with (fuselage / wing / tail)."""
    return BODY_NAME.get(role, "fuselage")


# ------------------------------------------------------------------ STEP I/O


class _Statics:
    def __init__(self, **vals):
        self.vals, self.old = vals, {}

    def __enter__(self):
        _STEP_LOCK.acquire()
        for k, v in self.vals.items():
            key = k.replace("_", ".")
            self.old[key] = Interface_Static.CVal_s(key)
            Interface_Static.SetCVal_s(key, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            Interface_Static.SetCVal_s(k, v)
        _STEP_LOCK.release()


def write_step(shape, path, schema: str = "AP214IS") -> Path:
    """Write ``shape`` (modelled in metres) as a STEP file whose length unit is the metre."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _Statics(xstep_cascade_unit="M", write_step_unit="M", write_step_schema=schema):
        w = STEPControl_Writer()
        if w.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone:
            raise IOError("STEP transfer failed")
        if w.Write(str(path)) != IFSelect_RetDone:
            raise IOError(f"could not write {path}")
    return path


def read_step(path, unit: str = "M"):
    """Read a STEP file into ``unit`` ("M": metres; "MM": what a default OCP reader returns)."""
    with _Statics(xstep_cascade_unit=unit):
        r = STEPControl_Reader()
        if r.ReadFile(str(path)) != IFSelect_RetDone:
            raise IOError(f"could not read {path}")
        r.TransferRoots()
        shape = r.OneShape()
    if shape.IsNull():
        raise IOError(f"no geometry in {path}")
    return shape


def canonicalize(shape, path):
    """STEP round trip. Returns the re-read shape (metres): the canonical face order."""
    write_step(shape, path)
    return read_step(path, "M")


# ---------------------------------------------------------------- resolution


@dataclass
class ResolvedFace:
    face_index: int
    component_id: str
    body_id: str
    body_role: str
    body_name: str
    side: str
    part: str
    rcs_material: str = "PEC"
    aero_patch_type: str = "wall"
    rule_ids: List[str] = field(default_factory=list)
    color: Optional[str] = None
    control_surface_id: Optional[str] = None
    interface: Optional[str] = None
    lineage: str = "signature"  # signature | nearest | none
    centroid: tuple = (0.0, 0.0, 0.0)
    anchor: tuple = (0.0, 0.0, 0.0)  # a point on the face itself (the centroid of a curved face is not)
    normal: tuple = (0.0, 0.0, 1.0)  # outward normal at the anchor
    area: float = 0.0

    def to_json(self) -> dict:
        d = dict(self.__dict__)
        d["centroid"] = [round(float(v), 6) for v in self.centroid]
        d["anchor"] = [round(float(v), 6) for v in self.anchor]
        d["normal"] = [round(float(v), 5) for v in self.normal]
        d["area"] = round(float(self.area), 8)
        return d


@dataclass
class Resolution:
    faces: List[ResolvedFace]
    warnings: List[str]
    rule_hits: Dict[str, List[int]]  # rule_id -> face indices it tagged

    @property
    def patch_count(self) -> int:
        return len(self.faces)

    def indices(self, **where) -> List[int]:
        return [f.face_index for f in self.faces if all(getattr(f, k) == v for k, v in where.items())]

    def table(self) -> List[dict]:
        """Face indices grouped by component, material and patch type (the inspector table)."""
        groups: Dict[tuple, List[int]] = {}
        for f in self.faces:
            groups.setdefault((f.component_id, f.body_role, f.rcs_material, f.aero_patch_type), []).append(f.face_index)
        return [dict(component_id=k[0], body_role=k[1], rcs_material=k[2], aero_patch_type=k[3], face_indices=v)
                for k, v in groups.items()]


class _FaceIndex:
    """Closest-face queries on a shape (bounding-box pruned BRepExtrema)."""

    def __init__(self, shape):
        self.faces = ou.faces(shape)
        boxes = [ou.bbox(f) for f in self.faces]
        self.lo = np.array([b[0] for b in boxes]).reshape(-1, 3)
        self.hi = np.array([b[1] for b in boxes]).reshape(-1, 3)

    def closest(self, p) -> tuple:
        """(face index, distance) of the face nearest to point p; ties go to the lowest index."""
        if not self.faces:
            return -1, float("inf")
        p = np.asarray(p, dtype=float)
        lower = np.linalg.norm(np.maximum(np.maximum(self.lo - p, p - self.hi), 0.0), axis=1)
        v, best, bd = ou.vertex(p), -1, float("inf")
        for i in np.argsort(lower, kind="stable"):
            if lower[i] > bd + 1e-9:
                break
            d = ou.distance(v, self.faces[i])[0]
            if d < bd - 1e-9 or (abs(d - bd) <= 1e-9 and i < best):
                best, bd = int(i), d
        return best, bd


def _match_origins(final_shape, compiled: CompiledAircraft, scale: float):
    """Origin (and how it was found) of every face of the final shape."""
    final = ou.faces(final_shape)
    src = ou.faces(compiled.shape)
    props_f = [ou.face_props(f) for f in final]
    if not src:
        return [(None, "none")] * len(final), props_f
    props_s = [ou.face_props(f) for f in src]
    cs = np.array([p[0] for p in props_s]) * scale
    as_ = np.array([p[1] for p in props_s]) * scale**2
    lo, hi = ou.bbox(final_shape)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    tree = cKDTree(cs)
    out, used = [], set()
    k = min(6, len(src))
    for i, (c, a) in enumerate(props_f):
        d, idx = tree.query(c, k=k)
        d, idx = np.atleast_1d(d), np.atleast_1d(idx)
        hit = None
        cands = [int(j) for dj, j in zip(d, idx) if dj < 1e-5 * diag and abs(as_[j] - a) <= 1e-4 * max(a, 1e-12)]
        if i in cands and i not in used:  # the usual case: the round trip kept the order
            hit = i
        else:
            hit = next((j for j in cands if j not in used), None)
        if hit is not None:
            used.add(hit)
            out.append((compiled.origins[hit], "signature"))
        else:
            out.append((None, "none"))
    if any(o is None for o, _ in out):  # faces the round trip changed: nearest compiled surface
        index = _FaceIndex(compiled.shape)
        for i, (o, _) in enumerate(out):
            if o is None:
                p, _n = ou.face_point_normal(final[i])
                j, dist = index.closest(p / scale)
                if j >= 0 and dist < 1e-3 * diag / scale:
                    out[i] = (compiled.origins[j], "nearest")
    return out, props_f


def _in(v, rng, tol=1e-6) -> bool:
    return v is not None and rng[0] - tol <= v <= rng[1] + tol


def _rule_matches(rule: SurfaceZoneRule, o: FaceOrigin, comp) -> bool:
    if o is None or o.component_id != rule.component_id:
        return False
    if rule.selector_type == "component":
        return True
    if rule.selector_type == "station_range":
        if isinstance(comp, LiftingSurfaceComponent):
            return _in(o.eta, rule.range)
        return o.local_centroid is not None and _in(o.local_centroid[0], rule.range)
    if rule.selector_type == "chord_range":
        if not _in(o.chord_frac, rule.range):
            return False
        if rule.eta_range is not None and not _in(o.eta, rule.eta_range):
            return False
        return rule.surface_side == "both" or o.surface_side == rule.surface_side
    return False


def resolve(final_shape, compiled: CompiledAircraft, scale: float = 1.0) -> Resolution:
    """Resolve every face of ``final_shape`` (in explorer order). ``scale`` is the length of
    one metre in the units of ``final_shape`` (1000 for a default OCP read of the STEP file)."""
    ir: AircraftDesignIR = compiled.ir
    matches, props = _match_origins(final_shape, compiled, scale)
    comps = {c.id: c for c in ir.components}
    faces: List[ResolvedFace] = []
    warnings: List[str] = []
    final_faces = ou.faces(final_shape)
    for i, ((o, how), (c, a)) in enumerate(zip(matches, props)):
        anchor, normal = ou.face_point_normal(final_faces[i])
        anchor, normal = tuple(anchor / scale), tuple(normal)
        if o is None:
            warnings.append(f"face {i}: no lineage (not produced by the compiler)")
            faces.append(ResolvedFace(i, "", "", "fuselage", "fuselage", "center", "unknown", lineage="none",
                                      centroid=tuple(c / scale), anchor=anchor, normal=normal, area=a / scale**2))
            continue
        faces.append(ResolvedFace(
            face_index=i, component_id=o.component_id, body_id=o.body_id, body_role=o.body_role,
            body_name=body_name(o.body_role), side=o.side, part=o.part,
            aero_patch_type=o.interface or "wall", control_surface_id=o.control_surface_id, interface=o.interface,
            lineage=how, centroid=tuple(c / scale), anchor=anchor, normal=normal, area=a / scale**2))
    index: Optional[_FaceIndex] = None
    hits: Dict[str, List[int]] = {}
    for rule in ir.zone_rules:
        if not rule.enabled:
            continue
        sel: List[int] = []
        if rule.selector_type in ("component", "station_range", "chord_range"):
            comp = comps.get(rule.component_id)
            if comp is None:
                warnings.append(f"rule {rule.rule_id}: component {rule.component_id} does not exist")
                continue
            sel = [i for i, (o, _) in enumerate(matches) if _rule_matches(rule, o, comp)]
        elif rule.selector_type == "planar_box":
            lo, hi = np.asarray(rule.box_min), np.asarray(rule.box_max)
            boxes = [(lo, hi)]
            if rule.mirror:
                boxes.append((np.array([lo[0], -hi[1], lo[2]]), np.array([hi[0], -lo[1], hi[2]])))
            sel = [f.face_index for f in faces
                   if any(np.all(np.asarray(f.centroid) >= b0 - 1e-9) and np.all(np.asarray(f.centroid) <= b1 + 1e-9)
                          for b0, b1 in boxes)]
        else:  # face_centroid_anchor
            index = index or _FaceIndex(final_shape)
            pts = [np.asarray(p, dtype=float) for p in rule.anchor_points]
            if rule.mirror:
                pts += [p * (1, -1, 1) for p in pts if abs(p[1]) > 1e-9]
            for p in pts:
                j, d = index.closest(p * scale)
                if j < 0 or d / scale > rule.anchor_max_distance:
                    warnings.append(f"rule {rule.rule_id}: anchor {tuple(round(float(v), 4) for v in p)} is "
                                    f"{d / scale:.4f} m from the skin and was skipped")
                elif j not in sel:
                    sel.append(j)
        if not sel:
            warnings.append(f"rule {rule.rule_id}: matched no face")
        hits[rule.rule_id] = sorted(sel)
        for i in sel:
            f = faces[i]
            if rule.rcs_material is not None:
                f.rcs_material = rule.rcs_material
            if rule.aero_patch_type is not None:
                f.aero_patch_type = rule.aero_patch_type
            if rule.color is not None:
                f.color = rule.color
            f.rule_ids.append(rule.rule_id)
    return Resolution(faces, warnings, hits)
