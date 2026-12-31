"""AircraftDesignIR -> exact OpenCascade B-Rep (direct OCP, no cadquery.Workplane).

* Fuselage bodies: ``BRepOffsetAPI_ThruSections`` through one wire per station. Every
  wire is cut at the same vertex indices (all indices that are sharp at any station), so
  a chine becomes a real B-Rep edge running the length of the body. A vertex that is
  sharp at a station ends its spline there (C0); a vertex that is smooth at a station
  lies inside one C2 spline that is only split into two edges (exactly smooth).
* Lifting surfaces: lofted airfoil wires (upper edge, lower edge, optional blunt
  trailing edge), ruled or smooth along the span, control surfaces cut out as sub-solids.
* Zone rules of type ``station_range`` / ``chord_range`` are imprinted on the skin
  (``BRepAlgoAPI_Splitter`` + ``BRepBuilderAPI_Sewing``) so the region is a set of whole faces.
* Every face of the final compound carries a ``FaceOrigin`` (which component, which
  part of it, where on it). Origins follow faces through booleans, splitting, sewing and
  mirroring by modeller history, with a geometric fallback.
* Keep-in volumes are checked against the solid that should contain them.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GeomAbs import GeomAbs_C1, GeomAbs_C2
from OCP.ShapeFix import ShapeFix_Solid
from OCP.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_ON, TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt, gp_Vec

from . import occ_utils as ou
from . import profiles as pf
from .ir import (
    AircraftDesignIR,
    AttachmentPartComponent,
    FuselageComponent,
    KeepInVolume,
    LiftingSurfaceComponent,
    SurfaceZoneRule,
)

BIG = 1.0e3  # half-size of cutting planes / prisms, metres


# ------------------------------------------------------------------ records


@dataclass
class FaceOrigin:
    """Where a final face comes from. This is what zone rules are evaluated against."""

    component_id: str
    body_role: str
    body_id: str = ""
    side: str = "center"  # center | starboard | port
    part: str = ""  # strip:<k0>-<k1>, cap:nose, upper, lower, te, cap:root, cut, cavity, interface:engine_face, ...
    local_centroid: Optional[tuple] = None  # centroid in the component frame (mirror bodies: the starboard twin's)
    eta: Optional[float] = None  # lifting surfaces
    chord_frac: Optional[float] = None
    surface_side: Optional[str] = None  # upper | lower
    control_surface_id: Optional[str] = None
    interface: Optional[str] = None  # engine_face | nozzle_exit
    source_part: Optional[str] = None  # imported propulsion part


@dataclass
class Body:
    body_id: str
    component_id: str
    body_role: str
    side: str
    shape: object  # TopoDS_Shape (solid, or compound for imported assemblies)
    origins: List[FaceOrigin]  # one per face of ``shape`` in TopExp order
    closed: bool = True
    key: str = ""  # changes whenever the geometry or placement of the body changes


@dataclass
class KeepInResult:
    id: str
    name: str
    status: str  # ok | protrudes | clearance | outside | overlaps | error
    container_id: Optional[str] = None
    protrusion_volume: float = 0.0
    protrusion_fraction: float = 0.0
    region_min: Optional[list] = None  # bounding box of the part that sticks out
    region_max: Optional[list] = None
    clearance: Optional[float] = None
    closest_points: Optional[list] = None
    overlaps_with: List[str] = field(default_factory=list)
    message: str = ""
    shape: object = None
    region_shape: object = None

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("shape", "region_shape")}
        return d


@dataclass
class CompiledAircraft:
    ir: AircraftDesignIR
    bodies: List[Body]
    shape: object  # TopoDS_Compound of every body, metres
    origins: List[FaceOrigin]  # one per face of ``shape`` in TopExp order
    keep_ins: List[KeepInResult]
    world: Dict[str, np.ndarray]  # component id -> 4x4 world matrix
    errors: List[dict]
    timings: Dict[str, float]

    @property
    def face_count(self) -> int:
        return len(self.origins)


class CompileError(RuntimeError):
    pass


# ------------------------------------------------------------- history


def _check_solid(shape, what: str):
    if shape is None or shape.IsNull():
        raise CompileError(f"{what}: empty result")
    return shape


def _as_solid(shape, what: str):
    """First solid of a builder result, with outward orientation."""
    sol = ou.solids(shape)
    if not sol:
        raise CompileError(f"{what}: no solid produced")
    s = sol[0] if len(sol) == 1 else ou.compound(sol)
    if len(sol) == 1 and ou.volume(s) < 0:
        s = TopoDS.Solid_s(s.Reversed())
    return s


def _images(builder, face) -> list:
    """Faces of the builder result that descend from ``face`` (itself when untouched)."""
    if builder.IsDeleted(face):
        return []
    mod = ou.list_items(builder.Modified(face))
    return mod if mod else [face]


def _transfer(result_shape, sources: Sequence[tuple], builders: Sequence, fallback_origin=None) -> List[FaceOrigin]:
    """Origins for the faces of ``result_shape``. ``sources`` is [(face, origin)] of the
    inputs; each builder in ``builders`` is applied in turn (boolean, then sewing...)."""
    cur = list(sources)
    for b in builders:
        nxt = []
        for f, o in cur:
            if isinstance(b, BRepBuilderAPI_Sewing):
                img = b.ModifiedSubShape(f) if b.IsModifiedSubShape(f) else (b.Modified(f) if b.IsModified(f) else f)
                nxt.append((img, o))
            else:
                nxt.extend((g, o) for g in _images(b, f))
        cur = nxt
    table = ou.ShapeDict()
    for f, o in cur:
        table.set(f, o)
    out, missing = [], []
    final = ou.faces(result_shape)
    for i, f in enumerate(final):
        o = table.get(f)
        out.append(o)
        if o is None:
            missing.append(i)
    if missing:  # geometric fallback: the source face the result face lies on
        for i in missing:
            p, _ = ou.face_point_normal(final[i])
            v, best, bd = ou.vertex(p), None, 1e-6
            for f, o in sources:
                d, _, _ = ou.distance(v, f)
                if d < bd:
                    best, bd = o, d
            out[i] = best if best is not None else fallback_origin
    return out


def _split_faces(solid, tools: Sequence, origins: List[FaceOrigin], cut_origin: FaceOrigin):
    """Imprint ``tools`` (faces / shells) on the skin of ``solid``: the faces are split along
    the tools, sewn back and closed into a solid again. Returns (solid, origins)."""
    if not tools:
        return solid, origins
    src = list(zip(ou.faces(solid), origins))
    shells = []
    exp = TopExp_Explorer(solid, TopAbs_SHELL)
    while exp.More():
        shells.append(exp.Current())
        exp.Next()
    sp = BRepAlgoAPI_Splitter()
    sp.SetArguments(ou.shape_list(shells))
    sp.SetTools(ou.shape_list(tools))
    sp.SetRunParallel(False)
    sp.Build()
    if not sp.IsDone():
        raise CompileError("zone imprint failed (splitter)")
    pieces = ou.faces(sp.Shape())
    if len(pieces) == len(src):
        return solid, origins  # the tools miss the body
    sew = BRepBuilderAPI_Sewing(1e-6)
    for f in pieces:
        sew.Add(f)
    sew.Perform()
    sewn = sew.SewedShape()
    exp = TopExp_Explorer(sewn, TopAbs_SHELL)
    if not exp.More():
        raise CompileError("zone imprint failed (sewing gave no shell)")
    mk = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(exp.Current()))
    out = mk.Solid()
    if ou.volume(out) < 0:
        out = TopoDS.Solid_s(out.Reversed())
    if not BRepCheck_Analyzer(out).IsValid():
        fix = ShapeFix_Solid(out)
        fix.Perform()
        out = _as_solid(fix.Solid(), "zone imprint")
    return out, _transfer(out, src, [sp, sew], cut_origin)


def _boolean(kind: str, a, tools: Sequence, what: str):
    cls = {"cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common, "fuse": BRepAlgoAPI_Fuse}[kind]
    op = cls()
    op.SetArguments(ou.shape_list([a]))
    op.SetTools(ou.shape_list(tools))
    op.SetRunParallel(True)
    op.SetUseOBB(True)
    op.Build()
    if not op.IsDone():
        raise CompileError(f"{what}: boolean {kind} failed")
    return op


def _x_plane(x: float):
    return BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(float(x), 0, 0), gp_Dir(1, 0, 0)), -BIG, BIG, -BIG, BIG).Face()


def _y_plane(y: float):
    return BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, float(y), 0), gp_Dir(0, 1, 0)), -BIG, BIG, -BIG, BIG).Face()


def _prism_z(points_xy: Sequence, closed: bool):
    """Vertical wall (open polyline) or solid prism (closed polygon) through the XY points."""
    mk = BRepBuilderAPI_MakePolygon()
    for x, y in points_xy:
        mk.Add(gp_Pnt(float(x), float(y), -BIG))
    if closed:
        mk.Close()
    w = mk.Wire()
    base = BRepBuilderAPI_MakeFace(w, True).Face() if closed else w
    return BRepPrimAPI_MakePrism(base, gp_Vec(0, 0, 2 * BIG)).Shape()


def _thru_sections(sections: Sequence, ruled: bool, continuity: str = "G2"):
    """sections: wires, or ("point", xyz) for a tip. Returns the builder."""
    ts = BRepOffsetAPI_ThruSections(True, ruled, 1e-6)
    ts.CheckCompatibility(False)
    if not ruled:
        ts.SetSmoothing(False)
        ts.SetContinuity(GeomAbs_C1 if continuity == "G1" else GeomAbs_C2)
        ts.SetMaxDegree(8)
    for s in sections:
        if isinstance(s, tuple):
            ts.AddVertex(ou.vertex(s[1]))
        else:
            ts.AddWire(s)
    ts.Build()
    if not ts.IsDone():
        raise CompileError("loft failed (ThruSections)")
    return ts


def _edges(w) -> list:
    from OCP.BRepTools import BRepTools_WireExplorer

    out, ex = [], BRepTools_WireExplorer(w)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _label_caps(solid, axis: int, caps: Dict[str, float]) -> ou.ShapeDict:
    """Name the flat end faces of a loft: normal along ``axis`` and lying at the given coordinate."""
    table = ou.ShapeDict()
    for f in ou.faces(solid):
        c, _ = ou.face_props(f)
        _, nrm = ou.face_point_normal(f)
        if abs(abs(nrm[axis]) - 1.0) > 1e-6:
            continue
        for name, pos in caps.items():
            if abs(c[axis] - pos) < 1e-6:
                table.set(f, name)
    return table


def _label_faces(solid, edges: Sequence, names: Sequence[str], table: Optional[ou.ShapeDict] = None) -> ou.ShapeDict:
    """Name the loft faces a section edge lies on (the midpoint of the edge is on them).
    ThruSections' own GeneratedFace is not reliable once the sections have several edges."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    table = table if table is not None else ou.ShapeDict()
    fs = ou.faces(solid)
    for e, name in zip(edges, names):
        c = BRepAdaptor_Curve(e)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        v = ou.vertex((p.X(), p.Y(), p.Z()))
        for f in fs:
            if f not in table and ou.distance(v, f)[0] < 1e-6:
                table.set(f, name)
    return table


# ---------------------------------------------------------------- fuselage


def station_wire(pts3: np.ndarray, sharp: np.ndarray, splits: Sequence[int]):
    """Closed wire through the loop points, one edge between consecutive split indices.
    Sharp vertices end a spline (C0 corner); the others are interior to a C2 spline."""
    n = len(pts3)
    splits = list(splits)
    corners = [k for k in splits if sharp[k]]
    edges = []
    if not corners:
        u = ou.chord_params(pts3, closed=True)
        crv = ou.interpolate(pts3, u, periodic=True)
        for i, k0 in enumerate(splits):
            k1 = splits[(i + 1) % len(splits)]
            u0, u1 = u[k0], u[k1] if k1 > k0 else u[k1] + u[-1]
            edges.append(ou.edge(crv, u0, u1))
        return ou.wire(edges), edges
    by_start = {}
    for j, c0 in enumerate(corners):
        c1 = corners[(j + 1) % len(corners)]
        idx = [c0]
        k = c0
        while True:
            k = (k + 1) % n
            idx.append(k)
            if k == c1:
                break
        run = pts3[idx]
        u = ou.chord_params(run)
        crv = ou.interpolate(run, u)
        cuts = [m for m, kk in enumerate(idx) if kk in splits and 0 < m < len(idx) - 1]
        bounds = [0] + cuts + [len(idx) - 1]
        for a, b in zip(bounds, bounds[1:]):
            by_start[idx[a]] = ou.edge(crv, u[a], u[b])
    edges = [by_start[k] for k in splits]
    return ou.wire(edges), edges


def _strip_name(k0: int, k1: int, n: int) -> str:
    return f"strip:{k0}-{k1 if k1 > k0 else k1 + n}"


_FAIR_STEPS = 3  # shape-preserving rings added inside every span between two stations


def _fair_sections(comp: FuselageComponent, sections: list, loops: list, splits: Sequence[int]) -> list:
    """Add rings between the stations so that a sculpted ring only changes the skin next to it.

    A smooth loft through a handful of rings is a global spline: pulling one ring out makes the
    skin dip or bulge the other way spans away, tail and nose included. Each ring vertex is
    therefore carried along the body by a monotone cubic (PCHIP), which never overshoots its
    stations and only reacts to the neighbouring ones; the loft then runs through the stations
    and these in-between rings. The stations themselves are met exactly.
    """
    from scipy.interpolate import PchipInterpolator

    xs = np.array([st.x for st in comp.stations], dtype=float)
    if np.any(np.diff(xs) <= 1e-9):
        return sections
    n = comp.n_vertices_per_ring
    track = PchipInterpolator(xs, np.stack(loops), axis=0)
    flags = [pf.station_loop(st, n, comp.symmetry_y)[1] for st in comp.stations]
    point = [isinstance(sec, tuple) for sec in sections]
    # a body with many stations is already held closely; fewer in-between rings keep the rebuild quick
    steps = _FAIR_STEPS if len(sections) <= 6 else 2 if len(sections) <= 9 else 1
    out = []
    for i, sec in enumerate(sections):
        out.append(sec)
        if i == len(sections) - 1:
            break
        # a chine runs on where both ends of the span have it (or the other end is a tip)
        sharp = flags[i + 1] if point[i] else flags[i] if point[i + 1] else flags[i] & flags[i + 1]
        for t in np.arange(1, steps + 1) / (steps + 1):
            x = xs[i] + t * (xs[i + 1] - xs[i])
            pts = track(x)
            if pf.is_degenerate(pts):
                continue
            out.append(station_wire(np.column_stack([np.full(n, x), pts]), sharp, splits)[0])
    return out


def _build_fuselage(comp: FuselageComponent, rules: Sequence[SurfaceZoneRule]) -> List[Body]:
    n = comp.n_vertices_per_ring
    splits = pf.fuselage_split_indices(comp)
    sections, first_edges, loops = [], None, []
    for i, st in enumerate(comp.stations):
        pts, sharp = pf.station_loop(st, n, comp.symmetry_y)
        loops.append(pts)
        if pf.is_degenerate(pts):
            if i not in (0, len(comp.stations) - 1):
                raise CompileError(f"station {st.station_id} collapses to a point; only the first or last may")
            sections.append(("point", (st.x, float(pts[:, 0].mean()), float(pts[:, 1].mean()))))
            continue
        p3 = np.column_stack([np.full(n, st.x), pts])
        w, edges = station_wire(p3, sharp, splits)
        sections.append(w)
        if first_edges is None:
            first_edges = edges
    if sum(1 for s in sections if not isinstance(s, tuple)) < 1 or len(sections) < 2:
        raise CompileError("a fuselage needs at least one non-degenerate station")
    if comp.loft_continuity != "C0" and len(sections) >= 3:
        sections = _fair_sections(comp, sections, loops, splits)
    ruled = comp.loft_continuity == "C0"
    try:
        ts = _thru_sections(sections, ruled=ruled, continuity=comp.loft_continuity)
    except CompileError:
        # The smooth loft to a tip point can fail outright for some ring shapes (seen with a
        # section that differs slightly top to bottom). A ring a thousandth the size of its
        # neighbour, centred on the tip, stands in for the point; its flat is far below a millimetre.
        if ruled or not any(isinstance(sec, tuple) for sec in sections):
            raise
        last = len(comp.stations) - 1
        for i, j in ((0, 1), (last, last - 1)):
            if not pf.is_degenerate(loops[i]) or pf.is_degenerate(loops[j]):
                continue
            c = loops[i].mean(axis=0)
            pts = c + 1e-3 * (loops[j] - loops[j].mean(axis=0))
            sharp = pf.station_loop(comp.stations[j], n, comp.symmetry_y)[1]
            w = station_wire(np.column_stack([np.full(n, comp.stations[i].x), pts]), sharp, splits)[0]
            sections[0 if i == 0 else -1] = w
        ts = _thru_sections(sections, ruled=ruled, continuity=comp.loft_continuity)
    solid = _as_solid(ts.Shape(), comp.id)
    base = FaceOrigin(component_id=comp.id, body_role=comp.body_role, body_id=comp.id)
    x0, x1 = comp.stations[0].x, comp.stations[-1].x
    table = _label_caps(solid, 0, {"cap:nose": x0, "cap:tail": x1})
    _label_faces(solid, first_edges,
                 [_strip_name(splits[i], splits[(i + 1) % len(splits)], n) for i in range(len(splits))], table)
    origins = [replace(base, part=table.get(f) or "skin") for f in ou.faces(solid)]
    cuts = sorted({x for r in rules if r.enabled and r.selector_type == "station_range" and r.component_id == comp.id
                   for x in r.range if x0 + 1e-6 < x < x1 - 1e-6})
    solid, origins = _split_faces(solid, [_x_plane(x) for x in cuts], origins, replace(base, part="cut"))
    origins = [replace(o, local_centroid=tuple(ou.face_props(f)[0])) for f, o in zip(ou.faces(solid), origins)]
    return [Body(comp.id, comp.id, comp.body_role, "center", solid, origins)]


# ---------------------------------------------------------- lifting surface


def airfoil_wire(up3: np.ndarray, lo3: np.ndarray, sharp_le: bool):
    """Section wire: upper edge (TE -> LE), lower edge (LE -> TE), TE closure when blunt."""
    if sharp_le:
        e_up = ou.edge(ou.interpolate(up3[::-1]))
        e_lo = ou.edge(ou.interpolate(lo3))
    else:
        pts = np.vstack([up3[::-1], lo3[1:]])
        u = ou.chord_params(pts)
        crv = ou.interpolate(pts, u)
        m = len(up3) - 1
        e_up, e_lo = ou.edge(crv, u[0], u[m]), ou.edge(crv, u[m], u[-1])
    edges = [e_up, e_lo]
    if np.linalg.norm(up3[-1] - lo3[-1]) > 1e-7:
        edges.append(ou.segment(lo3[-1], up3[-1]))
    return ou.wire(edges), edges


def _build_lifting(comp: LiftingSurfaceComponent, rules: Sequence[SurfaceZoneRule]) -> List[Body]:
    le, chord, twist, etas = pf.wing_layout(comp)
    wires, edge_sets = [], []
    for i, st in enumerate(comp.stations):
        up, lo, sharp_le = pf.airfoil_surfaces(st.airfoil, 41, comp.te_thickness)
        w, edges = airfoil_wire(pf.section_points(up, le[i], chord[i], twist[i]),
                                pf.section_points(lo, le[i], chord[i], twist[i]), sharp_le)
        wires.append(w)
        edge_sets.append(edges)
    ts = _thru_sections(wires, ruled=comp.spanwise_blend == "ruled")
    solid = _as_solid(ts.Shape(), comp.id)
    base = FaceOrigin(component_id=comp.id, body_role=comp.body_role, body_id=comp.id)
    table = _label_caps(solid, 1, {"cap:root": le[0, 1], "cap:tip": le[-1, 1]})
    for edges in edge_sets:
        _label_faces(solid, edges, ("upper", "lower", "te"), table)
    origins = []
    for f in ou.faces(solid):
        part = table.get(f) or "skin"
        origins.append(replace(base, part=part, surface_side=part if part in ("upper", "lower") else None))

    def y_at(eta):
        return float(np.interp(eta, etas, le[:, 1]))

    def chord_line(frac, e0=0.0, e1=1.0, pad=0.0):
        ee = [e0] + [float(e) for e in etas if e0 < e < e1] + [e1]
        pts = [(float(np.interp(e, etas, le[:, 0] + frac * chord)), y_at(e)) for e in ee]
        if pad:
            (xa, ya), (xb, yb) = pts[0], pts[-1]
            pts = [(xa, ya - pad)] + pts + [(xb, yb + pad)]
        return pts

    # control surfaces: planform region aft of the hinge line, cut out as its own solid
    bodies: List[Body] = []
    moving = [c for c in comp.control_surfaces if c.is_all_moving]
    flaps = [c for c in comp.control_surfaces if not c.is_all_moving]
    if moving:
        origins = [replace(o, control_surface_id=moving[0].id) for o in origins]
    if flaps:
        src = list(zip(ou.faces(solid), origins))
        x_far = float((le[:, 0] + chord).max() + 0.5 * chord.max() + 1.0)
        cutters = []
        for c in flaps:
            hinge = chord_line(c.hinge_chord_fraction, c.eta_start, c.eta_end)
            if c.eta_start <= 1e-6:
                hinge[0] = (hinge[0][0], hinge[0][1] - 0.5)
            if c.eta_end >= 1 - 1e-6:
                hinge[-1] = (hinge[-1][0], hinge[-1][1] + 0.5)
            poly = hinge + [(x_far, hinge[-1][1]), (x_far, hinge[0][1])]
            cutters.append(_prism_z(poly, closed=True))
        cut_o = replace(base, part="hinge_cut")
        op = _boolean("cut", solid, cutters, comp.id)
        main = _as_solid(op.Shape(), comp.id)
        bodies.append(Body(comp.id, comp.id, comp.body_role, "center", main, _transfer(main, src, [op], cut_o)))
        for c, cutter in zip(flaps, cutters):
            op = _boolean("common", solid, [cutter], f"{comp.id}/{c.id}")
            if not ou.solids(op.Shape()):
                raise CompileError(f"control surface {c.id} does not overlap the wing")
            sub = _as_solid(op.Shape(), c.id)
            so = [replace(o, control_surface_id=c.id, body_id=f"{comp.id}:cs:{c.id}")
                  for o in _transfer(sub, src, [op], cut_o)]
            bodies.append(Body(f"{comp.id}:cs:{c.id}", comp.id, comp.body_role, "center", sub, so))
    else:
        bodies.append(Body(comp.id, comp.id, comp.body_role, "center", solid, origins))

    # zone imprints: eta planes and constant-chord walls
    tools = []
    for r in rules:
        if not r.enabled or r.component_id != comp.id:
            continue
        if r.selector_type == "station_range":
            tools += [_y_plane(y_at(e)) for e in r.range if 1e-6 < e < 1 - 1e-6]
        elif r.selector_type == "chord_range":
            tools += [_prism_z(chord_line(f, pad=0.5), closed=False) for f in r.range if 1e-6 < f < 1 - 1e-6]
            if r.eta_range is not None:
                tools += [_y_plane(y_at(e)) for e in r.eta_range if 1e-6 < e < 1 - 1e-6]
    out = []
    for b in bodies:
        shape, origins = _split_faces(b.shape, tools, b.origins, replace(base, part="cut", body_id=b.body_id))
        full = []
        for f, o in zip(ou.faces(shape), origins):
            c, _ = ou.face_props(f)
            eta, cf = pf.wing_local_coords(comp, c)
            full.append(replace(o, local_centroid=tuple(c), eta=eta, chord_frac=cf))
        out.append(Body(b.body_id, comp.id, comp.body_role, "center", shape, full))
    return out


# -------------------------------------------------------------- attachments


def _superellipse_wire(x: float, w: float, h: float, e: float, m: int = 32):
    th = 2 * np.pi * np.arange(m) / m
    s, c = np.sin(th), np.cos(th)
    pts = np.column_stack([np.full(m, x), 0.5 * w * np.sign(s) * np.abs(s) ** (2 / e),
                           0.5 * h * np.sign(c) * np.abs(c) ** (2 / e)])
    return ou.wire([ou.edge(ou.interpolate(pts, ou.chord_params(pts, closed=True), periodic=True))])


def _duct(comp: AttachmentPartComponent, base: FaceOrigin):
    s = comp.shape
    L, W, H, k = s.length, s.width, s.height, s.taper
    outer = _as_solid(_thru_sections([_superellipse_wire(0, W, H, s.exponent),
                                      _superellipse_wire(L, W * k, H * k, s.exponent)], ruled=True).Shape(), comp.id)
    intake = comp.part_type != "nozzle"
    d = s.cavity_depth * L
    xa, xb = (-0.05 * L, d) if intake else (L - d, 1.05 * L)

    def inner(x):
        f = 1 + (k - 1) * min(max(x / L, 0.0), 1.0)
        return _superellipse_wire(x, max(W * f - 2 * s.wall, 0.2 * W * f), max(H * f - 2 * s.wall, 0.2 * H * f), s.exponent)

    cavity = _as_solid(_thru_sections([inner(xa), inner(xb)], ruled=True).Shape(), comp.id)
    op = _boolean("cut", outer, [cavity], comp.id)
    solid = _as_solid(op.Shape(), comp.id)
    floor_x = d if intake else L - d
    role = "engine_face" if intake else "nozzle_exit"
    outer_faces = ou.ShapeDict()
    for f in ou.faces(outer):
        for g in _images(op, f):
            outer_faces.set(g, True)
    origins = []
    for f in ou.faces(solid):
        c, _ = ou.face_props(f)
        _, nrm = ou.face_point_normal(f)
        if f in outer_faces:
            origins.append(replace(base, part="outer"))
        elif abs(c[0] - floor_x) < 1e-6 and abs(abs(nrm[0]) - 1) < 1e-6:
            origins.append(replace(base, part=f"interface:{role}", interface=role))
        else:
            origins.append(replace(base, part="cavity"))
    return solid, origins


def _primitive(comp: AttachmentPartComponent, base: FaceOrigin):
    s = comp.shape
    L, W, H = s.length, s.width, s.height
    if s.primitive == "duct":
        return _duct(comp, base)
    if s.primitive == "box":
        solid = BRepPrimAPI_MakeBox(gp_Pnt(0, -W / 2, -H / 2), L, W, H).Solid()
    elif s.primitive == "cylinder":
        solid = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), W / 2, L).Solid()
    elif s.primitive == "blade":
        k = s.taper
        mk = BRepBuilderAPI_MakePolygon()
        for x, z in ((0, 0), (L, 0), (L * (0.5 + 0.5 * k) if k < 1 else L, H), (L * 0.5 * (1 - min(k, 1.0)), H)):
            mk.Add(gp_Pnt(x, -W / 2, z))
        mk.Close()
        solid = TopoDS.Solid_s(BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(mk.Wire(), True).Face(), gp_Vec(0, W, 0)).Shape())
    else:  # gear: strut down local -Z, wheel at its foot
        r = L / 2
        strut = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, -1)), max(W / 6, 0.01), max(H - r, 0.05)).Solid()
        wheel = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -W / 2, -max(H - r, 0.05)), gp_Dir(0, 1, 0)), r, W).Solid()
        solid = _as_solid(_boolean("fuse", strut, [wheel], comp.id).Shape(), comp.id)
    if ou.volume(solid) < 0:
        solid = TopoDS.Solid_s(solid.Reversed())
    return solid, [replace(base, part=s.primitive) for _ in ou.faces(solid)]


_UNIT = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}


def _propulsion(comp: AttachmentPartComponent, base: FaceOrigin, assets: Optional[Path]):
    p = comp.propulsion
    lo, hi = np.asarray(p.bbox_min), np.asarray(p.bbox_max)
    roles = {i.role: i for i in p.interfaces}
    if p.mode == "full":
        if assets is None:
            raise CompileError(f"{comp.id}: no asset folder to read the propulsion STEP from")
        from cem_shape_opt.cad_io import read_shape

        path = Path(assets) / p.asset_id / p.step_file
        shape = read_shape(str(path))  # OCP reader: file units -> mm
        shape = ou.scaled(shape, 1e-3)
        parts = [shape]
        origins = [replace(base, part="imported", source_part=p.step_file) for _ in ou.faces(shape)]
        for it in p.interfaces:
            from OCP.gp import gp_Circ

            ax = gp_Ax2(gp_Pnt(*it.center), gp_Dir(*it.normal))
            disk = BRepBuilderAPI_MakeFace(ou.wire([ou.BRepBuilderAPI_MakeEdge(gp_Circ(ax, it.radius)).Edge()]), True).Face()
            parts.append(disk)
            origins.append(replace(base, part=f"interface:{it.role}", interface=it.role))
        return ou.compound(parts), origins, False
    # envelope: closed cylinder around the engine; its end caps are the two interfaces
    cy, cz = 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])
    r = 0.5 * max(hi[1] - lo[1], hi[2] - lo[2])
    x0 = roles["engine_face"].center[0] if "engine_face" in roles else lo[0]
    x1 = roles["nozzle_exit"].center[0] if "nozzle_exit" in roles else hi[0]
    if x1 - x0 < 1e-6:
        raise CompileError(f"{comp.id}: propulsion interfaces are not ordered along x")
    solid = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x0, cy, cz), gp_Dir(1, 0, 0)), r, x1 - x0).Solid()
    origins = []
    for f in ou.faces(solid):
        c, _ = ou.face_props(f)
        _, nrm = ou.face_point_normal(f)
        if abs(abs(nrm[0]) - 1) < 1e-6 and abs(c[0] - x0) < 1e-6:
            origins.append(replace(base, part="interface:engine_face", interface="engine_face"))
        elif abs(abs(nrm[0]) - 1) < 1e-6 and abs(c[0] - x1) < 1e-6:
            origins.append(replace(base, part="interface:nozzle_exit", interface="nozzle_exit"))
        else:
            origins.append(replace(base, part="envelope", source_part="envelope"))
    return solid, origins, True


def implicit_sockets(comp) -> Dict[str, np.ndarray]:
    """Built-in socket positions (component frame) every component offers."""
    out = {"origin": np.zeros(3)}
    if isinstance(comp, FuselageComponent):
        n = comp.n_vertices_per_ring
        for i, st in enumerate(comp.stations):
            pts, _ = pf.station_loop(st, n, comp.symmetry_y)
            c = pts.mean(axis=0)
            named = {"center": (c[0], c[1]), "top": pts[0], "starboard": pts[n // 4], "bottom": pts[n // 2],
                     "port": pts[3 * n // 4]}
            for k, (y, z) in named.items():
                out[f"station:{st.station_id}:{k}"] = np.array([st.x, y, z])
            if i == 0:
                out["nose"] = np.array([st.x, c[0], c[1]])
            if i == len(comp.stations) - 1:
                out["tail"] = np.array([st.x, c[0], c[1]])
    elif isinstance(comp, LiftingSurfaceComponent):
        le, chord, _, _ = pf.wing_layout(comp)
        for tag, i in (("root", 0), ("tip", len(le) - 1)):
            out[f"{tag}_le"] = le[i]
            out[f"{tag}_qc"] = le[i] + (0.25 * chord[i], 0, 0)
            out[f"{tag}_te"] = le[i] + (chord[i], 0, 0)
    elif isinstance(comp, AttachmentPartComponent):
        out["aft"] = np.array([comp.shape.length, 0.0, 0.0])
        if comp.propulsion:
            for it in comp.propulsion.interfaces:
                out[it.role] = np.asarray(it.center, dtype=float)
    return out


def socket_matrix(comp, name: Optional[str]) -> np.ndarray:
    if not name:
        return np.eye(4)
    for s in comp.sockets:
        if s.name == name:
            return pf.transform_matrix(s.transform)
    imp = implicit_sockets(comp)
    if name not in imp:
        raise CompileError(f"{comp.id}: no socket named {name!r}")
    M = np.eye(4)
    M[:3, 3] = imp[name]
    return M


def _own_matrix(comp) -> np.ndarray:
    if isinstance(comp, FuselageComponent):
        return pf.transform_matrix(comp.transform)
    if isinstance(comp, LiftingSurfaceComponent):
        return pf.transform_matrix(comp.root_transform)
    return pf.transform_matrix(comp.transform)


# ---------------------------------------------------------------- keep-ins


def keep_in_shape(k: KeepInVolume, assets: Optional[Path] = None):
    if k.shape == "box":
        lx, ly, lz = k.size
        s = BRepPrimAPI_MakeBox(gp_Pnt(-lx / 2, -ly / 2, -lz / 2), lx, ly, lz).Solid()
    elif k.shape == "cylinder":
        s = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-k.length / 2, 0, 0), gp_Dir(1, 0, 0)), k.radius, k.length).Solid()
    else:
        if assets is None or not k.asset_id:
            raise CompileError(f"{k.id}: imported keep-in has no asset")
        from cem_shape_opt.cad_io import read_shape

        files = sorted((Path(assets) / k.asset_id).glob("*.st*p"))
        if not files:
            raise CompileError(f"{k.id}: asset {k.asset_id} has no STEP file")
        s = ou.scaled(read_shape(str(files[0])), 1e-3)
    return ou.moved(s, pf.transform_matrix(k.transform))


def _contains(solid, p) -> bool:
    c = BRepClass3d_SolidClassifier(solid, gp_Pnt(*map(float, p)), 1e-7)
    return c.State() in (TopAbs_IN, TopAbs_ON)


def check_keep_ins(ir: AircraftDesignIR, bodies: List[Body], assets: Optional[Path] = None) -> List[KeepInResult]:
    results, shapes = [], {}
    for k in ir.keep_ins:
        if not k.visible:
            continue
        cands = [b for b in bodies if b.closed and (k.container_id is None or b.component_id == k.container_id)]
        ck = _key("keep", k.model_dump(exclude={"name", "xray"}), [b.key for b in cands])
        if ck in _KEEP_CACHE:
            res = replace(_KEEP_CACHE[ck], name=k.name, overlaps_with=[])
            if res.status == "overlaps":
                res.status, res.message = "ok", ""
            results.append(res)
            shapes[k.id] = res.shape
            continue
        res = KeepInResult(id=k.id, name=k.name, status="ok")
        results.append(res)
        try:
            shp = keep_in_shape(k, assets)
            shapes[k.id] = res.shape = shp
            vol = abs(ou.volume(shp))
            lo, hi = ou.bbox(shp)
            centre = 0.5 * (lo + hi)
            if k.container_id is not None and not cands:
                res.status, res.message = "error", f"container {k.container_id} has no solid"
                continue
            host = next((b for b in cands if _contains(b.shape, centre)), None)
            if host is None:
                best = min(cands, key=lambda b: ou.distance(shp, b.shape)[0], default=None)
                res.status, res.message = "outside", "the centre of the volume is outside every candidate body"
                res.protrusion_volume, res.protrusion_fraction = vol, 1.0
                res.region_min, res.region_max = lo.tolist(), hi.tolist()
                res.region_shape = shp
                res.container_id = best.component_id if best else None
                continue
            res.container_id = host.component_id
            shell = ou.compound(ou.faces(host.shape))
            d, pa, pb = ou.distance(shp, shell)
            if d > 1e-7:  # the two skins do not touch and the centre is inside: fully contained
                out, v_out = None, 0.0
            else:
                out = _boolean("cut", shp, [host.shape], k.id).Shape()
                v_out = sum(abs(ou.volume(s)) for s in ou.solids(out))
            if v_out > 1e-9 * max(vol, 1e-12) and v_out > 1e-12:
                res.status = "protrudes"
                res.protrusion_volume, res.protrusion_fraction = v_out, v_out / vol
                rlo, rhi = ou.bbox(out, tight=True)
                res.region_min, res.region_max, res.region_shape = rlo.tolist(), rhi.tolist(), out
                res.clearance = 0.0
                res.message = f"{100 * v_out / vol:.1f}% of the volume is outside {host.component_id}"
            else:
                res.clearance = d
                res.closest_points = [pa.tolist(), pb.tolist()] if pa is not None else None
                if d < k.min_clearance:
                    res.status = "clearance"
                    res.message = f"clearance {d * 1000:.1f} mm is below the {k.min_clearance * 1000:.1f} mm minimum"
        except Exception as exc:  # a failed check must not take the whole compile down
            res.status, res.message = "error", str(exc)
        _cached(ck, lambda res=res: replace(res), _KEEP_CACHE, 256)
    ids = [i for i, s in shapes.items() if s is not None]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            la, ha = ou.bbox(shapes[a])
            lb, hb = ou.bbox(shapes[b])
            if np.any(la > hb) or np.any(lb > ha):
                continue
            try:
                common = _boolean("common", shapes[a], [shapes[b]], a).Shape()
                if sum(abs(ou.volume(s)) for s in ou.solids(common)) > 1e-12:
                    for x, y in ((a, b), (b, a)):
                        r = next(r for r in results if r.id == x)
                        r.overlaps_with.append(y)
                        if r.status == "ok":
                            r.status, r.message = "overlaps", f"overlaps keep-in {y}"
            except CompileError:
                pass
    return results


# ------------------------------------------------------------------ driver

_CACHE: "OrderedDict[str, List[Body]]" = OrderedDict()
_CACHE_MAX = 64


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def _cached(key: str, build, cache=None, limit=_CACHE_MAX):
    cache = _CACHE if cache is None else cache
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    val = build()
    cache[key] = val
    while len(cache) > limit:
        cache.popitem(last=False)
    return val


_KEEP_CACHE: "OrderedDict[str, KeepInResult]" = OrderedDict()


def _place(bodies: List[Body], M: np.ndarray, mirror: bool, split_sides: bool, key: str) -> List[Body]:
    """World placement of locally built bodies, plus the y-mirrored twins."""
    return _cached(_key("placed", key, M.round(12).tolist(), mirror, split_sides),
                   lambda: _place_now(bodies, M, mirror, split_sides, key), _PLACED, 256)


_PLACED: "OrderedDict[str, List[Body]]" = OrderedDict()


def _place_now(bodies, M, mirror, split_sides, key) -> List[Body]:
    out = []
    key = _key(key, M.round(12).tolist())
    for b in bodies:
        shape = ou.moved(b.shape, M)
        side = "starboard" if split_sides else "center"
        out.append(Body(b.body_id, b.component_id, b.body_role, side, shape,
                        [replace(o, side=side) for o in b.origins], b.closed, _key(key, b.body_id)))
    if mirror:
        for b in list(out):
            ms, builder = ou.mirrored_y(b.shape)
            table = ou.ShapeDict()
            for f, o in zip(ou.faces(b.shape), b.origins):
                table.set(builder.ModifiedShape(f), o)
            bid = f"{b.body_id}:port"
            mo = [replace(table.get(f), side="port", body_id=bid) for f in ou.faces(ms)]
            out.append(Body(bid, b.component_id, b.body_role, "port", ms, mo, b.closed, _key(key, bid)))
    return out


def compile_ir(ir: AircraftDesignIR, assets: Optional[Path] = None, check_keep_in: bool = True) -> CompiledAircraft:
    """Build every component. A component that fails is reported in ``errors`` and left
    out; the rest of the aircraft still compiles."""
    t0 = time.perf_counter()
    timings, errors = {}, []
    world: Dict[str, np.ndarray] = {}
    placed: Dict[str, List[Body]] = {}
    by_id = {c.id: c for c in ir.components}
    rules_for = lambda cid: [r.model_dump() for r in ir.zone_rules  # noqa: E731
                             if r.enabled and r.component_id == cid and r.selector_type in ("station_range", "chord_range")]

    def world_of(c) -> np.ndarray:
        if c.id in world:
            return world[c.id]
        M = _own_matrix(c)
        if isinstance(c, AttachmentPartComponent) and c.parent_id:
            parent = by_id[c.parent_id]
            M = world_of(parent) @ socket_matrix(parent, c.socket_name) @ M
        world[c.id] = M
        return M

    order = [c for c in ir.components if not isinstance(c, AttachmentPartComponent)]
    pending = [c for c in ir.components if isinstance(c, AttachmentPartComponent)]
    while pending:  # parents before children
        ready = [c for c in pending if c.parent_id is None or c.parent_id in {o.id for o in order}]
        if not ready:
            ready = pending[:]
        order += ready
        pending = [c for c in pending if c not in ready]

    for c in order:
        if not c.visible:
            continue
        tc = time.perf_counter()
        try:
            rules = [r for r in ir.zone_rules if r.component_id == c.id]
            if isinstance(c, FuselageComponent):
                k = _key("f", c.model_dump(exclude={"transform", "name", "sockets"}), rules_for(c.id))
                local = _cached(k, lambda: _build_fuselage(c, rules))
                placed[c.id] = _place(local, world_of(c), False, False, k)
            elif isinstance(c, LiftingSurfaceComponent):
                k = _key("w", c.model_dump(exclude={"root_transform", "name", "sockets"}), rules_for(c.id))
                local = _cached(k, lambda: _build_lifting(c, rules))
                placed[c.id] = _place(local, world_of(c), c.symmetry_y, c.symmetry_y, k)
            else:
                base = FaceOrigin(component_id=c.id, body_role=_attachment_role(c, by_id), body_id=c.id)

                def build(c=c, base=base):
                    if c.part_type == "propulsion":
                        shape, origins, closed = _propulsion(c, base, assets)
                    else:
                        shape, origins = _primitive(c, base)
                        closed = True
                    origins = [replace(o, local_centroid=tuple(ou.face_props(f)[0]))
                               for f, o in zip(ou.faces(shape), origins)]
                    return [Body(c.id, c.id, base.body_role, "center", shape, origins, closed)]

                k = _key("a", c.model_dump(include={"part_type", "shape", "propulsion", "id"}), base.body_role)
                local = _cached(k, build)
                M = world_of(c)
                if c.snap_to_parent_surface and c.parent_id and placed.get(c.parent_id):
                    o = M[:3, 3]
                    parent_shape = ou.compound([b.shape for b in placed[c.parent_id] if b.side != "port"])
                    d, _, pb = ou.distance(ou.vertex(o), parent_shape)
                    if pb is not None:
                        M = M.copy()
                        M[:3, 3] = pb
                        world[c.id] = M
                placed[c.id] = _place(local, M, c.mirror_pair, c.mirror_pair, k)
        except Exception as exc:
            errors.append({"component_id": c.id, "message": str(exc) or exc.__class__.__name__})
        timings[c.id] = time.perf_counter() - tc

    bodies = [b for c in ir.components for b in placed.get(c.id, [])]
    shape = ou.compound([b.shape for b in bodies])
    origins = [o for b in bodies for o in b.origins]
    tk = time.perf_counter()
    keep = check_keep_ins(ir, bodies, assets) if check_keep_in else []
    timings["keep_ins"] = time.perf_counter() - tk
    timings["total"] = time.perf_counter() - t0
    return CompiledAircraft(ir, bodies, shape, origins, keep, world, errors, timings)


def _attachment_role(c: AttachmentPartComponent, by_id) -> str:
    """Body role an attachment reports to the solvers."""
    if c.part_type in ("intake", "nozzle", "propulsion"):
        return "nacelle"
    if c.part_type == "antenna":
        return "pod"
    p = c
    while isinstance(p, AttachmentPartComponent) and p.parent_id:
        p = by_id[p.parent_id]
    return getattr(p, "body_role", "pod") if p is not c else "pod"


def union_bodies(compiled: CompiledAircraft) -> CompiledAircraft:
    """Fuse every closed body into one solid (general fuse with history). Origins follow
    the faces through the boolean, so zone rules still resolve on the fused skin."""
    closed = [b for b in compiled.bodies if b.closed]
    rest = [b for b in compiled.bodies if not b.closed]
    if len(closed) < 2:
        return compiled
    src = [(f, o) for b in closed for f, o in zip(ou.faces(b.shape), b.origins)]
    op = _boolean("fuse", closed[0].shape, [b.shape for b in closed[1:]], "union")
    fused = op.Shape()
    origins = _transfer(fused, src, [op], closed[0].origins[0])
    body = Body("union", closed[0].component_id, closed[0].body_role, "center", fused, origins)
    bodies = [body] + rest
    return CompiledAircraft(compiled.ir, bodies, ou.compound([b.shape for b in bodies]),
                            [o for b in bodies for o in b.origins], compiled.keep_ins, compiled.world,
                            compiled.errors, compiled.timings)


def is_closed_solid(shape) -> bool:
    """Valid and without free edges (every edge shared by exactly two faces)."""
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopAbs import TopAbs_FACE
    from OCP.BRep import BRep_Tool

    if not BRepCheck_Analyzer(shape).IsValid():
        return False
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge_s(m.FindKey(i))
        if BRep_Tool.Degenerated_s(e):
            continue
        if m.FindFromIndex(i).Extent() != 2:
            return False
    return True
