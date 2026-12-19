"""Parametric 3D NURBS CAD generator (OpenCascade through cadquery / OCP).

Builds the multi-stage B-Rep assembly of a sized engine:

* blades lofted with ``BRepOffsetAPI_ThruSections`` through cambered NACA or
  double-circular-arc sections at the five spanwise stations, each twisted to
  the local free-vortex metal angles, then trimmed to the annulus;
* adaptive (third-stream) fan rotors with a tip-shroud ring;
* blisks: the blade array fused onto a turned hub disk, with root fillets from
  ``BRepFilletAPI_MakeFillet``;
* the concentric flowpath: intake lip, core casing, second bypass duct,
  third-stream shroud, VABI splitter ring, combustor liner, nozzle, centrebody;
* exports: instanced STEP assembly, a flat multi-body STEP written with
  ``STEPControl_Writer`` whose solids carry the part labels (for the CEM
  importer), GLB, single STL and one STL per part.

Model units are millimetres, x is the engine axis. Every part is a closed,
valid solid. Blade shapes follow the throughflow angles; they are a sound
starting geometry for packaging, RCS and tooling studies, not final aerofoils.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPConstruct import STEPConstruct
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TCollection import TCollection_HAsciiString
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopTools import TopTools_ListOfShape

from .airfoils import sections as airfoil_sections

MM = 1000.0
BLEND = 0.25                # weight of a neighbouring station's family where families change along the span
SPLIT = 4          # edges per aerofoil loop (tangent continuous); fillets need more than one
EDGE_R = 0.20      # edge radius / maximum thickness
FILLET_K = (0.30, 0.20, 0.12, 0.08, 0.05, 0.03)    # root fillet radius / maximum blade thickness, tried in order
ROW_COLORS = {"fan": "#3d6fa5", "hpc": "#5a9bd4", "hpt": "#d9622b", "lpt": "#e0a030"}


@dataclass
class Part:
    name: str
    group: str
    shape: cq.Shape
    color: str
    material: str = ""
    spool: str | None = None
    count: int = 1                 # instances around the axis
    meta: dict = field(default_factory=dict)

    def locations(self) -> list[cq.Location]:
        return [cq.Location(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 360.0 * i / self.count)
                for i in range(self.count)]


def _v(x, r):
    return cq.Vector(x * MM, r * MM, 0.0)


def _revolve(outer, inner=None) -> cq.Solid:
    """Revolve the region between two (x, r) contours about the x axis."""
    edges = [cq.Edge.makeSpline([_v(*q) for q in outer])]
    (xa, ra), (xb, rb) = outer[0], outer[-1]
    if inner is None:
        if rb > 1e-9:
            edges.append(cq.Edge.makeLine(_v(xb, rb), _v(xb, 0)))
        edges.append(cq.Edge.makeLine(_v(xb, 0), _v(xa, 0)))
        if ra > 1e-9:
            edges.append(cq.Edge.makeLine(_v(xa, 0), _v(xa, ra)))
    else:
        edges.append(cq.Edge.makeLine(_v(xb, rb), _v(*inner[-1])))
        edges.append(cq.Edge.makeSpline([_v(*q) for q in inner[::-1]]))
        edges.append(cq.Edge.makeLine(_v(*inner[0]), _v(xa, ra)))
    wire = cq.Wire.assembleEdges(edges)
    return cq.Solid.revolve(wire, [], 360.0, cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))


def _revolve_loop(pts, kind) -> cq.Solid:
    """Revolve a closed (x, r) loop: one spline closed by a line, or a polygon."""
    v = [_v(*q) for q in pts]
    if kind == "polygon":
        wire = cq.Wire.makePolygon(v, close=True)
    else:
        wire = cq.Wire.assembleEdges([cq.Edge.makeSpline(v), cq.Edge.makeLine(v[-1], v[0])])
    return cq.Solid.revolve(wire, [], 360.0, cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))


AIRFOILS = ("auto",) + airfoil_sections.FAMILIES + ("naca",)     # "naca" = the four-digit form


def _section_points(family, params, chord, stagger, camber, tc, n, le_radius_min):
    """Section points [mm] about the centroid, turned by the stagger, and the curve parameters."""
    pts, par = airfoil_sections.loop(family, camber, tc, params, n, edge_ratio=EDGE_R,
                                     le_radius_min=le_radius_min)
    x2, y2 = np.roll(pts[:, 0], -1), np.roll(pts[:, 1], -1)
    cr = pts[:, 0] * y2 - x2 * pts[:, 1]
    area = 0.5 * cr.sum()
    cen = np.array([((pts[:, 0] + x2) * cr).sum(), ((pts[:, 1] + y2) * cr).sum()]) / (6 * area)
    pts = (pts - cen) * chord
    c, sn = math.cos(math.radians(stagger)), math.sin(math.radians(stagger))
    return np.c_[c * pts[:, 0] - sn * pts[:, 1], sn * pts[:, 0] + c * pts[:, 1]], par


def _section(chord, stagger, camber, tc, z, x_mid, n=21, family="dca", params=None,
             le_radius_min=0.0, mix=None) -> cq.Wire:
    """Closed aerofoil wire in the plane z = const (x axial, y tangential).

    The section comes from ``propulsion_core.airfoils.sections``: one closed
    smooth curve with round edges, so the lofted blade has a single smooth
    side surface and its root takes a fillet. It is stacked on its centroid
    at (x_mid, 0) and turned by the stagger angle. ``mix`` is a list of
    (family, params, weight) blended into the section."""
    family = "naca4" if family == "naca" else family
    if family not in airfoil_sections.FAMILIES:
        raise ValueError(f"airfoil family must be one of {AIRFOILS}")
    xy, par = _section_points(family, params, chord, stagger, camber, tc, n, le_radius_min)
    if mix:
        # blend with the neighbouring stations' families; all loops share one
        # point layout, and each keeps the metal inlet angle of this station
        le = stagger + airfoil_sections.edge_angles(family, camber, params)[0]
        w0 = 1.0 - sum(w for _, _, w in mix)
        xy = w0 * xy
        for fam, prm, w in mix:
            stag = le - airfoil_sections.edge_angles(fam, camber, prm)[0]
            xy = xy + w * _section_points(fam, prm, chord, stag, camber, tc, n, le_radius_min)[0]
    x, y = xy[:, 0] + x_mid, xy[:, 1]
    vec = [cq.Vector(float(a), float(b), float(z)) for a, b in zip(x, y)]
    edge = cq.Edge.makeSpline(vec, periodic=True, parameters=par.tolist())
    if SPLIT < 2:
        return cq.Wire.assembleEdges([edge])
    curve = BRep_Tool.Curve_s(edge.wrapped, 0.0, 1.0)
    # cuts at the edges and at mid-chord of each surface; a root loop of four
    # tangent edges is what the fillet builder closes reliably
    cuts = 0.25 + np.linspace(0.0, 1.0, SPLIT + 1)
    return cq.Wire.assembleEdges([cq.Edge(BRepBuilderAPI_MakeEdge(curve, float(u0), float(u1)).Edge())
                                  for u0, u1 in zip(cuts[:-1], cuts[1:])])


def row_sections(row: dict, family: str = "auto") -> list[dict]:
    """Section recipe at each span station: (r [mm], family, params, tc, camber, stagger).

    With ``auto`` the auto-designer's choice is used; a family name forces that
    family at every station and keeps the metal inlet angle."""
    from .airfoils.design import fallback_sections
    family = "naca4" if family == "naca" else family
    if "sections" in row:
        secs = row["sections"]
    else:
        secs = fallback_sections(row, "dca" if family == "auto" else family)
    out = []
    for s in secs:
        fam, prm, stag = s["family"], s.get("params") or {}, s["stagger"]
        if family not in ("auto", fam):
            le_old = airfoil_sections.edge_angles(fam, s["camber"], prm)[0]
            fam, prm = family, {}
            stag = stag + le_old - airfoil_sections.edge_angles(fam, s["camber"])[0]
        out.append(dict(r=s["r"] * MM, family=fam, params=prm, tc=s["tc"], camber=s["camber"],
                        stagger=max(-72.0, min(72.0, stag)), mix=[]))
    # where the family changes along the span the stations either side are
    # blended (weights 1/4, 1/2, 1/4): the surface then changes shape over the
    # span as a real blade does, and the loft stays free of ripples
    for i, o in enumerate(out):
        for j in (i - 1, i + 1):
            if 0 <= j < len(out) and out[j]["family"] != o["family"]:
                o["mix"].append((out[j]["family"], out[j]["params"], BLEND))
    return out


def _ring(xa, xb, ra0, rb0, ra1, rb1) -> cq.Solid:
    """Conical ring: inner radius ra0 -> rb0 and outer radius ra1 -> rb1 over xa -> xb."""
    quad = [cq.Vector(xa, ra0, 0), cq.Vector(xb, rb0, 0), cq.Vector(xb, rb1, 0), cq.Vector(xa, ra1, 0)]
    return cq.Solid.revolve(cq.Wire.makePolygon(quad, close=True), [], 360.0,
                            cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))


def _shroud_dims(row):
    """Tip-shroud ring of an adaptive fan rotor: (clearance, thickness) in mm."""
    h = 0.5 * (row["r_tip"][0] + row["r_tip"][1] - row["r_hub"][0] - row["r_hub"][1]) * MM
    return 0.012 * h, max(2.0, 0.03 * h)


def _blade(row: dict, family: str = "auto") -> cq.Shape:
    """One blade: ThruSections loft through the five span stations, trimmed to the annulus."""
    rh = [r * MM for r in row["r_hub"]]
    rt = [r * MM for r in row["r_tip"]]
    x0, cax = row["x0"] * MM, row["cax"] * MM
    h = 0.5 * (rt[0] + rt[1] - rh[0] - rh[1])
    rm = 0.25 * (rt[0] + rt[1] + rh[0] + rh[1])
    # the span stations of the throughflow; the end ones are pushed past hub and
    # tip so the loft covers the whole annulus before it is trimmed to the walls
    secs = row_sections(row, family)
    z = np.array([q["r"] for q in secs])
    # (by a fraction of the span: a long overhang on a short blade makes the loft
    # overshoot where the section family changes, and the trim then fails)
    z[0], z[-1] = max(min(rh) - 0.12 * h - 1.0, 0.5 * min(rh)), max(rt) + 0.12 * h + 1.0
    loft = BRepOffsetAPI_ThruSections(True, False, 1e-4)       # solid, smooth (not ruled)
    loft.CheckCompatibility(False)
    for zz, q in zip(z, secs):
        chord = cax / max(math.cos(math.radians(q["stagger"])), 0.4)
        loft.AddWire(_section(chord, q["stagger"], q["camber"], q["tc"], zz, x0 + 0.5 * cax,
                              family=q["family"], params=q["params"], mix=q["mix"],
                              # a blisk root needs a leading edge the fillet can roll around
                              le_radius_min=EDGE_R * q["tc"] if row.get("blisk") else 0.0).wrapped)
    loft.Build()
    if not loft.IsDone():
        raise RuntimeError(f"blade loft failed for {row['name']}")
    solid = cq.Shape.cast(loft.Shape())
    # trim: rotors keep a tip gap, stators and shrouded rotors run into their ring
    e = 0.03 * h
    if row.get("shroud"):
        clr, t_ring = _shroud_dims(row)
        tip = -(clr + 0.5 * t_ring)
    else:
        tip = -0.012 * h if row["kind"] == "rotor" else 0.5 * e
    xa, xb = x0 - 0.6 * cax, x0 + 1.6 * cax
    sl_h, sl_t = (rh[1] - rh[0]) / cax, (rt[1] - rt[0]) / cax
    ring = _ring(xa, xb, rh[0] + sl_h * (xa - x0) - e, rh[0] + sl_h * (xb - x0) - e,
                 rt[0] + sl_t * (xa - x0) + tip, rt[0] + sl_t * (xb - x0) + tip)
    solids = solid.intersect(ring).Solids()
    if len(solids) != 1:
        raise RuntimeError(f"blade trim failed for {row['name']}")
    return solids[0]


def _shroud_ring(row) -> cq.Solid:
    rt = [r * MM for r in row["r_tip"]]
    x0, cax = row["x0"] * MM, row["cax"] * MM
    clr, t = _shroud_dims(row)
    sl = (rt[1] - rt[0]) / cax
    xa, xb = x0 - 0.05 * cax, x0 + 1.05 * cax
    ra, rb = rt[0] + sl * (xa - x0) - clr, rt[0] + sl * (xb - x0) - clr
    return _ring(xa, xb, ra - t, rb - t, ra, rb)


ROW_MATERIAL = {"fan": "Ti-6Al-4V", "hpc": "Ti-6Al-4V / Inconel 718", "hpt": "CMSX-4",
                "lpt": "Inconel 718"}


def part_name(row: dict) -> str:
    """Label of a blade row in the exports."""
    n = row["name"]
    if n.startswith("adaptive_fan_rotor_"):
        return n.replace("adaptive_fan_rotor_", "adaptive_fan_")        # adaptive_fan_1
    if row.get("blisk"):
        return n.replace("_rotor_", "_blisk_")                          # fan_blisk_1
    return n.replace("_stator_", "_vane_ring_")                         # hpc_vane_ring_3


def build_parts(geom: dict, blades: str = "all", airfoil: str = "auto",
                fillets: bool = True) -> list[Part]:
    """blades: "all", "none", or "faces" (first fan stage and last turbine
    stage only: the rows seen through the inlet and the nozzle). Blisks and
    shroud rings are built in every mode. airfoil: "auto" (family chosen per
    span station by ``airfoils.design``) or one family for every blade:
    naca65, cda, dca, mca, turbine, naca4.""" 
    if blades not in ("all", "none", "faces"):
        raise ValueError("blades must be all, none or faces")
    if airfoil not in AIRFOILS:
        raise ValueError(f"airfoil must be one of {AIRFOILS}")
    parts = []
    for b in geom["bodies"]:
        shape = _revolve_loop(b["loop"], b["loop_kind"]) if b.get("loop") else _revolve(b["outer"], b["inner"])
        parts.append(Part(b["name"], b["group"], shape, b["color"], b["material"], b["spool"],
                          meta=dict(kind="body", **(b.get("meta") or {}))))
    hubs = [p for p in parts if p.name in ("spinner_fan_hub", "core_centerbody")]
    rows = geom["rows"]
    special = []
    for r in rows:
        if r.get("blisk"):
            special.append(_blisk(r, hubs, airfoil, fillets))
        elif r.get("shroud"):
            special.append(Part(part_name(r) + "_shroud", "fan", _shroud_ring(r), ROW_COLORS["fan"],
                                ROW_MATERIAL["fan"], r["spool"], 1,
                                dict(kind="tip_shroud", stage=r["stage"])))
    rows = [q for q in rows if not q.get("blisk")]
    if blades == "none":
        rows = []
    elif blades == "faces":
        last = max(r["stage"] for r in rows if r["component"] == "lpt")
        rows = [r for r in rows if (r["component"] == "fan" and r["stage"] == 1)
                or (r["component"] == "lpt" and r["stage"] == last)]
    for r in rows:
        kind = "rotor" if r["kind"] == "rotor" else "vane_ring"
        parts.append(Part(part_name(r), r["component"], _blade(r, airfoil), ROW_COLORS[r["component"]],
                          ROW_MATERIAL[r["component"]], r["spool"], r["count"],
                          dict(kind=kind, stage=r["stage"], airfoil=airfoil, chord_mm=r["chord"] * MM,
                               families=[q["family"] for q in row_sections(r, airfoil)],
                               stagger_deg=r["stagger"], camber_deg=r["camber"],
                               tip_shroud=bool(r.get("shroud")))))
    return parts + special


def _root_edges(solid, row, xa, xb):
    """Edges where blades meet the disk rim (on the rim cone, between its end faces)."""
    x0, cax = row["x0"] * MM, row["cax"] * MM
    sl = (row["r_hub"][1] - row["r_hub"][0]) * MM / cax
    out = []
    exp = TopExp_Explorer(solid.wrapped, TopAbs_EDGE)
    seen = []
    while exp.More():
        e = TopoDS.Edge_s(exp.Current())
        exp.Next()
        if any(e.IsSame(q) for q in seen):
            continue
        seen.append(e)
        c = BRepAdaptor_Curve(e)
        ok, xs = True, []
        for t in np.linspace(c.FirstParameter(), c.LastParameter(), 7):
            pnt = c.Value(float(t))
            r = math.hypot(pnt.Y(), pnt.Z())
            xs.append(pnt.X())
            if abs(r - (row["r_hub"][0] * MM + sl * (pnt.X() - x0))) > 0.02:
                ok = False
                break
        if ok and max(xs) - min(xs) > 1e-3 and min(xs) > xa + 1e-3 and max(xs) < xb - 1e-3:
            out.append(e)
    return out


def _fillet(solid, edges, radius):
    """Constant-radius fillet on the edges; None when OpenCascade cannot close it."""
    if not edges:
        return None
    try:
        mk = BRepFilletAPI_MakeFillet(solid.wrapped)
        for e in edges:
            mk.Add(radius, e)
        mk.Build()
        if not mk.IsDone():
            return None
        out = cq.Shape.cast(mk.Shape())
        if len(out.Solids()) == 1 and BRepCheck_Analyzer(out.wrapped).IsValid():
            return out.Solids()[0]
    except Exception:           # StdFail_NotDone and friends
        pass
    return None


def _blisk(row: dict, hubs: list[Part], airfoil: str = "auto", fillets: bool = True) -> Part:
    """Monolithic bladed disk: a turned disk taken out of the hub, the radial
    blade array fused onto it (plus the tip-shroud ring of an adaptive fan
    stage), and stress-relief fillets at the blade roots."""
    x0, cax = row["x0"] * MM, row["cax"] * MM
    rh, rt = min(row["r_hub"]) * MM, max(row["r_tip"]) * MM
    xa, xb = x0 - 0.12 * cax, x0 + 1.12 * cax
    quad = [cq.Vector(xa, 0.62 * rh, 0), cq.Vector(xb, 0.62 * rh, 0),
            cq.Vector(xb, 1.5 * rt, 0), cq.Vector(xa, 1.5 * rt, 0)]
    slab = cq.Solid.revolve(cq.Wire.makePolygon(quad, close=True), [], 360.0,
                            cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))
    mid = x0 + 0.5 * cax
    hub = next(h for h in hubs if h.shape.BoundingBox().xmin <= mid <= h.shape.BoundingBox().xmax)
    rest = hub.shape.cut(slab).Solids()
    if not rest:
        raise RuntimeError(f"blisk disk split failed for {row['name']}")
    hub.shape = rest[0] if len(rest) == 1 else cq.Compound.makeCompound(rest)
    # the disk rim is a cone through the hub radii at the slab faces: flush with
    # the hub there, and cheap to intersect with the blade surfaces
    sl = (row["r_hub"][1] - row["r_hub"][0]) * MM / cax
    ra, rb = row["r_hub"][0] * MM + sl * (xa - x0), row["r_hub"][0] * MM + sl * (xb - x0)
    ring = [cq.Vector(xa, 0.62 * rh, 0), cq.Vector(xb, 0.62 * rh, 0),
            cq.Vector(xb, rb, 0), cq.Vector(xa, ra, 0)]
    disk = cq.Solid.revolve(cq.Wire.makePolygon(ring, close=True), [], 360.0,
                            cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))
    blade = _blade(row, airfoil)
    # fillet radii that work on one blade (cheap) are the ones tried on the blisk
    radii = []
    if fillets:
        unit = disk.fuse(blade).Solids()[0]
        e1 = _root_edges(unit, row, xa, xb)
        t_max = row["tc"] * row["chord"] * MM
        radii = [k * t_max for k in FILLET_K if _fillet(unit, e1, k * t_max) is not None]
    blades = [blade.moved(cq.Location(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 360.0 * i / row["count"]))
              for i in range(row["count"])]
    # one general fuse; oriented boxes stop neighbouring blades being tested
    # against each other, which otherwise dominates the run time
    fuse = BRepAlgoAPI_Fuse()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(disk.wrapped)
    for b in blades:
        tools.Append(b.wrapped)
    if row.get("shroud"):
        tools.Append(_shroud_ring(row).wrapped)
    fuse.SetArguments(args)
    fuse.SetTools(tools)
    fuse.SetRunParallel(True)
    fuse.SetUseOBB(True)
    fuse.Build()
    if not fuse.IsDone():
        raise RuntimeError(f"blisk fuse failed for {row['name']}")
    solid = cq.Shape.cast(fuse.Shape())
    solids = solid.Solids()
    if len(solids) != 1:
        raise RuntimeError(f"blisk fuse failed for {row['name']}: {len(solids)} solids")
    solid = solids[0]
    # root fillets; radius scaled to the blade thickness
    radius, done = 0.0, 0
    if fillets:
        edges = _root_edges(solid, row, xa, xb)
        for rad in radii:
            cand = _fillet(solid, edges, rad)
            if cand is not None:
                solid, radius, done = cand, rad, len(edges)
                break
    return Part(part_name(row), row["component"], solid, ROW_COLORS[row["component"]],
                ROW_MATERIAL[row["component"]], row["spool"], 1,
                dict(kind="blisk", stage=row["stage"], blades=row["count"], airfoil=airfoil,
                     families=[q["family"] for q in row_sections(row, airfoil)],
                     chord_mm=row["chord"] * MM, stagger_deg=row["stagger"],
                     camber_deg=row["camber"], tip_shroud=bool(row.get("shroud")),
                     root_fillet_mm=radius, filleted_edges=done,
                     manufacturing="monolithic, 5-axis milled or printed"))


def _volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, g)
    return g.Mass()


def check_parts(parts: list[Part]) -> list[dict]:
    """Validity, closedness and volume of every part."""
    rep = []
    for p in parts:
        valid = bool(BRepCheck_Analyzer(p.shape.wrapped).IsValid())
        shells = p.shape.Shells()
        closed = all(s.wrapped.Closed() for s in shells) and len(shells) >= 1
        vol = _volume(p.shape)
        rep.append(dict(name=p.name, valid=valid, closed=closed, volume_mm3=vol,
                        count=p.count, watertight=valid and closed and vol > 0))
    return rep


def to_assembly(parts: list[Part], name: str = "engine") -> cq.Assembly:
    assy = cq.Assembly(name=name)
    groups: dict[str, cq.Assembly] = {}
    for p in parts:
        g = groups.get(p.group)
        if g is None:
            g = groups[p.group] = cq.Assembly(name=p.group)
        col = cq.Color(*[int(p.color[i:i + 2], 16) / 255 for i in (1, 3, 5)], 1.0)
        if p.count == 1:
            g.add(p.shape, name=p.name, color=col)
        else:
            row = cq.Assembly(name=p.name)
            for i, loc in enumerate(p.locations()):
                row.add(p.shape, name=f"{p.name}_{i + 1:03d}", loc=loc, color=col)
            g.add(row)
    for g in groups.values():
        assy.add(g)
    return assy


def manifest(parts: list[Part], extra: dict | None = None) -> dict:
    """Tag table that travels with the STEP file (same names as in the file)."""
    return dict(format="nurbs-cad.propulsion-manifest", units="mm", axis="x",
                parts=[dict(name=p.name, group=p.group, material=p.material,
                            spool=p.spool, instances=p.count, color=p.color, **p.meta)
                       for p in parts], **(extra or {}))


def export_step(parts: list[Part], path, name="engine", extra: dict | None = None) -> Path:
    """Tagged STEP AP214 assembly plus a JSON manifest next to it."""
    path = Path(path)
    to_assembly(parts, name).export(str(path), exportType="STEP")
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest(parts, extra), indent=1))
    return path


def export_glb(parts: list[Part], path, tolerance=0.4, angular=0.35) -> Path:
    path = Path(path)
    to_assembly(parts).export(str(path), exportType="GLTF", tolerance=tolerance,
                              angularTolerance=angular)
    return path


def export_stl(parts: list[Part], path, tolerance=None, angular=0.5) -> Path:
    """One binary STL of every solid (blade instances expanded)."""
    path = Path(path)
    shapes = []
    for p in parts:
        shapes += [p.shape.moved(loc) for loc in p.locations()] if p.count > 1 else [p.shape]
    comp = cq.Compound.makeCompound(shapes)
    if tolerance is None:
        bb = comp.BoundingBox()
        tolerance = 0.0015 * max(bb.xlen, bb.ylen)
    comp.exportStl(str(path), tolerance, angular, ascii=False)
    return path


# ------------------------------------------------------------------ CEM STEP
INTAKE_PARTS = ("intake_lip", "spinner_fan_hub", "bypass_duct_2", "third_stream_shroud")
NOZZLE_PARTS = ("nozzle_exit", "tail_cone", "exhaust_plug", "vabi_splitter", "third_stream_shroud",
                "bypass_duct_2", "core_casing")


def select_parts(parts: list[Part], region: str = "all", blades: str = "faces") -> list[Part]:
    """Parts for a labelled export.

    region: "all", "intake" or "nozzle" (the cavity walls an RCS study needs).
    blades: which loose blade rows go in: "faces" (first fan stage and last
    turbine stage, the rows seen through the inlet and the nozzle), "all" or
    "none". Blisks and tip-shroud rings are single solids and always kept.
    """
    if region not in ("all", "intake", "nozzle"):
        raise ValueError("region must be all, intake or nozzle")
    if blades not in ("all", "faces", "none"):
        raise ValueError("blades must be all, faces or none")
    rows = [p for p in parts if p.meta.get("kind") in ("rotor", "vane_ring", "blisk", "tip_shroud")]
    last = max((p.meta.get("stage", 0) for p in rows if p.group == "lpt"), default=0)
    front = [p for p in rows if p.group == "fan" and p.meta.get("stage") == 1]
    rear = [p for p in rows if p.group == "lpt" and p.meta.get("stage") == last]
    if region == "all":
        keep = [p for p in parts if p.meta.get("kind") not in ("rotor", "vane_ring")]
        loose = [p for p in parts if p.meta.get("kind") in ("rotor", "vane_ring")]
        if blades == "faces":
            loose = [p for p in loose if p in front or p in rear]
        return keep + (loose if blades != "none" else [])
    walls = INTAKE_PARTS if region == "intake" else NOZZLE_PARTS
    face = front if region == "intake" else rear
    if blades == "none":
        face = [p for p in face if p.count == 1]
    return [p for p in parts if p.name in walls] + face


def export_step_labeled(parts: list[Part], path, region: str = "all", blades: str = "faces") -> Path:
    """Flat multi-body STEP written with STEPControl_Writer. Every solid is a
    separate body whose STEP entity name is the part label (blade instances
    get ``<label>_001`` ...), so a reader can pick surfaces by name. The file
    holds plain B-spline / analytic faces and loads with cem_shape_opt.cad_io."""
    path = Path(path)
    writer = STEPControl_Writer()
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    named = []
    for p in select_parts(parts, region, blades):
        if p.count == 1:
            named.append((p.name, p.shape))
        else:
            named += [(f"{p.name}_{i + 1:03d}", p.shape.moved(loc)) for i, loc in enumerate(p.locations())]
    for name, shape in named:
        Interface_Static.SetCVal_s("write.step.product.name", name)
        if writer.Transfer(shape.wrapped, STEPControl_AsIs) != IFSelect_RetDone:
            raise RuntimeError(f"STEP transfer failed for {name}")
    fp = writer.WS().TransferWriter().FinderProcess()
    for name, shape in named:
        item = STEPConstruct.FindEntity_s(fp, shape.wrapped)
        if item is not None:
            item.SetName(TCollection_HAsciiString(name))
    if writer.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError("STEP write failed")
    return path


def read_step_labels(path) -> list[str]:
    """Names of the solid bodies in a STEP file (MANIFOLD_SOLID_BREP entities), in file order."""
    import re
    text = Path(path).read_text(errors="ignore")
    return re.findall(r"MANIFOLD_SOLID_BREP\(\s*'([^']*)'", text)


def read_step_solids(path) -> list[cq.Shape]:
    """Solids of a STEP file in transfer order (pairs up with read_step_labels)."""
    rd = STEPControl_Reader()
    if rd.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"cannot read {path}")
    rd.TransferRoots()
    return cq.Shape.cast(rd.OneShape()).Solids()


def export_stl_parts(parts: list[Part], folder, tolerance=None, angular=0.5) -> list[Path]:
    """One binary STL per part (a blade row is one file with all its blades)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for p in parts:
        comp = cq.Compound.makeCompound([p.shape.moved(loc) for loc in p.locations()]
                                        if p.count > 1 else [p.shape])
        bb = comp.BoundingBox()
        tol = tolerance or 0.0015 * max(bb.xlen, bb.ylen)
        f = folder / f"{p.name}.stl"
        comp.exportStl(str(f), tol, angular, ascii=False)
        out.append(f)
    return out


def read_step_bodies(path) -> list[tuple[str, cq.Shape]]:
    """(label, solid) pairs of a labelled STEP file."""
    labels, solids = read_step_labels(path), read_step_solids(path)
    if len(labels) != len(solids):
        raise RuntimeError("label and solid counts differ; not a file from export_step_labeled")
    return list(zip(labels, solids))


def save_parts(parts: list[Part], folder) -> Path:
    """Store the solids (BREP) and their records so exports can be made later without a rebuild."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    index = []
    for p in parts:
        p.shape.exportBrep(str(folder / f"{p.name}.brep"))
        index.append(dict(name=p.name, group=p.group, color=p.color, material=p.material,
                          spool=p.spool, count=p.count, meta=p.meta))
    (folder / "index.json").write_text(json.dumps(index, default=float))
    return folder


def load_parts(folder) -> list[Part]:
    folder = Path(folder)
    return [Part(r["name"], r["group"], cq.Shape.importBrep(str(folder / f"{r['name']}.brep")),
                 r["color"], r["material"], r["spool"], r["count"], r["meta"])
            for r in json.loads((folder / "index.json").read_text())]


# ------------------------------------------------------------ mass properties
DENSITY = {"Ti-6Al-4V": 4430.0, "Inconel 718": 8190.0, "Inconel 625": 8440.0, "CMSX-4": 8700.0, "Hastelloy X": 8220.0,
           "PMC": 1600.0, "CMC": 2700.0, "Al": 2700.0}       # kg/m3


def _density(material: str) -> float:
    """Density of the first alloy named in the material string."""
    first = (material or "").split("/")[0].strip()
    for k, v in DENSITY.items():
        if first.startswith(k):
            return v
    return 8000.0


def mass_properties(parts: list[Part]) -> dict:
    """Volume, mass and axial centre of gravity of every part and of the engine.

    Masses are those of the solids as modelled. The casings have their design
    wall thickness; the hub, centrebody and tail cone are solid bodies of
    revolution (no bores or cavities), so they are reported separately and the
    figure to quote for the bladed and cased hardware is ``mass_shell_kg``.
    """
    rows, tot_m, tot_mx, tot_v, shell = [], 0.0, 0.0, 0.0, 0.0
    for p in parts:
        g = GProp_GProps()
        BRepGProp.VolumeProperties_s(p.shape.wrapped, g)
        vol = g.Mass() * p.count * 1e-9                      # m3
        rho = _density(p.material)
        x = g.CentreOfMass().X() * 1e-3                      # instances share the axial position
        solid_core = p.name in ("spinner_fan_hub", "core_centerbody", "tail_cone", "exhaust_plug")
        m = vol * rho
        rows.append(dict(name=p.name, material=p.material, density_kg_m3=rho, instances=p.count,
                         volume_m3=vol, mass_kg=m, cg_x_m=x, solid_of_revolution=solid_core))
        tot_m, tot_mx, tot_v = tot_m + m, tot_mx + m * x, tot_v + vol
        shell += 0.0 if solid_core else m
    bb = cq.Compound.makeCompound([p.shape for p in parts]).BoundingBox()
    return dict(parts=rows, volume_m3=tot_v, mass_kg=tot_m, mass_shell_kg=shell,
                cg_x_m=tot_mx / tot_m if tot_m else 0.0,
                envelope_m=dict(length=bb.xlen * 1e-3, diameter=max(bb.ylen, bb.zlen) * 1e-3),
                note="mass of the solids as modelled: casings are solid between their flow walls, and hub, "
                     "centrebody and tail cone have no bores (mass_shell_kg leaves those three out). "
                     "Upper bounds, not a weight estimate.")
