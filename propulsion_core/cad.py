"""OpenCascade geometry for a sized engine: revolved B-spline bodies and
lofted blade rows, exported as a tagged STEP assembly, GLB and STL.

Model units are millimetres, x is the engine axis. Every part is a closed,
valid solid. Blade rows are one solid instanced around the axis, so STEP and
GLB stay small. Blade sections come from the mean-line angles in sizing; they
are representative shapes for packaging, RCS and tooling studies, not
finished aerofoils.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopTools import TopTools_ListOfShape

MM = 1000.0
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


def _section(chord, stagger, camber, tc, z, x_mid, n=17) -> cq.Wire:
    """Closed aerofoil wire in the plane z = const (x axial, y tangential)."""
    s = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    yt = 5 * tc * (0.2969 * np.sqrt(s) - 0.126 * s - 0.3516 * s ** 2
                   + 0.2843 * s ** 3 - 0.1015 * s ** 4)
    m = 0.5 * math.tan(math.radians(camber) / 4)
    yc = 4 * m * s * (1 - s)
    up = np.c_[s, yc + yt][::-1]
    lo = np.c_[s, yc - yt][1:]
    pts = np.vstack([up, lo]) * chord
    pts[:, 0] -= 0.5 * chord
    c, sn = math.cos(math.radians(stagger)), math.sin(math.radians(stagger))
    x = c * pts[:, 0] - sn * pts[:, 1] + x_mid
    y = sn * pts[:, 0] + c * pts[:, 1]
    vec = [cq.Vector(float(a), float(b), float(z)) for a, b in zip(x, y)]
    return cq.Wire.assembleEdges([cq.Edge.makeSpline(vec),
                                  cq.Edge.makeLine(vec[-1], vec[0])])


def _blade(row: dict) -> cq.Shape:
    rh = [r * MM for r in row["r_hub"]]
    rt = [r * MM for r in row["r_tip"]]
    x0, cax = row["x0"] * MM, row["cax"] * MM
    h = 0.5 * (rt[0] + rt[1] - rh[0] - rh[1])
    rm = 0.25 * (rt[0] + rt[1] + rh[0] + rh[1])
    z0, z1 = 0.85 * min(rh), 1.08 * max(rt)
    wires = []
    for z in (z0, 0.5 * (z0 + z1), z1):
        if "span" in row:           # free-vortex metal angles from the throughflow
            sp = row["span"]
            rr_mm = np.array(sp["r"]) * MM
            st = float(np.interp(z, rr_mm, sp["stagger"]))
            cam = float(np.interp(z, rr_mm, sp["camber"]))
        elif row["kind"] == "rotor":
            st = math.degrees(math.atan(math.tan(math.radians(row["stagger"])) * z / rm))
            cam = row["camber"] * (1.0 + 0.35 * (rm - z) / (0.5 * h))
        else:
            st, cam = row["stagger"], row["camber"]
        st = max(-65.0, min(65.0, st))
        cam = max(2.0, min(110.0, cam))
        chord = cax / max(math.cos(math.radians(st)), 0.4)
        wires.append(_section(chord, st, cam, row["tc"], z, x0 + 0.5 * cax))
    loft = cq.Solid.makeLoft(wires)
    # trim to the annulus: rotors keep a tip gap, stators embed in the casing
    e = 0.03 * h
    tip = -0.012 * h if row["kind"] == "rotor" else 0.5 * e
    xa, xb = x0 - 0.6 * cax, x0 + 1.6 * cax
    sl_h = (rh[1] - rh[0]) / cax
    sl_t = (rt[1] - rt[0]) / cax

    def rr(base, slope, x):
        return base + slope * (x - x0)

    quad = [cq.Vector(xa, rr(rh[0], sl_h, xa) - e, 0), cq.Vector(xb, rr(rh[0], sl_h, xb) - e, 0),
            cq.Vector(xb, rr(rt[0], sl_t, xb) + tip, 0), cq.Vector(xa, rr(rt[0], sl_t, xa) + tip, 0)]
    ring = cq.Solid.revolve(cq.Wire.makePolygon(quad, close=True), [], 360.0,
                            cq.Vector(0, 0, 0), cq.Vector(1, 0, 0))
    out = loft.intersect(ring)
    solids = out.Solids()
    if len(solids) != 1:
        raise RuntimeError(f"blade trim failed for {row['name']}")
    return solids[0]


def build_parts(geom: dict, blades: str = "all") -> list[Part]:
    """blades: "all", "none", or "faces" (first fan stage and last turbine
    stage only: the rows seen through the inlet and the nozzle)."""
    if blades not in ("all", "none", "faces"):
        raise ValueError("blades must be all, none or faces")
    parts = [Part(b["name"], b["group"], _revolve(b["outer"], b["inner"]),
                  b["color"], b["material"], b["spool"]) for b in geom["bodies"]]
    # blisks are always built: each is one solid (disk ring cut from the hub + all blades)
    hubs = [p for p in parts if p.name in ("spinner_fan_hub", "core_centerbody")]
    blisk_parts = []
    for r in (q for q in geom["rows"] if q.get("blisk")):
        blisk_parts.append(_blisk(r, hubs))
    rows = [q for q in geom["rows"] if not q.get("blisk")]
    if blades == "none":
        rows = []
    elif blades == "faces":
        last = max(r["stage"] for r in rows if r["component"] == "lpt")
        rows = [r for r in rows if (r["component"] == "fan" and r["stage"] == 1)
                or (r["component"] == "lpt" and r["stage"] == last)]
    for r in rows:
        mat = {"fan": "Ti-6Al-4V", "hpc": "Ti-6Al-4V / Inconel 718",
               "hpt": "CMSX-4", "lpt": "Inconel 718"}[r["component"]]
        parts.append(Part(r["name"], r["component"], _blade(r), ROW_COLORS[r["component"]],
                          mat, r["spool"], r["count"],
                          dict(kind=r["kind"], stage=r["stage"], chord_mm=r["chord"] * MM,
                               stagger_deg=r["stagger"], camber_deg=r["camber"])))
    return parts + blisk_parts


def _blisk(row: dict, hubs: list[Part]) -> Part:
    """Monolithic bladed disk: the hub slice under the row, fused with every blade."""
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
    blade = _blade(row)
    blades = [blade.moved(cq.Location(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 360.0 * i / row["count"]))
              for i in range(row["count"])]
    # one general fuse; oriented boxes stop neighbouring blades being tested
    # against each other, which otherwise dominates the run time
    fuse = BRepAlgoAPI_Fuse()
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(disk.wrapped)
    for b in blades:
        tools.Append(b.wrapped)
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
    mat = {"fan": "Ti-6Al-4V", "hpc": "Ti-6Al-4V / Inconel 718", "hpt": "CMSX-4",
           "lpt": "Inconel 718"}[row["component"]]
    return Part(row["name"].replace("_rotor_", "_blisk_"), row["component"], solids[0],
                ROW_COLORS[row["component"]], mat, row["spool"], 1,
                dict(kind="blisk", stage=row["stage"], blades=row["count"],
                     chord_mm=row["chord"] * MM, stagger_deg=row["stagger"],
                     camber_deg=row["camber"], manufacturing="monolithic, 5-axis milled or printed"))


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
                row.add(p.shape, name=f"{p.name}_b{i + 1:03d}", loc=loc, color=col)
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
