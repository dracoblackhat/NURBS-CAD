"""OML as closed triangle meshes in the body frame (metres, x aft, y starboard, z up).

Each solid of the OML is returned as its own closed mesh; solids may overlap
(a wing running through a fuselage), the voxel stage takes their union.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..schemas.oml import Fuselage, OmlFile, ParametricOml, SweptWing

Mesh = tuple[np.ndarray, np.ndarray]  # vertices (n,3) float64, triangles (m,3) int64


# ---- parametric generator ---------------------------------------------------
def naca4(code: str, n: int = 41) -> np.ndarray:
    """Closed unit-chord section loop (2n-2 points): upper TE to LE, lower LE to TE."""
    m, p, t = int(code[4]) / 100, int(code[5]) / 10, int(code[6:8]) / 100
    x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    if m > 0 and p > 0:
        yc = np.where(x < p, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p)**2 * (1 - 2 * p + 2 * p * x - x**2))
        dy = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))
    else:
        yc, dy = np.zeros_like(x), np.zeros_like(x)
    th = np.arctan(dy)
    xu, zu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, zl = x + yt * np.sin(th), yc - yt * np.cos(th)
    upper = np.column_stack([xu, zu])[::-1]      # TE -> LE
    lower = np.column_stack([xl, zl])[1:-1]      # after LE -> before TE
    return np.vstack([upper, lower])


def _loft(sections: list[np.ndarray], cap_start: bool = True, cap_end: bool = True) -> Mesh:
    """Triangulate between consecutive closed loops with equal point counts."""
    k = len(sections[0])
    verts = [s for s in sections]
    tris = []
    idx = np.arange(k)
    nxt = (idx + 1) % k
    for s in range(len(sections) - 1):
        a, b = s * k, (s + 1) * k
        tris.append(np.column_stack([a + idx, b + idx, b + nxt]))
        tris.append(np.column_stack([a + idx, b + nxt, a + nxt]))
    n = len(sections) * k
    extra = []
    for flag, s in ((cap_start, 0), (cap_end, len(sections) - 1)):
        if flag:
            extra.append(sections[s].mean(axis=0, keepdims=True))
            fan = np.column_stack([s * k + idx, s * k + nxt, np.full(k, n)])
            tris.append(fan if s == 0 else fan[:, ::-1])
            n += 1
    return np.vstack(verts + extra), np.vstack(tris).astype(np.int64)


def wing_sections(w: SweptWing) -> list[np.ndarray]:
    """Closed section loops from one tip to the other (or root to tip)."""
    root = naca4(w.root_airfoil)
    tip = naca4(w.tip_airfoil or w.root_airfoil)
    b = w.semi_span
    etas = np.linspace(0, 1, max(w.n_sections, 2))
    if w.symmetric:
        etas = np.concatenate([-etas[:0:-1], etas])
    sections = []
    for eta in etas:
        a = abs(eta)
        sec = (1 - a) * root + a * tip
        chord = w.root_chord * (1 + a * (w.taper_ratio - 1))
        tw = math.radians(w.tip_twist_deg) * a
        x = (sec[:, 0] - 0.25) * chord
        z = sec[:, 1] * chord
        xr = x * math.cos(tw) + z * math.sin(tw)       # positive twist: LE up
        zr = -x * math.sin(tw) + z * math.cos(tw)
        y_off = a * b
        sections.append(np.column_stack([
            w.apex[0] + y_off * math.tan(math.radians(w.le_sweep_deg)) + 0.25 * chord + xr,
            np.full(len(sec), w.apex[1] + eta * b),
            w.apex[2] + y_off * math.tan(math.radians(w.dihedral_deg)) + zr]))
    return sections


def wing_mesh(w: SweptWing) -> Mesh:
    return _loft(wing_sections(w))


def fuselage_sections(f: Fuselage, n_theta: int = 64) -> list[np.ndarray]:
    """Section loops nose to tail; the first and last have zero radius."""
    t = 0.5 * (1 - np.cos(np.linspace(0, math.pi, f.n_sections)))
    th = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)
    e = 2 / f.section_exponent
    cy = np.sign(np.cos(th)) * np.abs(np.cos(th))**e
    cz = np.sign(np.sin(th)) * np.abs(np.sin(th))**e
    x_tail = f.length * (1 - f.tail_fraction)
    sections = []
    for ti in t:
        if ti < f.nose_fraction:
            u = ti / f.nose_fraction
            s = math.sqrt(max(0.0, 1 - (1 - u)**2))
        elif ti > 1 - f.tail_fraction:
            u = (ti - (1 - f.tail_fraction)) / f.tail_fraction
            s = 1 - u * u
        else:
            s = 1.0
        x = ti * f.length
        zc = math.tan(math.radians(f.tail_upsweep_deg)) * max(0.0, x - x_tail)
        sections.append(np.column_stack([
            np.full(n_theta, f.nose[0] + x),
            f.nose[1] + 0.5 * f.max_width * s * cy,
            f.nose[2] + zc + 0.5 * f.max_height * s * cz]))
    return sections


def fuselage_mesh(f: Fuselage, n_theta: int = 64) -> Mesh:
    # the first and last loops have zero radius; the loft closes on them
    return _loft(fuselage_sections(f, n_theta), cap_start=False, cap_end=False)


# ---- CAD file ---------------------------------------------------------------
_AX = {"x": 0, "y": 1, "z": 2}


def _axis_vec(a: str) -> np.ndarray:
    v = np.zeros(3)
    v[_AX[a[1]]] = 1.0 if a[0] == "+" else -1.0
    return v


def file_meshes(spec: OmlFile, base_dir: str | Path | None = None) -> list[Mesh]:
    """Tessellate every solid of a STEP/BREP file. Needs OCP (cadquery-ocp)."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Shape

    def static(cls, name):
        # OCP spells static methods "Name_s" up to 7.8 and "Name" from 7.9 on
        return getattr(cls, name + "_s", None) or getattr(cls, name)

    path = spec.resolved(base_dir)
    if not path.is_file():
        raise FileNotFoundError(f"OML file not found: {path}")
    if spec.format == "step":
        reader = STEPControl_Reader()
        if reader.ReadFile(str(path)) != 1:      # IFSelect_RetDone
            raise ValueError(f"could not read STEP file {path}")
        reader.TransferRoots()
        shape = reader.OneShape()
    else:
        shape = TopoDS_Shape()
        if not static(BRepTools, "Read")(shape, str(path), BRep_Builder()):
            raise ValueError(f"could not read BREP file {path}")

    box = Bnd_Box()
    static(BRepBndLib, "Add")(shape, box)
    diag = box.CornerMin().Distance(box.CornerMax())
    BRepMesh_IncrementalMesh(shape, 5e-4 * diag, False, 0.2, True)

    scale = {"m": 1.0, "mm": 1e-3, "in": 0.0254}[spec.unit]
    ex = -_axis_vec(spec.forward)                 # body x points aft
    ez = _axis_vec(spec.up)
    rot = np.vstack([ex, np.cross(ez, ex), ez])   # rows: body axes in file coordinates

    def tessellate(sub) -> Mesh | None:
        vs, fs, n = [], [], 0
        fe = TopExp_Explorer(sub, TopAbs_FACE)
        while fe.More():
            face = static(TopoDS, "Face")(fe.Current())
            loc = TopLoc_Location()
            tri = static(BRep_Tool, "Triangulation")(face, loc)
            if tri is not None:
                trsf = loc.Transformation()
                pts = np.array([[*(p := tri.Node(i + 1).Transformed(trsf)).Coord()]
                                for i in range(tri.NbNodes())])
                idx = np.array([tri.Triangle(i + 1).Get() for i in range(tri.NbTriangles())])
                if face.Orientation() == TopAbs_REVERSED:
                    idx = idx[:, ::-1]
                vs.append(pts)
                fs.append(idx - 1 + n)
                n += len(pts)
            fe.Next()
        if not vs:
            return None
        return (np.vstack(vs) * scale) @ rot.T, np.vstack(fs).astype(np.int64)

    meshes = []
    se = TopExp_Explorer(shape, TopAbs_SOLID)
    while se.More():
        m = tessellate(se.Current())
        if m is not None:
            meshes.append(m)
        se.Next()
    if not meshes:                                # shells or faces only
        m = tessellate(shape)
        if m is None:
            raise ValueError(f"{path} holds no surfaces")
        meshes.append(m)
    return meshes


def oml_meshes(oml, base_dir: str | Path | None = None) -> list[Mesh]:
    if isinstance(oml, OmlFile):
        return file_meshes(oml, base_dir)
    assert isinstance(oml, ParametricOml)
    out = [wing_mesh(w) for w in oml.wings]
    if oml.fuselage is not None:
        out.append(fuselage_mesh(oml.fuselage))
    return out
