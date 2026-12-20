"""One-way FSI: airframe stress and deflection under the converged CFD surface load.

Pipeline (:class:`FSIStress`):

1. structural model: the CAD skin plus internal ribs, spars and frames
   (:class:`AirframeStructure`), meshed together as one conformal triangle
   shell mesh (members are welded to the skin along their edges);
2. load transfer: gauge pressure ``p - p_inf`` and wall shear vectors of the
   CFD wall faces are mapped onto the *skin* elements (nearest element or local
   radial basis functions), then corrected so the resultant force and moment
   equal the CFD ones; the raw (uncorrected) force error is reported and must be
   below 1 % (:attr:`FSIStress.conservation`);
3. material (library name or user values E, nu, yield, density), root and
   hardpoint constraints, or free flight with inertia relief;
4. linear static solution with CalculiX (S6 shells) or the built-in SciPy sparse
   shell solver;
5. :class:`FSIResult`: von Mises stress, safety factor ``sigma_y / sigma_vm``,
   tip and skin deflection, deformed mesh and colour maps as GLB / JSON.

Frame: body axes in metres (x aft, y starboard, z up), as :class:`~aero_structural.geometry.Geometry`.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from . import export
from .geometry import Geometry
from .loads import SurfaceLoad
from .materials import Material, get_material
from .structure import StressResult, StressStudy

from .geometry import INTERNAL_PREFIXES as INTERNAL_NAMES


def make_material(material=None, *, E: float | None = None, nu: float = 0.33, yield_strength: float | None = None,
                  rho: float | None = None, ultimate_strength: float | None = None, name: str = "custom") -> Material:
    """Library material by name, or a user material from Young's modulus (Pa), Poisson's ratio, yield
    strength (Pa) and density (kg/m^3).  Dict keys ``E, nu, yield_strength | sigma_y, rho, ultimate_strength``."""
    if isinstance(material, dict):
        d = dict(material)
        if "sigma_y" in d:
            d["yield_strength"] = d.pop("sigma_y")
        return make_material(None, **d)
    if material is not None:
        return get_material(material)
    if E is None or yield_strength is None or rho is None:
        raise ValueError("a user material needs E, yield_strength and rho")
    if not (E > 0 and rho > 0 and yield_strength > 0 and -1.0 < nu < 0.5):
        raise ValueError("material values out of range (E, rho, yield > 0; -1 < nu < 0.5)")
    return Material(name, float(E), float(nu), float(rho), float(yield_strength),
                    float(ultimate_strength or yield_strength))


# ---------------------------------------------------------------------------------------------
# internal structure
# ---------------------------------------------------------------------------------------------
@dataclass
class Member:
    name: str
    kind: str                 # rib | spar | frame | plate
    shape: object             # OCP faces (compound), body frame, metres
    thickness: float
    area: float = 0.0


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(TopoDS.Face_s(exp.Current()))
        exp.Next()
    return out


def _area(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return float(g.Mass())


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return float(g.Mass())


def _polygon_face(points):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt
    poly = BRepBuilderAPI_MakePolygon()
    for p in points:
        poly.Add(gp_Pnt(*map(float, p)))
    poly.Close()
    return BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()


class AirframeStructure:
    """Internal members of an airframe: planar plates trimmed to the inside of the outer mould line.

    >>> s = AirframeStructure(geom)
    >>> s.wing_box("wing", ribs=6, spars=(0.25, 0.65), rib_thickness=0.0015, spar_thickness=0.003)
    >>> s.add_frame(x=0.9, thickness=0.002)
    """

    def __init__(self, geom: Geometry, include_assembly: bool = True):
        if geom.shape is None:
            raise ValueError("internal structure needs CAD geometry (B-Rep), not a triangle mesh")
        self.geom = geom
        self.members: list[Member] = []
        if include_assembly:
            for item in getattr(geom, "internal", None) or []:
                self.add_body(item["shape"], item["name"], item.get("thickness"))

    # -- generic -------------------------------------------------------------------
    def _trim(self, face):
        """Part of a planar face inside the airframe solid."""
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        op = BRepAlgoAPI_Common(face, self.geom.shape)
        if not op.IsDone() or op.Shape().IsNull():
            raise RuntimeError("could not trim the plate to the airframe")
        return op.Shape()

    def _add(self, name, kind, shape, thickness, trim=True):
        shape = self._trim(shape) if trim else shape
        area = _area(shape) if _faces(shape) else 0.0
        lo, hi = self.geom.bbox
        if area < 1e-8 * float(np.linalg.norm(hi - lo)) ** 2:
            raise ValueError(f"{kind} {name!r} does not intersect the inside of the airframe")
        used = {m.name for m in self.members}
        base, k = name, 2
        while name in used:
            name, k = f"{base}_{k}", k + 1
        self.members.append(Member(name, kind, shape, float(thickness), area))
        return self.members[-1]

    def add_plate(self, corners, thickness: float, name: str = "plate", kind: str = "plate") -> Member:
        """Planar plate through the polygon ``corners`` (3+ points, m), trimmed to the airframe."""
        return self._add(name, kind, _polygon_face(corners), thickness)

    def add_rib(self, y: float, thickness: float, x_range=None, z_range=None, name: str | None = None) -> Member:
        """Chordwise rib in the plane ``y`` (m), limited to ``x_range`` / ``z_range``."""
        lo, hi = self._pad()
        x0, x1 = x_range or (lo[0], hi[0])
        z0, z1 = z_range or (lo[2], hi[2])
        return self.add_plate([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], thickness,
                              name or f"rib_y{y:+.3f}", "rib")

    def add_frame(self, x: float, thickness: float, y_range=None, z_range=None, name: str | None = None) -> Member:
        """Fuselage frame / bulkhead in the plane ``x`` (m)."""
        lo, hi = self._pad()
        y0, y1 = y_range or (lo[1], hi[1])
        z0, z1 = z_range or (lo[2], hi[2])
        return self.add_plate([(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)], thickness,
                              name or f"frame_x{x:.3f}", "frame")

    def add_spar(self, start, end, thickness: float, z_range=None, name: str | None = None) -> Member:
        """Vertical shear web from ``start`` = (x, y) to ``end`` = (x, y) in plan view (m)."""
        lo, hi = self._pad()
        z0, z1 = z_range or (lo[2], hi[2])
        (xa, ya), (xb, yb) = start, end
        return self.add_plate([(xa, ya, z0), (xb, yb, z0), (xb, yb, z1), (xa, ya, z1)], thickness,
                              name or "spar", "spar")

    def add_body(self, shape, name: str, thickness: float | None = None) -> Member:
        """Member from a CAD body in the body frame (m): faces are used as they are; a thin solid plate
        is replaced by its mid-surface with thickness = volume / face area."""
        shape = getattr(shape, "wrapped", shape)
        kind = next((k for k in INTERNAL_NAMES if name.lower().startswith(k)), "plate")
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        if TopExp_Explorer(shape, TopAbs_SOLID).More():
            from OCP.BRepAdaptor import BRepAdaptor_Surface
            from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
            from OCP.GeomAbs import GeomAbs_Plane
            from OCP.gp import gp_Trsf, gp_Vec
            from OCP.TopAbs import TopAbs_REVERSED
            big = max(_faces(shape), key=_area)
            ad = BRepAdaptor_Surface(big)
            if ad.GetType() != GeomAbs_Plane:
                raise ValueError(f"member {name!r}: only flat plates can be reduced to a mid-surface; "
                                 "model curved members as surfaces")
            t = _volume(shape) / _area(big)
            n = ad.Plane().Axis().Direction()
            sgn = -1.0 if big.Orientation() == TopAbs_REVERSED else 1.0        # outward normal of the solid
            tr = gp_Trsf()
            tr.SetTranslation(gp_Vec(n.X(), n.Y(), n.Z()) * (-0.5 * t * sgn))
            mid = BRepBuilderAPI_Transform(big, tr, True).Shape()
            return self._add(name, kind, mid, thickness or t)
        if thickness is None:
            raise ValueError(f"member {name!r} is a surface: give its thickness")
        return self._add(name, kind, shape, thickness)

    def _pad(self):
        lo, hi = self.geom.bbox
        pad = 0.05 * (hi - lo) + 1e-6
        return lo - pad, hi + pad

    # -- wing box ------------------------------------------------------------------
    def _stations(self, patch: str, n: int = 41):
        """Spanwise stations of a tagged lifting surface: |y|, leading edge x, chord, z range (both sides
        merged; the model is assumed symmetric about y = 0 for this helper)."""
        g = self.geom
        if patch not in g.patch_names:
            raise KeyError(f"no patch {patch!r}; patches: {g.patch_names}")
        tri = g.triangles[np.asarray(g.tri_patch) == g.patch_names.index(patch)]
        p = g.vertices[np.unique(tri)]
        ay = np.abs(p[:, 1])
        edges = np.linspace(ay.min(), ay.max(), n + 1)
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            q = p[(ay >= a) & (ay <= b)]
            if len(q) >= 4:
                out.append((0.5 * (a + b), q[:, 0].min(), np.ptp(q[:, 0]), q[:, 2].min(), q[:, 2].max()))
        return np.array(out)

    def wing_box(self, patch: str = "wing", ribs: int = 6, spars=(0.25, 0.65), rib_thickness: float = 0.0015,
                 spar_thickness: float = 0.0025, carry_through: bool = True) -> list[Member]:
        """Ribs at ``ribs`` equally spaced span stations and straight spars at the chord fractions
        ``spars`` of a tagged lifting surface, on both sides.  With ``carry_through`` the spars continue
        through the fuselage to the centre line."""
        st = self._stations(patch)
        if len(st) < 3:
            raise ValueError(f"patch {patch!r} is too small to place a wing box")
        y_in, y_out = st[0, 0], st[-1, 0]
        span = y_out - y_in
        fit = lambda col: np.polyfit(st[:, 0], st[:, col], 1)           # straight leading edge and taper
        le, chord = fit(1), fit(2)
        zlo, zhi = st[:, 3].min(), st[:, 4].max()
        zpad = 0.25 * (zhi - zlo)
        made = []
        sides = (1.0, -1.0) if self.geom.vertices[:, 1].min() < -0.1 * y_out else (1.0,)
        for side in sides:
            tag = "R" if side > 0 else "L"
            for k in range(ribs):
                y = y_in + span * (k + 0.5) / ribs if ribs > 1 else y_in + 0.5 * span
                x0 = np.polyval(le, y)
                c = np.polyval(chord, y)
                made.append(self.add_rib(side * y, rib_thickness, (x0 - 0.05 * c, x0 + 1.05 * c),
                                         (zlo - zpad, zhi + zpad), f"{patch}_rib_{tag}{k + 1}"))
            for j, frac in enumerate(spars):
                ya = 0.0 if carry_through else y_in
                yb = y_in + 0.985 * span
                xa = np.polyval(le, y_in) + frac * np.polyval(chord, y_in)      # unswept inside the fuselage
                xb = np.polyval(le, yb) + frac * np.polyval(chord, yb)
                pts = [(xa, side * ya), (xa, side * y_in), (xb, side * yb)] if carry_through and y_in > 1e-6 else \
                      [(np.polyval(le, ya) + frac * np.polyval(chord, ya), side * ya), (xb, side * yb)]
                for a, b in zip(pts[:-1], pts[1:]):
                    try:
                        made.append(self.add_spar(a, b, spar_thickness, (zlo - zpad, zhi + zpad),
                                                  f"{patch}_spar{j + 1}_{tag}"))
                    except ValueError:
                        continue
        return made

    def summary(self) -> list[dict]:
        return [{"name": m.name, "kind": m.kind, "thickness": m.thickness, "area": m.area} for m in self.members]


# ---------------------------------------------------------------------------------------------
# member mesh and ties to the skin
# ---------------------------------------------------------------------------------------------
def mesh_members(members: list[Member], size: float):
    """Triangle mesh of the internal members, conformal where members cross each other (rib / spar joints).
    Returns ``nodes``, ``tris``, ``group`` (1-based index into ``members``)."""
    import gmsh
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Compound
    if not members:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        own = not gmsh.isInitialized()
        if own:
            gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("members")
            owner, ents = {}, []
            for k, m in enumerate(members, 1):
                comp, b = TopoDS_Compound(), BRep_Builder()
                b.MakeCompound(comp)
                for f in _faces(m.shape):
                    b.Add(comp, f)
                path = os.path.join(tmp, f"m{k}.brep")
                BRepTools.Write_s(comp, path)
                for dt in gmsh.model.occ.importShapes(path):
                    if dt[0] == 2:
                        ents.append(dt)
                        owner[dt[1]] = k
            if len(ents) > 1:
                _, mapping = gmsh.model.occ.fragment(ents[:1], ents[1:])
                new_owner = {}
                for parent, children in zip(ents, mapping):
                    for dim, tag in children:
                        if dim == 2:
                            new_owner.setdefault(tag, owner[parent[1]])
                owner = new_owner
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            gmsh.option.setNumber("Mesh.MeshSizeMin", size / 4.0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.model.mesh.generate(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            xyz = np.asarray(coords).reshape(-1, 3)
            tris, group = [], []
            for dim, tag in gmsh.model.getEntities(2):
                types, _, conn = gmsh.model.mesh.getElements(dim, tag)
                for et, cn in zip(types, conn):
                    if et == 2 and tag in owner:
                        c = np.asarray(cn, np.int64).reshape(-1, 3)
                        tris.append(c)
                        group.append(np.full(len(c), owner[tag]))
            gmsh.model.remove()
        finally:
            if own:
                gmsh.finalize()
    if not tris:
        raise RuntimeError("gmsh produced no triangles for the internal members")
    tris, group = np.vstack(tris), np.concatenate(group)
    pos = np.zeros(int(np.max(tags)) + 1, np.int64)
    pos[np.asarray(tags, np.int64)] = np.arange(len(tags))
    used = np.unique(tris)
    lut = np.full(int(np.max(tags)) + 1, -1, np.int64)
    lut[used] = np.arange(len(used))
    nodes, tris = xyz[pos[used]], lut[tris]
    v = nodes[tris]
    a = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    keep = a > 1e-12 * size ** 2
    return nodes, tris[keep], group[keep]


def _closest_on_triangles(p, a, b, c):
    """Closest points of triangles (a, b, c) to points p, all (n, 3).  Returns barycentric weights (n, 3)
    and distances (Ericson, Real-Time Collision Detection)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-300, va + vb + vc, 1.0)
    v, w = vb / den, vc / den
    wts = np.stack([1 - v - w, v, w], 1)
    safe = lambda num, d: num / np.where(np.abs(d) > 1e-300, d, 1.0)

    def put(mask, vals):
        wts[mask] = vals[mask]
    z = np.zeros(len(p))
    t_ab = np.clip(safe(d1, d1 - d3), 0, 1)
    t_ac = np.clip(safe(d2, d2 - d6), 0, 1)
    t_bc = np.clip(safe(d4 - d3, (d4 - d3) + (d5 - d6)), 0, 1)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - t_ab, t_ab, z], 1))
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t_ac, z, t_ac], 1))
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([z, 1 - t_bc, t_bc], 1))
    put((d1 <= 0) & (d2 <= 0), np.tile([1.0, 0, 0], (len(p), 1)))
    put((d3 >= 0) & (d4 <= d3), np.tile([0, 1.0, 0], (len(p), 1)))
    put((d6 >= 0) & (d5 <= d6), np.tile([0, 0, 1.0], (len(p), 1)))
    q = wts[:, :1] * a + wts[:, 1:2] * b + wts[:, 2:] * c
    return wts, np.linalg.norm(p - q, axis=1)


def tie_members(nodes, tris, group, tolerance: float, candidates: int = 12):
    """Weld the free edges of the members to the skin: every member edge node within ``tolerance`` of
    the skin follows the skin point under it (translations).  Returns ``(slaves (k,), masters (k, 3),
    weights (k, 3), distance (k,))`` or ``None``."""
    from scipy.spatial import cKDTree
    mem = group > 0
    if not mem.any():
        return None
    mt = tris[mem]
    e = np.sort(np.concatenate([mt[:, [0, 1]], mt[:, [1, 2]], mt[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    cand = np.unique(u[c == 1])
    st = tris[~mem]
    sx = nodes[st]
    k = min(candidates, len(st))
    _, near = cKDTree(sx.mean(1)).query(nodes[cand], k=k)
    near = near.reshape(len(cand), k)
    best_d = np.full(len(cand), np.inf)
    best_w = np.zeros((len(cand), 3))
    best_t = np.zeros(len(cand), np.int64)
    for j in range(k):
        t = near[:, j]
        w, d = _closest_on_triangles(nodes[cand], sx[t, 0], sx[t, 1], sx[t, 2])
        better = d < best_d
        best_d[better], best_w[better], best_t[better] = d[better], w[better], t[better]
    ok = best_d <= tolerance
    if not ok.any():
        return None
    return cand[ok], st[best_t[ok]], best_w[ok], best_d[ok]


# ---------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------
@dataclass
class FSIResult:
    nodes: np.ndarray                 # (n, 3) m
    tris: np.ndarray                  # (m, 3)
    group: np.ndarray                 # (m,) 0 = skin, k = members[k - 1]
    displacement: np.ndarray          # (n, 3) m
    von_mises: np.ndarray             # (m,) Pa, worst fibre
    safety_factor: np.ndarray         # (m,) yield / von Mises
    thickness: np.ndarray
    members: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    stress: StressResult | None = None

    def deformed(self, scale: float = 1.0) -> np.ndarray:
        return self.nodes + scale * self.displacement


SF_CAP = 1000.0


class FSIStress:
    """One-way aero-structural stress analysis.

    >>> fsi = FSIStress(geom, structure, material={"E": 71e9, "nu": 0.33, "yield_strength": 480e6, "rho": 2800},
    ...                 skin_thickness=0.0012)
    >>> fsi.fix_root(plane=("y", 0.0))            # or fsi.add_hardpoint((1.0, 0.0, 0.1), 0.05); or nothing: free flight
    >>> fsi.apply_cfd(case_dir, load_factor=3.8 * 1.5)
    >>> result = fsi.solve()
    >>> fsi.export(result, "out")
    """

    def __init__(self, geom: Geometry, structure: AirframeStructure | None = None, material="AL7075-T6",
                 skin_thickness: float = 0.0015, mesh_size: float | None = None, backend: str = "auto",
                 mapping: str = "nearest", tie_tolerance: float | None = None):
        from .structure import mesh_shell
        self.geom = geom
        self.material = make_material(material)
        self.members = list(structure.members) if structure is not None else []
        lo, hi = geom.bbox
        diag = float(np.linalg.norm(hi - lo))
        size = mesh_size or diag / 60.0
        nodes, tris, faces = mesh_shell(geom, size)
        group = np.zeros(len(tris), np.int64)
        if self.members:
            mn, mt, mg = mesh_members(self.members, size)
            tris = np.vstack([tris, mt + len(nodes)])
            nodes = np.vstack([nodes, mn])
            faces = np.concatenate([faces, np.full(len(mt), -1)])
            group = np.concatenate([group, mg])
        self.study = StressStudy(geom, self.material, skin_thickness, mesh=(nodes, tris, faces), backend=backend,
                                 mapping=mapping)
        st = self.study
        self.group = np.repeat(group, 4) if st.tri6 is not None else group
        self.warnings = []
        self.tie_info = {}
        if self.members:
            st.skin = self.group == 0
            for k, m in enumerate(self.members, 1):
                st.thickness[self.group == k] = m.thickness
            ties = tie_members(st.nodes, st.tris, self.group, tie_tolerance or 0.2 * size)
            st.ties = ties
            tied = np.zeros(len(st.nodes), bool)
            if ties is not None:
                tied[ties[0]] = True
                self.tie_info = {"tied_nodes": int(len(ties[0])), "max_gap": float(ties[3].max()),
                                 "tolerance": float(tie_tolerance or 0.2 * size)}
            # members hanging on fewer than three welded nodes are mechanisms
            self._drop_unattached(tied)
        self.conservation = None
        self.hardpoints = []
        self.load_factor = 1.0

    def _drop_unattached(self, tied):
        """Connected sets of member elements with fewer than 3 welded nodes cannot carry load: remove them."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        st = self.study
        mem = np.nonzero(self.group > 0)[0]
        if not len(mem):
            return
        t = st.tris[mem]
        n = len(st.nodes)
        g = coo_matrix((np.ones(3 * len(t)), (np.concatenate([t[:, 0], t[:, 1], t[:, 2]]),
                                              np.concatenate([t[:, 1], t[:, 2], t[:, 0]]))), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        comp = lab[t[:, 0]]
        drop = np.zeros(len(st.tris), bool)
        for c in np.unique(comp):
            sel = mem[comp == c]
            if tied[np.unique(st.tris[sel])].sum() < 3:
                drop[sel] = True
        if drop.any():
            names = sorted({self.members[k - 1].name for k in np.unique(self.group[drop])})
            self.warnings.append(f"Members not attached to the skin were left out: {', '.join(names)}.")
            if st.tri6 is not None:
                st.tri6 = st.tri6[~drop.reshape(-1, 4).any(1)]
                drop = np.repeat(drop.reshape(-1, 4).any(1), 4)
            keep = ~drop
            st.tris, st.faces, st.thickness, self.group = st.tris[keep], st.faces[keep], st.thickness[keep], self.group[keep]
            st.skin = self.group == 0
            used = np.zeros(n, bool)
            used[np.unique(st.tris)] = True
            if st.tri6 is not None:
                used[np.unique(st.tri6)] = True
            lut = np.cumsum(used) - 1                       # renumber without the nodes of the removed members
            st.nodes, st.F, st.fixed_nodes = st.nodes[used], st.F[used], st.fixed_nodes[used]
            st.tris = lut[st.tris]
            if st.tri6 is not None:
                st.tri6 = lut[st.tri6]
            if st.ties is not None:
                ok = used[st.ties[0]]
                st.ties = (lut[st.ties[0][ok]], lut[st.ties[1][ok]], st.ties[2][ok], st.ties[3][ok])

    # -- supports -----------------------------------------------------------------
    def fix(self, box=None, faces=None, plane=None, tol: float | None = None) -> int:
        """Clamp nodes in a box, on CAD faces or on a plane (see :meth:`StressStudy.fix`)."""
        return self.study.fix(box=box, faces=faces, plane=plane, tol=tol)

    def fix_root(self, plane=("y", 0.0), tol: float | None = None) -> int:
        """Clamp the wing root / symmetry-plane cut: every node within ``tol`` of ``plane`` = (axis, value)."""
        return self.study.fix(plane=plane, tol=tol)

    def add_hardpoint(self, point, radius: float, name: str | None = None) -> int:
        """Clamp the nodes within ``radius`` (m) of ``point`` (attachment fitting, pylon, launcher lug)."""
        st = self.study
        sel = np.linalg.norm(st.nodes - np.asarray(point, float), axis=1) <= radius
        if not sel.any():
            raise ValueError(f"hardpoint at {tuple(point)}: no structural nodes within {radius} m")
        st.fixed_nodes |= sel
        self.hardpoints.append({"name": name or f"hardpoint_{len(self.hardpoints) + 1}",
                                "point": [float(x) for x in point], "radius": float(radius), "nodes": int(sel.sum())})
        return int(sel.sum())

    def set_total_mass(self, mass: float):
        self.study.set_total_mass(mass)

    # -- loads ----------------------------------------------------------------------
    def apply_cfd(self, load, load_factor: float = 1.0, symmetry: bool | None = None, limit: float = 0.01) -> dict:
        """Map the CFD wall load (gauge pressure and shear) onto the skin elements.

        ``load``: :class:`SurfaceLoad`, an OpenFOAM case directory, or a surface dict
        (``openfoam.post.read_surface`` layout; give ``symmetry`` for half models).
        Returns the conservation record; ``ok`` is false when the integrated force of the raw mapping
        differs from the CFD resultant by more than ``limit`` (1 %).  The applied nodal loads are then
        corrected to the CFD force and moment in any case."""
        if isinstance(load, (str, os.PathLike)):
            load = SurfaceLoad.from_case(str(load))
        elif isinstance(load, dict):
            load = SurfaceLoad.from_surface(load, symmetry=bool(symmetry))
        st = self.study
        before = st.F.copy()
        info = st.add_surface_load(load, factor=load_factor)
        added = st.F - before
        cfd = np.asarray(info["aero_force"], float)
        raw = np.asarray(info["mapped_force"], float)
        # reference: the CFD resultant, but not less than 5 % of the gross load (sum of |p| dA) so that a
        # nearly self-balanced load does not turn round-off into a large percentage
        gross = float(np.linalg.norm(raw - cfd)) / info["force_error"] if info["force_error"] > 0 else 0.0
        ref = max(float(np.linalg.norm(cfd)), 0.05 * gross, 1e-300)
        o = st.nodes.mean(0)
        cfd_m = np.asarray(load.resultant(o)["moment"], float) * load_factor
        self.load_factor = load_factor
        self.conservation = {
            "method": info["method"], "limit": limit,
            "cfd_force": cfd.tolist(), "mapped_force_raw": raw.tolist(), "applied_force": added.sum(0).tolist(),
            "raw_error": float(np.linalg.norm(raw - cfd) / ref),
            "raw_error_gross": float(info["force_error"]),
            "applied_error": float(np.linalg.norm(added.sum(0) - cfd) / ref),
            "applied_moment_error": float(np.linalg.norm(np.cross(st.nodes - o, added).sum(0) - cfd_m)
                                          / max(float(np.linalg.norm(cfd_m)), 1e-300)),
            "loaded_fraction": info["loaded_fraction"], "max_distance": info["max_distance"],
            "load_factor": load_factor,
        }
        c = self.conservation
        c["raw_within_limit"] = bool(c["raw_error"] < limit)
        c["ok"] = bool(c["applied_error"] < limit and c["applied_moment_error"] < limit)
        if not c["ok"]:
            self.warnings.append(f"Load transfer is not conservative: applied force error {100 * c['applied_error']:.2f} %.")
        elif not c["raw_within_limit"]:
            self.warnings.append(
                f"Load transfer: the interpolated force was {100 * c['raw_error']:.2f} % off the CFD resultant before "
                f"the conservative correction (limit {100 * limit:.0f} %); the applied loads match it. A finer "
                "structural or CFD surface mesh brings the raw mapping closer.")
        return c

    # -- solve ----------------------------------------------------------------------
    def solve(self) -> FSIResult:
        st = self.study
        free_flight = not st.fixed_nodes.any()
        res = st.solve()
        mat = self.material
        vm = res.von_mises
        sf = np.minimum(mat.yield_strength / np.maximum(vm, mat.yield_strength / SF_CAP), SF_CAP)
        disp = res.displacement
        s = dict(res.summary)
        s["warnings"] = list(s.get("warnings", [])) + self.warnings
        s["conservation"] = self.conservation
        s["supports"] = {"free_flight": bool(free_flight), "fixed_nodes": int(st.fixed_nodes.sum()),
                         "hardpoints": self.hardpoints}
        s["ties"] = self.tie_info
        area = 0.5 * np.linalg.norm(np.cross(st.nodes[st.tris[:, 1]] - st.nodes[st.tris[:, 0]],
                                             st.nodes[st.tris[:, 2]] - st.nodes[st.tris[:, 0]]), axis=1)

        def stats(sel):
            v, a = vm[sel], area[sel]
            order = np.argsort(v)
            cum = np.cumsum(a[order]) / a.sum()
            p999 = float(v[order][min(np.searchsorted(cum, 0.999), len(v) - 1)])
            i = np.nonzero(sel)[0][int(v.argmax())]
            return {"max_von_mises": float(v.max()), "von_mises_p999": p999,
                    "safety_factor": float(mat.yield_strength / max(p999, 1e-300)),
                    "safety_factor_min": float(mat.yield_strength / max(float(v.max()), 1e-300)),
                    "location": st.nodes[st.tris[i]].mean(0).tolist(), "elements": int(sel.sum()),
                    "mass": float((mat.rho * st.thickness[sel] * a).sum())}
        groups = {"skin": stats(self.group == 0)}
        for kind in sorted({m.kind for m in self.members}):
            ids = [k for k, m in enumerate(self.members, 1) if m.kind == kind]
            sel = np.isin(self.group, ids)
            if sel.any():
                groups[kind + "s"] = stats(sel)
        s["groups"] = groups
        s["members"] = []
        for k, m in enumerate(self.members, 1):
            sel = self.group == k
            if sel.any():
                s["members"].append({"name": m.name, "kind": m.kind, "thickness": m.thickness,
                                     "max_von_mises": float(vm[sel].max()),
                                     "safety_factor_min": float(mat.yield_strength / max(float(vm[sel].max()), 1e-300))})
        s["structural_mass"] = float(sum(g["mass"] for g in groups.values()))
        # governing values: the worst group (each group's peak is its own 99.9 % area quantile, so a small
        # highly stressed member is not hidden by the much larger skin area)
        s["peak_von_mises"] = max(g["von_mises_p999"] for g in groups.values())
        s["safety_factor"] = min(g["safety_factor"] for g in groups.values())
        s["governing_group"] = min(groups, key=lambda k: groups[k]["safety_factor"])
        s["safety_factor_min"] = float(mat.yield_strength / max(float(vm.max()), 1e-300))
        # deflections: largest anywhere on the skin and the mean over each tip (outermost 2 % of the span)
        skin_nodes = np.unique(st.tris[self.group == 0])
        d = disp[skin_nodes]
        i = int(np.linalg.norm(d, axis=1).argmax())
        s["max_skin_deflection"] = {"dx": float(d[i, 0]), "dy": float(d[i, 1]), "dz": float(d[i, 2]),
                                    "magnitude": float(np.linalg.norm(d[i])), "location": st.nodes[skin_nodes[i]].tolist()}
        y = st.nodes[skin_nodes, 1]
        half = max(abs(y.min()), abs(y.max()))
        tips = {}
        for label, sel in (("right", y >= 0.98 * half), ("left", y <= -0.98 * half)):
            if sel.any() and half > 0:
                m_ = d[sel].mean(0)
                tips[label] = {"dx": float(m_[0]), "dy": float(m_[1]), "dz": float(m_[2]),
                               "magnitude": float(np.linalg.norm(m_)), "y": float(y[sel].mean())}
        s["tip_deflection"] = tips
        return FSIResult(st.nodes, st.tris, self.group.copy(), disp, vm, sf, st.thickness.copy(),
                         [m.name for m in self.members], s, res)

    # -- export ---------------------------------------------------------------------
    def export(self, result: FSIResult, outdir: str, scale: float | None = None, prefix: str = "fsi") -> dict:
        """Colour maps on the undeformed mesh (``<prefix>_von_mises.glb``, ``_safety_factor.glb``,
        ``_displacement.glb``), the deformed mesh coloured by von Mises (``<prefix>_deformed.glb``, deflection
        magnified by ``scale``; default makes the largest deflection 5 % of the airframe size), the
        internal members alone (``<prefix>_internal.glb``) and ``<prefix>_fields.json``."""
        os.makedirs(outdir, exist_ok=True)
        nodes, tris = result.nodes, result.tris
        dmag = np.linalg.norm(result.displacement, axis=1)
        lo, hi = self.geom.bbox
        if scale is None:
            scale = 0.05 * float(np.linalg.norm(hi - lo)) / max(float(dmag.max()), 1e-300)
            scale = float(min(max(scale, 1.0), 1e4))
        vm_mpa = result.von_mises / 1e6
        sf_show = np.minimum(result.safety_factor, 10.0)
        out = export.export_surface(outdir, prefix, nodes, tris, {"von_mises": vm_mpa, "safety_factor": sf_show},
                                    per_face=True, displacement=result.displacement,
                                    meta={"summary": result.summary, "group": result.group.tolist(),
                                          "members": result.members, "deformation_scale": scale,
                                          "safety_factor_display_cap": 10.0})
        out["displacement"] = export.export_surface(outdir, prefix + "_d", nodes, tris, {"displacement": dmag * 1e3},
                                                    per_face=False)["displacement"]
        lo_v, hi_v = export.field_range("von_mises", vm_mpa)
        info = export.FIELD_INFO["von_mises"]
        col = export.colormap(vm_mpa, lo_v, hi_v, info["ramp"])
        path = os.path.join(outdir, f"{prefix}_deformed.glb")
        export.write_glb(path, result.deformed(scale), tris, col, name=f"{prefix}_deformed",
                         extras={"field": "von_mises", "min": lo_v, "max": hi_v, "deformation_scale": scale, **info},
                         per_face=True)
        out["deformed"] = path
        inner = result.group > 0
        if inner.any():
            path = os.path.join(outdir, f"{prefix}_internal.glb")
            export.write_glb(path, result.deformed(0.0), tris[inner], col[inner], name=f"{prefix}_internal",
                             extras={"field": "von_mises", "min": lo_v, "max": hi_v, **info}, per_face=True)
            out["internal"] = path
        return out


def run_fsi(geom: Geometry, load, material="AL7075-T6", skin_thickness: float = 0.0015,
            structure: AirframeStructure | None = None, load_factor: float = 1.0, root_plane=None, hardpoints=(),
            total_mass: float | None = None, mesh_size: float | None = None, backend: str = "auto",
            mapping: str = "nearest", symmetry: bool | None = None, outdir: str | None = None):
    """Whole pipeline in one call.  Returns ``(FSIResult, exported files or None)``."""
    fsi = FSIStress(geom, structure, material, skin_thickness, mesh_size, backend, mapping)
    if root_plane is not None:
        fsi.fix_root(root_plane)
    for hp in hardpoints:
        fsi.add_hardpoint(hp["point"], hp["radius"], hp.get("name"))
    fsi.apply_cfd(load, load_factor, symmetry)
    if total_mass:
        fsi.set_total_mass(total_mass)
    result = fsi.solve()
    files = fsi.export(result, outdir) if outdir else None
    if outdir:
        with open(os.path.join(outdir, "fsi_summary.json"), "w") as f:
            json.dump(result.summary, f, indent=1)
    return result, files


__all__ = ["FSIStress", "FSIResult", "AirframeStructure", "Member", "make_material", "mesh_members", "tie_members",
           "run_fsi"]
