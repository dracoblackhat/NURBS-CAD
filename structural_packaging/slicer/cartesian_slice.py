"""Stage 3a: slice the inner mould line on the Cartesian rib and spar planes.

Every plate is described in its own plane by a level-set field ``material``
(negative where the plate has material):

    material = max( inner mould line,  keep-out_i + clearance_i  for every subsystem )

so subtracting the placed systems is a boolean on the level sets.  Ligaments
narrower than ``min_web_depth`` are removed, the zero contour is traced to
polygons with holes, and each remaining piece is classified (full web, ring
frame, notched web, upper/lower bridge frame, side frame).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..geometry import voxel
from ..geometry.oml_mesh import oml_meshes
from ..geometry.voxel import VoxelGrid
from ..packaging.conformal_packer import PackingResult, _extra_wall
from ..packaging.primitives import RigidShape
from ..schemas import PipelineConfig

_BIG = 1e3


# ---- subsystems as distance functions ----------------------------------------
@dataclass
class Keepout:
    """A placed subsystem: distance to its body and the clearance the structure keeps."""

    item: object
    kind: str                         # "rigid" | "conformal"
    clearance: float                  # wall + service clearance
    centre: np.ndarray | None = None
    shape: RigidShape | None = None   # includes insulation
    grid: VoxelGrid | None = None
    psi: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self.item.name

    def distance(self, P: np.ndarray) -> np.ndarray:
        """Signed distance from points (n,3) to the body surface."""
        if self.kind == "rigid":
            return self.shape.sdf_points(P, self.centre)
        return self.grid.sample(self.psi, P)


def keepouts(cfg: PipelineConfig, packing: PackingResult) -> list[Keepout]:
    out = []
    for sub in packing.report["subsystems"]:
        item = cfg.subsystem(sub["name"])
        clr = item.min_wall_clearance + item.min_service_clearance
        if "position" in sub:
            out.append(Keepout(item, "rigid", clr, centre=np.array(sub["position"], float),
                               shape=RigidShape(item.envelope, _extra_wall(item))))
        else:
            out.append(Keepout(item, "conformal", clr, grid=packing.grid,
                               psi=packing.psi[item.name].astype(float)))
    return out


# ---- plates ---------------------------------------------------------------------
@dataclass
class Piece:
    outer: np.ndarray                 # (n,2) in-plane polygon, counter-clockwise in (u, v)
    holes: list[np.ndarray]
    area: float
    centroid: tuple[float, float]
    role: str
    cut_by: list[str]


@dataclass
class Plate:
    id: str
    family: str                       # "rib" | "spar"
    axis: int                         # normal axis: 0 = YZ plane, 1 = XZ plane
    station: float
    thickness: float
    u: np.ndarray                     # in-plane coordinates (u is y for YZ, x for XZ)
    v: np.ndarray                     # z
    phi: np.ndarray                   # inner mould line level set (nu, nv)
    material: np.ndarray              # plate level set after cuts and clean-up
    sdf: np.ndarray | None = None     # outer mould line signed distance (nu, nv)
    dist: dict = field(default_factory=dict)    # subsystem name -> body distance (nu, nv)
    pieces: list[Piece] = field(default_factory=list)
    removed: list[dict] = field(default_factory=list)
    extra_cut: np.ndarray | None = None   # level set (> 0 removed) of later cuts: stage-5 pockets

    @property
    def iu(self) -> int:
        return 1 if self.axis == 0 else 0

    def to3d(self, uv: np.ndarray, offset: float = 0.0) -> np.ndarray:
        P = np.empty((len(uv), 3))
        P[:, self.axis] = self.station + offset
        P[:, self.iu] = uv[:, 0]
        P[:, 2] = uv[:, 1]
        return P

    def points(self) -> np.ndarray:
        U, V = np.meshgrid(self.u, self.v, indexing="ij")
        return self.to3d(np.column_stack([U.ravel(), V.ravel()]))

    def sample(self, fld: np.ndarray, u: float, v: float) -> float:
        """Bilinear value of an in-plane field at (u, v); +large outside the grid."""
        h = self.u[1] - self.u[0]
        iu, iv = (u - self.u[0]) / h, (v - self.v[0]) / h
        if not (0 <= iu <= len(self.u) - 1 and 0 <= iv <= len(self.v) - 1):
            return _BIG
        return float(ndimage.map_coordinates(fld, [[iu], [iv]], order=1)[0])

    def has_material(self, u: float, v: float, margin: float = 0.0) -> bool:
        """Material at (u, v) and at the four points ``margin`` around it."""
        pts = [(u, v)] + ([(u - margin, v), (u + margin, v), (u, v - margin), (u, v + margin)]
                          if margin > 0 else [])
        return all(self.sample(self.material, a, b) <= 0 for a, b in pts)

    def summary(self) -> dict:
        return {"id": self.id, "family": self.family, "plane": "YZ" if self.axis == 0 else "XZ",
                "station": self.station, "thickness": self.thickness,
                "area": sum(p.area for p in self.pieces),
                "pieces": [{"role": p.role, "area": p.area, "centroid": list(p.centroid),
                            "holes": len(p.holes), "cut_by": p.cut_by} for p in self.pieces],
                "removed": self.removed}


@dataclass
class SlicePlan:
    plates: list[Plate]
    keepouts: list[Keepout]
    resolution: float
    meshes: list = field(default_factory=list)      # OML solids the plan was sliced from

    def family(self, axis: int) -> list[Plate]:
        return [p for p in self.plates if p.axis == axis]


# ---- polygons -------------------------------------------------------------------
def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _centroid(p: np.ndarray) -> tuple[float, float]:
    x, y = p[:, 0], p[:, 1]
    c = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = c.sum() / 2
    return (float(((x + np.roll(x, -1)) * c).sum() / (6 * a)),
            float(((y + np.roll(y, -1)) * c).sum() / (6 * a)))


def _contains(poly: np.ndarray, pt) -> bool:
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = ((y > pt[1]) != (yn > pt[1])) & (
        pt[0] < (xn - x) * (pt[1] - y) / np.where(yn == y, 1e-300, yn - y) + x)
    return bool(cross.sum() % 2)


def _trace(field2d: np.ndarray, u: np.ndarray, v: np.ndarray, tol: float, min_area: float):
    """Zero contour as (outer, holes) polygons in plane coordinates."""
    from skimage import measure
    h = u[1] - u[0]
    outers, holes = [], []
    for c in measure.find_contours(field2d, 0.0, positive_orientation="low"):
        if len(c) < 4 or not np.allclose(c[0], c[-1]):
            continue
        c = measure.approximate_polygon(c, tol / h)[:-1]
        if len(c) < 3:
            continue
        p = np.column_stack([u[0] + c[:, 0] * h, v[0] + c[:, 1] * h])
        a = _signed_area(p)
        if abs(a) < min_area:
            continue
        (outers if a > 0 else holes).append(p)
    out = [(o, []) for o in outers]
    for hole in holes:
        for o, hs in out:
            if _contains(o, hole[0]):
                hs.append(hole)
                break
    return out


# ---- slicing ----------------------------------------------------------------------
def _plane_sdf(meshes, axis: int, station: float, thickness: float, res: float, band: float):
    """Outer mould line level set on the plane: worst of the two plate faces."""
    iu = 1 if axis == 0 else 0
    near = []
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for V, F in meshes:
        c = V[F][:, :, axis]
        sel = (c.max(axis=1) >= station - band) & (c.min(axis=1) <= station + band)
        if not sel.any():
            continue
        cut = (c.max(axis=1) >= station - thickness) & (c.min(axis=1) <= station + thickness)
        if not cut.any():
            continue
        T = V[F[cut]].reshape(-1, 3)
        lo, hi = np.minimum(lo, T.min(axis=0)), np.maximum(hi, T.max(axis=0))
        near.append((V, F[sel]))
    if not near:
        return None
    pad = 4
    nu = int(np.ceil((hi[iu] - lo[iu]) / res)) + 1 + 2 * pad
    nv = int(np.ceil((hi[2] - lo[2]) / res)) + 1 + 2 * pad
    origin, spacing, shape = [0.0] * 3, [res] * 3, [0] * 3
    origin[axis], spacing[axis], shape[axis] = station - thickness / 2, thickness, 2
    origin[iu], shape[iu] = round((lo[iu] // res - pad) * res, 9), nu + 1
    origin[2], shape[2] = round((lo[2] // res - pad) * res, 9), nv + 1
    g = VoxelGrid(tuple(origin), tuple(spacing), tuple(shape))
    sdf = voxel.union_sdf(g, near, band, step=2 * res)
    sdf = sdf.max(axis=axis)                     # (u, v) for both orientations
    return g.axis(iu), g.axis(2), sdf


def _clean(material: np.ndarray, res: float, min_web: float) -> np.ndarray:
    """Remove ligaments narrower than ``min_web`` without moving the other boundaries."""
    mask = material <= 0
    if not mask.any():
        return material
    r = 0.5 * min_web
    core = material < -r           # the level set is distance-like, so this is sub-pixel
    if not core.any():
        return np.full_like(material, 1.0)
    grow = ndimage.distance_transform_edt(~core, sampling=res)
    return np.maximum(material, grow - r - res)


def _classify(plate: Plate, kos: list[Keepout], min_area: float, tol: float):
    res = plate.u[1] - plate.u[0]
    iml = plate.phi <= 0
    iml_lab, _ = ndimage.label(iml)
    mat_lab, n_mat = ndimage.label(plate.material <= 0)
    cutters = {}                                   # parent label -> {name: centroid}
    for ko in kos:
        d = plate.dist.get(ko.name)
        if d is None:
            continue
        inside = (ko.clearance + plate.thickness / 2 - d > 0) & iml
        for lab in np.unique(iml_lab[inside]):
            sel = inside & (iml_lab == lab)
            iu, iv = np.nonzero(sel)
            cutters.setdefault(int(lab), {})[ko.name] = (plate.u[iu].mean(), plate.v[iv].mean())
    parent, count = {}, {}
    for k in range(1, n_mat + 1):
        labs = iml_lab[mat_lab == k]
        parent[k] = int(np.bincount(labs).argmax())
    for outer, holes in _trace(plate.material, plate.u, plate.v, tol, min_area):
        idx = np.clip(np.round((outer - [plate.u[0], plate.v[0]]) / res).astype(int), 1,
                      [len(plate.u) - 2, len(plate.v) - 2])
        near = np.concatenate([mat_lab[idx[:, 0] + di, idx[:, 1] + dj]
                               for di in (-1, 0, 1) for dj in (-1, 0, 1)])
        near = near[near > 0]
        if near.size == 0:
            continue
        k = int(np.bincount(near).argmax())
        area = _signed_area(outer) + sum(_signed_area(h) for h in holes)
        plate.pieces.append(Piece(outer, holes, area, _centroid(outer), "", []))
        plate.pieces[-1]._parent = parent[k]
        count[parent[k]] = count.get(parent[k], 0) + 1
    for p in plate.pieces:
        cut = cutters.get(p._parent, {})
        p.cut_by = sorted(cut)
        if not cut:
            p.role = "full_web"
        elif count[p._parent] == 1:
            p.role = "ring_frame" if p.holes else "notched_web"
        else:
            cu = float(np.mean([c[0] for c in cut.values()]))
            cv = float(np.mean([c[1] for c in cut.values()]))
            du, dv = p.centroid[0] - cu, p.centroid[1] - cv
            if abs(dv) >= abs(du):
                p.role = "upper_bridge" if dv > 0 else "lower_bridge"
            else:
                p.role = "side_frame"
    # parents that lost everything
    for lab, cut in cutters.items():
        if count.get(lab, 0) == 0:
            plate.removed.append({"reason": "no ligament of min_web_depth left",
                                  "cut_by": sorted(cut)})
    plate.pieces.sort(key=lambda p: (round(p.centroid[0], 6), round(p.centroid[1], 6)))


def midsurface_loops(plate: Plate, kos: list[Keepout], min_web: float, extend: float):
    """Plate outline for a shell model: reaches ``extend`` past the outer mould line.

    The shell mid-surface of a web runs to the skin mid-surface, so the outline is
    taken from the OML itself and pushed outward; the mesher trims it on the skin.
    Cut-outs are the same as in the solid plate.  Returns [(outer, holes), ...].
    """
    res = plate.u[1] - plate.u[0]
    material = plate.sdf.copy()
    for ko in kos:
        d = plate.dist.get(ko.name)
        if d is not None:
            material = np.maximum(material, ko.clearance + plate.thickness / 2 - d)
    material = _clean(material, res, min_web)
    if plate.extra_cut is not None:
        material = np.maximum(material, plate.extra_cut)
    inside = plate.sdf <= 0
    idx = ndimage.distance_transform_edt(~inside, sampling=res, return_distances=False,
                                         return_indices=True)
    outward = material[idx[0], idx[1]]           # value of the nearest point inside the OML
    fld = np.maximum(np.where(inside, material, outward), plate.sdf - extend)
    return _trace(fld, plate.u, plate.v, 0.25 * res, (2 * min_web) ** 2)


def slice_structure(cfg: PipelineConfig, packing: PackingResult,
                    base_dir=None, meshes=None) -> SlicePlan:
    """Slice the inner mould line on every rib and spar plane and cut around the systems."""
    st, sg = cfg.slicing, cfg.grid
    meshes = meshes if meshes is not None else oml_meshes(cfg.oml, base_dir)
    lo, hi = voxel.mesh_bounds(meshes)
    kos = keepouts(cfg, packing)
    max_clr = max((k.clearance for k in kos), default=0.0)
    band = sg.skin_thickness + max_clr + st.min_web_depth + 6 * st.resolution
    min_area = (2 * st.min_web_depth) ** 2
    plates = []
    for axis in (0, 1):
        name = "xyz"[axis]
        fam, t = sg.family(name), sg.thickness(name)
        for n, s in enumerate(sg.stations(name, lo[axis], hi[axis])):
            sec = _plane_sdf(meshes, axis, s, t, st.resolution, band)
            if sec is None:
                continue
            u, v, sdf = sec
            # 0.2 resolution of margin keeps the traced outline inside the inner mould line
            phi = sdf + sg.skin_thickness + 0.2 * st.resolution
            if phi.min() >= 0:
                continue
            plate = Plate(f"{fam}_{name}{s:+.3f}".replace(".", "p"), fam, axis, s, t, u, v,
                          phi, phi, sdf=sdf)
            P = plate.points()
            material = phi.copy()
            for ko in kos:
                d = ko.distance(P).reshape(phi.shape)
                cut = ko.clearance + t / 2 - d
                if (cut > 0).any() and ((cut > 0) & (phi <= 0)).any():
                    plate.dist[ko.name] = d
                    material = np.maximum(material, cut)
            plate.material = _clean(material, st.resolution, st.min_web_depth)
            _classify(plate, kos, min_area, 0.2 * st.resolution)
            if plate.pieces or plate.removed:
                plates.append(plate)
    return SlicePlan(plates, kos, st.resolution, meshes)
