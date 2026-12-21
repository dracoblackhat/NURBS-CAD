"""Design domains of the rib and spar plates, and their loads from the stage-4 solution.

Each plate is optimised in its own plane. Its density grid holds a cell only
where the baseline plate is solid on every sample, so the inner mould line and
all subsystem keep-outs (with clearance) are excluded by construction. Cells
on the stage-4 interfaces are frozen solid:

    FLANGES_CAPS    band along the inner mould line, where the cap joins the skin
    JOINT_HUBS      band along every rib/spar crossing
    SYSTEM_MOUNTS   cradle rims, hardpoint rail ends, clevis roots
    ROOT_FIX        lugs where the clamped root plane meets the skin

OML_SKIN is not part of any plate and is left as built.

Loads are the in-plane forces the baseline web carries in the stage-4
solution: the shell displacements are interpolated to the plate grid, turned
into nodal forces with the solid-plate stiffness, and kept on the frozen
interface nodes, where the skin, crossing webs and mounts act. Each connected
piece is put in exact equilibrium and held statically determinate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..mesh.gmsh_model import SKIN, _root_station
from ..geometry import voxel
from ..schemas import PipelineConfig
from ..slicer.cartesian_slice import Plate, SlicePlan
from . import fem

GROUP_BITS = {"FLANGES_CAPS": 1, "JOINT_HUBS": 2, "SYSTEM_MOUNTS": 4, "ROOT_FIX": 8}


@dataclass
class FeaData:
    """What stage 5 needs from stage 4."""

    nodes: np.ndarray                 # expanded 3D nodes
    mid_nodes: np.ndarray
    mid_tris: np.ndarray
    shell_kind: np.ndarray
    cases: list[str]
    U: dict                           # case -> (n, 3)
    required_sf: dict                 # case -> required safety factor

    @classmethod
    def from_result(cls, res: dict) -> "FeaData":
        mesh, s = res["mesh"], res["summary"]
        names = [c["name"] for c in s["cases"]]
        return cls(np.asarray(res["nodes"], float), mesh.nodes, mesh.tris, mesh.tri_kind, names,
                   {n: np.asarray(res["fields"][n]["U"], float) for n in names},
                   {c["name"]: c["required_safety_factor"] for c in s["cases"]})

    @classmethod
    def load(cls, directory) -> "FeaData":
        import json
        from pathlib import Path
        d = Path(directory)
        s = json.loads((d / "fea_summary.json").read_text())
        z = np.load(d / "fea_results.npz")
        names = [c["name"] for c in s["cases"]]
        return cls(z["nodes"].astype(float), z["mid_nodes"].astype(float), z["mid_tris"],
                   z["shell_kind"], names, {n: z[f"{n}__U"].astype(float) for n in names},
                   {c["name"]: c["required_safety_factor"] for c in s["cases"]})


@dataclass
class PlateDomain:
    plate_id: str
    family: str
    axis: int
    station: float
    thickness: float
    h: float
    u0: float                         # coordinates of grid node (0, 0)
    v0: float
    active: np.ndarray                # (nx, ny) cells that exist
    groups: np.ndarray                # (nx, ny) uint8 bit mask of frozen groups
    frozen: np.ndarray                # (nx, ny) non-design solid
    build: tuple[int, int] | None     # in-plane build axis (0 = u, 1 = v) and sign
    cells: np.ndarray = None          # (ne, 2)
    edof: np.ndarray = None           # (ne, 8)
    node_ij: np.ndarray = None        # (nn, 2)
    fixed: np.ndarray = None          # pinned dofs
    cases: list[str] = field(default_factory=list)
    loads: np.ndarray = None          # (ncase, ndof) N
    allowable: np.ndarray = None      # (ncase,) Pa: yield / required safety factor
    info: dict = field(default_factory=dict)

    @property
    def design(self) -> np.ndarray:
        return self.active & ~self.frozen

    def centres(self):
        nx, ny = self.active.shape
        return (self.u0 + (np.arange(nx) + 0.5) * self.h,
                self.v0 + (np.arange(ny) + 0.5) * self.h)


def _block(fld: np.ndarray, k: int, nx: int, ny: int, how: str) -> np.ndarray:
    """Reduce the (k+1)^2 fine samples of every coarse cell."""
    win = np.lib.stride_tricks.sliding_window_view(fld[:nx * k + 1, :ny * k + 1],
                                                   (k + 1, k + 1))[::k, ::k]
    return win.max(axis=(-1, -2)) if how == "max" else win.mean(axis=(-1, -2))


def _disc(uc, vc, p, r):
    return (uc[:, None] - p[0]) ** 2 + (vc[None, :] - p[1]) ** 2 <= r * r


def _geometry(cfg: PipelineConfig, plan: SlicePlan, plate: Plate, mounts: list[dict],
              root: tuple[int, float]) -> PlateDomain | None:
    ts, res = cfg.topopt, plan.resolution
    k = max(1, int(round((ts.cell_size or 2 * res) / res)))
    while True:
        nx, ny = (len(plate.u) - 1) // k, (len(plate.v) - 1) // k
        if nx < 2 or ny < 2:
            return None
        active = _block(plate.material, k, nx, ny, "max") <= 0
        if active.sum() <= ts.max_elements:
            break
        k += 1
    # cells that touch only at a corner would form a hinge: open such contacts
    while True:
        d1 = active[:-1, :-1] & active[1:, 1:] & ~active[1:, :-1] & ~active[:-1, 1:]
        d2 = active[1:, :-1] & active[:-1, 1:] & ~active[:-1, :-1] & ~active[1:, 1:]
        if not (d1.any() or d2.any()):
            break
        active[1:, 1:][d1] = False
        active[:-1, 1:][d2] = False
    if active.sum() < 16:
        return None
    h = k * res
    dom = PlateDomain(plate.id, plate.family, plate.axis, plate.station, plate.thickness, h,
                      float(plate.u[0]), float(plate.v[0]), active,
                      np.zeros(active.shape, np.uint8), np.zeros(active.shape, bool), None)
    uc, vc = dom.centres()
    groups = dom.groups
    pad = max(ts.mount_pad, 1.5 * h)

    # FLANGES_CAPS: band along the inner mould line
    phi = _block(plate.phi, k, nx, ny, "mean")
    near_skin = phi > -(max(ts.rim_width, h) + 0.5 * h)
    groups[near_skin] |= GROUP_BITS["FLANGES_CAPS"]

    # JOINT_HUBS: crossings with the plates of the other family that have material there
    half = max(0.5 * ts.hub_width, 0.5 * h + 1e-9)
    for other in plan.plates:
        if other.axis == plate.axis or not other.pieces:
            continue
        cols = np.nonzero(np.abs(uc - other.station) <= half)[0]
        if len(cols) == 0:
            continue
        ho = other.u[1] - other.u[0]
        iu = np.full(ny, (plate.station - other.u[0]) / ho)
        iv = (vc - other.v[0]) / ho
        there = ndimage.map_coordinates(other.material, [iu, iv], order=1, cval=1.0) <= 0
        for c in cols:
            groups[c, there] |= GROUP_BITS["JOINT_HUBS"]

    # SYSTEM_MOUNTS
    for m in mounts:
        if not m.get("attached", True):
            continue
        if m["type"] == "cradle" and m.get("plate") == plate.id and m["subsystem"] in plate.dist:
            ko = next(q for q in plan.keepouts if q.name == m["subsystem"])
            d = _block(plate.dist[m["subsystem"]], k, nx, ny, "mean")
            groups[d < ko.clearance + plate.thickness / 2 + pad] |= GROUP_BITS["SYSTEM_MOUNTS"]
        elif m["type"] == "hardpoint" and plate.id in m.get("plates", []):
            for rail in m.get("rails", []):
                p = min(rail, key=lambda q: abs(q[plate.axis] - plate.station))
                groups[_disc(uc, vc, (p[plate.iu], p[2]), pad)] |= GROUP_BITS["SYSTEM_MOUNTS"]
        elif m["type"] == "clevis" and m.get("plate") == plate.id and m.get("root_line"):
            p = m["root_line"][1]
            groups[_disc(uc, vc, (p[plate.iu], p[2]), pad)] |= GROUP_BITS["SYSTEM_MOUNTS"]

    # ROOT_FIX lugs: where the root plane meets the skin
    ra, rs = root
    if plate.iu == ra:
        lug = (np.abs(uc - rs) <= pad)[:, None] & (phi > -(2 * pad + h))
        groups[lug] |= GROUP_BITS["ROOT_FIX"]
    elif plate.axis == ra and abs(plate.station - rs) < 1e-6:
        groups[near_skin] |= GROUP_BITS["ROOT_FIX"]

    groups[~active] = 0
    dom.frozen = groups > 0
    dom.cells, dom.edof, dom.node_ij = fem.grid_mesh(active)

    b = np.asarray(cfg.manufacturing.build_direction, float)
    inplane = np.array([b[plate.iu], b[2]])
    use = ts.overhang_filter if ts.overhang_filter is not None else cfg.manufacturing.uses_additive
    if use and np.linalg.norm(inplane) > 0.5:
        a = int(np.argmax(np.abs(inplane)))
        dom.build = (a, 1 if inplane[a] > 0 else -1)
        off = abs(inplane[1 - a]) / np.linalg.norm(inplane)
        if off > 0.26:
            dom.info["warning"] = "build direction is not along a plate axis; nearest axis used"
    return dom


def _plate_displacements(plate: Plate, fea: FeaData, tree):
    """Linear triangles of the plate's stage-4 web elements with in-plane displacements.

    Returns the points (n, 2), their displacements (ncase, n, 2) and the
    triangles (m, 3): each six-node shell element gives four.
    """
    on = (fea.shell_kind != SKIN) & \
        (np.abs(fea.mid_nodes[fea.mid_tris[:, :3]][:, :, plate.axis] - plate.station).max(axis=1)
         < 1e-5)
    tri6 = fea.mid_tris[on]
    if len(tri6) == 0:
        return None
    ids, inv = np.unique(tri6, return_inverse=True)
    tri6 = inv.reshape(tri6.shape)
    X = fea.mid_nodes[ids]
    off = np.zeros(3)
    off[plate.axis] = plate.thickness / 2
    (d0, i0), (d1, i1) = tree.query(X - off), tree.query(X + off)
    ok = (d0 < 2e-4) & (d1 < 2e-4)                  # both faces of the expanded shell found
    sub = np.concatenate([tri6[:, [0, 3, 5]], tri6[:, [3, 1, 4]], tri6[:, [5, 4, 2]],
                          tri6[:, [3, 4, 5]]])
    sub = sub[ok[sub].all(axis=1)]
    if len(sub) == 0:
        return None
    disp = np.stack([0.5 * (fea.U[n][i0] + fea.U[n][i1])[:, [plate.iu, 2]] for n in fea.cases])
    return X[:, [plate.iu, 2]], disp, sub


def _interpolate(pts, disp, tris, xy):
    """Piecewise-linear displacement at ``xy``; outside the mesh, the linear field of the
    nearest triangle is continued, which adds no strain of its own."""
    from scipy.spatial import cKDTree
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = np.abs(area2) > 1e-14
    tris, a, b, c, area2 = tris[good], a[good], b[good], c[good], area2[good]
    flip = area2 < 0
    tris = np.where(flip[:, None], tris[:, [0, 2, 1]], tris)
    b2, c2 = np.where(flip[:, None], c, b), np.where(flip[:, None], b, c)
    b, c, area2 = b2, c2, np.abs(area2)
    # containing triangle among the nearest centroids; none contains it: outside the mesh
    k = min(12, len(tris))
    _, near = cKDTree((a + b + c) / 3).query(xy, k=k)
    near = near.reshape(len(xy), k)
    t = near[:, 0].copy()
    w = np.zeros((len(xy), 3))
    miss = np.ones(len(xy), bool)
    for j in range(k):
        tj = near[:, j]
        p = xy - a[tj]
        l1 = (p[:, 0] * (c[tj, 1] - a[tj, 1]) - p[:, 1] * (c[tj, 0] - a[tj, 0])) / area2[tj]
        l2 = (p[:, 1] * (b[tj, 0] - a[tj, 0]) - p[:, 0] * (b[tj, 1] - a[tj, 1])) / area2[tj]
        wj = np.stack([1 - l1 - l2, l1, l2], axis=1)
        take = (miss & (wj.min(axis=1) >= -1e-9)) if j else np.ones(len(xy), bool)
        inside = wj.min(axis=1) >= -1e-9
        w[take], t[take] = wj[take], tj[take]
        miss &= ~inside
    return np.einsum("nk,cnkd->cnd", w, disp[:, tris[t]]), miss


def _loads(cfg: PipelineConfig, dom: PlateDomain, plate: Plate, fea: FeaData, tree) -> None:
    mat = cfg.material
    nn = len(dom.node_ij)
    ndof = 2 * nn
    xy = np.column_stack([dom.u0 + dom.node_ij[:, 0] * dom.h, dom.v0 + dom.node_ij[:, 1] * dom.h])
    dom.cases = list(fea.cases)
    dom.allowable = np.array([mat.yield_strength / fea.required_sf[c] for c in fea.cases])
    dom.loads = np.zeros((len(fea.cases), ndof))
    dom.fixed = np.zeros(0, np.int64)

    # connected pieces (corner-only contacts were opened, so pieces share no node)
    lab, ncomp = ndimage.label(dom.active)
    ecomp = lab[dom.cells[:, 0], dom.cells[:, 1]]
    ncomp_node = np.zeros(nn, np.int64)
    ncomp_node[dom.edof[:, 0::2] // 2] = ecomp[:, None]
    efrozen = dom.frozen[dom.cells[:, 0], dom.cells[:, 1]]
    interface = np.zeros(nn, bool)
    interface[(dom.edof[efrozen][:, 0::2] // 2).ravel()] = True

    got = _plate_displacements(plate, fea, tree)
    F = np.zeros((len(fea.cases), nn, 2))
    if got is not None:
        Un, outside = _interpolate(*got, xy)
        K = fem.assemble(dom.edof, fem.q4_stiffness(mat.poisson_ratio),
                         np.full(len(dom.cells), mat.youngs_modulus * dom.thickness), ndof)
        F = (K @ Un.reshape(len(fea.cases), ndof).T).T
        # the stage-4 model says nothing about plate regions it did not mesh
        F = F.reshape(len(fea.cases), nn, 2) * (interface & ~outside)[None, :, None]
        # ... so those regions stay as built
        nout = np.zeros((dom.active.shape[0] + 1, dom.active.shape[1] + 1), bool)
        nout[dom.node_ij[outside, 0], dom.node_ij[outside, 1]] = True
        cout = nout[:-1, :-1] | nout[1:, :-1] | nout[:-1, 1:] | nout[1:, 1:]
        cout = ndimage.binary_dilation(cout, iterations=2) & dom.active
        dom.frozen |= cout
        dom.info["cells_outside_fea_mesh"] = int(cout.sum())
    else:
        dom.info["warning"] = "no stage-4 web elements on this plate; kept as built"

    fixed, raw, imbalance = [], 0.0, 0.0
    comp_load = np.zeros(ncomp + 1)
    for c in range(1, ncomp + 1):
        nodes = np.nonzero(ncomp_node == c)[0]
        load = nodes[interface[nodes]]
        if len(load) >= 3:
            r = xy[load] - xy[load].mean(axis=0)
            A = np.zeros((3, 2 * len(load)))
            A[0, 0::2] = 1
            A[1, 1::2] = 1
            A[2, 0::2], A[2, 1::2] = -r[:, 1], r[:, 0]
            G = np.linalg.pinv(A @ A.T)
            for q in range(len(fea.cases)):
                f = F[q, load].ravel()
                R = A @ f
                raw += np.abs(f).sum()
                imbalance += np.hypot(R[0], R[1])
                F[q, load] = (f - A.T @ (G @ R)).reshape(-1, 2)
            comp_load[c] = np.abs(F[:, load]).sum()
        else:
            F[:, nodes] = 0.0
            load = nodes
        # statically determinate support: one node held, a far node held across the line
        a = load[np.argmin(xy[load, 0] + 1e-3 * xy[load, 1])]
        far = load[np.argmax(((xy[load] - xy[a]) ** 2).sum(axis=1))]
        d = np.abs(xy[far] - xy[a])
        fixed += [2 * a, 2 * a + 1, 2 * far + (1 if d[0] >= d[1] else 0)]
    dom.loads = F.reshape(len(fea.cases), ndof)
    dom.fixed = np.unique(np.array(fixed, np.int64))

    # pieces that carry no load, or have almost no design freedom, stay as built
    top = comp_load.max()
    design = dom.design
    for c in range(1, ncomp + 1):
        sel = lab == c
        if comp_load[c] <= 1e-9 * max(top, 1e-30) or (sel & design).sum() < 24:
            dom.frozen |= sel
    dom.info.update({
        "components": int(ncomp),
        "load_imbalance_removed": float(imbalance / raw) if raw > 0 else 0.0,
        "peak_nodal_force": float(np.abs(dom.loads).max()),
    })


def build_domains(cfg: PipelineConfig, plan: SlicePlan, mounts: list[dict],
                  fea: FeaData) -> list[PlateDomain]:
    """One design domain per rib and spar plate that has material."""
    from scipy.spatial import cKDTree
    lo, hi = voxel.mesh_bounds(plan.meshes)
    root = ("xy".index(cfg.fea.root_axis), _root_station(cfg, lo, hi))
    tree = cKDTree(fea.nodes)
    out = []
    for plate in plan.plates:
        if not plate.pieces:
            continue
        dom = _geometry(cfg, plan, plate, mounts, root)
        if dom is None:
            continue
        _loads(cfg, dom, plate, fea, tree)
        out.append(dom)
    return out
