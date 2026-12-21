"""Stage 4a: conformal shell mesh of skin, rib/spar webs and mounts in gmsh.

The OML is rebuilt as BREP in gmsh's OpenCascade kernel, every web mid-surface
is trimmed on it, and one boolean fragment makes skin, webs, rib/spar crossings
and mount centrelines share their edges and nodes.

Physical groups
    OML_SKIN       (2D) skin surfaces
    AERO_LOAD      (2D) the same skin surfaces, as the pressure-loaded set
    RIB_SPAR_WEBS  (2D) rib and spar webs
    ROOT_FIX       (1D) clamped trace of the root plane on the skin
    FLANGES_CAPS   (1D) web-to-skin junction lines, carried as cap beams
    JOINT_HUBS     (1D) rib-to-spar crossing lines, carried as joint posts
    SYSTEM_MOUNTS  (1D) hardpoint rails, clevis root bars and cradle edges
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..geometry import voxel
from ..geometry.oml_mesh import fuselage_sections, oml_meshes, wing_sections
from ..schemas import PipelineConfig
from ..schemas.oml import OmlFile
from ..slicer.cartesian_slice import SlicePlan, midsurface_loops

GROUPS = ("OML_SKIN", "FLANGES_CAPS", "JOINT_HUBS", "SYSTEM_MOUNTS", "RIB_SPAR_WEBS",
          "ROOT_FIX", "AERO_LOAD")
# surface kinds / line kinds stored per element
SKIN, RIB, SPAR = 0, 1, 2
CAP_RIB, CAP_SPAR, HUB, RAIL, CLEVIS, CRADLE = 0, 1, 2, 3, 4, 5
LINE_NAMES = ("cap_rib", "cap_spar", "hub", "rail", "clevis", "cradle_edge")


@dataclass
class ShellMesh:
    nodes: np.ndarray                 # (n,3) metres
    tris: np.ndarray                  # (m,6) six-node triangles, 0-based
    tri_kind: np.ndarray              # SKIN / RIB / SPAR
    tri_thickness: np.ndarray
    lines: np.ndarray                 # (k,3) three-node lines: end, middle, end
    line_kind: np.ndarray
    line_dir: np.ndarray              # (k,3) section direction 1 (normal to the line)
    root_nodes: np.ndarray
    mount_nodes: dict = field(default_factory=dict)   # subsystem -> node indices
    mount_kind: dict = field(default_factory=dict)    # subsystem -> how it is attached
    groups: dict = field(default_factory=dict)        # physical group -> entity/element counts
    warnings: list = field(default_factory=list)

    def tri_area_normal(self):
        a, b, c = (self.nodes[self.tris[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(n, axis=1)
        return area, n / (2 * area[:, None] + 1e-300)


# ---- geometry helpers -----------------------------------------------------------
def _corners(loop: np.ndarray, angle_deg: float = 30.0) -> list[int]:
    d1 = loop - np.roll(loop, 1, axis=0)
    d2 = np.roll(loop, -1, axis=0) - loop
    cosang = np.einsum("ij,ij->i", d1, d2) / (
        np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1) + 1e-300)
    idx = list(np.nonzero(cosang < math.cos(math.radians(angle_deg)))[0])
    if len(idx) < 2:                       # smooth loop: split it in two anyway
        idx = sorted(set(idx) | {0, len(loop) // 2})
    return idx


def _loop_curves(occ, pts3d: np.ndarray, loop2d: np.ndarray) -> int:
    """Closed curve loop through the points: splines between corners."""
    tags = [occ.addPoint(*p) for p in pts3d]
    n = len(tags)
    cs = _corners(loop2d)
    curves = []
    for a, b in zip(cs, cs[1:] + [cs[0] + n]):
        seg = [tags[i % n] for i in range(a, b + 1)]
        curves.append(occ.addLine(seg[0], seg[1]) if len(seg) == 2 else occ.addSpline(seg))
    return occ.addCurveLoop(curves)


def _section_wire(occ, loop: np.ndarray, split: int) -> int:
    tags = [occ.addPoint(*p) for p in loop]
    first = occ.addSpline(tags[:split + 1])
    second = occ.addSpline(tags[split:] + [tags[0]])
    return occ.addWire([first, second])


def _build_oml(gmsh, cfg: PipelineConfig, base_dir, ref_meshes) -> list[tuple[int, int]]:
    occ = gmsh.model.occ
    oml = cfg.oml
    vols = []
    if isinstance(oml, OmlFile):
        ents = occ.importShapes(str(oml.resolved(base_dir)))
        occ.synchronize()
        vols = [e for e in ents if e[0] == 3]
        if not vols:
            raise ValueError("the OML file holds no solid; the stress mesh needs a closed body")
        ax = {"x": 0, "y": 1, "z": 2}
        def vec(a):
            v = np.zeros(3)
            v[ax[a[1]]] = 1.0 if a[0] == "+" else -1.0
            return v
        ex, ez = -vec(oml.forward), vec(oml.up)
        rot = np.vstack([ex, np.cross(ez, ex), ez])
        # gmsh may or may not have converted the file units: match the stage-2 OML size
        bb = np.array(gmsh.model.getBoundingBox(-1, -1))
        lo, hi = voxel.mesh_bounds(ref_meshes)
        scale = float(np.linalg.norm(hi - lo) / np.linalg.norm(bb[3:] - bb[:3]))
        m = np.hstack([rot * scale, np.zeros((3, 1))]).ravel().tolist()
        occ.affineTransform(vols, m)
    else:
        for w in oml.wings:
            secs = wing_sections(w)
            le = (len(secs[0]) + 2) // 2 - 1
            wires = [_section_wire(occ, s, le) for s in secs]
            vols += [e for e in occ.addThruSections(wires, makeSolid=True, makeRuled=True)
                     if e[0] == 3]
        if oml.fuselage is not None:
            secs = fuselage_sections(oml.fuselage)
            for end, nxt in ((0, 1), (-1, -2)):     # tiny loops stand in for the apexes
                c = secs[end].mean(axis=0)
                secs[end] = c + 0.02 * (secs[nxt] - secs[nxt].mean(axis=0))
            wires = [_section_wire(occ, s, len(s) // 2) for s in secs]
            # smooth loft: no section edges on the skin for the web planes to graze
            vols += [e for e in occ.addThruSections(wires, makeSolid=True, makeRuled=False)
                     if e[0] == 3]
    if len(vols) > 1:
        out, _ = occ.fuse(vols[:1], vols[1:])
        vols = [e for e in out if e[0] == 3]
    occ.synchronize()
    return vols


def _collapse_short_edges(xyz, tris, lines, tol: float) -> np.ndarray:
    """Node map that merges the two ends of every element edge shorter than ``tol``."""
    parent = np.arange(len(xyz))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]], lines[:, :2]])
    for _ in range(4):
        e = np.array([[find(a), find(b)] for a, b in edges[
            np.linalg.norm(xyz[edges[:, 0]] - xyz[edges[:, 1]], axis=1) < 4 * tol]])
        if len(e) == 0:
            break
        e = e[e[:, 0] != e[:, 1]]
        short = e[np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1) < tol] if len(e) else e
        if len(short) == 0:
            break
        for a, b in short:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(xyz))])


def _remove_caps(xyz, tris, kinds, thick, lines, lkind, ldir, tol: float):
    """Remove triangles whose third node lies almost on the opposite edge.

    The node is inserted into that edge instead: every other element on the
    edge is split in two, so the mesh stays conformal.
    """
    removed = 0
    for _ in range(3):
        P = xyz[tris]
        L = np.stack([np.linalg.norm(P[:, (k + 1) % 3] - P[:, (k + 2) % 3], axis=1)
                      for k in range(3)], axis=1)          # L[:, k] = edge opposite node k
        area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        k = L.argmax(axis=1)
        alt = 2 * area / L[np.arange(len(tris)), k]
        bad = np.nonzero(alt < tol)[0]
        if len(bad) == 0:
            break
        edge_tris: dict[tuple, list] = {}
        for t, tri in enumerate(tris):
            for j in range(3):
                a, b = tri[j], tri[(j + 1) % 3]
                edge_tris.setdefault((min(a, b), max(a, b)), []).append(t)
        edge_lines: dict[tuple, list] = {}
        for i, (a, b) in enumerate(lines):
            edge_lines.setdefault((min(a, b), max(a, b)), []).append(i)
        drop_t, drop_l = set(), set()
        new_t, new_l = [], []
        touched = set()
        for t in bad:
            apex = tris[t, k[t]]
            a, b = tris[t, (k[t] + 1) % 3], tris[t, (k[t] + 2) % 3]
            key = (min(a, b), max(a, b))
            neigh = [u for u in edge_tris[key] if u != t]
            if t in touched or any(u in touched for u in neigh):
                continue                                   # handled on the next pass
            touched.update([t] + neigh)
            drop_t.add(t)
            for u in neigh:
                tri = tris[u]
                d = [v for v in tri if v != a and v != b][0]
                j = list(tri).index(d)
                p, q = tri[(j + 1) % 3], tri[(j + 2) % 3]  # keeps the winding
                drop_t.add(u)
                new_t += [((d, p, apex), kinds[u], thick[u]), ((d, apex, q), kinds[u], thick[u])]
            for i in edge_lines.get(key, []):
                drop_l.add(i)
                p, q = lines[i]
                new_l += [((p, apex), lkind[i], ldir[i]), ((apex, q), lkind[i], ldir[i])]
        if not drop_t:
            break
        removed += len([t for t in bad if t in drop_t])
        keep = np.array([t not in drop_t for t in range(len(tris))])
        tris = np.vstack([tris[keep]] + [np.array([n[0]]) for n in new_t])
        kinds = np.concatenate([kinds[keep], [n[1] for n in new_t]]).astype(kinds.dtype)
        thick = np.concatenate([thick[keep], [n[2] for n in new_t]])
        keep = np.array([i not in drop_l for i in range(len(lines))], bool)
        lines = np.vstack([lines[keep]] + [np.array([n[0]]) for n in new_l]) \
            if len(lines) else lines
        if len(lkind):
            lkind = np.concatenate([lkind[keep], [n[1] for n in new_l]]).astype(lkind.dtype)
            ldir = np.vstack([ldir[keep]] + [np.array([n[2]]) for n in new_l])
    return tris, kinds, thick, lines, lkind, ldir, removed


def remap_corner(elems: np.ndarray, used: np.ndarray) -> np.ndarray:
    return np.searchsorted(used, elems)


def _second_order(xyz, tris, lines):
    """Six-node triangles and three-node lines with straight-edge mid-side nodes."""
    n = len(xyz)
    te = np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=1).reshape(-1, 2)
    all_e = np.sort(np.vstack([te, lines[:, :2]]), axis=1)
    uniq, inv = np.unique(all_e, axis=0, return_inverse=True)
    inv = inv.ravel()
    mid = 0.5 * (xyz[uniq[:, 0]] + xyz[uniq[:, 1]])
    tri6 = np.hstack([tris, n + inv[:len(te)].reshape(-1, 3)])
    line3 = np.column_stack([lines[:, 0], n + inv[len(te):], lines[:, 1]])
    return np.vstack([xyz, mid]), tri6, line3


def _root_station(cfg: PipelineConfig, lo, hi) -> float:
    a = "xy".index(cfg.fea.root_axis)
    if cfg.fea.root_station is not None:
        return cfg.fea.root_station
    if lo[a] < 0 < hi[a]:
        return 0.0
    return float(lo[a] if abs(lo[a]) <= abs(hi[a]) else hi[a])


def build_mesh(cfg: PipelineConfig, plan: SlicePlan, mounts: list[dict],
               base_dir=None, out_dir: str | Path | None = None) -> ShellMesh:
    """Mesh the shell model. ``mounts`` is the mount list of the stage-3 report."""
    import gmsh

    fs, st, sg = cfg.fea, cfg.slicing, cfg.grid
    ref = plan.meshes or oml_meshes(cfg.oml, base_dir)
    lo, hi = voxel.mesh_bounds(ref)
    warnings: list[str] = []
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("structural_packaging")
        occ = gmsh.model.occ
        vols = _build_oml(gmsh, cfg, base_dir, ref)

        # ---- web mid-surfaces, trimmed on the OML
        tools, info = [], []                       # info: ("web", plate) | ("line", kind, sub)
        for plate in plan.plates:
            for outer, holes in midsurface_loops(plate, plan.keepouts, st.min_web_depth,
                                                 3 * plan.resolution):
                loops = [_loop_curves(occ, plate.to3d(l), l) for l in [outer] + holes]
                face = occ.addPlaneSurface(loops)
                cut, _ = occ.intersect([(2, face)], vols, removeObject=True, removeTool=False)
                for e in cut:
                    if e[0] == 2:
                        tools.append(e)
                        info.append(("web", plate))

        # ---- root plane: an existing web, or a plane that only imprints the skin
        ra = "xy".index(fs.root_axis)
        rs = _root_station(cfg, lo, hi)
        root_plate = next((p for p in plan.plates if p.axis == ra
                           and abs(p.station - rs) < 1e-6 and p.pieces), None)
        if root_plate is None:
            pad = 0.05 * float(np.linalg.norm(hi - lo))
            c = [lo[0] - pad, lo[1] - pad, lo[2] - pad]
            d = [hi[0] - lo[0] + 2 * pad, hi[1] - lo[1] + 2 * pad, hi[2] - lo[2] + 2 * pad]
            c[ra], d[ra] = rs, 0.0
            if ra == 0:
                face = occ.addRectangle(0, 0, 0, d[1], d[2])
                occ.rotate([(2, face)], 0, 0, 0, 0, 1, 0, -math.pi / 2)
                occ.rotate([(2, face)], 0, 0, 0, 1, 0, 0, -math.pi / 2)
                occ.translate([(2, face)], rs, c[1], c[2])
            else:
                face = occ.addRectangle(0, 0, 0, d[0], d[2])
                occ.rotate([(2, face)], 0, 0, 0, 1, 0, 0, math.pi / 2)
                occ.translate([(2, face)], c[0], rs, c[2])
            cut, _ = occ.intersect([(2, face)], vols, removeObject=True, removeTool=False)
            for e in cut:
                if e[0] == 2:
                    tools.append(e)
                    info.append(("root_cut", None))

        # ---- mount centrelines
        hard_pts: dict[str, list] = {}
        pins: dict[str, list] = {}
        for m in mounts:
            if not m.get("attached"):
                continue
            if m["type"] == "hardpoint":
                hard_pts[m["subsystem"]] = [list(p) for p in m["points"]]
                axis = "xy".index(m["rail_axis"])
                for a, b in m["rails"]:
                    a, b = np.array(a), np.array(b)
                    stops = sorted({a[axis], b[axis]} | {
                        p[axis] for p in m["points"]
                        if abs(p[1 - axis] - a[1 - axis]) < 1e-6})
                    pts = []
                    for s in stops:
                        q = a.copy()
                        q[axis] = s
                        pts.append(occ.addPoint(*q))
                    for p0, p1 in zip(pts[:-1], pts[1:]):
                        tools.append((1, occ.addLine(p0, p1)))
                        info.append(("line", RAIL, m["subsystem"]))
            elif m["type"] == "clevis":
                a, b = m["root_line"]
                pins[m["subsystem"]] = list(a)
                tools.append((1, occ.addLine(occ.addPoint(*a), occ.addPoint(*b))))
                info.append(("line", CLEVIS, m["subsystem"]))

        out, outmap = occ.fragment(vols, tools)
        occ.synchronize()
        cells = [e for i in range(len(vols)) for e in outmap[i] if e[0] == 3]
        skin = sorted({abs(t) for d, t in gmsh.model.getBoundary(cells, combined=True,
                                                                 oriented=False) if d == 2})
        web_surf: dict[int, object] = {}
        root_cut, line_ents = [], {}
        for (kind, *rest), children in zip(info, outmap[len(vols):]):
            for d, t in children:
                if kind == "web" and d == 2:
                    web_surf[t] = rest[0]
                elif kind == "root_cut" and d == 2:
                    root_cut.append(t)
                elif kind == "line" and d == 1:
                    line_ents[t] = (rest[0], rest[1])
        skin = [s for s in skin if s not in web_surf and s not in root_cut]
        gmsh.model.removeEntities(cells)
        occ.remove(cells)
        if root_cut:
            occ.remove([(2, t) for t in root_cut])
        occ.synchronize()
        if not web_surf:
            raise ValueError("no rib or spar web survived trimming on the OML")

        def curves_of(surfs):
            return {abs(t) for d, t in gmsh.model.getBoundary([(2, s) for s in surfs],
                                                              combined=False, oriented=False)}
        skin_curves = curves_of(skin)
        fam_curves = {RIB: set(), SPAR: set()}
        curve_plate = {}
        for s, plate in web_surf.items():
            cs = curves_of([s])
            fam_curves[RIB if plate.family == "rib" else SPAR] |= cs
            for c in cs:
                curve_plate.setdefault(c, plate)
        web_curves = fam_curves[RIB] | fam_curves[SPAR]
        caps = web_curves & skin_curves
        hubs = (fam_curves[RIB] & fam_curves[SPAR]) - caps
        # ROOT_FIX is the trace of the root plane on the skin; a web in that plane stays elastic
        root_surfs = []
        root_curves = set()
        for c in skin_curves:
            b = gmsh.model.getBoundingBox(1, c)
            if abs(b[ra] - rs) < 1e-5 and abs(b[ra + 3] - rs) < 1e-5:
                root_curves.add(c)

        # ---- cradle edges: free web edges next to a cradled body, in the saddle sector
        kos = {k.name: k for k in plan.keepouts}
        cosa = math.cos(math.radians(st.cradle_half_angle_deg))
        cradle_curves: dict[int, str] = {}
        cradles = [m for m in mounts if m["type"] == "cradle" and m.get("attached")]
        free = web_curves - caps - hubs - set(line_ents)
        mids = {}
        for c in free:
            lo_p, hi_p = gmsh.model.getParametrizationBounds(1, c)
            mids[c] = np.array(gmsh.model.getValue(1, c, [0.5 * (lo_p[0] + hi_p[0])]))
        for m in cradles:
            ko, centre = kos[m["subsystem"]], np.array(m["position"])
            reach = ko.clearance + sg.rib_thickness + 3 * plan.resolution
            for c, p in mids.items():
                plate = curve_plate[c]
                if plate.id != m["plate"]:
                    continue
                r = p - centre
                if ko.distance(p[None])[0] <= reach and -r[2] >= cosa * np.linalg.norm(r):
                    cradle_curves[c] = m["subsystem"]

        # ---- physical groups
        def group(dim, tags, name):
            if tags:
                gmsh.model.addPhysicalGroup(dim, sorted(tags), name=name)
        mount_curves = set(line_ents) | set(cradle_curves)
        group(2, skin, "OML_SKIN")
        group(2, skin, "AERO_LOAD")
        group(2, list(web_surf), "RIB_SPAR_WEBS")
        group(1, caps, "FLANGES_CAPS")
        group(1, hubs, "JOINT_HUBS")
        group(1, mount_curves, "SYSTEM_MOUNTS")
        group(2, root_surfs, "ROOT_FIX")
        group(1, root_curves, "ROOT_FIX")

        # ---- mesh
        gmsh.option.setNumber("Mesh.MeshSizeMax", fs.mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", fs.mesh_size_min)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 6)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("General.NumThreads", 1)        # keeps the mesh reproducible
        gmsh.model.mesh.generate(2)
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.write(str(Path(out_dir) / "structure.msh"))

        # ---- extract
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = xyz.reshape(-1, 3)
        lookup = np.zeros(int(tags.max()) + 1, np.int64)
        lookup[tags.astype(np.int64)] = np.arange(len(tags))

        def elems(dim, tag, etype, nn):
            types, _, nodes = gmsh.model.mesh.getElements(dim, tag)
            for t, nd in zip(types, nodes):
                if t == etype:
                    return lookup[nd.astype(np.int64)].reshape(-1, nn)
            return np.zeros((0, nn), np.int64)

        tris, kinds, thick = [], [], []
        for s in skin:
            e = elems(2, s, 2, 3)
            tris.append(e)
            kinds.append(np.full(len(e), SKIN))
            thick.append(np.full(len(e), sg.skin_thickness))
        root_node_list = []
        for s, plate in web_surf.items():
            e = elems(2, s, 2, 3)
            tris.append(e)
            kinds.append(np.full(len(e), RIB if plate.family == "rib" else SPAR))
            thick.append(np.full(len(e), plate.thickness))
        lines, lkind, ldir = [], [], []
        mount_nodes: dict[str, list] = {}

        def add_lines(c, kind, direction):
            e = elems(1, c, 1, 2)
            lines.append(e)
            lkind.append(np.full(len(e), kind))
            ldir.append(np.repeat(np.asarray(direction, float)[None], len(e), axis=0))
            return e

        for c in sorted(caps):
            plate = curve_plate[c]
            d = np.zeros(3)
            d[plate.axis] = 1.0
            add_lines(c, CAP_RIB if plate.family == "rib" else CAP_SPAR, d)
        for c in sorted(hubs):
            add_lines(c, HUB, (1.0, 0.0, 0.0))
        for c, (kind, sub) in sorted(line_ents.items()):
            b = gmsh.model.getBoundingBox(1, c)
            along = int(np.argmax(np.abs(np.subtract(b[3:], b[:3]))))
            add_lines(c, kind, (0.0, 0.0, 1.0) if along != 2 else (1.0, 0.0, 0.0))
        for c, sub in sorted(cradle_curves.items()):
            e = elems(1, c, 1, 2)
            mount_nodes.setdefault(sub, []).append(e.ravel())
        for c in sorted(root_curves):
            root_node_list.append(elems(1, c, 1, 2).ravel())

        tris = np.vstack(tris)
        lines = np.vstack(lines) if lines else np.zeros((0, 2), np.int64)
        kinds, thick = np.concatenate(kinds), np.concatenate(thick)
        lkind = np.concatenate(lkind) if lkind else np.zeros(0, np.int64)
        ldir = np.vstack(ldir) if ldir else np.zeros((0, 3))
        # the boolean leaves sub-millimetre edges where planes graze skin edges:
        # collapse them, then compact the numbering and add mid-side nodes
        merge = _collapse_short_edges(xyz, tris, lines, 0.3 * fs.mesh_size_min)
        tris, lines = merge[tris], merge[lines]
        keep_t = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        keep_l = lines[:, 0] != lines[:, 1]
        dropped = int((~keep_t).sum() + (~keep_l).sum())
        tris, kinds, thick = tris[keep_t], kinds[keep_t], thick[keep_t]
        lines, lkind, ldir = lines[keep_l], lkind[keep_l], ldir[keep_l]
        tris, kinds, thick, lines, lkind, ldir, caps_removed = _remove_caps(
            xyz, tris, kinds, thick, lines, lkind, ldir, 0.1 * fs.mesh_size_min)
        dropped += caps_removed
        # a cap needs a web edge and a skin edge under it (plane traces left where a
        # keep-out removed the web are not caps)
        in_web = np.zeros(len(xyz), bool)
        in_web[tris[kinds != SKIN].ravel()] = True
        in_skin = np.zeros(len(xyz), bool)
        in_skin[tris[kinds == SKIN].ravel()] = True
        joint = in_web & in_skin
        keep_l = (lkind > CAP_SPAR) | (joint[lines[:, 0]] & joint[lines[:, 1]])
        lines, lkind, ldir = lines[keep_l], lkind[keep_l], ldir[keep_l]
        used = np.unique(np.concatenate([tris.ravel(), lines.ravel()]))
        remap = -np.ones(len(xyz), np.int64)
        remap[used] = np.arange(len(used))
        remap = remap[merge]                       # original gmsh index -> final corner node
        nodes, tri6, line3 = _second_order(xyz[used], remap_corner(tris, used),
                                           remap_corner(lines, used))
        mesh = ShellMesh(
            nodes, tri6, kinds, thick, line3, lkind, ldir,
            np.unique(remap[np.concatenate(root_node_list)]) if root_node_list
            else np.zeros(0, np.int64), warnings=warnings)
        mesh.root_nodes = mesh.root_nodes[mesh.root_nodes >= 0]
        # mid-side nodes on the root plane are clamped too
        on_root = np.zeros(len(nodes), bool)
        on_root[mesh.root_nodes] = True
        skin6 = tri6[kinds == SKIN]
        mids = np.concatenate([
            skin6[:, 3 + k][on_root[skin6[:, k]] & on_root[skin6[:, (k + 1) % 3]]
                            & (np.abs(nodes[skin6[:, 3 + k], ra] - rs) < 1e-6)]
            for k in range(3)])
        mesh.root_nodes = np.unique(np.concatenate([mesh.root_nodes, mids]))
        if dropped:
            mesh.groups["_collapsed_elements"] = dropped

        # ---- attachment nodes of every subsystem
        from scipy.spatial import cKDTree
        tree = cKDTree(nodes)
        for sub, arrs in mount_nodes.items():
            ids = np.unique(remap[np.concatenate(arrs)])
            mesh.mount_nodes[sub] = ids[ids >= 0]
            mesh.mount_kind[sub] = "cradle"
        for sub, pts in hard_pts.items():
            rail_nodes = np.unique(mesh.lines[mesh.line_kind == RAIL].ravel())
            if len(rail_nodes):
                # the bosses stand one standoff above the rail centreline
                _, i = cKDTree(nodes[rail_nodes]).query(np.array(pts))
                mesh.mount_nodes[sub] = np.unique(rail_nodes[i])
                mesh.mount_kind[sub] = "hardpoint"
        for sub, pin in pins.items():
            _, i = tree.query(np.array(pin))
            mesh.mount_nodes[sub] = np.array([i])
            mesh.mount_kind[sub] = "clevis"

        collapsed = mesh.groups.get("_collapsed_elements", 0)
        mesh.groups = {
            "OML_SKIN": {"dim": 2, "entities": len(skin),
                         "elements": int((mesh.tri_kind == SKIN).sum())},
            "AERO_LOAD": {"dim": 2, "entities": len(skin),
                          "elements": int((mesh.tri_kind == SKIN).sum())},
            "RIB_SPAR_WEBS": {"dim": 2, "entities": len(web_surf),
                              "elements": int((mesh.tri_kind != SKIN).sum())},
            "FLANGES_CAPS": {"dim": 1, "entities": len(caps),
                             "elements": int((mesh.line_kind <= CAP_SPAR).sum())},
            "JOINT_HUBS": {"dim": 1, "entities": len(hubs),
                           "elements": int((mesh.line_kind == HUB).sum())},
            "SYSTEM_MOUNTS": {"dim": 1, "entities": len(mount_curves),
                              "elements": int((mesh.line_kind >= RAIL).sum()),
                              "attachment_nodes": {k: int(len(v))
                                                   for k, v in sorted(mesh.mount_nodes.items())}},
            "collapsed_sliver_elements": collapsed,
            "ROOT_FIX": {"dim": 2 if root_surfs else 1,
                         "entities": len(root_surfs) or len(root_curves),
                         "nodes": int(len(mesh.root_nodes)),
                         "plane": f"{fs.root_axis} = {rs:g}"},
        }
        if len(mesh.root_nodes) == 0:
            raise ValueError(f"the root plane {fs.root_axis} = {rs:g} does not cut the structure")
        return mesh
    finally:
        gmsh.model.remove() if gmsh.model.list() else None
        if own:
            gmsh.finalize()
