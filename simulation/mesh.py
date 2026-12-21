"""Quadratic tetrahedral meshing of a solid (gmsh), with the boundary triangles of every CAD
face so that loads and supports can be applied to faces picked in the model."""
from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass, field

import numpy as np

from part_studio import kernel as k

_LOCK = threading.Lock()       # gmsh has one global model


class MeshError(RuntimeError):
    pass


@dataclass
class TetMesh:
    nodes: np.ndarray                 # (N, 3) mm
    tets: np.ndarray                  # (E, 10) node indices, gmsh ordering
    face_tris: dict = field(default_factory=dict)     # index of the CAD face -> (T, 6) boundary triangles
    size: float = 0.0

    @property
    def corner_nodes(self):
        return np.unique(self.tets[:, :4])

    def boundary(self) -> np.ndarray:
        return np.vstack([t for t in self.face_tris.values() if len(t)]) if self.face_tris else np.zeros((0, 6), int)

    def volume(self) -> float:
        p = self.nodes[self.tets[:, :4]]
        return float(np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])).sum() / 6)


def mesh_shape(shape, size: float | None = None, min_size: float | None = None, curvature: int = 12,
               max_elements: int = 60_000, refine: dict | None = None) -> TetMesh:
    """Mesh one solid with 10-node tetrahedra.

    ``size`` is the target element size in mm (default: 1/12 of the bounding-box diagonal);
    ``curvature`` the number of elements per full circle on curved faces; ``refine`` maps CAD
    face indices to a local size."""
    try:
        import gmsh
    except (ImportError, OSError) as e:
        raise MeshError(f"meshing needs the gmsh package (pip install gmsh): {e}") from e
    from OCP.BRepTools import BRepTools
    solids = k.solids(shape)
    if len(solids) != 1:
        raise MeshError(f"simulation needs exactly one solid body (got {len(solids)})")
    lo, hi = k.bbox(shape)
    diag = float(np.linalg.norm(hi - lo))
    size = float(size) if size else diag / 12
    if size <= 0:
        raise MeshError("mesh size must be positive")
    cad_faces = k.faces(shape)
    cad = [(k.center(f), k.area(f)) for f in cad_faces]
    with _LOCK, tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "body.brep")
        BRepTools.Write_s(shape, path)
        started = not gmsh.isInitialized()
        if started:
            gmsh.initialize(interruptible=False) if "interruptible" in gmsh.initialize.__code__.co_varnames else gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("body")
            gmsh.model.occ.importShapes(path)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            gmsh.option.setNumber("Mesh.MeshSizeMin", float(min_size) if min_size else size / 20)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", int(curvature))
            gmsh.option.setNumber("Mesh.ElementOrder", 2)
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            surfaces = [tag for _, tag in gmsh.model.getEntities(2)]
            # match gmsh surfaces to CAD faces by centroid and area
            owner, used = {}, set()
            for tag in surfaces:
                c, a = np.array(gmsh.model.occ.getCenterOfMass(2, tag)), gmsh.model.occ.getMass(2, tag)
                best = min((i for i in range(len(cad)) if i not in used),
                           key=lambda i: np.linalg.norm(cad[i][0] - c) + abs(cad[i][1] - a) ** 0.5, default=None)
                if best is not None:
                    owner[tag] = best
                    used.add(best)
            if refine:
                fields = []
                for face_index, local in refine.items():
                    tags = [t for t, i in owner.items() if i == int(face_index)]
                    if not tags:
                        continue
                    d = gmsh.model.mesh.field.add("Distance")
                    gmsh.model.mesh.field.setNumbers(d, "SurfacesList", tags)
                    gmsh.model.mesh.field.setNumber(d, "Sampling", 40)
                    th = gmsh.model.mesh.field.add("Threshold")
                    gmsh.model.mesh.field.setNumber(th, "InField", d)
                    gmsh.model.mesh.field.setNumber(th, "SizeMin", float(local))
                    gmsh.model.mesh.field.setNumber(th, "SizeMax", size)
                    gmsh.model.mesh.field.setNumber(th, "DistMin", float(local))
                    gmsh.model.mesh.field.setNumber(th, "DistMax", 4 * size)
                    fields.append(th)
                if fields:
                    m = gmsh.model.mesh.field.add("Min")
                    gmsh.model.mesh.field.setNumbers(m, "FieldsList", fields)
                    gmsh.model.mesh.field.setAsBackgroundMesh(m)
            try:
                gmsh.model.mesh.generate(3)
            except Exception as e:
                raise MeshError(f"meshing failed: {e}") from e
            tags, coords, _ = gmsh.model.mesh.getNodes()
            index = np.full(int(tags.max()) + 1, -1, int)
            index[tags.astype(int)] = np.arange(len(tags))
            nodes = coords.reshape(-1, 3)
            et, _, en = gmsh.model.mesh.getElements(3)
            tets = [index[n.astype(int)].reshape(-1, 10) for t, n in zip(et, en) if t == 11]
            if not tets:
                raise MeshError("the mesher produced no tetrahedra (is the body a valid closed solid?)")
            tets = np.vstack(tets)
            if len(tets) > max_elements:
                raise MeshError(f"the mesh has {len(tets)} elements, above the limit of {max_elements}: "
                                "use a larger mesh size or raise max_elements")
            face_tris = {}
            for tag in surfaces:
                st, _, sn = gmsh.model.mesh.getElements(2, tag)
                tri = [index[n.astype(int)].reshape(-1, 6) for t, n in zip(st, sn) if t == 9]
                if tri and tag in owner:
                    face_tris[owner[tag]] = np.vstack(tri)
        finally:
            gmsh.model.remove()
            if started:
                gmsh.finalize()
    # drop nodes not used by a tetrahedron and renumber
    usedn = np.unique(tets)
    remap = np.full(len(nodes), -1, int)
    remap[usedn] = np.arange(len(usedn))
    return TetMesh(nodes[usedn], remap[tets], {i: remap[t] for i, t in face_tris.items()}, size)
