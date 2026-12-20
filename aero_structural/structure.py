"""Airframe stress analysis: thin-shell model of the CAD skin under mapped
aerodynamic loads, with supports or inertia relief (free flight)."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from .fem import calculix
from .fem.shell import ShellModel
from .geometry import Geometry
from .loads import SurfaceLoad, map_to_shell
from .materials import get_material

G0 = 9.80665


def mesh_shell(geom: Geometry, size: float | None = None, min_size: float | None = None,
               curvature_points: int = 12):
    """Triangulate the CAD faces with gmsh.  Returns nodes (m), triangles, CAD face tag per triangle."""
    import gmsh
    lo, hi = geom.bbox
    diag = float(np.linalg.norm(hi - lo))
    size = size or diag / 60.0
    min_size = min_size or size / 6.0
    with tempfile.TemporaryDirectory() as tmp:
        brep = geom.write_brep(os.path.join(tmp, "airframe.brep"))
        own = not gmsh.isInitialized()
        if own:
            gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("airframe")
            gmsh.model.occ.importShapes(brep)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            gmsh.option.setNumber("Mesh.MeshSizeMin", min_size)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature_points)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.model.mesh.generate(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            xyz = np.asarray(coords).reshape(-1, 3)
            tris, faces = [], []
            for dim, tag in gmsh.model.getEntities(2):
                types, _, conn = gmsh.model.mesh.getElements(dim, tag)
                for et, cn in zip(types, conn):
                    if et == 2:
                        c = np.asarray(cn, np.int64).reshape(-1, 3)
                        tris.append(c)
                        faces.append(np.full(len(c), tag - 1))
            gmsh.model.remove()
        finally:
            if own:
                gmsh.finalize()
    if not tris:
        raise RuntimeError("gmsh produced no surface triangles")
    tris = np.vstack(tris)
    faces = np.concatenate(faces)
    lut = np.full(int(np.max(tags)) + 1, -1, np.int64)
    used = np.unique(tris)
    lut[used] = np.arange(len(used))
    pos = np.zeros(int(np.max(tags)) + 1, np.int64)
    pos[np.asarray(tags, np.int64)] = np.arange(len(tags))
    nodes = xyz[pos[used]]
    tris = lut[tris]
    # drop degenerate triangles
    v = nodes[tris]
    a = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    keep = a > 1e-14 * diag ** 2
    return nodes, tris[keep], faces[keep]


@dataclass
class StressResult:
    nodes: np.ndarray
    tris: np.ndarray
    displacement: np.ndarray           # (n, 3)
    rotation: np.ndarray               # (n, 3)
    von_mises: np.ndarray              # per element, worst fibre
    von_mises_membrane: np.ndarray
    von_mises_nodal: np.ndarray
    thickness: np.ndarray
    summary: dict = field(default_factory=dict)


class StressStudy:
    """Shell stress study of an airframe skin.

    >>> study = StressStudy(geom, "AL7075-T6", thickness=0.0015)
    >>> study.add_surface_load(SurfaceLoad.from_case(case_dir), factor=1.5)
    >>> result = study.solve()            # free flight, inertia relief
    """

    def __init__(self, geom: Geometry, material="AL7075-T6", thickness: float = 0.002,
                 mesh_size: float | None = None, mesh=None, backend: str = "auto", mapping: str = "nearest"):
        """``backend``: ``calculix`` (ccx, quadratic S6 shells), ``internal`` (built-in linear MITC3
        shells) or ``auto`` (CalculiX when installed).  ``mapping``: ``nearest`` or ``rbf``."""
        self.geom = geom
        self.material = get_material(material)
        if backend == "auto":
            backend = "calculix" if calculix.find_ccx() else "internal"
        if backend not in ("calculix", "internal"):
            raise ValueError("backend must be auto, calculix or internal")
        if backend == "calculix" and not calculix.find_ccx():
            raise calculix.CalculixError("CalculiX (ccx) was not found; install calculix-ccx or set AERO_CCX")
        self.backend = backend
        self.mapping = mapping
        self.nodes, self.tris, self.faces = mesh if mesh is not None else mesh_shell(geom, mesh_size)
        self.tri6 = None
        if backend == "calculix":
            # quadratic elements; loads, thickness and plots use the four linear sub-triangles of each
            self.nodes, self.tri6, self.tris = calculix.promote_to_quadratic(self.nodes, self.tris)
            self.faces = np.repeat(self.faces, 4)
        self.thickness = np.full(len(self.tris), float(thickness))
        self.F = np.zeros((len(self.nodes), 3))
        self.fixed_nodes = np.zeros(len(self.nodes), bool)
        self.gravity = np.zeros(3)
        self.total_mass = None
        self.load_info = []
        self.ties = None                   # (slaves, masters, weights): member edges welded to the skin
        self.skin = None                   # bool per triangle: wetted skin (None = every triangle)

    # -- model set-up -----------------------------------------------------------
    def _centroids(self):
        return self.nodes[self.tris].mean(1)

    def set_thickness(self, thickness: float, faces=None, box=None):
        """Skin thickness for CAD faces (indices) and/or triangles whose centroid lies in ``box`` (min, max)."""
        sel = np.ones(len(self.tris), bool)
        if faces is not None:
            sel &= np.isin(self.faces, np.atleast_1d(faces))
        if box is not None:
            c = self._centroids()
            sel &= np.all((c >= np.asarray(box[0])) & (c <= np.asarray(box[1])), axis=1)
        self.thickness[sel] = float(thickness)
        return int(sel.sum())

    def fix(self, box=None, faces=None, plane=None, tol: float | None = None):
        """Clamp nodes inside ``box`` (min, max), on CAD ``faces``, or within ``tol`` of ``plane`` = (axis, value)."""
        sel = np.zeros(len(self.nodes), bool)
        if box is not None:
            sel |= np.all((self.nodes >= np.asarray(box[0])) & (self.nodes <= np.asarray(box[1])), axis=1)
        if faces is not None:
            sel[np.unique(self.tris[np.isin(self.faces, np.atleast_1d(faces))])] = True
        if plane is not None:
            axis, value = plane
            ax = "xyz".index(axis) if isinstance(axis, str) else int(axis)
            lo, hi = self.geom.bbox
            tol = tol if tol is not None else 1e-3 * float(np.linalg.norm(hi - lo))
            sel |= np.abs(self.nodes[:, ax] - value) <= tol
        if not sel.any():
            raise ValueError("support selection matched no nodes")
        self.fixed_nodes |= sel
        return int(sel.sum())

    def add_surface_load(self, load: SurfaceLoad, factor: float = 1.0, tolerance: float | None = None):
        tris = self.tris if self.skin is None else self.tris[self.skin]
        F, info = map_to_shell(load.scaled(factor) if factor != 1.0 else load, self.nodes, tris, tolerance,
                               method=self.mapping)
        self.F += F
        info["factor"] = factor
        self.load_info.append(info)
        return info

    def add_force(self, force, box=None, faces=None):
        """Total force (N) spread over the nodes selected by ``box`` or ``faces``."""
        sel = np.zeros(len(self.nodes), bool)
        if box is not None:
            sel |= np.all((self.nodes >= np.asarray(box[0])) & (self.nodes <= np.asarray(box[1])), axis=1)
        if faces is not None:
            sel[np.unique(self.tris[np.isin(self.faces, np.atleast_1d(faces))])] = True
        if not sel.any():
            raise ValueError("force selection matched no nodes")
        self.F[sel] += np.asarray(force, float) / sel.sum()

    def set_gravity(self, load_factor: float = 1.0, direction=(0.0, 0.0, -1.0)):
        """Weight at ``load_factor`` g (with supports).  In free flight the inertia loads come from the
        aerodynamic resultant instead."""
        d = np.asarray(direction, float)
        self.gravity = G0 * load_factor * d / np.linalg.norm(d)

    def set_total_mass(self, mass: float):
        """All-up mass (kg).  The mass beyond the skin (systems, fuel, payload) is smeared over the skin in
        proportion to the skin mass; it only changes the inertia loads."""
        self.total_mass = float(mass)

    # -- solve --------------------------------------------------------------------
    def solve(self, inertia_relief: bool | None = None) -> StressResult:
        mat = self.material
        model = ShellModel(self.nodes, self.tris, self.thickness, mat.E, mat.nu, mat.rho)
        skin_mass = model.mass
        mass_factor = max(self.total_mass / skin_mass, 1.0) if self.total_mass else 1.0
        if inertia_relief is None:
            inertia_relief = not self.fixed_nodes.any()
        n = len(self.nodes)
        f = np.zeros(6 * n)
        for d in range(3):
            f[d::6] = self.F[:, d]
        m = model.lumped_mass(mass_factor)
        if np.any(self.gravity) and not inertia_relief:
            for d in range(3):
                f[d::6] += m[d::6] * self.gravity[d]
        warnings = []
        backend = self.backend
        if backend == "calculix":
            try:
                disp, vm, vm_mem, info = self._solve_ccx(model, f, m, inertia_relief)
                rot = np.zeros_like(disp)
            except calculix.CalculixError as e:
                warnings.append(f"CalculiX failed, solved with the built-in shell solver instead: {str(e)[:300]}")
                backend = "internal"
        if backend == "internal":
            fixed = (6 * np.nonzero(self.fixed_nodes)[0][:, None] + np.arange(6)).ravel()
            u, info = model.solve(f, fixed, inertia_relief=inertia_relief, mass_factor=mass_factor, ties=self.ties)
            st = model.stresses(u)
            disp = np.stack([u[0::6], u[1::6], u[2::6]], 1)
            rot = np.stack([u[3::6], u[4::6], u[5::6]], 1)
            vm, vm_mem = st["vm"], st["vm_membrane"]
        # report the peak over a 99.9 % area quantile as well: single facets at sharp
        # trailing edges and support lines are singular in a linear model
        order = np.argsort(vm)
        cum = np.cumsum(model.area[order]) / model.area.sum()
        vm999 = float(vm[order][np.searchsorted(cum, 0.999)])
        imax = int(vm.argmax())
        dmag = np.linalg.norm(disp, axis=1)
        total_f = self.F.sum(0)
        summary = {
            "material": mat.to_dict(),
            "nodes": int(n), "elements": int(len(self.tris)), "dofs": int(6 * n),
            "skin_mass": skin_mass, "modelled_mass": skin_mass * mass_factor,
            "max_von_mises": float(vm.max()), "von_mises_p999": vm999,
            "max_von_mises_location": model.centroids[imax].tolist(),
            "max_membrane_von_mises": float(vm_mem.max()),
            "backend": backend, "mapping": self.mapping, "warnings": warnings,
            "max_displacement": float(dmag.max()),
            "max_displacement_location": self.nodes[int(dmag.argmax())].tolist(),
            "safety_factor_yield": float(mat.yield_strength / max(vm999, 1e-300)),
            "safety_factor_ultimate": float(mat.ultimate_strength / max(vm999, 1e-300)),
            "applied_force": total_f.tolist(),
            "inertia_relief": bool(inertia_relief),
            "loads": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in i.items()}
                      for i in self.load_info],
        }
        if inertia_relief:
            summary["acceleration"] = info["acceleration"].tolist()
            summary["load_factor_g"] = (info["acceleration"] / G0).tolist()
            summary["angular_acceleration"] = info["angular_acceleration"].tolist()
            if "residual" in info:
                summary["solve_residual"] = info["residual"]
        else:
            if "reaction" in info:
                r = info["reaction"]
                summary["reaction_force"] = [float(r[d::6].sum()) for d in range(3)]
            else:
                summary["reaction_force"] = (-total_f - np.array([(m[d::6] * self.gravity[d]).sum()
                                                                    for d in range(3)])).tolist()
            summary["fixed_nodes"] = int(self.fixed_nodes.sum())
        return StressResult(self.nodes, self.tris, disp, rot, vm, vm_mem, model.nodal_average(vm),
                            self.thickness.copy(), summary)

    def _solve_ccx(self, model, f, m, inertia_relief):
        """Solve with CalculiX on the S6 parents of the sub-triangle mesh."""
        n = len(self.nodes)
        info = {}
        F = np.stack([f[0::6], f[1::6], f[2::6]], 1)
        thick = self.thickness.reshape(-1, 4).mean(1)
        if inertia_relief:
            Phi = model.rigid_modes(model.centre_of_mass(m))
            MPhi = m[:, None] * Phi
            acc = np.linalg.solve(Phi.T @ MPhi, Phi.T @ f)
            fb = f - MPhi @ acc
            F = np.stack([fb[0::6], fb[1::6], fb[2::6]], 1)
            pool = np.arange(n) if self.skin is None else np.unique(self.tris[self.skin])
            fixed = [int(pool[np.argmin(np.linalg.norm(self.nodes[pool] - self.nodes.mean(0), axis=1))])]
            info.update(acceleration=acc[:3], angular_acceleration=acc[3:])
        else:
            fixed = np.nonzero(self.fixed_nodes)[0]
            if len(fixed) == 0:
                raise ValueError("no supports: fix some nodes or use inertia relief")
        mat = self.material
        disp, vm6, vmm6 = calculix.solve(self.nodes, self.tri6, thick, mat.E, mat.nu, mat.rho, F, fixed,
                                         ties=self.ties)
        if inertia_relief:
            # remove the rigid-body part left by the single anchor (translations carry the mass)
            T = Phi.reshape(n, 6, 6)[:, :3, :]                   # (n, 3, 6)
            mt = np.stack([m[0::6], m[1::6], m[2::6]], 1)
            A = np.einsum("nik,ni,nil->kl", T, mt, T)
            coef = np.linalg.solve(A, np.einsum("nik,ni,ni->k", T, mt, disp))
            disp = disp - np.einsum("nik,k->ni", T, coef)
        return disp, np.repeat(vm6, 4), np.repeat(vmm6, 4), info
