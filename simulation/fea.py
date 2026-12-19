"""Linear elastic finite element analysis with 10-node tetrahedra.

Units: mm, N, MPa, tonne (so density is t/mm^3 and frequencies come out in Hz).  Material
tables are given in the familiar GPa / kg/m^3 and converted.
"""
from __future__ import annotations

import math

import numpy as np

from part_studio import kernel as k

from .mesh import MeshError, TetMesh, mesh_shape


class SimulationError(RuntimeError):
    pass


# name: E (GPa), Poisson ratio, density (kg/m^3), yield strength (MPa)
MATERIALS = {
    "steel": (210.0, 0.30, 7850.0, 250.0), "stainless_304": (193.0, 0.29, 8000.0, 215.0),
    "steel_4140": (205.0, 0.29, 7850.0, 655.0), "aluminium_6061": (68.9, 0.33, 2700.0, 276.0),
    "aluminium_7075": (71.7, 0.33, 2810.0, 503.0), "titanium_ti6al4v": (113.8, 0.342, 4430.0, 880.0),
    "brass": (100.0, 0.34, 8500.0, 200.0), "copper": (117.0, 0.34, 8960.0, 70.0),
    "abs": (2.2, 0.35, 1050.0, 40.0), "nylon_pa66": (2.8, 0.39, 1140.0, 70.0), "pla": (3.5, 0.36, 1250.0, 60.0),
    "cfrp_quasi_iso": (70.0, 0.30, 1600.0, 600.0),
}

# 14-point, degree 5 rule on the unit tetrahedron (weights sum to 1; volume factor 1/6 applied in use)
def _tet_rule():
    pts, wts = [], []
    for a, w in ((0.31088591926330060980, 0.11268792571801585080), (0.09273525031089122640, 0.07349304311636194954)):
        b = 1 - 3 * a
        for p in ((a, a, a), (b, a, a), (a, b, a), (a, a, b)):
            pts.append(p)
            wts.append(w)
    a, w = 0.04550370412564964949, 0.04254602077708146644
    b = 0.5 - a
    for p in ((a, a, b), (a, b, a), (b, a, a), (a, b, b), (b, a, b), (b, b, a)):
        pts.append(p)
        wts.append(w)
    return np.array(pts), np.array(wts) / 6.0


_EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]          # gmsh 10-node tetrahedron
_TRI_EDGES = [(0, 1), (1, 2), (2, 0)]                              # gmsh 6-node triangle
_NODE_XI = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, 0, 0], [.5, .5, 0], [0, .5, 0],
                     [0, 0, .5], [0, .5, .5], [.5, 0, .5]], float)
# 6-point, degree 4 rule on the unit triangle (weights sum to 1/2)
_TRI_PTS = np.array([[0.445948490915965, 0.445948490915965], [0.445948490915965, 0.108103018168070],
                     [0.108103018168070, 0.445948490915965], [0.091576213509771, 0.091576213509771],
                     [0.091576213509771, 0.816847572980459], [0.816847572980459, 0.091576213509771]])
_TRI_W = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3) / 2.0


def _shape(xi):
    """Shape functions (P,10) and derivatives (P,10,3) at reference points (P,3)."""
    xi = np.atleast_2d(xi)
    L = np.c_[1 - xi.sum(axis=1), xi]
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    N = np.zeros((len(xi), 10))
    dN = np.zeros((len(xi), 10, 3))
    for i in range(4):
        N[:, i] = L[:, i] * (2 * L[:, i] - 1)
        dN[:, i] = (4 * L[:, i] - 1)[:, None] * dL[i]
    for e, (a, b) in enumerate(_EDGES):
        N[:, 4 + e] = 4 * L[:, a] * L[:, b]
        dN[:, 4 + e] = 4 * (L[:, a, None] * dL[b] + L[:, b, None] * dL[a])
    return N, dN


def _tri_shape(pts):
    L = np.c_[1 - pts.sum(axis=1), pts]
    dL = np.array([[-1, -1], [1, 0], [0, 1]], float)
    N = np.zeros((len(pts), 6))
    dN = np.zeros((len(pts), 6, 2))
    for i in range(3):
        N[:, i] = L[:, i] * (2 * L[:, i] - 1)
        dN[:, i] = (4 * L[:, i] - 1)[:, None] * dL[i]
    for e, (a, b) in enumerate(_TRI_EDGES):
        N[:, 3 + e] = 4 * L[:, a] * L[:, b]
        dN[:, 3 + e] = 4 * (L[:, a, None] * dL[b] + L[:, b, None] * dL[a])
    return N, dN


def _elasticity(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _B(dNx):
    """Strain-displacement matrices (E,6,30) from shape function gradients (E,10,3); Voigt xx yy zz xy yz zx."""
    E = dNx.shape[0]
    B = np.zeros((E, 6, 30))
    B[:, 0, 0::3] = dNx[:, :, 0]
    B[:, 1, 1::3] = dNx[:, :, 1]
    B[:, 2, 2::3] = dNx[:, :, 2]
    B[:, 3, 0::3], B[:, 3, 1::3] = dNx[:, :, 1], dNx[:, :, 0]
    B[:, 4, 1::3], B[:, 4, 2::3] = dNx[:, :, 2], dNx[:, :, 1]
    B[:, 5, 0::3], B[:, 5, 2::3] = dNx[:, :, 2], dNx[:, :, 0]
    return B


def _von_mises(s):
    return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
                   + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))


class _Model:
    """Assembled stiffness and mass of a mesh."""

    def __init__(self, mesh: TetMesh, E: float, nu: float, rho: float):
        from scipy import sparse
        self.mesh, self.D, self.rho = mesh, _elasticity(E, nu), rho
        X = mesh.nodes[mesh.tets]                                   # (E,10,3)
        pts, wts = _tet_rule()
        N, dN = _shape(pts)
        ne = len(mesh.tets)
        dof = (3 * mesh.tets[:, :, None] + np.arange(3)).reshape(ne, 30)
        rows, cols, kv, mv = [], [], [], []
        self.volume = 0.0
        for s in range(0, ne, 4000):                                 # chunks keep memory bounded
            Xe = X[s:s + 4000]
            Ke = np.zeros((len(Xe), 30, 30))
            Me = np.zeros((len(Xe), 10, 10))
            for p in range(len(wts)):
                J = np.einsum("eni,nj->eij", Xe, dN[p])              # dx_i / dxi_j
                det = np.linalg.det(J)
                if np.any(det <= 0):
                    raise SimulationError("the mesh has inverted elements; try a smaller mesh size")
                dNx = np.einsum("nj,eji->eni", dN[p], np.linalg.inv(J))
                B = _B(dNx)
                Ke += np.einsum("e,eai,ab,ebj->eij", wts[p] * det, B, self.D, B, optimize=True)
                Me += np.einsum("e,i,j->eij", wts[p] * det, N[p], N[p])
                self.volume += float((wts[p] * det).sum())
            d = dof[s:s + 4000]
            rows.append(np.repeat(d, 30, axis=1).ravel())
            cols.append(np.tile(d, (1, 30)).ravel())
            kv.append(Ke.ravel())
            Mfull = np.zeros((len(Xe), 30, 30))
            for c in range(3):
                Mfull[:, c::3, c::3] = Me * rho
            mv.append(Mfull.ravel())
        n = 3 * len(mesh.nodes)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        self.K = sparse.csr_matrix((np.concatenate(kv), (rows, cols)), shape=(n, n))
        self.M = sparse.csr_matrix((np.concatenate(mv), (rows, cols)), shape=(n, n))
        self.K = (self.K + self.K.T) * 0.5
        self.M = (self.M + self.M.T) * 0.5

    def nodal_stress(self, u):
        """Stress recovered at the element nodes and averaged where elements meet: (N,6)."""
        mesh = self.mesh
        X = mesh.nodes[mesh.tets]
        _, dN = _shape(_NODE_XI)
        ue = u.reshape(-1, 3)[mesh.tets].reshape(len(mesh.tets), 30)
        acc = np.zeros((len(mesh.nodes), 6))
        cnt = np.zeros(len(mesh.nodes))
        for a in range(10):
            J = np.einsum("eni,nj->eij", X, dN[a])
            dNx = np.einsum("nj,eji->eni", dN[a], np.linalg.inv(J))
            sig = np.einsum("ab,ebj,ej->ea", self.D, _B(dNx), ue)
            np.add.at(acc, mesh.tets[:, a], sig)
            np.add.at(cnt, mesh.tets[:, a], 1)
        return acc / cnt[:, None]


def _surface_mesh(mesh: TetMesh):
    """Corner-node display triangles of the boundary: (vertices index array, triangles)."""
    tri = mesh.boundary()
    # split each 6-node triangle into 4 for a smooth display of curved, quadratic results
    t = np.vstack([tri[:, [0, 3, 5]], tri[:, [3, 1, 4]], tri[:, [5, 4, 2]], tri[:, [3, 4, 5]]])
    used, inv = np.unique(t, return_inverse=True)
    return used, inv.reshape(-1, 3)


class _Result:
    def surface(self, field: np.ndarray | None = None, displacement: np.ndarray | None = None, scale: float = 1.0) -> dict:
        used, tris = _surface_mesh(self.mesh)
        v = self.mesh.nodes[used]
        if displacement is not None:
            v = v + displacement[used] * scale
        out = {"vertices": v.tolist(), "triangles": tris.tolist()}
        if field is not None:
            out["values"] = field[used].tolist()
            out["min"], out["max"] = float(field[used].min()), float(field[used].max())
        return out

    def _vtk(self, path, point_data: dict):
        m = self.mesh
        order = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]            # gmsh -> VTK quadratic tetrahedron
        with open(path, "w") as fh:
            fh.write("# vtk DataFile Version 3.0\nnurbs-cad simulation\nASCII\nDATASET UNSTRUCTURED_GRID\n")
            fh.write(f"POINTS {len(m.nodes)} double\n")
            np.savetxt(fh, m.nodes, fmt="%.9g")
            fh.write(f"CELLS {len(m.tets)} {len(m.tets) * 11}\n")
            np.savetxt(fh, np.c_[np.full(len(m.tets), 10), m.tets[:, order]], fmt="%d")
            fh.write(f"CELL_TYPES {len(m.tets)}\n" + "24\n" * len(m.tets))
            fh.write(f"POINT_DATA {len(m.nodes)}\n")
            for name, arr in point_data.items():
                arr = np.asarray(arr)
                if arr.ndim == 1:
                    fh.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
                else:
                    fh.write(f"VECTORS {name} double\n")
                np.savetxt(fh, arr, fmt="%.9g")
        return str(path)


class StaticResult(_Result):
    def __init__(self, mesh, u, stress, reactions, loads, energy, material):
        self.mesh, self.material = mesh, material
        self.displacement = u.reshape(-1, 3)                       # mm
        self.stress = stress                                       # MPa, xx yy zz xy yz zx
        self.von_mises = _von_mises(stress)
        self.magnitude = np.linalg.norm(self.displacement, axis=1)
        self.reaction_force = reactions                            # N, sum over supports
        self.applied_force = loads                                 # N, sum of applied loads
        self.strain_energy = energy                                # N mm

    @property
    def max_displacement(self) -> float:
        return float(self.magnitude.max())

    @property
    def max_von_mises(self) -> float:
        return float(self.von_mises.max())

    @property
    def max_stress_location(self):
        return self.mesh.nodes[int(self.von_mises.argmax())].tolist()

    @property
    def safety_factor(self) -> float:
        return float(self.material["yield"] / self.max_von_mises) if self.max_von_mises > 0 else math.inf

    def principal(self) -> np.ndarray:
        """Principal stresses per node, largest first: (N,3)."""
        s = self.stress
        T = np.zeros((len(s), 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = s[:, 3]
        T[:, 1, 2] = T[:, 2, 1] = s[:, 4]
        T[:, 0, 2] = T[:, 2, 0] = s[:, 5]
        return np.linalg.eigvalsh(T)[:, ::-1]

    def at(self, point) -> dict:
        """Result at the mesh node nearest to a point."""
        i = int(np.linalg.norm(self.mesh.nodes - np.asarray(point, float), axis=1).argmin())
        return {"node": self.mesh.nodes[i].tolist(), "displacement": self.displacement[i].tolist(),
                "von_mises": float(self.von_mises[i]), "stress": self.stress[i].tolist()}

    def summary(self) -> dict:
        return {"nodes": len(self.mesh.nodes), "elements": len(self.mesh.tets),
                "max_displacement_mm": self.max_displacement, "max_von_mises_mpa": self.max_von_mises,
                "max_stress_location": self.max_stress_location, "safety_factor": self.safety_factor,
                "reaction_force_n": self.reaction_force.tolist(), "applied_force_n": self.applied_force.tolist(),
                "strain_energy_nmm": self.strain_energy}

    def plot(self, quantity: str = "von_mises", scale: float | None = None) -> dict:
        """Coloured, deformed boundary mesh for the viewer.  ``scale`` exaggerates the deformation
        (default: so the largest displacement shows as 5 % of the model size)."""
        fieldv = {"von_mises": self.von_mises, "displacement": self.magnitude, "ux": self.displacement[:, 0],
                  "uy": self.displacement[:, 1], "uz": self.displacement[:, 2]}.get(quantity)
        if fieldv is None:
            raise SimulationError(f"unknown quantity '{quantity}'")
        if scale is None:
            size = float(np.linalg.norm(np.ptp(self.mesh.nodes, axis=0)))
            scale = 0.05 * size / self.max_displacement if self.max_displacement > 0 else 1.0
        return {**self.surface(fieldv, self.displacement, scale), "quantity": quantity, "scale": scale}

    def export_vtk(self, path) -> str:
        return self._vtk(path, {"displacement": self.displacement, "von_mises": self.von_mises})


class ModalResult(_Result):
    def __init__(self, mesh, freqs, shapes, mass):
        self.mesh = mesh
        self.frequencies = freqs                                   # Hz
        self.shapes = shapes                                       # (modes, N, 3), mass-normalised
        self.mass = mass                                           # tonnes

    def summary(self) -> dict:
        return {"nodes": len(self.mesh.nodes), "elements": len(self.mesh.tets), "mass_kg": self.mass * 1000,
                "frequencies_hz": [float(f) for f in self.frequencies]}

    def plot(self, mode: int = 0, scale: float | None = None) -> dict:
        shape = self.shapes[mode]
        mag = np.linalg.norm(shape, axis=1)
        if scale is None:
            scale = 0.08 * float(np.linalg.norm(np.ptp(self.mesh.nodes, axis=0))) / max(float(mag.max()), 1e-300)
        return {**self.surface(mag / max(float(mag.max()), 1e-300), shape, scale), "mode": mode,
                "frequency_hz": float(self.frequencies[mode]), "scale": scale}

    def export_vtk(self, path) -> str:
        return self._vtk(path, {f"mode{i + 1}_{f:.1f}Hz".replace(".", "_"): s for i, (f, s) in
                                enumerate(zip(self.frequencies, self.shapes))})


class Study:
    """A simulation set-up on one body.

        study = Study(result, body="bracket", material="aluminium_6061")
        study.fix("face:plate.start")
        study.force({"type": "face", "extreme": "x"}, [0, 0, -500])     # newtons, spread over the faces
        static = study.solve_static(mesh_size=3)
        modal = study.solve_modal(modes=6)

    ``model`` is a Part Studio regeneration result (faces are picked by name or query), or a
    bare shape (faces are then picked by index)."""

    def __init__(self, model, body: str | None = None, material="steel"):
        self.result = model if hasattr(model, "state") else None
        if self.result is not None:
            ids = [body] if body else self.result.state.solid_ids()
            if len(ids) != 1:
                raise SimulationError("name the body to simulate (the Part Studio has several)" if ids else "no solid body")
            if ids[0] not in self.result.state.bodies:
                raise SimulationError(f"no body '{ids[0]}'")
            self.body, self.shape = ids[0], self.result.state.bodies[ids[0]]
        else:
            self.body, self.shape = None, model
        self.faces = k.faces(self.shape)
        self._keys = {k.Key(f): i for i, f in enumerate(self.faces)}
        self.material = self._material(material)
        self.supports, self.loads, self.body_accel = [], [], None
        self.refinements = {}
        self._mesh = None
        self._model = None

    @staticmethod
    def _material(m) -> dict:
        if isinstance(m, str):
            if m not in MATERIALS:
                raise SimulationError(f"unknown material '{m}' (known: {', '.join(MATERIALS)})")
            E, nu, rho, ys = MATERIALS[m]
            m = {"name": m, "E": E * 1000.0, "nu": nu, "density": rho, "yield": ys}
        m = dict(m)
        if "E_gpa" in m:
            m["E"] = m.pop("E_gpa") * 1000.0
        for key in ("E", "nu", "density"):
            if key not in m:
                raise SimulationError(f"material needs {key} (E in MPa, density in kg/m^3)")
        if not (0 <= m["nu"] < 0.5) or m["E"] <= 0 or m["density"] <= 0:
            raise SimulationError("material needs E > 0, 0 <= nu < 0.5 and density > 0")
        m.setdefault("yield", math.inf)
        return m

    # -- set-up -------------------------------------------------------------------
    def _pick(self, sel) -> list:
        if isinstance(sel, int):
            sel = [sel]
        if isinstance(sel, (list, tuple)) and all(isinstance(i, int) for i in sel):
            bad = [i for i in sel if not 0 <= i < len(self.faces)]
            if bad:
                raise SimulationError(f"face index {bad[0]} is out of range")
            return list(sel)
        if self.result is None:
            raise SimulationError("pick faces by index when the study is built from a bare shape")
        try:
            sel = {**sel, "body": self.body} if isinstance(sel, dict) and "body" not in sel else sel
            found = self.result.select(sel, "face")
        except Exception as e:
            raise SimulationError(f"face selection failed: {e}") from e
        idx = [self._keys[k.Key(f)] for f in found if k.Key(f) in self._keys]
        if not idx:
            raise SimulationError(f"the selection matches no face of body '{self.body}'")
        return idx

    def fix(self, faces, directions: str = "xyz"):
        """Hold faces in place.  ``directions`` limits the support, e.g. "z" for a sliding support."""
        if not directions or any(c not in "xyz" for c in directions):
            raise SimulationError("directions are a combination of x, y and z")
        self.supports.append({"faces": self._pick(faces), "dofs": sorted({"xyz".index(c) for c in directions}), "value": 0.0})
        return self

    def displace(self, faces, direction: str, distance: float):
        """Move faces by a prescribed distance (mm) along x, y or z."""
        if direction not in ("x", "y", "z"):
            raise SimulationError("direction is x, y or z")
        self.supports.append({"faces": self._pick(faces), "dofs": ["xyz".index(direction)], "value": float(distance)})
        return self

    def force(self, faces, vector):
        """Total force (N) spread evenly over the picked faces."""
        v = np.asarray(vector, float)
        if v.shape != (3,):
            raise SimulationError("a force is [Fx, Fy, Fz] in newtons")
        self.loads.append({"kind": "force", "faces": self._pick(faces), "vector": v})
        return self

    def pressure(self, faces, value: float):
        """Pressure in MPa pushing on the faces (negative pulls)."""
        self.loads.append({"kind": "pressure", "faces": self._pick(faces), "value": float(value)})
        return self

    def gravity(self, vector=(0, 0, -9810.0)):
        """Acceleration in mm/s^2 (standard gravity down -Z by default)."""
        self.body_accel = np.asarray(vector, float)
        return self

    def refine(self, faces, size: float):
        """Use a smaller element size near these faces (fillets, holes)."""
        for i in self._pick(faces):
            self.refinements[i] = float(size)
        self._mesh = self._model = None
        return self

    # -- solving ------------------------------------------------------------------
    def mesh(self, size: float | None = None, **options) -> TetMesh:
        if self._mesh is None or (size is not None and abs(size - self._mesh.size) > 1e-12) or options:
            try:
                self._mesh = mesh_shape(self.shape, size, refine=self.refinements or None, **options)
            except MeshError as e:
                raise SimulationError(str(e)) from e
            self._model = None
        return self._mesh

    def _assemble(self):
        if self._model is None:
            m = self.material
            self._model = _Model(self._mesh, m["E"], m["nu"], m["density"] * 1e-12)
        return self._model

    def _tris(self, faces):
        tris = [self._mesh.face_tris[i] for i in faces if i in self._mesh.face_tris]
        if not tris:
            raise SimulationError("the picked faces have no mesh (too small for this mesh size?)")
        return np.vstack(tris)

    def _outward(self, tris):
        """Flip boundary triangles so their normals point out of the body."""
        mesh = self._mesh
        centre = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
        owner = {}
        for e, t in enumerate(mesh.tets[:, :4]):
            for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                owner[tuple(sorted(t[list(f)]))] = e
        out = tris.copy()
        for i, t in enumerate(tris):
            e = owner.get(tuple(sorted(t[:3])))
            if e is None:
                continue
            p = mesh.nodes[t[:3]]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if n @ (centre[e] - p[0]) > 0:
                out[i] = t[[0, 2, 1, 5, 4, 3]]
        return out

    def _load_vector(self):
        mesh = self._mesh
        f = np.zeros(3 * len(mesh.nodes))
        N, dN = _tri_shape(_TRI_PTS)
        for load in self.loads:
            tris = self._tris(load["faces"])
            if load["kind"] == "pressure":
                tris = self._outward(tris)
            X = mesh.nodes[tris]                                     # (T,6,3)
            a = np.einsum("tni,pn->tpi", X, dN[:, :, 0])
            b = np.einsum("tni,pn->tpi", X, dN[:, :, 1])
            nrm = np.cross(a, b)                                     # (T,P,3), length = area factor
            dA = np.linalg.norm(nrm, axis=2)
            if load["kind"] == "force":
                area = float((dA * _TRI_W).sum())
                if area <= 0:
                    raise SimulationError("the loaded faces have no area")
                fe = np.einsum("tp,p,pn,i->tni", dA, _TRI_W, N, load["vector"] / area)
            else:
                fe = np.einsum("tpi,p,pn->tni", -load["value"] * nrm, _TRI_W, N)
            np.add.at(f.reshape(-1, 3), tris, fe)
        return f

    def _constraints(self):
        fixed = {}
        for s in self.supports:
            nodes = np.unique(self._tris(s["faces"]))
            for d in s["dofs"]:
                for n in nodes:
                    fixed[3 * int(n) + d] = s["value"]
        idx = np.array(sorted(fixed), int)
        return idx, np.array([fixed[i] for i in idx])

    def solve_static(self, mesh_size: float | None = None, **mesh_options) -> StaticResult:
        from scipy.sparse.linalg import spsolve
        if not self.supports:
            raise SimulationError("add at least one support (fix) before a static solve")
        if not self.loads and self.body_accel is None and not any(s["value"] for s in self.supports):
            raise SimulationError("add a load (force, pressure, gravity or a prescribed displacement)")
        self.mesh(mesh_size, **mesh_options)
        model = self._assemble()
        K, n = model.K, model.K.shape[0]
        f = self._load_vector()
        if self.body_accel is not None:
            f += model.M @ np.tile(self.body_accel, n // 3)
        applied = f.reshape(-1, 3).sum(axis=0)
        fixed, values = self._constraints()
        free = np.setdiff1d(np.arange(n), fixed)
        u = np.zeros(n)
        u[fixed] = values
        rhs = f[free] - K[free][:, fixed] @ values
        Kff = K[free][:, free].tocsc()
        try:
            u[free] = spsolve(Kff, rhs)
        except Exception as e:
            raise SimulationError(f"the solver failed: {e}") from e
        if not np.all(np.isfinite(u)):
            raise SimulationError("the model is not held: the supports leave it free to move (add or widen supports)")
        r = K @ u - f
        if np.abs(u).max() > 1e6 * max(float(np.linalg.norm(np.ptp(self._mesh.nodes, axis=0))), 1.0):
            raise SimulationError("the model is not held: the supports leave it free to move (add or widen supports)")
        reactions = np.zeros(n)
        reactions[fixed] = r[fixed]
        return StaticResult(self._mesh, u, model.nodal_stress(u), reactions.reshape(-1, 3).sum(axis=0), applied,
                            float(0.5 * u @ (K @ u)), self.material)

    def solve_modal(self, modes: int = 6, mesh_size: float | None = None, **mesh_options) -> ModalResult:
        """Natural frequencies and mode shapes.  Without supports the body is free and its six
        rigid-body modes are left out."""
        from scipy.sparse.linalg import eigsh
        self.mesh(mesh_size, **mesh_options)
        model = self._assemble()
        K, M, n = model.K, model.M, model.K.shape[0]
        fixed = self._constraints()[0] if self.supports else np.zeros(0, int)
        free = np.setdiff1d(np.arange(n), fixed)
        Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
        want = int(modes) + (6 if not len(fixed) else 0)
        if want >= len(free) - 1:
            raise SimulationError("the mesh is too coarse for this many modes")
        # shift-invert around a small negative value keeps the factorisation definite for free bodies
        scale = Kf.diagonal().mean() / Mf.diagonal().mean()
        try:
            vals, vecs = eigsh(Kf, k=want, M=Mf, sigma=-1e-6 * scale, which="LM")
        except Exception as e:
            raise SimulationError(f"the eigenvalue solver failed: {e}") from e
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
        if not len(fixed):
            vals, vecs = vals[6:], vecs[:, 6:]
        freqs = np.sqrt(np.clip(vals, 0, None)) / (2 * math.pi)
        shapes = np.zeros((len(freqs), n))
        shapes[:, free] = vecs.T
        return ModalResult(self._mesh, freqs[:modes], shapes[:modes].reshape(len(freqs[:modes]), -1, 3),
                           float(model.rho * model.volume))
