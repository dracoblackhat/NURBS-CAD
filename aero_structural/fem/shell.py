"""Linear flat-facet triangular shell element, vectorised over the mesh.

Membrane: constant-strain triangle.  Bending and transverse shear:
Reissner-Mindlin with the MITC3 assumed shear field (the tangential shear along
each edge is taken from the edge, which is the lowest-order edge-element
interpolation), so thin skins do not lock.  The drilling rotation is tied to
the in-plane rotation of the membrane field by a small penalty.

Six dofs per node in global axes: (ux, uy, uz, rx, ry, rz).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_EDGES = ((0, 1), (1, 2), (2, 0))
_GAUSS = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
DRILL = 1e-3


def _factor(K):
    """Sparse LU tuned for symmetric positive definite matrices."""
    return spla.splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                     options={"SymmetricMode": True})


class ShellModel:
    def __init__(self, nodes, tris, thickness, E, nu, rho):
        self.nodes = np.asarray(nodes, float)
        self.tris = np.asarray(tris, int)
        ne = len(self.tris)
        self.t = np.broadcast_to(np.asarray(thickness, float), (ne,)).copy()
        self.E = np.broadcast_to(np.asarray(E, float), (ne,)).copy()
        self.nu = np.broadcast_to(np.asarray(nu, float), (ne,)).copy()
        self.rho = np.broadcast_to(np.asarray(rho, float), (ne,)).copy()
        self._geometry()

    # -- element geometry ------------------------------------------------------
    def _geometry(self):
        X = self.nodes[self.tris]                               # (ne, 3, 3)
        e1 = X[:, 1] - X[:, 0]
        n = np.cross(e1, X[:, 2] - X[:, 0])
        twoA = np.linalg.norm(n, axis=1)
        if np.any(twoA <= 0):
            raise ValueError("degenerate shell triangle")
        n /= twoA[:, None]
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(n, e1)
        self.R = np.stack([e1, e2, n], axis=1)                  # rows = local axes
        self.area = 0.5 * twoA
        d = X - X[:, :1]
        xl = np.stack([np.einsum("eij,ej->ei", d, e1), np.einsum("eij,ej->ei", d, e2)], axis=2)  # (ne,3,2)
        self.xl = xl
        j, k = [1, 2, 0], [2, 0, 1]
        self.b = (xl[:, j, 1] - xl[:, k, 1]) / twoA[:, None]    # d lambda_i / dx
        self.c = (xl[:, k, 0] - xl[:, j, 0]) / twoA[:, None]    # d lambda_i / dy
        self.normals = n
        self.centroids = X.mean(1)

    def _B(self):
        ne = len(self.tris)
        b, c = self.b, self.c
        Bm = np.zeros((ne, 3, 18))
        Bb = np.zeros((ne, 3, 18))
        W = np.zeros((ne, 18))                                   # in-plane rotation of the membrane field
        for i in range(3):
            u, v, w, rx, ry = 6 * i, 6 * i + 1, 6 * i + 2, 6 * i + 3, 6 * i + 4
            Bm[:, 0, u] = b[:, i]
            Bm[:, 1, v] = c[:, i]
            Bm[:, 2, u] = c[:, i]
            Bm[:, 2, v] = b[:, i]
            Bb[:, 0, ry] = b[:, i]
            Bb[:, 1, rx] = -c[:, i]
            Bb[:, 2, ry] = c[:, i]
            Bb[:, 2, rx] = -b[:, i]
            W[:, v] = 0.5 * b[:, i]
            W[:, u] = -0.5 * c[:, i]
        # edge shear dofs g_ij = w_j - w_i + 0.5 (beta_i + beta_j).(x_j - x_i),  beta = (ry, -rx)
        G = np.zeros((ne, 3, 18))
        for e, (i, j) in enumerate(_EDGES):
            dx = self.xl[:, j, 0] - self.xl[:, i, 0]
            dy = self.xl[:, j, 1] - self.xl[:, i, 1]
            G[:, e, 6 * j + 2] = 1.0
            G[:, e, 6 * i + 2] = -1.0
            for a in (i, j):
                G[:, e, 6 * a + 4] = 0.5 * dx
                G[:, e, 6 * a + 3] = -0.5 * dy
        grad = np.stack([b, c], axis=2)                          # (ne, 3, 2)
        Bs = np.zeros((ne, 3, 2, 18))
        for g, lam in enumerate(_GAUSS):
            for e, (i, j) in enumerate(_EDGES):
                whit = lam[i] * grad[:, j] - lam[j] * grad[:, i]  # (ne, 2)
                Bs[:, g] += whit[:, :, None] * G[:, e][:, None, :]
        return Bm, Bb, Bs, W

    def _C(self):
        E, nu = self.E, self.nu
        C = np.zeros((len(E), 3, 3))
        f = E / (1 - nu ** 2)
        C[:, 0, 0] = C[:, 1, 1] = f
        C[:, 0, 1] = C[:, 1, 0] = f * nu
        C[:, 2, 2] = f * (1 - nu) / 2
        return C

    # -- global matrices ---------------------------------------------------------
    def _T(self):
        ne = len(self.tris)
        T = np.zeros((ne, 18, 18))
        for blk in range(6):
            T[:, 3 * blk:3 * blk + 3, 3 * blk:3 * blk + 3] = self.R
        return T

    def _dofs(self):
        return (6 * self.tris[:, :, None] + np.arange(6)[None, None, :]).reshape(len(self.tris), 18)

    def stiffness(self):
        Bm, Bb, Bs, W = self._B()
        C = self._C()
        A, t = self.area, self.t
        G = self.E / (2 * (1 + self.nu))
        Kl = np.einsum("e,eji,ejk,ekl->eil", A * t, Bm, C, Bm)
        Kl += np.einsum("e,eji,ejk,ekl->eil", A * t ** 3 / 12.0, Bb, C, Bb)
        Kl += np.einsum("e,egji,egjl->eil", A / 3.0 * (5.0 / 6.0) * G * t, Bs, Bs)
        for i in range(3):
            D = -W.copy()
            D[:, 6 * i + 5] += 1.0
            Kl += np.einsum("e,ei,ej->eij", DRILL * G * t * A, D, D)
        T = self._T()
        Kg = np.einsum("eji,ejk,ekl->eil", T, Kl, T)
        dofs = self._dofs()
        rows = np.repeat(dofs, 18, axis=1).ravel()
        cols = np.tile(dofs, (1, 18)).ravel()
        n = 6 * len(self.nodes)
        return sp.csr_matrix((Kg.ravel(), (rows, cols)), shape=(n, n))

    def lumped_mass(self, extra_factor: float = 1.0):
        """Diagonal mass (ndof,).  ``extra_factor`` scales the density (smeared non-structural mass)."""
        m_el = self.rho * self.t * self.area * extra_factor
        m = np.zeros(6 * len(self.nodes))
        for i in range(3):
            for d in range(3):
                np.add.at(m, 6 * self.tris[:, i] + d, m_el / 3.0)
            for d in range(3, 6):
                np.add.at(m, 6 * self.tris[:, i] + d, m_el / 3.0 * (self.t ** 2 / 12.0 + self.area / 18.0))
        return m

    @property
    def mass(self) -> float:
        return float((self.rho * self.t * self.area).sum())

    def centre_of_mass(self, m):
        mt = m[0::6]
        return (self.nodes * mt[:, None]).sum(0) / mt.sum()

    def rigid_modes(self, origin=None):
        x = self.nodes - (self.nodes.mean(0) if origin is None else np.asarray(origin))
        n = len(x)
        Phi = np.zeros((6 * n, 6))
        for d in range(3):
            Phi[d::6, d] = 1.0
            Phi[3 + d::6, 3 + d] = 1.0
        # rotation about axis k: u = e_k x r
        Phi[1::6, 3], Phi[2::6, 3] = -x[:, 2], x[:, 1]
        Phi[0::6, 4], Phi[2::6, 4] = x[:, 2], -x[:, 0]
        Phi[0::6, 5], Phi[1::6, 5] = -x[:, 1], x[:, 0]
        return Phi

    # -- solve ---------------------------------------------------------------------
    def tie_matrix(self, ties):
        """Sparse T with u = T q for tied nodes: translations of each slave node are the weighted mean of
        its three master nodes.  Returns (T, kept dof indices)."""
        n = 6 * len(self.nodes)
        slaves, masters, weights = ties[0], ties[1], ties[2]
        sd = (6 * np.asarray(slaves)[:, None] + np.arange(3)).ravel()
        keep = np.setdiff1d(np.arange(n), sd)
        col = np.full(n, -1, np.int64)
        col[keep] = np.arange(len(keep))
        rows = [keep]
        cols = [np.arange(len(keep))]
        vals = [np.ones(len(keep))]
        for d in range(3):
            r = np.repeat(6 * np.asarray(slaves) + d, 3)
            cc = col[(6 * np.asarray(masters) + d).ravel()]
            if np.any(cc < 0):
                raise ValueError("a tie master is itself tied")
            rows.append(r)
            cols.append(cc)
            vals.append(np.asarray(weights, float).ravel())
        T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, len(keep)))
        return T, keep

    def solve(self, f, fixed_dofs=None, inertia_relief=False, mass_factor=1.0, ties=None):
        """Static solve.  ``f`` is (ndof,).  Returns (u, info).

        With ``inertia_relief`` the unbalanced load is reacted by rigid-body
        accelerations of the (lumped) mass, and the displacement is the elastic
        part, mass-orthogonal to the rigid-body modes.
        """
        K = self.stiffness()
        n = K.shape[0]
        info = {}
        if ties is not None and len(ties[0]):
            return self._solve_tied(K, f, fixed_dofs, inertia_relief, mass_factor, ties)
        if inertia_relief:
            m = self.lumped_mass(mass_factor)
            Phi = self.rigid_modes(self.centre_of_mass(m))
            MPhi = m[:, None] * Phi
            acc = np.linalg.solve(Phi.T @ MPhi, Phi.T @ f)
            fb = f - MPhi @ acc
            # the balanced load needs no reactions: clamp the node nearest the centroid to
            # remove the rigid-body modes, then make the result mass-orthogonal to them
            anchor = int(np.argmin(np.linalg.norm(self.nodes - self.nodes.mean(0), axis=1)))
            fixed = 6 * anchor + np.arange(6)
            free = np.setdiff1d(np.arange(n), fixed)
            u = np.zeros(n)
            u[free] = _factor(K[free][:, free]).solve(fb[free])
            u -= Phi @ np.linalg.solve(Phi.T @ MPhi, MPhi.T @ u)
            info.update(acceleration=acc[:3], angular_acceleration=acc[3:], balanced_load=fb,
                        residual=float(np.linalg.norm(K @ u - fb) / max(np.linalg.norm(fb), 1e-300)))
            return u, info
        fixed = np.unique(np.asarray(fixed_dofs if fixed_dofs is not None else [], int))
        if len(fixed) == 0:
            raise ValueError("no supports: fix some nodes or use inertia relief")
        free = np.setdiff1d(np.arange(n), fixed)
        Kff = K[free][:, free].tocsc()
        u = np.zeros(n)
        u[free] = _factor(Kff).solve(f[free])
        r = K @ u - f
        info["reaction"] = r
        info["fixed"] = fixed
        return u, info

    def _solve_tied(self, K, f, fixed_dofs, inertia_relief, mass_factor, ties):
        """Static solve with tie constraints by elimination: K_r = T' K T."""
        n = K.shape[0]
        T, keep = self.tie_matrix(ties)
        Kr = (T.T @ K @ T).tocsr()
        info = {}
        col = np.full(n, -1, np.int64)
        col[keep] = np.arange(len(keep))
        if inertia_relief:
            m = self.lumped_mass(mass_factor)
            Phi = self.rigid_modes(self.centre_of_mass(m))
            MPhi = m[:, None] * Phi
            acc = np.linalg.solve(Phi.T @ MPhi, Phi.T @ f)
            fb = f - MPhi @ acc
            skin_like = np.setdiff1d(np.arange(len(self.nodes)), np.asarray(ties[0]))
            anchor = int(skin_like[np.argmin(np.linalg.norm(self.nodes[skin_like] - self.nodes.mean(0), axis=1))])
            fixed = col[6 * anchor + np.arange(6)]
            free = np.setdiff1d(np.arange(len(keep)), fixed)
            q = np.zeros(len(keep))
            q[free] = _factor(Kr[free][:, free]).solve((T.T @ fb)[free])
            u = T @ q
            u -= Phi @ np.linalg.solve(Phi.T @ MPhi, MPhi.T @ u)
            info.update(acceleration=acc[:3], angular_acceleration=acc[3:], balanced_load=fb)
            return u, info
        fixed = np.unique(np.asarray(fixed_dofs if fixed_dofs is not None else [], int))
        fixed = col[fixed]
        fixed = fixed[fixed >= 0]
        if len(fixed) == 0:
            raise ValueError("no supports: fix some nodes or use inertia relief")
        free = np.setdiff1d(np.arange(len(keep)), fixed)
        q = np.zeros(len(keep))
        q[free] = _factor(Kr[free][:, free].tocsc()).solve((T.T @ f)[free])
        u = T @ q
        r = np.zeros(n)
        r[keep[fixed]] = (Kr @ q - T.T @ f)[fixed]
        info["reaction"] = r
        info["fixed"] = keep[fixed]
        return u, info

    # -- recovery --------------------------------------------------------------------
    def stresses(self, u):
        """Element stresses (local axes) at the outer (+n) and inner (-n) fibres, and von Mises."""
        Bm, Bb, _, _ = self._B()
        C = self._C()
        ul = np.einsum("eij,ej->ei", self._T(), u[self._dofs()])
        em = np.einsum("eij,ej->ei", Bm, ul)
        kap = np.einsum("eij,ej->ei", Bb, ul)
        half = 0.5 * self.t[:, None]
        s_top = np.einsum("eij,ej->ei", C, em + half * kap)
        s_bot = np.einsum("eij,ej->ei", C, em - half * kap)
        s_mem = np.einsum("eij,ej->ei", C, em)

        def vm(s):
            return np.sqrt(s[:, 0] ** 2 - s[:, 0] * s[:, 1] + s[:, 1] ** 2 + 3 * s[:, 2] ** 2)
        return {"top": s_top, "bottom": s_bot, "membrane": s_mem, "vm_top": vm(s_top), "vm_bottom": vm(s_bot),
                "vm_membrane": vm(s_mem), "vm": np.maximum(vm(s_top), vm(s_bot))}

    def nodal_average(self, elem_values):
        acc = np.zeros(len(self.nodes))
        wsum = np.zeros(len(self.nodes))
        for i in range(3):
            np.add.at(acc, self.tris[:, i], elem_values * self.area)
            np.add.at(wsum, self.tris[:, i], self.area)
        return acc / np.maximum(wsum, 1e-300)
