"""Plane-stress Q4 finite elements on a regular grid, differentiable through JAX.

The grid holds elements only where the plate has material, so excluded cells do
not exist in the model. ``make_solver`` returns ``solve(E, F) -> U`` with a
custom VJP: the adjoint system reuses the forward operator, so reverse-mode
differentiation of anything built on the displacements costs one extra solve.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def q4_stiffness(nu: float) -> np.ndarray:
    """8x8 stiffness of a square bilinear element, unit modulus and thickness.

    Node order: (0,0), (1,0), (1,1), (0,1); dofs (u, v) per node.
    """
    k = np.array([1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
                  -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8])
    i = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1],
                  [3, 6, 5, 0, 7, 2, 1, 4], [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6],
                  [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]])
    return k[i] / (1 - nu**2)


def q4_centre_strain(h: float) -> np.ndarray:
    """3x8 matrix: element dofs -> (exx, eyy, gxy) at the element centre."""
    B = np.zeros((3, 8))
    dx = np.array([-1, 1, 1, -1]) / (2 * h)
    dy = np.array([-1, -1, 1, 1]) / (2 * h)
    B[0, 0::2] = dx
    B[1, 1::2] = dy
    B[2, 0::2] = dy
    B[2, 1::2] = dx
    return B


def plane_stress_matrix(nu: float) -> np.ndarray:
    return np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)


def grid_mesh(active: np.ndarray):
    """Compact numbering of the elements and nodes of the active cells.

    Returns ``cells`` (ne, 2) grid indices, ``edof`` (ne, 8), ``node_ij`` (nn, 2).
    """
    nx, ny = active.shape
    cells = np.argwhere(active)
    i, j = cells[:, 0], cells[:, 1]
    corner = np.stack([i * (ny + 1) + j, (i + 1) * (ny + 1) + j,
                       (i + 1) * (ny + 1) + j + 1, i * (ny + 1) + j + 1], axis=1)
    used, inv = np.unique(corner, return_inverse=True)
    nodes = inv.reshape(corner.shape)
    edof = np.stack([2 * nodes, 2 * nodes + 1], axis=2).reshape(len(cells), 8)
    node_ij = np.column_stack([used // (ny + 1), used % (ny + 1)])
    return cells, edof, node_ij


def assemble(edof: np.ndarray, KE: np.ndarray, E: np.ndarray, ndof: int):
    """Sparse stiffness for element moduli ``E`` (includes the thickness)."""
    import scipy.sparse as sp
    iK = np.repeat(edof, 8, axis=1).ravel()
    jK = np.tile(edof, (1, 8)).ravel()
    data = (E[:, None] * KE.ravel()[None, :]).ravel()
    return sp.csc_matrix((data, (iK, jK)), shape=(ndof, ndof))


class _Direct:
    """SciPy sparse factorisation with a fixed pattern; the factor is cached per ``E``."""

    def __init__(self, edof, KE, ndof, fixed):
        free = np.ones(ndof, bool)
        free[fixed] = False
        self.free = np.nonzero(free)[0]
        new = -np.ones(ndof, np.int64)
        new[self.free] = np.arange(len(self.free))
        iK = new[np.repeat(edof, 8, axis=1).ravel()]
        jK = new[np.tile(edof, (1, 8)).ravel()]
        keep = (iK >= 0) & (jK >= 0)
        n = len(self.free)
        key = jK[keep] * n + iK[keep]                 # column-major
        uniq, self.inv = np.unique(key, return_inverse=True)
        self.keep, self.n, self.ndof = keep, n, ndof
        self.indices = (uniq % n).astype(np.int32)
        self.indptr = np.searchsorted(uniq // n, np.arange(n + 1)).astype(np.int32)
        self.nnz = len(uniq)
        self.ke = KE.ravel()
        self._E, self._lu = None, None

    def factor(self, E):
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu
        if self._E is None or not np.array_equal(E, self._E):
            data = (E[:, None] * self.ke[None, :]).ravel()[self.keep]
            vals = np.bincount(self.inv, weights=data, minlength=self.nnz)
            K = sp.csc_matrix((vals, self.indices, self.indptr), shape=(self.n, self.n))
            self._lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                            options={"SymmetricMode": True})
            self._E = np.array(E)
        return self._lu

    def __call__(self, E, F):
        lu = self.factor(np.asarray(E))
        F = np.asarray(F)
        U = np.zeros_like(F)
        U[:, self.free] = lu.solve(np.ascontiguousarray(F[:, self.free].T)).T
        return U


def make_solver(edof: np.ndarray, KE: np.ndarray, ndof: int, fixed: np.ndarray,
                method: str = "direct", tol: float = 1e-10, maxiter: int = 20000):
    """``solve(E, F)``: displacements (ncase, ndof) for element moduli E and loads F."""
    edof_j, KE_j = jnp.asarray(edof), jnp.asarray(KE)
    mask = np.ones(ndof)
    mask[fixed] = 0.0
    mask_j = jnp.asarray(mask)

    if method == "direct":
        direct = _Direct(edof, KE, ndof, fixed)

        def raw(E, F):
            return jax.pure_callback(direct, jax.ShapeDtypeStruct(F.shape, F.dtype), E, F,
                                     vmap_method="sequential")
    elif method == "cg":
        from jax.scipy.sparse.linalg import cg

        def raw(E, F):
            diag = jnp.zeros(ndof).at[edof_j].add(E[:, None] * jnp.diag(KE_j)[None, :])
            diag = jnp.where(mask_j > 0, diag, 1.0)

            def matvec(v):
                u = v * mask_j
                fe = jnp.einsum("e,ij,ej->ei", E, KE_j, u[edof_j])
                return jnp.zeros(ndof).at[edof_j].add(fe) * mask_j + v * (1 - mask_j)

            def one(f):
                x, _ = cg(matvec, f * mask_j, tol=tol, maxiter=maxiter, M=lambda r: r / diag)
                return x * mask_j
            return jax.vmap(one)(F)
    else:
        raise ValueError(f"unknown solver {method!r}")

    @jax.custom_vjp
    def solve(E, F):
        return raw(E, F)

    def fwd(E, F):
        U = raw(E, F)
        return U, (E, U)

    def bwd(res, Ubar):
        E, U = res
        lam = raw(E, Ubar * mask_j)
        dE = -jnp.einsum("cei,ij,cej->e", lam[:, edof_j], KE_j, U[:, edof_j])
        return dE, lam

    solve.defvjp(fwd, bwd)
    return solve
