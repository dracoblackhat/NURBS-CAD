"""Curvilinear Method of Moments with an Impedance Boundary Condition.

Full-wave reference solver for electrically small / moderate bodies
(captures creeping waves, edge and tip diffraction, multiple interaction and
shadowing that PO misses). Dense direct solve: memory ~ 100 N^2 bytes,
assembly time ~ N^2, solve ~ N^3, so keep the body to a few wavelengths
(``max_unknowns`` = 8000 by default, about 6 GB and a few minutes per
frequency on 4 CPU cores).

Discretisation
--------------
* Every NURBS patch is cut along its knot spans into curvilinear
  quadrilateral cells no longer than lambda / ``cells_per_wavelength``.
  Each cell keeps the exact NURBS shape through a degree-``degree`` tensor
  Chebyshev interpolant of the surface (no flat facets).
* Unknowns: curvilinear rooftop (divergence-conforming) functions, one per
  cell edge shared by two cells. In the cell's parameters (xi, eta) the
  half-function for edge xi = 1 is f = xi S_xi / |S_xi x S_eta|, which has
  constant edge flux and divergence 1 / |S_xi x S_eta|, so the surface
  Jacobian cancels in all integrals. Edges are matched geometrically, so
  periodic seams and multi-patch models connect automatically; collapsed
  edges (poles) carry no unknown.
* Equation: EFIE with the Leontovich condition E_tan = Z_s n x H,
  i.e. M = -Z_s n x J:

      [ L + Z_s (G / 2 - K) ] I = V
      L_mn = j k eta ( <f_m, g f_n> - <div f_m, g div f_n> / k^2 )
      G_mn = <f_m, f_n>,   K_mn = <f_m, grad g x (n' x f_n)>  (principal value)

  with Galerkin testing. Z_s(w) is the normal-incidence surface impedance of
  the material stack (:func:`materials.surface_impedance`), per patch if
  several stacks are given.
* Singular integrals: the static parts 1/R and 1/R^3 of the kernels are
  integrated once per geometry for self and touching/close cell pairs with a
  Duffy (polar) rule centred on the closest point; the smooth remainder and
  all other pairs use tensor Gauss-Legendre.

Conventions (time dependence, angles, polarisation, sigma[..., rx, tx]) are
those of :mod:`curved_cem`.

Limits: IBC is a local, angle-independent model (good for metals and for
coatings with |n| >> 1; use PO-IBC to see the angle dependence of thin
low-index stacks). Closed PEC bodies have EFIE interior resonances at
isolated frequencies; any loss in Z_s damps them. Trimmed faces are not
supported. Cells of neighbouring patches must share whole edges for the
current to cross (non-matching subdivisions leave a slot; the mesh reports
``n_boundary_edges``). Not differentiable w.r.t. the shape.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

from . import curved_cem as cc
from . import materials as mat
from .curved_cem import C0, RCSResult

ETA0 = mat.ETA0

__all__ = ["MoMMesh", "MoMSolver", "build_mesh", "monostatic_rcs", "bistatic_rcs"]


# --------------------------------------------------------------------------
# Cell geometry: tensor Chebyshev interpolant of the NURBS surface
# --------------------------------------------------------------------------


def _lobatto(m: int) -> np.ndarray:
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(m) / (m - 1)))


def _cheb_np(x, m):
    y = 2.0 * np.asarray(x, float) - 1.0
    T = [np.ones_like(y), y]
    for _ in range(2, m):
        T.append(2 * y * T[-1] - T[-2])
    return np.stack(T[:m], -1)


def _cheb(x, m):
    """Chebyshev values and d/dx on [0, 1]; (..., m) each."""
    y = 2.0 * x - 1.0
    T = [jnp.ones_like(y), y]
    D = [jnp.zeros_like(y), jnp.ones_like(y)]
    for _ in range(2, m):
        T.append(2 * y * T[-1] - T[-2])
        D.append(2 * T[-2] + 2 * y * D[-1] - D[-2])
    return jnp.stack(T[:m], -1), 2.0 * jnp.stack(D[:m], -1)


def _cell_eval(coef, xi, eta):
    """r, S_xi, S_eta of one cell (coef (m, m, 3)) at parameter arrays."""
    m = coef.shape[0]
    Tx, Dx = _cheb(xi, m)
    Ty, Dy = _cheb(eta, m)
    r = jnp.einsum("...a,...b,abx->...x", Tx, Ty, coef)
    su = jnp.einsum("...a,...b,abx->...x", Dx, Ty, coef)
    sv = jnp.einsum("...a,...b,abx->...x", Tx, Dy, coef)
    return r, su, sv


def _cell_fields(coef, sign, xi, eta):
    """r (..., 3); F (..., 4, 3) = half-basis * |S_xi x S_eta| for the edges
    [xi=0, xi=1, eta=0, eta=1] (unit outflow each); N = n x F; and the
    Jacobian."""
    r, su, sv = _cell_eval(coef, xi, eta)
    F = jnp.stack([(xi - 1.0)[..., None] * su, xi[..., None] * su,
                   (eta - 1.0)[..., None] * sv, eta[..., None] * sv], -2)
    c = jnp.cross(su, sv)
    J = jnp.linalg.norm(c, axis=-1)
    n = sign * c / jnp.maximum(J, 1e-300)[..., None]
    N = jnp.cross(n[..., None, :], F)
    return r, F, N, J


# --------------------------------------------------------------------------
# Mesh
# --------------------------------------------------------------------------


@dataclass
class MoMMesh:
    coef: np.ndarray  # (C, m, m, 3) Chebyshev coefficients of every cell [m]
    nodes: np.ndarray  # (C, m, m, 3) surface points at the Lobatto nodes [m]
    sign: np.ndarray  # (C,) +1 / -1: outward normal = sign * S_xi x S_eta
    patch: np.ndarray  # (C,) patch index of every cell
    dof_half: np.ndarray  # (N, 2) half-basis index 4 * cell + local edge, [+ side, - side]
    n_boundary_edges: int  # non-degenerate edges without a partner (open rim or mismatch)
    n_degenerate_edges: int
    f_max: float
    cell_size: float  # target edge length [m]

    @property
    def n_cells(self) -> int:
        return int(self.coef.shape[0])

    @property
    def n_dof(self) -> int:
        return int(self.dof_half.shape[0])

    def summary(self) -> str:
        return (f"{self.n_cells} curvilinear cells, {self.n_dof} unknowns, target edge "
                f"{self.cell_size * 1e3:.3g} mm, {self.n_boundary_edges} open edge(s)")


def _edge_nodes(nodes):
    """(C, 4, m, 3): node lines of the edges xi=0, xi=1, eta=0, eta=1."""
    return np.stack([nodes[:, 0, :, :], nodes[:, -1, :, :], nodes[:, :, 0, :], nodes[:, :, -1, :]], 1)


def build_mesh(
    model_or_patches,
    f_max: float,
    length_scale: float = 1.0,
    cells_per_wavelength: float = 10.0,
    degree: int = 4,
    max_cell: Optional[float] = None,
    allow_trimmed: bool = False,
) -> MoMMesh:
    """Curvilinear quad mesh following the knot spans of every patch.

    ``max_cell`` [m] caps the cell edge independently of frequency (default:
    1/12 of the bounding-box diagonal) so low frequencies still resolve the
    shape and the current."""
    patches = list(getattr(model_or_patches, "patches", model_or_patches))
    m = int(degree) + 1
    xs = _lobatto(m)
    lam = C0 / float(f_max)
    allp = np.concatenate([np.asarray(p.ctrlpts, float).reshape(-1, 3) for p in patches]) * length_scale
    diag = float(np.linalg.norm(np.ptp(allp, axis=0)))
    if max_cell is None:
        max_cell = diag / 12.0
    h = min(lam / float(cells_per_wavelength), float(max_cell))

    nodes, sign, pid = [], [], []
    for ip, p in enumerate(patches):
        if not getattr(p, "natural", True) and getattr(p, "wires", None):
            if not allow_trimmed:
                raise NotImplementedError(
                    f"patch {ip} is a trimmed face; MoM-IBC needs untrimmed (natural) patches. "
                    "Pass allow_trimmed=True to mesh the full underlying surface instead.")
            warnings.warn(f"patch {ip}: trim loops ignored, meshing the whole underlying surface")
        ku, kv = np.asarray(p.knots_u, float), np.asarray(p.knots_v, float)
        Lu, Lv = cc._span_lengths(p, length_scale)

        def edges(k, L):
            out = []
            for a, b, l in zip(k[:-1], k[1:], L):
                if b <= a:
                    continue
                n = max(1, int(np.ceil(l / h - 1e-9)))
                e = np.linspace(a, b, n + 1)
                out += list(zip(e[:-1], e[1:]))
            return np.asarray(out)

        eu, ev = edges(ku, Lu), edges(kv, Lv)
        u = (eu[:, :1] + (eu[:, 1:] - eu[:, :1]) * xs[None, :]).ravel()
        v = (ev[:, :1] + (ev[:, 1:] - ev[:, :1]) * xs[None, :]).ravel()
        u = np.clip(u, ku[0], ku[-1])
        v = np.clip(v, kv[0], kv[-1])
        S, _, _ = cc._eval_np(p, *cc.patch_basis_data(p, u, v))
        S = (S * length_scale).reshape(len(eu), m, len(ev), m, 3).transpose(0, 2, 1, 3, 4).reshape(-1, m, m, 3)
        nodes.append(S)
        sign.append(np.full(len(S), -1.0 if p.reversed else 1.0))
        pid.append(np.full(len(S), ip, dtype=int))
    nodes = np.concatenate(nodes)
    sign = np.concatenate(sign)
    pid = np.concatenate(pid)

    # drop cells collapsed to zero area (fully degenerate spans)
    en = _edge_nodes(nodes)
    elen = np.linalg.norm(np.diff(en, axis=2), axis=-1).sum(-1)  # (C, 4)
    tol = 1e-7 * diag
    keep = (elen > tol).sum(1) >= 3
    nodes, sign, pid, en, elen = nodes[keep], sign[keep], pid[keep], en[keep], elen[keep]
    C = len(nodes)

    Vinv = np.linalg.inv(_cheb_np(xs, m))
    coef = np.einsum("ai,bj,cijx->cabx", Vinv, Vinv, nodes)

    # ---- match edges geometrically
    mid_w = _cheb_np(np.array([0.5]), m)[0] @ Vinv  # interpolation weights at the edge midpoint
    mids = np.einsum("i,ceix->cex", mid_w, en)
    ends = en[:, :, [0, -1], :]  # (C, 4, 2, 3)
    live = elen > tol
    idx = np.argwhere(live)  # (E, 2) cell, local
    pts = mids[live]
    tree = cKDTree(pts)
    mtol = 1e-6 * diag
    pairs = tree.query_pairs(mtol, output_type="ndarray")
    count = np.bincount(pairs.ravel(), minlength=len(pts)) if len(pairs) else np.zeros(len(pts), int)
    dof = []
    bad = 0
    for a, b in pairs:
        if count[a] != 1 or count[b] != 1:
            bad += 1
            continue
        ea, eb = ends[idx[a, 0], idx[a, 1]], ends[idx[b, 0], idx[b, 1]]
        same = np.abs(ea - eb).max() < 10 * mtol or np.abs(ea - eb[::-1]).max() < 10 * mtol
        if not same:
            continue
        dof.append((4 * idx[a, 0] + idx[a, 1], 4 * idx[b, 0] + idx[b, 1]))
    if bad:
        warnings.warn(f"{bad} edge match(es) at non-manifold junctions (3+ cells on one edge) were skipped")
    dof = np.asarray(dof, dtype=np.int64).reshape(-1, 2)
    n_boundary = int(live.sum() - 2 * len(dof))
    return MoMMesh(coef=coef, nodes=nodes, sign=sign, patch=pid, dof_half=dof, n_boundary_edges=n_boundary,
                   n_degenerate_edges=int((~live).sum()), f_max=float(f_max), cell_size=float(h))


# --------------------------------------------------------------------------
# Static (frequency independent) singular integrals
# --------------------------------------------------------------------------


def _gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _tensor(n):
    x, w = _gl(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return X.ravel(), Y.ravel(), np.outer(w, w).ravel()


_CORN = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def _duffy(p, s, t, ws, wt):
    """Polar rule on the unit square about apex p (2,): four triangles
    (apex, corner a, corner b). Returns points (4 * n, 2) and weights."""
    va = jnp.asarray(_CORN)
    vb = jnp.asarray(np.roll(_CORN, -1, axis=0))
    e1 = va - p[None, :]  # (4, 2)
    e2 = vb - va
    area2 = jnp.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])  # (4,)
    q = p[None, None, :] + s[None, :, None] * (e1[:, None, :] + t[None, :, None] * e2[:, None, :])
    w = area2[:, None] * (ws * wt * s)[None, :]
    return q.reshape(-1, 2), w.reshape(-1)


def _nearest_param(coef, r0, iters=6):
    """Parameter of the point of a cell closest to r0 (clamped to the cell)."""
    g = jnp.linspace(0.0, 1.0, 5)
    gx, gy = jnp.meshgrid(g, g, indexing="ij")
    rg, _, _ = _cell_eval(coef, gx.ravel(), gy.ravel())
    i = jnp.argmin(jnp.sum((rg - r0) ** 2, -1))
    p = jnp.stack([gx.ravel()[i], gy.ravel()[i]])
    for _ in range(iters):
        r, su, sv = _cell_eval(coef, p[0], p[1])
        Jm = jnp.stack([su, sv], -1)  # (3, 2)
        H = Jm.T @ Jm
        H = H + (1e-9 * jnp.trace(H) + 1e-300) * jnp.eye(2)
        p = jnp.clip(p + jnp.linalg.solve(H, Jm.T @ (r0 - r)), 0.0, 1.0)
    return p


def _make_static(n_outer: int, n_duffy: int):
    xo, yo, wo = (jnp.asarray(a) for a in _tensor(n_outer))
    gs, gw = _gl(n_duffy)
    S, T = np.meshgrid(gs, gs, indexing="ij")
    s, t = jnp.asarray(S.ravel()), jnp.asarray(T.ravel())
    ws, wt = jnp.asarray(np.repeat(gw, n_duffy)), jnp.asarray(np.tile(gw, n_duffy))

    def pair(coef_o, coef_s, sign_s, is_self):
        ro, Fo, _, _ = _cell_fields(coef_o, 1.0, xo, yo)  # (Qo, 3), (Qo, 4, 3)
        p_self = jnp.stack([xo, yo], -1)
        p_near = jax.vmap(lambda r0: _nearest_param(coef_s, r0))(ro)
        p = jnp.where(is_self, p_self, p_near)  # (Qo, 2)
        q, wd = jax.vmap(lambda pp: _duffy(pp, s, t, ws, wt))(p)  # (Qo, Nd, 2), (Qo, Nd)
        rs, Fs, Ns, _ = _cell_fields(coef_s, sign_s, q[..., 0], q[..., 1])  # (Qo, Nd, ...)
        d = ro[:, None, :] - rs
        R = jnp.maximum(jnp.linalg.norm(d, axis=-1), 1e-300)
        g1 = wd / (4 * jnp.pi * R)
        g3 = -wd / (4 * jnp.pi * R**3)
        A0 = jnp.einsum("o,oix,od,odjx->ij", wo, Fo, g1, Fs)
        P0 = jnp.einsum("o,od->", wo, g1)
        X = jnp.cross(d[:, :, None, :], Ns)  # (Qo, Nd, 4, 3)
        K0 = jnp.einsum("o,oix,od,odjx->ij", wo, Fo, g3, X)
        return A0, P0, K0

    @jax.jit
    def run(coef_o, coef_s, sign_s, is_self):
        return jax.lax.map(lambda a: pair(*a), (coef_o, coef_s, sign_s, is_self), batch_size=64)

    return run


# --------------------------------------------------------------------------
# Regular (Gauss) part, per frequency
# --------------------------------------------------------------------------


def _make_regular(batch: int):
    @jax.jit
    def run(k, r, w, F, N, near, zs_cell, hA, hB):
        # r (C, Q, 3) centred; w (Q,); F, N (C, Q, 4, 3); zs_cell (C,) surface
        # impedance of the source cell; hA / hB (N,) half functions of every unknown.
        # Returns rows = half functions (C, 4), columns already reduced to unknowns.
        wF = w[None, :, None, None] * F
        wN = w[None, :, None, None] * N
        FR = jnp.cross(wF, r[:, :, None, :])  # (w F) x r
        RN = jnp.cross(r[:, :, None, :], wN)  # r' x (w N)
        fourpi = 4 * jnp.pi

        def obs(a):
            ro, wFo, FRo, nr = a  # (Q, 3), (Q, 4, 3), (Q, 4, 3), (C,)
            d = ro[:, None, None, :] - r[None]  # (Q, C, Q, 3)
            R2 = jnp.sum(d * d, -1)
            R = jnp.sqrt(jnp.maximum(R2, 1e-300))
            x = k * R
            e = jnp.exp(-1j * x)
            Gf = e / (fourpi * R)
            Gs = -1j * k * jnp.exp(-0.5j * x) * jnp.sinc(x / (2 * jnp.pi)) / fourpi
            gf = -(1 + 1j * x) * e / (fourpi * R * R2)
            num = jnp.where(x < 1e-2, 0.5 * x**2 - 1j * x**3 / 3 - x**4 / 8, (1 + 1j * x) * e - 1)
            gs = jnp.where(R2 < 1e-200, 0.0, -num / (fourpi * R * jnp.maximum(R2, 1e-300)))
            nm = nr[None, :, None]
            G = jnp.where(nm, Gs, Gf)
            g = jnp.where(nm, gs, gf)
            A = jnp.einsum("pix,pcjx->icj", wFo, jnp.einsum("pcq,cqjx->pcjx", G, wF))
            Phi = jnp.einsum("p,pcq,q->c", w, G, w)
            K1 = jnp.einsum("pix,pcjx->icj", FRo, jnp.einsum("pcq,cqjx->pcjx", g, wN))
            K2 = jnp.einsum("pix,pcjx->icj", wFo, jnp.einsum("pcq,cqjx->pcjx", g, RN))
            H = 1j * k * ETA0 * (A - Phi[None, :, None] / k**2) - (K1 - K2) * zs_cell[None, :, None]
            H = H.reshape(4, -1)
            return H[:, hA] - H[:, hB]  # (4, N)

        return jax.lax.map(obs, (r, wF, FR, near), batch_size=batch)

    return run


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------


class MoMSolver:
    """EFIE-IBC solver on a :class:`MoMMesh`.

    ``stack``: one material stack (see :mod:`materials`) or one per patch
    (``patch_material`` maps patch -> stack index, default identity).
    ``quad``: Gauss points per cell edge for the regular integrals;
    ``near_outer`` / ``near_duffy``: orders of the singular rule.
    """

    def __init__(self, mesh: MoMMesh, stack=None, patch_material: Optional[Sequence[int]] = None,
                 quad: int = 3, near_outer: int = 4, near_duffy: int = 6, near_radius: float = 0.2,
                 max_unknowns: int = 8000, log: Optional[Callable[[str], None]] = None):
        self.mesh = mesh
        self.log = log or (lambda s: None)
        C, N = mesh.n_cells, mesh.n_dof
        if N == 0:
            raise ValueError("mesh has no interior edges (nothing to solve)")
        if N > max_unknowns:
            gb = 16 * (4 * C * N + 2 * N * N) / 1e9
            raise MemoryError(
                f"MoM-IBC: {N} unknowns (about {gb:.0f} GB of dense matrices) exceeds max_unknowns={max_unknowns}. "
                "Lower the frequency, use fewer cells_per_wavelength, raise max_unknowns, or use PO-IBC.")

        if isinstance(stack, (list, tuple)):
            self.stacks = [mat.as_stack(s) for s in stack]
            n_p = int(mesh.patch.max()) + 1
            pm = np.arange(n_p) if patch_material is None else np.asarray(patch_material, int)
            if len(self.stacks) == 1:
                pm = np.zeros(n_p, int)
            elif pm.max() >= len(self.stacks) or len(pm) < n_p:
                raise ValueError("stack list / patch_material do not cover all patches")
            self.cell_mat = pm[mesh.patch]
        else:
            self.stacks = [mat.as_stack(stack)]
            self.cell_mat = np.zeros(C, int)

        # regular quadrature data
        xq, yq, wq = _tensor(quad)
        self.w = wq
        coef, sign = jnp.asarray(mesh.coef), jnp.asarray(mesh.sign)
        fields = jax.jit(jax.vmap(lambda c, s, x, y: _cell_fields(c, s, x, y), in_axes=(0, 0, None, None)))
        r, F, Nf, _ = fields(coef, sign, jnp.asarray(xq), jnp.asarray(yq))
        self.r0 = np.asarray(jnp.mean(r.reshape(-1, 3), 0))
        self.r, self.F, self.N = np.asarray(r), np.asarray(F), np.asarray(Nf)

        # signed incidence: dof -> half functions
        rows = np.repeat(np.arange(N), 2)
        vals = np.tile([1.0, -1.0], N)
        self.S = sp.csr_matrix((vals, (rows, mesh.dof_half.ravel())), shape=(N, 4 * C))

        # Gram matrices per material (frequency independent)
        xg, yg, wg = _tensor(8)
        _, Fg, _, Jg = fields(coef, sign, jnp.asarray(xg), jnp.asarray(yg))
        gl = np.asarray(jnp.einsum("q,cqix,cqjx,cq->cij", jnp.asarray(wg), Fg, Fg, 1.0 / jnp.maximum(Jg, 1e-300)))
        self.gram = []  # sparse (N, N), one per material
        for mi in range(len(self.stacks)):
            blk = sp.block_diag([sp.csr_matrix(g) for g in gl * (self.cell_mat == mi)[:, None, None]], format="csr")
            self.gram.append((self.S @ blk @ self.S.T).tocsr())

        # near pairs (self, touching and close cells)
        m = mesh.nodes.shape[1]
        pts = mesh.nodes.reshape(-1, 3)
        en = _edge_nodes(mesh.nodes)
        elen = np.linalg.norm(np.diff(en, axis=2), axis=-1).sum(-1)
        rad = near_radius * float(np.median(elen[elen > 0]))
        pr = cKDTree(pts).query_pairs(rad, output_type="ndarray") // (m * m)
        pr = pr[pr[:, 0] != pr[:, 1]]
        pr = np.unique(np.concatenate([pr, pr[:, ::-1], np.repeat(np.arange(C)[:, None], 2, 1)]), axis=0)
        self.pairs = pr
        near = np.zeros((C, C), bool)
        near[pr[:, 0], pr[:, 1]] = True
        self.near = near
        self.log(f"MoM-IBC: {mesh.summary()}; {len(pr)} near cell pairs")
        static = _make_static(near_outer, near_duffy)
        A0, P0, K0 = static(coef[pr[:, 0]], coef[pr[:, 1]], sign[pr[:, 1]], jnp.asarray(pr[:, 0] == pr[:, 1]))
        self.A0, self.P0, self.K0 = np.asarray(A0), np.asarray(P0), np.asarray(K0)

        per_cell = 16 * (len(wq) ** 2) * C * 40  # bytes of temporaries per observation cell (rough)
        self._regular = _make_regular(int(np.clip(2e9 // max(per_cell, 1), 1, 256)))

    # -- matrices ----------------------------------------------------------
    def surface_impedances(self, freq: float) -> np.ndarray:
        return np.array([complex(np.asarray(mat.surface_impedance(s, freq))[0]) for s in self.stacks])

    def system_matrix(self, freq: float) -> np.ndarray:
        """Dense impedance matrix (N, N) at ``freq`` [Hz]."""
        mesh, C = self.mesh, self.mesh.n_cells
        k = 2 * np.pi * freq / C0
        zs = self.surface_impedances(freq)
        zc = zs[self.cell_mat]
        hA, hB = mesh.dof_half[:, 0], mesh.dof_half[:, 1]
        H = self._regular(k, jnp.asarray(self.r - self.r0), jnp.asarray(self.w), jnp.asarray(self.F),
                          jnp.asarray(self.N), jnp.asarray(self.near), jnp.asarray(zc), jnp.asarray(hA),
                          jnp.asarray(hB))
        H = np.asarray(H).reshape(4 * C, -1)  # (4C, N)
        Z = H[hA] - H[hB]
        del H
        # static singular parts of the near pairs (sparse in half-function space)
        ci, cj = self.pairs[:, 0], self.pairs[:, 1]
        blk = 1j * k * ETA0 * (self.A0 - self.P0[:, None, None] / k**2) - self.K0 * zc[cj][:, None, None]
        l = np.arange(4)
        rows = (4 * ci[:, None, None] + l[None, :, None]) + 0 * l[None, None, :]
        cols = (4 * cj[:, None, None] + l[None, None, :]) + 0 * l[None, :, None]
        Hs = sp.csr_matrix((blk.ravel(), (rows.ravel(), cols.ravel())), shape=(4 * C, 4 * C))
        Z += (self.S @ Hs @ self.S.T).toarray()
        for z, g in zip(zs, self.gram):
            if z != 0:
                Z += (0.5 * z * g).toarray()
        return Z

    def _half_moments(self, k, dirs, vecs, use_N, sign):
        """sum_p w vec . (F or N) exp(sign j k dir . r) -> (4C, A, 2)."""
        fld = self.N if use_N else self.F
        ph = np.exp(sign * 1j * k * np.einsum("cqx,ax->cqa", self.r, dirs))  # (C, Q, A)
        proj = np.einsum("cqix,apx->cqiap", fld, vecs)  # (C, Q, 4, A, 2)
        out = np.einsum("q,cqa,cqiap->ciap", self.w, ph, proj)
        return out.reshape(-1, dirs.shape[0], 2)

    def scatter(self, freqs, k_inc, s_obs, e_inc, e_obs):
        """Complex amplitudes ``I`` (F, A, 2, 2) [receive, transmit], same
        normalisation as :func:`curved_cem.po_scattering`
        (sigma = k^2 / pi |I|^2)."""
        freqs = np.atleast_1d(np.asarray(freqs, float))
        k_inc, s_obs = np.asarray(k_inc, float), np.asarray(s_obs, float)
        e_inc, e_obs = np.asarray(e_inc, float), np.asarray(e_obs, float)
        A = k_inc.shape[0]
        # distinct illuminations (bistatic sweeps share one)
        key = np.round(np.concatenate([k_inc, e_inc.reshape(A, 6)], 1), 12)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).ravel()
        h_obs = np.cross(s_obs[:, None, :], e_obs)
        out = np.zeros((len(freqs), A, 2, 2), complex)
        self.currents = []
        for fi, f in enumerate(freqs):
            k = 2 * np.pi * f / C0
            Z = self.system_matrix(float(f))
            lu = scipy.linalg.lu_factor(Z, overwrite_a=True, check_finite=False)
            V = self.S @ self._half_moments(k, k_inc[first], e_inc[first], False, -1.0).reshape(-1, len(first) * 2)
            X = scipy.linalg.lu_solve(lu, V, check_finite=False).reshape(-1, len(first), 2)  # (N, U, tx)
            del lu, Z
            zs = self.surface_impedances(float(f))
            RJ = self._half_moments(k, s_obs, e_obs, False, 1.0)  # (4C, A, rx)
            RM = self._half_moments(k, s_obs, h_obs, True, 1.0)
            RM *= np.repeat(zs[self.cell_mat], 4)[:, None, None]
            Rw = (self.S @ (ETA0 * RJ - RM).reshape(self.S.shape[1], -1)).reshape(-1, A, 2)  # (N, A, rx)
            out[fi] = 0.5 * np.einsum("nar,nat->art", Rw, X[:, inv, :])
            self.currents.append(X)
            self.log(f"MoM-IBC: {f / 1e9:.4g} GHz solved ({self.mesh.n_dof} unknowns, "
                     f"Zs = {', '.join(f'{z:.4g}' for z in zs)} ohm)")
        return out


# --------------------------------------------------------------------------
# High-level sweeps
# --------------------------------------------------------------------------


def _solver(model, freqs, stack, length_scale, cells_per_wavelength, degree, max_cell, patch_material, mesh,
            solver_kw, log):
    if mesh is None:
        mesh = build_mesh(model, float(np.max(freqs)), length_scale, cells_per_wavelength, degree, max_cell)
    if mesh.n_boundary_edges and log:
        log(f"MoM-IBC: {mesh.n_boundary_edges} cell edge(s) have no neighbour (open rim or non-matching patches)")
    return MoMSolver(mesh, stack, patch_material, log=log, **(solver_kw or {}))


def monostatic_rcs(model, freqs, az, el, stack=None, length_scale: float = 1.0,
                   cells_per_wavelength: float = 10.0, degree: int = 4, max_cell: Optional[float] = None,
                   patch_material: Optional[Sequence[int]] = None, mesh: Optional[MoMMesh] = None,
                   solver_kw: Optional[dict] = None, log: Optional[Callable[[str], None]] = None) -> RCSResult:
    """Monostatic MoM-IBC RCS over frequencies x angles (same result layout
    as :func:`curved_cem.monostatic_rcs`)."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    s = _solver(model, freqs, stack, length_scale, cells_per_wavelength, degree, max_cell, patch_material, mesh,
                solver_kw, log)
    az, el = cc._grid(az, el)
    rhat = np.asarray(cc.direction(az.ravel(), el.ravel()))
    e = np.asarray(cc.pol_basis(az.ravel(), el.ravel()))
    I = s.scatter(freqs, -rhat, rhat, e, e)
    sig = np.asarray(cc._sigma(jnp.asarray(I), freqs)).reshape((len(freqs),) + az.shape + (2, 2))
    return RCSResult(freqs, az, el, sig, "monostatic")


def bistatic_rcs(model, freqs, inc_az: float, inc_el: float, az, el, stack=None, length_scale: float = 1.0,
                 cells_per_wavelength: float = 10.0, degree: int = 4, max_cell: Optional[float] = None,
                 patch_material: Optional[Sequence[int]] = None, mesh: Optional[MoMMesh] = None,
                 solver_kw: Optional[dict] = None, log: Optional[Callable[[str], None]] = None) -> RCSResult:
    """Bistatic MoM-IBC RCS (one solve per frequency, receiver swept)."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    s = _solver(model, freqs, stack, length_scale, cells_per_wavelength, degree, max_cell, patch_material, mesh,
                solver_kw, log)
    az, el = cc._grid(az, el)
    A = az.size
    ki = -np.broadcast_to(np.asarray(cc.direction(inc_az, inc_el)), (A, 3))
    ei = np.broadcast_to(np.asarray(cc.pol_basis(inc_az, inc_el)), (A, 2, 3))
    so = np.asarray(cc.direction(az.ravel(), el.ravel()))
    eo = np.asarray(cc.pol_basis(az.ravel(), el.ravel()))
    I = s.scatter(freqs, ki, so, ei, eo)
    sig = np.asarray(cc._sigma(jnp.asarray(I), freqs)).reshape((len(freqs),) + az.shape + (2, 2))
    return RCSResult(freqs, az, el, sig, "bistatic", float(inc_az), float(inc_el))
