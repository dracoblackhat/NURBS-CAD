"""Curvilinear Method of Moments with an Impedance Boundary Condition.

Full-wave solver for electrically small / moderate bodies (captures
creeping waves, edge and tip diffraction, multiple interaction and shadowing
that PO misses). Dense direct solve with ``jax.numpy.linalg.solve``; the
whole chain control points -> curved cells -> matrices -> solve -> far field
is JAX, so ``jax.grad`` gives exact discrete shape (and coating) gradients
for small high-precision refinements.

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
* Leontovich condition n x E = Z_s n x (n x H), i.e. E_tan = Z_s n x H and
  M = -Z_s n x J. Galerkin testing with f_m:

      EFIE-IBC   A_E = L + Z_s (G / 2 - K)                    b_E = <f, E_inc>
      MFIE-IBC   A_H = G / 2 - K_n + P^T L P_Z / eta^2        b_H = <f, n x H_inc>
      CFIE       alpha A_E + (1 - alpha) eta A_H

      L_mn  = j k eta ( <f_m, g f_n> - <div f_m, g div f_n> / k^2 )
      K_mn  = <f_m, grad g x (n' x f_n)>,  K_n,mn = <f_m, n x (grad g x f_n)>   (principal values)
      G_mn  = <f_m, f_n>  (impedance mass matrix; Z_IBC = Z_s G)

  In the MFIE the magnetic current's hypersingular term is evaluated with
  M and the rotated test function projected onto the rooftop space
  (P = G^-1 <f, n x f>, P_Z the same weighted by Z_s). For Z_s = 0 this is
  the textbook PEC CFIE. ``formulation="efie"`` drops the MFIE rows.
  Z_s(w) is the normal-incidence surface impedance of the material stack
  (:func:`materials.surface_impedance`), per patch if several stacks are
  given.
* Singular integrals: the static parts 1/R and 1/R^3 of the kernels are
  integrated once per geometry for self and touching/close cell pairs with a
  Duffy (polar) rule centred on the closest point (singularity subtraction);
  the smooth remainder and all other pairs use tensor Gauss-Legendre.

Conventions (time dependence, angles, polarisation, sigma[..., rx, tx]) are
those of :mod:`curved_cem`.

Limits: IBC is a local, angle-independent model (good for metals and for
coatings with |n| >> 1; use PO-IBC to see the angle dependence of thin
low-index stacks). Memory ~ 100 N^2 bytes forward; reverse-mode gradients
keep all kernel values, so they are for roughly N < 1500 unknowns on 16 GB.
Trimmed faces are not supported. Cells of neighbouring patches must share
whole edges for the current to cross (the mesh reports
``n_boundary_edges``). The mesh topology is fixed while differentiating.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree

import jax
import jax.numpy as jnp

from . import curved_cem as cc
from . import materials as mat
from .curved_cem import C0, RCSResult

ETA0 = mat.ETA0

__all__ = ["MoMMesh", "MoMSolver", "build_mesh", "monostatic_rcs", "bistatic_rcs", "make_monostatic_fn"]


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
class _PatchTab:
    """Basis tabulation of one patch at the Lobatto nodes of all its cells."""

    Nu: np.ndarray  # (Mu * m, nu)
    Nv: np.ndarray  # (Mv * m, nv)
    weights: np.ndarray  # (nu, nv)
    offset: int
    shape: tuple
    mu: int
    mv: int


@dataclass
class MoMMesh:
    tabs: List[_PatchTab]
    keep: np.ndarray  # indices of the non-collapsed cells in patch order
    length_scale: float
    vinv: np.ndarray  # (m, m) node values -> Chebyshev coefficients
    nodes: np.ndarray  # (C, m, m, 3) surface points at the Lobatto nodes [m]
    coef: np.ndarray  # (C, m, m, 3) Chebyshev coefficients of every cell [m]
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

    def nodes_of(self, x):
        """Cell nodes (C, m, m, 3) [m] as a differentiable function of the
        packed control points ``x`` (N, 3) (:func:`cad_io.pack_control_points`)."""
        x = jnp.asarray(x)
        m = self.vinv.shape[0]
        out = []
        for t in self.tabs:
            nu, nv = t.shape
            P = x[t.offset: t.offset + nu * nv].reshape(nu, nv, 3)
            w = jnp.asarray(t.weights)
            Nu, Nv = jnp.asarray(t.Nu), jnp.asarray(t.Nv)
            S = jnp.einsum("ai,bj,ijc->abc", Nu, Nv, P * w[..., None]) / (Nu @ w @ Nv.T)[..., None]
            out.append(S.reshape(t.mu, m, t.mv, m, 3).transpose(0, 2, 1, 3, 4).reshape(-1, m, m, 3))
        return jnp.concatenate(out)[jnp.asarray(self.keep)] * self.length_scale

    def coef_of(self, x):
        V = jnp.asarray(self.vinv)
        return jnp.einsum("ai,bj,cijx->cabx", V, V, self.nodes_of(x))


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

    tabs, nodes, sign, pid, off = [], [], [], [], 0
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
        u = np.clip((eu[:, :1] + (eu[:, 1:] - eu[:, :1]) * xs[None, :]).ravel(), ku[0], ku[-1])
        v = np.clip((ev[:, :1] + (ev[:, 1:] - ev[:, :1]) * xs[None, :]).ravel(), kv[0], kv[-1])
        Nu, _, Nv, _ = cc.patch_basis_data(p, u, v)
        nu, nv = p.ctrlpts.shape[:2]
        w = np.asarray(p.weights, float)
        tabs.append(_PatchTab(Nu, Nv, w, off, (nu, nv), len(eu), len(ev)))
        off += nu * nv
        S = np.einsum("ai,bj,ijc->abc", Nu, Nv, p.ctrlpts * w[..., None]) / (Nu @ w @ Nv.T)[..., None]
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
    keep = np.flatnonzero((elen > tol).sum(1) >= 3)
    nodes, sign, pid, en, elen = nodes[keep], sign[keep], pid[keep], en[keep], elen[keep]

    Vinv = np.linalg.inv(_cheb_np(xs, m))
    coef = np.einsum("ai,bj,cijx->cabx", Vinv, Vinv, nodes)

    # ---- match edges geometrically
    mid_w = _cheb_np(np.array([0.5]), m)[0] @ Vinv  # interpolation weights at the edge midpoint
    mids = np.einsum("i,ceix->cex", mid_w, en)
    ends = en[:, :, [0, -1], :]  # (C, 4, 2, 3)
    live = elen > tol
    idx = np.argwhere(live)  # (E, 2) cell, local
    pts = mids[live]
    mtol = 1e-6 * diag
    pairs = cKDTree(pts).query_pairs(mtol, output_type="ndarray")
    count = np.bincount(pairs.ravel(), minlength=len(pts)) if len(pairs) else np.zeros(len(pts), int)
    dof, bad = [], 0
    for a, b in pairs:
        if count[a] != 1 or count[b] != 1:
            bad += 1
            continue
        ea, eb = ends[idx[a, 0], idx[a, 1]], ends[idx[b, 0], idx[b, 1]]
        if not (np.abs(ea - eb).max() < 10 * mtol or np.abs(ea - eb[::-1]).max() < 10 * mtol):
            continue
        dof.append((4 * idx[a, 0] + idx[a, 1], 4 * idx[b, 0] + idx[b, 1]))
    if bad:
        warnings.warn(f"{bad} edge match(es) at non-manifold junctions (3+ cells on one edge) were skipped")
    dof = np.asarray(dof, dtype=np.int64).reshape(-1, 2)
    return MoMMesh(tabs=tabs, keep=keep, length_scale=float(length_scale), vinv=Vinv, nodes=nodes, coef=coef,
                   sign=sign, patch=pid, dof_half=dof, n_boundary_edges=int(live.sum() - 2 * len(dof)),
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
    """Parameter of the point of a cell closest to r0 (clamped to the cell).
    Only steers the quadrature, so it is excluded from differentiation."""
    coef, r0 = jax.lax.stop_gradient(coef), jax.lax.stop_gradient(r0)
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
    return jax.lax.stop_gradient(p)


def _make_static(n_outer: int, n_duffy: int):
    xo, yo, wo = (jnp.asarray(a) for a in _tensor(n_outer))
    gs, gw = _gl(n_duffy)
    S, T = np.meshgrid(gs, gs, indexing="ij")
    s, t = jnp.asarray(S.ravel()), jnp.asarray(T.ravel())
    ws, wt = jnp.asarray(np.repeat(gw, n_duffy)), jnp.asarray(np.tile(gw, n_duffy))

    def apex(coef_o, coef_s, is_self):
        ro, _, _ = _cell_eval(coef_o, xo, yo)
        p_self = jnp.stack([xo, yo], -1)
        p_near = jax.vmap(lambda r0: _nearest_param(coef_s, r0))(ro)
        return jnp.where(is_self, p_self, p_near)  # (Qo, 2)

    def pair(coef_o, sign_o, coef_s, sign_s, p):
        ro, Fo, No, _ = _cell_fields(coef_o, sign_o, xo, yo)  # (Qo, 3), (Qo, 4, 3)
        q, wd = jax.vmap(lambda pp: _duffy(pp, s, t, ws, wt))(p)  # (Qo, Nd, 2), (Qo, Nd)
        rs, Fs, Ns, _ = _cell_fields(coef_s, sign_s, q[..., 0], q[..., 1])  # (Qo, Nd, ...)
        d = ro[:, None, :] - rs
        R = jnp.sqrt(jnp.maximum(jnp.sum(d * d, -1), 1e-300))
        g1 = wd / (4 * jnp.pi * R)
        g3 = -wd / (4 * jnp.pi * R**3)
        A0 = jnp.einsum("o,oix,od,odjx->ij", wo, Fo, g1, Fs)
        P0 = jnp.einsum("o,od->", wo, g1)
        K0 = jnp.einsum("o,oix,od,odjx->ij", wo, Fo, g3, jnp.cross(d[:, :, None, :], Ns))
        Kn0 = -jnp.einsum("o,oix,od,odjx->ij", wo, No, g3, jnp.cross(d[:, :, None, :], Fs))
        return A0, P0, K0, Kn0

    @jax.jit
    def run(coef_o, sign_o, coef_s, sign_s, p):
        return jax.lax.map(lambda a: pair(*a), (coef_o, sign_o, coef_s, sign_s, p), batch_size=64)

    @jax.jit
    def apexes(coef_o, coef_s, is_self):
        return jax.lax.map(lambda a: apex(*a), (coef_o, coef_s, is_self), batch_size=256)

    return run, apexes


# --------------------------------------------------------------------------
# Regular (Gauss) part, per frequency
# --------------------------------------------------------------------------


def _make_regular(batch: int, with_kn: bool):
    @jax.jit
    def run(k, r, w, F, N, near, zs_cell, hA, hB):
        # r (C, Q, 3) centred; w (Q,); F, N (C, Q, 4, 3); zs_cell (C,) surface
        # impedance of the source cell; hA / hB (N,) half functions of every unknown.
        # Rows = half functions (C, 4); columns already reduced to unknowns.
        wF = w[None, :, None, None] * F
        wN = w[None, :, None, None] * N
        FR = jnp.cross(wF, r[:, :, None, :])  # (w F) x r
        RN = jnp.cross(r[:, :, None, :], wN)  # r' x (w N)
        NR = jnp.cross(wN, r[:, :, None, :])
        RF = jnp.cross(r[:, :, None, :], wF)
        fourpi = 4 * jnp.pi

        def red(H):
            H = H.reshape(4, -1)
            return H[:, hA] - H[:, hB]

        def obs(a):
            ro, wFo, FRo, wNo, NRo, nr = a
            d = ro[:, None, None, :] - r[None]  # (Q, C, Q, 3)
            R2 = jnp.sum(d * d, -1)
            ok = R2 > 1e-200
            R2s = jnp.where(ok, R2, 1.0)
            Rs = jnp.sqrt(R2s)
            x = jnp.where(ok, k * Rs, 0.0)
            e = jnp.exp(-1j * x)
            Gf = e / (fourpi * Rs)
            Gs = -1j * k * jnp.exp(-0.5j * x) * jnp.sinc(x / (2 * jnp.pi)) / fourpi
            gf = -(1 + 1j * x) * e / (fourpi * Rs * R2s)
            num = jnp.where(x < 1e-2, 0.5 * x**2 - 1j * x**3 / 3 - x**4 / 8, (1 + 1j * x) * e - 1)
            gs = jnp.where(ok, -num / (fourpi * Rs * R2s), 0.0)
            nm = nr[None, :, None]
            G = jnp.where(nm, Gs, Gf)
            g = jnp.where(nm, gs, gf)
            con = lambda U, kern, V: jnp.einsum("pix,pcjx->icj", U, jnp.einsum("pcq,cqjx->pcjx", kern, V))
            A = con(wFo, G, wF)
            Phi = jnp.einsum("p,pcq,q->c", w, G, w)
            L = red(1j * k * ETA0 * (A - Phi[None, :, None] / k**2))
            KZ = red((con(FRo, g, wN) - con(wFo, g, RN)) * zs_cell[None, :, None])
            if with_kn:
                Kn = red(-(con(NRo, g, wF) - con(wNo, g, RF)))
            else:
                Kn = jnp.zeros((4, 1), L.dtype)
            return L, KZ, Kn

        return jax.lax.map(obs, (r, wF, FR, wN, NR, near), batch_size=batch)

    return run


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------


class MoMSolver:
    """CFIE / EFIE solver with the Leontovich IBC on a :class:`MoMMesh`.

    ``stack``: one material stack (see :mod:`materials`) or one per patch
    (``patch_material`` maps patch -> stack index, default identity).
    ``formulation``: "cfie" (default, no interior resonances) or "efie".
    ``alpha``: CFIE weight of the EFIE (0.85: the MFIE rows only need to
    remove the resonances; their rotated-rooftop terms are less accurate
    for large |Z_s|).
    ``quad``: Gauss points per cell edge for the regular integrals;
    ``near_outer`` / ``near_duffy``: orders of the singular rule.
    """

    def __init__(self, mesh: MoMMesh, stack=None, patch_material: Optional[Sequence[int]] = None,
                 formulation: str = "cfie", alpha: float = 0.85,
                 quad: int = 3, near_outer: int = 4, near_duffy: int = 6, near_radius: float = 0.2,
                 max_unknowns: int = 8000, log: Optional[Callable[[str], None]] = None):
        self.mesh = mesh
        self.log = log or (lambda s: None)
        C, N = mesh.n_cells, mesh.n_dof
        if N == 0:
            raise ValueError("mesh has no interior edges (nothing to solve)")
        if N > max_unknowns:
            gb = 16 * (8 * C * N + 6 * N * N) / 1e9
            raise MemoryError(
                f"MoM-IBC: {N} unknowns (about {gb:.0f} GB of dense matrices) exceeds max_unknowns={max_unknowns}. "
                "Lower the frequency, use fewer cells_per_wavelength, raise max_unknowns, or use PO-IBC.")
        formulation = str(formulation).lower()
        if formulation not in ("cfie", "efie"):
            raise ValueError("formulation must be 'cfie' or 'efie'")
        self.cfie = formulation == "cfie"
        self.alpha = float(alpha)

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
        self.all_pec = all(s.is_pec for s in self.stacks)

        self.xq, self.yq, self.w = (jnp.asarray(a) for a in _tensor(quad))
        self.xg, self.yg, self.wg = (jnp.asarray(a) for a in _tensor(8))
        self.sign = jnp.asarray(mesh.sign)
        self._fields = jax.jit(jax.vmap(_cell_fields, in_axes=(0, 0, None, None)))

        # unknown <-> half-function maps
        self.hA, self.hB = jnp.asarray(mesh.dof_half[:, 0]), jnp.asarray(mesh.dof_half[:, 1])
        h2d = np.full(4 * C, N)
        hsg = np.zeros(4 * C)
        h2d[mesh.dof_half[:, 0]], hsg[mesh.dof_half[:, 0]] = np.arange(N), 1.0
        h2d[mesh.dof_half[:, 1]], hsg[mesh.dof_half[:, 1]] = np.arange(N), -1.0
        self.h2d, self.hsg = h2d, hsg

        # near pairs (self, touching and close cells)
        m = mesh.nodes.shape[1]
        en = _edge_nodes(mesh.nodes)
        elen = np.linalg.norm(np.diff(en, axis=2), axis=-1).sum(-1)
        rad = near_radius * float(np.median(elen[elen > 0]))
        pr = cKDTree(mesh.nodes.reshape(-1, 3)).query_pairs(rad, output_type="ndarray") // (m * m)
        pr = pr[pr[:, 0] != pr[:, 1]]
        pr = np.unique(np.concatenate([pr, pr[:, ::-1], np.repeat(np.arange(C)[:, None], 2, 1)]), axis=0)
        self.pairs = pr
        near = np.zeros((C, C), bool)
        near[pr[:, 0], pr[:, 1]] = True
        self.near = jnp.asarray(near)
        self._pair_idx = self._scatter_index(pr[:, 0], pr[:, 1])
        self._self_idx = self._scatter_index(np.arange(C), np.arange(C))
        self.log(f"MoM-IBC ({formulation}): {mesh.summary()}; {len(pr)} near cell pairs")
        self._static_fn, apex_fn = _make_static(near_outer, near_duffy)
        # Duffy centres (closest points) are found once on the mesh geometry and
        # then frozen, so the discrete operator is a smooth function of the shape
        c0 = jnp.asarray(mesh.coef)
        self._apex = apex_fn(c0[pr[:, 0]], c0[pr[:, 1]], jnp.asarray(pr[:, 0] == pr[:, 1]))
        per_cell = 16 * (int(self.w.shape[0]) ** 2) * C * (70 if self.cfie else 40)  # rough bytes of temporaries
        self._regular = _make_regular(int(np.clip(2e9 // max(per_cell, 1), 1, 256)), self.cfie)
        self._static_cache = None

    # -- helpers -----------------------------------------------------------
    def _scatter_index(self, ci, cj):
        l = np.arange(4)
        rows = (4 * ci[:, None, None] + l[None, :, None]) + 0 * l[None, None, :]
        cols = (4 * cj[:, None, None] + l[None, None, :]) + 0 * l[None, :, None]
        sg = self.hsg[rows] * self.hsg[cols]
        return jnp.asarray(self.h2d[rows].ravel()), jnp.asarray(self.h2d[cols].ravel()), jnp.asarray(sg.ravel())

    def _scatter(self, blk, idx):
        """Cell-pair blocks (P, 4, 4) of half functions -> (N, N) on the unknowns."""
        N = self.mesh.n_dof
        r, c, sg = idx
        return jnp.zeros((N + 1, N + 1), blk.dtype).at[r, c].add(blk.ravel() * sg)[:N, :N]

    def _rows(self, H):
        H = H.reshape(4 * self.mesh.n_cells, -1)
        return H[self.hA] - H[self.hB]

    def surface_impedances(self, freq, thicknesses=None):
        """Z_s of every stack at ``freq`` (JAX; ``thicknesses``: optional
        list of per-stack slab thickness arrays to differentiate through)."""
        out = []
        for i, s in enumerate(self.stacks):
            if thicknesses is not None and thicknesses[i] is not None:
                s = s.with_thicknesses(thicknesses[i])
            out.append(mat.surface_impedance(s, freq)[0])
        return jnp.stack(out)

    def static_parts(self, coef):
        """Frequency-independent singular integrals of the near pairs."""
        ci, cj = self.pairs[:, 0], self.pairs[:, 1]
        return self._static_fn(coef[ci], self.sign[ci], coef[cj], self.sign[cj], self._apex)

    # -- matrices ----------------------------------------------------------
    def system(self, coef, freq, zs, static=None):
        """(Z, parts): dense system matrix (N, N) at ``freq`` for the cell
        geometry ``coef`` and impedances ``zs`` (one per stack), plus the
        quadrature fields needed for the excitation and the far field."""
        k = 2 * jnp.pi * freq / C0
        zc = jnp.asarray(zs)[jnp.asarray(self.cell_mat)]  # (C,)
        r, F, N, _ = self._fields(coef, self.sign, self.xq, self.yq)
        r0 = jax.lax.stop_gradient(jnp.mean(r.reshape(-1, 3), 0))
        if static is None:
            static = self.static_parts(coef)
        A0, P0, K0, Kn0 = static
        cj = jnp.asarray(self.pairs[:, 1])
        Lr, KZr, Knr = self._regular(k, r - r0, self.w, F, N, self.near, zc, self.hA, self.hB)
        L = self._rows(Lr) + self._scatter(1j * k * ETA0 * (A0 - P0[:, None, None] / k**2), self._pair_idx)
        KZ = self._rows(KZr) + self._scatter(K0 * zc[cj][:, None, None], self._pair_idx)
        _, Fg, Ng, Jg = self._fields(coef, self.sign, self.xg, self.yg)
        iJ = self.wg[None, :] / jnp.maximum(Jg, 1e-300)
        gl = jnp.einsum("cq,cqix,cqjx->cij", iJ, Fg, Fg)
        Gz = self._scatter(gl * zc[:, None, None], self._self_idx)
        Z = L + 0.5 * Gz - KZ
        if self.cfie:
            G = self._scatter(gl + 0j, self._self_idx)
            Kn = self._rows(Knr) + self._scatter(Kn0 + 0j, self._pair_idx)
            AH = 0.5 * G - Kn
            if not self.all_pec:
                gx = jnp.einsum("cq,cqix,cqjx->cij", iJ, Fg, Ng)  # <f_i, n x f_j>
                P = jnp.linalg.solve(G, self._scatter(gx + 0j, self._self_idx))
                PZ = jnp.linalg.solve(G, self._scatter(gx * zc[:, None, None], self._self_idx))
                AH = AH + P.T @ (L @ PZ) / ETA0**2
            Z = self.alpha * Z + (1 - self.alpha) * ETA0 * AH
        return Z, (k, r, F, N, zc)

    def system_matrix(self, freq: float) -> np.ndarray:
        """Dense system matrix (N, N) at ``freq`` [Hz] for the mesh geometry."""
        Z, _ = self.system(jnp.asarray(self.mesh.coef), float(freq), self.surface_impedances(float(freq)),
                           self._cached_static())
        return np.asarray(Z)

    def _cached_static(self):
        if self._static_cache is None:
            self._static_cache = self.static_parts(jnp.asarray(self.mesh.coef))
        return self._static_cache

    def _moments(self, k, r, fld, dirs, vecs, sgn):
        """sum_p w vec . fld exp(sgn j k dir . r) reduced to unknowns: (N, A, 2)."""
        ph = jnp.exp(sgn * 1j * k * jnp.einsum("cqx,ax->cqa", r, dirs))  # (C, Q, A)
        out = jnp.einsum("q,cqa,cqix,apx->ciap", self.w, ph, fld, vecs)
        return self._rows(out.reshape(4 * self.mesh.n_cells, -1)).reshape(-1, dirs.shape[0], 2)

    def scatter_jax(self, coef, freqs, k_inc, s_obs, e_inc, e_obs, thicknesses=None, static=None):
        """Differentiable complex amplitudes ``I`` (F, A, 2, 2) [receive,
        transmit] for the cell geometry ``coef`` (see
        :meth:`MoMMesh.coef_of`); sigma = k^2 / pi |I|^2."""
        k_inc, s_obs = jnp.asarray(k_inc, dtype=float), jnp.asarray(s_obs, dtype=float)
        e_inc, e_obs = jnp.asarray(e_inc, dtype=float), jnp.asarray(e_obs, dtype=float)
        h_inc = jnp.cross(k_inc[:, None, :], e_inc)  # eta H_inc polarisation
        h_obs = jnp.cross(s_obs[:, None, :], e_obs)
        A = k_inc.shape[0]
        if static is None:
            static = self.static_parts(coef)
        out = []
        for f in np.atleast_1d(np.asarray(freqs, float)):
            zs = self.surface_impedances(float(f), thicknesses)
            Z, (k, r, F, N, zc) = self.system(coef, float(f), zs, static)
            V = self._moments(k, r, F, k_inc, e_inc, -1.0)
            if self.cfie:
                V = self.alpha * V - (1 - self.alpha) * self._moments(k, r, N, k_inc, h_inc, -1.0)
            X = jnp.linalg.solve(Z, V.reshape(-1, 2 * A)).reshape(-1, A, 2)  # (N, A, tx)
            RJ = self._moments(k, r, F, s_obs, e_obs, 1.0)
            RM = self._moments(k, r, N * zc[:, None, None, None], s_obs, h_obs, 1.0)
            out.append(0.5 * jnp.einsum("nar,nat->art", ETA0 * RJ - RM, X))
        return jnp.stack(out)

    def scatter(self, freqs, k_inc, s_obs, e_inc, e_obs):
        """Complex amplitudes ``I`` (F, A, 2, 2) for the mesh geometry
        (NumPy), same normalisation as :func:`curved_cem.po_scattering`."""
        freqs = np.atleast_1d(np.asarray(freqs, float))
        coef = jnp.asarray(self.mesh.coef)
        out = []
        for f in freqs:
            out.append(np.asarray(self.scatter_jax(coef, [f], k_inc, s_obs, e_inc, e_obs,
                                                   static=self._cached_static())[0]))
            zs = np.asarray(self.surface_impedances(float(f)))
            self.log(f"MoM-IBC: {f / 1e9:.4g} GHz solved ({self.mesh.n_dof} unknowns, "
                     f"Zs = {', '.join(f'{z:.4g}' for z in zs)} ohm)")
        return np.stack(out)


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
    as :func:`curved_cem.monostatic_rcs`). ``solver_kw`` goes to
    :class:`MoMSolver` (e.g. ``dict(formulation="efie")``)."""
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
    """Bistatic MoM-IBC RCS (transmitter fixed, receiver swept)."""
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


def make_monostatic_fn(mesh: MoMMesh, freqs, az, el, stack=None, patch_material: Optional[Sequence[int]] = None,
                       **solver_kw):
    """Differentiable full-wave objective: ``f(x, t=None) -> sigma (F, A, 2,
    2)`` [m^2] of the packed control points ``x`` (and, optionally, the slab
    thicknesses ``t`` of a single stack). ``jax.grad`` backpropagates
    through ``jax.numpy.linalg.solve`` (adjoint solve) and the matrix
    assembly. The mesh topology (cells, unknowns, near pairs) is that of
    ``mesh`` and stays fixed, so use it for refinements where control points
    move by less than about a cell. Returns ``(f, solver)``."""
    solver = MoMSolver(mesh, stack, patch_material, **solver_kw)
    freqs = np.atleast_1d(np.asarray(freqs, float))
    az, el = cc._grid(az, el)
    rhat = cc.direction(az.ravel(), el.ravel())
    e = cc.pol_basis(az.ravel(), el.ravel())

    def f(x, t=None):
        I = solver.scatter_jax(mesh.coef_of(x), freqs, -rhat, rhat, e, e,
                               thicknesses=None if t is None else [t] + [None] * (len(solver.stacks) - 1))
        return cc._sigma(I, freqs)

    return f, solver
