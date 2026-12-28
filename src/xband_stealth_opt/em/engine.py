"""Streaming scattering engine.

The scattered amplitude is a sum over the surface, so the engine never holds
the whole aircraft: it walks the quadrature tiles in fixed-size batches and
keeps only the small (frequency x angle x 2 x 2) result. Peak memory is set by
``max_elements`` (nodes x frequencies x angles held at once), not by the size
of the body or the frequency.

Exact gradient in two passes
----------------------------
For a scalar loss L(I) of the amplitudes I(x) = sum_tiles I_tile(x):

1. forward pass: stream the tiles, accumulate I, evaluate L and dL/dI
   (tiny arrays);
2. reverse pass: stream the tiles again and pull dL/dI back through each
   batch to the control points, summing the contributions.

This is the chain rule, not an approximation, and it needs no memory beyond
one batch.

Several devices
---------------
Tiles are independent, so with ``workers`` > 1 (or a ``devices`` list such as
``["cuda:0", "cuda:1", "cuda:2", "cuda:3"]``) the tiles are dealt out to one
process per device and the partial sums are added. The same code runs on a
laptop CPU with one worker.

Terms
-----
surface PO (perfect conductor or surface impedance), PTD edge fringe,
occlusion mask, and the two-bounce term (:mod:`bounce`).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Sequence

import numpy as np

from .. import _config
from ..cad.edges import FeatureEdges, build_edges, edge_frames
from ..cad.nurbs import pack_control_points
from .directions import Directions
from .quadrature import Tiles, build_tiles

__all__ = ["Problem", "RcsEngine", "build_problem"]


@dataclass
class Problem:
    """Everything the engine needs, as plain NumPy (picklable for workers)."""

    tiles: Tiles
    freqs: np.ndarray  # (F,) Hz
    directions: Directions
    x0: np.ndarray  # (N, 3) packed control points, model units
    w: np.ndarray  # (N,) NURBS weights
    two_sided: np.ndarray  # (n_patches,) bool
    length_scale: float
    edges: Optional[FeatureEdges] = None  # PTD on when not None
    occluders: Optional[Tiles] = None  # shadowing on when not None
    bounce: Optional[dict] = None  # two-bounce settings, on when not None
    mat_te: Optional[np.ndarray] = None  # (F, M * n_theta) complex; None = perfect conductor
    mat_tm: Optional[np.ndarray] = None
    mat_zone: Optional[np.ndarray] = None  # (n_patches,) int
    mat_n_theta: int = 0
    taper: Optional[np.ndarray] = None  # (n_tiles, T, T) edge-taper weight of every node; None = no taper
    edge_eta: Optional[np.ndarray] = None  # (F,) normalised surface impedance at a tapered edge
    notes: List[str] = field(default_factory=list)  # what the boundary-condition mapping did
    shadow_width: float = 0.0
    vis_res: int = 1024
    vis_center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vis_pix: float = 1.0
    max_elements: int = 2**22
    angle_chunk: int = 32
    freq_chunk: int = 8

    @property
    def n_ctrl(self) -> int:
        return int(self.x0.shape[0])


def build_problem(
    model,
    freqs,
    directions: Directions,
    length_scale: float = 1.0,
    *,
    nodes_per_wavelength: float = 6.0,
    order: int = 4,
    tile: int = 32,
    ptd: bool = True,
    sharp_deg: float = 20.0,
    shadowing: bool = True,
    vis_res: int = 1024,
    bounce: bool | dict = False,
    materials=None,
    patch_material: Optional[Sequence[int]] = None,
    n_theta: int = 257,
    shadow_width: float = 0.0,
    max_elements: int = 2**22,
    angle_chunk: int = 32,
    freq_chunk: int = 8,
    boundary=None,
    edge_lines=None,
    frame=None,
) -> Problem:
    """Tabulate a model for the engine.

    ``materials``: None (perfect conductor), one stack / preset string, or a
    list of stacks with ``patch_material[i]`` the stack index of patch i
    (RAM zones). ``bounce``: True or a dict of :func:`bounce.default_settings` overrides.
    ``boundary``: a :class:`..schemas.BoundaryConditions`; its face and edge tags are mapped to
    boundary operators by :func:`materials_and_bc.apply_boundary` (``edge_lines``: extra (n, 3)
    points [model units] of edges to taper, ``frame``: body axes used to name edge families).
    """
    patches = getattr(model, "patches", model)
    freqs = np.atleast_1d(np.asarray(freqs, float))
    f_max = float(freqs.max())
    tiles = build_tiles(patches, f_max, length_scale, nodes_per_wavelength, order, tile)
    x0, _ = pack_control_points(patches)
    x0 = np.asarray(x0, float)
    edges_all = build_edges(patches, f_max, length_scale, sharp_deg, nodes_per_wavelength, order)
    two_sided = np.zeros(len(patches), bool)
    for e in edges_all.info:
        if e["free"]:
            two_sided[e["patches"][0]] = True

    pts = x0 * length_scale
    lo, hi = pts.min(0), pts.max(0)
    center = 0.5 * (lo + hi)
    radius = 0.55 * float(np.linalg.norm(hi - lo)) or 1.0
    pix = 2.0 * radius / int(vis_res)
    need_occ = shadowing or bool(bounce)
    occ = build_tiles(patches, None, length_scale, order=1, tile=tile, spacing=0.5 * pix) if need_occ else None

    prob = Problem(
        tiles=tiles, freqs=freqs, directions=directions, x0=x0, w=tiles.layout.weights.copy(),
        two_sided=two_sided, length_scale=float(length_scale),
        edges=edges_all if (ptd and edges_all.n_points) else None,
        occluders=occ if shadowing else None,
        shadow_width=float(shadow_width), vis_res=int(vis_res), vis_center=center, vis_pix=pix,
        max_elements=int(max_elements), angle_chunk=int(angle_chunk), freq_chunk=int(freq_chunk),
    )
    if bounce:
        from .bounce import default_settings

        prob.bounce = default_settings(prob, occ, **(bounce if isinstance(bounce, dict) else {}))
    if materials is not None:
        from . import materials as mat

        stacks = [mat.as_stack(s) for s in materials] if isinstance(materials, (list, tuple)) else [mat.as_stack(materials)]
        if not all(s.is_pec for s in stacks):
            te, tm = mat.reflection_table(stacks, freqs, n_theta)  # (M, F, T)
            F = len(freqs)
            prob.mat_te = np.asarray(np.moveaxis(np.asarray(te), 1, 0).reshape(F, -1))
            prob.mat_tm = np.asarray(np.moveaxis(np.asarray(tm), 1, 0).reshape(F, -1))
            if len(stacks) == 1:
                zone = np.zeros(len(patches), np.int64)
            elif patch_material is None:
                if len(stacks) != len(patches):
                    raise ValueError("give patch_material, or one stack per patch")
                zone = np.arange(len(patches))
            else:
                zone = np.asarray(patch_material, np.int64)
            prob.mat_zone, prob.mat_n_theta = zone, int(n_theta)
    if boundary is not None and getattr(boundary, "active", True):
        from .materials_and_bc import apply_boundary

        apply_boundary(prob, model, boundary, edges_all, n_theta=n_theta, edge_lines=edge_lines, frame=frame)
    return prob


def _pad_chunks(n: int, size: int) -> List[tuple]:
    """[(index array padded to ``size``, real count)] covering range(n)."""
    out = []
    for a in range(0, n, size):
        idx = np.arange(a, min(n, a + size))
        cnt = len(idx)
        if cnt < size:
            idx = np.concatenate([idx, np.repeat(idx[-1:], size - cnt)])
        out.append((idx, cnt))
    return out


class RcsEngine:
    """Scattering amplitudes of a :class:`Problem` and their exact gradient."""

    def __init__(self, problem: Problem, workers: int = 1, devices: Optional[Sequence[str]] = None,
                 _tile_ids=None, _extras: bool = True):
        import jax
        import jax.numpy as jnp

        from . import po, ptd, visibility

        _config.assert_x64()
        p = self.problem = problem
        self._jax, self._jnp = jax, jnp
        F, A = len(p.freqs), p.directions.n
        self.F, self.A = F, A
        self._pool = None
        n_workers = len(devices) if devices else int(workers)
        if n_workers > 1 and _tile_ids is None:
            self._pool = _Pool(problem, devices or ["cpu"] * n_workers)
            _tile_ids = np.zeros(0, np.int64)  # the parent keeps only the edge / bounce terms
        self.tile_ids = np.arange(p.tiles.n_tiles) if _tile_ids is None else np.asarray(_tile_ids, np.int64)
        self.extras = bool(_extras)

        # ---- chunk plan ---------------------------------------------------
        T2 = p.tiles.tile**2
        Fc = min(F, p.freq_chunk)
        Ac = min(A, p.angle_chunk)
        while T2 * Fc * Ac > p.max_elements and Ac > 1:
            Ac = max(1, Ac // 2)
        while T2 * Fc * Ac > p.max_elements and Fc > 1:
            Fc = max(1, Fc // 2)
        self.Fc, self.Ac = Fc, Ac
        self.B = int(max(1, min(max(1, len(self.tile_ids)), p.max_elements // (T2 * Fc * Ac))))
        self.f_chunks = _pad_chunks(F, Fc)
        self.a_chunks = _pad_chunks(A, Ac)
        self.t_chunks = [self.tile_ids[i : i + self.B] for i in range(0, len(self.tile_ids), self.B)]
        self.k_all = 2 * np.pi * p.freqs / _config.C0

        # ---- static pieces captured by the compiled functions -------------
        scale, sw = p.length_scale, p.shadow_width
        w = jnp.asarray(p.w)
        two_sided = jnp.asarray(p.two_sided)
        use_vis = p.occluders is not None
        bistatic = not p.directions.monostatic
        center, pix, res = jnp.asarray(p.vis_center), float(p.vis_pix), int(p.vis_res)
        has_mat = p.mat_te is not None
        zone = jnp.asarray(p.mat_zone) if has_mat else None
        Tn = p.mat_n_theta
        has_taper = has_mat and p.taper is not None

        def vis_mask(r, n, ki, so, ctx):
            if not use_vis:
                return None
            pts, nrm, zb_tx, ib_tx, zb_rx, ib_rx = ctx

            def look(dirs, zb, ib):
                return jax.vmap(lambda d, z, i: visibility.visible(r, n, d, pts, nrm, z, i, center, pix, res))(dirs, zb, ib)

            v = look(-ki, zb_tx, ib_tx)
            if bistatic:
                v = v * look(so, zb_rx, ib_rx)
            return jax.lax.stop_gradient(v)

        def stack_ri(I):
            return jnp.stack([I.real, I.imag])

        def surface_unit(x, grid, ki, so, ei, eo, k, te, tm, ctx, eta=None, tp=None):
            nodes, _ = po.nodes_from_grid(x, w, grid, two_sided, scale)
            if has_taper:
                nodes = nodes._replace(taper=tp.reshape(-1))
            v = vis_mask(nodes.r, nodes.n, ki, so, ctx)
            mt = po.MaterialTable(te, tm, zone, Tn, eta if has_taper else None) if has_mat else None
            return stack_ri(po.po_amplitudes(nodes, k, ki, so, ei, eo, v, mt, sw))

        def edge_unit(x, ki, so, ei, eo, k, ctx):
            fr = edge_frames(x, w, p.edges)
            v = vis_mask(fr["r"], fr["n1"], ki, so, ctx)
            return stack_ri(ptd.ptd_amplitudes(fr, k, ki, so, ei, eo, v, sw))

        self._surface = jax.jit(surface_unit)
        self._surface_vjp = jax.jit(lambda G, x, *a: jax.vjp(lambda xx: surface_unit(xx, *a), x)[1](G)[0])
        self._edge = jax.jit(edge_unit)
        self._edge_vjp = jax.jit(lambda G, x, *a: jax.vjp(lambda xx: edge_unit(xx, *a), x)[1](G)[0])

        if use_vis:
            occ = p.occluders
            ob = max(1, min(occ.n_tiles, 2**18 // occ.tile**2))
            self._occ_batches = [occ.batch(np.arange(i, min(occ.n_tiles, i + ob)), ob) for i in range(0, occ.n_tiles, ob)]

            def occ_points(x, grid):
                nodes, _ = po.nodes_from_grid(x, w, grid, two_sided, scale)
                return nodes.r, nodes.n, nodes.dS > 0

            self._occ_points = jax.jit(occ_points)
            self._zbuf = jax.jit(
                lambda pts, valid, dirs: jax.vmap(lambda d: visibility.depth_buffer(pts, valid, d, center, pix, res))(dirs)
            )
        self._bounce = None
        if p.bounce is not None and self.extras:
            from .bounce import BounceTerm

            self._bounce = BounceTerm(self)
        self.stats = dict(surface_calls=0, nodes=int(p.tiles.n_nodes), batch_nodes=self.B * T2,
                          elements_per_call=self.B * T2 * Fc * Ac)

    # ------------------------------------------------------------------
    def _occluder_cloud(self, x):
        """Coarse sampling of the current surface: points, normals, validity."""
        jnp = self._jnp
        pts, nrm, valid = zip(*[self._occ_points(x, type(g)(*[jnp.asarray(a) for a in g])) for g in self._occ_batches])
        return jnp.concatenate(pts), jnp.concatenate(nrm), jnp.concatenate(valid)

    def _depth(self, cloud, ai):
        """Occlusion context of one angle chunk (towards transmitter and receiver)."""
        jnp = self._jnp
        if self.problem.occluders is None:
            z = jnp.zeros((1, 1))
            return (z, z, z, z, z, z)
        d = self.problem.directions
        pts, nrm, valid = cloud
        zb_tx, ib_tx = self._zbuf(pts, valid, jnp.asarray(-d.k_inc[ai]))
        zb_rx, ib_rx = (zb_tx, ib_tx) if d.monostatic else self._zbuf(pts, valid, jnp.asarray(d.s_obs[ai]))
        return (pts, nrm, zb_tx, ib_tx, zb_rx, ib_rx)

    def _angles(self, ai):
        jnp = self._jnp
        d = self.problem.directions
        return tuple(jnp.asarray(a[ai]) for a in (d.k_inc, d.s_obs, d.e_inc, d.e_obs))

    def _mat(self, fi):
        jnp = self._jnp
        p = self.problem
        if p.mat_te is None:
            z = jnp.zeros((1, 1))
            return z, z
        return jnp.asarray(p.mat_te[fi]), jnp.asarray(p.mat_tm[fi])

    def _taper(self, fi, ids):
        """Extra arguments of the surface kernel when an edge taper is on: (eta chunk, taper of the tiles)."""
        p = self.problem
        if p.mat_te is None or p.taper is None:
            return ()
        tp = np.zeros((self.B,) + p.taper.shape[1:])
        tp[: len(ids)] = p.taper[ids]
        return self._jnp.asarray(p.edge_eta[fi]), self._jnp.asarray(tp)

    def _sweep(self, x, G=None):
        """Forward pass (``G`` None) -> Y (2, F, A, 2, 2); reverse pass -> dL/dx (N, 3)."""
        jnp = self._jnp
        p = self.problem
        x = jnp.asarray(np.asarray(x, float).reshape(p.n_ctrl, 3))
        forward = G is None
        Y = np.zeros((2, self.F, self.A, 2, 2))
        grad = jnp.zeros((p.n_ctrl, 3))
        cloud = self._occluder_cloud(x) if p.occluders is not None else None
        local = len(self.tile_ids) > 0
        do_edges = self.extras and p.edges is not None
        if self._bounce is not None:
            self._bounce.prepare(x, cloud)
        for ai, na in self.a_chunks:
            ang = self._angles(ai)
            zb = self._depth(cloud, ai)
            for fi, nf in self.f_chunks:
                k = jnp.asarray(self.k_all[fi])
                te, tm = self._mat(fi)
                if forward:
                    acc = jnp.zeros((2, self.Fc, self.Ac, 2, 2))
                else:
                    g = np.zeros((2, self.Fc, self.Ac, 2, 2))
                    g[:, :nf, :na] = G[:, fi[:nf]][:, :, ai[:na]]
                    g = jnp.asarray(g)
                if local:
                    for ids in self.t_chunks:
                        grid = p.tiles.batch(ids, self.B)
                        grid = type(grid)(*[jnp.asarray(a) for a in grid])
                        extra = self._taper(fi, ids)
                        if forward:
                            acc = acc + self._surface(x, grid, *ang, k, te, tm, zb, *extra)
                        else:
                            grad = grad + self._surface_vjp(g, x, grid, *ang, k, te, tm, zb, *extra)
                        self.stats["surface_calls"] += 1
                if do_edges:
                    if forward:
                        acc = acc + self._edge(x, *ang, k, zb)
                    else:
                        grad = grad + self._edge_vjp(g, x, *ang, k, zb)
                if self._bounce is not None:
                    if forward:
                        acc = acc + self._bounce.forward(x, ai, ang, k, zb)
                    else:
                        grad = grad + self._bounce.pullback(g, x, ai, ang, k, zb)
                if forward:
                    Y[np.ix_([0, 1], fi[:nf], ai[:na])] = np.asarray(acc)[:, :nf, :na]
        return Y if forward else np.asarray(grad)

    # ------------------------------------------------------------------
    def _forward(self, x):
        if self._pool is not None:
            return self._sweep(x) + self._pool.forward(x)
        return self._sweep(x)

    def _pullback(self, x, G):
        if self._pool is not None:
            return self._sweep(x, G) + self._pool.pullback(x, G)
        return self._sweep(x, G)

    def amplitudes(self, x=None) -> np.ndarray:
        """Complex amplitudes I (F, A, 2, 2) [receive, transmit]; sigma = k^2 / pi |I|^2."""
        Y = self._forward(self.problem.x0 if x is None else x)
        return Y[0] + 1j * Y[1]

    def sigma(self, x=None) -> np.ndarray:
        """Radar cross section [m^2], (F, A, 2, 2)."""
        I = self.amplitudes(x)
        return (self.k_all**2 / np.pi)[:, None, None, None] * np.abs(I) ** 2

    def value_and_grad(self, loss: Callable, x=None):
        """``loss(I)`` maps complex amplitudes (F, A, 2, 2) (a JAX array) to a
        real scalar. Returns ``(value, d value / d x (N, 3), I)``."""
        jax, jnp = self._jax, self._jnp
        x = self.problem.x0 if x is None else x
        Y = self._forward(x)
        val, G = jax.value_and_grad(lambda y: loss(y[0] + 1j * y[1]))(jnp.asarray(Y))
        grad = self._pullback(x, np.asarray(G))
        return float(val), grad, Y[0] + 1j * Y[1]

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass


# ----------------------------------------------------------------------
# One process per device
# ----------------------------------------------------------------------


def _worker_main(conn, device: str, problem: Problem, tile_ids):
    if device.startswith("cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = device.split(":")[1] if ":" in device else "0"
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
    try:
        eng = RcsEngine(problem, _tile_ids=tile_ids, _extras=False)
        conn.send(("ready", None))
        while True:
            msg = conn.recv()
            if msg[0] == "stop":
                break
            if msg[0] == "forward":
                conn.send(("ok", eng._sweep(msg[1])))
            elif msg[0] == "pullback":
                conn.send(("ok", eng._sweep(msg[1], msg[2])))
    except Exception as exc:  # pragma: no cover - reported to the parent
        import traceback

        conn.send(("error", f"{exc}\n{traceback.format_exc()}"))
    finally:
        conn.close()


class _Pool:
    def __init__(self, problem: Problem, devices: Sequence[str]):
        ctx = mp.get_context("spawn")
        n = len(devices)
        order = np.arange(problem.tiles.n_tiles)
        lite = replace(problem, edges=None, bounce=None)
        self.conns, self.procs = [], []
        for i, dev in enumerate(devices):
            parent, child = ctx.Pipe()
            pr = ctx.Process(target=_worker_main, args=(child, dev, lite, order[i::n]), daemon=True)
            pr.start()
            self.conns.append(parent)
            self.procs.append(pr)
        for c in self.conns:
            self._get(c)

    @staticmethod
    def _get(conn):
        tag, val = conn.recv()
        if tag == "error":
            raise RuntimeError("engine worker failed:\n" + val)
        return val

    def forward(self, x):
        for c in self.conns:
            c.send(("forward", np.asarray(x)))
        return sum(self._get(c) for c in self.conns)

    def pullback(self, x, G):
        for c in self.conns:
            c.send(("pullback", np.asarray(x), np.asarray(G)))
        return sum(self._get(c) for c in self.conns)

    def close(self):
        for c in self.conns:
            try:
                c.send(("stop",))
            except Exception:
                pass
        for pr in self.procs:
            pr.join(timeout=5)
            if pr.is_alive():
                pr.terminate()
