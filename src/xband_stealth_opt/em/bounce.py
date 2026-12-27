"""Two-bounce term: radar -> surface A -> surface B -> receiver.

Wing-body junctions, canted tails against the fuselage and any other pair of
surfaces that face each other act like a corner reflector. Single-bounce
Physical Optics misses that return completely.

Method (geometrical optics for the first bounce, physical optics for the second)
-------------------------------------------------------------------------------
Every lit quadrature node of A launches a ray tube along the mirror direction

    k_r = k_i - 2 (k_i . n_A) n_A

carrying the reflected field E_1 = -e_i + 2 (n_A . e_i) n_A. Where the tube
lands on B it induces the PO current 2 n_B x H_1, which is radiated to the
receiver. Written as a sum over the nodes of A:

    I_pq = sum dS_A lit vis_A |n_A . k_i| / (D |n_B . k_r|) * hit * vis_B
           * e_r^p . (n_B x (k_r x E_1^q)) * exp(j k (s . r_B - k_i . r_A - t))

with t the ray length and D the divergence factor of the tube, obtained from
the curvature of A through the exact second derivatives of the NURBS:
1 / D^2 = |(q_u x q_v) . k_r| / |(r_u x r_v) . k_r| with q = r + t k_r.
For two flat plates at 90 degrees this gives the textbook dihedral return
8 pi a^2 b^2 / lambda^2 (checked in the tests).

Finding where a ray lands
-------------------------
1. A coarse voxel grid holds, per cell, the first and last surface sample
   inside it. The ray is marched through the grid; the first cell holding a
   sample that faces the ray is the candidate.
2. The surface around that sample is replaced by its second-order Taylor
   expansion in (u, v) and intersected with the ray (Newton). The resulting
   (u, v) is snapped to the nearest sample of the same patch, and the
   expansion is repeated there, so the remaining error is third order in half
   a sample spacing.

Which sample a ray pairs with is frozen while differentiating; the hit point,
its normal and the ray length are evaluated from the control points and carry
exact gradients.

Limits: both surfaces are treated as perfect conductors, at most two bounces,
no caustic phase shift, and rays that leave through a trimmed-away region of
the first candidate are dropped.
"""

from __future__ import annotations

import numpy as np

from .. import _config  # noqa: F401

__all__ = ["default_settings", "BounceTerm"]


def default_settings(problem, occ, grid: int = 256, max_range: float | None = None, stride: int = 4,
                     newton: int = 4, budget: int = 2**26) -> dict:
    """``grid``: voxels per side of the search grid. ``max_range`` [m]: longest
    first-to-second-surface distance searched (default: the whole body).
    ``stride``: sample step of the coarse pass that decides which tiles can
    reach a second surface. ``budget``: ray-march steps held at once."""
    half = 0.5 * problem.vis_res * problem.vis_pix
    voxel = 2.0 * half / int(grid)
    if max_range is None:
        max_range = 2.0 * half
    return dict(occ=occ, grid=int(grid), voxel=float(voxel), steps=int(np.ceil(max_range / voxel)),
                stride=int(stride), newton=int(newton), budget=int(budget))


class BounceTerm:
    def __init__(self, eng):
        import jax
        import jax.numpy as jnp

        from ..cad.evaluate import PointTable, eval_points
        from . import po, visibility

        self.eng = eng
        p = eng.problem
        st = self.st = p.bounce
        occ = self.occ = st["occ"]
        T = occ.tile
        T2 = T * T
        scale = p.length_scale
        w = jnp.asarray(p.w)
        two_sided = jnp.asarray(p.two_sided)
        center = jnp.asarray(p.vis_center)
        Nv, voxel, S, n_newton = st["grid"], st["voxel"], st["steps"], st["newton"]
        use_vis = p.occluders is not None
        pix, res = float(p.vis_pix), int(p.vis_res)

        # ---- static sample bookkeeping ------------------------------------
        ob = max(1, min(occ.n_tiles, 2**16 // T2))
        self._occ_batches = [occ.batch(np.arange(i, min(occ.n_tiles, i + ob)), ob) for i in range(0, occ.n_tiles, ob)]
        o_iu, o_bu, o_iv, o_bv = (jnp.asarray(a) for a in (occ.iu, occ.bu, occ.iv, occ.bv))
        o_row, o_col, o_pid, o_sign = (jnp.asarray(a) for a in (occ.row, occ.col, occ.pid, occ.sign))
        un_flat, vn_flat = jnp.asarray(occ.un.ravel()), jnp.asarray(occ.vn.ravel())
        prow, pcol = jnp.asarray(occ.prow), jnp.asarray(occ.pcol)
        lookup = jnp.asarray(occ.tile_lookup())
        n_real = occ.n_tiles * T2
        n_search = int(np.ceil(np.log2(max(occ.un.size, occ.vn.size) + 1))) + 1

        def sample_parts(q):
            tp = q // T2
            return tp, (q % T2) // T, q % T

        def sample_uv(q):
            tp, a, b = sample_parts(q)
            return un_flat[o_row[tp] * T + a], vn_flat[o_col[tp] * T + b], o_pid[tp]

        def nearest_1d(flat, start, count, val):
            """Index (into ``flat``) of the node nearest to ``val`` within [start, start + count)."""
            lo, hi = start, start + count

            def body(_, s):
                lo, hi = s
                mid = (lo + hi) // 2
                less = flat[jnp.clip(mid, 0, flat.shape[0] - 1)] < val
                return jnp.where(less & (lo < hi), mid + 1, lo), jnp.where(less | (lo >= hi), hi, mid)

            lo, hi = jax.lax.fori_loop(0, n_search, body, (lo, hi))
            i1 = jnp.clip(lo, start, start + count - 1)
            i0 = jnp.clip(lo - 1, start, start + count - 1)
            return jnp.where(jnp.abs(flat[i0] - val) <= jnp.abs(flat[i1] - val), i0, i1)

        def snap(pid, u, v):
            """Nearest sample of patch ``pid`` to (u, v); -1 if that tile was trimmed away."""
            iu = nearest_1d(un_flat, prow[pid, 0] * T, prow[pid, 1] * T, u)
            iv = nearest_1d(vn_flat, pcol[pid, 0] * T, pcol[pid, 1] * T, v)
            tp = lookup[iu // T, iv // T - pcol[pid, 0]]
            return jnp.where(tp >= 0, tp * T2 + (iu % T) * T + (iv % T), -1)

        # ---- coarse cloud and voxel grid (no gradient) --------------------
        def cloud_batch(x, grid):
            nodes, g = po.nodes_from_grid(x, w, grid, two_sided, scale, second=True)
            return nodes.r, nodes.n, nodes.dS > 0, nodes.two_sided, g.ru, g.rv, g.ruu, g.ruv, g.rvv

        self._cloud_batch = jax.jit(cloud_batch)

        def voxel_index(pos):
            g = jnp.floor((pos - center) / voxel + 0.5 * Nv).astype(jnp.int32)
            inb = jnp.all((g >= 0) & (g < Nv), axis=-1)
            g = jnp.clip(g, 0, Nv - 1)
            return (g[..., 0] * Nv + g[..., 1]) * Nv + g[..., 2], inb

        def build_grid(pts, valid):
            vi, inb = voxel_index(pts)
            ok = valid & inb
            q = jnp.arange(pts.shape[0], dtype=jnp.int32)
            big = jnp.iinfo(jnp.int32).max
            vmin = jnp.full((Nv**3,), big, jnp.int32).at[vi].min(jnp.where(ok, q, big))
            vmax = jnp.full((Nv**3,), -1, jnp.int32).at[vi].max(jnp.where(ok, q, -1))
            return jnp.where(vmin == big, -1, vmin), vmax

        self._build_grid = jax.jit(build_grid)

        def trace(cl, vmin, vmax, o, d):
            """First sample hit by the rays o + t d, (R,) int32, -1 = none."""
            pts, nrm, _, ts = cl[0], cl[1], cl[2], cl[3]

            def body(i, found):
                vi, inb = voxel_index(o + (i + 1.0) * voxel * d)
                for cand in (vmin[vi], vmax[vi]):
                    c = jnp.maximum(cand, 0)
                    ps, ns = pts[c], nrm[c]
                    dn = jnp.sum(d * ns, -1)
                    facing = jnp.where(ts[c], jnp.abs(dn) > 0.02, dn < -0.02)
                    t = jnp.sum((ps - o) * ns, -1) / jnp.where(jnp.abs(dn) < 1e-9, 1e-9, dn)
                    near = jnp.linalg.norm(o + t[:, None] * d - ps, axis=-1) < 2.0 * voxel
                    ok = inb & (cand >= 0) & facing & (t > 1e-3 * voxel) & near
                    found = jnp.where((found < 0) & ok, cand, found)
                return found

            return jax.lax.fori_loop(0, S, body, jnp.full((o.shape[0],), -1, jnp.int32))

        def newton(o, d, ps, ru, rv, ruu, ruv, rvv, a, b, t):
            """Ray / second-order surface intersection; returns a, b, t, point, tangents."""
            for _ in range(n_newton):
                tu = ru + a[:, None] * ruu + b[:, None] * ruv
                tv = rv + a[:, None] * ruv + b[:, None] * rvv
                pt = ps + a[:, None] * ru + b[:, None] * rv + 0.5 * (a * a)[:, None] * ruu + (a * b)[:, None] * ruv + 0.5 * (b * b)[:, None] * rvv
                Fv = pt - o - t[:, None] * d
                Jm = jnp.stack([tu, tv, -d], axis=-1)  # (R, 3, 3)
                det = jnp.linalg.det(Jm)
                Jm = jnp.where((jnp.abs(det) < 1e-30)[:, None, None], jnp.eye(3)[None], Jm)
                step = jnp.linalg.solve(Jm, Fv[..., None])[..., 0]
                a, b, t = a - step[:, 0], b - step[:, 1], t - step[:, 2]
            tu = ru + a[:, None] * ruu + b[:, None] * ruv
            tv = rv + a[:, None] * ruv + b[:, None] * rvv
            pt = ps + a[:, None] * ru + b[:, None] * rv + 0.5 * (a * a)[:, None] * ruu + (a * b)[:, None] * ruv + 0.5 * (b * b)[:, None] * rvv
            return a, b, t, pt, tu, tv

        def reflect(n, ki):
            return ki[None, :] - 2.0 * (n @ ki)[:, None] * n

        def pair(cl, vmin, vmax, o, d):
            """Frozen pairing: for every ray the sample to expand about (-1 = miss)
            and the starting values of the intersection."""
            pts, nrm = cl[0], cl[1]
            s0 = trace(cl, vmin, vmax, o, d)
            c = jnp.maximum(s0, 0)
            dn = jnp.sum(d * nrm[c], -1)
            t0 = jnp.sum((pts[c] - o) * nrm[c], -1) / jnp.where(jnp.abs(dn) < 1e-9, 1e-9, dn)
            z = jnp.zeros_like(t0)
            a, b, t, *_ = newton(o, d, pts[c], cl[4][c], cl[5][c], cl[6][c], cl[7][c], cl[8][c], z, z, t0)
            u0, v0, pid = sample_uv(c)
            u1, v1 = u0 + a, v0 + b
            s1 = jax.vmap(snap)(pid, u1, v1)
            ok = (s0 >= 0) & (s1 >= 0) & (s1 < n_real) & jnp.isfinite(t) & (t > 0)
            c1 = jnp.maximum(s1, 0)
            ok = ok & cl[2][jnp.minimum(c1, pts.shape[0] - 1)]
            us, vs, _ = sample_uv(c1)
            return jnp.where(ok, s1, -1), u1 - us, v1 - vs, t

        def unit(x, grid, ki_all, so_all, ei_all, eo_all, k, ctx, cl, vmin, vmax):
            nodes, g = po.nodes_from_grid(x, w, grid, two_sided, scale, second=True)
            cvec = jnp.cross(g.ru, g.rv)
            cn = jnp.sqrt(jnp.sum(cvec * cvec, -1) + 1e-300)
            chat = cvec / cn[:, None]

            def unit_normal_derivative(cd):
                return (cd - chat * jnp.sum(chat * cd, -1, keepdims=True)) / cn[:, None]

            # derivative of the normal direction; its sign drops out of k_r (quadratic in n)
            nu = unit_normal_derivative(jnp.cross(g.ruu, g.rv) + jnp.cross(g.ru, g.ruv))
            nv = unit_normal_derivative(jnp.cross(g.ruv, g.rv) + jnp.cross(g.ru, g.rvv))

            def one(ki, so, ei, eo, slot):
                nk = chat @ ki
                lit = jnp.where(nodes.two_sided, jnp.abs(nk) > 1e-6, (nodes.n @ ki) < 0).astype(nk.dtype)
                kr = reflect(chat, ki)
                o, d = nodes.r, kr
                s1, a0, b0, t0 = jax.lax.stop_gradient(pair(cl, vmin, vmax, jax.lax.stop_gradient(o), jax.lax.stop_gradient(d)))
                hit = s1 >= 0
                c = jnp.maximum(s1, 0)
                tp, ia, ib = sample_parts(c)
                tab = PointTable(o_iu[o_row[tp], ia], jnp.moveaxis(o_bu[o_row[tp], :, ia], 1, 0),
                                 o_iv[o_col[tp], ib], jnp.moveaxis(o_bv[o_col[tp], :, ib], 1, 0), o_sign[tp], o_pid[tp])
                sp = eval_points(x, w, tab, scale, second=True)
                a, b, t, rb, tu, tv = newton(o, d, sp.r, sp.ru, sp.rv, sp.ruu, sp.ruv, sp.rvv, a0, b0, t0)
                cb = jnp.cross(tu, tv)
                nb = cb / jnp.sqrt(jnp.sum(cb * cb, -1) + 1e-300)[:, None]
                nbk = jnp.sum(nb * kr, -1)
                nb = nb * jnp.where(nbk > 0, -1.0, 1.0)[:, None]  # face the incoming ray
                nbk = -jnp.abs(nbk)
                # divergence of the reflected tube
                kr_u = -2.0 * ((nu @ ki)[:, None] * chat + nk[:, None] * nu)
                kr_v = -2.0 * ((nv @ ki)[:, None] * chat + nk[:, None] * nv)
                qu = g.ru + t[:, None] * kr_u
                qv = g.rv + t[:, None] * kr_v
                spread = jnp.abs(jnp.sum(jnp.cross(qu, qv) * kr, -1)) / jnp.maximum(jnp.abs(jnp.sum(cvec * kr, -1)), 1e-300)
                inv_div = jnp.sqrt(spread + 1e-300)  # 1 / D
                wgt = nodes.dS * lit * hit * jnp.abs(nk) * inv_div / jnp.maximum(-nbk, 0.05)
                if use_vis:
                    pts, nrm, zb_tx, ib_tx, zb_rx, ib_rx = ctx
                    va = visibility.visible(o, nodes.n, -ki, pts, nrm, zb_tx[slot], ib_tx[slot], center, pix, res)
                    vb = visibility.visible(rb, nb, so, pts, nrm, zb_rx[slot], ib_rx[slot], center, pix, res)
                    wgt = wgt * jax.lax.stop_gradient(va * vb)
                wgt = jnp.where(hit, wgt, 0.0)
                e1 = -ei[None, :, :] + 2.0 * (chat @ ei.T)[:, :, None] * chat[:, None, :]  # (P, tx, 3)
                er_kr = kr @ eo.T  # (P, rx)
                nb_e1 = jnp.einsum("pc,ptc->pt", nb, e1)
                er_e1 = jnp.einsum("rc,ptc->prt", eo, e1)
                amp = er_kr[:, :, None] * nb_e1[:, None, :] - er_e1 * nbk[:, None, None]  # (P, rx, tx)
                phase = jnp.where(hit, rb @ so - o @ ki - t, 0.0)
                E = jnp.exp(1j * k[:, None] * phase[None, :])  # (F, P)
                return E @ (wgt[:, None, None] * amp).reshape(-1, 4)

            I = jax.vmap(one)(ki_all, so_all, ei_all, eo_all, jnp.arange(ki_all.shape[0]))
            I = jnp.moveaxis(I, 0, 1).reshape(k.shape[0], ki_all.shape[0], 2, 2)
            return jnp.stack([I.real, I.imag])

        self._unit = jax.jit(unit)
        self._unit_vjp = jax.jit(lambda G, x, *a: jax.vjp(lambda xx: unit(xx, *a), x)[1](G)[0])

        def coarse_hits(cl, vmin, vmax, sel, ki_all):
            """Coarse pass: which of the selected samples can reach a second surface."""
            pts, nrm, valid, ts = cl[0][sel], cl[1][sel], cl[2][sel], cl[3][sel]

            def one(ki):
                nk = nrm @ ki
                lit = valid & jnp.where(ts, jnp.abs(nk) > 1e-6, nk < 0)
                return lit & (trace(cl, vmin, vmax, pts, reflect(nrm, ki)) >= 0)

            return jnp.any(jax.vmap(one)(ki_all), axis=0)

        self._coarse_hits = jax.jit(coarse_hits)

        # coarse-pass sample selection (every ``stride``-th node of every tile) and their patch / (u, v)
        sd = st["stride"]
        q = np.arange(occ.n_tiles * T2)
        a, b = (q % T2) // T, q % T
        self._sel = q[(a % sd == 0) & (b % sd == 0)]
        tp = self._sel // T2
        self._sel_pid = occ.pid[tp]
        self._sel_u = occ.un[occ.row[tp], (self._sel % T2) // T]
        self._sel_v = occ.vn[occ.col[tp], self._sel % T]
        self._full_lookup = p.tiles.tile_lookup()
        self._active = {}
        self._state = None
        Ac = eng.Ac
        self.Bb = int(max(1, st["budget"] // (p.tiles.tile**2 * Ac * max(S, 1) * 2)))
        self.stats = dict(active_tiles=0, calls=0)

    # ------------------------------------------------------------------
    def prepare(self, x, cloud=None):
        jnp = self.eng._jnp
        parts = [self._cloud_batch(x, type(g)(*[jnp.asarray(a) for a in g])) for g in self._occ_batches]
        cl = tuple(jnp.concatenate([pt[i] for pt in parts]) for i in range(9))
        vmin, vmax = self._build_grid(cl[0], cl[2])
        self._state = (cl, vmin, vmax)
        self._active = {}

    def _active_tiles(self, ai, ang):
        key = tuple(int(i) for i in ai)
        if key in self._active:
            return self._active[key]
        jnp = self.eng._jnp
        cl, vmin, vmax = self._state
        hit = np.asarray(self._coarse_hits(cl, vmin, vmax, jnp.asarray(self._sel), ang[0]))
        full = self.eng.problem.tiles
        active = np.zeros(full.n_tiles, bool)
        pid, u, v = self._sel_pid[hit], self._sel_u[hit], self._sel_v[hit]
        for kk in np.unique(pid):
            m = pid == kk
            r0, nr = full.prow[kk]
            c0, nc = full.pcol[kk]
            ri = np.clip(np.searchsorted(full.un[r0 : r0 + nr, -1], u[m]), 0, nr - 1)
            ci = np.clip(np.searchsorted(full.vn[c0 : c0 + nc, -1], v[m]), 0, nc - 1)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    t = self._full_lookup[r0 + np.clip(ri + dr, 0, nr - 1), np.clip(ci + dc, 0, nc - 1)]
                    active[t[t >= 0]] = True
        ids = np.nonzero(active)[0]
        self._active[key] = ids
        self.stats["active_tiles"] = max(self.stats["active_tiles"], len(ids))
        return ids

    def _run(self, x, ai, ang, k, ctx, G=None):
        jnp = self.eng._jnp
        eng = self.eng
        tiles = eng.problem.tiles
        ids = self._active_tiles(ai, ang)
        cl, vmin, vmax = self._state
        out = jnp.zeros((2, eng.Fc, eng.Ac, 2, 2)) if G is None else jnp.zeros((eng.problem.n_ctrl, 3))
        for i in range(0, len(ids), self.Bb):
            grid = tiles.batch(ids[i : i + self.Bb], self.Bb)
            grid = type(grid)(*[jnp.asarray(a) for a in grid])
            args = (x, grid, *ang, k, ctx, cl, vmin, vmax)
            out = out + (self._unit(*args) if G is None else self._unit_vjp(G, *args))
            self.stats["calls"] += 1
        return out

    def forward(self, x, ai, ang, k, ctx):
        return self._run(x, ai, ang, k, ctx)

    def pullback(self, G, x, ai, ang, k, ctx):
        return self._run(x, ai, ang, k, ctx, G)
