"""Triangle BVH with batched (numpy) ray traversal."""
from __future__ import annotations

import numpy as np

LEAF = 4


class BVH:
    def __init__(self, vertices, triangles):
        self.v = np.asarray(vertices, np.float64)
        tris = np.asarray(triangles, np.int64)
        p0, p1, p2 = self.v[tris[:, 0]], self.v[tris[:, 1]], self.v[tris[:, 2]]
        lo, hi = np.minimum(np.minimum(p0, p1), p2), np.maximum(np.maximum(p0, p1), p2)
        cen = (lo + hi) / 2
        order = np.arange(len(tris))
        nmin, nmax, left, right, start, count = [], [], [], [], [], []
        stack = [(0, len(tris), -1, 0)]
        while stack:
            s, e, parent, side = stack.pop()
            idx = order[s:e]
            node = len(nmin)
            nmin.append(lo[idx].min(0)); nmax.append(hi[idx].max(0))
            left.append(-1); right.append(-1); start.append(s); count.append(e - s)
            if parent >= 0:
                (left if side == 0 else right)[parent] = node
            if e - s > LEAF:
                c = cen[idx]
                ax = int(np.argmax(c.max(0) - c.min(0)))
                mid = (e - s) // 2
                part = np.argpartition(c[:, ax], mid)
                order[s:e] = idx[part]
                count[node] = 0
                stack.append((s + mid, e, node, 1))
                stack.append((s, s + mid, node, 0))
        self.nmin, self.nmax = np.array(nmin), np.array(nmax)
        self.left, self.right = np.array(left), np.array(right)
        self.start, self.count = np.array(start), np.array(count)
        self.order = order
        t = tris[order]
        self.p0 = self.v[t[:, 0]]
        self.e1 = self.v[t[:, 1]] - self.p0
        self.e2 = self.v[t[:, 2]] - self.p0
        self.lo, self.hi = self.nmin[0], self.nmax[0]

    def intersect(self, o, d, tmax=None, any_hit=False):
        """Closest hit per ray: (t, triangle index in the caller's order or -1, u, v).  ``any_hit`` stops a ray at
        its first hit (for shadow rays)."""
        n = len(o)
        t = np.full(n, np.inf) if tmax is None else np.array(np.broadcast_to(tmax, (n,)), float)
        tri = np.full(n, -1, np.int64)
        bu, bv = np.zeros(n), np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / d
        rays, nodes = np.arange(n), np.zeros(n, np.int64)
        while len(rays):
            ro, ri = o[rays], inv[rays]
            with np.errstate(invalid="ignore"):
                t0, t1 = (self.nmin[nodes] - ro) * ri, (self.nmax[nodes] - ro) * ri
            near = np.nanmax(np.minimum(t0, t1), axis=1)
            far = np.nanmin(np.maximum(t0, t1), axis=1)
            hit = (far >= np.maximum(near, 0.0)) & (near < t[rays])
            if any_hit:
                hit &= tri[rays] < 0
            rays, nodes = rays[hit], nodes[hit]
            leaf = self.left[nodes] < 0
            lr, ln = rays[leaf], nodes[leaf]
            for j in range(LEAF):
                m = self.count[ln] > j
                if not m.any():
                    break
                r, ti = lr[m], self.start[ln[m]] + j
                e1, e2, dd = self.e1[ti], self.e2[ti], d[r]
                pv = np.cross(dd, e2)
                det = np.einsum("ij,ij->i", e1, pv)
                with np.errstate(divide="ignore", invalid="ignore"):
                    idet = 1.0 / det
                    tv = o[r] - self.p0[ti]
                    u = np.einsum("ij,ij->i", tv, pv) * idet
                    qv = np.cross(tv, e1)
                    v = np.einsum("ij,ij->i", dd, qv) * idet
                    tt = np.einsum("ij,ij->i", e2, qv) * idet
                with np.errstate(invalid="ignore"):
                    ok = (np.abs(det) > 1e-14) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (tt > 1e-9) & (tt < t[r])
                if ok.any():
                    r, ti, tt, u, v = r[ok], ti[ok], tt[ok], u[ok], v[ok]
                    srt = np.argsort(-tt, kind="stable")            # the closest candidate of a ray is written last
                    r, ti, tt, u, v = r[srt], ti[srt], tt[srt], u[srt], v[srt]
                    t[r], tri[r], bu[r], bv[r] = tt, self.order[ti], u, v
            ir, inn = rays[~leaf], nodes[~leaf]
            rays = np.concatenate([ir, ir])
            nodes = np.concatenate([self.left[inn], self.right[inn]])
        return t, tri, bu, bv
