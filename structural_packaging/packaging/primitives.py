"""Rigid envelopes: signed distance, surface and volume sample points, meshes."""
from __future__ import annotations

import math

import numpy as np

from ..geometry.oml_mesh import _loft
from ..schemas.subsystems import BoxEnvelope

_AX = {"x": 0, "y": 1, "z": 2}


class RigidShape:
    """Axis-aligned box or cylinder, optionally grown outward by ``grow`` metres."""

    def __init__(self, env, grow: float = 0.0):
        self.env = env
        self.grow = grow
        if isinstance(env, BoxEnvelope):
            self.kind = "box"
            self.half = np.asarray(env.size) / 2 + grow
        else:
            self.kind = "capsule" if env.end_caps == "hemispherical" else "cylinder"
            self.axis = _AX[env.axis]
            self.r = env.diameter / 2 + grow
            self.hl = env.length / 2 + grow
            self.half = np.full(3, self.r)
            self.half[self.axis] = self.hl

    def grown(self, extra: float) -> "RigidShape":
        return RigidShape(self.env, self.grow + extra)

    def sdf(self, x, y, z, c) -> np.ndarray:
        """Signed distance at broadcastable coordinates for a shape centred at ``c``."""
        d = [np.abs(x - c[0]), np.abs(y - c[1]), np.abs(z - c[2])]
        if self.kind == "box":
            q = [d[a] - self.half[a] for a in range(3)]
            out = np.sqrt(sum(np.maximum(v, 0.0)**2 for v in q))
            return out + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0.0)
        a = self.axis
        o = [i for i in range(3) if i != a]
        rad = np.sqrt(d[o[0]]**2 + d[o[1]]**2)
        if self.kind == "capsule":
            q = np.maximum(d[a] - (self.hl - self.r), 0.0)
            return np.sqrt(rad**2 + q**2) - self.r
        dr, da = rad - self.r, d[a] - self.hl
        return (np.sqrt(np.maximum(dr, 0.0)**2 + np.maximum(da, 0.0)**2)
                + np.minimum(np.maximum(dr, da), 0.0))

    def sdf_points(self, P, c) -> np.ndarray:
        return self.sdf(P[:, 0], P[:, 1], P[:, 2], c)

    def surface_points(self, m: int = 5) -> np.ndarray:
        """Points on the surface, relative to the centre."""
        if self.kind == "box":
            t = np.linspace(-1, 1, m)
            u, v = [a.ravel() for a in np.meshgrid(t, t, indexing="ij")]
            pts = []
            for a in range(3):
                for s in (-1.0, 1.0):
                    q = np.zeros((len(u), 3))
                    o = [i for i in range(3) if i != a]
                    q[:, a] = s
                    q[:, o[0]], q[:, o[1]] = u, v
                    pts.append(q * self.half)
            return np.vstack(pts)
        V, _ = self.mesh(n_theta=16, n_axial=7)
        return V

    def volume_points(self, n: int = 14) -> np.ndarray:
        """Equal-weight points filling the shape, relative to the centre, sorted by z."""
        t = (np.arange(n) + 0.5) / n * 2 - 1
        g = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3) * self.half
        g = g[self.sdf_points(g, (0.0, 0.0, 0.0)) < 0]
        return g[np.argsort(g[:, 2], kind="stable")]

    def mesh(self, n_theta: int = 48, n_axial: int = 2):
        """Closed triangle mesh, relative to the centre."""
        if self.kind == "box":
            h = self.half
            V = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                         float) * h
            F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
            return V, F
        th = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)
        if self.kind == "cylinder":
            stations = [(s, self.r) for s in np.linspace(-self.hl, self.hl, max(n_axial, 2))]
            caps = True
        else:
            seg = self.hl - self.r
            lat = np.linspace(0, math.pi / 2, 9)[1:]
            stations = ([(-seg - self.r * math.sin(b), self.r * math.cos(b)) for b in lat[::-1]]
                        + [(s, self.r) for s in np.linspace(-seg, seg, max(n_axial, 2))]
                        + [(seg + self.r * math.sin(b), self.r * math.cos(b)) for b in lat])
            caps = False
        o = [i for i in range(3) if i != self.axis]
        secs = []
        for s, r in stations:
            q = np.zeros((n_theta, 3))
            q[:, self.axis] = s
            q[:, o[0]], q[:, o[1]] = r * np.cos(th), r * np.sin(th)
            secs.append(q)
        return _loft(secs, caps, caps)
