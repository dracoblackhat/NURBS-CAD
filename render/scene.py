"""Render Studio: physically based path tracing of CAD models.

Unbiased Monte-Carlo path tracer (numpy): metal / dielectric / glass materials with a GGX microfacet model, image
based studio or sky lighting, a sun with soft shadows, a ground plane, filmic tone mapping.  Rendering is
progressive (one sample per pixel per pass), so a server can stream previews and stop early.
"""
from __future__ import annotations

import io
import math
import threading

import numpy as np

from .bvh import BVH

MATERIALS = {
    # name: base colour (linear RGB), metallic, roughness, [transmission, ior, emission]
    "steel": dict(color=(0.56, 0.57, 0.58), metallic=1.0, roughness=0.35),
    "stainless": dict(color=(0.62, 0.62, 0.63), metallic=1.0, roughness=0.22),
    "brushed_steel": dict(color=(0.56, 0.57, 0.58), metallic=1.0, roughness=0.5),
    "aluminium": dict(color=(0.91, 0.92, 0.92), metallic=1.0, roughness=0.3),
    "anodized_black": dict(color=(0.02, 0.02, 0.025), metallic=1.0, roughness=0.45),
    "anodized_red": dict(color=(0.55, 0.03, 0.03), metallic=1.0, roughness=0.4),
    "anodized_blue": dict(color=(0.03, 0.12, 0.55), metallic=1.0, roughness=0.4),
    "titanium": dict(color=(0.54, 0.50, 0.45), metallic=1.0, roughness=0.4),
    "chrome": dict(color=(0.55, 0.56, 0.56), metallic=1.0, roughness=0.05),
    "gold": dict(color=(1.0, 0.77, 0.34), metallic=1.0, roughness=0.2),
    "copper": dict(color=(0.95, 0.64, 0.54), metallic=1.0, roughness=0.25),
    "brass": dict(color=(0.91, 0.78, 0.42), metallic=1.0, roughness=0.3),
    "cast_iron": dict(color=(0.21, 0.21, 0.21), metallic=1.0, roughness=0.75),
    "plastic_white": dict(color=(0.85, 0.85, 0.85), metallic=0.0, roughness=0.35),
    "plastic_black": dict(color=(0.02, 0.02, 0.02), metallic=0.0, roughness=0.35),
    "plastic_red": dict(color=(0.7, 0.03, 0.03), metallic=0.0, roughness=0.3),
    "plastic_blue": dict(color=(0.03, 0.15, 0.7), metallic=0.0, roughness=0.3),
    "plastic_green": dict(color=(0.03, 0.45, 0.1), metallic=0.0, roughness=0.3),
    "plastic_yellow": dict(color=(0.85, 0.65, 0.02), metallic=0.0, roughness=0.3),
    "rubber": dict(color=(0.02, 0.02, 0.02), metallic=0.0, roughness=0.9),
    "paint_olive": dict(color=(0.13, 0.15, 0.07), metallic=0.0, roughness=0.6),
    "paint_grey": dict(color=(0.3, 0.32, 0.33), metallic=0.0, roughness=0.5),
    "ceramic": dict(color=(0.9, 0.9, 0.88), metallic=0.0, roughness=0.1),
    "wood": dict(color=(0.45, 0.27, 0.12), metallic=0.0, roughness=0.6),
    "glass": dict(color=(1.0, 1.0, 1.0), metallic=0.0, roughness=0.0, transmission=1.0, ior=1.5),
    "clear_plastic": dict(color=(0.95, 0.97, 1.0), metallic=0.0, roughness=0.0, transmission=1.0, ior=1.49),
    "matte_white": dict(color=(0.8, 0.8, 0.8), metallic=0.0, roughness=1.0),
    "emissive": dict(color=(0.0, 0.0, 0.0), metallic=0.0, roughness=1.0, emission=(8.0, 8.0, 8.0)),
}
DEFAULT_PALETTE = ["aluminium", "plastic_blue", "steel", "plastic_red", "brass", "plastic_white", "copper", "paint_grey"]
VIEWS = {"iso": (1, -1, 0.8), "front": (0, -1, 0.15), "back": (0, 1, 0.15), "right": (1, 0, 0.15), "left": (-1, 0, 0.15),
         "top": (0.001, -0.05, 1), "iso_left": (-1, -1, 0.8), "iso_back": (-1, 1, 0.8), "low": (1, -1, 0.25)}


class RenderError(ValueError):
    pass


def material(spec) -> dict:
    """Resolve a preset name, a preset with overrides ({"preset": "steel", "roughness": 0.1}) or a full definition."""
    if isinstance(spec, str):
        if spec not in MATERIALS:
            raise RenderError(f"unknown material '{spec}' (presets: {sorted(MATERIALS)})")
        spec = MATERIALS[spec]
    elif isinstance(spec, dict) and "preset" in spec:
        spec = {**material(spec["preset"]), **{k_: v for k_, v in spec.items() if k_ != "preset"}}
    elif not isinstance(spec, dict):
        raise RenderError("a material is a preset name or a dict (color, metallic, roughness, transmission, ior, emission)")
    m = {"color": (0.8, 0.8, 0.8), "metallic": 0.0, "roughness": 0.5, "transmission": 0.0, "ior": 1.5, "emission": (0, 0, 0)}
    unknown = set(spec) - set(m)
    if unknown:
        raise RenderError(f"unknown material properties {sorted(unknown)}")
    m.update(spec)
    m["color"] = tuple(float(c) for c in m["color"])
    m["emission"] = tuple(float(c) for c in m["emission"])
    for key in ("metallic", "roughness", "transmission"):
        if not 0.0 <= float(m[key]) <= 1.0:
            raise RenderError(f"material {key} must be between 0 and 1")
    return m


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _basis(n):
    """Orthonormal tangents for unit normals (Duff et al.)."""
    s = np.where(n[:, 2] >= 0, 1.0, -1.0)
    a = -1.0 / (s + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1 + s * n[:, 0] ** 2 * a, s * b, -s * n[:, 0]], 1)
    bt = np.stack([b, s + n[:, 1] ** 2 * a, -n[:, 1]], 1)
    return t, bt


def tonemap(hdr, exposure=1.0):
    """ACES filmic curve + sRGB transfer; returns uint8."""
    x = np.maximum(hdr * exposure, 0.0)
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


class RenderResult:
    def __init__(self, hdr, alpha, samples, exposure, seconds):
        self.hdr, self.alpha, self.samples, self.exposure, self.seconds = hdr, alpha, samples, exposure, seconds

    @property
    def image(self) -> np.ndarray:
        """(H, W, 3) uint8, tone mapped."""
        return tonemap(self.hdr, self.exposure)

    def _pil(self, transparent=False):
        try:
            from PIL import Image
        except ImportError as e:  # pragma: no cover
            raise RenderError("writing images needs Pillow (pip install pillow)") from e
        if transparent:
            a = (np.clip(self.alpha, 0, 1) * 255 + 0.5).astype(np.uint8)
            return Image.fromarray(np.dstack([self.image, a]), "RGBA")
        return Image.fromarray(self.image, "RGB")

    def save(self, path, transparent=False) -> str:
        """PNG / JPEG / ... by extension; ``transparent`` writes the background as alpha (PNG)."""
        img = self._pil(transparent)
        if str(path).lower().endswith((".jpg", ".jpeg")):
            img = img.convert("RGB")
        img.save(str(path))
        return str(path)

    def png(self, transparent=False) -> bytes:
        buf = io.BytesIO()
        self._pil(transparent).save(buf, "PNG")
        return buf.getvalue()


class Scene:
    def __init__(self):
        self._v, self._t, self._n, self._mat = [], [], [], []
        self.materials, self.objects = [], []
        self._nv = 0
        self.cam = None
        self.env = {"kind": "studio", "intensity": 1.0, "rotation": 0.0}
        self.sun = {"direction": (0.35, -0.45, 0.82), "intensity": 2.2, "size": 5.0, "color": (1.0, 0.97, 0.92)}
        self.ground = {"enabled": True, "material": material({"color": (0.62, 0.62, 0.62), "roughness": 0.9}), "offset": 0.0}
        self.background = None
        self._bvh = None

    # -- content ------------------------------------------------------------------------------------
    def _material_id(self, spec) -> int:
        m = material(spec)
        for i, o in enumerate(self.materials):
            if o == m:
                return i
        self.materials.append(m)
        return len(self.materials) - 1

    def add_mesh(self, vertices, triangles, mat="aluminium", name=None, normals=None, transform=None):
        v = np.asarray(vertices, float).reshape(-1, 3)
        t = np.asarray(triangles, np.int64).reshape(-1, 3)
        if not len(t):
            return
        if transform is not None:
            M = np.asarray(transform, float)
            v = v @ M[:3, :3].T + M[:3, 3]
            if normals is not None:
                normals = np.asarray(normals, float) @ M[:3, :3].T
        if normals is None:                                   # area-weighted vertex normals
            fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            normals = np.zeros_like(v)
            for i in range(3):
                np.add.at(normals, t[:, i], fn)
        self._v.append(v); self._t.append(t + self._nv); self._n.append(_unit(np.asarray(normals, float)))
        self._mat.append(np.full(len(t), self._material_id(mat)))
        self._nv += len(v)
        self.objects.append({"name": name or f"object{len(self.objects) + 1}", "triangles": len(t), "material": material(mat)})
        self._bvh = None

    def add_shape(self, shape, mat="aluminium", name=None, quality=1.0, transform=None):
        """Tessellate a B-Rep shape; normals are smooth within each CAD face and sharp across edges."""
        from part_studio import kernel as k
        lo, hi = k.bbox(shape)
        defl = float(np.linalg.norm(hi - lo)) * 1.5e-3 / max(quality, 1e-3)
        for v, t in k.tessellate(shape, defl, 0.25 / max(quality, 1e-3)):
            if len(t):
                self.add_mesh(v, t, mat, name, transform=transform)
                self.objects.pop()
        self.objects.append({"name": name or f"object{len(self.objects) + 1}", "material": material(mat)})

    @classmethod
    def from_studio(cls, result, materials: dict | None = None, bodies=None, default=None, quality=1.0) -> "Scene":
        """Scene of the bodies of a Part Studio regeneration.  ``materials`` = {body id: material}."""
        if hasattr(result, "regenerate"):
            result = result.regenerate()
        sc = cls()
        for i, b in enumerate(bodies or result.bodies):
            m = (materials or {}).get(b, default or DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)])
            sc.add_shape(result.shape(b), m, b, quality)
        if not sc._t:
            raise RenderError("nothing to render: the model has no faces")
        return sc

    @classmethod
    def from_assembly(cls, assembly, materials: dict | None = None, default=None, quality=1.0) -> "Scene":
        """Scene of the instances of an assembly in their solved positions.  ``materials`` is keyed by instance id
        or by the instance's studio / part name."""
        sc = cls()
        mats = materials or {}
        for i, inst in enumerate(assembly._active()):
            src = inst.get("source", {})
            m = mats.get(inst["id"], mats.get(src.get("studio"), mats.get(inst.get("name"),
                         default or ("steel" if "standard" in src else DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)]))))
            sc.add_shape(assembly.world_shape(inst["id"]), m, inst["id"], quality)
        if not sc._t:
            raise RenderError("nothing to render: the assembly has no instances")
        return sc

    # -- look ---------------------------------------------------------------------------------------
    def bounds(self):
        v = np.vstack(self._v)
        return v.min(0), v.max(0)

    def camera(self, view="iso", position=None, target=None, fov=32.0, up=(0, 0, 1), zoom=1.0):
        """Perspective camera.  Either a named ``view`` fitted to the model, or an explicit ``position`` / ``target``."""
        if not 1.0 <= fov <= 150.0:
            raise RenderError("camera fov must be between 1 and 150 degrees")
        self.cam = {"view": view, "position": position, "target": target, "fov": float(fov), "up": tuple(up), "zoom": float(zoom)}
        return self

    def environment(self, kind="studio", intensity=1.0, rotation=0.0, sun=None, background=None):
        """``kind``: studio, sky or white.  ``sun`` = dict(direction, intensity, size degrees, color) or False.
        ``background``: RGB shown behind the model instead of the environment."""
        if kind not in ("studio", "sky", "white"):
            raise RenderError("environment must be 'studio', 'sky' or 'white'")
        self.env = {"kind": kind, "intensity": float(intensity), "rotation": float(rotation)}
        if sun is False:
            self.sun = None
        elif sun:
            self.sun = {**(self.sun or {"direction": (0.35, -0.45, 0.82), "intensity": 2.5, "size": 4.0, "color": (1, 1, 1)}), **sun}
        self.background = background
        return self

    def floor(self, enabled=True, mat=None, offset=0.0):
        self.ground = {"enabled": bool(enabled), "material": material(mat) if mat else self.ground["material"], "offset": float(offset)}
        return self

    def _env(self, d):
        kind, I = self.env["kind"], self.env["intensity"]
        if self.env["rotation"]:
            a = math.radians(self.env["rotation"])
            d = np.stack([d[:, 0] * math.cos(a) + d[:, 1] * math.sin(a), -d[:, 0] * math.sin(a) + d[:, 1] * math.cos(a), d[:, 2]], 1)
        z = d[:, 2:3]
        if kind == "white":
            return np.full((len(d), 3), I)
        if kind == "sky":
            t = np.clip(z, 0, 1) ** 0.45
            sky = (1 - t) * np.array([0.9, 0.93, 1.0]) + t * np.array([0.22, 0.42, 0.9])
            return np.where(z >= 0, sky, np.array([0.32, 0.3, 0.28])) * I
        base = 0.08 + 0.34 * np.clip(z * 0.5 + 0.5, 0, 1) ** 2                       # studio: dark floor to grey ceiling
        col = np.repeat(base, 3, 1)
        for dirn, cosw, power in (((-0.55, -0.6, 0.58), 0.88, 3.2), ((0.8, -0.25, 0.55), 0.94, 2.0), ((0.0, 0.9, 0.45), 0.92, 1.4)):
            c = d @ _unit(np.array(dirn, float))
            col += power * np.clip((c - cosw) / (1 - cosw) * 4, 0, 1)[:, None]
        return col * I

    # -- rendering ----------------------------------------------------------------------------------
    def _prepare(self):
        if not self._t:
            raise RenderError("the scene is empty")
        if self._bvh is None:
            self._V, self._T = np.vstack(self._v), np.vstack(self._t)
            self._N, self._M = np.vstack(self._n), np.concatenate(self._mat)
            self._bvh = BVH(self._V, self._T)
            fn = np.cross(self._V[self._T[:, 1]] - self._V[self._T[:, 0]], self._V[self._T[:, 2]] - self._V[self._T[:, 0]])
            self._FN = _unit(fn)
        mats = self.materials + [self.ground["material"]]
        self._mc = np.array([m["color"] for m in mats])
        self._mm = np.array([m["metallic"] for m in mats], float)
        self._mr = np.array([max(m["roughness"], 0.02) ** 2 for m in mats], float)        # GGX alpha
        self._mt = np.array([m["transmission"] for m in mats], float)
        self._mi = np.array([m["ior"] for m in mats], float)
        self._me = np.array([m["emission"] for m in mats])

    def _camera_frame(self, aspect):
        lo, hi = self.bounds()
        c = self.cam or {"view": "iso", "position": None, "target": None, "fov": 32.0, "up": (0, 0, 1), "zoom": 1.0}
        target = np.asarray(c["target"], float) if c["target"] is not None else (lo + hi) / 2
        fov = math.radians(c["fov"])
        if c["position"] is not None:
            pos = np.asarray(c["position"], float)
        else:
            if c["view"] not in VIEWS:
                raise RenderError(f"unknown camera view '{c['view']}' (use one of {sorted(VIEWS)} or give a position)")
            radius = float(np.linalg.norm(hi - lo)) / 2 or 1.0
            half = min(fov, 2 * math.atan(math.tan(fov / 2) * aspect)) / 2
            pos = target + _unit(np.array(VIEWS[c["view"]], float)) * radius / math.sin(half) * 1.08 / c["zoom"]
        w = _unit(target - pos)
        if np.linalg.norm(target - pos) < 1e-12:
            raise RenderError("camera position and target coincide")
        u = np.cross(w, np.asarray(c["up"], float))
        if np.linalg.norm(u) < 1e-9:
            u = np.cross(w, np.array([0.0, 1.0, 0.0]))
        u = _unit(u)
        return pos, u, np.cross(u, w), w, math.tan(fov / 2)

    def _trace(self, o, d, tmax=None, shadow=False):
        """Closest hit against the meshes and the ground plane: (t, tri or -2 for ground / -1, u, v)."""
        t, tri, bu, bv = self._bvh.intersect(o, d, tmax, any_hit=shadow)
        if self.ground["enabled"]:
            z0 = self._bvh.lo[2] - self.ground["offset"]
            with np.errstate(divide="ignore", invalid="ignore"):
                tg = (z0 - o[:, 2]) / d[:, 2]
            g = np.isfinite(tg) & (tg > 1e-7) & (tg < t)
            t = np.where(g, tg, t)
            tri = np.where(g, -2, tri)
        return t, tri, bu, bv

    def _bsdf(self, n, wo, wi, mid):
        """Diffuse + GGX specular BSDF times cos(theta_i)."""
        nl, nv = np.clip(_dot(n, wi), 0, 1), np.clip(_dot(n, wo), 1e-4, 1)
        h = _unit(wo + wi)
        nh, vh = np.clip(_dot(n, h), 0, 1), np.clip(_dot(wo, h), 0, 1)
        a, base, metal = self._mr[mid], self._mc[mid], self._mm[mid][:, None]
        a2 = a * a
        D = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2 + 1e-12)
        g1 = lambda x: 2 * x / (x + np.sqrt(a2 + (1 - a2) * x * x) + 1e-12)
        F0 = 0.04 * (1 - metal) + base * metal
        F = F0 + (1 - F0) * ((1 - vh) ** 5)[:, None]
        spec = F * (D * g1(nl) * g1(nv) / (4 * nv * np.maximum(nl, 1e-4)))[:, None]
        diff = (1 - metal) * base / math.pi
        return (diff + spec) * nl[:, None]

    def _radiance(self, o, d, rng, max_bounces):
        n = len(o)
        L, thr = np.zeros((n, 3)), np.ones((n, 3))
        alpha = np.ones(n)
        act = np.arange(n)
        size = float(np.linalg.norm(self._bvh.hi - self._bvh.lo)) or 1.0
        eps = size * 1e-6
        ground_id = len(self.materials)
        for bounce in range(max_bounces + 1):
            if not len(act):
                break
            t, tri, bu, bv = self._trace(o, d)
            miss = tri == -1
            if miss.any():
                e = self._env(d[miss])
                if bounce == 0:
                    alpha[act[miss]] = 0.0
                    if self.background is not None:
                        e = np.broadcast_to(np.asarray(self.background, float), e.shape)
                L[act[miss]] += thr[act[miss]] * e
            keep = ~miss
            act, o, d, t, tri, bu, bv = act[keep], o[keep], d[keep], t[keep], tri[keep], bu[keep], bv[keep]
            if not len(act):
                break
            p = o + d * t[:, None]
            gnd = tri == -2
            ti = np.where(gnd, 0, tri)
            T = self._T[ti]
            ns = _unit(self._N[T[:, 0]] * (1 - bu - bv)[:, None] + self._N[T[:, 1]] * bu[:, None] + self._N[T[:, 2]] * bv[:, None])
            ng = self._FN[ti].copy()
            ns[gnd] = ng[gnd] = (0.0, 0.0, 1.0)
            mid = np.where(gnd, ground_id, self._M[ti])
            wo = -d
            entering = _dot(ng, wo) > 0
            ng = np.where(entering[:, None], ng, -ng)
            ns = np.where((_dot(ns, ng) < 0)[:, None], -ns, ns)
            ns = np.where((_dot(ns, wo) <= 1e-4)[:, None], ng, ns)
            L[act] += thr[act] * self._me[mid]
            glass = rng.random(len(act)) < self._mt[mid]
            # direct light from the sun (soft shadows from its angular size)
            if self.sun is not None and self.sun["intensity"] > 0:
                sd = _unit(np.asarray(self.sun["direction"], float))
                st, sb = _basis(sd[None, :])
                r = math.tan(math.radians(self.sun["size"]) / 2) * np.sqrt(rng.random(len(act)))
                ph = 2 * math.pi * rng.random(len(act))
                wi = _unit(sd + st * (r * np.cos(ph))[:, None] + sb * (r * np.sin(ph))[:, None])
                lit = (_dot(ns, wi) > 0) & (_dot(ng, wi) > 0) & ~glass
                if lit.any():
                    ts, tris, _, _ = self._trace(p[lit] + ng[lit] * eps, wi[lit], shadow=True)
                    vis = tris == -1
                    idx = np.where(lit)[0][vis]
                    f = self._bsdf(ns[idx], wo[idx], wi[idx], mid[idx])
                    L[act[idx]] += thr[act[idx]] * f * (np.asarray(self.sun["color"], float) * self.sun["intensity"])
            # sample the next direction
            m = len(act)
            new_d, w = np.zeros((m, 3)), np.ones((m, 3))
            new_o = p + ng * eps
            base, metal, a = self._mc[mid], self._mm[mid], self._mr[mid]
            p_spec = np.clip(0.25 + 0.75 * metal, 0, 1)
            spec = (rng.random(m) < p_spec) & ~glass
            diff = ~spec & ~glass
            tx, ty = _basis(ns)
            u1, u2 = rng.random(m), rng.random(m)
            if diff.any():
                r, ph = np.sqrt(u1[diff]), 2 * math.pi * u2[diff]
                loc = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(np.maximum(0, 1 - u1[diff]))], 1)
                new_d[diff] = tx[diff] * loc[:, :1] + ty[diff] * loc[:, 1:2] + ns[diff] * loc[:, 2:]
                w[diff] = base[diff] * ((1 - metal[diff]) / (1 - p_spec[diff]))[:, None]
            if spec.any():
                a2 = a[spec] ** 2
                ct = np.sqrt((1 - u1[spec]) / (1 + (a2 - 1) * u1[spec]))
                sn, ph = np.sqrt(np.maximum(0, 1 - ct * ct)), 2 * math.pi * u2[spec]
                h = _unit(tx[spec] * (sn * np.cos(ph))[:, None] + ty[spec] * (sn * np.sin(ph))[:, None] + ns[spec] * ct[:, None])
                v = wo[spec]
                vh = _dot(v, h)
                wi = 2 * vh[:, None] * h - v
                nl, nv, nh = _dot(ns[spec], wi), np.clip(_dot(ns[spec], v), 1e-4, 1), np.clip(ct, 1e-4, 1)
                g1 = lambda x: 2 * x / (x + np.sqrt(a2 + (1 - a2) * x * x) + 1e-12)
                F0 = 0.04 * (1 - metal[spec])[:, None] + base[spec] * metal[spec][:, None]
                F = F0 + (1 - F0) * ((1 - np.clip(vh, 0, 1)) ** 5)[:, None]
                ok = (nl > 0) & (vh > 0) & (_dot(ng[spec], wi) > 0)
                wgt = F * (g1(np.clip(nl, 0, 1)) * g1(nv) * np.clip(vh, 0, 1) / (nv * nh) / p_spec[spec])[:, None]
                new_d[spec] = wi
                w[spec] = np.where(ok[:, None], wgt, 0.0)
            if glass.any():
                g = glass
                eta = np.where(entering[g], 1.0 / self._mi[mid[g]], self._mi[mid[g]])
                nn, v = ns[g], wo[g]
                c = np.clip(_dot(nn, v), 0, 1)
                k2 = 1 - eta * eta * (1 - c * c)
                r0 = ((1 - self._mi[mid[g]]) / (1 + self._mi[mid[g]])) ** 2
                fres = np.where(k2 < 0, 1.0, r0 + (1 - r0) * (1 - c) ** 5)
                refl = rng.random(int(g.sum())) < fres
                rd = 2 * c[:, None] * nn - v
                td = -eta[:, None] * v + (eta * c - np.sqrt(np.maximum(k2, 0)))[:, None] * nn
                new_d[g] = np.where(refl[:, None], rd, td)
                new_o[g] = p[g] + np.where(refl[:, None], ng[g], -ng[g]) * eps
                w[g] = np.where(refl[:, None], 1.0, base[g])
            thr[act] *= w
            alive = thr[act].max(1) > 1e-6
            if bounce >= 2:                                           # Russian roulette
                q = np.clip(thr[act].max(1), 0.05, 0.95)
                surv = rng.random(m) < q
                thr[act[surv]] /= q[surv][:, None]
                alive &= surv
            act, o, d = act[alive], new_o[alive], _unit(new_d[alive])
        return L, alpha

    def render(self, width=640, height=480, samples=32, max_bounces=4, seed=0, exposure=1.0, clamp=12.0, progress=None,
               chunk=150_000) -> RenderResult:
        """Path trace the scene.  ``progress(done_samples, total, RenderResult)`` is called after every pass and may
        return False to stop early (the result so far is returned)."""
        import time
        if width < 1 or height < 1 or width * height > 16_000_000:
            raise RenderError("image size must be between 1x1 and 16 megapixels")
        if samples < 1 or max_bounces < 0:
            raise RenderError("samples must be >= 1 and max_bounces >= 0")
        self._prepare()
        t0 = time.time()
        pos, u, v, w, th = self._camera_frame(width / height)
        rng = np.random.default_rng(seed)
        ys, xs = np.mgrid[0:height, 0:width]
        xs, ys = xs.ravel().astype(float), ys.ravel().astype(float)
        acc, acc_a = np.zeros((width * height, 3)), np.zeros(width * height)
        done, result = 0, None
        for s in range(samples):
            for a in range(0, width * height, chunk):
                sl = slice(a, min(a + chunk, width * height))
                px = (xs[sl] + rng.random(sl.stop - sl.start)) / width * 2 - 1
                py = 1 - (ys[sl] + rng.random(sl.stop - sl.start)) / height * 2
                d = _unit(w + u * (px * th * width / height)[:, None] + v * (py * th)[:, None])
                o = np.broadcast_to(pos, d.shape).copy()
                L, al = self._radiance(o, d, rng, max_bounces)
                acc[sl] += np.minimum(L, clamp) if clamp else L
                acc_a[sl] += al
            done = s + 1
            if progress is not None:
                result = RenderResult((acc / done).reshape(height, width, 3), (acc_a / done).reshape(height, width), done,
                                      exposure, time.time() - t0)
                if progress(done, samples, result) is False:
                    break
        return RenderResult((acc / done).reshape(height, width, 3), (acc_a / done).reshape(height, width), done, exposure,
                            time.time() - t0)


class RenderJob:
    """Background render with progress, preview and cancel: what a render service runs per request."""

    def __init__(self, scene: Scene, **options):
        self.scene, self.options = scene, options
        self.done, self.total, self.state, self.error = 0, options.get("samples", 32), "queued", None
        self.result = None
        self._cancel = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "RenderJob":
        self.state = "running"
        self._thread.start()
        return self

    def _progress(self, done, total, result):
        self.done, self.total, self.result = done, total, result
        return not self._cancel

    def _run(self):
        try:
            self.result = self.scene.render(progress=self._progress, **self.options)
            self.state = "cancelled" if self._cancel else "done"
        except Exception as e:
            self.state, self.error = "failed", str(e)

    def cancel(self):
        self._cancel = True

    def wait(self, timeout=None) -> RenderResult:
        self._thread.join(timeout)
        if self.state == "failed":
            raise RenderError(self.error)
        return self.result

    def status(self) -> dict:
        return {"state": self.state, "samples_done": self.done, "samples": self.total, "error": self.error}
