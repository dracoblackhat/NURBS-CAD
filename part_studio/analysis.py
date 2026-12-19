"""Surface diagnostics: curvature maps, zebra stripes, dihedral (edge continuity) analysis
and draft analysis.  Each returns per-vertex data on the display mesh (ready for a vertex
colour / shader in the viewer) together with numeric summaries."""
from __future__ import annotations

import math

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from . import kernel as k


def _face_samples(face, lin_defl, ang_defl):
    """Mesh nodes of a face with position, outward normal and principal curvatures."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None or not tri.HasUVNodes():
        return None
    surf = BRepAdaptor_Surface(face)
    props = BRepLProp_SLProps(surf, 2, 1e-9)
    rev = face.Orientation() == TopAbs_REVERSED
    n = tri.NbNodes()
    P, N, K1, K2 = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n), np.zeros(n)
    tr = loc.Transformation()
    for i in range(1, n + 1):
        uv = tri.UVNode(i)
        props.SetParameters(uv.X(), uv.Y())
        P[i - 1] = k.arr(tri.Node(i).Transformed(tr))
        if props.IsNormalDefined():
            nv = k.arr(props.Normal())
            N[i - 1] = -nv if rev else nv
        if props.IsCurvatureDefined():
            a, b = props.MaxCurvature(), props.MinCurvature()
            if not rev:                  # sign convention: convex (sphere-like) is positive
                a, b = -b, -a
            K1[i - 1], K2[i - 1] = a, b
        else:
            K1[i - 1] = K2[i - 1] = np.nan
    T = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)], dtype=int) - 1
    if rev and len(T):
        T = T[:, ::-1]
    return P, N, K1, K2, T


def _mesh(shape, lin_defl, ang_defl):
    BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True)
    out = []
    for f in k.faces(shape):
        s = _face_samples(f, lin_defl, ang_defl)
        if s is not None:
            out.append((f, s))
    return out


def _assemble(parts, scalar):
    V, N, T, S, base = [], [], [], [], 0
    for (P, Nn, K1, K2, Tr), sc in zip(parts, scalar):
        V.append(P); N.append(Nn); T.append(Tr + base); S.append(sc)
        base += len(P)
    cat = lambda xs, w: np.concatenate(xs) if xs else np.zeros((0, w) if w else 0)
    return cat(V, 3), cat(N, 3), cat(T, 3).astype(int), cat(S, 0)


def colormap(values, lo, hi, diverging=True):
    """Blue-white-red (diverging) or blue-green-red ramp -> Nx3 floats in 0..1."""
    v = np.asarray(values, float)
    t = np.clip((v - lo) / (hi - lo) if hi > lo else np.zeros_like(v), 0, 1)
    t = np.where(np.isfinite(t), t, 0.5)
    if diverging:
        r = np.clip(2 * t, 0, 1); b = np.clip(2 - 2 * t, 0, 1); g = 1 - np.abs(2 * t - 1)
        return np.stack([np.where(t >= 0.5, 1, r), g, np.where(t <= 0.5, 1, b)], axis=1)
    return np.stack([np.clip(2 * t - 1, 0, 1), 1 - np.abs(2 * t - 1), np.clip(1 - 2 * t, 0, 1)], axis=1)


def curvature(shape, kind="gaussian", lin_defl=0.05, ang_defl=0.2, face_names=None) -> dict:
    """Gaussian (K = k1 k2), mean (H = (k1 + k2) / 2), max or min principal curvature map.
    Sign convention: convex regions (a ball) have positive principal curvatures."""
    if kind not in ("gaussian", "mean", "max", "min"):
        raise ValueError(f"unknown curvature kind '{kind}'")
    data = _mesh(shape, lin_defl, ang_defl)
    fn = {"gaussian": lambda a, b: a * b, "mean": lambda a, b: (a + b) / 2,
          "max": lambda a, b: a, "min": lambda a, b: b}[kind]
    scal = [fn(s[2], s[3]) for _, s in data]
    V, N, T, S = _assemble([s for _, s in data], scal)
    finite = S[np.isfinite(S)]
    lo, hi = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 0.0)
    m = max(abs(lo), abs(hi)) or 1.0
    faces = []
    for (f, s), sc in zip(data, scal):
        fin = sc[np.isfinite(sc)]
        faces.append({"name": face_names.get(k.Key(f)) if face_names else None, "surface": k.surface_type(f),
                      "min": float(fin.min()) if len(fin) else None, "max": float(fin.max()) if len(fin) else None,
                      "mean": float(fin.mean()) if len(fin) else None})
    return {"kind": kind, "vertices": V, "normals": N, "triangles": T, "values": S,
            "colors": colormap(S, -m, m), "range": [lo, hi], "faces": faces}


def zebra(shape, view_direction=(0, 0, 1), stripes=12, lin_defl=0.05, ang_defl=0.2) -> dict:
    """Zebra stripes: reflection of parallel light bands.  `values` is 0 / 1 per vertex for the
    given view; a shader should use `normals` with the same formula per pixel:
        r = reflect(view, n);  stripe = step(0, sin(stripes * atan2(r.y', r.x')))
    Stripes that break at an edge show G0, kinked stripes G1, smooth stripes G2."""
    v = k.unit(np.asarray(view_direction, float))
    data = _mesh(shape, lin_defl, ang_defl)
    ref = np.array([0.0, 0.0, 1.0]) if abs(v[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = k.unit(np.cross(v, ref)); e2 = np.cross(v, e1)
    scal = []
    for _, (P, N, K1, K2, T) in data:
        r = v - 2 * (N @ v)[:, None] * N
        ang = np.arctan2(r @ e2, r @ e1 + 1e-12)
        scal.append((np.sin(stripes * ang) >= 0).astype(float))
    V, N, T, S = _assemble([s for _, s in data], scal)
    return {"vertices": V, "normals": N, "triangles": T, "values": S, "stripes": stripes,
            "view_direction": v.tolist(), "colors": np.repeat(S[:, None], 3, axis=1)}


def draft(shape, pull_direction=(0, 0, 1), min_angle_deg=3.0, lin_defl=0.05, ang_defl=0.2, face_names=None) -> dict:
    """Draft angle of every surface point relative to the pull direction:
    angle = 90 deg - angle(normal, pull).  Positive faces release toward +pull, negative
    toward -pull; |angle| < min_angle needs draft."""
    d = k.unit(np.asarray(pull_direction, float))
    data = _mesh(shape, lin_defl, ang_defl)
    scal = [np.degrees(np.arcsin(np.clip(s[1] @ d, -1, 1))) for _, s in data]
    V, N, T, S = _assemble([s for _, s in data], scal)
    cls = np.where(S >= min_angle_deg, 1, np.where(S <= -min_angle_deg, -1, 0))
    colors = np.zeros((len(S), 3))
    colors[cls == 1] = (0.2, 0.75, 0.3); colors[cls == -1] = (0.2, 0.4, 0.9); colors[cls == 0] = (0.9, 0.25, 0.2)
    faces, area = [], {"positive": 0.0, "negative": 0.0, "needs_draft": 0.0, "straddle": 0.0}
    for (f, s), sc in zip(data, scal):
        lo, hi = float(sc.min()), float(sc.max())
        if lo >= min_angle_deg - 1e-6:
            c = "positive"
        elif hi <= -min_angle_deg + 1e-6:
            c = "negative"
        elif lo > -min_angle_deg and hi < min_angle_deg:
            c = "needs_draft"
        else:
            c = "straddle"
        a = k.area(f)
        area[c] += a
        faces.append({"name": face_names.get(k.Key(f)) if face_names else None, "class": c,
                      "min_angle": lo, "max_angle": hi, "area": a})
    return {"vertices": V, "normals": N, "triangles": T, "values": S, "classes": cls, "colors": colors,
            "faces": faces, "area": area, "pull_direction": d.tolist(), "min_angle": min_angle_deg}


def _normal_at(face, edge, t):
    """Outward face normal (and normal curvature across the edge) at parameter t of the edge."""
    c2 = BRepAdaptor_Curve2d(edge, face)
    uv = c2.Value(t)
    surf = BRepAdaptor_Surface(face)
    props = BRepLProp_SLProps(surf, uv.X(), uv.Y(), 2, 1e-9)
    if not props.IsNormalDefined():
        return None, None
    n = k.arr(props.Normal())
    rev = face.Orientation() == TopAbs_REVERSED
    if rev:
        n = -n
    kn = None
    if props.IsCurvatureDefined():
        # normal curvature in the direction perpendicular to the edge (Euler's formula)
        from OCP.gp import gp_Dir
        d1, d2 = gp_Dir(), gp_Dir()
        k1, k2 = props.MaxCurvature(), props.MinCurvature()
        try:
            props.CurvatureDirections(d1, d2)
            c = BRepAdaptor_Curve(edge)
            from OCP.gp import gp_Pnt, gp_Vec
            p, tv = gp_Pnt(), gp_Vec()
            c.D1(t, p, tv)
            tang = k.unit(k.arr(tv))
            across = k.unit(np.cross(n, tang))
            ca = float(across @ k.arr(d1))
            kn = k1 * ca ** 2 + k2 * (1 - ca ** 2)
            if rev:
                kn = -kn
        except Exception:
            kn = None
    return n, kn


def dihedral(shape, samples=9, tangent_tol_deg=0.5, curvature_tol=0.05, face_names=None) -> dict:
    """Angle between the two faces along every shared edge and the continuity it implies:
    G0 (sharp), G1 (tangent) or G2 (curvature across the edge also matches).
    angle = 0 for tangent faces; convex edges are positive, concave negative."""
    efm = k.edge_face_map(shape)
    rows = []
    for key, fs in efm.items():
        e = key.shape
        if len(fs) != 2 or BRep_Tool.Degenerated_s(e):
            if len(fs) == 1:
                rows.append({"faces": [face_names.get(k.Key(fs[0])) if face_names else None], "continuity": "boundary",
                             "max_angle": None, "min_angle": None, "length": k.length_of(e),
                             "mid": k.edge_mid(e).tolist()})
            continue
        if fs[0].IsSame(fs[1]):
            continue                                    # seam of a periodic face
        c = BRepAdaptor_Curve(e)
        a, b = c.FirstParameter(), c.LastParameter()
        angs, dk = [], []
        for i in range(samples):
            t = a + (b - a) * (i + 0.5) / samples
            try:
                n1, k1 = _normal_at(fs[0], e, t)
                n2, k2 = _normal_at(fs[1], e, t)
            except Exception:
                continue
            if n1 is None or n2 is None:
                continue
            ang = math.degrees(math.atan2(np.linalg.norm(np.cross(n1, n2)), float(n1 @ n2)))
            # convex if the faces fold away from the outward normals
            from OCP.gp import gp_Pnt, gp_Vec
            p, tv = gp_Pnt(), gp_Vec()
            c.D1(t, p, tv)
            tang = k.arr(tv)
            # direction pointing into face 1, in its tangent plane
            into1 = np.cross(n1, tang)
            probe = _inside_dir(fs[0], e, t, into1)
            sign = -1.0 if float(n2 @ probe) > 0 else 1.0
            angs.append(sign * ang)
            if k1 is not None and k2 is not None:
                dk.append(abs(k1 - k2) / max(abs(k1), abs(k2), 1e-9) if max(abs(k1), abs(k2)) > 1e-9 else 0.0)
        if not angs:
            continue
        mx = max(angs, key=abs)
        if abs(mx) > tangent_tol_deg:
            cont = "G0"
        elif dk and max(dk) <= curvature_tol:
            cont = "G2"
        else:
            cont = "G1"
        rows.append({"faces": [face_names.get(k.Key(f)) if face_names else None for f in fs], "continuity": cont,
                     "max_angle": float(mx), "min_angle": float(min(angs, key=abs)), "length": k.length_of(e),
                     "curvature_mismatch": float(max(dk)) if dk else None, "mid": k.edge_mid(e).tolist(),
                     "points": k.edge_points(e, 9).tolist()})
    count = {c: sum(1 for r in rows if r["continuity"] == c) for c in ("G0", "G1", "G2", "boundary")}
    return {"edges": rows, "count": count}


def _inside_dir(face, edge, t, guess):
    """`guess` or its opposite, whichever points from the edge into the face."""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    c = BRepAdaptor_Curve(edge)
    p = k.arr(c.Value(t))
    g = k.unit(guess)
    lo, hi = k.bbox(face)
    h = max(float(np.linalg.norm(hi - lo)) * 1e-3, 1e-5)
    for s in (1.0, -1.0):
        cl = BRepClass_FaceClassifier(face, k.pnt(p + g * s * h), h * 0.5)
        if cl.State() == TopAbs_IN:
            return g * s
    return g
