"""Standard content: bolts, screws, nuts, washers and ball bearings generated from dimension
tables.  Each part comes with named mate connectors so it can be dropped into an assembly
with a single mate.  Threads are not modelled (nominal cylinders); dimensions are nominal
values of the named standards and should be checked against the standard for production use."""
from __future__ import annotations

import math

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from . import kernel as k

#        pitch  hex s  hex k  shcs dk  socket  nut m  washer d1, d2, h
METRIC = {
    "M3":  (0.5,  5.5,  2.0,  5.5,  2.5,  2.4,  3.2,  7.0,  0.5),
    "M4":  (0.7,  7.0,  2.8,  7.0,  3.0,  3.2,  4.3,  9.0,  0.8),
    "M5":  (0.8,  8.0,  3.5,  8.5,  4.0,  4.7,  5.3,  10.0, 1.0),
    "M6":  (1.0,  10.0, 4.0,  10.0, 5.0,  5.2,  6.4,  12.0, 1.6),
    "M8":  (1.25, 13.0, 5.3,  13.0, 6.0,  6.8,  8.4,  16.0, 1.6),
    "M10": (1.5,  16.0, 6.4,  16.0, 8.0,  8.4,  10.5, 20.0, 2.0),
    "M12": (1.75, 18.0, 7.5,  18.0, 10.0, 10.8, 13.0, 24.0, 2.5),
    "M16": (2.0,  24.0, 10.0, 24.0, 14.0, 14.8, 17.0, 30.0, 3.0),
    "M20": (2.5,  30.0, 12.5, 30.0, 17.0, 18.0, 21.0, 37.0, 3.0),
}
#             bore  OD   width
BEARINGS = {
    "625": (5, 16, 5), "626": (6, 19, 6), "608": (8, 22, 7),
    "6000": (10, 26, 8), "6001": (12, 28, 8), "6002": (15, 32, 9), "6003": (17, 35, 10),
    "6004": (20, 42, 12), "6005": (25, 47, 12), "6006": (30, 55, 13),
    "6200": (10, 30, 9), "6201": (12, 32, 10), "6202": (15, 35, 11), "6203": (17, 40, 12),
    "6204": (20, 47, 14), "6205": (25, 52, 15), "6206": (30, 62, 16),
}
KINDS = ("hex_bolt", "socket_head_cap_screw", "hex_nut", "washer", "ball_bearing")
STEEL = 7850.0


class StandardPartError(ValueError):
    pass


def _cyl(r, h, z0=0.0):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, z0), gp_Dir(0, 0, 1)), float(r), float(h)).Shape()


def _hex(s, h, z0=0.0):
    r = s / math.sqrt(3)                       # across corners / 2
    mp = BRepBuilderAPI_MakePolygon()
    for i in range(6):
        a = math.pi / 3 * i
        mp.Add(gp_Pnt(r * math.cos(a), r * math.sin(a), z0))
    mp.Close()
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(mp.Wire(), True).Face(), k.vec((0, 0, h))).Shape()


def _fuse(a, b):
    mk = BRepAlgoAPI_Fuse(a, b)
    out, _ = k.unify(mk.Shape())
    return k.solids(out)[0]


def _cut(a, b):
    return k.solids(BRepAlgoAPI_Cut(a, b).Shape())[0]


def _frame(origin=(0, 0, 0), z=(0, 0, 1), x=(1, 0, 0)):
    return {"origin": list(map(float, origin)), "z": list(map(float, z)), "x": list(map(float, x))}


def _size(size):
    s = str(size).upper()
    if s not in METRIC:
        raise StandardPartError(f"unknown thread size '{size}' (available: {', '.join(METRIC)})")
    return s, float(s[1:]), METRIC[s]


def make(spec: dict) -> dict:
    """spec -> {"shape", "designation", "connectors": {name: frame}, "density", "kind"}.

    hex_bolt / socket_head_cap_screw: size, length.   Axis +z points from under the head
    down the shank ("under_head" connector at the origin, "tip" at the end).
    Every connector's Z points out of the surface it sits on, like connectors picked from
    faces, so seating a part on a surface is a mate with flip=True.
    hex_nut / washer: size.   ball_bearing: designation (e.g. "6204").
    """
    kind = spec.get("kind")
    if kind in ("hex_bolt", "socket_head_cap_screw"):
        s, d, row = _size(spec.get("size"))
        L = float(spec.get("length", 0))
        if L <= 0:
            raise StandardPartError("a bolt needs a positive length")
        if kind == "hex_bolt":
            head = _hex(row[1], row[2], -row[2])
            name = f"Hex bolt ISO 4017 {s}x{L:g}"
            hh = row[2]
        else:
            head = _cut(_cyl(row[3] / 2, d, -d), _hex(row[4], d * 0.5, -d))
            name = f"Socket head cap screw ISO 4762 {s}x{L:g}"
            hh = d
        shape = _fuse(head, _cyl(d / 2, L))
        conns = {"under_head": _frame(), "tip": _frame((0, 0, L)), "head_top": _frame((0, 0, -hh), (0, 0, -1))}
        meta = {"thread": s, "diameter": d, "pitch": row[0], "length": L, "head_height": hh}
    elif kind == "hex_nut":
        s, d, row = _size(spec.get("size"))
        shape = _cut(_hex(row[1], row[5]), _cyl(d / 2, row[5] + 2, -1))
        name = f"Hex nut ISO 4032 {s}"
        conns = {"bottom": _frame(z=(0, 0, -1)), "top": _frame((0, 0, row[5])), "centre": _frame((0, 0, row[5] / 2))}
        meta = {"thread": s, "diameter": d, "pitch": row[0], "height": row[5], "across_flats": row[1]}
    elif kind == "washer":
        s, d, row = _size(spec.get("size"))
        shape = _cut(_cyl(row[7] / 2, row[8]), _cyl(row[6] / 2, row[8] + 2, -1))
        name = f"Plain washer ISO 7089 {s}"
        conns = {"bottom": _frame(z=(0, 0, -1)), "top": _frame((0, 0, row[8]))}
        meta = {"thread": s, "inner_diameter": row[6], "outer_diameter": row[7], "thickness": row[8]}
    elif kind == "ball_bearing":
        des = str(spec.get("designation"))
        if des not in BEARINGS:
            raise StandardPartError(f"unknown bearing '{des}' (available: {', '.join(BEARINGS)})")
        bore, od, w = BEARINGS[des]
        ring = (od - bore) / 2
        rb = 0.3 * ring                                    # ball radius
        pitch_r = (od + bore) / 4
        inner = _cut(_cyl(bore / 2 + 0.3 * ring, w), _cyl(bore / 2, w + 2, -1))
        outer = _cut(_cyl(od / 2, w), _cyl(od / 2 - 0.3 * ring, w + 2, -1))
        groove = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, w / 2), gp_Dir(0, 0, 1)), pitch_r, rb).Shape()
        inner, outer = _cut(inner, groove), _cut(outer, groove)
        n = max(5, int(math.pi * pitch_r / (1.3 * rb)))
        balls = [BRepPrimAPI_MakeSphere(gp_Pnt(pitch_r * math.cos(2 * math.pi * i / n),
                                               pitch_r * math.sin(2 * math.pi * i / n), w / 2), rb).Shape()
                 for i in range(n)]
        shape = k.compound([inner, outer] + balls)
        name = f"Deep groove ball bearing {des} ({bore}x{od}x{w})"
        conns = {"centre": _frame((0, 0, w / 2)), "face": _frame(z=(0, 0, -1)), "back": _frame((0, 0, w))}
        meta = {"bore": bore, "outer_diameter": od, "width": w, "balls": n}
    else:
        raise StandardPartError(f"unknown standard part kind '{kind}' (available: {', '.join(KINDS)})")
    return {"shape": shape, "designation": name, "connectors": conns, "density": STEEL, "kind": kind, "meta": meta}


def catalogue() -> dict:
    return {"hex_bolt": {"sizes": list(METRIC), "parameters": ["size", "length"]},
            "socket_head_cap_screw": {"sizes": list(METRIC), "parameters": ["size", "length"]},
            "hex_nut": {"sizes": list(METRIC), "parameters": ["size"]},
            "washer": {"sizes": list(METRIC), "parameters": ["size"]},
            "ball_bearing": {"designations": list(BEARINGS), "parameters": ["designation"]}}
