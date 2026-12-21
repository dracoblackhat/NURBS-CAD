"""Associative 2D engineering drawings.

A ``Drawing`` stores view definitions and annotations that *reference* the model (named faces / edges, 3D points,
holes, assembly instances).  ``update()`` re-projects the current model, so views, dimension values, hole tables and
the BOM follow every model change.  Sheet units are millimetres with the origin at the lower-left corner.
"""
from __future__ import annotations

import datetime
import json
import math
import os

import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Cylinder

from part_studio import kernel as k

from . import canvas as cvs
from .canvas import Canvas
from .project import Frame, clip_to_circle, cut_by_plane, face_loops, find_holes, hatch, hidden_line

SHEETS = {"A0": (1189, 841), "A1": (841, 594), "A2": (594, 420), "A3": (420, 297), "A4": (297, 210),
          "ANSI_A": (279.4, 215.9), "ANSI_B": (431.8, 279.4), "ANSI_C": (558.8, 431.8), "ANSI_D": (863.6, 558.8),
          "ANSI_E": (1117.6, 863.6)}
PROJECTED = {"right": (1, 0), "left": (-1, 0), "up": (0, 1), "down": (0, -1), "top": (0, 1), "bottom": (0, -1)}


class DrawingError(ValueError):
    pass


def _fmt(v, precision=2) -> str:
    s = f"{v:.{precision}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def scale_text(s: float) -> str:
    if s >= 1:
        return f"{_fmt(s, 3)}:1"
    return f"1:{_fmt(1 / s, 3)}"


class _Model:
    """Uniform access to a Part Studio, a regeneration result, an assembly or a bare shape."""

    def __init__(self, source, bodies=None, configuration=None):
        self.source, self.bodies, self.configuration = source, bodies, configuration
        self.result = None
        self.shapes = {}
        self.refresh()

    def refresh(self):
        s = self.source
        self.result = None
        if hasattr(s, "regenerate"):                               # PartStudio
            self.kind = "partstudio"
            self.result = s.regenerate(self.configuration)
            if not self.result.ok:
                raise DrawingError(f"the Part Studio does not regenerate: {self.result.errors()}")
        elif hasattr(s, "state") and hasattr(s, "bodies"):         # Result
            self.kind, self.result = "partstudio", s
        elif hasattr(s, "world_shape"):                            # Assembly
            self.kind = "assembly"
            ids = self.bodies or [i["id"] for i in s._active()]
            self.shapes = {i: s.world_shape(i) for i in ids}
            return
        elif hasattr(s, "ShapeType"):
            self.kind, self.shapes = "shape", {"body": s}
            return
        else:
            raise DrawingError("a drawing needs a PartStudio, a regeneration Result, an Assembly or a shape")
        ids = self.bodies or [b for b in self.result.bodies if k.solids(self.result.shape(b))] or self.result.bodies
        self.shapes = {b: self.result.shape(b) for b in ids}

    def shape(self, bodies=None):
        ids = bodies or list(self.shapes)
        missing = [b for b in ids if b not in self.shapes]
        if missing:
            raise DrawingError(f"the model has no body / instance {missing}")
        return self.shapes[ids[0]] if len(ids) == 1 else k.compound([self.shapes[b] for b in ids])

    def bom(self) -> list:
        if self.kind == "assembly":
            return [dict(r) for r in self.source.bom()]
        return [{"item": b, "quantity": 1, "instances": [b]} for b in self.shapes]

    def select(self, sel, kind):
        if self.result is None:
            raise DrawingError("named faces and edges can only be referenced when the drawing shows a Part Studio; "
                               "use a 3D point [x, y, z] instead")
        return self.result.select(sel, kind)


class Drawing:
    def __init__(self, source, name="Drawing 1", size="A3", scale=1.0, projection="third", title: dict | None = None,
                 bodies=None, configuration=None, text_height=3.5):
        if isinstance(size, str):
            if size.upper() not in SHEETS:
                raise DrawingError(f"unknown sheet size '{size}' (use one of {sorted(SHEETS)} or (width, height))")
            self.size_name, size = size.upper(), SHEETS[size.upper()]
        else:
            self.size_name = "custom"
        if projection not in ("third", "first"):
            raise DrawingError("projection must be 'third' or 'first'")
        self.name, self.width, self.height = name, float(size[0]), float(size[1])
        self.scale, self.projection, self.h = float(scale), projection, float(text_height)
        self.title = {"title": name, **(title or {})}
        self.views, self.annotations = [], []
        self.model = _Model(source, bodies, configuration)
        self._geo, self.problems, self.measured, self.tables = {}, [], {}, {}
        self._n = 0

    # ------------------------------------------------------------------------------------------------
    # views
    # ------------------------------------------------------------------------------------------------
    def _id(self, prefix):
        self._n += 1
        return f"{prefix}{self._n}"

    def _view(self, vid) -> dict:
        for v in self.views:
            if v["id"] == vid:
                return v
        raise DrawingError(f"no view '{vid}'")

    def _next_label(self):
        used = {v.get("label") for v in self.views}
        return next(c for c in "ABCDEFGHJKLMNPRSTUVWXYZ" if c not in used)

    def view(self, orientation="front", at=None, scale=None, hidden=None, tangent=False, bodies=None, id=None,
             centermarks=True, label=None) -> str:
        """Base view.  ``orientation``: front/back/top/bottom/left/right/iso/dimetric/trimetric or {"n", "x"}."""
        try:
            frame = Frame.named(orientation)
        except ValueError as e:
            raise DrawingError(str(e)) from e
        pictorial = isinstance(orientation, str) and orientation in ("iso", "isometric", "iso_back", "dimetric", "trimetric")
        v = {"id": id or self._id("view"), "kind": "base", "frame": frame, "orientation": orientation if isinstance(orientation, str) else "custom",
             "at": list(at) if at is not None else [self.width / 2, self.height / 2], "scale": scale,
             "hidden": (not pictorial) if hidden is None else bool(hidden), "tangent": bool(tangent), "bodies": bodies,
             "rotation": 0.0, "centermarks": centermarks and not pictorial, "label": label}
        return self._add_view(v)

    def project(self, parent, direction="right", at=None, gap=25.0, id=None, **kw) -> str:
        """Projected view, aligned with its parent (third- or first-angle according to the sheet)."""
        if direction not in PROJECTED:
            raise DrawingError(f"direction must be one of {sorted(PROJECTED)}")
        p = self._view(parent)
        d = np.array(PROJECTED[direction], float)
        f = p["frame"]
        look = d if self.projection == "third" else -d           # side the viewer stands on
        if d[0]:
            frame = Frame(look[0] * f.x, -look[0] * f.n)
        else:
            frame = Frame(look[1] * f.y, f.x)
        v = {"id": id or self._id("view"), "kind": "projected", "frame": frame, "parent": parent, "direction": direction,
             "at": list(at) if at is not None else None, "gap": gap, "scale": kw.get("scale", p["scale"]),
             "hidden": kw.get("hidden", p["hidden"]), "tangent": kw.get("tangent", p["tangent"]), "bodies": p["bodies"],
             "rotation": p["rotation"], "centermarks": kw.get("centermarks", True), "label": None}
        return self._add_view(v)

    def section(self, parent, line="vertical", through=None, at=None, label=None, flip=False, gap=30.0, scale=None,
                hidden=False, id=None, hatch_spacing=2.5) -> str:
        """Section view.  ``line``: "horizontal", "vertical" or (a, b) references in the parent view; ``through`` is a
        reference the cutting line passes through (default: the middle of the model)."""
        p = self._view(parent)
        v = {"id": id or self._id("view"), "kind": "section", "parent": parent, "line": line, "through": through,
             "flip": bool(flip), "at": list(at) if at is not None else None, "gap": gap, "label": label or self._next_label(),
             "scale": scale if scale is not None else p["scale"], "hidden": hidden, "tangent": False, "bodies": p["bodies"],
             "centermarks": True, "hatch_spacing": hatch_spacing, "frame": None, "rotation": 0.0}
        return self._add_view(v)

    def detail(self, parent, center, radius, scale=None, at=None, label=None, id=None) -> str:
        """Enlarged circular detail of ``parent`` around ``center`` (a reference); ``radius`` in model units."""
        p = self._view(parent)
        v = {"id": id or self._id("view"), "kind": "detail", "parent": parent, "center": center, "radius": float(radius),
             "scale": scale if scale is not None else (p["scale"] or self.scale) * 2, "label": label or self._next_label(),
             "at": list(at) if at is not None else None, "hidden": p["hidden"], "tangent": p["tangent"], "bodies": p["bodies"],
             "centermarks": False, "frame": None, "rotation": 0.0}
        return self._add_view(v)

    def _add_view(self, v):
        if any(o["id"] == v["id"] for o in self.views):
            raise DrawingError(f"view id '{v['id']}' is already used")
        self.views.append(v)
        try:
            self._build(v)
        except Exception:
            self.views.pop()
            raise
        return v["id"]

    def move_view(self, vid, at):
        self._view(vid)["at"] = list(at)
        self.update(reproject=False)

    def remove(self, item_id):
        if any(v.get("parent") == item_id for v in self.views):
            raise DrawingError(f"view '{item_id}' has dependent views; remove those first")
        n = len(self.views) + len(self.annotations)
        self.views = [v for v in self.views if v["id"] != item_id]
        self.annotations = [a for a in self.annotations if a["id"] != item_id and a.get("view") != item_id]
        self._geo.pop(item_id, None)
        if len(self.views) + len(self.annotations) == n:
            raise DrawingError(f"nothing with id '{item_id}'")

    def view_scale(self, vid) -> float:
        return float(self._view(vid)["scale"] or self.scale)

    # -- geometry of one view ---------------------------------------------------------------------------
    def _build(self, v):
        kind = v["kind"]
        geo = {"hatch": [], "cut": None}
        if kind == "detail":
            p, pg = self._view(v["parent"]), self._geo[v["parent"]]
            c = self._uv(v["parent"], v["center"])
            v["frame"], v["rotation"] = p["frame"], p["rotation"]
            edges = []
            for e in pg["edges"] + [{"style": "hatch", "pts": s, "circle": None, "closed": False} for s in pg["hatch"]]:
                parts = clip_to_circle(e["pts"], c, v["radius"])
                for part in parts:
                    whole = len(parts) == 1 and len(part) == len(e["pts"])
                    edges.append({"style": e["style"], "pts": part, "circle": e["circle"], "closed": bool(e["closed"] and whole)})
            geo.update(edges=[e for e in edges if e["style"] != "hatch"], hatch=[e["pts"] for e in edges if e["style"] == "hatch"],
                       anchor=np.asarray(c, float), shape=pg["shape"], centre3d=pg["centre3d"])
            geo["bbox"] = (np.asarray(c) - v["radius"], np.asarray(c) + v["radius"])
        else:
            shape = self.model.shape(v["bodies"])
            lo, hi = k.bbox(shape)
            centre3d = (lo + hi) / 2
            if kind == "section":
                p = self._view(v["parent"])
                pf = p["frame"]
                line = v["line"]
                through = self._uv(v["parent"], v["through"]) if v["through"] is not None else pf.project(centre3d)
                if isinstance(line, str):
                    if line not in ("horizontal", "vertical"):
                        raise DrawingError("section line must be 'horizontal', 'vertical' or two references")
                    d = np.array([1.0, 0.0]) if line == "horizontal" else np.array([0.0, -1.0])
                    a = np.asarray(through, float)
                else:
                    a, b = (np.asarray(self._uv(v["parent"], r), float) for r in line)
                    if np.linalg.norm(b - a) < 1e-9:
                        raise DrawingError("the two points of the section line coincide")
                    d = (b - a) / np.linalg.norm(b - a)
                if v["flip"]:
                    d = -d
                pdir = np.array([-d[1], d[0]])
                D3, P3 = d[0] * pf.x + d[1] * pf.y, pdir[0] * pf.x + pdir[1] * pf.y
                v["frame"] = Frame(P3, D3)
                v["rotation"] = p["rotation"] + math.atan2(d[1], d[0])
                origin = pf.lift(a, pf.depth(centre3d))
                cut, sections = cut_by_plane(shape, origin, P3)
                if not k.faces(cut):
                    raise DrawingError("the section line does not leave any material to show")
                defl = float(np.linalg.norm(hi - lo)) * 2e-4
                sc = float(v["scale"] or self.scale)
                for i, faces in enumerate(sections):
                    ang = (45.0, 135.0, 30.0, 120.0, 60.0, 150.0)[i % 6]
                    for f in faces:
                        geo["hatch"] += hatch(face_loops(f, v["frame"], defl), v["hatch_spacing"] / sc, ang)
                geo["cut"] = {"a": a, "d": d, "p": pdir}
                geo["section_area"] = float(sum(k.area(f) for fs in sections for f in fs))
                shape_shown = cut
            else:
                shape_shown = shape
            f = v["frame"]
            geo.update(edges=hidden_line(shape_shown, f, v["hidden"], v["tangent"]), anchor=f.project(centre3d),
                       shape=shape_shown, centre3d=centre3d)
            pts = np.vstack([e["pts"] for e in geo["edges"]]) if geo["edges"] else np.zeros((1, 2))
            geo["bbox"] = (pts.min(0), pts.max(0))
        self._geo[v["id"]] = geo
        if v["at"] is None:
            v["at"] = self._default_position(v)
        elif kind == "projected":                                 # keep the alignment with the parent
            p = self._view(v["parent"])
            d = np.array(PROJECTED[v["direction"]], float)
            rot = self._rot(p["rotation"])
            along = rot @ d
            rel = np.asarray(v["at"], float) - p["at"]
            v["at"] = list(np.asarray(p["at"], float) + along * (rel @ along))

    @staticmethod
    def _rot(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def _extent(self, vid, direction) -> float:
        """Sheet distance from the view anchor to its outline along a sheet direction."""
        lo, hi = self.sheet_bbox(vid)
        v = self._view(vid)
        corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) - v["at"]
        return float((corners @ direction).max())

    def _default_position(self, v):
        if v["kind"] == "base":
            return [self.width / 2, self.height / 2]
        p = self._view(v["parent"])
        if v["kind"] == "projected":
            d = self._rot(p["rotation"]) @ np.array(PROJECTED[v["direction"]], float)
        elif v["kind"] == "section":
            d = self._rot(p["rotation"]) @ self._geo[v["id"]]["cut"]["p"]
        else:
            d = np.array([1.0, 0.0])
        v["at"] = [0.0, 0.0]
        own = self._extent(v["id"], -d)
        return list(np.asarray(p["at"], float) + d * (self._extent(p["id"], d) + v.get("gap", 30.0) + own))

    def to_sheet(self, vid, uv) -> np.ndarray:
        v, g = self._view(vid), self._geo[vid]
        uv = np.asarray(uv, float)
        return np.asarray(v["at"], float) + self.view_scale(vid) * (uv - g["anchor"]) @ self._rot(v["rotation"]).T

    def to_view(self, vid, xy) -> np.ndarray:
        v, g = self._view(vid), self._geo[vid]
        return (np.asarray(xy, float) - v["at"]) @ self._rot(v["rotation"]) / self.view_scale(vid) + g["anchor"]

    def sheet_bbox(self, vid) -> tuple:
        lo, hi = self._geo[vid]["bbox"]
        c = self.to_sheet(vid, np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]))
        return c.min(0), c.max(0)

    def view_edges(self, vid) -> list:
        return self._geo[vid]["edges"]

    def holes(self, vid) -> list:
        g, v = self._geo[vid], self._view(vid)
        if "holes" not in g:
            g["holes"] = find_holes(self.model.shape(v["bodies"]), v["frame"])
        return g["holes"]

    def update(self, reproject=True):
        """Re-read the model and rebuild every view, dimension value and table."""
        if reproject:
            self.model.refresh()
            self._geo = {}
            for v in self.views:
                self._build(v)
        self.render()
        return self

    # ------------------------------------------------------------------------------------------------
    # references
    # ------------------------------------------------------------------------------------------------
    def _uv(self, vid, ref) -> np.ndarray:
        """View coordinates of a reference."""
        v = self._view(vid)
        f = v["frame"]
        if isinstance(ref, dict):
            if "view" in ref:
                return np.asarray(ref["view"], float)
            if "sheet" in ref:
                return self.to_view(vid, ref["sheet"])
            if "point" in ref:
                return f.project(ref["point"])
            if "hole" in ref:
                hs = self.holes(vid)
                if not 0 <= int(ref["hole"]) < len(hs):
                    raise DrawingError(f"view '{vid}' has {len(hs)} holes; no hole {ref['hole']}")
                return np.asarray(hs[int(ref["hole"])]["at"], float)
            if "instance" in ref or "body" in ref and len(ref) == 1:
                key = ref.get("instance", ref.get("body"))
                if key not in self.model.shapes:
                    raise DrawingError(f"the model has no body / instance '{key}'")
                return f.project(k.center(self.model.shapes[key]))
            if "face" in ref:
                faces = self.model.select(ref["face"], "face")
                if not faces:
                    raise DrawingError(f"face reference {ref['face']!r} no longer matches anything")
                face = faces[0]
                if BRepAdaptor_Surface(face).GetType() == GeomAbs_Cylinder:
                    loc, axis, _ = k.face_axis(face)
                    if abs(abs(axis @ f.n) - 1) < 1e-6:
                        return f.project(loc)
                return f.project(k.center(face))
            if "edge" in ref:
                edges = self.model.select(ref["edge"], "edge")
                if not edges:
                    raise DrawingError(f"edge reference {ref['edge']!r} no longer matches anything")
                e, where = edges[0], ref.get("at", "mid")
                c = BRepAdaptor_Curve(e)
                if where == "center" or (where == "mid" and c.GetType() == GeomAbs_Circle and c.IsClosed()):
                    if c.GetType() != GeomAbs_Circle:
                        raise DrawingError("only circular edges have a centre")
                    return f.project(k.arr(c.Circle().Location()))
                if where == "mid":
                    return f.project(k.edge_mid(e))
                ends = k.edge_points(e, 2)
                return f.project(ends[0] if where == "start" else ends[-1])
            raise DrawingError(f"cannot understand the reference {ref!r}")
        a = np.asarray(ref, float)
        if a.shape == (3,):
            return f.project(a)
        if a.shape == (2,):
            return a
        raise DrawingError(f"cannot understand the reference {ref!r}")

    def _circle(self, vid, ref) -> tuple:
        """(centre uv, radius) of a circular reference."""
        v = self._view(vid)
        f = v["frame"]
        if isinstance(ref, dict) and "face" in ref:
            faces = self.model.select(ref["face"], "face")
            if not faces:
                raise DrawingError(f"face reference {ref['face']!r} no longer matches anything")
            loc, axis, r = k.face_axis(faces[0])
            return f.project(loc), float(r)
        if isinstance(ref, dict) and "edge" in ref:
            edges = self.model.select(ref["edge"], "edge")
            c = BRepAdaptor_Curve(edges[0]) if edges else None
            if c is None or c.GetType() != GeomAbs_Circle:
                raise DrawingError(f"edge reference {ref.get('edge')!r} is not a circular edge")
            return f.project(k.arr(c.Circle().Location())), float(c.Circle().Radius())
        if isinstance(ref, dict) and "hole" in ref:
            h = self.holes(vid)[int(ref["hole"])]
            return np.asarray(h["at"], float), h["steps"][int(ref.get("step", -1))]["diameter"] / 2
        p = self._uv(vid, ref)
        best = None
        for e in self._geo[vid]["edges"]:
            if e["circle"]:
                cx, cy, r = e["circle"]
                d = math.hypot(p[0] - cx, p[1] - cy)
                score = min(d, abs(d - r))
                if best is None or score < best[0]:
                    best = (score, np.array([cx, cy]), r)
        if best is None:
            raise DrawingError(f"view '{vid}' shows no circle or arc near {ref!r}")
        return best[1], float(best[2])

    # ------------------------------------------------------------------------------------------------
    # annotations
    # ------------------------------------------------------------------------------------------------
    def _annotate(self, kind, view, **data) -> str:
        if view is not None:
            self._view(view)
        a = {"id": data.pop("id", None) or self._id(kind[:3]), "kind": kind, "view": view, **data}
        self.annotations.append(a)
        try:
            self.render(strict=True)
        except Exception:
            self.annotations.pop()
            self.render()
            raise
        return a["id"]

    def dimension(self, view, a, b, kind="aligned", offset=12.0, tolerance=None, prefix="", suffix="", precision=2,
                  text=None, id=None) -> str:
        """Linear dimension between two references.  ``kind``: horizontal, vertical or aligned.  ``offset`` is the
        distance of the dimension line from the view outline (positive: above / right, negative: below / left).
        ``tolerance``: "±0.1", ("+0.2", "-0.1") limits, or a fit class such as "H7"."""
        if kind not in ("horizontal", "vertical", "aligned"):
            raise DrawingError("dimension kind must be horizontal, vertical or aligned")
        return self._annotate("dimension", view, a=a, b=b, type=kind, offset=offset, tolerance=tolerance, prefix=prefix,
                              suffix=suffix, precision=precision, text=text, id=id)

    def diameter(self, view, ref, angle=45.0, length=10.0, tolerance=None, prefix="", suffix="", precision=2, id=None) -> str:
        return self._annotate("diameter", view, ref=ref, angle=angle, length=length, tolerance=tolerance, prefix=prefix,
                              suffix=suffix, precision=precision, id=id)

    def radius(self, view, ref, angle=45.0, length=10.0, tolerance=None, prefix="", suffix="", precision=2, id=None) -> str:
        return self._annotate("radius", view, ref=ref, angle=angle, length=length, tolerance=tolerance, prefix=prefix,
                              suffix=suffix, precision=precision, id=id)

    def angle(self, view, vertex, a, b, radius=15.0, tolerance=None, precision=1, id=None) -> str:
        return self._annotate("angle", view, vertex=vertex, a=a, b=b, radius=radius, tolerance=tolerance,
                              precision=precision, id=id)

    def note(self, text, at, view=None, leader_to=None, height=None, id=None) -> str:
        return self._annotate("note", view, text=text, at=list(at), leader_to=leader_to, height=height, id=id)

    def gdt(self, view, at, characteristic, tolerance, datums=(), leader_to=None, id=None) -> str:
        """Feature control frame at sheet position ``at``.  ``tolerance`` is text such as "⌀0.1 (M)"; circled
        modifiers are written (M) (L) (P) (F) (T) (U)."""
        name = cvs.gdt_name(characteristic)
        datums = [str(d) for d in datums]
        if name in cvs.NO_DATUM and datums:
            raise DrawingError(f"{name} is a form tolerance and takes no datum reference")
        if name in cvs.NEEDS_DATUM and not datums:
            raise DrawingError(f"{name} needs at least one datum reference")
        return self._annotate("gdt", view, at=list(at), characteristic=name, tolerance=str(tolerance), datums=datums,
                              leader_to=leader_to, id=id)

    def datum(self, view, ref, letter, direction=(0, 1), id=None) -> str:
        """Datum feature symbol on the edge / surface at ``ref``; ``direction`` (sheet) points away from the material."""
        return self._annotate("datum", view, ref=ref, letter=str(letter), direction=list(direction), id=id)

    def surface_finish(self, view, ref, ra=3.2, kind="machined", direction=(0, 1), process=None, lay=None, id=None) -> str:
        """Surface texture symbol; ``ra`` in micrometres (or any text such as "Rz 6.3")."""
        if kind not in ("any", "machined", "no_removal"):
            raise DrawingError("surface finish kind must be 'any', 'machined' or 'no_removal'")
        return self._annotate("finish", view, ref=ref, ra=ra, type=kind, direction=list(direction), process=process,
                              lay=lay, id=id)

    def hole_table(self, view, at, origin=None, anchor="top-left", precision=2, id=None) -> str:
        """Table of the round holes normal to ``view`` with X / Y from ``origin`` (default: lower-left of the view);
        each hole is tagged on the view."""
        return self._annotate("hole_table", view, at=list(at), origin=origin, anchor=anchor, precision=precision, id=id)

    def bom(self, at=None, anchor="bottom-right", properties: dict | None = None, id=None) -> str:
        """Bill of materials table read from the model (assembly instances grouped by part, or the bodies of a
        Part Studio).  ``properties`` = {item name: {"part_number", "description", "material"}}."""
        return self._annotate("bom", None, at=list(at) if at is not None else None, anchor=anchor,
                              properties=properties or {}, id=id)

    def balloons(self, view, items=None, radius=4.0, id=None) -> str:
        """Automatic BOM callouts: one balloon per BOM row, numbered as in the BOM table."""
        return self._annotate("balloons", view, items=items, radius=radius, id=id)

    # ------------------------------------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------------------------------------
    def _dim_text(self, a, value, unit=""):
        if a.get("text"):
            return str(a["text"])
        s = f"{a.get('prefix', '')}{_fmt(value, a.get('precision', 2))}{unit}"
        tol = a.get("tolerance")
        if isinstance(tol, (list, tuple)):
            s += f" {tol[0]}/{tol[1]}"
        elif tol:
            s += f" {tol}" if not str(tol).startswith("±") else str(tol)
        return s + (a.get("suffix") or "")

    def bom_rows(self, properties=None) -> list:
        rows = []
        for i, r in enumerate(self.model.bom(), 1):
            p = (properties or {}).get(r["item"], {})
            rows.append({"no": i, "item": r["item"], "part_number": p.get("part_number", ""), "quantity": r["quantity"],
                         "description": p.get("description", r["item"]), "material": p.get("material", ""),
                         "instances": list(r.get("instances", []))})
        return rows

    def hole_rows(self, view, origin=None, precision=2) -> list:
        hs = self.holes(view)
        lo, _ = self._geo[view]["bbox"]
        o = np.asarray(self._uv(view, origin), float) if origin is not None else np.asarray(lo, float)
        groups, rows = {}, []
        for i, h in enumerate(hs):
            main = min(h["steps"], key=lambda s: s["diameter"])
            desc = f"⌀{_fmt(main['diameter'], precision)} " + ("THRU" if h["through"] else f"x {_fmt(main['depth'], precision)} DEEP")
            for s in h["steps"]:
                if s is not main:
                    desc += f" / CBORE ⌀{_fmt(s['diameter'], precision)} x {_fmt(s['depth'], precision)}"
            if h["far_side"]:
                desc += " FAR SIDE"
            g = groups.setdefault(desc, [chr(ord("A") + len(groups)), 0])
            g[1] += 1
            rows.append({"tag": f"{g[0]}{g[1]}", "x": float(h["at"][0] - o[0]), "y": float(h["at"][1] - o[1]), "size": desc,
                         "index": i, "diameter": main["diameter"], "through": h["through"]})
        return rows

    def render(self, strict=False) -> Canvas:
        cv = Canvas(self.width, self.height)
        self.problems, self.measured, self.tables = [], {}, {}
        self._border(cv)
        for v in self.views:
            self._draw_view(cv, v)
        for a in self.annotations:
            try:
                getattr(self, "_draw_" + a["kind"])(cv, a)
            except Exception as e:  # a reference that no longer resolves must not take the sheet down
                if strict:
                    raise
                self.problems.append({"id": a["id"], "message": str(e)})
        self._canvas = cv
        return cv

    def _border(self, cv):
        m, h = 10.0, self.h
        cv.rect(m, m, self.width - 2 * m, self.height - 2 * m, "border")
        t = self.title
        w, rh = 170.0, 9.0
        x0, y0 = self.width - m - w, m
        cv.rect(x0, y0, w, rh * 4, "visible")
        for i in (1, 2, 3):
            cv.line((x0, y0 + rh * i), (x0 + w, y0 + rh * i), "thin")
        cells = [
            [("TITLE", t.get("title", self.name), 1.0)],
            [("DRAWING NO.", t.get("number", ""), 0.5), ("REV", t.get("revision", ""), 0.15), ("MATERIAL", t.get("material", ""), 0.35)],
            [("DRAWN", t.get("drawn_by", ""), 0.3), ("CHECKED", t.get("checked_by", ""), 0.3),
             ("DATE", t.get("date", datetime.date.today().isoformat()), 0.4)],
            [("SCALE", scale_text(self.scale), 0.2), ("SHEET", f"{self.size_name}  {t.get('sheet', '1/1')}", 0.25),
             ("PROJECTION", f"{self.projection.upper()} ANGLE", 0.3), ("UNITS", t.get("units", "mm"), 0.25)],
        ]
        for r, row in enumerate(cells):
            y = y0 + rh * (3 - r)
            x = x0
            for label, val, frac in row:
                if x > x0:
                    cv.line((x, y), (x, y + rh), "thin")
                cv.plain((x + 1.2, y + rh - 2.6), label, 1.6)
                cv.text((x + 1.5, y + 1.6), val, h if r == 0 else h * 0.8)
                x += w * frac
        if t.get("company"):
            cv.plain((x0, y0 + rh * 4 + 2), t["company"], h)
        if t.get("general_tolerance"):
            cv.plain((m + 3, m + 3), f"GENERAL TOLERANCE {t['general_tolerance']}", h * 0.8)

    def _draw_view(self, cv, v):
        vid, g, h = v["id"], self._geo[v["id"]], self.h
        sc = self.view_scale(vid)
        for e in g["edges"]:
            if e["circle"] and e["closed"] and len(e["pts"]) > 8:
                cx, cy, r = e["circle"]
                cv.circle(self.to_sheet(vid, (cx, cy)), r * sc, e["style"])
            else:
                cv.poly(self.to_sheet(vid, e["pts"]), e["style"])
        for s in g["hatch"]:
            cv.poly(self.to_sheet(vid, s), "hatch")
        if v["centermarks"]:
            seen = set()
            for e in g["edges"]:
                if e["circle"] and e["style"] == "visible" and e["closed"]:
                    cx, cy, r = e["circle"]
                    key = (round(cx, 4), round(cy, 4))
                    c = self.to_sheet(vid, (cx, cy))
                    ext = r * sc + 2.0
                    if key in seen:
                        continue
                    seen.add(key)
                    rot = self._rot(v["rotation"])
                    for d in (rot @ (1, 0), rot @ (0, 1)):
                        cv.line(c - d * ext, c + d * ext, "center")
        lo, hi = self.sheet_bbox(vid)
        below = ((lo[0] + hi[0]) / 2, lo[1] - h * 2.6)
        if v["kind"] == "section":
            p, cut = self._view(v["parent"]), g["cut"]
            plo, phi = self._geo[p["id"]]["bbox"]
            corners = np.array([[plo[0], plo[1]], [phi[0], plo[1]], [phi[0], phi[1]], [plo[0], phi[1]]])
            t = (corners - cut["a"]) @ cut["d"]
            ext = 6.0 / self.view_scale(p["id"])
            a = self.to_sheet(p["id"], cut["a"] + cut["d"] * (t.min() - ext))
            b = self.to_sheet(p["id"], cut["a"] + cut["d"] * (t.max() + ext))
            look = -(self._rot(p["rotation"]) @ cut["p"])                 # viewing direction on the sheet
            cv.line(a, b, "cut")
            for end in (a, b):
                cv.line(end, end - look * 9, "visible")
                cv.arrow(end, look, 4.0, "visible")
                cv.text(end - look * 12 - (0, h * 0.5), v["label"], h * 1.3, "middle")
            cv.text(below, f"SECTION {v['label']}-{v['label']}" + self._scale_note(v), h * 1.1, "middle")
        elif v["kind"] == "detail":
            p = self._view(v["parent"])
            c = self._uv(p["id"], v["center"])
            pc, pr = self.to_sheet(p["id"], c), v["radius"] * self.view_scale(p["id"])
            cv.circle(pc, pr, "thin")
            cv.text(pc + np.array([0.75, 0.75]) * (pr + h) - (0, h * 0.5), v["label"], h * 1.3, "middle")
            cv.circle(v["at"], v["radius"] * sc, "thin")
            cv.text(below, f"DETAIL {v['label']}" + self._scale_note(v, always=True), h * 1.1, "middle")
        elif v.get("label") or (v["scale"] and v["scale"] != self.scale):
            cv.text(below, (v.get("label") or "") + self._scale_note(v), h, "middle")

    def _scale_note(self, v, always=False):
        s = self.view_scale(v["id"])
        return f"  SCALE {scale_text(s)}" if always or abs(s - self.scale) > 1e-12 else ""

    # -- annotation drawing -------------------------------------------------------------------------
    def _draw_dimension(self, cv, a):
        vid, h = a["view"], self.h
        p1, p2 = self.to_sheet(vid, self._uv(vid, a["a"])), self.to_sheet(vid, self._uv(vid, a["b"]))
        if a["type"] == "horizontal":
            e = np.array([1.0, 0.0])
        elif a["type"] == "vertical":
            e = np.array([0.0, -1.0])                                   # positive offset = to the right
        else:
            if np.linalg.norm(p2 - p1) < 1e-9:
                raise DrawingError("the two dimension points coincide")
            e = (p2 - p1) / np.linalg.norm(p2 - p1)
            if e[0] < -1e-9 or (abs(e[0]) < 1e-9 and e[1] < 0):
                e, p1, p2 = -e, p2, p1
        if (p2 - p1) @ e < 0:
            p1, p2 = p2, p1
        n = np.array([-e[1], e[0]])
        value = float((p2 - p1) @ e / self.view_scale(vid))
        self.measured[a["id"]] = value
        off = float(a["offset"])
        lo, hi = self.sheet_bbox(vid)                                   # the dimension line sits outside the view outline
        outline = [c @ n for c in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
        base = max(outline + [p1 @ n, p2 @ n]) if off >= 0 else min(outline + [p1 @ n, p2 @ n])
        level = base + off
        q1, q2 = p1 + n * (level - p1 @ n), p2 + n * (level - p2 @ n)
        sgn = 1.0 if off >= 0 else -1.0
        for p, q in ((p1, q1), (p2, q2)):
            if np.linalg.norm(q - p) > 1.0:
                cv.line(p + n * sgn * 1.0, q + n * sgn * 1.5, "thin")
        txt = self._dim_text(a, value)
        span, tw = np.linalg.norm(q2 - q1), cvs.text_width(txt, h)
        ang = math.degrees(math.atan2(e[1], e[0]))
        te = e
        if ang <= -90 + 1e-9 or ang > 90 + 1e-9:                         # keep the text readable from below / the right
            ang, te = ang + 180 if ang < 0 else ang - 180, -e
        tn = np.array([-te[1], te[0]])
        if span > tw + 8:
            cv.line(q1, q2, "thin")
            cv.arrow(q1, -e); cv.arrow(q2, e)
            cv.text((q1 + q2) / 2 + tn * 1.0, txt, h, "middle", ang)
        else:                                                           # arrows outside, text beside
            cv.line(q1 - e * 6, q2 + e * 6, "thin")
            cv.arrow(q1, e); cv.arrow(q2, -e)
            end = q2 + e * 7 if te is e else q1 - e * 7
            cv.text(end + tn * 1.0, txt, h, "start", ang)

    def _draw_diameter(self, cv, a, radial=False):
        vid, h = a["view"], self.h
        c, r = self._circle(vid, a["ref"])
        self.measured[a["id"]] = r if radial else 2 * r
        v = self._view(vid)
        C, R = self.to_sheet(vid, c), r * self.view_scale(vid)
        d = self._rot(v["rotation"]) @ np.array([math.cos(math.radians(a["angle"])), math.sin(math.radians(a["angle"]))])
        tip, elbow = C + d * R, C + d * (R + a["length"])
        txt = self._dim_text({**a, "prefix": (a.get("prefix") or "") + ("R" if radial else "⌀")}, r if radial else 2 * r)
        side = 1.0 if d[0] >= 0 else -1.0
        cv.line(elbow, tip, "thin")
        cv.arrow(tip, -d)
        if not radial:
            cv.line(tip, C - d * R, "thin")
            cv.arrow(C - d * R, -d)
        cv.line(elbow, elbow + (side * 3, 0), "thin")
        cv.text(elbow + (side * 4, -h * 0.5), txt, h, "start" if side > 0 else "end")

    def _draw_radius(self, cv, a):
        self._draw_diameter(cv, a, radial=True)

    def _draw_angle(self, cv, a):
        vid, h = a["view"], self.h
        V = self.to_sheet(vid, self._uv(vid, a["vertex"]))
        A, B = self.to_sheet(vid, self._uv(vid, a["a"])), self.to_sheet(vid, self._uv(vid, a["b"]))
        if min(np.linalg.norm(A - V), np.linalg.norm(B - V)) < 1e-9:
            raise DrawingError("an angle leg has zero length")
        a0, a1 = math.atan2(*(A - V)[::-1]), math.atan2(*(B - V)[::-1])
        sweep = (a1 - a0) % (2 * math.pi)
        if sweep > math.pi:
            a0, sweep = a1, 2 * math.pi - sweep
        self.measured[a["id"]] = math.degrees(sweep)
        R = float(a["radius"])
        ts = np.linspace(a0, a0 + sweep, max(8, int(sweep * 20)))
        arc = V + R * np.stack([np.cos(ts), np.sin(ts)], 1)
        cv.poly(arc, "thin")
        for p in (A, B):
            u = (p - V) / np.linalg.norm(p - V)
            if np.linalg.norm(p - V) < R + 2:
                cv.line(p + u, V + u * (R + 2), "thin")
        cv.arrow(arc[0], arc[0] - arc[1]); cv.arrow(arc[-1], arc[-1] - arc[-2])
        mid = a0 + sweep / 2
        txt = self._dim_text(a, math.degrees(sweep), "°")
        cv.text(V + (R + h * 0.6) * np.array([math.cos(mid), math.sin(mid)]) - (0, h * 0.5), txt, h,
                "start" if math.cos(mid) >= 0 else "end")

    def _draw_note(self, cv, a):
        h = a.get("height") or self.h
        lines = str(a["text"]).split("\n")
        x, y = a["at"]
        for i, line in enumerate(lines):
            cv.text((x, y - i * h * 1.7), line, h)
        if a.get("leader_to") is not None:
            if a["view"] is None:
                raise DrawingError("a note with a leader needs a view")
            tip = self.to_sheet(a["view"], self._uv(a["view"], a["leader_to"]))
            w = max(cvs.text_width(l, h) for l in lines)
            start = np.array([x - 1.5, y + h * 0.4]) if tip[0] < x + w / 2 else np.array([x + w + 1.5, y + h * 0.4])
            elbow = start + ((-4, 0) if tip[0] < x + w / 2 else (4, 0))
            cv.line(start, elbow, "thin")
            cv.leader(elbow, tip)

    def _draw_gdt(self, cv, a):
        x, y = a["at"]
        w, H = cvs.draw_feature_control_frame(cv, x, y, a["characteristic"], a["tolerance"], a["datums"], self.h)
        if a.get("leader_to") is not None:
            tip = self.to_sheet(a["view"], self._uv(a["view"], a["leader_to"]))
            left = tip[0] < x + w / 2
            start = np.array([x if left else x + w, y + H / 2])
            elbow = start + ((-5, 0) if left else (5, 0))
            cv.line(start, elbow, "thin")
            cv.leader(elbow, tip)

    def _draw_datum(self, cv, a):
        cvs.draw_datum_feature(cv, self.to_sheet(a["view"], self._uv(a["view"], a["ref"])), a["direction"], a["letter"], self.h)

    def _draw_finish(self, cv, a):
        cvs.draw_surface_finish(cv, self.to_sheet(a["view"], self._uv(a["view"], a["ref"])), a["direction"], a["ra"],
                                a["type"], self.h, a.get("process"), a.get("lay"))

    def _draw_hole_table(self, cv, a):
        vid, h = a["view"], self.h
        rows = self.hole_rows(vid, a.get("origin"), a.get("precision", 2))
        self.tables[a["id"]] = rows
        sc, hs = self.view_scale(vid), self.holes(vid)
        for r in rows:
            c = self.to_sheet(vid, hs[r["index"]]["at"])
            rad = max(s["diameter"] for s in hs[r["index"]]["steps"]) / 2 * sc
            cv.text(c + np.array([0.71, 0.71]) * (rad + 1.2), r["tag"], h * 0.8)
        lo, _ = self._geo[vid]["bbox"]
        o = self.to_sheet(vid, self._uv(vid, a["origin"]) if a.get("origin") is not None else lo)
        rot = self._rot(self._view(vid)["rotation"])
        for d, name in ((rot @ (1, 0), "X"), (rot @ (0, 1), "Y")):
            cv.line(o, o + d * 8, "thin")
            cv.arrow(o + d * 8, d, 2.5)
            cv.text(o + d * 10 - (h * 0.3, h * 0.4), name, h * 0.8)
        p = a.get("precision", 2)
        cv.table(a["at"][0], a["at"][1], [("TAG", 12), ("X", 18), ("Y", 18), ("SIZE", 40)],
                 [(r["tag"], _fmt(r["x"], p), _fmt(r["y"], p), r["size"]) for r in rows], h * 0.85, "HOLE TABLE", a["anchor"])

    def _draw_bom(self, cv, a):
        rows = self.bom_rows(a.get("properties"))
        self.tables[a["id"]] = rows
        at = a["at"] or [self.width - 10.0, 10.0 + 36.0 + 4.0]
        cols = [("ITEM", 12), ("PART NUMBER", 30), ("DESCRIPTION", 50), ("MATERIAL", 24), ("QTY", 12)]
        cv.table(at[0], at[1], cols, [(r["no"], r["part_number"], r["description"], r["material"], r["quantity"]) for r in rows],
                 self.h * 0.85, "BILL OF MATERIALS", a["anchor"])

    def _draw_balloons(self, cv, a):
        vid, h, R = a["view"], self.h, float(a["radius"])
        v = self._view(vid)
        lo, hi = self.sheet_bbox(vid)
        centre = (lo + hi) / 2
        half = (hi - lo) / 2 + 12.0
        placed, out = [], []
        for row in self.bom_rows():
            if a.get("items") and row["no"] not in a["items"] and row["item"] not in a["items"]:
                continue
            shown = [i for i in row["instances"] if i in self.model.shapes and (not v["bodies"] or i in v["bodies"])]
            if not shown:
                continue
            tip = self.to_sheet(vid, v["frame"].project(k.center(self.model.shapes[shown[0]])))
            d = tip - centre
            ang = math.atan2(d[1], d[0]) if np.linalg.norm(d) > 1e-6 else math.radians(40 + 50 * len(placed))
            for _ in range(40):
                u = np.array([math.cos(ang), math.sin(ang)])
                t = min(half[0] / abs(u[0]) if abs(u[0]) > 1e-9 else 1e9, half[1] / abs(u[1]) if abs(u[1]) > 1e-9 else 1e9)
                pos = centre + u * t
                if all(np.linalg.norm(pos - q) > 2.6 * R for q in placed):
                    break
                ang += math.radians(14)
            placed.append(pos)
            u = (tip - pos) / (np.linalg.norm(tip - pos) or 1.0)
            cv.leader(pos + u * R, tip, dot=True)
            cv.circle(pos, R, "thin")
            cv.text(pos - (0, h * 0.5), row["no"], h, "middle")
            out.append({"no": row["no"], "item": row["item"], "instance": shown[0], "at": [float(pos[0]), float(pos[1])]})
        self.tables[a["id"]] = out

    # ------------------------------------------------------------------------------------------------
    # output
    # ------------------------------------------------------------------------------------------------
    def values(self) -> dict:
        """{dimension id: measured value} as of the last update."""
        self.render()
        return dict(self.measured)

    def to_svg(self) -> str:
        return self.render().to_svg()

    def to_pdf(self) -> bytes:
        return self.render().to_pdf()

    def save(self, path) -> str:
        """Write .svg, .pdf, .dxf (or .dwg through the ODA converter) or .json (the drawing definition)."""
        path = os.fspath(path)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".svg":
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.to_svg())
        elif ext == ".pdf":
            with open(path, "wb") as fh:
                fh.write(self.to_pdf())
        elif ext in (".dxf", ".dwg"):
            from part_studio import exchange
            ents, layers = self.render().dxf_entities()
            if ext == ".dxf":
                exchange.write_dxf(path, ents, layers)
            else:
                exchange.write_dwg(path, ents, layers)
        elif ext == ".json":
            with open(path, "w") as fh:
                json.dump(self.to_dict(), fh, indent=1)
        else:
            raise DrawingError("a drawing can be saved as .svg, .pdf, .dxf, .dwg or .json")
        return path

    def to_dict(self) -> dict:
        views = []
        for v in self.views:
            d = {key: val for key, val in v.items() if key != "frame"}
            d["frame"] = v["frame"].to_dict()
            views.append(d)
        return json.loads(json.dumps({
            "format": "nurbs-cad.drawing", "version": 1, "name": self.name, "size": [self.width, self.height],
            "size_name": self.size_name, "scale": self.scale, "projection": self.projection, "text_height": self.h,
            "title": self.title, "views": views, "annotations": self.annotations, "bodies": self.model.bodies,
            "configuration": self.model.configuration, "counter": self._n}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))

    @classmethod
    def from_dict(cls, d: dict, source) -> "Drawing":
        """Rebuild a saved drawing against ``source`` (the current model): every view and value is recomputed."""
        if d.get("format") != "nurbs-cad.drawing":
            raise DrawingError("not a drawing document")
        dw = cls(source, d["name"], tuple(d["size"]), d["scale"], d["projection"], d.get("title"), d.get("bodies"),
                 d.get("configuration"), d.get("text_height", 3.5))
        dw.size_name = d.get("size_name", "custom")
        for v in d["views"]:
            v = dict(v)
            v["frame"] = Frame.named(v["frame"])
            dw.views.append(v)
            dw._build(v)
        dw.annotations = [dict(a) for a in d["annotations"]]
        dw._n = d.get("counter", len(dw.views) + len(dw.annotations))
        dw.render()
        return dw

    @classmethod
    def load(cls, path, source) -> "Drawing":
        with open(path) as fh:
            return cls.from_dict(json.load(fh), source)
