"""Display list for a sheet plus SVG, DXF and PDF writers and the standard drafting symbols."""
from __future__ import annotations

import math
import re

import numpy as np

# style -> (line width mm, dash pattern mm, DXF linetype, DXF colour)
STYLES = {
    "visible": (0.5, None, "CONTINUOUS", 7),
    "hidden": (0.25, (2.5, 1.2), "HIDDEN", 8),
    "thin": (0.18, None, "CONTINUOUS", 7),
    "hatch": (0.13, None, "CONTINUOUS", 8),
    "center": (0.18, (8, 1.5, 1.5, 1.5), "CENTER", 1),
    "cut": (0.5, (10, 1.5, 1.5, 1.5, 1.5, 1.5), "PHANTOM", 1),
    "border": (0.7, None, "CONTINUOUS", 7),
}
CHAR_W = 0.62          # average glyph width / text height


def text_width(s: str, h: float) -> float:
    w = 0.0
    for tok in _tokens(str(s)):
        w += h * 1.25 if tok[0] != "t" else len(tok[1]) * h * CHAR_W
    return w


def _tokens(s: str) -> list:
    """Split into plain text, the diameter sign and circled modifiers such as (M)."""
    out = []
    for part in re.split(r"(⌀|\([A-Z]\))", s):
        if not part:
            continue
        if part == "⌀":
            out.append(("dia", part))
        elif len(part) == 3 and part[0] == "(" and part[2] == ")":
            out.append(("mod", part[1]))
        else:
            out.append(("t", part))
    return out


class Canvas:
    def __init__(self, width, height):
        self.width, self.height = float(width), float(height)
        self.items = []

    # -- primitives ---------------------------------------------------------------------------------
    def line(self, a, b, style="thin"):
        self.items.append(("poly", np.array([a, b], float), style, False, False))

    def poly(self, pts, style="thin", closed=False, fill=False):
        pts = np.asarray(pts, float)
        if len(pts) >= 2:
            self.items.append(("poly", pts, style, closed, fill))

    def circle(self, c, r, style="thin", fill=False):
        self.items.append(("circle", (float(c[0]), float(c[1])), float(r), style, fill))

    def rect(self, x, y, w, h, style="thin"):
        self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], style, closed=True)

    def plain(self, p, s, h=3.5, anchor="start", angle=0.0):
        if s:
            self.items.append(("text", (float(p[0]), float(p[1])), str(s), float(h), anchor, float(angle)))

    def text(self, p, s, h=3.5, anchor="start", angle=0.0):
        """Text with drawn diameter signs and circled modifiers; ``p`` is the baseline point."""
        s = str(s)
        toks = _tokens(s)
        if all(t[0] == "t" for t in toks):
            return self.plain(p, s, h, anchor, angle)
        w = text_width(s, h)
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        x = {"start": 0.0, "middle": -w / 2, "end": -w}[anchor]
        at = lambda dx, dy: (p[0] + dx * ca - dy * sa, p[1] + dx * sa + dy * ca)
        for kind, val in toks:
            if kind == "t":
                self.plain(at(x, 0), val, h, "start", angle)
                x += len(val) * h * CHAR_W
            else:
                c = at(x + h * 0.6, h * 0.5)
                self.circle(c, h * 0.5 if kind == "dia" else h * 0.62, "thin")
                if kind == "dia":
                    self.line(at(x + h * 0.15, -h * 0.15), at(x + h * 1.05, h * 1.15), "thin")
                else:
                    self.plain(at(x + h * 0.6, h * 0.14), val, h * 0.72, "middle", angle)
                x += h * 1.25

    def arrow(self, tip, direction, size=3.0, style="thin"):
        """Filled arrowhead whose point is at ``tip`` and which points along ``direction``."""
        d = np.asarray(direction, float)
        n = np.linalg.norm(d)
        if n < 1e-12:
            return
        d = d / n
        p = np.array([-d[1], d[0]])
        tip = np.asarray(tip, float)
        self.poly([tip, tip - d * size + p * size * 0.17, tip - d * size - p * size * 0.17], style, closed=True, fill=True)

    def leader(self, start, tip, size=3.0, dot=False):
        start, tip = np.asarray(start, float), np.asarray(tip, float)
        self.line(start, tip, "thin")
        if dot:
            self.circle(tip, 0.6, "thin", fill=True)
        else:
            self.arrow(tip, tip - start, size)

    def table(self, x, y, columns, rows, h=3.0, title=None, anchor="top-left") -> tuple:
        """Grid with a header row.  ``columns`` = [(label, width)], width None = fit.  Returns (width, height)."""
        rh = h * 2.0
        widths = []
        for i, (label, w) in enumerate(columns):
            fit = max([text_width(label, h)] + [text_width(str(r[i]), h) for r in rows]) + h * 1.6
            widths.append(max(w or 0, fit))
        W, n = sum(widths), len(rows) + 1 + (1 if title else 0)
        H = n * rh
        if "right" in anchor:
            x -= W
        if "bottom" in anchor:
            y += H
        self.rect(x, y - H, W, H, "visible")
        yy = y
        if title:
            self.text((x + W / 2, yy - rh + h * 0.5), title, h, "middle")
            yy -= rh
            self.line((x, yy), (x + W, yy), "thin")
        lines = [[c[0] for c in columns]] + [list(r) for r in rows]
        for row in lines:
            xx = x
            for wcol, cell in zip(widths, row):
                self.text((xx + wcol / 2, yy - rh + h * 0.5), cell, h, "middle")
                xx += wcol
            yy -= rh
            if yy > y - H + 1e-9:
                self.line((x, yy), (x + W, yy), "visible" if row is lines[0] else "thin")
        xx = x
        for wcol in widths[:-1]:
            xx += wcol
            self.line((xx, y - (rh if title else 0)), (xx, y - H), "thin")
        return W, H

    # -- writers ------------------------------------------------------------------------------------
    def to_svg(self) -> str:
        H = self.height
        esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:g}mm" height="{H:g}mm" '
             f'viewBox="0 0 {self.width:g} {H:g}" font-family="Arial, Helvetica, sans-serif">',
             f'<rect width="{self.width:g}" height="{H:g}" fill="white"/>']
        for it in self.items:
            if it[0] == "text":
                _, (x, y), s, h, anchor, ang = it
                tr = f' transform="rotate({-ang:g} {x:.3f} {H - y:.3f})"' if ang else ""
                o.append(f'<text x="{x:.3f}" y="{H - y:.3f}" font-size="{h * 1.38:.3f}" text-anchor="{anchor}"{tr}>{esc(s)}</text>')
                continue
            style = it[2] if it[0] == "poly" else it[3]
            w, dash, _, _ = STYLES[style]
            fill = it[4]
            attr = f'stroke="black" stroke-width="{w:g}" fill="{"black" if fill else "none"}" stroke-linecap="round" stroke-linejoin="round"'
            if dash:
                attr += ' stroke-dasharray="' + " ".join(f"{d:g}" for d in dash) + '"'
            if it[0] == "circle":
                o.append(f'<circle cx="{it[1][0]:.3f}" cy="{H - it[1][1]:.3f}" r="{it[2]:.3f}" {attr}/>')
            else:
                pts = " ".join(f"{p[0]:.3f},{H - p[1]:.3f}" for p in it[1])
                o.append(f'<{"polygon" if it[3] else "polyline"} points="{pts}" {attr}/>')
        o.append("</svg>")
        return "\n".join(o)

    def dxf_entities(self) -> tuple:
        ents = []
        for it in self.items:
            if it[0] == "text":
                _, (x, y), s, h, anchor, ang = it
                ents.append({"type": "text", "layer": "TEXT", "x": x, "y": y, "text": s.replace("⌀", "%%c").replace("°", "%%d").replace("±", "%%p"),
                             "height": h, "angle": ang, "anchor": anchor})
            elif it[0] == "circle":
                ents.append({"type": "circle", "layer": it[3].upper(), "cx": it[1][0], "cy": it[1][1], "r": it[2]})
            else:
                ents.append({"type": "polyline", "layer": it[2].upper(), "points": [(float(p[0]), float(p[1])) for p in it[1]],
                             "closed": bool(it[3])})
        layers = {name.upper(): {"color": col, "linetype": lt} for name, (_, _, lt, col) in STYLES.items()}
        layers["TEXT"] = {"color": 7}
        return ents, layers

    def to_pdf(self) -> bytes:
        k = 72.0 / 25.4
        c = []
        for it in self.items:
            if it[0] == "text":
                _, (x, y), s, h, anchor, ang = it
                s = s.replace("⌀", "Ø")
                size = h * 1.38 * k
                w = sum(_HELV.get(ch, 556) for ch in s) / 1000.0 * size
                off = {"start": 0.0, "middle": -w / 2, "end": -w}[anchor]
                ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                px, py = x * k + off * ca, y * k + off * sa
                raw = s.encode("cp1252", "replace").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
                c.append(b"BT /F1 %.3f Tf %.5f %.5f %.5f %.5f %.3f %.3f Tm (" % (size, ca, sa, -sa, ca, px, py) + raw + b") Tj ET")
                continue
            style = it[2] if it[0] == "poly" else it[3]
            w, dash, _, _ = STYLES[style]
            fill = it[4]
            d = "[" + " ".join(f"{x * k:.2f}" for x in dash) + "] 0 d" if dash else "[] 0 d"
            c.append(f"{w * k:.3f} w {d}".encode())
            if it[0] == "circle":
                a = np.linspace(0, 2 * math.pi, 49)[:-1]
                pts = np.stack([it[1][0] + it[2] * np.cos(a), it[1][1] + it[2] * np.sin(a)], 1)
                closed = True
            else:
                pts, closed = it[1], it[3]
            path = " ".join(f"{p[0] * k:.3f} {p[1] * k:.3f} {'m' if i == 0 else 'l'}" for i, p in enumerate(pts))
            c.append((path + (" h" if closed else "") + (" B" if fill else " S")).encode())
        stream = b"1 J 1 j 0 G 0 g\n" + b"\n".join(c)
        objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
                % (self.width * k, self.height * k),
                b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
        out, offs = bytearray(b"%PDF-1.4\n"), []
        for i, body in enumerate(objs, 1):
            offs.append(len(out))
            out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
        for off in offs:
            out += b"%010d 00000 n \n" % off
        out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
        return bytes(out)


# Helvetica advance widths (1/1000 em) for anchoring PDF text
_HELV = {" ": 278, ".": 278, ",": 278, ":": 278, ";": 278, "-": 333, "/": 278, "(": 333, ")": 333, "+": 584, "=": 584,
         "±": 584, "°": 400, "Ø": 778, "'": 191, '"': 355, "I": 278, "J": 500, "M": 833, "W": 944, "i": 222, "j": 222,
         "l": 222, "t": 278, "f": 278, "r": 333, "m": 833, "w": 722, "×": 584}
_HELV.update({c: 667 for c in "ABEKPSVXY"})
_HELV.update({c: 722 for c in "CDHNRU"})
_HELV.update({c: 778 for c in "GOQ"})
_HELV.update({c: 611 for c in "FLTZ"})
_HELV.update({c: 500 for c in "ckszvxy"})


# ---------------------------------------------------------------------------------------------------------------------
# Geometric characteristic symbols (ISO 1101 / ASME Y14.5), drawn in a unit box [-1, 1]
# ---------------------------------------------------------------------------------------------------------------------
def _arc(c, r, a0, a1, n=24):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


GDT = {
    "straightness": [[(-1, 0), (1, 0)]],
    "flatness": [[(-1, -0.5), (0.45, -0.5), (1, 0.5), (-0.45, 0.5), (-1, -0.5)]],
    "circularity": [_arc((0, 0), 0.8, 0, 360, 40)],
    "cylindricity": [_arc((0, 0), 0.5, 0, 360, 32), [(-1.0, -0.8), (-0.25, 0.8)], [(0.25, -0.8), (1.0, 0.8)]],
    "profile_line": [_arc((0, -0.4), 0.85, 0, 180)],
    "profile_surface": [np.vstack([_arc((0, -0.4), 0.85, 0, 180), [(0.85, -0.4)]])],
    "perpendicularity": [[(-0.85, -0.7), (0.85, -0.7)], [(0, -0.7), (0, 0.8)]],
    "angularity": [[(0.9, -0.6), (-0.9, -0.6), (0.6, 0.7)]],
    "parallelism": [[(-0.9, -0.7), (-0.15, 0.7)], [(0.15, -0.7), (0.9, 0.7)]],
    "position": [_arc((0, 0), 0.55, 0, 360, 32), [(-1, 0), (1, 0)], [(0, -1), (0, 1)]],
    "concentricity": [_arc((0, 0), 0.8, 0, 360, 40), _arc((0, 0), 0.4, 0, 360, 24)],
    "symmetry": [[(-0.9, 0), (0.9, 0)], [(-0.5, 0.45), (0.5, 0.45)], [(-0.5, -0.45), (0.5, -0.45)]],
    "circular_runout": [[(-0.7, -0.7), (0.7, 0.7)], [(0.7, 0.7), (0.2, 0.55), (0.55, 0.2), (0.7, 0.7)]],
    "total_runout": [[(-0.9, -0.7), (-0.1, 0.7)], [(-0.1, 0.7), (-0.5, 0.45), (-0.2, 0.25), (-0.1, 0.7)],
                     [(0.0, -0.7), (0.8, 0.7)], [(0.8, 0.7), (0.4, 0.45), (0.7, 0.25), (0.8, 0.7)], [(-0.9, -0.7), (0.0, -0.7)]],
}
GDT_ALIASES = {"roundness": "circularity", "true_position": "position", "runout": "circular_runout",
               "coaxiality": "concentricity", "perpendicular": "perpendicularity", "parallel": "parallelism",
               "profile": "profile_surface", "flat": "flatness"}
NEEDS_DATUM = {"perpendicularity", "angularity", "parallelism", "concentricity", "symmetry", "circular_runout",
               "total_runout"}
NO_DATUM = {"straightness", "flatness", "circularity", "cylindricity"}


def gdt_name(name: str) -> str:
    key = str(name).lower().replace(" ", "_").replace("-", "_")
    key = GDT_ALIASES.get(key, key)
    if key not in GDT:
        raise ValueError(f"unknown geometric characteristic '{name}' (use one of {sorted(GDT)})")
    return key


def draw_feature_control_frame(cv: Canvas, x, y, characteristic, tolerance, datums=(), h=3.5) -> tuple:
    """Frame with its lower-left corner at (x, y).  Returns (width, height)."""
    H = h * 2
    cells = [None, str(tolerance)] + [str(d) for d in datums]
    widths = [H] + [text_width(c, h) + h * 1.2 for c in cells[1:]]
    xx = x
    for cell, w in zip(cells, widths):
        cv.rect(xx, y, w, H, "thin")
        if cell is None:
            for stroke in GDT[gdt_name(characteristic)]:
                s = np.asarray(stroke, float) * (H * 0.3)
                cv.poly(s + (xx + w / 2, y + H / 2), "thin")
        else:
            cv.text((xx + w / 2, y + H / 2 - h * 0.5), cell, h, "middle")
        xx += w
    return xx - x, H


def draw_datum_feature(cv: Canvas, p, direction, letter, h=3.5):
    """Datum feature symbol: filled triangle on the surface at ``p``, stem and boxed letter along ``direction``."""
    p, d = np.asarray(p, float), np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    n = np.array([-d[1], d[0]])
    t = h * 0.9
    cv.poly([p - n * t * 0.58, p + n * t * 0.58, p + d * t], "thin", closed=True, fill=True)
    cv.line(p + d * t, p + d * (t + h * 1.4), "thin")
    c = p + d * (t + h * 1.4 + h)
    cv.rect(c[0] - h, c[1] - h, 2 * h, 2 * h, "thin")
    cv.text((c[0], c[1] - h * 0.5), letter, h, "middle")


def draw_surface_finish(cv: Canvas, p, direction, value="", kind="any", h=3.5, process=None, lay=None):
    """ISO 1302 surface texture symbol standing on the surface at ``p`` with ``direction`` pointing out of the material.
    ``kind``: "any" (basic), "machined" (material removal required) or "no_removal"."""
    p, d = np.asarray(p, float), np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    r = np.array([d[1], -d[0]])                      # along the surface, to the right when d is up
    s = h * 1.4
    left = p - r * s * 0.577 + d * s
    right = p + r * s * 1.155 + d * s * 2
    cv.poly([left, p, right], "thin")
    if kind == "machined":
        cv.line(left, p + r * s * 0.577 + d * s, "thin")
    elif kind == "no_removal":
        cv.circle(p + d * s * 0.667, s * 0.333, "thin")
    elif kind != "any":
        raise ValueError("surface finish kind must be 'any', 'machined' or 'no_removal'")
    ang = math.degrees(math.atan2(r[1], r[0]))
    label = str(value) if not isinstance(value, (int, float)) else f"Ra {value:g}"
    if process or label:
        wtxt = max(text_width(label, h * 0.8), text_width(process or "", h * 0.8)) + h
        cv.line(right, right + r * wtxt, "thin")
        if process:
            cv.text(right + r * h * 0.4 + d * h * 0.3, process, h * 0.8, "start", ang)
        if label:
            cv.text(right + r * h * 0.4 - d * h * 1.1, label, h * 0.8, "start", ang)
    if lay:
        cv.text(p + r * s * 0.9 + d * h * 0.2, lay, h * 0.8, "start", ang)
