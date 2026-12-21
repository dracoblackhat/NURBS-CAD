"""Part Studio document: an ordered, parametric feature list that regenerates into one
or more bodies, with variables and configurations.

The document is plain JSON (``to_dict`` / ``from_dict``) so the browser front end, the
storage layer and other platform tools (e.g. the CEM solver) all share one format.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
from typing import Any

import numpy as np

from . import expressions as ex
from . import kernel as k
from .features import REGISTRY, Ctx
from .sketch import Sketch
from .state import FeatureError, State

FORMAT_VERSION = 1
INPUT_KINDS = ("length", "angle", "number", "integer", "boolean", "enum")


class StudioError(ValueError):
    pass


class Result:
    """Outcome of a regeneration."""

    def __init__(self, state: State, status: list, configuration: dict):
        self.state = state
        self.status = status
        self.configuration = configuration

    @property
    def ok(self) -> bool:
        return all(s["status"] != "error" for s in self.status)

    def errors(self) -> dict:
        return {s["id"]: s["message"] for s in self.status if s["status"] == "error"}

    def feature(self, fid) -> dict:
        return next(s for s in self.status if s["id"] == fid)

    @property
    def bodies(self) -> list:
        """Ids of the parts, surfaces and curves this studio produces (context references excluded)."""
        return [b for b in self.state.bodies if b not in self.state.refs]

    @property
    def references(self) -> list:
        return [b for b in self.state.bodies if b in self.state.refs]

    def shape(self, bid):
        return self.state.bodies[bid]

    def volume(self, bid=None) -> float:
        ids = [bid] if bid else self.state.solid_ids()
        return float(sum(k.volume(self.state.bodies[b]) for b in ids))

    def variables(self) -> dict:
        return {n: (ex.describe(v) if isinstance(v, ex.Quantity) else v) for n, v in self.state.variables.items()}

    def select(self, sel, kind="face"):
        return self.state.select(sel, kind)

    def face_names(self, bid) -> list:
        return [self.state.names.get(k.Key(f)) for f in k.faces(self.state.bodies[bid])]

    def summary(self) -> dict:
        out = []
        for bid, shape in self.state.bodies.items():
            lo, hi = k.bbox(shape)
            solid = self.state.is_solid(bid)
            out.append({"id": bid, "name": self.state.body_names.get(bid), "solid": solid,
                        "reference": bid in self.state.refs,
                        "volume": k.volume(shape) if solid else 0.0, "area": k.area(shape),
                        "bbox": [lo.tolist(), hi.tolist()], "faces": len(k.faces(shape)),
                        "valid": k.is_valid(shape)})
        return {"ok": self.ok, "configuration": self.configuration, "bodies": out, "features": self.status,
                "variables": self.variables()}

    def mesh(self, lin_defl=0.1, ang_defl=0.3) -> dict:
        """Display mesh for the browser viewer: per body, flat arrays plus per-face triangle
        ranges tagged with persistent face names (for picking) and edge polylines."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GCPnts import GCPnts_QuasiUniformDeflection
        bodies = []
        for bid, shape in self.state.bodies.items():
            verts, tris, ranges, base = [], [], [], 0
            for f, (v, t) in zip(k.faces(shape), k.tessellate(shape, lin_defl, ang_defl)):
                ranges.append({"name": self.state.names.get(k.Key(f)), "start": len(tris), "count": len(t),
                               "surface": k.surface_type(f)})
                verts += v.tolist()
                tris += (t + base).tolist()
                base += len(v)
            en = self.state.edge_names(bid)
            lines = []
            for e in k.edges(shape):
                try:
                    c = BRepAdaptor_Curve(e)
                    d = GCPnts_QuasiUniformDeflection(c, lin_defl)
                    pts = [k.arr(d.Value(i)).tolist() for i in range(1, d.NbPoints() + 1)]
                except Exception:
                    pts = k.edge_points(e, 2).tolist()
                lines.append({"name": en.get(k.Key(e)), "points": pts})
            bodies.append({"id": bid, "name": self.state.body_names.get(bid), "reference": bid in self.state.refs,
                           "vertices": verts, "triangles": tris,
                           "faces": ranges, "edges": lines})
        return {"bodies": bodies}

    # ---- surface diagnostics (see analysis.py); arrays are numpy, ready for vertex colours
    def _analysis_shape(self, bodies):
        ids = [bodies] if isinstance(bodies, str) else (bodies or self.bodies)
        shapes = [self.state.bodies[b] for b in ids if k.faces(self.state.bodies[b])]
        if not shapes:
            raise StudioError("no surfaces to analyse")
        return shapes[0] if len(shapes) == 1 else k.compound(shapes)

    def curvature(self, bodies=None, kind="gaussian", **kw):
        from . import analysis
        return analysis.curvature(self._analysis_shape(bodies), kind, face_names=self.state.names, **kw)

    def zebra(self, bodies=None, view_direction=(0, 0, 1), stripes=12, **kw):
        from . import analysis
        return analysis.zebra(self._analysis_shape(bodies), view_direction, stripes, **kw)

    def draft_analysis(self, bodies=None, pull_direction=(0, 0, 1), min_angle_deg=3.0, **kw):
        from . import analysis
        return analysis.draft(self._analysis_shape(bodies), pull_direction, min_angle_deg,
                              face_names=self.state.names, **kw)

    def dihedral(self, bodies=None, **kw):
        from . import analysis
        return analysis.dihedral(self._analysis_shape(bodies), face_names=self.state.names, **kw)

    # ---- sheet metal
    def flat_pattern(self, model: str | None = None) -> dict:
        """Flat pattern of a sheet-metal model: outline loops, bend table, area, size, kernel face."""
        from . import sheetmetal
        sheets = self.state.sheets
        if model is None:
            if len(sheets) != 1:
                raise StudioError("say which sheet-metal model")
            model = next(iter(sheets))
        if model not in sheets:
            raise StudioError(f"no sheet-metal model '{model}'")
        return sheetmetal.build_flat(sheets[model])

    def export_flat_dxf(self, path, model: str | None = None):
        from . import sheetmetal
        return sheetmetal.write_dxf(self.flat_pattern(model), str(path))

    # ---- frames
    def cut_list(self) -> list:
        from . import frames
        return frames.cut_list(self.state)

    def export(self, path, bodies=None, format: str | None = None, **options) -> str:
        """Write bodies to STEP, IGES, BREP, STL, OBJ, glTF / GLB or 3DM (by file extension)."""
        from . import exchange
        ids = bodies or self.bodies
        if not ids:
            raise StudioError("nothing to export")
        try:
            return exchange.export_shapes([self.state.bodies[b] for b in ids], path, format,
                                          names=[self.state.body_names.get(b, b) for b in ids], **options)
        except exchange.ExchangeError as e:
            raise StudioError(str(e)) from e

    def export_step(self, path, bodies=None):
        ids = bodies or self.bodies
        if not ids:
            raise StudioError("nothing to export")
        k.write_step([self.state.bodies[b] for b in ids], str(path))
        return str(path)


class PartStudio:
    def __init__(self, name: str = "Part Studio 1"):
        self.name = name
        self.features: list[dict] = []
        self.configuration: dict = {"inputs": [], "rows": []}
        self.rollback: int | None = None      # number of features to regenerate (None = all)
        self.scripts: dict[str, str] = {}     # script name -> PartScript source (custom features)
        self.library_dir: str | None = None   # saved-script folder (None = the user's default)
        self._cache: dict = {}

    # ------------------------------------------------------------------ feature list editing
    def _new_id(self, type_: str) -> str:
        used = {f["id"] for f in self.features}
        i = 1
        while f"{type_}{i}" in used:
            i += 1
        return f"{type_}{i}"

    def add(self, type: str, params: dict | None = None, *, id: str | None = None, name: str | None = None,
            index: int | None = None, suppressed: Any = False, **kw) -> str:
        if type not in REGISTRY:
            if type not in self.custom_features():
                self._install_from_library(type)
            if type in self.custom_features():
                type, params, kw = "custom", {"feature": type, "args": {**(params or {}), **kw}}, {}
                id = id or self._new_id(params["feature"])
            else:
                raise StudioError(f"unknown feature type '{type}'")
        fid = id or self._new_id(type)
        if any(f["id"] == fid for f in self.features):
            raise StudioError(f"feature id '{fid}' already exists")
        if "." in fid or "|" in fid or "#" in fid or "@" in fid:
            raise StudioError("feature ids cannot contain . | # @")
        feat = {"id": fid, "type": type, "name": name or fid, "suppressed": suppressed,
                "params": {**(params or {}), **kw}}
        self.features.insert(len(self.features) if index is None else index, feat)
        return fid

    # ------------------------------------------------------------------ custom features (PartScript)
    def add_script(self, source: str, name: str | None = None) -> list:
        """Add (or replace) a PartScript source.  Its features become available to ``add`` and
        appear in ``toolbar()``.  Returns the feature names it defines."""
        from . import script as ps
        try:
            mod = ps.compile_script(source)
            mod.require_ok()
        except ps.ScriptError as e:
            raise StudioError(f"script error: {e}") from e
        name = name or mod.features[0]
        for other, src in self.scripts.items():
            if other != name:
                clash = set(ps.compile_script(src).features) & set(mod.features)
                if clash:
                    raise StudioError(f"feature '{sorted(clash)[0]}' is already defined by script '{other}'")
        bad = [f for f in mod.features if f in REGISTRY]
        if bad:
            raise StudioError(f"feature name '{bad[0]}' is taken by a native feature")
        self.scripts[name] = source
        return mod.features

    def add_library_script(self, name: str) -> list:
        """Add one of the bundled example scripts (see ``part_studio.script.library()``)."""
        from . import script as ps
        lib = ps.library()
        if name not in lib:
            raise StudioError(f"no library script '{name}' (available: {', '.join(lib)})")
        return self.add_script(lib[name], name)

    def _install_from_library(self, feature: str):
        """Embed the library script that defines `feature`, if there is one."""
        from . import script as ps
        for name, (src, _) in ps.all_scripts(self.library_dir).items():
            if feature in {e["type"] for e in ps.features_of(src)} and name not in self.scripts:
                self.add_script(src, name)
                return

    def remove_script(self, name: str):
        self.scripts.pop(name)

    def custom_features(self) -> dict:
        """Custom feature name -> name of the script that defines it."""
        from . import script as ps
        out = {}
        for name, src in self.scripts.items():
            try:
                for f in ps.compile_script(src).features:
                    out.setdefault(f, name)
            except ps.ScriptError:
                pass
        return out

    def toolbar(self, library: bool = True) -> list:
        """Every feature the user can insert: the native ones, then the custom features of this
        document and of the script library, with their typed parameter forms.  Adding a library
        feature embeds its script in the document."""
        from . import script as ps
        from .script.docs import NATIVE
        out = [{"type": t, "kind": "native", "label": t.replace("_", " ").title(),
                "category": NATIVE.get(t, ("Other", ""))[0], "description": NATIVE.get(t, ("", ""))[1]}
               for t in REGISTRY if t != "custom"]
        seen = set()
        for name, src in self.scripts.items():
            for entry in ps.features_of(src):
                seen.add(entry["type"])
                out.append({**entry, "kind": "custom", "script": name, "origin": "document"})
        if library:      # bundled and saved scripts not yet used by this document
            for name, (src, origin) in ps.all_scripts(self.library_dir).items():
                for entry in ps.features_of(src):
                    if entry["type"] not in seen and entry["type"] not in REGISTRY:
                        seen.add(entry["type"])
                        out.append({**entry, "kind": "custom", "script": name, "origin": origin})
        return out

    def import_dxf(self, path, plane="top", layers: list | None = None, **kw) -> str:
        """Bring a 2D DXF (or DWG, with the ODA converter) in as a sketch."""
        from . import exchange
        try:
            r = exchange.import_file(path)
            if r["kind"] != "sketch":
                raise StudioError("not a 2D drawing file")
            sk = r["sketch"] if not layers else exchange.sketch_from_dxf(path, layers)
        except exchange.ExchangeError as e:
            raise StudioError(str(e)) from e
        return self.add_sketch(plane, sk, **kw)

    def add_sketch(self, plane, sketch: Sketch, **kw) -> str:
        return self.add("sketch", {"plane": plane, **sketch.to_dict()}, **kw)

    def variable(self, name: str, value, kind: str | None = None, **kw) -> str:
        p = {"name": name, "value": value}
        if kind:
            p["kind"] = kind
        return self.add("variable", p, id=kw.pop("id", None) or self._new_id("var"), name=f"#{name}", **kw)

    def import_cad(self, path: str, embed: bool = True, **kw) -> str:
        """Add an import feature.  With embed=True the geometry is stored in the document."""
        if not embed:
            return self.add("import", {"path": str(path)}, **kw)
        import io
        from OCP.BRepTools import BRepTools
        from . import exchange
        try:
            shape = exchange.load_shape(str(path))      # STEP, IGES, BREP, STL, OBJ, glTF, 3DM, translators
        except exchange.ExchangeError as e:
            raise StudioError(str(e)) from e
        buf = io.BytesIO()
        BRepTools.Write_s(shape, buf)
        return self.add("import", {"brep": buf.getvalue().decode(), "source": os.path.basename(str(path))}, **kw)

    def get(self, fid: str) -> dict:
        for f in self.features:
            if f["id"] == fid:
                return f
        raise StudioError(f"no feature '{fid}'")

    def index(self, fid: str) -> int:
        return self.features.index(self.get(fid))

    def update(self, fid: str, params: dict | None = None, **kw):
        self.get(fid)["params"].update({**(params or {}), **kw})

    def remove(self, fid: str):
        self.features.remove(self.get(fid))

    def move(self, fid: str, index: int):
        f = self.get(fid)
        self.features.remove(f)
        self.features.insert(index, f)

    def suppress(self, fid: str, flag: Any = True):
        self.get(fid)["suppressed"] = flag

    def variables_table(self) -> list:
        return [{"id": f["id"], "name": f["params"].get("name"), "value": f["params"].get("value")}
                for f in self.features if f["type"] == "variable"]

    # ------------------------------------------------------------------ configurations
    def add_input(self, name: str, kind: str = "length", default: Any = 0, options: list | None = None):
        if kind not in INPUT_KINDS:
            raise StudioError(f"unknown input kind '{kind}'")
        if kind == "enum" and (not options or default not in options):
            raise StudioError("enum input needs options that include the default")
        if any(i["name"] == name for i in self.configuration["inputs"]):
            raise StudioError(f"configuration input '{name}' already exists")
        inp = {"name": name, "kind": kind, "default": default}
        if options:
            inp["options"] = list(options)
        self.configuration["inputs"].append(inp)

    def add_configuration(self, name: str, values: dict | None = None, overrides: dict | None = None):
        if any(r["name"] == name for r in self.configuration["rows"]):
            raise StudioError(f"configuration '{name}' already exists")
        known = {i["name"] for i in self.configuration["inputs"]}
        for key in (values or {}):
            if key not in known:
                raise StudioError(f"unknown configuration input '{key}'")
        self.configuration["rows"].append({"name": name, "values": dict(values or {}),
                                           "overrides": dict(overrides or {})})

    def expand_matrix(self, axes: dict, name_format: str | None = None) -> list:
        """Add one configuration per combination of input values (a configuration matrix)."""
        names = list(axes)
        made = []
        for combo in itertools.product(*[axes[n] for n in names]):
            vals = dict(zip(names, combo))
            nm = name_format.format(**vals) if name_format else "-".join(f"{n}={v}" for n, v in vals.items())
            self.add_configuration(nm, vals)
            made.append(nm)
        return made

    def _config_values(self, configuration) -> tuple[dict, dict, dict]:
        """-> (variables, overrides, descriptor)"""
        row_vals, overrides, label = {}, {}, None
        if isinstance(configuration, str):
            row = next((r for r in self.configuration["rows"] if r["name"] == configuration), None)
            if row is None:
                raise StudioError(f"no configuration named '{configuration}'")
            row_vals, overrides, label = row.get("values", {}), row.get("overrides", {}), configuration
        elif isinstance(configuration, dict):
            row_vals = {a: b for a, b in configuration.items() if a != "overrides"}
            overrides = configuration.get("overrides", {})
        elif configuration is not None:
            raise StudioError("configuration must be a name or a dict of input values")
        known = {i["name"] for i in self.configuration["inputs"]}
        for key in row_vals:
            if key not in known:
                raise StudioError(f"unknown configuration input '{key}'")
        variables, shown = {}, {}
        for inp in self.configuration["inputs"]:
            raw = row_vals.get(inp["name"], inp["default"])
            kind = inp["kind"]
            try:
                if kind == "enum":
                    if raw not in inp.get("options", []):
                        raise StudioError(f"'{raw}' is not an option of '{inp['name']}'")
                    v = raw
                elif kind == "boolean":
                    v = ex.boolean(raw, variables)
                elif kind == "length":
                    v = ex.Quantity(ex.length(raw, variables), 1, 0)
                elif kind == "angle":
                    v = ex.Quantity(ex.angle(raw, variables), 0, 1)
                elif kind == "integer":
                    v = ex.Quantity(float(ex.integer(raw, variables)))
                else:
                    v = ex.Quantity(ex.number(raw, variables))
            except ex.ExpressionError as e:
                raise StudioError(f"configuration input '{inp['name']}': {e}") from e
            variables[inp["name"]] = v
            shown[inp["name"]] = ex.describe(v) if isinstance(v, ex.Quantity) else v
        return variables, overrides, {"name": label, "values": shown}

    @staticmethod
    def _apply_overrides(features: list, overrides: dict) -> list:
        if not overrides:
            return features
        feats = copy.deepcopy(features)
        by_id = {f["id"]: f for f in feats}
        for path, value in overrides.items():
            fid, _, rest = path.partition(".")
            if fid not in by_id:
                raise StudioError(f"configuration override: no feature '{fid}'")
            f = by_id[fid]
            if rest == "suppressed":
                f["suppressed"] = value
                continue
            if rest.startswith("params."):
                rest = rest[7:]
            if not rest:
                raise StudioError(f"bad override path '{path}'")
            node = f["params"]
            keys = rest.split(".")
            for key in keys[:-1]:
                node = node[int(key)] if isinstance(node, list) else node.setdefault(key, {})
            if isinstance(node, list):
                node[int(keys[-1])] = value
            else:
                node[keys[-1]] = value
        return feats

    # ------------------------------------------------------------------ regeneration
    def regenerate(self, configuration=None, upto: int | None = None, use_cache: bool = True) -> Result:
        variables, overrides, desc = self._config_values(configuration)
        feats = self._apply_overrides(self.features, overrides)
        limit = self.rollback if upto is None else upto
        state = State(variables=dict(variables))
        key = hashlib.sha1(json.dumps(desc["values"], sort_keys=True, default=str).encode()).hexdigest()
        status = []
        customs = self.custom_features() if self.scripts else {}
        if len(self._cache) > 2000:
            self._cache.clear()
        for i, f in enumerate(feats):
            entry = {"id": f["id"], "type": f["type"], "name": f.get("name", f["id"]), "status": "ok",
                     "message": None, "info": None}
            status.append(entry)
            if limit is not None and i >= limit:
                entry["status"] = "rolled_back"
                continue
            try:
                sup = f.get("suppressed", False)
                sup = ex.boolean(sup, state.variables) if isinstance(sup, str) else bool(sup)
            except ex.ExpressionError as e:
                entry.update(status="error", message=f"suppression condition: {e}")
                continue
            extra = ""
            if f["type"] == "import" and f["params"].get("path"):
                try:
                    extra = str(os.path.getmtime(f["params"]["path"]))
                except OSError:
                    extra = "missing"
            params = f["params"]
            if f["type"] == "custom":
                owner = customs.get(params.get("feature"))
                params = {**params, "__source__": self.scripts.get(owner)}
            key = hashlib.sha1((key + json.dumps([f["type"], f["id"], params, sup], sort_keys=True,
                                                 default=str) + extra).encode()).hexdigest()
            if sup:
                entry["status"] = "suppressed"
                continue
            hit = self._cache.get(key) if use_cache else None
            if hit is not None:
                snap, cached = hit
                entry.update(cached)
                if cached["status"] == "ok":
                    state = snap.copy()
                continue
            work = state.copy()
            try:
                info = REGISTRY[f["type"]](Ctx(work, f["id"]), params)
                state = work
                entry["info"] = info
            except (FeatureError, k.KernelError, ex.ExpressionError) as e:
                entry.update(status="error", message=str(e))
            except (KeyError, TypeError, IndexError, ValueError) as e:
                entry.update(status="error", message=f"bad parameters: {type(e).__name__}: {e}")
            except Exception as e:   # kernel exceptions (Standard_Failure and friends)
                entry.update(status="error", message=f"geometry kernel error: {type(e).__name__}")
            self._cache[key] = (state.copy() if entry["status"] == "ok" else None,
                                {"status": entry["status"], "message": entry["message"], "info": entry["info"]})
        return Result(state, status, desc)

    def generate_variants(self, names: list | None = None, export_dir: str | None = None) -> list:
        """Regenerate every (or the named) configuration; optionally export each as STEP."""
        rows = [r["name"] for r in self.configuration["rows"]] if names is None else list(names)
        out = []
        for nm in rows:
            res = self.regenerate(nm)
            row = {"configuration": nm, "ok": res.ok, "errors": res.errors(), "values": res.configuration["values"],
                   "bodies": len(res.bodies), "volume": res.volume()}
            if res.state.bodies:
                lo, hi = k.bbox(k.compound(res.state.bodies.values()))
                row["bbox"] = [lo.tolist(), hi.tolist()]
            if export_dir and res.state.bodies:
                os.makedirs(export_dir, exist_ok=True)
                safe = "".join(c if c.isalnum() or c in "-_=." else "_" for c in nm)
                row["step"] = res.export_step(os.path.join(export_dir, f"{safe}.step"))
            out.append(row)
        return out

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"format": "nurbs-cad.part-studio", "version": FORMAT_VERSION, "name": self.name, "units": "mm",
                "features": copy.deepcopy(self.features), "configuration": copy.deepcopy(self.configuration),
                "rollback": self.rollback, "scripts": dict(self.scripts)}

    @classmethod
    def from_dict(cls, d: dict) -> "PartStudio":
        if d.get("format") != "nurbs-cad.part-studio":
            raise StudioError("not a Part Studio document")
        if d.get("version", 1) > FORMAT_VERSION:
            raise StudioError("document was written by a newer version")
        ps = cls(d.get("name", "Part Studio 1"))
        ps.scripts = {str(a): str(b) for a, b in (d.get("scripts") or {}).items()}
        for f in d.get("features", []):
            if f.get("type") not in REGISTRY:
                raise StudioError(f"unknown feature type '{f.get('type')}'")
            ps.features.append({"id": f["id"], "type": f["type"], "name": f.get("name", f["id"]),
                                "suppressed": f.get("suppressed", False), "params": copy.deepcopy(f.get("params", {}))})
        cfg = d.get("configuration") or {}
        ps.configuration = {"inputs": copy.deepcopy(cfg.get("inputs", [])), "rows": copy.deepcopy(cfg.get("rows", []))}
        ps.rollback = d.get("rollback")
        return ps

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path) -> "PartStudio":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))
