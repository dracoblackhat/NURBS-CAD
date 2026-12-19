"""MCP server that lets Claude write custom Part Studio features in PartScript.

    python -m part_studio.mcp_server [--library DIR] [--workspace DIR]

Register it with Claude Code:

    claude mcp add partscript -- python -m part_studio.mcp_server

Tools: language_reference, list_features, validate_script, run_script, save_script,
list_scripts, get_script, add_feature_to_studio.  The usual loop is: read the reference,
write a script, validate it, run it with test arguments, read the measured result, fix,
then save it so it shows up in the toolbar.

Scripts run in the PartScript sandbox (no file or network access).  The server itself only
writes inside the script library and the workspace folder.
"""
from __future__ import annotations

import argparse
import functools
import io
import os
import re
import sys
import time

from . import kernel as k
from . import script as ps
from .script.docs import NATIVE, reference
from .studio import PartStudio, StudioError

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
INSTRUCTIONS = (
    "Write custom parametric CAD features for the Part Studio in PartScript. Call language_reference first. "
    "Then validate_script, run_script with realistic arguments and check the reported volumes and bounding "
    "boxes against what the user asked for, and save_script once it works. Saved scripts appear in the toolbar."
)


class ToolError(Exception):
    pass


def default_workspace() -> str:
    return os.path.abspath(os.environ.get("NURBS_CAD_DATA") or os.getcwd())


class ScriptTools:
    """The tool implementations, independent of the MCP transport."""

    def __init__(self, library: str | None = None, workspace: str | None = None):
        self.library = os.path.abspath(library or ps.user_library_dir())
        self.workspace = os.path.abspath(workspace or default_workspace())

    # -- helpers --------------------------------------------------------------
    def _inside(self, path: str) -> str:
        """Resolve a path and require it to be inside the workspace."""
        full = os.path.realpath(path if os.path.isabs(path) else os.path.join(self.workspace, path))
        root = os.path.realpath(self.workspace)
        if os.path.commonpath([full, root]) != root:
            raise ToolError(f"path must be inside the workspace {root}")
        return full

    def _script_path(self, name: str) -> str:
        if not NAME_RE.match(name or ""):
            raise ToolError("script names use letters, digits, - and _ (at most 64 characters)")
        return os.path.join(self.library, name + ps.EXTENSION)

    def _all(self) -> dict:
        """name -> (source, origin); saved scripts win over bundled ones of the same name."""
        return ps.all_scripts(self.library)

    _schema = staticmethod(ps.features_of)

    @staticmethod
    def _bodies(res) -> list:
        out = []
        for bid in res.state.bodies:
            shape = res.state.bodies[bid]
            lo, hi = k.bbox(shape)
            out.append({"id": bid, "name": res.state.body_names.get(bid), "solid": res.state.is_solid(bid),
                        "volume_mm3": round(k.volume(shape), 6) if res.state.is_solid(bid) else 0.0,
                        "area_mm2": round(k.area(shape), 6),
                        "bbox_min_mm": [round(float(v), 6) for v in lo], "bbox_max_mm": [round(float(v), 6) for v in hi],
                        "faces": len(k.faces(shape)), "edges": len(k.edges(shape))})
        return out

    # -- tools ----------------------------------------------------------------
    def language_reference(self) -> dict:
        """The PartScript language reference: syntax, types and units, built-in functions, sketches, every
        native feature with its parameters, selections, and a complete example. Read this before writing a script."""
        return {"reference": reference()}

    def list_features(self) -> dict:
        """List what a script can call and what already exists: native features (with their parameters) and
        the custom features of all bundled and saved scripts (with their typed parameters)."""
        native = [{"name": n, "category": c, "summary": s, "parameters": p}
                  for n, (c, s, p) in NATIVE.items() if n not in ps.BLOCKED]
        custom = []
        for name, (src, origin) in self._all().items():
            for entry in self._schema(src):
                custom.append({**entry, "script": name, "origin": origin})
        return {"native": native, "custom": custom}

    def validate_script(self, source: str) -> dict:
        """Compile a PartScript source without running it. Returns ok, the list of errors (message, line,
        column) and, when it compiles, the features it defines with their parameters."""
        errors = ps.diagnose(source)
        return {"ok": not errors, "errors": errors, "features": [] if errors else self._schema(source)}

    def run_script(self, source: str, feature: str | None = None, args: dict | None = None,
                   studio: str | None = None, export_step: str | None = None) -> dict:
        """Run one feature of a script and report the result: ok, error (with line), printed log, and for every
        body its volume, area, bounding box and face/edge counts, so the geometry can be checked.
        `args` are the feature's parameters (numbers or expressions such as "25 mm", "30 deg"); omitted ones
        use their defaults. `feature` may be omitted when the script defines one feature. `studio` is an
        optional Part Studio JSON file (inside the workspace) whose existing features are regenerated first,
        for features that work on existing geometry; it is not modified. `export_step` writes the result to a
        STEP file inside the workspace."""
        errors = ps.diagnose(source)
        if errors:
            return {"ok": False, "stage": "compile", "errors": errors}
        mod = ps.compile_script(source)
        if feature is None:
            if len(mod.features) != 1:
                return {"ok": False, "stage": "arguments",
                        "errors": [{"message": f"the script defines {len(mod.features)} features, name one: "
                                               f"{', '.join(mod.features)}", "line": 0, "column": 0}]}
            feature = mod.features[0]
        try:
            doc = PartStudio.load(self._inside(studio)) if studio else PartStudio("script test")
            doc.rollback = None
            doc.add_script(source, "__run__")
            fid = doc.add(feature, dict(args or {}))
        except (StudioError, ToolError, OSError, ValueError) as e:
            return {"ok": False, "stage": "arguments", "errors": [{"message": str(e), "line": 0, "column": 0}]}
        t0 = time.monotonic()
        res = doc.regenerate()
        status = res.feature(fid)
        out = {"ok": status["status"] == "ok", "feature": feature, "seconds": round(time.monotonic() - t0, 3)}
        if status["status"] != "ok":
            msg = status.get("message") or status["status"]
            m = re.search(r"line (\d+):(\d+): (.*)", msg, re.S)
            out.update(stage="run", errors=[{"message": m.group(3) if m else msg, "line": int(m.group(1)) if m else 0,
                                             "column": int(m.group(2)) if m else 0}])
        else:
            info = status.get("info") or {}
            out.update(parameters=info.get("parameters"), log=info.get("log"), steps=info.get("steps"),
                       sub_features=info.get("sub_features"))
        other = {f: m for f, m in res.errors().items() if f != fid}
        if other:
            out["other_feature_errors"] = other
        out["bodies"] = self._bodies(res)
        out["variables"] = {a: (ps.interpreter.show(b) if not isinstance(b, (int, float)) else b)
                            for a, b in res.state.variables.items()}
        if export_step and out["ok"] and res.state.bodies:
            try:
                target = self._inside(export_step)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                out["step_file"] = res.export_step(target)
            except (ToolError, OSError, k.KernelError) as e:
                out["export_error"] = str(e)
        return out

    def save_script(self, name: str, source: str, overwrite: bool = False) -> dict:
        """Save a script to the library so its features appear in the toolbar. The script must compile
        without errors. Run it with run_script first. Set overwrite to replace a saved script of that name."""
        path = self._script_path(name)
        errors = ps.diagnose(source)
        if errors:
            return {"ok": False, "errors": errors}
        if os.path.exists(path) and not overwrite:
            return {"ok": False, "errors": [{"message": f"script '{name}' exists; pass overwrite=true to replace it",
                                             "line": 0, "column": 0}]}
        feats = ps.compile_script(source).features
        for other, (src, _) in self._all().items():
            if other != name:
                clash = set(feats) & {e["type"] for e in self._schema(src)}
                if clash:
                    return {"ok": False, "errors": [{"message": f"feature '{sorted(clash)[0]}' is already defined by "
                                                                f"script '{other}'", "line": 0, "column": 0}]}
        os.makedirs(self.library, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            fh.write(source)
        os.replace(tmp, path)
        return {"ok": True, "name": name, "path": path, "features": self._schema(source)}

    def list_scripts(self) -> dict:
        """List the bundled and saved scripts with the features each defines."""
        return {"library": self.library,
                "scripts": [{"name": name, "origin": origin, "features": [e["type"] for e in self._schema(src)]}
                            for name, (src, origin) in self._all().items()]}

    def get_script(self, name: str) -> dict:
        """Return the source of a bundled or saved script (a good starting point for a similar feature)."""
        found = self._all().get(name)
        if found is None:
            raise ToolError(f"no script '{name}' (available: {', '.join(self._all()) or 'none'})")
        return {"name": name, "origin": found[1], "source": found[0]}

    def add_feature_to_studio(self, studio: str, feature: str, args: dict | None = None,
                              script: str | None = None) -> dict:
        """Insert a custom feature into a Part Studio document (a JSON file inside the workspace; created if it
        does not exist). The defining script is embedded in the document, so the document stays self-contained.
        `script` names the library script; it may be omitted when a saved or bundled script defines `feature`."""
        path = self._inside(studio)
        scripts = self._all()
        if script is None:
            script = next((n for n, (src, _) in scripts.items() if feature in {e["type"] for e in self._schema(src)}), None)
            if script is None:
                raise ToolError(f"no script defines a feature '{feature}'; save it with save_script first")
        if script not in scripts:
            raise ToolError(f"no script '{script}'")
        try:
            doc = PartStudio.load(path) if os.path.exists(path) else PartStudio(os.path.basename(path).split(".")[0])
            doc.add_script(scripts[script][0], script)
            fid = doc.add(feature, dict(args or {}))
        except (StudioError, OSError, ValueError) as e:
            raise ToolError(str(e)) from e
        res = doc.regenerate()
        status = res.feature(fid)
        if status["status"] != "ok":
            return {"ok": False, "saved": False, "error": status.get("message")}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        doc.save(path)
        return {"ok": True, "saved": True, "studio": path, "feature_id": fid, "bodies": self._bodies(res),
                "errors": res.errors()}

    TOOLS = ("language_reference", "list_features", "validate_script", "run_script", "save_script",
             "list_scripts", "get_script", "add_feature_to_studio")


def build_server(library: str | None = None, workspace: str | None = None):
    """Create the MCP server (needs the `mcp` package)."""
    try:
        try:
            from mcp.server.mcpserver import MCPServer as Server       # mcp 2.x
        except ImportError:
            from mcp.server.fastmcp import FastMCP as Server           # mcp 1.x
    except ImportError as e:
        raise SystemExit("The MCP server needs the 'mcp' package: pip install mcp") from e
    tools = ScriptTools(library, workspace)
    server = Server("partscript", instructions=INSTRUCTIONS)
    for name in ScriptTools.TOOLS:
        fn = getattr(tools, name)
        server.tool(name=name, description=" ".join(fn.__doc__.split()))(_reporting(fn))
    return server


def _reporting(fn):
    """Return failures as a result the model can read instead of an opaque tool error."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except ToolError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:      # never take the server down
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return wrapper


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m part_studio.mcp_server", description=__doc__.split("\n")[0])
    ap.add_argument("--library", help="folder for saved scripts (default: $NURBS_CAD_SCRIPTS, "
                                      "$NURBS_CAD_DATA/scripts or ~/.nurbs-cad/scripts)")
    ap.add_argument("--workspace", help="folder the server may read Part Studio files from and write to "
                                        "(default: $NURBS_CAD_DATA or the current folder)")
    a = ap.parse_args(argv)
    server = build_server(a.library, a.workspace)
    # The geometry kernel prints to the process's standard output (STEP export statistics, for
    # one).  That stream carries the protocol, so keep it for the protocol alone and send
    # everything else to standard error.
    sys.stdout.flush()
    protocol = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = io.TextIOWrapper(os.fdopen(protocol, "wb"), encoding="utf-8", newline="\n")
    server.run("stdio")


if __name__ == "__main__":
    sys.exit(main())
