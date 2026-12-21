"""Host application: mounts every tool's API and page into one FastAPI app."""
from __future__ import annotations

import argparse
import hmac
import importlib
import os
import shutil
import traceback
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
COOKIE = "nurbs_cad_token"

# pages whose scripts are inline (import maps, single-file front ends) need 'unsafe-inline'
CSP_STRICT = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
              "script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'self'")
CSP_INLINE = CSP_STRICT.replace("script-src 'self'", "script-src 'self' 'unsafe-inline'").replace(
    "connect-src 'self'", "connect-src 'self' blob: data:")
INLINE_PREFIXES = ("/aero", "/propulsion", "/structural")

TOOLS = [
    dict(id="cad", title="Part Studio", path="/cad/", group="CAD",
         description="Parametric modelling: sketches, features, variables, import and export."),
    dict(id="cem", title="RCS and shape", path="/cem/", group="Analysis",
         description="Curved-surface PO scattering, shape optimisation, blueprint tracer, GLB to STEP."),
    dict(id="aero", title="Aero and skin stress", path="/aero/", group="Analysis",
         description="Drag (OpenFOAM or panel fallback) and airframe skin stress."),
    dict(id="structural", title="Structure and packaging", path="/structural/", group="Design",
         description="Systems packing, ribs and spars, FEA, topology optimisation, void fill."),
    dict(id="propulsion", title="Propulsion", path="/propulsion/", group="Design",
         description="Jet engine cycle, sizing, blading and engine CAD."),
]


_SET_HERE: dict[str, str] = {}


def _env(name: str, value: str):
    """Default for a tool's environment variable: the user's own setting always wins."""
    if name not in os.environ or os.environ[name] == _SET_HERE.get(name):
        os.environ[name] = _SET_HERE[name] = value


def _which(*names):
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    return None


def _find_ccx():
    """CalculiX is installed under a versioned name by Homebrew (ccx_2.23)."""
    if os.environ.get("CCX") and os.environ["CCX"] != _SET_HERE.get("CCX"):
        return os.environ["CCX"]
    p = _which("ccx")
    if p:
        return p
    for d in os.environ.get("PATH", "").split(os.pathsep) + ["/opt/homebrew/bin", "/usr/local/bin"]:
        try:
            hits = sorted(f for f in os.listdir(d) if f.startswith("ccx_"))
        except OSError:
            continue
        if hits:
            return os.path.join(d, hits[-1])
    return None


def create_app(data_dir: str | None = None, token: str | None = None) -> FastAPI:
    root = Path(data_dir or os.environ.get("NURBS_CAD_DATA", "workspace")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = token if token is not None else os.environ.get("NURBS_CAD_TOKEN") or None
    # every tool keeps its files under the one workspace unless told otherwise
    _env("NURBS_CAD_DATA", str(root))
    _env("AERO_STRUCTURAL_DATA", str(root / "aero"))
    _env("PROPULSION_CACHE", str(root / "propulsion"))
    _env("STRUCTURAL_PACKAGING_RUNS", str(root / "structural"))
    ccx = _find_ccx()
    if ccx:
        _env("CCX", ccx)            # structural_packaging
        _env("AERO_CCX", ccx)       # aero_structural

    status: dict[str, dict] = {}

    def load(tool: str, fn):
        try:
            fn()
            status[tool] = {"available": True, "error": None}
        except Exception as e:  # a missing optional dependency disables one tool, not the app
            traceback.print_exc()
            status[tool] = {"available": False, "error": f"{type(e).__name__}: {e}"}

    # ---- host: the CEM web app carries the auth middleware and the security headers
    try:
        from webapp.server import STATIC_DIR as CEM_STATIC, create_app as cem_app
        app = cem_app(str(root), token)
        app.router.routes[:] = [r for r in app.router.routes if getattr(r, "path", None) != "/"]
        app.title = "NURBS-CAD platform"

        @app.get("/cem/", include_in_schema=False)
        def cem_page():
            return FileResponse(CEM_STATIC / "index.html")
        status["cem"] = {"available": True, "error": None}
    except Exception as e:
        traceback.print_exc()
        status["cem"] = {"available": False, "error": f"{type(e).__name__}: {e}"}
        app = FastAPI(title="NURBS-CAD platform", docs_url="/api/docs", redoc_url=None,
                      openapi_url="/api/openapi.json")
    app.state.data_dir = root

    # ---- Part Studio (home)
    def cad():
        from . import cad_api
        app.include_router(cad_api.create_router(root, app))
        app.mount("/cad", StaticFiles(directory=STATIC / "cad", html=True), name="cad")
    load("cad", cad)

    def propulsion():
        from propulsion_core import api
        app.include_router(api.router)
        api.mount_static(app, "/propulsion")
    load("propulsion", propulsion)

    def aero():
        from aero_structural import api
        app.include_router(api.router)
        api.mount_static(app, "/aero")
    load("aero", aero)

    def structural():
        api = importlib.import_module("structural_packaging.api")
        app.include_router(api.create_router())       # runs folder: STRUCTURAL_PACKAGING_RUNS

        @app.get("/structural/", include_in_schema=False)
        def structural_page():
            return FileResponse(api.INDEX, media_type="text/html", headers={"Cache-Control": "no-cache"})
    load("structural", structural)

    def pdm():
        # the collaboration hub trusts whoever connects, so it is only served on an open (local) server
        if token:
            raise RuntimeError("collaboration hub is off while a token is set (its WebSocket has no authentication yet)")
        from pdm.server import Sessions, create_app as pdm_app
        app.mount("/pdm", pdm_app(Sessions(str(root / "documents"))), name="pdm")
    load("pdm", pdm)

    # ---- platform
    @app.get("/api/platform/tools")
    def tools():
        externals = {"calculix": os.environ.get("CCX") or None, "openfoam": _openfoam(),
                     "gmsh": _importable("gmsh")}
        return {"tools": [{**t, **status.get(t["id"], {"available": False, "error": "not loaded"})} for t in TOOLS],
                "services": {"pdm": status.get("pdm")}, "externals": externals, "workspace": str(root)}

    @app.get("/", include_in_schema=False)
    def shell():
        return FileResponse(STATIC / "shell" / "index.html", headers={"Cache-Control": "no-cache"})

    for name in ("cem", "aero", "propulsion", "structural", "cad"):
        app.add_api_route(f"/{name}", (lambda n=name: RedirectResponse(f"/{n}/")), include_in_schema=False)
    app.mount("/shell", StaticFiles(directory=STATIC / "shell"), name="shell")

    @app.middleware("http")
    async def platform_headers(request, call_next):
        path = request.url.path
        if token:
            if path == "/login":      # the shell posts the token here once; pages then use the cookie
                got = request.query_params.get("token", "")
                if not hmac.compare_digest(got, token):
                    return JSONResponse({"detail": "unauthorised"}, status_code=401)
                resp = RedirectResponse("/")
                resp.set_cookie(COOKIE, token, httponly=True, samesite="strict")
                return resp
            c = request.cookies.get(COOKIE, "")
            if c and hmac.compare_digest(c, token) and "authorization" not in request.headers:
                request.scope["headers"] = list(request.scope["headers"]) + [
                    (b"authorization", f"Bearer {token}".encode())]
        resp = await call_next(request)
        resp.headers["Content-Security-Policy"] = CSP_INLINE if path.startswith(INLINE_PREFIXES) else CSP_STRICT
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    if status["cem"]["available"] is False and token:
        # the fallback host has no auth of its own
        @app.middleware("http")
        async def auth(request, call_next):
            if request.url.path.startswith("/api"):
                got = request.headers.get("authorization", "")
                if not hmac.compare_digest(got, f"Bearer {token}"):
                    return JSONResponse({"detail": "unauthorised"}, status_code=401)
            return await call_next(request)
    return app


def _openfoam():
    try:
        from aero_structural.openfoam import find_openfoam
        found = find_openfoam()
        return None if found.get("mode") == "none" else found.get("bashrc") or found.get("image") or found["mode"]
    except Exception:
        return _which("simpleFoam", "rhoSimpleFoam")


def _importable(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m nurbs_app", description="NURBS-CAD platform: every tool in one app")
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address (127.0.0.1 = this machine only; 0.0.0.0 to serve the LAN)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--data", default=None, help="workspace folder (env NURBS_CAD_DATA, default ./workspace)")
    p.add_argument("--token", default=None, help="require this token on /api (env NURBS_CAD_TOKEN)")
    a = p.parse_args(argv)
    if a.host not in ("127.0.0.1", "localhost", "::1") and not (a.token or os.environ.get("NURBS_CAD_TOKEN")):
        print("WARNING: serving beyond localhost without --token; anyone on the network can use the server.")
    import uvicorn

    app = create_app(a.data, a.token)
    print(f"NURBS-CAD platform on http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
