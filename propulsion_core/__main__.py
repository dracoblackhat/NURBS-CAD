import argparse

import uvicorn

from .api import create_app

ap = argparse.ArgumentParser(prog="python -m propulsion_core",
                             description="Engine design wizard (FastAPI + three.js)")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8010)
a = ap.parse_args()
uvicorn.run(create_app(), host=a.host, port=a.port)
