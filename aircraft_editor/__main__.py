"""Run the aircraft editor service: ``python -m aircraft_editor [--host H] [--port P]``."""

import argparse

import uvicorn

from .api import create_app


def main():
    ap = argparse.ArgumentParser(description="NURBS-CAD hybrid aircraft design editor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    args = ap.parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
