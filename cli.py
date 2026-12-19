#!/usr/bin/env python
"""NURBS-CAD command line entry point (same program as ``main.py``).

    python cli.py -i model.step --solver po_ibc --material-config stack.yaml --validate-solver mom_ibc
"""

import sys

from main import build_parser, format_table, main, run  # noqa: F401

if __name__ == "__main__":
    sys.exit(main())
