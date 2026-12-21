"""Automated OpenFOAM case generator and runner.

One place for the whole CFD step:

* :func:`generate_case` writes a complete case from named B-Rep bodies (a
  ``cadquery.Assembly``, a ``{name: shape}`` dict, a CAD file, tagged STL
  patches or a :class:`~aero_structural.geometry.Geometry`): multi-region ASCII
  STL in ``constant/triSurface/``, ``blockMeshDict``, ``snappyHexMeshDict``
  (castellated mesh, snapping, prism layers), ``surfaceFeatureExtractDict``,
  the ``0/`` fields (``U p T k omega nut alphat``), turbulence and
  thermophysical properties, ``fvSchemes``, ``fvSolution`` and ``controlDict``
  with ``forceCoeffs``, ``forces``, ``wallShearStress``, ``yPlus`` and surface
  sampling function objects.
* :class:`OpenFOAMRun` runs it without blocking: ``async for event in run.events()``
  yields the stages and, for every solver iteration, the residuals
  (``Ux Uy Uz p k omega`` ...) and the force coefficients (``Cl Cd Cm``).
  ``run.cancel()`` stops the whole process tree.
  Without OpenFOAM, ``OpenFOAMRun(case, geometry=geom)`` answers with the analytical panel solver.

The pieces live in :mod:`aero_structural.openfoam` (``case``, ``runner``, ``post``).
"""
from __future__ import annotations

import asyncio
import json
import os
import threading

from .conditions import FlightCondition
from .geometry import Geometry, load_geometry
from .openfoam.case import CaseSettings, write_case
from .openfoam.post import summarise
from .openfoam.runner import CoeffTail, LogStream, OpenFOAMNotFound, OpenFOAMRunner, find_openfoam

RESIDUAL_FIELDS = ("Ux", "Uy", "Uz", "p", "k", "omega")
CASE_FILES = ("system/blockMeshDict", "system/snappyHexMeshDict", "system/surfaceFeatureExtractDict",
              "system/controlDict", "system/fvSchemes", "system/fvSolution", "system/decomposeParDict",
              "constant/turbulenceProperties", "constant/triSurface/airframe.stl",
              "0/U", "0/p", "0/k", "0/omega", "0/nut")
COMPRESSIBLE_FILES = ("constant/thermophysicalProperties", "0/T", "0/alphat")


def generate_case(case_dir: str, geometry, spec=None, condition: FlightCondition | None = None,
                  settings: CaseSettings | None = None, **load_kw) -> dict:
    """Write an OpenFOAM case and return its metadata (also in ``case.json``).

    ``geometry``: assembly, ``{name: body}`` dict, CAD / STL path, patch directory or ``Geometry``.
    Give either ``spec`` (a ``SimulationSpec`` or the name of a flight envelope preset) or
    ``condition`` (+ optional ``settings``).
    """
    geom = geometry if isinstance(geometry, Geometry) else load_geometry(geometry, **load_kw)
    if spec is not None:
        from .schemas import flight_preset
        spec = flight_preset(spec) if isinstance(spec, str) else spec
        condition, settings = spec.condition(), spec.case_settings()
    if condition is None:
        raise ValueError("give spec or condition")
    return write_case(case_dir, geom, condition, settings)


class OpenFOAMRun:
    """Asynchronous run of a generated case with live telemetry.

    >>> run = OpenFOAMRun(case_dir)
    >>> async for ev in run.events():
    ...     if ev["type"] == "iteration":
    ...         print(ev["iter"], ev["residuals"]["p"], ev.get("Cd"))
    >>> run.result            # converged coefficients, as openfoam.post.summarise

    Event types: ``stage`` (stage, progress, message), ``iteration`` (iter, time, residuals, Cl, Cd,
    Cm), ``done`` (result), ``cancelled``, ``error`` (message).
    """

    def __init__(self, case_dir: str, runner: OpenFOAMRunner | None = None, mesh: bool = True,
                 geometry: Geometry | None = None):
        """``geometry`` (the model the case was written from) enables the mock fallback: without an
        OpenFOAM installation the run is answered by the analytical panel solver, with the same events
        (one ``iteration``) and a result in the same layout, marked ``fallback``."""
        self.case_dir = case_dir
        self.runner = runner or OpenFOAMRunner()
        self.mesh = mesh
        self.geometry = geometry
        self.fallback = False
        self._stop = False
        self.result = None
        self.error = None
        self.state = "idle"                  # idle | running | done | cancelled | error
        self.history = []                    # every iteration event so far
        self._thread = None
        self._sinks = []

    @property
    def available(self) -> bool:
        return self.runner.available

    # -- thread side -----------------------------------------------------------
    def _publish(self, event: dict):
        if event["type"] == "iteration":
            self.history.append(event)
        for sink in list(self._sinks):
            sink(event)

    def _work_fallback(self):
        from .panel import panel_solve
        try:
            meta = case_metadata(self.case_dir)
            c = meta["condition"]
            cond = FlightCondition(mach=c["mach"], altitude=c["altitude"], alpha=c["alpha"], beta=c["beta"],
                                   delta_t=c.get("delta_t", 0.0))
            ref = meta["reference"]
            self._publish({"type": "stage", "stage": "solve", "progress": 0.0,
                           "message": "OpenFOAM not found: analytical panel solver"})
            result, self.surface = panel_solve(self.geometry, cond, ref["area"], ref["length"], ref.get("cofr"))
            if self._stop:
                raise RuntimeError("cancelled")
            self._publish({"type": "iteration", "iter": 1, "time": 1.0, "residuals": {}, "Cd": result["Cd"],
                           "Cl": result["Cl"], "Cm": result["CmPitch"], "Cs": result.get("Cs", 0.0)})
            self.result = result
            self.state = "done"
            self._publish({"type": "done", "result": result})
        except Exception as e:               # noqa: BLE001
            if str(e) == "cancelled":
                self.state = "cancelled"
                self._publish({"type": "cancelled"})
            else:
                self.state, self.error = "error", str(e)
                self._publish({"type": "error", "message": str(e)})

    def _work(self):
        try:
            self.runner.run(
                self.case_dir, mesh=self.mesh,
                callback=lambda stage, frac, msg: self._publish(
                    {"type": "stage", "stage": stage, "progress": frac, "message": msg}),
                on_iteration=lambda rec: self._publish({"type": "iteration", **rec}))
            self.result = summarise(self.case_dir)
            self.state = "done"
            self._publish({"type": "done", "result": self.result})
        except Exception as e:               # noqa: BLE001 - delivered to the consumer as an event
            if str(e) == "cancelled":
                self.state = "cancelled"
                self._publish({"type": "cancelled"})
            else:
                self.state, self.error = "error", str(e)
                self._publish({"type": "error", "message": str(e)})

    def start(self, on_event=None) -> "OpenFOAMRun":
        """Start in a background thread; ``on_event`` is called from that thread."""
        if self.state == "running":
            raise RuntimeError("already running")
        self.fallback = not self.runner.available
        if self.fallback and self.geometry is None:
            raise OpenFOAMNotFound("OpenFOAM was not found; pass geometry=... to use the analytical fallback, "
                                   "or see OpenFOAMRunner for the ways to point at an installation")
        if on_event:
            self._sinks.append(on_event)
        self.state = "running"
        self._thread = threading.Thread(target=self._work_fallback if self.fallback else self._work, daemon=True)
        self._thread.start()
        return self

    def cancel(self):
        """Stop the meshing or solver processes.  Safe to call from any thread, more than once."""
        self._stop = True
        self.runner.cancel()

    def join(self, timeout: float | None = None):
        if self._thread:
            self._thread.join(timeout)
        return self.result

    # -- asyncio side ------------------------------------------------------------
    async def events(self):
        """Async iterator over the events of the run (starts it if needed).  Cancelling the consuming
        task cancels the run."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sink = lambda ev: loop.call_soon_threadsafe(queue.put_nowait, ev)
        self._sinks.append(sink)
        if self.state == "idle":
            self.start()
        try:
            while True:
                ev = await queue.get()
                yield ev
                if ev["type"] in ("done", "cancelled", "error"):
                    return
        except (asyncio.CancelledError, GeneratorExit):
            self.cancel()
            raise
        finally:
            if sink in self._sinks:
                self._sinks.remove(sink)

    async def run(self) -> dict:
        """Await the run; returns the result or raises."""
        async for ev in self.events():
            if ev["type"] == "error":
                raise RuntimeError(ev["message"])
            if ev["type"] == "cancelled":
                raise asyncio.CancelledError()
        return self.result


async def run_case(case_dir: str, on_event=None, runner: OpenFOAMRunner | None = None,
                   geometry: Geometry | None = None) -> dict:
    """Mesh and solve ``case_dir``; ``on_event`` (sync or async callable) receives every event.
    With ``geometry`` the analytical fallback answers when OpenFOAM is not installed."""
    run = OpenFOAMRun(case_dir, runner, geometry=geometry)
    async for ev in run.events():
        if on_event:
            out = on_event(ev)
            if asyncio.iscoroutine(out):
                await out
        if ev["type"] == "error":
            raise RuntimeError(ev["message"])
        if ev["type"] == "cancelled":
            raise asyncio.CancelledError()
    return run.result


def case_metadata(case_dir: str) -> dict:
    with open(os.path.join(case_dir, "case.json")) as f:
        return json.load(f)


__all__ = ["generate_case", "OpenFOAMRun", "run_case", "case_metadata", "OpenFOAMRunner", "OpenFOAMNotFound",
           "find_openfoam", "LogStream", "CoeffTail", "RESIDUAL_FIELDS", "CASE_FILES", "COMPRESSIBLE_FILES"]
