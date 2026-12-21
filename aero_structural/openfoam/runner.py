"""Run a generated case: native OpenFOAM, a sourced bashrc, or a Docker image."""
from __future__ import annotations

import glob
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time


class OpenFOAMNotFound(RuntimeError):
    pass


_BASHRC_GLOBS = ["/usr/lib/openfoam/openfoam*/etc/bashrc", "/opt/openfoam*/etc/bashrc",
                 "/opt/OpenFOAM/OpenFOAM-*/etc/bashrc", os.path.expanduser("~/OpenFOAM/OpenFOAM-*/etc/bashrc"),
                 "/usr/share/openfoam/etc/bashrc"]


def find_openfoam() -> dict:
    """Locate an OpenFOAM installation.  Honours $AERO_OPENFOAM_BASHRC and $AERO_OPENFOAM_DOCKER."""
    env_rc = os.environ.get("AERO_OPENFOAM_BASHRC")
    if env_rc and os.path.exists(env_rc):
        return {"mode": "bashrc", "bashrc": env_rc}
    if os.environ.get("AERO_OPENFOAM_DOCKER"):
        return {"mode": "docker", "image": os.environ["AERO_OPENFOAM_DOCKER"]}
    if shutil.which("simpleFoam") and shutil.which("snappyHexMesh") and os.environ.get("WM_PROJECT_DIR"):
        return {"mode": "native"}
    for pat in _BASHRC_GLOBS:
        hits = sorted(glob.glob(pat))
        if hits:
            return {"mode": "bashrc", "bashrc": hits[-1]}
    if shutil.which("docker"):
        return {"mode": "docker", "image": "opencfd/openfoam-default:latest"}
    return {"mode": "none"}


class LogStream:
    """Incremental parser of a solver log: yields one record per finished iteration."""

    _RES = re.compile(r"Solving for (\w+), Initial residual = ([\d.eE+-]+)")
    _TIME = re.compile(r"^Time = (\S+)")

    def __init__(self):
        self._buf = ""
        self._iter = None
        self._time = 0.0
        self._count = 0
        self._res = {}

    def feed(self, text: str) -> list:
        self._buf += text
        lines = self._buf.split("\n")
        self._buf = lines.pop()
        out = []
        for line in lines:
            m = self._TIME.match(line)
            if m:
                if self._iter is not None and self._res:
                    out.append({"iter": self._iter, "time": self._time, "residuals": self._res})
                try:
                    self._time = float(m.group(1).rstrip("s"))
                    self._count += 1
                    self._iter = self._count
                except ValueError:
                    self._iter = None
                self._res = {}
                continue
            m = self._RES.search(line)
            if m and m.group(1) not in self._res:
                self._res[m.group(1)] = float(m.group(2))
        return out

    def flush(self) -> list:
        out = ([{"iter": self._iter, "time": self._time, "residuals": self._res}]
               if self._iter is not None and self._res else [])
        self._iter, self._res = None, {}
        return out


class CoeffTail:
    """Follows ``postProcessing/forceCoeffs/*/coefficient.dat`` while the solver writes it."""

    KEYS = {"Cd": "Cd", "Cl": "Cl", "CmPitch": "Cm", "Cm": "Cm", "Cs": "Cs"}

    def __init__(self, case_dir: str):
        self.case_dir = case_dir
        self._file = None
        self._buf = ""
        self._cols = None
        self.rows = []                       # dicts {"time", "Cd", "Cl", "Cm", ...} in file order

    def poll(self) -> None:
        if self._file is None:
            hits = glob.glob(os.path.join(self.case_dir, "postProcessing", "forceCoeffs", "*", "coefficient*.dat"))
            hits += glob.glob(os.path.join(self.case_dir, "postProcessing", "forceCoeffs", "*", "forceCoeffs*.dat"))
            if not hits:
                return
            self._file = open(max(hits, key=os.path.getmtime), "r", errors="ignore")
        self._buf += self._file.read()
        lines = self._buf.split("\n")
        self._buf = lines.pop()
        for line in lines:
            if line.startswith("#"):
                names = line[1:].split()
                if names[:1] == ["Time"]:
                    self._cols = names
                continue
            vals = line.split()
            if not vals or self._cols is None:
                continue
            try:
                row = {"time": float(vals[0])}
                for name, v in zip(self._cols[1:], vals[1:]):
                    if name in self.KEYS:
                        row[self.KEYS[name]] = float(v)
                self.rows.append(row)
            except ValueError:
                continue

    def close(self):
        if self._file:
            self._file.close()


class OpenFOAMRunner:
    """Executes the meshing and solver steps and reports progress.

    ``callback(stage, fraction, message)`` is called from the running thread.
    """

    def __init__(self, mode: str | None = None, bashrc: str | None = None, image: str | None = None,
                 allow_root: bool | None = None):
        found = find_openfoam()
        self.mode = mode or found["mode"]
        self.bashrc = bashrc or found.get("bashrc")
        self.image = image or found.get("image") or "opencfd/openfoam-default:latest"
        self.allow_root = (os.geteuid() == 0) if allow_root is None else allow_root
        self._proc = None
        self._cancel = False

    @property
    def available(self) -> bool:
        return self.mode != "none"

    def _argv(self, case_dir: str, command: str):
        if self.mode == "native":
            return ["bash", "-c", command]
        if self.mode == "bashrc":
            return ["bash", "-c", f"source {shlex.quote(self.bashrc)} >/dev/null 2>&1; {command}"]
        if self.mode == "docker":
            self._container = f"aero_{os.getpid()}_{int(time.time() * 1000) % 10 ** 9}"
            return ["docker", "run", "--rm", "--name", self._container, "-v",
                    f"{os.path.abspath(case_dir)}:/case", "-w", "/case",
                    self.image, "bash", "-lc", command]
        raise OpenFOAMNotFound(
            "OpenFOAM was not found. Install OpenFOAM.com v1912 or later, set AERO_OPENFOAM_BASHRC to its "
            "etc/bashrc, or set AERO_OPENFOAM_DOCKER to an image name. The generated case can also be run "
            "elsewhere with ./Allrun.")

    def cancel(self, grace: float = 5.0):
        """Stop the run: the whole process group (shell, mpirun, solver ranks) gets SIGTERM, then
        SIGKILL after ``grace`` seconds.  ``run`` then raises ``RuntimeError("cancelled")``."""
        self._cancel = True
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        if self.mode == "docker" and getattr(self, "_container", None):
            subprocess.run(["docker", "kill", self._container], capture_output=True)
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.send_signal(sig)
                except ProcessLookupError:
                    return
            try:
                proc.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def _run(self, case_dir, name, command, callback=None, stage=None, total_iter=None, on_iteration=None,
             end_time=None):
        log = os.path.join(case_dir, f"log.{name}")
        stream = LogStream() if total_iter else None
        coeffs = CoeffTail(case_dir) if total_iter else None
        pending = []                          # log records waiting for their coefficient row
        sent = [0]

        def emit(rec):
            if on_iteration:
                on_iteration(rec)
            if callback and end_time:
                callback(stage, min(rec["time"] / end_time, 1.0),
                         f"step {rec['iter']}, t = {rec['time']:.3g} of {end_time:.3g} s")
            elif callback:
                callback(stage, min(rec["iter"] / total_iter, 1.0), f"iteration {rec['iter']} of {total_iter}")

        def pump(f, final=False):
            chunk = f.read()
            if chunk:
                pending.extend(stream.feed(chunk.decode("ascii", "ignore")))
            if final:
                pending.extend(stream.flush())
            coeffs.poll()
            # the n-th solver iteration pairs with the n-th coefficient row
            while pending and (sent[0] < len(coeffs.rows) or final):
                rec = pending.pop(0)
                if sent[0] < len(coeffs.rows):
                    rec.update({k: v for k, v in coeffs.rows[sent[0]].items() if k != "time"})
                sent[0] += 1
                emit(rec)
        with open(log, "w") as lf:
            self._proc = subprocess.Popen(self._argv(case_dir, command), cwd=case_dir, stdout=lf,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            if self._cancel:                  # cancelled between two steps
                self.cancel()
            with open(log, "rb") as rf:
                while self._proc.poll() is None:
                    time.sleep(0.25)
                    if stream:
                        pump(rf)
                if stream:
                    lf.flush()
                    time.sleep(0.05)
                    pump(rf, final=True)
                    coeffs.close()
        rc = self._proc.returncode
        if self._cancel:
            raise RuntimeError("cancelled")
        if rc != 0:
            with open(log, errors="ignore") as f:
                tail = "".join(f.readlines()[-25:])
            raise RuntimeError(f"{name} failed (exit {rc}). Last lines of log.{name}:\n{tail}")
        return log

    def run(self, case_dir: str, callback=None, mesh: bool = True, solve: bool = True,
            on_iteration=None) -> dict:
        """Mesh and solve.  ``callback(stage, fraction, message)`` reports progress and
        ``on_iteration({"iter": n, "residuals": {...}})`` streams the residuals while the solver runs."""
        if not self.available:
            self._argv(case_dir, "")
        self._cancel = False
        with open(os.path.join(case_dir, "case.json")) as f:
            meta = json.load(f)
        cb = callback or (lambda *a: None)
        t0 = time.time()
        timing = {}

        def step(name, command, stage, frac, **kw):
            if self._cancel:
                raise RuntimeError("cancelled")
            cb(stage, frac, name)
            t = time.time()
            self._run(case_dir, name, command, stage=stage, **kw)
            timing[name] = time.time() - t

        if mesh:
            step("surfaceFeatureExtract", "surfaceFeatureExtract", "mesh", 0.0)
            step("blockMesh", "blockMesh", "mesh", 0.05)
            step("snappyHexMesh", "snappyHexMesh -overwrite", "mesh", 0.1)
            try:
                step("checkMesh", "checkMesh -latestTime", "mesh", 0.95)
            except RuntimeError:
                if self._cancel:
                    raise
        if solve:
            solver = meta["solver"]
            n = int(meta.get("n_procs", 1))
            if n > 1:
                step("decomposePar", "decomposePar -force", "solve", 0.0)
                root = " --allow-run-as-root" if self.allow_root and self.mode != "docker" else ""
                cmd = f"mpirun{root} --oversubscribe -np {n} {solver} -parallel"
            else:
                cmd = solver
            step(solver, cmd, "solve", 0.0, callback=cb, total_iter=meta["iterations"], on_iteration=on_iteration,
                 end_time=meta["end_time"] if meta.get("transient") else None)
        cb("done", 1.0, "finished")
        timing["total"] = time.time() - t0
        with open(os.path.join(case_dir, "timing.json"), "w") as f:
            json.dump(timing, f)
        return timing
