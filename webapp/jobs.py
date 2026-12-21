"""Single-worker background job queue for long JAX / OCC computations.

One job runs at a time (the solver already uses every core / the GPU);
others wait in FIFO order. Clients poll ``GET /api/jobs/{id}``.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    fn: Callable[["Job"], Any] = field(repr=False)
    status: str = "queued"  # queued | running | done | error | cancelled
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    progress: List[dict] = field(default_factory=list)
    log: List[str] = field(default_factory=list)
    result: Any = None
    error: Optional[str] = None
    cancel_requested: bool = False

    # called from the worker
    def emit(self, msg: str) -> None:
        self.log.append(str(msg))
        del self.log[:-500]

    def report(self, rec: dict) -> None:
        if self.cancel_requested:
            raise JobCancelled()
        self.progress.append(rec)

    def check_cancel(self) -> None:
        if self.cancel_requested:
            raise JobCancelled()

    def to_dict(self, since: int = 0) -> dict:
        return dict(
            id=self.id, kind=self.kind, params=self.params, status=self.status,
            created=self.created, started=self.started, finished=self.finished,
            elapsed=((self.finished or time.time()) - self.started) if self.started else 0.0,
            progress=self.progress[since:], n_progress=len(self.progress),
            log=self.log[-50:], result=self.result if self.status == "done" else None, error=self.error,
        )


class JobManager:
    def __init__(self, keep: int = 200):
        self.jobs: Dict[str, Job] = {}
        self._q: "queue.Queue[Job]" = queue.Queue()
        self._keep = keep
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, name="nurbs-cad-worker", daemon=True)
        self._worker.start()

    def submit(self, kind: str, params: dict, fn: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=params, fn=fn)
        with self._lock:
            self.jobs[job.id] = job
            if len(self.jobs) > self._keep:
                for jid in [j.id for j in self.jobs.values() if j.status in ("done", "error", "cancelled")]:
                    if len(self.jobs) <= self._keep:
                        break
                    del self.jobs[jid]
        self._q.put(job)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> Optional[Job]:
        job = self.jobs.get(job_id)
        if job is not None and job.status in ("queued", "running"):
            job.cancel_requested = True
        return job

    def wait(self, job_id: str, timeout: float = 600.0) -> Job:
        """Block until the job finishes (tests / scripting)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            j = self.jobs[job_id]
            if j.status in ("done", "error", "cancelled"):
                return j
            time.sleep(0.05)
        raise TimeoutError(job_id)

    def _run(self):
        while True:
            job = self._q.get()
            if job.cancel_requested:
                job.status, job.finished = "cancelled", time.time()
                continue
            job.status, job.started = "running", time.time()
            try:
                job.result = job.fn(job)
                job.status = "done"
            except JobCancelled:
                job.status = "cancelled"
                job.emit("cancelled")
            except Exception as e:  # report to the client, keep the worker alive
                job.status = "error"
                job.error = f"{type(e).__name__}: {e}"
                job.emit(traceback.format_exc(limit=6))
            finally:
                job.finished = time.time()
