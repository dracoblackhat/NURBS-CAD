"""WebSocket front end of the collaboration hub (needs starlette and an ASGI server).

    uvicorn "pdm.server:create_app" --factory          # serves the documents in $NURBS_CAD_DATA/documents

Protocol: connect to ``/ws/<document id>?user=<name>&branch=<branch>``.  The first message
from the server is the session ({"type": "session", ...}).  After that the client sends the
JSON messages understood by ``Hub.handle`` (submit, presence, comment, ...), each answered by
a {"type": "reply" | "error", "request": <id>} message, and receives events (commit,
presence, comment, joined, left, version, release) as other people work.

Identity is whatever the connection claims: put this behind the platform's authentication.
"""
from __future__ import annotations

import asyncio
import os

from .collab import Hub
from .store import Document, PdmError


class Sessions:
    """Documents kept open on the server, each with one hub, saved after every change."""

    def __init__(self, directory: str | None = None):
        self.directory = directory
        self.hubs: dict[str, Hub] = {}
        if directory and os.path.isdir(directory):
            for fn in sorted(os.listdir(directory)):
                if fn.endswith(".doc.json"):
                    self.add(Document.load(os.path.join(directory, fn)))

    def add(self, doc: Document) -> Hub:
        hub = self.hubs[doc.id] = Hub(doc)
        if self.directory:
            os.makedirs(self.directory, exist_ok=True)
            path = os.path.join(self.directory, f"{doc.id}.doc.json")
            doc.listeners.append(lambda event, d=doc, p=path: d.save(p))
            doc.save(path)
        return hub

    def hub(self, doc_id: str) -> Hub:
        if doc_id not in self.hubs:
            raise PdmError(f"no document '{doc_id}'")
        return self.hubs[doc_id]


def create_app(sessions: Sessions | None = None):
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route, WebSocketRoute
    from starlette.websockets import WebSocketDisconnect

    if sessions is None:
        root = os.environ.get("NURBS_CAD_DATA")
        sessions = Sessions(os.path.join(root, "documents") if root else None)

    async def documents(request):
        return JSONResponse([{"id": h.doc.id, "name": h.doc.name, "branches": list(h.doc.branches),
                              "versions": list(h.doc.versions), "people": len(h.clients)}
                             for h in sessions.hubs.values()])

    async def socket(ws):
        await ws.accept()
        try:
            hub = sessions.hub(ws.path_params["doc"])
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def join():
                with hub.lock:
                    return hub.join(ws.query_params.get("user") or "anonymous", ws.query_params.get("branch") or "main",
                                    send=lambda event: loop.call_soon_threadsafe(queue.put_nowait, event))
            session = await asyncio.to_thread(join)
        except PdmError as e:
            await ws.send_json({"type": "error", "reason": str(e)})
            await ws.close()
            return
        client = session["client"]
        await ws.send_json({"type": "session", **session})

        async def pump():
            while True:
                await ws.send_json(await queue.get())
        writer = asyncio.create_task(pump())
        try:
            while True:
                message = await ws.receive_json()
                if not isinstance(message, dict):
                    queue.put_nowait({"type": "error", "reason": "messages are JSON objects"})
                    continue
                # geometry work runs off the event loop so other people's cursors keep moving
                queue.put_nowait(await asyncio.to_thread(hub.handle, client, message))
        except (WebSocketDisconnect, ValueError):
            pass
        finally:
            writer.cancel()

            def leave():
                with hub.lock:
                    hub.leave(client)
            await asyncio.to_thread(leave)

    app = Starlette(routes=[Route("/documents", documents), WebSocketRoute("/ws/{doc}", socket)])
    app.state.sessions = sessions
    return app
