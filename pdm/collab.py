"""Real-time collaboration on a document: several people edit the same Part Studio or
assembly at once, see each other's cursors and selections, comment and assign tasks.

The hub is transport-agnostic: a client is anything with a ``send(event)`` callable.
``server.py`` puts it behind a WebSocket; tests and embedded use call it directly.

Edits are small operations (add / update / remove / move a feature, set a parameter...).
A client sends them with the microversion it last saw.  Operations on different things
simply both apply; for the same parameter the last writer wins and is told whom it
overwrote; an operation whose target has been deleted is rejected.  Nothing is ever locked.
"""
from __future__ import annotations

import copy
import itertools
import re
import threading

from .store import Document, MergeConflict, PdmError, apply_op, overlap, stamp, touched

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324", "#469990", "#808000"]
PRESENCE_KEYS = ("element", "cursor", "camera", "selection", "editing", "tool")
MENTION = re.compile(r"@([A-Za-z0-9_.\-]+)")


class Comments:
    """Comment threads and tasks of a document.  They belong to the document, not to a
    branch, and can be anchored to an element, a feature, a face or edge name, or a point."""

    def __init__(self, doc: Document):
        self.doc = doc

    def _new_id(self, prefix="c"):
        n = self.doc.settings.get("comment_seq", 0) + 1
        self.doc.settings["comment_seq"] = n
        return f"{prefix}{n}"

    def _get(self, cid) -> dict:
        for c in self.doc.comments:
            if c["id"] == cid:
                return c
        raise PdmError(f"no comment '{cid}'")

    def _event(self, action, c, user):
        self.doc._emit({"type": "comment", "action": action, "user": user, "comment": copy.deepcopy(c)})
        return copy.deepcopy(c)

    def add(self, user: str, text: str, element: str | None = None, anchor: dict | None = None,
            branch: str | None = None, assignee: str | None = None, due: str | None = None) -> dict:
        if not str(text).strip():
            raise PdmError("a comment needs text")
        c = {"id": self._new_id(), "author": user, "text": str(text), "time": stamp(self.doc.clock()),
             "element": element, "anchor": copy.deepcopy(anchor) if anchor else None, "branch": branch,
             "microversion": self.doc.branches.get(branch) if branch else None,
             "mentions": sorted(set(MENTION.findall(str(text)))), "replies": [], "resolved": False,
             "resolved_by": None, "task": None}
        if assignee:
            c["task"] = {"assignee": assignee, "assigned_by": user, "status": "open", "due": due, "done_by": None}
        self.doc.comments.append(c)
        return self._event("added", c, user)

    def reply(self, cid: str, user: str, text: str) -> dict:
        c = self._get(cid)
        c["replies"].append({"id": self._new_id("r"), "author": user, "text": str(text), "time": stamp(self.doc.clock()),
                             "mentions": sorted(set(MENTION.findall(str(text))))})
        return self._event("replied", c, user)

    def resolve(self, cid: str, user: str, resolved: bool = True) -> dict:
        c = self._get(cid)
        c["resolved"], c["resolved_by"] = bool(resolved), user if resolved else None
        return self._event("resolved" if resolved else "reopened", c, user)

    def assign(self, cid: str, user: str, assignee: str | None, due: str | None = None) -> dict:
        """Turn a comment into a task for ``assignee`` (None removes the task)."""
        c = self._get(cid)
        c["task"] = None if assignee is None else {"assignee": assignee, "assigned_by": user, "status": "open",
                                                   "due": due, "done_by": None}
        return self._event("assigned", c, user)

    def set_task_status(self, cid: str, user: str, status: str) -> dict:
        c = self._get(cid)
        if c["task"] is None:
            raise PdmError("this comment is not a task")
        if status not in ("open", "in_progress", "done"):
            raise PdmError("task status is open, in_progress or done")
        c["task"].update(status=status, done_by=user if status == "done" else None)
        if status == "done":
            c["resolved"], c["resolved_by"] = True, user
        return self._event("task", c, user)

    def delete(self, cid: str, user: str):
        c = self._get(cid)
        if c["author"] != user:
            raise PdmError("only the author can delete a comment")
        self.doc.comments.remove(c)
        self._event("deleted", c, user)

    def list(self, element: str | None = None, resolved: bool | None = None, feature: str | None = None) -> list:
        out = []
        for c in self.doc.comments:
            if element is not None and c["element"] != element:
                continue
            if resolved is not None and c["resolved"] != resolved:
                continue
            if feature is not None and (c["anchor"] or {}).get("feature") != feature:
                continue
            out.append(copy.deepcopy(c))
        return out

    def tasks(self, assignee: str | None = None, status: str | None = None) -> list:
        return [copy.deepcopy(c) for c in self.doc.comments if c["task"]
                and (assignee is None or c["task"]["assignee"] == assignee)
                and (status is None or c["task"]["status"] == status)]

    def inbox(self, user: str) -> list:
        """Open threads that mention the user or are assigned to them."""
        out = []
        for c in self.doc.comments:
            if c["resolved"]:
                continue
            mentioned = user in c["mentions"] or any(user in r["mentions"] for r in c["replies"])
            mine = c["task"] and c["task"]["assignee"] == user and c["task"]["status"] != "done"
            if mentioned or mine:
                out.append(copy.deepcopy(c))
        return out


class Hub:
    """Live session of one document."""

    def __init__(self, doc: Document, regenerate: bool = True):
        self.doc = doc
        self.comments = Comments(doc)
        self.regenerate = regenerate
        self.clients: dict[str, dict] = {}
        self._ids = itertools.count(1)
        self._origin = None          # client whose submit is being committed
        self.lock = threading.RLock()   # one request at a time; transports may call from threads
        doc.listeners.append(self._on_document_event)

    def close(self):
        if self._on_document_event in self.doc.listeners:
            self.doc.listeners.remove(self._on_document_event)

    # -- clients ----------------------------------------------------------------
    def join(self, user: str, branch: str = "main", send=None) -> dict:
        """Connect a user.  Returns the session: client id, colour, head microversion, the
        other people present, and open comments."""
        head = self.doc._branch(branch)
        cid = f"client{next(self._ids)}"
        used = {c["color"] for c in self.clients.values()}
        color = next((c for c in COLORS if c not in used), COLORS[len(self.clients) % len(COLORS)])
        self.clients[cid] = {"id": cid, "user": user, "branch": branch, "color": color, "send": send, "presence": {},
                             "outbox": []}
        self._broadcast({"type": "joined", "client": cid, "user": user, "color": color, "branch": branch}, skip=cid)
        return {"client": cid, "user": user, "color": color, "branch": branch, "microversion": head,
                "elements": self.doc.elements(branch), "people": self.people(skip=cid),
                "comments": self.comments.list(resolved=False)}

    def leave(self, client: str):
        c = self.clients.pop(client, None)
        if c:
            self._broadcast({"type": "left", "client": client, "user": c["user"]})

    def people(self, branch: str | None = None, skip: str | None = None) -> list:
        return [{"client": c["id"], "user": c["user"], "color": c["color"], "branch": c["branch"],
                 "presence": copy.deepcopy(c["presence"])}
                for c in self.clients.values() if c["id"] != skip and (branch is None or c["branch"] == branch)]

    def _client(self, client: str) -> dict:
        if client not in self.clients:
            raise PdmError("not connected")
        return self.clients[client]

    def _deliver(self, c: dict, event: dict):
        if c["send"] is not None:
            c["send"](copy.deepcopy(event))
        else:
            c["outbox"].append(copy.deepcopy(event))

    def _broadcast(self, event: dict, branch: str | None = None, skip: str | None = None):
        for c in list(self.clients.values()):
            if c["id"] != skip and (branch is None or c["branch"] == branch):
                self._deliver(c, event)

    def poll(self, client: str) -> list:
        """Events queued for a client that joined without a ``send`` callable."""
        c = self._client(client)
        out, c["outbox"] = c["outbox"], []
        return out

    # -- editing ------------------------------------------------------------------
    def submit(self, client: str, operations, base: str | None = None, description: str | None = None,
               strict: bool = False) -> dict:
        """Apply a client's operations to its branch.

        ``base`` is the microversion the client had when it made the edit.  If others have
        committed since, the operations are applied on top of theirs.  Returns
        {status: "applied", microversion, concurrent, overwrote} or {status: "rejected", reason,
        microversion}; a rejected client reloads and retries.  With ``strict`` an edit that
        would overwrite someone else's concurrent change to the same value is rejected instead."""
        c = self._client(client)
        branch = c["branch"]
        oplist = [operations] if isinstance(operations, dict) else list(operations)
        head = self.doc._branch(branch)
        between, overwrote = [], []
        if base is not None and base != head:
            if base not in self.doc.ancestors(head):
                return {"status": "rejected", "reason": "unknown base microversion; reload", "microversion": head}
            cid = head
            while cid != base:
                rec = self.doc.commits[cid]
                between.append(rec)
                if not rec["parents"] or base not in self.doc.ancestors(rec["parents"][0]):
                    break
                cid = rec["parents"][0]
            mine = set().union(*[touched(op) for op in oplist]) if oplist else set()
            for rec in between:
                if rec["author"] == c["user"]:
                    continue
                theirs = set().union(*[touched(op) for op in rec["ops"]]) if rec["ops"] else set()
                if theirs and overlap(mine, theirs) and rec["author"] not in overwrote:
                    overwrote.append(rec["author"])
            if overwrote and strict:
                return {"status": "rejected", "reason": f"{', '.join(overwrote)} changed the same thing; review and retry",
                        "microversion": head, "conflicts_with": overwrote}
        self._origin = client
        try:
            new = self.doc.apply(branch, oplist, c["user"], description)
        except (PdmError, KeyError, TypeError) as e:
            return {"status": "rejected", "reason": str(e), "microversion": head}
        finally:
            self._origin = None
        return {"status": "applied", "microversion": new, "concurrent": len(between), "overwrote": overwrote}

    def _status(self, branch: str, ops: list, reload: bool) -> dict:
        """Regeneration summary of the Part Studios an edit touched (uses the incremental cache)."""
        out = {}
        tree = self.doc.commits[self.doc.branches[branch]]["tree"]
        targets = [el for el in tree if tree[el]["type"] == "partstudio"] if reload else \
            list(dict.fromkeys(op.get("element") for op in ops))
        for el in targets:
            if el in tree and tree[el]["type"] == "partstudio":
                try:
                    res = self.doc.regenerate(branch, el)
                    out[el] = {"ok": res.ok, "errors": res.errors(), "bodies": list(res.bodies)}
                except Exception as e:      # a broken edit must not break the session
                    out[el] = {"ok": False, "errors": {"$document": str(e)}, "bodies": []}
        return out

    def _on_document_event(self, event: dict):
        if event["type"] == "commit":
            out = {**event, "client": self._origin}
            if self.regenerate:
                out["status"] = self._status(event["branch"], event["ops"], bool(event.get("reload")))
            self._broadcast(out, branch=event["branch"], skip=self._origin)
            if self._origin in self.clients and self.regenerate:
                self._deliver(self.clients[self._origin], {"type": "status", "microversion": event["microversion"],
                                                           "status": out["status"]})
        else:
            self._broadcast(event)

    def switch_branch(self, client: str, branch: str) -> dict:
        c = self._client(client)
        head = self.doc._branch(branch)
        c["branch"], c["presence"] = branch, {}
        self._broadcast({"type": "presence", "client": client, "user": c["user"], "color": c["color"],
                         "branch": branch, "presence": {}}, skip=client)
        return {"branch": branch, "microversion": head, "elements": self.doc.elements(branch),
                "people": self.people(branch, skip=client)}

    # -- presence -----------------------------------------------------------------
    def presence(self, client: str, **state) -> dict:
        """Update what a user is doing: ``element`` (open tab), ``cursor`` (3D point or sketch
        point), ``camera``, ``selection`` (face / edge / feature names), ``editing`` (feature id
        with an open dialog), ``tool``.  Sent to everyone on the same branch."""
        c = self._client(client)
        bad = [key for key in state if key not in PRESENCE_KEYS]
        if bad:
            raise PdmError(f"unknown presence field '{bad[0]}'")
        for key, v in state.items():
            if v is None:
                c["presence"].pop(key, None)
            else:
                c["presence"][key] = copy.deepcopy(v)
        also = [o["user"] for o in self.clients.values() if o["id"] != client and o["branch"] == c["branch"]
                and c["presence"].get("editing") is not None
                and o["presence"].get("editing") == c["presence"].get("editing")
                and o["presence"].get("element") == c["presence"].get("element")]
        self._broadcast({"type": "presence", "client": client, "user": c["user"], "color": c["color"],
                         "branch": c["branch"], "presence": copy.deepcopy(c["presence"])}, branch=c["branch"], skip=client)
        return {"also_editing": also}

    # -- message protocol (one JSON object in, one out) -----------------------------
    def handle(self, client: str, message: dict) -> dict:
        """Dispatch a client message {"type": ..., "request": id, ...}.  Errors come back as
        {"type": "error", "reason": ...}; nothing raises."""
        req = message.get("request")
        try:
            with self.lock:
                body = self._dispatch(client, message)
        except (PdmError, KeyError, TypeError, ValueError) as e:
            return {"type": "error", "request": req, "reason": str(e) or type(e).__name__}
        return {"type": "reply", "request": req, **(body or {})}

    def _dispatch(self, client: str, m: dict):
        c = self._client(client)
        user, kind = c["user"], m.get("type")
        if kind == "submit":
            return self.submit(client, m["ops"], m.get("base"), m.get("description"), bool(m.get("strict")))
        if kind == "presence":
            return self.presence(client, **(m.get("state") or {}))
        if kind == "branch":
            return self.switch_branch(client, m["branch"])
        if kind == "people":
            return {"people": self.people(c["branch"], skip=client)}
        if kind == "history":
            return {"history": self.doc.history(m.get("ref") or c["branch"], m.get("limit", 50))}
        if kind == "data":
            return {"element": m["element"], "microversion": self.doc.resolve(m.get("ref") or c["branch"]),
                    "data": self.doc.data(m.get("ref") or c["branch"], m["element"])}
        if kind == "create_version":
            return {"version": self.doc.create_version(m["name"], m.get("ref") or c["branch"], user, m.get("description", ""))}
        if kind == "create_branch":
            return {"branch": self.doc.create_branch(m["name"], m.get("ref") or c["branch"], user)}
        if kind == "diff":
            return {"diff": self.doc.diff(m["from"], m["to"])}
        if kind == "merge":
            try:
                return {"merge": self.doc.merge(m["source"], m.get("target") or c["branch"], user, m.get("resolve"),
                                                dry_run=bool(m.get("dry_run")))}
            except MergeConflict as e:
                return {"merge": {"status": "conflicts", "conflicts": e.conflicts}}
        if kind == "restore":
            return {"microversion": self.doc.restore(c["branch"], m["ref"], user)}
        if kind == "comment":
            return {"comment": self.comments.add(user, m["text"], m.get("element"), m.get("anchor"), c["branch"],
                                                 m.get("assignee"), m.get("due"))}
        if kind == "reply":
            return {"comment": self.comments.reply(m["comment"], user, m["text"])}
        if kind == "resolve":
            return {"comment": self.comments.resolve(m["comment"], user, m.get("resolved", True))}
        if kind == "assign":
            return {"comment": self.comments.assign(m["comment"], user, m.get("assignee"), m.get("due"))}
        if kind == "task":
            return {"comment": self.comments.set_task_status(m["comment"], user, m["status"])}
        if kind == "comments":
            return {"comments": self.comments.list(m.get("element"), m.get("resolved"), m.get("feature"))}
        if kind == "tasks":
            return {"tasks": self.comments.tasks(m.get("assignee"), m.get("status"))}
        if kind == "inbox":
            return {"inbox": self.comments.inbox(user)}
        raise PdmError(f"unknown message type '{kind}'")


__all__ = ["Hub", "Comments", "apply_op"]
