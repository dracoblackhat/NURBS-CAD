"""Release management: part numbers and revisions, release candidates with an approval
workflow, an audit trail, and bills of materials generated from assemblies.

A release always points at an immutable version of the document, so what was approved can
never change afterwards.
"""
from __future__ import annotations

import copy
import csv
import io

from .store import Document, PdmError, stamp

STATES = ("draft", "pending", "released", "rejected", "withdrawn", "obsolete")
# ASME Y14.35 leaves out the letters that are easily misread
SKIPPED_LETTERS = "IOQSXZ"
DEFAULT_WORKFLOW = {"approvers": [], "required": "all", "allow_self_approval": False,
                    "require_clean_regeneration": True, "require_released_children": False}


class RevisionScheme:
    """Sequence of revision labels.

    ``alpha``: A, B, C ... (without I, O, Q, S, X, Z), then AA, AB ...
    ``numeric``: 1, 2, 3 ... (``start``, zero-padded to ``width``)
    ``custom``: an explicit list of labels."""

    def __init__(self, kind: str = "alpha", start: int = 1, width: int = 0, labels: list | None = None,
                 skip: str = SKIPPED_LETTERS):
        if kind not in ("alpha", "numeric", "custom"):
            raise PdmError(f"unknown revision scheme '{kind}'")
        if kind == "custom" and not labels:
            raise PdmError("a custom scheme needs labels")
        self.kind, self.start, self.width, self.labels = kind, int(start), int(width), list(labels or [])
        self.letters = [ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in skip]

    def to_dict(self):
        return {"kind": self.kind, "start": self.start, "width": self.width, "labels": self.labels,
                "skip": "".join(ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in self.letters)}

    @classmethod
    def from_dict(cls, d):
        return cls(d.get("kind", "alpha"), d.get("start", 1), d.get("width", 0), d.get("labels"), d.get("skip", SKIPPED_LETTERS))

    def index(self, label: str) -> int:
        """Position of a label in the sequence (0-based); raises if it is not part of the scheme."""
        if self.kind == "numeric":
            if not str(label).isdigit() or int(label) < self.start:
                raise PdmError(f"'{label}' is not a revision of this numeric scheme")
            return int(label) - self.start
        if self.kind == "custom":
            if label not in self.labels:
                raise PdmError(f"'{label}' is not a revision of this scheme")
            return self.labels.index(label)
        n, base = 0, len(self.letters)
        if not label or any(ch not in self.letters for ch in label):
            raise PdmError(f"'{label}' is not a revision of this scheme")
        for ch in label:
            n = n * base + self.letters.index(ch) + 1
        return n - 1

    def label(self, index: int) -> str:
        if self.kind == "numeric":
            return str(self.start + index).zfill(self.width)
        if self.kind == "custom":
            if index >= len(self.labels):
                raise PdmError("the custom revision scheme has no more labels")
            return self.labels[index]
        n, base, out = index + 1, len(self.letters), ""
        while n > 0:
            n, r = divmod(n - 1, base)
            out = self.letters[r] + out
        return out

    def first(self) -> str:
        return self.label(0)

    def next(self, current: str | None) -> str:
        return self.first() if current is None else self.label(self.index(current) + 1)


class Releases:
    def __init__(self, doc: Document, scheme: RevisionScheme | None = None, workflow: dict | None = None):
        self.doc = doc
        cfg = doc.settings.setdefault("release", {"scheme": RevisionScheme().to_dict(), "workflow": dict(DEFAULT_WORKFLOW)})
        if scheme is not None:
            cfg["scheme"] = scheme.to_dict()
        if workflow is not None:
            unknown = [key for key in workflow if key not in DEFAULT_WORKFLOW]
            if unknown:
                raise PdmError(f"unknown workflow setting '{unknown[0]}'")
            cfg["workflow"] = {**DEFAULT_WORKFLOW, **cfg.get("workflow", {}), **workflow}

    @property
    def scheme(self) -> RevisionScheme:
        return RevisionScheme.from_dict(self.doc.settings["release"]["scheme"])

    @property
    def workflow(self) -> dict:
        return {**DEFAULT_WORKFLOW, **self.doc.settings["release"].get("workflow", {})}

    # -- helpers ------------------------------------------------------------------
    def _log(self, user, action, release=None, **detail):
        entry = {"time": stamp(self.doc.clock()), "user": user, "action": action, "release": release, **detail}
        self.doc.audit.append(entry)
        return entry

    def get(self, rid: str) -> dict:
        for r in self.doc.releases:
            if r["id"] == rid or r["name"] == rid:
                return r
        raise PdmError(f"no release '{rid}'")

    def _emit(self, action, r, user):
        self.doc._emit({"type": "release", "action": action, "user": user, "release": copy.deepcopy(r)})

    def _taken(self, part_number: str) -> list:
        """Revisions of a part number that are released or waiting for approval."""
        out = [e["revision"] for e in self.doc.revisions.get(part_number, [])]
        for r in self.doc.releases:
            if r["state"] in ("draft", "pending"):
                out += [i["revision"] for i in r["items"] if i["part_number"] == part_number]
        return out

    def next_revision(self, part_number: str) -> str:
        taken = self._taken(part_number)
        scheme = self.scheme
        return scheme.next(max(taken, key=scheme.index) if taken else None)

    def revision_history(self, part_number: str) -> list:
        return copy.deepcopy(self.doc.revisions.get(part_number, []))

    def latest(self, part_number: str) -> dict | None:
        live = [e for e in self.doc.revisions.get(part_number, []) if e["state"] == "released"]
        return copy.deepcopy(live[-1]) if live else None

    def _revision_at(self, part_number: str, commit: str) -> dict | None:
        """The released revision of a part number that this microversion is or descends from."""
        ancestors = self.doc.ancestors(commit)
        hits = [e for e in self.doc.revisions.get(part_number, []) if e["microversion"] in ancestors]
        return hits[-1] if hits else None

    # -- bill of materials ----------------------------------------------------------
    def bom(self, ref: str, element: str) -> dict:
        """Bill of materials of an assembly at a reference: one row per distinct part with
        part number, revision, description, material, quantity and mass, plus totals."""
        asm = self.doc.assembly(ref, element)
        commit = self.doc.resolve(ref)
        info = asm.solve()
        masses = {r["id"]: r for r in asm.mass_properties()["instances"]}
        groups = {}
        for inst in asm._active():
            src = inst["source"]
            geom = asm._geometry(inst)
            if "standard" in src:
                des = geom["standard"]["designation"]
                key = ("standard", des)
                row = {"part_number": des, "revision": "", "description": des, "material": geom["standard"].get("material", ""),
                       "standard": True, "element": None, "body": None, "configuration": None, "state": "standard"}
            else:
                el = getattr(asm, "links", {}).get(src["studio"])
                body = geom["body"]
                key = (src["studio"], body, str(src.get("configuration")))
                props = self.doc.properties(ref, el, body) if el else {}
                pn = props.get("part_number") or ""
                rev = self._revision_at(pn, commit) if pn else None
                row = {"part_number": pn, "revision": rev["revision"] if rev else "",
                       "description": props.get("description") or f"{src['studio']} / {body}",
                       "material": props.get("material", ""), "standard": False, "element": el, "body": body,
                       "configuration": src.get("configuration"),
                       "state": "released" if rev and rev["state"] == "released" else (rev["state"] if rev else "unreleased")}
                if props.get("density"):                                   # kg/m^3 from the part's properties
                    masses[inst["id"]] = {**masses[inst["id"]],
                                          "mass": masses[inst["id"]]["volume"] * 1e-9 * float(props["density"])}
            g = groups.setdefault(key, {**row, "quantity": 0, "unit_mass_kg": masses[inst["id"]]["mass"], "instances": []})
            g["quantity"] += 1
            g["instances"].append(inst["id"])
        rows = sorted(groups.values(), key=lambda r: (r["standard"], r["part_number"] or "~", r["description"]))
        for n, r in enumerate(rows, 1):
            r["item"] = n
            r["total_mass_kg"] = r["unit_mass_kg"] * r["quantity"]
        props = self.doc.properties(ref, element)
        return {"assembly": element, "part_number": props.get("part_number", ""), "reference": ref, "microversion": commit,
                "rows": rows, "total_quantity": sum(r["quantity"] for r in rows),
                "total_mass_kg": sum(r["total_mass_kg"] for r in rows), "solved": bool(info.ok),
                "missing_part_numbers": [r["description"] for r in rows if not r["part_number"]]}

    @staticmethod
    def bom_csv(bom: dict) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["Item", "Part number", "Revision", "Description", "Material", "Quantity", "Unit mass (kg)",
                    "Total mass (kg)", "State"])
        for r in bom["rows"]:
            w.writerow([r["item"], r["part_number"], r["revision"], r["description"], r["material"], r["quantity"],
                        f"{r['unit_mass_kg']:.6f}", f"{r['total_mass_kg']:.6f}", r["state"]])
        w.writerow(["", "", "", "Total", "", bom["total_quantity"], "", f"{bom['total_mass_kg']:.6f}", ""])
        return buf.getvalue()

    # -- release candidates ------------------------------------------------------------
    def create(self, name: str, items: list, ref: str = "main", author: str = "system", approvers: list | None = None,
               notes: str = "", submit: bool = True) -> dict:
        """Create a release candidate for ``items`` ([{element, body?, configuration?, revision?}]).

        ``ref`` is a version, or a branch, in which case a version named after the release is
        created so the released content is frozen.  Each item gets the next revision of its
        part number.  Assemblies get their bill of materials attached."""
        if any(r["name"] == name for r in self.doc.releases):
            raise PdmError(f"release '{name}' already exists")
        if not items:
            raise PdmError("a release needs at least one item")
        wf = self.workflow
        approvers = list(approvers if approvers is not None else wf["approvers"])
        if not approvers:
            raise PdmError("a release needs at least one approver")
        if not wf["allow_self_approval"] and set(approvers) <= {author}:
            raise PdmError("the author cannot be the only approver")
        commit = self.doc.resolve(ref)
        out_items, seen, problems = [], set(), []
        for it in items:
            it = {"element": it} if isinstance(it, str) else dict(it)
            el, body, cfg = it["element"], it.get("body"), it.get("configuration")
            entry = self.doc._entry(ref, el)
            props = self.doc.properties(ref, el, body)
            pn = it.get("part_number") or props.get("part_number")
            if not pn:
                raise PdmError(f"'{entry['name']}'{' / ' + body if body else ''} has no part number")
            if pn in seen:
                raise PdmError(f"part number {pn} is listed twice")
            seen.add(pn)
            rev = it.get("revision") or self.next_revision(pn)
            self.scheme.index(rev)
            if rev in self._taken(pn):
                raise PdmError(f"{pn} revision {rev} already exists")
            item = {"element": el, "type": entry["type"], "body": body, "configuration": cfg, "part_number": pn,
                    "revision": rev, "description": props.get("description", entry["name"]),
                    "material": props.get("material", ""), "previous_revision": (self.latest(pn) or {}).get("revision")}
            if entry["type"] == "partstudio":
                res = self.doc.regenerate(ref, el, cfg)
                if body and body not in res.bodies:
                    raise PdmError(f"'{entry['name']}' has no body '{body}'")
                if res.errors():
                    problems.append(f"{pn}: features fail to regenerate ({', '.join(res.errors())})")
                item["volume_mm3"] = res.volume(body) if body else res.volume()
            else:
                bom = self.bom(ref, el)
                item["bom"] = bom
                if not bom["solved"]:
                    problems.append(f"{pn}: the assembly does not solve")
                if bom["missing_part_numbers"]:
                    problems.append(f"{pn}: parts without a part number ({', '.join(bom['missing_part_numbers'])})")
            out_items.append(item)
        if wf["require_released_children"]:
            for item in out_items:
                for row in (item.get("bom") or {}).get("rows", []):
                    if not row["standard"] and row["state"] != "released" and row["part_number"] not in seen:
                        problems.append(f"{item['part_number']}: child {row['part_number'] or row['description']} is not released")
        if problems and wf["require_clean_regeneration"]:
            raise PdmError("cannot release: " + "; ".join(problems))
        if ref in self.doc.versions:
            version = ref
        else:
            version = self.doc.create_version(name, ref, author, f"Release {name}")["name"]
        n = self.doc.settings.get("release_seq", 0) + 1
        self.doc.settings["release_seq"] = n
        rel = {"id": f"REL-{n:04d}", "name": name, "state": "draft", "version": version, "microversion": commit,
               "author": author, "created": stamp(self.doc.clock()), "notes": notes, "items": out_items,
               "approvers": approvers, "required": wf["required"], "approvals": [], "warnings": problems,
               "released": None, "closed_by": None}
        self.doc.releases.append(rel)
        self._log(author, "created", rel["id"], items=[f"{i['part_number']} rev {i['revision']}" for i in out_items])
        self._emit("created", rel, author)
        if submit:
            self.submit(rel["id"], author)
        return copy.deepcopy(rel)

    def submit(self, rid: str, user: str) -> dict:
        r = self.get(rid)
        if r["state"] != "draft":
            raise PdmError(f"release is {r['state']}, not a draft")
        r["state"] = "pending"
        self._log(user, "submitted", r["id"], approvers=r["approvers"])
        self._emit("submitted", r, user)
        return copy.deepcopy(r)

    def _needed(self, r) -> int:
        return len(r["approvers"]) if r["required"] == "all" else max(1, min(int(r["required"]), len(r["approvers"])))

    def approve(self, rid: str, user: str, comment: str = "") -> dict:
        r = self.get(rid)
        if r["state"] != "pending":
            raise PdmError(f"release is {r['state']}, not pending approval")
        if user not in r["approvers"]:
            raise PdmError(f"{user} is not an approver of this release")
        if user == r["author"] and not self.workflow["allow_self_approval"]:
            raise PdmError("the author cannot approve their own release")
        if any(a["user"] == user for a in r["approvals"]):
            raise PdmError(f"{user} has already approved")
        r["approvals"].append({"user": user, "time": stamp(self.doc.clock()), "comment": comment})
        self._log(user, "approved", r["id"], comment=comment)
        if len(r["approvals"]) >= self._needed(r):
            self._release(r, user)
        else:
            self._emit("approved", r, user)
        return copy.deepcopy(r)

    def _release(self, r, user):
        now = stamp(self.doc.clock())
        r["state"], r["released"], r["closed_by"] = "released", now, user
        for i in r["items"]:
            history = self.doc.revisions.setdefault(i["part_number"], [])
            for e in history:
                if e["state"] == "released":
                    e["state"], e["superseded_by"] = "superseded", i["revision"]
            history.append({"part_number": i["part_number"], "revision": i["revision"], "state": "released",
                            "release": r["id"], "version": r["version"], "microversion": r["microversion"],
                            "element": i["element"], "body": i["body"], "configuration": i["configuration"],
                            "released": now, "approved_by": [a["user"] for a in r["approvals"]], "superseded_by": None})
        self._log(user, "released", r["id"], items=[f"{i['part_number']} rev {i['revision']}" for i in r["items"]])
        self._emit("released", r, user)

    def reject(self, rid: str, user: str, comment: str = "") -> dict:
        r = self.get(rid)
        if r["state"] != "pending":
            raise PdmError(f"release is {r['state']}, not pending approval")
        if user not in r["approvers"]:
            raise PdmError(f"{user} is not an approver of this release")
        if not str(comment).strip():
            raise PdmError("a rejection needs a reason")
        r["state"], r["closed_by"] = "rejected", user
        r["rejection"] = {"user": user, "time": stamp(self.doc.clock()), "comment": comment}
        self._log(user, "rejected", r["id"], comment=comment)
        self._emit("rejected", r, user)
        return copy.deepcopy(r)

    def withdraw(self, rid: str, user: str) -> dict:
        r = self.get(rid)
        if r["state"] not in ("draft", "pending"):
            raise PdmError(f"release is {r['state']} and cannot be withdrawn")
        if user != r["author"]:
            raise PdmError("only the author can withdraw a release")
        r["state"], r["closed_by"] = "withdrawn", user
        self._log(user, "withdrawn", r["id"])
        self._emit("withdrawn", r, user)
        return copy.deepcopy(r)

    def obsolete(self, rid: str, user: str, comment: str = "") -> dict:
        r = self.get(rid)
        if r["state"] != "released":
            raise PdmError(f"release is {r['state']}, only a released one can be made obsolete")
        if user not in r["approvers"]:
            raise PdmError(f"{user} is not an approver of this release")
        r["state"], r["closed_by"] = "obsolete", user
        for i in r["items"]:
            for e in self.doc.revisions.get(i["part_number"], []):
                if e["release"] == r["id"]:
                    e["state"] = "obsolete"
        self._log(user, "obsoleted", r["id"], comment=comment)
        self._emit("obsoleted", r, user)
        return copy.deepcopy(r)

    def list(self, state: str | None = None) -> list:
        return [copy.deepcopy(r) for r in self.doc.releases if state is None or r["state"] == state]

    def pending_for(self, user: str) -> list:
        """Releases waiting for this user's approval."""
        return [copy.deepcopy(r) for r in self.doc.releases if r["state"] == "pending" and user in r["approvers"]
                and not any(a["user"] == user for a in r["approvals"])]

    def audit_trail(self, release: str | None = None) -> list:
        rid = self.get(release)["id"] if release else None
        return [copy.deepcopy(e) for e in self.doc.audit if rid is None or e["release"] == rid]
