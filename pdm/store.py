"""Versioned documents: every edit is an immutable microversion, with named versions,
branches, restore, compare and three-way merge.  There is no save and no file locking.

A document holds elements (Part Studios and assemblies) as plain JSON.  Element contents are
stored once by content hash; a microversion records which content each element had, who
changed it and why, and its parent microversion(s).  Branches are movable pointers, versions
are fixed ones.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
import time

from part_studio import Assembly, PartStudio
from part_studio import kernel as k

FORMAT = "nurbs-cad.document"
COLLECTIONS = ("features", "instances", "connectors", "mates", "relations")
ELEMENT_TYPES = ("partstudio", "assembly")


class PdmError(ValueError):
    pass


class MergeConflict(PdmError):
    """Both branches changed the same thing differently.  ``conflicts`` lists each one."""

    def __init__(self, conflicts):
        super().__init__(f"{len(conflicts)} merge conflict(s): " + "; ".join(c["path"] for c in conflicts[:5]))
        self.conflicts = conflicts


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def stamp(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# --------------------------------------------------------------------------- generic JSON helpers
def is_keyed(*lists) -> bool:
    """True when every given list is a list of dicts with unique 'id's (features, instances...)."""
    seen = False
    for lst in lists:
        if lst is None:
            continue
        if not isinstance(lst, list) or not all(isinstance(x, dict) and "id" in x for x in lst):
            return False
        if len({x["id"] for x in lst}) != len(lst):
            return False
        seen = True
    return seen


def _get(data, path):
    for p in path:
        data = data[p]
    return data


def split_path(path) -> list:
    return list(path) if isinstance(path, (list, tuple)) else [p for p in str(path).split(".") if p != ""]


def set_path(data: dict, path, value):
    parts = split_path(path)
    if not parts:
        raise PdmError("empty path")
    for p in parts[:-1]:
        nxt = data.get(p)
        if not isinstance(nxt, dict):
            nxt = data[p] = {}
        data = nxt
    data[parts[-1]] = value


def unset_path(data: dict, path):
    parts = split_path(path)
    for p in parts[:-1]:
        data = data.get(p)
        if not isinstance(data, dict):
            return
    data.pop(parts[-1], None)


def diff_json(a, b, path="") -> list:
    """Structural differences between two JSON values as [{path, kind, before, after}].
    Lists of items with ids are compared by id, so a moved or edited feature is reported as such."""
    if a == b:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in list(a) + [x for x in b if x not in a]:
            sub = f"{path}.{key}" if path else str(key)
            if key not in b:
                out.append({"path": sub, "kind": "removed", "before": a[key], "after": None})
            elif key not in a:
                out.append({"path": sub, "kind": "added", "before": None, "after": b[key]})
            else:
                out += diff_json(a[key], b[key], sub)
        return out
    if is_keyed(a, b):
        out = []
        ia, ib = {x["id"]: x for x in a}, {x["id"]: x for x in b}
        for x in a:
            sub = f"{path}[{x['id']}]"
            if x["id"] not in ib:
                out.append({"path": sub, "kind": "removed", "before": x, "after": None})
            else:
                out += diff_json(x, ib[x["id"]], sub)
        for x in b:
            if x["id"] not in ia:
                out.append({"path": f"{path}[{x['id']}]", "kind": "added", "before": None, "after": x})
        common_a = [x["id"] for x in a if x["id"] in ib]
        common_b = [x["id"] for x in b if x["id"] in ia]
        if common_a != common_b:
            moved = [i for i, j in zip(common_a, common_b) if i != j]
            out.append({"path": path, "kind": "reordered", "before": common_a, "after": common_b, "moved": moved})
        return out
    return [{"path": path, "kind": "modified", "before": a, "after": b}]


_MISSING = object()


def merge3(base, ours, theirs, path, conflicts, resolve):
    """Three-way merge of JSON values.  Returns the merged value (or _MISSING for 'deleted')."""
    if _same(ours, theirs):
        return ours
    if _same(base, ours):
        return theirs
    if _same(base, theirs):
        return ours
    if isinstance(ours, dict) and isinstance(theirs, dict):
        b = base if isinstance(base, dict) else {}
        out = {}
        for key in list(ours) + [x for x in theirs if x not in ours] + [x for x in b if x not in ours and x not in theirs]:
            sub = f"{path}.{key}" if path else str(key)
            v = merge3(b.get(key, _MISSING), ours.get(key, _MISSING), theirs.get(key, _MISSING), sub, conflicts, resolve)
            if v is not _MISSING:
                out[key] = v
        return out
    if is_keyed(ours, theirs) and (base is _MISSING or base is None or is_keyed(base)):
        return _merge_keyed(base if isinstance(base, list) else [], ours, theirs, path, conflicts, resolve)
    choice = resolve(path)
    if choice == "ours":
        return ours
    if choice == "theirs":
        return theirs
    if isinstance(choice, dict) and "value" in choice:
        return copy.deepcopy(choice["value"])
    conflicts.append({"path": path, "base": _plain(base), "ours": _plain(ours), "theirs": _plain(theirs)})
    return ours


def _same(a, b):
    if a is _MISSING or b is _MISSING:
        return a is b
    return a == b


def _plain(v):
    return None if v is _MISSING else v


def _merge_keyed(base, ours, theirs, path, conflicts, resolve):
    ib, io, it = ({x["id"]: x for x in lst} for lst in (base, ours, theirs))
    merged = {}
    for i in list(io) + [x for x in it if x not in io]:
        v = merge3(ib.get(i, _MISSING), io.get(i, _MISSING), it.get(i, _MISSING), f"{path}[{i}]", conflicts, resolve)
        if v is not _MISSING:
            merged[i] = v
    base_order = [x["id"] for x in base]
    order_o = [x["id"] for x in ours if x["id"] in merged]
    order_t = [x["id"] for x in theirs if x["id"] in merged]
    # keep the order of the side that reordered; insert the other side's new items after their neighbour
    def common(order):
        return [i for i in order if i in ib and i in io and i in it]
    ours_moved = common(order_o) != common(base_order)
    lead, follow = (order_t, order_o) if (not ours_moved and common(order_t) != common(base_order)) else (order_o, order_t)
    out = list(lead)
    for pos, i in enumerate(follow):
        if i in out:
            continue
        prev = next((p for p in reversed(follow[:pos]) if p in out), None)
        out.insert(out.index(prev) + 1 if prev is not None else 0, i)
    return [merged[i] for i in out]


# --------------------------------------------------------------------------- operations
def touched(op: dict) -> set:
    """What an operation writes, as a set of keys used to detect concurrent edits of the same thing."""
    kind, el = op.get("op"), op.get("element")
    if kind in ("item.add", "item.remove"):
        iid = op["item"]["id"] if kind == "item.add" else op["id"]
        return {(el, op["collection"], iid, "*")}
    if kind == "item.update":
        keys = list(op.get("set") or {}) + list(op.get("unset") or [])
        return {(el, op["collection"], op["id"], key) for key in keys}
    if kind == "item.move":
        return {(el, op["collection"], op["id"], "@order")}
    if kind in ("set", "unset"):
        return {(el, "", "", ".".join(split_path(op["path"])))}
    if kind == "properties.set":
        return {(el, "properties", op.get("body") or "", key) for key in (op.get("set") or {})}
    if kind in ("element.add", "element.remove", "element.rename", "element.replace"):
        return {(el, "*", "*", "*")}
    return set()


def overlap(a: set, b: set) -> bool:
    for (e1, c1, i1, p1) in a:
        for (e2, c2, i2, p2) in b:
            if e1 != e2:
                continue
            if "*" in (c1, c2):
                return True
            if c1 == c2 and i1 == i2 and ("*" in (p1, p2) or p1 == p2 or p1.startswith(p2 + ".") or p2.startswith(p1 + ".")):
                return True
    return False


def apply_op(tree: dict, op: dict) -> dict:
    """Apply one operation to a working tree {element id: {type, name, data, properties}} in place.
    Returns a short description.  Raises PdmError when it cannot apply (e.g. the feature is gone)."""
    kind = op.get("op")
    el = op.get("element")
    if kind == "element.add":
        if el in tree:
            raise PdmError(f"element '{el}' already exists")
        if op.get("type") not in ELEMENT_TYPES:
            raise PdmError(f"unknown element type '{op.get('type')}'")
        tree[el] = {"type": op["type"], "name": op.get("name") or el, "data": copy.deepcopy(op["data"]),
                    "properties": copy.deepcopy(op.get("properties") or {})}
        return {"text": f"added {op['type']} '{tree[el]['name']}'"}
    if el not in tree:
        raise PdmError(f"no element '{el}'")
    entry = tree[el]
    if kind == "element.remove":
        users = [e for e, t in tree.items() if t["type"] == "assembly" and
                 any(isinstance(s, dict) and s.get("$element") == el for s in t["data"].get("studios", {}).values())]
        if users:
            raise PdmError(f"element '{el}' is used by assembly '{users[0]}'")
        del tree[el]
        return {"text": f"removed '{entry['name']}'"}
    if kind == "element.rename":
        entry["name"] = str(op["name"])
        return {"text": f"renamed to '{entry['name']}'"}
    if kind == "element.replace":
        entry["data"] = copy.deepcopy(op["data"])
        return {"text": f"edited '{entry['name']}'"}
    if kind == "properties.set":
        target = entry["properties"]
        if op.get("body"):
            target = target.setdefault("bodies", {}).setdefault(op["body"], {})
        for key, v in (op.get("set") or {}).items():
            if v is None:
                target.pop(key, None)
            else:
                target[key] = v
        return {"text": f"set properties of '{entry['name']}'"}
    data = entry["data"]
    if kind == "set":
        set_path(data, op["path"], copy.deepcopy(op.get("value")))
        return {"text": f"set {'.'.join(split_path(op['path']))}"}
    if kind == "unset":
        unset_path(data, op["path"])
        return {"text": f"cleared {'.'.join(split_path(op['path']))}"}
    coll = op.get("collection")
    if coll not in COLLECTIONS:
        raise PdmError(f"unknown operation '{kind}'" if not coll else f"unknown collection '{coll}'")
    items = data.setdefault(coll, [])
    one = coll[:-1]

    def find(iid):
        for i, x in enumerate(items):
            if x.get("id") == iid:
                return i
        raise PdmError(f"{one} '{iid}' no longer exists")

    def place(item, after, index):
        if after is not None:
            pos = next((i + 1 for i, x in enumerate(items) if x.get("id") == after), len(items))
        elif index is not None:
            pos = max(0, min(int(index), len(items)))
        else:
            pos = len(items)
        items.insert(pos, item)

    if kind == "item.add":
        item = copy.deepcopy(op["item"])
        if not isinstance(item, dict) or not item.get("id"):
            raise PdmError(f"a new {one} needs an id")
        if any(x.get("id") == item["id"] for x in items):
            raise PdmError(f"{one} id '{item['id']}' already exists")
        place(item, op.get("after"), op.get("index"))
        return {"text": f"added {one} '{item['id']}'"}
    if kind == "item.update":
        item = items[find(op["id"])]
        for path, v in (op.get("set") or {}).items():
            if split_path(path)[0] == "id":
                raise PdmError("ids cannot be changed")
            set_path(item, path, copy.deepcopy(v))
        for path in op.get("unset") or []:
            unset_path(item, path)
        return {"text": f"edited {one} '{op['id']}'"}
    if kind == "item.remove":
        items.pop(find(op["id"]))
        return {"text": f"removed {one} '{op['id']}'"}
    if kind == "item.move":
        item = items.pop(find(op["id"]))
        place(item, op.get("after"), op.get("index"))
        return {"text": f"moved {one} '{op['id']}'"}
    raise PdmError(f"unknown operation '{kind}'")


class ops:
    """Constructors for the edit operations."""

    @staticmethod
    def add_feature(element, feature: dict, after=None, index=None):
        f = {"name": feature.get("id"), "suppressed": False, "params": {}, **feature}
        return {"op": "item.add", "element": element, "collection": "features", "item": f, "after": after, "index": index}

    @staticmethod
    def update_feature(element, fid, params: dict | None = None, unset=(), **fields):
        s = {f"params.{key}": v for key, v in (params or {}).items()}
        s.update(fields)
        return {"op": "item.update", "element": element, "collection": "features", "id": fid, "set": s,
                "unset": [f"params.{u}" for u in unset]}

    @staticmethod
    def remove_feature(element, fid):
        return {"op": "item.remove", "element": element, "collection": "features", "id": fid}

    @staticmethod
    def move_feature(element, fid, after=None, index=None):
        return {"op": "item.move", "element": element, "collection": "features", "id": fid, "after": after, "index": index}

    @staticmethod
    def add_item(element, collection, item, after=None):
        return {"op": "item.add", "element": element, "collection": collection, "item": item, "after": after}

    @staticmethod
    def update_item(element, collection, iid, set=None, unset=()):
        return {"op": "item.update", "element": element, "collection": collection, "id": iid, "set": dict(set or {}),
                "unset": list(unset)}

    @staticmethod
    def remove_item(element, collection, iid):
        return {"op": "item.remove", "element": element, "collection": collection, "id": iid}

    @staticmethod
    def set(element, path, value):
        return {"op": "set", "element": element, "path": path, "value": value}

    @staticmethod
    def set_properties(element, body=None, **values):
        return {"op": "properties.set", "element": element, "body": body, "set": values}


# --------------------------------------------------------------------------- document
class Document:
    def __init__(self, name: str = "Document", author: str = "system", clock=time.time):
        self.name = name
        self.clock = clock
        self.id = digest([name, clock(), os.urandom(8).hex()])[:16]
        self.objects: dict[str, object] = {}       # content hash -> element data (immutable)
        self.commits: dict[str, dict] = {}         # microversion id -> record
        self.branches: dict[str, str] = {}         # branch name -> head microversion
        self.versions: dict[str, dict] = {}        # version name -> {commit, description, author, time}
        self.comments: list[dict] = []
        self.releases: list[dict] = []
        self.revisions: dict[str, list] = {}       # part number -> released revisions
        self.audit: list[dict] = []
        self.settings: dict = {}
        self._seq = 0
        self._live: dict = {}                      # element id -> PartStudio kept for its regeneration cache
        self.listeners: list = []                  # callables(event dict), used by the collaboration hub
        root = self._commit({}, [], author, "Document created", [])
        self.branches["main"] = root

    # -- storage --------------------------------------------------------------
    def _put(self, data) -> str:
        h = digest(data)
        if h not in self.objects:
            self.objects[h] = copy.deepcopy(data)
        return h

    def _commit(self, tree: dict, parents: list, author: str, description: str, oplist: list) -> str:
        self._seq += 1
        rec = {"parents": list(parents), "tree": tree, "author": author, "time": stamp(self.clock()),
               "description": description, "ops": oplist, "seq": self._seq}
        cid = digest([self.id, rec])[:20]
        self.commits[cid] = {"id": cid, **rec}
        return cid

    def _store_tree(self, work: dict) -> dict:
        return {el: {"type": e["type"], "name": e["name"], "blob": self._put(e["data"]),
                     "properties": copy.deepcopy(e.get("properties") or {})} for el, e in work.items()}

    def _load_tree(self, cid: str) -> dict:
        return {el: {"type": e["type"], "name": e["name"], "data": copy.deepcopy(self.objects[e["blob"]]),
                     "properties": copy.deepcopy(e.get("properties") or {})}
                for el, e in self.commits[cid]["tree"].items()}

    def _emit(self, event: dict):
        for fn in list(self.listeners):
            fn(event)

    # -- references -----------------------------------------------------------
    def resolve(self, ref: str) -> str:
        """Branch name, version name or microversion id -> microversion id."""
        if ref in self.branches:
            return self.branches[ref]
        if ref in self.versions:
            return self.versions[ref]["commit"]
        if ref in self.commits:
            return ref
        raise PdmError(f"no branch, version or microversion '{ref}'")

    def _branch(self, branch: str) -> str:
        if branch not in self.branches:
            if branch in self.versions:
                raise PdmError(f"'{branch}' is a version and cannot be edited; branch from it instead")
            raise PdmError(f"no branch '{branch}'")
        return self.branches[branch]

    def _check_name(self, name: str):
        if not name or not isinstance(name, str) or name in self.branches or name in self.versions or name in self.commits:
            raise PdmError(f"name '{name}' is empty or already used by a branch or version")

    # -- reading --------------------------------------------------------------
    def elements(self, ref: str = "main") -> list:
        tree = self.commits[self.resolve(ref)]["tree"]
        return [{"id": el, "type": e["type"], "name": e["name"], "properties": copy.deepcopy(e["properties"])}
                for el, e in tree.items()]

    def _entry(self, ref, element):
        tree = self.commits[self.resolve(ref)]["tree"]
        if element not in tree:
            raise PdmError(f"no element '{element}' at '{ref}'")
        return tree[element]

    def data(self, ref: str, element: str) -> dict:
        return copy.deepcopy(self.objects[self._entry(ref, element)["blob"]])

    def properties(self, ref: str, element: str, body: str | None = None) -> dict:
        p = copy.deepcopy(self._entry(ref, element)["properties"])
        bodies = p.pop("bodies", {})
        return {**p, **bodies.get(body, {})} if body else p

    def studio(self, ref: str, element: str) -> PartStudio:
        """The Part Studio at a reference.  Edits to the returned object are not recorded; use
        ``edit`` or ``apply``."""
        e = self._entry(ref, element)
        if e["type"] != "partstudio":
            raise PdmError(f"'{element}' is not a Part Studio")
        fresh = PartStudio.from_dict(self.objects[e["blob"]])
        live = self._live.get(element)
        if live is not None:
            fresh._cache = live._cache            # the cache is keyed by content, so it is valid at any version
        self._live[element] = fresh
        return fresh

    def assembly(self, ref: str, element: str) -> Assembly:
        e = self._entry(ref, element)
        if e["type"] != "assembly":
            raise PdmError(f"'{element}' is not an assembly")
        d = copy.deepcopy(self.objects[e["blob"]])
        links = {key: s["$element"] for key, s in d.get("studios", {}).items() if isinstance(s, dict) and "$element" in s}
        d["studios"] = {key: s for key, s in d.get("studios", {}).items() if key not in links}
        asm = Assembly.from_dict(d)
        for key, el in links.items():
            asm.add_studio(key, self.studio(ref, el))
        asm.links = links
        return asm

    def regenerate(self, ref: str, element: str, configuration=None):
        return self.studio(ref, element).regenerate(configuration)

    # -- editing (each call is one microversion; nothing to save) ------------------
    def apply(self, branch: str, operations, author: str, description: str | None = None) -> str:
        """Apply one operation or a list of them atomically.  Returns the new microversion id."""
        head = self._branch(branch)
        oplist = [operations] if isinstance(operations, dict) else list(operations)
        if not oplist:
            raise PdmError("nothing to apply")
        work = self._load_tree(head)
        texts = [apply_op(work, op)["text"] for op in oplist]
        cid = self._commit(self._store_tree(work), [head], author, description or "; ".join(texts[:4]), oplist)
        self.branches[branch] = cid
        self._emit({"type": "commit", "branch": branch, "microversion": cid, "parent": head, "author": author,
                    "ops": oplist, "description": self.commits[cid]["description"]})
        return cid

    def add_element(self, branch: str, obj, author: str, element: str | None = None, name: str | None = None,
                    studios: dict | None = None, properties: dict | None = None) -> str:
        """Add a PartStudio or Assembly (or its dict).  For an assembly, ``studios`` maps its studio
        keys to Part Studio element ids of this document, so it follows them on every branch."""
        data = obj.to_dict() if hasattr(obj, "to_dict") else copy.deepcopy(obj)
        kind = {"nurbs-cad.part-studio": "partstudio", "nurbs-cad.assembly": "assembly"}.get(data.get("format"))
        if kind is None:
            raise PdmError("not a Part Studio or assembly")
        tree = self.commits[self._branch(branch)]["tree"]
        if kind == "assembly":
            for key, el in (studios or {}).items():
                if el not in tree or tree[el]["type"] != "partstudio":
                    raise PdmError(f"'{el}' is not a Part Studio of this document")
                data.setdefault("studios", {})[key] = {"$element": el}
        if element is None:
            base = "ps" if kind == "partstudio" else "asm"
            n = 1
            while f"{base}{n}" in tree:
                n += 1
            element = f"{base}{n}"
        self.apply(branch, {"op": "element.add", "element": element, "type": kind, "name": name or data.get("name") or element,
                            "data": data, "properties": properties or {}}, author)
        return element

    def replace(self, branch: str, element: str, obj, author: str, description: str | None = None) -> str | None:
        """Record the current state of an edited PartStudio / Assembly object as a microversion."""
        data = obj.to_dict() if hasattr(obj, "to_dict") else copy.deepcopy(obj)
        links = getattr(obj, "links", None)
        if links:
            for key, el in links.items():
                data["studios"][key] = {"$element": el}
        if self.data(branch, element) == json.loads(json.dumps(data)):
            return None
        return self.apply(branch, {"op": "element.replace", "element": element, "data": json.loads(json.dumps(data))},
                          author, description)

    def edit(self, branch: str, element: str, author: str, description: str | None = None):
        """``with doc.edit("main", "ps1", "ama") as studio: studio.add(...)`` records the change on exit."""
        return _Edit(self, branch, element, author, description)

    # -- history, versions, branches ----------------------------------------------
    def history(self, ref: str = "main", limit: int | None = None) -> list:
        out, cid = [], self.resolve(ref)
        tags = {}
        for name, v in self.versions.items():
            tags.setdefault(v["commit"], []).append(name)
        while cid is not None and (limit is None or len(out) < limit):
            c = self.commits[cid]
            out.append({"id": cid, "author": c["author"], "time": c["time"], "description": c["description"],
                        "parents": list(c["parents"]), "versions": tags.get(cid, []), "merge": len(c["parents"]) > 1})
            cid = c["parents"][0] if c["parents"] else None
        return out

    def create_version(self, name: str, ref: str = "main", author: str = "system", description: str = "") -> dict:
        """Name the current state.  A version never changes and cannot be deleted or renamed."""
        self._check_name(name)
        v = {"name": name, "commit": self.resolve(ref), "author": author, "time": stamp(self.clock()),
             "description": description, "from": ref}
        self.versions[name] = v
        self._emit({"type": "version", "version": dict(v)})
        return dict(v)

    def create_branch(self, name: str, ref: str = "main", author: str = "system") -> str:
        self._check_name(name)
        self.branches[name] = self.resolve(ref)
        self._emit({"type": "branch", "branch": name, "from": ref, "author": author})
        return name

    def delete_branch(self, name: str):
        """Remove a branch pointer.  Its microversions stay (versions and merges may refer to them)."""
        if name == "main":
            raise PdmError("the main branch cannot be deleted")
        self._branch(name)
        del self.branches[name]

    def restore(self, branch: str, ref: str, author: str) -> str:
        """Bring a branch back to an earlier state by adding a new microversion (history is kept)."""
        head, src = self._branch(branch), self.resolve(ref)
        cid = self._commit(copy.deepcopy(self.commits[src]["tree"]), [head], author, f"Restored to {ref}", [])
        self.branches[branch] = cid
        self._emit({"type": "commit", "branch": branch, "microversion": cid, "parent": head, "author": author,
                    "ops": [], "description": self.commits[cid]["description"], "reload": True})
        return cid

    def ancestors(self, cid: str) -> set:
        seen, todo = set(), [cid]
        while todo:
            c = todo.pop()
            if c not in seen:
                seen.add(c)
                todo += self.commits[c]["parents"]
        return seen

    def merge_base(self, a: str, b: str) -> str:
        common = self.ancestors(self.resolve(a)) & self.ancestors(self.resolve(b))
        return max(common, key=lambda c: self.commits[c]["seq"])

    # -- compare ---------------------------------------------------------------
    def diff(self, a: str, b: str) -> dict:
        """What changed from ``a`` to ``b``: per element, the features (and mates, instances...)
        added, removed, modified or reordered, down to the parameter."""
        ta, tb = self.commits[self.resolve(a)]["tree"], self.commits[self.resolve(b)]["tree"]
        out = {}
        for el in list(ta) + [x for x in tb if x not in ta]:
            if el not in tb:
                out[el] = {"status": "removed", "name": ta[el]["name"], "changes": []}
            elif el not in ta:
                out[el] = {"status": "added", "name": tb[el]["name"], "changes": []}
            else:
                changes = []
                if ta[el]["blob"] != tb[el]["blob"]:
                    changes = diff_json(self.objects[ta[el]["blob"]], self.objects[tb[el]["blob"]])
                if ta[el]["name"] != tb[el]["name"]:
                    changes.append({"path": "$name", "kind": "modified", "before": ta[el]["name"], "after": tb[el]["name"]})
                changes += diff_json(ta[el]["properties"], tb[el]["properties"], "$properties")
                if changes:
                    out[el] = {"status": "modified", "name": tb[el]["name"], "changes": changes, "summary": _summary(changes)}
        return {"from": a, "to": b, "elements": out, "identical": not out}

    def compare_geometry(self, a: str, b: str, element: str, configuration=None, meshes: bool = False,
                         tolerance: float = 1e-6) -> dict:
        """Geometric comparison of a Part Studio at two references: per body what was added,
        removed or changed, with the material only in ``a``, only in ``b`` and common to both
        (volumes, and triangle meshes for a visual overlay when ``meshes`` is set)."""
        ra, rb = self.regenerate(a, element, configuration), self.regenerate(b, element, configuration)
        sa, sb = ra.state, rb.state
        bodies = []
        for bid in list(sa.bodies) + [x for x in sb.bodies if x not in sa.bodies]:
            row = {"id": bid}
            if bid not in sb.bodies:
                row.update(status="removed", volume_a=k.volume(sa.bodies[bid]), volume_b=0.0)
                if meshes:
                    row["removed_mesh"] = _mesh(sa.bodies[bid])
            elif bid not in sa.bodies:
                row.update(status="added", volume_a=0.0, volume_b=k.volume(sb.bodies[bid]))
                if meshes:
                    row["added_mesh"] = _mesh(sb.bodies[bid])
            else:
                row.update(_compare_shapes(sa.bodies[bid], sb.bodies[bid], sa.is_solid(bid) and sb.is_solid(bid),
                                           meshes, tolerance))
                fa, fb = set(ra.face_names(bid)), set(rb.face_names(bid))
                row["faces_added"], row["faces_removed"] = sorted(fb - fa), sorted(fa - fb)
            bodies.append(row)
        return {"element": element, "from": a, "to": b, "bodies": bodies,
                "identical": all(r["status"] == "same" for r in bodies),
                "volume_a": ra.volume(), "volume_b": rb.volume(), "volume_change": rb.volume() - ra.volume(),
                "errors_a": ra.errors(), "errors_b": rb.errors()}

    # -- merge -----------------------------------------------------------------
    def merge(self, source: str, target: str, author: str, resolve: dict | str | None = None,
              validate: bool = True, dry_run: bool = False) -> dict:
        """Merge ``source`` (branch, version or microversion) into branch ``target``.

        Changes are combined feature by feature and parameter by parameter against the common
        ancestor.  When both sides changed the same value, pass ``resolve``: "ours" / "theirs"
        for everything, or {conflict path: "ours" | "theirs" | {"value": ...}}.  Unresolved
        conflicts raise MergeConflict and nothing changes.  ``dry_run`` only reports."""
        head, src = self._branch(target), self.resolve(source)
        base = self.merge_base(head, src)
        if src == base or src == head:
            return {"status": "up_to_date", "microversion": head, "conflicts": []}
        tb, to, tt = self._load_tree(base), self._load_tree(head), self._load_tree(src)

        def pick(path):
            if isinstance(resolve, str):
                return resolve
            return (resolve or {}).get(path)
        conflicts, merged = [], {}
        for el in list(to) + [x for x in tt if x not in to]:
            v = merge3(tb.get(el, _MISSING), to.get(el, _MISSING), tt.get(el, _MISSING), el, conflicts, pick)
            if v is not _MISSING:
                merged[el] = v
        if conflicts:
            if dry_run:
                return {"status": "conflicts", "conflicts": conflicts}
            raise MergeConflict(conflicts)
        fast = head == base
        problems = {}
        if validate:
            for el, e in merged.items():
                if e["type"] == "partstudio":
                    try:
                        errs = PartStudio.from_dict(e["data"]).regenerate().errors()
                    except Exception as ex:      # a merge must never corrupt the branch silently
                        errs = {"$document": str(ex)}
                    if errs:
                        problems[el] = errs
        report = {"status": "fast_forward" if fast else "merged", "conflicts": [], "base": base,
                  "regeneration_errors": problems, "changes": None}
        if dry_run:
            return {**report, "status": "clean"}
        cid = self._commit(self._store_tree(merged), [head, src], author, f"Merged {source} into {target}", [])
        self.branches[target] = cid
        report["microversion"] = cid
        report["changes"] = self.diff(head, cid)["elements"]
        self._emit({"type": "commit", "branch": target, "microversion": cid, "parent": head, "author": author,
                    "ops": [], "description": self.commits[cid]["description"], "reload": True})
        return report

    # -- persistence -------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": 1, "id": self.id, "name": self.name, "objects": self.objects,
                "commits": self.commits, "branches": self.branches, "versions": self.versions,
                "comments": self.comments, "releases": self.releases, "revisions": self.revisions,
                "audit": self.audit, "settings": self.settings, "seq": self._seq}

    @classmethod
    def from_dict(cls, d: dict, clock=time.time) -> "Document":
        if d.get("format") != FORMAT:
            raise PdmError("not a document")
        doc = cls.__new__(cls)
        doc.clock, doc._live, doc.listeners = clock, {}, []
        d = copy.deepcopy(d)
        doc.id, doc.name, doc._seq = d["id"], d["name"], d["seq"]
        for key in ("objects", "commits", "branches", "versions", "comments", "releases", "revisions", "audit", "settings"):
            setattr(doc, key, d[key])
        for h, data in doc.objects.items():
            if digest(data) != h:
                raise PdmError(f"stored content {h[:12]} is damaged")
        return doc

    def save(self, path):
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.to_dict(), fh)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, clock=time.time) -> "Document":
        with open(path) as fh:
            return cls.from_dict(json.load(fh), clock)


class _Edit:
    def __init__(self, doc, branch, element, author, description):
        self.doc, self.branch, self.element, self.author, self.description = doc, branch, element, author, description
        self.obj = None
        self.microversion = None

    def __enter__(self):
        e = self.doc._entry(self.doc._branch(self.branch), self.element)
        self.obj = (self.doc.studio if e["type"] == "partstudio" else self.doc.assembly)(self.branch, self.element)
        return self.obj

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.microversion = self.doc.replace(self.branch, self.element, self.obj, self.author, self.description)
        return False


def _summary(changes: list) -> dict:
    """Group raw changes by feature / mate / instance."""
    out = {"added": [], "removed": [], "modified": [], "reordered": [], "other": []}
    for c in changes:
        path = c["path"]
        if "[" in path:
            coll, rest = path.split("[", 1)
            iid, _, tail = rest.partition("]")
            label = f"{coll}:{iid}"
            if not tail and c["kind"] in ("added", "removed"):
                out[c["kind"]].append(label)
            elif label not in out["modified"]:
                out["modified"].append(label)
        elif c["kind"] == "reordered":
            out["reordered"] += [f"{path}:{i}" for i in c.get("moved", [])]
        else:
            out["other"].append(path)
    return out


def _mesh(shape) -> dict:
    verts, tris, off = [], [], 0
    for v, t in k.tessellate(shape):
        verts += v.tolist()
        tris += (t + off).tolist()
        off += len(v)
    return {"vertices": verts, "triangles": tris}


def _compare_shapes(a, b, solid: bool, meshes: bool, tol: float) -> dict:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
    va, vb = k.volume(a), k.volume(b)
    row = {"volume_a": va, "volume_b": vb}
    if not solid:
        la, ha = k.bbox(a)
        lb, hb = k.bbox(b)
        same = abs(k.area(a) - k.area(b)) < tol and float(abs(la - lb).max()) < tol and float(abs(ha - hb).max()) < tol
        row["status"] = "same" if same else "changed"
        return row
    only_a = BRepAlgoAPI_Cut(a, b).Shape()
    only_b = BRepAlgoAPI_Cut(b, a).Shape()
    ra, rb = max(k.volume(only_a), 0.0), max(k.volume(only_b), 0.0)
    row.update(removed_volume=ra, added_volume=rb, common_volume=max(k.volume(BRepAlgoAPI_Common(a, b).Shape()), 0.0))
    scale = max(va, vb, 1.0)
    row["status"] = "same" if ra < tol * scale and rb < tol * scale else "changed"
    if meshes and row["status"] == "changed":
        row["removed_mesh"], row["added_mesh"] = _mesh(only_a), _mesh(only_b)
    return row
