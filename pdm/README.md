# pdm: version control, collaboration and release management

Documents hold Part Studios and assemblies. Every edit is recorded as an immutable
microversion the moment it is made: there is no save and nothing is ever locked.

```python
from pdm import Document, Hub, Releases, ops

doc = Document("bracket", author="ama")
ps = doc.add_element("main", studio, "ama")                  # a PartStudio (or Assembly) becomes an element

doc.apply("main", ops.update_feature(ps, "plate", {"depth": 8}), "ama")      # one edit = one microversion
with doc.edit("main", ps, "kofi") as s:                      # or edit the object; recorded on exit
    s.add("fillet", edges={"type": "edge", "parallel": "z"}, radius=3)

doc.create_version("V1", "main", "ama")                      # fixed forever
doc.create_branch("lighten", "V1", "kofi")                   # parallel design branch
doc.apply("lighten", ops.add_feature(ps, {...}), "kofi")

doc.diff("V1", "lighten")                                    # features added / removed / modified, per parameter
doc.compare_geometry("V1", "lighten", ps, meshes=True)       # material added / removed per body, with meshes
doc.merge("lighten", "main", "ama")                          # three-way merge; MergeConflict lists clashes
doc.restore("main", "V1", "ama")                             # goes back by adding history, never rewriting it
doc.save("bracket.doc.json")
```

| File | Role |
| --- | --- |
| `store.py` | Content-addressed history, versions, branches, restore, diff, geometry compare, merge, edit operations. |
| `collab.py` | Live sessions: concurrent edits, presence (cursors, selections), comments, tasks, JSON message protocol. |
| `server.py` | WebSocket front end of the hub (starlette), documents saved after every change. |
| `release.py` | Revision schemes, release candidates, approvals, audit trail, bill of materials. |

## Branching and merging

- A merge combines both sides against their common ancestor feature by feature and parameter by
  parameter (the same for mates, instances, connectors, relations and properties). Changes to different
  features, or to different parameters of one feature, merge on their own.
- When both sides changed the same value, or one deleted what the other edited, `merge` raises
  `MergeConflict` with base / ours / theirs for each clash and changes nothing. Pass
  `resolve="ours" | "theirs"` or `{path: "ours" | "theirs" | {"value": ...}}`; `dry_run=True` previews.
- After a merge every Part Studio is regenerated and features broken by the combination are reported.
- `compare_geometry` regenerates both sides and returns, per body, the volume only in the old one, only
  in the new one and common to both, the face names added and removed, and optional triangle meshes of
  the added and removed material for a red / green overlay.

## Real-time collaboration

```python
hub = Hub(doc)
a = hub.join("ama", send=to_ama)            # send(event) is called for everything others do
b = hub.join("kofi", send=to_kofi)
hub.submit(a["client"], ops.update_feature(ps, "plate", {"depth": 8}), base=a["microversion"])
hub.presence(b["client"], element=ps, cursor=[10, 5, 5], selection=["face:plate.end"], editing="plate")
hub.comments.add("ama", "@kofi is 5 mm enough?", element=ps, anchor={"feature": "plate"}, assignee="kofi")
```

- Edits are small operations sent with the microversion the client last saw. Edits to different things
  both apply. For the same parameter the last writer wins and is told whom it overwrote (`strict=True`
  rejects instead). An edit to something that was deleted meanwhile is rejected with the head to reload.
- Everyone on the branch receives each commit with its operations and the regeneration status of the
  Part Studio, so a feature broken by someone's edit shows up for all.
- Presence carries the open element, 3D cursor, camera, selection and the feature being edited. Two
  people in the same feature dialog are told about each other; neither is blocked.
- Comments are threads anchored to an element, feature, face or point, with @mentions, replies,
  resolve / reopen, task assignment with due date and status, and a per-user inbox.
- `uvicorn "pdm.server:create_app" --factory` serves the same protocol over
  `ws://host/ws/<document id>?user=<name>&branch=<branch>`.

## Release management

```python
rel = Releases(doc, RevisionScheme("alpha"), {"approvers": ["kofi", "esi"], "required": "all"})
doc.apply("main", ops.set_properties(ps, part_number="BRK-001", description="Bracket", material="AL 6061"), "ama")
r = rel.create("R1", [ps, "asm"], "main", "ama")     # freezes a version, assigns revisions, attaches the BOM
rel.approve("R1", "kofi"); rel.approve("R1", "esi")  # released once the required approvals are in
rel.bom("main", "asm"); Releases.bom_csv(...)
```

- Revision schemes: alphabetic (A, B ... without I O Q S X Z, then AA), numeric, or a custom list.
- States: draft, pending, released, rejected, withdrawn, obsolete. A release points at an immutable
  version, so approved content cannot change. A new release supersedes the previous revision.
- Rules: every item needs a part number, must regenerate without errors, revisions are unique per part
  number, the author cannot approve their own release unless allowed, rejection needs a reason, and
  assemblies can be required to contain only released parts.
- The bill of materials is generated from the assembly: part number, revision, description, material,
  quantity, unit and total mass, standard parts by designation; CSV export.
- Every action is written to an audit trail with user and time.

## Known limits

- No authentication or permissions: a user is the name the caller gives. The platform's login has to
  sit in front of the hub and the release actions.
- One server process holds a document's live session; there is no multi-server fan-out.
- Concurrent edits are reconciled per feature parameter, not per keystroke; sketches are merged per
  entity and constraint list, and two people changing the same sketch entity conflict.
- Assemblies have no sub-assemblies, so the BOM is single-level. Drawings are not part of a release.
- History is kept in one JSON file per document.
