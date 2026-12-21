"""Versioned documents, branching and merging, live collaboration, release management."""
import asyncio
import json
import math
import threading
import time

import pytest

from part_studio import Assembly, PartStudio, Sketch
from pdm import Document, Hub, MergeConflict, PdmError, Releases, RevisionScheme, ops


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        self.t += 1.0
        return self.t


def plate_studio(w=60, d=30, t=5):
    ps = PartStudio("plate")
    s = Sketch(); s.rectangle(0, 0, w, d)
    ps.add("extrude", id="plate", profile=ps.add_sketch("top", s, id="sk"), depth=t)
    return ps


def hole_ops(el, x=30, y=15, r=6):
    p = Sketch(); p.circle(x, y, r)
    return [ops.add_feature(el, {"id": "hs", "type": "sketch", "params": {"plane": "face:plate.end", **p.to_dict()}}),
            ops.add_feature(el, {"id": "cut", "type": "extrude", "params": {"profile": "hs", "end": "through_all",
                                                                           "flip": True, "operation": "remove"}})]


FILLET = {"id": "fil", "type": "fillet", "params": {"edges": {"type": "edge", "parallel": "z"}, "radius": 3}}


@pytest.fixture
def doc():
    d = Document("bracket", author="ama", clock=Clock())
    d.add_element("main", plate_studio(), "ama", element="ps")
    return d


# ----------------------------------------------------------------------------- history and versions
def test_every_edit_is_an_immutable_microversion(doc):
    before = doc.resolve("main")
    m1 = doc.apply("main", ops.update_feature("ps", "plate", {"depth": 8}), "ama")
    with doc.edit("main", "ps", "kofi", "rounded corners") as studio:       # object API, recorded on exit
        studio.add("fillet", id="fil", edges={"type": "edge", "parallel": "z"}, radius=3)
    h = doc.history("main")
    assert [x["author"] for x in h] == ["kofi", "ama", "ama", "ama"]
    assert h[0]["description"] == "rounded corners" and h[1]["description"] == "edited feature 'plate'"
    assert h[1]["id"] == m1 and h[-1]["description"] == "Document created"
    # older states stay readable and unchanged
    assert doc.regenerate(before, "ps").volume() == pytest.approx(60 * 30 * 5)
    assert doc.regenerate(m1, "ps").volume() == pytest.approx(60 * 30 * 8)
    assert doc.regenerate("main", "ps").volume() == pytest.approx((60 * 30 - (4 - math.pi) * 9) * 8)
    with doc.edit("main", "ps", "kofi") as studio:                          # nothing changed: no microversion
        studio.regenerate()
    assert len(doc.history("main")) == 4
    # restore adds history instead of rewriting it
    doc.restore("main", before, "ama")
    assert doc.regenerate("main", "ps").volume() == pytest.approx(9000) and len(doc.history("main")) == 5
    with pytest.raises(PdmError, match="no longer exists"):
        doc.apply("main", ops.update_feature("ps", "fil", {"radius": 1}), "ama")
    assert len(doc.history("main")) == 5                                     # a failed edit records nothing


def test_versions_are_fixed_and_branches_diverge(doc):
    doc.create_version("V1", "main", "ama", "first issue")
    doc.create_branch("lighten", "V1", "kofi")
    doc.apply("lighten", hole_ops("ps"), "kofi")
    doc.apply("main", ops.update_feature("ps", "plate", {"depth": 6}), "ama")
    assert doc.regenerate("V1", "ps").volume() == pytest.approx(9000)
    assert doc.regenerate("lighten", "ps").volume() == pytest.approx((1800 - math.pi * 36) * 5)
    assert doc.regenerate("main", "ps").volume() == pytest.approx(1800 * 6)
    with pytest.raises(PdmError, match="is a version and cannot be edited"):
        doc.apply("V1", ops.update_feature("ps", "plate", {"depth": 1}), "ama")
    with pytest.raises(PdmError, match="already used"):
        doc.create_version("V1", "main")
    with pytest.raises(PdmError, match="already used"):
        doc.create_branch("V1", "main")
    assert doc.history("lighten")[-2]["versions"] == ["V1"]
    assert doc.merge_base("main", "lighten") == doc.resolve("V1")
    doc.delete_branch("lighten")
    with pytest.raises(PdmError):
        doc.delete_branch("main")


def test_persistence_round_trip(doc, tmp_path):
    doc.create_version("V1")
    doc.create_branch("b", "V1")
    doc.apply("b", hole_ops("ps"), "kofi")
    path = tmp_path / "bracket.doc.json"
    doc.save(path)
    again = Document.load(path)
    assert again.history("b") == doc.history("b") and again.versions == doc.versions
    assert again.regenerate("b", "ps").volume() == pytest.approx(doc.regenerate("b", "ps").volume())
    again.apply("b", ops.update_feature("ps", "plate", {"depth": 7}), "ama")
    assert len(again.history("b")) == len(doc.history("b")) + 1
    data = json.loads(path.read_text())
    blob = next(iter(data["objects"]))
    data["objects"][blob]["name"] = "tampered"
    with pytest.raises(PdmError, match="damaged"):
        Document.from_dict(data)


# ----------------------------------------------------------------------------- compare
def test_feature_diff(doc):
    doc.create_version("V1")
    doc.apply("main", hole_ops("ps"), "kofi")
    doc.apply("main", [ops.update_feature("ps", "plate", {"depth": 8}, name="Base plate"),
                       ops.add_feature("ps", FILLET, after="plate"),
                       ops.set_properties("ps", part_number="BRK-001")], "ama")
    d = doc.diff("V1", "main")["elements"]["ps"]
    assert d["status"] == "modified"
    assert d["summary"]["added"] == ["features:fil", "features:hs", "features:cut"]
    assert d["summary"]["modified"] == ["features:plate"] and d["summary"]["other"] == ["$properties.part_number"]
    by_path = {c["path"]: c for c in d["changes"]}
    assert by_path["features[plate].params.depth"]["before"] == 5 and by_path["features[plate].params.depth"]["after"] == 8
    assert by_path["features[plate].name"]["after"] == "Base plate"
    assert doc.diff("main", "main")["identical"]
    back = doc.diff("main", "V1")["elements"]["ps"]["summary"]
    assert set(back["removed"]) == {"features:fil", "features:hs", "features:cut"}
    doc.apply("main", ops.move_feature("ps", "fil", after="cut"), "ama")
    assert doc.diff(doc.history("main")[1]["id"], "main")["elements"]["ps"]["summary"]["reordered"]


def test_geometry_compare(doc):
    doc.create_version("V1")
    doc.apply("main", hole_ops("ps") + [ops.update_feature("ps", "plate", {"depth": 8})], "kofi")
    c = doc.compare_geometry("V1", "main", "ps", meshes=True)
    body = c["bodies"][0]
    assert body["status"] == "changed" and not c["identical"]
    assert body["removed_volume"] == pytest.approx(math.pi * 36 * 5, rel=1e-6)            # the hole through the old plate
    assert body["added_volume"] == pytest.approx((1800 - math.pi * 36) * 3, rel=1e-6)      # the extra 3 mm
    assert body["common_volume"] == pytest.approx((1800 - math.pi * 36) * 5, rel=1e-6)
    assert c["volume_change"] == pytest.approx(body["added_volume"] - body["removed_volume"])
    assert "cut.side.C1" in body["faces_added"] and len(body["added_mesh"]["triangles"]) > 0
    assert len(body["removed_mesh"]["vertices"]) > 0
    # a change that does not alter the shape compares as the same
    doc.apply("main", ops.update_feature("ps", "plate", name="renamed"), "ama")
    assert doc.compare_geometry(doc.history("main")[1]["id"], "main", "ps")["identical"]
    # added and removed bodies
    s = Sketch(); s.rectangle(100, 0, 110, 10)
    doc.apply("main", [ops.add_feature("ps", {"id": "sk2", "type": "sketch", "params": {"plane": "top", **s.to_dict()}}),
                       ops.add_feature("ps", {"id": "lug", "type": "extrude", "params": {"profile": "sk2", "depth": 4}})], "ama")
    rows = {r["id"]: r for r in doc.compare_geometry("V1", "main", "ps")["bodies"]}
    assert rows["lug"]["status"] == "added" and rows["lug"]["volume_b"] == pytest.approx(400)
    assert {r["id"]: r["status"] for r in doc.compare_geometry("main", "V1", "ps")["bodies"]}["lug"] == "removed"


# ----------------------------------------------------------------------------- merge
def test_merge_combines_independent_changes(doc):
    doc.create_branch("lighten", "main", "kofi")
    doc.apply("lighten", hole_ops("ps"), "kofi")
    doc.apply("lighten", ops.update_feature("ps", "plate", {"depth": 8}), "kofi")
    doc.apply("main", ops.add_feature("ps", FILLET), "ama")
    doc.apply("main", ops.update_feature("ps", "plate", name="Base"), "ama")       # same feature, different field
    assert doc.merge("lighten", "main", "ama", dry_run=True)["status"] == "clean"
    head = doc.resolve("main")
    r = doc.merge("lighten", "main", "ama")
    assert r["status"] == "merged" and r["regeneration_errors"] == {}
    feats = doc.data("main", "ps")["features"]
    assert [f["id"] for f in feats] == ["sk", "plate", "hs", "cut", "fil"]
    assert feats[1]["params"]["depth"] == 8 and feats[1]["name"] == "Base"
    assert doc.regenerate("main", "ps").volume() == pytest.approx((1800 - (4 - math.pi) * 9 - math.pi * 36) * 8, rel=1e-9)
    h = doc.history("main")[0]
    assert h["merge"] and h["parents"] == [head, doc.resolve("lighten")]
    assert doc.merge("lighten", "main", "ama")["status"] == "up_to_date"
    # merging main back is a fast-forward of content
    assert doc.merge("main", "lighten", "kofi")["status"] in ("merged", "fast_forward")
    assert doc.diff("main", "lighten")["identical"]


def test_merge_conflicts_are_reported_and_resolved(doc):
    doc.create_branch("b", "main")
    doc.apply("main", ops.update_feature("ps", "plate", {"depth": 10}), "ama")
    doc.apply("b", ops.update_feature("ps", "plate", {"depth": 12}), "kofi")
    doc.apply("b", ops.add_feature("ps", FILLET), "kofi")
    head = doc.resolve("main")
    with pytest.raises(MergeConflict) as e:
        doc.merge("b", "main", "ama")
    assert e.value.conflicts == [{"path": "ps.data.features[plate].params.depth", "base": 5, "ours": 10, "theirs": 12}]
    assert doc.resolve("main") == head                                      # nothing changed
    assert doc.merge("b", "main", "ama", dry_run=True)["status"] == "conflicts"
    r = doc.merge("b", "main", "ama", resolve={"ps.data.features[plate].params.depth": {"value": 11}})
    assert r["status"] == "merged"
    feats = {f["id"]: f for f in doc.data("main", "ps")["features"]}
    assert feats["plate"]["params"]["depth"] == 11 and "fil" in feats       # the non-conflicting change still came over
    # delete on one side, edit on the other
    doc.create_branch("c", "main")
    doc.apply("main", ops.remove_feature("ps", "fil"), "ama")
    doc.apply("c", ops.update_feature("ps", "fil", {"radius": 5}), "kofi")
    with pytest.raises(MergeConflict):
        doc.merge("c", "main", "ama")
    doc.merge("c", "main", "ama", resolve="theirs")
    assert {f["id"]: f for f in doc.data("main", "ps")["features"]}["fil"]["params"]["radius"] == 5


def test_merge_reports_features_broken_by_the_combination(doc):
    doc.create_branch("b", "main")
    doc.apply("b", hole_ops("ps", x=55, y=15, r=3), "kofi")                 # hole near the end of the plate
    s = Sketch(); s.rectangle(0, 0, 40, 30)                                 # main shortens the plate
    doc.apply("main", ops.update_feature("ps", "sk", {"entities": s.to_dict()["entities"],
                                                    "constraints": s.to_dict()["constraints"]}), "ama")
    r = doc.merge("b", "main", "ama")
    assert r["status"] == "merged" and "cut" in r["regeneration_errors"]["ps"]


# ----------------------------------------------------------------------------- live collaboration
def test_two_people_edit_the_same_part_studio(doc):
    hub = Hub(doc)
    got_a, got_b = [], []
    a = hub.join("ama", send=got_a.append)
    b = hub.join("kofi", send=got_b.append)
    assert a["microversion"] == b["microversion"] and [p["user"] for p in b["people"]] == ["ama"]
    assert got_a[-1]["type"] == "joined" and got_a[-1]["user"] == "kofi" and a["color"] != b["color"]
    base = a["microversion"]
    # both edit from the same state, different features: both apply, nobody is blocked
    r1 = hub.submit(a["client"], ops.update_feature("ps", "plate", {"depth": 8}), base)
    r2 = hub.submit(b["client"], hole_ops("ps"), base)
    assert r1["status"] == r2["status"] == "applied" and r2["concurrent"] == 1 and r2["overwrote"] == []
    assert doc.regenerate("main", "ps").volume() == pytest.approx((1800 - math.pi * 36) * 8)
    commit = next(e for e in got_b if e["type"] == "commit")
    assert commit["author"] == "ama" and commit["ops"][0]["set"] == {"params.depth": 8}
    assert commit["status"]["ps"]["ok"] and commit["parent"] == base
    assert [e["type"] for e in got_b if e["type"] in ("commit", "status")] == ["commit", "status"]   # own edit: status only
    # same parameter from the same stale state: last writer wins and is told
    base = doc.resolve("main")
    hub.submit(a["client"], ops.update_feature("ps", "plate", {"depth": 9}), base)
    r = hub.submit(b["client"], ops.update_feature("ps", "plate", {"depth": 10}), base)
    assert r["status"] == "applied" and r["overwrote"] == ["ama"]
    assert doc.data("main", "ps")["features"][1]["params"]["depth"] == 10
    r = hub.submit(a["client"], ops.update_feature("ps", "plate", {"depth": 11}), base, strict=True)
    assert r["status"] == "rejected" and r["conflicts_with"] == ["kofi"]
    # editing something another person just deleted is rejected, with the head to reload from
    base = doc.resolve("main")
    hub.submit(a["client"], [ops.remove_feature("ps", "cut"), ops.remove_feature("ps", "hs")], base)
    r = hub.submit(b["client"], ops.update_feature("ps", "hs", {"plane": "top"}), base)
    assert r == {"status": "rejected", "reason": "feature 'hs' no longer exists", "microversion": doc.resolve("main")}
    # a broken edit is still recorded and everyone sees which feature failed
    hub.submit(a["client"], ops.add_feature("ps", {"id": "bad", "type": "fillet", "params": {"edges": "edge:nope|x", "radius": 1}}))
    assert "bad" in got_b[-1]["status"]["ps"]["errors"]
    hub.leave(b["client"])
    assert got_a[-1] == {"type": "left", "client": b["client"], "user": "kofi"}


def test_presence_branches_and_protocol(doc):
    hub = Hub(doc)
    a = hub.join("ama")
    b = hub.join("kofi")
    c = hub.join("esi")
    doc.create_branch("idea", "main", "esi")
    assert hub.handle(c["client"], {"type": "branch", "branch": "idea", "request": 1})["microversion"] == doc.resolve("idea")
    hub.poll(a["client"]); hub.poll(b["client"]); hub.poll(c["client"])
    hub.presence(a["client"], element="ps", cursor=[10.0, 5.0, 5.0], selection=["face:plate.end"], editing="plate")
    seen = hub.poll(b["client"])
    assert seen == [{"type": "presence", "client": a["client"], "user": "ama", "color": a["color"], "branch": "main",
                     "presence": {"element": "ps", "cursor": [10.0, 5.0, 5.0], "selection": ["face:plate.end"],
                                  "editing": "plate"}}]
    assert hub.poll(c["client"]) == []                                       # other branch: not disturbed
    r = hub.handle(b["client"], {"type": "presence", "state": {"element": "ps", "editing": "plate"}, "request": 7})
    assert r == {"type": "reply", "request": 7, "also_editing": ["ama"]}     # told, not locked
    assert hub.handle(b["client"], {"type": "submit", "ops": [ops.update_feature("ps", "plate", {"depth": 6})],
                                    "base": b["microversion"]})["status"] == "applied"
    assert [e["type"] for e in hub.poll(a["client"])] == ["presence", "commit"]
    assert hub.poll(c["client"]) == []                                       # edits on main do not reach the branch
    assert hub.handle(c["client"], {"type": "data", "element": "ps"})["data"]["features"][1]["params"]["depth"] == 5
    assert hub.handle(b["client"], {"type": "nonsense", "request": 3}) == {
        "type": "error", "request": 3, "reason": "unknown message type 'nonsense'"}
    assert hub.handle("ghost", {"type": "people"})["type"] == "error"
    assert hub.handle(b["client"], {"type": "create_version", "name": "V1"})["version"]["author"] == "kofi"
    assert hub.poll(c["client"])[-1]["type"] == "version"                    # document-wide events reach everyone
    hub.handle(c["client"], {"type": "submit", "ops": hole_ops("ps")})
    merged = hub.handle(b["client"], {"type": "merge", "source": "idea"})["merge"]
    assert merged["status"] == "merged" and hub.poll(a["client"])[-1]["reload"]
    assert {p["user"] for p in hub.handle(a["client"], {"type": "people"})["people"]} == {"kofi"}
    with pytest.raises(PdmError):
        hub.presence(a["client"], nonsense=1)


def test_comments_and_task_assignment(doc):
    hub = Hub(doc)
    a, b = hub.join("ama"), hub.join("kofi")
    c1 = hub.handle(a["client"], {"type": "comment", "text": "@kofi is 5 mm enough here?", "element": "ps",
                                  "anchor": {"feature": "plate", "face": "plate.end", "point": [30, 15, 5]}})["comment"]
    assert c1["mentions"] == ["kofi"] and c1["microversion"] == doc.resolve("main") and c1["task"] is None
    assert hub.poll(b["client"])[-1]["comment"]["id"] == c1["id"]
    hub.handle(b["client"], {"type": "reply", "comment": c1["id"], "text": "No, checking 8 mm. @ama"})
    t = hub.handle(a["client"], {"type": "assign", "comment": c1["id"], "assignee": "kofi", "due": "2027-01-15"})["comment"]
    assert t["task"] == {"assignee": "kofi", "assigned_by": "ama", "status": "open", "due": "2027-01-15", "done_by": None}
    c2 = hub.comments.add("kofi", "Add drain hole", element="ps", assignee="ama")
    assert [x["id"] for x in hub.handle(b["client"], {"type": "inbox"})["inbox"]] == [c1["id"]]
    assert {x["id"] for x in hub.comments.inbox("ama")} == {c1["id"], c2["id"]}
    assert [x["id"] for x in hub.comments.tasks("kofi", "open")] == [c1["id"]]
    assert [x["id"] for x in hub.comments.list(element="ps", feature="plate")] == [c1["id"]]
    done = hub.handle(b["client"], {"type": "task", "comment": c1["id"], "status": "done"})["comment"]
    assert done["resolved"] and done["task"]["done_by"] == "kofi" and hub.comments.inbox("kofi") == []
    assert hub.poll(a["client"])[-1]["action"] == "task"
    hub.comments.resolve(c1["id"], "ama", False)
    assert not hub.comments.list()[0]["resolved"]
    with pytest.raises(PdmError, match="only the author"):
        hub.comments.delete(c2["id"], "ama")
    with pytest.raises(PdmError, match="not a task"):
        hub.comments.set_task_status(hub.comments.add("ama", "note")["id"], "ama", "done")
    assert len(Document.from_dict(doc.to_dict()).comments) == 3              # comments are saved with the document
    late = hub.join("esi")
    assert len(late["comments"]) == 3 and {p["user"] for p in late["people"]} == {"ama", "kofi"}


def test_websocket_server(doc, tmp_path):
    websockets = pytest.importorskip("websockets")
    uvicorn = pytest.importorskip("uvicorn")
    from pdm.server import Sessions, create_app
    sessions = Sessions(str(tmp_path))
    sessions.add(doc)
    server = uvicorn.Server(uvicorn.Config(create_app(sessions), host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]

    async def scenario():
        url = f"ws://127.0.0.1:{port}/ws/{doc.id}"
        async with websockets.connect(url + "?user=ama") as wa, websockets.connect(url + "?user=kofi") as wb:
            sa, sb = json.loads(await wa.recv()), json.loads(await wb.recv())
            joined = json.loads(await wa.recv())
            await wb.send(json.dumps({"type": "presence", "request": 1, "state": {"element": "ps", "cursor": [1, 2, 3]}}))
            presence = json.loads(await wa.recv())
            await wa.send(json.dumps({"type": "submit", "request": 2, "base": sa["microversion"],
                                      "ops": [ops.update_feature("ps", "plate", {"depth": 9})]}))
            events = [json.loads(await wb.recv()) for _ in range(2)]
            mine = [json.loads(await wa.recv()) for _ in range(2)]
            return sa, sb, joined, presence, events, mine
    try:
        sa, sb, joined, presence, events, mine = asyncio.run(asyncio.wait_for(scenario(), 60))
    finally:
        server.should_exit = True
        thread.join(10)
    assert sa["type"] == "session" and sa["user"] == "ama" and sb["people"][0]["user"] == "ama"
    assert joined["type"] == "joined" and presence["presence"]["cursor"] == [1, 2, 3]
    commit = next(e for e in events if e["type"] == "commit")
    assert commit["author"] == "ama" and commit["status"]["ps"]["ok"]
    assert {m["type"] for m in mine} == {"reply", "status"}
    saved = Document.load(tmp_path / f"{doc.id}.doc.json")                   # no save button: already on disk
    assert saved.data("main", "ps")["features"][1]["params"]["depth"] == 9


# ----------------------------------------------------------------------------- releases
def test_revision_schemes():
    alpha = RevisionScheme()
    seq, r = [], None
    for _ in range(22):
        r = alpha.next(r)
        seq.append(r)
    assert seq[:10] == list("ABCDEFGHJK") and seq[19] == "Y" and seq[20:] == ["AA", "AB"]     # no I O Q S X Z
    assert all(ch not in "".join(seq) for ch in "IOQSXZ")
    assert [alpha.label(alpha.index(x)) for x in ("A", "Y", "AA", "BY", "AAA")] == ["A", "Y", "AA", "BY", "AAA"]
    num = RevisionScheme("numeric", start=1, width=2)
    assert [num.first(), num.next("01"), num.next("09")] == ["01", "02", "10"]
    custom = RevisionScheme("custom", labels=["P1", "P2", "A"])
    assert custom.next("P2") == "A"
    with pytest.raises(PdmError):
        custom.next("A")
    with pytest.raises(PdmError):
        alpha.index("I")


def assembly_doc():
    d = Document("hinge", author="ama", clock=Clock())
    base, arm = plate_studio(60, 30, 5), plate_studio(40, 20, 4)
    d.add_element("main", base, "ama", element="base", properties={"part_number": "HNG-001", "description": "Base plate",
                                                                   "material": "AL 6061", "density": 2700})
    d.add_element("main", arm, "ama", element="arm", properties={"part_number": "HNG-002", "description": "Arm",
                                                                 "material": "S235"})
    asm = Assembly("hinge", {"base": base, "arm": arm})
    asm.insert("base", id="b", fixed=True)
    asm.insert("arm", id="a1", at=(0, 40, 0))
    asm.insert("arm", id="a2", at=(0, 70, 0))
    for n in range(4):
        asm.insert_standard(kind="hex_bolt", size="M6", length=20, id=f"bolt{n}", at=(100 + 20 * n, 0, 0))
    d.add_element("main", asm, "ama", element="asm", studios={"base": "base", "arm": "arm"},
                  properties={"part_number": "HNG-100", "description": "Hinge assembly"})
    return d


def test_bom_is_generated_from_the_assembly():
    d = assembly_doc()
    rel = Releases(d)
    bom = rel.bom("main", "asm")
    rows = {r["part_number"]: r for r in bom["rows"]}
    assert [r["item"] for r in bom["rows"]] == [1, 2, 3] and bom["total_quantity"] == 7
    assert rows["HNG-002"]["quantity"] == 2 and rows["HNG-002"]["instances"] == ["a1", "a2"]
    assert rows["HNG-001"]["unit_mass_kg"] == pytest.approx(9000e-9 * 2700)             # density from the part properties
    assert rows["HNG-002"]["total_mass_kg"] == pytest.approx(2 * 3200e-9 * 7850, rel=1e-6)
    bolt = bom["rows"][-1]
    assert bolt["standard"] and bolt["quantity"] == 4 and "M6" in bolt["part_number"] and bolt["state"] == "standard"
    assert rows["HNG-001"]["state"] == "unreleased" and bom["missing_part_numbers"] == []
    assert bom["total_mass_kg"] == pytest.approx(sum(r["total_mass_kg"] for r in bom["rows"]))
    csv_text = Releases.bom_csv(bom).splitlines()
    assert csv_text[0].startswith("Item,Part number,Revision") and csv_text[2].startswith("2,HNG-002,,Arm,S235,2,")
    assert csv_text[-1].split(",")[3:6] == ["Total", "", "7"]
    # the assembly follows its Part Studios on each branch
    d.create_branch("thicker", "main")
    d.apply("thicker", ops.update_feature("base", "plate", {"depth": 10}), "kofi")
    assert {r["part_number"]: r for r in rel.bom("thicker", "asm")["rows"]}["HNG-001"]["unit_mass_kg"] == pytest.approx(18000e-9 * 2700)
    assert {r["part_number"]: r for r in rel.bom("main", "asm")["rows"]}["HNG-001"]["unit_mass_kg"] == pytest.approx(9000e-9 * 2700)
    with pytest.raises(PdmError, match="used by assembly"):
        d.apply("main", {"op": "element.remove", "element": "arm"}, "ama")


def test_release_workflow_and_revisions():
    d = assembly_doc()
    rel = Releases(d, workflow={"approvers": ["kofi", "esi"], "required": "all"})
    r1 = rel.create("R1", ["base", "arm", "asm"], "main", "ama", notes="first issue")
    assert r1["state"] == "pending" and r1["version"] == "R1" and "R1" in d.versions
    assert [(i["part_number"], i["revision"]) for i in r1["items"]] == [("HNG-001", "A"), ("HNG-002", "A"), ("HNG-100", "A")]
    assert r1["items"][2]["bom"]["total_quantity"] == 7 and r1["items"][0]["volume_mm3"] == pytest.approx(9000)
    assert [x["id"] for x in rel.pending_for("kofi")] == [r1["id"]]
    with pytest.raises(PdmError, match="not an approver"):
        rel.approve("R1", "yaw")
    with pytest.raises(PdmError, match="revision A already exists"):
        rel.create("R1b", [{"element": "base", "revision": "A"}], "main", "ama")
    assert rel.approve("R1", "kofi", "checked drawings")["state"] == "pending"
    with pytest.raises(PdmError, match="already approved"):
        rel.approve("R1", "kofi")
    done = rel.approve("R1", "esi")
    assert done["state"] == "released" and rel.latest("HNG-001")["revision"] == "A" and rel.pending_for("esi") == []
    assert rel.latest("HNG-100")["approved_by"] == ["kofi", "esi"]
    # the released content is frozen even though work continues
    d.apply("main", ops.update_feature("base", "plate", {"depth": 6}), "ama")
    assert d.regenerate(rel.latest("HNG-001")["version"], "base").volume() == pytest.approx(9000)
    bom = rel.bom("main", "asm")
    assert {r["part_number"]: r["revision"] for r in bom["rows"] if not r["standard"]} == {"HNG-001": "A", "HNG-002": "A"}
    # next revision, rejected, then issued again under the same letter
    r2 = rel.create("R2", ["base"], "main", "ama")
    assert r2["items"][0]["revision"] == "B" and r2["items"][0]["previous_revision"] == "A"
    with pytest.raises(PdmError, match="needs a reason"):
        rel.reject("R2", "kofi")
    assert rel.reject("R2", "kofi", "wall too thin")["state"] == "rejected"
    with pytest.raises(PdmError, match="not pending"):
        rel.approve("R2", "esi")
    assert rel.latest("HNG-001")["revision"] == "A"
    d.apply("main", ops.update_feature("base", "plate", {"depth": 7}), "ama")
    r3 = rel.create("R3", ["base"], "main", "ama")
    assert r3["items"][0]["revision"] == "B"
    rel.approve("R3", "kofi"); rel.approve("R3", "esi")
    hist = rel.revision_history("HNG-001")
    assert [(h["revision"], h["state"], h["superseded_by"]) for h in hist] == [("A", "superseded", "B"), ("B", "released", None)]
    assert d.regenerate(hist[1]["version"], "base").volume() == pytest.approx(60 * 30 * 7)
    # withdraw, obsolete, audit trail
    r4 = rel.create("R4", ["arm"], "main", "ama")
    with pytest.raises(PdmError, match="only the author"):
        rel.withdraw("R4", "kofi")
    assert rel.withdraw("R4", "ama")["state"] == "withdrawn"
    assert rel.obsolete("R1", "esi", "replaced by HNG-200")["state"] == "obsolete"
    assert rel.revision_history("HNG-002")[0]["state"] == "obsolete" and rel.latest("HNG-002") is None
    assert [e["action"] for e in rel.audit_trail("R1")] == ["created", "submitted", "approved", "approved", "released", "obsoleted"]
    assert [e["user"] for e in rel.audit_trail("R1")] == ["ama", "ama", "kofi", "esi", "esi", "esi"]
    assert [x["name"] for x in rel.list("released")] == ["R3"]
    again = Releases(Document.from_dict(d.to_dict()))
    assert again.latest("HNG-001")["revision"] == "B" and again.workflow["approvers"] == ["kofi", "esi"]


def test_release_rules():
    d = assembly_doc()
    with pytest.raises(PdmError, match="at least one approver"):
        Releases(d).create("R", ["base"], "main", "ama")
    with pytest.raises(PdmError, match="cannot be the only approver"):
        Releases(d).create("R", ["base"], "main", "ama", approvers=["ama"])
    rel = Releases(d, RevisionScheme("numeric", width=2), {"approvers": ["kofi", "esi", "ama"], "required": 1})
    with pytest.raises(PdmError, match="cannot approve their own"):
        rel.approve(rel.create("R0", ["arm"], "main", "ama")["id"], "ama")
    assert rel.approve("R0", "esi")["state"] == "released" and rel.latest("HNG-002")["revision"] == "01"   # 1 of 3 is enough
    # a part without a number, or one that does not regenerate, cannot be released
    d.apply("main", ops.set_properties("base", part_number=None), "ama")
    with pytest.raises(PdmError, match="has no part number"):
        rel.create("R1", ["base"], "main", "ama")
    with pytest.raises(PdmError, match="parts without a part number"):
        rel.create("R1", ["asm"], "main", "ama")
    d.apply("main", [ops.set_properties("base", part_number="HNG-001"),
                     ops.add_feature("base", {"id": "bad", "type": "fillet", "params": {"edges": "edge:x|y", "radius": 1}})], "ama")
    with pytest.raises(PdmError, match="fail to regenerate"):
        rel.create("R1", ["base"], "main", "ama")
    assert "R1" not in d.versions                                           # a refused release leaves nothing behind
    d.apply("main", ops.remove_feature("base", "bad"), "ama")
    # an assembly can be required to contain only released parts
    strict = Releases(d, workflow={"require_released_children": True})
    with pytest.raises(PdmError, match="child HNG-001 is not released"):
        strict.create("R1", ["asm"], "main", "ama")
    ok = strict.create("R1", ["asm", "base"], "main", "ama")               # releasing the child together is fine
    assert [i["revision"] for i in ok["items"]] == ["01", "01"]
    # release events reach people who are connected
    hub = Hub(d)
    c = hub.join("kofi")
    strict.approve("R1", "kofi")
    assert [(e["type"], e["action"]) for e in hub.poll(c["client"])] == [("release", "released")]
