"""Ports a ship's variant switches on or off, and the items on them."""

import json
import xml.etree.ElementTree as ET

import pytest
import trimesh

from scsandbox import catalog, installs, loadout, models, tools, variants
from tests.test_loadout import ROOT, Z_UP, _entry, _item, _item_glb, _nodes

SHIP = """<Vehicle name="TEST_Base" id="modVehicle">
  <Parts id="xmlParts"><Part name="TEST_Base"><Parts><Part name="Tail"><Parts>
    <Part name="hardpoint_tail_turret" class="ItemPort" skipPart="1" id="partTurret">
      <ItemPort minSize="4" flags="$uneditable invisible" id="compTurret"><Types><Type type="Turret"/></Types></ItemPort></Part>
    <Part name="hardpoint_cap" class="ItemPort" id="partCap"><ItemPort flags="uneditable"/></Part>
    <Part name="hardpoint_tube" class="ItemPort"><ItemPort flags="uneditable invisible"/></Part>
    <Part name="hardpoint_nose" class="ItemPort" id="partNose"><ItemPort Flags="$editable"/></Part>
  </Parts></Part></Parts></Part></Parts>
  <Modifications>
    <Modification name="TEST_Steel" patchFile=""><Elems>
      <Elem idRef="partTurret" name="skippart" value="0"/><Elem idRef="compTurret" name="flags" value="$uneditable"/>
      <Elem idRef="partCap" name="skipPart" value="1"/><Elem idRef="partNose" name="name" value="hardpoint_front"/>
      <Elem idRef="nowhere" name="flags" value=""/></Elems></Modification>
    <Modification name="Patched" patchfile="Modifications/TEST_Patched"><Elems>
      <Elem idRef="patchGun" name="flags" value=""/></Elems></Modification>
  </Modifications></Vehicle>"""
PATCH = """<Modifications><Parts id="xmlParts"><Part name="TEST_Patched"><Parts>
  <Part name="hardpoint_tail_turret"><ItemPort flags="invisible" id="patchGun"/></Part></Parts></Part></Parts></Modifications>"""


def _changes(modification, read=lambda name: None):
    return variants.port_changes(ET.fromstring(SHIP), modification, read)


def test_the_base_ship_hides_what_its_file_hides():
    got = _changes("")
    assert {p for p, c in got.items() if c["hidden"]} == {"hardpoint_tail_turret", "hardpoint_tube"}


def test_a_variant_switches_ports_on_and_off():
    got = _changes("test_steel")
    assert got["hardpoint_tail_turret"] == {"was_hidden": True, "hidden": False}
    assert got["hardpoint_cap"] == {"was_hidden": False, "hidden": True}
    assert got["hardpoint_tube"] == {"was_hidden": True, "hidden": True}
    assert "hardpoint_front" in got and "hardpoint_nose" not in got


def test_a_patch_file_comes_before_the_single_changes():
    asked = []
    got = _changes("Patched", lambda name: asked.append(name) or ET.fromstring(PATCH))
    assert asked == ["Modifications/TEST_Patched"]
    assert got == {"hardpoint_tail_turret": {"was_hidden": True, "hidden": False}}
    # a patch that isn't in the game files: nothing is known, so nothing is touched
    assert _changes("Patched") == {}


@pytest.fixture
def steel(tmp_path, monkeypatch):
    """A variant whose tail turret and its gun are hidden in the shared vehicle file."""
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    loadout._slot_cache.clear()
    variants._cache.clear()
    inst = installs.Install(channel="LIVE", path=tmp_path / "game", version="1.0", change="1")
    rec = catalog.build_dir(inst) / "records"

    def modeled(name, type_, size, *ports):
        r = _item(name, type_, size)
        r["_RecordValue_"]["Components"] += [
            {"_Type_": "SGeometryResourceParams", "Geometry": {"Geometry": {"Geometry": {"path": f"Objects/{name}.cga"}}}},
            {"_Type_": "SItemPortContainerComponentParams", "Ports": [
                {"Name": p, "AttachmentImplementation": {"Helper": {"Helper": {"Name": bone}}}} for p, bone in ports]}]
        return r
    ship = {"_RecordName_": "EntityClassDefinition.TEST_Steel", "_RecordValue_": {"Components": [
        {"_Type_": "VehicleComponentParams", "vehicleDefinition": "scripts/entities/vehicles/implementations/xml/test_base.xml",
         "modification": "TEST_Steel"},
        {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
            _entry("hardpoint_tail_turret", "TEST_Tail", nested=[_entry("turret_left", "TEST_Gun")]),
            _entry("hardpoint_cap", "TEST_Cap"), _entry("hardpoint_tube", "TEST_Gun")]}}]}}
    for rel, doc in {"spaceships/test_steel.json": ship,
                     "scitem/ships/turret/test_tail.json": modeled("TEST_Tail", "Turret", 4, ("turret_left", "hardpoint_weapon_01")),
                     "scitem/ships/weapons/test_gun.json": modeled("TEST_Gun", "WeaponGun", 2),
                     "scitem/ships/misc/test_cap.json": modeled("TEST_Cap", "Misc", 1)}.items():
        p = rec / ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc))
    rows = [r for p in rec.rglob("*.json") if (r := catalog.parse_record(p, rec, {}))]
    catalog.write_index(catalog.db_path(inst), rows, inst.to_json())
    con = catalog.connect(inst)
    asset = dict(con.execute("SELECT * FROM assets WHERE record = 'TEST_Steel'").fetchone())
    con.close()
    runs = []

    def run(settings, command, install=None, **values):
        runs.append(command)
        folder = models.Path(values["out"]) / variants.FOLDER
        folder.mkdir(parents=True)
        (folder / "TEST_Base.xml").write_text(SHIP)
        return ""
    monkeypatch.setattr(tools, "run", run)
    return inst, asset, runs


def _file(path, *tree):
    models._write_glb(path, _nodes(*tree), b"", 2)
    return path


def test_the_parts_a_variant_adds_are_put_on_with_their_guns(steel, tmp_path, monkeypatch):
    inst, asset, runs = steel
    parts = {"TEST_Tail": _file(tmp_path / "tail.glb", ("CryEngine_Z_up", {"matrix": Z_UP}, ("mount", ("hardpoint_weapon_01",)))),
             "TEST_Gun": tmp_path / "gun.glb"}
    _item_glb(parts["TEST_Gun"])   # one with a real mesh
    monkeypatch.setattr(models, "glb_for", lambda i, s, a, variant, log=print: parts[a["record"]])
    ship = _file(tmp_path / "ship.glb", ("ship", ("hardpoint_tail_turret",), ("hardpoint_cap", ("TEST_Cap", ("cap",))),
                                         ("hardpoint_tube",)))
    assert loadout.fix_missing_parts(ship, inst, {}, asset, "preview", log=lambda *_: None) == 2
    doc = models._read_glb(ship)[0]
    names = lambda i: [doc["nodes"][c]["name"] for c in doc["nodes"][i].get("children", [])]  # noqa: E731
    assert [names(i) for i in range(4)] == [["hardpoint_tail_turret", "hardpoint_cap", "hardpoint_tube"], ["TEST_Tail"], [], ["cap"]]
    # the turret has its gun, which can be swapped; the tube the game hides isn't a slot
    slots = loadout.slots(inst, asset)
    assert [s["id"] for s in slots] == ["hardpoint_tail_turret/turret_left"]
    host, gun = loadout.locate(doc, [slots[0]["path"]])[("hardpoint_tail_turret", "turret_left")]
    assert doc["nodes"][host]["name"] == "hardpoint_weapon_01" and names(gun) == ["behr_barrel"]
    # and its mesh came along whole
    _, bin_, _ = models._read_glb(ship)
    assert len(bin_) >= doc["buffers"][0]["byteLength"] > 0
    assert trimesh.load(ship, force="scene").extents.max() == pytest.approx(4)
    # once per file, and the vehicle files are read once
    (tmp_path / "ship.glb.parts").unlink()
    assert loadout.fix_missing_parts(ship, inst, {}, asset, "preview", log=lambda *_: None) == 0
    assert runs == ["extract_xml"]


def test_unreadable_vehicle_files_change_nothing_and_are_tried_again(steel, tmp_path, monkeypatch):
    inst, asset, _ = steel

    def fail(*a, **k):
        raise tools.ToolError("no")
    monkeypatch.setattr(tools, "run", fail)
    ship = _file(tmp_path / "ship.glb", ("ship", ("hardpoint_tail_turret",), ("hardpoint_cap", ("TEST_Cap",))))
    before = ship.read_bytes()
    assert loadout.fix_missing_parts(ship, inst, {}, asset, "preview", log=lambda *_: None) == 0
    assert ship.read_bytes() == before and not (tmp_path / "ship.glb.parts").exists()
    assert len(loadout.slots(inst, asset)) == 2 and not loadout._slot_cache
