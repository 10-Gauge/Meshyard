import json
import re

import numpy as np
import pytest
import trimesh

from scsandbox import catalog, installs, loadout, models

ROOT = "libs/foundry/records/entities"
Z_UP = [1.0, 0, 0, 0, 0, 0, -1.0, 0, 0, 1.0, 0, 0, 0, 0, 0, 1.0]  # the exports' CryEngine_Z_up root


def _item(name, type_, size, required=""):
    return {"_RecordName_": f"EntityClassDefinition.{name}", "_RecordValue_": {"Components": [
        {"_Type_": "SAttachableComponentParams",
         "AttachDef": {"Type": type_, "Size": size, "RequiredTags": required}}]}}


def _entry(port, name="", ref=None, nested=None):
    return {"itemPortName": port, "entityClassName": name, "entityClassReference": ref,
            "loadout": {"entries": nested} if nested else None}


@pytest.fixture
def build(tmp_path, monkeypatch):
    """A tiny indexed build: a ship with a gimbaled nose gun, a fixed wing gun, a missile
    rack and a seat, and some guns and racks to swap in."""
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    loadout._slot_cache.clear()
    inst = installs.Install(channel="LIVE", path=tmp_path / "game", version="1.0", change="1")
    rec = catalog.build_dir(inst) / "records"
    files = {
        "spaceships/test_ship.json": {"_RecordName_": "EntityClassDefinition.TEST_Ship", "_RecordValue_": {"Components": [
            {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
                _entry("hardpoint_seat_pilot", "TEST_Seat"),
                _entry("hardpoint_gun_nose", ref=f"file://./../../{ROOT}/scitem/ships/weapon_mounts/mount_gimbal_s3.json",
                       nested=[_entry("hardpoint_class_2", ref=f"file://./../../{ROOT}/scitem/ships/weapons/klwe_laserrepeater_s3.json")]),
                _entry("hardpoint_gun_wing", "BEHR_LaserCannon_S2"),
                _entry("hardpoint_missilerack_left", "MRCK_S03_Single"),
            ]}}]}},
        "scitem/ships/seat/test_seat.json": _item("TEST_Seat", "Seat", 1),
        "scitem/ships/weapon_mounts/mount_gimbal_s3.json": _item("Mount_Gimbal_S3", "Turret", 3),
        "scitem/ships/weapons/klwe_laserrepeater_s3.json": _item("KLWE_LaserRepeater_S3", "WeaponGun", 3),
        "scitem/ships/weapons/behr_lasercannon_s3.json": _item("BEHR_LaserCannon_S3", "WeaponGun", 3),
        "scitem/ships/weapons/behr_lasercannon_s3_lowpoly.json": _item("BEHR_LaserCannon_S3_lowpoly", "WeaponGun", 3),
        "scitem/ships/weapons/anvl_bespoke_s3.json": _item("ANVL_Bespoke_S3", "WeaponGun", 3, required="hornet_only"),
        "scitem/ships/weapons/behr_lasercannon_s2.json": _item("BEHR_LaserCannon_S2", "WeaponGun", 2),
        "scitem/ships/weapons/mining_laser_s3.json": _item("Mining_Laser_S3", "WeaponMining", 3),
        "scitem/ships/missile_racks/mrck_s03_single.json": _item("MRCK_S03_Single", "MissileLauncher", 3),
        "scitem/ships/missile_racks/mrck_s03_dual.json": _item("MRCK_S03_Dual", "MissileLauncher", 3),
    }
    for rel, doc in files.items():
        p = rec / ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc))
    rows = [r for p in rec.rglob("*.json") if (r := catalog.parse_record(p, rec, {}))]
    catalog.write_index(catalog.db_path(inst), rows, inst.to_json())
    con = catalog.connect(inst)
    ship = dict(con.execute("SELECT * FROM assets WHERE record = 'TEST_Ship'").fetchone())
    con.close()
    return inst, ship


def test_slots_reach_guns_through_mounts_and_offer_the_same_type_and_size(build):
    inst, ship = build
    slots = {s["id"]: s for s in loadout.slots(inst, ship)}
    # the seat and the mount itself aren't weapons; the gun on the mount is
    assert list(slots) == ["hardpoint_gun_nose/hardpoint_class_2", "hardpoint_gun_wing", "hardpoint_missilerack_left"]
    nose = slots["hardpoint_gun_nose/hardpoint_class_2"]
    assert (nose["default"]["record"], nose["size"], nose["type"]) == ("KLWE_LaserRepeater_S3", 3, "WeaponGun")
    # same type and size only: no distance model, no item made for another ship's port,
    # no size 2 gun and no mining laser
    assert [o["record"] for o in nose["options"]] == ["BEHR_LaserCannon_S3"]
    assert slots["hardpoint_gun_wing"]["options"] == []
    assert [o["record"] for o in slots["hardpoint_missilerack_left"]["options"]] == ["MRCK_S03_Dual"]
    assert slots["hardpoint_missilerack_left"]["label"] == "Missile rack left"


def test_mount_kinds_go_by_what_each_mount_carries(build):
    inst, ship = build
    root = catalog.build_dir(inst) / "records" / ROOT / "spaceships/test_turrets.json"
    turret = lambda name, *nested: {"itemPortName": f"hardpoint_{name}", "entityClassReference": _turret(name, nested)}  # noqa: E731

    def _turret(name, nested):
        r = _item(f"TEST_{name}_turret", "Turret", 3)
        r["_RecordValue_"]["Components"].append({"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": list(nested)}})
        return r
    gimbal = _entry("turret_left", ref=f"file://./../../{ROOT}/scitem/ships/weapon_mounts/mount_gimbal_s3.json",
                    nested=[_entry("hardpoint_class_2", "BEHR_LaserCannon_S3")])
    root.write_text(json.dumps({"_RecordName_": "EntityClassDefinition.TEST_Turrets", "_RecordValue_": {"Components": [
        {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
            turret("top", gimbal), turret("camera"), turret("tail", _entry("tool", "Mining_Laser_S3")),
            gimbal, _entry("hardpoint_missilerack_left", "MRCK_S03_Single")]}}]}}))
    kinds = loadout.mount_kinds(inst, {"record_path": f"{ROOT}/spaceships/test_turrets.json"})
    assert {k: next(iter(v.values())) for k, v in kinds.items()} == {
        "hardpoint_top": "turret", "hardpoint_camera": "", "hardpoint_tail": "tool", "turret_left": "gun",
        "hardpoint_missilerack_left": "rack"}


def test_picks_are_checked_against_their_slot(build):
    inst, ship = build
    assert loadout.check(inst, ship, {"hardpoint_gun_nose/hardpoint_class_2": "behr_lasercannon_s3"}) == \
        {"hardpoint_gun_nose/hardpoint_class_2": "BEHR_LaserCannon_S3"}
    # the default is no swap at all
    assert loadout.check(inst, ship, {"hardpoint_gun_nose/hardpoint_class_2": "KLWE_LaserRepeater_S3"}) == {}
    with pytest.raises(ValueError):
        loadout.check(inst, ship, {"hardpoint_gun_nose/hardpoint_class_2": "BEHR_LaserCannon_S2"})
    with pytest.raises(ValueError):
        loadout.check(inst, ship, {"hardpoint_nowhere": "BEHR_LaserCannon_S3"})


def _ship_glb(path, ports=("hardpoint_gun_nose",)):
    """Z-up root > ship > nose hardpoint > gimbal > class_2 port > the default gun (a box)."""
    sc = trimesh.Scene()
    tf = trimesh.transformations
    sc.graph.update(frame_to="CryEngine_Z_up", frame_from=sc.graph.base_frame,
                    matrix=np.array(Z_UP).reshape(4, 4).T)
    sc.add_geometry(trimesh.creation.box((4, 10, 2)), node_name="hull", geom_name="hull", parent_node_name="CryEngine_Z_up")
    for k, hp in enumerate(ports):
        tag = "" if k == 0 else f"__copy{k}"   # glTF names may repeat; trimesh's frames can't
        sc.graph.update(frame_to=hp, frame_from="hull", matrix=tf.translation_matrix([k * 2, 5, -1]))
        sc.graph.update(frame_to="Mount_Gimbal_S3" + tag, frame_from=hp)
        sc.graph.update(frame_to="hardpoint_class_2" + tag, frame_from="Mount_Gimbal_S3" + tag,
                        matrix=tf.rotation_matrix(0.3, [0, 0, 1]))
        sc.graph.update(frame_to="KLWE_LaserRepeater_S3" + tag, frame_from="hardpoint_class_2" + tag)
        sc.add_geometry(trimesh.creation.box((0.5, 3, 0.5)), node_name="klwe_body" + tag, geom_name="klwe_body",
                        parent_node_name="KLWE_LaserRepeater_S3" + tag)
    sc.export(path)
    doc, bin_, v = models._read_glb(path)
    for nd in doc["nodes"]:
        nd["name"] = re.sub(r"__copy\d+$", "", nd.get("name", ""))
    models._write_glb(path, doc, bin_, v)


def _item_glb(path):
    """An item exported on its own: the Z-up root, then its parts."""
    sc = trimesh.Scene()
    sc.graph.update(frame_to="CryEngine_Z_up", frame_from=sc.graph.base_frame,
                    matrix=np.array(Z_UP).reshape(4, 4).T)
    sc.add_geometry(trimesh.creation.box((0.4, 4, 0.4)), node_name="behr_barrel", geom_name="behr_barrel",
                    parent_node_name="CryEngine_Z_up", transform=trimesh.transformations.translation_matrix([0, 2, 0]))
    sc.export(path)


def test_swap_puts_the_new_item_where_the_old_one_was(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    _ship_glb(ship)
    _item_glb(item)
    before = trimesh.load(ship, force="scene")
    port = before.graph.get("hardpoint_class_2")[0]

    n = loadout.swap_items(ship, out, [(["hardpoint_gun_nose", "hardpoint_class_2"], "KLWE_LaserRepeater_S3",
                                        "BEHR_LaserCannon_S3", item)], log=lambda *_: None)
    assert n == 1
    after = trimesh.load(out, force="scene")
    names = set(after.graph.nodes_geometry)
    assert "klwe_body" not in names and "hull" in names
    barrel = [g for g in names if g.startswith("behr_barrel")]
    assert len(barrel) == 1
    # in the port's frame the barrel sits where it sat in its own export
    world = after.graph.get(barrel[0])[0]
    assert np.allclose(world, port @ trimesh.transformations.translation_matrix([0, 2, 0]), atol=1e-5)
    # the item node is named like its record, so paints treat it as a mounted item
    doc, _, _ = models._read_glb(out)
    assert loadout.find_item(doc, ["hardpoint_gun_nose", "hardpoint_class_2"], "BEHR_LaserCannon_S3")


def test_swapping_two_slots_to_one_item_shares_its_meshes(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    _ship_glb(ship, ports=("hardpoint_gun_nose", "hardpoint_gun_tail"))
    _item_glb(item)
    meshes_before = len(models._read_glb(ship)[0]["meshes"])
    swaps = [([p, "hardpoint_class_2"], "KLWE_LaserRepeater_S3", "BEHR_LaserCannon_S3", item)
             for p in ("hardpoint_gun_nose", "hardpoint_gun_tail")]
    assert loadout.swap_items(ship, out, swaps, log=lambda *_: None) == 2
    after, _, _ = models._read_glb(out)
    assert len(after["meshes"]) == meshes_before + 1


def test_a_slot_missing_from_the_model_is_left_alone(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    _ship_glb(ship)
    _item_glb(item)
    said = []
    n = loadout.swap_items(ship, out, [(["hardpoint_gun_wing", "hardpoint_class_2"], "KLWE_LaserRepeater_S3",
                                        "BEHR_LaserCannon_S3", item)], log=said.append)
    assert n == 0 and said
    assert "klwe_body" in trimesh.load(out, force="scene").graph.nodes_geometry


def test_loadout_glb_swaps_and_caches_beside_the_model(build, tmp_path, monkeypatch):
    inst, ship = build
    glb, item = models.models_dir(inst) / "TEST_Ship.preview-g.glb", tmp_path / "item.glb"
    _ship_glb(glb)
    _item_glb(item)
    asked = []
    monkeypatch.setattr(models, "glb_for", lambda i, s, a, variant, log=print: asked.append(a["record"]) or item)
    picks = {"hardpoint_gun_nose/hardpoint_class_2": "BEHR_LaserCannon_S3"}
    out = loadout.loadout_glb(inst, {}, ship, glb, "preview", picks, log=lambda *_: None)
    assert out != glb and out.parent == glb.parent and out.name.startswith("TEST_Ship.preview-g.lo")
    assert asked == ["BEHR_LaserCannon_S3"]
    assert "klwe_body" not in trimesh.load(out, force="scene").graph.nodes_geometry
    stamp = out.stat().st_mtime_ns
    assert loadout.loadout_glb(inst, {}, ship, glb, "preview", picks, log=lambda *_: None) == out
    assert out.stat().st_mtime_ns == stamp   # cached
    # the default loadout is the model itself
    assert loadout.loadout_glb(inst, {}, ship, glb, "preview", {}, log=lambda *_: None) == glb
