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


def _step(port, item, bone="", at=None, turn=None, named=None, parts=(), twice=False):
    return {"port": port, "bone": bone, "at": at, "turn": turn, "item": item, "named": named or item,
            "parts": list(parts), "twice": twice}


def _nose(port="hardpoint_gun_nose", gun="KLWE_LaserRepeater_S3"):
    return [_step(port, "Mount_Gimbal_S3"), _step("hardpoint_class_2", gun)]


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

    n = loadout.swap_items(ship, out, [_nose()], [(_nose(), "BEHR_LaserCannon_S3", item)], log=lambda *_: None)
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
    assert loadout.locate(doc, [_nose(gun="BEHR_LaserCannon_S3")])[("hardpoint_gun_nose", "hardpoint_class_2")][1]


def test_swapping_two_slots_to_one_item_shares_its_meshes(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    _ship_glb(ship, ports=("hardpoint_gun_nose", "hardpoint_gun_tail"))
    _item_glb(item)
    meshes_before = len(models._read_glb(ship)[0]["meshes"])
    paths = [_nose(), _nose("hardpoint_gun_tail")]
    assert loadout.swap_items(ship, out, paths, [(p, "BEHR_LaserCannon_S3", item) for p in paths], log=lambda *_: None) == 2
    after, _, _ = models._read_glb(out)
    assert len(after["meshes"]) == meshes_before + 1


def test_a_slot_missing_from_the_model_is_left_alone(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    _ship_glb(ship)
    _item_glb(item)
    said = []
    wing = _nose("hardpoint_gun_wing")
    n = loadout.swap_items(ship, out, [wing], [(wing, "BEHR_LaserCannon_S3", item)], log=said.append)
    assert n == 0 and said
    assert "klwe_body" in trimesh.load(out, force="scene").graph.nodes_geometry


def _nodes(*tree):
    """A model from nested (name, *children); a dict among the children adds to the node."""
    nodes = []

    def add(t):
        k = len(nodes)
        nodes.append({"name": t[0]})
        kids = []
        for c in t[1:]:
            if isinstance(c, dict):
                nodes[k].update(c)
            else:
                kids.append(add(c))
        if kids:
            nodes[k]["children"] = kids
        return k
    roots = [add(t) for t in tree]
    return {"scenes": [{"nodes": roots}], "nodes": nodes}


def _moved(x, y=0.0, z=0.0):
    return {"translation": [x, y, z]}


def _found(doc, paths):
    return [loadout.locate(doc, paths).get(loadout._keys(p), (None, None))[1] for p in paths]


def test_two_ports_on_one_bone_go_by_their_offset():
    mount = lambda x: ("Gimbal", _moved(x), ("gimbal", ("hardpoint_class_2", ("Gun_S3",))))  # noqa: E731
    doc = _nodes(("ship", ("hardpoint_turret", ("Turret", ("turret_yaw", ("turret_left", mount(-0.4), mount(0.4)),
                                                           ("turret_right", mount(0.4), mount(-0.4)))))))
    ports = {"upper_left": ("turret_left", -0.4), "upper_right": ("turret_right", 0.4),
             "lower_left": ("turret_left", 0.4), "lower_right": ("turret_right", -0.4)}
    paths = [[_step("hardpoint_turret", "Turret"), _step(p, "Gimbal", bone, [x, 0, 0]),
              _step("hardpoint_class_2", "Gun_S3", "hardpoint_class_2", [0, 0, 0])] for p, (bone, x) in ports.items()]
    spots = loadout.locate(doc, paths)
    par = loadout._parents(doc["nodes"])
    assert len(set(_found(doc, paths))) == 4 and None not in _found(doc, paths)
    for p, (bone, x) in ports.items():
        host, item = spots[("hardpoint_turret", p)]
        assert (doc["nodes"][host]["name"], doc["nodes"][item]["translation"][0]) == (bone, x)
        assert par[par[par[spots[("hardpoint_turret", p, "hardpoint_class_2")][1]]]] == item


def test_ports_on_the_ships_root_and_on_a_bone_named_like_another_port():
    doc = _nodes(("root", ("AEGS_Test", ("PDC", _moved(0, 39, 10)), ("PDC", _moved(-18, 56, 11)),
                           ("hardpoint_rack_left", ("Rack", ("Rack",)), ("Rack", _moved(0.3), ("Rack",))))))
    paths = [[_step("hardpoint_pdc_02", "PDC", "AEGS_Test", [-18, 56, 11])],
             [_step("hardpoint_pdc_01", "PDC", "AEGS_Test", [0, 39, 10])],
             [_step("hardpoint_rack_left", "Rack")],     # nothing known about this port
             [_step("hardpoint_rack_outer", "Rack", "hardpoint_rack_left", [0.3, 0, 0])]]
    assert [doc["nodes"][i].get("translation") for i in _found(doc, paths)] == [[-18, 56, 11], [0, 39, 10], None, [0.3, 0, 0]]


def test_a_ships_gun_is_never_looked_up_inside_a_turret():
    gun = ("hardpoint_weapon_left", ("Gimbal", ("hardpoint_class_2", ("Gun_S3",))))
    doc = _nodes(("ship", ("hardpoint_turret", ("Turret", gun)), ("body", ("deep", gun))))
    pilot = [_step("hardpoint_weapon_left", "Gimbal"), _step("hardpoint_class_2", "Gun_S3")]
    turret = [_step("hardpoint_turret", "Turret"), *pilot]
    assert _found(doc, [pilot, turret]) == [12, 6]
    # and not when the ship's own gun is missing either
    assert _found(_nodes(("ship", ("hardpoint_turret", ("Turret", gun)))), [pilot, turret]) == [None, 6]


def test_the_new_item_keeps_the_offset_and_turn_of_its_port(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    _ship_glb(ship)
    _item_glb(item)
    doc, bin_, v = models._read_glb(ship)
    path = [*_nose()[:1], _step("hardpoint_class_2", "KLWE_LaserRepeater_S3", at=[0, 0.5, 0], turn=[0, 90, 0])]
    place = loadout._place(path[-1])
    assert np.allclose(place, trimesh.transformations.translation_matrix([0, 0.5, 0])
                       @ trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    old = loadout.locate(doc, [path])[("hardpoint_gun_nose", "hardpoint_class_2")][1]
    doc["nodes"][old]["matrix"] = [float(x) for x in place.T.reshape(-1)]
    models._write_glb(ship, doc, bin_, v)
    port = trimesh.load(ship, force="scene").graph.get("hardpoint_class_2")[0]
    want = port @ place @ trimesh.transformations.translation_matrix([0, 2, 0])

    def barrel():
        after = trimesh.load(out, force="scene")
        return after.graph.get(next(g for g in after.graph.nodes_geometry if g.startswith("behr_barrel")))[0]
    swap = [(path, "BEHR_LaserCannon_S3", item)]
    assert loadout.swap_items(ship, out, [path], swap, log=lambda *_: None) == 1
    assert np.allclose(barrel(), want, atol=1e-5)
    # the same for an item the export left out: only its port is there
    port_node = next(n for n in doc["nodes"] if n["name"] == "hardpoint_class_2")
    port_node.pop("children")
    models._write_glb(ship, doc, bin_, v)
    assert loadout.swap_items(ship, out, [path], swap, log=lambda *_: None) == 1
    assert np.allclose(barrel(), want, atol=1e-5)


@pytest.mark.parametrize("turn, rows", [
    ([0, -90, -27], [[0, 0, -1], [-0.454, 0.891, 0], [0.891, 0.454, 0]]),
    ([-177.0, 9.11, -179.0], [[-0.987, 0.017, 0.158], [0.026, 0.998, 0.052], [-0.157, 0.055, -0.986]])])
def test_port_angles_turn_the_way_the_export_does(turn, rows):
    assert np.allclose(loadout._place(_step("pdc", "PDC", turn=turn))[:3, :3], rows, atol=2e-3)


def test_an_entry_that_links_to_another_item_gets_the_linked_one(tmp_path):
    mount, gun = tmp_path / "mount.glb", tmp_path / "gun.glb"
    models._write_glb(mount, _nodes(("CryEngine_Z_up", {"matrix": Z_UP}, ("gimbal", ("hardpoint_class_2",)))), b"", 2)
    models._write_glb(gun, _nodes(("CryEngine_Z_up", {"matrix": Z_UP}, ("barrel",))), b"", 2)
    # the export put a gun in place of each gimbal, hung both real guns on the left, and
    # their barrels on the ship
    real = ("Gun_S3", ("hardpoint_bar", _moved(0, 2)))
    doc = _nodes(("ship", ("wing_left", ("Wrong_Gun", _moved(1)), real, real), ("wing_right", ("Wrong_Gun",)),
                  ("Barrel", _moved(0, 2)), ("Barrel", _moved(0, 2)), ("Barrel", _moved(9, 2))))
    paths = [[_step(w, "Gimbal", named="Wrong_Gun"), _step("hardpoint_class_2", "Gun_S3", parts=["barrel"])]
             for w in ("wing_left", "wing_right")]
    _, fixed = loadout.fix_wrong_items(doc, b"", paths, {"Gimbal": mount, "Gun_S3": gun}.get)
    assert fixed == ["Gimbal", "Gimbal"]
    names = lambda i: [doc["nodes"][c]["name"] for c in doc["nodes"][i].get("children", [])]  # noqa: E731
    assert names(0) == ["wing_left", "wing_right", "Barrel"]   # another gun's barrel stays
    assert names(1) == ["Gimbal"] and names(next(i for i, n in enumerate(doc["nodes"]) if n["name"] == "wing_right")) == ["Gimbal"]
    assert None not in _found(doc, paths) and len(set(_found(doc, paths))) == 2
    assert loadout._matrix(doc["nodes"][loadout.locate(doc, paths)[("wing_left",)][1]])[0, 3] == 1
    # done once
    assert loadout.fix_wrong_items(doc, b"", paths, lambda n: pytest.fail("nothing is wrong"))[1] == []


def test_a_guns_barrels_go_with_it_when_the_export_hung_them_on_the_ship(tmp_path):
    ship, item, out = tmp_path / "ship.glb", tmp_path / "item.glb", tmp_path / "out.glb"
    models._write_glb(item, _nodes(("CryEngine_Z_up", {"matrix": Z_UP}, ("new_barrel",))), b"", 2)
    gun = ("Gun", ("hardpoint_bar", _moved(0, 2)))
    models._write_glb(ship, _nodes(("ship", ("nose", _moved(1), gun), ("tail", _moved(5), ("Gun", ("hardpoint_bar", _moved(0, 2), ("Barrel",)))),
                                    ("Barrel", _moved(1, 2)), ("Barrel", _moved(7, 2)))), b"", 2)
    paths = [[_step(p, "Gun", parts=["barrel"])] for p in ("nose", "tail")]
    assert loadout.swap_items(ship, out, paths, [(paths[0], "New_Gun", item)], log=lambda *_: None) == 1
    doc = models._read_glb(out)[0]
    left = [loadout._Tree(doc).world[i][0, 3] for i in loadout._Tree(doc).named({"barrel"})]
    assert sorted(left) == [5, 7]     # the tail gun's own, and one that belongs to neither


def test_an_item_the_export_hung_twice_on_one_port_is_kept_once():
    doc = _nodes(("ship", ("hp", ("Gun",), ("Gun",), ("Gun", _moved(1)))))
    path = [_step("hp", "Gun", twice=True)]
    assert loadout.drop_doubled(doc, [path]) == ["Gun"]
    assert len(doc["nodes"][1]["children"]) == 2
    assert loadout.drop_doubled(doc, [path]) == []


def test_slots_know_the_bone_and_offset_of_their_port(build):
    inst, ship = build
    loadout._slot_cache.clear()
    folder = catalog.build_dir(inst) / "records" / ROOT
    ref = f"file://./../../{ROOT}/scitem/ships/"
    turret = _item("TEST_Turret", "TurretBase", 5)
    turret["_RecordValue_"]["Components"] += [
        {"_Type_": "SItemPortContainerComponentParams", "Ports": [
            {"Name": "turret_upper_left", "AttachmentImplementation": {
                "_Type_": "SItemPortDefAttachmentImplementationBone", "Helper": {
                    "_Type_": "SItemPortDefHelperNode", "Helper": {
                        "_Type_": "SItemPortDefHelper", "Name": "turret_left", "Offset": {
                            "_Type_": "QuatT", "Rotation": {"_Type_": "Ang3", "x": 0, "y": 90, "z": 0},
                            "Position": {"_Type_": "Vec3", "x": -0.4, "y": 0, "z": 0}}}, "SubHelpers": []}}}]},
        {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
            _entry("turret_upper_left", "BEHR_LaserCannon_S3"), _entry("bare", "BEHR_LaserCannon_S3")]}}]
    docked = {"_RecordName_": "EntityClassDefinition.TEST_Docked", "_RecordValue_": {"Components": [
        {"_Type_": "VehicleComponentParams"},
        {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [_entry("gun", "BEHR_LaserCannon_S3")]}}]}}
    (folder / "scitem/ships/turret").mkdir()
    (folder / "scitem/ships/turret/test_turret.json").write_text(json.dumps(turret))
    (folder / "spaceships/test_docked.json").write_text(json.dumps(docked))
    twice = _entry("twice", "BEHR_LaserCannon_S2")
    (folder / "spaceships/test_ports.json").write_text(json.dumps({"_RecordName_": "EntityClassDefinition.TEST_Ports", "_RecordValue_": {
        "Components": [{"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
            _entry("top", ref=ref + "turret/test_turret.json"),
            _entry("dock", ref=f"file://./../../{ROOT}/spaceships/test_docked.json"), twice, twice,
            _entry("wing", "MRCK_S03_Single", ref + "weapons/behr_lasercannon_s3.json")]}}]}}))
    slots = {s["id"]: s for s in loadout.slots(inst, {**ship, "record": "TEST_Ports", "record_path": f"{ROOT}/spaceships/test_ports.json"})}
    # the docked ship's guns aren't this ship's, and a port listed twice is still one slot
    assert list(slots) == ["top/turret_upper_left", "top/bare", "twice", "wing"]
    assert slots["twice"]["path"][0]["twice"] and not slots["wing"]["path"][0]["twice"]
    step = slots["top/turret_upper_left"]["path"][-1]
    assert (step["bone"], step["at"], step["turn"]) == ("turret_left", [-0.4, 0, 0], [0, 90, 0])
    assert (slots["top/bare"]["path"][-1]["bone"], slots["top/bare"]["path"][-1]["at"]) == ("", None)
    # the link says what is on the wing; the name only what the export calls it
    assert slots["wing"]["default"]["record"] == "BEHR_LaserCannon_S3" and slots["wing"]["type"] == "WeaponGun"
    assert slots["wing"]["path"][-1]["named"] == "MRCK_S03_Single"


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


def _gun_ship(path, whole=(), loose=()):
    """Three guns on their hardpoints, each with an empty port 2 m ahead for a barrel. The
    ones in `whole` have their barrel on it, the ones in `loose` have it on the ship."""
    tf = trimesh.transformations
    sc = trimesh.Scene()
    sc.graph.update(frame_to="CryEngine_Z_up", frame_from=sc.graph.base_frame, matrix=np.array(Z_UP).reshape(4, 4).T)
    for k in range(3):
        at = tf.translation_matrix([k * 5, 0, 0]) @ tf.rotation_matrix(k * 0.7, [0, 1, 0])
        port = tf.translation_matrix([0, 2, 0.5])
        sc.graph.update(frame_to=f"hp__{k}", frame_from="CryEngine_Z_up", matrix=at)
        sc.graph.update(frame_to=f"TEST_Gun__{k}", frame_from=f"hp__{k}")
        sc.add_geometry(trimesh.creation.box((1, 2, 1)), node_name=f"body__{k}", geom_name="body", parent_node_name=f"TEST_Gun__{k}")
        sc.graph.update(frame_to=f"hardpoint_bar__{k}", frame_from=f"TEST_Gun__{k}", matrix=port)
        if k in whole or k in loose:
            on = f"hardpoint_bar__{k}" if k in whole else "CryEngine_Z_up"
            sc.graph.update(frame_to=f"TEST_Barrel__{k}", frame_from=on, matrix=np.eye(4) if k in whole else at @ port)
            sc.add_geometry(trimesh.creation.box((0.2, 4, 0.2)), node_name=f"tube__{k}", geom_name="tube", parent_node_name=f"TEST_Barrel__{k}")
    sc.export(path)
    doc, bin_, v = models._read_glb(path)
    for nd in doc["nodes"]:
        nd["name"] = re.sub(r"__\d+$", "", nd.get("name", ""))
    models._write_glb(path, doc, bin_, v)
    return doc, bin_


def _barrels(doc):
    tree = loadout._Tree(doc)
    return tree, sorted(tree.named({"test_barrel"}), key=lambda i: tree.world[i][0, 3])


CARRIED = {"test_gun": {"test_barrel"}}


def test_a_gun_without_its_barrel_takes_a_copy_from_a_whole_one(tmp_path):
    doc, bin_ = _gun_ship(tmp_path / "s.glb", whole=(1,))
    _, filled = loadout.fill_parts(doc, bin_, CARRIED, lambda n: pytest.fail("no export needed"))
    tree, got = _barrels(doc)
    assert filled == ["TEST_Gun"] * 2 and len(got) == 3
    ports = sorted(tree.named({"hardpoint_bar"}), key=lambda i: tree.world[i][0, 3])
    for b, p in zip(got, ports):
        assert np.allclose(tree.world[b], tree.world[p], atol=1e-6) and tree.parent[b] == p
    _, again = loadout.fill_parts(doc, bin_, CARRIED, lambda n: None)
    assert not again


def test_a_barrel_hung_on_the_ship_counts_as_the_guns_own(tmp_path):
    doc, bin_ = _gun_ship(tmp_path / "s.glb", loose=(0, 1, 2))
    assert loadout.fill_parts(doc, bin_, CARRIED, lambda n: pytest.fail("nothing is missing"))[1] == []
    doc, bin_ = _gun_ship(tmp_path / "s.glb", loose=(2,))      # and can be copied from there
    loadout.fill_parts(doc, bin_, CARRIED, lambda n: None)
    tree, got = _barrels(doc)
    ports = sorted(tree.named({"hardpoint_bar"}), key=lambda i: tree.world[i][0, 3])
    assert len(got) == 3 and all(np.allclose(tree.world[b], tree.world[p], atol=1e-6) for b, p in zip(got, ports))


def test_with_no_whole_gun_on_the_ship_the_parts_come_from_the_guns_own_export(tmp_path):
    ship, bin_ = _gun_ship(tmp_path / "s.glb")
    _gun_ship(tmp_path / "gun.glb", whole=(1,))
    asked = []
    out, filled = loadout.fill_parts(ship, bin_, CARRIED, lambda n: asked.append(n) or tmp_path / "gun.glb")
    models._write_glb(tmp_path / "s.glb", ship, out)
    assert asked == ["test_gun"] and len(filled) == 3
    sc = trimesh.load(tmp_path / "s.glb")
    assert sum(len(sc.geometry[sc.graph[n][1]].faces) for n in sc.graph.nodes_geometry) == 6 * 12


def test_carried_parts_skip_items_the_ship_fits_out(build):
    inst, ship = build
    rec = catalog.build_dir(inst) / "records" / ROOT
    gun = rec / "scitem/ships/weapons/behr_lasercannon_s2.json"
    doc = json.loads(gun.read_text())
    doc["_RecordValue_"]["Components"].append({"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
        _entry("BAR1", "TEST_Barrel_S2"), _entry("AMMO", "TEST_Seat")]}})
    gun.write_text(json.dumps(doc))
    (rec / "scitem/ships/weapons/test_barrel_s2.json").write_text(json.dumps(_item("TEST_Barrel_S2", "WeaponAttachment", 2)))
    con = catalog.connect(inst)
    con.execute("CREATE TABLE more AS SELECT * FROM assets WHERE record = 'TEST_Seat'")
    con.execute("UPDATE more SET id = 9999, record = 'TEST_Barrel_S2', geometry = '[\"a/barrel.cga\"]', "
                "record_path = ?", (f"{ROOT}/scitem/ships/weapons/test_barrel_s2.json",))
    con.execute("INSERT INTO assets SELECT * FROM more")
    con.commit()
    con.close()
    assert loadout.carried_parts(inst, ship) == {"behr_lasercannon_s2": {"test_barrel_s2"}}
    p = rec / "spaceships/test_ship.json"
    p.write_text(p.read_text().replace('"entityClassName": "BEHR_LaserCannon_S2", "entityClassReference": null, "loadout": null',
                                       '"entityClassName": "BEHR_LaserCannon_S2", "entityClassReference": null, "loadout": '
                                       + json.dumps({"entries": [_entry("BAR1", "TEST_Seat")]})))
    assert loadout.carried_parts(inst, ship) == {}
