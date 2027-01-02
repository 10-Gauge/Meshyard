"""Backpacks on figures (backpack.py and characters.Pack)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from scsandbox import backpack, catalog, characters, models

AROUND = np.diag([-1.0, 1.0, -1.0, 1.0])
Z_UP = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])


def _port(kind, bone, point, least, most, has="", needs="", own=""):
    return {"_Type_": "SItemPortDef", "Types": [{"Type": kind}], "MinSize": least, "MaxSize": most, "PortTags": has,
            "RequiredPortTags": needs, "defaultItem": {"entityClass": own},
            "AttachmentImplementation": {"Helper": {"Helper": {"Name": bone, "ItemOffsetHelperName": point}}}}


def _record(kind, size, tags="", needs="", ports=()):
    return {"Components": [{"_Type_": "SAttachableComponentParams",
                            "AttachDef": {"Type": kind, "Size": size, "Tags": tags, "RequiredTags": needs}},
                           {"_Type_": "SItemPortContainerComponentParams", "Ports": list(ports)}]}


def _torso(most, **more):
    return _record("Char_Armor_Torso", 1, ports=[_port("Char_Armor_Backpack", "pack_bone", "pack_loc", 1, most, needs="$backpack", **more)])


def _pack(size, needs="", ports=()):
    return _record("Char_Armor_Backpack", size, "Set_01 backpack", needs, ports)


def test_a_pack_needs_armor_that_takes_its_size():
    light, heavy = _torso(1), _torso(3)
    assert backpack.port_for(_pack(1), light) and backpack.port_for(_pack(3), heavy)["bone"] == "pack_bone"
    assert backpack.port_for(_pack(3), light) is None
    assert backpack.why_not(_pack(3), "Big Pack", light, "Vest") == "Big Pack needs heavy torso armor"
    assert "no place" in backpack.why_not(_pack(1), "Pack", _record("Char_Armor_Torso", 1), "Flight suit")


def test_a_pack_made_for_one_armor_goes_on_that_one_only():
    own, suit = _pack(1, needs="Mech_Pack"), _torso(3, has="Mech_Pack utility")
    assert backpack.port_for(own, suit) and backpack.port_for(own, _torso(3)) is None
    assert "made for" in backpack.why_not(own, "Carrier", _torso(3), "Armor")
    picky = _record("Char_Armor_Torso", 1, ports=[_port("Char_Armor_Backpack", "b", "", 1, 3, needs="$Mech")])
    assert backpack.why_not(_pack(1), "Pack", picky, "Mech") == "Mech only takes the backpack made for it"


def test_crates_and_props_are_not_packs():
    asset = {"geometry": json.dumps(["Objects\\backpack\\a_pack_01.cga", "Objects/prop/crate/crate_armor.cgf", "Objects/a.skin"])}
    assert backpack.meshes(asset) == ["Objects/backpack/a_pack_01.cga"]


def _stiff(path, mesh, points):
    """An export as StarBreaker writes one: the game's axes under a root that turns them."""
    sc = trimesh.Scene()
    sc.graph.update("Z_up", "world", matrix=Z_UP)
    sc.add_geometry(mesh, node_name="shell", geom_name="shell", parent_node_name="Z_up")
    for name, at in points.items():
        sc.graph.update(name, "Z_up", matrix=at)
    # (an empty node is only written with something under it)
        sc.add_geometry(trimesh.creation.box(extents=[.001] * 3), node_name=f"{name}_dot", geom_name=f"{name}_dot", parent_node_name=name)
    sc.export(str(path))
    return path


def _at(x, y, z):
    return trimesh.transformations.translation_matrix([x, y, z])


@pytest.fixture
def worn(monkeypatch, tmp_path):
    """A figure's back (up is y, behind is +z), and a pack 0.4 m tall that lies on its back in
    its file: its top points along y there, and z is away from the one who wears it."""
    back = trimesh.creation.box(extents=[0.4, 1.0, 0.2])
    back.apply_translation([0, 1.2, 0])
    back = back.subdivide().subdivide().subdivide().subdivide().subdivide()
    shell = trimesh.creation.box(extents=[0.3, 0.4, 0.2])
    shell.apply_translation([0, 0, 0.1])
    shell = shell.subdivide().subdivide().subdivide().subdivide()
    glb = _stiff(tmp_path / "pack.glb", shell, {"pack_loc": np.linalg.inv(Z_UP) @ AROUND, "gun_mount": _at(0.15, 0, 0.1)})
    gun = _stiff(tmp_path / "gun.glb", trimesh.creation.box(extents=[0.05, 0.8, 0.1]), {"gun_loc": _at(0, 0.1, 0)})
    # the bone is 3 cm behind the back; it and the pack's point face the other way, as in the game
    rig = SimpleNamespace(rest={"pack_bone": _at(0, 1.3, 0.13) @ AROUND}, names=["pack_bone"])
    monkeypatch.setattr(characters, "export_rig", lambda *a: rig)
    monkeypatch.setattr(characters, "export_worn", lambda *a, **k: glb)
    monkeypatch.setattr(models, "_record", lambda install, a: a["about"])
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    skin = json.dumps(["Objects/Characters/Human/male_v7/armor/a/m_core.skin"])
    guns = [_port("WeaponPersonal", "gun_mount", "gun_loc", 2, 4)]
    return SimpleNamespace(back=back, gun=gun, rig=rig,
                           pack={"id": 1, "name": "Pack", "record": "a_pack", "about": _pack(3, ports=guns), "geometry": "[]"},
                           torso={"id": 2, "name": "Armor", "record": "a_core", "about": _torso(3), "geometry": skin})


def _hang(worn, turn=None):
    pack = characters.Pack(None, {}, worn.pack, worn.torso, "male", lambda *_: None)
    back = worn.back.copy()
    if turn is not None:
        back.apply_transform(turn)
    pack.put_on({} if turn is None else {"pack_bone": turn}, [("body", None, back)])
    return pack, back


def test_a_pack_hangs_upright_on_its_bone_and_reaches_the_back(worn):
    pack, back = _hang(worn)
    low, high = pack.now().min(axis=0), pack.now().max(axis=0)
    assert high[1] - low[1] == pytest.approx(0.4, abs=0.01) and (low[1] + high[1]) / 2 == pytest.approx(1.3, abs=0.01)
    assert back.vertices[:, 2].max() - 0.01 < low[2] < back.vertices[:, 2].max()       # a few millimeters into it
    assert high[2] > 0.25


def test_a_pack_goes_along_when_the_figure_leans(worn):
    lean = trimesh.transformations.rotation_matrix(0.6, [1, 0, 0], [0, 0.7, 0])
    straight, _ = _hang(worn)
    leaning, _ = _hang(worn, lean)
    assert np.allclose(leaning.now(), trimesh.transform_points(straight.now(), lean), atol=0.003)


def test_a_rifle_hangs_on_the_packs_mount(worn):
    pack, _ = _hang(worn)
    place = pack.place_for(_record("WeaponPersonal", 3), worn.gun)
    gun_loc, mount = backpack.points(worn.gun)[1]["gun_loc"], backpack.points(pack.glb)[1]["gun_mount"]
    assert np.allclose(place @ gun_loc, pack.at @ mount)
    assert pack.place_for(_record("WeaponPersonal", 1), worn.gun) is None       # too small for that port
    assert pack.place_for(_record("Gadget", 3), worn.gun) is None


def test_a_gun_that_hangs_clear_of_the_pack_moves_up_to_it():
    pack = trimesh.creation.box(extents=[0.2, 0.2, 0.2]).subdivide().subdivide().vertices
    gun = np.array([[0.15, 0, 0], [0.2, 0, 0]])
    moved = gun + backpack.onto(gun, np.asarray(pack))
    assert moved[0] == pytest.approx([0.1 - backpack.JOIN, 0, 0])
    assert np.allclose(backpack.onto(moved, np.asarray(pack)), 0)


def _catalog(monkeypatch, *assets):
    by_id = {a["id"]: a for a in assets}
    monkeypatch.setattr(catalog, "get", lambda con, aid: by_id.get(aid))
    return SimpleNamespace(execute=lambda sql, args: SimpleNamespace(
        fetchone=lambda: next((a for a in assets if a["record"] == args[0]), None)))


def test_a_pack_without_the_right_armor_says_what_it_needs(worn, monkeypatch):
    light = {**worn.torso, "id": 3, "name": "Vest", "about": _torso(1)}
    bare = {**worn.torso, "id": 4, "name": "Flight suit", "about": _record("Char_Armor_Undersuit", 1)}
    con = _catalog(monkeypatch, worn.pack, worn.torso, light, bare)
    assert characters._carried(None, con, {"core": 2}) is None
    assert characters._carried(None, con, {"backpack": 1, "core": 2, "undersuit": 4}) == (worn.pack, worn.torso)
    for picks, said in (({}, "needs torso armor"), ({"core": 3}, "needs heavy torso armor"), ({"suit": 4}, "no place")):
        with pytest.raises(LookupError, match=said):
            characters._carried(None, con, {"backpack": 1, **picks})


def test_an_armor_brings_the_pieces_its_record_lists(monkeypatch):
    def asset(i, record, part, **more):
        return {"id": i, "record": record, "subcategory": f"characters/human/armor/pu_armor/heavy/{part}", "about": {},
                "geometry": json.dumps([f"Objects/Characters/Human/male_v7/armor/{record}.skin"]), **more}
    suit = asset(1, "mech_suit", "core", about=_record("Char_Armor_Undersuit", 1, ports=[
        _port("Char_Armor_Arms", "a", "", 1, 1, own="mech_arms"), _port("Char_Armor_Legs", "b", "", 1, 1, own="file://./../mech_legs.json"),
        _port("Char_Armor_Helmet", "c", "", 1, 1, own="mech_helmet")]))
    con = _catalog(monkeypatch, suit, asset(2, "mech_arms", "arms"), asset(3, "mech_legs", "legs"), asset(4, "mech_helmet", "helmet"),
                   asset(5, "plain_core", "core"))
    monkeypatch.setattr(models, "_record", lambda install, a: a["about"])
    assert characters._with_own_pieces(None, con, "male", {"core": 1}) == {"core": 1, "arms": 2, "legs": 3}
    assert characters._with_own_pieces(None, con, "male", {"core": 1, "legs": 9})["legs"] == 9
    assert characters._with_own_pieces(None, con, "male", {"core": 5}) == {"core": 5}


def test_figures_without_a_pack_keep_their_name(monkeypatch, tmp_path):
    """Those built before there were backpacks are still found."""
    import hashlib
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    body = [["body", characters.BODIES["male"]["body"]]]
    key = hashlib.sha1(json.dumps(["male", body, ["", 0, 0], characters.PAINT_VERSION]).encode()).hexdigest()[:12]
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / f"figure_{key}.glb").write_bytes(b"made before")
    assert characters.build(None, {}, None, "male", {}, None)[1] == f"figure_{key}"
