import json
import struct

import numpy as np
import pytest
import trimesh

from scsandbox import gear, models


@pytest.fixture(autouse=True)
def no_variant_items(monkeypatch):
    """These ships have no items of a variant's own (see test_item_clips.py)."""
    monkeypatch.setattr(gear.itemclips, "open_items", lambda *a, **k: 0)


def _nodes(path):
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + n])["nodes"]


def test_key_strips_blender_prefixes_and_suffixes():
    assert gear._key("LG_Back_UpLeg_Skin_bn_001") == gear._key("LG_Back_UpLeg_Skin_bn")
    assert gear._key("Mesh.002") == "mesh"
    assert gear._key("AEGS_Gladius_LandingGear_BackLeft_Anim_2_LG_L_Back_Foot_Skin_bn") == "lg_l_back_foot_skin_bn"
    assert gear._key("Body_98_helper_landing_gear_front") == "helper_landing_gear_front"


def test_gear_up_closes_doors_and_hides_the_gear(tmp_path):
    """A ship with a gear door and a landing gear item; the pose comes from Blender in
    its own (Z-up) axes and must be mapped onto the GLB's (Y-up)."""
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6], "Fin": [0, 2, 5]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=trimesh.transformations.translation_matrix(p))
    sc.add_geometry(box.copy(), node_name="Landing_Gear_Door_A", geom_name="door", parent_node_name="Body",
                    transform=trimesh.transformations.translation_matrix([0, -1, -2]))
    sc.graph.update(frame_to="hardpoint_landing_gear_front", frame_from="Body",
                    matrix=trimesh.transformations.translation_matrix([0, -1, -3]))
    sc.graph.update(frame_to="Ship_LandingGear_Front.cdf", frame_from="hardpoint_landing_gear_front")
    sc.add_geometry(box.copy(), node_name="Ship_LandingGear_Front_Anim", geom_name="gear",
                    parent_node_name="Ship_LandingGear_Front.cdf")
    sc.add_geometry(box.copy(), node_name="LG_Front_Strut_Skin_bn", geom_name="strut",
                    parent_node_name="Ship_LandingGear_Front_Anim",
                    transform=trimesh.transformations.translation_matrix([0, -1, 0]))
    glb = tmp_path / "ship.glb"
    sc.export(glb)

    def world(name):
        return sc.graph.get(name)[0]

    # Blender world = Z-up: (x, y, z)_gltf -> (x, -z, y)
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    anchors = {n: (C @ world(n))[:3, 3].tolist() for n in [*spots, "Landing_Gear_Door_A", "LG_Front_Strut_Skin_bn"]}
    door_b = C @ world("Landing_Gear_Door_A")
    door_up = trimesh.transformations.translation_matrix([0, 0, 0.5]) @ door_b   # up 0.5 m in Blender Z
    strut_b = C @ world("LG_Front_Strut_Skin_bn")
    pose = {"blender": {"anchors": anchors, "objects": {
        "Landing_Gear_Door_A": {"bind": door_b.tolist(), "posed": door_up.tolist(), "source": ""},
        "LG_Front_Strut_Skin_bn": {"bind": strut_b.tolist(),
                                   "posed": (trimesh.transformations.translation_matrix([0, 0, 1]) @ strut_b).tolist(),
                                   "source": ""},
    }}}
    out = tmp_path / "up.glb"
    assert gear.apply_pose(glb, out, pose, log=lambda *_: None) > 0

    up = trimesh.load(out, force="scene")
    assert "Landing_Gear_Door_A" in up.graph.nodes_geometry                      # the door stays
    assert abs(up.graph.get("Landing_Gear_Door_A")[0][1, 3] - (-1 + 0.5)) < 1e-6  # up 0.5 m (GLB Y)
    assert "Ship_LandingGear_Front_Anim" not in up.graph.nodes_geometry           # gear hidden
    assert "LG_Front_Strut_Skin_bn" not in up.graph.nodes_geometry
    assert "Body" in up.graph.nodes_geometry                                      # the hull stays

    # gear that doesn't carry the ship (the Prowler's wing feathers) stays out in flight
    pose["blender"]["stay_out"] = ["hardpoint_landing_gear_front"]
    gear.apply_pose(glb, out, pose, log=lambda *_: None)
    assert "Ship_LandingGear_Front_Anim" in trimesh.load(out, force="scene").graph.nodes_geometry


def test_gear_built_from_rigid_parts_folds_up_instead_of_hiding(tmp_path):
    """When the clip moves every mesh of a gear leg (the Alpha Wolf's legs are rigid
    parts, not one skinned mesh), the leg is shown folded into its bay."""
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6], "Fin": [0, 2, 5]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=trimesh.transformations.translation_matrix(p))
    sc.graph.update(frame_to="hardpoint_landing_gear_rear", frame_from="Body",
                    matrix=trimesh.transformations.translation_matrix([0, -1, 3]))
    sc.graph.update(frame_to="ship_landing_gear_rear.cga", frame_from="hardpoint_landing_gear_rear")
    sc.add_geometry(box.copy(), node_name="geo_leg", geom_name="leg", parent_node_name="ship_landing_gear_rear.cga")
    sc.add_geometry(box.copy(), node_name="geo_foot", geom_name="foot", parent_node_name="geo_leg",
                    transform=trimesh.transformations.translation_matrix([0, -1, 0]))
    glb = tmp_path / "ship.glb"
    sc.export(glb)
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    anchors = {n: (C @ sc.graph.get(n)[0])[:3, 3].tolist() for n in [*spots, "geo_leg"]}
    leg_b = C @ sc.graph.get("geo_leg")[0]
    leg_up = trimesh.transformations.translation_matrix([0, 0, 0.8]) @ leg_b
    pose = {"blender": {"anchors": anchors, "objects": {
        "geo_leg": {"bind": leg_b.tolist(), "posed": leg_up.tolist(), "source": ""}}}}
    out = tmp_path / "up.glb"
    assert gear.apply_pose(glb, out, pose, log=lambda *_: None) > 0
    up = trimesh.load(out, force="scene")
    assert "geo_leg" in up.graph.nodes_geometry and "geo_foot" in up.graph.nodes_geometry
    assert abs(up.graph.get("geo_leg")[0][1, 3] - (-1 + 0.8)) < 1e-6      # folded up 0.8 m
    assert abs(up.graph.get("geo_foot")[0][1, 3] - (-2 + 0.8)) < 1e-6     # its foot with it


def test_parts_on_the_same_spot_keep_their_own_move(tmp_path):
    """The Perseus's left and right foot covers each carry a decal sheet, "dec_plate_064"
    and "dec_plate_065", with the same origin. Each follows its own cover: swapped, they
    hung under the nose with the gear up."""
    move = trimesh.transformations.translation_matrix
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    for name, p in {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6]}.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=move(p))
    for n in ("065", "064"):
        sc.add_geometry(box.copy(), node_name=f"dec_plate_{n}", geom_name=f"plate{n}", parent_node_name="Body",
                        transform=move([0, -2, 0]))
    glb = tmp_path / "ship.glb"
    sc.export(glb)
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    anchors = {n: (C @ sc.graph.get(n)[0])[:3, 3].tolist() for n in ("Wing_L", "Wing_R", "Nose", "Tail")}
    bind = C @ sc.graph.get("dec_plate_064")[0]
    for order in (("064", "065"), ("065", "064")):
        pose = {"blender": {"anchors": anchors, "objects": {
            f"dec_plate_{n}": {"bind": bind.tolist(), "posed": (move([-1 if n == "064" else 1, 0, 0]) @ bind).tolist(),
                               "source": ""} for n in order}}}
        out = tmp_path / "up.glb"
        assert gear.apply_pose(glb, out, pose, log=lambda *_: None) == 2
        up = trimesh.load(out, force="scene")
        assert abs(up.graph.get("dec_plate_064")[0][0, 3] + 1) < 1e-6
        assert abs(up.graph.get("dec_plate_065")[0][0, 3] - 1) < 1e-6


def _gun_ship(tmp_path):
    """A hull with a cannon on a hinged arm and a landing gear item."""
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    for name, p in {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6]}.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=trimesh.transformations.translation_matrix(p))
    sc.add_geometry(box.copy(), node_name="anim_cannon_left", geom_name="arm", parent_node_name="Body",
                    transform=trimesh.transformations.translation_matrix([-2, 0, 0]))
    sc.add_geometry(box.copy(), node_name="Cannon_Barrel", geom_name="barrel", parent_node_name="anim_cannon_left",
                    transform=trimesh.transformations.translation_matrix([0, 0, -1]))
    sc.graph.update(frame_to="Ship_LandingGear_Front.cdf", frame_from="Body")
    sc.add_geometry(box.copy(), node_name="Ship_LandingGear_Front_Anim", geom_name="gear",
                    parent_node_name="Ship_LandingGear_Front.cdf")
    glb = tmp_path / "ship.preview-l.glb"
    sc.export(glb)
    anchors = {n: sc.graph.get(n)[0][:3, 3].tolist() for n in ["Wing_L", "Wing_R", "Nose", "Tail", "anim_cannon_left"]}
    arm = sc.graph.get("anim_cannon_left")[0]
    raised = trimesh.transformations.translation_matrix([0, 1, 0]) @ arm   # the arm lifts 1 m
    pose = {"version": gear.POSE_VERSION, "blender": {"anchors": anchors, "objects": {
        "anim_cannon_left": {"bind": arm.tolist(), "posed": raised.tolist(), "source": ""}}}}
    return glb, pose


def test_weapons_deploy_moves_the_arm_and_its_gun_and_keeps_the_gear(tmp_path):
    glb, pose = _gun_ship(tmp_path)
    out = tmp_path / "out.glb"
    assert gear.apply_pose(glb, out, pose, log=lambda *_: None, hide_gear=False) == 1
    sc = trimesh.load(out, force="scene")
    assert abs(sc.graph.get("anim_cannon_left")[0][1, 3] - 1) < 1e-6
    assert abs(sc.graph.get("Cannon_Barrel")[0][1, 3] - 1) < 1e-6   # the gun rides on the arm
    assert "Ship_LandingGear_Front_Anim" in sc.graph.nodes_geometry


def test_posed_glb_stacks_gear_and_weapons_and_names_the_missing_pose(tmp_path, monkeypatch):
    glb, wpose = _gun_ship(tmp_path)
    from scsandbox import models
    monkeypatch.setattr(models, "glb_for", lambda *a, **k: glb)
    calls = []

    monkeypatch.setattr(gear, "_pose_path", lambda install, asset, kind="gear": tmp_path / f"X.{kind}.json")
    monkeypatch.setattr(gear, "blender_available", lambda settings: True)

    def fake_pose(install, settings, asset, log=print, kind="gear"):
        calls.append(kind)
        if kind == "gear":
            return {"blender": {"anchors": wpose["blender"]["anchors"], "objects": {}}}
        if kind in ("weapons_in", "vtol", "flight"):
            raise gear.NoPose(f"this ship has no {gear.KINDS[kind][2]} animation")
        if kind in ("landed", "closed"):  # this ship looks the same on the ground, doors shut
            (tmp_path / f"X.{kind}.json").write_text(json.dumps({"version": gear.POSE_VERSION, "blender": {"objects": {}}}))
            raise gear.NoPose(f"this ship has no {kind} animation")
        return wpose

    monkeypatch.setattr(gear, "pose_for", fake_pose)
    monkeypatch.setattr(gear, "apply_pose", lambda g, o, p, log=print, hide_gear=True, skip=None, earlier=None:
                        (__import__("shutil").copyfile(g, o), 1)[1])
    out = gear.posed_glb(None, {}, {"record": "X"}, "preview", gear_up=True, weapons="out", log=lambda *_: None)
    # raising the gear also works out the landed shape, once
    assert out.name == "ship.preview-l.gearup.wout.glb" and calls == ["landed", "closed", "gear", "weapons_out"]
    calls.clear()
    assert gear.posed_glb(None, {}, {"record": "X"}, "preview", gear_up=True, weapons="out") == out  # cached
    assert "landed" not in calls   # the landed shape is known: not worked out again
    try:
        gear.posed_glb(None, {}, {"record": "X"}, "preview", vtol=True, log=lambda *_: None)
        raise AssertionError("expected NoPose")
    except gear.NoPose as e:
        assert e.kind == "vtol"
    try:
        gear.posed_glb(None, {}, {"record": "X"}, "preview", flight=True, log=lambda *_: None)
        raise AssertionError("expected NoPose")
    except gear.NoPose as e:
        assert e.kind == "flight"
    try:
        gear.posed_glb(None, {}, {"record": "X"}, "preview", weapons="in", log=lambda *_: None)
        raise AssertionError("expected NoPose")
    except gear.NoPose as e:
        assert e.kind == "weapons_in"


def test_a_pose_an_earlier_one_already_made_is_not_an_error(tmp_path, monkeypatch):
    # the Prowler with its gear up is in its VTOL shape already
    glb, wpose = _gun_ship(tmp_path)
    monkeypatch.setattr(models, "glb_for", lambda *a, **k: glb)
    monkeypatch.setattr(gear, "_pose_path", lambda install, asset, kind="gear": tmp_path / f"X.{kind}.json")
    monkeypatch.setattr(gear, "blender_available", lambda settings: False)
    monkeypatch.setattr(gear, "pose_for", lambda *a, **k: wpose)
    out = gear.posed_glb(None, {}, {"record": "X"}, "preview", weapons="out", vtol=True, log=lambda *_: None)
    assert out.name == "ship.preview-l.wout.glb"


def test_gear_down_shows_the_landed_shape_once_it_is_known(tmp_path, monkeypatch):
    """The Eclipse and Stingray fold their wings on the ground. Their export has the gear
    down but the wings flat, so gear down gets the landed pose when the ship has one."""
    glb, wing = _gun_ship(tmp_path)   # the "arm" stands in for a folding wingtip
    from scsandbox import models
    monkeypatch.setattr(models, "glb_for", lambda *a, **k: glb)
    monkeypatch.setattr(gear, "_pose_path", lambda install, asset, kind="gear": tmp_path / f"X.{kind}.json")
    monkeypatch.setattr(gear, "pose_for", lambda install, settings, asset, log=print, kind="gear": wing)
    # no Blender to work it out: the plain export
    monkeypatch.setattr(gear, "blender_available", lambda settings: False)
    assert gear.posed_glb(None, {}, {"record": "X"}, "preview") == glb
    monkeypatch.setattr(gear, "blender_available", lambda settings: True)
    (tmp_path / "X.landed.json").write_text(json.dumps(wing))
    out = gear.posed_glb(None, {}, {"record": "X"}, "preview", log=lambda *_: None)
    assert out.name == "ship.preview-l.landed.glb"
    sc = trimesh.load(out, force="scene")
    assert abs(sc.graph.get("anim_cannon_left")[0][1, 3] - 1) < 1e-6   # folded
    assert "Ship_LandingGear_Front_Anim" in sc.graph.nodes_geometry   # gear still down


def test_mirror_name_swaps_sides():
    assert gear._mirror_name("anvil_hornet_left_wing_landinggear.cdf") == "anvil_hornet_right_wing_landinggear.cdf"
    assert gear._mirror_name("LG_BackRight_Foot") == "LG_BackLeft_Foot"
    assert gear._mirror_name("anvil_hornet_front_landinggear.cdf") is None


def test_bombs_and_missiles_are_ordnance():
    assert gear.is_ordnance({"category": "scitem", "subcategory": "ships/weapons/missiles", "record": "BOMB_S10_FSKI_Colossus"})
    assert gear.is_ordnance({"category": "scitem", "subcategory": "", "record": "TORP_S10_Example"})
    assert not gear.is_ordnance({"category": "scitem", "subcategory": "ships/weapons/guns", "record": "KLWE_LaserRepeater_S3"})
    assert not gear.is_ordnance({"category": "spaceships", "record": "BOMB_like_ship_name"})


def test_stabilizers_out_poses_a_bomb_without_ship_shapes(tmp_path, monkeypatch):
    """A bomb's fins open from its own "deploy" clip. A bomb has no gear, landed shape or
    doors, so none of those are worked out, and no part is hidden as landing gear."""
    glb, fins = _gun_ship(tmp_path)   # the "arm" stands in for a tail fin
    from scsandbox import models
    monkeypatch.setattr(models, "glb_for", lambda *a, **k: glb)
    monkeypatch.setattr(gear, "_pose_path", lambda install, asset, kind="gear": tmp_path / f"X.{kind}.json")
    monkeypatch.setattr(gear, "blender_available", lambda settings: True)
    calls, hides = [], []

    def fake_pose(install, settings, asset, log=print, kind="gear"):
        calls.append(kind)
        return fins

    real_apply = gear.apply_pose

    def spy_apply(g, o, p, log=print, hide_gear=True, skip=None, earlier=None):
        hides.append(hide_gear)
        return real_apply(g, o, p, log, hide_gear=hide_gear, skip=skip, earlier=earlier)

    monkeypatch.setattr(gear, "pose_for", fake_pose)
    monkeypatch.setattr(gear, "apply_pose", spy_apply)
    bomb = {"record": "BOMB_S10_FSKI_Colossus", "category": "scitem", "subcategory": "ships/weapons/missiles"}
    out = gear.posed_glb(None, {}, bomb, "preview", fins=True, log=lambda *_: None)
    assert out.name == "ship.preview-l.fins.glb"
    assert calls[0] == "fins" and "landed" not in calls and "closed" not in calls
    assert hides == [False]
    sc = trimesh.load(out, force="scene")
    assert abs(sc.graph.get("anim_cannon_left")[0][1, 3] - 1) < 1e-6   # the fin swung out
    assert "Ship_LandingGear_Front_Anim" in sc.graph.nodes_geometry
    assert gear.posed_glb(None, {}, bomb, "preview") == glb   # stabilizers in: the export as is


def test_stabilizers_out_keeps_covers_and_doors_shut():
    """The Colossus's deploy clip also slides its side doors back, opening the nose. With
    the stabilizers out only the fins and the tail they hang from move; covers, doors and
    hatches (by name or source node) stay as exported."""
    mv = {"bind": np.eye(4).tolist(), "posed": np.eye(4).tolist()}
    objects = {n: dict(mv) for n in ("Body_mesh_1_back_body", "Body_mesh_2_right_door", "left_door_mesh",
                                     "grid_top_mesh", "fine_01_mesh", "nose_cover", "tail_mesh_2_tail_anim",
                                     "bigwing_01_mesh", "rear_fin_06_mesh", "Hatch.001", "part_7")}
    objects["part_7"] = dict(mv, source="Bay_Panel_Left")
    kept = gear.shut_covers(objects)
    assert set(objects) - set(kept) == {"Body_mesh_2_right_door", "left_door_mesh", "nose_cover", "Hatch.001", "part_7"}
    assert {"grid_top_mesh", "bigwing_01_mesh", "rear_fin_06_mesh", "Body_mesh_1_back_body"} <= set(kept)


def test_gear_parts_on_bones_dont_stretch_when_the_gear_goes_up(tmp_path):
    """The Asgard's rear left leg hangs on bones. The clip moves its bones and most of its
    parts: those parts go where their own move puts them, and the one only its bones move
    is hidden. A part on bones the clip doesn't touch keeps them."""
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=trimesh.transformations.translation_matrix(p))
    sc.graph.update(frame_to="Bone_Leg", frame_from="Body", matrix=trimesh.transformations.translation_matrix([0, -1, 3]))
    sc.graph.update(frame_to="Bone_Flap", frame_from="Body", matrix=trimesh.transformations.translation_matrix([0, 1, 3]))
    for name in ("Ship_LandingGear_Rear_Left", "LG_Piston", "Flap"):
        sc.add_geometry(box.copy(), node_name=name, geom_name=name.lower(), parent_node_name="Body",
                        transform=trimesh.transformations.translation_matrix([0, -1, 3]))
    glb = tmp_path / "ship.glb"
    sc.export(glb)

    def add_bones(doc):
        at = {nd.get("name"): i for i, nd in enumerate(doc["nodes"])}
        doc["skins"] = [{"joints": [at["Bone_Leg"]]}, {"joints": [at["Bone_Flap"]]}]
        for name, skin in (("Ship_LandingGear_Rear_Left", 0), ("LG_Piston", 0), ("Flap", 1)):
            nd = doc["nodes"][at[name]]
            nd["skin"] = skin
            for p in doc["meshes"][nd["mesh"]]["primitives"]:
                p["attributes"].update(JOINTS_0=0, WEIGHTS_0=0)
        return True
    from scsandbox import models
    models._edit_glb_json(glb, add_bones)

    up = trimesh.transformations.translation_matrix([0, 1, 0])
    moved = {n: {"bind": sc.graph.get(n)[0].tolist(), "posed": (up @ sc.graph.get(n)[0]).tolist(), "source": ""}
             for n in ("Bone_Leg", "LG_Piston")}
    pose = {"blender": {"anchors": {n: sc.graph.get(n)[0][:3, 3].tolist() for n in [*spots, "Bone_Flap"]}, "objects": moved}}
    out = tmp_path / "up.glb"
    assert gear.apply_pose(glb, out, pose, log=lambda *_: None) > 0
    doc = models._read_glb(out)[0]
    nd = {n.get("name"): n for n in doc["nodes"]}
    assert "mesh" not in nd["Ship_LandingGear_Rear_Left"] and "skin" not in nd["Ship_LandingGear_Rear_Left"]
    assert "skin" not in nd["LG_Piston"]
    assert "JOINTS_0" not in doc["meshes"][nd["LG_Piston"]["mesh"]]["primitives"][0]["attributes"]
    assert abs(np.array(nd["LG_Piston"]["matrix"]).reshape(4, 4).T[1, 3]) < 1e-6   # folded up 1 m
    assert nd["Flap"]["skin"] == 1
    assert "JOINTS_0" in doc["meshes"][nd["Flap"]["mesh"]]["primitives"][0]["attributes"]


def _port(place, tilt, clip="item_1__door_close", name="fuelport_top", door=None):
    """A fuel port's root and door: at rest at `place`, and after its door clip, which
    turns the whole port by `tilt` and moves the door by `door` on the port."""
    T = trimesh.transformations
    root = T.translation_matrix(place)
    lid = root @ T.translation_matrix([0, 1, 0])
    turned = root @ tilt @ np.linalg.inv(root)
    objects = {f"lid_0_{name}": {"bind": root.tolist(), "posed": (turned @ root).tolist(), "source": ""},
               "lid": {"bind": lid.tolist(), "posed": (turned @ lid @ (np.eye(4) if door is None else door)).tolist(), "source": ""}}
    return {"objects": objects, "clips": [{"name": clip, "mode": "snap_last", "root": name, "parts": sorted(objects)}]}


def test_closing_doors_leaves_the_item_on_its_mount():
    T = trimesh.transformations
    upright = T.rotation_matrix(np.radians(90), [1, 0, 0])
    # the Centaurus's top fuel port: the clip only stands the whole port up, so nothing moves
    assert gear.keep_mounts(_port([0, 28, 3], upright)) == {}
    # a door that really closes still closes, on a port that stays put
    shut = T.rotation_matrix(np.radians(-70), [1, 0, 0])
    kept = gear.keep_mounts(_port([0, 28, 3], upright, door=shut))
    assert list(kept) == ["lid"]
    assert np.allclose(kept["lid"]["posed"], T.translation_matrix([0, 29, 3]) @ shut)


def test_closing_doors_keeps_moves_of_items_whose_root_stays():
    T = trimesh.transformations
    pose = _port([0, 0, 0], np.eye(4), door=T.translation_matrix([0, 0, 2]))
    del pose["objects"]["lid_0_fuelport_top"]     # only parts that moved are listed
    assert gear.keep_mounts(pose) == pose["objects"]
    # the ship's own door clips have no item root and are left alone
    pose = _port([0, 0, 0], T.rotation_matrix(0.5, [1, 0, 0]))
    del pose["clips"][0]["root"]
    assert gear.keep_mounts(pose) == pose["objects"]


def test_closing_doors_of_the_same_item_mounted_twice():
    T = trimesh.transformations
    a = _port([-5, 0, 0], T.rotation_matrix(0.3, [1, 0, 0]))
    b = _port([5, 0, 0], T.rotation_matrix(-0.8, [0, 0, 1]))
    objects = {**a["objects"], **{f"{n}.001": o for n, o in b["objects"].items()}}
    clip = {**a["clips"][0], "parts": sorted(objects)}
    assert gear.keep_mounts({"objects": objects, "clips": [clip]}) == {}


def test_clip_files_get_names_blender_can_open(tmp_path):
    long = "animations/animations_spaceships_ships_drak_ironclad_exterior_landinggear_extend_a.caf.json"
    (tmp_path / "animations").mkdir()
    (tmp_path / long).write_text('{"bones": {"a": 1}}')
    (tmp_path / "animations/door_open.json").write_text("{}")
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps({"root_entity": {"animations": [
        {"name": "x/extend_a.caf", "sidecar": long}, {"name": "door_open", "sidecar": "animations/door_open.json"},
        {"name": "again", "sidecar": long}]}}))
    assert gear.shorten_clip_files(scene) == 1
    clips = json.loads(scene.read_text())["root_entity"]["animations"]
    assert [c["name"] for c in clips] == ["x/extend_a.caf", "door_open", "again"]
    assert clips[0]["sidecar"] == clips[2]["sidecar"] and len(clips[0]["sidecar"]) < 25
    assert json.loads((tmp_path / clips[0]["sidecar"]).read_text()) == {"bones": {"a": 1}}
    assert not (tmp_path / long).exists() and clips[1]["sidecar"] == "animations/door_open.json"
    assert gear.shorten_clip_files(scene) == 0


def test_rig_from_another_starbreaker_is_exported_again(tmp_path, monkeypatch):
    monkeypatch.setattr(gear.tools, "installed_version", lambda t: "v0.4.0")
    package = tmp_path / "Packages" / "Ship"
    package.mkdir(parents=True)
    assert gear._rig_outdated(tmp_path)               # 0.3.2 left nothing behind
    (package / ".export_stamp.json").write_text("{}")
    assert not gear._rig_outdated(tmp_path)
    (tmp_path / "starbreaker.txt").write_text("v0.3.2")
    assert gear._rig_outdated(tmp_path)
    (tmp_path / "starbreaker.txt").write_text("v0.4.0")
    assert not gear._rig_outdated(tmp_path)


def test_leg_the_clip_misses_is_hidden_when_its_twin_folds_up(tmp_path):
    """The F7C Mk I: the left wing leg is built from parts that fold, the right one is a
    single mesh no clip reaches, and it stayed out with the gear up."""
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    T = trimesh.transformations.translation_matrix
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6], "Fin": [0, 2, 5]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=T(p))
    for side, x in (("left", -3), ("right", 3)):
        sc.add_geometry(box.copy(), node_name=f"ship_{side}_wing_landinggear.cdf", geom_name=side, parent_node_name="Body",
                        transform=T([x, -2, 0]))
    glb, out = tmp_path / "ship.glb", tmp_path / "up.glb"
    sc.export(glb)
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    left = "ship_left_wing_landinggear.cdf"
    bind = C @ sc.graph.get(left)[0]
    pose = {"blender": {"anchors": {n: (C @ sc.graph.get(n)[0])[:3, 3].tolist() for n in [*spots, left]},
                        "objects": {left: {"bind": bind.tolist(), "posed": (T([0, 0, 1.5]) @ bind).tolist(), "source": ""}}}}
    gear.apply_pose(glb, out, pose, log=lambda *_: None)
    shown = trimesh.load(out, force="scene").graph.nodes_geometry
    assert left in shown and "ship_right_wing_landinggear.cdf" not in shown


def _folding_legs(tmp_path, legs, frame=None):
    """A ship whose legs all follow the clip; legs: {item name: (x, how far it goes up)}.
    frame: how low a still part reaches that every leg hangs from."""
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    T = trimesh.transformations.translation_matrix
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6], "Fin": [0, 2, 5]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=T(p))
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    objects = {}
    for item, (x, rise) in legs.items():
        sc.graph.update(frame_to=item, frame_from="Body", matrix=T([x, -2, 0]))
        top = item
        if frame is not None:
            top = f"frame_{item[:-4]}"
            sc.add_geometry(trimesh.creation.box((0.8, frame, 0.8)), node_name=top, geom_name=top, parent_node_name=item,
                            transform=T([0, -frame / 2, 0]))
        foot = trimesh.creation.box((1, 1, 1)).subdivide()
        sc.add_geometry(foot, node_name=f"foot_{item[:-4]}", geom_name=f"foot_{item}", parent_node_name=top, transform=T([0, -3, 0]))
        bind = C @ sc.graph.get(f"foot_{item[:-4]}")[0]
        objects[f"foot_{item[:-4]}"] = {"bind": bind.tolist(), "posed": (T([0, 0, rise]) @ bind).tolist(), "source": ""}
    glb, out = tmp_path / "ship.glb", tmp_path / "up.glb"
    sc.export(glb)

    def shared_buffer(doc):  # StarBreaker's boxes cover the whole buffer parts share
        for n, a in enumerate(a for a in doc["accessors"] if a.get("type") == "VEC3" and "min" in a):
            a["min"], a["max"] = [v - 5 * n for v in a["min"]], [v + 5 for v in a["max"]]
        return True

    models._edit_glb_json(glb, shared_buffer)
    anchors = {n: (C @ sc.graph.get(n)[0])[:3, 3].tolist() for n in [*spots, *objects]}
    gear.apply_pose(glb, out, {"blender": {"anchors": anchors, "objects": objects}}, log=lambda *_: None)
    return set(trimesh.load(out, force="scene").graph.nodes_geometry)


def test_leg_folded_lower_than_its_twin_is_hidden_with_it(tmp_path):
    # the C2, A2 and M2: the rear left leg came out through its shut hatch
    legs = {"ship_Rear_L_LandingGear.cga": (-3, 1.0), "ship_Rear_R_LandingGear.cga": (3, 1.9)}
    assert _folding_legs(tmp_path, legs) == {"Body"}
    legs["ship_Rear_L_LandingGear.cga"] = (-3, 1.8)
    assert len(_folding_legs(tmp_path, legs)) == 3


def test_still_frame_of_a_folding_leg_stays_with_it(tmp_path):
    # the Cutter's front leg vanished and left an empty bay: its frame doesn't move
    leg = {"ship_Landinggear_Front.cga": (0, 2.0)}
    assert len(_folding_legs(tmp_path, leg, frame=1.4)) == 3
    # a main strut left standing below the folded parts is still hidden
    leg["ship_Landinggear_Front.cga"] = (0, 3.0)
    assert _folding_legs(tmp_path, leg, frame=3.0) == {"Body"}


def test_small_parts_of_a_hidden_leg_dont_float(tmp_path):
    # the Idris: its legs' main meshes hide, and four hinges stayed in midair under the hull
    sc = trimesh.Scene()
    T = trimesh.transformations.translation_matrix
    box = trimesh.creation.box((1, 1, 1))
    big = box.subdivide().subdivide()
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=T(p))
    sc.graph.update(frame_to="Landing_Gear_Front.cdf", frame_from="Body", matrix=T([0, -1, 0]))
    sc.graph.update(frame_to="Bone_Leg", frame_from="Landing_Gear_Front.cdf")
    parts = {"LG_Foot": (big, [0, -3, 0]), "LG_Pin": (box, [0, -2, 0]), "LG_Base": (box, [0, -9, 0]),
             "LG_Hinge": (trimesh.creation.box((0.2, 6, 0.2)), [0, 0, 0])}
    for name, (mesh, p) in parts.items():
        sc.add_geometry(mesh.copy(), node_name=name, geom_name=name.lower(), parent_node_name="Landing_Gear_Front.cdf", transform=T(p))
    sc.add_geometry(big.copy(), node_name="Landing_Gear_Front_Skin", geom_name="main", parent_node_name="Body", transform=T([0, -3, 0]))
    glb, out = tmp_path / "ship.glb", tmp_path / "up.glb"
    sc.export(glb)

    def add_bones(doc):
        at = {nd.get("name"): i for i, nd in enumerate(doc["nodes"])}
        doc["skins"] = [{"joints": [at["Bone_Leg"]]}]
        doc["nodes"][at["Landing_Gear_Front_Skin"]]["skin"] = 0
        return True

    models._edit_glb_json(glb, add_bones)
    moved = {n: {"bind": sc.graph.get(n)[0].tolist(), "posed": (T([0, 2, 0]) @ sc.graph.get(n)[0]).tolist(), "source": ""}
             for n in ("Bone_Leg", *parts)}
    pose = {"blender": {"anchors": {n: sc.graph.get(n)[0][:3, 3].tolist() for n in spots}, "objects": moved}}
    gear.apply_pose(glb, out, pose, log=lambda *_: None)
    assert {n["name"] for n in models._read_glb(out)[0]["nodes"] if "mesh" in n} == {"Body", "LG_Foot", "LG_Pin"}


def test_leg_sticking_out_through_shut_doors():
    door = trimesh.creation.box((4, 4, 0.1)).triangles     # its underside at -0.05
    leg = trimesh.creation.box((1, 1, 1)).subdivide().subdivide().vertices + [0.01, 0.02, 0]
    assert gear._under_doors(leg + [0, 0, 0.45], door) == (1, 0)        # reaches -0.05: flush
    covered, out = gear._under_doors(leg + [0, 0, 0.35], door)          # its bottom face 10 cm out
    assert covered == 1 and out == np.isclose(leg[:, 2], -0.5).mean()
    assert gear._under_doors(leg + [0, 0, -3], door) == (1, 1)          # below the doors altogether
    assert gear._under_doors(leg + [9, 0, 0], door) == (0, 0)           # beside them


def _legs_on_an_engine(tmp_path, moves):
    """Two legs of a foot and a collar under an engine; moves: {part: how far its own clip
    lifts it}. Returns the parts that still show with the gear up, and the engine's height."""
    move = trimesh.transformations.translation_matrix
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    for name, p in {"Wing_L": [-9, 0, 0], "Wing_R": [9, 0, 0], "Nose": [0, 0, -9], "Tail": [0, 3, 9]}.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=move(p))
    sc.add_geometry(box, node_name="engine", geom_name="engine", parent_node_name="Body", transform=move([0, -2, 0]))
    parts = []
    for i in (1, 2):
        sc.graph.update(frame_to=f"hardpoint_LG_{i}", frame_from="engine", matrix=move([0, -1, 3 * i]))
        sc.graph.update(frame_to=f"LG_{i}_Root", frame_from=f"hardpoint_LG_{i}", matrix=np.eye(4))
        for part, y in (("Foot", -3), ("Collar", -2.5)):
            name = f"LG_{i}_{part}"
            sc.add_geometry(box, node_name=name, geom_name=name, parent_node_name=f"LG_{i}_Root", transform=move([0, y, 0]))
            parts.append(name)
    glb = tmp_path / "ship.glb"
    sc.export(glb)
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    world = {n: C @ sc.graph.get(n)[0] for n in ["Wing_L", "Wing_R", "Nose", "Tail", "engine", *parts]}
    objects = {n: {"bind": world[n].tolist(), "source": "",
                   "posed": (move([0, 4, moves.get(n, 0)]) @ world[n]).tolist()} for n in ["engine", *parts]}
    pose = {"blender": {"anchors": {n: m[:3, 3].tolist() for n, m in world.items()}, "objects": objects}}
    gear.apply_pose(glb, tmp_path / "up.glb", pose, log=lambda *_: None)
    return {n["name"] for n in models._read_glb(tmp_path / "up.glb")[0]["nodes"] if n.get("mesh") is not None} & set(parts)


def test_what_no_clip_folds_under_a_moving_engine_goes_inside(tmp_path):
    # the older Constellations: their engines slide back with the gear. The fourth leg is one
    # solid mesh no clip reaches, and collars of the second stayed in midair below it
    assert _legs_on_an_engine(tmp_path, {"LG_1_Foot": 3}) == {"LG_1_Foot"}
    # a piece above the folded leg stays with it
    assert _legs_on_an_engine(tmp_path, {"LG_1_Foot": 0.4, "LG_2_Foot": 3, "LG_2_Collar": 3}) == \
        {"LG_1_Foot", "LG_1_Collar", "LG_2_Foot", "LG_2_Collar"}


def test_legs_that_only_ride_on_a_moving_part_stay(tmp_path):
    # no leg on it folds: the clip says nothing about them, so nothing is put away
    assert len(_legs_on_an_engine(tmp_path, {})) == 4


def test_the_doors_over_a_turret_open_with_the_weapons_out(tmp_path, monkeypatch):
    glb = tmp_path / "ship.preview-h.glb"
    glb.write_bytes(b"x")
    applied = []

    def shape(names, **more):
        return {"version": gear.POSE_VERSION, "clips": [], "blender": {**more, "objects": {
            n: {"bind": np.eye(4).tolist(), "posed": (np.eye(4) * 2).tolist()} for n in names}}}

    poses = {"closed": shape(["ramp", "turret_door"], turret_doors=["turret_door"]), "weapons_out": shape(["gun"])}
    monkeypatch.setattr(gear, "_pose_path", lambda inst, asset, kind="gear": tmp_path / f"{kind}.json")
    monkeypatch.setattr(gear.models, "glb_for", lambda *a, **k: glb)
    monkeypatch.setattr(gear.models, "fix_floating_parts", lambda *a: None)
    monkeypatch.setattr(gear, "blender_available", lambda s: False)
    monkeypatch.setattr(gear.itemclips, "open_items", lambda *a: None)
    monkeypatch.setattr(gear, "pose_for", lambda inst, s, asset, log=print, kind="gear": poses[kind])

    def apply(src, out, pose, log=print, **_):
        applied.append((src.name, set(pose["blender"]["objects"])))
        out.write_bytes(b"y")
        return 1

    monkeypatch.setattr(gear, "apply_pose", apply)

    def show(weapons):
        applied.clear()
        for kind, pose in poses.items():
            (tmp_path / f"{kind}.json").write_text(json.dumps(pose))
        return gear.posed_glb(None, {}, {"record": "ship"}, "preview", weapons=weapons, log=lambda *_: None).name, applied

    assert show(None) == ("ship.preview-h.closed.glb", [("ship.preview-h.glb", {"ramp", "turret_door"})])
    # a file of its own, so the two never stand in for each other
    assert show("out") == ("ship.preview-h.closed_wout.wout.glb",
                           [("ship.preview-h.glb", {"ramp"}), ("ship.preview-h.closed_wout.glb", {"gun"})])
    # nothing else to close
    poses["closed"] = shape(["turret_door"], turret_doors=["turret_door"])
    assert show("out") == ("ship.preview-h.wout.glb", [("ship.preview-h.glb", {"gun"})])


def test_a_cover_opens_on_an_engine_that_an_earlier_pose_moved(tmp_path):
    # the older Constellations with the gear up and VTOL on
    move, turn = trimesh.transformations.translation_matrix, trimesh.transformations.rotation_matrix
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    sc.add_geometry(box, node_name="Body", geom_name="body")
    for name, p in {"Wing_L": [-9, 0, 0], "Wing_R": [9, 0, 0], "Nose": [0, 0, -9], "Tail": [0, 3, 9]}.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=move(p))
    sc.add_geometry(box, node_name="engine", geom_name="engine", parent_node_name="Body", transform=move([0, -2, 0]))
    sc.add_geometry(box, node_name="cover", geom_name="cover", parent_node_name="engine", transform=move([1, 0, 0]))
    sc.export(tmp_path / "ship.glb")
    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    world = {n: C @ sc.graph.get(n)[0] for n in ["Wing_L", "Wing_R", "Nose", "Tail", "engine", "cover"]}
    anchors = {n: m[:3, 3].tolist() for n, m in world.items()}

    def pose(**posed):
        return {"blender": {"anchors": anchors, "objects": {
            n: {"bind": world[n].tolist(), "posed": m.tolist(), "source": ""} for n, m in posed.items()}}}

    slide = move([0, 5, 0])
    up = pose(engine=slide @ world["engine"], cover=slide @ world["cover"])
    opened = world["cover"] @ turn(np.pi / 2, [0, 0, 1])       # around its own hinge
    gear.apply_pose(tmp_path / "ship.glb", tmp_path / "up.glb", up, log=lambda *_: None)
    before = {n: (o["bind"], o["posed"]) for n, o in up["blender"]["objects"].items()}
    gear.apply_pose(tmp_path / "up.glb", tmp_path / "vtol.glb", pose(cover=opened), log=lambda *_: None, hide_gear=False,
                    skip={n: p for n, (_, p) in before.items()}, earlier=before)
    out = trimesh.load(tmp_path / "vtol.glb", force="scene")
    assert np.allclose(C @ out.graph.get("cover")[0], slide @ opened, atol=1e-5)
    assert np.allclose(C @ out.graph.get("engine")[0], slide @ world["engine"], atol=1e-5)
    # on an engine that stayed where it was, nothing is different
    gear.apply_pose(tmp_path / "ship.glb", tmp_path / "plain.glb", pose(cover=opened), log=lambda *_: None, hide_gear=False)
    out = trimesh.load(tmp_path / "plain.glb", force="scene")
    assert np.allclose(C @ out.graph.get("cover")[0], opened, atol=1e-5)
