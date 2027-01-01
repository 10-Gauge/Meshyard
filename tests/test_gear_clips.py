"""Which clips blender/gear_pose.py plays for the landing gear, against a stand-in Blender."""

import json
import runpy
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scsandbox" / "blender" / "gear_pose.py"


class Vec(tuple):
    x, y, z = (property(lambda self, i=i: self[i]) for i in range(3))

    def __sub__(self, other):
        return Vec(a - b for a, b in zip(self, other))


class Mat:
    """A move without rotation, with what the script reads from a Blender matrix."""

    def __init__(self, xyz):
        self.translation = Vec(xyz)

    def copy(self):
        return Mat(self.translation)

    def __getitem__(self, r):
        return [float(r == c) for c in range(3)] + [self.translation[r]] if r < 3 else [0.0, 0.0, 0.0, 1.0]

    def inverted(self):
        return Mat(-v for v in self.translation)

    def __matmul__(self, v):
        moved = Vec(a + b for a, b in zip(self.translation, v.translation if isinstance(v, Mat) else v))
        return Mat(moved) if isinstance(v, Mat) else moved


class Obj(dict):
    def __init__(self, name, z, half, parent=None, kind="MESH"):
        super().__init__()
        self.name, self.parent, self.type, self.rest = name, parent, kind, z
        self.matrix_world = Mat(z if isinstance(z, tuple) else (0, 0, z))
        self.bound_box = [(0, 0, -half), (0, 0, half)]
        self.rotation_mode, self.rotation_quaternion = "QUATERNION", (1, 0, 0, 0)

    @property
    def location(self):
        return self.matrix_world.translation

    @location.setter
    def location(self, xyz):
        self.matrix_world = Mat(xyz)


def run(tmp_path, monkeypatch, kind, objects, clips, listed, wing_ends=None, left_out=()):
    """clips: {name: ({object: z at the first frame}, {object: z at the last frame})}.
    left_out: clips whose tagged uses the add-on doesn't offer."""
    (tmp_path / "wing_ends.json").write_text(json.dumps({"clips": wing_ends}) if wing_ends is not None else "not json")
    root = Obj("package", 0, 0, kind="EMPTY")
    root["starbreaker_package_root"] = True
    objects = [root, *objects]
    by_name = {o.name: o for o in objects}

    def restore(_root):
        for o in objects:
            o.matrix_world = Mat(o.rest if isinstance(o.rest, tuple) else (0, 0, o.rest))

    restore(root)

    def play(_context, _root, name, mode):
        if mode != "none":
            for n, z in clips[name.split(":")[-1]][mode == "snap_last"].items():
                by_name[n].matrix_world = Mat((0, 0, z))

    names = []
    for a in listed:
        names += [f"fragment:{i}:{a['name']}" for i in range(len(a["fragments"])) if a["name"] not in left_out]
    ops = types.SimpleNamespace(_load_package_from_root=lambda r: None, available_package_animation_names=lambda p: names,
                                apply_animation_mode_to_package_root=play, _restore_bind_pose=restore)
    (tmp_path / "scene.json").write_text(json.dumps({"root_entity": {"animations": listed + [
        {"name": n} for n in clips if n.endswith(".caf")]}}))

    class Objects(list):
        def __getitem__(self, k):
            return by_name[k] if isinstance(k, str) else list.__getitem__(self, k)

    bpy = types.SimpleNamespace(data=types.SimpleNamespace(objects=Objects(objects), filepath=str(tmp_path / "scene.blend")),
                                context=types.SimpleNamespace(view_layer=types.SimpleNamespace(update=lambda: None)))
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "addon_utils", types.SimpleNamespace(enable=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "mathutils", types.SimpleNamespace(Vector=Vec))
    monkeypatch.setitem(sys.modules, "starbreaker_addon", types.ModuleType("starbreaker_addon"))
    monkeypatch.setitem(sys.modules, "starbreaker_addon.runtime", types.SimpleNamespace(package_ops=ops))
    out = tmp_path / f"{kind}.json"
    monkeypatch.setattr(sys, "argv", ["blender", "--", str(out), kind])
    runpy.run_path(str(SCRIPT))
    result = json.loads(out.read_text())
    assert result["error"] is None
    return result


def action(name, *tags):
    return {"name": name, "fragments": [{"fragment": "Landing_Gear", "frag_tags": [t]} for t in tags]}


def ship(leg_z):
    hull = Obj("body", 0, 5)
    dummy = Obj("body_5_landing_gear_fake_anim", 0, 0, hull, "EMPTY")
    door = Obj("anim_landing_gear_door_front", -5, 0.1, hull)
    fin = Obj("belly_fin", -5, 1, hull)
    legs = [Obj(f"leg_{i}", leg_z, 1, Obj(f"landing_gear_side_{i}", 0, 0, hull, "EMPTY")) for i in range(30)]
    return [hull, dummy, door, fin, *legs, *(leg.parent for leg in legs)], [leg.name for leg in legs]


def test_gear_door_names(tmp_path, monkeypatch):
    clips = {"landing_gear_extend": ({}, {"BellyGearDoor_Left": -6})}
    objects = [Obj("body", 0, 5), Obj("BellyGearDoor_Left", -5, 0.1), Obj("landing_gear_leg", -6, 1)]
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, [action("landing_gear_extend", "Deploy")])
    assert set(landed["objects"]) == {"BellyGearDoor_Left"}


@pytest.mark.parametrize("folder", ["landinggear/ship_landing_gear_side_01_extend_a.caf", "ship_landinggear_rear_left_deploy.caf"])
def test_legs_with_their_own_clips_fold_up(tmp_path, monkeypatch, folder):
    # exported gear down; the ship's action moves a door and a fin, not the legs
    objects, legs = ship(leg_z=-6)
    clip = "animations/ships/" + folder
    clips = {"landing_gear_deploy": ({}, {"belly_fin": -4, "anim_landing_gear_door_front": -5.5}),
             clip: ({n: -2 for n in legs}, {})}
    listed = [action("landing_gear_deploy", "Deploy")]
    up = run(tmp_path, monkeypatch, "gear", objects, clips, listed)
    assert set(legs) <= set(up["objects"])
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, listed)
    assert not landed.get("gear_down")
    assert "belly_fin" in landed["objects"] and not set(legs) & set(landed["objects"])


def test_ship_exported_gear_up_lands_on_its_legs_own_clips(tmp_path, monkeypatch):
    # the Ironclad: its action only lifts a dummy, so the app said it had no gear animation
    objects, legs = ship(leg_z=-2)
    clips = {"landing_gear_deploy": ({}, {"body_5_landing_gear_fake_anim": 2.8}),
             "animations/ships/landinggear/ship_landing_gear_side_01_extend.caf": ({}, {n: -6 for n in legs})}
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, [action("landing_gear_deploy", "Deploy")])
    assert landed["gear_down"] is True
    assert set(legs) <= set(landed["objects"])


def test_leg_clips_are_left_alone_when_the_action_moves_the_legs(tmp_path, monkeypatch):
    objects, legs = ship(leg_z=-6)
    clips = {"landing_gear_deploy": ({n: -2 for n in legs}, {}),
             "animations/ships/ship_landinggear_rear_left_deploy.caf": ({"belly_fin": 9}, {})}
    up = run(tmp_path, monkeypatch, "gear", objects, clips, [action("landing_gear_deploy", "Deploy")])
    assert set(up["objects"]) == set(legs)


def test_ship_that_folds_as_it_lands_still_raises_legs_that_are_out(tmp_path, monkeypatch):
    # the Clipper and Talon: landing moves the wings too, far more parts than the legs, which
    # read as "exported gear up" and left the gear down whatever the switch said
    objects, legs = ship(leg_z=-6)
    wings = [Obj(f"wing_{i}", 3, 1) for i in range(200)]
    clips = {"landing_gear_retract": ({}, {n: -3 for n in legs}),
             "landing_gear_deploy": ({}, {w.name: 1 for w in wings} | {n: -6.2 for n in legs})}
    listed = [action("landing_gear_deploy", "Deploy"), action("landing_gear_retract", "Retract")]
    landed = run(tmp_path, monkeypatch, "landed", objects + wings, clips, listed)
    assert landed["gear_down"] and landed["legs_lift"]
    # exported gear up: raising the gear again moves nothing
    objects, legs = ship(leg_z=-3)
    clips["landing_gear_deploy"] = ({}, {w.name: 1 for w in wings} | {n: -6 for n in legs})
    landed = run(tmp_path, monkeypatch, "landed", objects + wings, clips, listed)
    assert landed["gear_down"] and not landed["legs_lift"]


def test_exported_gear_up_needs_legs_that_are_in(tmp_path, monkeypatch):
    from scsandbox import gear
    monkeypatch.setattr(gear, "_pose_path", lambda inst, asset, kind="gear": tmp_path / f"{kind}.json")
    for lift, up in ((False, True), (True, False)):
        (tmp_path / "landed.json").write_text(json.dumps(
            {"version": gear.POSE_VERSION, "blender": {"objects": {"a": {}}, "gear_down": True, "legs_lift": lift}}))
        assert gear.exported_gear_up(None, {}) is up


def test_ordinary_ship_exported_gear_down(tmp_path, monkeypatch):
    objects, legs = ship(leg_z=-6)
    clips = {"landing_gear_deploy": ({n: -2 for n in legs}, {n: -6.1 for n in legs})}
    listed = [action("landing_gear_deploy", "Deploy")]
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, listed)
    assert not landed.get("gear_down") and landed["objects"] == {}


def test_a_clip_with_the_same_file_name_from_another_ship_is_not_played(tmp_path, monkeypatch):
    # the F7A Mk II: an older Hornet's clip shares the name of its own, moves more and
    # scatters the legs
    objects, legs = ship(leg_z=-6)
    old = "animations/ships/f7a/landing_gear_deploy.caf"
    clips = {"landing_gear_deploy": ({n: -2 for n in legs}, {n: -6.1 for n in legs}),
             old: ({n: -20 for n in legs} | {"belly_fin": 9}, {n: -20 for n in legs} | {"belly_fin": 9})}
    listed = [action("landing_gear_deploy", "Deploy"), action(old, "Deploy")]
    up = run(tmp_path, monkeypatch, "gear", objects, clips, listed)
    assert set(up["objects"]) == set(legs) and up["objects"][legs[0]]["posed"][2][3] == -2
    assert not run(tmp_path, monkeypatch, "landed", objects, clips, listed).get("gear_down")


def test_legs_no_clip_bends_are_out_in_the_export(tmp_path, monkeypatch):
    # the Prowler: landing lowers the wings its feet hang on, and the feet's own clips
    # aren't in the export, so they stand out whatever the switch says
    hull = Obj("body", 0, 5)
    wing = Obj("wing", 0, 1, hull)
    feet = [Obj(f"foot_{i}", -6, 1, Obj(f"wing_landing_gear_{i}", -4, 0, wing, "EMPTY")) for i in range(30)]
    clip = "landing_mode_deploy"
    down = {"wing": -1.4} | {f.name: -7.4 for f in feet} | {f.parent.name: -5.4 for f in feet}
    objects = [hull, wing, *feet, *(f.parent for f in feet)]
    listed = [action(clip, "Deploy", "Retract")]
    landed = run(tmp_path, monkeypatch, "landed", objects, {clip: ({}, down)}, listed)
    assert landed["gear_down"] and landed["legs_lift"]
    # legs that unfold from their mounts were in
    down = down | {f.name: -9 for f in feet}
    landed = run(tmp_path, monkeypatch, "landed", objects, {clip: ({}, down)}, listed)
    assert landed["gear_down"] and not landed["legs_lift"]


def test_ship_exported_in_vtol_levels_its_thrusters_for_flight(tmp_path, monkeypatch):
    clip = "animations/ships/ship_vtol_mode_deploy.caf"
    objects = [Obj("body", 0, 5), Obj("pod", 0, 1), Obj("gun", 0, 1)]
    listed = [{"name": clip, "fragments": [{"fragment": "VTOL", "frag_tags": []}]}]
    flight = run(tmp_path, monkeypatch, "flight", objects, {clip: ({"pod": 6}, {"gun": -0.2})}, listed)
    assert flight["objects"]["pod"]["posed"][2][3] == 6
    # exported with them level: flight changes nothing
    assert run(tmp_path, monkeypatch, "flight", objects, {clip: ({}, {"pod": -6})}, listed)["objects"] == {}


def test_gear_down_opens_doors_the_export_left_shut(tmp_path, monkeypatch):
    # the Hornets, Gladius, Centaurus and Perseus: the legs stood through shut doors. The
    # clip's last frame opens them, and folds the wings, which stay as exported
    objects, legs = ship(leg_z=-6)
    door = "anim_landing_gear_door_front"
    clips = {"landing_gear_deploy": ({n: -2 for n in legs}, {n: -6.1 for n in legs} | {door: -5.5, "belly_fin": -4})}
    listed = [action("landing_gear_deploy", "Deploy")]
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, listed)
    assert set(landed["objects"]) == {door} and landed["objects"][door]["posed"][2][3] == -5.5
    # doors the export already has open stay as they are: going up moves them just as far
    clips["landing_gear_deploy"][0][door] = -4.5
    assert run(tmp_path, monkeypatch, "landed", objects, clips, listed)["objects"] == {}


def _bays(speed=(1, -1)):
    """The Ares: legs of one solid mesh that their clip can't move, and a clip of the same
    action for the doors on the hull, the front ones open in the export, the wing's shut."""
    hull = Obj("body", 0, 5)
    hinges = {n: Obj(f"landinggear_{n}_hinge", -5, 0.1, hull) for n in ("front", "wing")}
    hatches = {n: Obj(f"landinggear_{n}_hatch", -5, 1, hinges[n]) for n in hinges}
    legs = [Obj(f"bird_landing_gear_{n}_skin", -7, 1, hull) for n in hinges]
    doors = "animations/ships/bird_landinggear_door_open.caf"
    shut = {"landinggear_front_hinge": -4.9, "landinggear_front_hatch": -4}
    opened = {"landinggear_wing_hinge": -5.2, "landinggear_wing_hatch": -6.5}
    clips = {"landing_gear_extend": ({}, {}), doors: (shut, opened) if speed[0] > 0 else (opened, shut)}
    use = lambda tag, s: {"fragment": "Landing_Gear", "frag_tags": [tag], "animations": [{"name": "x", "speed": s}]}  # noqa: E731
    listed = [action("landing_gear_extend", "Deploy", "Retract"),
              {"name": doors, "fragments": [use("Deploy", speed[0]), use("Retract", speed[1]), use("Compress", 1)]}]
    return [hull, *hinges.values(), *hatches.values(), *legs], clips, listed, doors, shut, opened


@pytest.mark.parametrize("speed", [(1, -1), (-1, 1), (None, -1)])
def test_the_gear_actions_door_clip_counts_when_the_legs_cant_move(tmp_path, monkeypatch, speed):
    objects, clips, listed, doors, shut, opened = _bays(speed=tuple(s or 1 for s in speed))
    if speed[0] is None:
        del listed[1]["fragments"][0]["animations"][0]["speed"]
    heights = lambda r: {n: m["posed"][2][3] for n, m in r["objects"].items()}  # noqa: E731
    up = run(tmp_path, monkeypatch, "gear", objects, clips, listed, left_out={doors})
    assert heights(up) == pytest.approx(shut) and [c["name"] for c in up["clips"]] == [doors]
    # gear down, the doors the export has shut open on their hinges, right where the clip has them
    down = run(tmp_path, monkeypatch, "landed", objects, clips, listed, left_out={doors})
    assert heights(down) == pytest.approx(opened)


def test_a_door_clip_whose_uses_disagree_is_left_alone(tmp_path, monkeypatch):
    objects, clips, listed, doors, *_ = _bays(speed=(1, 1))
    assert run(tmp_path, monkeypatch, "gear", objects, clips, listed, left_out={doors})["objects"] == {}


def test_a_hinge_that_carries_more_than_a_door_stays(tmp_path, monkeypatch):
    objects, clips, listed, doors, _, opened = _bays()
    hinge = next(o for o in objects if o.name == "landinggear_wing_hinge")
    down = run(tmp_path, monkeypatch, "landed", [*objects, Obj("lamp", -5, 0.1, hinge)], clips, listed, left_out={doors})
    assert set(down["objects"]) == {"landinggear_wing_hatch"}


def test_a_clip_with_the_same_file_name_for_the_hull_is_played_too(tmp_path, monkeypatch):
    # the F7C-M Mk I: one clip moves the legs, another with the same name the hull's gear doors
    objects, legs = ship(leg_z=-6)
    door, hull = "anim_landing_gear_door_front", "animations/ships/f7cm/landing_gear_deploy.caf"
    clips = {"landing_gear_deploy": ({n: -2 for n in legs}, {n: -6.1 for n in legs}), hull: ({}, {door: -5.5})}

    def listed(own, other):
        return [action("landing_gear_deploy", "Deploy") | {"sources": [{"skeleton_path": p} for p in own]},
                action(hull, "Deploy") | {"sources": [{"skeleton_path": other}]}]

    apart = listed(["front_leg.chr", "wing_leg.chr"], "f7cm.cga")
    assert set(run(tmp_path, monkeypatch, "landed", objects, clips, apart)["objects"]) == {door}
    assert set(run(tmp_path, monkeypatch, "gear", objects, clips, apart)["objects"]) == set(legs)
    same = listed(["front_leg.chr", "F7CM.cga"], "f7cm.cga")
    assert run(tmp_path, monkeypatch, "landed", objects, clips, same)["objects"] == {}


def test_gear_hatches_open_in_a_clip_with_another_name(tmp_path, monkeypatch):
    # the C2, A2 and M2: their gear hatches open in a clip tagged as the turret's
    objects, legs = ship(leg_z=-6)
    hatch = Obj("Lgear_Hatch_L_03_Geo", -5, 0.1, Obj("Hatch_L_03_pivot", -5, 0, objects[0], "EMPTY"))
    objects += [hatch, hatch.parent]
    turret = "Ship_Turret_Deploy"
    clips = {"landing_gear_extend": ({n: -2 for n in legs}, {n: -6.1 for n in legs}),
             turret: ({}, {hatch.name: -6, hatch.parent.name: -6})}
    listed = [action("landing_gear_extend", "Deploy"),
              {"name": turret, "fragments": [{"fragment": "turret_arms", "frag_tags": ["Deploy"]}]}]
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, listed)
    assert set(landed["objects"]) == {hatch.name, hatch.parent.name}
    assert run(tmp_path, monkeypatch, "weapons_out", objects, clips, listed)["objects"] == {}


def test_a_vtol_clip_under_a_weapon_name_stays_out_of_the_weapons_pose(tmp_path, monkeypatch):
    # the C2's "Weapon_Retract" moves what "nacelles_deploy" does: its wings swung upright
    objects = [Obj("body", 0, 5), Obj("wing", 0, 1), Obj("pod", 0, 1), Obj("wing_gun", 0, 1)]
    clips = {"weapon_retract": ({"wing": 4, "pod": 4}, {}), "nacelles_deploy": ({}, {"wing": 4, "pod": 4}),
             "turret_deploy": ({}, {"wing_gun": 1})}
    listed = [{"name": n, "fragments": [{"fragment": "x", "frag_tags": []}]} for n in clips]
    out = run(tmp_path, monkeypatch, "weapons_out", objects, clips, listed)
    assert set(out["objects"]) == {"wing_gun"}


def _bay(left_name="nacelles_retract", left=(0, 2.0)):
    hull = Obj("body", 0, 5)
    mounts = [Obj(f"Bomb_Bay_Doors_Attach_{side}", 0, 0, hull, "EMPTY") for side in ("Left", "Right")]
    doors = [Obj("Bomb_Bay_Cap_Geo2", 0, 1, mounts[0]), Obj("Bomb_Bay_Cap_Geo", 0, 1, mounts[1])]
    clips = {"Bomb_Bay_Right_Deploy": ({}, {"Bomb_Bay_Cap_Geo": 2.0}),
             left_name: tuple({"Bomb_Bay_Cap_Geo2": z} if z else {} for z in left)}
    listed = [{"name": n, "fragments": [{"fragment": "BombDoor", "frag_tags": ["Deploy"]}]} for n in clips]
    return [hull, *mounts, *doors, Obj("wing", 0, 1, hull)], clips, listed


def test_both_bomb_doors_open_when_one_has_another_clips_name(tmp_path, monkeypatch):
    # the A2 Hercules: its left door's clip is called "nacelles_retract" in the export
    objects, clips, listed = _bay()
    out = run(tmp_path, monkeypatch, "weapons_out", objects, clips, listed)
    assert {n: o["posed"][2][3] for n, o in out["objects"].items()} == {"Bomb_Bay_Cap_Geo": 2.0, "Bomb_Bay_Cap_Geo2": 2.0}
    assert "Bomb_Bay_Cap_Geo2" not in run(tmp_path, monkeypatch, "weapons_in", objects, clips, listed)["objects"]


def test_raising_the_gear_leaves_the_bomb_doors_shut(tmp_path, monkeypatch):
    # the A2's gear clip has its left bomb door open at the end that lifts the legs
    objects, clips, _ = _bay()
    objects.append(Obj("landing_gear_leg", -6, 1))
    clips = {"landing_gear_extend": ({"Bomb_Bay_Cap_Geo2": 2.0, "landing_gear_leg": -2}, {})}
    up = run(tmp_path, monkeypatch, "gear", objects, clips, [action("landing_gear_extend", "Deploy")])
    assert set(up["objects"]) == {"landing_gear_leg"}


def test_a_clip_made_for_another_turret_is_not_played(tmp_path, monkeypatch):
    # the Starlifter's "turret_main_deploy" has other turrets' part names: both its ends
    # scramble them, and it kept the turret's own clip from playing
    objects = [Obj("body", 0, 5), Obj("turret_left", 0, 1), Obj("turret_right", 0, 1), Obj("arm", 0, 1)]
    clips = {"turret_main_deploy": ({"turret_left": 4.8, "turret_right": -4.8, "arm": 1}, {"turret_left": 5.1, "turret_right": -5.1, "arm": 1}),
             "turret_deploy": ({}, {"arm": -2.5})}
    listed = [{"name": n, "fragments": [{"fragment": "Turret", "frag_tags": ["Deploy"]}]} for n in clips]
    assert set(run(tmp_path, monkeypatch, "weapons_out", objects, clips, listed)["objects"]) == {"arm"}
    assert run(tmp_path, monkeypatch, "weapons_in", objects, clips, listed)["objects"] == {}


def test_only_a_clip_that_matches_the_other_bomb_door_is_borrowed(tmp_path, monkeypatch):
    # one that takes the door somewhere else, or moves other parts with it, is left alone
    objects, clips, listed = _bay(left=(0, 0.4))
    assert set(run(tmp_path, monkeypatch, "weapons_out", objects, clips, listed)["objects"]) == {"Bomb_Bay_Cap_Geo"}
    objects, clips, listed = _bay()
    clips["nacelles_retract"][1]["wing"] = 3.0
    assert set(run(tmp_path, monkeypatch, "weapons_out", objects, clips, listed)["objects"]) == {"Bomb_Bay_Cap_Geo"}


def test_a_door_opens_even_if_its_hinge_doesnt_shut_fully(tmp_path, monkeypatch):
    # the Centaurus's front right gear door
    panel = Obj("geo_landing_gear_door_front_right", -5, 2)
    hinge = Obj("anim_lg_door_hinge", -5, 0.1, panel)
    clips = {"landing_gear_extend": ({hinge.name: -4}, {panel.name: -6, hinge.name: -6})}
    objects = [Obj("body", 0, 5), panel, hinge, Obj("landing_gear_leg", -6, 1)]
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, [action("landing_gear_extend", "Deploy")])
    assert set(landed["objects"]) == {panel.name, hinge.name}


def test_an_items_clip_only_moves_that_item(tmp_path, monkeypatch):
    # the Ironclad: its docking door's clip also swung a ladder door elsewhere on the ship,
    # which then counted as a loose part and was dropped
    hull = Obj("body", 0, 5)
    dock = Obj("mesh_0_docking_door", 0, 0, hull, "EMPTY")
    door, ladder = Obj("geo_dock_door", 1, 1, dock), Obj("anim_hinge_02", 2, 1, hull)
    clip = "item_1__door_close"
    clips = {clip: ({}, {door.name: 0, ladder.name: 12})}
    listed = [{"name": clip, "fragments": [{"fragment": "SCItemDoor", "frag_tags": ["Close"]}],
               "sources": [{"skeleton_path": "Objects/doors/docking_door.cga"}]}]
    closed = run(tmp_path, monkeypatch, "closed", [hull, dock, door, ladder], clips, listed)
    assert set(closed["objects"]) == {door.name}
    clips[clip] = ({}, {ladder.name: 12})
    assert run(tmp_path, monkeypatch, "closed", [hull, dock, door, ladder], clips, listed)["objects"] == {}


def _nose(leg_low=-3.5, pivot=0.448):
    """The F7C-M Mk I's nose gear: two shut doors under one pivot, a leg through their seam."""
    hull = Obj("Nose", 0, 5)
    hull.bound_box = [(-2, -6, -2), (2, 9, 2)]
    zero = Obj("LG_door_front_ZERO", (0, 5.43, -2.1), 0, hull, "EMPTY")
    doors = []
    for side, name in ((-1, "LG_door_front_L"), (1, "LG_door_front_R")):
        door = Obj(name, (side * pivot, 5.43, -2.1), 0, zero)
        xs = sorted((side * (0.002 - pivot), side * (0.525 - pivot)))
        door.bound_box = [(xs[0], -1.22, -0.01), (xs[1], 0.876, 0.123)]
        doors.append(door)
    trim = Obj("dec_door_edge", (0.1, 5, -2.05), 0, doors[1])
    trim.bound_box = [(0, 0, 0), (0.1, 0.1, 0.01)]
    leg = Obj("landing_gear_front", (0, 6.5, -2), 0, hull)
    leg.bound_box = [(-0.3, -0.8, leg_low + 2), (0.3, 1.3, 0.3)]
    return [hull, zero, *doors, trim, leg]


def test_nose_doors_without_a_clip_swing_open_around_the_leg(tmp_path, monkeypatch):
    clips = {"landing_gear_deploy": ({}, {"flap": 1})}
    listed = [action("landing_gear_deploy", "Deploy")]
    landed = run(tmp_path, monkeypatch, "landed", [*_nose(), Obj("flap", 0, 0.1)], clips, listed)
    assert sorted(landed["doors_swung"]) == ["LG_door_front_L", "LG_door_front_R"]
    assert {"LG_door_front_L", "LG_door_front_R", "dec_door_edge"} <= set(landed["objects"])
    for name, side in (("LG_door_front_L", -1), ("LG_door_front_R", 1)):
        m = landed["objects"][name]["posed"]
        assert [row[3] for row in m[:3]] == pytest.approx([side * 0.448, 5.43, -2.1])     # on its hinge
        inner = -side * 0.446      # the edge at the seam ends up straight below the hinge
        assert [row[0] * inner + row[3] for row in m[:3]] == pytest.approx([side * 0.448, 5.43, -2.546])


@pytest.mark.parametrize("nose", [{"leg_low": -2.0}, {"pivot": 0.1}])
def test_doors_stay_shut_when_the_parts_leave_doubt(tmp_path, monkeypatch, nose):
    # no leg standing through them, or no hinge at their outer edges
    clips = {"landing_gear_deploy": ({}, {"flap": 1})}
    listed = [action("landing_gear_deploy", "Deploy")]
    landed = run(tmp_path, monkeypatch, "landed", [*_nose(**nose), Obj("flap", 0, 0.1)], clips, listed)
    assert "doors_swung" not in landed and "LG_door_front_L" not in landed["objects"]


def _with_bones(tmp_path, listed, bones):
    for i, (clip, names) in enumerate(zip(listed, bones)):
        clip["sidecar"] = f"c{i}.json"
        (tmp_path / clip["sidecar"]).write_text(json.dumps({"bones": {n: {} for n in names}}))
    return listed


def _pod_ship():
    """The older Constellations: the legs hang under engines that the gear action also moves."""
    hull = Obj("body", 0, 9)
    pod = Obj("nacelle", 0, 1, hull)
    legs = [Obj(f"landing_gear_leg_{i}", -6, 1, pod) for i in range(3)]
    names = [leg.name for leg in legs]
    clips = {"nacelle_deploy": ({"nacelle": 0.4, "fin": 1} | {n: -5.6 for n in names}, {}),
             "landing_gear_deploy": ({n: -2 for n in names}, {})}
    return [hull, pod, *legs, Obj("fin", 0, 1, hull)], names, clips


def test_legs_fold_with_the_engines_they_hang_under(tmp_path, monkeypatch):
    objects, legs, clips = _pod_ship()
    listed = _with_bones(tmp_path, [action(n, "Deploy", "Retract") for n in clips], [["0x1"], ["0x2", "0x3"]])
    up = run(tmp_path, monkeypatch, "gear", objects, clips, listed)
    assert {n: up["objects"][n]["posed"][2][3] for n in (*legs, "nacelle")} == {n: -2 for n in legs} | {"nacelle": 0.4}
    assert [(c["name"].split(":")[-1], c.get("layered")) for c in up["clips"]] == [("nacelle_deploy", None), ("landing_gear_deploy", True)]


def test_the_other_half_of_a_gear_clip_is_not_vtol(tmp_path, monkeypatch):
    # it swung the older Taurus's engines, and the legs under them, a second time for flight
    objects = [Obj("body", 0, 9), Obj("nacelle", 0, 1)]
    clips = {"nacelle_bottom_deploy": ({"nacelle": 2}, {}), "nacelle_bottom_retract": ({}, {"nacelle": 2})}
    other = {"name": "nacelle_bottom_retract", "fragments": [{"fragment": "Unused", "frag_tags": []}]}
    listed = [action("nacelle_bottom_deploy", "Deploy"), other]
    assert run(tmp_path, monkeypatch, "flight", objects, clips, listed)["objects"] == {}
    # without a gear action for its twin it is an ordinary thruster clip
    assert set(run(tmp_path, monkeypatch, "flight", objects, clips, [other])["objects"]) == {"nacelle"}


@pytest.mark.parametrize("bones", [[["0x1", "0x2"], ["0x2"]], [[], ["0x2"]], [["0x1"], []]])
def test_clips_that_share_a_bone_or_dont_say_are_not_laid_on_top(tmp_path, monkeypatch, bones):
    objects, legs, clips = _pod_ship()
    listed = _with_bones(tmp_path, [action(n, "Deploy") for n in clips], bones)
    up = run(tmp_path, monkeypatch, "gear", objects, clips, listed)
    assert [c["name"] for c in up["clips"]] == ["fragment:0:nacelle_deploy"]


def test_a_clip_outside_the_gear_action_is_not_laid_on_top(tmp_path, monkeypatch):
    objects, legs, clips = _pod_ship()
    listed = [action("nacelle_deploy", "Deploy"),
              {"name": "landing_gear_deploy", "fragments": [{"fragment": "Other", "frag_tags": ["Deploy"]}]}]
    up = run(tmp_path, monkeypatch, "gear", objects, clips, _with_bones(tmp_path, listed, [["0x1"], ["0x2"]]))
    assert [c["name"] for c in up["clips"]] == ["fragment:0:nacelle_deploy"]


def _use(name, fragment, *tags):
    return {"name": name, "fragments": [{"fragment": fragment, "frag_tags": [t]} for t in tags] or [{"fragment": fragment, "frag_tags": []}]}


def test_vtol_plays_the_clip_of_the_games_vtol_action(tmp_path, monkeypatch):
    # the older Constellations open their lift fans in "turbines_deploy"
    objects = [Obj("body", 0, 9), Obj("fan_cover", 0, 1), Obj("foot", 0, 1)]
    clips = {"ship_turbines_deploy": ({}, {"fan_cover": 1}), "leg_deploy": ({}, {"foot": 1}), "nacelle_deploy": ({}, {"body": 1})}
    vtol = lambda *listed: set(run(tmp_path, monkeypatch, "vtol", objects, clips, list(listed))["objects"])  # noqa: E731
    assert vtol(_use("ship_turbines_deploy", "VTOL")) == {"fan_cover"}
    # not a clip the action doesn't name, nor the legs it moves on the MPUV
    assert vtol(_use("ship_turbines_deploy", "Fans")) == set()
    assert vtol(_use("leg_deploy", "VTOL")) == set()
    # a ship whose clip has the name for it is posed as before
    assert vtol(_use("nacelle_deploy", "VTOL"), _use("ship_turbines_deploy", "VTOL")) == {"body"}


@pytest.mark.parametrize("fragment, clip, tag, ends", [
    ("TurretDoorTop", "top_turret_deploy", "Open", ({"turret_door": 2}, {})),
    ("TurretDoors_Bot", "ship_turret_doors_bot_close", "Close", ({}, {"turret_door": 2}))])
def test_the_doors_over_a_turret_are_shut(tmp_path, monkeypatch, fragment, clip, tag, ends):
    # the Constellations are exported with them open
    objects = [Obj("body", 0, 9), Obj("turret_door", 0, 1)]
    closed = run(tmp_path, monkeypatch, "closed", objects, {clip: ends}, [_use(clip, fragment, tag)])
    assert closed["objects"]["turret_door"]["posed"][2][3] == 2 and closed["turret_doors"] == ["turret_door"]
    # a turret that comes out by a clip like that has no doors to shut
    assert run(tmp_path, monkeypatch, "closed", objects, {clip: ends}, [_use(clip, "Turret", "Deploy")])["objects"] == {}


def test_engines_that_carry_the_legs_go_where_the_ship_lands(tmp_path, monkeypatch):
    # the Constellations slide their lower engines forward to land; the export has them back
    hull = Obj("body", 0, 9)
    pod, wing = Obj("nacelle", 0, 1, hull), Obj("wing", 0, 1, hull)
    legs = [Obj(f"landing_gear_leg_{i}", -6, 1, Obj(f"hardpoint_landing_gear_{i}", 0, 0, pod, "EMPTY")) for i in range(3)]
    fan = Obj("fan_cover", 1, 0.5, pod)
    objects = [hull, pod, wing, fan, *legs, *(leg.parent for leg in legs)]
    riding = {o.name: o.rest for o in (pod, fan, *legs, *(leg.parent for leg in legs))}
    down = {n: z + 4 for n, z in riding.items()} | {leg.name: -2.2 for leg in legs}     # legs stretched a bit more
    clips = {"landing_gear_deploy": ({leg.name: -2 for leg in legs}, down | {"wing": 3})}
    landed = run(tmp_path, monkeypatch, "landed", objects, clips, [action("landing_gear_deploy", "Deploy")])
    # the engine with all that is on it, legs as exported; not the wing, which carries none
    assert {n: o["posed"][2][3] for n, o in landed["objects"].items()} == {n: z + 4 for n, z in riding.items()}
    assert landed["clips"][0]["carriers"] == ["nacelle"] and not landed.get("gear_down")
    # a door with a leg's hinge on it isn't one (the Gladius)
    pod.name = "belly_door"
    clips["landing_gear_deploy"] = ({}, {"belly_door": 4, "fan_cover": 5})
    assert run(tmp_path, monkeypatch, "landed", objects, clips, [action("landing_gear_deploy", "Deploy")])["objects"] == {}
    pod.name = "nacelle"
    # one that stays put, or that carries no legs, changes nothing
    clips["landing_gear_deploy"] = (clips["landing_gear_deploy"][0], {"wing": 3, "nacelle": 0.02})
    assert run(tmp_path, monkeypatch, "landed", objects, clips, [action("landing_gear_deploy", "Deploy")])["objects"] == {}


# ---------- wings, by the game's records ----------

def _record(clips, landed, gear_moves=(), sequence=None):
    """A ship's record: {clip: variable}, the end each variable has when landed, and how the
    landing gear gets there: straight away (gear_moves: its states that set the clip), or by
    a sequence that presses the wings' own switch (sequence: the states that play it)."""
    names = list(clips)
    other = {v: 1 - e for v, e in landed.items()}

    def state(mark, ends, **more):
        return {"_Type_": "SInteractionState", "_Pointer_": mark, "EnterEventDispatchers": [
            {"_Type_": "AnimationSetVariable", "variable": f"_PointsTo_:{v}", "value": float(e)} for v, e in ends.items()], **more}

    def turn(switch, to):
        return {"_Type_": "SInteractionStateTransition", "Interaction": f"_PointsTo_:{switch}", "NextState": f"_PointsTo_:{to}"}

    gear = {k: state(f"gear_{k}", (landed if k.startswith("deploy") else other) if k in gear_moves else {}) for k in
            ("deploying", "deployed", "retracting", "retracted")}
    for k in sequence or ():
        gear[k]["EnterStatePlaySequence"] = "_PointsTo_:" + ("seq_in" if k.startswith("deploy") else "seq_out")
    return {"_RecordValue_": {"Components": [
        {"variables": [{"_Pointer_": v, "_Type_": "AnimationFloatVariable", "range": {"maximum": 1.0}} for v in landed],
         "animations": [{"_Type_": "AnimationMovement", "variable": f"_PointsTo_:{clips[n]}", "animationName": n} for n in names]},
        {"SharedInteractions": [{"_Type_": "SSharedInteractionParams", "_Pointer_": "in", "Name": "TuckIn"},
                                {"_Type_": "SSharedInteractionParams", "_Pointer_": "out", "Name": "SpreadOut"}]},
        {"tasks": [{"_Pointer_": "task_in", "interaction": "TuckIn"}, {"_Pointer_": "task_out", "interaction": "SpreadOut"}]},
        {"StateTypes": [
            {"_Type_": "SInteractionStateType", "StateTypeName": "Anything", "States": [
                # on its way in, then in: only the last one counts
                state("going_in", {}, StateAutoChange={"NextState": "_PointsTo_:is_in"}, Interactions=[turn("out", "is_out")]),
                state("is_in", landed, Interactions=[turn("out", "is_out")]),
                state("is_out", other, Interactions=[turn("in", "going_in")])]},
            {"_Type_": "SInteractionStateType", "StateTypeName": "Gear", "States": list(gear.values()), "StateModifiers": [
                {"_Type_": "LandingGearStateModifier", **{k: f"_PointsTo_:gear_{k}" for k in gear}}]}]},
        {"sequences": [{"_Pointer_": f"seq_{k}", "taskEntries": [{"task": f"_PointsTo_:task_{k}"}]} for k in ("in", "out")]}]}}


EVERY = ("deploying", "deployed", "retracting", "retracted")


def test_the_gear_state_tells_the_landed_end():
    from scsandbox import wingends
    # the Zeus: the wings' own record sets the clip with the gear
    assert wingends.clip_ends(_record({"wings_deploy": "v"}, {"v": 1}, gear_moves=EVERY)) == {
        "wings_deploy": {"landed": 1, "with_gear": True}}
    # the Scorpius: the gear plays a sequence both ways
    assert wingends.clip_ends(_record({"wings_deploy": "v"}, {"v": 0}, sequence=EVERY)) == {
        "wings_deploy": {"landed": 0, "with_gear": True}}
    # the Reliant: two clips, and only landing moves the wings by itself
    assert wingends.clip_ends(_record({"x_wings_deploy": "a", "x_wings_retract": "b"}, {"a": 1, "b": 0}, sequence=["deploying"])) == {
        "x_wings_deploy": {"landed": 1, "with_gear": False}, "x_wings_retract": {"landed": 0, "with_gear": False}}


def test_records_that_say_nothing_about_the_wings():
    from scsandbox import wingends
    assert wingends.clip_ends(_record({"wings_deploy": "v"}, {"v": 1})) == {}         # not tied to the gear
    assert wingends.clip_ends(_record({"vent_deploy": "v"}, {"v": 1}, gear_moves=EVERY)) == {}
    assert wingends.clip_ends({}) == {}


def _clip(name, *skeletons):
    return {"name": name, "sources": [{"skeleton_path": s} for s in skeletons]}


def test_wings_that_are_items_have_their_own_records():
    from scsandbox import wingends
    wing = _record({"wings_deploy": "v"}, {"v": 1}, gear_moves=EVERY)
    wing["_RecordValue_"]["Components"].append({"Geometry": {"path": "Objects/Ship/Wing_Left.cga"}})
    other = _record({"wings_deploy": "v"}, {"v": 0}, gear_moves=EVERY)
    other["_RecordValue_"]["Components"].append({"Geometry": {"path": "Objects/Drone/Drone.cga"}})
    clips = [_clip("wings_deploy", "Objects/Ship/Wing_Left.cga", "Objects/Ship/Wing_Right.cga"), _clip("landing_gear_deploy")]
    ends = wingends.for_clips(clips, {}, lambda: [other, wing])
    assert ends == {"wings_deploy": {"landed": "snap_last", "flight": "snap_first", "with_gear": True}}
    # two that disagree about the same clip: its name decides
    other["_RecordValue_"]["Components"][-1]["Geometry"]["path"] = "Objects/Ship/Wing_Right.cga"
    assert wingends.for_clips(clips, {}, lambda: [other, wing]) == {}
    # the items aren't read when the ship has no wing clip, or its own record has them all
    assert wingends.for_clips(clips[1:], {}, lambda: pytest.fail("no wings")) == {}
    ship = _record({"wings_deploy": "v"}, {"v": 0}, sequence=EVERY)
    assert wingends.for_clips(clips, ship, lambda: pytest.fail("known"))["wings_deploy"]["landed"] == "snap_first"


def test_a_missing_or_odd_record_never_stops_a_pose(tmp_path, monkeypatch):
    from scsandbox import wingends
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps({"root_entity": {"animations": [_clip("wings_deploy")]}}))
    said = []
    monkeypatch.setattr(wingends.loadout, "_read", lambda inst, rel: None)
    wingends.save(None, {"record_path": "gone.json"}, scene, said.append)
    odd = _record({"wings_deploy": "v"}, {"v": 1}, gear_moves=EVERY)
    odd["_RecordValue_"]["Components"][3]["StateTypes"][0]["States"] = 5
    monkeypatch.setattr(wingends.loadout, "_read", lambda inst, rel: odd)
    wingends.save(None, {"record_path": "odd.json"}, scene, said.append)
    assert len(said) == 2 and not (tmp_path / wingends.FILE).exists()
    # and once it's worked out, it isn't again
    monkeypatch.setattr(wingends.loadout, "_read", lambda inst, rel: _record({"wings_deploy": "v"}, {"v": 1}, gear_moves=EVERY))
    wingends.save(None, {"record_path": "ship.json"}, scene, said.append)
    monkeypatch.setattr(wingends.loadout, "_read", lambda inst, rel: pytest.fail("read twice"))
    wingends.save(None, {"record_path": "ship.json"}, scene, said.append)
    assert json.loads((tmp_path / wingends.FILE).read_text())["clips"]["wings_deploy"]["landed"] == "snap_last"
    assert len(said) == 2


@pytest.mark.parametrize("with_gear", [True, False])
def test_the_record_wins_over_the_wing_clips_name(tmp_path, monkeypatch, with_gear):
    # the Zeus: "wings_deploy" ends upright, landed, where its name says spread for flight
    objects, legs = ship(leg_z=-6)
    objects.append(Obj("wing_tip", 1, 1))
    clips = {"landing_gear_deploy": ({n: -2 for n in legs}, {}), "ship_wings_deploy": ({"wing_tip": 3}, {})}
    listed = [action("landing_gear_deploy", "Deploy"),
              {"name": "ship_wings_deploy", "fragments": [{"fragment": "Wings", "frag_tags": ["Deploy"]}]}]
    ends = {"ship_wings_deploy": {"landed": "snap_last", "flight": "snap_first", "with_gear": with_gear}}
    poses = {k: run(tmp_path, monkeypatch, k, objects, clips, listed, ends)["objects"] for k in ("landed", "flight", "gear")}
    assert poses["landed"] == {}
    assert poses["flight"]["wing_tip"]["posed"][2][3] == 3
    assert set(legs) <= set(poses["gear"]) and ("wing_tip" in poses["gear"]) == with_gear
    # without the record, by name as before
    assert set(run(tmp_path, monkeypatch, "landed", objects, clips, listed)["objects"]) == {"wing_tip"}
    assert "wing_tip" not in run(tmp_path, monkeypatch, "gear", objects, clips, listed)["objects"]
