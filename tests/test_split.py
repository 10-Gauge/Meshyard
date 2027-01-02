import dataclasses
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from trimesh.visual.material import PBRMaterial

from scsandbox import bambu, cutfaces, printprep, split

QUIET = lambda *_: None  # noqa: E731


def _colored(mesh, rgb, name):
    lin = [((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    mesh.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(name=name, baseColorFactor=[*lin, 1.0]))
    return mesh


def _barrel(at, length=3.0, r=0.12):
    c = trimesh.creation.cylinder(radius=r, height=length, sections=16)   # along z, the ship's length
    c.apply_translation(at)
    return c


def make_turret_ship(path):
    """A 20 m ship, Y-up with its nose along +z: a hull with wings, a top turret with two
    thin barrels, a wing gun and a seat turret console that is no turret at all."""
    s = trimesh.Scene()
    s.add_geometry(_colored(trimesh.creation.box([4, 3, 20]), (200, 30, 30), "red"), node_name="body")
    s.add_geometry(_colored(trimesh.creation.box([14, 0.6, 5]), (40, 40, 200), "blue"), node_name="wings", parent_node_name="body")

    def mount(name, item, meshes):
        s.graph.update(frame_to=name, frame_from="body")
        s.graph.update(frame_to=item, frame_from=name)
        for i, m in enumerate(meshes):
            s.add_geometry(m, node_name=f"{item}_{i}", parent_node_name=item)
    dome = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=32,
                                     transform=trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    dome.apply_translation([0, 1.9, 2])
    mount("hardpoint_turret_top", "TEST_Turret_Remote", [_colored(dome, (30, 160, 30), "green")]
          + [_colored(_barrel([x, 2.1, 4.0]), (20, 20, 20), "gunmetal") for x in (-0.4, 0.4)])
    body = trimesh.creation.box([0.9, 0.9, 1.6])
    body.apply_translation([5, -0.7, 0])
    mount("hardpoint_weapon_right", "Mount_Gimbal_S3", [_colored(body, (30, 160, 30), "green"),
                                                        _colored(_barrel([5, -0.7, 2.0]), (20, 20, 20), "gunmetal")])
    console = trimesh.creation.box([0.5, 0.5, 0.5])
    console.apply_translation([0, 1.6, -5])
    mount("hardpoint_seat_turret_console", "TEST_Turret_Seat", [_colored(console, (200, 30, 30), "red")])
    s.export(str(path))
    return path


def make_neck_ship(path):
    """The same hull with a turret that turns on a narrow neck, its dome and barrels well over
    the deck, and a gun under each wing on a lug too thin for a pin."""
    s = trimesh.Scene()
    s.add_geometry(_colored(trimesh.creation.box([4, 3, 20]), (200, 30, 30), "red"), node_name="body")
    s.add_geometry(_colored(trimesh.creation.box([14, 0.6, 5]), (200, 30, 30), "red"), node_name="wings", parent_node_name="body")
    up = trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])

    def upright(r, h, at):
        m = trimesh.creation.cylinder(radius=r, height=h, sections=32, transform=up)
        m.apply_translation(at)
        return m

    def mount(name, item, meshes, joint=None):
        s.graph.update(frame_to=name, frame_from="body")
        s.graph.update(frame_to=item, frame_from=name)
        if joint is not None:
            s.graph.update(frame_to="turret_yaw", frame_from=item, matrix=joint)
            item, move = "turret_yaw", np.linalg.inv(joint)
        for i, m in enumerate(meshes):
            if joint is not None:
                m.apply_transform(move)
            s.add_geometry(_colored(m, (30, 160, 30), "green"), node_name=f"{name}_{i}", parent_node_name=item)
    joint = up.copy()
    joint[:3, 3] = [0, 1.5, 2]
    mount("hardpoint_turret_top", "TEST_Turret_Remote",
          [upright(0.5, 0.7, [0, 1.75, 2]), upright(1.3, 1.0, [0, 2.6, 2]), _barrel([-0.6, 2.6, 4.2]), _barrel([0.6, 2.6, 4.2])], joint)
    for x, side in ((5, "right"), (-5, "left")):
        body = trimesh.creation.box([0.8, 0.8, 1.6])
        body.apply_translation([x, -1.2, 0])
        mount(f"hardpoint_weapon_{side}", f"Mount_Gimbal_S3_{side}", [upright(0.14, 0.6, [x, -0.55, 0]), body, _barrel([x, -1.2, 2.0])])
    s.export(str(path))
    return path


@pytest.fixture(scope="module")
def ship(tmp_path_factory):
    return make_turret_ship(tmp_path_factory.mktemp("ship") / "ship.glb")


def _cut(plan, g, parts):
    """The pieces, unpainted, the way prepare() makes them."""
    todo = split.shapes(plan, g)
    meshes = []
    for shape in todo:
        split.go_past_the_cut(shape)
        meshes.append(shape.grid.to_mesh(True, parts, QUIET, shape))
    return split.cut_pieces(plan, todo, meshes)


def _planned(path, turn=np.eye(3), **kw):
    """(parts, grid, plan) of a model file at 150 mm."""
    o = _opts(**{"voxel_mm": 0.5, "pieces": "turrets", "format": "stl", **kw})
    parts = printprep.load_parts(path, [])
    printprep._orient_and_scale(parts, 150)
    split.take_engines(parts, o)
    g = printprep.voxelize(parts, o, 0.0, QUIET)
    return parts, g, split.plan_items(g, parts, o, turn, QUIET)


def _opts(**kw):
    base = dict(size_mm=150, voxel_mm=0.75, max_faces=400_000, printer="", bed_w_mm=256, bed_d_mm=256, bed_h_mm=256)
    return printprep.PrintOptions(**{**base, **kw})


@pytest.mark.parametrize("mount,item,kind", [
    ("hardpoint_turret_top", "RSI_Constellation_SCItem_Turret_Top", "turret"),
    ("hardpoint_turret_pdc_01", "AEGS_Idris_Turret_PDC_SCItem", "pdc"),
    ("hardpoint_camera_turret_upper", "aegs_idris_remote_camera_turret_upper", ""),
    ("hardpoint_tractor_turret", "drak_cutlass_remote_turret", "tool"),
    ("hardpoint_weapon_right", "Mount_Gimbal_S4_Wolf", "gun"),
    ("hardpoint_missile_rack_left", "MRCK_S02_Krig_Triple", "rack"),
    ("hardpoint_landing_gear_rear", "krig_l21_wolf_landing_gear_rear.cga", "gear"),
    ("hardpoint_seat_turret", "AEGS_Hammerhead_SCItem_SeatAccess_Turret_Top", ""),
    ("hardpoint_weapons_locker", "Weapon_Rack_Krig_Wolf", ""),
    ("hardpoint_weapon_rack", "Weapon_Rack_KRIG_S65_Stingray", ""),
    ("hardpoint_controller_weapon", "Controller_Weapon", ""),
    ("hardpoint_thruster_main", "KRIG_Thruster_Main", ""),
])
def test_item_kinds(mount, item, kind):
    assert split.item_kind(mount, item) == kind


@pytest.mark.parametrize("type_,subtype,item,kind", [
    ("TurretBase", "MannedTurret", "rsi_constellation_gs_scitem_turret_upper", "turret"),
    ("Turret", "BallTurret", "anvl_hornet_f7a_ball_turret", "turret"),
    ("Turret", "GunTurret", "mount_gimbal_s3", "gun"),
    ("Turret", "NoseMounted", "behr_pc2_dual_s3", "gun"),
    ("Turret", "BallTurret", "anvl_fixed_mount_hornet_ball_s4", "gun"),
    ("Turret", "PDCTurret", "turret_pdc_behr_a", "pdc"),
    ("Turret", "Utility", "aegs_reclaimer_scitem_remote_salvage_turret_left", "tool"),
    ("WeaponGun", "Gun", "klwe_massdriver_s10", "gun"),
    ("SeatAccess", "UNDEFINED", "aegs_hammerhead_seataccess_turret", ""),
])
def test_kinds_from_the_games_item_types(type_, subtype, item, kind):
    assert split.game_kind(type_, subtype, item) == kind


def _kinds(ship, records):
    items = split.items_of(printprep.load_parts(ship, [], records)).values()
    return {i["label"]: i["kind"] for i in items}


def test_the_ships_records_beat_the_names(ship):
    # a camera that is called a turret stays put, and a PDC isn't a turret
    assert _kinds(ship, {"hardpoint_turret_top": {"test_turret_remote": ""}}) == {"Gun right": "gun"}
    assert _kinds(ship, {"hardpoint_turret_top": {"test_turret_remote": "pdc"}}) == {"PDC top": "pdc", "Gun right": "gun"}


def test_only_turrets_come_off_in_turret_mode_and_never_a_pdc(ship):
    items = [{"id": k, "kind": k} for k in split.KIND_LABELS]
    off = lambda mode: {i["id"] for i in items if split.choice(i, _opts(pieces=mode)) == "separate"}  # noqa: E731
    assert off("one") == set() and off("turrets") == {"turret"} and off("guns") == {"turret", "gun"}
    assert "pdc" not in off("kit")
    assert split.choice(items[2], _opts(pieces="one", item_choices={"pdc": "separate"})) == "separate"


def test_items_are_found_with_all_their_parts(ship):
    items = split.items_of(printprep.load_parts(ship, []))
    assert {(i["label"], i["kind"], len(i["parts"])) for i in items.values()} == \
        {("Turret top", "turret", 3), ("Gun right", "gun", 2)}


def test_turrets_print_on_the_plate_and_keep_their_paint(ship, tmp_path):
    rep = printprep.prepare(ship, tmp_path / "t", _opts(pieces="guns", paint_colors=4, stand="peg"), log=QUIET)
    assert rep["watertight"] and rep["pieces"] == 3 and not rep["kept_on"]
    assert sum(p == "Stand" for p in rep["plates"]) == 1          # one stand, for the hull
    hull = trimesh.load(next(f for f in rep["files"] if "Hull" in f), force="mesh")
    whole = printprep.prepare(ship, tmp_path / "w", _opts(format="stl"), log=QUIET)
    # the hull is as tall as the ship without its turret
    assert hull.extents[2] < trimesh.load(whole["files"][0]).extents[2] - 3
    xml = zipfile.ZipFile(next(f for f in rep["files"] if "Items" in f)).read("3D/3dmodel.model").decode()
    turret = xml[xml.index("Turret top"):]
    turret = turret[:turret.index("</object>")]
    used = {rep["colors"][int(i)] for i in re.findall(r'p1="(\d+)"', turret)}
    greens = [c for c in used if int(c[3:5], 16) > int(c[1:3], 16) + 50]
    darks = [c for c in used if max(int(c[i:i + 2], 16) for i in (1, 3, 5)) < 60]
    assert greens and darks                                       # its dome and its barrels


@pytest.fixture(scope="module")
def on_necks(tmp_path_factory):
    """(parts, grid, plan, pieces) of the ship whose turret and guns sit on narrow necks."""
    parts, g, plan = _planned(make_neck_ship(tmp_path_factory.mktemp("neck") / "s.glb"), pieces="guns")
    return parts, g, plan, _cut(plan, g, parts)


def _overlap(item, hull, axis, up=0.0, turn=0.0, at=(0, 0, 0)) -> float:
    m = item.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(turn), axis, at))
    m.apply_translation(np.asarray(axis) * up)
    return (split._solid(m.vertices, m.faces) ^ split._solid(hull.vertices, hull.faces)).volume()


def test_a_turret_comes_off_flat_at_its_neck(on_necks):
    _, _, plan, pieces = on_necks
    j = next(j for j in plan.joints if j.item["kind"] == "turret")
    turret, hull = pieces[plan.joints.index(j)].mesh, pieces[-1].mesh
    deck, dome, neck = 1.5 * 7.5, 2.1 * 7.5, 0.5 * 7.5
    assert j.axis @ [0, 0, 1] > 0.999 and deck < j.offset < dome + 0.1
    assert turret.is_watertight and hull.is_watertight and len(hull.split()) == 1
    # it stands on a flat foot, and pins on where the game says it turns
    foot = np.abs((turret.vertices[turret.faces] @ j.axis - j.offset)).max(axis=1) < 1e-3
    assert turret.area_faces[foot].sum() > 40 and turret.vertices[:, 2].min() > j.offset - 1e-3
    joint = np.unique([m.metadata["joint"][:3, 3] for _, m in j.item["parts"]], axis=0)
    assert j.turns and np.linalg.norm(np.cross(j.pin.at - joint, j.axis)) < 1e-6
    # between the deck and the dome only the neck is left on the hull
    v = hull.vertices - j.pin.at
    near = np.linalg.norm(v[:, :2], axis=1) < 14
    assert np.linalg.norm(v[near & (hull.vertices[:, 2] > deck + 1)][:, :2], axis=1).max() < neck + 0.8


def test_a_turret_lifts_out_and_can_point_another_way(on_necks):
    _, _, plan, pieces = on_necks
    for j, piece in zip(plan.joints, pieces):
        assert all(_overlap(piece.mesh, pieces[-1].mesh, j.axis, up=u) < 0.1 for u in (0.02, 0.2, 1, 3, 6))
    j = next(j for j in plan.joints if j.turns)
    turret = pieces[plan.joints.index(j)].mesh
    assert all(_overlap(turret, pieces[-1].mesh, j.axis, up=0.02, turn=a, at=j.pin.at) < 0.1 for a in range(30, 360, 30))


PINS = (*split.PIN_RADII, split.FILAMENT_R)


def _pin(r, lean=0.0, depth=9.0, way=1):
    """A pin across the plane z = 0 with its item on top, and what's up when the hull prints:
    that much (degrees) off the hole's own direction."""
    a, R = math.radians(lean), r + (split.PIN_GAP if r > split.FILAMENT_R else split.FILAMENT_GAP)
    axis, up = np.array([0, 0, 1.0]), way * np.array([math.sin(a), 0, math.cos(a)])
    stands, leans = math.cos(a) > split.STANDS, math.cos(a) < split.UPRIGHT
    return split.Pin(np.zeros(3), axis, r, depth, depth, ridges=(None, split._ridge(axis, up, np.eye(3))),
                     cones=(R - split.CONE_TIP, 0.0 if not stands else R if leans else R - split.CONE_TIP),
                     lean=up if stands and leans else None), up


@pytest.mark.parametrize("kw,play", [({"nozzle_mm": 0.2}, 0.30), ({}, 0.30), ({"nozzle_mm": 0.6}, 0.33), ({"nozzle_mm": 0.8}, 0.36),
                                     ({"material": "resin"}, 0.15)])
def test_a_hole_is_wider_than_its_pin_by_what_the_nozzle_needs(kw, play):
    assert abs(split.pin_play(_opts(**kw)) - play) < 1e-9
    for r in PINS:
        pin, _ = _pin(r)
        hole = pin.hole(play).slice(-3.0).bounds()              # (its low and high x and y), under the ridges
        width = split.make_pin(pin.thick(play), pin.length(play)).extents[1] if pin.printed else 1.75
        assert abs((hole[3] - hole[1] - width) / 2 - play) < 0.01
        if pin.printed:                     # and a new pin fits what was printed with thicker ones
            assert abs(hole[3] - hole[1] - 2 * (r + 0.15)) < 0.01


@pytest.mark.parametrize("lean", [0, 8, 15, 25, 38, 45, 70, 90])
def test_a_pin_fits_into_its_hole_all_the_way(lean):
    for r in PINS:
        pin, _ = _pin(r, lean, min(9.0, max(4.5, 3 * r)))
        thick, length = pin.thick(0.3), pin.length(0.3)
        assert length >= pin.down
        if pin.printed:
            rod = split.make_pin(thick, length)
            rod.apply_translation([0, 0, -0.8 * thick])
            rod.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        else:
            rod = trimesh.creation.cylinder(thick, length)
        # it isn't stuck: it can move a little along the hole, but not much
        hole, rod = pin.hole(0.3), split._solid(rod.vertices, rod.faces)
        free = [(rod.translate((0, 0, z)) - hole).volume() < 1e-4 for z in np.arange(-3, 3.05, 0.1)]
        assert 0.7 <= 0.1 * sum(free) < 1.5


def _held_up(pin, way: int, up, layer: float) -> float:
    """How much of a pin hole's roof (sq mm) the slicer puts support under, on the item's side
    of the cut (1) or the hull's (-1): spots over 0.2 mm wide that stick out further over the
    layer below than a 30 degree slope does."""
    from manifold3d import JoinType, Manifold
    F = split._frame(pin.axis)
    side = Manifold.cube((80, 80, 40), True).translate((0, 0, 20 * way)).transform(np.hstack([F, pin.at[:, None]]))
    turn = np.hstack([split._frame(np.asarray(up, float)).T, np.zeros((3, 1))])
    hole, side = pin.hole(0.3, up=way > 0, down=way < 0).transform(turn), side.transform(turn)
    far = layer / math.tan(math.radians(30))
    z = np.arange(hole.bounding_box()[2] - 0.63 * layer, hole.bounding_box()[5] + layer, layer)
    return max(((hole.slice(a).offset(-far, JoinType.Round, 2.0, 32) - hole.slice(b)) ^ side.slice(b))
               .offset(-0.1, JoinType.Round, 2.0, 32).area() for a, b in zip(z, z[1:]))


@pytest.mark.parametrize("lean", [0, 8, 12, 20, 30, 38, 42, 45, 55, 75, 90])
def test_no_pin_hole_gets_support_inside(lean):
    for r in PINS:
        for way in (1, -1):             # the hull may print the other way up
            pin, up = _pin(r, lean, way=way)
            for layer in (0.12, 0.2, 0.28):
                assert _held_up(pin, -1, up, layer) == 0
            if lean in (0, 90) and way < 0 and pin.printed:     # the end of a plain hole gets some, or all of its roof
                plain = dataclasses.replace(pin, ridges=(None, None), cones=(0.0, 0.0))
                assert _held_up(plain, -1, up, 0.2) > 0.5


@pytest.mark.parametrize("pose", split.POSES)
def test_no_pin_hole_of_a_ship_gets_support_inside(tmp_path, pose):
    _, _, plan = _planned(make_neck_ship(tmp_path / "s.glb"), pieces="guns", print_pose=pose)
    assert len(plan.joints) == 3
    for j in plan.joints:
        assert _held_up(j.pin, -1, split.pose_rotation(pose)[2], 0.2) == 0
        assert _held_up(j.pin, 1, -j.down, 0.2) == 0


def test_the_pin_list_says_how_thick_the_pins_are(on_necks):
    _, _, plan, _ = on_necks
    pins = split.pin_pieces(plan)
    size = 2 * next(j.pin for j in plan.joints if j.pin.printed).thick(0.3)
    assert len(pins) == 2 and all(abs(p.mesh.extents[1] - size) < 0.01 and p.name.startswith(f"Pin {size:.1f} x ") for p in pins)
    assert split.pin_list(plan)[0] == f"1 printed {size:.1f} mm pin(s)"
    assert split.pin_list(plan)[1].startswith("2 small gun(s) with a peg of their own")


@pytest.mark.parametrize("nozzle", [0.2, 0.4, 0.6, 0.8])
def test_a_ring_around_a_pin_hole_is_thick_enough_for_the_nozzle(nozzle):
    o = _opts(nozzle_mm=nozzle)
    pin, _ = _pin(split.FILAMENT_R, 90)
    _, _, distance = split._post(pin, -9, 0, split.pin_wall(o))
    for x, y in pin.hole(split.pin_play(o), up=False).slice(-3.0).to_polygons()[0]:
        assert distance(x, y, -3.0) < -max(0.4, 1.1 * nozzle)


def test_a_gun_too_thin_for_a_pin_has_a_peg_of_its_own(on_necks):
    _, _, plan, pieces = on_necks
    for j, piece in zip(plan.joints, pieces):
        if j.item["kind"] != "gun":
            continue
        pin, hull = j.pin, pieces[-1].mesh
        assert pin.peg and not pin.printed and piece.mesh.is_watertight and len(piece.mesh.split()) == 1
        # it sticks out of the gun by its length, thinner than its hole, and lies down when it prints
        under = j.offset - (piece.mesh.vertices @ j.axis).min()
        assert abs(under - pin.length(0.3)) < 0.01 and under >= 1.5 and abs(j.axis @ j.down) < 0.01
        v = piece.mesh.vertices - pin.at
        low = v[v @ j.axis < -0.1]
        assert abs(np.linalg.norm(np.cross(low, j.axis), axis=1).max() - pin.r) < 0.02 and pin.r >= 0.5
        assert _overlap(piece.mesh, hull, j.axis) < 0.05 and hull.is_watertight


def make_pod_ship(path, sunk=False, uneven=False, guns=False, panel=0.0, fixed_arm=False, arm_size=(2, 1, 2)):
    """A hull with an engine on an arm on each side, its nozzle a mount of its own, a wing that
    carries a small thruster, and an engine in the tail that reaches across the middle.
    fixed_arm: the arms are part of the hull."""
    s = trimesh.Scene()
    s.add_geometry(_colored(trimesh.creation.box([4, 3, 20]), (200, 30, 30), "red"), node_name="body")
    for x, side in ((1, "left"), (-1, "right")):
        s.graph.update(frame_to=f"Thruster_Main_Base_{side}", frame_from="body")
        arm, pod = trimesh.creation.box(arm_size), trimesh.creation.box([2, 2, 6])
        arm.apply_translation([(1.1 if sunk else 2.8) * x, 0, -5])
        pod.apply_translation([(1.15 if sunk else 4.5) * x, 0, -5])
        nozzle = trimesh.creation.cylinder(radius=0.7, height=1)
        nozzle.apply_translation([(1.15 if sunk else 4.5) * x, 0, -8.4])
        small = trimesh.creation.box([0.5, 0.5, 0.8])
        small.apply_translation([6 * x, 0.3, 3])
        wing = trimesh.creation.box([5, 0.5, 4])
        wing.apply_translation([4 * x, 0, 3])
        for name, m, parent in ((f"arm_{side}", arm, "body" if fixed_arm else f"Thruster_Main_Base_{side}"), (f"pod_{side}", pod, f"Thruster_Main_Base_{side}"),
                                (f"hardpoint_thruster_main_{side}", nozzle, f"pod_{side}"), (f"wing_{side}", wing, "body"),
                                (f"hardpoint_thruster_aux_{side}", small, f"wing_{side}")):
            s.add_geometry(_colored(m, (30, 160, 30), "green"), node_name=name, parent_node_name=parent)
    if panel:                   # one this thick on the inner side of each engine, beside its arm
        for x, side in ((1, "left"), (-1, "right")):
            plate = trimesh.creation.box([panel + 0.2, 1.2, 1.4])
            plate.apply_translation([(3.6 - panel / 2) * x, 0, -7.1])
            s.add_geometry(_colored(plate, (30, 160, 30), "green"), node_name=f"panel_{side}", parent_node_name=f"pod_{side}")
    if guns:                    # one on top of each engine
        for x, side in ((1, "left"), (-1, "right")):
            s.graph.update(frame_to=f"hardpoint_weapon_{side}", frame_from=f"pod_{side}")
            s.graph.update(frame_to=f"Mount_Gimbal_S3_{side}", frame_from=f"hardpoint_weapon_{side}")
            foot, gun = trimesh.creation.box([0.5, 0.6, 0.6]), trimesh.creation.box([0.6, 0.6, 2.5])
            foot.apply_translation([4.5 * x, 1.2, -5])
            gun.apply_translation([4.5 * x, 1.7, -4.5])
            for n, m in enumerate((foot, gun)):
                s.add_geometry(_colored(m, (20, 20, 20), "gunmetal"), node_name=f"gun_{side}_{n}", parent_node_name=f"Mount_Gimbal_S3_{side}")
    if uneven:                  # more hull around the foot of one arm
        block = trimesh.creation.box([0.7, 1.2, 2.4])
        block.apply_translation([2.2, 0, -5])
        s.add_geometry(_colored(block, (200, 30, 30), "red"), node_name="block", parent_node_name="body")
    tail = trimesh.creation.box([3.5, 2, 4])
    tail.apply_translation([0, 0, -10])
    s.add_geometry(_colored(tail, (30, 160, 30), "green"), node_name="hardpoint_engine_middle", parent_node_name="body")
    s.export(str(path))
    return path


def test_large_engines_come_off_with_their_housings(tmp_path):
    ship = make_pod_ship(tmp_path / "s.glb")
    parts = printprep.load_parts(ship, [])
    engines = split.items_of(parts, "engine")
    assert set(engines) == {"Thruster_Main_Base_left", "Thruster_Main_Base_right"}
    assert all(len(e["parts"]) == 3 for e in engines.values()) and not split.items_of(parts)
    assert {i["kind"] for i in split.list_items(parts)} == {"engine"}
    split.take_engines(parts, _opts())
    assert not split.items_of(parts)                    # only when asked for
    rep = printprep.prepare(ship, tmp_path / "e", _opts(engines=True, format="stl"), log=QUIET)
    assert rep["watertight"] and rep["pieces"] == 3 and not rep["kept_on"]


def test_an_engine_gets_two_pins_and_slides_out(tmp_path):
    parts, g, plan = _planned(make_pod_ship(tmp_path / "s.glb"), engines=True, pieces="one")
    pieces = _cut(plan, g, parts)
    assert len(plan.joints) == 2 and len(plan.pins) == 4 and np.allclose(plan.joints[0].axis, -plan.joints[1].axis)
    for j, piece in zip(plan.joints, pieces):
        a, b = j.pins
        assert np.linalg.norm(a.at - b.at) >= 4 * a.r and abs((a.at - b.at) @ j.axis) < 1e-6
        assert all(_overlap(piece.mesh, pieces[-1].mesh, j.axis, up=u) < 0.1 for u in (0.02, 1, 4))


def test_a_panel_on_an_engine_stays_on_it(tmp_path):
    """It sticks out past the flat cut, toward the hull but nowhere near it."""
    parts, g, plan = _planned(make_pod_ship(tmp_path / "s.glb", panel=0.2, fixed_arm=True), engines=True, pieces="one")
    pieces = _cut(plan, g, parts)
    assert len(plan.joints) == 2 and all(p.mesh.is_watertight and len(p.mesh.split()) == 1 for p in pieces)
    for j, piece in zip(plan.joints, pieces):
        panel = next(m for n, m in parts if n.startswith("panel") and n.endswith(j.item["label"].split()[-1]))
        c = panel.bounds.mean(axis=0)
        flat = c - j.axis * (c @ j.axis)
        v = piece.mesh.vertices
        out = v[(v @ j.axis < j.offset - 0.8) & (np.linalg.norm(v - np.outer(v @ j.axis, j.axis) - flat, axis=1) < 5)]
        assert len(out) and abs((out @ j.axis).min() - (panel.vertices @ j.axis).min()) < g.pitch
        assert abs(j.axis @ j.down + 1) > 0.1           # its cut face isn't flat, so it prints on another side
        assert _overlap(piece.mesh, pieces[-1].mesh, j.axis) < 0.1


@pytest.mark.parametrize("uneven,pitch", [(False, 0.5), (False, 0.37), (True, 0.5), (True, 0.37)])
def test_both_engines_are_cut_off_in_the_same_place(tmp_path, uneven, pitch):
    """Mirrored to the last digit, also when there is more hull around one of them."""
    parts, g, plan = _planned(make_pod_ship(tmp_path / "s.glb", uneven=uneven, panel=0.2), engines=True, pieces="one", voxel_mm=pitch)
    a, b = plan.joints
    assert {j.item["label"] for j in plan.joints} == {"Engine main left", "Engine main right"}
    over = np.array([1, -1, 1])
    middle = sum(m.bounds[:, 1].sum() for n, m in parts if n.startswith("pod_")) / 4
    assert np.allclose(a.axis * over, b.axis) and np.allclose(a.down * over, b.down) and len(a.pins) == len(b.pins)
    assert abs((a.offset - 2 * middle * a.axis[1]) - b.offset) < 1e-6
    for p, q in zip(a.pins, b.pins):
        assert np.allclose(p.at * over + [0, 2 * middle, 0], q.at) and (p.r, p.up, p.down, p.cones) == (q.r, q.up, q.down, q.cones)


def test_an_engine_stays_on_when_the_other_cannot_come_off(tmp_path):
    """A spot has to do for both sides, so one that is built in keeps its twin on the hull."""
    path = make_pod_ship(tmp_path / "s.glb")
    s = trimesh.load(path)
    block = trimesh.creation.box([3.6, 2.6, 6.5])
    block.apply_translation([3.7, 0, -5])
    s.add_geometry(_colored(block, (200, 30, 30), "red"), node_name="cowl", parent_node_name="body")
    s.export(str(path))
    _, _, plan = _planned(path, engines=True, pieces="one")
    assert not plan.joints and len(plan.kept) == 2


def test_a_gun_comes_off_the_engine_it_sits_on(tmp_path):
    ship = make_pod_ship(tmp_path / "s.glb", guns=True)
    parts, g, plan = _planned(ship, engines=True, pieces="guns")
    pieces = _cut(plan, g, parts)
    assert [j.item["kind"] for j in plan.joints].count("gun") == 2 and len(plan.joints) == 4 and len(pieces) == 5
    assert all(p.mesh.is_watertight and len(p.mesh.split()) == 1 for p in pieces)
    of = {id(j): p.mesh for j, p in zip(plan.joints, pieces)}
    for j in plan.joints:
        assert (j.host is not None) == (j.item["kind"] == "gun")
        if j.host is None:
            continue
        engine = of[id(j.host)]
        assert all(_overlap(of[id(j)], engine, j.axis, up=u) < 0.1 for u in (0.02, 1, 4))
        # its pin hole is in the engine, not in the hull
        dot = trimesh.creation.icosphere(radius=0.3)
        dot.apply_translation(j.pin.at - j.axis * 3)
        assert _overlap(dot, engine, split._frame(j.axis)[:, 0]) < 1e-6
        assert _overlap(dot, engine, split._frame(j.axis)[:, 0], up=3.0) > 0.09
    # left on, it goes with the engine
    _, _, plan = _planned(ship, engines=True, pieces="one")
    assert len(plan.joints) == 2 and all(len(j.item["parts"]) == 5 for j in plan.joints)


def test_an_engine_sunk_into_the_hull_or_too_big_for_the_plate_stays(tmp_path):
    _, _, plan = _planned(make_pod_ship(tmp_path / "s.glb", sunk=True), engines=True, pieces="one")
    assert not plan.joints and len(plan.kept) == 2
    ship = make_pod_ship(tmp_path / "t.glb")
    _, _, plan = _planned(ship, engines=True, pieces="one", fit_printer=True, bed_w_mm=50, bed_d_mm=50)
    assert not plan.joints and all("plate" in why for _, why in plan.kept)


def test_a_neck_too_thin_for_a_pin_gets_thicker_around_it(tmp_path, monkeypatch):
    monkeypatch.setattr(split, "PEG_RADII", ())
    parts, g, plan = _planned(make_neck_ship(tmp_path / "s.glb"), pieces="guns")
    pieces = _cut(plan, g, parts)
    guns = [j for j in plan.joints if j.item["kind"] == "gun"]
    assert len(guns) == 2 and abs(guns[0].offset - guns[1].offset) < 0.5
    for j in guns:                  # between the wing and the gun, not through the gun
        assert j.axis @ [0, 0, -1] > 0.999 and j.pin.boss and 0.3 * 7.5 < j.offset < 0.8 * 7.5
        v = pieces[-1].mesh.vertices - j.pin.at
        far = np.linalg.norm(v[:, :2], axis=1)
        post = far[(far < 4) & (np.abs(v[:, 2] - 1.5) < 1)]
        assert post.max() > split.FILAMENT_R + 0.6 and post.min() > split.FILAMENT_R        # a wall all around the hole


def test_a_peg_goes_where_the_hull_is_deep_enough():
    """A thin wing's edge under one half of a neck: mirrored, the peg finds the same spot."""
    from types import SimpleNamespace
    step, z = 0.4, np.array([0, 0, 1.0])
    lines = [(np.arange(30) - 14.5) * step] * 3
    view = SimpleNamespace(F=np.eye(3), lines=lines)
    item = np.zeros((30, 30, 30), bool)
    item[13:17, 13:17, 15:] = True
    room = np.zeros((30, 30))
    room[13:17, 13:17] = 0.4
    room[14:16, 14:16] = 0.8
    at = []
    for half in (slice(None, 17), slice(13, None)):
        solid = item.copy()
        solid[:, half, :15] = True
        solid[:, :, 14] = True
        pin = split._seat_pin(room, item, solid, 15, step, view, z, 0.0, None, None, 1.6, (None, None), (None, None), 0.5, (0.6,), False, ())
        assert pin and pin.peg and pin.down >= 1.6
        at.append(pin.at[1])
    assert at[0] == pytest.approx(-at[1])


def test_the_hull_keeps_its_own_paint_under_a_turret(on_necks):
    parts, g, plan, _ = on_necks
    todo = split.shapes(plan, g)
    meshes = [s.grid.to_mesh(True, parts, QUIET, s) for s in todo]
    meshes, paints, colors = printprep.paint_meshes([(m, s.takes) for m, s in zip(meshes, todo)], parts, 4, QUIET)
    greens = [n for n, c in enumerate(colors, start=1) if int(c[3:5], 16) > int(c[1:3], 16) + 50]
    hull, turret = meshes[0], meshes[1 + next(i for i, j in enumerate(plan.joints) if j.turns)]
    at = hull.triangles_center - next(j for j in plan.joints if j.turns).pin.at
    deck = (np.linalg.norm(at[:, :2], axis=1) > 5) & (np.linalg.norm(at[:, :2], axis=1) < 12) & (hull.face_normals[:, 2] > 0.9)
    assert deck.any() and not np.isin(paints[0][deck], greens).any()
    assert np.isin(paints[meshes.index(turret)], greens).mean() > 0.9


def test_items_can_be_kept_or_left_out(ship, tmp_path):
    o = _opts(pieces="guns", format="stl", item_choices={"hardpoint_turret_top": "remove", "hardpoint_weapon_right": "keep"})
    rep = printprep.prepare(ship, tmp_path / "k", o, log=QUIET)
    assert rep["plates"] == ["Hull"] and rep["pins"] == []
    hull = trimesh.load(rep["files"][0])
    assert hull.is_watertight and len(hull.split()) == 1
    assert hull.extents[2] < 28                                   # no turret on top (29.3 with it)


@pytest.mark.parametrize("pose", split.POSES)
def test_hull_is_cut_to_fit_the_printer(ship, tmp_path, pose):
    o = _opts(size_mm=300, voxel_mm=1.5, fit_printer=True, print_pose=pose, bed_w_mm=180, bed_d_mm=180, bed_h_mm=180, format="stl")
    rep = printprep.prepare(ship, tmp_path / "f", o, log=QUIET)
    assert rep["watertight"] and not rep["too_big"]
    hulls = [trimesh.load(f) for f in rep["files"] if "Hull" in f]
    assert 2 <= rep["pieces"] <= 4
    for m in hulls:
        assert (m.extents <= 180).all() and abs(m.bounds[0][2]) < 1e-3
    assert rep["pins"]
    whole = printprep.prepare(ship, tmp_path / "w", _opts(size_mm=300, voxel_mm=1.5, format="stl"), log=QUIET)
    # nothing lost but the pin holes
    lost = 1 - sum(m.volume for m in hulls) / trimesh.load(whole["files"][0]).volume
    assert 0 < lost < 0.03


def test_standing_and_lying_cuts_are_even(ship, tmp_path):
    parts = printprep.load_parts(ship, [])
    o = _opts(size_mm=300, voxel_mm=1.5, fit_printer=True, bed_w_mm=230, bed_d_mm=230, bed_h_mm=180)
    printprep._orient_and_scale(parts, 300)
    g = printprep.voxelize(parts, o, 0.0, QUIET)
    cuts = split.plan_cuts(g, o, np.eye(3), [], 0.0, QUIET)
    assert len(cuts.slabs) == 2 and all(not s.wide and not s.high for s in cuts.slabs)
    a, b = (s.hi - s.lo for s in cuts.slabs)
    assert abs(a - b) < 20
    split.plan_pins(g, cuts, [], split.pin_wall(o))
    y = sorted(p.at[1] for p in cuts.pins)
    assert len(y) % 2 == 0                                         # pairs, mirrored about the centerline
    assert all(abs(a + b) < 2 for a, b in zip(y, reversed(y)))


def test_plates_do_not_overlap_the_prime_tower(ship, tmp_path):
    turret = trimesh.creation.box([60, 40, 10])
    pieces = [split.Piece(f"T{i}", "item", turret.copy(), None, np.eye(3)) for i in range(20)]
    plates = split.lay_out(pieces, (256, 256, 256), 65.0, QUIET)
    assert sum(len(p["items"]) for p in plates) == 20
    for p in plates:
        boxes = [m.bounds[:, :2] for _, m in p["items"]] + [np.array(p["tower"]) + np.array([[-32.5] * 2, [32.5] * 2])]
        for i, a in enumerate(boxes):
            assert np.abs(a).max() <= 123 + 1e-6
            for b in boxes[:i]:
                assert (a[0] >= b[1] - 1e-6).any() or (b[0] >= a[1] - 1e-6).any()


def _profiles(root: Path) -> Path:
    """A tiny Bambu Studio profile folder."""
    def put(kind, name, **kw):
        p = root / "BBL" / kind / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"name": name, "type": kind, **kw}))
    (root / "BBL").mkdir(parents=True)
    (root / "BBL.json").write_text('{"version": "02.09.00.11"}')
    put("machine", "base", printable_height="250", nozzle_diameter=["0.4"])
    put("machine", "Test P1 0.4 nozzle", inherits="base", printable_area=["0x0", "180x0", "180x180", "0x180"],
        default_print_profile="0.20mm Test", default_filament_profile=["PLA Test"])
    put("process", "0.20mm Test", layer_height="0.2")
    put("filament", "PLA Test", filament_type=["PLA"], filament_id="GFA00", filament_flow_ratio=["0.98"])
    return root / "BBL"


def test_bambu_project_holds_every_plate_painted(ship, tmp_path, monkeypatch):
    monkeypatch.setenv("MESHYARD_BAMBU_PROFILES", str(_profiles(tmp_path / "profiles")))
    o = _opts(size_mm=300, voxel_mm=1.5, pieces="guns", fit_printer=True, paint_colors=4, stand="peg", printer="Test P1",
              bed_w_mm=180, bed_d_mm=180, bed_h_mm=180)
    rep = printprep.prepare(ship, tmp_path / "p", o, log=QUIET)
    assert len(rep["files"]) == 1 and rep["project"] == "Test P1"
    z = zipfile.ZipFile(rep["files"][0])
    config = z.read("Metadata/model_settings.config").decode()
    assert re.findall(r'plater_name" value="([^"]*)"', config) == rep["plates"]
    settings = json.loads(z.read("Metadata/project_settings.config"))
    assert settings["filament_colour"] == [c.upper() for c in rep["colors"]]
    assert settings["layer_height"] == "0.2" and settings["printer_settings_id"] == "Test P1 0.4 nozzle"
    assert len(settings["filament_flow_ratio"]) == len(rep["colors"])
    # Bambu Studio only keeps a setting that differs from its own profile when it's listed
    assert settings["enable_support"] == "1" and "enable_support" in settings["different_settings_to_system"][0].split(";")
    # narrow lines of paint need the Arachne wall generator, and Bambu's own profiles have the classic one
    assert settings["wall_generator"] == "arachne" and "wall_generator" in settings["different_settings_to_system"][0].split(";")
    # only the pins do without, or the short ones get it all around and marks where they have to fit
    objects = re.findall(r'<object id="\d+">\s*<metadata key="name" value="([^"]*)"/>(.*?)<part ', config, re.S)
    assert any(name.startswith("Pin ") for name, _ in objects) and any(name.startswith("Hull") for name, _ in objects)
    assert all(('key="enable_support" value="0"' in own) == name.startswith("Pin ") for name, own in objects)
    n = len(rep["plates"])
    assert len(settings["wipe_tower_x"]) == n
    root = z.read("3D/3dmodel.model").decode()
    # every object of a plate lies on that plate
    at = {int(i): np.array([float(v) for v in t.split()[9:11]])
          for i, t in re.findall(r'<item objectid="(\d+)" transform="([^"]*)"', root)}
    for k, plate in enumerate(re.findall(r"<plate>.*?</plate>", config, re.S)):
        o0 = np.array(bambu.plate_origin(k, n, (180, 180)))
        for i in re.findall(r'object_id" value="(\d+)"', plate):
            assert ((at[int(i)] > o0) & (at[int(i)] < o0 + 180)).all()
    painted = [f for f in z.namelist() if f.startswith("3D/Objects/") and b"paint_color" in z.read(f)]
    assert len(painted) >= 4


def test_paint_codes():
    assert [bambu.paint_code(i) for i in (0, 1, 2, 3, 4, 7)] == ["", "4", "8", "0C", "1C", "4C"]


def test_a_tip_the_cut_leaves_alone_stays_with_its_piece(tmp_path):
    s = trimesh.Scene()
    s.add_geometry(trimesh.creation.box([4, 3, 20]), node_name="body")
    for x in (-5, 5):                                  # pods that reach just past the middle
        pod = trimesh.creation.box([1.5, 1.5, 6])
        pod.apply_translation([x, 0, 2.4])
        arm = trimesh.creation.box([4, 1, 1.5])
        arm.apply_translation([x * 0.6, 0, 4])
        s.add_geometry(pod, node_name=f"pod{x}")
        s.add_geometry(arm, node_name=f"arm{x}")
    s.export(str(tmp_path / "s.glb"))
    o = _opts(size_mm=300, voxel_mm=1.5, fit_printer=True, bed_w_mm=230, bed_d_mm=230, bed_h_mm=180, format="stl")
    parts = printprep.load_parts(tmp_path / "s.glb", [])
    printprep._orient_and_scale(parts, 300)
    g = printprep.voxelize(parts, o, 0.0, QUIET)
    plan = split.Plan(o, np.eye(3))
    split.add_cuts(plan, g, [], 0.0, QUIET)
    assert len(plan.cuts.slabs) == 2 and len(plan.cuts.strays) == 2
    pieces = _cut(plan, g, None)
    assert [p.name for p in pieces] == ["Hull 1 of 2", "Hull 2 of 2"]      # no "part 2"


def make_engine_ship(path, reach=-1, probes=False):
    """A 20 m ship, Y-up with its nose along -z, that ends in two thin engines and has a pod
    under each wing. The pods hang on the rear half and end that far past the middle (-1: 1 m
    before it). Its probes hang on the nose and reach back to 1.5 m before the middle."""
    s = trimesh.Scene()

    def box(size, at, rgb, name):
        m = trimesh.creation.box(size)
        m.apply_translation(at)
        s.add_geometry(_colored(m, rgb, f"{rgb}"), node_name=name, parent_node_name="body" if name != "body" else None)
    red, blue, dark = (200, 30, 30), (40, 40, 200), (20, 20, 20)
    box([4, 3, 16], [0, 0, -2], red, "body")
    box([2, 0.5, 15], [0, -1.5, -2], blue, "belly")
    box([12, 0.6, 3], [0, 0, 3], blue, "wings")
    for x in (-1, 1):
        box([0.8, 0.8, 6], [x * 1.2, 0, 7], dark, f"engine{x}")
        box([1, 1, 4 + reach], [x * 5, -0.5, (4 - reach) / 2], red, f"pod{x}")
        if probes:
            box([3, 0.8, 0.8], [x * 3, 0.5, -9], blue, f"arm{x}")
            box([0.8, 0.8, 8], [x * 4, 0.5, -5.5], blue, f"probe{x}")
    s.export(str(path))
    return path


def _cut_ship(path, pose, high=180):
    """(parts, grid, plan) of a ship 300 mm long that is cut for a printer that high."""
    o = _opts(size_mm=300, voxel_mm=1.0, fit_printer=True, print_pose=pose, bed_w_mm=230, bed_d_mm=230, bed_h_mm=high, format="stl")
    parts = printprep.load_parts(path, [])
    printprep._orient_and_scale(parts, 300)
    g = printprep.voxelize(parts, o, 0.0, QUIET)
    plan = split.Plan(o, np.eye(3))
    split.add_cuts(plan, g, [], 0.0, QUIET)
    return parts, g, plan


def _on(m, n, at) -> np.ndarray:
    """Which triangles lie flat on a plane."""
    return (np.abs(m.triangles @ n - at) < 1e-3).all(axis=1)


@pytest.mark.parametrize("pose,turned", [("nose_up", {0}), ("nose_down", {1}), ("nose_up_45", {0}), ("nose_down_45", {0}), ("flat", set())])
def test_both_halves_stand_on_the_cut(tmp_path, pose, turned):
    parts, g, plan = _cut_ship(make_engine_ship(tmp_path / "s.glb"), pose)
    cuts = plan.cuts
    assert len(cuts.slabs) == 2 and cuts.turned == turned
    plates = split.lay_out(_cut(plan, g, None), (230, 230, 180), 0.0, QUIET)
    assert [p["name"] for p in plates] == ["Hull 1 of 2", "Hull 2 of 2"] and all(p["fits"] for p in plates)
    for piece, m in (i for p in plates for i in p["items"] if pose != "flat"):
        face = piece.mesh.area_faces[_on(piece.mesh, cuts.axes[:, 0], cuts.slabs[0].hi)].sum()
        assert face > (100 if "part" in piece.name else 2000) and abs(m.bounds[0][2]) < 1e-6
        assert m.area_faces[_on(m, np.array([0, 0, 1.0]), 0.0)].sum() > 0.999 * face


def test_a_cut_moves_a_little_to_leave_a_pod_whole(tmp_path):
    for reach, moved in ((0.0, (0, 4)), (0.6, (9, 15)), (4.0, (0, 4))):         # not for a pod that is cut in two anyway
        parts, g, plan = _cut_ship(make_engine_ship(tmp_path / "s.glb", reach), "nose_up")
        assert moved[0] <= abs(plan.cuts.slabs[0].hi) <= moved[1]
        assert len(_cut(plan, g, None)) == (4 if reach > 1 else 2)


@pytest.mark.parametrize("high,reach,probes,name,plate", [
    (180, 1.5, False, "Hull 2 of 2 part ", "Hull 2 of 2"),
    (120, 0, True, "Hull 2 of 3 part ", "Items and pins")])         # the middle piece stands on its other end
def test_what_a_cut_takes_off_stands_on_its_flat_side(tmp_path, high, reach, probes, name, plate):
    parts, g, plan = _cut_ship(make_engine_ship(tmp_path / "s.glb", reach, probes), "nose_up", high)
    pieces = _cut(plan, g, None)
    ends = [p for p in pieces if p.name.startswith(name)]
    assert len(ends) == 2 and len(pieces) == len(plan.cuts.slabs) + 2
    plates = split.lay_out(pieces + split.pin_pieces(plan), (230, 230, high), 0.0, QUIET)
    there = {p.name: m for p, m in next(q for q in plates if q["name"] == plate)["items"]}
    assert any("2 small end" in line for line in split.pin_list(plan, pieces)) == (plate != "Hull 2 of 2")
    for p in ends:
        assert there[p.name].area_faces[_on(there[p.name], np.array([0, 0, 1.0]), 0.0)].sum() > 150


def test_a_loose_part_does_not_end_up_inside_another():
    low, high = trimesh.creation.box([40, 40, 10]), trimesh.creation.box([20, 20, 8])
    high.apply_translation([0, 0, 40])
    aside = trimesh.creation.box([20, 20, 8])
    aside.apply_translation([50, 0, 40])
    pieces = [split.Piece(f"Hull part {i}", "hull", m, None, np.eye(3), group=1) for i, m in enumerate((low, high, aside))]
    plates = split.lay_out(pieces, (256, 256, 256), 0.0, QUIET)
    assert [[p.name for p, _ in plate["items"]] for plate in plates] == [["Hull part 0", "Hull part 2"], ["Hull part 1"]]
    assert all(abs(m.bounds[0][2]) < 1e-9 for plate in plates for _, m in plate["items"])


def test_the_paint_goes_on_over_the_edge_of_a_cut(tmp_path):
    o = _opts(size_mm=300, voxel_mm=1.0, fit_printer=True, print_pose="nose_up", bed_w_mm=230, bed_d_mm=230, bed_h_mm=180, paint_colors=3)
    seen = []
    keep, split.lay_out = split.lay_out, lambda *a, **k: seen.append(keep(*a, **k)) or seen[-1]
    try:
        rep = printprep.prepare(make_engine_ship(tmp_path / "s.glb"), tmp_path / "o", o, log=QUIET)
    finally:
        split.lay_out = keep
    assert rep["watertight"]
    for piece, m in (i for p in seen[0][:2] for i in p["items"]):
        down = _on(m, np.array([0, 0, 1.0]), 0.0)
        used = np.bincount(piece.paint[down], weights=m.area_faces[down])
        assert (used > 20).sum() == 2                       # the hull's red, and blue along the belly
        side, edge = m.face_adjacency, m.face_adjacency_edges
        rim = down[side].sum(axis=1) == 1
        long = np.linalg.norm(m.vertices[edge[rim, 0]] - m.vertices[edge[rim, 1]], axis=1)
        same = piece.paint[side[rim, 0]] == piece.paint[side[rim, 1]]
        assert long[same].sum() > 0.98 * long.sum()


def test_a_cut_face_takes_the_color_around_it():
    m = trimesh.creation.box([20, 20, 40]).subdivide().subdivide().subdivide()
    paint = np.where(m.triangles_center[:, 2] > 5, 2, 3)
    paint[0] = 1
    solid, mid = split.model_solid(m)
    hole = split._bore([6, 0, 10], np.array([1.0, 0, 0]), 2.0, 5.0, None, 0.0, None, 0.0)
    low, high = [split._back(s, mid, paint) for s in (solid - hole).split_by_plane([0, 0, 1.0], 0.0)][::-1]
    for (mesh, colors), around in ((low, 3), (high, 3)):
        assert set(colors[_on(mesh, np.array([0, 0, 1.0]), 0.0)]) == {around}
    hole = np.linalg.norm(high[0].triangles_center[:, 1:] - [0, 10], axis=1) < 2.01
    assert set(high[1][hole & (high[0].triangles_center[:, 0] < 9.9)]) == {2}


def _with_rim(outline):
    """A slab of that outline, painted 2 on the right and 1 on the left, before and after its
    foot gets a rim: (mesh, its foot, mesh, paint)."""
    from manifold3d import Manifold
    out = Manifold.extrude(outline, 5).to_mesh64()
    m = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts, np.int64), process=False)
    foot, paint = _on(m, np.array([0, 0, 1.0]), 0.0), np.where(m.triangles_center[:, 0] > 5, 2, 1)
    paint[foot] = 0
    return m, foot, *cutfaces.rim(m, paint, np.array([0, 0, 1.0]), 0.0)


@pytest.mark.parametrize("seed", range(16))
def test_a_cut_face_of_any_outline_gets_its_rim(seed):
    from manifold3d import CrossSection
    rng, outline = np.random.default_rng(seed), CrossSection()
    for k in range(60):
        one = CrossSection.square(rng.uniform(1, 9, 2).tolist(), True) if k % 3 else CrossSection.circle(rng.uniform(0.5, 4), 40)
        one = one.rotate(rng.uniform(0, 360)).translate(rng.uniform(-20, 20, 2).tolist())
        outline = outline + one if rng.random() < 0.75 else outline - one
    m, foot, new, paint = _with_rim(outline)
    down = _on(new, np.array([0, 0, 1.0]), 0.0)
    assert new.is_watertight and abs(new.volume - m.volume) < 1e-3 and set(paint[down]) == {0, 1, 2}
    assert abs(new.area_faces[down].sum() - m.area_faces[foot].sum()) < 1e-3


@pytest.mark.parametrize("out", [1e-7, 1e-5, 1e-3])
def test_a_sliver_beside_a_cut_face_does_not_make_it_touch_itself(out):
    """A painted triangle next to the foot, as thin as can be: its long edge is taken."""
    v = np.array([[0, 0, 0], [4.5, 0, 0], [5, -out, 0], [5.5, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [5, 5, 0],
                  [0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]])
    foot = [[(i + 1) % 7, i, 7] for i in range(7)]
    rest = [[1, 2, 3], [0, 1, 8], [1, 3, 8], [3, 9, 8], [3, 4, 9], [4, 5, 9], [5, 10, 9], [5, 6, 10], [6, 11, 10], [6, 0, 11],
            [0, 8, 11], [8, 9, 10], [8, 10, 11]]
    m = trimesh.Trimesh(v, rest + foot, process=False)
    assert m.is_watertight
    new, paint = cutfaces.rim(m, np.array([1] * len(rest) + [0] * 7), np.array([0, 0, 1.0]), 0.0)
    assert new.is_watertight and abs(new.volume - m.volume) < 1e-6 and len(paint) == len(new.faces) and (paint == 1).sum() > len(rest)


def test_the_rim_is_as_wide_as_the_walls():
    from manifold3d import CrossSection
    outline = CrossSection.square([30, 12], True) + CrossSection.circle(9, 40).translate([20, 0]) - CrossSection.circle(2, 24) \
        - CrossSection.square([0.7, 6], True).translate([-12, 0]) + CrossSection.square([8, 0.9]).translate([-22, 1])
    m, foot, new, paint = _with_rim(outline)
    down = _on(new, np.array([0, 0, 1.0]), 0.0)
    around = foot[m.face_adjacency].sum(axis=1) == 1
    a, b = m.vertices[m.face_adjacency_edges[around]].transpose(1, 0, 2)
    p, t = new.triangles_center[down], np.linspace(0, 1, 200)[:, None, None]
    far = np.sqrt(((a + (b - a) * t).reshape(-1, 3)[:, None] - p) ** 2 @ [1, 1, 1]).min(axis=0)
    assert far[paint[down] == 0].min() > 0.75 and far[paint[down] > 0].max() < 1.25


@pytest.mark.parametrize("shape,posts,colors", [("round", 1, 1), ("round", 2, 4), ("rect", 1, 4), ("rect", 2, 1)])
def test_the_stand_of_a_big_print_fits_the_plate(tmp_path, shape, posts, colors):
    parts = printprep.load_parts(make_engine_ship(tmp_path / "s.glb"), [])
    printprep._orient_and_scale(parts, 700)
    o = _opts(size_mm=700, voxel_mm=4.0, fit_printer=True, stand="peg", stand_shape=shape, stand_posts=posts, stand_text="BIG SHIP", paint_colors=colors)
    g = printprep.voxelize(parts, o, 0.0, QUIET)
    for opts, fits in ((o, True), (dataclasses.replace(o, fit_printer=False), False)):
        spec = printprep.plan_stand(g, opts, QUIET)
        assert len(printprep.all_posts(spec)) == posts
        m = printprep.make_stand_mesh(spec, 40, True)
        paint = (m.metadata["stand_parts"] == 2) * 1 + 1 if colors > 1 else None
        plate, = split.lay_out([split.Piece("Stand", "stand", m, paint, np.eye(3))], (256, 256, 256), 65.0 if colors > 1 else 0.0, QUIET)
        assert plate["fits"] == fits


def test_hull_frames_inside_a_turret_leave_with_it(tmp_path):
    src = make_turret_ship(tmp_path / "s.glb")
    s = trimesh.load(src)
    for x, z in ((-0.5, 1.6), (0.5, 1.6), (0.0, 2.6)):     # a ladder standing up inside the dome
        post = trimesh.creation.box([0.15, 1.0, 0.15])
        post.apply_translation([x, 1.8, z])
        s.add_geometry(_colored(post, (200, 30, 30), "red"), node_name=f"frame{x}", parent_node_name="body")
    s.export(str(tmp_path / "s.glb"))
    parts, g, plan = _planned(tmp_path / "s.glb")
    pieces = _cut(plan, g, parts)
    assert [p.kind for p in pieces] == ["item", "hull"] and all(p.mesh.is_watertight for p in pieces)
    j, hull = plan.joints[0], pieces[1].mesh
    middle = pieces[0].mesh.bounds.mean(axis=0)
    v = hull.vertices
    near = np.linalg.norm(np.cross(v - middle, j.axis), axis=1) < 7
    assert near.any() and float((v[near] @ j.axis).max()) - j.offset < 0.3     # a flat seat, no spikes


def test_the_edge_of_a_wall_stays_on_the_hull_when_what_leans_on_it_comes_off():
    """The guns of the Redeemer's rear turret touch the walls beside it: they came off with
    ragged scraps of those walls, and the walls were torn."""
    wall, gun, ledge = np.zeros((3, 60, 40, 60), bool)
    wall[20:, :, 20:] = True
    gun[10:40, 5:35, 10:40] = True
    ledge[30:32, :, 12:20] = True           # a thin one that reaches into the gun
    gun &= ~wall & ~ledge
    solid = wall | gun | ledge
    whole, taken = split._whole_item(gun, solid, np.ones(solid.shape, bool), wall | ledge, 0.2)
    assert not (whole & wall).any()
    assert (taken & ledge)[:, 8:32].sum() > 0.8 * ledge[:, 8:32].sum()


def test_a_hollow_hull_stays_hollow_when_it_comes_in_pieces(ship, tmp_path):
    o = _opts(pieces="turrets", format="stl", hollow_mm=2.0, panel_details=False)
    files = printprep.prepare(ship, tmp_path / "hollow", o, log=QUIET)["files"]
    hull = trimesh.load(next(f for f in files if "Hull" in f), force="mesh")
    out, cavity = sorted(hull.split(only_watertight=False), key=lambda b: -abs(b.volume))
    assert hull.is_watertight and out.volume > 0 > cavity.volume      # the cavity's wall faces inward


def test_a_pin_hole_keeps_a_skin_over_its_end():
    """A plate thinner than the coarse look at it said: the hole gets shorter, on both sides of a pair."""
    from types import SimpleNamespace
    v = np.ones((60, 120, 60), bool)
    v[:, :60, :22], v[:, 60:, :18] = False, False       # the cut is at 15 mm; the plates start at 11 and 9 mm
    g = SimpleNamespace(pitch=0.5, origin=np.array([0, -30.0, 0]), v=v)
    pin = split.Pin(np.array([15, 10.0, 15.2]), np.array([0, 0, 1.0]), 1.5, 6.0, 5.8, cones=(1.4, 1.4))
    best = [0, pin.axis, 15.0, pin, False, None, None]
    split._settle(g, best)
    one = best[3]
    split._settle(g, best, split._Mirror(np.array([0, 1.0, 0]), 0.0))
    assert one.at[2] == 15 and one.up == 6 and abs(one.down - 5.5) <= 0.5
    assert abs(best[3].down - 3.5) <= 0.5 and best[3].cones[1] <= 1.4


@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_an_item_reaches_its_cut_whatever_cell_the_coarse_look_starts_at(start):
    from types import SimpleNamespace
    p = 0.25
    g = SimpleNamespace(pitch=p, origin=np.zeros(3), v=np.ones((20, 20, 40), bool))
    box = (slice(0, 20), slice(0, 20), slice(start, 40))
    mask = np.zeros((20, 20, 40 - start), bool)
    low = start + 2 * int(np.ceil((5.1 / p - 1 - start) / 2))     # the first block of two with its middle over the cut
    mask[4:16, 4:16, low - start:] = True
    split._down_to(g, box, mask, np.zeros_like(mask), np.array([0, 0, 1.0]), 5.1, 2)
    first = np.argmax(mask[10, 10]) + start
    assert 0 <= (first + 0.5) * p - 5.1 < p and mask[10, 10, first - start:].all() and not mask[2, 2].any()


@pytest.mark.parametrize("pitch", [0.5, 0.43])
def test_an_engine_leaves_no_slice_on_the_hull_and_sits_flat_on_it(tmp_path, pitch):
    """Its arm comes off with it, where it meets the hull, and the hull has no rim around the seat."""
    parts, g, plan = _planned(make_pod_ship(tmp_path / "s.glb"), engines=True, pieces="one", voxel_mm=pitch)
    pieces = _cut(plan, g, parts)
    side = max(m.bounds[1][1] for n, m in parts if n.startswith("body"))
    assert len(plan.joints) == 2
    for j, piece in zip(plan.joints, pieces):
        assert 0 <= j.offset - side < 1.5 * g.pitch + 0.3
        assert _overlap(piece.mesh, pieces[-1].mesh, j.axis) < 0.01


def test_two_short_pins_rather_than_one_deep_one(tmp_path):
    """The hull is thin under most of the engine's seat: one pin alone would let it turn."""
    path = make_pod_ship(tmp_path / "s.glb")
    s = trimesh.load(path)
    name = s.graph["body"][1]
    pocket = trimesh.creation.box([3.1, 3, 3.1])
    pocket.apply_translation([0, -0.5, -6.45])              # open at the bottom, its walls 3 mm thick
    s.geometry[name] = _colored(s.geometry[name].difference(pocket), (200, 30, 30), "red")
    s.export(str(path))
    _, _, plan = _planned(path, engines=True, pieces="one")
    assert len(plan.joints) == 2
    for j in plan.joints:
        assert len(j.pins) == 2 and np.linalg.norm(j.pins[0].at - j.pins[1].at) >= 4 * j.pins[0].r
        assert min(p.down for p in j.pins) >= 1.5


def test_an_engine_lies_on_its_flat_side():
    """Round on top, flat below: about the same air under it, but only one side holds on to the plate."""
    x, z = np.meshgrid(np.arange(31) - 15, np.arange(20), indexing="ij")
    t = np.repeat(((x ** 2 + (z - 4) ** 2 < 15.2 ** 2) & (abs(x) < 14))[:, None], 90, axis=1)
    assert np.allclose(split._best_side(t, np.eye(3), flat=False), [0, 0, -1])
    assert np.allclose(split._best_side(t[:, :, ::-1], np.eye(3), flat=False), [0, 0, 1])


def test_a_crevice_under_an_engine_stays_shut_around_both_pins():
    """The hull has a groove 2 mm deep under the seat. It opens up again, but not into a pin's hole."""
    n, p = 60, 0.5
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) * p] * 3, indexing="ij")
    solid = (abs(x - 15) < 13) & (abs(y - 15) < 5) & (z > 3) & (z < 25)
    item, groove = solid & (z > 15), solid & (z > 13) & (z < 15) & (abs(y - 15) < 2.5)
    hull = solid & ~item & ~groove
    near = split._Near(np.zeros(3), p, solid, item & (z < 15.5), item, np.zeros_like(solid), np.full(solid.shape, 1.0),
                       ~solid, hull, hull | item, np.zeros_like(solid))
    up = np.array([0, 0, 1.0])
    a, b = [split.Pin(np.array([c, 15, 15.0]), up, 0.875, 4.5, 4.5) for c in (8.0, 22.0)]
    _, gap, *_ = split._take_off(near, up, 15.0, a, 0.8, True, b)
    assert (gap & groove).sum() > 0.3 * groove.sum()
    for pin in (a, b):
        assert not gap[np.hypot(x - pin.at[0], y - pin.at[1]) < pin.bore(split.FILAMENT_GAP) + 0.5].any()


def test_an_engine_on_a_small_seat_gets_two_thin_pins(tmp_path):
    """No two printed pins fit beside each other there, and round a single one it could turn.
    It isn't cut off deep in the hull for them either."""
    parts, g, plan = _planned(make_pod_ship(tmp_path / "s.glb", arm_size=(2, 1.3, 1.3)), engines=True, pieces="one")
    pieces = _cut(plan, g, parts)
    assert len(plan.joints) == 2
    for j, piece in zip(plan.joints, pieces):
        # as far apart as the 8.8 mm seat allows with half a millimeter of wall on the outside
        assert len(j.pins) == 2 and 5.2 < np.linalg.norm(j.pins[0].at - j.pins[1].at) < 5.8
        assert min(p.down for p in j.pins) >= 3 and j.offset > max(m.bounds[1][1] for n, m in parts if n.startswith("body"))
        assert _overlap(piece.mesh, pieces[-1].mesh, j.axis) < 0.05


def test_an_engine_stands_on_its_cut_face_rather_than_a_round_side():
    """A pod with a short foot: about as good on its round side, but that only touches in a spot."""
    x, y, z = np.meshgrid(np.arange(25) - 12, np.arange(41) - 20, np.arange(27), indexing="ij")
    t = ((x / 11.5) ** 2 + (y / 20) ** 2 + ((z - 15) / 11.5) ** 2 < 1) | (z < 8) & (abs(x) < 3) & (abs(y) < 5)
    assert not np.allclose(split._best_side(t, np.eye(3)), [0, 0, -1])
    assert np.allclose(split._best_side(t, np.eye(3), steady=True), [0, 0, -1])


def test_a_pin_moves_away_from_a_groove_beside_its_hole():
    """On either side of the ship: the two of a pair keep mirrored pins."""
    from types import SimpleNamespace
    v = np.ones((100, 120, 60), bool)
    v[:12, 60:, 33:36] = False                  # a groove 6 mm deep, 1.5 mm above the cut, on the left side only
    g = SimpleNamespace(pitch=0.5, origin=np.array([0, -30.0, 0]), v=v)
    up = np.array([0, 0, 1.0])
    a, b = [split.Pin(np.array([x, 10.0, 15.0]), up, 0.875, 4.5, 4.5) for x in (7.0, 20.0)]
    best = [0, up, 15.0, a, False, None, b]
    flip = split._Mirror(np.array([0, 1.0, 0]), 0.0)
    for first, other in ((best, flip), ([0, up, 15.0, flip.pin(a), False, None, flip.pin(b)], flip)):
        split._settle(g, first, other)
        assert 7.5 < first[3].at[0] < 8.6 and first[6].at[0] == 20 and first[3].up == 4.5
