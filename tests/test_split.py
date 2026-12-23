import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from trimesh.visual.material import PBRMaterial

from scsandbox import bambu, printprep, split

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


@pytest.fixture(scope="module")
def ship(tmp_path_factory):
    return make_turret_ship(tmp_path_factory.mktemp("ship") / "ship.glb")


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
    split.plan_pins(g, cuts, [])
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
    pieces = split.cut_pieces(plan, g, g.to_mesh(True, None, QUIET), None)
    assert [p.name for p in pieces] == ["Hull 1 of 2", "Hull 2 of 2"]      # no "part 2"


def test_hull_frames_inside_a_turret_leave_with_it(tmp_path):
    src = make_turret_ship(tmp_path / "s.glb")
    s = trimesh.load(src)
    for x, z in ((-0.5, 1.6), (0.5, 1.6), (0.0, 2.6)):     # a ladder standing up inside the dome
        post = trimesh.creation.box([0.15, 1.0, 0.15])
        post.apply_translation([x, 1.8, z])
        s.add_geometry(_colored(post, (200, 30, 30), "red"), node_name=f"frame{x}", parent_node_name="body")
    s.export(str(tmp_path / "s.glb"))
    o = _opts(voxel_mm=0.5, pieces="turrets", format="stl")
    parts = printprep.load_parts(tmp_path / "s.glb", [])
    printprep._orient_and_scale(parts, 150)
    g = printprep.voxelize(parts, o, 0.0, QUIET)
    plan = split.plan_items(g, parts, o, np.eye(3), QUIET)
    pieces = split.cut_pieces(plan, g, g.to_mesh(True, None, QUIET), None)
    assert [p.kind for p in pieces] == ["item", "hull"] and all(p.mesh.is_watertight for p in pieces)
    j, hull = plan.joints[0], pieces[1].mesh
    middle = pieces[0].mesh.bounds.mean(axis=0)
    v = hull.vertices
    near = np.linalg.norm(np.cross(v - middle, j.axis), axis=1) < 7
    assert near.any() and float((v[near] @ j.axis).max()) - j.offset < 0.3     # a flat seat, no spikes
