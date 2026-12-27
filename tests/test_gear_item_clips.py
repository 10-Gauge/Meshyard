"""The landing gear clips an export leaves out (gearclips.py), and gear that bends with them."""

import json
import struct
import zlib

import numpy as np
import pytest
import trimesh

from scsandbox import gear, gearclips, models

GEAR = "Objects/Ships/LandingGear/Bird/Bird_Feather_Landing_Gear_Left_SKIN.skin"
BONE = "BONE_feather_a_left"


def _quat48(x, y, z, w):
    """The game's 6 byte rotation: the largest part left out, 15 bits for each other one."""
    q = [x, y, z, w]
    top = max(range(4), key=lambda i: abs(q[i]))
    if q[top] < 0:
        q = [-v for v in q]
    bits = top << 46
    for i, v in enumerate(q[j] for j in range(4) if j != top):
        bits |= round((v + 0.5 ** 0.5) * 23170) << (15 * i)
    return struct.pack("<HHH", bits & 0xFFFF, bits >> 16 & 0xFFFF, bits >> 32)


def _caf(turns, moves):
    """One bone: turns at frames 0 and 9 (a bit for each frame), moves along y at 0 and 9."""
    head = b"#ivo" + bytes(20) + b"#caf" + struct.pack("<HHI", 1, 0, 0) + struct.pack("<I", zlib.crc32(BONE.encode()))
    bits = struct.pack("<HHH", 0, 9, 1 | 1 << 9)
    keys = b"".join(_quat48(*q) for q in turns)
    low, high = moves
    place = struct.pack("<6f", 3.4e38, (high - low) / 65535, 3.4e38, 0.5, low, -0.25) + struct.pack("<HH", 0, 65535)
    a, b, c = 24, 24 + len(bits), 24 + len(bits) + len(keys)
    entry = struct.pack("<HHIIHHII", 2, 0x8202, a, b, 2, 0xC202, a, c)
    return head + entry + bits + keys + place


HALF = 0.5 ** 0.5


def test_read_caf():
    bone = gearclips.read_caf(_caf([(HALF, 0, 0, HALF), (0, 0, 0, 1)], (-2, 3)))[zlib.crc32(BONE.encode())]
    assert np.allclose(bone["rotation"], [(HALF, 0, 0, HALF), (0, 0, 0, 1)], atol=1e-4)
    assert np.allclose(bone["position"], [(0.5, -2, -0.25), (0.5, 3, -0.25)], atol=1e-4)
    assert bone["rotation_time"].tolist() == bone["position_time"].tolist() == [0, 9]


def test_read_caf_says_what_it_cant_read():
    with pytest.raises(ValueError):
        gearclips.read_caf(b"#ivo and nothing else")


def test_clip_paths_follow_their_folder():
    xml = ('<Params><AnimationList><Animation name="#filepath" path="Animations/Bird/"/>'
           '<Animation name="$TracksDatabase" path="Animations/Bird.dba"/>'
           '<Animation name="VTOL_Deploy" path="bird_vtol.caf"/><Animation name="*" path="*/*.caf"/>'
           '</AnimationList></Params>')
    assert gearclips.clip_paths(xml) == {"vtol_deploy": "Animations/Bird/bird_vtol.caf"}


def _rig(tmp_path, sources):
    scene = tmp_path / "scene.json"
    clip = {"name": "animations/ships/bird_vtol_deploy.caf", "sidecar": "animations/c0.json", "frame_count": 5,
            "sources": sources, "fragments": [{"fragment": "VTOL", "animations": [{"name": "bird_vtol_deploy"}]}]}
    (tmp_path / "animations").mkdir()
    (tmp_path / "animations" / "c0.json").write_text(json.dumps({**clip, "bones": {"0x1": {"source": 0}}}))
    scene.write_text(json.dumps({"root_entity": {"animations": [clip]}, "children": [{"geometry_path": "Data/" + GEAR}]}))
    return scene


def test_the_missing_half_of_a_clip_is_added(tmp_path, monkeypatch):
    # the Prowler: its feathers' clips are loose files, and the database they should be in
    # isn't in the game, so the export had only the engines' half of the VTOL clip
    game = {"Data/" + GEAR.replace("_SKIN.skin", "_CHR.chrparams"):
            b'<Params><AnimationList><Animation name="#filepath" path="Animations/Bird"/>'
            b'<Animation name="bird_vtol_deploy" path="feather_vtol.caf"/>'
            b'<Animation name="landing_gear_extend" path="feather_extend.caf"/></AnimationList></Params>',
            "Data/Animations/Bird/Feather_VTOL.caf": _caf([(HALF, 0, 0, HALF), (0, 0, 0, 1)], (-2, 3))}

    def run(_settings, _command, _install, out, regex):
        for path, data in game.items():
            if gearclips.re.search(regex, path):
                file = tmp_path / "work" / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)

    monkeypatch.setattr(gearclips.tools, "run", run)
    (tmp_path / "work").mkdir()
    scene = _rig(tmp_path, [{"skeleton_path": "Objects/Ships/bird.cga"}])
    assert gearclips.add_missing(None, {}, scene, tmp_path / "work", log=lambda *_: None) == 1
    clip = json.loads((tmp_path / "animations" / "c0.json").read_text())
    bone = clip["bones"][f"0x{zlib.crc32(BONE.encode()):X}"]
    assert bone["source"] == 1 and "0x1" in clip["bones"] and clip["frame_count"] == 9
    assert np.allclose(bone["rotation"][0], (HALF, HALF, 0, 0), atol=1e-4)      # w, x, y, z
    assert np.allclose(bone["position"][1], (0.5, 0.25, 3), atol=1e-4)          # z up
    # and only once: the gear has clips now
    assert gearclips.without_clips(json.loads(scene.read_text())) == []


def test_gear_that_has_its_clips_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(gearclips.tools, "run", lambda *a, **k: pytest.fail("nothing is missing"))
    scene = _rig(tmp_path, [{"skeleton_path": GEAR.replace("_SKIN.skin", "_CHR.chr")}])
    assert gearclips.add_missing(None, {}, scene, tmp_path, log=lambda *_: None) == 0


def test_gear_in_view_bends_with_its_bones(tmp_path):
    # one mesh over two bones; the ship's own pose moves the whole feather and turns one bone
    sc = trimesh.Scene()
    box = trimesh.creation.box((1, 1, 1))
    move = trimesh.transformations.translation_matrix
    sc.add_geometry(box, node_name="Body", geom_name="body")
    spots = {"Wing_L": [-4, 0, 0], "Wing_R": [4, 0, 0], "Nose": [0, 0, -6], "Tail": [0, 1, 6], "Fin": [0, 2, 5]}
    for name, p in spots.items():
        sc.graph.update(frame_to=name, frame_from="Body", matrix=move(p))
    sc.graph.update(frame_to="hardpoint_landing_gear_feather", frame_from="Body", matrix=move([3, 0, 0]))
    blade = trimesh.util.concatenate([box.copy(), box.copy().apply_translation([0, 0, 4])])
    sc.add_geometry(blade, node_name="Bird_Feather_Landing_Gear", geom_name="blade", parent_node_name="hardpoint_landing_gear_feather")
    for name, z in (("Bone_Root", 0), ("Bone_Tip", 4)):
        sc.graph.update(frame_to=name, frame_from="Bird_Feather_Landing_Gear", matrix=move([0, 0, z]))
    glb = tmp_path / "ship.glb"
    sc.export(glb)
    doc, bin_, version = models._read_glb(glb)
    at = {nd.get("name"): i for i, nd in enumerate(doc["nodes"])}
    node = doc["nodes"][at["Bird_Feather_Landing_Gear"]]
    prim = doc["meshes"][node["mesh"]]["primitives"][0]
    z = models._accessor(doc, bin_, prim["attributes"]["POSITION"])[:, 2]
    joints = np.zeros((len(z), 4), "u1")
    joints[z > 2, 0] = 1
    weights = np.tile(np.array([1, 0, 0, 0], "<f4"), (len(z), 1))
    for name, data, comp in (("JOINTS_0", joints, 5121), ("WEIGHTS_0", weights, 5126)):
        bin_ += b"\0" * (-len(bin_) % 4)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": data.nbytes})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": comp, "count": len(z), "type": "VEC4"})
        prim["attributes"][name] = len(doc["accessors"]) - 1
        bin_ += data.tobytes()
    doc["buffers"][0]["byteLength"] = len(bin_)
    doc["skins"] = [{"joints": [at["Bone_Root"], at["Bone_Tip"]]}]
    node["skin"] = 0
    models._write_glb(glb, doc, bin_, version)

    C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    world = {n: C @ sc.graph.get(n)[0] for n in [*spots, "hardpoint_landing_gear_feather", "Bone_Tip"]}
    up = C @ move([0, 2, 0]) @ np.linalg.inv(C)
    objects = {"hardpoint_landing_gear_feather": up @ world["hardpoint_landing_gear_feather"]}
    pose = {"blender": {"anchors": {n: m[:3, 3].tolist() for n, m in world.items()},
                        "stay_out": ["hardpoint_landing_gear_feather"], "objects": {}}}

    def posed():
        pose["blender"]["objects"] = {n: {"bind": world[n].tolist(), "posed": m.tolist(), "source": ""} for n, m in objects.items()}
        gear.apply_pose(glb, tmp_path / "out.glb", pose, log=lambda *_: None)
        return models._read_glb(tmp_path / "out.glb")[0]

    # the bones stay with the mesh until a pose moves them
    assert posed()["nodes"][at["Bird_Feather_Landing_Gear"]]["skin"] == 0
    objects["Bone_Tip"] = C @ move([0, 7, 0]) @ np.linalg.inv(C) @ world["Bone_Tip"]
    doc = posed()
    assert "skin" not in doc["nodes"][at["Bird_Feather_Landing_Gear"]]
    out = trimesh.load(tmp_path / "out.glb", force="scene")
    place, name = out.graph.get("Bird_Feather_Landing_Gear")
    points = trimesh.transform_points(out.geometry[name].vertices, place)
    root, tip = points[points[:, 2] < 2], points[points[:, 2] > 2]
    assert np.allclose(root.mean(0), [3, 2, 0], atol=1e-5) and np.allclose(tip.mean(0), [3, 7, 4], atol=1e-5)
    assert np.allclose(np.ptp(tip, axis=0), 1, atol=1e-5)
