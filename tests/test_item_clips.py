"""Bomb racks that only a variant carries open with the weapons (itemclips.py)."""

import json
import types
import zlib

import numpy as np
import pytest
import trimesh

from scsandbox import gearclips, itemclips, loadout, models, variants

RACK = "Objects/Ships/Hold/Bomb_Rack_Left.cga"
QUARTER = [0, 0, 0.5 ** 0.5, 0.5 ** 0.5]


def _bones(**parts):
    """{part: (first place, last place, last rotation)} as read_caf returns them"""
    return {zlib.crc32(n.encode()): {"position": np.array([a, b], float), "rotation": np.array([[0, 0, 0, 1], q], float)}
            for n, (a, b, q) in parts.items()}


def _doc():
    return {"nodes": [{"name": "ship", "children": [1, 4]},
                      {"name": "Bomb_Rack_Left", "translation": [5, 0, 0], "children": [2]},
                      {"name": "Door12", "translation": [1, 0, 0], "children": [3]},
                      {"name": "mesh_door"},
                      {"name": "Other_Rack", "children": [5]},
                      {"name": "Door12", "translation": [1, 0, 0]}]}


def test_a_rack_opens_and_nothing_else_moves():
    doc = _doc()
    clips = {RACK: itemclips._ends(_bones(Door12=((1, 0, 0), (3, 0, 0), QUARTER)))}
    assert itemclips.pose_items(doc, clips) == 1
    assert doc["nodes"][2]["translation"] == [3, 0, 0] and np.allclose(doc["nodes"][2]["rotation"], QUARTER)
    assert doc["nodes"][5] == _doc()["nodes"][5]      # the same name on another item
    assert doc["nodes"][1] == _doc()["nodes"][1]


def test_a_clip_that_starts_somewhere_else_is_left_out():
    doc = _doc()
    clips = {RACK: itemclips._ends(_bones(Door12=((1, 2, 0), (3, 0, 0), QUARTER)))}
    assert itemclips.pose_items(doc, clips) == 0 and doc == _doc()


@pytest.mark.parametrize("scale", [[1, 1, 1], [2, 1, 1], [-1, 1, 1]])
def test_parts_placed_by_a_matrix(scale):
    m = trimesh.transformations.translation_matrix([1, 2, 3]) @ trimesh.transformations.rotation_matrix(1, [1, 1, 0]) \
        @ np.diag([*scale, 1.0])
    place, turn, size = itemclips._split({"matrix": m.T.reshape(-1).tolist()})
    from scsandbox.gear import _local
    assert np.allclose(_local({"translation": place, "rotation": turn, "scale": size}), m)


def test_the_first_bombs_clip_is_read_once(tmp_path, monkeypatch):
    folder = "Animations/Ships/Hold"
    game = {RACK.replace(".cga", ".chrparams"):
            '<Params><AnimationList><Animation name="#filepath" path="Animations/Ships/Hold"/>'
            + "".join(f'<Animation name="{n}" path="rack_{n}.caf"/>' for n in
                      ("door_open", "missile_02_deploy", "missile_01_deploy", "missile_01_retract"))
            + "</AnimationList></Params>", f"{folder}/rack_missile_01_deploy.caf": "clip"}
    asked = []

    def extract(install, settings, work, files):
        asked.append(files)
        out = {}
        for f in files:
            if f in game:
                out[f] = work / str(len(asked))
                out[f].write_text(game[f])
        return out

    monkeypatch.setattr(gearclips, "_extract", extract)
    monkeypatch.setattr(gearclips, "read_caf", lambda data: _bones(Door12=((1, 0, 0), (3, 0, 0), QUARTER)))
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    monkeypatch.setattr(variants, "ports", lambda *a, **k: {})
    monkeypatch.setattr(loadout, "variant_items", lambda *a: ([{"item": "rack", "below": [{"item": "bomb", "below": []}]}], []))
    monkeypatch.setattr(itemclips, "_models_of", lambda install, items: [RACK] if items == {"rack", "bomb"} else [])
    clips = itemclips.deploy_clips(None, {}, {"record": "Ship"})
    assert list(clips) == [RACK] and asked[1] == [f"{folder}/rack_missile_01_deploy.caf"]
    assert itemclips.deploy_clips(None, {}, {"record": "Ship"}) == json.loads(json.dumps(clips)) and len(asked) == 2


def test_a_ship_without_such_items_keeps_its_file(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    monkeypatch.setattr(variants, "ports", lambda *a, **k: {})
    monkeypatch.setattr(loadout, "variant_items", lambda *a: ([], []))
    glb = types.SimpleNamespace()     # never opened
    assert itemclips.open_items(glb, None, {}, {"record": "Ship"}, log=lambda *_: None) == 0
