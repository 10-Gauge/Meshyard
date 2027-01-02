"""Rooms that reach out through the hull (interiors.py)."""
import struct

import numpy as np
import pytest
import trimesh

from scsandbox import interiors, models


def _box(low, high, leave_out=()):
    """The six sides of a box, each of two triangles, without some of them: 0 to 5 for
    low x, high x, low y, high y, low z, high z."""
    low, high = np.array(low, float), np.array(high, float)
    faces = []
    for side in range(6):
        if side in leave_out:
            continue
        ax, top = divmod(side, 2)
        u, v = [i for i in range(3) if i != ax]
        c = np.tile(high if top else low, (4, 1))
        c[:, u], c[:, v] = np.array([low[u], high[u], high[u], low[u]]), np.array([low[v], low[v], high[v], high[v]])
        faces += [c[[0, 1, 2]], c[[0, 2, 3]]]
    return np.array(faces)


def _glb(path, hull, rooms, twice=None):
    """A model file with hull {material: triangles} and rooms {name: (material, triangles)}.
    twice: (name, shift): another node of a room's mesh, moved."""
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}], "buffers": [{}], "bufferViews": [], "accessors": [],
           "materials": [], "meshes": [], "nodes": [{"name": "hull", "children": []}, {"name": "interior_rooms", "children": []}]}
    data = bytearray()

    def store(x, kind, **more):
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": x.nbytes})
        data.extend(x.tobytes())
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "count": len(x), "type": kind,
                                 "componentType": 5126 if x.dtype.kind == "f" else 5125, **more})
        return len(doc["accessors"]) - 1

    def add(parent, name, material, t):
        v = np.asarray(t, "<f4").reshape(-1, 3)
        doc["materials"].append({"name": material})
        doc["meshes"].append({"name": name, "primitives": [{
            "attributes": {"POSITION": store(v, "VEC3", min=v.min(0).tolist(), max=v.max(0).tolist()), "TEXCOORD_0": store(v[:, :2].copy(), "VEC2")},
            "indices": store(np.arange(len(v), dtype="<u4"), "SCALAR"), "material": len(doc["materials"]) - 1}]})
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1})
        doc["nodes"][parent]["children"].append(len(doc["nodes"]) - 1)
    for material, t in hull.items():
        add(0, "part", material, t)
    for name, (material, t) in rooms.items():
        add(1, name, material, t)
    if twice:
        mesh = next(n["mesh"] for n in doc["nodes"] if n.get("name") == twice[0])
        doc["nodes"].append({"name": "again", "mesh": mesh, "translation": list(twice[1])})
        doc["nodes"][1]["children"].append(len(doc["nodes"]) - 1)
    doc["buffers"][0]["byteLength"] = len(data)
    models._write_glb(path, doc, bytes(data))
    return path


def _shown(glb):
    """{node: its triangles in meters}"""
    scene = trimesh.load(glb, force="scene", process=False)
    out = {}
    for n in scene.graph.nodes_geometry:
        t, g = scene.graph[n]
        name = scene.graph.transforms.parents.get(n, n)
        name = name if name not in ("hull", "interior_rooms", "world") else n
        out.setdefault(name, []).append(trimesh.transform_points(np.asarray(scene.geometry[g].triangles).reshape(-1, 3), t).reshape(-1, 3, 3))
    return {k: np.concatenate(v) for k, v in out.items()}


def _area(t):
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2


HULL = _box((-10, 0, -10), (10, 6, 10))
ROOM = _box((-8, 1, -8), (8, 5, 8))


def _wall(top, x=5.0):
    """A wall across the room at z = 0, from the floor up."""
    return np.array([[[-x, 1, 0], [x, 1, 0], [x, top, 0]], [[-x, 1, 0], [x, top, 0], [-x, top, 0]]], float)


def test_a_wall_too_tall_for_its_roof_loses_only_what_is_outside(tmp_path):
    glb = _glb(tmp_path / "ship.glb", {"paint": HULL}, {"room": ("wall", ROOM), "fence": ("wall", _wall(7.0))})
    before = glb.stat().st_size
    assert interiors.hide(glb, lambda *_: None) == 2
    shown = _shown(glb)
    assert _area(shown["room"]) == pytest.approx(_area(ROOM)) and _area(shown["part"]) == pytest.approx(_area(HULL))
    left = shown["fence"]
    assert left[:, :, 1].max() < 6 + 2 * interiors.CELL and _area(left) == pytest.approx(10 * 5, rel=0.05)
    # what is cut keeps its place on the texture
    doc, bin_, _ = models._read_glb(glb)
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            v, uv = (models._accessor(doc, bin_, prim["attributes"][k]) for k in ("POSITION", "TEXCOORD_0"))
            assert np.allclose(v[:, :2], uv, atol=1e-5)
    # and only once: the next time the file stays as it is
    size, when = glb.stat().st_size, glb.stat().st_mtime_ns
    assert size > before and interiors.hide(glb, lambda *_: None) == 0
    assert (glb.stat().st_size, glb.stat().st_mtime_ns) == (size, when)


def test_a_mesh_used_twice_is_only_cut_where_it_sticks_out(tmp_path):
    glb = _glb(tmp_path / "ship.glb", {"paint": HULL}, {"room": ("wall", ROOM), "fence": ("wall", _wall(5.0))}, twice=("fence", (0, 2, 3)))
    assert interiors.hide(glb, lambda *_: None) == 2
    shown = _shown(glb)
    assert _area(shown["fence"]) == pytest.approx(40) and shown["again"][:, :, 1].max() < 6.4


@pytest.mark.parametrize("glass_in", ["hull", "room"])
def test_a_room_behind_glass_stays_whole(tmp_path, glass_in):
    # a cockpit: the front of the hull is a window, which can belong to the room instead
    hull = {"paint": _box((-10, 0, -10), (10, 6, 10), leave_out=(5,))}
    window = _box((-10, 0, 10), (10, 6, 10.05), leave_out=(0, 1, 2, 3, 4))
    rooms = {"room": ("wall", _box((-9, 1, -9), (9, 5, 9.9), leave_out=(5,))), "seat": ("cloth", _box((-1, 1, 8.5), (1, 3, 9.5)))}
    if glass_in == "hull":
        hull["canopy_Glass"] = window
    else:
        rooms["window"] = ("Glass_Cockpit", window)
    glb = _glb(tmp_path / "ship.glb", hull, rooms)
    when = glb.stat().st_mtime_ns
    assert interiors.hide(glb, lambda *_: None) == 0 and glb.stat().st_mtime_ns == when


def test_a_room_with_an_open_side_stays_whole(tmp_path):
    # a ramp that is down: one sees the floor and the walls from outside
    hull = {"paint": _box((-10, 0, -10), (10, 6, 10), leave_out=(5,))}
    rooms = {"room": ("wall", _box((-9.8, 0.2, -9.8), (9.8, 5.8, 9.9), leave_out=(5,))), "crate": ("box", _box((-1, 0.3, 7), (1, 2, 9)))}
    assert interiors.hide(_glb(tmp_path / "ship.glb", hull, rooms), lambda *_: None) == 0


def test_a_panel_on_the_outside_of_the_hull_stays(tmp_path):
    # some doors and switches in the hull are listed with the rooms
    rooms = {"room": ("wall", ROOM), "panel": ("screen", _box((-1, 6.02, -1), (1, 6.1, 1)))}
    assert interiors.hide(_glb(tmp_path / "ship.glb", {"paint": HULL}, rooms), lambda *_: None) == 0


def test_an_outer_door_listed_with_the_rooms_stays(tmp_path):
    # the 600i's entrance: part of it stands in front of the hull, and it closes the hull
    door = np.concatenate([_box((-1, 1, 9.5), (1, 5, 10.5)), _box((-1, 1, 7), (1, 5, 9.4))])
    rooms = {"room": ("wall", ROOM), "Ships\\Bird\\Exterior\\door.cga": ("paint", door)}
    assert interiors.hide(_glb(tmp_path / "ship.glb", {"paint": HULL}, rooms), lambda *_: None) == 0
    rooms = {"room": ("wall", ROOM), "door.cga": ("paint", door)}
    assert interiors.hide(_glb(tmp_path / "other.glb", {"paint": HULL}, rooms), lambda *_: None) > 0


def test_a_part_with_the_hulls_own_material_stays(tmp_path):
    # the 600i Touring's lounge brings the frame of its window in the belly along
    hull = {"paint": _box((-10, 0, -10), (10, 6, 10), leave_out=(5,))}
    frame = _box((-10, 0, 10), (10, 6, 10.3))
    for material, cut in (("bird_exterior_mtl_metal_02", 0), ("bird_interior_mtl_metal_02", None)):
        rooms = {"lounge": ("wall", _box((-9, 1, -9), (9, 5, 9.9), leave_out=(5,))), "frame": (material, frame)}
        glb = _glb(tmp_path / f"{material}.glb", hull, rooms)
        doc, bin_, _ = models._read_glb(glb)
        outer, inner = interiors._pieces(doc, bin_)
        assert (len(outer), len(inner)) == ((2, 1) if cut == 0 else (1, 2))
        if cut == 0:
            assert interiors.hide(glb, lambda *_: None) == 0


def test_models_without_rooms_are_not_touched(tmp_path, monkeypatch):
    glb = _glb(tmp_path / "gun.glb", {"paint": HULL}, {"room": ("wall", ROOM)})
    models._edit_glb_json(glb, lambda d: bool(d["nodes"][1].update(name="mount") or True))
    monkeypatch.setattr(interiors, "Sky", lambda *_: pytest.fail("nothing to look for"))
    assert interiors.hide(glb, lambda *_: None) == 0


def test_only_ships_and_vehicles_are_looked_at(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(interiors, "hide", lambda glb, log: asked.append(glb) or 3)
    assert models.trim_interiors(tmp_path / "a.glb", {"category": "spaceships"}) == 3
    assert models.trim_interiors(tmp_path / "b.glb", {"category": "fps_weapons"}) == 0
    assert [g.name for g in asked] == ["a.glb"]


def test_a_model_that_cant_be_read_stays_as_it_is(tmp_path):
    glb, said = tmp_path / "ship.glb", []
    glb.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 30, 10, 0x4E4F534A) + b"{not json}")
    before = glb.read_bytes()
    assert models.trim_interiors(glb, {"category": "spaceships"}, said.append) == 0
    assert glb.read_bytes() == before and "couldn't look" in said[0]
