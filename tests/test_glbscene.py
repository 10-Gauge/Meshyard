import json

import numpy as np
import trimesh

from scsandbox import glbscene, models


def _shared_buffer_glb(path, pieces=20, grid=40):
    """A sheet cut in strips that all point into the sheet's one vertex buffer, the way a
    ship's pieces share theirs, one of them placed twice."""
    x, y = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    v = np.c_[x.ravel(), y.ravel(), (x * y).ravel()].astype("<f4")
    a = (x[:-1, :-1] * grid + y[:-1, :-1]).ravel()
    f = np.vstack([np.c_[a, a + grid, a + 1], np.c_[a + 1, a + grid, a + grid + 1]]).astype("<u4")
    strips = np.array_split(f, pieces)
    views, accs, blob = [], [], b""
    for i, (data, kind, comp) in enumerate([(v, "VEC3", 5126), (v / 9, "VEC3", 5126)] + [(s, "SCALAR", 5125) for s in strips]):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes})
        accs.append({"bufferView": i, "componentType": comp, "type": kind,
                     "count": len(data) if kind == "VEC3" else data.size})
        blob += data.tobytes()
    accs[0].update(min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist())
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(pieces + 1))}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accs,
           "meshes": [{"name": f"strip{i}", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": i + 2}]}
                      for i in range(pieces)],
           "nodes": [{"name": f"n{i}", "mesh": i} for i in range(pieces)] + [{"name": "again", "mesh": 0, "translation": [0, 0, 99]}]}
    models._write_glb(path, doc, blob)
    return len(v)


def test_each_piece_loads_with_only_its_own_vertices(tmp_path):
    glb = tmp_path / "sheet.glb"
    total = _shared_buffer_glb(glb)
    before, after = trimesh.load(glb, force="scene"), glbscene.load_scene(glb)
    assert set(before.graph.nodes_geometry) == set(after.graph.nodes_geometry)
    assert before.geometry.keys() == after.geometry.keys()
    for name, old in before.geometry.items():
        new = after.geometry[name]
        assert len(old.vertices) == total and len(new.vertices) < total / 5
        np.testing.assert_array_equal(old.triangles, new.triangles)
        np.testing.assert_array_equal(old.vertex_normals[old.faces], new.vertex_normals[new.faces])


def test_a_model_with_its_own_vertices_is_left_alone(tmp_path):
    glb = tmp_path / "ball.glb"
    trimesh.creation.icosphere().export(glb)
    data = glb.read_bytes()
    assert glbscene.only_used_vertices(data) == data


def test_the_written_bounds_fit_the_piece(tmp_path):
    glb = tmp_path / "sheet.glb"
    _shared_buffer_glb(glb)
    doc, _, _ = models._split_glb(glbscene.only_used_vertices(glb.read_bytes()))
    boxes = [doc["accessors"][m["primitives"][0]["attributes"]["POSITION"]] for m in doc["meshes"]]
    assert len({json.dumps(b["min"] + b["max"]) for b in boxes}) > 5
