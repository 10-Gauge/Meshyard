"""Small parts that only a ship's full model has, in the viewer's lighter one."""
import numpy as np

from scsandbox import installs, loadout, models, smallparts, tools


def _model(tmp_path, name, drawn, materials):
    """A hull of strips that share one vertex buffer. drawn: {node path: (strip, material)}."""
    v = np.array([(x, y, 0) for x in range(6) for y in range(2)], "<f4")
    strips = [np.array([[2 * k, 2 * k + 2, 2 * k + 1]], "<u4") for k in range(5)]
    views, accs, blob = [], [], b""
    for data, kind, comp in [(v, "VEC3", 5126)] + [(s, "SCALAR", 5125) for s in strips]:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes})
        accs.append({"bufferView": len(views) - 1, "componentType": comp, "type": kind, "count": len(data) if kind == "VEC3" else data.size})
        blob += data.tobytes()
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": 4})
    blob += b"PNG!"
    accs[0].update(min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist())
    nodes = [{"name": "Ship", "children": [1, 2, 3, 4, 5]}, {"name": "body"}, {"name": "glow_front", "translation": [0, 0, 7]},
             {"name": "lamp"}, {"name": "lamp", "translation": [1, 0, 0]}, {"name": "hardpoint_gun"}]
    meshes = []
    for i, (strip, mat) in drawn.items():
        nodes[i]["mesh"] = len(meshes)
        meshes.append({"name": nodes[i]["name"], "primitives": [{"attributes": {"POSITION": 0}, "indices": strip + 1, "material": mat}]})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "buffers": [{"byteLength": len(blob)}],
           "bufferViews": views, "accessors": accs, "nodes": nodes, "meshes": meshes, "materials": materials,
           "images": [{"bufferView": len(views) - 1, "mimeType": "image/png"}], "textures": [{"source": 0}]}
    path = tmp_path / name
    models._write_glb(path, doc, blob)
    return path


HULL, GLOW = {"name": "x_mtl_hull"}, {"name": "x_mtl_glow", "emissiveTexture": {"index": 0}}


def test_parts_without_a_mesh_get_the_full_models(tmp_path, monkeypatch):
    """The 600i's glow line along the nose has a mesh on the full level of detail only."""
    light = _model(tmp_path, "ship.glb", {1: (0, 0)}, [HULL])
    whole = _model(tmp_path, "full.glb", {1: (0, 1), 2: (3, 0), 4: (4, 1)}, [GLOW, HULL])
    runs = []

    def run(settings, command, install, name, out, lod, **kw):
        runs.append((command, lod))
        whole.rename(out)
    monkeypatch.setattr(tools, "run", run)
    inst = installs.Install(channel="LIVE", path=tmp_path, version="1.0", change="1")
    assert smallparts.fill(light, inst, {}, {"record": "Ship"}, None, lambda *_: None) == 2
    assert runs == [(smallparts.LIGHT, "0")] and [p.name for p in tmp_path.iterdir()] == ["ship.glb"]
    doc, bin_, _ = models._read_glb(light)
    nodes = doc["nodes"]
    assert "mesh" not in nodes[3] and "mesh" not in nodes[5]         # the other lamp, and the hardpoint
    assert nodes[1]["mesh"] == 0                                      # what was there stays
    glow, lamp = (doc["meshes"][nodes[i]["mesh"]]["primitives"][0] for i in (2, 4))
    corners = models._accessor(doc, bin_, glow["attributes"]["POSITION"])
    assert corners.tolist() == [[3, 0, 0], [3, 1, 0], [4, 0, 0]]      # its own, out of the shared buffer
    assert sorted(models._accessor(doc, bin_, glow["indices"])[:, 0].tolist()) == [0, 1, 2]
    assert lamp["material"] == 0 and [m["name"] for m in doc["materials"]] == ["x_mtl_hull", "x_mtl_glow"]
    texture = doc["textures"][doc["materials"][glow["material"]]["emissiveTexture"]["index"]]
    view = doc["bufferViews"][doc["images"][texture["source"]]["bufferView"]]
    assert bin_[view["byteOffset"]:view["byteOffset"] + view["byteLength"]] == b"PNG!"
    assert nodes[2]["translation"] == [0, 0, 7]
    # the viewer's window tint goes by the hull alone
    assert [bool((m.get("extras") or {}).get("small_part")) for m in doc["meshes"]] == [False, True, True]


def test_without_a_full_model_the_viewer_keeps_what_it_has(tmp_path, monkeypatch):
    light = _model(tmp_path, "ship.glb", {1: (0, 0)}, [HULL])
    before = light.read_bytes()

    def fail(*a, **kw):
        raise tools.ToolError("no memory")
    monkeypatch.setattr(tools, "run", fail)
    inst = installs.Install(channel="LIVE", path=tmp_path, version="1.0", change="1")
    assert smallparts.fill(light, inst, {}, {"record": "Ship"}, None, lambda *_: None) == 0
    assert light.read_bytes() == before


def test_only_ships_and_vehicles_are_exported_a_second_time(tmp_path, monkeypatch):
    import trimesh
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(models, "_record", lambda *a: None)
    monkeypatch.setattr(loadout, "fix_missing_parts", lambda *a: 0)
    runs = []

    def run(settings, command, install, name, out, lod, **kw):
        runs.append((name, lod))
        trimesh.creation.icosphere(subdivisions=0).export(out, file_type="glb")
    monkeypatch.setattr(models.tools, "run", run)
    inst = installs.Install(channel="LIVE", path=tmp_path / "game", version="1.0", change="1")
    for record, category in (("Gun", "scitem"), ("Ship", "spaceships")):
        models.glb_for(inst, {}, {"record": record, "kind": "entity", "category": category, "subcategory": "", "id": 1}, "preview", lambda *_: None)
    assert runs == [("Gun", "1"), ("Ship", "1"), ("Ship", "0")]


def test_damage_parts_and_helpers_stay_out():
    """The 600i has damage parts on the full level of detail only."""
    names = ["glow_underpanel_front_a_01", "windshield_trim", "dmg_turbine_cover_01", "Nose_3D_dmg", "Front_2D_dmg", "hull_proxy", "Shield_bubble",
             "btn_shield_up", "screen_helper_01", "mount_helper"]
    nodes = [{"name": "ship_damage_test", "children": list(range(1, len(names) + 1))}, *({"name": n} for n in names)]
    nodes += [{"name": "screw"}, {"name": "gauge"}]
    nodes[4]["children"], nodes[10]["children"] = [11], [12]        # on a damage part and on a helper
    doc = {"scenes": [{"nodes": [0]}], "nodes": nodes}
    full = {"scenes": [{"nodes": [0]}], "nodes": [{**n, "mesh": 0} for n in nodes], "meshes": [{"primitives": [{}]}]}
    assert [nodes[i]["name"] for i, _ in smallparts.missing(doc, full)] == ["ship_damage_test", *names[:2], *names[7:9], "gauge"]
