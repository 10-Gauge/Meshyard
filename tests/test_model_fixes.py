import math

import numpy as np

from scsandbox import models


def _roll(deg):
    """A quaternion rolling 90 degrees about the gun's barrel axis (y)."""
    h = math.radians(deg) / 2
    return [0.0, math.sin(h), 0.0, math.cos(h)]


def _ship():
    # ship root -> hardpoint -> gun (rolled on its side) -> port "hardpoint_ven";
    # the ventilation part hangs on the ship root at the port's spot, unrolled
    return {"scene": 0, "scenes": [{"nodes": [0]}], "nodes": [
        {"name": "Ship", "children": [1, 4, 6]},
        {"name": "hardpoint_weapon", "translation": [2.0, 0.0, 0.0], "children": [2]},
        {"name": "Gun", "rotation": _roll(90), "children": [3]},
        {"name": "hardpoint_ven", "translation": [1.5, 0.0, 0.0]},
        {"name": "Gun_Ventilation", "translation": [2.0, 0.0, -1.5], "children": [5]},
        {"name": "gat_s7-9_bas\\gat_s7_ven_1", "mesh": 0},
        # a ship part that happens to sit at the same spot but isn't a gun part
        {"name": "antenna", "translation": [2.0, 0.0, -1.5]},
    ]}


def _world(doc, i):
    parent = {c: p for p, nd in enumerate(doc["nodes"]) for c in nd.get("children", [])}
    m = np.eye(4)
    while i is not None:
        m = models._node_matrix(doc["nodes"][i]) @ m
        i = parent.get(i)
    return m


def test_part_takes_its_ports_rotation():
    doc = _ship()
    before = _world(doc, 4)[:3, 3]
    moved = models.mount_port_parts(doc)
    assert moved == [("Gun_Ventilation", "hardpoint_ven")]
    assert 4 in doc["nodes"][3]["children"] and 4 not in doc["nodes"][0]["children"]
    w, port = _world(doc, 4), _world(doc, 3)
    assert np.allclose(w, port, atol=1e-6)                 # rotated like the port
    assert np.allclose(w[:3, 3], before, atol=1e-6)        # and still in the same spot
    assert 6 in doc["nodes"][0]["children"]                # the antenna stays put


def test_part_already_lined_up_is_left_alone():
    doc = _ship()
    doc["nodes"][2].pop("rotation")
    doc["nodes"][4]["translation"] = [3.5, 0.0, 0.0]
    assert models.mount_port_parts(doc) == []


def _interior_doc(faces):
    # a hull mesh (faces triangles) used once by the ship and once inside an interior,
    # plus a small exterior prop in the interior that has to stay
    return {"nodes": [
        {"name": "Ship", "children": [1, 2]},
        {"name": "body", "mesh": 0},
        {"name": "interior_ship_int_main", "children": [3, 4]},
        {"mesh": 0, "translation": [0.0, 0.0, 6.0]},
        {"mesh": 1},
    ], "meshes": [
        {"name": "Objects/Spaceships/Ships/X/Exterior/x.cga", "primitives": [{"indices": 0}]},
        {"name": "objects/spaceships/ships/x/exterior/x_headlight.cga", "primitives": [{"indices": 1}]},
    ], "accessors": [{"count": faces * 3}, {"count": 360}]}


def test_hull_copies_leave_the_interior():
    doc = _interior_doc(400_000)
    assert models.drop_interior_hulls(doc) == 1
    assert "mesh" not in doc["nodes"][3]          # the stray hull copy is gone
    assert doc["nodes"][1]["mesh"] == 0           # the ship keeps its own hull
    assert doc["nodes"][4]["mesh"] == 1           # small exterior props stay


def test_small_exterior_models_stay():
    assert models.drop_interior_hulls(_interior_doc(5_000)) == 0


def _cube_doc(offsets):
    """A model of unit cubes, one node each, sharing one mesh."""
    import struct
    pts = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    idx = [0, 1, 2, 1, 3, 2, 4, 5, 6, 5, 7, 6]
    bin_ = struct.pack("<24f", *[c for p in pts for c in p]) + struct.pack("<12H", *idx)
    doc = {"nodes": [{"name": f"part_{k}", "mesh": 0, "translation": list(o)} for k, o in enumerate(offsets)],
           "meshes": [{"name": "cube", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96}, {"buffer": 0, "byteOffset": 96, "byteLength": 24}]}
    return doc, bin_


def test_small_groups_floating_free_are_found():
    hull = [(k, 0, 0) for k in range(30)]               # 30 cubes in a row: the ship
    doc, bin_ = _cube_doc(hull + [(10, 8, 0), (11, 8, 0)])  # a two-part group 7 m above it
    assert sorted(models.detached_parts(doc, bin_)) == [30, 31]


def test_a_ship_in_one_piece_loses_nothing():
    doc, bin_ = _cube_doc([(k, 0, 0) for k in range(30)] + [(30.3, 0, 0)])  # last one close enough
    assert models.detached_parts(doc, bin_) == []


def test_borrowed_part_gets_the_mesh_of_its_own_mount_size():
    # two mounts whose parts share names; the second S5 mount's pitch_part drew a gun
    names = ["Ship", "Mount_Gimbal_S4", "mount_gimbal_s4", "pitch_part",
             "Mount_Gimbal_S5", "mount_gimbal_s5", "pitch_part",
             "Mount_Gimbal_S5", "mount_gimbal_s5", "pitch_part", "KLWE_Las_Rep_S5"]
    doc = {"scenes": [{"nodes": [0]}], "nodes": [
        {"name": "Ship", "children": [1, 4, 7]},
        {"name": names[1], "children": [2]}, {"name": names[2], "children": [3]}, {"name": "pitch_part", "mesh": 0},
        {"name": names[4], "children": [5]}, {"name": names[5], "children": [6]}, {"name": "pitch_part", "mesh": 1},
        {"name": names[7], "children": [8]}, {"name": names[8], "children": [9, 10]}, {"name": "pitch_part", "mesh": 2},
        {"name": "KLWE_Las_Rep_S5", "mesh": 2},
    ], "meshes": [{"name": "pitch_part"}, {"name": "pitch_part"}, {"name": "KLWE_Las_Rep_S5"}]}
    rebound, dropped = models.rebind_borrowed_meshes(doc)
    assert (rebound, dropped) == (1, 0)
    assert doc["nodes"][9]["mesh"] == 1      # the S5 mount's, not the S4's


def _decal_doc(decal_offset):
    """A 3 m hull plate and a small decal quad, each its own node and material."""
    import struct
    hull = [(0, 0, 0), (3, 0, 0), (0, 0, 3), (3, 0, 3)]
    quad = [(1, 0, 1), (1.5, 0, 1), (1, 0, 1.5), (1.5, 0, 1.5)]
    idx = [0, 1, 2, 1, 3, 2]
    bin_ = struct.pack("<12f", *[c for p in hull for c in p]) + struct.pack("<12f", *[c for p in quad for c in p]) \
        + struct.pack("<6H", *idx)
    doc = {"nodes": [{"name": "hull", "mesh": 0}, {"name": "glow", "mesh": 1, "translation": list(decal_offset)}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 2, "material": 0}]},
                      {"primitives": [{"attributes": {"POSITION": 1}, "indices": 2, "material": 1}]}],
           "materials": [{"name": "ship_mtl_Panel_Paint"},
                         {"name": "ship_mtl_Decal_Glow", "extras": {"semantic": {"authored_attributes": [
                             {"name": "Shader", "value": "MeshDecal"}]}}}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
                         {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48},
                           {"buffer": 0, "byteOffset": 48, "byteLength": 48},
                           {"buffer": 0, "byteOffset": 96, "byteLength": 12}]}
    return doc, bin_


def test_decal_lying_on_nothing_is_found():
    doc, bin_ = _decal_doc((0, -0.4, 0))       # 40 cm under the hull (the Alpha Wolf's headlights)
    assert models.stray_decals(doc, bin_) == [1]


def test_decal_on_the_hull_stays():
    doc, bin_ = _decal_doc((0, 0.003, 0))      # a few mm proud of the plate, mid-triangle
    assert models.stray_decals(doc, bin_) == []


def _item_doc(ship_children, nodes, faces, weighted=()):
    """A ship whose parts are plain meshes of the given face counts; `weighted` ones have skin weights."""
    return {"scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Ship", "children": ship_children}] + nodes,
            "accessors": [{"count": n * 3} for n in faces], "skins": [{"joints": [0]}],
            "meshes": [{"primitives": [{"indices": k, "attributes": {"POSITION": 0, **(
                {"JOINTS_0": 0, "WEIGHTS_0": 0} if k in weighted else {})}}]} for k in range(len(faces))]}


def _fix_items(doc, tmp_path):
    glb = tmp_path / "ship.glb"
    models._write_glb(glb, doc, b"")
    fixed = models.fix_item_meshes(glb)
    return fixed, models._read_glb(glb)[0]["nodes"]


def _guns(meshes):
    nodes = []
    for m in meshes:
        k = len(nodes) + 1
        nodes += [{"name": "hardpoint_gun", "children": [k + 1]}, {"name": "Gun", "children": [k + 2]},
                  {"name": "barrel_01", "mesh": m}]
    return list(range(1, len(nodes), 3)), nodes


def test_repeated_items_still_share_the_mesh_most_copies_use(tmp_path):
    kids, nodes = _guns([0, 0, 0, 1])
    fixed, out = _fix_items(_item_doc(kids, nodes, [10, 99]), tmp_path)
    assert fixed == 1 and [out[k]["mesh"] for k in (3, 6, 9, 12)] == [0, 0, 0, 0]


def test_interior_on_a_hardpoint_keeps_its_own_parts(tmp_path):
    # the interior hangs on a hardpoint like an item: its lamps, chairs and extinguisher
    # have no name, or share one, and aren't copies of each other
    nodes = [{"name": "hardpoint_oc_rear", "children": [2]}, {"name": "interior_rear", "children": [3, 4, 5, 6, 7, 8]},
             {"mesh": 0}, {"mesh": 0}, {"mesh": 1, "skin": 0},
             {"name": "panel", "mesh": 0}, {"name": "panel", "mesh": 0}, {"name": "panel", "mesh": 2}]
    fixed, out = _fix_items(_item_doc([1], nodes, [10, 20, 30], weighted={1}), tmp_path)
    assert fixed == 0 and [nd["mesh"] for nd in out if "mesh" in nd] == [0, 0, 1, 0, 0, 2]


def test_skinned_part_never_gets_a_mesh_without_weights(tmp_path):
    kids, nodes = _guns([0, 0, 1])
    nodes[8]["skin"] = 0
    fixed, out = _fix_items(_item_doc(kids, nodes, [10, 99], weighted={1}), tmp_path)
    assert fixed == 0 and out[9]["mesh"] == 1


def test_a_big_ship_keeps_its_hull_detail_and_leaves_out_the_interior(tmp_path, monkeypatch):
    """The distance mesh of the Polaris is torn into jagged triangles that broke up its paint."""
    import trimesh
    from scsandbox import config, installs, loadout
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(models, "PREVIEW_MAX_BYTES", 1500)
    monkeypatch.setattr(models, "_record", lambda *a: None)
    monkeypatch.setattr(loadout, "fix_missing_parts", lambda *a: 0)
    runs = []

    def run(settings, command, install, name, out, lod, **kw):
        runs.append((command, lod))
        trimesh.creation.icosphere(subdivisions=3 if command == "export_entity_preview" else 0).export(out)

    monkeypatch.setattr(models.tools, "run", run)
    inst = installs.Install(channel="LIVE", path=tmp_path / "game", version="1.0", change="1")
    asset = {"record": "BIG_Ship", "kind": "entity", "subcategory": "", "id": 1}
    models.glb_for(inst, {}, asset, "preview", lambda *_: None)
    assert runs == [("export_entity_preview", "1"), ("export_entity_preview_light", "1")]
    assert "--no-interior" in config.DEFAULTS["commands"]["export_entity_preview_light"]


def test_a_far_off_piece_of_a_part_goes_and_the_part_stays(tmp_path):
    """The Prowler's right component housing: one piece of it lies 60 m to the side."""
    import struct
    doc, bin_ = _cube_doc([(k, 0, 0) for k in range(30)])
    far = [(x - 60, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    near = [(x, y + 1.5, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]   # a bit off: stays
    for pts in (far, near):
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": 96})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": 8, "type": "VEC3"})
        bin_ += struct.pack("<24f", *[c for p in pts for c in p])
    prim = doc["meshes"][0]["primitives"][0]
    doc["meshes"].append({"name": "housing", "primitives": [
        prim, {"attributes": {"POSITION": 2}, "indices": 1}, {"attributes": {"POSITION": 3}, "indices": 1}]})
    doc["nodes"][5]["mesh"] = 1
    assert models.detached_parts(doc, bin_) == []          # its box reaches the ship
    assert models.detached_pieces(doc, bin_) == {1: [1]}
    doc.update(asset={"version": "2.0"}, buffers=[{"byteLength": len(bin_)}])
    glb = tmp_path / "ship.glb"
    models._write_glb(glb, doc, bin_)
    assert models.fix_floating_parts(glb, log=lambda *_: None) == 1
    assert [p["attributes"]["POSITION"] for p in models._read_glb(glb)[0]["meshes"][1]["primitives"]] == [0, 3]
    assert models.fix_floating_parts(glb, log=lambda *_: None) == 0


def _cabin_ship(interior_on, interior, body_at=(0.0, 0.0, 0.0)):
    nodes = [
        {"name": "Z_up", "children": [1]},
        {"name": "Ship", "children": [2]},
        {"name": "Body", "translation": list(body_at), "children": [3]},
        {"name": "hardpoint_wing", "translation": [-11.0, -9.6, 10.1], "children": [4]},
        {"name": "Cannon", "children": [5]},
        {"name": "body"},
        {"name": "interior_cabin", **interior},
    ]
    nodes[interior_on].setdefault("children", []).append(6)
    return {"scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes}


def test_cabin_hung_on_a_guns_body_goes_back_to_the_ships():
    doc = _cabin_ship(5, {})
    assert models.hang_interiors(doc, {"interior_cabin": [("body", [0.0, 0.0, 0.0])]}) == 1
    assert np.allclose(_world(doc, 6)[:3, 3], 0.0)
    assert 6 in doc["nodes"][2]["children"] and 6 not in doc["nodes"][5]["children"]
    # in place now, so the next load leaves it
    assert models.hang_interiors(doc, {"interior_cabin": [("body", [0.0, 0.0, 0.0])]}) == 0


def test_interior_whose_position_was_added_twice_comes_back():
    at = [11.6, -33.4, -2.7]
    doc = _cabin_ship(2, {"translation": at}, body_at=(11.63, -33.39, -2.7))
    assert models.hang_interiors(doc, {"interior_cabin": [("body", at)]}) == 1
    assert np.allclose(_world(doc, 6)[:3, 3], at, atol=0.05)


def test_interior_on_its_own_bone_stays():
    # the bone sits a little off the listed spot, as on the X1
    doc = _cabin_ship(2, {}, body_at=(0.0, 0.4, 0.0))
    assert models.hang_interiors(doc, {"interior_cabin": [("body", [0.0, 0.0, 0.0])]}) == 0


def test_stray_triangles_in_a_piece_go_and_the_rest_of_it_stays(tmp_path):
    """The 890 Jump's cargo bay lamps: two of them have a copy 23 m under the hull, in the same piece."""
    import struct
    import numpy as np
    doc, bin_ = _cube_doc([(k, 0, 0) for k in range(30)])
    lamps = [(4, 1, 0), (5, 1, 0), (4, 1, 1), (4, -23, 0), (5, -23, 0), (4, -23, 1), (6, 1, 0), (7, 1, 0), (6, 1, 1)]
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": 108})
    doc["accessors"].append({"bufferView": 2, "componentType": 5126, "count": 9, "type": "VEC3"})
    bin_ += struct.pack("<27f", *[c for p in lamps for c in p])
    doc["meshes"].append({"name": "cargobay", "primitives": [{"attributes": {"POSITION": 2}}]})
    doc["nodes"].append({"name": "cargobay", "mesh": 1})
    assert models.detached_parts(doc, bin_) == [] and models.detached_pieces(doc, bin_) == {}
    assert {k: list(v) for k, v in models.detached_bits(doc, bin_).items()} == {(1, 0): [False, True, False]}
    twice = {**doc, "nodes": [*doc["nodes"], {"mesh": 1, "translation": [0, 24, 0]}]}     # there its copy is in place
    assert models.detached_bits(twice, bin_) == {}
    doc.update(asset={"version": "2.0"}, buffers=[{"byteLength": len(bin_)}])
    glb = tmp_path / "ship.glb"
    models._write_glb(glb, doc, bin_)
    assert models.fix_floating_parts(glb, log=lambda *_: None) == 1
    new, data, _ = models._read_glb(glb)
    left = models._accessor(new, data, new["meshes"][1]["primitives"][0]["indices"]).ravel()
    assert np.array_equal(left, [0, 1, 2, 6, 7, 8]) and new["buffers"][0]["byteLength"] <= len(data)
    assert models.fix_floating_parts(glb, log=lambda *_: None) == 0


def test_one_big_triangle_holds_its_ends_together():
    """A long plain panel has no corner near its middle; what hangs on its far end is no stray."""
    import struct
    doc, bin_ = _cube_doc([(k, 0, 0) for k in range(30)])
    panel = [(4, 1, 0), (5, 1, 0), (4, 25, 0), (4, 25, 0), (5, 25, 0), (4, 25, 1)]
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": 72})
    doc["accessors"].append({"bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC3"})
    bin_ += struct.pack("<18f", *[c for p in panel for c in p])
    doc["meshes"].append({"name": "fin", "primitives": [{"attributes": {"POSITION": 2}}]})
    doc["nodes"].append({"name": "fin", "mesh": 1})
    assert models.detached_bits(doc, bin_) == {}


def test_interior_listed_where_a_shorter_ship_has_it_goes_on_its_bone():
    # the Constellation Phoenix's cockpit is 3.5 m farther out than its record says
    at = [0.0, 19.75, 3.0]
    doc = _cabin_ship(2, {"translation": at}, body_at=(0.0, 23.25, 3.25))
    assert models.hang_interiors(doc, {"interior_cabin": [("body", at)]}) == 1
    assert np.allclose(_world(doc, 6)[:3, 3], [0.0, 23.25, 3.25])


def test_interior_off_a_bone_in_the_middle_of_the_ship_keeps_its_place():
    at = [0.0, 6.0, 3.0]
    doc = _cabin_ship(2, {"translation": at}, body_at=(0.0, 0.0, 0.0))
    assert models.hang_interiors(doc, {"interior_cabin": [("body", at)]}) == 0


def test_shared_rooms_go_with_the_room_they_belong_to():
    at = {"translation": [0.0, 19.75, 3.0]}
    nodes = [
        {"name": "Z_up", "children": [1, 4, 6, 7]},
        {"name": "Ship", "children": [2, 5]},
        {"name": "hardpoint_cockpit", **at, "children": [3]},
        {"name": "interior_bird_red_cockpit"},
        {"name": "interior_bird_base_cockpit", "translation": [0.0, 0.5, 0.0]},
        {"name": "interior_cargo"},
        {"name": "interior_bird_base_cargo"},
        {"name": "lights"},
    ]
    doc = {"scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes}
    listed = {"interior_bird_red_cockpit", "interior_cargo"}
    assert models.nest_interiors(doc, listed) == 2
    assert nodes[0]["children"] == [1, 7] and nodes[3]["children"] == [4] and nodes[5]["children"] == [6]
    assert np.allclose(_world(doc, 4)[:3, 3], [0.0, 20.25, 3.0])
    assert models.nest_interiors(doc, listed) == 0
