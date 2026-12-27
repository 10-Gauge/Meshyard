import struct

import numpy as np
import trimesh

from scsandbox import characters, undercloth


def _skinm(parts):
    """A made-up mesh file: [(zone hash, triangles)]."""
    names = sorted({h for h, _ in parts})
    body = struct.pack("<5I", 0, 5, 100, 3 * sum(n for _, n in parts), len(parts)).ljust(168, b"\0")
    at = 0
    for h, n in parts:
        body += struct.pack("<HHII", 0, names.index(h), at, 3 * n).ljust(48, b"\0")
        at += 3 * n
    body += struct.pack(f"<{len(names)}I", *names) + struct.pack("<II", 0xEECDC168, 2)
    return struct.pack("<4sIII", b"#ivo", 0x900, 1, 16) + struct.pack("<IIQ", 0xB8757777, 0x900, 32) + body


def test_zones_are_read_from_the_mesh_file():
    data = _skinm([(4216078907, 40), (999, 7), (522799459, 12)])
    assert undercloth.read_zones(data) == [("l_leg02_zone", 40), (None, 7), ("underwear_zone", 12)]
    assert undercloth.read_zones(b"something else") == []


def _record(*chunks):
    return {"_RecordValue_": {"Components": [{"_Type_": "SCItemClothingParams", "Chunks": [
        {"MeshChunk": z, "Layer": n, "VisibleLayers": vis, "VisibilityConditions": cond} for z, n, vis, cond in chunks]}]}}


def test_the_top_layer_of_a_zone_hides_the_ones_below():
    shirt = undercloth.covers(_record(("torso01_zone", 1, [], []), ("l_arm02_zone", 1, [0], []), ("vneck_zone", 1, [], [{"x": 1}])))
    jacket = undercloth.covers(_record(("torso01_zone", 2, [], [])))
    assert undercloth.layers_over("torso01_zone", {}, [shirt, jacket]) == 2     # skin under both
    assert undercloth.layers_over("torso01_zone", shirt, [jacket]) == 1         # the shirt under the jacket
    assert undercloth.layers_over("torso01_zone", jacket, [shirt]) == 0
    assert undercloth.layers_over("l_arm02_zone", {}, [shirt, jacket]) == 0     # a short sleeve shows the arm
    assert undercloth.layers_over("vneck_zone", {}, [shirt]) == 0               # depends on something else
    assert undercloth.layers_over(None, {}, [shirt]) == 0


def _tube(radius, height, shift=0.0):
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=48)
    m = m.subdivide_to_size(0.03)
    m.apply_translation([0, 0, shift])
    return m


def _leg_in_pants(radius):
    """A leg 1 m long, its lower 0.6 m in pants of a given width (open at the ends)."""
    leg = _tube(0.08, 1.0)
    pants = _tube(radius, 0.6, -0.2)
    pants.update_faces(np.abs(pants.face_normals[:, 2]) < 0.9)
    order = np.argsort(leg.triangles_center[:, 2] > 0.05, kind="stable")    # the covered zone first
    leg.faces = leg.faces[order]
    n = int((leg.triangles_center[:, 2] <= 0.05).sum())
    meshes = [("body", "body.skin", leg), ("pants", "pants.skin", pants)]
    zones = {0: [("l_leg01_zone", n), ("torso01_zone", len(leg.faces) - n)]}
    return meshes, zones, {"pants": {"l_leg01_zone": (2, set())}}, n


def _out(leg, radius):
    r = np.linalg.norm(leg.vertices[:, :2], axis=1)
    inside = (leg.vertices[:, 2] > -0.42) & (leg.vertices[:, 2] < 0.0)
    return r[inside & (r > 0.03)].max() - radius


def test_skin_wider_than_its_pants_goes_under_them_and_bare_skin_stays():
    meshes, zones, items, _ = _leg_in_pants(0.075)          # narrower than the leg
    leg = meshes[0][2]
    before, faces = leg.vertices.copy(), len(leg.faces)
    assert _out(leg, 0.075) > 0.004
    under, gone = undercloth.tuck(meshes, zones, items)
    assert under and not gone
    assert _out(leg, 0.075) < 0
    bare = before[:, 2] > 0.14
    assert np.array_equal(leg.vertices[bare], before[bare])
    assert len(leg.faces) == faces and leg.is_watertight    # no holes, and it still prints solid


def test_after_a_pose_what_sticks_out_goes_back():
    meshes, zones, items, _ = _leg_in_pants(0.09)
    leg, pants = meshes[0][2], meshes[1][2]
    under, _ = undercloth.tuck(meshes, zones, items)
    pants.vertices = pants.vertices * [0.8, 0.8, 1]         # the pose pulls the cloth tight
    assert _out(leg, 0.072) > -0.004
    for u in under:
        u.settle(undercloth.cloth_over(meshes, items))
    assert _out(leg, 0.072) < 0 and leg.is_watertight


def test_a_bare_speck_is_not_an_opening():
    grid = trimesh.creation.box(extents=[1, 1, 0.01]).subdivide_to_size(0.03)
    tri = grid.triangles
    mid = tri.mean(axis=1)
    hidden = mid[:, 0] < 0.2
    speck = (np.abs(mid[:, :2] - [-0.3, 0]).max(axis=1) < 0.02) & (mid[:, 2] > 0)
    collar = hidden & (mid[:, 0] > 0.1)
    out = undercloth._openings(tri, hidden, ~hidden | speck | collar)
    assert not out[speck].any() and out[collar].all() and out[~hidden].all()


def test_painted_parts_lose_what_the_jacket_hides():
    shirt = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    away = shirt.triangles_center[:, 1] > 0
    part = shirt.copy()
    (kept, nn), = characters._without([(shirt.triangles_center, away)], [(part, np.arange(len(shirt.vertices)))])
    assert len(kept.faces) == (~away).sum()
    assert np.allclose(shirt.vertices[nn], kept.vertices)
    assert characters._without([(shirt.triangles_center, np.ones(len(away), bool))], [(shirt.copy(), nn)]) == []
