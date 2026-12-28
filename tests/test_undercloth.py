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
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    m = m.subdivide_to_size(0.04)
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
    grid = trimesh.creation.box(extents=[1, 1, 0.01]).subdivide_to_size(0.04)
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


def _jacket_over_pants(waist, hem=0.0, jacket=0.10):
    """A body in pants up to 0.3 m, and a jacket from 0.5 m down to its hem. waist: how wide
    the pants are at the top 5 cm."""
    body = _tube(0.07, 1.0)
    pants, coat = _tube(0.09, 0.8, -0.1), _tube(jacket, 0.5 - hem, (0.5 + hem) / 2)
    for m in (pants, coat):
        m.update_faces(np.abs(m.face_normals[:, 2]) < 0.9)
    v = np.array(pants.vertices)
    top = v[:, 2] > 0.25
    v[top, :2] *= waist / 0.09
    pants.vertices = v
    zones = {"hips_zone": (2, set())}
    return [("body", "b", body), ("pants", "p", pants), ("torso", "t", coat)], {"pants": zones, "torso": zones}


def _wide(m, low, high):
    v = np.asarray(m.vertices)[np.unique(m.faces)]
    v = v[(v[:, 2] > low) & (v[:, 2] < high)]
    return np.linalg.norm(v[:, :2], axis=1).max() if len(v) else 0.0


def _order(meshes, items, soft):
    visible = undercloth._seen_of(meshes, [np.ones(len(m.faces), bool) for _, _, m in meshes])
    return undercloth.order(meshes, items, soft, visible)


def test_a_waistband_wider_than_the_jacket_stays_under_it():
    meshes, items = _jacket_over_pants(0.105)
    pants, coat = meshes[1][2], meshes[2][2]
    before = np.array(pants.triangles_center)
    coat_before = np.array(coat.vertices)
    assert _order(meshes, items, {"pants", "torso"}) == [("pants", "torso")]
    _, gone = undercloth.tuck(meshes, {0: [("hips_zone", len(meshes[0][2].faces))]}, items, {"pants", "torso"})
    assert _wide(pants, 0.02, 0.5) < 0.10
    assert np.allclose(coat.vertices, coat_before)
    assert (before[gone[1]][:, 2] > 0).all()                    # only inside the jacket
    assert before[~gone[1]][:, 2].max() > 0.03                  # and it still reaches under the hem
    legs = pants.triangles_center[:, 2] < -0.04
    assert legs.sum() == (before[:, 2] < -0.04).sum()           # the legs are whole, where they were
    assert np.allclose(pants.triangles_center[legs], before[before[:, 2] < -0.04])


def test_a_jacket_tucked_into_the_pants_stays_tucked_in():
    meshes, items = _jacket_over_pants(0.09, jacket=0.08)
    pants = meshes[1][2]
    before = np.array(pants.vertices)
    assert _order(meshes, items, {"pants", "torso"}) == [("torso", "pants")]
    undercloth.tuck(meshes, {0: [("hips_zone", len(meshes[0][2].faces))]}, items, {"pants", "torso"})
    assert np.allclose(pants.vertices, before) and _wide(pants, 0.2, 0.31) > 0.089
    assert _wide(meshes[2][2], 0.35, 0.5) > 0.079               # the jacket above the belt too


def _kneel(meshes, degrees):
    """What a pose does to the figure of _jacket_over_pants(): the leg folds forward at 0.05 m
    and the jacket stays. Returns (rest, turns) for hang()."""
    def matrices(z, amount):
        a = np.radians(degrees) * amount * np.clip((0.1 - z) / 0.1, 0, 1)
        out = np.zeros((len(z), 3, 4))
        out[:, 0, 0] = 1
        out[:, 1, 1] = out[:, 2, 2] = np.cos(a)
        out[:, 1, 2], out[:, 2, 1] = np.sin(a), -np.sin(a)
        out[:, :, 3] = [0, 0, 0.05]
        out[:, :, 3] -= out[:, :, 2] * 0.05
        return out
    rest = [np.array(m.vertices) for _, _, m in meshes]
    turns = [lambda at, v=v, on=l != "torso": matrices(v[at, 2], float(on)) for (l, _, _), v in zip(meshes, rest)]
    for (_, _, m), v, turn in zip(meshes, rest, turns):
        m.vertices = np.einsum("nij,nj->ni", turn(np.arange(len(v))), np.c_[v, np.ones(len(v))])
    return rest, turns


def _through(pants, coat):
    t = pants.triangles
    seen = undercloth.seen(np.concatenate([t, coat.triangles]))[:len(t)]
    out = undercloth.poking(t, undercloth.Cloth(coat.triangles), undercloth.PUSH_M)
    return pants.area_faces[seen & (out > 0)].sum()


def test_a_jackets_hem_goes_along_with_a_kneeling_thigh():
    meshes, items = _jacket_over_pants(0.09, hem=0.05)
    pants, coat = meshes[1][2], meshes[2][2]
    rest, turns = _kneel(meshes, 30)
    before, was, legs = _through(pants, coat), np.array(coat.vertices), np.array(pants.vertices)
    assert before > undercloth.CROSSING_M2
    undercloth.hang(meshes, items, {"pants", "torso"}, rest, turns)
    assert _through(pants, coat) < before / 2
    assert np.allclose(pants.vertices, legs)
    moved = np.linalg.norm(coat.vertices - was, axis=1)
    assert moved.max() > 0.002 and moved[was[:, 2] > 0.35].max() < 0.001     # only near the hem
    edge = lambda v: np.linalg.norm(v[coat.edges_unique[:, 0]] - v[coat.edges_unique[:, 1]], axis=1)
    assert np.percentile(edge(np.asarray(coat.vertices)) / edge(was), 99) < 1.6          # not torn out of shape


def test_a_hem_nothing_comes_through_stays_where_it_is():
    meshes, items = _jacket_over_pants(0.09)
    rest, turns = _kneel(meshes, 0)
    was = np.array(meshes[2][2].vertices)
    undercloth.hang(meshes, items, {"pants", "torso"}, rest, turns)
    assert np.array_equal(meshes[2][2].vertices, was)


def test_clothes_of_different_zones_and_armor_are_left_alone():
    meshes, items = _jacket_over_pants(0.105)
    assert _order(meshes, items, {"torso"}) == []     # the other one is stiff
    items["pants"] = {"l_leg01_zone": (2, set())}
    assert _order(meshes, items, {"pants", "torso"}) == []


def test_a_bump_in_a_fold_is_flattened_to_the_skin_around_it():
    m = _tube(0.08, 1.0)
    v = np.array(m.vertices)
    _, spot = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    spot = spot.reshape(-1)
    bump = (np.linalg.norm(v[:, :2], axis=1) > 0.079) & (np.linalg.norm(v - [0.08, 0, 0], axis=1) < 0.03)
    out = v.copy()
    out[bump, 0] += 0.02
    patch = np.zeros(spot.max() + 1, bool)
    patch[spot[bump]] = True
    flat = undercloth._stretched(out, spot, np.asarray(m.faces), patch)
    assert bump.any() and np.linalg.norm(flat[bump][:, :2], axis=1).max() < 0.081
    assert np.array_equal(flat[~bump], v[~bump])


def test_an_outfit_is_tucked_in_once(tmp_path, monkeypatch):
    def dressed():
        meshes, zones, items, _ = _leg_in_pants(0.075)
        return meshes, undercloth.tuck_once(tmp_path, meshes, zones, items, {"pants"})
    first, (under, gone) = dressed()
    monkeypatch.setattr(undercloth, "tuck", None)               # from the file this time
    again, (kept, _) = dressed()
    assert not gone and len(kept) == len(under) == 1
    for (_, _, a), (_, _, b) in zip(first, again):
        assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
    assert np.array_equal(kept[0].faces, under[0].faces) and np.array_equal(kept[0].moving, under[0].moving)
    assert np.array_equal(kept[0].edge[kept[0].moving], under[0].edge[under[0].moving]) and kept[0].folds


def test_points_of_one_spot_get_one_number():
    from scsandbox.rig import same_spots
    p = np.array([[0, 0, 0], [1, 2, 3], [0.000001, 0, 0], [1, 2, 3.1], [-5, 2, 3], [1, 2, 3]])
    n = same_spots(p)
    assert n[0] == n[2] and n[1] == n[5] and len(set(n)) == 4
    assert len(set(same_spots(p * 1e6))) == 5                   # far apart: counted the long way
