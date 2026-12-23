import numpy as np
import trimesh

from scsandbox import finemesh


def _closest(points, tri):
    """Distance from each point to the nearest triangle, one pair at a time."""
    best = np.full(len(points), np.inf)
    for t in tri:
        c = trimesh.triangles.closest_point(np.repeat(t[None], len(points), axis=0), points)
        best = np.minimum(best, np.linalg.norm(points - c, axis=1))
    return best


def test_samples_leave_no_spot_of_a_triangle_uncovered():
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(3)
    tri = rng.uniform(0, 4, (30, 3, 3))
    tri[0] = [[0, 0, 0], [9, 0, 0], [4, 0.01, 0]]       # a sliver
    tri[1] = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]          # nothing at all
    found = list(finemesh.surface_samples(tri, 0.25, chunk=500))
    assert len(found) > 1
    p, f = np.concatenate([a for a, _ in found]), np.concatenate([b for _, b in found])
    assert set(f) == set(range(len(tri)))
    for i in range(len(tri)):
        w = rng.dirichlet([1, 1, 1], 300)
        d, _ = cKDTree(p[f == i]).query(w @ tri[i])
        assert d.max() < finemesh.FARTHEST * 0.25


def test_cells_fill_every_triangle_evenly():
    rng = np.random.default_rng(4)
    tri = rng.uniform(0, 4, (25, 3, 3))
    tri[0] = [[0, 0, 0], [9, 0, 0], [4, 0.01, 0]]       # a sliver
    extra = tri @ [[1.0, 0], [2, 1], [0, 3]] + 1        # something that runs evenly over space
    across, along = np.where(np.arange(25) < 12, 0.2, 0.05), np.full(25, 0.2)
    got = [np.concatenate(x) for x in zip(*finemesh.surface_cells(np.dstack([tri, extra]), across, along, chunk=700))]
    p, f, area = got
    size = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    assert np.allclose(np.bincount(f, area, 25), size)
    middle = np.stack([np.bincount(f, area * p[:, k], 25) for k in range(3)], axis=1) / size[:, None]
    assert np.abs(middle - tri.mean(axis=1))[1:].max() < 0.03
    assert np.allclose(p[:, 3:], p[:, :3] @ [[1.0, 0], [2, 1], [0, 3]] + 1)
    assert np.abs(_closest(p[:200, :3], tri)).max() < 1e-6 and area.max() < 0.2 * 0.2 + 1e-9


def test_distances_are_exact_and_capped():
    rng = np.random.default_rng(5)
    tri = rng.uniform(0, 5, (40, 3, 3))
    x = rng.uniform(-1, 6, (400, 3))
    src = finemesh.SurfaceDistance.around(tri, x, 9.0, 0.1)
    d, f = src.query(x, 9.0)
    want = _closest(x, tri)
    assert np.abs(d - want).max() < 0.02 and np.median(np.abs(d - want)) < 1e-5
    d, f = src.query(x, 0.4)
    assert (d[want > 0.42] == np.float32(0.4)).all() and (f[want > 0.42] == -1).all()


def test_cutting_edges_keeps_the_mesh_closed():
    m = trimesh.creation.icosphere(subdivisions=2, radius=5)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    wanted = v[f].mean(axis=1)[:, 2] > 2
    a, b, parent, pairs, kept = finemesh.split_edges(v, f, 0.6, wanted)
    assert (b[:kept] == f[parent[:kept]]).all() and not wanted[parent[:kept]].any()
    assert len(b) > len(f) and finemesh.is_closed(b)
    assert np.allclose(a[len(v):], a[pairs].mean(axis=1))
    out = trimesh.Trimesh(a, b, process=False)
    assert abs(out.volume - m.volume) < 1e-9
    # every new triangle lies in the one it came from
    n = np.cross(v[f][:, 1] - v[f][:, 0], v[f][:, 2] - v[f][:, 0])
    assert (np.einsum("ij,ij->i", out.face_normals, n[parent]) > 0).all()
    assert finemesh.split_edges(v, f, 100.0) is None


def test_flat_faces_end_up_with_few_triangles():
    m = trimesh.creation.box([20, 12, 6]).subdivide_to_size(0.7)
    v, f, _ = finemesh.reduce(np.asarray(m.vertices), np.asarray(m.faces), 0.01)
    out = trimesh.Trimesh(v, f, process=False)
    assert out.is_watertight and len(f) < len(m.faces) / 50
    assert abs(out.volume - m.volume) < 0.01 * m.volume
    assert np.allclose(out.bounds, m.bounds, atol=0.02)


def test_paint_borders_stay_put_when_triangles_are_reduced():
    m = trimesh.creation.box([20, 12, 6]).subdivide_to_size(0.7)
    c = m.triangles_center
    labels = ((c[:, 0] + 0.6 * np.sin(c[:, 1])) > 2).astype(np.int8) + 2 * (c[:, 2] > 1.5)
    v, f, out = finemesh.reduce(np.asarray(m.vertices), np.asarray(m.faces), 0.01, labels)
    r = trimesh.Trimesh(v, f, process=False)
    assert r.is_watertight and len(out) == len(f) < len(labels) / 5
    for k in range(4):
        assert abs(r.area_faces[out == k].sum() - m.area_faces[labels == k].sum()) < 0.01 * m.area

    def border(v, f, lab):
        a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
        side = {}
        for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
            side.setdefault((min(x, y), max(x, y)), set()).add(int(lab[i // 3]))
        return {tuple(np.round(v[k], 6)) for e, s in side.items() if len(s) > 1 for k in e}
    assert border(v, f, out) == border(np.asarray(m.vertices), np.asarray(m.faces), labels)


def test_a_surface_moves_and_gets_finer_only_where_it_bends():
    m = trimesh.creation.box([20, 20, 4]).subdivide_to_size(1.0)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)

    def move(x, n, data):           # a round bump on the top
        r = np.linalg.norm(x[:, :2], axis=1)
        return np.where((n[:, 2] > 0.9) & (r < 3), 0.5 * (1 + np.cos(np.pi * np.minimum(r / 3, 1))) / 2, 0)
    a, b, parent = finemesh.displace(v, f, np.zeros((len(v), 1)), move, 0.2, 0.01)
    out = trimesh.Trimesh(a, b, process=False)
    assert out.is_watertight and abs(out.bounds[1][2] - 2.5) < 0.01
    def spots(m):
        c = m.triangles_center
        r = np.linalg.norm(c[:, :2], axis=1)
        return ((c[:, 2] > 1.9) & (r < 3)).sum(), (r > 4.2).sum()
    (bump, rest), (before, rest_before) = spots(out), spots(m)
    assert rest == rest_before and bump > 3 * before
    assert len(parent) == len(b) and parent.max() < len(f)


def test_a_padded_surface_settles_back_onto_the_model():
    box = trimesh.creation.box([10, 10, 4])
    skin = trimesh.creation.box([10.3, 10.3, 4.3]).subdivide_to_size(0.5)
    x, n = np.asarray(skin.vertices), finemesh.vertex_normals(np.asarray(skin.vertices), np.asarray(skin.faces))
    src = finemesh.SurfaceDistance.around(np.asarray(box.triangles), x, 1.0, 0.1)
    h = finemesh.settle(x, n, src, 0.05, np.full(len(x), 0.8))
    d, _ = src.query(x - n * h[:, None], 1.0)
    assert np.abs(d - 0.05).max() < 0.005
    assert finemesh.settle(x, n, src, 0.05, np.full(len(x), 0.06)).max() <= 0.06


def test_walls_that_got_squeezed_together_are_parted_again():
    """Two boxes touching along an edge, and a pocket squeezed flat between two sheets."""
    a, b = trimesh.creation.box([2, 2, 2]), trimesh.creation.box([2, 2, 2])
    b.apply_translation([2, 2, 0])
    m = trimesh.util.concatenate([a, b])
    m.merge_vertices()
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    assert not finemesh.is_closed(f)
    flat = np.array([[0, 1, 2], [2, 1, 0]]) + 0         # back to back
    f2, lab = finemesh._without_pockets(np.vstack([f, flat]), np.arange(len(f) + 2))
    assert (f2 == f).all() and (lab == np.arange(len(f))).all()
    v2, f2, lab = finemesh._parted(v, f, np.arange(len(f)))
    out = trimesh.Trimesh(v2, f2, process=False)
    assert finemesh.is_closed(f2) and out.is_watertight and len(lab) == len(f2)
    assert abs(out.volume - 16) < 0.01
    again = trimesh.Trimesh(v2.astype(np.float32), f2)      # as a file without shared vertices reads
    assert again.is_watertight


def test_points_a_file_cannot_tell_apart_are_made_one():
    """Two boxes whose edges almost touch are closed in memory, but not once a file has
    rounded their corners onto each other."""
    a, b = trimesh.creation.box([2, 2, 2]), trimesh.creation.box([2, 2, 2])
    b.apply_translation([2 + 1e-5, 2 + 1e-5, 0])
    m = trimesh.util.concatenate([a, b])
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    far = np.array([300.0, 300.0, 0.0])
    assert finemesh.is_closed(f) and not trimesh.Trimesh((v + far).astype(np.float32), f).is_watertight
    v2, f2, lab = finemesh.reduce(v, f, 0.02, np.zeros(len(f), np.int32))
    assert finemesh.is_closed(f2) and len(lab) == len(f2)
    assert trimesh.Trimesh((v2 + far).astype(np.float32), f2).is_watertight
    assert abs(trimesh.Trimesh(v2, f2, process=False).volume - 16) < 0.01
