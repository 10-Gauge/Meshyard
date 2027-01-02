import functools
import math
import re
import numpy as np
import trimesh
import pytest
from scsandbox import hoses, models, paintcut, printprep


def make_ship_glb(path):
    """A fake 'ship' in meters, Y-up: open hull shell, wings, a collision proxy and an LOD copy."""
    scene = trimesh.Scene()
    hull = trimesh.creation.capsule(height=10, radius=1.5)
    hull.update_faces(np.arange(len(hull.faces))[20:])  # punch a hole: open shell like game meshes
    scene.add_geometry(hull, node_name="hull")
    for x in (-4, 4):
        wing = trimesh.creation.box([6, 0.05, 3])   # thin panel, zero-ish thickness
        wing.apply_translation([x, 0, 0])
        scene.add_geometry(wing, node_name=f"wing_{'l' if x < 0 else 'r'}")
    scene.add_geometry(trimesh.creation.box([30, 30, 30]), node_name="hull_collision")
    scene.add_geometry(trimesh.creation.icosphere(), node_name="hull_lod2")
    scene.export(str(path))
    return path


@pytest.fixture
def glb(tmp_path):
    return make_ship_glb(tmp_path / "ship.glb")


EXCL = [r"(?i)lod[1-9]", r"(?i)collision"]


def test_solid_is_watertight_scaled_and_on_bed(glb, tmp_path):
    opts = printprep.PrintOptions(size_mm=100, mode="solid", voxel_mm=0.5, exclude_nodes=EXCL)
    rep = printprep.prepare(glb, tmp_path / "out", opts, log=lambda *_: None)
    m = trimesh.load(rep["files"][0], force="mesh")
    assert rep["watertight"] and m.is_watertight
    assert abs(max(m.extents) - 100) < 2.5          # longest side ~ target (excluded 30m box ignored)
    assert abs(m.bounds[0][2]) < 1e-6               # sits on the bed
    assert m.extents[1] > m.extents[2]              # Y-up converted: length lies flat, not standing up
    assert rep["files"][0].endswith(".3mf")


def test_parts_stl(glb, tmp_path):
    opts = printprep.PrintOptions(size_mm=80, mode="parts", format="stl", exclude_nodes=EXCL)
    rep = printprep.prepare(glb, tmp_path / "kit", opts, log=lambda *_: None)
    assert rep["bodies"] == 3 and len(rep["files"]) == 3
    assert all(trimesh.load(f).faces.shape[0] > 0 for f in rep["files"])


def test_voxel_cap(glb, tmp_path):
    opts = printprep.PrintOptions(size_mm=100, voxel_mm=0.05, max_voxels=2_000_000, exclude_nodes=EXCL, format="stl")
    rep = printprep.prepare(glb, tmp_path / "capped", opts, log=lambda *_: None)
    assert rep["voxel_mm"] > 0.05 and rep["watertight"]


def test_everything_excluded(glb, tmp_path):
    opts = printprep.PrintOptions(exclude_nodes=[".*"])
    with pytest.raises(ValueError):
        printprep.prepare(glb, tmp_path / "x", opts, log=lambda *_: None)


def make_gunship_glb(path):
    """Box hull 10 x 4 x 2 m with a 2 cm antenna (1.5 m tall) and a 4 cm gun barrel (3 m long), Y-up."""
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box([4, 2, 10]), node_name="hull")
    ant = trimesh.creation.cylinder(radius=0.01, height=1.5)          # along z -> rotate to Y-up vertical
    ant.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    ant.apply_translation([0, 1.0 + 0.75, 2])
    scene.add_geometry(ant, node_name="antenna")
    barrel = trimesh.creation.cylinder(radius=0.02, height=3)        # along z = ship length
    barrel.apply_translation([1.5, 0, 5 + 1.5 - 0.2])
    scene.add_geometry(barrel, node_name="gun_barrel")
    scene.export(str(path))
    return path


def _section_width(mesh, z, near_xy):
    """Width of the cross-section at height z closest to the given (x, y)."""
    sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    assert sec is not None
    best = None
    for ent in sec.discrete:
        c = ent[:, :2].mean(axis=0)
        d = np.linalg.norm(c - near_xy)
        if best is None or d < best[0]:
            best = (d, ent[:, :2].max(axis=0) - ent[:, :2].min(axis=0))
    return best[1]


def test_thin_antenna_is_thickened_hull_edges_are_not(tmp_path):
    glb = make_gunship_glb(tmp_path / "gun.glb")
    base = dict(size_mm=100, mode="solid", voxel_mm=0.2, smooth=False, format="stl")
    thin = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(thicken=False, **base), log=lambda *_: None)
    thick = printprep.prepare(glb, tmp_path / "b", printprep.PrintOptions(nozzle_mm=0.4, min_feature_nozzles=3, **base),
                              log=lambda *_: None)
    assert thick["thickened"] >= 2 and thick["watertight"]
    m = trimesh.load(thick["files"][0], force="mesh")
    # antenna: 0.2 mm at this scale (would vanish), now at least ~1.2 mm across
    top = m.bounds[1][2] - 3
    w = _section_width(m, top, np.array([m.centroid[0], m.centroid[1]]))
    assert min(w) >= 1.0, w
    # the box hull itself barely changes (edges are not inflated)
    hull_only = trimesh.load(thin["files"][0], force="mesh")
    assert abs(m.volume - hull_only.volume) / hull_only.volume < 0.03


def test_a_cage_of_thin_cables_gets_each_cable_thickened():
    """Two cables strung from a tail tip back to a ring (the Stingray's tail) form one
    thin feature that isn't a rod as a whole; each straight cable still gets thickened."""
    g = printprep.Grid(np.zeros(3), np.array([40.0, 16.0, 10.0]), 0.2, 1)
    g.v[0:25, 20:60, 10:40] = True                 # the hull the cage hangs off
    n = 140
    for y_end in (10, 70):                         # two cables, 1 voxel thick, fanning out
        for i in range(n):
            x = 25 + i
            y = int(round(40 + (y_end - 40) * (1 - i / (n - 1))))
            g.v[x, y, 25] = True
    g.v[60, 14:67, 25] = True                      # a thin ring tying them together
    before = g.v.copy()
    r = printprep.thicken_thin_features(g, 1.2, log=lambda *_: None)
    assert r["thickened"] >= 1
    # halfway along, each cable is now about 1.2 mm (6 voxels) across instead of 1 voxel
    for y in (int(round(40 + (10 - 40) * 0.5)), int(round(40 + (70 - 40) * 0.5))):
        col = g.v[25 + n // 2, y - 6:y + 7, 25]
        assert col.sum() >= 5, col
    assert g.v[before].all()                       # nothing removed


def test_a_cable_beside_a_pole_stays_apart_from_it():
    """A cable running close beside a thick pole (a tail cable near the tail spike)
    gets thicker on its open side but leaves the gap to the pole open, and growing it
    raises no lump on the pole."""
    g = printprep.Grid(np.zeros(3), np.array([40.0, 12.0, 12.0]), 0.2, 1)
    g.v[0:200, 20:36, 20:36] = True                # the pole, 3.2 mm thick
    g.v[0:20, 36:60, 20:36] = True                 # a ring at one end holding the cable
    g.v[20:180, 39, 28] = True                     # the cable, 2 voxels clear of the pole
    before = g.v.copy()
    printprep.thicken_thin_features(g, 1.2, log=lambda *_: None)
    assert g.v[before].all()                       # nothing removed
    mid = slice(60, 150)
    assert not g.v[mid, 36:38, :].any()            # the gap to the pole is still open
    assert g.v[mid, 40, 28].all()                  # and the cable grew

    def solid(idx):                                # inside the exact rods, where they're added
        p = g.origin + (np.asarray(idx, float) + 0.5) * g.pitch
        return any(f(np.array([[p[0]]]), np.array([[p[1]]]), p[2])[0, 0] < 0
                   for lo, hi, f in g.add_local if np.all(p >= lo) and np.all(p <= hi))
    assert solid((100, 40.5, 28)) and solid((100, 39, 29.5))     # round, about 0.8 mm across
    assert not solid((100, 37, 28))                              # but not reaching the pole


def test_a_bent_hose_grows_but_a_small_plate_is_no_rod():
    """A thin hose in a bow off the hull gets thicker all along. A plate as small as a winglet
    has a center line too, but growing it around that is a lump on both of its faces."""
    def thickened(shape):
        g = printprep.Grid(np.zeros(3), np.array([24.0, 16.0, 12.0]), 0.2, 1)
        g.v[:, 10:60, 5:20] = True                  # the hull
        g.v[tuple(np.asarray(shape).T)] = True
        before = g.v.copy()
        r = printprep.thicken_thin_features(g, 1.6, log=lambda *_: None)
        assert g.v[before].all()
        return r["thickened"], len(g.add_local), g.v & ~before, g.v
    at = np.linspace(0, np.pi, 300)
    bow = np.c_[40 + 25 * np.cos(at), np.full(300, 40), 20 + 14 * np.sin(at)].round().astype(int)
    many, _, _, v = thickened(bow)
    assert many == 1
    assert v[40, 37:44, 34].all() and v[40, 40, 31:38].all()        # the top of the bow: 1.4 mm or more
    for wide, tall, thick, slope in ((20, 30, 2, 0), (18, 40, 1, 0.8), (20, 30, 3, 0.5)):
        plate = [(75 + x, 40 + y, z) for x in range(wide) for y in range(thick) for z in range(20, 20 + tall - int(slope * x))]
        many, rods, new, _ = thickened(plate)
        assert many == 0 and rods == 0 and not new.any()
    lip = [(x, int(round(40 + 8 * np.sin(np.pi * k / 40))) + y, 20 + k) for x in range(60, 80) for y in range(2) for k in range(40)]
    assert thickened(lip)[0] == 0                   # bent like the lip of an intake


def test_peg_stand_and_socket(tmp_path):
    glb = make_gunship_glb(tmp_path / "gun.glb")
    opts = printprep.PrintOptions(size_mm=100, voxel_mm=0.3, stand="peg", stand_height_mm=25, format="3mf")
    rep = printprep.prepare(glb, tmp_path / "s", opts, log=lambda *_: None)
    assert rep["bodies"] == 2 and rep["watertight"]
    scene = trimesh.load(rep["files"][0], force="scene")
    meshes = sorted(scene.dump(), key=lambda m: m.volume)
    stand = meshes[0] if meshes[0].extents[2] > 25 else meshes[1]
    assert stand.extents[2] > 25 + 4                       # base + post + peg
    no_stand = printprep.prepare(glb, tmp_path / "n", printprep.PrintOptions(size_mm=100, voxel_mm=0.3),
                                 log=lambda *_: None)
    model = [m for m in meshes if m is not stand][0]
    single = trimesh.load(no_stand["files"][0], force="mesh")
    assert model.volume < single.volume - 20                # socket cut into the model (mm^3)


@pytest.mark.parametrize("size, voxel, smooth", [(100, 0.2, True), (300, 0.5, True), (150, 0.25, False)])
def test_the_socket_leaves_the_pin_a_snug_fit(size, voxel, smooth):
    hull = trimesh.creation.box((size, size / 4, size / 8))
    g = printprep.Grid(*hull.bounds, voxel, pad=3)
    g.v[3:-4, 3:-4, 3:-4] = True
    s = printprep.plan_stand(g, printprep.PrintOptions(size_mm=size, stand="peg"), log=lambda *_: None)
    printprep.cut_socket(g, s)
    model = g.to_mesh(smooth, [("hull", hull)], log=lambda *_: None)
    stand = printprep.make_stand_mesh(s, 30, peg=True)

    def radii(mesh, z):         # beside the ridges, where the socket is round
        v = mesh.section(plane_origin=[s.x, s.y, z], plane_normal=[0, 0, 1]).vertices - [s.x, s.y, z]
        d = np.hypot(v[:, 0], v[:, 1])[np.abs(v[:, 0]) < np.abs(v[:, 1])]
        return d[d < s.post_r]
    pin = radii(stand, s.base_t + 30 + s.peg_depth / 2)
    socket = radii(model, s.top_z + s.peg_depth / 2)
    # plain voxels are only as round as their size
    slack = 0.03 if smooth else voxel / 2
    assert abs(socket.mean() - pin.max() - printprep.socket_gap(0.4)) < slack
    assert socket.min() > pin.max() + 0.05                  # and it goes in all around


def _slab_stand(thick, voxel=0.25, size=200, **opts):
    """A slab on a stand: spec, model, stand and the socket's distance function, all with the
    middle of the socket's mouth at 0."""
    hull = trimesh.creation.box((size, 60, thick))
    g = printprep.Grid(*hull.bounds, voxel, pad=3)
    g.v[3:-4, 3:-4, 3:-4] = True
    s = printprep.plan_stand(g, printprep.PrintOptions(size_mm=size, stand="peg", **opts), log=lambda *_: None)
    printprep.cut_socket(g, s)
    model = g.to_mesh(True, [("hull", hull)], log=lambda *_: None)
    model.apply_translation([-s.x, -s.y, -s.top_z])
    stand = printprep.make_stand_mesh(s, 30, peg=True)
    stand.apply_translation([-s.x, -s.y, -s.base_t - 30])
    return s, model, stand, lambda at: g.cut_sdf[0](at[:, 0] + s.x, at[:, 1] + s.y, at[:, 2] + s.top_z)


def _level_ceiling(s, model, up):
    """Area inside the socket that is flatter than 45 degrees and faces down in the print."""
    c = model.triangles_center
    inside = (np.hypot(c[:, 0], c[:, 1]) < s.post_r + 1) & (c[:, 2] > 0.5) & (c[:, 2] < min(s.reach + 0.5, model.bounds[1][2] - 0.6))
    return model.area_faces[inside & (model.face_normals @ up < -0.85)].sum()


@pytest.mark.parametrize("thick", [9, 14, 40])
def test_the_socket_has_no_flat_roof(thick):
    # or the slicer fills it with support, and the pin doesn't go in
    s, model, _, _ = _slab_stand(thick)
    assert _level_ceiling(s, model, np.array([0, 0, 1])) < 0.5
    for up in ([1, 0, 0], [-1, 0, 0]):                  # nose up, nose down: only the cut off tip
        assert _level_ceiling(s, model, np.array(up)) < 0.6 * s.peg_depth
    assert model.is_watertight and model.bounds[1][2] > s.reach + 0.8      # it doesn't come out on top


@pytest.mark.parametrize("thick, tilt", [(9, 0), (14, 0), (40, 0), (14, 20), (40, 20)])
def test_the_pin_goes_all_the_way_into_its_socket(thick, tilt):
    s, model, stand, socket = _slab_stand(thick, tilt_deg=tilt, pieces="turrets")
    pin = stand.vertices[stand.vertices[:, 2] > 0.5]
    assert len(pin) and pin[:, 2].max() > 0.6 * min(s.peg_depth, thick - 1)
    points = np.vstack([pin, trimesh.sample.sample_surface(stand, 40000, seed=1)[0]])
    points = points[points[:, 2] > 0.5]
    assert socket(points).max() < -0.95 * s.clearance       # that far from the socket's walls
    # and the model has its walls where the socket says
    v = model.vertices[(np.hypot(*model.vertices[:, :2].T) < s.post_r) & (model.vertices[:, 2] > 0.5)
                       & (model.vertices[:, 2] < min(s.reach + 0.5, model.bounds[1][2] - 0.6))]
    assert len(v) > 100 and np.quantile(np.abs(socket(v)), 0.98) < 0.06


def test_the_socket_suits_the_way_the_ship_prints():
    def plan(**opts):
        return _slab_stand(40, 0.5, **opts)[0]
    loose = plan()                                      # turned in the slicer: any way up
    assert loose.roof and loose.clearance == printprep.socket_gap(0.4)
    flat = plan(pieces="turrets")                       # upright holes print tighter
    assert flat.roof and flat.clearance > loose.clearance
    leaning = plan(pieces="turrets", tilt_deg=20)       # the roof stands upright in the print
    assert leaning.up[2] == pytest.approx(np.cos(np.radians(20)))
    for pose in ("nose_up", "nose_up_45", "nose_down_45"):
        s = plan(pieces="turrets", print_pose=pose)
        assert s.roof is None and s.clearance == loose.clearance


def test_a_bigger_nozzle_gets_more_play():
    assert printprep.socket_gap(0.2) < printprep.socket_gap(0.4) < printprep.socket_gap(0.8) < 0.35


def test_rect_stand_with_text_plate(tmp_path):
    glb = make_gunship_glb(tmp_path / "gun.glb")
    base = dict(size_mm=100, voxel_mm=0.3, stand="peg", stand_height_mm=20, stand_shape="rect", format="3mf")
    rep = printprep.prepare(glb, tmp_path / "t", printprep.PrintOptions(**base, stand_text="GUNSHIP 01"),
                            log=lambda *_: None)
    assert rep["bodies"] == 2 and rep["watertight"]
    stand = min(trimesh.load(rep["files"][0], force="scene").dump(), key=lambda m: m.volume)
    dash = printprep.prepare(glb, tmp_path / "d", printprep.PrintOptions(**base, stand_text="-"), log=lambda *_: None)
    dash_stand = min(trimesh.load(dash["files"][0], force="scene").dump(), key=lambda m: m.volume)
    plain = printprep.prepare(glb, tmp_path / "p", printprep.PrintOptions(**base), log=lambda *_: None)
    plain_stand = min(trimesh.load(plain["files"][0], force="scene").dump(), key=lambda m: m.volume)
    ex, ey = stand.extents[:2]
    assert abs(ex - ey) > 5                                   # rectangular, not round
    assert stand.extents[2] > plain_stand.extents[2] + 3      # taller plinth to carry the bevelled plate

    def front_profile(m):  # slice halfway up the plinth's bevelled front face
        z0 = m.bounds[0][2]
        sec = m.section(plane_origin=[0, 0, z0 + 6.0], plane_normal=[0, 0, 1])
        return sec.length
    # raised letters on the bevel make the slice outline far longer than a single dash does
    assert front_profile(stand) > front_profile(dash_stand) + 10


def test_attached_stand_and_hollow(tmp_path):
    glb = make_gunship_glb(tmp_path / "gun.glb")
    rep = printprep.prepare(glb, tmp_path / "t", printprep.PrintOptions(
        size_mm=80, voxel_mm=0.4, stand="attached", stand_height_mm=20, hollow_mm=2, format="stl"),
        log=lambda *_: None)
    m = trimesh.load(rep["files"][0], force="mesh")
    assert rep["bodies"] == 1 and m.is_watertight
    assert m.extents[2] > 20 + 4                            # model raised on its post
    assert m.body_count >= 1


def test_overrides_and_analyze(tmp_path):
    glb = make_gunship_glb(tmp_path / "gun.glb")
    opts = printprep.PrintOptions(size_mm=100)
    info = printprep.analyze(glb, opts)
    names = {d["name"] for d in info["slender"]}
    assert {"antenna", "gun_barrel"} <= names
    opts = printprep.PrintOptions(size_mm=100, mode="parts", format="stl", part_overrides={
        "antenna": {"action": "remove"}, "gun_barrel": {"action": "thicken", "mm": 2.0}})
    rep = printprep.prepare(glb, tmp_path / "k", opts, log=lambda *_: None)
    assert rep["bodies"] == 2
    barrel = trimesh.load([f for f in rep["files"] if "gun_barrel" in f][0])
    assert sorted(barrel.extents)[1] >= 1.9


def test_parts_mode_auto_thickens_and_obj_ply(tmp_path):
    glb = make_gunship_glb(tmp_path / "gun.glb")
    rep = printprep.prepare(glb, tmp_path / "o", printprep.PrintOptions(size_mm=100, mode="parts", format="obj"),
                            log=lambda *_: None)
    assert rep["thickened"] == 2 and rep["files"][0].endswith(".obj")
    rep = printprep.prepare(glb, tmp_path / "p", printprep.PrintOptions(size_mm=100, voxel_mm=0.4, format="ply"),
                            log=lambda *_: None)
    assert trimesh.load(rep["files"][0]).is_watertight


def test_unused_shared_vertices_do_not_become_geometry():
    """glTF parts can share one vertex buffer; vertices a part's faces don't use must not
    turn into voxels (they used to scatter noise over the whole model)."""
    box = trimesh.creation.box([2, 2, 2])
    far = np.array([[50.0, 50.0, 50.0], [-50.0, -50.0, -50.0]])
    part = trimesh.Trimesh(np.vstack([box.vertices, far]), box.faces, process=False)
    pts = printprep._surface_points(part, 0.5)
    assert np.all(np.abs(pts) <= 1.0 + 1e-9)


def test_sloped_surfaces_are_flat_not_stair_stepped(tmp_path):
    import math
    wing = trimesh.creation.box([8, 0.4, 4])
    wing.apply_transform(trimesh.transformations.rotation_matrix(math.radians(7), [0, 0, 1]))
    trimesh.Scene({"wing": wing}).export(str(tmp_path / "w.glb"))
    rep = printprep.prepare(tmp_path / "w.glb", tmp_path / "w", printprep.PrintOptions(size_mm=60, voxel_mm=0.3, format="stl",
                            thicken=False), log=lambda *_: None)
    m = trimesh.load(rep["files"][0])
    # the slab's top is one flat sheet; voxel steps would turn it 20-45 degrees every so often
    top = m.face_normals[:, 2] > 0.7
    n, area = m.face_normals[top], m.area_faces[top]
    mean = (n * area[:, None]).sum(axis=0) / area.sum()
    off = np.degrees(np.arccos(np.clip(n @ (mean / np.linalg.norm(mean)), -1, 1)))
    assert area[off < 0.5].sum() > 0.93 * area.sum(), "all but its rounded rim"
    assert m.is_watertight


def _plate_picture(s, px_mm=20.0):
    """The plate's layout as a picture: (raised, px per mm, STAND_PARTS number)."""
    from PIL import Image
    plate = printprep._plate_layout(s)
    lab = np.zeros((round(plate.h * px_mm), round(plate.w * px_mm)), np.uint8)
    for it in plate.items:
        x, y, w, h = (round(v * px_mm) for v in (it.x, it.y, it.w, it.h))
        on = np.asarray(Image.fromarray(it.image).resize((w, h), Image.LANCZOS)) > 127
        lab[y:y + h, x:x + w][on] = printprep.STAND_PARTS.index(it.part)
    return lab > 0, px_mm, lab


def test_plate_second_line_and_logo(tmp_path):
    """Two lines (the second smaller) and an embossed logo beside them."""
    from PIL import Image, ImageDraw
    logo = tmp_path / "logo.png"
    im = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(im).polygon([(100, 10), (190, 190), (10, 190)], fill=255)  # a solid triangle
    im.save(logo)
    s = printprep.StandSpec(0, 0, 10, 4, 2, 5, 30)
    printprep._plan_rect(s, 150, 120, "GUNSHIP 01")
    one_line_t = s.base_t
    one = _plate_picture(s)[0]
    printprep._plan_rect(s, 150, 120, "GUNSHIP 01", "Second line", str(logo))
    assert s.base_t > one_line_t                       # a taller face for two lines
    two = _plate_picture(s)[0]
    rows = np.where(two.any(axis=1))[0]
    assert two.shape[1] > one.shape[1] * 0.9 and len(rows) > 10
    # the logo sits on the left: the leftmost columns hold the triangle's wide base
    left = two[:, : two.shape[1] // 6]
    assert left.sum() > 0.2 * left.size * 0.5
    # a logo alone is a plate too
    printprep._plan_rect(s, 150, 120, "", "", str(logo))
    assert printprep._has_plate(s) and printprep._plate_layout(s) is not None
    # and it all prints watertight
    glb = make_gunship_glb(tmp_path / "gun.glb")
    rep = printprep.prepare(glb, tmp_path / "t", printprep.PrintOptions(
        size_mm=100, voxel_mm=0.3, stand="peg", stand_height_mm=20, stand_shape="rect", format="3mf",
        stand_text="GUNSHIP 01", stand_text2="Second line", stand_logo=str(logo)), log=lambda *_: None)
    assert rep["bodies"] == 2 and rep["watertight"]


def test_logo_symbol_is_cut_above_the_wordmark():
    from scsandbox import logos
    m = np.zeros((100, 120), bool)
    m[5:60, 30:90] = True     # the symbol
    m[80:90, 10:110] = True   # the wordmark below it
    m[20:30, 112:118] = True  # a small mark off to the side (dropped)
    cut = logos.symbol(m)
    assert cut.shape == (55, 60) and cut.all()


def test_makers_without_a_branding_logo_still_get_one(tmp_path, monkeypatch):
    """Crusader's Branding folder only has a ship's name; its logo is elsewhere, also when
    an older version saved the logo list. A picture's logo is cut out by its alpha."""
    from PIL import Image

    from scsandbox import catalog, logos
    monkeypatch.setattr(catalog, "build_dir", lambda install: tmp_path)
    (tmp_path / "logos").mkdir()
    (tmp_path / "logos" / "catalog.json").write_text('{"AEGS": "Data/Textures/Branding/AEGS/a.dds"}')
    flat_white = np.full((100, 100, 4), 255, np.uint8)
    flat_white[..., 3] = 0
    flat_white[20:70, 30:80, 3] = 255

    def decode(settings, command, install, input, out):
        assert "crusader" in input
        Image.fromarray(flat_white).save(out)
    monkeypatch.setattr(logos.tools, "run", decode)
    assert {"AEGS", "CRUS", "ESPR", "XNAA"} <= {c["code"] for c in logos.choices(None, {})}
    cut = np.asarray(Image.open(logos.mask_for(None, {}, "CRUS")))
    assert cut.shape == (50, 50) and (cut == 255).all()

    # the best file is gone after a game update: the next one is used
    def moved(settings, command, install, input, out):
        if "Adverts" in input:
            raise logos.tools.ToolError("not found")
        Image.fromarray(flat_white).save(out)
    monkeypatch.setattr(logos.tools, "run", moved)
    assert "Esperia_256" in logos.mask_for(None, {}, "ESPR").name
    assert logos.mask_for(None, {}, "VNCL") is None

    flat_white[..., :3] = 0          # a stencil: the logo in the colors, alpha empty
    flat_white[10:40, 10:40, 1] = 200
    flat_white[..., 3] = 0
    assert (logos.ink(flat_white) > 96).sum() == 900
    soft = np.full((2, 1, 4), 150, np.uint8)   # an edge soft in both keeps its width
    soft[1] = 0
    assert logos.ink(soft)[0, 0] == 150


def test_maker_code_of_a_record():
    from scsandbox import catalog
    assert catalog.maker_code("CRUS_Starfighter_Inferno") == "CRUS"
    assert catalog.maker_code("RSI_Constellation_Andromeda") == "RSI"
    assert catalog.maker_code("bed_bunk") == "" and catalog.maker_code("Door") == ""


def test_socket_is_full_depth_on_a_tilted_model(tmp_path, monkeypatch):
    """A tilted display angle puts the socket into a sloped underside. Its depth used to
    be measured from the lowest point of the mouth, so at 45 degrees the far side was
    only ~1 mm deep and the socket was easy to miss; the skin fitted over inner decks
    could also refill it. Now a slice part-way up the socket cuts a complete wall."""
    glb = tmp_path / "slab.glb"  # hull with an inner deck crossing the socket's column
    deck = trimesh.creation.box((3.6, 0.01, 9.6))
    deck.apply_translation([0, -0.15, 0])
    trimesh.Scene({"hull": trimesh.creation.box((4, 0.8, 10)), "deck": deck}).export(glb)
    seen = {}
    plan, layout = printprep.plan_stand, printprep._layout

    def spy_plan(g, o, *args, **more):
        seen["spec"] = plan(g, o, *args, **more)
        return seen["spec"]

    def spy_layout(bodies):
        before = bodies[0][1].bounds[0].copy()
        layout(bodies)
        seen["shift"] = bodies[0][1].bounds[0] - before

    monkeypatch.setattr(printprep, "plan_stand", spy_plan)
    monkeypatch.setattr(printprep, "_layout", spy_layout)
    opts = printprep.PrintOptions(size_mm=300, voxel_mm=0.5, stand="peg", tilt_deg=50, format="stl",
                                  thicken=False)
    rep = printprep.prepare(glb, tmp_path / "s", opts, log=lambda *_: None)
    model = trimesh.load(next(f for f in rep["files"] if "model" in f), force="mesh")
    sp, sh = seen["spec"], seen["shift"]
    cx, cy = sp.x + sh[0], sp.y + sh[1]
    mouth_top = sp.top_z + sh[2]  # the highest point of the underside around the socket
    r = sp.peg_r + sp.clearance
    # the ridges toward the nose and the tail are no part of the circle
    for dz in (1.0, sp.peg_depth / 2, sp.peg_depth - 1.0):  # a complete wall all the way up
        sec = model.section(plane_origin=[cx, cy, mouth_top + dz], plane_normal=[0, 0, 1])
        d = np.hypot(sec.vertices[:, 0] - cx, sec.vertices[:, 1] - cy)
        wall = sec.vertices[np.abs(d - r) < 0.6]
        ang = np.sort(np.degrees(np.arctan2(wall[:, 1] - cy, wall[:, 0] - cx)))
        ang = np.sort(np.concatenate([ang, np.arange(-45, 46, 5), np.arange(135, 226, 5) % 360 - 360 * (np.arange(135, 226, 5) > 180)]))
        gaps = np.diff(np.concatenate([ang, ang[:1] + 360]))
        assert len(wall) > 20 and gaps.max() < 30, (dz, gaps.max() if len(ang) else None)


def _named_glb(path, parts, parent=None):
    sc = trimesh.Scene()
    for i, (name, mat) in enumerate(parts):
        box = trimesh.creation.box((1, 1, 1))
        box.apply_translation([i * 2.0, 0, 0])
        box.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(name=mat))
        under = (parent or {}).get(name)
        sc.add_geometry(box, node_name=name, geom_name=name, **({"parent_node_name": under} if under else {}))
    sc.export(path)
    return path


def test_real_helper_geometry_and_breakable_wing_sections_kept(tmp_path):
    """Hull panels hanging on helper nodes (Eclipse canopy frame, bay doors, nose panels)
    and the detachable wing sections (*_2D_dmg, *_broken) are part of the ship."""
    glb = _named_glb(tmp_path / "s.glb", [
        ("hull", "ship_paint"), ("wing_left_2D_dmg_f72800", "ship_paint"),
        ("wing_right_broken_fb38d8", "ship_paint"), ("helper_canopy_rotation_01", "ship_paint_grey"),
        ("helper_pivot", "helper_mtl"), ("hull_proxy", "ship_paint")])
    names = {n for n, _ in printprep.load_parts(glb, [r"(?i)helper", r"(?i)proxy"]) if not n.endswith("_glass")}
    assert names == {"hull", "helper_canopy_rotation_01", "wing_left_2D_dmg_f72800", "wing_right_broken_fb38d8"}, names


def test_canopy_with_glass_material_gets_no_convex_fill(tmp_path):
    glb = _named_glb(tmp_path / "c.glb", [("hull", "paint"), ("cockpit_canopy", "paint"),
                                          ("cockpit_canopy_6", "mtl_glass_exterior_012")],
                     parent={"cockpit_canopy_6": "cockpit_canopy"})
    names = [n for n, _ in printprep.load_parts(glb, [])]
    assert not any(n.endswith("_glass") for n in names), names


def test_scale_sets_the_size_and_tilt_keeps_it(glb, tmp_path):
    """1:100 of a 14 m wingspan is 140 mm, whatever the display angle."""
    real = printprep.measure(glb, EXCL)
    assert abs(real["longest_m"] - 14) < 0.1
    q = lambda *_: None  # noqa: E731
    rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(scale=100, size_mm=50, mode="parts",
                            format="stl", exclude_nodes=EXCL), log=q)
    assert rep["scale"] == "1:100" and abs(max(rep["size_mm"]) - 140) < 1 and abs(rep["longest_mm"] - 140) < 1
    assert abs(max(rep["real_m"]) - 14) < 0.1
    tilted = printprep.prepare(glb, tmp_path / "b", printprep.PrintOptions(scale=100, tilt_deg=20, mode="parts",
                               format="stl", exclude_nodes=EXCL), log=q)
    assert tilted["scale"] == "1:100"
    assert printprep.file_tag(printprep.PrintOptions(scale=12.5)) == "1-12_5"
    assert printprep.file_tag(printprep.PrintOptions(size_mm=150)) == "150mm"


def test_a_gun_beside_its_turret_is_joined_to_the_model():
    """A barrel held by a gimbal the game leaves out fuses as its own shell; it gets a
    strut to the body. Something far away is left alone."""
    from scipy import ndimage
    g = printprep.Grid([0, 0, 0], [40, 20, 20], 0.2, pad=2)
    g.v[20:120, 20:80, 20:80] = True        # turret / hull
    g.v[125:180, 45:55, 45:55] = True       # barrel 1 mm off its front
    g.v[20:30, 20:30, 102:110] = True       # a piece 4.4 mm away
    assert ndimage.label(g.v)[1] == 3
    assert printprep.connect_pieces(g, 1.2, 3.0, log=lambda *_: None) == 1
    labels, n = ndimage.label(g.v)
    assert n == 2 and labels[150, 50, 50] == labels[60, 50, 50]
    assert not g.v[190:, :, :].any()        # the strut doesn't poke out past the barrel's end


def test_stand_peg_stays_off_a_fin_and_can_be_moved():
    """The Stingray's bottom fin hangs under its center of mass: the post must not go
    through it, and the user can move the peg along the ship."""
    # posed nose-right: the ship's length runs along x, its right side toward -y
    g = printprep.Grid([0, 0, 0], [120, 60, 30], 0.5, pad=2)
    g.v[20:220, 10:110, 30:50] = True       # belly slab, 10 mm thick
    g.v[80:160, 58:62, 6:30] = True         # thin fin hanging 12 mm under the middle
    opts = printprep.PrintOptions(size_mm=120, stand="peg")
    s = printprep.plan_stand(g, opts, log=lambda *_: None)
    fin_y = g.origin[1] + 60 * g.pitch
    assert abs(s.y - fin_y) > s.post_r + 0.5          # the post clears the fin
    assert s.top_z > g.origin[2] + 25 * g.pitch       # it meets the belly, not the fin's edge
    moved = printprep.plan_stand(g, printprep.PrintOptions(size_mm=120, stand="peg", stand_forward_mm=-30),
                                 log=lambda *_: None)
    assert moved.x < s.x - 20                         # toward the tail
    right = printprep.plan_stand(g, printprep.PrintOptions(size_mm=120, stand="peg", stand_side_mm=15),
                                 log=lambda *_: None)
    assert right.y < s.y                              # toward the right wing (the stand's front)


@pytest.mark.parametrize("posts", [1, 2])
def test_an_incline_or_tilt_leaves_the_peg_near_the_balance_point(tmp_path, posts):
    """From 10 to 15 degrees of incline the Asgard's peg went 65 mm along the hull and 42 mm to
    the side: no flat belly was flat enough once it sloped, but the chamfers at its edges were."""
    wide, half = np.array([[-15, -4], [-9, -10], [9, -10], [15, -4], [15, 6], [-15, 6]]) / 10, 4.0
    hull = trimesh.convex.convex_hull([[x, y, z] for x, y in wide for z in (-half, half)])
    glb = tmp_path / "ship.glb"
    trimesh.Scene(hull).export(glb)
    last = None
    for incline, tilt in ((0, 20), (5, 20), (10, 20), (15, 20), (20, 20), (30, 20)):
        opts = printprep.PrintOptions(size_mm=200, stand="peg", tilt_deg=incline, roll_deg=tilt, stand_posts=posts)
        spots = np.array(sorted(printprep.stand_spots(glb, opts), key=lambda p: p[2])) * 200 / 8     # mm
        assert last is None or np.abs(spots - last).max() < 8
        last = spots


def _slab(fin=False):
    g = printprep.Grid([0, 0, 0], [120, 60, 30], 0.5, pad=2)
    g.v[20:220, 10:110, 30:50] = True
    if fin:
        g.v[80:160, 58:62, 6:30] = True     # hangs 12 mm under the middle
    return g


@pytest.mark.parametrize("fin", [False, True])
def test_the_peg_moves_as_far_as_it_is_told(fin):
    """A spot the app didn't like made it look for a better one, often the one it came from."""
    def at(forward=0.0, side=0.0):
        s = printprep.plan_stand(_slab(fin), printprep.PrintOptions(size_mm=120, stand="peg", stand_forward_mm=forward,
                                                                    stand_side_mm=side), log=lambda *_: None)
        return np.array([s.x, s.y]), s
    home, s = at()
    assert s.in_way == 0
    for forward, side in ((1, 0), (2, 0), (-6, 0), (0, 2), (0, -3), (10, 4)):
        assert np.allclose(at(forward, side)[0] - home, (forward, -side), atol=0.3)
    if fin:
        beside = at(side=home[1] - (_slab().origin[1] + 60 * 0.5) - 3)[1]       # right next to the fin
        assert beside.in_way > 10


def test_a_peg_moved_off_the_hull_stays_on_it():
    said = []
    s = printprep.plan_stand(_slab(), printprep.PrintOptions(size_mm=120, stand="peg", stand_forward_mm=300), said.append)
    assert s.x > 100 and s.peg_depth > 4 and any("thick enough" in m for m in said)


@pytest.mark.parametrize("more", [{"stand_shape": "rect", "stand_text": "ASGARD"}, {"stand_shape": "rect"}, {"stand_shape": "round"}])
def test_the_base_reaches_under_the_balance_point(more):
    """The Asgard's was 9 mm from the back edge and 72 mm up, which is easy to tip over."""
    g, said = _slab(), []
    opts = printprep.PrintOptions(size_mm=120, stand="peg", **more)
    plain = printprep.plan_stand(g, opts, log=lambda *_: None)
    opts.stand_side_mm = 22         # toward the stand's front: the ship's weight is behind the post
    s = printprep.plan_stand(g, opts, said.append)
    height = opts.stand_height_mm + s.base_t + 5        # the slab's middle is 5 mm up
    assert s.balance > 0.24 * height and not s.tippy and not said
    x0, x1, y0, y1 = printprep._base_box(s)
    if s.shape == "rect":
        assert s.base_d > plain.base_d and y0 + s.text_band < s.y - s.post_r    # the post stays behind the bevel
    assert x0 < s.x - s.post_r and x1 > s.x + s.post_r and y0 < s.y - s.post_r
    mesh = printprep.make_stand_mesh(s, opts.stand_height_mm, True)
    assert mesh.is_watertight and mesh.body_count == 1
    # a size of the user's own stays, with a warning
    own = printprep.replace(opts, stand_base_w_mm=50, stand_base_d_mm=40)
    s = printprep.plan_stand(g, own, said.append)
    assert s.middle is None and (s.tippy or s.balance < 0) and said


def _belly(rail_mm=0.0):
    """A flat hull, 200 x 60 x 24 mm at its printed size; with rails along the middle of its belly."""
    boxes = [trimesh.creation.box((6, 2.4, 20), trimesh.transformations.translation_matrix([0, 1.2, 0]))]
    for x in (-0.55, 0.55):
        if rail_mm:
            boxes.append(trimesh.creation.box((0.15, rail_mm / 10 + 0.5, 20),
                                              trimesh.transformations.translation_matrix([x, 0.25 - rail_mm / 20, 0])))
    return trimesh.Scene(boxes)


@pytest.mark.parametrize("posts", [1, 2])
@pytest.mark.parametrize("incline, tilt", [(0, 0), (15, 20), (-30, 0)])
def test_a_post_ends_along_the_slope_of_the_hull(tmp_path, incline, tilt, posts):
    """Cut off flat, the Asgard's post met the hull 5.7 mm early at an incline of 15 and a tilt of
    20 degrees, and its 10 mm pin went in about half way."""
    glb = tmp_path / "ship.glb"
    _belly().export(glb)
    opts = printprep.PrintOptions(size_mm=200, stand="peg", tilt_deg=incline, roll_deg=tilt, stand_posts=posts)
    parts = printprep.load_parts(glb, [])
    _, move = printprep._orient_and_scale(parts, 200, incline, 0, tilt)
    s, _ = printprep._shown_stand(parts, opts)
    m = printprep.make_stand_mesh(s, opts.stand_height_mm, True)
    assert m.is_watertight and m.body_count == 1
    v = m.vertices + [0, 0, s.top_z - opts.stand_height_mm - s.base_t]
    under = trimesh.transform_points(v, np.linalg.inv(move))[:, 1] * np.linalg.norm(move[:3, 0])    # mm over the belly
    for x, y, top_z, _ in printprep.all_posts(s):
        rim = np.abs(np.hypot(v[:, 0] - x, v[:, 1] - y) - s.post_r) < 0.05
        end = under[rim & (v[:, 2] > top_z - 0.9 * opts.stand_height_mm)]
        assert len(end) > 20 and -2.0 < end.min() and end.max() <= 0.05
        assert under[np.hypot(v[:, 0] - x, v[:, 1] - y) < s.peg_r + 0.01].max() > 0.8 * s.peg_depth * math.cos(math.radians(35))


def test_low_rails_beside_the_middle_do_not_push_the_peg_away(tmp_path):
    """The Asgard's are 1.5 mm high: its peg went 10 mm ahead of them, and beside them from 10 degrees on."""
    glb = tmp_path / "ship.glb"
    _belly(1.5).export(glb)
    for incline in (0, 5, 10, 15):
        opts = printprep.PrintOptions(size_mm=200, stand="peg", tilt_deg=incline)
        parts = printprep.load_parts(glb, [])
        printprep._orient_and_scale(parts, 200, incline)
        s, g = printprep._shown_stand(parts, opts)
        com = g.origin + (np.argwhere(g.v).mean(axis=0) + 0.5) * g.pitch
        assert np.hypot(s.x - com[0], s.y - com[1]) < 2.0 and s.in_way == 0


def test_solid_glow_trim_prints_but_flat_glow_sheets_do_not(tmp_path):
    """The Alpha Wolf's nozzle rims are glow-named solid parts; light strips are flat."""
    sc = trimesh.Scene()
    sc.add_geometry(trimesh.creation.box((4, 1, 8)), node_name="hull", geom_name="hull")
    sc.add_geometry(trimesh.creation.annulus(0.3, 0.5, 0.4), node_name="glow_thruster_main", geom_name="rim",
                    transform=trimesh.transformations.translation_matrix([0, 0, 4.5]))
    sc.add_geometry(trimesh.creation.box((2, 0.004, 0.5)), node_name="glow_strip", geom_name="strip",
                    transform=trimesh.transformations.translation_matrix([0, 0.51, 0]))
    glb = tmp_path / "ship.glb"
    sc.export(glb)
    names = {n for n, _ in printprep.load_parts(glb, [])}
    assert "glow_thruster_main" in names and "glow_strip" not in names


def test_the_haze_around_a_thruster_does_not_print(tmp_path):
    """The Nox Kue came out as a black lump: see-through shapes as long as the bike."""
    sc = trimesh.Scene()
    for name, size, mat in (("hull", (1, 1, 5), "bike_mtl_hull"), ("big_thruster_left", (1, 1.2, 3.8), "fx_transparent_material_mtl__00")):
        box = trimesh.creation.box(size)
        box.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(box.vertices), 2)),
                                                   material=trimesh.visual.material.PBRMaterial(name=mat))
        sc.add_geometry(box, node_name=name, geom_name=name)
    glb = tmp_path / "bike.glb"
    sc.export(glb)
    assert [n for n, _ in printprep.load_parts(glb, [])] == ["hull"]


def test_an_energy_shield_does_not_print(tmp_path):
    """The Railen's air shield stood as solid walls around its cargo bay. Its material has
    "glow" in the name, and solid glowing trim does print."""
    sc = trimesh.Scene()
    for name, size, mat in (("hull", (1, 1, 5), "ship_mtl_hull"), ("cargo", (3, 2, 3), "ship_mtl_Glow_Airshield_Alpha"),
                            ("rim", (1, 1, 1), "ship_mtl_Glow_Trim")):
        box = trimesh.creation.box(size)
        box.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(box.vertices), 2)),
                                                   material=trimesh.visual.material.PBRMaterial(name=mat))
        sc.add_geometry(box, node_name=name, geom_name=name)
    glb = tmp_path / "ship.glb"
    sc.export(glb)

    def shaders(doc) -> bool:
        for m in doc["materials"]:
            m["extras"] = {"semantic": {"shader_family": "VFX_Transparent" if "shield" in m["name"] else "Illum"}}
        return True
    models._edit_glb_json(glb, shaders)
    assert sorted(n for n, _ in printprep.load_parts(glb, [])) == ["hull", "rim"]


def test_peg_preview_is_under_the_model_in_its_own_coordinates(tmp_path):
    # a 10 x 2 x 4 m slab (glTF: y up, so 2 m tall), centred 3 m off the origin in x
    slab = trimesh.creation.box(extents=[10, 2, 4])
    slab.apply_translation([3, 5, 0])
    path = tmp_path / "slab.glb"
    trimesh.Scene(slab).export(path)
    r = printprep.peg_preview(path, printprep.PrintOptions(stand="peg", size_mm=100))
    x, y, z = r["top"]
    assert abs(x - 3) < 0.3 and abs(z) < 0.3          # under the middle
    assert abs(y - 4) < 0.3                           # on the underside (5 - 2/2)
    assert np.allclose(r["down"], [0, -1, 0], atol=1e-6)
    assert 0 < r["peg_r"] < r["post_r"] < 1           # sizes in meters at 1:100
    moved = printprep.peg_preview(path, printprep.PrintOptions(stand="peg", size_mm=100, stand_side_mm=20))
    assert moved["top"][0] != x                       # the offset moves it
    assert printprep.peg_preview(path, printprep.PrintOptions(stand="none"))["stand"] == "none"


def _two_tone_parts():
    top = trimesh.creation.box(extents=[10, 4, 1]); top.apply_translation([0, 0, 0.5])
    bottom = trimesh.creation.box(extents=[10, 4, 1]); bottom.apply_translation([0, 0, -0.5])
    top.metadata["rgb"], bottom.metadata["rgb"] = (200, 30, 30), (30, 30, 200)
    return [("top", top), ("bottom", bottom)]


def test_painted_faces_take_the_nearest_surfaces_color():
    parts = _two_tone_parts()
    hull = trimesh.creation.box(extents=[10.2, 4.2, 2.2])     # the remeshed print around them
    hull = hull.subdivide().subdivide()
    faces, colors = printprep.paint_faces(hull, parts, 4, log=lambda *_: None)
    assert len(colors) == 2 and set(colors) == {"#C81E1E", "#1E1EC8"}
    up = hull.face_normals[:, 2] > 0.9
    down = hull.face_normals[:, 2] < -0.9
    red = colors.index("#C81E1E") + 1
    assert np.all(faces[up] == red) and np.all(faces[down] != red)


def _disc_on_slab():
    """A grey slab with a round red panel lying on it, and a coarse remeshed print
    around both (big triangles, like a decimated hull)."""
    slab = trimesh.creation.box(extents=[100, 60, 5]); slab.metadata["rgb"] = (150, 150, 155)
    disc = trimesh.creation.cylinder(radius=15, height=0.04, sections=256)
    disc.apply_translation([-25, 0, 2.52]); disc.metadata["rgb"] = (160, 40, 30)
    v, f = trimesh.remesh.subdivide_to_size(*_box_arrays([100.3, 60.3, 5.6]), max_edge=2.0)
    hull = trimesh.Trimesh(v, f)
    top = np.isclose(hull.vertices[:, 2], 2.8) & (np.abs(hull.vertices[:, :2]) < [50, 30]).all(axis=1)
    hull.vertices[top, :2] += np.random.default_rng(0).uniform(-0.6, 0.6, (top.sum(), 2))
    return [("slab", slab), ("disc", disc)], hull


def _box_arrays(extents):
    b = trimesh.creation.box(extents=extents)
    return b.vertices, b.faces


def _red_edge_radii(m, faces, red):
    """Distance from the disc's center of every vertex on the red line, on the top."""
    up = m.face_normals[:, 2] > 0.5
    F, L = m.faces[up], faces[up]
    e = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    inv, el = inv.ravel(), np.repeat(L, 3)
    r_side, other = np.zeros(len(u), bool), np.zeros(len(u), bool)
    r_side[inv[el == red]], other[inv[el != red]] = True, True
    p = m.vertices[np.unique(u[r_side & other])][:, :2]
    return np.hypot(p[:, 0] + 25, p[:, 1])


def test_paint_lines_are_cut_smooth_through_the_triangles():
    parts, hull = _disc_on_slab()
    old, colors = printprep.paint_faces(hull, parts, 4, log=lambda *_: None)
    cut, faces, colors2 = printprep.paint_mesh(hull, parts, 4, log=lambda *_: None)
    assert colors2 == colors and len(faces) == len(cut.faces)
    assert cut.is_watertight and cut.is_winding_consistent      # still prints as one closed body
    assert abs(cut.volume - hull.volume) < 1e-6 * hull.volume   # cut, not reshaped
    red = colors.index("#A0281E") + 1
    before = _red_edge_radii(hull, old, red)
    after = _red_edge_radii(cut, faces, red)
    # whole triangles zigzag around the circle by a millimeter or more; the cut line is
    # a clean circle within a fraction of a nozzle width
    assert np.ptp(before) > 1.5
    assert np.ptp(after) < 0.3 and abs(np.median(after) - 15) < 0.3


LIGHT, RED, BLUE, TURNED = (220, 220, 220), (160, 40, 30), (40, 60, 200), 0.3


def _painted_plate(*flat, nozzle=0.8):
    """Paint a dark 30 x 12 mm plate with flat shapes on it: (outline, color), turned a little
    against the triangles. A 0.8 mm nozzle prints lines 1 mm wide. Returns how wide a color
    is, on average over each step along them (from -10 to 10)."""
    plate = trimesh.creation.box(extents=[30, 12, 3])
    plate.metadata["rgb"] = (60, 60, 60)
    parts = [("plate", plate)]
    turn = trimesh.transformations.rotation_matrix(TURNED, [0, 0, 1])
    for i, (outline, rgb) in enumerate(flat):
        m = trimesh.creation.extrude_triangulation(np.array(outline, float), [[0, j, j + 1] for j in range(1, len(outline) - 1)], 0.02)
        m.apply_translation([0, 0, 1.5])
        m.apply_transform(turn)
        m.metadata["rgb"] = rgb
        parts.append((f"shape{i}", m))
    hull = trimesh.creation.box(extents=[30.3, 12.3, 3.3])      # the print sits a skin outside the source
    for _ in range(6):
        hull = hull.subdivide()
    cut, faces, colors = printprep.paint_mesh(hull, parts, 1 + len({rgb for _, rgb in flat}), log=lambda *_: None,
                                              detail_mm=1.0, nozzle_mm=nozzle)
    assert cut.is_watertight
    along = cut.triangles_center @ [np.cos(TURNED), np.sin(TURNED), 0]
    top = cut.face_normals[:, 2] > 0.5

    def widths(rgb, step=1.0):
        name = "#%02X%02X%02X" % rgb
        mine = top & (faces == colors.index(name) + 1) if name in colors else np.zeros(len(faces), bool)
        return np.histogram(along[mine], np.arange(-10, 10 + step, step), weights=cut.area_faces[mine])[0] / step
    return widths


def _rib(width, y=0.0, x0=-15, x1=15):
    return [[x0, y - width / 2], [x1, y - width / 2], [x1, y + width / 2], [x0, y + width / 2]]


def test_thin_ribs_are_painted_whole_or_not_at_all():
    # 0.3 mm (a Colossus fin rib at 1:100) used to survive in some spots and not in others.
    # It is printed one and a quarter nozzle widths wide
    for nozzle in (0.6, 0.4):
        kept = _painted_plate((_rib(0.3), LIGHT), nozzle=nozzle)(LIGHT)
        assert kept.min() > 1.05 * nozzle and kept.max() < 1.45 * nozzle, nozzle
    assert _painted_plate((_rib(0.05), LIGHT))(LIGHT).max() == 0


def test_a_line_is_as_wide_as_the_wall_generator_needs():
    """Arachne prints a strip a nozzle width wide as one line, on every layer. Bambu Studio
    gives one up to 0.2 mm wide the color beside it, whatever the nozzle."""
    assert paintcut.printed_line(0.4) == pytest.approx(0.5) and paintcut.printed_line(0.8) == pytest.approx(1.0)
    assert paintcut.printed_line(0.2) == 0.25 and paintcut.printed_line(0.1) == 0.25


def test_fine_lines_close_together_print_with_a_usual_nozzle():
    # two pinstripes 0.2 mm wide with their middles 0.25 mm apart: one of them used to go
    widths = _painted_plate((_rib(0.2, 0.15), LIGHT), (_rib(0.2, -0.1), RED), nozzle=0.4)
    assert widths(LIGHT).min() > 0.4 and widths(RED).min() > 0.4
    # a stripe that is wide enough keeps its width
    kept = _painted_plate((_rib(0.7), LIGHT), nozzle=0.4)(LIGHT)
    assert 0.6 < kept.min() and kept.max() < 0.8


def test_ribs_side_by_side_move_apart_where_there_is_room():
    widths = _painted_plate((_rib(0.35, 0.25), LIGHT), (_rib(0.3, -0.15), RED))
    assert widths(LIGHT).min() > 0.8 and widths(RED).min() > 0.8
    # of three the one in the middle can't: one beside it makes room
    widths = _painted_plate((_rib(0.35, 0.45), LIGHT), (_rib(0.4, 0.0), RED), (_rib(0.3, -0.45), BLUE))
    assert widths(LIGHT).min() > 0.8 and widths(RED).min() > 0.8 and widths(BLUE).max() == 0


def test_of_two_ribs_without_room_for_both_the_larger_stays():
    # a stripe on either side of them that is just wide enough itself
    widths = _painted_plate((_rib(0.35, 0.25), LIGHT), (_rib(0.3, -0.15), RED), (_rib(1.1, 1.0), BLUE), (_rib(1.1, -0.9), BLUE))
    assert widths(LIGHT).min() > 0.5 and widths(RED).max() == 0 and widths(BLUE).min() > 2.2
    # one that is wide here and thin there gives way to an even one, though it is the larger
    widths = _painted_plate((_rib(0.25, 0.45, x1=0), LIGHT), (_rib(0.75, 0.45, x0=0), LIGHT), (_rib(0.35, -0.15), RED),
                            (_rib(1.1, 1.4), BLUE), (_rib(1.1, -0.9), BLUE))
    assert widths(RED).min() > 0.8 and widths(LIGHT).max() == 0 and widths(BLUE).min() > 2.2


def test_a_rib_is_widened_where_there_is_room():
    # beside a red line that is just wide enough itself: that one used to go
    widths = _painted_plate((_rib(1.2, 0.6), RED), (_rib(0.3, -0.15), LIGHT))
    assert 1.1 < widths(RED).min() and 0.85 < widths(LIGHT).min() and widths(LIGHT).max() < 1.15
    # between two of them there is no room at all
    widths = _painted_plate((_rib(1.2, 0.75), RED), (_rib(1.2, -0.75), RED), (_rib(0.3), LIGHT))
    assert widths(RED).min() > 2.5 and widths(LIGHT).max() == 0


def test_a_line_ends_where_it_runs_out_into_a_hairline():
    """The black frame of the 300i's side windows goes on as a hairline. The first 2 mm of that
    were printed with the frame, and it had a black tip on one side."""
    frame = _rib(0.5, 0, -12, 0.5)
    plain = _painted_plate((frame, RED))(RED)
    tip = _painted_plate((frame, RED), (_rib(0.1, 0, 0.5, 9), RED))(RED)
    assert plain[:9].min() > 0.85 and plain[12:].max() == 0
    assert abs(tip - plain).max() < 0.3 and tip[12:].max() == 0
    # with more of it on the other side, or for less than a printed line, it's one line all along
    assert _painted_plate((frame, RED), (_rib(0.1, 0, 0.5, 4), RED), (_rib(0.5, 0, 4, 12), RED))(RED).min() > 0.6
    assert _painted_plate((frame, RED), (_rib(0.1, 0, 0.5, 1.2), RED), (_rib(0.5, 0, 1.2, 12), RED))(RED).min() > 0.6
    # and so it is in a frame that goes all around
    frame = [(_rib(0.5, 2, -8, -2), RED), (_rib(0.1, 2, -2, 2), RED), (_rib(0.5, 2, 2, 8), RED), (_rib(0.5, -2, -8, 8), RED),
             (_rib(4.5, 0, -8, -7.5), RED), (_rib(4.5, 0, 7.5, 8), RED)]
    assert _painted_plate(*frame)(RED)[4:16].min() > 1.4
    # what is left of a line that ends like that is one, though it's a bit short now
    for long in (2.4, 3.4):
        widths = _painted_plate((_rib(0.5, 0, -5, long - 5), RED), (_rib(0.06, 0, long - 5, 5), RED))(RED)
        assert abs(widths.sum() - long) < 0.4, long


def test_a_line_stays_whole_where_it_is_thinner_for_a_while():
    """The red stripes on the Redeemer's engine pods and the lines on its gun barrels had a gap
    where they were a hair thinner than a printed line, and thinner ones a nick."""
    for wide, thin in ((1.05, 0.9), (0.5, 0.25)):
        flat = (_rib(wide, 0, -12, -0.8), RED), (_rib(thin, 0, -0.8, 0.8), RED), (_rib(wide, 0, 0.8, 12), RED)
        assert _painted_plate(*flat)(RED, 0.5).min() > 0.8, (wide, thin)


def test_bars_do_not_hide_the_window_behind_them():
    """The braces across the Alpha Wolf's gray hatches were widened until they met, and the
    hatches came out as black as the hull."""
    def window(bar, rgb=None, pane=0.8):
        # two rows of light panes with bars between them
        step = pane + bar
        at, flat = (np.arange(8) - 3.5) * step, []
        for y in (-step / 2, step / 2):
            flat += [(_rib(pane, y, x - pane / 2, x + pane / 2), LIGHT) for x in at]
            flat += [(_rib(pane, y, x + pane / 2, x + pane / 2 + bar), rgb) for x in at[:-1] if rgb]
        flat += [(_rib(bar, 0, at[0], at[-1]), rgb)] if rgb else []
        return _painted_plate(*flat)
    assert window(0.4)(LIGHT)[7:13].min() > 1.6
    # bars that cover more than the panes stay, unless they can't be told from the hull
    assert window(0.7)(LIGHT)[7:13].min() > 1.6
    widths = window(0.7, RED)
    assert widths(RED)[7:13].min() > 1.6 and widths(LIGHT).max() == 0
    # a line between light patches goes for them, also when there are more of its size elsewhere
    patches = [(_rib(0.6, 3 + side, x - 1.1, x + 1.1), LIGHT) for x in (-3.9, -1.3, 1.3, 3.9) for side in (-0.5, 0.5)]
    alone = _painted_plate((_rib(0.4, 3, -5, 5), RED), *patches)
    widths = _painted_plate(*((_rib(0.4, y, -5, 5), RED) for y in (3, 0, -3)), *patches)
    assert alone(RED).max() == 0 and 1.7 < widths(RED)[7:13].min() and widths(RED).max() < 2.4
    assert min(alone(LIGHT).sum(), widths(LIGHT).sum()) > 14


def _printed(*stripes, middle=None):
    """Which of these ragged stripes on a flat plate are printed: (y, from x, the width of each
    half millimeter along it)."""
    x, y = np.meshgrid(np.arange(-12, 12, 0.1), np.arange(-5, 5, 0.1) + 0.03, indexing="ij")
    v, n = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], np.tile([0, 0, 1.0], (x.size, 1))
    at = np.arange(x.size).reshape(x.shape)
    edges = np.vstack([np.c_[at[:-1].ravel(), at[1:].ravel()], np.c_[at[:, :-1].ravel(), at[:, 1:].ravel()]])

    def which(p):
        out = np.zeros(len(p), int)
        for i, (y0, x0, width) in enumerate(stripes, 1):
            k = np.floor((p[:, 0] - x0) * 2).astype(int)
            out[(k >= 0) & (k < len(width)) & (np.abs(p[:, 1] - y0) < np.take(width, k, mode="clip") / 2)] = i
        return out
    mine = which(v)
    kept = paintcut._whole_lines(v, n, edges, np.minimum(mine, 1), lambda p, _: np.minimum(which(p), 1), 1.0, 1.0,
                                 *(() if middle is None else (middle,)))[1]
    return [kept[mine == i].mean() > 0.5 for i in range(1, len(stripes) + 1)]


def _ragged(count, seed=1):
    """Stripes near the limit of what counts as one: 15 mm long, thin and wide by turns."""
    rng = np.random.default_rng(seed)
    return [rng.choice([0.16, 0.3, 0.8], 30, p=[0.6, 0.2, 0.2]) for _ in range(count)]


def test_what_else_is_on_a_model_does_not_decide_about_a_stripe():
    """The spots a stripe was measured at were drawn at random, and it was another draw for
    every change anywhere on the ship: its thinnest details came and went with the stand."""
    alone = [_printed((2, -7, w))[0] for w in _ragged(12)]
    assert 0 < sum(alone) < len(alone), "some on each side of the limit"
    for w, printed in zip(_ragged(12), alone):
        for other in ((-3, -10, np.full(9, 0.4)), (-3, -11, np.full(40, 0.3))):
            assert _printed((2, -7, w), other)[0] == printed


def test_a_stripe_and_its_mirror_image_are_printed_alike():
    middle = np.zeros(3), np.array([0, 1.0, 0])
    rng = np.random.default_rng(2)
    differ = 0
    for w in _ragged(12):
        # the same stripe on both sides, but the print shows it a little different, and broken
        # in two on the left
        left, right = (np.where(rng.random(30) < 0.15, 0.36, w) for _ in range(2))
        left[17] = 0
        apart = _printed((2.5, -7, left), (-2.5, -7, right))
        differ += apart[0] != apart[1]
        both = _printed((2.5, -7, left), (-2.5, -7, right), middle=middle)
        assert both[0] == both[1]
    assert differ, "on their own some would not be"
    # nothing is opposite: each on its own
    even, thin = np.full(20, 0.4), np.full(20, 0.11)
    assert _printed((2.5, -11, even), (-2.5, 1, thin), middle=middle) == [True, False]


def test_only_copies_of_a_stripe_are_treated_alike():
    size = [3, 40, 0.3, 0.4, 0.5]        # how far it reaches, its area, three widths
    sizes = np.array([size, [2.9, 43, 0.33, 0.38, 0.55], [3, 40, 0.12, 0.4, 0.9], [3, 80, 0.3, 0.4, 0.5], [2, 40, 0.3, 0.4, 0.5], size])
    groups = paintcut._look_alikes(np.array([1, 1, 1, 1, 1, 2]), sizes, paintcut.ALIKE)
    assert sorted(sorted(g) for g in groups) == [[0, 1], [2], [3], [4], [5]]


def test_a_line_is_not_crowded_out_for_losing_its_thin_end():
    x = np.arange(48) / 4
    center = np.vstack([np.c_[x, 0 * x, 0 * x], np.c_[x, 0 * x + 0.6, 0 * x][:18]])
    piece, shade, worth = np.repeat([0, 1], [48, 18]), np.array([1, 2]), np.array([1.0, 2.0])
    for tips, gone in ((0, True), (8, False)):
        assert paintcut._crowded(center, piece, shade, worth, 0.62, np.array([tips, 0])).tolist() == [gone, False]
    # that counts for no more than the line itself, or a long hairline would keep any scrap
    short = np.r_[:20, 48:66]
    assert paintcut._crowded(center[short], piece[short], shade, worth, 0.62, np.array([500, 0]))[0]


def test_hoses_too_thin_to_print_take_the_color_they_lie_on(monkeypatch):
    """Widened like the ribs, thin black hoses covered a good part of a silver engine."""
    monkeypatch.setattr(printprep, "SurfacePaint", functools.partial(printprep.SurfacePaint, budget=300_000))
    bare, dark = printprep.panellines.BARE, (30, 30, 30)

    def block(size, at, rgb):
        m = trimesh.creation.box(extents=size)
        m.apply_translation(at)
        m.metadata.update(rgb=rgb, kind=bare)
        return m

    def hose(radius, top=1.6, kind=bare, rgb=dark):
        m = trimesh.creation.cylinder(radius=radius, segment=[[-6, 0, top - radius], [6, 0, top - radius]], sections=10)
        m.metadata.update(rgb=rgb, kind=kind)
        return m

    def colors_on_top(*parts):
        hull = trimesh.creation.box(extents=[16.2, 6.2, 3.2]).subdivide_to_size(0.4)
        hull.merge_vertices()
        m, faces, colors = printprep.paint_mesh(hull, [(str(i), p) for i, p in enumerate(parts)], 3,
                                                log=lambda *_: None, detail_mm=1.0)
        top = (m.face_normals[:, 2] > 0.5) & (np.abs(m.triangles_center[:, 0]) < 5)
        return {colors[i - 1] for i in np.unique(faces[top])}
    light, black = "#DCDCDC", "#1E1E1E"
    engine = block([16, 6, 3], [0, 0, 0], LIGHT)
    assert colors_on_top(engine, hose(0.12)) == {light}
    assert colors_on_top(engine, hose(0.3)) == {light, black}, "thick enough to print"
    assert colors_on_top(engine, hose(0.12, kind=printprep.panellines.PAINTED)) == {light, black}, "part of the paint job"
    # a seal beside a frame of its own color stays: under it is only the edge of the glass
    frame = (90, 90, 95)
    window = [block([16, 2.8, 3], [0, -1.6, 0], frame), block([16, 2.8, 3], [0, 1.6, 0], LIGHT), block([16, 0.4, 3], [0, 0, 0], RED)]
    assert "#A0281E" in colors_on_top(*window)
    assert colors_on_top(*window, hose(0.18, rgb=frame)) == {light, "#5A5A5F"}
    # nothing to take the color of for one that is strung through the air
    for top, some in ((1.6, True), (3, False)):
        paint = printprep.SurfacePaint([("engine", engine), ("hose", hose(0.12, top))])
        assert (hoses._lying(paint, 0.4) >= 0).any() == some


def test_what_counts_as_a_thin_hose():
    def found(m, most=0.4):
        return (hoses.thin(np.asarray(m.triangles), np.zeros(len(m.faces), int), most) >= 0).mean()
    ring = trimesh.creation.torus(major_radius=4, minor_radius=0.1, major_sections=60, minor_sections=8)
    assert found(ring) == 1 and found(ring, most=0.15) == 0
    assert found(trimesh.creation.cylinder(radius=0.1, height=10)) == 1
    assert found(trimesh.creation.cylinder(radius=0.1, height=1)) == 0, "a stub"
    assert found(trimesh.creation.box(extents=[10, 0.3, 0.02])) == 0, "a flat strip"
    assert found(trimesh.creation.box(extents=[10, 4, 0.2])) == 0, "a plate"
    two = trimesh.util.concatenate([ring, trimesh.creation.box(extents=[3, 3, 3])])
    assert np.isclose(found(two), len(ring.faces) / len(two.faces))


def test_points_and_slivers_of_paint_end_where_they_get_too_thin():
    # a wedge 3 mm wide at one end and pointed at the other: its point is cut off, not frayed
    kept = _painted_plate(([[-5, -1.5], [0, 0], [-5, 1.5]], LIGHT))(LIGHT, 0.5)
    assert kept.max() > 1.8 and kept[20:].max() == 0
    point = kept[kept.argmax():]
    assert ((point > 0.05) & (point < 0.7)).sum() <= 1, "only where it ends"
    # a neck between two patches goes, the patches stay
    patch = [[-9, -1.5], [-2, -1.5], [-2, 1.5], [-9, 1.5]]
    kept = _painted_plate((patch, LIGHT), (_rib(0.12, 0, -2, 2), LIGHT), (np.negative(patch).tolist(), LIGHT))(LIGHT)
    assert kept[2:7].min() > 2.8 and kept[13:18].min() > 2.8 and kept[9:11].max() == 0
    # and so does a thin gap between two patches, or it gets wide enough to print (on the print,
    # a skin outside the source, they reach 0.04 mm farther out on both sides)
    dark = 4.48 - _painted_plate((_rib(2, 1.2), LIGHT), (_rib(2, -1.2), LIGHT))(LIGHT)
    assert dark.max() < 0.1 or dark.min() > 0.8


def test_a_ridge_marks_where_the_color_changes():
    hull = trimesh.creation.box(extents=[20, 10, 4]).subdivide_to_size(1.0)
    hull.merge_vertices()
    labels = np.where(hull.triangles_center[:, 0] > 0, 2, 1)
    v, f, out = paintcut.ridge_lines(np.asarray(hull.vertices), np.asarray(hull.faces), labels)
    m = trimesh.Trimesh(v, f, process=False)
    assert m.is_watertight and m.is_winding_consistent and set(out) == {1, 2}
    assert abs(m.volume - hull.volume) < 0.001 * hull.volume
    # each layer of a print, whichever way up, has a corner right on the line
    for origin, normal in (([0, 0, 0.13], [0, 0, 1]), ([0, 0.13, 0], [0, 1, 0])):
        cut, tri = trimesh.intersections.mesh_plane(m, normal, origin, return_faces=True)
        side = cut[np.abs(cut[..., 0]).max(axis=1) < 3]
        way = side[:, 1] - side[:, 0]
        steep = np.degrees(np.arctan2(np.abs(way @ np.cross(normal, [1, 0, 0])), np.abs(way[:, 0])))
        near = np.abs(side[..., 0]).max(axis=1) < 0.05
        assert near.any() and steep[near].min() > 20 and steep[~near].max() < 1e-3
        high = side.reshape(-1, 3)[np.abs(side.reshape(-1, 3)[:, 0]) < 1e-6]
        assert len(high)
    # nothing to do on one color
    same = paintcut.ridge_lines(np.asarray(hull.vertices), np.asarray(hull.faces), np.ones(len(hull.faces), int))
    assert len(same[1]) == len(hull.faces)


def test_the_grid_lies_alike_on_both_sides_of_a_ship():
    """However far a mast sticks out on one side only: otherwise paint lines and thin parts
    came out differently on the left and on the right."""
    from scipy.spatial import cKDTree
    hull, mast = trimesh.creation.box([30, 11.3, 6]), trimesh.creation.box([2, 5.07, 2])
    mast.apply_translation([12, -8, 0])
    parts = [("hull", hull), ("mast", mast)]
    for y in (-5.9, 5.9):
        pod = trimesh.creation.icosphere(subdivisions=3, radius=2.2)
        pod.apply_translation([-6, y, 1.4])
        parts.append(("pod", pod))

    def lopsided(middle):
        g = printprep.voxelize(parts, printprep.PrintOptions(voxel_mm=0.2), 0.0, lambda *_: None, middle)
        at = g.origin + (np.argwhere(g.v) + 0.5) * g.pitch
        at = at[at[:, 0] < 8]
        return np.mean(cKDTree(at).query(at * [1, -1, 1])[0] > 0.01 * g.pitch)
    assert lopsided(None) > 0.5 and lopsided((np.zeros(3), np.array([0, 1.0, 0]))) < 1e-3


def test_painted_3mf_export_cuts_the_paint_lines(tmp_path):
    import zipfile
    slab = trimesh.creation.box(extents=[10, 6, 0.5])
    slab.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name="grey", baseColorFactor=[80, 80, 85, 255]))
    disc = trimesh.creation.cylinder(radius=1.5, height=0.01, sections=128)
    disc.apply_translation([-2.5, 0, 0.255])
    disc.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name="red", baseColorFactor=[150, 10, 5, 255]))
    path = tmp_path / "plate.glb"
    trimesh.Scene({"slab": slab, "disc": disc}).export(path)
    r = printprep.prepare(path, tmp_path / "plate", printprep.PrintOptions(
        size_mm=60, voxel_mm=0.4, paint_colors=2, thicken=False), log=lambda *_: None)
    assert len(r["colors"]) == 2 and r["watertight"]
    model = zipfile.ZipFile(r["files"][0]).read("3D/3dmodel.model").decode()
    assert 'p1="0"' in model and 'p1="1"' in model


def test_bambu_3mf_carries_paint_and_filament_colors(tmp_path):
    import json as _json
    import zipfile
    box = trimesh.creation.box(extents=[1, 1, 1])
    out = printprep.write_bambu_3mf(tmp_path / "x.3mf", [("model", box)], {"model": np.array([1, 2] * 6)},
                                    ["#112233", "#445566"], "x")
    z = zipfile.ZipFile(out)
    model = z.read("3D/3dmodel.model").decode()
    # standard 3MF colors, which Bambu Studio matches to filaments when it opens the file
    assert '<m:color color="#112233FF"/>' in model and '<m:color color="#445566FF"/>' in model
    assert model.count('pid="2" p1="0"') == 6 and model.count('pid="2" p1="1"') == 6
    assert model.index("m:colorgroup") < model.index("<object")    # declared before use
    assert "paint_color" not in model           # Bambu would read slots, not colors
    assert not [n for n in z.namelist() if n.startswith("Metadata/")]   # Bambu went grey with them
    assert len(trimesh.load(out, force="mesh").faces) == 12   # still an ordinary 3MF


def test_loose_bits_are_dropped_but_real_parts_stay():
    g = printprep.Grid(np.zeros(3), np.array([40.0, 40.0, 40.0]), 1.0, 1)
    g.v[2:30, 2:30, 2:20] = True        # the model
    g.v[35:37, 35:37, 35:37] = True     # an 8-voxel speck far away
    g.v[2:12, 33:40, 2:12] = True       # a 700-voxel piece: big enough to keep
    assert printprep.drop_loose_bits(g, log=lambda *_: None) == 1
    assert not g.v[35:37, 35:37, 35:37].any() and g.v[5, 35, 5]


def test_tiny_shells_are_dropped_after_the_surface_fit():
    body = trimesh.creation.box((40, 20, 10))
    wing = trimesh.creation.box((5, 5, 5)).apply_translation((60, 0, 0))
    speck = trimesh.creation.box((0.5, 0.5, 0.5)).apply_translation((0, 30, 0))
    out = printprep.drop_small_shells(trimesh.util.concatenate([body, wing, speck]), log=lambda *_: None)
    vols = sorted(abs(s.volume) for s in out.split(only_watertight=False))
    assert vols == pytest.approx([125, 8000])


def test_closest_filament_names_a_bambu_color():
    assert printprep.closest_filament("#FEFEFE") == "Jade White"
    assert printprep.closest_filament("#8a8c8e") == "Gray"
    assert printprep.closest_filament("#c02a20") == "Red"
    for near_black in ("#101010", "#1c2026", "#2a2a2a", "#1f2e1f"):
        assert printprep.closest_filament(near_black) == "Black", near_black
    for dark in ("#333333", "#26331f", "#2d3b28"):
        assert printprep.closest_filament(dark) == "Dark Gray", dark
    assert printprep.closest_filament("#482960") == "Indigo Purple"


def test_a_bit_of_tinted_glass_does_not_color_the_clear_windows():
    import numpy as np
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    white, teal = printprep.NEUTRAL_RGB, (20, 130, 130)
    paint.colors = np.array([(138, 140, 142), white, teal], float)
    paint.glass = np.array([False, True, True])
    paint.pattern_colors = []
    points = np.array([[0, 0, 0], [0, 1, 0], [50, 0, 0]], float)

    def glass_color(clear, tinted):
        paint.choose_filaments(np.arange(3), np.array([5000.0, clear, tinted]), 4, points)
        h = paint.hexes[paint.glass_filament]
        return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    assert glass_color(200, 0.3) == printprep.GLASS_COLORS[0]     # a missile's glass
    assert glass_color(20, 200) == teal                           # windows that are teal


def test_ships_face_nose_right_and_incline_and_tilt_about_the_stand():
    """Nose (+y once Z-up, -z in the export) ends at +x, the right wing (+x in the
    export) toward the stand's front (-y); incline lifts the nose, tilt drops the right wing."""
    def posed(**kw):
        body = trimesh.creation.box((2, 1, 10))          # glTF: long along z, nose at -z
        nose = trimesh.creation.box((0.5, 0.5, 0.5)).apply_translation((0, 0, -6))
        wing = trimesh.creation.box((0.5, 0.5, 0.5)).apply_translation((3, 0, 0))   # right wing
        parts = [("body", body), ("nose", nose), ("wing", wing)]
        printprep._orient_and_scale(parts, 100, kw.get("tilt", 0), 0, kw.get("roll", 0))
        return {n: m.centroid for n, m in parts}
    p = posed()
    assert p["nose"][0] > p["body"][0] + 10 and abs(p["nose"][1] - p["body"][1]) < 1
    assert p["wing"][1] < p["body"][1] - 5
    up = posed(tilt=20)
    assert up["nose"][2] > up["body"][2] + 5
    bank = posed(roll=20)
    assert bank["wing"][2] < bank["body"][2] - 3


def _long_ship_grid():
    g = printprep.Grid([0, 0, 0], [200, 40, 30], 0.5, pad=2)
    g.v[20:380, 20:60, 30:50] = True        # a long belly slab, 200 mm x 20 mm
    return g


def test_two_posts_go_fore_and_aft_and_the_base_spans_them():
    g = _long_ship_grid()
    s = printprep.plan_stand(g, printprep.PrintOptions(size_mm=200, stand="peg", stand_posts=2,
                                                      stand_shape="rect"), log=lambda *_: None)
    posts = printprep.all_posts(s)
    assert len(posts) == 2
    xs = sorted(p[0] for p in posts)
    assert xs[1] - xs[0] > 60                              # well apart along the ship
    x0, x1, _, _ = printprep._base_box(s)
    assert x0 < xs[0] - s.post_r and x1 > xs[1] + s.post_r   # both stand on the base


def test_two_posts_reach_a_high_tail_and_a_deep_nose():
    g = printprep.Grid([0, 0, 0], [200, 40, 80], 0.5, pad=2)
    g.v[20:200, 20:60, 110:150] = True
    g.v[200:380, 20:60, 30:150] = True      # goes 40 mm further down than the tail, more than the stand is high
    s = printprep.plan_stand(g, printprep.PrintOptions(size_mm=200, stand="peg", stand_posts=2), log=lambda *_: None)
    nose, tail = printprep.all_posts(s)
    assert nose[0] > tail[0] and tail[2] - nose[2] > 35
    stand = printprep.make_stand_mesh(s, 30, True)
    assert stand.is_watertight and stand.extents[2] > 30 + 35


def test_base_size_override_and_balance_check():
    g = _long_ship_grid()
    big = printprep.plan_stand(g, printprep.PrintOptions(size_mm=200, stand="peg", stand_shape="rect",
                                                        stand_base_w_mm=180, stand_base_d_mm=90), log=lambda *_: None)
    assert big.base_w == 180 and big.base_d == 90 and big.balance > 0
    small = printprep.plan_stand(g, printprep.PrintOptions(size_mm=200, stand="peg", stand_shape="round",
                                                          stand_base_w_mm=20, stand_forward_mm=80),
                                 log=lambda *_: None)
    assert small.balance < 0                              # balance point off a tiny base, far from the peg


def test_stand_faces_are_labeled_base_and_text_and_take_their_filaments():
    s = printprep.StandSpec(0.0, 0.0, 40.0, 4.0, 2.2, 6.0, 30.0)
    printprep._plan_rect(s, 150, 60, "STINGRAY", "Kruger")
    m = printprep.make_stand_mesh(s, 30.0, peg=True)
    lab = m.metadata["stand_parts"]
    assert len(lab) == len(m.faces) and set(lab) == {0, 2, 3, 4}
    first, second = (m.triangles_center[lab == k] for k in (2, 3))
    assert first[:, 2].min() > second[:, 2].max()           # the first line sits above the second
    opts = printprep.PrintOptions(stand_base_color="#000000", stand_text_color="#E4BD68")
    colors, slots = printprep.stand_filaments(opts, ["#8A8C8E", "#000000"])
    assert colors == ["#8A8C8E", "#000000", "#E4BD68"]      # black reused, gold added
    assert slots == {0: 2, 1: 2, 2: 3, 3: 2, 4: 2}          # logo, second line and post follow the base


@pytest.mark.parametrize("peg", [True, False])
def test_the_stand_post_takes_a_filament_of_its_own(peg):
    s = printprep.StandSpec(0.0, 0.0, 40.0, 4.0, 2.2, 6.0, 30.0)
    m = printprep.make_stand_mesh(s, 30.0, peg=peg)
    post = m.metadata["stand_parts"] == printprep.STAND_PARTS.index("post")
    z = m.triangles[:, :, 2]
    assert z[post].min() >= s.base_t - 1e-6 and z[~post].max() <= s.base_t + 1e-6   # all of it, and none of the base
    opts = printprep.PrintOptions(stand_post_color=printprep.CLEAR)
    colors, slots = printprep.stand_filaments(opts, ["#FFFFFF", "#000000"])
    assert colors == ["#FFFFFF", "#000000", printprep.CLEAR] and slots[4] == 3 and slots[0] == 1
    assert [printprep.closest_filament(c) for c in colors] == ["Jade White", "Black", "Clear"]


def test_colors_nobody_can_tell_apart_share_a_filament():
    import numpy as np
    from scsandbox import printprep
    centers = np.array([[64, 64, 64], [42, 42, 42], [191, 13, 13]], float)
    lab = np.array([0, 1, 2])
    weight = np.array([3.0, 1.0, 2.0])
    c, lab2, k = printprep._merge_close_colors(centers, lab, weight, 3)
    assert k == 2 and list(lab2) == [0, 0, 1]
    assert round(c[0][0]) == round((64 * 3 + 42) / 4)    # area-weighted mix
    assert list(c[1]) == [191, 13, 13]                   # red stays its own


def test_small_ships_get_the_whole_logo_at_a_printable_size(tmp_path):
    """Whatever the model's size or the logo's shape, the plate carries the logo as drawn
    (nothing thickened, filled in or dropped), no smaller than the size that prints, and
    text with strokes the nozzle can lay down."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    def badge(w, h):
        im = Image.new("L", (w * 40, h * 40), 0)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w * 40 - 1, h * 40 - 1], outline=255, width=20)
        for x in range(60, w * 40 - 70, 60):        # fine lettering inside the frame
            d.rectangle([x, h * 10, x + 25, h * 30], fill=255)
        path = tmp_path / f"badge{w}x{h}.png"
        im.save(path)
        return path, np.asarray(im) > 127

    for w, h in ((24, 18), (20, 20), (12, 24), (60, 12)):
        path, art = badge(w, h)
        for size in ((40, 30), (90, 40), (214, 98), (226, 193), (400, 300)):
            s = printprep.StandSpec(0, 0, 10, 4, 2, 5, 30)
            printprep._plan_rect(s, *size, "L-22 Alpha Wolf", "1:100", str(path), nozzle_mm=0.4)
            a, px_mm, lab = _plate_picture(s)
            rows, cols = np.where(lab == 1)
            got = lab[rows.min():rows.max() + 1, cols.min():cols.max() + 1] == 1
            want_w, want_h = printprep._logo_min_size(art)
            assert got.shape[1] / px_mm >= want_w - 0.2 and got.shape[0] / px_mm >= want_h - 0.2
            same = np.asarray(Image.fromarray(art).convert("L").resize(got.shape[::-1], Image.LANCZOS)) > 127
            assert (same == got).mean() > 0.97, (w, h, size)
            assert ndimage.label(got)[1] == ndimage.label(art)[1]     # every letter still there
            for k in (2, 3):
                line = lab == k
                dist = ndimage.distance_transform_edt(line)
                stems = 2 * dist.max(axis=0)[line.any(axis=0)] / px_mm
                assert np.percentile(stems, 90) >= s.min_stroke * 0.9, (size, k)
            # it all fits on the sloped face, and the post stands behind it
            face = (s.base_t - printprep.PLATE_FOOT) / np.sin(np.radians(printprep.PLATE_ANGLE))
            assert a.shape[0] / px_mm <= face and a.shape[1] / px_mm <= s.base_w
            y0 = printprep._base_box(s)[2]
            assert s.y - s.post_r >= y0 + printprep._bevel_run(s)


def _sharp_edges(m, parts):
    """How far the raised faces of these stand parts stray from the plate's own two
    directions (its face, and straight out of it), as the largest error in degrees."""
    lab = m.metadata["stand_parts"]
    th = np.radians(printprep.PLATE_ANGLE)
    out = np.array([0, -np.sin(th), np.cos(th)])
    c = np.abs(m.face_normals[np.isin(lab, parts)] @ out)
    big = m.area_faces[np.isin(lab, parts)] > 1e-6
    return np.degrees(np.minimum(np.arccos(np.clip(c, 0, 1)), np.arcsin(np.clip(c, 0, 1))))[big].max()


def test_lettering_stands_on_a_foot_in_the_bases_color(tmp_path):
    """Bambu Studio paints over a strip up to 0.5 mm wide between two of another color, so the
    narrow gaps in a maker's logo came out white. The logo keeps its outline: only its foot is
    a hair wider."""
    from PIL import Image
    a = np.zeros((300, 400), np.uint8)
    a[:, ::40] = 255
    for i in range(20):
        a[:, i * 20:i * 20 + 14] = 255              # stripes with narrow gaps
    Image.fromarray(a).save(tmp_path / "logo.png")
    slope = np.array([0, -math.sin(math.radians(printprep.PLATE_ANGLE)), math.cos(math.radians(printprep.PLATE_ANGLE))])
    for nozzle, tall in ((0.2, 0.8), (0.4, 1.2), (0.6, 1.625)):
        s = printprep.StandSpec(0.0, 0.0, 40.0, 4.0, 2.2, 6.0, 30.0)
        printprep._plan_rect(s, 90, 40, "Colossus", "", str(tmp_path / "logo.png"), nozzle_mm=nozzle)
        assert s.raised == pytest.approx(tall)
        m = printprep.make_stand_mesh(s, 30.0, peg=True)
        assert m.is_watertight and m.body_count == 1
        out = (m.triangles - [0, printprep._base_box(s)[2], printprep.PLATE_FOOT]) @ slope
        lab = m.metadata["stand_parts"]
        for part in ("logo", "text"):
            mine = out[lab == printprep.STAND_PARTS.index(part)]
            assert np.isclose(mine.min(), printprep.TEXT_FOOT_MM, atol=1e-5) and np.isclose(mine.max(), tall, atol=1e-5)
        assert ((lab == 0) & (np.abs(out - printprep.TEXT_FOOT_MM) < 1e-5).all(1)).any()        # the step around it


def test_stands_have_sharp_exact_edges(tmp_path):
    """Every flat face, chamfer and letter comes out exact, with no steps from a grid."""
    from PIL import Image, ImageDraw
    logo = tmp_path / "logo.png"
    im = Image.new("L", (400, 300), 0)
    d = ImageDraw.Draw(im)
    d.polygon([(0, 0), (399, 0), (200, 299)], fill=255)
    d.polygon([(80, 40), (320, 40), (200, 220)], fill=0)       # a hole
    im.save(logo)
    for size in ((90, 40), (400, 300)):
        s = printprep.StandSpec(3.0, -2.0, 40.0, 4.0, 2.2, 6.0, 30.0)
        printprep._plan_rect(s, *size, "Colossus Bomb & Co", "1:100", str(logo))
        m = printprep.make_stand_mesh(s, 30.0, peg=True)
        assert m.is_watertight and m.is_winding_consistent and m.body_count == 1 and m.volume > 0
        x0, x1, y0, y1 = printprep._base_box(s)
        base = m.triangles[m.metadata["stand_parts"] == 0].reshape(-1, 3)
        assert np.allclose([base.min(0), base.max(0)], [[x0, y0, 0], [x1, y1, s.base_t]], atol=1e-6)
        # the lettering leans out over the front edge by a hair
        assert y0 - 0.3 < m.bounds[0][1] <= y0 and np.isclose(m.bounds[1][2], s.base_t + 30 + 6 - 0.4)
        assert _sharp_edges(m, (1, 2, 3)) < 0.5
        # 1.5 mm chamfers all around the bottom, and on the top edges but the plate's
        v = m.vertices
        lo, hi = v[np.abs(v[:, 2]) < 1e-6], v[(np.abs(v[:, 2] - s.base_t) < 1e-6) & (np.hypot(v[:, 0] - 3, v[:, 1] + 2) > 5)]
        assert np.allclose([lo[:, 0].min(), lo[:, 0].max(), lo[:, 1].min(), lo[:, 1].max()],
                           [x0 + 1.5, x1 - 1.5, y0 + 1.5, y1 - 1.5], atol=1e-6)
        assert np.allclose([hi[:, 0].min(), hi[:, 0].max(), hi[:, 1].min(), hi[:, 1].max()],
                           [x0 + 1.5, x1 - 1.5, y0 + printprep._bevel_run(s), y1 - 1.5], atol=1e-6)
        # the base itself is only a handful of planes, plus the round post
        slope = np.array([0, -math.sin(math.radians(printprep.PLATE_ANGLE)), math.cos(math.radians(printprep.PLATE_ANGLE))])
        out = (m.triangles_center - [0, y0, printprep.PLATE_FOOT]) @ slope      # in front of the plate: the lettering's foot
        base = np.unique(np.round(m.face_normals[(m.metadata["stand_parts"] == 0) & (out < 1e-6) & (m.triangles_center[:, 2] < s.base_t - 1e-6)], 4), axis=0)
        assert len(base) <= 13
        assert len(m.faces) < 60_000
    s = printprep.StandSpec(0.0, 0.0, 40.0, 4.0, 2.2, 6.0, 30.0)
    m = printprep.make_stand_mesh(s, 30.0, peg=True)           # round
    assert m.is_watertight and abs(m.extents[0] - 60) < 0.02 and abs(m.extents[1] - 60) < 0.02


def test_attached_stand_is_one_solid_and_keeps_the_paint(tmp_path):
    ball = trimesh.creation.icosphere(subdivisions=4, radius=20)
    ball.apply_translation([0, 0, 60])
    s = printprep.StandSpec(0.0, 0.0, 40.2, 4.0, 2.2, 6.0, 30.0)
    printprep._plan_rect(s, 100, 80, "Hi there", "1:100")
    m, part, source = printprep.join_stand(ball, s, 30.0, log=lambda *_: None)
    assert m.is_watertight and m.body_count == 1
    assert set(part) == {-1, 0, 2, 3, 4} and ((source >= 0) == (part < 0)).all()
    # each model face still lies on the face it says it came from
    k = np.nonzero(part < 0)[0]
    off = np.einsum("ij,ij->i", m.triangles_center[k] - ball.triangles_center[source[k]], ball.face_normals[source[k]])
    assert np.abs(off).max() < 1e-3
    # a model that isn't closed still prints, as overlapping shells
    torn = trimesh.Trimesh(ball.vertices, ball.faces[5:], process=False)
    m, part, source = printprep.join_stand(torn, s, 30.0, log=lambda *_: None)
    assert len(m.faces) == len(part) == len(source) and (source >= 0).sum() == len(torn.faces)


def _camo_panel(tmp_path, cells=8, tiling=1.0):
    """A plate wearing a two-color checker camo on its second uv set, the way paints.py
    leaves one, beside a plain red block. The first uv set is no use (all zero)."""
    import json

    from scsandbox import models, paints
    px = 16
    col = np.zeros((cells * px, cells * px, 3))
    on = (np.indices(col.shape[:2]) // px).sum(axis=0) % 2 == 1
    col[on], col[~on] = (0.09, 0.1, 0.07), (0.015, 0.015, 0.015)
    png = paints._pattern_png(col, tiling)
    pos = np.array([[0, 0, 0], [10, 0, 0], [10, 0, -10], [0, 0, -10]], np.float32)     # y up
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
           "nodes": [{"name": "panel", "mesh": 0}, {"name": "block", "mesh": 1}], "meshes": [],
           "materials": [{"name": "camo", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}},
                         {"name": "red", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.01, 0.01, 1]}}]}
    b = b""
    b, ti = paints._add_texture(doc, b, png)
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": ti, "texCoord": 1}
    for k, shift in enumerate((0.0, 10.0)):
        at = {}
        b, at["POSITION"] = paints._add_array(doc, b, pos + np.float32([shift, 0, 0]), True)
        b, at["TEXCOORD_0"] = paints._add_array(doc, b, uv * 0, False)
        b, at["TEXCOORD_1"] = paints._add_array(doc, b, uv, False)
        b, ix = paints._add_array(doc, b, np.array([[0, 1, 2, 0, 2, 3]], np.uint32).reshape(-1, 1), False, indices=True)
        doc["meshes"].append({"primitives": [{"attributes": at, "indices": ix, "material": k}]})
    paints._name_pattern_uvs(doc, {0: 1})
    assert json.dumps(doc["meshes"][1]).count(paints.PATTERN_UV) == 0      # only on the camo's faces
    path = tmp_path / "panel.glb"
    models._write_glb(path, doc, b, 2)
    parts = printprep.load_parts(path, [])
    for _, m in parts:
        m.apply_transform(printprep.Y_UP_TO_Z_UP)                          # x 0..20, y 0..10
    return parts


def _slab_over(parts):
    """A closed print surface over the parts, in triangles about as big as the camo's squares."""
    m = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(*_box_arrays([20, 10, 1]), max_edge=2.5))
    m.apply_translation([10, 5, -0.4])
    return m


def _by_look(colors):
    """Indices of the red, then the rest from dark to light."""
    rgb = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors]
    order = sorted(range(len(rgb)), key=lambda k: sum(rgb[k]))
    red = max(order, key=lambda k: rgb[k][0] - rgb[k][1])
    return [red] + [k for k in order if k != red]


def test_camo_prints_in_its_own_colors_with_square_corners(tmp_path):
    parts = _camo_panel(tmp_path, cells=4)
    cut, faces, colors = printprep.paint_mesh(_slab_over(parts), parts, 4, log=lambda *_: None, detail_mm=1.0)
    assert len(colors) == 3 and cut.is_watertight
    c = cut.triangles_center
    top = cut.face_normals[:, 2] > 0.9
    camo = top & (c[:, 0] < 9.5)
    red, dark, light = _by_look(colors)
    assert set(faces[top & (c[:, 0] > 10.5)]) == {red + 1}
    # every spot has the checker's color: 2.5 mm squares, corners and all
    x, y = (c[camo, 0] // 2.5).astype(int), (c[camo, 1] // 2.5).astype(int)
    area = cut.area_faces[camo]
    right = (faces[camo] == light + 1) == ((x + y) % 2 == 1)
    assert area[right].sum() / area.sum() > 0.97


def test_a_pattern_too_fine_to_print_shows_its_average(tmp_path):
    parts = _camo_panel(tmp_path, cells=8, tiling=5.0)                     # 0.25 mm squares
    cut, faces, colors = printprep.paint_mesh(_slab_over(parts), parts, 4, log=lambda *_: None)
    assert len(colors) == 2
    red, camo = _by_look(colors)
    assert 0x30 < int(colors[camo][1:3], 16) < 0x50                                              # between the camo's two


def test_soft_edges_in_a_pattern_go_to_the_nearest_patch():
    from scsandbox import patterns
    img = np.zeros((40, 60, 3), np.uint8)
    img[:, 30:] = 200
    img[:, 27:33] = np.linspace(20, 180, 6)[None, :, None]                 # black fading into light
    img[:5] = 100                                                          # a mid grey of its own
    labels, colors = patterns.flat_colors(img)
    assert sorted(colors[:, 0]) == [0, 100, 200]
    grey = int(np.argmin(np.abs(colors[:, 0] - 100)))
    assert not (labels[10:] == grey).any() and (labels[1:4] == grey).all()


def test_a_patch_at_the_limit_is_painted_alike_left_and_right():
    x, y = np.meshgrid(np.arange(-3, 3.01, 0.2), np.arange(-4, 4.01, 0.2), indexing="ij")
    v = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    n, area = np.tile([0, 0, 1.0], (len(v), 1)), np.full(len(v), 0.04)
    at = np.arange(x.size).reshape(x.shape)
    edges = np.vstack([np.c_[at[:-1].ravel(), at[1:].ravel()], np.c_[at[:, :-1].ravel(), at[:, 1:].ravel()]])
    middle = np.array([0.1, 0, 0]), np.array([0, -1.0, 0])
    out = np.abs(v[:, 1])
    thin, wide = (np.abs(out - 2) < 0.15).astype(int), (np.abs(out - 2) < 0.5).astype(int)
    left = v[:, 1] > 0

    def painted(lab, model, now=None, kept=None):
        return lab[paintcut._alike_both_sides(v, area, n, edges, lab, lab if now is None else now, model, 2, 0.5, middle, kept)]
    # a stripe that was widened on the left and dropped on the right: the side closer to the model counts
    assert (painted(np.where(left, wide, 0), thin) == 0).all()
    assert (painted(np.where(left, 0, wide), thin) == 0).all()
    fat = (np.abs(out - 2) < 0.3).astype(int)
    assert (painted(np.where(left, wide, 0), fat) == wide).all()
    # the model itself has it on one side only, or there is nothing opposite
    one = np.where(left, fat, 0)
    assert (painted(np.where(left, wide, 0), one) == np.where(left, wide, 0)).all()
    # bars too fine to line up, a hatch with its braces: one side lost them all, the other kept a few
    row, hatch = at.ravel() // at.shape[1], (np.abs(v[:, 0]) < 2) & (np.abs(out - 2) < 0.9)
    bars = np.where(hatch, (row + left) % 3 > 0, 0)
    lab = painted(np.where(left | (v[:, 0] < 0.5), hatch, 0), bars).reshape(x.shape)
    assert (lab == lab[:, ::-1]).all() and lab[10, 10] == 1
    # a line painted like the model on both sides stays, though it runs a little farther out on one
    line = (out < np.where(left, 1.9, 2.1)).astype(int)
    lab = np.where(np.abs(out - 1.8) < 0.05, 0, line)
    assert (painted(lab, line) == lab).all()
    # and so does one that was moved, as long as only a sliver of paint differs
    assert (painted(line, (out < 1.5).astype(int)) == line).all()
    moved = (out < np.where(left, 1.9, 2.7)).astype(int)
    assert (painted(moved, (out < 1.5).astype(int)) == (out < 1.9)).all()
    # what counts is how it comes out: that sliver can be what makes the rest of the paint go
    assert (painted(line, (out < 1.5).astype(int), np.where(left, line, 0)) == (out < 1.9)).all()
    # a line that is whole on one side is whole on both, however close to the model the gap is
    broken = np.where(np.abs(v[:, 0]) < 0.9, 0, wide)
    for lab in (np.where(left, wide, broken), np.where(left, broken, wide)):
        assert (painted(lab, thin) == broken).all()
        assert (painted(lab, thin, kept=lab > 0) == wide).all()
    # that goes for the line, not for paint that joins two of them
    two = (np.abs(out - 1) < 0.35) | (np.abs(out - 3) < 0.35)
    lab = two | (left & (np.abs(v[:, 0]) < 0.7) & (np.abs(out - 2) < 0.8))
    kept = two | (lab & (np.abs(out - 2) < 0.05))
    assert (painted(lab.astype(int), two.astype(int), kept=kept) == two).all()

    # dots right at the smallest size that is printed stay on both sides or on neither
    def dots(here, there):
        lab = np.zeros(len(v), int)
        for y, many in ((2, here), (-2, there)):
            lab[np.argsort(np.hypot(v[:, 0], v[:, 1] - y), kind="stable")[:many]] = 1
        return lab, paintcut._drop_islands(edges, area, lab, 1.0, v, n, middle)
    for here, there, stay in ((27, 24, True), (18, 26, True), (24, 24, False), (27, 0, True), (24, 0, False)):
        lab, now = dots(here, there)
        assert (now == lab * stay).all()
    # one that is far too small goes all the same
    lab, now = dots(27, 8)
    assert (now == lab * left).all()


def _windowed_hull(hull_rgb, glass_rgb, seal_rgb=None, stripe_rgb=None):
    """A box hull with a 10 x 10 mm window on top (in a 3 mm seal), and a stripe far from it."""
    from scsandbox import panellines, printprep

    def slab(size, at, rgb, glass=False):
        m = trimesh.creation.box(size)
        m.apply_translation(at)
        m.metadata.update(rgb=rgb, kind=panellines.GLASS if glass else panellines.PAINTED)
        return m
    parts = [("hull", slab((60, 30, 10), (0, 0, 0), hull_rgb)), ("window", slab((10, 10, 1), (0, 0, 4.7), glass_rgb, True))]
    if seal_rgb:
        parts.append(("seal", slab((16, 16, 1), (0, 0, 4.6), seal_rgb)))
    if stripe_rgb:
        parts.append(("stripe", slab((8, 30, 1), (25, 0, 4.7), stripe_rgb)))
    body = trimesh.creation.box((60, 30, 10.4))
    for _ in range(6):
        body = body.subdivide()
    return body, parts, printprep


def _painted_window(colors, **kw):
    import numpy as np
    body, parts, printprep = _windowed_hull(**kw)
    faces, hexes = printprep.paint_faces(body, parts, colors, log=lambda *_: None)
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], float)
    c = body.triangles_center
    top = c[:, 2] > 5.1
    in_window = top & (np.abs(c[:, :2]).max(axis=1) < 4)
    slot = np.bincount(faces[in_window]).argmax() - 1
    away = top & (c[:, 0] < -15)
    return rgb, slot, np.bincount(faces[away]).argmax() - 1, printprep


def test_windows_never_print_in_the_color_around_them():
    import numpy as np
    black, white, grey = (34, 34, 38), (235, 235, 235), (138, 140, 142)
    for colors in (2, 4):
        for hull, glass in ((black, (22, 22, 22)), (white, white), (grey, grey), ((74, 104, 132), (22, 22, 22)), (white, (22, 22, 22))):
            rgb, window, body, pp = _painted_window(colors, hull_rgb=hull, glass_rgb=glass)
            lab = pp._lab(rgb)
            assert np.linalg.norm(lab[window] - lab[body]) >= pp.GLASS_DE, (colors, hull, glass, rgb)
    # a black seal around it counts as well as the hull
    rgb, window, body, pp = _painted_window(4, hull_rgb=white, glass_rgb=(22, 22, 22), seal_rgb=black)
    assert np.linalg.norm(pp._lab(rgb) - pp._lab(rgb[window]), axis=1).tolist().count(0) == 1
    assert np.sort(np.linalg.norm(pp._lab(rgb) - pp._lab(rgb[window]), axis=1))[1] >= pp.GLASS_DE


def test_windows_share_a_filament_used_elsewhere_and_cost_the_least_different_color():
    black, white, red = (34, 34, 38), (235, 235, 235), (143, 30, 26)
    # dark glass in a white hull with a black stripe elsewhere: two filaments do
    rgb, window, body, _ = _painted_window(4, hull_rgb=white, glass_rgb=(22, 22, 22), stripe_rgb=black)
    assert len(rgb) == 2 and rgb[window].max() < 60
    # red stripe, black hull, no filament to spare but the glass still gets its own
    rgb, window, body, _ = _painted_window(3, hull_rgb=black, glass_rgb=(22, 22, 22), stripe_rgb=red)
    assert len(rgb) == 3 and any(abs(rgb - red).max(axis=1) < 3)


def test_a_windshield_is_not_a_shield():
    """The F7A Mk II's canopy glass is called windshield_ext, and "shield" is on the list of
    parts to leave out (the energy bubble), so it printed as an open frame."""
    from scsandbox import config, relief
    skip = [re.compile(p) for p in config.DEFAULTS["print"]["exclude_nodes"]]
    assert relief.left_out(skip, "shield_bubble") and relief.left_out(skip, "hull", "Shield_01")
    assert not relief.left_out(skip, "windshield_ext") and not relief.left_out(skip, "Wind_Shield")
    assert relief.left_out(skip, "windshield_damaged") and relief.left_out(skip, "windshield_lod2")


def test_headlights_do_not_cost_the_hull_one_of_its_greys():
    """The F7A Mk II: 14 mm2 of headlights took a filament, and two dark greys that make up
    three quarters of the ship were printed as one."""
    import numpy as np
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors = np.array([[36, 37, 37], [66, 66, 67], [89, 89, 88], [195, 195, 194], printprep.NEUTRAL_RGB], float)
    paint.glass = np.arange(5) == 4
    paint.pattern_colors = [[1, 2]]
    # the lamp touches all of them but the third
    points = np.array([[0, 0, 0], [0, 2, 0], [50, 0, 0], [0, 0, 2], [0, 1, 1]], float)

    def slots(glass):
        area = np.array([12149.0, 10232, 4255, 2507, glass])
        paint.choose_filaments(np.arange(5), area, 4, points)
        assert len(paint.hexes) == 4
        return paint.slot
    slot = slots(13.6)
    assert len(set(slot[:4])) == 4                          # every hull color stays
    assert slot[4] in (slot[2], slot[3])                    # and the lamps still stand out
    assert len(set(slots(300)[:4])) == 4                    # nor for a canopy
    slot = slots(900)
    assert slot[4] not in slot[:4]                          # this much glass gets its own


def test_glass_is_told_by_its_material():
    from scsandbox import printprep
    for name in ("x_mtl_Glass_Ext_01", "x_mtl_glass", "x_mtl_Glass_DarkTint", "x_mtl_window_02", "x_mtl_windshield"):
        assert printprep.is_glass(name), name
    for name in ("x_mtl_trim_window_frits_040", "x_mtl_Cockpit_Glass_Trim", "x_mtl_nose_point_color_around_glass",
                 "x_mtl_fiberglass", "x_mtl_hull_paint", ""):
        assert not printprep.is_glass(name), name
    assert printprep.is_glass("x_mtl_canopy_a", {"x_mtl_canopy_a"})
    assert not printprep.is_glass("x_mtl_screen_glass", {"x_mtl_screen_glass"})   # a display


def test_freeing_a_filament_for_glass_spares_the_big_hull_colors():
    """The Railen: two greys, purple and a few thin cyan strips in four colors."""
    import numpy as np
    from scsandbox import printprep
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors = np.array([[150, 150, 150], [96, 96, 98], [90, 40, 110], [170, 215, 215], [255, 255, 255]], float)
    paint.glass = np.array([False, False, False, False, True])
    paint.pattern_colors = []
    seen, area = np.arange(5), np.array([37520.0, 10729, 3224, 71, 209])
    points = np.array([[0, 0, 0], [50, 0, 0], [100, 0, 0], [150, 0, 0], [0, 1, 0]], float)   # glass in the light grey
    touching = np.array([[0, 0, 0], [0, 2, 0], [100, 0, 0], [150, 0, 0], [0, 1, 0]], float)   # in both greys
    paint.choose_filaments(seen, area, 2, touching)
    assert paint.slot[0] != paint.slot[1] and paint.slot[4] == paint.slot[1]
    for colors in (2, 4):
        paint.choose_filaments(seen, area, colors, points)
        assert len(paint.hexes) <= colors
        assert paint.slot[0] != paint.slot[1], colors                      # both greys stay
        assert paint.slot[4] != paint.slot[0], colors                      # and the glass shows
    assert len({paint.slot[i] for i in (0, 1, 2)}) == 3


def test_specks_give_their_filament_to_a_color_the_model_shows_more_of():
    """The PTV: brown seats printed in the hull's green while a few light bolts had two
    of the six filaments."""
    import numpy as np
    from scsandbox import printprep
    seat, bumper, green, bolt, wheel, tyre, light, glass = range(8)
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors = np.array([[70, 58, 44], [53, 52, 52], [62, 68, 51], [95, 95, 87], [23, 23, 24],
                             [42, 42, 42], [144, 144, 144], [255, 255, 255]], float)
    paint.glass = np.arange(8) == glass
    paint.pattern_colors = []
    area = np.array([11.7, 34, 16.8, 0.4, 11.7, 14.9, 0.3, 10.3])
    paint.choose_filaments(np.arange(8), area, 6)
    assert len(paint.hexes) == 6
    assert paint.slot[seat] not in (paint.slot[green], paint.slot[bumper])
    assert paint.slot[glass] == paint.glass_filament and list(paint.slot).count(paint.glass_filament) == 1
    # two dark grays aren't worth a filament each
    assert paint.slot[bumper] == paint.slot[tyre]
    # small details keep a filament where nothing bigger needs it
    area[seat] = 0.5
    paint.choose_filaments(np.arange(8), area, 6)
    assert paint.slot[bolt] != paint.slot[light]
    # and so does a pattern's color, however little there is of it
    area[seat] = 11.7
    paint.pattern_colors = [[green, bolt], [green, light]]
    paint.choose_filaments(np.arange(8), area, 6)
    assert len({paint.slot[i] for i in (green, bolt, light)}) == 3


def test_a_stripe_is_measured_all_along_not_at_a_few_random_spots(monkeypatch):
    """The Apollo's roof window: its thin frame was a stripe or not depending on which spots
    were picked, and the window came out whole or in pieces."""
    import numpy as np
    from scsandbox import paintcut
    nx, ny, step = 1201, 81, 0.05
    x, y = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step, indexing="ij")
    V = np.stack([x.ravel(), y.ravel(), np.zeros(nx * ny)], axis=1)
    N = np.tile([0.0, 0.0, 1.0], (len(V), 1))
    i = np.arange(nx * ny).reshape(nx, ny)
    edges = np.vstack([np.stack([i[:-1].ravel(), i[1:].ravel()], 1), np.stack([i[:, :-1].ravel(), i[:, 1:].ravel()], 1),
                       np.stack([i[:-1, :-1].ravel(), i[1:, 1:].ravel()], 1)])
    wide = 0.205 + 0.05 * np.sin(np.arange(121) * 2.4)      # a hair over the limit in the middle

    def color_at(p, n):
        w = wide[np.clip((p[:, 0] / 0.5).astype(int), 0, 120)]
        return (np.abs(p[:, 1] - 2.0) < w / 2).astype(int)
    rng, found = np.random.default_rng, set()
    for seed in range(6):
        monkeypatch.setattr(np.random, "default_rng", lambda *a, seed=seed: rng(seed))
        lab, _, _ = paintcut._whole_lines(V, N, edges, color_at(V, N), color_at, 1.0, 1.0)
        found.add(int(lab.sum()))
    assert len(found) == 1


def test_light_gray_does_not_make_pale_windows_where_the_hull_has_black():
    """The Apollo Triage: light gray came close enough to clear glass to serve for it."""
    import numpy as np
    from scsandbox import printprep
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors = np.array([[28, 28, 28], [84, 96, 108], [172, 182, 190], [110, 40, 40], [124, 124, 124]], float)
    black, blue, light, red, glass = range(5)
    paint.glass = np.arange(5) == glass
    paint.pattern_colors = []
    points = np.zeros((5, 3))
    around = np.array([200, 200, 15, 30, 0], float)
    paint._around_glass = lambda *a: around
    area = np.array([4000, 5000, 3000, 1500, 290], float)
    # a gray like pale blue, and one like the glass itself
    for hull, gray in (((84, 96, 108), (172, 182, 190)), ((13, 85, 85), (164, 164, 164))):
        paint.colors[[blue, light]] = hull, gray
        for colors in (4, 6):
            paint.choose_filaments(np.arange(5), area, colors, points)
            assert paint.slot[glass] == paint.slot[black], (gray, colors)
    # glass with a color of its own keeps a filament like it
    paint.colors[[blue, light, glass]] = (165, 164, 164), (200, 140, 50), (196, 134, 60)
    paint.choose_filaments(np.arange(5), area, 4, points)
    assert paint.slot[glass] == paint.slot[light]
    # and clear glass a pale blue (the Railen)
    paint.colors[[blue, light, glass]] = (84, 96, 108), (138, 194, 222), (138, 140, 142)
    paint.choose_filaments(np.arange(5), area, 6, points)
    assert paint.slot[glass] == paint.slot[light]
    # and in a black hull black windows would be lost
    paint.colors[[blue, light, glass]] = (84, 96, 108), (172, 182, 190), (124, 124, 124)
    around = np.array([400, 30, 15, 0, 0], float)
    paint.choose_filaments(np.arange(5), np.array([9000, 2000, 3000, 1500, 290], float), 4, points)
    assert paint.slot[glass] != paint.slot[black]


def test_windows_are_the_same_color_at_every_print_size():
    """The Apollo Triage's were black at 100 mm and pale at 200: 2 mm around the glass there
    is little more than its black frame."""
    import numpy as np
    from scsandbox import printprep
    x, y = (v.ravel() for v in np.meshgrid(np.arange(-50, 50, 0.25), np.arange(-15, 15, 0.25)))
    r = np.hypot(x, y)
    # glass, its frame, the hull, and light gray far from the glass
    seen = np.where(r < 4, 3, np.where(r < 5, 0, np.where(x < -30, 2, 1)))
    for scale in (0.8, 1.0, 1.5, 2.0, 4.0):
        paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
        paint.colors = np.array([[39, 39, 39], [158, 34, 34], [164, 164, 164], [124, 124, 124]], float)
        paint.glass = np.arange(4) == 3
        paint.pattern_colors = []
        points = np.stack([x, y, np.zeros(len(x))], 1) * scale
        paint.choose_filaments(seen, np.full(len(x), (0.25 * scale) ** 2), 4, points)
        assert paint.slot[3] == paint.slot[0], scale


def test_two_thin_lines_side_by_side_leave_one():
    """The 300i has a black line beside a gray one under each wing's front edge. The one that
    took over the other's room was taken away after that, and both were gone."""
    import numpy as np
    from scsandbox import paintcut
    nx, ny = 151, 31
    x, y = np.meshgrid(np.linspace(0, 60, nx), np.linspace(0, 12, ny), indexing="ij")
    i = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    sheet = trimesh.Trimesh(np.stack([x.ravel(), y.ravel(), np.zeros(nx * ny)], 1),
                            np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), process=False)
    for black, gray in ((0.3, 0.3), (0.3, 0.5), (0.3, 0.7), (0.5, 0.5), (0.7, 0.7)):
        def color_at(p, n):
            t = p[:, 1] - 6 + 0.02 * (p[:, 0] - 30)
            return np.where((t >= 0) & (t < black), 1, np.where((t >= black) & (t < black + gray), 2, 0))
        m, lab = paintcut.cut_paint_lines(sheet, color_at, 3, detail_mm=1.0, nozzle_mm=0.8, log=lambda *_: None)
        line = m.triangles_center[lab > 0]
        assert len(np.unique(line[:, 0].astype(int))) >= 57, (black, gray)      # from end to end
        assert m.area_faces[lab > 0].sum() > 0.5 * 60, (black, gray)


def _painted_sheet(color_at, middle=None, only=lambda x, y: True, size=24):
    """How much of a square sheet is painted (1) in each half of it, as (y > 0, y < 0).
    only(x, y): count what is there. size: how long its sides are (mm)."""
    at = np.linspace(-size / 2, size / 2, 54)
    i = np.arange(54 * 54).reshape(54, 54)
    a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    sheet = trimesh.Trimesh(np.stack([np.repeat(at, 54), np.tile(at, 54), np.zeros(54 * 54)], 1),
                            np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), process=False)
    m, lab = paintcut.cut_paint_lines(sheet, lambda p, n: color_at(p[:, 0], p[:, 1]).astype(int), 2, detail_mm=1.0, nozzle_mm=0.8,
                                      log=lambda *_: None, middle=middle)
    x, y, _ = m.triangles_center.T
    return [m.area_faces[(lab == 1) & (y * s > 0) & only(x, y)].sum() for s in (1, -1)]


def test_the_narrow_end_of_a_patch_is_widened_or_ends():
    """The gray slots in the Alpha Wolf's tail get narrower toward one end. That end was cut off,
    however little it was short of a printed line."""
    def tail(width):
        return _painted_sheet(lambda x, y: ((np.abs(x) < 3) & (y > -8) & (y < 0)) | ((np.abs(x - 0.1) < width / 2) & (y >= 0) & (y < 3)),
                              only=lambda x, y: y > 0.5)[0]
    assert tail(0.35) == 0
    for width in (0.6, 0.8, 1.1):
        assert 0.8 < tail(width) / (2.5 * max(width, 1)) < 1.25, width


def test_small_panels_in_a_thin_frame_keep_their_color():
    """The Storm has two gray lamps side by side in a thin black frame. Widened to what a nozzle
    can print, the frame left too little of them, and they came out black."""
    def lamp(x, y):
        return (np.abs(np.abs(x) - 0.975) < 0.775) & (np.abs(y) < 1.5)
    for size in (10.6, 11.3, 12):
        black = _painted_sheet(lambda x, y: (np.abs(x) < 2.15) & (np.abs(y) < 1.9) & ~lamp(x, y), only=lamp, size=size)
        assert sum(black) < 0.1 * 9.3, size


def test_ground_too_busy_to_print_takes_the_color_most_of_it_has():
    """The slats on the Redeemer's rear guns are too fine to be printed one by one, and the guns
    came out all black there, the color of the gaps between them."""
    from scipy.spatial import cKDTree
    def ground(x, y):
        return (np.abs(x) < 2) & (np.abs(y) < 1.5)
    for share in (0.15, 0.65):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            grains, some = cKDTree(rng.uniform(-3, 3, (3000, 2))), rng.random(3000) < share
            painted = sum(_painted_sheet(lambda x, y: ground(x, y) & some[grains.query(np.c_[x, y])[1]], only=ground, size=8)) / 12
            assert painted > 0.8 if share > 0.5 else painted < 0.1, (share, seed)


def test_a_patch_of_paint_keeps_its_corners():
    painted = []
    for x0, y0 in ((-3, 2.6), (3.1, 2.6), (-3, 7.7), (3.1, 7.7)):
        # what is there within 0.7 mm of the corner: a quarter of a disc, less what is rounded off
        near = _painted_sheet(lambda x, y: (x > -3) & (x < 3.1) & (y > 2.6) & (y < 7.7), only=lambda x, y: np.hypot(x - x0, y - y0) < 0.7)[0]
        painted.append(near / (np.pi * 0.7 ** 2 / 4))
    assert min(painted) > 0.75 and max(painted) < 1.35


def _line_between(width, slope, ends=None):
    """A thin line between two other colors on a square sheet, for a 0.4 mm nozzle: how wide it
    is printed over each mm of its way. ends(x): how wide it is there instead."""
    at, i = np.linspace(-12, 12, 54), np.arange(54 * 54).reshape(54, 54)
    a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    sheet = trimesh.Trimesh(np.stack([np.repeat(at, 54), np.tile(at, 54), np.zeros(54 * 54)], 1),
                            np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), process=False)
    long = np.hypot(1, slope)

    def color_at(p, n):
        off = p[:, 1] - 0.1 - slope * p[:, 0]
        wide = width if ends is None else ends(p[:, 0])
        return np.where(np.abs(off) < wide / 2 * long, 1, np.where(off > 0, 2, 0))
    m, lab = paintcut.cut_paint_lines(sheet, color_at, 3, detail_mm=0.5, nozzle_mm=0.4, log=lambda *_: None)
    return np.histogram(m.triangles_center[lab == 1, 0], np.arange(-10, 11.0), weights=m.area_faces[lab == 1])[0] / long


def test_a_hairline_between_two_colors_is_whole():
    """The orange line between the Alpha Wolf's red nose and its black belly is thinner than the
    triangles. It was only seen where a vertex fell on it, and came out as a row of dashes."""
    for width in (0.16, 0.2):
        for slope in (0.1, 0.35):
            assert _line_between(width, slope).min() > 0.2, (width, slope)


def test_a_bar_stays_when_hairlines_go_on_from_it():
    """A light bar on the Redeemer's turret was left out along with the hairlines at its ends."""
    widths = _line_between(0, 0.1, lambda x: np.where(np.abs(x) < 2, 0.3, 0.1))
    assert widths[9:11].min() > 0.3
    assert max(widths[:6].max(), widths[14:].max()) < 0.05


def test_a_line_printed_in_part_is_finished():
    """One just short of the limit on half of its way is printed all along, one that is short of
    it everywhere isn't."""
    assert _line_between(0, 0.1, lambda x: np.where(x < -1, 0.17, 0.145)).min() > 0.1
    assert _line_between(0.13, 0.1).max() < 0.05
    assert _line_between(0, 0.1, lambda x: np.where(x < -4, 0.17, 0.125))[10:].max() < 0.05


def test_a_line_hardly_wider_than_printed_keeps_its_end():
    """The stripe beside the 315p's engine deck is 0.6 mm wide and runs out to a hair. It stopped
    7 mm early."""
    widths = _line_between(0, 0.1, lambda x: np.where(x < 2, 0.58, np.clip(0.58 - 0.07 * (x - 2), 0.16, 1)))
    assert widths[1:16].min() > 0.3


def test_a_dot_of_paint_keeps_its_size():
    """Straightening the paint lines pulled small rings together: a dot 1.6 mm across vanished
    while one of 1.3 mm stayed, and one of 3 mm lost a third."""
    for size in (1.3, 1.6, 2.0, 3.0, 5.0):
        dot = _painted_sheet(lambda x, y: np.hypot(x - 0.1, y - 5) < size / 2)[0]
        assert abs(dot / (np.pi * size ** 2 / 4) - 1) < 0.15, size
        bar = _painted_sheet(lambda x, y: (np.abs(x - 0.1) < size) & (np.abs(y - 5) < size / 2))[0]
        assert abs(bar / (2 * size ** 2) - 1) < 0.15, size


def test_a_thin_line_on_one_side_only_stays_there():
    middle = np.zeros(3), np.array([0, 1.0, 0])
    for width in (0.25, 0.4, 0.6):
        left, right = _painted_sheet(lambda x, y: (np.abs(y - 5) < width / 2) & (np.abs(x) < 8), middle)
        assert left > 0.75 * 16 and right == 0, width


def test_a_line_ends_alike_left_and_right():
    """The line along the 300i's sides runs out into a hairline that isn't as thin everywhere and
    slips between the vertices once. It had a gap there and a blob past it, on one side only."""
    def width(x, gap):
        hairline = np.where(np.floor(4 * x) % 4 == 1, 0.28, 0.12) * (np.abs(x - gap) > 0.125)
        return np.where(np.abs(x + 4.5) < 4.5, 0.5, np.where(np.abs(x - 2) < 2, hairline, 0))
    middle = np.zeros(3), np.array([0, 1.0, 0])
    for whole in (1, -1):
        sides = _painted_sheet(lambda x, y: np.abs(np.abs(y) - 5) < width(x, np.where(y * whole > 0, 9, 2.1)) / 2, middle)
        assert abs(sides[0] - sides[1]) < 0.3 and 9 < min(sides) and max(sides) < 10.3


def test_an_accent_color_goes_before_a_second_dark_gray():
    """The Apollo Lifeline: its red stripes printed in dark brown at 4 and 5 colors, while
    two dark grays had a filament each."""
    import numpy as np
    from scsandbox import printprep
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors = np.array([[13, 14, 14], [28, 28, 28], [42, 42, 42], [53, 53, 53], [34, 28, 28],
                             [13, 85, 85], [165, 164, 164], [108, 38, 38], [124, 124, 124]], float)
    black, _, gray, gray2, _, teal, light, red, glass = range(9)
    area = np.array([650, 2150, 1180, 1210, 310, 2670, 2650, 730, 290], float)
    around = np.array([45, 155, 82, 143, 26, 109, 205, 71, 0], float)
    paint.glass = np.arange(9) == glass
    paint.pattern_colors = []
    paint._around_glass = lambda *a: around
    points = np.zeros((9, 3))
    paint.choose_filaments(np.arange(9), area, 5, points)
    assert list(paint.slot).count(paint.slot[red]) == 1 and list(paint.slot).count(paint.slot[glass]) == 1
    paint.choose_filaments(np.arange(9), area, 4, points)
    assert len(paint.hexes) == 4 and list(paint.slot).count(paint.slot[red]) == 1
    assert len({paint.slot[i] for i in (black, teal, light, red)}) == 4
    assert paint.slot[glass] == paint.slot[black]           # dark windows, not red or teal ones
    # where nearly all around the windows is dark they'd be lost in it
    around = np.array([145, 355, 182, 243, 26, 109, 45, 21, 0], float)
    paint.choose_filaments(np.arange(9), area, 4, points)
    assert paint.slot[glass] != paint.slot[black]
    # a pattern keeps both of its dark grays
    paint.pattern_colors = [[black, gray, gray2]]
    paint.choose_filaments(np.arange(9), area, 5, points)
    assert paint.slot[black] != paint.slot[gray2]


def _palette(shares: dict, colors: int):
    """The filaments a model gets with these colors: {(r, g, b): how much of it, in percent}."""
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors, paint.glass, paint.pattern_colors = np.array(list(shares), float), np.zeros(len(shares), bool), []
    paint.choose_filaments(np.arange(len(shares)), np.array(list(shares.values()), float), colors)
    return paint, dict(zip(shares, paint.slot))


def test_black_guns_and_dark_red_trim_do_not_share_a_filament():
    """The Redeemer has about as much of the one as of the other, and its turrets came out dark
    red. The hull's dark gray is close to black, so at four colors that is what the guns get."""
    red, black, brass = (61, 13, 13), [(0, 0, 0), (2, 2, 2), (8, 8, 8), (24, 24, 24)], (174, 112, 50)
    shares = {(46, 46, 46): 42.24, (61, 59, 59): 24.92, (38, 38, 38): 22.85, **dict(zip(black, (0.15, 0.75, 0.43, 0.21))), red: 1.98,
              (140, 140, 140): 2.37, brass: 0.53, (180, 180, 180): 1.5, (231, 231, 231): 0.54}
    def rgb(hexcolor):
        return [int(hexcolor[i:i + 2], 16) for i in (1, 3, 5)]
    for colors in (3, 4, 5, 6):
        paint, slot = _palette(shares, colors)
        assert len(paint.hexes) == colors and paint.hexes[slot[red]] == "#3D0D0D" and list(paint.slot).count(slot[red]) == 1
        for c in black:
            assert max(rgb(paint.hexes[slot[c]])) < 56 and np.ptp(rgb(paint.hexes[slot[c]])) < 3
        # a little brass without a filament doesn't tint the gray one it falls to
        assert paint.colors[paint.odd].tolist() == ([list(brass)] if colors == 3 else [])
        assert colors > 3 or np.ptp(rgb(paint.hexes[slot[brass]])) < 3


def test_a_bright_accent_goes_before_a_second_dark_gray():
    """The Colossus bomb: its red ribs are a hundredth of it, and came out black at four colors."""
    red, dark, black = (196, 0, 0), (54, 54, 54), (27, 27, 27)
    shares = {(204, 204, 204): 52.86, (138, 140, 142): 15.5, (160, 160, 160): 14.14, dark: 10.97, black: 5.55, red: 0.98}
    paint, slot = _palette(shares, 4)
    assert paint.hexes[slot[red]] == "#C40000" and slot[dark] == slot[black] and not paint.odd.any()
    # with three there is none to spare: it is a small part in another color
    paint, slot = _palette(shares, 3)
    assert paint.colors[paint.odd].tolist() == [list(red)]


def test_a_small_part_without_a_filament_takes_the_color_around_it():
    """The Gladius has a red hose on its green side. At four colors it came out tan."""
    def box(extents, at, rgb):
        m = trimesh.creation.box(extents)
        m.apply_translation(at)
        m.metadata["rgb"] = rgb
        return m
    green, white, orange = (60, 90, 60), (235, 235, 235), (230, 120, 30)
    # a thin wing, white below, with an orange square on the green side
    parts = [("top", box([40, 20, 0.5], [0, 0, 0.25], green)), ("below", box([40, 20, 0.5], [0, 0, -0.25], white)),
             ("lamp", box([6, 6, 0.4], [5, 2, 0.4], orange))]
    v, f = trimesh.remesh.subdivide_to_size(*_box_arrays([40.3, 20.3, 1.4]), max_edge=0.8)
    for colors in (2, 3):
        told = {}
        (m,), (faces,), hexes = printprep.paint_meshes([(trimesh.Trimesh(v, f), None)], parts, colors, log=lambda *_: None,
                                                       detail_mm=1.0, report=told)
        shown = {h: m.area_faces[(faces == i + 1) & (m.face_normals[:, 2] > 0.9)].sum() for i, h in enumerate(hexes)}
        assert sorted(hexes) == sorted(["#3C5A3C", "#EBEBEB", "#E6781E"][:colors])
        assert shown["#EBEBEB"] == 0 and (35 < shown["#E6781E"] < 41 if colors == 3 else shown["#3C5A3C"] > 800)
        # and the app can say which ones more filaments would bring back
        assert told["blended"] == (["Orange #E6781E"] if colors == 2 else [])


def test_a_thin_blue_accent_gets_a_filament_and_the_windows_do_not_take_it():
    """The 600i's blue is half a percent of it. At three colors it was gone, because the blue tinted
    the gray it shared a filament with. At six the smoked windows were printed in it as well."""
    blue, gray, smoke, smoke2 = (50, 126, 183), (110, 110, 110), (28, 28, 28), (50, 50, 51)
    shares = {(172, 172, 172): 31473, (50, 50, 50): 23599, gray: 813, (231, 231, 231): 639, blue: 300, (223, 223, 223): 245,
              (75, 75, 75): 104, (79, 79, 79): 99, (143, 141, 136): 66, (104, 99, 100): 43, (31, 128, 189): 15, (185, 113, 83): 4,
              smoke: 1405, smoke2: 598}
    near = {(172, 172, 172): 857, (50, 50, 50): 215, blue: 21, (223, 223, 223): 25}
    far = {(172, 172, 172): 1922, (50, 50, 50): 690, blue: 40, (223, 223, 223): 25}
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors, paint.pattern_colors, area = np.array(list(shares), float), [], np.array(list(shares.values()), float)
    paint.glass = np.array([c in (smoke, smoke2) for c in shares])
    paint._around_glass = lambda seen, area, points, reach=None: np.array([(far if reach else near).get(c, 0) for c in shares], float)
    points = np.zeros((len(shares), 3))
    points[0, 0] = 200.0
    for colors in (3, 4, 5, 6):
        paint.choose_filaments(np.arange(len(shares)), area, colors, points)
        slot = dict(zip(shares, paint.slot))
        assert paint.hexes[slot[blue]] in ("#327EB7", "#317EB7") and not paint.odd[list(shares).index(blue)], colors
        assert slot[smoke] == slot[smoke2] == slot[(50, 50, 50)], colors      # dark windows, as in the game
        assert (slot[gray] != slot[(50, 50, 50)]) and (colors == 3 or slot[gray] != slot[(172, 172, 172)])


def test_a_few_red_lamps_do_not_take_a_filament():
    """The 600i has 1 mm2 of red lamps in all: at six colors they had a filament and nothing was printed in it."""
    shares = {(172, 172, 172): 31473, (50, 50, 50): 25600, (110, 110, 110): 813, (231, 231, 231): 639, (50, 126, 183): 300,
              (223, 223, 223): 245, (75, 75, 75): 104, (79, 79, 79): 99, (143, 141, 136): 66, (185, 113, 83): 4, (252, 22, 22): 1.1}
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors, paint.pattern_colors, paint.glass = np.array(list(shares), float), [], np.zeros(len(shares), bool)
    red = list(shares).index((252, 22, 22))
    for size, own in ((1.1, False), (40.0, True)):
        area = np.array([*list(shares.values())[:-1], size], float)
        paint.choose_filaments(np.arange(len(shares)), area, 6)
        assert (np.abs(paint.colors[red] - [int(paint.hexes[paint.slot[red]][i:i + 2], 16) for i in (1, 3, 5)]).max() < 5) == own
        assert paint.odd[red] != own            # without one they take the color around them


def test_a_little_brown_does_not_take_the_filament_of_light_gray():
    """The red 300i at four colors, one of them for the windows: some brown had a filament, while
    its light gray missiles were printed in one dark gray with everything black."""
    red, brown = (148, 34, 22), [(98, 86, 66), (126, 95, 64), (105, 104, 98)]
    black, gray = [(13, 13, 13), (22, 22, 22), (2, 2, 2)], [(182, 169, 149), (200, 200, 200), (175, 175, 175), (225, 225, 225)]
    shares = {red: 76.31, **dict(zip(black, (9.83, 2.29, 0.72))), **dict(zip(gray, (1.45, 0.78, 0.4, 0.24))),
              **dict(zip(brown, (0.77, 0.26, 0.08))), (66, 56, 56): 1.36, (61, 61, 61): 0.72}
    paint, slot = _palette(shares, 3)
    assert len({slot[c] for c in black}) == len({slot[c] for c in gray}) == 1
    assert len({slot[red], slot[black[0]], slot[gray[0]]}) == 3
    # the brown is one of the small parts that blend in, until there are more filaments
    assert paint.hexes[slot[red]] == "#942216" and sorted(paint.colors[paint.odd].tolist()) == sorted(map(list, brown))
    # but the dark red stripes of the black 315p, four times as much, are worth one
    stripes, grays = (64, 13, 13), {(182, 169, 149): 2.12, (66, 56, 56): 1.37, (200, 200, 200): 0.89, (98, 86, 66): 0.79,
                                    (61, 61, 61): 0.66, (138, 140, 142): 0.55, (126, 95, 64): 0.29, (110, 110, 110): 0.24}
    paint, slot = _palette({(13, 13, 13): 80.53, (22, 22, 22): 2.3, (34, 34, 34): 2.19, stripes: 4.02, **grays}, 3)
    assert paint.hexes[slot[stripes]] == "#400D0D"


def test_a_filament_shows_the_color_that_needs_it_most():
    """The white and blue 315p: some brown shared a filament with the blue of its stripes. The mix
    was so far off that all of them blended in, and no part of the print was blue."""
    blue, brown = (38, 34, 158), [(98, 86, 66), (126, 95, 64), (92, 92, 92)]
    shares = {(250, 250, 250): 64.15, (13, 13, 13): 9.93, (22, 22, 22): 2.3, (174, 174, 174): 6.45, (138, 140, 142): 2.74,
              (182, 169, 149): 2.12, (200, 200, 200): 0.89, (66, 56, 56): 1.37, (61, 61, 61): 0.66, blue: 4.02,
              **dict(zip(brown, (0.79, 0.29, 0.18)))}
    for colors in (4, 5, 6):
        paint, slot = _palette(shares, colors)
        assert paint.hexes[slot[blue]] == "#26229E" and not paint.odd[list(shares).index(blue)]
    # at 100 mm there's a little more of the grays and browns than of the blue: they look about
    # right in black, and still the filament went to them
    shares = {(250, 250, 250): 64.43, (13, 13, 13): 10.48, (174, 174, 174): 6.59, blue: 3.82, (22, 22, 22): 2.29, (138, 140, 142): 1.81,
              (182, 169, 149): 1.79, (66, 56, 56): 1.53, (200, 200, 200): 0.87, (98, 86, 66): 0.8, (61, 61, 61): 0.68, (126, 95, 64): 0.28,
              (64, 64, 64): 0.28, (50, 50, 50): 0.24, (110, 110, 110): 0.24, (64, 64, 69): 0.16, (34, 34, 34): 0.1, (108, 108, 108): 0.18}
    for colors in (4, 5, 6):
        paint, slot = _palette(shares, colors)
        assert paint.hexes[slot[blue]] == "#26229E" and not paint.odd[list(shares).index(blue)]


def test_a_free_filament_goes_to_a_small_part_in_another_color():
    """The Hawk's grays are so much alike that four filaments do. With five picked, the little dark
    red it has gets the last one."""
    red, wine = (121, 13, 13), (93, 34, 22)
    shares = {(98, 98, 97): 507, (38, 38, 39): 450, (143, 146, 143): 35, red: 8, wine: 2.7}
    paint, slot = _palette(shares, 4)
    assert len(paint.hexes) == 4 and paint.colors[paint.odd].tolist() in ([], [list(wine)])
    paint, slot = _palette(shares, 5)
    assert len(paint.hexes) == 5 and paint.hexes[slot[wine]] == "#5D2216" and not paint.odd.any()


def test_a_small_color_shares_the_filament_of_the_windows():
    """The Gladius has amber windows, and its tan stripes came out green for want of a filament."""
    tan, glass = (163, 135, 83), (136, 113, 77)
    shares = {(109, 118, 98): 524, (61, 66, 56): 275, (110, 110, 110): 42, (160, 160, 160): 60, (248, 248, 248): 15, tan: 27, glass: 9}
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors, paint.pattern_colors, area = np.array(list(shares), float), [], np.array(list(shares.values()), float)
    paint.glass = np.arange(len(shares)) == len(shares) - 1
    for beside_it in (False, True):         # (next to the windows it would hide them)
        around = np.array([2, 60, 0, 3, 0, 40 if beside_it else 0, 0], float)
        paint._around_glass = lambda *a: around
        paint.choose_filaments(np.arange(len(shares)), area, 4, np.zeros((len(shares), 3)))
        slot = dict(zip(shares, paint.slot))
        assert len(paint.hexes) == 4 and (slot[tan] == slot[glass]) is not beside_it
        assert paint.colors[paint.odd].tolist() == ([list(tan)] if beside_it else [])


@pytest.mark.parametrize("along", (True, False))
def test_a_small_panel_blends_in_as_one_piece(along):
    """The tan panels on the Gladius's wings lie between dark and light green. By the nearest color
    a ragged line ran down their middle."""
    def box(extents, at, rgb):
        m = trimesh.creation.box(extents)
        m.apply_translation(at)
        m.metadata["rgb"] = rgb
        return m
    dark, light, orange = (40, 60, 40), (200, 210, 200), (230, 120, 30)
    parts = [("left", box([40, 10, 1], [0, -5, 0], dark)), ("right", box([40, 10, 1], [0, 5, 0], light)),
             ("stripe", box([30, 2, 0.4] if along else [2, 16, 0.4], [0, 0, 0.4], orange))]
    v, f = trimesh.remesh.subdivide_to_size(*_box_arrays([40.3, 20.3, 1.4]), max_edge=0.8)
    (m,), (faces,), hexes = printprep.paint_meshes([(trimesh.Trimesh(v, f), None)], parts, 2, log=lambda *_: None, detail_mm=1.0)
    assert sorted(hexes) == ["#283C28", "#C8D2C8"]
    x, y, _ = m.triangles_center.T
    top = m.face_normals[:, 2] > 0.9
    if along:       # all of it goes to one side, and the line is the edge of the stripe
        assert len(set(faces[top & (abs(y) < 0.8) & (abs(x) < 14)])) == 1
        assert len(set(faces[top & (y > 1.2)])) == len(set(faces[top & (y < -1.2)])) == 1
    else:           # it runs across both, and changes where they do
        for side in (y > 0.4, y < -0.4):
            assert len(set(faces[top & side])) == 1
    assert faces[top & (y > 5)][0] != faces[top & (y < -5)][0]


@pytest.mark.parametrize("width", (3.0, 1.0))
def test_a_thin_line_that_blends_in_goes_half_to_either_side(width):
    """The orange edge of the red panels on the Alpha Wolf's wings. All of it in one color, the red
    jumped from one side of that line to the other halfway along."""
    square = [[-15, -6, 0], [15, -6, 0], [15, 6, 0], [-15, 6, 0]], [[0, 1, 2], [0, 2, 3]]
    mesh = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(*map(np.array, square), max_edge=0.4), process=True)
    y = mesh.triangles_center[:, 1]
    small, nearest = abs(y) < width / 2, (y > 0).astype(int)
    color = paintcut.whole_panels(mesh, nearest, small, width / 2 - abs(y[small]))
    assert np.array_equal(color[~small], nearest[~small])
    assert len(set(color[small])) == 1 if width > 2 else np.array_equal(color, nearest)


def test_a_slot_between_plates_is_as_wide_as_on_the_model():
    """The print's skin lies a bit outside of the model. By the surface nearest to it the plates
    beside a slot got wider, and the slots in the Alpha Wolf's tail too narrow to print."""
    parts = []
    for y, width, top, rgb in ((0, 9, -0.25, (150, 150, 150)), (2.2, 3, 0, (30, 30, 30)), (-2.2, 3, 0, (30, 30, 30))):
        m = trimesh.creation.box([20, width, 1])
        m.apply_translation([0, y, top - 0.5])
        m.metadata["rgb"] = rgb
        parts.append(("plate", m))
    paint = printprep.SurfacePaint(parts)
    paint.choose_filaments(np.arange(2), np.ones(2), 2)
    y = np.linspace(-2, 2, 801)
    for skin in (0.05, 0.15):
        seen = paint.filament(np.stack([0 * y, y, 0 * y + skin], 1), np.tile([0, 0, 1.0], (len(y), 1)))
        assert abs(4 * (seen == paint.hexes.index("#969696")).mean() - 1.4) < 0.15, skin


def test_filament_colors_do_not_hang_on_one_lucky_start():
    """The Asgard: its grey engines printed in the hull's beige while a few light bits
    kept a filament, or not, depending on how the surface happened to be sampled."""
    import numpy as np
    from scsandbox import printprep
    beige, dark, grey, light, red, glass = range(6)
    paint = printprep.SurfacePaint.__new__(printprep.SurfacePaint)
    paint.colors = np.array([[106, 99, 86], [46, 46, 44], [142, 142, 142], [201, 201, 201], [134, 0, 0], [255, 255, 255]], float)
    paint.glass = np.arange(6) == glass
    paint.pattern_colors = []
    points = np.array([[0, 0, 0], [50, 0, 0], [100, 0, 0], [150, 0, 0], [200, 0, 0], [50, 1, 0]], float)   # glass in the dark
    area = np.array([15300.0, 17800, 2300, 145, 307, 175])
    rng = np.random.default_rng(5)
    for _ in range(20):
        about = area * rng.uniform(0.95, 1.05, 6)
        paint.choose_filaments(np.arange(6), about, 4, points)     # one of the four goes to the glass
        assert len({paint.slot[i] for i in (beige, dark, grey, glass)}) == 4, paint.hexes
        paint.choose_filaments(np.arange(6), about, 5, points)
        assert len({paint.slot[i] for i in (beige, dark, grey, red, glass)}) == 5, paint.hexes


def test_a_figures_base_is_under_both_feet(tmp_path):
    """The base was centered on the post in one leg: the other foot of a wide stance hung in
    the air beside it."""
    import numpy as np
    from dataclasses import replace
    from scsandbox import printprep
    legs = [trimesh.creation.box((0.16, 0.9, 0.24), trimesh.transformations.translation_matrix((x, 0.45, z)))
            for x, z in ((-0.45, 0.0), (0.4, 0.25))]
    body = trimesh.creation.box((1.05, 0.9, 0.5), trimesh.transformations.translation_matrix((0, 1.3, 0.1)))
    glb = tmp_path / "figure.glb"
    trimesh.Scene({"a": legs[0], "b": legs[1], "c": body}).export(glb)
    for shape in ("round", "rect"):
        opts = replace(printprep.PrintOptions(), figure=True, stand="attached", stand_shape=shape, size_mm=150, voxel_mm=1.0)
        parts = printprep.load_parts(glb, [])
        printprep._orient_and_scale(parts, 150, 0, 0, 0, False)
        g = printprep.voxelize(parts, opts, extra_mm=0.0, log=lambda *_: None)
        spec = printprep.plan_stand(g, opts, lambda *_: None)
        x0, x1, y0, y1 = printprep._base_box(spec)
        y0 += spec.text_band
        v = np.vstack([m.vertices for _, m in parts])
        feet = v[v[:, 2] < v[:, 2].min() + 1][:, :2]
        if shape == "rect":
            assert (feet >= (x0, y0)).all() and (feet <= (x1, y1)).all()
        else:
            assert (np.linalg.norm(feet - ((x0 + x1) / 2, (y0 + y1) / 2), axis=1) < spec.base_r).all()
        # as wide as the base was asked to be, but still in the middle of the feet
        spec = printprep.plan_stand(g, replace(opts, stand_base_w_mm=60, stand_base_d_mm=50), lambda *_: None)
        x0, x1, _, _ = printprep._base_box(spec)
        assert abs(x1 - x0 - 60) < 1e-6
        assert abs((x0 + x1) / 2 - (feet[:, 0].min() + feet[:, 0].max()) / 2) < 2


def test_the_viewer_shows_a_figure_standing_on_its_base(tmp_path):
    """The preview put the base a ship's stand height below the figure, not at its feet."""
    from dataclasses import replace
    from scsandbox import printprep
    boxes = [((0.16, 0.9, 0.24), (-0.3, 0.45, 0.0)), ((0.16, 0.9, 0.24), (0.3, 0.45, 0.1)), ((0.8, 0.9, 0.5), (0, 1.3, 0.1))]
    glb = tmp_path / "figure.glb"
    trimesh.Scene({str(i): trimesh.creation.box(size, trimesh.transformations.translation_matrix(at))
                   for i, (size, at) in enumerate(boxes)}).export(glb)
    for stand in ("attached", "peg"):
        opts = replace(printprep.PrintOptions(), figure=True, stand=stand, size_mm=150, stand_height_mm=30)
        r = printprep.peg_preview(glb, opts, lambda *_: None)
        assert abs(r["base"]["top"][1]) < 0.01        # meters: at the soles
        stand_mesh = trimesh.load(r["stand_glb"], force="mesh")
        assert stand_mesh.bounds[0][1] < -0.03 and stand_mesh.bounds[1][1] >= r["top"][1] - 0.01


def _figure(tmp_path, *boxes):
    glb = tmp_path / "figure.glb"
    trimesh.Scene({str(i): trimesh.creation.box(size, trimesh.transformations.translation_matrix(at))
                   for i, (size, at) in enumerate(boxes)}).export(glb)
    return glb


LEGS = ((0.2, 0.9, 0.3), (-0.3, 0.45, 0.0)), ((0.2, 0.9, 0.3), (0.3, 0.45, 0.1)), ((0.8, 0.9, 0.5), (0, 1.3, 0.1))


def _inside(mesh, points) -> np.ndarray:
    """Which points are in a closed mesh, by how much of the view around each it takes up."""
    out = []
    for p in np.asarray(points, float):
        a, b, c = np.moveaxis(mesh.triangles - p, 1, 0)
        la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        over = np.einsum("ij,ij->i", a, np.cross(b, c))
        under = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
        out.append(abs(np.arctan2(over, under).sum()) > math.pi)
    return np.array(out)


def _bodies(monkeypatch, glb, out, opts):
    """What an export writes, before it is laid out on the plate, its stand and what it logs."""
    seen, said, plan, layout = {}, [], printprep.plan_stand, printprep._layout
    monkeypatch.setattr(printprep, "plan_stand", lambda *a, **k: seen.setdefault("spec", plan(*a, **k)))
    monkeypatch.setattr(printprep, "_layout", lambda bodies: (seen.update((n, m.copy()) for n, m in bodies), layout(bodies)))
    printprep.prepare(glb, out, opts, log=said.append)
    monkeypatch.undo()
    return seen, said


@pytest.mark.parametrize("shape", ["round", "rect"])
def test_a_figure_stands_on_its_base_without_a_post(tmp_path, monkeypatch, shape):
    """A thick post went up between the legs to the crotch."""
    glb = _figure(tmp_path, *LEGS)
    for stand in ("attached", "peg"):
        # a ship's leaning and post height don't count
        opts = printprep.PrintOptions(figure=True, stand=stand, stand_shape=shape, size_mm=100, voxel_mm=0.4, format="stl",
                                      tilt_deg=15, roll_deg=10, stand_height_mm=30, stand_posts=2)
        seen, _ = _bodies(monkeypatch, glb, tmp_path / stand, opts)
        spec, model = seen["spec"], seen["model"]
        assert model.is_watertight and spec.balance > 0
        between = [[x, y, z] for x in (-3, 0, 3) for y in (-8, 0, 8) for z in (3.0, 15.0, 40.0)]
        assert not _inside(model, between).any()
        low = model.bounds[0][2]
        if stand == "attached":
            assert low == pytest.approx(spec.top_z + printprep.SOLES_IN_MM - spec.base_t, abs=1e-3)
            assert model.body_count == 1
        else:
            assert abs(low - spec.top_z) < 0.5 and spec.pins == 2
            # both feet on the base, and nothing higher than it but the pins inside the feet
            stand_mesh = seen["stand"]
            v = stand_mesh.vertices[stand_mesh.vertices[:, 2] > spec.base_t + 1e-3]
            at = np.array([p[:2] for p in printprep.all_posts(spec)])
            assert (np.linalg.norm(v[:, None, :2] - at, axis=2).min(axis=1) < spec.peg_r + 1e-3).all()
            assert at[:, 0].min() < -10 and at[:, 0].max() > 10


@pytest.mark.parametrize("size", [75, 150])
def test_a_figures_base_is_not_bigger_than_it_needs(tmp_path, size):
    """Every base was at least 50 mm wide and 9 mm thick with a name on it, under a 75 mm figure too."""
    glb = _figure(tmp_path, ((0.1, 0.9, 0.28), (-0.13, 0.45, 0)), ((0.1, 0.9, 0.28), (0.13, 0.45, 0)), ((0.6, 0.9, 0.3), (0, 1.3, 0)))
    parts = printprep.load_parts(glb, [])
    printprep._orient_and_scale(parts, size, 0, 0, 0, False)
    for shape, text in (("round", ""), ("rect", ""), ("rect", "Marine")):
        opts = printprep.PrintOptions(figure=True, stand="attached", stand_shape=shape, stand_text=text, size_mm=size, voxel_mm=0.5)
        g = printprep.voxelize(parts, opts, extra_mm=0.0, log=lambda *_: None)
        spec = printprep.plan_stand(g, opts, lambda *_: None)
        x0, x1, y0, y1 = printprep._base_box(spec)
        assert max(x1 - x0, y1 - y0) < 0.45 * size + spec.text_band and spec.base_t < 0.1 * size
        assert spec.balance > 0.13 * size
        # as big as it was asked to be
        spec = printprep.plan_stand(g, printprep.replace(opts, stand_base_w_mm=80), lambda *_: None)
        x0, x1, _, _ = printprep._base_box(spec)
        assert x1 - x0 == pytest.approx(80)


def test_a_figures_pins_fit_their_holes(tmp_path, monkeypatch):
    glb = _figure(tmp_path, *LEGS)
    opts = printprep.PrintOptions(figure=True, stand="peg", size_mm=75, voxel_mm=0.2, format="stl")
    seen, _ = _bodies(monkeypatch, glb, tmp_path / "out", opts)
    spec, model, stand = seen["spec"], seen["model"], seen["stand"]
    assert spec.pins == 2
    top = stand.vertices[stand.vertices[:, 2] > spec.base_t + 0.3] + [0, 0, spec.top_z - spec.base_t]
    assert len(top) and not _inside(model, top).any()
    # and the holes stay inside the feet
    for x, y, z, _ in printprep.all_posts(spec):
        ring = [[x + math.cos(a) * r, y + math.sin(a) * r, z + spec.peg_depth / 2] for a in np.linspace(0, 6, 12)
                for r in (spec.peg_r + spec.clearance + 0.4,)]
        assert _inside(model, ring).all()


@pytest.mark.parametrize("stand", ["attached", "peg"])
def test_a_foot_a_hair_above_the_ground_is_on_the_base_too(tmp_path, monkeypatch, stand):
    """A kneeling figure's back foot hovered 0.2 to 0.7 mm over the base."""
    a, b, body = LEGS
    heel = (0.2, 0.9, 0.1), (0.3, 0.455, 0.2)           # and an arch: this one ends 5 mm above the ground
    toe = (0.2, 0.892, 0.1), (0.3, 0.454, -0.1)
    glb = _figure(tmp_path, a, ((0.2, 0.88, 0.3), (0.3, 0.45, 0.05)), heel, toe, body)
    opts = printprep.PrintOptions(figure=True, stand=stand, size_mm=150, voxel_mm=0.4, format="stl")
    seen, _ = _bodies(monkeypatch, glb, tmp_path / "out", opts)
    spec, model = seen["spec"], seen["model"]
    z = 0.4 + (spec.base_t if stand == "attached" else spec.top_z)
    if stand == "attached":
        assert model.body_count == 1
        z = model.bounds[0][2] + spec.base_t + 0.2
    mm = 150 / 1.75
    under = [[x * mm, -y * mm, z] for x in (0.23, 0.37) for y in (-0.05, 0.0, 0.1, 0.2)]
    holes = printprep.all_posts(spec)
    under = [q for q in under if all(math.dist(q[:2], h[:2]) > spec.peg_r + 1 for h in holes)]
    assert len(under) > 4 and _inside(model, under).all()


def test_feet_too_small_for_pins_are_glued_on(tmp_path, monkeypatch):
    thin = [((0.03, 0.9, 0.05), (x, 0.45, 0.0)) for x in (-0.2, 0.2)] + [((0.5, 0.9, 0.3), (0, 1.3, 0))]
    glb = _figure(tmp_path, *thin)
    opts = printprep.PrintOptions(figure=True, stand="peg", size_mm=75, voxel_mm=0.2, format="stl")
    seen, said = _bodies(monkeypatch, glb, tmp_path / "out", opts)
    assert seen["spec"].pins == 0 and any("glue" in line for line in said)
    assert seen["stand"].bounds[1][2] == pytest.approx(seen["spec"].base_t)
    r = printprep.peg_preview(glb, opts, lambda *_: None)
    assert r["tops"] == [] and "glue" in r["note"] and printprep.stand_spots(glb, opts) == []


def test_a_figures_pins_are_where_the_viewer_shows_them(tmp_path, monkeypatch):
    glb = _figure(tmp_path, *LEGS)
    opts = printprep.PrintOptions(figure=True, stand="peg", size_mm=100, voxel_mm=0.4, format="stl")
    shown = printprep.peg_preview(glb, opts, lambda *_: None)
    opts.stand_at = printprep.stand_spots(glb, opts)
    assert np.allclose(sorted(opts.stand_at), sorted(shown["tops"]), atol=1e-3)
    seen, _ = _bodies(monkeypatch, glb, tmp_path / "out", opts)
    mm = 100 / 1.75
    printed = sorted((x, y) for x, y, _, _ in printprep.all_posts(seen["spec"]))
    assert np.allclose(printed, sorted((x * mm, -z * mm) for x, _, z in opts.stand_at), atol=1.5)


@pytest.mark.parametrize("posts", [1, 2])
def test_a_ships_post_is_where_the_viewer_shows_it(tmp_path, monkeypatch, posts):
    """The MOLE's peg was 22 mm away from where the viewer had it: the finer grid saw bumps there."""
    glb = tmp_path / "ship.glb"
    trimesh.Scene(trimesh.creation.box((3, 1.6, 10))).export(glb)
    seen, plan = [], printprep.plan_stand

    def watched(g, opts, log=print, at=None, soles=None):
        if at is None and g.pitch < 1:          # the finer grid would rather have it elsewhere
            opts = printprep.replace(opts, stand_forward_mm=20.0, stand_side_mm=6.0)
        seen.append((g.pitch, plan(g, opts, log, at)))
        return seen[-1][1]
    monkeypatch.setattr(printprep, "plan_stand", watched)
    opts = printprep.PrintOptions(size_mm=100, voxel_mm=0.4, stand="peg", stand_posts=posts, format="stl")
    printprep.peg_preview(glb, opts, log=lambda *_: None)
    printprep.prepare(glb, tmp_path / "out", opts, log=lambda *_: None)
    (coarse, shown), (fine, printed) = seen[0], seen[-1]
    assert fine < coarse
    spots = [sorted((x, y) for x, y, _, _ in printprep.all_posts(s)) for s in (shown, printed)]
    assert len(spots[0]) == posts and np.allclose(*spots, atol=1.0)
    assert printed.peg_depth == shown.peg_depth


@pytest.mark.parametrize("more", [{}, {"tilt_deg": 20, "roll_deg": 15}, {"stand_posts": 2, "scale": 80}])
def test_the_print_follows_the_viewers_model_when_its_own_would_lead_elsewhere(tmp_path, monkeypatch, more):
    """The two are different exports of the same ship, and small differences moved the post by 7 mm."""
    shown_ship, printed_ship = tmp_path / "preview.glb", tmp_path / "print.glb"
    hull = trimesh.creation.box((3, 1.6, 10))
    trimesh.Scene(hull).export(shown_ship)
    tail = trimesh.creation.box((3, 4, 3), trimesh.transformations.translation_matrix([0, 2, -3.4]))
    trimesh.Scene([hull, tail]).export(printed_ship)      # heavier at the back
    opts = printprep.PrintOptions(size_mm=100, voxel_mm=0.4, stand="peg", format="stl", **more)
    shown = np.array(printprep.stand_spots(shown_ship, opts))
    assert np.allclose(shown, printprep.peg_preview(shown_ship, opts, log=lambda *_: None)["tops"], atol=2e-3)
    assert np.abs(shown - printprep.stand_spots(printed_ship, opts)).max() > 0.2      # meters
    seen, plan, pose = {}, printprep.plan_stand, printprep._orient_and_scale
    monkeypatch.setattr(printprep, "plan_stand", lambda *a, **k: seen.setdefault("spec", plan(*a, **k)))
    monkeypatch.setattr(printprep, "_orient_and_scale", lambda *a, **k: seen.setdefault("pose", pose(*a, **k)))
    printprep.prepare(printed_ship, tmp_path / "out", printprep.replace(opts, stand_at=shown.tolist()), log=lambda *_: None)
    want = sorted(trimesh.transform_points(shown, seen["pose"][1])[:, :2].tolist())
    assert np.allclose(sorted((x, y) for x, y, _, _ in printprep.all_posts(seen["spec"])), want, atol=1.0)


def test_a_post_given_a_spot_too_thin_for_its_pin_goes_elsewhere():
    g = printprep.Grid([0, 0, 0], [120, 60, 30], 0.5, pad=2)
    g.v[20:220, 10:110, 30:50] = True
    g.v[100:140, 40:80, 32:50] = False      # only a 1 mm skin here
    opts, said = printprep.PrintOptions(size_mm=120, stand="peg"), []
    spot = (g.origin[0] + 120 * g.pitch, g.origin[1] + 60 * g.pitch)
    s = printprep.plan_stand(g, opts, said.append, [spot])
    assert s.peg_depth > 4 and any("too thin" in m for m in said)
    g.v[100:140, 40:80, 32:50] = True
    s = printprep.plan_stand(g, opts, said.append, [spot])
    assert math.hypot(s.x - spot[0], s.y - spot[1]) < 1.0


def test_with_nothing_broad_around_the_post_takes_the_least_bad_spot():
    """Between the MOLE's front parts, hull hung 6 mm into the post although it hung less a bit farther on."""
    g = printprep.Grid([0, 0, 0], [120, 60, 40], 0.5, pad=2)
    g.v[20:220, 10:110, 40:70] = True
    for x in range(20, 220, 10):
        g.v[x:x + 4, 10:110, 12 if x < 160 else 30:40] = True     # ribs all along, lower ones toward the nose
    s = printprep.plan_stand(g, printprep.PrintOptions(size_mm=120, stand="peg"), log=lambda *_: None)
    assert s.x > g.origin[0] + 158 * g.pitch


def test_the_viewer_shows_no_post_in_a_turret_that_comes_off():
    hull, turret = trimesh.creation.box((100, 40, 20)), trimesh.creation.cylinder(12, 14)
    turret.apply_translation([0, 0, -15])
    turret.metadata["item"] = ("t", "Turret", "turret", None)
    parts = [("hull", hull), ("turret", turret)]
    opts = printprep.PrintOptions(size_mm=100, stand="peg")
    whole, _ = printprep._shown_stand(parts, opts)
    apart, _ = printprep._shown_stand(parts, printprep.replace(opts, pieces="turrets"))
    assert whole.top_z < -20 and abs(apart.top_z + 10) < 1.5


def test_a_character_has_no_post_to_color():
    opts = printprep.PrintOptions(figure=True, stand="peg", stand_base_color="#101010", stand_post_color=printprep.CLEAR)
    colors, slots = printprep.stand_filaments(opts, ["#FFFFFF"])
    assert colors == ["#FFFFFF", "#101010"]
    assert slots[printprep.STAND_PARTS.index("post")] == slots[0]

