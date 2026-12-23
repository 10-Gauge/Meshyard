"""Panel details, the resin surface and hollow prints."""
import numpy as np
import pytest
import trimesh
from PIL import Image

from scsandbox import config, models, printprep, relief

QUIET = {"log": lambda *_: None}
POM = {"semantic": {"is_decal": True, "bundled_fallbacks": ["occlusion_from_height"],
                    "public_params": {"PomDisplacement": 0.01, "PomHeightBias": 0.75}}}


def height_map():
    """64 x 64: flush at 0.75, a groove across the middle and a bolt head beside it."""
    h = np.full((64, 64), 0.75)
    h[31:33] = 0.0
    y, x = np.mgrid[:64, :64]
    h[(x - 16) ** 2 + (y - 14) ** 2 < 9] = 1.0
    return h


def sheet(w=2.0, d=2.0, lift=1.002, name="panel_lines", at=(0, 0)):
    """A flat decal lying on top of a hull whose top is 1 m up (Y up)."""
    m = trimesh.Trimesh([[-w / 2 + at[0], lift, -d / 2 + at[1]], [w / 2 + at[0], lift, -d / 2 + at[1]],
                         [w / 2 + at[0], lift, d / 2 + at[1]], [-w / 2 + at[0], lift, d / 2 + at[1]]],
                        [[0, 2, 1], [0, 3, 2]], process=False)
    occ = Image.fromarray(np.round((1 - height_map()) * 255).astype(np.uint8), "L")
    m.visual = trimesh.visual.TextureVisuals(
        uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
        material=trimesh.visual.material.PBRMaterial(name=name, occlusionTexture=occ.convert("RGB")))
    return m


def write(path, parts, extras=POM):
    """parts: {node name: mesh, or list of meshes that share the node}."""
    scene = trimesh.Scene()
    for name, m in parts.items():
        scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(str(path))
    doc, bin_, v = models._read_glb(path)
    for m in doc.get("materials", []):
        if "occlusionTexture" in m:
            m["extras"] = extras
    models._write_glb(path, doc, bin_, v)
    return path


@pytest.fixture
def ship(tmp_path):
    """An 8 x 2 x 4 m hull with a 2 m decal on its top. At 80 mm that is 1:100."""
    return write(tmp_path / "ship.glb", {"hull": trimesh.creation.box([4, 2, 8]), "plate": sheet()})


def top_height(m, xy):
    """Height of the surface at some spots, seen from above: cuts through the mesh itself,
    whose triangles are long where nothing happens."""
    xy, out = np.asarray(xy, float), np.full(len(xy), np.nan)
    for y in np.unique(xy[:, 1]):
        cut = trimesh.intersections.mesh_plane(m, [0, 1, 0], [0, y + 1e-7, 0])
        a, b = cut[:, 0], cut[:, 1]
        for i in np.nonzero(xy[:, 1] == y)[0]:
            x = xy[i, 0]
            on = (np.minimum(a[:, 0], b[:, 0]) <= x) & (np.maximum(a[:, 0], b[:, 0]) >= x)
            wide = b[on, 0] - a[on, 0]
            t = np.where(np.abs(wide) > 1e-9, (x - a[on, 0]) / np.where(np.abs(wide) > 1e-9, wide, 1), 0)
            out[i] = np.max(a[on, 2] + t * (b[on, 2] - a[on, 2]), initial=-np.inf)
    return out


def test_a_decals_groove_and_bolt_are_cut_into_the_print(ship, tmp_path):
    base = dict(size_mm=80, voxel_mm=0.25, nozzle_mm=0.4, format="stl")
    rep = printprep.prepare(ship, tmp_path / "a", printprep.PrintOptions(**base), **QUIET)
    m = trimesh.load(rep["files"][0])
    assert rep["watertight"] and m.is_watertight
    # the decal's middle is the hull's middle; its length runs along the ship's width
    s = np.linspace(-6, 6, 241)
    along = top_height(m, np.stack([s, np.full_like(s, 0.0)], axis=1))
    flat = np.median(along)
    deep = flat - np.nanmin(along)
    assert 0.32 < deep < 0.46, "a groove one nozzle deep"
    assert abs(s[along < flat - 0.8 * deep].mean()) < 0.1
    wide = (along < flat - deep / 2).sum() * (s[1] - s[0])
    assert 0.4 < wide < 1.0, "the groove of the map is 0.63 mm wide here"
    # the bolt stands proud, somewhere on the decal
    g = np.stack(np.meshgrid(np.linspace(-9, 9, 121), np.linspace(-9, 9, 121)), axis=-1).reshape(-1, 2)
    z = top_height(m, g)
    assert 0.15 < np.nanmax(z) - flat < 0.35
    # flat hull takes next to no triangles: the grid's surface has 370,000
    assert len(m.faces) < 8000
    off = printprep.prepare(ship, tmp_path / "b", printprep.PrintOptions(panel_details=False, **base), **QUIET)
    plain = trimesh.load(off["files"][0])
    along = top_height(plain, np.stack([s, np.full_like(s, 0.0)], axis=1))
    assert np.nanmax(along) - np.nanmin(along) < 0.02 and len(plain.faces) < len(m.faces)


def test_a_line_on_the_side_is_shallower_than_one_on_top(ship, tmp_path):
    """Lying flat it has to go through two layers to show. On a side the nozzle draws it."""
    opts = printprep.PrintOptions(size_mm=80, voxel_mm=0.25, format="stl", roll_deg=90)
    m = trimesh.load(printprep.prepare(ship, tmp_path / "a", opts, **QUIET)["files"][0])
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))     # back on its belly
    s = np.linspace(-6, 6, 241)
    along = top_height(m, np.stack([s, np.full_like(s, m.bounds[:, 1].mean())], axis=1))
    assert 0.17 < np.median(along) - np.nanmin(along) < 0.3


def test_a_hatch_seam_too_narrow_to_print_gets_a_line(tmp_path):
    # two hull plates 5 mm apart: 0.05 mm at 1:100
    a, b = trimesh.creation.box([4, 2, 3.995]), trimesh.creation.box([4, 2, 3.995])
    a.apply_translation([0, 0, 2.0]), b.apply_translation([0, 0, -2.0])
    glb = write(tmp_path / "seam.glb", {"fore": a, "aft": b})
    rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(size_mm=80, voxel_mm=0.25, format="stl"), **QUIET)
    m = trimesh.load(rep["files"][0])
    assert m.is_watertight
    s = np.linspace(-6, 6, 241)
    along = top_height(m, np.stack([s, np.full_like(s, 1.0)], axis=1))
    deep = np.median(along) - np.nanmin(along)
    assert 0.32 < deep < 0.46 and abs(s[np.nanargmin(along)]) < 0.15


@pytest.mark.parametrize("half", (0.1, 0.5))
def test_a_seam_that_closes_up_for_a_moment_is_one_line(tmp_path, half):
    """The same two plates, but in the middle the aft one reaches to 0.5 mm from the other."""
    outline = [[x, y] for y in (4, 0.0025) for x in (-2, -half, half, 2)] + [[-half, -0.002], [half, -0.002]]
    faces = [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [5, 6, 9], [5, 9, 8]]
    aft = trimesh.creation.extrude_triangulation(np.array(outline), np.array(faces), 2)
    aft.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    fore = trimesh.creation.box([4, 2, 3.995])
    fore.apply_translation([0, 1, 2.0])
    glb = write(tmp_path / "seam.glb", {"fore": fore, "aft": aft})
    rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(size_mm=80, voxel_mm=0.25, format="stl"), **QUIET)
    m = trimesh.load(rep["files"][0])
    s = np.linspace(-6, 6, 241)
    middle, side = (np.median(z) - np.nanmin(z) for z in (top_height(m, np.stack([s, np.full_like(s, y)], axis=1)) for y in (0, 15)))
    assert m.is_watertight and 0.32 < side < 0.46
    # 2 mm of it closed: the line runs on. 10 mm: there is no seam
    assert middle > 0.32 if half == 0.1 else middle < 0.03


def test_an_open_edge_with_nothing_beside_it_is_no_seam(tmp_path):
    glb = write(tmp_path / "box.glb", {"hull": trimesh.creation.box([4, 2, 8])})
    rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(size_mm=80, voxel_mm=0.25, format="stl"), **QUIET)
    m = trimesh.load(rep["files"][0])
    s = np.linspace(-30, 30, 401)
    along = top_height(m, np.stack([s, np.full_like(s, 1.0)], axis=1))
    assert np.nanmax(along) - np.nanmin(along) < 0.02
    assert rep["triangles"] < 6000


def test_lone_dashes_are_no_lines():
    """Where one plate lies on another, their edges come close here and there."""
    def edge(points, out):
        long = np.full(len(points), 0.1)
        return points, np.broadcast_to(out, points.shape), long
    s, zero = np.arange(0, 1.2, 0.1), np.zeros(12)
    dash = [edge(np.stack([s, zero + y, zero], axis=1), [0, out, 0]) for y, out in ((0, 1.0), (0.1, -1.0))]
    s = np.arange(0, 6, 0.1)
    line = edge(np.stack([s, np.full(60, 9.0), np.zeros(60)], axis=1), [0, 1.0, 0])
    a = np.linspace(0, 2 * np.pi, 31)[:-1]
    ring = np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
    rivet = edge(20 + ring / 2, ring)
    place, away, long = (np.concatenate(x) for x in zip(*dash, line, rivet))
    kept = relief._lines(place, away, long, 0.4)
    assert not kept[:24].any() and kept[24:].all()


def test_a_line_on_a_narrow_slanted_strip_is_even_from_end_to_end():
    """Panel lines are often strips hardly wider than the line down their middle, with the
    map running along them at a slant. Too small a line leaves nothing at all."""
    m = trimesh.creation.box([30, 6, 2]).subdivide_to_size(0.3, 12)
    v, f = np.asarray(m.vertices) + [0, 0, -1 + 0.18], np.asarray(m.faces)
    hull = np.array([[[-20, -5, 0], [20, -5, 0], [20, 5, 0]], [[-20, -5, 0], [20, 5, 0], [-20, 5, 0]]], float)
    on = relief.Surface(v, f, 0.18, 0.68, hull)
    maps = [{"height": height_map(), "flat": 0.75, "depth": 0.0}]
    s = np.linspace(-9, 9, 200)
    for w, shows in ((0.02, False), (0.2, True)):
        tri = np.array([[[-10, -w / 2, 0.01], [10, -w / 2, 0.01], [10, w / 2, 0.01]],
                        [[-10, -w / 2, 0.01], [10, w / 2, 0.01], [-10, w / 2, 0.01]]])
        # half of the map's height lies across the strip, and it slips six repeats along
        uv = np.stack([tri[..., 0] * 4 + tri[..., 1] / w * 6, tri[..., 1] / w / 2 + 0.5], axis=2)
        marks = relief.Relief(tri, uv, np.zeros(2, int), maps).marks(on, relief.SIGMA * 0.4)
        per_mm, _ = np.histogram(marks.place[:, 0], bins=np.arange(-9.5, 9.6, 1.0), weights=marks.fill)
        assert np.allclose(per_mm, -w * 2 / 32, rtol=0.12), "two of the 32 pixels are a groove"
        h = relief.Details(marks, 0.4, 0.24).heights(np.stack([s, 0 * s, 0 * s + 0.18], axis=1),
                                                     np.broadcast_to([0, 0, 1.0], (200, 3)))
        assert (h < -0.2).all() if shows else (np.abs(h) < 0.01).all()


def test_only_sheets_that_lie_bare_leave_marks(tmp_path):
    lid = trimesh.creation.box([3, 0.1, 3])
    lid.apply_translation([0, 1.06, 0])         # a plate over the decal
    glb = write(tmp_path / "lid.glb", {"hull": trimesh.creation.box([4, 2, 8]), "plate": sheet(), "lid": lid})
    rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(size_mm=80, voxel_mm=0.25, format="stl"), **QUIET)
    m = trimesh.load(rep["files"][0])
    s = np.linspace(-6, 6, 241)
    along = top_height(m, np.stack([s, np.full_like(s, 0.0)], axis=1))
    assert np.nanmax(along) - np.nanmin(along) < 0.03


def test_decals_without_a_height_map_are_left_out(tmp_path):
    flat = {"semantic": {"is_decal": True, "bundled_fallbacks": [], "public_params": {}}}
    glb = write(tmp_path / "ship.glb", {"hull": trimesh.creation.box([4, 2, 8]), "plate": sheet()}, extras=flat)
    assert relief.load(glb) is None


def test_the_decal_layer_goes_onto_the_same_parts_of_the_plain_export(tmp_path):
    hull, wing = trimesh.creation.box([4, 2, 8]), trimesh.creation.box([2, 2, 2])
    textured = write(tmp_path / "full.glb", {"hull": hull, "wing": wing, "plate": sheet(), "trim": sheet(0.5, 0.5)},
                     extras={**POM, "source_name": "Trim", "palette_tint": 1})
    plain = write(tmp_path / "plain.glb", {"hull": hull, "wing": wing})
    # in the game's exports a part's own decals share its mesh, and the plain export
    # keeps the parts that are nothing but decals, without a mesh
    doc, bin_, v = models._read_glb(textured)
    at = {n["name"]: i for i, n in enumerate(doc["nodes"])}
    doc["meshes"][at["wing"]]["primitives"] += doc["meshes"][at["trim"]]["primitives"]
    doc["scenes"][0]["nodes"].remove(at["trim"])
    doc["nodes"][at["wing"]]["translation"] = [5, 0, 0]
    models._write_glb(textured, doc, bin_, v)
    doc, bin_, v = models._read_glb(plain)
    # a repair hung the wing on the hull and moved it: its decal has to follow
    wing = next(i for i, n in enumerate(doc["nodes"]) if n["name"] == "wing")
    doc["nodes"][wing]["translation"] = [5, 0.5, 0]
    doc["scenes"][0]["nodes"].remove(wing)
    doc["nodes"][doc["scenes"][0]["nodes"][0]]["children"] = [wing]
    doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
    doc["nodes"].append({"name": "plate"})
    models._write_glb(plain, doc, bin_, v)
    before = [n for n, _ in printprep.load_parts(plain, [])]
    assert relief.load(plain) is None

    assert relief.add_sheets(plain, textured, **QUIET) == 2
    got = relief.load(plain)
    assert len(got) == 4 and len(got.maps) == 1
    assert np.allclose(got.maps[0]["height"], height_map(), atol=0.01)
    places = {tuple(np.round((t.min(axis=0) + t.max(axis=0)) / 2, 3)) for t in got.tri}
    assert places == {(0, 1.002, 0), (5, 1.502, 0)}
    # the sheets are never printed as geometry of their own
    assert [n for n, _ in printprep.load_parts(plain, [])] == before and len(before) == 2
    # nor taken for hull panels by a paint
    doc, bin_, v = models._read_glb(plain)
    assert not {"source_name", "palette_tint"} & {k for m in doc["materials"] for k in m.get("extras") or {}}
    # a weapon that was swapped out stays in the file, but in no scene
    doc["nodes"][doc["scenes"][0]["nodes"][0]]["children"] = []
    models._write_glb(plain, doc, bin_, v)
    assert len(relief.load(plain)) == 2


def test_resin_has_its_own_settings_and_choices_win():
    o = printprep.PrintOptions.from_settings(config.DEFAULTS, material="resin")
    assert (o.voxel_mm, o.nozzle_mm) == (0.05, 0.13) and 0.3 < o.min_feature_mm < 0.5
    o = printprep.PrintOptions.from_settings(config.DEFAULTS, material="resin", voxel_mm=0.1)
    assert (o.voxel_mm, o.nozzle_mm) == (0.1, 0.13)
    o = printprep.PrintOptions.from_settings(config.DEFAULTS)
    assert (o.material, o.voxel_mm, o.nozzle_mm) == ("filament", 0.2, 0.4)
    assert printprep.file_tag(printprep.PrintOptions(material="resin", size_mm=150)) == "150mm_resin"
    with pytest.raises(ValueError):
        printprep.prepare("x.glb", "y", printprep.PrintOptions(material="laser"))


def test_resin_keeps_edges_and_small_gaps(tmp_path):
    """A 40 mm block with a slot 0.5 mm wide and 0.6 mm deep across its top."""
    parts = {}
    for name, size, at in (("low", [40, 5.4, 12], [0, 2.7, 0]), ("left", [19.75, 0.6, 12], [-10.125, 5.7, 0]),
                           ("right", [19.75, 0.6, 12], [10.125, 5.7, 0])):
        parts[name] = trimesh.creation.box(size)
        parts[name].apply_translation(at)
    glb = write(tmp_path / "block.glb", parts)
    base = dict(size_mm=40, format="stl", panel_details=False)
    out = {}
    for name, opts in (("resin", dict(material="resin", voxel_mm=0.05, nozzle_mm=0.13)), ("filament", dict(voxel_mm=0.2))):
        rep = printprep.prepare(glb, tmp_path / name, printprep.PrintOptions(**base, **opts), **QUIET)
        m = out[name] = trimesh.load(rep["files"][0])
        assert m.is_watertight and rep["voxel_mm"] == opts["voxel_mm"]
    grown = {k: float((m.extents - [40, 12, 6]).max()) / 2 for k, m in out.items()}
    if out["resin"].extents[1] > out["resin"].extents[0]:       # the long side lies along y
        grown = {k: float((m.extents - [12, 40, 6]).max()) / 2 for k, m in out.items()}
    assert abs(grown["resin"] - printprep.RESIN_SKIN_MM) < 0.02 and grown["filament"] > 0.14

    def depth(m):       # of the slot, halfway along it
        long = int(np.argmax(m.extents[:2]))
        line = m.section(np.eye(3)[1 - long], m.bounds.mean(axis=0) + np.eye(3)[1 - long] * 2.3)
        p = np.vstack(line.discrete) - m.bounds.mean(axis=0)
        near = p[np.abs(p[:, long]) < 0.2]
        return m.extents[2] / 2 - near[near[:, 2] > 0, 2].min()
    assert depth(out["resin"]) > 0.5
    assert depth(out["filament"]) < 0.3


def test_hollow_prints_keep_their_cavity(tmp_path):
    """The cavity's wall has to face inward: with every shell turned outward the slicer
    fills it again, and the volume comes out as the two added up."""
    glb = write(tmp_path / "box.glb", {"hull": trimesh.creation.box([4, 2, 8])})
    base = dict(size_mm=60, voxel_mm=0.4, format="stl", panel_details=False)
    solid = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(**base), **QUIET)
    for extra in ({}, {"material": "resin"}):
        hollow = printprep.prepare(glb, tmp_path / "b", printprep.PrintOptions(hollow_mm=2.0, **base, **extra), **QUIET)
        m = trimesh.load(hollow["files"][0])
        out, cavity = sorted(m.split(only_watertight=False), key=lambda b: -b.volume)
        assert m.is_watertight and out.volume > 0 > cavity.volume
        assert hollow["volume_cm3"] == pytest.approx((out.volume + cavity.volume) / 1000, abs=0.02)
        assert np.abs((out.extents - cavity.extents) / 2 - 2.0).max() < 0.3
        assert hollow["volume_cm3"] < 0.45 * solid["volume_cm3"]
