"""Panel details, the resin surface and hollow prints."""
import numpy as np
import pytest
import trimesh
from PIL import Image

from scsandbox import config, models, panellines, printprep, relief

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


def sheet(w=2.0, d=2.0, lift=1.002, name="hull_Decal_POM", at=(0, 0), heights=None):
    """A flat decal lying on top of a hull whose top is 1 m up (Y up)."""
    m = trimesh.Trimesh([[-w / 2 + at[0], lift, -d / 2 + at[1]], [w / 2 + at[0], lift, -d / 2 + at[1]],
                         [w / 2 + at[0], lift, d / 2 + at[1]], [-w / 2 + at[0], lift, d / 2 + at[1]]],
                        [[0, 2, 1], [0, 3, 2]], process=False)
    occ = Image.fromarray(np.round((1 - (height_map() if heights is None else heights)) * 255).astype(np.uint8), "L")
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
    assert 0.2 < deep < 0.28, "through one layer"
    assert abs(s[along < flat - 0.8 * deep].mean()) < 0.1
    wide = (along < flat - deep / 2).sum() * (s[1] - s[0])
    assert 0.4 < wide < 1.0, "the groove of the map is 0.63 mm wide here"
    # the bolt stands proud, somewhere on the decal: it is 1.9 mm across
    g = np.stack(np.meshgrid(np.linspace(-9, 9, 121), np.linspace(-9, 9, 121)), axis=-1).reshape(-1, 2)
    z = top_height(m, g)
    assert 0.1 < np.nanmax(z) - flat < 0.25
    # flat hull takes next to no triangles: the grid's surface has 370,000
    assert len(m.faces) < 8000
    off = printprep.prepare(ship, tmp_path / "b", printprep.PrintOptions(panel_details=False, **base), **QUIET)
    plain = trimesh.load(off["files"][0])
    along = top_height(plain, np.stack([s, np.full_like(s, 0.0)], axis=1))
    assert np.nanmax(along) - np.nanmin(along) < 0.02 and len(plain.faces) < len(m.faces)


def test_a_line_on_the_side_is_shallower_than_one_on_top(ship, tmp_path):
    """Lying flat it has to go through a whole layer to show. On a side the nozzle draws it."""
    opts = printprep.PrintOptions(size_mm=80, voxel_mm=0.25, format="stl", roll_deg=90)
    m = trimesh.load(printprep.prepare(ship, tmp_path / "a", opts, **QUIET)["files"][0])
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))     # back on its belly
    s = np.linspace(-6, 6, 241)
    along = top_height(m, np.stack([s, np.full_like(s, m.bounds[:, 1].mean())], axis=1))
    assert 0.12 < np.median(along) - np.nanmin(along) < 0.19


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
    assert 0.2 < deep < 0.28 and abs(s[along < np.median(along) - 0.8 * deep].mean()) < 0.1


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
    assert m.is_watertight and 0.2 < side < 0.28
    # 2 mm of it closed: the line runs on. 10 mm: there is no seam
    assert middle > 0.2 if half == 0.1 else middle < 0.03


def test_filament_leaves_out_what_it_would_blow_up(tmp_path):
    """A groove 0.09 mm wide and 3 mm long, with a bolt of 0.3 mm beside it: resin shows both,
    and a nozzle would draw them four times that size."""
    glb = write(tmp_path / "small.glb", {"hull": trimesh.creation.box([4, 2, 8]), "plate": sheet(0.3, 0.3)})
    s = np.linspace(-1.4, 1.4, 113)
    g = np.stack(np.meshgrid(s, s), axis=-1).reshape(-1, 2)
    for opts, shows in ((dict(voxel_mm=0.25), False), (dict(material="resin", voxel_mm=0.05, nozzle_mm=0.13), True)):
        rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(size_mm=80, format="stl", **opts), **QUIET)
        z = top_height(trimesh.load(rep["files"][0]), g)
        flat = np.median(z)
        assert (flat - z.min() > 0.07 and z.max() - flat > 0.04) if shows else np.ptp(z) < 0.02


def test_bare_parts_keep_the_details_that_painted_ones_lose(tmp_path):
    """The two halves of a ship have the same short grooves on top. The game's file says which
    half takes the paint."""
    grooves = np.full((128, 128), 0.75)
    for y in range(2, 128, 7):      # 0.22 mm wide at this size, 2.2 mm long
        grooves[y:y + 2] = np.where(np.arange(128) % 28 < 20, 0.0, 0.75)
    parts = {}
    for z, name in ((-1.5, "hull_paint_01"), (1.5, "engine_metal_02")):
        half = trimesh.creation.box([1.5, 0.4, 3])
        half.apply_translation([0, 0, z])
        half.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(name=name))
        parts |= {name: half, f"plate_{name}": sheet(0.85, 0.85, 0.202, f"{name}_Decal_POM", (0, z), grooves)}
    glb = write(tmp_path / "ship.glb", parts)
    doc, bin_, version = models._read_glb(glb)
    for m in doc["materials"]:
        if m["name"] == "hull_paint_01":
            m["extras"] = {"palette_tint": 1}
    models._write_glb(glb, doc, bin_, version)
    kinds = {m.metadata["material"]: m.metadata["kind"] for _, m in printprep.load_parts(glb, [])}
    assert kinds == {"hull_paint_01": panellines.PAINTED, "engine_metal_02": panellines.BARE}
    rep = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(size_mm=100, voxel_mm=0.25, format="stl"), **QUIET)
    m = trimesh.load(rep["files"][0])
    s, across = np.linspace(-6, 6, 61), np.linspace(-6, 6, 9)
    fore, aft = (m.bounds[1, 2] - top_height(m, np.stack(np.meshgrid(x + s, across), axis=-1).reshape(-1, 2)) for x in (25, -25))
    assert fore.max() < 0.02
    assert 0.3 < (aft > 0.2).mean() < 0.6 and 0.35 < aft.max() < 0.45


@pytest.fixture(scope="module")
def plate():
    """A flat printed surface, 40 x 30 mm, with its top at z = 0."""
    m = trimesh.creation.box([40, 30, 2]).subdivide_to_size(0.35, 12)
    return relief.Surface(np.asarray(m.vertices) - [0, 0, 1], np.asarray(m.faces), 0.18, 0.68, np.zeros((1, 3, 3)))


def marks_of(*lines, wide=0.08):
    """What grooves that wide leave on the plate, along these lines (corner points, in mm)."""
    place = []
    for p in lines:
        p = np.array(p, float)
        far = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        at = np.arange(0, far[-1], 0.05)
        q = np.stack([np.interp(at, far, p[:, 0]), np.interp(at, far, p[:, 1]), 0 * at], axis=1)
        across = np.gradient(q, axis=0)[:, [1, 0, 2]] * [-1, 1, 0]
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        place += [q + across * wide * s for s in (-1 / 3, 0, 1 / 3)]
    place = np.concatenate(place)
    one = np.full(len(place), 0.05 * wide / 3)
    return relief.Marks(place, np.broadcast_to([0, 0, 1.0], place.shape), -one, one, one, 0 * one)


def main_lines(plate, *lines, width=0.4):
    """The lines a nozzle that wide draws of these."""
    return panellines.main_lines(marks_of(*lines), plate, width)


def ring(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]


def off(line, lines):
    """How far the spots of a line (corner points) are from what is drawn."""
    p = np.array(line, float)
    p = np.concatenate([np.linspace(a, b, 50) for a, b in zip(p, p[1:])])
    drawn = np.concatenate(lines)[:, :2]
    return np.linalg.norm(p[:, None] - drawn[None], axis=2).min(axis=1)


def test_only_main_lines_stay_in_filament(plate):
    line, hatch = [[-15, 5], [12, 5]], ring(-10, -10, 9, 6)
    a = np.linspace(0, 2 * np.pi, 20)
    bolt = np.stack([5 + 0.5 * np.cos(a), -5 + 0.5 * np.sin(a)], axis=1)
    dash, slot = [[4, -9], [7, -9]], ring(4, 9, 6, 0.8)
    lines = main_lines(plate, line, hatch, bolt, dash, slot)
    assert len(lines) == 2
    # they stay where they are, corners and all
    assert off(line, lines).max() < 0.2 and off(hatch, lines).max() < 0.25
    # a finer nozzle can show more of it
    assert len(main_lines(plate, line, hatch, bolt, dash, slot, width=0.2)) > 2


def test_lines_side_by_side_are_drawn_once(plate):
    long = [[-15, 0], [15, 0]]
    close, apart = ([[-9, y], [9, y]] for y in (1.0, 2.5))
    lines = main_lines(plate, long, close)
    assert len(lines) == 1 and off(long, lines).max() < 0.2 and off(close, lines).min() > 0.95
    assert len(main_lines(plate, long, apart)) == 2
    # of a panel right beside a line three sides are left, and they run into the line
    panel = ring(-5, 1, 8, 5)
    lines = main_lines(plate, long, panel)
    assert off(panel[1:], lines).max() < 0.25 and off([[-3, 1], [1, 1]], lines).min() > 0.9
    assert all(off([[x, 0.5], [x, 0.5]], lines).max() < 0.3 for x in (-5, 3))


def test_a_line_goes_on_behind_a_bolt(plate):
    a = np.linspace(0, 2 * np.pi, 30)
    bolt = np.stack([0.4 * np.cos(a), 5 + 0.4 * np.sin(a)], axis=1)
    halves = [[-9, 5], [-0.5, 5]], [[0.5, 5], [9, 5]]
    lines = main_lines(plate, *halves, bolt)
    assert len(lines) == 1 and off([[-9, 5], [9, 5]], lines).max() < 0.2
    # a row of dashes doesn't make a line
    assert not main_lines(plate, *([[x, 5], [x + 2, 5]] for x in np.arange(-15, 15, 3.2)))


def test_an_outline_stays_whole_around_its_corners(plate):
    """None of the sides would be long enough on its own."""
    hatch = [[0, 0], [4, 0], [5.5, 3.5], [2, 5.5], [-1.5, 3.5], [0, 0]]
    lines = main_lines(plate, hatch)
    assert len(lines) == 1 and off(hatch, lines).max() < 0.2
    assert np.linalg.norm(lines[0][0] - lines[0][-1]) < 0.15, "closed"


def test_a_narrow_hatch_goes_even_if_a_handle_breaks_its_outline(plate):
    """One piece of it is long enough for a line, the other one isn't."""
    long, short = [[1.7, 2.5], [2.2, 3], [5, 3], [5, 4.1], [-5, 4.1], [-5.6, 3.8]], [[-5, 3], [0.6, 3]]
    assert len(main_lines(plate, long)) == 1
    assert not main_lines(plate, long, short)


def test_short_ends_past_a_crossing_go(plate):
    frame, line = [[-15, 0], [15, 0]], [[0, -10], [0, 4]]
    lines = main_lines(plate, frame, line)
    assert len(lines) == 2 and off([[0, -10], [0, 0]], lines).max() < 0.25
    assert off([[0, 1], [0, 4]], lines).min() > 0.7
    # a long one is a line of its own
    assert off([[0, -10], [0, 9]], main_lines(plate, frame, [[0, -10], [0, 9]])).max() < 0.25


def slab(thick, size, middle=None):
    """A flat part 40 x 30 mm with its top at z = 0, on a model that long."""
    m = trimesh.creation.box([40, 30, thick]).subdivide_to_size(0.35, 12)
    return relief.Surface(np.asarray(m.vertices) - [0, 0, thick / 2], np.asarray(m.faces), 0.18, 0.68, np.zeros((1, 3, 3)),
                          model=panellines.Model(size, middle))


def test_left_and_right_get_the_same_lines():
    """A line that is clean on one side and in bits on the other is drawn on both. What only
    one side has stays there."""
    line, hatch = [[-12, -10], [-12, 8]], ring(-8, -4, 5, 6)
    bits = [[[12, y], [12, y + 2.4]] for y in np.arange(-10, 8, 4.0)]

    def mirrored(shape):
        return [[-x, y] for x, y in shape]
    alone = panellines.main_lines(marks_of(line, hatch, *bits), slab(2, 40.0), 0.4)
    assert off(line, alone).max() < 0.2 and off(mirrored(line), alone).min() > 1
    both = panellines.main_lines(marks_of(line, hatch, *bits), slab(2, 40.0, (np.zeros(3), np.array([1.0, 0, 0]))), 0.4)
    assert off(line, both).max() < 0.2 and off(mirrored(line), both).max() < 0.25
    assert off(hatch, both).max() < 0.25 and off(mirrored(hatch), both).min() > 1


def test_an_aileron_gets_its_lines_however_short():
    """On a hull a hatch of that size is left out."""
    flap = [[-1.9, 15], [-1.9, 13.1], [1.9, 13.1], [1.9, 15]]
    wing, hull = (panellines.main_lines(marks_of(flap), slab(thick, 150.0), 0.4) for thick in (0.8, 5))
    assert off(flap, wing).max() < 0.3 and not hull


def test_lines_hard_against_an_edge_go(plate):
    assert not main_lines(plate, [[-15, 14.7], [15, 14.7]])
    assert len(main_lines(plate, [[-15, 12.5], [15, 12.5]])) == 1
    # one that ends a hair before the edge runs on over it, one in the open doesn't
    (up,) = main_lines(plate, [[0, -8], [0, 14.6]])
    assert up[:, 1].max() > 15.0 and up[:, 1].min() > -8.3


# an engine on a hull 90 mm long: ribs and pipes 0.8 mm apart
ENGINE = (-31.5, -5.5, -14.5, 5.5)
def plates(gap=0.05, y=(-15, 15)):
    """Two plates of two triangles each, 0.18 mm under a surface at z = 0, with a gap along x."""
    def plate(y0, y1):
        a, b, c, d = np.array([[-20, y0, -0.18], [20, y0, -0.18], [20, y1, -0.18], [-20, y1, -0.18]], float)
        return [[a, b, c], [a, c, d]]
    return np.array(plate(y[0], -gap / 2) + plate(gap / 2, y[1]))


def seams_on(tri, kind=panellines.BARE, bump=None):
    v, f = squares(-20, -15, 20, 15, 0.2)
    if bump is not None:
        v[bump(v), 2] = 3.0
    kind = np.broadcast_to(kind, len(tri))
    return relief.seams(relief.Surface(v, f, 0.18, 0.68, tri, kind=kind), 0.4)


def test_a_seam_past_a_bracket_is_found_from_both_sides():
    """The plates' edges run the whole length, and right in their middle a bracket stands
    beside them, so close that the surface nearest there is its side."""
    tri = plates()
    free = seams_on(tri)
    m = seams_on(tri, bump=lambda v: (np.abs(v[:, 0]) < 1.05) & (v[:, 1] > -0.05) & (v[:, 1] < 4))
    for side in (-1, 1):
        away = side * m.place[:, 0] > 2
        assert abs(m.size[away].sum() / free.size[side * free.place[:, 0] > 2].sum() - 1) < 0.02


def test_the_gap_around_a_grille_is_no_seam():
    tri = plates()
    assert seams_on(tri) is not None
    assert seams_on(tri, [panellines.BARE] * 2 + [panellines.GRILLE] * 2) is None


def test_a_fold_in_one_sheet_is_no_seam():
    """The rim of a frame drops a hair and goes on: too steep to walk over, but all one piece."""
    a, b, c, d = [-20, 0, -0.18], [20, 0, -0.18], [0, 0.03, -0.21], [0, 15, -0.18]
    e, f = [-20, -15, -0.18], [20, -15, -0.18]
    tri = np.array([[e, f, b], [e, b, a], [a, b, c], [a, c, d], [c, b, d]], float)
    assert seams_on(tri) is None


RIBS = ([[[x, -5], [x, 5]] for x in np.arange(-31, -14.9, 0.8)]
        + [[[-31, y], [-15, y]] for y in np.arange(-5, 5.5, 2.0)])


def squares(x0, y0, x1, y1, step, z=0.0):
    """A flat surface, as (vertices, triangles)."""
    x, y = np.meshgrid(np.arange(x0, x1 + step / 2, step), np.arange(y0, y1 + step / 2, step), indexing="ij")
    i = np.arange(x.size).reshape(x.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return np.stack([x, y, 0 * x + z], axis=2).reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


@pytest.fixture(scope="module")
def hull():
    """Its top as it is printed, 90 x 40 mm at z = 0, and the model's triangles right under it."""
    v, f = squares(-45, -20, 45, 20, 0.25)
    under, faces = squares(-45, -20, 45, 20, 0.5, -0.18)
    return v, f, under[faces]


def made_of(tri, *bare, glass=()):
    """What the model's triangles are made of: bare in these boxes (x0, y0, x1, y1), glass in
    those, painted anywhere else."""
    kind, mid = np.full(len(tri), panellines.PAINTED), tri.mean(axis=1)
    for what, boxes in ((panellines.BARE, bare), (panellines.GLASS, glass)):
        for x0, y0, x1, y1 in boxes:
            kind[(mid[:, 0] > x0) & (mid[:, 0] < x1) & (mid[:, 1] > y0) & (mid[:, 1] < y1)] = what
    return kind


class Drawn:
    """Decal sheets that leave these marks."""

    def __init__(self, marks):
        self._marks = marks

    def __len__(self):
        return 1

    def marks(self, on, sigma):
        return self._marks


def cut(hull, kind, marks, at, lines=(0.16, 0.24)):
    """How deep the surface is cut at these spots."""
    v, f, tri = hull
    d = relief.details(v, f, tri, Drawn(marks), 0.4, 0.24, 0.18, 0.68, flat=0.4, lines=lines, kind=kind)
    x = np.array([[*p, 0] for p in at], float)
    return -d.heights(x, np.broadcast_to([0, 0, 1.0], x.shape))


def machinery(hull, kind, *lines, size=1.0):
    """Which of the hull's vertices count as machinery, with these lines on it."""
    v, f, tri = hull
    marks = marks_of(*lines, wide=0.2)
    marks.place, marks.size = marks.place * size, marks.size * size * size
    return panellines.machinery(marks, relief.Surface(v * size, f, 0.18, 0.68 * max(size, 1), tri * size, kind=kind))


def inside(hull, x0, y0, x1, y1):
    x, y = hull[0][:, 0], hull[0][:, 1]
    return (x > x0) & (x < x1) & (y > y0) & (y < y1)


def test_an_engine_keeps_all_its_details_and_a_wing_only_the_main_lines(hull):
    """The same dash and bolt that would look like damage on a smooth wing belong on an
    engine, and so does a vent right beside it."""
    vent, dash, line = ring(-14.4, 2, 0.55, 1.5), [[10, 6], [12, 6]], [[-45, 12], [40, 12]]
    through = [[-40, 0.5], [40, 0.5]]
    marks, kind = marks_of(*RIBS, vent, dash, line, through, wide=0.2), made_of(hull[2], ENGINE)
    rib, near, far, on_wing = (-19.8, 2.2), (-14.4, 2.7), (-13.85, 2.7), (11, 6)
    got = cut(hull, kind, marks, [rib, near, far, (-23, 0.5), on_wing, (10, 12), (10, 0.5)])
    assert (got[:4] > 0.3).all(), "all there, the line that runs on through the engine too"
    assert got[4] == 0 and np.allclose(got[5:], 0.24, atol=0.01), "main lines, and shallower"
    # resin gets the lot
    assert (cut(hull, kind, marks, [rib, near, far, on_wing, (10, 12)], lines=None) > 0.3).all()


@pytest.mark.parametrize("size", (0.4, 1, 5))
def test_an_engine_is_one_at_any_size(hull, size):
    busy = machinery(hull, made_of(hull[2], ENGINE), *RIBS, [[10, 6], [12, 6]], [[-45, 12], [40, 12]], size=size)
    assert busy[inside(hull, -30, -4, -16, 4)].all() and not busy[hull[0][:, 0] > -13.5].any()


def test_painted_panels_are_no_engine_however_much_is_on_them(hull):
    """Big ships have whole hulls full of small panels."""
    elsewhere = (14.5, -5.5, 31.5, 5.5)
    assert not machinery(hull, made_of(hull[2], elsewhere), *RIBS).any()


def test_a_few_vents_on_bare_metal_are_no_engine(hull):
    vents = [[[x, -2.5], [x, 2.5]] for x in np.arange(-26, -20.3, 0.8)]
    assert not machinery(hull, made_of(hull[2], ENGINE), *vents).any()


def test_trim_and_window_frames_are_no_engine(hull):
    """Bare metal as well, and often full of details, but on a hull they look scratched."""
    strips = [(x, -5.5, x + 0.8, 5.5) for x in np.arange(-31.5, -14.9, 3)]
    assert not machinery(hull, made_of(hull[2], *strips), *RIBS).any()
    window = (-26, -2.5, -20, 2.5)
    assert not machinery(hull, made_of(hull[2], ENGINE, glass=[window]), *RIBS).any()
    lamp = (-23.4, -0.4, -22.6, 0.4)
    assert machinery(hull, made_of(hull[2], ENGINE, glass=[lamp]), *RIBS).any()


def test_without_any_paint_there_is_no_engine_to_tell_apart(hull):
    assert not machinery(hull, None, *RIBS).any()
    assert not machinery(hull, np.full(len(hull[2]), panellines.BARE), *RIBS).any()


def test_grooves_are_even_and_as_wide_as_the_nozzle(plate):
    line = np.stack([np.linspace(-10, 10, 200), np.zeros(200), np.zeros(200)], axis=1)
    cut = panellines.Grooves([line], plate, 0.4, 0.16, 0.24)
    x = np.stack([np.linspace(-9, 9, 100), 0.05 * np.sin(np.arange(100)), np.zeros(100)], axis=1)
    up, steep = (np.broadcast_to(n, x.shape) for n in ([0, 0, 1.0], [0, 0.8, 0.6]))
    assert np.allclose(cut.heights(x, up), -0.24) and np.allclose(cut.heights(x * [1, 0, 1], steep), -0.16)
    y = np.linspace(-0.4, 0.4, 161)
    h = cut.heights(np.stack([0 * y, y, 0 * y], axis=1), np.broadcast_to([0, 0, 1.0], (161, 3)))
    assert 0.3 < (h < -0.12).sum() * 0.005 < 0.4 and (h[np.abs(y) > 0.25] == 0).all()
    # lines on the far side of a thin part are not its own
    assert (cut.heights(x, -up) == 0).all()
    assert cut.near(x).all() and not cut.near(x + [0, 1, 0]).any()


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


def test_lines_leave_a_thin_part_two_lines_of_plastic(tmp_path):
    """Even where both sides have one at the same spot."""
    above, below = sheet(lift=0.037), sheet(lift=0.037, name="under_Decal_POM")
    below.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
    wing = write(tmp_path / "wing.glb", {"wing": trimesh.creation.box([4, 0.07, 8]), "above": above, "below": below})
    opts = printprep.PrintOptions(size_mm=80, thicken=False, format="stl")
    m = trimesh.load(printprep.prepare(wing, tmp_path / "a", opts, **QUIET)["files"][0])
    s = np.linspace(-4, 4, 161)
    at = np.stack([s, 0 * s], axis=1)
    top = top_height(m, at)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
    thick = top + top_height(m, at)[::-1]
    assert 1.0 < np.median(thick) < 1.1 and 0.8 < thick.min() < 0.9


def test_hollow_prints_keep_their_cavity(tmp_path):
    """The cavity's wall has to face inward: with every shell turned outward the slicer
    fills it again, and the volume comes out as the two added up."""
    glb = write(tmp_path / "box.glb", {"hull": trimesh.creation.box([4, 2, 8])})
    base = dict(size_mm=60, voxel_mm=0.4, format="stl", panel_details=False)
    solid = printprep.prepare(glb, tmp_path / "a", printprep.PrintOptions(**base), **QUIET)
    # a wall is as thick as asked for, also when that is less than the least for fins
    for wall, extra in ((2.0, {}), (2.0, {"material": "resin"}), (1.2, {"voxel_mm": 0.3})):
        hollow = printprep.prepare(glb, tmp_path / "b", printprep.PrintOptions(**{"hollow_mm": wall, **base, **extra}), **QUIET)
        m = trimesh.load(hollow["files"][0])
        out, cavity = sorted(m.split(only_watertight=False), key=lambda b: -b.volume)
        assert m.is_watertight and out.volume > 0 > cavity.volume
        assert hollow["volume_cm3"] == pytest.approx((out.volume + cavity.volume) / 1000, abs=0.02)
        assert np.abs((out.extents - cavity.extents) / 2 - wall).max() < 0.3
        assert hollow["volume_cm3"] < 0.45 * solid["volume_cm3"]


@pytest.mark.parametrize("kind, wide, kept", [("rack", 0.3, False), ("rack", 0.5, True), ("gun", 0.3, True)])
def test_a_small_missile_gets_no_panel_details(tmp_path, kind, wide, kept):
    """Two halves of a tube with a seam around it, at 1:100: lines as wide as the nozzle crumpled it."""
    halves = []
    for z in (-1.0, 1.0):
        m = trimesh.creation.cylinder(wide / 2 * 100 / 10, 9.95, sections=48)
        m.apply_translation([0, 0, 5 * z])
        m.metadata.update(item=("port", "Item", kind, np.eye(3)), kind=panellines.PAINTED)
        halves.append((f"half{z}", m))
    opts = printprep.PrintOptions(voxel_mm=0.2, nozzle_mm=0.4)
    g = printprep.voxelize(halves, opts, extra_mm=0.0, log=QUIET["log"])
    mesh = g.to_mesh(True, halves, QUIET["log"])
    drawn = []
    real = relief.details
    relief.details, keep = (lambda *a, **k: drawn.append(real(*a, **k)) or drawn[-1]), real
    try:
        printprep.finish(mesh, None, halves, None, g, opts, panellines.Model(20.0), **QUIET)
    finally:
        relief.details = keep
    assert (drawn[0] is not None) == kept
