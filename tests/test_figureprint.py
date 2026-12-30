import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from scsandbox import figureprint, patterns, printprep

SKIN = (205, 160, 140)


def _part(mesh, material, rgb):
    mesh.metadata.update(material=material, rgb=rgb, kind="bare")
    return material, mesh


def _head(size=150.0):
    """A ball of a head with two eyes and eyebrows, as large as on a figure of that size."""
    s = size / 150
    ball = trimesh.creation.icosphere(4, 9 * s)
    parts = [_part(ball, "head_skin_1", SKIN)]
    for k, x in enumerate((-2.9, 2.9)):
        iris = trimesh.creation.cylinder(0.45 * s, 0.02 * s, sections=24)
        iris.update_faces(iris.face_normals[:, 2] > 0.9)
        turn = trimesh.geometry.align_vectors([0, 0, 1], [x, -8.5, 0])
        iris.apply_transform(turn)
        iris.apply_translation(np.array([x, -8.5, 0]) * s * 9.02 / np.hypot(x, 8.5))
        parts.append(_part(iris, f"eyes_iris_{k + 2}", (60, 40, 30)))
        brow = trimesh.creation.box([3.7 * s, 0.3 * s, 0.7 * s])
        brow.apply_translation([x * s, -8.4 * s, 2.0 * s])
        parts.append(_part(brow, f"eyebrows_{k + 6}", (5, 5, 5)))
    return parts


def _eyes(parts):
    return [m for n, m in parts if n == "eyes"]


def test_an_eye_is_drawn_as_large_as_the_nozzle_needs():
    for size, wide, brow_wide in ((150, 0.9, 0.7), (110, 0.84, 0.35)):    # the small one's are as large as they have to be
        _check_eyes(size, wide, brow_wide)


def _check_eyes(size, wide, brow_wide):
    parts = figureprint.prepare(_head(size), 0.4)
    eyes = _eyes(parts)
    assert len(eyes) == 2 and not any(m.metadata["material"].startswith("eyes_white") for _, m in parts)
    for eye in eyes:
        p = eye.metadata["pattern"]
        assert {tuple(c) for c in p.colors.astype(int)} == {SKIN, figureprint.WHITE_RGB, (5, 5, 5)}
        white = p.labels == int(np.argmax(p.colors.sum(1)))
        dark = p.labels == int(np.argmin(p.colors.sum(1)))
        if np.flatnonzero(white.any(1)).mean() > len(white) / 2:             # upside down
            white, dark = white[::-1], dark[::-1]
        rows = np.flatnonzero(white.any(1))
        iris = dark[rows[0]:rows[-1] + 1]
        assert iris.any(0).sum() * figureprint.FINE_PX == pytest.approx(wide, abs=0.1)
        brow = dark[rows[-1] + 1:]
        assert np.median(brow.sum(0)[brow.any(0)]) * figureprint.FINE_PX > brow_wide
        assert not dark[rows[-1] + 3:rows[-1] + 15].any()                   # skin between the two
        assert np.linalg.norm(eye.vertices, axis=1).max() < 9.6 * size / 150   # lies on the face


def test_features_too_small_for_the_nozzle_take_the_skin_color():
    small = figureprint.prepare(_head(50), 0.4)
    assert [n for n, _ in small] == ["head_skin_1"]
    fine = figureprint.prepare(_head(60), 0.2)                              # a finer nozzle can
    assert len(_eyes(fine)) == 2 and all(len(m.metadata["pattern"].colors) == 3 for m in _eyes(fine))
    simple = figureprint.prepare(_head(150), 0.4, detail_mm=2.0)            # simpler paint asked for
    assert [n for n, _ in simple] == ["head_skin_1"]


@pytest.mark.parametrize("colors", [3, 4])
def test_eyes_and_eyebrows_get_a_dark_filament_whatever_the_outfit(colors):
    parts = _head(150)
    for k, rgb in enumerate([(200, 30, 30), (30, 60, 200), (240, 240, 240), (240, 200, 20)]):
        box = trimesh.creation.box([40, 20, 25])
        box.apply_translation([0, 0, -30 - 25 * k])
        parts.append(_part(box, f"coat_{k}", rgb))
    parts = figureprint.prepare(parts, 0.4)
    paint = printprep.SurfacePaint(parts, 200_000)
    area = np.bincount(paint.color_of, minlength=len(paint.colors)).astype(float)
    seen = np.arange(len(paint.colors))
    choose = lambda n: paint.choose_filaments(seen, area, n)
    choose(colors)
    assert figureprint.keep_features(paint, colors, choose)
    assert len(paint.hexes) <= colors
    slot = paint.slot[np.flatnonzero((paint.colors == (5, 5, 5)).all(1))[0]]
    assert sum(int(paint.hexes[slot][i:i + 2], 16) for i in (1, 3, 5)) < 150
    assert slot != paint.slot[np.flatnonzero((paint.colors == SKIN).all(1))[0]]


def test_a_ship_is_no_figure():
    box = _part(trimesh.creation.box([40, 20, 25]), "hull", (90, 90, 90))
    assert figureprint.prepare([box], 0.4) == [box]
    paint = printprep.SurfacePaint([box], 1000)
    paint.choose_filaments(np.zeros(1, int), np.ones(1), 2)
    assert not figureprint.keep_features(paint, 2, None)


def _cloth(draw, wide=40.0, pixels=800, x=0.0, ink=(230, 230, 230)):
    """A flat piece of cloth with a picture on it."""
    img = Image.new("RGB", (pixels, pixels), (40, 40, 40))
    draw(ImageDraw.Draw(img), pixels / wide, ink)
    m = trimesh.Trimesh([[x, 0, 0], [x + wide, 0, 0], [x + wide, 0, wide], [x, 0, wide]], [[0, 1, 2], [0, 2, 3]], process=False)
    m.vertex_attributes[patterns.UV] = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    name, m = _part(m, "coat_0", (50, 50, 50))
    m.metadata["pattern"] = patterns.Pattern(img, np.ones(3), 1.0)
    return name, m


def _letters(stroke, at=10.0, high=8.0, gap=2.5):
    """An H and an I with strokes that wide (mm)."""
    def draw(d, px, ink):
        def bar(x0, y0, x1, y1):
            d.rectangle([round(v * px) for v in (x0, y0, x1, y1)], fill=ink)
        bar(at, 10, at + stroke, 10 + high)
        bar(at + stroke + gap, 10, at + 2 * stroke + gap, 10 + high)
        bar(at, 10 + high / 2, at + 2 * stroke + gap, 10 + high / 2 + stroke)
        bar(at + 2 * stroke + 2 * gap, 10, at + 3 * stroke + 2 * gap, 10 + high)
    return draw


def _ink(m):
    p = m.metadata.get("pattern")
    return 0.0 if p is None else float((p.labels != np.bincount(p.labels.ravel()).argmax()).mean()) * 1600


def test_marks_are_kept_thickened_or_left_out_whole():
    def printed(stroke, **k):
        part = _cloth(_letters(stroke, **k))
        return _ink(part[1]), figureprint.bolder_marks([part], 0.4)[0][1]
    before, bold = printed(1.2)
    assert _ink(bold) == pytest.approx(before, rel=0.02)            # large ones stay as they are
    before, bold = printed(0.31, gap=0.8)
    assert _ink(bold) > 1.3 * before
    assert figureprint._shape(bold.metadata["pattern"].labels != 0) == (2, 0)
    _, bold = printed(0.15)
    assert "pattern" not in bold.metadata and bold.metadata["rgb"] == (40, 40, 40)
    _, bold = printed(0.31, gap=0.35)                               # would run together
    assert "pattern" not in bold.metadata


def test_a_logo_across_a_seam_is_judged_as_one():
    thick = _cloth(lambda d, px, ink: d.rectangle([30 * px, 10 * px, 40 * px, 12 * px], fill=ink))
    thin = _cloth(lambda d, px, ink: d.rectangle([0, 11 * px, 1.5 * px, 11.25 * px], fill=ink), x=40.0)
    alone = figureprint.bolder_marks([thin], 0.4)[0][1]
    both = figureprint.bolder_marks([thick, thin], 0.4)
    assert _ink(alone) == 0 and _ink(both[1][1]) == pytest.approx(_ink(thin[1]), rel=0.1)


def test_two_tones_in_a_thin_letter_become_one():
    def draw(d, px, ink):
        d.rectangle([10 * px, 10 * px, 10.8 * px, 15 * px], fill=(220, 200, 0))
        d.rectangle([10 * px, 15 * px, 10.8 * px, 19 * px], fill=(110, 40, 150))
    out = figureprint.bolder_marks([_cloth(draw, 20.0)], 0.4)[0][1]
    assert len(out.metadata["pattern"].colors) == 2


def test_a_badge_keeps_its_colors_however_large_its_sheet_is():
    def draw(d, px, ink):       # a badge 2 mm wide on a sheet of 60, next to nothing of it
        d.rectangle([0, 0, 60 * px, 60 * px], fill=(20, 200, 20))
        d.rectangle([10 * px, 10 * px, 12 * px, 12 * px], fill=(150, 150, 150))
        d.rectangle([10.5 * px, 10.5 * px, 11.5 * px, 11.5 * px], fill=(30, 30, 30))
    name, m = _cloth(draw, 60.0, 1200)
    m.vertices[:] = m.vertices / 30 * 4                         # that part of it, 8 mm wide
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float) / 30 + 1 / 6
    m.vertex_attributes[patterns.UV] = uv.astype(np.float32)
    assert len(m.metadata["pattern"].colors) == 1               # (too rare on the whole sheet)
    out = figureprint.bolder_marks([(name, m)], 0.4)[0][1].metadata["pattern"]
    count = np.bincount(out.labels.ravel())
    big = out.colors[count > 0.0002 * count.sum()]              # (but for the pixels along its edge)
    assert {tuple(c) for c in big.astype(int)} == {(150, 150, 150), (30, 30, 30)}


def test_shades_of_one_leather_become_one_color_and_a_camo_stays():
    leather = np.array([[55, 35, 22], [68, 50, 29], [81, 64, 35]], float)
    one = figureprint._shades(leather, np.array([2.0, 1, 1]))
    assert len(np.unique(one, axis=0)) == 1 and np.allclose(one[0], [64.75, 46, 27])
    for camo in ([[13, 12, 9], [47, 45, 27], [46, 58, 37]], [[180, 150, 110], [120, 90, 60], [70, 50, 35]],
                 [[47, 46, 47], [6, 6, 6], [26, 26, 26]]):
        assert np.array_equal(figureprint._shades(np.array(camo, float), np.ones(3)), camo)


def test_small_print_goes_and_the_mark_around_it_stays():
    ink = np.zeros((200, 200), bool)
    ink[20:120, 20:120] = True                                  # an emblem
    for x in range(20, 120, 12):
        ink[140:160, x:x + 3] = True                            # letters with thin strokes
    left = figureprint._without_small_print(ink, 10.0)
    assert left[20:120, 20:120].all() and not left[130:].any()


def test_a_logo_has_no_seams_where_its_triangles_meet():
    name, m = _cloth(lambda d, px, ink: d.rectangle([10 * px, 10 * px, 30 * px, 30 * px], fill=ink))
    n = 40                                                      # the same cloth in many small triangles
    x, z = np.meshgrid(np.linspace(0, 40, n), np.linspace(0, 40, n))
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    fine = trimesh.Trimesh(np.stack([x, 0 * x, z], -1).reshape(-1, 3), np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), process=False)
    fine.vertex_attributes[patterns.UV] = np.stack([x / 40, 1 - z / 40], -1).reshape(-1, 2).astype(np.float32)
    fine.metadata.update(m.metadata)
    out = figureprint.bolder_marks([(name, fine)], 0.4)[0][1]
    assert _ink(out) == pytest.approx(_ink(m), rel=0.01)
    assert figureprint._shape(out.metadata["pattern"].labels != 0) in {(1, 0), (1, 1)}
