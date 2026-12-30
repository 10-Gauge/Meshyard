"""The small features of a character on a painted print: eyes, eyebrows, lettering.

At 150 mm an iris is under a millimeter wide and an eyebrow half that, so the paint lines
of a print drop them. Here they are drawn as large as the narrowest line the nozzle prints,
where the face has room for that, and left out cleanly where it hasn't."""
from __future__ import annotations

import re

import numpy as np
import trimesh

from . import patterns
from .paintcut import MIN_ISLAND_MM2, printed_line

IRIS, WHITE, BROW, SKIN = (re.compile(p) for p in (r"^eyes_iris", r"^eyes_white", r"^(eyebrows|head_brows)", r"^head_skin"))
EYE_WIDTHS = 2.6        # an open eye is this many irises wide
EYE_HEIGHT = 0.95       # and this many high
EYE_NOZZLES = 2.1       # an iris is at least this many nozzle widths wide: any less, and the white beside it is a speck
EYE_SIDE = 0.75         # what shows of the white on each side, as a share of that
EYE_LINES = 0.9         # and how high an eye has to be (the lids cut the iris off)
EYE_GROWTH = 1.35       # an eye drawn wider than this times its own width looks wrong: leave it out
BROW_LINES = 2.5        # and so does an eyebrow shorter than this many of its widths
WHITE_RGB = (232, 227, 221)     # the white of an eye on a print (the game's is shaded gray)
DARK_L = 38.0           # a filament this dark (L*) passes for an iris or eyebrow
DARK_CHROMA = 22.0      # if it isn't clearly blue or red (unless it is nearly black)
LIGHT_L = 70.0          # a plain filament this light passes for the white of an eye on any skin
APART_DE = 14.0         # and if it differs this much from the skin
FINE = {"edge_mm": 0.15, "min_island": 0.3}     # how patterns are cut: letters are smaller than camo patches
BROW_WIDE = 0.8         # how wide one is drawn at least, in printable lines
STEP_MM = 0.08          # points of a drawn eye
COARSE = 5              # but one of its corners only every so many: the paint looks for triangles by samples on them
FINE_PX = 0.02          # and pixels (mm)
USUAL_DETAIL_MM = 0.5   # the usual paint_detail_mm; a higher one asks for simpler paint


def _named(parts, what) -> list:
    return [m for _, m in parts if what.search(m.metadata.get("material") or "")]


def prepare(parts: list, nozzle_mm: float, log=print, detail_mm: float = 0.0) -> list:
    """A figure's parts (at print size) as its paint should see them. detail_mm: the
    smallest color patches asked for, if larger than usual."""
    nozzle_mm = nozzle_mm * max(1.0, detail_mm / USUAL_DETAIL_MM)
    line = printed_line(nozzle_mm)
    skin, irises = _named(parts, SKIN), _named(parts, IRIS)
    if not skin or not irises:
        return bolder_marks(parts, nozzle_mm, log) if skin else parts
    rgb = max(skin, key=lambda m: m.area).metadata["rgb"]
    whites, brows = _named(parts, WHITE), _named(parts, BROW)
    dark = _darkest([m.metadata["rgb"] for m in irises + brows])
    drawn, eyes, shown = [], 0, 0
    for iris in irises:
        patch, eye, brow = _side_of_face(iris, irises, skin + whites + irises, brows, line, nozzle_mm, rgb, dark)
        eyes, shown = eyes + eye, shown + brow
        if patch is not None:
            drawn.append(("eyes", patch))
    if not eyes:
        log("  eyes too small to print, left in the skin color")
    if brows and not shown:
        log("  eyebrows too small to print, left in the skin color")
    gone = {id(m) for m in irises + whites + brows}
    return bolder_marks([(n, m) for n, m in parts if id(m) not in gone], nozzle_mm, log) + drawn


def _darkest(colors: list) -> tuple:
    return tuple(min(colors, key=sum)) if colors else (0, 0, 0)


def _side_of_face(iris, irises: list, around: list, brows: list, line: float, gap: float, skin_rgb, dark_rgb):
    """(a thin patch lying on the face, with an eye and its eyebrow drawn on it or None,
    whether the eye is on it, whether the eyebrow is). What would come out too large for the
    face is left out. gap: what stays free between the two (mm)."""
    area = iris.area_faces
    if area.sum() <= 0:
        return None, False, False
    center = np.average(iris.triangles_center, axis=0, weights=area)
    out = np.average(iris.face_normals, axis=0, weights=area)
    out /= max(np.linalg.norm(out), 1e-9)
    if (center - np.vstack([m.vertices for m in around]).mean(0)) @ out < 0:
        out = -out
    others = [m.triangles_center.mean(0) for m in irises if m is not iris]
    side = others[0] - center if others else np.cross([0.0, 0.0, 1.0], out)
    side = side - (side @ out) * out
    side /= max(np.linalg.norm(side), 1e-9)
    up = np.cross(out, side)

    own = 2 * float(np.sqrt(area.sum() / np.pi))           # the iris as wide as it is
    least = max(EYE_NOZZLES * gap, line)
    wide = max(own, least)
    w, h = max(EYE_WIDTHS * own, wide + 2 * EYE_SIDE * least), max(EYE_HEIGHT * own, EYE_LINES * least)
    eye = bool(w <= own * EYE_WIDTHS * EYE_GROWTH + 1e-6)
    tri = np.concatenate([np.asarray(m.triangles) for m in brows]) if brows else np.zeros((0, 3, 3))
    if others and len(tri):
        mid = tri.mean(axis=1)
        tri = tri[np.linalg.norm(mid - center, axis=1) < np.linalg.norm(mid - others[0], axis=1)]
    hair = np.stack([(tri - center) @ side, (tri - center) @ up], axis=-1)
    brow = bool(len(hair) and np.ptp(hair[..., 0]) >= BROW_LINES * line)
    if not eye and not brow:
        return None, False, False

    reach = np.vstack([hair.reshape(-1, 2)] * brow + [np.array([[-w, -h], [w, h]]) / 2] * eye)
    lo, hi = reach.min(0) - line, reach.max(0) + line
    x, y = (np.arange(a, b + (COARSE + 1) * STEP_MM, STEP_MM) for a, b in zip(lo, hi))
    x, y = np.meshgrid(x[:(len(x) - 1) // COARSE * COARSE + 1], y[:(len(y) - 1) // COARSE * COARSE + 1])
    lift = _front(around, center, side, up, out, x, y)
    x, y, lift = (v[::COARSE, ::COARSE] for v in (x, y, lift))
    points = center + x[..., None] * side + y[..., None] * up + lift[..., None] * out
    rows, cols = x.shape
    k = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, 1:].ravel(), k[1:, :-1].ravel()
    patch = trimesh.Trimesh(points.reshape(-1, 3), np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]), process=False)
    if patch.face_normals.mean(0) @ out < 0:
        patch.invert()
    size = np.array([x[0, -1] - x[0, 0], y[-1, 0] - y[0, 0]])
    uv = (np.stack([x, y], -1) - lo) / size * (1 - 1e-6)
    patch.vertex_attributes[patterns.UV] = uv.reshape(-1, 2).astype(np.float32)

    px, py = np.meshgrid(*(lo[n] + (np.arange(int(size[n] / FINE_PX)) + 0.5) * FINE_PX for n in (0, 1)))
    img = np.empty((*px.shape, 3), np.uint8)
    img[:] = skin_rgb
    if brow:
        img[_brow(hair, lo, px.shape, line)] = dark_rgb
    if eye:
        lids = np.abs(py) <= h / 2 * np.clip(1 - (2 * px / w) ** 2, 0, 1) ** 0.6
        from scipy.ndimage import distance_transform_edt
        img[distance_transform_edt(~lids) * FINE_PX < gap] = skin_rgb
        img[lids] = WHITE_RGB
        img[lids & (np.hypot(px, py) <= wide / 2)] = dark_rgb
    from PIL import Image
    patch.metadata.update(iris.metadata)
    patch.metadata.update(rgb=tuple(skin_rgb), pattern=patterns.Pattern(Image.fromarray(img, "RGB"), np.ones(3), 1.0))
    return patch, eye, brow


def _brow(hair: np.ndarray, lo: np.ndarray, shape: tuple, line: float) -> np.ndarray:
    """An eyebrow as one smooth stroke wide enough to print, from its hairs seen from the
    front. Loose hairs around it are left out."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    img = Image.new("1", shape[::-1])
    draw = ImageDraw.Draw(img)
    for t in (hair - lo) / FINE_PX:
        draw.polygon([tuple(p) for p in t], fill=1)
    ink = np.asarray(img)
    if not ink.any():
        return ink
    soft = gaussian_filter(ink.astype(np.float32), line / 5 / FINE_PX)
    ink = _largest(soft > 0.5 * np.percentile(soft[ink], 90))
    more = max(0.0, (BROW_WIDE * line - _stroke(ink) * FINE_PX) / 2)
    return distance_transform_edt(~ink) * FINE_PX <= more


def _largest(ink: np.ndarray) -> np.ndarray:
    from scipy.ndimage import label
    pieces, n = label(ink)
    return pieces == 1 + int(np.argmax(np.bincount(pieces.ravel())[1:])) if n > 1 else ink


def _front(parts, center, side, up, out, x, y) -> np.ndarray:
    """How far in front of the center the face is, at each spot of a grid seen from the front."""
    from scipy.interpolate import NearestNDInterpolator
    from scipy.ndimage import gaussian_filter, maximum_filter
    reach = max(np.abs(x).max(), np.abs(y).max()) * 1.5     # (a face falls away to its side)
    pts = []
    for m in parts:
        d = m.triangles_center - center
        near = np.flatnonzero(np.linalg.norm(d, axis=1) < reach + 2)
        if len(near):
            sub = m.submesh([near], append=True)
            pts.append(sub.sample(max(200, int(sub.area / STEP_MM ** 2 * 3)), seed=1))
    p = np.vstack(pts) - center
    u, v, d = p @ side, p @ up, p @ out
    i, j = np.round((v - y[0, 0]) / STEP_MM).astype(int), np.round((u - x[0, 0]) / STEP_MM).astype(int)
    on = (i >= 0) & (j >= 0) & (i < x.shape[0]) & (j < x.shape[1]) & (np.abs(d) < reach)
    lift = np.full(x.shape, -np.inf)
    np.maximum.at(lift, (i[on], j[on]), d[on])
    known = np.isfinite(lift)
    lift = NearestNDInterpolator(np.argwhere(known), lift[known])(*np.indices(x.shape))
    return gaussian_filter(maximum_filter(lift, 3), 1.0) + 0.05


def keep_features(paint, colors: int, choose, log=print) -> bool:
    """After the filaments are chosen: the irises and eyebrows get a dark one, which takes
    the place of an outfit color if there is none, and the white of the eyes the lightest
    plain one or the skin's. choose(n) picks n filaments again. Returns whether the model
    is a figure at all."""
    from .printprep import _apart, _lab
    face = [m for m, _ in paint.of_part if (m.metadata.get("material") or "") and (IRIS.search(m.metadata["material"]) or BROW.search(m.metadata["material"]))]
    eyes = [m for m in face if m.metadata.get("pattern") is not None and IRIS.search(m.metadata["material"])]
    skins = [m.metadata["rgb"] for m, _ in paint.of_part if SKIN.search(m.metadata.get("material") or "")]
    if not face or not skins:
        return bool(skins)
    dark = _darkest([m.metadata["rgb"] for m in face if BROW.search(m.metadata["material"])]
                    + [tuple(min(m.metadata["pattern"].colors, key=sum)) for m in eyes])

    def number(rgb):
        d = np.linalg.norm(paint.colors - np.asarray(rgb, float), axis=1)
        return np.flatnonzero((d < 1.5) & ~paint.glass)

    def lab():
        return _lab(np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in paint.hexes], float))

    def dark_slot():
        f, skin = lab(), paint.slot[number(skins[0])[0]]
        chroma = np.hypot(f[:, 1], f[:, 2])
        ok = (f[:, 0] < min(DARK_L, f[skin, 0])) & ((chroma < DARK_CHROMA) | (f[:, 0] < 12)) & (_apart(f, f[skin][None]) >= APART_DE)
        want = _lab(np.asarray(dark, float))
        return int(np.argmin(np.where(ok, _apart(f, want[None]), np.inf))) if ok.any() else None
    slot = dark_slot()
    if slot is None and colors > 2:
        choose(colors - 1)
        slot = dark_slot()
        if slot is None:
            paint.hexes = [*paint.hexes, "#%02X%02X%02X" % tuple(int(v) for v in dark)]
            slot = len(paint.hexes) - 1
            log("  a dark filament for the eyes and eyebrows")
    skin = paint.slot[number(skins[0])[0]]
    paint.slot = np.array(paint.slot)
    paint.slot[number(dark)] = skin if slot is None else slot
    f = lab()
    light = (f[:, 0] > min(f[skin, 0] + 6, LIGHT_L)) & (np.hypot(f[:, 1], f[:, 2]) < DARK_CHROMA)
    paint.slot[number(WHITE_RGB)] = int(np.argmax(np.where(light, f[:, 0], -np.inf))) if light.any() else skin
    return True


# --- lettering and logos ------------------------------------------------------------

MARK_LINES = 1.5        # a letter's stroke, in nozzle widths (0.6 mm, printprep's PATTERN_MIN_MM, with a 0.4 mm nozzle)
FINE_FROM = 0.75        # strokes at least this share of that still print, a little over one nozzle width
THICKEN_FROM = 0.5      # strokes at least this share of that are thickened to it, thinner ones left out
GAP_SHARE = 0.5         # of that has to stay between the strokes
MARK_REACH = 1.5        # marks no farther apart than this many strokes belong together, like the letters of a word
STROKE_AT = 70          # percentile of the widths along a mark's strokes that counts: their ends are thin
ONE_COLOR = 2.0         # marks with strokes thinner than this many of those get one color
LARGE_MM2 = 300.0       # more than this isn't a mark but what the cloth looks like
EDGE_PX = 6             # as far as a part may run over the edge of its picture
SMALL_PRINT = 8.0       # pieces of a mark under this many squared strokes have to be printable on their own
SHADE_DE = 20.0         # colors this close and of the same hue (radians) are shades of one
SHADE_HUE = 0.48
SHADE_CHROMA = 6.0      # grays have no hue to tell by: they stay
SPOTS_MM2 = 25          # points looked at per mm2 to tell where a mark is
MARK_PX = 0.08          # at most this many mm per pixel while working


def bolder_marks(parts: list, nozzle_mm: float, log=print) -> list:
    """The parts with the marks on their clothes whole, bold enough to print, or gone."""
    wide = MARK_LINES * nozzle_mm
    parts = _shown_only(parts)
    worn: dict = {}
    for _, m in parts:
        p = m.metadata.get("pattern")
        if p is not None and patterns.UV in m.vertex_attributes and p.tiling == 1.0 and not IRIS.search(m.metadata.get("material") or ""):
            worn.setdefault(p.key, (p, []))[1].append(m)
    sheets = [_Sheet(p, ms, wide) for p, ms in worn.values()]
    tally = {"thickened": 0, "left out": 0}
    for marks in _whole(sheets, MARK_REACH * wide):
        what = _decide(marks, wide)
        if what:
            tally[what] += 1
    if any(tally.values()):
        log("  small marks on the clothes: " + ", ".join(f"{n} {what}" for what, n in tally.items() if n))
    made = {s.pattern.key: s.result() for s in sheets}
    out = []
    for name, m in parts:
        p = m.metadata.get("pattern")
        new = made.get(p.key) if p is not None else None
        if new is not None:
            m = m.copy()
            m.metadata["pattern"] = new
            if len(new.colors) == 1:
                del m.metadata["pattern"]
                m.metadata["rgb"] = tuple(int(v) for v in new.colors[0])
        out.append((name, m))
    return out


def _mm_per_pixel(p, ms) -> float:
    tri = np.vstack([m.triangles for m in ms])
    uv = np.vstack([m.vertex_attributes[patterns.UV][m.faces] for m in ms])
    mm2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    px2 = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() * p.labels.size
    return float(np.sqrt(mm2 / px2)) if mm2 > 0 and px2 > 0 else 0.0


class _Drawn(patterns.Pattern):
    """A pattern given by its color numbers instead of an image."""

    def __init__(self, of, labels, colors):
        super().__init__(of.image, of.factor, of.tiling)
        self._found = labels, colors
        self.key = (*of.key, "marks")


class _Shown(patterns.Pattern):
    """A picture going by what its parts show of it: a badge is a speck on the sheet it
    comes from, and its colors were passed over as too rare."""

    def __init__(self, p, uvs: np.ndarray):
        super().__init__(p.image, p.factor, p.tiling)
        self.key = (*p.key, "shown")
        self.uvs = uvs          # of the triangles showing it (N x 3 x 2)

    def _read(self):
        if self._found is None:
            from PIL import Image, ImageDraw
            from scipy.ndimage import distance_transform_edt
            rgb = np.array(self.image.convert("RGB"))
            h, w = rgb.shape[:2]
            mask = Image.new("1", (w, h))
            draw = ImageDraw.Draw(mask)
            tri = np.nan_to_num(self.uvs.astype(float))
            tri = (tri - np.floor(tri.mean(axis=1, keepdims=True))) * (w, h)
            over = (tri.min(axis=(1, 2)) < -EDGE_PX) | (tri - (w, h) > EDGE_PX).any(axis=(1, 2))
            for one in tri[~over]:
                draw.polygon([tuple(c) for c in one], fill=1)
            shown = np.asarray(mask) if not over.any() else np.ones((h, w), bool)
            codes, count = np.unique(rgb[shown] @ np.array([65536, 256, 1]), return_counts=True)
            most = int(codes[np.argmax(count)])
            # the pixels along the parts' edges carry on what is beside them, or the seams of a
            # logo would show; the rest of the sheet doesn't count
            away, at = distance_transform_edt(~shown, return_indices=True)
            rgb = rgb[at[0], at[1]]
            rgb[away > EDGE_PX] = most >> 16, most >> 8 & 255, most & 255
            labels, colors = patterns.flat_colors(rgb, patterns.MIN_SHARE * float(shown.mean()))
            self._found = labels, np.round(patterns.srgb(patterns._linear(colors) * self.factor))
        return self._found


def _shown_only(parts: list) -> list:
    """The parts with pictures that go by what is shown of them."""
    worn: dict = {}
    for _, m in parts:
        p = m.metadata.get("pattern")
        if p is not None and patterns.UV in m.vertex_attributes and p.tiling == 1.0 and not IRIS.search(m.metadata.get("material") or ""):
            worn.setdefault(p.key, (p, []))[1].append(m.vertex_attributes[patterns.UV][m.faces])
    made = {key: _Shown(p, np.concatenate(uvs)) for key, (p, uvs) in worn.items()}
    out = []
    for name, m in parts:
        p = m.metadata.get("pattern")
        if p is not None and p.key in made:
            m = m.copy()
            m.metadata["pattern"] = made[p.key]
        out.append((name, m))
    return out


def _shades(colors: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The colors of a picture with shades of one color made the same, also over steps in
    between: the light and dark of a worn leather are no pattern, and came out as blotches of
    two filaments. The colors of a camo are farther apart, or differ in hue."""
    from scipy.sparse.csgraph import connected_components

    from .printprep import _apart, _lab
    lab = _lab(colors)
    hue = np.arctan2(lab[:, 2], lab[:, 1])
    turn = np.abs((hue[:, None] - hue[None] + np.pi) % (2 * np.pi) - np.pi)
    tinted = np.hypot(lab[:, 1], lab[:, 2]) >= SHADE_CHROMA
    alike = (_apart(lab[:, None], lab[None]) <= SHADE_DE) & (turn <= SHADE_HUE) & tinted[:, None] & tinted[None]
    which = connected_components(alike, directed=False)[1]
    out = np.array(colors, float)
    for k in np.unique(which):
        out[which == k] = np.average(out[which == k], axis=0, weights=np.maximum(np.asarray(weight, float)[which == k], 1e-9))
    return out


class _Sheet:
    """One picture on the clothes and the marks in it."""

    def __init__(self, p, ms: list, wide: float):
        from scipy.ndimage import binary_dilation, find_objects, label
        self.pattern, self.mm = p, _mm_per_pixel(p, ms)
        labels = p.labels.astype(np.int16)
        zoom = min(8, int(np.ceil(self.mm / MARK_PX))) if self.mm > 0 else 1
        if zoom > 1:
            labels, self.mm = _enlarged(labels, len(p.colors), zoom), self.mm / zoom
        self.labels, self.base = labels, int(np.argmax(np.bincount(labels.ravel())))
        self.marks: list[_Mark] = []
        if self.mm <= 0 or len(p.colors) < 2:
            return
        drawn = labels != self.base
        reach = max(1, int(round(MARK_REACH * wide / self.mm / 2)))
        groups, _ = label(binary_dilation(drawn, _disc(reach)))
        points, uv = _spots(ms)
        h, w = labels.shape
        at = groups[np.floor((uv[:, 1] % 1.0) * h).astype(int) % h, np.floor((uv[:, 0] % 1.0) * w).astype(int) % w]
        for k, box in enumerate(find_objects(groups), 1):
            on = points[at == k]
            if len(on):         # (the rest of the picture is on nothing)
                box = tuple(slice(max(0, s.start - reach), s.stop + reach) for s in box)
                self.marks.append(_Mark(self, box, drawn[box] & (groups[box] == k), on))

    def result(self):
        used, labels, count = np.unique(self.labels, return_inverse=True, return_counts=True)
        colors, same = np.unique(np.round(_shades(self.pattern.colors[used], count)), axis=0, return_inverse=True)
        return _Drawn(self.pattern, same.reshape(-1)[labels].reshape(self.labels.shape).astype(np.uint8), colors)


class _Mark:
    """What there is of a letter, word or logo in one picture."""

    def __init__(self, sheet: _Sheet, box, ink: np.ndarray, points: np.ndarray):
        self.sheet, self.box, self.ink, self.points = sheet, box, ink, points
        self.strokes = _strokes(ink) * sheet.mm       # how wide it is, all along its strokes (mm)

    def bold(self, by: float) -> np.ndarray:
        """Its shape with that much more (mm) all around."""
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(~self.ink) <= by / self.sheet.mm

    def draw(self, shape: np.ndarray, one_color: bool) -> None:
        """Change the picture to show it in this shape."""
        from scipy.ndimage import distance_transform_edt
        view, base = self.sheet.labels[self.box], self.sheet.base
        own = view.copy()
        if shape.any():
            if one_color:
                own[self.ink] = np.argmax(np.bincount(own[self.ink]))
            _, at = distance_transform_edt(~self.ink, return_indices=True)
            own = own[at[0], at[1]]
        view[self.ink] = base
        view[shape] = own[shape]


def _spots(ms: list) -> tuple[np.ndarray, np.ndarray]:
    """(points, uvs) all over some parts."""
    points, uvs = [], []
    for m in ms:
        n = int(min(200_000, max(50, m.area * SPOTS_MM2)))
        at, face = trimesh.sample.sample_surface(m, n, seed=1)
        w = np.nan_to_num(trimesh.triangles.points_to_barycentric(m.triangles[face], at))
        points.append(at)
        uvs.append(np.einsum("ij,ijk->ik", w, m.vertex_attributes[patterns.UV][m.faces][face]))
    return np.vstack(points), np.vstack(uvs)


def _whole(sheets: list, reach: float) -> list[list]:
    """The marks that belong together: a logo across a seam is in two pictures."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    marks = [m for s in sheets for m in s.marks]
    if not marks:
        return []
    points = np.vstack([m.points for m in marks])
    of = np.repeat(np.arange(len(marks)), [len(m.points) for m in marks])
    pairs = cKDTree(points).query_pairs(reach, output_type="ndarray") if len(points) < 60_000 else _near_pairs(points, reach)
    link = coo_matrix((np.ones(len(pairs)), (of[pairs[:, 0]], of[pairs[:, 1]])), shape=(len(marks),) * 2)
    which = connected_components(link, directed=False)[1]
    return [[marks[i] for i in np.flatnonzero(which == k)] for k in range(which.max() + 1)]


def _near_pairs(points: np.ndarray, reach: float) -> np.ndarray:
    from scipy.spatial import cKDTree
    d, i = cKDTree(points).query(points, k=24, distance_upper_bound=reach, workers=-1)
    row, col = np.nonzero(np.isfinite(d))
    return np.stack([row, i[row, col]], axis=1)


def _decide(marks: list, wide: float) -> str:
    """Draw a mark as it prints: as it is, "thickened" or "left out"."""
    strokes = np.concatenate([m.strokes for m in marks])
    stroke = float(np.percentile(strokes, STROKE_AT)) if len(strokes) else 0.0
    inked = sum(int(m.ink.sum()) * m.sheet.mm ** 2 for m in marks)
    if inked > LARGE_MM2:       # the clothes' own look: only its specks go
        for m in marks:
            m.draw(_without_specks(m.ink, MIN_ISLAND_MM2 / m.sheet.mm ** 2), False)
        return ""
    one_color = stroke < ONE_COLOR * wide       # (two tones in a thin letter come out as bits of each)
    open_ = lambda shapes: all(_gap(b) * m.sheet.mm >= GAP_SHARE * wide for m, b in zip(marks, shapes))
    if inked >= wide * wide and (stroke >= 0.95 * wide or stroke >= FINE_FROM * wide and open_([m.ink for m in marks])):
        for m in marks:         # (without the small print in a badge)
            m.draw(_without_small_print(m.ink, wide / m.sheet.mm), one_color)
        return ""
    if stroke >= THICKEN_FROM * wide and inked >= wide * wide:
        shapes = [m.bold((wide - stroke) / 2) for m in marks]
        if open_(shapes) and all(_shape(b) == _shape(m.ink) for m, b in zip(marks, shapes)):
            for m, b in zip(marks, shapes):
                m.draw(b, one_color)
            return "thickened"
    for m in marks:             # a speck, too thin, or its letters would run together
        m.draw(np.zeros_like(m.ink), False)
    return "left out"


def _without_specks(ink: np.ndarray, least: float) -> np.ndarray:
    from scipy.ndimage import label
    pieces, _ = label(ink, np.ones((3, 3)))
    return ink & (np.bincount(pieces.ravel()) >= least)[pieces]


def _without_small_print(ink: np.ndarray, wide: float) -> np.ndarray:
    """A mark without its pieces that are specks, or small with strokes too thin to print
    (the letters on a badge). wide: what a stroke should be, in pixels."""
    from scipy.ndimage import find_objects, label
    pieces, n = label(ink, np.ones((3, 3)))
    if n < 2:
        return ink
    size, keep = np.bincount(pieces.ravel()), np.ones(n + 1, bool)
    for k, box in enumerate(find_objects(pieces), 1):
        if size[k] < SMALL_PRINT * wide * wide:
            strokes = _strokes(pieces[box] == k)
            keep[k] = size[k] >= wide * wide and len(strokes) > 0 and np.percentile(strokes, STROKE_AT) >= FINE_FROM * wide
    return ink & keep[pieces]


def _strokes(ink: np.ndarray) -> np.ndarray:
    """How wide a picture's strokes are at each point along them, in pixels."""
    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize
    ink = np.pad(ink, 1)
    return 2 * distance_transform_edt(ink)[skeletonize(ink)] - 0.5


def _stroke(ink: np.ndarray) -> float:
    s = _strokes(ink)
    return float(np.median(s)) if len(s) else 0.0


def _gap(ink: np.ndarray) -> float:
    """How wide the gaps inside and between its strokes are, in pixels; without any, a lot."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt
    around = max(3, int(3 * _stroke(ink)))
    padded = np.pad(ink, around)
    closed = distance_transform_edt(distance_transform_edt(~padded) <= around / 2) > around / 2
    inside = (closed | binary_fill_holes(padded)) & ~padded
    return _stroke(inside) if inside.sum() > 0.05 * ink.sum() else np.inf


def _shape(ink: np.ndarray) -> tuple[int, int]:
    """(how many pieces, how many holes) a picture has."""
    from scipy.ndimage import label
    return label(ink, np.ones((3, 3)))[1], label(~np.pad(ink, 1))[1] - 1


def _disc(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _enlarged(labels: np.ndarray, n: int, zoom: int) -> np.ndarray:
    """A picture of color numbers in finer pixels, its steps rounded off."""
    from scipy.ndimage import zoom as resize
    best, out = None, None
    for c in range(n):
        share = resize((labels == c).astype(np.float32), zoom, order=1, grid_mode=True, mode="nearest")
        if best is None:
            best, out = share, np.zeros(share.shape, np.int16)
        else:
            more = share > best
            out[more], best = c, np.maximum(best, share)
    return out
