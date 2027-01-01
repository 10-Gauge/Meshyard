"""Panel details for prints: the seams, bolts, vents and hatches of a hull.

The game draws many of them with height maps, on flat decal sheets a hair above the hull,
and leaves gaps of a few millimeters between modeled panels for others. A print loses
both: the sheets would only make slabs, so they are left out, and a 5 mm gap is 0.03 mm
wide on a 1:144 ship. So they are cut into the finished surface the way model kits do it:
lines wide and deep enough for the printer to show, bolt heads and plates raised. Resin
gets them all. A filament nozzle draws them far too wide, which suits an engine and spoils
a wing: panellines finds the machinery that keeps them all, and picks the main lines for
everything else, where only shapes that print at their own size come along.

Every sheet and gap leaves marks on the printed surface: how much of a small spot is
recessed or raised. Blurred to the width of a printed line, they give the shape, and the
strongest marks nearby set its scale, so a hairline seam on a bare wing gets the full
depth while a crowded engine bay keeps its larger shapes instead of turning into noise.
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from . import finemesh, panellines, parallel

# Never cut or raise more than this (mm): a stretched sheet can ask for centimeters.
MAX_DEPTH_MM = 1.0
# Never cut deeper than this share of the material that is there: wings often have the same
# line on both sides, and half of the wing should be left between them.
MAX_SHARE = 0.25
# Heights below this share of the map's range are noise from texture compression.
NOISE = 0.06
# Heights from this share of the map's range on get the full depth.
FULL = 0.2
# Marks that fill at least FAINT of a printed line get the full depth, those under LOST
# are too small to show at this scale.
FAINT, LOST = 0.015, 0.006
# Raised details stand this share of the depth proud.
RAISED = 0.7
# Marks are blurred by SIGMA line widths. They count out to REACH and set the scale of
# their neighborhood over WIDE times that.
SIGMA, REACH, WIDE = 0.32, 2.6, 2.0
# Marks closer than this many sigmas are put together.
CELL = 0.6
NEIGHBORS = 100
# A panel's edge counts as one side of a seam when the next panel starts within this many
# line widths and the printed surface runs straight on over the gap.
SEAM_WIDTHS = 2.0
# A seam that doesn't go around anything has to run on for this many line widths.
LINE_WIDTHS = 5.0
# Where a seam closes up for no more than this many line widths, its line runs on.
SHUT_WIDTHS = 8.0
# An edge longer than this many line widths is looked at in these spots, not just its middle.
LONG_WIDTHS, EDGE_SPOTS = 3.0, (0.1, 0.3, 0.5, 0.7, 0.9)
# Gaps are measured every so often along an edge (mm), or every blur if that is wider.
PROBE_MM = 0.1
# Shapes that fill this share of a printed line's width, over at least this many widths, can
# be printed at their own size.
OWN, OWN_WIDTHS = 0.7, 3.0


def _image(doc: dict, bin_: bytes, texture: int):
    from PIL import Image
    im = doc["images"][doc["textures"][texture]["source"]]
    bv = doc["bufferViews"][im["bufferView"]]
    o = bv.get("byteOffset", 0)
    return Image.open(io.BytesIO(bytes(bin_[o:o + bv["byteLength"]])))


def depth_of(mat: dict) -> tuple[float, float] | None:
    """(displacement, flat level) of a decal material that has a height map, or None.
    The displacement is a share of the texture's own size on the hull; the flat level is
    the height, 0 to 1, that lies flush with it."""
    sem = (mat.get("extras") or {}).get("semantic") or {}
    if not sem.get("is_decal") or "occlusion_from_height" not in (sem.get("bundled_fallbacks") or []):
        return None
    p = {k.lower(): v for k, v in (sem.get("public_params") or {}).items()}
    try:
        depth = float(p.get("pomdisplacement") or 0)
        flat = float(p.get("pomheightbias", p.get("heightbias", 0.5)))
    except (TypeError, ValueError):
        return None
    return max(depth, 0.0), min(max(flat, 0.0), 1.0)


def height_image(doc: dict, bin_: bytes, mat: dict, flat: float) -> np.ndarray | None:
    """The material's height map (0 to 1, flush where the decal is see-through). The
    export stores it upside down as the occlusion texture."""
    occ = (mat.get("occlusionTexture") or {}).get("index")
    if occ is None:
        return None
    h = 1 - np.asarray(_image(doc, bin_, occ).convert("L"), np.float32) / 255
    base = ((mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}).get("index")
    if base is not None and not (mat.get("extras") or {}).get("panel_details"):
        im = _image(doc, bin_, base)
        if im.mode in ("RGBA", "LA", "PA"):
            a = im.convert("RGBA").getchannel("A").resize((h.shape[1], h.shape[0]))
            h = flat + (h - flat) * (np.asarray(a, np.float32) / 255)
    return h


@dataclass
class Marks:
    """Spots of detail on the printed surface."""
    place: np.ndarray       # (n, 3)
    normal: np.ndarray      # (n, 3)
    fill: np.ndarray        # area times height share, negative for recesses
    size: np.ndarray        # area times height share, always positive
    weight: np.ndarray      # area times height share squared
    height: np.ndarray      # area times true height (mm), negative for recesses

    def __len__(self) -> int:
        return len(self.fill)

    def pick(self, which: np.ndarray) -> "Marks":
        return Marks(*(getattr(self, x.name)[which] for x in fields(self)))

    @staticmethod
    def join(many: list["Marks"]) -> "Marks":
        return Marks(*(np.concatenate([getattr(m, x.name) for m in many]) for x in fields(Marks)))

    def gathered(self, cell: float) -> "Marks":
        """Marks in the same small cell, facing the same way, as one."""
        if not len(self):
            return self
        axis = np.argmax(np.abs(self.normal), axis=1)
        side = axis * 2 + (self.normal[np.arange(len(self)), axis] > 0)
        c = np.floor((self.place - self.place.min(axis=0)) / cell).astype(np.int64)
        _, to = parallel.unique((c[:, 0] << 42) | (c[:, 1] << 22) | (c[:, 2] << 3) | side)

        def total(x):
            return np.bincount(to, x)
        w = np.maximum(self.size, 1e-15)
        all_w = total(w)
        place = np.stack([total(self.place[:, k] * w) / all_w for k in range(3)], axis=1)
        normal = np.stack([total(self.normal[:, k] * w) for k in range(3)], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-18)
        return Marks(place, normal, *(total(x) for x in (self.fill, self.size, self.weight, self.height)))


class Surface:
    """The printed surface the details go on: it runs `skin` mm outside the model, more
    where gaps were sealed and thin parts thickened, never more than `far`."""

    def __init__(self, v: np.ndarray, f: np.ndarray, skin: float, far: float, tri: np.ndarray, source=None,
                 kind: np.ndarray | None = None, model: panellines.Model | None = None):
        from scipy.spatial import cKDTree
        self.v, self.f, self.n = v, f, finemesh.vertex_normals(v, f, 1)
        self.skin, self.far, self.tri = skin, far, tri
        self.source = source    # a finemesh.SurfaceDistance to the model around all of it, if there is one
        # which triangles belong to a grille, and what each one is made of (panellines.PAINTED ...), if known
        self.grille = kind == panellines.GRILLE if kind is not None else np.zeros(len(tri), bool)
        self.kind = np.where(self.grille, panellines.BARE, kind) if kind is not None else None
        # the whole model, in case these are the triangles of one piece
        self.model = model or panellines.Model(float(np.ptp(tri.reshape(-1, 3), axis=0).max()))
        self.tree = cKDTree(v, balanced_tree=False, compact_nodes=False)

    def area(self) -> np.ndarray:
        """The area around each vertex (mm2)."""
        t = self.v[self.f]
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 6
        return np.bincount(self.f.ravel(), np.repeat(area, 3), len(self.v))

    def shows(self, p: np.ndarray, what: np.ndarray | None = None, without=panellines.PAINTED) -> np.ndarray:
        """What the model is made of where these spots of the surface show it, or another thing
        known of each of its triangles. without: where there is none."""
        what = self.kind if what is None else what
        reach = 1.5 * self.far
        source = self.source or finemesh.SurfaceDistance.around(self.tri, p, reach, 0.6 * self.far)
        face = np.full(len(p), -1) if source is None else source.query(p, reach)[1]
        return np.where(face >= 0, what[face], without)

    def close(self, p: np.ndarray, within: float) -> np.ndarray:
        """Which points lie within that distance of the surface."""
        d, _ = self.tree.query(p, distance_upper_bound=within, workers=parallel.workers(p))
        return np.isfinite(d)

    def over(self, p: np.ndarray):
        """The surface's vertex nearest each point (-1: none near) and how far above the
        point the surface runs there."""
        d, i = self.tree.query(p, distance_upper_bound=1.5 * self.far, workers=parallel.workers(p))
        i = np.where(np.isfinite(d), i, -1)
        return i, np.einsum("ij,ij->i", self.v[i] - p, self.n[i])

    def showing(self, p: np.ndarray, n: np.ndarray, off: np.ndarray, slack: float, source=None) -> np.ndarray:
        """Which points of the model lie bare: seen from the surface above them (off mm along
        n), no other part of the model is nearer by more than slack."""
        bare = off < self.skin + slack
        hidden = np.nonzero(~bare)[0]
        if len(hidden):
            x = p[hidden] + n[hidden] * off[hidden, None]
            source = source or self.source or finemesh.SurfaceDistance.around(self.tri, x, self.far + self.skin, 0.5 * self.skin + 0.05)
            if source is not None:
                d, _ = source.query(x, 2 * self.far, near=10)
                bare[hidden] = off[hidden] - d < slack
        return bare


class Relief:
    """The height-mapped sheets of a model: triangles with their place on a height map."""

    def __init__(self, tri: np.ndarray, uv: np.ndarray, sheet: np.ndarray, maps: list[dict]):
        self.tri, self.uv, self.sheet, self.maps = tri, uv, sheet, maps

    def __len__(self) -> int:
        return len(self.tri)

    def move(self, matrix: np.ndarray, scale: float = 1.0) -> None:
        """Follow the model: a 4x4 turn, then a scale."""
        self.tri = (self.tri @ matrix[:3, :3].T + matrix[:3, 3]) * scale

    def only(self, takes, under: float) -> "Relief":
        """The sheets on one piece of the model. takes(part, points) tells what belongs to it,
        and is asked `under` mm below each sheet, where there is material."""
        n = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
        ok = takes(None, self.tri.mean(axis=1) - n * under)
        return Relief(self.tri[ok], self.uv[ok], self.sheet[ok], self.maps)

    def marks(self, on: Surface, sigma: float) -> Marks | None:
        """What the sheets that lie bare draw on the surface."""
        t = self.tri
        mid = t.mean(axis=1)
        d, _ = on.tree.query(mid, workers=parallel.workers(mid))
        near = np.nonzero(d < on.far + np.linalg.norm(t - mid[:, None], axis=2).max(axis=1))[0]
        if not len(near):
            return None
        t, uv, sheet = t[near], self.uv[near], self.sheet[near]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
        narrow, step, found = _stretch(t, uv), max(sigma / 8, 0.012), []
        for i in np.unique(sheet):
            mine, m = np.nonzero(sheet == i)[0], self.maps[i]
            copies = _smaller_copies(_shares(m["height"], m["flat"]))
            level, across, along = _grain(t[mine], uv[mine] * copies[0].shape[1::-1], step, len(copies))
            for x, f, part in finemesh.surface_cells(np.dstack([t[mine], uv[mine]]), across, along):
                ok = on.close(x[:, :3], on.far)
                x, f, part = x[ok], f[ok], part[ok]
                got = np.zeros((len(f), 4), np.float32)
                for k in np.unique(level[f]):
                    here = level[f] == k
                    got[here] = _look_up(copies[k], x[here, 3:])
                ok = got[:, 1] > 1e-4
                f, got = mine[f[ok]], got[ok] * part[ok, None]
                found.append(Marks(x[ok, :3], n[f], *got.T[:3], got[:, 3] * m["depth"] * narrow[f])
                             .gathered(0.5 * CELL * sigma))
        marks = Marks.join(found).gathered(0.5 * CELL * sigma)
        if not len(marks):
            return None
        i, off = on.over(marks.place)
        n = on.n[i]
        ok = (i >= 0) & (np.einsum("ij,ij->i", n, marks.normal) > 0.3) & (off < on.far) & (off > 0)
        marks, n, off = marks.pick(ok), n[ok], off[ok]
        ok = on.showing(marks.place, n, off, 0.02 + 0.1 * on.skin)
        marks, n, off = marks.pick(ok), n[ok], off[ok]
        marks.place, marks.normal = marks.place + n * off[:, None], n
        return marks if len(marks) else None


def _stretch(t: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Millimeters one repeat of the texture covers on each triangle, the way it is
    stretched the least. 0 where it isn't laid out."""
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    ok = np.abs(det) > 1e-14
    det = np.where(ok, det, 1.0)[:, None]
    du, dv = (e1 * b[:, 1:] - e2 * a[:, 1:]) / det, (e2 * a[:, :1] - e1 * b[:, :1]) / det
    uu, cross, vv = (du * du).sum(axis=1), (du * dv).sum(axis=1), (dv * dv).sum(axis=1)
    return np.sqrt(np.maximum((uu + vv) / 2 - np.sqrt(((uu - vv) / 2) ** 2 + cross ** 2), 0)) * ok


def _grain(t: np.ndarray, texels: np.ndarray, step: float, copies: int):
    """How to read the map on each triangle so that spots `step` mm apart miss nothing it
    draws (texels: the triangle's corners in pixels). Returns which smaller copy to use,
    then how far apart the rows along the longest side are and the spots on a row. Lines
    are often strips hardly wider than themselves, with the map squeezed and slanted on
    them: those take closer rows."""
    e = t[:, [1, 2, 0]] - t
    size = np.linalg.norm(e, axis=2)
    k, one = np.argmax(size, axis=1), np.arange(len(t))
    base = size[one, k]
    x = e[one, k] / np.maximum(base, 1e-12)[:, None]
    tip = e[one, (k + 1) % 3]
    up = tip - x * np.einsum("ij,ij->i", tip, x)[:, None]
    height = np.linalg.norm(up, axis=1)
    c = texels[one[:, None], (k[:, None] + np.arange(3)) % 3]
    # pixels one mm crosses along the longest side, and square to it
    a = np.linalg.norm(c[:, 1] - c[:, 0], axis=1) / np.maximum(base, 1e-12)
    foot = np.einsum("ij,ij->i", -e[one, (k + 2) % 3], x) / np.maximum(base, 1e-12)
    b = np.linalg.norm(c[:, 2] - c[:, 0] - foot[:, None] * (c[:, 1] - c[:, 0]), axis=1) / np.maximum(height, 1e-12)
    level = np.log2(np.maximum(step * np.minimum(a, b), 1)).astype(int).clip(0, copies - 1)
    pixel = 2.0 ** level
    across = np.clip(pixel / np.maximum(b, 1e-9), np.clip(height / 12, 1e-6, step / 3), step)
    along = np.clip(pixel / np.maximum(a, 1e-9), step / 3, step)
    return level, across, along


def _shares(height: np.ndarray, flat: float) -> np.ndarray:
    """What a height map draws in every pixel: the share of the way to its lowest or highest
    level (negative for recesses), that without the sign, that squared, and the height. A
    line much thinner than a printed one keeps its strength in the smaller copies of these,
    where the height alone would drown in the noise."""
    h = height - flat
    share = np.clip((np.abs(h) / np.where(h < 0, max(flat, 0.05), max(1 - flat, 0.05)) - NOISE) / (1 - NOISE), 0, 1)
    return np.stack([share * np.sign(h), share, share * share, np.where(share > 0, h, 0)], axis=2).astype(np.float32)


def _smaller_copies(img: np.ndarray) -> list[np.ndarray]:
    out = [img]
    while min(out[-1].shape[:2]) >= 8 and not (out[-1].shape[0] % 2 or out[-1].shape[1] % 2):
        a = out[-1]
        out.append(a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, -1).mean(axis=(1, 3)))
    return out


def _look_up(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The repeating image at texture coordinates, blended between pixels."""
    rows, cols = img.shape[:2]
    x, y = uv[:, 0] * cols - 0.5, uv[:, 1] * rows - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32)[:, None], (y - y0).astype(np.float32)[:, None]
    x0, y0 = x0.astype(np.int64) % cols, y0.astype(np.int64) % rows
    x1, y1 = (x0 + 1) % cols, (y0 + 1) % rows
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def _up_along(on: Surface, start: np.ndarray, end: np.ndarray, width: float):
    """The printed surface's vertex nearest the middle of each edge (-1: none near) and which
    way it faces there. Along an edge longer than a few line widths, the spot that agrees best
    with the others: the seam of a door can run right past a bracket, and if its middle
    happens to be there, the bracket's side would speak for all of it."""
    i, _ = on.over((start + end) / 2)
    long = np.flatnonzero(np.linalg.norm(end - start, axis=1) > LONG_WIDTHS * width)
    if len(long):
        spots = np.stack([on.over(start[long] + t * (end - start)[long])[0] for t in EDGE_SPOTS], axis=1)
        n = on.n[spots] * (spots >= 0)[..., None]
        i[long] = spots[np.arange(len(long)), np.einsum("nik,njk->ni", n, n).argmax(axis=1)]
    return i, on.n[i]


def seams(on: Surface, width: float) -> Marks | None:
    """The gaps between modeled panels (doors, hatches, hull plates) that the printed
    surface runs straight over. A grille set into its frame is no panel: the gap around it
    only shows here and there, and paint already sets the two apart."""
    widest = SEAM_WIDTHS * width
    tri = on.tri
    mid = tri.mean(axis=1)
    d, _ = on.tree.query(mid, distance_upper_bound=2 * on.far, workers=parallel.workers(mid))
    size = np.linalg.norm(tri - mid[:, None], axis=2).max(axis=1)
    near = np.nonzero(np.where(np.isfinite(d), d, 2 * on.far) < on.far + size)[0]
    t = tri[near]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1)
    grille = on.grille[near][area > 1e-9]
    t, n = t[area > 1e-9], n[area > 1e-9] / area[area > 1e-9, None]
    if not len(t):
        return None
    # the triangles' edges by place: files repeat a vertex for every smoothing group
    corner = t.reshape(-1, 3) - t.reshape(-1, 3).min(axis=0)
    corner = np.round(corner / max(2e-4, corner.max() / 2e6)).astype(np.int64)
    _, first, ids = parallel.unique((corner[:, 0] << 42) | (corner[:, 1] << 21) | corner[:, 2], index=True)
    p, ids = t.reshape(-1, 3)[first], ids.reshape(-1, 3)
    a, b, c = ids.ravel(), np.roll(ids, -1, axis=1).ravel(), np.roll(ids, -2, axis=1).ravel()
    key, edge = parallel.unique(np.minimum(a, b) * len(p) + np.maximum(a, b))
    start, end = p[key // len(p)], p[key % len(p)]
    length = np.linalg.norm(end - start, axis=1)
    along = (end - start) / np.maximum(length, 1e-9)[:, None]
    mid = (start + end) / 2
    i, up = _up_along(on, start, end, width)
    # edges where the panel ends on one side: its triangles that lie along the printed
    # surface are all on the other
    face = np.repeat(np.arange(len(t)), 3)
    lies = (np.abs(np.einsum("ij,ij->i", n[face], up[edge])) > 0.85) & (i[edge] >= 0) & (a != b)
    lies &= ~grille[face]
    into = p[c] - mid[edge]
    for w in (along[edge], up[edge]):
        into -= np.einsum("ij,ij->i", into, w)[:, None] * w
    into /= np.maximum(np.linalg.norm(into, axis=1, keepdims=True), 1e-12)
    count = np.bincount(edge, lies, len(key))
    into = np.stack([np.bincount(edge, into[:, k] * lies, len(key)) for k in range(3)], axis=1)
    one = np.nonzero((count > 0) & (np.linalg.norm(into, axis=1) > 0.5 * count) & (length > 1e-4))[0]
    if not len(one):
        return None
    away = -into[one] / np.linalg.norm(into[one], axis=1, keepdims=True)
    # spots along them
    parts = np.maximum(np.ceil(length[one] / max(SIGMA * width, PROBE_MM)), 1).astype(np.int64)
    r = np.repeat(np.arange(len(one)), parts)
    k = np.arange(len(r)) - np.repeat(np.cumsum(parts) - parts, parts)
    x = start[one[r]] + ((k + 0.5) / parts[r])[:, None] * (end - start)[one[r]]
    long, away, along = length[one[r]] / parts[r], away[r], along[one[r]]
    links, at = _neighbors(parts, np.stack([key[one] // len(p), key[one] % len(p)], axis=1)), np.arange(len(x))
    i, off = on.over(x)
    up = on.n[i]
    ok = ((i >= 0) & (off > 0.3 * on.skin) & (off < on.far)
          & (np.abs(np.einsum("ij,ij->i", np.cross(along, away), up)) > 0.93))
    x, long, away, along, up, off, at = x[ok], long[ok], away[ok], along[ok], up[ok], off[ok], at[ok]
    if not len(x):
        return None
    source = on.source or finemesh.SurfaceDistance.around(t, x, max(1.4 * widest, on.far), max(0.08, widest / 8))
    ok = on.showing(x, up, off, 0.012, source)
    x, long, away, along, up, off, at = x[ok], long[ok], away[ok], along[ok], up[ok], off[ok], at[ok]
    here = np.full(len(tri), -1)        # the triangles here by their number in the whole model
    here[near[area > 1e-9]] = np.arange(len(t))
    ends, gone = np.stack([key[one[r]] // len(p), key[one[r]] % len(p)], axis=1)[at], np.zeros(len(x), bool)
    # step away from the edge until the next panel is underfoot
    gap, shut = np.zeros(len(x)), np.zeros(len(x), bool)
    todo, last = np.arange(len(x)), 0.0
    for w in (0.008, 0.016, 0.03, 0.05, 0.08, 0.12, 0.18, 0.26, 0.36, 0.5, 0.65, 0.8, 1.0, 1.25, 1.6):
        if last >= widest or not len(todo):
            break
        d, to = source.query(x[todo] + away[todo] * w, 1.05 * w, near=10)
        there = d < 0.35 * w
        found = todo[there]
        to = here[to[there]] if source is on.source else to[there]
        # a rounded or stepped rim has edges too: what lies behind one hangs together with it
        none = (to >= 0) & (grille[to] | (last > 0) & (ids[to][:, :, None] == ends[found][:, None]).any(axis=(1, 2)))
        gone[found[none]] = True
        if last:
            gap[todo[there]] = (last + w) / 2
        else:
            shut[todo[there]] = True
        todo, last = todo[~there], w
    gap[gone] = 0
    now = np.full(parts.sum(), -1)
    now[at] = np.arange(len(at))
    links = now[links]
    gap = _run_on(gap, shut, long, links[(links >= 0).all(axis=1)], SHUT_WIDTHS * width)
    ok = (gap > 0) & (gap <= widest)
    if not ok.any():
        return None
    x, long, away, along, up, off, gap = x[ok], long[ok], away[ok], along[ok], up[ok], off[ok], gap[ok]
    ok = _lines(x + away * (gap / 2)[:, None], away, long, width)
    if not ok.any():
        return None
    x, long, away, along, up, off, gap = x[ok], long[ok], away[ok], along[ok], up[ok], off[ok], gap[ok]
    # each side brings half of the gap
    area = long * np.minimum(gap, 0.5 * width) / 2
    place = x + away * np.minimum(gap / 2, 0.5 * width)[:, None] + up * off[:, None]
    n = np.maximum(np.ceil(long / (SIGMA * width)), 1).astype(np.int64)     # marks no farther apart than their blur
    r = np.repeat(np.arange(len(n)), n)
    k = np.arange(len(r)) - np.repeat(np.cumsum(n) - n, n)
    place = place[r] + along[r] * (((k + 0.5) / n[r] - 0.5) * long[r])[:, None]
    area = (area / n)[r]
    return Marks(place, up[r], -area, area, area, np.zeros(len(area)))


def _neighbors(parts: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Pairs of spots that follow each other along panel edges: parts[i] spots on edge i, which
    runs between the two corners[i]."""
    last = np.cumsum(parts) - 1
    ends = np.concatenate([last - parts + 1, last])
    order = np.argsort(corners.T.ravel(), kind="stable")
    meet = np.diff(corners.T.ravel()[order]) == 0
    inner = np.setdiff1d(np.arange(parts.sum()), last)
    return np.concatenate([np.stack([inner, inner + 1], axis=1), np.stack([ends[order][:-1], ends[order][1:]], axis=1)[meet]])


def _run_on(gap: np.ndarray, shut: np.ndarray, long: np.ndarray, links: np.ndarray, most: float) -> np.ndarray:
    """The gaps along panel edges, with short stretches where a seam closes up between two open
    ones as wide as those: a panel that sits a hair closer here and there would leave dashes."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a, b = links.T
    in_shut = shut[a] & shut[b]
    count, run = connected_components(coo_matrix((in_shut[in_shut], (a[in_shut], b[in_shut])), shape=(len(gap),) * 2),
                                      directed=False)
    a, b = np.concatenate([a, b]), np.concatenate([b, a])
    end = shut[a] & (gap[b] > 0)
    ends = np.bincount(run[a[end]], minlength=count)
    beside = np.bincount(run[a[end]], gap[b[end]], count) / np.maximum(ends, 1)
    on = (ends > 1) & (np.bincount(run, long, count) <= most)
    return np.where(shut & on[run], beside[run], gap)


def _lines(place: np.ndarray, away: np.ndarray, long: np.ndarray, width: float) -> np.ndarray:
    """Which spots along panel edges belong to a line worth cutting: one that runs on for a
    while, or goes around something (a hatch, a rivet). Where one plate lies on another and
    they happen to come close, there are only dashes, which look like damage."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    cell = np.floor((place - place.min(axis=0)) / (0.5 * width)).astype(np.int64)
    _, to = parallel.unique((cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2])
    many = np.bincount(to)
    mid = np.stack([np.bincount(to, place[:, k]) / many for k in range(3)], axis=1)
    a, b = cKDTree(mid).query_pairs(1.25 * width, output_type="ndarray").T
    count, run = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(mid),) * 2), directed=False)
    run = run[to]
    total = np.maximum(np.bincount(run, long, count), 1e-12)

    def spread(x):      # the principal parts of the x of each run's spots, largest first
        out = np.empty((count, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                out[:, i, j] = out[:, j, i] = np.bincount(run, long * x[:, i] * x[:, j], count) / total
        return np.linalg.eigvalsh(out)[:, ::-1]
    center = np.stack([np.bincount(run, long * place[:, k], count) for k in range(3)], axis=1) / total[:, None]
    length = np.sqrt(12 * np.maximum(spread(place - center[run])[:, 0], 0))     # as if it were straight
    around = spread(away)[:, 1]     # 0 for a dash, whose sides face the same way, 0.5 for a ring
    return ((length > LINE_WIDTHS * width) | (around > 0.2))[run]


class Details:
    """All marks of a print, ready to give the height of the surface anywhere."""

    def __init__(self, marks: Marks, width: float, depth: float, flat: float = 0.0):
        from scipy.spatial import cKDTree
        self.sigma, self.depth, self.flat = SIGMA * width, depth, flat
        self.marks = marks.gathered(CELL * self.sigma)
        self.tree = cKDTree(self.marks.place)
        self.fill = self._blurred(self.marks.place, self.marks.normal, False)
        h = self.heights(self.marks.place, self.marks.normal)
        shows = np.abs(h) > 0.06 * depth
        self.busy = cKDTree(self.marks.place[shows]) if shows.any() else None

    @property
    def reach(self) -> float:
        return REACH * self.sigma

    def near(self, x: np.ndarray, extra: np.ndarray | float = 0.0) -> np.ndarray:
        """Which points, or things as large as `extra` around them, a detail moves."""
        if self.busy is None or not len(x):
            return np.zeros(len(x), bool)
        d, _ = self.busy.query(x, distance_upper_bound=self.reach + np.max(extra), workers=parallel.workers(x))
        return d < self.reach + extra

    def _blurred(self, x: np.ndarray, n: np.ndarray, scale: bool):
        m, s = self.marks, self.sigma
        k = min(NEIGHBORS, len(m) + 1)
        fill, strong, true, local = (np.zeros(len(x)) for _ in range(4))

        def some(part):
            d, i = self.tree.query(x[part], k=k, distance_upper_bound=self.reach)
            hit = np.isfinite(d)
            i, d = np.where(hit, i, 0), np.where(hit, d, self.reach)
            # marks around a corner count less, those on the far side of a thin part not at all
            facing = np.clip(np.einsum("ij,ikj->ik", n[part], m.normal[i]) * 2 - 0.4, 0, 1) * hit
            g = (np.exp(-d * d / (2 * s * s)) - math.exp(-REACH ** 2 / 2)) * facing
            fill[part] = (g * m.fill[i]).sum(axis=1)
            if scale:
                strong[part] = (g * m.weight[i]).sum(axis=1) / np.maximum((g * m.size[i]).sum(axis=1), 1e-15)
                true[part] = (g * m.height[i]).sum(axis=1)
                wide = np.exp(-d * d / (2 * (WIDE * s) ** 2)) * (facing > 0)
                local[part] = (np.abs(self.fill)[i] * wide).max(axis=1)
        parallel.by_rows(some, len(x), 20_000)
        spot = 2 * math.pi * s * s
        return (fill / spot, strong, true / spot, local) if scale else fill / spot

    def heights(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Height of the surface at x (mm, negative: cut in)."""
        fill, strong, true, local = self._blurred(x, n, True)
        r = np.clip(np.abs(fill) / np.maximum(local, FAINT), 0, 1)
        depth = np.maximum(self.depth, self.flat * np.abs(n[:, 2]))
        full = np.clip(strong / FULL, 0, 1) * np.clip((local - LOST) / (FAINT - LOST), 0, 1) * depth
        h = np.sign(fill) * r * (3 - r * r) / 2 * full * np.where(fill > 0, RAISED, 1.0)
        return np.clip(np.where(np.abs(true) > np.abs(h), true, h), -MAX_DEPTH_MM, MAX_DEPTH_MM)


class Together:
    """Several kinds of details as one."""

    def __init__(self, *kinds):
        self.kinds = kinds

    def near(self, x: np.ndarray, extra: np.ndarray | float = 0.0) -> np.ndarray:
        return np.any([k.near(x, extra) for k in self.kinds], axis=0)

    def heights(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        all_h = np.stack([k.heights(x, n) for k in self.kinds])
        return np.take_along_axis(all_h, np.abs(all_h).argmax(axis=0)[None], axis=0)[0]


def _own_size(marks: Marks, width: float) -> np.ndarray:
    """Which marks belong to shapes the printer can show at their own size."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    full = Details(marks, width, width)
    fill, share, _, _ = full._blurred(full.marks.place, full.marks.normal, True)
    x = full.marks.place[np.abs(fill) >= OWN * np.maximum(share, NOISE)]
    if len(x) < 2:
        return np.zeros(len(marks), bool)
    a, b = cKDTree(x).query_pairs(0.8 * width, output_type="ndarray").T
    count, group = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(x),) * 2), directed=False)
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(low, group, x)
    np.maximum.at(high, group, x)
    x = x[(np.linalg.norm(high - low, axis=1) >= OWN_WIDTHS * width)[group]]
    if not len(x):
        return np.zeros(len(marks), bool)
    d, _ = cKDTree(x).query(marks.place, distance_upper_bound=width, workers=parallel.workers(marks.place))
    return np.isfinite(d)


def details(v: np.ndarray, f: np.ndarray, tri: np.ndarray, sheets: Relief | None, width: float, depth: float,
            skin: float, far: float, source=None, flat: float = 0.0, lines: tuple[float, float] | None = None,
            kind: np.ndarray | None = None, model: panellines.Model | None = None,
            plain: np.ndarray | None = None):
    """The panel details for a printed surface (v, f) of the source triangles tri: at least
    `width` mm wide and `depth` mm deep, up to `flat` where the surface lies flat. With lines,
    that goes for machinery (kind: what each source triangle is made of, model: the whole model
    they are from). Everywhere else only the main lines are left (panellines), as deep as
    `lines` says (on the sides, flat), and shapes that are large enough to print as they are.
    Where the surface shows the triangles marked in `plain`, there are none at all then.
    None if there is nothing."""
    on = Surface(v, f, skin, far, tri, source, kind, model)
    drawn = sheets.marks(on, SIGMA * width) if sheets is not None and len(sheets) else None
    gaps = seams(on, width)
    found = [m for m in (drawn, gaps) if m is not None]
    if not found:
        return None
    if lines is None:
        out = Details(Marks.join(found), width, depth, flat)
        return out if out.busy is not None else None
    if plain is not None and plain.any():
        drawn, gaps = (m and m.pick(~on.shows(m.place, plain, False)) for m in (drawn, gaps))
        drawn, gaps = (m if m else None for m in (drawn, gaps))
        found = [m for m in (drawn, gaps) if m is not None]
        if not found:
            return None
    own = _own_size(drawn, width) if drawn is not None else np.zeros(0, bool)
    large = drawn.pick(own) if own.any() else None
    if large is not None:
        found[0] = drawn.pick(~own)
    full = Details(Marks.join(found), width, 1.0)
    h = full.heights(full.marks.place, full.marks.normal)
    cut, shows = full.marks.pick(h < -0.35), np.abs(h) > 0.35
    busy = panellines.machinery(cut, on)
    main = panellines.main_lines(cut, on, width)

    def inside(marks: Marks) -> np.ndarray:
        return busy[on.tree.query(marks.place, workers=parallel.workers(marks.place))[1]]
    within = inside(full.marks)
    within[shows] = panellines.beside(full.marks.pick(shows), within[shows], main, width)
    deep, shallow = [full.marks.pick(within)], []
    if large is not None:
        within = inside(large)
        deep.append(large.pick(within))
        shallow.append(large.pick(~within))
    kinds = [Details(Marks.join(marks), width, *how) for marks, how in ((deep, (depth, flat)), (shallow, lines))
             if any(len(m) for m in marks)]
    kinds = [k for k in kinds if k.busy is not None]
    main = panellines.outside(main, busy, on)
    if main:
        kinds.append(panellines.Grooves(main, on, width, *lines))
    return Together(*kinds) if kinds else None


WINDSHIELD = re.compile(r"(?i)wind_?shield")


def left_out(patterns, *names: str) -> bool:
    """Whether any of the names is on the list of parts to leave out. A windshield isn't a shield."""
    names = [WINDSHIELD.sub("windscreen", n) for n in names]
    return any(p.search(n) for p in patterns for n in names)


def load(glb: Path, exclude: list[str] | None = None) -> Relief | None:
    """The height-mapped sheets of a model file, in its own space, or None."""
    from . import models
    doc, bin_, _ = models._read_glb(Path(glb))
    mats = {}
    for i, m in enumerate(doc.get("materials", [])):
        d = depth_of(m)
        if d and (m.get("occlusionTexture") or {}).get("index") is not None:
            mats[i] = d
    if not mats:
        return None
    skip = [re.compile(p) for p in exclude or [] if "decal" not in p.lower()]
    tri, uv, sheet, maps, number = [], [], [], [], {}
    shown = set(_paths(doc).values())       # weapons that were swapped out stay in the file
    for ni, M in models._world_matrices(doc).items():
        node = doc["nodes"][ni]
        mesh = doc["meshes"][node["mesh"]]
        if ni not in shown or left_out(skip, node.get("name") or "", mesh.get("name") or ""):
            continue
        for p in mesh.get("primitives", []):
            mi = p.get("material")
            if mi not in mats or "TEXCOORD_0" not in p.get("attributes", {}) or p.get("mode", 4) != 4:
                continue
            if mi not in number:
                h = height_image(doc, bin_, doc["materials"][mi], mats[mi][1])
                number[mi] = len(maps)
                maps.append({"height": h, "depth": mats[mi][0], "flat": mats[mi][1]})
            pos = np.asarray(models._accessor(doc, bin_, p["attributes"]["POSITION"]), float)
            tex = np.asarray(models._accessor(doc, bin_, p["attributes"]["TEXCOORD_0"]), float)
            tex = _placed_uv(doc["materials"][mi], tex)
            f = (np.asarray(models._accessor(doc, bin_, p["indices"])).reshape(-1, 3).astype(np.int64)
                 if "indices" in p else np.arange(len(pos)).reshape(-1, 3))
            t = pos[f] @ np.asarray(M)[:3, :3].T + np.asarray(M)[:3, 3]
            if np.linalg.det(np.asarray(M)[:3, :3]) < 0:   # a mirrored part: keep the outside outside
                t, f = t[:, ::-1], f[:, ::-1]
            solid = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12
            tri.append(t[solid]), uv.append(tex[f][solid])
            sheet.append(np.full(int(solid.sum()), number[mi]))
    if not tri:
        return None
    return Relief(np.concatenate(tri), np.concatenate(uv), np.concatenate(sheet), maps)


def _paths(doc: dict) -> dict[str, int]:
    """Every node by its path of names from the root; repeats of a name get a number."""
    nodes = doc.get("nodes", [])
    out: dict[str, int] = {}
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)]
    todo = [("", i) for i in scene.get("nodes", [])]
    seen: dict[str, int] = {}
    done: set[int] = set()
    while todo:
        above, i = todo.pop(0)
        if i in done:
            continue
        done.add(i)
        path = f"{above}/{nodes[i].get('name') or ''}"
        n = seen.get(path, 0)
        seen[path] = n + 1
        path += f"#{n}" if n else ""
        out[path] = i
        todo += [(path, c) for c in nodes[i].get("children", [])]
    return out


class _Match:
    """Finds the part of one export that goes with a part of another export of the model."""

    def __init__(self, doc: dict):
        from . import models
        self.doc, self.path = doc, _paths(doc)
        shown = set(self.path.values())
        self.world = {i: np.asarray(m) for i, m in models._world_matrices(doc).items() if i in shown}
        self.named: dict[tuple, list[int]] = {}
        for i in self.world:
            self.named.setdefault(self._names(i), []).append(i)

    def _names(self, i: int) -> tuple[str, str]:
        node = self.doc["nodes"][i]
        return node.get("name") or "", self.doc["meshes"][node["mesh"]].get("name") or ""

    def find(self, path: str, node: str, mesh: str, world: np.ndarray) -> int | None:
        """Same place in the tree, else (a repair hung the part somewhere else) the same
        names, the nearest of them. A part that draws another mesh now doesn't count."""
        i = self.path.get(path)
        if i is not None and (i not in self.world or self._names(i)[1] == mesh):
            return i
        same = self.named.get((node, mesh))
        if not same:
            return None
        return min(same, key=lambda k: float(np.abs(self.world[k] - world).max()))


def add_sheets(glb: Path, textured: Path, log=print) -> int:
    """Copy the height-mapped decal sheets of `textured` into `glb`: the same model
    exported in plain colors, which leaves decals out. They hang on the part they belong
    to, so they follow the landing gear, doors and weapons, and its own mesh and name stay
    as they are. Returns the sheets added."""
    from PIL import Image

    from . import models
    from .printprep import OVERLAY_MATERIAL
    doc, bin_, version = models._read_glb(Path(glb))
    src, src_bin, _ = models._read_glb(Path(textured))
    kinds = {i: d for i, m in enumerate(src.get("materials", [])) if (d := depth_of(m))}
    if not kinds or not doc.get("nodes"):
        return 0
    match, there = _Match(doc), models._world_matrices(src)
    grown = bytearray(bin_)
    views, accs = doc.setdefault("bufferViews", []), doc.setdefault("accessors", [])
    mats: dict[int, int | None] = {}
    made: dict[int, int | None] = {}        # a part's mesh there -> its sheets here
    done: set[tuple[int, str]] = set()

    def put(data: bytes, **acc) -> int:
        grown.extend(b"\0" * (-len(grown) % 4))
        views.append({"buffer": 0, "byteOffset": len(grown), "byteLength": len(data)})
        grown.extend(data)
        if not acc:
            return len(views) - 1
        accs.append({"bufferView": len(views) - 1, **acc})
        return len(accs) - 1

    def material(i: int) -> int | None:
        if i not in mats:
            mats[i] = None
            m, flat = src["materials"][i], kinds[i][1]
            h = height_image(src, src_bin, m, flat)
            if h is not None:
                buf = io.BytesIO()
                Image.fromarray(np.round((1 - h) * 255).clip(0, 255).astype(np.uint8), "L").save(buf, "PNG")
                doc.setdefault("images", []).append({"bufferView": put(buf.getvalue()), "mimeType": "image/png"})
                doc.setdefault("textures", []).append({"source": len(doc["images"]) - 1})
                name = m.get("name") or "details"
                # only what tells what it is: a paint would take the rest for a hull panel
                kind = {k: v for k, v in m["extras"]["semantic"].items()
                        if k in ("is_decal", "bundled_fallbacks", "public_params", "authored_attributes")}
                doc.setdefault("materials", []).append({
                    "name": name if OVERLAY_MATERIAL.search(name) else name + "_decal",
                    "extras": {"semantic": kind, "panel_details": True},
                    "alphaMode": "BLEND", "doubleSided": True,
                    "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0},
                    "occlusionTexture": {"index": len(doc["textures"]) - 1}})
                mats[i] = len(doc["materials"]) - 1
        return mats[i]

    def primitive(p: dict) -> dict | None:
        mi = material(p["material"])
        if mi is None:
            return None
        n = src["accessors"][p["attributes"]["POSITION"]]["count"]
        f = (np.asarray(models._accessor(src, src_bin, p["indices"])).ravel().astype(np.int64)
             if "indices" in p else np.arange(n))
        used, f = np.unique(f, return_inverse=True)      # sheets share the whole hull's vertices
        attrs = {}
        for key in ("POSITION", "NORMAL", "TEXCOORD_0"):
            which = p["attributes"].get(key)
            if which is None or src["accessors"][which].get("componentType") != 5126 or src["accessors"][which]["count"] != n:
                continue
            a = np.asarray(models._accessor(src, src_bin, which), np.float32)[used]
            if key == "TEXCOORD_0":
                a = _placed_uv(src["materials"][p["material"]], a)
            bounds = {"min": a.min(axis=0).tolist(), "max": a.max(axis=0).tolist()} if key == "POSITION" else {}
            attrs[key] = put(a.astype("<f4").tobytes(), componentType=5126, count=len(a),
                             type={2: "VEC2", 3: "VEC3"}[a.shape[1]], **bounds)
        if "POSITION" not in attrs or "TEXCOORD_0" not in attrs:
            return None
        return {"attributes": attrs, "material": mi, "mode": 4,
                "indices": put(f.astype("<u4").tobytes(), componentType=5125, count=len(f), type="SCALAR")}

    lost = added = 0
    for path, k in _paths(src).items():
        node = src["nodes"][k]
        if node.get("mesh") is None:
            continue
        mesh = src["meshes"][node["mesh"]]
        sheets = [p for p in mesh.get("primitives", [])
                  if p.get("material") in kinds and "TEXCOORD_0" in p.get("attributes", {}) and p.get("mode", 4) == 4]
        if not sheets:
            continue
        name = mesh.get("name") or ""
        to = match.find(path, node.get("name") or "", name, np.asarray(there[k]))
        if to is None:
            lost += len(sheets)
            continue
        if node["mesh"] not in made:            # copies of a part share its sheets
            new = [q for q in map(primitive, sheets) if q]
            added += len(new)
            made[node["mesh"]] = len(doc.setdefault("meshes", [])) if new else None
            if new:
                doc["meshes"].append({"name": f"{name}_details", "primitives": new})
        if made[node["mesh"]] is None or (to, name) in done:
            continue
        done.add((to, name))
        doc["nodes"][to].setdefault("children", []).append(len(doc["nodes"]))
        doc["nodes"].append({"name": f"{doc['nodes'][to].get('name') or name}_details", "mesh": made[node["mesh"]]})
    if lost:
        log(f"  {lost} detail sheet(s) had no matching part and were left out")
    if added:
        doc.setdefault("buffers", [{}])[0]["byteLength"] = len(grown)
        models._write_glb(Path(glb), doc, bytes(grown), version)
    return added


def _placed_uv(mat: dict, uv: np.ndarray) -> np.ndarray:
    """Texture coordinates with the material's own offset, turn and tiling applied."""
    ref = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or mat.get("occlusionTexture") or {}
    t = (ref.get("extensions") or {}).get("KHR_texture_transform")
    if not t:
        return uv
    s, r, o = t.get("scale", [1, 1]), float(t.get("rotation", 0)), t.get("offset", [0, 0])
    x, y = uv[:, 0] * s[0], uv[:, 1] * s[1]
    return np.stack([math.cos(r) * x + math.sin(r) * y + o[0], -math.sin(r) * x + math.cos(r) * y + o[1]],
                    axis=1).astype(uv.dtype)
