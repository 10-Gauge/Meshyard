"""Camo and stripe patterns on painted prints.

Meshyard draws a livery's pattern as an image over the hull panels (paints.py). The
viewer shows the image; a print needs one filament at every spot, so here the image is
reduced to its few flat colors, which are then looked up through the panels' uvs."""
from __future__ import annotations

import hashlib
from functools import cached_property

import numpy as np

from .paints import PATTERN_TILING, PATTERN_TONE, PATTERN_UV

# the uvs a part keeps for its pattern (a trimesh vertex attribute)
UV = "pattern_uv"
# at most this many colors are told apart in one pattern, each covering at least this share
MAX_COLORS = 8
MIN_SHARE = 0.004
# image colors closer than this (sRGB 0-255) are the same paint
SAME_RGB = 10.0


def srgb(lin) -> np.ndarray:
    """Linear 0-1 to sRGB 0-255."""
    lin = np.clip(np.asarray(lin, float), 0, 1)
    return 255 * np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def _linear(c) -> np.ndarray:
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Pattern:
    """One pattern image times the panel's own color. The work waits until a painted
    print asks: models are also loaded just to be measured."""

    def __init__(self, image, factor, tiling: float):
        self.image, self.factor, self.tiling = image, np.asarray(factor, float), tiling
        self._found = None

    def __deepcopy__(self, memo):
        return self            # never changes; parts are copied a lot

    @cached_property
    def key(self):
        """The same for panels showing the same colors the same way (every material has
        its own copy of a shared image)."""
        return hashlib.md5(self.image.tobytes()).hexdigest(), tuple(np.round(self.factor, 4)), self.tiling

    @property
    def labels(self) -> np.ndarray:
        """Color number of each pixel."""
        return self._read()[0]

    @property
    def colors(self) -> np.ndarray:
        """The pattern's colors, sRGB 0-255."""
        return self._read()[1]

    def _read(self):
        if self._found is None:
            labels, colors = flat_colors(np.asarray(self.image.convert("RGB")))
            self._found = labels, np.round(srgb(_linear(colors) * self.factor))
        return self._found

    def at(self, uv: np.ndarray) -> np.ndarray:
        """Color number at each uv (glTF's: v runs down the image)."""
        h, w = self.labels.shape
        uv = np.nan_to_num(np.asarray(uv, float)) * self.tiling
        x = np.floor((uv[:, 0] % 1.0) * w).astype(int) % w
        y = np.floor((uv[:, 1] % 1.0) * h).astype(int) % h
        return self.labels[y, x]

    def patch_px(self) -> float:
        """About how wide the pattern's patches are, in pixels."""
        lab = self.labels
        edges = int((lab != np.roll(lab, 1, 0)).sum()) + int((lab != np.roll(lab, 1, 1)).sum())
        return 2.0 * lab.size / edges if edges else float("inf")

    def patch_mm(self, triangles: np.ndarray, uvs: np.ndarray) -> float:
        """About how wide its patches are on these triangles (mm, at their size)."""
        a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        mm2 = np.linalg.norm(np.cross(a, b), axis=1)
        p, q = uvs[:, 1] - uvs[:, 0], uvs[:, 2] - uvs[:, 0]
        px2 = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) * self.tiling ** 2 * self.labels.size
        if mm2.sum() <= 0 or px2.sum() <= 0:
            return 0.0
        return self.patch_px() * float(np.sqrt(mm2.sum() / px2.sum()))


def of_part(geom) -> Pattern | None:
    """The pattern Meshyard painted on a loaded glTF part, or None."""
    mat = getattr(geom.visual, "material", None)
    img = getattr(mat, "baseColorTexture", None)
    note = getattr(img, "info", None) or {}
    uv = geom.vertex_attributes.get(PATTERN_UV)
    if PATTERN_TONE not in note or PATTERN_TILING not in note or uv is None or len(uv) != len(geom.vertices):
        return None
    f = getattr(mat, "baseColorFactor", None)
    return Pattern(img, np.ones(3) if f is None else np.asarray(f[:3], float) / 255.0, float(note[PATTERN_TILING]))


def flat_colors(rgb: np.ndarray, least: float = MIN_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """(color number per pixel, the colors) of an image made of flat patches, each covering
    at least a share of it. The blends
    along the patches' soft edges belong to the nearest patch: black fading into tan
    passes through a camo's green."""
    from scipy.ndimage import distance_transform_edt
    a = rgb.astype(np.int32)
    code = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    flat = (code == np.roll(code, 1, 0)) & (code == np.roll(code, 1, 1))
    values, counts = np.unique(code[flat] if flat.mean() > 0.3 else code, return_counts=True)
    order = np.argsort(-counts)
    values, counts = values[order], counts[order]
    table = np.stack([values >> 16, (values >> 8) & 255, values & 255], axis=1).astype(float)
    colors = []
    left = np.ones(len(table), bool)
    while left.any() and len(colors) < MAX_COLORS:
        i = int(np.argmax(np.where(left, counts, -1)))
        same = left & (np.linalg.norm(table - table[i], axis=1) <= SAME_RGB)
        if colors and counts[same].sum() < least * counts.sum():
            left &= ~same
            continue
        colors.append(table[i])
        left &= ~same
    colors = np.array(colors)
    # every distinct color of the image once, then back to the pixels
    codes, inv = np.unique(code, return_inverse=True)
    table = np.stack([codes >> 16, (codes >> 8) & 255, codes & 255], axis=1).astype(float)
    d = np.linalg.norm(table[:, None] - colors[None], axis=2)
    labels = np.argmin(d, axis=1)[inv].reshape(code.shape)
    blend = (d.min(axis=1) > SAME_RGB)[inv].reshape(code.shape)
    if blend.any() and not blend.all() and flat.mean() > 0.3:
        at = distance_transform_edt(blend, return_distances=False, return_indices=True)
        labels = labels[at[0], at[1]]
    return labels.astype(np.uint8), colors
