"""The second paint layer of panels in the older "Illum" shader.

Such a panel holds two paints and a mask. How much of the second shows is the vertex
color's alpha times the mask's red, pushed up by BlendFactor and BlendFalloff: on most
panels nearly all of it (the Avenger Renegade's yellow, the Valkyrie CitizenCon's copper).
The export draws the first paint's color over the second one's picture, near black there.
"""
from __future__ import annotations

from pathlib import Path

from . import models

# the shader's stand-in for a second layer without a picture
NO_PICTURE = 0.502
# colors closer than this (sRGB, 0-255) look the same: the panel stays as exported
CLEAR = 24
# a picture that varies more than this over a panel's parts (0-1) is an atlas
ATLAS = 0.1
# where a picture's average is measured on a part
SPOTS = 20_000


def _attrs(sm: dict) -> dict:
    return {a.get("name"): a.get("value") for a in sm.get("authored_attributes") or []}


def _rgb(v) -> list[float] | None:
    try:
        rgb = [float(x) for x in (v if isinstance(v, list) else str(v).split(","))]
    except (TypeError, ValueError):
        return None
    return rgb if len(rgb) == 3 else None


def _slot(sm: dict, slot: str) -> str | None:
    return next((t["export_path"] for t in sm.get("texture_slots") or []
                 if t.get("slot") == slot and t.get("export_path")), None)


def _pixels(root: Path, rel: str | None):
    import numpy as np
    from PIL import Image
    if not rel:
        return None
    try:
        with Image.open(root / rel) as img:
            img.thumbnail((256, 256))
            return np.asarray(img.convert("RGB"), float) / 255.0
    except (OSError, ValueError):
        return None


def _mean(root: Path, rel: str | None, missing: float = 1.0) -> list[float]:
    """A picture's average color, linear."""
    import numpy as np
    a = _pixels(root, rel)
    if a is None:
        return [missing] * 3
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return [float(v) for v in lin.reshape(-1, 3).mean(axis=0)]


def _primitives(doc: dict, material: int):
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives") or []:
            if prim.get("material") == material and prim.get("mode", 4) == 4:
                yield prim


def _corners(doc: dict, bin_: bytes, prim: dict):
    """A primitive's triangles as vertex numbers (n x 3), and their areas."""
    import numpy as np
    pos = models._accessor(doc, bin_, prim["attributes"]["POSITION"]).astype(float)
    tri = models._accessor(doc, bin_, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos))
    tri = tri[:len(tri) // 3 * 3].reshape(-1, 3)
    a, b, c = (pos[tri[:, k]] for k in range(3))
    return tri, np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def vertex_alpha(doc: dict, bin_: bytes, material: int):
    """The vertex alpha across a material's surface: 64 values, each for the same share of
    its area. None when the model has no vertex colors there."""
    import numpy as np
    values, weights = [], []
    for prim in _primitives(doc, material):
        ai = (prim.get("attributes") or {}).get("COLOR_0")
        if ai is None or doc["accessors"][ai].get("type") != "VEC4":
            continue
        col = models._accessor(doc, bin_, ai)
        top = np.iinfo(col.dtype).max if col.dtype.kind == "u" else 1.0
        tri, area = _corners(doc, bin_, prim)
        values.append((col[tri, 3].astype(float) / top).mean(axis=1))
        weights.append(area)
    if not values:
        return None
    v, w = np.concatenate(values), np.concatenate(weights)
    if w.sum() <= 0:
        return None
    order = np.argsort(v)
    share = np.cumsum(w[order]) / w.sum()
    return v[order][np.minimum(np.searchsorted(share, (np.arange(64) + 0.5) / 64), len(v) - 1)]


def blend(sm: dict, root: Path, alpha) -> float:
    """How much of a panel shows its second layer (0-1), on average."""
    import numpy as np
    p = sm.get("public_params") or {}
    number = lambda k, d: float(p.get(k, d) or 0)  # noqa: E731
    mask = _pixels(root, _slot(sm, "TexSlot12"))
    m = np.quantile(mask[..., 0], (np.arange(64) + 0.5) / 64) if mask is not None else np.ones(1)
    a = np.asarray(alpha, float) if alpha is not None else np.array([0.5])      # (what most parts have)
    lit = np.outer(a, m) * (1.0 + number("BlendFactor", 0.0))
    return float(np.clip(lit ** max(number("BlendFalloff", 1.0), 0.01), 0.0, 1.0).mean())


def _srgb(c) -> list[float]:
    return [255 * (12.92 * v if v <= 0.0031308 else 1.055 * min(v, 1.0) ** (1 / 2.4) - 0.055) for v in c]


def layered_look(doc: dict, bin_: bytes, material: int, sm: dict, root: Path | None) -> tuple[list, list, list] | None:
    """(paint color, shine color, average of the exported picture), all linear, of a panel
    with two layers; None for other panels and those that look as exported."""
    attrs = _attrs(sm)
    params = sm.get("public_params") or {}
    second, shine2 = _rgb(params.get("BlendLayer2DiffuseColor")), _rgb(params.get("BlendLayer2SpecularColor"))
    first = _rgb(attrs.get("Diffuse"))
    if root is None or sm.get("shader_family") != "Illum" or "%BLENDLAYER" not in str(attrs.get("StringGenMask") or "") \
            or first is None or second is None:
        return None
    if any(t.get("slot") == "TexSlot10" and not t.get("export_path") for t in sm.get("texture_slots") or []):
        return None         # its shine is in a picture we don't have
    w = blend(sm, root, vertex_alpha(doc, bin_, material))
    two = _slot(sm, "TexSlot9")
    # a sheet can hold many small pictures: only what the parts show of it counts (over the
    # whole sheet, the Hawk's light gray landing gear printed near black)
    def mean(slot: str, missing: float = 1.0) -> list[float]:
        rel = _slot(sm, slot)
        return average_seen(doc, bin_, material, root, rel) if rel else [missing] * 3

    picture = mean("TexSlot9" if two else "TexSlot1")           # the export shows the second one's
    mix = lambda a, ta, b, tb: [(1 - w) * x * tx + w * y * ty for x, tx, y, ty in zip(a, ta, b, tb)]  # noqa: E731
    color = mix(first, mean("TexSlot1"), second, mean("TexSlot9", NO_PICTURE))
    # (the second shine is often white times a dark picture: leather, atlases)
    shine = mix(_rgb(attrs.get("Specular")) or [0.04] * 3, mean("TexSlot4"), shine2 or [0.04] * 3, mean("TexSlot10"))
    return color, shine, picture


def differs(a: list[float], b: list[float]) -> bool:
    return max(abs(x - y) for x, y in zip(_srgb(a), _srgb(b))) >= CLEAR


def layer_picture(sm: dict, root: Path | None) -> str | None:
    """The color picture of a panel's main layer, where the export leaves the panel plain
    white (the atlas on the Nova's missile launchers); None when there is none to show."""
    layer = (sm.get("layer_manifest") or [{}])[0]
    rel = layer.get("diffuse_export_path")
    a = _pixels(root, rel) if root is not None else None
    return rel if a is not None and float(a.max() - a.min()) > 0.1 else None


def _seen(doc: dict, bin_: bytes, material: int, a, spots: int = 0):
    """The picture's pixel in the middle of each of a material's triangles (n x 3, as in
    the picture), and the triangles' areas; or at about this many spots all over a part's
    triangles, and their share of the area. None when no part has picture coordinates."""
    import numpy as np
    rng = np.random.default_rng(0)
    colors, areas = [], []
    for prim in _primitives(doc, material):
        ai = (prim.get("attributes") or {}).get("TEXCOORD_0")
        if ai is None:
            continue
        uv = models._accessor(doc, bin_, ai)
        if uv.dtype.kind == "u":
            uv = uv / np.iinfo(uv.dtype).max
        tri, area = _corners(doc, bin_, prim)
        if not len(tri):
            continue
        n = min(max(spots // len(tri), 4), 1000) if spots else 1
        at = rng.dirichlet([1.0, 1.0, 1.0], (len(tri), n)) if spots else np.full((len(tri), 1, 3), 1 / 3)
        mid = np.einsum("tnc,tcd->tnd", at, uv[tri]).reshape(-1, uv.shape[1]) % 1.0
        area = np.repeat(area / n, n)
        h, w = a.shape[:2]
        colors.append(a[(mid[:, 1] * h).astype(int) % h, (mid[:, 0] * w).astype(int) % w])
        areas.append(area)
    if not areas or sum(x.sum() for x in areas) <= 0:
        return None
    return np.concatenate(colors), np.concatenate(areas)


def average_seen(doc: dict, bin_: bytes, material: int, root: Path, rel: str) -> list[float]:
    """A picture's average color where a material's parts show it, linear."""
    import numpy as np
    a = _pixels(root, rel)
    seen = _seen(doc, bin_, material, a, SPOTS) if a is not None else None
    if seen is None:
        return _mean(root, rel)
    c, area = seen
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return [float(v) for v in (lin * area[:, None]).sum(axis=0) / area.sum()]


def varied(doc: dict, bin_: bytes, material: int, sm: dict, root: Path) -> float:
    """How much the exported picture differs from one part of a panel to the next (0-1):
    an atlas holds many small pictures, a plain panel's is one even gray."""
    import numpy as np
    a = _pixels(root, _slot(sm, "TexSlot9") or _slot(sm, "TexSlot1"))
    seen = _seen(doc, bin_, material, a) if a is not None else None
    if seen is None:
        return 0.0
    c, area = seen
    mean = (c * area[:, None]).sum(axis=0) / area.sum()
    return float(np.sqrt((((c - mean) ** 2) * area[:, None]).sum(axis=0) / area.sum()).max())
