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
# brushed metal: the game's files have the same material twice, as the 300 series' brushed
# aluminum with this shine and as the Nox Kue's shells with a sixth of it, a dull dark gray.
# The Kue is silver in every picture of it, and the game describes it as brushed silver.
BRUSHED_SHINE = 0.262
DULL_SHINE = 0.06       # (the brushed panels that are dark on purpose have more than this)
LIGHT_PAINT = 0.1
# bare colored metal: next to no paint, and a shine this bright and this far from gray (0-1).
# A brighter one counts on its picture: the ROC-DS's wheel rings (0.4) are dark brass.
BLACK_PAINT = 0.03
METAL_SHINE = (0.1, 0.3)
METAL_COLOR = 0.55
# a layer marked as metal whose shine in the shader is no brighter than this (linear) is
# glossy paint (the brightest such is 0.12, the dullest real metal 0.15)
GLOSS = 0.14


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


def _pixels(root: Path, rel: str | None, most: int = 256, size: tuple[int, int] | None = None):
    import numpy as np
    from PIL import Image
    if not rel:
        return None
    try:
        with Image.open(root / rel) as img:
            img.thumbnail((most, most))
            img = img.convert("RGB")
            return np.asarray(img.resize(size) if size else img, float) / 255.0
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
    pos = models._accessor(doc, bin_, prim["attributes"]["POSITION"])       # (parts share big buffers)
    tri = models._accessor(doc, bin_, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos))
    tri = tri[:len(tri) // 3 * 3].reshape(-1, 3)
    a, b, c = (pos[tri[:, k]].astype(float) for k in range(3))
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


def layered(sm: dict | None) -> bool:
    """Whether a panel is in the older shader with two paints."""
    return (sm or {}).get("shader_family") == "Illum" and "%BLENDLAYER" in str(_attrs(sm).get("StringGenMask") or "")


def _dulled_metal(sm: dict, paint: list[float], shine: list[float] | None) -> bool:
    """Whether a panel's second layer is brushed metal that lost its shine: a light paint and
    next to no shine under a brushed metal map."""
    brushed = any(t.get("slot") == "TexSlot13" and "brushed" in str(t.get("source_path") or t.get("export_path") or "").lower()
                  for t in sm.get("texture_slots") or [])
    return brushed and "%DETAIL_MAPPING" in str(_attrs(sm).get("StringGenMask") or "") \
        and max(paint) > LIGHT_PAINT and shine is not None and max(shine) < DULL_SHINE


def colored_metal(sm: dict) -> bool:
    """Whether a panel's second layer is bare colored metal: black paint under a strongly
    colored shine (the Nox's bronze frame, the Defender's copper). The game shows that
    shine at full strength, brighter than its picture in TexSlot10 would leave it: with the
    picture the frame came out near black. Measured against the Nox Kue's silver shells."""
    params = sm.get("public_params") or {}
    paint, shine = _rgb(params.get("BlendLayer2DiffuseColor")), _rgb(params.get("BlendLayer2SpecularColor"))
    if not layered(sm) or paint is None or shine is None or not _slot(sm, "TexSlot10"):
        return False
    hi = max(shine)
    return max(paint) < BLACK_PAINT and METAL_SHINE[0] <= hi < METAL_SHINE[1] and (hi - min(shine)) / hi >= METAL_COLOR


def glossy_paint(sm: dict) -> tuple[list[float], str | None, float] | None:
    """(color, its picture's file, how often that repeats) of a panel whose main layer is
    marked as metal while its shine in the shader is only gloss (the ROC-DS's red gas
    bottle, white as bare metal); None for others. The shader's own two colors count, stored
    as square roots. Its picture repeats by the layer's tiling, not the material's."""
    values = (sm.get("shader_graph") or {}).get("values") or {}
    color, shine = _rgb(values.get("Primary Diff")), _rgb(values.get("Primary Spec"))
    if sm.get("shader_family") != "HardSurface" or color is None or shine is None \
            or max(shine) ** 2 > GLOSS or models.bare_metal_color(sm):
        return None
    layer = (sm.get("layer_manifest") or [{}])[0]
    own = {a.get("name"): a.get("value") for a in (layer.get("resolved_material") or {}).get("authored_public_params") or []}
    scale = 1.0
    for v in (_attrs(layer).get("UVTiling"), own.get("LayerTiling")):
        try:
            scale *= float(v) or 1.0
        except (TypeError, ValueError):
            pass
    return [min(1.0, c * c) for c in color], layer.get("diffuse_export_path"), scale


def layered_look(doc: dict, bin_: bytes, material: int, sm: dict, root: Path | None) -> tuple[list, list, list] | None:
    """(paint color, shine color, average of the exported picture), all linear, of a panel
    with two layers; None for other panels and those that look as exported."""
    attrs = _attrs(sm)
    params = sm.get("public_params") or {}
    second, shine2 = _rgb(params.get("BlendLayer2DiffuseColor")), _rgb(params.get("BlendLayer2SpecularColor"))
    first = _rgb(attrs.get("Diffuse"))
    if root is None or not layered(sm) or first is None or second is None:
        return None
    if _dulled_metal(sm, second, shine2):
        shine2 = [BRUSHED_SHINE] * 3
    if any(t.get("slot") == "TexSlot10" and not t.get("export_path") for t in sm.get("texture_slots") or []):
        return None         # its shine is in a picture we don't have
    w = blend(sm, root, vertex_alpha(doc, bin_, material))
    two = _slot(sm, "TexSlot9")
    # a sheet can hold many small pictures: only what the parts show of it counts (over the
    # whole sheet, the Hawk's light gray landing gear printed near black)
    at = spots(doc, bin_, material)

    def mean(slot: str, missing: float = 1.0) -> list[float]:
        rel = _slot(sm, slot)
        return average_seen(root, rel, at) if rel else [missing] * 3

    picture = mean("TexSlot9" if two else "TexSlot1")           # the export shows the second one's
    mix = lambda a, ta, b, tb: [(1 - w) * x * tx + w * y * ty for x, tx, y, ty in zip(a, ta, b, tb)]  # noqa: E731
    color = mix(first, mean("TexSlot1"), second, mean("TexSlot9", NO_PICTURE))
    # (the second shine is often white times a dark picture: leather, atlases)
    shine = mix(_rgb(attrs.get("Specular")) or [0.04] * 3, mean("TexSlot4"), shine2 or [0.04] * 3,
                [1.0] * 3 if colored_metal(sm) else mean("TexSlot10"))
    return color, shine, picture


def atlas_layers(doc: dict, bin_: bytes, material: int, sm: dict, root: Path | None):
    """(paint, shine) of a panel with two layers whose pictures are an atlas: the two colors
    at every spot of the picture (h x w x 3, linear). None for panels of one look."""
    import numpy as np
    params, attrs = sm.get("public_params") or {}, _attrs(sm)
    second, shine2 = _rgb(params.get("BlendLayer2DiffuseColor")), _rgb(params.get("BlendLayer2SpecularColor"))
    first = _rgb(attrs.get("Diffuse"))
    two, lit = _slot(sm, "TexSlot9"), _slot(sm, "TexSlot10")
    if root is None or not layered(sm) or first is None or second is None or not two or not lit:
        return None
    at = spots(doc, bin_, material)
    small = [_pixels(root, rel) for rel in (two, lit)]
    if at is None or any(a is None for a in small) or max(float(picked(a, at).std(axis=0).max()) for a in small) <= ATLAS:
        return None
    w = blend(sm, root, vertex_alpha(doc, bin_, material))
    size = None

    def picture(rel: str | None):
        nonlocal size
        a = _pixels(root, rel, 1024, size)
        if a is None:
            return 1.0
        size = size or (a.shape[1], a.shape[0])
        return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)

    top = np.array(second) * picture(two), np.array(shine2 or [0.04] * 3) * picture(lit)
    under = np.array(first) * picture(_slot(sm, "TexSlot1")), \
        np.array(_rgb(attrs.get("Specular")) or [0.04] * 3) * picture(_slot(sm, "TexSlot4"))
    return tuple((1 - w) * u + w * t for u, t in zip(under, top))


def differs(a: list[float], b: list[float]) -> bool:
    return max(abs(x - y) for x, y in zip(_srgb(a), _srgb(b))) >= CLEAR


def layer_picture(sm: dict, root: Path | None) -> str | None:
    """The color picture of a panel's main layer, where the export leaves the panel plain
    white (the atlas on the Nova's missile launchers); None when there is none to show."""
    layer = (sm.get("layer_manifest") or [{}])[0]
    rel = layer.get("diffuse_export_path")
    a = _pixels(root, rel) if root is not None else None
    return rel if a is not None and float(a.max() - a.min()) > 0.1 else None


def spots(doc: dict, bin_: bytes, material: int, count: int = SPOTS):
    """Picture coordinates (count x 2) of spots spread evenly over a material's surface.
    None when no part has any."""
    import numpy as np
    corners, areas = [], []
    for prim in _primitives(doc, material):
        ai = (prim.get("attributes") or {}).get("TEXCOORD_0")
        if ai is None:
            continue
        uv = models._accessor(doc, bin_, ai)
        tri, area = _corners(doc, bin_, prim)
        part = uv[tri]
        corners.append(part / np.iinfo(uv.dtype).max if uv.dtype.kind == "u" else part)
        areas.append(area)
    total = np.cumsum(np.concatenate(areas)) if areas else np.zeros(0)
    if not len(total) or not total[-1] > 0:
        return None
    rng = np.random.default_rng(0)
    pick = np.searchsorted(total, (np.arange(count) + rng.random(count)) / count * total[-1])
    at = rng.dirichlet([1.0, 1.0, 1.0], count)
    return np.einsum("nc,ncd->nd", at, np.concatenate(corners)[np.minimum(pick, len(total) - 1)])


def picked(a, at):
    """A picture's pixels at these spots, as the picture stores them."""
    import numpy as np
    h, w = a.shape[:2]
    uv = np.asarray(at) % 1.0
    return a[(uv[:, 1] * h).astype(int) % h, (uv[:, 0] * w).astype(int) % w]


def average_seen(root: Path, rel: str, at) -> list[float]:
    """A picture's average color at a part's spots, linear; the whole one's without spots."""
    import numpy as np
    a = _pixels(root, rel)
    if a is None or at is None:
        return _mean(root, rel)
    c = picked(a, at)
    return [float(v) for v in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).mean(axis=0)]


def varied(doc: dict, bin_: bytes, material: int, sm: dict, root: Path) -> float:
    """How much the exported picture differs from one place on a panel to the next (0-1):
    an atlas holds many small pictures, a plain panel's is one even gray."""
    a = _pixels(root, _slot(sm, "TexSlot9") or _slot(sm, "TexSlot1"))
    at = spots(doc, bin_, material) if a is not None else None
    return float(picked(a, at).std(axis=0).max()) if at is not None else 0.0
