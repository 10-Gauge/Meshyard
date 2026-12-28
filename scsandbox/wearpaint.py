"""Colors of armor, clothing and hair, worked out from the materials in their export.

Wearables use the game's layer blend shader: four base layers (metal, leather, denim...),
each with its own tint, placed by a blend map. The export paints the whole part in its
first layer's color, so a jacket came out as white as its untinted zipper metal. Here
every triangle takes the color of the layer the blend map puts on it, and those with more
than one on them (stripes, camo, a racing jacket's lettering) show the map itself.

Logos, serials and stripes come from one more image per material, its decal sheet. Where
on the sheet a point of the mesh lies is packed into its vertex color.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import models, tools
from .installs import Install

VERSION = 7         # bump when these colors change, so painted models are exported again
METAL_SPEC = 0.2    # a specular color this bright is metal: the color you see
PLAIN_SPEC = 0.04   # what anything that isn't metal reflects
# The blend map's red, green and blue place layers 1 to 3 and what they leave is layer 4.
# Materials that lack a layer show it: their map leaves that layer's channel empty (the
# Geist armor has no layer 1 and no red). A material with no map is all layer 1.
LAYERS = ("BaseLayer1", "BaseLayer2", "BaseLayer3", "BaseLayer4")
IMAGE_PX = 1024     # the size of a decal or pattern image at most...
IMAGE_M = 0.001     # ...and how much of the model a pixel is worth (meters)
SHOWN = "shown_color"   # extras: the color (linear) of a part whose image has it, for the viewer's window tint
GRAIN_M = 0.005     # patches narrower than this are the grain of a fabric: one color in a print
MIXED = 0.02        # a triangle shows two layers when the second covers this share of the map around it
SEEN = 0.1          # a decal shows where its sheet is at least this opaque


def _floats(v, n: int) -> list[float] | None:
    try:
        out = [float(x) for x in (v.split(",") if isinstance(v, str) else v)]
    except (TypeError, ValueError, AttributeError):
        return None
    return out if len(out) == n else None


def _number(params: dict, name: str, default: float) -> float:
    try:
        return float(params.get(name, default))
    except (TypeError, ValueError):
        return default


def _tint_mode(layer: dict) -> int:
    """0: the tint and palette color diffuse and specular, 1: diffuse only, 2: specular only."""
    for p in (layer.get("resolved_material") or {}).get("authored_public_params") or []:
        if p.get("name") == "TintMode":
            return int(_number({"v": p.get("value")}, "v", 0))
    return 0


def layer_color(layer: dict, palette: dict | None, means: dict | None = None) -> tuple[list[float], bool]:
    """(linear color, whether it's bare metal) of one layer: its material's diffuse times
    its tint and its palette entry, or its specular color where that is metal. The tint
    colors that too unless the material says diffuse only (gold braid is a white silk with a
    gold tint), but a palette entry replaces it outright. means: the average colors of the
    layer material's own textures by slot, 1 the diffuse and 6 the specular."""
    means = means or {}
    snap = layer.get("layer_snapshot") or {}
    diffuse = _floats(snap.get("diffuse"), 3) or [1.0, 1.0, 1.0]
    spec = _floats(snap.get("specular"), 3) or [0.04, 0.04, 0.04]
    tint = _floats(layer.get("tint_color"), 3) or [1.0, 1.0, 1.0]
    color = [d * t * m for d, t, m in zip(diffuse, tint, means.get("TexSlot1") or (1.0, 1.0, 1.0))]
    spec = [v * m for v, m in zip(spec, means.get("TexSlot6") or (1.0, 1.0, 1.0))]
    metal = max(spec) >= METAL_SPEC     # before its tint: a dark one makes dark metal, not cloth
    mode = _tint_mode(layer)
    if mode != 1:
        spec = [v * t for v, t in zip(spec, tint)]
    if palette and layer.get("palette_tint"):
        entry = _floats(palette.get("resolved_color"), 3)
        if entry and mode != 2:
            color = [c * e for c, e in zip(color, entry)]
        entry_spec = _floats((palette.get("resolved_finish") or {}).get("specular"), 3)
        if entry_spec and mode != 1:
            spec, metal = entry_spec, max(entry_spec) >= METAL_SPEC
    shown = [min(max(c, 0.0), 1.0) for c in (spec if metal else color)]
    # metal tinted darker than the shine of plain surfaces would swallow all light: glossy black
    return shown, metal and max(shown) >= PLAIN_SPEC


def _semantic(mat: dict) -> dict:
    return (mat.get("extras") or {}).get("semantic") or {}


def base_layers(mat: dict, load_means=lambda layer: None) -> dict[int, tuple[list[float], bool]]:
    """{0..3: (color, metal)} for the base layers a layer blend material has."""
    if str((mat.get("extras") or {}).get("shader") or "").lower() != "layerblend_v2":
        return {}
    sem = _semantic(mat)
    palettes = {p.get("index"): p for p in (sem.get("palette") or {}).get("layers") or []}
    return {LAYERS.index(la["name"]): layer_color(la, palettes.get(la.get("index")), load_means(la))
            for la in sem.get("layer_manifest") or [] if la.get("name") in LAYERS}


def blend_map_path(mat: dict) -> str | None:
    for t in _semantic(mat).get("texture_slots") or []:
        if t.get("role") == "blend_mask" and t.get("path") and not t.get("is_virtual"):
            return t["path"]
    return None


def decal_sheet_path(mat: dict) -> str | None:
    """The image a layer blend material takes its logos and markings from."""
    sem = _semantic(mat)
    flags = next((str(a.get("value") or "").upper().split("%") for a in sem.get("authored_attributes") or []
                  if a.get("name") == "StringGenMask"), None)
    if flags is not None and ("DECALS" not in flags or "WEAR_DIRT_AO_VERTEX" in flags):
        return None         # it has the image but doesn't draw it, or its vertex colors mean something else
    for t in sem.get("texture_slots") or []:
        if t.get("slot") == "TexSlot9" and t.get("path") and not t.get("is_virtual"):
            return t["path"]
    return None


def decal_uv(colors: np.ndarray) -> np.ndarray:
    """Where on the decal sheet each point lies (v down the image, repeating), from its
    vertex color: two 12-bit numbers in red, green and blue. NaN where nothing is stored."""
    c = np.asarray(colors)[:, :3]
    if c.dtype != np.uint8:
        c = np.rint(c.astype(float) * (255.0 if c.dtype.kind == "f" else 255.0 / np.iinfo(c.dtype).max))
    c = c.astype(np.int64)
    packed = (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    uv = np.stack([packed >> 12, packed & 4095], axis=1) / 4095.0 * 4.0 - 0.5
    uv[packed == 0xFFFFFF] = np.nan         # plain white: a mesh without them
    return uv


def _totals(image: np.ndarray) -> np.ndarray:
    """How much of a yes/no image is yes above and left of each pixel, for _share_of_box."""
    h, w = image.shape
    total = np.zeros((h + 1, w + 1), np.int32)
    np.cumsum(np.cumsum(image, axis=0, dtype=np.int32), axis=1, out=total[1:, 1:])
    return total


def _share_of_box(total: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """How much of the box around each triangle on a yes/no image (its _totals, repeating)
    is yes."""
    tri = uv[faces].astype(float)
    out = np.zeros(len(faces))
    ok = np.isfinite(tri).all(axis=(1, 2))
    if not ok.any():
        return out
    tri = tri[ok] - np.floor(tri[ok].mean(axis=1, keepdims=True))
    h, w = total.shape[0] - 1, total.shape[1] - 1
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    x0, y0 = (np.clip(np.floor(lo[:, k] * n), 0, n - 1).astype(int) for k, n in ((0, w), (1, h)))
    x1, y1 = (np.clip(np.floor(hi[:, k] * n), 0, n - 1).astype(int) + 1 for k, n in ((0, w), (1, h)))
    out[ok] = (total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]) / ((x1 - x0) * (y1 - y0))
    return out


def decal_faces(alpha: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Which triangles have anything of a decal sheet (its alpha, H x W) on them."""
    return _share_of_box(_totals(alpha >= SEEN), uv, faces) > 0


def layer_image(mask: np.ndarray, present: list[int]) -> np.ndarray:
    """The layer (0..3) a blend map (H x W x 3) shows at each pixel, among the ones present."""
    left = np.clip(1.0 - mask.sum(axis=2), 0.0, 1.0)
    weight = np.stack([mask[..., k] if k < 3 else left for k in present])
    return np.asarray(present, np.uint8)[np.argmax(weight, axis=0)]


def _on_faces(image: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """What an image (H x W...) shows at some spots spread over each triangle."""
    n = 12
    a, b = np.array([(i + 1 / 3, j + 1 / 3) for i in range(n) for j in range(n - i)]).T / n
    at = np.einsum("sw,twc->tsc", np.stack([a, b, 1 - a - b], axis=1), np.nan_to_num(uv)[faces].astype(float)) % 1.0
    h, w = image.shape[:2]
    return image[(at[..., 1] * h).astype(int).clip(0, h - 1), (at[..., 0] * w).astype(int).clip(0, w - 1)]


def edge_matters_more(look: np.ndarray, colors: np.ndarray, uv: np.ndarray, sheet: np.ndarray, decal_uv: np.ndarray,
                      faces: np.ndarray, layer: int) -> np.ndarray:
    """Which triangles would lose more in one layer's color with their decal than without
    it: a line of stitches runs beside many a color edge. look: a layer image, colors: of
    the layers, sRGB, uv: on the look."""
    under, ink = colors[_on_faces(look, uv, faces)], _on_faces(sheet, decal_uv, faces)
    cover = ink[..., 3]
    edge = (np.abs(under - colors[layer]).sum(axis=2) * (1 - cover)).mean(axis=1)
    return edge > 1.2 * (np.abs(ink[..., :3] - under).sum(axis=2) * cover).mean(axis=1)


def _image_width(pos: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> float:
    """How wide a whole image is on these triangles (meters)."""
    def area(p):
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        return (np.linalg.norm(np.cross(a, b), axis=1) if p.shape[2] == 3
                else np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum()
    on_image = area(np.nan_to_num(uv)[faces].astype(float))
    return math.sqrt(area(pos[faces].astype(float)) / on_image) if on_image > 0 else 0.0


def _patch_width(look: np.ndarray) -> float:
    """About how wide the patches of a layer image are, as a share of its width."""
    edges = int((look != np.roll(look, 1, 0)).sum()) + int((look != np.roll(look, 1, 1)).sum())
    return 2.0 * look.size / edges / look.shape[1] if edges else 1.0


def _srgb(lin) -> np.ndarray:
    a = np.asarray(lin, np.float32)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 0) ** (1 / 2.4) - 0.055)


def _picture(x: np.ndarray, whole: int, px: int):
    """An sRGB array (0..1), part of an image that was `whole` pixels across, as a PIL image
    with the detail of one `px` across."""
    from PIL import Image
    im = Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8), "RGB")
    scale = min(1.0, px / whole, IMAGE_PX / max(im.size))
    return im if scale >= 1.0 else im.resize([max(1, round(v * scale)) for v in im.size], Image.BOX)


def _decal_images(sheet: np.ndarray, color: list[float], metal: bool, uvs: list[tuple], px: int) -> tuple:
    """(image, shine image or None, the uvs on it): the part of the sheet (H x W x 4, 0..1)
    that some triangles show, over the color of the layer under it. uvs: (uv, faces) pairs,
    px: how many pixels the whole sheet is worth."""
    h, w = sheet.shape[:2]
    moved, lo, hi = [], np.full(2, np.inf), np.full(2, -np.inf)
    for uv, faces in uvs:
        uv = np.nan_to_num(uv).astype(float)
        shift = np.zeros_like(uv)
        for k in range(3):      # each triangle to the first copy of the sheet
            shift[faces[:, k]] = np.floor(uv[faces].mean(axis=1))
        uv = uv - shift
        lo, hi = np.minimum(lo, uv[faces].min(axis=(0, 1))), np.maximum(hi, uv[faces].max(axis=(0, 1)))
        moved.append(uv)
    x0, y0 = (int(max(0, math.floor(lo[k] * n) - 2)) for k, n in ((0, w), (1, h)))
    x1, y1 = (int(min(n, math.ceil(hi[k] * n) + 2)) for k, n in ((0, w), (1, h)))
    if lo.min() < -0.01 or hi.max() > 1.01:         # runs over the edge: the sheet repeats
        x0, y0, x1, y1 = 0, 0, w, h
    part = sheet[y0:y1, x0:x1]
    a = part[..., 3:]
    image = _picture(part[..., :3] * a + _srgb(color) * (1.0 - a), max(w, h), px)
    shine = None
    if metal:       # ink on metal doesn't shine: blue is the metal, green the roughness
        shine = _picture(np.concatenate([np.ones_like(a), np.ones_like(a), 1.0 - a], axis=2), max(w, h), px)
    scale = np.array([w / (x1 - x0), h / (y1 - y0)])
    return image, shine, [((uv - np.array([x0 / w, y0 / h])) * scale).astype(np.float32) for uv in moved]


def glass_color(mat: dict) -> list[float] | None:
    """The tint of a visor, which the export leaves white; None for clear glass, one that
    takes a palette's color, and everything else."""
    if str((mat.get("extras") or {}).get("shader") or "").lower() != "glasspbr":
        return None
    said = {a.get("name"): str(a.get("value") or "") for a in _semantic(mat).get("authored_attributes") or []}
    tint = _floats(said.get("Diffuse"), 3)
    return tint if tint and min(tint) < 0.99 and "USE_TINT_PALETTE" not in said.get("StringGenMask", "").upper() else None


def hair_color(params: dict) -> list[float]:
    """The middle color of a head of hair from its melanin and dye (the hair shader's
    own formula, taken for the average hair)."""
    melanin = min(max(_number(params, "BaseMelanin", 0.5), 0.0), 1.0)
    red = min(max(_number(params, "BaseMelaninRedness", 0.0), 0.0), 1.0)
    # absorption of the two hair pigments, seen through a hair of roughness 0.3
    amount = -math.log(max(1.0 - melanin * melanin, 0.0001))
    dark = [1.2 * v for v in (0.419, 0.697, 1.37)]
    ginger = [(2.4 * v) ** 1.35 for v in (0.187, 0.4, 1.05)]
    b = 0.3
    depth = ((((0.245 * b + 5.574) * b - 10.73) * b + 2.532) * b - 0.215) * b + 5.969
    tint = _floats(params.get("BaseTintColor"), 3) or [1.0, 1.0, 1.0]
    color = [math.exp(-math.sqrt(amount * ((1.0 - red) * d + red * g)) * depth) * t
             for d, g, t in zip(dark, ginger, tint)]
    dye = _floats(params.get("DyeColor"), 3)
    if dye:
        d = min(max(_number(params, "DyeAmount", 0.0), 0.0), 1.0)
        some = min(max((d - 0.5) * 2.0, 0.0), 1.0) ** 0.5   # hairs dyed all the way
        k = some + (1.0 - some) * d * d
        color = [c + (v - c) * k for c, v in zip(color, dye)]
    return color


def layer_of_faces(mask: np.ndarray, uv: np.ndarray, faces: np.ndarray, present: list[int],
                   tiling: float = 1.0) -> np.ndarray:
    """The layer (0..3) the blend map gives each triangle, among the ones present.
    mask: H x W x 3 in 0..1, uv as glTF stores it (v runs down the image)."""
    tri = np.asarray(uv, float)[faces] * tiling
    mid = tri.mean(axis=1, keepdims=True)
    at = np.concatenate([mid, mid + 0.6 * (tri - mid)], axis=1)   # the middle, and near each corner
    h, w = mask.shape[:2]
    x = np.floor((at[..., 0] % 1.0) * w).astype(int).clip(0, w - 1)
    y = np.floor((at[..., 1] % 1.0) * h).astype(int).clip(0, h - 1)
    rgb = mask[y, x].mean(axis=1)
    weight = np.concatenate([rgb, np.clip(1.0 - rgb.sum(axis=1, keepdims=True), 0.0, 1.0)], axis=1)
    return np.asarray(present)[np.argmax(weight[:, present], axis=1)]


def paint_doc(doc: dict, bin_: bytes, load_mask, load_means=lambda layer: None,
              load_sheet=lambda path: None) -> tuple[bytes, int]:
    """Give the layer blend and hair materials of a glTF document their colors, splitting
    parts whose triangles are of different layers, and lay their decals on them.
    load_mask(game path) returns the blend map as an H x W x 3 array or None,
    load_means(layer) the average colors of its textures, load_sheet(game path) a decal
    sheet as an H x W x 4 array or None. Returns (binary, materials painted)."""
    from .paints import PATTERN_TILING, PATTERN_TONE, PATTERN_UV, _add_array, _add_texture
    mats = doc.get("materials") or []
    made: dict[tuple, int] = {}
    known: dict[int, dict] = {}
    masks: dict[str, np.ndarray | None] = {}
    sheets: dict[str, np.ndarray | None] = {}
    inked: dict[str, np.ndarray] = {}
    layered: dict[tuple, list[np.ndarray]] = {}
    marked: dict[tuple, list[tuple]] = {}      # what shows decals: (material, layer color...) -> [(part, uv, faces)]
    mixed: dict[int, dict[int, list[tuple]]] = {}   # what shows the blend map: material -> layer -> [(part, uv, faces)]
    looks: dict[tuple, np.ndarray] = {}        # layer images
    painted = set()

    def material(mi: int, color: list[float], metal: bool) -> int:
        key = (mi, tuple(color), metal)
        if key not in made:
            m = copy.deepcopy(mats[mi])
            pbr = m.setdefault("pbrMetallicRoughness", {})
            alpha = (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3]
            pbr["baseColorFactor"] = [*color, alpha]
            pbr["metallicFactor"] = 1.0 if metal else 0.0
            pbr.pop("baseColorTexture", None)   # the first layer's, tinted
            m.pop("occlusionTexture", None)     # the wear mask, which isn't shading
            m.setdefault("extras", {})[models.OWN_COLOR] = True     # so fix_metal_color leaves it alone
            made[key] = len(mats)
            mats.append(m)
        return made[key]

    def lay(p: dict, mi: int, color: list[float], metal: bool, faces, pattern=None) -> list[dict]:
        """The part in a layer's color, the triangles with a decal on them split off.
        pattern: where the blend map shows too, its (image, colors, uv, this layer)."""
        nonlocal bin_
        plain = {**p, "material": material(mi, color, metal)}
        path, at = decal_sheet_path(mats[mi]), (p.get("attributes") or {}).get("COLOR_0")
        if not path or at is None or p.get("mode", 4) != 4 or "indices" not in p:
            return [plain]
        if path not in sheets:
            sheets[path] = load_sheet(path)
        sheet = sheets[path]
        if sheet is None:
            return [plain]
        if faces is None:
            faces = models._accessor(doc, bin_, p["indices"]).reshape(-1, 3).astype(np.uint32)
        uv = decal_uv(models._accessor(doc, bin_, at))
        if path not in inked:       # (adding up a large sheet once per part took most of the time)
            inked[path] = _totals(sheet[..., 3] >= SEEN)
        hit = _share_of_box(inked[path], uv, faces) > 0
        if pattern and hit.any():
            look, colors, at, k = pattern
            hit[hit] = ~edge_matters_more(look, colors, at, sheet, uv, faces[hit], k)
        if not hit.any():
            return [plain]
        mark = dict(plain)
        marked.setdefault((mi, tuple(color), metal, path), []).append((mark, uv, faces[hit]))
        if hit.all():
            return [mark]
        bin_, mark["indices"] = _add_array(doc, bin_, faces[hit].reshape(-1), False, indices=True)
        bin_, plain["indices"] = _add_array(doc, bin_, faces[~hit].reshape(-1), False, indices=True)
        return [plain, mark]

    for mi, m in enumerate(list(mats)):
        if str((m.get("extras") or {}).get("shader") or "").lower() == "hairpbr":
            pbr = m.setdefault("pbrMetallicRoughness", {})
            alpha = (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3]
            pbr["baseColorFactor"] = [*hair_color(_semantic(m).get("public_params") or {}), alpha]
            painted.add(mi)

        glass = glass_color(m)
        if glass and min((m.setdefault("pbrMetallicRoughness", {}).get("baseColorFactor") or [1, 1, 1])[:3]) > 0.99:
            alpha = (m["pbrMetallicRoughness"].get("baseColorFactor") or [1, 1, 1, 1])[3]
            m["pbrMetallicRoughness"]["baseColorFactor"] = [*glass, alpha]
            painted.add(mi)

    for mesh in doc.get("meshes") or []:
        prims = []
        for p in mesh.get("primitives") or []:
            mi = p.get("material")
            if mi is not None and mi not in known:
                known[mi] = base_layers(mats[mi], load_means)
            layers = known.get(mi) or {}
            path = blend_map_path(mats[mi]) if layers else None
            if path and path not in masks:
                masks[path] = load_mask(path)
            mask = masks.get(path) if path else None
            if layers and not path:
                painted.add(mi)
                prims += lay(p, mi, *layers[min(layers)], None)
                continue
            if mask is None or p.get("mode", 4) != 4 or "indices" not in p:
                prims.append(p)     # not layered, or its blend map can't be read
                continue
            painted.add(mi)
            present = sorted(layers)
            uv = (p.get("attributes") or {}).get("TEXCOORD_0")
            faces = models._accessor(doc, bin_, p["indices"]).reshape(-1, 3).astype(np.uint32)
            if uv is None:
                which = np.full(len(faces), present[-1])
            else:
                tiling = _number(_semantic(mats[mi]).get("public_params") or {}, "BlendMapTiling", 1.0)
                which = layer_of_faces(mask, models._accessor(doc, bin_, uv), faces, present, tiling)
            several = np.zeros(len(faces), bool)
            if uv is not None and tiling == 1.0 and len({str(layers[k]) for k in present}) > 1:
                key = (path, tuple(present))
                if key not in looks:
                    looks[key] = layer_image(mask, present)
                    layered[key] = [_totals(looks[key] == k) for k in present]
                at = models._accessor(doc, bin_, uv)
                share = np.stack([_share_of_box(t, at, faces) for t in layered[key]])
                several = np.sort(share, axis=0)[:-1].sum(axis=0) > MIXED
            for k in np.unique(which):
                for patterned in (False, True):
                    sel = (which == k) & (several == patterned)
                    if not sel.any():
                        continue
                    part = dict(p)
                    if not sel.all():
                        bin_, part["indices"] = _add_array(doc, bin_, faces[sel].reshape(-1), False, indices=True)
                    shades = np.array([_srgb(layers[i][0]) if i in layers else (0, 0, 0) for i in range(4)], np.float32)
                    laid = lay(part, mi, *layers[int(k)], faces[sel], (looks[key], shades, at, int(k)) if patterned else None)
                    prims += laid
                    if patterned and not (len(laid) == 1 and _is_marked(marked, laid[0])):
                        f = models._accessor(doc, bin_, laid[0]["indices"]).reshape(-1, 3).astype(np.uint32)
                        mixed.setdefault(mi, {}).setdefault(int(k), []).append((laid[0], at, f))
        mesh["primitives"] = prims

    def width(parts) -> float:
        return max(_image_width(models._accessor(doc, bin_, part["attributes"]["POSITION"]), uv, f) for part, uv, f in parts)

    def pixels(meters: float) -> int:
        return max(64, round(meters / IMAGE_M))

    def dressed(mi: int, image: int, shine: int | None, color) -> int:
        """The material showing an image of its own colors, and one of what is metal in it."""
        m = copy.deepcopy(mats[mi])
        m["name"] = f"{m.get('name') or 'worn'}_{len(mats)}"        # its print color is looked up by name
        m.setdefault("extras", {})[SHOWN] = [round(float(v), 5) for v in color]
        m["extras"][models.TONE] = {"": m["extras"][SHOWN]}
        pbr = m["pbrMetallicRoughness"]
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, pbr["baseColorFactor"][3]]
        pbr["baseColorTexture"] = {"index": image}
        if shine is not None:
            pbr["metallicFactor"], pbr["metallicRoughnessTexture"] = 1.0, {"index": shine}
        mats.append(m)
        return len(mats) - 1

    # a print shows the patterns and decals it can, and the layer's color where they are too
    # fine for it: that is in the material, so that layers can share an image
    note = {PATTERN_TONE: "", PATTERN_TILING: "1"}
    saved: dict[str, int] = {}

    def texture(image, notes: dict | None = None) -> int:
        nonlocal bin_
        data = noted_png(_few_colors(image), notes)
        key = hashlib.md5(data).hexdigest()
        if key not in saved:
            bin_, saved[key] = _add_texture(doc, bin_, data)
        return saved[key]

    for mi, by_layer in mixed.items():
        layers = known[mi]
        look = looks[blend_map_path(mats[mi]), tuple(sorted(layers))]
        across = max(width(parts) for parts in by_layer.values())
        px = pixels(across)
        colors, metals = np.zeros((4, 3), np.float32), np.ones((4, 3), np.float32)
        for k, (color, metal) in layers.items():
            colors[k], metals[k, 2] = _srgb(color), float(metal)
        image, shine = _picture(colors[look], max(look.shape), px).quantize(64), None     # flat colors: a small file
        tones = {k: layers[k][0] for k in by_layer}
        if _patch_width(look) * across < GRAIN_M:
            by_layer = {min(by_layer): [part for parts in by_layer.values() for part in parts]}
            shown = np.concatenate([look[tuple((np.floor((uv[f].mean(axis=1) % 1.0) * look.shape[::-1]).astype(int)
                                                % look.shape[::-1]).T[::-1])] for _, uv, f in by_layer[min(by_layer)]])
            tones = {min(by_layer): np.mean([layers[int(k)][0] for k in shown], axis=0)}
        if len({metal for _, metal in layers.values()}) > 1:
            shine = texture(_picture(metals[look], max(look.shape), px))
        for k, parts in by_layer.items():
            t = texture(image, note)
            i = dressed(parts[0][0]["material"], t, shine, tones[k])
            for part, _, _ in parts:
                part["material"] = i
                part["attributes"] = {**part["attributes"], PATTERN_UV: part["attributes"]["TEXCOORD_0"]}

    shared, on_shared = _Shared(), []
    for (mi, color, metal, path), parts in marked.items():
        image, shine, uvs = _decal_images(sheets[path], list(color), metal, [(uv, f) for _, uv, f in parts],
                                            pixels(width(parts)))
        t = texture(image, note)
        if shine is not None:
            shine = texture(shine)
        i = dressed(parts[0][0]["material"], t, shine, color)
        for (part, _, faces), uv in zip(parts, uvs):
            at = shared.place(uv, np.unique(faces))
            on_shared.append((part, at))
            part["material"] = i
    placed = {}
    for k, uv in enumerate(shared.arrays):
        bin_, placed[k] = _add_array(doc, bin_, uv, False)
    for part, k in on_shared:
        part["attributes"] = {**part["attributes"], "TEXCOORD_0": placed[k], PATTERN_UV: placed[k]}
    return bin_, len(painted)


class _Shared:
    """Arrays that several parts of one mesh use for different points of it: each is as long
    as the whole mesh, however few points a part has."""

    def __init__(self):
        self.arrays: list[np.ndarray] = []
        self.taken: list[np.ndarray] = []

    def place(self, values: np.ndarray, used: np.ndarray) -> int:
        """The number of the array that now has these values at the used points."""
        for k, (a, taken) in enumerate(zip(self.arrays, self.taken)):
            if len(a) == len(values) and (not taken[used].any() or np.array_equal(a[used[taken[used]]], values[used[taken[used]]])):
                break
        else:
            k = len(self.arrays)
            self.arrays.append(np.zeros_like(values))
            self.taken.append(np.zeros(len(values), bool))
        self.arrays[k][used], self.taken[k][used] = values[used], True
        return k


def _few_colors(image):
    """The same image with a palette if it has no more colors than fit in one."""
    if image.mode != "RGB":
        return image
    small = image.quantize(256, method=0, dither=0) if image.getcolors(256) else None
    return small if small is not None and small.convert("RGB").tobytes() == image.tobytes() else image


def compact(doc: dict, bin_: bytes) -> bytes:
    """Leave out what nothing in a glTF document uses: the export's bones (an item is shown
    in the pose it was made in), arrays and images that were replaced. Returns the binary."""
    if _drawn_as_made(doc, bin_):
        doc.pop("skins", None)
        for n in doc.get("nodes") or []:
            n.pop("skin", None)
        for mesh in doc.get("meshes") or []:
            for p in mesh["primitives"]:
                p["attributes"] = {k: v for k, v in p["attributes"].items() if not k.startswith(("JOINTS_", "WEIGHTS_"))}
    if doc.get("animations") or any("sparse" in a for a in doc.get("accessors") or []):
        return bin_
    prims = [p for mesh in doc.get("meshes") or [] for p in mesh["primitives"]]
    if any(p.get("targets") or p.get("extensions") for p in prims) or len(doc.get("buffers") or []) > 1:
        return bin_
    used = sorted({a for p in prims for a in [*p["attributes"].values(), p.get("indices")] if a is not None}
                  | {s["inverseBindMatrices"] for s in doc.get("skins") or [] if "inverseBindMatrices" in s})
    arrays, images = doc.get("accessors") or [], doc.get("images") or []
    views, out, now = [], bytearray(), {}

    def add(data: bytes, **more) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data), **more})
        out.extend(data)
        return len(views) - 1
    indices = {p["indices"] for p in prims if p.get("indices") is not None}
    kept = []
    for a in used:
        acc = dict(arrays[a])
        if "bufferView" in acc and acc["type"] in ("SCALAR", "VEC2", "VEC3", "VEC4") and acc["componentType"] in (5121, 5123, 5125, 5126):
            data = models._accessor(doc, bin_, a)
            if a in indices and acc["componentType"] == 5125 and len(data) and data.max() < 65535:
                data, acc["componentType"] = data.astype(np.uint16), 5123
            if data.dtype.itemsize * data.shape[1] % 4 and a not in indices:
                return bin_         # (needs padding in every row: leave the file as it is)
            acc["bufferView"], more = add(data.tobytes(), target=34963 if a in indices else 34962), acc.pop("byteOffset", 0)
        elif "bufferView" in acc:
            return bin_
        now[a] = len(kept)
        kept.append(acc)
    shown = sorted({t["source"] for t in doc.get("textures") or [] if "source" in t})
    if any("source" not in t for t in doc.get("textures") or []) or any("bufferView" not in images[i] for i in shown):
        return bin_
    for i in shown:
        v = doc["bufferViews"][images[i]["bufferView"]]
        start = v.get("byteOffset", 0)
        images[i] = {**images[i], "bufferView": add(bin_[start:start + v["byteLength"]])}
    for t in doc.get("textures") or []:
        t["source"] = shown.index(t["source"])
    if images:
        doc["images"] = [images[i] for i in shown]
    for p in prims:
        p["attributes"] = {k: now[a] for k, a in p["attributes"].items()}
        if p.get("indices") is not None:
            p["indices"] = now[p["indices"]]
    for s in doc.get("skins") or []:
        if "inverseBindMatrices" in s:
            s["inverseBindMatrices"] = now[s["inverseBindMatrices"]]
    doc["accessors"], doc["bufferViews"] = kept, views
    doc["buffers"] = [{**doc["buffers"][0], "byteLength": len(out)}]
    return bytes(out)


def _drawn_as_made(doc: dict, bin_: bytes) -> bool:
    """Whether every mesh with bones looks the same without them."""
    nodes, skins = doc.get("nodes") or [], doc.get("skins") or []
    if not skins:
        return False
    from .rig import _local
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children") or []}
    world: dict[int, np.ndarray] = {}

    def place(i: int) -> np.ndarray:
        if i not in world:
            world[i] = (place(parent[i]) if i in parent else np.eye(4)) @ _local(nodes[i])
        return world[i]
    for i, n in enumerate(nodes):
        if "skin" not in n:
            continue
        s = skins[n["skin"]]
        a = doc["accessors"][s["inverseBindMatrices"]] if "inverseBindMatrices" in s else None
        if a is None or a["type"] != "MAT4" or a["componentType"] != 5126:
            return False
        v = doc["bufferViews"][a["bufferView"]]
        inv = np.frombuffer(bin_, np.float32, 16 * a["count"], v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 4, 4)
        for joint, back in zip(s["joints"], inv):
            if np.abs(place(joint) @ back.T - place(i)).max() > 1e-4:
                return False
    return True


def _is_marked(marked: dict, part: dict) -> bool:
    return any(part is q for parts in marked.values() for q, _, _ in parts)


def noted_png(image, note: dict | None = None) -> bytes:
    """A PIL image as PNG with notes for the painted print (see paints.PATTERN_TONE)."""
    import io

    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    for k, v in (note or {}).items():
        info.add_text(k, v)
    buf = io.BytesIO()
    image.save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def _texture_file(install: Install, settings: dict, path: str, end: str = ".png") -> Path:
    """A game texture as PNG (decoded once per game build)."""
    rel = path.replace("\\", "/").removeprefix("Data/")
    rel = rel.rsplit(".", 1)[0] + ".dds"
    png = models.models_dir(install) / "masks" / (models._safe(rel[-110:]) + end)
    if not png.is_file():
        png.parent.mkdir(parents=True, exist_ok=True)
        tmp = png.with_name(png.stem + ".part.png")
        tools.run(settings, "decode_stencil", install, input="Data\\" + rel.replace("/", "\\"), out=str(tmp))
        tmp.replace(png)
    return png


def _texture(install: Install, settings: dict, path: str) -> np.ndarray:
    """A game texture as an H x W x 3 array in 0..1."""
    from PIL import Image
    return np.asarray(Image.open(_texture_file(install, settings, path)).convert("RGB"), np.float32) / 255.0


def layer_files(install: Install, path: str, submaterial: str) -> list[str]:
    """The textures whose average colors a layer needs, if its material file is there."""
    src = models._find_case_insensitive(models.models_dir(install) / "masks" / "layers",
                                        "Data/" + path.replace("\\", "/").removeprefix("Data/")) if path else None
    slots = layer_textures(src.read_text(encoding="utf-8", errors="replace"), submaterial) if src else {}
    return [slots[s] for s in ("TexSlot1", "TexSlot6") if slots.get(s)]


def textures_of(glb: Path, install: Install) -> set[tuple[str, str]]:
    """What paint_worn() will ask _texture_file() for: {(game path, end of the file name)}."""
    out = set()
    for m in models._read_glb(glb)[0].get("materials") or []:
        if str((m.get("extras") or {}).get("shader") or "").lower() != "layerblend_v2":
            continue
        out |= {(p, end) for p, end in ((blend_map_path(m), ".png"), (decal_sheet_path(m), ".decals.png")) if p}
        for la in _semantic(m).get("layer_manifest") or []:
            if la.get("name") in LAYERS:
                out |= {(p, ".png") for p in layer_files(install, la.get("path") or "", la.get("submaterial_name") or "")}
    return out


def _sheet_loader(install: Install, settings: dict, log):
    """Decal sheets with their opacity, H x W x 4 in 0..1."""
    from PIL import Image

    def load(path: str):
        try:
            return np.asarray(Image.open(_texture_file(install, settings, path, ".decals.png")).convert("RGBA"), np.float32) / 255.0
        except (tools.ToolError, OSError, ValueError) as e:
            log(f"  no decals {path.rsplit('/', 1)[-1]}: {str(e)[-150:]}")
            return None
    return load


def _mask_loader(install: Install, settings: dict, log):
    def load(path: str):
        try:
            return _texture(install, settings, path)
        except (tools.ToolError, OSError, ValueError) as e:
            log(f"  no blend map {path.rsplit('/', 1)[-1]}: {str(e)[-150:]}")
            return None
    return load


def layer_textures(xml: str, submaterial: str = "") -> dict[str, str]:
    """{slot: texture path} of a layer's material file (of one material in it, if named)."""
    root = ET.fromstring(xml)
    pick = root
    if root.find("Textures") is None or submaterial:
        subs = [m for m in root.iter("Material") if m.find("Textures") is not None]
        named = [m for m in subs if (m.get("Name") or "").lower() == (submaterial or "").lower()]
        pick = (named or subs or [root])[0]
    return {t.get("Map"): t.get("File") for t in pick.findall("Textures/Texture")
            if t.get("Map") and t.get("File") and not t.get("File").startswith("$")}


def _means_loader(install: Install, settings: dict, log):
    """Average texture colors per layer material, kept in a file per game build."""
    folder = models.models_dir(install) / "masks"
    cache = folder / "layer_means.json"
    try:
        known = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}

    def load(layer: dict) -> dict:
        path, sub = (layer.get("path") or "").replace("\\", "/").removeprefix("Data/"), layer.get("submaterial_name") or ""
        if not path:
            return {}
        key = f"{path}|{sub}".lower()
        if key in known:
            return known[key]
        out = {}
        try:
            root = folder / "layers"
            src = models._find_case_insensitive(root, "Data/" + path) if root.is_dir() else None
            if src is None:
                # all of them at once: there are a few hundred small files
                tools.run(settings, "extract_xml", install, out=str(root), regex=r"(?i)materials.layers.*\.mtl$")
                src = models._find_case_insensitive(root, "Data/" + path)
            if src is not None:
                slots = layer_textures(src.read_text(encoding="utf-8", errors="replace"), sub)
                for slot in ("TexSlot1", "TexSlot6"):
                    if slots.get(slot):
                        a = _texture(install, settings, slots[slot])
                        lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
                        out[slot] = [round(float(v), 5) for v in lin.reshape(-1, 3).mean(axis=0)]
        except (tools.ToolError, OSError, ValueError, ET.ParseError) as e:
            log(f"  no texture color for {path.rsplit('/', 1)[-1]}: {str(e)[-150:]}")
            known[key] = out
            return out          # not saved: tried again next time
        known[key] = out
        try:
            folder.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(known), encoding="utf-8")
        except OSError:
            pass
        return out
    return load


def is_current(glb: Path) -> bool:
    """Whether a worn item's model has the colors this version gives it."""
    try:
        with open(glb, "rb") as f:
            f.seek(12)
            doc = json.loads(f.read(int.from_bytes(f.read(8)[:4], "little")))
        return ((doc.get("asset") or {}).get("extras") or {}).get("worn_colors") == VERSION
    except (OSError, ValueError):
        return True         # not readable now: left as it is


def paint_worn(glb: Path, install: Install, settings: dict, log=print) -> int:
    """Color an armor, clothing or hair export in place. Returns the materials painted."""
    try:
        doc, bin_, version = models._read_glb(glb)
        bin_, n = paint_doc(doc, bin_, _mask_loader(install, settings, log),
                            _means_loader(install, settings, log), _sheet_loader(install, settings, log))
        _mark(doc)
        models._write_glb(glb, doc, compact(doc, bin_), version)
        return n
    except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
        log(f"  layer colors skipped: {e}")   # the export's own colors still show the item
        try:
            models._edit_glb_json(glb, _mark)       # and it isn't tried again on every load
        except (OSError, ValueError):
            pass
        return 0


def _mark(doc: dict) -> bool:
    doc.setdefault("asset", {}).setdefault("extras", {})["worn_colors"] = VERSION
    return True
