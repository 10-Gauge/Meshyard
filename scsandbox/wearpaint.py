"""Colors of armor, clothing and hair, worked out from the materials in their export.

Wearables use the game's layer blend shader: four base layers (metal, leather, denim...),
each with its own tint, placed by a blend map. The export paints the whole part in its
first layer's color, so a jacket came out as white as its untinted zipper metal. Here
every triangle takes the color of the layer the blend map puts on it.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from . import models, tools
from .installs import Install

METAL_SPEC = 0.2    # a specular color this bright is metal: the color you see
# The blend map's red, green and blue place layers 1 to 3 and what they leave is layer 4.
# (The pants of the Frontier line have an empty red channel and gold as layer 1, and the
# zipper of a bomber jacket is red with metal as layer 1.)
LAYERS = ("BaseLayer1", "BaseLayer2", "BaseLayer3", "BaseLayer4")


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
    """0: the palette tints diffuse and specular, 1: diffuse only, 2: specular only."""
    for p in (layer.get("resolved_material") or {}).get("authored_public_params") or []:
        if p.get("name") == "TintMode":
            return int(_number({"v": p.get("value")}, "v", 0))
    return 0


def layer_color(layer: dict, palette: dict | None) -> tuple[list[float], bool]:
    """(linear color, whether it's bare metal) of one layer: its material's diffuse times
    its tint and its palette entry, or its specular color where that is metal."""
    snap = layer.get("layer_snapshot") or {}
    diffuse = _floats(snap.get("diffuse"), 3) or [1.0, 1.0, 1.0]
    spec = _floats(snap.get("specular"), 3) or [0.04, 0.04, 0.04]
    tint = _floats(layer.get("tint_color"), 3) or [1.0, 1.0, 1.0]
    color = [d * t for d, t in zip(diffuse, tint)]
    if palette and layer.get("palette_tint"):
        mode = _tint_mode(layer)
        entry = _floats(palette.get("resolved_color"), 3)
        if entry and mode != 2:
            color = [c * e for c, e in zip(color, entry)]
        entry_spec = _floats((palette.get("resolved_finish") or {}).get("specular"), 3)
        if entry_spec and mode != 1:
            spec = entry_spec
    metal = max(spec) >= METAL_SPEC
    return [min(max(c, 0.0), 1.0) for c in (spec if metal else color)], metal


def _semantic(mat: dict) -> dict:
    return (mat.get("extras") or {}).get("semantic") or {}


def base_layers(mat: dict) -> dict[int, tuple[list[float], bool]]:
    """{0..3: (color, metal)} for the base layers a layer blend material has."""
    if str((mat.get("extras") or {}).get("shader") or "").lower() != "layerblend_v2":
        return {}
    sem = _semantic(mat)
    palettes = {p.get("index"): p for p in (sem.get("palette") or {}).get("layers") or []}
    return {LAYERS.index(la["name"]): layer_color(la, palettes.get(la.get("index")))
            for la in sem.get("layer_manifest") or [] if la.get("name") in LAYERS}


def blend_map_path(mat: dict) -> str | None:
    for t in _semantic(mat).get("texture_slots") or []:
        if t.get("role") == "blend_mask" and t.get("path") and not t.get("is_virtual"):
            return t["path"]
    return None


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


def paint_doc(doc: dict, bin_: bytes, load_mask) -> tuple[bytes, int]:
    """Give the layer blend and hair materials of a glTF document their colors, splitting
    parts whose triangles are of different layers. load_mask(game path) returns the blend
    map as an H x W x 3 array or None. Returns (binary, materials painted)."""
    from .paints import _add_array
    mats = doc.get("materials") or []
    made: dict[tuple, int] = {}
    masks: dict[str, np.ndarray | None] = {}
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
            made[key] = len(mats)
            mats.append(m)
        return made[key]

    for mi, m in enumerate(list(mats)):
        if str((m.get("extras") or {}).get("shader") or "").lower() == "hairpbr":
            pbr = m.setdefault("pbrMetallicRoughness", {})
            alpha = (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3]
            pbr["baseColorFactor"] = [*hair_color(_semantic(m).get("public_params") or {}), alpha]
            painted.add(mi)

    for mesh in doc.get("meshes") or []:
        prims = []
        for p in mesh.get("primitives") or []:
            mi = p.get("material")
            layers = base_layers(mats[mi]) if mi is not None else {}
            path = blend_map_path(mats[mi]) if layers else None
            if path and path not in masks:
                masks[path] = load_mask(path)
            mask = masks.get(path) if path else None
            if mask is None or p.get("mode", 4) != 4 or "indices" not in p:
                prims.append(p)     # no blend map to go by: the export's own color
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
            for k in np.unique(which):
                part = {**p, "material": material(mi, *layers[int(k)])}
                sel = which == k
                if not sel.all():
                    bin_, part["indices"] = _add_array(doc, bin_, faces[sel].reshape(-1), False, indices=True)
                prims.append(part)
        mesh["primitives"] = prims
    return bin_, len(painted)


def _mask_loader(install: Install, settings: dict, log):
    from PIL import Image
    folder = models.models_dir(install) / "masks"

    def load(path: str):
        rel = path.replace("\\", "/").removeprefix("Data/")
        rel = str(Path(rel).with_suffix(".dds")).replace("\\", "/")
        png = folder / (models._safe(rel.replace("/", "_")[-110:]) + ".png")
        try:
            if not png.is_file():
                folder.mkdir(parents=True, exist_ok=True)
                tmp = png.with_name(png.stem + ".part.png")
                tools.run(settings, "decode_stencil", install, input="Data\\" + rel.replace("/", "\\"), out=str(tmp))
                tmp.replace(png)
            return np.asarray(Image.open(png).convert("RGB"), np.float32) / 255.0
        except (tools.ToolError, OSError, ValueError) as e:
            log(f"  no blend map {Path(rel).name}: {str(e)[-150:]}")
            return None
    return load


def paint_worn(glb: Path, install: Install, settings: dict, log=print) -> int:
    """Color an armor, clothing or hair export in place. Returns the materials painted."""
    try:
        doc, bin_, version = models._read_glb(glb)
        bin_, n = paint_doc(doc, bin_, _mask_loader(install, settings, log))
        if n:
            models._write_glb(glb, doc, bin_, version)
        return n
    except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
        log(f"  layer colors skipped: {e}")   # the export's own colors still show the item
        return 0
