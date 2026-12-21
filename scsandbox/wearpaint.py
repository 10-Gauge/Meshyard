"""Colors of armor, clothing and hair, worked out from the materials in their export.

Wearables use the game's layer blend shader: four base layers (metal, leather, denim...),
each with its own tint, placed by a blend map. The export paints the whole part in its
first layer's color, so a jacket came out as white as its untinted zipper metal. Here
every triangle takes the color of the layer the blend map puts on it.
"""

from __future__ import annotations

import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import models, tools
from .installs import Install

METAL_SPEC = 0.2    # a specular color this bright is metal: the color you see
# The blend map's red, green and blue place layers 1 to 3 and what they leave is layer 4.
# Materials that lack a layer show it: their map leaves that layer's channel empty (the
# Geist armor has no layer 1 and no red). A material with no map is all layer 1.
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


def layer_color(layer: dict, palette: dict | None, means: dict | None = None) -> tuple[list[float], bool]:
    """(linear color, whether it's bare metal) of one layer: its material's diffuse times
    its tint and its palette entry, or its specular color where that is metal (the tint
    doesn't touch that one, a palette entry replaces it). means: the average colors of the
    layer material's own textures by slot, 1 the diffuse and 6 the specular."""
    means = means or {}
    snap = layer.get("layer_snapshot") or {}
    diffuse = _floats(snap.get("diffuse"), 3) or [1.0, 1.0, 1.0]
    spec = _floats(snap.get("specular"), 3) or [0.04, 0.04, 0.04]
    tint = _floats(layer.get("tint_color"), 3) or [1.0, 1.0, 1.0]
    color = [d * t * m for d, t, m in zip(diffuse, tint, means.get("TexSlot1") or (1.0, 1.0, 1.0))]
    spec = [v * m for v, m in zip(spec, means.get("TexSlot6") or (1.0, 1.0, 1.0))]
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


def paint_doc(doc: dict, bin_: bytes, load_mask, load_means=lambda layer: None) -> tuple[bytes, int]:
    """Give the layer blend and hair materials of a glTF document their colors, splitting
    parts whose triangles are of different layers. load_mask(game path) returns the blend
    map as an H x W x 3 array or None, load_means(layer) the average colors of its textures.
    Returns (binary, materials painted)."""
    from .paints import _add_array
    mats = doc.get("materials") or []
    made: dict[tuple, int] = {}
    known: dict[int, dict] = {}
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
            m.pop("occlusionTexture", None)     # the wear mask, which isn't shading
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
            if mi is not None and mi not in known:
                known[mi] = base_layers(mats[mi], load_means)
            layers = known.get(mi) or {}
            path = blend_map_path(mats[mi]) if layers else None
            if path and path not in masks:
                masks[path] = load_mask(path)
            mask = masks.get(path) if path else None
            if layers and not path:
                painted.add(mi)
                prims.append({**p, "material": material(mi, *layers[min(layers)])})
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
            for k in np.unique(which):
                part = {**p, "material": material(mi, *layers[int(k)])}
                sel = which == k
                if not sel.all():
                    bin_, part["indices"] = _add_array(doc, bin_, faces[sel].reshape(-1), False, indices=True)
                prims.append(part)
        mesh["primitives"] = prims
    return bin_, len(painted)


def _texture(install: Install, settings: dict, path: str) -> np.ndarray:
    """A game texture as an H x W x 3 array in 0..1 (decoded once per game build)."""
    from PIL import Image
    rel = path.replace("\\", "/").removeprefix("Data/")
    rel = rel.rsplit(".", 1)[0] + ".dds"
    png = models.models_dir(install) / "masks" / (models._safe(rel[-110:]) + ".png")
    if not png.is_file():
        png.parent.mkdir(parents=True, exist_ok=True)
        tmp = png.with_name(png.stem + ".part.png")
        tools.run(settings, "decode_stencil", install, input="Data\\" + rel.replace("/", "\\"), out=str(tmp))
        tmp.replace(png)
    return np.asarray(Image.open(png).convert("RGB"), np.float32) / 255.0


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


def paint_worn(glb: Path, install: Install, settings: dict, log=print) -> int:
    """Color an armor, clothing or hair export in place. Returns the materials painted."""
    try:
        doc, bin_, version = models._read_glb(glb)
        bin_, n = paint_doc(doc, bin_, _mask_loader(install, settings, log),
                            _means_loader(install, settings, log))
        if n:
            models._write_glb(glb, doc, bin_, version)
        return n
    except (OSError, KeyError, IndexError, TypeError, ValueError) as e:
        log(f"  layer colors skipped: {e}")   # the export's own colors still show the item
        return 0
