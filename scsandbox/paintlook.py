"""How the game itself lights a painted surface, for the 3D view.

The game keeps three things apart that a print has to put into one color: the color of the
paint, the color and strength of what it reflects (its shine), and how smooth it is. Each
comes from the panel's main layer, and the paint's palette takes the place of the layer's own
values or scales them. paints.py works out the one color a part shows, which prints need; here
the three are written into the model as they are, so the viewer's lights do the mixing and a
black paint under a copper shine looks like copper where light falls on it and dark where none
does.
"""

from __future__ import annotations

from pathlib import Path

from . import wearpaint

CHANNELS = ("primary", "secondary", "tertiary")
# the surface kinds made of layers
LAYERED = ("HardSurface", "LayerBlend_V2")
# what a layer's TintMode lets a palette change: 0 color and shine, 1 color only, 2 shine only
TINT_COLOR, TINT_SHINE = 1, 2
# ShadingModel values with a clear coat on top
COATED = (1, 3)
# the smoothness of a layer whose map isn't at hand
USUAL_SMOOTH = 0.75
# the shine glTF gives a plain surface: its specular color is a multiple of this
PLAIN_SHINE = 0.04
# the game never makes a surface smoother than this
SMOOTHEST = 251 / 255
SHOWN = wearpaint.SHOWN
# a stencil is drawn no bigger than this: at full size a big ship would run out of memory
STENCIL_PX = 2048
# how light a black paint under a pure, faint shine shows, and how many times its shine at most
# that takes (by eye, against pictures of the Prowler Luminary)
PURE_LIGHT, PURE_MOST = 0.05, 4.0
SHINE_PAINT = "shine_paint"     # extras: its color is part of its shine, so a sheen turns both
LOOK = "game_look"      # extras: the material is lit as in the game


def _rgb(v) -> list[float] | None:
    try:
        rgb = [float(x) for x in (v.split(",") if isinstance(v, str) else v)][:3]
    except (TypeError, ValueError, AttributeError):
        return None
    return rgb if len(rgb) == 3 else None


def _attrs(o: dict | None) -> dict:
    return {a.get("name"): a.get("value") for a in (o or {}).get("authored_attributes") or []}


def _number(v, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def flags(sm: dict) -> set[str]:
    """The shader features a submaterial turns on."""
    return {f for f in str(_attrs(sm).get("StringGenMask") or "").upper().split("%") if f}


def main_layer(sm: dict | None) -> dict | None:
    """The layer a layered surface shows where it isn't worn."""
    layers = (sm or {}).get("layer_manifest") or []
    return next((x for x in layers if "wear" not in str(x.get("name") or "").lower()), None)


def tint_mode(sm: dict | None) -> int:
    """What a palette changes on a submaterial's main layer (see TINT_COLOR)."""
    layer = main_layer(sm) if (sm or {}).get("shader_family") in LAYERED else None
    params = {p.get("name"): p.get("value")
              for p in ((layer or {}).get("resolved_material") or {}).get("authored_public_params") or []}
    return round(_number(params.get("TintMode"), 0))


def layer_files(root: Path | None) -> dict[str, dict]:
    """{layer file: its notes} from a paint package's material files, which say where a
    layer's pictures are; the model file itself doesn't."""
    import json
    out: dict[str, dict] = {}
    for f in sorted(root.glob("Data/**/*.materials.json")) if root else []:
        try:
            subs = json.loads(f.read_text(encoding="utf-8")).get("submaterials") or []
        except (OSError, ValueError, AttributeError):
            continue
        for layer in (x for s in subs for x in s.get("layer_manifest") or []):
            out.setdefault(_file(layer), layer)
    return out


def _file(layer: dict) -> str:
    """A layer's material file, spelled one way."""
    path = str(layer.get("source_material_path") or layer.get("path") or "").replace("\\", "/").lower()
    return path.removeprefix("data/")


def surface(sm: dict | None, pal: dict | None) -> dict | None:
    """{"color", "shine" (linear rgb), "smooth" (0-1), "coat", "channel", "file", "tiling"} of a layered
    submaterial in a palette (linear, as paints.palette_lin reads it); None for other kinds."""
    layer = main_layer(sm)
    if not layer or (sm or {}).get("shader_family") not in LAYERED:
        return None
    attrs, own = _attrs(layer), layer.get("layer_snapshot") or {}
    params = {p.get("name"): p.get("value")
              for p in (layer.get("resolved_material") or {}).get("authored_public_params") or []}
    color, shine = _rgb(own.get("diffuse")), _rgb(own.get("specular"))
    if color is None or shine is None:
        return None
    tint = _rgb(layer.get("tint_color")) or _rgb(attrs.get("TintColor")) or [1.0] * 3
    color = [c * t for c, t in zip(color, tint)]
    gloss = _number(layer.get("gloss_mult", attrs.get("GlossMult")), 1.0) * min(1.0, _number(own.get("shininess"), 255.0) / 255.0)
    k = int(_number(layer.get("palette_tint", attrs.get("PaletteTint")), 0))
    ch = CHANNELS[k - 1] if 1 <= k <= 3 else None
    if ch and pal:
        mode = tint_mode(sm)
        if mode != TINT_SHINE:
            color = [c * p for c, p in zip(color, pal[ch])]
        if mode != TINT_COLOR and (pal.get("spec") or {}).get(ch):
            shine = list(pal["spec"][ch])
        gloss *= (pal.get("gloss") or {}).get(ch, 1.0)
    return {"color": color, "shine": shine, "smooth": max(0.0, gloss), "file": _file(layer),
            "tiling": _number(layer.get("uv_tiling", attrs.get("UVTiling")), 1.0) * _number(params.get("LayerTiling"), 1.0),
            "coat": round(_number(params.get("ShadingModel"), 0)) in COATED, "channel": ch}


def seen_shine(color: list[float], shine: list[float], tint: list[float] | None = None) -> list[float]:
    """The color of a paint that is black, or nearly, under a faint shine of a pure color.
    Such a paint is its shine: under the many lights of the game's hangars the Luminary's
    trim is orange red from every side. The viewer's studio only has a few, and left it
    black wherever none of them was mirrored, so part of the shine counts as color. A dark
    gray one keeps its gray (the brown Best in Show paints). tint: the paint's own color,
    where a picture darkens it."""
    light = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]  # noqa: E731
    top = max(shine)
    if top <= 0.0 or light(shine) <= 0.0:
        return color
    step = lambda v, lo, hi: max(0.0, min(1.0, (v - lo) / (hi - lo)))  # noqa: E731
    pure = step((top - min(shine)) / top, 0.8, 0.9)
    dark = 1.0 - step(light(color), 0.02, 0.04)
    missing = max(0.0, PURE_LIGHT - light(color)) / light(shine)
    faint = 1.0 - step(top, 0.1, 0.15)           # a strong one shows by itself
    own = tint or color
    gray = step(max(own), 0.003, 0.005) * (1.0 - step(1.0 - min(own) / max(max(own), 1e-9), 0.6, 0.8))
    k = pure * dark * faint * (1.0 - gray) * min(PURE_MOST, missing)
    return [c + k * s for c, s in zip(color, shine)]


def stencil_colors(sm: dict, pal: dict) -> list[list[float]]:
    """What a stencil paints in its red, green and blue areas: colors of its own, the
    palette's three paints (StencilTintOverride 1) or its three decal colors (2)."""
    p = sm.get("public_params") or {}
    first = _rgb(p.get("StencilDiffuseColor")) or [1.0] * 3
    own = [first, *(_rgb(p.get(f"StencilDiffuseColor{k}")) or first for k in (2, 3))]
    mode = round(_number(p.get("StencilTintOverride"), 0))
    decal = pal.get("decal") or []
    if mode >= 2 and len(decal) == 3 and any(min(c) < 1.0 for c in decal):   # three whites: nobody set them
        return [list(c) for c in decal]
    return [list(pal[ch]) for ch in CHANNELS] if mode >= 1 else own


def cut(a):
    """A stencil as the game's shader reads it: each channel is all there from half up and
    not at all below. Many are drawn as soft slopes around that line (the Prowler Ocellus'
    stripes), which as they are would wash a pattern out to a haze. Small ones are
    enlarged first, so that the edges come out smooth."""
    import numpy as np
    from PIL import Image
    h, w = a.shape[:2]
    scale = max(1, min(4, 2048 // max(h, w)))
    out = np.empty((h * scale, w * scale, a.shape[2]))
    for c in range(a.shape[2]):
        ch = Image.fromarray(a[..., c].astype(np.float32)).resize((w * scale, h * scale), Image.BICUBIC)
        out[..., c] = np.clip((np.asarray(ch, float) - 0.46) / 0.04, 0, 1)
    return out


def stencil_areas(a):
    """How much of each spot a stencil's red, green and blue areas take (h x w x 3): where
    they overlap, red covers green and green covers blue."""
    import numpy as np
    on = cut(a[..., :3])
    red, green, blue = (on[..., c] for c in range(3))
    return np.stack([red, green * (1 - red), blue * (1 - red) * (1 - green)], axis=2)


def stencil_pictures(a, look: dict, sm: dict, pal: dict):
    """(color, shine, roughness) pictures, linear, of a surface under a stencil (an
    rgb array). Only a sticker brings a shine and smoothness of its own; other stencils are
    paint under the panel's finish, so those two are None."""
    import numpy as np
    p = sm.get("public_params") or {}
    cover = stencil_areas(a) * max(0.0, min(1.0, _number(p.get("StencilOpacity"), 1.0)))
    bare = 1.0 - cover.sum(axis=2, keepdims=True)
    color = bare * np.asarray(look["color"]) + cover @ np.asarray(stencil_colors(sm, pal))
    if "STENCIL_AS_STICKER" not in flags(sm):
        return color, None, None
    first = _rgb(p.get("StencilSpecularColor")) or [PLAIN_SHINE] * 3
    shines = [first, *(_rgb(p.get(f"StencilSpecularColor{k}")) or first for k in (2, 3))]
    shine = bare * np.asarray(look["shine"]) + cover @ np.asarray(shines)
    gloss = _number(p.get("StencilGlossiness"), -1.0)
    rough = None if gloss < 0 else 1.0 - (bare[..., 0] * look["smooth"] + (1 - bare[..., 0]) * min(gloss, SMOOTHEST))
    return color, shine, rough


def plain(sm: dict | None) -> dict | None:
    """The shine and smoothness of a part in the game's older, unlayered shader."""
    at = _attrs(sm)
    shine = _rgb(at.get("Specular"))
    if (sm or {}).get("shader_family") != "Illum" or shine is None or flags(sm) & {"DECAL", "BLENDLAYER"}:
        return None
    return {"shine": shine, "smooth": min(1.0, _number(at.get("Shininess"), 255.0) / 255.0)}


def _linear(png: Path, data: bool = False):
    """A picture as linear rgb (0-1); data ones are stored that way already."""
    import numpy as np
    from PIL import Image
    with Image.open(png) as img:
        a = np.asarray(img.convert("RGB"), float) / 255.0
    return a if data else np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _png(a, data: bool = False) -> bytes:
    import io

    import numpy as np
    from PIL import Image
    a = np.clip(a, 0.0, 1.0)
    if not data:
        a = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    buf = io.BytesIO()
    Image.fromarray((a * 255).round().astype("uint8"), "RGB").save(buf, "PNG")
    return buf.getvalue()


class Painter:
    """Writes game looks into a glTF document: add() a surface for each material, then take
    the binary. Pictures several panels share are stored once."""

    def __init__(self, doc: dict, bin_: bytes, root: Path | None, add_texture):
        self.doc, self.bin, self.root, self._add = doc, bin_, root, add_texture
        self.files = layer_files(root)
        self._seen: dict = {}
        self._mapped = self._with_uvs()

    def _with_uvs(self) -> dict[int, set[int]]:
        """{material: the uv sets every part of it has}"""
        out: dict[int, set[int]] = {}
        for mesh in self.doc.get("meshes", []):
            for p in mesh.get("primitives", []):
                have = {k for k in (0, 1) if f"TEXCOORD_{k}" in (p.get("attributes") or {})}
                mi = p.get("material")
                out[mi] = out.get(mi, have) & have
        return out

    def _texture(self, key, png) -> int:
        if key not in self._seen:
            self.bin, self._seen[key] = self._add(self.doc, self.bin, png())
        return self._seen[key]

    def _picture(self, rel: str | None) -> Path | None:
        f = self.root / rel if rel and self.root else None
        return f if f and f.is_file() else None

    def _ref(self, index: int, tiling: float, uv: int = 0) -> dict:
        ref: dict = {"index": index, "texCoord": uv}
        if abs(tiling - 1.0) > 1e-4:
            ref["extensions"] = {"KHR_texture_transform": {"scale": [tiling, tiling]}}
            self._use("KHR_texture_transform")
        return ref

    def _use(self, name: str) -> None:
        used = self.doc.setdefault("extensionsUsed", [])
        if name not in used:
            used.append(name)

    def add(self, mi: int, sm: dict | None, pal: dict | None) -> bool:
        """Give a material the look its submaterial has in a palette. False when it isn't a
        kind this knows: it keeps what it has."""
        m = self.doc["materials"][mi]
        if m.get("alphaMode", "OPAQUE") == "BLEND":
            return False
        look = surface(sm, pal)
        if look is None:
            return self._plain(mi, sm)
        bases = [x for x in sm["layer_manifest"] if "wear" not in str(x.get("name") or "").lower()]
        if sm.get("shader_family") == "LayerBlend_V2" and len(bases) > 1:
            return False
        layer = self.files.get(look["file"]) or {}
        slots = {t.get("slot"): t.get("export_path") for t in layer.get("texture_slots") or []}
        on = flags(sm)
        spec_maps = sm["shader_family"] != "HardSurface" or "USE_SPECULAR_MAPS" in on
        color, shine = self._picture(slots.get("TexSlot1")), self._picture(slots.get("TexSlot6")) if spec_maps else None
        rough = self._picture(layer.get("roughness_export_path"))
        # the layer's own picture can darken it a lot, so what counts is the two together
        seen = self._toned(look["color"], color)
        lit = seen_shine(seen, self._toned(look["shine"], shine),
                         pal[look["channel"]] if pal and look["channel"] else look["color"])
        by_shine = lit != seen
        if by_shine:
            tone = self._toned([1.0] * 3, color)
            lit = [v / max(t, 1e-3) for v, t in zip(lit, tone)]
            look["color"] = [v / max(1.0, *lit) for v in lit]
        uvs = self._mapped.get(mi, set())
        pbr = m.setdefault("pbrMetallicRoughness", {})
        alpha = (pbr.get("baseColorFactor") or [1.0] * 4)[3]
        worn = SHOWN in (m.get("extras") or {}) and "baseColorTexture" in pbr    # its picture has the wear in it
        pic = None if worn else self._stencil(sm, look, pal, color, shine, rough, uvs)
        for k in ("metallicRoughnessTexture",) if worn else ("baseColorTexture", "metallicRoughnessTexture"):
            pbr.pop(k, None)
        exts = m.setdefault("extensions", {})
        exts.pop("KHR_materials_iridescence", None)
        spec: dict = {}
        pbr["metallicFactor"] = 0.0
        if pic:
            pbr["baseColorFactor"], pbr["baseColorTexture"] = [1.0, 1.0, 1.0, alpha], pic["color"]
            if "shine" in pic:
                spec = {"specularColorFactor": [1 / PLAIN_SHINE] * 3, "specularColorTexture": pic["shine"]}
            else:
                spec = {"specularColorFactor": [c / PLAIN_SHINE for c in self._toned(look["shine"], shine)]}
            pbr["roughnessFactor"] = 1.0 - self._smooth(look, rough)
            if "rough" in pic:
                pbr["metallicRoughnessTexture"], pbr["roughnessFactor"] = pic["rough"], 1.0
        else:
            tiled = 0 in uvs
            flat = look["color"] if tiled and color else self._toned(look["color"], color)
            if not worn:
                pbr["baseColorFactor"] = [*(min(1.0, c) for c in flat), alpha]
            if tiled and color and not worn:
                pbr["baseColorTexture"] = self._ref(self._texture(color, color.read_bytes), look["tiling"])
            spec = {"specularColorFactor": [c / PLAIN_SHINE for c in (look["shine"] if tiled else self._toned(look["shine"], shine))]}
            if tiled and shine:
                spec["specularColorTexture"] = self._ref(self._texture(shine, shine.read_bytes), look["tiling"])
            pbr["roughnessFactor"] = 1.0 - self._smooth(look, rough)
            if tiled and rough:
                ti = self._texture((rough, round(look["smooth"], 3)), lambda: self._roughness(rough, look["smooth"]))
                pbr["metallicRoughnessTexture"], pbr["roughnessFactor"] = self._ref(ti, look["tiling"]), 1.0
        exts["KHR_materials_specular"] = spec
        self._use("KHR_materials_specular")
        if look["coat"]:
            exts["KHR_materials_clearcoat"] = {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.05}
            self._use("KHR_materials_clearcoat")
        ex = m.setdefault("extras", {})
        ex[LOOK] = True
        if by_shine:
            ex[SHINE_PAINT] = True
        if not worn:
            seen = pic["mean"] if pic else self._toned(look["color"], color)
            ex[SHOWN] = [round(min(1.0, c + s), 5) for c, s in zip(seen, self._toned(look["shine"], shine))]
        return True

    def _plain(self, mi: int, sm: dict | None) -> bool:
        m, look = self.doc["materials"][mi], plain(sm)
        if look is None or m.get("alphaMode", "OPAQUE") != "OPAQUE":
            return False
        slots = {t.get("slot"): t for t in sm.get("texture_slots") or []}
        shine = self._picture((slots.get("TexSlot4") or {}).get("export_path")) if "SPECULAR_MAP" in flags(sm) else None
        pbr = m.setdefault("pbrMetallicRoughness", {})
        spec: dict = {"specularColorFactor": [c / PLAIN_SHINE for c in look["shine"]]}
        if shine and 0 in self._mapped.get(mi, set()):
            spec["specularColorTexture"] = self._ref(self._texture(shine, shine.read_bytes), 1.0)
        elif shine:
            spec = {"specularColorFactor": [c / PLAIN_SHINE for c in self._toned(look["shine"], shine)]}
        m.setdefault("extensions", {})["KHR_materials_specular"] = spec
        self._use("KHR_materials_specular")
        pbr["metallicFactor"] = 0.0
        pbr.pop("metallicRoughnessTexture", None)
        pbr["roughnessFactor"] = 1.0 - min(SMOOTHEST, look["smooth"] * USUAL_SMOOTH)
        m.setdefault("extras", {})[LOOK] = True
        return True

    def _toned(self, rgb: list[float], png: Path | None) -> list[float]:
        """A color times a picture's average."""
        if not png:
            return rgb
        key = ("tone", png)
        if key not in self._seen:
            self._seen[key] = [float(v) for v in _linear(png).reshape(-1, 3).mean(axis=0)]
        return [c * t for c, t in zip(rgb, self._seen[key])]

    def _smooth(self, look: dict, rough: Path | None) -> float:
        key = ("smooth", rough)
        if key not in self._seen:
            self._seen[key] = float((1.0 - _linear(rough, True)[..., 0] ** 2).mean()) if rough else USUAL_SMOOTH
        return min(SMOOTHEST, look["smooth"] * self._seen[key])

    @staticmethod
    def _roughness(rough: Path, smooth: float) -> bytes:
        """A layer's roughness picture as the game reads it: the export stores the square
        root of one minus the smoothness."""
        import numpy as np
        a = 1.0 - _linear(rough, True)[..., 0] ** 2
        r = 1.0 - np.minimum(SMOOTHEST, a * smooth)
        return _png(np.stack([np.zeros_like(r), r, np.zeros_like(r)], axis=2), True)

    def _stencil(self, sm: dict, look: dict, pal: dict | None, color, shine, rough, uvs: set[int]) -> dict | None:
        """{"color", "shine", "rough"} texture references of a panel under a stencil."""
        import numpy as np
        from PIL import Image
        slot = next((t for t in sm.get("texture_slots") or [] if t.get("slot") == "TexSlot7"), None)
        png = self._picture((slot or {}).get("export_path"))
        if not png or "STENCIL_MAP" not in flags(sm) or not pal:
            return None
        p = sm.get("public_params") or {}
        uv = 1 if _number(p.get("UseUV2ForStencil"), 0) > 0.5 else 0
        if uv not in uvs:
            return None
        tiling = _number(p.get("StencilTiling"), 1.0) or 1.0
        seen = {**look, "color": self._toned(look["color"], color), "shine": self._toned(look["shine"], shine),
                "smooth": self._smooth(look, rough)}
        key = (png, str(seen["color"]), str(seen["shine"]), seen["smooth"], str(stencil_colors(sm, pal)),
               str({k: v for k, v in p.items() if "Stencil" in k}))
        if key not in self._seen:
            with Image.open(png) as img:
                img = img.convert("RGB")
                img.thumbnail((STENCIL_PX, STENCIL_PX))
                a = np.asarray(img, float) / 255.0
            pics = stencil_pictures(a, seen, sm, pal)
            out = {"mean": [float(v) for v in pics[0].reshape(-1, 3).mean(axis=0)]}
            for name, pic in zip(("color", "shine", "rough"), pics):
                if pic is not None:
                    if name == "rough":
                        pic = np.stack([np.zeros_like(pic), pic, np.zeros_like(pic)], axis=2)
                    self.bin, ti = self._add(self.doc, self.bin, _png(pic, name == "rough"))
                    out[name] = self._ref(ti, tiling, uv)
            self._seen[key] = out
        return self._seen[key]
