"""Paints that swap the ship's whole material file.

Most ships list each paint as a tagged geometry entry, and StarBreaker's paint package comes
with their materials. The 300 series, Apollo, Hermes and PTV keep theirs in the record's
materialVariants instead: a tag, a material file and sometimes a palette. The package knows
nothing of those, so their materials are read from the game's own files here, into the same
shape as the package's sidecars (what paints.repaint works from).
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from . import catalog, models, tools
from .installs import Install

# How much of a blend mask counts as covered, before BlendFactor: the masks the 300 series
# uses are an even gray around the middle, and every factor there takes them past full.
MASK_LEVEL = 0.5
COVERED = 0.95      # from here on the second layer hides the first and its texture


def variants(record: dict) -> dict[str, tuple[str, str]]:
    """{paint tag: (material file, palette reference)} from a record's materialVariants."""
    out: dict[str, tuple[str, str]] = {}

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SMaterialNodeParams":
                mtl = ((o.get("Material") or {}).get("path") or "").replace("\\", "/")
                pal = (o.get("Palette") or {}).get("RootRecord") or ""
                if mtl or pal:
                    for t in re.split(r"[\s,]+", o.get("Tags") or ""):
                        if t:
                            out.setdefault(t, (mtl, pal))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(record)
    return out


def worn_paint(record: dict) -> str:
    """The paint item the ship comes with (its default loadout's hardpoint_paint)."""
    found = []

    def walk(o):
        if isinstance(o, dict):
            if str(o.get("itemPortName")).lower() == "hardpoint_paint" and o.get("entityClassName"):
                found.append(o["entityClassName"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(record)
    return found[0] if found else ""


def paint_items(install: Install, records: Path) -> dict[str, dict]:
    """The game's paint items by the paint tag they put on a ship, lower case:
    {tag: {"record", "name", "fits"}}. fits holds the tags that say which ships an item is
    for ("350r_Paint")."""
    con = catalog.connect(install)
    out: dict[str, dict] = {}
    for rec, name, rel in con.execute(
            "SELECT record, name, record_path FROM assets WHERE record_path LIKE '%/paints/%'").fetchall():
        try:
            text = (records / rel).read_text(encoding="utf-8")
        except OSError:
            continue
        m = re.search(r'"Tags"\s*:\s*"([^"]*@[^"]*)"', text)
        words = m.group(1).split() if m else []
        fits = {w.lower() for w in words if "paint" in w.lower() and not w.startswith("@")}
        for w in words:
            if w.startswith("@") and len(w) > 1:     # one template's tag is a bare "@"
                out.setdefault(w[1:].lower(), {"record": rec, "name": name or "", "fits": fits})
    return out


def _rgb(v) -> list[float] | None:
    try:
        out = [float(x) for x in str(v).split(",")]
    except ValueError:
        return None
    return out if len(out) == 3 else None


def _look(m: ET.Element, params: dict) -> dict | None:
    """What a panel in one of the older shaders looks like: {"color", "slot", "blend"}, slot
    being the texture that shows, blend set where the color is mixed from two. None for the
    layered shader and everything else.

    A panel with a paint mask (the PTV's body) has "coats" as well: up to four paints, each
    laid where its channel of the mask says, over the panel's own picture.

    Illum with a blend layer is paint on top of a primer: the second layer's color is the
    paint, the material's own Diffuse shows only where the mask lets it through (the 300i's
    red is there, under it a dark gray). A car paint (the Layer shader) keeps the color of
    a dark finish in its shine: the Ultramarine 300i is black under a blue."""
    base = _rgb(m.get("Diffuse"))
    if base is None:
        return None
    shader, flags = (m.get("Shader") or "").lower(), m.get("StringGenMask") or ""
    if shader == "layer":
        spec = _rgb(m.get("Specular")) or [0.0] * 3
        dark = max(0.0, 1.0 - max(base) / 0.35)
        return {"color": [min(1.0, c + s * dark) for c, s in zip(base, spec)], "slot": "TexSlot1", "blend": True}
    if shader != "illum":
        return None
    if "%PAINT_MASK" in flags:
        def number(key, default):
            try:
                return float(params.get(key, default))
            except ValueError:
                return default
        coats = []
        for i in range(1, 5):
            color = _rgb(params.get(f"Paint{i}Diff"))
            if color:
                coats.append({"channel": i - 1, "color": color, "gloss": number(f"Paint{i}Gloss", 50.0),
                              "blur": number(f"Paint{i}EdgeBlur", 1.0), "edge": number(f"Paint{i}EdgeThreshold", 0.0),
                              "opacity": min(1.0, max(0.0, number(f"Paint{i}Opacity", 1.0)))})
        if coats:
            return {"color": base, "slot": "TexSlot1", "coats": coats, "mask": None}
    over = _rgb(params.get("BlendLayer2DiffuseColor"))
    if "%BLENDLAYER" in flags and over:
        try:
            k = min(1.0, max(0.0, MASK_LEVEL * float(params.get("BlendFactor", 1.0))))
        except ValueError:
            k = 1.0
        return {"color": [a + (b - a) * k for a, b in zip(base, over)], "slot": "TexSlot9" if k >= COVERED else "TexSlot1",
                "blend": True}
    return {"color": base, "slot": "TexSlot1"}


def _flags(sm: dict | None) -> str:
    return next((str(a.get("value")) for a in (sm or {}).get("authored_attributes") or []
                 if a.get("name") == "StringGenMask"), "")


def read(xml: str, base: list[tuple[str, dict]], layer_of=lambda path, sub: None) -> list[tuple[str, dict]]:
    """A material file as (name, submaterial) pairs, like a sidecar's. base: the sidecar's
    pairs of the material it takes the place of; layer_of finds a layer's own numbers."""
    root = ET.fromstring(xml)
    stock: dict[str, dict] = {}
    for n, sm in base:
        stock.setdefault(n, sm)
    out = []
    for m in (root.find("SubMaterials") if root.find("SubMaterials") is not None else [root]):
        name, shader, flags = m.get("Name") or "", m.get("Shader") or "", m.get("StringGenMask") or ""
        pp = m.find("PublicParams")
        params = dict(pp.attrib) if pp is not None else {}
        slots = []
        for t in m.findall("Textures/Texture"):
            slot, path = t.get("Map") or "", (t.get("File") or "").replace("\\", "/")
            if not path or path.startswith("$"):
                continue
            role = {"TexSlot1": "base_color", "TexSlot9": "alternate_base_color"}.get(slot, "unknown")
            if slot == "TexSlot7" and "STENCIL_MAP" in flags:
                role = "stencil"
            elif slot == "TexSlot10" and "IRIDESCENCE" in flags:
                role = "iridescence"
            slots.append({"slot": slot, "role": role, "source_path": path, "export_path": None})
        layers = []
        for ly in m.findall("MatLayers/Layer"):
            path = (ly.get("Path") or "").replace("\\", "/")
            layers.append({"path": path, "authored_attributes": [{"name": k, "value": v} for k, v in ly.attrib.items()],
                           "layer_snapshot": layer_of(path, ly.get("Submtl") or "") or {}})
        sm = {"shader_family": shader, "submaterial_name": name, "public_params": params, "texture_slots": slots,
              "layer_manifest": layers, "palette_routing": {},
              "authored_attributes": [{"name": k, "value": v} for k, v in m.attrib.items()]}
        old = stock.get(name)
        if old:
            # the same panel: what the export says of it (left out or not) still holds
            sm["activation_state"] = old.get("activation_state")
            if shader == old.get("shader_family") and not layers:
                sm["palette_routing"] = old.get("palette_routing") or {}
        look = _look(m, params) if shader != "NoDraw" else None
        if look:
            slot = look.pop("slot")
            look["texture"] = next((t["source_path"] for t in slots if t["slot"] == slot), "")
            # a decal the paint does without can lose its flags along with its image
            look["decal"] = "%DECAL" in flags or "%DECAL" in _flags(old)
            sm["look"] = look
        out.append((name, sm))
    return out


def default_palette(xml: str) -> str:
    """The palette a material file names, if any of its panels takes a color from it."""
    root = ET.fromstring(xml)
    routed = any((m.find("MatLayers/Layer").get("PaletteTint") or "0") in ("1", "2", "3")
                 for m in root.iter("Material") if m.find("MatLayers/Layer") is not None)
    return (root.get("DefaultPalette") or "") if routed else ""


def paint_names(files: list[str]) -> set[str]:
    """The submaterials that take the paint: the ones that don't look the same in all of a
    ship's material files. The rest is metal, rubber and glass whatever the paint."""
    seen: dict[str, set] = {}
    for xml in files:
        for m in ET.fromstring(xml).iter("Material"):
            if m.get("Name") and (m.get("Shader") or "") in ("Illum", "Layer", "HardSurface"):
                pp = m.find("PublicParams")
                look = _look(m, dict(pp.attrib) if pp is not None else {})
                ly = m.find("MatLayers/Layer")
                key = tuple(round(c, 3) for c in look["color"]) if look else \
                    (ly.get("PaletteTint"), ly.get("TintColor")) if ly is not None else None
                if "%DECAL" not in (m.get("StringGenMask") or ""):
                    seen.setdefault(m.get("Name"), set()).add(key)
    return {n for n, looks in seen.items() if len(looks) > 1}


def _folder(install: Install) -> Path:
    return models.models_dir(install) / "materials"


def file_text(install: Install, settings: dict, path: str, log=print) -> str | None:
    """A material file as XML text, extracted the first time with the others beside it."""
    rel = "Data/" + path.replace("\\", "/").lstrip("/").removeprefix("Data/").removeprefix("data/")
    root = _folder(install)
    with models._lock(str(root)):
        src = models._find_case_insensitive(root, rel) if root.is_dir() else None
        if src is None:
            folder = ".".join(re.escape(p) for p in rel.split("/")[1:-1])
            try:
                tools.run(settings, "extract_xml", install, out=str(root), regex=rf"(?i){folder}.[^/\\]*\.mtl$")
            except tools.ToolError as e:
                log(f"paint material unavailable: {str(e)[-200:]}")
                return None
            src = models._find_case_insensitive(root, rel)
    try:
        return src.read_text(encoding="utf-8", errors="replace") if src else None
    except OSError:
        return None


def _layer_finder(install: Install, settings: dict, package: Path, log):
    """layer_of for read(): a layer material's diffuse, spec and whether it is metal, from
    the package where it has them, else from the layer's own file."""
    known: dict[tuple[str, str], dict] = {}
    for side in package.rglob("*.materials.json"):
        try:
            subs = json.loads(side.read_text(encoding="utf-8")).get("submaterials") or []
        except (OSError, ValueError):
            continue
        for sm in subs:
            for ly in sm.get("layer_manifest") or []:
                a = {x.get("name"): x.get("value") for x in ly.get("authored_attributes") or []}
                if a.get("Path") and ly.get("layer_snapshot"):
                    known.setdefault((a["Path"].replace("\\", "/").lower(), (a.get("Submtl") or "").lower()), ly["layer_snapshot"])

    def layer_of(path: str, sub: str) -> dict | None:
        key = (path.lower(), sub.lower())
        if key not in known:
            known[key] = {}
            xml = file_text(install, settings, path, log) if path else None
            if xml:
                try:
                    known[key] = layer_snapshot(xml, sub)
                except ET.ParseError:
                    pass
        return known[key]
    return layer_of


def layer_snapshot(xml: str, sub: str = "") -> dict:
    """{"diffuse", "specular", "metallic"} of a layer's material file."""
    root = ET.fromstring(xml)
    subs = [m for m in root.iter("Material") if m.get("Diffuse")]
    m = next((s for s in subs if sub and (s.get("Name") or "").lower() == sub.lower()), subs[0] if subs else root)
    diffuse, spec = _rgb(m.get("Diffuse")) or [1.0] * 3, _rgb(m.get("Specular")) or [0.04] * 3
    metal = max(spec) >= 0.2 and max(diffuse) < 0.05     # as bright as metal, over next to nothing
    return {"diffuse": diffuse, "specular": spec, "metallic": 1.0 if metal else 0.0}


def _texture_file(install: Install, settings: dict, package: Path, source: str, log) -> str | None:
    """A game texture as a PNG in the package (its path there), decoded if it has none."""
    rel = "Data/" + source.replace("\\", "/").removeprefix("Data/").rsplit(".", 1)[0]
    folder = models._find_case_insensitive(package, rel.rsplit("/", 1)[0])
    stem = rel.rsplit("/", 1)[1].lower()
    if folder is not None:
        for p in folder.glob("*.png"):
            if re.sub(r"_tex\d+$", "", p.stem.lower()) == stem:
                return p.relative_to(package).as_posix()
    png = package / (rel + "_TEX0.png")
    tmp = png.with_name(png.stem + ".part.png")
    try:
        png.parent.mkdir(parents=True, exist_ok=True)
        tools.run(settings, "decode_stencil", install, input=(rel + ".dds").replace("/", "\\"), out=str(tmp))
        tmp.replace(png)
    except (tools.ToolError, OSError) as e:
        log(f"a texture of this paint is missing: {str(e)[-150:]}")
        tmp.unlink(missing_ok=True)
        return None
    return png.relative_to(package).as_posix()


def mask_source(material: str, picture: str) -> str:
    """The paint mask of a material whose panel shows this picture. The game files name it
    nowhere, only by its own name: ptv_paint_camo.mtl on Objects/Vehicles/Greycat/PTV goes
    with Greycat_Paint_camo in the picture's folder. "" when the names don't say."""
    name = re.search(r"_paint_(\w+)\.mtl$", material.replace("\\", "/"), re.I)
    folder = picture.replace("\\", "/").split("/")[:-1]
    return "/".join([*folder, f"{folder[-3]}_Paint_{name.group(1)}.dds"]) if name and len(folder) > 2 else ""


def _marks(mask: Path, channel: int) -> bool:
    """Whether a paint mask has anything in this channel."""
    from PIL import Image
    try:
        with Image.open(mask) as img:
            return img.convert("RGBA").getchannel(channel).getextrema()[1] > 127
    except (OSError, ValueError):
        return False


def livery(install: Install, settings: dict, package: Path, path: str, base: list[tuple[str, dict]],
           log=print, others: tuple[str, ...] = ()) -> list[tuple[str, dict]] | None:
    """The submaterials of a paint's material file, with the textures that differ from the
    base material's at hand. others: the material files of the ship's other paints. None if
    the file can't be read."""
    xml = file_text(install, settings, path, log)
    if not xml:
        return None
    try:
        subs = read(xml, base, _layer_finder(install, settings, package, log))
    except ET.ParseError as e:
        log(f"paint material unreadable: {e}")
        return None
    source = lambda sm, slot: next((t for t in (sm or {}).get("texture_slots") or [] if t.get("slot") == slot), {})  # noqa: E731
    stock: dict[str, dict] = {}
    for n, sm in base:
        stock.setdefault(n, sm)
    for name, sm in subs:
        look = sm.get("look")
        if look and look.get("coats"):
            quiet = lambda _: None  # noqa: E731
            find = lambda p: _texture_file(install, settings, package, mask_source(p, look["texture"]), quiet) \
                if mask_source(p, look["texture"]) else None  # noqa: E731
            look["mask"] = find(path)
            if not look["mask"]:
                # a plain paint, like the cherry red one, has no mask: the other paints' say
                # which panels take paint, and its first coat goes on all of those
                look["coats"] = look["coats"][:1]
                ch = look["coats"][0]["channel"]
                look["mask"] = next((m for m in map(find, others) if m and _marks(package / m, ch)), None)
        for t in sm["texture_slots"]:
            old = source(stock.get(name), t["slot"])
            if t["source_path"].lower().removeprefix("data/") == str(old.get("source_path") or "").replace("\\", "/").lower().removeprefix("data/") and old.get("export_path"):
                t["export_path"] = old["export_path"]
            elif t["role"] in ("stencil", "iridescence") or t["role"] == "base_color" and (not look or look["decal"]) \
                    or look and t["source_path"] == look["texture"]:
                t["export_path"] = _texture_file(install, settings, package, t["source_path"], log)
    return subs
