"""Ship paints (liveries): the game's tint palettes, applied to an exported model.

A ship's record lists its paints: geometry entries tagged with a paint item's name
("Paint_Stingray_Black_Black_Orange") and a tint palette record. A palette holds three
paint colors (entryA, B, C: the primary, secondary and tertiary paint) plus glass and
decal colors. The export marks the hull's paintable materials with the palette entry
they take (extras "palette_tint": 1, 2 or 3) and bakes the ship's default palette into
their color, so painting a model is swapping those colors for the paint's. Item
materials (guns, components) carry their own palettes and keep them.

Most paints are liveries: besides the palette they swap the hull's material file. A
livery can move a material to another palette entry (the Gladius Nightbreak paints its
tertiary panels in the secondary color), lay a stencil over the hull (camo, stripes,
logos) or bring its own textures. StarBreaker's decomposed export of the ship lists
every paint with its material sidecar; painting reads those and rebuilds the hull's
materials from the livery's.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

from . import blendpaint, catalog, models, paintlook, shipmaterials, tools
from .installs import Install

PALETTE_DIR = "libs/foundry/records/tintpalettes"
CHANNELS = ("primary", "secondary", "tertiary")
# a paint whose spec color is this bright (linear) is a metallic finish: chrome, gold
METAL_SPEC = 0.2
# a pure color that shows in the shine alone is at least this bright (luminance): stored for
# the game's strong lights, the Luminary's red trims would be black brown here
PURE_LIGHT = 0.05
METAL_LIGHT = 0.07    # the same on a metal layer, which mirrors more of the light (picked by eye)
# the share of a two-tone paint's second color that shows: the viewer's lights are all around
# the ship, the game's in spots (1 would be a shine as stored, 0.04 is plain gloss)
GLOSS_LIGHT = 0.5
# a tint this bright (linear) hides its shine; the darker it is, the more the two add up
SHINE_TINT = 0.35
# from the first of these tints up (linear) the tint starts to say what color a shiny paint
# is, from the second on it alone does, but for this share of the shine
TINT_RULES = (0.06, 0.1)
TINT_SHINE = 0.02
# the lightest a colored one gets (its strongest channel, linear)
COLOR_LIGHT = 0.75
# a sheen whose gradient image has less color than this (mean, 0-1) is hardly one
SHEEN_COLOR = 0.07
# the spec color plain paint has anyway: a colored one is a finish of its own above the
# first value (the Wolf Wikelo War, 0.08 over black, is black with a hint of bronze), a
# gray one only gloss up to the second (paints named black go up to 0.13)
PLAIN_SPEC = (0.075, 0.14)
# between these specs a gray one over black goes from only gloss to showing all of itself
STEEL_SPEC = (0.131, 0.19)
# the spec color every plain paint has, stencils too
PLAIN_GLOSS = 0.05
# the least a stencil with its own color shows on an iridescent paint
SHEEN_STENCIL = 0.12
# how dark a stencil's marked areas make the paint under them (1 = no change)
STENCIL_TONE = 0.45
# how far past its mask's edge a paint goes, as a share of the mask: the picture under it
# only turns from the panel's own white to dark a little farther out
MASK_MARGIN = 0.006
LIGHT_RELIEF = 0.2     # the darkest average (linear) of a panel picture that only adds relief
GLASS_TINT = 0.3      # how much of the palette glass color the pane shows
LIVERY_VERSION = 55   # bump to repaint cached painted models
DEFAULT = "default"
VEHICLES = models.VEHICLES
# an exported color counts as the ship's default paint when every channel is this close
MATCH = 0.02
# what the export gives the paintable parts of a ship whose record names no palette
UNPAINTED = {ch: [1.0, 1.0, 1.0] for ch in CHANNELS}
# the default look of a ship with no palette anywhere: its panels show their own tints and
# its camo its own colors (the Nova)
NO_PALETTE = {**UNPAINTED, "spec": {ch: [0.0, 0.0, 0.0] for ch in CHANNELS}, "glass": None, "decal": []}
# the game's stock palette: white panels, gray running gear, black rubber
STOCK_PALETTE = PALETTE_DIR + "/default.json"


def _records(install: Install) -> Path:
    return catalog.build_dir(install) / "records"


def ensure_palettes(install: Install, settings: dict, log=print) -> Path:
    """The tint palette records, extracted from the game data the first time (seconds)."""
    out = _records(install) / PALETTE_DIR
    if not out.is_dir() or not any(out.rglob("*.json")):
        log("reading the game's paint colors")
        tools.run(settings, "extract_records", install, out=str(_records(install)), filter="**/tintpalettes/**")
    return out


def painted_materials(glb: Path) -> set[str]:
    """The names of a model's materials that take its paint. The rest is bare metal, rubber
    or glass, whatever the paint."""
    found: set[str] = set()

    def look(doc) -> bool:
        found.update(m.get("name") or "" for m in doc.get("materials", [])
                     if (m.get("extras") or {}).get("palette_tint") or (m.get("extras") or {}).get("paint"))
        return False    # nothing to change
    models._edit_glb_json(Path(glb), look)
    return found


def _rel(path: str) -> str:
    """'file://./../../libs/foundry/records/tintpalettes/x.json' -> 'libs/foundry/.../x.json'"""
    p = path.replace("\\", "/")
    i = p.lower().find("libs/foundry/records/")
    return p[i:].lower() if i >= 0 else ""


def _record_json(install: Install, asset: dict) -> dict | None:
    rel = asset.get("record_path") or ""
    p = _records(install) / rel
    if not rel or not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _palettes_in(record: dict) -> tuple[str, dict[str, str]]:
    """(default palette, {paint tag: palette}) from a ship record's geometry entries."""
    default, paints = "", {}

    def walk(o, depth=0):
        nonlocal default
        if isinstance(o, dict):
            if o.get("_Type_") == "SGeometryNodeParams":
                pal = (((o.get("Geometry") or {}).get("Palette") or {}).get("RootRecord")) or ""
                rel = _rel(pal) if pal else ""
                tags = [t for t in re.split(r"[\s,]+", o.get("Tags") or "") if t]
                ptags = [t for t in tags if t.lower().startswith("paint_")]
                if rel:
                    if ptags:
                        for t in ptags:
                            paints.setdefault(t, rel)
                    elif not tags and not default:
                        default = rel
            for v in o.values():
                walk(v, depth + 1)
        elif isinstance(o, list):
            for v in o:
                walk(v, depth + 1)
    walk(record)
    return default, paints


def _swaps_in(record: dict) -> dict[str, tuple[str, str]]:
    """{paint tag: (material file, palette or "")} of the paints a record lists as whole
    materials (the 300 series, Apollo, Hermes, PTV), without the look the ship has anyway."""
    own = _own_material(record)
    out = {}
    for tag, (mtl, pal) in shipmaterials.variants(record).items():
        if pal or mtl.lower() != own or tag == _stock_swap(record, {tag: ""}):
            out[tag] = (mtl, _rel(pal) if pal else "")
    return out


def _own_material(record: dict) -> str:
    """The material file the record names for the ship as it comes, lower case ("" if none)."""
    found: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            geo = o.get("Geometry") or {}
            if o.get("_Type_") == "SGeometryNodeParams" and not (o.get("Tags") or "").strip() \
                    and (geo.get("Geometry") or {}).get("path"):
                found.append((geo.get("Material") or {}).get("path") or "")
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(record)
    return found[0].replace("\\", "/").lower() if found else ""


def _stock_swap(record: dict, swaps: dict) -> str:
    """The tag of the paint the ship comes with, when it is one of these: the 300i's model
    names the 315p's material, and only its default paint item makes it white."""
    item = shipmaterials.worn_paint(record).lower()
    return next((t for t in swaps if item and item in (t.lower(), "paint_" + t.lower())), "")


def _pretty(tag: str) -> str:
    """'Paint_Stingray_Black_Black_Orange' -> 'Black Black Orange' (when no item name)."""
    parts = tag.split("_")[2:] or tag.split("_")[1:]
    return " ".join(p.capitalize() for p in parts) or tag


def ship_paints(install: Install, settings: dict, asset: dict, log=print) -> list[dict]:
    """The paints this ship can wear, first its default: [{"id", "name"}]. Empty for
    things without paints (guns, props)."""
    rec = _record_json(install, asset)
    if rec is None:
        return []
    default, paints = _palettes_in(rec)
    swaps = _swaps_in(rec)
    if not paints and not swaps:
        return []
    ensure_palettes(install, settings, log)
    con = catalog.connect(install)
    out = [{"id": DEFAULT, "name": "Default"}]
    if swaps:
        items = shipmaterials.paint_items(install, _records(install))
        stock = _stock_swap(rec, swaps)
        fits = (items.get(stock.lower()) or {}).get("fits") or set() if stock else set()
        for tag, (_, pal) in sorted(swaps.items()):
            item = items.get(tag.lower()) or {}
            if tag == stock or tag in paints or pal and not (_records(install) / pal).is_file():
                continue
            if item and not fits <= item["fits"]:
                continue    # another version's paint: the 300i's record lists the 350r's too
            out.append({"id": tag, "name": item.get("name") or _pretty(tag)})
    for tag in sorted(paints):
        if not (_records(install) / paints[tag]).is_file():
            continue
        row = con.execute("SELECT name FROM assets WHERE record = ? COLLATE NOCASE", (tag,)).fetchone()
        name = (row[0] if row and row[0] else "") or _pretty(tag)
        out.append({"id": tag, "name": name})
    return out


def palette(install: Install, rel: str) -> dict | None:
    """{"tint": [A, B, C] sRGB 0-255, "glass": rgb, "decal": [R, G, B]} of a palette record."""
    p = _records(install) / rel
    try:
        root = json.loads(p.read_text(encoding="utf-8"))["_RecordValue_"]["root"]
    except (OSError, ValueError, KeyError, TypeError):
        return None

    def rgb(c):
        c = c or {}
        return [int(c.get("r", 0)), int(c.get("g", 0)), int(c.get("b", 0))]
    return {"tint": [rgb((root.get(f"entry{k}") or {}).get("tintColor")) for k in "ABC"],
            "glass": rgb(root.get("glassColor")),
            "decal": [rgb(root.get(f"decalColor{k}")) for k in "RGB"]}


def palette_lin(install: Install, rel: str) -> dict | None:
    """A palette record in linear color: {"primary", "secondary", "tertiary", "glass",
    "decal": [R, G, B], "spec": {channel: rgb}} (the spec color is what a metallic paint
    shows, the decal colors what a camo can paint its red, green and blue areas in)."""
    p = palette(install, rel)
    if p is None:
        return None
    try:
        root = json.loads((_records(install) / rel).read_text(encoding="utf-8"))["_RecordValue_"]["root"]
    except (OSError, ValueError, KeyError, TypeError):
        root = {}
    out = {"spec": {}, "gloss": {}}
    for ch, k, rgb in zip(CHANNELS, "ABC", p["tint"]):
        out["gloss"][ch] = int((root.get(f"entry{k}") or {}).get("glossiness", 255)) / 255.0
        out[ch] = [_linear(v) for v in rgb]
        sc = ((root.get(f"entry{k}") or {}).get("specColor")) or {}
        out["spec"][ch] = [_linear(int(sc.get(c, 0))) for c in "rgb"]
    out["glass"] = [_linear(v) for v in p["glass"]]
    out["decal"] = [[_linear(v) for v in rgb] for rgb in p["decal"]]
    out["emblem"] = str(root.get("decalTexture") or "")
    return out


def _no_palette(install: Install) -> dict:
    """NO_PALETTE, where parts without a tint of their own take the stock palette's color
    (the Nova's wheels were white). Parts with one keep it as it is, and the glass its color."""
    stock = palette_lin(install, STOCK_PALETTE)
    return {**NO_PALETTE, "untinted": {ch: stock[ch] for ch in CHANNELS}} if stock else NO_PALETTE


def _maker_palette(install: Install, asset: dict) -> str:
    """The palette a ship part or weapon with no colors of its own shows without a ship: its
    maker's default one (behr_default, hrst_shipweapon_default_01), else the game's stock
    palette. "" for anything else."""
    sub = (asset.get("subcategory") or "").lower()
    if not sub.startswith(("ships/", "weapons/")):
        return ""
    code = (asset.get("manufacturer") or catalog.maker_code(asset.get("record") or "")).lower()
    folder = _records(install) / PALETTE_DIR / "brand" / code
    found = {p.stem.lower(): p for p in sorted(folder.rglob("*.json"), reverse=True)} if code else {}
    kinds = ["_weapon"] if sub.startswith("weapons/") else ["_shipweapon"] if sub.startswith("ships/weapons") else []
    for kind in (*kinds, ""):
        name = re.compile(re.escape(code + kind) + r"_default(_[a-z]|_\d+)?")
        hits = sorted(n for n in found if name.fullmatch(n))
        if hits:
            return found[hits[0]].relative_to(_records(install)).as_posix()
    return STOCK_PALETTE


def _in_maker_colors(install: Install, settings: dict, asset: dict, glb: Path, log) -> Path:
    """A gun or ship part opened on its own, its blank paint (models.SHIP_PAINT) in its
    maker's colors, cached beside it. The file itself stays blank: swapped onto a ship, it
    wears the ship's paint."""
    waiting = False

    def look(doc) -> bool:
        nonlocal waiting
        waiting = any((m.get("extras") or {}).get(models.SHIP_PAINT) for m in doc.get("materials", []))
        return False    # nothing to change
    models._edit_glb_json(glb, look)
    if not waiting:
        return glb
    ensure_palettes(install, settings, log)
    rel = _maker_palette(install, asset)
    pal = palette_lin(install, rel) if rel else None
    if not pal:
        return glb
    out = glb.with_name(glb.name[:-4] + f".maker.l{LIVERY_VERSION}.glb")
    with models._lock(str(out)):
        if not (out.exists() and out.stat().st_mtime >= glb.stat().st_mtime):
            doc, bin_, version = models._read_glb(glb)
            bin_, n = repaint(doc, bin_, pal, pal)
            models._write_glb(out, doc, bin_, version)
            log(f"gave {n} material(s) their maker's colors")
    return out


def _entry(pal: dict, ch: str, tint: list[float]) -> list[float]:
    """The palette's color for a part whose own tint is this."""
    return (pal.get("untinted") or pal)[ch] if min(tint) > 0.99 else pal[ch]


def _linear(c: int) -> float:
    s = c / 255.0
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def paint_package(install: Install, settings: dict, asset: dict, log=print) -> Path | None:
    """The folder of the ship's StarBreaker package with its paints.json, liveries.json
    and the livery material sidecars and textures (exported once, seconds). None if the
    export fails: painting then falls back to the palette colors alone."""
    out = models.models_dir(install) / f"{models._safe(asset['record'])}.paints"
    with models._lock(str(out)):
        found = sorted(out.glob("Packages/*/liveries.json"))
        if not found:
            log("reading the ship's liveries")
            try:
                tools.run(settings, "export_entity_paints", install, name=asset["record"], out=str(out))
            except tools.ToolError as e:
                log(f"livery materials unavailable, painting colors only: {str(e)[-200:]}")
                return None
            found = sorted(out.glob("Packages/*/liveries.json"))
    return found[0].parent if found else None


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _submaterial_list(path: Path) -> list[tuple[str, dict]]:
    """A material sidecar's (name, submaterial) pairs in slot order, repeats and all."""
    out = []
    for sm in _json(path).get("submaterials") or []:
        attrs = {a.get("name"): a.get("value") for a in sm.get("authored_attributes") or []}
        out.append((attrs.get("Name") or "", sm))
    return out


def _submaterials(path: Path) -> dict[str, dict]:
    """A material sidecar's submaterials by name, repeated names with their slot."""
    return {name: sm for name, sm in _by_slot(_submaterial_list(path)) if name}


def _by_slot(subs: list) -> list:
    """The pairs with "name#slot" for a name that comes more than once: the Asgard has two
    unused slots called "--", and its paints put a decal in one or the other."""
    names = [n for n, _ in subs]
    slot = lambda i, sm: sm.get("index", i) if isinstance(sm, dict) else i  # noqa: E731
    return [(f"{n}#{slot(i, sm)}" if n and names.count(n) > 1 else n, sm) for i, (n, sm) in enumerate(subs)]


def _sub_key(m: dict, subs: dict) -> str | None:
    """The name a glTF material's submaterial goes by in subs (see _by_slot). The export
    ends the material's name in its slot."""
    name = (m.get("extras") or {}).get("source_name")
    if not name or name in subs:
        return name
    slot = re.search(r"_0(\d+)(?:_mounted)?$", m.get("name") or "")
    key = f"{name}#{slot[1]}" if slot else ""
    return key if key in subs else next((k for k in subs if k.startswith(f"{name}#")), name)


def _channel(sm: dict | None) -> str | None:
    """The palette entry a submaterial's main color takes: primary, secondary, tertiary,
    glass or None. With layers that is the main (first) layer's: a panel can route only
    its wear layer to the palette and keep its own tint underneath (the Railen Grey Grey
    Gold's hull panels)."""
    layers = (sm or {}).get("layer_manifest") or []
    if layers:
        attrs = {a.get("name"): a.get("value") for a in layers[0].get("authored_attributes") or []}
        pt = str(attrs.get("PaletteTint", "")).strip()
        if pt in ("1", "2", "3"):
            return CHANNELS[int(pt) - 1]
        if pt == "0":
            return None
    ch = (((sm or {}).get("palette_routing") or {}).get("material_channel") or {}).get("name")
    return ch.lower() if isinstance(ch, str) else None


def _texture(sm: dict | None, role: str, slot: str) -> str | None:
    for t in (sm or {}).get("texture_slots") or []:
        if t.get("role") == role and t.get("slot") == slot and t.get("export_path"):
            return t["export_path"]
    return None


def _source(sm: dict | None, slot: str = "TexSlot1") -> str:
    """The game's file for one of a submaterial's textures, lower case."""
    return next((str(t.get("source_path") or "").replace("\\", "/").lower().removeprefix("data/")
                 for t in (sm or {}).get("texture_slots") or [] if t.get("slot") == slot), "")


def _texture_file(sm: dict | None, slot: str) -> str | None:
    return next((t.get("export_path") for t in (sm or {}).get("texture_slots") or [] if t.get("slot") == slot), None)


def _param(sm: dict, name: str, default: float) -> float:
    try:
        return float((sm.get("public_params") or {}).get(name, default))
    except (TypeError, ValueError):
        return default


def _hull_sidecar(pkg: Path, record: str) -> Path | None:
    """The sidecar of the ship's own hull material in its paint package."""
    root = pkg.parent.parent
    # the hull's own material: a special edition (the Guardian MX Wikelo War) wears a
    # different one from its gear and doors, and liveries.json lists them all together
    hull = _json(pkg / "scene.json").get("root_entity") or {}
    base_rel = hull.get("material_sidecar")
    if not base_rel or not (root / base_rel).is_file():
        base_rel = None
        for lv in _json(pkg / "liveries.json").get("liveries") or []:
            if any(e.lower() == f"entityclassdefinition.{record.lower()}" for e in lv.get("entity_names") or []):
                base_rel = (lv.get("material_sidecars") or [None])[0]
                break
    return root / base_rel if base_rel else None


def material_palette(pkg: Path, record: str) -> str:
    """The palette the hull's material file names as its default ("" if none). The 890
    Jump, Talon and X1 have theirs only there, not in the ship's record."""
    side = _hull_sidecar(pkg, record)
    attrs = ((_json(side) if side else {}).get("authored_material_set") or {}).get("attributes") or []
    path = next((a.get("value") for a in attrs if str(a.get("name")).lower() == "defaultpalette"), None)
    rel = _rel(path) if isinstance(path, str) else ""
    return re.sub(r"(\.(json|xml))?$", ".json", rel, count=1) if rel else ""


def livery_sources(pkg: Path, record: str, paint: str) -> tuple[str, dict, dict | None] | None:
    """(hull material stem, base submaterials, livery submaterials or None when the
    paint keeps the base material) from a paint package; None if it can't be read."""
    root = pkg.parent.parent
    side = _hull_sidecar(pkg, record)
    if side is None:
        return None
    stem = Path(_json(side).get("source_material_path") or side).stem
    stem = re.sub(r"_TEX\d+\.materials$", "", stem)
    base = _submaterials(side)
    liv = None
    for v in _json(pkg / "paints.json").get("paint_variants") or []:
        if (v.get("subgeometry_tag") or "").lower() == paint.lower():
            if v.get("exterior_material_sidecar"):
                liv = _match_livery(_submaterial_list(side),
                                    _submaterial_list(root / v["exterior_material_sidecar"]))
            break
    return stem, base, liv


def _names_material(record: dict, tag: str) -> bool:
    """Whether the record names a material file for a paint ("" is the ship as it comes)."""
    found: list[bool] = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SGeometryNodeParams":
                geo = o.get("Geometry") or {}
                tags = [t for t in re.split(r"[\s,]+", o.get("Tags") or "") if t]
                if (tag in tags) if tag else not tags and ((geo.get("Geometry") or {}).get("path")):
                    found.append(bool((geo.get("Material") or {}).get("path")))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(record)
    return bool(found) and found[0]


# the chunk of a geometry file that names its material
MTL_NAME_CHUNK = 0x83353333


def geometry_material(geometry: Path) -> str:
    """The name of the material file a model was built with, as its geometry file stores it
    ("" if it can't be read)."""
    try:
        data = geometry.read_bytes()
        if data[:4] != b"#ivo":
            return ""
        count, table = struct.unpack_from("<II", data, 8)
        for k in range(count):
            kind, _, at = struct.unpack_from("<IIQ", data, table + 16 * k)
            if kind == MTL_NAME_CHUNK:
                name = data[at:at + 256].split(b"\0")[0].decode("ascii").replace("\\", "/").rsplit("/", 1)[-1]
                return re.sub(r"(?i)\.mtl$", "", name)
    except (OSError, struct.error, UnicodeDecodeError):
        pass
    return ""


def _stem(sidecar: Path) -> str:
    return re.sub(r"(_tex\d+)?\.materials\.json$", "", sidecar.name.lower())


def standard_material(install: Install, settings: dict, pkg: Path, record: str, log=print) -> Path | None:
    """The sidecar of the hull model's own material, for a special edition that wears
    another one (the Valkyrie CitizenCon, the pink Dragonfly); None for the other ships.
    The model's geometry file knows its name, the package has its sidecar."""
    side = _hull_sidecar(pkg, record)
    path = str((_json(pkg / "scene.json").get("root_entity") or {}).get("geometry_path") or "").replace("\\", "/")
    if side is None or not path:
        return None
    root = pkg.parent.parent
    out = root / "hull"
    with models._lock(str(out)):
        find = lambda: next((p for p in out.rglob("*") if p.name.lower() == path.rsplit("/", 1)[-1].lower()), None)  # noqa: E731
        geometry = find()
        if geometry is None:
            try:
                tools.run(settings, "extract_files", install, out=str(out), filter=path)
            except tools.ToolError as e:
                log(f"standard hull material unknown: {str(e)[-200:]}")
                return None
            geometry = find()
    name = geometry_material(geometry).lower() if geometry else ""
    if not name or name == _stem(side):
        return None
    found = [p for p in sorted((root / "Data").rglob("*.materials.json")) if _stem(p) == name]
    return next((p for p in found if p.parent == side.parent), found[0] if found else None)


def _takes_paint(worn: list, plain: list) -> bool:
    """Whether a special edition's own material has every paint entry the hull's standard
    one has. The Ursa Medivac's does and keeps its panels in every paint, as in the game;
    the skins of the Valkyrie CitizenCon or the pink Dragonfly would hide the paint."""
    entries = lambda subs: {c for c in (_channel(sm) for _, sm in subs) if c in CHANNELS}  # noqa: E731
    return entries(worn) >= entries(plain)


def _match_livery(base: list, liv: list) -> dict:
    """The livery's submaterials keyed by the base material's names, from both sidecars'
    (name, submaterial) lists in slot order. Most match by name; a base submaterial the
    livery doesn't name takes the livery's one in the same slot when that one is new
    (the Railen liveries renamed Painted_Panel_Dark, its biggest panel, to
    Trim_Paint_Panel_Base)."""
    base, liv = _by_slot(base), _by_slot(liv)
    out = dict(liv)
    plain = lambda n: n.split("#", 1)[0]  # noqa: E731
    base_names = {plain(n) for n, _ in base}
    for i, (name, _) in enumerate(base):
        if name not in out and i < len(liv) and plain(liv[i][0]) not in base_names - {plain(name)}:
            out[name] = liv[i][1]
    return out


def _add_texture(doc: dict, bin_: bytes, png: bytes) -> tuple[bytes, int]:
    """Append a PNG image to the glTF and return (binary, texture index); repeat-wrapped."""
    bin_ += b"\0" * (-len(bin_) % 4)
    views = doc.setdefault("bufferViews", [])
    views.append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(png)})
    bin_ += png
    doc.setdefault("buffers", [{}])[0]["byteLength"] = len(bin_)
    images = doc.setdefault("images", [])
    images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
    samplers = doc.setdefault("samplers", [])
    samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    textures = doc.setdefault("textures", [])
    textures.append({"source": len(images) - 1, "sampler": len(samplers) - 1})
    return bin_, len(textures) - 1


def _stencil_pixels(mask_png: Path):
    """The stencil as an RGBA float array, as the image stores it: the second uv set reads
    it the right way up (flipped, the Idris Sharktooth's camo landed on its underside and
    its beige on top of the nose)."""
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(mask_png).convert("RGBA"), float) / 255.0


# notes in a pattern image (a camo, stripes), read back for painted prints: its average
# color (linear rgb), and how many times it repeats across the uv square
PATTERN_TONE = "pattern tone"
PATTERN_TILING = "pattern tiling"
# the uv set a pattern is drawn with, under a name of its own on the faces that wear it:
# the print side's glTF reader only keeps the first set
PATTERN_UV = "_PATTERN_UV"


def _pattern_png(col, tiling: float) -> bytes:
    """A pattern's colors (linear) as a PNG with its notes."""
    import io

    import numpy as np
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    note = PngInfo()
    note.add_text(PATTERN_TONE, " ".join(f"{v:.5f}" for v in col.reshape(-1, 3).mean(axis=0)))
    note.add_text(PATTERN_TILING, f"{tiling:g}")
    srgb = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.power(np.clip(col, 0, 1), 1 / 2.4) - 0.055)
    buf = io.BytesIO()
    Image.fromarray((np.clip(srgb, 0, 1) * 255).round().astype("uint8"), "RGB").save(buf, "PNG", pnginfo=note)
    return buf.getvalue()


def _name_pattern_uvs(doc: dict, worn: dict[int, int], others: bool = False) -> None:
    """Give the faces of each patterned material (index -> uv set) that uv set again as
    PATTERN_UV (the same data, listed twice). others leaves the other materials' alone:
    after the mounted parts, the hull's camo has to stay."""
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            at, k = prim.get("attributes") or {}, prim.get("material")
            if k in worn or not others:
                at.pop(PATTERN_UV, None)
            if k in worn and f"TEXCOORD_{worn[k]}" in at:
                at[PATTERN_UV] = at[f"TEXCOORD_{worn[k]}"]


def stencil_tone(mask_png: Path, override: float, tiling: float = 1.0) -> bytes | None:
    """The stencil as a grey multiplier image (sRGB-encoded so it reads back linear):
    the marked areas of the stencil's first `override` channels darken the paint under
    them, the way StarBreaker's add-on reads the game's stencils. None if unreadable."""
    import numpy as np
    try:
        a = _stencil_pixels(mask_png)
    except (OSError, ValueError):
        return None
    tone = np.ones(a.shape[:2])
    used = max(1, min(3, int(round(override)) or 1))
    for c in range(used):
        ch = a[..., c]
        if ch.max() - ch.min() < 0.02:
            continue  # a flat channel marks nothing
        tone *= STENCIL_TONE + (1.0 - STENCIL_TONE) * ch
    return _pattern_png(np.repeat(tone[..., None], 3, axis=2), tiling)


def _diffuse(sm: dict | None) -> list[float] | None:
    """A submaterial's own Diffuse color (linear rgb)."""
    v = next((a.get("value") for a in (sm or {}).get("authored_attributes") or [] if a.get("name") == "Diffuse"), None)
    try:
        rgb = [float(x) for x in str(v).split(",")]
    except ValueError:
        return None
    return rgb if len(rgb) == 3 else None


def _bare_metal(sm: dict | None) -> bool:
    """Whether a submaterial's main layer is bare metal: the game shows its palette
    entry's spec color (the Railen's silver and bronze panels), not its tint."""
    layers = (sm or {}).get("layer_manifest") or []
    snap = (layers[0].get("layer_snapshot") or {}) if layers else {}
    try:
        return float(snap.get("metallic") or 0) >= 0.5
    except (TypeError, ValueError):
        return False


def _filler_metal(sm: dict | None) -> bool:
    """Whether a metallic main layer is a blank: white in both diffuse and spec, for its map
    or its paint to fill in (the Ironclad's trims, every panel of the Idris, the dark wing
    edge tiles of the Avenger at 0.91)."""
    snap = (((sm or {}).get("layer_manifest") or [{}])[0].get("layer_snapshot") or {})
    try:
        both = [float(v) for k in ("diffuse", "specular") for v in snap[k][:3]]
    except (KeyError, TypeError, ValueError):
        return False
    return _bare_metal(sm) and len(both) == 6 and min(both[:3]) > 0.99 and min(both[3:]) > 0.9


def _metal_paint(color: list[float], spec: list[float]) -> bool:
    """A metallic finish: a bright spec that is colored (gold, bronze, red metal) or far
    brighter than the paint under it (chrome over dark). A white paint with a white spec
    (the Railen's pearl panels) stays paint: as metal it turns into a black mirror."""
    hi = max(spec)
    if hi < METAL_SPEC or _two_tone(color, spec):
        return False
    colored = hi - min(spec) > 0.25 * hi
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]  # noqa: E731
    return colored or lum(spec) > 2.0 * lum(color)


def _dark_chrome(color: list[float], spec: list[float]) -> bool:
    """A paint for a metal layer that is all shine: pure black under a gray brighter than
    gloss (the Idris Ironcore's hull, dark steel in the game)."""
    hi = max(spec)
    return max(color) < 0.001 and hi > PLAIN_SPEC[1] and hi - min(spec) < 0.25 * hi


def _saturation(c: list[float]) -> float:
    """How strongly colored a linear rgb is: 0 gray, 1 pure."""
    hi = max(c)
    return (hi - min(c)) / hi if hi > 0 else 0.0


def _ramp(v: float, start: float, end: float) -> float:
    return max(0.0, min(1.0, (v - start) / (end - start)))


def _pure_shine(color: list[float], spec: list[float]) -> float:
    """How far a shine of one pure color lies over a tint with none (black, near black gray)."""
    gray = 1.0 - _ramp(_saturation(color), 0.1, 0.3) if max(color) > 0.003 else 1.0
    return gray * _ramp(_saturation(spec), 0.72, 0.8) * _ramp(max(spec), 0.025, 0.035) * (1.0 - _ramp(max(color), 0.0155, 0.018))


def _two_tone(color: list[float], spec: list[float]) -> bool:
    """Whether a colored paint shines in quite another color: the blue Stingray Marina has a
    gold sheen on top. Its tint is the paint, the other color only shows in highlights."""
    size = lambda c: max(sum(v * v for v in c) ** 0.5, 1e-9)  # noqa: E731
    return max(color) >= 0.04 and 0.1 < max(spec) <= 0.5 and min(_saturation(color), _saturation(spec)) > 0.4 \
        and sum(c * s for c, s in zip(color, spec)) < 0.7 * size(color) * size(spec)


def _set_gloss(doc: dict, m: dict, color: list[float], spec: list[float]) -> None:
    """Give a two-tone paint the color of its highlights. It has to be smooth for them to
    show as such, not as a haze over the paint."""
    if _two_tone(color, spec):
        pbr = m["pbrMetallicRoughness"]
        pbr["roughnessFactor"] = min(float(pbr.get("roughnessFactor", 1.0)), 0.4)
        m.setdefault("extensions", {})["KHR_materials_specular"] = {"specularColorFactor": [v * GLOSS_LIGHT / 0.04 for v in spec]}
        _use_extension(doc, "KHR_materials_specular")


def _finish_color(color: list[float], spec: list[float]) -> list[float]:
    """What a paint looks like, its tint and its shine together. Many finishes keep their
    color in the shine: gold is dark brown under gold, the blue of the RSI Blue Black Red
    is black under a blue. A bright tint covers its shine (the Constellation Taurus stays
    yellow under its gray gloss). In between, the tint says which color it is and the shine
    how bright, unless the shine is much the stronger color of the two (the Syulen's
    bronze over gray): the Sabre Firebird Wikelo's tan is a brown under white, and the
    Meteor Wikelo Sneak's silver a gray under a pale mint."""
    if _two_tone(color, spec):
        return list(color)
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]  # noqa: E731
    hi = max(spec)
    dark = max(0.0, 1.0 - max(color) / SHINE_TINT)
    if _metal_paint(color, spec):
        out = [s + c * dark for c, s in zip(color, spec)]
    elif hi > 0.0:
        colored = min(1.0, (hi - min(spec)) / (0.4 * hi))
        # (a pure color shows sooner than a muted one: the Constellation Emerald's green)
        low = PLAIN_SPEC[0] - 0.01 * _ramp(_saturation(spec), 0.7, 0.85)
        plain = PLAIN_SPEC[1] + (low - PLAIN_SPEC[1]) * colored
        share = max(0.0, 1.0 - plain / hi) * dark
        # over black there is nothing else to see: just past plain gloss it is bare steel
        # (the gray hull of the Constellation Mk V Centaurus, 0.18)
        share = max(share, _ramp(hi, *STEEL_SPEC) * (1.0 - _ramp(max(color), 0.003, 0.02)))
        # a dark gray under a shine with a cast of its own shows all of that too (the blue
        # gray patches of the Hornet's Silver Bluesilver camo); black stays black
        cast = colored * (1.0 - _ramp(_saturation(color), 0.1, 0.3)) * (1.0 - _ramp(_saturation(spec), 0.6, 0.9))
        share = max(share, cast * _ramp(hi, 0.05, PLAIN_SPEC[0]) * _ramp(max(color), 0.01, 0.02) * dark)
        # a pure color over black or a near black gray is the paint, however faint: the gold
        # brown of the Best in Show 2955 ships, the Emerald's green, the Luminary's red trims
        pure = _pure_shine(color, spec)
        # a near black under a faint shine of its very own color: gloss has no color, so that
        # is the paint (the sea green of Alliance Aid, which came out almost black)
        size = lambda c: max(sum(v * v for v in c) ** 0.5, 1e-9)  # noqa: E731
        same = sum(c * s for c, s in zip(color, spec)) / (size(color) * size(spec))
        # (or nearly its own: the Luminary's teal)
        near = _ramp(same, 0.9, 0.95) * (1.0 - _ramp(same, 0.9985, 0.9995)) * _ramp(hi, 0.025, 0.03) \
            * min(_ramp(_saturation(c), 0.8, 0.9) for c in (color, spec)) * (1.0 - _ramp(max(color), 0.042, 0.05))
        lift, pure = (1.5 if near > pure else 9.0), max(pure, near)      # (a dark red stays one)
        share = max(share, pure)
        share = max(share, _ramp(same, 0.985, 0.995) * _ramp(_saturation(color), 0.3, 0.5) * _ramp(hi, 0.045, 0.05)
                    * (1.0 - _ramp(hi, 0.06, PLAIN_SPEC[0])) * (1.0 - _ramp(max(color), 0.01, 0.02)))
        out = [c + s * share for c, s in zip(color, spec)]
        if pure > 0.0:
            out = [v * (1.0 + pure * min(max(1.0, PURE_LIGHT / lum(out)), lift) - pure) for v in out]
    else:
        return list(color)
    top = max(1.0, *out)
    out = [v / top for v in out]
    sat = _saturation(color)
    own = _ramp(max(color), *TINT_RULES) * (1.0 - _ramp(_saturation(spec) - sat, 0.3, 0.6))
    if own > 0.0 and out != list(color):
        hue = [c + TINT_SHINE * s for c, s in zip(color, spec)]
        # a strong color doesn't get as light as silver: past this it would wash out
        most = 1.0 - (1.0 - COLOR_LIGHT) * _ramp(sat, 0.0, 0.3)
        k = max(1.0, min(lum(out) / lum(hue), most / max(hue)))     # never darker than its tint
        out = [min(1.0, o + (h * k - o) * own) for o, h in zip(out, hue)]
    return out


def _tinted_chrome(sm: dict | None) -> list[float] | None:
    """The color of a white chrome layer toned down on purpose: the material's own shine is
    the same gray as the layer's tint (the lattice around the Prowler's cockpit, dark steel
    in the game and white without this). None for other panels."""
    layer = ((sm or {}).get("layer_manifest") or [{}])[0]
    tint, spec = _layer_tint(sm), _layer_spec(sm)
    own = next((a.get("value") for a in (sm or {}).get("authored_attributes") or [] if a.get("name") == "Specular"), None)
    try:
        own = [float(v) for v in str(own).split(",")]
        black = max(float(v) for v in layer["layer_snapshot"]["diffuse"][:3]) < 0.01
    except (KeyError, TypeError, ValueError):
        return None
    if not black or not tint or not spec or min(spec) < 0.9 or len(own) != 3 or not 0.05 < max(tint) < 0.9:
        return None
    return list(tint) if max(abs(a - b) for a, b in zip(own, tint)) < 0.005 else None


def _layer_spec(sm: dict | None) -> list[float] | None:
    """The main layer's spec color (linear rgb): what bare metal shows."""
    layers = (sm or {}).get("layer_manifest") or []
    spec = ((layers[0].get("layer_snapshot") or {}).get("specular")) if layers else None
    try:
        return [float(v) for v in spec][:3] if spec and len(spec) >= 3 else None
    except (TypeError, ValueError):
        return None


def _layer_tint(sm: dict | None) -> list[float] | None:
    """The main layer's own TintColor (linear rgb) when the layer takes no palette entry:
    a livery can recolor such panels directly (the Railen White Grey Gold whitens its
    dark hull panels this way)."""
    layers = (sm or {}).get("layer_manifest") or []
    if not layers:
        return None
    attrs = {a.get("name"): a.get("value") for a in layers[0].get("authored_attributes") or []}
    if str(attrs.get("PaletteTint", "0")).strip() not in ("0", ""):
        return None
    try:
        rgb = [float(v) for v in str(attrs.get("TintColor") or "").split(",")]
    except ValueError:
        return None
    if len(rgb) != 3:
        return None
    # a black layer with no picture has that in its own Diffuse, the tint only scales it (the
    # Cyclone's carbon fiber panels are near black under a light gray)
    own = (layers[0].get("layer_snapshot") or {}).get("diffuse")
    if own and len(own) >= 3 and 0.0 < max(own) < 0.05 and not layers[0].get("diffuse_export_path") and not _bare_metal(sm):
        rgb = [c * float(d) for c, d in zip(rgb, own)]
    return rgb


def _unseen_decal(sm: dict | None) -> bool:
    """Whether the game draws a decal at opacity 0: the Cyclone's sponsor logos and number,
    which only the racing models turn on."""
    sm = sm or {}
    mask = sm.get("decoded_feature_flags") or sm.get("decoded_string_gen_mask") or {}
    attrs = {a.get("name") for a in sm.get("authored_attributes") or []}
    return bool(mask.get("has_decal") and attrs) and "Opacity" not in attrs


def _palette_layer_tint(sm: dict | None) -> list[float]:
    """The main layer's TintColor when it takes a palette entry (the game multiplies the
    two); white when there is none."""
    layers = (sm or {}).get("layer_manifest") or []
    if layers:
        attrs = {a.get("name"): a.get("value") for a in layers[0].get("authored_attributes") or []}
        try:
            rgb = [float(v) for v in str(attrs.get("TintColor") or "").split(",")]
            if len(rgb) == 3 and all(0.0 <= v <= 1.0 for v in rgb):
                return rgb
        except ValueError:
            pass
    return [1.0, 1.0, 1.0]


def mounted_items(doc: dict) -> set[str]:
    """Names of the items mounted on hardpoints (the hardpoints' children)."""
    nodes = doc.get("nodes", [])
    return {nodes[c].get("name") or "" for nd in nodes if (nd.get("name") or "").lower().startswith("hardpoint_")
            for c in nd.get("children", [])} - {""}


def own_paint_items(install: Install, doc: dict, paint: str, swap: bool = False) -> set[str]:
    """The mounted items that skip the hull's livery: everything but the doors (hull
    panels that open: the Idris's hangar doors carry the camo and the shark's mouth),
    and any door whose own record has a geometry entry for this paint. In the game the
    Sharktooth's railgun, torpedo rack and turrets wear their own material in its
    colors. With a paint that swaps the material (swap) it's the other way around: an item
    that lists the paint wears it like the hull."""
    tag = re.compile(r'"Tags"\s*:\s*"(?:[^"]*\s)?' + re.escape(paint) + r'(?:\s[^"]*)?"')
    found = set()
    con = catalog.connect(install)
    try:
        for name in mounted_items(doc):
            row = con.execute("SELECT record_path FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1", (name,)).fetchone()
            rel = (row[0] if row else "") or ""
            door = "/doors/" in rel.replace("\\", "/").lower() or name.lower().startswith("door_")
            if not door and not swap:
                found.add(name)
                continue
            try:
                listed = bool(rel) and bool(tag.search((_records(install) / rel).read_text(encoding="utf-8")))
            except OSError:
                listed = False
            if (not door and not listed) if swap else listed:
                found.add(name)
    finally:
        con.close()
    return found


def _split_mounted_materials(doc: dict, prefix: str | tuple[str, ...], items: set[str]) -> set[int]:
    """Give the parts of the named mounted items that use the hull's materials their own
    copies of them, so the hull's livery can skip them. Returns the copies' indices."""
    nodes, meshes, mats = doc.get("nodes", []), doc.get("meshes", []), doc.get("materials", [])
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}

    def mounted(i):
        seen = set()
        while i in parent and i not in seen:
            seen.add(i)
            p = parent[i]
            if (nodes[p].get("name") or "").lower().startswith("hardpoint_"):
                return (nodes[i].get("name") or "") in items
            i = p
        return False
    users: dict[int, set] = {}
    for i, nd in enumerate(nodes):
        if "mesh" in nd:
            users.setdefault(nd["mesh"], set()).add(mounted(i))
    copies: dict[int, int] = {}
    for mesh_i, kinds in users.items():
        if kinds != {True} or mesh_i >= len(meshes):
            continue          # hull meshes, and meshes the hull shares with a mount, stay
        for prim in meshes[mesh_i].get("primitives", []):
            k = prim.get("material")
            if k is None or not (mats[k].get("name") or "").lower().startswith(prefix):
                continue
            if k not in copies:
                copy = json.loads(json.dumps(mats[k]))
                copy["name"] = (copy.get("name") or "") + "_mounted"
                copies[k] = len(mats)
                mats.append(copy)
            prim["material"] = copies[k]
    return set(copies.values())


def _use_extension(doc: dict, name: str) -> None:
    used = doc.setdefault("extensionsUsed", [])
    if name not in used:
        used.append(name)


def _rgb_param(sm: dict, name: str) -> list[float] | None:
    v = (sm.get("public_params") or {}).get(name)
    try:
        rgb = [float(x) for x in str(v).split(",")]
    except (TypeError, ValueError):
        return None
    return rgb if len(rgb) == 3 else None


def _stencil_specs(sm: dict):
    """(colors per stencil channel, opacity) when the stencil marks colored specular
    flecks rather than darker paint (StencilTintOverride 0 with spec colors: the Railen's
    pink, teal or grey sparkle); None otherwise. One that only repeats plain paint's gloss,
    or is no brighter than the stencil's own color, marks paint in that color: the white
    and blue of the Golem's stripes, the Hull B's black."""
    if _param(sm, "StencilTintOverride", 1) != 0:
        return None
    c1, c2 = _rgb_param(sm, "StencilSpecularColor"), _rgb_param(sm, "StencilSpecularColor2")
    if not c1:
        return None
    own = _rgb_param(sm, "StencilDiffuseColor")
    if own and (max(c1) <= max(PLAIN_GLOSS, *own) or max(own) > 0.1):   # (the Stingray Marina's copper stripes)
        return None
    return [c1, c2 or c1], max(0.0, min(1.0, _param(sm, "StencilOpacity", 1.0)))


def _stencil_shine(sm: dict) -> list[list[float]] | None:
    """The shine a tint-override stencil adds in its red, green and blue areas under an
    iridescent sheen; None without one. The teal and purple of the Harmony paints and the
    blue of the 600i's Best in Show are near black without it. Plain gloss adds nothing."""
    if _param(sm, "IridescenceStrength", 0.0) <= 0 or not _texture(sm, "iridescence", "TexSlot10"):
        return None
    shine = [_rgb_param(sm, f"StencilSpecularColor{k}") or [0.0] * 3 for k in ("", 2, 3)]
    shine = [c if max(c) > PLAIN_GLOSS else [0.0] * 3 for c in shine]
    return shine if any(max(c) > 0 for c in shine) else None


def _stencil_colors(sm: dict, pal: dict, borrowed: bool = False) -> list[list[float]]:
    """The colors a tint-override stencil paints in its red, green and blue areas.
    StencilTintOverride 1 takes the palette's three paints, 2 its three decal colors: the
    Meteor PYAM Exec's camo is black, olive and dark green, its tertiary paint the yellow
    of the trims. Either way they replace the material's StencilDiffuseColors, which are
    leftovers there (the Hornet's desert camo carries three near blacks).

    White is what a decal color nobody set holds. A palette with three of them gets its
    paints instead, and so does one with any when the stencil is `borrowed`: the ship's
    stock camo under a paint made without it (the gear doors of the F7A Mk II's paints).
    A paint's own stencil keeps its white. A paint shows its shine, as on the panels: a
    metallic one's tint is black (the Tiburon's grey white silver)."""
    decal = pal.get("decal") or []
    shine = _stencil_shine(sm) or [[0.0] * 3] * 3
    lit = lambda cs: [[min(1.0, v + s) for v, s in zip(c, x)] if max(x) > max(c) else list(c)  # noqa: E731
                      for c, x in zip(cs, shine)]
    is_set = [min(c) < 1.0 for c in decal]
    if _param(sm, "StencilTintOverride", 1) >= 2 and (all(is_set) if borrowed else any(is_set)) and decal:
        return lit(decal)
    spec = pal.get("spec") or {}
    return lit([_finish_color(pal[ch], spec[ch]) if ch in spec else list(pal[ch]) for ch in CHANNELS])


def _stencil_paints(sm: dict | None) -> list[list[float]] | None:
    """The colors a stencil with colors of its own paints in its red, green and blue
    areas (StencilTintOverride 0 with StencilDiffuseColor: the Guardian MX Wikelo War's
    digital camo); None for the other kinds of stencil."""
    if not sm or _param(sm, "StencilTintOverride", 1) != 0 or _stencil_specs(sm):
        return None
    c1 = _rgb_param(sm, "StencilDiffuseColor")
    if not c1:
        return None
    return [c1] + [c for c in (_rgb_param(sm, f"StencilDiffuseColor{k}") for k in (2, 3)) if c]


# A camo's colors are stored for the game's strong lights and automatic exposure: the
# Wikelo War's tan is rgb 47 50 41, near black in a viewer or in filament. Camos whose
# lightest color is darker than this are brought up toward it, the darker the more (the
# strength was measured against an in-game picture of the Wikelo War).
CAMO_LIGHT = 0.32


def camo_colors(colors: list[list[float]]) -> list[list[float]]:
    """A camo's colors (linear) bright enough to tell apart, all by the same factor."""
    top = max((v for c in colors for v in c), default=0.0)
    k = (CAMO_LIGHT / top) ** 0.5 if 0.0 < top < CAMO_LIGHT else 1.0
    return [[v * k for v in c] for c in colors]


def _stencil_opacity(sm: dict) -> float:
    """How much of a stencil shows. Under an iridescent finish it shapes the sheen too, so
    even one of 1 or 2% is easy to see in the game: the fine rings all over the Wikelo
    Meteor and Wolf. Elsewhere so faint a stencil is as good as invisible (the Aurora's)."""
    v = max(0.0, min(1.0, _param(sm, "StencilOpacity", 1.0)))
    return max(v, SHEEN_STENCIL) if v > 0 and _param(sm, "IridescenceStrength", 0.0) > 0 else v


def _shares_surface(w) -> bool:
    """Whether a stencil's channels share out the whole surface between them: a camo."""
    import numpy as np
    return w.shape[2] > 1 and float((np.abs(w.sum(axis=2) - 1) < 0.25).mean()) > 0.8


def stencil_camo(mask_png: Path, base: list[float], colors: list[list[float]], opacity: float,
                 tiling: float = 1.0) -> bytes | None:
    """Base color image for a stencil with its own colors: each channel's areas in its
    color, the panel's paint where none is marked. A channel flat all over marks nothing,
    unless it is full: then its color is the ground the others lie on (the Nova's tan,
    under its green and near black)."""
    import numpy as np
    try:
        a = _stencil_pixels(mask_png)
    except (OSError, ValueError):
        return None
    used = [c for c in range(len(colors)) if np.ptp(a[..., c]) >= 0.02]
    if not used:
        return None
    w = a[..., used]
    ground = [c for c in range(len(colors)) if a[..., c].min() > 0.98]
    if ground and not _shares_surface(w):
        a = _crisp(a, max(1, min(4, 2048 // max(a.shape[:2]))))
        col = np.ones(a.shape[:2] + (3,)) * np.asarray(base[:3])
        for c in [ground[-1], *reversed(used)]:
            m = (a[..., c] * opacity)[..., None]
            col = col * (1 - m) + np.asarray(colors[c][:3]) * m
        return _pattern_png(col, tiling)
    if _shares_surface(w):
        # a camo: each spot is one color, with sharp edges; the image alone is small and blurs into clouds up close
        w = _crisp_share(w, max(1, min(4, 2048 // max(w.shape[:2]))))
    else:
        w = paintlook.cut(w)
    w = w / np.maximum(w.sum(axis=2, keepdims=True), 1.0) * opacity
    col = w @ np.asarray([colors[c][:3] for c in used]) + (1 - w.sum(axis=2, keepdims=True)) * np.asarray(base[:3])
    return _pattern_png(col, tiling)


def stencil_palette(mask_png: Path, base: list[float], colors: list[list[float]], opacity: float,
                    tiling: float = 1.0, layered: bool = False) -> bytes | None:
    """Base color image for a tint-override stencil.

    A camo "generator" stencil (blue marks the camo, green its pattern inside the blue:
    the Idris Sharktooth) paints the camo in its blue color, near black on the Sharktooth,
    and the pattern part way back toward the panel's own color: the dark grey hull with
    lighter grey tiger stripes the game shows. Its red only edges the camo and paints
    nothing. A camo whose channels share out the whole surface is drawn like one with its
    own colors, and brought up like one when it is lighter than the panel's paint (the
    Meteor PYAM Exec's); a darker one keeps its place under the hull's color (the
    Nightbreak greys). Other stencils lay each channel's areas in its color, blue first
    and red on top, and so does any that is `layered` for sure (each area has a shine of its
    own). A channel flat all over marks nothing."""
    import numpy as np
    try:
        a = _stencil_pixels(mask_png)
    except (OSError, ValueError):
        return None
    generator = not layered and _generator_stencil(a)
    used = [c for c in range(len(colors)) if np.ptp(a[..., c]) >= 0.02]
    if not generator and _shares_surface(a[..., used]):
        lighter = max(max(colors[c][:3]) for c in used) > max(base[:3])
        return stencil_camo(mask_png, base, camo_colors(colors) if lighter else colors, opacity, tiling)
    if generator:
        a = _crisp(a, 4)
    else:
        a = paintlook.cut(a)
    col = np.ones(a.shape[:2] + (3,)) * np.asarray(base[:3])
    if generator:
        blue, green = (a[..., 2] * opacity)[..., None], a[..., 1:2] * a[..., 2:3]
        dark = np.asarray(colors[2][:3])
        # neutral grey stripes: the panel's brightness, not its beige
        lum = float(np.dot(np.asarray(base[:3]), [0.2126, 0.7152, 0.0722]))
        light = dark + (lum - dark) * CAMO_PATTERN_LIFT
        col = col * (1 - blue) + dark * blue
        col = col * (1 - green) + light * green
        colors = []
    for c in reversed(range(len(colors))):
        ch = a[..., c]
        if ch.max() - ch.min() < 0.02:
            continue
        w = (ch * opacity)[..., None]
        col = col * (1 - w) + np.asarray(colors[c][:3]) * w
    return _pattern_png(col, tiling)


# how far a generator stencil's pattern lifts the camo back toward the panel color
CAMO_PATTERN_LIFT = 0.15


def _crisp(a, scale: int):
    """The stencil enlarged `scale` times with its soft edges tightened: a camo mask is
    sharp-edged, but 1024 pixels across a 240 m hull blur into a smear up close."""
    import numpy as np
    from PIL import Image
    h, w = a.shape[:2]
    out = np.empty((h * scale, w * scale, a.shape[2]))
    for c in range(a.shape[2]):
        ch = Image.fromarray((a[..., c] * 255).astype(np.uint8)).resize((w * scale, h * scale), Image.BICUBIC)
        x = np.clip((np.asarray(ch, float) / 255.0 - 0.52) / 0.1, 0, 1)
        out[..., c] = x * x * (3 - 2 * x)          # smoothstep around the middle
    return out


def _crisp_share(w, scale: int):
    """Channel weights enlarged `scale` times, each spot given to its strongest channel
    (a narrow blend is left along the edges)."""
    import numpy as np
    from PIL import Image
    h, n = w.shape[0] * scale, w.shape[1] * scale
    big = np.stack([np.asarray(Image.fromarray((w[..., c] * 255).astype(np.uint8)).resize((n, h), Image.BICUBIC),
                               np.float32) / 255.0 for c in range(w.shape[2])], axis=2)
    lead = np.clip((big - big.max(axis=2, keepdims=True)) / 0.1 + 1, 0, 1)
    return lead / lead.sum(axis=2, keepdims=True)


def _generator_stencil(a) -> bool:
    """Whether a stencil marks its camo in blue with the pattern in green inside it (the
    Idris Sharktooth's): both channels vary and nearly all the green lies on blue."""
    import numpy as np
    b, g = a[..., 2], a[..., 1]
    if np.ptp(b) < 0.02 or np.ptp(g) < 0.02:
        return False
    green = g > 0.5
    return bool(green.any()) and float((green & (b > 0.5)).sum()) / float(green.sum()) > 0.95


def stencil_flecks(mask_png: Path, base: list[float], colors: list[list[float]], opacity: float):
    """Base color and metal/roughness images for a fleck stencil: the paint, with the
    stencil's first two channels' areas in their spec colors as polished metal."""
    import io

    import numpy as np
    from PIL import Image
    try:
        a = _stencil_pixels(mask_png)
    except (OSError, ValueError):
        return None, None
    a = paintlook.cut(a)
    col = np.ones(a.shape[:2] + (3,)) * np.asarray(base[:3])
    metal = np.zeros(a.shape[:2])
    for c, rgb in enumerate(colors[:2]):
        ch = a[..., c]
        if ch.max() - ch.min() < 0.02:
            continue
        w = (ch * opacity)[..., None]
        col = col * (1 - w) + np.asarray(rgb) * w
        metal = np.maximum(metal, ch * opacity)

    def png(lin, mode):
        srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 0, 1), 1 / 2.4) - 0.055)
        buf = io.BytesIO()
        Image.fromarray((np.clip(srgb, 0, 1) * 255).round().astype("uint8"), mode).save(buf, "PNG")
        return buf.getvalue()
    mr = np.zeros(a.shape[:2] + (3,))
    mr[..., 1] = 0.55 - 0.35 * metal      # roughness: the flecks polished
    mr[..., 2] = metal                    # metalness
    buf = io.BytesIO()
    Image.fromarray((mr * 255).round().astype("uint8"), "RGB").save(buf, "PNG")   # linear data
    return png(col, "RGB"), buf.getvalue()


def _metal_color(color: list[float], spec: list[float]) -> list[float]:
    """What a paint looks like on a layer of bare metal: its shine. A faint shine of a pure
    color over a tint of the same is no dark mirror but the paint itself, polished: the
    Luminary ships are a bright teal in the game."""
    hi = max(spec)
    if hi <= 0.0 or max(color) <= 0.003:
        return list(spec)
    size = lambda c: max(sum(v * v for v in c) ** 0.5, 1e-9)  # noqa: E731
    same = sum(c * s for c, s in zip(color, spec)) / (size(color) * size(spec))
    pure = min(_ramp(_saturation(c), 0.8, 0.9) for c in (color, spec)) * _ramp(same, 0.9, 0.95) \
        * _ramp(hi, 0.02, 0.025) * (1.0 - _ramp(hi, 0.06, 0.1))
    both = [c + s for c, s in zip(color, spec)]
    light = max(1.0, METAL_LIGHT / (0.2126 * both[0] + 0.7152 * both[1] + 0.0722 * both[2]))
    return [s + (min(1.0, b * light) - s) * pure for s, b in zip(spec, both)]


def _set_paint(pbr: dict, color: list[float], spec: list[float] | None, metal: bool = False) -> None:
    base = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
    alpha = base[3] if len(base) > 3 else 1.0
    if spec and metal:
        pbr["baseColorFactor"] = [*_metal_color(color, spec), alpha]
    else:
        pbr["baseColorFactor"] = [*(_finish_color(color, spec) if spec else color), alpha]
    if spec and (metal or _metal_paint(color, spec)):
        pbr["metallicFactor"] = 1.0


# how much of its own shine a layer shows where the palette's stays off it (by eye, against
# in-game pictures of four Asgard paints)
OWN_SHINE = 0.25
# a base color texture darker than this (mean linear luminance) has a dark tint baked in
DARK_TEXTURE = 0.2
# how close (of 1) a part's picture is to its own map times the stock paint to hold that paint
BAKED_TINT = 0.015


def _dull_sheen(png: Path) -> bool:
    """Whether a sheen's gradient image is close to gray: the Wikelo War's only turns its
    cream a shade cooler."""
    import numpy as np
    from PIL import Image
    try:
        a = np.asarray(Image.open(png).convert("RGB"), float) / 255.0
    except (OSError, ValueError):
        return False
    return float((a.max(axis=2) - a.min(axis=2)).mean()) < SHEEN_COLOR


def _sheen_colors(png: Path) -> dict:
    """A sheen's gradient image, small enough to ride along in the material: which color the
    paint takes at which angle (bottom right is seen head on, top left at a slant; middle
    gray leaves the paint as it is). The viewer draws it (sheen in viewer.js)."""
    import base64

    from PIL import Image
    img = Image.open(png).convert("RGB").resize((16, 16), Image.BOX)
    return {"size": 16, "rgb": base64.b64encode(img.tobytes()).decode()}


def _own_map(sm: dict | None) -> str | None:
    """The color map a submaterial's main layer (or the panel itself) brings along."""
    layer = ((sm or {}).get("layer_manifest") or [{}])[0]
    return next((t["export_path"] for t in layer.get("texture_slots") or []
                 if t.get("role") == "base_color" and t.get("export_path")), None) or _texture(sm, "base_color", "TexSlot1")


def _dark_by_itself(sm: dict | None, root: Path | None, cache: dict) -> bool:
    """Whether a submaterial's own color map is dark before any tint: engine pipes, trims
    and the structure behind the panels. The export multiplies the tint into the map, so a
    light panel with a dark tint looks just as dark there; only the map itself can tell."""
    import numpy as np
    from PIL import Image
    rel = _own_map(sm)
    if blendpaint.layered(sm):
        rel = _texture_file(sm, "TexSlot9") or rel      # the picture the export shows there
    if root is None or not rel:
        return False
    if rel not in cache:
        try:
            a = np.asarray(Image.open(root / rel).convert("RGB"), float) / 255.0
        except (OSError, ValueError):
            cache[rel] = False
        else:
            lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
            cache[rel] = float((lin @ np.array([0.2126, 0.7152, 0.0722])).mean()) < DARK_TEXTURE
    return cache[rel]


def _plain_pictures(doc: dict, bin_: bytes, root: Path | None, hull: tuple[str, ...]) -> tuple[bytes, int]:
    """Take the stock paint out of the pictures of painted parts. The export multiplies the
    palette color into the picture of some parts (the Asgard's side doors and missile pod)
    and gives it as the color as well, so a light one showed twice: tan squared, an olive
    green, whatever the paint. hull: its material files, whose dark pictures
    _neutral_base_texture lifts. Returns (binary, pictures changed)."""
    import io

    import numpy as np
    from PIL import Image
    files = _sidecars(root) if root is not None else {}
    subs: dict[str, dict] = {}
    made: dict = {}
    n = 0

    def pixels(src):
        a = np.asarray(Image.open(src).convert("RGB"), float) / 255.0
        return a, a.reshape(-1, 3).mean(axis=0)

    for m in doc.get("materials", []):
        ex, pbr = m.get("extras") or {}, m.get("pbrMetallicRoughness") or {}
        t, color = pbr.get("baseColorTexture"), (pbr.get("baseColorFactor") or [1.0] * 3)[:3]
        if ex.get("palette_tint") not in (1, 2, 3) or not t or m.get("alphaMode", "OPAQUE") != "OPAQUE" \
                or min(color) <= 0 or min(color) > 0.95:
            continue
        stem = (m.get("name") or "").lower().split("_mtl_")[0]
        if stem in files and stem not in subs:
            subs[stem] = _submaterials(files[stem])
        rel = _own_map(subs[stem].get(_sub_key(m, subs[stem]))) if stem in subs else None
        key = (t.get("index"), tuple(round(c, 4) for c in color), rel)
        if key not in made:
            made[key] = None
            try:
                view = doc["bufferViews"][doc["images"][doc["textures"][t["index"]]["source"]]["bufferView"]]
                off = view.get("byteOffset", 0)
                a, seen = pixels(io.BytesIO(bin_[off:off + view["byteLength"]]))
                own = pixels(root / rel)[1] if rel and (root / rel).is_file() else None
            except (KeyError, IndexError, OSError, ValueError):
                continue
            tint = np.asarray(color)
            lin = np.where(seen <= 0.04045, seen / 12.92, ((seen + 0.055) / 1.055) ** 2.4)
            if stem in hull and float(lin @ np.array([0.2126, 0.7152, 0.0722])) < DARK_TEXTURE:
                continue
            flat = float(np.ptp(a, axis=(0, 1)).max()) < BAKED_TINT
            if own is None and not flat:
                continue
            base = own if own is not None else np.ones(3)
            share = seen / np.maximum(base, 1e-3)
            spread = lambda v: float(v.max() / max(v.min(), 1e-3)) - 1.0  # noqa: E731
            if (abs(seen - base * tint) < BAKED_TINT).all() and (abs(seen - base) > 2 * BAKED_TINT).any():
                png = (root / rel).read_bytes() if own is not None else None
            elif own is not None and min(color) > 0.1 and spread(tint) > 0.05 and spread(share / tint) < spread(share) / 2:
                png = None      # wear darkened it as well: only the color comes out
            else:
                continue
            if png is None:
                buf = io.BytesIO()
                Image.fromarray((np.clip(a / tint, 0, 1) * 255).round().astype("uint8"), "RGB").save(buf, "PNG")
                png = buf.getvalue()
            bin_, made[key] = _add_texture(doc, bin_, png)
        if made[key] is not None:
            pbr["baseColorTexture"] = {**t, "index": made[key]}
            n += 1
    return bin_, n


def _neutral_base_texture(doc: dict, bin_: bytes, pbr: dict, cache: dict) -> bytes:
    """Point pbr at a neutral copy of its base color texture when that texture is dark
    (the panel detail kept, brightness lifted to about 0.85): the paint color then shows."""
    import io

    import numpy as np
    from PIL import Image
    t = pbr.get("baseColorTexture")
    if not t or "index" not in t:
        return bin_
    ti = t["index"]
    if ti not in cache:
        cache[ti] = None
        try:
            img = doc["images"][doc["textures"][ti]["source"]]
            view = doc["bufferViews"][img["bufferView"]]
            off = view.get("byteOffset", 0)
            src = Image.open(io.BytesIO(bin_[off:off + view["byteLength"]]))
            holes = src.convert("RGBA").getchannel("A") if "A" in src.getbands() or "transparency" in src.info else None
            a = np.asarray(src.convert("RGB"), float) / 255.0
        except (KeyError, IndexError, OSError, ValueError):
            return bin_
        lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
        lum = lin @ np.array([0.2126, 0.7152, 0.0722])
        mean = float(lum.mean())
        if mean < DARK_TEXTURE:
            g = np.clip(lum / max(mean, 1e-4) * 0.85, 0, 1)
            s = np.where(g <= 0.0031308, g * 12.92, 1.055 * np.power(g, 1 / 2.4) - 0.055)
            buf = io.BytesIO()
            flat = Image.fromarray((s * 255).round().astype("uint8"), "L").convert("RGB")
            if holes is not None:
                flat.putalpha(holes)    # a grille stays see-through between its bars
            flat.save(buf, "PNG")
            bin_, cache[ti] = _add_texture(doc, bin_, buf.getvalue())
    if cache[ti] is not None:
        pbr["baseColorTexture"] = {**t, "index": cache[ti]}
    return bin_


def _tiled(pbr: dict, scale: float) -> None:
    """Repeat a material's picture this many times instead of what the export says."""
    t = {**pbr["baseColorTexture"]}
    exts = {k: v for k, v in (t.pop("extensions", None) or {}).items() if k != "KHR_texture_transform"}
    if abs(scale - 1.0) > 1e-6:
        exts["KHR_texture_transform"] = {"scale": [scale, scale]}
    pbr["baseColorTexture"] = {**t, "extensions": exts} if exts else t


def _glossy_paint(doc: dict, bin_: bytes, mi: int, sm: dict, root: Path | None) -> tuple[bool, bytes]:
    """Give a glossy painted part that the game's files mark as metal its picture and color
    back (see blendpaint.glossy_paint). Returns (done, binary)."""
    look = blendpaint.glossy_paint(sm) if root is not None and _channel(sm) is None \
        and _bare_metal(sm) and not _filler_metal(sm) else None
    if look is None:
        return False, bin_
    color, rel, scale = look
    if rel and not (root / rel).is_file():
        return False, bin_
    m = doc["materials"][mi]
    pbr = m["pbrMetallicRoughness"]
    if rel and "baseColorTexture" in pbr:
        # (the export's copy is darkened already)
        bin_, ti = _add_texture(doc, bin_, (root / rel).read_bytes())
        pbr["baseColorTexture"] = {**pbr["baseColorTexture"], "index": ti}
        _tiled(pbr, scale)
        if scale != 1.0:
            _use_extension(doc, "KHR_texture_transform")
    else:
        pbr.pop("baseColorTexture", None)
        if rel:         # a print's model has no images: the color the parts show of it
            at = blendpaint.spots(doc, bin_, mi)
            seen = blendpaint.average_seen(root, rel, None if at is None else at * scale)
            color = [c * v for c, v in zip(color, seen)]
    (m.get("extras") or {}).pop(models.TONE, None)
    pbr["baseColorFactor"], pbr["metallicFactor"] = [*color, 1.0], 0.0
    pbr.pop("metallicRoughnessTexture", None)
    return True, bin_


def _sidecars(root: Path) -> dict[str, Path]:
    """Every material sidecar in the package by its material file's name, lower case."""
    files: dict[str, Path] = {}
    for f in sorted(root.rglob("*.materials.json")):
        files.setdefault(re.sub(r"_TEX\d+\.materials$", "", f.stem, flags=re.I).lower(), f)
    return files


def _mounted_gloss(doc: dict, bin_: bytes, root: Path, hull: tuple[str, ...]) -> tuple[bytes, int]:
    """_glossy_paint for the parts in other material files than the hull's (the ROC-DS
    wears some of the ROC's)."""
    files = _sidecars(root)
    subs: dict[str, dict] = {}
    n = 0
    for mi, m in enumerate(doc.get("materials", [])):
        stem = (m.get("name") or "").lower().split("_mtl_")[0]
        if stem in hull or stem not in files or m.get("alphaMode", "OPAQUE") != "OPAQUE":
            continue
        if stem not in subs:
            subs[stem] = _submaterials(files[stem])
        sm = subs[stem].get(_sub_key(m, subs[stem]))
        if sm:
            done, bin_ = _glossy_paint(doc, bin_, mi, sm, root)
            n += done
    return bin_, n


# the picture an emblem decal asks for: the palette's own
PALETTE_EMBLEM = "$tintpalettedecal"
EMBLEM_PX = 1024


def _emblem_file(pkg: Path, source: str) -> str | None:
    """A palette's emblem picture in the paint package, by the game's name for it."""
    want = source.replace("\\", "/").lower().removeprefix("data/")
    if not want:
        return None
    for p in _json(pkg / "palettes.json").get("palettes") or []:
        d = p.get("decal") or {}
        if str(d.get("source_path") or "").replace("\\", "/").lower().removeprefix("data/") == want and d.get("export_path"):
            return d["export_path"]
    return None


def emblem_png(mask_png: Path, colors: list[list[float]], light: float = 1.0) -> bytes | None:
    """An emblem in the palette's three decal colors (linear), see-through around it. As in
    the game a channel counts above half, red over green over blue (the Freelancer's logo
    fills all three and is dark, its red color)."""
    import io

    import numpy as np
    from PIL import Image
    try:
        with Image.open(mask_png) as img:
            a = np.asarray(img.convert("RGB")) > 127
    except (OSError, ValueError):
        return None
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    # cut at full size, then shrunk: the other way around thin lines get lost
    h, w = r.shape
    k = min(1.0, EMBLEM_PX / max(h, w))
    size = (max(1, round(w * k)), max(1, round(h * k)))
    parts = [Image.fromarray(x.astype("uint8") * 255).resize(size, Image.BOX) for x in (r, g & ~r, b & ~r & ~g)]
    share = np.stack([np.asarray(p, np.float32) / 255.0 for p in parts], axis=2)
    alpha = share.sum(axis=2, keepdims=True)
    if not alpha.any():
        return None
    look = np.clip(np.asarray(colors, np.float32) * light, 0, 1)
    main = look[int(share.sum(axis=(0, 1)).argmax())]       # around it: no light rim
    col = np.where(alpha > 0, share @ look / np.maximum(alpha, 1e-6), main)
    srgb = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.power(col, 1 / 2.4) - 0.055)
    buf = io.BytesIO()
    Image.fromarray((np.clip(np.concatenate([srgb, alpha], axis=2), 0, 1) * 255).round().astype("uint8"), "RGBA").save(buf, "PNG")
    return buf.getvalue()


def _wants_emblem(m: dict) -> bool:
    own = (m.get("extras") or {}).get("semantic") or {}
    return own.get("shader_family") == "MeshDecal" and any(
        t.get("slot") == "TexSlot7" and PALETTE_EMBLEM in (str(t.get(k)).lower() for k in ("path", "source_path"))
        for t in own.get("texture_slots") or [])


def _palette_name(m: dict) -> str:
    """The palette a material wears in the export ("" where it doesn't say)."""
    own = (m.get("extras") or {}).get("semantic") or {}
    return str((own.get("palette") or {}).get("source_name") or "").lower()


def draw_emblems(doc: dict, bin_: bytes, picture: Path, colors: list[list[float]], subs: dict,
                 hull: str = "") -> tuple[bytes, int]:
    """Draw the palette's emblem on the decals that ask for it: the export leaves them plain
    white, and the viewer hides those. subs holds the hull's submaterials by name, hull is
    its material file: parts in a palette of their own (the 890 Jump's chess board) get none."""
    names = [_palette_name(m) for m in doc.get("materials", []) if hull and (m.get("name") or "").lower().startswith(f"{hull.lower()}_mtl_")]
    ships = max(filter(None, names), key=names.count, default="")
    drawn: dict[float, int | None] = {}
    n = 0
    for m in doc.get("materials", []):
        pbr = m.get("pbrMetallicRoughness") or {}
        if "baseColorTexture" not in pbr or not _wants_emblem(m):
            continue
        if ships and _palette_name(m) not in ("", ships):
            continue
        ex = m["extras"]
        sm = subs.get(_sub_key(m, subs)) or {}
        own = ex["semantic"]
        # some versions of the shader brighten it; others only mottle it with a noise picture
        graph = (sm.get("shader_graph") or {}).get("textures")
        light = 1.0 + _param(own, "StencilDiffuseBreakup", 0.0) if graph and "StencilBreakup" not in graph else 1.0
        if light not in drawn:
            png = emblem_png(picture, colors, light)
            drawn[light] = None
            if png:
                bin_, drawn[light] = _add_texture(doc, bin_, png)
        if drawn[light] is None:
            continue
        try:
            opacity = float(ex.get("opacity", 1.0))
        except (TypeError, ValueError):
            opacity = 1.0
        pbr["baseColorTexture"] = {"index": drawn[light], "texCoord": 0}
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, max(0.0, min(1.0, opacity * _param(own, "StencilOpacity", 1.0)))]
        tiling = _param(own, "StencilTiling", 1.0) or 1.0
        if tiling != 1.0:
            _tiled(pbr, tiling)
            _use_extension(doc, "KHR_texture_transform")
        m["alphaMode"] = "BLEND"
        ex["emblem"] = True         # the viewer shows it
        n += 1
    return bin_, n


def _off_skin(m: dict, b: dict | None, sm: dict, ch: str | None) -> dict | None:
    """Take a special edition's skin off a material that gets the standard one: its own
    texture where the standard panel is plain paint, and its color. Returns the
    submaterial the panel's look now comes from, None for a decal only the special edition
    has (the pink Dragonfly's cat)."""
    pbr = m["pbrMetallicRoughness"]
    if ch in CHANNELS:
        m.setdefault("extras", {})["palette_tint"] = CHANNELS.index(ch) + 1   # the print tells paint by it
    if (b or {}).get("shader_family") != sm.get("shader_family") and sm.get("shader_family") == "HardSurface":
        pbr.pop("baseColorTexture", None)
        return sm
    if _texture(b, "base_color", "TexSlot1") and not _texture(sm, "base_color", "TexSlot1"):
        if m.get("alphaMode") == "BLEND":
            return None         # a decal over the hull that the standard ship leaves blank
        pbr.pop("baseColorTexture", None)
    was, now = _diffuse(b), _diffuse(sm)
    cur = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
    if was and now and was != now and all(abs(x - y) <= MATCH for x, y in zip(cur, was)):
        pbr["baseColorFactor"] = [*now, cur[3] if len(cur) > 3 else 1.0]
    return b


def _plain_white(doc: dict, bin_: bytes, m: dict) -> bool:
    """Whether the export left a material plain white: no color, and an all white picture."""
    import io

    from PIL import Image
    pbr, ex = m["pbrMetallicRoughness"], m.get("extras") or {}
    if min((pbr.get("baseColorFactor") or [1.0] * 3)[:3]) < 0.99 or m.get("alphaMode", "OPAQUE") != "OPAQUE":
        return False
    if any(min(c) < 0.95 for c in (ex.get(models.TONE) or {}).values()):
        return False        # (what a print's model knows of the picture)
    tex = pbr.get("baseColorTexture")
    if not tex:
        return True
    try:
        view = doc["bufferViews"][doc["images"][doc["textures"][tex["index"]]["source"]]["bufferView"]]
        off = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(bin_[off:off + view["byteLength"]])) as img:
            return min(lo for lo, _ in img.convert("RGB").getextrema()) >= 250
    except (KeyError, IndexError, OSError, ValueError):
        return False


def _bake_atlas(doc: dict, bin_: bytes, mi: int, sm: dict, root: Path | None) -> tuple[bool, bytes]:
    """Draw both layers of an older panel whose pictures are an atlas: chrome, dark paint and
    straps side by side. One color for all of it made the Cyclone's dark steps and bumper as
    light as its chrome. Returns (done, binary)."""
    import io

    import numpy as np
    from PIL import Image
    layers = blendpaint.atlas_layers(doc, bin_, mi, sm, root)
    if layers is None:
        return False, bin_
    paint, shine = layers
    # (colors a hair apart look the same: a picture has millions of spots, but few colors)
    code = lambda a: np.round(np.clip(a, 0.0, 1.0) ** (1 / 2.2) * 63).astype(np.int64)  # noqa: E731
    both = np.concatenate([code(paint), code(shine)], axis=2).reshape(-1, 6)
    _, first, where = np.unique(both @ (64 ** np.arange(6)), return_index=True, return_inverse=True)
    flat = paint.reshape(-1, 3), shine.reshape(-1, 3)
    looks = [(_finish_color(p, s), _metal_paint(p, s)) for p, s in zip(flat[0][first].tolist(), flat[1][first].tolist())]
    shape = paint.shape[:2]
    color = np.array([c for c, _ in looks])[where.reshape(-1)].reshape(*shape, 3)
    metal = np.array([float(m) for _, m in looks])[where.reshape(-1)].reshape(shape)
    m = doc["materials"][mi]
    pbr = m["pbrMetallicRoughness"]
    plain = "baseColorTexture" not in pbr       # a print's model has no pictures
    pbr["baseColorFactor"], pbr["metallicFactor"] = [1.0, 1.0, 1.0, 1.0], 1.0
    # for prints, what each part shows of it on average (see models.true_colors)
    tones = {}
    for mesh in [None, *doc.get("meshes", [])]:
        at = blendpaint.spots(doc if mesh is None else {**doc, "meshes": [mesh]}, bin_, mi, 4000)
        if at is not None:
            tones[mesh.get("name") or "" if mesh else ""] = \
                [round(float(v), 4) for v in blendpaint.picked(color, at).mean(axis=0)]
    m.setdefault("extras", {})[models.TONE] = tones
    if plain:
        return True, bin_
    srgb = np.where(color <= 0.0031308, color * 12.92, 1.055 * np.clip(color, 0.0, 1.0) ** (1 / 2.4) - 0.055)

    def png(a) -> bytes:
        out = io.BytesIO()
        Image.fromarray(np.round(np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)).save(out, "PNG")
        return out.getvalue()

    bin_, ti = _add_texture(doc, bin_, png(srgb))
    pbr["baseColorTexture"] = {"index": ti, "texCoord": 0}
    bin_, ti = _add_texture(doc, bin_, png(np.stack([np.ones(shape), np.ones(shape), metal], axis=2)))
    pbr["metallicRoughnessTexture"] = {"index": ti, "texCoord": 0}
    return True, bin_


def _second_layer(doc: dict, bin_: bytes, mi: int, b: dict | None, sm: dict, root: Path | None) -> tuple[bool, bytes]:
    """Draw the second paint layer of an older panel (see blendpaint) where it changes the
    panel's look. The picture stays when it can carry the new color. Returns (done, binary)."""
    look = blendpaint.layered_look(doc, bin_, mi, sm, root)
    if look is None:
        return False, bin_
    done, bin_ = _bake_atlas(doc, bin_, mi, sm, root)
    if done:
        return True, bin_
    paint, shine, picture = look
    color = _finish_color(paint, shine)
    metal = _metal_paint(paint, shine)
    if blendpaint.colored_metal(sm):
        color, metal = shine, True
    pbr, ex = doc["materials"][mi]["pbrMetallicRoughness"], doc["materials"][mi].get("extras") or {}
    same = all(_texture_file(sm, k) == _texture_file(b, k) for k in ("TexSlot1", "TexSlot9"))
    alike = False
    if "baseColorTexture" in pbr or ex.get(models.TONE):
        # (a panel exported as metal has its shine color on it: the Idris's atlas was too light)
        tint = pbr.get("baseColorFactor") if same else _diffuse(sm)
        alike = not blendpaint.differs(color, [c * t for c, t in zip(tint or [1.0] * 3, picture)])
        if alike and metal == (float(pbr.get("metallicFactor", 1.0)) > 0.5):
            return False, bin_
    # (without either nothing here tells of the picture: a print would show the bare tint)
    factor = [c / max(t, 1e-4) for c, t in zip(color, picture)]
    fits = same and max(factor) <= 1.1      # (a touch too bright is no reason to lose it)
    if "baseColorTexture" in pbr and same and not fits and not alike \
            and blendpaint.varied(doc, bin_, mi, sm, root) > blendpaint.ATLAS:
        return False, bin_      # one color would lose the atlas's many (the Hawk's landing gear)
    if "baseColorTexture" in pbr:
        if fits or same and alike:
            color = [min(c, 1.0) for c in factor]
        else:
            pbr.pop("baseColorTexture")     # too dark to show it, or another skin's
    pbr["baseColorFactor"], pbr["metallicFactor"] = [*color, 1.0], 1.0 if metal else 0.0
    return True, bin_


def _drop_material(doc: dict, gone: set[int]) -> None:
    """Take the faces in these materials out of the model."""
    empty = set()
    for i, mesh in enumerate(doc.get("meshes", [])):
        prims = mesh.get("primitives") or []
        left = [p for p in prims if p.get("material") not in gone]
        if left:
            mesh["primitives"] = left
        elif prims:
            empty.add(i)        # a mesh can't be empty: the nodes let go of it instead
    for node in doc.get("nodes", []):
        if node.get("mesh") in empty:
            for k in ("mesh", "skin", "weights"):
                node.pop(k, None)


def _shown(sm: dict) -> str | None:
    """The package's copy of the texture a panel in an older shader shows."""
    want = sm["look"]["texture"]
    return next((t.get("export_path") for t in sm["texture_slots"] if want and t.get("source_path") == want), None)


def _average(root: Path | None, rel: str | None) -> list[float]:
    """An image's average color, linear; white without one."""
    import numpy as np
    from PIL import Image
    if root is None or not rel:
        return [1.0, 1.0, 1.0]
    try:
        with Image.open(root / rel) as img:
            img.thumbnail((256, 256))
            a = np.asarray(img.convert("RGB"), float) / 255.0
    except (OSError, ValueError):
        return [1.0, 1.0, 1.0]
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return [float(v) for v in lin.reshape(-1, 3).mean(axis=0)]


def _old_shader_look(doc: dict, bin_: bytes, m: dict, b: dict | None, sm: dict, root: Path | None) -> bytes:
    """Give a material the look of a paint's panel or decal in one of the older shaders
    (see shipmaterials._look)."""
    pbr, look = m["pbrMetallicRoughness"], sm["look"]
    cur = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
    alpha = cur[3] if len(cur) > 3 else 1.0
    if look["decal"]:
        if not look["texture"]:     # a decal with no image is one this paint does without
            pbr["baseColorFactor"] = [*look["color"], 0.0]
            pbr.pop("baseColorTexture", None)
            m["alphaMode"] = "BLEND"
            return bin_
        tex = _texture(sm, "base_color", "TexSlot1")
        if tex and tex != _texture(b, "base_color", "TexSlot1") and root is not None and (root / tex).is_file():
            bin_, ti = _add_texture(doc, bin_, (root / tex).read_bytes())
            pbr["baseColorTexture"] = {"index": ti, "texCoord": 0}
        pbr["baseColorFactor"] = [*look["color"], alpha or 1.0]
        return bin_
    was = str((m.get("extras") or {}).get("diffuse_tex") or "").replace("\\", "/").lower()
    color = look["color"]
    if "baseColorTexture" not in pbr or look["texture"].lower() != was:
        # no image of its own to show: the panel gets the image's average color instead
        seen = _average(root, _shown(sm))
        # (a print's model has no images at all: there a light gray one, the 300 series'
        # panel relief, is no color of its own, and with it a white ship would print gray)
        if "baseColorTexture" in pbr or min(seen) < LIGHT_RELIEF or max(seen) - min(seen) > 0.25 * max(seen):
            color = [c * t for c, t in zip(color, seen)]
        pbr.pop("baseColorTexture", None)
    pbr["baseColorFactor"], pbr["metallicFactor"] = [*color, alpha], 0.0
    pbr.pop("metallicRoughnessTexture", None)
    return bin_


def _coat_cover(coats: list[dict], mask: Path | None):
    """How much each coat of a masked panel covers, as an image per coat (h, w, coats), or
    None without a mask. EdgeBlur says how soft the mask's edges are: at 0 the PTV's faint
    gray lettering is a clean cut, at 1 the mask counts as it is."""
    import numpy as np
    from PIL import Image
    try:
        with Image.open(mask) as img:
            chans = img.convert("RGBA").split()     # apart: together, alpha would weigh the colors
    except (OSError, ValueError, AttributeError):
        return None
    size = tuple(min(2048, v) for v in chans[0].size)
    out = []
    for c in coats:
        a = np.asarray(chans[c["channel"]].resize(size, Image.BOX), np.float32) / 255.0
        out.append(np.clip((a - 0.5 - c["edge"]) / max(c["blur"], 0.02) + 0.5, 0.0, 1.0))
    return np.stack(out, axis=2)


def _grown(marked):
    """(the marked part of a mask and MASK_MARGIN around it, for every pixel the place its
    color comes from). The paint past the edge, and on it, where it is half bare already,
    takes its color from a little inside; it reaches a bit past the margin, as the cut faces
    do. Marks too thin to have an inside keep their own."""
    import numpy as np
    from scipy import ndimage
    own = tuple(np.indices(marked.shape))
    core = ndimage.binary_erosion(marked, iterations=2, border_value=1)
    if not core.any():
        return marked, own
    n = max(marked.shape)
    off = ndimage.distance_transform_edt(~marked)
    deep, near = ndimage.distance_transform_edt(~core, return_indices=True)
    take = (off <= (MASK_MARGIN + 0.002) * n) & (deep <= 2 * MASK_MARGIN * n)
    return off <= MASK_MARGIN * n, tuple(np.where(take, a, b) for a, b in zip(near, own))


def _on_mask(marked, uv):
    """Which of these uv points (..., 2) the mask marks."""
    import numpy as np
    h, w = marked.shape
    at = uv % 1.0
    return marked[np.minimum((at[..., 1] * h).astype(int), h - 1), np.minimum((at[..., 0] * w).astype(int), w - 1)]


def _face_points(n: int):
    """An even grid of points on a triangle, as weights of its corners."""
    import numpy as np
    return np.asarray([(n - a - b, a, b) for a in range(n + 1) for b in range(n + 1 - a)], float) / n


def _painted_faces(doc: dict, bin_: bytes, prim: dict, marked):
    """(the primitive's triangles, which of them the mask paints, which it paints in part),
    on the second uv set."""
    import numpy as np
    uv = np.asarray(models._accessor(doc, bin_, prim["attributes"]["TEXCOORD_1"]), float)
    idx = np.asarray(models._accessor(doc, bin_, prim["indices"])).ravel() if "indices" in prim else np.arange(len(uv))
    tris = idx[:len(idx) // 3 * 3].reshape(-1, 3).astype(np.uint32)
    at = uv[tris]
    placed = np.ptp(at, axis=1).max(axis=1) > 0     # a face with no uvs of its own isn't on the mask
    share = _on_mask(marked, np.einsum("pc,fcd->fpd", _face_points(12), at)).mean(axis=1)
    return tris, placed & _on_mask(marked, at.mean(axis=1)), placed & (share > 0.02) & (share < 0.98)


def _cut_on_mask(uv, marked, depth: int = 5):
    """Cut faces (n, 3, 2: their uvs) along the mask's edges by halving the pieces an edge
    still runs through. Returns (face each piece is from, its corners as weights of that
    face's, whether the mask paints it)."""
    import numpy as np
    halves = np.asarray([[[1, 0, 0], [.5, .5, 0], [.5, 0, .5]], [[.5, .5, 0], [0, 1, 0], [0, .5, .5]],
                         [[.5, 0, .5], [0, .5, .5], [0, 0, 1]], [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
    face, cor = np.arange(len(uv)), np.tile(np.eye(3), (len(uv), 1, 1))
    done = []
    for level in range(depth + 1):
        at = np.einsum("fkc,fcd->fkd", cor, uv[face])
        hit = _on_mask(marked, np.einsum("pc,fcd->fpd", _face_points(6), at))
        whole = hit.all(axis=1) | ~hit.any(axis=1) if level < depth else np.ones(len(face), bool)
        done.append((face[whole], cor[whole], _on_mask(marked, at.mean(axis=1))[whole]))
        cor = np.einsum("hkc,fcd->fhkd", halves, cor[~whole]).reshape(-1, 3, 3)
        face = np.repeat(face[~whole], 4)
    return tuple(np.concatenate(x) for x in zip(*done))


def _add_cut_faces(doc: dict, bin_: bytes, prim: dict, tris, marked) -> tuple[bytes, dict | None, dict | None]:
    """The primitive's faces tris cut along the mask's edges, as two new primitives with
    their own points: (binary, the painted pieces, the bare ones)."""
    import numpy as np
    arrays = {}
    for key, ai in prim["attributes"].items():
        a, acc = np.asarray(models._accessor(doc, bin_, ai)), doc["accessors"][ai]
        arrays[key] = a.astype(float) / (np.iinfo(a.dtype).max if acc.get("normalized") else 1)
    face, cor, on = _cut_on_mask(arrays["TEXCOORD_1"][tris], marked)
    out: list[dict | None] = []
    for pick in (on, ~on):
        if not pick.any():
            out.append(None)
            continue
        old, w = tris[face[pick]], cor[pick]
        # one point per place on a face, shared by the pieces around it
        key = np.column_stack([np.repeat(face[pick], 3), (w.reshape(-1, 3) * 4096).round().astype(int)])
        _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        attrs = {}
        for name, a in arrays.items():
            v = np.einsum("fkc,fcd->fkd", w, a[old]).reshape(-1, a.shape[1])[first]
            if name in ("NORMAL", "TANGENT"):
                v[:, :3] /= np.maximum(np.linalg.norm(v[:, :3], axis=1, keepdims=True), 1e-9)
            bin_, attrs[name] = _add_array(doc, bin_, v.astype(np.float32), name == "POSITION")
        bin_, ia = _add_array(doc, bin_, back.reshape(-1, 1).astype(np.uint32), False, indices=True)
        out.append({**prim, "attributes": attrs, "indices": ia})
    return bin_, out[0], out[1]


def _bare_tone(doc: dict, bin_: bytes, mesh: dict, prims: list[dict], picture: Path | None) -> None:
    """Measure again what color a mesh's faces show that a masked paint leaves bare: the one
    noted for prints (models.add_texture_tones) counts the panels under the paint as well."""
    import numpy as np
    from PIL import Image
    tones = ((doc["materials"][prims[0]["material"]].get("extras") or {}).get(models.TONE)) if prims else None
    if not isinstance(tones, dict) or picture is None:
        return
    try:
        with Image.open(picture) as img:
            img = np.asarray(img.convert("RGB"), float) / 255.0
    except (OSError, ValueError):
        return
    colors, areas = [], []
    for p in prims:
        at = p["attributes"]
        if "TEXCOORD_0" not in at or "indices" not in p:
            continue
        idx = np.asarray(models._accessor(doc, bin_, p["indices"])).ravel().reshape(-1, 3)
        pos = np.asarray(models._accessor(doc, bin_, at["POSITION"]), float)[idx]
        uv = np.einsum("pc,fcd->fpd", _face_points(4), np.asarray(models._accessor(doc, bin_, at["TEXCOORD_0"]), float)[idx]) % 1.0
        h, w = img.shape[:2]
        c = img[np.minimum((uv[..., 1] * h).astype(int), h - 1), np.minimum((uv[..., 0] * w).astype(int), w - 1)]
        colors.append(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).mean(axis=1))
        areas.append(np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1))
    if colors and sum(a.sum() for a in areas) > 0:
        tones[mesh.get("name") or ""] = [float(v) for v in np.average(np.concatenate(colors), axis=0, weights=np.concatenate(areas))]


def _coat_panels(doc: dict, bin_: bytes, panels: list[tuple[int, dict]], root: Path | None,
                 worn: dict[int, int]) -> tuple[bytes, int]:
    """Lay masked paint (index, submaterial) on the faces its mask marks, by the second uv
    set. The same material's other faces (the PTV's bumper, seats and frame) stay bare. A
    shiny coat is still its own color: the PTV's gunmetal is black under its shine."""
    import numpy as np
    done = 0
    mats = doc["materials"]
    for mi, sm in panels:
        look, coat = sm["look"], len(mats)
        coats = look["coats"]
        cover = _coat_cover(coats, root / look["mask"] if root is not None and look.get("mask") else None)
        # (the mask's alpha is wear, all over the panels)
        solid = [i for i, c in enumerate(coats) if c["channel"] < 3 and c["opacity"] > 0]
        marked = (cover[..., solid] > 0.5).any(axis=2) if cover is not None and solid else None
        if marked is not None:
            marked, nearest = _grown(marked)
        picture = _shown(sm)
        picture = root / picture if root is not None and picture else None
        used = False
        for mesh in doc.get("meshes", []):
            for p in list(mesh.get("primitives", [])):
                if p.get("material") != mi or "TEXCOORD_1" not in (p.get("attributes") or {}):
                    continue
                if marked is None:
                    p["material"], used = coat, True
                    continue
                tris, on, part = _painted_faces(doc, bin_, p, marked)
                if p.get("targets") or any(k.startswith(("JOINTS", "WEIGHTS")) for k in p["attributes"]):
                    part[:] = False     # moving points stay as they are
                if not (on | part).any():
                    continue
                made = []
                for mat, t in ((mi, tris[~on & ~part]), (coat, tris[on & ~part])):
                    if len(t):
                        bin_, ia = _add_array(doc, bin_, t.reshape(-1, 1), False, indices=True)
                        made.append({**p, "attributes": dict(p["attributes"]), "indices": ia, "material": mat})
                if part.any():
                    # big faces the mask's edge runs through: the PTV's rear deck
                    bin_, painted, bare = _add_cut_faces(doc, bin_, p, tris[part], marked)
                    made += [{**q, "material": k} for q, k in ((painted, coat), (bare, mi)) if q]
                used = used or any(q["material"] == coat for q in made)
                _bare_tone(doc, bin_, mesh, [q for q in made if q["material"] == mi], picture)
                at = mesh["primitives"].index(p)
                mesh["primitives"][at:at + 1] = made
        if not used:
            continue
        m = json.loads(json.dumps(mats[mi]))
        m["name"] = f"{m.get('name') or ''}_coat"
        m.setdefault("extras", {})["paint"] = True      # the print tells paint by it
        m["extras"].pop(models.TONE, None)
        pbr = m["pbrMetallicRoughness"]
        pbr.pop("metallicRoughnessTexture", None)
        under = [c * t for c, t in zip(look["color"], _average(root, _shown(sm)))]
        main = coats[0]
        if cover is None:
            pbr.pop("baseColorTexture", None)
            pbr["baseColorFactor"] = [*(u + (v - u) * main["opacity"] for u, v in zip(under, main["color"])), 1.0]
        else:
            col = np.ones(cover.shape[:2] + (3,), np.float32) * np.asarray(under, np.float32)
            for i, c in enumerate(coats):
                k = cover[..., i:i + 1] * c["opacity"]
                col = col * (1 - k) + np.asarray(c["color"], np.float32) * k
            if marked is not None:
                col = col[nearest]      # over the edge the paint goes on as it was
            main = max(zip(cover.reshape(-1, len(coats)).mean(axis=0), coats), key=lambda x: float(x[0]) * x[1]["opacity"])[1]
            bin_, ti = _add_texture(doc, bin_, _pattern_png(col, 1.0))
            pbr["baseColorTexture"], pbr["baseColorFactor"] = {"index": ti, "texCoord": 1}, [1.0] * 4
            worn[coat] = 1
        pbr["metallicFactor"], pbr["roughnessFactor"] = 0.0, max(0.2, 1.0 - main["gloss"] / 255.0)
        mats.append(m)
        done += 1
    return bin_, done


def repaint(doc: dict, bin_: bytes, old: dict, new: dict, sources=None, root: Path | None = None,
            own_paint: set[str] | None = None, stock: bool | None = None,
            standard: bool = False, mounts: bool = False, also: tuple[str, ...] = ()) -> tuple[bytes, int]:
    """Paint a glTF document: hull materials follow the livery's material (its palette
    routing, stencil and textures) when sources are known; other paintable materials
    (gear, attachments in the ship's palette) swap the default colors for the paint's.
    old holds the colors the export gave the ship, stock says this is its default paint
    (taken from old being new when not given), standard that the livery is the hull's
    standard material taking the place of a special edition's skin, mounts that only the
    parts in this material are meant, also the other material files whose parts wear the
    livery (the 300i's doors have the 300i's own, its hull the 315p's). Returns (binary,
    materials changed)."""
    if stock is None:
        stock = old is new
    stem, base, liv = sources if sources else (None, {}, None)
    prefix = f"{stem.lower()}_mtl_" if stem else None
    prefixes = (prefix, *(f"{s.lower()}_mtl_" for s in also)) if prefix else ()
    changed = 0
    gone: set[int] = set()       # decals only a special edition's skin has, or nobody sees
    neutral: dict = {}   # texture index -> its neutral copy
    dark: dict = {}      # color map -> whether it is dark by itself
    drawn: dict[bytes, int] = {}   # stencil image -> its texture index
    worn: dict[int, int] = {}      # material wearing a pattern -> its uv set
    coated: list[tuple[int, dict]] = []     # panels painted through a mask
    mounted = _split_mounted_materials(doc, prefixes, own_paint or set()) if prefix and liv is not None else set()
    for mi, m in enumerate(doc.get("materials", [])):
        ex = m.get("extras") or {}
        pbr = m.setdefault("pbrMetallicRoughness", {})
        sub = _sub_key(m, base)
        if sub not in base and liv is not None:
            sub = _sub_key(m, liv)
        hull = bool(prefix) and (m.get("name") or "").lower().startswith(prefixes) \
            and (sub in base or (liv is not None and sub in liv))
        if not hull and mounts:
            continue
        if not hull:
            k = ex.get("palette_tint")
            blank = bool(ex.get(models.SHIP_PAINT))    # a swapped-in gun with no colors of its own
            if k not in (1, 2, 3) or old is new and not blank:   # already in these colors
                continue
            ch = CHANNELS[k - 1]
            cur = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
            if blank or all(abs(cur[i] - old[ch][i]) <= MATCH for i in range(3)):
                # (chrome on a metal layer is metal here too: the Idris Ironcore's turrets)
                own = ex.get("semantic")
                if _bare_metal(own) and _dark_chrome(new[ch], new["spec"][ch]):
                    k = _palette_layer_tint(own)
                    _set_paint(pbr, new[ch], [c * t for c, t in zip(new["spec"][ch], k)], True)
                elif new.get("untinted"):       # (the rubber trim's own tint is near black)
                    k = _palette_layer_tint(own)
                    _set_paint(pbr, [c * t for c, t in zip(_entry(new, ch, k), k)], new["spec"][ch])
                else:
                    _set_paint(pbr, new[ch], new["spec"][ch])
                    _set_gloss(doc, m, new[ch], new["spec"][ch])
                changed += 1
            continue
        if mi in mounted and not (m.get("name") or "").lower().startswith(prefix):
            continue
        b = base.get(sub)
        # parts mounted on hardpoints whose own record names this paint (the Idris's
        # railgun and torpedo rack) take its colors on their plain material, as the game
        # does; the rest (its hangar doors) wear the hull's livery
        sm = liv.get(sub) if liv is not None and mi not in mounted else b
        borrowed = not stock and (liv is None or mi in mounted)
        if sm is None:
            continue
        if _unseen_decal(sm):
            gone.add(mi)
            changed += 1
            continue
        look = sm.get("look")
        if look and look.get("coats"):
            coated.append((mi, sm))
            continue
        if look:
            if sm.get("shader_family") == (b or {}).get("shader_family") and not look.get("blend") and _diffuse(sm) == _diffuse(b) \
                    and _source(sm) == _source(b):
                continue    # lamps, damage and seams: the paint leaves them alone
            bin_ = _old_shader_look(doc, bin_, m, b, sm, root)
            changed += 1
            continue
        ch = _channel(sm)
        touched = bare_shine = False
        if mounts and m.get("alphaMode") == "BLEND":
            continue        # decals keep their look
        if mounts and liv is not None and (b or {}).get("shader_family") != sm.get("shader_family") != "HardSurface":
            pbr.pop("baseColorTexture", None)       # a skin that is a plain texture, over a painted panel
            pbr["baseColorFactor"], pbr["metallicFactor"] = [*(_diffuse(sm) or [1.0] * 3), 1.0], 0.0
        if standard:
            skin, b = b, _off_skin(m, b, sm, ch)
            if skin is not None and b is None:
                gone.add(mi)
                changed += 1
                continue
        if ch is None and m.get("alphaMode", "OPAQUE") == "OPAQUE":
            done, bin_ = _second_layer(doc, bin_, mi, b, sm, root)
            if not done:
                done, bin_ = _glossy_paint(doc, bin_, mi, sm, root)
            if done:
                changed += 1
                continue
        metal = (_tinted_chrome(sm) or models.bare_metal_color(sm)) if ch is None else None
        spec = metal or (_layer_spec(sm) if ch is None and _bare_metal(sm) else None)
        # no paint color and a map that is dark by itself: that is its color
        keep = ch is None and (not spec or not metal and _filler_metal(sm)) and _dark_by_itself(b or sm, root, dark)
        if keep or not metal and _filler_metal(sm) and min(_layer_tint(sm) or [1.0]) < 0.99:
            spec = None     # its color is in its map or its tint, the white is a blank
        if metal:
            pbr.pop("baseColorTexture", None)   # its diffuse map, which metal doesn't show
        elif not keep and (ch in CHANNELS or ch != "glass" and m.get("alphaMode") != "BLEND"):
            # (dirt and other see-through layers no paint colors keep theirs)
            # the export bakes the panel's default tint into its texture: a dark one would
            # keep the panel dark whatever the paint, so swap in a neutral copy
            bin_ = _neutral_base_texture(doc, bin_, pbr, neutral)
        if ch in CHANNELS:
            # the panel's own tint scales its palette color: the Sharktooth's "Mid" panels
            # are its beige at 0.58, darker than its "Light" ones
            k = _palette_layer_tint(sm)
            tint = [c * t for c, t in zip(_entry(new, ch, k), k)]
            blank = _filler_metal(sm)
            bare = _bare_metal(sm) and (not blank or _dark_chrome(tint, new["spec"][ch]))
            # (the panel's tint scales a chrome paint on such a blank as well: the Idris
            # Ironcore's panels are different grays)
            shine = [c * t for c, t in zip(new["spec"][ch], k)] if bare and blank else new["spec"][ch]
            mode = paintlook.tint_mode(sm)
            own = (paintlook.main_layer(sm) or {}).get("layer_snapshot") or {}
            if mode == paintlook.TINT_COLOR and not bare:
                # this layer keeps its own shine: the copper Asgard's intakes are gray, and
                # not black on its darker paints
                tint, shine = [t + OWN_SHINE * s for t, s in zip(tint, own.get("specular") or [0.0] * 3)], None
            elif mode == paintlook.TINT_SHINE:      # and this one its own color
                color = own.get("diffuse") or [0.0] * 3
                bare = bare or max(color) <= 0.003
                tint = [c * t * a for c, t, a in zip(color, k, _average(root, _own_map(sm)))]
            _set_paint(pbr, tint, shine, bare)
            if shine and not bare:
                _set_gloss(doc, m, tint, shine)
            # (on a metal layer a chrome paint, the Ironclad Dauntless's, stays metal)
            if not bare and not _metal_paint(tint, new["spec"][ch]) \
                    and "metallicRoughnessTexture" not in pbr:
                pbr["metallicFactor"] = 0.0   # StarBreaker 0.4 marks plain paint as metal
            touched = True
        elif ch == "glass" and new["glass"]:
            # the palette's glass color tints what shows through; the pane itself is dark
            # and polished (taken whole, the Sharktooth's bridge windows were flat purple)
            cur = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
            pbr["baseColorFactor"] = [*(c * GLASS_TINT for c in new["glass"]), cur[3] if len(cur) > 3 else 1.0]
            pbr["roughnessFactor"] = min(float(pbr.get("roughnessFactor", 1.0)), 0.1)
            touched = True
        elif spec:
            # bare metal with no palette entry: its own spec color, as metal (its layer's
            # tint is often near black and would turn the engines black)
            _set_paint(pbr, spec, spec, True)
            touched = True
        else:
            # no palette entry: the main layer's own tint (a livery may recolor the panel
            # this way; the export sometimes takes a wear layer's palette color instead)
            tint = _layer_tint(sm)
            # a white one the livery leaves alone says nothing: the color is the material's
            # own, as exported (the 890 Jump's dark gray stern panels came out light)
            blank = tint and min(tint) > 0.99 and tint == _layer_tint(b) and not ex.get("palette_tint")
            if tint and not blank and (not keep or ex.get("palette_tint") or tint != _layer_tint(b)):
                cur = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
                pbr["baseColorFactor"] = [*tint, cur[3] if len(cur) > 3 else 1.0]
                pbr["metallicFactor"] = 0.0
                touched = True
            elif not _bare_metal(sm) and _plain_white(doc, bin_, m):
                rel = blendpaint.layer_picture(sm, root)
                if rel and "baseColorTexture" in pbr:
                    bin_, ti = _add_texture(doc, bin_, (root / rel).read_bytes())
                    pbr["baseColorTexture"] = {**pbr["baseColorTexture"], "index": ti}
                elif rel:       # a print's model has no images: the color the parts show of it
                    seen = blendpaint.average_seen(root, rel, blendpaint.spots(doc, bin_, mi))
                    pbr["baseColorFactor"] = [*seen, 1.0]
                if rel:
                    ex.pop(models.TONE, None)
                    pbr["metallicFactor"] = 0.0
                    touched = True
        if liv is not None and root is not None:
            # the livery's own color texture, where it differs from the base material's
            tex = _texture(sm, "base_color", "TexSlot1")
            if tex and tex != _texture(b, "base_color", "TexSlot1") and (root / tex).is_file():
                bin_, ti = _add_texture(doc, bin_, (root / tex).read_bytes())
                pbr["baseColorTexture"] = {"index": ti, "texCoord": 0}
                touched = True
        if root is not None:
            # the stencil (the stock paint's too: the Railen's sparkle is one)
            st = _texture(sm, "stencil", "TexSlot7")
            if st and (root / st).is_file():
                uv = 1 if _param(sm, "UseUV2ForStencil", 0) > 0.5 else 0
                tiling = _param(sm, "StencilTiling", 1.0) or 1.0
                flecks, camo = _stencil_specs(sm), _stencil_paints(sm)
                if flecks:
                    png, mr = stencil_flecks(root / st, pbr.get("baseColorFactor") or [1, 1, 1, 1], *flecks)
                    pbr["baseColorFactor"] = [1.0, 1.0, 1.0, (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3]]
                elif camo:
                    # (one color has nothing to be told from: the Hull B's stripes stay black)
                    several = any(c != camo[0] for c in camo)
                    png, mr = stencil_camo(root / st, pbr.get("baseColorFactor") or [1, 1, 1, 1],
                                           camo_colors(camo) if several else camo, _stencil_opacity(sm), tiling), None
                    if png:
                        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3]]
                elif _param(sm, "StencilTintOverride", 0) > 0:
                    png, mr = stencil_palette(root / st, pbr.get("baseColorFactor") or [1, 1, 1, 1],
                                              _stencil_colors(sm, new, borrowed),
                                              max(0.0, min(1.0, _param(sm, "StencilOpacity", 1.0))), tiling,
                                              layered=bool(_stencil_shine(sm))), None
                    if max(map(max, _stencil_shine(sm) or [[0.0]])) > METAL_SPEC:
                        pbr["metallicFactor"] = 1.0      # a shine this strong is metal (the 600i)
                        bare_shine = True
                    pbr["baseColorFactor"] = [1.0, 1.0, 1.0, (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3]]
                else:
                    png, mr = stencil_tone(root / st, 1, tiling), None
                if png:
                    if not flecks:
                        worn[mi] = uv
                    ext = {"KHR_texture_transform": {"scale": [tiling, tiling]}}
                    if png not in drawn:   # panels in the same camo share one image
                        bin_, drawn[png] = _add_texture(doc, bin_, png)
                    pbr["baseColorTexture"] = {"index": drawn[png], "texCoord": uv, "extensions": ext}
                    if mr:
                        bin_, mri = _add_texture(doc, bin_, mr)
                        pbr["metallicRoughnessTexture"] = {"index": mri, "texCoord": uv, "extensions": ext}
                        pbr["metallicFactor"], pbr["roughnessFactor"] = 1.0, 1.0
                    _use_extension(doc, "KHR_texture_transform")
                    touched = True
        # the iridescent sheen (the Gatac Railen's panels; most of its liveries turn it off)
        # it needs its thickness map: many plain paints (the Aurora's, the Wikelo War's camo)
        # carry the strength alone and show no sheen in the game
        gradient = _texture(sm, "iridescence", "TexSlot10")
        irid = _param(sm, "IridescenceStrength", 0.0) if gradient else 0.0
        if irid > 0 and (root is None or not (root / gradient).is_file() or _dull_sheen(root / gradient)):
            irid = 0.0
        exts = m.setdefault("extensions", {})
        if irid > 0:
            ex["sheen"] = {**_sheen_colors(root / gradient), "strength": irid, "reach": [
                _param(sm, "IridescenceThicknessU", 1.0), _param(sm, "IridescenceThicknessV", 1.0)],
                # over black metal the picture shows with all its contrast
                "deep": bare_shine}
            touched = True
        else:
            ex.pop("sheen", None)
        exts.pop("KHR_materials_iridescence", None)
        if not exts:
            m.pop("extensions", None)
        changed += touched
    if coated:
        bin_, n = _coat_panels(doc, bin_, coated, root, worn)
        changed += n
    _name_pattern_uvs(doc, worn, others=mounts)
    if gone:
        _drop_material(doc, gone)
    return bin_, changed


def painted_glb(install: Install, settings: dict, asset: dict, glb: Path, paint: str, log=print) -> Path:
    """The model file in a paint (cached beside it). The default paint goes through the
    same rebuild on ships and vehicles, also those without other paints (the export
    shows bare metal panels black and no camo: the Railen, the Wikelo Apollo), and on
    anything else that has paints. A gun or ship part without any wears its maker's colors.
    The rest, or a failure there, keeps the file itself."""
    rec = _record_json(install, asset)
    default, paints = _palettes_in(rec or {})
    swaps = _swaps_in(rec or {})
    if not paint or paint == DEFAULT:
        if not (paints or swaps or asset.get("category") in VEHICLES):
            try:
                return _in_maker_colors(install, settings, asset, glb, log)
            except Exception as e:  # noqa: BLE001  the plain export still shows the gun
                log(f"maker's colors skipped: {e}")
                return glb
        try:
            ensure_palettes(install, settings, log)
            stock = _stock_swap(rec or {}, swaps)
            if stock:
                return _swapped(install, settings, asset, glb, DEFAULT, stock, default, swaps, log)
            if default:
                pal = old = palette_lin(install, default)
            else:       # the export left the ship white: its material may name its colors
                pkg = paint_package(install, settings, asset, log)
                rel = (material_palette(pkg, asset["record"]) if pkg else "") or _maker_palette(install, asset)
                pal, old = (palette_lin(install, rel) if rel else None) or _no_palette(install), UNPAINTED
            return _repainted(install, settings, asset, glb, DEFAULT, old, pal, log) if pal else glb
        except Exception as e:  # noqa: BLE001  the plain export still shows the ship
            log(f"default paint skipped: {e}")
            return glb
    if paint not in paints and paint not in swaps:
        raise ValueError(f"{asset.get('record')} has no paint {paint}")
    ensure_palettes(install, settings, log)
    if paint not in paints:
        return _swapped(install, settings, asset, glb, paint, paint, default, swaps, log)
    old, new = palette_lin(install, default) if default else UNPAINTED, palette_lin(install, paints[paint])
    if not old or not new:
        raise ValueError(f"couldn't read the colors of {paint}")
    return _repainted(install, settings, asset, glb, paint, old, new, log)


def _swapped(install: Install, settings: dict, asset: dict, glb: Path, paint: str, tag: str, default: str,
             swaps: dict, log) -> Path:
    """The model in a paint the record lists as a whole material, a palette or both. paint
    names the file: the stock look is one of these too on the 300 series."""
    mtl, rel = swaps[tag]
    old = palette_lin(install, default) if default else UNPAINTED
    if not rel and mtl:
        xml = shipmaterials.file_text(install, settings, mtl, log)
        named = _rel(shipmaterials.default_palette(xml)) if xml else ""
        rel = re.sub(r"(\.(json|xml))?$", ".json", named, count=1) if named else ""
    new = palette_lin(install, rel) if rel else palette_lin(install, default) if default else _no_palette(install)
    if not old or not new:
        raise ValueError(f"couldn't read the colors of {tag}")
    return _repainted(install, settings, asset, glb, paint, old, new, log, tag, swaps)


def _paint_geometry(record: dict, paint: str) -> str:
    """The hull geometry file a paint's node (or the ship's own) uses."""
    found = {"": ""}

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SGeometryNodeParams":
                path = (((o.get("Geometry") or {}).get("Geometry") or {}).get("path")) or ""
                tags = [t for t in re.split(r"[\s,]+", o.get("Tags") or "") if t]
                if path and paint in tags:
                    found.setdefault(paint, path)
                elif path and not tags and not found[""]:
                    found[""] = path
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(record)
    return found.get(paint) or found[""]


def _activated(base: dict, liv: dict | None) -> list[str]:
    """Submaterials the livery switches on that the base material leaves off: the export
    has no faces for them (the Idris Sharktooth's shark mouth decal)."""
    state = lambda sm: (((sm or {}).get("activation_state") or {}).get("state") or "active")  # noqa: E731
    return [n for n, sm in (liv or {}).items() if n in base and state(base[n]) == "inactive" and state(sm) == "active"]


def _graftable(doc: dict, keys: list[str], prefix: str, base: dict) -> list[str]:
    """The plain names of those submaterials, as the package's mesh files know them. Two
    slots can share a name there, so a repeated one counts only when the model wears just
    the slot the paint switches on: the SteelTek switches on the Asgard's other "--", and
    got the faces of the Skullcrusher's skull in solid gray."""
    worn: dict[str, set] = {}
    for m in doc.get("materials", []):
        name = (m.get("extras") or {}).get("source_name")
        if name and (m.get("name") or "").lower().startswith(prefix):
            worn.setdefault(name, set()).add(_sub_key(m, base))
    plain = {k: k if k in worn else k.rsplit("#", 1)[0] for k in keys}
    return [n for k, n in plain.items() if k == n or worn.get(n) == {k}]


def graft_faces(doc: dict, bin_: bytes, parts: list[dict], prefix: str) -> tuple[bytes, int]:
    """Add livery-only faces (from livery_faces.py: per object, in its own coordinates)
    under the export's node of the same name, drawn with the doc's material for that
    submaterial. Returns (binary, pieces added)."""
    import numpy as np
    mats = {}
    for i, m in enumerate(doc.get("materials", [])):
        sub = (m.get("extras") or {}).get("source_name")
        if sub and (m.get("name") or "").lower().startswith(prefix) and sub not in mats:
            mats[sub] = i
    by_name: dict[str, list[int]] = {}
    for i, nd in enumerate(doc.get("nodes", [])):
        by_name.setdefault(nd.get("name") or "", []).append(i)
    added = 0
    for part in parts:
        targets = by_name.get(part.get("object") or "", [])
        sub = part.get("material")
        if len(targets) != 1 or sub not in mats or not part.get("triangles"):
            continue   # no single place to put it, or nothing to draw it with
        attrs = {}
        bin_, attrs["POSITION"] = _add_array(doc, bin_, np.asarray(part["positions"], np.float32), True)
        bin_, attrs["NORMAL"] = _add_array(doc, bin_, np.asarray(part["normals"], np.float32), False)
        for key, uv in (("TEXCOORD_0", "uv0"), ("TEXCOORD_1", "uv1")):
            a = np.asarray(part[uv], np.float32)
            a[:, 1] = 1.0 - a[:, 1]          # Blender's v runs up, glTF's down
            bin_, attrs[key] = _add_array(doc, bin_, a, False)
        bin_, ia = _add_array(doc, bin_, np.asarray(part["triangles"], np.uint32).reshape(-1, 1), False, indices=True)
        doc["meshes"].append({"name": f"livery_{part['object']}",
                              "primitives": [{"attributes": attrs, "indices": ia, "material": mats[sub], "mode": 4}]})
        node = len(doc["nodes"])
        doc["nodes"].append({"name": f"livery_{part['object']}_{sub}", "mesh": len(doc["meshes"]) - 1})
        doc["nodes"][targets[0]].setdefault("children", []).append(node)
        added += 1
    return bin_, added


def _add_array(doc: dict, bin_: bytes, arr, with_bounds: bool, indices: bool = False) -> tuple[bytes, int]:
    import numpy as np
    bin_ += b"\0" * (-len(bin_) % 4)
    data = np.ascontiguousarray(arr).tobytes()
    views = doc.setdefault("bufferViews", [])
    views.append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data),
                  "target": 34963 if indices else 34962})
    bin_ += data
    doc.setdefault("buffers", [{}])[0]["byteLength"] = len(bin_)
    acc = {"bufferView": len(views) - 1, "componentType": 5125 if indices else 5126, "count": int(arr.shape[0]),
           "type": "SCALAR" if indices else {2: "VEC2", 3: "VEC3", 4: "VEC4"}[arr.shape[1]]}
    if with_bounds:
        acc["min"] = [float(x) for x in arr.min(axis=0)]
        acc["max"] = [float(x) for x in arr.max(axis=0)]
    doc.setdefault("accessors", []).append(acc)
    return bin_, len(doc["accessors"]) - 1


LIVERY_FACES_SCRIPT = Path(__file__).parent / "blender" / "livery_faces.py"


def livery_faces(install: Install, settings: dict, asset: dict, pkg: Path, geo_path: str,
                 names: list[str], log) -> list[dict]:
    """The faces of the named submaterials from the paint package's mesh file for the
    hull (StarBreaker keeps them there; the bundled export drops faces whose material is
    off in the stock paint). Needs Blender; cached. [] when not available."""
    import hashlib
    import subprocess
    root = pkg.parent.parent
    rel = Path(geo_path.replace("\\", "/").lstrip("/"))
    folder = root / "Data" / rel.parent
    if not folder.is_dir():
        hits = [d for d in (root / "Data").rglob("*") if d.is_dir() and d.as_posix().lower().endswith(rel.parent.as_posix().lower())]
        folder = hits[0] if hits else folder
    # the hull and everything beside it (doors and covers wear the hull's material too)
    blends = sorted(folder.glob("*_LOD*.blend")) if folder.is_dir() else []
    if not blends:
        return []
    key = hashlib.sha1(("|".join(sorted(names)) + "|".join(map(str, blends))).encode()).hexdigest()[:12]
    cache = models.models_dir(install) / f"{models._safe(asset['record'])}.livery_{key}.json"
    if not cache.exists():
        try:
            blender = tools.find("blender", settings)
        except tools.ToolError:
            log("livery decals skipped: needs Blender")
            return []
        log("reading the livery's own decals (Blender)")
        tmp = cache.with_name(cache.name + ".part")
        try:
            subprocess.run([str(blender), "-b", "--python", str(LIVERY_FACES_SCRIPT), "--", str(tmp), ",".join(names),
                            *map(str, blends)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           stdin=subprocess.DEVNULL, env=tools.child_env(None), timeout=300,
                           creationflags=tools.NO_WINDOW)
        except (OSError, subprocess.TimeoutExpired) as e:
            log(f"livery decals skipped: {e}")
            return []
        if not tmp.exists():
            log("livery decals skipped: Blender wrote nothing")
            return []
        tmp.replace(cache)
    try:
        return json.loads(cache.read_text(encoding="utf-8")).get("parts") or []
    except (OSError, ValueError):
        return []


# Stencils this narrow came out of the paint package at an eighth of their size: a fine
# camo (the Idris Sharktooth's tiger stripes) blurs into flat grey there.
STENCIL_MIN_PX = 1024


def sharpen_stencils(install: Install, settings: dict, root: Path, sources, log=print) -> int:
    """Swap the package's small stencil images for the full-size ones decoded from the
    game files. Returns how many were replaced."""
    _, base, liv = sources
    paths = {_texture(sm, "stencil", "TexSlot7") for sm in [*base.values(), *(liv or {}).values()]}
    return sum(_sharpen(install, settings, root, rel, log) for rel in sorted(p for p in paths if p))


def _sharpen(install: Install, settings: dict, root: Path, rel: str, log) -> bool:
    from PIL import Image
    png = root / rel
    try:
        if not png.is_file() or Image.open(png).width >= STENCIL_MIN_PX:
            return False
    except OSError:
        return False
    dds = re.sub(r"_TEX\d+\.png$", ".dds", rel, flags=re.I)
    if dds == rel:
        return False
    tmp = png.with_name(png.stem + ".full.png")
    try:
        tools.run(settings, "decode_stencil", install, input=dds.replace("/", "\\"), out=str(tmp))
        if Image.open(tmp).width > Image.open(png).width:
            tmp.replace(png)
            return True
    except (tools.ToolError, OSError) as e:
        log(f"kept the small stencil {Path(rel).name}: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    return False


def _mark_paint(install: Install, settings: dict, doc: dict, stems: tuple[str, ...], files: list[str], log) -> None:
    """Note on the hull's materials which ones take the paint, for the print: panels in the
    older shaders have no palette entry to tell by."""
    texts = [t for t in (shipmaterials.file_text(install, settings, f, log) for f in dict.fromkeys(files)) if t]
    names = shipmaterials.paint_names(texts)
    prefixes = tuple(f"{s.lower()}_mtl_" for s in stems)
    for m in doc.get("materials", []):
        if (m.get("name") or "").lower().startswith(prefixes) and (m.get("extras") or {}).get("source_name") in names:
            m["extras"]["paint"] = True


# the models the viewer shows: prints need one color per part, these take the game's look
LOOKS = tuple(f".{models.FILE_TAG[v]}." for v in ("preview", "full"))


def game_looks(doc: dict, bin_: bytes, old: dict, new: dict, sources, root: Path | None, also: tuple[str, ...] = ()) -> bytes:
    """Light a painted model's layered parts as the game does (see paintlook.py). Hull
    panels follow the livery, other parts the notes the export left in them, in the ship's
    new colors where they wear its paint."""
    stem, base, liv = sources if sources else ("", {}, None)
    prefixes = tuple(f"{s.lower()}_mtl_" for s in (stem, *also) if s)
    painter = paintlook.Painter(doc, bin_, root, _add_texture)
    for mi, m in enumerate(doc.get("materials", [])):
        ex = m.get("extras") or {}
        hull = bool(prefixes) and (m.get("name") or "").lower().startswith(prefixes)
        sub = _sub_key(m, liv or base) if hull else None
        sm = (liv or {}).get(sub) or base.get(sub) if hull else None
        if sm is not None:
            painter.add(mi, sm, new)
            continue
        own = ex.get("semantic")
        painter.add(mi, own, _own_palette(own, old, new))
    return painter.bin


def _own_palette(sm: dict | None, old: dict, new: dict) -> dict | None:
    """The palette a part outside the hull wears, from the notes in its material: the
    ship's new one where the export gave it the ship's old colors."""
    notes = (sm or {}).get("palette") or {}
    first = next(iter(notes.get("layers") or []), None)
    ch = ((first or {}).get("channel") or {}).get("name")
    color = (first or {}).get("resolved_color")
    if ch not in CHANNELS or not color:
        return None
    if all(abs(c - o) <= MATCH for c, o in zip(color, old[ch])):
        return new
    finish = first.get("resolved_finish") or {}
    gloss = finish.get("glossiness")
    return {**{c: [1.0] * 3 for c in CHANNELS}, ch: color, "decal": [],
            "spec": {ch: finish["specular"]} if finish.get("specular") else {}, "gloss": {ch: 1.0 if gloss is None else gloss}}


def _repainted(install: Install, settings: dict, asset: dict, glb: Path, paint: str, old: dict, new: dict, log,
              tag: str = "", swaps: dict | None = None) -> Path:
    out = glb.with_name(glb.name[:-4] + f".{models._safe(paint).lower()}.l{LIVERY_VERSION}.glb")
    pkg = paint_package(install, settings, asset, log)
    with models._lock(str(out)):   # the viewer and a print may paint the same file at once
        if out.exists() and out.stat().st_mtime >= glb.stat().st_mtime:
            return out
        sources = livery_sources(pkg, asset["record"], paint) if pkg else None
        mtl = swaps[tag][0] if swaps else ""
        also: tuple[str, ...] = ()
        if mtl:
            # the package knows nothing of this paint: its material comes from the game file
            base = _submaterial_list(_hull_sidecar(pkg, asset["record"])) if sources else []
            liv = shipmaterials.livery(install, settings, pkg.parent.parent, mtl, base, log,
                                       tuple(f for f, _ in swaps.values() if f and f != mtl)) if base else None
            if not liv:
                raise ValueError(f"couldn't read the material of {tag}")
            sources = (*sources[:2], _match_livery(base, liv))
            stems = {Path(f).stem.lower(): None for f, _ in swaps.values() if f}
            also = tuple(s for s in stems if s != sources[0].lower())
        if sources:
            sharpen_stencils(install, settings, pkg.parent.parent, sources, log)
        doc, bin_, version = models._read_glb(glb)
        rec = _record_json(install, asset) or {}
        kept, worn, plain, std = [], [], False, None
        if sources and not swaps and _names_material(rec, ""):
            # a special edition: the hull model's own material, and what the ship wears
            std = standard_material(install, settings, pkg, asset["record"], log)
            if std:
                kept, worn = _submaterial_list(std), _submaterial_list(_hull_sidecar(pkg, asset["record"]))
            plain = bool(kept) and sources[2] is None and paint != DEFAULT and not _names_material(rec, paint) \
                and not _takes_paint(worn, kept)
        if plain:
            sources = (*sources[:2], _match_livery(worn, kept))
        own = own_paint_items(install, doc, tag or paint, bool(mtl)) if sources and sources[2] is not None and not plain else set()
        bin_, _ = _plain_pictures(doc, bin_, pkg.parent.parent if pkg else None,
                                  (sources[0].lower(), *also) if sources else ())
        bin_, n = repaint(doc, bin_, old, new, sources, pkg.parent.parent if pkg else None, own,
                          stock=paint == DEFAULT, standard=plain, also=also)
        if mtl:
            _mark_paint(install, settings, doc, (sources[0], *also), [f for f, _ in swaps.values() if f], log)
        if kept and old is UNPAINTED:
            # mounted parts in the hull's own material, on a ship without a palette to color
            # them (the Nova's turret): they wear what the hull wears
            skin = worn if paint == DEFAULT else list((sources[2] or {}).items())
            skin = _match_livery(kept, skin) if skin and not plain else None
            stem = re.sub(r"_TEX\d+\.materials$", "", std.stem)
            bin_, k = repaint(doc, bin_, old, new, (stem, dict(kept), skin), pkg.parent.parent, stock=True, mounts=True)
            n += k
        if sources:
            root = pkg.parent.parent
            bin_, k = _mounted_gloss(doc, bin_, root, (sources[0].lower(), *also))
            n += k
            emblem = _emblem_file(pkg, new.get("emblem") or "") if any(map(_wants_emblem, doc.get("materials", []))) else None
            if emblem:
                _sharpen(install, settings, root, emblem, log)
                bin_, k = draw_emblems(doc, bin_, root / emblem, new["decal"], {**sources[1], **(sources[2] or {})}, sources[0])
                n += k
        if sources and sources[2] is not None and not plain:
            names = _graftable(doc, _activated(sources[1], sources[2]), f"{sources[0].lower()}_mtl_", sources[1])
            geo = _paint_geometry(_record_json(install, asset) or {}, paint) if names else ""
            parts = livery_faces(install, settings, asset, pkg, geo, names, log) if geo else []
            if parts:
                bin_, k = graft_faces(doc, bin_, parts, f"{sources[0].lower()}_mtl_")
                if k:
                    log(f"added {k} livery-only part(s): {', '.join(names)}")
        if any(t in glb.name for t in LOOKS):
            bin_ = game_looks(doc, bin_, old, new, sources if not plain else (sources[0], dict(kept), None),
                              pkg.parent.parent if pkg else None, also)
        models._write_glb(out, doc, bin_, version)
        log(f"painted {n} material(s) in {paint}" + ("" if sources else " (colors only)"))
    return out
