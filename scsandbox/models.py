"""Turn an indexed asset into a GLB file, cached per build.

Entities (ships, vehicles, items) go through `starbreaker entity export`, which
assembles the full loadout. If that fails, or the asset is a raw geometry file,
the geometry is extracted from Data.p4k and converted with cgf-converter.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import re
import threading
import time
from pathlib import Path

from . import catalog, tools
from .installs import Install

VARIANTS = {
    # variant: (command, lod)
    "preview": ("export_entity_preview", "1"),
    "full": ("export_entity", "0"),
    "print": ("export_entity_print", "0"),
    # the print model with its panel details: decal sheets that carry height maps
    "details": ("export_entity_details", "0"),
}
# Cache file tag per variant; bump when a variant's export settings change.
# The -e tags: models cached before the part repairs matched by item could keep a part
# without its mesh (the Idris's remote turret bodies) or with another item's.
# The -f tags: models from before the color variants (a gun's red or chrome version)
# were exported with their base model's paint, and some guns' parts out of place.
# The -g tags: the repeated item repair mixed up a ship's nameless interior parts, and the
# meshes they had can't be told from the file afterwards.
# preview-h: big ships were shown with their distance mesh, whose torn hull broke up the paint.
# preview-i: with the small parts that only the full model has (smallparts.py).
FILE_TAG = {"print": "print-g",     # exported with material names
            "full": "full-g",
            "preview": "preview-i",  # LOD 1, eighth-size textures, no lights
            "details": "details-b"}  # -b: with the average colors of the textures
OLD_TAGS = {"print": ("print-m", "print-e", "print-f"), "full": ("full", "full-e", "full-f"),
            "preview": ("preview-d", "preview-e", "preview-f", "preview-g", "preview-h"), "details": ("details-a",)}
# Past this the viewer model is exported again without its interior, which is over half of
# a big ship's file (the Polaris: 475 MB with it, 181 MB without).
PREVIEW_MAX_BYTES = 250 * 2**20
# Raw geometry files that hold a ship's collision shape or grid, not the ship.
HELPER_GEOMETRY = re.compile(r"(?i)no_?coll?ide|collision|local_?grid|_proxy")
# How long a model made from raw geometry stands in before its export is tried again.
RETRY_AFTER_S = 300
_failed: dict[str, float] = {}      # model file -> when its export last failed
# Print models past this (capital ships) take their panel details from the viewer model: a
# textured export at full detail would run to gigabytes, for lines far too fine to print.
DETAILS_MAX_BYTES = 400 * 2**20
VEHICLES = ("spaceships", "groundvehicles")   # the catalog's categories
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]


def models_dir(install: Install) -> Path:
    d = catalog.build_dir(install) / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _is_stand_in(glb: Path) -> bool:
    """True for a model converted from raw geometry because its export failed."""
    try:
        with open(glb, "rb") as f:
            magic, _, _, json_len, _ = struct.unpack("<4sIIII", f.read(20))
            if magic != b"glTF":
                return False
            made_by = (json.loads(f.read(json_len)).get("asset") or {}).get("generator") or ""
    except (OSError, ValueError, struct.error):
        return False
    return "cryengine converter" in made_by.lower()


def _export_again(glb: Path) -> bool:
    """A stand-in must not stay: an export can fail once (a PC short of memory) and work
    the next time. Tried again on a later load, but not on every one."""
    failed = _failed.get(str(glb))
    return (failed is None or time.monotonic() - failed > RETRY_AFTER_S) and _is_stand_in(glb)


def _old_worn_colors(install: Install, asset: dict, glb: Path) -> bool:
    """Armor and clothing painted by an older version of wearpaint."""
    if "characters/human/" not in (asset.get("subcategory") or ""):
        return False
    from . import wearpaint
    if wearpaint.is_current(glb) or (time.monotonic() - _failed.get(str(glb), -RETRY_AFTER_S)) < RETRY_AFTER_S:
        return False
    record = _record(install, asset)
    return bool(item_geometry_tag(record)) and item_geometry_tag(record) == worn_geometry_tag(record)


def glb_for(install: Install, settings: dict, asset: dict, variant: str = "preview", log=print) -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {list(VARIANTS)}")
    from . import loadout
    out = models_dir(install) / f"{_safe(asset['record'])}.{FILE_TAG.get(variant, variant)}.glb"
    if variant == "details":
        return _with_details(install, settings, asset, out, log)
    with _lock(str(out)):
        if (out.exists() and out.stat().st_size > 0
                and not (asset["kind"] == "entity" and (_export_again(out) or _old_worn_colors(install, asset, out)))):
            if asset["kind"] == "entity":
                if "fps_weapons" in (asset.get("subcategory") or ""):
                    complete_weapon(out, install, settings, asset, log)
                place_interiors(out, install, asset, log)
                fix_interior_hulls(out, log)
                trim_interiors(out, asset, log)
                fix_floating_parts(out, log)
                reattach_orphans(out, log)
                fix_port_parts(out, log)
                loadout.fix_missing_parts(out, install, settings, asset, variant, log)
                fix_tagged_geometry(out, install, settings, log)
                drop_empty_meshes(out, log)
                fix_borrowed_meshes(out, log)
                fix_item_meshes(out, log)
                clean_wear(out, log)
                fix_metal_color(out, log)
                mark_ship_paint(out, _record(install, asset))
            return out
        errors = []
        _drop_old(install, asset, variant)
        if asset["kind"] == "entity":
            command, lod = VARIANTS[variant]
            record = _record(install, asset)
            tag = item_geometry_tag(record)
            try:
                export_entity(settings, command, install, asset, out, lod, tag, log)
                if variant == "preview" and out.exists() and out.stat().st_size > PREVIEW_MAX_BYTES:
                    # The hull keeps its detail: the distance mesh (LOD 2) is torn into jagged
                    # triangles that break up the paint. "Full detail" has the interior.
                    log("large ship: leaving the interior out of the viewer model (Full detail has it)")
                    export_entity(settings, "export_entity_preview_light", install, asset, out, "1", tag, log)
                if variant == "preview" and out.exists() and asset.get("category") in VEHICLES:
                    from . import smallparts
                    smallparts.fill(out, install, settings, asset, tag, log)
                if out.exists() and "fps_weapons" in (asset.get("subcategory") or ""):
                    complete_weapon(out, install, settings, asset, log)
                if out.exists():
                    place_interiors(out, install, asset, log)
                    fix_interior_hulls(out, log)
                    trim_interiors(out, asset, log)
                    fix_floating_parts(out, log)
                    reattach_orphans(out, log)
                    fix_port_parts(out, log)
                    loadout.fix_missing_parts(out, install, settings, asset, variant, log)
                    fix_tagged_geometry(out, install, settings, log)
                    drop_empty_meshes(out, log)
                    fix_borrowed_meshes(out, log)
                    fix_item_meshes(out, log)
                    if tag and tag == worn_geometry_tag(record):
                        from . import wearpaint
                        wearpaint.paint_worn(out, install, settings, log)
                    clean_wear(out, log)
                    fix_metal_color(out, log)
                    mark_ship_paint(out, record)
                    _failed.pop(str(out), None)
                    return out
                errors.append("StarBreaker finished but wrote no file")
            except tools.ToolError as e:
                errors.append(str(e))
                log(f"entity export failed for {asset['record']}, trying raw geometry: {str(e)[-500:]}")
            _failed[str(out)] = time.monotonic()
            try:
                out.unlink(missing_ok=True)     # half a file would be taken for the model
            except OSError:
                pass  # open in the viewer; the raw geometry replaces it
        geometry = json.loads(asset.get("geometry") or "[]")
        # A .cdf only wraps a mesh (some guns: an empty attachment list that StarBreaker
        # rejects); try the meshes it would load, which share its name.
        meshes = [g for g in geometry if not g.lower().endswith(".cdf")]
        for g in geometry:
            if g.lower().endswith(".cdf"):
                meshes += [g[:-4] + ext for ext in (".cga", ".cgf", ".skin", ".chr")]
        geometry = meshes or geometry
        if asset["kind"] == "entity":
            geometry = [g for g in geometry if not HELPER_GEOMETRY.search(g.replace("\\", "/").rsplit("/", 1)[-1])]
        for geo in geometry[:6]:
            try:
                return _convert_raw(install, settings, geo, out)
            except tools.ToolError as e:
                errors.append(str(e))
        raise tools.ToolError(f"Could not build a model for {asset['record']}:\n" + "\n---\n".join(errors[-3:]))


def _drop_old(install: Install, asset: dict, variant: str) -> None:
    """Remove a model's files under old tags (with their paints and poses): they are stale."""
    stem = _safe(asset["record"])
    for old in models_dir(install).glob(f"{stem}.*"):
        if old.name[len(stem) + 1:].split(".")[0] in OLD_TAGS.get(variant, ()):
            try:
                old.unlink()
            except OSError:
                pass  # open in the viewer; it goes next time


def _with_details(install: Install, settings: dict, asset: dict, out: Path, log=print) -> Path:
    """The print model with the decal sheets its panel details come from (see relief.py).
    Those are only in a textured export, which is thrown away once they are copied."""
    from . import relief
    plain = glb_for(install, settings, asset, "print", log)
    if asset["kind"] != "entity":
        return plain
    with _lock(str(out)):
        if out.exists() and out.stat().st_size > 0 and out.stat().st_mtime >= plain.stat().st_mtime:
            return out
        _drop_old(install, asset, "details")
        log("exporting the decal layer for the panel details")
        textured = out.with_name(out.name + ".tmp.glb")
        part = out.with_name(out.name + ".part")
        try:
            source = None
            if plain.stat().st_size <= DETAILS_MAX_BYTES:
                record = _record(install, asset)
                try:
                    export_entity(settings, VARIANTS["details"][0], install, asset, textured, "0",
                                  item_geometry_tag(record), log)
                    source = textured if textured.exists() else None
                except tools.ToolError as e:
                    log(f"no textured export at full detail ({str(e).strip().splitlines()[-1][:200]}), using the viewer model's")
            source = source or glb_for(install, settings, asset, "preview", log)
            shutil.copyfile(plain, part)
            n = relief.add_sheets(part, source, log)
            log(f"{n} decal sheet(s) with panel details" if n else "this model has no decals with height maps")
            add_texture_tones(part, source, log)
            replace_file(part, out)
            return out
        except (tools.ToolError, OSError, ValueError, KeyError) as e:
            log(f"panel details from decals skipped: {e}")
            return plain
        finally:
            for f in (textured, part):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass


def package_for(install: Install, settings: dict, asset: dict, lod: str = "1", log=print) -> Path:
    """Export an entity as a StarBreaker decomposed package (with animations) and
    return its scene.json, which the StarBreaker Blender add-on imports."""
    if asset["kind"] != "entity":
        raise tools.ToolError("Animated export works for ships, vehicles and items, not raw geometry files")
    out = models_dir(install) / f"{_safe(asset['record'])}.animated"
    with _lock(str(out)):
        found = sorted(out.glob("Packages/**/scene.json"))
        if found:
            return found[0]
        log("exporting animated package (geometry, textures and animation clips)")
        export_entity(settings, "export_entity_animated", install, asset, out, lod,
                      item_geometry_tag(_record(install, asset)), log)
        found = sorted(out.glob("Packages/**/scene.json"))
        if not found:
            raise tools.ToolError(f"StarBreaker wrote no scene.json under {out}")
        return found[0]


def _record(install: Install, asset: dict) -> dict | None:
    rel = asset.get("record_path") or ""
    p = catalog.build_dir(install) / "records" / rel
    if not rel or not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tag_key(tag: str) -> str:
    return " ".join(t.lower() for t in re.split(r"[^A-Za-z0-9]+", tag or "") if t)


def own_geometry_tag(record: object) -> str | None:
    """The SubGeometry tag an item record picks for itself, as the record spells it, or None.

    Color versions of a gun (the ParaMed's Oxide, Xanthic and chrome Amalgam) are copies
    of the base record whose weapon component names a tag ("red01"). The game builds the
    item from the SubGeometry entry with that tag, which brings its own material and
    paint colors; without it the export is the base model's."""
    if not isinstance(record, dict):
        return None
    wanted: list[str] = []
    variants: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            t = o.get("geometryTags")
            if isinstance(t, str) and t.strip():
                wanted.append(t)
            if o.get("_Type_") == "SGeometryResourceParams":
                for s in (o.get("Geometry") or {}).get("SubGeometry") or []:
                    if isinstance(s, dict) and (s.get("Tags") or "").strip():
                        variants.append(s["Tags"])
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(record.get("_RecordValue_", record))
    for w in wanted:
        for v in variants:
            if _tag_key(v) == _tag_key(w):
                return v
    return None


def _sub_geometry_tags(record: object) -> list[str]:
    tags: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SGeometryResourceParams":
                for s in (o.get("Geometry") or {}).get("SubGeometry") or []:
                    if isinstance(s, dict) and (s.get("Tags") or "").strip():
                        tags.append(s["Tags"].strip())
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    if isinstance(record, dict):
        walk(record.get("_RecordValue_", record))
    return tags


def worn_geometry_tag(record: object, body: str = "male") -> str | None:
    """The SubGeometry tag of the worn version of armor or clothing, or None.

    Wearables keep a loot crate as their main geometry. The piece itself, with its
    material and the tint palette that makes each color version, is the SubGeometry
    tagged Male or Female. Use the body asked for, else the other one."""
    tags = {t.lower(): t for t in _sub_geometry_tags(record)}
    for want in (body.lower(), "female" if body.lower() == "male" else "male"):
        if want in tags:
            return tags[want]
    return None


def worn_main_skins(record: object, body: str) -> list[str]:
    """The meshes a wearable's record puts on this body by default. Alternates sit a level
    deeper under tags of their own (the same hair flattened for a hat, a stored prop)."""
    out: list[str] = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SGeometryResourceParams":
                for s in (o.get("Geometry") or {}).get("SubGeometry") or []:
                    if isinstance(s, dict) and (s.get("Tags") or "").strip().lower() == body.lower():
                        path = (((s.get("Geometry") or {}).get("Geometry") or {}).get("path") or "").replace("\\", "/")
                        if path and path not in out:
                            out.append(path)
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    if isinstance(record, dict):
        walk(record.get("_RecordValue_", record))
    return out


def item_geometry_tag(record: object, body: str = "male") -> str | None:
    """The tag to export an item with: its own color version, else its worn version."""
    return own_geometry_tag(record) or worn_geometry_tag(record, body)


def export_entity(settings: dict, command: str, install: Install, asset: dict, out: Path, lod: str,
                  tag: str | None = None, log=print) -> None:
    """Run a StarBreaker entity export, built from the item's own color version when it
    names one. StarBreaker before 0.4.0 has no --geometry-tag: export the base model then."""
    if tag:
        try:
            tools.run(settings, command, install, name=asset["record"], out=str(out), lod=lod,
                      extra=["--geometry-tag", tag])
            return
        except tools.ToolError as e:
            if "geometry-tag" not in str(e) and "geometry_tag" not in str(e):
                raise
            log("this StarBreaker can't pick color versions (update the tools): using the base model's paint")
    tools.run(settings, command, install, name=asset["record"], out=str(out), lod=lod)


def _helper_points(scene) -> dict:
    geo = set(scene.graph.nodes_geometry)
    out = {}
    for n in scene.graph.nodes:
        if n not in geo:
            try:
                out[n] = scene.graph.get(n)[0][:3, 3]
            except Exception:
                pass
    return out


COMPLETE_VERSION = 1   # bump to re-check cached gun exports


def complete_weapon(glb: Path, install: Install, settings: dict, asset: dict, log=print) -> bool:
    """Some guns are animated .cga models behind a .cdf, and StarBreaker exports only some
    of their parts (CQ7, Pulverizer, Tripledown, Boomtube body) or puts some in the wrong
    place (Prism: pieces behind and above the gun). Convert the .cga directly once and use
    it when it's clearly more complete, or when the export sticks out past it, keeping
    the magazine StarBreaker placed from the loadout. True if the file was replaced."""
    import trimesh
    mark = glb.with_name(glb.name + ".checked")
    if mark.exists() and mark.read_text().strip() == str(COMPLETE_VERSION):
        return False
    cdfs = [g for g in json.loads(asset.get("geometry") or "[]") if g.lower().endswith(".cdf")]
    replaced = False
    try:
        sc = trimesh.load(str(glb), force="scene")
        if cdfs and sc.geometry:
            raw = glb.with_name(glb.stem + ".raw.glb")
            try:
                for ext in (".cga", ".cgf", ".skin", ".chr"):
                    try:
                        _convert_raw(install, settings, cdfs[0][:-4] + ext, raw)
                        break
                    except tools.ToolError:
                        continue
                else:
                    raise FileNotFoundError
                full = trimesh.load(str(raw), force="scene")
                lo, hi = sc.bounds
                flo, fhi = full.bounds
                missing = (fhi - flo)[2] > 1.15 * (hi - lo)[2]                   # parts left out
                stray = bool(((flo - lo) > 0.10).any() or ((hi - fhi) > 0.10).any())  # parts misplaced
                if full.geometry and (missing or stray):
                    for n in sc.graph.nodes_geometry:   # the magazine only comes with StarBreaker's export
                        if re.search(r"(?i)mgzn|_mag(_|$)|magazine", n):
                            T, g = sc.graph[n]
                            full.add_geometry(sc.geometry[g], node_name=n, geom_name=f"{n}_mesh", transform=T)
                    full.export(str(glb))
                    replaced = True
                    log(f"  {asset['record']}: StarBreaker's export was " + ("incomplete" if missing else "misassembled")
                        + "; using the whole model")
            finally:
                raw.unlink(missing_ok=True)
    except Exception:
        pass
    try:
        mark.write_text(str(COMPLETE_VERSION))
    except OSError:
        pass
    return replaced


def _convert_raw(install: Install, settings: dict, geo_path: str, out: Path, extracted: bool = False) -> Path:
    """extracted: use the files of a worn mesh (.skin and .skinm) if they are there already."""
    geo_path = geo_path.replace("\\", "/").lstrip("/")
    if not geo_path.lower().startswith("data/"):
        geo_path = "Data/" + geo_path
    folder = geo_path.rsplit("/", 1)[0]
    extract_root = catalog.build_dir(install) / "extracted"
    src = _find_case_insensitive(extract_root, geo_path) if extracted and _find_case_insensitive(extract_root, geo_path + "m") else None
    if src is None:
        # Pull the whole folder: CryEngine splits meshes across .cga/.cgam/.cgf/.cgfm files.
        tools.run(settings, "extract_files", install, out=str(extract_root), filter=f"{folder}/*")
        src = _find_case_insensitive(extract_root, geo_path)
    if src is None:
        # The archive's filter is case-sensitive and some records spell paths in lower
        # case (objects/characters/...): find the file's real spelling by its name.
        real = _real_path(install, settings, geo_path)
        if real and real != geo_path:
            tools.run(settings, "extract_files", install, out=str(extract_root),
                      filter=f"{real.rsplit('/', 1)[0]}/*")
            src = _find_case_insensitive(extract_root, real)
    if src is None:
        raise tools.ToolError(f"{geo_path} was not found after extraction")
    data_dir = _find_case_insensitive(extract_root, "Data") or extract_root
    conv_out = out.parent / f".conv_{out.stem}"
    conv_out.mkdir(exist_ok=True)
    tools.run(settings, "convert_geometry", None, tool="cgf_converter",
              input=str(src), objectdir=str(data_dir), out=str(conv_out))
    glbs = sorted(conv_out.rglob("*.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not glbs:
        raise tools.ToolError(f"cgf-converter wrote no .glb for {geo_path}")
    glbs[0].replace(out)
    return out


def _real_path(install: Install, settings: dict, geo_path: str) -> str | None:
    """geo_path as the archive spells it (matched without regard to case), or None."""
    name = geo_path.rsplit("/", 1)[-1]
    try:
        out = tools.run(settings, "list_files", install, filter=f"**/{name}")
    except tools.ToolError:
        return None
    want = geo_path.lower()
    for line in out.splitlines():
        path = line.split("\t")[0].strip().replace("\\", "/")
        if path.lower() == want:
            return path
    return None


def _find_case_insensitive(root: Path, rel: str) -> Path | None:
    cur = root
    for part in Path(rel).parts:
        if not cur.is_dir():
            return None
        match = next((c for c in cur.iterdir() if c.name.lower() == part.lower()), None)
        if match is None:
            return None
        cur = match
    return cur


# ---------- interior placement ----------
# StarBreaker exports a ship's interiors (its .socpak object containers) as nodes
# named "interior_<socpak name>" with an identity transform, so they all pile up
# at the ship's origin. The entity record lists each container's real placement
# (SVehicleObjectContainerParams.Offset, ship space, angles in degrees), which
# matches the ship's own animated_interior_* bones; apply it to those nodes.
# StarBreaker 0.4.0 hangs them on the bone the record names instead, with two slips that
# hang_interiors puts right.

_IDENTITY = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _container_offsets(record: object) -> dict[str, list[float]]:
    found: dict[str, list[float]] = {}

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SVehicleObjectContainerParams" and o.get("fileName") and o.get("Offset"):
                name = o["fileName"].replace("\\", "/").split("/")[-1].rsplit(".", 1)[0].lower()
                found.setdefault(f"interior_{name}", _quatt_matrix(o["Offset"]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(record)
    return found


def _container_bones(record: object) -> dict[str, list[tuple[str, list[float]]]]:
    """interior node name -> (bone, position on the ship) of every place it is used."""
    found: dict[str, list[tuple[str, list[float]]]] = {}

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SVehicleObjectContainerParams" and o.get("fileName") and o.get("boneName"):
                name = o["fileName"].replace("\\", "/").split("/")[-1].rsplit(".", 1)[0].lower()
                pos = (o.get("Offset") or {}).get("Position") or {}
                found.setdefault(f"interior_{name}", []).append(
                    (o["boneName"].lower(), [float(pos.get(k, 0.0)) for k in "xyz"]))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(record)
    return found


# a bone this close to an interior's position on the ship is the one it belongs to
BONE_AT_M = 0.1


def hang_interiors(doc: dict, containers: dict[str, list[tuple[str, list[float]]]]) -> int:
    """Put interiors that hang on the wrong bone, or stand off it, in their place.

    StarBreaker 0.4.0 looks an interior's bone up by name among all parts, mounted items
    included. The Corsair's cabin belongs on the ship's "body", but its wing guns have a
    "body" too, and the whole cabin hung on one of them. And where the bone is a few
    centimeters off the listed position (the Galaxy's rear lifts), it adds that position
    to the bone's, which puts the interior twice as far out. The Constellation Phoenix even
    lists rooms where the shorter Andromeda has them. Returns interiors moved."""
    import numpy as np
    nodes = doc.get("nodes", [])
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}

    def above(i):
        chain = []
        while i in parent and parent[i] not in chain:
            i = parent[i]
            chain.append(i)
        return chain

    def on_ship(i):
        """Position in ship space: everything but the Z-up root above it."""
        m = np.eye(4)
        for k in [i, *above(i)][:-1]:
            m = _node_matrix(nodes[k]) @ m
        return m[:3, 3]

    by_name: dict[str, list[int]] = {}
    for i, nd in enumerate(nodes):
        by_name.setdefault(nd.get("name", "").lower(), []).append(i)
    top = {r for scene in doc.get("scenes", []) for r in scene.get("nodes", [])}
    moved = 0
    for name, places in containers.items():
        for i in by_name.get(name, []):
            p = parent.get(i)
            place = next((pl for pl in places if p is not None and pl[0] == nodes[p].get("name", "").lower()), None)
            if place is None:
                continue    # not hung on a bone: placed by its offset
            bone, pos = place

            def fit(k):
                # the ship's own bone sits where the record says; failing that, it is the
                # one closest to the ship's root, as items hang further out
                return bool(np.abs(on_ship(k) - pos).max() > BONE_AT_M), len(above(k))

            own = [k for k in by_name[bone] if above(k) and above(k)[-1] in top
                   and not any(nodes[a].get("name", "").lower().startswith("interior_") for a in above(k))]
            best = min(own, key=fit, default=p)
            changed = False
            if best != p and (p not in own or fit(best) < fit(p)):
                nodes[p]["children"].remove(i)
                nodes[best].setdefault("children", []).append(i)
                parent[i] = best
                changed = True
            here = _node_matrix(nodes[i])
            if (np.abs(here[:3, 3]).max() > BONE_AT_M and np.abs(here[:3, 3] - pos).max() < BONE_AT_M
                    and np.linalg.norm(on_ship(parent[i]) - pos) < np.linalg.norm(on_ship(parent[i]))):
                for k in ("translation", "rotation", "scale"):
                    nodes[i].pop(k, None)
                nodes[i]["matrix"] = list(_IDENTITY)
                changed = True
            moved += changed
    return moved


def nest_interiors(doc: dict, listed) -> int:
    """Put rooms that belong to another room in there. Returns how many.

    The Constellation Aquila's record lists the cockpit "..._aquila_cockpit", which brings the
    one all Constellations share along, "..._base_cockpit". StarBreaker 0.4.0 writes that one
    right after the room it belongs to, but leaves it in the middle of the ship."""
    nodes = doc.get("nodes", [])
    top = {r for scene in doc.get("scenes", []) for r in scene.get("nodes", [])}
    top |= {c for r in top for c in nodes[r].get("children", [])}
    room, moved = None, 0
    for i, nd in enumerate(nodes):
        name = nd.get("name", "").lower()
        if name in listed:
            room = i
        elif room is not None and i in top and name.startswith("interior_"):
            for other in [*nodes, *doc.get("scenes", [])]:
                key = "children" if "children" in other else "nodes"
                if i in other.get(key, []):
                    other[key].remove(i)
            nodes[room].setdefault("children", []).append(i)
            moved += 1
    return moved


def _quatt_matrix(offset: dict) -> list[float]:
    """CryEngine QuatT with an Ang3 rotation (degrees, applied X then Y then Z) as a glTF column-major matrix."""
    pos, ang = offset.get("Position") or {}, offset.get("Rotation") or {}
    x, y, z = (math.radians(float(ang.get(k, 0.0))) for k in "xyz")
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    # Rz * Ry * Rx, row-major
    r = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
    t = [float(pos.get(k, 0.0)) for k in "xyz"]
    return [r[0][0], r[1][0], r[2][0], 0.0, r[0][1], r[1][1], r[2][1], 0.0,
            r[0][2], r[1][2], r[2][2], 0.0, t[0], t[1], t[2], 1.0]


def _is_identity(node: dict) -> bool:
    if "matrix" in node:
        return all(abs(a - b) < 1e-6 for a, b in zip(node["matrix"], _IDENTITY))
    return not any(k in node for k in ("translation", "rotation", "scale"))


def place_interiors(glb: Path, install: Install, asset: dict, log=print) -> int:
    """Move interior nodes of an exported GLB to their container offsets. Returns how many moved."""
    rec = catalog.build_dir(install) / "records" / (asset.get("record_path") or "")
    if not asset.get("record_path") or not rec.is_file():
        return 0
    try:
        record = json.loads(rec.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    offsets, bones = _container_offsets(record), _container_bones(record)
    if not offsets and not bones:
        return 0
    moved = 0

    def edit(doc) -> bool:
        nonlocal moved
        moved = hang_interiors(doc, bones) + nest_interiors(doc, offsets.keys() | bones.keys())
        nodes = doc.get("nodes", [])
        for scene in doc.get("scenes", []):
            for root in scene.get("nodes", []):
                # Interiors sit next to the ship under the Z-up root node (or at scene level).
                for i in [root, *nodes[root].get("children", [])]:
                    node = nodes[i]
                    m = offsets.get(node.get("name", "").lower())
                    if m and _is_identity(node) and m != _IDENTITY:
                        for k in ("translation", "rotation", "scale"):
                            node.pop(k, None)
                        node["matrix"] = m
                        moved += 1
        return moved > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError:     # open elsewhere; placed on the next load
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    if moved:
        log(f"placed {moved} interior section(s) inside {asset['record']}")
    return moved


def _edit_glb_json(glb: Path, edit) -> bool:
    """Run edit(doc) on the GLB's JSON chunk; rewrite the file if it returns True."""
    with open(glb, "rb") as f:
        magic, version, _ = struct.unpack("<4sII", f.read(12))
        json_len, json_type = struct.unpack("<II", f.read(8))
        if magic != b"glTF" or json_type != 0x4E4F534A:
            return False
        doc = json.loads(f.read(json_len))
        if not edit(doc):
            return False
        body = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        body += b" " * (-len(body) % 4)
        tmp = glb.with_name(glb.name + ".tmp")
        with open(tmp, "wb") as w:
            rest = glb.stat().st_size - 20 - json_len
            w.write(struct.pack("<4sII", b"glTF", version, 12 + 8 + len(body) + rest))
            w.write(struct.pack("<II", len(body), 0x4E4F534A))
            w.write(body)
            shutil.copyfileobj(f, w, 16 * 1024 * 1024)
    tmp.replace(glb)
    return True


def _append_bin(glb: Path, data: bytes) -> None:
    """Add bytes at the end of a GLB's binary chunk (its last one)."""
    data += b"\0" * (-len(data) % 4)
    with open(glb, "r+b") as f:
        magic, version, total, json_len = struct.unpack("<4sIII", f.read(16))
        at = 20 + json_len
        f.seek(at)
        size, kind = struct.unpack("<II", f.read(8))
        if kind != 0x004E4942 or at + 8 + size != total:
            raise ValueError(f"{glb.name} has no binary chunk at its end")
        f.seek(total)
        f.write(data)
        f.seek(at)
        f.write(struct.pack("<I", size + len(data)))
        f.seek(8)
        f.write(struct.pack("<I", total + len(data)))


def bare_metal_color(semantic: dict | None) -> list[float] | None:
    """The spec color (linear rgb) of a material whose main layer is bare metal: next to no
    diffuse and a bright spec. That spec is the color the game shows; the layer's tint only
    touches its diffuse. None for anything else (paint, plastic, a white spec over white)."""
    layers = (semantic or {}).get("layer_manifest") or []
    snap = (layers[0].get("layer_snapshot") or {}) if layers else {}
    try:
        diffuse = [float(v) for v in snap["diffuse"][:3]]
        spec = [float(v) for v in snap["specular"][:3]]
    except (KeyError, TypeError, ValueError):
        return None
    if len(diffuse) < 3 or len(spec) < 3 or max(diffuse) > 0.05 or max(spec) < 0.2:
        return None
    return spec


# the spec color every plain paint has; more than this over black is metal
PLAIN_SPEC = 0.05
# a base texture at least this light and this gray (mean of its pixels, 0-1) only adds detail
DETAIL_TEXTURE = 0.8
# marks a layered material whose color was looked at (its texture is only read once)
OWN_COLOR = "own_color"


def layered_color(semantic: dict | None) -> tuple[list[float], bool] | None:
    """(linear rgb, whether it is metal) of a layered material (LayerBlend_V2: guns, ship
    components) by its main layer: the layer's tint, on metal its spec color scaled by the
    tint. A black tint on metal is one nobody set (the P4-AR's copper, polished aluminum).
    None where the layer says nothing: a white paint."""
    layers = (semantic or {}).get("layer_manifest") or []
    if not layers:
        return None
    snap = layers[0].get("layer_snapshot") or {}
    text = next((a.get("value") for a in layers[0].get("authored_attributes") or [] if a.get("name") == "TintColor"), None)
    try:
        tint = [float(v) for v in str(text or "1,1,1").split(",")[:3]]
        diffuse = [float(v) for v in snap["diffuse"][:3]]
        spec = [float(v) for v in snap["specular"][:3]]
    except (KeyError, TypeError, ValueError):
        return None
    if min(len(tint), len(diffuse), len(spec)) < 3:
        return None
    if max(diffuse) <= 0.05 and max(spec) > PLAIN_SPEC:
        return ([s * t for s, t in zip(spec, tint)] if max(tint) > 0 else spec), True
    if min(diffuse) < 0.7:      # (lighter ones scale a detail map)
        tint = [d * t for d, t in zip(diffuse, tint)]
    return None if min(tint) > 0.99 else (tint, False)


def fix_metal_color(glb: Path, log=print) -> int:
    """Give bare metal and layered materials their own color. The viewer's export multiplies
    a metal layer's diffuse map and tint into the base color, though neither shows on metal:
    the Alpha Wolf's engines came out black, with their grease texture as hard blotches. On
    layered materials it leaves the tint out (white guns on the Hornet F7A Mk II), counts it
    twice, or adds another layer's map. Parts in a palette color are left to the paint step,
    without such a map. Returns materials fixed."""
    looks: dict[int, tuple[bool, bool]] = {}

    def texture(doc: dict, ref: dict) -> tuple[bool, bool]:
        """(only adds detail, is one flat color)"""
        import io

        import numpy as np
        from PIL import Image
        i = ref.get("index")
        if i not in looks:
            try:
                view = doc["bufferViews"][doc["images"][doc["textures"][i]["source"]]["bufferView"]]
                with open(glb, "rb") as f:      # (only this image: a ship's file can be huge)
                    f.seek(12)
                    f.seek(20 + struct.unpack("<I", f.read(4))[0] + 8 + view.get("byteOffset", 0))
                    img = Image.open(io.BytesIO(f.read(view["byteLength"])))
                a = np.asarray(img.convert("RGB").resize((64, 64)), float) / 255.0
                mean = a.mean(axis=(0, 1))
                looks[i] = bool(mean.min() >= DETAIL_TEXTURE and np.ptp(mean) < 0.03), bool(a.std(axis=(0, 1)).max() < 0.06)
            except (KeyError, IndexError, TypeError, OSError, ValueError):
                looks[i] = True, False
        return looks[i]
    fixed = 0

    def edit(doc) -> bool:
        nonlocal fixed
        looked = False
        for m in doc.get("materials", []):
            ex = m.get("extras") or {}
            shader = str(ex.get("shader") or "").lower()
            pbr = m.setdefault("pbrMetallicRoughness", {})
            ref = pbr.get("baseColorTexture")
            if shader == "layerblend_v2" and m.get("alphaMode", "OPAQUE") == "OPAQUE":
                if ex.get(OWN_COLOR) or not ex.get("semantic"):
                    continue
                ex[OWN_COLOR] = True
                looked = True
                if ex.get("palette_tint"):
                    if ref and texture(doc, ref) == (False, True):
                        pbr.pop("baseColorTexture")
                        fixed += 1
                    continue
                found = layered_color(ex.get("semantic"))
                if found is None:
                    continue
                color, metal = found
                drop = bool(ref) and (metal or not texture(doc, ref)[0])
            elif shader == "hardsurface" and not ex.get("palette_tint"):
                color, metal = bare_metal_color(ex.get("semantic")), True
                if color is None:
                    continue
                drop = bool(ref)
            else:
                continue
            cur = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
            color = [*color, cur[3] if len(cur) > 3 else 1.0]
            same = all(abs(x - y) < 1e-4 for x, y in zip(cur, color))
            # (StarBreaker 0.4 marks plain paint as metal)
            shine = 1.0 if metal else pbr.get("metallicFactor", 1.0) if "metallicRoughnessTexture" in pbr else 0.0
            if same and not drop and pbr.get("metallicFactor", 1.0) == shine:
                continue
            pbr["baseColorFactor"], pbr["metallicFactor"] = color, shine
            if drop:
                pbr.pop("baseColorTexture")
            fixed += 1
        return looked or fixed > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError:  # open elsewhere; fixed on the next load
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    if fixed:
        log(f"gave {fixed} metal or layered material(s) their own color")
    return fixed


# marks paint an item's record gives no color: it wears the paint of the ship it is mounted on
SHIP_PAINT = "ship_paint"


def mark_ship_paint(glb: Path, record: dict | None) -> int:
    """Mark the blank white paint of an item whose record names no palette (the Behring
    gatlings' barrels). On a ship's own export such a gun has the ship's colors; exported on
    its own to be swapped in it has none, and paints.repaint fills them in by this mark.
    Returns materials marked."""
    from . import paints
    if not record or paints._palettes_in(record)[0]:
        return 0
    marked = 0

    def edit(doc) -> bool:
        nonlocal marked
        for m in doc.get("materials", []):
            ex = m.get("extras") or {}
            color = (m.get("pbrMetallicRoughness") or {}).get("baseColorFactor") or [1.0, 1.0, 1.0]
            if ex.get("palette_tint") in (1, 2, 3) and not ex.get(SHIP_PAINT) and min(color[:3]) > 0.999:
                ex[SHIP_PAINT] = True
                marked += 1
        return marked > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError:  # open elsewhere; marked on the next load
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    return marked


# A material's own color, for the prints: the average of its texture where each mesh shows it
# ({mesh name: linear rgb}, "" all of them). One sheet of trims has light and dark ones.
TONE = "texture_tone"
TONE_SAMPLES = 20_000       # spots looked at per part
# A grille prints closed, so its color is that of its bars: the lightest LIT of what shows.
# The rest is the shade in and around its holes.
LIT = 0.25


def _plain_white(mat: dict) -> bool:
    f = (mat.get("pbrMetallicRoughness") or {}).get("baseColorFactor") or [1.0, 1.0, 1.0]
    return min(f[:3]) > 0.99


def true_colors(glb: Path) -> dict[str, dict[str, list[float]]]:
    """{material: {mesh: linear rgb, "": the others}} for a print of a model, where the base color isn't what the
    game shows. A layered material that is bare metal has the tint of its layer there: on
    metal that only scales the spec color (the Colossus's fin frames came out white, brighter
    than its white hull). And a textured one is plain white, see add_texture_tones."""
    out: dict[str, dict[str, list[float]]] = {}

    def look(doc) -> bool:
        for m in doc.get("materials", []):
            ex, pbr = m.get("extras") or {}, m.get("pbrMetallicRoughness") or {}
            name, white = m.get("name") or "", _plain_white(m)
            if (str(ex.get("shader") or "").lower() == "layerblend_v2" and not ex.get("palette_tint")
                    and pbr.get("metallicFactor") != 1.0 and "baseColorTexture" not in pbr):
                spec = bare_metal_color(ex.get("semantic"))     # (metallic: has its own color already)
                if spec is not None:
                    tint = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0]
                    out[name] = {"": [float(s) * float(t) for s, t in zip(spec, tint)]}
                    continue
            if white and ex.get(TONE):
                out[name] = ex[TONE]
        return False    # nothing to change
    _edit_glb_json(Path(glb), look)
    return out


def color_on(colors: dict[str, list[float]] | None, part: str) -> list[float] | None:
    """The color of true_colors for a part, which a loader names after its mesh, with a number
    behind it where the mesh has several materials."""
    if not colors:
        return None
    return colors.get(part) or colors.get(re.sub(r"_\d+$", "", part)) or colors.get("")


def add_texture_tones(glb: Path, textured: Path, log=print) -> int:
    """Note on the plain white materials of `glb` what color their texture shows on the model,
    measured on `textured`, the same model exported with its textures. Prints used a neutral
    grey for all of them. What glows with its own texture, as many trims do, is as much
    lighter. Returns the materials noted."""
    import io

    import numpy as np
    from PIL import Image
    doc, bin_, version = _read_glb(Path(glb))
    src, src_bin, _ = _read_glb(Path(textured))
    here = {m.get("name"): m for m in doc.get("materials", []) if _plain_white(m)}
    wanted = {i: m for i, m in enumerate(src.get("materials", []))
              if m.get("name") in here and m.get("alphaMode") != "BLEND" and _plain_white(m)
              and "baseColorTexture" in (m.get("pbrMetallicRoughness") or {})
              and bare_metal_color((m.get("extras") or {}).get("semantic")) is None}

    def pixels(ref: dict, mode: str, size=None):
        view = src["bufferViews"][src["images"][src["textures"][ref["index"]]["source"]]["bufferView"]]
        o = view.get("byteOffset", 0)
        img = Image.open(io.BytesIO(bytes(src_bin[o:o + view["byteLength"]]))).convert(mode)
        return np.asarray(img if size is None or img.size == size else img.resize(size), float) / 255.0

    def linear(a):
        return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)

    def shown(m: dict):
        """(H x W x 3 linear colors, H x W whether it is there)"""
        img = pixels(m["pbrMetallicRoughness"]["baseColorTexture"], "RGBA")
        # a paint layer scales its texture, which the export leaves out (carbon fiber came white)
        layers = ((m.get("extras") or {}).get("semantic") or {}).get("layer_manifest") or [{}]
        scale = (layers[0].get("layer_snapshot") or {}).get("diffuse") or [1.0, 1.0, 1.0]
        color, there = linear(img[..., :3]) * [float(v) for v in scale[:3]], np.ones(img.shape[:2], bool)
        if m.get("alphaMode") == "MASK":
            there = img[..., 3] >= float(m.get("alphaCutoff", 0.5))
        glow = [float(v) for v in m.get("emissiveFactor") or (0.0, 0.0, 0.0)]
        if max(glow) > 0 and "emissiveTexture" in m:
            color = color + linear(pixels(m["emissiveTexture"], "RGB", img.shape[1::-1])) * glow
        return np.clip(color, 0.0, 1.0), there

    maps: dict[int, tuple] = {}
    seen: dict[int, dict[str, list]] = {}
    rng = np.random.default_rng(0)
    for mesh in src.get("meshes", []):
        for p in mesh.get("primitives", []):
            mi, at = p.get("material"), p.get("attributes") or {}
            if mi not in wanted or "TEXCOORD_0" not in at or p.get("mode", 4) != 4:
                continue
            try:
                if mi not in maps:
                    maps[mi] = shown(wanted[mi])
                pos = np.asarray(_accessor(src, src_bin, at["POSITION"]), float)
                uv = np.asarray(_accessor(src, src_bin, at["TEXCOORD_0"]), float)
                f = (np.asarray(_accessor(src, src_bin, p["indices"])).reshape(-1, 3).astype(np.int64)
                     if "indices" in p else np.arange(len(pos)).reshape(-1, 3))
            except (KeyError, IndexError, OSError, ValueError):
                continue
            t = pos[f]
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            if not area.sum() > 0:
                continue
            color, there = maps[mi]
            pick = rng.choice(len(f), TONE_SAMPLES, p=area / area.sum())
            spot = (uv[f[pick]] * rng.dirichlet([1.0, 1.0, 1.0], TONE_SAMPLES)[..., None]).sum(axis=1) % 1.0
            h, w = there.shape
            y, x = np.minimum((spot[:, 1] * h).astype(int), h - 1), np.minimum((spot[:, 0] * w).astype(int), w - 1)
            ok = there[y, x]
            if ok.any():
                seen.setdefault(mi, {}).setdefault(mesh.get("name") or "", []).append((area.sum() * ok.mean(), color[y[ok], x[ok]]))

    def average(found: list, grille: bool) -> list[float]:
        c = np.concatenate([c for _, c in found])
        weight = np.concatenate([np.full(len(c), a / len(c)) for a, c in found])
        if grille:
            order = np.argsort(-c.mean(axis=1), kind="stable")
            c, weight = c[order], weight[order]
            n = int(np.searchsorted(np.cumsum(weight), LIT * weight.sum())) + 1
            c, weight = c[:n], weight[:n]
        return [round(float(v), 4) for v in np.average(c, axis=0, weights=weight)]

    for mi, found in seen.items():
        m, grille = wanted[mi], wanted[mi].get("alphaMode") == "MASK"
        tones = {name: average(some, grille) for name, some in found.items() if name}
        tones[""] = average([x for some in found.values() for x in some], grille)
        here[m.get("name")].setdefault("extras", {})[TONE] = tones
    if seen:
        _write_glb(Path(glb), doc, bin_, version)
        log(f"{len(seen)} textured material(s) with their own color")
    return len(seen)


def drop_empty_meshes(glb: Path, log=print) -> int:
    """Remove references to meshes with no primitives. StarBreaker sometimes writes one
    (the Idris-M's front-left landing gear root), and trimesh, which the print, export
    and figure code load models with, skips such a node together with everything under
    it, so the whole gear leg vanished from prints. Returns references removed."""
    removed = 0

    def edit(doc) -> bool:
        nonlocal removed
        meshes = doc.get("meshes", [])
        for nd in doc.get("nodes", []):
            m = nd.get("mesh")
            if m is not None and (m >= len(meshes) or not meshes[m].get("primitives")):
                del nd["mesh"]
                removed += 1
        return removed > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError:  # open elsewhere; fixed on the next load
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    if removed:
        log(f"removed {removed} empty mesh reference(s) that hid parts from prints")
    return removed


# an exterior model this big inside an interior is a whole hull, not a prop
HULL_FACES = 20_000


def drop_interior_hulls(doc: dict) -> int:
    """Unhook whole ship hulls StarBreaker drops into an interior.

    The Guardian MX's interior lists 22 pieces StarBreaker can't resolve, and each
    comes out as the base Guardian's entire exterior ("Exterior/mrai_guardian.cga",
    420,000 faces) at the piece's spot, so the ship showed five or so hulls stacked
    inside each other. Interiors never carry an exterior model that big. Returns
    references removed."""
    nodes, meshes, acc = doc.get("nodes", []), doc.get("meshes", []), doc.get("accessors", [])

    def faces(m):
        return sum(acc[p["indices"]]["count"] // 3 for p in meshes[m].get("primitives", [])
                   if "indices" in p and p["indices"] < len(acc))

    removed = 0
    for nd in nodes:
        if not nd.get("name", "").lower().startswith("interior_"):
            continue
        todo, seen = list(nd.get("children", [])), set()
        while todo:
            k = todo.pop()
            if k in seen or k >= len(nodes):
                continue
            seen.add(k)
            todo += nodes[k].get("children", [])
            m = nodes[k].get("mesh")
            if m is None or m >= len(meshes):
                continue
            name = meshes[m].get("name", "").replace("\\", "/").lower()
            if "/exterior/" in name and faces(m) > HULL_FACES:
                del nodes[k]["mesh"]
                removed += 1
    return removed


def stray_limit(dist) -> float:
    """How far from a model's middle a part can sit and still belong to it: stray parts
    are a few odd ones beyond a clear gap. A long ship's engines (the Javelin's, 200 m
    back) run on continuously from the hull and stay in. Same rule as the viewer's."""
    import numpy as np
    d = np.sort(np.asarray(dist, dtype=float))
    if len(d) < 20:
        return float("inf")
    start = int(len(d) * 0.9)
    gap = max(2.0, 0.25 * d[start])
    for i in range(max(start, 1), len(d)):
        if d[i] - d[i - 1] > gap:
            return float(d[i - 1]) + 1e-6
    return float("inf")


def drop_stray_interior_parts(doc: dict) -> int:
    """Unhook interior pieces StarBreaker places far outside the ship: a Carrack panel
    sits 100 m off to the side, a Tiburon one 180 m away. They framed the ship as a
    speck and shrank prints. Only interior pieces, and only beyond a clear gap from
    the rest of the model. Returns references removed."""
    import numpy as np
    nodes = doc.get("nodes", [])
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent.setdefault(c, i)
    cache: dict = {}

    def world(i, depth=0):
        if i not in cache:
            p = parent.get(i)
            up = world(p, depth + 1) if p is not None and depth < 200 else np.eye(4)
            cache[i] = up @ _node_matrix(nodes[i])
        return cache[i]

    def inside(i):
        k, n = i, 0
        while k is not None and n < 200:
            if nodes[k].get("name", "").lower().startswith("interior_"):
                return True
            k, n = parent.get(k), n + 1
        return False

    parts = [i for i, nd in enumerate(nodes) if "mesh" in nd]
    if len(parts) < 20:
        return 0
    pos = np.array([world(i)[:3, 3] for i in parts])
    mid = np.median(pos, axis=0)
    dist = np.linalg.norm(pos - mid, axis=1)
    limit = stray_limit(dist)
    removed = 0
    for i, d in zip(parts, dist):
        if d > limit and inside(i):
            del nodes[i]["mesh"]
            removed += 1
    return removed


def _accessor(doc: dict, bin_: bytes, ai: int):
    import numpy as np
    a = doc["accessors"][ai]
    bv = doc["bufferViews"][a["bufferView"]]
    comp = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride, isz = bv.get("byteStride", 0), np.dtype(comp).itemsize * nc
    if stride and stride != isz:
        raw = np.frombuffer(bin_, np.uint8, count=stride * (a["count"] - 1) + isz, offset=start)
        return raw[np.arange(a["count"])[:, None] * stride + np.arange(isz)].copy().view(comp).reshape(a["count"], nc)
    return np.frombuffer(bin_, comp, count=a["count"] * nc, offset=start).reshape(a["count"], nc)


def part_boxes(doc: dict, bin_: bytes, pieces: bool = False) -> list[tuple]:
    """(node, world min, world max) of every mesh node, measured on the vertices its
    triangles use (parts share big vertex buffers). With pieces, one box for each piece
    (primitive) of a part instead, as ((node, piece), min, max)."""
    import numpy as np
    nodes, meshes = doc.get("nodes", []), doc.get("meshes", [])
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent.setdefault(c, i)
    cache: dict = {}

    def world(i, depth=0):
        if i not in cache:
            p = parent.get(i)
            cache[i] = (world(p, depth + 1) if p is not None and depth < 200 else np.eye(4)) @ _node_matrix(nodes[i])
        return cache[i]

    local: dict = {}
    out = []
    for i, nd in enumerate(nodes):
        m = nd.get("mesh")
        if m is None or m >= len(meshes):
            continue
        if m not in local:
            pts = {}
            for n, p in enumerate(meshes[m].get("primitives", [])):
                if "POSITION" not in p.get("attributes", {}):
                    continue
                pos = _accessor(doc, bin_, p["attributes"]["POSITION"])
                if "indices" in p:
                    pos = pos[np.unique(_accessor(doc, bin_, p["indices"]).ravel())]
                if len(pos):
                    pts[n] = (pos.min(0).astype(float), pos.max(0).astype(float))
            if pts and not pieces:
                pts = {None: (np.min([b[0] for b in pts.values()], 0), np.max([b[1] for b in pts.values()], 0))}
            local[m] = pts
        w = world(i)
        for n, (lo, hi) in local[m].items():
            # a box's 8 corners are enough to place it
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            wc = corners @ w[:3, :3].T + w[:3, 3]
            out.append(((i, n) if pieces else i, wc.min(0), wc.max(0)))
    return out


# parts this far apart (or 1% of the model's size, if more) don't touch
FLOAT_GAP_M = 0.5


def _touching_groups(lo, hi, gap: float):
    """Label boxes that touch (within gap), directly or through others."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(lo)
    order = np.argsort(lo[:, 0])
    a, b = lo[order] - gap / 2, hi[order] + gap / 2
    # sorted by where they start, a box can only touch the ones that start before it ends
    ends = np.searchsorted(a[:, 0], b[:, 0], side="right")
    ay, az, by, bz = a[:, 1], a[:, 2], b[:, 1], b[:, 2]
    rows, cols = [], []
    for i in range(n):
        s = slice(i + 1, ends[i])
        hit = np.flatnonzero((ay[s] <= by[i]) & (by[s] >= ay[i]) & (az[s] <= bz[i]) & (bz[s] >= az[i]))
        rows.append(np.full(len(hit), i, np.int32))
        cols.append((hit + i + 1).astype(np.int32))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    lab = connected_components(coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(n, n)), directed=False)[1]
    out = np.empty(n, int)
    out[order] = lab
    return out


# a piece of a part has to be further off than a whole part before it counts as stray
PIECE_GAP_M = 2.0
BITS_SHARE = 0.01       # stray triangles are less than this share of the model's


def detached_pieces(doc: dict, bin_: bytes) -> dict[int, list[int]]:
    """Pieces of a part far off the ship while the rest of the part sits in it: the
    Prowler's right component housing has one 60 m to the side. Only pieces that are
    astray wherever their mesh is used. Returns {mesh: [piece, ...]}."""
    import numpy as np
    boxes = part_boxes(doc, bin_, pieces=True)
    if len(boxes) < 20:
        return {}
    lo = np.array([b[1] for b in boxes])
    hi = np.array([b[2] for b in boxes])
    size = float(np.linalg.norm(hi.max(0) - lo.min(0)))
    lab = _touching_groups(lo, hi, max(PIECE_GAP_M, 0.03 * size))
    ids, counts = np.unique(lab, return_counts=True)
    main = ids[np.argmax(counts)]
    mm = lab == main
    main_size = float(np.linalg.norm(hi[mm].max(0) - lo[mm].min(0)))
    astray, home = set(), set()
    for g, c in zip(ids, counts):
        mem = np.where(lab == g)[0]
        extent = float(np.linalg.norm(hi[mem].max(0) - lo[mem].min(0)))
        off = g != main and c < max(5, 0.05 * len(boxes)) and extent < 0.2 * main_size
        for k in mem:
            node, piece = boxes[k][0]
            (astray if off else home).add((doc["nodes"][node]["mesh"], piece))
    out: dict[int, list[int]] = {}
    for m, piece in sorted(astray - home):
        out.setdefault(m, []).append(piece)
    # a part that's astray as a whole is detached_parts' business
    return {m: ps for m, ps in out.items() if any(h[0] == m for h in home)}


def detached_parts(doc: dict, bin_: bytes) -> list[int]:
    """Small groups of parts that touch nothing of the ship: an interior piece floating
    above every Avenger, a Carrack panel 100 m off to the side, the Hyun's cooler 10 m
    out, the 300 series' gear hinge, the Starlite's name plate. A group goes when it
    holds under 5% of the parts and is under a fifth of the ship's size."""
    import numpy as np
    boxes = part_boxes(doc, bin_)
    if len(boxes) < 20:
        return []
    lo = np.array([b[1] for b in boxes])
    hi = np.array([b[2] for b in boxes])
    size = float(np.linalg.norm(hi.max(0) - lo.min(0)))
    lab = _touching_groups(lo, hi, max(FLOAT_GAP_M, 0.01 * size))
    ids, counts = np.unique(lab, return_counts=True)
    main = ids[np.argmax(counts)]
    mm = lab == main
    main_size = float(np.linalg.norm(hi[mm].max(0) - lo[mm].min(0)))
    out = []
    for g, c in zip(ids, counts):
        if g == main:
            continue
        mem = np.where(lab == g)[0]
        extent = float(np.linalg.norm(hi[mem].max(0) - lo[mem].min(0)))
        if c < max(5, 0.05 * len(boxes)) and extent < 0.2 * main_size:
            out += [boxes[k][0] for k in mem]
    return out


def detached_bits(doc: dict, bin_: bytes, skip=()) -> dict[tuple[int, int], object]:
    """Triangles far off the ship inside a piece that otherwise sits in it: some lamps in the
    890 Jump's cargo bay have a copy 23 m below the hull. The model is sorted into coarse
    cells; what has an empty one all around it and is small counts as astray. Returns
    {(mesh, piece): which of its triangles go}. skip: nodes that are going anyway."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nodes, meshes, worlds = doc.get("nodes", []), doc.get("meshes", []), _world_matrices(doc)
    boxes = [b for b in part_boxes(doc, bin_) if b[0] not in skip]
    if len(boxes) < 20:
        return {}
    low, high = np.min([b[1] for b in boxes], 0), np.max([b[2] for b in boxes], 0)
    gap = max(PIECE_GAP_M, 0.03 * float(np.linalg.norm(high - low)))
    dims = np.floor((high - low) / gap).astype(np.int64) + 3      # (an empty cell on every side)

    def cells(node, prim):
        """(triangle, cell) wherever the piece's triangles reach."""
        pos = _accessor(doc, bin_, prim["attributes"]["POSITION"])
        idx = _accessor(doc, bin_, prim["indices"]).ravel() if "indices" in prim else np.arange(len(pos))
        w = worlds[node]
        tri = pos[idx[:len(idx) // 3 * 3]].reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
        tri = tri.reshape(-1, 3, 3)
        # big triangles are looked at in steps of half a cell
        steps = np.ceil(2 * np.ptp(tri, axis=1).max(axis=1, initial=0) / gap).astype(int).clip(1)
        cell, found = int(np.prod(dims)), [np.zeros(0, np.int64)]
        for n in np.unique(steps):
            every = np.flatnonzero(steps == n)
            u, v = (x.ravel() for x in np.meshgrid(np.arange(n + 1), np.arange(n + 1)))
            on = u + v <= n
            bary = np.column_stack([n - u - v, u, v])[on] / n
            for ids in np.array_split(every, 1 + len(every) * len(bary) // 1_000_000):
                pts = np.einsum("pk,tkc->tpc", bary, tri[ids])
                c = (np.floor((pts - low) / gap).astype(np.int64) + 1).clip(0, dims - 1)
                c = (c[..., 0] * dims[1] + c[..., 1]) * dims[2] + c[..., 2]
                found.append(np.unique(ids[:, None] * cell + c))
        both = np.concatenate(found)
        return (both // cell, both % cell), len(tri)

    # which cells the ship fills, and how much is in each
    found, filled = [], {}
    for i, _, _ in boxes:
        m = nodes[i]["mesh"]
        for n, prim in enumerate(meshes[m].get("primitives", [])):
            if "POSITION" not in prim.get("attributes", {}) or prim.get("mode", 4) != 4:
                continue
            (_, c), _ = cells(i, prim)
            keys, counts = np.unique(c, return_counts=True)
            for k, x in zip(keys.tolist(), counts.tolist()):
                filled[k] = filled.get(k, 0) + x
            found.append((i, m, n, keys))
    if not filled:
        return {}
    keys = np.array(sorted(filled))
    counts = np.array([filled[k] for k in keys.tolist()], float)
    rows, cols = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                near = keys + (dx * dims[1] + dy) * dims[2] + dz
                at = np.searchsorted(keys, near).clip(max=len(keys) - 1)
                hit = np.flatnonzero(keys[at] == near)
                rows.append(hit)
                cols.append(at[hit])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    lab = connected_components(coo_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(keys),) * 2), directed=False)[1]
    size = np.bincount(lab, weights=counts)
    main = int(np.argmax(size))
    place = np.column_stack([keys // (dims[1] * dims[2]), keys // dims[2] % dims[1], keys % dims[2]])
    across = lambda g: float(np.linalg.norm(np.ptp(place[lab == g], axis=0) + 1)) * gap  # noqa: E731
    away = [g for g in range(len(size)) if g != main and size[g] < BITS_SHARE * size.sum() and across(g) < 0.2 * across(main)]
    astray = keys[np.isin(lab, away)]
    if not len(astray):
        return {}
    at_home = {(m, n) for _, m, n, own in found if not np.isin(own, astray).any()}   # somewhere it's in place, so it stays
    out: dict = {}
    for i, m, n, _ in found:
        if (m, n) in at_home or "skin" in nodes[i]:     # (bones place a skinned part, not its node)
            continue
        (tri, c), count = cells(i, meshes[m]["primitives"][n])
        gone = np.zeros(count, bool)
        gone[tri[np.isin(c, astray)]] = True
        out[m, n] = gone & out.get((m, n), True)
    return {k: g for k, g in out.items() if g.any() and not g.all()}


# Decals are painted onto a surface. One this far from every other surface hangs in
# the air: the Alpha Wolf carries the older Wolf's headlight glows, which sit under
# a hull that isn't there any more.
DECAL_GAP_M = 0.2


def _is_decal(mat: dict) -> bool:
    attrs = ((mat.get("extras") or {}).get("semantic") or {}).get("authored_attributes") or []
    shader = next((str(a.get("value") or "") for a in attrs if a.get("name") == "Shader"), "")
    if shader:
        return "decal" in shader.lower()
    return bool(re.search(r"(^|_)decal", mat.get("name") or "", re.I))


def _world_matrices(doc: dict) -> dict:
    import numpy as np
    nodes = doc.get("nodes", [])
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent.setdefault(c, i)
    cache: dict = {}

    def world(i, depth=0):
        if i not in cache:
            p = parent.get(i)
            cache[i] = (world(p, depth + 1) if p is not None and depth < 200 else np.eye(4)) @ _node_matrix(nodes[i])
        return cache[i]
    return {i: world(i) for i, nd in enumerate(nodes) if nd.get("mesh") is not None}


def stray_decals(doc: dict, bin_: bytes) -> list[int]:
    """Parts made only of decals that lie on no surface of the model (most of their
    points are over DECAL_GAP_M from anything else)."""
    import numpy as np
    from scipy.spatial import cKDTree
    nodes, meshes, mats = doc.get("nodes", []), doc.get("meshes", []), doc.get("materials", [])
    decal_mat = [_is_decal(m) for m in mats]
    worlds = _world_matrices(doc)
    local: dict = {}

    def triangles(m):
        if m not in local:
            out = []
            for p in meshes[m].get("primitives", []):
                if "POSITION" not in p.get("attributes", {}) or p.get("mode", 4) != 4:
                    continue
                pos = _accessor(doc, bin_, p["attributes"]["POSITION"])   # parts share big buffers:
                idx = _accessor(doc, bin_, p["indices"]).ravel() if "indices" in p else np.arange(len(pos))
                idx = idx[: len(idx) // 3 * 3]                            # copy only what's used
                out.append(pos[idx].astype(np.float32).reshape(-1, 3, 3))
            local[m] = np.concatenate(out) if out else np.zeros((0, 3, 3), np.float32)
        return local[m]

    decals, hull = [], []
    for i, w in worlds.items():
        m = nodes[i]["mesh"]
        if m >= len(meshes):
            continue
        prims = [p for p in meshes[m].get("primitives", []) if "POSITION" in p.get("attributes", {})]
        if not prims:
            continue
        only_decals = all(isinstance(p.get("material"), int) and p["material"] < len(mats)
                          and decal_mat[p["material"]] for p in prims)
        (decals if only_decals else hull).append(i)
    if not decals or not hull:
        return []

    # Decal points, a few per decal, and the 1 m cells around them
    def cell_key(c):
        c = c + (1 << 20)
        return (c[..., 0] << 42) | (c[..., 1] << 21) | c[..., 2]
    probes: dict = {}
    for i in decals:
        t = triangles(nodes[i]["mesh"])
        if not len(t):
            continue
        w = worlds[i]
        p = np.unique(t.reshape(-1, 3), axis=0) @ w[:3, :3].T + w[:3, 3]
        if len(p) > 64:
            p = p[np.linspace(0, len(p) - 1, 64).astype(int)]
        probes[i] = p
    if not probes:
        return []
    allp = np.concatenate(list(probes.values()))
    offs = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
    near_keys = np.unique(cell_key(np.floor(allp).astype(np.int64)[:, None, :] + offs).ravel())

    # the other surfaces' triangles that reach those cells, filed by cell
    tri_list, cell_of, tri_of = [], [], []
    count = 0
    for i in hull:
        t = triangles(nodes[i]["mesh"])
        if not len(t):
            continue
        w = worlds[i].astype(np.float32)
        t = t @ w[:3, :3].T + w[:3, 3]
        lo, hi = np.floor(t.min(1)).astype(np.int64), np.floor(t.max(1)).astype(np.int64)
        small = np.all(hi - lo <= 1, axis=1)
        keys, ids = [], []
        # small triangles: the up to 8 cells their box touches
        for d in offs[(offs >= 0).all(1)]:
            c = np.minimum(lo[small] + d, hi[small])
            keys.append(cell_key(c))
            ids.append(np.nonzero(small)[0])
        # big ones: every cell of their box that's near a decal
        for k in np.nonzero(~small)[0]:
            span = hi[k] - lo[k] + 1
            if np.prod(span) > 2_000_000:
                continue
            g = np.stack(np.meshgrid(*[np.arange(x, y + 1) for x, y in zip(lo[k], hi[k])], indexing="ij"), -1).reshape(-1, 3)
            keys.append(cell_key(g))
            ids.append(np.full(len(g), k))
        keys, ids = np.concatenate(keys), np.concatenate(ids)
        hit = np.isin(keys, near_keys)
        if not hit.any():
            continue
        used, inv = np.unique(ids[hit], return_inverse=True)
        tri_list.append(t[used])
        cell_of.append(keys[hit])
        tri_of.append(inv + count)
        count += len(used)
    if not tri_list:
        return list(probes)
    tris_all = np.concatenate(tri_list).astype(float)
    cell_of, tri_of = np.concatenate(cell_of), np.concatenate(tri_of)
    order = np.argsort(cell_of)
    cell_of, tri_of = cell_of[order], tri_of[order]

    out = []
    for i, p in probes.items():
        cells = np.unique(cell_key(np.floor(p).astype(np.int64)))
        lo_i, hi_i = np.searchsorted(cell_of, cells, "left"), np.searchsorted(cell_of, cells, "right")
        cand = np.unique(np.concatenate([tri_of[x:y] for x, y in zip(lo_i, hi_i)] or [np.zeros(0, int)]))
        if not len(cand):
            out.append(i)
            continue
        on = np.zeros(len(p), bool)
        for c in range(0, len(cand), 4096):
            t = tris_all[cand[c:c + 4096]]
            lo_t, hi_t = t.min(1) - DECAL_GAP_M, t.max(1) + DECAL_GAP_M
            pi, ti = np.nonzero(np.all((p[:, None] >= lo_t[None]) & (p[:, None] <= hi_t[None]), axis=2) & ~on[:, None])
            if len(pi):
                close = _point_triangle_distance(p[pi], t[ti]) <= DECAL_GAP_M
                on[pi[close]] = True
            if on.all():
                break
        if on.mean() <= 0.1:
            out.append(i)
    return out


def _point_triangle_distance(p, t):
    """Distance from each point (k, 3) to its triangle (k, 3, 3)."""
    import numpy as np
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp, cp = p - b, p - c
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    q = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]    # over the face

    def seg(s0, s1):    # off the face: the nearest point of an edge
        e = s1 - s0
        u = np.clip(((p - s0) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-20), 0, 1)
        return np.linalg.norm(p - (s0 + e * u[:, None]), axis=-1)
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    return np.where(inside, np.linalg.norm(p - q, axis=-1), np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a)))


def fix_floating_parts(glb: Path, log=print) -> int:
    """Drop parts floating free of the ship, once per model file (it reads the whole model)."""
    import numpy as np
    mark = glb.with_name(glb.name + ".floating")
    try:
        if mark.exists() and mark.read_text().strip() == f"5:{glb.stat().st_mtime_ns}":
            return 0
    except OSError:
        pass
    try:
        doc, bin_, _ = _read_glb(glb)
        drop = set(detached_parts(doc, bin_))
        strays = set(stray_decals(doc, bin_)) - drop
        drop |= strays
        pieces = detached_pieces(doc, bin_)
        bits = {(m, n): gone for (m, n), gone in detached_bits(doc, bin_, drop).items() if n not in pieces.get(m, ())}
    except (OSError, ValueError, KeyError, IndexError) as e:
        log(f"couldn't check {glb.name} for floating parts: {e}")
        return 0
    if drop or pieces or bits:
        added = bytearray()

        def edit(d) -> bool:
            for i in drop:
                d["nodes"][i].pop("mesh", None)
            for (m, n), gone in bits.items():
                prim = d["meshes"][m]["primitives"][n]
                idx = (_accessor(doc, bin_, prim["indices"]).ravel() if "indices" in prim
                       else np.arange(d["accessors"][prim["attributes"]["POSITION"]]["count"]))
                left = idx[:len(gone) * 3].reshape(-1, 3)[~gone].ravel().astype("<u4")
                d["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_) + len(added), "byteLength": left.nbytes})
                d["accessors"].append({"bufferView": len(d["bufferViews"]) - 1, "componentType": 5125, "count": len(left), "type": "SCALAR"})
                prim["indices"] = len(d["accessors"]) - 1
                added.extend(left.tobytes())
            if added:
                d["buffers"][0]["byteLength"] = len(bin_) + len(added)
            for m, gone in pieces.items():
                d["meshes"][m]["primitives"] = [p for n, p in enumerate(d["meshes"][m]["primitives"]) if n not in gone]
            return True
        try:
            _edit_glb_json(glb, edit)
            if added:
                _append_bin(glb, bytes(added))
        except OSError:
            glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
            return 0
        if bits:
            log(f"removed {sum(int(g.sum()) for g in bits.values())} stray triangle(s), far off the ship")
        if drop:
            log(f"removed {len(drop)} part(s) floating free of the ship"
                + (f" ({len(strays)} decal(s) lying on nothing)" if strays else ""))
        if pieces:
            log(f"removed {sum(map(len, pieces.values()))} stray piece(s) of parts, far off the ship")
    try:
        mark.write_text(f"5:{glb.stat().st_mtime_ns}")
    except OSError:
        pass
    return len(drop) + sum(map(len, pieces.values())) + len(bits)


def fix_interior_hulls(glb: Path, log=print) -> int:
    removed = 0

    def edit(doc) -> bool:
        nonlocal removed
        hulls = drop_interior_hulls(doc)
        strays = 0  # far-off pieces go with the floating ones (fix_floating_parts)
        removed = hulls + strays
        if strays:
            log(f"removed {strays} interior piece(s) placed far outside the ship")
        return removed > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError:
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    if removed:
        log(f"removed {removed} stray copies of the hull from the interior")
    return removed


def trim_interiors(glb: Path, asset: dict, log=print) -> int:
    """Leave out the walls of a ship's rooms that reach through its hull (interiors.py)."""
    if asset.get("category") not in VEHICLES:
        return 0
    from . import interiors
    try:
        return interiors.hide(glb, log)
    except (OSError, ValueError, KeyError, IndexError) as e:
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        log(f"couldn't look for rooms that reach out of the hull: {e}")
        return 0


def reattach_orphans(glb: Path, log=print) -> int:
    """Hang loadout items that StarBreaker left out of the scene back on their hardpoint.

    When an item's own skeleton has a bone named like the ship's hardpoint it mounts on
    (the Idris's spinal railgun has its own "hardpoint_nose_railgun"), StarBreaker
    parents the item to that inner bone instead of the ship's. The item then hangs from
    itself: a loop no viewer, slicer or exporter reaches, so the part silently vanishes.
    Move each such item to the reachable node of the same name. Returns items moved."""
    moved = 0

    def edit(doc) -> bool:
        nonlocal moved
        nodes = doc.get("nodes", [])
        scene = doc.get("scenes", [{}])[doc.get("scene", 0)] if doc.get("scenes") else {}

        def reach():
            seen, todo = set(), list(scene.get("nodes", []))
            while todo:
                k = todo.pop()
                if k in seen or k >= len(nodes):
                    continue
                seen.add(k)
                todo += nodes[k].get("children", [])
            return seen

        def subtree(i):
            seen, todo = set(), [i]
            while todo:
                k = todo.pop()
                if k in seen:
                    continue
                seen.add(k)
                todo += nodes[k].get("children", [])
            return seen

        reachable = reach()
        by_name: dict[str, list[int]] = {}
        for i in reachable:
            if nodes[i].get("name"):
                by_name.setdefault(nodes[i]["name"], []).append(i)
        for p, nd in enumerate(nodes):
            if p in reachable or not nd.get("children"):
                continue
            targets = by_name.get(nd.get("name", ""), [])
            if not targets:
                continue
            for c in list(nd["children"]):
                if c in reachable or p not in subtree(c):
                    continue  # only items that hang from themselves
                # prefer the ship's empty mount point of that name
                h = min(targets, key=lambda t: len(nodes[t].get("children", [])))
                nd["children"].remove(c)
                nodes[h].setdefault("children", []).append(c)
                moved += 1
                reachable |= subtree(c)
                log(f"reattached {nodes[c].get('name', c)} to {nodes[h].get('name')}")
        return moved > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError as e:  # the file is open elsewhere (a viewer); fixed on the next load
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        log(f"couldn't update {glb.name} yet ({e.strerror}); it's repaired next time it's loaded")
        return 0
    return moved


def _node_matrix(nd: dict):
    import numpy as np
    if "matrix" in nd:
        return np.array(nd["matrix"], dtype=float).reshape(4, 4).T
    x, y, z, w = nd.get("rotation", [0.0, 0.0, 0.0, 1.0])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * np.array(nd.get("scale", [1.0, 1.0, 1.0]))
    m[:3, 3] = nd.get("translation", [0.0, 0.0, 0.0])
    return m


def mount_port_parts(doc: dict) -> list[tuple[str, str]]:
    """Hang a modular weapon's parts on the ports of the weapon they belong to.

    Ship guns are built from parts: the Ares Inferno's Behring gatling has a barrel,
    firing mechanism, power array and ventilation, each mounted on a port of the gun
    ("hardpoint_bar", "hardpoint_mec", "hardpoint_pow", "hardpoint_ven"). StarBreaker
    puts each part at its port's position but hangs it on the ship with the ship's
    rotation, not the port's. Where the gun is mounted rolled (the Ares's sits on its
    side) the parts come out turned 90 degrees: the ventilation box stuck out beside the
    gun instead of sitting inside its housing. A part is recognized by its port's name
    inside its own model name ("behr_bal_gat_s7_ven_1" for "hardpoint_ven") and by
    sitting exactly at the port. Returns (part, port) names moved."""
    import numpy as np
    nodes = doc.get("nodes", [])
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent.setdefault(c, i)
    cache: dict[int, object] = {}

    def world(i, seen=()):
        if i not in cache:
            p = parent.get(i)
            up = world(p, seen + (i,)) if p is not None and p not in seen else np.eye(4)
            cache[i] = up @ _node_matrix(nodes[i])
        return cache[i]

    def ancestors(i):
        out, k = set(), i
        while k in parent and parent[k] not in out:
            k = parent[k]
            out.add(k)
        return out

    ports = [i for i, nd in enumerate(nodes)
             if re.fullmatch(r"(?i)hardpoint_[a-z]{3,}", nd.get("name", "")) and not nd.get("children")]
    moved = []
    for h in ports:
        suffix = nodes[h]["name"].split("_", 1)[1].lower()
        token = re.compile(rf"(?i)_{re.escape(suffix)}(?:_|\d|$)")
        hw, above = world(h), ancestors(h)
        for c in list(parent):
            nd = nodes[c]
            if c == h or c in above or nd.get("name", "").lower().startswith("hardpoint_"):
                continue
            if parent[c] not in above:
                continue  # only parts hung on something the port's weapon also hangs from
            names = [nd.get("name", "")] + [nodes[k].get("name", "") for k in nd.get("children", [])]
            if not any(token.search(n.replace("\\", "/").split("/")[-1]) for n in names):
                continue
            cw = world(c)
            if np.linalg.norm(cw[:3, 3] - hw[:3, 3]) > 1e-3 or np.allclose(cw[:3, :3], hw[:3, :3], atol=1e-4):
                continue
            nodes[parent[c]]["children"].remove(c)
            nodes[h].setdefault("children", []).append(c)
            for k in ("matrix", "translation", "rotation", "scale"):
                nd.pop(k, None)
            parent[c] = h
            cache.clear()
            moved.append((nd.get("name", str(c)), nodes[h]["name"]))
            break
    return moved


def fix_port_parts(glb: Path, log=print) -> int:
    moved = []

    def edit(doc) -> bool:
        moved.extend(mount_port_parts(doc))
        return bool(moved)

    try:
        if _edit_glb_json(glb, edit):
            log(f"turned {len(moved)} weapon part(s) to match their mount: " + ", ".join(p for p, _ in moved))
    except OSError:
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
    return len(moved)


# ---------- tagged variant geometry ----------
# An item's geometry can list variants under SubGeometry, picked by a tag ("Left",
# "Right"). Crusader copied the Freelancer thruster template for the Starlifter, so its
# thrusters still carry the Freelancer's left and right engines as tagged variants. The
# game shows the item's own model; StarBreaker uses the variant instead, so a 10 m
# Freelancer engine (red and gray) sticks out under the hull and into the cargo bay
# where each small Crusader VTOL and main thruster should be. Swap the item's own
# model back in (converted with cgf-converter, which has no UVs: plain material).

TAGGED_VERSION = 1
# cgf-converter writes glTF Y-up; StarBreaker's items sit in CryEngine Z-up space
_Y_UP_TO_CRY = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
_PART_MATERIAL = {"name": "thruster_part", "pbrMetallicRoughness": {
    "baseColorFactor": [0.30, 0.30, 0.32, 1.0], "metallicFactor": 0.6, "roughnessFactor": 0.5}}


def _stem(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()


def _folder(path: str) -> str:
    return path.replace("\\", "/").lower().lstrip("/").removeprefix("data/").rsplit("/", 1)[0]


def _model(path: str) -> str:
    """Maker and model from a geometry file name: "crus_starlifter" from CRUS_Starlifter_VTOL_R.cga."""
    return "_".join(_stem(path).split("_")[:2])


def tagged_geometry(record: object) -> tuple[str, set[str]] | None:
    """(own geometry path, stems of its leftover tagged variants) for an item record, or None.

    StarBreaker picks a tagged variant when the tag ("right") appears in the mount's name.
    That's right for real left and right parts of the same model (the Arrow's, Hawk's
    and 350r's thrusters), so only variants of another model in another folder count:
    geometry left over from the template the item was copied from (the Starlifter's
    thrusters point at misc_freelancer/, the Carrack's at the 600i's)."""
    found = []

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SGeometryResourceParams":
                node = o.get("Geometry") or {}
                own = (((node.get("Geometry") or {}).get("Geometry") or {}).get("path") or "")
                paths = [((s.get("Geometry") or {}).get("Geometry") or {}).get("path") or ""
                         for s in node.get("SubGeometry") or [] if (s.get("Tags") or "").strip()]
                tagged = {_stem(p) for p in paths if p and _folder(p) != _folder(own)
                          and _model(p) != _model(own)}
                if own and tagged and _stem(own) not in tagged:
                    found.append((own, tagged))
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(record)
    return found[0] if found else None


def _read_glb(path: Path) -> tuple[dict, bytes, int]:
    return _split_glb(path.read_bytes())


def _split_glb(data: bytes) -> tuple[dict, bytes, int]:
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    json_len, _ = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + json_len])
    rest = data[20 + json_len:]
    bin_ = b""
    if len(rest) >= 8:
        blen, _ = struct.unpack_from("<II", rest, 0)
        bin_ = rest[8:8 + blen]
    return doc, bin_, version


def _glb_pieces(doc: dict, bin_: bytes, version: int = 2) -> list[bytes]:
    """The bytes of a GLB file, in order."""
    body = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    body += b" " * (-len(body) % 4)
    bin_ += b"\0" * (-len(bin_) % 4)
    return [struct.pack("<4sII", b"glTF", version, 12 + 8 + len(body) + 8 + len(bin_)),
            struct.pack("<II", len(body), 0x4E4F534A), body,
            struct.pack("<II", len(bin_), 0x004E4942), bin_]


def _write_glb(path: Path, doc: dict, bin_: bytes, version: int = 2) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as w:
        w.writelines(_glb_pieces(doc, bin_, version))
    replace_file(tmp, path)


def replace_file(src: Path, dst: Path, tries: int = 20) -> None:
    """src.replace(dst), retried for a few seconds: on Windows the swap fails while
    another job (the viewer download, a print) still has dst open."""
    import time
    for i in range(tries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.25)


def graft_part(doc: dict, bin_: bytes, part: dict, part_bin: bytes, material: int) -> tuple[bytes, dict]:
    """Copy a part GLB's meshes into doc (one shared plain material, skinning dropped).
    Returns the new binary chunk and the part's root nodes, ready to be instanced with
    instance_part()."""
    bin_ += b"\0" * (-len(bin_) % 4)
    offset = len(bin_)
    bin_ += part_bin
    doc.setdefault("buffers", [{}])[0]["byteLength"] = len(bin_)
    bv0, acc0, mesh0 = len(doc.setdefault("bufferViews", [])), len(doc.setdefault("accessors", [])), \
        len(doc.setdefault("meshes", []))
    for bv in part.get("bufferViews", []):
        doc["bufferViews"].append({**bv, "buffer": 0, "byteOffset": bv.get("byteOffset", 0) + offset})
    for a in part.get("accessors", []):
        a = dict(a)
        if "bufferView" in a:
            a["bufferView"] += bv0
        doc["accessors"].append(a)
    for m in part.get("meshes", []):
        prims = []
        for p in m.get("primitives", []):
            attrs = {k: v + acc0 for k, v in p.get("attributes", {}).items() if not k.startswith(("JOINTS_", "WEIGHTS_"))}
            q = {"attributes": attrs, "material": material, "mode": p.get("mode", 4)}
            if "indices" in p:
                q["indices"] = p["indices"] + acc0
            prims.append(q)
        doc["meshes"].append({"name": m.get("name", ""), "primitives": prims})
    scene = part.get("scenes", [{}])[part.get("scene", 0)]
    return bin_, {"part": part, "mesh0": mesh0, "roots": scene.get("nodes", [])}


def instance_part(doc: dict, grafted: dict, name: str) -> int:
    """Add a copy of a grafted part's node tree under a new node (Y-up to Z-up); returns it."""
    part, nodes = grafted["part"], doc["nodes"]

    def copy(i):
        src = part["nodes"][i]
        nd = {k: v for k, v in src.items() if k in ("name", "matrix", "translation", "rotation", "scale")}
        if "mesh" in src:
            nd["mesh"] = src["mesh"] + grafted["mesh0"]
        k = len(nodes)
        nodes.append(nd)
        kids = [copy(c) for c in src.get("children", [])]
        if kids:
            nodes[k]["children"] = kids
        return k

    wrap = len(nodes)
    nodes.append({"name": name, "matrix": list(_Y_UP_TO_CRY)})
    nodes[wrap]["children"] = [copy(r) for r in grafted["roots"]]
    return wrap


def fix_tagged_geometry(glb: Path, install: Install, settings: dict, log=print) -> int:
    """Replace tagged variant geometry StarBreaker chose over an item's own model (the
    Starlifter's thrusters were Freelancer engines). Returns items fixed."""
    mark = glb.with_name(glb.name + ".tagged")
    stamp = lambda: f"{TAGGED_VERSION}:{glb.stat().st_size}"  # noqa: E731  (a new export is checked again)
    try:
        if mark.read_text().strip() == stamp():
            return 0
    except OSError:
        pass
    doc, bin_, version = _read_glb(glb)
    nodes = doc.get("nodes", [])
    swaps = []   # (item node, bad child, own geometry path)
    records: dict[str, tuple | None] = {}
    con = None
    try:
        for hp in nodes:
            if not (hp.get("name") or "").lower().startswith("hardpoint_"):
                continue
            for it in hp.get("children", []):
                item = nodes[it].get("name") or ""
                kids = [(c, (nodes[c].get("name") or "").lower()) for c in nodes[it].get("children", [])]
                if not item or not kids:
                    continue
                if item not in records:
                    records[item] = None
                    con = con or catalog.connect(install)
                    row = con.execute("SELECT record_path FROM assets WHERE record = ? COLLATE NOCASE "
                                      "AND kind = 'entity'", (item,)).fetchone()
                    rec = catalog.build_dir(install) / "records" / row[0] if row and row[0] else None
                    if rec and rec.is_file():
                        try:
                            records[item] = tagged_geometry(json.loads(rec.read_text(encoding="utf-8")))
                        except (OSError, ValueError):
                            pass
                tg = records[item]
                if not tg:
                    continue
                for c, cname in kids:
                    if cname in tg[1]:
                        swaps.append((it, c, tg[0]))
    except FileNotFoundError:
        return 0
    finally:
        if con is not None:
            con.close()
    fixed = 0
    if swaps:
        parts_dir = models_dir(install) / "parts"
        parts_dir.mkdir(exist_ok=True)
        doc.setdefault("materials", []).append(dict(_PART_MATERIAL))
        material = len(doc["materials"]) - 1
        grafted: dict[str, dict | None] = {}
        for it, bad, own in swaps:
            key = _stem(own)
            if key not in grafted:
                grafted[key] = None
                part_glb = parts_dir / f"{_safe(key)}.glb"
                try:
                    if not part_glb.exists():
                        _convert_raw(install, settings, own, part_glb)
                    part, part_bin, _ = _read_glb(part_glb)
                    bin_, g = graft_part(doc, bin_, part, part_bin, material)
                    grafted[key] = g
                except (tools.ToolError, OSError, ValueError) as e:
                    if "not found" not in str(e):  # no own model in the game files: the variant is all there is
                        log(f"couldn't convert {own}: {e}")
            g = grafted[key]
            if g is None:
                continue
            kids = nodes[it]["children"]
            kids.remove(bad)
            kids.append(instance_part(doc, g, key))
            fixed += 1
        if fixed:
            _write_glb(glb, doc, bin_, version)
            log(f"swapped {fixed} item(s) built from leftover variant geometry back to their own model")
    try:
        mark.write_text(stamp())
    except OSError:
        pass
    return fixed


def _has_weights(mesh: dict) -> bool:
    """True for a mesh made to be bent by a skeleton. A node with a skin has to keep one:
    without the weights the viewer can't load the model at all."""
    return any("JOINTS_0" in p.get("attributes", {}) for p in mesh.get("primitives", []))


def _base_name(s) -> str:
    return re.sub(r"(_\d+)+$", "", str(s or "").lower())


def rebind_borrowed_meshes(doc: dict) -> tuple[int, int]:
    """Give parts that borrowed another part's mesh their own back.

    StarBreaker numbers each item's meshes as it goes, and the ranges overlap, so a part
    can end up drawing another part's mesh: the Storm AA's fins drew the whole body, the
    Wolf's missile pod the body, the Redeemer's thruster cover plate a 19 m wing thruster
    standing on end, the Idris's dashboard buttons chair bases. Meshes carry their part's
    name, so a part whose mesh is named for another part, while a part of that name also
    uses it, borrowed it. It gets the unused mesh of its own name (the one numbered among
    its neighbours' meshes), or one its namesakes use, or none at all. Returns
    (rebound, dropped)."""
    nodes, meshes = doc.get("nodes", []), doc.get("meshes", [])
    users: dict[int, list[int]] = {}
    for i, nd in enumerate(nodes):
        m = nd.get("mesh")
        if m is not None and m < len(meshes):
            users.setdefault(m, []).append(i)
    by_name: dict[str, list[int]] = {}
    for m, me in enumerate(meshes):
        by_name.setdefault(_base_name(me.get("name")), []).append(m)
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent.setdefault(c, i)
    def item_path(i):
        # the part's names up to its item's model (the first name with capitals), so a
        # size 5 mount's pitch_part isn't matched with a size 4 mount's
        out, seen = [], set()
        while i is not None and i not in seen:
            seen.add(i)
            name = nodes[i].get("name") or ""
            out.append(_base_name(name))
            if out[1:] and name != name.lower():
                break
            i = parent.get(i)
        return tuple(out)

    borrowed = []
    for m, us in users.items():
        mname = _base_name(meshes[m].get("name"))
        if not mname or not any(_base_name(nodes[i].get("name")) == mname for i in us):
            continue
        borrowed += [i for i in us if nodes[i].get("name") and _base_name(nodes[i]["name"]) != mname]
    rebound = dropped = 0
    for i in borrowed:
        own = _base_name(nodes[i]["name"])
        wrong = nodes[i]["mesh"]
        cands = [c for c in by_name.get(own, []) if c != wrong
                 and _has_weights(meshes[c]) == ("skin" in nodes[i])]
        if not cands:
            del nodes[i]["mesh"]
            dropped += 1
            continue
        # neighbours: meshes of the other parts of the same item (siblings and parent)
        p = parent.get(i)
        near = [nodes[k]["mesh"] for k in ([p] if p is not None else []) + (nodes[p].get("children", []) if p is not None else [])
                if k != i and "mesh" in nodes[k]]
        ref = sorted(near)[len(near) // 2] if near else wrong
        unused = [c for c in cands if not users.get(c)]
        mine = item_path(i)
        same = [c for c in cands if any(item_path(u) == mine for u in users.get(c, []))]
        pool = same or unused or [c for c in cands if all(_base_name(nodes[u].get("name")) == own for u in users.get(c, []))] or cands
        best = min(pool, key=lambda c: abs(c - ref))
        nodes[i]["mesh"] = best
        users.setdefault(best, []).append(i)
        rebound += 1
    return rebound, dropped


def fix_borrowed_meshes(glb: Path, log=print) -> int:
    counts = (0, 0)

    def edit(doc) -> bool:
        nonlocal counts
        counts = rebind_borrowed_meshes(doc)
        return sum(counts) > 0

    try:
        _edit_glb_json(glb, edit)
    except OSError:
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    if sum(counts):
        log(f"gave {counts[0]} part(s) their own mesh back" + (f", removed {counts[1]} that had none" if counts[1] else ""))
    return sum(counts)


def fix_item_meshes(glb: Path, log=print) -> int:
    """Give every part of a repeated loadout item the mesh most copies use. Returns fixes.

    Only parts their names can tell apart are compared. StarBreaker 0.4.0 hangs a ship's
    whole interior on a hardpoint ("hardpoint_oc_rear"), so it looks like one item with
    hundreds of nameless parts, or several of one name: those aren't copies of each other.
    Treating them so turned the Constellations' interiors into rows of the same lamp, and
    their fire extinguishers, which have a skin, stopped the viewer from loading the ship."""
    fixed = 0

    def edit(doc) -> bool:
        nonlocal fixed
        nodes, meshes, acc = doc.get("nodes", []), doc.get("meshes", []), doc.get("accessors", [])

        def faces(mi):
            return sum(acc[p["indices"]]["count"] // 3 for p in meshes[mi]["primitives"] if "indices" in p)

        # (item name, path of part names inside it) -> [(node index, face count)]
        groups: dict[tuple, list] = {}
        copy_of: dict[int, int] = {}   # part -> the item copy it belongs to

        def walk(i, item, rel, copy=None):
            nd = nodes[i]
            name = nd.get("name", "")
            if item is not None and "mesh" in nd and i not in copy_of:
                copy_of[i] = copy
                groups.setdefault((item, rel), []).append((i, faces(nd["mesh"])))
            for c in nd.get("children", []):
                child = nodes[c].get("name", "")
                if name.lower().startswith("hardpoint_"):
                    walk(c, child, (), c)       # a loadout item mounted on a hardpoint
                elif item is not None:
                    walk(c, item, rel + (child,), copy)
                else:
                    walk(c, None, ())

        for scene in doc.get("scenes", []):
            for root in scene.get("nodes", []):
                walk(root, None, ())
        # A mesh also bound to a different part somewhere else was handed out twice:
        # StarBreaker numbers each copy's meshes in sequence and the ranges overlap.
        users: dict[int, set] = {}
        for key, members in groups.items():
            for i, _ in members:
                users.setdefault(nodes[i]["mesh"], set()).add(key)
        for key, members in groups.items():
            if len(members) < 2:
                continue
            if not key[0] or not all(key[1]) or len({copy_of[i] for i, _ in members}) < len(members):
                continue  # nameless, or one copy has several of the name: no telling which is which
            borrowed = {i for i, _ in members if len(users[nodes[i]["mesh"]]) > 1}
            voters = [(i, fc) for i, fc in members if i not in borrowed] or members
            counts: dict[int, int] = {}
            for _, fc in voters:
                counts[fc] = counts.get(fc, 0) + 1
            ranked = sorted(counts.items(), key=lambda kv: -kv[1])
            if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
                continue  # no clear answer
            best = ranked[0][0]
            good_mesh = nodes[next(i for i, fc in voters if fc == best)]["mesh"]
            for i, fc in members:
                if fc != best and _has_weights(meshes[good_mesh]) == ("skin" in nodes[i]):
                    nodes[i]["mesh"] = good_mesh
                    fixed += 1
        # A mount (gimbal, turret) part bound to the very mesh of an item mounted under it
        # is the same mix-up with no good copy to borrow from; drop it from the mount.
        parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
        for i, nd in enumerate(nodes):
            if "mesh" not in nd:
                continue
            k, seen = i, {i}
            # some exports list a node under two parents, which can make this map cyclic
            while k in parent and parent[k] not in seen:
                k = parent[k]
                seen.add(k)
                if nodes[k].get("mesh") == nd["mesh"]:
                    del nodes[k]["mesh"]
                    fixed += 1
                    break
        return fixed > 0

    if _edit_glb_json(glb, edit):
        log(f"fixed {fixed} mis-bound part mesh(es) on repeated loadout items")
    return fixed


# ---------- wear baked into paint ----------
#
# The game's layered materials hold a paint layer and a wear layer (bare or dark metal),
# and a mask says where wear may show. The game shows next to none of it on a new ship or
# item. StarBreaker blends the wear layer in at full strength wherever the mask has any
# (the white Colossus bomb came out mottled dark gray), tints the paint twice, and hands
# the mask over as an occlusion map too, which darkens it again. The mask is the one image
# both slots share, so the blend can be recognized and undone from the model alone.
#
# A material in a palette color (palette_tint) keeps that color as its factor: painting
# finds it there and swaps it for the paint's. Its texture holds the layer's own tint
# times the paint texture, so the blotchy texture gives way to a flat one in the layer's
# clean color instead (the white ParaMed kept its gray blotches while these were skipped).

WEAR_VERSION = 2      # bump when the rules below change: cached models are checked again
WEAR_FIT = 0.6        # share of the color texture's variation the wear mask has to explain
WEAR_FIT_KNOWN = 0.3  # enough once another material has shown the image to be a wear mask
WEAR_SIZE = 64        # both images are compared at this size


def _srgb_to_linear(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(v: float) -> float:
    v = min(max(v, 0.0), 1.0)
    return v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055


def _wear_blend(color, mask):
    """Fit color = (1 - mask) * paint + mask * wear, per channel. Returns (paint, wear,
    share of the variation explained), or None when either image is flat."""
    import numpy as np
    m, c = mask.reshape(-1), color.reshape(-1, 3)
    total = float(((c - c.mean(0)) ** 2).sum())
    if m.std() < 0.01 or total < 1e-6:
        return None
    a = np.stack([1.0 - m, m], 1)
    ends = np.linalg.lstsq(a, c, rcond=None)[0]
    return ends[0], ends[1], 1.0 - float(((c - a @ ends) ** 2).sum()) / total


def _paint_level(paint, tint) -> float | None:
    """How bright the paint layer's own texture is (0 to 1, sRGB) once its tint is taken
    out, or None when the blend's paint end isn't this layer's paint. A real occlusion map
    fits a blend too, but one whose masked-off end is black whatever the tint."""
    top = max(range(3), key=lambda i: tint[i])
    if tint[top] <= 0.02:
        return 1.0 if max(paint) <= 0.05 else None   # black paint: nothing to measure
    level = float(paint[top]) / float(tint[top])
    return min(level, 1.0) if 0.25 <= level <= 1.15 else None


def unbake_wear(doc: dict, image, flat=None) -> int:
    """Give layered materials their clean paint color back; returns materials changed.
    image(i) is image i as a small square RGB float array, or None. flat(rgb) adds a flat
    sRGB color texture and returns its texture index; without it, materials in a palette
    color are left alone."""
    textures = doc.get("textures", [])

    def source(ref):
        try:
            return textures[ref["index"]].get("source")
        except (KeyError, IndexError, TypeError):
            return None

    found = []   # (material, mask image, paint level, fit, layers, paint end)
    for m in doc.get("materials", []):
        ex, pbr = m.get("extras") or {}, m.get("pbrMetallicRoughness") or {}
        layers = ex.get("layers") or []
        color, mask = source(pbr.get("baseColorTexture")), source(m.get("occlusionTexture"))
        if not layers or color is None or mask is None or color == mask:
            continue
        a, b = image(color), image(mask)
        fit = _wear_blend(a, b[..., 0]) if a is not None and b is not None else None
        if fit is None:
            continue
        level = _paint_level(fit[0], layers[0].get("tint_color") or [1.0, 1.0, 1.0])
        if level is not None:
            found.append((m, mask, level, fit[2], layers, fit[0]))
    wear_masks = {mask for _, mask, _, share, _, _ in found if share >= WEAR_FIT}
    changed = 0
    for m, mask, level, share, layers, paint in found:
        if mask not in wear_masks or share < WEAR_FIT_KNOWN:
            continue
        pbr = m["pbrMetallicRoughness"]
        if (m.get("extras") or {}).get("palette_tint"):
            if flat is None:
                continue
            # the layer's tint is a linear color, as the factor of a material without a
            # palette is; the export multiplied it into the sRGB texture, a shade too dark
            tint = layers[0].get("tint_color") or [1.0, 1.0, 1.0]
            k = _srgb_to_linear(level)
            pbr["baseColorTexture"] = {"index": flat([_linear_to_srgb(float(t) * k) for t in tint]), "texCoord": 0}
            del m["occlusionTexture"]
        else:
            base = pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0]
            k = _srgb_to_linear(level)
            pbr["baseColorFactor"] = [*(float(c) * k for c in base[:3]), base[3] if len(base) > 3 else 1.0]
            del pbr["baseColorTexture"], m["occlusionTexture"]
        # what's left is the base layer, and paint isn't metal: StarBreaker 0.4 marks every
        # material with a white specular color fully metallic, which turned the white
        # Colossus gray ("synthetic/painted_metal_02" under "metal/weapon_bare_01" wear)
        path = str(layers[0].get("path") or "").replace("\\", "/").lower()
        if path and "/metal/" not in "/" + path and "metallicRoughnessTexture" not in pbr:
            pbr["metallicFactor"] = 0.0
        changed += 1
    return changed


def clean_wear(glb: Path, log=print) -> int:
    """Take the wear pattern StarBreaker blends into painted materials back out. Rewriting
    the model makes its posed, painted and swapped copies rebuild. Returns materials cleaned."""
    import io

    import numpy as np
    from PIL import Image
    mark = glb.with_name(glb.name + ".wear")
    stamp = lambda: f"{WEAR_VERSION}:{glb.stat().st_mtime_ns}"  # noqa: E731
    changed = 0
    try:
        if mark.exists() and mark.read_text().strip() == stamp():
            return 0
        from .paints import _add_texture
        doc, bin_, version = _read_glb(glb)
        small: dict[int, object] = {}
        flats: dict[tuple, int] = {}

        def image(i):
            if i not in small:
                small[i] = None
                try:
                    view = doc["bufferViews"][doc["images"][i]["bufferView"]]
                    o = view.get("byteOffset", 0)
                    img = Image.open(io.BytesIO(bin_[o:o + view["byteLength"]])).convert("RGB")
                    small[i] = np.asarray(img.resize((WEAR_SIZE, WEAR_SIZE), Image.BOX), float) / 255.0
                except (KeyError, IndexError, OSError, ValueError):
                    pass
            return small[i]

        def flat(rgb):
            nonlocal bin_
            key = tuple(int(round(c * 255)) for c in rgb)
            if key not in flats:
                buf = io.BytesIO()
                Image.new("RGB", (4, 4), key).save(buf, "PNG")
                bin_, flats[key] = _add_texture(doc, bin_, buf.getvalue())
            return flats[key]

        changed = unbake_wear(doc, image, flat)
        if changed:
            _write_glb(glb, doc, bin_, version)
        mark.write_text(stamp())
    except OSError:  # open elsewhere; cleaned on the next load
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        return 0
    if changed:
        log(f"took baked-in wear off {changed} painted material(s)")
    return changed
