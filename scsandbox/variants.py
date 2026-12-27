"""Which of a ship's ports its variant shows or hides.

Ships of a family share one vehicle file. Ports only some of them use are marked
`invisible` or `skipPart` there, and each variant's Modification switches them on or off:
the Cutlass Steel's tail turret is hidden in the Cutlass Black's file. StarBreaker reads
only the shared file, so what a variant switches on is missing from its export and what it
switches off is still there. loadout.fix_missing_parts puts that right from the states here.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from . import catalog, config, models, tools
from .installs import Install

FOLDER = "Data/Scripts/Entities/Vehicles/Implementations/Xml"
_cache: dict[tuple, dict] = {}


def _get(el: ET.Element, name: str) -> str:
    """An attribute whatever its letter case: the files mix minSize and minsize."""
    return next((v for k, v in el.attrib.items() if k.lower() == name.lower()), "")


def _set(el: ET.Element, name: str, value: str) -> None:
    el.set(next((k for k in el.attrib if k.lower() == name.lower()), name), value)


def _states(root: ET.Element) -> dict[str, tuple[bool, bool]]:
    """{port in lower case: (invisible, skipped)}; a part inside a skipped part is skipped too."""
    out: dict[str, tuple[bool, bool]] = {}

    def walk(el: ET.Element, skipped: bool):
        for c in el:
            if c.tag == "Modifications":
                continue
            skip = skipped
            if c.tag == "Part":
                skip = skipped or _get(c, "skipPart") not in ("", "0")
                port = c.find("ItemPort")
                if port is not None and _get(c, "name"):
                    out[_get(c, "name").lower()] = ("invisible" in _get(port, "flags").lower().split(), skip)
            walk(c, skip)
    walk(root, False)
    return out


def _by_id(root: ET.Element) -> dict[str, list[ET.Element]]:
    out: dict[str, list[ET.Element]] = {}
    for el in root.iter():
        if _get(el, "id"):
            out.setdefault(_get(el, "id"), []).append(el)
    return out


def _patch(root: ET.Element, patch: ET.Element) -> None:
    """Each element at the top of a patch file replaces the one with its id."""
    ids = _by_id(root)
    parents = {c: p for p in root.iter() for c in p}
    for new in patch:
        for old in ids.get(_get(new, "id"), []) if _get(new, "id") else []:
            if old is root:
                for k, v in new.attrib.items():
                    _set(root, k, v)
            elif old in parents:
                kids = parents[old]
                kids[list(kids).index(old)] = new
            break


def port_changes(root: ET.Element, modification: str, read) -> dict[str, dict]:
    """{port: {"was_hidden": the shared file marks it invisible, "hidden": the variant doesn't
    show it}}. `read(name)` returns the root of a patch file, or None without one."""
    base = _states(root)
    mod = next((m for m in root.iter("Modification")
                if modification and _get(m, "name").lower() == modification.lower()), None)
    if mod is not None:
        if _get(mod, "patchFile"):
            patch = read(_get(mod, "patchFile"))
            if patch is None:
                return {}
            _patch(root, patch)
        ids = _by_id(root)
        for el in mod.iter("Elem"):
            for target in ids.get(_get(el, "idRef"), []):
                if _get(el, "name"):
                    _set(target, _get(el, "name"), _get(el, "value"))
    return {p: {"was_hidden": base.get(p, (False, False))[0], "hidden": invisible or skipped}
            for p, (invisible, skipped) in _states(root).items()}


def ports(install: Install, asset: dict, settings: dict | None = None, log=print) -> dict[str, dict] | None:
    """port_changes for a ship of the index; {} if it has no vehicle file, None if the
    files can't be read right now."""
    from . import loadout
    rec = loadout._read(install, asset.get("record_path") or "")
    params = next((c for c in loadout._components(rec or {})
                   if isinstance(c, dict) and c.get("_Type_") == "VehicleComponentParams"), {})
    path = str(params.get("vehicleDefinition") or "").replace("\\", "/")
    if not path:
        return {}
    modification = str(params.get("modification") or "")
    root = catalog.build_dir(install) / "vehicles"
    key = (str(root), path.lower(), modification.lower())
    if key in _cache:
        return _cache[key]
    done = root / ".done"
    with models._lock(str(root)):
        if not done.is_file():
            try:
                tools.run(settings or config.load(), "extract_xml", install, out=str(root),
                          regex=r"(?i)Vehicles.Implementations.Xml.*\.xml$")
                done.write_text("")
            except (tools.ToolError, OSError) as e:
                log(f"vehicle files unavailable: {str(e)[-200:]}")
                return None

    def read(rel: str) -> ET.Element | None:
        src: Path | None = models._find_case_insensitive(root, rel)
        try:
            return ET.parse(src).getroot() if src else None
        except (OSError, ET.ParseError):
            return None

    vehicle = read("Data/" + path.removeprefix("Data/").removeprefix("data/"))
    out = {} if vehicle is None else port_changes(
        vehicle, modification, lambda name: read(f"{FOLDER}/{name.replace(chr(92), '/').removesuffix('.xml')}.xml"))
    _cache[key] = out
    return out
