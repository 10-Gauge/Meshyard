"""What the game data says about a vehicle: role, crew, speed, handling and the
components it comes with.

Everything is read from the records the index already keeps on disk, so looking a
ship up doesn't start any tool. A number the records don't hold is left out.
"""

from __future__ import annotations

import functools
from pathlib import Path

from . import catalog, loadout
from .installs import Install

# component types worth listing, in the order they are shown
PARTS = {"Shield": "Shields", "PowerPlant": "Power plants", "Cooler": "Coolers",
         "QuantumDrive": "Quantum drive", "Radar": "Radar"}
ARMS = {"WeaponGun": "Guns", "WeaponMining": "Mining lasers", "SalvageHead": "Salvage heads",
        "TractorBeam": "Tractor beams", "Missile": "Missiles", "Bomb": "Bombs"}
FUEL = {"FuelTank": "hydrogen", "QuantumFuelTank": "quantum"}

VERSION = 1    # of the facts kept beside the index (browse.py)


@functools.lru_cache(maxsize=4)
def _texts(path: str, stamp: float) -> dict[str, str]:
    return catalog.parse_localization(Path(path))


def texts(install: Install) -> dict[str, str]:
    for p in sorted((catalog.build_dir(install) / "localization").rglob("global.ini")):
        return _texts(str(p), p.stat().st_mtime)
    return {}


def _component(record: dict, kind: str) -> dict:
    for c in loadout._components(record):
        if isinstance(c, dict) and c.get("_Type_") == kind:
            return c
    return {}


def _number(value) -> float | None:
    """A positive number, or None: the records use 0 and -1 for "not set"."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def facts(install: Install, asset: dict) -> dict:
    """What the records say about one vehicle; {} for anything else. See _facts."""
    con = catalog.connect(install)
    try:
        return _facts(install, con, {}, asset)
    finally:
        con.close()


def facts_of(install: Install, assets: list[dict]) -> dict[str, dict]:
    """{record: facts} of many vehicles: they share most of their components, so reading
    them together is a lot quicker than one by one."""
    con = catalog.connect(install)
    cache: dict[str, dict | None] = {}
    out = {}
    try:
        for a in assets:
            try:
                if f := _facts(install, con, cache, a):
                    out[a["record"]] = f
            except (AttributeError, TypeError, ValueError):    # a record in a shape of its own
                continue
    finally:
        con.close()
    return out


def _facts(install: Install, con, cache: dict, asset: dict) -> dict:
    """{career, role, crew, size, speed, turn, shield, fuel, parts, arms}"""
    record = loadout._read(install, asset.get("record_path") or "")
    vehicle = _component(record, "VehicleComponentParams") if record else {}
    if not vehicle:
        return {}
    words = texts(install)

    def text(key) -> str:
        found = words.get(str(key or "").lstrip("@").lower(), "")
        return found if catalog._usable(found) else ""

    box = vehicle.get("maxBoundingBoxSize") or {}
    size = [_number(box.get(a)) for a in "xyz"]
    out: dict = {"career": text(vehicle.get("vehicleCareer")), "role": text(vehicle.get("vehicleRole")),
                 "crew": int(_number(vehicle.get("crewSize")) or 0) or None,
                 "size": size if all(size) else None,         # meters: wide, long, high
                 "speed": {}, "turn": {}, "shield": None, "fuel": {}}
    parts: dict[tuple[str, str, int], int] = {}
    arms: dict[tuple[str, str, int], int] = {}
    health = 0.0

    def walk(entries: list, depth: int) -> None:
        nonlocal health
        seen: set[str] = set()
        for e in entries or []:
            if not isinstance(e, dict) or not e.get("itemPortName") or depth > 5:
                continue
            port = str(e["itemPortName"]).lower()
            if port in seen:    # listed twice, but a port holds one item
                continue
            seen.add(port)
            name, r = loadout._lookup(install, con, cache, e)
            if r is None:
                continue
            flight = _component(r, "IFCSParams")
            if flight and not out["speed"]:
                out["speed"] = {k: v for k, key in (("combat", "scmSpeed"), ("boost", "boostSpeedForward"), ("top", "maxSpeed"))
                                if (v := _number(flight.get(key)))}
                turn = flight.get("maxAngularVelocity") or {}
                out["turn"] = {k: v for k, axis in (("pitch", "x"), ("yaw", "z"), ("roll", "y"))
                               if (v := _number(turn.get(axis)))}
            info = loadout.item_info(r)
            kind = info["type"]
            if kind in FUEL:
                tank = (_component(r, "ResourceContainer").get("capacity") or {}).get("standardCargoUnits")
                out["fuel"][FUEL[kind]] = round(out["fuel"].get(FUEL[kind], 0) + (_number(tank) or 0), 2)
            into = parts if kind in PARTS else arms if kind in ARMS else None
            if into is not None:
                label = text((loadout._attach_def(r).get("Localization") or {}).get("Name")) or catalog.humanize(name)
                into[kind, label, info["size"]] = into.get((kind, label, info["size"]), 0) + 1
                health += _number(_component(r, "SCItemShieldGeneratorParams").get("MaxShieldHealth")) or 0
            if kind not in ARMS:
                walk(((e.get("loadout") or {}).get("entries")) or loadout._default_entries(r), depth + 1)

    walk(loadout._default_entries(record), 0)
    out["shield"] = health or None

    def listed(found: dict, kinds: dict) -> list[dict]:
        return [{"kind": title, "name": label, "size": size, "count": n} for kind, title in kinds.items()
                for (k, label, size), n in found.items() if k == kind]
    out["parts"] = listed(parts, PARTS)
    out["arms"] = listed(arms, ARMS)
    return out
