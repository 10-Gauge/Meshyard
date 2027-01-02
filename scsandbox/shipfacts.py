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
    """{role, career, crew, speed, turn, shield, parts} of a vehicle; {} for anything else."""
    record = loadout._read(install, asset.get("record_path") or "")
    vehicle = _component(record, "VehicleComponentParams") if record else {}
    if not vehicle:
        return {}
    words = texts(install)

    def text(key) -> str:
        found = words.get(str(key or "").lstrip("@").lower(), "")
        return found if catalog._usable(found) else ""

    out: dict = {"career": text(vehicle.get("vehicleCareer")), "role": text(vehicle.get("vehicleRole")),
                 "crew": int(_number(vehicle.get("crewSize")) or 0) or None, "speed": {}, "turn": {}, "shield": None}
    counts: dict[tuple[str, str], int] = {}
    health = 0.0
    seen: set[str] = set()
    con = catalog.connect(install)
    try:
        cache: dict[str, dict | None] = {}
        for e in loadout._default_entries(record):
            if not isinstance(e, dict) or not e.get("itemPortName"):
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
            kind = loadout.item_info(r)["type"]
            if kind in PARTS:
                label = text((loadout._attach_def(r).get("Localization") or {}).get("Name")) or catalog.humanize(name)
                counts[kind, label] = counts.get((kind, label), 0) + 1
                health += _number(_component(r, "SCItemShieldGeneratorParams").get("MaxShieldHealth")) or 0
    finally:
        con.close()
    out["shield"] = health or None
    out["parts"] = [{"kind": title, "name": label, "count": n} for kind, title in PARTS.items()
                    for (k, label), n in counts.items() if k == kind]
    return out
