"""Which end of a wing clip is the landed shape, and which the flight one.

A clip's name doesn't say: the Zeus's "wings_deploy" ends with its wing tips upright, the way
it lands, the Reliant's is its landing too, and the Stingray flies at the end of its
"wing_retract". The game's records do. A ship, or a wing that is an item of its own, has
states that set a clip to its start or its end, and the landing gear's state either sets it
straight away (the Zeus's wing tips) or plays a sequence that presses the ship's own "retract
the wings" (the Scorpius, Aurora Mk II, Corsair, Reliant, Fury and Stingray).

The answer is kept beside the rig's scene.json, where blender/gear_pose.py reads it."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import catalog, loadout, models

FILE = "wing_ends.json"
VERSION = 1
WING = re.compile(r"(?i)(^|_)wings?(_|$)")


def _kids(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _kids(v)
    elif isinstance(o, list):
        for v in o:
            yield from _kids(v)


def clip_ends(record: dict) -> dict[str, dict]:
    """{clip: {"landed": 0 or 1, "with_gear": bool}} for the wing clips that a record ties to
    the landing gear: 0 is the clip's start, 1 its end. with_gear: raising the gear also
    takes the wings to their other end; without it that is up to the pilot."""
    marks, clips, types, sequences, shared = {}, {}, [], {}, {}
    everything = list(_kids(record))
    for o in everything:
        if o.get("_Pointer_"):
            marks[o["_Pointer_"]] = o

    def at(ref):
        if isinstance(ref, str) and ref.startswith("_PointsTo_:"):
            return marks.get(ref.split(":", 1)[1])
        return ref if isinstance(ref, dict) else None

    for o in everything:
        kind = o.get("_Type_")
        if kind == "AnimationMovement" and WING.search(str(o.get("animationName") or "")):
            var = at(o.get("variable"))
            if var is not None:
                clips.setdefault(id(var), []).append(o["animationName"])
        elif kind == "SInteractionStateType":
            types.append(o)
        elif kind == "SSharedInteractionParams":
            shared[id(o)] = str(o.get("Name") or "")
    if not clips:
        return {}
    states = [s for t in types for s in map(at, t.get("States") or []) if s]

    def sets(state) -> dict[int, int]:
        """The clips this state takes to one end, by their variable."""
        out = {}
        for e in map(at, state.get("EnterEventDispatchers") or []):
            var = at(e.get("variable")) if e and e.get("_Type_") == "AnimationSetVariable" else None
            if var is not None and id(var) in clips:
                top = float((var.get("range") or {}).get("maximum") or 1.0)
                out[id(var)] = int(float(e.get("value") or 0.0) > top / 2)
        return out

    def settle(state) -> dict[int, int]:
        """The same once the ship has moved on by itself ("retracting", then "retracted")."""
        out, seen = {}, set()
        while state is not None and id(state) not in seen:
            seen.add(id(state))
            out.update(sets(state))
            state = at((at(state.get("StateAutoChange")) or {}).get("NextState"))
        return out

    def pressed(name: str) -> dict[int, int]:
        """What a press of one of the ship's switches leads to, whatever state it is in."""
        out: dict[int, set] = {}
        for s in states:
            for t in map(at, s.get("Interactions") or []):
                switch = at(t.get("Interaction")) if t else None
                to = at(t.get("NextState")) if switch is not None and shared.get(id(switch)) == name else None
                for var, end in settle(to).items() if to is not None else ():
                    out.setdefault(var, set()).add(end)
        return {var: ends.pop() for var, ends in out.items() if len(ends) == 1}

    def effects(state) -> dict[int, int]:
        if state is None:
            return {}
        out = settle(state)
        for entry in (at(state.get("EnterStatePlaySequence")) or {}).get("taskEntries") or []:
            task = at((at(entry) or {}).get("task")) or {}
            if task.get("interaction"):
                out.update(pressed(str(task["interaction"])))
        return out

    found = {}
    for t in types:
        for m in map(at, t.get("StateModifiers") or []):
            if not m or m.get("_Type_") != "LandingGearStateModifier":
                continue
            down = effects(at(m.get("deploying"))) | effects(at(m.get("deployed")))
            up = effects(at(m.get("retracting"))) | effects(at(m.get("retracted")))
            for var in down.keys() | up.keys():
                landed = down.get(var, 1 - up.get(var, 0))
                if up.get(var) == landed:
                    continue      # the same with the gear up and down
                for name in clips[var]:
                    found.setdefault(name, []).append((landed, var in up))
    return {name: {"landed": ends[0][0], "with_gear": all(g for _, g in ends)}
            for name, ends in found.items() if len({e for e, _ in ends}) == 1}


def _stem(path) -> str:
    return re.sub(r"(_skin|_chr)?\.\w+$", "", str(path or "").replace("\\", "/").rsplit("/", 1)[-1].lower())


def _items(install, record: dict) -> list[dict]:
    """The records of everything mounted on the ship that moves clips by its own states."""
    refs, names = set(), set()
    for o in _kids(record):
        if o.get("_Type_") == "SItemPortLoadoutEntryParams":
            ref = o.get("entityClassReference")
            if isinstance(ref, str) and ref:
                refs.add(loadout._rel(ref))
            elif o.get("entityClassName"):
                names.add(str(o["entityClassName"]))
    if names:
        con = catalog.connect(install)
        try:
            for name in names:
                row = con.execute("SELECT record_path FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1", (name,)).fetchone()
                if row and row[0]:
                    refs.add(row[0])
        finally:
            con.close()
    return [r for r in (loadout._read(install, rel) for rel in sorted(refs - {""})) if r]


def for_clips(clips: list[dict], ship: dict, items) -> dict[str, dict]:
    """{clip name in the rig: {"landed": mode, "flight": mode, "with_gear": bool}}, with
    gear_pose.py's names for a clip's ends. items(): the records of what is mounted on the
    ship, only asked for when the ship's own record leaves a wing clip open."""
    modes = ("snap_first", "snap_last")
    wings = {str(c.get("name") or ""): c for c in clips if WING.search(str(c.get("name") or "").rsplit("/", 1)[-1])}
    out: dict[str, dict] = {}

    def take(ends: dict, stems: set | None):
        for name, end in ends.items():
            for own, clip in wings.items():
                rigs = {_stem(s.get("skeleton_path")) for s in clip.get("sources") or []}
                if own.lower() != name.lower() or (stems is not None and rigs and not rigs & stems):
                    continue
                new = {"landed": modes[end["landed"]], "flight": modes[1 - end["landed"]], "with_gear": end["with_gear"]}
                if out.setdefault(own, new) != new:
                    out[own] = {}       # two items disagree: the name has to do
    if not wings:
        return {}
    take(clip_ends(ship), None)
    if set(wings) - set(out):
        for item in items():
            ends = clip_ends(item)
            if ends:
                take({n: e for n, e in ends.items() if n not in clip_ends(ship)},
                     {_stem(o["path"]) for o in _kids(item) if re.search(r"(?i)\.(cga|chr|skin|cdf)$", str(o.get("path") or ""))})
    return {n: e for n, e in out.items() if e}


def save(install, asset: dict, scene: Path, log=print) -> None:
    """Work the wing ends out for a rig and keep them beside its scene.json, once per rig.
    Without the records nothing is written, and the clips' names decide as before."""
    path = scene.with_name(FILE)
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("version") == VERSION:
            return
    except (OSError, ValueError, AttributeError):
        pass
    path.unlink(missing_ok=True)
    try:
        clips = (json.loads(scene.read_text(encoding="utf-8")).get("root_entity") or {}).get("animations") or []
        ship = loadout._read(install, asset.get("record_path") or "")
        if not ship:
            log("couldn't read the ship's record for its wings, going by the clips' names")
            return
        ends = for_clips([c for c in clips if isinstance(c, dict)], ship, lambda: _items(install, ship))
        tmp = path.with_name(FILE + ".part")
        tmp.write_text(json.dumps({"version": VERSION, "clips": ends}, indent=1), encoding="utf-8")
        models.replace_file(tmp, path)
    except Exception as e:  # noqa: BLE001 - a record laid out in a new way mustn't stop a pose
        log(f"couldn't work out the wings from the ship's record, going by the clips' names: {e}")
