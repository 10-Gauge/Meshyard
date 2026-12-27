"""Clips of a ship's landing gear that StarBreaker leaves out of a rig.

A gear item's .chrparams names its clips and the database they are packed in. Some name a
database the game doesn't ship and keep the clips as loose .caf files (the Prowler's), and
the export then has no clip for that item at all. Its half of the ship's own clips goes
missing with it: the Prowler's long wing feathers swing back as the engines leave VTOL mode,
and without theirs they pointed inward. Those halves are read here from the loose files and
added to the exported clips, the way StarBreaker does it for every other item."""
from __future__ import annotations

import json
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import models, tools

GEAR_SKIN = re.compile(r"(?i)landing_?gear.*\.(skin|chr)$")
ADDED = "gear_clips.txt"      # beside a rig whose missing gear clips were looked for
VERSION = "1"


def _stem(path: str) -> str:
    """espr_prowler_wing_landing_gear_left for either of its _SKIN.skin and _CHR.chr files."""
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    return re.sub(r"_(skin|chr)$", "", name)


# ---------- the game's clip files ----------

def _times(data: bytes, at: int, count: int, kind: int) -> np.ndarray:
    if kind & 0x0F == 0:
        return np.frombuffer(data, np.uint8, count, at).astype(float)
    if kind & 0x0F == 1:
        return np.frombuffer(data, "<u2", count, at).astype(float)
    if kind & 0x0F != 2:
        raise ValueError(f"unknown time format {kind:#x}")
    first, last = struct.unpack_from("<HH", data, at)
    if last < first:
        raise ValueError("clip ends before it starts")
    # one bit for every frame, set where there is a key
    bits = np.unpackbits(np.frombuffer(data, np.uint8, (last - first) // 8 + 1, at + 4), bitorder="little")
    keys = first + np.flatnonzero(bits[:last - first + 1])
    return keys.astype(float) if len(keys) == count else np.linspace(first, last, count)


def _rotations(data: bytes, at: int, count: int, kind: int) -> np.ndarray:
    """x, y, z, w for every key."""
    if kind >> 8 == 0x80:
        return np.frombuffer(data, "<f4", count * 4, at).reshape(-1, 4).astype(float)
    if kind >> 8 != 0x82:
        raise ValueError(f"unknown rotation format {kind:#x}")
    out = np.zeros((count, 4))
    raw = np.frombuffer(data, "<u2", count * 3, at).reshape(-1, 3)
    for q, words in zip(out, raw):
        # three parts of 15 bits, then which of the four was the largest and left out
        bits = int(words[0]) | int(words[1]) << 16 | int(words[2]) << 32
        small = [((bits >> shift) & 0x7FFF) / 23170.0 - 0.5 ** 0.5 for shift in (0, 15, 30)]
        largest = bits >> 46
        q[[i for i in range(4) if i != largest]] = small
        q[largest] = max(0.0, 1.0 - sum(v * v for v in small)) ** 0.5
    return out


def _positions(data: bytes, at: int, count: int, kind: int) -> np.ndarray:
    if kind >> 8 == 0xC0:
        return np.frombuffer(data, "<f4", count * 3, at).reshape(-1, 3).astype(float)
    if kind >> 8 not in (0xC1, 0xC2):
        raise ValueError(f"unknown position format {kind:#x}")
    head = np.frombuffer(data, "<f4", 6, at).astype(float)
    scale, offset = head[:3], head[3:]
    if kind >> 8 == 0xC1:
        return np.frombuffer(data, "<u2", count * 3, at + 24).reshape(-1, 3) * scale + offset
    out, at = np.tile(offset, (count, 1)), at + 24
    for axis in range(3):
        if abs(scale[axis]) < 3e38:    # else the axis stands still at its offset
            out[:, axis] += np.frombuffer(data, "<u2", count, at) * scale[axis]
            at += 2 * count
    return out


def read_caf(data: bytes) -> dict[int, dict]:
    """A loose clip's keys: {crc32 of the bone name: {rotation, rotation_time, position,
    position_time}}, in the game's own axes (rotations as x, y, z, w)."""
    start = data.find(b"#caf")
    if start < 0:
        raise ValueError("no clip in this file")
    count = struct.unpack_from("<H", data, start + 4)[0]
    names = struct.unpack_from(f"<{count}I", data, start + 12)
    out = {}
    for i, name in enumerate(names):
        at = start + 12 + 4 * count + 24 * i     # a bone's offsets count from its own entry
        turns, turn_kind, turn_time, turn_data, moves, move_kind, move_time, move_data = \
            struct.unpack_from("<HHIIHHII", data, at)
        bone = out[name] = {"rotation": np.zeros((0, 4)), "rotation_time": np.zeros(0),
                            "position": np.zeros((0, 3)), "position_time": np.zeros(0)}
        if turns:
            bone["rotation"] = _rotations(data, at + turn_data, turns, turn_kind)
            bone["rotation_time"] = _times(data, at + turn_time, turns, turn_kind) if turn_time else np.arange(turns, dtype=float)
        if moves:
            bone["position"] = _positions(data, at + move_data, moves, move_kind)
            bone["position_time"] = _times(data, at + move_time, moves, move_kind) if move_time else np.arange(moves, dtype=float)
    return out


def clip_paths(chrparams: str) -> dict[str, str]:
    """{clip name: its .caf in the game files} from a .chrparams as XML."""
    out, folder = {}, ""
    for el in ET.fromstring(chrparams).iter():
        name, path = el.get("name"), el.get("path")
        if el.tag.lower() != "animation" or not name or not path:
            continue
        if name.lower() == "#filepath":
            folder = path.replace("\\", "/").strip("/")
        elif not name.startswith("$") and not re.search(r"[*?]", name):
            out.setdefault(name.lower(), "/".join(p for p in (folder, path.replace("\\", "/").strip("/")) if p))
    return out


# ---------- adding them to a rig ----------

def _sidecar_bones(bones: dict[int, dict], source: int, skeleton: str) -> dict[str, dict]:
    """A clip's keys as StarBreaker writes them: z up, rotations as w, x, y, z."""
    out = {}
    for name, b in bones.items():
        q, p = b["rotation"], b["position"]
        if not len(q) and not len(p):
            continue
        out[f"0x{name:X}"] = {
            "has_rotation": bool(len(q)), "has_position": bool(len(p)),
            "rotation": [[w, x, -z, y] for x, y, z, w in q.tolist()], "rotation_time": b["rotation_time"].tolist(),
            "position": [[x, -z, y] for x, y, z in p.tolist()], "position_time": b["position_time"].tolist(),
            "source": source, "source_skeleton_path": skeleton}
    return out


def _plays(clip: dict) -> set[str]:
    """The names the game's actions call a clip by."""
    names = {str(clip.get("name") or "").replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".caf")}
    for fragment in clip.get("fragments") or []:
        names |= {str(a.get("name") or "").lower() for a in fragment.get("animations") or []}
    return names - {""}


def without_clips(package: dict) -> list[str]:
    """The .skin or .chr of each landing gear item in a scene.json that no exported clip was
    made for."""
    clips = (package.get("root_entity") or {}).get("animations") or []
    have = {_stem(s.get("skeleton_path") or "") for c in clips for s in c.get("sources") or []}
    found: dict[str, str] = {}

    def walk(o):
        if isinstance(o, dict):
            path = str(o.get("geometry_path") or "")
            if GEAR_SKIN.search(path):
                found.setdefault(_stem(path), path)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(package)
    return [p for stem, p in found.items() if stem not in have]


def _extract(install, settings: dict, work: Path, files: list[str]) -> dict[str, Path]:
    """Game files by path, those that exist."""
    parts = "|".join(re.escape(f).replace("/", r"[/\\]") for f in files)
    tools.run(settings, "extract_xml", install, out=str(work), regex=rf"(?i)({parts})$")
    out = {}
    for f in files:
        hit = models._find_case_insensitive(work, "Data/" + f)
        if hit is not None and hit.is_file():
            out[f] = hit
    return out


def add_missing(install, settings: dict, scene: Path, work: Path, log=print) -> int:
    """Add the missing landing gear halves of a rig's clips to it; returns the clips added."""
    package = json.loads(scene.read_text(encoding="utf-8"))
    entity = package.get("root_entity") or {}
    clips = [c for c in entity.get("animations") or [] if isinstance(c, dict) and c.get("sidecar")]
    items = {re.sub(r"(?i)^data/", "", p.replace("\\", "/")): _stem(p) for p in without_clips(package)}
    if not items or not clips:
        return 0
    lists = {re.sub(r"(?i)(_skin)?\.(skin|chr)$", lambda m: ("_CHR" if m[1] else "") + ".chrparams", p): p for p in items}
    wanted: dict[str, list] = {}      # .caf -> [(ship clip, skeleton)]
    for params, file in _extract(install, settings, work, list(lists)).items():
        try:
            named = clip_paths(file.read_text(encoding="utf-8"))
        except (ET.ParseError, ValueError):
            continue
        for clip in clips:
            for name in sorted(_plays(clip) & set(named)):
                wanted.setdefault(named[name], []).append((clip, lists[params]))
    if not wanted:
        return 0
    added = 0
    for path, file in _extract(install, settings, work, list(wanted)).items():
        try:
            bones = read_caf(file.read_bytes())
        except (ValueError, struct.error) as e:
            log(f"couldn't read the landing gear clip {path}: {e}")
            continue
        for clip, skeleton in wanted[path]:
            side = scene.parent / clip["sidecar"]
            data = json.loads(side.read_text(encoding="utf-8"))
            sources = data.setdefault("sources", clip.get("sources") or [])
            new = _sidecar_bones(bones, len(sources), skeleton)
            new = {k: v for k, v in new.items() if k not in data.get("bones", {})}
            if not new:
                continue
            last = max([max(b["rotation_time"] + b["position_time"]) for b in new.values()])
            sources.append({"fps": data.get("fps", 30), "frame_count": int(last), "skeleton_path": skeleton})
            data.setdefault("bones", {}).update(new)
            clip["sources"] = sources
            for d in (data, clip):
                d["frame_count"] = max(int(d.get("frame_count") or 0), int(last))
            side.write_text(json.dumps(data), encoding="utf-8")
            added += 1
    if added:
        tmp = scene.with_name("scene.json.part")
        tmp.write_text(json.dumps(package), encoding="utf-8")
        models.replace_file(tmp, scene)
        log(f"added {added} landing gear clip(s) the ship's export left out")
    return added
