"""Weapons out for the items a ship's rig doesn't have.

StarBreaker leaves out what only a variant of a ship carries (see variants), so its rig has
no clips for those items either: the A2 Hercules's bomb racks stayed shut behind the open
bomb bay doors. Their clips are read here from the game's own files. A launcher has one for
each missile or bomb ("missile_01_deploy"), which opens its doors and swings that one out;
the first is what the game plays first."""
from __future__ import annotations

import json
import re
import sqlite3
import struct
import tempfile
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

from . import catalog, gearclips, loadout, models, tools, variants

VERSION = 1
DEPLOY = re.compile(r"^(?:missile|bomb|torpedo|rocket)_?(\d+)_deploy$")


def _models_of(install, items: set[str]) -> list[str]:
    """The .cga, .chr or .skin files of these items."""
    con = catalog.connect(install)
    try:
        rows = [con.execute("SELECT geometry FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1", (i,)).fetchone()
                for i in sorted(items)]
    finally:
        con.close()
    found = [g for row in rows if row and row[0] for g in json.loads(row[0])]
    return sorted({re.sub(r"(?i)^data/", "", g.replace("\\", "/")) for g in found if re.search(r"(?i)\.(cga|chr|skin)$", g)})


def _ends(bones: dict[int, dict]) -> dict[str, dict]:
    """{bone: its first and last position and rotation (x, y, z, w)}"""
    return {str(name): {k: [b[k][0].tolist(), b[k][-1].tolist()] for k in ("position", "rotation") if len(b[k])}
            for name, b in bones.items()}


def deploy_clips(install, settings: dict, asset: dict, log=print) -> dict[str, dict]:
    """{model of an item the variant adds: the ends of its first deploy clip}, kept on disk."""
    cache = models.models_dir(install) / f"{models._safe(asset['record'])}.itemclips.json"
    if cache.is_file():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("version") == VERSION:
            return data["clips"]
    changes = variants.ports(install, asset, settings, log)
    if changes is None:
        return {}     # the files can't be read right now: look again next time
    items: set[str] = set()

    def walk(steps):
        for s in steps:
            items.add(s["item"])
            walk(s["below"])

    walk(loadout.variant_items(install, asset, changes)[0])
    lists = {re.sub(r"\.\w+$", ".chrparams", g): g for g in _models_of(install, items)} if items else {}
    clips: dict[str, dict] = {}
    if lists:
        with tempfile.TemporaryDirectory(prefix="meshyard-clips-") as work:
            wanted = {}
            for params, file in gearclips._extract(install, settings, Path(work), list(lists)).items():
                try:
                    named = gearclips.clip_paths(file.read_text(encoding="utf-8"))
                except (ET.ParseError, ValueError):
                    continue
                first = min((n for n in named if DEPLOY.search(n)), key=lambda n: int(DEPLOY.search(n)[1]), default=None)
                if first:
                    wanted[lists[params]] = named[first]
            files = gearclips._extract(install, settings, Path(work), sorted(set(wanted.values()))) if wanted else {}
            for model, path in wanted.items():
                if path in files:
                    try:
                        clips[model] = _ends(gearclips.read_caf(files[path].read_bytes()))
                    except (ValueError, IndexError, struct.error) as e:
                        log(f"couldn't read the clip {path}: {e}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"version": VERSION, "clips": clips}), encoding="utf-8")
    return clips


def pose_items(doc: dict, clips: dict[str, dict]) -> int:
    """Put the parts of these items where their clips end; returns the parts moved. A clip's
    keys are the parts' places on their parents, in the model file's own axes."""
    nodes, moved = doc.get("nodes", []), 0
    by_stem = {m.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower(): c for m, c in clips.items()}
    for top, nd in enumerate(nodes):
        ends = by_stem.get(re.sub(r"[._]\d{3}$", "", nd.get("name") or "").lower())
        if not ends:
            continue
        hits, todo = [], list(nd.get("children", []))
        while todo:
            k = todo.pop()
            todo += nodes[k].get("children", [])
            bone = ends.get(str(zlib.crc32((nodes[k].get("name") or "").encode())))
            if bone:
                hits.append((k, bone))
        rest = {k: _split(nodes[k]) for k, _ in hits}
        off = [float(np.linalg.norm(rest[k][0] - b["position"][0])) for k, b in hits if "position" in b]
        if not off or np.median(off) > 0.05:
            continue     # made for another model: it doesn't start where the parts are
        for k, bone in hits:
            place, turn, size = rest[k]
            new = (np.array(bone.get("position", [0, place])[1], float), np.array(bone.get("rotation", [0, turn])[1], float))
            if np.allclose(new[0], place, atol=1e-4) and abs(float(new[1] @ turn)) > 1 - 1e-7:
                continue
            nodes[k].pop("matrix", None)
            nodes[k].update(translation=new[0].tolist(), rotation=(new[1] / np.linalg.norm(new[1])).tolist(), scale=size.tolist())
            moved += 1
    return moved


def _split(nd: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A node's place, rotation (x, y, z, w) and scale."""
    if "matrix" not in nd:
        return (np.array(nd.get("translation", [0, 0, 0]), float), np.array(nd.get("rotation", [0, 0, 0, 1]), float),
                np.array(nd.get("scale", [1, 1, 1]), float))
    import trimesh
    m = np.array(nd["matrix"], float).reshape(4, 4).T
    size = np.linalg.norm(m[:3, :3], axis=0)
    if np.linalg.det(m[:3, :3]) < 0:
        size[0] = -size[0]
    turn = np.eye(4)
    turn[:3, :3] = m[:3, :3] / np.where(size != 0, size, 1)
    w, x, y, z = trimesh.transformations.quaternion_from_matrix(turn)
    return m[:3, 3], np.array([x, y, z, w]), size


def open_items(glb: Path, install, settings: dict, asset: dict, log=print) -> int:
    """Open the launchers a ship's variant adds in its model file; returns the parts moved."""
    try:
        clips = deploy_clips(install, settings, asset, log)
        if not clips:
            return 0
        moved = 0

        def edit(doc) -> bool:
            nonlocal moved
            moved = pose_items(doc, clips)
            return moved > 0

        if models._edit_glb_json(glb, edit):
            log(f"opened the weapon racks this variant adds ({moved} parts)")
        return moved
    except (tools.ToolError, OSError, ValueError, KeyError, sqlite3.Error) as e:
        log(f"couldn't open the weapon racks this variant adds: {str(e)[-300:]}")
        return 0
