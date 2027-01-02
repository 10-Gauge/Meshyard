"""Backpacks for figures: what fits which armor, and where a pack and a rifle on it hang.

A backpack is a stiff model, not a worn mesh. The torso armor's record has a port for it that
names the sizes it takes, a bone of the armor and the point of the pack that goes there. The
pack has such ports itself, for long guns.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import models

TYPES = ("Char_Armor_Backpack", "Char_Clothing_Backpack")
WORN_ON = ("core", "suit", "undersuit")     # slots a pack can hang on, the first that has a port
STIFF = (".cga", ".cgf", ".cdf")
NEEDS = {2: "medium or heavy torso armor", 3: "heavy torso armor"}
JOIN = 0.004        # meters a pack sinks into the back, and a gun into the pack, so prints hold
JOIN_SHARE = 5      # percent of what faces the back that should touch it...
JOIN_MOST = 0.02    # ...but the pack isn't pushed in farther than this for it


def meshes(asset: dict) -> list[str]:
    """The stiff models of a pack, without the crate some records have for a model."""
    out = []
    for g in json.loads(asset.get("geometry") or "[]"):
        p = g.replace("\\", "/")
        if p.lower().endswith(STIFF) and "/crate" not in p.lower() and p not in out:
            out.append(p)
    return out


def _all(o, kind: str):
    if isinstance(o, dict):
        if o.get("_Type_") == kind:
            yield o
        for v in o.values():
            yield from _all(v, kind)
    elif isinstance(o, list):
        for v in o:
            yield from _all(v, kind)


def _words(tags) -> set[str]:
    return {w.strip("$+").lower() for w in str(tags or "").split()}


def _about(record: object) -> dict:
    """What a record says about attaching the item: its type, size and tags."""
    return next((a.get("AttachDef") or {} for a in _all(record, "SAttachableComponentParams")), {})


def ports(record: object, types=TYPES) -> list[dict]:
    """The places an item has for others of these types, as the record lists them."""
    out = []
    for p in _all(record, "SItemPortDef"):
        if not any(t.get("Type") in types for t in p.get("Types") or []):
            continue
        helper = ((p.get("AttachmentImplementation") or {}).get("Helper") or {}).get("Helper") or {}
        if helper.get("Name"):
            out.append({"bone": helper["Name"], "point": helper.get("ItemOffsetHelperName") or "",
                        "least": p.get("MinSize") or 0, "most": p.get("MaxSize") or 0,
                        "has": _words(p.get("PortTags")), "needs": _words(p.get("RequiredPortTags"))})
    return out


def _ours(port: dict, about: dict) -> bool:
    return _words(about.get("RequiredTags")) <= port["has"] and port["needs"] <= _words(about.get("Tags"))


def port_for(pack: object, torso: object) -> dict | None:
    """The place on this armor for this pack, or None."""
    about = _about(pack)
    return next((p for p in ports(torso, (about.get("Type"),))
                 if p["least"] <= (about.get("Size") or 0) <= p["most"] and _ours(p, about)), None)


def why_not(pack: object, name: str, torso: object, torso_name: str) -> str:
    about = _about(pack)
    there = ports(torso, (about.get("Type"),))
    if not there:
        return f"{torso_name} has no place for a backpack"
    if not any(_words(about.get("RequiredTags")) <= p["has"] for p in there):
        return f"{name} only goes with the armor it was made for"
    if not any(_ours(p, about) for p in there):
        return f"{torso_name} only takes the backpack made for it"
    need = NEEDS.get(about.get("Size"))
    return f"{name} needs {need}" if need else f"{name} doesn't fit {torso_name}"


_known: dict = {}


def fitting(build: Path, torso: dict, packs: list[dict]) -> set:
    """ids of the packs that fit this armor."""
    def read(a):
        try:
            return json.loads((build / "records" / (a.get("record_path") or "?")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    for a in packs:     # reading them all takes a second, so what matters is kept
        if (build, a["id"]) not in _known:
            _known[build, a["id"]] = {"_Type_": "SAttachableComponentParams", "AttachDef": _about(read(a))}
    armor = read(torso)
    return {a["id"] for a in packs if port_for(_known[build, a["id"]], armor)}


def own_pieces(record: object) -> list[str]:
    """Records of the items that come with an armor in its ports (the superheavy suit's arms and legs)."""
    out = []
    for p in _all(record, "SItemPortDef"):
        what = (p.get("defaultItem") or {}).get("entityClass")
        what = (what.get("_RecordPath_") or what.get("_RecordName_") or "") if isinstance(what, dict) else what or ""
        name = re.sub(r"\.json$", "", what.replace("\\", "/").split("/")[-1], flags=re.I).split(".")[-1]
        if name and name not in out:
            out.append(name)
    return out


def points(glb: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(the turn of an export's root from the game's Z-up axes to the file's, where each named
    point of the file is)."""
    doc, _, _ = models._read_glb(glb)
    nodes, out, root = doc.get("nodes", []), {}, None
    todo = [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)].get("nodes", [])]
    while todo:
        i, above = todo.pop()
        at = above @ models._node_matrix(nodes[i])
        root = at if root is None else root
        out.setdefault(str(nodes[i].get("name") or "").lower(), at)
        todo += [(c, at) for c in nodes[i].get("children", [])]
    turn = np.eye(4)
    turn[:3, :3] = (np.eye(4) if root is None else root)[:3, :3]
    return turn, out


def on_bone(glb: Path, bone: np.ndarray, point: str) -> np.ndarray:
    """Where the model goes so that its point lies on a bone. The file's points keep the game's
    axes under a root that turns them; the skeletons come with their bones turned already."""
    turn, at = points(glb)
    return bone @ turn @ np.linalg.inv(at.get(point.lower(), turn))


def on_point(glb: Path, point: str, mount: np.ndarray) -> np.ndarray | None:
    """Where the model goes so that its point lies on a point of another such file."""
    at = points(glb)[1].get(point.lower())
    return None if at is None else mount @ np.linalg.inv(at)


def into_back(pack: np.ndarray, figure: np.ndarray, away: np.ndarray) -> np.ndarray:
    """How to move a pack so that it joins the back: along `away`, never off it."""
    from scipy.spatial import cKDTree
    away = away / np.linalg.norm(away)
    side = np.cross(away, [0, 1, 0] if abs(away[1]) < 0.9 else [1, 0, 0])
    side /= np.linalg.norm(side)
    flat = np.stack([side, np.cross(away, side)], axis=1)
    out_p, out_f = pack @ away, figure @ away
    tree = cKDTree(figure @ flat)
    # the lowest point of the pack over each spot of a 1 cm grid, and the back under it
    _, spot = np.unique(np.floor(pack @ flat / 0.01).astype(np.int64), axis=0, return_inverse=True)
    low = np.lexsort((out_p, spot.ravel()))
    low = low[np.unique(spot.ravel()[low], return_index=True)[1]]
    hits = tree.query_ball_point(pack[low] @ flat, r=0.008, workers=-1)
    gaps = np.array([out_p[i] - out_f[h].max() for i, h in zip(low, hits) if h])
    gaps = gaps[gaps < 0.3]
    if not len(gaps):
        return np.zeros(3)
    move = min(max(gaps.min(), np.percentile(gaps, JOIN_SHARE)) + JOIN, gaps.min() + JOIN_MOST)
    return -max(move, 0.0) * away


def onto(moved: np.ndarray, other: np.ndarray) -> np.ndarray:
    """How to move points so that they just reach into other ones."""
    from scipy.spatial import cKDTree
    d, near = cKDTree(other).query(moved, workers=-1)
    i = int(d.argmin())
    if d[i] < 1.5 * JOIN:
        return np.zeros(3)
    return (other[near[i]] - moved[i]) * (1 + JOIN / d[i])
