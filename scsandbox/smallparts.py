"""Small parts the viewer model of a ship lacks.

The viewer shows a ship's second level of detail, which is lighter and looks the same. Some
small parts have no mesh of their own on that level: the 600i lacked the blue glow lines
beside its nose. They are taken from the full model and put in their places.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import loadout, models, tools

LIGHT = "export_entity_preview_light"     # the viewer's export without the interior
# What an intact ship doesn't show (the 600i's 14 damage parts were the largest of what it lacks),
# with all that hangs on it...
UNSEEN = re.compile(r"(?i)(^|[_\s])dmg|damage|destroy|broken|debris|proxy|collision|\$physics")
# ...and what it doesn't show of itself: screens and buttons hang on helpers, and some are for shields.
UNDRAWN = re.compile(r"(?i)(?<!wind)(?<!wind_)shield|thruster_flame|helper")
BUTTON = re.compile(r"(?i)(^|_)btn|button|switch|screen|mfd")


def _unseen(path: tuple) -> bool:
    names = [name for name, _ in path[1:]]
    return any(UNSEEN.search(n) for n in names) or bool(UNDRAWN.search(path[-1][0]) and not BUTTON.search(path[-1][0]))


def _paths(doc: dict) -> dict[tuple, int]:
    """{names from the root down, with a number for brothers of the same name: node}."""
    nodes, out = doc.get("nodes", []), {}
    todo = [((), (doc.get("scenes") or [{}])[doc.get("scene", 0)].get("nodes", []))]
    while todo:
        above, kids = todo.pop()
        seen: dict[str, int] = {}
        for i in kids:
            name = nodes[i].get("name") or ""
            seen[name] = seen.get(name, 0) + 1
            path = (*above, (name, seen[name]))
            out[path] = i
            todo.append((path, nodes[i].get("children", [])))
    return out


def _drawn(doc: dict, node: dict) -> bool:
    return "mesh" in node and bool(doc["meshes"][node["mesh"]].get("primitives"))


def missing(doc: dict, full: dict) -> list[tuple[int, int]]:
    """(node without a mesh, the same node in the full model, with one) for every such part."""
    there = _paths(full)
    out = []
    for path, i in _paths(doc).items():
        j = there.get(path)
        # (a part with bones is shaped by them, its bare mesh would be in the wrong place)
        if j is not None and path[-1][0] and not _drawn(doc, doc["nodes"][i]) and _drawn(full, full["nodes"][j]) \
                and "skin" not in full["nodes"][j] and not _unseen(path):
            out.append((i, j))
    return sorted(out)


def _only(full: dict, full_bin: bytes, meshes: list[int], have: set[str]) -> tuple[dict, bytes]:
    """A model of just these meshes, with the vertices they use (a whole ship's share one big
    buffer) and the materials that aren't in `have`. The others are named in `wears`."""
    out: dict = {k: [] for k in ("bufferViews", "accessors", "images", "samplers", "textures", "materials", "meshes")}
    data = bytearray()

    def store(raw: bytes) -> int:
        data.extend(b"\0" * (-len(data) % 4))
        out["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw)
        return len(out["bufferViews"]) - 1

    def accessor(a: dict, values) -> int:
        new = {k: a[k] for k in ("componentType", "type", "normalized") if k in a}
        new |= {"bufferView": store(values.tobytes()), "count": len(values)}
        if "min" in a:
            new |= {"min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist()}
        out["accessors"].append(new)
        return len(out["accessors"]) - 1

    images: dict[int, int] = {}
    textures: dict[int, int] = {}
    materials: dict[int, int] = {}

    def image(i: int) -> int:
        if i not in images:
            im = dict(full["images"][i])
            if "bufferView" in im:
                bv = full["bufferViews"][im["bufferView"]]
                at = bv.get("byteOffset", 0)
                im["bufferView"] = store(full_bin[at:at + bv["byteLength"]])
            out["images"].append(im)
            images[i] = len(out["images"]) - 1
        return images[i]

    def with_sources(o):
        if isinstance(o, dict):
            return {k: image(v) if k == "source" and isinstance(v, int) else with_sources(v) for k, v in o.items()}
        return o

    def texture(i: int) -> int:
        if i not in textures:
            t = with_sources(full["textures"][i])
            if isinstance(t.get("sampler"), int):
                out["samplers"].append(full["samplers"][t["sampler"]])
                t["sampler"] = len(out["samplers"]) - 1
            out["textures"].append(t)
            textures[i] = len(out["textures"]) - 1
        return textures[i]

    def with_textures(o):
        if isinstance(o, list):
            return [with_textures(v) for v in o]
        if not isinstance(o, dict):
            return o
        new = {k: with_textures(v) for k, v in o.items()}
        for k, v in new.items():
            if k.endswith("Texture") and isinstance(v, dict) and isinstance(v.get("index"), int):
                new[k] = {**v, "index": texture(v["index"])}
        return new

    for mi in meshes:
        prims = []
        for p in full["meshes"][mi].get("primitives", []):
            at = {k: a for k, a in p["attributes"].items() if not k.startswith(("JOINTS_", "WEIGHTS_"))}
            q = {"mode": p.get("mode", 4), "attributes": {}}
            used = slice(None)
            if "indices" in p:
                used, index = np.unique(models._accessor(full, full_bin, p["indices"])[:, 0], return_inverse=True)
                q["indices"] = accessor({"componentType": 5125, "type": "SCALAR"}, index.reshape(-1, 1).astype(np.uint32))
            for k, a in at.items():
                q["attributes"][k] = accessor(full["accessors"][a], models._accessor(full, full_bin, a)[used])
            if "material" in p:
                mat = full["materials"][p["material"]]
                if mat.get("name") in have:
                    q["extras"] = {"wears": mat["name"]}
                else:
                    if p["material"] not in materials:
                        out["materials"].append(with_textures(json.loads(json.dumps(mat))))
                        materials[p["material"]] = len(out["materials"]) - 1
                    q["material"] = materials[p["material"]]
            prims.append(q)
        out["meshes"].append({"name": full["meshes"][mi].get("name", ""), "primitives": prims,
                              "extras": {"small_part": True}})      # (see tintGlass in viewer.js)
    return {k: v for k, v in out.items() if v}, bytes(data)


def add(doc: dict, bin_: bytes, full: dict, full_bin: bytes) -> tuple[bytes, list[str]]:
    """Give the parts without a mesh the full model's. Returns (binary, their names)."""
    parts = missing(doc, full)
    if not parts:
        return bin_, []
    meshes = sorted({full["nodes"][j]["mesh"] for _, j in parts})
    mats: dict[str, int] = {}
    for k, m in enumerate(doc.get("materials", [])):
        if m.get("name"):
            mats.setdefault(m["name"], k)
    src, src_bin = _only(full, full_bin, meshes, set(mats))
    bin_, merged = loadout.merge(doc, bin_, src, src_bin)
    first = merged["mesh0"]
    for m in doc["meshes"][first:]:
        for p in m["primitives"]:
            name = (p.pop("extras", None) or {}).get("wears")
            if name:
                p["material"] = mats[name]
    for i, j in parts:
        doc["nodes"][i]["mesh"] = first + meshes.index(full["nodes"][j]["mesh"])
    return bin_, [doc["nodes"][i]["name"] for i, _ in parts]


def fill(glb: Path, install, settings: dict, asset: dict, tag: str | None, log=print) -> int:
    """Add to a fresh viewer model what only its full model has. Returns how many parts."""
    whole = glb.with_name(glb.name + ".whole.glb")
    try:
        models.export_entity(settings, LIGHT, install, asset, whole, "0", tag, log)
        full, full_bin, _ = models._read_glb(whole)
        doc, bin_, version = models._read_glb(glb)
        bin_, names = add(doc, bin_, full, full_bin)
        if names:
            models._write_glb(glb, doc, bin_, version)
            log(f"added {len(names)} small part(s) from the full model")
        return len(names)
    except (tools.ToolError, OSError, ValueError, KeyError, IndexError) as e:
        log(f"small parts of the full model left out: {str(e)[-200:]}")
        return 0
    finally:
        try:
            whole.unlink(missing_ok=True)
        except OSError:
            pass
