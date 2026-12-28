"""Weapon loadouts: swap a ship's default guns, mining lasers and missile racks for
others of the same type and size.

The slots come from the ship's own default loadout in the game data, walked down
through mounts and turrets to every gun, mining laser and missile rack. A slot takes
items of the same type and size as the one the game puts there.

Swapping works on the exported model: the default item's node tree comes off its
hardpoint and the replacement, exported on its own, goes on in its place. The
replacement's own parts (barrels, missiles on a rack) come with its export, so the
same rule covers every ship and every item.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np

from . import catalog, models, variants
from .installs import Install

# Item types a slot can swap; anything else in the loadout (seats, coolers, mounts,
# turrets themselves) stays as the game has it.
SWAPPABLE = {"WeaponGun", "WeaponMining", "MissileLauncher"}
TYPE_LABELS = {"WeaponGun": "gun", "WeaponMining": "mining laser", "MissileLauncher": "missile rack"}
# Records that aren't real items: distance models, stand-ins and test records.
_JUNK = re.compile(r"(?i)(lowpoly|dummy|template|placeholder|(^|_)test(_|$))")
LOADOUT_VERSION = 2   # bump to rebuild cached swapped models
CATALOG_VERSION = 1   # bump when what the item catalog stores changes
_cat_lock = threading.Lock()


def _records(install: Install) -> Path:
    return catalog.build_dir(install) / "records"


def _rel(path: str) -> str:
    """'file://./../../libs/foundry/records/x/y.json' -> 'libs/foundry/records/x/y.json'"""
    p = path.replace("\\", "/")
    i = p.lower().find("libs/foundry/records/")
    return p[i:].lower() if i >= 0 else ""


def _read(install: Install, rel: str) -> dict | None:
    p = _records(install) / rel
    if not rel or not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def _components(record: dict) -> list:
    value = record.get("_RecordValue_", record) if isinstance(record, dict) else {}
    return value.get("Components") or [] if isinstance(value, dict) else []


def _attach_def(record: dict) -> dict:
    for c in _components(record):
        if isinstance(c, dict) and c.get("_Type_") == "SAttachableComponentParams":
            return c.get("AttachDef") or {}
    return {}


def _default_entries(record: dict) -> list:
    for c in _components(record):
        if isinstance(c, dict) and c.get("_Type_") == "SEntityComponentDefaultLoadoutParams":
            return ((c.get("loadout") or {}).get("entries")) or []
    return []


def _is_vehicle(record: dict) -> bool:
    return any(isinstance(c, dict) and c.get("_Type_") == "VehicleComponentParams" for c in _components(record))


def _xyz(value) -> list[float] | None:
    if not isinstance(value, dict):
        return None
    try:
        return [float(value.get(k) or 0) for k in "xyz"]
    except (TypeError, ValueError):
        return None


def _ports(record: dict) -> dict[str, dict]:
    """An item's ports by name in lower case: {bone, at, turn}. A port hangs what it carries
    on a bone of the item's model, moved by `at` and turned by `turn` (degrees). The bone
    often has another name than the port, and two ports can share one."""
    out: dict[str, dict] = {}
    for c in _components(record):
        for p in (c.get("Ports") if isinstance(c, dict) else None) or []:
            if not isinstance(p, dict) or not p.get("Name"):
                continue
            bone = ((p.get("AttachmentImplementation") or {}).get("Helper") or {}).get("Helper") or {}
            offset = bone.get("Offset") or {}
            out.setdefault(str(p["Name"]).lower(), {
                "bone": str(bone.get("Name") or ""),
                "at": _xyz(offset.get("Position")), "turn": _xyz(offset.get("Rotation"))})
    return out


def _record_name(record: dict) -> str:
    name = record.get("_RecordName_") or "" if isinstance(record, dict) else ""
    return name.split(".", 1)[-1] if name.startswith("EntityClassDefinition.") else name


def item_info(record: dict) -> dict:
    """Type, size and fitting tags of an item record."""
    a = _attach_def(record)
    try:
        size = int(a.get("Size") or 0)
    except (TypeError, ValueError):
        size = 0
    return {"type": str(a.get("Type") or ""), "subtype": str(a.get("SubType") or ""), "size": size,
            "required_tags": str(a.get("RequiredTags") or "").strip()}


# ---------- the item catalog (every gun, mining laser and missile rack) ----------

def _catalog_path(install: Install) -> Path:
    return catalog.build_dir(install) / f"loadout_items_v{CATALOG_VERSION}.json"


def items(install: Install) -> dict[str, dict]:
    """record -> {name, type, size, required_tags} for every swappable item in this
    build, read from the item records once and cached beside the index."""
    path = _catalog_path(install)
    with _cat_lock:
        try:
            if path.is_file() and path.stat().st_mtime >= catalog.db_path(install).stat().st_mtime:
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        out: dict[str, dict] = {}
        con = catalog.connect(install)
        try:
            rows = con.execute(
                "SELECT record, name, record_path FROM assets WHERE kind = 'entity' AND category = 'scitem' "
                "AND (subcategory LIKE 'ships/weapons%' OR subcategory LIKE 'ships/missile_racks%' "
                "OR subcategory LIKE 'ships/mining%' OR subcategory LIKE 'ships/utility%')").fetchall()
        finally:
            con.close()
        for record, name, rel in rows:
            rec = _read(install, rel)
            if not rec:
                continue
            info = item_info(rec)
            if info["type"] in SWAPPABLE and info["size"] > 0:
                out[record] = {"name": name, **info}
        try:
            path.write_text(json.dumps(out), encoding="utf-8")
        except OSError:
            pass
        return out


_WORDS = {"missilerack": "missile rack", "missilelauncher": "missile launcher", "lft": "left", "rgt": "right"}


def _label(port: str) -> str:
    words = [_WORDS.get(w.lower(), w) for w in re.split(r"[_\s]+", port) if w and w.lower() not in ("hardpoint", "helper")]
    text = " ".join(words) or port
    return text[:1].upper() + text[1:]


# ---------- the ship's slots ----------

_slot_cache: dict[tuple, list[dict]] = {}


def slots(install: Install, asset: dict) -> list[dict]:
    """The ship's slots (see _slots), remembered per index so the viewer, prints and
    exports don't read the records again for every request."""
    try:
        stamp = catalog.db_path(install).stat().st_mtime
    except OSError:
        stamp = 0
    key = (str(catalog.build_dir(install)), asset.get("record"), stamp)
    if key not in _slot_cache:
        found = _slots(install, asset)
        # the game keeps some mounts locked and out of sight: what looks like the Glaive's
        # blade is part of its wing, and the rack there is a stand-in nothing else fits
        seen = variants.ports(install, asset) if found else {}
        found = [s for s in found if not (seen or {}).get(s["path"][0]["port"].lower(), {}).get("hidden")]
        if seen is None:
            return found
        _slot_cache[key] = found
    return _slot_cache[key]


def _lookup(install: Install, con, cache: dict, entry: dict) -> tuple[str, dict | None]:
    """The record name and record an entry puts on its port."""
    ref = entry.get("entityClassReference")
    name = str(entry.get("entityClassName") or "")
    if isinstance(ref, dict) and ref.get("_RecordValue_"):
        return _record_name(ref) or name, ref
    rel = _rel(ref) if isinstance(ref, str) else ""
    if not rel and name:
        row = con.execute("SELECT record, record_path FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1",
                          (name,)).fetchone()
        if row:
            name, rel = row[0], row[1]
    if not rel:
        return name, None
    if rel not in cache:
        cache[rel] = _read(install, rel)
    r = cache[rel]
    if r and not name:
        name = _record_name(r)
    if not name:
        row = con.execute("SELECT record FROM assets WHERE record_path = ? LIMIT 1", (rel,)).fetchone()
        name = row[0] if row else Path(rel).stem
    return name, r


def mount_kinds(install: Install, asset: dict) -> dict[str, dict[str, str]]:
    """What hangs on each of the ship's mount points, by the game's own item types:
    {mount: {item: "turret" | "gun" | "pdc" | "rack" | "tool" | ""}}, names in lower case.
    Only the outermost item counts: the guns of a turret belong to the turret. A turret
    that carries no weapon (a camera, a radar, a blanking cover) is "" and stays put."""
    from .split import game_kind
    rec = _read(install, asset.get("record_path") or "")
    if not rec:
        return {}
    con = catalog.connect(install)
    cache: dict[str, dict | None] = {}
    out: dict[str, dict[str, str]] = {}

    def arms(entries: list, depth: int) -> set[str]:
        """What the item carries, at any depth: guns, racks, tools."""
        got = set()
        for e in entries or []:
            if isinstance(e, dict) and e.get("itemPortName") and depth < 6:
                name, r = _lookup(install, con, cache, e)
                info = item_info(r) if r else {"type": "", "subtype": ""}
                kind = game_kind(info["type"], info["subtype"], name)
                if info["type"] in ("TractorBeam", "WeaponMining", "SalvageHead"):
                    kind = "tool"
                if kind in ("rack", "tool") or info["type"] == "WeaponGun":
                    got.add(kind)
                else:
                    got |= arms(((e.get("loadout") or {}).get("entries")) or (_default_entries(r) if r else []), depth + 1)
        return got

    def walk(entries: list, depth: int):
        for e in entries or []:
            if not isinstance(e, dict) or not e.get("itemPortName") or depth > 6:
                continue
            name, r = _lookup(install, con, cache, e)
            if not name or r is None:
                continue
            info = item_info(r)
            nested = ((e.get("loadout") or {}).get("entries")) or _default_entries(r)
            kind = game_kind(info["type"], info["subtype"], name)
            if kind in ("turret", "gun") and info["type"] != "WeaponGun":
                carried = arms(nested, depth + 1)
                if not carried & {"gun", "rack"}:
                    kind = "tool" if "tool" in carried else ""
            out.setdefault(str(e["itemPortName"]).lower(), {})[name.lower()] = kind
            if not kind:
                walk(nested, depth + 1)

    try:
        walk(_default_entries(rec), 0)
    finally:
        con.close()
    return out


def _slots(install: Install, asset: dict) -> list[dict]:
    """The ship's swappable slots in loadout order: {id, label, type, size, default
    {record, name}, options [{record, name}]}. The id is the chain of port names
    from the ship down to the item ("hardpoint_gun_nose/hardpoint_class_2"). "path" says
    where each step hangs in the model (see locate)."""
    rec = _read(install, asset.get("record_path") or "")
    if not rec:
        return []
    con = catalog.connect(install)
    found: list[dict] = []
    cache: dict[str, dict | None] = {}

    def walk(entries: list, ports: dict, path: tuple, depth: int):
        if depth > 6:
            return
        used: dict[str, dict] = {}
        for e in entries or []:
            if not isinstance(e, dict) or not e.get("itemPortName"):
                continue
            name, r = _lookup(install, con, cache, e)
            if not name or r is None or _is_vehicle(r):
                continue   # a docked ship isn't part of this one's model
            port = str(e["itemPortName"])
            if port.lower() in used:    # listed twice, but a port holds one item
                used[port.lower()]["twice"] = True
                continue
            where = ports.get(port.lower()) or {"bone": "", "at": None, "turn": None}
            # an entry can name one item and link to another: the game goes by the link, the
            # export by the name
            real = _record_name(r) or name
            step = {"port": port, "item": real, "named": name, "twice": False, "parts": [], **where}
            used[port.lower()] = step
            here = path + (step,)
            info = item_info(r)
            nested = ((e.get("loadout") or {}).get("entries")) or _default_entries(r)
            if info["type"] in SWAPPABLE and info["size"] > 0:
                # a weapon's own parts (barrels, missiles) go with it
                step["parts"] = [_lookup(install, con, cache, d)[0].lower() for d in nested if isinstance(d, dict)]
                found.append({"path": here, "record": real, **info})
                continue
            walk(nested, _ports(r), here, depth + 1)

    try:
        walk(_default_entries(rec), _ports(rec), (), 0)
        names = {r: n for r, n in con.execute(
            "SELECT record, name FROM assets WHERE record IN (%s)" % ",".join("?" * len(found)),
            [f["record"] for f in found]).fetchall()} if found else {}
    finally:
        con.close()
    if not found:
        return []

    catalog_items = items(install)
    # several weapons under one top-level hardpoint (a turret's guns): number them
    per_top: dict[str, int] = {}
    for f in found:
        per_top[f["path"][0]["port"]] = per_top.get(f["path"][0]["port"], 0) + 1
    seen_top: dict[str, int] = {}
    out = []
    for f in found:
        top = f["path"][0]["port"]
        label = _label(f["path"][0]["port"])
        if per_top[top] > 1:
            seen_top[top] = seen_top.get(top, 0) + 1
            label += f" {seen_top[top]}"
        default = f["record"]
        default_name = names.get(default) or catalog.humanize(default)
        opts = [(r, it["name"]) for r, it in catalog_items.items()
                if it["type"] == f["type"] and it["size"] == f["size"] and r.lower() != default.lower()
                and not _JUNK.search(r) and (not it["required_tags"] or it["required_tags"] == f["required_tags"])]
        opts.sort(key=lambda o: (o[1].lower(), o[0].lower()))
        dup = {}
        for _, n in opts + [(default, default_name)]:
            dup[n.lower()] = dup.get(n.lower(), 0) + 1
        out.append({
            "id": "/".join(step["port"] for step in f["path"]),
            "path": list(f["path"]),
            "label": label,
            "type": f["type"],
            "kind": TYPE_LABELS.get(f["type"], f["type"]),
            "size": f["size"],
            "default": {"record": default, "name": default_name},
            "options": [{"record": r, "name": n if dup[n.lower()] == 1 else f"{n} ({r})"} for r, n in opts],
        })
    return out


def check(install: Install, asset: dict, picks: dict | None) -> dict[str, str]:
    """The picks that change something, checked against the ship's slots: {slot id: record}.
    A pick that isn't one of its slot's options raises ValueError."""
    if not picks:
        return {}
    by_id = {s["id"]: s for s in slots(install, asset)}
    out = {}
    for sid, record in picks.items():
        record = str(record or "")
        s = by_id.get(str(sid))
        if not s:
            raise ValueError(f"{asset.get('name') or asset.get('record')} has no weapon slot {sid}")
        if not record or record.lower() == s["default"]["record"].lower():
            continue
        match = [o["record"] for o in s["options"] if o["record"].lower() == record.lower()]
        if not match:
            raise ValueError(f"{record} doesn't fit {s['label']} (size {s['size']} {s['kind']})")
        out[s["id"]] = match[0]
    return out


# ---------- swapping on the model ----------

def _parents(nodes: list) -> dict[int, int]:
    par = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            par[c] = i
    return par


def locate(doc: dict, paths: list[list[dict]]) -> dict[tuple, tuple[int, int | None]]:
    """Where every step of the slots' paths is in the model: {ports down to the step: (the
    node it hangs on, its item node or None if the model lacks it)}.

    An item's node is named like its record and hangs from the bone of its port, or from a
    node named like the port. Ports can share a bone, a bone can have the name of another
    port, and a turret can have ports named like the ship's. So the items are looked up
    level by level, never inside another item, and all the ports of one level are matched
    together, by how well each item's offset fits, so no two of them get the same node."""
    nodes = doc.get("nodes", [])

    def called(i: int) -> str:
        return (nodes[i].get("name") or "").lower()

    tree: dict[tuple, dict] = {(): {}}
    items, hosts = set(), set()
    for path in paths:
        keys: tuple = ()
        for step in path:
            tree.setdefault(keys, {}).setdefault(step["port"], step)
            keys += (step["port"],)
            tree.setdefault(keys, {})
            items |= {step["item"].lower(), step["named"].lower()}
            hosts |= {step["bone"].lower(), step["port"].lower()}
    hosts.discard("")
    taken: set[int] = set()
    out: dict[tuple, tuple[int, int | None]] = {}

    def look(start: list[int]):
        """(depth, node) for the nodes that aren't inside a further item, and the
        (depth, host, item) places among them."""
        seen, places, inside, todo = set(), [], [], [(0, i) for i in start]
        while todo:
            d, i = todo.pop(0)
            if i in seen or i in taken and d:
                continue
            seen.add(i)
            inside.append((d, i))
            for c in nodes[i].get("children", []):
                if called(i) in hosts and called(c) in items:
                    places.append((d, i, c))
                else:
                    todo.append((d + 1, c))
        return inside, places

    def level(keys: tuple, start: list[int]):
        steps = list(tree[keys].values())
        if not steps or not start:
            return
        inside, places = look(start)
        fits = []
        for n, step in enumerate(steps):
            bone = (step["bone"] or step["port"]).lower()
            for order, (d, h, c) in enumerate(places):
                if c in taken or called(c) not in (step["item"].lower(), step["named"].lower()) \
                        or called(h) not in (bone, step["port"].lower()):
                    continue
                off = 0.0 if step["at"] is None else float(np.linalg.norm(_matrix(nodes[c])[:3, 3] - step["at"]))
                fits.append((called(h) != bone, off > 0.01, step["at"] is None, round(off, 4), d, n, order))
        got: dict[int, tuple[int, int]] = {}
        for *_, n, order in sorted(fits):
            _, h, c = places[order]
            if n not in got and c not in taken:
                got[n] = (h, c)
                taken.add(c)
        for n, step in enumerate(steps):
            here = keys + (step["port"],)
            if n in got:
                out[here] = got[n]
                level(here, [got[n][1]])
                continue
            for name in dict.fromkeys(((step["bone"] or step["port"]).lower(), step["port"].lower())):
                bones = [i for _, i in inside if called(i) == name]
                if bones:
                    out[here] = (bones[0], None)
                    level(here, bones)
                    break

    level((), list((doc.get("scenes") or [{}])[doc.get("scene", 0)].get("nodes", [])))
    return out


def _keys(path: list[dict]) -> tuple:
    return tuple(step["port"] for step in path)


def _place(step: dict) -> np.ndarray:
    """A port's own offset from its bone, from the records."""
    m = np.eye(4)
    if step.get("turn"):
        (cx, cy, cz), (sx, sy, sz) = np.cos(np.radians(step["turn"])), np.sin(np.radians(step["turn"]))
        m[:3, :3] = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                     @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    if step.get("at"):
        m[:3, 3] = step["at"]
    return m


def _put(doc: dict, host: int, old: int | None, new: int, place: np.ndarray) -> None:
    """Hang node `new` on `host` with the port's offset, in the place of `old`. The old
    item's nodes stay in the file but in no scene: no viewer, print or export draws them."""
    m = place @ _matrix(doc["nodes"][new])
    doc["nodes"][new].pop("matrix", None)
    if not np.allclose(m, np.eye(4), atol=1e-6):
        doc["nodes"][new]["matrix"] = [float(x) for x in m.T.reshape(-1)]
    kids = doc["nodes"][host].setdefault("children", [])
    if old is None:
        kids.append(new)
    else:
        kids[kids.index(old)] = new


def _matrix(nd: dict) -> np.ndarray:
    return models._node_matrix(nd)


def merge(doc: dict, bin_: bytes, src: dict, src_bin: bytes) -> tuple[bytes, dict]:
    """Copy another GLB's buffers, materials, textures and meshes into doc (skins
    dropped). Returns the new binary chunk and index offsets for instancing nodes."""
    bin_ += b"\0" * (-len(bin_) % 8)
    offset = len(bin_)
    bin_ += src_bin
    if not doc.get("buffers"):
        doc["buffers"] = [{}]
    doc["buffers"][0]["byteLength"] = len(bin_)
    base = {k: len(doc.setdefault(k, [])) for k in
            ("bufferViews", "accessors", "images", "samplers", "textures", "materials", "meshes")}
    for bv in src.get("bufferViews", []):
        doc["bufferViews"].append({**bv, "buffer": 0, "byteOffset": bv.get("byteOffset", 0) + offset})
    for a in src.get("accessors", []):
        a = json.loads(json.dumps(a))
        if "bufferView" in a:
            a["bufferView"] += base["bufferViews"]
        for part in ("indices", "values"):
            sp = (a.get("sparse") or {}).get(part)
            if sp and "bufferView" in sp:
                sp["bufferView"] += base["bufferViews"]
        doc["accessors"].append(a)
    for im in src.get("images", []):
        im = dict(im)
        if "bufferView" in im:
            im["bufferView"] += base["bufferViews"]
        doc["images"].append(im)
    doc["samplers"].extend(src.get("samplers", []))

    def retex(o):
        if isinstance(o, dict):
            o = {k: retex(v) for k, v in o.items()}
            if "source" in o and isinstance(o["source"], int):
                o["source"] += base["images"]
            return o
        if isinstance(o, list):
            return [retex(v) for v in o]
        return o

    for t in src.get("textures", []):
        t = retex(t)
        if isinstance(t.get("sampler"), int):
            t["sampler"] += base["samplers"]
        doc["textures"].append(t)

    def remat(o):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                v = remat(v)
                if k.endswith("Texture") and isinstance(v, dict) and isinstance(v.get("index"), int):
                    v = {**v, "index": v["index"] + base["textures"]}
                out[k] = v
            return out
        if isinstance(o, list):
            return [remat(v) for v in o]
        return o

    for m in src.get("materials", []):
        doc["materials"].append(remat(m))
    for m in src.get("meshes", []):
        prims = []
        for p in m.get("primitives", []):
            q = {k: v for k, v in p.items() if k not in ("attributes", "indices", "material", "targets")}
            q["attributes"] = {k: v + base["accessors"] for k, v in p.get("attributes", {}).items()
                               if not k.startswith(("JOINTS_", "WEIGHTS_"))}
            if "indices" in p:
                q["indices"] = p["indices"] + base["accessors"]
            if "material" in p:
                q["material"] = p["material"] + base["materials"]
            if p.get("targets"):
                q["targets"] = [{k: v + base["accessors"] for k, v in t.items()} for t in p["targets"]]
            prims.append(q)
        doc["meshes"].append({k: v for k, v in m.items() if k != "primitives"} | {"primitives": prims})
    used = set(doc.get("extensionsUsed", [])) | set(src.get("extensionsUsed", []))
    if used:
        doc["extensionsUsed"] = sorted(used)
    return bin_, {"src": src, "mesh0": base["meshes"]}


def instance(doc: dict, merged: dict, name: str) -> int:
    """Add a copy of a merged GLB's scene as an item node named `name`, in the frame of
    the hardpoint it goes on. A ship export's items sit inside its Z-up root, and an
    item exported on its own has that root above it: the root's turn is undone, so
    the item lines up with its hardpoint like the one it replaces."""
    src, nodes = merged["src"], doc["nodes"]

    def copy(i):
        s = src["nodes"][i]
        nd = {k: v for k, v in s.items() if k in ("name", "matrix", "translation", "rotation", "scale", "extras")}
        if "mesh" in s:
            nd["mesh"] = s["mesh"] + merged["mesh0"]
        k = len(nodes)
        nodes.append(nd)
        kids = [copy(c) for c in s.get("children", [])]
        if kids:
            nodes[k]["children"] = kids
        return k

    roots = (src.get("scenes") or [{}])[src.get("scene", 0)].get("nodes", [])
    to_cry = np.array(models._Y_UP_TO_CRY, dtype=float).reshape(4, 4).T
    wrap = len(nodes)
    nodes.append({"name": name})
    if len(roots) == 1:
        m = to_cry @ _matrix(src["nodes"][roots[0]])
        kids = src["nodes"][roots[0]].get("children", [])
        if not np.allclose(m, np.eye(4), atol=1e-6):
            nodes[wrap]["matrix"] = [float(x) for x in m.T.reshape(-1)]
        nodes[wrap]["children"] = [copy(c) for c in kids]
    else:
        nodes[wrap]["matrix"] = list(models._Y_UP_TO_CRY)
        nodes[wrap]["children"] = [copy(r) for r in roots]
    return wrap


def _loose_parts(doc: dict, tree: _Tree, item: int, parts: list[str], kept: set[int]) -> list[int]:
    """The item's own parts that the export hung on the ship instead of on the item. They
    have to go with it, or its barrels stay behind. `kept`: the other slots' items."""
    inside = set(tree.under(item))
    return [i for i in tree.parts(item, set(parts) - {""})
            if i not in inside and i not in kept and not kept & set(tree._above(i, -1))]


def _drop(doc: dict, gone: list[int]) -> None:
    """Take nodes off the scene."""
    lost = set(gone)
    if lost:
        for nd in doc["nodes"]:
            if lost & set(nd.get("children", [])):
                nd["children"] = [c for c in nd["children"] if c not in lost]
                if not nd["children"]:
                    del nd["children"]


def _vacant(doc: dict, host: int, taken: set[int]) -> bool:
    """Nothing drawn hangs on the host but the items of other slots."""
    nodes, todo = doc["nodes"], [c for c in doc["nodes"][host].get("children", []) if c not in taken]
    while todo:
        i = todo.pop()
        if "mesh" in nodes[i]:
            return False
        todo += nodes[i].get("children", [])
    return True


def swap_items(glb: Path, out: Path, paths: list[list[dict]], swaps: list[tuple[list[dict], str, Path]],
               log=print) -> int:
    """Write `glb` to `out` with each (slot path, new record, new item GLB) swapped. `paths`
    are the paths of all the ship's slots. Returns how many items were swapped."""
    doc, bin_, version = models._read_glb(glb)
    merged: dict[str, dict] = {}
    done = 0
    spots = locate(doc, paths)
    taken = {i for _, i in spots.values() if i is not None}
    tree = _Tree(doc)
    loose = {_keys(path): _loose_parts(doc, tree, i, path[-1]["parts"], taken - {i})
             for path, _, _ in swaps for i in [spots.get(_keys(path), (None, None))[1]] if i is not None}
    for path, new, item_glb in swaps:
        host, item = spots.get(_keys(path), (None, None))
        # an item the export left out can still be swapped for another on its bare port,
        # as long as the rest of its mount is there
        whole = len(path) == 1 or spots.get(_keys(path)[:-1], (None, None))[1] is not None
        if host is None or item is None and not (whole and _vacant(doc, host, taken)):
            log(f"couldn't find {path[-1]['item']} on {'/'.join(_keys(path))} in the model; left as is")
            continue
        if new not in merged:
            src, src_bin, _ = models._read_glb(item_glb)
            bin_, merged[new] = merge(doc, bin_, src, src_bin)
        place = _place(path[-1]) if item is None else _matrix(doc["nodes"][item])
        _put(doc, host, item, instance(doc, merged[new], new), place)
        _drop(doc, loose.get(_keys(path), []))
        done += 1
    models._write_glb(out, doc, bin_, version)
    return done


# ---------- items the export got wrong ----------

def fix_wrong_items(doc: dict, bin_: bytes, paths: list[list[dict]], export) -> tuple[bytes, list[str]]:
    """Some loadout entries name one item and link to another. The game goes by the link and
    StarBreaker by the name: the Titan Renegade had missiles where its wing guns go, and the
    Firebird a gun where a gimbal goes. Put the linked item there, with the guns the ship
    gives it. `export(item)` returns an item's own GLB. Returns the binary chunk and the
    items put in."""
    wrong = {}
    for path in paths:
        for n, step in enumerate(path):
            if step["item"].lower() != step["named"].lower():
                wrong.setdefault(_keys(path[:n + 1]), path[:n + 1])
                break
    if not wrong:
        return bin_, []
    nodes = doc["nodes"]
    spots = locate(doc, paths)
    merged: dict[str, dict | None] = {}
    fixed = []

    def add(name: str) -> int | None:
        nonlocal bin_
        if name.lower() not in merged:
            glb = export(name)
            if glb is None:
                merged[name.lower()] = None
            else:
                src, src_bin, _ = models._read_glb(glb)
                bin_, merged[name.lower()] = merge(doc, bin_, src, src_bin)
        m = merged[name.lower()]
        return None if m is None else instance(doc, m, name)

    for keys, path in wrong.items():
        step = path[-1]
        host, item = spots.get(keys, (None, None))
        if item is None or (nodes[item].get("name") or "").lower() != step["named"].lower():
            continue
        new = add(step["item"])
        if new is None:
            continue
        below = [p[len(path):] for p in paths if _keys(p)[:len(path)] == keys and len(p) > len(path)]
        # what the ship puts on the item: the export hung it wherever it found room, here on
        # the same port
        loose = {s["item"].lower() for p in below for s in p} | {s["named"].lower() for p in below for s in p}
        parts = [n for p in below for n in p[-1]["parts"]] + step["parts"]
        held = {i for k, (_, i) in spots.items() if i is not None and k[:len(path)] != keys}
        tree = _Tree(doc)
        old = [i for i in tree.under(host) if i in tree.world and i not in held
               and (i == item or tree.name(i) in loose)]
        astray = [k for i in old for k in _loose_parts(doc, tree, i, parts, held)]
        _put(doc, host, item, new, _matrix(nodes[item]))
        nodes[host]["children"] = [c for c in nodes[host]["children"]
                                   if c == new or c in held or (nodes[c].get("name") or "").lower() not in loose]
        _drop(doc, astray)
        fixed.append(step["item"])
        if not below:
            continue
        inner = {"scenes": [{"nodes": [new]}], "nodes": nodes}
        there = locate(inner, below)
        for p in below:
            at, gun = there.get(_keys(p), (None, None))
            if at is None or gun is not None or len(p) > 1:
                continue
            k = add(p[0]["item"])
            if k is not None:
                _put(doc, at, None, k, _place(p[0]))
    return bin_, fixed


# ---------- parts the export left off ----------
#
# A ship's loadout names an item either by a link to its record or by its class name. For
# an item named the second way StarBreaker leaves out what the item carries by default:
# the front turret of the Redeemer had two gatlings with no barrels, firing mechanisms,
# power arrays or vents, while the same guns in the rear turret were whole. The missing
# parts are copied from a whole copy of the item, on the ship or exported on its own.

PARTS_VERSION = 3
_ARMED = {"WeaponGun", "WeaponMount", "Turret", "TurretBase", "MissileLauncher", "BombLauncher",
          "GroundVehicleMissileLauncher"}
_PARTS = _ARMED | {"WeaponAttachment", "Missile", "Bomb"}


def carried_parts(install: Install, asset: dict) -> dict[str, set[str]]:
    """{item: parts it carries by default} in lower case, for every weapon, mount and turret
    the ship leaves as the game sets it up. Items the ship fits out itself are left out."""
    rec = _read(install, asset.get("record_path") or "")
    if not rec:
        return {}
    con = catalog.connect(install)
    cache: dict[str, dict | None] = {}
    out: dict[str, set[str]] = {}
    own: set[str] = set()

    def modeled(name: str) -> bool:
        row = con.execute("SELECT geometry FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1", (name,)).fetchone()
        return bool(row and row[0] and json.loads(row[0]))

    def walk(entries: list, depth: int):
        for e in entries or []:
            if not isinstance(e, dict) or not e.get("itemPortName") or depth > 6:
                continue
            name, r = _lookup(install, con, cache, e)
            if not name or r is None:
                continue
            given = (e.get("loadout") or {}).get("entries")
            defaults = _default_entries(r)
            if item_info(r)["type"] in _ARMED:
                if given:
                    own.add(name.lower())
                elif defaults and name.lower() not in out:
                    parts = set()
                    for d in defaults:
                        part, pr = _lookup(install, con, cache, d) if isinstance(d, dict) else ("", None)
                        if part and pr and item_info(pr)["type"] in _PARTS and modeled(part):
                            parts.add(part.lower())
                    if parts:
                        out[name.lower()] = parts
            walk(given or defaults, depth + 1)

    try:
        walk(_default_entries(rec), 0)
    finally:
        con.close()
    return {k: v for k, v in out.items() if k not in own}


class _Tree:
    """A GLB's reachable nodes with their parents, names and places."""

    def __init__(self, doc: dict):
        self.nodes = doc.get("nodes", [])
        self.parent: dict[int, int] = {}
        self.world: dict[int, np.ndarray] = {}
        roots = (doc.get("scenes") or [{}])[doc.get("scene", 0)].get("nodes", [])
        todo = [(r, None) for r in roots]
        while todo:
            i, p = todo.pop()
            if i in self.world:
                continue
            m = _matrix(self.nodes[i])
            self.world[i] = m if p is None else self.world[p] @ m
            if p is not None:
                self.parent[i] = p
            todo += [(c, i) for c in self.nodes[i].get("children", [])]

    def name(self, i: int) -> str:
        return (self.nodes[i].get("name") or "").lower()

    def named(self, names: set[str]) -> list[int]:
        return [i for i in self.world if self.name(i) in names]

    def under(self, i: int) -> list[int]:
        out, todo = [], list(self.nodes[i].get("children", []))
        while todo:
            k = todo.pop()
            out.append(k)
            todo += self.nodes[k].get("children", [])
        return out

    def parts(self, item: int, names: set[str]) -> list[int]:
        """The item's parts: the ones under it, and the ones the export hung elsewhere but
        put exactly on one of its empty mount points."""
        inside = self.under(item)
        got = [i for i in inside if self.name(i) in names]
        held = set(got)
        got = [i for i in got if not held & set(self._above(i, item))]
        empty = [self.world[i][:3, 3] for i in inside if not self.nodes[i].get("children") and "mesh" not in self.nodes[i]]
        skip = set(inside) | {item}
        for i in self.named(names) if empty else []:
            if i not in skip and np.linalg.norm(np.array(empty) - self.world[i][:3, 3], axis=1).min() < 1e-3:
                got.append(i)
        return got

    def _above(self, i: int, top: int) -> list[int]:
        out = []
        while i in self.parent and self.parent[i] != top:
            i = self.parent[i]
            out.append(i)
        return out


def _hang(doc: dict, tree: _Tree, item: int, place: np.ndarray, copy) -> None:
    """Hang a copied part on the item: on its empty mount point there, or on the item itself."""
    at = tree.world[item] @ place
    host = item
    for i in tree.under(item):
        if (i in tree.world and not tree.nodes[i].get("children") and "mesh" not in tree.nodes[i]
                and np.linalg.norm(tree.world[i][:3, 3] - at[:3, 3]) < 1e-3):
            host = i
            break
    k = copy()
    nd = doc["nodes"][k]
    for key in ("matrix", "translation", "rotation", "scale"):
        nd.pop(key, None)
    m = np.linalg.inv(tree.world[host]) @ at
    if not np.allclose(m, np.eye(4), atol=1e-6):
        nd["matrix"] = [float(x) for x in m.T.reshape(-1)]
    doc["nodes"][host].setdefault("children", []).append(k)


def _copy_nodes(doc: dict, src_nodes: list, i: int, mesh0: int = 0) -> int:
    s = src_nodes[i]
    nd = {k: v for k, v in s.items() if k in ("name", "matrix", "translation", "rotation", "scale", "extras")}
    if "mesh" in s:
        nd["mesh"] = s["mesh"] + mesh0
    k = len(doc["nodes"])
    doc["nodes"].append(nd)
    kids = [_copy_nodes(doc, src_nodes, c, mesh0) for c in list(s.get("children", []))]
    if kids:
        doc["nodes"][k]["children"] = kids
    return k


def fill_parts(doc: dict, bin_: bytes, carried: dict[str, set[str]], export) -> tuple[bytes, list[str]]:
    """Give every item that came out with none of its parts the ones it carries by default.
    `export(item)` returns the item's own GLB, for a ship with no whole copy to take them
    from. Returns the binary chunk and the names of the items filled."""
    filled = []
    # turrets before mounts before guns, so a gun that comes with its turret is seen too
    done: set[str] = set()
    while True:
        tree = _Tree(doc)
        todo = [n for n in carried if n not in done]
        items = [i for i in tree.named(set(todo))]
        if not items:
            return bin_, filled
        first = min(items, key=lambda i: len(tree._above(i, -1)))
        name, names = tree.name(first), carried[tree.name(first)]
        done.add(name)
        copies = {i: tree.parts(i, names) for i in items if tree.name(i) == name}
        bare = [i for i, got in copies.items() if not got]
        if not bare:
            continue

        def skinned(parts, nodes, tree_):
            return any("skin" in nodes[k] for p in parts for k in [p, *tree_.under(p)])

        whole = max((i for i, got in copies.items() if got and not skinned(got, tree.nodes, tree)),
                    key=lambda i: len(copies[i]), default=None)
        if whole is not None:
            inv = np.linalg.inv(tree.world[whole])
            source = [(p, inv @ tree.world[p]) for p in copies[whole]]
            src_nodes, mesh0 = doc["nodes"], 0
        else:
            glb = export(name)
            if glb is None:
                continue
            src, src_bin, _ = models._read_glb(glb)
            other = _Tree(src)
            root = max(other.named({name}), key=lambda i: len(other.parts(i, names)), default=None)
            if root is not None:
                inv, found = np.linalg.inv(other.world[root]), other.parts(root, names)
            else:
                inv, found = np.array(models._Y_UP_TO_CRY, dtype=float).reshape(4, 4).T, other.named(names)
            if not found:
                continue
            source = [(p, inv @ other.world[p]) for p in found]
            bin_, merged = merge(doc, bin_, src, src_bin)
            src_nodes, mesh0 = src["nodes"], merged["mesh0"]
        for i in bare:
            for p, place in source:
                _hang(doc, tree, i, place, lambda: _copy_nodes(doc, src_nodes, p, mesh0))
            filled.append(tree.nodes[i].get("name") or name)


def drop_doubled(doc: dict, paths: list[list[dict]]) -> list[str]:
    """A loadout can list one port twice, and the export then hangs the item there twice, one
    copy inside the other. Keep one. Returns the names of the copies dropped."""
    steps = {_keys(p[:n + 1]): s for p in paths for n, s in enumerate(p) if s["twice"]}
    if not steps:
        return []
    nodes, spots = doc["nodes"], locate(doc, paths)
    held = {i for _, i in spots.values() if i is not None}
    gone = []
    for keys in steps:
        host, item = spots.get(keys, (None, None))
        if item is not None:
            gone += [c for c in nodes[host]["children"] if c not in held and nodes[c].get("name") == nodes[item].get("name")
                     and np.allclose(_matrix(nodes[c]), _matrix(nodes[item]), atol=1e-4)]
    _drop(doc, gone)
    return [nodes[i]["name"] for i in gone]


def variant_items(install: Install, asset: dict, changes: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """(items on ports the ship's variant switches on, items on ports it switches off). Each
    is a step (see _slots) with the items the ship hangs on it under "below"."""
    rec = _read(install, asset.get("record_path") or "")
    on = {p for p, c in changes.items() if c["was_hidden"] and not c["hidden"]}
    off = {p for p, c in changes.items() if c["hidden"]}
    if not rec or not on | off:
        return [], []
    con = catalog.connect(install)
    cache: dict[str, dict | None] = {}

    def step(e: dict, ports: dict, depth: int) -> dict | None:
        name, r = _lookup(install, con, cache, e)
        if not name or r is None or _is_vehicle(r) or depth > 6:
            return None
        row = con.execute("SELECT geometry FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1",
                          (_record_name(r) or name,)).fetchone()
        port = str(e["itemPortName"])
        inner = _ports(r)
        return {"port": port, "item": _record_name(r) or name, "named": name, "twice": False, "parts": [],
                "modeled": bool(row and row[0] and json.loads(row[0])),
                "below": [s for s in (step(d, inner, depth + 1) for d in (e.get("loadout") or {}).get("entries") or []
                                      if isinstance(d, dict) and d.get("itemPortName")) if s],
                **(ports.get(port.lower()) or {"bone": "", "at": None, "turn": None})}

    try:
        entries = [e for e in _default_entries(rec) if isinstance(e, dict) and e.get("itemPortName")]
        ports = _ports(rec)
        added, gone = ([s for s in (step(e, ports, 0) for e in entries if str(e["itemPortName"]).lower() in which) if s]
                       for which in (on, off))
    finally:
        con.close()
    return added, gone


def fix_variant_items(doc: dict, bin_: bytes, added: list[dict], gone: list[dict], export) -> tuple[bytes, list[str], list[str]]:
    """Hang the items of the ports a variant switches on, with everything the ship hangs on
    them, and take off the ones it switches off (see variants). `export(item)` returns an
    item's own GLB. Returns the binary chunk and the names of the items added and removed."""
    merged: dict[str, dict | None] = {}

    def add(name: str) -> int | None:
        nonlocal bin_
        if name.lower() not in merged:
            glb = export(name)
            merged[name.lower()] = None
            if glb is not None:
                src, src_bin, _ = models._read_glb(glb)
                bin_, merged[name.lower()] = merge(doc, bin_, src, src_bin)
        m = merged[name.lower()]
        return None if m is None else instance(doc, m, name)

    def dress(scene: dict, steps: list[dict]) -> list[str]:
        """Hang each step's item on its bare port in the scene, then what goes on it."""
        spots, hung = locate(scene, [[s] for s in steps]), []
        taken = {i for _, i in spots.values() if i is not None}
        for s in steps:
            host, item = spots.get((s["port"],), (None, None))
            if item is None and host is not None and s["modeled"] and _vacant(doc, host, taken):
                item = add(s["item"])
                if item is not None:
                    _put(doc, host, None, item, _place(s))
                    hung.append(s["item"])
            if item is not None and s["below"]:
                dress({"scenes": [{"nodes": [item]}], "nodes": doc["nodes"]}, s["below"])
        return hung

    spots = locate(doc, [[s] for s in gone])
    off = [(s["item"], spots[(s["port"],)][1]) for s in gone if spots.get((s["port"],), (None, None))[1] is not None]
    _drop(doc, [i for _, i in off])
    hung = dress(doc, added)   # this extends bin_
    return bin_, hung, [name for name, _ in off]


def fix_missing_parts(glb: Path, install: Install, settings: dict, asset: dict, variant: str, log=print) -> int:
    """Put back the gun barrels and other default parts the export left off, once per file."""
    mark = glb.with_name(glb.name + ".parts")
    try:
        if mark.exists() and mark.read_text().strip() == f"{PARTS_VERSION}:{glb.stat().st_mtime_ns}":
            return 0
    except OSError:
        pass

    def export(name: str) -> Path | None:
        con = catalog.connect(install)
        try:
            row = con.execute("SELECT * FROM assets WHERE record = ? COLLATE NOCASE LIMIT 1", (name,)).fetchone()
        finally:
            con.close()
        if not row or row["record"] == asset.get("record"):
            return None
        log(f"exporting {row['name']} for its missing parts")
        try:
            return models.glb_for(install, settings, dict(row), variant, log=log)
        except (OSError, RuntimeError, ValueError) as e:
            log(f"couldn't export {row['name']}: {e}")
            return None

    try:
        carried = carried_parts(install, asset)
        paths = [s["path"] for s in slots(install, asset)]
        filled, fixed = [], []
        doubled, hung, off = [], [], []
        changes = variants.ports(install, asset, settings, log)
        added, gone = variant_items(install, asset, changes or {})
        if carried or added or gone or any(step["twice"] or step["item"].lower() != step["named"].lower() for p in paths for step in p):
            doc, bin_, version = models._read_glb(glb)
            bin_, hung, off = fix_variant_items(doc, bin_, added, gone, export)
            if hung:
                log("put on what this variant adds: " + ", ".join(sorted(set(hung))))
            if off:
                log("took off what this variant leaves out: " + ", ".join(sorted(set(off))))
            doubled = drop_doubled(doc, paths)
            bin_, fixed = fix_wrong_items(doc, bin_, paths, export)
            bin_, filled = fill_parts(doc, bin_, carried, export)
            if fixed:
                log("put the right item on its mount: " + ", ".join(sorted(set(fixed))))
            if filled:
                log(f"put back the parts missing from {len(filled)} item(s): " + ", ".join(sorted(set(filled))))
            if doubled:
                log("dropped the second copy of " + ", ".join(sorted(set(doubled))))
            if hung or off or doubled or fixed or filled:
                models._write_glb(glb, doc, bin_, version)
        if changes is not None:
            mark.write_text(f"{PARTS_VERSION}:{glb.stat().st_mtime_ns}")
    except (OSError, ValueError, KeyError, IndexError) as e:
        glb.with_name(glb.name + ".tmp").unlink(missing_ok=True)
        log(f"couldn't check {glb.name} for missing parts: {e}")
        return 0
    return len(filled) + len(fixed) + len(doubled) + len(hung) + len(off)


def loadout_glb(install: Install, settings: dict, asset: dict, glb: Path, variant: str,
                picks: dict | None, log=print) -> Path:
    """The model file with its weapons swapped for the picks ({slot id: record}),
    cached beside it. No picks, or only defaults, keeps the file itself."""
    chosen = check(install, asset, picks)
    if not chosen:
        return glb
    key = json.dumps(sorted(chosen.items())) + f"|{LOADOUT_VERSION}"
    out = glb.with_name(glb.name[:-4] + f".lo{hashlib.sha1(key.encode()).hexdigest()[:10]}.glb")
    by_id = {s["id"]: s for s in slots(install, asset)}
    con = catalog.connect(install)
    try:
        item_assets = {}
        for record in set(chosen.values()):
            row = con.execute("SELECT * FROM assets WHERE record = ? LIMIT 1", (record,)).fetchone()
            if not row:
                raise ValueError(f"{record} isn't in the index")
            item_assets[record] = dict(row)
    finally:
        con.close()
    with models._lock(str(out)):
        item_glbs = {}
        for record, a in item_assets.items():
            log(f"exporting {a['name']}")
            item_glbs[record] = models.glb_for(install, settings, a, variant if variant in models.VARIANTS else "preview", log=log)
        newest = max([glb.stat().st_mtime] + [p.stat().st_mtime for p in item_glbs.values()])
        if out.exists() and out.stat().st_size > 0 and out.stat().st_mtime >= newest:
            return out
        swaps = [(by_id[sid]["path"], rec, item_glbs[rec]) for sid, rec in chosen.items()]
        n = swap_items(glb, out, [s["path"] for s in by_id.values()], swaps, log)
        log(f"swapped {n} weapon(s)")
    return out
