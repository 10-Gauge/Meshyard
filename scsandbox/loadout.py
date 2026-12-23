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

from . import catalog, models
from .installs import Install

# Item types a slot can swap; anything else in the loadout (seats, coolers, mounts,
# turrets themselves) stays as the game has it.
SWAPPABLE = {"WeaponGun", "WeaponMining", "MissileLauncher"}
TYPE_LABELS = {"WeaponGun": "gun", "WeaponMining": "mining laser", "MissileLauncher": "missile rack"}
# Records that aren't real items: distance models, stand-ins and test records.
_JUNK = re.compile(r"(?i)(lowpoly|dummy|template|placeholder|(^|_)test(_|$))")
LOADOUT_VERSION = 1   # bump to rebuild cached swapped models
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
        _slot_cache[key] = _slots(install, asset)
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
    from the ship down to the item ("hardpoint_gun_nose/hardpoint_class_2")."""
    rec = _read(install, asset.get("record_path") or "")
    if not rec:
        return []
    con = catalog.connect(install)
    found: list[dict] = []
    cache: dict[str, dict | None] = {}

    def walk(entries: list, path: tuple, depth: int):
        if depth > 6:
            return
        for e in entries or []:
            if not isinstance(e, dict) or not e.get("itemPortName"):
                continue
            name, r = _lookup(install, con, cache, e)
            if not name or r is None:
                continue
            here = path + (str(e["itemPortName"]),)
            info = item_info(r)
            if info["type"] in SWAPPABLE and info["size"] > 0:
                found.append({"ports": here, "record": name, **info})
                continue   # a weapon's own parts (barrels, missiles) go with it
            nested = ((e.get("loadout") or {}).get("entries")) or _default_entries(r)
            walk(nested, here, depth + 1)

    try:
        walk(_default_entries(rec), (), 0)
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
        per_top[f["ports"][0]] = per_top.get(f["ports"][0], 0) + 1
    seen_top: dict[str, int] = {}
    out = []
    for f in found:
        top = f["ports"][0]
        label = _label(top)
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
            "id": "/".join(f["ports"]),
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


def find_item(doc: dict, ports: list[str], record: str) -> tuple[int, int] | None:
    """(hardpoint node, item node) of the item `record` on the port chain `ports`:
    the item node is named like its record and hangs from a node named like the last
    port, which sits under nodes named like the ports before it."""
    nodes = doc.get("nodes", [])
    par = _parents(nodes)
    want = [p.lower() for p in ports]
    rec = record.lower()
    for h, nd in enumerate(nodes):
        if (nd.get("name") or "").lower() != want[-1]:
            continue
        # the ports above must appear among the ancestors, in order
        need = list(reversed(want[:-1]))
        j = par.get(h)
        while j is not None and need:
            if (nodes[j].get("name") or "").lower() == need[0]:
                need.pop(0)
            j = par.get(j)
        if need:
            continue
        for c in nd.get("children", []):
            if (nodes[c].get("name") or "").lower() == rec:
                return h, c
    return None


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


def swap_items(glb: Path, out: Path, swaps: list[tuple[list[str], str, str, Path]], log=print) -> int:
    """Write `glb` to `out` with each (ports, default record, new record, new item GLB)
    swapped. Returns how many items were swapped."""
    doc, bin_, version = models._read_glb(glb)
    merged: dict[str, dict] = {}
    done = 0
    for ports, old, new, item_glb in swaps:
        hit = find_item(doc, ports, old)
        if not hit:
            log(f"couldn't find {old} on {'/'.join(ports)} in the model; left as is")
            continue
        h, item = hit
        if new not in merged:
            src, src_bin, _ = models._read_glb(item_glb)
            bin_, merged[new] = merge(doc, bin_, src, src_bin)
        kids = doc["nodes"][h]["children"]
        at = kids.index(item)
        # the old item's nodes stay in the file but in no scene: no viewer, print or
        # export draws them
        kids[at] = instance(doc, merged[new], new)
        done += 1
    models._write_glb(out, doc, bin_, version)
    return done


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
        swaps = [(sid.split("/"), by_id[sid]["default"]["record"], rec, item_glbs[rec]) for sid, rec in chosen.items()]
        n = swap_items(glb, out, swaps, log)
        log(f"swapped {n} weapon(s)")
    return out
