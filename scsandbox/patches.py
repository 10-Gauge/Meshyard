"""What a patch changed: two builds side by side.

Every indexed build leaves a small snapshot behind (names, a fingerprint of each record and
what the ships can do), which stays when the build itself is cleared from the cache. So any
two builds ever indexed can be compared, LIVE with PTU or with a patch from months ago.
While both builds are still on disk, a changed item can also be opened up to see which of
its values moved.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import threading
from pathlib import Path

from . import browse, catalog, config, loadout, shipfacts
from .installs import Install

VERSION = 1
_lock = threading.Lock()


def _dir() -> Path:
    return config.home() / "history"


def _file(channel: str, build: str) -> Path:
    return _dir() / f"{channel}_{build}.v{VERSION}.json.gz"


def _install(build_dir: Path) -> Install | None:
    """The build a cache folder holds, also when the game has moved on since."""
    try:
        st = json.loads((build_dir / "state.json").read_text(encoding="utf-8"))
        if not st.get("complete"):
            return None
        inst = Install(st["channel"], Path(st.get("path") or "."), st["version"], str(st["change"]), st.get("branch", ""))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return inst if inst.build_id == build_dir.name and catalog.db_path(inst).exists() else None


def cached() -> dict[str, Install]:
    """Builds still in the cache: {"LIVE/5.0...": Install}"""
    out = {}
    for d in sorted((config.home() / "builds").glob("*/*")):
        if d.is_dir() and (inst := _install(d)):
            out[f"{inst.channel}/{inst.build_id}"] = inst
    return out


def builds() -> list[dict]:
    """Every build that can be compared, newest first."""
    have = cached()
    out = {k: {"id": k, "channel": i.channel, "version": i.version, "change": i.change, "cached": True}
           for k, i in have.items()}
    for f in _dir().glob(f"*.v{VERSION}.json.gz"):
        channel, _, build = f.name[:-len(f".v{VERSION}.json.gz")].partition("_")
        version, _, change = build.rpartition("-")
        out.setdefault(f"{channel}/{build}", {"id": f"{channel}/{build}", "channel": channel, "version": version,
                                              "change": change, "cached": False})
    return sorted(out.values(), key=lambda b: (int(b["change"]) if b["change"].isdigit() else 0, b["channel"]), reverse=True)


def snapshot(install: Install, shelf: browse.Shelf | None = None, log=print, tick=lambda share: None) -> dict:
    """{"items": {record: [name, group, fingerprint, tag]}, "facts": {record: facts}} of a build."""
    f = _file(install.channel, install.build_id)
    with _lock:
        try:
            with gzip.open(f, "rt", encoding="utf-8") as z:
                return json.load(z)
        except (OSError, ValueError, EOFError):
            pass
        log(f"reading the records of {install.channel} {install.version}")
        if shelf is None:
            con = catalog.connect(install)
            try:
                shelf = browse.Shelf(install, con)
            finally:
                con.close()
        records = catalog.build_dir(install) / "records"
        # mission copies say nothing a player would notice, and there are thousands
        rows = [it for it in shelf.items if not it["hidden"]]
        items = {}
        for n, it in enumerate(rows):
            try:
                mark = hashlib.blake2b((records / it["path"]).read_bytes(), digest_size=8).hexdigest()
            except OSError:
                mark = ""
            items[it["record"]] = [it["name"], it["group"], mark, it["tag"]]
            if n % 200 == 0:
                tick(0.7 * n / len(rows))
        out = {"channel": install.channel, "version": install.version, "change": install.change,
               "items": items, "facts": shelf.facts()}
        tick(1.0)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as z:
            json.dump(out, z)
        tmp.replace(f)
        return out


def of(build: str, log=print, tick=lambda share: None) -> dict:
    channel, _, bid = build.partition("/")
    if inst := cached().get(build):
        return snapshot(inst, log=log, tick=tick)
    if not re.fullmatch(r"[\w-]+", channel) or not re.fullmatch(r"[\w.\-]+", bid):
        raise LookupError("no such build")
    try:
        with gzip.open(_file(channel, bid), "rt", encoding="utf-8") as z:
            return json.load(z)
    except (OSError, ValueError, EOFError):
        raise LookupError(f"Nothing is kept of {channel} {bid.rpartition('-')[0]}.") from None


# ---------- the comparison ----------

def _num(v) -> str:
    return f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, (int, float)) else str(v or "none")


_LINES = [("Combat speed", ("speed", "combat"), " m/s"), ("Boost speed", ("speed", "boost"), " m/s"),
          ("Top speed", ("speed", "top"), " m/s"), ("Pitch", ("turn", "pitch"), "°/s"), ("Yaw", ("turn", "yaw"), "°/s"),
          ("Roll", ("turn", "roll"), "°/s"), ("Shields", ("shield",), ""), ("Crew", ("crew",), ""),
          ("Hydrogen fuel", ("fuel", "hydrogen"), " SCU"), ("Quantum fuel", ("fuel", "quantum"), " SCU"),
          ("Role", ("role",), "")]


def _get(d: dict, path: tuple):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def fact_changes(old: dict, new: dict) -> list[dict]:
    """[{"label", "old", "new", "up"}]: what a ship does differently. up: True when the
    number grew, None where growing means nothing."""
    out = []
    for label, path, unit in _LINES:
        a, b = _get(old, path), _get(new, path)
        if a != b and (a or b):
            both = isinstance(a, (int, float)) and isinstance(b, (int, float))
            out.append({"label": label, "old": _num(a) + (unit if a else ""), "new": _num(b) + (unit if b else ""),
                        "up": b > a if both else None})

    def fitted(f: dict) -> dict:
        return {(p["kind"], f"{p['name']} S{p['size']}"): p["count"] for p in (f.get("parts") or []) + (f.get("arms") or [])}
    a, b = fitted(old), fitted(new)
    for kind in dict.fromkeys(k for k, _ in (*a, *b)):
        before = sorted((n, c) for (k, n), c in a.items() if k == kind)
        after = sorted((n, c) for (k, n), c in b.items() if k == kind)
        if before != after:
            text = lambda rows: ", ".join(f"{c} x {n}" for n, c in rows) or "none"  # noqa: E731
            out.append({"label": kind, "old": text([r for r in before if r not in after]),
                        "new": text([r for r in after if r not in before]), "up": None})
    return out


def compare(a: dict, b: dict) -> dict:
    """What build b has that a hasn't, and the other way around: {"added", "removed",
    "changed": [{record, name, group, tag, changes}], "counts"}."""
    ia, ib = a["items"], b["items"]

    def row(record: str, it: list, changes: list | None = None) -> dict:
        return {"record": record, "name": it[0], "group": it[1], "tag": it[3], "changes": changes or []}
    added = [row(r, it) for r, it in ib.items() if r not in ia]
    removed = [row(r, it) for r, it in ia.items() if r not in ib]
    changed = []
    for r, it in ib.items():
        if r not in ia:
            continue
        old = ia[r]
        moved = fact_changes(a["facts"].get(r, {}), b["facts"].get(r, {})) if r in a["facts"] and r in b["facts"] else []
        if old[0] != it[0]:
            moved.insert(0, {"label": "Name", "old": old[0], "new": it[0], "up": None})
        if moved or old[2] != it[2]:
            changed.append(row(r, it, moved))
    order = {gid: i for i, gid in enumerate(browse.TITLES)}
    for rows in (added, removed, changed):
        rows.sort(key=lambda x: (order.get(x["group"], 99), not x["changes"], x["name"].lower()))
    return {"added": added, "removed": removed, "changed": changed, "titles": browse.TITLES,
            "a": {k: a[k] for k in ("channel", "version", "change")}, "b": {k: b[k] for k in ("channel", "version", "change")}}


_IDS = re.compile(r"(?i)^(_RecordId_|_RecordPath_|guid|uuid|.*(Id|GUID))$")


def _leaves(node, path: tuple = ()):
    if isinstance(node, dict):
        for k, v in node.items():
            if not _IDS.match(k):
                yield from _leaves(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            # a component is known by its type, which stays when others are added before it
            kind = v.get("_Type_") if isinstance(v, dict) and path[-1:] == ("Components",) else None
            yield from _leaves(v, (*path, str(kind or i)))
    else:
        yield path, node


def details(a: str, b: str, record: str, limit: int = 200) -> list[dict]:
    """Which values of one item's record moved between two builds: [{"where", "old", "new"}].
    Only while both builds are in the cache."""
    have = cached()
    if a not in have or b not in have:
        raise LookupError("The values of each item are only there while both builds are in the cache.")
    sides = []
    for inst in (have[a], have[b]):
        con = catalog.connect(inst)
        try:
            r = con.execute("SELECT record_path FROM assets WHERE record = ?", (record,)).fetchone()
        finally:
            con.close()
        sides.append(dict(_leaves(loadout._read(inst, r[0]) or {})) if r else {})
    words = [shipfacts.texts(have[k]) for k in (a, b)]

    def show(v, side: int) -> str:
        if isinstance(v, str) and v.startswith("@"):
            return words[side].get(v[1:].lower(), v)
        return v.rsplit("/", 1)[-1] if isinstance(v, str) and v.startswith("file://") else "" if v is None else _num(v) \
            if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    out = []
    for path in dict.fromkeys((*sides[0], *sides[1])):
        old, new = sides[0].get(path), sides[1].get(path)
        if old != new and not (isinstance(old, str) and isinstance(new, str) and old.lower() == new.lower()):
            named = [p for p in path if p not in ("_RecordValue_", "Components")]
            out.append({"where": " / ".join(named), "old": show(old, 0), "new": show(new, 1)})
            if len(out) >= limit:
                break
    return out
