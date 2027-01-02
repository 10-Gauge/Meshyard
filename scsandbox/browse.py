"""The list on the Browse page: what there is to look at, in groups a person would use.

The index holds every record and model file of a build. This turns it into a list worth
scrolling through: ships, ground vehicles, ship weapons and parts, hand weapons, armor,
clothing and props, each with its maker, and without the copies the game makes for its
missions and shops. The index stays as it is, so a build that is already indexed works.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import Counter
from pathlib import Path

from . import catalog, logos, paints, shipfacts
from .installs import Install

# id, title, what it holds: the index category, and where in the records it sits
GROUPS: list[tuple[str, str, str]] = [
    ("ships", "Ships", r"spaceships/"),
    ("ground", "Ground vehicles", r"groundvehicles/"),
    ("ship_weapons", "Ship weapons",
     r"scitem/(ships/(weapons(?!/parts)|turret|missile_racks|weapon_mounts|bombcompartments|utility(?!/engineering)|salvage)"
     r"|weapons/(turret_unmanned|weapon_mounted))"),
    ("ship_parts", "Ship parts", r"scitem/(ships/(?!paints|controller|armor|objectcontainers|cargogrid)|vehicles/)"),
    ("hand_weapons", "Hand weapons", r"scitem/weapons/"),
    ("armor", "Armor", r"scitem/characters/human/(armor|starwear)"),
    ("clothing", "Clothing", r"scitem/characters/human/clothing"),
    ("creatures", "People and creatures", r"(characters/|scitem/(characters/|fauna))"),
    ("props", "Props and furniture",
     r"(props/|scitem/(carryables|usables|human|flair|prop|shopdisplays|consumables|cargo(/|$)|harvestables|storage|lootables"
     r"|controlpanels|environments|doors|fps_devices|gameplayinteractables))"),
]
_GROUP = [(gid, re.compile(rx)) for gid, _, rx in GROUPS]
OTHER = "other"
TITLES = {gid: title for gid, title, _ in GROUPS} | {OTHER: "Everything else"}
_SPLIT = re.compile(r"\s+")
# names that were never meant to be read: templates, test objects, collision helpers
_UNFINISHED = re.compile(r"(?i)(^|_|\b)(template|placeholder|test|temp|dummy|master|debug)(_|\b|$)")


def group_of(category: str, subcategory: str) -> str:
    """The group an indexed entity belongs to; "" for what has nothing to look at on its
    own (ship paints, flight controllers, cargo volumes)."""
    where = f"{category}/{subcategory}".lower()
    for gid, rx in _GROUP:
        if rx.match(where):
            return gid
    return "" if where.startswith("scitem/ships/") else OTHER


class Makers:
    """Who made something: by the code its record name starts with, or for a vehicle by the
    first word of its name, which the code doesn't always agree with (a ship sold by one
    maker and filed under another)."""

    def __init__(self, words: dict[str, str]):
        self.by_code: dict[str, str] = dict(logos.NAMES)
        for key, name in words.items():
            code = key[len("manufacturer_name"):].upper()
            if key.startswith("manufacturer_name") and 3 <= len(code) <= 4 and catalog._usable(name) \
                    and not name.startswith("PH ") and not name.isdigit():
                self.by_code[code] = name
        self.by_word: dict[str, str] = {}
        for code, name in self.by_code.items():
            self.by_word.setdefault(name.split(" ", 1)[0].lower(), code)

    def of(self, record: str, name: str, vehicle: bool) -> tuple[str, str]:
        """(code, name), both "" when the records don't say."""
        code = record.split("_", 1)[0].upper() if "_" in record else ""
        if vehicle and (said := self.by_word.get(name.split(" ", 1)[0].lower())):
            code = said
        return (code, self.by_code[code]) if code in self.by_code else ("", "")


def _short(name: str, maker: str, code: str) -> str:
    """A ship's name without its maker: "Gladius" from "Aegis Gladius"."""
    first, _, rest = name.partition(" ")
    initials = "".join(w[0] for w in maker.split())
    if rest and first.lower().replace(".", "") in (code.lower(), maker.split(" ", 1)[0].lower(), initials.lower()):
        return rest
    return name


class Shelf:
    """Everything in one build's list, kept in memory: about 27,000 entries, filtered in
    a few milliseconds."""

    def __init__(self, install: Install, con: sqlite3.Connection):
        self.install = install
        makers = Makers(shipfacts.texts(install))
        hide = catalog.vehicle_copies(con)
        self.items: list[dict] = []
        same: dict[tuple, list[dict]] = {}
        for r in con.execute("SELECT id, record, name, category, subcategory, record_path, geometry FROM assets "
                             "WHERE kind = 'entity'"):
            group = group_of(r[3], r[4])
            vehicle = r[3] in catalog.VEHICLES
            if not group or (not vehicle and r[6] in ("", "[]")):    # nothing to show
                continue
            name = _SPLIT.sub(" ", r[2].replace("\\n", " ")).strip()
            code, maker = makers.of(r[1], name, vehicle)
            it = {"id": r[0], "record": r[1], "name": name, "short": _short(name, maker, code) if maker else name,
                  "group": group, "maker": maker, "code": code, "tag": "", "path": r[5],
                  "category": r[3], "hidden": r[0] in hide or bool(_UNFINISHED.search(r[1]))}
            it["_find"] = f"{name} {r[1]} {maker}".lower()
            self.items.append(it)
            if not it["hidden"]:
                same.setdefault((group, name.lower()), []).append(it)
        for rows in same.values():
            if len(rows) < 2:
                continue
            rows.sort(key=lambda x: (len(x["record"]), x["record"]))
            base = rows[0]["record"].lower().split("_")
            for it in rows[1:]:
                if it["category"] in catalog.VEHICLES:   # an edition of the ship: say which
                    more = [w for w in it["record"].split("_") if w.lower() not in base]
                    it["tag"] = " ".join(more)
                else:
                    it["hidden"] = True                   # the same item again, for a shop or a shelf
        self.items.sort(key=lambda x: (x["short"].lower(), x["tag"].lower(), x["record"].lower()))
        self.by_id = {it["id"]: it for it in self.items}
        self.by_record = {it["record"].lower(): it for it in self.items}
        self._facts: dict[str, dict] | None = None
        self._lock = threading.Lock()

    # --- what the ships can do ---
    def facts(self) -> dict[str, dict]:
        """{record: facts} of every vehicle in the list. Worked out once per build (it
        reads a few thousand records) and kept in a file beside the index."""
        with self._lock:
            if self._facts is None:
                f = catalog.build_dir(self.install) / f"facts_v{shipfacts.VERSION}.json"
                try:
                    self._facts = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self._facts = shipfacts.facts_of(self.install, [
                        {"record": it["record"], "record_path": it["path"]} for it in self.items
                        if it["category"] in catalog.VEHICLES and not it["hidden"]])
                    try:
                        f.write_text(json.dumps(self._facts), encoding="utf-8")
                    except OSError:
                        pass
            return self._facts

    def facts_now(self) -> dict[str, dict]:
        """The facts when they are there already, {} while they are being worked out."""
        return self._facts or {}

    # --- asking ---
    def groups(self, everything: bool = False) -> list[dict]:
        n = Counter(it["group"] for it in self.items if everything or not it["hidden"])
        return [{"id": gid, "title": title, "n": n[gid]} for gid, title in TITLES.items() if n[gid]]

    def query(self, q: str = "", group: str = "", maker: str = "", role: str = "", crew: str = "", size: str = "",
              records: list[str] | None = None, everything: bool = False, sort: str = "",
              offset: int = 0, limit: int = 100) -> dict:
        """One page of the list, plus what it can be narrowed by. records: only these, in
        this order (favorites, recently viewed)."""
        facts = self.facts_now()
        if records is not None:
            rows = [it for r in records if (it := self.by_record.get(r.lower()))]
        else:
            rows = self.items if everything else [it for it in self.items if not it["hidden"]]
        terms = q.lower().split()
        if terms:
            rows = [it for it in rows if all(t in it["_find"] for t in terms)]
        counts = Counter(it["group"] for it in rows)
        if group:
            rows = [it for it in rows if it["group"] == group]
        makers = Counter(it["maker"] for it in rows if it["maker"])
        roles = Counter(f["role"] for it in rows if (f := facts.get(it["record"])) and f.get("role"))
        if maker:
            rows = [it for it in rows if it["maker"] == maker]
        if role:
            rows = [it for it in rows if facts.get(it["record"], {}).get("role") == role]
        if crew:
            lo, _, hi = crew.partition("-")
            rows = [it for it in rows if int(lo or 0) <= (facts.get(it["record"], {}).get("crew") or 0) <= int(hi or 9999)]
        if size:
            lo, _, hi = size.partition("-")
            rows = [it for it in rows if float(lo or 0) <= (facts.get(it["record"], {}).get("size") or [0, 0, 0])[1] < float(hi or 1e9)]
        if terms and records is None:      # what starts with the words first, ships before their parts
            order = {gid: i for i, gid in enumerate(TITLES)}
            rows = sorted(rows, key=lambda it: (not it["short"].lower().startswith(terms[0])
                                                and not it["name"].lower().startswith(terms[0]), order[it["group"]]))
        elif sort in ("length", "speed", "crew"):
            value = {"length": lambda f: (f.get("size") or [0, 0, 0])[1], "crew": lambda f: f.get("crew") or 0,
                     "speed": lambda f: (f.get("speed") or {}).get("top") or 0}[sort]
            rows = sorted(rows, key=lambda it: -value(facts.get(it["record"], {})))
        elif sort == "maker":
            rows = sorted(rows, key=lambda it: (not it["maker"], it["maker"].lower()))
        page = [self.public(it) for it in rows[offset:offset + limit]]
        return {"total": len(rows), "items": page, "counts": dict(counts),
                "makers": sorted(makers), "roles": sorted(roles)}

    def public(self, it: dict) -> dict:
        f = self.facts_now().get(it["record"], {})
        return {k: it[k] for k in ("id", "record", "name", "short", "tag", "group", "maker", "code", "category")} | {
            "role": f.get("role") or "", "crew": f.get("crew"), "size": f.get("size")}


def swatches(install: Install, asset: dict) -> dict[str, list[str]]:
    """{paint id: its three colors as #rrggbb}, for paints nobody has looked at yet."""
    record = paints._record_json(install, asset)
    if record is None:
        return {}
    default, listed = paints._palettes_in(record)
    found = {tag: pal for tag, (_, pal) in paints._swaps_in(record).items() if pal} | listed
    if default:
        found[paints.DEFAULT] = default
    out = {}
    for tag, rel in found.items():
        if p := paints.palette(install, rel):
            out[tag] = ["#" + "".join(f"{min(max(int(c), 0), 255):02x}" for c in rgb) for rgb in p["tint"]]
    return out
