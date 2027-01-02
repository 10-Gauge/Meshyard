"""Print a model in pieces that pin back together, each piece keeping its paint.

Two kinds of pieces:

- Items: turrets, guns, missile racks, landing gear and large engines come off the hull and print on
  their own, lying the way that needs the least support, so no thin barrel hangs on a
  tall support. Where an item leaves the hull is found on the voxel grid: the flat plane
  that frees the most of the item, lets it lift straight off, and leaves room for a pin.
- Hull pieces: a hull too big for the printer is cut by flat planes into as few pieces as
  fit the build volume in the chosen print direction, as even as possible, with cuts
  across the width mirrored about the centerline. Each piece stands on its flat cut when
  that prints better than the way up the hull has there.

Pieces join with loose pins in matching holes, so both faces stay flat: printed pins
where there is room, and holes for a bit of 1.75 mm filament where there isn't.

The finished, painted model is cut as a mesh (not voxels), and every triangle keeps its
color through the cut, so nothing has to be split or repainted in the slicer.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np
import trimesh

from . import cutfaces, finemesh, parallel

MODES = ("one", "turrets", "guns", "kit")
# item kinds each mode takes off by itself
MODE_KINDS = {"one": (), "turrets": ("turret",), "guns": ("turret", "gun"),
              "kit": ("turret", "gun", "rack", "gear", "tool")}
KIND_LABELS = {"turret": "Turret", "gun": "Gun", "pdc": "PDC", "rack": "Missile rack", "tool": "Tool", "gear": "Landing gear",
               "engine": "Engine"}
POSES = ("flat", "nose_up", "nose_down", "nose_up_45", "nose_down_45")

# What hangs on a mount point, by the names the game gives the mount and the item on it.
_NOT_ITEMS = re.compile(r"(?i)seat|dashboard|access|controller|locker|console|display|screen|camera|light|regen"
                        r"|gunrack|weapon_?rack|door|ladder|sensor|scanner|radar|cover|backing|decal|btn|button|ammo|storage|anchor")
_KINDS = [("pdc", re.compile(r"(?i)(^|_)pdc(_|$)|point_?defen[cs]e")),
          ("tool", re.compile(r"(?i)tractor|salvage|(^|_)mining|tool_?arm")),
          ("gun", re.compile(r"(?i)^(mount_gimbal|anvl_fixed_mount)")),
          ("turret", re.compile(r"(?i)turret")),
          ("rack", re.compile(r"(?i)missile|^mrck_|torpedo|bomb_?(rack|bay)|rocket_?pod")),
          ("gear", re.compile(r"(?i)landing_?gear")),
          ("gun", re.compile(r"(?i)hardpoint_(weapon|gun)|weapon_?(mount|gun)|mount_gimbal|gimbal_mount|(^|_)cannon"))]
# an engine with its housing: what the game calls a thruster is often only the nozzle in it
_ENGINE = re.compile(r"(?i)engine(?!er)|thruster|nacelle")
ENGINE_LONG, ENGINE_WIDE = 0.15, 0.04      # the least length and width of one that comes off, in ship's lengths
# pieces of a gun that some exports hang on the ship instead of on the gun
_GUN_PART = re.compile(r"(?i)barrel|firing_?mech|power_?array|ventilation|_(bar|mec|pow|ven)(_|$)")
_MOUNT = re.compile(r"(?i)^(hardpoint|helper|port|itemport|turret|hp)_")
# the joint a turret turns on ("turret_yaw", "yaw_point"); a gun's gimbal on it has its own
_YAW = re.compile(r"(?i)yaw")
_GIMBAL = re.compile(r"(?i)gimbal")
TURNING = ("turret", "pdc", "tool")

FILAMENT_R = 0.875                 # a piece of 1.75 mm filament as a pin
PIN_RADII = (4.0, 3.0, 2.5, 2.0, 1.5)   # printed pins, largest that fits wins
PIN_GAP = 0.15                     # a printed pin's hole is this much bigger than that, each side
FILAMENT_GAP = 0.3                 # and the hole for a bit of filament about this much
PIN_WALL = 0.85                    # least material around the hole of a printed pin
RIDGE_CUT = 0.15                   # a hole's roof is cut off this far under its ridge (see Pin.hole)
CONE_TIP = 0.2                     # radius left at the pointed end of a hole
STANDS, UPRIGHT = 0.77, 0.985      # how far (cosine) a hole may lean and still get a pointed end, or one on its middle
END_PLAY = 0.4                     # how far a pin stays away from the end of its hole
HOLE_SKIN, SHORT_HOLE = 0.5, 1.6     # what is left over the end of a pin's hole, unless it gets shorter than that
PINS_APART = 5.0                   # two thin ones any closer than this hardly keep an engine from turning
PIN_POINT = 0.5                    # how much of its radius a printed pin loses toward its ends
PEG_RADII = (1.2, 1.0, 0.8, 0.6)     # the peg a small gun gets of its own, instead of a pin
THIN_PEG = 0.5                       # and the one it gets where a thicker one would only go in a millimeter
PEG_OVER = 0.25                    # how much thicker than its neck that peg may be, each side
PEG_ROOT = 1.2                     # how far that peg goes into the gun, so the two are one
PEG_DEEP = 5.0                     # and how deep its hole in the hull is at most
THIN_NECK = 0.45                   # half the least width of a neck that is thickened to hold a pin
JOINT_GAP = 0.2                    # play between an item and the hull around it
CREVICE_MM = 1.5                   # the hull doesn't reach into gaps in an item under twice this
SHALLOW_MM = 3.0                   # a recess under an item is a hole when it's deeper than this
SHEET_MM = 1.2                     # what is left of an item under the cut is thicker than this
GAP_MM = 4.0                       # how wide the space between an item and the hull gets, looking for its neck
MIN_ITEM_MM = 6.0                  # items smaller than this stay on the hull
MOST_COST = 0.8                    # a cut as bad as this (see _rate_cuts) isn't a neck: the item is part of the hull
FAIR_COST = 0.4                    # and racks and gear, which print well enough in place, need a better one
BED_MARGIN = 5.0                   # free rim around the plate (brim, skirt)
MAX_PIECES = 60
PAIRED = ("rack", "gear", "engine")      # come off on both sides of the ship or on neither


# --- finding the items --------------------------------------------------------

def item_kind(mount: str, item: str) -> str:
    """What kind of removable item sits on a mount point ('' for none), from its names."""
    if _NOT_ITEMS.search(mount) or _NOT_ITEMS.search(item):
        return ""
    for kind, pat in _KINDS:
        if pat.search(mount) or pat.search(item):
            return kind
    return ""


def game_kind(type_: str, subtype: str, item: str) -> str:
    """The same from the game's own item type, which beats guessing from names. A gimbal is
    a turret to the game, but what it carries is a single gun."""
    t, s = type_.lower(), subtype.lower()
    if s == "pdcturret" or (t.startswith("turret") and re.search(r"(?i)(^|_)pdc(_|$)", item)):
        return "pdc"
    if t == "utilityturret" or t == "toolarm" or (t.startswith("turret") and s == "utility"):
        return "tool"
    if t in ("turret", "turretbase"):
        # so are fixed twin mounts and guns the game files as turrets
        single = re.search(r"(?i)gimbal|fixed_?mount", item) or (
            t == "turret" and s in ("gunturret", "nosemounted") and not re.search(r"(?i)turret", item))
        return "gun" if single else "turret"
    return {"weapongun": "gun", "weaponmount": "gun", "missilelauncher": "rack", "bomblauncher": "rack",
            "groundvehiclemissilelauncher": "rack"}.get(t, "")


def _known_kind(kinds: dict | None, mount: str, item: str) -> str | None:
    """What the ship's records say hangs there (see loadout.mount_kinds); None if they don't."""
    if not kinds:
        return None
    found = kinds.get(mount.lower()) or kinds.get(re.sub(r"_\d+$", "", mount.lower()))
    if not found:
        return None
    item = item.lower()
    names = [n for n in found if item.startswith(n) or n.startswith(item)]
    if names:
        return found[max(names, key=len)]
    # the model can call the item by its geometry's name: only certain when they all agree
    return next(iter(found.values())) if len(set(found.values())) == 1 else None


def tag_items(scene, parts, kinds: dict | None = None) -> None:
    """Mark each part that belongs to a removable item with its item: the outermost mount
    point above it that carries one (a turret with its guns is one item). kinds: what the
    ship's records say is on each mount; without them the names decide."""
    parents = scene.graph.transforms.parents
    children: dict[str, list] = {}
    for child, parent in parents.items():
        children.setdefault(parent, []).append(child)
    known: dict[str, tuple | None] = {}

    def item_at(node: str):
        if node not in known:
            found = None
            if _MOUNT.search(node):
                for child in children.get(node, []):
                    kind = _known_kind(kinds, node, child)
                    if kind is None:
                        kind = item_kind(node, child)
                    if kind:
                        rot = np.asarray(scene.graph[node][0], float)[:3, :3]
                        n = np.linalg.norm(rot, axis=0)
                        found = (node, _label(kind, node), kind, rot / np.where(n > 0, n, 1))
                        break
            known[node] = found
        return known[node]

    for name, m in parts:
        node, best = name, None
        while node in parents:
            node = parents[node]
            best = item_at(node) or best
        if best:
            m.metadata["item"] = best
    _adopt_loose(parts, parents)
    _find_engines(scene, parts)
    for item in items_of(parts).values():
        if item["kind"] in TURNING:
            _find_turning(item, scene.graph, children)


def _find_engines(scene, parts) -> None:
    """Mark the parts of each large engine that stands out on one side of the ship, with its
    housing and the arm that holds it: the outermost node with an engine's name that doesn't
    reach across the middle. What a wing carries comes off without the wing."""
    parents = scene.graph.transforms.parents
    size = float(np.max(np.max([m.bounds[1] for _, m in parts], axis=0) - np.min([m.bounds[0] for _, m in parts], axis=0)))
    above, boxes = [], {}
    for name, m in parts:
        nodes, node = [], name
        while node is not None:
            if _ENGINE.search(node) and not _NOT_ITEMS.search(node):
                nodes.append(node)
                lo, hi = boxes.get(node, m.bounds)
                boxes[node] = np.minimum(lo, m.bounds[0]), np.maximum(hi, m.bounds[1])
            node = parents.get(node)
        above.append(nodes)

    def large(node: str) -> bool:
        lo, hi = boxes[node]
        ext = np.sort(hi - lo)
        return (lo[0] > 0 or hi[0] < 0) and ext[2] >= ENGINE_LONG * size and ext[1] >= ENGINE_WIDE * size
    for (_, m), nodes in zip(parts, above):
        node = next((n for n in reversed(nodes) if large(n)), None)
        if node:
            rot = np.asarray(scene.graph[node][0], float)[:3, :3]
            n = np.linalg.norm(rot, axis=0)
            m.metadata["engine"] = (node, _label("engine", node), "engine", rot / np.where(n > 0, n, 1))


def take_engines(parts, opts) -> None:
    """Make the engines that come off items like the others. What sits on one goes along with
    it, unless that comes off as well: a gun can then be taken off the engine."""
    own = {i["id"] for i in items_of(parts).values() if i["kind"] != "engine" and choice(i, opts) != "keep"}
    for item in items_of(parts, "engine").values():
        way = choice(item, opts)
        if way != "keep":
            for _, m in item["parts"]:
                if way == "separate" and m.metadata.get("item", [None])[0] in own:
                    continue
                m.metadata["item"] = m.metadata["engine"]
                m.metadata.pop("joint", None)


def _find_turning(item: dict, graph, children: dict) -> None:
    """Mark the parts of a turret that turn with it, and where it turns: the outermost joint
    the game named for it that carries most of the turret. Its z axis is the one it turns about."""
    def below(node: str) -> set:
        out, todo = set(), [node]
        while todo:
            n = todo.pop()
            out.add(n)
            todo += children.get(n, [])
        return out
    everything, todo = below(item["id"]), [item["id"]]
    while todo:
        found = [c for n in todo for c in children.get(n, [])]
        for node in found:
            if not _YAW.search(node):
                continue
            still = everything - below(node)
            turns = [m for name, m in item["parts"] if name not in still]
            if 2 * len(turns) >= len(item["parts"]):
                for m in turns:
                    m.metadata["joint"] = np.asarray(graph[node][0], float)
                return
        todo = [c for c in found if not _GIMBAL.search(c)]


def move_joints(parts, matrix: np.ndarray) -> None:
    """Keep the turning points with the parts when the model is turned and sized."""
    for _, m in parts:
        if "joint" in m.metadata:
            m.metadata["joint"] = matrix @ m.metadata["joint"]


def _adopt_loose(parts, parents) -> None:
    """Some exports hang a gun's barrel and firing mechanism on the ship itself instead of
    on the gun. Give them to the gun or turret they sit on, or the barrel would stay behind."""
    boxes: dict[str, list] = {}
    loose: dict[str, list] = {}
    for name, m in parts:
        it = m.metadata.get("item")
        if it:
            if it[2] in ("gun", "turret"):
                boxes.setdefault(it[0], [it, []])[1].append(m.bounds)
            continue
        node, group = name, None
        while node in parents:
            if _GUN_PART.search(node):
                group = node
            node = parents[node]
        if group:
            loose.setdefault(group, []).append(m)
    for meshes in loose.values():
        lo, hi = np.min([m.bounds[0] for m in meshes], axis=0), np.max([m.bounds[1] for m in meshes], axis=0)
        best = None
        for it, b in boxes.values():
            a, c = np.min([x[0] for x in b], axis=0), np.max([x[1] for x in b], axis=0)
            size = float(np.linalg.norm(c - a))
            gap = float(np.linalg.norm(np.maximum(0, np.maximum(a - hi, lo - c))))
            if gap <= 0.1 * size and float(np.linalg.norm(hi - lo)) < 2 * size:
                d = float(np.linalg.norm((a + c - lo - hi) / 2))
                if best is None or (gap, d) < best[:2]:
                    best = (gap, d, it)
        if best:
            for m in meshes:
                m.metadata["item"] = best[2]


def _label(kind: str, mount: str) -> str:
    """'hardpoint_turret_top_left' -> 'Turret top left'."""
    words = [w for w in re.split(r"[_\s]+", re.sub(r"(?<=[a-z])(?=[A-Z])", "_", mount)) if w]
    drop = {"hardpoint", "helper", "itemport", "port", "hp", "class", "weapon", "gun", "turret", "missile", "missilerack",
            "rack", "landing", "gear", "landinggear", "scitem", "mount", "geo", "anim", "dbr", "engine", "engines", "thruster", "thrusters"}
    rest = " ".join(w.lower() for w in words if w.lower() not in drop and not re.fullmatch(r"\d+[a-z]?|[a-z]\d*", w.lower()))
    if kind == "engine":
        words = [{"l": "left", "r": "right"}.get(w.lower(), w) for w in words if w.lower() != "base"]
        rest = " ".join(w.lower() for w in words if w.lower() not in drop and not re.fullmatch(r"\d+[a-z]?|[a-z]\d*", w.lower()))
    num = next((w for w in reversed(words) if w.isdigit()), "")
    return " ".join(x for x in (KIND_LABELS[kind], rest, num) if x)


def items_of(parts, tag: str = "item") -> dict[str, dict]:
    """The removable items among the parts: id -> {id, label, kind, axes, parts}. tag: "engine"
    for the engines, which count as items once take_engines says so."""
    out: dict[str, dict] = {}
    for name, m in parts:
        it = m.metadata.get(tag)
        if it:
            d = out.setdefault(it[0], {"id": it[0], "label": it[1], "kind": it[2], "axes": it[3], "parts": []})
            d["parts"].append((name, m))
    seen: dict[str, int] = {}
    for d in out.values():        # same words on two mounts: number them
        seen[d["label"]] = seen.get(d["label"], 0) + 1
        if seen[d["label"]] > 1:
            d["label"] += f" {seen[d['label']]}"
    return out


def list_items(parts) -> list[dict]:
    """The removable items for the pages that let people pick: turrets and guns first."""
    out = []
    for d in [*items_of(parts).values(), *items_of(parts, "engine").values()]:
        lo = np.min([m.bounds[0] for _, m in d["parts"]], axis=0)
        hi = np.max([m.bounds[1] for _, m in d["parts"]], axis=0)
        out.append({"id": d["id"], "label": d["label"], "kind": d["kind"], "length_mm": round(float(np.max(hi - lo)), 1)})
    order = list(KIND_LABELS)
    return sorted(out, key=lambda i: (order.index(i["kind"]), i["label"]))


def wanted(opts) -> bool:
    """Whether these print options ask for pieces at all."""
    return opts.pieces != "one" or opts.engines or opts.fit_printer or any(v in ("separate", "remove") for v in opts.item_choices.values())


def choice(item: dict, opts) -> str:
    """separate | keep | remove, from the person's pick or the mode."""
    c = opts.item_choices.get(item["id"], "auto")
    if c in ("separate", "keep", "remove"):
        return c
    if item["kind"] == "engine":
        return "separate" if opts.engines else "keep"
    return "separate" if item["kind"] in MODE_KINDS[opts.pieces] else "keep"


# --- directions ---------------------------------------------------------------

def _rot(deg: float, axis) -> np.ndarray:
    return trimesh.transformations.rotation_matrix(math.radians(deg), axis)[:3, :3]


def ship_axes(opts) -> np.ndarray:
    """Columns: the ship's nose, left side and top in the print's display position (which
    may be inclined and tilted for the stand)."""
    r = _rot(opts.roll_deg, [1, 0, 0]) if opts.roll_deg else np.eye(3)
    return (_rot(-opts.tilt_deg, [0, 1, 0]) if opts.tilt_deg else np.eye(3)) @ r


def pose_rotation(pose: str) -> np.ndarray:
    """Turns a ship lying level (nose +x, top +z) into the way it prints."""
    return _rot({"flat": 0, "nose_up": -90, "nose_down": 90, "nose_up_45": -45, "nose_down_45": 45}[pose], [0, 1, 0])


# --- pins ---------------------------------------------------------------------

def pin_play(opts) -> float:
    """How much wider than its pin a hole is, each side, for a pin that goes in by hand once
    both are printed. Upright round holes come out 0.1 to 0.2 mm tighter than drawn whatever
    the nozzle (Bambu's filament profiles list how much), and a pin prints lying down, so its
    layers stick out at their edges: more so the thicker they are, with a wide nozzle."""
    return 0.15 if opts.material == "resin" else max(0.3, 0.24 + 0.15 * opts.nozzle_mm)


def pin_wall(opts) -> float:
    """The least material between a pin hole and the outside: a wide nozzle leaves thin walls out."""
    return max(0.5, 1.25 * opts.nozzle_mm)


@dataclass
class Pin:
    at: np.ndarray       # on the joint's plane
    axis: np.ndarray     # unit, across the joint
    r: float             # its size; how much thinner a printed one is depends on the play
    up: float            # hole depth along +axis
    down: float          # and along -axis
    boss: bool = False   # the neck is too thin for it and gets thicker around it
    ridges: tuple = (None, None)    # up, down: where the roof of the hole points if it prints lying down
    cones: tuple = (0.0, 0.0)       # up, down: how much of the depth is its pointed end
    lean: np.ndarray | None = None  # what's up when the hull prints, if its hole leans there
    peg: bool = False    # part of the item, that goes into a hole in the hull: up is how far it's in the item

    @property
    def printed(self) -> bool:
        return not self.peg and self.r > FILAMENT_R + 1e-6

    def bore(self, play: float) -> float:
        """The hole's radius."""
        return self.r + (PIN_GAP if self.printed else play)

    def thick(self, play: float) -> float:
        """The pin's own radius."""
        return self.bore(play) - play

    def length(self, play: float) -> float:
        R, thick = self.bore(play), self.thick(play)
        tip = thick * (1 - PIN_POINT if self.printed or self.peg else 1)
        room = 0.0
        for depth, cone, lean in list(zip((self.up, self.down), self.cones, (None, self.lean)))[1 if self.peg else 0:]:
            cos = 1.0 if lean is None else abs(self.axis @ lean)
            under = max(_under_tip(tip, R, cos), _under_tip(thick, R, cos) - thick + tip)
            room += min(depth, depth - cone + R - under) - END_PLAY
        if self.peg:            # what sticks out of the item
            return max(0.5, room)
        return math.floor(2 * room + 1e-6) / 2           # few lengths, so there are few to mix up

    def hole(self, play: float, up: bool = True, down: bool = True):
        """The hole on either side of the joint. The slicer would fill a plain one with support,
        and the pin wouldn't go in: so the roof of one that prints lying down is a ridge, and
        the end of one that stands upright a cone."""
        out = [_bore(self.at, way * self.axis, self.bore(play), depth, ridge, cone, lean, 0.3 if self.printed or self.peg else 0.0)
               for way, depth, ridge, cone, lean, on in zip((1, -1), (self.up, self.down), self.ridges, self.cones,
                                                            (None, self.lean), (up, down)) if on]
        return out[0] + out[1] if len(out) == 2 else out[0]


def _peg(pin: Pin, play: float):
    """The peg of an item as a solid, pointed at its end, from where it's one with the item."""
    from manifold3d import Manifold
    far, tip = pin.length(play), PIN_POINT * pin.r
    rod = Manifold.cylinder(pin.up + far - tip, pin.r, pin.r, 48) \
        + Manifold.cylinder(tip, pin.r, pin.r - tip, 48).translate((0, 0, pin.up + far - tip))
    return rod.translate((0, 0, -pin.up)).transform(np.hstack([_frame(-pin.axis), np.asarray(pin.at, float)[:, None]]))


def _frame(axis: np.ndarray) -> np.ndarray:
    """Rotation whose columns are two directions in the plane and the axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.eye(3)[int(np.argmin(np.abs(a)))]
    u = u - a * (u @ a)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(a, u), a], axis=1)


def _ridge_reach(R: float) -> float:
    """How far the ridge over a hole of radius R is from its middle, with 45 degree slopes."""
    return R * math.sqrt(2) - RIDGE_CUT


def _under_tip(r: float, R: float, cos: float) -> float:
    """How far under the tip of its pointed end a hole of radius R has room for a ring of radius
    r. The end is a cone with 45 degree sides that stands upright in the print. When the hole
    itself leans (cos: of that angle), the tip is off its middle, where the end is shortest."""
    sin2, cos2 = 2 * cos * math.sqrt(max(0.0, 1 - cos * cos)), 2 * cos * cos - 1
    ang = np.arange(24) * math.pi / 12
    a, b = r * np.cos(ang) - R * sin2, r * np.sin(ang)
    return float(((a * sin2 + np.sqrt(a * a + cos2 * b * b)) / cos2).max())


def _bore(at, axis, R: float, depth: float, ridge, cone: float, lean, mouth: float):
    """A hole from the joint's plane along the axis, a little wider at its mouth, where the
    first layer on the plate would narrow it."""
    from manifold3d import Manifold
    at = np.asarray(at, float)
    F = _frame(axis) if ridge is None else np.stack([ridge, np.cross(axis, ridge), axis], axis=1)
    ang = np.arange(48) * math.pi / 24
    ring = R * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    if ridge is not None:       # one below as well, for a piece that prints the other way up
        ring = np.vstack([ring, [(x, y) for x in (_ridge_reach(R), -_ridge_reach(R)) for y in (RIDGE_CUT, -RIDGE_CUT)]])
    out = Manifold.hull_points(np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (-0.5, depth)]))
    if mouth > 0:
        out = out + Manifold.cylinder(mouth + 0.02, R + mouth + 0.02, R, 48).translate((0, 0, -0.02))
    out = out.transform(np.hstack([F, at[:, None]]))
    if cone > 0:                # see _under_tip
        up = axis if lean is None else lean * np.sign(lean @ axis)
        cos, high = up @ axis, 3 * (depth + R)
        tip = at + axis * (depth + R - cone) + 2 * R * cos * (up - axis * cos)
        out = out ^ Manifold.cylinder(high, high, 0, 96).transform(np.hstack([_frame(up), (tip - up * high)[:, None]]))
    return out


def make_pin(r: float, length: float) -> trimesh.Trimesh:
    """A printed pin, lying down: a rod with pointed ends. It is flat underneath, so it stays
    put on the plate and lets glue out, and on top, where its layers would stick out most."""
    n = 40
    ang = np.arange(n) * 2 * math.pi / n
    ch = PIN_POINT * r
    pts = []
    for x, rr in ((0, r - ch), (ch, r), (length - ch, r), (length, r - ch)):
        ring = np.stack([np.full(n, x), rr * np.cos(ang), np.clip(rr * np.sin(ang), -0.8 * r, 0.8 * r)], axis=1)
        pts.append(ring)
    m = trimesh.convex.convex_hull(np.vstack(pts))
    m.apply_translation([-length / 2, 0, 0.8 * r])
    return m


def _ridge(axis: np.ndarray, up: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Where the roof of a hole along this axis points: up in the print when it lies there.
    One that stands gets its ridge along the ship, for a hull that is turned nose up later."""
    for way in (up, axes[:, 0], axes[:, 2]):
        flat = way - axis * (way @ axis)
        if np.linalg.norm(flat) > 0.72:
            return flat / np.linalg.norm(flat)
    return _frame(axis)[:, 0]


def _ridge_fits(room: np.ndarray, R: float, wall: float, way: np.ndarray, step: float) -> np.ndarray:
    """Where a hole's roof fits as well. room: how far each spot in the joint's plane is from
    the edge of what's solid; way: where the ridge points in that plane."""
    ok = np.ones(room.shape, bool)
    far = _ridge_reach(R)
    for q in (0.4 * far, 0.75 * far, far):
        need = max(0.0, R - q / math.sqrt(2)) + wall
        for d in (way, -way):
            i, j = (int(round(v)) for v in q * d / step)
            there = np.zeros(room.shape, bool)
            a, b = room.shape
            if abs(i) < a and abs(j) < b:
                there[max(0, -i):a - max(0, i), max(0, -j):b - max(0, j)] = \
                    room[max(0, i):a - max(0, -i), max(0, j):b - max(0, -j)] >= need
            ok &= there
    return ok


# --- where an item comes off ----------------------------------------------------

@dataclass
class Joint:
    item: dict
    axis: np.ndarray            # the way the item lifts off the hull
    offset: float               # plane: axis . x = offset
    pin: Pin | None
    box: tuple                  # grid slices of the item's surroundings
    mask: np.ndarray            # the item's voxels above the plane, in that box
    gap: np.ndarray             # filler around it that is open space on the real thing
    left: np.ndarray            # voxels of its own above the plane that stay on the hull
    down: np.ndarray            # the item's side that prints on the plate
    own: set                    # ids of the part meshes that come off
    turns: bool = False         # its pin sits where the item turns, so it can point another way
    cost: float = 0.0           # how far the cut is from a clean neck
    host: "Joint | None" = None  # the engine it sits on, when that comes off as well
    second: Pin | None = None   # keeps a large engine from turning on the first
    raised: np.ndarray | None = None    # panels of an engine that stick out past the plane, beside its seat

    @property
    def pins(self) -> list[Pin]:
        return [self.pin] + ([self.second] if self.second else [])


def points_on(parts, lo, hi, step: float) -> np.ndarray:
    """Points on the parts' surface inside a box, no more than a step apart."""
    found = []
    for _, m in parts:
        if (m.bounds[0] <= hi).all() and (m.bounds[1] >= lo).all():
            tri = np.asarray(m.triangles, float)
            found.append(tri[((tri.min(axis=1) <= hi) & (tri.max(axis=1) >= lo)).all(axis=1)])
    tri = np.vstack(found) if found else np.zeros((0, 3, 3))
    if not len(tri):
        return np.zeros((0, 3))
    # rows along each triangle's longest side, up to the corner across from it
    side = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
    first = np.argmax(side, axis=1)
    n = np.arange(len(tri))
    a, b, c = tri[n, first], tri[n, (first + 1) % 3], tri[n, (first + 2) % 3]
    long = side[n, first]
    tall = np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(long, 1e-9)
    rows = np.ceil(tall / step).astype(int) + 1
    of = np.repeat(n, rows)
    up = (np.arange(len(of)) - np.repeat(np.cumsum(rows) - rows, rows)) / np.maximum(rows[of] - 1, 1)
    start, end = a[of] + up[:, None] * (c - a)[of], b[of] + up[:, None] * (c - b)[of]
    many = np.ceil(long[of] * (1 - up) / step).astype(int) + 1
    row = np.repeat(np.arange(len(of)), many)
    along = (np.arange(len(row)) - np.repeat(np.cumsum(many) - many, many)) / np.maximum(many[row] - 1, 1)
    p = start[row] + along[:, None] * (end - start)[row]
    return p[((p >= lo) & (p <= hi)).all(axis=1)]


def _mark(points, origin, pitch: float, shape) -> np.ndarray:
    v = np.zeros(shape, bool)
    if len(points):
        i = np.floor((points - origin) / pitch).astype(int)
        i = i[((i >= 0) & (i < np.array(shape))).all(axis=1)]
        v[i[:, 0], i[:, 1], i[:, 2]] = True
    return v


def _closed(v: np.ndarray, n: int) -> np.ndarray:
    """A surface with its gaps of up to 2n cells closed, the way the whole model is filled."""
    from scipy import ndimage
    cross = ndimage.generate_binary_structure(3, 1)
    big = ndimage.binary_dilation(np.pad(v, n, mode="edge"), cross, iterations=n)
    return ndimage.binary_erosion(big, cross, iterations=n, border_value=1)[(slice(n, -n),) * 3] | v


def _sides(v: np.ndarray, past=None) -> np.ndarray:
    """On how many of its six sides each cell has something of v, however far off.
    past(axis, low): the same for what lies beyond the array's ends."""
    n = np.zeros(v.shape, np.int8)
    for ax in range(3):
        for low in (True, False):
            w = np.logical_or.accumulate(v if low else np.flip(v, ax), axis=ax)
            if past is not None:
                w = w | np.expand_dims(past(ax, low), ax)
            n += w if low else np.flip(w, ax)
    return n


@dataclass
class _Near:
    """The model around an item, on a grid that can be coarser than the print's."""
    origin: np.ndarray
    step: float
    solid: np.ndarray
    own: np.ndarray             # cells the item's surfaces run through
    mine: np.ndarray            # nearer to those than to the rest's surfaces, or enclosed by them
    within: np.ndarray          # the latter
    apart: np.ndarray           # mm between item and hull here
    outside: np.ndarray         # open air
    alone: np.ndarray           # what the hull is without the item
    walls: np.ndarray           # that and the item: solid, but not as filler between the two
    pit: np.ndarray             # where the hull is open to one side at most

    def heights(self, axis) -> np.ndarray:
        x, y, z = [self.origin[i] + (np.arange(self.solid.shape[i]) + 0.5) * self.step for i in range(3)]
        return axis[0] * x[:, None, None] + axis[1] * y[None, :, None] + axis[2] * z[None, None, :]

    def gap(self, allowed=True) -> np.ndarray:
        """The filler between item and hull that would be open air without the other."""
        from scipy import ndimage
        lab, n = ndimage.label((self.solid & ~self.walls & allowed) | self.outside)
        reached = np.zeros(n + 1, bool)
        reached[lab[self.outside]] = True
        reached[0] = False
        return reached[lab] & self.solid


def _look_around(g, mine, parts, box, q: int) -> _Near:
    from scipy import ndimage

    from .printprep import SEAL_MM
    step = g.pitch * q
    origin = g.origin + np.array([s.start for s in box]) * g.pitch
    solid = g.v[box][q // 2::q, q // 2::q, q // 2::q]
    top = origin + np.array(solid.shape) * step
    ids = {id(m) for _, m in mine}
    own = _mark(points_on(mine, origin, top, step * 0.25), origin, step, solid.shape)
    rest = _mark(points_on([(n, m) for n, m in parts if id(m) not in ids], origin, top, step * 0.25), origin, step, solid.shape)
    d_own, d_rest = [ndimage.distance_transform_edt(~v).astype(np.float32) * step if v.any()
                     else np.full(v.shape, 1e6, np.float32) for v in (own, rest)]
    # only the outside counts as air, not pockets sealed inside the hull
    lab, _ = ndimage.label(np.pad(~solid, 1, constant_values=True))
    outside = lab[1:-1, 1:-1, 1:-1] == lab[0, 0, 0]
    size = max(float(np.linalg.norm(np.max([m.bounds[1] for _, m in mine], axis=0) - np.min([m.bounds[0] for _, m in mine], axis=0))), step)

    def past(ax, low):
        cut = [slice(s.start + q // 2, s.stop, q) for s in box]
        cut[ax] = slice(0, box[ax].start) if low else slice(box[ax].stop, None)
        return g.v[tuple(cut)].any(axis=ax)
    n = max(1, int(round(SEAL_MM / step)))
    item, hull = _closed(own, n), _closed(rest, n)
    around, within = _sides(hull, past), _sides(item) >= 5
    nearer = d_own < d_rest
    alone, item = hull | (around == 6), item & nearer | within
    added = getattr(g, "added", None)
    if added is not None:       # what was thickened belongs to one of them, but not a strut from one to the other
        a = np.unpackbits(added[box[0], box[1]], axis=2, count=g.shape[2])[:, :, box[2]].astype(bool)
        lab, k = ndimage.label(a[q // 2::q, q // 2::q, q // 2::q], structure=np.ones((3, 3, 3)))
        if k:
            share = ndimage.mean(nearer, lab, np.arange(k + 1))
            alone |= (lab > 0) & (share < 0.2)[lab]
            item |= (lab > 0) & (share > 0.8)[lab]
    return _Near(origin, step, solid, own, (nearer & (d_own < 0.5 * size)) | within, within, d_own + d_rest, outside, alone,
                 alone | item, around >= 5)


class _View:
    """The space around an item turned so that an axis points up. look(v) gives a grid array
    as (across, across, height); lines are the positions along those three. With like and
    flip it shows the other side of the ship the way that view shows this one."""

    def __init__(self, near: _Near, axis, cells: np.ndarray | None, like: "_View | None" = None, flip: "_Mirror | None" = None):
        self.F = _frame(axis)
        if like is None:
            rim = max(6, int(math.ceil(3.5 / near.step)))
            at = (near.origin + (np.argwhere(cells) + 0.5) * near.step) @ self.F
            self.lines = [lo + np.arange(-rim, int(round((hi - lo) / near.step)) + rim + 1) * near.step
                          for lo, hi in zip(at.min(axis=0), at.max(axis=0))]
        else:
            self.lines = like.lines
        ways = self.F if flip is None else np.stack([flip.way(v) for v in self.F.T], axis=1)
        start = near.origin if flip is None else near.origin - 2 * flip.c * flip.n
        self._at = np.zeros([len(x) for x in self.lines], np.int32)
        self._in = np.ones(self._at.shape, bool)
        for d, size in enumerate(near.solid.shape):
            a, b, c = [x * ways[d, i] for i, x in enumerate(self.lines)]
            i = np.floor(((a[:, None, None] + b[None, :, None] - start[d]) + c[None, None, :]) / near.step + 1e-6).astype(np.int32)
            self._in &= (i >= 0) & (i < size)
            self._at = self._at * size + i
        self._at[~self._in] = 0

    def look(self, v: np.ndarray) -> np.ndarray:
        return v.ravel()[self._at] & self._in


def _rate_cuts(t, s, e, step: float) -> dict[str, np.ndarray]:
    """What a flat cut under each layer of an item does. t, s, e: the item's cells, all the
    solid ones and the item's visible ones, as (across, across, height). The neck is where the
    cut goes through little and frees the item: nothing of it stays behind, it touches
    nothing above the cut, and nothing is in its way out. All but the last two in shares of
    the item's visible surface."""
    from scipy import ndimage

    def count(v):
        return v.sum(axis=(0, 1)).astype(float)

    def up(a):                                              # everything from a layer up
        return a[::-1].cumsum()[::-1]
    h = s & ~t
    whole = max(1.0, float(e.sum()))
    side = count(t[1:] & h[:-1]) + count(t[:-1] & h[1:]) + count(t[:, 1:] & h[:, :-1]) + count(t[:, :-1] & h[:, 1:])
    under = np.r_[0, count(t[:, :, 1:] & h[:, :, :-1])]
    over = np.r_[count(t[:, :, :-1] & h[:, :, 1:]), 0]
    inside = t.copy()
    for ax in (0, 1):
        for a, b in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
            cut, by = [slice(None)] * 3, [slice(None)] * 3
            cut[ax], by[ax] = a, b
            inside[tuple(cut)] &= t[tuple(by)]
    w = 2 * int(round(2.0 / step)) + 1
    way = np.flip(np.logical_or.accumulate(np.flip(h, 2), axis=2), 2)
    shade = count(np.flip(np.logical_or.accumulate(np.flip(t, 2), axis=2), 2))
    return dict(lost=np.r_[0, np.cumsum(count(e))[:-1]] / whole,
                through=np.r_[0, count(t[:, :, 1:] & s[:, :, :-1])] / whole,
                touch=(up(side + over) + np.r_[up(under)[1:], 0]) / whole,
                close=up(count(t & ~inside & ndimage.maximum_filter(h, size=(w, w, 1)))) / whole,
                stuck=up(count(t & way)) / np.maximum(1, up(count(t))),
                flat=count(t) / np.maximum(1, shade))


def _what_comes_off(item: dict) -> tuple[list, np.ndarray | None]:
    """The parts of an item that leave the hull, and the frame of the joint they turn on. Of a
    turret only what turns comes off: its doors, rails and frames stay where they are."""
    turning = [(n, m) for n, m in item["parts"] if "joint" in m.metadata]
    if not turning:
        return item["parts"], None
    joint = turning[0][1].metadata["joint"]
    return turning + [(n, m) for n, m in item["parts"] if "joint" not in m.metadata and _is_round(m, joint)], joint


def _is_round(m, joint: np.ndarray) -> bool:
    """Whether a part looks the same however far it's turned on a joint (a ring around it)."""
    ang = np.arange(24) * math.pi / 12
    across = (np.asarray(m.vertices) - joint[:3, 3]) @ _frame(joint[:3, 2])[:, :2]
    reach = (across @ np.stack([np.cos(ang), np.sin(ang)])).max(axis=0)
    return bool(reach.min() > 0 and reach.max() < 1.12 * reach.min())


@dataclass
class _Site:
    """An item with what is around it, looked at closely enough to find its cut."""
    item: dict
    mine: list                  # its parts that come off
    joint: np.ndarray | None    # what they turn on
    box: tuple
    q: int                      # how many of the print's cells one of near's is wide
    near: _Near
    body: np.ndarray            # the item's cells, those of anything solid, and the item's visible ones
    solid: np.ndarray
    shell: np.ndarray


class _Mirror:
    """What is at one spot on the left of the ship against the same on the right."""

    def __init__(self, across: np.ndarray, middle: float):
        self.n, self.c = across, middle

    def way(self, v):
        return None if v is None else v - 2 * (v @ self.n) * self.n

    def spot(self, x: np.ndarray) -> np.ndarray:
        return self.way(x) + 2 * self.c * self.n

    def offset(self, axis: np.ndarray, offset: float) -> float:
        """Where the mirrored plane is along the mirrored axis."""
        return offset - 2 * self.c * float(axis @ self.n)

    def pin(self, p: Pin | None) -> Pin | None:
        return p and replace(p, at=self.spot(p.at), axis=self.way(p.axis), ridges=tuple(self.way(d) for d in p.ridges),
                             lean=self.way(p.lean))


def _site(g, parts, item: dict) -> tuple[_Site | None, str]:
    """An item's surroundings; (None, why) if there is nothing to cut off."""
    from scipy import ndimage
    mine, joint = _what_comes_off(item)
    lo = np.min([m.bounds[0] for _, m in mine], axis=0)
    hi = np.max([m.bounds[1] for _, m in mine], axis=0)
    if float(np.max(hi - lo)) < MIN_ITEM_MM:
        return None, f"only {float(np.max(hi - lo)):.1f} mm at this size"
    p = g.pitch
    margin = int(math.ceil(5.0 / p))
    a = np.maximum(np.floor((lo - g.origin) / p).astype(int) - margin, 0)
    b = np.minimum(np.ceil((hi - g.origin) / p).astype(int) + margin, np.array(g.shape))
    box = tuple(slice(int(s), int(e)) for s, e in zip(a, b))
    # the cut's place is looked for on a copy of at most about 160 cells a side
    # (by the item's own size: by the box's, its twin could get another step)
    q = max(1, int(math.ceil((float(np.max(hi - lo)) / p + 2 * margin) / 160 - 1e-3)))
    near = _look_around(g, mine, parts, box, q)
    gap = near.gap(near.apart <= GAP_MM)
    solid = near.solid & ~gap
    body = solid & near.mine
    if body.sum() < 20:
        return None, "nothing of it shows"
    shell = body & ndimage.binary_dilation(near.outside | gap, structure=ndimage.generate_binary_structure(3, 1))
    if shell.sum() < 12:
        return None, "it sits inside the hull"
    return _Site(item, mine, joint, box, q, near, body, solid, shell), ""


def find_joint(g, parts, item: dict, axes: np.ndarray, turn: np.ndarray, opts, way=None, like=None) -> tuple[Joint | None, str]:
    """Where and which way the item comes off the hull; (None, why) if it can't.
    axes: the ship's own directions in the grid; turn: the model file's directions to the
    grid's (item["axes"] is in the file's); way: try this direction only; like: and a cut
    this far along it, with a pin no thicker than that, as (mm, mm)."""
    site, why = _site(g, parts, item)
    if site is None:
        return None, why
    best, why = _search([site], None, axes, turn, opts, way, like)
    if best is None:
        return None, why
    best[2] = _level_cut(site, best[1], best[2], g.pitch)
    _settle(g, best)
    return _joint_at(g, parts, site, best, opts), ""


def find_pair(g, parts, pair: list[dict], axes: np.ndarray, turn: np.ndarray, opts) -> tuple[list[Joint] | None, str]:
    """One cut for the two of a pair, in the same place left and right, with the same pins:
    every spot is tried on both, and has to do for both."""
    sites = []
    for item in pair:
        site, why = _site(g, parts, item)
        if site is None:
            return None, why
        sites.append(site)
    ends = [(float(h.min()), float(h.max())) for h in (np.concatenate([np.asarray(m.vertices) for _, m in s.mine]) @ axes[:, 1] for s in sites)]
    flip = _Mirror(axes[:, 1], (ends[0][0] + ends[0][1] + ends[1][0] + ends[1][1]) / 4)
    sites[1].q = sites[0].q
    if sites[1].near.step != sites[0].near.step:
        return None, "the two sides are not the same size"
    best, why = _search(sites, flip, axes, turn, opts)
    if best is None:
        return None, why
    cost, axis, offset, pin, turns, down, second = best
    level = [_level_cut(sites[0], axis, offset, g.pitch),
             offset + _level_cut(sites[1], flip.way(axis), flip.offset(axis, offset), g.pitch) - flip.offset(axis, offset)]
    if abs(level[0] - level[1]) < 0.3:
        best[2] = sum(level) / 2
    _settle(g, best, flip)
    pin, second = best[3], best[6]
    other = [cost, flip.way(axis), flip.offset(axis, best[2]), flip.pin(pin), turns, flip.way(down), flip.pin(second)]
    both = [_joint_at(g, parts, site, b, opts) for site, b in zip(sites, (best, other))]
    if (both[0].raised is None) != (both[1].raised is None) or abs(flip.way(both[0].down) @ both[1].down) < 0.97:
        both[1].down = flip.way(both[0].down)
    return both, ""


def _search(sites: list[_Site], flip: _Mirror | None, axes, turn, opts, way=None, like=None) -> tuple[list | None, str]:
    """The best cut for an item, or for a pair as it lies on the first one's side: [cost, axis,
    offset, pin, whether that sits on the joint, the side to print on, second pin]."""
    item, joint = sites[0].item, sites[0].joint
    cands = [(s * joint[:3, 2] / np.linalg.norm(joint[:3, 2]), 0.0) for s in (1, -1)] if joint is not None else []
    general = []
    for A in (turn @ item["axes"], axes):
        for col in (2, 1, 0):
            for s in (1, -1):
                v = s * A[:, col]
                if not any(v @ c > 0.97 for c, _ in cands + general):
                    general.append((v, 0.06 if col == 2 and A is not axes else 0.0))
    best, seats = None, False
    up, wall = axes @ pose_rotation(opts.print_pose)[2], pin_wall(opts)       # up when the hull prints
    pegs = tuple(r for r in PEG_RADII if r >= pin_wall(opts)) if item["kind"] == "gun" else ()
    for tries in (cands, general) if way is None else ([(way, 0.0)],):
        for axis, bonus in tries:
            found, any_seat = _best_cut(sites, flip, axis, joint, bonus,
                                        _ridge(axis, up, axes), up if abs(axis @ up) > STANDS else None, wall, pegs,
                                        item["kind"] == "engine", like)
            seats |= any_seat
            if found is not None and (best is None or found[0] < best[0]):
                best = found
        if best is not None:
            break
    if best is None:
        return None, "too thin at its base for a pin" if seats else "it is built into the hull"
    if best[0] > FAIR_COST and item["kind"] in PAIRED:
        return None, "there is no clean place to cut it off"
    return list(best), ""


def _level_cut(site: _Site, axis, offset: float, pitch: float) -> float:
    return _under_its_belly(site.near, site.mine, axis, offset, pitch)


def _settle(g, best: list, flip: _Mirror | None = None) -> None:
    """Move a cut's pins to its plane, and keep the ends of their holes inside what is there:
    a thin plate looks thicker than it is on the coarse copy. Of a pair, on both sides."""
    axis, offset = best[1], best[2]
    if best[6] is not None:
        _off_the_edge(g, best, flip)
    for n in (3, 6):
        if best[n] is None:
            continue
        pin = best[n] = replace(best[n], at=best[n].at + axis * (offset - axis @ best[n].at))
        if pin.boss:            # its neck is made thicker for it later
            continue
        up, down = (min(d) for d in zip(*(_room_for(g, p) for p in (pin, flip and flip.pin(pin)) if p)))
        cones = tuple(min(cone, max(0.0, new - 0.5 * (old - cone))) for cone, old, new in zip(pin.cones, (pin.up, pin.down), (up, down)))
        best[n] = replace(pin, up=up, down=down, cones=cones)


def _off_the_edge(g, best: list, flip: _Mirror | None) -> None:
    """Move the two pins of a cut toward each other where the wall around a hole isn't whole:
    the coarse copy can miss a groove beside it. They stay far enough apart."""
    for n, m in ((3, 6), (6, 3)):
        pin = best[n]
        way = best[m].at - pin.at
        far = float(np.linalg.norm(way))
        found = None
        for t in np.arange(0.0, min(2.5, far - max(4 * pin.r, PINS_APART)) + 1e-6, 0.25):
            moved = replace(pin, at=pin.at + way / far * t)
            whole = min(_wall_around(g, p) for p in (moved, flip and flip.pin(moved)) if p)
            if found is None or whole > found[0] + 0.005:
                found = whole, moved
            if whole > 0.999:
                break
        if found:
            best[n] = found[1]


def _wall_around(g, pin: Pin) -> float:
    """How much of the material next to a pin's holes is there, on the print's own grid (a cell
    half full counts as full, so a little further out than the skin has to be)."""
    F, R = _frame(pin.axis), pin.bore(FILAMENT_GAP)
    ang = np.arange(24) * math.pi / 12
    ring = np.cos(ang)[:, None] * F[:, 0] + np.sin(ang)[:, None] * F[:, 1]
    spots = np.vstack([pin.at + way * t * pin.axis + (R + w) * ring
                       for way, depth, cone in zip((1, -1), (pin.up, pin.down), pin.cones)
                       for t in np.arange(0.5, max(0.6, depth - cone), 0.5 * g.pitch) for w in (0.25, HOLE_SKIN + min(g.pitch, 0.25))])
    i = np.floor((spots - g.origin) / g.pitch).astype(int)
    ok = ((i >= 0) & (i < np.array(g.v.shape))).all(axis=1)
    return float(g.v[tuple(i[ok].T)].sum() / len(spots))


def _room_for(g, pin: Pin) -> tuple[float, float]:
    """How deep the two holes of a pin can be, up and down, with a skin left over their ends."""
    F, R = _frame(pin.axis), pin.bore(FILAMENT_GAP)
    ang = np.arange(16) * math.pi / 8
    out = []
    for way, depth, cone in zip((1, -1), (pin.up, pin.down), pin.cones):
        found = depth
        for t in np.arange(0.5 * g.pitch + 0.5, depth + HOLE_SKIN, 0.5 * g.pitch):
            wide = R * (1 - min(1.0, max(0.0, t - HOLE_SKIN - depth + cone) / cone)) if cone > 0 else R
            spots = pin.at + way * t * pin.axis + np.vstack([q * wide * (np.cos(ang)[:, None] * F[:, 0] + np.sin(ang)[:, None] * F[:, 1])
                                                             for q in (0.0, 0.6, 1.0)])
            i = np.floor((spots - g.origin) / g.pitch).astype(int)
            i = i[((i >= 0) & (i < np.array(g.v.shape))).all(axis=1)]
            if len(i) < len(spots) or not g.v[i[:, 0], i[:, 1], i[:, 2]].all():
                found = min(depth, max(SHORT_HOLE, t - HOLE_SKIN))
                break
        out.append(float(found))
    return out[0], out[1]


def _down_to(g, box, mask: np.ndarray, gap: np.ndarray, axis, offset: float, cells: int) -> None:
    """Fill an item's mask up to its cut, over at most this many cells."""
    p = g.pitch
    corner = g.origin + np.array([s.start for s in box]) * p
    from scipy import ndimage
    at = np.argwhere(mask & ~ndimage.binary_erosion(mask))
    h = (corner + (at + 0.5) * p) @ axis - offset
    at = at[(h > 0) & (h < (cells + 1) * p)]
    for t in np.arange(0.5, cells + 0.6, 0.5):
        i = np.floor(at + 0.5 - axis * t + 1e-6).astype(int)
        ok = ((i >= 0) & (i < np.array(mask.shape))).all(axis=1) & ((corner + (i + 0.5) * p) @ axis >= offset)
        i = i[ok]
        i = i[g.v[box][i[:, 0], i[:, 1], i[:, 2]] & ~gap[i[:, 0], i[:, 1], i[:, 2]]]
        mask[i[:, 0], i[:, 1], i[:, 2]] = True


def _joint_at(g, parts, site: _Site, best, opts) -> Joint:
    """The item taken off at a cut that _search found."""
    cost, axis, offset, pin, turns, down, second = best
    item, mine, box = site.item, site.mine, site.box
    fine = max(1, int(math.ceil((float(np.prod([s.stop - s.start for s in box])) / 16e6) ** (1 / 3))))
    near = _look_around(g, mine, parts, box, fine) if fine != site.q else site.near
    mask, gap, left, raised = [_as_fine(v, fine, g.v[box])
                               for v in _take_off(near, axis, offset, pin, pin_wall(opts), item["kind"] == "engine", second)]
    if fine > 1:                # the lowest coarse cells can end a little above the cut
        _down_to(g, box, mask, gap, axis, offset, fine)
        left &= ~mask
    if raised.any() and axis @ down < -0.7:             # its cut face isn't its flat side then
        down = _best_side(mask | raised, np.eye(3), flat=False)
    return Joint(item, axis, offset, pin, box, mask, gap, left, down, {id(m) for _, m in mine}, turns, cost, second=second,
                 raised=raised if raised.any() else None)


def _best_cut(sites: list[_Site], flip: _Mirror | None, axis, joint, bonus: float, ridge, stands, wall: float, pegs: tuple = (),
              two: bool = False, like=None):
    """The best flat cut across an axis, for an item or for both of a pair (flip: from one to
    the other), which then counts as well as it does on its worse side: (cost, axis, offset, pin, whether the pin sits on the
    joint, the side to print on, a second pin), or None; and whether there was any seat for a pin at all.
    ridge, stands: which way the roof of the hole in the hull points, and what's up in the
    print if the hole stands there (None: it lies). wall: see pin_wall; pegs: see _seat_pin; two: look
    for a second pin; like: see find_joint."""
    from scipy import ndimage
    step = sites[0].near.step
    view = _View(sites[0].near, axis, sites[0].body)
    views = [view] + [_View(site.near, axis, None, view, flip) for site in sites[1:]]
    sides = [(v.look(site.body), v.look(site.solid)) for v, site in zip(views, sites)]
    rates = [_rate_cuts(t, s, v.look(site.shell), step) for (t, s), v, site in zip(sides, views, sites)]
    cost = np.max([0.7 * c["lost"] + c["through"] + 0.5 * c["touch"] + 0.3 * c["close"] + 0.8 * c["stuck"] - 0.25 * c["flat"]
                   for c in rates], axis=0) - bonus
    if two:             # a slice of a large engine left on the hull is plain to see
        cost = cost + 1.3 * np.max([c["lost"] for c in rates], axis=0)
    c = {k: np.max([x[k] for x in rates], axis=0) for k in ("lost", "touch", "stuck")}
    t, s = (np.logical_and.reduce(v) for v in zip(*sides))      # what is there on both
    spot = None
    if joint is not None:
        spot = tuple(int(round((x - line[0]) / step)) for x, line in zip(joint[:3, 3] @ view.F[:, :2], view.lines))
        spot = spot if all(0 <= i < n for i, n in zip(spot, t.shape)) else None
    need, snug = max(1, int(round(2.6 / step))), FILAMENT_R + FILAMENT_GAP + wall

    def behind(k):          # a cut that doesn't free a good part of the item loses to one that does
        return 1.5 * max(0.0, float(c["lost"][k] + c["touch"][k]) - 0.1)
    ways = []
    for k in range(need, t.shape[2] - need):
        if c["lost"][k] > 0.45 or c["stuck"][k] > 0.35 or cost[k] > MOST_COST:
            continue
        if like and abs(view.lines[2][k] - step / 2 - like[0]) > 2 * step:
            continue
        seat = t[:, :, k:k + need].all(axis=2) & s[:, :, k - need:k].all(axis=2)
        if not seat.any():
            continue
        room = ndimage.distance_transform_edt(np.pad(seat, 1))[1:-1, 1:-1] * step
        middle = spot is not None and room[spot] >= snug
        # two thin pins hold an engine as well as a thick one, so it needn't be cut further out for that
        ways.append((cost[k] - 0.2 * min(1.0, (room[spot] if middle else room.max()) / (2.0 if two else 3.5))
                     + (0.1 if joint is not None and not middle else 0.0)
                     + (0.03 if room.max() < snug else 0.0)
                     + (behind(k) if pegs else 0.0), k, room, middle))
    # the best cut that also has room for a pin; a thin wing gets a shallow one if it must
    corners = np.ones((3, 3, 3))
    rooms: dict[int, np.ndarray] = {}
    first = min((w[0] for w in ways), default=0.0)
    radii = tuple(r for r in (*PIN_RADII, FILAMENT_R) if like is None or r <= like[1] + 1e-6)
    # a peg goes deeper where that costs little: a short one hardly holds
    # nor does a large engine on a thin plate, and on one pin it can turn
    tries = [(1.6, ()), (1.2, ())]
    if two:
        tries = [(3.0, (), 0.03), (1.6, (), 0.1), (3.0, ()), *tries]
    if pegs:
        strong = tuple(r for r in pegs if r > 0.7) or pegs
        thin = (THIN_PEG,) if THIN_PEG >= wall else ()
        tries = [(3.0, strong), (1.6, strong), (1.6, pegs), *([(1.6, thin)] if thin else []), (1.2, pegs), *tries]
    for least, some, *both in tries:       # both: with two pins, where that costs no more than this
        for rank, k, room, middle in sorted(ways, key=lambda w: w[:2]):
            if (some and least > 1.2 or least > 2 or both) and rank > first + (both or [0.1])[0]:
                break
            if k not in rooms:
                for mine, all_ in sides:
                    # in the item itself, not in a bit of it that hangs on nothing but the hull
                    lab, n = ndimage.label(mine[:, :, k:], structure=corners)
                    if n > 1:
                        whole = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
                        room = np.where(whole[:, :, 0] & (whole.sum() >= 0.8 * (lab > 0).sum()), room, 0.0)
                    # and on the hull, not on an end of the item that nothing else holds
                    rest = all_.copy()
                    rest[:, :, k:] &= ~mine[:, :, k:]
                    lab, n = ndimage.label(rest)
                    if n > 1:
                        hull = 1 + int(np.argmax(np.bincount(lab[rest & ~mine], minlength=n + 1)[1:]))
                        room = np.where(lab[:, :, k - 1] == hull, room, 0.0)
                rooms[k] = room
            offset = float(view.lines[2][k] - step / 2)
            down = _best_side(t[:, :, k:], view.F, steady=two)
            lies = abs(axis @ down) < 0.7               # on its side, and then so does its hole
            holes = (-down if lies else None, ridge), (None if lies else axis, stands), wall
            for at in ((joint[:3, 3], None) if middle else (None,)):
                pin = _seat_pin(rooms[k], t, s, k, step, view, axis, offset, at, spot, least, *holes, some, not some, radii)
                second = None
                if pin and two:
                    pin, second = _two_pins(pin, rooms[k], t, s, k, step, view, axis, offset, least, holes)
                if both and second is None:
                    continue
                if pin is not None:
                    if pin.peg:
                        down = _best_side(t[:, :, k:], view.F, lying=True)
                    rank += 0.3 if pegs and pin.boss else 0.0
                    rank += 0.0 if pegs else behind(k)      # only against other directions
                    if two:     # a direction with two deep pins goes before one with short ones, and that before one pin
                        rank += 0.05 * (min(p.down for p in (pin, second) if p) < 2.9) + 0.1 * (second is None) + 0.1 * pin.boss
                    return (rank, axis, offset, pin, at is not None, down, second), True
    return None, bool(ways)


def _two_pins(pin: Pin, room, t, s, k: int, step: float, view: _View, axis, offset: float, least: float, holes: tuple) -> tuple[Pin, Pin | None]:
    """The pin, or two well apart instead of it where the seat has room, so that a large item
    can't turn. (None as the second: there's room for one only.)"""
    U, W = np.meshgrid(*view.lines[:2], indexing="ij")
    best = None
    radii = [q for q in (*PIN_RADII, FILAMENT_R) if 0.5 * pin.r <= q <= pin.r]
    if radii[-1] > FILAMENT_R:          # on a small seat, two bits of filament instead of one thick pin
        radii.append(FILAMENT_R)
    for r in radii:
        if best and r < 0.5 * pin.r:
            break
        at = np.argwhere(room >= (r + PIN_GAP + max(PIN_WALL, holes[-1]) if r > FILAMENT_R else r + FILAMENT_GAP + holes[-1]))
        if pin.boss or len(at) < 2:
            continue
        way = np.linalg.svd(at - at.mean(axis=0), full_matrices=False)[2][0]        # the seat's long direction
        along = (at - at.mean(axis=0)) @ way
        ends = []
        for order in (1, -1):       # from either end inward, to the first spot that is deep enough on both sides
            for inset in (0.0, 0.1, 0.2, 0.3, 0.4):
                spot = at[np.argmin(np.abs(along - (along.min() if order > 0 else along.max()) - order * inset * np.ptp(along)))]
                far = np.hypot(U - view.lines[0][spot[0]], W - view.lines[1][spot[1]])
                end = None
                for near in (0.1 * step, max(1.0, step)):       # right there, or else close by
                    end = end or _seat_pin(room, t, s, k, step, view, axis, offset, None, None, least, *holes, (), False, (r,), far <= near)
                if end:
                    ends.append(end)
                    break
        if len(ends) == 2:
            apart = float(np.linalg.norm(ends[0].at - ends[1].at))
            if apart >= max(4 * r, PINS_APART) and (best is None or apart * r ** 0.5 > best[0]):
                best = apart * r ** 0.5, sorted(ends, key=travel, reverse=True)
    if best:
        return best[1][0], best[1][1]
    return pin, None


def _under_its_belly(near: _Near, mine, axis, offset: float, pitch: float) -> float:
    """The cut moved to the item's flat underside when that is about where it is: the item
    then prints on it without support, and none of its neck is left hanging."""
    from .printprep import SKIN_MM
    found = []
    skin = max(SKIN_MM, 0.9 * pitch)        # how far out the print's surface lies
    for _, m in mine:
        tri = np.asarray(m.triangles)
        h = tri @ axis - skin
        on = (np.ptp(h, axis=1) < 0.05) & (np.abs(h[:, 0] - offset) < 1.6 * near.step)
        if on.any():
            found.append(np.column_stack([tri[on].mean(axis=1), h[on].mean(axis=1), np.asarray(m.area_faces)[on]]))
    if not found:
        return offset
    found = np.vstack(found)
    # only what faces open space below counts
    open_ = near.outside | near.gap(near.apart <= GAP_MM)
    free = np.zeros(len(found), bool)
    for d in (1.0, 1.6):
        i = np.floor((found[:, :3] - axis * d * near.step - near.origin) / near.step).astype(int)
        ok = ((i >= 0) & (i < np.array(open_.shape))).all(axis=1)
        i[~ok] = 0
        free |= ok & open_[i[:, 0], i[:, 1], i[:, 2]]
    area = np.histogram(found[free, 3], bins=np.arange(offset - 2 * near.step, offset + 2 * near.step, 0.05), weights=found[free, 4])
    if area[0].sum() < 4.0:
        return offset
    return float(area[1][int(np.argmax(area[0]))]) + 0.075


def _as_fine(v: np.ndarray, q: int, solid: np.ndarray) -> np.ndarray:
    """A coarse mask on the print's own grid."""
    if q > 1:
        v = np.repeat(np.repeat(np.repeat(v, q, 0), q, 1), q, 2)
        v = np.pad(v, [(0, max(0, n - m)) for n, m in zip(solid.shape, v.shape)], mode="edge")
        v = v[tuple(slice(0, n) for n in solid.shape)]
    return v & solid


def _take_off(near: _Near, axis, offset: float, pin: Pin, wall: float, panels: bool = False, second: Pin | None = None) -> tuple[np.ndarray, ...]:
    """(the item's cells above the cut, the filler around it that goes, what stays of the item,
    and with panels what sticks out past the cut but hangs on nothing but the item). Under a
    turret that last bit is out of sight and goes; on an engine it's a panel in plain view."""
    from scipy import ndimage
    p = near.step
    h = near.heights(axis)
    core = np.zeros(near.solid.shape, bool)
    for one in (pin, second):           # what is around a pin's holes stays, or they'd open into a crevice
        if one is None:
            continue
        x, y, z = [near.origin[i] + (np.arange(near.solid.shape[i]) + 0.5) * p - one.at[i] for i in range(3)]
        R = one.bore(FILAMENT_GAP)
        core |= x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2 - (h - offset) ** 2 < (R + PIN_WALL) ** 2
        for ridge, side in zip(one.ridges, (h >= offset, h < offset)):
            if ridge is not None:       # and over the roof of its hole
                up = np.abs(ridge[0] * x[:, None, None] + ridge[1] * y[None, :, None] + ridge[2] * z[None, None, :])
                flat = np.cross(one.axis, ridge)
                across = np.abs(flat[0] * x[:, None, None] + flat[1] * y[None, :, None] + flat[2] * z[None, None, :])
                core |= side & (up >= across) & (up + across < (R + wall) * math.sqrt(2)) & (up < _ridge_reach(R + wall))
    # the item's own surface cells count by the surface in them, not by their middle
    above = h >= offset - np.where(near.own, 0.5 * p, 0.0)
    # a hole in the deck under the item stays filled, or the hull would be open. In a shallow
    # recess the deck itself shows again
    shallow = _passes(near.alone & (h > offset - SHALLOW_MM), axis, SHALLOW_MM / p)
    gap = near.gap((above | ~near.pit | shallow) & ~core)
    lab, _ = ndimage.label(near.gap(~core) & ~gap)      # not in slivers, where a recess is just deep enough
    gap |= ((np.bincount(lab.ravel()) * p ** 3 < 10.0)[lab] & (lab > 0))
    solid = near.solid & ~gap
    item = solid & above & near.mine
    # scraps cut off from the item stay with the hull
    lab, count = ndimage.label(item, structure=np.ones((3, 3, 3)))
    if count > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        item = (sizes >= 0.02 * sizes.max())[lab] & (lab > 0)
    whole, taken = _whole_item(item, solid, above, near.alone, p)
    # over its own foot the item has its way, so the seat is flat; around it the hull's body
    # keeps its shape, and what the item has inside it goes
    lab, _ = ndimage.label(whole & (h < offset + 1.2 * p), structure=np.ones((3, 3, 3)))
    foot = np.isin(lab, np.unique(lab[core & (lab > 0)])) & (lab > 0)
    hull = near.alone & ~taken & ~_passes(foot, axis, float(np.ptp(h)) / p)
    lab, count = ndimage.label(_sturdy(hull, 0.9 / p))
    body = lab > 0
    if count:
        body &= (ndimage.mean(whole, lab, np.arange(count + 1)) < 0.5)[lab]
    firm = hull & ndimage.binary_dilation(body, structure=np.ones((3, 3, 3)))
    item = _free_to_leave(whole, solid, firm, axis, travel(pin), core, p)
    # nor does the lowest millimeter of an underside just under the cut stay, as a loose sheet
    air, filler = near.outside | gap, gap.copy()
    under = solid & ~above & near.mine & ~near.alone & ~core
    sheet = under & _passes(air, axis, SHEET_MM / p) & _passes(item, -axis, SHEET_MM / p)
    lab, n = ndimage.label(sheet)
    if n:                       # but a slit in the seat stays shut
        ids = np.arange(1, n + 1)
        air, body = [ndimage.sum(_touching(v), lab, ids) for v in (air, solid & ~above & ~sheet)]
        loose = (body == 0) | (air > body) & (np.bincount(lab.ravel())[1:] * p ** 3 > 2.0)
        gap |= np.isin(lab, ids[loose])
    raised = np.zeros_like(sheet)
    if panels:
        # the layer right under the cut can be the edge of the cut face, all the way to the seat
        below = near.solid & ~filler & ~above
        lab, n = ndimage.label(below & (h < offset - 1.2 * p))
        ids = np.arange(1, n + 1)
        if n:
            its = ndimage.mean(near.mine & ~near.alone, lab, ids) > 0.9
            on_seat = ndimage.sum(core, lab, ids)
            for k in ids[its & (on_seat == 0) & (np.bincount(lab.ravel())[1:] * p ** 3 > 2.0)]:
                bit = _passes(lab == k, axis, 2.0) & below & near.mine
                if (ndimage.binary_dilation(bit) & item).any() and not (_passes(bit, axis, travel(pin) / p) & solid & ~item & ~bit).any():      # it can come along
                    raised |= bit
        if raised.any():        # and the rim of a sloping one, in the layer right under the cut
            lab, _ = ndimage.label(raised | below & near.mine & ~near.alone & ~core & (h >= offset - 1.2 * p))
            seat = lab[ndimage.binary_dilation(core) & (lab > 0)]
            raised |= np.isin(lab, np.setdiff1d(lab[raised], seat)) & (lab > 0)
        gap |= raised
    return item, gap, solid & above & near.mine & ~item & ~near.alone, raised


def travel(pin: Pin) -> float:
    """How far a piece has to move straight along its pin before it's free of it."""
    return max(pin.up, pin.down) + 0.5


def _swept(v: np.ndarray, way: np.ndarray, far: float) -> np.ndarray:
    """The lowest value of a field along the way behind each cell: what a shape (negative
    inside) passes over when it moves `far` cells along `way`."""
    from scipy import ndimage
    done, step = 0.0, 0.7
    while done < far:
        step = min(step, far - done)
        v = np.minimum(v, ndimage.shift(v, way * step, order=1, mode="nearest"))
        done += step
        step = done
    return v


def _passes(cells: np.ndarray, way: np.ndarray, far: float) -> np.ndarray:
    """All the cells these are in or pass when they move `far` cells along `way`."""
    return _swept(np.where(cells, np.float32(-1), np.float32(1)), way, far) < 0


def _free_to_leave(item: np.ndarray, solid: np.ndarray, firm: np.ndarray, axis: np.ndarray, far: float, core: np.ndarray,
                   pitch: float) -> np.ndarray:
    """The item without what is inside the hull's own shape (firm) or tucks in under the hull:
    it couldn't go in or out past it. Those bits stay on the hull, where they are hardly seen,
    unless the item would fall apart."""
    from scipy import ndimage
    in_way = _passes((solid & ~item) | firm, -axis, far / pitch)
    lab, n = ndimage.label(item & in_way & ~core, structure=np.ones((3, 3, 3)))
    if not n:
        return item
    sizes = np.bincount(lab.ravel())
    total = int(item.sum())
    for k in np.argsort(-sizes[1:]) + 1:
        if sizes[k] > 0.15 * total:
            continue
        left = item & (lab != k)
        parts, m = ndimage.label(left)
        if m > 1:
            c = np.bincount(parts.ravel())
            c[0] = 0
            if c.max() < 0.97 * left.sum():
                continue                    # a barrel would lose its gun: the hull gives way there
            left = parts == int(np.argmax(c))
        item = left
    return item


def _sturdy(v: np.ndarray, r: float) -> np.ndarray:
    """The cells of a shape that a ball of radius r (in cells) fits over without leaving it."""
    from scipy import ndimage
    k = max(1, int(round(r)))
    pad = np.pad(v, k, mode="edge")
    core = ndimage.distance_transform_edt(np.pad(pad, 1, mode="edge"))[1:-1, 1:-1, 1:-1] > k
    if not core.any():
        return np.zeros_like(v)
    return (ndimage.distance_transform_edt(~core) <= k)[(slice(k, -k),) * 3] & v


def _touching(v: np.ndarray) -> np.ndarray:
    """How many of the six cells next to each one are in v."""
    from scipy import ndimage
    cross = ndimage.generate_binary_structure(3, 1).astype(np.float32)
    cross[1, 1, 1] = 0
    return ndimage.convolve(v.astype(np.float32), cross, mode="constant")


def _whole_item(item: np.ndarray, solid: np.ndarray, above: np.ndarray, alone: np.ndarray,
                pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """The item with the bits of hull that reach into it, and those bits. Frames, ladders and
    seats inside a turret belong to the ship, so by distance alone they'd stay behind as spikes
    in the opening, and the line between the two would be as ragged as those parts are. Above
    the cut, hull that touches the item more than the open air goes with it, and the line is
    evened out where it isn't the hull's own surface. But the skin of a wall the item leans on
    is held by the hull behind it, and stays there."""
    from scipy import ndimage
    air, whole = _touching(~solid), item
    for thin in (False, True):          # what stands free inside it, then what hangs on the rim
        hull = solid & ~whole
        bits = hull & above & ~_sturdy(hull, 0.9 / pitch) if thin else hull & above
        lab, n = ndimage.label(bits)
        if n:
            ids = np.arange(1, n + 1)
            on_item, on_air, on_hull = (ndimage.sum(v, lab, ids) for v in (_touching(whole), air, _touching(hull & ~bits)))
            whole = whole | np.isin(lab, ids[(on_item > on_air) & (on_item > on_hull)])
    # even out the line: each cell near it goes to whichever has more of the space around it
    s = 0.8 / pitch
    mine = ndimage.gaussian_filter(whole.astype(np.float32), s)
    theirs = ndimage.gaussian_filter((solid & ~whole).astype(np.float32), s)
    return whole | (solid & above & ~alone & (mine > theirs)), whole & ~item


def _seat_pin(room, t, s, k: int, step: float, view: _View, axis, offset: float, at, spot, least: float, ridges, stands, wall: float,
              pegs: tuple = (), boss_too: bool = True, radii: tuple = (*PIN_RADII, FILAMENT_R), only=None) -> Pin | None:
    """The thickest pin that fits a seat and goes in at least that deep (mm): on the joint when
    `at` is given, else in the roomiest spot near the middle of the seat. A neck too thin for
    a bit of filament is thickened around it. ridges, stands: for the item's hole and for the
    hull's, where its roof points (None: it has none) and what's up in the print if it stands
    there (None: it lies). pegs: how thick a peg of the item's own may be, where there's no
    room for a pin; boss_too: whether its neck may get thicker instead. radii: the pins to try;
    only: the spots it may have."""
    from scipy import ndimage
    n = int(math.ceil(_ridge_reach(PIN_RADII[0] + PIN_GAP + wall) / step))
    U, W = np.meshgrid(*[np.arange(-n, n + 1) * step] * 2, indexing="ij")
    roofs = [None if d is None else (d @ view.F)[:2] for d in ridges]
    sides = (t[:, :, k:], np.flip(s[:, :, :k], axis=2))
    lean = None if stands[1] is None or abs(axis @ stands[1]) > UPRIGHT else stands[1]
    for r, roofed, boss, peg in (*((r, True, False, False) for r in radii),
                                 *([(FILAMENT_R, False, False, False)] if FILAMENT_R in radii else []),
                                 *((r, roofed, False, True) for r in pegs for roofed in (True, False)),
                                 *([(FILAMENT_R, True, True, False)] if boss_too else [])):
        printed = r > FILAMENT_R and not peg
        R = r + (PIN_GAP if printed else FILAMENT_GAP)
        ok = room >= (THIN_NECK if boss else r - PEG_OVER if peg else R + (max(PIN_WALL, wall) if printed else wall))
        if only is not None:
            ok &= only
        for d in roofs:
            if d is not None and roofed and not boss and not peg and ok.any():
                ok &= _ridge_fits(room, R, wall, d, step)
        if at is not None:
            if not ok[spot]:
                continue
            spots = [spot]
        else:
            if not ok.any():
                continue
            ij = np.argwhere(ok)
            score = room[ok] - 0.1 * step * np.linalg.norm(ij - np.argwhere(room > 0).mean(axis=0), axis=1)
            spots = [tuple(ij[np.argmax(score)])]
            # and where the hull is thick enough under it, if it isn't there
            reach = max(0.0, THIN_NECK - step) if boss else R + wall - step / 2
            run = np.logical_and.accumulate(sides[1], axis=2).sum(axis=2)
            depth = ndimage.minimum_filter(run, footprint=U ** 2 + W ** 2 <= reach ** 2, mode="constant", cval=0)[ok] * step - 0.8
            if depth.max() > 0:
                good = depth >= min(float(depth.max()), max(least, r) + R)
                if peg:                     # but not half outside the neck
                    good &= room[ok] >= r
            if depth.max() > 0 and good.any():
                spots.append(tuple(ij[good][np.argmax(score[good])]))
        for i, j in dict.fromkeys(spots):
            def deep(v, reach, d=None):     # how far a side is whole this far around the pin, and under the ridge
                on = U ** 2 + W ** 2 <= reach * reach
                if d is not None:
                    x, y = np.abs(U * d[0] + W * d[1]), np.abs(W * d[0] - U * d[1])
                    on |= (x + y <= reach * math.sqrt(2)) & (x >= y) & (x <= _ridge_reach(reach))
                u, w = np.nonzero(on)
                u, w = u + i - n, w + j - n
                if u.min() < 0 or w.min() < 0 or u.max() >= v.shape[0] or w.max() >= v.shape[1]:
                    return -1.0
                return _run(v[u, w].all(axis=0)) * step - 0.8

            holes = []
            whole = R + wall - step / 2
            if peg:                         # nothing but the item has to be around it there
                if deep(sides[0], max(0.0, r - PEG_OVER - step / 2)) < 0.6:
                    continue
                holes.append((min(PEG_ROOT, deep(sides[0], max(0.0, r - PEG_OVER - step / 2)) + 0.4), 0.0))
            for v, d, stand, reach in list(zip(sides, roofs, stands, (max(0.0, THIN_NECK - step), r) if boss else (whole, whole)))[len(holes):]:
                depth, cone = deep(v, reach, d if roofed and not boss else None), 0.0
                if stand is not None:       # it gets a pointed end
                    if stand is lean:
                        point, straight = R, depth - R
                    else:                   # that needs less room around it
                        point = R - CONE_TIP
                        straight = min(deep(v, q * reach) - R + max(CONE_TIP, q * R) for q in (1.0, 0.7, 0.4, 0.0))
                    if printed or straight >= 1.6:
                        depth, cone = straight + point, point
                    else:                   # or part of one, in a thin wing
                        cone = min(max(0.0, depth - 1.6), point)
                        depth = min(depth, 1.6 + cone)
                holes.append((min(depth, 9.0, PEG_DEEP if peg else max(4.5, 3 * r)), cone))
            if peg:
                if holes[1][0] - holes[1][1] < max(least, r):
                    continue
            elif min(depth for depth, _ in holes) < (max(2.0, r) if printed else least) \
                    or min(depth - cone for depth, cone in holes) < max(least, 0.5 * r):
                continue
            c = np.asarray(at, float) if at is not None else view.F[:, 0] * view.lines[0][i] + view.F[:, 1] * view.lines[1][j]
            depths, cones = zip(*holes)
            return Pin(c + axis * (offset - axis @ c), axis, r, *depths, boss, tuple(d if roofed else None for d in ridges), cones, lean, peg)
    return None


def _run(b: np.ndarray) -> int:
    return int(len(b) if b.all() else np.argmin(b))


def _best_side(t: np.ndarray, F: np.ndarray, lying: bool = False, flat: bool = True, steady: bool = False) -> np.ndarray:
    """Which side of an item faces the plate: the one that leaves the least air to hold up
    under it and a fair footprint, without standing a long barrel on end (it would snap
    between layers). lying: not on either end, where its peg would be in the way or snap.
    flat: the low end of F's last axis is a cut face. If not, or steady: of sides about as good
    the one with the most on the plate."""
    idx = np.argwhere(t)
    t = t[tuple(slice(a, b + 1) for a, b in zip(idx.min(axis=0), idx.max(axis=0)))]
    ext = np.array(t.shape, float)
    vol, best, sides = float(t.sum()), None, []
    for ax in range(2 if lying else 3):
        for sign in (1, -1):            # sign 1: the low end of the axis is down
            a = np.moveaxis(t, ax, 2)
            if sign < 0:
                a = np.flip(a, 2)
            above = np.flip(np.logical_or.accumulate(np.flip(a, 2), axis=2), 2)
            air = float((above & ~a).sum()) / vol
            foot = float(a[:, :, :2].any(axis=2).sum()) / max(1.0, float(a.any(axis=2).sum()))
            tall = ext[ax] / max(1.0, float(np.max(np.delete(ext, ax))))
            cost = air - 1.2 * foot + (2.5 * (tall - 0.8) if tall > 0.8 else 0)
            if flat and ax == 2 and sign == 1:
                cost -= 0.35            # the cut face itself is flat
            # what touches the plate: a round side's lowest layer of cells is wider than that, and the next wider still
            low = [int(a[:, :, min(k, a.shape[2] - 1)].sum()) for k in (0, 1)]
            sides.append((cost, 1.5 * low[0] - 0.5 * low[1], -sign * F[:, ax]))
            if best is None or cost < best[0]:
                best = (cost, -sign * F[:, ax])
    if steady or not flat:
        return max((side for side in sides if side[0] < best[0] + 0.2), key=lambda side: side[1])[2]
    return best[1]


# --- cutting the hull to fit ----------------------------------------------------

@dataclass
class Slab:
    lo: float                      # along the main cut direction
    hi: float
    wide: tuple = ()               # cut positions across the width
    high: tuple = ()               # and through the third direction


@dataclass
class Cuts:
    axes: np.ndarray               # columns: main cut direction, width, third
    slabs: list[Slab]
    up: np.ndarray                 # away from the plate, in the chosen print direction
    pins: list[Pin] = field(default_factory=list)
    # small bits a cut left on their own: (low corner, high corner, cell, the cell they stay with)
    strays: list[tuple] = field(default_factory=list)
    turned: set[int] = field(default_factory=set)      # cells that print the other way up

    def cells(self) -> list[tuple[int, int, int]]:
        return [(i, a, b) for i, s in enumerate(self.slabs) for a in range(len(s.wide) + 1) for b in range(len(s.high) + 1)]

    @property
    def level(self) -> int:
        """Which of the directions stands upright: cuts across it are level with the plate."""
        return int(np.argmax(np.abs(self.up @ self.axes)))

    def ends(self, cell: int) -> tuple[float | None, float | None]:
        """Where a piece's level cuts are along that direction, first the one with the lower
        value (None: the hull just ends there)."""
        i, _, b = self.cells()[cell]
        s = self.slabs[i]
        if self.level == 0:
            return s.lo if i else None, s.hi if i < len(self.slabs) - 1 else None
        return s.high[b - 1] if b else None, s.high[b] if b < len(s.high) else None

    def stands_up(self, cell: int) -> bool:
        """Whether a piece prints with the higher values of that direction up."""
        return bool(self.up @ self.axes[:, self.level] > 0) != (cell in self.turned)

    def below(self, cell: int, pts: np.ndarray) -> float:
        """How far points stick out below the cut a piece stands on: it couldn't lie flat on
        the plate with them. 0 when it stands on the hull's own shape."""
        way = 1 if self.stands_up(cell) else -1
        foot = self.ends(cell)[0 if way > 0 else 1]
        return 0.0 if foot is None else max(0.0, way * foot - float((way * (pts @ self.axes[:, self.level])).min()))

    def locate(self, pts: np.ndarray) -> np.ndarray:
        """Cell number of each point."""
        c = np.asarray(pts) @ self.axes
        i = np.clip(np.searchsorted([s.hi for s in self.slabs[:-1]], c[:, 0]), 0, len(self.slabs) - 1)
        out, base = np.zeros(len(c), int), 0
        for n, s in enumerate(self.slabs):
            on = i == n
            nb = len(s.high) + 1
            out[on] = base + np.searchsorted(s.wide, c[on, 1]) * nb + np.searchsorted(s.high, c[on, 2])
            base += (len(s.wide) + 1) * nb
        return out


def _mirror_cuts(half: float) -> list[tuple]:
    f = [(), (0.0,)] + [(-x, x) for x in (0.33, 0.27, 0.4, 0.2, 0.5, 0.6)] \
        + [(-0.5, 0.0, 0.5), (-0.6, -0.2, 0.2, 0.6), (-0.67, -0.33, 0.0, 0.33, 0.67),
           (-0.71, -0.43, -0.14, 0.14, 0.43, 0.71), (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)]
    return [tuple(half * x for x in c) for c in f]


DIRS = 24                                        # directions the footprint is measured in
_ANG = np.arange(DIRS) * 2 * math.pi / DIRS


def _fits(E: np.ndarray, tall: np.ndarray, bed, tower: float) -> np.ndarray:
    """Whether footprints fit the plate in some turn. E[..., d]: reach in each of DIRS
    directions; with tower, a corner that size must stay free."""
    W, D, H = bed
    ok = np.zeros(tall.shape, bool)
    q = DIRS // 4
    low = tall <= H
    for turn in range(DIRS // 2):
        w = E[..., turn] + E[..., (turn + 2 * q) % DIRS]
        d = E[..., (turn + q) % DIRS] + E[..., (turn + 3 * q) % DIRS]
        flat = low & (w <= W) & (d <= D) & ~ok
        if not flat.any():
            continue
        if tower <= 0:
            ok |= flat
            continue
        for corner in range(4):       # the corner between directions c and c + 90 degrees
            c = turn + corner * q
            cw, cd = (W, D) if corner % 2 == 0 else (D, W)
            for s in range(q + 1):
                x, y = math.cos(_ang(s)), math.sin(_ang(s))
                reach = E[..., (c + s) % DIRS] + E[..., (c + 2 * q) % DIRS] * x + E[..., (c + 3 * q) % DIRS] * y
                ok |= flat & (reach <= (cw - tower) * x + (cd - tower) * y)
    return ok


def _ang(s: int) -> float:
    return s * 2 * math.pi / DIRS


def plan_cuts(g, opts, axes: np.ndarray, keep_out: list, tower: float, log=print) -> Cuts | None:
    """The fewest flat cuts that make every hull piece fit the printer. keep_out:
    [(point, radius)] places a cut across the length should miss (the stand's socket,
    item pins). None when it fits whole or can't be cut to fit."""
    from scipy import ndimage
    bed = np.array([opts.bed_w_mm, opts.bed_d_mm, opts.bed_h_mm], float) - np.array([2 * BED_MARGIN, 2 * BED_MARGIN, 1.0])
    turn = pose_rotation(opts.print_pose)
    # Standing or lying, cut square to the ship's length. At 45 degrees cut level with the
    # plate instead: every piece above the first then starts on a flat foot.
    main = np.array([1.0, 0, 0]) if not opts.print_pose.endswith("45") else turn.T @ np.array([0, 0, 1.0])
    third = np.cross(main, [0, 1.0, 0])
    A = axes @ np.stack([main, [0, 1.0, 0], third], axis=1)          # grid coordinates
    to_bed = turn @ axes.T
    q = max(1, int(round(max(g.shape) / 220)))
    v = g.v[q // 2::q, q // 2::q, q // 2::q]
    edge = v & ~parallel.erode(v)
    step = g.pitch * q
    pts = g.origin + (np.argwhere(edge) * q + q // 2 + 0.5) * g.pitch
    if not len(pts):
        return None
    c, on_bed = pts @ A, pts @ to_bed.T
    lo, hi = c.min(axis=0) - step / 2, c.max(axis=0) + step / 2
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    length = float(hi[0] - lo[0])
    nb = int(np.clip(length / 2.5, 12, 90))
    edges = np.linspace(lo[0], hi[0], nb + 1)
    where = np.clip(((c[:, 0] - lo[0]) / length * nb).astype(int), 0, nb - 1)
    reach = on_bed[:, :2] @ np.stack([np.cos(_ANG), np.sin(_ANG)])    # (points, DIRS)
    pad = step * 0.9

    count = np.full((nb, nb), 0, int)                 # pieces for slab bins i..j (0: not possible)
    pick = np.full((nb, nb), -1, int)
    third_cuts = [()] + [tuple(np.linspace(-1, 1, n + 1)[1:-1] * half[2]) for n in range(2, 7)]
    schemes = sorted(((w, h) for w in _mirror_cuts(half[1]) for h in third_cuts), key=lambda s: (len(s[0]) + 1) * (len(s[1]) + 1))
    todo = np.triu(np.ones((nb, nb), bool))
    for n, (w, h) in enumerate(schemes):
        if not todo.any():
            break
        cells = (len(w) + 1) * (len(h) + 1)
        cell = np.searchsorted(mid[1] + np.array(w), c[:, 1]) * (len(h) + 1) + np.searchsorted(mid[2] + np.array(h), c[:, 2])
        key = cell * nb + where
        order = np.argsort(key, kind="stable")
        starts = np.nonzero(np.diff(key[order], prepend=-1))[0]
        E = np.full((cells * nb, DIRS + 2), -1e9)
        vals = np.hstack([reach, on_bed[:, 2:], -on_bed[:, 2:]])[order]
        E[key[order][starts]] = np.maximum.reduceat(vals, starts, axis=0)
        E = E.reshape(cells, nb, DIRS + 2)
        for i in range(nb):
            js = np.nonzero(todo[i])[0]
            if not len(js):
                continue
            run = np.maximum.accumulate(E[:, i:], axis=1)[:, js - i]      # (cells, js, DIRS + 2)
            empty = run[..., 0] < -1e8
            r = np.where(empty[..., None], 0.0, run)
            good = (empty | _fits(r[..., :DIRS] + pad, r[..., DIRS] + r[..., DIRS + 1] + 2 * pad, bed, tower)).all(axis=0)
            used = (~empty).sum(axis=0)
            count[i, js[good]] = np.maximum(used[good], 1)
            pick[i, js[good]] = n
            todo[i, js[good]] = False
    # what a cut at each bin edge costs: near a socket or pin, or where the hull is thin
    cost = np.zeros(nb + 1)
    for point, radius in keep_out:
        cost[np.abs(edges - point @ A[:, 0]) < radius] += 60
    filled = g.origin + (np.argwhere(v) * q + q // 2 + 0.5) * g.pitch
    area = np.histogram(filled @ A[:, 0], bins=edges)[0] * step ** 3 / (length / nb)
    for k in range(1, nb):
        cost[k] += 25 * max(0.0, 1 - min(area[k - 1], area[k]) / 120.0)     # under about 1.2 cm2
    INF = 1e12
    total, back = np.full(nb + 1, INF), np.zeros(nb + 1, int)
    total[0] = 0
    for j in range(1, nb + 1):
        for i in range(j):
            if count[i, j - 1] and total[i] < INF:
                even = 40 * ((edges[j] - edges[i]) / length) ** 2 + (30 if edges[j] - edges[i] < 12 else 0)
                t = total[i] + 1000 * count[i, j - 1] + cost[i] + even
                if t < total[j]:
                    total[j], back[j] = t, i
    if total[nb] >= INF:
        raise ValueError("The model can't be cut into pieces that fit this build volume: make it smaller, or check the size")
    marks, j = [nb], nb
    while j > 0:
        j = int(back[j])
        marks.append(j)
    marks = marks[::-1]
    if opts.print_pose != "flat":           # the pieces stand on these cuts
        marks = _past_tips(g, A[:, 0], edges, marks, count, cost)
    slabs = []
    for i, j in zip(marks[:-1], marks[1:]):
        w, h = schemes[pick[i, j - 1]]
        slabs.append(Slab(edges[i], edges[j], tuple(mid[1] + np.array(w)), tuple(mid[2] + np.array(h))))
    pieces = int(sum(count[i, j - 1] for i, j in zip(marks[:-1], marks[1:])))
    if pieces > MAX_PIECES:
        raise ValueError(f"This would take {pieces} pieces: make the print smaller, or pick a bigger printer")
    if pieces == 1:
        return None
    log(f"  cutting the hull into {pieces} pieces to fit {opts.bed_w_mm:g} x {opts.bed_d_mm:g} x {opts.bed_h_mm:g} mm")
    return Cuts(A, slabs, axes @ turn.T @ np.array([0, 0, 1.0]))


SHIFT = 0.05                # how far a cut moves along the ship for a small part's sake, as a share of the length
TIP_REACH = 25.0            # what goes on for more than this many mm is no tip but a part of its own


def _past_tips(g, along: np.ndarray, edges: np.ndarray, marks: list[int], count: np.ndarray, cost: np.ndarray) -> list[int]:
    """Move each cut to the nearest place where it takes no tip off anything, like the end
    of a gun that reaches just past it. A piece can't stand flat on its cut with somebody
    else's tip on it, so that would come out as a loose part. count: the pieces from one
    edge to another (0: they don't fit), cost: what a cut costs at each edge."""
    most = int(SHIFT * (len(edges) - 1))
    marks = list(marks)
    for m in range(1, len(marks) - 1):
        before, now, after = marks[m - 1:m + 2]
        places = [k for k in range(max(before + 1, now - most), min(after, now + most + 1))
                  if cost[k] <= cost[now] + 1 and 0 < count[before, k - 1] <= count[before, now - 1]
                  and 0 < count[k, after - 1] <= count[now, after - 1]]
        tips = _tips(g, along, edges[places], edges[before], edges[after])
        marks[m] = min(zip(tips, places), key=lambda t: (t[0], abs(t[1] - now), abs(2 * t[1] - before - after)))[1]
    return marks


def _tips(g, along: np.ndarray, places: np.ndarray, lo: float, hi: float) -> list[int]:
    """How many tips a cut across the grid would take off at each of these places. lo, hi:
    where the next cuts are."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lo, hi = max(lo, places[0] - TIP_REACH), min(hi, places[-1] + TIP_REACH)
    solid, where, size = _between(g, along, lo, hi)
    # The parts between one place and the next, and which of them touch. Slices that aren't
    # next to each other can be told apart in one go.
    piece = np.searchsorted(places, where).astype(np.int8)
    label, n = np.zeros(solid.shape, np.int32), 0
    for odd in (0, 1):
        some, k = ndimage.label(solid & (piece % 2 == odd))
        label += np.where(some > 0, some + n, 0).astype(np.int32)
        n += k
    if not n:
        return [0] * len(places)
    ids = np.arange(1, n + 1)
    first, last = ndimage.minimum(where, label, ids), ndimage.maximum(where, label, ids)
    piece, cells = ndimage.maximum(piece, label, ids).astype(int), np.bincount(label.ravel(), minlength=n + 1)[1:]
    links = []
    for ax in range(3):
        a, b = np.moveaxis(label, ax, 0)[:-1].ravel(), np.moveaxis(label, ax, 0)[1:].ravel()
        on = (a > 0) & (b > 0) & (a != b)
        links.append(np.unique(np.stack([a[on], b[on]], axis=1), axis=0) - 1)
    links = np.concatenate(links)
    out = []
    for k, at in enumerate(places):
        same = (piece[links[:, 0]] <= k) == (piece[links[:, 1]] <= k)       # not across the cut
        a, b = links[same].T
        parts, of = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
        found = 0
        for side, near, far, end in ((piece <= k, at - last, at - first, at - lo), (piece > k, first - at, last - at, hi - at)):
            close, deep, big = np.full(parts, np.inf), np.zeros(parts), np.zeros(parts)
            np.minimum.at(close, of[side], near[side])
            np.maximum.at(deep, of[side], far[side])
            np.add.at(big, of[side], cells[side])
            tip = (close < 1.5 * size) & (deep > 0.4 * size) & (deep < end - 1.5 * size) & (big * size ** 3 > 2)
            tip[np.argmax(big)] = False
            found += int(tip.sum())
        out.append(found)
    return out


def _between(g, along: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, float]:
    """The part of the grid between two places along a direction, in cells of about 0.8 mm:
    (which are filled, how far along each one is, their size)."""
    ends = [np.sort((g.origin[i] + np.array([0, g.shape[i]]) * g.pitch) * along[i]) for i in range(3)]
    box = []
    for i in range(3):          # no more of each axis than can be in there
        line = (g.origin[i] + (np.arange(g.shape[i]) + 0.5) * g.pitch) * along[i]
        rest = sum(ends[j] for j in range(3) if j != i)
        on = np.nonzero((line + rest[1] >= lo) & (line + rest[0] <= hi))[0]
        box.append(slice(on[0], on[-1] + 1) if len(on) else slice(0, 0))
    v = g.v[tuple(box)]
    q = max(1, round(0.8 / g.pitch), math.ceil((v.size / 2e7) ** (1 / 3)))
    v = np.pad(v, [(0, -n % q) for n in v.shape])
    n = [k // q for k in v.shape]
    solid = v.reshape(n[0], q, n[1], q, n[2], q).any(axis=(1, 3, 5))
    x, y, z = [((g.origin[i] + (box[i].start + (np.arange(n[i]) + 0.5) * q) * g.pitch) * along[i]).astype(np.float32) for i in range(3)]
    where = x[:, None, None] + y[None, :, None] + z[None, None, :]
    return solid & (where > lo) & (where < hi), where, g.pitch * q


def _reach(pts: np.ndarray) -> np.ndarray:
    """Points on the plate -> how far they go in each of DIRS directions, then up and down."""
    return np.concatenate([(pts[:, :2] @ np.stack([np.cos(_ANG), np.sin(_ANG)])).max(axis=0),
                           [pts[:, 2].max(), -pts[:, 2].min()]])


# a hull piece is turned over when that leaves less than this share of the trouble
TURN_OVER = 0.7


def turn_over(g, cuts: Cuts) -> None:
    """Which pieces print the other way up. In the chosen direction one piece of a cut starts
    on its flat cut face and the other one on whatever the hull ends in: a rear half printed
    nose up would stand on its engines, on a few square millimeters, with supports under all
    the rest. Turned over, it stands on the cut as well. That takes the same room and leaves
    the layers along the ship as they are. The left and the right piece go the same way."""
    q = max(1, int(round(max(g.shape) / 220)))
    pts = g.origin + (np.argwhere(g.v[q // 2::q, q // 2::q, q // 2::q]) * q + q // 2 + 0.5) * g.pitch
    cell = cuts.locate(pts)
    frame = np.stack([np.cross(cuts.axes[:, 1], cuts.up), cuts.axes[:, 1], cuts.up])
    at = pts @ frame.T
    # slanted to the grid, cells have to be this much bigger so none of them is missed
    size = g.pitch * q * (1.0 if np.abs(frame).max(axis=1).min() > 0.999 else 1.75)
    pairs: dict[tuple, list[int]] = {}
    for k, (i, a, b) in enumerate(cuts.cells()):
        pairs.setdefault((i, min(a, len(cuts.slabs[i].wide) - a), b), []).append(k)
    for pair in pairs.values():
        if cuts.ends(pair[0])[1 if cuts.stands_up(pair[0]) else 0] is None:
            continue                # its upper end isn't a cut: there's nothing better to stand on
        as_is = over = 0.0
        for k in pair:
            c = at[cell == k]
            if not len(c):
                continue
            c = np.floor((c - c.min(axis=0)) / size + 0.01).astype(int)
            solid = np.zeros(c.max(axis=0) + 1, bool)
            solid[tuple(c.T)] = True
            as_is += _trouble(solid, size)
            over += _trouble(solid[:, :, ::-1], size)
        if over < TURN_OVER * as_is:
            cuts.turned.update(pair)


def _trouble(solid: np.ndarray, size: float) -> float:
    """What makes a piece hard to print this way up (its cells, the third axis up), in mm2:
    the area that hangs over, the supports below it, and a foot that is small for the rest."""
    from scipy import ndimage
    around = ndimage.generate_binary_structure(2, 2)
    held = np.zeros(solid.shape[:2], bool)
    hangs = supports = 0
    for z in range(solid.shape[2] - 1, 0, -1):
        layer, under = solid[:, :, z], solid[:, :, z - 1]
        free = layer & ~ndimage.binary_dilation(under, around)
        hangs += int(free.sum())
        held = (held | free) & ~under           # a support goes on down to the next solid
        supports += int(held.sum())
    foot, shadow = int(solid[:, :, 0].sum()), int(solid.any(axis=2).sum())
    return size ** 2 * (hangs + supports * size / 20 + 2 * max(0.0, 0.25 * shadow - foot))


def find_strays(g, cuts: Cuts, opts, axes: np.ndarray, tower: float) -> None:
    """A cut across a wing root can leave the wing's tip on its own. A tip that small stays
    on the piece it grows from when that piece still fits the plate: no loose bit to glue.
    Unless that piece stands on the cut, which the tip would keep off the plate."""
    from scipy import ndimage
    bed = np.array([opts.bed_w_mm, opts.bed_d_mm, opts.bed_h_mm], float) - np.array([2 * BED_MARGIN, 2 * BED_MARGIN, 1.0])
    to_bed = pose_rotation(opts.print_pose) @ axes.T
    q = max(1, int(round(max(g.shape) / 220)))
    v = g.v[q // 2::q, q // 2::q, q // 2::q]
    step = g.pitch * q
    at = np.argwhere(v)
    world = g.origin + (at * q + q // 2 + 0.5) * g.pitch
    cell = np.full(v.shape, -1, int)
    cell[tuple(at.T)] = cuts.locate(world)
    comps = []                                    # (cell, voxels)
    for k in np.unique(cell[cell >= 0]):
        lab, _ = ndimage.label(cell == k)
        sizes = np.bincount(lab.ravel())[1:]
        comps.append((int(k), lab, sizes))
    main = {k: int(np.argmax(sizes)) + 1 for k, _, sizes in comps}
    reach = {k: _reach((g.origin + (np.argwhere(lab == main[k]) * q + q // 2 + 0.5) * g.pitch) @ to_bed.T) for k, lab, _ in comps}
    labs = {k: lab for k, lab, _ in comps}
    for k, lab, sizes in comps:
        for n, size in enumerate(sizes, start=1):
            if n == main[k] or size > 0.03 * sizes.max():
                continue
            bit = lab == n
            around = ndimage.binary_dilation(bit) & ~bit
            near = cell[around & (cell >= 0) & (cell != k)]
            if not len(near):
                continue
            home = int(np.bincount(near).argmax())
            if not (around & (labs[home] == main[home])).any():
                continue
            pts = g.origin + (np.argwhere(bit) * q + q // 2 + 0.5) * g.pitch
            if cuts.below(home, pts):
                continue
            both = np.maximum(reach[home], _reach(pts @ to_bed.T))
            pad = step * 0.9
            if _fits(both[None, :DIRS] + pad, both[None, DIRS] + both[None, DIRS + 1] + 2 * pad, bed, tower)[0]:
                reach[home] = both
                cuts.strays.append((pts.min(axis=0) - 1.5 * step, pts.max(axis=0) + 1.5 * step, k, home))


def plan_pins(g, cuts: Cuts, keep_out: list, wall: float) -> None:
    """Pin holes on every cut face, mirrored left and right where the hull allows it."""
    A = cuts.axes
    planes = [(0, s.hi, -1e9, 1e9) for s in cuts.slabs[:-1]]
    for s in cuts.slabs:
        planes += [(1, w, s.lo, s.hi) for w in s.wide] + [(2, h, s.lo, s.hi) for h in s.high]
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * (np.array(g.shape) * g.pitch) + g.origin
    span = corners @ A
    lo, hi = span.min(axis=0), span.max(axis=0)
    step = max(0.4, g.pitch)
    middle = float((cuts.axes[:, 1] @ (g.origin + np.array(g.shape) * g.pitch / 2)))
    for ax, at, s_lo, s_hi in planes:
        others = [k for k in range(3) if k != ax]
        lines = []
        for k in others:
            a, b = lo[k], hi[k]
            if k == 0:
                a, b = max(a, s_lo), min(b, s_hi)
            if k == 1:      # a lattice symmetric about the centerline
                n = int(math.ceil(max(b - middle, middle - a) / step))
                lines.append(middle + np.arange(-n, n + 1) * step)
            else:
                lines.append(np.arange(a + step / 2, b, step))
        U, V = np.meshgrid(*lines, indexing="ij")
        grid = np.zeros((*U.shape, 3))
        grid[..., ax], grid[..., others[0]], grid[..., others[1]] = at, U, V
        world = grid @ A.T
        n = A[:, ax]

        def solid(offset):
            i = np.floor((world + n * offset - g.origin) / g.pitch).astype(int)
            ok = ((i >= 0) & (i < np.array(g.shape))).all(axis=-1)
            i = np.where(ok[..., None], i, 0)
            return g.v[i[..., 0], i[..., 1], i[..., 2]] & ok

        face = solid(-0.6) & solid(0.6)
        if not face.any():
            continue
        flat = world.reshape(-1, 3)
        side = [cuts.locate(flat + n * d).reshape(U.shape) for d in (-0.5, 0.5)]
        pair = side[0] * 100_000 + side[1]
        taken = np.zeros(U.shape, bool)
        for point, radius in keep_out:
            taken |= np.linalg.norm(world - point, axis=-1) < radius
        for a, b, k, home in cuts.strays:       # these stay whole across the cut
            taken |= ((world >= a) & (world <= b)).all(axis=-1) & ((pair == k * 100_000 + home) | (pair == home * 100_000 + k))
        for pr in np.unique(pair[face]):
            _pins_on_face(cuts, solid, face & (pair == pr), taken, world, n, step, 1 if ax != 1 else None, others, middle, grid, wall)


def _pins_on_face(cuts, solid, region, taken, world, n, step, width_axis, others, middle, grid, wall) -> None:
    from scipy import ndimage
    lab, count = ndimage.label(region)
    deep: dict[float, np.ndarray] = {}
    ridge = _ridge(n, cuts.up, cuts.axes)
    roof = np.array([ridge @ cuts.axes[:, k] for k in others])

    def through(depth):
        if depth not in deep:
            m = np.ones(region.shape, bool)
            for d in np.arange(0.6, depth + 0.9, 1.0):
                m &= solid(d) & solid(-d)
            deep[depth] = m
        return deep[depth]

    for k in range(1, count + 1):
        comp = lab == k
        if comp.sum() * step * step < 6.0:
            continue
        size = np.ptp(np.argwhere(comp), axis=0) * step
        single = None
        done = False
        for r in (*PIN_RADII, FILAMENT_R):
            depth = min(14.0, max(5.0, 3.2 * r)) if r > FILAMENT_R else 5.0
            R, around = (r + PIN_GAP, max(PIN_WALL, wall)) if r > FILAMENT_R else (r + FILAMENT_GAP, wall)
            free = comp & through(depth) & ~taken
            room = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * step
            ok = (room >= R + around) & _ridge_fits(room, R, wall, roof, step)
            if not ok.any():
                continue
            picks = _spread(ok, room, grid, others, width_axis, middle, step, far=4 * r + 2,
                            most=4 if size.max() > 110 and size.min() > 40 else 2)
            pins = [Pin(world[tuple(i)], n, r, depth + 0.5, depth + 0.5, ridges=(ridge, ridge), cones=(R - CONE_TIP,) * 2)
                    for i in picks]
            if len(pins) >= 2:
                cuts.pins += pins
                done = True
                break
            single = single or pins
        if not done and single:
            cuts.pins += single


def _spread(ok, room, grid, others, width_axis, middle, step: float, far: float, most: int) -> list:
    """Up to `most` spots, apart from each other but where the hull is thick, as mirrored
    pairs when the face crosses the centerline."""
    ij = np.argwhere(ok)
    thick = 2.5 * np.minimum(room[ok], 12.0)
    if width_axis is not None and width_axis in others:
        d = others.index(width_axis)            # this lattice direction runs across the ship
        w = np.abs(grid[ij[:, 0], ij[:, 1], 1] - middle)
        flip = ij.copy()
        flip[:, d] = ok.shape[d] - 1 - ij[:, d]
        both = ok[flip[:, 0], flip[:, 1]] & (grid[ij[:, 0], ij[:, 1], 1] > middle) & (2 * w >= far)
        if both.any():
            # well apart, but halfway up the face rather than in a corner of it
            o = 1 - d
            up = ij[:, o] * step
            score = np.where(both, np.minimum(w, 40.0) + thick - 0.5 * np.abs(up - np.median(up)), -1e9)
            b = int(np.argmax(score))
            out = [ij[b], flip[b]]
            if most >= 4:
                gap = np.minimum(np.linalg.norm((ij - ij[b]) * step, axis=1), np.linalg.norm((ij - flip[b]) * step, axis=1))
                more = np.where(both & (gap >= 2 * far), np.minimum(gap, 60.0) + thick, -1e9)
                b2 = int(np.argmax(more))
                if more[b2] > 0:
                    out += [ij[b2], flip[b2]]
            return out
    a = int(np.argmax(thick))
    gap = np.linalg.norm((ij - ij[a]) * step, axis=1)
    b = int(np.argmax(np.where(gap >= far, np.minimum(gap, 60.0) + thick, -1e9)))
    return [ij[a], ij[b]] if gap[b] >= far else [ij[a]]


# --- cutting the finished mesh ---------------------------------------------------

@dataclass
class Piece:
    name: str
    kind: str                       # hull | item | pin | stand
    mesh: trimesh.Trimesh
    paint: np.ndarray | None        # filament per face (1-based), None = unpainted
    turn: np.ndarray                # display position -> the way it prints
    group: int = 0                  # hull pieces and their loose ends: which one it is, from 1


def _solid(vertices, faces, ids: bool = False):
    from manifold3d import Error, Manifold, Mesh64
    kw = {}
    if ids:         # a number of its own, or what cuts it would count as part of it
        kw = {"face_id": np.arange(len(faces), dtype=np.uint64), "run_index": np.array([0, 3 * len(faces)], np.uint64),
              "run_original_id": np.array([Manifold.reserve_ids(1)], np.uint32)}
    m = Manifold(Mesh64(np.ascontiguousarray(vertices, np.float64), np.ascontiguousarray(faces, np.uint64), **kw))
    if m.status() != Error.NoError:
        raise ValueError(f"mesh is not closed ({m.status()})")
    return m


def model_solid(mesh: trimesh.Trimesh):
    """The finished model as a solid that remembers its triangles through cuts."""
    for attempt in range(2):
        try:
            m = _solid(mesh.vertices, mesh.faces, ids=True)
            break
        except ValueError:
            if attempt:
                raise ValueError("The model's surface isn't closed, so it can't be cut into pieces. "
                                 "Try a slightly different size or detail") from None
            mesh = _close(mesh)
    if m.volume() < 0:
        raise ValueError("The model's surface is inside out, so it can't be cut into pieces")
    return m, m.to_mesh64().run_original_id[0] if m.num_tri() else 0


def _close(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Split vertices where separate fans of triangles only touch, a common reason a
    closed mesh is not a clean solid. Face order is kept."""
    comps = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    key = np.asarray(mesh.faces, np.int64) + comps[:, None].astype(np.int64) * len(mesh.vertices)
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    return trimesh.Trimesh(np.asarray(mesh.vertices)[uniq % len(mesh.vertices)], inv.reshape(-1, 3), process=False)


def _back(m, model_id: int, labels: np.ndarray | None, level: list[tuple] = []):
    """A cut solid as (mesh, filament per face). level: the flat cuts that print level with
    the plate, as (direction across it, how far along that it is)."""
    out = m.to_mesh64()
    mesh = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts, np.int64), process=False)
    if labels is None:
        return mesh, None
    paint = np.zeros(len(mesh.faces), np.int32)
    runs, ids = np.asarray(out.run_index, np.int64) // 3, np.asarray(out.run_original_id)
    for a, b, i in zip(runs[:-1], runs[1:], ids):
        if i == model_id:
            paint[a:b] = labels[np.asarray(out.face_id[a:b], np.int64)]
    for n, at in level:
        mesh, paint = cutfaces.rim(mesh, paint, n, at)
    return mesh, cutfaces.fill(mesh, paint)


@dataclass
class Plan:
    opts: object
    axes: np.ndarray
    joints: list[Joint] = field(default_factory=list)
    dropped: list[Joint] = field(default_factory=list)     # left out of the print
    kept: list[tuple[str, str]] = field(default_factory=list)   # (label, why it stays on)
    cuts: Cuts | None = None

    def hull(self, g) -> np.ndarray:
        """The model's voxels without the items that come off and the filler around them."""
        v = g.v.copy()
        for j in self.joints + self.dropped:
            v[j.box] &= ~(j.mask | j.gap)
        return v

    @property
    def pins(self) -> list[Pin]:
        return [p for j in self.joints for p in j.pins] + (self.cuts.pins if self.cuts else [])


# what's left hanging free under this share of the hull once the items are off is debris
SCRAP_SHARE = 0.0005
TIP_MM3 = 25.0          # but not the end of something a cut went through
SMALL_MM3 = 1000.0      # which prints with the items up to this size


def _tidy_scraps(plan: Plan, g) -> None:
    """Bits that only hung on an item (a cable, a cover, the lowest edge of a turret) would
    float free once it is off. They go with the item when they lie on its side of the cut,
    and are dropped otherwise, as are crumbs."""
    from scipy import ndimage
    joints = plan.joints + plan.dropped
    if not joints:
        return
    labels, n = ndimage.label(plan.hull(g))
    if n < 2:
        return
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = int(np.argmax(sizes))
    for lab, box in enumerate(ndimage.find_objects(labels), start=1):
        if lab == main or box is None:
            continue
        wide = tuple(slice(max(0, s.start - 1), min(n_, s.stop + 1)) for s, n_ in zip(box, g.shape))
        bit = labels[wide] == lab
        touch = ndimage.binary_dilation(bit)
        best = None
        for j in joints:
            m = np.zeros(bit.shape, bool)
            lo = [max(a.start, b.start) for a, b in zip(wide, j.box)]
            hi = [min(a.stop, b.stop) for a, b in zip(wide, j.box)]
            if any(a >= b for a, b in zip(lo, hi)):
                continue
            here = tuple(slice(a - w.start, b - w.start) for a, b, w in zip(lo, hi, wide))
            there = tuple(slice(a - w.start, b - w.start) for a, b, w in zip(lo, hi, j.box))
            m[here] = j.mask[there]
            count = int((m & touch).sum())
            if count and (best is None or count > best[0]):
                best = (count, j)
        at = np.argwhere(bit)
        if best is not None:
            j = best[1]
            out = (g.origin + (at + [s.start for s in wide] + np.array(0.5)) * g.pitch) @ j.axis >= j.offset
            if out.mean() > 0.8:
                box = tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(wide, j.box))
                here = tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(j.box, box))
                mask, gap, left = np.zeros((3, *[s.stop - s.start for s in box]), bool)
                mask[here], gap[here], left[here] = j.mask, j.gap, j.left
                if j.raised is not None:
                    raised = np.zeros(mask.shape, bool)
                    raised[here] = j.raised
                    j.raised = raised
                x = at[out] + [a.start - b.start for a, b in zip(wide, box)]
                mask[x[:, 0], x[:, 1], x[:, 2]] = True
                j.box, j.mask, j.gap, j.left = box, mask, gap & ~mask, left & ~mask
                continue
        # an edge under the cut that is on nothing but the item, or a crumb
        if sizes[lab] < max(SCRAP_SHARE * sizes[main], 0.1 * best[1].mask.sum() if best is not None else 0):
            g.v[wide] &= ~bit


def _twin(item: dict, items: list[dict], axes: np.ndarray) -> dict | None:
    """The same kind of item at the mirrored spot across the ship's centerline."""
    def middle(i):
        lo = np.min([m.bounds[0] for _, m in i["parts"]], axis=0)
        hi = np.max([m.bounds[1] for _, m in i["parts"]], axis=0)
        return axes.T @ ((lo + hi) / 2), float(np.linalg.norm(hi - lo))
    at, size = middle(item)
    for other in items:
        if other is item or other["kind"] != item["kind"]:
            continue
        o, _ = middle(other)
        if np.linalg.norm(at * (1, -1, 1) - o) < 0.3 * size and abs(at[1]) > 0.1 * size:
            return other
    return None


def _alike(g, parts, pair: list[dict], found: dict, axes: np.ndarray, turn: np.ndarray, opts) -> None:
    """Cut two guns that aren't each other's mirror image, and that come off the same way at the same distance from the middle,
    with the same pins, or one would be thicker than the other. As they were when that can't be,
    or when it would cut a gun in a worse place."""
    both = [found[i["id"]][0] for i in pair]
    r = min(j.pin.r for j in both)
    for model in sorted(both, key=lambda j: j.cost)[:1]:
        now = [find_joint(g, parts, i, axes, turn, opts, way=j.axis, like=(model.offset, r))[0] for i, j in zip(pair, both)]
        if None in now or abs(now[0].offset - now[1].offset) > 2 * g.pitch + 1e-3:
            continue
        if now[0].pin.r != now[1].pin.r:
            r = min(j.pin.r for j in now)
            now = [find_joint(g, parts, i, axes, turn, opts, way=j.axis, like=(model.offset, r))[0] for i, j in zip(pair, both)]
        if None not in now and all(j.pin.r * len(j.pins) ** 0.5 >= 0.7 * k.pin.r * len(k.pins) ** 0.5 and j.pin.boss <= k.pin.boss
                                   for j, k in zip(now, both)):
            if (now[0].axis @ now[0].down > 0.7) != (now[1].axis @ now[1].down > 0.7) and abs(now[0].axis @ now[0].down) > 0.7 \
                    and abs(now[1].axis @ now[1].down) > 0.7:       # and on the plate the same way
                now[1].down = now[1].axis * np.sign(now[0].axis @ now[0].down)
            for i, j in zip(pair, now):
                found[i["id"]] = j, ""
            return


def _fits_plate(j: Joint, pitch: float, opts) -> bool:
    """Whether an item fits the plate the way it prints, beside a prime tower."""
    from .bambu import TOWER_MM
    at = np.argwhere(j.mask & ~_eroded(j.mask)) * pitch @ _face_down(j.down).T
    w, d, h = np.ptp(at, axis=0) + pitch
    W, D = opts.bed_w_mm - 2 * BED_MARGIN, opts.bed_d_mm - 2 * BED_MARGIN
    return bool(h < opts.bed_h_mm and max(w, d) <= W and min(w, d) <= D - (TOWER_MM if opts.paint_colors > 1 else 0))


def _eroded(v: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return ndimage.binary_erosion(v)


def _same_way(g, parts, pair: list[dict], found: dict, axes: np.ndarray, turn: np.ndarray, opts) -> bool:
    """Make the two of a pair come off the same way, the one that suits both of them best;
    False when there is none."""
    def mirrored(v):
        return v - 2 * (v @ axes[:, 1]) * axes[:, 1]
    a, b = [found[i["id"]][0] for i in pair]
    if mirrored(a.axis) @ b.axis > 0.97:
        if pair[0]["kind"] == "gun" and (abs(a.offset - b.offset) > g.pitch or a.pin.r != b.pin.r or bool(a.second) != bool(b.second)):
            _alike(g, parts, pair, found, axes, turn, opts)
        return True
    one, other = [find_joint(g, parts, i, axes, turn, opts, way=mirrored(j.axis))[0] for i, j in ((pair[0], b), (pair[1], a))]
    ways = [w for w in ((one, b), (a, other)) if None not in w]
    if ways:
        for i, j in zip(pair, min(ways, key=lambda w: w[0].cost + w[1].cost)):
            found[i["id"]] = j, ""
    return bool(ways)


def _find_joints(g, parts, items: list[dict], axes: np.ndarray, turn: np.ndarray, opts) -> dict:
    """item id -> (its joint, "") or (None, why there is none), alike on both sides of the ship."""
    found = {}
    for item in items:          # left and right together first
        twin = _twin(item, items, axes) if item["kind"] in ("engine", "gun") else None
        if item["id"] in found or twin is None or twin["id"] in found:
            continue
        both, why = find_pair(g, parts, [item, twin], axes, turn, opts)
        if both or item["kind"] == "engine":
            found[item["id"]], found[twin["id"]] = [(j, why) for j in both or (None, None)]
    made = set(found)
    for item in items:
        if item["id"] not in found:
            found[item["id"]] = find_joint(g, parts, item, axes, turn, opts)
    for item in items:
        j = found[item["id"]][0]
        if j and item["kind"] == "engine" and opts.fit_printer and not _fits_plate(j, g.pitch, opts):
            found[item["id"]] = None, "it is bigger than the plate"
    for item in items:
        twin = _twin(item, items, axes)
        if twin is None or item["id"] in made or items.index(twin) < items.index(item) \
                or not (found[item["id"]][0] and found[twin["id"]][0]):
            continue
        if not _same_way(g, parts, [item, twin], found, axes, turn, opts) and item["kind"] in PAIRED:
            for i in (item, twin):
                if opts.item_choices.get(i["id"], "auto") == "auto":
                    found[i["id"]] = None, "it can't come off the same way on both sides"
    return found


def _without_guests(g, parts, engines: list[dict], found: dict):
    """The model as (grid, parts) without what sits on the engines and comes off them. A gun
    that can't come off stays part of its engine."""
    on = {id(m): e for e in engines for _, m in e["parts"]}
    names = {e["id"]: e for e in engines}
    guests, gone = [], set()
    for name, m in parts:
        tag, engine = m.metadata.get("item"), m.metadata.get("engine")
        if id(m) in on or not tag or not engine or engine[0] not in names or tag[0] not in found:
            continue
        j = found[tag[0]][0]
        if j is None:
            names[engine[0]]["parts"].append((name, m))
        else:
            gone.add(id(m))
            if not any(j is k for k in guests):
                guests.append(j)
    if not guests:
        return g, parts
    rest = copy.copy(g)
    rest.v = g.v.copy()
    for j in guests:
        rest.v[j.box] &= ~(j.mask | j.gap)
    return rest, [(n, m) for n, m in parts if id(m) not in gone]


def _host(j: Joint, engines: list, g) -> Joint | None:
    """The engine an item's pin goes into."""
    for e in engines:
        if e is not None:
            deep = j.pin.at - j.axis * np.array([[1.0], [2.0]]) * max(1.0, g.pitch)
            if _in_cells(e.mask, g.origin + np.array([s.start for s in e.box]) * g.pitch, g.pitch, deep).any():
                return e
    return None


def plan_items(g, parts, opts, file_turn: np.ndarray, log=print) -> Plan:
    """Decide where each item that should come off leaves the hull."""
    plan = Plan(opts, ship_axes(opts))
    turn = plan.axes @ file_turn
    items = [i for i in items_of(parts).values() if choice(i, opts) != "keep"]
    engines = [i for i in items if i["kind"] == "engine"]
    found = _find_joints(g, parts, [i for i in items if i not in engines], plan.axes, turn, opts)
    if engines:             # what sits on them is off by then
        rest, others = _without_guests(g, parts, engines, found)
        found.update(_find_joints(rest, others, engines, plan.axes, turn, opts))
        for j, _ in found.values():
            if j and j.item["kind"] != "engine":
                j.host = _host(j, [found[e["id"]][0] for e in engines if choice(e, opts) == "separate"], g)
    for item in items:
        c, (j, why) = choice(item, opts), found[item["id"]]
        # racks and gear come in pairs: when one side can't come off, neither does the other
        if j is not None and item["kind"] in PAIRED and opts.item_choices.get(item["id"], "auto") == "auto":
            twin = _twin(item, items, plan.axes)
            if twin is not None and found[twin["id"]][0] is None:
                j, why = None, f"{twin['label']} can't come off, so the pair stays"
        if j is None:
            if "shows" not in why and ("inside" not in why or item["kind"] in ("gun", "turret")):
                plan.kept.append((item["label"], why))
                log(f"  {item['label']} stays on the hull: {why}")
            continue
        (plan.dropped if c == "remove" else plan.joints).append(j)
    for j in plan.joints + plan.dropped:
        if j.host is not None and not any(j.host is k for k in plan.joints):
            j.host = None
    _tidy_scraps(plan, g)
    if plan.joints:
        log(f"  {len(plan.joints)} item(s) print separately: {', '.join(j.item['label'] for j in plan.joints)}")
    return plan


def add_cuts(plan: Plan, hull, posts, tower: float, log=print) -> None:
    """Cut the hull (its grid, without the items) to fit the printer, away from the stand's
    posts [(x, y, z, r, depth)] and the items' pins."""
    if not plan.opts.fit_printer:
        return
    keep = [(np.array([x, y, z + d / 2]), max(r, d / 2) + 3.0) for x, y, z, r, d in posts]
    keep += [(p.at, max(p.r + 2, p.down) + 2.0) for j in plan.joints for p in j.pins]
    plan.cuts = plan_cuts(hull, plan.opts, plan.axes, keep, tower, log)
    if plan.cuts:
        turn_over(hull, plan.cuts)
        if plan.cuts.turned:
            log(f"  {len(plan.cuts.turned)} of them print the other way up, to stand on their flat cut")
        find_strays(hull, plan.cuts, plan.opts, plan.axes, tower)
        plan_pins(hull, plan.cuts, keep, pin_wall(plan.opts))


def solid_around_pins(plan: Plan, g, wall_mm: float) -> np.ndarray:
    """Voxels to keep solid in a hollow print, so pin holes have walls."""
    keep = np.zeros(g.shape, bool)
    for pin in plan.pins:
        R = _ridge_reach(pin.bore(FILAMENT_GAP)) + pin_wall(plan.opts) + wall_mm
        ends = np.array([pin.at - pin.axis * (pin.down + wall_mm + 1), pin.at + pin.axis * (pin.up + wall_mm + 1)])
        a = np.maximum(np.floor((ends.min(axis=0) - R - g.origin) / g.pitch).astype(int), 0)
        b = np.minimum(np.ceil((ends.max(axis=0) + R - g.origin) / g.pitch).astype(int), np.array(g.shape))
        if (b <= a).any():
            continue
        x, y, z = [g.origin[i] + (np.arange(a[i], b[i]) + 0.5) * g.pitch - pin.at[i] for i in range(3)]
        along = pin.axis[0] * x[:, None, None] + pin.axis[1] * y[None, :, None] + pin.axis[2] * z[None, None, :]
        r2 = x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2 - along ** 2
        keep[tuple(slice(s, e) for s, e in zip(a, b))] |= (r2 < R * R) & (along > -(pin.down + wall_mm + 1)) \
            & (along < pin.up + wall_mm + 1)
    return keep


# --- a surface for each piece -------------------------------------------------------

@dataclass
class Shape:
    """What gets a surface and paint of its own: the hull, or an item that comes off it. Made
    from the whole model and cut afterwards, the hull under a turret would be the filler
    between the two, and the turret would only fit the way it sat."""
    grid: object
    joint: Joint | None = None                      # the item's; None: the hull
    cells: np.ndarray | None = None                 # the item's own, on its grid
    off: list = field(default_factory=list)         # hull: the shapes of what comes off
    past: np.ndarray | None = None      # cells over the flat cut, so its face comes out whole: they're cut off again

    def takes(self, part, points: np.ndarray) -> np.ndarray:
        """Which of these points on a part's surface belong to it."""
        if self.joint is None:
            out = np.ones(len(points), bool)
            for item in self.off:
                j, g = item.joint, item.grid
                out &= ~_in_cells(item.cells, g.origin, g.pitch, points)
                if id(part) in j.own:
                    out &= (points @ j.axis < j.offset) | _in_cells(j.left, item.corner, g.pitch, points)
            return out
        out = _in_cells(self.cells, self.grid.origin, self.grid.pitch, points)
        if id(part) in self.joint.own:          # the neck goes on under the cut
            out |= points @ self.joint.axis < self.joint.offset
        return out

    def triangles(self, part, size: float) -> np.ndarray:
        """A part's triangles as far as they belong to it, small ones (size, mm) along a cut."""
        tri = np.asarray(part.triangles, float)
        low, high = tri.min(axis=1), tri.max(axis=1)

        def reaches(g):
            return ((low <= g.origin + np.array(g.shape) * g.pitch) & (high >= g.origin)).all(axis=1)
        if self.joint is not None:
            ask, rest = reaches(self.grid), tri[:0]
        else:       # most of the hull is nowhere near what comes off
            ask = np.zeros(len(tri), bool)
            for item in self.off:
                ask |= reaches(item.grid) | (id(part) in item.joint.own)
            rest = tri[~ask]
        return np.concatenate([rest, finemesh.cut_out(tri[ask], lambda points: self.takes(part, points), size)])

    @property
    def corner(self) -> np.ndarray:
        """The first corner of the joint's box."""
        return self.grid.origin + (np.array(self.cells.shape) - self.joint.mask.shape) / 2 * self.grid.pitch


def _in_cells(mask: np.ndarray, corner, pitch: float, points: np.ndarray) -> np.ndarray:
    i = np.floor((points - corner) / pitch).astype(np.int64)
    ok = ((i >= 0) & (i < np.array(mask.shape))).all(axis=1)
    out = np.zeros(len(points), bool)
    i = i[ok]
    out[ok] = mask[i[:, 0], i[:, 1], i[:, 2]]
    return out


PAST = 4        # how many cells a shape goes on past its flat cut


def shapes(plan: Plan, g) -> list[Shape]:
    """The hull and the plan's items, each on a grid of its own (the hull on all of g)."""
    from scipy import ndimage

    from .printprep import JOIN_GAP_MM, JOIN_GAP_SHARE, connect_pieces
    joints = plan.joints + plan.dropped
    if not joints:
        return [Shape(g)]

    def join(grid):             # what only the filler held gets a strut again
        connect_pieces(grid, plan.opts.min_feature_mm, max(JOIN_GAP_MM, JOIN_GAP_SHARE * plan.opts.size_mm), lambda *_: None)
    hull = copy.copy(g)
    hull.v = plan.hull(g)
    join(hull)
    out = [Shape(hull)]
    rods, posts = list(g.add_local), []
    over = {id(hull): []}
    joints = sorted(joints, key=lambda j: j.host is not None)       # an engine before what sits on it
    home = {}
    pad = max(PAST, math.ceil(plan.opts.min_feature_mm / 2 / g.pitch)) + 2      # flat parts grow by up to that much
    for j in joints:
        first = np.array([s.start for s in j.box])
        part = copy.copy(g)
        cells = np.pad(j.mask, pad)
        part.v = cells.copy()
        part.shape = part.v.shape
        part.origin = g.origin + (first - pad) * g.pitch
        part.add_sdf, part.cut_sdf = [], []
        # an exact rod goes with whatever its middle is in
        middle = [_in_cells(j.mask, g.origin + first * g.pitch, g.pitch, (np.asarray(lo) + hi)[None] / 2)[0] for lo, hi, _ in rods]
        part.add_local = [r for r, on in zip(rods, middle) if on]
        rods = [r for r, on in zip(rods, middle) if not on]
        if j.host is not None:
            body, corner = home[id(j.host)]
        else:
            body, corner = hull, np.zeros(3, int)
        if j.pin.boss:              # a thicker neck around the pin, on both sides of the cut
            past = PAST * g.pitch
            wall = pin_wall(plan.opts)
            collar, ring = _post(j.pin, -past, j.pin.up + wall, wall), _post(j.pin, -j.pin.down - wall, past, wall)
            part.add_local.append(collar)
            if body is hull:
                posts.append(ring)
            else:
                body.add_local.append(ring)
            at = np.argwhere(np.ones(cells.shape, bool)).reshape(*cells.shape, 3)
            at = part.origin + (at + 0.5) * g.pitch
            above = at @ j.axis > j.offset
            cells |= (collar[2](at[..., 0], at[..., 1], at[..., 2]) < 0) & above
            part.v |= cells
            i = np.argwhere((ring[2](at[..., 0], at[..., 1], at[..., 2]) < 0) & ~above) + first - pad - corner
            i = i[((i >= 0) & (i < np.array(body.v.shape))).all(axis=1)]
            body.v[i[:, 0], i[:, 1], i[:, 2]] = True
        join(part)
        # from the layer on the cut, both shapes go on a little way past it
        at = np.argwhere(cells)
        at = at[(part.origin + (at + 0.5) * g.pitch) @ j.axis - j.offset < 1.2 * g.pitch]
        layer = np.zeros(cells.shape, bool)
        layer[tuple(at.T)] = True
        base = _passes(layer, -j.axis, 1.0) & _crop(body.v, first - pad - corner, cells.shape)
        up = np.argwhere(_passes(base, j.axis, PAST + 2.0) & ~base) + first - pad - corner
        over[id(body)].append(up[((up >= 0) & (up < np.array(body.v.shape))).all(axis=1)])
        home[id(j)], over[id(part)] = (part, first - pad), []
        out.append(Shape(part, j, cells, past=np.argwhere(_passes(layer, -j.axis, PAST + 0.5) & ~cells)))
        if j.raised is not None:        # true to its surface there, so nothing more goes on over it
            raised = np.pad(j.raised, pad)
            part.v |= raised
            near = _passes(ndimage.binary_dilation(raised, iterations=2), -j.axis, PAST + 0.5)
            c = out[-1].past
            out[-1].past = c[~near[tuple(c.T)]]
        out[0].off.append(out[-1])
    hull.add_local = rods + posts
    for shape in out:
        shape.past = np.vstack([shape.past] * (shape.past is not None) + over[id(shape.grid)] + [np.zeros((0, 3), int)]).astype(int)
    # in the order of the plan's items
    order = {id(j): n for n, j in enumerate(plan.joints + plan.dropped)}
    return out[:1] + sorted(out[1:], key=lambda shape: order[id(shape.joint)])


def _post(pin: Pin, lo: float, hi: float, wall: float) -> tuple:
    """A round post around a pin's hole from lo to hi along its axis, as one of a grid's exact
    shapes: (corners, distances)."""
    R = _ridge_reach(pin.bore(FILAMENT_GAP)) + wall
    ends = np.array([pin.at + pin.axis * lo, pin.at + pin.axis * hi])

    def distance(X, Y, z):
        x, y, z = X - pin.at[0], Y - pin.at[1], z - pin.at[2]
        h = pin.axis[0] * x + pin.axis[1] * y + pin.axis[2] * z
        r = np.sqrt(np.maximum(0.0, x * x + y * y + z * z - h * h))
        return np.maximum(r - R, np.maximum(h - hi, lo - h))
    return ends.min(axis=0) - R - 1, ends.max(axis=0) + R + 1, distance


def _crop(v: np.ndarray, first: np.ndarray, shape) -> np.ndarray:
    """A box of a bool grid, empty where it reaches past the grid."""
    out = np.zeros(shape, bool)
    lo, hi = np.maximum(first, 0), np.minimum(first + shape, v.shape)
    out[tuple(slice(a, b) for a, b in zip(lo - first, hi - first))] = v[tuple(slice(a, b) for a, b in zip(lo, hi))]
    return out


def go_past_the_cut(shape: Shape) -> None:
    """Grow a shape a little way past its flat cuts, right before it is meshed."""
    if shape.past is not None and len(shape.past):
        c = shape.past
        shape.grid.v[c[:, 0], c[:, 1], c[:, 2]] = True
        shape.grid.spare = c


def _filled(mesh: trimesh.Trimesh, corner: np.ndarray, shape, p: float) -> np.ndarray:
    """Which cells of a grid have their middle inside a closed mesh, counting the walls on the
    way up to each."""
    out, todo = np.zeros(shape, bool), np.ones(shape[:2], bool)
    tri = np.asarray(mesh.triangles, float)
    # a little off the middles, where the corners of the mesh are. If a way up slips through
    # between two triangles, the walls don't add up: it goes a little beside that then
    for aside in ((1.7e-3, 2.9e-3), (-4.1e-3, 1.3e-3), (2.3e-3, -5.3e-3), (-3.1e-3, -3.7e-3)):
        t = (tri - corner) / p - 0.5 - [*aside, 0]
        lo = np.maximum(np.ceil(t[:, :, :2].min(axis=1)), 0).astype(np.int64)
        many = np.minimum(np.floor(t[:, :, :2].max(axis=1)), np.array(shape[:2]) - 1).astype(np.int64) - lo + 1
        t, lo, many = (x[(many > 0).all(axis=1)] for x in (t, lo, many))
        walls = np.zeros((*shape[:2], shape[2] + 1), np.int32)
        for some in np.array_split(np.arange(len(t)), many.prod(axis=1).sum() // 1_000_000 + 1):
            count = many[some].prod(axis=1)
            of = np.repeat(some, count)
            k = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count)
            at = lo[of] + np.stack([k // many[of, 1], k % many[of, 1]], axis=1)
            u, w, q = (x[:, :2] for x in (t[of, 1] - t[of, 0], t[of, 2] - t[of, 0], at - t[of, 0, :2]))
            turn = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
            safe = np.where(turn == 0, 1, turn)
            r, s = (q[:, 0] * w[:, 1] - q[:, 1] * w[:, 0]) / safe, (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]) / safe
            hit = (turn != 0) & (r >= 0) & (s >= 0) & (r + s <= 1)
            of, at, r, s = of[hit], at[hit], r[hit], s[hit]
            z = t[of, 0, 2] + r * (t[of, 1, 2] - t[of, 0, 2]) + s * (t[of, 2, 2] - t[of, 0, 2])
            np.add.at(walls, (at[:, 0], at[:, 1], np.clip(np.ceil(z), 0, shape[2]).astype(np.int64)), np.where(turn[hit] < 0, 1, -1))
        good = todo & (walls.sum(axis=2) == 0)
        out[good] = np.cumsum(walls[good], axis=1)[:, :-1] > 0
        todo &= ~good
        if not todo.any():
            break
    return out


def _distance(inside: np.ndarray, corner: np.ndarray, p: float, points: np.ndarray, reach: float) -> np.ndarray:
    """How far each cell is from a surface given by points on it, in mm, negative inside:
    exact up to `reach` outside it, by the cell beyond."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    deep = ndimage.distance_transform_edt(inside)
    f = np.where(inside, -deep, ndimage.distance_transform_edt(~inside)).astype(np.float32) * np.float32(p)
    at = np.argwhere((f < reach) & (deep <= 2))
    if len(at) and len(points):
        f[tuple(at.T)] = cKDTree(points).query(corner + (at + 0.5) * p, workers=-1)[0] * np.where(inside[tuple(at.T)], -1, 1)
    return f


def _inside_of(f: np.ndarray, corner: np.ndarray, p: float):
    """Where a field is negative, as a solid."""
    from manifold3d import Manifold
    from skimage.measure import marching_cubes
    f = f.astype(np.float32)
    f[[0, -1]] = f[:, [0, -1]] = f[:, :, [0, -1]] = p
    f[np.abs(f) < 0.02 * p] = 0.02 * p      # a corner right on the surface pinches it
    if not (f < 0).any():
        return Manifold()
    v, faces, _, _ = marching_cubes(f, level=0.0)
    return _solid(v.astype(float) * p + corner + p / 2, faces)


def _kept_clear(shape: Shape, hull: trimesh.Trimesh) -> np.ndarray:
    """Distances to what an item has to stay clear of around its foot, on its grid: the
    hull's surface with the play between them, where the item sits and on its way out."""
    from scipy import ndimage
    j, g = shape.joint, shape.grid
    p = g.pitch
    inside = _filled(hull, g.origin, g.shape, p)
    # over its foot the hull is cut flat
    at = np.argwhere(shape.cells)
    at = at[(g.origin + (at + 0.5) * p) @ j.axis - j.offset < 1.2 * p]
    foot = np.zeros(g.shape, bool)
    foot[tuple(at.T)] = True
    foot = _passes(foot, -j.axis, PAST) | _passes(foot, j.axis, float(np.linalg.norm(g.shape)))
    foot = ndimage.distance_transform_edt(~foot) * p
    points = points_on([("", hull)], g.origin, g.origin + np.array(g.shape) * p, min(p, JOINT_GAP) * 0.5)
    points = points[~_in_cells(foot < 1.5 * p, g.origin, p, points)]
    f = _distance(inside & (foot >= 1.5 * p), g.origin, p, points, 3 * p + JOINT_GAP)
    f = _swept(f, -j.axis, travel(j.pin) / p) - (JOINT_GAP + 0.1)
    return np.maximum(f, 1.5 * p - foot)


def _place(j: Joint, inside: np.ndarray, corner: np.ndarray, p: float, mesh: trimesh.Trimesh):
    """The room an item needs in the hull, as a solid: itself with a little play above the
    cut, and its way out. Its crevices are smoothed over, so the hull has no thin edges
    reaching into them."""
    from scipy import ndimage
    pad = int(math.ceil(CREVICE_MM / p)) + 2
    inside, corner = np.pad(inside, pad), corner - pad * p
    points = points_on([("", mesh)], *mesh.bounds, min(p, JOINT_GAP) * 0.5)
    f = _swept(_distance(inside, corner, p, points, CREVICE_MM + 2 * p), j.axis, travel(j.pin) / p)
    # grown by the size of a crevice and shrunk again
    way, to = ndimage.distance_transform_edt(f < CREVICE_MM, return_indices=True)
    f = np.minimum(f, CREVICE_MM - way.astype(np.float32) * np.float32(p) + np.maximum(0, f[tuple(to)] - CREVICE_MM))
    # cut by the plane itself: on the grid its edge comes out round, and the hull keeps a rim there
    return _inside_of(f - JOINT_GAP, corner, p).trim_by_plane(j.axis.tolist(), float(j.offset))


def _raised(shape: Shape):
    """The room around the panels an engine keeps past its cut, as a solid."""
    from scipy import ndimage
    j, g = shape.joint, shape.grid
    p, pad = g.pitch, (np.array(shape.cells.shape) - j.raised.shape) // 2
    f = (ndimage.distance_transform_edt(~np.pad(j.raised, [(n, n) for n in pad])) - 1.6) * p
    x, y, z = [g.origin[i] + (np.arange(f.shape[i]) + 0.5) * p for i in range(3)]
    over = j.axis[0] * x[:, None, None] + j.axis[1] * y[None, :, None] + j.axis[2] * z[None, None, :] - j.offset
    return _inside_of(np.maximum(f, over - 0.5 * p), g.origin, p)


def cut_pieces(plan: Plan, shapes_: list[Shape], meshes: list[trimesh.Trimesh], paints: list | None = None) -> list[Piece]:
    """Cut the finished (painted) shapes along the plan. Pieces stay where they are in the
    model; Piece.turn says how each one prints."""
    from manifold3d import Manifold, OpType
    from scipy import ndimage
    paints = paints or [None] * len(meshes)
    pieces: list[Piece] = []
    play = pin_play(plan.opts)
    away = [p.hole(play, up=False) for j in plan.joints if j.host is None for p in j.pins] \
        + [p.hole(play) for p in (plan.cuts.pins if plan.cuts else [])]
    at = {id(shape.joint): mesh for shape, mesh in zip(shapes_[1:], meshes[1:])}
    from_host: dict[int, list] = {}         # what the items on an engine take out of it
    done: dict[int, Piece] = {}
    for shape, mesh, labels in sorted(list(zip(shapes_, meshes, paints))[1:], key=lambda s: s[0].joint.host is None):
        j, g = shape.joint, shape.grid
        clear = _kept_clear(shape, at[id(j.host)] if j.host is not None else meshes[0])
        model, mid = model_solid(mesh)
        part = model.trim_by_plane(j.axis.tolist(), float(j.offset))
        if j.raised is not None:
            part = part + (model ^ _raised(shape))
        part = part - _inside_of(clear.copy(), g.origin, g.pitch)
        parts = sorted(part.decompose(), key=lambda s: -s.volume())
        parts = [s for s in parts if s.volume() > 0.03 * parts[0].volume()] if parts else []
        if not parts:
            continue
        body = Manifold.batch_boolean(parts, OpType.Add) if len(parts) > 1 else parts[0]
        inside = ndimage.binary_fill_holes(_filled(mesh, g.origin, g.shape, g.pitch)) & (clear > 0)
        place = _place(j, inside, g.origin, g.pitch, _back(body, -1, None)[0])
        away.append(place)
        if j.host is not None:
            from_host.setdefault(id(j.host), []).append(place)
            if not any(j is d for d in plan.dropped):
                from_host[id(j.host)] += [p.hole(play, up=False) for p in j.pins]
        if any(j is d for d in plan.dropped):
            continue
        for hole in from_host.get(id(j), []):
            body = body - hole
        level = [(j.axis, float(j.offset))] if abs(j.axis @ j.down) > 0.99 else []
        for p in j.pins:
            body = body + _peg(p, play) if p.peg else body - p.hole(play, down=False)
        m, paint = _back(body, mid, labels, level)
        done[id(j)] = Piece(j.item["label"], "item", m, paint, _face_down(j.down))
    pieces += [done[id(j)] for j in plan.joints if id(j) in done]
    hull, mid = model_solid(meshes[0])
    if away:
        hull = hull - Manifold.batch_boolean(away, OpType.Add)
    labels = paints[0]
    bed, over = pose_rotation(plan.opts.print_pose) @ plan.axes.T, _rot(180, [0, 1, 0])
    if plan.cuts is None:
        cells = {0: [s for s in hull.decompose()]}
    else:
        cells = _cut_cells(hull, plan.cuts)
    biggest = max((s.volume() for c in cells.values() for s in c), default=0.0)
    hulls = [(k, [s for s in c if s.volume() > max(2.0, SCRAP_SHARE * biggest) or _cut_from(s, k, plan.cuts)]) for k, c in cells.items()]
    hulls = [(k, c) for k, c in hulls if c]
    for n, (k, solids) in enumerate(hulls, start=1):
        name = "Hull" if len(hulls) == 1 else f"Hull {n} of {len(hulls)}"
        turn, level = bed, []
        if plan.cuts:
            level = [(plan.cuts.axes[:, plan.cuts.level], at) for at in plan.cuts.ends(k) if at is not None]
            if k in plan.cuts.turned:
                turn = over @ bed
        for i, s in enumerate(sorted(solids, key=lambda s: -s.volume())):
            m, paint = _back(s, mid, labels, level)
            piece = Piece(name if i == 0 else f"{name} part {i + 1}", "hull", m, paint, turn, group=n)
            side = _cut_from(s, k, plan.cuts) if i else ""
            if side == "top":                   # its flat side is the upper one
                piece.turn = over @ turn
            if side == "top" or side and s.volume() < SMALL_MM3:
                piece.kind = "item"             # prints with the turrets and pins
            pieces.append(piece)
    return pieces


def _cut_from(s, cell: int, cuts: Cuts | None) -> str:
    """Whether a solid lies against the cut its piece stands on ("foot") or the one at its
    upper end ("top"), like the end of a gun that reaches past a cut. Specks and slivers
    don't count ("")."""
    if cuts is None or s.volume() < TIP_MM3:
        return ""
    along = _points(s) @ cuts.axes[:, cuts.level]
    low, high = cuts.ends(cell)
    ends = low is not None and along.min() < low + 0.05, high is not None and along.max() > high - 0.05
    foot, top = ends if cuts.stands_up(cell) else ends[::-1]
    return "" if np.ptp(along) < 1.0 else "foot" if foot else "top" if top else ""


def _points(s) -> np.ndarray:
    return np.asarray(s.to_mesh64().vert_properties)[:, :3]


def _cut_cells(hull, cuts: Cuts) -> dict[int, list]:
    """The hull cut into the plan's cells: cell -> its separate solids. Small scraps with
    no pin of their own go back to the piece across the cut, if it doesn't stand on it."""
    out: dict[int, list] = {}
    base, rest = 0, hull
    for i, s in enumerate(cuts.slabs):
        if i < len(cuts.slabs) - 1:
            above, slab = rest.split_by_plane(cuts.axes[:, 0].tolist(), s.hi)
            rest = above
        else:
            slab = rest
        cols, left = [], slab
        for w in s.wide:
            right, piece = left.split_by_plane(cuts.axes[:, 1].tolist(), float(w))
            cols.append(piece)
            left = right
        cols.append(left)
        for a, col in enumerate(cols):
            left = col
            for b, h in enumerate((*s.high, None)):
                if h is None:
                    piece = left
                else:
                    left, piece = left.split_by_plane(cuts.axes[:, 2].tolist(), float(h))
                if not piece.is_empty():
                    out[base + a * (len(s.high) + 1) + b] = list(piece.decompose())
        base += (len(s.wide) + 1) * (len(s.high) + 1)
    _return_scraps(out, cuts)
    return out


def _return_scraps(cells: dict[int, list], cuts: Cuts) -> None:
    for cell in list(cells):
        keep = []
        for s in cells[cell]:
            box = np.array(s.bounding_box()).reshape(2, 3)
            pinned = any(((p.at >= box[0] - 1) & (p.at <= box[1] + 1)).all() for p in cuts.pins)
            home = None
            stays = next((h for a, b, k, h in cuts.strays if k == cell and (box[0] >= a).all() and (box[1] <= b).all()), None)
            if stays is not None and cells.get(stays):
                gap, n = min((s.min_gap(t, 1.0), n) for n, t in enumerate(cells[stays]))
                home = (stays, n) if gap < 0.01 else None
            elif not pinned and s.volume() < 3000 and len(cells) > 1:
                home = _across(s, cell, cells, cuts)
                if home is not None and cuts.below(home[0], _points(s)) > 0.05:
                    home = None
            if home is None:
                keep.append(s)
            else:
                other, k = home
                cells[other][k] = cells[other][k] + s
        cells[cell] = keep


def _across(s, cell: int, cells: dict[int, list], cuts: Cuts):
    """The neighbor solid a scrap was cut from: where most of its cut face touches."""
    m = s.to_mesh64()
    v = np.asarray(m.vert_properties)[:, :3]
    f = np.asarray(m.tri_verts, np.int64)
    mid = v[f].mean(axis=1)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-12)[:, None]
    other = cuts.locate(mid + n * 0.05)
    votes: dict[int, float] = {}
    for c in np.unique(other):
        if c != cell and cells.get(int(c)):
            votes[int(c)] = float(area[other == c].sum())
    for c in sorted(votes, key=votes.get, reverse=True):
        gaps = [(s.min_gap(t, 1.0), k) for k, t in enumerate(cells[c])]
        gap, k = min(gaps)
        if gap < 0.01:
            return c, k
    return None


def _face_down(down: np.ndarray) -> np.ndarray:
    """Rotation that turns this direction toward the plate."""
    F = _frame(-np.asarray(down, float))
    return F.T


# --- laying the pieces on plates --------------------------------------------------

def lay_out(pieces: list[Piece], bed: tuple[float, float, float], tower: float, log=print) -> list[dict]:
    """Put the pieces on plates, the way they print: every hull piece on a plate of its
    own, the items, pins and small loose parts together, the stand on its own. Returns plates:
    {"name", "items": [(piece, mesh)], "tower"}; meshes are around the plate's middle, on z = 0."""
    W, D = bed[0] - 2 * BED_MARGIN, bed[1] - 2 * BED_MARGIN
    plates = []
    groups: dict[int, list[Piece]] = {}
    for p in pieces:
        if p.kind == "hull":
            groups.setdefault(p.group, []).append(p)
    small = [(p, _turned(p)) for p in pieces if p.kind in ("item", "pin")]
    for group in groups.values():
        meshes = [_turned(p) for p in group]
        # a loose part from higher up can end inside another one when it's put on the plate
        low = [float((p.mesh.vertices @ p.turn[2]).min()) for p in group]
        stays = [abs(z - low[0]) < 0.05 or _alone(m, meshes) for z, m in zip(low, meshes)]
        small += [(p, m) for p, m, ok in zip(group, meshes, stays) if not ok]
        group, meshes = [p for p, ok in zip(group, stays) if ok], [m for m, ok in zip(meshes, stays) if ok]
        together = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        rot, corner, fits = _turn_to_fit(together, W, D, tower)
        for m in meshes:
            m.apply_transform(rot)
        if not fits:
            log(f"  {group[0].name} is bigger than the plate ({W:.0f} x {D:.0f} mm usable)")
        plates.append({"name": group[0].name, "items": list(zip(group, meshes)), "tower": corner, "fits": fits})
    if small:
        n = len([p for p, _ in small if p.kind != "pin"])
        name = "Items and pins" if n and len(small) > n else "Items" if n else "Pins"
        packed = _pack(small, W, D, tower)
        for i, items in enumerate(packed, start=1):
            plates.append({"name": name if len(packed) == 1 else f"{name} {i}", "items": items,
                           "tower": _corner(W, D, tower, 1, 1), "fits": True})
    for p in pieces:
        if p.kind == "stand":
            m = _turned(p)
            if p.paint is None or len(np.unique(p.paint)) < 2:      # one color needs no prime tower
                rot, _, fits = _turn_to_fit(m, W, D, 0.0)
                corner = _corner(W, D, tower, 1, 1)
            else:
                rot, corner, fits = _turn_to_fit(m, W, D, tower)
            m.apply_transform(rot)
            plates.append({"name": "Stand", "items": [(p, m)], "tower": corner, "fits": fits})
    return plates


def _turned(p: Piece) -> trimesh.Trimesh:
    m = p.mesh.copy()
    T = np.eye(4)
    T[:3, :3] = p.turn
    m.apply_transform(T)
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def _alone(m, meshes) -> bool:
    """No other solid of the plate above or below this one (it can drop to the plate)."""
    a = m.bounds
    return not any(o is not m and (o.bounds[0][:2] < a[1][:2]).all() and (o.bounds[1][:2] > a[0][:2]).all() for o in meshes)


def _corner(W, D, tower, sx, sy) -> tuple[float, float]:
    return sx * (W - tower) / 2, sy * (D - tower) / 2


def _turn_to_fit(m: trimesh.Trimesh, W: float, D: float, tower: float):
    """Turn and shift a piece on its plate, leaving a corner free for the prime tower."""
    try:
        from scipy.spatial import ConvexHull
        xy = np.asarray(m.vertices)[:, :2]
        xy = xy[ConvexHull(xy).vertices]
    except Exception:
        xy = np.asarray(m.vertices)[:, :2]
    best = None
    for deg in [0, 90] + [d for d in range(5, 180, 5) if d != 90]:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        q = xy @ np.array([[c, s], [-s, c]])
        lo, hi = q.min(axis=0), q.max(axis=0)
        w, d = hi - lo
        if w > W or d > D:
            continue
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            # slide away from the tower's corner, as little as clears it
            free = np.array([W - w, D - d]) / 2
            away = np.array([-sx, -sy]) * free
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                shift = -(lo + hi) / 2 + away * t
                if tower <= 0 or _clear(q + shift, _corner(W, D, tower, sx, sy), tower):
                    rank = (deg not in (0, 90), t, deg)
                    if best is None or rank < best[0]:
                        best = (rank, deg, shift, _corner(W, D, tower, sx, sy))
                    break
    if best is None:
        c = -(m.bounds[0] + m.bounds[1])[:2] / 2
        return trimesh.transformations.translation_matrix([c[0], c[1], 0]), _corner(W, D, tower, 1, 1), False
    T = trimesh.transformations.rotation_matrix(math.radians(best[1]), [0, 0, 1])
    T[:2, 3] = best[2]
    return T, best[3], True


def _clear(poly: np.ndarray, at, size: float) -> bool:
    """A convex outline and a square don't overlap (separating line test)."""
    sq = np.array(at) + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2
    e = np.vstack([np.roll(poly, -1, axis=0) - poly, [[1, 0], [0, 1]]])
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)
    a, b = poly @ n.T, sq @ n.T
    return bool(((a.max(axis=0) <= b.min(axis=0) + 1e-6) | (b.max(axis=0) <= a.min(axis=0) + 1e-6)).any())


def _pack(small, W: float, D: float, tower: float, gap: float = 6.0) -> list[list]:
    """Rows of pieces, deepest first, on as many plates as it takes; the back right corner
    stays free for the prime tower."""
    boxes = []
    for p, m in small:
        w, d = m.extents[:2]
        if d > w and d <= W:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
            w, d = d, w
        boxes.append((p, m, w, d))
    boxes.sort(key=lambda b: (b[0].kind == "pin", -b[3]))
    plates, x, y, row = [[]], 0.0, 0.0, 0.0
    for p, m, w, d in boxes:
        limit = W - (tower + gap if y + max(row, d) > D - tower else 0)
        if x > 0 and x + w > limit:
            x, y, row = 0.0, y + row + gap, 0.0
            limit = W - (tower + gap if y + d > D - tower else 0)
        if y + d > D or (y > 0 and w > limit):
            plates.append([])
            x, y, row = 0.0, 0.0, 0.0
        lo = m.bounds[0]
        m.apply_translation([x - W / 2 - lo[0], y - D / 2 - lo[1], 0])
        plates[-1].append((p, m))
        x, row = x + w + gap, max(row, d)
    if len(plates) == 1 and plates[0]:      # one plate: toward the middle, clear of the tower
        lo = np.min([m.bounds[0] for _, m in plates[0]], axis=0)[:2]
        hi = np.max([m.bounds[1] for _, m in plates[0]], axis=0)[:2]
        shift = np.array([0.0, 0.0])
        if hi[1] < D / 2 - tower:
            shift[1] = min(D / 2 - tower - hi[1], -(lo[1] + hi[1]) / 2)
            shift[0] = -(lo[0] + hi[0]) / 2
        for _, m in plates[0]:
            m.apply_translation([shift[0], max(0.0, shift[1]), 0])
    return [p for p in plates if p]


def pin_pieces(plan: Plan) -> list[Piece]:
    """The printed pins this plan needs, plus one spare of each size."""
    play = pin_play(plan.opts)
    sizes: dict[tuple, int] = {}
    for p in plan.pins:
        if p.printed:
            size = round(p.thick(play), 3), p.length(play)
            sizes[size] = sizes.get(size, 0) + 1
    out = []
    for (r, length), n in sorted(sizes.items(), reverse=True):
        for i in range(n + 1):
            out.append(Piece(f"Pin {2 * r:.1f} x {length:g} mm", "pin", make_pin(r, length), None, np.eye(3)))
    return out


def pin_list(plan: Plan, pieces: list[Piece] = []) -> list[str]:
    """What to have at hand for assembly, in words."""
    play = pin_play(plan.opts)
    printed: dict[str, int] = {}
    filament: list[float] = []
    for p in sorted(plan.pins, key=lambda p: -p.r):
        if p.printed:
            size = f"{2 * p.thick(play):.1f}"
            printed[size] = printed.get(size, 0) + 1
        elif not p.peg:
            filament.append(p.length(play))
    out = [f"{n} printed {d} mm pin(s)" for d, n in printed.items()]
    if filament:
        out.append(f"{len(filament)} piece(s) of 1.75 mm filament, {min(filament):g} to {max(filament):g} mm long"
                   if min(filament) != max(filament) else f"{len(filament)} piece(s) of 1.75 mm filament, {filament[0]:g} mm long")
    pegs = sum(p.peg for p in plan.pins)
    if pegs:
        out.append(f"{pegs} small gun(s) with a peg of their own: a drop of glue holds them")
    tips = [p for p in pieces if p.kind == "item" and p.group]
    if tips:
        out.append(f"glue for {len(tips)} small end(s) a cut took off")
    return out
