"""Print a model in pieces that pin back together, each piece keeping its paint.

Two kinds of pieces:

- Items: turrets, guns, missile racks and landing gear come off the hull and print on
  their own, lying the way that needs the least support, so no thin barrel hangs on a
  tall support. Where an item leaves the hull is found on the voxel grid: the flat plane
  that frees the most of the item, lets it lift straight off, and leaves room for a pin.
- Hull pieces: a hull too big for the printer is cut by flat planes into as few pieces as
  fit the build volume in the chosen print direction, as even as possible, with cuts
  across the width mirrored about the centerline.

Pieces join with loose pins in matching holes, so both faces stay flat: printed pins
where there is room, and holes for a bit of 1.75 mm filament where there isn't.

The finished, painted model is cut as a mesh (not voxels), and every triangle keeps its
color through the cut, so nothing has to be split or repainted in the slicer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import trimesh

MODES = ("one", "turrets", "guns", "kit")
# item kinds each mode takes off by itself
MODE_KINDS = {"one": (), "turrets": ("turret",), "guns": ("turret", "gun"),
              "kit": ("turret", "gun", "rack", "gear", "tool")}
KIND_LABELS = {"turret": "Turret", "gun": "Gun", "pdc": "PDC", "rack": "Missile rack", "tool": "Tool", "gear": "Landing gear"}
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
# pieces of a gun that some exports hang on the ship instead of on the gun
_GUN_PART = re.compile(r"(?i)barrel|firing_?mech|power_?array|ventilation|_(bar|mec|pow|ven)(_|$)")
_MOUNT = re.compile(r"(?i)^(hardpoint|helper|port|itemport|turret|hp)_")

FILAMENT_R = 0.875                 # a piece of 1.75 mm filament as a pin
PIN_RADII = (4.0, 3.0, 2.5, 2.0)   # printed pins, largest that fits wins
PIN_GAP = 0.15                     # play around a printed pin, each side
FILAMENT_GAP = 0.13
PIN_WALL = 1.0                     # least material around a pin hole
JOINT_GAP = 0.15                   # play between an item and the hull around it
MIN_ITEM_MM = 6.0                  # items smaller than this stay on the hull
BED_MARGIN = 5.0                   # free rim around the plate (brim, skirt)
MAX_PIECES = 60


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
            "rack", "landing", "gear", "landinggear", "scitem", "mount"}
    rest = " ".join(w.lower() for w in words if w.lower() not in drop and not re.fullmatch(r"\d+[a-z]?|[a-z]\d*", w.lower()))
    num = next((w for w in reversed(words) if w.isdigit()), "")
    return " ".join(x for x in (KIND_LABELS[kind], rest, num) if x)


def items_of(parts) -> dict[str, dict]:
    """The removable items among the parts: id -> {id, label, kind, axes, parts}."""
    out: dict[str, dict] = {}
    for name, m in parts:
        it = m.metadata.get("item")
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
    for d in items_of(parts).values():
        lo = np.min([m.bounds[0] for _, m in d["parts"]], axis=0)
        hi = np.max([m.bounds[1] for _, m in d["parts"]], axis=0)
        out.append({"id": d["id"], "label": d["label"], "kind": d["kind"], "length_mm": round(float(np.max(hi - lo)), 1)})
    order = list(KIND_LABELS)
    return sorted(out, key=lambda i: (order.index(i["kind"]), i["label"]))


def wanted(opts) -> bool:
    """Whether these print options ask for pieces at all."""
    return opts.pieces != "one" or opts.fit_printer or any(v in ("separate", "remove") for v in opts.item_choices.values())


def choice(item: dict, opts) -> str:
    """separate | keep | remove, from the person's pick or the mode."""
    c = opts.item_choices.get(item["id"], "auto")
    if c in ("separate", "keep", "remove"):
        return c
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

@dataclass
class Pin:
    at: np.ndarray       # on the joint's plane
    axis: np.ndarray     # unit, across the joint
    r: float
    up: float            # hole depth along +axis
    down: float          # and along -axis

    @property
    def printed(self) -> bool:
        return self.r > FILAMENT_R + 1e-6

    @property
    def length(self) -> float:
        return round(max(3.0, self.up + self.down - 0.8), 1)

    def hole(self):
        gap = PIN_GAP if self.printed else FILAMENT_GAP
        return _cylinder(self.at, self.axis, -self.down, self.up, self.r + gap)


def _frame(axis: np.ndarray) -> np.ndarray:
    """Rotation whose columns are two directions in the plane and the axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.eye(3)[int(np.argmin(np.abs(a)))]
    u = u - a * (u @ a)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(a, u), a], axis=1)


def _cylinder(at, axis, lo: float, hi: float, r: float):
    from manifold3d import Manifold
    F = _frame(axis)
    M = np.hstack([F, (np.asarray(at) + F[:, 2] * lo)[:, None]])
    return Manifold.cylinder(hi - lo, r, r, 48).transform(M)


def make_pin(r: float, length: float) -> trimesh.Trimesh:
    """A printed pin, lying down: a rod with a flat underneath (so it stays put on the
    plate and lets glue out) and chamfered ends."""
    n = 40
    ang = np.arange(n) * 2 * math.pi / n
    ch = min(0.6, r * 0.3)
    pts = []
    for x, rr in ((0, r - ch), (ch, r), (length - ch, r), (length, r - ch)):
        ring = np.stack([np.full(n, x), rr * np.cos(ang), np.maximum(rr * np.sin(ang), -0.8 * r)], axis=1)
        pts.append(ring)
    m = trimesh.convex.convex_hull(np.vstack(pts))
    m.apply_translation([-length / 2, 0, 0.8 * r])
    return m


# --- where an item comes off ----------------------------------------------------

@dataclass
class Joint:
    item: dict
    axis: np.ndarray            # the way the item lifts off the hull
    offset: float               # plane: axis . x = offset
    pin: Pin | None
    box: tuple                  # grid slices of the item's surroundings
    mask: np.ndarray            # the item's voxels above the plane, in that box
    down: np.ndarray            # the item's side that prints on the plate


def _part_points(parts, lo, hi, step: float) -> np.ndarray:
    """Points on the parts' surface inside a box, about a step apart."""
    out = []
    for _, m in parts:
        blo, bhi = m.bounds
        if (blo > hi).any() or (bhi < lo).any():
            continue
        tri = np.asarray(m.triangles)
        near = ((tri.min(axis=1) <= hi) & (tri.max(axis=1) >= lo)).all(axis=1)
        if not near.any():
            continue
        tri = tri[near]
        v, f = trimesh.remesh.subdivide_to_size(tri.reshape(-1, 3), np.arange(len(tri) * 3).reshape(-1, 3),
                                                max_edge=step, max_iter=16)
        p = np.vstack([v[np.unique(f)], v[f].mean(axis=1)])
        out.append(p[((p >= lo) & (p <= hi)).all(axis=1)])
    return np.vstack(out) if out else np.zeros((0, 3))


def _mark(points, origin, pitch: float, shape) -> np.ndarray:
    v = np.zeros(shape, bool)
    if len(points):
        i = np.floor((points - origin) / pitch).astype(int)
        i = i[((i >= 0) & (i < np.array(shape))).all(axis=1)]
        v[i[:, 0], i[:, 1], i[:, 2]] = True
    return v


def find_joint(g, parts, item: dict, axes: np.ndarray, turn: np.ndarray) -> tuple[Joint | None, str]:
    """Where and which way the item comes off the hull; (None, why) if it can't.
    axes: the ship's own directions in the grid; turn: the model file's directions to the
    grid's (item["axes"] is in the file's)."""
    from scipy import ndimage
    lo = np.min([m.bounds[0] for _, m in item["parts"]], axis=0)
    hi = np.max([m.bounds[1] for _, m in item["parts"]], axis=0)
    if float(np.max(hi - lo)) < MIN_ITEM_MM:
        return None, f"only {float(np.max(hi - lo)):.1f} mm at this size"
    p = g.pitch
    margin = int(math.ceil(5.0 / p))
    a = np.maximum(np.floor((lo - g.origin) / p).astype(int) - margin, 0)
    b = np.minimum(np.ceil((hi - g.origin) / p).astype(int) + margin, np.array(g.shape))
    box = tuple(slice(int(s), int(e)) for s, e in zip(a, b))
    solid = g.v[box]
    origin = g.origin + a * p
    # work on a coarser copy: the joint's place needs no more than about 120 cells a side
    q = max(1, int(math.ceil(max(solid.shape) / 160)))
    step = p * q
    shape = tuple(int(math.ceil(s / q)) for s in solid.shape)
    small = solid[q // 2::q, q // 2::q, q // 2::q]
    small = small[tuple(slice(0, n) for n in shape)]
    shape = small.shape
    mine = {id(m) for _, m in item["parts"]}
    top = origin + np.array(shape) * step
    own = _mark(_part_points(item["parts"], origin, top, step * 0.9), origin, step, shape)
    rest = _mark(_part_points([(n, m) for n, m in parts if id(m) not in mine], origin, top, step * 0.9), origin, step, shape)
    if not own.any():
        return None, "nothing of it shows"
    d_own = ndimage.distance_transform_edt(~own)
    d_rest = ndimage.distance_transform_edt(~rest) if rest.any() else np.full(shape, 1e6)
    T = small & (d_own < d_rest) & (d_own * step < 0.5 * float(np.linalg.norm(hi - lo)))
    if T.sum() < 20:
        return None, "nothing of it shows"
    cross = ndimage.generate_binary_structure(3, 1)
    air = ~small
    # only the outside counts, not pockets sealed inside the hull
    lab, _ = ndimage.label(np.pad(air, 1, constant_values=True))
    outside = lab[1:-1, 1:-1, 1:-1] == lab[0, 0, 0]
    shell = T & ndimage.binary_dilation(outside, structure=cross)
    if shell.sum() < 12:
        return None, "it sits inside the hull"

    cands = []
    for A in (turn @ item["axes"], axes):
        for col in (2, 1, 0):
            for s in (1, -1):
                v = s * A[:, col]
                if not any(v @ c > 0.97 for c, _ in cands):
                    cands.append((v, 0.06 if col == 2 and A is not axes else 0.0))
    idx = np.argwhere(T)
    center = origin + (idx.mean(axis=0) + 0.5) * step
    half = float(np.linalg.norm((idx.max(axis=0) - idx.min(axis=0) + 1) * step)) / 2 + 6 * step
    n = int(math.ceil(2 * half / step))
    best, seats = None, False
    line = (np.arange(n) + 0.5) * step - n * step / 2
    for axis, bonus in cands:
        F = _frame(axis)
        at, ok = np.zeros((n, n, n), np.int32), np.ones((n, n, n), bool)
        for d in range(3):
            c = ((center - origin)[d] + line * F[d, 0])[:, None, None] + (line * F[d, 1])[None, :, None]
            c = np.floor((c + (line * F[d, 2])[None, None, :]) / step).astype(np.int32)
            ok &= (c >= 0) & (c < shape[d])
            at = at * shape[d] + c
        at[~ok] = 0
        look = lambda v: v.ravel()[at] & ok  # noqa: E731
        t, s_, e = look(T), look(small), look(shell)
        hull = s_ & ~t
        over = np.flip(np.logical_or.accumulate(np.flip(hull, 2), axis=2), 2)   # hull above, in the way out
        stuck = np.cumsum((t & over).sum(axis=(0, 1))[::-1])[::-1]
        total = np.cumsum(t.sum(axis=(0, 1))[::-1])[::-1]
        shown = np.cumsum(e.sum(axis=(0, 1))[::-1])[::-1] / max(1, e.sum())
        need_up, need_down = max(1, int(round(2.6 / step))), max(1, int(round(2.6 / step)))
        ways = []
        for k in range(need_down, n - need_up):
            if total[k] == 0 or shown[k] < 0.55:
                break
            blocked = stuck[k] / total[k]
            if blocked > 0.35:
                continue
            seat = t[:, :, k:k + need_up].all(axis=2) & s_[:, :, k - need_down:k].all(axis=2)
            if not seat.any():
                continue
            room = float(ndimage.distance_transform_edt(np.pad(seat, 1)).max()) * step
            ways.append((shown[k] - 0.8 * blocked + 0.2 * min(1.0, room / 3.5) + bonus, k, seat))
        # the best cut that also has room for a pin
        for score, k, seat in sorted(ways, key=lambda w: -w[0]):
            seats = True
            if best is not None and score <= best[0] + 1e-9:
                break
            offset = float(axis @ center + line[k] - step / 2)
            pin = _seat_pin(seat, t, s_, k, step, line, center, F, axis, offset)
            if pin is not None:
                best = (score, axis, offset, pin, _best_side(t[:, :, k:], F))
                break
    if best is None:
        return None, "too thin at its base for a pin" if seats else "it is built into the hull"
    _, axis, offset, pin, down = best
    # the item's own voxels, at full resolution
    big = np.repeat(np.repeat(np.repeat(T, q, 0), q, 1), q, 2) if q > 1 else T
    full = np.zeros(solid.shape, bool)
    e = [min(x, y) for x, y in zip(solid.shape, big.shape)]
    full[:e[0], :e[1], :e[2]] = big[:e[0], :e[1], :e[2]]
    full &= solid
    x, y, z = [origin[i] + (np.arange(solid.shape[i]) + 0.5) * p for i in range(3)]
    height = axis[0] * x[:, None, None] + axis[1] * y[None, :, None] + axis[2] * z[None, None, :]
    full &= height >= offset
    # scraps cut off from the item stay with the hull
    lab, count = ndimage.label(full, structure=np.ones((3, 3, 3)))
    if count > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        full = np.isin(lab, np.nonzero(sizes >= 0.02 * sizes.max())[0])
    full = _whole_item(full, solid, height >= offset, p)
    return Joint(item, axis, offset, pin, box, full, down), ""


def _sturdy(v: np.ndarray, r: float) -> np.ndarray:
    """The cells of a shape that a ball of radius r (in cells) fits over without leaving it."""
    from scipy import ndimage
    k = max(1, int(round(r)))
    pad = np.pad(v, k, mode="edge")
    core = ndimage.distance_transform_edt(np.pad(pad, 1, mode="edge"))[1:-1, 1:-1, 1:-1] > k
    if not core.any():
        return np.zeros_like(v)
    return (ndimage.distance_transform_edt(~core) <= k)[(slice(k, -k),) * 3] & v


def _whole_item(item: np.ndarray, solid: np.ndarray, above: np.ndarray, pitch: float) -> np.ndarray:
    """The item with the bits of hull that reach into it. Frames, ladders and seats inside a
    turret belong to the ship, so by distance alone they'd stay behind as spikes in the
    opening, and the line between the two would be as ragged as those parts are. Above the
    cut, hull that touches the item more than the open air goes with it, and the line is evened out."""
    from scipy import ndimage
    cross = ndimage.generate_binary_structure(3, 1).astype(np.float32)
    cross[1, 1, 1] = 0
    near = lambda v: ndimage.convolve(v.astype(np.float32), cross, mode="constant")  # noqa: E731
    air = near(~solid)
    for thin in (False, True):          # what stands free inside it, then what hangs on the rim
        hull = solid & ~item
        lab, n = ndimage.label(hull & above & ~_sturdy(hull, 0.9 / pitch) if thin else hull & above)
        if n:
            ids = np.arange(1, n + 1)
            item = item | np.isin(lab, ids[ndimage.sum(near(item), lab, ids) > ndimage.sum(air, lab, ids)])
    # even out the line: each cell near it goes to whichever has more of the space around it
    s = 0.8 / pitch
    mine = ndimage.gaussian_filter(item.astype(np.float32), s)
    theirs = ndimage.gaussian_filter((solid & ~item).astype(np.float32), s)
    return item | (solid & above & (mine > theirs))


def _seat_pin(seat, t, s_, k: int, step: float, line, center, F, axis, offset: float) -> Pin | None:
    from scipy import ndimage
    room = ndimage.distance_transform_edt(np.pad(seat, 1))[1:-1, 1:-1] * step
    for r in (*PIN_RADII, FILAMENT_R):
        wall = PIN_WALL if r > FILAMENT_R else 0.6
        ok = room >= r + wall
        if not ok.any():
            continue
        # the roomiest spot, near the middle of the seat
        c = np.argwhere(seat).mean(axis=0)
        ij = np.argwhere(ok)
        i, j = ij[np.argmax(room[ok] - 0.1 * step * np.linalg.norm(ij - c, axis=1))]
        rr = max(1, int(math.ceil(r / step)))
        win = (slice(max(0, i - rr), i + rr + 1), slice(max(0, j - rr), j + rr + 1))
        up_run = _run(t[win][:, :, k:].all(axis=(0, 1)))
        down_run = _run(np.flip(s_[win][:, :, :k].all(axis=(0, 1))))
        most = min(9.0, max(4.5, 3 * r))
        up, down = min(most, up_run * step - 0.8), min(most, down_run * step - 0.8)
        if up < max(1.6, r) or down < max(1.6, r):
            continue
        at = center + line[i] * F[:, 0] + line[j] * F[:, 1]
        return Pin(at + axis * (offset - axis @ at), axis, r, up, down)
    return None


def _run(b: np.ndarray) -> int:
    return int(len(b) if b.all() else np.argmin(b))


def _best_side(t: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Which side of an item faces the plate: the one that leaves the least air to hold up
    under it and a fair footprint, without standing a long barrel on end (it would snap
    between layers)."""
    idx = np.argwhere(t)
    t = t[tuple(slice(a, b + 1) for a, b in zip(idx.min(axis=0), idx.max(axis=0)))]
    ext = np.array(t.shape, float)
    vol, best = float(t.sum()), None
    for ax in range(3):
        for sign in (1, -1):            # sign 1: the low end of the axis is down
            a = np.moveaxis(t, ax, 2)
            if sign < 0:
                a = np.flip(a, 2)
            above = np.flip(np.logical_or.accumulate(np.flip(a, 2), axis=2), 2)
            air = float((above & ~a).sum()) / vol
            foot = float(a[:, :, :2].any(axis=2).sum()) / max(1.0, float(a.any(axis=2).sum()))
            tall = ext[ax] / max(1.0, float(np.max(np.delete(ext, ax))))
            cost = air - 1.2 * foot + (2.5 * (tall - 0.8) if tall > 0.8 else 0)
            if ax == 2 and sign == 1:
                cost -= 0.35            # the cut face itself is flat
            if best is None or cost < best[0]:
                best = (cost, -sign * F[:, ax])
    return best[1]


def _cutters(g, j: Joint):
    """Two closed shapes around an item: one that keeps it, one (a little larger) that
    makes its place in the hull."""
    from manifold3d import Manifold
    from scipy import ndimage
    from skimage.measure import marching_cubes
    p = g.pitch
    pad = int(math.ceil(1.6 / p)) + 2
    item = np.pad(j.mask, pad)
    hull = np.pad(g.v[j.box] & ~j.mask, pad)
    d_item = ndimage.distance_transform_edt(~item).astype(np.float32) * p
    d_hull = ndimage.distance_transform_edt(~hull).astype(np.float32) * p
    origin = g.origin + (np.array([s.start for s in j.box]) - pad) * p
    x, y, z = [origin[i] + (np.arange(item.shape[i]) + 0.5) * p for i in range(3)]
    plane = (j.offset - (j.axis[0] * x[:, None, None] + j.axis[1] * y[None, :, None]
                         + j.axis[2] * z[None, None, :])).astype(np.float32)
    reach = max(1.0, 2.5 * p)
    # halfway between the two, without the steps of the grid
    halfway = ndimage.gaussian_filter(np.clip(d_item - d_hull, -2.0, 2.0), 0.6 / p)
    out = []
    for gap in (0.0, JOINT_GAP):
        f = np.maximum.reduce([d_item - (reach + gap), halfway - 2 * gap, plane])
        f[[0, -1]] = f[:, [0, -1]] = f[:, :, [0, -1]] = reach
        f[np.abs(f) < 0.02 * p] = 0.02 * p          # a corner right on the surface pinches it
        v, faces, _, _ = marching_cubes(f, level=0.0)
        m = _solid(v.astype(float) * p + origin + p / 2, faces)
        out.append(m if not m.is_empty() else Manifold())
    return out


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
    pins: list[Pin] = field(default_factory=list)
    # small bits a cut left on their own: (low corner, high corner, cell, the cell they stay with)
    strays: list[tuple] = field(default_factory=list)

    def cells(self) -> list[tuple[int, int, int]]:
        return [(i, a, b) for i, s in enumerate(self.slabs) for a in range(len(s.wide) + 1) for b in range(len(s.high) + 1)]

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
    edge = v & ~ndimage.binary_erosion(v, structure=ndimage.generate_binary_structure(3, 1))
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
    return Cuts(A, slabs)


def _reach(pts: np.ndarray) -> np.ndarray:
    """Points on the plate -> how far they go in each of DIRS directions, then up and down."""
    return np.concatenate([(pts[:, :2] @ np.stack([np.cos(_ANG), np.sin(_ANG)])).max(axis=0),
                           [pts[:, 2].max(), -pts[:, 2].min()]])


def find_strays(g, cuts: Cuts, opts, axes: np.ndarray, tower: float) -> None:
    """A cut across a wing root can leave the wing's tip on its own. A tip that small stays
    on the piece it grows from when that piece still fits the plate: no loose bit to glue."""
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
            both = np.maximum(reach[home], _reach(pts @ to_bed.T))
            pad = step * 0.9
            if _fits(both[None, :DIRS] + pad, both[None, DIRS] + both[None, DIRS + 1] + 2 * pad, bed, tower)[0]:
                reach[home] = both
                cuts.strays.append((pts.min(axis=0) - 1.5 * step, pts.max(axis=0) + 1.5 * step, k, home))


def plan_pins(g, cuts: Cuts, keep_out: list) -> None:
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
            _pins_on_face(cuts, solid, face & (pair == pr), taken, world, n, step, 1 if ax != 1 else None, others, middle, grid)


def _pins_on_face(cuts, solid, region, taken, world, n, step, width_axis, others, middle, grid) -> None:
    from scipy import ndimage
    lab, count = ndimage.label(region)
    deep: dict[float, np.ndarray] = {}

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
            wall = PIN_WALL if r > FILAMENT_R else 0.6
            free = comp & through(depth) & ~taken
            room = ndimage.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] * step
            ok = room >= r + wall
            if not ok.any():
                continue
            picks = _spread(ok, room, grid, others, width_axis, middle, step, far=4 * r + 2,
                            most=4 if size.max() > 110 and size.min() > 40 else 2)
            pins = [Pin(world[tuple(i)], n, r, depth + 0.5, depth + 0.5) for i in picks]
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
    group: int = 0                  # hull pieces: the plate they belong to


def _solid(vertices, faces, ids: bool = False):
    from manifold3d import Error, Manifold, Mesh64
    kw = {}
    if ids:
        kw["face_id"] = np.arange(len(faces), dtype=np.uint64)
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


def _back(m, model_id: int, labels: np.ndarray | None):
    """A cut solid as (mesh, filament per face). Cut faces take the piece's main color, so
    they add no filament changes."""
    out = m.to_mesh64()
    mesh = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts, np.int64), process=False)
    if labels is None:
        return mesh, None
    paint = np.zeros(len(mesh.faces), np.int32)
    runs, ids = np.asarray(out.run_index, np.int64) // 3, np.asarray(out.run_original_id)
    for a, b, i in zip(runs[:-1], runs[1:], ids):
        if i == model_id:
            paint[a:b] = labels[np.asarray(out.face_id[a:b], np.int64)]
    area = np.bincount(paint, weights=mesh.area_faces, minlength=2)
    area[0] = 0
    paint[paint == 0] = int(np.argmax(area)) if area.any() else 1
    return mesh, paint


@dataclass
class Plan:
    opts: object
    axes: np.ndarray
    joints: list[Joint] = field(default_factory=list)
    dropped: list[Joint] = field(default_factory=list)     # left out of the print
    kept: list[tuple[str, str]] = field(default_factory=list)   # (label, why it stays on)
    cuts: Cuts | None = None

    def hull_grid(self, g):
        """The grid without the items that come off."""
        import copy
        h = copy.copy(g)
        h.v = g.v.copy()
        for j in self.joints + self.dropped:
            h.v[j.box] &= ~j.mask
        return h

    @property
    def pins(self) -> list[Pin]:
        return [j.pin for j in self.joints] + (self.cuts.pins if self.cuts else [])


# what's left hanging free under this share of the hull once the items are off is debris
SCRAP_SHARE = 0.0005


def _tidy_scraps(plan: Plan, g) -> None:
    """Bits of the hull that only hung on an item (a cable, a cover) would float free once it
    is off. They go with the item when they lie on its side of the cut; crumbs are dropped."""
    from scipy import ndimage
    joints = plan.joints + plan.dropped
    if not joints:
        return
    labels, n = ndimage.label(plan.hull_grid(g).v)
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
                box2 = tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(wide, j.box))
                mask = np.zeros([s.stop - s.start for s in box2], bool)
                mask[tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(j.box, box2))] = j.mask
                x = at[out] + [a.start - b.start for a, b in zip(wide, box2)]
                mask[x[:, 0], x[:, 1], x[:, 2]] = True
                j.box, j.mask = box2, mask
                continue
        if sizes[lab] < SCRAP_SHARE * sizes[main]:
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


def plan_items(g, parts, opts, file_turn: np.ndarray, log=print) -> Plan:
    """Decide where each item that should come off leaves the hull."""
    plan = Plan(opts, ship_axes(opts))
    turn = plan.axes @ file_turn
    items = [i for i in items_of(parts).values() if choice(i, opts) != "keep"]
    found = {i["id"]: find_joint(g, parts, i, plan.axes, turn) for i in items}
    for item in items:
        c, (j, why) = choice(item, opts), found[item["id"]]
        # racks and gear come in pairs: when one side can't come off, neither does the other
        if j is not None and item["kind"] in ("rack", "gear") and opts.item_choices.get(item["id"], "auto") == "auto":
            twin = _twin(item, items, plan.axes)
            if twin is not None and found[twin["id"]][0] is None:
                j, why = None, f"{twin['label']} can't come off, so the pair stays"
        if j is None:
            if "shows" not in why and "inside" not in why:
                plan.kept.append((item["label"], why))
                log(f"  {item['label']} stays on the hull: {why}")
            continue
        (plan.dropped if c == "remove" else plan.joints).append(j)
    _tidy_scraps(plan, g)
    if plan.joints:
        log(f"  {len(plan.joints)} item(s) print separately: {', '.join(j.item['label'] for j in plan.joints)}")
    return plan


def add_cuts(plan: Plan, g, posts, tower: float, log=print) -> None:
    """Cut the hull to fit the printer, away from the stand's posts [(x, y, z, r, depth)]
    and the items' pins."""
    if not plan.opts.fit_printer:
        return
    hull = plan.hull_grid(g)
    keep = [(np.array([x, y, z + d / 2]), max(r, d / 2) + 3.0) for x, y, z, r, d in posts]
    keep += [(j.pin.at, max(j.pin.r + 2, j.pin.down) + 2.0) for j in plan.joints]
    plan.cuts = plan_cuts(hull, plan.opts, plan.axes, keep, tower, log)
    if plan.cuts:
        find_strays(hull, plan.cuts, plan.opts, plan.axes, tower)
        plan_pins(hull, plan.cuts, keep)


def solid_around_pins(plan: Plan, g, wall_mm: float) -> np.ndarray:
    """Voxels to keep solid in a hollow print, so pin holes have walls."""
    keep = np.zeros(g.shape, bool)
    for pin in plan.pins:
        R = pin.r + wall_mm + 1.0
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


def cut_pieces(plan: Plan, g, mesh: trimesh.Trimesh, labels: np.ndarray | None, log=print) -> list[Piece]:
    """Cut the finished (painted) model along the plan. Pieces stay where they are in the
    model; Piece.turn says how each one prints."""
    from manifold3d import Manifold, OpType
    model, mid = model_solid(mesh)
    holes = [p.hole() for p in plan.pins]
    whole = model - Manifold.batch_boolean(holes, OpType.Add) if holes else model
    pieces: list[Piece] = []
    places = []
    for j in plan.joints + plan.dropped:
        keep, place = _cutters(g, j)
        places.append(place)
        if j in plan.dropped:
            continue
        part = whole ^ keep
        parts = sorted(part.decompose(), key=lambda s: -s.volume())
        parts = [s for s in parts if s.volume() > 0.03 * parts[0].volume()] if parts else []
        if not parts:
            continue
        body = Manifold.batch_boolean(parts, OpType.Add) if len(parts) > 1 else parts[0]
        m, paint = _back(body, mid, labels)
        pieces.append(Piece(j.item["label"], "item", m, paint, _face_down(j.down)))
    hull = whole - Manifold.batch_boolean(places, OpType.Add) if places else whole
    bed = pose_rotation(plan.opts.print_pose) @ plan.axes.T
    if plan.cuts is None:
        cells = {0: [s for s in hull.decompose()]}
    else:
        cells = _cut_cells(hull, plan.cuts)
    biggest = max((s.volume() for c in cells.values() for s in c), default=0.0)
    hulls = [(k, [s for s in c if s.volume() > max(2.0, SCRAP_SHARE * biggest)]) for k, c in cells.items()]
    hulls = [(k, c) for k, c in hulls if c]
    for n, (_, solids) in enumerate(hulls, start=1):
        name = "Hull" if len(hulls) == 1 else f"Hull {n} of {len(hulls)}"
        for i, s in enumerate(sorted(solids, key=lambda s: -s.volume())):
            m, paint = _back(s, mid, labels)
            pieces.append(Piece(name if i == 0 else f"{name} part {i + 1}", "hull", m, paint, bed, group=n))
    return pieces


def _cut_cells(hull, cuts: Cuts) -> dict[int, list]:
    """The hull cut into the plan's cells: cell -> its separate solids. Small scraps with
    no pin of their own go back to the piece across the cut."""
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
    own, the items and pins together, the stand on its own. Returns plates: {"name",
    "items": [(piece, mesh)], "tower"}; meshes are around the plate's middle, on z = 0."""
    W, D = bed[0] - 2 * BED_MARGIN, bed[1] - 2 * BED_MARGIN
    plates = []
    groups: dict[int, list[Piece]] = {}
    for p in pieces:
        if p.kind == "hull":
            groups.setdefault(p.group, []).append(p)
    for group in groups.values():
        meshes = [_turned(p) for p in group]
        together = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        rot, corner, fits = _turn_to_fit(together, W, D, tower)
        for m in meshes:
            m.apply_transform(rot)
            if len(meshes) > 1 and _alone(m, meshes):
                m.apply_translation([0, 0, -m.bounds[0][2]])
        if not fits:
            log(f"  {group[0].name} is bigger than the plate ({W:.0f} x {D:.0f} mm usable)")
        plates.append({"name": group[0].name, "items": list(zip(group, meshes)), "tower": corner, "fits": fits})
    small = [(p, _turned(p)) for p in pieces if p.kind in ("item", "pin")]
    if small:
        n = len([p for p, _ in small if p.kind == "item"])
        name = "Items and pins" if n and len(small) > n else "Items" if n else "Pins"
        packed = _pack(small, W, D, tower)
        for i, items in enumerate(packed, start=1):
            plates.append({"name": name if len(packed) == 1 else f"{name} {i}", "items": items,
                           "tower": _corner(W, D, tower, 1, 1), "fits": True})
    for p in pieces:
        if p.kind == "stand":
            m = _turned(p)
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
    sizes: dict[tuple, int] = {}
    for p in plan.pins:
        if p.printed:
            sizes[(p.r, p.length)] = sizes.get((p.r, p.length), 0) + 1
    out = []
    for (r, length), n in sorted(sizes.items(), reverse=True):
        for i in range(n + 1):
            out.append(Piece(f"Pin {2 * r:g} x {length:g} mm", "pin", make_pin(r, length), None, np.eye(3)))
    return out


def pin_list(plan: Plan) -> list[str]:
    """What to have at hand for assembly, in words."""
    printed: dict[float, int] = {}
    filament: list[float] = []
    for p in plan.pins:
        if p.printed:
            printed[2 * p.r] = printed.get(2 * p.r, 0) + 1
        else:
            filament.append(p.length)
    out = [f"{n} printed {d:g} mm pin(s)" for d, n in sorted(printed.items(), reverse=True)]
    if filament:
        out.append(f"{len(filament)} piece(s) of 1.75 mm filament, {min(filament):g} to {max(filament):g} mm long"
                   if min(filament) != max(filament) else f"{len(filament)} piece(s) of 1.75 mm filament, {filament[0]:g} mm long")
    return out
