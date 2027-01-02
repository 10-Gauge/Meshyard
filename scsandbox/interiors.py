"""Rooms that reach out through a ship's hull.

The game doesn't draw a ship's interior from outside, so nobody noticed walls that are built
taller than the hull over them: the upper edge of the Starlancer TAC's hangar wall stood in
front of its hangar door like a fence. What sticks out is left out of the model here.

Much of an interior may be seen from outside, through a window, an open ramp or because it is
a door or a panel in the hull. So a triangle has to go only if
- it sees a good part of the open sky, which a room behind a window or a ramp doesn't,
- the hull is right behind it, and closed there,
- it belongs to a piece that is inside otherwise, and not to one of the ship's outer doors.
A triangle that is only partly outside is cut at the hull."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from . import finemesh, models

VERSION = "1"
CELL = 0.2          # meters: how finely the hull is looked at...
FINE = 600          # ...on ships up to this many times as long, larger ones get larger cells
WAYS = 32           # lines through each spot, each looked along both ways
OPEN = 0.15         # a spot that sees this share of the sky isn't in a room...
BESIDE = 0.03       # ...or this share, in the corner beside spots that do...
NEAR = 1.0          # ...and no farther from them than this (meters)
SURELY = 0.2        # ...and a piece needs some that see this much,
LEAST = 0.5         # of this area together (square meters), or...
PART = 0.1          # ...of this share of a small piece, like the lines of a hologram
CLOSED = 0.05       # behind the hull there is less sky than this
REACH = 1.5         # meters: how far behind a spot the hull may be
DEEP = 0.5          # and how far behind the hull is looked for sky
MOSTLY = 1 / 3      # a piece with more of it outside than this is meant to be there
FACES = 200_000     # triangles looked at in one go
LARGE = 1.0         # meters: a triangle with a longer side is looked at in several spots
EDGE = 0.1          # meters: a triangle that is half outside is cut at the hull this closely
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _ways() -> np.ndarray:
    """Directions spread evenly over half a sphere, in an order where any few are, too."""
    i = np.arange(WAYS)
    z, turn = (i + 0.5) / WAYS, np.pi * (1 + 5 ** 0.5) * (i + 0.5)
    r = np.sqrt(1 - z * z)
    out = np.stack([r * np.cos(turn), r * np.sin(turn), z], axis=1)
    return np.concatenate([out[k::4] for k in (0, 2, 1, 3)]).astype(np.float32)


class Sky:
    """What a closed hull leaves to be seen of the sky. hull: its triangles (n, 3, 3) in
    meters. low and high: the corners of where it is asked about."""

    def __init__(self, hull: np.ndarray, low: np.ndarray, high: np.ndarray):
        corners = hull.reshape(-1, 3)
        low, high = np.minimum(corners.min(axis=0), low), np.maximum(corners.max(axis=0), high)
        self.cell = max(CELL, float((high - low).max()) / FINE)
        self.low = low - REACH - 1
        size = ((high + REACH + 1 - self.low) / self.cell).astype(np.int64) + 1
        self.key = np.array([size[1] * size[2], size[2], 1])
        fine = self.cell / 2     # one point of the hull in each cell of this size will do
        key = np.array([4 * size[1] * size[2], 2 * size[2], 1])
        found, cells = [], []
        for p, _ in finemesh.surface_samples(hull, 0.6 * self.cell):
            k, first = np.unique(((p - self.low) / fine).astype(np.int64) @ key, return_index=True)
            found.append(np.asarray(p[first], np.float32))
            cells.append(k)
        points, cells = np.concatenate(found), np.concatenate(cells)
        points = points[np.unique(cells, return_index=True)[1]]
        self.cells = np.unique(self._cell(points))
        box = np.array([[(low, high)[a][0], (low, high)[b][1], (low, high)[c][2]]
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)], np.float32)

        def outline(way):
            """The hull seen along one line: its nearest and farthest point in each square."""
            side = np.cross(way, [0, 0, 1] if abs(way[2]) < 0.9 else [1, 0, 0])
            side /= np.linalg.norm(side)
            flat = np.stack([side, np.cross(way, side)], axis=1).astype(np.float32)
            seen = box @ flat / self.cell
            start = np.floor(seen.min(axis=0)).astype(np.int64) - 1
            wide = np.floor(seen.max(axis=0)).astype(np.int64) - start + 2
            at = (np.floor(points @ flat / self.cell).astype(np.int64) - start) @ np.array([wide[1], 1])
            far = points @ way
            last, first = np.full(wide.prod(), -np.inf, np.float32), np.full(wide.prod(), np.inf, np.float32)
            np.maximum.at(last, at, far)
            np.minimum.at(first, at, far)
            return way, flat, start, wide, last, first
        with ThreadPoolExecutor(4) as pool:
            self.outlines = list(pool.map(outline, _ways()))

    def _cell(self, p: np.ndarray) -> np.ndarray:
        return ((p - self.low) / self.cell).astype(np.int64) @ self.key

    def at(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(share of the sky, the way to the middle of it) for these spots. Spots that see
        nothing along the first few lines count as seeing nothing."""
        p = np.asarray(p, np.float32)
        count, way_out, left = np.zeros(len(p), np.int32), np.zeros((len(p), 3), np.float32), np.arange(len(p))
        for n, (way, flat, start, wide, last, first) in enumerate(self.outlines):
            if n == WAYS // 4:
                left = left[count[left] > 0]
            q = p[left]
            at = np.clip(np.floor(q @ flat / self.cell).astype(np.int64) - start, 0, wide - 1) @ np.array([wide[1], 1])
            far = q @ way
            on, back = far > last[at], far < first[at]
            count[left] += on.astype(np.int32) + back
            way_out[left] += (on.astype(np.float32) - back)[:, None] * way
        return count / (2 * WAYS), way_out / np.maximum(np.linalg.norm(way_out, axis=1, keepdims=True), 1e-9)

    def hull_behind(self, p: np.ndarray, way: np.ndarray) -> np.ndarray:
        """How far it is from each spot to the hull, away from `way` (inf: not within REACH)."""
        out = np.full(len(p), np.inf)
        for far in np.arange(0, REACH, self.cell / 2):
            key = self._cell(p - far * way)
            hit = self.cells[np.minimum(np.searchsorted(self.cells, key), len(self.cells) - 1)] == key
            out[hit & np.isinf(out)] = far
        return out

    def sticks_out(self, p: np.ndarray, least: float = OPEN) -> np.ndarray:
        """The share of the sky at spots that lie outside a closed hull, 0 for all others and
        for those that see less than `least`."""
        out = np.zeros(len(p))
        for s in range(0, len(p), FACES):
            q = np.asarray(p[s:s + FACES], np.float32)
            sky, way = self.at(q)
            some = np.flatnonzero(sky >= least)
            far = self.hull_behind(q[some], way[some])
            some, far = some[np.isfinite(far)], far[np.isfinite(far)]
            if len(some):
                under, _ = self.at(q[some] - (far + DEEP)[:, None] * way[some])
                some = some[under < CLOSED]
                out[s + some] = sky[some]
        return out


def _corners(doc: dict, bin_: bytes, prim: dict) -> np.ndarray:
    """The corners of a primitive's triangles. Only those are read: parts share large buffers."""
    a = doc["accessors"][prim["attributes"]["POSITION"]]
    view = doc["bufferViews"][a["bufferView"]]
    first = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    at = first + models._accessor(doc, bin_, prim["indices"]).astype(np.int64).reshape(-1) * (view.get("byteStride") or 12)
    return np.frombuffer(bin_, np.uint8)[at[:, None] + np.arange(12)].copy().view("<f4").reshape(-1, 3)


def _pieces(doc: dict, bin_: bytes) -> tuple[list, list]:
    """(the hull's triangles in meters, [(node, number of the primitive, triangles)] of the
    interior). Its windows count as hull, which may have none of its own there, and so do the
    doors and other parts of the hull that some interiors bring along (the 600i)."""
    nodes = doc.get("nodes", [])
    meshes, materials = doc.get("meshes", []), doc.get("materials", [])
    hull, rooms = [], []
    todo = [(k, np.eye(4), False) for k in doc.get("scenes", [{}])[doc.get("scene", 0)].get("nodes", [])]
    seen = set()
    while todo:
        k, world, room = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        nd = nodes[k]
        world, room = world @ models._node_matrix(nd), room or str(nd.get("name") or "").lower().startswith("interior_")
        todo += [(c, world, room) for c in nd.get("children", [])]
        mesh = meshes[nd["mesh"]] if nd.get("mesh") is not None else {}
        indoors = room and "/exterior/" not in str(mesh.get("name") or "").replace("\\", "/").lower()
        for n, prim in enumerate(mesh.get("primitives", [])):
            if prim.get("mode", 4) != 4 or prim.get("indices") is None or "POSITION" not in prim.get("attributes", {}):
                continue
            t = (_corners(doc, bin_, prim) @ world[:3, :3].T + world[:3, 3]).astype(np.float32).reshape(-1, 3, 3)
            i = prim.get("material")
            material = str(materials[i].get("name") or "").lower() if i is not None else ""
            if not indoors or "glass" in material or "_exterior_" in material:
                hull.append(t)
            else:
                rooms.append((k, n, t))
    return hull, rooms


def _cut(sky: Sky, t: np.ndarray, sure: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What is left of these triangles inside the hull: (which of them stay whole, and for
    each part of the others which triangle it is from and its corners in that one's).
    sure: spots of the same piece that are outside."""
    near = cKDTree(sure)
    of, corners = np.arange(len(t)), np.repeat(np.eye(3)[None], len(t), axis=0)
    whole, parts = np.zeros(len(t), bool), []
    first = True
    while len(of):
        now = corners @ t[of]
        middle = now.mean(axis=1, keepdims=True)
        spots = np.concatenate([middle, 0.9 * now + 0.1 * middle], axis=1)
        spots = spots.reshape(-1, 3)
        share = sky.sticks_out(spots, BESIDE)
        beside = np.flatnonzero((share > 0) & (share < OPEN))
        if len(beside):
            share[beside[np.isinf(near.query(spots[beside], distance_upper_bound=NEAR)[0])]] = 0
        out = share.reshape(-1, 4) > 0
        side = np.linalg.norm(now[:, [1, 2, 0]] - now, axis=2)
        small = side.max(axis=1) < EDGE
        stays = ~out.any(axis=1) | (small & ~out[:, 0])
        if first:
            whole[of[stays]] = True
        else:
            parts.append((of[stays], corners[stays]))
        more = ~stays & ~out.all(axis=1) & ~small
        of, c, longest = of[more], corners[more], side[more].argmax(axis=1)
        row = np.arange(len(of))
        a, b, far = (c[row, (longest + i) % 3] for i in range(3))
        half = (a + b) / 2
        corners = np.concatenate([np.stack([a, half, far], axis=1), np.stack([half, b, far], axis=1)])
        of, first = np.concatenate([of, of]), False
    if not parts:
        return whole, np.zeros(0, np.int64), np.zeros((0, 3, 3))
    return whole, np.concatenate([x for x, _ in parts]), np.concatenate([x for _, x in parts])


def outside(hull: list, rooms: list) -> dict[tuple[int, int], tuple]:
    """{(node, primitive): what _cut() leaves of it}, for pieces that stick out of the hull."""
    if not hull or not rooms:
        return {}
    which = np.repeat(np.arange(len(rooms)), [len(t) for _, _, t in rooms])
    t = np.concatenate([t for _, _, t in rooms])
    corners = t.reshape(-1, 3)
    sky = Sky(np.concatenate(hull), corners.min(axis=0), corners.max(axis=0))
    spots, area = t.mean(axis=1), np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    large = np.flatnonzero((np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2) > LARGE).any(axis=1))
    if len(large):
        more = list(finemesh.surface_samples(t[large], LARGE / 4))
        of = large[np.concatenate([x for _, x in more])]
        small = np.ones(len(t), bool)
        small[large] = False
        spots = np.concatenate([spots[small], *(x for x, _ in more)])
        area = np.concatenate([area[small], area[of] / np.bincount(of, minlength=len(t))[of]])
        which = np.concatenate([which[small], which[of]])
    open_ = sky.sticks_out(spots)
    if not open_.any():
        return {}
    piece = np.unique([k for k, _, _ in rooms], return_inverse=True)[1]
    out, all_ = (np.bincount(piece[which], area * x) for x in (open_ > 0, 1.0))
    surely = np.bincount(piece[which], area * (open_ >= SURELY))
    some = (out < MOSTLY * all_) & (surely >= np.clip(PART * all_, 0.1 * LEAST, LEAST))
    left = {}
    for r in np.flatnonzero(some[piece]):
        k, n, own = rooms[r]
        what = _cut(sky, own, spots[(open_ > 0) & (piece[which] == piece[r])])
        if not what[0].all():
            left[k, n] = what
    return left


def hide(glb: Path, log=print) -> int:
    """Leave out what sticks out of a ship's hull from its interior; returns triangles changed.
    Looked at once per model file."""
    mark = glb.with_name(glb.name + ".rooms")
    try:
        if mark.read_text(encoding="utf-8") == f"{VERSION}:{glb.stat().st_mtime_ns}":
            return 0
    except OSError:
        pass
    doc, bin_, version = models._read_glb(glb)
    count = 0
    if any(str(nd.get("name") or "").lower().startswith("interior_") for nd in doc.get("nodes", [])):
        count = _leave_out(doc, bytearray(bin_), outside(*_pieces(doc, bin_)), lambda b: models._write_glb(glb, doc, bytes(b), version))
    if count:
        log(f"left out or cut {count} triangle(s) of the interior that stick out of the hull")
    try:
        mark.write_text(f"{VERSION}:{glb.stat().st_mtime_ns}", encoding="utf-8")
    except OSError:
        pass
    return count


def _mixed(doc: dict, bin_: bytes, accessor: int, rows: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Values of a vertex attribute between three vertices each: rows (n, 3), share (n, 3)."""
    a = doc["accessors"][accessor]
    view, kind, wide = doc["bufferViews"][a["bufferView"]], np.dtype(TYPES[a["componentType"]]), WIDE[a["type"]]
    each = kind.itemsize * wide
    at = view.get("byteOffset", 0) + a.get("byteOffset", 0) + rows.reshape(-1, 1) * (view.get("byteStride") or each)
    x = np.frombuffer(bin_, np.uint8)[at + np.arange(each)].copy().view(kind).reshape(len(rows), 3, wide).astype(np.float64)
    if a.get("normalized"):
        x = np.maximum(x / np.iinfo(kind).max, -1.0)
    return np.einsum("nk,nkw->nw", share, x).astype("<f4")


def _leave_out(doc: dict, bin_: bytearray, left: dict, save) -> int:
    """Give each of these pieces a mesh of its own with only what is left of it."""
    old, own, count = bytes(bin_), {}, 0

    def store(data: np.ndarray, kind: str, target: int, **more) -> int:
        bin_.extend(b"\0" * (-len(bin_) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": data.nbytes, "target": target})
        bin_.extend(data.tobytes())
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "count": len(data), "type": kind,
                                 "componentType": 5126 if data.dtype.kind == "f" else 5125, **more})
        return len(doc["accessors"]) - 1
    for (k, n), (whole, of, corners) in left.items():
        nd = doc["nodes"][k]
        if k not in own:        # other rooms may use the same mesh, where nothing sticks out
            own[k] = {**doc["meshes"][nd["mesh"]], "primitives": [dict(p) for p in doc["meshes"][nd["mesh"]]["primitives"]]}
            doc["meshes"].append(own[k])
            nd["mesh"] = len(doc["meshes"]) - 1
        prim = own[k]["primitives"][n]
        faces = models._accessor(doc, old, prim["indices"]).astype(np.int64).reshape(-1, 3)
        count += int((~whole).sum())
        if len(of) and not any(x.startswith("JOINTS") for x in prim["attributes"]):
            rows, share, attributes = np.repeat(faces[of], 3, axis=0), corners.reshape(-1, 3), {}
            for name, accessor in prim["attributes"].items():
                data = _mixed(doc, old, accessor, rows, share)
                more = {"min": data.min(axis=0).tolist(), "max": data.max(axis=0).tolist()} if name == "POSITION" else {}
                attributes[name] = store(data, doc["accessors"][accessor]["type"], 34962, **more)
            own[k]["primitives"].append({**{x: y for x, y in prim.items() if x != "targets"}, "attributes": attributes,
                                         "indices": store(np.arange(len(rows), dtype="<u4"), "SCALAR", 34963)})
        prim["indices"] = store(faces[whole].astype("<u4").reshape(-1), "SCALAR", 34963) if whole.any() else None
    for k, mesh in own.items():
        mesh["primitives"] = [p for p in mesh["primitives"] if p.get("indices", 0) is not None]
        if not mesh["primitives"]:
            del doc["nodes"][k]["mesh"]
    if count:
        doc["buffers"][0]["byteLength"] = len(bin_)
        save(bin_)
    return count
