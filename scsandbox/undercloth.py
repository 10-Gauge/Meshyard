"""Skin and shirts that lie under other clothes, kept there when a figure is posed.

The game splits its bodies (and shirts and undersuits) into named zones. Every worn item
lists the zones it covers, each on a layer, and only the top layer of a zone is drawn. A
print needs the body inside its clothes to stay solid, so its covered zones are sunk under
the cloth instead of left out, and what can be seen of it from anywhere stays where it is.
A covered part of a shirt is left out, as in the game.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

from . import catalog, models, tools
from .installs import Install

# The meshes name their zones by a hash. These are the ones a body has, named by comparing
# the meshes with the zones their records list.
_SIDES = {
    "shoulder": (1353240489, 1020047223), "arm01": (3734923156, 1220857574), "arm02": (2158656605, 2495460195),
    "arm03": (2786327254, 601819236), "arm04": (720472639, 1733366137), "arm05": (223569136, 2977709874),
    "hand": (3335329176, 998859158), "leg01": (305801918, 52402792), "leg02": (4216078907, 410468673),
    "leg03": (3307813788, 2526608570), "leg04": (1310796465, 3186933963), "foot": (2816120557, 3312375675)}
ZONES = {2432608691: "vneck_zone", 3955070026: "torso01_zone", 320886823: "torso02_zone", 3157836472: "torso03_zone",
         3044089349: "torso04_zone", 522799459: "underwear_zone", 232552810: "hips_zone",
         3553630895: "underwear_top_zone",
         **{h: f"{side}_{name}_zone" for name, pair in _SIDES.items() for side, h in zip("lr", pair)}}
SINK_M = 0.012          # how far a layer goes under the next one (meters)
SINK_SHARE = 0.35       # but no more of a thin part (a wrist, a toe) than this
POKE_M = 0.06           # skin with its cloth no deeper than this below it sticks through
MARGIN_M = 0.006        # how far under the cloth what stuck out goes
AROUND_M = (0.03, 0.008)    # how much of the surface says which way is out; between fingers
OPENING_M2 = 0.006      # a bare spot this big in covered skin is an opening in the clothes
SETTLE = 4              # times to look again after a pose
FADE_M = 0.03           # from what is visible to the full depth
VIEWS = 3               # directions something has to be seen from; one may be a gap between samples
SEEN_CELL_M = 0.006     # how fine the check of what can be seen is


# --- which zones are covered -------------------------------------------------------

def read_zones(data: bytes) -> list[tuple[str | None, int]]:
    """[(zone name or None, triangles)] for each part of a .skinm file, in file order."""
    if data[:4] != b"#ivo":
        return []
    count, table = struct.unpack_from("<II", data, 8)
    chunks = [struct.unpack_from("<IIQ", data, table + 16 * i) for i in range(count)]
    start = next((o for kind, _, o in chunks if kind == 0xB8757777), None)
    if start is None:
        return []
    n = struct.unpack_from("<I", data, start + 16)[0]
    records = start + 168
    hashes = records + 48 * n
    end = data.find(struct.pack("<I", 0xEECDC168), hashes)      # the triangles follow the zone hashes
    if n > 4096 or end < 0:
        return []
    names = struct.unpack_from(f"<{(end - hashes) // 4}I", data, hashes)
    out = []
    for i in range(n):
        _, zone, _, indices = struct.unpack_from("<HHII", data, records + 48 * i)
        out.append((ZONES.get(names[zone]) if zone < len(names) else None, indices // 3))
    return out


def mesh_zones(install: Install, settings: dict, skin: str) -> list[tuple[str | None, int]]:
    """read_zones of a worn mesh of the game (kept per build)."""
    rel = skin.replace("\\", "/").removeprefix("Data/")
    cache = models.models_dir(install) / "skins" / (re.sub(r"[^A-Za-z0-9._-]+", "_", rel)[:150] + ".zones.json")
    try:
        return [tuple(x) for x in json.loads(cache.read_text(encoding="utf-8"))]
    except (OSError, ValueError):
        pass
    root = catalog.build_dir(install) / "extracted"
    path = "Data/" + rel + "m"
    src = models._find_case_insensitive(root, path) if root.is_dir() else None
    if src is None:
        real = models._real_path(install, settings, path) or path
        tools.run(settings, "extract_files", install, out=str(root), filter=real)
        src = models._find_case_insensitive(root, real)
    zones = read_zones(src.read_bytes()) if src else []
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(zones), encoding="utf-8")
    return zones


def covers(record: dict | None) -> dict[str, tuple[int, set[int]]]:
    """{zone: (its layer, the lower layers it leaves visible)} of an item's record. Zones
    whose cover depends on something else are left out."""
    out = {}

    def walk(o):
        if isinstance(o, dict):
            if o.get("_Type_") == "SCItemClothingParams":
                for c in o.get("Chunks") or []:
                    if c.get("MeshChunk") and not c.get("VisibilityConditions"):
                        out[c["MeshChunk"]] = (int(c.get("Layer") or 0), {int(v) for v in c.get("VisibleLayers") or []})
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(record)
    return out


def layers_over(zone: str | None, own: dict, others: list[dict]) -> int:
    """How many layers of other items hide a zone of a mesh. own: covers() of the mesh's
    item, {} for the body."""
    layer = own.get(zone, (0, ()))[0]
    return len({o[zone][0] for o in others if zone in o and o[zone][0] > layer and layer not in o[zone][1]})


# --- moving them under --------------------------------------------------------------

def _directions(n: int = 42) -> np.ndarray:
    i = np.arange(n) + 0.5
    z, a = 1 - 2 * i / n, np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=1)


def _samples(tri: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points all over some triangles, no farther apart than step, and their triangle."""
    longest = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    pieces = np.clip(np.ceil(longest / step), 1, 64).astype(int)
    points, owner = [], []
    for k in np.unique(pieces):
        which = np.flatnonzero(pieces == k)
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        w = np.stack([i[keep], j[keep], k - i[keep] - j[keep]], axis=1) / k
        points.append(np.einsum("sw,twx->tsx", w, tri[which]).reshape(-1, 3))
        owner.append(np.repeat(which, len(w)))
    return np.concatenate(points), np.concatenate(owner)


def seen(tri: np.ndarray, cell: float = SEEN_CELL_M, ask: np.ndarray | None = None) -> np.ndarray:
    """Which triangles (N x 3 x 3) can be seen from anywhere around, past all the others.
    ask: the ones to find out about, if not all."""
    points, owner = _samples(tri, cell * 0.45)
    points = points.astype(np.float32)
    mine = np.arange(len(points)) if ask is None else np.flatnonzero(ask[owner])
    views = np.zeros(len(tri), int)
    for d in _directions():
        side = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        x, y = points @ side.astype(np.float32), points @ np.cross(d, side).astype(np.float32)
        x, y = ((x - x.min()) / cell).astype(np.int64), ((y - y.min()) / cell).astype(np.int64)
        at = x * (y.max() + 1) + y
        depth = points @ d.astype(np.float32)
        front = np.full(at.max() + 1, -np.inf, np.float32)
        np.maximum.at(front, at, depth)
        views[np.unique(owner[mine[depth[mine] >= front[at[mine]] - cell * 0.5]])] += 1
        mine = mine[views[owner[mine]] < VIEWS]     # the rest still to be seen
        if not len(mine):
            break
    return views >= VIEWS


class Cloth:
    """Points all over some triangles (N x 3 x 3), and the way each faces."""

    def __init__(self, tri: np.ndarray):
        from scipy.spatial import cKDTree
        points, owner = _samples(tri, 0.004) if len(tri) else (np.zeros((1, 3)) + 1e6, np.zeros(1, int))
        self.tree, self.facing = cKDTree(points), _facing(tri)[owner] if len(tri) else np.zeros((1, 3))


def _facing(t: np.ndarray) -> np.ndarray:
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def poking(tri: np.ndarray, cloth: Cloth) -> np.ndarray:
    """How far (meters) each triangle sticks out through the cloth right below it, facing the
    same way; 0 where there is none: the game's bodies are often wider than the pants that
    hide them."""
    out = np.zeros(len(tri))
    if not len(tri):
        return out
    mid, n = tri.mean(axis=1), _facing(tri)
    for deep in np.arange(0.0, POKE_M + 0.001, 0.003):
        d, i = cloth.tree.query(mid - n * deep, distance_upper_bound=0.006, workers=-1)
        hit = np.isfinite(d)
        hit[hit] = (cloth.facing[i[hit]] * n[hit]).sum(axis=1) > 0.4
        out[hit & (out == 0)] = deep + 0.001
    return out


def _room(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    """How far some points can go inward: a share of the way to the other side of the arm,
    wrist or toe. n: the way out at each."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(v).query(v, k=min(400, len(v)), distance_upper_bound=0.1, workers=-1)
    d, i = d.reshape(len(v), -1), i.reshape(len(v), -1)
    ok = np.isfinite(d)
    i = np.minimum(i, len(v) - 1)
    across = ok & (np.einsum("ax,abx->ab", n, n[i]) < -0.5) & (np.einsum("ax,abx->ab", n, v[i] - v[:, None]) < 0)
    thick = np.where(across, d, np.inf).min(axis=1)
    return np.minimum(np.where(np.isfinite(thick), thick, 0.1 if len(v) > 400 else 0.0) * SINK_SHARE, POKE_M)


def outward(mesh, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the way out of the body at some of its points, how clear it is from 0 to 1): the mean
    direction of the surface around them. A point's own normal can turn back on itself (the
    rim of underwear). Fingers and toes are looked at more closely: all of them together
    face every way."""
    t = _triangles(mesh)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    middle, v = t.mean(axis=1), np.asarray(mesh.vertices)[points]
    out, clear = _mean_way(middle, n, v, AROUND_M[0])
    vague = np.flatnonzero(clear < 0.5)
    if len(vague):
        close, sure = _mean_way(middle, n, v[vague], AROUND_M[1])
        better = sure > clear[vague]
        out[vague[better]], clear[vague[better]] = close[better], sure[better]
    return out, np.clip((clear - 0.15) / 0.3, 0.0, 1.0)


def _mean_way(middle: np.ndarray, n: np.ndarray, v: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    tree = cKDTree(middle)
    near = tree.query_ball_point(v, radius, workers=-1)
    count = np.array([len(x) for x in near])
    column = np.concatenate([np.asarray(x, int) for x in near])
    at = csr_matrix((np.ones(len(column)), (np.repeat(np.arange(len(v)), count), column)), shape=(len(v), len(n)))
    out = at @ n
    clear = np.linalg.norm(out, axis=1) / np.maximum(at @ np.linalg.norm(n, axis=1), 1e-12)
    few = np.linalg.norm(out, axis=1) < 1e-12
    if few.any():
        out[few], clear[few] = n[tree.query(v[few])[1]], 0.0
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12), clear


class Under:
    """The covered part of a body: goes under the cloth over it, never more than it has room
    for, and not at all at its edge beside bare skin."""

    def __init__(self, mesh, depth: np.ndarray):
        from scipy.spatial import cKDTree
        self.mesh, self.faces = mesh, np.flatnonzero(depth > 0)
        f = np.asarray(mesh.faces)
        self.moving = np.unique(f[self.faces])
        stay = np.unique(f[depth == 0])
        v = np.asarray(mesh.vertices)
        self.edge = np.full(len(v), np.inf)     # from the nearest bare skin
        if len(stay):
            self.edge[self.moving] = cKDTree(v[stay]).query(v[self.moving], workers=-1)[0]
        want = np.zeros(len(v))
        np.maximum.at(want, f[self.faces].ravel(), np.repeat(depth[self.faces] * SINK_M, 3))
        want = (want * np.clip(self.edge / FADE_M, 0.0, 1.0))[self.moving]
        n, clear = outward(mesh, self.moving)
        v = np.array(v, float)
        v[self.moving] -= n * np.minimum(want, _room(v[self.moving], n) * clear)[:, None]
        mesh.vertices = v

    def settle(self, cloth: Cloth) -> None:
        """After a pose: what sticks out through the cloth goes back under it."""
        base, f = np.array(self.mesh.vertices, float), np.asarray(self.mesh.faces)[self.faces]
        n, clear = outward(self.mesh, self.moving)
        room, total = _room(base[self.moving], n) * clear, np.zeros(len(base))
        steep = np.clip(self.edge * 6 / FADE_M, 0.0, 1.0)
        for _ in range(SETTLE):
            out = poking(np.asarray(self.mesh.vertices)[f], cloth)
            if not out.any():
                break
            more = np.zeros(len(base))
            np.maximum.at(more, f.ravel(), np.repeat(np.where(out > 0, out + MARGIN_M, 0.0), 3))
            total += more * steep
            v = base.copy()
            v[self.moving] -= n * np.minimum(total[self.moving], room)[:, None]
            self.mesh.vertices = v


def tuck(meshes: list, zones: dict[int, list], items: dict[str, dict]) -> tuple[list, dict[int, np.ndarray]]:
    """Take away what the game hides of the lower clothes and move the covered body inward,
    in place. meshes: [(label, skin, mesh)], zones: mesh_zones() by place in meshes, items:
    covers() by label. Returns the covered bodies, to settle after a pose, and which
    triangles are gone by place in meshes."""
    depths, gone = {}, {}
    for k, (label, _, m) in enumerate(meshes):
        parts = zones.get(k) or []
        if sum(n for _, n in parts) != len(m.faces):
            continue        # not split into zones, or not the same mesh
        others = [c for l, c in items.items() if l != label]
        depth = np.repeat([layers_over(z, items.get(label, {}), others) for z, _ in parts], [n for _, n in parts])
        if not depth.any():
            continue
        if label in items:
            gone[k] = depth > 0
        else:
            depths[k] = depth
    for k, away in gone.items():
        meshes[k][2].faces = np.asarray(meshes[k][2].faces)[~away]
    if not depths:
        return [], gone
    first = np.cumsum([0] + [len(m.faces) for _, _, m in meshes])
    hidden = [depths[k] > 0 if k in depths else np.zeros(len(m.faces), bool) for k, (_, _, m) in enumerate(meshes)]
    visible = seen(np.concatenate([_triangles(m) for _, _, m in meshes]), ask=np.concatenate(hidden))
    cloth = cloth_over(meshes, items)
    under = []
    for k, depth in depths.items():
        stays = visible[first[k]:first[k + 1]].copy()
        maybe = np.flatnonzero(stays & (depth > 0))
        stays[maybe[poking(_triangles(meshes[k][2])[maybe], cloth) > 0]] = False
        stays = _openings(_triangles(meshes[k][2]), depth > 0, stays)
        if ((depth > 0) & ~stays).any():
            under.append(Under(meshes[k][2], np.where(stays, 0, depth)))
    for u in under:
        u.settle(cloth)
    return under, gone


def _openings(tri: np.ndarray, hidden: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """The bare triangles of hidden zones that are an opening in the clothes (a collar, an
    open jacket): next to skin that isn't hidden, or a good piece of it. Lone specks aren't."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    keep = np.flatnonzero(bare | ~hidden)
    if not len(keep):
        return bare
    _, spot = np.unique(np.round(tri[keep].reshape(-1, 3), 5), axis=0, return_inverse=True)
    n = len(keep)
    link = coo_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), n + spot.reshape(-1))), shape=(n + spot.max() + 1,) * 2)
    piece = connected_components(link, directed=False)[1][:n]
    area = np.linalg.norm(np.cross(tri[keep, 1] - tri[keep, 0], tri[keep, 2] - tri[keep, 0]), axis=1) / 2
    size = np.bincount(piece, area * bare[keep] * hidden[keep])
    beside = np.bincount(piece, ~hidden[keep]) > 0
    out = ~hidden
    out[keep] |= (beside & (size > OPENING_M2 / 10))[piece] | (size > OPENING_M2)[piece]
    return out


def _triangles(m) -> np.ndarray:
    return np.asarray(m.vertices)[np.asarray(m.faces)]


def cloth_over(meshes: list, items: dict[str, dict]) -> Cloth:
    """The surface of everything worn that covers some zone."""
    over = [_triangles(m) for l, _, m in meshes if items.get(l)]
    return Cloth(np.concatenate(over) if over else np.zeros((0, 3, 3)))
