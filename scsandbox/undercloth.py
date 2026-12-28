"""Skin and shirts that lie under other clothes, kept there when a figure is posed.

The game splits its bodies (and shirts and undersuits) into named zones. Every worn item
lists the zones it covers, each on a layer, and only the top layer of a zone is drawn. A
print needs the body inside its clothes to stay solid, so its covered zones are sunk under
the cloth instead of left out, and what can be seen of it from anywhere stays where it is.
A covered part of a shirt is left out, as in the game.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import catalog, models, parallel, tools
from .installs import Install
from .rig import same_spots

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
VERSION = 5             # bump when tuck() changes, so that what tuck_once() kept is made again
SINK_M = 0.012          # how far a layer goes under the next one (meters)
SINK_SHARE = 0.35       # but no more of a thin part (a wrist, a toe) than this
POKE_M = 0.06           # skin with its cloth no deeper than this below it sticks through
MARGIN_M = 0.006        # how far under the cloth what stuck out goes
PUSH_M = 0.03           # clothes no farther out through others than this stick through too
DEEP_M = 0.09           # clothes this far inside others are left out: a kneeling hem moves up by less
AROUND_M = (0.03, 0.008)    # how much of the surface says which way is out; between fingers
FLATTEN = (1, 3)        # how many triangles around what still shows are flattened, each time
STEP_M = 0.004          # and how far that goes in as well
HEM_M = 0.01            # points this close move together
OPENING_M2 = 0.006      # a bare spot this big in covered skin is an opening in the clothes
SETTLE = 4              # times to look again after a pose
FADE_M = 0.03           # from what is visible to the full depth
VIEWS = 3               # directions something has to be seen from; one may be a gap between samples
HANG_M = 0.15           # how far up from its edge a hem goes along with the thigh under it
HANG_PUSH_M = 0.015     # how far it is lifted off the thigh at most, after that
CROSSING_M2 = 0.0003    # less than this of the pants outside a jacket is left alone
AT_ONCE = 6             # directions looked from at a time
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
    """Points all over some triangles, about step apart, and their triangle: in rows along
    the longest edge, none on the edges, where the next triangle would have them too."""
    edges = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
    at, first = np.arange(len(tri)), edges.argmax(axis=1)
    tri = np.stack([tri[at, (first + k) % 3] for k in range(3)], axis=1)
    longest = edges.max(axis=1)
    high = 2 * _area(tri) / np.maximum(longest, 1e-12)
    along, rows = (np.clip(np.ceil(size / step), 1, 64).astype(int) for size in (longest, high))
    points, owner = [], []
    for code in np.unique(along * 100 + rows):
        which = np.flatnonzero(along * 100 + rows == code)
        n, m = divmod(int(code), 100)
        w = []
        for up in (np.arange(m) + 0.5) / m:
            k = max(int(np.ceil(n * (1 - up))), 1)
            x = (np.arange(k) + 0.5) / k * (1 - up)
            w.append(np.stack([1 - up - x, x, np.full(k, up)], axis=1))
        w = np.concatenate(w)
        points.append(np.einsum("sw,twx->tsx", w, tri[which]).reshape(-1, 3))
        owner.append(np.repeat(which, len(w)))
    return np.concatenate(points), np.concatenate(owner)


def seen(tri: np.ndarray, cell: float = SEEN_CELL_M, ask: np.ndarray | None = None, enough: int = VIEWS) -> np.ndarray:
    """Which triangles (N x 3 x 3) can be seen from anywhere around, past all the others.
    ask: the ones to find out about, if not all. enough: from how many directions."""
    points, owner = _samples(tri, cell * 0.45)
    points = points.astype(np.float32)
    mine, whose = (points, owner) if ask is None else (points[ask[owner]], owner[ask[owner]])
    views = np.zeros(len(tri), int)
    corners = np.array(list(itertools.product(*zip(points.min(axis=0), points.max(axis=0)))), np.float32)

    def look(d):
        side = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        turn = np.stack([side / cell, np.cross(d, side) / cell, d], axis=1).astype(np.float32)
        low = (corners @ turn).min(axis=0)
        wide, high = ((corners @ turn).max(axis=0) - low)[:2].astype(int) + 3
        front = np.full(wide * high, -np.inf, np.float32)

        def placed(some):       # a block at a time stays in the processor's own memory
            for k in range(0, len(some), 32768):
                q = some[k:k + 32768] @ turn
                x, y = ((q[:, a] - low[a] + 1).astype(np.int64) for a in (0, 1))
                yield k, x * high + y, q[:, 2].copy()
        for _, at, depth in placed(points):
            np.maximum.at(front, at, depth)
        shown = np.zeros(len(tri), bool)
        for k, at, depth in placed(mine):
            shown[whose[k:k + 32768][depth >= front[at] - cell * 0.5]] = True
        return shown
    with ThreadPoolExecutor(AT_ONCE) as pool:
        ways = _directions()
        for k in range(0, len(ways), AT_ONCE):
            for shown in pool.map(look, ways[k:k + AT_ONCE]):
                views += shown
            left = views[whose] < enough     # the rest still to be seen
            mine, whose = mine[left], whose[left]
            if not len(mine):
                break
    return views >= enough


class Cloth:
    """Points all over some triangles (N x 3 x 3), and the way each faces."""

    def __init__(self, tri: np.ndarray):
        from scipy.spatial import cKDTree
        points, owner = _samples(tri, 0.004) if len(tri) else (np.zeros((1, 3)) + 1e6, np.zeros(1, int))
        # (a tree made this way takes a third of the time, and finds the same)
        self.tree, self.facing = cKDTree(points, compact_nodes=False, balanced_tree=False), _facing(tri)[owner] if len(tri) else np.zeros((1, 3))


def _facing(t: np.ndarray) -> np.ndarray:
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def poking(tri: np.ndarray, cloth: Cloth, most: float = POKE_M) -> np.ndarray:
    """How far (meters) each triangle sticks out through the cloth right below it, facing the
    same way, up to most; 0 where there is none: the game's bodies are often wider than the pants that
    hide them."""
    out = np.zeros(len(tri))
    if not len(tri):
        return out
    mid, n = tri.mean(axis=1), _facing(tri)
    # nothing is found nearer than the nearest cloth, so most need few of the steps
    near = cloth.tree.query(mid, distance_upper_bound=most + 0.007, workers=parallel.workers(mid))[0]
    left = np.flatnonzero(np.isfinite(near))
    for deep in np.arange(0.0, most + 0.001, 0.003):
        now = left[near[left] <= deep + 0.0061]
        if not len(now):
            continue
        d, i = cloth.tree.query(mid[now] - n[now] * deep, distance_upper_bound=0.006, workers=parallel.workers(now))
        hit = np.isfinite(d)
        hit[hit] = (cloth.facing[i[hit]] * n[now[hit]]).sum(axis=1) > 0.4
        out[now[hit]] = deep + 0.001
        left = left[out[left] == 0]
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


def _near(v: np.ndarray, radius: float):
    """A matrix that evens out values at some points: the mean of those around each, the
    nearest counting most."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    tree = cKDTree(v)
    p = tree.sparse_distance_matrix(tree, radius, output_type="ndarray")
    m = csr_matrix((1.0 - p["v"] / radius, (p["i"], p["j"])), shape=(len(v), len(v)))
    return csr_matrix(m.multiply(1 / np.maximum(np.asarray(m.sum(axis=1)), 1e-12)))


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
        self.mesh, self.faces, self.folds = mesh, np.flatnonzero(depth > 0), False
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
        n, room = self._way_in()
        v = np.array(v, float)
        v[self.moving] -= n * np.minimum(want, room)[:, None]
        mesh.vertices = v

    @classmethod
    def again(cls, mesh, faces: np.ndarray, edge: np.ndarray, folds: bool) -> "Under":
        """One of a mesh that was tucked in before."""
        self = cls.__new__(cls)
        self.mesh, self.faces, self.folds = mesh, faces, folds
        self.moving = np.unique(np.asarray(mesh.faces)[faces])
        self.edge = np.full(len(mesh.vertices), np.inf)
        self.edge[self.moving] = edge
        return self

    def _way_in(self) -> tuple[np.ndarray, np.ndarray]:
        """(the way out, how far they can go in) at the points to move, evened out: the two
        sides of a hem have to move together, or it crumples."""
        v = np.asarray(self.mesh.vertices)[self.moving]
        n, clear = outward(self.mesh, self.moving)
        room = _room(v, n) * clear
        near = _near(v, HEM_M)
        for _ in range(2):
            n, room = near @ n, near @ room
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), room

    def settle(self, cloth: Cloth) -> None:
        """After a pose: what sticks out through the cloth goes back under it."""
        base, f = np.array(self.mesh.vertices, float), np.asarray(self.mesh.faces)[self.faces]
        (n, room), total = self._way_in(), np.zeros(len(base))
        even = _near(base[self.moving], HEM_M)
        steep = np.clip(self.edge * 6 / FADE_M, 0.0, 1.0)
        for _ in range(SETTLE):
            out = poking(np.asarray(self.mesh.vertices)[f], cloth)
            if not out.any():
                break
            more = np.zeros(len(base))
            np.maximum.at(more, f.ravel(), np.repeat(np.where(out > 0, out + MARGIN_M, 0.0), 3))
            total += more * steep
            total[self.moving] = np.maximum(total[self.moving], even @ total[self.moving])
            v = base.copy()
            v[self.moving] -= n * np.minimum(total[self.moving], room)[:, None]
            self.mesh.vertices = v

    def smooth_away(self, meshes: list) -> None:
        """What still shows in a fold (the seat, the hips of a kneeling figure), where there
        is no way in to go: flattened to the level of the hidden skin around it."""
        tri = [_triangles(m) for _, _, m in meshes]
        at = next(k for k, (_, _, m) in enumerate(meshes) if m is self.mesh)
        start = sum(len(t) for t in tri[:at])
        f = np.asarray(self.mesh.faces)
        v = np.array(self.mesh.vertices, float)
        spot = same_spots(v, 6)
        free = np.zeros(len(v), bool)
        free[self.moving] = True
        free = np.bincount(spot, ~(free & (self.edge > FADE_M))) == 0      # with all its copies
        mine = self.faces[free[spot[f[self.faces]]].all(axis=1)]
        ask = np.zeros(sum(len(t) for t in tri), bool)
        ask[start + mine] = True
        for rings in FLATTEN:
            shows = np.flatnonzero(seen(np.concatenate(tri), ask=ask, enough=1) & ask) - start
            shows = shows[_pieces(tri[at][shows])[1] < OPENING_M2]
            if not len(shows):
                break
            patch = np.zeros(len(free), bool)
            patch[spot[f[shows]]] = True
            for _ in range(rings):
                patch[spot[f[patch[spot[f]].any(axis=1)]]] = True
            points = np.flatnonzero((patch & free)[spot])
            way = np.zeros_like(v)
            way[points] = outward(self.mesh, points)[0]
            step = _stretched(v, spot, f, patch & free) - v
            v += step - way * (np.maximum((step * way).sum(axis=1), 0.0) + STEP_M * patch[spot])[:, None]
            self.mesh.vertices = v
            tri[at] = _triangles(self.mesh)


def _stretched(v: np.ndarray, spot: np.ndarray, f: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """The points with those of a patch spread evenly between the points around it.
    spot: which points are the same one, patch: by spot."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import splu
    g = spot[f]
    a, b = np.concatenate([g, g[:, [1, 2, 0]]]).ravel(), np.concatenate([g[:, [1, 2, 0]], g]).ravel()
    use = patch[a] & (a != b)
    n = len(patch)
    link = csr_matrix((np.ones(use.sum()), (a[use], b[use])), shape=(n, n))
    link.data[:] = 1.0
    where = np.zeros((n, 3))
    where[spot] = v
    inside = np.flatnonzero(patch & (np.asarray(link.sum(axis=1)).ravel() > 0))
    if not len(inside):
        return v
    rows = link[inside]
    fixed = np.ones(n, bool)
    fixed[inside] = False
    # (a trace of where it was keeps a patch with nothing around it in place)
    left = diags(np.asarray(rows.sum(axis=1)).ravel() + 1e-6) - rows[:, inside]
    where[inside] = splu(left.tocsc()).solve(rows @ (where * fixed[:, None]) + 1e-6 * where[inside])
    out = v.copy()
    moved = patch[spot]
    out[moved] = where[spot[moved]]
    return out


def _push_under(meshes: list, upper: list, body, free: np.ndarray) -> None:
    """Move a garment worn under another one (pants under a jacket), in place: what sticks
    out through the upper one goes under it, and what is around that goes along, with the
    skin inside. free: how much each point of the body may move, from 0 (bare skin) to 1.
    The garment keeps to that too, or the skin would come out through it."""
    from scipy.spatial import cKDTree
    over = Cloth(np.concatenate([_triangles(m) for m in upper]))
    bare, used = np.array(body.vertices, float), np.unique(body.faces)
    skin, along, hidden = cKDTree(bare[used]), np.zeros(len(bare)), used[free[used] > 0]
    for m in meshes:
        base, f = np.array(m.vertices, float), np.asarray(m.faces)
        total = np.zeros(len(base))
        near = used[skin.query(base, workers=-1)[1]]
        points, at = np.unique(near, return_inverse=True)
        way = outward(body, points)[0][at]
        for _ in range(SETTLE):
            t = _triangles(m)
            out = poking(t, over, PUSH_M)
            out[(_facing(t) * way[f].mean(axis=1)).sum(axis=1) < 0.2] = 0     # its lining
            if not out.any():
                break
            need = np.zeros(len(base))
            np.maximum.at(need, f.ravel(), np.repeat(np.where(out > 0, out + MARGIN_M / 2, 0.0), 3))
            high = np.flatnonzero(need)
            pairs = cKDTree(base).sparse_distance_matrix(cKDTree(base[high]), AROUND_M[0], output_type="ndarray")
            more = np.zeros(len(base))
            np.maximum.at(more, pairs["i"], need[high][pairs["j"]] * (1 - pairs["v"] / AROUND_M[0]))
            total = np.minimum(total + more * free[near], PUSH_M)
            m.vertices = base - way * total[:, None]
        if total.any():
            d, i = cKDTree(base).query(bare[hidden], k=4, distance_upper_bound=AROUND_M[0], workers=-1)
            w = np.where(np.isfinite(d), 1 / np.maximum(d, 1e-4), 0.0)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            along[hidden] = np.maximum(along[hidden], (np.append(total, 0.0)[i] * w).sum(axis=1) * free[hidden])
    move = np.flatnonzero(along)
    if len(move):
        bare[move] -= outward(body, move)[0] * along[move][:, None]
        body.vertices = bare


def _seen_of(meshes: list, ask: list[np.ndarray]) -> list[np.ndarray]:
    """seen() for each mesh of a figure, asked about some triangles of each."""
    at = np.cumsum([len(a) for a in ask])[:-1]
    return np.split(seen(np.concatenate([_triangles(m) for _, _, m in meshes]), ask=np.concatenate(ask)), at)


def _pairs(meshes: list, items: dict[str, dict], soft: set[str]) -> list[tuple[str, str]]:
    """The clothes that cover some of the same zones, two by two."""
    labels = [l for l in dict.fromkeys(l for l, _, _ in meshes) if l in soft]
    return [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:] if items.get(a, {}).keys() & items.get(b, {}).keys()]


def order(meshes: list, items: dict[str, dict], soft: set[str], visible: list[np.ndarray]) -> list[tuple[str, str]]:
    """[(lower, upper)] of the clothes that cover the same zones. The records mostly put a
    jacket and pants on the same layer, so it is what shows of each outside the other that
    tells whether a jacket hangs over the pants or is tucked into them. soft: the labels of
    clothes that may give way. visible: which triangles of each mesh can be seen."""
    pairs = _pairs(meshes, items, soft)
    cloth = {l: Cloth(np.concatenate([_triangles(m) for l2, _, m in meshes if l2 == l])) for pair in pairs for l in pair}

    def outside(a, b):
        t = np.concatenate([_triangles(m)[v] for (l, _, m), v in zip(meshes, visible) if l == a])
        return _area(t)[poking(t, cloth[b], PUSH_M) > 0].sum()
    out = []
    for a, b in pairs:
        over_b, over_a = outside(a, b), outside(b, a)
        if over_b > 2 * over_a:
            out.append((b, a))
        elif over_a > 2 * over_b:
            out.append((a, b))
    return out


def _buried(tri: np.ndarray, visible: np.ndarray, over: Cloth) -> np.ndarray:
    """The triangles of a garment well inside the one over it: nothing within DEEP_M of
    them shows, other than what sticks out through it."""
    from scipy.spatial import cKDTree
    stays = visible.copy()
    stays[visible] = poking(tri[visible], over, PUSH_M) == 0
    stays = _openings(tri, np.ones(len(tri), bool), stays)
    middle = tri.mean(axis=1)
    under = np.isfinite(over.tree.query(middle, distance_upper_bound=POKE_M, workers=-1)[0])
    if stays.any():
        points, _ = _samples(tri[stays], 0.01)
        under &= ~np.isfinite(cKDTree(points).query(middle, distance_upper_bound=DEEP_M, workers=-1)[0])
    return under & ~stays


def _under_clothes(meshes: list, items: dict[str, dict], soft: set[str], gone: dict[int, np.ndarray],
                   depths: dict[int, np.ndarray], visible: list[np.ndarray]) -> None:
    """Leave out what is deep under other clothes and move the rest of it under them.
    depths: of the covered skin, 0 where it is bare, visible: as in order(); both by mesh."""
    from scipy.spatial import cKDTree
    at, body = next(((k, m) for k, (l, _, m) in enumerate(meshes) if l not in items and len(m.faces)), (0, None))
    if body is None:
        return
    v, f, depth = np.asarray(body.vertices), np.asarray(body.faces), depths.get(at)
    free = np.zeros(len(v))
    if depth is not None:       # (by distance: most points of the game's bodies are spare copies)
        free += 1.0
        if (depth == 0).any():
            free = np.clip(cKDTree(v[np.unique(f[depth == 0])]).query(v, workers=-1)[0] / FADE_M, 0.0, 1.0)
    for lower, upper in order(meshes, items, soft, visible):
        over = Cloth(np.concatenate([_triangles(m) for l, _, m in meshes if l == upper]))
        for k, (label, _, m) in enumerate(meshes):
            if label != lower:
                continue
            away = _buried(_triangles(m), visible[k], over)
            if not away.any():
                continue
            m.faces = np.asarray(m.faces)[~away]
            before = gone.get(k)
            if before is None:
                gone[k] = away
            else:
                left = np.flatnonzero(~before)
                before[left[away]] = True
        _push_under([m for l, _, m in meshes if l == lower], [m for l, _, m in meshes if l == upper], body, free)


def tuck(meshes: list, zones: dict[int, list], items: dict[str, dict], soft: set[str] = frozenset()) -> tuple[list, dict[int, np.ndarray]]:
    """Take away what the game hides of the lower clothes and move the covered body inward,
    in place. meshes: [(label, skin, mesh)], zones: mesh_zones() by place in meshes, items:
    covers() by label, soft: the labels of clothes to keep under each other too. Returns the
    covered bodies, for settle(), and which triangles are gone by place in meshes."""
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
    pairs = {l for pair in _pairs(meshes, items, soft) for l in pair}
    if not depths and not pairs:
        return [], gone
    visible = _seen_of(meshes, [depths[k] > 0 if k in depths else np.full(len(m.faces), l in pairs)
                                for k, (l, _, m) in enumerate(meshes)])
    cloth = cloth_over(meshes, items)
    for k, depth in depths.items():
        stays = visible[k].copy()
        maybe = np.flatnonzero(stays & (depth > 0))
        stays[maybe[poking(_triangles(meshes[k][2])[maybe], cloth) > 0]] = False
        depths[k] = np.where(_openings(_triangles(meshes[k][2]), depth > 0, stays), 0, depth)
    if pairs:
        _under_clothes(meshes, items, soft, gone, depths, visible)
        cloth = cloth_over(meshes, items)
    skin = [Under(meshes[k][2], depth) for k, depth in depths.items() if depth.any()]
    for u in skin:
        u.folds = bool(soft)        # armor and undersuits keep clear of the skin
        u.settle(cloth)
    return skin, gone


def tuck_once(folder: Path, meshes: list, zones: dict[int, list], items: dict[str, dict], soft: set[str]) -> tuple[list, dict[int, np.ndarray]]:
    """tuck(), kept in folder: an outfit lies the same way under every pose."""
    said = hashlib.md5(repr((VERSION, sorted(soft), sorted(zones.items()), [l for l, _, _ in meshes], sorted(
        (l, sorted((z, n, sorted(v)) for z, (n, v) in c.items())) for l, c in items.items()))).encode())
    for _, _, m in meshes:
        said.update(np.ascontiguousarray(m.vertices))
        said.update(np.ascontiguousarray(m.faces))
    kept = folder / f"under_{said.hexdigest()[:16]}.npz"
    try:
        with np.load(kept) as f:
            data = dict(f)
        gone = {}
        for k, (_, _, m) in enumerate(meshes):
            if f"at{k}" in data:
                v = np.array(m.vertices, float)
                v[data[f"at{k}"]] = data[f"to{k}"]
                m.vertices = v
            if f"gone{k}" in data:
                gone[k] = data[f"gone{k}"]
                m.faces = np.asarray(m.faces)[~gone[k]]
        return [Under.again(meshes[k][2], data[f"faces{k}"], data[f"edge{k}"], bool(soft))
                for k in range(len(meshes)) if f"faces{k}" in data], gone
    except (OSError, ValueError, KeyError, IndexError, EOFError, zipfile.BadZipFile):
        pass
    before = [np.array(m.vertices, float) for _, _, m in meshes]
    under, gone = tuck(meshes, zones, items, soft)
    data = {f"gone{k}": g for k, g in gone.items()}
    for k, (_, _, m) in enumerate(meshes):
        at = np.flatnonzero((np.asarray(m.vertices) != before[k]).any(axis=1))
        if len(at):
            data |= {f"at{k}": at, f"to{k}": np.asarray(m.vertices)[at]}
        for u in under:
            if u.mesh is m:
                data |= {f"faces{k}": u.faces, f"edge{k}": u.edge[u.moving]}
    try:
        folder.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(".part.npz")
        np.savez(part, **data)
        part.replace(kept)
    except OSError:
        pass                    # worked out again next time
    return under, gone


def settle(under: list, meshes: list, items: dict[str, dict], posed: bool = True) -> None:
    """The last step of a figure: put skin that a pose pushed out through the clothes back
    under them, and flatten what still shows. under: from tuck()."""
    if posed:
        cloth = cloth_over(meshes, items)
    for u in under:
        if posed:
            u.settle(cloth)
        if u.folds:
            u.smooth_away(meshes)


def hang(meshes: list, items: dict[str, dict], soft: set[str], rest: list[np.ndarray], turns: list) -> None:
    """After a kneeling pose: a jacket's hem goes along with the thigh under it, where the
    pants would come out through it. rest: the points of each mesh before the pose, turns:
    turns[k](points) gives the 3 x 4 matrices the pose moved those points of mesh k by."""
    posed = [np.array(m.vertices, float) for _, _, m in meshes]

    def place(where):
        for (_, _, m), v in zip(meshes, where):
            m.vertices = v
    place(rest)
    try:
        jobs = [(lower, upper, _Hem(meshes, lower, upper, turns)) for lower, upper in
                order(meshes, items, soft, [np.ones(len(m.faces), bool) for _, _, m in meshes])]
    finally:
        place(posed)
    for _, _, hem in jobs:
        hem.follow()


class _Hem:
    """The part of a garment that hangs over another one, at its lower edge. Made at rest."""

    def __init__(self, meshes: list, lower: str, upper: str, turns: list):
        from scipy.sparse import csr_matrix, diags
        from scipy.spatial import cKDTree
        self.all = [m for _, _, m in meshes]
        self.below = [m for l, _, m in meshes if l == lower]
        self.above = [m for l, _, m in meshes if l == upper]
        t = np.concatenate([_triangles(m) for m in self.below])
        self.under = poking(t, Cloth(np.concatenate([_triangles(m) for m in self.above])), PUSH_M) == 0
        v = np.concatenate([np.asarray(m.vertices, float) for m in self.above])
        starts = np.cumsum([0] + [len(m.vertices) for m in self.above])
        self.cut = starts[1:-1]
        self.spot = same_spots(v)
        self.first = np.zeros(self.spot.max() + 1, int)
        self.first[self.spot] = np.arange(len(v))
        self.f = self.spot[np.concatenate([np.asarray(m.faces) + s for m, s in zip(self.above, starts)])]
        v, n = v[self.first], len(self.first)
        a, b = self.f[:, [0, 1, 2, 1, 2, 0]].ravel(), self.f[:, [1, 2, 0, 0, 1, 2]].ravel()
        link = csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
        link.data[:] = 1.0
        self.mean = diags(1 / np.maximum(np.asarray(link.sum(axis=1)).ravel(), 1.0)) @ link
        self.go, self.turned = np.zeros(n), np.zeros((n, 3))
        self.nearby = np.zeros(len(self.f), bool)
        near, turn = [], []
        for k, (l, _, m) in enumerate(meshes):
            if l == lower:
                used = np.unique(m.faces)
                near.append(np.asarray(m.vertices, float)[used])
                turn.append(turns[k](used))
        near, turn = np.concatenate(near), np.concatenate(turn)
        covered = cKDTree(v[np.unique(self.f)]).query(near, workers=-1)[0] < POKE_M
        if covered.all() or not covered.any():
            return
        # the edge: where what is covered ends (a folded hem has no open edge of its own)
        edge = near[covered][np.isfinite(cKDTree(near[~covered]).query(near[covered], distance_upper_bound=0.025)[0])]
        if not len(edge):
            return
        d, i = cKDTree(near).query(v, k=min(8, len(near)), workers=-1)
        d, i = d.reshape(n, -1), i.reshape(n, -1)
        w = 1 / np.maximum(d, 0.004) ** 2
        w /= w.sum(axis=1, keepdims=True)
        self.turned = np.einsum("nk,nkij,nj->ni", w, turn[i], np.c_[v, np.ones(n)])
        x = np.clip(cKDTree(edge).query(v, workers=-1)[0] / HANG_M, 0.0, 1.0)
        self.go = (1 - x * x * (3 - 2 * x)) * np.clip((0.12 - d[:, 0]) / 0.06, 0.0, 1.0)
        # what there is to look at: the garment around its edge, and the other one there
        self.nearby = (cKDTree(edge).query(v, workers=-1)[0] < 2 * HANG_M)[self.f].any(axis=1)
        middle = t.mean(axis=1)
        self.near = cKDTree(edge).query(middle, workers=-1)[0] < 2 * HANG_M
        self.under &= self.near
        self.edge = cKDTree(edge)

    def _through(self) -> tuple[np.ndarray, np.ndarray]:
        """(the lower garment's triangles near the edge, how far out each shows that was
        under the upper one before the pose)."""
        t = np.concatenate([_triangles(m) for m in self.below])[self.near]
        over = np.concatenate([_triangles(m) for m in self.above])[self.nearby]
        out = np.zeros(len(t))
        at = np.flatnonzero(self.under[self.near])
        out[at] = poking(t[at], Cloth(over), PUSH_M)
        out[~self.shown] = 0.0
        return t, out

    def _look(self) -> None:
        """Find out which of the lower garment's triangles near the edge can be seen."""
        ask, tri = np.flatnonzero(self.near & self.under), np.concatenate([_triangles(m) for m in self.below])
        others = np.concatenate([_triangles(m) for m in self.all if not any(m is b for b in self.below)])
        others = others[self.edge.query(others[:, 0], distance_upper_bound=4 * HANG_M, workers=-1)[0] < 4 * HANG_M]
        wanted = np.zeros(len(tri) + len(others), bool)
        wanted[ask] = True
        self.shown = seen(np.concatenate([tri, others]), cell=0.01, ask=wanted)[:len(tri)][self.near]

    def _put(self, v: np.ndarray) -> None:
        for m, part in zip(self.above, np.split(v[self.spot], self.cut)):
            m.vertices = part

    def follow(self) -> None:
        was = np.concatenate([np.asarray(m.vertices, float) for m in self.above])[self.first]
        if not self.go.any():
            return
        self.shown = np.ones(np.count_nonzero(self.near), bool)
        t, out = self._through()
        if _area(t)[out > 0].sum() < CROSSING_M2:
            return                  # nothing to look for
        self._look()
        t, out = self._through()
        best = was
        before = least = _area(t)[out > 0].sum()
        if before < CROSSING_M2:
            return
        step = (self.turned - was) * self.go[:, None]
        for _ in range(10):         # between the legs they pull two ways
            step = (step + self.mean @ step) / 2
        for start in (was + step, was):
            if least < before / 4:
                break               # good enough without
            self._put(start)
            self._look()
            v = start
            for _ in range(SETTLE):
                t, out = self._through()
                left = _area(t)[out > 0].sum()
                if left < least:
                    best, least = v, left
                if least < CROSSING_M2 / 10:
                    break
                v = v + self._pushed(v, t, out, HANG_PUSH_M - np.linalg.norm(v - start, axis=1).max())
                self._put(v)
        self._put(best)
        if best is not was:         # what moved may show more than was looked at
            self._look()
            t, out = self._through()
            if _area(t)[out > 0].sum() > before * 0.8:
                self._put(was)

    def _pushed(self, v: np.ndarray, t: np.ndarray, out: np.ndarray, most: float) -> np.ndarray:
        """Steps outward where the lower garment still comes through, running out evenly."""
        from scipy.spatial import cKDTree
        k = np.flatnonzero(out)
        need = np.zeros_like(v)
        if not len(k) or most <= 0:
            return need
        n = _facing(t[k])
        d, i = cKDTree(t[k].mean(axis=1) - n * out[k][:, None]).query(v, distance_upper_bound=0.02)
        held = np.flatnonzero(np.isfinite(d))
        need[held] = n[i[held]] * np.minimum(out[k[i[held]]] + MARGIN_M, most)[:, None]
        step = need
        for _ in range(30):
            step = 0.97 * (self.mean @ step)
            step[held] = (step[held] + need[held]) / 2
        return step


def _pieces(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(which connected piece each triangle belongs to, the area of that piece)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(tri)
    if not n:
        return np.zeros(0, int), np.zeros(0)
    spot = same_spots(tri.reshape(-1, 3))
    link = coo_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), n + spot)), shape=(n + spot.max() + 1,) * 2)
    piece = connected_components(link, directed=False)[1][:n]
    return piece, np.bincount(piece, _area(tri))[piece]


def _openings(tri: np.ndarray, hidden: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """The bare triangles of hidden zones that are an opening in the clothes (a collar, an
    open jacket): next to skin that isn't hidden, or a good piece of it. Lone specks aren't."""
    keep = np.flatnonzero(bare | ~hidden)
    if not len(keep):
        return bare
    piece, _ = _pieces(tri[keep])
    area = _area(tri[keep])
    size = np.bincount(piece, area * bare[keep] * hidden[keep])
    beside = np.bincount(piece, ~hidden[keep]) > 0
    out = ~hidden
    out[keep] |= (beside & (size > OPENING_M2 / 10))[piece] | (size > OPENING_M2)[piece]
    return out


def _area(t: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


def _triangles(m) -> np.ndarray:
    return np.asarray(m.vertices)[np.asarray(m.faces)]


def cloth_over(meshes: list, items: dict[str, dict]) -> Cloth:
    """The surface of everything worn that covers some zone."""
    over = [_triangles(m) for l, _, m in meshes if items.get(l)]
    return Cloth(np.concatenate(over) if over else np.zeros((0, 3, 3)))
