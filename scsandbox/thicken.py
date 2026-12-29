"""Thickens what is thin and flat: fins, winglets, the walls of engine nozzles.

A fin at 1:144 is half a millimeter thick. That is one line of plastic, or two halves of one
when its sides have different colors, and the slicer drops it or prints it in shreds. The
antennas and barrels of printprep.thicken_thin_features have a center line to grow around. A
fin has none, so here the surface itself moves out, evenly on both sides and around the rim:
a thick fin looks like the thin one, without steps or lumps.

Not everything thin has to grow. Low ribs and the steps between hull plates are held up by
what they sit on, and the opening of a nozzle or the gap between two fins has to stay open.
Which way is up while it prints doesn't matter: a wing that lies flat here is a thin wall for
someone who prints the ship nose up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import finemesh, parallel

# All of these are in times the least thickness. A thin part grows if it sticks out this far
# from what is thick enough: not at all up to the first of these, fully from the second on.
REACH = 1.25, 2.5
# From this much under the least thickness to as much over it, parts grow less and less, so
# that a tapering wing gets no step where it is thick enough.
EASE = 0.15
# Where something thick sits behind a thin part, its other side would be left with a dent. Those
# are filled up to FILL wide on each side. Around them the growth fades out by FADE mm per mm.
FILL, FADE = 1.25, 0.3
# What faces a gap or an opening takes at most this share of its width.
ROOM = 0.125
# The outside of a skin over a hollow sees this many times as much open sky as its inside, and
# less than this share of the way around it leads over a rim. Smaller than a square with sides
# of PATCH, it is no skin.
OUTSIDE, RIM, PATCH = 2.0, 0.33, 2.0
# Rays shot from each spot to see how much of the sky is open, and the grid cells they skip in
# one step once they are clear of the surface.
RAYS, SKIP = 64, 4
# Less than this (mm) isn't worth it.
HARDLY = 0.02


@dataclass
class Least:
    """How thick the parts of a print have to be."""
    mm: float               # the least thickness
    width: float            # of the lines the printer lays (mm): no gap gets narrower than that


def run(field: np.ndarray, spot: np.ndarray, way: np.ndarray, far: float, step: float, inside: bool = True) -> np.ndarray:
    """How far one gets from these spots of a distance field, at most `far` along `way` (in
    cells), before the material ends, or with inside=False before it begins."""
    out = np.empty(len(spot))

    def some(s):
        out[s] = _run(field, spot[s], way[s], far, step, inside)
    parallel.by_rows(some, len(spot), 25_000)
    return out


def _run(field: np.ndarray, spot: np.ndarray, way: np.ndarray, far: float, step: float, inside: bool) -> np.ndarray:
    from scipy import ndimage
    out, go, before = np.full(len(spot), float(far)), np.arange(len(spot)), np.full(len(spot), -1e-6)
    for k in range(1, int(math.ceil(far / step)) + 1):
        now = ndimage.map_coordinates(field, (spot[go] + way[go] * (k * step)).T, order=1, mode="nearest")
        now = now if inside else -now
        end = (now > 0) & (k > 1)       # right at the surface the field is not settled yet
        out[go[end]] = (k - 1 + before[end] / (before[end] - now[end])) * step
        go, before = go[~end], np.minimum(now[~end], -1e-6)
    return out


def open_sky(field: np.ndarray, spot: np.ndarray, way: np.ndarray) -> np.ndarray:
    """How much open sky these spots on the surface of a distance field see, looking out along
    `way`: none (0) in a closed hollow, all of it (1) on the outside of a hull."""
    # spots right beside each other see the same
    key = np.c_[spot // SKIP, np.abs(way).argmax(axis=1), way[np.arange(len(way)), np.abs(way).argmax(axis=1)] > 0]
    key = key.astype(np.int64)
    key -= key.min(axis=0)
    first, same = parallel.unique(np.ravel_multi_index(tuple(key.T), key.max(axis=0) + 1), index=True)[1:]
    spot, way = spot[first], way[first]
    k = np.arange(RAYS) + 0.5
    z, turn = 1 - 2 * k / RAYS, k * math.pi * (3 - math.sqrt(5))
    rays = np.c_[np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z]
    who, ray = np.nonzero(way @ rays.T > 0.35)      # flatter ones scrape along the surface
    at, go = spot[who] + 0.75 * way[who], rays[ray]
    many = np.array(field.shape) // SKIP
    coarse = field[tuple(slice(m * SKIP) for m in many)].reshape([x for m in many for x in (m, SKIP)]).min(axis=(1, 3, 5))
    away, left, k = np.zeros(len(who), bool), np.arange(len(who)), 0
    while len(left):
        close = k < 3 * SKIP
        k += 1 if close else SKIP
        cell = np.rint(at[left] + go[left] * k).astype(np.int64)
        out = ((cell < 0) | (cell >= many * SKIP)).any(axis=1)
        away[left[out]] = True
        left, cell = left[~out], cell[~out]
        left = left[(field[tuple(cell.T)] if close else coarse[tuple((cell // SKIP).T)]) > 0]
    return (np.bincount(who, away, len(spot)) / np.maximum(np.bincount(who, minlength=len(spot)), 1))[same]


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _averaged(x: np.ndarray, beside, rounds: int) -> np.ndarray:
    """x averaged with the neighbors of each vertex, over and over. beside: how much each of
    them counts."""
    beside = beside + beside.T
    each = np.asarray(beside.sum(axis=1)).ravel()
    alone = each == 0
    each[alone] = 1
    for _ in range(rounds):
        x = np.where(alone, x, (x + (beside @ x) / each) / 2)
    return x


def growth(v: np.ndarray, f: np.ndarray, spot: np.ndarray, field: np.ndarray, pitch: float, least: Least,
           still: np.ndarray, fine: np.ndarray) -> tuple[np.ndarray, int]:
    """How far (mm) each vertex of the surface (v, f) has to move out so that no part of it
    that sticks out is too thin, and how many parts that are. spot: the vertices' places in
    the distance field. still: vertices that can't move, fine: thick enough whatever they
    measure."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree
    none, count = (np.zeros(len(v)), 0), len(v)
    n = finemesh.vertex_normals(v, f, 2)
    a, b = f.astype(np.int64).ravel(), f[:, [1, 2, 0]].astype(np.int64).ravel()
    a, b = np.divmod(parallel.unique(np.minimum(a, b) * count + np.maximum(a, b))[0], count)
    long = np.linalg.norm(v[a] - v[b], axis=1)

    def links(ok, weight=None):
        return coo_matrix((np.ones(ok.sum()) if weight is None else weight[ok], (a[ok], b[ok])), shape=(count, count)).tocsr()

    def sticks_out(ok):
        """How far each part reaches from what is thick enough. ok: the edges to go along."""
        _, group = connected_components(links(part[a] & part[b] & ok), directed=False)
        foot = np.unique(np.concatenate([a[part[b] & ~part[a]], b[part[a] & ~part[b]]]))
        far, most = np.full(count, np.inf), np.zeros(group.max() + 1)
        if len(foot):
            far = dijkstra(links((part[a] | part[b]) & ok, long), directed=False, indices=foot, min_only=True)
        np.maximum.at(most, group[part], far[part])
        return group, most[group]
    step = max(0.5, 0.1 / pitch)
    ease = EASE * least.mm
    level, near = _dot(n[a], n[b]) > 0.92, 1 / np.maximum(long, 0.01 * pitch)
    around = int(round((0.5 * least.mm / pitch) ** 2 / 2))     # rounds that average over about half the least thickness
    thick = _averaged(run(field, spot, -n, (least.mm + ease) / pitch, step) * pitch, links(level, near), around)
    lack = np.maximum(least.mm + ease - thick, 0)
    lack = np.where(lack < 2 * ease, lack ** 2 / (4 * ease), lack - ease)
    fine = still | fine
    lack[fine | (lack < HARDLY)] = 0
    thin = lack > 0
    if not thin.any():
        return none
    # the rim of a thin part looks along it and measures thick. What rises out of the surface
    # right there is no rim but the part's foot
    close = thin.copy()
    for _ in range(int(math.ceil(least.mm / 2 / pitch))):
        some = close[a] | close[b]
        close[a[some]] = close[b[some]] = True
    i, on = np.flatnonzero(close & ~thin & ~fine), np.flatnonzero(thin)
    j = on[cKDTree(v[on]).query(v[i], workers=-1)[1]]
    rim = _dot(v[j] - v[i], n[i]) < 0.15 * np.linalg.norm(v[j] - v[i], axis=1)
    lack[i[rim]] = lack[j[rim]]
    part = lack > 0
    whole = sticks_out(part[a] | part[b])[1]
    # the two sides of a fin meet at its rim, and each takes its half. The skin over a hollow has
    # no rim: it grows on the inside, where nobody sees it
    i = np.flatnonzero(part)
    other = cKDTree(v).query(v[i] - n[i] * thick[i, None], workers=-1)[1]
    seen = np.zeros(count)
    some = np.unique(np.append(i, other))
    seen[some] = open_sky(field, spot[some], n[some])
    seen = _averaged(seen, links(level & part[a] & part[b], near), around)
    outer, skin, under = np.zeros((3, count), bool)
    outer[i] = seen[i] > OUTSIDE * seen[other]
    edge = np.flatnonzero(outer[a] != outer[b])
    many, patch = connected_components(links(outer[a] & outer[b]), directed=False)
    # its border in steps of the least thickness, for it can be ragged
    steps = np.c_[patch[np.where(outer[a[edge]], a[edge], b[edge])], np.floor(v[a[edge]] / least.mm)].astype(np.int64)
    steps, same = np.unique(steps, axis=0, return_inverse=True)
    over = np.bincount(same.ravel(), (part[a] & part[b])[edge]) > 0
    over, border = np.bincount(steps[:, 0], over, many), np.bincount(steps[:, 0], minlength=many)
    big = np.bincount(patch) * pitch ** 2 > (PATCH * least.mm) ** 2
    skin[i] = (outer & (big & (over < RIM * border))[patch])[i]
    under[i] = skin[other]
    under &= ~skin
    part &= ~skin
    apart = part[a] & part[b] & (under[a] != under[b])
    group, reach = sticks_out(~apart)
    reach = np.where(under, whole, reach)
    grow = np.where(under, lack, lack / 2) * np.clip((reach / least.mm - REACH[0]) / (REACH[1] - REACH[0]), 0, 1)
    grow[~part] = 0
    if not (grow > HARDLY).any():
        return none
    many = len(np.unique(group[grow > HARDLY]))
    # evenly over the whole part, dents filled, and fading out where the surface goes on
    same = (level | (part[a] & part[b])) & ~apart & ~skin[a] & ~skin[b]
    i, j = a[same], b[same]
    for wider in (np.maximum, np.minimum):
        for _ in range(int(round(FILL * least.mm / pitch))):
            was = grow.copy()
            wider.at(grow, i, was[j])
            wider.at(grow, j, was[i])
    top, some = float(grow.max()), np.flatnonzero(grow > 0)
    # a way from one more vertex, linked to each by how much less than the top it grows
    ways = coo_matrix((np.append(long[same], (top - grow[some]) / FADE + 1e-9),
                       (np.append(i, np.full(len(some), count)), np.append(j, some))), shape=(count + 1, count + 1)).tocsr()
    down = dijkstra(ways, directed=False, indices=count, limit=top / FADE)[:count]
    grow = np.where(np.isfinite(down), np.maximum(top - FADE * down, 0), 0)
    some = np.flatnonzero(grow > 0)
    free = least.mm / 2 / ROOM / pitch      # with so much room nothing holds it back
    room = run(field, spot[some], n[some], free, step, inside=False) * pitch
    grow[some] = np.minimum(grow[some], np.maximum(np.minimum(ROOM * room, (room - least.width) / 2), 0))
    grow = _averaged(grow, links(same, near), 4 * around)
    grow[still | (grow < HARDLY)] = 0
    if not grow.any():      # evened out, a small bit's growth can come to nothing
        return none
    return grow, many


def move_out(field: np.ndarray, corner: np.ndarray, pitch: float, v: np.ndarray, f: np.ndarray, grow: np.ndarray):
    """Move the surface (v, f) of a distance field out by `grow` mm at each vertex. corner: the
    middle of the field's first cell. Returns the cells that changed."""
    from scipy.spatial import cKDTree
    reach = float(grow.max()) + 1.8 * pitch
    # with everything around that stays: a cell belongs to the surface nearest to it, and what
    # grows inside a thin wall must not come out on the other side
    near = cKDTree(v[grow > 0]).query(v, distance_upper_bound=2 * reach + pitch, workers=-1)[0]
    f = f[np.isfinite(near[f]).any(axis=1)]
    tri = v[f]
    points, face = (np.concatenate(x) for x in zip(*finemesh.surface_samples(tri, pitch)))
    near, moves = np.zeros(field.shape, bool), (grow[f] > 0).any(axis=1)[face]
    near[tuple(np.clip(np.rint((points[moves] - corner) / pitch).astype(np.int64), 0, np.array(field.shape) - 1).T)] = True
    near = parallel.dilate(near, int(math.ceil(reach / pitch)) + 1)
    cells = np.stack(np.nonzero(near), axis=1)
    del near
    at = corner + cells * pitch
    d, i = finemesh.SurfaceDistance(tri, points, face, pitch).query(at, reach)
    ok = i >= 0
    at, d, i, cells = at[ok], d[ok], i[ok], cells[ok]
    out = np.einsum("ij,ij->i", finemesh.closest_on_triangles(at, tri[i]), grow[f[i]])
    ok = out > 0
    d, out, cells = d[ok], out[ok], tuple(cells[ok].T)
    # cells on both sides of the surface change: it runs where their values balance
    field[cells] = np.minimum(field[cells], np.copysign(d, field[cells]) - out)
    return cells


def way_back(v: np.ndarray, old: tuple[np.ndarray, np.ndarray], most: float) -> np.ndarray:
    """The way from each point of a surface to the nearest spot on the surface (v, f) it was
    before it moved out by up to `most` mm. Where it didn't move, that is nothing."""
    from scipy.spatial import cKDTree
    back = np.zeros_like(v)
    size = float(np.median(np.linalg.norm(old[0][old[1][:, 0]] - old[0][old[1][:, 1]], axis=1)))
    d, _ = cKDTree(old[0], balanced_tree=False, compact_nodes=False).query(v, workers=-1)
    some = np.flatnonzero(d > 1e-6)
    if len(some):
        near = finemesh.SurfaceDistance.around(old[0][old[1]], v[some], most + 2 * size, size)
        i = np.full(len(some), -1) if near is None else near.query(v[some], most + 2 * size)[1]
        some, i = some[i >= 0], i[i >= 0]
        t = old[0][old[1][i]]
        back[some] = np.einsum("ij,ijk->ik", finemesh.closest_on_triangles(v[some], t), t) - v[some]
    return back
