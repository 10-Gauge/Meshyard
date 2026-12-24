"""Hoses and cables that are too thin to print in a color of their own.

The black hoses along a ship's engine are a quarter of a millimeter thick at 1:144. Widened
to something the slicer can lay, the way a paint stripe is, they covered the top of the silver
engine in black. So a hose that mostly runs over another color takes that color. Its shape
stays, and so does the color of a pipe that stands out far enough to print.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from . import panellines
from .paintcut import PRINT_WIDTHS, _look_alikes

# A hose is at least this many times longer than the way around it.
LONG = 3.0
# It is a tube: its faces look all ways and cancel out but for this share of their area, and no
# more than ROUND of it faces along one line. A strip of paint or trim faces only one way.
CLOSED, ROUND = 0.15, 0.65
# It winds no more than this: its length against the size of the box around it.
WINDS = 4.0
# It is painted over when this much of it runs over another color that is wide enough to print
# there (the seal around a canopy only has the dark edge of the glass under it)...
OVER = 0.6
# ...unless this much of it has room on the print for a color of its own.
ROOM = 0.75


def thin(tri: np.ndarray, part: np.ndarray, most: float) -> np.ndarray:
    """The number of the hose that each triangle (n, 3, 3) belongs to, -1 where it is none.
    part: the part of the model each is from. most: only hoses thinner than this (mm)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    none = np.full(len(tri), -1)
    if not len(tri):
        return none
    # the loose pieces of each part: triangles whose corners are in the same places
    at = np.asarray(tri, float).reshape(-1, 3)
    low = at.min(axis=0)
    grid = np.rint((at - low) * ((2 ** 20) / max(float((at.max(axis=0) - low).max()), 1e-9))).astype(np.int64)
    place = np.unique(grid @ np.array([1, 2 ** 21, 2 ** 42]), return_inverse=True)[1].ravel()
    _, first, corner = np.unique(place * (int(part.max()) + 1) + np.repeat(part, 3), return_index=True, return_inverse=True)
    v, f = at[first], corner.reshape(-1, 3)
    e = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1) @ np.array([len(v), 1]))
    a, b = e // len(v), e % len(v)
    n, loose = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v))), directed=False)
    piece = loose[f[:, 0]]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) / 2
    each = np.linalg.norm(cross, axis=1)
    area = np.maximum(np.bincount(piece, each, n), 1e-12)
    left = np.linalg.norm(np.stack([np.bincount(piece, x, n) for x in cross.T], axis=1), axis=1)
    box = np.full((2, n, 3), np.inf)
    np.minimum.at(box[0], loose, v)
    np.minimum.at(box[1], loose, -v)
    maybe = (left < CLOSED * area) & (area < WINDS * math.pi * most * np.linalg.norm(box.sum(axis=0), axis=1))
    on = np.flatnonzero(maybe[piece] & (each > 0))
    if not len(on):
        return none
    ways = np.einsum("ij,ik->ijk", cross[on], cross[on]) / each[on, None, None]
    ways = np.stack([np.bincount(piece[on], x, n) for x in ways.reshape(-1, 9).T], axis=1).reshape(-1, 3, 3)
    maybe &= np.linalg.eigvalsh(ways / area[:, None, None])[:, 2] < ROUND
    # its length: from any spot to the farthest one, and from there to the farthest one
    ok = maybe[loose[a]]
    net = coo_matrix((np.maximum(np.linalg.norm(v[a[ok]] - v[b[ok]], axis=1), 1e-9), (a[ok], b[ok])), shape=(len(v), len(v))).tocsr()
    ends, long = np.unique(loose, return_index=True)[1], np.zeros(n)
    for _ in range(2):
        far = dijkstra(net, directed=False, indices=ends[maybe], min_only=True) if maybe.any() else long[loose]
        far = np.where(np.isfinite(far), far, -1.0)
        order = np.lexsort((far, loose))
        ends = order[np.append(np.diff(loose[order]) > 0, True)]
        long = far[ends]
    around = area / np.maximum(long, 1e-9)
    hose = maybe & (around < math.pi * most) & (long > LONG * around)
    return np.where(hose[piece], piece, -1)


def _near(points: np.ndarray, spots: np.ndarray, reach: float) -> np.ndarray:
    """Which points are within about `reach` of a spot: never misses one, may have some more."""
    low = points.min(axis=0) - 2 * reach
    size = np.ceil((points.max(axis=0) - low) / reach).astype(np.int64) + 2
    cells = np.unique(((spots - low) // reach).astype(np.int64), axis=0)
    around = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), axis=-1).reshape(-1, 3)
    step = np.array([1, size[0], size[0] * size[1]])
    return np.isin(((points - low) // reach).astype(np.int64) @ step, ((cells[:, None] + around).reshape(-1, 3)) @ step)


def _lying(paint, nozzle_mm: float) -> np.ndarray:
    """The number of the thin hose each triangle of the model is on, -1 where it is none. One
    that runs through the air isn't counted: there is nothing else to show."""
    from scipy.spatial import cKDTree
    part = np.repeat(np.arange(len(paint.of_part)), [len(m.faces) for m, _ in paint.of_part])
    bare = np.flatnonzero(np.array([m.metadata.get("kind") == panellines.BARE for m, _ in paint.of_part])[part])
    hose = np.full(len(paint.tris), -1)
    hose[bare] = thin(paint.tris[bare], part[bare], nozzle_mm)
    which = hose[paint.face_of]
    on, rest = np.flatnonzero(which >= 0), np.flatnonzero(which < 0)
    if not len(on) or not len(rest):
        return np.full(len(hose), -1)
    rest = paint.pts[rest]
    rest = rest[_near(rest, paint.pts[on], nozzle_mm)]
    if not len(rest):
        return np.full(len(hose), -1)
    close = np.isfinite(cKDTree(rest).query(paint.pts[on], distance_upper_bound=nozzle_mm, workers=-1)[0])
    lies = np.bincount(which[on], close) > np.bincount(which[on]) / 2
    return np.where(np.append(lies, False)[np.minimum(hose, len(lies))] & (hose >= 0), hose, -1)


def _wide(place: np.ndarray, look: np.ndarray, reach: float) -> np.ndarray:
    """Where a disc of the radius `reach` fits into the area that looks the same."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(look), bool)
    for c in np.unique(look):
        mine, other = np.flatnonzero(look == c), look != c
        if not other.any():
            return np.ones(len(look), bool)
        edge = cKDTree(place[other]).query(place[mine], distance_upper_bound=reach, workers=-1)[0]
        core = mine[~np.isfinite(edge)]
        if len(core):
            out[mine] = np.isfinite(cKDTree(place[core]).query(place[mine], distance_upper_bound=1.2 * reach, workers=-1)[0])
    return out


def paint_over(paint, looks, meshes, seen, nozzle_mm: float):
    """Leave the thin hoses that run over another color out of the paint. looks: the paint as
    each shape of a print shows it, seen: the sample each face of the shape shows.
    Returns (seen without those hoses, how many there were)."""
    from scipy.spatial import cKDTree
    hose = _lying(paint, nozzle_mm)
    width = PRINT_WIDTHS * nozzle_mm
    spots = []
    for sp, mesh, sample in zip(looks, meshes, seen):
        number = hose[paint.face_of[sample]]
        if not (number >= 0).any():
            continue
        # (what is on the other side of a thin wing counts as far away)
        at, normals = np.asarray(mesh.triangles_center), np.asarray(mesh.face_normals)
        place = np.c_[at, normals * width]
        near = np.isfinite(cKDTree(place[number >= 0]).query(place, distance_upper_bound=width, workers=-1)[0])
        rest = copy.copy(sp)
        rest.ids = sp.ids[hose[sp.face_of[sp.ids]] < 0]
        rest.ids = rest.ids[_near(sp.pts[rest.ids], at[near], 2 * width)]
        rest._tree = None
        if len(rest.ids):
            spots.append((place[near], number[near], np.asarray(mesh.area_faces)[near], paint.look(sample[near]),
                          paint.look(rest.nearest_sample(at[near], normals[near]))))
    if not spots:
        return seen, 0
    place, number, area, own, under = (np.concatenate(x) for x in zip(*spots))
    on = number >= 0
    over = (_wide(place, under, width / 2) & (under != own))[on]
    room = _wide(place, on, width / 2)[on]
    number, area, own = number[on], area[on], own[on]
    names, first, number = np.unique(number, return_index=True, return_inverse=True)
    total, over, room = (np.bincount(number, area * x) for x in (1, over, room))
    # copies of one hose, left and right, are treated alike
    tri = np.flatnonzero(np.isin(hose, names))
    of = np.searchsorted(names, hose[tri])
    skin = np.bincount(of, np.linalg.norm(np.cross(paint.tris[tri, 1] - paint.tris[tri, 0], paint.tris[tri, 2] - paint.tris[tri, 0]), axis=1))
    low, high = np.full((len(names), 3), np.inf), np.full((len(names), 3), -np.inf)
    np.minimum.at(low, of, paint.tris[tri].min(axis=1))
    np.maximum.at(high, of, paint.tris[tri].max(axis=1))
    gone = np.zeros(len(names), bool)
    for same in _look_alikes(own[first], np.linalg.norm(high - low, axis=1), skin):
        gone[same] = over[same].sum() >= OVER * total[same].sum() and room[same].sum() < ROOM * total[same].sum()
    if not gone.any():
        return seen, 0
    many, gone, out = int(gone.sum()), np.isin(hose, names[gone]), []
    for sp in {id(x): x for x in (paint, *looks)}.values():
        sp.ids = sp.ids[~gone[sp.face_of[sp.ids]]]
        sp._tree = None
    for sp, mesh, sample in zip(looks, meshes, seen):
        again = np.flatnonzero(gone[paint.face_of[sample]])
        sample = sample.copy()
        if len(again):
            sample[again] = sp.nearest_sample(mesh.triangles_center[again], mesh.face_normals[again])
        out.append(sample)
    return out, many
