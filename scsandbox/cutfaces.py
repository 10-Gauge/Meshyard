"""Paint for the faces a cut leaves on a painted model.

They are hidden once the pieces are glued together, so they only shouldn't cost filament
changes: each takes the color there's most of around it.

Except along the edge of a cut that prints level with the plate. A slicer prints the first
and the last layer of a piece in the colors of the faces that lie on the plate or on top,
right up to the outside, and the hull would get a line in the cut face's color around every
cut. There, the colors around the face go on over its edge, about as far as the walls reach.
"""

from __future__ import annotations

import numpy as np
import trimesh

RINGS_MM = (0.4, 0.8, 1.2)      # the last one is how far the colors go in, the others keep the triangles neat
SPACING_MM = 0.8                # longest edge along a ring


def fill(mesh: trimesh.Trimesh, paint: np.ndarray) -> np.ndarray:
    """The paint with a color for the faces that have none (0)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cut = np.nonzero(paint == 0)[0]
    if not len(cut):
        return paint
    area = np.bincount(paint, weights=mesh.area_faces, minlength=2)
    area[0] = 0
    main = int(np.argmax(area)) if area.any() else 1
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces, np.int64)
    a, b = f[cut].ravel(), f[cut][:, [1, 2, 0]].ravel()
    of = np.repeat(np.arange(len(cut)), 3)
    next_to = _across(f[cut], a, b, len(v))
    inner = next_to >= 0
    n, region = connected_components(coo_matrix((np.ones(inner.sum()), (of[inner], next_to[inner])), shape=(len(cut),) * 2), directed=False)
    votes = np.zeros((n, len(area)))
    a, b, of = a[~inner], b[~inner], of[~inner]
    np.add.at(votes, (region[of], _color_beside(f, paint, a, b, len(v))), np.linalg.norm(v[b] - v[a], axis=1))
    votes[:, 0] = 0
    out = paint.copy()
    out[cut] = np.where(votes.any(axis=1), votes.argmax(axis=1), main)[region]
    return out


def rim(mesh: trimesh.Trimesh, paint: np.ndarray, n: np.ndarray, at: float) -> tuple[trimesh.Trimesh, np.ndarray]:
    """The mesh and its paint with the colors around a flat cut taken over its edge. The cut
    is across n, at that far along it. Further in, its faces stay without a color (0)."""
    from manifold3d import CrossSection, triangulate
    from scipy.spatial import cKDTree
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    here = np.abs(v @ n - at) < 1e-3
    cut = (paint == 0) & here[f].all(axis=1)
    if not cut.any():
        return mesh, paint
    a, b = _open_edges(f[cut], len(v))
    color = _color_beside(f, paint, a, b, len(v))
    if not color.any():
        return mesh, paint

    out = n if mesh.face_normals[cut][np.argmax(mesh.area_faces[cut])] @ n > 0 else -n
    x = np.eye(3)[int(np.argmin(np.abs(out)))]
    x = x - out * (x @ out)
    x /= np.linalg.norm(x)
    plane = np.stack([x, np.cross(out, x)], axis=1)
    flat = v @ plane
    loops = _loops(a, b)                            # counterclockwise around it, seen from outside

    # triangles between the edge and the first ring, then from ring to ring, then the rest
    new, points = [], [flat]
    outer, count = [(flat[loop], loop) for loop in loops], len(v)
    whole = CrossSection([p for p, _ in outer])
    for d in (*RINGS_MM, None):
        ring = []
        if d is not None:
            for p in _inside(whole, d):
                p = _spaced(np.asarray(p, float))
                ring.append((p, np.arange(count, count + len(p))))
                points.append(p)
                count += len(p)
        band = outer + [(p[::-1], i[::-1]) for p, i in ring]
        tri = np.asarray(triangulate([p for p, _ in band]), np.int64).reshape(-1, 3)
        new.append(np.concatenate([i for _, i in band])[tri])
        outer = ring
        if not ring:
            break
    new, points = np.concatenate(new), np.concatenate(points)
    if not _same_face(points, new, f[cut], a, b):
        return mesh, paint                          # one color is better than a hole
    new, points = _edges_of_its_own(new, points, f[~cut])

    # each triangle takes the color at its own part of the edge, or at the nearest one
    long = np.linalg.norm(flat[b] - flat[a], axis=1)
    steps = np.maximum(1, np.ceil(long / 0.1).astype(int))
    which = np.repeat(np.arange(len(a)), steps)
    t = (np.arange(len(which)) - np.repeat(np.cumsum(steps) - steps, steps) + 0.5) / steps[which]
    spots = flat[a[which]] + (flat[b] - flat[a])[which] * t[:, None]
    far, k = cKDTree(spots).query(points[new].mean(axis=1))
    fresh = np.where(far < RINGS_MM[-1], color[which[k]], 0)
    order = np.argsort(long)
    fresh[_across(new, b, a, len(points))[order]] = color[order]
    added = points[len(v):] @ plane.T + out * float(np.mean(v[a] @ out))
    mesh = trimesh.Trimesh(np.concatenate([v, added]), np.concatenate([f[~cut], new]), process=False)
    return mesh, np.concatenate([paint[~cut], fresh]).astype(paint.dtype)


def _inside(whole, by: float) -> list[np.ndarray]:
    """The outlines of an area that much further in, without slivers."""
    from manifold3d import CrossSection, JoinType
    fine = JoinType.Round, 2.0, 32          # left to itself, it rounds corners with four sides and the rings cross
    lines = [np.asarray(p, float) for p in whole.offset(-by - 0.1, *fine).to_polygons()]
    lines = [p for p in lines if abs(_area(p)) > 0.01]      # it leaves specks behind, even outside
    return CrossSection(lines).offset(0.1, *fine).simplify(0.02).to_polygons() if lines else []


def _area(p: np.ndarray) -> float:
    return float(p[:, 0] @ np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) @ p[:, 1]) / 2


def _across(f: np.ndarray, a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """Which of these faces is on the other side of each edge (from a to b), -1: none."""
    if not len(f):
        return np.full(len(a), -1)
    key = (f[:, [1, 2, 0]] * size + f).ravel()      # an edge runs the other way in the next face
    order = np.argsort(key)
    k = order[np.minimum(np.searchsorted(key[order], a * size + b), len(key) - 1)]
    return np.where(key[k] == a * size + b, k // 3, -1)


def _open_edges(f: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """The edges around these faces, as (from, to)."""
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    outside = _across(f, a, b, size) < 0
    return a[outside], b[outside]


def _color_beside(f: np.ndarray, paint: np.ndarray, a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """The paint on the other side of each edge (from a to b), 0: none."""
    there = np.zeros(size, bool)
    there[a] = there[b] = True
    near = np.nonzero((paint > 0) & (there[f].sum(axis=1) >= 2))[0]
    k = _across(f[near], a, b, size)
    return np.where(k >= 0, paint[near][k], 0) if len(near) else np.zeros(len(a), int)


def _loops(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """Edges put together to closed loops of vertices."""
    after: dict[int, list[int]] = {}
    for i, j in zip(a.tolist(), b.tolist()):
        after.setdefault(i, []).append(j)
    out = []
    while after:
        first = at = next(iter(after))
        loop = []
        while not loop or at != first:
            loop.append(at)
            to = after[at]
            step = to.pop()
            if not to:
                del after[at]
            at = step
        out.append(np.array(loop))
    return out


def _spaced(p: np.ndarray) -> np.ndarray:
    """A closed outline with more points where its edges are long."""
    to = np.roll(p, -1, axis=0) - p
    steps = np.maximum(1, np.ceil(np.linalg.norm(to, axis=1) / SPACING_MM).astype(int))
    which = np.repeat(np.arange(len(p)), steps)
    t = (np.arange(len(which)) - np.repeat(np.cumsum(steps) - steps, steps)) / steps[which]
    return p[which] + to[which] * t[:, None]


def _edges_of_its_own(new: np.ndarray, points: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """New triangles and their points, without inner edges that two other faces of the mesh
    (rest) already share, as beside a sliver at the face's edge. With four faces on one edge
    the piece would touch itself there. Such an edge gets a corner in its middle."""
    def keys(f):
        a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
        return np.minimum(a, b) * size + np.maximum(a, b)
    size = len(points)
    mine, count = np.unique(keys(new), return_counts=True)
    for key in np.intersect1d(mine[count == 2], keys(rest)):
        a, b = key // size, key % size
        both = ((new == a) | (new == b)).sum(axis=1) == 2
        m = len(points)
        points = np.vstack([points, (points[a] + points[b]) / 2])
        new = np.vstack([new[~both], np.where(new[both] == a, m, new[both]), np.where(new[both] == b, m, new[both])])
    return new, points


def _same_face(points: np.ndarray, new: np.ndarray, old: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Whether new triangles fill the same flat face as the old ones: the same edges around
    them, every other edge shared by two, and the same area."""
    def area(f):
        p = points[f]
        u, w = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        return (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / 2
    size = len(points)
    if len(np.unique(new.ravel() * size + new[:, [1, 2, 0]].ravel())) != new.size:
        return False
    c, d = _open_edges(new, size)
    if not np.array_equal(np.sort(c * size + d), np.sort(a * size + b)):
        return False
    now, was = area(new), float(area(old).sum())
    return bool(abs(now.sum() - was) < 1e-3 * was and now[now < 0].sum() > -1e-3 * was)
