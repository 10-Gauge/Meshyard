"""The panel lines worth printing when the nozzle can't show them all.

A panel line on a hull is a centimeter wide: under 0.1 mm on a 1:144 ship. A 0.4 mm nozzle
draws it five times as wide, and with every vent, bolt and hatch drawn like that the hull
looks scratched. So the lines are thinned out the way a map maker does it for a small map:
long lines stay, evenly spaced and with their outlines closed. Small shapes, crowded spots
and lines hard against an edge go. The rules count in line widths, so a larger print of the
same model, or a finer nozzle, keeps more of them. On wings and fins they are less strict: a
short line there is an aileron or a rudder. And a ship gets the same lines left and right.

An engine is the exception. It is nothing but pipes, ribs and bolts, too wide lines still
look right on it, and without them it is a plain tube. The game tells such parts apart: hull
panels take the ship's paint, while engines, guns, landing gear and open bays stay bare metal.
machinery() finds the bare parts that are full of details, and those keep them all.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import parallel

# Marks closer than this (in line widths, like all of these) are one line.
MERGE = 1.5
# Spots along a line are about this far apart.
STEP = 0.3
# A line has to run on for this long. Ends that meet no other line ask for more: EDGED each
# where they run into an edge of the model, LOOSE each where they just stop. What sticks out
# past the last line it crosses by less than LOOSE is cut off.
LONG, EDGED, LOOSE = 16.0, 10.0, 16.0
# Of lines that run side by side closer than this, only the longest is drawn there. What
# goes on elsewhere stays from this length on, and runs into the other line.
APART, REST = 4.0, 5.0
# Where the model is thinner than THIN (of the widths SPAN counts in), it is a wing or a fin.
# Lines there go around ailerons, flaps and rudders. Those stay from SHORT on, HINGE apart,
# and need RIM for each end that runs into the edge.
THIN, SHORT, HINGE, RIM = 3.0, 10.0, 2.5, 5.0
# A gap in an outline is closed along shorter lines when they lead on within this length:
# over more than CROOKED of it they have to be clean ones.
CLOSE, CROOKED = 15.0, 4.0
# A line goes on behind a bolt or a gap as long as this, and around a corner that wide.
BRIDGE, CORNER = 4.0, 2.5
# The surface this far around a line has to face the same way, more or less, for at least
# this share of it: a line in a crowded spot or along an edge can't be told from damage.
AROUND, SMOOTH = 3.0, 0.7
# Lines are drawn as straight as they can be: STIFF says how much a bend costs, and what
# strays farther than STRAY from the rest, like the notch of a hinge, counts for less.
STIFF, STRAY = 3.0, 0.15
# A line has a twin on the other side of the ship where the model has marks this close to it.
TWIN = 1.0
# A groove is level up to FLOOR from its middle and ends at EDGE.
FLOOR, EDGE = 0.28, 0.58
# What a part of the model is made of: painted in the model's own colors, bare, or a window.
# A grille is bare too, but nothing to look for seams around.
PAINTED, BARE, GLASS, GRILLE = 0, 1, 2, 3
# An engine is just as full on a large print, only its details lie farther apart there. So to
# find machinery the model counts as this many line widths long, whatever its size.
SPAN = 375.0
# Machinery is bare. Marks cover CROWDED of what is bare WITHIN this distance, and LARGE of it in
# one piece (line widths squared). The bare surface around that, up to NEAR, comes along.
CROWDED, WITHIN, LARGE, NEAR = 0.4, 20.0, 55.0, 6.0
# Bare trim on a painted hull is no machinery: its surroundings have to be MOSTLY bare. Neither
# is the frame of a WINDOW at least that large (squared), up to FRAME away from it. Spots no
# farther apart than TOUCH are one piece.
MOSTLY, WINDOW, FRAME, TOUCH = 0.65, 150.0, 50.0, 3.5
# On a model with less paint than this share, nothing tells the machinery from the rest.
SOME_PAINT = 0.2
# Shapes that lie MOSTLY this close to machinery go with it: the vents right beside an engine
# belong to it, and half of one would look broken.
BESIDE = 3.0


def _pairs(a: np.ndarray, b: np.ndarray, weight: np.ndarray, count: int):
    from scipy.sparse import coo_matrix
    return coo_matrix((weight, (a, b)), shape=(count, count)).tocsr()


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _spread(marks, place, normal, sigma: float):
    """How the marks (place, normal, weight) lie around each spot, in the plane of the
    surface: the way to their middle, the direction they run in, and how far they stray
    from it (0: a clean line)."""
    from scipy.spatial import cKDTree
    at, facing, weight = marks
    tree, reach = cKDTree(at), 2.5 * sigma
    middle, along, stray = np.zeros_like(place), np.zeros_like(place), np.zeros(len(place))
    k = min(48, len(at))

    def some(s):
        d, i = tree.query(place[s], k=k, distance_upper_bound=reach)
        d, i = d.reshape(-1, k), i.reshape(-1, k)
        hit = np.isfinite(d)
        i, d = np.where(hit, i, 0), np.where(hit, d, reach)
        w = np.exp(-d * d / (2 * sigma * sigma)) * hit * weight[i]
        w *= np.einsum("ij,ikj->ik", normal[s], facing[i]) > 0.5
        q = at[i] - place[s][:, None]
        q -= np.einsum("ikj,ij->ik", q, normal[s])[..., None] * normal[s][:, None]
        total = np.maximum(w.sum(axis=1), 1e-18)[:, None]
        middle[s] = (w[..., None] * q).sum(axis=1) / total
        q -= middle[s][:, None]
        size, way = np.linalg.eigh(np.einsum("ik,ikj,ikl->ijl", w, q, q) / total[..., None])
        along[s] = way[:, :, 2]
        stray[s] = size[:, 1] / np.maximum(size[:, 2], 1e-18)
    parallel.by_rows(some, len(place), 10_000)
    return middle, along, stray


def _centers(marks, width: float):
    """Spots along the middle of the lines the marks make up: their places and normals."""
    marks = marks.gathered(STEP * width)
    fixed = marks.place, marks.normal, np.sqrt(marks.size)
    place = marks.place.copy()
    todo = np.arange(len(place))
    for _ in range(12):
        middle, along, _ = _spread(fixed, place[todo], marks.normal[todo], MERGE / 2 * width)
        step = middle - _dot(middle, along)[:, None] * along
        place[todo] += step
        todo = todo[np.linalg.norm(step, axis=1) > 0.03 * width]
        if len(todo) < 0.01 * len(place):
            break
    marks.place = place
    marks = marks.gathered(STEP * width)
    return marks.place, marks.normal, fixed


def _strands(place: np.ndarray, a: np.ndarray, b: np.ndarray, least: float) -> list[np.ndarray]:
    """The longest way through each group of linked spots, for groups at least that long."""
    from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
    n = len(place)
    tree = minimum_spanning_tree(_pairs(a, b, np.linalg.norm(place[a] - place[b], axis=1) + 1e-9, n))
    tree = tree + tree.T
    _, group = connected_components(tree, directed=False)
    _, first = np.unique(group, return_index=True)

    def farthest(starts):
        far, back, _ = dijkstra(tree, directed=False, indices=starts, return_predecessors=True, min_only=True)
        order = np.lexsort((far, group))
        return order[np.append(np.diff(group[order]) > 0, True)], far, back
    ends, far, back = farthest(farthest(first)[0])
    out = []
    for p in ends[far[ends] >= least]:
        way = [p]
        while back[way[-1]] >= 0:
            way.append(back[way[-1]])
        out.append(np.array(way))
    return out


def _bridges(place, normal, a, b, width: float):
    """Links from one end of a line to the next: where it goes on behind a bolt or a gap, or
    around a corner."""
    from scipy.spatial import cKDTree
    lines = _strands(place, a, b, 1.5 * width)
    if not lines:
        return np.zeros((2, 0), int)
    ends = np.array([(x[0], x[-1]) for x in lines]).ravel()
    long = np.repeat([_length(place, x)[-1] for x in lines], 2)
    out = place[ends] - place[np.array([(x[min(5, len(x) - 1)], x[max(-6, -len(x))]) for x in lines]).ravel()]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    i, j = cKDTree(place[ends]).query_pairs(BRIDGE * width, output_type="ndarray").T
    q = place[ends[j]] - place[ends[i]]
    d = np.linalg.norm(q, axis=1)
    on, turn = np.minimum(_dot(q, out[i]), -_dot(q, out[j])), _dot(out[i], out[j])
    aside = np.sqrt(np.maximum(d * d - on * np.abs(on), 0))
    ok = (on > -0.3 * width) & (_dot(normal[ends[i]], normal[ends[j]]) > 0.5)
    onward = ok & (aside < 0.3 * (width + d)) & (turn < -0.8)
    corner = ok & (d < CORNER * width) & (turn < 0.3) & (np.minimum(long[i], long[j]) > REST * width)
    cost = np.where(onward, d + 2 * aside, np.where(corner, 100 * width + d, np.inf))
    free, links = np.ones(len(ends), bool), []
    for k in np.argsort(cost)[:np.count_nonzero(onward | corner)]:
        if free[i[k]] and free[j[k]]:
            free[[i[k], j[k]]] = False
            links.append((ends[i[k]], ends[j[k]]))
    return np.array(links, int).reshape(-1, 2).T


def _filled(lines, bridges, place, normal, along, width: float):
    """The lines with spots in their gaps as well, around the corner if there is one. Returns
    the new spots as (from, to, how far on, how far off the straight way) too."""
    closed = {frozenset(x) for x in bridges.T.tolist()}
    out, gaps, n = [], [], len(place)
    for line in lines:
        ring = frozenset((line[0], line[-1])) in closed
        way = np.append(line, line[0]) if ring else line
        parts, last = [], 0
        for i in np.flatnonzero(np.diff(_length(place, way)) > 2 * STEP * width):
            p, q = place[way[i]], place[way[i + 1]]
            before, after = max(i - 4, 0), min(i + 5, len(way) - 1)
            if ring:
                before, after = (i - 4) % len(line), (i + 5) % len(line)
            corner = _crossing(p, p - place[way[before]], q, q - place[way[after]], 1.5 * CORNER * width)
            points = np.stack([p, q] if corner is None else [p, corner, q])
            far = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
            t = np.linspace(0, 1, int(np.ceil(far[-1] / (STEP * width))) + 1)[1:-1, None]
            new = np.stack([np.interp(t[:, 0] * far[-1], far, points[:, k]) for k in range(3)], axis=1)
            gaps.append((np.full(len(t), way[i]), np.full(len(t), way[i + 1]), t, new - p - t * (q - p)))
            parts += [way[last:i + 1], n + np.arange(len(t))]
            last, n = i + 1, n + len(t)
        out.append(np.concatenate([*parts, way[last:len(line)]]))
    if not gaps:
        return out, place, normal, along, None
    a, b, t, off = gaps = [np.concatenate(x) for x in zip(*gaps)]
    turn = normal[a] + t * (normal[b] - normal[a])
    place = np.concatenate([place, place[a] + t * (place[b] - place[a]) + off])
    normal = np.concatenate([normal, turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-12)])
    along = np.concatenate([along, np.zeros_like(off)])
    for line in out:
        new = line >= len(along) - len(a)
        if new.any():
            way = np.gradient(place[line], axis=0)[new]
            along[line[new]] = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    return out, place, normal, along, gaps


def _crossing(p, u, q, v, most: float):
    """Where two lines meet that run on from p along u and from q along v, if they turn a
    corner there, at most that far away."""
    u, v = (x / max(np.linalg.norm(x), 1e-12) for x in (u, v))
    c, w = u @ v, p - q
    if c < -0.8 or c > 0.9:
        return None
    s, r = (c * (v @ w) - u @ w) / (1 - c * c), (v @ w - c * (u @ w)) / (1 - c * c)
    return (p + s * u + q + r * v) / 2 if 0 < s < most and 0 < r < most else None


def _smooth_around(place, normal, surface, width: float, chunk: int = 4000) -> np.ndarray:
    """The share of the printed surface around each spot that faces the same way."""
    out = np.zeros(len(place))
    for a in range(0, len(place), chunk):
        x, n = place[a:a + chunk], normal[a:a + chunk]
        found = surface.tree.query_ball_point(x, AROUND * width, workers=parallel.workers(x))
        many = np.array([len(i) for i in found])
        i, to = np.concatenate([np.asarray(i, np.int64) for i in found]), np.repeat(np.arange(len(x)), many)
        same = _dot(surface.n[i], n[to]) > 0.8
        # the far side of a wing doesn't count
        near = same | (np.abs(_dot(surface.v[i] - x[to], n[to])) < AROUND / 2 * width)
        out[a:a + chunk] = np.bincount(to, same, len(x)) / np.maximum(np.bincount(to, near, len(x)), 1)
    return out


def _length(place: np.ndarray, way: np.ndarray) -> np.ndarray:
    """How far along a line each of its spots is."""
    return np.append(0, np.cumsum(np.linalg.norm(np.diff(place[way], axis=0), axis=1)))


def _solid(place, way, thin, width: float) -> bool:
    """Whether a line is long enough. The gaps it was carried over count against it, less so
    on a wing, where they are the notches of hinges."""
    far = _length(place, way)
    step = np.diff(far)
    gaps = step[step > width].sum()
    if thin[way[0]]:
        return bool(far[-1] - gaps >= SHORT * width)
    return bool(far[-1] - 3 * gaps >= LONG * width)


def _closed(line: np.ndarray, rest: list[np.ndarray], place, width: float) -> np.ndarray:
    """The line and the pieces, each too short to be a line, that lead from its one end around
    to the other. Only the line where none do."""
    ends = place[np.array([(x[0], x[-1]) for x in rest], int).reshape(-1, 2)]
    free, out = np.ones(len(rest), bool), line
    while np.linalg.norm(place[out[-1]] - place[line[0]]) > BRIDGE * width:
        d = np.where(free[:, None], np.linalg.norm(ends - place[out[-1]], axis=2), np.inf)
        if not free.any() or d.min() > BRIDGE * width:
            return line
        k, e = np.unravel_index(np.argmin(d), d.shape)
        free[k] = False
        out = np.concatenate([out, rest[k][::-1 if e else 1]])
    return out


def _doubles(line: np.ndarray, place, along, width: float) -> bool:
    """Whether a line mostly runs back beside itself: the outline of a slot."""
    from scipy.spatial import cKDTree
    far = _length(place, line)
    a, b = cKDTree(place[line]).query_pairs(0.75 * APART * width, output_type="ndarray").T
    q = place[line[b]] - place[line[a]]
    d = np.linalg.norm(q, axis=1)
    gone = np.abs(far[a] - far[b])
    back = (np.minimum(gone, far[-1] - gone + d) > 2 * d + width) & (np.abs(_dot(along[line[a]], along[line[b]])) > 0.7)
    return len(np.unique(np.concatenate([a[back], b[back]]))) > 0.5 * len(line)


def _spaced(lines: list[np.ndarray], place, normal, along, thin, width: float):
    """The lines, longest first, drawn only once where they run side by side. Returns them
    and the joints: (line, which end, line it runs into, [spot there, spot at the end])."""
    from scipy.spatial import cKDTree
    out, joints = [], []
    taken = np.full(len(place), -1)
    tree = cKDTree(place)
    for line in lines:
        near = tree.query_ball_point(place[line], APART * width)
        i, j = np.repeat(np.arange(len(line)), [len(x) for x in near]), np.concatenate([np.asarray(x, np.int64) for x in near])
        ok = taken[j] >= 0
        i, j = i[ok], j[ok]
        q = place[j] - place[line[i]]
        t = along[line[i]]
        across = np.linalg.norm(q - _dot(q, t)[:, None] * t, axis=1)
        ok = ((np.abs(_dot(t, along[j])) > 0.8) & (_dot(normal[line[i]], normal[j]) > -0.2)
              & (across > 0.7 * np.linalg.norm(q, axis=1))
              & ((across < HINGE * width) | ~thin[line[i]] | ~thin[j]))
        beside = np.zeros(len(line), bool)
        beside[i[ok]] = True
        for a, b in _runs(beside):      # passing one close by is fine
            beside[a:b] = a == 0 or b == len(line) or b - a > REST / STEP
        if beside.mean() > 0.5:     # too little of it would be left
            continue
        ring = beside.any() and _is_ring(line, place, width)
        if ring:        # its ends shouldn't cut it once more
            line, beside = np.roll(line, -beside.argmax()), np.roll(beside, -beside.argmax())
        far = _length(place, line)
        # the stretches on their own, leaving out what is hardly more than a wiggle
        edge = np.flatnonzero(np.diff(np.concatenate([[True], beside, [True]]).astype(int)))
        for a, b in zip(edge[::2], edge[1::2] - 1):
            whole = a == 0 and b == len(line) - 1
            if not whole and far[b] - far[a] < REST * width:
                continue
            k = len(out)
            out.append(line[a:b + 1])
            for e, cut in ((0, a > 0), (-1, b < len(line) - 1)):
                if cut or ring:
                    to = _onto(out[k][::1 if e == 0 else -1], place, taken, tree, width)
                    if to is not None:
                        joints.append((k, e, taken[to], np.array([to, out[k][e]])))
        for k in range(len(out)):
            taken[out[k]] = k
    return out, joints


def _onto(line: np.ndarray, place, taken, tree, width: float):
    """The spot on another line that a line, followed from its far end to its first spot and
    on, runs into."""
    near = np.array(tree.query_ball_point(place[line[0]], 1.5 * APART * width), np.int64)
    near = near[taken[near] >= 0]
    if not len(near):
        return None
    ahead = place[line[0]] - place[line[min(6, len(line) - 1)]]
    q = place[near] - place[line[0]]
    d = np.linalg.norm(q, axis=1)
    onward = q @ ahead / np.maximum(np.linalg.norm(ahead) * d, 1e-12)
    return near[np.argmin(d * np.where(onward > 0.9, 1, 4 - 2 * onward))]


def _closings(lines: list[np.ndarray], ends, place, clean, links, width: float):
    """From these ends of the lines, the shortest way over the other marks to a line, or on
    to the line's own other end: (line, which end, line it leads to, spots from there)."""
    from scipy.sparse.csgraph import dijkstra
    n = len(place)
    of = np.full(n, -1)
    for k, line in enumerate(lines):
        of[line] = k
    a, b = links
    ok = (of[a] != of[b]) | (of[a] < 0)
    a, b = a[ok], b[ok]
    graph = _pairs(a, b, np.linalg.norm(place[a] - place[b], axis=1) + 1e-9, n)
    chunk, out = max(1, 4_000_000 // n), []
    for c in range(0, len(ends), chunk):
        some = ends[c:c + chunk]
        far, back = dijkstra(graph, directed=False, indices=[lines[k][e] for k, e in some],
                             limit=CLOSE * width, return_predecessors=True)
        for (k, e), far, back in zip(some, far, back):
            line = lines[k][::1 if e == 0 else -1]
            to = np.nonzero((of >= 0) & np.isfinite(far) & (far > 0))[0]
            if not len(to):
                continue
            ahead = place[line[0]] - place[line[min(4, len(line) - 1)]]
            q = place[to] - place[line[0]]
            straight = np.linalg.norm(q, axis=1)
            ok = (far[to] < 1.6 * straight + 0.3 * width) & (q @ ahead > -0.2 * straight * np.linalg.norm(ahead))
            own = np.full(n, np.inf)
            own[line] = _length(place, line)
            to = to[ok & (far[to] < 0.4 * own[to])]
            if not len(to):
                continue
            way = [to[np.argmin(far[to])]]
            while back[way[-1]] >= 0:
                way.append(back[way[-1]])
            if np.count_nonzero(~clean[way]) * STEP <= CROOKED:
                # straight into the line there: it may run over a gap that has no marks
                other = lines[of[way[0]]]
                i = int(np.flatnonzero(other == way[0])[0])
                other = other[max(i - round(BRIDGE / STEP), 0):i + round(BRIDGE / STEP) + 1]
                way[0] = other[np.argmin(np.linalg.norm(place[other] - place[way[min(1, len(way) - 1)]], axis=1))]
                out.append((k, e, of[way[0]], np.array(way)))
    return out


def _is_ring(line: np.ndarray, place, width: float) -> bool:
    return bool(np.linalg.norm(place[line[0]] - place[line[-1]]) < 1.5 * width)


def _held(lines, joints, place, smooth, thin, width: float):
    """Which lines stay (the shorter ones only as long as their ends meet something), which
    ends run into an edge, and which just stop."""
    from scipy.spatial import cKDTree
    of = np.repeat(np.arange(len(lines)), [len(x) for x in lines])
    tree, long = cKDTree(place[np.concatenate(lines)]), np.array([_length(place, x)[-1] for x in lines])
    meets, edges = {}, set()      # (line, end): the lines it meets there
    for k, line in enumerate(lines):
        for e, last in ((0, line[:6]), (-1, line[-6:])):
            meets[k, e] = set(of[tree.query_ball_point(place[line[e]], 1.6 * width)]) - {k}
            if smooth[last].min() < SMOOTH:
                edges.add((k, e))
    for k, e, to, way in joints:
        for this, end, other in ((k, e, to), (to, 0, k), (to, -1, k)):
            if lines[this][end] in (way[0], way[-1]):
                meets[this, end].add(other)
    rings = [_is_ring(line, place, width) for line in lines]
    stays = np.ones(len(lines), bool)
    while True:
        ends = [(k, e) for k in np.flatnonzero(stays) if not rings[k] for e in (0, -1)
                if not any(stays[j] for j in meets[k, e])]
        need = np.zeros(len(lines))
        for k, e in ends:
            wing = thin[lines[k][e]]
            need[k] += (RIM if wing else EDGED) if (k, e) in edges else SHORT if wing else LOOSE
        short = stays & (long < need * width)
        if not short.any():
            return stays, edges.intersection(ends), [x for x in ends if x not in edges]
        stays &= ~short


def _trimmed(lines, joints, stays, loose, place, width: float):
    """The lines without the short ends that stick out past the last line they cross."""
    from scipy.spatial import cKDTree
    drawn = [(k, lines[k]) for k in np.flatnonzero(stays)]
    drawn += [(k, way) for k, _, to, way in joints if stays[k] and stays[to]]
    of, tree = np.repeat([k for k, _ in drawn], [len(x) for _, x in drawn]), cKDTree(place[np.concatenate([x for _, x in drawn])])
    out = list(lines)
    for k, e in loose:
        line = out[k][::1 if e == 0 else -1]
        far = _length(place, line)
        for i in range(np.searchsorted(far, min(LOOSE * width, far[-1] / 2))):
            if any(of[j] != k for j in tree.query_ball_point(place[line[i]], 0.5 * width)):
                out[k] = line[i:][::1 if e == 0 else -1]
                break
    return out


def _straightened(p: np.ndarray, width: float, ring: bool) -> np.ndarray:
    """A line of evenly spaced spots without its small wobbles and notches. Every bend costs
    as much as it turns, so it stays straight between a few of them, and corners stay sharp."""
    from scipy.linalg import solveh_banded
    n = len(p)
    if n < 5:
        return p
    over = min(n - 1, 40) if ring else 0
    want = np.concatenate([p[:-1][-over:], p[:-1], p[:over + 1]]) if ring else p
    out = want
    for _ in range(25):
        bend = np.linalg.norm(out[:-2] - 2 * out[1:-1] + out[2:], axis=1)
        cost = STIFF * width / np.maximum(bend, 1e-3 * width)
        weight = 1 / np.maximum(np.linalg.norm(out - want, axis=1) / (STRAY * width), 1)
        if not ring:
            weight[[0, -1]] = 1e3
        bands = np.zeros((3, len(want)))
        bands[0] = weight
        for i, x in enumerate((cost, 4 * cost, cost)):
            bands[0, i:i + len(cost)] += x
        for i in (0, 1):
            bands[1, i:i + len(cost)] -= 2 * cost
        bands[2, :len(cost)] = cost
        last, out = out, solveh_banded(bands, weight[:, None] * want, lower=True)
        if np.abs(out - last).max() < 0.005 * width:
            break
    return np.append(out[over:over + n - 1], out[over:over + 1], axis=0) if ring else out


def _drawn(p: np.ndarray, width: float, ring: bool = False) -> np.ndarray:
    """A clean line through these spots, as spots at most STEP apart."""
    far = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    at = np.linspace(0, far[-1], max(int(np.ceil(far[-1] / (STEP * width))), 2) + 1)
    p = _straightened(np.stack([np.interp(at, far, p[:, k]) for k in range(3)], axis=1), width, ring)
    before, after = (p[-2:-1], p[1:2]) if ring else (2 * p[:1] - p[1:2], 2 * p[-1:] - p[-2:-1])
    p = np.concatenate([before, p, after])
    return (p[:-2] + 2 * p[1:-1] + p[2:]) / 4


def _on_a_wing(place: np.ndarray, normal: np.ndarray, surface) -> bool:
    """Whether a line lies on a thin part of the model, with its other side right behind."""
    deep = THIN * surface.model.size / SPAN + 2 * surface.skin
    out = np.zeros(len(place), bool)
    for far in np.arange(surface.skin, deep, surface.skin):
        todo = np.flatnonzero(~out)
        if 2 * len(todo) < len(out):        # that settles it
            return True
        d, i = surface.tree.query(place[todo] - far * normal[todo], distance_upper_bound=surface.skin, workers=parallel.workers(todo))
        near = np.isfinite(d)
        near[near] = _dot(surface.n[i[near]], normal[todo][near]) < -0.3
        out[todo[near]] = True
    return bool(out.mean() > 0.5)


def _runs(which: np.ndarray) -> list[tuple[int, int]]:
    """Where one or more in a row are set: (first, last + 1)."""
    edge = np.flatnonzero(np.diff(np.concatenate([[False], which, [False]]).astype(int)))
    return list(zip(edge[::2], edge[1::2]))


def _both_sides(lines: list[np.ndarray], marks, surface, width: float) -> list[np.ndarray]:
    """The lines, the same on the left and the right of a ship: what was picked on one side is
    drawn on the other one too, if the model has it there. What only one side has stays on
    that side. `marks` are spots on all lines of the model: (place, normal, the way they run)."""
    from scipy.spatial import cKDTree
    if surface.model.middle is None or not lines:
        return lines
    spots, up, runs = marks
    tree, rest = cKDTree(spots), round(REST / STEP)
    drawn, copied = [], []      # what is drawn where it was picked, and what on the other side

    def described(x):
        way = np.gradient(x, axis=0)
        n = surface.n[surface.tree.query(x, workers=parallel.workers(x))[1]]
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
        return x, n, way, np.full(len(x), _on_a_wing(x, n, surface))

    def marked(x):
        """Which spots of a line the model has marks at that run the same way. Short gaps
        are fine."""
        _, n, way, _ = described(x)
        near = tree.query_ball_point(x, TWIN * width, workers=parallel.workers(x))
        i, j = np.repeat(np.arange(len(x)), [len(y) for y in near]), np.concatenate([np.asarray(y, np.int64) for y in near])
        ok = np.zeros(len(x), bool)
        ok[i[(_dot(n[i], up[j]) > 0.3) & (np.abs(_dot(way[i], runs[j])) > 0.8)]] = True
        for a, b in _runs(~ok):
            ok[a:b] = 0 < a and b < len(ok) and b - a <= BRIDGE / STEP
        return ok

    def draw(x, on: list, others: list):
        """Draw a line next to the others, without what is there already or runs too close
        beside one of them. Returns what was drawn."""
        x, n, way, thin = described(x)
        free = np.ones(len(x), bool)
        if others:
            p, facing, along, wing = (np.concatenate(y) for y in zip(*others))
            near = cKDTree(p).query_ball_point(x, 0.9 * APART * width, workers=parallel.workers(x))
            i, j = np.repeat(np.arange(len(x)), [len(y) for y in near]), np.concatenate([np.asarray(y, np.int64) for y in near])
            q = p[j] - x[i]
            d, aside = np.linalg.norm(q, axis=1), np.linalg.norm(q - _dot(q, way[i])[:, None] * way[i], axis=1)
            beside = (np.abs(_dot(way[i], along[j])) > 0.8) & (aside > 0.7 * d) & ((d < 0.9 * HINGE * width) | ~thin[i] | ~wing[j])
            free[i[(_dot(n[i], facing[j]) > 0.3) & (beside | (d < 0.8 * width))]] = False
            for a, b in _runs(~free):       # crossing a line or running into it is fine
                free[a:b] = b - a < 1.5 * APART / STEP
        whole, out = free.all(), []
        if not whole and np.linalg.norm(x[0] - x[-1]) < STEP * width:
            k = int(free.argmin())
            x, free = np.concatenate([x[k:-1], x[:k + 1]]), np.concatenate([free[k:-1], free[:k + 1]])
        for a, b in _runs(free):
            if whole or b - a >= rest:
                y = x[a:b]
                for end, cut in ((0, a > 0), (-1, b < len(x))):
                    if cut:
                        y = _run_into(y, end, p, width)
                on.append(described(y))
                out.append(y)
        return out
    for line in sorted(lines, key=len, reverse=True):
        for x in draw(line, drawn, copied):
            x = surface.model.mirrored(x)
            for a, b in _runs(marked(x)):
                # a smaller part of it has to be a line in its own right
                if b - a > 0.6 * len(x) or (b - a >= LONG / STEP and _smooth_around(
                        x[a:b], described(x[a:b])[1], surface, width).mean() > SMOOTH):
                    draw(x[a:b], copied, drawn)
    return [x for x, *_ in drawn + copied]


def _run_into(line: np.ndarray, end: int, others: np.ndarray, width: float) -> np.ndarray:
    """The line, led on from its first or last spot (0, -1) to one of the others' spots."""
    line = line[::-1] if end else line
    ahead, q = line[0] - line[min(6, len(line) - 1)], others - line[0]
    d = np.linalg.norm(q, axis=1)
    onward = q @ ahead / np.maximum(np.linalg.norm(ahead) * d, 1e-12)
    k = int(np.argmin(d * np.where(onward > 0.9, 1, 4 - 2 * onward)))
    if STEP * width < d[k] < 1.5 * APART * width:
        t = np.linspace(1, 0, int(np.ceil(d[k] / (STEP * width))), endpoint=False)[:, None]
        line = np.concatenate([line[0] + t * q[k], line])
    return line[::-1] if end else line


def _patches(place: np.ndarray, normal: np.ndarray, size: float):
    """Spots gathered in small patches, those on the two sides of a thin part apart: which
    one each belongs to, their middles and normals."""
    axis = np.argmax(np.abs(normal), axis=1)
    c = np.floor((place - place.min(axis=0)) / size).astype(np.int64)
    side = axis * 2 + (normal[np.arange(len(normal)), axis] > 0)
    _, to = np.unique((c[:, 0] << 42) | (c[:, 1] << 22) | (c[:, 2] << 3) | side, return_inverse=True)
    to = to.ravel()
    middle, facing = (np.stack([np.bincount(to, x[:, k]) for k in range(3)], axis=1) / np.bincount(to)[:, None]
                      for x in (place, normal))
    return to, middle, facing / np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-12)


def _neighbors(place: np.ndarray, normal: np.ndarray, within: float):
    """Pairs of spots on the same side that lie that close."""
    from scipy.spatial import cKDTree
    a, b = cKDTree(place).query_pairs(within, output_type="ndarray").T
    ok = _dot(normal[a], normal[b]) > 0.3
    return a[ok], b[ok]


@dataclass
class Model:
    """The model a printed surface is from. Its pieces can get surfaces of their own, and have to
    look the way they do on the whole model."""
    size: float                     # its longest side (mm)
    # a spot on the plane between its left and right side, and the way across
    middle: tuple[np.ndarray, np.ndarray] | None = None
    # whether enough of it is painted to tell machinery by that: the first surface settles it for
    # all, so that should be the hull and not a turret
    painted: bool | None = None

    def mirrored(self, x: np.ndarray) -> np.ndarray:
        """Where these spots are on the other side."""
        at, across = self.middle
        return x - 2 * ((x - at) @ across)[:, None] * across


def machinery(marks, surface) -> np.ndarray:
    """Which vertices of the printed surface belong to machinery: engines, guns, landing gear,
    open bays. All details can stay there: among pipes and ribs one more line looks right,
    while on a smooth wing it looks like a scratch."""
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree
    v, model, none = surface.v, surface.model, np.zeros(len(surface.v), bool)
    if surface.kind is None or not len(marks) or model.size <= 0:
        return none
    look = model.size / SPAN
    # the surface in small patches: how large they are, and what the model is made of there
    to, place, normal = _patches(v, surface.n, 2 * look)
    n, each = len(place), surface.area()
    area, order = np.bincount(to, each), np.lexsort((((v - place[to]) ** 2).sum(axis=1), to))
    kind = surface.shows(v[order[np.append(True, np.diff(to[order]) > 0)]])
    if model.painted is None:
        model.painted = area[kind == PAINTED].sum() >= SOME_PAINT * area.sum()
    if not model.painted:
        return none
    a, b = _neighbors(place, normal, NEAR * look)
    d = np.linalg.norm(place[a] - place[b], axis=1)
    touch = d < TOUCH * look

    def around(what):
        """The sum of it over all patches nearby."""
        return what + np.bincount(a, what[b], n) + np.bincount(b, what[a], n)

    def large(which, size, least: float):
        """Those that touch enough others to come to `least` together."""
        ok = touch & which[a] & which[b]
        count, group = connected_components(_pairs(a[ok], b[ok], np.ones(ok.sum()), n), directed=False)
        return which & (np.bincount(group, size * which, count) > least * look * look)[group]

    def reached(which, start, far: float):
        """Those that aren't farther than that from a start, on the way over the others."""
        start, ok = np.flatnonzero(which & start), touch & which[a] & which[b]
        if not len(start):
            return np.zeros(n, bool)
        return np.isfinite(dijkstra(_pairs(a[ok], b[ok], d[ok], n), directed=False, indices=start,
                                    limit=far * look, min_only=True))
    # bare parts, without trim and window frames
    bare, window = kind == BARE, large(kind == GLASS, area, WINDOW)
    body = reached(bare, around(area * bare) > MOSTLY * around(area), NEAR)
    window |= np.bincount(a, window[b] & touch, n) + np.bincount(b, window[a] & touch, n) > 0
    body &= ~reached(body, window, FRAME)
    if not body.any():
        return none
    # where the marks crowd together on them. That changes slowly: larger blocks will do to add up
    marked = np.isfinite(cKDTree(marks.place).query(v, distance_upper_bound=0.6 * look, workers=parallel.workers(v))[0])
    marked = np.bincount(to, each * marked)
    block, middle, facing = _patches(place, normal, 5 * look)
    pairs = cKDTree(place).sparse_distance_matrix(cKDTree(middle), WITHIN * look, output_type="ndarray")
    i, j = pairs["i"], pairs["j"]
    ok = body[i] & (_dot(normal[i], facing[j]) > 0.3)
    some, whole = (np.bincount(i[ok], np.bincount(block, x * bare)[j[ok]], n) for x in (marked, area))
    out = reached(body, large(body & (some > CROWDED * whole), marked, LARGE), NEAR)
    if model.middle is not None:    # the same left and right
        d, i = cKDTree(place).query(model.mirrored(place), distance_upper_bound=2 * look, workers=parallel.workers(place))
        ok = np.isfinite(d) & bare
        facing = model.mirrored(place + normal) - model.mirrored(place)
        ok[ok] = out[i[ok]] & (_dot(facing[ok], normal[i[ok]]) > 0.3)
        out |= ok
    return out[to]


def beside(marks, within: np.ndarray, lines: list[np.ndarray], width: float) -> np.ndarray:
    """Which marks go with machinery, when `within` are the ones in it: whole shapes right
    beside it come along. The main lines go their own way."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    left = ~within
    if lines:
        d, _ = cKDTree(np.concatenate(lines)).query(marks.place, distance_upper_bound=0.75 * width, workers=parallel.workers(marks.place))
        left &= ~np.isfinite(d)
    if not left.any() or not within.any():
        return within
    place, normal = marks.place[left], marks.normal[left]
    d, i = cKDTree(marks.place[within]).query(place, distance_upper_bound=BESIDE * width, workers=parallel.workers(place))
    near = np.isfinite(d)
    near[near] = _dot(normal[near], marks.normal[within][i[near]]) > 0.3
    to, middle, facing = _patches(place, normal, 0.5 * width)
    a, b = _neighbors(middle, facing, 1.25 * width)
    count, shape = connected_components(_pairs(a, b, np.ones(len(a)), len(middle)), directed=False)
    shape = shape[to]
    out = within.copy()
    out[left] = (np.bincount(shape, near, count) > MOSTLY * np.bincount(shape, minlength=count))[shape]
    return out


def outside(lines: list[np.ndarray], busy: np.ndarray, surface) -> list[np.ndarray]:
    """The lines without what runs through machinery, whose own details take over there."""
    out = []
    for line in lines:
        free = ~busy[surface.tree.query(line, workers=parallel.workers(line))[1]]
        edge = np.flatnonzero(np.diff(np.concatenate([[False], free, [False]]).astype(int)))
        out += [line[max(a - 3, 0):b + 3] for a, b in zip(edge[::2], edge[1::2]) if b - a > 3]
    return out


def main_lines(marks, surface, width: float) -> list[np.ndarray]:
    """The lines worth printing among the marks (relief.Marks) on a printed surface
    (relief.Surface), each as spots STEP line widths apart."""
    from scipy.spatial import cKDTree
    if len(marks) < 4:
        return []
    place, normal, marks = _centers(marks, width)
    _, along, stray = _spread((place, normal, np.ones(len(place))), place, normal, 0.5 * width)
    spots = place, normal, along
    a, b = cKDTree(place).query_pairs(1.6 * width, output_type="ndarray").T
    ok = _dot(normal[a], normal[b]) > 0.3
    a, b = a[ok], b[ok]
    q = place[b] - place[a]
    d = np.linalg.norm(q, axis=1)
    onward = np.minimum(np.abs(_dot(q, along[a])), np.abs(_dot(q, along[b]))) > 0.8 * d
    clean = stray < 0.12
    ok = ((d < width) & clean[a] & clean[b] & (np.abs(_dot(along[a], along[b])) > 0.82)
          & (onward | (d < 0.35 * width)))
    if not ok.any():
        return []
    bridges = _bridges(place, normal, a[ok], b[ok], width)
    strands, thin = _strands(place, np.append(a[ok], bridges[0]), np.append(b[ok], bridges[1]), REST * width), np.zeros(len(place), bool)
    for line in strands:
        if _length(place, line)[-1] >= SHORT * width:
            thin[line] = _on_a_wing(place[line], normal[line], surface)
    solid = [_solid(place, x, thin, width) for x in strands]
    lines, rest = ([x for x, long in zip(strands, solid) if long == which] for which in (True, False))
    if not lines:
        return []
    lines, place, normal, along, gaps = _filled(lines, bridges, place, normal, along, width)
    clean = np.append(clean, np.zeros(len(place) - len(clean), bool))
    if gaps:
        thin = np.append(thin, thin[gaps[0]])
    some = np.concatenate(lines)
    smooth = np.ones(len(place))
    smooth[some] = _smooth_around(place[some], normal[some], surface, width)
    lines = [x for x in lines if smooth[x].mean() > SMOOTH and not _doubles(_closed(x, rest, place, width), place, along, width)]
    if not lines:
        return []
    lines.sort(key=lambda x: -_length(place, x)[-1])
    # what isn't drawn beside another line is no way to close an outline either
    left = np.ones(len(place), bool)
    left[np.concatenate(lines)] = False
    lines, joints = _spaced(lines, place, normal, along, thin, width)
    left[np.concatenate(lines)] = True
    ok = left[a] & left[b]
    joined = {(k, e) for k, e, _, _ in joints}
    ends = [(k, e) for k, x in enumerate(lines) if not _is_ring(x, place, width) for e in (0, -1) if (k, e) not in joined]
    joints += _closings(lines, ends, place, clean, (a[ok], b[ok]), width)
    stays, edges, loose = _held(lines, joints, place, smooth, thin, width)
    if loose:
        lines = _trimmed(lines, joints, stays, loose, place, width)
    # back to where the marks are: drawing them together cut the corners
    for sigma in (0.6, 0.45):
        middle, along, _ = _spread(marks, place, normal, sigma * width)
        place = place + middle - _dot(middle, along)[:, None] * along
    if gaps:
        a, b, t, off = gaps
        place[len(place) - len(a):] = place[a] + t * (place[b] - place[a]) + off
    out = []
    for k, line in enumerate(lines):
        if not stays[k]:
            continue
        if _is_ring(line, place, width):
            out.append(_drawn(place[np.append(line, line[0])], width, ring=True))
            continue
        p = place[line]
        for e in (0, -1):
            way = next((place[w] for i, end, to, w in joints if (i, end) == (k, e) and stays[to]), None)
            if way is None and (k, e) in edges:     # on over the edge
                on = p[e] - p[min(5, len(p) - 1) if e == 0 else max(-6, -len(p))]
                way = (p[e] + on / max(np.linalg.norm(on), 1e-12) * 2.5 * width)[None]
            if way is not None:
                p = np.concatenate([way, p] if e == 0 else [p, way[::-1]])
        out.append(_drawn(p, width))
    return _both_sides(out, spots, surface, width)


class Grooves:
    """The lines cut into the surface, as wide as the printer draws and evenly deep: `depth`
    mm on the sides, up to `flat` where the surface lies flat."""

    def __init__(self, lines: list[np.ndarray], surface, width: float, depth: float, flat: float = 0.0):
        from scipy.spatial import cKDTree
        self.width, self.depth, self.flat = width, depth, max(flat, depth)
        self.place = np.concatenate(lines)
        self.along = np.concatenate([np.gradient(x, axis=0) for x in lines])
        self.along /= np.maximum(np.linalg.norm(self.along, axis=1, keepdims=True), 1e-12)
        self.normal = surface.n[surface.tree.query(self.place, workers=parallel.workers(self.place))[1]]
        self.tree = cKDTree(self.place)

    @property
    def reach(self) -> float:
        return (EDGE + STEP / 2) * self.width

    def near(self, x: np.ndarray, extra: np.ndarray | float = 0.0) -> np.ndarray:
        """Which points, or things as large as `extra` around them, a line moves."""
        if not len(x):
            return np.zeros(0, bool)
        d, _ = self.tree.query(x, distance_upper_bound=self.reach + np.max(extra), workers=parallel.workers(x))
        return d < self.reach + extra

    def heights(self, x: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Height of the surface at x (mm, negative: cut in)."""
        off, k = np.full(len(x), np.inf), min(6, len(self.place))

        def some(s):
            d, i = self.tree.query(x[s], k=k, distance_upper_bound=self.reach)
            d, i = d.reshape(-1, k), i.reshape(-1, k)
            hit = np.isfinite(d)
            i = np.where(hit, i, 0)
            q = x[s][:, None] - self.place[i]
            q -= np.einsum("ikj,ij->ik", q, n[s])[..., None] * n[s][:, None]
            far = np.abs(np.einsum("ikj,ikj->ik", q, self.along[i]))
            aside = np.sqrt(np.maximum((q * q).sum(axis=2) - far * far, 0))
            d = np.hypot(aside, np.maximum(far - 0.55 * STEP * self.width, 0))
            d[~hit | (np.einsum("ij,ikj->ik", n[s], self.normal[i]) < 0.2)] = np.inf
            off[s] = d.min(axis=1)
        parallel.by_rows(some, len(x), 50_000)
        r = np.clip((EDGE - off / self.width) / (EDGE - FLOOR), 0, 1)
        return -r * r * (3 - 2 * r) * np.maximum(self.depth, self.flat * np.abs(n[:, 2]))
