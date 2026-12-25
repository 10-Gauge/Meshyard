"""Building blocks for the printed surface: evenly spaced samples of the source
triangles, exact distances to them, and a mesh that is only as dense as its shape needs:
cut finer where there is detail, reduced where it is flat.
"""
from __future__ import annotations

import math

import numpy as np

from . import parallel

# Points handled at a time, to keep memory flat on big ships.
CHUNK = 500_000
# Cells yielded at a time. What the decals draw is gathered chunk by chunk, so another size
# gives slightly different panel lines.
CELL_CHUNK = 2_000_000
# How far, in spacings, a spot of a triangle can be from its samples: in a pointed corner
# only the row below is near.
FARTHEST = 1.12
# Print files round to about this (mm).
FILE_STEP = 1e-4


# --- the source triangles -------------------------------------------------------

def surface_samples(tri: np.ndarray, spacing: float, chunk: int = CHUNK, use=None):
    """Yield (points, triangle index) covering every triangle of tri (n, 3, 3), with no
    spot farther than FARTHEST * spacing from a point (most are within 0.7).

    Each triangle is filled with rows parallel to its longest side, so long thin panels
    get as few points as their size allows. A triangle's points all come in one chunk.
    With `use`, yields use(points, triangle index) instead, worked out on several cores."""
    tri = np.asarray(tri, np.float64)
    if not len(tri):
        return
    side = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2)
    first = np.argmax(side, axis=1)
    base = side[np.arange(len(tri)), first]
    turned = tri[np.arange(len(tri))[:, None], (first[:, None] + np.arange(3)) % 3]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    height = area2 / np.maximum(base, 1e-12)
    rows = np.maximum(np.ceil(height / spacing), 1).astype(np.int64)
    # points in each triangle, about, to cut the work into even chunks
    guess = (rows + 1) * (base / spacing / 2 + 2)
    cuts = np.searchsorted(np.cumsum(guess), np.arange(chunk, guess.sum() + chunk, chunk))
    ends = np.unique(np.minimum(cuts + 1, len(tri))).tolist()

    def some(part):
        start, end = part
        t, r = turned[start:end], rows[start:end]
        which = np.repeat(np.arange(len(t)), r + 1)
        step = np.arange(len(which)) - np.repeat(np.cumsum(r + 1) - (r + 1), r + 1)
        f = (step / r[which])[:, None]
        a = t[which, 0] + f * (t[which, 2] - t[which, 0])
        b = t[which, 1] + f * (t[which, 2] - t[which, 1])
        gaps = np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(np.int64)
        row = np.repeat(np.arange(len(which)), gaps + 1)
        at = np.arange(len(row)) - np.repeat(np.cumsum(gaps + 1) - (gaps + 1), gaps + 1)
        g = (at / np.maximum(gaps[row], 1))[:, None]
        points, face = a[row] + g * (b[row] - a[row]), which[row] + start
        return (points, face) if use is None else use(points, face)
    yield from parallel.in_order(some, zip([0] + ends[:-1], ends))


def cut_out(tri: np.ndarray, takes, size: float) -> np.ndarray:
    """The triangles as far as takes(points) says they count: whole ones, and where that ends
    inside one, small pieces of it, half of `size` long."""
    tri = np.asarray(tri, np.float64)
    out = [tri[:0]]
    while len(tri):
        inside, every = np.zeros(len(tri)), np.zeros(len(tri))
        for p, f in surface_samples(tri, size):
            inside += np.bincount(f, takes(p), len(tri))
            every += np.bincount(f, minlength=len(tri))
        small = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2).max(axis=1) <= size / 2
        out.append(tri[(inside == every) | (small & (2 * inside > every))])
        a, b, c = tri[(inside > 0) & (inside < every) & ~small].transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return np.concatenate(out)


def surface_cells(corners: np.ndarray, across: np.ndarray, along: np.ndarray, chunk: int = CELL_CHUNK):
    """Yield (values, triangle index, area) for the middle of every cell of a fine grid on
    each triangle: rows parallel to its longest side, about `across` apart, with cells about
    `along` long (mm, per triangle). corners is (n, 3, k): the place of each corner, then
    anything else that should be blended between them. The areas add up to the triangle's."""
    side = np.linalg.norm(corners[:, [1, 2, 0], :3] - corners[..., :3], axis=2)
    first = np.argmax(side, axis=1)
    base = side[np.arange(len(side)), first]
    turned = corners[np.arange(len(side))[:, None], (first[:, None] + np.arange(3)) % 3]
    e1, e2 = turned[:, 1, :3] - turned[:, 0, :3], turned[:, 2, :3] - turned[:, 0, :3]
    height = np.linalg.norm(np.cross(e1, e2), axis=1) / np.maximum(base, 1e-12)
    rows = np.maximum(np.ceil(height / across), 1).astype(np.int64)
    guess = rows * (base / along / 2 + 1)
    cuts = np.searchsorted(np.cumsum(guess), np.arange(chunk, guess.sum() + chunk, chunk))
    start = 0
    for end in np.unique(np.minimum(cuts + 1, len(side))):
        if end <= start:
            continue
        which = np.repeat(np.arange(start, end), rows[start:end])
        k = np.arange(len(which)) - np.repeat(np.cumsum(rows[start:end]) - rows[start:end], rows[start:end])
        f = (k + 0.5) / rows[which]
        cells = np.maximum(np.ceil(base[which] * (1 - f) / along[which]), 1).astype(np.int64)
        area = base[which] * (1 - f) * height[which] / rows[which] / cells
        row = np.repeat(np.arange(len(which)), cells)
        g = (np.arange(len(row)) - np.repeat(np.cumsum(cells) - cells, cells) + 0.5) / cells[row]
        t, f = which[row], f[row]
        yield (turned[t, 0] * ((1 - f) * (1 - g))[:, None] + turned[t, 1] * ((1 - f) * g)[:, None]
               + turned[t, 2] * f[:, None]), t, area[row]
        start = int(end)


def closest_on_triangles(p: np.ndarray, tri: np.ndarray):
    """The closest point of triangle tri[i] to p[i], as barycentric coordinates (n, 3)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    d00, d01, d11, d20, d21 = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ap, ab), dot(ap, ac)
    den = d00 * d11 - d01 * d01
    ok = den > 1e-18
    safe = np.where(ok, den, 1.0)
    v = (d11 * d20 - d01 * d21) / safe
    w = (d00 * d21 - d01 * d20) / safe
    out = np.stack([1 - v - w, v, w], axis=1)
    off = np.nonzero(~ok | (out.min(axis=1) < 0))[0]
    if len(off):
        # beside the triangle (or a sliver): the closest point of its three sides
        best = np.full(len(off), np.inf)
        res = np.zeros((len(off), 3))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            s, e = tri[off, i], tri[off, j]
            d = e - s
            t = np.clip(dot(p[off] - s, d) / np.maximum(dot(d, d), 1e-18), 0, 1)
            dist = np.linalg.norm(p[off] - s - t[:, None] * d, axis=1)
            closer = dist < best
            best = np.where(closer, dist, best)
            bary = np.zeros((len(off), 3))
            bary[:, i], bary[:, j] = 1 - t, t
            res[closer] = bary[closer]
        out[off] = res
    return out


class SurfaceDistance:
    """Distance to a set of triangles: the nearest samples find the triangles, and the
    distance is then measured to the triangles themselves, so flat panels come out flat.
    Game hulls are made of layers a hair apart, so a few samples are tried: with one, the
    layers traded places from point to point and left the panel rippled."""

    def __init__(self, tri: np.ndarray, points: np.ndarray, face: np.ndarray, spacing: float, near: int = 4):
        from scipy.spatial import cKDTree
        self.tri = np.asarray(tri, np.float64)
        self.points, self.face, self.spacing, self.near = points, face, float(spacing), near
        self.tree = cKDTree(points, balanced_tree=False, compact_nodes=False)

    @classmethod
    def around(cls, tri: np.ndarray, spots: np.ndarray, reach: float, spacing: float, near: int = 4):
        """The triangles as far as `reach` from any of the spots, or None if there are none."""
        from scipy.spatial import cKDTree
        tree = cKDTree(spots, balanced_tree=False, compact_nodes=False)
        # whole triangles first: most of a ship is deep inside
        lo, hi = spots.min(axis=0) - reach, spots.max(axis=0) + reach
        some = np.nonzero(((tri.max(axis=1) >= lo) & (tri.min(axis=1) <= hi)).all(axis=1))[0]
        mid = tri[some].mean(axis=1)
        size = np.linalg.norm(tri[some] - mid[:, None], axis=2).max(axis=1)
        small = size < reach
        d, _ = tree.query(mid[small], distance_upper_bound=2 * reach, workers=parallel.workers(mid))
        away = np.zeros(len(some), bool)
        away[np.nonzero(small)[0][d > reach + size[small]]] = True
        some = some[~away]

        def close(p, f):
            ok = np.isfinite(tree.query(p, distance_upper_bound=reach)[0])
            return p[ok], some[f[ok]]
        points, faces = zip(*surface_samples(tri[some], spacing, use=close)) if len(some) else ((), ())
        if not points or not sum(map(len, points)):
            return None
        return cls(tri, np.concatenate(points), np.concatenate(faces), spacing, near)

    def query(self, x: np.ndarray, cap: float, near: int | None = None):
        """(distance, triangle) per point; farther than cap gives (cap, -1). With more
        `near` samples to go by it is right in tighter spots."""
        dist = np.full(len(x), cap, np.float32)
        face = np.full(len(x), -1, np.int64)

        def some(s):
            p = np.asarray(x[s], np.float64)
            far, i = self.tree.query(p, k=near or self.near, distance_upper_bound=cap + FARTHEST * self.spacing)
            far, i = far.reshape(len(p), -1), i.reshape(len(p), -1)
            best, mine = dist[s], face[s]
            for col in range(i.shape[1]):
                # only triangles that can beat the best so far
                at = np.nonzero((i[:, col] < len(self.points)) & (far[:, col] - FARTHEST * self.spacing < best))[0]
                f = self.face[i[at, col]]
                if col:     # a triangle already measured needs no second look
                    fresh = f != mine[at]
                    at, f = at[fresh], f[fresh]
                if not len(at):
                    continue
                t = self.tri[f]
                spot = np.einsum("ij,ijk->ik", closest_on_triangles(p[at], t), t)
                exact = np.linalg.norm(p[at] - spot, axis=1)
                closer = exact < best[at]
                best[at[closer]] = exact[closer]
                mine[at[closer]] = f[closer]
        parallel.by_rows(some, len(x), 50_000)
        return dist, face


# --- the printed mesh -----------------------------------------------------------

def vertex_normals(v: np.ndarray, f: np.ndarray, rounds: int = 0) -> np.ndarray:
    """Outward normal per vertex; each round evens them out with their neighbors'."""
    t = v[f]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(v)) for k in range(3)], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    for _ in range(rounds):
        ring = n[f].sum(axis=1)
        n = np.stack([np.bincount(f.ravel(), np.repeat(ring[:, k], 3), len(v)) for k in range(3)], axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    return n


def split_edges(v: np.ndarray, f: np.ndarray, size: float, wanted: np.ndarray | None = None):
    """Cut every edge longer than size in half; with `wanted` (one bool per triangle) only
    the edges of those triangles. The triangle on the other side is cut along, so the mesh
    stays closed. Returns (v, f, triangle each one came from, vertex pairs the new
    vertices lie between, how many triangles were left alone: those come first), or None
    when nothing was cut."""
    nv = len(v)
    if wanted is None:
        sel = np.arange(len(f))
    else:       # the wanted triangles and their neighbors
        used = np.zeros(nv, bool)
        used[f[wanted].ravel()] = True
        sel = np.nonzero(used[f].sum(axis=1) >= 2)[0]
    sub = f[sel]
    if not len(sub):
        return None
    a, b = sub.ravel(), np.roll(sub, -1, axis=1).ravel()
    long = np.linalg.norm(v[a] - v[b], axis=1) > size
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    asked = long if wanted is None else long & np.repeat(wanted[sel], 3)
    cut = np.unique(key[asked])
    if not len(cut):
        return None
    pairs = np.stack([cut // nv, cut % nv], axis=1)
    v = np.vstack([v, v[pairs].mean(axis=1)])
    at = np.searchsorted(cut, key)
    at[at == len(cut)] = 0
    mid = np.where(cut[at] == key, nv + at, -1).reshape(-1, 3)
    kind = (mid >= 0) @ np.array([1, 2, 4])
    rest = np.ones(len(f), bool)
    rest[sel[kind > 0]] = False
    faces, parent = [f[rest]], [np.nonzero(rest)[0]]

    def add(rows, *tris):
        for t in tris:
            faces.append(np.stack(t, axis=1))
            parent.append(sel[rows])
    for code, turn in ((1, 0), (2, 1), (4, 2)):         # one side cut
        k = np.nonzero(kind == code)[0]
        x, y, z = np.roll(sub[k], -turn, axis=1).T
        m = mid[k, turn]
        add(k, (x, m, z), (m, y, z))
    for code, turn in ((3, 0), (6, 1), (5, 2)):         # two sides cut: corner y, then a quad
        k = np.nonzero(kind == code)[0]
        x, y, z = np.roll(sub[k], -turn, axis=1).T
        m, n, _ = np.roll(mid[k], -turn, axis=1).T
        add(k, (m, y, n))
        one = np.linalg.norm(v[x] - v[n], axis=1) <= np.linalg.norm(v[m] - v[z], axis=1)
        add(k[one], (x[one], m[one], n[one]), (x[one], n[one], z[one]))
        add(k[~one], (x[~one], m[~one], z[~one]), (m[~one], n[~one], z[~one]))
    k = np.nonzero(kind == 7)[0]
    (x, y, z), (m, n, o) = sub[k].T, mid[k].T
    add(k, (x, m, o), (m, y, n), (o, n, z), (m, n, o))
    return v, np.concatenate(faces), np.concatenate(parent), pairs, len(faces[0])


def is_closed(f: np.ndarray) -> bool:
    """Every edge has exactly two triangles, running opposite ways."""
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    n = int(f.max()) + 1 if len(f) else 1
    there, back = np.sort(a.astype(np.int64) * n + b), np.sort(b.astype(np.int64) * n + a)
    return len(f) > 0 and bool((there == back).all()) and bool((there[1:] != there[:-1]).all())


def reduce(v: np.ndarray, f: np.ndarray, tol: float, labels: np.ndarray | None = None, rounds: int = 3):
    """Drop the triangles a surface can do without: flat panels keep a few big ones, edges
    and curves keep theirs. The surface moves by less than about tol (mm). With labels (a
    paint color per triangle) the borders between colors stay exactly where they are.
    Returns (v, f, labels), closed if the mesh was."""
    closed = is_closed(f)
    # The error adds up over all the triangles that went into one, so the finer a mesh
    # starts, the sooner a round stops. The next one counts afresh.
    for _ in range(rounds):
        before = len(f)
        a, b, c = _welded(*_reduce(v, f, tol, labels))
        b, c = _without_pockets(b, c)
        if closed and not is_closed(b):
            a, b, c = _parted(a, b, c)
            if not is_closed(b):
                break
        used, idx = np.unique(b, return_inverse=True)
        v, f, labels = a[used], idx.reshape(-1, 3), c
        if len(f) > 0.92 * before:
            break
    return v, f, labels


def _welded(v: np.ndarray, f: np.ndarray, labels: np.ndarray | None):
    """Points closer together than a print file can tell apart become one when it is read,
    and can leave edges with four triangles. So they are made one here, where that can
    still be put right."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    a, b = cKDTree(v).query_pairs(2 * FILE_STEP, output_type="ndarray").T
    if not len(a):
        return v, f, labels
    _, to = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(v),) * 2), directed=False)
    f = to[f].astype(np.int64)
    keep = (f != np.roll(f, 1, axis=1)).all(axis=1)
    return v[np.unique(to, return_index=True)[1]], f[keep], None if labels is None else labels[keep]


def _without_pockets(f: np.ndarray, labels: np.ndarray | None):
    """A pocket squeezed flat leaves triangles back to back: take those out."""
    order = np.sort(f, axis=1)
    n = int(order.max()) + 1 if len(order) else 1
    _, same = parallel.unique(order[:, 0].astype(np.int64) * n + order[:, 1])
    _, same = parallel.unique(same * n + order[:, 2])
    times = np.bincount(same)
    if not (times > 1).any():
        return f, labels
    # +1 or -1: which way around each one goes
    turn = np.where((f == order).all(axis=1) | (np.roll(f, 1, axis=1) == order).all(axis=1)
                    | (np.roll(f, 2, axis=1) == order).all(axis=1), 1, -1)
    net = np.bincount(same, turn, len(times)).astype(np.int64)
    keep = times[same] == 1
    many = np.nonzero(~keep & (turn == np.sign(net)[same]))[0]
    # of a stack, as many stay as face one way more often than the other
    place = np.argsort(same[many], kind="stable")
    group = same[many][place]
    first = np.r_[True, group[1:] != group[:-1]] if len(group) else np.zeros(0, bool)
    nth = np.arange(len(group)) - np.maximum.accumulate(np.where(first, np.arange(len(group)), 0))
    keep[many[place[nth < np.abs(net)[group]]]] = True
    return f[keep], None if labels is None else labels[keep]


def _parted(v: np.ndarray, f: np.ndarray, labels: np.ndarray | None, gap: float = 0.001, rounds: int = 8):
    """Where a thin web was squeezed to nothing, four triangles share one edge. Slicers
    call that broken, so each of the two walls that meet there gets its own point in the
    middle of the edge, a hair inside its own material."""
    for _ in range(rounds):
        a, b = f.ravel().astype(np.int64), np.roll(f, -1, axis=1).ravel().astype(np.int64)
        key = np.minimum(a, b) * len(v) + np.maximum(a, b)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        start = np.nonzero(np.r_[True, ks[1:] != ks[:-1]])[0]
        size = np.diff(np.r_[start, len(ks)])
        busy, points, cuts = set(), [], []
        for s, n in zip(start[size > 2].tolist(), size[size > 2].tolist()):
            sides = order[s:s + n]
            faces = (sides // 3).tolist()
            if busy.intersection(faces):
                continue            # next round
            p, q = divmod(int(ks[s]), len(v))
            axis = v[q] - v[p]
            axis /= max(np.linalg.norm(axis), 1e-12)
            u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
            u /= np.linalg.norm(u)
            w = np.cross(axis, u)
            third = v[f.ravel()[(sides // 3) * 3 + (sides % 3 + 2) % 3]] - v[p]
            angle = np.arctan2(third @ w, third @ u)
            along = a[sides] == p
            # material lies behind each side: a wedge goes from a side that runs back
            # around to the next one that runs along
            ahead, back = np.nonzero(along)[0], np.nonzero(~along)[0]
            if len(ahead) != len(back):
                return v, f, labels
            ahead = ahead[np.argsort(angle[ahead])]
            back = back[np.argsort(angle[back])]
            shift = int(np.searchsorted(angle[ahead], angle[back[0]], side="right"))
            ahead = np.roll(ahead, -shift)
            for i, j in zip(back, ahead):
                turn = (angle[j] - angle[i]) % (2 * np.pi)
                middle = angle[i] + turn / 2
                points.append((v[p] + v[q]) / 2 + gap * (np.cos(middle) * u + np.sin(middle) * w))
                cuts += [(sides[i], len(v) + len(points) - 1), (sides[j], len(v) + len(points) - 1)]
            busy.update(faces)
        if not cuts:
            break
        side, m = np.array(cuts, np.int64).T
        t, k = side // 3, side % 3
        x, y, z = f[t, k], f[t, (k + 1) % 3], f[t, (k + 2) % 3]
        rest = np.ones(len(f), bool)
        rest[t] = False
        v = np.vstack([v, points])
        f = np.concatenate([f[rest], np.stack([x, m, z], axis=1), np.stack([m, y, z], axis=1)])
        labels = None if labels is None else np.concatenate([labels[rest], labels[t], labels[t]])
    return v, f, labels


def _reduce(v, f, tol, labels):
    import fast_simplification as fs
    # The library gives up on edges whose error passes 1e-9 * (round + 3) ** agg; it runs
    # 100 rounds, so this has it end at tol squared.
    agg = math.log(tol * tol / 1e-9) / math.log(102)
    if labels is None:
        v, f = fs.simplify(np.asarray(v, np.float64), f.astype(np.int32), target_count=4, agg=agg)[:2]
        return np.asarray(v, np.float64), np.asarray(f, np.int64), None
    # Each color on its own with its border held, then sewn back together there.
    verts, faces, colors, held = [], [], [], []
    count = 0
    share = np.zeros(len(v), np.int64)      # colors that meet at a vertex
    for c in np.unique(labels):
        used, idx = np.unique(f[labels == c], return_inverse=True)
        share[used] += 1
    for c in np.unique(labels):
        used, idx = np.unique(f[labels == c], return_inverse=True)
        a, b = fs.simplify(np.asarray(v[used], np.float64), idx.reshape(-1, 3).astype(np.int32),
                           target_count=4, agg=agg, preserve_border=True)[:2]
        a, b = np.asarray(a, np.float64), np.asarray(b, np.int64)
        verts.append(a)
        faces.append(b + count)
        colors.append(np.full(len(b), c, labels.dtype))
        held.append(used[share[used] > 1])
        count += len(a)
    verts, faces = np.vstack(verts), np.concatenate(faces)
    seam = np.unique(np.concatenate(held)) if held else np.zeros(0, np.int64)
    if len(seam):
        # vertices on a border kept their exact place: give each place one vertex
        place = np.ascontiguousarray(np.vstack([v[seam].astype(np.float64), verts])).view("V24").ravel()
        _, first, same = np.unique(place, return_index=True, return_inverse=True)
        on = first[same] < len(seam)
        to = np.arange(len(verts))
        mine = on[len(seam):]
        _, lead, back = np.unique(same[len(seam):][mine], return_index=True, return_inverse=True)
        to[mine] = np.nonzero(mine)[0][lead][back]
        used, idx = np.unique(to[faces], return_inverse=True)
        verts, faces = verts[used], idx.reshape(-1, 3)
    return verts, faces, np.concatenate(colors)


def settle(x: np.ndarray, n: np.ndarray, source: SurfaceDistance, skin: float, most: np.ndarray,
           rounds: int = 9, close: float = 0.002) -> np.ndarray:
    """How far (mm) points x of a padded surface can go in, against their normals n, until
    they are skin mm away from the model. Never farther than `most`."""
    depth = np.zeros(len(x))
    go = np.nonzero(most > 0)[0]
    cap = 2 * float(most.max(initial=0)) + skin
    for k in range(rounds):
        if not len(go):
            break
        # nothing lies nearer than the distance, so going that far is safe
        far, face = source.query(x[go] - n[go] * depth[go, None], cap)
        free = far.astype(np.float64) - skin
        depth[go] += free if k == 0 else np.maximum(free, 0)
        # flat ground: the same triangle is as close as it should be, and nothing is closer
        left = np.nonzero((np.abs(free) > close) & (depth[go] < most[go]))[0]
        over = np.nonzero(face[left] >= 0)[0]
        i, t = go[left[over]], source.tri[face[left[over]]]
        p = x[i] - n[i] * depth[i, None]
        at = np.einsum("ij,ijk->ik", closest_on_triangles(p, t), t)
        there = np.zeros(len(left), bool)
        there[over] = np.linalg.norm(p - at, axis=1) < skin + close
        go = go[left[~there]]
    return np.minimum(depth, most)


def _around(f: np.ndarray, some: np.ndarray, count: int) -> np.ndarray:
    """Those triangles and the ones that share a corner with them."""
    touched = np.zeros(count, bool)
    touched[f[some].ravel()] = True
    return np.nonzero(touched[f].any(axis=1))[0]


def _bend(y: np.ndarray, f: np.ndarray, size: float) -> np.ndarray:
    """How far (mm) each triangle cuts the corner of the curve it is part of, going by how
    much the surface turns at its edges; 0 for those no longer than size."""
    t = y[f]
    side = np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    key = np.minimum(a, b).astype(np.int64) * len(y) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    pair = key[order[1:]] == key[order[:-1]]
    one, two = order[1:][pair] // 3, order[:-1][pair] // 3
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", n[one], n[two]), -1, 1))
    longest = side.max(axis=1)
    off = turn * np.maximum(longest[one], longest[two]) / 8     # the sagitta of an arc
    out = np.zeros(len(f))
    np.maximum.at(out, one, off)
    np.maximum.at(out, two, off)
    return np.where(longest > size, out, 0)


def displace(v: np.ndarray, f: np.ndarray, data: np.ndarray, move, size: float, tol: float,
             rounds: int = 4, calm: int = 2, most: int = 8_000_000):
    """Move a closed surface along its normals by move(points, normals, data) in mm, data
    being a row of numbers per vertex. Where it moved and bends more than its triangles can
    follow (to within tol), they are cut in half up to `rounds` times, down to edges of
    about size, and up to about `most` triangles. Returns (v, f, triangle each one came from)."""
    n = vertex_normals(v, f, calm)
    h = np.asarray(move(v, n, data), np.float64)
    parent, look = np.arange(len(f)), np.arange(len(f))
    for _ in range(rounds):
        if len(f) >= most:
            break
        g = f[look]
        off = _bend(v + n * h[:, None], g, size) * (np.abs(h) > 0.1 * tol)[g].any(axis=1)
        room = (most - len(f)) // 3         # a cut triangle makes up to three more
        if (off > tol).sum() > room:
            tol = float(np.partition(off, len(off) - room)[len(off) - room])
        wanted = np.zeros(len(f), bool)
        wanted[look[off > tol]] = True
        cut = split_edges(v, f, size, wanted)
        if cut is None:
            break
        old = len(v)
        v, f, p, pairs, kept = cut
        parent = parent[p]
        m, extra = n[pairs].sum(axis=1), data[pairs].mean(axis=1)
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-18)
        n, data = np.vstack([n, m]), np.vstack([data, extra])
        h = np.concatenate([h, move(v[old:], m, extra)])
        look = _around(f, np.arange(kept, len(f)), len(v))
    return v + n * _untangled(v, f, n, h)[:, None], f, parent


def _untangled(v: np.ndarray, f: np.ndarray, n: np.ndarray, h: np.ndarray, rounds: int = 12) -> np.ndarray:
    """Ease the moves where the surface would fold over itself, in tight corners."""
    t = v[f]
    was = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    look = np.arange(len(f))
    for _ in range(rounds):
        t = (v + n * h[:, None])[f[look]]
        now = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        over = look[np.einsum("ij,ij->i", was[look], now) < 0]
        if not len(over):
            break
        look = _around(f, over, len(v))
        ring = f[look]
        total = np.bincount(ring.ravel(), np.repeat(h[ring].sum(axis=1), 3), len(v))
        count = np.bincount(ring.ravel(), minlength=len(v)) * 3.0
        touched = np.zeros(len(v), bool)
        touched[f[over].ravel()] = True
        h = np.where(touched, total / np.maximum(count, 1), h)
        look = _around(f, look, len(v))
    return h
