"""Crisp paint lines for painted 3MF prints.

A painted 3MF gives every triangle one color, so a paint line that only follows triangle
edges comes out as a zigzag (the Stingray's red wings and cockpit outline printed with
sawtooth edges). Here the triangles along each line are made small and colored from the
source, the colors are blurred a little over the surface so ragged edges and slivers
go, the spot where the two colors balance is found on every edge that crosses a line,
those spots are eased into a smooth curve, and the triangles are cut there. The mesh stays closed: every cut
is shared by both triangles on an edge.
"""
from __future__ import annotations

import numpy as np
import trimesh

from . import parallel

# Triangles along a paint line are split until their edges are no longer than this (mm).
LINE_EDGE_MM = 0.25
# Triangles in a camo are first split until their edges are no longer than this (mm): the
# few big triangles of a flat panel would straddle whole patches of it.
PATTERN_EDGE_MM = 0.6
# At most this many rounds of splitting (each halves the edges along the line).
MAX_ROUNDS = 7
# Rounds of averaging the surface normals used to look colors up.
NORMAL_ROUNDS = 6
# Most neighbors counted in each vote.
VOTE_K = 64
# Each paint line is smoothed like a string over at least this length (mm), or the
# smallest paint detail when that is bigger.
LINE_MM = 0.5
# Each vertex on a line takes the color covering most of a disc at least this big
# around it (radius, mm): teeth and notches narrower than about that go.
VOTE_MM = 0.4
# After blurring, a vertex takes another color only if its own color's share fell below this.
OUTVOTED = 0.3
# Steps of halving used to find where the color changes along an edge.
SEARCH_STEPS = 7
# Paint lines are smoothed over about this distance (mm): ragged edges straighten, and
# slivers and dots thinner than about a nozzle line go.
SMOOTH_MM = 0.35
# Color islands smaller than this (mm^2) take the color around them: overlapping hull
# layers poke through as dots too small to print cleanly.
MIN_ISLAND_MM2 = 0.8
# A stripe or rib narrower than a print can hold is kept or left out as a whole. It is kept
# when it is at least this wide (mm, and as a share of the smallest paint detail) and this
# many times longer than it is wide, and then printed this wide (nozzle widths). A color has
# to go around in a loop on each layer: with two widths of room it breaks off here and there.
MIN_LINE_MM = 0.15
MIN_LINE_SHARE = 0.2
LINE_LENGTHS = 4.0
PRINT_WIDTHS = 2.5
# Two stripes with their middles closer together than this share of that width can't both have
# it: the larger one stays.
CROWDED = 0.8
# Anything else narrower than the smallest paint detail goes, the narrowest first (shares of it).
NARROW = 0.4, 0.6, 0.8, 0.95
# A stripe's width is the middle one of the widths at up to this many spots along it. (From 96
# of them the frame of the Apollo's roof window counted as a stripe or not by which came first.)
WIDTH_SPOTS = 2000
# The wider spots (three quarters of the way up) may be this many times the thinner ones.
UNEVEN = 3.0
# Stripes of one color this close in length and in width are copies of one part (a bomb's
# four fins, a ship's two engines) and are all treated alike.
ALIKE_LENGTH = 1.08
ALIKE_WIDTH = 1.5
# A patch painted differently on the left and on the right of a ship is made alike when the
# model has the same colors there on both sides, on at least this much of the patch.
SAME_BOTH_SIDES = 0.8
# Rounds of following thin stripes across triangles whose corners all miss them.
FOLLOW_ROUNDS = 12
# Rounds of easing the paint lines, and how strongly each spot keeps where it was found.
EASE_ROUNDS = 30
KEEP_FOUND = 0.12
# PrusaSlicer and Bambu Studio change color at a corner of a layer's outline, and move the
# change up to 0.2 mm to get to one: the edges of a straight paint line came out ragged, layer
# by layer. A ridge this high along the line, sloping down over this much on each side (mm),
# gives every layer a corner right there. It is too small to see or feel, but the outline has
# to turn by more than 30 degrees on it, or the slicer takes it out.
RIDGE_MM = 0.015
RIDGE_FOOT_MM = 0.03


def _unique_edges(faces: np.ndarray):
    """(edges as sorted vertex pairs, each face's three edge numbers). A face's edge 0
    runs from its vertex 0 to 1, edge 1 from 1 to 2, edge 2 from 2 to 0."""
    a, b = faces.astype(np.int64).ravel(), faces[:, [1, 2, 0]].astype(np.int64).ravel()
    n = int(a.max()) + 1 if len(a) else 1
    keys, inv = parallel.unique(np.minimum(a, b) * n + np.maximum(a, b))     # 1D keys sort much faster
    return np.c_[keys // n, keys % n], inv.reshape(-1, 3)


def _split(faces: np.ndarray, fe: np.ndarray, new_vertex: np.ndarray):
    """Split every face along its edges that have a new vertex (new_vertex[edge] >= 0).
    Returns (faces, parent face of each). Winding is kept."""
    cut = new_vertex[fe] >= 0
    n = cut.sum(axis=1)
    out, parent = [faces[n == 0]], [np.nonzero(n == 0)[0]]

    def turned(idx, r):
        # rotate each face so that its edge r becomes edge 0
        rows = np.arange(len(idx))[:, None]
        order = (np.arange(3)[None, :] + r[:, None]) % 3
        return faces[idx][rows, order], fe[idx][rows, order]

    one = np.nonzero(n == 1)[0]
    if len(one):
        v, e = turned(one, np.argmax(cut[one], axis=1))
        m = new_vertex[e[:, 0]]
        out += [np.c_[v[:, 0], m, v[:, 2]], np.c_[m, v[:, 1], v[:, 2]]]
        parent += [one, one]
    two = np.nonzero(n == 2)[0]
    if len(two):
        # the uncut edge becomes edge 1, so vertex 0 sits between the two cuts
        v, e = turned(two, (np.argmin(cut[two], axis=1) - 1) % 3)
        p, q = new_vertex[e[:, 0]], new_vertex[e[:, 2]]
        out += [np.c_[v[:, 0], p, q], np.c_[p, v[:, 1], v[:, 2]], np.c_[p, v[:, 2], q]]
        parent += [two, two, two]
    three = np.nonzero(n == 3)[0]
    if len(three):
        v, e = faces[three], fe[three]
        a, b, c = new_vertex[e[:, 0]], new_vertex[e[:, 1]], new_vertex[e[:, 2]]
        out += [np.c_[v[:, 0], a, c], np.c_[a, v[:, 1], b], np.c_[c, b, v[:, 2]], np.c_[a, b, c]]
        parent += [three] * 4
    return np.vstack(out), np.concatenate(parent)


def _vertex_neighbors(edges: np.ndarray, n: int):
    import scipy.sparse as sp
    data = np.ones(len(edges) * 2)
    return sp.csr_matrix((data, (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n))


def _clear_specks(edges: np.ndarray, labels: np.ndarray, k: int, passes: int = 3) -> np.ndarray:
    """A vertex whose color hardly any neighbor shares takes the color most of them have
    (stray dots and one-vertex strands go; real lines stay)."""
    lab = labels.copy()
    for _ in range(passes):
        # only where a neighbor has another color
        near = np.zeros(len(lab), bool)
        near[edges[lab[edges[:, 0]] != lab[edges[:, 1]]]] = True
        some = np.flatnonzero(near)
        if not len(some):
            break
        nth = np.cumsum(near) - 1
        (i, j), (p, q) = edges[near[edges[:, 0]]].T, edges[near[edges[:, 1]]].T
        votes = np.bincount(np.append(nth[i] * k + lab[j], nth[q] * k + lab[p]), minlength=len(some) * k).reshape(-1, k)
        own = votes[np.arange(len(some)), lab[some]]
        best = np.argmax(votes, axis=1)
        flip = (own <= 1) & (votes.max(axis=1) >= 3) & (best != lab[some])
        if not flip.any():
            break
        lab[some[flip]] = best[flip]
    return lab


def _drop_islands(mesh: trimesh.Trimesh, labels: np.ndarray, min_area: float, passes: int = 3) -> np.ndarray:
    """Patches of one color smaller than min_area take the color they share the most
    edges with."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    adj = np.asarray(mesh.face_adjacency)
    if not len(adj) or min_area <= 0:
        return labels
    lab = labels.copy()
    area = np.asarray(mesh.area_faces)
    n = len(lab)
    for _ in range(passes):
        same = lab[adj[:, 0]] == lab[adj[:, 1]]
        a = adj[same]
        g = sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
        _, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp, weights=area)
        small = comp_area[comp] < min_area
        if not small.any():
            break
        # vote over the edges leaving each small patch
        cross = adj[~same]
        k = int(lab.max()) + 1
        votes = np.zeros((comp.max() + 1, k))
        for x, y in ((0, 1), (1, 0)):
            src = cross[:, x]
            keep = small[src]
            np.add.at(votes, (comp[src[keep]], lab[cross[keep, y]]), 1)
        has = votes.sum(axis=1) > 0
        new = np.argmax(votes, axis=1)
        flip = small & has[comp]
        if not flip.any():
            break
        lab[flip] = new[comp[flip]]
    return lab


def _next_on_stripes(V, F, N, edges, fe, length, lab, color_at, probed):
    """Where the paint lines go on unseen: spots of another color inside edges that have
    the same color at both ends, next to the lines found so far. A stripe thinner than the
    triangles slips between their corners. `probed` lists the edges already looked at.
    Returns (edges to split, how far along each, the edges looked at)."""
    a, b = edges[:, 0], edges[:, 1]
    cross = lab[a] != lab[b]
    on_line = np.zeros(len(V), bool)
    on_line[edges[cross].ravel()] = True
    near = np.zeros(len(edges), bool)
    near[fe[on_line[F].any(axis=1)].ravel()] = True
    key = (a << 32) | b
    rows = np.nonzero(near & ~cross & (length > MIN_LINE_MM))[0]
    rows = rows[~np.isin(key[rows], probed)]
    probed = np.concatenate([probed, key[rows]])
    if not len(rows):
        return rows, np.zeros(0), probed
    parts = np.clip(np.ceil(length[rows] / MIN_LINE_MM), 2, 8).astype(int)
    who = np.repeat(np.arange(len(rows)), parts - 1)
    step = np.arange(len(who)) - np.repeat(np.cumsum(parts - 1) - (parts - 1), parts - 1) + 1
    at = step / parts[who]
    i, j = a[rows[who]], b[rows[who]]
    other = color_at(V[i] * (1 - at[:, None]) + V[j] * at[:, None],
                     _unit(N[i] * (1 - at[:, None]) + N[j] * at[:, None])) != lab[i]
    hit, first = np.unique(who[other], return_index=True)
    return rows[hit], at[other][first], probed


def _color_changes(V, N, edges, lab, color_at, steps: int = SEARCH_STEPS):
    """Where along each edge between two colors the source's color changes: (those edges,
    how far along each, 0 to 1)."""
    crossing = np.nonzero(lab[edges[:, 0]] != lab[edges[:, 1]])[0]
    a, b = edges[crossing, 0], edges[crossing, 1]
    lo, hi = np.zeros(len(crossing)), np.ones(len(crossing))
    for _ in range(steps):
        t = (lo + hi) / 2
        same = color_at(V[a] + t[:, None] * (V[b] - V[a]), _unit(N[a] + t[:, None] * (N[b] - N[a]))) == lab[a]
        lo, hi = np.where(same, t, lo), np.where(same, hi, t)
    return crossing, (lo + hi) / 2


def _extent(V, thin, piece, count):
    """The size of each piece, corner to corner (0 for pieces with no thin vertices)."""
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    idx = np.nonzero(thin)[0]
    np.minimum.at(lo, piece[idx], V[idx])
    np.maximum.at(hi, piece[idx], V[idx])
    out = np.zeros(count)
    some = np.isfinite(lo[:, 0])
    out[some] = np.linalg.norm(hi[some] - lo[some], axis=1)
    return out


def _measure_across(P, N, lab, limit, color_at, ways: int = 8, step: float = 0.1):
    """The width of a stripe at each point P in it, measured across it the shortest way
    (inf where it is wider than `limit`), and the middle there."""
    side = _unit(np.cross(N, np.where(np.abs(N[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    up = np.cross(N, side)
    m = len(P)
    turn = np.arange(2 * ways) * np.pi / ways          # each way, then its opposite
    way = np.cos(turn)[:, None, None] * side + np.sin(turn)[:, None, None] * up
    way = way.reshape(-1, 3)
    who = np.tile(np.arange(m), 2 * ways)
    inside, end = np.zeros(len(who)), np.full(len(who), np.inf)

    def same(rays, far):
        return color_at(P[who[rays]] + far[:, None] * way[rays], N[who[rays]]) == lab[who[rays]]

    going = np.arange(len(who))
    while len(going):
        there = same(going, inside[going] + step)
        end[going[~there]] = inside[going[~there]] + step
        going = going[there]
        inside[going] += step
        going = going[inside[going] < limit]
    done = np.nonzero(np.isfinite(end))[0]
    for _ in range(3):
        half = (inside[done] + end[done]) / 2
        there = same(done, half)
        inside[done], end[done] = np.where(there, half, inside[done]), np.where(there, end[done], half)
    end = ((inside + end) / 2).reshape(2, ways, m)
    best = np.argmin(end.sum(axis=0), axis=0)
    ahead, back = end[0, best, np.arange(m)], end[1, best, np.arange(m)]
    width = ahead + back
    shift = np.where(np.isfinite(width), ahead, 0.0) - np.where(np.isfinite(width), back, 0.0)
    return np.where(width <= limit, width, np.inf), P + shift[:, None] / 2 * way[best * m + np.arange(m)]


def _spread(P, piece, cell: float):
    """One point per `cell` of space in each piece."""
    key = np.c_[piece, np.floor(P / cell)].astype(np.int64)
    return np.sort(np.unique(key, axis=0, return_index=True)[1])


def _look_alikes(color, length, width):
    """Groups (index arrays) of stripes with the same color and about the same length and
    width as the first of the group."""
    left = np.argsort(-length, kind="stable")
    while len(left):
        i = left[0]
        same = (color[left] == color[i]) & (length[left] * ALIKE_LENGTH >= length[i]) & \
            (np.maximum(width[left], width[i]) <= ALIKE_WIDTH * np.minimum(width[left], width[i]))
        yield left[same]
        left = left[~same]


def _too_narrow(V, N, lab, B, NB, colors, reach: float, slack: float = LINE_EDGE_MM):
    """The vertices of a color where a disc of the radius `reach` doesn't fit into it. B: spots
    on the lines between colors, NB: the normals there, colors: the two that meet. slack: how
    far the next vertex may be from the middle of the disc."""
    from scipy.spatial import cKDTree
    n, tree = len(V), cKDTree(B)
    # how far each vertex is from the edge of its own color, on its own side of the part
    dist = np.full(n, np.inf)

    def measure(s):
        some = np.flatnonzero(np.isfinite(tree.query(V[s], distance_upper_bound=2 * reach)[0])) + s.start
        k = min(24, len(B))
        d, i = (x.reshape(-1, k) for x in tree.query(V[some], k=k, distance_upper_bound=2 * reach))
        ok = i < len(B)
        i = np.where(ok, i, 0)
        ok &= (np.einsum("ij,ikj->ik", N[some], NB[i]) > 0.5) & (colors[i] == lab[some, None, None]).any(axis=2)
        dist[some] = np.where(ok, d, np.inf).min(axis=1)
    parallel.by_rows(measure, n)
    thin = np.zeros(n, bool)
    for c in np.unique(lab):
        mine = np.nonzero(lab == c)[0]
        core = mine[dist[mine] >= reach]
        if not len(core):
            thin[mine] = True
            continue
        mine = mine[dist[mine] < reach]
        if not len(mine):
            continue
        core = core[parallel.close_by(V[core], V[mine], reach + slack)]
        if not len(core):
            thin[mine] = True
            continue
        far, _ = cKDTree(V[core]).query(V[mine], distance_upper_bound=reach + slack, workers=-1)
        thin[mine] = ~np.isfinite(far)
    return thin


def _wide_enough(V, N, edges, lab, kept, width: float, slack: float = LINE_EDGE_MM):
    """Colors without the parts that are narrower than `width`: points of wedges, slivers
    between two lines, necks. Those take the nearest color that is wide enough, the
    narrowest first: what they leave free may be enough for the next. Kept stripes stay.
    slack: see _too_narrow."""
    from scipy.spatial import cKDTree
    lab = lab.copy()
    for share in NARROW:
        a, b = edges[lab[edges[:, 0]] != lab[edges[:, 1]]].T
        if not len(a):
            break
        thin = _too_narrow(V, N, lab, (V[a] + V[b]) / 2, _unit(N[a] + N[b]), np.stack([lab[a], lab[b]], axis=1), share * width / 2, slack)
        thin &= ~kept
        rest = np.nonzero(~thin)[0]
        thin = np.nonzero(thin)[0]
        if not len(thin) or not len(rest):
            break
        near = np.minimum(cKDTree(V[rest]).query(V[thin], k=min(6, len(rest)), workers=-1)[1].reshape(len(thin), -1), len(rest) - 1)
        # of the nearest few, one on the same side of a thin part
        same = np.einsum("ij,ikj->ik", N[thin], N[rest[near]]) > 0.3
        lab[thin] = lab[rest[near[np.arange(len(thin)), same.argmax(axis=1)]]]
    return lab


def _crowded(center, piece, shade, area, close: float):
    """Which stripes have another one of a different color closer than `close` beside a third
    of them. The largest goes first, and what it crowds out doesn't count for the others.
    center: spots along the middle of the stripes, piece: which one each belongs to."""
    from scipy.spatial import cKDTree
    gone, stays = np.zeros((2, len(shade)), bool)
    i, j = cKDTree(center).query_pairs(close, output_type="ndarray").T
    i, j = np.append(i, j), np.append(j, i)
    ok = shade[piece[i]] != shade[piece[j]]
    i, j = i[ok], j[ok]
    order = np.argsort(piece[i], kind="stable")
    i, j = i[order], j[order]
    size = np.bincount(piece, minlength=len(shade))
    first = np.searchsorted(piece[i], np.arange(len(shade) + 1))
    for p in sorted(np.unique(piece), key=lambda p: -area[p]):
        some = slice(first[p], first[p + 1])
        gone[p] = 3 * len(np.unique(i[some][stays[piece[j[some]]]])) > size[p]
        stays[p] = not gone[p]
    return gone


def _whole_lines(V, N, edges, lab, color_at, detail_mm: float, line_mm: float):
    """Decide each thin stripe (a rib, a pinstripe) once, as a whole.

    The blur and the vote below take spots one at a time. A stripe about as narrow as they
    reach survived in some places and not in others: the ribs on one side of the Colossus
    bomb's fins came out as a different few notches and streaks on every fin. Here a long
    stripe wide enough to matter is widened to what a nozzle can print (line_mm), and a
    thinner one takes the color beside it from end to end. Short patches are left to the vote.
    Returns (color of each vertex, which vertices belong to a kept stripe, how far each
    vertex is from the middle of the nearest one)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(V)
    kept, off = np.zeros(n, bool), np.full(n, np.inf)
    reach = max(line_mm, detail_mm) / 2
    crossing, t = _color_changes(V, N, edges, lab, color_at)
    if not len(crossing):
        return lab, kept, off
    a, b = edges[crossing, 0], edges[crossing, 1]
    B, NB = V[a] + t[:, None] * (V[b] - V[a]), _unit(N[a] + N[b])
    thin = _too_narrow(V, N, lab, B, NB, np.stack([lab[a], lab[b]], axis=1), reach)
    e = edges[thin[edges[:, 0]] & thin[edges[:, 1]] & (lab[edges[:, 0]] == lab[edges[:, 1]])]
    count, piece = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)),
                                        directed=False)
    idx = np.nonzero(thin)[0]
    length = _extent(V, thin, piece, count)
    # measure the long pieces across, here and there along each; a bit too short is fine, for
    # another like it may be long enough
    mid = idx[length[piece[idx]] >= LINE_LENGTHS * line_mm / ALIKE_LENGTH]
    mid = mid[_spread(V[mid], piece[mid], LINE_EDGE_MM)]
    some = np.random.default_rng(3).permutation(mid)
    some = some[np.argsort(piece[some], kind="stable")]
    nth = np.arange(len(some)) - np.searchsorted(piece[some], piece[some])
    some = some[nth < WIDTH_SPOTS]
    wide, _ = _measure_across(V[some], N[some], lab[some], 2 * reach, color_at)
    order = np.lexsort((wide, piece[some]))
    first = np.searchsorted(piece[some][order], np.arange(count))
    size = np.bincount(piece[some], minlength=count)
    has = np.nonzero(size)[0]
    # a stripe is about as wide all along; ragged slivers (one hull layer peeking out from
    # under another) aren't stripes and are left to the vote
    thinner, width, wider = (np.full(count, np.inf) for _ in range(3))
    for share, q in ((0.25, thinner), (0.5, width), (0.75, wider)):
        q[has] = wide[order[first[has] + (size[has] * share).astype(int)]]
    stripe = np.isfinite(width) & (wider <= thinner * UNEVEN) & \
        (length >= LINE_LENGTHS * np.maximum(width, line_mm))
    keep = stripe & (width >= max(MIN_LINE_MM, MIN_LINE_SHARE * detail_mm))
    shade = np.zeros(count, np.int64)
    shade[piece[idx]] = lab[idx]
    long = has[np.isfinite(width[has])]
    for same in _look_alikes(shade[long], length[long], width[long]):
        same = long[same]
        stripe[same] = stripe[same].mean() >= 0.5
        keep[same] = stripe[same] & (keep[same].mean() >= 0.5)
    out = lab.copy()
    drop = np.nonzero(thin & (stripe & ~keep)[piece])[0]
    rest = np.nonzero(~(thin & stripe[piece]))[0]
    if len(drop) and len(rest):
        _, q = cKDTree(V[rest]).query(V[drop], workers=-1)
        out[drop] = lab[rest[q]]
    mid = mid[keep[piece[mid]]]
    if len(mid):
        wide, center = _measure_across(V[mid], N[mid], lab[mid], 2 * reach, color_at)
        ok = np.isfinite(wide)
        mid, center, wide = mid[ok], center[ok], wide[ok]
    if len(mid):
        # at its ends the shortest way across a stripe cuts a corner off
        d, i = cKDTree(center).query(center, k=min(64, len(center)), distance_upper_bound=line_mm, workers=-1)
        d, i = d.reshape(len(center), -1), i.reshape(len(center), -1)
        near = np.isfinite(d) & (piece[mid[np.minimum(i, len(mid) - 1)]] == piece[mid][:, None])
        ok = wide >= 0.7 * np.where(near, wide[np.minimum(i, len(mid) - 1)], 0).max(axis=1)
        mid, center = mid[ok], center[ok]
        # stripes too close together to be widened run into one another
        gone = _crowded(center, piece[mid], shade, length * np.where(np.isfinite(width), width, 0), CROWDED * line_mm)
        if gone.any():
            keep &= ~gone
            drop, rest = np.nonzero(thin & gone[piece])[0], np.nonzero(~(thin & gone[piece]))[0]
            _, q = cKDTree(V[rest]).query(V[drop], workers=-1)
            out[drop] = out[rest[q]]
            # those left may be wide enough now that they are one
            on = out[a] != out[b]
            still = _too_narrow(V, N, out, B[on], NB[on], np.stack([out[a[on]], out[b[on]]], axis=1), reach) if on.any() else np.zeros(n, bool)
            wide_now = keep & ~(2 * np.bincount(piece[idx], still[idx], count) > np.bincount(piece[idx], minlength=count))
            keep &= ~wide_now
            # but not so wide that nothing after this may take them away: with what they took
            # over they stay as they are (the black line under the 300i's wings)
            joined = thin & wide_now[piece]
            joined[drop] = joined[rest[q]]
            kept |= joined
            ok = keep[piece[mid]]
            mid, center = mid[ok], center[ok]
    if len(mid):
        off, q = cKDTree(center).query(V, distance_upper_bound=2 * line_mm, workers=-1)
        hit = np.nonzero(off < line_mm / 2)[0]
        hit = hit[np.einsum("ij,ij->i", N[hit], N[mid[q[hit]]]) > 0.5]
        # where two stripes touch, each keeps its own ground
        hit = hit[~(thin & keep[piece])[hit] | (lab[hit] == lab[mid[q[hit]]])]
        out[hit] = lab[mid[q[hit]]]
        kept[hit] = True
        kept |= thin & keep[piece]
    return out, kept, off


def _alike_both_sides(V, N, edges, lab, source, middle):
    """Whose color each vertex takes to paint a ship alike left and right: its own, or that
    of the spot opposite.

    A stripe right at the limit was kept on one side and dropped on the other, for a hair's
    breadth of difference. Where the model has the same colors on both sides, both get the
    paint of the side that is closer to the model. source: the model's color at each vertex,
    middle: a spot on the plane between left and right, and the way across it."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    who = np.arange(len(V))
    spot, across = middle
    turned = V - 2 * ((V - spot) @ across)[:, None] * across
    changed = np.nonzero(lab != source)[0]
    if not len(changed):
        return who
    near = np.isfinite(cKDTree(V[changed]).query(turned, distance_upper_bound=LINE_EDGE_MM, workers=-1)[0])
    near[changed] = True
    some = np.nonzero(near)[0]
    dist, twin = cKDTree(V).query(turned[some], distance_upper_bound=LINE_EDGE_MM, workers=-1)
    some, twin = some[np.isfinite(dist)], twin[np.isfinite(dist)]
    facing = N[some] - 2 * (N[some] @ across)[:, None] * across
    ok = (np.einsum("ij,ij->i", facing, N[twin]) > 0.5) & (lab[some] != lab[twin])
    some, twin = some[ok], twin[ok]
    if not len(some):
        return who
    # a patch and the one opposite count as one
    on = np.zeros(len(V), bool)
    on[some] = True
    e = edges[on[edges].all(axis=1)]
    i, j = np.append(e[:, 0], some), np.append(e[:, 1], twin)
    _, patch = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(V), len(V))), directed=False)
    patch, count = patch[some], int(patch.max()) + 1
    size = np.bincount(patch, minlength=count)
    same = np.bincount(patch, source[some] == source[twin], count) >= SAME_BOTH_SIDES * size
    left = (V[some] - spot) @ across > 0
    fits = lab[some] == source[some]
    good = [np.bincount(patch[s], fits[s], count) / np.maximum(np.bincount(patch[s], minlength=count), 1) for s in (left, ~left)]
    take = same[patch] & np.where(left, good[0][patch] < good[1][patch], good[1][patch] <= good[0][patch])
    who[some[take]] = twin[take]
    return who


def _vk(radius):
    """Neighbors to fetch so the disc is covered at the print mesh's vertex spacing."""
    return int(min(400, max(VOTE_K, 40 * (radius / LINE_EDGE_MM) ** 2)))


def _disc_vote(V, F, N, edges, lab, k, radius, passes: int = 2):
    """Each vertex near a line takes the color covering most of the surface within
    radius of it (by area, counting only surface facing the same way, so the far side
    of a thin part doesn't vote)."""
    from scipy.spatial import cKDTree
    if radius <= 0:
        return lab
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 6
    va = np.zeros(len(V))
    for j in range(3):
        np.add.at(va, F[:, j], area)
    tree = cKDTree(V)
    lab = lab.copy()
    for _ in range(passes):
        mixed = lab[edges[:, 0]] != lab[edges[:, 1]]
        if not mixed.any():
            break
        seeds = np.unique(edges[mixed].ravel())
        # every vertex within the radius of a line
        _, ni = tree.query(V[seeds], k=_vk(radius), distance_upper_bound=radius, workers=-1)
        cand = np.unique(ni[ni < len(V)])
        votes = np.zeros((len(cand), k))
        for c0 in range(0, len(cand), 20_000):
            cc = cand[c0:c0 + 20_000]
            _, nb = tree.query(V[cc], k=_vk(radius), distance_upper_bound=radius, workers=-1)
            ok = nb < len(V)
            nbs = np.where(ok, nb, 0)
            w = va[nbs] * ok * (np.einsum("ij,ikj->ik", N[cc], N[nbs]) > 0.5)
            rows = np.repeat(np.arange(len(cc)), nb.shape[1]).reshape(nb.shape)
            np.add.at(votes[c0:c0 + 20_000], (rows.ravel(), lab[nbs].ravel()), w.ravel())
        total = votes.sum(axis=1)
        best = np.argmax(votes, axis=1)
        own = votes[np.arange(len(cand)), lab[cand]]
        flip = (best != lab[cand]) & (own < 0.35 * total)
        if not flip.any():
            break
        lab[cand[flip]] = best[flip]
    return lab


def _smooth_normals(F: np.ndarray, N: np.ndarray, rounds: int) -> np.ndarray:
    """Vertex normals averaged with their neighbors a few times. The remeshed surface
    steps like a staircase on gentle slopes and rounded rims, and its raw normals tip
    back and forth with each step, which flipped the color picked from one step to
    the next (toothed lines along the cockpit rims)."""
    if rounds <= 0:
        return N
    edges, _ = _unique_edges(F)
    nb = _vertex_neighbors(edges, len(N))
    deg = np.maximum(np.asarray(nb.sum(axis=1)).ravel(), 1.0)[:, None]
    for _ in range(rounds):
        N = _unit(N + (nb @ N) / deg)
    return N


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _blurred_colors(V, edges, lab, k, smooth_mm):
    """Each vertex's share of each color after blurring the colors over the surface by
    about smooth_mm (repeated averaging with the neighbors)."""
    import scipy.sparse as sp
    n = len(V)
    field = np.zeros((n, k), np.float32)
    field[np.arange(n), lab] = 1.0
    if smooth_mm <= 0 or not len(edges):
        return field
    length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
    mixed = lab[edges[:, 0]] != lab[edges[:, 1]]
    step = float(np.median(length[mixed])) if mixed.any() else float(np.median(length))
    # each half-strength averaging round spreads color by about half an edge squared
    rounds = int(np.clip(round(2 * (smooth_mm / max(step, 1e-6)) ** 2), 1, 60))
    nb = _vertex_neighbors(edges, n).astype(np.float32)
    deg = np.maximum(np.asarray(nb.sum(axis=1)).ravel(), 1.0)
    avg = sp.diags(1.0 / deg) @ nb
    for _ in range(rounds):
        field = 0.5 * field + 0.5 * (avg @ field)
    return field



def _crossing_links(fe, crossing, n_edges):
    """Pairs of crossing edges that share a triangle: neighbors along a paint line."""
    at = np.full(n_edges, -1, np.int64)
    at[crossing] = np.arange(len(crossing))
    links = at[fe]
    pairs = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        ok = (links[:, i] >= 0) & (links[:, j] >= 0)
        pairs.append(links[ok][:, [i, j]])
    return np.unique(np.sort(np.vstack(pairs), axis=1), axis=0)


def _straighten(V, N, edges, fe, lab, crossing, t, length, anchored=None):
    """Smooth each paint line as a curve, then move the colors to match it.

    The voxel surface wobbles around the source, so a line where one part tucks under
    another comes out wavy, and where the source itself has small facets along an edge
    (a canopy seal, say) it comes out sawtoothed. Here every line is smoothed like a
    piece of string over about `length`, each line on its own so a thin strip keeps its
    width, and the corners on the wrong side of the smoothed line change color. The cut
    then lands exactly on the smoothed line."""
    from scipy.spatial import cKDTree
    a, b = edges[crossing, 0], edges[crossing, 1]
    la, lb = lab[a], lab[b]
    lo, hi = np.minimum(la, lb), np.maximum(la, lb)
    d = V[b] - V[a]
    P = V[a] + t[:, None] * d
    # which way the higher color lies, across the line
    D = _unit(d) * np.where(la < lb, 1.0, -1.0)[:, None]
    Nl = _unit(N[a] + N[b])
    pairs = _crossing_links(fe, crossing, len(edges))
    if not len(pairs):
        return lab, crossing, t
    pairs = pairs[(lo[pairs[:, 0]] == lo[pairs[:, 1]]) & (hi[pairs[:, 0]] == hi[pairs[:, 1]])]
    nb = _vertex_neighbors(pairs, len(crossing))
    deg = np.asarray(nb.sum(axis=1)).ravel()
    free = deg == 2          # ends and junctions where three colors meet stay put
    # little rings (a dot of color) would shrink to nothing when smoothed; they keep
    # their line as found and steer no colors around them
    from scipy.sparse.csgraph import connected_components
    _, piece = connected_components(nb, directed=False)
    lo_c = np.full((piece.max() + 1, 3), np.inf)
    hi_c = np.full((piece.max() + 1, 3), -np.inf)
    np.minimum.at(lo_c, piece, P)
    np.maximum.at(hi_c, piece, P)
    small = (np.linalg.norm(hi_c - lo_c, axis=1) < 2 * length)[piece]
    free &= ~small
    # the cut points sit closer than the edge length where the lines were refined
    gap = float(np.median(np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1))) if len(pairs) else LINE_EDGE_MM
    rounds = int(min(2000, 2 * (length / max(gap, 0.02)) ** 2))
    reach = length / 2
    S, E = P.copy(), D.copy()
    if anchored is not None and anchored.any() and not anchored.all():
        # spots found exactly where the source's color changes hold; the rest (moved by
        # the vote, placed by guess) settle between them first
        loose = np.nonzero(~anchored & (deg > 0))[0]
        for _ in range(200):
            S[loose] = (nb @ S)[loose] / deg[loose, None]
    linked = np.nonzero(deg > 0)[0]
    for _ in range(8):
        E[linked] = E[linked] + (nb @ E)[linked]
    if free.any():
        f = np.nonzero(free)[0]
        # plain averaging spreads each spot over about `length` along its line; it
        # pulls a curve inward by about length^2 / (2 * radius), small at these sizes
        for _ in range(rounds):
            S[f] += 0.5 * ((nb @ S)[f] / 2 - S[f])
        move = S - P
        far = np.linalg.norm(move, axis=1)
        S = P + move * np.minimum(1.0, reach / np.maximum(far, 1e-12))[:, None]
    # across the smoothed line, in the surface, toward the higher color
    # the line's direction at each spot, from the spots within a few steps along it
    # (just the two neighbors can zigzag where the crossings double back)
    reachable = nb.copy()
    hop = nb
    for _ in range(3):
        hop = hop @ nb
        reachable = reachable + hop
    reachable = (reachable > 0).astype(np.float64)
    w = np.maximum(np.asarray(reachable.sum(axis=1)).ravel(), 1.0)
    mean = (reachable @ S) / w[:, None]
    cov = (reachable @ (S[:, :, None] * S[:, None, :]).reshape(len(S), 9)).reshape(-1, 3, 3) / w[:, None, None]
    cov -= mean[:, :, None] * mean[:, None, :]
    tangent = np.linalg.eigh(cov)[1][:, :, -1]
    across = np.cross(tangent, Nl)
    good = np.linalg.norm(across, axis=1) > 1e-9
    toward = _unit(E)            # the crossing edges' directions, smoothed along the line
    E = np.where(good[:, None], _unit(across), toward)
    # Which side is the higher color: each spot's crossing edge says so, clearly where
    # it runs across the line and barely where it runs along it. The clear ones speak
    # for their neighbors along the line.
    agree = np.einsum("ij,ij->i", E, D)
    F = E * agree[:, None]
    for _ in range(4 * int(np.ceil(length / max(gap, 0.02))) + 8):
        F = F + nb @ F
        F /= max(float(np.abs(F).max()), 1e-12)
    E *= np.where(np.einsum("ij,ij->i", E, F) < 0, -1.0, 1.0)[:, None]
    # the colors follow the smoothed line
    tree = cKDTree(S)
    near = np.unique(edges[crossing].ravel())
    grow = cKDTree(V).query_ball_point(S, reach + LINE_EDGE_MM, workers=-1)
    near = np.unique(np.concatenate([near] + [np.asarray(g, np.int64) for g in grow]))
    dist, q = tree.query(V[near], workers=-1)
    side = np.einsum("ij,ij->i", V[near] - S[q], E[q])
    mine = (lab[near] == lo[q]) | (lab[near] == hi[q])
    facing = np.einsum("ij,ij->i", N[near], Nl[q]) > 0.5
    ok = mine & facing & (dist < reach + LINE_EDGE_MM) & ~small[q]
    lab = lab.copy()
    lab[near[ok]] = np.where(side[ok] > 0, hi[q[ok]], lo[q[ok]])
    sv = np.full(len(V), np.nan)
    sv[near[ok]] = side[ok]
    # cut where each edge crosses the smoothed line, by how far each end lies from it
    old_t = np.full(len(edges), 0.5)
    old_t[crossing] = t
    ea, eb = edges[:, 0], edges[:, 1]
    for _ in range(4):
        crossing = np.nonzero(lab[ea] != lab[eb])[0]
        ends = np.unique(edges[crossing].ravel())
        de, qe = tree.query(V[ends], workers=-1)
        want = np.where(np.einsum("ij,ij->i", V[ends] - S[qe], E[qe]) > 0, hi[qe], lo[qe])
        # only close to the line: farther out, the side of the nearest spot's tangent
        # stops saying which side of a curving line a corner is on
        ends = ends[(de < max(length, 1.0) + 2 * LINE_EDGE_MM) & ~small[qe] & (np.isnan(sv[ends]) | (want != lab[ends]))]
        if not len(ends):
            break
        # ends of crossing edges the smoothing didn't reach (long edges, a stray corner
        # left the wrong color): measure them the same way and fix their color
        _, qe = tree.query(V[ends], workers=-1)
        sv[ends] = np.einsum("ij,ij->i", V[ends] - S[qe], E[qe])
        fix = ((lab[ends] == lo[qe]) | (lab[ends] == hi[qe])) & (np.einsum("ij,ij->i", N[ends], Nl[qe]) > 0.5)
        lab[ends[fix]] = np.where(sv[ends[fix]] > 0, hi[qe[fix]], lo[qe[fix]])
        sv[ends[~fix]] = np.nan
        if not fix.any():
            break
    # a lone corner the moves left on the wrong side goes with its neighbors
    cleared = _clear_specks(edges, lab, int(lab.max()) + 1)
    if (cleared != lab).any():
        sv[cleared != lab] = np.nan
        lab = cleared
        crossing = np.nonzero(lab[ea] != lab[eb])[0]
    sa, sb = sv[ea[crossing]], sv[eb[crossing]]
    split = sa * sb < 0          # NaN (an end the smoothing didn't reach) compares False
    t = np.where(split, sa / np.where(split, sa - sb, 1.0), old_t[crossing])
    return lab, crossing, t


def cut_paint_lines(mesh: trimesh.Trimesh, color_at, k: int, edge_mm: float = LINE_EDGE_MM,
                    detail_mm: float = 0.0, log=print, nozzle_mm: float = 0.4, middle=None):
    """Cut `mesh` along its paint lines. color_at(points, normals) gives the color
    (0..k-1) at each point. detail_mm: color patches narrower than about this, or
    smaller than its square, take the color around them. nozzle_mm: sets how wide a thin
    stripe is printed. middle: a spot on the plane between a ship's left and right, and the
    way across it. Returns (new mesh, color of each face)."""
    detail_mm = max(0.0, float(detail_mm or 0.0))
    stripe_mm = PRINT_WIDTHS * nozzle_mm
    smooth_mm = max(SMOOTH_MM, detail_mm / 2)
    vote_mm = max(VOTE_MM, detail_mm / 2)
    min_island = max(MIN_ISLAND_MM2, detail_mm ** 2)
    V = np.asarray(mesh.vertices, float).copy()
    F = np.asarray(mesh.faces, np.int64).copy()
    N = _smooth_normals(F, np.asarray(mesh.vertex_normals, float), NORMAL_ROUNDS)
    start = len(F)
    lab = color_at(V, N)
    face_lab = color_at(np.asarray(mesh.triangles_center), np.asarray(mesh.face_normals))

    # 1. Refine along the lines: split the long edges of every triangle the color changes
    # in (a corner, or its middle, differs) until they are short.
    follow, probed, spacing = 0, np.zeros(0, np.int64), 0.0
    for _ in range(MAX_ROUNDS + 2 * FOLLOW_ROUNDS):
        edges, fe = _unique_edges(F)
        fl = (lab if follow else _clear_specks(edges, lab, k))[F]
        mixed = (fl[:, 0] != fl[:, 1]) | (fl[:, 1] != fl[:, 2])
        if face_lab is not None:
            mixed |= face_lab != fl[:, 0]
            face_lab = None          # only the first round has middles to compare
        length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
        spacing = spacing or float(np.median(length))
        want = np.zeros(len(edges), bool)
        want[fe[mixed].ravel()] = True
        want &= length > edge_mm
        rows, at = np.nonzero(want)[0], 0.5
        if not len(rows):
            if follow == FOLLOW_ROUNDS:
                break
            follow += 1
            rows, at, probed = _next_on_stripes(V, F, N, edges, fe, length, lab, color_at, probed)
            if not len(rows):
                break
        e = edges[rows]
        at = np.broadcast_to(at, len(e))[:, None]
        mid, nm = V[e[:, 0]] * (1 - at) + V[e[:, 1]] * at, _unit(N[e[:, 0]] * (1 - at) + N[e[:, 1]] * at)
        new_vertex = np.full(len(edges), -1, np.int64)
        new_vertex[rows] = np.arange(len(V), len(V) + len(e))
        V, N = np.vstack([V, mid]), np.vstack([N, nm])
        lab = np.concatenate([lab, color_at(mid, nm)])
        F, _ = _split(F, fe, new_vertex)

    edges, fe = _unique_edges(F)
    source = lab
    lab, kept, off = _whole_lines(V, N, edges, lab, color_at, detail_mm, stripe_mm)
    lab = np.where(kept, lab, _clear_specks(edges, lab, k))
    whole = lab

    # 2. Blur each color's coverage over the surface by about smooth_mm and let the
    # strongest win. Ragged edges straighten, and slivers and dots narrower than about a
    # nozzle line (a lower hull layer peeking through) fade into the color around them.
    field = _blurred_colors(V, edges, lab, k, smooth_mm)
    # a vertex changes color only when the blur clearly outvotes its own (a sliver or
    # dot); along an ordinary line the shares hover near even and nothing moves
    raw = source
    own = field[np.arange(len(lab)), lab]
    lab = np.where((own < OUTVOTED) & ~kept, np.argmax(field, axis=1), lab)
    # then a vote over a disc around each vertex on a line: where two surfaces trade
    # places along a rounded rim, the line came out toothed; teeth and notches narrower
    # than the disc lose the vote, while a straight line splits it evenly
    voted = _disc_vote(V, F, N, edges, lab, k, vote_mm)
    voted = np.where(kept, whole, _clear_specks(edges, voted, k))
    voted = _wide_enough(V, N, edges, voted, kept, detail_mm, max(LINE_EDGE_MM, spacing))
    if middle is not None:
        who = _alike_both_sides(V, N, edges, voted, source, middle)
        voted, kept, off = voted[who], kept[who], off[who]
    moved = voted != lab
    lab = voted
    a, b = edges[:, 0], edges[:, 1]
    crossing = np.nonzero(lab[a] != lab[b])[0]
    if not len(crossing):
        return trimesh.Trimesh(V, F, process=False), lab[F[:, 0]]
    ca, cb = a[crossing], b[crossing]
    pa, pb, na, nb = V[ca], V[cb], N[ca], N[cb]
    la, lb = lab[ca], lab[cb]
    # where the blur moved a line (a sliver or notch went), the line runs where the two
    # colors balance after the blur...
    da = field[ca, la] - field[ca, lb]
    db = field[cb, la] - field[cb, lb]
    found = np.clip(da / np.maximum(da - db, 1e-12), 0.0, 1.0)
    found[moved[ca] | moved[cb]] = 0.5      # the easing below settles these
    # ...and where it didn't, exactly where the source's color changes along the edge
    exact = (raw[ca] == la) & (raw[cb] == lb)
    if exact.any():
        ea, eb, ena, enb = pa[exact], pb[exact], na[exact], nb[exact]
        lo, hi = np.zeros(len(ea)), np.ones(len(ea))
        for _ in range(SEARCH_STEPS):
            t = (lo + hi) / 2
            same = color_at(ea + t[:, None] * (eb - ea), _unit(ena + t[:, None] * (enb - ena))) == la[exact]
            lo, hi = np.where(same, t, lo), np.where(same, hi, t)
        found[exact] = (lo + hi) / 2
    # the sides of a widened stripe: half a printed line from its middle, or the source's
    # own edge where that is farther out
    for one, other, turn in ((ca, cb, False), (cb, ca, True)):
        side = np.nonzero(kept[one] & ~kept[other] & (off[one] < stripe_mm / 2) & np.isfinite(off[other]))[0]
        x, y = off[one[side]], off[other[side]]
        t = (stripe_mm / 2 - x) / np.maximum(y - x, 1e-9)
        t = np.clip(np.maximum(t, np.where(exact[side], 1 - found[side] if turn else found[side], 0)), 0, 1)
        found[side] = 1 - t if turn else t
        exact[side] = True

    # 3. Ease the lines: each spot moves toward the middle of its neighbors along the line
    # (staying on its edge) while keeping some pull toward where it was found, so the
    # sampling noise smooths out but the line stays where the paint is.
    pairs = _crossing_links(fe, crossing, len(edges))
    t = found.copy()
    if len(pairs):
        nb_ = _vertex_neighbors(pairs, len(crossing))
        deg = np.asarray(nb_.sum(axis=1)).ravel()
        d = pb - pa
        dd = np.maximum(np.einsum("ij,ij->i", d, d), 1e-18)
        has = deg > 0
        for _ in range(EASE_ROUNDS):
            p = pa + t[:, None] * d
            avg = (nb_ @ p)[has] / deg[has, None]
            onto = np.einsum("ij,ij->i", avg - pa[has], d[has]) / dd[has]
            t[has] = KEEP_FOUND * found[has] + (1 - KEEP_FOUND) * np.clip(onto, 0, 1)
    line_mm = max(LINE_MM, detail_mm)
    lab, crossing, t = _straighten(V, N, edges, fe, lab, crossing, t, line_mm, exact)
    a, b = edges[:, 0], edges[:, 1]
    ca, cb = a[crossing], b[crossing]
    pa, pb = V[ca], V[cb]
    t = np.clip(t, 0.03, 0.97)

    # 4. Cut every crossing edge there; each piece takes the color of the corner it holds.
    new_vertex = np.full(len(edges), -1, np.int64)
    new_vertex[crossing] = np.arange(len(V), len(V) + len(crossing))
    V = np.vstack([V, pa + t[:, None] * (pb - pa)])
    old = len(lab)
    F0 = F
    F, parent = _split(F, fe, new_vertex)
    corner = F < old
    first = F[np.arange(len(F)), np.argmax(corner, axis=1)]
    # the middle piece of a triangle where three colors meet holds no corner: it takes
    # the color of its parent's first corner
    first = np.where(corner.any(axis=1), first, F0[parent, 0])
    faces_lab = lab[first]
    out = trimesh.Trimesh(V, F, process=False)
    faces_lab = _drop_islands(out, faces_lab, min_island)
    log(f"  sharpened {len(crossing):,} paint line edges ({start:,} -> {len(F):,} triangles)")
    return out, faces_lab


def cut_pattern(mesh: trimesh.Trimesh, labels: np.ndarray, region: int, color_at, k: int,
                edge_mm: float = LINE_EDGE_MM, detail_mm: float = 0.0, log=print, min_island: float = MIN_ISLAND_MM2):
    """Cut the faces labeled `region` along the lines of the pattern they wear.
    color_at(points, normals) gives the pattern's color (0..k-1). The lines are cut where
    they are found, not smoothed: the source is a clean image, and a digital camo's square
    steps would melt into blobs. Returns (new mesh, color of each face)."""
    V = np.asarray(mesh.vertices, float).copy()
    F = np.asarray(mesh.faces, np.int64).copy()
    N = _smooth_normals(F, np.asarray(mesh.vertex_normals, float), NORMAL_ROUNDS)
    face_lab = np.asarray(labels).copy()
    start = len(F)
    lab = np.zeros(len(V), np.int64)         # only the region's vertices get a real one
    todo = np.unique(F[face_lab == region])
    if not len(todo):
        return mesh, face_lab
    lab[todo] = color_at(V[todo], N[todo])
    for _ in range(3 * MAX_ROUNDS):
        edges, fe = _unique_edges(F)
        mine = face_lab == region
        fl = lab[F]
        mixed = mine & ((fl[:, 0] != fl[:, 1]) | (fl[:, 1] != fl[:, 2]))
        limit = np.full(len(edges), np.inf)
        limit[fe[mine].ravel()] = max(PATTERN_EDGE_MM, edge_mm)
        limit[fe[mixed].ravel()] = edge_mm
        rows = np.nonzero(np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1) > limit)[0]
        if not len(rows):
            break
        e = edges[rows]
        mid, nm = (V[e[:, 0]] + V[e[:, 1]]) / 2, _unit(N[e[:, 0]] + N[e[:, 1]])
        new_vertex = np.full(len(edges), -1, np.int64)
        new_vertex[rows] = np.arange(len(V), len(V) + len(e))
        V, N = np.vstack([V, mid]), np.vstack([N, nm])
        lab = np.concatenate([lab, color_at(mid, nm)])
        F, parent = _split(F, fe, new_vertex)
        face_lab = face_lab[parent]

    edges, fe = _unique_edges(F)
    inside = np.zeros(len(edges), bool)
    inside[fe[face_lab == region].ravel()] = True
    crossing = np.nonzero(inside & (lab[edges[:, 0]] != lab[edges[:, 1]]))[0]
    a, b = edges[crossing, 0], edges[crossing, 1]
    lo, hi = np.zeros(len(crossing)), np.ones(len(crossing))
    for _ in range(SEARCH_STEPS):
        t = (lo + hi) / 2
        same = color_at(V[a] + t[:, None] * (V[b] - V[a]), _unit(N[a] + t[:, None] * (N[b] - N[a]))) == lab[a]
        lo, hi = np.where(same, t, lo), np.where(same, hi, t)
    t = np.clip((lo + hi) / 2, 0.03, 0.97)
    new_vertex = np.full(len(edges), -1, np.int64)
    new_vertex[crossing] = np.arange(len(V), len(V) + len(crossing))
    old, whole = len(V), F
    V = np.vstack([V, V[a] + t[:, None] * (V[b] - V[a])])
    F, parent = _split(F, fe, new_vertex)
    corner = F < old
    first = F[np.arange(len(F)), np.argmax(corner, axis=1)]
    first = np.where(corner.any(axis=1), first, whole[parent, 0])
    face_lab = np.where(face_lab[parent] == region, lab[first], face_lab[parent])
    out = trimesh.Trimesh(V, F, process=False)
    face_lab = _drop_islands(out, face_lab, max(min_island, float(detail_mm or 0.0) ** 2))
    log(f"  cut {len(crossing):,} pattern edges ({start:,} -> {len(F):,} triangles)")
    return out, face_lab


def _paint_edges(fe: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Which edges have a different color on each side."""
    one, out = np.zeros(count, labels.dtype), np.zeros(count, bool)
    one[fe] = labels[:, None]
    out[fe[one[fe] != labels[:, None]]] = True
    return out


def ridge_lines(v: np.ndarray, f: np.ndarray, labels: np.ndarray, high: float = RIDGE_MM, foot: float = RIDGE_FOOT_MM):
    """Raise a ridge along every paint line of a mesh (v, f), so that a slicer changes color
    right on the line. Returns (v, f, labels); a closed mesh stays closed."""
    from .finemesh import vertex_normals
    labels = np.asarray(labels).astype(np.int64)
    # an edge that runs from one line to another would lift the surface between them
    for last in (False, False, True):
        edges, fe = _unique_edges(f)
        line = _paint_edges(fe, labels, len(edges))
        on = np.zeros(len(v), bool)
        on[edges[line]] = True
        long = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
        both = np.flatnonzero(on[edges].all(axis=1) & ~line & (long > 3 * foot))
        if last or not len(both):
            break
        new = np.full(len(edges), -1, np.int64)
        new[both] = len(v) + np.arange(len(both))
        v = np.vstack([v, v[edges[both]].mean(axis=1)])
        f, parent = _split(f, fe, new)
        labels = labels[parent]
    if not line.any():
        return v, f, labels
    # a foot on every edge that leaves a line, as far along it as puts it `foot` from the line
    out = np.flatnonzero(on[edges].sum(axis=1) == 1)
    top = np.where(on[edges[out, 0]], edges[out, 0], edges[out, 1])
    way = v[edges[out].sum(axis=1) - top] - v[top]
    long = np.linalg.norm(way, axis=1)
    way /= np.maximum(long, 1e-12)[:, None]
    ends = np.vstack([edges[line], edges[line][:, ::-1]])
    ends = ends[np.argsort(ends[:, 0], kind="stable")]
    along = _unit(v[ends[:, 1]] - v[ends[:, 0]])
    first = np.searchsorted(ends[:, 0], np.arange(len(v) + 1))
    sharp = np.zeros(len(out))                      # cosine to the closest of the line's edges there
    for k in range(int(np.diff(first).max())):
        some = np.flatnonzero(first[top] + k < first[top + 1])
        sharp[some] = np.maximum(sharp[some], np.einsum("ij,ij->i", way[some], along[first[top[some]] + k]))
    far = np.minimum(foot / np.maximum(np.sqrt(1 - np.minimum(sharp, 1) ** 2), 0.25), long / 2)
    new = np.full(len(edges), -1, np.int64)
    new[out] = len(v) + np.arange(len(out))
    n, old = vertex_normals(v, f, 0), len(v)
    v = np.vstack([v, v[top] + way * far[:, None]])
    f, parent = _split(f, fe, new)
    v[:old][on] += high * n[on]
    return v, f, labels[parent]
