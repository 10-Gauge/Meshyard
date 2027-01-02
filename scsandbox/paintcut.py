"""Crisp paint lines for painted 3MF prints.

A painted 3MF gives every triangle one color, so a paint line that only follows triangle
edges comes out as a zigzag (the Stingray's red wings and cockpit outline printed with
sawtooth edges). Here the triangles along each line are made small and colored from the
source, lines too thin to print are widened or left out, what is still too narrow or too
small goes, the spot where the color changes is found on every edge that crosses a line,
those spots are smoothed into a curve, and the triangles are cut there. The mesh stays
closed: every cut is shared by both triangles on an edge.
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
# At least this many neighbors are looked at around a spot.
DISC_K = 64
# A line goes on across a gap between two bits of it when the source has its color at this share
# of the spots in between.
GAP_STEPS = 0.2, 0.35, 0.5, 0.65, 0.8
GAP_SHARE = 0.6
# Each paint line is smoothed like a string over at least this length (mm), or the
# smallest paint detail when that is bigger.
LINE_MM = 0.5
# Steps of halving used to find where the color changes along an edge.
SEARCH_STEPS = 7
# Left and right are compared by the colors around each spot, over about this distance (mm), or
# half the smallest paint detail when that is more.
AROUND_MM = 0.35
# Color islands smaller than this (mm^2) take the color around them: overlapping hull
# layers poke through as dots too small to print cleanly.
MIN_ISLAND_MM2 = 0.25
# A stripe or rib narrower than a print can hold is kept or left out as a whole. It is kept
# when it is at least this wide (mm, and as a share of the smallest paint detail) and this
# many times longer than it is wide, and then printed this wide (nozzle widths, and mm).
# That is for the Arachne wall generator, which prints a strip as one line of its own width.
# Sliced in Bambu Studio 2.9 (nozzles from 0.2 to 0.8 mm), one from a nozzle width up came out
# as wide as painted, without a gap on any layer. A thinner one is widened to a nozzle width
# or lost, and one up to 0.2 mm wide takes the color beside it, whatever the nozzle.
MIN_LINE_MM = 0.15
MIN_LINE_SHARE = 0.2
# A line that falls apart into bits may be a little thinner (this share of the limit) when this
# much of it is printed anyway: better all of it than dashes. It has to be even, its wider spots
# no more than this many times as wide as the thinner ones.
IN_PART, PART_THIN, EVEN = 0.2, 0.9, 1.5
# A short row of bits (less than this many printed widths long) that is more uneven than this is
# no line, and neither is one that is thinner than this share of the limit on the other side.
SHORT_ROW, ROW_EVEN, OTHER_SIDE = 20.0, 3.0, 0.8
# A line up to this many times as wide as a printed one is still taken as a whole where some of
# it is too narrow.
HARDLY_WIDER = 1.4
LINE_LENGTHS = 4.0
PRINT_WIDTHS = 1.25
PRINT_LEAST_MM = 0.25
# Two stripes with their middles closer together than this share of that width can't both have
# it: the larger one stays.
CROWDED = 0.8
# Anything else narrower than the smallest paint detail goes, the narrowest first (shares of it).
NARROW = 0.4, 0.6, 0.8, 0.95
# A stripe's width is the middle one of the widths all along it, averaged with this share of
# them on each side: a few spots more or less don't change much then.
WIDTH_SHARE = 0.15
# The wider spots (three quarters of the way up) may be this many times the thinner ones.
UNEVEN = 4.0
# An end of it that is too thin for that is left out when the rest is this many times as wide
# as it has to be.
RUNS_OUT = 1.5
# ...and it is too thin where more than this share of the spots around are. A stretch that is less
# than this many times as wide doesn't end that.
HAIRLINE = 0.75
STILL_THIN = 1.25
# A narrow part of a wider patch (a neck, the end of a slot) is printed as wide as a line when it
# is at least this share of that; what is thinner goes.
HALF = 0.5
# Stripes of one color are copies of one part (a bomb's four fins, a gun in two places) and
# are all treated alike when none of these is more than so many times larger on one of them:
# how far it reaches from its middle, its area, and its width at the thinner spots, at the
# middle one and at the wider ones.
ALIKE = 1.08, 1.25, 1.35, 1.35, 1.35
# A stripe that lies opposite another one on this much of its length is one with it.
MIRRORED = 0.5
# A strip of another color less than this many times as wide as a widened stripe needs all its
# ground: one beside it that took some would leave too little to be printed.
SPARE = 1.4
# A stripe goes when it hides more than this many times its own size of another color: patches
# that are too small for a print next to it, and wouldn't be without it.
HIDES = 1.1
# In the color of the ground around it a stripe leaves nothing to see of either: that one goes
# sooner.
HIDES_GROUND = 0.75
# Copies of a stripe go together, except for one that hides this many times more than allowed.
NO_COPY = 1.5
# A patch painted differently on the left and on the right of a ship is made alike when the
# model has the same colors there on both sides, on at least this much of the patch: around
# each spot no color has a share that differs by more than this.
SAME_BOTH_SIDES = 0.8
SAME_SHARES = 0.25
# As long as it covers no more than this share of a disc about as wide as a printed line, it is
# just a line that runs a little to one side, and stays.
SEEN = 0.4
# Where nothing is wide enough, the color that covers most of the ground gets it: the one that
# does after blurring the colors by about this much (share of the smallest paint detail).
BUSY = 0.7
# ...or this many times as much as the one that is there, when it is the color around it.
BUSY_GROUND = 3.0
# The corners of patches that those steps round off are given back this far (mm).
CORNER_MM = 0.3
# A small panel that takes a color from beside it gets one all over, unless the line around it
# would be more than this many times as long as the one through it. A line down the middle is
# fine where all of it is this close (mm) to the panel's edge.
THROUGH, NARROW_MM = 2.0, 0.6
# A paint line turns a corner where smoothing it moves it by more than the first of these (as a
# share of the length it is smoothed over); by the second it is a sharp one.
TURNS = 0.08, 0.2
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


def printed_line(nozzle_mm: float) -> float:
    """How wide the narrowest line of paint is made (mm)."""
    return max(PRINT_WIDTHS * nozzle_mm, PRINT_LEAST_MM)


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


def _drop_islands(adj, area, labels, min_area: float, P=None, N=None, middle=None, passes: int = 3) -> np.ndarray:
    """Patches of one color smaller than min_area take the color they share the most
    edges with. adj: the pairs of faces (or vertices) next to each other, area: how much of
    the surface each has. With middle (see _alike_both_sides) a patch and its mirror image go
    or stay together: P and N say where each face is and which way it points."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    if not len(adj) or min_area <= 0:
        return labels
    lab = labels.copy()
    n = len(lab)
    for _ in range(passes):
        same = lab[adj[:, 0]] == lab[adj[:, 1]]
        a = adj[same]
        g = sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
        _, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp, weights=area)
        some = np.nonzero(abs(comp_area[comp] / min_area - 1.25) < 0.75)[0]
        if middle is not None and len(some):
            # right at the limit one of two could stay alone: when one is large enough, both are
            own, piece = np.unique(comp[some], return_inverse=True)
            count, both = _with_mirror_images(P[some], N[some], lab[some], piece, len(own), middle)
            comp_area[own] = _largest(comp_area[own], both, count)[both]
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
    """Where the paint lines go on unseen: spots inside edges that have neither the color
    at the one end nor at the other, next to the lines found so far. A stripe thinner than the
    triangles slips between their corners, also where it runs between two other colors.
    `probed` lists the edges already looked at.
    Returns (edges to split, how far along each, the edges looked at)."""
    a, b = edges[:, 0], edges[:, 1]
    cross = lab[a] != lab[b]
    on_line = np.zeros(len(V), bool)
    on_line[edges[cross].ravel()] = True
    near = np.zeros(len(edges), bool)
    near[fe[on_line[F].any(axis=1)].ravel()] = True
    key = (a << 32) | b
    rows = np.nonzero(near & (length > MIN_LINE_MM))[0]
    rows = rows[~np.isin(key[rows], probed)]
    probed = np.concatenate([probed, key[rows]])
    if not len(rows):
        return rows, np.zeros(0), probed
    parts = np.clip(np.ceil(length[rows] / MIN_LINE_MM), 2, 8).astype(int)
    who = np.repeat(np.arange(len(rows)), parts - 1)
    step = np.arange(len(who)) - np.repeat(np.cumsum(parts - 1) - (parts - 1), parts - 1) + 1
    at = step / parts[who]
    i, j = a[rows[who]], b[rows[who]]
    there = color_at(V[i] * (1 - at[:, None]) + V[j] * at[:, None],
                     _unit(N[i] * (1 - at[:, None]) + N[j] * at[:, None]))
    other = (there != lab[i]) & (there != lab[j])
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


def _goes_on(V, N, lab, patch, color_at, far: float):
    """Pairs of vertices where a line goes on from one patch of it to the next. A line thinner
    than the triangles comes out as a row of beads, with no edge between them that stays on it.
    V, N, lab, patch: the vertices on thin parts, far: how long a gap may be (mm)."""
    from scipy.spatial import cKDTree
    k = min(DISC_K, len(V))
    if k < 2:
        return np.zeros((0, 2), np.int64)
    d, j = cKDTree(np.c_[V, 1e3 * lab]).query(np.c_[V, 1e3 * lab], k=k, distance_upper_bound=far, workers=-1)
    j = np.minimum(j, len(V) - 1)
    ok = np.isfinite(d) & (patch[j] != patch[:, None]) & (np.einsum("ij,ikj->ik", N, N[j]) > 0.5)
    i = np.nonzero(ok.any(axis=1))[0]
    j = j[i, ok[i].argmax(axis=1)]
    there = np.zeros(len(i))
    for t in GAP_STEPS:
        there += color_at(V[i] * (1 - t) + V[j] * t, _unit(N[i] * (1 - t) + N[j] * t)) == lab[i]
    on = there >= GAP_SHARE * len(GAP_STEPS)
    return np.stack([i[on], j[on]], axis=1)


def _is_one_line(thinner, usual, wider, share, size, other, least: float, line_mm: float):
    """Which rows of bits are printed as one line. thinner, usual, wider: how wide each is, see
    _usual_widths, share: how much of it is printed anyway, size: how long it is, other: how
    wide it is on the side of the ship where it is thinner, least: how wide a line has to be."""
    stays = (usual >= least) | ((usual >= PART_THIN * least) & (wider <= EVEN * thinner) & (share >= IN_PART))
    return stays & ((wider <= ROW_EVEN * thinner) | (size >= SHORT_ROW * line_mm)) & (other >= OTHER_SIDE * least)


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


def _reach_and_area(P, piece, count):
    """How far the spots P of each piece are from its middle, on average, and how many there
    are of them."""
    many = np.maximum(np.bincount(piece, minlength=count), 1)
    center = np.stack([np.bincount(piece, x, count) for x in P.T], axis=1) / many[:, None]
    far = np.bincount(piece, ((P - center[piece]) ** 2).sum(axis=1), count) / many
    return np.stack([np.sqrt(far), many], axis=1)


def _largest(x, piece, count):
    """The largest of the values x (or rows of them) in each piece."""
    out = np.zeros((count, *x.shape[1:]))
    np.maximum.at(out, piece, x)
    return out


def _usual_widths(wide, piece, count, most: float):
    """How wide each piece is at its thinner spots, at its middle ones and at its wider ones.
    wide: the width at spots all along the pieces, piece: which one each spot is on, most:
    what counts for the spots that are wider than could be measured."""
    wide = np.minimum(wide, most)
    ordered = np.append(wide[np.lexsort((wide, piece))], 0)
    size = np.bincount(piece, minlength=count)
    has = np.nonzero(size)[0]
    first = (np.cumsum(size) - size)[has]
    out = np.full((count, 3), most)
    for i, share in enumerate((0.25, 0.5, 0.75)):
        lo = first + np.floor(size[has] * (share - WIDTH_SHARE)).astype(np.int64)
        hi = first + np.ceil(size[has] * (share + WIDTH_SHARE)).astype(np.int64)
        out[has, i] = np.add.reduceat(ordered, np.stack([lo, hi], axis=1).ravel())[::2] / (hi - lo)
    return out


def _hairline_ends(V, N, edges, lab, thin, patch, alike, mid, wide, least: float, short: float, middle=None):
    """The vertices where a stripe runs out into a hairline: one end of it, thinner than `least`
    for more than `short` mm. thin, patch: the vertices on stripes and which one each is on,
    alike: a number it shares with its mirror image, mid: vertices all over the stripes to look
    at, wide: the width there, middle: as for _whole_lines."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    out = np.zeros(len(V), bool)
    if not (wide < least).any():
        return out
    some = np.nonzero(thin & np.isin(patch, np.unique(patch[mid])))[0]
    number = np.full(len(V), -1)
    number[some] = np.arange(len(some))
    # a stripe and its mirror image lie on top of each other here, and the others far apart
    side, at = np.zeros(len(V)), V
    if middle is not None:
        spot, across = middle
        side = np.minimum((V - spot) @ across, 0)
        at = V - 2 * np.outer(side, across)
    at = np.c_[at, 1e3 * alike]
    # it is one there when hardly a spot near it is wider: on a ledge the width comes out too small
    # here and there
    d, i = cKDTree(at[mid]).query(at[some], k=min(16, len(mid)), workers=-1)
    d, i = d.reshape(len(some), -1), i.reshape(len(some), -1)
    near = d <= np.maximum(d[:, :1], short / 3)
    hair, still = ((near & (wide[i] < w)).sum(axis=1) > HAIRLINE * near.sum(axis=1) for w in (least, STILL_THIN * least))
    a, b = edges[lab[edges[:, 0]] == lab[edges[:, 1]]].T
    e = np.stack([number[a], number[b]], axis=1)
    e = e[(e >= 0).all(axis=1)]
    # the line goes on past a gap that is closed once it is widened: from each patch to the next
    # where they are closest
    tree, k = cKDTree(np.c_[V[some], 1e3 * lab[some]]), min(DISC_K, len(some))

    def next_patch(rows):
        d, j = (x.reshape(-1, k) for x in tree.query(tree.data[rows], k=k, distance_upper_bound=short, workers=-1))
        j = np.minimum(j, len(some) - 1)
        ok = np.isfinite(d) & (patch[some[j]] != patch[some[rows]][:, None]) & \
            (np.einsum("ij,ikj->ik", N[some[rows]], N[some[j]]) > 0.5)
        return np.where(ok.any(axis=1), j[np.arange(len(rows)), ok.argmax(axis=1)], -1)
    i = np.nonzero(hair)[0]
    j = next_patch(i)
    i, j = i[j >= 0], j[j >= 0]
    back = next_patch(j) == i
    e = np.vstack([e, np.stack([i[back], j[back]], axis=1)])
    twins = np.zeros((0, 2), np.int64)
    if middle is not None:          # what is in one piece on the left may be broken on the right
        left = (side[some] < 0) * 1e3
        far, twin = cKDTree(np.c_[at[some], left]).query(np.c_[at[some], 1e3 - left], workers=-1, distance_upper_bound=1.5 * LINE_EDGE_MM)
        found = np.nonzero(np.isfinite(far))[0]
        twins = np.stack([found, twin[found]], axis=1)
    link = np.vstack([e, twins])

    def parts():
        l = link[hair[link[:, 0]] == hair[link[:, 1]]]
        count, part = connected_components(sp.coo_matrix((np.ones(len(l)), l.T), shape=(len(some),) * 2), directed=False)
        return part, _extent(at[some, :3], np.ones(len(some), bool), part, count)
    part, size = parts()
    # a wider spot here and there doesn't end a hairline, and neither does one that is hardly wider
    hair |= (size[part] < short) | (np.bincount(part, ~still, len(size)) == 0)[part]
    part, size = parts()
    # an end hangs on the rest of its stripe at one spot. What is held at both of its ends is
    # part of a line, or of a frame
    held = np.zeros(len(some), bool)
    held[e[hair[e[:, 0]] != hair[e[:, 1]]]] = True
    for x, y in ((a, b), (b, a)):
        held[number[x[(number[x] >= 0) & ~thin[y]]]] = True         # (here it opens into a wider patch)
    held &= hair
    apart = _extent(at[some, :3], held, part, len(size))
    # a line that is thin all along is printed or left out as a whole
    rest = ~hair[number[mid]]
    usual = _usual_widths(wide[rest], alike[mid][rest], int(alike.max()) + 1, np.inf)[:, 1]
    any_rest = np.bincount(alike[mid][rest], minlength=len(usual)) > 0
    slim = (np.bincount(part, usual[alike[some]] < RUNS_OUT * least, len(size)) > 0) | \
        (np.bincount(part, any_rest[alike[some]], len(size)) == 0)
    ends = (np.bincount(part, held, len(size)) > 0) & (apart < size / 2) & (size >= short) & ~slim
    out[some] = hair & ends[part]
    return out


def _spread(P, piece, cell: float):
    """One point per `cell` of space in each piece, piece by piece and in order along it.
    It is the same one however the points are numbered."""
    key = np.c_[piece, np.floor(P / cell)].astype(np.int64)
    order = np.lexsort(np.c_[key, P].T[::-1])
    return order[np.append(True, (np.diff(key[order], axis=0) != 0).any(axis=1))[:len(P)]]


def _look_alikes(color, sizes, most):
    """Groups (index arrays) of stripes with the same color and about the same sizes as the
    first of the group. sizes: a row for each stripe, most: how many times larger each of
    them may be on one than on the other."""
    left = np.argsort(-sizes[:, 0], kind="stable")
    while len(left):
        i = left[0]
        near = np.maximum(sizes[left], sizes[i]) <= most * np.minimum(sizes[left], sizes[i])
        same = (color[left] == color[i]) & near.all(axis=1)
        yield left[same]
        left = left[~same]


def _with_mirror_images(P, N, color, piece, count, middle):
    """New numbers for the pieces 0 to count - 1: a stripe and its mirror image on the other
    side of a ship count as one, so both are measured together and get the same answer.
    P: spots all over the pieces, piece: which one each is in, middle: see _alike_both_sides."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    spot, across = middle
    turned = P - 2 * ((P - spot) @ across)[:, None] * across
    dist, twin = cKDTree(P).query(turned, distance_upper_bound=1.5 * LINE_EDGE_MM, workers=-1)
    some = np.nonzero(np.isfinite(dist))[0]
    twin = twin[some]
    facing = N[some] - 2 * (N[some] @ across)[:, None] * across
    ok = (color[some] == color[twin]) & (np.einsum("ij,ij->i", facing, N[twin]) > 0.5)
    # how much of each piece lies opposite each other one
    pair = sp.coo_matrix((np.ones(ok.sum()), (piece[some[ok]], piece[twin[ok]])), shape=(count, count)).tocsr()
    size = np.bincount(piece, minlength=count)
    pair.data *= pair.data >= MIRRORED * np.repeat(size, np.diff(pair.indptr))
    pair.eliminate_zeros()
    return connected_components(pair, directed=False)


def _too_narrow(V, N, lab, B, NB, colors, reach: float, slack: float = LINE_EDGE_MM):
    """The vertices of a color where a disc of the radius `reach` doesn't fit into it. B: spots
    on the lines between colors, NB: the normals there, colors: the two that meet. slack: how
    far the next vertex may be from the middle of the disc."""
    return _no_disc_fits(V, lab, _to_the_edge(V, N, lab, B, NB, colors, reach), reach, slack)


def _to_the_edge(V, N, lab, B, NB, colors, reach: float):
    """How far each vertex is from the edge of its own color, on its own side of the part (inf
    from twice `reach` up). See _too_narrow."""
    from scipy.spatial import cKDTree
    n, tree = len(V), cKDTree(B)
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
    return dist


def _no_disc_fits(V, lab, dist, reach: float, slack: float = LINE_EDGE_MM):
    """See _too_narrow. dist: how far each vertex is from the edge of its color."""
    from scipy.spatial import cKDTree
    thin = np.zeros(len(V), bool)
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


def _necks(V, edges, lab, thin, reach: float):
    """The `thin` vertices on parts between two wider parts of their color, or in a ring: without
    them there would be a gap. reach: how far around a part to look at what it hangs on."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    out, shape = np.zeros(len(V), bool), (len(V),) * 2
    e = edges[lab[edges[:, 0]] == lab[edges[:, 1]]]
    end = e[thin[e[:, 0]] != thin[e[:, 1]]]
    if not len(end):
        return out
    inner = thin[e].all(axis=1)
    count, part = connected_components(sp.coo_matrix((np.ones(inner.sum()), e[inner].T), shape=shape), directed=False)
    end = np.where(thin[end[:, :1]], end, end[:, ::-1])         # (on the thin part, next to it)
    # the wider ground around each part: it is in two pieces there when the part is a neck
    near = np.nonzero(~thin & parallel.close_by(V, V[end[:, 1]], reach))[0]
    _, i = cKDTree(np.c_[V[end[:, 1]], 1e3 * lab[end[:, 1]]]).query(np.c_[V[near], 1e3 * lab[near]], workers=-1)
    around = np.full(len(V), -1)
    around[near] = part[end[i, 0]]
    e = e[(around[e[:, 0]] == around[e[:, 1]]) & (around[e[:, 0]] >= 0)]
    _, piece = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=shape), directed=False)
    on = np.unique(np.stack([part[end[:, 0]], piece[end[:, 1]]], axis=1), axis=0)
    return thin & (np.bincount(on[:, 0], minlength=count) > 1)[part]


def _wide_enough(V, N, edges, lab, kept, width: float, slack: float = LINE_EDGE_MM):
    """Colors without the parts that are narrower than `width`: points of wedges, slivers
    between two lines, necks. Those take the nearest color that is wide enough, the
    narrowest first: what they leave free may be enough for the next. Kept stripes stay, and
    a line about as wide as this isn't broken where it is a hair thinner. slack: see
    _too_narrow."""
    from scipy.spatial import cKDTree
    lab = lab.copy()
    for share in NARROW:
        a, b = edges[lab[edges[:, 0]] != lab[edges[:, 1]]].T
        if not len(a):
            break
        thin = _too_narrow(V, N, lab, (V[a] + V[b]) / 2, _unit(N[a] + N[b]), np.stack([lab[a], lab[b]], axis=1), share * width / 2, slack)
        thin &= ~kept
        if share > HALF:
            thin &= ~_necks(V, edges, lab, thin, width)
        rest = np.nonzero(~thin)[0]
        thin = np.nonzero(thin)[0]
        if not len(thin) or not len(rest):
            break
        near = np.minimum(cKDTree(V[rest]).query(V[thin], k=min(6, len(rest)), workers=-1)[1].reshape(len(thin), -1), len(rest) - 1)
        # of the nearest few, one on the same side of a thin part
        same = np.einsum("ij,ikj->ik", N[thin], N[rest[near]]) > 0.3
        lab[thin] = lab[rest[near[np.arange(len(thin)), same.argmax(axis=1)]]]
    return lab


def _edges_among(edges, some, n: int):
    """The edges between the vertices `some` (of n), each numbered by its place in there."""
    nth = np.full(n, -1)
    nth[some] = np.arange(len(some))
    edges = nth[edges]
    return edges[(edges >= 0).all(axis=1)]


def _most_of_it(V, va, N, edges, source, lab, kept, k: int, width: float, slack: float = LINE_EDGE_MM):
    """The colors with busy ground in the color that covers most of it. Where nothing is wide
    enough to be printed, all of it went to whatever was around: the slats on the Redeemer's
    guns came out in the black of the gaps between them. va: see _vertex_areas, source: the
    model's colors, slack: see _too_narrow."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    def patches(on, edges):
        e = edges[on[edges].all(axis=1)]
        e = e[most[e[:, 0]] == most[e[:, 1]]]
        return connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=(len(on),) * 2), directed=False)
    lost, most, out = (lab != source) & ~kept, lab.copy(), lab.copy()
    if not lost.any():
        return out
    some = np.flatnonzero(parallel.close_by(V, V[lost], 2 * width))
    share = np.zeros((len(V), k), np.float32)
    share[some] = _blurred_colors(V[some], _edges_among(edges, some, len(V)), source[some], k, BUSY * width)
    most[some] = share[some].argmax(axis=1)
    off, least = (most != lab) & ~kept, NARROW[-1] * width
    count, patch = patches(off, edges)
    off &= (np.bincount(patch, va, count) >= np.pi / 4 * least ** 2)[patch]
    if not off.any():
        return out
    some = np.flatnonzero(parallel.close_by(V, V[off], 3 * width))
    edges = _edges_among(edges, some, len(V))
    V, va, N, source, lab, kept, share, most, off = (x[some] for x in (V, va, N, source, lab, kept, share, most, off))
    # only where a printed line fits in: the edge of any color may be a bit off
    own = np.where(off, k + most, lab)
    a, b = edges[own[edges[:, 0]] != own[edges[:, 1]]].T
    if len(a):
        off &= ~_too_narrow(V, N, own, (V[a] + V[b]) / 2, _unit(N[a] + N[b]), np.stack([own[a], own[b]], axis=1), least / 2, slack)
    # and not where the model has the color that is there now: a dot covers less than half of
    # the ground around it, too. In the color of that ground nothing is left to see of a hatch
    # with bars across it: that one has to cover a lot more
    count, patch = patches(off, edges)
    end = edges[off[edges[:, 0]] != off[edges[:, 1]]]
    inside, beside = np.where(off[end[:, :1]], end, end[:, ::-1]).T
    ground = 2 * np.bincount(patch[inside], lab[beside] == most[inside], count) > np.bincount(patch[inside], minlength=count)
    has, had = (np.bincount(patch, va * (source == x), count) for x in (most, lab))
    off &= (has > had * np.where(ground, BUSY_GROUND, 1))[patch]
    if off.any():
        # such ground ends where the blurred color has half the share it has farther in
        full, on = np.zeros(count, np.float32), np.flatnonzero(off)
        np.maximum.at(full, patch[on], share[on, most[on]])
        dist, i = cKDTree(V[on]).query(V, distance_upper_bound=BUSY * width, workers=-1)
        rim = np.flatnonzero(np.isfinite(dist) & ~off & ~kept)
        of = on[i[rim]]
        ok = (2 * share[rim, most[of]] >= full[patch[of]]) & (np.einsum("ij,ij->i", N[rim], N[of]) > 0.3)
        lab = np.where(off, most, lab)
        lab[rim[ok]] = most[of[ok]]
        # scraps beside it may be too narrow now
        near = parallel.close_by(V, V[on], 2 * width)
        lab[near] = _wide_enough(V, N, edges, lab, kept, width, slack)[near]
        out[some] = lab
    return out


def _corners_back(V, edges, source, lab, kept, reach: float):
    """The colors with the corners of patches given back that the steps before rounded off: what
    the model has in the color of a patch, no farther than `reach` from what is left of it."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    lost = (lab != source) & ~kept
    e = edges[source[edges[:, 0]] == source[edges[:, 1]]]
    beside = e[lost[e[:, 0]] != lost[e[:, 1]]].ravel()
    seeds = np.unique(beside[~lost[beside] & (lab[beside] == source[beside])])
    if not len(seeds):
        return lab
    length = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-9)
    far = dijkstra(sp.coo_matrix((length, e.T), shape=(len(V),) * 2).tocsr(), directed=False, indices=seeds, min_only=True, limit=reach)
    return np.where(lost & np.isfinite(far), source, lab)


def _crowded(center, piece, shade, worth, close: float, tips):
    """Which stripes have another one of a different color closer than `close` beside a third
    of them. The one worth the most goes first, and what it crowds out doesn't count for the
    others. center: spots along the middle of the stripes, piece: which one each belongs to,
    tips: how many more each had on the ends that were left out."""
    from scipy.spatial import cKDTree
    gone, stays = np.zeros((2, len(shade)), bool)
    i, j = cKDTree(center).query_pairs(close, output_type="ndarray").T
    i, j = np.append(i, j), np.append(j, i)
    ok = shade[piece[i]] != shade[piece[j]]
    i, j = i[ok], j[ok]
    order = np.argsort(piece[i], kind="stable")
    i, j = i[order], j[order]
    size = np.bincount(piece, minlength=len(shade))
    size = size + np.minimum(size, tips)
    first = np.searchsorted(piece[i], np.arange(len(shade) + 1))
    for p in sorted(np.unique(piece), key=lambda p: -worth[p]):
        some = slice(first[p], first[p + 1])
        gone[p] = 3 * len(np.unique(i[some][stays[piece[j[some]]]])) > size[p]
        stays[p] = not gone[p]
    return gone


def _least_beside(center, piece, stuck, worth, close: float):
    """For each stripe without room on either side the one to leave out: itself, or the one
    that is worth the least of those closer than `close` to a third of its spots."""
    from scipy.spatial import cKDTree
    out = np.zeros(len(stuck), bool)
    i, j = cKDTree(center).query_pairs(close, output_type="ndarray").T
    i, j = np.concatenate([i, j]), np.concatenate([j, i])
    on = stuck[piece[i]] & (piece[i] != piece[j])
    pair = np.unique(np.stack([i[on], piece[j[on]]], axis=1), axis=0)          # (spot, stripe beside it)
    pair, times = np.unique(np.stack([piece[pair[:, 0]], pair[:, 1]], axis=1), axis=0, return_counts=True)
    size = np.bincount(piece, minlength=len(stuck))
    pair = pair[3 * times > size[pair[:, 0]]]
    for p in np.nonzero(stuck)[0]:
        beside = np.append(pair[pair[:, 0] == p, 1], p)
        out[beside[np.argmin(worth[beside])]] = True
    return out


def _given_away(V, lab, gone):
    """The color of each vertex when those that are `gone` take the one of the nearest of
    the rest."""
    from scipy.spatial import cKDTree
    gone, rest = np.nonzero(gone)[0], np.nonzero(~gone)[0]
    out = lab.copy()
    if len(gone) and len(rest):
        out[gone] = lab[rest[cKDTree(V[rest]).query(V[gone], workers=-1)[1]]]
    return out


def _wide_near(V, N, edges, lab, fades, center, line_mm: float, shares):
    """For each of `shares` the vertices near stripes (center: spots along the middle of them)
    where a color is at least that share of line_mm wide. fades: vertices whose color won't be
    printed there."""
    out = np.zeros((len(shares), len(V)), bool)
    near = parallel.close_by(V, center, 3 * line_mm)
    some = np.nonzero(near)[0]
    number = np.zeros(len(V), np.int64)
    number[some] = np.arange(len(some))
    edges = number[edges[near[edges].all(axis=1)]]
    V, N = V[some], N[some]
    lab = _given_away(V, lab[some], fades[some])
    a, b = edges[lab[edges[:, 0]] != lab[edges[:, 1]]].T
    if not len(a):
        out[:, some] = True
        return out
    dist = _to_the_edge(V, N, lab, (V[a] + V[b]) / 2, _unit(N[a] + N[b]), np.stack([lab[a], lab[b]], axis=1), max(shares) * line_mm / 2)
    for row, share in zip(out, shares):
        row[some] = ~_no_disc_fits(V, lab, dist, share * line_mm / 2)
    return out


def _squeezed_out(V, edges, lab, left, line_mm: float):
    """The vertices of patches that would be wide enough to be printed, if the stripes beside
    them weren't widened: the gray lamps on the Storm's fenders have a thin black frame, and
    that left too little of them. left: the vertices that are too narrow to be printed then."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    out, on = np.zeros(len(V), bool), np.nonzero(left)[0]
    if not len(on):
        return out
    # a corner that gets a bit too narrow is no patch
    e = edges[left[edges].all(axis=1)]
    e = e[lab[e[:, 0]] == lab[e[:, 1]]]
    _, patch = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=(len(V),) * 2), directed=False)
    size = np.bincount(patch[on[_spread(V[on], patch[on], LINE_EDGE_MM)]], minlength=len(V)) * LINE_EDGE_MM ** 2
    on = on[size[patch[on]] > line_mm ** 2]
    if len(on):
        some = np.nonzero(parallel.close_by(V, V[on], line_mm))[0]
        far = cKDTree(np.c_[V[on], 1e3 * lab[on]]).query(np.c_[V[some], 1e3 * lab[some]], distance_upper_bound=line_mm, workers=-1)[0]
        out[some] = np.isfinite(far)
    return out


def _where_there_is_room(center, wide, V, N, lab, taken, color, line_mm: float):
    """The middles of stripes that are to be widened to line_mm, moved away from ground that
    is taken by another color, and which have such ground on both sides. center: spots along
    the middle of the stripes, wide, N, color: the width, the normal and the color at each,
    taken: vertices nothing may be painted over."""
    from scipy.spatial import cKDTree
    out, stuck = center.copy(), np.zeros(len(center), bool)
    for c in np.unique(color):
        mine, other = np.nonzero(color == c)[0], np.nonzero(taken & (lab != c))[0]
        if not len(other):
            continue
        dist, i = cKDTree(V[other]).query(center[mine], k=min(16, len(other)), distance_upper_bound=line_mm / 2, workers=-1)
        ok = np.isfinite(dist).reshape(len(mine), -1)
        away = center[mine, None] - V[other[np.where(ok, i.reshape(ok.shape), 0)]]
        away -= np.einsum("ijk,ik->ij", away, N[mine])[..., None] * N[mine, None]
        away = _unit(away.reshape(-1, 3)).reshape(away.shape)
        # the ways away from it cancel out when it is on both sides
        away = (away * ok[..., None]).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)[:, None]
        stuck[mine] = ok.any(axis=1) & (np.linalg.norm(away, axis=1) < 0.3)
        out[mine] += np.where(stuck[mine], 0, np.maximum(line_mm - wide[mine], 0) / 2)[:, None] * _unit(away)
    return out, stuck


def _evened(P, piece, N, reach: float, most: float = 0.2):
    """Spots along the middle of stripes, moved sideways onto a straight line through those within
    `reach` on the same stripe: one by one they are off by a little, and the edges came out wavy."""
    from scipy.spatial import cKDTree
    at = np.c_[P, 1e3 * piece]
    d, i = cKDTree(at).query(at, k=min(48, len(at)), distance_upper_bound=reach, workers=-1)
    d, i = d.reshape(len(at), -1), i.reshape(len(at), -1)
    w = np.where(np.isfinite(d), 1 - (np.minimum(d, reach) / reach) ** 2, 0)
    near = P[np.where(np.isfinite(d), i, 0)] - P[:, None]
    mean = np.einsum("ij,ijk->ik", w, near) / np.maximum(w.sum(axis=1), 1e-9)[:, None]
    off = near - mean[:, None]
    along = np.linalg.eigh(np.einsum("ij,ijk,ijl->ikl", w, off, off))[1][:, :, -1]
    side = mean - np.einsum("ij,ij->i", mean, along)[:, None] * along
    side -= np.einsum("ij,ij->i", side, N)[:, None] * N
    far = np.linalg.norm(side, axis=1)
    return P + side * np.minimum(1, most / np.maximum(far, 1e-9))[:, None]


def _across_gaps(P, piece, V, on, width: float):
    """Spots in the gaps of stripes that are to be `width` wide: a line that gets a lot thinner
    for a while, or slips between the vertices, goes on there. P: spots along the middle of the
    stripes, piece: which one each belongs to, V, on: the vertices on stripes and which one each
    is on. Returns (the new spots, the number of the old one next to each)."""
    from scipy.spatial import cKDTree
    at, on = np.c_[P, 1e3 * piece], np.c_[V, 1e3 * on]          # (the stripes far apart)
    tree = cKDTree(at)
    i, j = tree.query_pairs(2.5 * width, output_type="ndarray").T
    empty = tree.query((at[i] + at[j]) / 2, workers=-1)[0] > width / 4
    i, j = i[empty], j[empty]
    # the two ends of a gap: no other spot beside one of them is closer to the other
    near = tree.query(at, k=min(32, len(at)), distance_upper_bound=width / 2, workers=-1)[1].reshape(len(at), -1)
    near = np.where(near < len(at), near, np.arange(len(at))[:, None])
    d = np.linalg.norm(P[i] - P[j], axis=1)
    ends = [np.linalg.norm(P[near[a]] - P[b][:, None], axis=2).min(axis=1) >= d - 1e-9 for a, b in ((i, j), (j, i))]
    i, j, d = (x[ends[0] & ends[1]] for x in (i, j, d))
    # and something of the stripe is there all the way
    steps = np.ceil(4 * d / width).astype(np.int64)
    gap = np.repeat(np.arange(len(d)), steps - 1)
    t = (np.arange(len(gap)) - (np.cumsum(steps - 1) - steps + 1)[gap] + 1) / steps[gap]
    new = at[i[gap]] + t[:, None] * (at[j[gap]] - at[i[gap]])
    bare = ~np.isfinite(cKDTree(on).query(new, distance_upper_bound=width / 2, workers=-1)[0])
    ok = (np.bincount(gap, bare, len(d)) == 0)[gap]
    return new[ok, :3], np.where(t < 0.5, i[gap], j[gap])[ok]


def _hides_more(V, N, edges, lab, own, thin, piece, alike, center, on, reach: float):
    """Which stripes hide more than they show. The braces across a hatch, once widened, leave
    nothing of the ground between them, though without the braces it would be one patch wide
    enough to be printed. own: the vertices on stripes, piece: which stripe each is on, alike:
    a number each stripe shares with its copies, which stay or go together, thin: where a color
    is too narrow to be printed, center: spots along the middle of the stripes, on: the vertex
    next to each."""
    from scipy.spatial import cKDTree
    count = len(alike)
    if not len(center):
        return np.zeros(count, bool)
    some = np.nonzero(parallel.close_by(V, center, 6 * reach))[0]
    number = np.full(len(V), -1)
    number[some] = np.arange(len(some))
    edges, on = number[edges], number[on]
    edges = edges[(edges >= 0).all(axis=1)]
    V, N, lab, own, thin, piece = V[some], N[some], lab[some], own[some], thin[some], piece[some]
    bare = _given_away(V, lab, own)
    a, b = edges[bare[edges[:, 0]] != bare[edges[:, 1]]].T
    if not len(a):
        return np.zeros(count, bool)
    still = _too_narrow(V, N, bare, (V[a] + V[b]) / 2, _unit(N[a] + N[b]), np.stack([bare[a], bare[b]], axis=1), reach)
    mine, lost = np.nonzero(own)[0], np.nonzero(thin & ~own & ~still)[0]
    dist, i = cKDTree(V[mine]).query(V[lost], distance_upper_bound=2 * reach, workers=-1)
    lost, by = lost[np.isfinite(dist)], mine[i[np.isfinite(dist)]]
    other = lab[lost] != lab[by]
    lost, by = lost[other], by[other]
    hides, shows = (np.bincount(p[_spread(V[v], p, LINE_EDGE_MM)], minlength=count) for v, p in ((lost, piece[by]), (mine, piece[mine])))

    def together(x):
        return np.bincount(alike, x, count)[alike]
    ground, most = np.nonzero(~thin)[0], np.full(count, HIDES)
    if len(ground):
        near = cKDTree(V[ground]).query(center, k=min(6, len(ground)), workers=-1)[1].reshape(len(center), -1)
        same = np.einsum("ij,ikj->ik", N[on], N[ground[near]]) > 0.3
        like = lab[ground[near[np.arange(len(center)), same.argmax(axis=1)]]] == lab[on]
        most[2 * together(np.bincount(piece[on], like, count)) > together(np.bincount(piece[on], minlength=count))] = HIDES_GROUND
    # (one that hides a lot more is no copy, it just happens to be as large as another one)
    return (together(hides) > together(shows) * most) | (hides > NO_COPY * shows * most)


def _whole_lines(V, N, edges, lab, color_at, detail_mm: float, line_mm: float, middle=None):
    """Decide each thin stripe (a rib, a pinstripe) once, as a whole.

    Taken spot by spot, a stripe about as narrow as a nozzle can print survived in some places
    and not in others: the ribs on one side of the Colossus bomb's fins came out as a different
    few notches and streaks on every fin. Here a long stripe wide enough to matter is widened to
    what a nozzle can print (line_mm), and a thinner one takes the color beside it from end to
    end. The narrow parts of wider patches are widened too, or cut off where they are thinner
    than half a line. Short patches are left to _wide_enough.
    middle: see _alike_both_sides. Returns (color of each vertex, which vertices belong to a
    kept stripe, how far each vertex is from the middle of the nearest one)."""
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
    idx = np.nonzero(thin)[0]

    def patches(e):
        return connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    least = max(MIN_LINE_MM, MIN_LINE_SHARE * detail_mm)
    count, patch = patches(e)
    settled = np.zeros(n, bool)
    on = idx[_goes_on(V[idx], N[idx], lab[idx], patch[idx], color_at, line_mm)]
    if len(on):
        # what is left out with the whole line may be worth printing on its own (a light bar
        # with hairlines at its ends), so bits are only put together when the line stays
        whole, line = patches(np.vstack([e, on]))
        some = idx[np.isin(line[idx], line[on[:, 0]])]
        some = some[_spread(V[some], patch[some], LINE_EDGE_MM)]
        wide = _measure_across(V[some], N[some], lab[some], 2 * reach, color_at)[0]
        alone = (_usual_widths(wide, patch[some], count, 3 * reach)[:, 1] >= least) & \
            (_extent(V, thin, patch, count) >= LINE_LENGTHS * line_mm)
        thinner, usual, wider = _usual_widths(wide, line[some], whole, 3 * reach).T
        share = np.bincount(line[some], alone[patch[some]], whole) / np.maximum(np.bincount(line[some], minlength=whole), 1)
        other = usual
        if middle is not None:
            pairs, pair = _with_mirror_images(V[idx], N[idx], lab[idx], line[idx], whole, middle)
            side = 2 * pair[line[some]] + ((V[some] - middle[0]) @ middle[1] > 0)
            other = _usual_widths(wide, side, 2 * pairs, 3 * reach)[:, 1].reshape(-1, 2).min(axis=1)[pair]
        stays = _is_one_line(thinner, usual, wider, share, _extent(V, thin, line, whole), other, least, line_mm)
        on = on[stays[line[on[:, 0]]]]
        count, patch = patches(np.vstack([e, on]))
        settled[on.ravel()] = True
    joined = np.arange(count)
    if middle is not None:
        count, joined = _with_mirror_images(V[idx], N[idx], lab[idx], patch[idx], count, middle)
    piece, cut, count = joined[patch], count, count + 1       # one more, for what is cut off of stripes
    full = length = _largest(_extent(V, thin, patch, len(joined)), joined, count)
    # the narrow parts of wider patches: a neck, the end of a slot
    e = edges[(lab[edges[:, 0]] == lab[edges[:, 1]]) & (thin[edges[:, 0]] != thin[edges[:, 1]])]
    part = np.zeros(count, bool)
    part[piece[e[thin[e]]]] = True
    part &= length < LINE_LENGTHS * line_mm / ALIKE[0]
    # measure the long pieces across, all along each; a bit too short is fine, for another
    # like it may be long enough
    mid = idx[((length >= LINE_LENGTHS * line_mm / ALIKE[0]) | (part & (length >= line_mm)))[piece[idx]]]
    mid = mid[_spread(V[mid], piece[mid], LINE_EDGE_MM)]
    wide, center = _measure_across(V[mid], N[mid], lab[mid], 2 * HARDLY_WIDER * reach, color_at)
    wide[part[piece[mid]] & (wide > 2 * reach)] = np.inf
    some = ~part[piece[mid]]
    ends = _hairline_ends(V, N, edges, lab, thin, patch, joined[patch], mid[some], wide[some], least, line_mm, middle)
    tips = np.bincount(piece[mid], ends[mid], count)
    if ends.any():
        # the frame of the 300i's side windows goes on as a hairline: the start of it was printed
        # with the frame, as a black tip. The rest is no less of a stripe without it
        piece[ends] = cut
        length = _largest(_extent(V, thin & ~ends, patch, len(joined)), joined, count)
        mid, wide, center = (x[~ends[mid]] for x in (mid, wide, center))
    widths = _usual_widths(wide, piece[mid], count, 3 * reach)
    shade = np.zeros(count, np.int64)
    shade[piece[idx]] = lab[idx]
    sizes = np.hstack([_largest(_reach_and_area(V[mid], patch[mid], len(joined)), joined, count), widths])
    long, kind = np.unique(piece[mid]), np.arange(count)
    for same in _look_alikes(shade[long], sizes[long], ALIKE):
        same = long[same]
        kind[same] = same[0]
        length[same], full[same] = length[same].max(), full[same].max()
        widths[same] = np.exp(np.log(widths[same]).mean(axis=0))
    # a stripe is about as wide all along; ragged slivers (one hull layer peeking out from
    # under another) aren't stripes
    thinner, width, wider = widths.T
    stripe = (width <= 2 * HARDLY_WIDER * reach) & (wider <= thinner * UNEVEN) & \
        (length >= LINE_LENGTHS * width) & (full >= LINE_LENGTHS * line_mm)
    part &= ~stripe & (length >= line_mm) & (width >= HALF * line_mm)
    # (those put together above stay: measured again they may come out a hair thinner)
    sure = np.zeros(count, bool)
    sure[piece[settled]] = True
    sure[cut] = False
    keep = (stripe & ((width >= least) | sure)) | part
    stripe |= part
    stripe[cut] = True
    ok = keep[piece[mid]] & np.isfinite(wide) & (~part[piece[mid]] | (wide >= HALF * line_mm))
    mid, center, wide = mid[ok], center[ok], wide[ok]
    if len(mid):
        # at its ends the shortest way across a stripe cuts a corner off
        d, i = cKDTree(center).query(center, k=min(64, len(center)), distance_upper_bound=line_mm, workers=-1)
        d, i = d.reshape(len(center), -1), i.reshape(len(center), -1)
        near = np.isfinite(d) & (piece[mid[np.minimum(i, len(mid) - 1)]] == piece[mid][:, None])
        ok = wide >= 0.7 * np.where(near, wide[np.minimum(i, len(mid) - 1)], 0).max(axis=1)
        mid, center, wide = mid[ok], center[ok], wide[ok]

    if part.any():
        # what is thinner than that (the tip of a wedge) is no part of it
        some = np.nonzero(part[piece] & thin)[0]
        on = mid[part[piece[mid]]]
        far = cKDTree(np.c_[V[on], 1e3 * piece[on]]).query(np.c_[V[some], 1e3 * piece[some]], distance_upper_bound=line_mm / 2, workers=-1)[0] if len(on) else np.full(len(some), np.inf)
        thin[some[~np.isfinite(far)]] = False

    def widened(out, row, moved, taken):
        """The stripes widened: (the color of each vertex, those on them, how far each is from
        the middle of the nearest one). row: spots along them (of `mid`), moved: where the
        middle goes there, taken: vertices nothing may be painted over."""
        moved = _evened(moved, piece[mid[row]], N[mid[row]], 0.8 * line_mm)
        between, i = _across_gaps(moved, piece[mid[row]], V[idx], piece[idx], line_mm)
        moved, row = np.vstack([moved, between]), np.append(row, row[i])
        off, q = cKDTree(moved).query(V, distance_upper_bound=2 * line_mm, workers=-1)
        hit = np.nonzero(off < line_mm / 2)[0]
        hit = hit[np.einsum("ij,ij->i", N[hit], N[mid[row[q[hit]]]]) > 0.5]
        hit = hit[~taken[hit] | (out[hit] == lab[mid[row[q[hit]]]])]
        out = out.copy()
        out[hit] = lab[mid[row[q[hit]]]]
        return out, hit, off

    def side_by_side(keep):
        """Which of the stripes to keep fit in next to each other: (those, what `widened` makes
        of them, vertices on stripes that are wide enough by now)."""
        out = _given_away(V, lab, thin & (stripe & ~keep)[piece])
        worth = length * width * thinner / wider
        narrow, gone, whole = keep.copy(), np.zeros(count, bool), np.zeros(n, bool)
        while True:
            row = np.nonzero(narrow[piece[mid]])[0]
            own = whole | (thin & narrow[piece])
            if not len(row):
                return keep & ~gone, (out, row, off), whole
            # each stripe is widened on the side where there is room for it: other stripes keep
            # their ground, and so do strips that are just wide enough themselves
            fades = thin & ~own
            fits, spare = _wide_near(V, N, edges, out, fades, center[row], line_mm, (NARROW[-1], SPARE))
            taken = own | (fits & ~spare)
            on = piece[mid[row]]
            while True:
                moved, stuck = _where_there_is_room(center[row], wide[row], V, N[mid[row]], out, taken, lab[mid[row]], line_mm)
                stuck = 2 * np.bincount(on, stuck, count) > np.bincount(on, minlength=count)
                if stuck.any():
                    # without room on either side it goes, or a lesser stripe beside it does
                    stuck = _least_beside(center[row], on, stuck, worth, line_mm)
                else:
                    # those that still run into one another: the largest and most even ones stay
                    stuck = _crowded(moved, on, shade, worth, CROWDED * line_mm, tips)
                if stuck.any():
                    break
                done = widened(out, row, moved, taken)
                left = fits & ~fades & (done[0] == out) & ~_wide_near(V, N, edges, done[0], fades, center[row], line_mm, NARROW[-1:])[0]
                tight = _squeezed_out(V, edges, out, left, line_mm) & ~fades & ~taken
                if not tight.any():
                    return keep & ~gone, done, whole
                taken |= tight
            narrow, gone = narrow & ~stuck, gone | stuck
            out = _given_away(V, out, thin & stuck[piece])
            # those left may be wide enough now that they are one, but not so wide that nothing
            # after this may take them away: with what they took over they stay as they are (the
            # black line under the 300i's wings)
            on = out[a] != out[b]
            still = _too_narrow(V, N, out, B[on], NB[on], np.stack([out[a[on]], out[b[on]]], axis=1), reach) if on.any() else np.zeros(n, bool)
            wider_now = narrow & (2 * np.bincount(piece[idx], still[idx], count) <= np.bincount(piece[idx], minlength=count))
            narrow &= ~wider_now
            whole |= _given_away(V, thin & wider_now[piece], thin & stuck[piece])

    while True:
        stay, (out, hit, off), whole = side_by_side(keep)
        kept = whole | (thin & stay[piece])
        on = stay[piece[mid]]
        gone = stay & _hides_more(V, N, edges, lab, thin & stay[piece], thin, piece, kind, center[on], mid[on], reach)
        if not gone.any():
            break
        # without those there may be room again for others
        keep &= ~gone
    kept[hit] = True
    return out, kept, off


def _alike_both_sides(V, va, N, edges, lab, now, source, k: int, blur_mm: float, middle, kept=None):
    """Whose color each vertex takes to paint a ship alike left and right: its own, or that
    of the spot opposite.

    A stripe right at the limit was kept on one side and dropped on the other, for a hair's
    breadth of difference. Where the model has the same colors on both sides, both get the
    paint of the side that is closer to the model. Bars as fine as the braces of a hatch never
    line up spot by spot, so it is the colors around each spot that count, over about blur_mm.
    A line that is whole on one side and has a gap on the other is whole on both. va: see
    _vertex_areas, lab: the color (0 to k - 1) at each vertex, now: the one it ended up with,
    source: the model's, middle: a spot on the plane between left and right, and the way across
    it, kept: the vertices on the lines."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    who = np.arange(len(V))
    spot, across = middle
    turned = V - 2 * ((V - spot) @ across)[:, None] * across
    changed = np.nonzero((lab != source) | (now != source))[0]
    if not len(changed):
        return who
    near = np.isfinite(cKDTree(V[changed]).query(turned, distance_upper_bound=LINE_EDGE_MM, workers=-1)[0])
    near[changed] = True
    some = np.nonzero(near)[0]
    dist, twin = cKDTree(V).query(turned[some], distance_upper_bound=LINE_EDGE_MM, workers=-1)
    some, twin = some[np.isfinite(dist)], twin[np.isfinite(dist)]
    facing = N[some] - 2 * (N[some] @ across)[:, None] * across
    opposite = np.einsum("ij,ij->i", facing, N[twin]) > 0.5
    apart, ok = some[opposite & (now[some] != now[twin])], opposite & (lab[some] != lab[twin])
    some, twin = some[ok], twin[ok]
    if not len(some) or not len(apart):
        return who
    # a patch and the one opposite count as one
    on = np.zeros(len(V), bool)
    on[some] = True
    e = edges[on[edges].all(axis=1)]
    i, j = np.append(e[:, 0], some), np.append(e[:, 1], twin)
    _, patch = connected_components(sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(len(V), len(V))), directed=False)
    patch, count, area = patch[some], int(patch.max()) + 1, va[some]
    size = np.bincount(patch, area, count)
    model, paint = (_blurred_colors(V, edges, x, k, blur_mm) for x in (source, lab))
    same = np.abs(model[some] - model[twin]).max(axis=1) <= SAME_SHARES
    same = np.bincount(patch, same * area, count) >= SAME_BOTH_SIDES * size
    # where both are painted like the model, a line in it just runs a hair to one side
    fits = (lab[some] == source[some]) & (lab[twin] == source[twin])
    same &= 2 * np.bincount(patch, fits * area, count) <= size
    # what nobody sees in the end stays as it is: paint taken over for a line that runs a hair to
    # one side only leaves notches and scraps along it
    _, nb = cKDTree(V[apart]).query(V[some], k=min(_vk(blur_mm), len(apart)), distance_upper_bound=blur_mm, workers=-1)
    nb = nb.reshape(len(some), -1)
    around = apart[np.minimum(nb, len(apart) - 1)]
    seen = (va[around] * (nb < len(apart)) * (np.einsum("ij,ikj->ik", N[some], N[around]) > 0.5)).sum(axis=1)
    same &= np.bincount(patch, seen > SEEN * np.pi * blur_mm ** 2, count) > 0
    off, left = np.abs(paint[some] - model[some]).sum(axis=1) * area, (V[some] - spot) @ across > 0
    off = np.stack([np.bincount(patch[s], off[s], count) / np.maximum(np.bincount(patch[s], area[s], count), 1e-12) for s in (left, ~left)])
    if kept is not None:
        on[:] = False
        on[some] = kept[some]
        whole = _necks(V, edges, lab, on, 2 * blur_mm)[some] * area
        whole = np.stack([2 * np.bincount(patch[s], whole[s], count) > np.bincount(patch[s], area[s], count) for s in (left, ~left)])
        off[:, whole[0] != whole[1]] = (~whole)[:, whole[0] != whole[1]]
    take = same[patch] & np.where(left, off[0][patch] > off[1][patch], off[1][patch] >= off[0][patch])
    who[some[take]] = twin[take]
    return who


def _vk(radius):
    """Neighbors to fetch so the disc is covered at the print mesh's vertex spacing."""
    return int(min(400, max(DISC_K, 40 * (radius / LINE_EDGE_MM) ** 2)))


def _vertex_areas(V, F):
    """How much of the surface each vertex stands for: a third of the triangles around it."""
    tri = V[F]
    third = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 6
    out = np.zeros(len(V))
    for j in range(3):
        np.add.at(out, F[:, j], third)
    return out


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
    import scipy.sparse as sp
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
    # little rings (a dot of color) and short lines would shrink when smoothed; they keep
    # their line as found and steer no colors around them
    from scipy.sparse.csgraph import connected_components
    _, piece = connected_components(nb, directed=False)
    lo_c = np.full((piece.max() + 1, 3), np.inf)
    hi_c = np.full((piece.max() + 1, 3), -np.inf)
    np.minimum.at(lo_c, piece, P)
    np.maximum.at(hi_c, piece, P)
    small = (np.linalg.norm(hi_c - lo_c, axis=1) < 3 * length)[piece]
    free &= ~small
    # the cut points sit closer than the edge length where the lines were refined
    gap = float(np.median(np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1))) if len(pairs) else LINE_EDGE_MM
    rounds = int(min(2000, 2 * (length / max(gap, 0.02)) ** 2))
    reach = length / 2

    def smoothed(X, loose, rounds, share, times=2):
        """X averaged with its neighbors along the lines, where it is loose. That pulls curves
        inward, so what is missing afterward is smoothed the same way and given back."""
        spots, held = np.nonzero(loose)[0], np.nonzero(~loose)[0]
        mean = sp.diags(share / deg[spots]) @ nb[spots]
        mix, still = (sp.eye(len(spots)) * (1 - share) + mean[:, spots]).tocsr(), mean[:, held]
        out = np.zeros_like(X)
        for _ in range(times):
            rest = X - out
            pull, r = still @ rest[held], rest[spots]
            for _ in range(rounds):
                r = mix @ r + pull
            rest[spots] = r
            out += rest
        return out

    S, E = P.copy(), D.copy()
    if anchored is not None and anchored.any() and not anchored.all():
        # spots found exactly where the source's color changes hold; the rest (moved by
        # the steps before, placed by guess) settle between them first
        S = smoothed(S, ~anchored & (deg > 0), 200, 1.0)
    linked = np.nonzero(deg > 0)[0]
    for _ in range(8):
        E[linked] = E[linked] + (nb @ E)[linked]
    if free.any():
        # plain averaging spreads each spot over about `length` along its line. Where the line
        # still turns a corner after that, it cut that off: a third of it is enough there
        fine = smoothed(S, free, max(1, rounds // 9), 0.5)
        S = smoothed(S, free, rounds, 0.5)
        turns = np.linalg.norm(smoothed(S, free, rounds, 0.5, times=1) - S, axis=1) / length
        turns = np.clip((turns - TURNS[0]) / (TURNS[1] - TURNS[0]), 0, 1)
        turns = smoothed(np.repeat(turns[:, None], 3, axis=1), free, max(1, rounds // 9), 0.5, times=1)[:, :1]
        S += turns * (fine - S)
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


def whole_panels(mesh: trimesh.Trimesh, color: np.ndarray, small: np.ndarray, deep: np.ndarray) -> np.ndarray:
    """The color of each face, for panels that have to take one from beside them. small: their
    faces, color: what every face has, theirs being the nearest color around, deep: how far each
    of theirs is from the panel's edge (mm). Between two colors that puts a ragged line down the
    middle of a panel, like on the tan stripes along the Gladius's wings. It goes to the panel's
    edge, so that the panel is all in one color, unless that edge is THROUGH times as long: a
    stripe that runs across two colors changes with them. A thin line between two colors stays
    split along its middle, or it would jump from one side to the other."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    color, at, count = color.copy(), np.cumsum(small) - 1, int(small.sum())
    some = small[mesh.face_adjacency].any(axis=1)
    pair, ends = mesh.face_adjacency[some], mesh.vertices[mesh.face_adjacency_edges[some]]
    length = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    pair = np.where(small[pair[:, :1]], pair, pair[:, ::-1])        # (the panel's own face first)
    inside = small[pair[:, 1]]
    a, b, k = pair[:, 0], pair[:, 1], int(color.max()) + 1
    for _ in range(4):
        same = inside & (color[a] == color[b])
        links = csr_matrix((np.ones(same.sum(), bool), (at[a[same]], at[b[same]])), shape=(count, count))
        n, piece = connected_components(links, directed=False)
        mine = np.empty(n, np.int64)
        mine[piece] = color[small]
        edge = np.zeros((n, k))
        np.add.at(edge, (piece[at[a[~inside]]], color[b[~inside]]), length[~inside])
        cut = inside & ~same
        p, q = at[a[cut]], at[b[cut]]
        low, high = np.sort([piece[p], piece[q]], axis=0).astype(np.int64)
        lines, line = np.unique(low * n + high, return_inverse=True)
        depth = np.zeros(len(lines))
        np.maximum.at(depth, line, np.minimum(deep[p], deep[q]))
        counts = np.bincount(line, length[cut], len(lines)) * np.where(depth > NARROW_MM, THROUGH, 1 / THROUGH)
        p, q = np.r_[lines // n, lines % n], np.r_[lines % n, lines // n]
        through = csr_matrix((np.tile(counts, 2), (p, q)), shape=(n, n))
        moved, rows = False, np.arange(n)
        while True:
            fits = edge + through @ (mine[:, None] == np.arange(k)).astype(float)
            best = fits.argmax(axis=1)
            gain = fits[rows, best] - fits[rows, mine]
            go = gain > 1e-6
            # (of two that touch, the one that gains more: the other looks again after it)
            go[p[(gain[p] < gain[q]) | ((gain[p] == gain[q]) & (p > q))]] = False
            if not go.any():
                break
            mine[go], moved = best[go], True
        if not moved:
            break
        color[small] = mine[piece]
    return color


def cut_paint_lines(mesh: trimesh.Trimesh, color_at, k: int, edge_mm: float = LINE_EDGE_MM,
                    detail_mm: float = 0.0, log=print, nozzle_mm: float = 0.4, middle=None):
    """Cut `mesh` along its paint lines. color_at(points, normals) gives the color
    (0..k-1) at each point. detail_mm: color patches narrower than about this, or
    smaller than its square, take the color around them. nozzle_mm: sets how wide a thin
    stripe is printed. middle: a spot on the plane between a ship's left and right, and the
    way across it. Returns (new mesh, color of each face)."""
    detail_mm = max(0.0, float(detail_mm or 0.0))
    stripe_mm = printed_line(nozzle_mm)
    if detail_mm:       # no patch is smaller than what a wide nozzle can print
        detail_mm = max(detail_mm, stripe_mm)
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

    # 2. Lines too thin to print are widened or left out, and patches lose what is too narrow.
    edges, fe = _unique_edges(F)
    source = lab
    lab, kept, off = _whole_lines(V, N, edges, lab, color_at, detail_mm, stripe_mm, middle)
    lab = np.where(kept, lab, _clear_specks(edges, lab, k))
    lab = _wide_enough(V, N, edges, lab, kept, max(LINE_MM, detail_mm), max(LINE_EDGE_MM, spacing))
    lab = _most_of_it(V, _vertex_areas(V, F), N, edges, source, lab, kept, k, max(LINE_MM, detail_mm), max(LINE_EDGE_MM, spacing))
    lab = _corners_back(V, edges, source, lab, kept, CORNER_MM)

    def cut_along(lab, kept, off):
        """The mesh cut along the lines between the colors in `lab`, the color of each face
        and the one that each vertex ends up with."""
        a, b = edges[:, 0], edges[:, 1]
        crossing = np.nonzero(lab[a] != lab[b])[0]
        if not len(crossing):
            return trimesh.Trimesh(V, F, process=False), lab[F[:, 0]], lab
        ca, cb = a[crossing], b[crossing]
        pa, pb, na, nb = V[ca], V[cb], N[ca], N[cb]
        # the line runs right where the source's color changes along the edge. Where the steps
        # above moved it, it starts out in the middle: the easing below settles those
        found = np.full(len(crossing), 0.5)
        exact = (source[ca] == lab[ca]) & (source[cb] == lab[cb])
        if exact.any():
            ea, eb, ena, enb, one = pa[exact], pb[exact], na[exact], nb[exact], lab[ca[exact]]
            lo, hi = np.zeros(len(ea)), np.ones(len(ea))
            for _ in range(SEARCH_STEPS):
                t = (lo + hi) / 2
                same = color_at(ea + t[:, None] * (eb - ea), _unit(ena + t[:, None] * (enb - ena))) == one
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
        now, crossing, t = _straighten(V, N, edges, fe, lab, crossing, t, max(LINE_MM, detail_mm), exact)
        a, b = edges[:, 0], edges[:, 1]
        ca, cb = a[crossing], b[crossing]
        pa, pb = V[ca], V[cb]
        t = np.clip(t, 0.03, 0.97)

        # 4. Cut every crossing edge there; each piece takes the color of the corner it holds.
        new_vertex = np.full(len(edges), -1, np.int64)
        new_vertex[crossing] = np.arange(len(V), len(V) + len(crossing))
        faces, parent = _split(F, fe, new_vertex)
        corner = faces < len(V)
        held = corner.any(axis=1)
        # the middle piece of a triangle where three colors meet holds no corner: it takes
        # the color of its parent's first corner
        first = np.where(held, faces[np.arange(len(faces)), np.argmax(corner, axis=1)], F[parent, 0])
        out = trimesh.Trimesh(np.vstack([V, pa + t[:, None] * (pb - pa)]), faces, process=False)
        faces_lab = _drop_islands(out.face_adjacency, out.area_faces, now[first], min_island, out.triangles_center, out.face_normals, middle)
        now = now.copy()
        now[first[held]] = faces_lab[held]
        return out, faces_lab, now

    out, faces_lab, now = cut_along(lab, kept, off)
    if middle is not None:
        who = _alike_both_sides(V, _vertex_areas(V, F), N, edges, lab, now, source, k, max(AROUND_MM, detail_mm / 2), middle, kept)
        if (who != np.arange(len(V))).any():
            out, faces_lab, _ = cut_along(lab[who], kept[who], off[who])
    log(f"  sharpened {len(out.vertices) - len(V):,} paint line edges ({start:,} -> {len(out.faces):,} triangles)")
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
    face_lab = _drop_islands(out.face_adjacency, out.area_faces, face_lab, max(min_island, float(detail_mm or 0.0) ** 2))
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
