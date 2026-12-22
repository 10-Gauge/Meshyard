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
# Rounds of easing the paint lines, and how strongly each spot keeps where it was found.
EASE_ROUNDS = 30
KEEP_FOUND = 0.12


def _unique_edges(faces: np.ndarray):
    """(edges as sorted vertex pairs, each face's three edge numbers). A face's edge 0
    runs from its vertex 0 to 1, edge 1 from 1 to 2, edge 2 from 2 to 0."""
    e = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1).astype(np.int64)
    n = int(e.max()) + 1 if len(e) else 1
    keys, inv = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)   # 1D keys sort much faster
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
    n = len(lab)
    for _ in range(passes):
        votes = np.zeros((n, k), np.int32)
        np.add.at(votes, (edges[:, 0], lab[edges[:, 1]]), 1)
        np.add.at(votes, (edges[:, 1], lab[edges[:, 0]]), 1)
        own = votes[np.arange(n), lab]
        best = np.argmax(votes, axis=1)
        flip = (own <= 1) & (votes.max(axis=1) >= 3) & (best != lab)
        if not flip.any():
            break
        lab[flip] = best[flip]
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
                    detail_mm: float = 0.0, log=print):
    """Cut `mesh` along its paint lines. color_at(points, normals) gives the color
    (0..k-1) at each point. detail_mm: color patches narrower than about this, or
    smaller than its square, take the color around them. Returns (new mesh, color of
    each face)."""
    detail_mm = max(0.0, float(detail_mm or 0.0))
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
    for _ in range(MAX_ROUNDS):
        edges, fe = _unique_edges(F)
        lab = _clear_specks(edges, lab, k)
        fl = lab[F]
        mixed = (fl[:, 0] != fl[:, 1]) | (fl[:, 1] != fl[:, 2])
        if face_lab is not None:
            mixed |= face_lab != fl[:, 0]
            face_lab = None          # only the first round has middles to compare
        length = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
        want = np.zeros(len(edges), bool)
        want[fe[mixed].ravel()] = True
        want &= length > edge_mm
        if not want.any():
            break
        e = edges[want]
        mid, nm = (V[e[:, 0]] + V[e[:, 1]]) / 2, _unit(N[e[:, 0]] + N[e[:, 1]])
        new_vertex = np.full(len(edges), -1, np.int64)
        new_vertex[want] = np.arange(len(V), len(V) + len(e))
        V, N = np.vstack([V, mid]), np.vstack([N, nm])
        lab = np.concatenate([lab, color_at(mid, nm)])
        F, _ = _split(F, fe, new_vertex)

    edges, fe = _unique_edges(F)
    lab = _clear_specks(edges, lab, k)

    # 2. Blur each color's coverage over the surface by about smooth_mm and let the
    # strongest win. Ragged edges straighten, and slivers and dots narrower than about a
    # nozzle line (a lower hull layer peeking through) fade into the color around them.
    field = _blurred_colors(V, edges, lab, k, smooth_mm)
    # a vertex changes color only when the blur clearly outvotes its own (a sliver or
    # dot); along an ordinary line the shares hover near even and nothing moves
    raw = lab
    own = field[np.arange(len(lab)), lab]
    lab = np.where(own < OUTVOTED, np.argmax(field, axis=1), lab)
    # then a vote over a disc around each vertex on a line: where two surfaces trade
    # places along a rounded rim, the line came out toothed; teeth and notches narrower
    # than the disc lose the vote, while a straight line splits it evenly
    voted = _disc_vote(V, F, N, edges, lab, k, vote_mm)
    voted = _clear_specks(edges, voted, k)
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
                edge_mm: float = LINE_EDGE_MM, detail_mm: float = 0.0, log=print):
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
    face_lab = _drop_islands(out, face_lab, max(MIN_ISLAND_MM2, float(detail_mm or 0.0) ** 2))
    log(f"  cut {len(crossing):,} pattern edges ({start:,} -> {len(F):,} triangles)")
    return out, face_lab
