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
# At most this many rounds of splitting (each halves the edges along the line).
MAX_ROUNDS = 7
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
EASE_ROUNDS = 12
KEEP_FOUND = 0.35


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


def cut_paint_lines(mesh: trimesh.Trimesh, color_at, k: int, edge_mm: float = LINE_EDGE_MM,
                    detail_mm: float = 0.0, log=print):
    """Cut `mesh` along its paint lines. color_at(points, normals) gives the color
    (0..k-1) at each point. detail_mm: color patches narrower than about this, or
    smaller than its square, take the color around them. Returns (new mesh, color of
    each face)."""
    detail_mm = max(0.0, float(detail_mm or 0.0))
    smooth_mm = max(SMOOTH_MM, detail_mm / 2)
    min_island = max(MIN_ISLAND_MM2, detail_mm ** 2)
    V = np.asarray(mesh.vertices, float).copy()
    F = np.asarray(mesh.faces, np.int64).copy()
    N = np.asarray(mesh.vertex_normals, float).copy()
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
    at = np.full(len(edges), -1, np.int64)
    at[crossing] = np.arange(len(crossing))
    links = at[fe]
    pairs = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        ok = (links[:, i] >= 0) & (links[:, j] >= 0)
        pairs.append(links[ok][:, [i, j]])
    pairs = np.unique(np.sort(np.vstack(pairs), axis=1), axis=0)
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
