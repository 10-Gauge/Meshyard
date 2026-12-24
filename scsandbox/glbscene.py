"""Open a GLB in trimesh without running out of memory.

A ship's pieces share big vertex buffers, and trimesh gives every piece its own copy of the
whole buffer: the C1 Spirit's 65 MB print model took about 20 GB to load, and exporting it
on a PC with less memory than that failed. Here each piece gets only the vertices it uses
before trimesh sees the file.
"""
from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
import trimesh

_TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
# A piece that uses at least this share of its vertices stays as it is.
USED_SHARE = 0.9


def load_scene(glb: Path) -> trimesh.Scene:
    """trimesh's scene of a GLB, each piece with only its own vertices."""
    data = Path(glb).read_bytes()
    slim = only_used_vertices(data)
    del data
    return trimesh.load(io.BytesIO(slim), file_type="glb", force="scene")


def only_used_vertices(data: bytes) -> bytes:
    """The GLB with each piece's vertices cut down to the ones its triangles use, in the
    same order. Anything out of the ordinary is left as it is."""
    from .models import _glb_pieces, _split_glb
    try:
        doc, bin_, version = _split_glb(data)
    except (ValueError, struct.error, KeyError):
        return data
    accs, views = doc.get("accessors", []), doc.get("bufferViews", [])
    if len(doc.get("buffers", [])) != 1:
        return data
    start = len(bin_)
    extra, size, made = [], start, {}

    def plain(ai) -> bool:
        a = accs[ai]
        return "bufferView" in a and "sparse" not in a and a["type"] in _WIDTH and \
            a["componentType"] in _TYPES and "extensions" not in views[a["bufferView"]]

    def rows(ai, start=0, count=None):
        """An accessor's values, without copying them out of the file."""
        a = accs[ai]
        view = views[a["bufferView"]]
        kind, width = np.dtype(_TYPES[a["componentType"]]).newbyteorder("<"), _WIDTH[a["type"]]
        at = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray((a["count"], width), kind, bin_, at,
                          (view.get("byteStride") or kind.itemsize * width, kind.itemsize))

    def add(values, like: dict) -> int:
        nonlocal size
        pad = -size % 4
        raw = values.tobytes()
        views.append({"buffer": 0, "byteOffset": size + pad, "byteLength": len(raw)})
        extra.append(b"\0" * pad + raw)
        size += pad + len(raw)
        new = {k: v for k, v in like.items() if k not in ("byteOffset", "min", "max")}
        accs.append({**new, "bufferView": len(views) - 1, "count": len(values)})
        return len(accs) - 1

    for mesh in doc.get("meshes", []):
        for prim in mesh["primitives"]:
            ii, attrs = prim.get("indices"), prim.get("attributes", {})
            if ii is None or not attrs or "targets" in prim or "extensions" in prim or \
                    not all(plain(ai) for ai in (ii, *attrs.values())):
                continue
            count = accs[next(iter(attrs.values()))]["count"]
            if not accs[ii]["count"] or any(accs[ai]["count"] != count for ai in attrs.values()):
                continue
            if ii not in made:
                used, order = np.unique(rows(ii).ravel(), return_inverse=True)
                made[ii] = used, order.ravel().astype("<u4"), {}
            used, order, done = made[ii]
            if len(used) > USED_SHARE * count or int(used[-1]) >= count:
                continue
            if None not in done:
                done[None] = add(order, {**accs[ii], "componentType": 5125})
            for name, ai in attrs.items():
                if ai not in done:
                    done[ai] = add(rows(ai)[used], accs[ai])
                    if name == "POSITION":
                        p = rows(ai)[used]
                        accs[done[ai]].update(min=p.min(axis=0).tolist(), max=p.max(axis=0).tolist())
                attrs[name] = done[ai]
            prim["indices"] = done[None]
    if not extra:
        return data
    doc["buffers"][0]["byteLength"] = size
    return b"".join(_glb_pieces(doc, b"".join([bin_[:start], *extra]), version))
