"""Animated poses for ships: landing gear up, deployable weapons out or stowed (the Alpha
Wolf's cannons, the M80's guns and missile racks), the landed shape that goes with the
gear down (the Eclipse and Stingray fold their wings) and VTOL mode (the Starlifter's
nacelles swing down). Bombs and missiles: stabilizers out (the fins they open once
dropped: the Colossus, Stormburst and Thunderball bombs).

StarBreaker exports ships in their bind pose (gear down). The other poses live in the
ship's animation clips, which only StarBreaker's Blender add-on decodes
reliably (several sample decoders, bone hash matching, per-part position policies).
So, once per ship:

1. export a light animated package (no textures, no interior),
2. run Blender in the background with blender/gear_pose.py, which asks the add-on to
   snap the matching clips (gear retracted, weapons deployed or retracted) and records
   how each part's world transform moved,
3. fit Blender's axes to the GLB's from the parts' rest positions,

and cache that per pose (<record>.gearup.json, <record>.weapons_out.json, ...). Any
export of the ship (preview, full detail, print) then gets the same moves applied by
part name, poses stacked: <stem>.gearup.glb, <stem>.wout.glb, <stem>.gearup.win.glb.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from . import blendertools, gearclips, itemclips, models, tools, wingends
from .installs import Install

POSE_VERSION = 31
# pose kind -> (cache name, file suffix, what it is in messages)
KINDS = {"gear": ("gearup", "gearup", "landing gear"),
         "weapons_out": ("weapons_out", "wout", "deployable weapons"),
         "weapons_in": ("weapons_in", "win", "deployable weapons"),
         "landed": ("landed", "landed", "landed shape"),
         "vtol": ("vtol", "vtol", "VTOL mode"),
         "flight": ("flight", "flight", "flight mode"),
         "closed": ("closed", "closed", "closed doors"),
         "fins": ("fins_out", "fins", "stabilizers")}
SCRIPT = Path(__file__).parent / "blender" / "gear_pose.py"
# the root node of a landing gear item mounted on the ship ("AEGS_Gladius_LandingGear_Front.cdf",
# "..._LandingGear_BackLeft_Anim"), not the ship's own gear doors or mount points
GEAR_ITEM = re.compile(r"(?i)landing_?gear.*(\.cdf|\.cga|\.chr|_anim)$")
# any part of a landing gear, by its own name or one it hangs from
GEAR_PART = re.compile(r"(?i)landing_?gear|(^|_)lg_")
# a door or hatch of a landing gear bay
GEAR_DOOR = re.compile(r"(?i)^(?=.*(door|hatch))(?=.*(landing_?gear|(^|_)lg_|(^|_)l_?gear|gear_?(door|hatch)))(?!.*(hardpoint_|helper_|anchor))")
GEAR_MOUNT = re.compile(r"(?i)^(hardpoint|helper)_|anchor|door")
# covers, doors and hatches a bomb's or missile's deploy clip also opens (the Colossus
# slides its side doors back as the fins swing out): they stay shut with the stabilizers
# out, so the model shows the item in flight and prints as one closed shell
COVER = re.compile(r"(?i)(?:^|[^a-z])(doors?|covers?|hatch(?:es)?|panels?|lids?|shutters?)(?:$|[^a-z])")


def shut_covers(objects: dict) -> dict:
    """The moved parts of a stabilizers pose without its covers, doors and hatches (by
    the part's own name or its source node's); the fins and the tail they hang from keep
    their posed place."""
    return {n: o for n, o in objects.items()
            if not (COVER.search(n) or COVER.search(str((o or {}).get("source") or "")))}


def keep_mounts(result: dict) -> dict:
    """The moved parts of a closed-doors pose with every item left on its mount.

    A door, lift or fuel port is an item mounted on the ship, and its "door_close" clip can
    also carry a place for the item's own root, which isn't how this ship mounts it: the
    Centaurus's top fuel port stood upright on the hull, the M80's cargo lift tilted out of
    its frame. Whatever move the root makes is taken back out of all the item's parts, so
    only what the doors do relative to their item is left. Parts that then haven't moved
    are dropped."""
    objects = dict(result.get("objects") or {})
    for clip in result.get("clips") or []:
        root = str(clip.get("root") or "").lower()
        parts = [n for n in clip.get("parts") or [] if n in objects]
        if not root:
            continue
        # the root's own object, or Blender's "<part>_<n>_<root>" stand-in for it
        named = [(n, re.sub(r"[._]\d{3}$", "", n).lower()) for n in parts]
        roots = [n for n, low in named if low == root or low.endswith("_" + root)]
        if not roots:
            continue
        mounts = []
        for n in roots:
            bind, posed = np.array(objects[n]["bind"], float), np.array(objects[n]["posed"], float)
            mounts.append((bind[:3, 3], bind @ np.linalg.inv(posed)))
        for n in parts:
            bind, posed = np.array(objects[n]["bind"], float), np.array(objects[n]["posed"], float)
            # the same item can be mounted more than once: go by the nearest one
            _, back = min(mounts, key=lambda m: np.linalg.norm(m[0] - bind[:3, 3]))
            fixed = back @ posed
            if np.allclose(fixed, bind, atol=1e-3):
                del objects[n]
            else:
                objects[n] = {**objects[n], "posed": fixed.tolist()}
    return objects


class NoPose(Exception):
    """The ship has no animation for this pose (no gear clips, no deploying weapons)."""
    kind = "gear"


NoGear = NoPose  # older name


# bombs, missiles and torpedoes: the game files them under ships/weapons/missiles
# ("BOMB_S10_FSKI_Colossus", "MISL_S03_CS_FSKI_Ignite", "TORP_S10_...")
ORDNANCE = re.compile(r"(?i)^(bomb|misl|missile|torp|torpedo)_")


def is_ordnance(asset: dict) -> bool:
    """A bomb, missile or torpedo: the kind of item that can have stabilizer fins to open."""
    sub = str(asset.get("subcategory") or "").lower()
    return asset.get("category") == "scitem" and ("weapons/missiles" in sub or bool(ORDNANCE.match(asset.get("record") or "")))


def _pose_path(install: Install, asset: dict, kind: str = "gear") -> Path:
    return models.models_dir(install) / f"{models._safe(asset['record'])}.{KINDS[kind][0]}.json"


def _long(p: Path) -> str:
    """p for Windows calls that would refuse a path over 259 characters."""
    s = os.path.abspath(p)
    return "\\\\?\\" + s if os.name == "nt" and not s.startswith("\\\\") else s


def shorten_clip_files(scene: Path) -> int:
    """Give an exported package's clip files short names, and point its scene.json at them.

    StarBreaker names a clip's file after the clip's whole game path, which in the data
    folder of an ordinary Windows user passes 259 characters on some ships. Blender can't
    open those and skips the clip without a word: the Ironclad's legs never moved.
    Returns the files renamed."""
    try:
        text = Path(_long(scene)).read_text(encoding="utf-8")
        data = json.loads(text)
        clips = (data.get("root_entity") or {}).get("animations") or []
    except (OSError, ValueError, AttributeError):
        return 0
    renamed, taken = {}, {str(c.get("sidecar") or "").lower() for c in clips if isinstance(c, dict)}
    for clip in clips:
        old = clip.get("sidecar") if isinstance(clip, dict) else None
        if not isinstance(old, str) or len(old.rsplit("/", 1)[-1]) <= 40:
            continue
        if old not in renamed:
            i = len(renamed)
            while f"animations/c{i}.json" in taken:
                i += 1
            new = f"animations/c{i}.json"
            if not os.path.exists(_long(scene.parent / old)):
                continue
            # copied, not moved: if this stops halfway the old names still work
            shutil.copyfile(_long(scene.parent / old), _long(scene.parent / new))
            taken.add(new)
            renamed[old] = new
        clip["sidecar"] = renamed[old]
    if renamed:
        tmp = scene.with_name("scene.json.part")
        Path(_long(tmp)).write_text(json.dumps(data), encoding="utf-8")
        models.replace_file(Path(_long(tmp)), Path(_long(scene)))
        for old in renamed:
            try:
                os.unlink(_long(scene.parent / old))
            except OSError:
                pass
    return len(renamed)


def _rig_outdated(out: Path) -> bool:
    """Whether a rig on disk came from another StarBreaker than the one in use. The clips of
    0.3.2 don't always fit the ship (it folds the Talon's wings into its legs)."""
    now = tools.installed_version("starbreaker")
    if not now:
        return False
    try:
        return (out / "starbreaker.txt").read_text(encoding="utf-8").strip() != now
    except OSError:  # exported before this was written down; 0.3.2 left no stamp of its own
        return not any(out.glob("Packages/*/.export_stamp.json")) and now != "v0.3.2"


def _add_gear_clips(install: Install, settings: dict, out: Path, scene: Path, log=print) -> None:
    """Put right the landing gear clips a rig's export left out or took from the wrong file,
    once per rig."""
    mark = out / gearclips.ADDED
    if mark.exists() and mark.read_text(encoding="utf-8").strip() == gearclips.VERSION:
        return
    failed = False
    for step in (gearclips.use_last_listed, gearclips.add_missing):
        try:
            with tempfile.TemporaryDirectory(prefix="meshyard-clips-") as work:
                step(install, settings, Path(_long(scene)), Path(work), log)
        except Exception as e:  # noqa: BLE001 - a rig laid out in a new way mustn't stop a pose
            failed = True
            log(f"couldn't check the export's landing gear clips: {str(e)[-300:] or repr(e)}")
    if failed:
        return
    try:
        mark.write_text(gearclips.VERSION, encoding="utf-8")
    except OSError as e:
        log(f"couldn't note that the landing gear clips were checked: {e}")


def pose_for(install: Install, settings: dict, asset: dict, log=print, kind: str = "gear") -> dict:
    """The ship's pose from Blender: {"blender": {"objects": {name: {bind, posed}}, ...}} (cached)."""
    what = KINDS[kind][2]
    cache = _pose_path(install, asset, kind)
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("version") == POSE_VERSION:
            if not (data.get("blender") or {}).get("objects"):
                raise NoPose(data.get("reason") or f"no {what} animation")
            return data
    blender = tools.find("blender", settings)
    out = models.models_dir(install) / f"{models._safe(asset['record'])}.rig"
    with models._lock(str(out)):
        scenes = sorted(out.glob("Packages/**/scene.blend"))
        if scenes and _rig_outdated(out):
            log("the ship's rig is from another StarBreaker version, exporting it again")
            shutil.rmtree(_long(out), ignore_errors=True)
            scenes = []
        if not scenes:
            log("exporting the ship's rig and animation clips")
            tools.run(settings, "export_entity_rig", install, name=asset["record"], out=str(out))
            scenes = sorted(out.glob("Packages/**/scene.blend"))
            if scenes:
                (out / "starbreaker.txt").write_text(tools.installed_version("starbreaker") or "", encoding="utf-8")
        if not scenes:
            raise tools.ToolError(f"StarBreaker wrote no scene.blend under {out}")
        shorten_clip_files(scenes[0].with_name("scene.json"))
        _add_gear_clips(install, settings, out, scenes[0].with_name("scene.json"), log)
        wingends.save(install, asset, Path(_long(scenes[0].with_name("scene.json"))), log)
        raw = out / f"{kind}_pose_raw.json"
        log({"gear": "posing the landing gear up", "weapons_out": "deploying the weapons",
             "weapons_in": "stowing the weapons", "landed": "folding the ship into its landed shape",
             "vtol": "swinging the thrusters into VTOL mode", "flight": "opening the flaps for flight",
             "closed": "closing doors the export left open",
             "fins": "opening the stabilizers"}[kind] + " (Blender, StarBreaker add-on)")
        raw.unlink(missing_ok=True)
        try:
            # clean environment and closed stdin: the packaged engine's own Python settings
            # leak into Blender's embedded Python otherwise, and Blender stalls at startup
            addon = tools.starbreaker_addon_dir()
            extra = {"SC_STARBREAKER_ADDON_HOME": str(addon.parent)} if addon else None
            proc = subprocess.run([str(blender), "-b", str(scenes[0]), "--python", str(SCRIPT), "--", str(raw), kind],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  stdin=subprocess.DEVNULL, env=tools.child_env(extra),
                                  timeout=300, creationflags=tools.NO_WINDOW)
        except subprocess.TimeoutExpired as e:
            raise tools.ToolError(f"Blender didn't finish posing the {what} within 5 minutes "
                                  "(it normally takes seconds), so it was stopped.") from e
        if not raw.exists():
            raise tools.ToolError(f"Blender didn't pose the {what}:\n" + (proc.stderr or proc.stdout)[-1500:])
        result = json.loads(raw.read_text(encoding="utf-8"))
    if result.get("error"):
        raise tools.ToolError(f"The StarBreaker add-on couldn't pose the {what}:\n" + result["error"][-1500:])
    if kind == "fins" and result.get("objects"):
        kept = shut_covers(result["objects"])
        result["covers_kept_shut"] = sorted(set(result["objects"]) - set(kept))
        result["objects"] = kept
    if kind == "closed" and result.get("objects"):
        result["objects"] = keep_mounts(result)
        for clip in result.get("clips", []):
            clip.pop("parts", None)
    data = {"version": POSE_VERSION, "clips": result.get("clips", []), "blender": result}
    if not result.get("objects"):
        data["reason"] = (f"this ship has no {what} animation" if not result.get("clips")
                          else f"its {what} clips moved nothing")
    cache.write_text(json.dumps(data), encoding="utf-8")
    if not result.get("objects"):
        raise NoPose(data["reason"])
    return data


# ---------- applying the pose to a GLB ----------

def _local(nd) -> np.ndarray:
    if "matrix" in nd:
        return np.array(nd["matrix"], float).reshape(4, 4).T
    T = np.eye(4)
    if "translation" in nd:
        T[:3, 3] = nd["translation"]
    if "rotation" in nd:
        x, y, z, w = nd["rotation"]
        T[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    if "scale" in nd:
        T = T @ np.diag([*nd["scale"], 1.0])
    return T


def _key(name: str) -> str:
    """Comparable part name: Blender's '<item>_<n>_<bone>' and '.001' suffixes stripped."""
    n = re.sub(r"[._]\d{3}$", "", name or "")  # Blender's duplicate suffix (".001" or "_001")
    n = re.sub(r"^.*_anim_\d+_", "", n, flags=re.I)
    n = re.sub(r"^body_\d+_", "", n, flags=re.I)
    return n.lower()


def _closest(cands: list, dists: list, names: list, wanted: tuple, taken) -> int:
    """The model part a Blender part stands for: the nearest of the parts with a comparable
    name. Parts can sit on the very same spot (the decal sheets on the Perseus's left and
    right front foot covers, "dec_plate_064" and "dec_plate_065"): then the one with
    exactly that name, and one no other part has claimed yet."""
    best = min(dists)
    own = {n.lower() for n in wanted if n}
    own |= {re.sub(r"\.\d{3}$", "", n) for n in own}  # Blender's duplicate suffix
    return min((c for c in zip(cands, dists, names) if c[1] <= best + 0.01),
               key=lambda c: (c[2].lower() not in own, c[0] in taken, c[1]))[0]


_SIDES = {"left": "right", "right": "left", "Left": "Right", "Right": "Left",
          "LEFT": "RIGHT", "RIGHT": "LEFT", "L": "R", "R": "L"}


def _mirror_name(name: str) -> str | None:
    """The other side's name for a left or right part, or None for a centered one."""
    out = re.sub(r"left|right|Left|Right|LEFT|RIGHT|(?<=_)[LR](?=_|$)", lambda m: _SIDES[m.group(0)], name)
    return out if out != name else None


def _fit(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rigid transform (4x4) taking points src onto dst (Kabsch)."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = cd - R @ cs
    return A


def _under_doors(leg: np.ndarray, doors: np.ndarray) -> tuple[float, float]:
    """(share of the leg's points above or below the doors' footprint, share that sticks
    out more than 5 cm below them). leg: (n, 3) points; doors: (m, 3, 3) triangles; both
    with the last axis up."""
    leg = leg[np.argsort(leg[:, 0])]
    lo, hi = doors[:, :, :2].min(1), doors[:, :, :2].max(1)
    e, f = doors[:, 1] - doors[:, 0], doors[:, 2] - doors[:, 0]
    area = e[:, 0] * f[:, 1] - f[:, 0] * e[:, 1]
    # only the triangles over this leg, and not those seen edge on, which cover nothing
    over = (hi >= leg[:, :2].min(0)).all(1) & (lo <= leg[:, :2].max(0)).all(1) & (np.abs(area) > 1e-9)
    under = np.full(len(leg), np.inf)       # the lowest door surface at each point
    for t in np.flatnonzero(over):
        a, b = np.searchsorted(leg[:, 0], (lo[t, 0], hi[t, 0] + 1e-9))
        if a == b:
            continue
        d = leg[a:b, :2] - doors[t, 0, :2]
        v = (d[:, 0] * f[t, 1] - f[t, 0] * d[:, 1]) / area[t]
        w = (e[t, 0] * d[:, 1] - d[:, 0] * e[t, 1]) / area[t]
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        z = doors[t, 0, 2] + v * e[t, 2] + w * f[t, 2]
        under[a:b] = np.where(inside, np.minimum(under[a:b], z), under[a:b])
    covered = np.isfinite(under)
    return float(covered.mean()), float((covered & (under - leg[:, 2] > 0.05)).mean())


def apply_pose(glb: Path, out: Path, pose: dict, log=print, hide_gear: bool = True, skip: dict | None = None,
               earlier: dict | None = None) -> int:
    """Write a copy of glb with the pose's moves applied; returns parts moved. hide_gear:
    hide the gear legs (gear up; see below). earlier: {part: (bind, posed)} by the poses
    that glb already has."""
    b = pose["blender"]
    moved_b = b["objects"]
    anchors = b.get("anchors", {})
    shutil.copyfile(glb, out)
    count = 0
    added = bytearray()   # new vertices, for the end of the file's binary chunk

    def edit(doc) -> bool:
        nonlocal count
        nodes = doc.get("nodes", [])
        parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
        order, seen = [], set()
        for root in doc.get("scenes", [{}])[doc.get("scene", 0)].get("nodes", []):
            todo = [root]
            while todo:
                k = todo.pop()
                if k in seen:
                    continue
                seen.add(k)
                order.append(k)
                todo += nodes[k].get("children", [])
        world = {}
        for k in order:
            p = parent.get(k)
            world[k] = (world[p] if p in world else np.eye(4)) @ _local(nodes[k])
        by_key: dict[str, list[int]] = {}
        for k in order:
            by_key.setdefault(_key(nodes[k].get("name", "")), []).append(k)

        # Blender world -> GLB world, from parts whose name is unique on both sides
        names_b: dict[str, list[str]] = {}
        for n in anchors:
            names_b.setdefault(_key(n), []).append(n)
        still = {k: ns for k, ns in names_b.items() if len(ns) == 1 and len(by_key.get(k, [])) == 1 and k}
        pairs = [(anchors[ns[0]], world[by_key[k][0]][:3, 3]) for k, ns in still.items() if ns[0] not in (earlier or {})]
        if len(pairs) < 4:      # an earlier pose moved nearly everything: go by all of them
            pairs = [(anchors[ns[0]], world[by_key[k][0]][:3, 3]) for k, ns in still.items()]
        if len(pairs) < 4:
            raise tools.ToolError("couldn't line the gear pose up with the model (too few matching parts)")
        src, dst = np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)
        A = _fit(src, dst)
        resid = np.linalg.norm((src @ A[:3, :3].T + A[:3, 3]) - dst, axis=1)
        good = resid < max(0.05, np.percentile(resid, 50) * 3)
        if good.sum() >= 4 and not good.all():
            A = _fit(src[good], dst[good])  # refit without outliers (moved helpers, duplicates)
        Ainv = np.linalg.inv(A)

        def find(name, source, spot, taken):
            """The model part for a Blender part that is at this spot (Blender's axes) now."""
            cands = by_key.get(_key(source or name)) or by_key.get(_key(name)) or []
            want = (A @ np.append(spot, 1.0))[:3]
            return _closest(cands, [np.linalg.norm(world[c][:3, 3] - want) for c in cands],
                            [nodes[c].get("name", "") for c in cands], (source, name), taken) if cands else None

        # What the poses before this one did to each part of the model. It only matters where
        # one of them moved something that carries parts of this one.
        had: dict = {}
        for name, (bind, posed) in (earlier or {}).items() if set(earlier or {}) & set(moved_b) else ():
            k = find(name, (moved_b.get(name) or {}).get("source"), np.array(posed, float)[:3, 3], had)
            if k is not None:
                had[k] = A @ np.array(posed, float) @ np.linalg.inv(np.array(bind, float)) @ Ainv

        target, moves = {}, {}
        for name, mv in moved_b.items():
            if skip and name in skip and np.allclose(skip[name], mv["posed"], atol=1e-3):
                continue  # an earlier pose in the stack already put it there (the same clip)
            bind, posed = np.array(mv["bind"], float), np.array(mv["posed"], float)
            now = np.array(earlier[name][1], float) if had and name in earlier else bind
            k = find(name, mv.get("source"), now[:3, 3], target)
            if k is None:
                continue
            moves[k] = A @ posed @ np.linalg.inv(bind) @ Ainv      # the move, in GLB space
            target[k] = moves[k] @ world[k]

        def above(k, found):
            k = parent.get(k)
            while k is not None and k not in found:
                k = parent.get(k)
            return k

        # A part that an earlier pose only carried along makes its own move where it is now:
        # the lift fan covers of the older Constellations open on the engines that slid back
        # with the gear, not around the place those came from.
        for k in [k for k in moves if k in had]:
            p = above(k, had)
            if p is None or np.allclose(had[k], np.eye(4), atol=1e-3) or not np.allclose(had[k], had[p], atol=0.01):
                continue
            q = p if p in moves else above(p, moves)
            D = moves[q] if q is not None else np.eye(4)      # the carrier's own move in this pose
            target[k] = D @ had[p] @ np.linalg.inv(D) @ moves[k] @ np.linalg.inv(had[k]) @ world[k]

        # Most gear legs can't be posed from this export: their main mesh is skinned in
        # the game, and the bundled GLB keeps it as one rigid mesh in the down pose (only
        # small parts are split per bone). Retracted gear sits inside the hull behind its
        # doors, so those legs are hidden and only the doors and other ship parts take
        # their animated pose. Legs built from rigid parts that all follow the clip are
        # posed folded up instead.
        def gear_item(k):
            top = None
            while k is not None:
                nm = nodes[k].get("name", "")
                if GEAR_ITEM.search(nm) and not GEAR_MOUNT.search(nm):
                    top = k
                k = parent.get(k)
            return top

        def tris(k):
            m = nodes[k].get("mesh")
            if m is None or m >= len(doc.get("meshes", [])):
                return 0
            acc = doc.get("accessors", [])
            return sum(acc[p["indices"]]["count"] // 3 for p in doc["meshes"][m].get("primitives", [])
                       if isinstance(p.get("indices"), int) and p["indices"] < len(acc))

        up = A[:3, :3] @ np.array([0.0, 0.0, 1.0])

        def points(prim, corners=False):
            """The vertices a primitive draws, or its triangles' corners in order. Its position accessor's own min and max won't
            do: parts share one vertex buffer, so that box is the whole ship section's."""
            raw = np.memmap(glb, np.uint8, "r")
            raw = raw[28 + int.from_bytes(raw[12:16].tobytes(), "little"):]
            a = doc["accessors"][prim["attributes"]["POSITION"]]
            used = np.arange(a["count"]) if prim.get("indices") is None \
                else models._accessor(doc, raw, prim["indices"]).astype(np.int64).reshape(-1)
            used = used if corners else np.unique(used)
            view = doc["bufferViews"][a["bufferView"]]
            first = view.get("byteOffset", 0) + a.get("byteOffset", 0)
            at = first + used[:, None] * (view.get("byteStride") or 12) + np.arange(12)
            return raw[at].copy().view(np.float32).reshape(-1, 3).astype(float)

        def placed(k, at, corners=False):
            """The points of a part's own mesh when placed at `at`."""
            m = nodes[k].get("mesh")
            out = [points(p, corners) for p in (doc["meshes"][m].get("primitives", []) if m is not None else [])
                   if p.get("mode", 4) == 4]
            pts = np.concatenate(out) if out else np.zeros((0, 3))
            return pts @ at[:3, :3].T + at[:3, 3]

        def bend(k, new_world):
            """Give part k its vertices as its moved bones place them, and no bones."""
            nonlocal added
            raw = np.memmap(glb, np.uint8, "r")
            at = 20 + int.from_bytes(raw[12:16].tobytes(), "little")
            size, raw = int.from_bytes(raw[at:at + 4].tobytes(), "little"), raw[at + 8:]
            joints = skins[nodes[k]["skin"]].get("joints", [])
            back = np.linalg.inv(new_world[k])
            moves = np.array([back @ new_world[j] @ np.linalg.inv(world[j]) @ world[k] for j in joints])
            mesh = json.loads(json.dumps(doc["meshes"][nodes[k]["mesh"]]))

            def store(data, comp, kind, **more):
                added.extend(b"\0" * (-len(added) % 4))
                doc["bufferViews"].append({"buffer": 0, "byteOffset": size + len(added), "byteLength": data.nbytes})
                added.extend(data.tobytes())
                doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": comp,
                                         "count": len(data), "type": kind, **more})
                return len(doc["accessors"]) - 1

            for prim in mesh.get("primitives", []):
                attrs = prim["attributes"]
                if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                    continue
                every = np.arange(doc["accessors"][attrs["POSITION"]]["count"]) if prim.get("indices") is None \
                    else models._accessor(doc, raw, prim["indices"]).astype(np.int64).reshape(-1)
                used, index = np.unique(every, return_inverse=True)

                def rows(name):
                    a = doc["accessors"][attrs[name]]
                    comp = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
                    wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
                    view, each = doc["bufferViews"][a["bufferView"]], np.dtype(comp).itemsize * wide
                    first = view.get("byteOffset", 0) + a.get("byteOffset", 0)
                    return raw[first + used[:, None] * (view.get("byteStride") or each) + np.arange(each)] \
                        .copy().view(comp).reshape(-1, wide)

                weights = rows("WEIGHTS_0").astype(float)
                weights /= np.maximum(weights.sum(1, keepdims=True), 1e-9)
                move = np.einsum("vi,vijk->vjk", weights, moves[rows("JOINTS_0")])
                new = {}
                for name in attrs:
                    if name.startswith(("JOINTS_", "WEIGHTS_")):
                        continue
                    a, data = doc["accessors"][attrs[name]], rows(name)
                    more = {"normalized": True} if a.get("normalized") else {}
                    if name == "POSITION":
                        data = (np.einsum("vij,vj->vi", move[:, :3, :3], data) + move[:, :3, 3]).astype("<f4")
                        more = {"min": data.min(0).tolist(), "max": data.max(0).tolist()}
                    elif name in ("NORMAL", "TANGENT") and a["componentType"] == 5126:
                        turned = np.einsum("vij,vj->vi", move[:, :3, :3], data[:, :3])
                        data = data.copy()
                        data[:, :3] = turned / np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-9)
                    if data.nbytes % 4 or data.shape[1] * data.itemsize % 4:   # vertex data sits on 4 byte steps
                        data = np.hstack([data, np.zeros((len(data), -data.shape[1] % (4 // data.itemsize)), data.dtype)])
                        new[name] = store(data, a["componentType"], a["type"], **more)
                        doc["bufferViews"][-1]["byteStride"] = data.shape[1] * data.itemsize
                        continue
                    new[name] = store(data, a["componentType"], a["type"], **more)
                prim["attributes"] = new
                prim["indices"] = store(index.astype("<u4").reshape(-1), 5125, "SCALAR")
            doc["meshes"].append(mesh)
            nodes[k]["mesh"] = len(doc["meshes"]) - 1
            nodes[k].pop("skin", None)
            doc["buffers"][0]["byteLength"] = size + len(added)

        def leg_places(item):
            """Every mesh from item down: (part, follows the clip, where it ends up)."""
            p, out = parent.get(item), []
            todo = [(item, False, world[p] if p in world else np.eye(4))]
            while todo:
                k, follows, base = todo.pop()
                follows = follows or k in target
                at = target[k] if k in target else base @ _local(nodes[k])
                if nodes[k].get("mesh") is not None:
                    out.append((k, follows, at))
                todo += [(c, follows, at) for c in nodes[k].get("children", [])]
            return out

        def leg_parts(item):
            """The same with how low each part ends up instead of its place."""
            out = []
            for k, follows, at in leg_places(item):
                pts = placed(k, at)
                out.append((k, follows, float((pts @ up).min()) if len(pts) else None))
            return out

        def pokes_out(item, doors):
            """Does the folded leg stick out through doors that would hide it anyway?"""
            side = np.linalg.svd(up[None])[2][1:]
            turn = np.vstack([side, up]).T           # so the last axis is up
            leg = [placed(k, at) @ turn for k, _, at in leg_places(item)]
            leg = np.unique(np.concatenate(leg).round(3), axis=0) if leg else np.zeros((0, 3))
            if not len(leg) or not len(doors):
                return False
            leg = leg[:: max(1, len(leg) // 40000)]
            covered, out = _under_doors(leg, doors.reshape(-1, 3).dot(turn).reshape(-1, 3, 3))
            # A leg mostly below its doors isn't behind them: the Alpha Wolf's fill their
            # bays, with small flaps above.
            return covered > 0.8 and 0 < out < 0.05

        def crumbs(item):
            """What's left of a leg once its main mesh is hidden: small parts that end up
            clear of the big ones or reach out past them, like the Idris's hinges in midair
            under the hull and through the top of it."""
            parts = [(k, tris(k), placed(k, at), placed(k, world[k])) for k, _, at in leg_places(item) if k not in hidden_parts]
            parts = [p for p in parts if len(p[2])]
            if not parts:
                return set()
            most = max(n for _, n, *_ in parts)
            rest = np.concatenate([p[3] for p in parts])
            size = float((rest.max(0) - rest.min(0)).max())
            gap = max(0.1, 0.05 * size)
            boxes = {k: (p.min(0) - gap / 2, p.max(0) + gap / 2) for k, _, p, _ in parts}
            kept = {k for k, n, *_ in parts if n >= 0.1 * most}
            far_lo = np.min([boxes[k][0] for k in kept], axis=0)
            far_hi = np.max([boxes[k][1] for k in kept], axis=0)
            boxes = {k: (a, b) for k, (a, b) in boxes.items()
                     if k in kept or (a >= far_lo - 0.15 * size).all() and (b <= far_hi + 0.15 * size).all()}
            grew = True
            while grew:
                near = {k for k in boxes if k not in kept and any(
                    (boxes[k][0] <= boxes[o][1]).all() and (boxes[o][0] <= boxes[k][1]).all() for o in kept)}
                kept |= near
                grew = bool(near)
            return {k for k, *_ in parts} - kept

        def carries_moving(k):
            todo = list(nodes[k].get("children", []))
            while todo:
                c = todo.pop()
                if c in target:
                    return True
                todo += nodes[c].get("children", [])
            return False

        def posable(item):
            # every mesh of the leg follows the clip (the Alpha Wolf's legs are rigid
            # parts): it can be shown folded into its bay instead of hidden
            parts = leg_parts(item)
            moved = sum(tris(k) for k, follows, _ in parts if follows)
            still = sum(tris(k) for k, follows, _ in parts if not follows)
            if moved and moved >= 0.98 * (moved + still):
                return True
            # A frame the folded leg hangs from has no move of its own (the Cutter's front
            # leg). It mustn't reach below the folded parts, or it's a leg left standing.
            rest = [(k, low) for k, follows, low in parts if not follows and tris(k)]
            lows = [low for _, follows, low in parts if follows and low is not None]
            return moved > still and bool(lows) and all(
                nodes[k].get("skin") is None and carries_moving(k) and low is not None and low > min(lows) - 0.05
                for k, low in rest)

        boned, bent, hidden_parts = [], [], set()
        hidden = ({gear_item(k) for k in target} - {None}) if hide_gear else set()
        hidden = {h for h in hidden if not posable(h)}
        if hide_gear and not hidden and target and not any(gear_item(k) for k in target):
            # the clip only reached the doors (the F7A Mk I): every gear leg goes inside
            hidden = {k for k in order if gear_item(k) == k}
        # Gear that doesn't carry the ship stays out in flight (the Prowler's wing feathers).
        def stays_out(k):
            while k is not None:
                if any(nodes[k].get("name", "").lower().endswith(n) for n in stay):
                    return True
                k = parent.get(k)
            return False

        stay = [n.lower() for n in b.get("stay_out") or []]
        hidden = {h for h in hidden if not stays_out(h)}
        # A folded leg that ends clearly lower than its twin isn't in its bay: the
        # Starlifter's clip leaves the rear left leg 0.9 m lower, through its shut hatch.
        # Neither side shows then, like the legs that can't be posed.
        if hide_gear:
            lows = {k: min((low for *_, low in leg_parts(k) if low is not None), default=None)
                    for k in {gear_item(k) for k in target} - {None} - hidden}
            for k, low in lows.items():
                twin = _mirror_name(nodes[k].get("name", ""))
                pair = [t for t in lows if twin and t != k and _key(nodes[t].get("name", "")) == _key(twin)]
                if any(None not in (low, lows[t]) and lows[t] - low > 0.3 for t in pair):
                    hidden |= {k, *pair}
            # One that sticks out through its shut doors (a sliver of the Perseus's front
            # foot): the doors cover the bay, so it goes too.
            tops = [k for k in order if GEAR_DOOR.search(nodes[k].get("name", ""))]
            doors = {k: placed(k, at, True) for t in tops for k, _, at in leg_places(t)}
            doors = np.concatenate(list(doors.values())) if doors else np.zeros((0, 3))
            hidden |= {k for k in lows if k not in hidden and pokes_out(k, doors)}
        # A leg the clip doesn't reach (the Mk I Hornets' right wing gear is one solid
        # mesh with no bones) goes with its mirror on the other side.
        # The same when the other side folds up instead (the F7C Mk I).
        reached = {gear_item(k) for k in target} - {None}
        for h in list(hidden | reached if hide_gear else hidden):
            twin = _mirror_name(nodes[h].get("name", ""))
            for k in by_key.get(_key(twin), []) if twin else []:
                if gear_item(k) == k and (h in hidden or k not in reached):
                    hidden.add(k)
        # Parts hanging on bones (the Asgard's rear left leg): the clip moves the bones and
        # the parts apart, which stretched them into spikes under the ship. A part that
        # follows the clip itself goes where its own move puts it, like every other part
        # (and like the print, which has no bones). With the gear up, one that only its
        # bones move is a leg's main mesh, which can't be posed: it's hidden.
        def follows(k):
            while k is not None:
                if k in target:
                    return True
                k = parent.get(k)
            return False

        def gear_part(k):
            names = []
            while k is not None:
                names.append(nodes[k].get("name", ""))
                k = parent.get(k)
            return "door" not in names[0].lower() and any(GEAR_PART.search(n) for n in names)

        def moved_by(k):
            """The move that takes a part to its new place, its own or one from above."""
            while k is not None and k not in target:
                k = parent.get(k)
            return np.eye(4) if k is None else target[k] @ np.linalg.inv(world[k])

        def leg_top(k):
            """The top part of the landing gear that k belongs to, below the ship's mount for it."""
            top = None
            while k is not None:
                nm = nodes[k].get("name", "")
                if GEAR_PART.search(nm) and not GEAR_MOUNT.search(nm):
                    top = k
                k = parent.get(k)
            return top

        # Legs under a part that moves with the gear (the lower engines of the older
        # Constellations) go along with it, folded or not. What no clip folds there goes
        # inside: a whole leg when others on the same part do fold, and a piece of a folding
        # leg that is left standing below it.
        left_out: set = set()
        if hide_gear:
            legs_on: dict = {}      # the part that carries them -> {leg: [(piece, does it fold?)]}
            for k in order:
                if nodes[k].get("mesh") is None or not gear_part(k) or stays_out(k):
                    continue
                top = leg_top(k)
                move = np.eye(4) if top is None else moved_by(parent.get(top))
                if np.allclose(move, np.eye(4), atol=0.01):
                    continue
                mount = parent.get(top)
                legs_on.setdefault(parent.get(mount, mount), {}).setdefault(top, []).append(
                    (k, not np.allclose(moved_by(k), move, atol=0.01)))
            for legs in legs_on.values():
                if not any(folds for pieces in legs.values() for _, folds in pieces):
                    continue
                for pieces in legs.values():
                    lows = {k: pts @ up for k, _ in pieces if len(pts := placed(k, moved_by(k) @ world[k]))}
                    floor = min((lows[k].min() for k, folds in pieces if folds and k in lows), default=np.inf)
                    left_out |= {k for k, folds in pieces if not folds and k in lows and lows[k].min() < floor - 0.05}
        skins = doc.get("skins", [])
        for k in order:
            sk = nodes[k].get("skin")
            if nodes[k].get("mesh") is None or sk is None or sk >= len(skins):
                continue
            if follows(k):
                # Gear that stays in view bends with its bones: the blades of the Prowler's
                # wing feathers are one mesh over all of them. A pose that leaves the bones
                # alone keeps them for the next one.
                if not stays_out(k):
                    boned.append(k)
                elif any(j in target for j in skins[sk].get("joints", [])):
                    bent.append(k)
            elif hide_gear and gear_part(k) and any(follows(j) for j in skins[sk].get("joints", [])):
                hidden_parts.add(k)
        drop = hidden_parts | left_out
        for item in {gear_item(j) for k in hidden_parts for j in [k, *skins[nodes[k]["skin"]].get("joints", [])]} - {None}:
            drop |= crumbs(item)
        for h in hidden:
            todo = [h]
            while todo:
                k = todo.pop()
                if k in drop:
                    continue
                drop.add(k)
                todo += nodes[k].get("children", [])
        for k in drop:
            if nodes[k].pop("mesh", None) is not None:
                count += 1
            target.pop(k, None)
        for k in boned + list(hidden_parts):
            nodes[k].pop("skin", None)
        # a mesh with bone weights needs a part that has bones
        still = {nd["mesh"] for nd in nodes if nd.get("mesh") is not None and "skin" in nd}
        for m in {nodes[k]["mesh"] for k in boned if nodes[k].get("mesh") is not None} - still:
            for p in doc["meshes"][m].get("primitives", []):
                for a in [a for a in p.get("attributes", {}) if a.startswith(("JOINTS_", "WEIGHTS_"))]:
                    del p["attributes"][a]
        new_world = {}
        for k in order:
            p = parent.get(k)
            pw = new_world[p] if p in new_world else np.eye(4)
            if k in target:
                new_world[k] = target[k]
                L = np.linalg.inv(pw) @ target[k]
                nd = nodes[k]
                for f in ("translation", "rotation", "scale"):
                    nd.pop(f, None)
                nd["matrix"] = [float(v) for v in L.T.reshape(-1)]
                count += 1
            else:
                new_world[k] = pw @ _local(nodes[k])
        for k in bent:
            if nodes[k].get("mesh") is not None and all(j in new_world for j in skins[nodes[k]["skin"]]["joints"]):
                bend(k, new_world)
        return count > 0

    if models._edit_glb_json(out, edit) and added:
        models._append_bin(out, bytes(added))
    log(f"{'landing gear up' if hide_gear else 'pose'}: {count} parts moved")
    return count


def _pose_current(install: Install, asset: dict, kind: str) -> bool:
    """Whether the cached pose for kind is from this POSE_VERSION (a missing cache counts
    as current: there is nothing stale to throw away)."""
    try:
        return json.loads(_pose_path(install, asset, kind).read_text(encoding="utf-8")).get("version") == POSE_VERSION
    except FileNotFoundError:
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def blender_available(settings: dict) -> bool:
    try:
        tools.find("blender", settings)
        return True
    except (tools.ToolError, OSError, KeyError, TypeError):
        return False


def _shape_known(install: Install, asset: dict, kind: str) -> bool:
    try:
        return _pose_path(install, asset, kind).exists() and _pose_current(install, asset, kind)
    except (AttributeError, TypeError, OSError):
        return False


def has_shape(install: Install, asset: dict, kind: str) -> bool:
    """Whether a worked-out pose of this kind exists and moves something."""
    try:
        data = json.loads(_pose_path(install, asset, kind).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return data.get("version") == POSE_VERSION and bool((data.get("blender") or {}).get("objects"))


def _known(install: Install, asset: dict, kind: str) -> dict:
    """What Blender said about a pose that has been worked out, or {}."""
    try:
        return json.loads(_pose_path(install, asset, kind).read_text(encoding="utf-8")).get("blender") or {}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _moves(install: Install, asset: dict, kind: str) -> dict:
    return _known(install, asset, kind).get("objects") or {}


def _turret_doors(install: Install, asset: dict) -> set[str]:
    """The parts of the closed-doors pose that are doors over a turret."""
    return set(_known(install, asset, "closed").get("turret_doors") or [])


def _without(pose: dict, names: set[str]) -> dict:
    """The pose with these parts left as they are."""
    if not names:
        return pose
    b = pose["blender"]
    return {**pose, "blender": {**b, "objects": {n: o for n, o in b["objects"].items() if n not in names}}}


def exported_gear_up(install: Install, asset: dict) -> bool:
    """Whether the ship's export has its gear up: its landed shape puts the gear down, and
    raising the gear wouldn't lift the legs any further."""
    try:
        data = json.loads(_pose_path(install, asset, "landed").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    b = data.get("blender") or {}
    return data.get("version") == POSE_VERSION and bool(b.get("gear_down")) and not b.get("legs_lift")


def landed_unknown(install: Install, asset: dict) -> bool:
    """True until the ship's landed shape has been worked out (with this POSE_VERSION)."""
    try:
        return not (_pose_path(install, asset, "landed").exists() and _pose_current(install, asset, "landed"))
    except (AttributeError, TypeError, OSError):
        return False


def has_landed_shape(install: Install, asset: dict) -> bool:
    """Whether the ship's landed shape is known and differs from its export (worked out
    with its gear pose, so no Blender run is needed to answer)."""
    try:
        data = json.loads(_pose_path(install, asset, "landed").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return data.get("version") == POSE_VERSION and bool((data.get("blender") or {}).get("objects"))


def posed_glb(install: Install, settings: dict, asset: dict, variant: str, gear_up: bool = False,
              weapons: str | None = None, log=print, vtol: bool = False, flight: bool = False,
              fins: bool = False) -> Path:
    """The ship's model for `variant` with the gear up, the weapons "out" or "in", the
    thrusters in VTOL mode and/or flight mode, or a bomb's or missile's stabilizers out
    (cached; stacked in that order). With the
    gear down, ships that change shape on the ground (the Eclipse and Stingray fold their
    wings, the Stingray and Mole are exported gear up) get that shape: it's worked out the
    first time the ship is shown, when Blender is installed."""
    glb = models.glb_for(install, settings, asset, variant, log=log)
    try:
        landed_known = _pose_path(install, asset, "landed").exists() and _pose_current(install, asset, "landed")
    except (AttributeError, TypeError, OSError):
        landed_known = False
    vehicle = not is_ordnance(asset)  # bombs and missiles have no gear, wings or doors
    if vehicle and blender_available(settings):
        for shape in ("landed", "closed"):
            if shape == "landed" and landed_known or shape == "closed" and _shape_known(install, asset, "closed"):
                continue
            try:  # once per ship: does it look different on the ground, or with its doors shut?
                pose_for(install, settings, asset, log, kind=shape)
            except (NoPose, tools.ToolError):
                pass
    landed = vehicle and not gear_up and has_landed_shape(install, asset)
    closed = vehicle and has_shape(install, asset, "closed")
    # a ship exported gear up already shows its gear up: the Reclaimer's clips start from
    # a rest pose with the legs half down, so posing them "up" would lower them
    gear_up = gear_up and not exported_gear_up(install, asset)
    kinds = (["closed"] if closed else []) + (["gear"] if gear_up else []) + (["landed"] if landed else []) \
        + ([f"weapons_{weapons}"] if weapons in ("out", "in") else []) + (["vtol"] if vtol else []) + (["flight"] if flight else []) \
        + (["fins"] if fins else [])
    moved_before: dict = {}   # Blender object -> where an earlier pose in the stack left it
    earlier: dict = {}        # and the same with where it was in the export
    # the hull doors over a turret are shut like the others, but open with the weapons out
    open_doors = _turret_doors(install, asset) if closed and weapons == "out" else set()
    if open_doors and not set(_moves(install, asset, "closed")) - open_doors:
        kinds.remove("closed")
    for kind in kinds:
        leave = open_doors if kind == "closed" else set()
        out = glb.with_name(glb.name[:-4] + f".{KINDS[kind][1]}{'_wout' if leave else ''}.glb")
        pose = None
        # one writer per file: the viewer, the peg preview and a print can ask for the
        # same pose at once, and Windows won't replace a file another job has open
        with models._lock(str(out)):
            try:
                if out.exists() and (not _pose_current(install, asset, kind)
                                     or _pose_path(install, asset, kind).stat().st_mtime > out.stat().st_mtime):
                    out.unlink(missing_ok=True)  # worked out by older pose rules, or again since
            except (OSError, AttributeError, TypeError):
                pass
            if not (out.exists() and out.stat().st_mtime >= glb.stat().st_mtime):
                try:
                    pose = _without(pose_for(install, settings, asset, log, kind=kind), leave)
                    moves = pose["blender"].get("objects") or {}
                    if moves and all(name in moved_before and np.allclose(moved_before[name], mv["posed"], atol=0.02)
                                     for name, mv in moves.items()):
                        continue  # an earlier pose did all of it (the Prowler's VTOL with its gear up)
                    tmp = out.with_name(out.name + f".{os.getpid()}.{threading.get_ident()}.part")
                    n = apply_pose(glb, tmp, pose, log, hide_gear=kind == "gear", skip=moved_before,
                                   earlier=earlier)
                    if n == 0:
                        tmp.unlink(missing_ok=True)
                        raise NoPose(f"none of the {KINDS[kind][2]} parts were found in the model")
                    if kind == "weapons_out":
                        itemclips.open_items(tmp, install, settings, asset, log)
                except (NoPose, tools.ToolError) as e:
                    if kind == "gear" and exported_gear_up(install, asset):
                        continue  # the export already has the gear up (Reclaimer, Stingray)
                    if kind in ("landed", "closed"):  # extras: the plain model will do
                        log(f"landed shape skipped: {e}")
                        continue
                    if isinstance(e, NoPose):
                        e.kind = kind
                    raise
                models.replace_file(tmp, out)
                try:  # a borrowed clip can leave a gear piece hanging off the hull
                    models.fix_floating_parts(out, log)
                except Exception as e:  # noqa: BLE001
                    log(f"floating parts check skipped: {e}")
        try:
            pose = pose or _without(pose_for(install, settings, asset, lambda *_: None, kind=kind), leave)
            for name, mv in (pose["blender"].get("objects") or {}).items():
                moved_before[name] = mv["posed"]
                earlier[name] = (mv["bind"], mv["posed"])
        except (NoPose, tools.ToolError, KeyError, TypeError):
            pass
        glb = out
    return glb


def gearup_glb(install: Install, settings: dict, asset: dict, variant: str, log=print) -> Path:
    """The ship's model for `variant` with the landing gear up (cached)."""
    return posed_glb(install, settings, asset, variant, gear_up=True, log=log)
