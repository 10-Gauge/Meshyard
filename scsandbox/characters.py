"""Character builder: assemble a body, head and chosen armor/clothing pieces into one
model for previewing and printing.

Every wearable item in the index lists its worn mesh (.skin) for the male and the
female body. StarBreaker's `skin export` writes those in the shared bind pose of the
body skeleton, so the pieces line up by simply being placed together (cgf-converter
decodes these newer meshes with per-file offsets, so it isn't used here).
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

from . import backpack, catalog, models, skinpaint, tools, undercloth, wearpaint
from .installs import Install

BODIES = {
    # folders: the body's own meshes, and shared head meshes (hair, beards) made for it
    "male": {"folders": ("/male_v7/", "/sc/male/"), "body": "Objects/Characters/Human/male_v7/body/m_body.skin"},
    "female": {"folders": ("/female_v2/", "/sc/female/"), "body": "Objects/Characters/Human/female_v2/body/f_body.skin"},
}

# slot -> (label, index subcategory patterns for SQL LIKE). Order = drawing order in the UI.
SLOTS = {
    "undersuit": ("Undersuit", ["characters/human/armor/pu_armor/undersuit"]),
    "suit": ("Full suit (one piece)", ["characters/human/armor/pu_armor/bespokesuit"]),
    "helmet": ("Helmet", ["characters/human/starwear/helmet/%"]),
    "core": ("Torso armor", ["characters/human/armor/pu_armor/%/core"]),
    "arms": ("Arm armor", ["characters/human/armor/pu_armor/%/arms"]),
    "legs": ("Leg armor", ["characters/human/armor/pu_armor/%/legs"]),
    "backpack": ("Backpack", ["characters/human/armor/pu_armor/%backpack", "characters/human/starwear/bag%",
                              "characters/human/clothing/pu_clothing/clothing_backpack"]),
    "torso": ("Shirt / jacket", ["characters/human/clothing/pu_clothing/clothing_torso0",
                                  "characters/human/clothing/pu_clothing/clothing_torso1"]),
    "pants": ("Pants", ["characters/human/clothing/pu_clothing/clothing_legs"]),
    "feet": ("Shoes", ["characters/human/clothing/pu_clothing/clothing_feet"]),
    "hands": ("Gloves", ["characters/human/clothing/pu_clothing/clothing_hands"]),
    "hat": ("Hat", ["characters/human/clothing/pu_clothing/clothing_hats"]),
    "hair": ("Hair", ["characters/human/head/shared/hair"]),
}
SOFT = ("torso", "pants")      # clothes that give way where one is worn over the other
_SKIP = re.compile(r"(?i)fp_visor|_prop\b|_prop\.|_lod\d|/crate")


def worn_skins(asset: dict, body: str) -> list[str]:
    """The worn .skin meshes of an item for the given body (first-person visors,
    dropped-item props and loot crates left out)."""
    folders = BODIES[body]["folders"]
    out = []
    for g in json.loads(asset.get("geometry") or "[]"):
        p = g.replace("\\", "/")
        if p.lower().endswith(".skin") and any(f in p.lower() for f in folders) and not _SKIP.search(p):
            if p not in out:
                out.append(p)
    return out


def _shapes(slot: str, asset: dict, body: str) -> list[str]:
    """What an item of this slot looks like on this body: worn meshes, or a pack's stiff one."""
    return backpack.meshes(asset) if slot == "backpack" else worn_skins(asset, body)


def items(con, slot: str, body: str, q: str = "", limit: int = 400, install: Install | None = None,
          on: int | None = None) -> list[dict]:
    """Items for a slot that have a worn mesh for this body, by name. on: the torso armor or
    suit that is picked, for the backpacks that fit it."""
    if slot not in SLOTS:
        raise LookupError(f"unknown slot {slot}")
    pats = SLOTS[slot][1]
    where = " or ".join("subcategory like ?" for _ in pats)
    args = list(pats)
    sql = f"select * from assets where kind='entity' and ({where})"
    if q:
        sql += " and (name like ? or record like ?)"
        args += [f"%{q}%", f"%{q}%"]
    sql += " order by name"
    out, seen = [], set()
    found = [dict(row) for row in con.execute(sql, args)]
    torso = catalog.get(con, int(on)) if on and install and slot == "backpack" else None
    if torso:
        fits = backpack.fitting(catalog.build_dir(install), torso, found)
        found = [a for a in found if a["id"] in fits]
    for a in found:
        if "UNINITIALIZED" in (a.get("name") or "") or not _shapes(slot, a, body):
            continue
        key = (a["name"], tuple(_shapes(slot, a, body)))
        if key in seen:  # color variants that share the same mesh and name
            continue
        seen.add(key)
        out.append({"id": a["id"], "name": a["name"], "record": a["record"]})
        if len(out) >= limit:
            break
    return out


def heads(install: Install, settings: dict, body: str) -> list[dict]:
    """Faces to put on a bare head: the game's heads made for this body."""
    cache = catalog.build_dir(install) / f"heads_{body}.json"
    if cache.exists():
        found = json.loads(cache.read_text(encoding="utf-8"))
        if found:
            return found
    listing = tools.run(settings, "list_files", install,
                        filter=f"Data/Objects/Characters/Human/heads/{body}/**/*_head.skinm")
    out, seen = [], set()
    for line in listing.splitlines():
        p = line.split("\t")[0].strip().replace("\\", "/")
        if not p.lower().endswith("_t1_head.skinm"):
            continue
        name = Path(p).stem.replace("_t1_head", "")
        if name in seen:
            continue
        seen.add(name)
        label = re.sub(r"(?i)^(female|male)(\d+)$", lambda m: f"{m.group(1).title()} {m.group(2)}", name)
        label = re.sub(r"(?i)^(fe)?male_?archetype_?v?0*", "Archetype ", label).replace("_", " ")
        out.append({"id": p[:-1].removeprefix("Data/"), "name": label})  # .skinm -> .skin
    out.sort(key=lambda h: h["name"])
    if out:
        cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def _skin_file(install: Install, skin: str) -> Path:
    rel = skin.replace("\\", "/").removeprefix("Data/")
    return models.models_dir(install) / "skins" / (re.sub(r"[^A-Za-z0-9._-]+", "_", rel)[:150] + ".glb")


def export_skin(install: Install, settings: dict, skin: str, log=print) -> Path:
    """One worn mesh as GLB in the body's bind pose (cached per build)."""
    rel, out = skin.replace("\\", "/").removeprefix("Data/"), _skin_file(install, skin)
    out.parent.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return out
    # StarBreaker matches a substring of the archive path, which uses backslashes
    name = ("Data/" + rel + "m").replace("/", "\\")
    log(f"exporting {Path(rel).name}")
    tools.run(settings, "export_skin", install, name=name, out=str(out))
    if not out.exists():
        raise tools.ToolError(f"StarBreaker wrote no file for {rel}")
    return out


def _load_skin(glb: Path):
    """A worn mesh with only the points its triangles use: the exports list every point once
    for each part, 360,000 for the 11,000 of a body. metadata["points"]: (which of the file's
    points these are, how many it has)."""
    m = trimesh.load(str(glb), force="mesh")
    total, used = len(m.vertices), np.flatnonzero(m.referenced_vertices)
    m.remove_unreferenced_vertices()
    m.metadata["points"] = used, total
    return m


def _worn_mesh(install, settings, skin: str, log):
    """_load_skin() of a worn mesh, its points kept: reading them all again takes a while."""
    glb = export_skin(install, settings, skin, log)

    def make():
        m = _load_skin(glb)
        return np.array(m.vertices), np.array(m.faces), m.metadata["points"]
    st = glb.stat()
    v, f, points = _keep(install, "mesh", (glb.name, st.st_size, st.st_mtime_ns), make)
    return trimesh.Trimesh(v, f, process=False, metadata={"points": points})


def export_rig(install: Install, settings: dict, skin: str, log=print):
    """Skeleton + skin weights for a worn mesh (cgf-converter's export), or None."""
    from . import rig
    rel = skin.replace("\\", "/").removeprefix("Data/")
    out = models.models_dir(install) / "skins" / (re.sub(r"[^A-Za-z0-9._-]+", "_", rel)[:150] + ".rig.glb")
    if not (out.exists() and out.stat().st_size > 0):
        try:
            models._convert_raw(install, settings, rel, out, extracted=True)
        except tools.ToolError as e:
            log(f"  no skeleton for {Path(rel).name}: {str(e)[-150:]}")
            return None
    try:
        return rig.Rig(out)
    except Exception as e:  # no skin in the export
        log(f"  no skeleton for {Path(rel).name}: {e}")
        return None


def weapons(con, q: str = "", limit: int = 400) -> list[dict]:
    """Weapons for posed figures: rifles, SMGs, shotguns, snipers, LMGs, launchers,
    railgun, HMG and pistols."""
    sql = ("select id, name, record from assets where kind='entity' and subcategory='weapons/fps_weapons' "
           "and name not like '%UNINITIALIZED%'")
    args = []
    if q:
        sql += " and (name like ? or record like ?)"
        args += [f"%{q}%", f"%{q}%"]
    out = []
    for r in con.execute(sql + " order by name", args):
        kind = (re.match(r"[a-z]+_([a-z]+)_", (r["record"] or "").lower()) or [None, ""])[1]
        if kind in ("rifle", "smg", "shotgun", "sniper", "lmg", "hmg", "glauncher", "special", "crossbow", "pistol"):
            out.append({"id": r["id"], "name": r["name"], "record": r["record"]})
            if len(out) >= limit:
                break
    return out


def _magazine(install, settings, con, weapon_glb, log):
    """The weapon's loaded magazine exported on its own (glb path), or None."""
    import trimesh

    from . import rig
    try:
        sc = trimesh.load(str(weapon_glb), force="scene")
        if "magAttach" not in sc.graph.nodes:
            return None
        sub = rig._subtree(sc, "magAttach")
    except Exception:
        return None
    geo = set(sc.graph.nodes_geometry)
    # the magazine's own entity node is named after its record; else match its mesh file
    rows = [con.execute("SELECT id FROM assets WHERE record = ? COLLATE NOCASE AND subcategory LIKE "
                        "'weapons/magazines%' LIMIT 1", (n,)).fetchone() for n in sorted(sub - geo)]
    for n in sorted(sub & geo):
        geom = re.sub(r"_[0-9a-f]{6}$", "", n).replace("_", r"\_")
        rows.append(con.execute("SELECT id FROM assets WHERE subcategory LIKE 'weapons/magazines%' "
                                r"AND geometry LIKE ? ESCAPE '\' LIMIT 1", (f"%/{geom}.cgf%",)).fetchone())
    for row in rows:
        if row:
            a = catalog.get(con, row[0])
            try:
                return models.glb_for(install, settings, a, "print", log=log)
            except Exception as e:
                log(f"  magazine export failed: {str(e)[-200:]}")
                return None
    return None


def base_weapon(con, record: str) -> dict | None:
    """The base gun a variant belongs to (behr_rifle_ballistic_01 for
    behr_rifle_ballistic_01_store01): its own record if there is one, else the
    shortest-named record of the family."""
    m = re.match(r"([a-z0-9]+_[a-z]+_[a-z]+_\d+)", (record or "").lower())
    if not m:
        return None
    row = con.execute("SELECT id FROM assets WHERE kind='entity' AND subcategory='weapons/fps_weapons' "
                      "AND (record = ? COLLATE NOCASE OR record LIKE ? ESCAPE '\\') "
                      "ORDER BY length(record), record LIMIT 1",
                      (m.group(1), m.group(1).replace("_", "\\_") + "\\_%")).fetchone()
    return catalog.get(con, row[0]) if row else None


def weapon_kind(install: Install, asset: dict) -> str:
    """How the game handles the weapon (rig.KINDS), from its record's equipCategory, else
    from its name."""
    try:
        path = catalog.build_dir(install) / "records" / asset["record_path"]
        m = re.search(r'"equipCategory":\s*"(\w+)"', path.read_text(encoding="utf-8"))
        cat = m.group(1).lower() if m else ""
    except (OSError, KeyError, TypeError):
        cat = ""
    kind = {"stocked": "stocked", "pistol": "pistol", "shouldered": "shouldered", "heavyhip": "heavy"}.get(cat)
    if kind:
        return kind
    name = (asset.get("record") or "").lower()
    return ("pistol" if "_pistol_" in name else "heavy" if "_hmg_" in name
            else "shouldered" if "_special_" in name else "stocked")


# The game's skeleton (its .chrparams lists the animation databases) and the stance
# databases used for posing, per body.
SKELETONS = {"male": "Objects/Characters/Human/male_v7/export/bhm_skeleton_v7.chrparams",
             "female": "Objects/Characters/Human/female_v2/export/bhf_skeleton_v2.chrparams"}
STANCE_DBAS = ("weapons/stocked/locomotion/stand.dba", "weapons/stocked/locomotion/crouch.dba",
               "weapons/stocked/locomotion/stand/relaxed.dba",
               "weapons/pistol/locomotion/stand.dba", "weapons/pistol/locomotion/crouch.dba",
               "weapons/shouldered/locomotion/stand.dba", "weapons/shouldered/locomotion/crouch.dba",
               "weapons/no_weapon/locomotion/stand.dba", "weapons/no_weapon/locomotion/crouch.dba")
STANCES_VERSION = 3


def stance_clips(install: Install, settings: dict, body: str, log=print):
    """The game's stance animations baked onto the body skeleton (rig.Clips), or None.
    cgf-converter reads the .dba databases the skeleton's .chrparams points to when the
    file sits next to the body skin; built once per game build."""
    from . import rig
    out = models.models_dir(install) / "skins" / f"{body}_stances_v{STANCES_VERSION}.glb"
    if not (out.exists() and out.stat().st_size > 0):
        try:
            work = catalog.build_dir(install) / "stances" / body
            skin = BODIES[body]["body"]
            folder = BODIES[body]["folders"][0].strip("/")
            anims = f"Data/Animations/Characters/Human/{folder}"
            log("reading the game's stance animations (first time only)")
            want = "|".join([tools.any_case(f"Data/{skin}") + "m?", *(tools.any_case(p) for p in (
                f"Data/{SKELETONS[body]}", *(f"{anims}/{d}" for d in STANCE_DBAS)))])
            tools.run(settings, "extract_many", install, out=str(work), regex=f"(?i)(?:{want})$")
            data = models._find_case_insensitive(work, "Data")
            src = models._find_case_insensitive(work, "Data/" + skin)
            params = models._find_case_insensitive(work, "Data/" + SKELETONS[body])
            if data is None or src is None or params is None:
                raise tools.ToolError("the skeleton or body files were not found in the game archive")
            (src.parent / (src.stem + ".chrparams")).write_bytes(params.read_bytes())
            conv = work / "out"
            conv.mkdir(exist_ok=True)
            tools.run(settings, "convert_animated", None, tool="cgf_converter",
                      input=str(src), objectdir=str(data), out=str(conv))
            glbs = sorted(conv.rglob("*.glb"), key=lambda q: q.stat().st_mtime, reverse=True)
            if not glbs:
                raise tools.ToolError("cgf-converter wrote no file")
            out.parent.mkdir(parents=True, exist_ok=True)   # no skins folder yet on a fresh install
            glbs[0].replace(out)
        except (tools.ToolError, OSError) as e:
            log(f"  game stances unavailable, using built-in ones: {str(e)[-200:]}")
            return None
    try:
        clips = _keep(install, "stances", (out.name, out.stat().st_size), lambda: rig.Stances(rig.Clips(out)))
        return clips if clips.by_name else None
    except Exception as e:
        log(f"  game stances unreadable, using built-in ones: {e}")
        return None


def _pose_meshes(install, settings, con, body, meshes, pose, weapon_id, log, rest_body=None, items=None, pack=None):
    """Pose the assembled pieces (in place) and return the placed weapon mesh or None.
    pack: a Pack to put on the posed back."""
    from scipy.spatial import cKDTree

    from . import rig
    labels = [l for l, _, _ in meshes]
    body_rig = export_rig(install, settings, BODIES[body]["body"], log)
    if body_rig is None:
        raise tools.ToolError("could not read the body skeleton, so the figure can't be posed")
    allv = np.vstack([m.vertices for _, _, m in meshes])
    torso = allv[(allv[:, 1] > 1.1) & (allv[:, 1] < 1.45) & (np.abs(allv[:, 0]) < 0.15)]
    back_z = float(torso[:, 2].max()) if len(torso) else 0.15
    weapon = None
    if weapon_id:
        a = catalog.get(con, int(weapon_id))
        if not a:
            raise LookupError(f"weapon {weapon_id} not found")
        log(f"weapon: {a['name']}")
        wpath = models.glb_for(install, settings, a, "print", log=log)
        base = base_weapon(con, a["record"]) or a
        kind = weapon_kind(install, base)
        log(f"  held as: {kind}")
        weapon = rig.Weapon(wpath, female=(body == "female"), mag=_magazine(install, settings, con, wpath, log),
                            kind=kind)
        if base["record"] != a["record"]:
            # a skin/store variant: held exactly like its base gun
            try:
                bpath = models.glb_for(install, settings, base, "print", log=log)
                weapon.adopt(rig.Weapon(bpath, female=(body == "female"), kind=kind))
                log(f"  grip from the base gun: {base['name']}")
            except Exception as e:
                log(f"  base gun unavailable, using this model's own points: {str(e)[-150:]}")
    clips = stance_clips(install, settings, body, log)
    D, M_w = rig.build_pose(body_rig, pose, weapon, back_z, clips=clips)
    # (rest_body: its points before what is under clothes was tucked in)
    # weights are borrowed from the nearest point of the body *at rest*: the body is
    # posed first, and matching against its posed shape put an unrigged undersuit's
    # gloves on the hips
    if rest_body is None:
        rest_body = next(m for l, _, m in meshes if l == "body").vertices.copy()
    body_tree, rigged = None, []
    tools.side_by_side([lambda s=s: export_rig(install, settings, s, lambda *_: None) for l, s, _ in meshes
                        if l != "body" and not _skin_file(install, s).with_suffix(".rig.glb").exists()])
    for label, skin, m in meshes:
        r = body_rig if label == "body" else export_rig(install, settings, skin, log)
        rows = _rows(m, r.count) if r is not None else None
        if rows is not None:
            rigged.append((np.array(m.vertices), r.J[rows], r.W[rows], r))
        else:  # weights from the nearest point of the body
            if body_tree is None:
                body_tree = cKDTree(rest_body)
            _, nn = body_tree.query(m.vertices, workers=-1)
            rigged.append((np.array(m.vertices), body_rig.J[nn], body_rig.W[nn], body_rig))
            log(f"  {label}: weights borrowed from the body")

    def posed(D):
        return [rig.skin(v, J, W, r.names, D if r is body_rig else rig.expand(D, r, body_rig.parent))
                for v, J, W, r in rigged]
    points = posed(D)
    if weapon is None and pose.endswith("_kneel"):
        # boots and knee pads differ in thickness: kneel again until the knee, the toes
        # behind and the sole in front rest on the same ground
        knee, toes = rig.KNEE_M, 0.0
        for _ in range(4):
            sole, low_knee, low_toes = rig.touching(body_rig, D, np.vstack(points))
            if max(abs(low_knee - sole), abs(low_toes - sole)) < 0.001:
                break
            knee, toes = knee + sole - low_knee, toes + sole - low_toes
            D, _ = rig.build_pose(body_rig, pose, None, back_z, clips=clips, knee=knee, toes=toes)
            points = posed(D)
    for (_, _, m), v in zip(meshes, points):
        m.vertices = v
    if pose.endswith("_kneel") and items:
        undercloth.hang(meshes, items, {l for l in items if l.split("_")[0] in SOFT}, [v for v, _, _, _ in rigged],
                        [lambda at, J=J, W=W, r=r: rig.turns(J[at], W[at], r.names, D if r is body_rig else
                                                             rig.expand(D, r, body_rig.parent)) for _, J, W, r in rigged])
    if pack:
        pack.put_on(rig.expand(D, pack.rig, body_rig.parent), meshes)
    if weapon is None:
        return None
    w = weapon.mesh.copy()
    if pack and pose == "relaxed" and weapon.kind != "pistol":
        place = pack.place_for(models._record(install, a), wpath)
        if place is not None:
            w.apply_transform(place)
            w.apply_translation(backpack.onto(w.vertices, pack.now()))
            return w
    w.apply_transform(M_w)
    if pose == "relaxed" and weapon.kind != "pistol":
        _rest_on_back(w, np.vstack([m.vertices for _, _, m in meshes]))
    return w


def _tuck_under(install, settings, meshes, worn_items: dict, painted: dict, log) -> tuple[list, dict]:
    """Keep skin under what is worn over it, and leave out what the game hides of a shirt
    under a jacket (in painted too). Returns what undercloth.settle() needs at the end, after
    any posing."""
    before = {k: undercloth._triangles(m).mean(axis=1) for k, (_, _, m) in enumerate(meshes)}
    try:
        items = {label: undercloth.covers(models._record(install, a)) for label, a in worn_items.items()}
        zones = {k: undercloth.mesh_zones(install, settings, skin)
                 for k, (label, skin, _) in enumerate(meshes) if label == "body" or items.get(label)} if any(items.values()) else {}
        under, gone = undercloth.tuck_once(models.models_dir(install) / "skins", meshes, zones, items,
                                           {l for l in items if l.split("_")[0] in SOFT})
    except (tools.ToolError, OSError, ValueError, IndexError) as e:
        log(f"  could not tell what lies under the clothes: {str(e)[-150:]}")
        return [], {}
    for label in {meshes[k][0] for k in gone} & painted.keys():
        painted[label] = _without([(before[k], gone.get(k)) for k, (l, _, _) in enumerate(meshes) if l == label], painted[label])
    if under or gone:
        log(f"  tucked in {sum(len(u.faces) for u in under):,} triangles under clothes, "
            f"left out {sum(int(g.sum()) for g in gone.values()):,}")
    return under, items


def _without(faces: list[tuple], parts: list[tuple]) -> list[tuple]:
    """Painted parts without the triangles that are gone from the worn mesh. faces: (the
    middles of its triangles, which of them are gone or None) for each of its meshes."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.concatenate([c for c, _ in faces]))
    away = np.concatenate([np.zeros(len(c), bool) if g is None else g for c, g in faces])
    out = []
    ends = np.cumsum([len(part.faces) for part, _ in parts])[:-1]
    near = tree.query(np.vstack([part.triangles_center for part, _ in parts]), workers=-1)
    for (part, nn), d, i in zip(parts, *(np.split(x, ends) for x in near)):
        keep = ~(away[i] & (d < MATCH_M))
        if keep.all():
            out.append((part, nn))
        elif keep.any():
            used = np.unique(np.asarray(part.faces)[keep])
            normals = np.array(part.vertex_normals)[used]
            part.update_faces(keep)
            part.remove_unreferenced_vertices()
            skinpaint.set_normals(part, normals)
            out.append((part, nn[used]))
    return out


def _stacked(meshes, label: str) -> tuple[np.ndarray, np.ndarray]:
    """The points and triangles of all the plain meshes of a label, as match_worn counts them."""
    vs, fs, n = [], [], 0
    for l, _, m in meshes:
        if l == label:
            vs.append(np.asarray(m.vertices))
            fs.append(np.asarray(m.faces) + n)
            n += len(m.vertices)
    return np.vstack(vs), np.vstack(fs)


def _rows(m, count: int) -> np.ndarray | None:
    """Which of the skeleton export's points each point of a mesh is, or None when they are
    not the same points. The mesh's file has them once, or once for each part (the eyes)."""
    used, total = m.metadata.get("points") or (np.arange(len(m.vertices)), len(m.vertices))
    if not count or not total or total % count or len(used) != len(m.vertices):
        return None
    rows = used % count
    if total > count:
        v, first = np.asarray(m.vertices), np.unique(rows, return_index=True)
        same = first[1][np.searchsorted(first[0], rows)]
        if not np.allclose(v, v[same], atol=1e-5):
            return None
    return rows


def _rest_on_back(w, body_v, overlap=0.004):
    """Slide the slung weapon (+Z is behind the figure here) forward until it touches
    the back, sinking in slightly so the print joins it to the figure."""
    from scipy.spatial import cKDTree
    behind = body_v[body_v[:, 2] > w.vertices[:, 2].min() - 0.3]
    if not len(behind):
        return
    tree = cKDTree(behind[:, :2])

    def gaps():
        pts = w.vertices[::max(1, len(w.vertices) // 20000)]
        hits = tree.query_ball_point(pts[:, :2], r=0.008, workers=-1)
        return np.array([(p[1], p[2] - behind[h, 2].max()) for p, h in zip(pts, hits) if h])

    g = gaps()
    if not len(g):
        return
    # a long gun touching only at the hips stands off the shoulder blades: tilt it about
    # its lower contact until its top lies against the back as well
    lo, hi = np.percentile(g[:, 0], [20, 80])
    if hi - lo > 0.15:
        bot, top = g[g[:, 0] <= lo], g[g[:, 0] >= hi]
        b = bot[np.argmin(bot[:, 1])]
        t = top[np.argmin(top[:, 1])]
        ang = math.atan2(t[1] - b[1], t[0] - b[0])
        if abs(ang) < math.radians(25):
            c, s = math.cos(-ang), math.sin(-ang)
            y, z = w.vertices[:, 1] - b[0], w.vertices[:, 2]
            zc = float(np.median(w.vertices[:, 2]))
            w.vertices[:, 1], w.vertices[:, 2] = b[0] + c * y - s * (z - zc), zc + s * y + c * (z - zc)
            g = gaps()
            if not len(g):
                return
    w.vertices[:, 2] -= g[:, 1].min() + overlap


class Pack:
    """A backpack on a figure. at: where its model goes, known once the figure is posed."""

    def __init__(self, install, settings, asset: dict, torso: dict, body: str, log):
        self.record, self.asset = models._record(install, asset), asset
        worn_on = models._record(install, torso)
        self.port = backpack.port_for(self.record, worn_on)
        if self.port is None:
            raise LookupError(backpack.why_not(self.record, asset["name"], worn_on, torso["name"]))
        rigs = (export_rig(install, settings, s, log) for s in worn_skins(torso, body))
        self.rig = next((r for r in rigs if r is not None and self.port["bone"] in r.rest), None)
        self.glb = export_worn(install, settings, asset, body, log, stiff=True)
        if self.rig is None or self.glb is None:
            raise tools.ToolError(f"could not put {asset['name']} on {torso['name']}: "
                                  + ("its model can't be read" if self.glb is None else "no bone for it"))
        self.parts, self.at = _worn_parts(self.glb), np.eye(4)
        if not self.parts:
            raise tools.ToolError(f"the model of {asset['name']} can't be read")

    def now(self) -> np.ndarray:
        return trimesh.transform_points(np.vstack([p.vertices for p in self.parts]), self.at)

    def put_on(self, moved: dict, meshes: list) -> None:
        """Hang it on its bone, moved like this, and let it reach the back."""
        bone = self.port["bone"]
        self.at = backpack.on_bone(self.glb, moved.get(bone, np.eye(4)) @ self.rig.rest[bone], self.port["point"])
        # the models lie on their back: up in the file is away from the one who wears it
        step = backpack.into_back(self.now(), np.vstack([m.vertices for _, _, m in meshes]), self.at[:3, 1])
        self.at[:3, 3] += step

    def place_for(self, weapon: dict, glb: Path) -> np.ndarray | None:
        """Where a long gun hangs on this pack, or None."""
        about = backpack._about(weapon)
        at = backpack.points(self.glb)[1]
        for p in sorted(backpack.ports(self.record, (about.get("Type"),)), key=lambda p: p["bone"]):
            if p["least"] <= (about.get("Size") or 0) <= p["most"] and p["bone"].lower() in at:
                place = backpack.on_point(glb, p["point"], self.at @ at[p["bone"].lower()])
                if place is not None:
                    return place
        return None


_last_dressed: tuple[str, bytes] | None = None


def _dressed(install, settings, body: str, head: str | None, pieces: list, worn_items: dict, log) -> tuple:
    """A figure up to its pose: (meshes, painted parts by label, their looks, their smooth and
    own normals, the body's points, what lies under clothes, what each item covers). The
    last one is kept: another pose of the same outfit starts from here."""
    global _last_dressed
    key = repr((str(models.models_dir(install)), body, pieces, PAINT_VERSION, WORN_VERSION))
    last = _last_dressed
    if last and last[0] == key:
        return pickle.loads(last[1])
    complete = True

    def say(line):
        nonlocal complete
        complete &= not any(w in line for w in ("skipped", "unpainted", "no colors", "no painted", "no decals", "no blend", "could not", "can't"))
        log(line)
    out = _dress(install, settings, body, head, pieces, worn_items, say)
    if complete:        # (a try that something went wrong in isn't worth keeping)
        _last_dressed = key, pickle.dumps(out, pickle.HIGHEST_PROTOCOL)
    return out


def _fetch(install, settings, painter, pieces: list, worn_items: dict, body: str, head: str | None) -> None:
    """Get what an outfit needs from the game's archive that isn't there yet, several at once."""
    folder = models.models_dir(install) / "skins"
    skins = [s for _, s in pieces]
    if any(s in (skinpaint.BROWS[body][0], skinpaint.LASHES[body]) for s in skins):
        skins.append(skinpaint.BROWS[body][1])      # the head they were made on
    quiet = lambda *_: None  # noqa: E731
    jobs = [lambda s=s: export_skin(install, settings, s, quiet) for s in dict.fromkeys(skins) if not _skin_file(install, s).exists()]
    root = catalog.build_dir(install) / "extracted"
    folders = {s.replace("\\", "/").removeprefix("Data/").rsplit("/", 1)[0].lower() for _, s in pieces
               if not all(models._find_case_insensitive(root, "Data/" + s.replace("\\", "/").removeprefix("Data/") + end) for end in ("", "m"))}
    if folders:         # for their skeletons and zones
        found = "|".join(tools.any_case(f) for f in sorted(folders))
        jobs.append(lambda: tools.run(settings, "extract_many", install, out=str(root), regex=rf"(?i)data[\\/](?:{found})[\\/][^\\/]*$"))
    worn = [a for a in worn_items.values() if _worn_tag(install, a, body) and not _worn_file(install, a, body).exists()]
    jobs += [lambda a=a: _worn_raw(install, settings, a, body) for a in worn]
    try:
        jobs += painter.texture_jobs(pieces, head, body)
        tools.side_by_side(jobs)
        textures = set()
        for a in worn:
            raw = _worn_file(install, a, body).with_suffix(".raw.glb")
            textures |= wearpaint.textures_of(raw, install) if raw.exists() else set()
        tools.side_by_side([lambda p=p, end=end: wearpaint._texture_file(install, settings, p, end) for p, end in sorted(textures)])
    except (tools.ToolError, OSError, ValueError, KeyError, ET.ParseError):
        pass            # asked for again where it's needed


def _dress(install, settings, body: str, head: str | None, pieces: list, worn_items: dict, log) -> tuple:
    pieces, painter = [*pieces], skinpaint.Painter(install, settings, log)
    painter.fetch(head, body, BODIES[body]["body"])
    if head:
        pieces[2:2] = painter.extras(head, body)
    _fetch(install, settings, painter, pieces, worn_items, body, head)
    meshes = []
    for label, skin in pieces:
        try:
            meshes.append((label, skin, _worn_mesh(install, settings, skin, log)))
        except tools.ToolError as e:
            if label in ("body", "head"):
                raise
            log(f"  skipped {Path(skin).name}: {str(e)[-200:]}")
    # each item's own export, with its materials and colors, matched onto its plain meshes
    painted = {}
    for label, a in worn_items.items():
        worn = [m for l, _, m in meshes if l == label]
        if not worn:
            continue
        glb = export_worn(install, settings, a, body, log)
        match, images = _item_parts(install, glb, worn) if glb else (None, {})
        painter.looks.images.update(images)
        if match:
            painted[label] = match
        elif glb:
            log(f"  {a['name']}: its painted model doesn't line up with the worn mesh, left unpainted")
    painted |= _skin_once(install, settings, painter, body, head, meshes, log)
    # their normals at rest: moving the points drops them, and the parts would show every triangle
    rest_n = {label: skinpaint.smooth_normals(*_stacked(meshes, label)) for label in painted}
    rest_body = np.array(next(m for l, _, m in meshes if l == "body").vertices)
    under, items = _tuck_under(install, settings, meshes, worn_items, painted, log)
    own_n = {label: [np.array(part.vertex_normals) for part, _ in parts] for label, parts in painted.items()}
    rest_n = {label: [rest_n[label][nn] for _, nn in parts] for label, parts in painted.items()}
    # what is worked out again, and images that come many times over, are far larger than the rest
    for part in (part for parts in painted.values() for part, _ in parts):
        painter.looks.keep(part)
        part._cache.clear()
    for label, _, m in meshes:
        m._cache.clear()
        if label in painted:
            m.visual = trimesh.visual.ColorVisuals()
    return meshes, painted, painter.looks, rest_n, own_n, rest_body, under, items


def _with_own_pieces(install, con, body: str, picks: dict) -> dict:
    """The picks with what comes with an armor: the superheavy suit's record has arms and legs
    in its ports. What is picked for those slots goes first."""
    out = dict(picks)
    for slot in ("suit", "core"):
        a = catalog.get(con, int(picks[slot])) if picks.get(slot) else None
        for name in backpack.own_pieces(models._record(install, a)) if a else []:
            row = con.execute("select * from assets where kind='entity' and record=? collate nocase", (name,)).fetchone()
            own = dict(row) if row else {}
            place = next((s for s in ("arms", "legs") if re.fullmatch(
                SLOTS[s][1][0].replace("%", ".*"), own.get("subcategory") or "")), None)
            if place and not out.get(place) and worn_skins(own, body):
                out[place] = own["id"]
    return out


def _carried(install, con, picks: dict) -> tuple[dict, dict] | None:
    """(the backpack, what it hangs on), or None when none is picked."""
    if not picks.get("backpack"):
        return None
    a = catalog.get(con, int(picks["backpack"]))
    if not a:
        raise LookupError(f"item {picks['backpack']} not found")
    worn = [w for w in (catalog.get(con, int(picks[s])) for s in backpack.WORN_ON if picks.get(s)) if w]
    if not worn:
        raise LookupError("A backpack needs torso armor or a full suit to hang on")
    record = models._record(install, a)
    torso = next((w for w in worn if backpack.port_for(record, models._record(install, w))), worn[0])
    if not backpack.port_for(record, models._record(install, torso)):
        raise LookupError(backpack.why_not(record, a["name"], models._record(install, torso), torso["name"]))
    return a, torso


def build(install: Install, settings: dict, con, body: str, picks: dict, head: str | None,
          log=print, pose: str | None = None, weapon: int | None = None) -> tuple[Path, str]:
    """Assemble the figure; returns (glb path, figure name). Cached by its contents."""
    from . import rig
    if body not in BODIES:
        raise LookupError(f"unknown body {body}")
    if pose and pose not in rig.POSES:
        raise LookupError(f"unknown pose {pose}")
    pieces: list[tuple[str, str]] = [("body", BODIES[body]["body"])]
    if head:
        pieces.append(("head", head))
    labels = []
    worn_items: dict[str, dict] = {}
    picks = _with_own_pieces(install, con, body, picks)
    for slot in SLOTS:
        aid = picks.get(slot)
        if not aid or slot == "backpack":
            continue
        a = catalog.get(con, int(aid))
        if not a:
            raise LookupError(f"item {aid} not found")
        skins = worn_skins(a, body)
        if not skins:
            raise LookupError(f"{a['name']} has no worn mesh for the {body} body")
        main = {p.lower() for p in models.worn_main_skins(models._record(install, a), body)}
        skins = [k for k in skins if k.lower() in main] or skins   # not its hat-hair and other alternates
        labels.append(a["name"])
        worn_items[f"{slot}_{a['record']}"] = a
        pieces += [(f"{slot}_{a['record']}", s) for s in skins]
    pose_key = [pose or "", int(weapon) if (weapon and pose) else 0, POSE_VERSION if pose else 0]
    about = [body, pieces, pose_key, PAINT_VERSION]
    carried = _carried(install, con, picks)
    if carried:
        labels.append(carried[0]["name"])
        about += [carried[0]["record"], carried[1]["record"], PACK_VERSION, WORN_VERSION]
    key = hashlib.sha1(json.dumps(about).encode()).hexdigest()[:12]
    name = f"figure_{key}"
    out = models.models_dir(install) / "figures" / f"{name}.glb"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return out, name
    dressed = _dressed(install, settings, body, head, pieces, worn_items, log)
    meshes, painted, looks, rest_n, own_n, rest_body, under, items = dressed
    extra = []
    pack = Pack(install, settings, *carried, body, log) if carried else None
    if pose:
        log(f"posing: {rig.POSES[pose]}")
        w = _pose_meshes(install, settings, con, body, meshes, pose, weapon, log, rest_body, items, pack)
        if w is not None:
            extra.append(("weapon", None, w))
    elif pack:
        pack.put_on({}, meshes)
    undercloth.settle(under, meshes, items, posed=bool(pose))
    for label, m in [(l, m) for l, _, m in meshes if l in ("body", "head") and l not in painted]:
        _plain_paint(m, SKIN_TONE)
    scene = trimesh.Scene()
    # glTF from StarBreaker faces -Z; turn the figure to face +Z, which the print
    # routine's Y-up -> Z-up turn makes the front (-Y) where the name plate is.
    turn = trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0])
    added = 0
    for label, _, m in meshes + extra:
        if label in painted:
            continue
        m.apply_transform(turn)
        # an item can have several meshes: a name used twice would replace the first one
        name_ = label if label not in scene.geometry else f"{label}_{added}"
        scene.add_geometry(m, node_name=name_, geom_name=name_)
        added += 1
    for label, parts in painted.items():
        now, faces = _stacked(meshes, label)   # posed, or at rest
        now_n = skinpaint.smooth_normals(now, faces)
        for i, (part, nn) in enumerate(parts):
            normals = skinpaint.turn_along(own_n[label][i], rest_n[label][i], now_n[nn])
            part.vertices = now[nn]
            part.apply_transform(turn)
            skinpaint.set_normals(part, normals @ turn[:3, :3].T)
            scene.add_geometry(part, node_name=f"{label}_{i}", geom_name=f"{label}_{i}")
            added += 1
    for i, part in enumerate(pack.parts if pack else []):
        looks.ready(part)
        looks.keep(part)
        at = turn @ pack.at
        normals = np.array(part.vertex_normals) @ at[:3, :3].T
        part.apply_transform(at)
        skinpaint.set_normals(part, normals)
        scene.add_geometry(part, node_name=f"backpack_{i}", geom_name=f"backpack_{i}")
        added += 1
    tmp = out.with_name(out.stem + ".part.glb")
    scene.export(str(tmp))
    looks.write(tmp)
    models.replace_file(tmp, out)
    log(f"figure assembled from {added} meshes" + (f": {', '.join(labels)}" if labels else "")
        + (f"; {len(painted.keys() & worn_items.keys())} of {len(worn_items)} items painted" if worn_items else ""))
    return out, name


KEPT_VERSION = 1    # bump when what _keep() keeps changes
PAINT_VERSION = 6   # bump when figure colors change, so cached figures are rebuilt
WORN_VERSION = wearpaint.VERSION
PACK_VERSION = 1    # bump when where a backpack or a gun on it goes changes
# A painted part belongs to the worn mesh when nearly all its points sit on it (meters).
MATCH_M = 0.002
SKIN_TONE = (0.55, 0.36, 0.26)   # sRGB, for a body or head whose own materials can't be read


def _keep(install, kind: str, about, make, whole=lambda made: True):
    """What make() returns, kept in a file of the build's folder under what it depends on."""
    key = hashlib.md5(repr((kind, KEPT_VERSION, PAINT_VERSION, about)).encode()).hexdigest()[:16]
    path = models.models_dir(install) / "skins" / f"{kind}_{key}.pkl"
    try:
        return pickle.loads(path.read_bytes())
    except Exception:       # not there yet, or from another version of a library
        pass
    made = make()
    if whole(made):
        try:
            path.parent.mkdir(exist_ok=True)
            part = path.with_suffix(".part")
            part.write_bytes(pickle.dumps(made, pickle.HIGHEST_PROTOCOL))
            models.replace_file(part, path)
        except OSError:
            pass
    return made


def _bare(parts: list) -> list:
    """[(part, points)] ready to be kept: (part, points, its own normals), nothing worked out."""
    out = []
    for part, nn in parts:
        normals = np.array(part.vertex_normals)
        part._cache.clear()
        out.append((part, nn, normals))
    return out


def _whole(parts: list) -> list:
    for part, _, normals in parts:
        skinpaint.set_normals(part, normals)
    return [(part, nn) for part, nn, _ in parts]


def _item_parts(install, glb: Path, worn: list) -> tuple[list | None, dict]:
    """(match_worn() of an item's painted export, its images by key), worked out once."""
    def make():
        looks = skinpaint.Looks()
        match = match_worn(_worn_parts(glb), np.vstack([m.vertices for m in worn]),
                           np.concatenate([m.referenced_vertices for m in worn]))
        for part, _ in match or []:
            looks.ready(part)
        return match and _bare(match), looks.images
    st = glb.stat()
    match, images = _keep(install, "item", (glb.name, st.st_size, st.st_mtime_ns, [len(m.vertices) for m in worn]), make)
    return match and _whole(match), images


def _skin_once(install, settings, painter, body: str, head: str | None, meshes: list, log) -> dict[str, list]:
    """_skin_parts(), worked out once for each head and body."""
    skins = [(l, s) for l, s, _ in meshes if l in ("head", "eyes", "eyebrows", "eyelashes", "body")]
    fine = True

    def say(line):
        nonlocal fine
        fine = False
        log(line)

    def make():
        out = _skin_parts(install, settings, painter, body, head, meshes, say)
        left = {l: np.array(m.vertices) for l, _, m in meshes if (l, _) in skins}
        return {l: _bare(parts) for l, parts in out.items()}, painter.looks.by_name, painter.looks.images, left
    items = dict(painter.looks.images)
    out, by_name, images, left = _keep(install, "head", (body, head, skins), make, lambda made: fine)
    painter.looks.by_name, painter.looks.images = by_name, {**items, **images}
    meshes[:] = [x for x in meshes if (x[0], x[1]) not in skins or x[0] in left]
    for l, s, m in meshes:
        if (l, s) in skins:
            m.vertices = left[l]
    return {l: _whole(parts) for l, parts in out.items()}


def _skin_parts(install, settings, painter, body: str, head: str | None, meshes: list, log) -> dict[str, list]:
    """The body, head, eyes, eyebrows and lashes in their own colors, matched to the plain
    meshes like the worn items. What isn't made for the head is also moved onto it."""
    out = {}
    rest = {l: (skin, m) for l, skin, m in meshes}
    beside = ("eyes", "eyebrows", "eyelashes")
    shared = (skinpaint.BROWS[body][0], skinpaint.LASHES[body])
    for label in ("head", *beside, "body"):      # the head first: the body takes its tone
        if label not in rest:
            continue
        skin, mesh = rest[label]
        try:
            parts = _worn_parts(export_skin(install, settings, skin, log))
            parts = (painter.head(parts, skin) if label == "head" else painter.eyes(parts, head, body)
                     if label == "eyes" else painter.eyebrows(parts, skin) if label == "eyebrows"
                     else painter.eyelashes(parts) if label == "eyelashes"
                     else painter.body(parts, skin))
            match = match_worn(parts or [], mesh.vertices, mesh.referenced_vertices, whole=label not in ("eyebrows", "eyelashes"))
            if match:
                out[label] = match
            if skin in shared:
                made_on = _worn_mesh(install, settings, skinpaint.BROWS[body][1], log)
                face = rest["head"][1]
                if len(made_on.vertices) != len(face.vertices):
                    raise ValueError("the head is another mesh")
                mesh.vertices = skinpaint.follow_shape(mesh.vertices, made_on.vertices, face.vertices)
        except (tools.ToolError, OSError, ValueError, LookupError, ET.ParseError) as e:
            log(f"  {label}: no colors of its own ({str(e)[-150:]})")
            if label in beside:       # left out rather than drawn in the wrong place or color
                out.pop(label, None)
        if label in beside and label not in out:
            meshes[:] = [x for x in meshes if x[0] != label]
    return out


def _worn_tag(install, asset: dict, body: str) -> str | None:
    tag = models.worn_geometry_tag(models._record(install, asset), body)
    return tag if tag and tag.lower() == body else None


def _worn_file(install, asset: dict, body: str) -> Path:
    return models.models_dir(install) / "skins" / f"{models._safe(asset['record'])}.{body}.worn{WORN_VERSION}.glb"


def _worn_raw(install, settings, asset: dict, body: str) -> None:
    """export_worn() before it is colored."""
    raw = _worn_file(install, asset, body).with_suffix(".raw.glb")
    raw.parent.mkdir(exist_ok=True)
    part = raw.with_suffix(".part.glb")
    tag = _worn_tag(install, asset, body)
    tools.run(settings, "export_worn", install, name=asset["record"], out=str(part), extra=["--geometry-tag", tag] if tag else [])
    if part.exists() and part.stat().st_size > 0:
        part.replace(raw)


def export_worn(install: Install, settings: dict, asset: dict, body: str, log=print, stiff: bool = False) -> Path | None:
    """The item as worn on this body, with its materials and the colors of its own color
    version (cached per build), or None when the item or the tools can't give one.

    Armor and clothing records keep a loot crate as their main model. The worn piece and
    its tint palette are the record's Male or Female sub-geometry, which StarBreaker 0.4.0
    and later export with --geometry-tag. stiff: an item whose main model is the worn one (backpacks)."""
    if not (stiff or _worn_tag(install, asset, body)):
        return None
    out = _worn_file(install, asset, body)
    out.parent.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        return out
    try:
        raw = out.with_suffix(".raw.glb")
        if not raw.exists():
            _worn_raw(install, settings, asset, body)
        if raw.exists():
            raw.replace(out)
    except tools.ToolError as e:
        if "geometry-tag" in str(e) or "geometry_tag" in str(e):
            log("  this StarBreaker can't export worn armor colors (update the tools): left unpainted")
        else:
            log(f"  no painted model for {asset['name']}: {str(e)[-200:]}")
        return None
    if not (out.exists() and out.stat().st_size > 0):
        return None
    wearpaint.paint_worn(out, install, settings, log)
    models.clean_wear(out, log)     # off the parts whose layers can't be told apart
    return out


def _worn_parts(glb: Path) -> list:
    """The meshes of an export, each with its own material, placed where the file puts them."""
    try:
        sc = trimesh.load(str(glb), force="scene")
    except Exception:
        return []
    out, tones = [], models.true_colors(glb)
    for node in sc.graph.nodes_geometry:
        T, g = sc.graph[node]
        m = sc.geometry.get(g)
        if isinstance(m, trimesh.Trimesh) and len(m.faces):
            normals = np.asarray(m.vertex_normals)[np.unique(m.faces)] @ np.linalg.inv(T[:3, :3])
            m = m.copy()
            # every part can carry a copy of the whole item's points, most of them out of place
            m.remove_unreferenced_vertices()
            m.apply_transform(T)
            skinpaint.set_normals(m, skinpaint._unit(normals))      # the file's own, which a copy forgets
            m.metadata["tone"] = models.color_on(tones.get(getattr(getattr(m.visual, "material", None), "name", None)), g)
            out.append(m)
    return out


def match_worn(parts: list, rest: np.ndarray, used: np.ndarray | None = None, whole: bool = True) -> list[tuple] | None:
    """[(part, index of the worn mesh point under each of its points)], or None when the
    painted model doesn't cover the worn mesh. used marks the worn points that belong to a
    face; the others can lie anywhere and don't count.

    The painted export and the plain worn mesh come from the same game mesh in the same
    bind pose, so every painted point lies on a worn one. Posing moves the worn mesh,
    and the painted points follow the points they sit on. Parts that lie elsewhere (a
    first-person visor, a stored prop) are left out. whole: False lets parts of the worn
    mesh stay uncovered."""
    from scipy.spatial import cKDTree
    if not parts or not len(rest):
        return None
    index = np.arange(len(rest)) if used is None else np.flatnonzero(used)
    if not len(index):
        return None
    rest = rest[index]
    tree = cKDTree(rest)
    kept, covered = [], []
    ends = np.cumsum([len(p.vertices) for p in parts])[:-1]      # all in one go: starting the threads takes longest
    near = tree.query(np.vstack([p.vertices for p in parts]), workers=-1)
    for p, d, nn in zip(parts, *(np.split(x, ends) for x in near)):
        if np.mean(d < MATCH_M) >= 0.99:
            kept.append((p, index[nn]))
            covered.append(np.asarray(p.vertices))
    if not kept:
        return None
    if not whole:
        return kept
    d, _ = cKDTree(np.vstack(covered)).query(rest, workers=-1)
    return kept if np.mean(d < MATCH_M) >= 0.95 else None


def _plain_paint(m, srgb) -> None:
    """One flat color on a mesh that has none of its own (the exported body and head)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[*lin, 1.0], metallicFactor=0.0, roughnessFactor=0.7))


POSE_VERSION = 26  # bump when pose definitions change, so cached figures are rebuilt


def figure_path(install: Install, name: str) -> Path:
    if not re.fullmatch(r"figure_[0-9a-f]{12}", name or ""):
        raise LookupError("unknown figure")
    p = models.models_dir(install) / "figures" / f"{name}.glb"
    if not p.exists():
        raise LookupError("figure not built yet")
    return p
