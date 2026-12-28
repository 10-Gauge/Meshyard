import json

import pytest

from scsandbox import characters


def test_worn_skins_pick_the_body_and_skip_props_visors_and_crates():
    asset = {"geometry": json.dumps([
        "Objects/Characters/Human/female_v2/armor/ccc/f_ccc_medium_helmet_01.skin",
        "Objects/Characters/Human/male_v7/armor/ccc/m_ccc_medium_helmet_01.skin",
        "Objects/Characters/Human/male_v7/armor/ccc/m_ccc_medium_helmet_01_prop.cdf",
        "Objects/Characters/Human/male_v7/armor/shared/visor/m_fp_visor_16x9.skin",
        "Objects/buildingsets/human/lowtech/prop/storage/crate/crate_armor_core_1_005x005x005.cgf",
        "Objects/Characters/Human/heads/shared/facialhair/sc/male/m_facial_hair_001.skin",
    ])}
    assert characters.worn_skins(asset, "male") == [
        "Objects/Characters/Human/male_v7/armor/ccc/m_ccc_medium_helmet_01.skin",
        "Objects/Characters/Human/heads/shared/facialhair/sc/male/m_facial_hair_001.skin",
    ]
    assert characters.worn_skins(asset, "female") == [
        "Objects/Characters/Human/female_v2/armor/ccc/f_ccc_medium_helmet_01.skin",
    ]


def test_figure_names_are_validated(tmp_path):
    with pytest.raises(LookupError):
        characters.figure_path(None, "../../settings")
    with pytest.raises(LookupError):
        characters.figure_path(None, "figure_xyz")


def _painted(mesh, faces, rgba):
    import trimesh
    part = mesh.submesh([faces], append=True)
    part.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=rgba))
    return part


def test_painted_parts_follow_the_worn_mesh_and_strays_are_dropped():
    import numpy as np
    import trimesh
    worn = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    half = np.arange(len(worn.faces)) < len(worn.faces) // 2
    a, b = _painted(worn, np.where(half)[0], [200, 0, 0, 255]), _painted(worn, np.where(~half)[0], [0, 0, 200, 255])
    stray = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    stray.apply_translation([0, 2, 0])                        # a stored prop, nowhere near the piece
    match = characters.match_worn([a, stray, b], worn.vertices)
    assert [p for p, _ in match] == [a, b]
    for p, nn in match:
        assert np.allclose(worn.vertices[nn], p.vertices)
    # half the piece missing, or the export turned around: not used
    assert characters.match_worn([a], worn.vertices) is None
    turned = b.copy()
    turned.apply_translation([0.05, 0, 0])
    assert characters.match_worn([a, turned], worn.vertices) is None


def test_figure_wears_the_items_own_colors(monkeypatch, tmp_path):
    import numpy as np
    import trimesh

    from scsandbox import catalog, models
    body = trimesh.creation.box(extents=[0.4, 1.8, 0.2])
    arm = trimesh.creation.cylinder(radius=0.05, height=0.6)
    skins = {"m_body.skin": body, "m_arms.skin": arm}

    def export_skin(install, settings, skin, log=print):
        p = tmp_path / (skin.rsplit("/", 1)[-1] + ".glb")
        skins[skin.rsplit("/", 1)[-1]].export(str(p))
        return p

    def export_worn(install, settings, asset, body_, log=print):
        p = tmp_path / "worn.glb"
        top = arm.triangles_center[:, 1] > 0
        sc = trimesh.Scene()
        sc.add_geometry(_painted(arm, np.where(top)[0], [10, 20, 160, 255]), geom_name="plate")
        sc.add_geometry(_painted(arm, np.where(~top)[0], [20, 20, 20, 255]), geom_name="cloth")
        sc.export(str(p))
        return p

    item = {"id": 7, "name": "Arms", "record": "kap_arms_01_01_10",
            "geometry": json.dumps(["Objects/Characters/Human/male_v7/armor/kap/m_arms.skin"])}
    monkeypatch.setattr(characters, "_fetch", lambda *_: None)
    monkeypatch.setattr(characters, "export_skin", export_skin)
    monkeypatch.setattr(characters, "export_worn", export_worn)
    monkeypatch.setattr(catalog, "get", lambda con, aid: item)
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    monkeypatch.setattr(models, "_record", lambda install, asset: None)
    monkeypatch.setitem(characters.BODIES["male"], "body", "Objects/Characters/Human/male_v7/body/m_body.skin")
    out, _ = characters.build(None, {}, None, "male", {"arms": 7}, None, log=lambda *_: None)
    sc = trimesh.load(str(out), force="scene")
    colors = sorted(tuple(int(c) for c in g.visual.material.baseColorFactor[:3]) for g in sc.geometry.values())
    assert (10, 20, 160) in colors and (20, 20, 20) in colors
    assert len(colors) == 3                                     # the body, and the two painted parts


def test_points_no_face_uses_dont_stop_the_match(tmp_path):
    """Each part of a multi-material export carries all the item's points, and only the
    ones its own faces use are in the right place."""
    import numpy as np
    import trimesh
    worn = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    sc = trimesh.Scene()
    half = np.arange(len(worn.faces)) < len(worn.faces) // 2
    for name, faces in (("plate", worn.faces[half]), ("cloth", worn.faces[~half])):
        v = worn.vertices + [0, 5, 0]
        used = np.unique(faces)
        v[used] = worn.vertices[used]
        sc.add_geometry(trimesh.Trimesh(v, faces, process=False), geom_name=name)
    glb = tmp_path / "worn.glb"
    sc.export(str(glb))
    # the plain worn mesh can have such points too: never followed, never counted
    rest = np.vstack([worn.vertices + [0, 9, 0], worn.vertices])
    used = np.arange(len(rest)) >= len(worn.vertices)
    match = characters.match_worn(characters._worn_parts(glb), rest, used)
    assert len(match) == 2
    for p, nn in match:
        assert used[nn].all() and np.allclose(rest[nn], p.vertices, atol=1e-5)


def test_alternate_meshes_of_an_item_are_not_worn_together():
    from scsandbox import models
    def node(tags, path, sub=()):
        return {"_Type_": "SGeometryNodeParams", "Tags": tags, "Geometry": {"Geometry": {"path": path}},
                "SubGeometry": list(sub)}
    rec = {"_RecordValue_": {"Components": [{"_Type_": "SGeometryResourceParams", "Geometry": node("", "", [
        node("Female", "Hair\\sc\\female\\f_hair_91.skin", [node("hatHair", "Hair/sc/female/f_hair_91_casual.skin")]),
        node("Male", "Hair/sc/male/m_hair_91.skin")])}]}}
    assert models.worn_main_skins(rec, "female") == ["Hair/sc/female/f_hair_91.skin"]
    assert models.worn_main_skins(rec, "male") == ["Hair/sc/male/m_hair_91.skin"]
    assert models.worn_main_skins(None, "male") == []


def test_a_skin_texture_takes_on_the_heads_tone():
    import numpy as np

    from scsandbox import skinpaint
    source, final = [.4, .15, .1], [.1, .04, .03]
    skin = np.full((4, 4, 3), source, np.float32)
    skin[0] *= 0.5                                          # a darker mole
    mask = np.ones((4, 4, 3), np.float32)
    mask[3, :, 1] = 0                                       # the neck: no detail
    mask[2, 0] = 0                                          # not skin
    out = skinpaint.tone_skin(skin, mask, source, final, 1.0)
    assert np.allclose(out[1], final, atol=1e-4)            # the average becomes the tone
    assert (out[0] < out[1]).all() and np.allclose(out[3], final, atol=1e-4)
    assert np.allclose(out[2, 0], source)
    skin[3] *= 0.7
    assert np.allclose(skinpaint.tone_skin(skin, mask, source, final, 1.0)[3], final, atol=1e-4)
    # head and body meet in the same color, whatever their textures are
    other = skinpaint.tone_skin(np.full((4, 4, 3), .3, np.float32), mask, [.2, .2, .2], final, 1.5)
    assert np.allclose(other[3], out[3], atol=1e-4)


def test_the_body_goes_with_a_face_that_misses_its_named_tone(monkeypatch, tmp_path):
    import numpy as np

    from scsandbox import models, skinpaint
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    face = np.full((100, 100, 4), 1, np.float32)
    face[..., :3] = skinpaint.srgb(np.full((100, 100, 3), [.3, .15, .08], np.float32))
    mask = np.ones((100, 100, 4), np.float32)
    mask[90:, :, 1] = 0                                     # the neck's edge
    params = {"SourceAverageColor": "0.6,0.4,0.3", "FinalSkinTone": "0.6,0.4,0.3", "SourceDetail": "1"}   # not this face's
    mat = {"diffuse": [1, 1, 1], "flags": {"TONE_ADJUSTMENT"}, "params": params,
           "textures": {"TexSlot1": "face_diff.tif", "TexSlot7": "mask.tif"}}
    p = skinpaint.Painter(None, {})
    monkeypatch.setattr(p, "texture", lambda path: mask if "mask" in path else face)
    monkeypatch.setattr(p, "head_material", lambda head: mat)
    shown = {}
    monkeypatch.setattr(p, "_textured", lambda part, name, key, image, regions: shown.update(image=image) or [])
    p.head([None], "x_head.skin")
    assert np.allclose(p.tone, [.3, .15, .08], atol=.01)            # the face as the game draws it
    assert np.allclose(shown["image"][95, 50], p.tone, atol=.01)    # and the neck runs into the body
    assert np.allclose(shown["image"][50, 50], p.tone, atol=.01)


def test_eyes_keep_their_white_around_the_iris_color():
    import numpy as np

    from scsandbox import skinpaint
    eye = np.full((1, 2, 4), .5, np.float32)
    eye[0, :, 3] = [1, 0]                                   # iris, white
    out = skinpaint.eye_color(eye, [.1, .5, .9])
    assert np.allclose(out[0, 0], [.1, .5, .9]) and np.allclose(out[0, 1], .5)


def test_materials_are_read_in_the_order_the_mesh_counts_them():
    from scsandbox import skinpaint
    skin = ('<Material Name="body" Shader="HumanSkin_V2" StringGenMask="%TONE_ADJUSTMENT" Diffuse="1,1,1"><Textures>'
            '<Texture Map="TexSlot1" File="a_diff.tif"/></Textures><PublicParams FinalSkinTone="0.4,0.2,0.1"/></Material>')
    cloth = ('<Material Name="shorts" Shader="LayerBlend_V2"><MatLayers><Layer Name="BaseLayer1" Path="x.mtl" '
             'TintColor="1,0,0"/></MatLayers></Material>')
    a, b = skinpaint.read_materials(f"<Material><SubMaterials>{skin}{cloth}</SubMaterials></Material>")
    assert skinpaint.tone(a) == [.4, .2, .1] and a["textures"] == {"TexSlot1": "a_diff.tif"}
    assert b["layers"][0]["TintColor"] == "1,0,0"
    assert skinpaint.tone(skinpaint.read_materials(skin.replace("%TONE_ADJUSTMENT", ""))[0]) is None


def test_lips_and_painted_brows_get_a_print_color_of_their_own():
    import numpy as np

    from scsandbox import skinpaint
    face = np.full((200, 200, 3), [.5, .3, .22], np.float32)
    face[115:124, 92:108] = [.45, .12, .12]                 # the mouth
    face[54:60, 78:90] = [.03, .02, .02]                    # an eyebrow
    face[10:14, 10:14] = [.6, .1, .1]                       # a red spot elsewhere is skin
    uv = np.array([[.5, .597], [.42, .285], [.06, .06], [.2, .5]])
    r = skinpaint.head_regions(face, np.vstack([uv, np.tile([[.3, .7]], (20, 1))]))
    assert r["lips"][:4].tolist() == [True, False, False, False]
    assert r["brows"][:4].tolist() == [False, True, False, False]
    assert r["skin"][:4].tolist() == [False, False, True, True]


def test_lips_print_in_the_skin_color_rather_than_gray():
    import numpy as np

    from scsandbox import printprep, skinpaint
    from scsandbox.patterns import srgb
    skin, lips = np.array([.738, .402, .287]), np.array([.39, .2, .17])
    lab = printprep._lab(np.array([srgb(skin), srgb([.32, .32, .32]), srgb(skinpaint.lip_color(skin, lips))]))
    assert np.linalg.norm(lab[2] - lab[0]) < np.linalg.norm(lab[2] - lab[1])


def test_default_brows_move_with_the_shape_of_the_head():
    import numpy as np

    from scsandbox import skinpaint
    rng = np.random.default_rng(1)
    face = rng.random((300, 3))
    wider = face * [1.2, 1, 1]
    brow = face[:20] + [0, 0, .001]
    assert np.allclose(skinpaint.follow_shape(brow, face, wider), brow * [1.2, 1, 1], atol=.02)


def test_both_eyes_follow_a_skeleton_export_with_one_set_of_points():
    import numpy as np
    import trimesh
    v = np.random.default_rng(0).random((10, 3))

    def mesh(points, used=None):
        m = trimesh.Trimesh(points, np.zeros((0, 3), int), process=False)
        if used is not None:        # only some of the file's points are left
            m.metadata["points"] = np.array(used), len(points)
            m.vertices = points[used]
        return m
    assert characters._rows(mesh(v), 10).tolist() == list(range(10))
    assert characters._rows(mesh(np.vstack([v, v])), 10).tolist() == [*range(10)] * 2
    assert characters._rows(mesh(np.vstack([v, v]), [2, 5, 12]), 10).tolist() == [2, 5, 2]
    assert characters._rows(mesh(np.vstack([v, v + 1])), 10) is None
    assert characters._rows(mesh(v[:9]), 10) is None


def test_a_worn_mesh_loads_without_its_spare_points(tmp_path):
    import numpy as np
    import trimesh
    box = trimesh.creation.box()
    points = np.vstack([np.full((3, 3), 9.0), box.vertices])
    trimesh.Trimesh(points, box.faces + 3, process=False).export(str(tmp_path / "a.glb"))
    m = characters._load_skin(tmp_path / "a.glb")
    used, total = m.metadata["points"]
    assert total == 11 and used.tolist() == list(range(3, 11)) and np.allclose(m.vertices, box.vertices)


def test_an_outfits_files_come_from_the_game_a_few_at_a_time(tmp_path, monkeypatch):
    from scsandbox import catalog, config, models, skinpaint, tools
    ran = []

    def run(settings, command, install=None, **v):
        ran.append(command)
        if command in ("export_skin", "export_worn"):
            open(v["out"], "wb").write(b"glb")
        elif command == "extract_many":
            import re
            for name in ("m_arms.skin", "m_arms.skinm", "m_body.skin", "m_body.skinm"):
                path = f"Data/Objects/{'body' if 'body' in name else 'Arms'}/{name}"
                assert re.search(v["regex"], path.replace("/", "\\")) and re.search(v["regex"], path.lower())
                to = tmp_path / "extracted" / path
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(b"x")
            assert not re.search(v["regex"], "Data/Objects/Arms/other/x.skin")
        return ""
    monkeypatch.setattr(tools, "run", run)
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    monkeypatch.setattr(catalog, "build_dir", lambda install: tmp_path)
    monkeypatch.setattr(characters, "_worn_tag", lambda *_: "Male")
    monkeypatch.setattr(characters.wearpaint, "textures_of", lambda *_: set())
    monkeypatch.setattr(skinpaint.Painter, "texture_jobs", lambda *_: [])
    (tmp_path / "skins").mkdir()
    settings, pieces = config.DEFAULTS, [("body", "Objects/body/m_body.skin"), ("arms_x", "objects/arms/m_arms.skin")]
    painter, items = skinpaint.Painter(None, settings), {"arms_x": {"record": "x", "name": "Arms"}}
    characters._fetch(None, settings, painter, pieces, items, "male", None)
    assert sorted(ran) == ["export_skin", "export_skin", "export_worn", "extract_many"]
    monkeypatch.setattr(characters.wearpaint, "paint_worn", lambda *_: 0)
    monkeypatch.setattr(models, "clean_wear", lambda *_: 0)
    assert characters.export_worn(None, settings, items["arms_x"], "male").read_bytes() == b"glb"
    characters._fetch(None, settings, painter, pieces, items, "male", None)
    assert len(ran) == 4                                    # nothing is asked for twice


def test_work_ahead_that_fails_is_left_for_later():
    from scsandbox import tools
    done = []

    def bad():
        raise tools.ToolError("no such file")
    tools.side_by_side([lambda: done.append(1), bad, lambda: done.append(2)])
    assert sorted(done) == [1, 2]


def test_what_an_item_needs_is_worked_out_once(tmp_path, monkeypatch):
    monkeypatch.setattr(characters.models, "models_dir", lambda install: tmp_path)
    (tmp_path / "skins").mkdir()
    made = []

    def make():
        made.append(1)
        return [len(made)]
    assert characters._keep(None, "item", ("a", 1), make) == [1]
    assert characters._keep(None, "item", ("a", 1), make) == [1]
    assert characters._keep(None, "item", ("a", 2), make) == [2]                    # another export
    assert characters._keep(None, "item", ("b", 1), make, lambda made: False) == [3]
    assert characters._keep(None, "item", ("b", 1), make) == [4]                    # not whole: tried again
    for f in (tmp_path / "skins").glob("item_*.pkl"):
        f.write_bytes(b"cut off")
    assert characters._keep(None, "item", ("a", 1), make) == [5]


def test_figure_wears_its_skin_and_the_items_decals(monkeypatch, tmp_path):
    """Textures, print colors and pattern notes are in the finished file, posed points or not."""
    import numpy as np
    import trimesh
    from PIL import Image

    from scsandbox import catalog, models, paints, patterns, skinpaint, wearpaint
    body = trimesh.creation.icosphere(subdivisions=3, radius=.5)
    arm = trimesh.creation.box(extents=[.1, .1, .1])
    arm.apply_translation([0, 1, 0])

    def save(mesh, name, material, uv=None):
        m = mesh.copy()
        m.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(m.vertices), 2)) if uv is None else uv, material=material)
        if uv is not None:
            m.vertex_attributes[paints.PATTERN_UV] = np.asarray(uv, np.float32)
        p = tmp_path / name
        trimesh.Scene(m).export(str(p))
        return p

    def export_skin(install, settings, skin, log=print):
        mesh = arm if "arms" in skin else body
        return save(mesh, skin.rsplit("/", 1)[-1] + ".glb", trimesh.visual.material.PBRMaterial(name="material_00"))

    def export_worn(install, settings, asset, body_, log=print):
        p = save(arm, "worn.glb", trimesh.visual.material.PBRMaterial(name="cloth", baseColorTexture=Image.new("RGB", (4, 4))),
                 np.random.default_rng(0).random((len(arm.vertices), 2)))
        doc, bin_, version = models._read_glb(p)
        note = {paints.PATTERN_TONE: "0.1 0.2 0.3", paints.PATTERN_TILING: "1"}
        bin_, t = paints._add_texture(doc, bin_, wearpaint.noted_png(Image.new("RGB", (4, 4), (255, 0, 0)), note))
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": t}
        models._write_glb(p, doc, bin_, version)
        return p

    skin = {"name": "body", "shader": "humanskin_v2", "flags": {"TONE_ADJUSTMENT"}, "diffuse": [1, 1, 1], "layers": [],
            "specular": [0, 0, 0], "textures": {"TexSlot1": "a_diff.tif"},
            "params": {"FinalSkinTone": "0.4,0.2,0.1", "SourceAverageColor": "0.4,0.2,0.1", "SourceDetail": "1"}}
    monkeypatch.setattr(skinpaint.Painter, "materials", lambda self, path: [skin])
    monkeypatch.setattr(skinpaint.Painter, "texture", lambda self, path: np.ones((8, 8, 4), np.float32) * .5)
    monkeypatch.setattr(characters, "_fetch", lambda *_: None)
    monkeypatch.setattr(characters, "export_skin", export_skin)
    monkeypatch.setattr(characters, "export_worn", export_worn)
    item = {"id": 7, "name": "Arms", "record": "kap_arms", "geometry": json.dumps(["Objects/Characters/Human/male_v7/m_arms.skin"])}
    monkeypatch.setattr(catalog, "get", lambda con, aid: item)
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    monkeypatch.setattr(models, "_record", lambda install, asset: None)
    out, _ = characters.build(None, {}, None, "male", {"arms": 7}, None, log=lambda *_: None)
    parts = {g.visual.material.name.split("_")[0]: g for g in trimesh.load(str(out), force="scene").geometry.values()}
    assert parts["body"].visual.material.baseColorTexture is not None
    prints = {name.split("_")[0]: c[""] for name, c in models.true_colors(out).items()}     # what a print uses
    assert prints["body"] == pytest.approx([.4, .2, .1]) and prints["cloth"] == pytest.approx([.1, .2, .3])
    assert patterns.of_part(parts["cloth"]) is not None
    n = parts["body"].vertex_normals                        # smooth, not one per triangle
    v = parts["body"].vertices
    assert (np.abs((n * v / np.linalg.norm(v, axis=1, keepdims=True)).sum(axis=1)) > .99).all()
    first = out.read_bytes()
    assert list((tmp_path / "skins").glob("item_*.pkl")) and list((tmp_path / "skins").glob("head_*.pkl"))
    out.unlink()
    monkeypatch.setattr(characters, "_last_dressed", None)
    monkeypatch.setattr(characters, "export_worn", lambda *_: tmp_path / "worn.glb")
    monkeypatch.setattr(characters, "_skin_parts", lambda *_: pytest.fail("worked out again"))
    monkeypatch.setattr(characters, "match_worn", lambda *_: pytest.fail("worked out again"))
    out, _ = characters.build(None, {}, None, "male", {"arms": 7}, None, log=lambda *_: None)
    assert out.read_bytes() == first


def test_lashes_are_drawn_but_not_printed(monkeypatch, tmp_path):
    import numpy as np
    import trimesh

    from scsandbox import models, printprep, skinpaint
    card = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
    card.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]),
                                                material=trimesh.visual.material.PBRMaterial(name="material_00"))
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    p = skinpaint.Painter(None, {})
    monkeypatch.setattr(p, "materials", lambda path: [{"shader": "hairpbr", "textures": {"TexSlot1": "x_opac.tif"}, "params": {}}])
    monkeypatch.setattr(p, "texture", lambda path: np.ones((4, 4, 4), np.float32))
    lash, = p.eyelashes([card])
    assert printprep.OVERLAY_MATERIAL.search(lash.visual.material.name)
    brow, = p._hair([card], "x.mtl", "eyebrows")
    assert not printprep.OVERLAY_MATERIAL.search(brow.visual.material.name)


def test_both_sides_of_a_visor_keep_their_normals():
    import numpy as np

    from scsandbox import skinpaint
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2, float)
    n = skinpaint.smooth_normals(v, np.array([[0, 1, 2], [3, 5, 4]]))
    assert np.allclose(n[:3], [0, 0, 1]) and np.allclose(n[3:], [0, 0, -1])
    turned = skinpaint.turn_along(n, n, n @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float))
    assert np.allclose(np.linalg.norm(turned, axis=1), 1) and np.allclose(turned[0], -turned[3])
    # nothing known about the turn (a point without triangles): left as it is, never zero
    assert np.allclose(skinpaint.turn_along(n, n * 0, n * 0), n)


def test_the_last_outfit_is_kept_for_its_other_poses(tmp_path, monkeypatch):
    said = []

    def dress(install, settings, body, head, pieces, worn_items, log):
        said.append(body)
        if body == "female":
            log("  skipped a_hat.skin: no such file")
        return {"body": body}, [len(said)]
    monkeypatch.setattr(characters, "_dress", dress)
    monkeypatch.setattr(characters, "_last_dressed", None)
    monkeypatch.setattr(characters.models, "models_dir", lambda install: tmp_path)
    ask = lambda body, pieces: characters._dressed(None, {}, body, None, pieces, {}, lambda *_: None)
    first = ask("male", [("body", "a.skin")])
    first[1].append("changed")                                      # posing changes what it gets
    assert ask("male", [("body", "a.skin")]) == ({"body": "male"}, [1])
    ask("male", [("body", "b.skin")])
    ask("female", [("body", "c.skin")])
    ask("female", [("body", "c.skin")])                             # something was missing: tried again
    assert said == ["male", "male", "female", "female"]
