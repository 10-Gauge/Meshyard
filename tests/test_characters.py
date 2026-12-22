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
