import io

import numpy as np
import pytest
from PIL import Image

from scsandbox import blendpaint, models, paints


def _panel(tmp_path, **params):
    """A panel like the Avenger Renegade's: near black under yellow, mixed by a mask."""
    for name, v in (("bare", 20), ("over", 180), ("mask", 184)):
        Image.new("RGB", (8, 8), (v, v, v)).save(tmp_path / f"{name}.png")
    return {"shader_family": "Illum", "texture_slots": [
        {"slot": "TexSlot1", "role": "base_color", "export_path": "bare.png"},
        {"slot": "TexSlot9", "role": "alternate_base_color", "export_path": "over.png"},
        {"slot": "TexSlot12", "role": "unknown", "export_path": "mask.png"}],
        "authored_attributes": [{"name": "StringGenMask", "value": "%NORMAL_MAP%BLENDLAYER%VERTCOLORS"},
                                {"name": "Diffuse", "value": "0.17,0.17,0.17"}, {"name": "Specular", "value": "0.076,0.076,0.076"}],
        "public_params": {"BlendFactor": 3.21, "BlendFalloff": 2, "BlendLayer2DiffuseColor": "0.59,0.258,0.003",
                          "BlendLayer2SpecularColor": "0.27,0.122,0.0027", **params}}


def _model(alpha: int):
    """Two triangles, one with each half of the vertices."""
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    col = np.array([[255, 0, 200, alpha]] * 3, np.uint8)
    uv = np.array([[0.1, 0.1]] * 3, np.float32)
    parts = [a.tobytes() for a in (pos, col, uv)]
    views, at = [], 0
    for p in parts:
        views.append({"buffer": 0, "byteOffset": at, "byteLength": len(p)})
        at += len(p)
    acc = [{"bufferView": i, "componentType": c, "count": 3, "type": t}
           for i, (c, t) in enumerate(((5126, "VEC3"), (5121, "VEC4"), (5126, "VEC2")))]
    doc = {"accessors": acc, "bufferViews": views, "materials": [
        {"name": "ship_mtl_panel", "extras": {"source_name": "panel"}, "pbrMetallicRoughness": {
            "baseColorFactor": [0.17, 0.17, 0.17, 1], "metallicFactor": 1.0}}],
        "meshes": [{"primitives": [{"material": 0, "attributes": {"POSITION": 0, "COLOR_0": 1, "TEXCOORD_0": 2}}]}]}
    return doc, b"".join(parts)


def test_the_blend_follows_vertex_alpha_and_mask(tmp_path):
    sm = _panel(tmp_path)
    doc, bin_ = _model(118)
    alpha = blendpaint.vertex_alpha(doc, bin_, 0)
    assert np.allclose(alpha, 118 / 255)
    want = min(1.0, (118 / 255 * 184 / 255 * 4.21) ** 2)
    assert abs(blendpaint.blend(sm, tmp_path, alpha) - want) < 1e-6
    assert blendpaint.blend(sm, tmp_path, np.zeros(4)) == 0.0


def test_the_second_layer_colors_the_panel(tmp_path):
    """The Avenger Renegade's yellow and the Valkyrie CitizenCon's copper were near black."""
    sm = _panel(tmp_path)
    pal = {**paints.NO_PALETTE}
    doc, bin_ = _model(200)
    paints.repaint(doc, bin_, pal, pal, ("ship", {"panel": sm}, None), tmp_path)
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    r, g, b = pbr["baseColorFactor"][:3]
    assert r > 0.25 and 0.3 < g / r < 0.6 and b < 0.05 and pbr["metallicFactor"] == 1.0
    doc, bin_ = _model(0)       # the first layer shows: nothing to add but the near black
    paints.repaint(doc, bin_, pal, pal, ("ship", {"panel": sm}, None), tmp_path)
    assert max(doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3]) < 0.1


def test_the_second_layers_shine_picture_counts(tmp_path):
    """The Hawk's and Corsair's atlases turned into white chrome."""
    sm = _panel(tmp_path, BlendLayer2DiffuseColor="0.17,0.17,0.17", BlendLayer2SpecularColor="1,1,1")
    doc, bin_ = _model(255)
    assert min(blendpaint.layered_look(doc, bin_, 0, sm, tmp_path)[1]) > 0.9
    Image.new("RGB", (8, 8), (40, 40, 40)).save(tmp_path / "shine.png")
    slot = {"slot": "TexSlot10", "role": "unknown", "export_path": "shine.png"}
    sm["texture_slots"].append(slot)
    assert max(blendpaint.layered_look(doc, bin_, 0, sm, tmp_path)[1]) < 0.05
    doc["materials"][0]["pbrMetallicRoughness"].update(baseColorTexture={"index": 0}, metallicFactor=0.0)
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is False
    slot["export_path"] = None      # a picture that didn't export: leave the panel alone
    assert blendpaint.layered_look(doc, bin_, 0, sm, tmp_path) is None


def test_layers_that_look_alike_stay_as_exported(tmp_path):
    sm = _panel(tmp_path, BlendLayer2DiffuseColor="0.17,0.17,0.17", BlendLayer2SpecularColor="0.04,0.04,0.04")
    doc, bin_ = _model(255)
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    pbr["baseColorTexture"], pbr["metallicFactor"] = {"index": 0}, 0.0
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is False
    # paint that was exported as metal (the Renegade's black panels) keeps its picture
    pbr["metallicFactor"] = 1.0
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is True
    assert pbr["metallicFactor"] == 0.0 and "baseColorTexture" in pbr and max(pbr["baseColorFactor"]) <= 1.0
    # a print's model without the picture would show the bare tint (the 890's atlas)
    del pbr["baseColorTexture"]
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is True
    assert np.allclose(pbr["baseColorFactor"][:3], blendpaint.layered_look(doc, bin_, 0, sm, tmp_path)[0], atol=0.05)


def test_an_atlas_of_chrome_and_paint_is_drawn_spot_by_spot(tmp_path):
    """The Cyclone's dark steps and bumper were as light as the chrome on the same sheet."""
    sm = _panel(tmp_path, BlendFactor=9, BlendLayer2DiffuseColor="1,1,1", BlendLayer2SpecularColor="1,1,1")
    sm["texture_slots"].append({"slot": "TexSlot10", "export_path": "shine.png"})
    paint, shine = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 220, np.uint8)
    paint[:, 4:], shine[:, 4:] = 40, 50
    Image.fromarray(paint).save(tmp_path / "over.png")
    Image.fromarray(shine).save(tmp_path / "shine.png")
    doc, bin_ = _model(255)
    uv = np.array([[0.9, 0.1]] * 3, np.float32).tobytes()
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(uv)})
    doc["accessors"].append({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"})
    bin_ += uv
    doc["meshes"][0]["name"] = "chrome"
    prim = doc["meshes"][0]["primitives"][0]
    doc["meshes"].append({"name": "step", "primitives": [{**prim, "attributes": {**prim["attributes"], "TEXCOORD_0": 3}}]})
    m = doc["materials"][0]
    done, out = paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)
    assert done and len(out) == len(bin_) and "baseColorTexture" not in m["pbrMetallicRoughness"]
    tones = m["extras"][models.TONE]        # a print has no pictures: each part's own color
    assert min(tones["chrome"]) > 0.6 and max(tones["step"]) < 0.06
    m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 7}
    done, out = paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)
    pbr = m["pbrMetallicRoughness"]
    assert done and len(out) > len(bin_) and pbr["baseColorTexture"]["index"] != 7

    def picture(key):
        v = doc["bufferViews"][doc["images"][doc["textures"][pbr[key]["index"]]["source"]]["bufferView"]]
        return np.asarray(Image.open(io.BytesIO(out[v["byteOffset"]:v["byteOffset"] + v["byteLength"]])))
    color, metal = picture("baseColorTexture"), picture("metallicRoughnessTexture")[..., 2]
    assert color[0, 0].min() > 200 and color[0, 7].max() < 70 and metal[0, 0] == 255 and metal[0, 7] == 0


def test_a_plain_white_atlas_shows_its_layers_picture(tmp_path):
    """The Nova's missile launchers were white."""
    a = np.zeros((8, 8, 3), np.uint8)
    a[:4] = 50
    a[4:] = 120         # (dark by itself, which kept the launchers white at first)
    Image.fromarray(a).save(tmp_path / "atlas.png")
    sm = {"shader_family": "HardSurface", "layer_manifest": [{"diffuse_export_path": "atlas.png", "texture_slots": [
        {"role": "base_color", "export_path": "atlas.png"}], "authored_attributes": [
        {"name": "TintColor", "value": "1,1,1"}, {"name": "PaletteTint", "value": "0"}]}]}
    assert paints._dark_by_itself(sm, tmp_path, {})
    doc, bin_ = _model(255)
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, 1]
    doc["materials"][0]["extras"][models.TONE] = {"": [1.0, 1.0, 1.0]}
    pal = {**paints.NO_PALETTE}
    paints.repaint(doc, bin_, pal, pal, ("ship", {"panel": sm}, None), tmp_path)
    m = doc["materials"][0]
    assert np.allclose(m["pbrMetallicRoughness"]["baseColorFactor"][:3], paints._linear(50), atol=1e-3)
    assert models.TONE not in m["extras"] and m["pbrMetallicRoughness"]["metallicFactor"] == 0.0


def test_an_atlas_too_dark_for_the_new_color_keeps_its_picture(tmp_path):
    """The Hawk's landing gear lost its many small pictures to one gray."""
    sm = _panel(tmp_path)
    doc, bin_ = _model(200)
    assert blendpaint.varied(doc, bin_, 0, sm, tmp_path) < 1e-6
    a = np.full((8, 8, 3), 10, np.uint8)
    a[:, 4:] = 120
    Image.fromarray(a).save(tmp_path / "over.png")
    prim = doc["meshes"][0]["primitives"][0]
    uv = np.array([[0.9, 0.1]] * 3, np.float32).tobytes()
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(uv)})
    doc["accessors"].append({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"})
    bin_ += uv
    doc["meshes"][0]["primitives"].append({**prim, "attributes": {**prim["attributes"], "TEXCOORD_0": 3}})
    assert blendpaint.varied(doc, bin_, 0, sm, tmp_path) > blendpaint.ATLAS
    # (one part shows the dark half, the other the light one, not the sheet's average)
    seen = (paints._linear(10) + paints._linear(120)) / 2
    assert np.allclose(blendpaint.layered_look(doc, bin_, 0, sm, tmp_path)[2], seen, atol=4e-3)
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    pbr["baseColorTexture"] = {"index": 0}
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is False and "baseColorTexture" in pbr
    del pbr["baseColorTexture"]         # a print's model has no picture to keep
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is True


def test_a_picture_a_touch_too_dark_stays(tmp_path):
    sm = _panel(tmp_path)
    doc, bin_ = _model(200)
    paint, shine, picture = blendpaint.layered_look(doc, bin_, 0, sm, tmp_path)
    color = paints._finish_color(paint, shine)
    for over, kept in ((1.05, True), (1.3, False)):
        pbr = doc["materials"][0]["pbrMetallicRoughness"] = {"baseColorTexture": {"index": 0}}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(blendpaint, "layered_look", lambda *a: (paint, shine, [max(color) / over] * 3))
            assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0]
        assert ("baseColorTexture" in pbr) is kept and max(pbr["baseColorFactor"]) <= 1.0


def test_painting_the_mounted_parts_leaves_the_hulls_pattern():
    """The Nova's hull printed plain green, only its turret in camo."""
    doc = {"meshes": [{"primitives": [{"material": k, "attributes": {"POSITION": 0, "TEXCOORD_1": 1}} for k in (0, 1)]}]}
    paints._name_pattern_uvs(doc, {0: 1})
    paints._name_pattern_uvs(doc, {1: 1}, others=True)
    assert all(p["attributes"].get(paints.PATTERN_UV) == 1 for p in doc["meshes"][0]["primitives"])
    paints._name_pattern_uvs(doc, {})
    assert not any(paints.PATTERN_UV in p["attributes"] for p in doc["meshes"][0]["primitives"])


def test_a_large_part_is_measured_all_over(tmp_path):
    """The Nox Kue's few large plates: the middle of a triangle says little about it."""
    a = np.zeros((8, 8, 3), np.uint8)
    a[:, 4:] = 255
    Image.fromarray(a).save(tmp_path / "half.png")
    doc, bin_ = _model(255)
    uv = np.array([[0, 0], [1, 0], [0, 1]], np.float32).tobytes()
    bin_ = bin_[:-len(uv)] + uv
    assert abs(blendpaint.average_seen(tmp_path, "half.png", blendpaint.spots(doc, bin_, 0))[0] - 0.25) < 0.02


def test_a_dark_second_picture_is_not_brightened(tmp_path):
    """The Hawk's gun mounts: the mask in the first slot is mid gray, the picture near black."""
    sm = _panel(tmp_path)
    Image.new("RGB", (8, 8), (20, 20, 20)).save(tmp_path / "over.png")
    Image.new("RGB", (8, 8), (180, 180, 180)).save(tmp_path / "bare.png")
    assert paints._dark_by_itself(sm, tmp_path, {})
    sm["authored_attributes"][0]["value"] = "%NORMAL_MAP"
    assert not paints._dark_by_itself(sm, tmp_path, {})


def test_a_panel_exported_in_its_shine_color_takes_its_paint(tmp_path):
    """The Idris's atlas, light brown metal instead of dark brown paint."""
    sm = _panel(tmp_path, BlendLayer2DiffuseColor="0.17,0.17,0.17", BlendLayer2SpecularColor="0.04,0.04,0.04")
    doc, bin_ = _model(255)
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    pbr.update(baseColorTexture={"index": 0}, baseColorFactor=[0.9, 0.9, 0.9, 1.0])
    assert paints._second_layer(doc, bin_, 0, sm, sm, tmp_path)[0] is True
    assert "baseColorTexture" in pbr and pbr["baseColorFactor"][0] < 0.3 and pbr["metallicFactor"] == 0.0


def test_brushed_metal_that_lost_its_shine_is_silver(tmp_path):
    """The Nox Kue's shells: the 300 series' brushed aluminum with a sixth of the shine."""
    def shell(**params):
        sm = _panel(tmp_path, BlendFactor=16, **{"BlendLayer2DiffuseColor": "0.117,0.127,0.136",
                                                 "BlendLayer2SpecularColor": "0.047,0.047,0.047", **params})
        sm["authored_attributes"][0]["value"] = "%NORMAL_MAP%BLENDLAYER%DETAIL_MAPPING%VERTCOLORS"
        sm["texture_slots"].append({"slot": "TexSlot13", "source_path": "Data/textures/detail/BrushedMetal_udm.tif"})
        return sm

    def look(sm):
        doc, bin_ = _model(139)
        doc["materials"][0]["pbrMetallicRoughness"].update(baseColorFactor=[0.033, 0.028, 0.022, 1.0], metallicFactor=0.0)
        paints.repaint(doc, bin_, {**paints.NO_PALETTE}, {**paints.NO_PALETTE}, ("ship", {"panel": sm}, None), tmp_path)
        return doc["materials"][0]["pbrMetallicRoughness"]
    Image.new("RGB", (8, 8), (102, 102, 102)).save(tmp_path / "over.png")
    pbr = look(shell())
    assert pbr["metallicFactor"] == 1.0 and min(pbr["baseColorFactor"][:3]) > 0.2
    # dark on purpose: more shine (the F7C), a dark paint (the Cutlass's cabin), no brushed map
    plain = shell()
    plain["texture_slots"].pop()
    for sm in (shell(BlendLayer2SpecularColor="0.091,0.091,0.091"), shell(BlendLayer2DiffuseColor="0,0,0"), plain):
        pbr = look(sm)
        assert pbr["metallicFactor"] == 0.0 and max(pbr["baseColorFactor"][:3]) < 0.1


def test_a_bronze_shine_over_black_is_bronze(tmp_path):
    """The Nox Kue's frame came out near black: its shine picture took three quarters away."""
    def look(paint, shine, picture=True):
        sm = _panel(tmp_path, BlendFactor=10.86, BlendFalloff=1.2, BlendLayer2DiffuseColor=paint, BlendLayer2SpecularColor=shine)
        sm["authored_attributes"][1:] = [{"name": "Diffuse", "value": "0.004,0.004,0.003"}, {"name": "Specular", "value": "0,0,0"}]
        if picture:
            sm["texture_slots"].append({"slot": "TexSlot10", "export_path": "shine.png"})
        doc, bin_ = _model(100)
        paints.repaint(doc, bin_, {**paints.NO_PALETTE}, {**paints.NO_PALETTE}, ("ship", {"panel": sm}, None), tmp_path)
        return blendpaint.colored_metal(sm), doc["materials"][0]["pbrMetallicRoughness"]
    Image.new("RGB", (8, 8), (133, 133, 133)).save(tmp_path / "shine.png")
    Image.new("RGB", (8, 8), (30, 30, 30)).save(tmp_path / "over.png")
    hit, pbr = look("0.025,0.025,0.025", "0.171,0.112,0.063")
    r, g, b = pbr["baseColorFactor"][:3]
    assert hit and pbr["metallicFactor"] == 1.0
    assert 0.12 < r < 0.18 and abs(g / r - 0.65) < 0.02 and abs(b / r - 0.37) < 0.02
    assert not look("0.025,0.025,0.025", "0.171,0.14,0.12")[0]       # nearly gray
    assert not look("0.1,0.08,0.06", "0.171,0.112,0.063")[0]         # a paint of its own
    assert not look("0.025,0.025,0.025", "0.078,0.05,0.02")[0]       # a dull one
    assert not look("0.025,0.025,0.025", "0.397,0.275,0.171")[0]     # the ROC-DS's wheel rings, dark brass
    assert not look("0.025,0.025,0.025", "0.171,0.112,0.063", False)[0]
