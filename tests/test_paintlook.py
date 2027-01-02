"""How the 3D view lights a painted surface (paintlook.py)."""

import io

import numpy as np
import pytest
from PIL import Image

from scsandbox import paintlook, paints

PAL = {"primary": [0.0, 0.0, 0.0], "secondary": [0.2, 0.2, 0.2], "tertiary": [0.5, 0.0, 0.0],
       "spec": {"primary": [0.2, 0.1, 0.05], "secondary": [0.04] * 3, "tertiary": [0.3, 0.0, 0.0]},
       "gloss": {"primary": 0.9, "secondary": 0.5, "tertiary": 1.0},
       "decal": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]}


def panel(entry=1, mode=0, flags="", diffuse=(0.5, 0.5, 0.5), specular=(0.1, 0.1, 0.1), shading=0, **params):
    return {"shader_family": "HardSurface", "submaterial_name": "panel", "public_params": params,
            "authored_attributes": [{"name": "StringGenMask", "value": flags}], "texture_slots": [],
            "layer_manifest": [{"name": "Primary", "source_material_path": "Data/layers/Paint.mtl",
                                "authored_attributes": [{"name": "PaletteTint", "value": str(entry)}],
                                "tint_color": [1.0, 1.0, 1.0], "gloss_mult": 0.8, "uv_tiling": 2.0,
                                "layer_snapshot": {"diffuse": list(diffuse), "specular": list(specular), "shininess": 255.0},
                                "resolved_material": {"authored_public_params": [
                                    {"name": "TintMode", "value": str(mode)}, {"name": "ShadingModel", "value": str(shading)},
                                    {"name": "LayerTiling", "value": "3"}]}}]}


def test_color_and_shine_stay_apart():
    look = paintlook.surface(panel(), PAL)
    assert look["color"] == [0.0, 0.0, 0.0] and look["shine"] == [0.2, 0.1, 0.05]
    assert look["smooth"] == pytest.approx(0.72) and look["tiling"] == 6.0 and not look["coat"]


def test_a_layer_can_keep_the_palette_off_its_shine_or_its_color():
    plain = paintlook.surface(panel(2, paintlook.TINT_COLOR), PAL)
    assert plain["shine"] == [0.1] * 3 and plain["color"] == pytest.approx([0.1] * 3)
    metal = paintlook.surface(panel(1, paintlook.TINT_SHINE), PAL)
    assert metal["color"] == [0.5] * 3 and metal["shine"] == [0.2, 0.1, 0.05]
    assert paintlook.tint_mode(panel(1, 2)) == 2 and paintlook.tint_mode(None) == 0


def test_clear_coat_and_other_shaders():
    assert paintlook.surface(panel(shading=1), PAL)["coat"]
    assert paintlook.surface({**panel(), "shader_family": "Glass"}, PAL) is None


def stencil():
    a = np.zeros((8, 8, 3))
    a[:, :4, 0], a[:, :6, 1] = 1.0, 1.0     # red over green, and nothing at the right
    return a


def test_red_covers_green_and_only_stickers_shine():
    look = paintlook.surface(panel(2), PAL)
    sm = panel(2, StencilTintOverride=2, StencilSpecularColor="0,0,0.5", StencilGlossiness=0.4)
    color, shine, rough = paintlook.stencil_pictures(stencil(), look, sm, PAL)
    assert shine is None and rough is None
    assert color[16, 2] == pytest.approx([0.1, 0, 0]) and color[16, 20] == pytest.approx([0, 0.1, 0])
    assert color[16, 30] == pytest.approx(look["color"])
    sm = panel(2, flags="%STENCIL_MAP%STENCIL_AS_STICKER", StencilTintOverride=2, StencilSpecularColor="0,0,0.5", StencilGlossiness=0.4)
    _, shine, rough = paintlook.stencil_pictures(stencil(), look, sm, PAL)
    assert shine[16, 2] == pytest.approx([0, 0, 0.5]) and shine[16, 30] == pytest.approx(look["shine"])
    assert rough[16, 2] == pytest.approx(0.6) and rough[16, 30] == pytest.approx(1 - look["smooth"])


def scene(sm):
    return {"asset": {"version": "2.0"}, "buffers": [{"byteLength": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]}],
            "materials": [{"name": "ship_mtl_panel_01", "extras": {"source_name": "panel"}, "pbrMetallicRoughness": {
                "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1.0}}]}


def test_a_hull_panel_gets_the_livery_and_its_own_shine():
    sm = panel()
    doc = scene(sm)
    paints.game_looks(doc, b"", PAL, PAL, ("ship", {"panel": sm}, None), None)
    m = doc["materials"][0]
    assert m["extras"][paintlook.LOOK] and m["pbrMetallicRoughness"]["metallicFactor"] == 0.0
    assert m["extensions"]["KHR_materials_specular"]["specularColorFactor"] == pytest.approx([5.0, 2.5, 1.25])
    assert m["extras"][paintlook.SHOWN] == pytest.approx([0.2, 0.1, 0.05])
    assert "KHR_materials_specular" in doc["extensionsUsed"]


def test_glass_and_see_through_parts_are_left_alone():
    sm = panel()
    doc = scene(sm)
    doc["materials"][0]["alphaMode"] = "BLEND"
    before = repr(doc["materials"])
    paints.game_looks(doc, b"", PAL, PAL, ("ship", {"panel": sm}, None), None)
    assert repr(doc["materials"]) == before


def test_the_roughness_picture_follows_the_gloss(tmp_path):
    f = tmp_path / "r.png"
    Image.new("L", (2, 2), 128).save(f)     # the square root of one minus the smoothness
    out = np.asarray(Image.open(io.BytesIO(paintlook.Painter._roughness(f, 0.5))))
    assert out[0, 0, 1] / 255 == pytest.approx(1 - 0.5 * (1 - (128 / 255) ** 2), abs=0.01)


def painted(sm):
    doc = scene(sm)
    paints.repaint(doc, b"", {**PAL, "primary": [1.0] * 3}, PAL, ("ship", {"panel": sm}, None), None)
    return doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3]


def test_prints_keep_the_palette_off_a_layers_own_shine_or_color():
    assert painted(panel(1, 0))[0] > painted(panel(1, 0))[2]        # copper over black
    gray = painted(panel(1, paintlook.TINT_COLOR))
    assert gray == pytest.approx([0.025] * 3)
    assert painted(panel(1, paintlook.TINT_SHINE, diffuse=(0, 0, 0))) == pytest.approx([0.2, 0.1, 0.05], abs=0.01)


def test_only_the_viewers_models_take_the_look():
    tags = paints.models.FILE_TAG
    viewer = [v for v in tags if any(t in f"SHIP.{tags[v]}.glb" for t in paints.LOOKS)]
    assert sorted(viewer) == ["full", "preview"]


def test_a_black_paint_under_a_faint_pure_shine_shows_it_as_color():
    black, orange = [0.0, 0.0, 0.0], [0.044, 0.0075, 0.004]       # the Prowler Luminary's trim
    seen = paintlook.seen_shine(black, orange)
    assert seen == pytest.approx([4 * v for v in orange], rel=0.2)
    for color, shine in ((black, [0.04] * 3), (black, [0.4, 0.003, 0.01]), ([0.2, 0.2, 0.2], orange), (black, black),
                         ([0.015] * 3, orange)):
        assert paintlook.seen_shine(color, shine) == color       # gray, strong, a color of its own, none, dark gray


def test_a_sheen_turns_the_color_a_shine_stands_in_for():
    pal = {**PAL, "spec": {**PAL["spec"], "primary": [0.044, 0.0075, 0.004]}}
    for p, yes in ((pal, True), (PAL, False)):
        doc = scene(panel())
        paintlook.Painter(doc, b"", None, None).add(0, panel(), p)
        m = doc["materials"][0]
        assert m["extras"].get(paintlook.SHINE_PAINT, False) is yes
        assert (m["pbrMetallicRoughness"]["baseColorFactor"][0] > 0.1) is yes
