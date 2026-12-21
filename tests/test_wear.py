import io

import numpy as np
import pytest
from PIL import Image

from scsandbox import models, paints

TINT, WEAR, TEXTURE = 0.6, 0.03, 0.9   # white paint, near-black wear, the paint's flat texture


def _png(a):
    buf = io.BytesIO()
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype("uint8"), "RGB").save(buf, "PNG")
    return buf.getvalue()


def _mask():
    """A blotchy wear mask."""
    y, x = np.mgrid[0:64, 0:64] / 64.0
    m = 0.5 + 0.25 * np.sin(x * 19) * np.cos(y * 13) + 0.2 * np.sin((x + y) * 31)
    return np.repeat(m[..., None], 3, 2)


def _material(tint, color, mask, base="synthetic/painted_metal_02", **extras):
    return {"name": "panel",
            "extras": {"layers": [{"path": f"materials/layers/{base}.mtl", "tint_color": tint},
                                  {"path": "materials/layers/metal/weapon_bare_01.mtl", "tint_color": [WEAR] * 3}],
                       **extras},
            "occlusionTexture": {"index": mask},
            "pbrMetallicRoughness": {"baseColorFactor": [*tint, 1.0], "baseColorTexture": {"index": color},
                                     "metallicFactor": 1.0}}


def _glb(path, images, materials):
    doc, bin_ = {"asset": {"version": "2.0"}, "materials": []}, b""
    for a in images:
        bin_, _ = paints._add_texture(doc, bin_, _png(a))
    doc["materials"] = materials
    models._write_glb(path, doc, bin_)
    return path


def _baked(tint, mask, wear=WEAR):
    return (1 - mask) * np.array(tint) * TEXTURE + mask * wear


def _materials(path):
    return models._read_glb(path)[0]["materials"]


def test_baked_wear_comes_off_and_the_paint_color_stays(tmp_path):
    mask, white, red = _mask(), [TINT] * 3, [0.55, 0.0, 0.0]
    glb = _glb(tmp_path / "bomb.glb", [_baked(white, mask), _baked(red, mask), mask],
               [_material(white, 0, 2), _material(red, 1, 2), _material(white, 0, 2, base="metal/aluminum_polished_01")])
    assert models.clean_wear(glb, log=lambda *_: None) == 3
    k = models._srgb_to_linear(TEXTURE)
    # StarBreaker 0.4 marks them all metallic: the paint left behind isn't, bare metal is
    for m, tint, metal in zip(_materials(glb), (white, red, white), (0.0, 0.0, 1.0)):
        assert "occlusionTexture" not in m and "baseColorTexture" not in m["pbrMetallicRoughness"]
        assert m["pbrMetallicRoughness"]["metallicFactor"] == metal
        assert m["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*(c * k for c in tint), 1.0], abs=0.01)
    stamp = glb.stat().st_mtime_ns
    assert models.clean_wear(glb, log=lambda *_: None) == 0   # once per model
    assert glb.stat().st_mtime_ns == stamp


def test_wear_lighter_than_a_dark_paint_comes_off_too(tmp_path):
    mask, dark = _mask(), [0.1, 0.12, 0.15]
    glb = _glb(tmp_path / "pipe.glb", [_baked(dark, mask, wear=0.55), mask], [_material(dark, 0, 1)])
    assert models.clean_wear(glb, log=lambda *_: None) == 1
    r, g, b, _ = _materials(glb)[0]["pbrMetallicRoughness"]["baseColorFactor"]
    assert r < g < b < 0.15


def _texture(path, m):
    doc, bin_, _ = models._read_glb(path)
    view = doc["bufferViews"][doc["images"][doc["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]["bufferView"]]
    o = view.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(bin_[o:o + view["byteLength"]])).convert("RGB"), float) / 255.0


def _palette(color):
    return {"primary": color, "secondary": color, "tertiary": color, "spec": {"primary": [0.04] * 3}}


def test_palette_paint_keeps_its_palette_color_and_takes_a_flat_texture(tmp_path):
    """A material in a palette color keeps it as its factor (painting swaps it there);
    the blotchy texture gives way to a flat one in the paint's own color."""
    mask, white, green = _mask(), [TINT] * 3, [0.2, 0.24, 0.16, 1.0]
    body = _material(white, 0, 1, palette_tint=1)
    body["pbrMetallicRoughness"]["baseColorFactor"] = list(green)
    glb = _glb(tmp_path / "medgun.glb", [_baked(white, mask), mask], [body])
    assert models.clean_wear(glb, log=lambda *_: None) == 1
    m = _materials(glb)[0]
    assert m["pbrMetallicRoughness"]["baseColorFactor"] == green and "occlusionTexture" not in m
    tex = _texture(glb, m)
    assert tex.std() < 1e-3 and tex.mean() == pytest.approx(models._linear_to_srgb(TINT * models._srgb_to_linear(TEXTURE)), abs=0.01)
    # a paint still finds the palette color and swaps it
    doc, bin_, _ = models._read_glb(glb)
    bin_, n = paints.repaint(doc, bin_, _palette(green[:3]), _palette([0.5, 0.1, 0.1]))
    assert n == 1 and doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == [0.5, 0.1, 0.1]


def test_models_cleaned_by_the_first_rules_get_their_palette_paint_cleaned(tmp_path):
    """The first rules skipped palette materials and kept their textures, so a model they
    cleaned is checked again and only those are done now."""
    mask, white = _mask(), [TINT] * 3
    glb = _glb(tmp_path / "medgun.glb", [_baked(white, mask), mask],
               [_material(white, 0, 1), _material(white, 0, 1, palette_tint=1)])
    doc, bin_, version = models._read_glb(glb)
    del doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"], doc["materials"][0]["occlusionTexture"]
    models._write_glb(glb, doc, bin_, version)                   # as the first rules left it
    glb.with_name(glb.name + ".wear").write_text(f"1:{glb.stat().st_mtime_ns}")
    assert models.clean_wear(glb, log=lambda *_: None) == 1
    a, b = _materials(glb)
    assert "baseColorTexture" not in a["pbrMetallicRoughness"] and "occlusionTexture" not in b
    assert _texture(glb, b).std() < 1e-3


def test_real_occlusion_and_plain_textures_are_left_alone(tmp_path):
    mask, white = _mask(), [TINT] * 3
    noise = np.repeat(np.random.default_rng(1).random((64, 64, 1)), 3, 2)
    no_layers = _material(white, 0, 1)
    del no_layers["extras"]["layers"]
    dark = _material(white, 4, 1, palette_tint=1)           # paint end near black under a white
    materials = [dark,                                      # tint: not this layer's paint
                 _material(white, 2, 1),                   # shading painted in: dark where the map is dark
                 _material(white, 3, 1),                   # a texture that doesn't follow the map
                 no_layers]
    glb = _glb(tmp_path / "ship.glb", [_baked(white, mask), mask, mask * TINT * TEXTURE, noise,
                                       _baked([0.002] * 3, mask, wear=0.12)], materials)
    before = _materials(glb)
    assert models.clean_wear(glb, log=lambda *_: None) == 0
    assert _materials(glb) == before
