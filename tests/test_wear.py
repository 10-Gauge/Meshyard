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


def test_palette_colors_real_occlusion_and_plain_textures_are_left_alone(tmp_path):
    mask, white = _mask(), [TINT] * 3
    noise = np.repeat(np.random.default_rng(1).random((64, 64, 1)), 3, 2)
    no_layers = _material(white, 0, 1)
    del no_layers["extras"]["layers"]
    materials = [_material(white, 0, 1, palette_tint=1),   # the ship's palette colors it
                 _material(white, 2, 1),                   # shading painted in: dark where the map is dark
                 _material(white, 3, 1),                   # a texture that doesn't follow the map
                 no_layers]
    glb = _glb(tmp_path / "ship.glb", [_baked(white, mask), mask, mask * TINT * TEXTURE, noise], materials)
    before = _materials(glb)
    assert models.clean_wear(glb, log=lambda *_: None) == 0
    assert _materials(glb) == before
