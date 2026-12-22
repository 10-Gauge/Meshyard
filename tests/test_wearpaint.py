import numpy as np
import pytest
import trimesh

from scsandbox import models, wearpaint


def _layer(name, index, tint, diffuse=(1, 1, 1), spec=(.045, .045, .045), pal=0, mode=None):
    la = {"index": index, "name": name, "tint_color": list(tint), "palette_tint": pal,
          "layer_snapshot": {"diffuse": list(diffuse), "specular": list(spec)}}
    if mode is not None:
        la["resolved_material"] = {"authored_public_params": [{"name": "TintMode", "value": str(mode)}]}
    return la


JACKET = [_layer("BaseLayer1", 0, (1, 1, 1), (0, 0, 0), (.55, .57, .57)),      # zipper metal
          _layer("BaseLayer2", 1, (.01, .01, .01)),
          _layer("BaseLayer3", 2, (.02, .03, .02)),
          _layer("BaseLayer4", 3, (.03, .07, .06)),
          _layer("WearLayer2", 4, (.5, .5, .5))]


def _doc(tmp_path, layers, palette=None, shader="LayerBlend_V2", params=None):
    """Four separate squares, each over one quarter of the blend map."""
    v, f, uv = [], [], []
    for i, (u0, v0) in enumerate([(0, 0), (.5, 0), (0, .5), (.5, .5)]):
        v += [[i, 0, 0], [i + .5, 0, 0], [i + .5, .5, 0], [i, .5, 0]]
        uv += [[u0 + .1, v0 + .1], [u0 + .4, v0 + .1], [u0 + .4, v0 + .4], [u0 + .1, v0 + .4]]
        f += [[4 * i, 4 * i + 1, 4 * i + 2], [4 * i, 4 * i + 2, 4 * i + 3]]
    uv = np.array(uv) * [1, -1] + [0, 1]      # trimesh flips v on export
    m = trimesh.Trimesh(v, f, process=False, visual=trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(name="main", baseColorFactor=[255, 255, 255, 255])))
    glb = tmp_path / "a.glb"
    trimesh.Scene(m).export(str(glb))
    doc, bin_, _ = models._read_glb(glb)
    doc["materials"][0]["extras"] = {"shader": shader, "semantic": {
        "layer_manifest": layers, "palette": palette or {}, "public_params": params or {},
        "texture_slots": [{"slot": "TexSlot12", "role": "blend_mask", "path": "Objects/x_blend.tif"}]}}
    return glb, doc, bin_


def _mask(path):
    m = np.zeros((8, 8, 3))
    m[:4, :4, 0] = 1      # red, green, blue and black quarters
    m[:4, 4:, 1] = 1
    m[4:, :4, 2] = 1
    return m


def _colors(glb, doc, bin_):
    models._write_glb(glb, doc, bin_, 2)
    sc = trimesh.load(str(glb), force="scene")
    out = {}
    for g in sc.geometry.values():
        g.remove_unreferenced_vertices()
        for x in np.unique(np.floor(g.vertices[:, 0])):
            out[int(x)] = tuple(g.visual.material.baseColorFactor[:3])
    return out


def test_each_triangle_takes_the_layer_the_blend_map_puts_there(tmp_path):
    glb, doc, bin_ = _doc(tmp_path, JACKET)
    doc["materials"][0]["occlusionTexture"] = {"index": 0}      # the export puts the wear mask here
    bin_, n = wearpaint.paint_doc(doc, bin_, _mask)
    assert n == 1
    used = {p["material"] for me in doc["meshes"] for p in me["primitives"]}
    assert not any("occlusionTexture" in doc["materials"][i] for i in used)
    got = _colors(glb, doc, bin_)
    want = [(.55, .57, .57), (.01, .01, .01), (.02, .03, .02), (.03, .07, .06)]
    for i, c in enumerate(want):
        assert np.allclose(np.array(got[i], float) / 255, c, atol=1 / 255)


def test_a_part_with_no_blend_map_keeps_its_color(tmp_path):
    _, doc, bin_ = _doc(tmp_path, JACKET)
    assert wearpaint.paint_doc(doc, bin_, lambda p: None)[1] == 0
    _, doc, bin_ = _doc(tmp_path, JACKET, shader="HardSurface")
    assert wearpaint.paint_doc(doc, bin_, _mask)[1] == 0


def test_layers_the_material_lacks_are_not_used():
    mask = _mask("")
    uv = np.array([[.1, .1], [.2, .1], [.1, .2]])       # on red: layer 1
    f = np.array([[0, 1, 2]])
    assert wearpaint.layer_of_faces(mask, uv, f, [0, 1, 2, 3]).tolist() == [0]
    assert wearpaint.layer_of_faces(mask, uv, f, [1, 2, 3])[0] in (1, 2, 3)


def test_palette_tints_the_layer_by_its_mode():
    pal = {"resolved_color": [.4, .5, .5], "resolved_finish": {"specular": [.6, .3, .1]}}
    cloth = _layer("BaseLayer2", 0, (.5, .5, .5), pal=1, mode=1)
    assert wearpaint.layer_color(cloth, pal) == (pytest.approx([.2, .25, .25]), False)
    metal = _layer("BaseLayer2", 0, (.5, .5, .5), (0, 0, 0), (.5, .5, .5), pal=1, mode=0)
    assert wearpaint.layer_color(metal, pal) == (pytest.approx([.6, .3, .1]), True)
    metal["palette_tint"] = 0                             # takes no palette entry
    assert wearpaint.layer_color(metal, pal) == (pytest.approx([.5, .5, .5]), True)


def test_hair_color_from_melanin_and_dye():
    blond, brown = (wearpaint.hair_color({"BaseMelanin": m}) for m in (.2, .8))
    assert sum(brown) < sum(blond) and brown[0] > brown[2]
    dyed = wearpaint.hair_color({"BaseMelanin": .8, "DyeAmount": 1, "DyeColor": "0.1,0.2,0.9"})
    assert dyed == pytest.approx([.1, .2, .9])


def test_layer_textures_color_the_layer():
    copper = _layer("BaseLayer1", 0, (1, 1, 1))
    assert wearpaint.layer_color(copper, None, {"TexSlot1": [.4, .2, .1]}) == (pytest.approx([.4, .2, .1]), False)
    # a white specular color scaled by a dark specular map is not metal
    silk = _layer("BaseLayer1", 0, (.3, .3, .3), spec=(1, 1, 1))
    assert wearpaint.layer_color(silk, None, {"TexSlot6": [.05, .05, .05]}) == (pytest.approx([.3, .3, .3]), False)
    assert wearpaint.layer_color(silk, None)[1]


def test_a_material_with_no_blend_map_is_all_its_first_layer(tmp_path):
    glb, doc, bin_ = _doc(tmp_path, JACKET[1:])
    doc["materials"][0]["extras"]["semantic"]["texture_slots"] = []
    bin_, n = wearpaint.paint_doc(doc, bin_, _mask)
    assert n == 1
    assert all(np.allclose(np.array(c, float) / 255, .01, atol=1 / 255) for c in _colors(glb, doc, bin_).values())


def test_layer_material_textures_are_read_by_slot():
    one = '<Material Shader="Layer"><Textures><Texture Map="TexSlot1" File="a_diff.tif"/><Texture Map="TexSlot2" File="$x"/></Textures></Material>'
    assert wearpaint.layer_textures(one) == {"TexSlot1": "a_diff.tif"}
    many = '<Material><SubMaterials>' + one.replace("<Material ", '<Material Name="a" ') + \
           '<Material Name="b"><Textures><Texture Map="TexSlot6" File="b_spec.tif"/></Textures></Material></SubMaterials></Material>'
    assert wearpaint.layer_textures(many, "B") == {"TexSlot6": "b_spec.tif"}
    assert wearpaint.layer_textures(many) == {"TexSlot1": "a_diff.tif"}


def test_texture_colors_are_read_from_the_game_once(monkeypatch, tmp_path):
    from PIL import Image
    runs = []

    def run(settings, command, install=None, **v):
        runs.append(command)
        if command == "extract_xml":
            f = tmp_path / "masks/layers/Data/Materials/Layers/metal/copper.mtl"
            f.parent.mkdir(parents=True)
            f.write_text('<Material><Textures><Texture Map="TexSlot1" File="textures/copper_diff.tif"/></Textures></Material>')
        else:
            assert v["input"] == "Data\\textures\\copper_diff.dds"
            Image.new("RGB", (4, 4), (255, 0, 0)).save(v["out"])
    monkeypatch.setattr(wearpaint.tools, "run", run)
    monkeypatch.setattr(models, "models_dir", lambda install: tmp_path)
    layer = {"path": "materials/layers/metal/copper.mtl"}
    for _ in range(2):
        assert wearpaint._means_loader(None, {}, print)(layer) == {"TexSlot1": [1.0, 0.0, 0.0]}
    assert runs == ["extract_xml", "decode_stencil"]
