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


def test_the_metal_fix_leaves_painted_clothes_alone(tmp_path):
    glb, doc, bin_ = _doc(tmp_path, JACKET)
    bin_, _ = wearpaint.paint_doc(doc, bin_, _mask)
    models._write_glb(glb, doc, bin_, 2)

    def shown():
        d = models._read_glb(glb)[0]
        return [d["materials"][p["material"]]["pbrMetallicRoughness"] for me in d["meshes"] for p in me["primitives"]]
    before = shown()
    models.fix_metal_color(glb)
    assert shown() == before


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
    assert wearpaint.layer_color(metal, pal) == (pytest.approx([.25, .25, .25]), True)


def test_a_tint_colors_metal_unless_it_is_for_the_diffuse_only():
    gold = _layer("BaseLayer1", 0, (.8, .45, .18), (.01, .01, .01), (1, 1, 1), mode=2)
    assert wearpaint.layer_color(gold, None) == (pytest.approx([.8, .45, .18]), True)
    dark = _layer("BaseLayer1", 0, (.1, .1, .1), (.01, .01, .01), (1, 1, 1), mode=0)
    assert wearpaint.layer_color(dark, None) == (pytest.approx([.1, .1, .1]), True)        # still metal
    black = _layer("BaseLayer1", 0, (0, 0, 0), (.01, .01, .01), (1, 1, 1), mode=2)
    assert wearpaint.layer_color(black, None) == ([0, 0, 0], False)                        # but not a black hole
    plain = _layer("BaseLayer1", 0, (.8, .45, .18), (.01, .01, .01), (.6, .6, .6), mode=1)
    assert wearpaint.layer_color(plain, None) == (pytest.approx([.6, .6, .6]), True)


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


def _packed(uv):
    """Vertex colors that place points on a decal sheet, as the game packs them."""
    import math
    out = []
    for u, v in uv:
        a, b = (int(math.floor((x + 0.5) / 4 * 4095 + 0.5)) for x in (u, v))
        n = (a << 12) | b
        out.append([n >> 16, (n >> 8) & 255, n & 255, 255])
    return np.array(out, np.uint8)


def test_decal_places_are_read_from_vertex_colors():
    uv = np.array([[2.25, .5], [0, 0], [2.9, .75]])
    assert np.allclose(wearpaint.decal_uv(_packed(uv)), uv, atol=.001)
    assert np.allclose(wearpaint.decal_uv(_packed(uv).astype(np.float32) / 255), uv, atol=.001)
    assert np.isnan(wearpaint.decal_uv(np.full((1, 4), 255, np.uint8))).all()      # a mesh without any


def _sheet(path):
    """Clear, with a red square in the middle of its left half."""
    s = np.zeros((64, 64, 4), np.float32)
    s[16:48, 8:24] = [1, 0, 0, 1]
    return s


def _with_decals(doc, bin_, uv):
    from scsandbox.paints import _add_array
    bin_, ai = _add_array(doc, bin_, np.zeros((len(uv), 4), np.float32), False)
    view = doc["bufferViews"][doc["accessors"][ai]["bufferView"]]
    raw = bytearray(bin_)
    raw[view["byteOffset"]:view["byteOffset"] + 16 * len(uv)] = (_packed(uv).astype(np.float32) / 255).tobytes()
    for p in doc["meshes"][0]["primitives"]:
        p["attributes"]["COLOR_0"] = ai
    sem = doc["materials"][0]["extras"]["semantic"]
    sem["texture_slots"].append({"slot": "TexSlot9", "role": "decal_sheet", "path": "Objects/x_decals.tif"})
    sem["authored_attributes"] = [{"name": "StringGenMask", "value": "%NORMAL_MAP%BLEND_MAP%DECALS"}]
    return bytes(raw)


def test_a_logo_is_drawn_where_the_mesh_puts_it(tmp_path):
    from scsandbox import patterns
    glb, doc, bin_ = _doc(tmp_path, JACKET[1:2])
    n = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"]
    uv = np.full((n, 2), [2.9, .9])                                    # a clear spot of the sheet
    uv[:4] = [[2, 0], [2.5, 0], [2.5, 1], [2, 1]]                      # the first square shows its left half
    bin_ = _with_decals(doc, bin_, uv)
    bin_, _ = wearpaint.paint_doc(doc, bin_, _mask, load_sheet=_sheet)
    models._write_glb(glb, doc, bin_, 2)
    sc = trimesh.load(str(glb), force="scene")
    marked = [g for g in sc.geometry.values() if g.visual.material.baseColorTexture is not None]
    assert len(marked) == 1 and len(marked[0].faces) == 2
    pattern = patterns.of_part(marked[0])                              # painted prints find it too
    at = pattern.colors[pattern.at(np.array([[.5, .5], [.02, .02]]))]
    assert at[0][0] > 200 and at[0][1] < 60                            # red in the middle
    assert max(at[1]) < 60                                             # the cloth beside it
    # the same material without the flag has the image but doesn't draw it
    _, doc, bin_ = _doc(tmp_path, JACKET[1:2])
    bin_ = _with_decals(doc, bin_, uv)
    doc["materials"][0]["extras"]["semantic"]["authored_attributes"][0]["value"] = "%NORMAL_MAP%BLEND_MAP"
    wearpaint.paint_doc(doc, bin_, _mask, load_sheet=_sheet)
    assert not doc.get("images")


def test_a_triangle_with_two_layers_shows_the_blend_map(tmp_path):
    def fine(path):         # stripes far narrower than the squares
        m = np.zeros((64, 64, 3))
        m[:, np.arange(64) % 16 < 8, 1] = 1
        m[:, np.arange(64) % 16 >= 8, 2] = 1
        return m
    glb, doc, bin_ = _doc(tmp_path, JACKET)
    bin_, _ = wearpaint.paint_doc(doc, bin_, fine)
    used = {p["material"] for me in doc["meshes"] for p in me["primitives"]}
    assert used and all("baseColorTexture" in doc["materials"][i]["pbrMetallicRoughness"] for i in used)
    models._write_glb(glb, doc, bin_, 2)
    g = next(iter(trimesh.load(str(glb), force="scene").geometry.values()))
    seen = np.asarray(g.visual.material.baseColorTexture.convert("RGB"))
    assert len(np.unique(seen.reshape(-1, 3), axis=0)) == 2
    # parts all in one layer stay plain, with no image to load
    _, doc, bin_ = _doc(tmp_path, JACKET)
    wearpaint.paint_doc(doc, bin_, _mask)
    assert not doc.get("images")


def test_a_thin_line_of_stitches_leaves_a_color_edge_whole():
    look = np.zeros((64, 64), np.uint8)
    look[32:] = 1                                       # two colors, half and half
    colors = np.array([[1, 1, 1], [0, 0, .5], [0, 0, 0], [0, 0, 0]], np.float32)
    uv, faces = np.array([[0, 0], [1, 0], [0, 1]], float), np.array([[0, 1, 2]])
    stitches, logo = np.ones((64, 64, 4)) * [.5, .5, .5, 0], np.ones((64, 64, 4)) * [.8, 0, 0, 0]
    stitches[4:7, :, 3] = 1
    logo[4:, :, 3] = 1
    matters = lambda sheet: wearpaint.edge_matters_more(look, colors, uv, sheet, uv, faces, 0)  # noqa: E731
    assert matters(stitches).all() and not matters(logo).any()
    # ink over the edge hides it, also in the color of the layer
    logo[..., :3] = 1
    assert not matters(logo).any()


def test_worn_models_with_older_colors_are_made_again(tmp_path, monkeypatch):
    glb, doc, bin_ = _doc(tmp_path, JACKET)
    models._write_glb(glb, doc, bin_, 2)
    assert not wearpaint.is_current(glb)
    item = {"subcategory": "characters/human/clothing/pu_clothing/clothing_torso0"}
    monkeypatch.setattr(models, "_record", lambda install, asset: None)
    monkeypatch.setattr(models, "item_geometry_tag", lambda record: "Male")
    monkeypatch.setattr(models, "worn_geometry_tag", lambda record: "Male")
    assert models._old_worn_colors(None, item, glb)
    assert not models._old_worn_colors(None, {"subcategory": "entities/spaceships"}, glb)      # never a ship
    monkeypatch.setattr(wearpaint, "_mask_loader", lambda *a: _mask)
    monkeypatch.setattr(wearpaint, "_means_loader", lambda *a: lambda layer: None)
    wearpaint.paint_worn(glb, None, {})
    assert wearpaint.is_current(glb) and not models._old_worn_colors(None, item, glb)


def test_a_visor_takes_the_tint_of_its_glass():
    def glass(diffuse, flags="%REFRACTION"):
        return {"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}, "extras": {"shader": "GlassPBR", "semantic": {
            "authored_attributes": [{"name": "Diffuse", "value": diffuse}, {"name": "StringGenMask", "value": flags}]}}}
    doc = {"materials": [glass("0.1,0.2,0.5"), glass("1,1,1"), glass("0.1,0.2,0.5", "%USE_TINT_PALETTE")]}
    wearpaint.paint_doc(doc, b"", lambda p: None)
    assert [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in doc["materials"]] == [[.1, .2, .5], [1, 1, 1], [1, 1, 1]]


def test_parts_share_long_arrays_for_different_points():
    shared = wearpaint._Shared()
    a, b, c = (np.full((6, 2), v, np.float32) for v in (1, 2, 3))
    assert shared.place(a, np.array([0, 1])) == 0
    assert shared.place(b, np.array([2, 3])) == 0
    assert shared.place(c, np.array([3, 4])) == 1               # point 3 already says something else
    assert shared.place(a, np.array([1, 5])) == 0               # the same there
    assert shared.arrays[0][:, 0].tolist() == [1, 1, 2, 2, 0, 1]


def test_images_of_few_colors_get_a_palette_and_stay_the_same():
    from PIL import Image
    few = Image.fromarray(np.random.default_rng(0).integers(0, 3, (40, 40, 3), np.uint8) * 100)
    many = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 40, 3), np.uint8))
    small = wearpaint._few_colors(few)
    assert small.mode == "P" and small.convert("RGB").tobytes() == few.tobytes()
    assert wearpaint._few_colors(many) is many


@pytest.mark.parametrize("bent", [False, True])
def test_compact_leaves_out_what_nothing_uses(bent):
    from scsandbox import models, paints
    doc, bin_ = {"buffers": [{"byteLength": 0}]}, b""
    pos = np.arange(12, dtype=np.float32).reshape(4, 3)
    bin_, p = paints._add_array(doc, bin_, pos, True)
    bin_, _ = paints._add_array(doc, bin_, pos + 1, False)              # replaced, nothing uses it
    bin_, w = paints._add_array(doc, bin_, np.ones((4, 4), np.float32), False)
    bin_, i = paints._add_array(doc, bin_, np.array([0, 1, 2, 1, 2, 3], np.uint32), False, indices=True)
    bin_, old = paints._add_texture(doc, bin_, b"unused image")
    bin_, new = paints._add_texture(doc, bin_, b"image")
    doc["textures"] = [doc["textures"][new]]
    back = np.eye(4, dtype=np.float32)
    back[3, 0] = -1.0                                                   # (in columns)
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": 64})
    doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": 1, "type": "MAT4"})
    bin_ += back.tobytes()
    doc |= {"meshes": [{"primitives": [{"attributes": {"POSITION": p, "WEIGHTS_0": w}, "indices": i}]}],
            "nodes": [{"mesh": 0, "skin": 0}, {"translation": [3.0 if bent else 1.0, 0, 0]}],
            "skins": [{"joints": [1], "inverseBindMatrices": len(doc["accessors"]) - 1}]}
    out = wearpaint.compact(doc, bin_)
    if bent:                                                            # its bones move it: left alone
        assert out == bin_ and "skins" in doc
        return
    prim = doc["meshes"][0]["primitives"][0]
    assert "skins" not in doc and "skin" not in doc["nodes"][0] and list(prim["attributes"]) == ["POSITION"]
    assert np.array_equal(models._accessor(doc, out, prim["attributes"]["POSITION"]), pos)
    faces = models._accessor(doc, out, prim["indices"])
    assert faces.dtype == np.uint16 and faces.ravel().tolist() == [0, 1, 2, 1, 2, 3]
    v = doc["bufferViews"][doc["images"][doc["textures"][0]["source"]]["bufferView"]]
    assert out[v["byteOffset"]:v["byteOffset"] + v["byteLength"]] == b"image"
    assert len(doc["accessors"]) == 2 and len(out) < 80 and doc["buffers"][0]["byteLength"] == len(out)
