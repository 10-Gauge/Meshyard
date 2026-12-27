"""Paints a ship's record lists as whole material files (300 series, Apollo, Hermes, PTV)."""

import json

import numpy as np
import pytest
from PIL import Image

from scsandbox import catalog, models, paints, shipmaterials, tools

ROOT = "file://./../../../libs/foundry/records/tintpalettes/"


def _variant(tags, mtl="", palette=None):
    return {"_Type_": "SMaterialNodeParams", "Tags": tags, "Material": {"path": mtl}, "Palette": {"RootRecord": palette}}


def _record(own, variants, worn=None):
    ports = [{"itemPortName": "hardpoint_paint", "entityClassName": worn}] if worn else []
    return {"_RecordValue_": {"Components": [
        {"_Type_": "SGeometryResourceParams",
         "Geometry": {"_Type_": "SGeometryNodeParams", "Tags": "", "SubGeometry": [],
                      "Geometry": {"Geometry": {"path": "ship.cga"}, "Material": {"path": own}, "Palette": {"RootRecord": None}}},
         "Material": {"materialVariants": variants}},
        {"loadout": {"entries": ports}}]}}


def test_paints_listed_as_materials_are_found():
    rec = _record("objects/a/ship_a.mtl", [
        _variant("Paint_Ship_Red", "objects\\a\\ship_b.mtl", ROOT + "brand/x/red.json"),
        _variant("Paint_Ship_Orange", "", ROOT + "brand/x/orange.json"),
        _variant("ship_red_white, ship_blue", "objects/a/ship_c.mtl"),
        _variant("Paint_Ship_Special", "objects/a/Ship_A.mtl"),     # the look it has anyway
        _variant("", "objects/a/ship_d.mtl")])
    assert paints._swaps_in(rec) == {
        "Paint_Ship_Red": ("objects/a/ship_b.mtl", "libs/foundry/records/tintpalettes/brand/x/red.json"),
        "Paint_Ship_Orange": ("", "libs/foundry/records/tintpalettes/brand/x/orange.json"),
        "ship_red_white": ("objects/a/ship_c.mtl", ""), "ship_blue": ("objects/a/ship_c.mtl", "")}


def test_the_paint_a_ship_comes_with_is_its_default():
    rec = _record("a/300i_black.mtl", [_variant("300i_Base", "a/300i_white.mtl"), _variant("300i_Red", "a/300i_red.mtl")],
                  worn="Paint_300i_Base")
    swaps = paints._swaps_in(rec)
    assert paints._stock_swap(rec, swaps) == "300i_Base"
    assert paints._stock_swap(_record("a.mtl", []), swaps) == ""


ILLUM = '<Material Name="{n}" Shader="Illum" StringGenMask="{f}" Diffuse="{d}" Specular="0.04,0.04,0.04">' \
        '<Textures>{t}</Textures><PublicParams {p}/></Material>'


def _illum(name, diffuse="0.1,0.1,0.1", flags="", tex="", **params):
    return ILLUM.format(n=name, f=flags, d=diffuse, p=" ".join(f'{k}="{v}"' for k, v in params.items()),
                        t="".join(f'<Texture Map="{k}" File="{v}"/>' for k, v in (tex or {}).items()))


def _mtl(*subs, **attrs):
    return f"<Material {' '.join(f'{k}=' + chr(34) + v + chr(34) for k, v in attrs.items())}><SubMaterials>{''.join(subs)}</SubMaterials></Material>"


def test_a_blend_layer_covers_the_primer_under_it():
    subs = dict(shipmaterials.read(_mtl(
        _illum("body", flags="%BLENDLAYER", tex={"TexSlot1": "t/primer.tif", "TexSlot9": "t/paint.tif"},
               BlendLayer2DiffuseColor="0.6,0,0", BlendFactor="4"),
        _illum("half", diffuse="0,0,0", flags="%BLENDLAYER", tex={"TexSlot1": "t/primer.tif"},
               BlendLayer2DiffuseColor="0.6,0,0", BlendFactor="1"),
        _illum("plain", diffuse="0.2,0.3,0.4", tex={"TexSlot1": "t/primer.tif"})), []))
    assert subs["body"]["look"]["color"] == [0.6, 0, 0] and subs["body"]["look"]["texture"] == "t/paint.tif"
    assert subs["half"]["look"]["color"] == [0.3, 0, 0] and subs["half"]["look"]["texture"] == "t/primer.tif"
    assert subs["plain"]["look"]["color"] == [0.2, 0.3, 0.4] and not subs["plain"]["look"].get("blend")


def test_a_dark_car_paint_shows_the_color_of_its_shine():
    car = '<Material Name="{}" Shader="Layer" Diffuse="{}" Specular="0.05,0.1,0.5"/>'
    subs = dict(shipmaterials.read(_mtl(car.format("dark", "0,0,0"), car.format("light", "0.8,0.8,0.8")), []))
    assert subs["dark"]["look"]["color"] == [0.05, 0.1, 0.5]
    assert subs["light"]["look"]["color"] == [0.8, 0.8, 0.8]


def test_only_panels_that_differ_between_the_files_take_the_paint():
    a = _mtl(_illum("body", "1,1,1"), _illum("rubber"), _illum("logo", "1,1,1", "%DECAL"))
    b = _mtl(_illum("body", "1,0,0"), _illum("rubber"), _illum("logo", "0,0,0", "%DECAL"))
    assert shipmaterials.paint_names([a, b]) == {"body"}


def test_a_named_palette_counts_only_when_a_panel_uses_it():
    panel = '<Material Name="p" Shader="HardSurface"><MatLayers><Layer Path="x.mtl" PaletteTint="{}"/></MatLayers></Material>'
    assert shipmaterials.default_palette(_mtl(panel.format(1), DefaultPalette="Brand/x/y")) == "Brand/x/y"
    assert shipmaterials.default_palette(_mtl(panel.format(0), DefaultPalette="Brand/x/y")) == ""


def _doc(*names):
    return {"materials": [{"name": f"ship_a_mtl_{n}_0{i}", "extras": {"source_name": n},
                           "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1.0}}
                          for i, n in enumerate(names)]}


def test_repaint_uses_the_looks_and_drops_a_decal_without_an_image(tmp_path):
    base = shipmaterials.read(_mtl(_illum("body", "0,0,0"), _illum("lamp", "1,1,0"),
                                   _illum("logo", "1,1,1", "%DECAL", {"TexSlot1": "t/logo.tif"})), [])
    liv = shipmaterials.read(_mtl(_illum("body", "0.7,0,0"), _illum("lamp", "1,1,0"), _illum("logo", "1,1,1")), base)
    doc = _doc("body", "lamp", "logo")
    grey = {**paints.NO_PALETTE}
    _, n = paints.repaint(doc, b"", grey, grey, ("ship_a", dict(base), dict(liv)), tmp_path, stock=False)
    body, lamp, logo = (m["pbrMetallicRoughness"] for m in doc["materials"])
    assert body["baseColorFactor"] == [0.7, 0, 0, 1] and body["metallicFactor"] == 0.0
    assert lamp["baseColorFactor"] == [1, 1, 1, 1]          # the same in both files
    assert logo["baseColorFactor"][3] == 0.0 and doc["materials"][2]["alphaMode"] == "BLEND"
    assert n == 2


def test_a_panel_without_its_image_takes_the_images_average(tmp_path):
    Image.fromarray(np.full((8, 8, 3), 100, np.uint8)).save(tmp_path / "dark_TEX0.png")
    base = shipmaterials.read(_mtl(_illum("body", "0,0,0")), [])
    liv = shipmaterials.read(_mtl(_illum("body", "0.5,0.5,0.5", tex={"TexSlot1": "t/dark.tif"})), base)
    liv[0][1]["texture_slots"][0]["export_path"] = "dark_TEX0.png"
    doc = _doc("body")
    paints.repaint(doc, b"", paints.NO_PALETTE, paints.NO_PALETTE, ("ship_a", dict(base), dict(liv)), tmp_path, stock=False)
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0] == pytest.approx(0.5 * 0.1274, abs=0.002)


@pytest.fixture
def ship(tmp_path, monkeypatch):
    """A ship like the 300i: three paints, one of them another version's, and paint items."""
    rec = _record("Objects/s/ship_black.mtl", [_variant("300i_Base", "Objects/s/white.mtl"),
                                               _variant("300i_Red", "Objects/s/red.mtl"),
                                               _variant("350r_Gold", "Objects/s/gold.mtl")], worn="Paint_300i_Base")
    folder = tmp_path / "libs/paints"
    folder.mkdir(parents=True)
    (tmp_path / "ship.json").write_text(json.dumps(rec))
    rows = []
    for tag, fits, name in (("300i_Base", "300i_Paint", "Base"), ("300i_Red", "300i_Paint 350r_Paint", "Red Paint"),
                            ("350r_Gold", "350r_Paint", "Gold")):
        (folder / f"{tag}.json").write_text(json.dumps({"Tags": f"{fits} @{tag}"}))
        rows.append((f"Paint_{tag}", name, f"libs/paints/{tag}.json"))
    (folder / "intake.json").write_text(json.dumps({"Tags": "300i_Red"}))
    (folder / "gun.json").write_text(json.dumps({"Tags": "other"}))

    class Con:
        def execute(self, sql, args=()):
            self.rows = rows if "LIKE" in sql else [(f"libs/paints/{args[0]}.json",)]
            return self

        def fetchall(self):
            return self.rows

        def fetchone(self):
            return self.rows[0]

        def close(self):
            pass
    monkeypatch.setattr(catalog, "connect", lambda i: Con())
    monkeypatch.setattr(paints, "_records", lambda i: tmp_path)
    monkeypatch.setattr(paints, "ensure_palettes", lambda *a, **k: tmp_path)
    monkeypatch.setattr(models, "models_dir", lambda i: tmp_path / "models")
    return {"record": "Ship", "record_path": "ship.json", "category": "spaceships"}


def test_the_list_holds_the_paints_that_fit_the_ship(ship):
    assert paints.ship_paints(None, {}, ship) == [{"id": "default", "name": "Default"}, {"id": "300i_Red", "name": "Red Paint"}]


def test_a_ship_without_a_stock_paint_item_lists_all_its_paints(ship, tmp_path):
    rec = json.loads((tmp_path / "ship.json").read_text())
    rec["_RecordValue_"]["Components"][1]["loadout"]["entries"] = []
    (tmp_path / "ship.json").write_text(json.dumps(rec))
    # a template's paint item with a bare "@" belongs to no paint at all
    (tmp_path / "libs/paints/300i_Base.json").write_text(json.dumps({"Tags": "Marauder_Paint @"}))
    assert [p["id"] for p in paints.ship_paints(None, {}, ship)] == ["default", "300i_Base", "300i_Red", "350r_Gold"]


def test_mounted_parts_that_list_the_paint_wear_it(ship, monkeypatch):
    monkeypatch.setattr(paints, "mounted_items", lambda doc: {"intake", "gun"})
    assert paints.own_paint_items(None, {}, "300i_Red", swap=True) == {"gun"}


def test_a_material_file_is_extracted_once_with_its_folder(ship, tmp_path, monkeypatch):
    calls = []

    def run(settings, cmd, install=None, out=None, regex=None, **k):
        calls.append(regex)
        f = tmp_path / "models/materials/Data/Objects/s/red.mtl"
        f.parent.mkdir(parents=True)
        f.write_text("<Material/>")
    monkeypatch.setattr(tools, "run", run)
    for _ in range(2):
        assert shipmaterials.file_text(None, {}, "objects/s/Red.mtl") == "<Material/>"
    assert len(calls) == 1


def _coated(**params):
    return _illum("main", "1,1,1", "%SPECULAR_MAP%PAINT_MASK", {"TexSlot1": "Objects/Vehicles/Greycat/PTV/textures/diff.tif"},
                  Paint1Diff="0.8,0,0", Paint1Gloss="204", Paint2Diff="0,0.5,0", Paint2Opacity="0.5", **params)


def _cart(*mids):
    """A cart whose body has a small triangle around each of these points of the mask, and a
    frame without the mask's uv set."""
    doc, uv = _doc("main"), np.asarray([[u + a, v + b] for u, v in mids for a, b in ((-.01, -.01), (.01, -.01), (0, .02))], np.float32)
    bin_, k = paints._add_array(doc, b"", uv, False)
    bin_, i = paints._add_array(doc, bin_, np.arange(len(uv), dtype=np.uint32).reshape(-1, 1), False, indices=True)
    doc["meshes"] = [{"primitives": [{"material": 0, "indices": i, "attributes": {"POSITION": k, "TEXCOORD_0": k, "TEXCOORD_1": k}},
                                     {"material": 0, "attributes": {"POSITION": k, "TEXCOORD_0": k}}]}]
    return doc, bin_


def _coat(doc, bin_, root, mask, **params):
    base = shipmaterials.read(_mtl(_illum("main", "1,1,1")), [])
    liv = shipmaterials.read(_mtl(_coated(**params)), base)
    liv[0][1]["look"]["mask"] = mask
    return paints.repaint(doc, bin_, paints.NO_PALETTE, paints.NO_PALETTE, ("ship_a", dict(base), dict(liv)), root, stock=False)


def _coat_image(doc, bin_):
    import io
    view = doc["bufferViews"][-1]
    img = np.asarray(Image.open(io.BytesIO(bin_[view["byteOffset"]:view["byteOffset"] + view["byteLength"]])))
    return np.vectorize(paints._linear)(img)


def test_a_paint_mask_lays_each_coat_where_its_channel_says(tmp_path):
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[:, :3, 0] = 255        # the first coat, bare on the right
    mask[:2, :2, 1] = 255       # the second over a corner of it; alpha marks nothing
    Image.fromarray(mask, "RGBA").save(tmp_path / "mask.png")
    doc, bin_ = _cart((0.1, 0.1), (0.9, 0.5), (0.6, 0.6))
    bin_, n = _coat(doc, bin_, tmp_path, "mask.png")
    assert n == 1
    bare, body, frame = doc["meshes"][0]["primitives"]
    assert frame["material"] == bare["material"] == 0       # the bumper has the uv set, but no paint
    tris = lambda p: models._accessor(doc, bin_, p["indices"]).ravel().tolist()  # noqa: E731
    assert tris(body) == [0, 1, 2, 6, 7, 8] and tris(bare) == [3, 4, 5]
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == [1, 1, 1, 1]
    coat = doc["materials"][body["material"]]
    assert coat["extras"]["paint"] and "paint" not in doc["materials"][0]["extras"]
    assert coat["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(0.2)
    assert coat["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] == 1
    assert body["attributes"][paints.PATTERN_UV] == body["attributes"]["TEXCOORD_1"]    # prints find the pattern by it
    assert paints.PATTERN_UV not in bare["attributes"]
    lin = _coat_image(doc, bin_)
    assert lin[3, 0] == pytest.approx([0.8, 0, 0], abs=0.01)
    assert lin[0, 0] == pytest.approx([0.4, 0.25, 0], abs=0.01)
    assert lin[0, 3] == pytest.approx([1, 1, 1], abs=0.01)


def test_a_big_face_is_cut_where_the_masks_edge_runs_through_it(tmp_path):
    mask = np.zeros((64, 64, 4), np.uint8)
    mask[:, :32, 0] = 255                       # painted left of the middle
    Image.fromarray(mask, "RGBA").save(tmp_path / "mask.png")
    pos = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    uv = pos[:, :2] * 0.9 + 0.05
    doc = _doc("main")
    bin_, p = paints._add_array(doc, b"", pos, True)
    bin_, n = paints._add_array(doc, bin_, np.tile(np.float32([0, 0, 1]), (3, 1)), False)
    bin_, u = paints._add_array(doc, bin_, uv, False)
    doc["meshes"] = [{"primitives": [{"material": 0, "attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_1": u}}]}]
    bin_, _ = _coat(doc, bin_, tmp_path, "mask.png")
    get = lambda k: np.asarray(models._accessor(doc, bin_, k))  # noqa: E731
    area = {}
    for q in doc["meshes"][0]["primitives"]:
        t = get(q["attributes"]["POSITION"])[get(q["indices"]).ravel()].reshape(-1, 3, 3)
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert (cross[:, 2] > 0).all()          # still facing the same way
        area[q["material"]] = float(cross[:, 2].sum() / 2)
        assert get(q["attributes"]["NORMAL"]) == pytest.approx(np.tile([0, 0, 1], (len(get(q["attributes"]["NORMAL"])), 1)))
        side = get(q["attributes"]["TEXCOORD_1"])[get(q["indices"]).ravel()].reshape(-1, 3, 2).mean(axis=1)[:, 0]
        assert ((side < 0.5 + 0.02) if q["material"] else (side > 0.5 - 0.02)).all()
    assert area[0] + area[1] == pytest.approx(0.5, abs=1e-4) and area[1] == pytest.approx(0.375, abs=0.01)


def test_bare_faces_print_in_their_own_color_not_the_whole_bodys(tmp_path):
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[:, :2, 0] = 255
    Image.fromarray(mask, "RGBA").save(tmp_path / "mask.png")
    pic = np.full((4, 4, 3), 255, np.uint8)
    pic[:, 2:] = 0              # white where the paint goes, black bumper
    Image.fromarray(pic).save(tmp_path / "diff_TEX0.png")
    doc, bin_ = _cart((0.2, 0.5), (0.8, 0.5))
    # a real triangle in space for each, and the second uv set doubles as the first
    at = doc["meshes"][0]["primitives"][0]["attributes"]
    bin_, at["POSITION"] = paints._add_array(doc, bin_, np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2), True)
    del doc["meshes"][0]["primitives"][1]
    doc["meshes"][0]["name"] = "body"
    doc["materials"][0]["extras"][models.TONE] = {"body": [0.5] * 3, "seat": [0.2] * 3, "": [0.4] * 3}
    base = shipmaterials.read(_mtl(_illum("main", "1,1,1")), [])
    liv = shipmaterials.read(_mtl(_coated()), base)
    liv[0][1]["look"]["mask"] = "mask.png"
    liv[0][1]["texture_slots"][0]["export_path"] = "diff_TEX0.png"
    paints.repaint(doc, bin_, paints.NO_PALETTE, paints.NO_PALETTE, ("ship_a", dict(base), dict(liv)), tmp_path, stock=False)
    assert doc["materials"][0]["extras"][models.TONE] == {"body": [0.0] * 3, "seat": [0.2] * 3, "": [0.4] * 3}
    assert models.TONE not in doc["materials"][1]["extras"]


def test_paint_goes_a_little_past_its_masks_edge():
    marked = np.zeros((1000, 1000), bool)
    marked[:, :500] = True
    marked[200:203, 700] = True         # a thin mark
    grown, (y, x) = paints._grown(marked)
    assert grown[10, 505] and not grown[10, 506]
    assert x[10, 505] == x[10, 499] == 497 and y[10, 505] == 10     # from inside the soft edge
    assert x[10, 600] == 600 and x[201, 700] == 700


def test_a_light_relief_does_not_gray_the_paint_of_a_print(tmp_path):
    base = shipmaterials.read(_mtl(_illum("body", "0,0,0"), _illum("metal", "0,0,0")), [])
    liv = shipmaterials.read(_mtl(_illum("body", "0.9,0.9,0.9", tex={"TexSlot1": "t/tile.tif"}),
                                  _illum("metal", "0.5,0.5,0.5", tex={"TexSlot1": "t/dark.tif"})), base)
    for (_, sm), v in zip(liv, (160, 30)):
        name = sm["texture_slots"][0]["export_path"] = f"{v}.png"
        Image.fromarray(np.full((8, 8, 3), v, np.uint8)).save(tmp_path / name)
    doc = _doc("body", "metal")
    paints.repaint(doc, b"", paints.NO_PALETTE, paints.NO_PALETTE, ("ship_a", dict(base), dict(liv)), tmp_path, stock=False)
    body, metal = (m["pbrMetallicRoughness"]["baseColorFactor"][0] for m in doc["materials"])
    assert body == 0.9 and metal < 0.01


def test_a_mask_without_edge_blur_is_cut_clean(tmp_path):
    mask = np.zeros((2, 2, 4), np.uint8)
    mask[..., 0] = 255
    mask[0, :, 1] = 140         # lettering just over half gray
    Image.fromarray(mask, "RGBA").save(tmp_path / "mask.png")
    for blur, green in ((0, 0.25), (1, 0.137)):     # clean at full opacity (0.5), or as gray as the mask
        doc, bin_ = _cart((0.5, 0.5))
        bin_, _ = _coat(doc, bin_, tmp_path, "mask.png", Paint2EdgeBlur=blur)
        lin = _coat_image(doc, bin_)
        assert lin[0, 0, 1] >= green - 0.02 and (blur == 0 or lin[0, 0, 1] < green + 0.02)
        assert lin[1, 0] == pytest.approx([0.8, 0, 0], abs=0.01)


def test_a_paint_without_any_mask_covers_the_panel():
    doc, bin_ = _cart((0.5, 0.5))
    _coat(doc, bin_, None, None)
    assert doc["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] == [0.8, 0, 0, 1]


def test_a_plain_paint_goes_on_the_panels_the_other_paints_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(shipmaterials, "file_text", lambda *a: _mtl(_coated()))
    monkeypatch.setattr(shipmaterials, "_layer_finder", lambda *a: lambda p, s: None)

    def texture(install, settings, package, source, log):
        name = source.rsplit("_", 1)[-1][:-4]
        if name not in ("green", "camo"):
            return None
        mask = np.zeros((2, 2, 4), np.uint8)
        mask[..., 0 if name == "camo" else 2] = 255     # the green one has nothing in the first channel
        Image.fromarray(mask, "RGBA").save(package / f"{name}.png")
        return f"{name}.png"
    monkeypatch.setattr(shipmaterials, "_texture_file", texture)
    look = shipmaterials.livery(None, {}, tmp_path, "o/ptv_paint_red.mtl", [], print,
                                ("o/ptv_paint_green.mtl", "o/ptv_paint_camo.mtl"))[0][1]["look"]
    assert look["mask"] == "camo.png" and len(look["coats"]) == 1
    look = shipmaterials.livery(None, {}, tmp_path, "o/ptv_paint_green.mtl", [], print, ())[0][1]["look"]
    assert look["mask"] == "green.png" and len(look["coats"]) == 2


def test_a_paint_mask_is_found_by_the_paints_name():
    pic = "Objects/Vehicles/Greycat/PTV/textures/ptv_diff.tif"
    assert shipmaterials.mask_source("objects/vehicles/greycat/ptv/ptv_paint_camo.mtl", pic) == \
        "Objects/Vehicles/Greycat/PTV/textures/Greycat_Paint_camo.dds"
    assert shipmaterials.mask_source("objects/vehicles/greycat/ptv/ptv.mtl", pic) == ""
