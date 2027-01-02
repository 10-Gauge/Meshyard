import io
import json

import numpy as np
import pytest
from PIL import Image

from scsandbox import models, paints, printprep


def _node(tags, palette, sub=()):
    return {"_Type_": "SGeometryNodeParams", "Tags": tags,
            "Geometry": {"Palette": {"RootRecord": palette} if palette else {"RootRecord": None}},
            "SubGeometry": list(sub)}


def test_record_lists_the_default_and_each_paint():
    root = "file://./../../../libs/foundry/records/tintpalettes/brand/krig/"
    rec = {"_RecordValue_": {"Components": [{"_Type_": "SGeometryResourceParams", "Geometry": _node("", root + "stingray_default.json", [
        _node("Paint_Stingray_Black_Black_Orange", root + "stingray_black_black_orange.json"),
        _node("ui_preview", None),
    ])}]}}
    default, found = paints._palettes_in(rec)
    assert default == "libs/foundry/records/tintpalettes/brand/krig/stingray_default.json"
    assert found == {"Paint_Stingray_Black_Black_Orange": "libs/foundry/records/tintpalettes/brand/krig/stingray_black_black_orange.json"}


def _pal(a, b, c, spec_c=(0.04, 0.04, 0.04)):
    lin = lambda col: [paints._linear(v) for v in col]  # noqa: E731
    return {"primary": lin(a), "secondary": lin(b), "tertiary": lin(c), "glass": [0.8, 0.5, 0.2],
            "spec": {"primary": [0.04] * 3, "secondary": [0.04] * 3, "tertiary": list(spec_c)}}


def _sub(channel=None, stencil=None, **params):
    sm = {"palette_routing": {"material_channel": {"name": channel}} if channel else None,
          "texture_slots": [], "public_params": params}
    if stencil:
        sm["texture_slots"].append({"role": "stencil", "slot": "TexSlot7", "export_path": stencil})
    return sm


def test_repaint_swaps_only_the_ships_own_paint_without_livery_data():
    old, new = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83]), _pal([23, 23, 23], [41, 41, 41], [255, 0, 0])
    doc = {"materials": [
        {"name": "primary", "extras": {"palette_tint": 1}, "pbrMetallicRoughness": {"baseColorFactor": [*old["primary"], 1.0]}},
        {"name": "tertiary", "extras": {"palette_tint": 3}, "pbrMetallicRoughness": {"baseColorFactor": [*old["tertiary"], 0.5]}},
        # a gun's own paint (its palette, not the ship's) keeps its color
        {"name": "gun", "extras": {"palette_tint": 1}, "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1.0]}},
        {"name": "glass", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.2]}},
    ]}
    _, n = paints.repaint(doc, b"", old, new)
    assert n == 2
    m = doc["materials"]
    assert m[0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == new["primary"]
    assert m[1]["pbrMetallicRoughness"]["baseColorFactor"] == [*new["tertiary"], 0.5]  # alpha kept
    assert m[2]["pbrMetallicRoughness"]["baseColorFactor"] == [0.02, 0.02, 0.02, 1.0]


def test_a_swapped_in_gun_without_a_palette_wears_the_ships_paint(tmp_path):
    from scsandbox import models
    node = lambda pal: {"_Type_": "SGeometryNodeParams", "Tags": "", "Geometry": {"Palette": {"RootRecord": pal}}}  # noqa: E731
    gun = lambda: {"asset": {"version": "2.0"}, "materials": [  # noqa: E731
        {"name": "barrel", "extras": {"palette_tint": 2}, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}},
        {"name": "grip", "extras": {}, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}]}
    glb = tmp_path / "gun.glb"
    # one whose record names a palette is white because that is its color
    models._write_glb(glb, gun(), b"")
    own = "file://./../libs/foundry/records/tintpalettes/brand/behr/behr_white.json"
    assert models.mark_ship_paint(glb, {"Geometry": node(own)}) == 0
    assert models.mark_ship_paint(glb, {"Geometry": node(None)}) == 1
    assert models.mark_ship_paint(glb, {"Geometry": node(None)}) == 0    # once
    ship, livery = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83]), _pal([23, 23, 23], [41, 41, 41], [255, 0, 0])
    for old, new in ((ship, livery), (ship, ship)):     # a paint, and the stock look
        doc = models._read_glb(glb)[0]
        paints.repaint(doc, b"", old, new)
        colors = [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in doc["materials"]]
        assert colors == [new["secondary"], [1.0, 1.0, 1.0]]
    doc = gun()
    paints.repaint(doc, b"", ship, livery)     # not marked: its own white stays
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == [1.0, 1.0, 1.0]


def test_a_gun_opened_on_its_own_wears_its_makers_colors(tmp_path, monkeypatch):
    from scsandbox import catalog, models
    monkeypatch.setattr(catalog, "build_dir", lambda install: tmp_path)
    folder = tmp_path / "records" / paints.PALETTE_DIR
    entry = lambda v: {"tintColor": {"r": v, "g": v, "b": v}, "specColor": {"r": 0, "g": 0, "b": 0}}  # noqa: E731
    for name, v in (("default", 200), ("brand/behr/behr_default", 43), ("brand/behr/behr_grey", 90),
                    ("brand/behr/weapons/behr_weapon_default", 60), ("brand/hrst/shipweapon/hrst_shipweapon_default_01", 80)):
        f = folder / f"{name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"_RecordValue_": {"root": {f"entry{k}": entry(v) for k in "ABC"}}}), encoding="utf-8")
    asset = lambda rec, sub="ships/weapons": {"record": rec, "category": "scitem", "subcategory": sub, "manufacturer": rec[:4]}  # noqa: E731

    def color(asset):
        glb = tmp_path / f"{asset['record']}.preview-h.glb"
        models._write_glb(glb, {"asset": {"version": "2.0"}, "materials": [
            {"name": "barrel", "extras": {"palette_tint": 2, models.SHIP_PAINT: True},
             "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}}]}, b"")
        out = paints.painted_glb(None, {}, asset, glb, paints.DEFAULT, log=lambda *_: None)
        # the file a ship takes the gun from stays blank
        assert models._read_glb(glb)[0]["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0] == 1.0
        return round(255 * paints_srgb(models._read_glb(out)[0]["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0]))
    paints_srgb = lambda v: 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055  # noqa: E731
    assert color(asset("BEHR_BallisticGatling_S4")) == 43
    assert color(asset("BEHR_Rifle", "weapons/fps_weapons")) == 60
    assert color(asset("HRST_LaserRepeater_S1")) == 80
    assert color(asset("KRON_LaserCannon_S1")) == 200       # no palette of its maker: the stock one
    assert color(asset("BEHR_Crate", "carryables/1h")) == 255    # not a weapon or ship part


def test_a_livery_moves_materials_to_other_paint_entries_and_lays_its_stencil(tmp_path):
    import numpy as np
    from PIL import Image
    mask = np.zeros((8, 8, 4), np.uint8)
    mask[..., 0] = 255
    mask[:4, :, 0] = 0     # top half marked in the stencil's first channel
    mask[..., 3] = 255
    Image.fromarray(mask, "RGBA").save(tmp_path / "camo.png")
    old = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83])
    new = _pal([57, 57, 57], [40, 40, 40], [9, 4, 4], spec_c=(0.39, 0.003, 0.01))
    base = {"primary_hardsurface": _sub("primary"), "tertiary_hardsurface": _sub("tertiary"),
            "metal_steel": _sub(None), "glass_ext": _sub("glass")}
    liv = {"primary_hardsurface": _sub("primary", "camo.png", StencilTintOverride=2, StencilTiling=3),
           "tertiary_hardsurface": _sub("secondary"), "metal_steel": _sub("tertiary"),
           "glass_ext": _sub("glass")}
    mat = lambda sub, k=None: {"name": f"AEGS_Gladius_mtl_{sub}_01", "extras": {"source_name": sub, **({"palette_tint": k} if k else {})},  # noqa: E731
                               "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.1, 1.0], "metallicFactor": 0.0}}
    doc = {"materials": [mat("primary_hardsurface", 1), mat("tertiary_hardsurface", 3), mat("metal_steel"),
                         mat("glass_ext"), {"name": "AEGS_Gladius_LandingGear_mtl_x", "extras": {"palette_tint": 1},
                                            "pbrMetallicRoughness": {"baseColorFactor": [*old["primary"], 1.0]}}]}
    bin_, n = paints.repaint(doc, b"", old, new, ("AEGS_Gladius", base, liv), tmp_path)
    m = [x["pbrMetallicRoughness"] for x in doc["materials"]]
    assert n == 5
    assert m[1]["baseColorFactor"][:3] == new["secondary"]           # tertiary panels now secondary
    assert max(abs(a - b) for a, b in zip(m[2]["baseColorFactor"], new["spec"]["tertiary"])) < 0.01   # metallic red finish
    assert m[2]["metallicFactor"] == 1.0
    assert m[3]["baseColorFactor"][:3] == [c * paints.GLASS_TINT for c in new["glass"]]  # tinted, dark pane
    assert m[4]["baseColorFactor"][:3] == new["primary"]             # gear keeps the palette swap
    tex = m[0]["baseColorTexture"]
    assert tex["extensions"]["KHR_texture_transform"]["scale"] == [3.0, 3.0]
    assert "KHR_texture_transform" in doc["extensionsUsed"]
    view = doc["bufferViews"][doc["images"][doc["textures"][tex["index"]]["source"]]["bufferView"]]
    assert bin_[view["byteOffset"]:view["byteOffset"] + 4] == b"\x89PNG"


def test_stencil_tone_darkens_only_the_marked_areas(tmp_path):
    import io

    import numpy as np
    from PIL import Image
    mask = np.full((4, 4, 4), 255, np.uint8)
    mask[:2, :, 0] = 0
    Image.fromarray(mask, "RGBA").save(tmp_path / "m.png")
    img = np.asarray(Image.open(io.BytesIO(paints.stencil_tone(tmp_path / "m.png", 1))))
    assert img[0, 0, 0] < img[3, 0, 0] == 255


def test_bare_metal_panels_show_the_paints_spec_color():
    old = _pal([255, 255, 255], [0, 0, 0], [0, 0, 0])
    new = dict(old, spec={"primary": [1.0] * 3, "secondary": [0.13] * 3, "tertiary": [0.27, 0.16, 0.08]})
    metal = _sub("tertiary")
    metal["layer_manifest"] = [{"layer_snapshot": {"metallic": 1.0}}]
    paint = _sub("secondary")    # dull spec, not a metal layer: keeps its paint color
    doc = {"materials": [
        {"name": "gama_railen_ext_mtl_Metal_Secondary_056", "extras": {"source_name": "Metal_Secondary"},
         "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0.0}},
        {"name": "gama_railen_ext_mtl_Plastic_Tertiary_059", "extras": {"source_name": "Plastic_Tertiary"},
         "pbrMetallicRoughness": {"baseColorFactor": [0, 0, 0, 1], "metallicFactor": 0.0}}]}
    paints.repaint(doc, b"", old, new, ("gama_railen_ext", {"Metal_Secondary": metal, "Plastic_Tertiary": paint}, None))
    m = [x["pbrMetallicRoughness"] for x in doc["materials"]]
    assert m[0]["baseColorFactor"][:3] == [0.27, 0.16, 0.08] and m[0]["metallicFactor"] == 1.0   # bronze metal
    assert m[1]["baseColorFactor"][:3] == new["secondary"] and m[1]["metallicFactor"] == 0.0     # painted plastic


def test_a_blank_metal_layer_takes_the_paint_not_its_plain_shine():
    """The Hermes's yellow trim and the Idris's panels: metallic, but white all over."""
    pal = _pal([60, 90, 110], [70, 74, 64], [182, 144, 49])
    panel = _sub("tertiary")
    panel["layer_manifest"] = [{"layer_snapshot": {"metallic": 1.0, "diffuse": [1, 1, 1], "specular": [1, 1, 1]}}]
    doc = {"materials": [{"name": "Ship_mtl_Panel", "extras": {"source_name": "Panel"}, "pbrMetallicRoughness": {}}]}
    paints.repaint(doc, b"", pal, pal, ("Ship", {"Panel": panel}, None))
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    assert pbr["baseColorFactor"][:3] == pal["tertiary"] and pbr["metallicFactor"] == 0.0


def test_a_chrome_paint_on_a_blank_metal_layer_is_metal():
    """The Idris Ironcore's hull came out black, the Ironclad Dauntless's chrome as white paint."""
    panel = _sub("primary")
    panel["layer_manifest"] = [{"layer_snapshot": {"metallic": 1.0, "diffuse": [1, 1, 1], "specular": [1, 1, 1]}}]
    for shine in ([0.144] * 3, [1.0, 0.947, 0.814]):
        pal = dict(_pal([0, 0, 0], [0, 0, 0], [0, 0, 0]), spec={c: shine for c in paints.CHANNELS})
        doc = {"materials": [{"name": "Ship_mtl_Panel", "extras": {"source_name": "Panel"}, "pbrMetallicRoughness": {}}]}
        paints.repaint(doc, b"", pal, pal, ("Ship", {"Panel": panel}, None))
        pbr = doc["materials"][0]["pbrMetallicRoughness"]
        assert pbr["baseColorFactor"][:3] == shine and pbr["metallicFactor"] == 1.0


def test_metal_paint_needs_a_colored_or_much_brighter_spec():
    assert paints._metal_paint([0.02] * 3, [0.39, 0.003, 0.01])      # red metal
    assert paints._metal_paint([0.01] * 3, [0.6, 0.6, 0.6])           # chrome over black
    assert not paints._metal_paint([1.0] * 3, [1.0, 1.0, 1.0])        # pearl white paint
    assert not paints._metal_paint([0.2] * 3, [0.05] * 3)             # ordinary paint
    assert paints._dark_chrome([0.0] * 3, [0.144] * 3)                # Idris Ironcore
    assert not paints._dark_chrome([0.0] * 3, [0.136] * 3)            # glossy black (Railen)
    assert not paints._dark_chrome([0.02] * 3, [0.156] * 3)           # black paint under a gloss (MPUV)


def test_a_livery_recolors_panels_through_their_own_layer_tint():
    def panel(tint, palette="0"):
        sm = _sub(None)
        sm["layer_manifest"] = [{"authored_attributes": [{"name": "TintColor", "value": tint},
                                                         {"name": "PaletteTint", "value": palette}]}]
        return sm
    old = _pal([255, 255, 255], [0, 0, 0], [0, 0, 0])
    doc = {"materials": [{"name": "gama_railen_ext_mtl_Paint_Base_055", "extras": {"source_name": "Paint_Base"},
                          "pbrMetallicRoughness": {"baseColorFactor": [0.04, 0.04, 0.04, 1.0]}}]}
    paints.repaint(doc, b"", old, old, ("gama_railen_ext", {"Paint_Base": panel("0.04,0.04,0.04")},
                                       {"Paint_Base": panel("0.81,0.81,0.81")}))
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == [0.81, 0.81, 0.81, 1.0]


def test_livery_slots_fall_back_to_position_for_renamed_submaterials():
    base = [("Glass", 1), ("--", 0), ("--", 0), ("Paint_Base", 2), ("Painted_Panel_Dark", 3)]
    liv = [("Glass", "g"), ("--", "x"), ("--", "y"), ("Paint_Base", "p"), ("Trim_Paint_Panel_Base", "t")]
    out = paints._match_livery(base, liv)
    assert out["Paint_Base"] == "p" and out["Painted_Panel_Dark"] == "t"   # slot 4, past the repeats


def test_livery_only_parts_are_found_and_grafted_under_their_node():
    import struct
    base = {"Decal_Emblem_Diff": {"activation_state": {"state": "inactive"}}, "Hull": {}}
    liv = {"Decal_Emblem_Diff": {"activation_state": {"state": "active"}}, "Hull": {}}
    assert paints._activated(base, liv) == ["Decal_Emblem_Diff"]
    doc = {"nodes": [{"name": "Nose"}], "meshes": [], "buffers": [{"byteLength": 0}],
           "materials": [{"name": "idris_frigate_exterior_wip_mtl_Decal_Emblem_Diff_059",
                          "extras": {"source_name": "Decal_Emblem_Diff"}}]}
    part = {"object": "Nose", "material": "Decal_Emblem_Diff", "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "normals": [[0, 0, 1]] * 3, "uv0": [[0, 0], [1, 0], [0, 1]], "uv1": [[0, 0]] * 3, "triangles": [[0, 1, 2]]}
    bin_, n = paints.graft_faces(doc, b"", [part, dict(part, object="Missing")], "idris_frigate_exterior_wip_mtl_")
    assert n == 1 and doc["nodes"][0]["children"] == [1]
    prim = doc["meshes"][0]["primitives"][0]
    assert prim["material"] == 0 and set(prim["attributes"]) >= {"POSITION", "NORMAL", "TEXCOORD_0"}
    uv = doc["accessors"][prim["attributes"]["TEXCOORD_0"]]
    off = doc["bufferViews"][uv["bufferView"]]["byteOffset"]
    assert struct.unpack_from("<2f", bin_, off + 16) == (0.0, 0.0)   # v flipped: (0, 1) -> (0, 0)


def test_fleck_stencils_color_the_marked_areas_and_make_them_metal(tmp_path):
    import io

    import numpy as np
    from PIL import Image
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[..., 3] = 255
    mask[:2, :, 0] = 255                  # top half marked
    Image.fromarray(mask, "RGBA").save(tmp_path / "m.png")
    sm = {"public_params": {"StencilTintOverride": 0, "StencilSpecularColor": "0.85,0.11,0.41",
                            "StencilOpacity": 1}}
    colors, opacity = paints._stencil_specs(sm)
    col, mr = paints.stencil_flecks(tmp_path / "m.png", [0.03, 0.03, 0.03, 1], colors, opacity)
    c = np.asarray(Image.open(io.BytesIO(col)))
    m = np.asarray(Image.open(io.BytesIO(mr)))
    assert c[0, 0, 0] > 200 and c[-1, 0, 0] < 60          # pink flecks over dark paint
    assert m[0, 0, 2] == 255 and m[-1, 0, 2] == 0         # metal only where marked


def _stencil_png(path, blue, green):
    import numpy as np
    from PIL import Image
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[..., 3] = 255
    for r, c in blue:
        mask[r, c, 2] = 255
    for r, c in green:
        mask[r, c, 1] = 255
    Image.fromarray(mask, "RGBA").save(path)


def test_camo_generator_stencil_paints_dark_camo_with_lighter_stripes(tmp_path):
    import io

    import numpy as np
    from PIL import Image
    # blue marks the camo (top half), green its pattern inside the blue (top left corner)
    mask = np.zeros((32, 32, 4), np.uint8)
    mask[..., 3] = 255
    mask[:16, :, 2] = 255
    mask[:8, :8, 1] = 255
    Image.fromarray(mask, "RGBA").save(tmp_path / "s.png")
    cols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]          # tertiary black
    png = paints.stencil_palette(tmp_path / "s.png", [0.6, 0.5, 0.4], cols, 1.0)
    img = np.asarray(Image.open(io.BytesIO(png)))
    assert img.shape[:2] == (128, 128)                     # enlarged for crisp edges
    assert list(img[40, 80]) == [0, 0, 0]                # camo: the tertiary paint
    stripe = img[12, 12]
    assert 0 < stripe[0] < 120 and stripe[0] == stripe[1] == stripe[2]   # neutral grey stripe
    assert list(img[120, 12]) == [203, 188, 170]           # unmarked: the panel's own color, right way up


def test_other_tint_override_stencils_lay_each_channel_in_its_paint(tmp_path):
    import io

    import numpy as np
    from PIL import Image
    # green outside the blue: not a camo generator
    _stencil_png(tmp_path / "s.png", [(0, 1)], [(1, 0), (1, 1)])
    cols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    img = np.asarray(Image.open(io.BytesIO(paints.stencil_palette(tmp_path / "s.png", [0.5, 0.5, 0.5], cols, 1.0))))
    img = img[2::4, 2::4]                                # enlarged four times
    assert list(img[0, 1]) == [0, 0, 255] and list(img[1, 0]) == [0, 255, 0]
    assert list(img[3, 0]) == [188, 188, 188]


def test_a_stencil_drawn_as_soft_slopes_paints_clear_stripes(tmp_path):
    import io

    import numpy as np
    from PIL import Image
    # a slope across the whole width, as in the Prowler Ocellus' stripes: cut at half
    mask = np.zeros((8, 256, 4), np.uint8)
    mask[..., 3] = 255
    mask[..., 0] = np.arange(256)
    Image.fromarray(mask, "RGBA").save(tmp_path / "s.png")
    cols = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    img = np.asarray(Image.open(io.BytesIO(paints.stencil_palette(tmp_path / "s.png", [0.5, 0.5, 0.5], cols, 1.0))))
    row = img[16]
    assert list(row[110 * 4]) == [188, 188, 188] and list(row[130 * 4]) == [255, 0, 0]


def test_panel_tint_scales_its_palette_color():
    sm = {"layer_manifest": [{"authored_attributes": [{"name": "TintColor", "value": "0.5,0.5,0.5"},
                                                      {"name": "PaletteTint", "value": "1"}]}]}
    assert paints._palette_layer_tint(sm) == [0.5, 0.5, 0.5]
    assert paints._palette_layer_tint({}) == [1.0, 1.0, 1.0]


def test_parts_on_hardpoints_get_their_own_copy_of_hull_materials():
    doc = {"nodes": [{"name": "Ship", "children": [1, 2]}, {"name": "hull", "mesh": 0},
                     {"name": "hardpoint_nose_railgun", "children": [3]}, {"name": "Railgun", "mesh": 1}],
           "meshes": [{"primitives": [{"material": 0}]}, {"primitives": [{"material": 0}, {"material": 1}]}],
           "materials": [{"name": "Idris_mtl_Dark_Panel_07"}, {"name": "railgun_own"}]}
    copies = paints._split_mounted_materials(doc, "idris_mtl_", {"Railgun"})
    assert doc["meshes"][0]["primitives"][0]["material"] == 0          # the hull keeps its material
    moved = doc["meshes"][1]["primitives"][0]["material"]
    assert moved in copies and doc["materials"][moved]["name"].endswith("_mounted")
    assert doc["meshes"][1]["primitives"][1]["material"] == 1          # its own material stays


def _camo_material(**params):
    return {"shader_family": "HardSurface", "public_params": {
        "StencilTintOverride": 0, "StencilOpacity": 1, "StencilDiffuseColor": "0.005,0.005,0.005",
        "StencilDiffuseColor2": "0.028,0.032,0.022", "StencilDiffuseColor3": "0.009,0.011,0.009",
        "UseUV2ForStencil": 1, "StencilTiling": 10, "IridescenceStrength": 1, **params},
        "texture_slots": [{"role": "stencil", "slot": "TexSlot7", "export_path": "camo.png"}],
        "layer_manifest": [{"authored_attributes": [{"name": "PaletteTint", "value": "1"}],
                            "layer_snapshot": {"metallic": 0.0}}]}


def _rgb_mask(path):
    import numpy as np
    from PIL import Image
    mask = np.zeros((32, 32, 4), np.uint8)
    mask[..., 3] = 255
    mask[:16, :16, 0] = mask[:16, 16:, 1] = mask[16:, :, 2] = 255
    Image.fromarray(mask, "RGBA").save(path)


def test_a_camo_with_its_own_colors_is_painted_in_them(tmp_path):
    import io

    import numpy as np
    import trimesh
    from PIL import Image

    from scsandbox import printprep
    _rgb_mask(tmp_path / "camo.png")
    pal = {"primary": [0.02] * 3, "secondary": [0.02] * 3, "tertiary": [0.6, 0.3, 0.0], "glass": [1, 1, 1],
           "spec": {c: [0.04] * 3 for c in paints.CHANNELS}}
    doc = {"materials": [{"name": "ship_wikelo_a_mtl_Panel_01", "extras": {"source_name": "Panel"},
                          "pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1], "metallicFactor": 1.0}}]}
    bin_, n = paints.repaint(doc, b"", pal, pal, ("ship_wikelo_a", {"Panel": _camo_material()}, None), tmp_path)
    m = doc["materials"][0]
    pbr = m["pbrMetallicRoughness"]
    assert n == 1 and pbr["metallicFactor"] == 0.0 and "extensions" not in m     # matt paint, no sheen
    assert pbr["baseColorTexture"]["texCoord"] == 1
    assert pbr["baseColorTexture"]["extensions"]["KHR_texture_transform"]["scale"] == [10, 10]
    img = Image.open(io.BytesIO(bin_))
    a = np.asarray(img).astype(int)
    k = len(a) // 32
    black, tan, green = a[4 * k, 4 * k], a[4 * k, 28 * k], a[28 * k, 4 * k]
    assert black.sum() < green.sum() < tan.sum()
    assert tan[1] > 80 and tan[1] > tan[0] > tan[2]                              # bright enough to see
    flat = np.minimum.reduce([np.abs(a - c).sum(axis=2) for c in (black, tan, green)]) < 6
    assert flat.mean() > 0.9                                                     # sharp edges, not clouds
    # one tone in a print, the camo's own rather than neutral grey
    part = trimesh.creation.box()
    part.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[255, 255, 255, 255], baseColorTexture=img))
    rgb = printprep._part_color(part, "Panel")
    assert rgb != printprep.NEUTRAL_RGB and black[1] < rgb[1] < tan[1]


def test_a_tint_override_camo_takes_the_palettes_decal_colors(tmp_path):
    """The Meteor PYAM Exec: black, olive and dark green camo, yellow only on the trims."""
    import io

    import numpy as np
    from PIL import Image
    lin = lambda *rgb: [paints._linear(v) for v in rgb]  # noqa: E731
    pal = {"primary": lin(38, 38, 38), "secondary": lin(34, 34, 34), "tertiary": lin(210, 160, 60),
           "decal": [lin(15, 15, 15), lin(47, 50, 41), lin(23, 27, 23)]}
    own = {"StencilDiffuseColor": "0.005,0.005,0.005", "StencilDiffuseColor2": "0.028,0.032,0.022"}
    two = {"public_params": {"StencilTintOverride": 2, **own}}
    assert paints._stencil_colors(two, pal) == pal["decal"]                       # not darkened twice
    one = {"public_params": {"StencilTintOverride": 1, **own}}
    assert paints._stencil_colors(one, pal) == [pal[c] for c in paints.CHANNELS]
    unset = {**pal, "decal": [lin(255, 255, 255)] * 3}                            # the Hornet Simoom's
    assert paints._stencil_colors(two, unset) == [pal[c] for c in paints.CHANNELS]
    partly = {**pal, "decal": [lin(48, 48, 48), lin(255, 255, 255), lin(49, 49, 49)]}
    assert paints._stencil_colors(two, partly) == partly["decal"]                  # its own stencil
    assert paints._stencil_colors(two, partly, borrowed=True) == [pal[c] for c in paints.CHANNELS]
    assert paints._stencil_colors(two, pal, borrowed=True) == pal["decal"]
    chrome = {**pal, "tertiary": [0.0] * 3, "spec": {**{c: [0.04] * 3 for c in paints.CHANNELS}, "tertiary": [0.6] * 3}}
    assert paints._stencil_colors(one, chrome) == [pal["primary"], pal["secondary"], [0.6] * 3]
    _rgb_mask(tmp_path / "camo.png")

    def spots(base, colors):
        a = np.asarray(Image.open(io.BytesIO(paints.stencil_palette(tmp_path / "camo.png", base, colors, 1.0)))).astype(int)
        k = len(a) // 32
        return a[4 * k, 4 * k], a[4 * k, 28 * k], a[28 * k, 4 * k]
    black, olive, green = spots(pal["primary"], pal["decal"])
    assert black.sum() < green.sum() < olive.sum() and olive[1] > 80             # bright enough to see
    assert olive.max() - olive.min() < 25 and green[1] == green.max()             # no yellow
    # the Nightbreak's camo is darker than its hull paint, and stays so
    greys = [lin(40, 40, 40), lin(45, 45, 45), lin(48, 48, 48)]
    assert [int(c[0]) for c in spots(lin(57, 57, 57), greys)] == [40, 45, 48]


def test_light_camos_keep_their_colors_and_darker_ones_stay_darker():
    assert paints.camo_colors([[0.96, 0.95, 0.93], [0.27, 0.28, 0.3]])[0] == [0.96, 0.95, 0.93]
    dark, mid = (max(paints.camo_colors([[v] * 3])[0]) for v in (0.03, 0.17))
    assert 0.03 < dark < mid < paints.CAMO_LIGHT


def test_specular_flecks_and_tint_overrides_are_not_camos():
    assert paints._stencil_paints(_camo_material()) is not None
    assert paints._stencil_paints(_camo_material(StencilSpecularColor="0.8,0.1,0.4")) is None
    assert paints._stencil_paints(_camo_material(StencilTintOverride=2)) is None


def test_the_hulls_own_material_is_used_not_the_first_one_listed(tmp_path):
    import json
    pkg = tmp_path / "Packages" / "Ship"
    pkg.mkdir(parents=True)
    for n in ("ship_a", "ship_wikelo_a"):
        (tmp_path / f"{n}.materials.json").write_text(json.dumps({
            "source_material_path": f"Data/{n}.mtl",
            "submaterials": [{"authored_attributes": [{"name": "Name", "value": n}]}]}))
    (pkg / "liveries.json").write_text(json.dumps({"liveries": [{
        "entity_names": ["EntityClassDefinition.Ship_Collector"],
        "material_sidecars": ["ship_a.materials.json", "ship_wikelo_a.materials.json"]}]}))
    assert paints.livery_sources(pkg, "Ship_Collector", "default")[0] == "ship_a"    # older packages
    (pkg / "scene.json").write_text(json.dumps({"root_entity": {"material_sidecar": "ship_wikelo_a.materials.json"}}))
    stem, base, liv = paints.livery_sources(pkg, "Ship_Collector", "default")
    assert stem == "ship_wikelo_a" and list(base) == ["ship_wikelo_a"] and liv is None
def _png_doc(pixels):
    import io

    import numpy as np
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(pixels, np.uint8)).save(buf, "PNG")
    data = buf.getvalue()
    doc = {"images": [{"bufferView": 0, "mimeType": "image/png"}], "textures": [{"source": 0}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(data)}]}
    return doc, data


def test_a_dark_label_with_two_shades_keeps_its_picture():
    import numpy as np
    px = np.zeros((32, 32, 3))
    px[::4] = 60                 # the stripes of the Alpha Wolf's "L-22" label
    doc, bin_ = _png_doc(px)
    pbr = {"baseColorTexture": {"index": 0}}
    paints._neutral_base_texture(doc, bin_, pbr, {})
    assert "baseColorTexture" in pbr


def test_dark_texture_with_real_detail_is_lifted():
    import numpy as np
    px = np.tile(np.linspace(0, 60, 32)[None, :, None], (32, 1, 3))   # a smooth dark gradient
    doc, bin_ = _png_doc(px)
    pbr = {"baseColorTexture": {"index": 0}}
    paints._neutral_base_texture(doc, bin_, pbr, {})
    assert pbr["baseColorTexture"]["index"] == 1                       # a lifted copy


def _metal(**snap):
    return {"layer_manifest": [{"layer_snapshot": {"diffuse": [0, 0, 0], "specular": [0.25] * 3, **snap},
                                "authored_attributes": [{"name": "PaletteTint", "value": "0"},
                                                        {"name": "TintColor", "value": "0.012,0.007,0.006"}]}]}


def test_chrome_toned_down_by_its_own_material_is_dark_steel():
    """The lattice around the Prowler's cockpit was white."""
    sm = _metal(specular=[1.0] * 3, metallic=1.0)
    sm["layer_manifest"][0]["authored_attributes"][1]["value"] = "0.305,0.305,0.305"
    assert paints._tinted_chrome(sm) is None        # (a tint alone says nothing)
    sm["authored_attributes"] = [{"name": "Specular", "value": "1,1,1"}]
    assert paints._tinted_chrome(sm) is None
    sm["authored_attributes"][0]["value"] = "0.305,0.305,0.305"
    assert paints._tinted_chrome(sm) == pytest.approx([0.305] * 3)


def test_a_faint_pure_shine_on_metal_is_the_paint():
    """The Luminary's teal panels were almost black."""
    teal = paints._metal_color([0.0027, 0.0194, 0.0409], [0.0021, 0.0222, 0.0296])
    assert 0.05 < teal[1] < teal[2] < 0.25 and teal[0] < 0.02
    for color, spec in (([0.0] * 3, [0.3, 0.02, 0.005]), ([0.02] * 3, [0.04] * 3), ([0.11, 0.04, 0.04], [0.33, 0.024, 0.0056])):
        assert paints._metal_color(color, spec) == pytest.approx(spec)


def test_bare_metal_shows_its_spec_not_its_dark_tint_or_grease_texture():
    pal = _pal([255, 255, 255], [0, 0, 0], [0, 0, 0])
    for sm in (_metal(), _metal(metallic=1.0)):      # exports often leave "metallic" out
        doc = {"materials": [{"name": "krig_wolf_mtl_metal_tilable_brown_086",
                              "extras": {"source_name": "metal_tilable_brown"},
                              "pbrMetallicRoughness": {"baseColorFactor": [0.012, 0.007, 0.006, 1],
                                                       "baseColorTexture": {"index": 0}}}]}
        paints.repaint(doc, b"", pal, pal, ("krig_wolf", {"metal_tilable_brown": sm}, None))
        pbr = doc["materials"][0]["pbrMetallicRoughness"]
        assert "baseColorTexture" not in pbr
        assert pbr["baseColorFactor"] == [0.25, 0.25, 0.25, 1] and pbr["metallicFactor"] == 1.0


def test_paint_with_a_white_spec_is_not_bare_metal():
    assert models.bare_metal_color(_metal()) == [0.25] * 3
    assert models.bare_metal_color(_metal(diffuse=[0.032] * 3, specular=[1, 1, 1])) == [1, 1, 1]   # thruster petals
    assert models.bare_metal_color(_metal(diffuse=[1, 1, 1], specular=[1, 1, 1])) is None
    assert models.bare_metal_color(_metal(specular=[0.04] * 3)) is None
    assert models.bare_metal_color({}) is None and models.bare_metal_color(None) is None


def test_exported_metal_gets_its_color_once(tmp_path):
    glb = tmp_path / "ship.glb"
    mat = lambda **ex: {"extras": {"shader": "HardSurface", "semantic": _metal(), **ex},  # noqa: E731
                        "pbrMetallicRoughness": {"baseColorFactor": [0.012, 0.007, 0.006, 1], "metallicFactor": 0.0,
                                                 "baseColorTexture": {"index": 0}}}
    models._write_glb(glb, {"asset": {"version": "2.0"}, "materials": [mat(), mat(palette_tint=1)]}, b"")
    assert models.fix_metal_color(glb, lambda *_: None) == 1
    bare, painted = models._read_glb(glb)[0]["materials"]
    assert bare["pbrMetallicRoughness"] == {"baseColorFactor": [0.25, 0.25, 0.25, 1], "metallicFactor": 1.0}
    assert "baseColorTexture" in painted["pbrMetallicRoughness"]     # the paint step's job
    before = glb.stat().st_mtime_ns
    assert models.fix_metal_color(glb, lambda *_: None) == 0 and glb.stat().st_mtime_ns == before


def test_a_see_through_layer_stays_see_through():
    """The C2's dirt streaks, a dark see-through decal, turned into solid white patches."""
    import io

    import numpy as np
    from PIL import Image
    px = np.zeros((32, 32, 4))
    px[..., :3] = np.linspace(0, 60, 32)[None, :, None]
    px[:16, :, 3] = 255
    doc, bin_ = _png_doc(px)
    mat = lambda sub, mode: {"name": f"Ship_mtl_{sub}", "alphaMode": mode, "extras": {"source_name": sub},  # noqa: E731
                             "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    doc["materials"] = [mat("dirt", "BLEND"), mat("grille", "MASK")]
    pal = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83])
    base = {"dirt": _sub(None), "grille": _sub(None)}
    bin_, _ = paints.repaint(doc, bin_, pal, pal, ("Ship", base, None))
    dirt, grille = (m["pbrMetallicRoughness"]["baseColorTexture"]["index"] for m in doc["materials"])
    assert dirt == 0                    # its own picture
    assert grille != 0                  # lifted, with its holes kept
    view = doc["bufferViews"][doc["images"][doc["textures"][grille]["source"]]["bufferView"]]
    at = view.get("byteOffset", 0)
    out = np.asarray(Image.open(io.BytesIO(bin_[at:at + view["byteLength"]])))
    assert out.shape[2] == 4 and (out[:16, :, 3] == 255).all() and (out[16:, :, 3] == 0).all()


def test_dark_trims_keep_their_color_and_dark_tinted_panels_are_still_lifted(tmp_path):
    """The Ironclad's deck trims, a dark map under a filler white spec, came out white."""
    import numpy as np
    from PIL import Image
    ramp = np.tile(np.linspace(0, 1, 32)[None, :, None], (32, 1, 3))
    Image.fromarray((ramp * 60).astype("uint8")).save(tmp_path / "trim.png")
    Image.fromarray((200 + ramp * 55).astype("uint8")).save(tmp_path / "panel.png")

    def sub(png, tint, **snap):
        return {"layer_manifest": [{"layer_snapshot": {"diffuse": [1, 1, 1], **snap},
                                    "authored_attributes": [{"name": "PaletteTint", "value": "0"},
                                                            {"name": "TintColor", "value": tint}],
                                    "texture_slots": [{"role": "base_color", "export_path": png}]}]}
    base = {"Trim": sub("trim.png", "0.7,0.7,0.7", metallic=1.0, specular=[1, 1, 1]),
            "Iron": sub("trim.png", "1,1,1", metallic=1.0, specular=[0.4, 0.4, 0.4]),
            "Panel": sub("panel.png", "0.04,0.04,0.04", metallic=0.0, specular=[0.04] * 3)}
    pal = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83])

    def painted(liv=None):
        doc, bin_ = _png_doc(ramp * 60)       # what the export baked: dark for all three
        doc["materials"] = [{"name": f"Ship_mtl_{n}", "extras": {"source_name": n}, "pbrMetallicRoughness": {
            "baseColorFactor": [0.25, 0.25, 0.25, 1], "metallicFactor": 1.0, "baseColorTexture": {"index": 0}}} for n in base]
        paints.repaint(doc, bin_, pal, pal, ("Ship", base, liv), tmp_path)
        return [(m["pbrMetallicRoughness"]["baseColorFactor"][0], m["pbrMetallicRoughness"]["baseColorTexture"]["index"])
                for m in doc["materials"]]
    trim, iron, panel = painted()
    assert trim == (0.25, 0)                                  # as exported
    assert iron[0] == 0.4 and iron[1] != 0                    # a metal with a color of its own
    assert panel[0] == 0.04 and panel[1] != 0                 # dark by its tint, not by its map
    trim = painted({**base, "Trim": sub("trim.png", "0.3,0.3,0.3", metallic=1.0, specular=[1, 1, 1])})[0]
    assert trim == (0.3, 0)                                   # a paint's own tint still counts


def test_ships_without_other_paints_get_their_default_painted(tmp_path, monkeypatch):
    """The Wikelo Apollo Triage has a palette and a camo but no paints to pick."""
    found = {"paints": {}, "default": "red.json"}
    monkeypatch.setattr(paints, "_record_json", lambda inst, asset: {})
    monkeypatch.setattr(paints, "_palettes_in", lambda rec: (found["default"], found["paints"]))
    monkeypatch.setattr(paints, "ensure_palettes", lambda *a: tmp_path)
    monkeypatch.setattr(paints, "palette_lin", lambda inst, rel: {"primary": [1, 0, 0]})
    monkeypatch.setattr(paints, "_repainted", lambda *a: tmp_path / "painted.glb")
    glb = tmp_path / "ship.glb"
    name = lambda category: paints.painted_glb(None, {}, {"record": "X", "category": category}, glb, "").name  # noqa: E731
    assert name("spaceships") == name("groundvehicles") == "painted.glb"
    assert name("scitem") == name("props") == name("characters") == "ship.glb"      # guns, props, armor
    found["paints"] = {"Paint_X": "blue.json"}
    assert name("scitem") == "painted.glb"
    found["default"] = ""
    assert name("spaceships") == "ship.glb"


def test_a_dark_paint_shows_the_color_of_its_shine():
    lin = lambda h: [paints._linear(int(h[i:i + 2], 16)) for i in (0, 2, 4)]  # noqa: E731
    look = lambda tint, spec: paints._finish_color(lin(tint), lin(spec))  # noqa: E731
    mint = look("5C5C5C", "7A9687")                          # Meteor Wikelo Sneak: gray and mint
    shine = lin("7A9687")
    assert all(a > b for a, b in zip(mint, shine)) and mint[1] / mint[0] < shine[1] / shine[0]    # paler, less green
    blue = look("2F2F2F", "3F4A56")                          # Hornet Silver Bluesilver
    assert blue[2] > 1.2 * blue[0] > 1.2 * lin("2F2F2F")[0]
    black = look("000000", "51442C")                         # Wolf Wikelo War: a hint of bronze
    assert black[0] > black[1] > black[2] and black[0] < 0.02
    assert look("000000", "566375")[2] > 0.08                # RSI Blue Black Red
    # plain paints, glossy black and bright paints under a gray gloss keep their color
    for tint, spec in (("8C2010", "3B3B3B"), ("000000", "5A5A5A"), ("0F0F0F", "3C3C3C"), ("B28800", "989898"), ("FFFFFF", "FFFFFF")):
        assert look(tint, spec) == lin(tint)
    assert look("FFFFFF", "9F7D5B") == lin("9F7D5B")         # bronze over white: the bronze
    assert max(look("5C5C5C", "FFFFFF")) == 1.0              # never brighter than white


def test_only_a_colorful_gradient_makes_a_sheen(tmp_path):
    """The Sabre Firebird and Guardian Wikelo War came out green, pink and purple."""
    import base64

    from PIL import Image
    for name, colors in (("dull", [(33, 16, 33), (82, 81, 82), (90, 97, 115)]), ("bright", [(8, 69, 58), (132, 53, 49), (140, 89, 90)])):
        img = Image.new("RGB", (3, 1))
        img.putdata(colors)
        img.save(tmp_path / f"{name}.png")
    pal = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83])

    def sheen(name):
        sm = _sub("primary", IridescenceStrength=1.3)
        sm["texture_slots"].append({"role": "iridescence", "slot": "TexSlot10", "export_path": f"{name}.png"})
        doc = {"materials": [{"name": "Ship_mtl_Panel", "extras": {"source_name": "Panel"}, "pbrMetallicRoughness": {}}]}
        paints.repaint(doc, b"", pal, pal, ("Ship", {"Panel": sm}, None), tmp_path)
        return doc["materials"][0]["extras"].get("sheen")
    assert sheen("dull") is None and sheen("missing") is None
    got = sheen("bright")       # the colors go along as they are, for the viewer
    rgb = base64.b64decode(got["rgb"])
    assert got["strength"] == 1.3 and got["reach"] == [1.0, 1.0]
    assert tuple(rgb[:3]) == (8, 69, 58) and tuple(rgb[-3:]) == (140, 89, 90)


def _layered(color, **ex):
    return {"extras": {"shader": "LayerBlend_V2", "semantic": _metal(specular=[0.5] * 3), **ex},
            "pbrMetallicRoughness": {"baseColorFactor": [*color, 1], "metallicFactor": 0.0}}


def test_layered_metal_prints_in_its_spec_color_not_its_tint(tmp_path):
    glb = tmp_path / "bomb.glb"
    mats = {"frame": _layered([0.7] * 3), "painted": _layered([0.7] * 3, palette_tint=1), "worn": _layered([0.5] * 3),
            "paint": {**_layered([0.6] * 3), "extras": {"shader": "LayerBlend_V2", "semantic": _metal(diffuse=[0.8] * 3)}}}
    mats["worn"]["pbrMetallicRoughness"]["metallicFactor"] = 1.0     # has its own color already
    models._write_glb(glb, {"asset": {"version": "2.0"}, "materials": [{"name": n, **m} for n, m in mats.items()]}, b"")
    assert models.true_colors(glb) == {"frame": {"": [0.35] * 3}}


def _trim_file(path, texture=None, **mat):
    """Two parts with one material each, on the left and right half of the same texture."""
    doc, bin_ = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}], "nodes": [], "meshes": []}, b""
    pbr = {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0}
    if texture is not None:
        buf = io.BytesIO()
        Image.fromarray(texture, "RGBA").save(buf, "PNG")
        bin_, ti = paints._add_texture(doc, bin_, buf.getvalue())
        pbr["baseColorTexture"] = {"index": ti}
        if "emissiveFactor" in mat:
            mat["emissiveTexture"] = {"index": ti}
    for k, name in enumerate(("fin", "vent")):
        uv = np.array([[0, 0], [0.5, 0], [0.5, 1], [0, 1]], np.float32) * [0.999, 0.999] + [k / 2, 0]
        pos = np.array([[0, 0, k], [1, 0, k], [1, 1, k], [0, 1, k]], np.float32)
        at = {}
        for key, a in (("POSITION", pos), ("TEXCOORD_0", uv.astype(np.float32))):
            bin_, at[key] = paints._add_array(doc, bin_, a, False)
        if texture is None:
            del at["TEXCOORD_0"]
        bin_, ix = paints._add_array(doc, bin_, np.array([0, 1, 2, 0, 2, 3], np.uint32), False, indices=True)
        doc["meshes"].append({"name": name, "primitives": [{"attributes": at, "indices": ix, "material": 0}]})
        doc["nodes"].append({"name": name, "mesh": k})
    doc["materials"] = [{"name": "trim", "pbrMetallicRoughness": pbr, **mat}]
    models._write_glb(path, doc, bin_)
    return path


def test_textured_parts_print_in_the_color_their_texture_shows_there(tmp_path):
    img = np.zeros((64, 64, 4), np.uint8)
    img[:, :32], img[:, 32:] = (200, 40, 40, 255), (30, 30, 30, 255)
    glb, textured = _trim_file(tmp_path / "print.glb"), _trim_file(tmp_path / "textured.glb", img)
    rgb = lambda: {n: m.metadata["rgb"] for n, m in printprep.load_parts(glb, [])}  # noqa: E731
    assert rgb() == {"fin": printprep.NEUTRAL_RGB, "vent": printprep.NEUTRAL_RGB}
    assert models.add_texture_tones(glb, textured, lambda *_: None) == 1
    for name, want in (("fin", (200, 40, 40)), ("vent", (30, 30, 30))):
        assert np.abs(np.subtract(rgb()[name], want)).max() <= 2


def test_a_grille_prints_in_the_color_of_its_bars(tmp_path):
    """Dark and light by turns with holes between: the holes don't count, nor does the shade."""
    img = np.zeros((64, 64, 4), np.uint8)
    img[::4], img[1::4], img[2::4] = (130, 130, 130, 255), (40, 40, 40, 255), (40, 40, 40, 255)
    img[3::4] = (255, 0, 255, 0)
    mask = {"alphaMode": "MASK", "alphaCutoff": 0.35}
    for glow, want in (({}, 130), ({"emissiveFactor": [1, 1, 1]}, 180)):    # lit by its own texture: twice the light
        glb = _trim_file(tmp_path / "print.glb", **mask)
        models.add_texture_tones(glb, _trim_file(tmp_path / "textured.glb", img, **mask, **glow), lambda *_: None)
        for _, m in printprep.load_parts(glb, []):
            assert m.metadata["grille"] and np.abs(np.subtract(m.metadata["rgb"], want)).max() <= 3


def _jump(tmp_path, monkeypatch, attributes):
    """A ship whose record names no default palette, like the 890 Jump, and its paint package."""
    import json
    pal = lambda *tints: {"_RecordValue_": {"root": {  # noqa: E731
        f"entry{k}": {"tintColor": dict(zip("rgb", t)), "specColor": {"r": 59, "g": 59, "b": 59}} for k, t in zip("ABC", tints)}}}
    folder = tmp_path / "records" / paints.PALETTE_DIR / "brand" / "orig"
    folder.mkdir(parents=True)
    (folder / "jump_default.json").write_text(json.dumps(pal([238] * 3, [53] * 3, [91] * 3)))
    (folder / "jump_gold.json").write_text(json.dumps(pal([10] * 3, [200, 150, 20], [30] * 3)))
    root = tmp_path / "pkg"
    pkg = root / "Packages" / "Jump"
    pkg.mkdir(parents=True)
    (pkg / "scene.json").write_text(json.dumps({"root_entity": {"material_sidecar": "jump.json"}}))
    (root / "jump.json").write_text(json.dumps({"source_material_path": "Data/jump_ext.mtl",
        "authored_material_set": {"attributes": attributes},
        "submaterials": [{"authored_attributes": [{"name": "Name", "value": n}], "palette_routing": {"material_channel": {"name": c}}}
                         for n, c in (("Hull", "primary"), ("Trim", "secondary"))]}))
    rec = {"C": _node("", None, [_node("Paint_Jump_Gold", f"file://./../{paints.PALETTE_DIR}/brand/orig/jump_gold.json")])}
    monkeypatch.setattr(paints, "_records", lambda inst: tmp_path / "records")
    monkeypatch.setattr(paints, "_record_json", lambda inst, asset: rec)
    monkeypatch.setattr(paints, "paint_package", lambda *a: pkg)
    glb = tmp_path / "jump.glb"
    mat = lambda name, k, c: {"name": name, "extras": {"source_name": name.split("_mtl_")[1], "palette_tint": k},  # noqa: E731
                              "pbrMetallicRoughness": {"baseColorFactor": [c, c, c, 1.0]}}
    models._write_glb(glb, {"asset": {"version": "2.0"}, "materials": [
        mat("Jump_Ext_mtl_Hull", 1, 1.0), mat("Jump_Ext_mtl_Trim", 2, 1.0),
        mat("turret_mtl_plate", 1, 1.0), mat("gun_mtl_plate", 1, 0.02)]}, b"")

    def look(paint):
        out = paints.painted_glb(None, {}, {"record": "Jump", "category": "spaceships"}, glb, paint)
        return out, [round(m["pbrMetallicRoughness"]["baseColorFactor"][0], 4) for m in models._read_glb(out)[0]["materials"]]
    return glb, look


def test_default_colors_come_from_the_material_when_the_record_names_none(tmp_path, monkeypatch):
    lin = lambda v: round(paints._linear(v), 4)  # noqa: E731
    _, look = _jump(tmp_path, monkeypatch, [{"name": "DefaultPalette", "value": "Libs/Foundry/Records/TintPalettes/Brand/ORIG/jump_default"}])
    assert look("")[1] == [lin(238), lin(53), lin(238), 0.02]            # the gun keeps its own color
    assert look("Paint_Jump_Gold")[1] == [lin(10), lin(200), lin(10), 0.02]


def test_paints_work_on_a_ship_with_no_default_colors_anywhere(tmp_path, monkeypatch):
    _, look = _jump(tmp_path, monkeypatch, [])
    assert look("")[1] == [1.0, 1.0, 1.0, 0.02]                           # its panels' own tints
    assert look("Paint_Jump_Gold")[1][0] == round(paints._linear(10), 4)


def test_a_white_layer_tint_leaves_the_panel_its_own_color():
    """The 890 Jump's dark gray stern panels have their gray in the material, not the layer."""
    sub = lambda tint: {"layer_manifest": [{"authored_attributes": [  # noqa: E731
        {"name": "PaletteTint", "value": "0"}, {"name": "TintColor", "value": tint}]}]}
    pal = _pal([238] * 3, [53] * 3, [91] * 3)

    def shown(base, liv=None, **extras):
        doc = {"materials": [{"name": "Ship_mtl_Panel", "extras": {"source_name": "Panel", **extras},
                              "pbrMetallicRoughness": {"baseColorFactor": [0.12, 0.12, 0.12, 1]}}]}
        paints.repaint(doc, b"", pal, pal, ("Ship", {"Panel": sub(base)}, {"Panel": sub(liv)} if liv else None))
        return doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][0]
    assert shown("1,1,1") == shown("1,1,1", "1,1,1") == 0.12
    assert shown("0.3,0.3,0.3") == 0.3
    assert shown("0.3,0.3,0.3", "1,1,1") == 1.0         # a livery that whitens the panel
    assert shown("1,1,1", palette_tint=2) == 1.0        # exported in a wear layer's paint


def test_a_paint_without_a_material_goes_on_the_standard_hull(tmp_path, monkeypatch):
    """The Valkyrie CitizenCon, Nox Kue and pink Dragonfly kept their special skin in every paint."""
    import json
    node = lambda tags, mtl, sub=(): {"_Type_": "SGeometryNodeParams", "Tags": tags, "SubGeometry": list(sub),  # noqa: E731
                                      "Geometry": {"Geometry": {"path": "ship.cga"}, "Material": {"path": mtl}}}
    rec = node("", "ship_pink.mtl", [node("Paint_Red", ""), node("Paint_Camo", "ship_camo.mtl")])
    assert paints._names_material(rec, "") and paints._names_material(rec, "Paint_Camo")
    assert not paints._names_material(rec, "Paint_Red")

    def sub(name, family, channel=None, diffuse="1,1,1", tex=None):
        return {"shader_family": family, "authored_attributes": [{"name": "Name", "value": name}, {"name": "Diffuse", "value": diffuse}],
                "palette_routing": {"material_channel": {"name": channel}} if channel else None,
                "texture_slots": [{"role": "base_color", "slot": "TexSlot1", "export_path": tex}] if tex else []}
    root = tmp_path / "Ship.paints"
    pkg, mats = root / "Packages" / "Ship", root / "Data" / "Ship"
    pkg.mkdir(parents=True)
    mats.mkdir(parents=True)
    cat = lambda *a, **k: sub("star_kitten", "Illum", *a, **k)  # noqa: E731
    named = lambda subs: [(s["authored_attributes"][0]["value"], s) for s in subs]  # noqa: E731
    special = [sub("paint", "Illum", diffuse="0.4,0.05,0.1", tex="cat.png"), sub("pipes", "Illum", diffuse="0.03,0.03,0.03"), sub("seat", "Illum"), cat(tex="cat.png"),
               sub("rubber", "Illum"), sub("lights", "Illum")]
    plain = [sub("paint_primary", "HardSurface", "primary"), sub("pipes", "Illum", diffuse="0.2,0.2,0.2"), sub("seat", "Illum"),
             sub("decal_nacelle", "Illum"), sub("rubber", "Illum"), sub("lights", "Illum")]
    files = {"ship_pink": special, "ship": plain, "ship_camo": plain[:1], "ship_interior": [sub("floor", "Illum")]}
    for name, subs in files.items():
        (mats / f"{name}_TEX3.materials.json").write_text(json.dumps({"source_material_path": f"Data/Ship/{name}.mtl", "submaterials": subs}))
    (pkg / "scene.json").write_text(json.dumps({"root_entity": {
        "material_sidecar": "Data/Ship/ship_pink_TEX3.materials.json", "geometry_path": "Data/Ship/Ship.cga"}}))
    (pkg / "paints.json").write_text(json.dumps({"paint_variants": [
        {"subgeometry_tag": "Paint_Red", "exterior_material_sidecar": None},
        {"subgeometry_tag": "Paint_Camo", "exterior_material_sidecar": "Data/Ship/ship_camo_TEX3.materials.json"}]}))
    import struct
    cga = lambda name: b"#ivo" + bytes(4) + struct.pack("<II", 2, 16) + struct.pack("<IIQ", 1, 0, 0) \
        + struct.pack("<IIQ", paints.MTL_NAME_CHUNK, 0, 48) + name + bytes(9)  # noqa: E731

    def extract(settings, command, install, out, filter):
        (tmp_path / "Ship.paints" / "hull").mkdir()
        (tmp_path / "Ship.paints" / "hull" / "ship.cga").write_bytes(cga(b"Ship"))
    monkeypatch.setattr(paints.tools, "run", extract)
    file = paints.standard_material(None, {}, pkg, "Ship")
    assert file.name == "ship_TEX3.materials.json"
    (root / "hull" / "ship.cga").write_bytes(cga(b"objects/ship/ship_pink.mtl"))
    assert paints.standard_material(None, {}, pkg, "Ship") is None        # wears its own already
    std = paints._submaterial_list(file)
    assert not paints._takes_paint(named(special), std) and paints._takes_paint(std, named(special))
    assert [n for n, _ in std] == ["paint_primary", "pipes", "seat", "decal_nacelle", "rubber", "lights"]

    stem, base, liv = paints.livery_sources(pkg, "Ship", "Paint_Red")
    assert liv is None
    liv = paints._match_livery(paints._submaterial_list(paints._hull_sidecar(pkg, "Ship")), std)
    mat = lambda n, c: {"name": f"Ship_Pink_mtl_{n}", "extras": {"source_name": n},  # noqa: E731
                        "pbrMetallicRoughness": {"baseColorFactor": [*c, 1.0], "baseColorTexture": {"index": 0}}}
    doc = {"materials": [mat("paint", [0.4, 0.05, 0.1]), mat("pipes", [0.03] * 3), {**mat("star_kitten", [0.7] * 3), "alphaMode": "BLEND"}],
           "meshes": [{"primitives": [{"material": 0}, {"material": 2}]}, {"primitives": [{"material": 2}]}],
           "nodes": [{"mesh": 0}, {"mesh": 1}]}
    pal = _pal([200, 0, 0], [70, 74, 64], [161, 135, 83])
    paints.repaint(doc, b"", paints.UNPAINTED, pal, (stem, base, liv), standard=True)
    paint, pipes, _ = doc["materials"]
    assert doc["meshes"][0]["primitives"] == [{"material": 0}] and doc["nodes"] == [{"mesh": 0}, {}]    # no cat
    assert paint["pbrMetallicRoughness"]["baseColorFactor"][:3] == pal["primary"]
    assert "baseColorTexture" not in paint["pbrMetallicRoughness"] and paint["extras"]["palette_tint"] == 1
    assert pipes["pbrMetallicRoughness"]["baseColorFactor"][:3] == [0.2] * 3


def test_gray_chrome_over_black_is_metal_on_painted_panels():
    """The 890 Jump Steel came out as pale gray paint."""
    pal = dict(_pal([0, 0, 0], [0, 0, 0], [0, 0, 0]), spec={c: [0.279] * 3 for c in paints.CHANNELS})
    doc = {"materials": [{"name": "Ship_mtl_Panel", "extras": {"source_name": "Panel"}, "pbrMetallicRoughness": {"metallicFactor": 0.0}}]}
    paints.repaint(doc, b"", pal, pal, ("Ship", {"Panel": _sub("primary")}, None))
    assert doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] == 1.0


def test_a_full_camo_channel_is_the_ground_under_the_others(tmp_path):
    """The Nova's hull came out green on white: its tan covers everything under the green."""
    a = np.zeros((16, 16, 4), np.uint8)
    a[..., 2:] = 255
    a[:, :8, 1] = 255        # green on the left half
    a[:4, :, 0] = 255        # near black across the top
    Image.fromarray(a, "RGBA").save(tmp_path / "camo.png")
    black, green, tan = [0.01, 0.014, 0.01], [0.026, 0.045, 0.023], [0.114, 0.1, 0.068]
    png = paints.stencil_camo(tmp_path / "camo.png", [1, 1, 1], [black, green, tan], 1.0)
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), int)
    h, w = im.shape[:2]
    srgb = lambda c: [round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)) for v in c]  # noqa: E731
    for (y, x), c in (((0.1, 0.2), black), ((0.1, 0.8), black), ((0.7, 0.2), green), ((0.7, 0.8), tan)):
        assert np.abs(im[int(y * h), int(x * w)] - srgb(c)).max() <= 2


def test_a_turret_in_the_hulls_own_material_wears_its_special_skin():
    """The Nova's turret stayed white under the camo of its hull."""
    sub = lambda family, diffuse="1,1,1", ch=None: {"shader_family": family,  # noqa: E731
        "authored_attributes": [{"name": "Diffuse", "value": diffuse}], "palette_routing": {"material_channel": {"name": ch}} if ch else None}
    doc = {"materials": [{"name": n, "extras": {"source_name": "panel"}, "pbrMetallicRoughness": {
        "baseColorFactor": [1, 1, 1, 1], "baseColorTexture": {"index": 0}, "metallicFactor": 1.0}}
        for n in ("tank_mtl_panel", "tank_camo_mtl_panel", "gun_mtl_panel")]}
    pal = _pal([200, 0, 0], [70, 74, 64], [161, 135, 83])
    own = {"panel": sub("HardSurface", ch="primary")}
    paints.repaint(doc, b"", paints.UNPAINTED, pal, ("tank", own, {"panel": sub("Illum", "0.1,0.2,0.3")}), stock=True, mounts=True)
    turret, *rest = (m["pbrMetallicRoughness"] for m in doc["materials"])
    assert turret == {"baseColorFactor": [0.1, 0.2, 0.3, 1.0], "metallicFactor": 0.0}
    assert all(p["baseColorFactor"] == [1, 1, 1, 1] for p in rest)
    paints.repaint(doc, b"", paints.UNPAINTED, pal, ("tank", own, None), stock=True, mounts=True)     # in a paint
    assert doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == pal["primary"]


def test_the_tint_says_what_color_a_shiny_paint_is():
    lin = lambda h: [paints._linear(int(h[i:i + 2], 16)) for i in (0, 2, 4)]  # noqa: E731
    look = lambda tint, spec: paints._finish_color(lin(tint), lin(spec))  # noqa: E731
    tan = look("856D55", "E6E6E6")                           # Sabre Firebird Wikelo: came out gray white
    assert tan[0] > 1.25 * tan[1] > 1.4 * tan[2] and tan[0] > 2 * lin("856D55")[0]
    mint = look("5C5C5C", "7A9687")                          # Meteor Wikelo Sneak: silver, no longer green
    assert mint[1] < 1.12 * mint[0]
    assert look("726883", "FFCCA3")[0] > lin("726883")[0]    # never darker than its tint
    steel, gunmetal = look("000000", "757575")[0], look("000000", "717171")[0]
    assert 0.1 < steel < 0.18 and 0.05 < gunmetal < steel    # Constellation Mk V Centaurus, X1 Force
    assert look("000000", "656565") == [0.0] * 3             # paints named black
    assert look("2F2F2F", "3F4A56")[2] > 0.1                 # Hornet Silver Bluesilver's patches
    emerald = look("000000", "1C4E34")                       # Constellation Emerald: dark green, not black
    assert 0.1 > emerald[1] > 0.06 > 4 * emerald[0]
    for spec in ("532F03", "462600", "5F360A"):              # the Best in Show 2955 ships: golden brown in
        brown = look("212121", spec)                         # the game, near black here (Zeus, Polaris, Asgard)
        assert 0.08 < brown[0] < 0.2 and brown[0] > 2 * brown[1] > 2 * brown[2]


def test_a_pure_color_in_the_shine_alone_is_the_paint():
    trim = paints._finish_color([0.0] * 3, [0.044, 0.007, 0.004])        # Prowler Luminary: red, was black
    assert trim[0] > 0.1 and trim[0] > 5 * trim[1]
    teal = paints._finish_color([0.003, 0.019, 0.041], [0.002, 0.022, 0.030])    # its hull
    assert teal[2] > 0.08 and teal[2] > 1.5 * teal[1] > 5 * teal[0]
    red = paints._finish_color([0.031, 0.002, 0.002], [0.07, 0.001, 0.001])      # Aurora SE: still dark
    assert 0.1 < red[0] < 0.17
    gray = [0.032] * 3
    assert paints._finish_color(gray, [0.017, 0.031, 0.042]) == gray     # a Hornet's gray under a bluish gloss


def test_a_paint_with_a_second_color_keeps_its_own_and_shines_in_the_other():
    """The Stingray Marina: blue with a gold shine. Mixed it was only a lighter blue."""
    blue, gold = [0.033, 0.1, 0.165], [0.216, 0.112, 0.023]
    assert paints._finish_color(blue, gold) == blue and not paints._metal_paint(blue, gold)
    doc, m = {}, {"pbrMetallicRoughness": {"roughnessFactor": 0.9}}
    paints._set_gloss(doc, m, blue, gold)
    shine = m["extensions"]["KHR_materials_specular"]["specularColorFactor"]
    assert shine[0] > 1.5 * shine[1] > 5 * shine[2] and m["pbrMetallicRoughness"]["roughnessFactor"] < 0.5
    assert doc["extensionsUsed"] == ["KHR_materials_specular"]
    plain = {"pbrMetallicRoughness": {}}
    paints._set_gloss({}, plain, blue, [0.044] * 3)
    assert "extensions" not in plain


def test_a_black_layer_without_a_picture_stays_black():
    """The Cyclone's carbon fiber: a light gray tint over a layer that is black by itself."""
    def sm(own, **more):
        return {"layer_manifest": [{"authored_attributes": [{"name": "TintColor", "value": "0.7,0.7,0.7"}],
                                    "layer_snapshot": {"diffuse": own, "metallic": 0.0}, **more}]}
    assert max(paints._layer_tint(sm([0.017] * 3))) < 0.02
    assert paints._layer_tint(sm([1.0] * 3)) == [0.7] * 3
    assert paints._layer_tint(sm([0.017] * 3, diffuse_export_path="panel.png")) == [0.7] * 3


def test_a_decal_the_game_hides_is_left_out():
    """The Cyclone's sponsor logos have no opacity: only the racing models show them."""
    decal = {"decoded_feature_flags": {"has_decal": True}, "authored_attributes": [{"name": "Shader", "value": "Illum"}]}
    assert paints._unseen_decal(decal)
    decal["authored_attributes"].append({"name": "Opacity", "value": "1"})
    assert not paints._unseen_decal(decal)
    assert not paints._unseen_decal({"authored_attributes": [{"name": "Shader", "value": "Illum"}]})


def test_a_stencil_with_a_color_of_its_own_is_paint():
    """The Stingray Marina's copper stripes, whose shine alone is green."""
    sm = {"public_params": {"StencilTintOverride": 0, "StencilDiffuseColor": "0.39,0.13,0.068", "StencilSpecularColor": "0.53,1,0.43"}}
    assert paints._stencil_specs(sm) is None and paints._stencil_paints(sm)[0][0] == 0.39


def test_a_faint_stencil_shows_under_an_iridescent_finish():
    """The fine rings on the Wikelo Meteor and Wolf have an opacity of 1 to 5%."""
    faint = {"public_params": {"StencilOpacity": 0.02, "IridescenceStrength": 1.0}}
    assert paints._stencil_opacity(faint) == paints.SHEEN_STENCIL
    assert paints._stencil_opacity({"public_params": {"StencilOpacity": 0.02}}) == 0.02      # the Aurora's
    assert paints._stencil_opacity({"public_params": {"StencilOpacity": 0.0, "IridescenceStrength": 1.0}}) == 0
    assert paints._stencil_opacity({"public_params": {"StencilOpacity": 0.7, "IridescenceStrength": 1.0}}) == 0.7


def test_a_stencil_with_only_plain_gloss_is_paint():
    """The Golem's white and blue stripes, the Wikelo Intrepid's hexagons: 0.04 is no fleck."""
    sm = _camo_material(StencilSpecularColor="0.04,0.04,0.04", StencilDiffuseColor="0.002,0.227,0.356")
    assert paints._stencil_specs(sm) is None and paints._stencil_paints(sm)[0] == [0.002, 0.227, 0.356]
    grey = _camo_material(StencilSpecularColor="0.122,0.122,0.122", StencilDiffuseColor="0.13,0.136,0.138")
    assert paints._stencil_specs(grey) is None                                               # the Vanguard's
    pink = _camo_material(StencilSpecularColor="0.855,0.112,0.407", StencilDiffuseColor="0.025,0.012,0.021")
    assert paints._stencil_specs(pink)[0][0] == [0.855, 0.112, 0.407]                        # the Railen's


def _layer_of(tint, diffuse, spec):
    return {"layer_manifest": [{"layer_snapshot": {"diffuse": [diffuse] * 3, "specular": spec},
                                "authored_attributes": [{"name": "TintColor", "value": tint}]}]}


def test_layered_materials_get_their_layers_color(tmp_path):
    import io

    from PIL import Image

    def image(v):
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (v, v, v)).save(buf, "PNG")
        return buf.getvalue()
    dark, light = image(20), image(240)
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(dark) + len(light)}],
           "bufferViews": [{"buffer": 0, "byteLength": len(dark)}, {"buffer": 0, "byteOffset": len(dark), "byteLength": len(light)}],
           "images": [{"bufferView": 0, "mimeType": "image/png"}, {"bufferView": 1, "mimeType": "image/png"}],
           "textures": [{"source": 0}, {"source": 1}], "materials": []}

    def add(semantic, texture=None, **ex):
        pbr = {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0}
        if texture is not None:
            pbr["baseColorTexture"] = {"index": texture}
        doc["materials"].append({"extras": {"shader": "LayerBlend_V2", "semantic": semantic, **ex}, "pbrMetallicRoughness": pbr})
    bronze = [0.26, 0.19, 0.12]
    add(_layer_of("0.0056,0.0056,0.0056", 1.0, [0.033] * 3))        # Hornet F7A Mk II wing guns: came out white
    add(_layer_of("0,0,0", 0.007, bronze))                          # P4-AR copper: came out black
    add(_layer_of("0.5,0.5,0.5", 0.0, bronze), 0)
    add(_layer_of("0.4,0.4,0.4", 1.0, [0.033] * 3), 0)              # another layer's map
    add(_layer_of("0.4,0.4,0.4", 1.0, [0.033] * 3), 1)              # only detail
    add(_layer_of("1,1,1", 1.0, [0.033] * 3), 0)                    # its map is its color
    add(_layer_of("1,1,1", 0.0, [1.0] * 3), 0, palette_tint=1)
    glb = tmp_path / "gun.glb"
    models._write_glb(glb, doc, dark + light)
    assert models.fix_metal_color(glb, lambda *_: None) == 6
    got = [m["pbrMetallicRoughness"] for m in models._read_glb(glb)[0]["materials"]]
    assert [round(p["baseColorFactor"][0], 4) for p in got] == [0.0056, 0.26, 0.13, 0.4, 0.4, 1.0, 1.0]
    assert ["baseColorTexture" in p for p in got] == [False, False, False, False, True, True, False]
    assert [p["metallicFactor"] for p in got[:5]] == [0.0, 1.0, 1.0, 0.0, 0.0]
    before = glb.stat().st_mtime_ns
    assert models.fix_metal_color(glb, lambda *_: None) == 0 and glb.stat().st_mtime_ns == before


def test_a_chrome_paint_keeps_the_tints_of_the_panels():
    """The Idris Ironcore: every panel was the same light gray, its turrets near black."""
    blank = {"layer_manifest": [{"layer_snapshot": {"diffuse": [1.0] * 3, "specular": [1.0] * 3, "metallic": 1.0},
                                 "authored_attributes": [{"name": "TintColor", "value": "0.5,0.5,0.5"}]}]}
    old = _pal([124, 134, 112], [70, 74, 64], [161, 135, 83])
    new = dict(_pal([0, 0, 0], [0, 0, 0], [0, 0, 0]), spec={c: [0.144] * 3 for c in paints.CHANNELS})
    doc = {"materials": [
        {"name": "Ship_mtl_Panel", "extras": {"source_name": "Panel"}, "pbrMetallicRoughness": {}},
        {"name": "turret", "extras": {"palette_tint": 1, "semantic": blank},
         "pbrMetallicRoughness": {"baseColorFactor": [*old["primary"], 1.0]}}]}
    paints.repaint(doc, b"", old, new, ("Ship", {"Panel": {**_sub("primary"), **blank}}, None))
    for m in doc["materials"]:
        assert m["pbrMetallicRoughness"]["baseColorFactor"][:3] == [0.072] * 3
        assert m["pbrMetallicRoughness"]["metallicFactor"] == 1.0


def test_a_ship_without_a_palette_takes_the_stock_one(monkeypatch):
    """The Nova's wheels were white; its skirts have a tint of their own and keep it."""
    stock = {"primary": [1.0] * 3, "secondary": [0.162] * 3, "tertiary": [0.0075] * 3, "glass": [0.2] * 3, "spec": {}, "decal": []}
    monkeypatch.setattr(paints, "palette_lin", lambda install, rel: stock if rel.endswith("/default.json") else None)
    pal = paints._no_palette(None)
    assert pal["glass"] is None

    def sub(tint):
        return {"shader_family": "HardSurface", "layer_manifest": [{"palette_channel": {"name": "secondary"}, "authored_attributes": [
            {"name": "TintColor", "value": tint}, {"name": "PaletteTint", "value": "2"}]}]}
    base = {"wheel": sub("1,1,1"), "skirt": sub("0.133,0.133,0.133")}
    doc = {"materials": [{"name": f"tank_mtl_{k}", "extras": {"source_name": k, "palette_tint": 2}, "pbrMetallicRoughness": {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0]}} for k in base]}
    doc["materials"].append({"name": "component_master_01_mtl_rubber", "extras": {"source_name": "rubber", "palette_tint": 3},
                             "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}})
    trim = {"layer_manifest": [{"authored_attributes": [{"name": "TintColor", "value": "0.016,0.016,0.016"}]}]}
    doc["materials"].append({"name": "component_master_01_mtl_trim", "extras": {"source_name": "trim", "palette_tint": 1, "semantic": trim},
                             "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0]}})
    assert paints._channel(base["wheel"]) == "secondary"
    paints.repaint(doc, b"", paints.UNPAINTED, pal, ("tank", base, None), stock=True)
    wheel, skirt, rubber, trim = (m["pbrMetallicRoughness"]["baseColorFactor"][0] for m in doc["materials"])
    assert abs(wheel - 0.162) < 1e-6 and abs(skirt - 0.133) < 1e-6 and abs(rubber - 0.0075) < 1e-6 and abs(trim - 0.016) < 1e-6
    monkeypatch.setattr(paints, "palette_lin", lambda install, rel: None)
    assert paints._no_palette(None) is paints.NO_PALETTE


def _red_bottle(shine=0.298, **layer):
    return {"shader_family": "HardSurface",
            "shader_graph": {"values": {"Primary Diff": [0.7] * 3, "Primary Spec": [shine] * 3}},
            "layer_manifest": [{"layer_snapshot": {"metallic": 1, "diffuse": [0.56] * 3, "specular": [0.617] * 3},
                                "authored_attributes": [{"name": "PaletteTint", "value": "0"}, {"name": "UVTiling", "value": "2"},
                                                        {"name": "TintColor", "value": "0.888,0.888,0.888"}],
                                "resolved_material": {"authored_public_params": [{"name": "LayerTiling", "value": "3"}]},
                                "diffuse_export_path": "atlas.png", **layer}]}


def test_glossy_paint_marked_as_metal_keeps_its_picture(tmp_path):
    Image.new("RGB", (8, 8), (115, 45, 41)).save(tmp_path / "atlas.png")
    pal = _pal([255, 255, 255], [0, 0, 0], [0, 0, 0])

    def look(sm, **pbr):
        doc, bin_ = _png_doc([[[255] * 3] * 4] * 4)
        doc["materials"] = [{"name": "roc_mtl_atlas_020", "extras": {"source_name": "atlas"}, "pbrMetallicRoughness": {
            "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1.0, **pbr}}]
        paints.repaint(doc, bin_, pal, pal, ("roc", {"atlas": sm}, None), tmp_path)
        return doc["materials"][0]["pbrMetallicRoughness"]
    shown = {"baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [0.5, 0.5]}}}}
    bottle = look(_red_bottle(), **shown)
    assert bottle["metallicFactor"] == 0.0 and bottle["baseColorFactor"][:3] == pytest.approx([0.49] * 3)
    # the layer's own picture, repeated by the layer's tiling
    assert bottle["baseColorTexture"] == {"index": 1, "extensions": {"KHR_texture_transform": {"scale": [6.0, 6.0]}}}
    # a print's model has no pictures: their average color
    plain = look(_red_bottle())
    assert "baseColorTexture" not in plain and plain["baseColorFactor"][0] == pytest.approx(0.49 * paints._linear(115), rel=0.01)
    # a real metal's shine stays metal
    assert look(_red_bottle(shine=0.4), **shown)["metallicFactor"] == 1.0


def test_glossy_paint_on_parts_of_another_material_file(tmp_path):
    Image.new("RGB", (8, 8), (115, 45, 41)).save(tmp_path / "atlas.png")
    sm = {**_red_bottle(), "authored_attributes": [{"name": "Name", "value": "atlas"}]}
    (tmp_path / "GRIN_roc_TEX3.materials.json").write_text(json.dumps({"submaterials": [sm]}))
    mat = lambda name: {"name": name, "extras": {"source_name": "atlas"}, "pbrMetallicRoughness": {"metallicFactor": 1.0}}  # noqa: E731
    doc = {"materials": [mat("grin_roc_mtl_atlas_1"), mat("hull_mtl_atlas_2"), mat("other_mtl_atlas_3")]}
    _, n = paints._mounted_gloss(doc, b"", tmp_path, ("hull",))
    assert n == 1 and [m["pbrMetallicRoughness"]["metallicFactor"] for m in doc["materials"]] == [0.0, 1.0, 1.0]


def _emblem(**ex):
    return {"name": "roc_mtl_livery_1", "alphaMode": "BLEND",
            "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "baseColorTexture": {"index": 0}},
            "extras": {"source_name": "livery", "semantic": {
                "shader_family": "MeshDecal", "public_params": {"StencilDiffuseBreakup": 0.5, "StencilOpacity": 1},
                "texture_slots": [{"slot": "TexSlot7", "path": "$TintPaletteDecal"}]}, **ex}}


def test_the_palettes_emblem_is_drawn_in_its_decal_colors(tmp_path):
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[0] = 255           # all three channels: red wins
    mask[1] = (0, 255, 255, 0)
    mask[2] = (120, 0, 0, 255)      # just below half: nothing
    Image.fromarray(mask).save(tmp_path / "emblem.png")
    colors = [[0.1] * 3, [0.4, 0.0, 0.0], [1.0] * 3]

    def draw(textures):
        doc, bin_ = _png_doc([[[255] * 3] * 4] * 4)
        plain = _emblem()
        plain["extras"]["semantic"]["texture_slots"] = []
        doc["materials"] = [_emblem(opacity=0.74), plain]
        bin_, n = paints.draw_emblems(doc, bin_, tmp_path / "emblem.png", colors,
                                      {"livery": {"shader_graph": {"textures": textures}}})
        assert n == 1 and "emblem" not in plain["extras"]
        m = doc["materials"][0]
        assert m["extras"]["emblem"] and m["pbrMetallicRoughness"]["baseColorFactor"] == [1, 1, 1, 0.74]
        view = doc["bufferViews"][doc["images"][1]["bufferView"]]
        img = Image.open(io.BytesIO(bin_[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]))
        return np.asarray(img, float) / 255
    a = draw({"StencilMap": "$TintPaletteDecal"})
    assert list(a[:, 0, 3]) == [1, 1, 0, 0]
    assert paints._linear(round(a[0, 0, 0] * 255)) == pytest.approx(0.15, abs=0.01)
    assert paints._linear(round(a[1, 0, 0] * 255)) == pytest.approx(0.6, abs=0.01) and a[1, 0, 1] == 0
    # a version of the shader that mottles instead of brightening
    a = draw({"StencilMap": "$TintPaletteDecal", "StencilBreakup": "noise"})
    assert paints._linear(round(a[0, 0, 0] * 255)) == pytest.approx(0.1, abs=0.01)


def test_the_emblem_is_found_by_the_games_name_for_it(tmp_path):
    decal = {"source_path": "Textures/Emblems/grin.tif", "export_path": "Data/Textures/emblems/grin_TEX3.png"}
    (tmp_path / "palettes.json").write_text(json.dumps({"palettes": [{"decal": None}, {"decal": decal}]}))
    assert paints._emblem_file(tmp_path, "textures/emblems/GRIN.tif") == decal["export_path"]
    assert paints._emblem_file(tmp_path, "") is None and paints._emblem_file(tmp_path, "textures/other.tif") is None


def test_a_part_with_its_own_palette_gets_no_ship_emblem(tmp_path):
    Image.new("RGB", (4, 4), (255, 0, 0)).save(tmp_path / "emblem.png")
    doc, bin_ = _png_doc([[[255] * 3] * 4] * 4)
    hull, board, unnamed = _emblem(), _emblem(), _emblem()
    hull["extras"]["semantic"]["palette"] = {"source_name": "ship"}
    board["extras"]["semantic"]["palette"] = {"source_name": "darkgrey_orange"}
    board["name"] = unnamed["name"] = "chess_mtl_logo_2"
    doc["materials"] = [hull, board, unnamed]
    _, n = paints.draw_emblems(doc, bin_, tmp_path / "emblem.png", [[1.0] * 3] * 3, {}, "roc")
    assert n == 2 and "emblem" not in board["extras"]


def _slots(*names, active=()):
    return [(n, {"index": 46 + i, "submaterial_name": n,
                 "activation_state": {"state": "active" if 46 + i in active else "inactive" if n == "--" else "active"}})
            for i, n in enumerate(names)]


def test_two_slots_of_one_name_are_told_apart():
    """The Asgard has two unused slots called "--": the Skullcrusher's skull goes in the
    first, which the hull has faces for, the SteelTek switches on the second."""
    base = _slots("Hull", "--", "--")
    doc = {"materials": [{"name": "ship_ext_mtl_Hull_046", "extras": {"source_name": "Hull"}},
                         {"name": "ship_ext_mtl_--_047", "extras": {"source_name": "--"}}]}
    stock = dict(paints._by_slot(base))
    assert paints._sub_key(doc["materials"][1], stock) == "--#47"

    def grafted(liv):
        return paints._graftable(doc, paints._activated(stock, paints._match_livery(base, liv)), "ship_ext_mtl_", stock)
    skull = _slots("Hull", "livery_decal", "--")
    assert paints._match_livery(base, skull)["--#47"] is skull[1][1]
    assert grafted(skull) == ["--"]
    # a paint that leaves a panel's slot empty doesn't take the panel away
    assert "Trim" not in paints._match_livery([*base, *_slots("Trim")], [*base, *_slots("--")])
    assert grafted(_slots("Hull", "--", "--", active=(48,))) == []
    assert grafted(_slots("Hull", "--", "--", active=(47,))) == ["--"]


def _painted_part(px, tint, root=None, own=None):
    doc, bin_ = _png_doc(px)
    doc["materials"] = [{"name": "ship_ext_mtl_Panel_03", "extras": {"source_name": "Panel", "palette_tint": 1},
                         "pbrMetallicRoughness": {"baseColorFactor": [*tint, 1.0], "baseColorTexture": {"index": 0}}}]
    if own is not None:
        from PIL import Image
        Image.fromarray(own).save(root / "own.png")
        (root / "ship_ext_TEX3.materials.json").write_text(json.dumps({"submaterials": [{
            "index": 3, "authored_attributes": [{"name": "Name", "value": "Panel"}],
            "layer_manifest": [{"texture_slots": [{"role": "base_color", "export_path": "own.png"}]}]}]}))
    return doc, *paints._plain_pictures(doc, bin_, root, ("ship_ext",))


def _mean(doc, bin_):
    import numpy as np
    from PIL import Image
    t = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    v = doc["bufferViews"][doc["images"][doc["textures"][t]["source"]]["bufferView"]]
    at = v.get("byteOffset", 0)
    return np.asarray(Image.open(io.BytesIO(bin_[at:at + v["byteLength"]])).convert("RGB"), float).reshape(-1, 3).mean(axis=0)


def test_stock_paint_comes_out_of_a_parts_picture(tmp_path):
    import numpy as np
    tan = [0.738, 0.73, 0.651]
    full = lambda *c: np.full((16, 16, 3), c, np.uint8)  # noqa: E731
    doc, bin_, n = _painted_part(full(188, 186, 166), tan)      # the Asgard's side doors
    assert n == 1 and _mean(doc, bin_).min() > 252
    assert _painted_part(full(255, 255, 255), tan)[2] == 0      # its hull: nothing in there
    assert _painted_part(full(184, 184, 184), tan)[2] == 0      # a gray of its own
    own = full(200, 190, 180)
    doc, bin_, n = _painted_part((own * np.array(tan)).round(), tan, tmp_path, own)
    assert n == 1 and abs(_mean(doc, bin_) - [200, 190, 180]).max() < 1
    assert _painted_part(own, tan, tmp_path, own)[2] == 0       # its own map as it is
    gray = full(220, 220, 220)      # paint and wear: only the color comes out
    doc, bin_, n = _painted_part((gray * np.array(tan) * 0.85).round(), tan, tmp_path, gray)
    assert n == 1 and np.ptp(_mean(doc, bin_)) < 3


def test_a_black_under_a_shine_of_its_own_color_is_that_color():
    out = paints._finish_color([0.002, 0.008, 0.008], [0.021, 0.053, 0.053])      # Alliance Aid Green
    assert out[1] > 0.055 and out[1] == out[2] > 2 * out[0]
    assert paints._finish_color([0.008] * 3, [0.053] * 3) == [0.008] * 3          # plain gloss


def test_a_stencils_own_shine_shows_under_a_sheen_only():
    """The Prowler Harmony's teal: its decal color alone is near black."""
    sm = {"public_params": {"StencilTintOverride": 2, "IridescenceStrength": 1.4, "StencilSpecularColor": "0.03,0.16,0.28",
                            "StencilSpecularColor2": "0.04,0.04,0.04"}}
    pal = {**_pal([39, 23, 23], [10, 26, 34], [35, 36, 44]), "decal": [[0.001, 0.014, 0.017]] * 3}
    assert paints._stencil_colors(sm, pal) == pal["decal"]                       # no sheen
    sm["texture_slots"] = [{"role": "iridescence", "slot": "TexSlot10", "export_path": "teal.png"}]
    teal, plain, _ = paints._stencil_colors(sm, pal)
    assert teal[2] > 0.29 and plain == pal["decal"][1]                          # plain gloss adds nothing
