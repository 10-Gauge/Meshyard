"""Which parts count when a ship stands on its landing gear in the Blender sandbox."""
import ast
import json
import os
import re
import zlib
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "scsandbox/blender/sc_sandbox_addon.py"
USED = ("_bone_keys", "_stored", "clip_name", "clip_moves", "clip_bones", "gear_clips", "part_bones",
        "standing_parts")


class Part(dict):
    def __init__(self, name, *children, **props):
        super().__init__(starbreaker_source_node_name=name, **props)
        self.parent, self.children_recursive = None, [*children, *(c for k in children for c in k.children_recursive)]
        for c in children:
            c.parent = self

    __hash__ = object.__hash__


def _functions():
    ns = {"json": json, "os": os, "re": re, "zlib": zlib, "_bone_cache": {}, "_gear_cache": {},
          "POSED": "starbreaker_animation_modes"}
    for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name in USED:
            exec(compile(ast.Module([node], []), str(SOURCE), "exec"), ns)
    return ns


def _clip(name, bone, fragment=""):
    return {"name": name, "bones": {f"0x{zlib.crc32(bone.encode()):08X}": {}},
            "fragments": [{"fragment": fragment}] if fragment else []}


def _ship(tmp_path, *parts, **modes):
    (tmp_path / "scene.json").write_text(json.dumps({"root_entity": {"animations": [
        _clip("legs_down", "leg", "Landing_Gear"), _clip("landing_gear_retract", "leg"),
        _clip("ramp_open", "ramp", "SCItemDoor"), _clip("hull_tilt", "hull")]}}))
    return Part("ship", *parts, starbreaker_scene_path=str(tmp_path / "scene.json"),
                starbreaker_animation_modes=json.dumps(modes))


def test_gear_clips_are_found_by_name_or_by_what_plays_them(tmp_path):
    assert _functions()["gear_clips"](_ship(tmp_path)) == {"legs_down", "landing_gear_retract"}


def test_an_open_ramp_does_not_hold_the_ship_up(tmp_path):
    def names(**modes):
        ship = _ship(tmp_path, Part("hull", Part("leg", Part("foot"))), Part("ramp", Part("step")), **modes)
        return {p["starbreaker_source_node_name"] for p in _functions()["standing_parts"](ship)}
    everything = {"ship", "hull", "leg", "foot", "ramp", "step"}
    assert names(legs_down="snap_last") == everything
    assert names(legs_down="snap_last", ramp_open="none") == everything
    assert names(legs_down="snap_last", ramp_open="action") == everything - {"ramp", "step"}
    # the legs count even when something else moved what they hang on
    assert names(legs_down="snap_last", hull_tilt="snap_last") == everything - {"hull"}
