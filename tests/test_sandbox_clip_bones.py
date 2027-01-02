"""Which bones a clip moves, so Play can be taken back for just those parts."""
import ast
import json
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "scsandbox/blender/sc_sandbox_addon.py"


def _functions(*names):
    import os
    ns = {"json": json, "os": os, "re": re, "_bone_cache": {}}
    for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), str(SOURCE), "exec"), ns)
    return ns


def test_bones_come_from_the_clip_or_its_own_file(tmp_path):
    clip_bones = _functions("_bone_keys", "clip_name", "clip_moves", "clip_bones")["clip_bones"]
    (tmp_path / "door.json").write_text(json.dumps({"bones": {"0x0000000A": {}, "0x0000000b": {}}}))
    (tmp_path / "scene.json").write_text(json.dumps({"root_entity": {"animations": [
        {"name": "gear", "bones": {"12": {}}}, {"name": "door_open", "sidecar": "door.json"}]}}))
    ship = {"starbreaker_scene_path": str(tmp_path / "scene.json")}
    assert clip_bones(ship, "fragment:1:gear") == {12}
    assert clip_bones(ship, "door_open") == {10, 11}
    assert clip_bones(ship, "no such clip") == set()
