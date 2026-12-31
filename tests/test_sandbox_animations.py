"""Asset-free regression tests for the Blender receiver (no bpy required)."""
import ast
import importlib
import os
import sys
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "scsandbox/blender/sc_sandbox_addon.py"
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
namespace = {"importlib": importlib, "os": os, "traceback": traceback}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in {
        "compatible_package_animation_items", "refresh_appended_materials"
    }:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), namespace)
choose = namespace["compatible_package_animation_items"]
refresh = namespace["refresh_appended_materials"]


class Root(dict):
    name = "Synthetic Rescue Transport"


def fake_ops(channels, displayed, object_hashes):
    def parse_fragment(key):
        return (0, key.split(":", 2)[2]) if key.startswith("fragment:") else None

    def lookup(pkg, key):
        parsed = parse_fragment(key)
        return {"channels": channels.get(parsed[1] if parsed else key, set())}

    return SimpleNamespace(
        _iter_candidate_bone_objects=lambda root: object_hashes,
        _object_bone_hash_keys=lambda obj: obj,
        _find_animation_clip=lookup,
        _normalized_bone_channels=lambda clip: dict.fromkeys(clip["channels"]),
        _animation_clips=lambda pkg: [{"name": key} for key in channels],
        available_package_animation_items=lambda pkg: displayed,
        _parse_fragment_animation_key=parse_fragment,
    )


class ClipSelectionTests(unittest.TestCase):
    def test_asset_qualified_clip_wins_when_two_full_matches(self):
        generic = "rear_door_open"
        rescue = "animations/rescue_rear_door_open.caf"
        cockpit = "animations/cockpit_rear_door_open.caf"
        ops = fake_ops(
            {generic: {"p", "missing"}, rescue: {"p", "door", "cover"},
             cockpit: {"p", "cockpit"}},
            [("fragment:0:" + generic, "Rear Door Open")],
            [("decorated-p", "p"), ("door",), ("cover",), ("cockpit",)],
        )
        self.assertEqual(choose(None, Root(), ops),
                         [(rescue, "Rescue Rear Door Open [3/3]", 3, 3)])

    def test_unique_compatible_clip_selected(self):
        generic = "door_close"
        variant = "animations/variant_door_close.caf"
        ops = fake_ops({generic: {"missing"}, variant: {"door"}},
                       [("fragment:0:" + generic, "Door Close")], [("door",)])
        self.assertEqual(choose(None, Root(), ops)[0][0], variant)

    def test_ambiguous_choice_does_not_guess(self):
        generic = "door_open"
        ops = fake_ops(
            {generic: {"p", "missing"}, "a_door_open.caf": {"p"},
             "b_door_open.caf": {"p"}},
            [("fragment:0:" + generic, "Door Open")], [("p",)],
        )
        self.assertEqual(choose(None, Root(), ops),
                         [("fragment:0:" + generic, "Door Open [1/2]", 1, 2)])

    def test_complete_generic_unchanged_and_zero_match_reported(self):
        ops = fake_ops({"door_open": {"door"}, "wheel_deploy": {"wheel"}},
                       [("fragment:0:door_open", "Door Open"),
                        ("fragment:0:wheel_deploy", "Wheel Deploy")], [("door",)])
        self.assertEqual(choose(None, Root(), ops), [
            ("fragment:0:door_open", "Door Open [1/1]", 1, 1),
            ("fragment:0:wheel_deploy", "Wheel Deploy [0/1]", 0, 1),
        ])

    def test_never_substitute_different_operation(self):
        ops = fake_ops({"door_open": {"missing"}, "a_door_close.caf": {"door"}},
                       [("fragment:0:door_open", "Door Open")], [("door",)])
        self.assertEqual(choose(None, Root(), ops)[0][0], "fragment:0:door_open")


class MaterialRefreshTests(unittest.TestCase):
    def test_refreshes_only_supplied_roots_and_reports_failure(self):
        calls = []
        def translator(context, root):
            calls.append((context, root))
            if root == "bad":
                raise ValueError("test failure")
            return 7
        mod = ModuleType("starbreaker_addon.runtime.package_ops")
        mod.refresh_materials_for_package_root = translator
        with patch.dict(sys.modules, {mod.__name__: mod}), patch.object(traceback, "print_exc"):
            self.assertEqual(refresh("context", ["new", "bad", "another"]), (14, ["test failure"]))
        self.assertEqual(calls, [("context", "new"), ("context", "bad"), ("context", "another")])

    def test_starbreaker_without_a_refresh_is_not_an_error(self):
        mod = ModuleType("starbreaker_addon.runtime.package_ops")  # 0.4.1 has no such function
        with patch.dict(sys.modules, {mod.__name__: mod}):
            self.assertEqual(refresh("context", ["new"]), (0, []))


if __name__ == "__main__":
    unittest.main()
