"""The short link the Blender add-on opens an export through (Windows only)."""
import ast
import hashlib
import os
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "scsandbox/blender/sc_sandbox_addon.py"
_ns = {"hashlib": hashlib, "os": os, "sys": sys}
for _node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
    if isinstance(_node, ast.FunctionDef) and _node.name in ("short_path", "sandbox_folder"):
        exec(compile(ast.Module([_node], []), str(SOURCE), "exec"), _ns)
short_path = _ns["short_path"]


def _export(home):
    scene = home / "builds" / "LIVE" / "1" / "models" / "ship.animated" / "Packages" / "ship" / "scene.json"
    scene.parent.mkdir(parents=True)
    scene.write_text("{}")
    return scene


@pytest.mark.skipif(sys.platform != "win32", reason="folder links of Windows")
def test_an_export_opens_through_a_short_link(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHYARD_SANDBOX", str(tmp_path / "sandbox"))
    scene = _export(tmp_path)
    short = short_path(str(scene))
    assert len(short) < len(str(scene)) and os.path.samefile(short, scene)
    assert short_path(str(scene)) == short  # the link is used again
    scene.unlink()
    for folder in list(scene.parents)[:3]:
        folder.rmdir()
    assert not os.path.exists(short)
    scene.parent.mkdir(parents=True)
    scene.write_text("{}")
    assert os.path.samefile(short_path(str(scene)), scene)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes a link")
def test_elsewhere_the_path_stays(tmp_path):
    assert short_path(str(_export(tmp_path))) == str(tmp_path / "builds/LIVE/1/models/ship.animated/Packages/ship/scene.json")
