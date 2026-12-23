import ast
import json
import urllib.request
from pathlib import Path

import pytest

from scsandbox import blendertools, config, sandbox, server


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path))
    return tmp_path


def _call(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def test_blender_picks_up_each_spawn_once(home):
    httpd, _app, url = server.start(config.load(), port=0, auto=False)
    try:
        sandbox.announce(url)
        base = (home / "sandbox" / "server.txt").read_text(encoding="utf-8")  # as the add-on finds it
        sandbox.add("r1", "Ship", Path("a.glb"), "LIVE", "1")
        items = _call(base + "api/sandbox/pending")["items"]
        assert [i["name"] for i in items] == ["Ship"]
        _call(base + "api/sandbox/loaded", {"seq": items[0]["seq"]})
        assert _call(base + "api/sandbox/pending")["items"] == []
        assert len(_call(base + "api/sandbox/queue")["items"]) == 1  # still in the app's list
        # numbering starts over after clearing the queue, and new spawns still arrive
        _call(base + "api/sandbox/clear", {})
        sandbox.add("r2", "Gun", Path("b.glb"), "LIVE", "1")
        assert [i["name"] for i in _call(base + "api/sandbox/pending")["items"]] == ["Gun"]
    finally:
        httpd.shutdown()


def test_old_queue_entries_are_not_spawned(home):
    sandbox.queue_path().write_text(json.dumps([{"seq": 1, "name": "Old", "glb": "a.glb"}]), encoding="utf-8")
    sandbox.add("r", "New", Path("b.glb"), "LIVE", "1")
    assert [i["name"] for i in sandbox.pending()] == ["New"]


def test_open_script_matches_the_addon():
    ast.parse(blendertools._OPEN_EXPR)
    addon = ast.parse(blendertools.ADDON_SRC.read_text(encoding="utf-8"))
    names = {n.name for n in addon.body if isinstance(n, ast.FunctionDef)}
    assert "start_sandbox()" in blendertools._OPEN_EXPR and "start_sandbox" in names
