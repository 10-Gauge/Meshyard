"""What the app does when StarBreaker can't export a ship."""
import json
import struct

import pytest

from scsandbox import installs, loadout, models, tools


def _glb(path, generator, name="hull"):
    body = json.dumps({"asset": {"version": "2.0", "generator": generator}, "scene": 0, "scenes": [{"nodes": [0]}],
                       "nodes": [{"name": name}]}).encode()
    body += b" " * (-len(body) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(body), len(body), 0x4E4F534A) + body)
    return path


@pytest.fixture
def ship(tmp_path, monkeypatch):
    """A ship whose export works or fails as told, and the raw files tried instead."""
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(models, "_record", lambda *a: None)
    monkeypatch.setattr(models, "_failed", {})
    monkeypatch.setattr(loadout, "fix_missing_parts", lambda *a: 0)
    state = {"works": False, "exports": 0, "raw": []}

    def export(settings, command, install, asset, out, lod, tag=None, log=print):
        state["exports"] += 1
        if not state["works"]:
            out.write_bytes(b"glTF half a file")
            raise tools.ToolError("memory allocation failed")
        _glb(out, "starbreaker-gltf", "whole ship")

    def raw(install, settings, geo, out):
        state["raw"].append(geo)
        return _glb(out, "Cryengine Converter")

    monkeypatch.setattr(models, "export_entity", export)
    monkeypatch.setattr(models, "_convert_raw", raw)
    inst = installs.Install(channel="LIVE", path=tmp_path / "game", version="1.0", change="1")
    asset = {"record": "BIG_Ship", "kind": "entity", "subcategory": "", "id": 1,
             "geometry": json.dumps(["Objects/Ships/BIG/BIG_Ship_no_colide_mesh.cgf", "Objects/Ships/BIG/BIG_Ship.cga"])}
    state["asset"] = asset
    state["load"] = lambda: models.glb_for(inst, {}, asset, "preview", lambda *_: None)
    return state


def test_a_failed_export_does_not_leave_the_ship_broken(ship, monkeypatch):
    assert b"whole ship" not in ship["load"]().read_bytes()
    ship["load"]()
    assert ship["exports"] == 1             # not tried again on every load
    ship["works"] = True
    monkeypatch.setattr(models, "_failed", {})      # later, or after a restart
    assert b"whole ship" in ship["load"]().read_bytes()
    ship["load"]()
    assert ship["exports"] == 2


def test_a_collision_mesh_is_never_shown_as_the_ship(ship):
    ship["load"]()
    assert ship["raw"] == ["Objects/Ships/BIG/BIG_Ship.cga"]


def test_nothing_is_kept_when_there_is_no_model_to_show(ship):
    ship["asset"]["geometry"] = json.dumps(["Objects/Ships/BIG/BIG_Ship_local_grid.cgf"])
    for _ in range(2):
        with pytest.raises(tools.ToolError, match="memory allocation failed"):
            ship["load"]()
    assert ship["raw"] == []


def _runs(monkeypatch, error):
    seen = []

    def run(exe, *a, **k):
        seen.append(exe)
        if exe == "new":
            raise tools.ToolError(error)
        return "ok"

    monkeypatch.setattr(tools, "find", lambda *a: "new")
    monkeypatch.setattr(tools, "older_starbreaker", lambda: "older")
    monkeypatch.setattr(tools, "_run", run)
    return seen


def test_engine_glow_error_goes_through_the_older_starbreaker(monkeypatch):
    seen = _runs(monkeypatch, 'failed (1):\nerror: unsupported Glow modifier: Object { type_name: "X" }')
    assert tools.run({}, "export_entity_rig", name="CRUS_Starlifter_C2", out="x") == "ok"
    assert seen == ["new", "older"]


def test_other_errors_do_not(monkeypatch):
    seen = _runs(monkeypatch, "entity not found")
    with pytest.raises(tools.ToolError, match="entity not found"):
        tools.run({}, "export_entity_rig", name="X", out="x")
    assert seen == ["new"]


def test_a_damaged_download_is_refused(tmp_path, monkeypatch):
    import io
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path))
    monkeypatch.setattr(tools.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the file"))
    with pytest.raises(tools.ToolError, match="damaged"):
        tools.older_starbreaker()
    assert not (tools.tools_dir() / tools.OLDER).exists()
