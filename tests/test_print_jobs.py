"""Print exports as the app runs them: how far they are, and what the files are called."""
import threading
import time

import pytest
import trimesh

from scsandbox import config, printprep, progress, server


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    glb = tmp_path / "box.glb"
    trimesh.Scene({"hull": trimesh.creation.box([2, 1, 4])}).export(str(glb))
    app = server.App(config.load())
    monkeypatch.setattr(app, "install", lambda channel: None)
    monkeypatch.setattr(app, "con", lambda inst: None)
    monkeypatch.setattr(app, "_target", lambda inst, b: ("Test Ship", lambda variant, log: glb, False, ""))
    monkeypatch.setattr(app, "_mount_kinds", lambda inst, b: {})
    monkeypatch.setattr(server, "log_key", lambda con, b: "TEST_Ship")
    return app


def finish(app, jid):
    seen = []
    while True:
        job = app.job(jid)
        seen.append(job["percent"])
        if job["state"] != "running":
            return job, seen
        time.sleep(0.02)


PARTS = {"mode": "parts", "size_mm": 40.0}


def test_printing_again_numbers_the_file(app):
    names = []
    for opts in (PARTS, PARTS, PARTS, {**PARTS, "size_mm": 50.0}):
        job, _ = finish(app, app.job_print("LIVE", {}, opts))
        assert job["state"] == "done", job["error"]
        names.append(job["result"]["files"][0].replace("\\", "/").rsplit("/", 1)[-1])
        assert app.job(job["id"])["result"]["downloads"]
    assert names == ["Test_Ship_40mm_parts.3mf", "Test_Ship_40mm_parts (1).3mf", "Test_Ship_40mm_parts (2).3mf", "Test_Ship_50mm_parts.3mf"]


def test_pieces_in_a_folder_are_numbered_too(app):
    several = {**PARTS, "format": "stl", "stand": "peg"}     # one file per part, in a folder
    folders = {finish(app, app.job_print("LIVE", {}, several))[0]["result"]["files"][0].replace("\\", "/").rsplit("/", 2)[-2] for _ in range(2)}
    assert folders == {"Test_Ship_40mm_parts", "Test_Ship_40mm_parts (1)"}


def test_two_exports_at_once_get_two_names(app, monkeypatch):
    both, outs = threading.Barrier(2, timeout=10), []

    def prepare(glb, out, opts, log, along):
        outs.append(out.name)
        both.wait()
        return {"files": []}
    monkeypatch.setattr(printprep, "prepare", prepare)
    for jid in [app.job_print("LIVE", {}, PARTS) for _ in range(2)]:
        assert finish(app, jid)[0]["state"] == "done"
    assert sorted(outs) == ["Test_Ship_40mm_parts", "Test_Ship_40mm_parts (1)"] and not app.writing


def test_a_failed_print_leaves_no_half_file(app, monkeypatch):
    def prepare(glb, out, opts, log, along):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_name(out.name + ".3mf").write_bytes(b"half")
        raise MemoryError("out of memory")
    monkeypatch.setattr(printprep, "prepare", prepare)
    job, _ = finish(app, app.job_print("LIVE", {}, PARTS))
    assert job["state"] == "error" and not list((config.home() / "exports").glob("*.3mf"))


def test_a_print_tells_how_far_it_is(app):
    job, seen = finish(app, app.job_print("LIVE", {}, {"mode": "solid", "size_mm": 30.0, "voxel_mm": 0.4, "stand": "peg"}))
    assert job["state"] == "done", job["error"]
    assert seen == sorted(seen) and seen[-1] == 100 and any(0 < p < 100 for p in seen)
    assert "along" not in job
    other, seen = finish(app, app.submit("Other", lambda log: 1))
    assert set(seen) == {None}


def test_progress_moves_on_without_passing_the_step():
    now = [0.0]
    p = progress.Progress(clock=lambda: now[0])
    p.plan({"model": 1}, upto=0.1)
    p.step("model")
    p.step("model", 1.0)
    assert p.value == pytest.approx(0.1)
    p.plan({"load": 1, "paint": 4, "write": 1, "unused": 0})
    p.step("load")
    now[0] = 10
    p.step("paint")
    assert p.value == pytest.approx(0.25)
    now[0] = 30                                 # half of the 40 seconds it should take
    assert p.value == pytest.approx(0.55)
    now[0] = 500                                # far slower than that: still short of the end
    assert 0.8 < p.value <= 0.85
    p.step("paint", 0.5)                        # never back
    assert p.value > 0.8
    p.step("nothing we planned")
    p.step("write", 1.0)
    assert p.value == pytest.approx(1.0) and p.percent == 99
