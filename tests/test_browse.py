import json
import urllib.request

import pytest

from scsandbox import browse, catalog, config, installs, library, patches, server

from test_shipfacts import ROOT, _item, _row, _write


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHYARD_HOME", str(tmp_path / "home"))
    return tmp_path


def _build(home, channel, change, speed, extra=()):
    """A build with two ships and some items, as the index leaves it."""
    inst = installs.Install(channel=channel, path=home / channel, version="1.0", change=change)
    d = catalog.build_dir(inst)
    rec = d / "records"
    for ship, crew in (("aegs_gladius", 1), ("rsi_polaris", 12)):
        _write(rec, f"{ROOT}/spaceships/{ship}.json", [
            {"_Type_": "VehicleComponentParams", "crewSize": crew, "vehicleRole": f"@role_{ship}",
             "maxBoundingBoxSize": {"x": 10, "y": 20 * crew, "z": 5}},
            {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
                {"itemPortName": "blade", "entityClassName": "Blade"}]}}], ship.upper())
    _write(rec, f"{ROOT}/scitem/ships/controller/blade.json", [_item("FlightController"), {"_Type_": "IFCSParams", "scmSpeed": speed}], "Blade")
    _write(rec, f"{ROOT}/scitem/weapons/fps_weapons/rifle.json", [_item("WeaponPersonal"), {"_Type_": "Mag", "ammo": speed}], "behr_rifle")
    loc = d / "localization" / "english"
    loc.mkdir(parents=True, exist_ok=True)
    (loc / "global.ini").write_text("role_aegs_gladius=Light Fighter\nrole_rsi_polaris=Corvette\nmanufacturer_NameBEHR=Behring\n")

    def item(record, name, sub, path="", geometry='["a.cga"]'):
        return _row(record, name, "scitem", path) | {"subcategory": sub, "geometry": geometry}
    rows = [_row("AEGS_Gladius", "Aegis Gladius", path=f"{ROOT}/spaceships/aegs_gladius.json"),
            _row("AEGS_Gladius_Fleetweek", "Aegis Gladius", path=f"{ROOT}/spaceships/aegs_gladius.json"),
            _row("AEGS_Gladius_PU_AI_CRIM", "Aegis Gladius", path=f"{ROOT}/spaceships/aegs_gladius.json"),
            _row("RSI_Polaris", "RSI Polaris", path=f"{ROOT}/spaceships/rsi_polaris.json"),
            _row("MISC_Fury", "Mirai Fury"),
            item("Blade", "Flight Blade", "ships/controller", f"{ROOT}/scitem/ships/controller/blade.json"),
            item("Paint_Gladius_Red", "Gladius Red Livery", "ships/paints"),
            item("behr_rifle", "P4 Rifle", "weapons/fps_weapons", f"{ROOT}/scitem/weapons/fps_weapons/rifle.json"),
            item("behr_rifle_store01", "P4 Rifle", "weapons/fps_weapons"),
            item("invisible", "Nothing To See", "weapons/fps_weapons", geometry="[]"),
            item("GATS_Gun_S3", "Gun", "ships/weapons"), *[item(*x) for x in extra]]
    catalog.write_index(catalog.db_path(inst), rows, {})
    (d / "state.json").write_text(json.dumps({**inst.to_json(), "complete": True, "index_version": catalog.INDEX_VERSION}))
    return inst


def _shelf(inst):
    con = catalog.connect(inst)
    try:
        return browse.Shelf(inst, con)
    finally:
        con.close()


def test_the_list_has_groups_makers_and_no_copies(home):
    s = _shelf(_build(home, "LIVE", "1", 200))
    names = lambda **k: [(x["short"], x["tag"], x["maker"]) for x in s.query(**k)["items"]]  # noqa: E731
    assert names(group="ships") == [("Fury", "", "Mirai"), ("Gladius", "", "Aegis Dynamics"),
                                    ("Gladius", "Fleetweek", "Aegis Dynamics"), ("Polaris", "", "Roberts Space Industries")]
    assert names(group="hand_weapons") == [("P4 Rifle", "", "Behring")]     # not the shop's copy or the one without a model
    assert {g["id"]: g["n"] for g in s.groups()} == {"ships": 4, "ship_weapons": 1, "hand_weapons": 1}
    assert {g["id"]: g["n"] for g in s.groups(True)}["ships"] == 5
    assert not s.facts_now() and s.query(role="Corvette")["total"] == 0     # nothing known yet
    s.facts()
    assert names(role="Corvette") == names(crew="5-99") == names(size="100-") == [("Polaris", "", "Roberts Space Industries")]
    assert s.query(group="ships")["roles"] == ["Corvette", "Light Fighter"]
    assert names(sort="length", group="ships", limit=1)[0][0] == "Polaris"
    assert names(q="glad aegis", maker="Aegis Dynamics")[0][0] == "Gladius"
    assert names(records=["rsi_polaris", "gone", "behr_rifle"]) == [("Polaris", "", "Roberts Space Industries"), ("P4 Rifle", "", "Behring")]
    assert _shelf(s.install).facts() == s.facts()       # from the file this time


def test_favorites_recent_and_pictures(home):
    config.home()
    library.set_favorite("A", True)
    library.set_favorite("B", True)
    assert library.set_favorite("a", True) == ["a", "B"] == library.favorites()
    assert library.set_favorite("B", False) == ["a"]
    for r in ("x", "y", "X"):
        library.viewed(r)
    assert library.recent() == ["X", "y"]
    assert library.picture_url("AEGS_Gladius") == ""
    png = b"\x89PNG\r\n\x1a\n123"
    library.save_picture("AEGS_Gladius", "default", png)
    library.save_picture("AEGS_Gladius", "../../evil", png)
    assert library.picture_url("aegs_gladius").startswith("/files/picture/aegs_gladius/default.png?v=")
    assert {p.parent.parent for p in library.pictures_dir().rglob("*.png")} == {library.pictures_dir()}
    with pytest.raises(ValueError):
        library.save_picture("A", "", b"<html>")


def test_builds_compare_also_after_one_left_the_cache(home):
    a = _build(home, "LIVE", "1", 200, [("klwe_pistol", "Old Pistol", "weapons/fps_weapons")])
    b = _build(home, "PTU", "2", 210, [("volt_pistol", "New Pistol", "weapons/fps_weapons")])
    ids = [x["id"] for x in patches.builds()]
    assert ids == ["PTU/1.0-2", "LIVE/1.0-1"]
    r = patches.compare(patches.of(ids[1]), patches.of(ids[0]))
    assert [x["name"] for x in r["added"]] == ["New Pistol"] and [x["name"] for x in r["removed"]] == ["Old Pistol"]
    changed = {x["record"]: x["changes"] for x in r["changed"]}
    assert set(changed) == {"AEGS_Gladius", "AEGS_Gladius_Fleetweek", "RSI_Polaris", "behr_rifle"}
    assert changed["RSI_Polaris"] == [{"label": "Combat speed", "old": "200 m/s", "new": "210 m/s", "up": True}]
    assert patches.details(ids[1], ids[0], "behr_rifle") == [{"where": "Mag / ammo", "old": "200", "new": "210"}]
    import shutil
    shutil.rmtree(catalog.build_dir(a))
    assert [x["cached"] for x in patches.builds()] == [True, False]
    assert patches.compare(patches.of(ids[1]), patches.of(ids[0])) == r
    with pytest.raises(LookupError):
        patches.details(ids[1], ids[0], "behr_rifle")
    with pytest.raises(LookupError):
        patches.of("LIVE/../../x")
    assert b.channel == "PTU"


def test_the_list_over_the_api(home, monkeypatch):
    inst = _build(home, "LIVE", "1", 200)
    monkeypatch.setattr(installs, "discover", lambda roots=None: [inst])
    settings = config.load()
    httpd, app, url = server.start(settings, port=0, auto=False)

    def ask(path, body=None, raw=None):
        data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
        with urllib.request.urlopen(urllib.request.Request(url + path, data=data)) as r:
            return json.loads(r.read())
    try:
        app.shelf(inst).facts()
        ask("api/library/favorite", {"record": "RSI_Polaris"})
        ask("api/library/viewed", {"record": "AEGS_Gladius"})
        got = ask("api/picture", {"record": "RSI_Polaris", "paint": "default", "data": "data:image/png;base64,iVBORw0KGgoxMjM="})
        d = ask("api/browse?channel=LIVE&group=ships")
        assert (d["favorites"], d["recent"], d["facts_ready"]) == (1, 1, True)
        assert {x["record"]: (x["favorite"], x["picture"]) for x in d["items"]}["RSI_Polaris"] == (True, got["url"])
        assert urllib.request.urlopen(url + got["url"][1:]).read().startswith(b"\x89PNG")
        assert [x["record"] for x in ask("api/browse?list=favorites")["items"]] == ["RSI_Polaris"]
        side = ask("api/sidebyside?records=RSI_Polaris,AEGS_Gladius")["items"]
        assert [x["facts"]["crew"] for x in side] == [12, 1]
        saved = ask("api/capture?name=RSI%20Polaris&ending=png", raw=b"123")
        again = ask("api/capture?name=RSI%20Polaris&ending=png", raw=b"456")
        assert saved["path"].endswith("RSI_Polaris.png") and again["path"].endswith("RSI_Polaris (1).png")
    finally:
        httpd.shutdown()
