import json

import pytest

from scsandbox import catalog, installs, shipfacts

ROOT = "libs/foundry/records/entities"


def _row(record, name, category="spaceships", path="", kind="entity"):
    return {"kind": kind, "record": record, "name": name, "category": category, "record_path": path, "geometry": "[]"}


def _write(rec, rel, components, name=""):
    p = rec / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"_RecordName_": f"EntityClassDefinition.{name or p.stem}", "_RecordValue_": {"Components": components}}))


def _item(kind, text=""):
    return {"_Type_": "SAttachableComponentParams", "AttachDef": {"Type": kind, "Size": 1, "Localization": {"Name": text}}}


@pytest.fixture
def inst(tmp_path, monkeypatch):
    monkeypatch.setattr("scsandbox.config.home", lambda: tmp_path / "home")
    return installs.Install(channel="LIVE", path=tmp_path / "game", version="1.0", change="1")


def _index(inst, rows):
    catalog.build_dir(inst).mkdir(parents=True, exist_ok=True)
    catalog.write_index(catalog.db_path(inst), rows, {})
    return catalog.connect(inst)


def test_mission_copies_are_left_out_but_no_ship_goes_missing(inst):
    con = _index(inst, [
        _row("AEGS_Gladius", "Gladius"), _row("AEGS_Gladius_PU_AI_CRIM", "Gladius"), _row("AEGS_Gladius_Unmanned_Salvage", "Gladius"),
        _row("AEGS_Gladius_BIS2950", "Gladius"),                 # an edition of its own, not a mission copy
        _row("VNCL_Blade", "Blade"), _row("VNCL_Blade_PU_AI_VAN", "Wild Blade"),   # the only one with that name
        _row("RSI_Bengal_PU_AI_UEE", "Bengal"), _row("RSI_Bengal_PU_AI_UEE_NoInterior", "Bengal"),
        _row("GRIN_PTV", "PTV", "groundvehicles"), _row("Crate_Template", "Crate", "scitem"), _row("Crate", "Crate", "scitem")])
    try:
        total, rows = catalog.search(con, copies=False)
        assert sorted(r["record"] for r in rows) == ["AEGS_Gladius", "AEGS_Gladius_BIS2950", "Crate", "Crate_Template", "GRIN_PTV",
                                                     "RSI_Bengal_PU_AI_UEE", "VNCL_Blade", "VNCL_Blade_PU_AI_VAN"]
        assert total == len(rows) == sum(c["n"] for c in catalog.categories(con, copies=False))
        assert catalog.search(con)[0] == 11 == sum(c["n"] for c in catalog.categories(con))
        assert catalog.search(con, "gladius", copies=False)[0] == 2
    finally:
        con.close()


def test_facts_come_from_the_records_and_unset_numbers_stay_out(inst):
    rec = catalog.build_dir(inst) / "records"
    flight, shield, cooler = (f"{ROOT}/scitem/ships/{n}.json" for n in ("controller_flight", "shld_one", "cool_one"))
    _write(rec, flight, [{"_Type_": "IFCSParams", "scmSpeed": 203.0, "boostSpeedForward": 425.0, "maxSpeed": -1.0,
                          "maxAngularVelocity": {"x": 32.5, "y": 95.0, "z": 27.5}}], "Controller_Flight")
    _write(rec, shield, [_item("Shield", "@item_shield"), {"_Type_": "SCItemShieldGeneratorParams", "MaxShieldHealth": 100.0}], "SHLD_One")
    _write(rec, cooler, [_item("Cooler", "@item_missing")], "COOL_ACME_Arctic")
    _write(rec, f"{ROOT}/spaceships/test_ship.json", [
        {"_Type_": "VehicleComponentParams", "crewSize": 2, "vehicleCareer": "@career", "vehicleRole": "@role"},
        {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
            {"itemPortName": "flight", "entityClassName": "Controller_Flight"},
            {"itemPortName": "shield_left", "entityClassName": "SHLD_One"}, {"itemPortName": "shield_right", "entityClassName": "SHLD_One"},
            {"itemPortName": "Shield_Right", "entityClassName": "SHLD_One"},     # the same port again
            {"itemPortName": "cooler", "entityClassReference": f"file://./../../{cooler}"}]}}], "Test_Ship")
    words = catalog.build_dir(inst) / "localization/english/global.ini"
    words.parent.mkdir(parents=True)
    words.write_text("career=Combat\nrole,P=Dropship\nitem_shield=FullStop\n")
    ship = _row("Test_Ship", "Test", path=f"{ROOT}/spaceships/test_ship.json")
    _index(inst, [ship, _row("Controller_Flight", "c", "scitem", flight), _row("SHLD_One", "s", "scitem", shield),
                  _row("COOL_ACME_Arctic", "k", "scitem", cooler)]).close()
    assert shipfacts.facts(inst, ship) == {
        "career": "Combat", "role": "Dropship", "crew": 2, "speed": {"combat": 203.0, "boost": 425.0},
        "turn": {"pitch": 32.5, "yaw": 27.5, "roll": 95.0}, "shield": 200.0,
        "parts": [{"kind": "Shields", "name": "FullStop", "size": 1, "count": 2}, {"kind": "Coolers", "name": "ACME Arctic", "size": 1, "count": 1}],
            "arms": [], "fuel": {}, "size": None}
    assert shipfacts.facts(inst, {"record_path": cooler}) == {}
