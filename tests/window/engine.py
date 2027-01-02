"""The engine over an invented game, so the window can be looked at without one.

    python tests/window/engine.py --make HOME     writes the game and its index
    python tests/window/engine.py                 runs the engine (set SC_ENGINE to a .cmd that does this)
"""
import colorsys
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = "libs/foundry/records/entities"
MAKERS = {"NRTH": "Northwind", "HLCN": "Halcyon", "BRKR": "Breaker", "TSSL": "Tessel"}
SHIPS = [("Finch", "Light Fighter", 1, 14), ("Kestrel", "Medium Fighter", 1, 19), ("Heron", "Medium Freight", 3, 38),
         ("Ibis", "Exploration", 4, 52), ("Osprey", "Gunship", 5, 44), ("Albatross", "Heavy Freight", 8, 95), ("Wren", "Starter", 1, 12)]
PAINTS = [("default", "Default"), ("ember", "Ember Livery"), ("tide", "Tide Livery"), ("moss", "Moss Livery"), ("frost", "Frost Livery"),
          ("dusk", "Dusk Livery"), ("signal", "Signal Livery"), ("slate", "Slate Livery")]


def _hex(seed: str, n: int) -> str:
    r = random.Random(f"{seed}{n}")
    c = colorsys.hls_to_rgb(r.random(), 0.25 + 0.5 * r.random(), 0.15 + 0.5 * r.random())
    return "#" + "".join(f"{int(255 * x):02x}" for x in c)


def _build(channel: str, path: Path, version: str, change: str, faster: int) -> None:
    from scsandbox import catalog, installs
    inst = installs.Install(channel=channel, path=path, version=version, change=change)
    d = catalog.build_dir(inst)
    rows, words = [], [f"manufacturer_Name{k}={v}" for k, v in MAKERS.items()]

    def put(record, name, category, rel, components, sub=""):
        p = d / "records" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"_RecordName_": f"EntityClassDefinition.{record}", "_RecordValue_": {"Components": components}}))
        rows.append({"kind": "entity", "record": record, "name": name, "category": category, "subcategory": sub,
                     "record_path": rel, "geometry": '["a.cga"]'})

    def part(kind, size=1):
        return {"_Type_": "SAttachableComponentParams", "AttachDef": {"Type": kind, "Size": size, "Localization": {"Name": ""}}}
    for n, (code, maker) in enumerate(MAKERS.items()):
        for ship, role, crew, length in SHIPS[:7 if faster else 6]:
            record = f"{code}_{ship}"
            wing = f"Flight_{record}"
            words.append(f"role_{record.lower()}={role}")
            put(wing, f"{ship} Blade", "scitem", f"{ROOT}/scitem/ships/controller/{wing.lower()}.json", [part("FlightController"), {
                "_Type_": "IFCSParams", "scmSpeed": 240 - length + 5 * n + faster, "maxSpeed": 1300 - 4 * length,
                "maxAngularVelocity": {"x": 90 - length / 2, "y": 180 - length, "z": 70 - length / 2}}], "ships/controller")
            put(record, f"{maker} {ship}", "spaceships", f"{ROOT}/spaceships/{record.lower()}.json", [
                {"_Type_": "VehicleComponentParams", "crewSize": crew, "vehicleRole": f"@role_{record.lower()}",
                 "maxBoundingBoxSize": {"x": length * 0.7, "y": length + n, "z": length * 0.25}},
                {"_Type_": "SEntityComponentDefaultLoadoutParams", "loadout": {"entries": [
                    {"itemPortName": "blade", "entityClassName": wing}]}}])
        for what, sub in (("Rifle", "weapons/fps_weapons"), ("Helmet", "characters/human/armor/helmet"), ("Cannon", "ships/weapons")):
            record = f"{code.lower()}_{what.lower()}"
            put(record, f"{maker} {what}", "scitem", f"{ROOT}/scitem/{sub}/{record}.json", [part("WeaponGun"), {"_Type_": "Mag", "ammo": 30 + faster}], sub)
    loc = d / "localization" / "english"
    loc.mkdir(parents=True, exist_ok=True)
    (loc / "global.ini").write_text("\n".join(words))
    catalog.write_index(catalog.db_path(inst), rows, {})
    (d / "state.json").write_text(json.dumps({**inst.to_json(), "complete": True, "index_version": catalog.INDEX_VERSION}))


def make(home: Path) -> None:
    os.environ["MESHYARD_HOME"] = str(home)
    from scsandbox import config
    game = home / "game"
    s = config.load()
    s["install_roots"], s["auto_update"] = [str(game)], False
    config.save(s)
    for channel, version, change, faster in (("LIVE", "1.1.0", "200", 6), ("PTU", "1.0.0", "100", 0)):
        (game / channel).mkdir(parents=True, exist_ok=True)
        (game / channel / "Data.p4k").write_bytes(b"PK")
        (game / channel / "build_manifest.id").write_text(json.dumps({"Data": {"Version": version, "RequestedP4ChangeNum": change}}))
        _build(channel, game / channel, version, change, faster)
    (home / "desktop.json").write_text(json.dumps({"personal_use_ok": "1", "blender_prompted": "1", "channel": "LIVE", "theme": "dark"}))


def _model(out: Path, ship: str, paint: str) -> None:
    import numpy as np
    import trimesh
    length = dict((s[0], s[3]) for s in SHIPS).get(ship.partition("_")[2], 3)
    scene = trimesh.Scene()

    def add(mesh, color, at):
        mesh.apply_translation(at)
        rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[*rgb, 255], metallicFactor=0.3, roughnessFactor=0.5))
        scene.add_geometry(mesh)
    a, b, c = (_hex(ship + paint, n) for n in range(3))
    up = length * 0.13
    hull = trimesh.creation.icosphere(3)
    hull.apply_scale([length * 0.11, length * 0.09, length / 2])
    add(hull, a, [0, up, 0])
    for side in (-1, 1):
        wing = trimesh.creation.box([length * 0.3, length * 0.015, length * 0.28])
        wing.apply_transform(trimesh.transformations.rotation_matrix(side * 0.35, [0, 1, 0]))
        add(wing, b, [side * length * 0.2, up, length * 0.12])
        add(trimesh.creation.cylinder(length * 0.04, length * 0.3), c, [side * length * 0.33, up, length * 0.15])
    top = trimesh.creation.icosphere(2)
    top.apply_scale([length * 0.05, length * 0.05, length * 0.1])
    add(top, "#20303c", [0, up + length * 0.07, -length * 0.25])
    out.parent.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(scene.extents).all()
    scene.export(out)


def run() -> None:
    from scsandbox import browse, catalog, engine, loadout, paints, server, tools
    found = tools.find
    tools.find = lambda t, s: Path(sys.executable) if t in ("starbreaker", "cgf_converter", "blender") else found(t, s)

    paints.ship_paints = lambda inst, s, a, *r, **k: [{"id": i, "name": n} for i, n in PAINTS] if a["category"] == "spaceships" else []
    browse.swatches = lambda inst, a: {i: [_hex(a["record"] + i, n) for n in range(3)] for i, _ in PAINTS}
    guns = [{"record": f"{c.lower()}_cannon", "name": f"{m} Cannon"} for c, m in MAKERS.items()]
    loadout.slots = lambda inst, a: [{"id": f"gun{n}", "label": f"Gun {n}", "size": 3, "kind": "gun", "path": "", "default": guns[0],
                                      "options": guns[1:]} for n in (1, 2)] if a["category"] == "spaceships" else []

    def job_model(self, channel, asset_id, variant, spawn, paint="", **k):
        inst = self.install(channel)
        a = catalog.get(self.con(inst), asset_id)

        def fn(log):
            paint_ = paint or "default"
            f = catalog.build_dir(inst) / "models" / f"{a['record']}.{hashlib.md5(paint_.encode()).hexdigest()[:6]}.glb"
            _model(f, a["record"], paint_)
            time.sleep(0.3)
            return {"path": str(f), "url": f"/files/model/{inst.channel}/{inst.build_id}/{f.name}"}
        return self.submit("Load model", fn)
    server.App.job_model = job_model
    engine.main()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--make"]:
        make(Path(sys.argv[2]).resolve())
    else:
        run()
