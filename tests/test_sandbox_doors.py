"""The doors the Blender add-on lists, read from its source so no Blender is needed."""
import ast
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "scsandbox/blender/sc_sandbox_addon.py"
_ns = {"re": re}
for _node in ast.parse(SOURCE.read_text(encoding="utf-8")).body:
    if isinstance(_node, ast.FunctionDef) and _node.name in ("door_rows", "clip_name", "_same_end", "doors_once"):
        exec(compile(ast.Module([_node], []), str(SOURCE), "exec"), _ns)
door_rows, doors_once = _ns["door_rows"], _ns["doors_once"]


def clip(name, *fragments, label=None):
    c = {"name": name, "fragments": [{"fragment": f, "frag_tags": [t]} for f, t in fragments]}
    return {**c, "localized_name": label} if label else c


def item_door(n, name):
    return [clip(f"item_{n}__door_{end}", ("SCItemDoor", end.title()), label=f"{name} \u2014 Door {end.title()}")
            for end in ("close", "open")]


def test_every_door_of_a_kind_gets_a_row_and_the_listed_one_joins_them():
    rows = door_rows(item_door(1, "Door A") + item_door(2, "Door B"), {"item_1__door_open", "item_1__door_close"})
    assert rows == [("Door A", "item_1__door_open", "item_1__door_close"),
                    ("Door B", "item_2__door_open", "item_2__door_close")]


def test_hull_doors_without_an_action():
    folder = "animations/ships/red/"
    rows = door_rows([clip(folder + "red_cargo_door_close.caf"), clip(folder + "red_cargo_door_open.caf"),
                      clip(folder + "red_ramp_deploy.caf"), clip(folder + "red_screen_deploy.caf")], set())
    assert rows == [("Red cargo door", folder + "red_cargo_door_open.caf", folder + "red_cargo_door_close.caf"),
                    ("Red ramp", folder + "red_ramp_deploy.caf", "")]


def test_two_doors_of_one_name_can_be_told_apart():
    rows = door_rows(item_door(1, "Door A") + item_door(2, "Door A"), set())
    assert [r[0] for r in rows] == ["Door A", "Door A (2)"]


def test_what_is_listed_already_and_the_landing_gear_stay_out():
    canopy = [clip("canopy_open", ("Canopy", "Open")), clip("canopy_close", ("Canopy", "Close"))]
    gear = [clip("door_open", ("Landing_Gear", "Deploy")), clip("door_close", ("Landing_Gear", "Retract"))]
    bed = [clip("ship_med_bed_open.caf"), clip("ship_med_bed_close.caf")]
    assert door_rows(canopy + gear + bed + item_door(1, "Door A"), {"canopy_open", "canopy_close"}) == [
        ("Door A", "item_1__door_open", "item_1__door_close")]


def test_half_of_a_door_listed():
    lift = [clip("item_9__door_close", label="Lift \u2014 Door Close"),
            clip("item_9__door_open", ("SCItemDoor", "Open"), ("SCItemDoor", "Close"), label="Lift \u2014 Door Open")]
    assert door_rows(lift, {"item_9__door_close"}) == [("Lift", "item_9__door_open", "item_9__door_close")]


def test_names_fit_the_panel():
    names = ["Objects/ships/red/drak_Cutlass_Red_Bh_Door_A.cga", "Door RN RoomConnector Breachable OpenReverse Cutlass Ramp", "Door"]
    rows = door_rows([c for n, name in enumerate(names) for c in item_door(n, name)], set())
    assert [r[0] for r in rows] == ["Cutlass Ramp", "Door", "drak Cutlass Red Bh Door A"]


def test_a_door_with_a_clip_of_its_own_and_one_of_the_hull_is_there_once():
    def end(x, turn=(1, 0, 0, 0)):
        return {"position": [[0, 0, 0], [x, 0, 0]], "rotation": [[1, 0, 0, 0], list(turn)]}
    moves = {
        "item_1__door_open": {"a": end(2), "b": end(3), "helper": end(1)},
        "item_2__door_open": {"a": end(-2), "b": end(3)},
        "item_3__door_open": {"c": end(1)}, "item_4__door_open": {"c": end(1)},
        "hull/left_open.caf": {"a": end(2, (-1, 0, 0, 0)), "b": [end(3)]},
        "hull/right_open.caf": {"a": end(-2), "b": end(3)},
        "hull/hatch_open.caf": {"d": end(1)}, "hull/odd_open.caf": {"c": {}}, "hull/none_open.caf": {}}
    rows = [(name, clip, clip.replace("open", "close")) for name, clip in zip(
        ["Collar", "Collar (2)", "Lift", "Lift (2)", "Left", "Right", "Hatch", "Odd", "None"], moves)]
    once = doors_once(rows, moves.get)
    assert [r[:2] for r in once] == [
        ("Hatch", "hull/hatch_open.caf"), ("Left", "item_1__door_open"), ("Lift", "item_3__door_open"),
        ("Lift (2)", "item_4__door_open"), ("None", "hull/none_open.caf"), ("Odd", "hull/odd_open.caf"),
        ("Right", "item_2__door_open")]
