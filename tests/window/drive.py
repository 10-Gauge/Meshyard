"""Clicks through the built app on Windows and saves a picture of each page.

    python tests/window/drive.py Meshyard.exe OUT
"""
import subprocess
import sys
import time
import traceback
from pathlib import Path

from PIL import ImageGrab
import win32gui
from pywinauto import Desktop, keyboard, mouse

exe, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
app = subprocess.Popen([exe])
failed = []
shots = 0


def shot(name: str) -> None:
    global shots
    shots += 1
    ImageGrab.grab().save(out / f"{shots:02d}-{name}.png")


def window():
    return Desktop(backend="uia").window(title="Meshyard", class_name="WinUIDesktopWin32WindowClass")


def find(title: str, kind: str, index: int = 0):
    w = window().child_window(title=title, control_type=kind, found_index=index)
    w.wait("visible", timeout=20)
    return w


def click(x: int, y: int) -> None:
    """For what comes after the 3D view: the search for controls doesn't get past it."""
    r = window().rectangle()
    mouse.click(coords=(r.left + x, r.top + y))


def step(name: str, wait: float = 1.5):
    def run(f):
        try:
            f()
            time.sleep(wait)
        except Exception:
            failed.append(name)
            print(f"--- {name}\n{traceback.format_exc()}", flush=True)
        shot(name)
        assert app.poll() is None, f"the app closed during {name}"
    return run


def tab(title: str):
    find(title, "ListItem").click_input()


try:
    step("start", 2)(lambda: find("Browse", "ListItem").wait("enabled", timeout=90))
    step("ship", 9)(lambda: find("Kestrel", "ListItem").click_input())
    step("paint", 6)(lambda: click(856, 896))
    step("heart")(lambda: find("Favorite", "Button").click_input())
    step("loadout")(lambda: click(1335, 106))
    step("print")(lambda: click(1400, 106))
    step("export")(lambda: click(1459, 106))
    step("gear")(lambda: find("Gear up", "Button").click_input())
    step("filters")(lambda: find("Filters", "Button").click_input())
    step("filters-closed", 0.5)(lambda: keyboard.send_keys("{ESC}"))
    step("pictures")(lambda: find("Show as pictures", "Button").click_input())
    step("favorites")(lambda: tab("Favorites"))
    step("side-by-side", 3)(lambda: find("Compare", "Button").click_input())

    def add(text):
        window().child_window(auto_id="AddShip").child_window(control_type="Edit").click_input()
        keyboard.send_keys(text, with_spaces=True)
        time.sleep(1.5)
        keyboard.send_keys("{ENTER}")
        time.sleep(2)
    step("side-by-side-more")(lambda: (add("halcyon ibis"), add("tessel osprey")))
    step("builds")(lambda: tab("Game builds"))
    step("builds-compared", 4)(lambda: find("Compare", "Button").click_input())
    step("builds-item", 3)(lambda: find("Halcyon Kestrel", "ListItem").click_input())
    step("characters", 3)(lambda: tab("Characters"))
    step("blender")(lambda: tab("Blender sandbox"))
    step("settings")(lambda: tab("Settings"))

    def search():
        keyboard.send_keys("^k")
        time.sleep(0.5)
        keyboard.send_keys("albatross")
    step("search", 2)(search)
    step("search-done", 8)(lambda: keyboard.send_keys("{DOWN}{ENTER}"))

    def small():
        win32gui.MoveWindow(window().handle, 100, 40, 1260, 760, True)
    step("small", 3)(small)
finally:
    app.kill()
print("failed:", failed or "nothing")
sys.exit(bool(failed))
