"""Local server for the asset browser (http://127.0.0.1:8765) and the desktop app.

Listens on localhost only. Serves the browser page, the desktop app's 3D viewer pane
(/viewer) and a JSON API. Long operations (indexing, model export, print conversion)
run as background jobs the client polls.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import (bambu, blendertools, browse, catalog, characters, config, exporters, gear, installs, library, loadout, logos,
               models, paints, patches, printlog, printprep, progress, rig, sandbox, shipfacts, split, tools)

WEB = Path(__file__).parent / "web"
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("application/javascript", ".js")


class App:
    def __init__(self, settings: dict):
        self.settings = settings
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.writing: set[Path] = set()  # names of print exports that aren't on disk yet
        self.asked = threading.local()   # .id: the app's own number for the request being answered
        self._cons: dict[tuple, object] = {}
        self._installs: tuple[float, list] = (0.0, [])
        self.index_state: dict[str, dict] = {}  # channel -> {state, error}
        self._shelves: dict[tuple, browse.Shelf] = {}

    # installs are re-scanned at most every 10 s so a patch landing while the
    # server runs is picked up without a restart
    def installs(self) -> list[installs.Install]:
        t, cached = self._installs
        if time.time() - t > 10:
            cached = installs.discover(self.settings.get("install_roots"))
            self._installs = (time.time(), cached)
        return cached

    def install(self, channel: str | None) -> installs.Install:
        channel = (channel or self.settings.get("default_channel", "LIVE")).upper()
        for i in self.installs():
            if i.channel == channel:
                return i
        raise LookupError(f"No {channel} install found")

    def con(self, inst: installs.Install):
        key = (inst.channel, inst.build_id)
        with self.lock:
            if key not in self._cons:
                self._cons[key] = catalog.connect(inst)
            return self._cons[key]

    def shelf(self, inst: installs.Install) -> browse.Shelf:
        """The Browse list of a build. The ships' facts are worked out behind it: until they
        are there, the list has no roles or sizes to filter by."""
        db = catalog.db_path(inst)
        if not db.exists():
            raise FileNotFoundError(f"{inst.channel} is not indexed yet")
        key = (inst.channel, inst.build_id, db.stat().st_mtime)
        with self.lock:
            shelf = self._shelves.get(key)
            if shelf is None:
                con = catalog.connect(inst)     # its own: the shared one may be busy elsewhere
                try:
                    shelf = browse.Shelf(inst, con)
                finally:
                    con.close()
                self._shelves = {k: v for k, v in self._shelves.items() if k[0] != inst.channel}
                self._shelves[key] = shelf
                threading.Thread(target=self._quietly, args=(self._get_ready, inst, shelf), daemon=True).start()
        return shelf

    @staticmethod
    def _get_ready(inst: installs.Install, shelf: browse.Shelf) -> None:
        shelf.facts()
        # what this build holds, for Compare builds after it has left the cache
        patches.snapshot(inst, shelf, log=lambda *_: None)

    @staticmethod
    def _quietly(fn, *args) -> None:
        try:
            fn(*args)
        except Exception:  # noqa: BLE001  extras: the app works without them
            traceback.print_exc()

    def listed(self, inst: installs.Install, q: dict) -> dict:
        """One page of the Browse list (/api/browse)."""
        shelf = self.shelf(inst)
        faves = library.favorites()
        only = {"favorites": faves, "recent": library.recent()}.get(q.get("list", ""))
        everything = q.get("everything") == "1"
        out = shelf.query(q.get("q", ""), q.get("group", ""), q.get("maker", ""), q.get("role", ""), q.get("crew", ""),
                          q.get("size", ""), records=only, everything=everything, sort=q.get("sort", ""),
                          offset=max(int(q.get("offset", 0)), 0), limit=min(int(q.get("limit", 100)), 5000))
        loved = {r.lower() for r in faves}
        for it in out["items"]:
            it["picture"] = library.picture_url(it["record"])
            it["favorite"] = it["record"].lower() in loved
        here = lambda rows: sum(1 for r in rows if r.lower() in shelf.by_record)  # noqa: E731
        return out | {"groups": shelf.groups(everything), "favorites": here(faves), "recent": here(library.recent()),
                      "facts_ready": bool(shelf.facts_now())}

    def side_by_side(self, inst: installs.Install, records: list[str]) -> list[dict]:
        shelf = self.shelf(inst)
        facts = shelf.facts()
        return [shelf.public(it) | {"facts": facts.get(it["record"]) or shipfacts.facts(inst, {"record_path": it["path"]}),
                                    "picture": library.picture_url(it["record"])}
                for r in records[:6] if (it := shelf.by_record.get(r.lower()))]

    def job_compare(self, a: str, b: str):
        along = progress.Progress()

        def fn(log):
            along.plan({"first": 1, "second": 1, "compare": 0.02})
            old = patches.of(a, log, lambda s: along.step("first", s))
            new = patches.of(b, log, lambda s: along.step("second", s))
            along.step("compare")
            return patches.compare(old, new)
        return self.submit("Compare builds", fn, along)

    def save_capture(self, name: str, ending: str, data: bytes) -> dict:
        """A picture or turntable video from the 3D view, saved with the exports."""
        if ending not in ("png", "webm", "mp4") or not data:
            raise ValueError("nothing to save")
        folder = config.home() / "exports" / "pictures"
        folder.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:80] or "model"
        with self.lock:
            f = exporters.unused(folder / stem, "", "." + ending)
            f = f.with_name(f.name + "." + ending)
            f.write_bytes(data)
        return {"path": str(f), "url": f"/files/export/pictures/{quote(f.name)}"}

    def submit(self, label: str, fn, along: progress.Progress | None = None) -> str:
        """Run fn(log) in the background. along: tells how far it is, for jobs that know."""
        jid = uuid.uuid4().hex[:12]
        asked = getattr(self.asked, "id", "")
        job = {"id": jid, "label": label, "state": "running", "log": [], "result": None,
               "error": None, "started": time.time(), "asked": asked, "along": along}
        with self.lock:
            # asked again because the answer got lost on the way: that job is running already
            for old in self.jobs.values() if asked else ():
                if old["asked"] == asked:
                    return old["id"]
            self.jobs[jid] = job
            for old in sorted(self.jobs.values(), key=lambda j: j["started"])[:-100]:
                self.jobs.pop(old["id"], None)

        def log(*parts):
            job["log"].append(" ".join(str(p) for p in parts))

        def runner():
            try:
                job["result"] = fn(log)
                job["state"] = "done"
            except Exception as e:  # report to the page instead of dying silently
                job["state"] = "error"
                job["error"] = str(e)
                log(traceback.format_exc(limit=3))
        self.pool.submit(runner)
        return jid

    def job(self, jid: str) -> dict | None:
        """A job as the page sees it. percent: how far it is, None for jobs that can't tell."""
        job = self.jobs.get(jid)
        if not job:
            return None
        out = {k: v for k, v in job.items() if k != "along"}
        along = job["along"]
        out["percent"] = None if along is None else 100 if out["state"] == "done" else along.percent
        return out

    # --- job bodies ---
    def job_update(self, channel: str, force: bool):
        inst = self.install(channel)

        def fn(log):
            self.index_state[inst.channel] = {"state": "running", "error": None}
            try:
                catalog.build(inst, self.settings, force=force, log=log)
            except Exception as e:
                self.index_state[inst.channel] = {"state": "error", "error": str(e)}
                raise
            self.index_state[inst.channel] = {"state": "done", "error": None}
            self.shelf(inst)
            return {"channel": inst.channel, "build": inst.build_id}
        return self.submit(f"Index {inst.channel} {inst.version}", fn)

    def job_model(self, channel: str, asset_id: int, variant: str, spawn: bool, gear_up: bool = False,
                  weapons: str | None = None, vtol: bool = False, flight: bool = False, paint: str = "",
                  fins: bool = False,
                  picks: dict | None = None):
        inst = self.install(channel)
        asset = catalog.get(self.con(inst), asset_id)
        if not asset:
            raise LookupError("asset not found")
        picks = loadout.check(inst, asset, picks) if variant != "animated" else {}

        def fn(log):
            if (gear_up or weapons or vtol or flight or fins or _shape_pending(inst, asset, self.settings)) and variant != "animated":
                glb = _posed(inst, self.settings, asset, variant, gear_up, weapons, log, vtol, flight, fins)
                glb = loadout.loadout_glb(inst, self.settings, asset, glb, variant, picks, log)
                glb = paints.painted_glb(inst, self.settings, asset, glb, paint, log)
                if spawn:
                    sandbox.add(asset["record"], asset["name"], glb, inst.channel, inst.build_id)
                    log("queued for the Blender sandbox")
                return {"url": f"/files/model/{inst.channel}/{inst.build_id}/{quote(glb.name)}",
                        "path": str(glb), "gear": "up" if gear_up else "down", "weapons": weapons or "",
                        "vtol": vtol, "flight": flight, "fins": fins}
            if variant == "animated":
                pkg = models.package_for(inst, self.settings, asset, log=log)
                if spawn:
                    sandbox.add(asset["record"], asset["name"], pkg, inst.channel, inst.build_id)
                    log("queued for the Blender sandbox")
                return {"url": None, "path": str(pkg)}
            glb = models.glb_for(inst, self.settings, asset, variant, log=log)
            glb = loadout.loadout_glb(inst, self.settings, asset, glb, variant, picks, log)
            glb = paints.painted_glb(inst, self.settings, asset, glb, paint, log)
            if spawn:
                sandbox.add(asset["record"], asset["name"], glb, inst.channel, inst.build_id)
                log("queued for the Blender sandbox")
            return {"url": f"/files/model/{inst.channel}/{inst.build_id}/{quote(glb.name)}",
                    "path": str(glb)}
        verb = "Spawn" if spawn else "Load"
        return self.submit(f"{verb} {asset['name']}", fn)

    def job_tools(self, force: bool = False):
        def fn(log):
            errors = []
            for t in ("starbreaker", "cgf_converter"):
                try:
                    log(tools.update_tool(t, force=force))
                except Exception as e:
                    errors.append(f"{t}: {e}")
                    log(f"{t}: update failed: {e}")
            try:
                log(tools.update_starbreaker_addon(force=force))
            except Exception as e:
                log(f"StarBreaker Blender add-on: update failed: {e}")
            if errors:
                raise tools.ToolError("; ".join(errors))
            # Builds that could not be indexed without the tools get indexed now.
            for inst in self.installs():
                if not catalog.is_current(inst) and self.index_state.get(inst.channel, {}).get("state") != "running":
                    self.job_update(inst.channel, False)
            return {"ok": True}
        return self.submit("Download tools", fn)

    def add_root(self, path: str) -> str:
        """Remember game data the user picked: the data file itself, the folder it's
        in, or the game folder holding one build folder per channel."""
        p = Path(path.strip().strip('"'))
        if p.is_file():
            p = p.parent
        if not p.is_dir():
            raise LookupError(f"{p} is not a folder")
        cands = [p, installs.root_of(p)]
        try:
            cands += [d for d in p.iterdir() if d.is_dir()]  # the folder above the game folder
        except OSError:
            pass
        for cand in cands:
            if installs._discover([cand]):
                root = str(installs.root_of(cand))
                break
        else:
            raise LookupError(f"No CryEngine game data ({installs.DATA_FILE}) found in {p}. "
                              "Pick the data file, or the game folder that holds it.")
        s = config.load()
        roots = s.setdefault("install_roots", [])
        if root not in roots:
            roots.append(root)
            config.save(s)
        self.settings["install_roots"] = s["install_roots"]
        self._installs = (0.0, [])
        for inst in self.installs():
            if not catalog.is_current(inst) and self.settings.get("auto_update", True):
                try:
                    tools.find("starbreaker", self.settings)
                except tools.ToolError:
                    continue
                self.job_update(inst.channel, False)
        return root

    def job_blender(self, action: str):
        def fn(log):
            if action == "install":
                blendertools.install_addons(self.settings, log=log)
            else:
                blendertools.install_addons(self.settings, log=log)
                blendertools.open_sandbox(self.settings)
                log("Blender is opening: press N and open the Meshyard tab")
            return {"ok": True}
        return self.submit("Blender sandbox", fn)

    def _target(self, inst, b: dict):
        """What a print/analyze/export request is about: an indexed asset ({"id": ...})
        or a figure from the character builder ({"figure": ..., "label": ...}).
        Returns (display name, glb getter(variant, log), is_figure, manufacturer code)."""
        if b.get("figure"):
            path = characters.figure_path(inst, str(b["figure"]))
            label = str(b.get("label") or "Character")[:80]
            return label, (lambda variant, log: path), True, ""
        asset = catalog.get(self.con(inst), int(b["id"]))
        if not asset:
            raise LookupError("asset not found")
        gear_up, weapons, vtol, flight = b.get("gear") == "up", _weapons(b), bool(b.get("vtol")), bool(b.get("flight"))
        fins = bool(b.get("fins"))
        if gear_up or weapons or vtol or flight or fins or _shape_pending(inst, asset, self.settings):
            shaped = lambda variant, log: _posed(inst, self.settings, asset, variant, gear_up, weapons, log, vtol, flight, fins)  # noqa: E731
        else:
            shaped = lambda variant, log: models.glb_for(inst, self.settings, asset, variant, log=log)  # noqa: E731
        paint = str(b.get("paint") or "")  # the livery picked in the viewer (painted 3MF prints, exports)
        picks = loadout.check(inst, asset, _picks(b))  # weapons swapped in the viewer

        def getter(variant, log):
            glb = loadout.loadout_glb(inst, self.settings, asset, shaped(variant, log), variant, picks, log)
            return paints.painted_glb(inst, self.settings, asset, glb, paint, log)
        # from the record: indexes made before RSI's three letters were allowed have none for it
        return asset["name"], getter, False, asset.get("manufacturer") or catalog.maker_code(asset["record"])

    def _mount_kinds(self, inst, b: dict) -> dict:
        """What the ship's records say is on each mount, so only real turrets come off as turrets."""
        asset = None if b.get("figure") else catalog.get(self.con(inst), int(b["id"]))
        return loadout.mount_kinds(inst, asset) if asset else {}

    def job_print(self, channel: str, b: dict, opts: dict):
        inst = self.install(channel)
        name, glb_for, figure, maker = self._target(inst, b)
        key = log_key(self.con(inst), b)
        variant = b.get("variant") if b.get("variant") in ("preview", "full") else "preview"
        if figure:
            opts = {**opts, "figure": True}
        logo = str(opts.pop("stand_logo", "") or "")
        if logo.lower() == "auto":
            logo = maker

        along = progress.Progress()

        def fn(log):
            along.plan({"stand": 1, "model": 2}, upto=0.1)
            along.step("stand")
            o = dict(opts)
            if logo and opts.get("stand_shape") == "rect":
                mask = logos.mask_for(inst, self.settings, logo)
                if mask:
                    o["stand_logo"] = str(mask)
                else:
                    log(f"no logo in the game files for {logos.NAMES.get(logo.upper(), logo)}: plate without a logo")
            po = printprep.PrintOptions.from_settings(self.settings, **o)
            if split.wanted(po):
                po.mount_kinds = self._mount_kinds(inst, b)
            if po.stand != "none" and po.mode == "solid":
                try:    # on the model in the viewer: another export of it can lead to another spot
                    po.stand_at = printprep.stand_spots(Path(glb_for(variant, log)), po)
                except Exception as e:  # noqa: BLE001  the print picks a spot by itself
                    log(f"couldn't place the stand on the viewer's model: {e}")
            along.step("model")
            log("exporting untextured full-detail model")
            glb = glb_for(printprep.model_variant(po), log)
            along.step("model", 1.0)
            log(f"converting ({po.mode}, " + (f"1:{po.scale:g}" if po.scale > 0 else f"{po.size_mm:g} mm") + ")")
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "model"
            base = config.home() / "exports" / f"{stem}_{printprep.file_tag(po)}_{printprep.body_tag(po)}"
            ending = "." + po.format.lower()
            with self.lock:
                out = exporters.unused(base, "", ending, taken=self.writing)
                self.writing.add(out)
            try:
                rep = printprep.prepare(glb, out, po, log=log, along=along)
            except BaseException:
                # half a file isn't an export, and doesn't use up a number
                out.with_name(out.name + ending).unlink(missing_ok=True)
                shutil.rmtree(out, ignore_errors=True)
                raise
            finally:
                self.writing.discard(out)
            try:
                printlog.add(name, key, po, rep)
            except OSError as e:
                log(f"couldn't add this export to the print log: {e}")
            rep["downloads"] = [f"/files/export/{quote(Path(f).relative_to(config.home() / 'exports').as_posix())}"
                                for f in rep["files"]]
            return rep
        return self.submit(f"Print {name}", fn, along)

    def job_analyze(self, channel: str, b: dict, opts: dict):
        inst = self.install(channel)
        name, glb_for, _, _ = self._target(inst, b)
        opts = {k: v for k, v in opts.items() if k != "stand_logo"}
        po = printprep.PrintOptions.from_settings(self.settings, **opts)

        def fn(log):
            glb = glb_for("print", log)
            log("measuring parts at print size")
            po.mount_kinds = self._mount_kinds(inst, b)
            return printprep.analyze(glb, po)
        return self.submit(f"Find thin parts: {name}", fn)

    def job_peg(self, channel: str, b: dict, opts: dict):
        """Where the stand peg will go for these print settings, on the model the viewer
        shows (same coordinates), so it can be drawn before exporting, with the stand
        itself as the export builds it (plate, lettering, logo) to show on it."""
        inst = self.install(channel)
        name, glb_for, figure, maker = self._target(inst, b)
        if figure:
            opts = {**opts, "figure": True}
        logo = str(opts.pop("stand_logo", "") or "")
        if logo.lower() == "auto":
            logo = maker
        variant = b.get("variant") if b.get("variant") in ("preview", "full") else "preview"

        def fn(log):
            o = dict(opts)
            if logo and opts.get("stand_shape") == "rect":
                mask = logos.mask_for(inst, self.settings, logo)
                if mask:
                    o["stand_logo"] = str(mask)
            po = printprep.PrintOptions.from_settings(self.settings, **o)
            if split.wanted(po):
                po.mount_kinds = self._mount_kinds(inst, b)
            r = printprep.peg_preview(Path(glb_for(variant, log)), po, log)
            if r.get("stand_glb"):
                rel = Path(r.pop("stand_glb")).relative_to(models.models_dir(inst)).as_posix()
                r["stand_url"] = f"/files/model/{inst.channel}/{inst.build_id}/{quote(rel)}"
            return r
        return self.submit(f"Peg position: {name}", fn)

    def job_measure(self, channel: str, b: dict):
        """The model's real size in meters, for turning a scale into a print size and back.
        Measures the model the viewer already has; the answer is kept beside the file."""
        inst = self.install(channel)
        name, glb_for, _, _ = self._target(inst, b)
        exclude = printprep.PrintOptions.from_settings(self.settings).exclude_nodes
        variant = b.get("variant") if b.get("variant") in ("preview", "full") else "preview"

        def fn(log):
            glb = Path(glb_for(variant, log))
            cache = glb.with_name(glb.stem + ".size.json")
            stamp = glb.stat().st_mtime
            try:
                c = json.loads(cache.read_text())
                if c.get("mtime") == stamp:
                    return c["size"]
            except (OSError, ValueError, KeyError):
                pass
            size = printprep.measure(glb, exclude)
            try:
                cache.write_text(json.dumps({"mtime": stamp, "size": size}))
            except OSError:
                pass
            return size
        return self.submit(f"Measure {name}", fn)

    def job_export_model(self, channel: str, b: dict, fmt: str, textures: bool):
        inst = self.install(channel)
        name, glb_for, _, _ = self._target(inst, b)
        if fmt not in exporters.FORMATS:
            raise ValueError(f"unknown format {fmt}")

        def fn(log):
            glb = glb_for("full" if textures else "print", log)
            exports = config.home() / "exports"
            rep = exporters.export_asset(glb, exports / "models", name, fmt, self.settings, log=log)
            rep["url"] = f"/files/export/{quote(Path(rep['download']).relative_to(exports).as_posix())}"
            return rep
        return self.submit(f"Export {name} as {fmt.upper()}", fn)

    def job_character(self, channel: str, b: dict):
        inst = self.install(channel)
        body = str(b.get("body") or "male")
        picks = {k: int(v) for k, v in (b.get("picks") or {}).items() if v}
        head = b.get("head") or None
        pose = b.get("pose") or None
        weapon = int(b["weapon"]) if b.get("weapon") and pose else None

        def fn(log):
            glb, name = characters.build(inst, self.settings, self.con(inst), body, picks, head, log=log,
                                         pose=pose, weapon=weapon)
            return {"figure": name, "path": str(glb),
                    "url": f"/files/model/{inst.channel}/{inst.build_id}/figures/{quote(glb.name)}"}
        return self.submit("Build character", fn)


def _shape_pending(inst, asset, settings) -> bool:
    """A ship that may look different with the gear down than in its export: its landed
    shape is known, or not worked out yet (and Blender is there to do it)."""
    if asset.get("category") != "spaceships":
        return False
    if gear.has_landed_shape(inst, asset) or gear.has_shape(inst, asset, "closed"):
        return True
    unknown = gear.landed_unknown(inst, asset) or not gear._shape_known(inst, asset, "closed")
    return unknown and gear.blender_available(settings)


def _picks(b: dict) -> dict:
    """Weapon swaps the page sent: {slot id: item record}."""
    lo = b.get("loadout")
    return {str(k): str(v) for k, v in lo.items() if v} if isinstance(lo, dict) else {}


def _weapons(b: dict) -> str | None:
    """Requested weapon pose: "out" (deployed), "in" (stowed) or None (as exported)."""
    w = str(b.get("weapons") or "").lower()
    return w if w in ("out", "in") else None


def _posed(inst, settings, asset, variant, gear_up, weapons, log, vtol=False, flight=False, fins=False):
    """The model with its landing gear up, weapons deployed and/or VTOL mode, with plain-language errors."""
    try:
        return gear.posed_glb(inst, settings, asset, variant, gear_up=gear_up, weapons=weapons, log=log, vtol=vtol, flight=flight,
                              fins=fins)
    except gear.NoPose as e:
        if e.kind == "gear":
            raise LookupError(f"{asset['name']} can't show its landing gear up: {e}") from e
        if e.kind == "vtol":
            raise LookupError(f"{asset['name']} has no VTOL mode ({e}).") from e
        if e.kind == "flight":
            raise LookupError(f"{asset['name']} has no flight mode flaps ({e}).") from e
        if e.kind == "fins":
            raise LookupError(f"{asset['name']} has no stabilizers that open: the game has no animation for them.") from e
        raise LookupError(f"{asset['name']} has no deployable weapons ({e}).") from e
    except tools.ToolError as e:
        if "blender" in str(e).lower() and "not found" in str(e).lower():
            raise LookupError("Landing gear up, deployed weapons, folded wings, VTOL, flight mode and open stabilizers need Blender (blender.org): they use "
                              "the StarBreaker add-on to read the model's animations.") from e
        raise


def _hex(v) -> str:
    """'#rrggbb' from a color the page sent, or "" (unset)."""
    h = re.sub(r"[^0-9A-Fa-f]", "", str(v or ""))[:6]
    return "#" + h.upper() if len(h) == 6 else ""


def _choices(v) -> dict:
    """{item id: separate | keep | remove}: what happens to each turret, gun, rack..."""
    return {str(k)[:200]: c for k, c in v.items() if c in ("separate", "keep", "remove")} if isinstance(v, dict) else {}


def _bed(v) -> float:
    return min(max(float(v), 50.0), 2000.0)


PRINT_OPTS = {"material": str, "size_mm": float, "scale": float, "mode": str, "voxel_mm": float, "format": str,
              "nozzle_mm": float, "panel_details": bool,
              "min_feature_nozzles": float, "thicken": bool, "hollow_mm": float, "tilt_deg": float, "roll_deg": float,
              "stand": str, "stand_height_mm": float, "part_overrides": dict,
              "stand_shape": str, "stand_text": lambda v: str(v)[:60], "stand_text2": lambda v: str(v)[:60],
              "stand_scale": bool, "stand_forward_mm": float, "stand_side_mm": float, "paint_colors": int, "paint_detail_mm": lambda v: min(max(float(v), 0.0), 5.0),
              "stand_posts": lambda v: 2 if int(v) >= 2 else 1, "stand_base_w_mm": float, "stand_base_d_mm": float,
              "stand_base_color": _hex, "stand_logo_color": _hex, "stand_text_color": _hex, "stand_text2_color": _hex, "stand_post_color": _hex,
              "pieces": str, "engines": bool, "item_choices": _choices, "fit_printer": bool, "print_pose": str,
              "printer": lambda v: v if v in bambu.PRINTERS else "", "bed_w_mm": _bed, "bed_d_mm": _bed, "bed_h_mm": _bed,
              "stand_logo": lambda v: re.sub(r"[^A-Za-z]", "", str(v))[:8]}  # manufacturer code or "auto"


def log_key(con, b: dict) -> str:
    """What a print is logged under: the asset's record name, or the figure's name."""
    if b.get("figure"):
        return "figure:" + str(b.get("label") or b["figure"])
    a = catalog.get(con, int(b["id"])) if b.get("id") is not None else None
    return a["record"] if a else ""


def print_opts(body: dict) -> dict:
    """The print options the page may set, type-checked."""
    out = {}
    for k, v in (body.get("options") or {}).items():
        t = PRINT_OPTS.get(k)
        if t is None or v is None or v == "":
            continue
        out[k] = t(v) if t is not dict else {str(n): {"action": str(o.get("action", "auto")),
                                                      "mm": float(o.get("mm") or 0)}
                                              for n, o in v.items() if isinstance(o, dict)}
    return out


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "meshyard"

        def log_message(self, fmt, *args):  # quiet console
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def file(self, base: Path, rel: str, download: bool = False):
            base = base.resolve()
            target = (base / unquote(rel)).resolve()
            if not target.is_relative_to(base) or not target.is_file():
                return self.json({"error": "not found"}, 404)
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            extra = {"Content-Disposition": f'attachment; filename="{target.name}"'} if download else None
            self._send(200, target.read_bytes(), ctype, extra)

        def body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            try:
                if p in ("/", "/index.html"):
                    return self.file(WEB, "index.html")
                if p == "/viewer":  # the desktop app's 3D pane
                    return self.file(WEB, "viewer.html")
                if p.startswith("/static/"):
                    return self.file(WEB, p[len("/static/"):])
                if p == "/api/character/slots":
                    inst = app.install(q.get("channel"))
                    body = q.get("body", "male")
                    return self.json({"bodies": list(characters.BODIES),
                                      "slots": [{"id": k, "label": v[0]} for k, v in characters.SLOTS.items()],
                                      "heads": characters.heads(inst, app.settings, body),
                                      "poses": [{"id": k, "label": v} for k, v in rig.POSES.items()]})
                if p == "/api/logos":  # manufacturers whose logo can go on the name plate
                    inst = app.install(q.get("channel"))
                    return self.json({"items": logos.choices(inst, app.settings)})
                if p == "/api/character/weapons":
                    inst = app.install(q.get("channel"))
                    return self.json({"items": characters.weapons(app.con(inst), q.get("q", ""))})
                if p == "/api/character/items":
                    inst = app.install(q.get("channel"))
                    return self.json({"items": characters.items(app.con(inst), q.get("slot", ""),
                                                                q.get("body", "male"), q.get("q", ""))})
                if p == "/api/installs":
                    out = []
                    for i in app.installs():
                        d = i.to_json()
                        d["indexed"] = catalog.is_current(i)
                        d["index"] = app.index_state.get(i.channel, {"state": "idle", "error": None})
                        out.append(d)
                    searched = [] if out else [str(r) for r in installs.candidate_roots(
                        app.settings.get("install_roots"), deep=False) if r.exists()]
                    tool_state = {}
                    for t in ("starbreaker", "cgf_converter", "blender"):
                        try:
                            tool_state[t] = str(tools.find(t, app.settings))
                        except tools.ToolError:
                            tool_state[t] = None
                    return self.json({"installs": out, "tools": tool_state, "searched": searched,
                                      "default_channel": app.settings.get("default_channel"),
                                      "print": app.settings["print"],
                                      "printers": [[n, *size] for n, size in bambu.PRINTERS.items()],
                                      "export_formats": [[f, exporters.LABELS[f]] for f in exporters.FORMATS]})
                if p == "/api/datafiles":  # the data file finder: every data file on this PC
                    files = installs.find_data_files(app.settings.get("install_roots"),
                                                     refresh=q.get("refresh") == "1")
                    out = []
                    for f in files:
                        inst = installs.load_install(f.parent)
                        out.append({"path": str(f), "folder": str(installs.root_of(f.parent)),
                                    "build": inst.channel if inst else "",
                                    "version": inst.version if inst else "",
                                    "size": f.stat().st_size if f.exists() else 0})
                    return self.json({"files": out})
                if p == "/api/assets":
                    inst = app.install(q.get("channel"))
                    con = app.con(inst)
                    copies = q.get("copies", "1") != "0"  # 0: without the game's mission copies of ships
                    total, rows = catalog.search(con, q.get("q", ""), q.get("category", ""), q.get("kind", ""), copies=copies,
                                                 limit=min(int(q.get("limit", 60)), 200),
                                                 offset=int(q.get("offset", 0)))
                    return self.json({"total": total, "items": rows, "categories": catalog.categories(con, copies)})
                if p == "/api/browse":
                    return self.json(app.listed(app.install(q.get("channel")), q))
                if p == "/api/sidebyside":
                    return self.json({"items": app.side_by_side(app.install(q.get("channel")), q.get("records", "").split(","))})
                if p == "/api/builds":
                    return self.json({"items": patches.builds()})
                if p == "/api/builds/details":
                    return self.json({"items": patches.details(q.get("a", ""), q.get("b", ""), q.get("record", ""))})
                if p.startswith("/files/picture/"):
                    return self.file(library.pictures_dir(), p[len("/files/picture/"):])
                m = re.fullmatch(r"/api/assets/(\d+)", p)
                if m:
                    inst = app.install(q.get("channel"))
                    a = catalog.get(app.con(inst), int(m.group(1)))
                    return self.json(a) if a else self.json({"error": "not found"}, 404)
                m = re.fullmatch(r"/api/assets/(\d+)/paints", p)
                if m:  # the liveries this ship can wear, its default first
                    inst = app.install(q.get("channel"))
                    a = catalog.get(app.con(inst), int(m.group(1)))
                    if not a:
                        return self.json({"error": "not found"}, 404)
                    items = paints.ship_paints(inst, app.settings, a, log=lambda *_: None)
                    colors = browse.swatches(inst, a) if items else {}
                    return self.json({"items": [i | {"colors": colors.get(i["id"]) or [],
                                                     "picture": library.picture_url(a["record"], i["id"])} for i in items]})
                m = re.fullmatch(r"/api/assets/(\d+)/facts", p)
                if m:  # role, crew, speed and components, from the game data
                    inst = app.install(q.get("channel"))
                    a = catalog.get(app.con(inst), int(m.group(1)))
                    if not a:
                        return self.json({"error": "not found"}, 404)
                    return self.json(shipfacts.facts(inst, a) if a.get("kind") == "entity" else {})
                m = re.fullmatch(r"/api/assets/(\d+)/loadout", p)
                if m:  # the weapon slots and what fits each
                    inst = app.install(q.get("channel"))
                    a = catalog.get(app.con(inst), int(m.group(1)))
                    if not a:
                        return self.json({"error": "not found"}, 404)
                    found = loadout.slots(inst, a) if a.get("kind") == "entity" else []
                    return self.json({"slots": [{k: v for k, v in s.items() if k != "path"} for s in found]})
                m = re.fullmatch(r"/api/jobs/(\w+)", p)
                if m:
                    job = app.job(m.group(1))
                    return self.json(job) if job else self.json({"error": "not found"}, 404)
                if p == "/api/print/log":  # past print exports (all, or one item's)
                    return self.json({"items": printlog.entries(q.get("key") or None),
                                      "path": str(printlog.path())})
                if p == "/api/sandbox/pending":
                    return self.json({"items": sandbox.pending()})
                if p == "/api/sandbox/queue":
                    return self.json({"items": sandbox.since(int(q.get("after", 0)))})
                m = re.fullmatch(r"/files/model/([\w-]+)/([\w.\-]+)/(.+)", p)
                if m:
                    return self.file(config.home() / "builds" / m.group(1) / m.group(2) / "models", m.group(3))
                if p.startswith("/files/export/"):
                    return self.file(config.home() / "exports", p[len("/files/export/"):], download=True)
                return self.json({"error": "not found"}, 404)
            except FileNotFoundError as e:
                return self.json({"error": str(e), "needs_index": True}, 409)
            except LookupError as e:
                return self.json({"error": str(e)}, 404)
            except Exception as e:
                return self.json({"error": str(e)}, 500)

        def do_POST(self):
            p = urlparse(self.path).path
            # Only accept requests from our own page (blocks drive-by POSTs from other sites).
            origin = self.headers.get("Origin")
            if origin and not re.fullmatch(r"https?://(127\.0\.0\.1|localhost)(:\d+)?", origin):
                return self.json({"error": "forbidden"}, 403)
            try:
                if p == "/api/capture":     # the picture or video itself, not JSON
                    q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                    n = int(self.headers.get("Content-Length") or 0)
                    return self.json(app.save_capture(q.get("name", ""), q.get("ending", ""), self.rfile.read(n)))
                b = self.body()
                app.asked.id = str(b.pop("asked", ""))
                if p == "/api/update":
                    return self.json({"job": app.job_update(b.get("channel"), bool(b.get("force")))})
                if p == "/api/model":
                    return self.json({"job": app.job_model(b.get("channel"), int(b["id"]),
                                                           b.get("variant", "preview"), bool(b.get("spawn")),
                                                           gear_up=b.get("gear") == "up", weapons=_weapons(b),
                                                           vtol=bool(b.get("vtol")), flight=bool(b.get("flight")),
                                                           fins=bool(b.get("fins")),
                                                           paint=str(b.get("paint") or ""), picks=_picks(b))})
                if p == "/api/library/favorite":
                    return self.json({"items": library.set_favorite(str(b["record"]), bool(b.get("on", True)))})
                if p == "/api/library/viewed":
                    library.viewed(str(b["record"]))
                    return self.json({"ok": True})
                if p == "/api/picture":     # the 3D view's small picture of the model it shows
                    paint = str(b.get("paint") or "")
                    library.save_picture(str(b["record"]), paint, base64.b64decode(str(b["data"]).partition(",")[2]))
                    return self.json({"url": library.picture_url(str(b["record"]), paint)})
                if p == "/api/builds/compare":
                    return self.json({"job": app.job_compare(str(b.get("a") or ""), str(b.get("b") or ""))})
                if p == "/api/character/build":
                    return self.json({"job": app.job_character(b.get("channel"), b)})
                if p == "/api/print":
                    return self.json({"job": app.job_print(b.get("channel"), b, print_opts(b))})
                if p == "/api/print/measure":
                    return self.json({"job": app.job_measure(b.get("channel"), b)})
                if p == "/api/print/peg":
                    return self.json({"job": app.job_peg(b.get("channel"), b, print_opts(b))})
                if p == "/api/print/analyze":
                    return self.json({"job": app.job_analyze(b.get("channel"), b, print_opts(b))})
                if p == "/api/export":
                    return self.json({"job": app.job_export_model(b.get("channel"), b,
                                                                  str(b.get("format", "glb")).lower(),
                                                                  bool(b.get("textures", True)))})
                if p == "/api/tools/update":
                    return self.json({"job": app.job_tools(bool(b.get("force")))})
                if p == "/api/roots":
                    return self.json({"root": app.add_root(str(b.get("path") or ""))})
                if p == "/api/blender":
                    return self.json({"job": app.job_blender(b.get("action") or "open")})
                if p == "/api/sandbox/loaded":
                    sandbox.mark_loaded(int(b["seq"]))
                    return self.json({"ok": True})
                if p == "/api/sandbox/clear":
                    sandbox.clear()
                    return self.json({"ok": True})
                return self.json({"error": "not found"}, 404)
            except FileNotFoundError as e:
                return self.json({"error": str(e), "needs_index": True}, 409)
            except LookupError as e:
                return self.json({"error": str(e)}, 404)
            except Exception as e:
                return self.json({"error": str(e)}, 500)

    return Handler


class Server(ThreadingHTTPServer):
    # The window asks for many things at once while a model loads. With room for only 5 to
    # wait (Python's default), some were turned away when the engine was busy.
    request_queue_size = 128


def start(settings: dict, port: int | None = None, auto: bool = True):
    """Start the server in a background thread; returns (httpd, app, url).
    Falls back to a free port when the configured one is taken."""
    host = settings["server"]["host"]
    port = settings["server"]["port"] if port is None else port
    app = App(settings)
    try:
        httpd = Server((host, port), make_handler(app))
    except OSError:
        httpd = Server((host, 0), make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    if auto:
        try:
            tools.find("starbreaker", settings)
            have_tools = True
        except tools.ToolError:
            have_tools = False
            print("StarBreaker missing: downloading the tools in the background")
            app.job_tools()  # indexes any new build once the tools are in
        for inst in app.installs():
            if catalog.is_current(inst):
                print(f"{inst.channel} {inst.version}: indexed")
            elif have_tools and settings.get("auto_update", True):
                print(f"{inst.channel} {inst.version}: new build, indexing in the background")
                app.job_update(inst.channel, False)
            elif have_tools:
                print(f"{inst.channel} {inst.version}: not indexed (click Update index)")
    return httpd, app, f"http://{host}:{httpd.server_address[1]}/"


def serve(settings: dict, open_browser: bool = True, port: int | None = None) -> None:
    httpd, app, url = start(settings, port)
    sandbox.announce(url)
    print(f"Asset browser running at {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        httpd.shutdown()
