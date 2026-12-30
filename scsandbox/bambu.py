"""Bambu Studio project files: many pieces, each on its own plate, already painted.

A plain 3MF only carries shapes and colors, and Bambu Studio puts everything in it on
one plate. A project file also says which piece sits on which plate, but Bambu Studio
opens one properly only when it brings full printer, process and filament settings. So
the settings come from the profiles of the Bambu Studio installed on this PC: the
printer picked for the export, its default process, and one PLA filament per paint color.

Paint is stored per triangle in Bambu's own marking (paint_color), which refers to those
filaments, so nothing has to be matched up by hand after opening the file.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

# Usable build volume in mm (width, depth, height) of common printers. The two-nozzle
# ones list what both nozzles reach.
PRINTERS: dict[str, tuple[float, float, float]] = {
    "Bambu Lab A1 mini": (180, 180, 180),
    "Bambu Lab A1": (256, 256, 256),
    "Bambu Lab P1P": (256, 256, 256),
    "Bambu Lab P1S": (256, 256, 256),
    "Bambu Lab P2S": (256, 256, 256),
    "Bambu Lab X1 Carbon": (256, 256, 256),
    "Bambu Lab X1E": (256, 256, 256),
    "Bambu Lab H2S": (340, 320, 340),
    "Bambu Lab H2D": (300, 320, 325),
    "Bambu Lab H2C": (300, 320, 320),
    "Bambu Lab X2D": (235.5, 256, 256),
    "Bambu Lab P3C": (256, 256, 260),
    "Bambu Lab H3C": (330, 320, 325),
}
# Bambu Studio lays its plates out in a grid with a fifth of a plate between them
PLATE_GAP = 0.2
# room the prime tower needs on a plate that changes filament (mm, square, purge ribs and
# brim included)
TOWER_MM = 65.0
FALLBACK_VERSION = "02.09.02.65"
# preset bookkeeping that doesn't belong in a project's settings
_PRESET_ONLY = {"type", "name", "inherits", "include", "from", "setting_id", "instantiation", "description",
                "compatible_printers", "compatible_prints", "compatible_printers_condition",
                "compatible_prints_condition", "filament_id", "model_id", "renamed_from", "is_custom_defined",
                "version", "user_id", "base_id", "updated_time"}


def paint_code(filament: int) -> str:
    """Bambu's paint_color for a triangle painted whole in a filament (1-based)."""
    if filament <= 0:
        return ""
    return {1: "4", 2: "8"}.get(filament) or f"{filament - 3:X}C"


# --- the installed Bambu Studio's profiles ------------------------------------

def profile_dirs() -> list[Path]:
    """Folders that can hold Bambu Studio's system profiles, best first."""
    out = []
    if os.environ.get("MESHYARD_BAMBU_PROFILES"):
        out.append(Path(os.environ["MESHYARD_BAMBU_PROFILES"]))
    if os.environ.get("APPDATA"):
        out.append(Path(os.environ["APPDATA"]) / "BambuStudio" / "system" / "BBL")
    for var in ("ProgramFiles", "ProgramW6432", "LOCALAPPDATA"):
        if os.environ.get(var):
            out.append(Path(os.environ[var]) / "Bambu Studio" / "resources" / "profiles" / "BBL")
    if sys.platform == "darwin":
        out += [Path.home() / "Library/Application Support/BambuStudio/system/BBL",
                Path("/Applications/BambuStudio.app/Contents/Resources/profiles/BBL")]
    return out


class Profiles:
    """Reads presets out of a Bambu Studio profile folder, inheritance resolved."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._files = {p.stem: p for kind in ("machine", "process", "filament")
                       for p in (self.root / kind).rglob("*.json")}
        self._cache: dict[str, dict] = {}

    @classmethod
    def installed(cls) -> "Profiles | None":
        for d in profile_dirs():
            try:
                if (d / "machine").is_dir() and (d / "filament").is_dir():
                    return cls(d)
            except OSError:
                continue
        return None

    def has(self, name: str) -> bool:
        return name in self._files

    def preset(self, name: str, _seen: tuple = ()) -> dict:
        if name in self._cache:
            return self._cache[name]
        if name not in self._files or name in _seen:
            return {}
        raw = json.loads(self._files[name].read_text(encoding="utf-8-sig"))
        out = dict(self.preset(raw["inherits"], _seen + (name,))) if raw.get("inherits") else {}
        for inc in raw.get("include") or []:   # shared G-code templates
            out.update({k: v for k, v in self.preset(inc, _seen + (name,)).items() if k not in _PRESET_ONLY})
        out.update(raw)
        self._cache[name] = out
        return out

    @property
    def version(self) -> str:
        """The Bambu Studio version the profiles belong to (their first two numbers match
        its own). The rest stays 0: a file from a newer version than the one opening it
        gets a warning."""
        try:
            v = json.loads((self.root.parent / "BBL.json").read_text(encoding="utf-8-sig"))["version"]
            a, b = (v.split(".") + ["0", "0"])[:2]
            return f"{int(a):02d}.{int(b):02d}.00.00"
        except (OSError, ValueError, KeyError):
            return FALLBACK_VERSION


def project_settings(profiles: Profiles, printer: str, colors: list[str], nozzle_mm: float = 0.4) -> dict | None:
    """The full project settings for a printer with one PLA filament per color; None when
    the installed Bambu Studio has no profile for it."""
    machine_name = f"{printer} {nozzle_mm:g} nozzle"
    machine = profiles.preset(machine_name)
    if not machine.get("printable_area"):
        return None
    process_name = str(machine.get("default_print_profile") or "")
    process = profiles.preset(process_name)
    default_fil = machine.get("default_filament_profile") or []
    fil_name = (default_fil[0] if isinstance(default_fil, list) and default_fil else str(default_fil or ""))
    filament = profiles.preset(fil_name)
    if not process or not filament:
        return None
    n = max(1, len(colors))
    colors = [c.upper() for c in colors] or ["#808080"]
    out = {k: v for k, v in machine.items() if k not in _PRESET_ONLY}
    out.update({k: v for k, v in process.items() if k not in _PRESET_ONLY})
    for k, v in filament.items():     # one block of values per filament
        if k not in _PRESET_ONLY:
            out[k] = (list(v) if isinstance(v, list) else [v]) * n
    variants = len(filament.get("filament_extruder_variant") or ["Direct Drive Standard"])
    extruders = max(1, len(machine.get("nozzle_diameter") or [1]))
    fid = filament.get("filament_id") or "GFA00"
    ours = {
        # painted models change filament all the time: without a tower the colors smear
        "enable_prime_tower": "1" if n > 1 else "0",
        # wings, bellies and barrels hang in the air, and opening a project puts its settings first
        "enable_support": "1",
        # thin paint lines and the lettering on a stand need walls of any width
        "wall_generator": "arachne",
    }
    changed = ";".join(k for k, v in ours.items() if process.get(k) != v)
    out.update({
        **ours,
        "name": "project_settings", "from": "project", "version": profiles.version,
        "printer_settings_id": machine_name, "print_settings_id": process_name,
        "filament_settings_id": [fil_name] * n, "filament_ids": [fid] * n,
        "filament_colour": colors, "filament_multi_colour": colors, "filament_colour_type": ["1"] * n,
        "filament_self_index": [str(i + 1) for i in range(n) for _ in range(variants)],
        "filament_map": ["1"] * n, "filament_map_mode": "Auto For Flush",
        "print_compatible_printers": [machine_name],
        "inherits_group": [""] * (n + 2), "different_settings_to_system": [changed] + [""] * (n + 1),
        # purging between any two colors; Bambu Studio recalculates it when a color changes
        "flush_volumes_matrix": [("0" if i == j else str(_flush(colors[i], colors[j])))
                                 for _ in range(extruders) for i in range(n) for j in range(n)],
        "flush_volumes_vector": ["140"] * (2 * n), "flush_multiplier": ["1"] * extruders,
    })
    return out


def _flush(a: str, b: str) -> int:
    """Rough purge volume (mm3) from one color to another: more from dark to light."""
    def rgb(h):
        return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    x, y = rgb(a), rgb(b)
    lum = lambda c: 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]  # noqa: E731
    dist = math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)))
    return int(round(min(650, 110 + 230 * dist + 260 * max(0.0, lum(y) - lum(x)))))


# --- writing ------------------------------------------------------------------

def plate_columns(n: int) -> int:
    return max(1, math.ceil(math.sqrt(n)))


def plate_origin(i: int, n: int, bed: tuple[float, float]) -> tuple[float, float]:
    """Front left corner of plate i (0-based) of n, the way Bambu Studio lays them out."""
    cols = plate_columns(n)
    return (i % cols) * bed[0] * (1 + PLATE_GAP), -(i // cols) * bed[1] * (1 + PLATE_GAP)


def _bed(settings: dict) -> tuple[float, float, float, float]:
    """The bed's corner and size, as Bambu Studio draws it."""
    pts = np.array([[float(v) for v in p.split("x")] for p in settings["printable_area"]])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])


def _center(settings: dict) -> tuple[float, float]:
    """Middle of the area every nozzle reaches, from the bed's front left corner."""
    x0, y0, w, d = _bed(settings)
    lo, hi = np.array([x0, y0]), np.array([x0 + w, y0 + d])
    for area in settings.get("extruder_printable_area") or []:
        pts = np.array([[float(v) for v in p.split("x")] for p in str(area).split(",") if "x" in p])
        if len(pts):
            lo, hi = np.maximum(lo, pts.min(axis=0)), np.minimum(hi, pts.max(axis=0))
    c = (lo + hi) / 2
    return float(c[0] - x0), float(c[1] - y0)


def write_project(out: Path, plates: list[dict], settings: dict, title: str = "model") -> Path:
    """Write a Bambu Studio project. plates: [{"name", "items": [(name, mesh, filament per
    face or None, filament of unpainted faces, print settings of its own if any)]}]. Meshes
    are placed around the middle of their plate (x, y = 0) and stand on it (z = 0). A plate's
    "tower" is the middle of the space kept free for its prime tower, in the same coordinates."""
    out = Path(out)
    settings = dict(settings)
    x0, y0, w, d = _bed(settings)
    cx, cy = _center(settings)
    version = settings.get("version") or FALLBACK_VERSION
    half = TOWER_MM / 2 - 5
    towers = [plate.get("tower") or (0.0, d / 2 - TOWER_MM / 2) for plate in plates]
    settings["wipe_tower_x"] = [f"{x0 + cx + t[0] - half:.3f}" for t in towers]
    settings["wipe_tower_y"] = [f"{y0 + cy + t[1] - half:.3f}" for t in towers]
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US"'
            ' xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
            ' xmlns:BambuStudio="http://schemas.bambulab.com/package/2021"'
            ' xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">\n'
            ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n')
    resources, build, config, plate_xml, rels = [], [], [], [], []
    k = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for i, plate in enumerate(plates):
            ox, oy = plate_origin(i, len(plates), (w, d))
            members = []
            for name, mesh, paint, base, *own in plate["items"]:
                k += 1
                mesh_id, obj_id = 2 * k - 1, 2 * k
                path = f"3D/Objects/object_{k}.model"
                lo, hi = np.asarray(mesh.bounds, float)
                mid = (lo + hi) / 2      # Bambu keeps meshes centered on their own origin
                with z.open(path, "w", force_zip64=True) as f:
                    f.write((head + f' <resources>\n  <object id="{mesh_id}" type="model">\n   <mesh>\n').encode())
                    _write_mesh(f, np.asarray(mesh.vertices, float) - mid, np.asarray(mesh.faces), paint)
                    f.write(b"   </mesh>\n  </object>\n </resources>\n <build/>\n</model>\n")
                rels.append(f' <Relationship Target="/{path}" Id="rel-{k}"'
                            ' Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n')
                resources.append(f'  <object id="{obj_id}" type="model">\n   <components>\n    <component p:path="/{path}"'
                                 f' objectid="{mesh_id}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n   </components>\n  </object>\n')
                t = (ox + cx + mid[0], oy + cy + mid[1], mid[2])
                build.append(f'  <item objectid="{obj_id}" transform="1 0 0 0 1 0 0 0 1 {t[0]:.4f} {t[1]:.4f} {t[2]:.4f}"'
                             ' printable="1"/>\n')
                q = quoteattr(name)
                config.append(f'  <object id="{obj_id}">\n    <metadata key="name" value={q}/>\n'
                              f'    <metadata key="extruder" value="{max(1, int(base))}"/>\n'
                              + "".join(f'    <metadata key="{key}" value="{value}"/>\n' for key, value in (own[0] if own else {}).items()) +
                              f'    <part id="{mesh_id}" subtype="normal_part">\n      <metadata key="name" value={q}/>\n'
                              '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
                              '    </part>\n  </object>\n')
                members.append(f'    <model_instance>\n      <metadata key="object_id" value="{obj_id}"/>\n'
                               '      <metadata key="instance_id" value="0"/>\n'
                               f'      <metadata key="identify_id" value="{100 + k}"/>\n    </model_instance>\n')
            plate_xml.append(f'  <plate>\n    <metadata key="plater_id" value="{i + 1}"/>\n'
                             f'    <metadata key="plater_name" value={quoteattr(plate["name"])}/>\n'
                             '    <metadata key="locked" value="false"/>\n' + "".join(members) + "  </plate>\n")
        z.writestr("3D/3dmodel.model", head.replace(
            ' <metadata name="BambuStudio:3mfVersion">',
            f' <metadata name="Application">BambuStudio-{version}</metadata>\n <metadata name="BambuStudio:3mfVersion">')
            + f' <metadata name="Title">{escape(title)}</metadata>\n'
            ' <metadata name="Description">Made with Meshyard. Personal use only. Not for sharing or sale.</metadata>\n'
            ' <resources>\n' + "".join(resources) + " </resources>\n <build>\n" + "".join(build) + " </build>\n</model>\n")
        z.writestr("3D/_rels/3dmodel.model.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships'
                   ' xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n' + "".join(rels) + "</Relationships>\n")
        z.writestr("Metadata/model_settings.config", '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                   + "".join(config) + "".join(plate_xml) + "</config>\n")
        z.writestr("Metadata/project_settings.config", json.dumps(settings, indent=4, ensure_ascii=False))
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
                   ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
                   ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n</Types>\n')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships'
                   ' xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                   ' <Relationship Target="/3D/3dmodel.model" Id="rel-1"'
                   ' Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>\n')
    return out


def _write_mesh(f, v: np.ndarray, faces: np.ndarray, paint, step: int = 200_000) -> None:
    f.write(b"    <vertices>\n")
    for i in range(0, len(v), step):
        f.write("".join(f'     <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n' for x, y, z in v[i:i + step].tolist()).encode())
    f.write(b"    </vertices>\n    <triangles>\n")
    if paint is None:
        paint = np.zeros(len(faces), int)
    paint = np.asarray(paint, int)
    codes = [f' paint_color="{paint_code(c)}"' if c > 0 else "" for c in range(int(paint.max(initial=0)) + 1)]
    for i in range(0, len(faces), step):
        f.write("".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"{codes[p]}/>\n'
                        for (a, b, c), p in zip(faces[i:i + step].tolist(), paint[i:i + step].tolist())).encode())
    f.write(b"    </triangles>\n")


def safe_plate_name(name: str) -> str:
    return re.sub(r'[<>\[\]:/\\|?*"]+', " ", name).strip()[:60]
