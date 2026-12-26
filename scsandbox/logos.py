"""Manufacturer logos for the print name plate, from the game's own branding stencils.

Data.p4k carries a logo stencil per manufacturer under Data/Textures/Branding/<CODE>/
(e.g. aegs_logo_stencil_02_stencil.dds): the symbol on top, the wordmark below, in
the color channels a tint mask uses. The symbol alone reads at name-plate size, so
it's cut out and saved as a white-on-black mask that printprep embosses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import catalog, tools
from .installs import Install

NAMES = {
    "AEGS": "Aegis Dynamics", "ANVL": "Anvil Aerospace", "ARGO": "Argo Astronautics",
    "BANU": "Banu", "CNOU": "Consolidated Outland", "CRUS": "Crusader Industries",
    "DRAK": "Drake Interplanetary", "ESPR": "Esperia", "GAMA": "Gatac Manufacture",
    "GREY": "Grey's Market", "GRIN": "Greycat Industrial", "KRIG": "Kruger Intergalactic",
    "MISC": "MISC", "MRAI": "Mirai", "ORIG": "Origin Jumpworks", "RSI": "Roberts Space Industries",
    "TMBL": "Tumbril", "VNCL": "Vanduul", "XNAA": "Aopoa",
}
# Logos outside the Branding folder, best first, used before the ones in it: some makers
# have none there (Crusader's only has a ship's name), and RSI's smears its thin stripes.
_BRAND = "Data/Objects/buildingsets/human/brand/"
_EMBLEMS = "Data/Textures/vehicles/emblems/manufacturer/"
_ADVERTS = "Data/UI/Textures/Adverts/F_Ad_IAE2953_A/"
_UI = "Data/UI/SharedAssets/ManufacturerLogos/"
EXTRA = {
    "BANU": (_ADVERTS + "iae_2953_logo_banu_diff.dds", _UI + "Banu_256.dds"),
    "CNOU": (_BRAND + "consolodated_outland/textures/logo/cnou_logo_atlas_a_stencil.dds",),
    "CRUS": (_BRAND + "crusader/logo/crusader_logo_large_b_diff.dds",),
    "ESPR": (_ADVERTS + "iae_2953_logo_esperia_diff.dds", _UI + "Esperia_256.dds"),
    "RSI": (_BRAND + "rsi/textures/logos/rsi_logo_atlas_a_stencil.dds",),
    "TMBL": (_EMBLEMS + "TMBL_logo_stencil.dds",),
    "XNAA": (_EMBLEMS + "XANN_emblem_decal_stencil.dds",),
}


def _dir(install: Install) -> Path:
    d = catalog.build_dir(install) / "logos"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _rank(code: str, name: str) -> int | None:
    """How good a file is as the manufacturer's logo (lower is better), or None."""
    n = name.lower()
    c = code.lower()
    if not n.startswith(c + "_logo"):
        return None
    if "stencil_02" in n:
        return 0
    if "logo_stencil" in n:
        return 1
    if "logo_a" in n:
        return 2
    return 3


def available(install: Install, settings: dict) -> dict[str, list[str]]:
    """Manufacturer code -> logo pictures in Data.p4k, best first."""
    found = {code: [path] for code, path in _branding(install, settings).items()}
    for code, paths in EXTRA.items():
        found[code] = list(dict.fromkeys([*paths, *found.get(code, [])]))
    return dict(sorted(found.items()))


def _branding(install: Install, settings: dict) -> dict[str, str]:
    """Manufacturer code -> logo stencil path in the Branding folder (listed once per build)."""
    cache = _dir(install) / "catalog.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    out = tools.run(settings, "list_files", install, filter="Data/Textures/Branding/**/*.dds")
    best: dict[str, tuple[int, str]] = {}
    for line in out.splitlines():
        path = line.split("\t")[0].strip().replace("\\", "/")
        m = re.fullmatch(r"(?i)data/textures/branding/([a-z]+)/([^/]+)\.dds", path)
        if not m:
            continue  # also skips the split mip files (.dds.1, .dds.2 ...)
        code = m.group(1).upper()
        r = _rank(code, m.group(2))
        if r is not None and (code not in best or r < best[code][0]):
            best[code] = (r, path)
    found = {code: path for code, (_, path) in sorted(best.items())}
    cache.write_text(json.dumps(found, indent=1), encoding="utf-8")
    return found


def choices(install: Install, settings: dict) -> list[dict]:
    return [{"code": c, "name": NAMES.get(c, c)} for c in available(install, settings)]


def mask_for(install: Install, settings: dict, code: str) -> Path | None:
    """The manufacturer's symbol as a white-on-black PNG mask, or None if the game has no
    logo for it."""
    from PIL import Image
    code = (code or "").upper()
    for path in available(install, settings).get(code, []):
        stem = f"{code}_{Path(path).stem}"  # named by its source, so a better one replaces it
        out, raw = _dir(install) / f"{stem}.png", _dir(install) / f"{stem}_raw.png"
        if out.exists():
            return out
        try:
            tools.run(settings, "decode_dds", install, input=path.replace("/", "\\"), out=str(raw))
        except tools.ToolError:
            continue  # a game update moved or dropped this file
        cut = symbol(ink(np.asarray(Image.open(raw).convert("RGBA"))) > 96)
        if cut is not None:
            Image.fromarray((cut * 255).astype(np.uint8)).save(out)
            return out
    return None


def ink(rgba: np.ndarray) -> np.ndarray:
    """How much of the logo is at each pixel, 0..255. Stencils draw it in the color channels
    and leave alpha flat (some all zero); pictures cut it out with alpha, over any color."""
    img, alpha = rgba[..., :3].max(axis=2), rgba[..., 3]
    if alpha.min() == alpha.max():
        return img
    return np.minimum(img, alpha)  # not multiplied: edges soft in both would come out thin


def symbol(mask: np.ndarray) -> np.ndarray | None:
    """Crop a stencil to its top block (the symbol), above the wordmark when there is one.
    Blocks are separated by the widest band of empty rows."""
    rows = np.where(mask.any(axis=1))[0]
    if not len(rows):
        return None
    gaps = np.diff(rows)
    top = mask
    if len(gaps) and gaps.max() > max(4, 0.03 * mask.shape[0]):
        split = rows[int(np.argmax(gaps))]
        upper = mask[:split + 1]
        # keep the symbol only when it is the bigger part (else the logo is just a wordmark)
        if upper.sum() >= 0.35 * mask.sum():
            top = upper
    # side by side copies (a big and a small version): keep the main block
    cols = np.where(top.any(axis=0))[0]
    cuts = np.where(np.diff(cols) > max(4, 0.03 * top.shape[1]))[0]
    if len(cuts):
        edges = [cols[0], *[cols[i + 1] for i in cuts]]
        ends = [*[cols[i] for i in cuts], cols[-1]]
        weights = [top[:, a:b + 1].sum() for a, b in zip(edges, ends)]
        k = int(np.argmax(weights))
        if weights[k] >= 0.6 * sum(weights):
            keep = np.zeros_like(top)
            keep[:, edges[k]:ends[k] + 1] = top[:, edges[k]:ends[k] + 1]
            top = keep
    r = np.where(top.any(axis=1))[0]
    c = np.where(top.any(axis=0))[0]
    return top[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
