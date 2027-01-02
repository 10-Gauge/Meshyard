"""What the person using the app has picked or looked at: favorites, recently viewed, and
the pictures the 3D view takes of each model along the way.

Kept in the app's own folder by record name, so it carries over from patch to patch and
between builds.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from . import config

RECENT = 60
_PNG = b"\x89PNG\r\n\x1a\n"
_WEBP = b"RIFF"
_lock = threading.Lock()


def _file() -> Path:
    return config.home() / "library.json"


def _load() -> dict:
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    lists = {k: [str(r) for r in d.get(k) or []] if isinstance(d, dict) and isinstance(d.get(k) or [], list) else []
             for k in ("favorites", "recent")}
    return lists


def _save(d: dict) -> None:
    f = _file()
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(f)      # whole or not at all: a half-written list would lose the favorites


def favorites() -> list[str]:
    with _lock:
        return _load()["favorites"]


def recent() -> list[str]:
    with _lock:
        return _load()["recent"]


def _without(rows: list[str], record: str) -> list[str]:
    return [r for r in rows if r.lower() != record.lower()]


def set_favorite(record: str, on: bool) -> list[str]:
    with _lock:
        d = _load()
        rows = _without(d["favorites"], record)
        d["favorites"] = [record, *rows] if on else rows
        _save(d)
        return d["favorites"]


def viewed(record: str) -> None:
    with _lock:
        d = _load()
        d["recent"] = [record, *_without(d["recent"], record)][:RECENT]
        _save(d)


# ---------- pictures ----------

def _safe(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", text.lower()).strip("_") or "default"


def pictures_dir() -> Path:
    return config.home() / "pictures"


def _picture(record: str, paint: str, ending: str) -> Path:
    return pictures_dir() / _safe(record) / f"{_safe(paint)}{ending}"


def save_picture(record: str, paint: str, data: bytes) -> Path:
    """Keep the 3D view's picture of a model in one paint ("" or "default" is how it comes)."""
    ending = ".png" if data.startswith(_PNG) else ".webp" if data.startswith(_WEBP) and data[8:12] == b"WEBP" else ""
    if not ending or len(data) > 4_000_000:
        raise ValueError("not a picture the list can use")
    f = _picture(record, paint, ending)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(f)
    return f


def picture_url(record: str, paint: str = "") -> str:
    """Where to get a picture, or "" when that model hasn't been opened yet. The address
    changes with the picture, so a new one shows right away."""
    for ending in (".webp", ".png"):
        f = _picture(record, paint, ending)
        try:
            return f"/files/picture/{f.parent.name}/{f.name}?v={int(f.stat().st_mtime * 1000)}"
        except OSError:
            continue
    return ""
