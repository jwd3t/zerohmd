"""Central path resolver working identically from source (uv) and frozen portable ZeroHMD.exe."""

from __future__ import annotations

import sys
from pathlib import Path


def app_root() -> Path:
    """Return writable application root directory (folder containing ZeroHMD.exe or repo root)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    # engine/zerohmd/paths.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[2]


def resource_root() -> Path:
    """Return read-only bundled resource root (same as app_root in dev, or _MEIPASS fallback)."""
    root = app_root()
    if (root / "assets" / "vrchat_room").exists():
        return root
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        if (mp / "assets" / "vrchat_room").exists():
            return mp
    return root


def data_dir() -> Path:
    d = app_root() / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir() -> Path:
    d = app_root() / "models"
    if d.exists():
        return d
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass and (Path(meipass) / "models").exists():
        return Path(meipass) / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def avatars_dir() -> Path:
    d = models_dir() / "avatars"
    d.mkdir(parents=True, exist_ok=True)
    return d


def vrchat_room_dir() -> Path:
    return resource_root() / "assets" / "vrchat_room"


def driver_stage_dir() -> Path:
    """Locate staged SteamVR driver folder (portable `driver/zerohmd` or dev `driver/build/zerohmd`)."""
    root = app_root()
    portable = root / "driver" / "zerohmd"
    if (portable / "bin" / "win64" / "driver_zerohmd.dll").exists():
        return portable
    dev_build = root / "driver" / "build" / "zerohmd"
    if (dev_build / "bin" / "win64" / "driver_zerohmd.dll").exists():
        return dev_build
    return portable if getattr(sys, "frozen", False) else dev_build
