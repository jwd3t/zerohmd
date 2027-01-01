"""CLI wrapper delegating to zerohmd.steamvr_setup."""

from __future__ import annotations

import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

from zerohmd.steamvr_setup import (  # noqa: E402
    SteamVrPaths,
    cli_main,
    discover_paths,
    find_steam_dir,
    find_steamvr_dir,
    format_status,
    install_driver,
    uninstall_driver,
)

__all__ = [
    "SteamVrPaths",
    "cli_main",
    "discover_paths",
    "find_steam_dir",
    "find_steamvr_dir",
    "format_status",
    "install_driver",
    "uninstall_driver",
]

if __name__ == "__main__":
    raise SystemExit(cli_main())
