"""Entry points for ZeroHMD SteamVR driver setup (works both from source and frozen EXE)."""

from __future__ import annotations

from zerohmd.steamvr_setup import cli_main, format_status, install_driver, uninstall_driver


def format_status_report() -> str:
    return format_status()


def install_driver_action() -> tuple[bool, str]:
    return install_driver()


def uninstall_driver_action() -> tuple[bool, str]:
    return uninstall_driver()


def main() -> int:
    return cli_main()
