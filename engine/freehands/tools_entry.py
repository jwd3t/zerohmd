"""Bridge module exposing tools/steamvr_setup.py to both CLI script and Studio UI."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_setup_module():
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "tools" / "steamvr_setup.py"
    spec = importlib.util.spec_from_file_location("freehands_steamvr_setup", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def format_status_report() -> str:
    return _load_setup_module().format_status()


def install_driver_action() -> tuple[bool, str]:
    return _load_setup_module().install_driver()


def uninstall_driver_action() -> tuple[bool, str]:
    return _load_setup_module().uninstall_driver()


def main() -> int:
    return _load_setup_module().cli_main()
