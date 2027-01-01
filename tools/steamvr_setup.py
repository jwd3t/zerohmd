"""Safe SteamVR driver installer/uninstaller with automatic steamvr.vrsettings backup."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SteamVrPaths:
    steam_dir: Path | None
    steamvr_dir: Path | None
    vrpathreg_exe: Path | None
    vrsettings_path: Path | None
    driver_stage_dir: Path
    driver_dll: Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_steam_dir() -> Path | None:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                val, _ = winreg.QueryValueEx(key, "SteamPath")
                p = Path(val)
                if p.exists():
                    return p
        except OSError:
            pass
    default = Path(r"C:\Program Files (x86)\Steam")
    return default if default.exists() else None


def find_steamvr_dir(steam_dir: Path | None) -> Path | None:
    if steam_dir is None:
        return None
    candidates = [steam_dir / "steamapps" / "common" / "SteamVR"]
    vdf = steam_dir / "steamapps" / "libraryfolders.vdf"
    if vdf.exists():
        text = vdf.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r'"path"\s+"([^"]+)"', text):
            lib_path = Path(match.group(1).replace("\\\\", "\\"))
            candidates.append(lib_path / "steamapps" / "common" / "SteamVR")
    for c in candidates:
        if c.exists() and (c / "bin" / "win64").exists():
            return c
    return None


def discover_paths() -> SteamVrPaths:
    root = repo_root()
    steam_dir = find_steam_dir()
    steamvr_dir = find_steamvr_dir(steam_dir)
    vrpathreg = (steamvr_dir / "bin" / "win64" / "vrpathreg.exe") if steamvr_dir else None
    if vrpathreg is not None and not vrpathreg.exists():
        vrpathreg = None
    vrsettings = (steam_dir / "config" / "steamvr.vrsettings") if steam_dir else None
    stage_dir = root / "driver" / "build" / "freehands"
    dll = stage_dir / "bin" / "win64" / "driver_freehands.dll"
    return SteamVrPaths(
        steam_dir=steam_dir,
        steamvr_dir=steamvr_dir,
        vrpathreg_exe=vrpathreg,
        vrsettings_path=vrsettings,
        driver_stage_dir=stage_dir,
        driver_dll=dll,
    )


def format_status() -> str:
    p = discover_paths()
    lines = [
        "=== Estado de Integración Free-Hands <-> SteamVR ===",
        f"Steam detectado:       {p.steam_dir or 'NO ENCONTRADO'}",
        f"SteamVR detectado:     {p.steamvr_dir or 'NO INSTALADO (instálalo gratis en Steam, AppID 250820)'}",
        f"vrpathreg.exe:         {p.vrpathreg_exe or 'No disponible'}",
        f"Driver C++ compilado:  {'SI -> ' + str(p.driver_dll) if p.driver_dll.exists() else 'NO (ejecuta CMake build primero)'}",
        "",
        "Guía rápida para jugar en monitor sin visor:",
        "1. Instala SteamVR en Steam (gratis) y pulsa 'Instalar Driver en SteamVR'.",
        "2. Inicia el tracking en Free-Hands Studio y calibra en 5 segundos.",
        "3. Abre SteamVR (debe mostrar HMD Virtual + 2 mandos Valve Index en verde).",
        "4. En la ventana de SteamVR: Menú -> Mostrar Vista RV (Display VR View) -> Ojo Único -> Pantalla Completa.",
        "5. Lanza cualquier juego SteamVR u OpenXR (asegúrate de tener SteamVR como runtime OpenXR activo).",
    ]
    return "\n".join(lines)


def install_driver() -> tuple[bool, str]:
    p = discover_paths()
    if not p.driver_dll.exists():
        return False, f"El driver compilado no existe en {p.driver_dll}. Compílalo primero con CMake."
    if p.steamvr_dir is None or p.vrpathreg_exe is None:
        return (
            False,
            (
                "SteamVR no está instalado en este PC. Instálalo gratis desde Steam "
                "(busca 'SteamVR', AppID 250820) y vuelve a ejecutar este instalador."
            ),
        )

    # 1. Register driver with SteamVR vrpathreg
    res = subprocess.run(
        [str(p.vrpathreg_exe), "adddriver", str(p.driver_stage_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return False, f"vrpathreg.exe falló (código {res.returncode}): {res.stderr or res.stdout}"

    # 2. Backup and safely update steamvr.vrsettings for headless virtual HMD operation
    if p.vrsettings_path is not None:
        p.vrsettings_path.parent.mkdir(parents=True, exist_ok=True)
        backup = p.vrsettings_path.with_suffix(".vrsettings.freehands.bak")
        if p.vrsettings_path.exists() and not backup.exists():
            shutil.copy2(p.vrsettings_path, backup)
        data = {}
        if p.vrsettings_path.exists():
            try:
                data = json.loads(p.vrsettings_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
        steamvr_sec = data.setdefault("steamvr", {})
        steamvr_sec["requireHmd"] = False
        steamvr_sec["activateMultipleDrivers"] = True
        driver_sec = data.setdefault("driver_freehands", {})
        driver_sec["enable"] = True
        p.vrsettings_path.write_text(json.dumps(data, indent=3), encoding="utf-8")

    return True, (
        f"Driver Free-Hands registrado correctamente en SteamVR!\n"
        f"Ruta registrada: {p.driver_stage_dir}\n"
        f"Backup de configuración: {p.vrsettings_path}.freehands.bak\n\n"
        + format_status()
    )


def uninstall_driver() -> tuple[bool, str]:
    p = discover_paths()
    msgs: list[str] = []
    if p.vrpathreg_exe is not None:
        res = subprocess.run(
            [str(p.vrpathreg_exe), "removedriver", str(p.driver_stage_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        msgs.append(f"vrpathreg removedriver -> código {res.returncode}")
    if p.vrsettings_path is not None:
        backup = p.vrsettings_path.with_suffix(".vrsettings.freehands.bak")
        if backup.exists():
            shutil.copy2(backup, p.vrsettings_path)
            msgs.append(f"Restaurado respaldo original desde {backup}")
        else:
            msgs.append("No se encontró respaldo previo de steamvr.vrsettings.")
    return True, "\n".join(msgs) + "\n\n" + format_status()


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Instalador seguro del driver SteamVR Free-Hands")
    parser.add_argument("action", choices=["status", "install", "uninstall"], default="status", nargs="?")
    args = parser.parse_args(argv)
    if args.action == "status":
        print(format_status())
        return 0
    if args.action == "install":
        ok, msg = install_driver()
        print(msg)
        return 0 if ok else 1
    ok, msg = uninstall_driver()
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(cli_main())
