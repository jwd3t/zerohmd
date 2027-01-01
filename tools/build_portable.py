"""Build a 100% offline-from-second-zero portable Windows x64 ZeroHMD.exe distribution."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    build_root = REPO_ROOT / "build" / "portable"
    dist_root = REPO_ROOT / "dist"
    app_dir = dist_root / "ZeroHMD"

    driver_src = REPO_ROOT / "driver" / "build" / "zerohmd"
    driver_dll = driver_src / "bin" / "win64" / "driver_zerohmd.dll"
    if not driver_dll.exists():
        raise FileNotFoundError(f"Missing compiled SteamVR driver: {driver_dll}")

    hand_model = REPO_ROOT / "models" / "hand_landmarker.task"
    face_model = REPO_ROOT / "models" / "face_landmarker.task"
    pose_model = REPO_ROOT / "models" / "pose_landmarker_lite.task"
    if not hand_model.exists() or not face_model.exists() or not pose_model.exists():
        raise FileNotFoundError("Missing MediaPipe models in models/*.task")

    if build_root.exists():
        shutil.rmtree(build_root)
    if app_dir.exists():
        shutil.rmtree(app_dir)

    entry_script = REPO_ROOT / "engine" / "zerohmd" / "main.py"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "ZeroHMD",
        "--distpath",
        str(dist_root),
        "--workpath",
        str(build_root / "work"),
        "--specpath",
        str(build_root),
        "--paths",
        str(REPO_ROOT / "engine"),
        # Collect MediaPipe native C++ libraries & assets
        "--collect-all",
        "mediapipe",
        # Hidden imports loaded dynamically at runtime
        "--hidden-import",
        "pynput.keyboard._win32",
        "--hidden-import",
        "pynput.mouse._win32",
        "--hidden-import",
        "zerohmd.ui.hud_overlay",
        "--hidden-import",
        "zerohmd.ui.audio_feedback",
        "--hidden-import",
        "zerohmd.steamvr_setup",
        # Trim dev & optional heavy dependencies not needed in the base portable bundle
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "ruff",
        "--exclude-module",
        "onnxruntime",
        "--exclude-module",
        "huggingface_hub",
        "--exclude-module",
        "sympy",
        str(entry_script),
    ]
    print("Running PyInstaller:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    # Copy 100% offline assets, models, and compiled SteamVR driver directly beside ZeroHMD.exe
    shutil.copytree(REPO_ROOT / "assets" / "vrchat_room", app_dir / "assets" / "vrchat_room")
    (app_dir / "models" / "avatars").mkdir(parents=True, exist_ok=True)
    shutil.copy2(hand_model, app_dir / "models" / "hand_landmarker.task")
    shutil.copy2(face_model, app_dir / "models" / "face_landmarker.task")
    shutil.copy2(pose_model, app_dir / "models" / "pose_landmarker_lite.task")
    shutil.copytree(driver_src, app_dir / "driver" / "zerohmd")
    (app_dir / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "LICENSE", app_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "README.md", app_dir / "README.md")

    # Package clean ZIP archive
    zip_path = dist_root / "ZeroHMD-v0.1.0-win64.zip"
    if zip_path.exists():
        zip_path.unlink()
    print(f"Creating {zip_path}...", flush=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(app_dir.rglob("*")):
            if file_path.is_file():
                arcname = Path("ZeroHMD") / file_path.relative_to(app_dir)
                zf.write(file_path, arcname)

    size_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Built portable bundle successfully: {zip_path} ({size_mb:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
