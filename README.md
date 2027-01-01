# ZeroHMD

[![CI](https://github.com/jwd3t/zerohmd/actions/workflows/ci.yml/badge.svg)](https://github.com/jwd3t/zerohmd/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jwd3t/zerohmd)](https://github.com/jwd3t/zerohmd/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6.svg)](#requirements)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg)](#quick-start)
[![C++20](https://img.shields.io/badge/SteamVR%20Driver-C%2B%2B20-00599C.svg)](#building-the-steamvr-driver-from-source)

**100% local Windows webcam 6DoF Hand & Face Motion-Capture Engine + Native C++20 SteamVR / OpenVR Driver** for playing PCVR games on a standard monitor without a physical VR headset or controllers.

---

## Overview

ZeroHMD bridges a regular USB webcam into SteamVR and OpenXR applications by emulating:

- **1 Virtual HMD** (`IVRDisplayComponent`, null-style single-eye VR View support for 2D monitors)
- **2 Valve Index Knuckles Controllers** with full **31-bone OpenVR skeletal hand tracking** (`XR_EXT_hand_tracking` compatible), analog trigger & grip, thumbstick, buttons, and reverse haptic feedback

Everything runs locally on your PC with zero cloud dependencies after initial model caching.

## Key Features

- **Two Ergonomic Camera Modes**
  - **Desk / Top-Down Mode *(Default)*:** Point your webcam down toward your desk. Control VR camera look and locomotion effortlessly with your mouse and keyboard (`Right-Click` / `F7` / `Middle-Click` for Mouse-Look, `WASD`, `Q`/`E` snap-turn, `C` crouch, `Shift` sprint), and simply bring your hands into view whenever you want 6DoF VR hand interaction.
  - **Frontal Mode (Face + Hands):** Standard monitor-mounted webcam tracking 6DoF head rotation/position (TrackIR-style `C1` smooth non-linear amplification curves), 52 ARKit facial blendshapes, and face-anchored 6DoF hand tracking.
- **Built-In 3D Test Sandbox (WebGL)**
  - **Floating 3D Articulated Hands *(Default)*:** Instant-startup, invisible-body 1st-person VR view with sleek anatomical 5-finger articulated hands, holographic wrist cuffs, grip/pinch glow feedback, interactive physics cubes, laser pointers, and a real-time planar mirror.
  - **Optional VRM Avatar + Mirror Mode:** Load any local VRM 0.x or VRM 1.0 avatar (`Load .VRM`) with 2-bone analytical arm IK, 30-bone finger articulation, 52 ARKit facial expressions, and optional 3D kawaii Neko accessories.
- **High-Precision 6DoF Computer Vision & DSP**
  - **6-Point Rigid Palm PnP + Kabsch `SO(3)` Fusion:** Combines invariant rigid palm landmarks (`OpenCV EPnP + Iterative`) with MediaPipe neural 3D `hand_world_landmarks` for stable 6DoF pose even during fist closure or edge-on views.
  - **Signed Sagittal-Plane Finger Flexion:** Computes flexion in each hand's sagittal plane so lateral finger splay and flat-desk hyperextension never cause false curl or phantom grip.
  - **Self-Healing 3D Identity Tracker:** Prevents Left/Right hand swaps during crossings while automatically recovering from transient mode-switch mismatches.
  - **Zero-Stutter Motion Smoothing:** 6-state Kalman hand filter with smooth occlusion parking + signed `so(3)` quaternion One Euro filter + 60–144 Hz WebGL / 90 Hz C++ driver LERP/SLERP interpolation.
  - **Optional Neural Depth Refinement:** Depth-Anything-V2 Small via ONNX Runtime DirectML with selectable DXGI GPU adapter (run on an integrated iGPU to keep 0 MB VRAM overhead on your discrete GPU).
- **Visual Hand-Guided Calibration Wizard**
  - Side-view and top-down anatomical 5-finger hand illustrations plus live translucent hand silhouette overlays and real-time elevation gauging.
- **Lock-Free 90 Hz Shared Memory IPC (`driver_zerohmd.dll`)**
  - `#pragma pack(push, 8)` 2376-byte Seqlock memory contract (`Local\ZeroHMD_VR_SharedMem_v1`) with QueryPerformanceCounter (QPC) microsecond timestamps and reverse haptic event ring buffer.

---

## Architecture

```mermaid
flowchart LR
    CAM["USB Webcam\n(MJPG 60 FPS)"] --> MP["MediaPipe Tasks\n(Hand + Face Landmarker)"]
    MP --> CV["6-Point Rigid Palm PnP\n+ Kabsch SO(3) Fusion\n+ Sagittal Finger Solver"]
    CV --> DSP["Identity Tracker\n+ 6-State Kalman\n+ One Euro Filter"]
    DSP --> CTRL["Desk Mouse-Look / TrackIR Curves\n+ Schmitt Gesture Engine\n+ 31-Bone OpenVR Skeleton"]
    CTRL --> UI["ZeroHMD Studio\n(PySide6 + WebGL 3D Sandbox)"]
    CTRL --> SHM["Seqlock Shared Memory\nLocal\\ZeroHMD_VR_SharedMem_v1\n(2376 bytes + Reverse Haptics)"]
    SHM --> DRV["Native C++20 Driver\ndriver_zerohmd.dll\n(90 Hz LERP/SLERP)"]
    DRV --> SVR["SteamVR / OpenXR\nPCVR Games"]
```

---

## Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **Python:** 3.12 (managed cleanly with [`uv`](https://docs.astral.sh/uv/))
- **Webcam:** Any standard USB webcam (720p 30–60 FPS recommended)
- **Optional (to compile the C++ driver from source):** Visual Studio 2022/2026 Build Tools (MSVC C++20) + CMake >= 3.24 + Git
- **Optional (for PCVR games):** SteamVR

---

## Quick Start

### Option A — Portable Windows App *(Recommended — 100% Offline from Second Zero)*

1. Download **`ZeroHMD-v0.1.0-win64.zip`** from the [Releases](https://github.com/jwd3t/zerohmd/releases) page.
2. Extract the `ZeroHMD` folder anywhere on your PC.
3. Double-click **`ZeroHMD.exe`** — no Python, no `uv`, no CMake, and **no internet connection** required! Both MediaPipe models (`hand_landmarker.task`, `face_landmarker.task`), the offline WebGL 3D sandbox, and the compiled `driver_zerohmd.dll` are already bundled inside.
4. To connect to SteamVR games, open the **`Driver SteamVR`** tab inside ZeroHMD Studio and click **`Instalar Driver en SteamVR`**.

### Option B — Run from Source (`uv`)

```powershell
git clone https://github.com/jwd3t/zerohmd.git
cd zerohmd
uv sync
uv run zerohmd
```

*(Optional — enable DirectML neural depth refinement):*

```powershell
uv sync --extra depth
```

On first launch from source, MediaPipe models are automatically fetched from the self-hosted GitHub Release mirror (with official Google MediaPipe storage fallback) and cached in `models/` for permanent offline use.

### Calibrate & Test in the 3D Sandbox

1. Select your camera placement (**`Mesa / Top-Down`** by default, or **`Frontal`**).
2. Click **`Iniciar Tracking`** (or click **`Calibrar (5s)`** directly — the visual hand-guided wizard turns the camera on automatically).
3. Follow the 5-finger hand silhouettes to calibrate your resting plane and comfortable play height.
4. Test grabbing cubes, firing laser pointers, and smooth 1st-person movement inside the built-in 3D sandbox!

---

## Installing the SteamVR Driver

You can either download the prebuilt `driver_zerohmd-win64.zip` from the [Releases](https://github.com/jwd3t/zerohmd/releases) page (extracting the `zerohmd/` folder into `driver/build/zerohmd/`) or build it from source below.

Then register it safely with SteamVR (automatically backs up your `steamvr.vrsettings`):

- **Via GUI:** Open the **`Driver SteamVR`** tab in ZeroHMD Studio and click **`Instalar Driver en SteamVR`**.
- **Via CLI:**

```powershell
uv run zerohmd-steamvr status
uv run zerohmd-steamvr install
```

To cleanly uninstall and restore your original SteamVR configuration:

```powershell
uv run zerohmd-steamvr uninstall
```

---

## Controls & Gestures

### Desk / Top-Down Mode *(Default)*

| Input | Action |
| --- | --- |
| **Hold Right-Click** / **`F7`** / **Middle-Click** | Toggle / hold smooth VR Mouse-Look |
| **`W` `A` `S` `D`** | Locomotion (walk / strafe) |
| **`Q` / `E`** | 45° Snap-Turn Left / Right |
| **`C`** | Crouch |
| **`Shift`** | Sprint |
| **`F8`** | Recenter VR view & playspace |
| **Hands over desk** | Seamless 6DoF VR hand tracking on demand |

### Hand Gestures

| Gesture | VR Controller Output |
| --- | --- |
| **Closed Fist** *(middle, ring, pinky curled)* | Analog **Grip** (grab / hold / throw objects) |
| **Thumb + Index Pinch** | Analog **Trigger** + click (laser / interact / shoot) |
| **Index Curl while Gripping** *(Shooter profile)* | Gun-trigger fire without releasing grip |
| **Thumb + Middle Pinch** | **A / X** button (debounced) |
| **Thumb + Ring Pinch** | **Aerial Virtual Joystick** *(Frontal mode)* or **B / Y** button |
| **Thumb + Pinky Hold (0.5 s)** | **System / Menu** button |

---

## Building the Portable EXE & SteamVR Driver from Source

```powershell
# 1. Build the native C++20 SteamVR driver
cmake -S driver -B driver/build -A x64
cmake --build driver/build --config Release

# 2. (Optional) Build the standalone 100%-offline portable ZeroHMD.exe zip
uv run --with pyinstaller python tools/build_portable.py
```

This produces:
- Staged SteamVR driver package: `driver/build/zerohmd/bin/win64/driver_zerohmd.dll`
- Native C++ unit & cross-process SHM test runner: `driver/build/Release/zerohmd_driver_tests.exe`
- Portable Windows bundle: `dist/ZeroHMD-v0.1.0-win64.zip` (`ZeroHMD.exe` + offline models + driver)

---

## Running Tests & Linting

```powershell
# Install dev dependencies
uv sync --extra dev

# Lint Python codebase
uv run ruff check engine/ tests/ tools/

# Run Python test suite (includes live cross-process Python <-> C++ SHM test)
uv run pytest tests/ -v

# Run native C++20 driver core & 50k Seqlock concurrency tests
.\driver\build\Release\zerohmd_driver_tests.exe
```

---

## Project Structure

```text
zerohmd/
├── assets/vrchat_room/     # Local offline Three.js + three-vrm WebGL 3D sandbox & floating hands
├── driver/                 # Native C++20 SteamVR OpenVR driver (HMD + 2x Index Knuckles)
├── engine/zerohmd/       # Python MoCap engine (capture, tracking, DSP, gestures, IPC, PySide6 UI)
├── shared/zerohmd_ipc.h  # Shared C/Python 2376-byte Seqlock binary ABI contract
├── tests/                  # Automated Python & cross-process IPC test suite
├── tools/steamvr_setup.py  # Safe SteamVR driver installer/uninstaller with config backup
├── pyproject.toml          # Python project configuration & entry points
└── run_zerohmd.bat       # Windows quick launcher
```

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and our [Conventional Commits](https://www.conventionalcommits.org/) standard.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release history.

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
