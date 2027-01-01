# Changelog

All notable changes to **Free-Hands** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2027-01-01

### Added
- **Native C++20 SteamVR / OpenVR Driver (`driver_freehands.dll`)**:
  - Virtual HMD (`IVRDisplayComponent`) and dual Valve Index Knuckles controllers with 31-bone skeletal hand input (`XR_EXT_hand_tracking`).
  - Lock-free 2376-byte `#pragma pack(push, 8)` Seqlock shared memory IPC (`Local\FreeHands_VR_SharedMem_v1`) with QPC microsecond timestamps, 90 Hz LERP/SLERP pose/skeleton interpolation, and reverse haptic feedback.
  - Safe SteamVR installer/uninstaller (`freehands-steamvr`) with automatic `steamvr.vrsettings` backup and restore.
- **Python 6DoF MoCap & DSP Engine**:
  - Low-latency threaded MJPG webcam capture supporting **Desk / Top-Down** (default) and **Frontal** camera mounts.
  - 6-Point Rigid Palm PnP + proper `SO(3)` (`det = +1`) MediaPipe Kabsch fusion for both Desk and Frontal modes.
  - Signed sagittal-plane finger flexion solver preventing false curls from lateral finger splay or flat-desk hyperextension.
  - Anti-crossing 3D hand identity tracker with automatic self-healing recovery.
  - 6-state Kalman hand filter with smooth occlusion parking and signed `so(3)` quaternion One Euro filter.
  - Schmitt-trigger conflict-free gesture engine, Desk Mouse-Look (`Right-Click`/`F7`/`Middle-Click`) + `WASD`/`Q`/`E`/`C` locomotion, and Frontal TrackIR-style non-linear head curves with face-anchored hand distance.
  - Optional Depth-Anything-V2 Small ONNX DirectML depth refiner with DXGI adapter selection.
- **Free-Hands Studio Desktop UI & Built-In 3D Sandbox**:
  - Default **Floating 3D Articulated Hands (Invisible Body)** WebGL mode with instant startup, holographic wrist cuffs, grip/pinch feedback, interactive physics cubes, finger-aligned laser pointers, and real-time planar mirror.
  - Optional VRM 0.x / 1.0 Avatar + Mirror mode with 2-bone analytical arm IK, 30-bone fingers, 52 ARKit facial expressions, and toggleable 3D kawaii Neko accessories.
  - Visual 2-step Calibration Wizard featuring side-view and top-down anatomical 5-finger hand illustrations, live webcam hand silhouettes, and Step-2 real elevation gating.
  - Floating always-on-top HUD overlay and low-latency audio click/haptic feedback.
- **Testing & CI**:
  - 23 automated Python unit & cross-process Python↔C++ shared memory integration tests, plus C++20 50k-iteration Seqlock concurrency tests.
  - GitHub Actions Windows CI workflow building the C++20 driver and running full lint, Python, and C++ test suites.

[0.1.0]: https://github.com/jwd3t/free-hands/releases/tag/v0.1.0
