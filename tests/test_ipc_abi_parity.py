"""Binary ABI parity & REAL cross-process Python <-> C++ Windows Shared Memory IPC test."""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from pathlib import Path

from zerohmd.ipc.shm_writer import (
    ZH_BTN_A_CLICK,
    ZH_BTN_TRIGGER_CLICK,
    ZH_FLAG_ACTIVE,
    ZH_FLAG_CALIBRATED,
    ZH_HAND_RIGHT,
    ZH_IPC_MAGIC,
    ZH_IPC_VERSION,
    ShmWriter,
    ZhBoneTransform,
    ZhControllerState,
    ZhHapticFeedback,
    ZhHmdState,
    ZhSharedState,
    qpc_now_us,
)


def test_python_ctypes_abi_matches_c_header() -> None:
    assert ctypes.sizeof(ZhBoneTransform) == 32
    assert ctypes.sizeof(ZhHmdState) == 88
    assert ctypes.sizeof(ZhControllerState) == 1112
    assert ctypes.sizeof(ZhHapticFeedback) == 32
    assert ctypes.sizeof(ZhSharedState) == 2376
    assert ZhSharedState.seq.offset == 8
    assert ZhSharedState.hmd.offset == 32
    assert ZhSharedState.controllers.offset == 120
    assert ZhSharedState.haptics.offset == 2344


def test_live_cross_process_python_to_cpp_shared_memory_and_reverse_haptics() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cpp_test_exe = repo_root / "driver" / "build" / "Release" / "zerohmd_driver_tests.exe"
    assert cpp_test_exe.exists(), f"Build C++ driver first: missing {cpp_test_exe}"

    shm_name = "Local\\ZeroHMD_PyTest_CrossProcess_v1"
    bones_l = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) for _ in range(31)]
    bones_r = [((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) for _ in range(31)]
    bones_r[30] = ((0.1234, 0.05, -0.02), (1.0, 0.0, 0.0, 0.0))

    with ShmWriter(shm_name) as writer:
        writer.write_frame(
            timestamp_qpc_us=qpc_now_us(),
            flags=ZH_FLAG_ACTIVE | ZH_FLAG_CALIBRATED,
            hmd_pos=(0.05, 1.72, -0.10),
            hmd_rot_wxyz=(1.0, 0.0, 0.0, 0.0),
            hmd_vel=(0.0, 0.0, 0.0),
            hmd_ang_vel=(0.0, 0.0, 0.0),
            playspace_yaw_rad=0.25,
            hmd_valid=True,
            controllers=[
                {
                    "pos": (-0.25, 1.30, -0.35),
                    "rot_wxyz": (1.0, 0.0, 0.0, 0.0),
                    "vel": (0.0, 0.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "trigger": 0.1,
                    "grip": 0.2,
                    "thumbstick_x": 0.0,
                    "thumbstick_y": 0.0,
                    "confidence": 0.95,
                    "buttons": 0,
                    "connected": True,
                    "bones": bones_l,
                },
                {
                    "pos": (0.25, 1.30, -0.35),
                    "rot_wxyz": (1.0, 0.0, 0.0, 0.0),
                    "vel": (0.0, 0.0, 0.0),
                    "ang_vel": (0.0, 0.0, 0.0),
                    "trigger": 0.875,
                    "grip": 0.9,
                    "thumbstick_x": 0.5,
                    "thumbstick_y": -0.5,
                    "confidence": 0.99,
                    "buttons": ZH_BTN_TRIGGER_CLICK | ZH_BTN_A_CLICK,
                    "connected": True,
                    "bones": bones_r,
                },
            ],
        )

        # Spawn compiled native C++20 binary to read our live Python Shared Memory!
        proc = subprocess.run(
            [str(cpp_test_exe), "--live-shm-check", shm_name],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout.strip())
        assert data["magic"] == ZH_IPC_MAGIC
        assert data["version"] == ZH_IPC_VERSION
        assert data["flags"] == (ZH_FLAG_ACTIVE | ZH_FLAG_CALIBRATED)
        assert math.isclose(data["hmd_y"], 1.72, abs_tol=1e-5)
        assert math.isclose(data["r_trigger"], 0.875, abs_tol=1e-5)
        assert data["r_buttons"] == (ZH_BTN_TRIGGER_CLICK | ZH_BTN_A_CLICK)
        assert math.isclose(data["r_bone30_x"], 0.1234, abs_tol=1e-4)

        # Verify reverse haptic pulse written by C++ back to Python!
        pulses = writer.poll_haptics()
        assert len(pulses) == 1
        assert pulses[0].hand == ZH_HAND_RIGHT
        assert math.isclose(pulses[0].amplitude, 0.75, abs_tol=1e-4)
        assert math.isclose(pulses[0].duration_s, 0.12, abs_tol=1e-4)
