"""Lock-free Windows Shared Memory writer matching shared/freehands_ipc.h ABI exactly."""

from __future__ import annotations

import ctypes
import mmap
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

FH_IPC_MAGIC = 0x46485652
FH_IPC_VERSION = 1
FH_MAX_BONES = 31
FH_HAND_LEFT = 0
FH_HAND_RIGHT = 1
FH_SHM_NAME = "Local\\FreeHands_VR_SharedMem_v1"

# FhSharedState::flags
FH_FLAG_ACTIVE = 1 << 0
FH_FLAG_CALIBRATED = 1 << 1
FH_FLAG_PAUSED = 1 << 2
FH_FLAG_OCULUS_PROFILE = 1 << 3

# FhControllerState::buttons
FH_BTN_TRIGGER_CLICK = 1 << 0
FH_BTN_TRIGGER_TOUCH = 1 << 1
FH_BTN_GRIP_TOUCH = 1 << 2
FH_BTN_A_CLICK = 1 << 3
FH_BTN_A_TOUCH = 1 << 4
FH_BTN_B_CLICK = 1 << 5
FH_BTN_B_TOUCH = 1 << 6
FH_BTN_THUMBSTICK_CLICK = 1 << 7
FH_BTN_THUMBSTICK_TOUCH = 1 << 8
FH_BTN_SYSTEM_CLICK = 1 << 9
FH_BTN_SYSTEM_TOUCH = 1 << 10
FH_BTN_TRACKPAD_TOUCH = 1 << 11


class FhBoneTransform(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("pos", ctypes.c_float * 4),  # x, y, z, w=1.0
        ("rot", ctypes.c_float * 4),  # w, x, y, z
    ]


class FhHmdState(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("pos", ctypes.c_double * 3),
        ("rot", ctypes.c_double * 4),  # w, x, y, z
        ("vel", ctypes.c_float * 3),
        ("ang_vel", ctypes.c_float * 3),
        ("playspace_yaw_rad", ctypes.c_float),
        ("valid", ctypes.c_uint32),
    ]


class FhControllerState(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("pos", ctypes.c_double * 3),
        ("rot", ctypes.c_double * 4),  # w, x, y, z
        ("vel", ctypes.c_float * 3),
        ("ang_vel", ctypes.c_float * 3),
        ("trigger", ctypes.c_float),
        ("grip", ctypes.c_float),
        ("thumbstick_x", ctypes.c_float),
        ("thumbstick_y", ctypes.c_float),
        ("trackpad_x", ctypes.c_float),
        ("trackpad_y", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("buttons", ctypes.c_uint32),
        ("connected", ctypes.c_uint32),
        ("skeleton_valid", ctypes.c_uint32),
        ("bones", FhBoneTransform * FH_MAX_BONES),
    ]


class FhHapticFeedback(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("left_seq", ctypes.c_uint64),
        ("left_amplitude", ctypes.c_float),
        ("left_duration_s", ctypes.c_float),
        ("right_seq", ctypes.c_uint64),
        ("right_amplitude", ctypes.c_float),
        ("right_duration_s", ctypes.c_float),
    ]


class FhSharedState(ctypes.Structure):
    _pack_ = 8
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("seq", ctypes.c_uint64),
        ("timestamp_qpc_us", ctypes.c_int64),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("hmd", FhHmdState),
        ("controllers", FhControllerState * 2),
        ("haptics", FhHapticFeedback),
    ]


# Compile-time-equivalent ABI guard matching shared/freehands_ipc.h static_asserts
assert ctypes.sizeof(FhBoneTransform) == 32
assert ctypes.sizeof(FhHmdState) == 88
assert ctypes.sizeof(FhControllerState) == 1112
assert ctypes.sizeof(FhHapticFeedback) == 32
assert ctypes.sizeof(FhSharedState) == 2376
assert FhSharedState.seq.offset == 8
assert FhSharedState.hmd.offset == 32
assert FhSharedState.controllers.offset == 120
assert FhSharedState.haptics.offset == 2344


def qpc_now_us() -> int:
    """Return monotonic Windows QueryPerformanceCounter timestamp in microseconds."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        freq = ctypes.c_int64()
        counter = ctypes.c_int64()
        kernel32.QueryPerformanceFrequency(ctypes.byref(freq))
        kernel32.QueryPerformanceCounter(ctypes.byref(counter))
        if freq.value > 0:
            return (counter.value * 1_000_000) // freq.value
    return time.perf_counter_ns() // 1000


@dataclass(slots=True)
class HapticPulse:
    hand: int  # FH_HAND_LEFT or FH_HAND_RIGHT
    amplitude: float
    duration_s: float


class ShmWriter:
    """Lock-free Seqlock writer for FreeHands_VR_SharedMem_v1."""

    def __init__(self, shm_name: str = FH_SHM_NAME) -> None:
        self._shm_name = shm_name
        self._size = ctypes.sizeof(FhSharedState)
        self._mm: mmap.mmap | None = None
        self._state: FhSharedState | None = None
        self._seq: int = 0
        self._last_left_haptic_seq: int = 0
        self._last_right_haptic_seq: int = 0

    def open(self) -> None:
        if self._mm is not None:
            return
        self._mm = mmap.mmap(-1, self._size, tagname=self._shm_name, access=mmap.ACCESS_WRITE)
        self._state = FhSharedState.from_buffer(self._mm)
        self._state.magic = FH_IPC_MAGIC
        self._state.version = FH_IPC_VERSION
        # Preserve existing sequence if reattaching, ensuring even start
        cur_seq = int(self._state.seq)
        self._seq = cur_seq + (cur_seq & 1)
        self._state.seq = self._seq
        self._last_left_haptic_seq = int(self._state.haptics.left_seq)
        self._last_right_haptic_seq = int(self._state.haptics.right_seq)

    def close(self) -> None:
        if self._state is not None:
            self._state.flags &= ~FH_FLAG_ACTIVE
            self._state = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def write_frame(
        self,
        *,
        timestamp_qpc_us: int,
        flags: int,
        hmd_pos: Sequence[float],
        hmd_rot_wxyz: Sequence[float],
        hmd_vel: Sequence[float],
        hmd_ang_vel: Sequence[float],
        playspace_yaw_rad: float,
        hmd_valid: bool,
        controllers: Sequence[dict],
    ) -> None:
        """Atomically publish one HMD + dual-controller frame using Seqlock semantics."""
        if self._state is None:
            self.open()
        assert self._state is not None
        st = self._state

        # Begin write: odd sequence number signals in-progress update
        self._seq += 1
        st.seq = self._seq

        st.magic = FH_IPC_MAGIC
        st.version = FH_IPC_VERSION
        st.timestamp_qpc_us = int(timestamp_qpc_us)
        st.flags = int(flags)

        for i in range(3):
            st.hmd.pos[i] = float(hmd_pos[i])
            st.hmd.vel[i] = float(hmd_vel[i])
            st.hmd.ang_vel[i] = float(hmd_ang_vel[i])
        for i in range(4):
            st.hmd.rot[i] = float(hmd_rot_wxyz[i])
        st.hmd.playspace_yaw_rad = float(playspace_yaw_rad)
        st.hmd.valid = 1 if hmd_valid else 0

        for idx in range(2):
            c_in = controllers[idx]
            c_out = st.controllers[idx]
            pos = c_in["pos"]
            rot = c_in["rot_wxyz"]
            vel = c_in["vel"]
            ang_vel = c_in["ang_vel"]
            for i in range(3):
                c_out.pos[i] = float(pos[i])
                c_out.vel[i] = float(vel[i])
                c_out.ang_vel[i] = float(ang_vel[i])
            for i in range(4):
                c_out.rot[i] = float(rot[i])
            c_out.trigger = float(c_in["trigger"])
            c_out.grip = float(c_in["grip"])
            c_out.thumbstick_x = float(c_in["thumbstick_x"])
            c_out.thumbstick_y = float(c_in["thumbstick_y"])
            c_out.trackpad_x = float(c_in.get("trackpad_x", 0.0))
            c_out.trackpad_y = float(c_in.get("trackpad_y", 0.0))
            c_out.confidence = float(c_in["confidence"])
            c_out.buttons = int(c_in["buttons"])
            c_out.connected = 1 if c_in.get("connected", True) else 0

            bones = c_in.get("bones")
            if bones is not None and len(bones) == FH_MAX_BONES:
                c_out.skeleton_valid = 1
                for b_idx in range(FH_MAX_BONES):
                    b_pos, b_rot = bones[b_idx]
                    c_out.bones[b_idx].pos[0] = float(b_pos[0])
                    c_out.bones[b_idx].pos[1] = float(b_pos[1])
                    c_out.bones[b_idx].pos[2] = float(b_pos[2])
                    c_out.bones[b_idx].pos[3] = 1.0
                    c_out.bones[b_idx].rot[0] = float(b_rot[0])
                    c_out.bones[b_idx].rot[1] = float(b_rot[1])
                    c_out.bones[b_idx].rot[2] = float(b_rot[2])
                    c_out.bones[b_idx].rot[3] = float(b_rot[3])
            else:
                c_out.skeleton_valid = 0

        # Commit write: even sequence number
        self._seq += 1
        st.seq = self._seq

    def poll_haptics(self) -> list[HapticPulse]:
        """Read reverse haptic events written by the SteamVR driver."""
        if self._state is None:
            return []
        pulses: list[HapticPulse] = []
        h = self._state.haptics
        l_seq = int(h.left_seq)
        if l_seq != self._last_left_haptic_seq:
            self._last_left_haptic_seq = l_seq
            pulses.append(HapticPulse(FH_HAND_LEFT, float(h.left_amplitude), float(h.left_duration_s)))
        r_seq = int(h.right_seq)
        if r_seq != self._last_right_haptic_seq:
            self._last_right_haptic_seq = r_seq
            pulses.append(HapticPulse(FH_HAND_RIGHT, float(h.right_amplitude), float(h.right_duration_s)))
        return pulses
