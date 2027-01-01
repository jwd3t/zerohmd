"""Conflict-free hand gesture classifier with Schmitt-trigger hysteresis & Virtual Aerial Joystick."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from freehands.config.models import GestureConfig
from freehands.ipc.shm_writer import (
    FH_BTN_A_CLICK,
    FH_BTN_A_TOUCH,
    FH_BTN_B_CLICK,
    FH_BTN_B_TOUCH,
    FH_BTN_GRIP_TOUCH,
    FH_BTN_SYSTEM_CLICK,
    FH_BTN_SYSTEM_TOUCH,
    FH_BTN_THUMBSTICK_TOUCH,
    FH_BTN_TRIGGER_CLICK,
    FH_BTN_TRIGGER_TOUCH,
)
from freehands.tracking.skeleton_solver import compute_finger_curls_and_splays, finger_curl_scalar


class SchmittTrigger:
    """Hysteresis comparator eliminating jitter-induced double clicks / phantom shots."""

    def __init__(self, press_threshold: float, release_threshold: float) -> None:
        self.press_threshold = press_threshold
        self.release_threshold = release_threshold
        self.state: bool = False

    def update(self, value: float) -> bool:
        if not self.state and value >= self.press_threshold:
            self.state = True
        elif self.state and value <= self.release_threshold:
            self.state = False
        return self.state


class DebouncedButton:
    """Requires continuous raw press for `hold_s` seconds before asserting active."""

    def __init__(self, hold_s: float = 0.08) -> None:
        self.hold_s = hold_s
        self._down_since: float | None = None
        self.state: bool = False

    def update(self, raw_active: bool, t: float) -> bool:
        if raw_active:
            if self._down_since is None:
                self._down_since = t
            if (t - self._down_since) >= self.hold_s:
                self.state = True
        else:
            self._down_since = None
            self.state = False
        return self.state


class AerialJoystick:
    """Spatial 3D virtual thumbstick anchored in mid-air while anchor gesture is held."""

    def __init__(self, radius_m: float = 0.08, deadzone: float = 0.16) -> None:
        self.radius_m = max(0.02, radius_m)
        self.deadzone = float(np.clip(deadzone, 0.0, 0.6))
        self.active: bool = False
        self.anchor_pos: np.ndarray | None = None
        self.stick_x: float = 0.0
        self.stick_y: float = 0.0

    def update(self, anchor_held: bool, hand_pos_local: np.ndarray) -> tuple[float, float]:
        if not anchor_held:
            self.active = False
            self.anchor_pos = None
            self.stick_x = 0.0
            self.stick_y = 0.0
            return 0.0, 0.0

        if not self.active or self.anchor_pos is None:
            self.active = True
            self.anchor_pos = np.asarray(hand_pos_local, dtype=np.float64).copy()
            self.stick_x = 0.0
            self.stick_y = 0.0
            return 0.0, 0.0

        delta = np.asarray(hand_pos_local, dtype=np.float64) - self.anchor_pos
        # In OpenVR local playspace: +X = right, -Z = forward
        raw_x = float(delta[0]) / self.radius_m
        raw_y = float(-delta[2]) / self.radius_m
        mag = math.hypot(raw_x, raw_y)

        if mag <= self.deadzone:
            self.stick_x, self.stick_y = 0.0, 0.0
        else:
            scaled = min(1.0, (mag - self.deadzone) / max(1e-4, 1.0 - self.deadzone))
            self.stick_x = (raw_x / mag) * scaled
            self.stick_y = (raw_y / mag) * scaled

        return self.stick_x, self.stick_y


@dataclass(slots=True)
class HandGestureOutput:
    trigger: float
    grip: float
    thumbstick_x: float
    thumbstick_y: float
    buttons_mask: int
    trigger_clicked: bool
    grip_engaged: bool
    joystick_active: bool
    joystick_anchor_pos: np.ndarray | None
    snap_turn_event: int  # -1 left, 0 none, +1 right
    finger_curls: dict[str, float]
    finger_joints_rad: dict[str, tuple[float, float, float]]
    finger_splays_rad: dict[str, float]


class HandGestureEngine:
    """Translates 21 3D landmarks + wrist position into conflict-free VR controller inputs."""

    def __init__(
        self,
        is_right: bool,
        config: GestureConfig,
        aerial_joystick_enabled: bool = True,
    ) -> None:
        self.is_right = is_right
        self.config = config
        self.aerial_joystick_enabled = aerial_joystick_enabled

        self._trigger_schmitt = SchmittTrigger(config.trigger_press, config.trigger_release)
        self._grip_schmitt = SchmittTrigger(config.grip_press, config.grip_release)
        self._pinch_mid_schmitt = SchmittTrigger(
            1.0 - config.pinch_button_press_ratio,
            1.0 - config.pinch_button_release_ratio,
        )
        self._pinch_ring_schmitt = SchmittTrigger(
            1.0 - config.pinch_button_press_ratio,
            1.0 - config.pinch_button_release_ratio,
        )
        self._pinch_pinky_schmitt = SchmittTrigger(
            1.0 - config.pinch_button_press_ratio,
            1.0 - config.pinch_button_release_ratio,
        )

        self._btn_a = DebouncedButton(config.button_debounce_s)
        self._btn_b = DebouncedButton(config.button_debounce_s)
        self._btn_menu = DebouncedButton(config.menu_hold_s)
        self._joystick = AerialJoystick(config.aerial_joystick_radius_m, config.aerial_joystick_deadzone)
        self._snap_armed: bool = True

    def reconfigure(self, config: GestureConfig, aerial_joystick_enabled: bool) -> None:
        self.config = config
        self.aerial_joystick_enabled = aerial_joystick_enabled
        self._trigger_schmitt.press_threshold = config.trigger_press
        self._trigger_schmitt.release_threshold = config.trigger_release
        self._grip_schmitt.press_threshold = config.grip_press
        self._grip_schmitt.release_threshold = config.grip_release
        self._btn_a.hold_s = config.button_debounce_s
        self._btn_b.hold_s = config.button_debounce_s
        self._btn_menu.hold_s = config.menu_hold_s
        self._joystick.radius_m = max(0.02, config.aerial_joystick_radius_m)
        self._joystick.deadzone = config.aerial_joystick_deadzone

    def update(
        self,
        landmarks_3d: np.ndarray | None,
        hand_pos_local: np.ndarray,
        t: float,
    ) -> HandGestureOutput:
        if landmarks_3d is None:
            # Release transient stick/buttons safely on occlusion while preserving smooth decay
            self._joystick.update(False, hand_pos_local)
            return HandGestureOutput(
                trigger=0.0,
                grip=0.0,
                thumbstick_x=0.0,
                thumbstick_y=0.0,
                buttons_mask=0,
                trigger_clicked=False,
                grip_engaged=False,
                joystick_active=False,
                joystick_anchor_pos=None,
                snap_turn_event=0,
                finger_curls={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
                finger_joints_rad={
                    "thumb": (0.0, 0.0, 0.0),
                    "index": (0.0, 0.0, 0.0),
                    "middle": (0.0, 0.0, 0.0),
                    "ring": (0.0, 0.0, 0.0),
                    "pinky": (0.0, 0.0, 0.0),
                },
                finger_splays_rad={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0},
            )

        curls_rad, splays_rad = compute_finger_curls_and_splays(landmarks_3d, is_right=self.is_right)
        curls = {k: finger_curl_scalar(v) for k, v in curls_rad.items()}

        # Scale-invariant palm reference distance (WRIST -> MIDDLE_MCP)
        palm_len = max(0.04, float(np.linalg.norm(landmarks_3d[9] - landmarks_3d[0])))
        thumb_tip = landmarks_3d[4]

        def _pinch_closeness(tip_idx: int) -> float:
            ratio = float(np.linalg.norm(thumb_tip - landmarks_3d[tip_idx])) / palm_len
            return float(np.clip(1.0 - ratio, 0.0, 1.0))

        # 1. Grip: average curl of middle, ring, pinky (fist)
        grip_val = float(np.clip(0.40 * curls["middle"] + 0.35 * curls["ring"] + 0.25 * curls["pinky"], 0.0, 1.0))
        grip_engaged = self._grip_schmitt.update(grip_val)

        # 2. Trigger: index-thumb pinch OR natural gun-trigger index curl when holding a grip
        index_pinch = _pinch_closeness(8)
        pinch_trigger = float(np.clip((index_pinch - 0.30) / 0.48, 0.0, 1.0))
        if self.config.gun_trigger_mode and grip_engaged:
            trigger_val = max(pinch_trigger, curls["index"])
        else:
            trigger_val = pinch_trigger
        trigger_clicked = self._trigger_schmitt.update(trigger_val)

        # 3. Conflict-free secondary gestures (suppressed during tight fist grip to prevent misfires)
        not_fist = not grip_engaged
        mid_pinch_raw = not_fist and self._pinch_mid_schmitt.update(_pinch_closeness(12))
        ring_pinch_raw = not_fist and self._pinch_ring_schmitt.update(_pinch_closeness(16))
        pinky_pinch_raw = not_fist and self._pinch_pinky_schmitt.update(_pinch_closeness(20))

        btn_a = self._btn_a.update(mid_pinch_raw, t)
        btn_menu = self._btn_menu.update(pinky_pinch_raw, t)

        # Aerial joystick uses Thumb+Ring when enabled; Thumb+Pinky quick press maps to B/Y
        if self.aerial_joystick_enabled:
            sx, sy = self._joystick.update(ring_pinch_raw, hand_pos_local)
            btn_b = self._btn_b.update(pinky_pinch_raw and not btn_menu, t)
        else:
            sx, sy = self._joystick.update(False, hand_pos_local)
            btn_b = self._btn_b.update(ring_pinch_raw, t)

        # Right-hand discrete Snap-Turn trigger with Schmitt re-arming
        snap_event = 0
        if self.is_right and self.config.right_stick_snap_turn and self._joystick.active:
            if self._snap_armed:
                if sx >= 0.65:
                    snap_event = 1
                    self._snap_armed = False
                elif sx <= -0.65:
                    snap_event = -1
                    self._snap_armed = False
            elif abs(sx) <= 0.30:
                self._snap_armed = True
        else:
            self._snap_armed = True

        # Assemble OpenVR button bitmask
        mask = 0
        if trigger_val > 0.15:
            mask |= FH_BTN_TRIGGER_TOUCH
        if trigger_clicked:
            mask |= FH_BTN_TRIGGER_CLICK
        if grip_val > 0.20:
            mask |= FH_BTN_GRIP_TOUCH
        if btn_a:
            mask |= FH_BTN_A_CLICK | FH_BTN_A_TOUCH
        if btn_b:
            mask |= FH_BTN_B_CLICK | FH_BTN_B_TOUCH
        if btn_menu:
            mask |= FH_BTN_SYSTEM_CLICK | FH_BTN_SYSTEM_TOUCH
        if self._joystick.active:
            mask |= FH_BTN_THUMBSTICK_TOUCH

        return HandGestureOutput(
            trigger=trigger_val,
            grip=grip_val,
            thumbstick_x=sx,
            thumbstick_y=sy,
            buttons_mask=mask,
            trigger_clicked=trigger_clicked,
            grip_engaged=grip_engaged,
            joystick_active=self._joystick.active,
            joystick_anchor_pos=None if self._joystick.anchor_pos is None else self._joystick.anchor_pos.copy(),
            snap_turn_event=snap_event,
            finger_curls=curls,
            finger_joints_rad=curls_rad,
            finger_splays_rad=splays_rad,
        )
