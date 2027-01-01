"""Configuration data models with JSON persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CameraConfig:
    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 60
    hfov_deg: float = 70.0
    mount_mode: str = "desk_topdown"  # "desk_topdown" (default) | "frontal"
    mirror_horizontal: bool = True    # Used in frontal selfie mode
    desk_rotate_180: bool = True      # Rotates monitor-mounted top-down feed so forward=up, right=right
    swap_handedness: bool = False
    camera_pitch_deg: float = -12.0   # Frontal mount tilt
    desk_pitch_deg: float = -75.0     # Top-down mount tilt looking down at desk
    camera_height_m: float = 1.45
    auto_exposure: bool = True
    exposure: float = -5.0

    @property
    def active_pitch_deg(self) -> float:
        return self.desk_pitch_deg if self.mount_mode == "desk_topdown" else self.camera_pitch_deg


@dataclass
class CalibrationConfig:
    calibrated: bool = False
    palm_width_m: float = 0.085
    palm_length_m: float = 0.095
    arm_length_m: float = 0.68
    vr_eye_height_m: float = 1.65
    # Neutral resting coordinates in camera-aligned world meters (+X right, +Y up, +Z toward user)
    head_neutral_pos: tuple[float, float, float] = (0.0, 0.0, 0.72)
    head_neutral_rot_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    # Neutral resting hand vectors RELATIVE to live face position (frontal mode: hand_world - head_world)
    left_neutral_pos: tuple[float, float, float] = (-0.22, -0.22, -0.20)
    right_neutral_pos: tuple[float, float, float] = (0.22, -0.22, -0.20)
    # Desk/Top-Down mode calibrated anchors (world-frame positions over the desk)
    desk_calibrated: bool = False
    desk_left_neutral_pos: tuple[float, float, float] = (-0.18, -0.58, 0.08)
    desk_right_neutral_pos: tuple[float, float, float] = (0.18, -0.58, 0.08)
    desk_lift_span_m: float = 0.22
    # Ergonomic VR hand anchor relative to live VR head position
    vr_hand_neutral_offset: tuple[float, float, float] = (0.24, -0.32, -0.34)
    workspace_scale: tuple[float, float, float] = (1.55, 1.50, 1.45)
    desk_workspace_scale: tuple[float, float, float] = (1.75, 2.20, 1.85)
    holster_edge_boost: bool = True


@dataclass
class CameraCurveConfig:
    deadzone_deg: float = 3.0
    max_phys_yaw_deg: float = 28.0
    max_vr_yaw_deg: float = 105.0
    max_phys_pitch_deg: float = 22.0
    max_vr_pitch_deg: float = 75.0
    exponent: float = 1.45
    roll_scale: float = 0.60
    pos_scale: tuple[float, float, float] = (1.20, 1.20, 1.10)
    snap_turn_deg: float = 45.0
    smooth_turn_dps: float = 110.0
    mouse_sensitivity_deg_per_px: float = 0.22
    crouch_drop_m: float = 0.42


@dataclass
class GestureConfig:
    trigger_press: float = 0.76
    trigger_release: float = 0.56
    grip_press: float = 0.72
    grip_release: float = 0.52
    pinch_button_press_ratio: float = 0.42
    pinch_button_release_ratio: float = 0.58
    menu_hold_s: float = 0.48
    button_debounce_s: float = 0.08
    aerial_joystick_radius_m: float = 0.08
    aerial_joystick_deadzone: float = 0.16
    right_stick_snap_turn: bool = True
    gun_trigger_mode: bool = True


@dataclass
class DspConfig:
    pos_min_cutoff: float = 1.2
    pos_beta: float = 6.5
    rot_min_cutoff: float = 1.5
    rot_beta: float = 2.0
    head_pos_min_cutoff: float = 0.45
    head_pos_beta: float = 1.1
    head_rot_min_cutoff: float = 0.48
    head_rot_beta: float = 0.75
    d_cutoff: float = 1.0
    render_smooth_ms: float = 48.0  # 60-144Hz visual interpolation time constant (ms)
    occlusion_predict_s: float = 0.15
    occlusion_park_s: float = 0.60


@dataclass
class DepthConfig:
    enabled: bool = False
    device_id: int = 0
    device_name: str = "Auto"
    input_width: int = 266   # Multiple of 14 for Depth-Anything-V2
    input_height: int = 196  # Multiple of 14
    fusion_weight: float = 0.45
    only_when_tilted: bool = True
    model_variant: str = "fp16"  # "fp16" or "fp32"


@dataclass
class ControlProfile:
    name: str
    description: str
    hybrid_keyboard_enabled: bool = True
    aerial_joystick_enabled: bool = True
    controller_profile: str = "knuckles"  # "knuckles" | "oculus_touch"
    camera_curve: CameraCurveConfig = field(default_factory=CameraCurveConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    dsp: DspConfig = field(default_factory=DspConfig)
    workspace_scale_override: tuple[float, float, float] | None = None


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    active_profile: str = "Sandbox / Solo-Manos"
    render_mode: str = "floating_hands"  # "floating_hands" (default, no body) | "vrm" | "skeleton"
    active_avatar: str = "Vivi.vrm"
    neko_ears_enabled: bool = True
    hud_enabled: bool = True
    audio_feedback_enabled: bool = True
    ipc_enabled: bool = True
    custom_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> AppConfig:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        cfg = cls()
        if "camera" in raw:
            cfg.camera = CameraConfig(**{k: v for k, v in raw["camera"].items() if hasattr(cfg.camera, k)})
        if "calibration" in raw:
            cal = dict(raw["calibration"])
            for tup_key in (
                "head_neutral_pos",
                "head_neutral_rot_wxyz",
                "left_neutral_pos",
                "right_neutral_pos",
                "desk_left_neutral_pos",
                "desk_right_neutral_pos",
                "vr_hand_neutral_offset",
                "workspace_scale",
                "desk_workspace_scale",
            ):
                if tup_key in cal and isinstance(cal[tup_key], list):
                    cal[tup_key] = tuple(cal[tup_key])
            cfg.calibration = CalibrationConfig(**{k: v for k, v in cal.items() if hasattr(cfg.calibration, k)})
            # Auto-migrate legacy non-face-relative configs (where head_neutral_pos.z was stored negative)
            if cfg.calibration.head_neutral_pos[2] < 0.0:
                cfg.calibration.head_neutral_pos = (
                    cfg.calibration.head_neutral_pos[0],
                    cfg.calibration.head_neutral_pos[1],
                    abs(cfg.calibration.head_neutral_pos[2]),
                )
            if abs(cfg.calibration.left_neutral_pos[2]) > 0.45 and not cfg.calibration.calibrated:
                cfg.calibration.left_neutral_pos = (-0.22, -0.22, -0.20)
                cfg.calibration.right_neutral_pos = (0.22, -0.22, -0.20)
        if "depth" in raw:
            cfg.depth = DepthConfig(**{k: v for k, v in raw["depth"].items() if hasattr(cfg.depth, k)})
        cfg.active_profile = raw.get("active_profile", cfg.active_profile)
        cfg.render_mode = str(raw.get("render_mode", cfg.render_mode))
        cfg.active_avatar = str(raw.get("active_avatar", cfg.active_avatar))
        cfg.neko_ears_enabled = bool(raw.get("neko_ears_enabled", True))
        cfg.hud_enabled = bool(raw.get("hud_enabled", True))
        cfg.audio_feedback_enabled = bool(raw.get("audio_feedback_enabled", True))
        cfg.ipc_enabled = bool(raw.get("ipc_enabled", True))
        cfg.custom_profiles = raw.get("custom_profiles", {})
        return cfg
