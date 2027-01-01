"""TrackIR-style non-linear head camera curves, clutch, recenter, and decoupled playspace yaw."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zerohmd.config.models import CalibrationConfig, CameraCurveConfig
from zerohmd.dsp.one_euro import OneEuroQuat, OneEuroVec3
from zerohmd.tracking.math3d import (
    euler_yxz_from_matrix,
    quat_angular_velocity,
    quat_conjugate,
    quat_from_axis_angle,
    quat_from_euler_yxz,
    quat_mul,
    quat_normalize,
    quat_rotate_vec,
    quat_to_mat,
)


def apply_nonlinear_curve(
    angle_deg: float,
    deadzone_deg: float,
    max_phys_deg: float,
    max_vr_deg: float,
    exponent: float,
) -> float:
    """Map physical head angle -> amplified VR angle with C1-smooth deadzone and saturation."""
    sign = 1.0 if angle_deg >= 0.0 else -1.0
    mag = abs(angle_deg)
    if mag <= deadzone_deg:
        return 0.0
    span = max(1.0, max_phys_deg - deadzone_deg)
    norm = min(1.0, (mag - deadzone_deg) / span)
    # Smooth C1 ramp out of deadzone prevents harsh step/jump when crossing threshold
    smooth_norm = norm * norm * (3.0 - 2.0 * norm) if norm < 0.18 else norm
    if norm < 0.18:
        # Blend smoothly into power curve at norm=0.18 to keep monotonicity and continuity
        k = (0.18 ** max(0.5, exponent)) / (0.18 * 0.18 * (3.0 - 2.0 * 0.18))
        return sign * max_vr_deg * smooth_norm * k
    return sign * max_vr_deg * (norm ** max(0.5, exponent))


def apply_pos_deadzone(delta_m: float, deadzone_m: float) -> float:
    """C1-smooth positional micro-deadzone eliminating idle head-bobbing jitter."""
    mag = abs(delta_m)
    if mag <= deadzone_m:
        return 0.0
    sign = 1.0 if delta_m >= 0.0 else -1.0
    excess = mag - deadzone_m
    # Smooth quadratic blend over first 1.5 cm outside deadzone so onset feels invisible
    ramp = min(1.0, excess / 0.015)
    return sign * excess * (ramp * ramp * (3.0 - 2.0 * ramp) if ramp < 1.0 else 1.0)


@dataclass(slots=True)
class HeadCameraOutput:
    pos_local: np.ndarray       # (3,) playspace-local standing VR meters (before playspace_yaw)
    pos_vr: np.ndarray          # (3,) standing VR world meters
    rot_vr_wxyz: np.ndarray     # (4,) unit quaternion including playspace_yaw + amplified head
    vel_vr: np.ndarray          # (3,) m/s
    ang_vel_vr: np.ndarray      # (3,) rad/s
    playspace_yaw_rad: float
    vr_yaw_deg: float
    vr_pitch_deg: float
    clutch_active: bool


class HeadCameraController:
    """Computes monitor-friendly VR HMD pose while keeping hand playspace decoupled from head yaw."""

    def __init__(self, calibration: CalibrationConfig, curve: CameraCurveConfig) -> None:
        self.calibration = calibration
        self.curve = curve
        self.playspace_yaw_rad: float = 0.0
        self._clutch_active: bool = False
        self._frozen_local_rot: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._frozen_local_pos: np.ndarray = np.array([0.0, calibration.vr_eye_height_m, 0.0], dtype=np.float64)
        self._prev_pos: np.ndarray | None = None
        self._prev_rot: np.ndarray | None = None
        self._prev_t: float | None = None
        self._latest_raw_pos: np.ndarray = np.array(calibration.head_neutral_pos, dtype=np.float64)
        self._latest_raw_rot: np.ndarray = np.array(calibration.head_neutral_rot_wxyz, dtype=np.float64)
        # Desk/Mouse-Look state (silky 360-deg yaw + +/-82-deg pitch + smooth crouch)
        self._mouse_pitch_rad: float = 0.0
        self._crouch_offset_m: float = 0.0
        self._vel_smooth: np.ndarray = np.zeros(3, dtype=np.float64)
        self._ang_vel_smooth: np.ndarray = np.zeros(3, dtype=np.float64)
        # Post-curve output smoothing removes amplified webcam jitter before VR / Room output
        self._out_pos_euro = OneEuroVec3(min_cutoff=0.48, beta=1.15, d_cutoff=1.0)
        self._out_rot_euro = OneEuroQuat(min_cutoff=0.52, beta=0.85, d_cutoff=1.0)

    def set_smoothing_strength(self, strength: float) -> None:
        """Adjust post-curve head smoothing (0.0 = responsive, 1.0 = ultra-cinematic)."""
        s = float(np.clip(strength, 0.0, 1.0))
        self._out_rot_euro.min_cutoff = 1.8 - 1.48 * s
        self._out_rot_euro.beta = 2.6 - 2.15 * s
        self._out_pos_euro.min_cutoff = 1.6 - 1.30 * s
        self._out_pos_euro.beta = 3.2 - 2.40 * s

    @property
    def clutch_active(self) -> bool:
        return self._clutch_active

    def set_clutch(self, active: bool) -> None:
        self._clutch_active = bool(active)

    def toggle_clutch(self) -> bool:
        self._clutch_active = not self._clutch_active
        return self._clutch_active

    def snap_turn(self, direction: int) -> None:
        """Rotate entire VR playspace (head + hands) by +/- snap_turn_deg."""
        # direction > 0 = turn right (negative yaw around +Y in right-handed OpenVR)
        delta = -math.radians(self.curve.snap_turn_deg) * (1 if direction > 0 else -1)
        self.playspace_yaw_rad = (self.playspace_yaw_rad + delta + math.pi) % (2.0 * math.pi) - math.pi

    def smooth_turn(self, stick_x: float, dt: float) -> None:
        """Continuously rotate playspace yaw while right stick is deflected."""
        if abs(stick_x) < 1e-3 or dt <= 0.0:
            return
        delta = -math.radians(self.curve.smooth_turn_dps) * float(stick_x) * dt
        self.playspace_yaw_rad = (self.playspace_yaw_rad + delta + math.pi) % (2.0 * math.pi) - math.pi

    def recenter(self, reset_playspace_yaw: bool = False) -> None:
        """Capture current physical head pose as new neutral center (and reset mouse pitch)."""
        self.calibration.head_neutral_pos = tuple(self._latest_raw_pos.tolist())
        self.calibration.head_neutral_rot_wxyz = tuple(self._latest_raw_rot.tolist())
        self._mouse_pitch_rad = 0.0
        if reset_playspace_yaw:
            self.playspace_yaw_rad = 0.0

    def update_mouse_desk(
        self,
        mouse_dx: float,
        mouse_dy: float,
        crouch_held: bool,
        t: float,
    ) -> HeadCameraOutput:
        """Desk Mode camera controller: silky 360-deg Mouse Yaw (playspace) + Mouse Pitch + Crouch."""
        dt = 1.0 / 60.0 if self._prev_t is None else float(np.clip(t - self._prev_t, 1e-4, 0.1))

        if not self._clutch_active:
            sens_rad = math.radians(self.curve.mouse_sensitivity_deg_per_px)
            # Moving mouse right (+dx) rotates clockwise (-yaw around +Y) -> looks RIGHT
            self.playspace_yaw_rad = (
                (self.playspace_yaw_rad - float(mouse_dx) * sens_rad + math.pi) % (2.0 * math.pi) - math.pi
            )
            # Moving mouse up (-dy) pitches UP (+pitch around +X)
            self._mouse_pitch_rad = float(
                np.clip(self._mouse_pitch_rad - float(mouse_dy) * sens_rad, math.radians(-82.0), math.radians(82.0))
            )

        target_crouch = -self.curve.crouch_drop_m if crouch_held else 0.0
        crouch_alpha = 1.0 - math.exp(-dt / 0.09)
        self._crouch_offset_m += (target_crouch - self._crouch_offset_m) * crouch_alpha

        local_pos = np.array(
            [0.0, max(0.75, self.calibration.vr_eye_height_m + self._crouch_offset_m), 0.0],
            dtype=np.float64,
        )
        q_ps = self.playspace_quat()
        q_pitch = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), self._mouse_pitch_rad)
        rot_vr = quat_normalize(quat_mul(q_ps, q_pitch))

        if self._prev_pos is not None and self._prev_rot is not None and self._prev_t is not None:
            vel_vr = np.clip((local_pos - self._prev_pos) / dt, -5.0, 5.0)
            ang_vel_vr = np.clip(quat_angular_velocity(self._prev_rot, rot_vr, dt), -20.0, 20.0)
        else:
            vel_vr = np.zeros(3, dtype=np.float64)
            ang_vel_vr = np.zeros(3, dtype=np.float64)

        self._prev_pos = local_pos.copy()
        self._prev_rot = rot_vr.copy()
        self._prev_t = t

        return HeadCameraOutput(
            pos_local=local_pos,
            pos_vr=local_pos.copy(),
            rot_vr_wxyz=rot_vr,
            vel_vr=vel_vr,
            ang_vel_vr=ang_vel_vr,
            playspace_yaw_rad=self.playspace_yaw_rad,
            vr_yaw_deg=math.degrees(self.playspace_yaw_rad),
            vr_pitch_deg=math.degrees(self._mouse_pitch_rad),
            clutch_active=self._clutch_active,
        )

    def playspace_quat(self) -> np.ndarray:
        return quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), self.playspace_yaw_rad)

    def transform_hand_to_playspace(
        self,
        hand_pos_local: np.ndarray,
        hand_rot_local: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate torso/desk-relative hand pose by playspace_yaw ONLY (never by head TrackIR yaw)."""
        q_ps = self.playspace_quat()
        pos_vr = quat_rotate_vec(q_ps, hand_pos_local)
        rot_vr = quat_normalize(quat_mul(q_ps, hand_rot_local))
        return pos_vr, rot_vr

    def update(
        self,
        raw_head_pos_world: np.ndarray,
        raw_head_rot_wxyz: np.ndarray,
        t: float,
    ) -> HeadCameraOutput:
        self._latest_raw_pos = np.asarray(raw_head_pos_world, dtype=np.float64).copy()
        self._latest_raw_rot = quat_normalize(raw_head_rot_wxyz)

        q_ps = self.playspace_quat()

        if self._clutch_active:
            local_pos = self._frozen_local_pos
            local_rot = self._frozen_local_rot
            vr_yaw_deg, vr_pitch_deg = 0.0, 0.0
        else:
            neutral_pos = np.array(self.calibration.head_neutral_pos, dtype=np.float64)
            neutral_rot = quat_normalize(np.array(self.calibration.head_neutral_rot_wxyz, dtype=np.float64))

            # Relative head translation with micro-deadzone (tripod-steady when sitting still!)
            dp = self._latest_raw_pos - neutral_pos
            dp_clean = np.array(
                [
                    apply_pos_deadzone(float(dp[0]), 0.008),
                    apply_pos_deadzone(float(dp[1]), 0.008),
                    apply_pos_deadzone(float(dp[2]), 0.012),
                ],
                dtype=np.float64,
            )
            sx, sy, sz = self.curve.pos_scale
            local_pos = np.array(
                [
                    float(np.clip(dp_clean[0] * sx, -0.45, 0.45)),
                    float(np.clip(self.calibration.vr_eye_height_m + dp_clean[1] * sy, 0.60, 2.20)),
                    float(np.clip(dp_clean[2] * sz, -0.40, 0.40)),
                ],
                dtype=np.float64,
            )

            # Relative head rotation -> TrackIR non-linear curve
            q_rel = quat_mul(self._latest_raw_rot, quat_conjugate(neutral_rot))
            phys_yaw, phys_pitch, phys_roll = euler_yxz_from_matrix(quat_to_mat(q_rel))

            vr_yaw_deg = apply_nonlinear_curve(
                math.degrees(phys_yaw),
                self.curve.deadzone_deg,
                self.curve.max_phys_yaw_deg,
                self.curve.max_vr_yaw_deg,
                self.curve.exponent,
            )
            vr_pitch_deg = apply_nonlinear_curve(
                math.degrees(phys_pitch),
                self.curve.deadzone_deg,
                self.curve.max_phys_pitch_deg,
                self.curve.max_vr_pitch_deg,
                self.curve.exponent,
            )
            vr_roll_rad = phys_roll * self.curve.roll_scale

            local_rot_raw = quat_from_euler_yxz(
                math.radians(vr_yaw_deg),
                math.radians(vr_pitch_deg),
                vr_roll_rad,
            )
            local_pos = self._out_pos_euro.update(local_pos, t)
            local_rot = self._out_rot_euro.update(local_rot_raw, t)
            self._frozen_local_pos = local_pos.copy()
            self._frozen_local_rot = local_rot.copy()

        # Compose playspace yaw around standing center
        pos_vr = np.array(
            [
                quat_rotate_vec(q_ps, np.array([local_pos[0], 0.0, local_pos[2]]))[0],
                local_pos[1],
                quat_rotate_vec(q_ps, np.array([local_pos[0], 0.0, local_pos[2]]))[2],
            ],
            dtype=np.float64,
        )
        rot_vr = quat_normalize(quat_mul(q_ps, local_rot))

        if self._prev_pos is not None and self._prev_rot is not None and self._prev_t is not None:
            dt = max(1e-4, t - self._prev_t)
            raw_vel = np.clip((pos_vr - self._prev_pos) / dt, -5.0, 5.0)
            raw_ang = np.clip(quat_angular_velocity(self._prev_rot, rot_vr, dt), -15.0, 15.0)
            # Low-pass filter finite-difference velocities & zero sub-noise floor to prevent overshoot tremor
            self._vel_smooth = 0.25 * raw_vel + 0.75 * self._vel_smooth
            self._ang_vel_smooth = 0.25 * raw_ang + 0.75 * self._ang_vel_smooth
            vel_vr = np.zeros(3, dtype=np.float64) if float(np.linalg.norm(self._vel_smooth)) < 0.015 else self._vel_smooth.copy()
            ang_vel_vr = np.zeros(3, dtype=np.float64) if float(np.linalg.norm(self._ang_vel_smooth)) < 0.04 else self._ang_vel_smooth.copy()
        else:
            vel_vr = np.zeros(3, dtype=np.float64)
            ang_vel_vr = np.zeros(3, dtype=np.float64)

        self._prev_pos = pos_vr.copy()
        self._prev_rot = rot_vr.copy()
        self._prev_t = t

        return HeadCameraOutput(
            pos_local=local_pos,
            pos_vr=pos_vr,
            rot_vr_wxyz=rot_vr,
            vel_vr=vel_vr,
            ang_vel_vr=ang_vel_vr,
            playspace_yaw_rad=self.playspace_yaw_rad,
            vr_yaw_deg=vr_yaw_deg,
            vr_pitch_deg=vr_pitch_deg,
            clutch_active=self._clutch_active,
        )
