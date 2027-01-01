"""Upper-body MediaPipe PoseLandmarker Lite tracker for real Shoulder & Elbow dots + VRM Arm IK."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from zerohmd.dsp.one_euro import OneEuroVec3
from zerohmd.tracking.math3d import camera_pitch_to_world_matrix


@dataclass(slots=True)
class PoseTrackingResult:
    detected: bool
    # Upper-body 2D normalized preview points: (u, v, visibility) for [L_sh, R_sh, L_elb, R_elb, L_wri, R_wri]
    upper_body_2d: dict[str, tuple[float, float, float]]
    # Real tracked 3D elbow pole vectors in local OpenVR space (unit vectors pointing shoulder->elbow direction)
    left_elbow_pole_vr: tuple[float, float, float] | None
    right_elbow_pole_vr: tuple[float, float, float] | None
    # Real tracked shoulder tilt (roll in rad, positive = left shoulder higher)
    shoulder_roll_rad: float
    # Real tracked 3D shoulder offsets relative to head center (for biomechanical clamping)
    left_shoulder_offset: np.ndarray | None
    right_shoulder_offset: np.ndarray | None


def empty_pose_result() -> PoseTrackingResult:
    return PoseTrackingResult(
        detected=False,
        upper_body_2d={},
        left_elbow_pole_vr=None,
        right_elbow_pole_vr=None,
        shoulder_roll_rad=0.0,
        left_shoulder_offset=None,
        right_shoulder_offset=None,
    )


class PoseTracker:
    """MediaPipe PoseLandmarker Lite (5.5 MB, CPU) tracking shoulders and elbows in Frontal mode."""

    def __init__(
        self,
        model_path: Path,
        camera_pitch_deg: float = -12.0,
        mirrored_input: bool = True,
    ) -> None:
        self.camera_pitch_deg = camera_pitch_deg
        self.mirrored_input = mirrored_input

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self._pole_euro = [
            OneEuroVec3(min_cutoff=0.8, beta=1.5, d_cutoff=1.0),
            OneEuroVec3(min_cutoff=0.8, beta=1.5, d_cutoff=1.0),
        ]
        self._roll_smooth: float = 0.0

    def close(self) -> None:
        self._landmarker.close()

    def process(self, rgb: np.ndarray, timestamp_ms: int, t_sec: float) -> PoseTrackingResult:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_img, int(timestamp_ms))
        if not res.pose_landmarks:
            return empty_pose_result()

        lms = res.pose_landmarks[0]
        wlms = res.pose_world_landmarks[0] if res.pose_world_landmarks else None

        # MediaPipe Pose labels raw anatomical Left/Right assuming unmirrored 3rd-person view.
        # In mirrored selfie mode, swap 11<->12 (shoulders), 13<->14 (elbows), 15<->16 (wrists)
        # so user's real left side stays on left (-X) and right side stays on right (+X)!
        if self.mirrored_input:
            idx_map = {
                "left_shoulder": 12,
                "right_shoulder": 11,
                "left_elbow": 14,
                "right_elbow": 13,
                "left_wrist": 16,
                "right_wrist": 15,
            }
        else:
            idx_map = {
                "left_shoulder": 11,
                "right_shoulder": 12,
                "left_elbow": 13,
                "right_elbow": 14,
                "left_wrist": 15,
                "right_wrist": 16,
            }

        upper_2d: dict[str, tuple[float, float, float]] = {}
        for name, idx in idx_map.items():
            lm = lms[idx]
            upper_2d[name] = (float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0)))

        # Compute gentle shoulder roll from left & right shoulder Y coordinates
        l_sh_u, l_sh_v, l_sh_vis = upper_2d["left_shoulder"]
        r_sh_u, r_sh_v, r_sh_vis = upper_2d["right_shoulder"]
        if l_sh_vis >= 0.45 and r_sh_vis >= 0.45:
            du = max(0.05, r_sh_u - l_sh_u)
            dv = r_sh_v - l_sh_v  # positive when right shoulder is lower -> tilted clockwise
            raw_roll = float(np.clip(math.atan2(dv, du), -0.45, 0.45))
            self._roll_smooth = 0.25 * raw_roll + 0.75 * self._roll_smooth

        left_pole: tuple[float, float, float] | None = None
        right_pole: tuple[float, float, float] | None = None
        left_sh_off: np.ndarray | None = None
        right_sh_off: np.ndarray | None = None

        if wlms is not None:
            R_tilt = camera_pitch_to_world_matrix(self.camera_pitch_deg)
            x_sign = 1.0 if self.mirrored_input else -1.0

            def _to_vr(idx: int) -> np.ndarray:
                w = wlms[idx]
                v = np.array([x_sign * float(w.x), -float(w.y), float(w.z)], dtype=np.float64)
                return R_tilt @ v

            p_nose = _to_vr(0)
            p_lsh = _to_vr(idx_map["left_shoulder"])
            p_rsh = _to_vr(idx_map["right_shoulder"])
            p_lelb = _to_vr(idx_map["left_elbow"])
            p_relb = _to_vr(idx_map["right_elbow"])

            if l_sh_vis >= 0.50:
                left_sh_off = p_lsh - p_nose
            if r_sh_vis >= 0.50:
                right_sh_off = p_rsh - p_nose

            # Extract smoothed shoulder->elbow direction vector as real 3D IK pole hint
            for slot, sh_p, elb_p, elb_vis in (
                (0, p_lsh, p_lelb, upper_2d["left_elbow"][2]),
                (1, p_rsh, p_relb, upper_2d["right_elbow"][2]),
            ):
                if elb_vis >= 0.45:
                    vec = elb_p - sh_p
                    norm = float(np.linalg.norm(vec))
                    if norm > 0.08:
                        uvec = vec / norm
                        sm = self._pole_euro[slot].update(uvec, t_sec)
                        sn = float(np.linalg.norm(sm))
                        if sn > 1e-4:
                            sm = sm / sn
                            if slot == 0:
                                left_pole = (float(sm[0]), float(sm[1]), float(sm[2]))
                            else:
                                right_pole = (float(sm[0]), float(sm[1]), float(sm[2]))

        return PoseTrackingResult(
            detected=True,
            upper_body_2d=upper_2d,
            left_elbow_pole_vr=left_pole,
            right_elbow_pole_vr=right_pole,
            shoulder_roll_rad=self._roll_smooth,
            left_shoulder_offset=left_sh_off,
            right_shoulder_offset=right_sh_off,
        )
