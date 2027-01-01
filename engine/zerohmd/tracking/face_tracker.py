"""MediaPipe FaceLandmarker 6DoF metric head tracker + shoulder anchor estimator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from zerohmd.tracking.math3d import (
    R_CAM_UNMIRRORED_TO_VR,
    camera_intrinsics,
    camera_pitch_to_world_matrix,
    mat_to_quat,
)

# 6 rigid facial landmarks in MediaPipe 478 topology (nose tip, chin, eye outer corners, mouth corners)
FACE_PNP_INDICES = (1, 152, 33, 263, 61, 291)

# Canonical 3D metric face model in meters in OpenVR right-handed world space:
# +X right, +Y up, -Z forward toward monitor/camera (nose protrudes toward -Z!).
# In a selfie-mirrored image, MediaPipe index 33/61 sit on image-left (user's left = -X)
# and 263/291 sit on image-right (user's right = +X).
CANONICAL_FACE_3D_M = np.array(
    [
        [0.000, 0.000, -0.052],   # 1: Nose tip (protrudes forward toward monitor -Z)
        [0.000, -0.072, -0.015],  # 152: Chin
        [-0.044, 0.032, -0.010],  # 33: User's left eye outer corner in mirrored preview (-X)
        [0.044, 0.032, -0.010],   # 263: User's right eye outer corner in mirrored preview (+X)
        [-0.028, -0.032, -0.024], # 61: User's left mouth corner in mirrored preview (-X)
        [0.028, -0.032, -0.024],  # 291: User's right mouth corner in mirrored preview (+X)
    ],
    dtype=np.float64,
)


@dataclass(slots=True)
class FaceTrackingResult:
    detected: bool
    head_pos_world: np.ndarray        # (3,) meters in level OpenVR world frame
    head_rot_wxyz: np.ndarray         # (4,) unit quaternion (w, x, y, z)
    left_shoulder_world: np.ndarray   # (3,) estimated left shoulder anchor
    right_shoulder_world: np.ndarray  # (3,) estimated right shoulder anchor
    nose_uv: tuple[float, float]      # normalized (u, v) in preview image
    face_z_cam_m: float               # raw metric distance camera -> head center (m)
    landmarks_2d: np.ndarray | None   # (478, 2) normalized preview coords
    blendshapes: dict[str, float]


def facial_matrix_to_world_rot(
    mat_4x4: np.ndarray,
    camera_pitch_deg: float,
    mirrored_input: bool = True,
) -> np.ndarray:
    """Convert MediaPipe's 478-point dense facial_transformation_matrix to OpenVR world quat.

    MediaPipe computes a full 478-vertex canonical mesh Procrustes fit (immune to eye blinking,
    talking, and 6-point PnP jitter). Conjugating by S_z = diag(1, 1, -1) (mirrored selfie) or
    S_xz = diag(-1, 1, -1) (unmirrored) preserves det=+1 SO(3) while aligning +Z face-forward
    to OpenVR's -Z gaze direction.
    """
    R_raw = np.asarray(mat_4x4[:3, :3], dtype=np.float64)
    # Re-orthonormalize via SVD in case of float32 rounding
    U, _, Vt = np.linalg.svd(R_raw)
    R_mp = U @ Vt
    if np.linalg.det(R_mp) < 0.0:
        U[:, -1] *= -1.0
        R_mp = U @ Vt

    S = np.diag([1.0, 1.0, -1.0]) if mirrored_input else np.diag([-1.0, 1.0, -1.0])
    R_cam_vr = S @ R_mp @ S
    R_tilt = camera_pitch_to_world_matrix(camera_pitch_deg)
    return mat_to_quat(R_tilt @ R_cam_vr)


def solve_face_pnp_world(
    landmarks_norm_uv: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    camera_pitch_deg: float,
    mirrored_input: bool = True,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Solve metric 6DoF head pose from 6 rigid facial landmarks in OpenVR world coords.

    Unmirrors u before solvePnP so OpenCV sees a true SO(3) optical camera with zero reflection bugs.
    """
    K = camera_intrinsics(width, height, hfov_deg)
    dist = np.zeros((4, 1), dtype=np.float64)

    # When input is NOT mirrored, MediaPipe 33/61 correspond to user's right (+X) and 263/291 to left (-X)
    obj_pts = CANONICAL_FACE_3D_M.copy()
    if not mirrored_input:
        obj_pts[:, 0] *= -1.0

    img_pts = np.zeros((len(FACE_PNP_INDICES), 2), dtype=np.float64)
    for idx_i, lm_idx in enumerate(FACE_PNP_INDICES):
        u_norm, v_norm = landmarks_norm_uv[lm_idx]
        u_px = (1.0 - u_norm) * width if mirrored_input else u_norm * width
        v_px = v_norm * height
        img_pts[idx_i] = (u_px, v_px)

    ok, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        K,
        dist,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        K,
        dist,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    R_face_to_cam, _ = cv2.Rodrigues(rvec)
    t_cam = tvec.reshape(3).astype(np.float64)
    z_cam = float(t_cam[2])
    if not (0.20 <= z_cam <= 2.50):
        return None

    R_tilt = camera_pitch_to_world_matrix(camera_pitch_deg)
    R_total = R_tilt @ R_CAM_UNMIRRORED_TO_VR
    pos_world = R_total @ t_cam
    R_world = R_total @ R_face_to_cam
    return pos_world, mat_to_quat(R_world), z_cam


class FaceTracker:
    """Wraps MediaPipe FaceLandmarker (VIDEO mode) + metric 6DoF PnP + shoulder estimation."""

    def __init__(
        self,
        model_path: Path,
        hfov_deg: float = 70.0,
        camera_pitch_deg: float = -12.0,
        mirrored_input: bool = True,
    ) -> None:
        self.hfov_deg = hfov_deg
        self.camera_pitch_deg = camera_pitch_deg
        self.mirrored_input = mirrored_input

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._last_valid_pos = np.array([0.0, 0.0, 0.72], dtype=np.float64)
        self._last_valid_rot = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._last_valid_z = 0.72

    def close(self) -> None:
        self._landmarker.close()

    def process(self, rgb: np.ndarray, timestamp_ms: int) -> FaceTrackingResult:
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_img, int(timestamp_ms))

        if not res.face_landmarks:
            return self._fallback_result()

        lms = res.face_landmarks[0]
        lm_uv = np.array([(lm.x, lm.y) for lm in lms], dtype=np.float64)

        solved = solve_face_pnp_world(
            lm_uv,
            width=w,
            height=h,
            hfov_deg=self.hfov_deg,
            camera_pitch_deg=self.camera_pitch_deg,
            mirrored_input=self.mirrored_input,
        )
        if solved is None:
            return self._fallback_result()

        pos_world, rot_wxyz, z_cam = solved

        # Prefer MediaPipe's 478-point dense facial transformation matrix for rotation & translation
        # stability (eliminates 6-point chin/mouth jitter while talking or blinking!)
        if res.facial_transformation_matrixes:
            M = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            if M.shape == (4, 4) and np.all(np.isfinite(M)):
                rot_wxyz = facial_matrix_to_world_rot(
                    M,
                    camera_pitch_deg=self.camera_pitch_deg,
                    mirrored_input=self.mirrored_input,
                )
                # Use dense 478-pt centroid translation scaled cleanly to metric depth (no mouth bob!)
                t_cm = M[:3, 3]
                if t_cm[2] < -10.0:
                    x_sign = 1.0 if self.mirrored_input else -1.0
                    t_vr_cam = np.array([x_sign * t_cm[0], t_cm[1], -t_cm[2]], dtype=np.float64) * 0.01
                    # Keep metric depth scale aligned with camera hfov
                    z_ratio = z_cam / max(0.15, float(t_vr_cam[2]))
                    t_vr_metric = t_vr_cam * float(np.clip(z_ratio, 0.75, 1.65))
                    R_tilt = camera_pitch_to_world_matrix(self.camera_pitch_deg)
                    pos_world = R_tilt @ t_vr_metric

        self._last_valid_pos = pos_world
        self._last_valid_rot = rot_wxyz
        self._last_valid_z = z_cam

        # Estimate torso-anchored shoulder sockets below head center (independent of amplified head yaw)
        left_sh = pos_world + np.array([-0.18, -0.22, 0.03], dtype=np.float64)
        right_sh = pos_world + np.array([0.18, -0.22, 0.03], dtype=np.float64)

        blendshapes: dict[str, float] = {}
        if res.face_blendshapes:
            for cat in res.face_blendshapes[0]:
                blendshapes[cat.category_name] = float(cat.score)

        return FaceTrackingResult(
            detected=True,
            head_pos_world=pos_world,
            head_rot_wxyz=rot_wxyz,
            left_shoulder_world=left_sh,
            right_shoulder_world=right_sh,
            nose_uv=(float(lm_uv[1, 0]), float(lm_uv[1, 1])),
            face_z_cam_m=z_cam,
            landmarks_2d=lm_uv,
            blendshapes=blendshapes,
        )

    def _fallback_result(self) -> FaceTrackingResult:
        pos = self._last_valid_pos
        return FaceTrackingResult(
            detected=False,
            head_pos_world=pos.copy(),
            head_rot_wxyz=self._last_valid_rot.copy(),
            left_shoulder_world=pos + np.array([-0.18, -0.22, 0.03], dtype=np.float64),
            right_shoulder_world=pos + np.array([0.18, -0.22, 0.03], dtype=np.float64),
            nose_uv=(0.5, 0.35),
            face_z_cam_m=self._last_valid_z,
            landmarks_2d=None,
            blendshapes={},
        )
