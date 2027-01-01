"""High-precision 6DoF Hand Tracker using 6-Point Rigid Palm PnP + MediaPipe 3D Kabsch fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from freehands.tracking.math3d import (
    R_CAM_UNMIRRORED_TO_VR,
    camera_intrinsics,
    camera_pitch_to_world_matrix,
    kabsch_rotation,
    mat_to_quat,
    quat_slerp,
)

# 6 rigid palm landmarks (invariant under finger curling / fist closure)
PALM_PNP_INDICES = (0, 1, 5, 9, 13, 17)  # WRIST, THUMB_CMC, INDEX/MIDDLE/RING/PINKY MCP


def canonical_palm_3d(
    is_right: bool,
    palm_width_m: float = 0.085,
    palm_length_m: float = 0.095,
) -> np.ndarray:
    """Build canonical rigid 6-point palm geometry in hand local OpenVR space (meters).

    Hand local frame (neutral hand held up, palm facing monitor -Z):
      +X: Right (for Right hand: thumb -> pinky; for Left hand: pinky -> thumb)
      +Y: Up (wrist -> middle MCP)
      +Z: Out of back of hand (palm faces -Z)
    """
    sign = 1.0 if is_right else -1.0
    w = palm_width_m
    L = palm_length_m
    # Coordinates relative to wrist origin (0, 0, 0)
    # Near-coplanar anatomical palm Z relief prevents artificial inward roll on flat palms
    return np.array(
        [
            [0.0, 0.0, 0.0],                         # 0: WRIST
            [-0.42 * w * sign, 0.28 * L, -0.003],    # 1: THUMB_CMC
            [-0.46 * w * sign, 0.94 * L, 0.0],       # 5: INDEX_MCP
            [-0.10 * w * sign, 1.00 * L, 0.0],       # 9: MIDDLE_MCP
            [0.20 * w * sign, 0.94 * L, 0.001],      # 13: RING_MCP
            [0.50 * w * sign, 0.84 * L, 0.002],      # 17: PINKY_MCP
        ],
        dtype=np.float64,
    )


@dataclass(slots=True)
class HandDetection:
    handedness_label: str              # "Left" or "Right" from MediaPipe
    handedness_score: float
    pos_world: np.ndarray              # (3,) meters in level OpenVR world frame
    rot_wxyz: np.ndarray               # (4,) unit quaternion (w, x, y, z)
    wrist_uv: tuple[float, float]      # normalized (u, v) in preview frame
    z_cam_m: float                     # raw distance camera -> wrist in meters
    reproj_error_px: float             # PnP reprojection RMSE in pixels
    palm_facing_ratio: float           # |palm_normal . view_dir| in [0, 1] (low = hand edge-on)
    landmarks_2d: np.ndarray           # (21, 2) normalized preview coords
    world_landmarks_m: np.ndarray      # (21, 3) MediaPipe metric 3D landmarks (OpenVR world axes)


def solve_rigid_palm_pnp(
    landmarks_norm_uv: np.ndarray,
    is_right: bool,
    width: int,
    height: int,
    hfov_deg: float,
    camera_pitch_deg: float,
    palm_width_m: float = 0.085,
    palm_length_m: float = 0.095,
    mirrored_input: bool = True,
    rotated_180_input: bool = False,
    world_landmarks_mp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
    """Solve metric 6DoF wrist pose from 6 rigid palm landmarks + optional Kabsch 3D fusion.

    Returns: (pos_world, rot_wxyz, z_cam_m, reproj_rmse_px, palm_facing_ratio)
    """
    K = camera_intrinsics(width, height, hfov_deg)
    dist = np.zeros((4, 1), dtype=np.float64)
    obj_pts = canonical_palm_3d(is_right=is_right, palm_width_m=palm_width_m, palm_length_m=palm_length_m)

    img_pts = np.zeros((len(PALM_PNP_INDICES), 2), dtype=np.float64)
    for i, lm_idx in enumerate(PALM_PNP_INDICES):
        u_norm, v_norm = landmarks_norm_uv[lm_idx]
        if rotated_180_input:
            # Undo 180-deg preview rotation back to raw unmirrored pinhole sensor coordinates
            u_px = (1.0 - u_norm) * width
            v_px = (1.0 - v_norm) * height
        else:
            # Unmirror u so OpenCV solves a true det=+1 SO(3) camera projection
            u_px = (1.0 - u_norm) * width if mirrored_input else u_norm * width
            v_px = v_norm * height
        img_pts[i] = (u_px, v_px)

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_EPNP)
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

    t_cam = tvec.reshape(3).astype(np.float64)
    z_cam = float(t_cam[2])
    if not (0.12 <= z_cam <= 2.00):
        return None

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    reproj_err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_pts) ** 2, axis=1))))

    R_hand_to_cam, _ = cv2.Rodrigues(rvec)
    # Palm normal in local frame is -Z; compute alignment with camera ray for edge-on detection
    palm_normal_cam = R_hand_to_cam @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    view_dir_cam = -t_cam / max(1e-6, float(np.linalg.norm(t_cam)))
    palm_facing_ratio = float(abs(np.dot(palm_normal_cam, view_dir_cam)))

    R_tilt = camera_pitch_to_world_matrix(camera_pitch_deg)
    R_cam_to_world = R_tilt @ R_CAM_UNMIRRORED_TO_VR
    pos_world = R_cam_to_world @ t_cam
    R_pnp_world = R_cam_to_world @ R_hand_to_cam
    q_pnp = mat_to_quat(R_pnp_world)

    # Fuse rotation with MediaPipe's neural 3D hand_world_landmarks via Kabsch when available
    # This stabilizes edge-on poses where 2D PnP depth ambiguity increases orientation jitter
    q_final = q_pnp
    if world_landmarks_mp is not None and world_landmarks_mp.shape == (21, 3):
        # Convert MediaPipe image-aligned 3D world landmarks into proper SO(3) level OpenVR axes:
        # - rotated_180_input (Desk Mode, no mirror): p_world = R_tilt @ p_180  (det = +1!)
        # - mirrored_input (Frontal selfie): unmirror X then R_cam_to_vr -> [+x, -y, +z] (restores true chirality!)
        # - raw unmirrored: p_world = R_tilt @ R_CAM_UNMIRRORED_TO_VR @ p_raw (det = +1!)
        if rotated_180_input:
            mp_vr = (R_tilt @ world_landmarks_mp.T).T
        elif mirrored_input:
            mp_vr = np.column_stack(
                [
                    world_landmarks_mp[:, 0],
                    -world_landmarks_mp[:, 1],
                    world_landmarks_mp[:, 2],
                ]
            )
            mp_vr = (R_tilt @ mp_vr.T).T
        else:
            mp_vr = (R_cam_to_world @ world_landmarks_mp.T).T

        palm_mp = mp_vr[list(PALM_PNP_INDICES)]
        R_kabsch = kabsch_rotation(obj_pts, palm_mp)
        q_kabsch = mat_to_quat(R_kabsch)
        # Blend more toward neural 3D when palm is nearly edge-on or reprojection error spikes
        edge_factor = float(np.clip((0.45 - palm_facing_ratio) / 0.35, 0.0, 1.0))
        err_factor = float(np.clip((reproj_err - 4.0) / 10.0, 0.0, 1.0))
        kabsch_weight = float(np.clip(0.30 + 0.55 * max(edge_factor, err_factor), 0.25, 0.85))
        q_final = quat_slerp(q_pnp, q_kabsch, kabsch_weight)

    return pos_world, q_final, z_cam, reproj_err, palm_facing_ratio


def clamp_to_arm_reach(
    hand_pos: np.ndarray,
    shoulder_pos: np.ndarray,
    max_arm_m: float = 0.68,
    min_arm_m: float = 0.12,
) -> np.ndarray:
    """Biomechanical clamping: keep hand inside anatomical shoulder sphere to prevent Z spikes."""
    delta = hand_pos - shoulder_pos
    dist = float(np.linalg.norm(delta))
    if dist < 1e-6:
        return shoulder_pos + np.array([0.0, -0.25, -0.25], dtype=np.float64)
    if dist > max_arm_m:
        return shoulder_pos + delta * (max_arm_m / dist)
    if dist < min_arm_m:
        return shoulder_pos + delta * (min_arm_m / dist)
    return hand_pos


class HandTracker:
    """MediaPipe HandLandmarker (VIDEO mode) + 6-point Rigid Palm PnP + Kabsch orientation fusion."""

    def __init__(
        self,
        model_path: Path,
        hfov_deg: float = 70.0,
        camera_pitch_deg: float = -12.0,
        palm_width_m: float = 0.085,
        palm_length_m: float = 0.095,
        mirrored_input: bool = True,
        rotated_180_input: bool = False,
        swap_handedness: bool = False,
    ) -> None:
        self.hfov_deg = hfov_deg
        self.camera_pitch_deg = camera_pitch_deg
        self.palm_width_m = palm_width_m
        self.palm_length_m = palm_length_m
        self.mirrored_input = mirrored_input
        self.rotated_180_input = rotated_180_input
        self.swap_handedness = swap_handedness

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.55,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self._landmarker.close()

    def process(self, rgb: np.ndarray, timestamp_ms: int) -> list[HandDetection]:
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_img, int(timestamp_ms))
        if not res.hand_landmarks:
            return []

        detections: list[HandDetection] = []
        R_tilt = camera_pitch_to_world_matrix(self.camera_pitch_deg)

        for idx, lms in enumerate(res.hand_landmarks):
            cat = res.handedness[idx][0]
            raw_label = cat.category_name  # Raw pixel anatomy from HandLandmarker
            # In mirrored frontal selfie mode, pixel anatomy is mirrored -> invert label.
            # In 180-deg rotated top-down desk mode (proper rotation, no mirror), HandLandmarker
            # expects a mirrored input so dorsal top-down right hand is ALSO inverted by MediaPipe
            # unless unmirrored -> flip consistently with swap_handedness override.
            is_mirrored_effective = bool(self.mirrored_input) and not bool(self.rotated_180_input)
            should_invert = is_mirrored_effective ^ bool(self.swap_handedness)
            if should_invert:
                raw_label = "Right" if raw_label == "Left" else "Left"
            is_right = raw_label == "Right"
            score = float(cat.score)

            lm_2d = np.array([(lm.x, lm.y) for lm in lms], dtype=np.float64)
            world_mp: np.ndarray | None = None
            if res.hand_world_landmarks and idx < len(res.hand_world_landmarks):
                world_mp = np.array(
                    [(lm.x, lm.y, lm.z) for lm in res.hand_world_landmarks[idx]],
                    dtype=np.float64,
                )

            solved = solve_rigid_palm_pnp(
                landmarks_norm_uv=lm_2d,
                is_right=is_right,
                width=w,
                height=h,
                hfov_deg=self.hfov_deg,
                camera_pitch_deg=self.camera_pitch_deg,
                palm_width_m=self.palm_width_m,
                palm_length_m=self.palm_length_m,
                mirrored_input=is_mirrored_effective,
                rotated_180_input=self.rotated_180_input,
                world_landmarks_mp=world_mp,
            )
            if solved is None:
                continue

            pos_world, rot_wxyz, z_cam, reproj_err, facing = solved
            if world_mp is not None:
                if self.rotated_180_input:
                    world_vr = (R_tilt @ world_mp.T).T
                elif is_mirrored_effective:
                    world_vr = np.column_stack([world_mp[:, 0], -world_mp[:, 1], world_mp[:, 2]])
                    world_vr = (R_tilt @ world_vr.T).T
                else:
                    world_vr = (R_tilt @ (R_CAM_UNMIRRORED_TO_VR @ world_mp.T)).T
            else:
                world_vr = np.zeros((21, 3), dtype=np.float64)

            detections.append(
                HandDetection(
                    handedness_label=raw_label,
                    handedness_score=score,
                    pos_world=pos_world,
                    rot_wxyz=rot_wxyz,
                    wrist_uv=(float(lm_2d[0, 0]), float(lm_2d[0, 1])),
                    z_cam_m=z_cam,
                    reproj_error_px=reproj_err,
                    palm_facing_ratio=facing,
                    landmarks_2d=lm_2d,
                    world_landmarks_m=world_vr,
                )
            )
        return detections
