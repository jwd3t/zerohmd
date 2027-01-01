"""Synthetic ground-truth 3D accuracy tests for 6-Point Rigid Palm PnP, Face PnP, IK & Depth Z."""

from __future__ import annotations

import math

import cv2
import numpy as np
from zerohmd.tracking.depth_refiner import DepthAnythingRefiner, enumerate_dxgi_adapters
from zerohmd.tracking.face_tracker import (
    CANONICAL_FACE_3D_M,
    FACE_PNP_INDICES,
    facial_matrix_to_world_rot,
    solve_face_pnp_world,
)
from zerohmd.tracking.hand_tracker import (
    PALM_PNP_INDICES,
    canonical_palm_3d,
    clamp_to_arm_reach,
    solve_rigid_palm_pnp,
)
from zerohmd.tracking.math3d import (
    R_CAM_UNMIRRORED_TO_VR,
    camera_intrinsics,
    camera_pitch_to_world_matrix,
    quat_angle_rad,
    quat_from_euler_yxz,
    quat_to_mat,
)


def _project_world_points_to_mirrored_uv(
    pts_local: np.ndarray,
    pos_world: np.ndarray,
    rot_world_wxyz: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    camera_pitch_deg: float,
) -> np.ndarray:
    """Forward pinhole projection from level OpenVR world -> tilted unmirrored cam -> mirrored UV."""
    K = camera_intrinsics(width, height, hfov_deg)
    R_tilt = camera_pitch_to_world_matrix(camera_pitch_deg)
    R_cam_to_world = R_tilt @ R_CAM_UNMIRRORED_TO_VR
    R_world_to_cam = R_cam_to_world.T

    R_obj = quat_to_mat(rot_world_wxyz)
    pts_world = (R_obj @ pts_local.T).T + pos_world
    pts_cam = (R_world_to_cam @ pts_world.T).T

    # Standard OpenCV projection in unmirrored camera frame
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    proj, _ = cv2.projectPoints(pts_cam, rvec, tvec, K, np.zeros((4, 1)))
    proj = proj.reshape(-1, 2)
    # Mirror horizontally to simulate cv2.flip(bgr, 1) webcam preview
    uv = np.zeros_like(proj)
    uv[:, 0] = 1.0 - (proj[:, 0] / width)
    uv[:, 1] = proj[:, 1] / height
    return uv


def test_rigid_palm_pnp_recovers_6dof_within_15mm_and_4deg() -> None:
    w, h, hfov, pitch = 1280, 720, 70.0, -12.0
    palm_w, palm_l = 0.085, 0.095
    obj_pts = canonical_palm_3d(is_right=True, palm_width_m=palm_w, palm_length_m=palm_l)

    test_cases = [
        (np.array([0.18, -0.10, 0.45]), (0.0, 0.0, 0.0)),
        (np.array([0.22, -0.05, 0.62]), (35.0, -20.0, 25.0)),
        (np.array([-0.15, 0.08, 0.78]), (-40.0, 28.0, -30.0)),
        (np.array([0.10, -0.18, 0.55]), (48.0, -32.0, 40.0)),
    ]

    for gt_pos, (yaw_d, pitch_d, roll_d) in test_cases:
        gt_q = quat_from_euler_yxz(math.radians(yaw_d), math.radians(pitch_d), math.radians(roll_d))
        uv_6 = _project_world_points_to_mirrored_uv(obj_pts, gt_pos, gt_q, w, h, hfov, pitch)
        lm_21 = np.zeros((21, 2), dtype=np.float64)
        for i, lm_idx in enumerate(PALM_PNP_INDICES):
            lm_21[lm_idx] = uv_6[i]

        solved = solve_rigid_palm_pnp(
            landmarks_norm_uv=lm_21,
            is_right=True,
            width=w,
            height=h,
            hfov_deg=hfov,
            camera_pitch_deg=pitch,
            palm_width_m=palm_w,
            palm_length_m=palm_l,
            mirrored_input=True,
            world_landmarks_mp=None,
        )
        assert solved is not None
        est_pos, est_q, _, reproj_err, _ = solved
        pos_err_m = float(np.linalg.norm(est_pos - gt_pos))
        rot_err_deg = math.degrees(quat_angle_rad(est_q, gt_q))
        assert pos_err_m < 0.015, f"Position error {pos_err_m:.4f} m exceeded 1.5 cm"
        assert rot_err_deg < 4.0, f"Rotation error {rot_err_deg:.2f} deg exceeded 4 deg"
        assert reproj_err < 1.5


def test_face_pnp_recovers_6dof_head_pose() -> None:
    from zerohmd.tracking.math3d import quat_rotate_vec

    w, h, hfov, pitch = 1280, 720, 70.0, -12.0
    # User turns head 24 deg TO THEIR RIGHT (negative yaw around +Y) and looks 15 deg UP (positive pitch around +X)
    gt_pos = np.array([0.04, 0.06, 0.72])
    gt_q = quat_from_euler_yxz(math.radians(-24.0), math.radians(15.0), math.radians(-8.0))
    uv_6 = _project_world_points_to_mirrored_uv(CANONICAL_FACE_3D_M, gt_pos, gt_q, w, h, hfov, pitch)

    # Sanity-check projection: nose (idx 0) must shift RIGHT (higher u) relative to eyes midpoint when turning right
    eyes_mid_u = 0.5 * (uv_6[2, 0] + uv_6[3, 0])
    assert uv_6[0, 0] > eyes_mid_u, "Turning head right must shift nose right in mirrored preview"

    lm_478 = np.zeros((478, 2), dtype=np.float64)
    for i, lm_idx in enumerate(FACE_PNP_INDICES):
        lm_478[lm_idx] = uv_6[i]

    solved = solve_face_pnp_world(lm_478, w, h, hfov, pitch, mirrored_input=True)
    assert solved is not None
    est_pos, est_q, _ = solved
    assert float(np.linalg.norm(est_pos - gt_pos)) < 0.015
    assert math.degrees(quat_angle_rad(est_q, gt_q)) < 4.0

    # Verify recovered VR camera gaze vector (-Z rotated by est_q) points RIGHT (+X) and UP (+Y)!
    gaze = quat_rotate_vec(est_q, np.array([0.0, 0.0, -1.0]))
    assert gaze[0] > 0.30, f"Turning head right must point gaze +X right, got {gaze}"
    assert gaze[1] > 0.20, f"Tilting head up must point gaze +Y up, got {gaze}"


def test_biomechanical_arm_clamping_caps_z_outliers() -> None:
    shoulder = np.array([0.18, -0.22, 0.75])
    crazy_outlier = np.array([0.20, -0.20, 2.50])  # 1.75 m away!
    clamped = clamp_to_arm_reach(crazy_outlier, shoulder, max_arm_m=0.68)
    assert math.isclose(float(np.linalg.norm(clamped - shoulder)), 0.68, abs_tol=1e-6)


def test_depth_anything_disparity_physics_and_dxgi_adapters() -> None:
    # Synthetic disparity map: face at disparity=1.0, hand closer to camera at disparity=1.6
    depth_map = np.ones((56, 56), dtype=np.float32) * 1.0
    depth_map[24:32, 36:44] = 1.6  # Hand patch closer -> higher disparity
    z_vr = DepthAnythingRefiner.estimate_hand_vr_z(
        depth_map=depth_map,
        face_uv=(0.3, 0.3),
        face_z_cam_m=0.80,
        hand_uv=(0.71, 0.50),
        neutral_z_world=0.55,
        vr_neutral_z=-0.36,
        scale_z=1.5,
    )
    assert z_vr is not None
    # z_hand_cam = 0.80 * (1.0 / 1.6) = 0.50 m -> closer than neutral 0.55 -> more negative VR Z
    assert math.isclose(z_vr, -0.36 + (0.50 - 0.55) * 1.5, abs_tol=1e-3)

    adapters = enumerate_dxgi_adapters()
    assert len(adapters) >= 1


def test_desk_topdown_rigid_palm_pnp_recovers_x_lift_and_forward_axes() -> None:
    """Verify Top-Down desk mount (pitch=-75 deg, 180-deg rotated preview) maps X, Y lift, and Z forward."""
    w, h, hfov, pitch = 1280, 720, 70.0, -75.0
    K = camera_intrinsics(w, h, hfov)
    R_cam_to_world = camera_pitch_to_world_matrix(pitch) @ R_CAM_UNMIRRORED_TO_VR
    R_world_to_cam = R_cam_to_world.T
    obj_pts = canonical_palm_3d(is_right=True, palm_width_m=0.085, palm_length_m=0.095)

    # Test BOTH Palm-Down (-85 deg pitch) and Palm-Up (+85 deg pitch, 180 deg roll) WITH Kabsch 3D fusion!
    q_palm_down = quat_from_euler_yxz(0.0, math.radians(-85.0), 0.0)
    q_palm_up = quat_from_euler_yxz(0.0, math.radians(85.0), math.radians(180.0))
    R_tilt = camera_pitch_to_world_matrix(pitch)

    base_pos = np.array([0.16, -0.58, 0.14])
    lifted_pos = base_pos + np.array([0.08, 0.16, -0.10])  # Right +8cm, Lift UP +16cm, Forward -10cm

    recovered = []
    for gt_pos, gt_q in ((base_pos, q_palm_down), (lifted_pos, q_palm_up)):
        R_obj = quat_to_mat(gt_q)
        pts_world = (R_obj @ obj_pts.T).T + gt_pos
        pts_cam = (R_world_to_cam @ pts_world.T).T
        proj, _ = cv2.projectPoints(pts_cam, np.zeros((3, 1)), np.zeros((3, 1)), K, np.zeros((4, 1)))
        proj = proj.reshape(-1, 2)
        # Apply 180-deg preview rotation (cv2.flip(-1)): u_180 = 1 - u_raw, v_180 = 1 - v_raw
        lm_21 = np.zeros((21, 2), dtype=np.float64)
        world_mp_21 = np.zeros((21, 3), dtype=np.float64)
        # Synthetic MediaPipe world_landmarks_mp in 180-deg rotated camera frame: p_180 = R_tilt.T @ (p_world - wrist)
        palm_180 = (R_tilt.T @ (R_obj @ obj_pts.T)).T
        for i, lm_idx in enumerate(PALM_PNP_INDICES):
            lm_21[lm_idx] = (1.0 - proj[i, 0] / w, 1.0 - proj[i, 1] / h)
            world_mp_21[lm_idx] = palm_180[i]

        solved = solve_rigid_palm_pnp(
            landmarks_norm_uv=lm_21,
            is_right=True,
            width=w,
            height=h,
            hfov_deg=hfov,
            camera_pitch_deg=pitch,
            mirrored_input=False,
            rotated_180_input=True,
            world_landmarks_mp=world_mp_21,
        )
        assert solved is not None
        est_pos, est_q, _, _, _ = solved
        assert float(np.linalg.norm(est_pos - gt_pos)) < 0.015
        assert math.degrees(quat_angle_rad(est_q, gt_q)) < 4.0
        recovered.append(est_pos)

    delta = recovered[1] - recovered[0]
    assert delta[0] > 0.07   # +X Right
    assert delta[1] > 0.15   # +Y Lift UP off desk
    assert delta[2] < -0.09  # -Z Forward toward monitor


def test_facial_matrix_478_maps_yaw_pitch_roll_cleanly() -> None:
    """Verify MediaPipe 478-pt facial_transformation_matrix maps left-yaw & down-pitch identically."""
    M = np.array(
        [
            [0.935, 0.010, -0.354, -1.39],
            [-0.043, 0.995, -0.086, 5.60],
            [0.352, 0.095, 0.931, -42.02],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    q = facial_matrix_to_world_rot(M, camera_pitch_deg=0.0, mirrored_input=True)
    R = quat_to_mat(q)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-5)
    gaze = R @ np.array([0.0, 0.0, -1.0])
    assert gaze[0] < -0.30, f"Expected left gaze (-X), got {gaze}"
    assert gaze[1] < -0.05, f"Expected slight down gaze (-Y), got {gaze}"
    assert gaze[2] < -0.85, f"Expected forward gaze (-Z), got {gaze}"
