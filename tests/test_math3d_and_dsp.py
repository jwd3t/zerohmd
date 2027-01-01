"""Unit tests for 3D coordinate math, SO(3) quaternions, One Euro filters, and Kalman occlusion."""

from __future__ import annotations

import math

import numpy as np
from freehands.dsp.kalman_hand import HandKalmanFilter
from freehands.dsp.one_euro import OneEuroQuat, OneEuroVec3
from freehands.tracking.math3d import (
    R_CAM_UNMIRRORED_TO_VR,
    euler_yxz_from_matrix,
    mat_to_quat,
    quat_angle_rad,
    quat_angular_velocity,
    quat_from_axis_angle,
    quat_from_euler_yxz,
    quat_mul,
    quat_slerp,
    quat_to_mat,
)


def test_camera_to_vr_rotation_is_proper_so3() -> None:
    det = float(np.linalg.det(R_CAM_UNMIRRORED_TO_VR))
    assert math.isclose(det, 1.0, abs_tol=1e-9)
    assert np.allclose(R_CAM_UNMIRRORED_TO_VR.T @ R_CAM_UNMIRRORED_TO_VR, np.eye(3))


def test_quaternion_matrix_and_euler_roundtrip() -> None:
    q = quat_from_euler_yxz(math.radians(35.0), math.radians(-22.0), math.radians(14.0))
    R = quat_to_mat(q)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-9)
    q2 = mat_to_quat(R)
    assert quat_angle_rad(q, q2) < 1e-6
    yaw, pitch, roll = euler_yxz_from_matrix(R)
    assert math.isclose(math.degrees(yaw), 35.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(pitch), -22.0, abs_tol=1e-4)
    assert math.isclose(math.degrees(roll), 14.0, abs_tol=1e-4)


def test_quaternion_slerp_and_angular_velocity() -> None:
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(90.0))
    q_mid = quat_slerp(q0, q1, 0.5)
    assert math.isclose(math.degrees(quat_angle_rad(q0, q_mid)), 45.0, abs_tol=1e-4)

    dt = 0.05
    omega = quat_angular_velocity(q0, q1, dt)
    assert math.isclose(omega[1], math.radians(90.0) / dt, rel_tol=1e-5)


def test_one_euro_vec3_attenuates_jitter_and_tracks_fast_motion() -> None:
    rng = np.random.default_rng(42)
    f = OneEuroVec3(min_cutoff=1.2, beta=6.5, d_cutoff=1.0)
    raw_errs = []
    filt_errs = []
    # Stationary noisy target
    for i in range(120):
        t = i / 60.0
        noise = rng.normal(0.0, 0.015, size=3)
        out = f.update(noise, t)
        if i >= 30:
            raw_errs.append(float(np.linalg.norm(noise)))
            filt_errs.append(float(np.linalg.norm(out)))
    # Jitter reduced substantially (>60% reduction)
    assert np.mean(filt_errs) < np.mean(raw_errs) * 0.40

    # Fast ramp: verify low lag (<20 ms)
    f.reset()
    speed = 1.5  # m/s
    for i in range(60):
        t = i / 60.0
        target = np.array([speed * t, 0.0, 0.0])
        out = f.update(target, t)
    lag_s = (speed * (59 / 60.0) - out[0]) / speed
    assert lag_s < 0.020


def test_one_euro_quat_smooths_rotations() -> None:
    rng = np.random.default_rng(7)
    fq = OneEuroQuat(min_cutoff=1.5, beta=2.0)
    base = quat_from_euler_yxz(0.3, -0.2, 0.1)
    raw_ang = []
    filt_ang = []
    for i in range(100):
        t = i / 60.0
        jitter = quat_from_euler_yxz(*rng.normal(0.0, 0.04, size=3))
        noisy = quat_mul(base, jitter)
        out = fq.update(noisy, t)
        if i >= 20:
            raw_ang.append(quat_angle_rad(base, noisy))
            filt_ang.append(quat_angle_rad(base, out))
    assert np.mean(filt_ang) < np.mean(raw_ang) * 0.50


def test_kalman_occlusion_never_teleports_to_origin_and_supports_depth_z() -> None:
    rest = np.array([0.24, 1.31, -0.36])
    kf = HandKalmanFilter(rest_pos=rest, occlusion_predict_s=0.15, occlusion_park_s=0.50)

    # Track moving hand for 0.5s
    t = 0.0
    for i in range(30):
        t = i / 60.0
        pos = np.array([0.30, 1.40, -0.45 - 0.15 * t])
        out = kf.update(t, pos, confidence=0.95)
    assert not out.is_occluded

    # Depth-Anything-V2 Z override (sigma = 1.5 cm -> variance = 0.000225 m^2) pulls Z smoothly
    z_before = out.pos[2]
    out_ai = kf.update(t + 1 / 60.0, out.pos, confidence=0.7, depth_z_override=(z_before - 0.08, 0.015**2))
    assert out_ai.pos[2] < z_before - 0.012

    # Lose tracking for 1.5 seconds -> must coast then smoothly approach rest_pos, never (0,0,0)
    last_pos = out_ai.pos
    for j in range(1, 90):
        tj = t + (j + 1) / 60.0
        occ = kf.update(tj, None)
        assert occ.is_occluded
        assert float(np.linalg.norm(occ.pos)) > 0.5  # Never jumps to (0, 0, 0)
        assert float(np.linalg.norm(occ.pos - last_pos)) < 0.05  # Continuous smooth motion
        last_pos = occ.pos

    # After 1.5s occluded, parked close to ergonomic rest_pos
    assert float(np.linalg.norm(last_pos - rest)) < 0.06
