"""3D geometry, right-handed OpenVR coordinate transforms, and quaternion math (w, x, y, z)."""

from __future__ import annotations

import math

import numpy as np

# Unmirrored OpenCV camera (+X left, +Y down, +Z toward user) -> OpenVR world (+X right, +Y up, +Z toward user)
# Proper SO(3) rotation (180 deg around Z), det = +1.
R_CAM_UNMIRRORED_TO_VR = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)


def camera_intrinsics(width: int, height: int, hfov_deg: float = 70.0) -> np.ndarray:
    """Build standard pinhole camera matrix K from image size and horizontal FOV."""
    fx = (width * 0.5) / math.tan(math.radians(hfov_deg) * 0.5)
    fy = fx
    cx = width * 0.5
    cy = height * 0.5
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_pitch_to_world_matrix(camera_pitch_deg: float) -> np.ndarray:
    """Convert camera-leveled VR coords to horizontal world coords.

    camera_pitch_deg < 0 means camera is tilted downward toward the user's chest.
    """
    return rot_x(-math.radians(camera_pitch_deg))


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out = q / n
    if out[0] < 0.0:
        out = -out
    return out


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul(quat_mul(q, qv), quat_conjugate(q))[1:]


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    half = 0.5 * angle_rad
    s = math.sin(half) / norm
    return quat_normalize(np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s]))


def quat_from_euler_yxz(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Right-handed OpenVR Euler (yaw around +Y, pitch around +X, roll around -Z/+Z)."""
    qy = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), yaw)
    qx = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), pitch)
    qz = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), roll)
    return quat_normalize(quat_mul(quat_mul(qy, qx), qz))


def euler_yxz_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """Extract (yaw_y, pitch_x, roll_z) in radians from a 3x3 rotation matrix R = Ry @ Rx @ Rz."""
    # R[1, 2] = -sin(pitch)
    sin_p = float(np.clip(-R[1, 2], -1.0, 1.0))
    pitch = math.asin(sin_p)
    if abs(sin_p) < 0.9999:
        yaw = math.atan2(R[0, 2], R[2, 2])
        roll = math.atan2(R[1, 0], R[1, 1])
    else:
        yaw = math.atan2(-R[2, 0], R[0, 0])
        roll = 0.0
    return yaw, pitch, roll


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert proper 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    R = np.asarray(R, dtype=np.float64)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit quaternions."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize(q0 + alpha * (q1 - q0))
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.cos(theta) - dot * math.sin(theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return quat_normalize(s0 * q0 + s1 * q1)


def quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    """Shortest geodesic angle in radians between two quaternions."""
    dot = abs(float(np.dot(quat_normalize(q0), quat_normalize(q1))))
    return 2.0 * math.acos(min(1.0, max(0.0, dot)))


def quat_angular_velocity(q_prev: np.ndarray, q_curr: np.ndarray, dt: float) -> np.ndarray:
    """Compute world-space angular velocity vector (rad/s) from q_prev -> q_curr."""
    if dt <= 1e-6:
        return np.zeros(3, dtype=np.float64)
    dq = quat_mul(quat_normalize(q_curr), quat_conjugate(quat_normalize(q_prev)))
    if dq[0] < 0.0:
        dq = -dq
    sin_half = float(np.linalg.norm(dq[1:]))
    if sin_half < 1e-8:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, float(dq[0]))
    axis = dq[1:] / sin_half
    return axis * (angle / dt)


def kabsch_rotation(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute optimal proper SO(3) rotation R such that R @ src_pts.T ~= dst_pts.T."""
    src_c = src_pts - np.mean(src_pts, axis=0, keepdims=True)
    dst_c = dst_pts - np.mean(dst_pts, axis=0, keepdims=True)
    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    return (Vt.T @ D @ U.T).astype(np.float64)
