"""31-Bone OpenVR Skeletal Hand Solver converting 21 MediaPipe 3D landmarks -> VRBoneTransform_t."""

from __future__ import annotations

import math

import numpy as np

from freehands.tracking.math3d import (
    quat_from_axis_angle,
    quat_from_euler_yxz,
    quat_mul,
    quat_normalize,
)

# OpenVR standard 31-bone indices (openvr_driver.h HandSkeletonBone)
BONE_ROOT = 0
BONE_WRIST = 1
BONE_THUMB0 = 2
BONE_INDEX0 = 6
BONE_MIDDLE0 = 11
BONE_RING0 = 16
BONE_PINKY0 = 21
BONE_AUX_THUMB = 26
BONE_COUNT = 31

# MediaPipe 21-landmark chains per finger: (MCP/CMC, PIP/MCP, DIP/IP, TIP)
FINGER_LANDMARK_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# Anatomical bone lengths (meters) for parent-relative offsets in OpenVR skeleton
_FINGER_BASE_OFFSETS_RIGHT = {
    "thumb": np.array([-0.022, 0.024, -0.010], dtype=np.float64),
    "index": np.array([-0.028, 0.088, 0.000], dtype=np.float64),
    "middle": np.array([-0.006, 0.092, 0.000], dtype=np.float64),
    "ring": np.array([0.015, 0.087, 0.003], dtype=np.float64),
    "pinky": np.array([0.035, 0.077, 0.006], dtype=np.float64),
}
_FINGER_SEGMENT_LENGTHS = {
    "thumb": (0.034, 0.028, 0.024),
    "index": (0.038, 0.024, 0.018),
    "middle": (0.042, 0.026, 0.019),
    "ring": (0.039, 0.025, 0.018),
    "pinky": (0.032, 0.020, 0.016),
}


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(cos_a)


def _signed_sagittal_flexion(
    v_prev: np.ndarray,
    v_next: np.ndarray,
    palm_up: np.ndarray,
    palm_face: np.ndarray,
) -> float:
    """Signed flexion angle (rad) in the palm sagittal plane (palm_up, palm_face).

    Positive when `v_next` bends toward `palm_face` (closing toward palm); negative when
    hyperextended backward. Eliminates false curl caused by lateral finger splay or flat-desk
    backward extension!
    """
    au = float(np.dot(v_prev, palm_up))
    ap = float(np.dot(v_prev, palm_face))
    bu = float(np.dot(v_next, palm_up))
    bp = float(np.dot(v_next, palm_face))
    na = math.hypot(au, ap)
    nb = math.hypot(bu, bp)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    cross_2d = (au * bp - ap * bu) / (na * nb)
    dot_2d = (au * bu + ap * bp) / (na * nb)
    return math.atan2(cross_2d, dot_2d)


def compute_finger_curls_and_splays(
    landmarks_3d: np.ndarray,
    is_right: bool,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, float]]:
    """Extract per-joint flexion angles (rad) and metacarpal splay (rad) for all 5 fingers."""
    wrist = landmarks_3d[0]
    palm_up = landmarks_3d[9] - wrist
    palm_up_n = palm_up / max(1e-6, float(np.linalg.norm(palm_up)))
    palm_side_raw = landmarks_3d[17] - landmarks_3d[5]
    palm_side = palm_side_raw - np.dot(palm_side_raw, palm_up_n) * palm_up_n
    palm_side_n = palm_side / max(1e-6, float(np.linalg.norm(palm_side)))
    if not is_right:
        palm_side_n = -palm_side_n

    # Right-handed palm face normal (-Z in local hand frame): cross(+Y, +X) = -Z
    palm_face_raw = np.cross(palm_up_n, palm_side_n)
    palm_face_n = palm_face_raw / max(1e-6, float(np.linalg.norm(palm_face_raw)))

    curls: dict[str, tuple[float, float, float]] = {}
    splays: dict[str, float] = {}

    for name, (j0, j1, j2, j3) in FINGER_LANDMARK_CHAINS.items():
        v_base = landmarks_3d[j0] - wrist
        v1 = landmarks_3d[j1] - landmarks_3d[j0]
        v2 = landmarks_3d[j2] - landmarks_3d[j1]
        v3 = landmarks_3d[j3] - landmarks_3d[j2]

        # Joint flexion angles clamped to human anatomical ranges (radians)
        if name == "thumb":
            c0 = float(np.clip((_angle_between(v_base, v1) - 0.14) * 1.15, 0.0, 1.15))
            c1 = float(np.clip((_angle_between(v1, v2) - 0.14) * 1.15, 0.0, 1.35))
            c2 = float(np.clip((_angle_between(v2, v3) - 0.12) * 1.15, 0.0, 1.45))
        else:
            # Signed sagittal-plane flexion removes splay & hyperextension false curls
            # Subtract slight resting MediaPipe arch deadzone and remap smoothly
            raw0 = _signed_sagittal_flexion(palm_up_n, v1, palm_up_n, palm_face_n)
            raw1 = _signed_sagittal_flexion(v1, v2, palm_up_n, palm_face_n)
            raw2 = _signed_sagittal_flexion(v2, v3, palm_up_n, palm_face_n)
            c0 = float(np.clip((raw0 - 0.22) * 1.28, 0.0, 1.55))
            c1 = float(np.clip((raw1 - 0.22) * 1.28, 0.0, 1.85))
            c2 = float(np.clip((raw2 - 0.18) * 1.28, 0.0, 1.40))
        curls[name] = (c0, c1, c2)

        # Lateral splay relative to palm plane
        v1_n = v1 / max(1e-6, float(np.linalg.norm(v1)))
        lateral = float(np.clip(np.dot(v1_n, palm_side_n), -0.6, 0.6))
        splays[name] = math.asin(lateral) * 0.65

    return curls, splays


def finger_curl_scalar(curls: tuple[float, float, float]) -> float:
    """Summarize 3-joint flexion tuple (rad) into normalized [0.0 open, 1.0 closed] curl."""
    total = curls[0] * 0.35 + curls[1] * 0.45 + curls[2] * 0.20
    return float(np.clip((total - 0.06) / 1.05, 0.0, 1.0))


def solve_openvr_31_bones(
    landmarks_3d: np.ndarray,
    is_right: bool,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Generate all 31 OpenVR parent-relative VRBoneTransform_t poses (pos_xyz, rot_wxyz)."""
    curls, splays = compute_finger_curls_and_splays(landmarks_3d, is_right=is_right)
    sign = 1.0 if is_right else -1.0
    ident_q = (1.0, 0.0, 0.0, 0.0)

    bones: list[tuple[tuple[float, float, float], tuple[float, float, float, float]]] = [
        ((0.0, 0.0, 0.0), ident_q) for _ in range(BONE_COUNT)
    ]

    # 0: Root (identity at controller raw pose)
    bones[BONE_ROOT] = ((0.0, 0.0, 0.0), ident_q)
    # 1: Wrist offset slightly along forearm anchor
    bones[BONE_WRIST] = ((0.0, 0.0, 0.0), ident_q)

    # 2..5: Thumb (4 bones: Thumb0..Thumb3)
    t_off = _FINGER_BASE_OFFSETS_RIGHT["thumb"].copy()
    t_off[0] *= sign
    tc0, tc1, tc2 = curls["thumb"]
    t_splay = splays["thumb"]
    t_lens = _FINGER_SEGMENT_LENGTHS["thumb"]
    q_t0 = quat_from_euler_yxz(sign * (0.45 + t_splay * 0.5), -tc0 * 0.75, sign * 0.35)
    q_t1 = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -tc1)
    q_t2 = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -tc2)
    bones[BONE_THUMB0 + 0] = (tuple(t_off.tolist()), tuple(q_t0.tolist()))
    bones[BONE_THUMB0 + 1] = ((0.0, t_lens[0], 0.0), tuple(q_t1.tolist()))
    bones[BONE_THUMB0 + 2] = ((0.0, t_lens[1], 0.0), tuple(q_t2.tolist()))
    bones[BONE_THUMB0 + 3] = ((0.0, t_lens[2], 0.0), ident_q)

    # Four main fingers (5 bones each: metacarpal0, proximal1, middle2, distal3, tip4)
    finger_order = [
        ("index", BONE_INDEX0),
        ("middle", BONE_MIDDLE0),
        ("ring", BONE_RING0),
        ("pinky", BONE_PINKY0),
    ]
    for name, base_idx in finger_order:
        off = _FINGER_BASE_OFFSETS_RIGHT[name].copy()
        off[0] *= sign
        c0, c1, c2 = curls[name]
        sp = splays[name]
        l0, l1, l2 = _FINGER_SEGMENT_LENGTHS[name]

        # Metacarpal root (small static palm offset)
        bones[base_idx + 0] = ((float(off[0] * 0.35), float(off[1] * 0.35), float(off[2])), ident_q)
        # Proximal (knuckle MCP: curl + splay)
        q_prox = quat_normalize(
            quat_mul(
                quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), -sp * sign),
                quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -c0),
            )
        )
        bones[base_idx + 1] = ((float(off[0] * 0.65), float(off[1] * 0.65), 0.0), tuple(q_prox.tolist()))
        # Middle phalanx (PIP)
        q_mid = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -c1)
        bones[base_idx + 2] = ((0.0, l0, 0.0), tuple(q_mid.tolist()))
        # Distal phalanx (DIP)
        q_dist = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), -c2)
        bones[base_idx + 3] = ((0.0, l1, 0.0), tuple(q_dist.tolist()))
        # Fingertip
        bones[base_idx + 4] = ((0.0, l2, 0.0), ident_q)

    # 26..30: Aux bones (world-space-style helper anchors relative to Root)
    for aux_i, name in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        tip_idx = FINGER_LANDMARK_CHAINS[name][3]
        rel = landmarks_3d[tip_idx] - landmarks_3d[0]
        bones[BONE_AUX_THUMB + aux_i] = ((float(rel[0]), float(rel[1]), float(rel[2])), ident_q)

    return bones


def default_open_hand_31_bones(is_right: bool) -> list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Generate a clean resting open hand skeleton when occluded or initializing."""
    lm = np.zeros((21, 3), dtype=np.float64)
    sign = 1.0 if is_right else -1.0
    xs = {"thumb": -0.04, "index": -0.03, "middle": -0.005, "ring": 0.018, "pinky": 0.038}
    for name, (j0, j1, j2, j3) in FINGER_LANDMARK_CHAINS.items():
        x = xs[name] * sign
        lm[j0] = [x, 0.08, 0.0]
        lm[j1] = [x, 0.12, 0.0]
        lm[j2] = [x, 0.15, 0.0]
        lm[j3] = [x, 0.17, 0.0]
    return solve_openvr_31_bones(lm, is_right=is_right)
