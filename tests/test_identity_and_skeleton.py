"""Tests for anti-crossing 3D hand identity tracking and 31-bone OpenVR skeletal solver."""

from __future__ import annotations

import math

import numpy as np
from freehands.tracking.hand_tracker import HandDetection
from freehands.tracking.identity_tracker import HandIdentityTracker
from freehands.tracking.skeleton_solver import (
    BONE_COUNT,
    FINGER_LANDMARK_CHAINS,
    compute_finger_curls_and_splays,
    finger_curl_scalar,
    solve_openvr_31_bones,
)


def _dummy_det(label: str, pos: np.ndarray, score: float = 0.95) -> HandDetection:
    return HandDetection(
        handedness_label=label,
        handedness_score=score,
        pos_world=pos.copy(),
        rot_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        wrist_uv=(0.5, 0.5),
        z_cam_m=float(pos[2]),
        reproj_error_px=1.0,
        palm_facing_ratio=0.9,
        landmarks_2d=np.zeros((21, 2)),
        world_landmarks_m=np.zeros((21, 3)),
    )


def test_identity_tracker_prevents_left_right_swap_during_crossing() -> None:
    tracker = HandIdentityTracker()

    # Left hand moves from x=-0.30 -> +0.20, Right hand moves from x=+0.30 -> -0.20 (crossing!)
    for i in range(60):
        t = i / 60.0
        true_l = np.array([-0.30 + 0.50 * (i / 59.0), -0.10, 0.50])
        true_r = np.array([0.30 - 0.50 * (i / 59.0), -0.12, 0.56])

        # Deliberately corrupt MediaPipe labels right at the crossing zone (frames 24..36)!
        if 24 <= i <= 36:
            det_l = _dummy_det("Right", true_l, score=0.72)  # Mislabelled!
            det_r = _dummy_det("Left", true_r, score=0.72)   # Mislabelled!
        else:
            det_l = _dummy_det("Left", true_l, score=0.95)
            det_r = _dummy_det("Right", true_r, score=0.95)

        # Feed in reversed list order to prove tracker doesn't depend on detection ordering
        assigned_l, assigned_r = tracker.assign([det_r, det_l], t)
        assert assigned_l is not None and assigned_r is not None
        assert float(np.linalg.norm(assigned_l.pos_world - true_l)) < 1e-6, f"Swapped at frame {i}"
        assert float(np.linalg.norm(assigned_r.pos_world - true_r)) < 1e-6, f"Swapped at frame {i}"


def _make_hand_landmarks(closed_fingers: set[str], is_right: bool = True) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float64)
    sign = 1.0 if is_right else -1.0
    xs = {"thumb": -0.04, "index": -0.03, "middle": -0.005, "ring": 0.018, "pinky": 0.038}
    for name, (j0, j1, j2, j3) in FINGER_LANDMARK_CHAINS.items():
        x = xs[name] * sign
        lm[j0] = [x, 0.085, 0.0]
        if name in closed_fingers:
            # Bent inward toward palm (-Z) and downward (-Y)
            lm[j1] = [x, 0.105, -0.030]
            lm[j2] = [x, 0.080, -0.048]
            lm[j3] = [x, 0.055, -0.025]
        else:
            lm[j1] = [x, 0.125, 0.0]
            lm[j2] = [x, 0.155, 0.0]
            lm[j3] = [x, 0.180, 0.0]
    return lm


def test_openvr_31_bone_skeleton_validity_and_curl_response() -> None:
    open_lm = _make_hand_landmarks(set(), is_right=True)
    fist_lm = _make_hand_landmarks({"index", "middle", "ring", "pinky"}, is_right=True)

    open_bones = solve_openvr_31_bones(open_lm, is_right=True)
    fist_bones = solve_openvr_31_bones(fist_lm, is_right=True)
    assert len(open_bones) == BONE_COUNT == 31
    assert len(fist_bones) == BONE_COUNT == 31

    for bones in (open_bones, fist_bones):
        for pos, rot in bones:
            assert len(pos) == 3 and len(rot) == 4
            assert all(math.isfinite(v) for v in pos)
            assert all(math.isfinite(v) for v in rot)
            q_norm = math.sqrt(sum(c * c for c in rot))
            assert math.isclose(q_norm, 1.0, abs_tol=1e-5)

    curls_open, _ = compute_finger_curls_and_splays(open_lm, is_right=True)
    curls_fist, _ = compute_finger_curls_and_splays(fist_lm, is_right=True)
    for finger in ("index", "middle", "ring", "pinky"):
        assert finger_curl_scalar(curls_open[finger]) < 0.15
        assert finger_curl_scalar(curls_fist[finger]) > 0.75


def test_identity_tracker_self_heals_persistent_swap_when_separated() -> None:
    tracker = HandIdentityTracker()
    pos_l = np.array([-0.24, -0.15, 0.50])
    pos_r = np.array([0.24, -0.15, 0.50])

    # Cold-start with inverted labels (simulating live mode-switch glitch)
    l0, r0 = tracker.assign([_dummy_det("Right", pos_l, 0.95), _dummy_det("Left", pos_r, 0.95)], 0.0)
    assert l0 is not None and r0 is not None
    assert float(np.linalg.norm(l0.pos_world - pos_r)) < 1e-6

    # Now feed consistent high-confidence true labels while hands are >16cm apart
    for i in range(1, 20):
        t = i / 30.0
        l_det, r_det = tracker.assign(
            [_dummy_det("Left", pos_l, 0.96), _dummy_det("Right", pos_r, 0.96)],
            t,
        )
    assert l_det is not None and r_det is not None
    assert float(np.linalg.norm(l_det.pos_world - pos_l)) < 1e-6
    assert float(np.linalg.norm(r_det.pos_world - pos_r)) < 1e-6


def test_signed_sagittal_flexion_ignores_splay_and_hyperextension() -> None:
    # Wide lateral splay + slight dorsal hyperextension (+Z) must read as open (curl ~ 0)
    lm = _make_hand_landmarks(set(), is_right=True)
    # Splay index strongly outward (-X) and hyperextend backward (+Z)
    lm[6] = [-0.048, 0.120, 0.008]
    lm[7] = [-0.062, 0.150, 0.016]
    lm[8] = [-0.074, 0.175, 0.022]
    curls, _ = compute_finger_curls_and_splays(lm, is_right=True)
    assert finger_curl_scalar(curls["index"]) < 0.05
