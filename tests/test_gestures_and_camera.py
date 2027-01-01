"""Tests for Schmitt-trigger hysteresis, Aerial Joystick, TrackIR curves, and head/hand decoupling."""

from __future__ import annotations

import math

import numpy as np
from zerohmd.config.models import CalibrationConfig, CameraCurveConfig, GestureConfig
from zerohmd.control.camera_curves import HeadCameraController, apply_nonlinear_curve
from zerohmd.control.gesture_engine import AerialJoystick, HandGestureEngine, SchmittTrigger
from zerohmd.control.pipeline import map_desk_hand_to_vr, map_hand_ergonomic_to_vr
from zerohmd.tracking.math3d import quat_from_euler_yxz, quat_rotate_vec
from zerohmd.tracking.skeleton_solver import FINGER_LANDMARK_CHAINS


def test_schmitt_trigger_blocks_jitter_oscillation() -> None:
    st = SchmittTrigger(press_threshold=0.76, release_threshold=0.56)
    assert not st.update(0.70)
    assert st.update(0.80)
    # Noisy oscillation in deadband [0.60..0.74] MUST stay pressed
    for v in (0.72, 0.62, 0.68, 0.58, 0.70):
        assert st.update(v) is True
    # Dropping below release_threshold releases cleanly
    assert st.update(0.50) is False
    # Rising back into deadband [0.60..0.74] MUST stay released
    for v in (0.60, 0.72, 0.65, 0.74):
        assert st.update(v) is False


def test_aerial_joystick_forward_and_strafe_mapping() -> None:
    joy = AerialJoystick(radius_m=0.08, deadzone=0.15)
    origin = np.array([-0.24, 1.30, -0.36])

    # Engage anchor -> output starts at (0, 0)
    assert joy.update(True, origin) == (0.0, 0.0)
    assert joy.active

    # Push hand forward (-Z in OpenVR) by 8 cm -> +1.0 thumbstick_y (walk forward)
    sx, sy = joy.update(True, origin + np.array([0.0, 0.0, -0.08]))
    assert abs(sx) < 1e-6 and math.isclose(sy, 1.0, abs_tol=1e-5)

    # Move hand right (+X) by 8 cm -> +1.0 thumbstick_x
    sx, sy = joy.update(True, origin + np.array([0.08, 0.0, 0.0]))
    assert math.isclose(sx, 1.0, abs_tol=1e-5) and abs(sy) < 1e-6

    # Release -> resets cleanly
    assert joy.update(False, origin) == (0.0, 0.0)
    assert not joy.active


def _make_gesture_hand(
    pinch_tip: int | None = None,
    fist: bool = False,
    index_bent: bool = False,
) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float64)
    # Realistic thumb geometry splayed outward from palm (well clear of index tip when open)
    lm[1] = [-0.036, 0.028, -0.010]
    lm[2] = [-0.056, 0.055, -0.010]
    lm[3] = [-0.072, 0.080, -0.010]
    lm[4] = [-0.085, 0.102, -0.010]

    xs = {"index": -0.030, "middle": -0.005, "ring": 0.018, "pinky": 0.038}
    for name, x in xs.items():
        j0, j1, j2, j3 = FINGER_LANDMARK_CHAINS[name]
        lm[j0] = [x, 0.090, 0.0]
        bend = (fist and name in ("middle", "ring", "pinky")) or (index_bent and name == "index")
        if bend:
            lm[j1] = [x, 0.105, -0.035]
            lm[j2] = [x, 0.075, -0.052]
            lm[j3] = [x, 0.050, -0.020]
        else:
            lm[j1] = [x, 0.130, 0.0]
            lm[j2] = [x, 0.160, 0.0]
            lm[j3] = [x, 0.185, 0.0]
    if pinch_tip is not None:
        # Bring thumb tip (4) right onto target fingertip
        lm[4] = lm[pinch_tip] + np.array([0.003, 0.0, 0.0])
    return lm


def test_gesture_engine_gun_trigger_and_right_snap_turn() -> None:
    eng = HandGestureEngine(is_right=True, config=GestureConfig(), aerial_joystick_enabled=True)
    pos = np.array([0.24, 1.30, -0.36])

    # Fist grip engages Grip without misfiring Trigger
    out_grip = eng.update(_make_gesture_hand(fist=True, index_bent=False), pos, t=1.0)
    assert out_grip.grip_engaged is True
    assert out_grip.trigger_clicked is False

    # Pulling index finger while holding Grip fires gun-trigger cleanly
    out_fire = eng.update(_make_gesture_hand(fist=True, index_bent=True), pos, t=1.1)
    assert out_fire.grip_engaged is True
    assert out_fire.trigger_clicked is True

    # Open hand + Thumb-Ring pinch activates Aerial Joystick and fires Right Snap-Turn on deflection
    ring_pinch = _make_gesture_hand(pinch_tip=16)
    out_anc = eng.update(ring_pinch, pos, t=2.0)
    assert out_anc.joystick_active is True
    out_snap = eng.update(ring_pinch, pos + np.array([0.075, 0.0, 0.0]), t=2.1)
    assert out_snap.snap_turn_event == 1
    # Staying deflected must NOT repeatedly fire Snap-Turn until recentered
    out_hold = eng.update(ring_pinch, pos + np.array([0.075, 0.0, 0.0]), t=2.2)
    assert out_hold.snap_turn_event == 0


def test_trackir_curve_and_head_hand_decoupling() -> None:
    # Deadzone check
    assert apply_nonlinear_curve(2.5, deadzone_deg=3.0, max_phys_deg=28.0, max_vr_deg=105.0, exponent=1.45) == 0.0
    # Full physical turn amplifies to 105 deg
    assert math.isclose(
        apply_nonlinear_curve(28.0, deadzone_deg=3.0, max_phys_deg=28.0, max_vr_deg=105.0, exponent=1.45),
        105.0,
        abs_tol=1e-6,
    )

    cal = CalibrationConfig(head_neutral_pos=(0.0, 0.0, 0.72), head_neutral_rot_wxyz=(1.0, 0.0, 0.0, 0.0))
    ctrl = HeadCameraController(cal, CameraCurveConfig())

    # Turn head 20 deg physically -> VR yaw amplifies, BUT hand playspace transform MUST NOT move!
    hand_local = np.array([0.25, 1.30, -0.40])
    hand_rot = np.array([1.0, 0.0, 0.0, 0.0])
    h_before, _ = ctrl.transform_hand_to_playspace(hand_local, hand_rot)

    head_turned = quat_from_euler_yxz(math.radians(20.0), 0.0, 0.0)
    hmd_out = ctrl.update(np.array([0.0, 0.0, 0.72]), head_turned, t=1.0)
    assert hmd_out.vr_yaw_deg > 45.0

    h_after_head_turn, _ = ctrl.transform_hand_to_playspace(hand_local, hand_rot)
    assert np.allclose(h_before, h_after_head_turn, atol=1e-9)

    # Explicit Snap-Turn 45 deg rotates BOTH playspace_yaw and hands coherently!
    ctrl.snap_turn(1)
    assert math.isclose(math.degrees(ctrl.playspace_yaw_rad), -45.0, abs_tol=1e-5)
    h_after_snap, _ = ctrl.transform_hand_to_playspace(hand_local, hand_rot)
    assert not np.allclose(h_before, h_after_snap, atol=1e-2)


def test_face_anchored_hand_distance_is_chair_invariant_and_tracks_reach() -> None:
    neutral_rel_r = np.array([0.22, -0.22, -0.20])
    vr_head_pos = np.array([0.0, 1.65, 0.0])
    vr_offset = (0.24, -0.32, -0.34)
    ws_scale = (1.5, 1.5, 1.5)

    # 1. Sitting at 0.72 m vs leaning 0.20 m further back (0.92 m) with same hand-to-face offset
    head_close = np.array([0.0, 0.0, 0.72])
    hand_close = head_close + neutral_rel_r
    head_far = np.array([0.12, -0.05, 0.92])
    hand_far = head_far + neutral_rel_r

    vr_a = map_hand_ergonomic_to_vr(
        hand_close, head_close, neutral_rel_r, vr_head_pos, vr_offset, ws_scale, is_right=True
    )
    vr_b = map_hand_ergonomic_to_vr(
        hand_far, head_far, neutral_rel_r, vr_head_pos, vr_offset, ws_scale, is_right=True
    )
    # Relative to VR head, hand distance stays 100% invariant when chair/body moves!
    assert np.allclose(vr_a, vr_b, atol=1e-9)

    # 2. Extending hand 18 cm forward toward monitor (smaller camera Z relative to face) extends VR hand forward (-Z)
    hand_reach = head_close + neutral_rel_r + np.array([0.0, 0.0, -0.18])
    vr_reach = map_hand_ergonomic_to_vr(
        hand_reach, head_close, neutral_rel_r, vr_head_pos, vr_offset, ws_scale, is_right=True
    )
    assert vr_reach[2] < vr_a[2] - 0.25

    # 3. Bringing hand back up next to cheek brings VR hand up toward VR face
    hand_cheek = head_close + np.array([0.12, 0.0, -0.04])
    vr_cheek = map_hand_ergonomic_to_vr(
        hand_cheek, head_close, neutral_rel_r, vr_head_pos, vr_offset, ws_scale, is_right=True
    )
    assert vr_cheek[1] > vr_a[1] + 0.25
    assert vr_cheek[2] > vr_a[2] + 0.20


def test_desk_mode_mouse_look_crouch_and_hand_mapping() -> None:
    cal = CalibrationConfig()
    ctrl = HeadCameraController(cal, CameraCurveConfig(mouse_sensitivity_deg_per_px=0.25, crouch_drop_m=0.40))

    # Move mouse right (+100 px -> -25 deg yaw) and up (-60 px -> +15 deg pitch)
    out = ctrl.update_mouse_desk(mouse_dx=100.0, mouse_dy=-60.0, crouch_held=False, t=1.0)
    gaze = quat_rotate_vec(out.rot_vr_wxyz, np.array([0.0, 0.0, -1.0]))
    assert gaze[0] > 0.35, f"Mouse right must look +X right, got {gaze}"
    assert gaze[1] > 0.20, f"Mouse up must look +Y up, got {gaze}"
    assert math.isclose(out.pos_vr[1], cal.vr_eye_height_m, abs_tol=1e-3)

    # Holding crouch smoothly lowers eye height
    t = 1.0
    for _ in range(30):
        t += 1.0 / 60.0
        out = ctrl.update_mouse_desk(0.0, 0.0, crouch_held=True, t=t)
    assert out.pos_vr[1] < cal.vr_eye_height_m - 0.30

    # Lifting hand 15 cm off desk & sliding 12 cm forward moves VR hand up (+Y) and forward (-Z)
    desk_neutral = np.array([0.18, -0.58, 0.08])
    vr_rest = map_desk_hand_to_vr(desk_neutral, desk_neutral, out.pos_local, cal.vr_hand_neutral_offset, (1.7, 2.2, 1.8), True)
    vr_act = map_desk_hand_to_vr(
        desk_neutral + np.array([0.10, 0.15, -0.12]),
        desk_neutral,
        out.pos_local,
        cal.vr_hand_neutral_offset,
        (1.7, 2.2, 1.8),
        True,
    )
    assert vr_act[0] > vr_rest[0] + 0.15
    assert vr_act[1] > vr_rest[1] + 0.30
    assert vr_act[2] < vr_rest[2] - 0.20


def test_head_camera_pos_deadzone_eliminates_idle_parkinson_jitter() -> None:
    cal = CalibrationConfig(head_neutral_pos=(0.0, 0.0, 0.70))
    ctrl = HeadCameraController(cal, CameraCurveConfig(deadzone_deg=3.0))

    # Inject alternating +/-5 mm position tremor and +/-1.5 deg rotation tremor (typical webcam idle noise)
    poses = []
    vel_norms = []
    ang_norms = []
    for i in range(40):
        sign = 1.0 if (i % 2 == 0) else -1.0
        pos = np.array([0.005 * sign, 0.005 * sign, 0.70 + 0.008 * sign], dtype=np.float64)
        rot = quat_from_euler_yxz(math.radians(1.5 * sign), math.radians(1.2 * sign), 0.0)
        out = ctrl.update(pos, rot, t=i / 30.0)
        poses.append(out.pos_vr.copy())
        vel_norms.append(float(np.linalg.norm(out.vel_vr)))
        ang_norms.append(float(np.linalg.norm(out.ang_vel_vr)))

    pos_std = np.std(np.stack(poses[5:]), axis=0)
    assert float(np.max(pos_std)) < 1e-6, f"Idle micro-tremor leaked through deadzone: {pos_std}"
    assert max(vel_norms[5:]) == 0.0
    assert max(ang_norms[5:]) == 0.0
