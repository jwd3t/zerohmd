"""Real-time MoCap orchestration pipeline connecting Webcam -> Trackers -> DSP -> Control -> SharedMem."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from zerohmd.capture.camera import CameraFrame, WebcamCapture
from zerohmd.capture.model_downloader import ensure_mediapipe_models
from zerohmd.config.models import AppConfig, ControlProfile
from zerohmd.config.profiles import get_builtin_profiles
from zerohmd.control.camera_curves import HeadCameraController
from zerohmd.control.gesture_engine import HandGestureEngine
from zerohmd.control.hybrid_input import HybridInputListener
from zerohmd.dsp.kalman_hand import HandKalmanFilter
from zerohmd.dsp.one_euro import OneEuroQuat, OneEuroVec3
from zerohmd.ipc.shm_writer import (
    ZH_BTN_THUMBSTICK_CLICK,
    ZH_FLAG_ACTIVE,
    ZH_FLAG_CALIBRATED,
    ZH_FLAG_OCULUS_PROFILE,
    ZH_FLAG_PAUSED,
    HapticPulse,
    ShmWriter,
)
from zerohmd.tracking.face_tracker import FaceTracker, FaceTrackingResult
from zerohmd.tracking.hand_tracker import HandDetection, HandTracker, clamp_to_arm_reach
from zerohmd.tracking.identity_tracker import HandIdentityTracker
from zerohmd.tracking.math3d import quat_angular_velocity
from zerohmd.tracking.pose_tracker import PoseTracker, empty_pose_result
from zerohmd.tracking.skeleton_solver import default_open_hand_31_bones, solve_openvr_31_bones


@dataclass(slots=True)
class HandSnapshot:
    pos_vr: np.ndarray
    rot_vr_wxyz: np.ndarray
    vel_vr: np.ndarray
    ang_vel_vr: np.ndarray
    raw_world_pos: np.ndarray | None
    wrist_uv: tuple[float, float] | None
    confidence: float
    occluded: bool
    near_fov_edge: bool
    trigger: float
    grip: float
    thumbstick_x: float
    thumbstick_y: float
    buttons_mask: int
    trigger_clicked: bool
    grip_engaged: bool
    joystick_active: bool
    joystick_anchor_vr: np.ndarray | None
    finger_curls: dict[str, float]
    finger_joints_rad: dict[str, tuple[float, float, float]]
    finger_splays_rad: dict[str, float]
    bones_31: list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]
    landmarks_2d: np.ndarray | None
    landmarks_3d_local: np.ndarray | None


@dataclass(slots=True)
class TrackingFrameSnapshot:
    preview_bgr: np.ndarray | None
    camera_fps: float
    pipeline_fps: float
    latency_ms: float
    paused: bool
    calibrated: bool
    profile_name: str
    mount_mode: str
    mouse_look_active: bool
    head_detected: bool
    head_pos_vr: np.ndarray
    head_rot_vr_wxyz: np.ndarray
    head_vel_vr: np.ndarray
    head_ang_vel_vr: np.ndarray
    head_raw_pos_world: np.ndarray
    head_raw_rot_wxyz: np.ndarray
    head_nose_uv: tuple[float, float]
    playspace_yaw_rad: float
    vr_yaw_deg: float
    vr_pitch_deg: float
    clutch_active: bool
    face_landmarks_2d: np.ndarray | None
    face_blendshapes: dict[str, float]
    left_hand: HandSnapshot
    right_hand: HandSnapshot
    pose_upper_body_2d: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    pose_left_elbow_pole: tuple[float, float, float] | None = None
    pose_right_elbow_pole: tuple[float, float, float] | None = None
    pose_shoulder_roll: float = 0.0
    depth_active: bool = False
    depth_ms: float = 0.0
    haptic_pulses: list[HapticPulse] = field(default_factory=list)


def map_hand_ergonomic_to_vr(
    raw_hand_world: np.ndarray,
    live_head_world: np.ndarray,
    neutral_hand_rel_head: np.ndarray,
    vr_head_pos_local: np.ndarray,
    vr_hand_neutral_offset: tuple[float, float, float],
    workspace_scale: tuple[float, float, float],
    is_right: bool,
    wrist_uv: tuple[float, float] | None = None,
    holster_edge_boost: bool = True,
) -> np.ndarray:
    """Anchor hand 3D distance dynamically to live face position + ergonomic offset & Workspace Scaling.

    Using (raw_hand_world - live_head_world) guarantees chair/lean invariance: sitting closer or
    further from the webcam preserves exact hand-to-face distance, while reaching toward the camera
    or pulling a hand up to your cheek matches VR space 1:1.
    """
    rel_to_face = raw_hand_world - live_head_world
    delta = rel_to_face - neutral_hand_rel_head
    sx, sy, sz = workspace_scale
    ox, oy, oz = vr_hand_neutral_offset
    anchor = vr_head_pos_local + np.array([ox if is_right else -ox, oy, oz], dtype=np.float64)
    vr_pos = anchor + np.array([delta[0] * sx, delta[1] * sy, delta[2] * sz], dtype=np.float64)

    # Edge-Aware Holster Boost: when hand drops near bottom camera frame edge (v > 0.80),
    # gently project downward toward VR waist/belt holster zone so players can grab magazines.
    if holster_edge_boost and wrist_uv is not None:
        v = wrist_uv[1]
        if v > 0.80:
            edge_t = float(np.clip((v - 0.80) / 0.18, 0.0, 1.0))
            vr_pos[1] -= 0.22 * edge_t
            vr_pos[2] += 0.12 * edge_t

    return vr_pos


def map_desk_hand_to_vr(
    raw_hand_world: np.ndarray,
    desk_neutral_world: np.ndarray,
    vr_head_pos_local: np.ndarray,
    vr_hand_neutral_offset: tuple[float, float, float],
    desk_workspace_scale: tuple[float, float, float],
    is_right: bool,
) -> np.ndarray:
    """Map Top-Down Desk 3D hand coords -> standing VR space relative to virtual head.

    On a desk-mounted top-down camera:
      +X_world = right across desk -> +X VR
      +Y_world = lifting hand UP off the desk -> +Y VR (scaled so ~18cm lift reaches eye height)
      -Z_world = sliding hand FORWARD toward monitor -> -Z VR
    """
    delta = raw_hand_world - desk_neutral_world
    sx, sy, sz = desk_workspace_scale
    ox, oy, oz = vr_hand_neutral_offset
    anchor = vr_head_pos_local + np.array([ox if is_right else -ox, oy, oz], dtype=np.float64)
    return anchor + np.array([delta[0] * sx, delta[1] * sy, delta[2] * sz], dtype=np.float64)


class TrackingPipeline:
    """Manages webcam capture, Face/Hand trackers, DSP, gestures, optional depth, and SHM publishing."""

    def __init__(
        self,
        config: AppConfig,
        models_dir: Path | None = None,
        on_snapshot: Callable[[TrackingFrameSnapshot], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self._models_dir = models_dir
        self._on_snapshot = on_snapshot
        self._on_status = on_status

        self._profiles: dict[str, ControlProfile] = get_builtin_profiles()
        self.profile: ControlProfile = self._profiles.get(
            config.active_profile,
            next(iter(self._profiles.values())),
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._paused = False

        self._camera = WebcamCapture(config.camera)
        self._shm = ShmWriter()
        is_desk = config.camera.mount_mode == "desk_topdown"
        self._hybrid = HybridInputListener(
            hybrid_locomotion_enabled=True if is_desk else self.profile.hybrid_keyboard_enabled,
            mouse_look_enabled=is_desk,
        )

        self._face_tracker: FaceTracker | None = None
        self._hand_tracker: HandTracker | None = None
        self._pose_tracker: PoseTracker | None = None
        self._depth_refiner = None  # Lazy-loaded when Depth-Anything-V2 enabled

        self._identity = HandIdentityTracker()
        self._head_ctrl = HeadCameraController(config.calibration, self.profile.camera_curve)

        ox, oy, oz = config.calibration.vr_hand_neutral_offset
        l_rest = np.array([-ox, config.calibration.vr_eye_height_m + oy, oz], dtype=np.float64)
        r_rest = np.array([ox, config.calibration.vr_eye_height_m + oy, oz], dtype=np.float64)

        dsp = self.profile.dsp
        self._kalman = [
            HandKalmanFilter(l_rest, occlusion_predict_s=dsp.occlusion_predict_s, occlusion_park_s=dsp.occlusion_park_s),
            HandKalmanFilter(r_rest, occlusion_predict_s=dsp.occlusion_predict_s, occlusion_park_s=dsp.occlusion_park_s),
        ]
        self._pos_euro = [
            OneEuroVec3(dsp.pos_min_cutoff, dsp.pos_beta, dsp.d_cutoff),
            OneEuroVec3(dsp.pos_min_cutoff, dsp.pos_beta, dsp.d_cutoff),
        ]
        self._rot_euro = [
            OneEuroQuat(dsp.rot_min_cutoff, dsp.rot_beta, dsp.d_cutoff),
            OneEuroQuat(dsp.rot_min_cutoff, dsp.rot_beta, dsp.d_cutoff),
        ]
        self._head_pos_euro = OneEuroVec3(dsp.head_pos_min_cutoff, dsp.head_pos_beta, dsp.d_cutoff)
        self._head_rot_euro = OneEuroQuat(dsp.head_rot_min_cutoff, dsp.head_rot_beta, dsp.d_cutoff)
        self._executor: ThreadPoolExecutor | None = None

        # In Desk Mode, WASD + Mouse handle locomotion/turning -> disable Aerial Joystick to prevent stray orbs
        aerial_on = False if is_desk else self.profile.aerial_joystick_enabled
        self._gestures = [
            HandGestureEngine(False, self.profile.gestures, aerial_on),
            HandGestureEngine(True, self.profile.gestures, aerial_on),
        ]
        self._prev_hand_rot_local = [np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])]
        self._prev_hand_rot_vr = [np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])]
        self._prev_bones = [default_open_hand_31_bones(False), default_open_hand_31_bones(True)]
        self._latest_snapshot: TrackingFrameSnapshot | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def latest_snapshot(self) -> TrackingFrameSnapshot | None:
        with self._lock:
            return self._latest_snapshot

    def set_profile(self, profile_name: str) -> None:
        if profile_name not in self._profiles:
            return
        with self._lock:
            self.config.active_profile = profile_name
            self.profile = self._profiles[profile_name]
            self._head_ctrl.curve = self.profile.camera_curve
            is_desk = self.config.camera.mount_mode == "desk_topdown"
            self._hybrid.hybrid_locomotion_enabled = True if is_desk else self.profile.hybrid_keyboard_enabled
            self._hybrid.mouse_look_enabled = is_desk
            dsp = self.profile.dsp
            aerial_on = False if is_desk else self.profile.aerial_joystick_enabled
            for i in range(2):
                self._pos_euro[i].min_cutoff = dsp.pos_min_cutoff
                self._pos_euro[i].beta = dsp.pos_beta
                self._rot_euro[i].min_cutoff = dsp.rot_min_cutoff
                self._rot_euro[i].beta = dsp.rot_beta
                self._kalman[i].occlusion_predict_s = dsp.occlusion_predict_s
                self._kalman[i].occlusion_park_s = dsp.occlusion_park_s
                self._gestures[i].reconfigure(self.profile.gestures, aerial_on)

    def apply_calibration(self) -> None:
        """Push updated CalibrationConfig parameters into active trackers and rest poses."""
        cal = self.config.calibration
        is_desk = self.config.camera.mount_mode == "desk_topdown"
        with self._lock:
            if self._hand_tracker is not None:
                self._hand_tracker.palm_width_m = cal.palm_width_m
                self._hand_tracker.palm_length_m = cal.palm_length_m
                self._hand_tracker.camera_pitch_deg = self.config.camera.active_pitch_deg
                self._hand_tracker.rotated_180_input = is_desk and self.config.camera.desk_rotate_180
                self._hand_tracker.mirrored_input = (not is_desk) and self.config.camera.mirror_horizontal
            if self._face_tracker is not None:
                self._face_tracker.camera_pitch_deg = self.config.camera.camera_pitch_deg
            if self._pose_tracker is not None:
                self._pose_tracker.camera_pitch_deg = self.config.camera.camera_pitch_deg
                self._pose_tracker.mirrored_input = (not is_desk) and self.config.camera.mirror_horizontal
            ox, oy, oz = cal.vr_hand_neutral_offset
            rest_oy = -0.52 if is_desk else oy
            self._kalman[0].set_rest_pos(np.array([-ox, cal.vr_eye_height_m + rest_oy, oz], dtype=np.float64))
            self._kalman[1].set_rest_pos(np.array([ox, cal.vr_eye_height_m + rest_oy, oz], dtype=np.float64))

    def set_mount_mode(self, mode: str) -> None:
        """Switch live between 'desk_topdown' (Mouse+KB+Hands on desk) and 'frontal' (Face+Hands)."""
        mode = "desk_topdown" if mode == "desk_topdown" else "frontal"
        is_desk = mode == "desk_topdown"
        with self._lock:
            self.config.camera.mount_mode = mode
            self._hybrid.hybrid_locomotion_enabled = True if is_desk else self.profile.hybrid_keyboard_enabled
            self._hybrid.mouse_look_enabled = is_desk
            aerial_on = False if is_desk else self.profile.aerial_joystick_enabled
            for i in range(2):
                self._gestures[i].reconfigure(self.profile.gestures, aerial_on)
            self._identity.reset()
        self.apply_calibration()
        self.recenter_head(reset_playspace_yaw=False)

    def set_desk_rotate_180(self, rotate_180: bool) -> None:
        """Toggle 180-deg rotation in Desk Top-Down mode live."""
        with self._lock:
            self.config.camera.desk_rotate_180 = bool(rotate_180)
            if self._hand_tracker is not None and self.config.camera.mount_mode == "desk_topdown":
                self._hand_tracker.rotated_180_input = bool(rotate_180)
            self._identity.reset()

    def recenter_head(self, reset_playspace_yaw: bool = True) -> None:
        with self._lock:
            self._head_ctrl.recenter(reset_playspace_yaw=reset_playspace_yaw)

    def set_smoothing_strength(self, strength: float) -> None:
        """Unified 0.0..1.0 smoothing control tuning head & hand One Euro filters + render smoothing."""
        s = float(np.clip(strength, 0.0, 1.0))
        with self._lock:
            self._head_ctrl.set_smoothing_strength(s)
            self._head_rot_euro.min_cutoff = 2.4 - 1.85 * s
            self._head_rot_euro.beta = 3.2 - 2.5 * s
            self._head_pos_euro.min_cutoff = 2.2 - 1.65 * s
            self._head_pos_euro.beta = 4.5 - 3.2 * s
            for i in range(2):
                self._pos_euro[i].min_cutoff = 2.6 - 1.8 * s
                self._pos_euro[i].beta = 12.0 - 8.0 * s
                self._rot_euro[i].min_cutoff = 3.0 - 2.0 * s
                self._rot_euro[i].beta = 4.5 - 3.2 * s
            self.profile.dsp.render_smooth_ms = 12.0 + 68.0 * s

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def set_camera_mirror(self, mirror_horizontal: bool) -> None:
        """Toggle webcam horizontal flip live without restarting camera."""
        with self._lock:
            self.config.camera.mirror_horizontal = bool(mirror_horizontal)
            if self._face_tracker is not None:
                self._face_tracker.mirrored_input = bool(mirror_horizontal)
            if self._hand_tracker is not None:
                self._hand_tracker.mirrored_input = bool(mirror_horizontal)
            if self._pose_tracker is not None:
                self._pose_tracker.mirrored_input = bool(mirror_horizontal)
            self._identity.reset()

    def set_swap_handedness(self, swap: bool) -> None:
        """Live toggle to invert Left <-> Right hand assignment for pre-mirrored webcams."""
        with self._lock:
            self.config.camera.swap_handedness = bool(swap)
            if self._hand_tracker is not None:
                self._hand_tracker.swap_handedness = bool(swap)
            self._identity.reset()

    def configure_depth(self, enabled: bool, device_id: int | None = None) -> str:
        """Enable or disable the optional Depth-Anything-V2 ONNX refiner at runtime."""
        self.config.depth.enabled = enabled
        if device_id is not None:
            self.config.depth.device_id = device_id
        if not enabled:
            with self._lock:
                self._depth_refiner = None
            return "Profundidad neuronal desactivada (modo 60 FPS / 0 VRAM)."

        try:
            from zerohmd.tracking.depth_refiner import DepthAnythingRefiner

            if self._on_status:
                self._on_status("Cargando modelo Depth-Anything-V2 Small ONNX...")
            refiner = DepthAnythingRefiner(self.config.depth)
            refiner.load()
            with self._lock:
                self._depth_refiner = refiner
            return f"Depth-Anything-V2 activo en {refiner.active_provider_label}"
        except Exception as exc:
            self.config.depth.enabled = False
            with self._lock:
                self._depth_refiner = None
            return f"No se pudo activar Depth-Anything-V2: {exc}"

    def start(self) -> None:
        if self.is_running:
            return
        if self._on_status:
            self._on_status("Verificando modelos locales MediaPipe...")
        models = ensure_mediapipe_models(self._models_dir)

        self._face_tracker = FaceTracker(
            model_path=models["face_landmarker.task"],
            hfov_deg=self.config.camera.hfov_deg,
            camera_pitch_deg=self.config.camera.camera_pitch_deg,
            mirrored_input=self.config.camera.mirror_horizontal,
        )
        is_desk = self.config.camera.mount_mode == "desk_topdown"
        self._hand_tracker = HandTracker(
            model_path=models["hand_landmarker.task"],
            hfov_deg=self.config.camera.hfov_deg,
            camera_pitch_deg=self.config.camera.active_pitch_deg,
            palm_width_m=self.config.calibration.palm_width_m,
            palm_length_m=self.config.calibration.palm_length_m,
            mirrored_input=(not is_desk) and self.config.camera.mirror_horizontal,
            rotated_180_input=is_desk and self.config.camera.desk_rotate_180,
            swap_handedness=self.config.camera.swap_handedness,
        )
        self._pose_tracker = PoseTracker(
            model_path=models["pose_landmarker_lite.task"],
            camera_pitch_deg=self.config.camera.camera_pitch_deg,
            mirrored_input=(not is_desk) and self.config.camera.mirror_horizontal,
        )
        if self.config.depth.enabled:
            self.configure_depth(True, self.config.depth.device_id)

        if self._on_status:
            self._on_status("Iniciando webcam y memoria compartida IPC...")
        self._camera.start()
        if self.config.ipc_enabled:
            self._shm.open()
        self._hybrid.start()

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="zh-mp")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="zerohmd-pipeline", daemon=True)
        self._thread.start()
        if self._on_status:
            self._on_status("Motor de tracking activo.")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._hybrid.stop()
        self._camera.stop()
        self._shm.close()
        if self._face_tracker is not None:
            self._face_tracker.close()
            self._face_tracker = None
        if self._hand_tracker is not None:
            self._hand_tracker.close()
            self._hand_tracker = None
        if self._pose_tracker is not None:
            self._pose_tracker.close()
            self._pose_tracker = None
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def _loop(self) -> None:
        fps_t0 = time.perf_counter()
        fps_frames = 0
        pipe_fps = 0.0
        prev_t = time.perf_counter()

        while not self._stop_event.is_set():
            frame: CameraFrame | None = self._camera.get_latest(timeout=0.05)
            if frame is None:
                continue

            t_start = time.perf_counter()
            dt = max(1e-4, t_start - prev_t)
            prev_t = t_start

            assert self._face_tracker is not None and self._hand_tracker is not None
            is_desk = self.config.camera.mount_mode == "desk_topdown"

            # Downscale inference input to 640px wide (3x higher than MediaPipe's internal 192-224px)
            inf_rgb = frame.rgb
            if inf_rgb.shape[1] > 640:
                inf_h = max(180, round(inf_rgb.shape[0] * (640.0 / inf_rgb.shape[1])))
                inf_rgb = cv2.resize(inf_rgb, (640, inf_h), interpolation=cv2.INTER_LINEAR)

            if is_desk:
                # Desk Top-Down Mode: skip Face & Pose trackers -> 60% less CPU, 60 FPS hands!
                raw_hands: list[HandDetection] = self._hand_tracker.process(inf_rgb, frame.timestamp_ms)
                face_res = FaceTrackingResult(
                    detected=False,
                    head_pos_world=np.array([0.0, 0.0, 0.0], dtype=np.float64),
                    head_rot_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                    left_shoulder_world=np.array([-0.18, -0.22, 0.03], dtype=np.float64),
                    right_shoulder_world=np.array([0.18, -0.22, 0.03], dtype=np.float64),
                    nose_uv=(0.5, 0.34),
                    face_z_cam_m=0.72,
                    landmarks_2d=None,
                    blendshapes={},
                )
                pose_res = empty_pose_result()
            else:
                # Frontal Mode: run Face + Hands + Upper-Body Pose (Shoulders/Elbows) IN PARALLEL!
                assert self._executor is not None
                fut_face = self._executor.submit(self._face_tracker.process, inf_rgb, frame.timestamp_ms)
                fut_hands = self._executor.submit(self._hand_tracker.process, inf_rgb, frame.timestamp_ms)
                fut_pose = (
                    self._executor.submit(self._pose_tracker.process, inf_rgb, frame.timestamp_ms, t_start)
                    if self._pose_tracker is not None
                    else None
                )
                face_res = fut_face.result()
                raw_hands = fut_hands.result()
                pose_res = fut_pose.result() if fut_pose is not None else empty_pose_result()

            # Optional Depth-Anything-V2 Z refinement (used in frontal mode where face anchor exists)
            depth_map = None
            depth_ms = 0.0
            with self._lock:
                refiner = self._depth_refiner
            if not is_desk and refiner is not None and len(raw_hands) > 0:
                need_depth = (not self.config.depth.only_when_tilted) or any(
                    h.palm_facing_ratio < 0.55 for h in raw_hands
                )
                if need_depth:
                    td0 = time.perf_counter()
                    depth_map = refiner.infer(frame.rgb)
                    depth_ms = (time.perf_counter() - td0) * 1000.0

            # Poll hybrid keyboard + mouse controls
            h_in = self._hybrid.poll()
            if h_in.pause_toggled:
                self._paused = not self._paused
            if h_in.recenter_requested:
                self._head_ctrl.recenter(reset_playspace_yaw=True)
            if h_in.clutch_toggled:
                self._head_ctrl.toggle_clutch()
            if h_in.snap_turn_delta != 0:
                self._head_ctrl.snap_turn(1 if h_in.snap_turn_delta > 0 else -1)

            cal = self.config.calibration
            if is_desk:
                # Desk Mode: silky 60-144Hz Mouse Look + Crouch + WASD!
                head_out = self._head_ctrl.update_mouse_desk(
                    h_in.mouse_dx, h_in.mouse_dy, h_in.crouch_held, t_start
                )
                head_pos_smooth = np.zeros(3, dtype=np.float64)
            else:
                head_pos_smooth = self._head_pos_euro.update(face_res.head_pos_world, t_start)
                head_rot_smooth = self._head_rot_euro.update(face_res.head_rot_wxyz, t_start)
                head_out = self._head_ctrl.update(head_pos_smooth, head_rot_smooth, t_start)

            # Update ergonomic Kalman rest positions dynamically to follow live VR head translation
            # In Desk Mode, occluded hands (back on keyboard/mouse) gently relax down to waist/sides!
            ox, oy, oz = cal.vr_hand_neutral_offset
            rest_oy = -0.52 if is_desk else oy
            rest_oz = -0.18 if is_desk else oz
            self._kalman[0].set_rest_pos(head_out.pos_local + np.array([-ox, rest_oy, rest_oz], dtype=np.float64))
            self._kalman[1].set_rest_pos(head_out.pos_local + np.array([ox, rest_oy, rest_oz], dtype=np.float64))

            # Identity tracking (anti-crossing)
            left_det, right_det = self._identity.assign(raw_hands, t_start)
            dets = [left_det, right_det]
            # Use real tracked shoulder anchors from PoseLandmarker when visible
            left_sh_world = (
                head_pos_smooth + pose_res.left_shoulder_offset
                if (not is_desk and pose_res.left_shoulder_offset is not None)
                else face_res.left_shoulder_world
            )
            right_sh_world = (
                head_pos_smooth + pose_res.right_shoulder_offset
                if (not is_desk and pose_res.right_shoulder_offset is not None)
                else face_res.right_shoulder_world
            )
            shoulders = [left_sh_world, right_sh_world]
            neutrals_rel = [
                np.array(cal.left_neutral_pos, dtype=np.float64),
                np.array(cal.right_neutral_pos, dtype=np.float64),
            ]
            desk_neutrals = [
                np.array(cal.desk_left_neutral_pos, dtype=np.float64),
                np.array(cal.desk_right_neutral_pos, dtype=np.float64),
            ]
            ws_scale = self.profile.workspace_scale_override or cal.workspace_scale

            hand_snaps: list[HandSnapshot] = []
            ipc_controllers: list[dict] = []

            for idx in range(2):
                is_right = idx == 1
                det = dets[idx]
                depth_z_override: tuple[float, float] | None = None
                measured_vr_local: np.ndarray | None = None
                near_edge = False

                if det is not None:
                    if is_desk:
                        # Comfortable 1st-person VR hand framing in Desk Mode (lower-third in FOV, right over cubes)
                        desk_offset = (
                            cal.vr_hand_neutral_offset[0],
                            max(cal.vr_hand_neutral_offset[1], -0.22),
                            min(cal.vr_hand_neutral_offset[2], -0.45),
                        )
                        measured_vr_local = map_desk_hand_to_vr(
                            raw_hand_world=det.pos_world,
                            desk_neutral_world=desk_neutrals[idx],
                            vr_head_pos_local=head_out.pos_local,
                            vr_hand_neutral_offset=desk_offset,
                            desk_workspace_scale=cal.desk_workspace_scale,
                            is_right=is_right,
                        )
                    else:
                        # Biomechanical shoulder clamping eliminates monocular Z outliers
                        clamped_world = clamp_to_arm_reach(
                            det.pos_world,
                            shoulders[idx],
                            max_arm_m=cal.arm_length_m,
                        )
                        # Optional neural depth fusion relative to face anchor Z
                        if depth_map is not None and refiner is not None and face_res.detected:
                            z_ai = refiner.estimate_hand_vr_z(
                                depth_map=depth_map,
                                face_uv=face_res.nose_uv,
                                face_z_cam_m=face_res.face_z_cam_m,
                                hand_uv=det.wrist_uv,
                                neutral_z_world=float(head_pos_smooth[2] + neutrals_rel[idx][2]),
                                vr_neutral_z=float(head_out.pos_local[2] + cal.vr_hand_neutral_offset[2]),
                                scale_z=ws_scale[2],
                            )
                            if z_ai is not None:
                                edge_boost = 1.0 if det.palm_facing_ratio >= 0.45 else 0.55
                                sigma_ai = (0.014 * edge_boost) / max(0.25, self.config.depth.fusion_weight)
                                depth_z_override = (z_ai, sigma_ai * sigma_ai)

                        measured_vr_local = map_hand_ergonomic_to_vr(
                            raw_hand_world=clamped_world,
                            live_head_world=head_pos_smooth,
                            neutral_hand_rel_head=neutrals_rel[idx],
                            vr_head_pos_local=head_out.pos_local,
                            vr_hand_neutral_offset=cal.vr_hand_neutral_offset,
                            workspace_scale=ws_scale,
                            is_right=is_right,
                            wrist_uv=det.wrist_uv,
                            holster_edge_boost=cal.holster_edge_boost,
                        )
                    u, v = det.wrist_uv
                    if is_desk:
                        # Forearms naturally enter from bottom of desk frame; only warn on extreme edges
                        near_edge = (u < 0.04 or u > 0.96 or v < 0.04 or v > 0.96)
                    else:
                        near_edge = (u < 0.08 or u > 0.92 or v < 0.08 or v > 0.88)

                conf_in = 1.0 if det is None else float(np.clip(1.0 - det.reproj_error_px / 20.0, 0.25, 1.0))
                k_out = self._kalman[idx].update(
                    t_start,
                    measured_vr_local,
                    confidence=conf_in,
                    depth_z_override=depth_z_override,
                )
                pos_local = self._pos_euro[idx].update(k_out.pos, t_start)

                if det is not None:
                    rot_local = self._rot_euro[idx].update(det.rot_wxyz, t_start)
                    self._prev_hand_rot_local[idx] = rot_local.copy()
                    bones = solve_openvr_31_bones(det.world_landmarks_m, is_right=is_right)
                    self._prev_bones[idx] = bones
                    lm_3d = det.world_landmarks_m
                    lm_2d = det.landmarks_2d
                else:
                    rot_local = self._prev_hand_rot_local[idx]
                    bones = self._prev_bones[idx]
                    lm_3d = None
                    lm_2d = None

                # Gestures computed in playspace-local coords before playspace_yaw rotation
                g_out = self._gestures[idx].update(lm_3d, pos_local, t_start)

                # Merge hybrid keyboard WASD + Shift sprint into left thumbstick if keyboard pressed
                sx = g_out.thumbstick_x
                sy = g_out.thumbstick_y
                btn_mask = g_out.buttons_mask
                if idx == 0:
                    if abs(h_in.move_x) > 0.01 or abs(h_in.move_y) > 0.01:
                        sx, sy = h_in.move_x, h_in.move_y
                    if h_in.sprint_held:
                        btn_mask |= ZH_BTN_THUMBSTICK_CLICK

                # Right-hand Snap-Turn or Smooth-Turn rotates playspace coherently
                if is_right:
                    if g_out.snap_turn_event != 0:
                        self._head_ctrl.snap_turn(g_out.snap_turn_event)
                    elif (
                        not self.profile.gestures.right_stick_snap_turn
                        and g_out.joystick_active
                        and abs(sx) > 0.05
                    ):
                        self._head_ctrl.smooth_turn(sx, dt)

                # Transform hands by playspace_yaw ONLY (decoupled from TrackIR head rotation!)
                pos_vr, rot_vr = self._head_ctrl.transform_hand_to_playspace(pos_local, rot_local)
                vel_vr, _ = self._head_ctrl.transform_hand_to_playspace(k_out.vel, np.array([1.0, 0.0, 0.0, 0.0]))
                ang_vel_vr = np.clip(quat_angular_velocity(self._prev_hand_rot_vr[idx], rot_vr, dt), -25.0, 25.0)
                self._prev_hand_rot_vr[idx] = rot_vr.copy()

                anchor_vr = None
                if g_out.joystick_anchor_pos is not None:
                    anchor_vr, _ = self._head_ctrl.transform_hand_to_playspace(
                        g_out.joystick_anchor_pos, np.array([1.0, 0.0, 0.0, 0.0])
                    )

                snap = HandSnapshot(
                    pos_vr=pos_vr,
                    rot_vr_wxyz=rot_vr,
                    vel_vr=vel_vr,
                    ang_vel_vr=ang_vel_vr,
                    raw_world_pos=None if det is None else det.pos_world.copy(),
                    wrist_uv=None if det is None else det.wrist_uv,
                    confidence=k_out.confidence,
                    occluded=k_out.is_occluded,
                    near_fov_edge=near_edge,
                    trigger=g_out.trigger,
                    grip=g_out.grip,
                    thumbstick_x=sx,
                    thumbstick_y=sy,
                    buttons_mask=btn_mask,
                    trigger_clicked=g_out.trigger_clicked,
                    grip_engaged=g_out.grip_engaged,
                    joystick_active=g_out.joystick_active,
                    joystick_anchor_vr=anchor_vr,
                    finger_curls=g_out.finger_curls,
                    finger_joints_rad=g_out.finger_joints_rad,
                    finger_splays_rad=g_out.finger_splays_rad,
                    bones_31=bones,
                    landmarks_2d=lm_2d,
                    landmarks_3d_local=lm_3d,
                )
                hand_snaps.append(snap)
                ipc_controllers.append(
                    {
                        "pos": pos_vr,
                        "rot_wxyz": rot_vr,
                        "vel": vel_vr,
                        "ang_vel": ang_vel_vr,
                        "trigger": g_out.trigger,
                        "grip": g_out.grip,
                        "thumbstick_x": sx,
                        "thumbstick_y": sy,
                        "confidence": k_out.confidence,
                        "buttons": btn_mask,
                        "connected": True,
                        "bones": bones,
                    }
                )

            haptic_pulses: list[HapticPulse] = []
            if self.config.ipc_enabled and not self._paused:
                flags = ZH_FLAG_ACTIVE
                if (cal.desk_calibrated if is_desk else cal.calibrated):
                    flags |= ZH_FLAG_CALIBRATED
                if self.profile.controller_profile == "oculus_touch":
                    flags |= ZH_FLAG_OCULUS_PROFILE
                self._shm.write_frame(
                    timestamp_qpc_us=frame.timestamp_qpc_us,
                    flags=flags,
                    hmd_pos=head_out.pos_vr,
                    hmd_rot_wxyz=head_out.rot_vr_wxyz,
                    hmd_vel=head_out.vel_vr,
                    hmd_ang_vel=head_out.ang_vel_vr,
                    playspace_yaw_rad=head_out.playspace_yaw_rad,
                    hmd_valid=True if is_desk else face_res.detected,
                    controllers=ipc_controllers,
                )
                haptic_pulses = self._shm.poll_haptics()
            elif self.config.ipc_enabled and self._paused:
                flags = ZH_FLAG_ACTIVE | ZH_FLAG_PAUSED
                self._shm.write_frame(
                    timestamp_qpc_us=frame.timestamp_qpc_us,
                    flags=flags,
                    hmd_pos=head_out.pos_vr,
                    hmd_rot_wxyz=head_out.rot_vr_wxyz,
                    hmd_vel=np.zeros(3),
                    hmd_ang_vel=np.zeros(3),
                    playspace_yaw_rad=head_out.playspace_yaw_rad,
                    hmd_valid=False,
                    controllers=ipc_controllers,
                )

            fps_frames += 1
            now = time.perf_counter()
            if (now - fps_t0) >= 0.5:
                pipe_fps = fps_frames / (now - fps_t0)
                fps_t0 = now
                fps_frames = 0

            latency_ms = (now - t_start) * 1000.0
            snapshot = TrackingFrameSnapshot(
                preview_bgr=frame.bgr,
                camera_fps=frame.measured_fps,
                pipeline_fps=pipe_fps,
                latency_ms=latency_ms,
                paused=self._paused,
                calibrated=cal.desk_calibrated if is_desk else cal.calibrated,
                profile_name=self.profile.name,
                mount_mode=self.config.camera.mount_mode,
                mouse_look_active=h_in.mouse_look_active,
                head_detected=True if is_desk else face_res.detected,
                head_pos_vr=head_out.pos_vr,
                head_rot_vr_wxyz=head_out.rot_vr_wxyz,
                head_vel_vr=head_out.vel_vr,
                head_ang_vel_vr=head_out.ang_vel_vr,
                head_raw_pos_world=face_res.head_pos_world,
                head_raw_rot_wxyz=face_res.head_rot_wxyz,
                head_nose_uv=face_res.nose_uv,
                playspace_yaw_rad=head_out.playspace_yaw_rad,
                vr_yaw_deg=head_out.vr_yaw_deg,
                vr_pitch_deg=head_out.vr_pitch_deg,
                clutch_active=head_out.clutch_active,
                face_landmarks_2d=face_res.landmarks_2d,
                face_blendshapes=face_res.blendshapes,
                left_hand=hand_snaps[0],
                right_hand=hand_snaps[1],
                pose_upper_body_2d=pose_res.upper_body_2d,
                pose_left_elbow_pole=pose_res.left_elbow_pole_vr,
                pose_right_elbow_pole=pose_res.right_elbow_pole_vr,
                pose_shoulder_roll=pose_res.shoulder_roll_rad,
                depth_active=refiner is not None,
                depth_ms=depth_ms,
                haptic_pulses=haptic_pulses,
            )
            with self._lock:
                self._latest_snapshot = snapshot
            if self._on_snapshot is not None:
                self._on_snapshot(snapshot)
