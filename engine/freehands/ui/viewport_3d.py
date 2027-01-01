"""Interactive OpenGL 3D Sandbox for testing Face 6DoF, Dual Hands, Grabbing & Shooting without SteamVR."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from OpenGL import GL, GLU
from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from freehands.control.pipeline import HandSnapshot, TrackingFrameSnapshot
from freehands.tracking.math3d import quat_rotate_vec, quat_to_mat

# MediaPipe 21-point hand skeleton bone segments for crisp 3D drawing
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class SandboxCube:
    pos: np.ndarray
    vel: np.ndarray
    size: float
    color: tuple[float, float, float]
    held_by: int | None = None  # None, 0 (Left), 1 (Right)
    hit_flash: float = 0.0


class Sandbox3DViewport(QOpenGLWidget):
    """Real-time OpenGL 3D VR sandbox with grabbable/throwable cubes and trigger laser targets."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self._snapshot: TrackingFrameSnapshot | None = None
        self._first_person: bool = False
        self._orbit_yaw: float = 24.0
        self._orbit_pitch: float = 18.0
        self._orbit_dist: float = 2.1
        self._last_mouse: tuple[int, int] | None = None
        self._last_step_t: float = time.perf_counter()
        self._prev_trigger_click = [False, False]
        self.hits_score: int = 0
        self._cubes: list[SandboxCube] = []
        self.reset_objects()

    def set_first_person(self, enabled: bool) -> None:
        self._first_person = bool(enabled)
        self.update()

    def reset_objects(self) -> None:
        self.hits_score = 0
        self._cubes = [
            SandboxCube(np.array([-0.26, 1.32, -0.45]), np.zeros(3), 0.085, (0.20, 0.85, 0.95)),
            SandboxCube(np.array([0.00, 1.38, -0.52]), np.zeros(3), 0.085, (0.98, 0.65, 0.18)),
            SandboxCube(np.array([0.26, 1.32, -0.45]), np.zeros(3), 0.085, (0.40, 0.92, 0.55)),
            SandboxCube(np.array([0.00, 1.58, -1.25]), np.zeros(3), 0.14, (0.95, 0.28, 0.42)),
        ]
        self.update()

    def update_snapshot(self, snap: TrackingFrameSnapshot) -> None:
        self._snapshot = snap
        self._step_physics(snap)
        self.update()

    def _step_physics(self, snap: TrackingFrameSnapshot) -> None:
        now = time.perf_counter()
        dt = float(np.clip(now - self._last_step_t, 1e-4, 0.05))
        self._last_step_t = now

        hands = [snap.left_hand, snap.right_hand]
        for h_idx, hand in enumerate(hands):
            # Trigger shooting raycast against distant/free cubes
            just_fired = hand.trigger_clicked and not self._prev_trigger_click[h_idx]
            self._prev_trigger_click[h_idx] = hand.trigger_clicked
            if just_fired:
                ray_dir = quat_rotate_vec(hand.rot_vr_wxyz, np.array([0.0, 0.0, -1.0]))
                ray_dir = ray_dir / max(1e-6, float(np.linalg.norm(ray_dir)))
                for cube in self._cubes:
                    to_c = cube.pos - hand.pos_vr
                    proj = float(np.dot(to_c, ray_dir))
                    if proj > 0.05:
                        perp = float(np.linalg.norm(to_c - proj * ray_dir))
                        if perp <= cube.size * 1.15:
                            cube.hit_flash = 0.35
                            cube.vel = ray_dir * 1.4 + np.array([0.0, 0.4, 0.0])
                            self.hits_score += 1

        for cube in self._cubes:
            if cube.hit_flash > 0.0:
                cube.hit_flash = max(0.0, cube.hit_flash - dt)

            if cube.held_by is not None:
                h = hands[cube.held_by]
                if h.grip_engaged and not h.occluded:
                    cube.pos = h.pos_vr.copy()
                    cube.vel = h.vel_vr.copy()
                else:
                    cube.held_by = None
            else:
                # Check if either gripping hand is close enough to grab
                grabbed = False
                for h_idx, h in enumerate(hands):
                    if (
                        h.grip_engaged
                        and not h.occluded
                        and float(np.linalg.norm(cube.pos - h.pos_vr)) < (cube.size + 0.10)
                    ):
                        cube.held_by = h_idx
                        cube.pos = h.pos_vr.copy()
                        grabbed = True
                        break
                if not grabbed and (cube.pos[1] > 1.05 or float(np.linalg.norm(cube.vel)) > 0.02):
                    # Light gravity + desk floor at y = 1.05 m for reachable interactive testing
                    cube.vel[1] -= 3.2 * dt
                    cube.pos = cube.pos + cube.vel * dt
                    cube.vel *= 0.985
                    if cube.pos[1] < 1.05:
                        cube.pos[1] = 1.05
                        cube.vel[1] = -cube.vel[1] * 0.45
                        cube.vel[0] *= 0.7
                        cube.vel[2] *= 0.7

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_mouse = (int(event.position().x()), int(event.position().y()))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is not None and not self._first_person:
            x, y = int(event.position().x()), int(event.position().y())
            dx = x - self._last_mouse[0]
            dy = y - self._last_mouse[1]
            self._orbit_yaw += dx * 0.45
            self._orbit_pitch = float(np.clip(self._orbit_pitch + dy * 0.35, -30.0, 75.0))
            self._last_mouse = (x, y)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() / 120.0
        self._orbit_dist = float(np.clip(self._orbit_dist - delta * 0.2, 0.8, 5.0))
        self.update()

    def initializeGL(self) -> None:
        GL.glClearColor(0.07, 0.09, 0.12, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_LINE_SMOOTH)

    def resizeGL(self, w: int, h: int) -> None:
        GL.glViewport(0, 0, max(1, w), max(1, h))
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(68.0, max(1, w) / float(max(1, h)), 0.05, 30.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)

    def paintGL(self) -> None:
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glLoadIdentity()

        snap = self._snapshot
        if self._first_person and snap is not None:
            eye = snap.head_pos_vr
            fwd = quat_rotate_vec(snap.head_rot_vr_wxyz, np.array([0.0, 0.0, -1.0]))
            up = quat_rotate_vec(snap.head_rot_vr_wxyz, np.array([0.0, 1.0, 0.0]))
            tgt = eye + fwd
            GLU.gluLookAt(eye[0], eye[1], eye[2], tgt[0], tgt[1], tgt[2], up[0], up[1], up[2])
        else:
            yaw_r = math.radians(self._orbit_yaw)
            pitch_r = math.radians(self._orbit_pitch)
            cx, cy, cz = 0.0, 1.38, -0.30
            ex = cx + self._orbit_dist * math.cos(pitch_r) * math.sin(yaw_r)
            ey = cy + self._orbit_dist * math.sin(pitch_r)
            ez = cz + self._orbit_dist * math.cos(pitch_r) * math.cos(yaw_r)
            GLU.gluLookAt(ex, ey, ez, cx, cy, cz, 0.0, 1.0, 0.0)

        self._draw_floor_and_playspace(0.0 if snap is None else snap.playspace_yaw_rad)
        self._draw_sandbox_cubes()

        if snap is not None:
            if not self._first_person:
                self._draw_hmd_frustum(snap.head_pos_vr, snap.head_rot_vr_wxyz, snap.head_detected)
            self._draw_hand(snap.left_hand, (0.18, 0.85, 0.98))
            self._draw_hand(snap.right_hand, (0.98, 0.62, 0.22))

    def _draw_floor_and_playspace(self, playspace_yaw_rad: float) -> None:
        # Standing floor grid at y=0 and subtle virtual table plane at y=1.0
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        GL.glColor4f(0.18, 0.23, 0.30, 0.75)
        for i in range(-6, 7):
            v = i * 0.5
            GL.glVertex3f(v, 0.0, -3.0)
            GL.glVertex3f(v, 0.0, 3.0)
            GL.glVertex3f(-3.0, 0.0, v)
            GL.glVertex3f(3.0, 0.0, v)
        GL.glEnd()

        # Playspace forward arrow
        GL.glPushMatrix()
        GL.glTranslatef(0.0, 0.01, 0.0)
        GL.glRotatef(math.degrees(playspace_yaw_rad), 0.0, 1.0, 0.0)
        GL.glLineWidth(2.5)
        GL.glBegin(GL.GL_LINES)
        GL.glColor3f(0.25, 0.92, 0.65)
        GL.glVertex3f(0.0, 0.0, 0.0)
        GL.glVertex3f(0.0, 0.0, -0.75)
        GL.glVertex3f(0.0, 0.0, -0.75)
        GL.glVertex3f(-0.12, 0.0, -0.58)
        GL.glVertex3f(0.0, 0.0, -0.75)
        GL.glVertex3f(0.12, 0.0, -0.58)
        GL.glEnd()
        GL.glPopMatrix()

    def _draw_hmd_frustum(self, pos: np.ndarray, rot_wxyz: np.ndarray, tracked: bool) -> None:
        R = quat_to_mat(rot_wxyz)
        M = np.eye(4, dtype=np.float32)
        M[:3, :3] = R.astype(np.float32)
        M[:3, 3] = pos.astype(np.float32)

        GL.glPushMatrix()
        GL.glMultMatrixf(M.T)
        GL.glLineWidth(2.0)
        GL.glColor3f(0.35, 0.95, 0.65) if tracked else GL.glColor3f(0.95, 0.35, 0.35)
        w, h, d = 0.09, 0.055, 0.14
        corners = [(-w, -h, -d), (w, -h, -d), (w, h, -d), (-w, h, -d)]
        GL.glBegin(GL.GL_LINES)
        for cx, cy, cz in corners:
            GL.glVertex3f(0.0, 0.0, 0.0)
            GL.glVertex3f(cx, cy, cz)
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            GL.glVertex3f(*a)
            GL.glVertex3f(*b)
        GL.glEnd()
        GL.glPopMatrix()

    def _draw_hand(self, hand: HandSnapshot, color: tuple[float, float, float]) -> None:
        pos = hand.pos_vr
        R = quat_to_mat(hand.rot_vr_wxyz)
        alpha = 0.35 if hand.occluded else 0.95

        # Draw wrist axes triad
        GL.glLineWidth(2.0)
        GL.glBegin(GL.GL_LINES)
        axes = [(R[:, 0], (1, 0.25, 0.25)), (R[:, 1], (0.25, 1, 0.35)), (R[:, 2], (0.3, 0.55, 1))]
        for vec, col in axes:
            GL.glColor4f(col[0], col[1], col[2], alpha)
            GL.glVertex3f(float(pos[0]), float(pos[1]), float(pos[2]))
            end = pos + vec * 0.07
            GL.glVertex3f(float(end[0]), float(end[1]), float(end[2]))
        GL.glEnd()

        # Draw 21-point articulated skeleton anchored at hand.pos_vr
        if hand.landmarks_3d_local is not None and hand.landmarks_3d_local.shape == (21, 3):
            wrist_local = hand.landmarks_3d_local[0]
            pts = [pos + (hand.landmarks_3d_local[i] - wrist_local) * 1.15 for i in range(21)]
            GL.glLineWidth(3.0)
            GL.glColor4f(color[0], color[1], color[2], alpha)
            GL.glBegin(GL.GL_LINES)
            for a, b in HAND_EDGES:
                GL.glVertex3f(float(pts[a][0]), float(pts[a][1]), float(pts[a][2]))
                GL.glVertex3f(float(pts[b][0]), float(pts[b][1]), float(pts[b][2]))
            GL.glEnd()

            GL.glPointSize(6.0)
            GL.glBegin(GL.GL_POINTS)
            GL.glColor4f(1.0, 1.0, 1.0, alpha)
            for p in pts:
                GL.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
            GL.glEnd()
        else:
            self._draw_wire_cube(pos, 0.055, color, alpha)

        # Grip indicator ring
        if hand.grip_engaged:
            self._draw_wire_cube(pos, 0.095, (0.35, 1.0, 0.55), 0.9)

        # Trigger laser ray
        if hand.trigger > 0.25:
            ray_dir = quat_rotate_vec(hand.rot_vr_wxyz, np.array([0.0, 0.0, -1.0]))
            ray_end = pos + ray_dir * 2.2
            GL.glLineWidth(3.0 if hand.trigger_clicked else 1.5)
            GL.glBegin(GL.GL_LINES)
            if hand.trigger_clicked:
                GL.glColor4f(1.0, 0.25, 0.35, 1.0)
            else:
                GL.glColor4f(color[0], color[1], color[2], 0.55)
            GL.glVertex3f(float(pos[0]), float(pos[1]), float(pos[2]))
            GL.glVertex3f(float(ray_end[0]), float(ray_end[1]), float(ray_end[2]))
            GL.glEnd()

        # Virtual Aerial Joystick anchor & deflection tether
        if hand.joystick_active and hand.joystick_anchor_vr is not None:
            anc = hand.joystick_anchor_vr
            self._draw_wire_cube(anc, 0.045, (0.95, 0.90, 0.25), 0.9)
            GL.glLineWidth(2.5)
            GL.glBegin(GL.GL_LINES)
            GL.glColor3f(0.95, 0.90, 0.25)
            GL.glVertex3f(float(anc[0]), float(anc[1]), float(anc[2]))
            GL.glVertex3f(float(pos[0]), float(pos[1]), float(pos[2]))
            GL.glEnd()

    def _draw_sandbox_cubes(self) -> None:
        for cube in self._cubes:
            col = (1.0, 1.0, 1.0) if cube.hit_flash > 0.0 else cube.color
            self._draw_solid_cube(cube.pos, cube.size, col, 0.85 if cube.held_by is None else 0.98)
            self._draw_wire_cube(cube.pos, cube.size * 1.02, (1.0, 1.0, 1.0), 0.65)

    @staticmethod
    def _draw_wire_cube(center: np.ndarray, size: float, color: tuple[float, float, float], alpha: float) -> None:
        h = size * 0.5
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        v = [
            (cx - h, cy - h, cz - h), (cx + h, cy - h, cz - h),
            (cx + h, cy + h, cz - h), (cx - h, cy + h, cz - h),
            (cx - h, cy - h, cz + h), (cx + h, cy - h, cz + h),
            (cx + h, cy + h, cz + h), (cx - h, cy + h, cz + h),
        ]
        edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
        GL.glLineWidth(1.5)
        GL.glColor4f(color[0], color[1], color[2], alpha)
        GL.glBegin(GL.GL_LINES)
        for a, b in edges:
            GL.glVertex3f(*v[a])
            GL.glVertex3f(*v[b])
        GL.glEnd()

    @staticmethod
    def _draw_solid_cube(center: np.ndarray, size: float, color: tuple[float, float, float], alpha: float) -> None:
        h = size * 0.5
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        v = [
            (cx - h, cy - h, cz - h), (cx + h, cy - h, cz - h),
            (cx + h, cy + h, cz - h), (cx - h, cy + h, cz - h),
            (cx - h, cy - h, cz + h), (cx + h, cy - h, cz + h),
            (cx + h, cy + h, cz + h), (cx - h, cy + h, cz + h),
        ]
        faces = (
            ((4, 5, 6, 7), 1.0),
            ((0, 3, 2, 1), 0.72),
            ((3, 7, 6, 2), 0.95),
            ((0, 1, 5, 4), 0.55),
            ((1, 2, 6, 5), 0.85),
            ((0, 4, 7, 3), 0.78),
        )
        GL.glBegin(GL.GL_QUADS)
        for quad, shade in faces:
            GL.glColor4f(color[0] * shade, color[1] * shade, color[2] * shade, alpha)
            for idx in quad:
                GL.glVertex3f(*v[idx])
        GL.glEnd()
