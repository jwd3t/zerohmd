"""Visual Interactive Ergonomic Calibration Wizard with anatomical hand posture illustrations."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from freehands.control.pipeline import TrackingFrameSnapshot, TrackingPipeline


def _hand_outline_points_norm(is_right: bool) -> list[tuple[float, float]]:
    """Normalized 2D anatomical 5-finger hand silhouette points (wrist bottom, fingers up).

    When palm faces away/down (both Desk Top-Down and Frontal open-palm calibration):
      - Left hand (left side of screen): Thumb points INWARD to the RIGHT (+x).
      - Right hand (right side of screen): Thumb points INWARD to the LEFT (-x).
    """
    # Base points authored for RIGHT hand (thumb on -x inner side, pinky on +x outer side)
    pts_right = [
        (-0.22, 0.56),   # Wrist inner
        (-0.28, 0.34),   # Palm lower inner
        (-0.44, 0.16),   # Thumb web
        (-0.62, -0.02),  # Thumb outer mid
        (-0.66, -0.14),  # Thumb tip outer
        (-0.54, -0.19),  # Thumb tip inner
        (-0.36, -0.02),  # Thumb inner base
        (-0.34, -0.18),  # Index base
        (-0.38, -0.58),  # Index left
        (-0.31, -0.66),  # Index tip
        (-0.23, -0.58),  # Index right
        (-0.18, -0.22),  # Index-middle web
        (-0.15, -0.68),  # Middle left
        (-0.07, -0.76),  # Middle tip
        (0.01, -0.68),   # Middle right
        (0.04, -0.22),   # Middle-ring web
        (0.08, -0.62),   # Ring left
        (0.15, -0.69),   # Ring tip
        (0.22, -0.60),   # Ring right
        (0.23, -0.18),   # Ring-pinky web
        (0.29, -0.46),   # Pinky left
        (0.36, -0.51),   # Pinky tip
        (0.42, -0.42),   # Pinky right
        (0.37, 0.08),    # Palm outer edge
        (0.28, 0.36),    # Palm lower outer
        (0.20, 0.56),    # Wrist outer
    ]
    if is_right:
        return pts_right
    return [(-x, y) for x, y in pts_right]


def _draw_qt_hand(
    p: QPainter,
    cx: float,
    cy: float,
    scale: float,
    is_right: bool,
    stroke_col: QColor,
    fill_alpha: int = 48,
    palm_facing_camera: bool = False,
    label: str = "",
) -> None:
    """Draw a crisp anatomical 5-finger vector hand with dorsal or palm detail."""
    pts = _hand_outline_points_norm(is_right)
    path = QPainterPath()
    p0x, p0y = cx + pts[0][0] * scale, cy + pts[0][1] * scale
    path.moveTo(p0x, p0y)
    for x, y in pts[1:]:
        path.lineTo(cx + x * scale, cy + y * scale)
    path.closeSubpath()

    fill = QColor(stroke_col)
    fill.setAlpha(fill_alpha)
    p.setBrush(fill)
    p.setPen(QPen(stroke_col, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPath(path)

    # Anatomical detail: palm crease (Frontal) vs dorsal knuckle ridge (Desk Top-Down)
    sign = 1.0 if is_right else -1.0
    detail_col = QColor(stroke_col)
    detail_col.setAlpha(155)
    p.setPen(QPen(detail_col, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    if palm_facing_camera:
        # Curved palm crease showing open palm facing camera
        crease = QPainterPath()
        crease.moveTo(cx - 0.24 * sign * scale, cy + 0.02 * scale)
        crease.quadTo(cx + 0.02 * sign * scale, cy - 0.08 * scale, cx + 0.26 * sign * scale, cy + 0.04 * scale)
        p.drawPath(crease)
        thenar = QPainterPath()
        thenar.moveTo(cx - 0.26 * sign * scale, cy + 0.05 * scale)
        thenar.quadTo(cx - 0.06 * sign * scale, cy + 0.16 * scale, cx - 0.10 * sign * scale, cy + 0.36 * scale)
        p.drawPath(thenar)
    else:
        # Knuckle bridge + wrist cuff accent showing back-of-hand facing up (palms flat down)
        p.drawLine(
            QPointF(cx - 0.26 * sign * scale, cy - 0.14 * scale),
            QPointF(cx + 0.32 * sign * scale, cy - 0.08 * scale),
        )
        p.drawLine(
            QPointF(cx - 0.18 * scale, cy + 0.44 * scale),
            QPointF(cx + 0.18 * scale, cy + 0.44 * scale),
        )

    if label:
        p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        p.setPen(QColor(241, 245, 249))
        p.drawText(QRectF(cx - 20, cy + 0.08 * scale, 40, 16), Qt.AlignmentFlag.AlignCenter, label)


def _draw_qt_side_hand(
    p: QPainter,
    x: float,
    y: float,
    scale: float,
    col: QColor,
    facing_right: bool = True,
) -> None:
    """Draw a clean side-profile flat hand silhouette for Desk elevation diagram."""
    d = 1.0 if facing_right else -1.0
    path = QPainterPath()
    # Forearm -> wrist -> flat palm & extended fingers pointing forward
    path.moveTo(x - 0.55 * d * scale, y + 0.08 * scale)
    path.lineTo(x - 0.10 * d * scale, y + 0.06 * scale)
    path.lineTo(x + 0.56 * d * scale, y + 0.02 * scale)
    path.quadTo(x + 0.68 * d * scale, y - 0.04 * scale, x + 0.56 * d * scale, y - 0.10 * scale)
    path.lineTo(x + 0.04 * d * scale, y - 0.14 * scale)
    path.lineTo(x - 0.15 * d * scale, y - 0.12 * scale)
    path.lineTo(x - 0.55 * d * scale, y - 0.10 * scale)
    path.closeSubpath()

    fill = QColor(col)
    fill.setAlpha(90)
    p.setBrush(fill)
    p.setPen(QPen(col, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPath(path)


def _draw_cv_hand_silhouette(
    img: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    is_right: bool,
    color_bgr: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw crisp 5-finger hand guide silhouette directly onto the live OpenCV camera preview."""
    pts_norm = _hand_outline_points_norm(is_right)
    poly = np.array(
        [[int(cx + x * scale), int(cy + y * scale)] for x, y in pts_norm],
        dtype=np.int32,
    )
    cv2.polylines(img, [poly], isClosed=True, color=color_bgr, thickness=thickness, lineType=cv2.LINE_AA)
    # Subtle thumb indicator dot so orientation (thumb inward) is unmistakable
    tx, ty = int(cx + pts_norm[4][0] * scale), int(cy + pts_norm[4][1] * scale)
    cv2.circle(img, (tx, ty), 4, color_bgr, -1, cv2.LINE_AA)


class PoseIllustrationWidget(QWidget):
    """Rich vector hand-posture guide illustrating exact placement for Desk or Frontal mode."""

    def __init__(self, mount_mode: str = "desk_topdown", parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(268, 370)
        self.setMaximumWidth(285)
        self._mount_mode = mount_mode
        self._stage = 0  # 0=intro, 1=step1, 2=step2, 3=done
        self._face_ok = False
        self._left_ok = False
        self._right_ok = False
        self._progress = 0.0
        self._lift_cm = 0.0

    def set_state(
        self,
        stage: int,
        face_ok: bool = False,
        left_ok: bool = False,
        right_ok: bool = False,
        progress: float = 0.0,
        lift_cm: float = 0.0,
    ) -> None:
        self._stage = stage
        self._face_ok = face_ok
        self._left_ok = left_ok
        self._right_ok = right_ok
        self._progress = float(np.clip(progress, 0.0, 1.0))
        self._lift_cm = float(lift_cm)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())

        p.setBrush(QColor(15, 23, 42))
        p.setPen(QPen(QColor(51, 65, 85), 1.5))
        p.drawRoundedRect(QRectF(2, 2, w - 4, h - 4), 10, 10)

        if self._mount_mode == "desk_topdown":
            self._paint_desk_mode(p, w, h)
        else:
            self._paint_frontal_mode(p, w, h)
        p.end()

    def _paint_desk_mode(self, p: QPainter, w: float, h: float) -> None:
        cx = w * 0.5
        titles = {
            0: "GUÍA DE MANOS — MESA",
            1: "PASO 1: PALMAS SOBRE MESA",
            2: "PASO 2: SUBE +15-20 cm",
            3: "¡MESA CALIBRADA!",
        }
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.setPen(QColor(56, 189, 248) if self._stage < 3 else QColor(74, 222, 128))
        p.drawText(QRectF(6, 8, w - 12, 22), Qt.AlignmentFlag.AlignCenter, titles.get(self._stage, ""))

        l_col = QColor(74, 222, 128) if self._left_ok or self._stage == 3 else QColor(34, 211, 238)
        r_col = QColor(74, 222, 128) if self._right_ok or self._stage == 3 else QColor(251, 146, 60)

        # --- TOP PANEL: Side elevation view (Webcam -> Hands -> Desk) ---
        top_box = QRectF(10, 34, w - 20, 118)
        p.setBrush(QColor(10, 17, 32))
        p.setPen(QPen(QColor(30, 41, 59), 1.2))
        p.drawRoundedRect(top_box, 8, 8)

        p.setFont(QFont("Segoe UI", 7.5, QFont.Weight.Bold))
        p.setPen(QColor(148, 163, 184))
        p.drawText(QRectF(16, 37, w - 32, 14), Qt.AlignmentFlag.AlignLeft, "VISTA LATERAL (ALTURA)")

        # Camera icon top-right pointing down-left toward desk
        cam_x, cam_y = w - 42, 58.0
        p.setBrush(QColor(30, 41, 59))
        p.setPen(QPen(QColor(56, 189, 248), 1.8))
        p.drawRoundedRect(QRectF(cam_x - 16, cam_y - 8, 32, 16), 4, 4)
        p.setBrush(QColor(56, 189, 248))
        p.drawEllipse(QPointF(cam_x - 4, cam_y), 4, 4)

        # Vision cone
        desk_y = top_box.bottom() - 22.0
        p.setPen(QPen(QColor(56, 189, 248, 85), 1.2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(cam_x - 6, cam_y + 8), QPointF(26, desk_y))
        p.drawLine(QPointF(cam_x + 4, cam_y + 8), QPointF(w - 22, desk_y))

        # Desk slab
        p.setBrush(QColor(30, 41, 59))
        p.setPen(QPen(QColor(100, 116, 139), 2.0))
        p.drawRoundedRect(QRectF(18, desk_y, w - 36, 14), 3, 3)
        p.setFont(QFont("Segoe UI", 7))
        p.setPen(QColor(148, 163, 184))
        p.drawText(QRectF(18, desk_y, w - 36, 14), Qt.AlignmentFlag.AlignCenter, "ESCRITORIO")

        # Side-profile hand showing resting vs lifted +15-20 cm
        lifted = self._stage >= 2
        hand_side_y = desk_y - 34.0 if lifted else desk_y - 8.0
        if lifted:
            # Faint ghost outline on desk showing starting plane
            _draw_qt_side_hand(p, cx - 10, desk_y - 8.0, 58.0, QColor(100, 116, 139), facing_right=True)
            # Golden upward arrow
            p.setPen(QPen(QColor(250, 204, 21), 2.2))
            ax = cx - 4
            p.drawLine(QPointF(ax, desk_y - 12), QPointF(ax, hand_side_y + 10))
            p.drawLine(QPointF(ax, hand_side_y + 10), QPointF(ax - 5, hand_side_y + 16))
            p.drawLine(QPointF(ax, hand_side_y + 10), QPointF(ax + 5, hand_side_y + 16))
            p.setFont(QFont("Segoe UI", 7.5, QFont.Weight.Bold))
            p.setPen(QColor(250, 204, 21))
            p.drawText(QRectF(ax + 8, hand_side_y + 6, 78, 16), Qt.AlignmentFlag.AlignLeft, "+15-20 cm")

        _draw_qt_side_hand(p, cx - 10, hand_side_y, 62.0, l_col, facing_right=True)

        # --- BOTTOM PANEL: Top-down exact hand posture drawing (as seen by webcam!) ---
        bot_box = QRectF(10, 160, w - 20, 152)
        p.setBrush(QColor(10, 17, 32))
        p.setPen(QPen(QColor(56, 189, 248, 120), 1.4))
        p.drawRoundedRect(bot_box, 8, 8)

        p.setFont(QFont("Segoe UI", 7.5, QFont.Weight.Bold))
        p.setPen(QColor(148, 163, 184))
        p.drawText(QRectF(16, 164, w - 32, 14), Qt.AlignmentFlag.AlignLeft, "VISTA DESDE ARRIBA (CÁMARA)")

        # Mini keyboard + mouse reference at top of desk diagram
        kb_rect = QRectF(cx - 56, 182, 86, 18)
        p.setBrush(QColor(30, 41, 59))
        p.setPen(QPen(QColor(71, 85, 105), 1.2))
        p.drawRoundedRect(kb_rect, 3, 3)
        p.setFont(QFont("Segoe UI", 6.5))
        p.setPen(QColor(148, 163, 184))
        p.drawText(kb_rect, Qt.AlignmentFlag.AlignCenter, "TECLADO")
        p.drawRoundedRect(QRectF(cx + 38, 183, 16, 22), 6, 6)

        # Two crisp anatomical 5-finger hands (palms down, fingers pointing UP toward keyboard, thumbs inward!)
        hand_scale = 58.0 if not lifted else 65.0
        hand_cy = 252.0 if not lifted else 248.0
        lx_hand, rx_hand = cx - 50.0, cx + 50.0

        if lifted:
            # Soft elevation rings under lifted hands
            for hx, hc in ((lx_hand, l_col), (rx_hand, r_col)):
                ring = QColor(hc)
                ring.setAlpha(95)
                p.setPen(QPen(ring, 1.5, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(hx, hand_cy), 40, 40)

        _draw_qt_hand(p, lx_hand, hand_cy, hand_scale, is_right=False, stroke_col=l_col, fill_alpha=56, palm_facing_camera=False, label="IZQ")
        _draw_qt_hand(p, rx_hand, hand_cy, hand_scale, is_right=True, stroke_col=r_col, fill_alpha=56, palm_facing_camera=False, label="DER")

        # Inward thumb hint
        p.setFont(QFont("Segoe UI", 7))
        p.setPen(QColor(148, 163, 184))
        p.drawText(QRectF(14, bot_box.bottom() - 18, w - 28, 15), Qt.AlignmentFlag.AlignCenter, "Palmas abajo · Pulgares hacia adentro")

        # Footer instruction
        tips = {
            0: "1. Apoya palmas abiertas sobre la mesa\n2. Levántalas ~15-20 cm hacia la cámara",
            1: "Extiende los 5 dedos con las palmas\nhacia abajo dentro de las siluetas",
            2: "Mantén palmas abiertas y súbelas\n~15-20 cm (sin salir de la cámara)",
            3: "Listo: Click Der / F7 gira cámara\nWASD camina · Manos calibradas!",
        }
        p.setFont(QFont("Segoe UI", 8.5))
        p.setPen(QColor(203, 213, 225))
        p.drawText(QRectF(10, 318, w - 20, 46), Qt.AlignmentFlag.AlignCenter, tips.get(self._stage, ""))

    def _paint_frontal_mode(self, p: QPainter, w: float, h: float) -> None:
        cx = w * 0.5
        titles = {
            0: "GUÍA FRONTAL (CARA + MANOS)",
            1: "PASO 1: CENTRA TU ROSTRO",
            2: "PASO 2: PALMAS ABIERTAS",
            3: "¡CALIBRACIÓN COMPLETA!",
        }
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.setPen(QColor(56, 189, 248) if self._stage < 3 else QColor(74, 222, 128))
        p.drawText(QRectF(8, 8, w - 16, 22), Qt.AlignmentFlag.AlignCenter, titles.get(self._stage, ""))

        # Desk line & seated silhouette
        desk_y = 266.0
        p.setPen(QPen(QColor(71, 85, 105), 3))
        p.drawLine(QPointF(18, desk_y), QPointF(w - 18, desk_y))
        p.setFont(QFont("Segoe UI", 7.5))
        p.setPen(QColor(100, 116, 139))
        p.drawText(QRectF(8, desk_y + 4, w - 16, 15), Qt.AlignmentFlag.AlignCenter, "Codos apoyados en el escritorio")

        # Torso
        p.setBrush(QColor(30, 41, 59))
        p.setPen(QPen(QColor(71, 85, 105), 1.8))
        p.drawRoundedRect(QRectF(cx - 38, 152, 76, 112), 20, 20)

        # Head
        head_cy = 96.0
        head_r = 28.0
        head_col = QColor(74, 222, 128) if (self._stage == 1 and self._face_ok) or self._stage >= 2 else QColor(56, 189, 248)
        if self._stage in (0, 1):
            p.setPen(QPen(head_col, 2.2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, head_cy), head_r + 9, head_r + 11)

        p.setBrush(QColor(22, 33, 52))
        p.setPen(QPen(head_col, 2.2))
        p.drawEllipse(QPointF(cx, head_cy), head_r, head_r)
        p.setBrush(head_col)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx - 9, head_cy - 3), 3, 3)
        p.drawEllipse(QPointF(cx + 9, head_cy - 3), 3, 3)

        # Forearms from elbows resting on desk up to open palms
        l_elbow = QPointF(cx - 72, desk_y - 3)
        r_elbow = QPointF(cx + 72, desk_y - 3)
        l_hand = QPointF(cx - 64, 194)
        r_hand = QPointF(cx + 64, 194)
        p.setPen(QPen(QColor(100, 116, 139), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(cx - 36, 174), l_elbow)
        p.drawLine(QPointF(cx + 36, 174), r_elbow)
        p.drawLine(l_elbow, QPointF(l_hand.x(), l_hand.y() + 26))
        p.drawLine(r_elbow, QPointF(r_hand.x(), r_hand.y() + 26))

        if self._stage >= 2:
            p.setPen(QPen(QColor(250, 204, 21, 175), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(cx, head_cy + 12), l_hand)
            p.drawLine(QPointF(cx, head_cy + 12), r_hand)

        l_col = QColor(74, 222, 128) if self._left_ok or self._stage == 3 else QColor(34, 211, 238)
        r_col = QColor(74, 222, 128) if self._right_ok or self._stage == 3 else QColor(251, 146, 60)

        # Anatomical 5-finger open-palm hands facing the camera (thumbs inward!)
        _draw_qt_hand(p, l_hand.x(), l_hand.y(), 52.0, is_right=False, stroke_col=l_col, fill_alpha=60, palm_facing_camera=True, label="IZQ")
        _draw_qt_hand(p, r_hand.x(), r_hand.y(), 52.0, is_right=True, stroke_col=r_col, fill_alpha=60, palm_facing_camera=True, label="DER")

        tips = {
            0: "1. Mira recto al monitor\n2. Apoya codos y muestra ambas\npalmas abiertas frente al pecho",
            1: "Centra tu cara en el óvalo\ny mira al frente sin moverte",
            2: "Palmas abiertas hacia la cámara\ncon los 5 dedos separados",
            3: "Distancia cara ↔ manos\ncalibrada correctamente",
        }
        p.setFont(QFont("Segoe UI", 8.5))
        p.setPen(QColor(203, 213, 225))
        p.drawText(QRectF(10, 294, w - 20, 66), Qt.AlignmentFlag.AlignCenter, tips.get(self._stage, ""))


class CalibrationWizardDialog(QDialog):
    """Visual interactive 2-step calibration with anatomical hand guides and safe Step-2 lift gating."""

    def __init__(self, pipeline: TrackingPipeline, parent=None) -> None:
        super().__init__(parent)
        self._pipeline = pipeline
        self._mount_mode = pipeline.config.camera.mount_mode
        self._is_desk = self._mount_mode == "desk_topdown"

        mode_title = "Modo Mesa (Top-Down)" if self._is_desk else "Modo Frontal (Cara + Manos)"
        self.setWindowTitle(f"Calibración Visual — {mode_title}")
        self.resize(980, 610)
        self.setModal(True)

        self._stage = 0  # 0=ready, 1=step1, 2=step2, 3=done
        self._head_pos_samples: list[np.ndarray] = []
        self._head_rot_samples: list[np.ndarray] = []
        self._step1_left: list[np.ndarray] = []
        self._step1_right: list[np.ndarray] = []
        self._step2_left: list[np.ndarray] = []
        self._step2_right: list[np.ndarray] = []
        self._target_samples = 26
        self._transition_until = 0.0
        self._min_desk_lift_m = 0.05  # Require >=5 cm real upward lift before recording Step 2!

        root = QVBoxLayout(self)

        # Step indicator pills adapted to active camera mount mode
        pills_row = QHBoxLayout()
        if self._is_desk:
            pill_labels = ("1. Palmas sobre la Mesa", "2. Levantar +15-20 cm", "3. ¡Listo para Jugar!")
        else:
            pill_labels = ("1. Centrar Cabeza", "2. Palmas Abiertas", "3. ¡Calibrado!")
        self._pills = [self._make_pill(t) for t in pill_labels]
        for pill in self._pills:
            pills_row.addWidget(pill)
        root.addLayout(pills_row)

        # Main visual area
        mid = QHBoxLayout()
        cam_frame = QFrame()
        cam_frame.setStyleSheet("background: #020617; border: 1px solid #334155; border-radius: 8px;")
        cam_lay = QVBoxLayout(cam_frame)
        cam_lay.setContentsMargins(6, 6, 6, 6)
        self._lbl_cam = QLabel("Iniciando vista de cámara...")
        self._lbl_cam.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_cam.setMinimumSize(620, 400)
        cam_lay.addWidget(self._lbl_cam)
        mid.addWidget(cam_frame, 1)

        side_col = QVBoxLayout()
        self._pose_diagram = PoseIllustrationWidget(mount_mode=self._mount_mode)
        side_col.addWidget(self._pose_diagram)

        self._badge_primary = self._make_sensor_badge(
            "Modo: Mesa (Mouse + Teclado)" if self._is_desk else "Rostro: esperando..."
        )
        self._badge_left = self._make_sensor_badge("Mano Izq: esperando...")
        self._badge_right = self._make_sensor_badge("Mano Der: esperando...")
        side_col.addWidget(self._badge_primary)
        side_col.addWidget(self._badge_left)
        side_col.addWidget(self._badge_right)
        side_col.addStretch()
        mid.addLayout(side_col)
        root.addLayout(mid, 1)

        intro_text = (
            "Coloca tus manos igual que en el dibujo (palmas abajo, dedos abiertos, pulgares hacia adentro) y pulsa 'Iniciar Calibración'."
            if self._is_desk
            else "Colócate frente al monitor siguiendo el dibujo. Pulsa 'Iniciar Calibración' y alinea tu rostro y palmas con las siluetas."
        )
        self._banner = QLabel(intro_text)
        self._banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._banner.setWordWrap(True)
        self._banner.setStyleSheet(
            "font-size: 13.5px; font-weight: bold; color: #f8fafc; background: #1e293b; "
            "border: 1px solid #38bdf8; border-radius: 6px; padding: 8px;"
        )
        root.addWidget(self._banner)

        btns = QHBoxLayout()
        self._btn_start = QPushButton("Iniciar Calibración (5 s)")
        self._btn_start.setObjectName("primary")
        self._btn_start.clicked.connect(self._begin)
        self._btn_apply = QPushButton("Guardar y Usar")
        self._btn_apply.setObjectName("primary")
        self._btn_apply.setVisible(False)
        self._btn_apply.clicked.connect(self.accept)
        self._btn_cancel = QPushButton("Cancelar")
        self._btn_cancel.clicked.connect(self.reject)
        btns.addWidget(self._btn_start)
        btns.addWidget(self._btn_apply)
        btns.addStretch()
        btns.addWidget(self._btn_cancel)
        root.addLayout(btns)

        self._update_step_pills()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @staticmethod
    def _make_pill(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("padding: 6px 12px; border-radius: 14px; background: #1e293b; color: #94a3b8; font-weight: bold;")
        return lbl

    @staticmethod
    def _make_sensor_badge(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("padding: 5px 8px; border-radius: 6px; background: #1e293b; color: #94a3b8; font-size: 12px;")
        return lbl

    def _set_badge(self, lbl: QLabel, text: str, ok: bool) -> None:
        col = "#4ade80" if ok else "#94a3b8"
        border = "#22c55e" if ok else "#334155"
        lbl.setText(text)
        lbl.setStyleSheet(
            f"padding: 5px 8px; border-radius: 6px; background: #1e293b; "
            f"color: {col}; border: 1px solid {border}; font-size: 12px; font-weight: bold;"
        )

    def _update_step_pills(self) -> None:
        for i, pill in enumerate(self._pills):
            step_num = i + 1
            if self._stage == 3 or self._stage > step_num:
                pill.setStyleSheet("padding: 6px 12px; border-radius: 14px; background: #15803d; color: #ffffff; font-weight: bold;")
            elif self._stage == step_num:
                pill.setStyleSheet("padding: 6px 12px; border-radius: 14px; background: #0284c7; color: #ffffff; font-weight: bold;")
            else:
                pill.setStyleSheet("padding: 6px 12px; border-radius: 14px; background: #1e293b; color: #64748b; font-weight: bold;")

    def _begin(self) -> None:
        if not self._pipeline.is_running:
            try:
                self._pipeline.start()
            except Exception as exc:
                self._banner.setText(f"No se pudo iniciar la cámara: {exc}")
                return
        self._stage = 1
        self._head_pos_samples.clear()
        self._head_rot_samples.clear()
        self._step1_left.clear()
        self._step1_right.clear()
        self._step2_left.clear()
        self._step2_right.clear()
        self._transition_until = 0.0
        self._btn_start.setText("Reiniciar Calibración")
        self._btn_apply.setVisible(False)
        if self._is_desk:
            self._banner.setText(
                "PASO 1/2: Coloca AMBAS manos planas sobre la mesa (palmas abajo, dedos abiertos) dentro de las siluetas..."
            )
        else:
            self._banner.setText("PASO 1/2: Coloca tu rostro dentro del óvalo y mira recto al monitor...")
        self._update_step_pills()

    def _desk_ref_y(self) -> float | None:
        if not (self._step1_left and self._step1_right):
            return None
        return 0.5 * (
            float(np.median([p[1] for p in self._step1_left]))
            + float(np.median([p[1] for p in self._step1_right]))
        )

    def _tick(self) -> None:
        snap = self._pipeline.latest_snapshot
        if snap is None:
            if not self._pipeline.is_running:
                self._lbl_cam.setText("Cámara apagada.\nPulsa 'Iniciar Calibración (5 s)' para encenderla automáticamente.")
            return

        now = time.perf_counter()
        l_ok = snap.left_hand.raw_world_pos is not None
        r_ok = snap.right_hand.raw_world_pos is not None
        face_ok = snap.head_detected
        desk_y_ref = self._desk_ref_y()
        live_lift_cm = 0.0

        if self._is_desk:
            self._set_badge(self._badge_primary, "Cámara Mesa: ACTIVA (Mouse + WASD)", True)
            l_txt = "No visible"
            r_txt = "No visible"
            if l_ok and snap.left_hand.raw_world_pos is not None:
                l_txt = f"OK ({float(np.linalg.norm(snap.left_hand.raw_world_pos)) * 100:.0f} cm)"
            if r_ok and snap.right_hand.raw_world_pos is not None:
                r_txt = f"OK ({float(np.linalg.norm(snap.right_hand.raw_world_pos)) * 100:.0f} cm)"
            self._set_badge(self._badge_left, f"Mano Izq: {l_txt}", l_ok)
            self._set_badge(self._badge_right, f"Mano Der: {r_txt}", r_ok)
            if desk_y_ref is not None and l_ok and r_ok:
                assert snap.left_hand.raw_world_pos is not None
                assert snap.right_hand.raw_world_pos is not None
                mean_y = 0.5 * (float(snap.left_hand.raw_world_pos[1]) + float(snap.right_hand.raw_world_pos[1]))
                live_lift_cm = (mean_y - desk_y_ref) * 100.0
        else:
            face_dist_cm = abs(float(snap.head_raw_pos_world[2])) * 100.0
            self._set_badge(self._badge_primary, f"Rostro: {'OK' if face_ok else 'No detectado'} ({face_dist_cm:.0f} cm)", face_ok)
            l_txt = "No visible"
            r_txt = "No visible"
            if l_ok and snap.left_hand.raw_world_pos is not None:
                ld = float(np.linalg.norm(snap.left_hand.raw_world_pos - snap.head_raw_pos_world)) * 100.0
                l_txt = f"OK ({ld:.0f} cm de cara)"
            if r_ok and snap.right_hand.raw_world_pos is not None:
                rd = float(np.linalg.norm(snap.right_hand.raw_world_pos - snap.head_raw_pos_world)) * 100.0
                r_txt = f"OK ({rd:.0f} cm de cara)"
            self._set_badge(self._badge_left, f"Mano Izq: {l_txt}", l_ok)
            self._set_badge(self._badge_right, f"Mano Der: {r_txt}", r_ok)

        step_progress = 0.0
        if self._is_desk:
            if self._stage == 1:
                if l_ok and r_ok:
                    assert snap.left_hand.raw_world_pos is not None
                    assert snap.right_hand.raw_world_pos is not None
                    self._step1_left.append(snap.left_hand.raw_world_pos.copy())
                    self._step1_right.append(snap.right_hand.raw_world_pos.copy())
                step_progress = len(self._step1_left) / self._target_samples
                if len(self._step1_left) >= self._target_samples:
                    self._stage = 2
                    # Give the user 1.4s to read Step 2 and lift hands before sampling!
                    self._transition_until = now + 1.4
                    self._banner.setText(
                        "PASO 2/2: ¡Muy bien! Ahora LEVANTA ambas manos ~15-20 cm sobre la mesa y mantenlas quietas..."
                    )
                    self._update_step_pills()
            elif self._stage == 2:
                waiting_pause = now < self._transition_until
                lifted_enough = (live_lift_cm / 100.0) >= self._min_desk_lift_m
                if not waiting_pause and l_ok and r_ok and lifted_enough:
                    assert snap.left_hand.raw_world_pos is not None
                    assert snap.right_hand.raw_world_pos is not None
                    self._step2_left.append(snap.left_hand.raw_world_pos.copy())
                    self._step2_right.append(snap.right_hand.raw_world_pos.copy())
                elif not waiting_pause and l_ok and r_ok and not lifted_enough:
                    self._banner.setText(
                        f"PASO 2/2: Sube un poco más ambas manos sobre la mesa (actual: {live_lift_cm:+.0f} cm · sube al menos +6 cm)..."
                    )
                step_progress = len(self._step2_left) / self._target_samples
                if len(self._step2_left) >= self._target_samples:
                    self._complete_desk_calibration()
        else:
            if self._stage == 1:
                if face_ok:
                    self._head_pos_samples.append(snap.head_raw_pos_world.copy())
                    self._head_rot_samples.append(snap.head_raw_rot_wxyz.copy())
                step_progress = len(self._head_pos_samples) / self._target_samples
                if len(self._head_pos_samples) >= self._target_samples:
                    self._stage = 2
                    self._transition_until = now + 1.2
                    self._banner.setText(
                        "PASO 2/2: Apoya los codos y abre AMBAS palmas dentro de las siluetas Cyan y Ámbar..."
                    )
                    self._update_step_pills()
            elif self._stage == 2:
                if now >= self._transition_until and face_ok and l_ok and r_ok:
                    assert snap.left_hand.raw_world_pos is not None
                    assert snap.right_hand.raw_world_pos is not None
                    self._step2_left.append(snap.left_hand.raw_world_pos - snap.head_raw_pos_world)
                    self._step2_right.append(snap.right_hand.raw_world_pos - snap.head_raw_pos_world)
                step_progress = len(self._step2_left) / self._target_samples
                if len(self._step2_left) >= self._target_samples:
                    self._complete_frontal_calibration()

        self._pose_diagram.set_state(self._stage, face_ok, l_ok, r_ok, step_progress, live_lift_cm)

        if snap.preview_bgr is not None:
            vis = self._draw_desk_overlay(snap, step_progress, live_lift_cm) if self._is_desk else self._draw_frontal_overlay(snap, step_progress)
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(
                self._lbl_cam.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self._lbl_cam.setPixmap(pix)

    def _draw_desk_overlay(self, snap: TrackingFrameSnapshot, progress: float, live_lift_cm: float) -> np.ndarray:
        vis = snap.preview_bgr.copy()
        h, w = vis.shape[:2]
        overlay = vis.copy()

        # Desk workspace guide box
        cv2.rectangle(overlay, (int(w * 0.06), int(h * 0.10)), (int(w * 0.94), int(h * 0.90)), (70, 120, 160), 2)
        cv2.putText(
            overlay,
            "ADELANTE (hacia el monitor)",
            (int(w * 0.33), int(h * 0.075)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 220, 255),
            2,
            cv2.LINE_AA,
        )

        # Target circles + 5-finger hand silhouettes for Left & Right hands on desk
        lx, ly = int(w * 0.30), int(h * 0.56)
        rx_h, ry_h = int(w * 0.70), int(h * 0.56)
        rad = int(min(w, h) * 0.15) if self._stage != 2 else int(min(w, h) * 0.17)
        hand_scale = float(rad) * 1.05

        l_ok = snap.left_hand.raw_world_pos is not None
        r_ok = snap.right_hand.raw_world_pos is not None
        l_col = (80, 245, 130) if l_ok else (245, 210, 50)
        r_col = (80, 245, 130) if r_ok else (55, 155, 250)

        cv2.circle(overlay, (lx, ly), rad, l_col, 2, cv2.LINE_AA)
        cv2.circle(overlay, (rx_h, ry_h), rad, r_col, 2, cv2.LINE_AA)
        _draw_cv_hand_silhouette(overlay, lx, ly + 8, hand_scale, is_right=False, color_bgr=l_col, thickness=2)
        _draw_cv_hand_silhouette(overlay, rx_h, ry_h + 8, hand_scale, is_right=True, color_bgr=r_col, thickness=2)

        tag = "SUBE +15cm (PALMAS ABAJO)" if self._stage == 2 else "PALMAS PLANAS SOBRE MESA"
        cv2.putText(overlay, "IZQ", (lx - 22, ly - rad - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.72, l_col, 2, cv2.LINE_AA)
        cv2.putText(overlay, "DER", (rx_h - 24, ry_h - rad - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.72, r_col, 2, cv2.LINE_AA)
        cv2.putText(overlay, tag, (int(w * 0.28), ly + rad + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 235, 250), 2, cv2.LINE_AA)

        # Live vertical lift bar during Step 2 so user sees cm lifted in real time
        desk_y_ref = self._desk_ref_y()
        if self._stage == 2 and desk_y_ref is not None:
            bx, by_top, by_bot = w - 42, int(h * 0.22), int(h * 0.78)
            bar_h = by_bot - by_top
            cv2.rectangle(overlay, (bx - 12, by_top), (bx + 12, by_bot), (30, 41, 59), -1)
            cv2.rectangle(overlay, (bx - 12, by_top), (bx + 12, by_bot), (100, 116, 139), 2)
            # Target zone marker (+15 cm on 0..25 cm gauge)
            tgt_y = int(by_bot - (15.0 / 25.0) * bar_h)
            cv2.line(overlay, (bx - 16, tgt_y), (bx + 16, tgt_y), (80, 245, 130), 2)
            fill_frac = float(np.clip(live_lift_cm / 25.0, 0.0, 1.0))
            fill_y = int(by_bot - fill_frac * bar_h)
            bar_col = (80, 245, 130) if live_lift_cm >= 5.0 else (40, 180, 255)
            cv2.rectangle(overlay, (bx - 9, fill_y), (bx + 9, by_bot - 2), bar_col, -1)
            cv2.putText(overlay, f"{live_lift_cm:+.0f}cm", (bx - 36, by_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, bar_col, 2, cv2.LINE_AA)

        # Draw live hand markers
        for hand, col in ((snap.left_hand, (245, 210, 50)), (snap.right_hand, (55, 155, 250))):
            if hand.wrist_uv is not None and hand.raw_world_pos is not None:
                hx, hy = int(hand.wrist_uv[0] * w), int(hand.wrist_uv[1] * h)
                cv2.circle(overlay, (hx, hy), 9, col, -1, cv2.LINE_AA)
                if desk_y_ref is not None:
                    lift_cm = (float(hand.raw_world_pos[1]) - desk_y_ref) * 100.0
                    cv2.putText(
                        overlay,
                        f"{lift_cm:+.0f}cm",
                        (hx - 24, hy - 14),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

        if self._stage in (1, 2) and progress > 0.0:
            sweep = int(360 * min(1.0, progress))
            cv2.ellipse(overlay, (lx, ly), (rad + 8, rad + 8), -90, 0, sweep, (80, 245, 130), 6, cv2.LINE_AA)
            cv2.ellipse(overlay, (rx_h, ry_h), (rad + 8, rad + 8), -90, 0, sweep, (80, 245, 130), 6, cv2.LINE_AA)
            step_lbl = "Midiendo mesa" if self._stage == 1 else "Midiendo altura"
            cv2.putText(
                overlay,
                f"{step_lbl}: {int(progress * 100)}%",
                (int(w * 0.34), int(h * 0.95)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (80, 245, 130),
                2,
                cv2.LINE_AA,
            )

        if self._stage == 3:
            cv2.rectangle(overlay, (20, h - 74), (w - 20, h - 18), (20, 90, 45), -1)
            cv2.putText(
                overlay,
                "MESA CALIBRADA! Pulsa 'Guardar y Usar' y juega con Mouse + WASD + Manos.",
                (28, h - 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (240, 255, 245),
                2,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.88, vis, 0.12, 0.0, vis)
        return vis

    def _draw_frontal_overlay(self, snap: TrackingFrameSnapshot, progress: float) -> np.ndarray:
        vis = snap.preview_bgr.copy()
        h, w = vis.shape[:2]
        cx, cy_face = int(w * 0.50), int(h * 0.34)
        rx, ry = int(w * 0.11), int(h * 0.20)
        overlay = vis.copy()

        if self._stage in (0, 1):
            col = (80, 235, 130) if snap.head_detected else (240, 190, 56)
            cv2.ellipse(overlay, (cx, cy_face), (rx, ry), 0, 0, 360, col, 3, cv2.LINE_AA)
            cv2.line(overlay, (cx - 16, cy_face), (cx + 16, cy_face), col, 2, cv2.LINE_AA)
            cv2.line(overlay, (cx, cy_face - 16), (cx, cy_face + 16), col, 2, cv2.LINE_AA)
            if self._stage == 1 and progress > 0.0:
                sweep = int(360 * min(1.0, progress))
                cv2.ellipse(overlay, (cx, cy_face), (rx + 10, ry + 10), -90, 0, sweep, (80, 245, 130), 6, cv2.LINE_AA)
                cv2.putText(
                    overlay, f"{int(progress * 100)}%", (cx - 28, cy_face + ry + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (80, 245, 130), 2, cv2.LINE_AA,
                )

        if self._stage in (0, 2, 3):
            face_u, face_v = snap.head_nose_uv if snap.head_detected else (0.50, 0.34)
            fx, fy = int(face_u * w), int(face_v * h)
            lx = int(np.clip(fx - w * 0.22, w * 0.14, w * 0.42))
            ly = int(np.clip(fy + h * 0.28, h * 0.45, h * 0.78))
            rx_h = int(np.clip(fx + w * 0.22, w * 0.58, w * 0.86))
            rad = int(min(w, h) * 0.13)
            hand_scale = float(rad) * 0.98

            l_ok = snap.left_hand.raw_world_pos is not None
            r_ok = snap.right_hand.raw_world_pos is not None
            l_col = (80, 245, 130) if l_ok else (245, 210, 50)
            r_col = (80, 245, 130) if r_ok else (55, 155, 250)

            cv2.circle(overlay, (lx, ly), rad, l_col, 2, cv2.LINE_AA)
            cv2.circle(overlay, (rx_h, ly), rad, r_col, 2, cv2.LINE_AA)
            _draw_cv_hand_silhouette(overlay, lx, ly + 6, hand_scale, is_right=False, color_bgr=l_col, thickness=2)
            _draw_cv_hand_silhouette(overlay, rx_h, ly + 6, hand_scale, is_right=True, color_bgr=r_col, thickness=2)
            cv2.putText(overlay, "IZQ", (lx - 22, ly - rad - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.70, l_col, 2, cv2.LINE_AA)
            cv2.putText(overlay, "DER", (rx_h - 24, ly - rad - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.70, r_col, 2, cv2.LINE_AA)

            for hand, col in ((snap.left_hand, (245, 210, 50)), (snap.right_hand, (55, 155, 250))):
                if hand.wrist_uv is not None and hand.raw_world_pos is not None:
                    hx, hy = int(hand.wrist_uv[0] * w), int(hand.wrist_uv[1] * h)
                    cv2.line(overlay, (fx, fy), (hx, hy), (70, 225, 250), 2, cv2.LINE_AA)
                    cv2.circle(overlay, (hx, hy), 9, col, -1, cv2.LINE_AA)
                    dist_cm = float(np.linalg.norm(hand.raw_world_pos - snap.head_raw_pos_world)) * 100.0
                    mx, my = (fx + hx) // 2, (fy + hy) // 2
                    cv2.putText(
                        overlay, f"{dist_cm:.0f}cm", (mx - 20, my - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
                    )

            if self._stage == 2 and progress > 0.0:
                sweep = int(360 * min(1.0, progress))
                cv2.ellipse(overlay, (lx, ly), (rad + 8, rad + 8), -90, 0, sweep, (80, 245, 130), 5, cv2.LINE_AA)
                cv2.ellipse(overlay, (rx_h, ly), (rad + 8, rad + 8), -90, 0, sweep, (80, 245, 130), 5, cv2.LINE_AA)

        if self._stage == 3:
            cv2.rectangle(overlay, (20, h - 74), (w - 20, h - 18), (20, 90, 45), -1)
            cv2.putText(
                overlay, "LISTO! Distancia cara <-> manos calibrada. Pulsa 'Guardar y Usar'.",
                (34, h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 255, 245), 2, cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.88, vis, 0.12, 0.0, vis)
        return vis

    def _complete_desk_calibration(self) -> None:
        self._stage = 3
        cal = self._pipeline.config.calibration
        l_desk = np.median(np.stack(self._step1_left), axis=0)
        r_desk = np.median(np.stack(self._step1_right), axis=0)
        l_lift = np.median(np.stack(self._step2_left), axis=0)
        r_lift = np.median(np.stack(self._step2_right), axis=0)

        # Midpoint between desk resting plane and raised pose is the comfortable VR neutral center
        l_mid = 0.5 * (l_desk + l_lift)
        r_mid = 0.5 * (r_desk + r_lift)
        lift_span = max(0.08, 0.5 * (abs(float(l_lift[1] - l_desk[1])) + abs(float(r_lift[1] - r_desk[1]))))
        # Scale vertical axis so lifting hands from desk -> comfortable height covers ~0.48m in VR!
        auto_sy = float(np.clip(0.48 / lift_span, 1.35, 3.20))

        cal.desk_left_neutral_pos = tuple(l_mid.tolist())
        cal.desk_right_neutral_pos = tuple(r_mid.tolist())
        cal.desk_lift_span_m = lift_span
        cal.desk_workspace_scale = (
            cal.desk_workspace_scale[0],
            round(auto_sy, 2),
            cal.desk_workspace_scale[2],
        )
        cal.desk_calibrated = True

        self._pipeline.apply_calibration()
        self._pipeline.recenter_head(reset_playspace_yaw=True)
        self._banner.setText(
            f"¡Mesa calibrada! Recorrido vertical medido: {lift_span * 100:.0f} cm (escala Y={auto_sy:.2f}x). "
            "Usa Click Derecho / F7 para girar la cámara con el mouse y WASD para moverte."
        )
        self._btn_apply.setVisible(True)
        self._update_step_pills()

    def _complete_frontal_calibration(self) -> None:
        self._stage = 3
        cal = self._pipeline.config.calibration
        head_med = np.median(np.stack(self._head_pos_samples), axis=0)
        rot_mean = np.mean(np.stack(self._head_rot_samples), axis=0)
        rot_mean = rot_mean / max(1e-9, float(np.linalg.norm(rot_mean)))
        left_rel_med = np.median(np.stack(self._step2_left), axis=0)
        right_rel_med = np.median(np.stack(self._step2_right), axis=0)

        cal.head_neutral_pos = tuple(head_med.tolist())
        cal.head_neutral_rot_wxyz = tuple(rot_mean.tolist())
        cal.left_neutral_pos = tuple(left_rel_med.tolist())
        cal.right_neutral_pos = tuple(right_rel_med.tolist())
        cal.calibrated = True

        self._pipeline.apply_calibration()
        self._pipeline.recenter_head(reset_playspace_yaw=True)

        l_cm = math.sqrt(float(np.sum(left_rel_med ** 2))) * 100.0
        r_cm = math.sqrt(float(np.sum(right_rel_med ** 2))) * 100.0
        self._banner.setText(
            f"¡Calibración lista! Cara a {abs(head_med[2]) * 100:.0f} cm · "
            f"Mano Izq a {l_cm:.0f} cm de tu cara · Mano Der a {r_cm:.0f} cm de tu cara."
        )
        self._btn_apply.setVisible(True)
        self._update_step_pills()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)
