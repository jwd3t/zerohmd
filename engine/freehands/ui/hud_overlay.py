"""Transparent always-on-top click-through HUD overlay floating cleanly over SteamVR VR View."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from freehands.control.pipeline import TrackingFrameSnapshot


class HudOverlayWindow(QWidget):
    """Non-interactive HUD displaying FOV edge alerts, Trigger/Grip gauges & Aerial Joystick reticle."""

    def __init__(self) -> None:
        super().__init__(None)
        self._snapshot: TrackingFrameSnapshot | None = None
        self._haptic_flash: float = 0.0

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_win32_click_through()

    def _apply_win32_click_through(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            user32 = ctypes.windll.user32
            ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)
        except Exception:
            pass

    def update_snapshot(self, snap: TrackingFrameSnapshot) -> None:
        self._snapshot = snap
        if snap.haptic_pulses:
            self._haptic_flash = 1.0
        elif self._haptic_flash > 0.0:
            self._haptic_flash = max(0.0, self._haptic_flash - 0.08)
        self.update()

    def paintEvent(self, event) -> None:
        snap = self._snapshot
        if snap is None:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()

        # 1. Subtle screen-edge warning bars when either hand approaches camera FOV limit
        if snap.left_hand.near_fov_edge:
            p.fillRect(QRectF(0, h * 0.2, 10, h * 0.6), QColor(245, 158, 11, 180))
        if snap.right_hand.near_fov_edge:
            p.fillRect(QRectF(w - 10, h * 0.2, 10, h * 0.6), QColor(245, 158, 11, 180))

        # 2. Compact bottom-center translucent status pill
        pill_w, pill_h = 460, 68
        px = (w - pill_w) * 0.5
        py = h - pill_h - 28
        border_col = QColor(56, 189, 248, 210)
        if self._haptic_flash > 0.1:
            border_col = QColor(74, 222, 128, 245)
        elif snap.clutch_active or snap.paused:
            border_col = QColor(248, 113, 113, 230)

        p.setBrush(QColor(15, 23, 42, 175))
        p.setPen(QPen(border_col, 2.0))
        p.drawRoundedRect(QRectF(px, py, pill_w, pill_h), 12, 12)

        # Left & Right mini bars
        self._draw_hand_mini(p, px + 14, py + 12, "L", snap.left_hand, QColor(34, 211, 238))
        self._draw_hand_mini(p, px + pill_w - 154, py + 12, "R", snap.right_hand, QColor(251, 146, 60))

        # Center status / Virtual Aerial Joystick reticle
        cx = px + pill_w * 0.5
        cy = py + pill_h * 0.5
        joy_hand = snap.left_hand if snap.left_hand.joystick_active else (
            snap.right_hand if snap.right_hand.joystick_active else None
        )
        if joy_hand is not None:
            r = 22.0
            p.setPen(QPen(QColor(250, 204, 21, 220), 1.8))
            p.setBrush(QColor(30, 41, 59, 160))
            p.drawEllipse(QRectF(cx - r, cy - r, 2 * r, 2 * r))
            dx = joy_hand.thumbstick_x * (r - 5)
            dy = -joy_hand.thumbstick_y * (r - 5)
            p.setBrush(QColor(250, 204, 21, 245))
            p.drawEllipse(QRectF(cx + dx - 5, cy + dy - 5, 10, 10))
        else:
            p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            p.setPen(QColor(226, 232, 240))
            badge = "PAUSA" if snap.paused else ("CLUTCH" if snap.clutch_active else f"{snap.pipeline_fps:.0f} FPS")
            p.drawText(QRectF(cx - 58, py + 10, 116, 22), Qt.AlignmentFlag.AlignCenter, badge)
            p.setFont(QFont("Segoe UI", 8))
            p.setPen(QColor(148, 163, 184))
            p.drawText(
                QRectF(cx - 66, py + 34, 132, 20),
                Qt.AlignmentFlag.AlignCenter,
                f"Yaw {snap.vr_yaw_deg:+.0f}° | F8 Recenter",
            )

        p.end()

    @staticmethod
    def _draw_hand_mini(p: QPainter, x: float, y: float, label: str, hand, color: QColor) -> None:
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.setPen(QColor(148, 163, 184) if hand.occluded else color)
        p.drawText(QRectF(x, y, 22, 42), Qt.AlignmentFlag.AlignVCenter, label)

        bx = x + 22
        bw = 112.0
        # Trigger bar
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(30, 41, 59, 200))
        p.drawRoundedRect(QRectF(bx, y + 6, bw, 12), 4, 4)
        p.setBrush(QColor(244, 63, 94) if hand.trigger_clicked else color)
        p.drawRoundedRect(QRectF(bx, y + 6, bw * max(0.0, min(1.0, hand.trigger)), 12), 4, 4)

        # Grip bar
        p.setBrush(QColor(30, 41, 59, 200))
        p.drawRoundedRect(QRectF(bx, y + 26, bw, 12), 4, 4)
        p.setBrush(QColor(74, 222, 128) if hand.grip_engaged else QColor(148, 163, 184))
        p.drawRoundedRect(QRectF(bx, y + 26, bw * max(0.0, min(1.0, hand.grip)), 12), 4, 4)
