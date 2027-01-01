"""ZeroHMD Studio main PySide6 desktop window."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from zerohmd.config.models import AppConfig
from zerohmd.config.profiles import get_builtin_profiles
from zerohmd.control.pipeline import HandSnapshot, TrackingFrameSnapshot, TrackingPipeline
from zerohmd.paths import avatars_dir as resolve_avatars_dir
from zerohmd.paths import data_dir as resolve_data_dir
from zerohmd.ui.calibration_wizard import CalibrationWizardDialog
from zerohmd.ui.vrchat_viewport import VRChatAvatarViewport, list_available_avatars

DARK_STYLESHEET = """
QMainWindow, QWidget { background-color: #0f172a; color: #e2e8f0; font-family: 'Segoe UI'; font-size: 13px; }
QGroupBox { border: 1px solid #334155; border-radius: 8px; margin-top: 10px; padding: 10px; font-weight: bold; color: #38bdf8; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QPushButton { background-color: #1e293b; border: 1px solid #475569; border-radius: 6px; padding: 6px 12px; color: #f8fafc; }
QPushButton:hover { background-color: #334155; border-color: #38bdf8; }
QPushButton#primary { background-color: #0284c7; border-color: #38bdf8; font-weight: bold; }
QPushButton#primary:hover { background-color: #0369a1; }
QPushButton#danger { background-color: #991b1b; border-color: #f87171; }
QComboBox, QDoubleSpinBox, QTextEdit { background-color: #1e293b; border: 1px solid #475569; border-radius: 5px; padding: 4px; color: #f8fafc; }
QProgressBar { border: 1px solid #334155; border-radius: 4px; background: #1e293b; text-align: center; height: 16px; }
QProgressBar::chunk { background-color: #0ea5e9; border-radius: 3px; }
QTabWidget::pane { border: 1px solid #334155; border-radius: 6px; }
QTabBar::tab { background: #1e293b; color: #94a3b8; padding: 8px 16px; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; }
QTabBar::tab:selected { background: #0284c7; color: #ffffff; font-weight: bold; }
"""


class StudioMainWindow(QMainWindow):
    """Main desktop dashboard for ZeroHMD MoCap Engine, 3D Sandbox, Calibration & SteamVR."""

    def __init__(self, config_path: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("ZeroHMD Studio — Motor MoCap Webcam + SteamVR")
        self.resize(1360, 840)
        self.setStyleSheet(DARK_STYLESHEET)

        self._config_path = config_path or (resolve_data_dir() / "config.json")
        self.config = AppConfig.load(self._config_path)
        self._profiles = get_builtin_profiles()

        self._pipeline = TrackingPipeline(
            config=self.config,
            on_status=self._set_status_async,
        )
        self._pending_status: str = "Listo. Pulsa 'Iniciar Tracking' para comenzar."
        self._hud = None
        self._audio = None
        self._prev_clicks = [False, False]
        self._prev_grips = [False, False]
        self._last_pushed_snap: TrackingFrameSnapshot | None = None

        self._init_optional_feedback()
        self._build_ui()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(16)  # ~60 Hz UI refresh decoupled from tracking thread
        self._ui_timer.timeout.connect(self._refresh_ui)
        self._ui_timer.start()

    def _init_optional_feedback(self) -> None:
        try:
            from zerohmd.ui.audio_feedback import AudioFeedback

            self._audio = AudioFeedback(enabled=self.config.audio_feedback_enabled)
        except Exception:
            self._audio = None

        try:
            from zerohmd.ui.hud_overlay import HudOverlayWindow

            self._hud = HudOverlayWindow()
        except Exception:
            self._hud = None

    def _set_status_async(self, text: str) -> None:
        self._pending_status = text

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # Top control toolbar
        bar = QHBoxLayout()
        self._btn_toggle = QPushButton("Iniciar Tracking")
        self._btn_toggle.setObjectName("primary")
        self._btn_toggle.clicked.connect(self._toggle_tracking)
        bar.addWidget(self._btn_toggle)

        bar.addWidget(QLabel("Cámara:"))
        self._combo_mount = QComboBox()
        self._combo_mount.addItem("Mesa / Top-Down (Mouse+Teclado)", userData="desk_topdown")
        self._combo_mount.addItem("Frontal (Face Tracking + Manos)", userData="frontal")
        self._combo_mount.setCurrentIndex(0 if self.config.camera.mount_mode == "desk_topdown" else 1)
        self._combo_mount.currentIndexChanged.connect(self._on_mount_mode_changed)
        bar.addWidget(self._combo_mount)

        bar.addWidget(QLabel("Perfil:"))
        self._combo_profile = QComboBox()
        for name in self._profiles:
            self._combo_profile.addItem(name)
        self._combo_profile.setCurrentText(self.config.active_profile)
        self._combo_profile.currentTextChanged.connect(self._on_profile_changed)
        bar.addWidget(self._combo_profile)

        btn_cal = QPushButton("Calibrar (5s)")
        btn_cal.clicked.connect(self._open_calibration)
        bar.addWidget(btn_cal)

        btn_rec = QPushButton("Recentrar (F8)")
        btn_rec.clicked.connect(lambda: self._pipeline.recenter_head(True))
        bar.addWidget(btn_rec)

        self._chk_hud = QCheckBox("HUD Flotante")
        self._chk_hud.setChecked(self.config.hud_enabled)
        self._chk_hud.toggled.connect(self._on_hud_toggled)
        bar.addWidget(self._chk_hud)

        self._chk_audio = QCheckBox("Audio Clics")
        self._chk_audio.setChecked(self.config.audio_feedback_enabled)
        self._chk_audio.toggled.connect(self._on_audio_toggled)
        bar.addWidget(self._chk_audio)

        bar.addStretch()
        self._lbl_metrics = QLabel("CAM: 0 FPS | TRACK: 0 FPS | 0.0 ms")
        self._lbl_metrics.setStyleSheet("color: #38bdf8; font-weight: bold;")
        bar.addWidget(self._lbl_metrics)
        root.addLayout(bar)

        # Tabs
        self._tabs = QTabWidget()
        root.addWidget(self._tabs, 1)

        self._tabs.addTab(self._build_live_tab(), "En Vivo + Sandbox 3D")
        self._tabs.addTab(self._build_tuning_tab(), "Cámara, Gestos y Ergonomía")
        self._tabs.addTab(self._build_depth_tab(), "Profundidad 3D (ONNX)")
        self._tabs.addTab(self._build_steamvr_tab(), "Driver SteamVR")

        self._lbl_status = QLabel(self._pending_status)
        self._lbl_status.setStyleSheet("color: #94a3b8; padding: 4px;")
        root.addWidget(self._lbl_status)

    def _build_live_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel: Webcam Preview + Mirror/Handedness Live Toggles + Telemetry Gauges
        left_w = QWidget()
        l_lay = QVBoxLayout(left_w)
        self._lbl_cam = QLabel("Vista de Webcam (inactiva)")
        self._lbl_cam.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_cam.setMinimumSize(440, 300)
        self._lbl_cam.setStyleSheet("background: #020617; border: 1px solid #334155; border-radius: 6px;")
        l_lay.addWidget(self._lbl_cam, 1)

        cam_fix_bar = QHBoxLayout()
        is_desk = self.config.camera.mount_mode == "desk_topdown"
        self._chk_cam_mirror = QCheckBox("Rotar 180° (Mesa)" if is_desk else "Espejo Cámara (Flip)")
        self._chk_cam_mirror.setChecked(
            self.config.camera.desk_rotate_180 if is_desk else self.config.camera.mirror_horizontal
        )
        self._chk_cam_mirror.toggled.connect(self._on_cam_mirror_toggled)
        cam_fix_bar.addWidget(self._chk_cam_mirror)

        self._chk_swap_hands = QCheckBox("Invertir Mano Izq ↔ Der")
        self._chk_swap_hands.setChecked(self.config.camera.swap_handedness)
        self._chk_swap_hands.toggled.connect(self._on_swap_hands_toggled)
        cam_fix_bar.addWidget(self._chk_swap_hands)

        cam_fix_bar.addSpacing(8)
        self._lbl_smooth = QLabel("Suavizado: 55%")
        cam_fix_bar.addWidget(self._lbl_smooth)
        self._slider_smooth = QSlider(Qt.Orientation.Horizontal)
        self._slider_smooth.setRange(0, 100)
        self._slider_smooth.setValue(55)
        self._slider_smooth.setMaximumWidth(115)
        self._slider_smooth.valueChanged.connect(self._on_smooth_changed)
        cam_fix_bar.addWidget(self._slider_smooth)
        cam_fix_bar.addStretch()
        l_lay.addLayout(cam_fix_bar)

        gauges = QHBoxLayout()
        self._l_gauges = self._make_hand_gauge_box("Mano Izquierda (Cyan)")
        self._r_gauges = self._make_hand_gauge_box("Mano Derecha (Ámbar)")
        gauges.addWidget(self._l_gauges["box"])
        gauges.addWidget(self._r_gauges["box"])
        l_lay.addLayout(gauges)

        # Right panel: 1st-Person VR Room (Default: Floating Hands without Body; Optional: VRM Avatar + Mirror)
        right_w = QWidget()
        r_lay = QVBoxLayout(right_w)
        sb_bar = QHBoxLayout()
        self._chk_fp = QCheckBox("1ª Persona")
        self._chk_fp.setChecked(True)  # First-Person by default!
        self._chk_fp.toggled.connect(self._on_first_person_toggled)
        sb_bar.addWidget(self._chk_fp)

        self._combo_renderer = QComboBox()
        self._combo_renderer.addItem("Manos Flotantes (Sin Cuerpo)", userData="floating_hands")
        self._combo_renderer.addItem("Avatar VRM + Espejo", userData="vrm")
        self._combo_renderer.addItem("Técnico 3D (Ejes)", userData="skeleton")
        rm_idx = self._combo_renderer.findData(self.config.render_mode)
        self._combo_renderer.setCurrentIndex(rm_idx if rm_idx >= 0 else 0)
        self._combo_renderer.currentIndexChanged.connect(self._on_renderer_switched)
        sb_bar.addWidget(self._combo_renderer)

        sb_bar.addWidget(QLabel("Avatar:"))
        self._combo_avatar = QComboBox()
        self._combo_avatar.setMinimumWidth(165)
        avatars_dir = resolve_avatars_dir()
        self._avatar_items = list_available_avatars(avatars_dir)
        selected_idx = 0
        for i, (fname, label, neko_def) in enumerate(self._avatar_items):
            self._combo_avatar.addItem(label, userData=(fname, label, neko_def))
            if fname == self.config.active_avatar:
                selected_idx = i
        self._combo_avatar.setCurrentIndex(selected_idx)
        self._combo_avatar.currentIndexChanged.connect(self._on_avatar_selected)
        sb_bar.addWidget(self._combo_avatar)

        self._chk_neko = QCheckBox("Neko")
        self._chk_neko.setChecked(self.config.neko_ears_enabled)
        self._chk_neko.toggled.connect(self._on_neko_toggled)
        sb_bar.addWidget(self._chk_neko)

        sb_bar.addWidget(QLabel("Espejo:"))
        self._combo_mirror = QComboBox()
        self._combo_mirror.addItem("Alta", userData="high")
        self._combo_mirror.addItem("Media", userData="low")
        self._combo_mirror.addItem("Apagado", userData="off")
        self._combo_mirror.currentIndexChanged.connect(self._on_mirror_changed)
        sb_bar.addWidget(self._combo_mirror)

        btn_load_vrm = QPushButton("Cargar .VRM")
        btn_load_vrm.clicked.connect(self._load_custom_vrm)
        sb_bar.addWidget(btn_load_vrm)

        btn_reset_sb = QPushButton("Reiniciar")
        btn_reset_sb.clicked.connect(self._reset_3d_objects)
        sb_bar.addWidget(btn_reset_sb)
        r_lay.addLayout(sb_bar)

        # Single hardware-accelerated WebGL viewport (avoids Qt6 QOpenGLWidget/QWebEngineView black-screen conflict!)
        init_fname = self._avatar_items[selected_idx][0] if self._avatar_items else "Vivi.vrm"
        self._vrchat_view = VRChatAvatarViewport(
            vr_eye_height_m=self.config.calibration.vr_eye_height_m,
            initial_avatar=init_fname,
            neko_ears=self.config.neko_ears_enabled,
            initial_render_mode=self.config.render_mode,
        )
        r_lay.addWidget(self._vrchat_view, 1)

        self._lbl_room_hint = QLabel()
        self._lbl_room_hint.setWordWrap(True)
        self._lbl_room_hint.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self._update_room_hint()
        r_lay.addWidget(self._lbl_room_hint)

        splitter.addWidget(left_w)
        splitter.addWidget(right_w)
        splitter.setSizes([500, 820])
        lay.addWidget(splitter)
        return w

    def _make_hand_gauge_box(self, title: str) -> dict:
        box = QGroupBox(title)
        form = QFormLayout(box)
        trig = QProgressBar()
        trig.setRange(0, 100)
        grip = QProgressBar()
        grip.setRange(0, 100)
        conf = QProgressBar()
        conf.setRange(0, 100)
        info = QLabel("Stick: (0.00, 0.00) | Reposo")
        info.setStyleSheet("font-size: 11px; color: #cbd5e1;")
        form.addRow("Trigger:", trig)
        form.addRow("Grip:", grip)
        form.addRow("Confianza:", conf)
        form.addRow("Estado:", info)
        return {"box": box, "trigger": trig, "grip": grip, "conf": conf, "info": info}

    def _build_tuning_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)

        cam_box = QGroupBox("Curvas de Cámara VR (TrackIR) y Ergonomía")
        cam_form = QFormLayout(cam_box)
        self._spin_cam_pitch = QDoubleSpinBox()
        self._spin_cam_pitch.setRange(-90.0, 25.0)
        self._spin_cam_pitch.setValue(self.config.camera.desk_pitch_deg)
        self._spin_cam_pitch.setSuffix(" °")
        self._spin_cam_pitch.valueChanged.connect(self._apply_tuning)

        self._spin_mouse_sens = QDoubleSpinBox()
        self._spin_mouse_sens.setRange(0.05, 1.0)
        self._spin_mouse_sens.setSingleStep(0.02)
        self._spin_mouse_sens.setValue(self._pipeline.profile.camera_curve.mouse_sensitivity_deg_per_px)
        self._spin_mouse_sens.setSuffix(" °/px")
        self._spin_mouse_sens.valueChanged.connect(self._apply_tuning)

        self._spin_deadzone = QDoubleSpinBox()
        self._spin_deadzone.setRange(0.0, 15.0)
        self._spin_deadzone.setValue(self._pipeline.profile.camera_curve.deadzone_deg)
        self._spin_deadzone.setSuffix(" °")
        self._spin_deadzone.valueChanged.connect(self._apply_tuning)

        self._spin_vr_yaw = QDoubleSpinBox()
        self._spin_vr_yaw.setRange(25.0, 160.0)
        self._spin_vr_yaw.setValue(self._pipeline.profile.camera_curve.max_vr_yaw_deg)
        self._spin_vr_yaw.setSuffix(" °")
        self._spin_vr_yaw.valueChanged.connect(self._apply_tuning)

        self._spin_ws_x = QDoubleSpinBox()
        self._spin_ws_x.setRange(0.6, 3.0)
        self._spin_ws_x.setSingleStep(0.05)
        self._spin_ws_x.setValue(self.config.calibration.workspace_scale[0])
        self._spin_ws_x.valueChanged.connect(self._apply_tuning)

        self._spin_ws_y = QDoubleSpinBox()
        self._spin_ws_y.setRange(0.6, 3.0)
        self._spin_ws_y.setSingleStep(0.05)
        self._spin_ws_y.setValue(self.config.calibration.workspace_scale[1])
        self._spin_ws_y.valueChanged.connect(self._apply_tuning)

        self._spin_ws_z = QDoubleSpinBox()
        self._spin_ws_z.setRange(0.6, 3.0)
        self._spin_ws_z.setSingleStep(0.05)
        self._spin_ws_z.setValue(self.config.calibration.workspace_scale[2])
        self._spin_ws_z.valueChanged.connect(self._apply_tuning)

        cam_form.addRow("Inclinación cámara Mesa:", self._spin_cam_pitch)
        cam_form.addRow("Sensibilidad Mouse-Look:", self._spin_mouse_sens)
        cam_form.addRow("Zona muerta cabeza (Frontal):", self._spin_deadzone)
        cam_form.addRow("Giro VR máximo (±28° físico):", self._spin_vr_yaw)
        cam_form.addRow("Workspace Scaling X (ancho):", self._spin_ws_x)
        cam_form.addRow("Workspace Scaling Y (alto):", self._spin_ws_y)
        cam_form.addRow("Workspace Scaling Z (fondo):", self._spin_ws_z)
        lay.addWidget(cam_box)

        ctrl_box = QGroupBox("Control Dual, Gestos y Perfil de Mandos")
        ctrl_form = QFormLayout(ctrl_box)
        self._chk_hybrid = QCheckBox("Activar Modo Híbrido (WASD + Q/E Snap-Turn)")
        self._chk_hybrid.setChecked(self._pipeline.profile.hybrid_keyboard_enabled)
        self._chk_hybrid.toggled.connect(self._apply_tuning)

        self._chk_aerial = QCheckBox("Activar Joystick Virtual Aéreo (Pulgar + Anular)")
        self._chk_aerial.setChecked(self._pipeline.profile.aerial_joystick_enabled)
        self._chk_aerial.toggled.connect(self._apply_tuning)

        self._chk_gun = QCheckBox("Modo Gatillo Pistola (flexionar índice al agarrar)")
        self._chk_gun.setChecked(self._pipeline.profile.gestures.gun_trigger_mode)
        self._chk_gun.toggled.connect(self._apply_tuning)

        self._combo_ctrl = QComboBox()
        self._combo_ctrl.addItems(["knuckles", "oculus_touch"])
        self._combo_ctrl.setCurrentText(self._pipeline.profile.controller_profile)
        self._combo_ctrl.currentTextChanged.connect(self._apply_tuning)

        self._lbl_prof_desc = QLabel(self._pipeline.profile.description)
        self._lbl_prof_desc.setWordWrap(True)
        self._lbl_prof_desc.setStyleSheet("color: #94a3b8;")

        ctrl_form.addRow(self._chk_hybrid)
        ctrl_form.addRow(self._chk_aerial)
        ctrl_form.addRow(self._chk_gun)
        ctrl_form.addRow("Emulación SteamVR:", self._combo_ctrl)
        ctrl_form.addRow("Descripción:", self._lbl_prof_desc)
        lay.addWidget(ctrl_box)
        return w

    def _build_depth_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("Refinador de Profundidad Neuronal — Depth-Anything-V2 Small (ONNX DirectML)")
        form = QFormLayout(box)

        self._combo_gpu = QComboBox()
        try:
            from zerohmd.tracking.depth_refiner import enumerate_dxgi_adapters

            adapters = enumerate_dxgi_adapters()
            for dev_id, name in adapters:
                self._combo_gpu.addItem(f"[{dev_id}] {name}", userData=dev_id)
        except Exception:
            self._combo_gpu.addItem("[0] Adaptador DirectML por defecto", userData=0)

        self._chk_depth = QCheckBox("Activar Depth-Anything-V2 ONNX (descarga única desde HuggingFace)")
        self._chk_depth.setChecked(self.config.depth.enabled)
        self._chk_depth.toggled.connect(self._on_depth_toggled)

        self._chk_depth_tilt = QCheckBox("Ejecutar solo cuando la palma esté de perfil (ahorra GPU)")
        self._chk_depth_tilt.setChecked(self.config.depth.only_when_tilted)
        self._chk_depth_tilt.toggled.connect(lambda v: setattr(self.config.depth, "only_when_tilted", v))

        self._lbl_depth_info = QLabel(
            "Consejo para tu PC: Selecciona 'AMD Radeon(TM) Graphics' para ejecutar la IA de profundidad "
            "en tu iGPU vía DirectML dejando 0 MB de VRAM consumida en tu NVIDIA RTX 4060."
        )
        self._lbl_depth_info.setWordWrap(True)
        self._lbl_depth_info.setStyleSheet("color: #38bdf8;")

        form.addRow("Adaptador GPU (DirectML):", self._combo_gpu)
        form.addRow(self._chk_depth)
        form.addRow(self._chk_depth_tilt)
        form.addRow(self._lbl_depth_info)
        lay.addWidget(box)
        lay.addStretch()
        return w

    def _build_steamvr_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("Integración Nativa SteamVR / OpenXR (driver_zerohmd.dll)")
        v = QVBoxLayout(box)

        self._txt_steamvr = QTextEdit()
        self._txt_steamvr.setReadOnly(True)
        v.addWidget(self._txt_steamvr)

        btns = QHBoxLayout()
        btn_check = QPushButton("Comprobar Estado SteamVR")
        btn_check.clicked.connect(self._check_steamvr_status)
        btn_install = QPushButton("Instalar Driver en SteamVR")
        btn_install.setObjectName("primary")
        btn_install.clicked.connect(self._install_steamvr_driver)
        btn_uninstall = QPushButton("Desinstalar y Restaurar Backup")
        btn_uninstall.setObjectName("danger")
        btn_uninstall.clicked.connect(self._uninstall_steamvr_driver)
        btns.addWidget(btn_check)
        btns.addWidget(btn_install)
        btns.addWidget(btn_uninstall)
        v.addLayout(btns)
        lay.addWidget(box)
        self._check_steamvr_status()
        return w

    def _toggle_tracking(self) -> None:
        if self._pipeline.is_running:
            self._pipeline.stop()
            self._btn_toggle.setText("Iniciar Tracking")
            self._btn_toggle.setObjectName("primary")
            self._btn_toggle.setStyleSheet("")
            if self._hud is not None:
                self._hud.hide()
            self._pending_status = "Tracking detenido."
        else:
            try:
                self._pipeline.start()
                self._btn_toggle.setText("Detener Tracking")
                self._btn_toggle.setObjectName("danger")
                self._btn_toggle.setStyleSheet("")
                if self._hud is not None and self.config.hud_enabled:
                    self._hud.show()
            except Exception as exc:
                QMessageBox.critical(self, "Error al iniciar tracking", str(exc))

    def _on_profile_changed(self, name: str) -> None:
        self._pipeline.set_profile(name)
        p = self._pipeline.profile
        self._chk_hybrid.blockSignals(True)
        self._chk_aerial.blockSignals(True)
        self._chk_gun.blockSignals(True)
        self._spin_deadzone.blockSignals(True)
        self._spin_vr_yaw.blockSignals(True)
        self._combo_ctrl.blockSignals(True)

        self._chk_hybrid.setChecked(p.hybrid_keyboard_enabled)
        self._chk_aerial.setChecked(p.aerial_joystick_enabled)
        self._chk_gun.setChecked(p.gestures.gun_trigger_mode)
        self._spin_deadzone.setValue(p.camera_curve.deadzone_deg)
        self._spin_vr_yaw.setValue(p.camera_curve.max_vr_yaw_deg)
        self._combo_ctrl.setCurrentText(p.controller_profile)
        self._lbl_prof_desc.setText(p.description)

        for widget in (
            self._chk_hybrid, self._chk_aerial, self._chk_gun,
            self._spin_deadzone, self._spin_vr_yaw, self._combo_ctrl,
        ):
            widget.blockSignals(False)
        self.config.save(self._config_path)

    def _apply_tuning(self) -> None:
        if self.config.camera.mount_mode == "desk_topdown":
            self.config.camera.desk_pitch_deg = float(self._spin_cam_pitch.value())
            self.config.calibration.desk_workspace_scale = (
                float(self._spin_ws_x.value()),
                float(self._spin_ws_y.value()),
                float(self._spin_ws_z.value()),
            )
        else:
            self.config.camera.camera_pitch_deg = float(self._spin_cam_pitch.value())
            self.config.calibration.workspace_scale = (
                float(self._spin_ws_x.value()),
                float(self._spin_ws_y.value()),
                float(self._spin_ws_z.value()),
            )
        p = self._pipeline.profile
        p.camera_curve.mouse_sensitivity_deg_per_px = float(self._spin_mouse_sens.value())
        p.camera_curve.deadzone_deg = float(self._spin_deadzone.value())
        p.camera_curve.max_vr_yaw_deg = float(self._spin_vr_yaw.value())
        p.hybrid_keyboard_enabled = self._chk_hybrid.isChecked()
        p.aerial_joystick_enabled = self._chk_aerial.isChecked()
        p.gestures.gun_trigger_mode = self._chk_gun.isChecked()
        p.controller_profile = self._combo_ctrl.currentText()
        self._pipeline.set_profile(p.name)
        self._pipeline.apply_calibration()
        self.config.save(self._config_path)

    def _on_mount_mode_changed(self) -> None:
        mode = str(self._combo_mount.currentData() or "desk_topdown")
        self._pipeline.set_mount_mode(mode)
        is_desk = mode == "desk_topdown"
        self._chk_cam_mirror.blockSignals(True)
        self._chk_cam_mirror.setText("Rotar 180° (Mesa)" if is_desk else "Espejo Cámara (Flip)")
        self._chk_cam_mirror.setChecked(
            self.config.camera.desk_rotate_180 if is_desk else self.config.camera.mirror_horizontal
        )
        self._chk_cam_mirror.blockSignals(False)
        self._update_room_hint()
        self.config.save(self._config_path)

    def _update_room_hint(self) -> None:
        if self.config.camera.mount_mode == "desk_topdown":
            self._lbl_room_hint.setText(
                "Modo Mesa (Top-Down): Mantén Click Derecho (o pulsa F7 / Click Rueda) para girar la cámara con el mouse · "
                "WASD caminar · Q/E girar 45° · C agacharse · Pon las manos sobre la mesa cuando quieras usarlas en VR."
            )
        else:
            self._lbl_room_hint.setText(
                "Modo Frontal (Cara + Manos): Mírate en el espejo (parpadeo, boca, sonrisa, mirada, brazos IK y dedos). "
                "Puño = Grip · Pellizco índice+pulgar = Trigger · Pulgar+anular = Joystick Virtual Aéreo."
            )

    def _open_calibration(self) -> None:
        dlg = CalibrationWizardDialog(self._pipeline, self)
        res = dlg.exec()
        # Keep Start/Stop button synced if the Calibration Wizard auto-started the camera
        if self._pipeline.is_running:
            self._btn_toggle.setText("Detener Tracking")
            self._btn_toggle.setObjectName("danger")
            self._btn_toggle.setStyleSheet("")
        if res == CalibrationWizardDialog.DialogCode.Accepted:
            self.config.save(self._config_path)
            self._pending_status = "Calibración visual guardada en data/config.json."

    def _on_cam_mirror_toggled(self, enabled: bool) -> None:
        if self.config.camera.mount_mode == "desk_topdown":
            self._pipeline.set_desk_rotate_180(enabled)
        else:
            self._pipeline.set_camera_mirror(enabled)
        self.config.save(self._config_path)

    def _on_swap_hands_toggled(self, enabled: bool) -> None:
        self._pipeline.set_swap_handedness(enabled)
        self.config.save(self._config_path)

    def _on_smooth_changed(self, value: int) -> None:
        strength = value / 100.0
        self._lbl_smooth.setText(f"Suavizado: {value}%")
        self._pipeline.set_smoothing_strength(strength)
        self._vrchat_view.set_render_smooth_ms(self._pipeline.profile.dsp.render_smooth_ms)

    def _on_first_person_toggled(self, enabled: bool) -> None:
        self._vrchat_view.set_first_person(enabled)

    def _on_avatar_selected(self) -> None:
        data = self._combo_avatar.currentData()
        if not data:
            return
        fname, label, neko_def = data
        self.config.active_avatar = str(fname)
        self.config.neko_ears_enabled = bool(neko_def)
        self._chk_neko.blockSignals(True)
        self._chk_neko.setChecked(bool(neko_def))
        self._chk_neko.blockSignals(False)
        self._vrchat_view.set_neko_mode(bool(neko_def))
        self._vrchat_view.select_builtin_avatar(str(fname), str(label))
        # Automatically show the VRM avatar if user explicitly picked one from the dropdown
        if self.config.render_mode != "vrm":
            vrm_idx = self._combo_renderer.findData("vrm")
            if vrm_idx >= 0:
                self._combo_renderer.setCurrentIndex(vrm_idx)
        self.config.save(self._config_path)

    def _on_neko_toggled(self, enabled: bool) -> None:
        self.config.neko_ears_enabled = bool(enabled)
        self._vrchat_view.set_neko_mode(bool(enabled))
        self.config.save(self._config_path)

    def _on_mirror_changed(self) -> None:
        quality = self._combo_mirror.currentData()
        if quality:
            self._vrchat_view.set_mirror_mode(str(quality))

    def _on_renderer_switched(self) -> None:
        mode = self._combo_renderer.currentData()
        if mode:
            self.config.render_mode = str(mode)
            self._vrchat_view.set_render_mode(str(mode))
            self.config.save(self._config_path)

    def _reset_3d_objects(self) -> None:
        self._vrchat_view.reset_objects()

    def _load_custom_vrm(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar Avatar 3D VRM",
            str(resolve_avatars_dir()),
            "VRM Avatars (*.vrm);;All Files (*)",
        )
        if path_str:
            if self.config.render_mode != "vrm":
                vrm_idx = self._combo_renderer.findData("vrm")
                if vrm_idx >= 0:
                    self._combo_renderer.setCurrentIndex(vrm_idx)
            self._vrchat_view.load_custom_vrm(Path(path_str))

    def _on_hud_toggled(self, enabled: bool) -> None:
        self.config.hud_enabled = enabled
        if self._hud is not None:
            if enabled and self._pipeline.is_running:
                self._hud.show()
            else:
                self._hud.hide()
        self.config.save(self._config_path)

    def _on_audio_toggled(self, enabled: bool) -> None:
        self.config.audio_feedback_enabled = enabled
        if self._audio is not None:
            self._audio.enabled = enabled
        self.config.save(self._config_path)

    def _on_depth_toggled(self, enabled: bool) -> None:
        dev_id = self._combo_gpu.currentData()
        msg = self._pipeline.configure_depth(enabled, int(dev_id) if dev_id is not None else 0)
        self._lbl_depth_info.setText(msg)
        if not self.config.depth.enabled and enabled:
            self._chk_depth.blockSignals(True)
            self._chk_depth.setChecked(False)
            self._chk_depth.blockSignals(False)
        self.config.save(self._config_path)

    def _check_steamvr_status(self) -> None:
        try:
            from zerohmd.tools_entry import format_status_report

            self._txt_steamvr.setPlainText(format_status_report())
        except Exception as exc:
            self._txt_steamvr.setPlainText(f"No se pudo consultar SteamVR: {exc}")

    def _install_steamvr_driver(self) -> None:
        try:
            from zerohmd.tools_entry import install_driver_action

            ok, msg = install_driver_action()
            self._txt_steamvr.setPlainText(msg)
            if not ok:
                QMessageBox.warning(self, "Instalación SteamVR", msg)
        except Exception as exc:
            QMessageBox.critical(self, "Error", str(exc))

    def _uninstall_steamvr_driver(self) -> None:
        try:
            from zerohmd.tools_entry import uninstall_driver_action

            _, msg = uninstall_driver_action()
            self._txt_steamvr.setPlainText(msg)
        except Exception as exc:
            QMessageBox.critical(self, "Error", str(exc))

    def _refresh_ui(self) -> None:
        self._lbl_status.setText(self._pending_status)
        snap = self._pipeline.latest_snapshot
        if snap is None or snap is self._last_pushed_snap:
            return
        self._last_pushed_snap = snap

        depth_txt = f" | DEPTH: {snap.depth_ms:.1f}ms" if snap.depth_active else ""
        self._lbl_metrics.setText(
            f"CAM: {snap.camera_fps:.1f} FPS | TRACK: {snap.pipeline_fps:.1f} FPS | "
            f"{snap.latency_ms:.1f} ms{depth_txt}"
        )

        # Render annotated webcam preview
        if snap.preview_bgr is not None:
            vis = self._draw_preview_overlay(snap)
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(
                self._lbl_cam.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            self._lbl_cam.setPixmap(pix)

        self._update_hand_gauges(self._l_gauges, snap.left_hand)
        self._update_hand_gauges(self._r_gauges, snap.right_hand)
        self._vrchat_view.update_snapshot(snap)

        # Audio feedback on trigger/grip rising edges & SteamVR haptics
        if self._audio is not None:
            for idx, h in enumerate((snap.left_hand, snap.right_hand)):
                if h.trigger_clicked and not self._prev_clicks[idx]:
                    self._audio.play_trigger_click()
                if h.grip_engaged and not self._prev_grips[idx]:
                    self._audio.play_grip_click()
                self._prev_clicks[idx] = h.trigger_clicked
                self._prev_grips[idx] = h.grip_engaged
            if snap.haptic_pulses:
                self._audio.play_haptic_pulse()

        if self._hud is not None and self._hud.isVisible():
            self._hud.update_snapshot(snap)

    @staticmethod
    def _update_hand_gauges(g: dict, h: HandSnapshot) -> None:
        g["trigger"].setValue(int(h.trigger * 100))
        g["grip"].setValue(int(h.grip * 100))
        g["conf"].setValue(int(h.confidence * 100))
        flags = []
        if h.occluded:
            flags.append("OCLUIDA")
        if h.near_fov_edge:
            flags.append("BORDE FOV")
        if h.joystick_active:
            flags.append("JOYSTICK")
        if h.grip_engaged:
            flags.append("GRIP")
        if h.trigger_clicked:
            flags.append("TRIGGER")
        g["info"].setText(f"Stick: ({h.thumbstick_x:+.2f}, {h.thumbstick_y:+.2f}) | {' '.join(flags) or 'OK'}")

    @staticmethod
    def _draw_preview_overlay(snap: TrackingFrameSnapshot) -> np.ndarray:
        vis = snap.preview_bgr.copy()
        h, w = vis.shape[:2]

        # Safe FOV boundary box (relaxed bottom/sides in Desk Mode where forearms naturally enter)
        edge_warn = snap.left_hand.near_fov_edge or snap.right_hand.near_fov_edge
        box_col = (40, 80, 255) if edge_warn else (70, 120, 90)
        if snap.mount_mode == "desk_topdown":
            cv2.rectangle(vis, (int(w * 0.04), int(h * 0.04)), (int(w * 0.96), int(h * 0.96)), box_col, 2)
        else:
            cv2.rectangle(vis, (int(w * 0.08), int(h * 0.08)), (int(w * 0.92), int(h * 0.88)), box_col, 2)

        # Draw upper-body tracking skeleton & shoulder/elbow dots (Frontal mode)
        if snap.pose_upper_body_2d:
            ub = snap.pose_upper_body_2d

            def _pt(name: str) -> tuple[int, int] | None:
                val = ub.get(name)
                if val is None or val[2] < 0.40:
                    return None
                u, v = val[0], val[1]
                if not (-0.05 <= u <= 1.05 and -0.05 <= v <= 1.05):
                    return None
                return (int(np.clip(u, 0.0, 1.0) * w), int(np.clip(v, 0.0, 1.0) * h))

            l_sh, r_sh = _pt("left_shoulder"), _pt("right_shoulder")
            l_el, r_el = _pt("left_elbow"), _pt("right_elbow")
            l_wr, r_wr = _pt("left_wrist"), _pt("right_wrist")

            if l_sh and r_sh:
                cv2.line(vis, l_sh, r_sh, (220, 145, 210), 2, cv2.LINE_AA)
            for sh, el, wr, col in (
                (l_sh, l_el, l_wr, (250, 215, 45)),
                (r_sh, r_el, r_wr, (55, 160, 250)),
            ):
                if sh and el:
                    cv2.line(vis, sh, el, col, 2, cv2.LINE_AA)
                if el and wr:
                    cv2.line(vis, el, wr, col, 2, cv2.LINE_AA)

            # Crisp labeled dots on Shoulders and Elbows!
            for pt, col, tag in (
                (l_sh, (250, 215, 45), "H-I"),
                (r_sh, (55, 160, 250), "H-D"),
                (l_el, (250, 215, 45), "C-I"),
                (r_el, (55, 160, 250), "C-D"),
            ):
                if pt is not None:
                    cv2.circle(vis, pt, 8, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(vis, pt, 6, col, -1, cv2.LINE_AA)
                    cv2.putText(
                        vis, tag, (pt[0] + 10, pt[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 248, 255), 1, cv2.LINE_AA,
                    )

        # Draw key facial landmarks
        if snap.face_landmarks_2d is not None:
            for idx in (1, 152, 33, 263, 61, 291):
                px = int(snap.face_landmarks_2d[idx, 0] * w)
                py = int(snap.face_landmarks_2d[idx, 1] * h)
                cv2.circle(vis, (px, py), 4, (80, 240, 140), -1)

        # Draw 2D hand skeletons
        for hand, color in ((snap.left_hand, (250, 215, 45)), (snap.right_hand, (55, 160, 250))):
            if hand.landmarks_2d is None:
                continue
            pts = [(int(p[0] * w), int(p[1] * h)) for p in hand.landmarks_2d]
            for a, b in (
                (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
            ):
                cv2.line(vis, pts[a], pts[b], color, 2)
            for p in pts:
                cv2.circle(vis, p, 3, (255, 255, 255), -1)

        if snap.mount_mode == "desk_topdown":
            ml_txt = "MOUSE-LOOK ON" if snap.mouse_look_active else "Click Der / F7: Girar"
            status_line = f"MODO MESA | Yaw: {snap.vr_yaw_deg:+.0f} deg | Pitch: {snap.vr_pitch_deg:+.0f} deg | {ml_txt}"
        else:
            status_line = f"Yaw VR: {snap.vr_yaw_deg:+.1f} deg | Pitch VR: {snap.vr_pitch_deg:+.1f} deg"
        if snap.clutch_active:
            status_line += " | CLUTCH"
        cv2.putText(vis, status_line, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 245, 255), 2)
        return vis

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        self._pipeline.stop()
        self._vrchat_view.shutdown()
        if self._hud is not None:
            self._hud.close()
        self.config.save(self._config_path)
        super().closeEvent(event)
