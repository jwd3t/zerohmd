"""VRChat-style First-Person 3D Room + Real-Time Mirror + VRM Avatar viewport (local QWebEngineView)."""

from __future__ import annotations

import functools
import http.server
import json
import mimetypes
import socketserver
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QVBoxLayout, QWidget

from zerohmd.control.pipeline import HandSnapshot, TrackingFrameSnapshot
from zerohmd.paths import avatars_dir as resolve_avatars_dir
from zerohmd.paths import vrchat_room_dir as resolve_vrchat_room_dir


class _LocalRoomHandler(http.server.SimpleHTTPRequestHandler):
    """Serves assets/vrchat_room/, models/avatars/, and any user-selected custom .vrm locally."""

    def __init__(
        self,
        *args,
        room_dir: Path,
        avatars_dir: Path,
        custom_avatar_ref: list[Path | None],
        **kwargs,
    ) -> None:
        self._room_dir = room_dir
        self._avatars_dir = avatars_dir
        self._custom_avatar_ref = custom_avatar_ref
        super().__init__(*args, directory=str(room_dir), **kwargs)

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/avatars/"):
            rel = clean[len("/avatars/"):].lstrip("/")
            return str((self._avatars_dir / rel).resolve())
        if clean == "/custom_avatar.vrm" and self._custom_avatar_ref[0] is not None:
            return str(self._custom_avatar_ref[0].resolve())
        return super().translate_path(clean)

    def guess_type(self, path: str) -> str:
        if path.lower().endswith(".js"):
            return "application/javascript"
        if path.lower().endswith(".vrm"):
            return "model/gltf-binary"
        return mimetypes.guess_type(path)[0] or "application/octet-stream"

    def log_message(self, format: str, *args) -> None:
        # Silence per-request stdout noise
        return


class _LocalAssetServer:
    """In-process loopback-only (127.0.0.1) HTTP server for local WebGL ES modules & .vrm binaries."""

    def __init__(self, room_dir: Path, avatars_dir: Path) -> None:
        self.custom_avatar_ref: list[Path | None] = [None]
        handler = functools.partial(
            _LocalRoomHandler,
            room_dir=room_dir,
            avatars_dir=avatars_dir,
            custom_avatar_ref=self.custom_avatar_ref,
        )
        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        self._httpd.allow_reuse_address = True
        self.port: int = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="zerohmd-vrm-http", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _serialize_hand(h: HandSnapshot) -> dict:
    return {
        "pos": [round(float(v), 4) for v in h.pos_vr],
        "rot": [round(float(v), 4) for v in h.rot_vr_wxyz],
        "vel": [round(float(v), 3) for v in h.vel_vr],
        "trigger": round(float(h.trigger), 3),
        "grip": round(float(h.grip), 3),
        "trigger_clicked": bool(h.trigger_clicked),
        "grip_engaged": bool(h.grip_engaged),
        "occluded": bool(h.occluded),
        "joystick_active": bool(h.joystick_active),
        "joystick_anchor": None if h.joystick_anchor_vr is None else [round(float(v), 4) for v in h.joystick_anchor_vr],
        "finger_joints": {
            k: [round(float(x), 3) for x in vals]
            for k, vals in h.finger_joints_rad.items()
        },
        "finger_splays": {k: round(float(v), 3) for k, v in h.finger_splays_rad.items()},
    }


CURATED_AVATARS: list[tuple[str, str, bool]] = [
    ("AvatarSample_B.vrm", "Neko Idol Kawaii (Coletas + Orejas)", False),
    ("Vivi.vrm", "Vivi Neko Pastel (Orejas + Cola)", True),
    ("Maid_Sei.vrm", "Neko Maid Kawaii (Orejas + Cola)", True),
    ("AvatarSample_A.vrm", "Hana Anime (AvatarSample A)", False),
    ("Seed-san.vrm", "Seed-san (VRM 1.0)", False),
]


def list_available_avatars(avatars_dir: Path) -> list[tuple[str, str, bool]]:
    """Return list of (filename, friendly_label, default_neko_ears) for all local .vrm files."""
    existing = {p.name for p in avatars_dir.glob("*.vrm")}
    out: list[tuple[str, str, bool]] = []
    seen: set[str] = set()
    for fname, label, neko_def in CURATED_AVATARS:
        if fname in existing:
            out.append((fname, label, neko_def))
            seen.add(fname)
    for fname in sorted(existing - seen):
        out.append((fname, Path(fname).stem, False))
    return out


class VRChatAvatarViewport(QWidget):
    """First-Person VRChat Room with real-time mirror and VRM 1.0/0.x face/hand/IK avatar."""

    def __init__(
        self,
        vr_eye_height_m: float = 1.65,
        initial_avatar: str = "Vivi.vrm",
        neko_ears: bool = True,
        initial_render_mode: str = "floating_hands",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._vr_eye_height_m = vr_eye_height_m
        self._page_ready = False
        self._custom_counter = 0
        self._pending_avatar: tuple[str, str] | None = (f"./avatars/{initial_avatar}", Path(initial_avatar).stem)
        self._neko_ears = bool(neko_ears)
        self._render_mode = str(initial_render_mode)

        room_dir = resolve_vrchat_room_dir()
        self.avatars_dir = resolve_avatars_dir()
        self._server = _LocalAssetServer(room_dir=room_dir, avatars_dir=self.avatars_dir)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._web = QWebEngineView(self)
        # Prevent Chromium right-click popup so holding Right-Click smoothly rotates VR camera!
        self._web.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        settings = self._web.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
        self._web.loadFinished.connect(self._on_loaded)
        self._web.setUrl(QUrl(f"http://127.0.0.1:{self._server.port}/index.html"))
        layout.addWidget(self._web)

    def _on_loaded(self, ok: bool) -> None:
        self._page_ready = bool(ok)
        if self._page_ready:
            self._web.page().runJavaScript(f"window.setNekoMode({json.dumps(self._neko_ears)});")
            if self._pending_avatar is not None:
                url, name = self._pending_avatar
                self._web.page().runJavaScript(
                    f"window.loadCustomAvatarUrl({json.dumps(url)}, {json.dumps(name)});"
                )
            self._web.page().runJavaScript(f"window.setRenderMode({json.dumps(self._render_mode)});")

    def set_neko_mode(self, enabled: bool) -> None:
        self._neko_ears = bool(enabled)
        if self._page_ready:
            self._web.page().runJavaScript(f"window.setNekoMode({json.dumps(self._neko_ears)});")

    def select_builtin_avatar(self, filename: str, display_name: str | None = None) -> None:
        label = display_name or Path(filename).stem
        url = f"./avatars/{filename}"
        self._pending_avatar = (url, label)
        if self._page_ready:
            self._web.page().runJavaScript(
                f"window.loadCustomAvatarUrl({json.dumps(url)}, {json.dumps(label)});"
            )

    def set_vr_eye_height(self, height_m: float) -> None:
        self._vr_eye_height_m = float(height_m)

    def set_first_person(self, enabled: bool) -> None:
        if self._page_ready:
            mode = "first_person" if enabled else "third_person"
            self._web.page().runJavaScript(f"window.setCameraMode({json.dumps(mode)});")

    def set_mirror_mode(self, quality: str) -> None:
        if self._page_ready:
            self._web.page().runJavaScript(f"window.setMirrorMode({json.dumps(quality)});")

    def set_render_mode(self, mode: str) -> None:
        self._render_mode = str(mode)
        if self._page_ready:
            self._web.page().runJavaScript(f"window.setRenderMode({json.dumps(self._render_mode)});")

    def set_render_smooth_ms(self, ms: float) -> None:
        if self._page_ready:
            self._web.page().runJavaScript(f"window.setRenderSmoothMs({float(ms):.1f});")

    def reset_objects(self) -> None:
        if self._page_ready:
            self._web.page().runJavaScript("window.resetSandboxCubes();")

    def load_custom_vrm(self, vrm_path: Path) -> None:
        if not vrm_path.exists():
            return
        self._server.custom_avatar_ref[0] = vrm_path
        self._custom_counter += 1
        if self._page_ready:
            url = f"./custom_avatar.vrm?v={self._custom_counter}"
            self._web.page().runJavaScript(
                f"window.loadCustomAvatarUrl({json.dumps(url)}, {json.dumps(vrm_path.name)});"
            )

    def update_snapshot(self, snap: TrackingFrameSnapshot) -> None:
        if not self._page_ready:
            return
        # Keep only the ARKit blendshapes needed for VRM face expressions to minimize JS bridge payload
        bs_keys = (
            "eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthPucker", "mouthFunnel",
            "mouthStretchLeft", "mouthStretchRight", "mouthSmileLeft", "mouthSmileRight",
            "browInnerUp", "eyeWideLeft", "eyeWideRight", "browDownLeft", "browDownRight",
            "mouthFrownLeft", "mouthFrownRight", "eyeLookOutLeft", "eyeLookInRight",
            "eyeLookInLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
            "eyeLookDownLeft", "eyeLookDownRight",
        )
        bs_small = {k: round(float(snap.face_blendshapes[k]), 3) for k in bs_keys if k in snap.face_blendshapes}

        payload = {
            "vr_eye_height": round(self._vr_eye_height_m, 3),
            "playspace_yaw": round(float(snap.playspace_yaw_rad), 4),
            "head": {
                "pos": [round(float(v), 4) for v in snap.head_pos_vr],
                "rot": [round(float(v), 4) for v in snap.head_rot_vr_wxyz],
                "vel": [round(float(v), 3) for v in snap.head_vel_vr],
                "ang_vel": [round(float(v), 3) for v in snap.head_ang_vel_vr],
                "detected": bool(snap.head_detected),
            },
            "left": _serialize_hand(snap.left_hand),
            "right": _serialize_hand(snap.right_hand),
            "pose": {
                "left_elbow_pole": (
                    None
                    if snap.pose_left_elbow_pole is None
                    else [round(float(v), 3) for v in snap.pose_left_elbow_pole]
                ),
                "right_elbow_pole": (
                    None
                    if snap.pose_right_elbow_pole is None
                    else [round(float(v), 3) for v in snap.pose_right_elbow_pole]
                ),
                "shoulder_roll": round(float(snap.pose_shoulder_roll), 4),
            },
            "blendshapes": bs_small,
        }
        self._web.page().runJavaScript(f"window.updateZeroHmdState({json.dumps(payload)});")

    def shutdown(self) -> None:
        self._page_ready = False
        self._server.stop()
