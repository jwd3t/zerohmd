"""Dedicated low-latency frame-dropper webcam capture thread."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from freehands.config.models import CameraConfig
from freehands.ipc.shm_writer import qpc_now_us


@dataclass(slots=True)
class CameraFrame:
    bgr: np.ndarray
    rgb: np.ndarray
    timestamp_qpc_us: int
    timestamp_ms: int
    frame_index: int
    width: int
    height: int
    measured_fps: float


def probe_cameras(max_index: int = 5) -> list[int]:
    """Probe available webcam device indices on Windows."""
    available: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                available.append(idx)
            cap.release()
    return available


class WebcamCapture:
    """Background grabber that always exposes the latest frame (zero queue lag)."""

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._latest: CameraFrame | None = None
        self._frame_count = 0
        self._measured_fps = 0.0
        self._start_ms = 0
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _open_capture(self) -> cv2.VideoCapture:
        # Prefer DirectShow on Windows for reliable MJPG 60 FPS + manual exposure control
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(self._config.device_index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
            cap.set(cv2.CAP_PROP_FPS, self._config.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._config.auto_exposure:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(self._config.exposure))
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
            cap.release()
        raise RuntimeError(f"No se pudo abrir la webcam en el índice {self._config.device_index}.")

    def start(self) -> None:
        if self.is_running:
            return
        self._error = None
        self._cap = self._open_capture()
        self._stop_event.clear()
        self._new_frame_event.clear()
        self._start_ms = int(time.perf_counter() * 1000)
        self._thread = threading.Thread(target=self._run, name="freehands-cam", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def update_exposure(self, auto_exposure: bool, exposure: float) -> None:
        self._config.auto_exposure = auto_exposure
        self._config.exposure = exposure
        if self._cap is not None and self._cap.isOpened():
            if auto_exposure:
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            else:
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                self._cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure))

    def get_latest(self, timeout: float = 0.05) -> CameraFrame | None:
        """Wait briefly for a new frame and return the freshest one available."""
        self._new_frame_event.wait(timeout=timeout)
        self._new_frame_event.clear()
        with self._lock:
            return self._latest

    def _run(self) -> None:
        assert self._cap is not None
        fps_window_t0 = time.perf_counter()
        fps_window_frames = 0
        last_ts_ms = -1

        while not self._stop_event.is_set():
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue

            ts_qpc = qpc_now_us()
            now = time.perf_counter()
            ts_ms = int(now * 1000) - self._start_ms
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            if self._config.mount_mode == "desk_topdown":
                # Proper 180-deg image rotation (det=+1, no reflection!) aligns monitor-mounted
                # downward webcam so forward-on-desk is UP and right-hand is RIGHT in preview.
                if self._config.desk_rotate_180:
                    bgr = cv2.flip(bgr, -1)
            elif self._config.mirror_horizontal:
                bgr = cv2.flip(bgr, 1)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = bgr.shape[:2]

            self._frame_count += 1
            fps_window_frames += 1
            elapsed = now - fps_window_t0
            if elapsed >= 0.5:
                self._measured_fps = fps_window_frames / elapsed
                fps_window_t0 = now
                fps_window_frames = 0

            frame = CameraFrame(
                bgr=bgr,
                rgb=rgb,
                timestamp_qpc_us=ts_qpc,
                timestamp_ms=ts_ms,
                frame_index=self._frame_count,
                width=w,
                height=h,
                measured_fps=self._measured_fps,
            )
            with self._lock:
                self._latest = frame
            self._new_frame_event.set()
