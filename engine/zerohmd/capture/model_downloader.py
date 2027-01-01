"""Offline-first MediaPipe Tasks model resolver with self-hosted GitHub Release fallback mirrors."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from pathlib import Path

from zerohmd.paths import models_dir as resolve_models_dir

# Ordered fallback URLs per model: self-hosted GitHub Release mirror FIRST, then official Google storage.
# When the models already exist in `models/` (such as in the portable ZeroHMD bundle), ZERO network
# requests are ever performed (100% offline from second zero).
MEDIAPIPE_MODEL_URLS: dict[str, tuple[str, ...]] = {
    "hand_landmarker.task": (
        "https://github.com/jwd3t/zerohmd/releases/download/v0.1.0/hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task",
    ),
    "face_landmarker.task": (
        "https://github.com/jwd3t/zerohmd/releases/download/v0.1.0/face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task",
    ),
    "pose_landmarker_lite.task": (
        "https://github.com/jwd3t/zerohmd/releases/download/v0.1.0/pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
}

DEPTH_MODEL_FILENAME = "depth_anything_v2_small_fp16.onnx"
DEPTH_MODEL_MIRROR_URL = (
    "https://github.com/jwd3t/zerohmd/releases/download/v0.1.0/"
    "depth_anything_v2_small_fp16.onnx"
)


def default_models_dir() -> Path:
    """Resolve local models/ directory (works from source and frozen ZeroHMD.exe)."""
    return resolve_models_dir()


def _download_with_mirrors(
    urls: tuple[str, ...],
    dst: Path,
    filename: str,
    progress_cb: Callable[[str, float], None] | None = None,
) -> None:
    tmp = dst.with_suffix(".download")
    last_exc: Exception | None = None

    for url in urls:
        try:
            def _hook(block_num: int, block_size: int, total_size: int, name: str = filename) -> None:
                if progress_cb and total_size > 0:
                    progress_cb(name, min(1.0, (block_num * block_size) / total_size))

            urllib.request.urlretrieve(url, tmp, reporthook=_hook)
            if tmp.exists() and tmp.stat().st_size >= 100_000:
                tmp.replace(dst)
                return
        except Exception as exc:
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            continue

    raise RuntimeError(
        f"No se pudo descargar el modelo '{filename}' y no existe localmente en {dst}. "
        f"Último error: {last_exc}"
    )


def ensure_mediapipe_models(
    models_dir: Path | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Path]:
    """Ensure hand_landmarker.task and face_landmarker.task exist locally (offline-first)."""
    target_dir = models_dir or default_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}

    for filename, urls in MEDIAPIPE_MODEL_URLS.items():
        dst = target_dir / filename
        if not dst.exists() or dst.stat().st_size < 100_000:
            _download_with_mirrors(urls, dst, filename, progress_cb=progress_cb)
        if progress_cb:
            progress_cb(filename, 1.0)
        resolved[filename] = dst

    return resolved
