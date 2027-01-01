"""Download and cache local MediaPipe Tasks models."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from pathlib import Path

MEDIAPIPE_MODELS: dict[str, str] = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
}


def default_models_dir() -> Path:
    """Resolve repository-local models/ directory."""
    # engine/freehands/capture/model_downloader.py -> repo root is 4 levels up
    repo_root = Path(__file__).resolve().parents[3]
    models_dir = repo_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def ensure_mediapipe_models(
    models_dir: Path | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Path]:
    """Ensure hand_landmarker.task and face_landmarker.task exist locally."""
    target_dir = models_dir or default_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}

    for filename, url in MEDIAPIPE_MODELS.items():
        dst = target_dir / filename
        if not dst.exists() or dst.stat().st_size < 100_000:
            tmp = dst.with_suffix(".download")

            def _hook(block_num: int, block_size: int, total_size: int, name: str = filename) -> None:
                if progress_cb and total_size > 0:
                    progress_cb(name, min(1.0, (block_num * block_size) / total_size))

            urllib.request.urlretrieve(url, tmp, reporthook=_hook)
            tmp.replace(dst)
        if progress_cb:
            progress_cb(filename, 1.0)
        resolved[filename] = dst

    return resolved
