"""Optional Depth-Anything-V2 Small ONNX refiner with real DXGI GPU adapter selection (DirectML)."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

import cv2
import numpy as np

from zerohmd.config.models import DepthConfig

# ImageNet normalization constants used by Depth-Anything-V2
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def enumerate_dxgi_adapters() -> list[tuple[int, str]]:
    """Enumerate hardware Windows DXGI GPU adapters matching DirectML device_id indices."""
    if sys.platform != "win32":
        return [(0, "CPU / Default Adapter")]

    try:
        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT),
                ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", wintypes.UINT),
            ]

        # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
        iid_factory1 = GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.windll.dxgi
        dxgi.CreateDXGIFactory1.argtypes = [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
        dxgi.CreateDXGIFactory1.restype = ctypes.c_long

        factory = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return [(0, "Adaptador DirectML por defecto")]

        # IDXGIFactory1 vtable: 0=QI,1=AddRef,2=Release, ..., 12=EnumAdapters1
        vtable_ptr = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)
        )(vtable_ptr[12])
        release_factory = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtable_ptr[2])

        adapters: list[tuple[int, str]] = []
        seen_names: set[str] = set()
        idx = 0
        while True:
            adapter = ctypes.c_void_p()
            hr_a = enum_adapters1(factory, idx, ctypes.byref(adapter))
            if hr_a != 0 or not adapter.value:
                break
            a_vtbl = ctypes.cast(adapter, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            # IDXGIAdapter1 vtable: 10=GetDesc1, 2=Release
            get_desc1 = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1)
            )(a_vtbl[10])
            release_adapter = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(a_vtbl[2])

            desc = DXGI_ADAPTER_DESC1()
            if get_desc1(adapter, ctypes.byref(desc)) == 0:
                is_software = bool(desc.Flags & 0x2)  # DXGI_ADAPTER_FLAG_SOFTWARE
                label = f"{desc.Description} ({desc.DedicatedVideoMemory / (1024.0 ** 3):.1f} GB VRAM)"
                if not is_software and label not in seen_names:
                    seen_names.add(label)
                    adapters.append((idx, label))
            release_adapter(adapter)
            idx += 1

        release_factory(factory)
        return adapters if adapters else [(0, "Adaptador DirectML por defecto")]
    except Exception:
        return [(0, "Adaptador DirectML por defecto")]


def _round_mult14(val: int) -> int:
    return max(14, round(val / 14.0) * 14)


def _sample_patch_median(depth_map: np.ndarray, uv: tuple[float, float], radius: int = 3) -> float | None:
    h, w = depth_map.shape[:2]
    cx = int(np.clip(round(uv[0] * (w - 1)), 0, w - 1))
    cy = int(np.clip(round(uv[1] * (h - 1)), 0, h - 1))
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    patch = depth_map[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    val = float(np.median(patch))
    return val if np.isfinite(val) and val > 1e-4 else None


class DepthAnythingRefiner:
    """Runs Depth-Anything-V2 Small ONNX locally on selected DirectML GPU (e.g., AMD iGPU)."""

    def __init__(self, config: DepthConfig) -> None:
        self.config = config
        self._session = None
        self._input_name: str = ""
        self._expect_fp16: bool = False
        self.active_provider_label: str = "No cargado"

    def load(self) -> None:
        import urllib.request

        import onnxruntime as ort

        from zerohmd.capture.model_downloader import (
            DEPTH_MODEL_FILENAME,
            DEPTH_MODEL_MIRROR_URL,
            default_models_dir,
        )

        # 1. Offline-first: check bundled local models/ folder (zero network & zero HuggingFace!)
        models_root = default_models_dir()
        local_candidates = (
            models_root / DEPTH_MODEL_FILENAME,
            models_root / "depth_anything_v2_small.onnx",
        )
        model_path: str | None = None
        for cand in local_candidates:
            if cand.exists() and cand.stat().st_size > 1_000_000:
                model_path = str(cand)
                break

        last_err: Exception | None = None
        # 2. Check existing local HuggingFace offline cache (if user previously downloaded it)
        if model_path is None:
            try:
                from huggingface_hub import hf_hub_download

                candidates = (
                    ("onnx/model_fp16.onnx", "onnx/model.onnx")
                    if self.config.model_variant == "fp16"
                    else ("onnx/model.onnx", "onnx/model_fp16.onnx")
                )
                for fname in candidates:
                    try:
                        model_path = hf_hub_download(
                            repo_id="onnx-community/depth-anything-v2-small",
                            filename=fname,
                            local_files_only=True,
                        )
                        break
                    except Exception as exc:
                        last_err = exc
            except ImportError:
                pass

        # 3. Fallback mirror: self-hosted GitHub Release (independent of HuggingFace!)
        if model_path is None:
            dst = models_root / DEPTH_MODEL_FILENAME
            tmp = dst.with_suffix(".download")
            try:
                urllib.request.urlretrieve(DEPTH_MODEL_MIRROR_URL, tmp)
                if tmp.exists() and tmp.stat().st_size > 1_000_000:
                    tmp.replace(dst)
                    model_path = str(dst)
            except Exception as exc:
                last_err = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

        # 4. Last resort: HuggingFace online download (if installed)
        if model_path is None:
            try:
                from huggingface_hub import hf_hub_download

                candidates = (
                    ("onnx/model_fp16.onnx", "onnx/model.onnx")
                    if self.config.model_variant == "fp16"
                    else ("onnx/model.onnx", "onnx/model_fp16.onnx")
                )
                for fname in candidates:
                    try:
                        model_path = hf_hub_download(
                            repo_id="onnx-community/depth-anything-v2-small",
                            filename=fname,
                            local_files_only=False,
                        )
                        break
                    except Exception as exc:
                        last_err = exc
            except ImportError as exc:
                last_err = exc

        if model_path is None:
            raise RuntimeError(
                f"No se pudo cargar Depth-Anything-V2 ONNX localmente ni desde mirrors: {last_err}"
            )

        opts = ort.SessionOptions()
        # Required by DirectML execution provider for stable dynamic-shape execution
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        providers = [
            ("DmlExecutionProvider", {"device_id": int(self.config.device_id)}),
            "CPUExecutionProvider",
        ]
        self._session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._expect_fp16 = "float16" in str(inp.type).lower()
        active = self._session.get_providers()[0]
        self.active_provider_label = f"{active} (GPU #{self.config.device_id})"

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        """Return relative inverse-depth (disparity) map (higher = closer to camera)."""
        if self._session is None:
            raise RuntimeError("DepthAnythingRefiner no inicializado.")
        tw = _round_mult14(self.config.input_width)
        th = _round_mult14(self.config.input_height)
        resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        x = resized.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = np.transpose(x, (2, 0, 1))[None, ...]
        if self._expect_fp16:
            x = x.astype(np.float16)

        out = self._session.run(None, {self._input_name: x})[0]
        depth = np.squeeze(out).astype(np.float32)
        # Shift strictly positive for safe disparity ratio calculations
        d_min = float(np.min(depth))
        if d_min <= 0.0:
            depth = depth - d_min + 1e-3
        return depth

    @staticmethod
    def estimate_hand_vr_z(
        depth_map: np.ndarray,
        face_uv: tuple[float, float],
        face_z_cam_m: float,
        hand_uv: tuple[float, float],
        neutral_z_world: float,
        vr_neutral_z: float,
        scale_z: float,
    ) -> float | None:
        """Fuse face metric anchor Z with relative inverse depth ratio to estimate hand VR Z."""
        d_face = _sample_patch_median(depth_map, face_uv, radius=4)
        d_hand = _sample_patch_median(depth_map, hand_uv, radius=3)
        if d_face is None or d_hand is None:
            return None
        # Disparity d ~ 1/Z -> Z_hand = Z_face * (d_face / d_hand)
        ratio = float(np.clip(d_face / d_hand, 0.28, 1.85))
        z_hand_cam = float(np.clip(face_z_cam_m * ratio, 0.16, 1.35))
        return float(vr_neutral_z + (z_hand_cam - neutral_z_world) * scale_z)
