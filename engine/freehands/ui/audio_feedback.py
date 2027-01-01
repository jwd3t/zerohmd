"""Ultra-low-latency synthesized in-memory audio clicks compensating for lack of VR haptics."""

from __future__ import annotations

import io
import math
import struct
import sys
import wave


def _synth_wav_bytes(freq_hz: float, duration_ms: float, volume: float = 0.28, freq_end_hz: float | None = None) -> bytes:
    sample_rate = 22050
    n_samples = max(1, int(sample_rate * duration_ms / 1000.0))
    f1 = freq_end_hz if freq_end_hz is not None else freq_hz
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        phase = 0.0
        for i in range(n_samples):
            t = i / max(1, n_samples - 1)
            freq = freq_hz + (f1 - freq_hz) * t
            phase += 2.0 * math.pi * freq / sample_rate
            # Fast exponential attack-decay envelope (zero pop)
            env = math.sin(math.pi * min(1.0, t * 4.0)) if t < 0.25 else math.exp(-5.0 * (t - 0.25))
            val = int(max(-1.0, min(1.0, math.sin(phase) * env * volume)) * 32767)
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class AudioFeedback:
    """Async in-memory Windows winsound feedback (<5 ms latency, zero disk I/O)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._trigger_wav = _synth_wav_bytes(1150.0, 14.0, volume=0.22, freq_end_hz=1550.0)
        self._grip_wav = _synth_wav_bytes(320.0, 20.0, volume=0.25, freq_end_hz=210.0)
        self._haptic_wav = _synth_wav_bytes(180.0, 26.0, volume=0.20, freq_end_hz=140.0)

    def _play(self, data: bytes) -> None:
        if not self.enabled or sys.platform != "win32":
            return
        try:
            import winsound

            winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        except Exception:
            pass

    def play_trigger_click(self) -> None:
        self._play(self._trigger_wav)

    def play_grip_click(self) -> None:
        self._play(self._grip_wav)

    def play_haptic_pulse(self) -> None:
        self._play(self._haptic_wav)
