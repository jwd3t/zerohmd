"""Constant-velocity 3D Kalman filter with graceful occlusion inertia + ergonomic rest parking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class KalmanHandOutput:
    pos: np.ndarray
    vel: np.ndarray
    confidence: float
    is_occluded: bool


class HandKalmanFilter:
    """6-state [x, y, z, vx, vy, vz] filter with optional Z-only depth fusion & soft occlusion decay."""

    def __init__(
        self,
        rest_pos: np.ndarray,
        process_noise: float = 2.5,
        meas_noise_xy: float = 0.004,
        meas_noise_z: float = 0.014,
        occlusion_predict_s: float = 0.15,
        occlusion_park_s: float = 0.60,
    ) -> None:
        self.rest_pos = np.asarray(rest_pos, dtype=np.float64).copy()
        self.process_noise = process_noise
        self.meas_noise_xy = meas_noise_xy
        self.meas_noise_z = meas_noise_z
        self.occlusion_predict_s = occlusion_predict_s
        self.occlusion_park_s = occlusion_park_s

        self._x = np.zeros(6, dtype=np.float64)
        self._x[:3] = self.rest_pos
        self._P = np.eye(6, dtype=np.float64) * 0.05
        self._initialized = False
        self._last_t: float | None = None
        self._occluded_for_s: float = 0.0

    def set_rest_pos(self, rest_pos: np.ndarray) -> None:
        self.rest_pos = np.asarray(rest_pos, dtype=np.float64).copy()

    def reset(self, pos: np.ndarray | None = None) -> None:
        self._x[:] = 0.0
        self._x[:3] = self.rest_pos if pos is None else np.asarray(pos, dtype=np.float64)
        self._P = np.eye(6, dtype=np.float64) * 0.05
        self._initialized = pos is not None
        self._last_t = None
        self._occluded_for_s = 0.0

    def _predict_step(self, dt: float, damping: float = 1.0) -> None:
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[3, 3] = damping
        F[4, 4] = damping
        F[5, 5] = damping

        q = self.process_noise
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = q * dt4
            Q[i, i + 3] = q * dt3
            Q[i + 3, i] = q * dt3
            Q[i + 3, i + 3] = q * dt2

        self._x = F @ self._x
        self._P = F @ self._P @ F.T + Q

    def update(
        self,
        t: float,
        measured_pos: np.ndarray | None,
        confidence: float = 1.0,
        depth_z_override: tuple[float, float] | None = None,
    ) -> KalmanHandOutput:
        """Advance filter to timestamp t.

        Args:
            t: monotonic timestamp in seconds.
            measured_pos: 3D position in VR meters, or None when hand is occluded/out-of-FOV.
            confidence: measurement confidence in (0, 1].
            depth_z_override: optional (z_meters, z_variance) from Depth-Anything-V2 refiner.
        """
        dt = 1.0 / 60.0 if self._last_t is None else float(np.clip(t - self._last_t, 1e-4, 0.1))
        self._last_t = t

        if measured_pos is not None:
            z = np.asarray(measured_pos, dtype=np.float64)
            if not self._initialized:
                self._x[:3] = z
                self._x[3:] = 0.0
                self._initialized = True
                self._occluded_for_s = 0.0
                return KalmanHandOutput(self._x[:3].copy(), self._x[3:].copy(), float(confidence), False)

            self._predict_step(dt, damping=0.96)
            self._occluded_for_s = 0.0

            # Measurement update for full 3D pose
            H = np.zeros((3, 6), dtype=np.float64)
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            H[2, 2] = 1.0
            conf_scale = 1.0 / max(0.15, float(confidence))
            R = np.diag(
                [
                    (self.meas_noise_xy * conf_scale) ** 2,
                    (self.meas_noise_xy * conf_scale) ** 2,
                    (self.meas_noise_z * conf_scale) ** 2,
                ]
            )
            y = z - H @ self._x
            S = H @ self._P @ H.T + R
            K = self._P @ H.T @ np.linalg.inv(S)
            self._x = self._x + K @ y
            self._P = (np.eye(6) - K @ H) @ self._P

            # Optional secondary Z-only measurement update (Depth-Anything-V2 fusion)
            if depth_z_override is not None:
                z_ai, z_var = depth_z_override
                Hz = np.zeros((1, 6), dtype=np.float64)
                Hz[0, 2] = 1.0
                yz = np.array([float(z_ai) - self._x[2]], dtype=np.float64)
                Sz = float((Hz @ self._P @ Hz.T)[0, 0] + max(1e-5, float(z_var)))
                Kz = (self._P @ Hz.T) / Sz
                self._x = self._x + (Kz @ yz)
                self._P = (np.eye(6) - Kz @ Hz) @ self._P

            return KalmanHandOutput(self._x[:3].copy(), self._x[3:].copy(), float(confidence), False)

        # Occluded / out-of-FOV handling: inertia decay -> smooth ergonomic parking (never jump to 0,0,0)
        self._occluded_for_s += dt
        if not self._initialized:
            return KalmanHandOutput(self.rest_pos.copy(), np.zeros(3, dtype=np.float64), 0.0, True)

        if self._occluded_for_s <= self.occlusion_predict_s:
            # Phase 1: short coast with exponential velocity damping
            damping = float(np.exp(-dt * 8.0))
            self._predict_step(dt, damping=damping)
            conf = max(0.2, 1.0 - self._occluded_for_s / max(1e-4, self.occlusion_predict_s))
        else:
            # Phase 2: gentle spring toward ergonomic rest pose
            self._x[3:] *= float(np.exp(-dt * 12.0))
            park_rate = float(1.0 - np.exp(-dt / max(0.05, self.occlusion_park_s * 0.35)))
            self._x[:3] = self._x[:3] + park_rate * (self.rest_pos - self._x[:3])
            over = self._occluded_for_s - self.occlusion_predict_s
            conf = max(0.0, 0.2 * (1.0 - over / max(0.05, self.occlusion_park_s)))

        return KalmanHandOutput(self._x[:3].copy(), self._x[3:].copy(), float(conf), True)
