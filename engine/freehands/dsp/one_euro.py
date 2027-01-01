"""Adaptive One Euro Filters for scalars, 3D vectors, and SO(3) unit quaternions."""

from __future__ import annotations

import math

import numpy as np

from freehands.tracking.math3d import quat_angular_velocity, quat_normalize, quat_slerp


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class OneEuroScalar:
    """Standard Casiez et al. (2012) One Euro Filter for a 1D signal."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 18.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def update(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            self._dx_prev = 0.0
            return x
        dt = max(1e-4, t - self._t_prev)
        self._t_prev = t

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


class OneEuroVec3:
    """Isotropic 3D vector One Euro Filter driven by Euclidean speed magnitude."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 18.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray = np.zeros(3, dtype=np.float64)
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = np.zeros(3, dtype=np.float64)
        self._t_prev = None

    def update(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._t_prev = t
            self._dx_prev = np.zeros(3, dtype=np.float64)
            return x.copy()
        dt = max(1e-4, t - self._t_prev)
        self._t_prev = t

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat.copy()


class OneEuroQuat:
    """SO(3) One Euro Filter using signed so(3) angular velocity vector + adaptive SLERP."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 2.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._q_prev: np.ndarray | None = None
        self._omega_vec_prev: np.ndarray = np.zeros(3, dtype=np.float64)
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._q_prev = None
        self._omega_vec_prev = np.zeros(3, dtype=np.float64)
        self._t_prev = None

    def update(self, q: np.ndarray, t: float) -> np.ndarray:
        q = quat_normalize(q)
        if self._q_prev is None or self._t_prev is None:
            self._q_prev = q.copy()
            self._t_prev = t
            self._omega_vec_prev = np.zeros(3, dtype=np.float64)
            return q.copy()
        dt = max(1e-4, t - self._t_prev)
        self._t_prev = t

        a_d = _smoothing_factor(dt, self.d_cutoff)
        # Signed 3D angular velocity in so(3) cancels zero-mean jitter while tracking real rotation
        omega_vec = quat_angular_velocity(self._q_prev, q, dt)
        omega_hat = a_d * omega_vec + (1.0 - a_d) * self._omega_vec_prev
        self._omega_vec_prev = omega_hat

        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(omega_hat))
        a = _smoothing_factor(dt, cutoff)
        q_hat = quat_slerp(self._q_prev, q, a)
        self._q_prev = q_hat
        return q_hat.copy()
