"""3D spatial & velocity continuity tracker preventing Left <-> Right swaps during hand crossings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from freehands.tracking.hand_tracker import HandDetection


@dataclass(slots=True)
class _TrackMemory:
    pos: np.ndarray
    vel: np.ndarray
    last_t: float
    active: bool = False


class HandIdentityTracker:
    """Assigns raw HandDetections to stable (left, right) slots via optimal 2x2 matching."""

    def __init__(self, max_memory_s: float = 0.65, label_weight: float = 0.025) -> None:
        self._max_memory_s = max_memory_s
        self._label_weight = label_weight
        self._swap_disagree_frames = 0
        self._tracks = {
            "Left": _TrackMemory(np.array([-0.22, -0.18, 0.52]), np.zeros(3), 0.0, False),
            "Right": _TrackMemory(np.array([0.22, -0.18, 0.52]), np.zeros(3), 0.0, False),
        }

    def reset(self) -> None:
        self._swap_disagree_frames = 0
        for tr in self._tracks.values():
            tr.active = False
            tr.vel[:] = 0.0

    def _predicted_pos(self, side: str, t: float) -> np.ndarray | None:
        tr = self._tracks[side]
        if not tr.active:
            return None
        dt = t - tr.last_t
        if dt > self._max_memory_s or dt < 0.0:
            tr.active = False
            return None
        # Predict short coast with damped velocity
        return tr.pos + tr.vel * min(dt, 0.15) * 0.7

    def _cost(self, det: HandDetection, side: str, t: float) -> float:
        pred = self._predicted_pos(side, t)
        # MediaPipe label prior (soft penalty when disagreeing so continuity wins during brief crossing)
        label_penalty = 0.0 if det.handedness_label == side else (self._label_weight * det.handedness_score)
        if pred is not None:
            dist = float(np.linalg.norm(det.pos_world - pred))
            return dist + label_penalty
        # Cold-start fallback: rely on MediaPipe label + mild anatomical side prior
        side_prior = 0.05 if ((side == "Left" and det.pos_world[0] > 0.15) or (side == "Right" and det.pos_world[0] < -0.15)) else 0.0
        return (0.0 if det.handedness_label == side else 0.45 * det.handedness_score) + side_prior

    def _record(self, side: str, det: HandDetection, t: float) -> None:
        tr = self._tracks[side]
        if tr.active and t > tr.last_t:
            dt = max(1e-3, t - tr.last_t)
            raw_vel = (det.pos_world - tr.pos) / dt
            # Exponential smoothing on track velocity
            tr.vel = 0.55 * np.clip(raw_vel, -4.0, 4.0) + 0.45 * tr.vel
        else:
            tr.vel[:] = 0.0
        tr.pos = det.pos_world.copy()
        tr.last_t = t
        tr.active = True

    def assign(
        self,
        detections: list[HandDetection],
        t: float,
    ) -> tuple[HandDetection | None, HandDetection | None]:
        """Return (left_detection, right_detection) with crossing-safe temporal identity."""
        if not detections:
            return None, None

        if len(detections) == 1:
            det = detections[0]
            c_left = self._cost(det, "Left", t)
            c_right = self._cost(det, "Right", t)
            if c_left <= c_right:
                self._record("Left", det, t)
                return det, None
            self._record("Right", det, t)
            return None, det

        # Take top-2 highest-confidence detections if more than 2 ever arrive
        d0, d1 = detections[0], detections[1]
        # Evaluate the two bijective assignments: (d0->L, d1->R) vs (d1->L, d0->R)
        cost_0L_1R = self._cost(d0, "Left", t) + self._cost(d1, "Right", t)
        cost_1L_0R = self._cost(d1, "Left", t) + self._cost(d0, "Right", t)

        if cost_0L_1R <= cost_1L_0R:
            left_det, right_det = d0, d1
        else:
            left_det, right_det = d1, d0

        # Self-healing guard: if both hands are well-separated (>16 cm, NOT crossing) AND both
        # high-confidence (>=0.85) MediaPipe labels consistently disagree for 15 frames (~0.5 s),
        # recover automatically from any transient cold-start or mode-switch swap!
        sep = float(np.linalg.norm(left_det.pos_world - right_det.pos_world))
        both_disagree = (
            sep > 0.16
            and left_det.handedness_label == "Right"
            and right_det.handedness_label == "Left"
            and left_det.handedness_score >= 0.85
            and right_det.handedness_score >= 0.85
        )
        if both_disagree:
            self._swap_disagree_frames += 1
            if self._swap_disagree_frames >= 15:
                left_det, right_det = right_det, left_det
                self._swap_disagree_frames = 0
                self._tracks["Left"].active = False
                self._tracks["Right"].active = False
        else:
            self._swap_disagree_frames = 0

        self._record("Left", left_det, t)
        self._record("Right", right_det, t)
        return left_det, right_det
