"""Causal root-height feedback under an explicitly supplied flat-floor hypothesis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class FlatPlaneSettings:
    enter: float = .65
    leave: float = .35
    confirm_frames: int = 6
    release_frames: int = 3
    bootstrap_frames: int = 15
    bootstrap_mad_m: float = .01
    bootstrap_vertical_speed_mps: float = .10
    observation_sigma_m: float = .03
    velocity_sigma_mps: float = .05
    initial_bias_sigma_mps: float = .05
    bias_walk_mps_sqrt_s: float = .005
    max_bias_mps: float = .20
    huber_m: float = .05
    plane_offset_m: float = 0.
    bootstrap_deadline_s: float | None = None


class OnlineFlatPlaneCorrection:
    """Two-state height/bias observer; no GT, lookahead, or past-output changes.

    This is an explicit flat-floor mode, not a terrain classifier. Both feet
    retain one shared plane across releases and later contacts. The uncertainty
    values are fixed engineering settings, not independently calibrated errors.
    """

    def __init__(self, *, assume_flat_floor, fps=30., settings=None):
        if assume_flat_floor is not True:
            raise ValueError("An explicit flat-floor hypothesis is required")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be positive")
        self.fps = float(fps)
        self.dt = 1 / self.fps
        self.settings = settings or FlatPlaneSettings()
        if self.settings.bootstrap_deadline_s is not None and (
            not math.isfinite(self.settings.bootstrap_deadline_s) or self.settings.bootstrap_deadline_s <= 0
        ):
            raise ValueError("Bootstrap deadline must be positive")
        self.reset()

    def reset(self):
        self.frame = -1
        self.active = np.zeros(2, dtype=bool)
        self.on = np.zeros(2, dtype=int)
        self.off = np.zeros(2, dtype=int)
        self.history = deque(maxlen=self.settings.bootstrap_frames)
        self.plane = None
        self.ready_frame = None
        self.first_low = None
        self.previous_raw_y = None
        self.bootstrap_expired = False
        self.x = np.zeros(2, dtype=np.float64)
        self.covariance = np.diag([0., self.settings.initial_bias_sigma_mps**2])

    def update(self, raw_position, relative_soles, probability):
        raw = np.asarray(raw_position, dtype=np.float64)
        soles = np.asarray(relative_soles, dtype=np.float64)
        probability = np.asarray(probability, dtype=np.float64)
        if raw.shape != (3,) or soles.ndim != 3 or soles.shape[0] != 2 or soles.shape[-1] != 3 or probability.shape != (2,):
            raise ValueError("Expected root [3], soles [2,N,3], probabilities [2]")
        if not all(np.isfinite(v).all() for v in (raw, soles, probability)) or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Invalid flat-plane inputs")
        s = self.settings
        self.frame += 1
        self.on = np.where(probability >= s.enter, self.on + 1, 0)
        self.off = np.where(probability < s.leave, self.off + 1, 0)
        self.active = np.where(self.active, self.off < s.release_frames, self.on >= s.confirm_frames)
        low = soles[..., 1].min(axis=1)
        world_low = low + raw[1]
        if self.first_low is None:
            self.first_low = float(world_low.min())
        self.history.append((self.active.copy(), world_low.copy()))
        if (self.plane is None and s.bootstrap_deadline_s is not None
                and self.frame / self.fps > s.bootstrap_deadline_s):
            self.bootstrap_expired = True
        if self.plane is None and not self.bootstrap_expired and len(self.history) == s.bootstrap_frames:
            gates = np.stack([v[0] for v in self.history])
            heights = np.stack([v[1] for v in self.history])
            median = np.median(heights, axis=0)
            mad = np.median(np.abs(heights - median), axis=0)
            speed = np.abs(np.diff(heights, axis=0)).mean(axis=0) * self.fps
            stable = gates.all(axis=0) & (mad <= s.bootstrap_mad_m) & (speed <= s.bootstrap_vertical_speed_mps)
            if stable.any():
                initial_plane = min(float(np.median(heights[:, stable])), self.first_low)
                self.plane = min(initial_plane + s.plane_offset_m, self.first_low)
                self.ready_frame = self.frame
        first = self.previous_raw_y is None
        if first:
            self.x[0] = raw[1]
        else:
            transition = np.array([[1., -self.dt], [0., 1.]])
            self.x = transition @ self.x
            self.x[0] += raw[1] - self.previous_raw_y
            self.covariance = transition @ self.covariance @ transition.T
            self.covariance[0, 0] += (s.velocity_sigma_mps * self.dt)**2
            self.covariance[1, 1] += s.bias_walk_mps_sqrt_s**2 * self.dt
        self.previous_raw_y = float(raw[1])
        if self.plane is not None:
            if self.active.any():
                near = soles[..., 1] <= low[:, None] + .004
                foot_y = (soles[..., 1] * near).sum(axis=1) / near.sum(axis=1)
                targets = (self.plane - foot_y)[self.active]
                confidence = probability[self.active]
                weights = confidence / max(confidence.sum(), 1e-12)
                observation = float(weights @ targets)
                disagreement = float(weights @ (targets - observation)**2)
                # Correlated feet provide one observation, with conflict inflation.
                variance = s.observation_sigma_m**2 + disagreement
                innovation = observation - self.x[0]
                variance *= max(1., abs(innovation) / s.huber_m)
                gain = self.covariance[:, 0] / (self.covariance[0, 0] + variance)
                self.x += gain * innovation
                remainder = np.eye(2) - np.outer(gain, [1., 0.])
                self.covariance = remainder @ self.covariance @ remainder.T + variance * np.outer(gain, gain)
                self.covariance = (self.covariance + self.covariance.T) / 2
            self.x[1] = np.clip(self.x[1], -s.max_bias_mps, s.max_bias_mps)
            # One-sided positional guard is also valid during unsupported motion
            # under this explicit flat-floor assumption.
            self.x[0] = max(self.x[0], self.plane - float(low.min()))
        result = raw.copy()
        result[1] = self.x[0]
        if first:
            result[:] = raw
        if self.bootstrap_expired:
            result[:] = raw
        return result, {"plane_y_m": self.plane, "ready_frame": self.ready_frame,
                        "active": self.active.copy(), "bias_mps": float(self.x[1]),
                        "status": "tracking" if self.plane is not None else
                        "fallback_no_early_support" if self.bootstrap_expired else "initializing"}


def replay_flat_plane(root, soles, probability, *, fps=30., settings=None):
    root, soles, probability = map(np.asarray, (root, soles, probability))
    if len(root) != len(soles) or len(root) != len(probability):
        raise ValueError("Mismatched frame counts")
    observer = OnlineFlatPlaneCorrection(assume_flat_floor=True, fps=fps, settings=settings)
    output, trace = [], []
    for raw, foot, p in zip(root, soles, probability):
        point, info = observer.update(raw, foot, p)
        output.append(point)
        trace.append({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in info.items()})
    return np.asarray(output), trace
