"""Causal, explicitly bounded pose fallback for corrupt cached IMU packets."""

from __future__ import annotations

import torch


def invalid_imu_packets(acc, rotations):
    """Detect missing/nonfinite packets without rejecting fast valid movement."""
    if len(acc) != len(rotations) or rotations.ndim != 4 or rotations.shape[-2:] != (3, 3):
        raise ValueError("Expected matching accelerations and rotations [T,K,3,3]")
    finite = torch.isfinite(acc).flatten(1).all(1) & torch.isfinite(rotations).flatten(1).all(1)
    missing = (rotations.square().sum(dim=(-1, -2)) < 1e-8).any(1)
    return ~finite | missing


class InvalidIMUPoseGuard:
    """Hold the last valid full pose for at most three missing packets.

    Start only from a valid packet. A longer outage requires the caller to stop
    tracking or explicitly reinitialize; it cannot silently fabricate motion.
    """

    def __init__(self, max_hold_frames=3):
        if max_hold_frames < 1:
            raise ValueError("max_hold_frames must be positive")
        self.max_hold_frames = max_hold_frames
        self.previous = None
        self.outage = 0

    def update(self, pose, *, invalid):
        if invalid:
            if self.previous is None:
                raise ValueError("Cannot initialize pose from an invalid IMU packet")
            self.outage += 1
            if self.outage > self.max_hold_frames:
                raise ValueError("IMU outage exceeds bounded pose fallback")
            return self.previous.clone()
        if not torch.isfinite(pose).all():
            raise ValueError("Nonfinite pose on a valid IMU packet")
        self.outage = 0
        self.previous = pose.clone()
        return pose.clone()


def repair_pose_packets(pose, invalid, *, max_hold_frames=3):
    if len(pose) != len(invalid):
        raise ValueError("Mismatched pose/packet counts")
    guard = InvalidIMUPoseGuard(max_hold_frames)
    return torch.stack([guard.update(p, invalid=bool(bad)) for p, bad in zip(pose, invalid)])
