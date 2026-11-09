"""IMU outages: frames that were never measured must not drive tracking."""
import numpy as np
from scipy.spatial.transform import Rotation

SHORT_GAP_FRAMES = 3  # GlobalPoseTracker.hold_invalid tolerates this many
# LIP trains with a 32-frame unsupervised LSTM warmup and the velocity network
# with 30; outputs before that are untrained transients.
RESTART_WARMUP_FRAMES = 32
SETTLE_FRAMES = 30  # excluded from evaluation after physics restarts
GRAVITY = np.array([0., 9.8, 0.])  # acc.pt is world acceleration with this removed, Y up


def unmeasured_frames(acc, rot, min_run=6, acc_tol=1e-3, gyro_tol=1e-4):
    """Mark frames filled in across a transport dropout.

    Exported recordings fill dropouts in the sensor frame: raw acceleration
    linearly, orientation by constant-rate slerp (holding is the static case).
    In world coordinates the acceleration is then curved, so the test undoes
    the rotation. Measured sensors are never exactly linear with constant
    angular velocity on every axis for ``min_run`` consecutive frames, even
    when still.

    @param acc World acceleration without gravity [T, sensors, 3], m/s^2.
    @param rot Bone/sensor world rotations [T, sensors, 3, 3].
    @param min_run Minimum number of consecutive interpolated-looking frames.
    @param acc_tol Largest sensor-frame acceleration second difference, m/s^2.
    @param gyro_tol Largest change of per-frame rotation vector, rad.
    @returns Boolean mask [T]; True for interpolated or held frames. The real
        samples bounding each span stay False.
    """
    acc = np.asarray(acc, dtype=np.float64)
    acc = acc.reshape(len(acc), -1, 3)
    rot = np.asarray(rot, dtype=np.float64).reshape(len(acc), -1, 3, 3)
    mask = np.zeros(len(acc), dtype=bool)
    if len(acc) < 3:
        return mask
    # A constant device-to-bone offset preserves linearity, so bone rotations suffice.
    specific_force = np.einsum("tnji,tnj->tni", rot, acc + GRAVITY)
    step = np.einsum("tnji,tnjk->tnik", rot[:-1], rot[1:])
    omega = Rotation.from_matrix(step.reshape(-1, 3, 3)).as_rotvec().reshape(len(step), -1, 3)
    # straight[i] concerns frame i + 1 and its two neighbours.
    straight = ((np.abs(np.diff(specific_force, 2, axis=0)).max(axis=(1, 2)) < acc_tol)
                & (np.abs(np.diff(omega, axis=0)).max(axis=(1, 2)) < gyro_tol))
    start = None
    for i, flag in enumerate(np.append(straight, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_run:
                mask[start + 1:i + 1] = True
            start = None
    return mask


def spans(mask):
    """@returns List of (first, end) index pairs of True runs, end exclusive."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def settled_tracking(status, settle_frames=SETTLE_FRAMES):
    """Frames fit for evaluation: tracking, and not just after a restart.

    @param status Per-frame tracker status strings.
    @param settle_frames Frames excluded after each ``resumed`` frame.
    @returns Boolean mask [T].
    """
    status = np.asarray(status).astype(str)
    mask = status == "tracking"
    for index in np.flatnonzero(status == "resumed"):
        mask[index:index + settle_frames + 1] = False
    return mask


class OutageGate:
    """Count consecutive unmeasured frames and request a restart after long gaps."""

    def __init__(self, short_frames=SHORT_GAP_FRAMES):
        self.short_frames = short_frames
        self.reset()

    def reset(self):
        self.missing = 0
        self.restart_pending = False

    def mark_missing(self):
        """@returns Length of the current outage in frames."""
        self.missing += 1
        if self.missing > self.short_frames:
            self.restart_pending = True
        return self.missing

    @property
    def long_outage(self):
        return self.missing > self.short_frames

    def mark_measured(self):
        """@returns True exactly once when data returns after a long outage;
        the caller must then reset FGP and LIP state."""
        restart = self.restart_pending
        self.reset()
        return restart
