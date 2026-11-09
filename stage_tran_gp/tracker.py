"""30 Hz physics; trained 30 Hz head or resampled legacy 60 Hz head."""
import time

import numpy as np
import torch

from .backend import create_physics
from .common import DEFAULT_SMPL, DEFAULT_WEIGHTS, local_path
from .features import PoseFeatures, angular_velocity_world, rotation_interpolate, fuse_velocity, valid_rotations
from .network import StationaryVelocityNet
from .outage import RESTART_WARMUP_FRAMES


class GlobalPoseTracker:
    def __init__(self, smpl_path=DEFAULT_SMPL, checkpoint=DEFAULT_WEIGHTS, *, fps=30,
                 device="cpu", physics="auto", physics_python=None, network=None):
        if fps != 30:
            raise ValueError("Pure 30 Hz physics requires 30 Hz input")
        self.fps = fps
        self.features = PoseFeatures(local_path(smpl_path), device=device)
        self.network = network if network is not None else StationaryVelocityNet(local_path(checkpoint), device=device)
        if self.network.fps == 30 and fps != 30:
            raise ValueError("This VR checkpoint requires 30 Hz input")
        self.substeps = self.network.fps // fps  # Network sampling only.
        self.physics = create_physics(local_path(smpl_path), physics, physics_python)
        self.reset()

    def reset(self):
        self.network.reset()
        self.physics.reset()
        self.previous = None
        self.previous_points = None
        self.last_result = None
        self.outage = 0
        self.resume_pending = False
        self.restart_network = False
        self.warmup_left = 0
        self.failed = False

    def close(self):
        self.physics.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def hold_invalid(self):
        if self.failed:
            raise RuntimeError("Tracker failed; reset before continuing")
        if self.resume_pending:
            # A restart is already scheduled; nothing remains to bridge.
            return self.hold_outage()
        self.outage += 1
        if self.last_result is None:
            return None
        if self.outage > 3:
            self.failed = True
            raise ValueError("More than three missing IMU/pose packets; reset tracking")
        # Freeze VR hidden state, contact counters, and dynamics as one unit.
        return self._held("held_invalid")

    def hold_outage(self):
        """Freeze output during an IMU outage of any length.

        Tracking restarts instead of integrating across the gap: the next
        update() resets the velocity network, the following
        RESTART_WARMUP_FRAMES updates only warm the networks (output stays
        frozen), then physics resumes from the current pose. Use after the
        caller has reset the upstream FGP/LIP state, so LIP warms up together
        with the velocity network as in training.

        @returns The last result with status ``outage``, or None before the first result.
        """
        if self.failed:
            raise RuntimeError("Tracker failed; reset before continuing")
        if self.last_result is None:
            return None
        self.resume_pending = True
        self.restart_network = True
        self.warmup_left = RESTART_WARMUP_FRAMES
        return self._held("outage")

    def _held(self, status):
        return dict(self.last_result, diagnostics=dict(self.last_result["diagnostics"], status=status, physics_updates=0))

    @torch.inference_mode()
    def update(self, pose, acc_world, imu_rotation, gyro_world=None):
        if self.failed:
            raise RuntimeError("Tracker failed; reset before continuing")
        to_numpy = lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        pose, acc, rotation = [to_numpy(x).astype(np.float64) for x in (pose, acc_world, imu_rotation)]
        if (not valid_rotations(pose, 24) or not valid_rotations(rotation, 10)
                or acc.shape != (10, 3) or not np.isfinite(acc).all()):
            return self.hold_invalid()
        if gyro_world is not None:
            gyro_world = to_numpy(gyro_world)
            if gyro_world.shape != (10, 3) or not np.isfinite(gyro_world).all():
                return self.hold_invalid()
        current = (pose, acc, rotation)
        # After a bounded outage, do not interpret the gap as one-frame gyro.
        restart = self.restart_network
        reseed = self.previous is None or self.outage > 0 or restart
        previous = current if reseed else self.previous
        if reseed:
            self.previous_points = None
        if restart:
            self.network.reset()
            self.restart_network = False
        warming = self.resume_pending and self.warmup_left > 0
        resume = self.resume_pending and not warming
        self.outage = 0
        start = time.perf_counter()
        physics_ms = 0.
        clipped = 0
        try:
            gyro = (np.zeros((10, 3)) if reseed else angular_velocity_world(previous[2], rotation, 1 / self.fps)) if gyro_world is None else gyro_world
            if self.network.fps == 30:
                feature, current_points, current_root = self.features(pose, acc, gyro)
                output = self.network.step(feature)
                velocity_net = (current_root @ output[1:4]).cpu().numpy().astype(np.float64)
                velocity_net[1] = output[0].item()
                probability = output[4:].sigmoid().cpu().numpy().astype(np.float64)
                current_points = current_points.cpu().numpy().astype(np.float64)
                velocity = fuse_velocity(velocity_net, self.previous_points, current_points, probability, 1 / 30)
                self.previous_points = current_points
            for sub in range(1, self.substeps + 1):
                fraction = sub / self.substeps
                interp_pose = pose if sub == self.substeps else rotation_interpolate(previous[0], pose, fraction)
                interp_acc = previous[1] * (1 - fraction) + acc * fraction
                features, points, root = self.features(interp_pose, interp_acc, gyro)
                points = points.cpu().numpy().astype(np.float64)
                if self.network.fps == 60:
                    output = self.network.step(features)
                    velocity_net = (root @ output[1:4]).cpu().numpy().astype(np.float64)
                    velocity_net[1] = output[0].item()
                    probability = output[4:].sigmoid().cpu().numpy().astype(np.float64)
                    velocity = fuse_velocity(velocity_net, self.previous_points, points, probability, 1 / 60)
                    self.previous_points = points
            # One native integration per input frame. No interpolated physics
            # updates, including when the legacy 60 Hz head needs two RNN steps.
            before_physics = time.perf_counter()
            if warming:
                self.warmup_left -= 1
            elif resume:
                result = self.physics.resume(pose)
                self.resume_pending = False
            else:
                result = self.physics.update(pose, velocity, points, probability)
            physics_ms = (time.perf_counter() - before_physics) * 1000
            if not warming:
                clipped = result["diagnostics"]["qddot_clipped"]
        except BaseException:
            self.failed = True
            raise
        self.previous = current
        if warming:
            return self._held("outage")
        result["pose"] = torch.tensor(result["pose"], dtype=torch.float32)
        result["translation"] = torch.tensor(result["translation"], dtype=torch.float32)
        result["stationary_probability"] = probability
        result["velocity_network"] = velocity_net
        result["velocity_fused"] = velocity
        result["diagnostics"].update(status="resumed" if resume else "tracking", gp_ms=(time.perf_counter() - start) * 1000,
                                      physics_ms=physics_ms, qddot_clipped=clipped, input_fps=self.fps,
                                      network_fps=self.network.fps, internal_fps=30, physics_updates=0 if resume else 1)
        self.last_result = result
        return result
