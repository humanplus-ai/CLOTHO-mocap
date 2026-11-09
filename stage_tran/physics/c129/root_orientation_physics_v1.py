"""Separate causal root correction in contact velocity observations and tracking.

The frozen native worker still performs both 60 Hz physical integration steps.
This adapter supplies a separate contact geometry only to the velocity observer.
"""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from causal_limb_observation_v1 import CausalLimbObservation


class RootOrientationPhysics:
    def __init__(self, backend, root_rotations, weight, observation=True, tracking=False, yaw_weight=.5, limb_weight=.5):
        assert 0 <= weight <= 1
        assert backend.physics_fps == 60 and backend.substeps == 2
        self.backend = backend
        all_rotations = np.asarray(root_rotations)
        assert all_rotations.ndim==4 and all_rotations.shape[1:]==(10,3,3)
        self.limb_rotations = all_rotations
        self.limb_filter = CausalLimbObservation(backend.body_model.parent, limb_weight)
        self.rotations = all_rotations[:,9]
        assert self.rotations.ndim == 3 and self.rotations.shape[1:] == (3, 3)
        assert np.isfinite(self.rotations).all()
        assert 0 <= yaw_weight <= 1
        self.yaw_weight = float(yaw_weight)
        self.weight = float(weight)
        self.observation = bool(observation)
        self.tracking = bool(tracking)
        self.frame = 0
        self.filtered_delta = None
        self.previous_observation_pose = None
        self.queue = []
        self.calls = 0
        self.art = backend.original_postprocess.__func__.__globals__['art']
        original_postprocess = backend.original_postprocess

        def postprocess(pose, pRJ, velocity, stationary_prob):
            assert self.queue, 'Native worker made an unexpected substep'
            alternative = self.queue.pop(0)
            backend._observation_cjoint = None
            if alternative is not None:
                # Repeat the native FK and reconstruction exactly in the alternate
                # root frame. Nonroot locals and GRU values are never changed.
                joints = backend.relative_joints(alternative)
                alternate_pRJ = joints[1:].mm(alternative[0])
                backend._observation_cjoint = torch.cat((
                    torch.zeros(1, 3), alternate_pRJ.mm(alternative[0].t())
                ))[backend.j_contact, :]
            self.calls += 1
            return original_postprocess(pose, pRJ, velocity, stationary_prob)

        backend.original_postprocess = postprocess

    def rate_metadata(self):
        return self.backend.rate_metadata()

    def step(self, request):
        if request.get('reset'):
            self.limb_filter.reset()
            self.frame = 0
            self.filtered_delta = None
            self.previous_observation_pose = None
        assert self.frame < len(self.rotations)
        raw = np.asarray(request['pose'], dtype=np.float32).copy()
        corrected = raw.copy()
        if self.weight and self.frame:
            delta = Rotation.from_matrix(raw[0].T @ self.rotations[self.frame]).as_rotvec()
            if self.filtered_delta is None:
                self.filtered_delta = delta.copy()
            else:
                self.filtered_delta += (1 - np.exp(-(1 / 30) / .1)) * (delta - self.filtered_delta)
            corrected[0] = raw[0] @ Rotation.from_rotvec(self.weight * self.filtered_delta).as_matrix()
        # Physics-side calibration only. Keep the cached GRU world velocity intact.
        self.backend._velocity_yaw_rotation = None
        if self.yaw_weight and self.frame:
            assert self.filtered_delta is not None
            yaw = self.yaw_weight * np.dot(raw[0].T @ np.array([0., 1., 0.]), self.filtered_delta)
            self.backend._velocity_yaw_rotation = torch.tensor(
                Rotation.from_euler('y', yaw).as_matrix(), dtype=torch.float32)
        # Only observation geometry changes; tracking stays raw in this experiment.
        assert not self.tracking
        if self.frame:
            corrected = self.limb_filter.step(corrected, self.limb_rotations[self.frame])
        tracking_pose = corrected if self.tracking else raw
        observation_pose = corrected if self.observation else raw
        observation_tensor = torch.tensor(observation_pose, dtype=torch.float32).reshape(24, 3, 3)
        initial = bool(request.get('reset')) or self.backend.previous_pose is None
        different = self.observation != self.tracking and self.weight != 0
        if initial:
            # The first frame is common to every factor setting; retain floor,
            # velocity history, state seed and output origin from the native worker.
            self.queue = [None]
        elif different:
            previous = self.previous_observation_pose
            assert previous is not None
            delta = self.art.math.rotation_matrix_to_axis_angle(
                previous.transpose(1, 2).bmm(observation_tensor))
            self.queue = [previous.bmm(self.art.math.axis_angle_to_rotation_matrix(delta * fraction))
                          for fraction in (.5, 1.)]
        else:
            self.queue = [None, None]
        calls_before = self.calls
        try:
            result = self.backend.step(dict(request, pose=tracking_pose))
            assert not self.queue and self.calls - calls_before == (1 if initial else 2)
        finally:
            self.backend._observation_cjoint = None
            self.backend._velocity_yaw_rotation = None
        self.previous_observation_pose = observation_tensor.clone()
        self.frame += 1
        return result
