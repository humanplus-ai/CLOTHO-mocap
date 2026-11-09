"""The 267-D Full_GR_OV_10 feature contract; world up is +Y."""
import pickle

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .common import PARENTS, REDUCED_JOINTS, CONTACT_JOINTS


class _ChumpyStub:
    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _SMPLReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return type(name, (_ChumpyStub,), {})
        return super().find_class(module, name)


def valid_rotations(value, count):
    value = np.asarray(value)
    return (value.shape == (count, 3, 3) and np.isfinite(value).all()
            and np.max(np.abs(value.swapaxes(-1, -2) @ value - np.eye(3))) < .02
            and np.all(np.linalg.det(value) > .98))


def rotation_interpolate(previous, current, fraction):
    delta = previous.swapaxes(-1, -2) @ current
    return previous @ Rotation.from_rotvec(Rotation.from_matrix(delta).as_rotvec() * fraction).as_matrix()


def angular_velocity_world(previous, current, dt):
    # Left difference is in WORLD coordinates, unlike R_prev.T @ R_cur.
    return Rotation.from_matrix(current @ previous.swapaxes(-1, -2)).as_rotvec() / dt


class PoseFeatures:
    def __init__(self, smpl_path, device="cpu"):
        with open(smpl_path, "rb") as source:
            data = _SMPLReader(source, encoding="latin1").load()
        # Match ParametricModel.forward_kinematics(shape=None) used by VR training.
        joints = np.asarray(data["J"], dtype=np.float32)
        offsets = joints.copy()
        offsets[0] = 0
        offsets[1:] -= joints[list(PARENTS[1:])]
        self.offsets = torch.as_tensor(offsets, device=device)
        self.device = device

    def fk(self, pose):
        rotations, positions = [pose[0]], [pose.new_zeros(3)]
        for joint, parent in enumerate(PARENTS[1:], 1):
            rotations.append(rotations[parent] @ pose[joint])
            positions.append(positions[parent] + rotations[parent] @ self.offsets[joint])
        return torch.stack(rotations), torch.stack(positions)

    def __call__(self, pose, acc_world, gyro_world):
        pose = torch.as_tensor(pose, dtype=torch.float32, device=self.device)
        acc = torch.as_tensor(acc_world, dtype=torch.float32, device=self.device)
        gyro = torch.as_tensor(gyro_world, dtype=torch.float32, device=self.device)
        global_rot, points = self.fk(pose)
        root = pose[0]
        reduced = root.T @ global_rot[list(REDUCED_JOINTS)]
        features = torch.cat((reduced.flatten(), (points[1:] @ root).flatten(),
                              (acc @ root).flatten(), (gyro @ root).flatten(), -root[1]))
        return features, points[list(CONTACT_JOINTS)], root


def fuse_velocity(network_velocity, previous_points, points, probability, dt):
    """Paper Eq. 4, beta_velocity=1; stationary does not yet mean support."""
    weight = np.clip(5 * probability - 3, 0, 1)
    if previous_points is None:
        previous_points = points
    return (network_velocity + (weight[:, None] * (previous_points - points)).sum(0) / dt) / (1 + weight.sum())
