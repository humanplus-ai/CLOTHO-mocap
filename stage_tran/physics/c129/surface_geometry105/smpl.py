"""Zero-shape SMPL FK and full-foot LBS used by the frozen calibration."""

from pathlib import Path
import pickle

import numpy as np
import torch

from .so3 import SMPL_PARENTS


class _ChumpyStub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_pickle_state"] = state


class _SmplUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return type(f"ChumpyStub_{name}", (_ChumpyStub,), {})
        return super().find_class(module, name)


def _array(value):
    if hasattr(value, "toarray"):
        value = value.toarray()
    elif not isinstance(value, np.ndarray):
        for attribute in ("r", "x"):
            candidate = getattr(value, attribute, None)
            if candidate is not None:
                value = candidate.toarray() if hasattr(candidate, "toarray") else candidate
                break
    return np.asarray(value, dtype=np.float64)


def forward_kinematics(pose, offsets):
    rotations, positions = [pose[:, 0]], [pose.new_zeros(len(pose), 3)]
    for joint, parent in enumerate(SMPL_PARENTS[1:], 1):
        rotations.append(rotations[parent] @ pose[:, joint])
        positions.append(positions[parent] + rotations[parent] @ offsets[joint])
    return torch.stack(rotations, 1), torch.stack(positions, 1)


class FootGeometry:
    def __init__(self, model_path, device="cpu"):
        with Path(model_path).open("rb") as source:
            asset = _SmplUnpickler(source, encoding="latin1").load()
        vertices = _array(asset["v_template"]).reshape(-1, 3)
        joints = _array(asset["J_regressor"] @ vertices).reshape(24, 3)
        vertices, joints = vertices - joints[:1], joints - joints[:1]
        weights = _array(asset["weights"])
        dominant = weights.argmax(1)
        groups = []
        for ankle, toe in ((7, 10), (8, 11)):
            members = np.flatnonzero((dominant == ankle) | (dominant == toe))
            if len(members) < 2:
                raise ValueError("SMPL asset has no usable foot vertices")
            along = (vertices[members] - joints[ankle]) @ (joints[toe] - joints[ankle])
            group = []
            for region in (along <= np.median(along), along > np.median(along)):
                pool = members[region]
                group.extend(pool[np.argsort(vertices[pool, 1])].tolist())
            groups.append(group)
        size = max(map(len, groups))
        indexes = [i for group in groups for i in group + [group[0]] * (size - len(group))]
        rest = torch.tensor(vertices[indexes], dtype=torch.float32, device=device)
        self.joints = torch.tensor(joints, dtype=torch.float32, device=device)
        self.weights = torch.tensor(weights[indexes], dtype=torch.float32, device=device)
        self.displaced = rest[:, None] - self.joints[None]
        self.offsets = self.joints.clone()
        self.offsets[0] = 0
        for joint, parent in enumerate(SMPL_PARENTS[1:], 1):
            self.offsets[joint] = self.joints[joint] - self.joints[parent]
        self.points_per_foot = size

    def forward(self, pose):
        rotation, joints = forward_kinematics(pose, self.offsets)
        rotated = torch.einsum("tjab,njb->tnja", rotation, self.displaced)
        vertices = (rotated * self.weights[None, :, :, None]).sum(2)
        vertices = vertices + torch.einsum("nj,tja->tna", self.weights, joints)
        return joints, vertices.reshape(len(pose), 2, self.points_per_foot, 3)
