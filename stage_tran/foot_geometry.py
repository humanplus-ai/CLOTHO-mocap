"""Current-pose calibration of lower-body rotations, preserving SMPL bone lengths."""

from __future__ import annotations

import math

import torch
from torch import nn

from stage_tran.so3 import axis_angle_to_matrix

LEG_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)


class FootGeometryCalibration(nn.Module):
    def __init__(self, kind="pose", cap_degrees=5., hidden=64):
        super().__init__()
        if kind not in ("identity", "constant", "pose") or not 0 < cap_degrees <= 15:
            raise ValueError("Invalid geometry calibration")
        self.kind, self.cap_degrees, self.hidden = kind, cap_degrees, hidden
        if kind == "constant":
            self.bias = nn.Parameter(torch.zeros(8, 3))
        elif kind == "pose":
            self.network = nn.Sequential(nn.Linear(51, hidden), nn.Tanh(), nn.Linear(hidden, 24))
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def forward(self, pose):
        if pose.ndim != 4 or pose.shape[1:] != (24, 3, 3):
            raise ValueError("Expected rotations [T,24,3,3]")
        if self.kind == "identity":
            return pose, pose.new_zeros(len(pose), 8, 3)
        if self.kind == "constant":
            value = self.bias.expand(len(pose), -1, -1)
        else:
            # Gravity in pelvis coordinates avoids encoding absolute world yaw.
            features = torch.cat((pose[:, 0, 1], pose[:, LEG_JOINTS, :, :2].flatten(1)), -1)
            value = self.network(features).reshape(-1, 8, 3)
        angle = math.radians(self.cap_degrees) * value / torch.sqrt(1 + value.square().sum(-1, keepdim=True))
        corrected = pose.clone()
        corrected[:, LEG_JOINTS] = pose[:, LEG_JOINTS] @ axis_angle_to_matrix(angle)
        return corrected, angle


def load_geometry(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    net = FootGeometryCalibration(**state["config"]).to(device)
    net.load_state_dict(state["model"])
    return net.eval(), state
