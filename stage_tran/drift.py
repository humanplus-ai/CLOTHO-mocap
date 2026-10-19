"""Persistent, full-input velocity residual with no terrain-height input."""

from __future__ import annotations

import torch
from torch import nn

from stage_tran import config
from stage_tran.reliability import temporal_features

DRIFT_FEATURES = config.INPUT_SIZE + 37 + 3 + 2 + 3


def drift_features(base_features, temporal, rotation, feet, velocity):
    """Current/past pose, all IMUs, gravity, relative feet and baseline velocity."""
    root_velocity = torch.einsum("tji,tj->ti", rotation, velocity)
    return torch.cat((base_features[:, :config.INPUT_SIZE], temporal,
                      -rotation[:, 1, :], feet[:, :, 1], root_velocity), dim=-1)


class DriftResidual(nn.Module):
    def __init__(self, hidden_size=128, max_velocity=.3, separate_vertical=False,
                 axis_gain=(1., 1., 1.)):
        super().__init__()
        self.max_velocity = float(max_velocity)
        self.separate_vertical = bool(separate_vertical)
        if len(axis_gain) != 3 or not all(0 <= float(x) <= 1 for x in axis_gain):
            raise ValueError("axis_gain must contain three values in [0,1]")
        self.axis_gain = tuple(float(x) for x in axis_gain)
        self.register_buffer("feature_mean", torch.zeros(DRIFT_FEATURES))
        self.register_buffer("feature_scale", torch.ones(DRIFT_FEATURES))
        self.project = nn.Sequential(nn.Linear(DRIFT_FEATURES, hidden_size), nn.GELU())
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 4 if self.separate_vertical else 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, state=None):
        normalized = ((features - self.feature_mean) / self.feature_scale).clamp(-10, 10)
        encoded, state = self.recurrent(self.project(normalized), state)
        return self.head(encoded).tanh() * self.max_velocity, state

    def to_world(self, delta, rotation):
        if not self.separate_vertical:
            world = (rotation @ delta.unsqueeze(-1)).squeeze(-1)
        else:
            horizontal = (rotation @ delta[..., 1:].unsqueeze(-1)).squeeze(-1)
            world = torch.stack((horizontal[..., 0], delta[..., 0], horizontal[..., 2]), -1)
        return world * world.new_tensor(self.axis_gain)


def apply_drift(model, velocity, y_hat, rotation, feet, base_features, *, fps):
    head = getattr(model, "drift_residual", None)
    if head is None:
        return velocity
    temporal = temporal_features(y_hat, rotation, feet, base_features, fps=fps)
    features = drift_features(base_features, temporal, rotation, feet, velocity)
    delta, _ = head(features[None])
    return velocity + head.to_world(delta[0], rotation)
