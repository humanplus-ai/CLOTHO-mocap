"""Causal features and GT supervision for useful zero-velocity constraints."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from stage_tran.contact_refiner import contact_features
from stage_tran.trajectory import decode_world_velocity, select_foot_contacts

RELIABILITY_FEATURES = 31


def horizon_velocity(position: torch.Tensor, frames: int, fps: float) -> torch.Tensor:
    if frames < 1 or fps <= 0 or len(position) == 0:
        raise ValueError("Expected nonempty positions, positive horizon and fps")
    index = torch.arange(len(position), device=position.device)
    previous = (index - frames).clamp_min(0)
    dt = ((index - previous).clamp_min(1) / fps).reshape(
        (-1,) + (1,) * (position.ndim - 1)
    )
    return (position - position[previous]) / dt


def reliability_supervision(
    gt_feet: torch.Tensor,
    predicted_relative_feet: torch.Tensor,
    gt_root: torch.Tensor,
    *,
    fps: float,
    stationary_scale: float = 0.12,
    kinematic_scale: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft targets require both stable GT feet and an accurate pose-derived constraint."""
    if min(stationary_scale, kinematic_scale, fps) <= 0:
        raise ValueError("Scales and fps must be positive")
    if gt_feet.shape != predicted_relative_feet.shape or gt_feet.shape != (len(gt_root), 2, 3):
        raise ValueError("Expected matching [T,2,3] feet and [T,3] root")
    scores = []
    max_horizon = round(0.5 * fps)
    for seconds in (0.2, 0.5):
        frames = max(1, round(seconds * fps))
        gt_motion = horizon_velocity(gt_feet, frames, fps)
        constraint_error = horizon_velocity(predicted_relative_feet, frames, fps)
        constraint_error = constraint_error + horizon_velocity(gt_root, frames, fps)[:, None]
        score = torch.exp(
            -gt_motion.square().sum(-1) / stationary_scale**2
            -constraint_error.square().sum(-1) / kinematic_scale**2
        )
        scores.append(score)
    target = torch.stack(scores).amin(0).detach()
    weight = torch.ones_like(target)
    weight[:max_horizon] = 0
    return target, weight


def reliability_features(y_hat, rotation, feet, *, fps: float):
    relative_motion = []
    for seconds in (0.2, 0.5):
        velocity = horizon_velocity(feet, max(1, round(seconds * fps)), fps)
        relative_motion.append(
            torch.einsum("tij,tkj->tki", rotation.transpose(-1, -2), velocity).flatten(1)
        )
    world_velocity = decode_world_velocity(y_hat, rotation)
    root_velocity = torch.einsum("tij,tj->ti", rotation.transpose(-1, -2), world_velocity)
    return torch.cat(
        (contact_features(y_hat, rotation, feet, fps=fps),
         *[v.clamp(-5, 5) for v in relative_motion], root_velocity.clamp(-5, 5)),
        dim=-1,
    )


class ZeroVelocityReliability(nn.Module):
    def __init__(self, hidden_size: int = 48, kernel_size: int = 15):
        super().__init__()
        if min(hidden_size, kernel_size) < 1:
            raise ValueError("Invalid reliability head dimensions")
        self.kernel_size = kernel_size
        self.network = nn.Sequential(
            nn.Conv1d(RELIABILITY_FEATURES, hidden_size, kernel_size),
            nn.GELU(),
            nn.Conv1d(hidden_size, 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(self.network[-1].bias, math.log(0.2 / 0.8))

    def forward(self, features):
        padded = F.pad(features.transpose(1, 2), (self.kernel_size - 1, 0), mode="replicate")
        return self.network(padded).transpose(1, 2)


class LongVelocityResidual(nn.Module):
    """Small persistent recurrent residual; initialization preserves the backbone."""

    def __init__(self, hidden_size: int = 64, max_velocity: float = 0.2):
        super().__init__()
        self.max_velocity = max_velocity
        self.project = nn.Sequential(nn.Linear(RELIABILITY_FEATURES + 6, hidden_size), nn.GELU())
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, state=None):
        encoded, state = self.recurrent(self.project(features), state)
        return self.head(encoded).tanh() * self.max_velocity, state


def temporal_features(y_hat, rotation, feet, base_features, *, fps):
    from stage_tran import config

    root_acc = base_features[:, config.ACC_SLICE][:, -3:] / 10
    root_acc_delta = base_features[:, config.ACC_DELTA_SLICE][:, -3:] / 10
    return torch.cat(
        (reliability_features(y_hat, rotation, feet, fps=fps),
         root_acc.clamp(-6, 6), root_acc_delta.clamp(-6, 6)), dim=-1,
    )


def refine_sequence(model, y_hat, rotation, feet, base_features, *, fps):
    """Run optional causal residual and reliability heads after contact classification."""
    velocity = decode_world_velocity(y_hat, rotation)
    pre_correction = getattr(model, "sequence_config", {}).get("pre_correction")
    if pre_correction:
        from stage_tran.trajectory import ContactCorrection, correct_contact_velocity

        velocity = correct_contact_velocity(
            velocity, select_foot_contacts(y_hat[:, 4:].sigmoid()), feet, fps=fps,
            settings=ContactCorrection(**pre_correction),
        )
    residual = getattr(model, "velocity_residual", None)
    if residual is not None:
        features = temporal_features(y_hat, rotation, feet, base_features, fps=fps)
        delta, _ = residual(features[None].to(next(residual.parameters()).device))
        velocity = velocity + torch.einsum("tij,tj->ti", rotation, delta[0].to(rotation.device))
    from stage_tran.drift import apply_drift
    velocity = apply_drift(model, velocity, y_hat, rotation, feet, base_features, fps=fps)
    head = getattr(model, "reliability_head", None)
    probability = None
    if head is not None:
        features = reliability_features(y_hat, rotation, feet, fps=fps)
        probability = head(features[None].to(next(head.parameters()).device))[0].sigmoid().to(velocity.device)
    return velocity, probability
