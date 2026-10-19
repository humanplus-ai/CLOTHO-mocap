"""Causal residual contact classification from predicted world foot motion."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from stage_tran.trajectory import backward_velocity, decode_world_velocity


class ContactRefiner(nn.Module):
    def __init__(self, hidden_size: int = 32, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.network = nn.Sequential(
            nn.Conv1d(16, hidden_size, kernel_size),
            nn.GELU(),
            nn.Conv1d(hidden_size, 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = F.pad(features.transpose(1, 2), (self.kernel_size - 1, 0), mode="replicate")
        return self.network(x).transpose(1, 2)


def contact_features(y_hat, root_rotation, feet, *, fps: float) -> torch.Tensor:
    velocity = decode_world_velocity(y_hat, root_rotation)
    foot_world_velocity = velocity[:, None] + backward_velocity(feet, fps=fps)
    foot_root_velocity = torch.einsum(
        "tij,tkj->tki", root_rotation.transpose(-1, -2), foot_world_velocity
    )
    return torch.cat(
        (
            y_hat[:, 4:].clamp(-12, 12) / 4,
            foot_root_velocity.clamp(-5, 5).flatten(1),
            torch.log1p(foot_world_velocity.norm(dim=-1)),
            torch.log1p(foot_world_velocity[..., [0, 2]].norm(dim=-1)),
            -root_rotation[:, 1, :],
            torch.log1p(velocity.norm(dim=-1, keepdim=True)),
        ),
        dim=-1,
    )


def refine_contact_outputs(model, y_hat, root_rotation, feet, *, fps: float):
    refiner = getattr(model, "contact_refiner", None)
    if refiner is None:
        return y_hat
    features = contact_features(y_hat, root_rotation, feet, fps=fps)
    device = next(refiner.parameters()).device
    delta = refiner(features[None].to(device))[0].to(y_hat.device)
    return torch.cat((y_hat[:, :4], y_hat[:, 4:] + delta), dim=-1)
