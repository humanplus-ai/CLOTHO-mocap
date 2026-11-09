"""Causal velocity decoding, stationary correction, and translation integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch

from stage_tran import config


@dataclass(frozen=True)
class ContactCorrection:
    threshold: float = 0.65
    horizontal_weight: float = 0.0
    vertical_weight: float = 0.0
    max_correction_mps: float = 0.5

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v)
            for v in (
                self.threshold,
                self.horizontal_weight,
                self.vertical_weight,
                self.max_correction_mps,
            )
        ):
            raise ValueError("Correction settings must be finite")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        if (
            min(self.horizontal_weight, self.vertical_weight, self.max_correction_mps)
            < 0
        ):
            raise ValueError("Correction weights and limit must be nonnegative")

    def to_dict(self) -> dict:
        return asdict(self)


def decode_world_velocity(
    y_hat: torch.Tensor, root_rotation: torch.Tensor
) -> torch.Tensor:
    horizontal = (
        root_rotation @ y_hat[..., config.VEL_HORIZ_SLICE].unsqueeze(-1)
    ).squeeze(-1)
    return torch.stack((horizontal[..., 0], y_hat[..., 0], horizontal[..., 2]), dim=-1)


def backward_velocity(position: torch.Tensor, fps: float = config.FPS) -> torch.Tensor:
    """Differentiate the leading time dimension using current/past frames only."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    return (
        torch.cat((torch.zeros_like(position[:1]), position[1:] - position[:-1]), dim=0)
        * fps
    )


def select_foot_contacts(contact_values: torch.Tensor) -> torch.Tensor:
    """Select left/right foot values from an explicit two- or five-point layout."""
    if contact_values.ndim < 1:
        raise ValueError("Expected contact values with a trailing point dimension")
    if contact_values.shape[-1] == len(config.J_CONTACT):
        return contact_values
    if contact_values.shape[-1] == len(config.J_STATIONARY):
        return contact_values[..., list(config.FOOT_STATIONARY_INDICES)]
    raise ValueError("Expected two foot values or five stationary-point values")


def correct_contact_velocity(
    velocity: torch.Tensor,
    contact_probability: torch.Tensor,
    relative_feet: torch.Tensor,
    *,
    fps: float = config.FPS,
    settings: ContactCorrection | None = None,
) -> torch.Tensor:
    """Blend velocity with stationary-foot estimates; inputs contain no GT."""
    settings = settings or ContactCorrection()
    if velocity.ndim != 2 or velocity.shape[-1] != 3:
        raise ValueError("velocity must be [T,3]")
    if relative_feet.shape != (
        *contact_probability.shape,
        3,
    ) or contact_probability.shape != (len(velocity), 2):
        raise ValueError("Expected contact [T,2] and root-relative world feet [T,2,3]")
    if (
        not torch.isfinite(contact_probability).all()
        or not torch.isfinite(relative_feet).all()
    ):
        raise ValueError("Nonfinite contact inputs")
    weights = (
        (contact_probability - settings.threshold) / (1.0 - settings.threshold)
    ).clamp(0, 1)
    foot_velocity = backward_velocity(relative_feet, fps)
    axis_weight = velocity.new_tensor(
        (
            settings.horizontal_weight,
            settings.vertical_weight,
            settings.horizontal_weight,
        )
    )
    total = weights.sum(dim=-1, keepdim=True) * axis_weight
    proposal = (
        velocity - (weights[..., None] * foot_velocity).sum(dim=1) * axis_weight
    ) / (1.0 + total)
    delta = proposal - velocity
    scale = (
        settings.max_correction_mps / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ).clamp(max=1)
    output = velocity + delta * scale
    # The initial relative foot velocity is unknown, rather than zero evidence.
    return torch.cat((velocity[:1], output[1:]), dim=0)


def integrate_velocity(
    velocity: torch.Tensor,
    *,
    fps: float = config.FPS,
    origin: torch.Tensor | None = None,
) -> torch.Tensor:
    if velocity.ndim != 2 or velocity.shape[-1] != 3 or fps <= 0:
        raise ValueError("Expected velocity [T,3] and positive fps")
    if len(velocity) == 0:
        return velocity.clone()
    initial = (
        velocity.new_zeros(3)
        if origin is None
        else torch.as_tensor(
            origin, device=velocity.device, dtype=velocity.dtype
        ).reshape(3)
    )
    return torch.cat(
        (initial[None], initial[None] + torch.cumsum(velocity[1:] / fps, dim=0)), dim=0
    )


def causal_window_outputs(
    model: torch.nn.Module,
    features: torch.Tensor,
    *,
    window_len: int = config.WINDOW_LEN,
    batch_size: int = 256,
) -> torch.Tensor:
    """Return each full window's final output with a fresh GRU state, also in training."""
    single = features.ndim == 2
    x = features.unsqueeze(0) if single else features
    if x.ndim != 3 or len(x[0]) < window_len or window_len < 1 or batch_size < 1:
        raise ValueError(
            "Expected [B,T,F] with T >= window_len and positive batch size"
        )
    windows = x.unfold(1, window_len, 1).transpose(-1, -2)
    b, t, length, f = windows.shape
    windows = windows.reshape(b * t, length, f)
    output = torch.cat(
        [
            model(windows[i : i + batch_size])["y_hat"][:, -1]
            for i in range(0, b * t, batch_size)
        ]
    )
    output = output.reshape(b, t, -1)
    return output[0] if single else output
