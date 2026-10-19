"""Load the selected V3 network without the research project's dependencies."""

from pathlib import Path

import torch

from .contact_refiner import ContactRefiner
from .model import RootVelocityContactNet
from .reliability import LongVelocityResidual, ZeroVelocityReliability


def load_model(checkpoint, device="cpu"):
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    settings = state["config"]
    if settings.get("drift_residual") or settings.get("joint_motion"):
        raise ValueError("Expected the selected V3 checkpoint, not an experimental motion model")
    model = RootVelocityContactNet(input_size=int(settings["input_size"])).to(device)
    for name, module in (
        ("contact_refiner", ContactRefiner),
        ("reliability_head", ZeroVelocityReliability),
        ("velocity_residual", LongVelocityResidual),
    ):
        if settings.get(name):
            setattr(model, name, module(**settings[name]).to(device))
    model.load_state_dict(state["model"])
    model.sequence_config = settings
    model.inference_config = state.get("inference", {})
    return model.eval()
