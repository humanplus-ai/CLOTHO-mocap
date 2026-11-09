"""Load five-point GRU weights or an explicit legacy two-foot checkpoint."""

from pathlib import Path

import torch

from .contact_refiner import ContactRefiner
from . import config
from .model import RootVelocityContactNet
from .reliability import LongVelocityResidual, ZeroVelocityReliability


def load_model(checkpoint, device="cpu"):
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    settings = state["config"]
    if settings.get("drift_residual") or settings.get("joint_motion"):
        raise ValueError("Expected the selected V3 checkpoint, not an experimental motion model")
    actual_output = int(state["model"]["head.weight"].shape[0])
    output_size = int(settings.get("output_size", actual_output))
    if output_size != actual_output:
        raise ValueError("Checkpoint output_size disagrees with head.weight")
    expected_joints = config.J_STATIONARY if output_size == config.OUTPUT_SIZE else config.J_CONTACT
    if tuple(settings.get("stationary_joints", expected_joints)) != expected_joints:
        raise ValueError("Checkpoint stationary joint order does not match its output layout")
    model = RootVelocityContactNet(
        input_size=int(settings["input_size"]), output_size=output_size,
        hidden_dim=int(settings.get("hidden_dim", config.HIDDEN_DIM)),
        n_layers=int(settings.get("n_layers", config.GRU_LAYERS)),
        dropout=float(settings.get("dropout", config.DROPOUT)),
    ).to(device)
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
