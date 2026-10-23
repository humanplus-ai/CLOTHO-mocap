from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from stage_tran.contact_refiner import refine_contact_outputs
from stage_tran.features import MOTION_FEATURE_DIM, contact_motion_features
from stage_tran.reliability import refine_sequence
from stage_tran.trajectory import causal_window_outputs, integrate_velocity


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate_splits(data) -> None:
    train, validation = data.get("train", []), data.get("validation", [])
    if not train or not validation:
        raise ValueError("Sequence cache must contain nonempty train and validation splits")
    if any("greenoutfit" in str(row.get("source", "")).lower()
           for row in (*train, *validation)):
        raise ValueError("GreenOutfit is reserved for final evaluation")
    train_names = {row["name"] for row in train}
    validation_names = {row["name"] for row in validation}
    if train_names & validation_names:
        raise ValueError("Train and validation clip names overlap")
    train_people = {row.get("person") for row in train if row.get("person") is not None}
    validation_people = {row.get("person") for row in validation if row.get("person") is not None}
    if train_people & validation_people:
        raise ValueError("Train and validation people overlap")


def trajectory_metrics(velocity, position, gt_velocity, fps):
    predicted = integrate_velocity(velocity, fps=fps)
    target = position - position[:1]
    error = predicted - target
    result = {
        "position_rmse_m": float(error.square().sum(-1).mean().sqrt()),
        "endpoint_error_m": float(error[-1].norm()),
        "velocity_rmse_mps": float((velocity - gt_velocity).square().sum(-1).mean().sqrt()),
    }
    for seconds in (1, 2, 5, 10, 20):
        horizon = round(seconds * fps)
        if horizon < len(error):
            result[f"displacement_{seconds}s_rmse_m"] = float(
                (error[horizon:] - error[:-horizon]).square().sum(-1).mean().sqrt()
            )
    return result


@torch.inference_mode()
def predict_sequences(model, sequences, device, *, batch_size=512):
    model.eval()
    outputs = []
    for sequence in sequences:
        features = sequence["x"].float()
        if model.input_size == features.shape[-1] + MOTION_FEATURE_DIM:
            motion = sequence.get("motion_features")
            if motion is None:
                motion = contact_motion_features(
                    sequence["root_rotation"].float(), sequence["feet"], fps=sequence["fps"]
                )
            features = torch.cat((features, motion.float()), dim=-1)
        if features.shape[-1] != model.input_size:
            raise ValueError(
                f"{sequence['name']}: checkpoint expects {model.input_size} features, "
                f"cache has {features.shape[-1]}"
            )
        raw = causal_window_outputs(
            model, features.to(device), window_len=int(model.sequence_config["window_len"]),
            batch_size=batch_size,
        ).cpu()
        start = int(model.sequence_config["window_len"]) - 1
        rotation = sequence["root_rotation"][start:].float()
        feet = sequence["feet"][start:].float()
        refined = refine_contact_outputs(model, raw, rotation, feet, fps=sequence["fps"])
        velocity, reliability = refine_sequence(
            model, refined.to(device), rotation.to(device), feet.to(device),
            sequence["x"][start:].float().to(device), fps=sequence["fps"],
        )
        outputs.append({
            "sequence": sequence,
            "start": start,
            "probability": refined[:, 4:].sigmoid().cpu(),
            "y_hat": refined.cpu(),
            "velocity": velocity.cpu(),
            "reliability": reliability.cpu() if reliability is not None else None,
        })
    return outputs
