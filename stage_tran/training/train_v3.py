"""Fit the V3 reliability and long-context velocity heads from a sequence cache."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from stage_tran import config
from stage_tran.contact_refiner import ContactRefiner
from stage_tran.model import RootVelocityContactNet
from stage_tran.online_guarded import ROOT as DEPLOYMENT_ROOT
from stage_tran.reliability import (
    LongVelocityResidual,
    ZeroVelocityReliability,
    reliability_supervision,
    temporal_features,
)
from stage_tran.trajectory import ContactCorrection
from ._common import file_hash, predict_sequences, seed_all, trajectory_metrics, validate_splits, write_json


class RefinementSegments(Dataset):
    def __init__(self, records, *, frames, context, samples, seed):
        self.records = [record for record in records if len(record["features"]) >= frames + context]
        if not self.records:
            raise ValueError(f"No sequence is at least {frames + context} frames long")
        self.frames, self.context, self.samples = frames, context, samples
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        rng = torch.Generator().manual_seed(self.seed + self.epoch * 100003 + index)
        record = self.records[int(torch.randint(len(self.records), (), generator=rng))]
        length = self.frames + self.context
        start = int(torch.randint(len(record["features"]) - length + 1, (), generator=rng))
        fields = ("features", "target", "weight", "velocity", "position", "gt_velocity", "rotation")
        return {key: record[key][start:start + length] for key in fields}


def make_records(predictions):
    records = []
    for prediction in predictions:
        sequence, start = prediction["sequence"], prediction["start"]
        joints = torch.load(Path(sequence["source"]) / "joint.pt", map_location="cpu", weights_only=False).float()
        target, weight = reliability_supervision(
            joints[:len(sequence["x"]), [10, 11]], sequence["feet"], sequence["position"],
            fps=sequence["fps"],
        )
        weight[start:start + round(0.5 * sequence["fps"])] = 0
        records.append({
            "name": sequence["name"],
            "fps": sequence["fps"],
            "features": temporal_features(
                prediction["y_hat"], sequence["root_rotation"][start:].float(),
                sequence["feet"][start:], sequence["x"][start:].float(), fps=sequence["fps"],
            ),
            "target": target[start:],
            "weight": weight[start:],
            "velocity": prediction["velocity"],
            "position": sequence["position"][start:],
            "gt_velocity": sequence["gt_velocity"][start:],
            "rotation": sequence["root_rotation"][start:].float(),
        })
    return records


@torch.inference_mode()
def reliability_score(head, records, device):
    losses, squared, count = 0.0, 0.0, 0.0
    for record in records:
        logits = head(record["features"][None, :, :31].to(device))[0].cpu()
        weight, target = record["weight"], record["target"]
        losses += float((F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum())
        squared += float(((logits.sigmoid() - target).square() * weight).sum())
        count += float(weight.sum())
    if count == 0:
        raise ValueError("Validation reliability targets contain no scored frames")
    return {"bce": losses / count, "brier": squared / count}


def fit_reliability(records, validation, args, output):
    head = ZeroVelocityReliability().to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
    dataset = RefinementSegments(
        records, frames=180, context=head.kernel_size - 1,
        samples=args.samples, seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=32)
    best, history = float("inf"), []
    for epoch in range(args.reliability_epochs + 1):
        if epoch:
            head.train()
            dataset.epoch = epoch
            for batch in loader:
                features = batch["features"][:, :, :31].to(args.device)
                target = batch["target"][:, dataset.context:].to(args.device)
                weight = batch["weight"][:, dataset.context:].to(args.device)
                logits = head(features)[:, dataset.context:]
                loss = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum()
                loss = loss / weight.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
        head.eval()
        metrics = reliability_score(head, validation, args.device)
        history.append({"epoch": epoch, **metrics})
        if metrics["bce"] < best:
            best = metrics["bce"]
            torch.save({"model": head.state_dict(), "epoch": epoch, **metrics}, output / "reliability_best.pth")
        if epoch % 10 == 0:
            print(f"[reliability] epoch={epoch} BCE={metrics['bce']:.5f} best={best:.5f}", flush=True)
        write_json(output / "reliability_history.json", history)
    state = torch.load(output / "reliability_best.pth", map_location=args.device, weights_only=False)
    head.load_state_dict(state["model"])
    return head.eval(), state


@torch.inference_mode()
def residual_score(net, records, device):
    values = []
    for record in records:
        delta, _ = net(record["features"][None].to(device))
        velocity = record["velocity"] + torch.einsum("tij,tj->ti", record["rotation"], delta[0].cpu())
        values.append(trajectory_metrics(
            velocity, record["position"], record["gt_velocity"], record["fps"]
        )["position_rmse_m"])
    return float(np.mean(values))


def _displacement_loss(velocity, position, *, fps, horizons):
    trajectory = torch.cat((torch.zeros_like(velocity[:, :1]), torch.cumsum(velocity[:, 1:] / fps, dim=1)), dim=1)
    losses = []
    for seconds in horizons:
        frames = round(seconds * fps)
        if 0 < frames < velocity.shape[1]:
            estimate = trajectory[:, frames:] - trajectory[:, :-frames]
            target = position[:, frames:] - position[:, :-frames]
            losses.append(F.smooth_l1_loss(estimate, target, beta=0.1))
    if not losses:
        raise ValueError("Training segment is too short for displacement horizons")
    return torch.stack(losses).mean()


def fit_residual(records, validation, args, output):
    net = LongVelocityResidual().to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
    dataset = RefinementSegments(records, frames=901, context=90, samples=args.samples, seed=args.seed)
    loader = DataLoader(dataset, batch_size=8)
    best, history = float("inf"), []
    for epoch in range(args.long_epochs + 1):
        started = time.monotonic()
        if epoch:
            net.train()
            dataset.epoch = epoch
            losses = []
            for batch in loader:
                features = batch["features"].to(args.device)
                delta, _ = net(features)
                rotation = batch["rotation"].to(args.device)
                world_delta = torch.einsum("btij,btj->bti", rotation, delta)
                velocity = batch["velocity"].to(args.device) + world_delta
                context = dataset.context
                velocity = velocity[:, context:]
                target = batch["gt_velocity"][:, context:].to(args.device)
                position = batch["position"][:, context:].to(args.device)
                loss_velocity = F.smooth_l1_loss(velocity, target, beta=0.1)
                loss_position = _displacement_loss(
                    velocity, position, fps=30, horizons=(1, 2, 5, 10, 20)
                )
                smooth = ((world_delta[:, 1:] - world_delta[:, :-1]) * 30).square().mean()
                penalty = world_delta.square().mean()
                loss = loss_velocity + 2 * loss_position + 0.01 * smooth + 0.01 * penalty
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
        net.eval()
        score = residual_score(net, validation, args.device)
        history.append({
            "epoch": epoch,
            "validation_rmse_m": score,
            "seconds": time.monotonic() - started,
            "training_loss": float(np.mean(losses)) if epoch else None,
        })
        if score < best:
            best = score
            torch.save({"model": net.state_dict(), "epoch": epoch, "validation_rmse_m": score}, output / "long_best.pth")
        print(f"[long] epoch={epoch} RMSE={score:.5f} best={best:.5f}", flush=True)
        write_json(output / "long_history.json", history)
    state = torch.load(output / "long_best.pth", map_location=args.device, weights_only=False)
    net.load_state_dict(state["model"])
    return net.eval(), state


def _base_state(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    config_state = dict(state["config"])
    unsupported = ("drift_residual", "joint_motion")
    if any(config_state.get(key) for key in unsupported):
        raise ValueError("Experimental motion checkpoints are not valid online_guarded V3 bases")
    model_state = dict(state["model"])
    for name in ("reliability_head", "velocity_residual"):
        config_state.pop(name, None)
        model_state = {key: value for key, value in model_state.items() if not key.startswith(name + ".")}
    if int(config_state.get("input_size", -1)) != config.INPUT_SIZE + MOTION_FEATURE_DIM:
        raise ValueError("Expected the deployed 276-feature Stage Tran checkpoint")
    if int(config_state.get("window_len", -1)) != config.WINDOW_LEN or float(config_state.get("fps", -1)) != config.FPS:
        raise ValueError("Checkpoint must use the deployed 30-frame, 30 Hz contract")
    state["config"], state["model"] = config_state, model_state
    state.pop("v3", None)
    state["inference"] = {**state.get("inference", {}), "anchors": {"enabled": False}}
    return state


def _model_from_state(state, device):
    settings = state["config"]
    model = RootVelocityContactNet(input_size=int(settings["input_size"])).to(device)
    if settings.get("contact_refiner"):
        model.contact_refiner = ContactRefiner(**settings["contact_refiner"]).to(device)
    model.load_state_dict(state["model"])
    model.sequence_config = settings
    model.inference_config = state.get("inference", {})
    return model.eval()


def _save_checkpoint(base_state, head, residual, path, metadata):
    state = {**base_state}
    model_state = dict(base_state["model"])
    model_state.update({f"reliability_head.{key}": value.detach().cpu().clone()
                        for key, value in head.state_dict().items()})
    cfg = {**base_state["config"], "reliability_head": {"hidden_size": 48, "kernel_size": 15}}
    cfg["pre_correction"] = asdict(ContactCorrection(0.4, 0.25, 0.02))
    model_state.update({f"velocity_residual.{key}": value.detach().cpu().clone()
                        for key, value in residual.state_dict().items()})
    cfg["velocity_residual"] = {"hidden_size": 64, "max_velocity": 0.2}
    inference = {**base_state.get("inference", {}), "anchors": {"enabled": False}}
    state.update({"model": model_state, "config": cfg, "inference": inference, "v3_training": metadata})
    torch.save(state, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="V2 or current online_guarded root checkpoint")
    parser.add_argument("--sequence-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reliability-epochs", type=int, default=40)
    parser.add_argument("--long-epochs", type=int, default=40)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.resolve() == (DEPLOYMENT_ROOT / "weights").resolve():
        raise ValueError("Training output must not point at the deployed weights directory")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new output directory for each training run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    seed_all(args.seed)
    data = torch.load(args.sequence_cache, map_location="cpu", weights_only=False)
    validate_splits(data)
    base_state = _base_state(args.checkpoint)
    base = _model_from_state(base_state, args.device)
    base.sequence_config = {
        **base.sequence_config,
        "pre_correction": asdict(ContactCorrection(0.4, 0.25, 0.02)),
    }
    write_json(args.output_dir / "run_config.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "checkpoint_sha256": file_hash(args.checkpoint),
        "sequence_cache_sha256": file_hash(args.sequence_cache),
        "fit_splits": ["train", "validation"],
        "test_used": False,
    })
    predictions, records = {}, {}
    for split in ("train", "validation"):
        predictions[split] = predict_sequences(base, data[split], args.device)
        records[split] = make_records(predictions[split])
        print(f"[prepare] {split}: {len(records[split])} clips", flush=True)
    torch.save(records, args.output_dir / "training_records.pt")
    head, head_state = fit_reliability(records["train"], records["validation"], args, args.output_dir)
    residual, residual_state = fit_residual(records["train"], records["validation"], args, args.output_dir)
    base.reliability_head = head
    base.velocity_residual = residual
    validation = predict_sequences(base, data["validation"], args.device)
    baseline_rmse = float(np.mean([
        trajectory_metrics(p["velocity"], p["sequence"]["position"][p["start"]:],
                          p["sequence"]["gt_velocity"][p["start"]:], p["sequence"]["fps"])["position_rmse_m"]
        for p in predictions["validation"]
    ]))
    selected_rmse = float(np.mean([
        trajectory_metrics(p["velocity"], p["sequence"]["position"][p["start"]:],
                          p["sequence"]["gt_velocity"][p["start"]:], p["sequence"]["fps"])["position_rmse_m"]
        for p in validation
    ]))
    metadata = {
        "parent_checkpoint_sha256": file_hash(args.checkpoint),
        "sequence_cache_sha256": file_hash(args.sequence_cache),
        "reliability_epoch": head_state["epoch"],
        "long_epoch": residual_state["epoch"],
        "validation_baseline_rmse_m": baseline_rmse,
        "validation_selected_rmse_m": selected_rmse,
        "position_anchors_enabled": False,
        "test_used": False,
    }
    _save_checkpoint(base_state, head, residual, args.output_dir / "best.pth", metadata)
    write_json(args.output_dir / "selection.json", metadata)
    print(f"[selected] validation RMSE {baseline_rmse:.5f} -> {selected_rmse:.5f} m", flush=True)


if __name__ == "__main__":
    main()
